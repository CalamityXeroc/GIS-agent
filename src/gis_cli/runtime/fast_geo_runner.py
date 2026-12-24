# -*- coding: utf-8 -*-
"""零 ArcPy 冷启的轻量 Python 地理栈执行通道（Harness v2 / DAIR-567 5a）。

为什么需要它：ArcPy 内核的唯一硬成本是 ``import arcpy``（实测 11.6~17.6s）与
ArcGIS 许可/COM 锁。绝大多数矢量/栅格/统计步骤（GeoPandas、pyogrio、shapely、
rasterio、pyproj、pandas、duckdb、scipy）根本不需要它。把这些步骤留在
ArcPy 内核里跑，每个 run 都要先付一次冷启，任务一多就变成固定的「封装税」。

设计约束：
- 接口与 :class:`gis_cli.runtime.code_runner.CodeRunner` 完全兼容
  （``run/execute/prewarm/reset/restart/shutdown/backend/backends``），
  这样 ``engine.runner.build_engine`` 可以按配置直接替换，配方层与工具层无感。
- **常驻子进程**而不是一次性 ``python -c``：冷启只付一次；每次执行走
  stdin/stdout 的 JSON 行协议，不重新导入解释器。
- 不导入 arcpy。选哪个解释器由调用方决定（``python_executable``）；
  未指定时自动探测一个装了 geopandas/shapely 的解释器并缓存，可用
  ``GIS_FAST_PYTHON`` 强制覆盖。是否装了地理栈**不影响**通道可用性：
  没装的模块只在用户代码真正 import 时失败，并在错误里给出明确提示。
- 超时按 ``kernel_wedged=True`` + ``TimeoutExpired`` 归一化（与 ArcPy 内核
  同一口径），让上层的 F3 熔断/降级状态机不用区分两个通道。
"""

from __future__ import annotations

import glob
import json
import logging
import os
import queue
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

from .kernel import ExecResult

logger = logging.getLogger(__name__)

__all__ = ["FastGeoRunner", "FAST_GEO_MODULES", "discover_fast_python", "resolve_fast_python"]

#: 探测「这个解释器是不是装了**可用**的轻量地理栈」：import 之外必须做一次真实 I/O。
#: DAIR-576 F1：本机 Python 3.8 装了 geopandas 0.13.2 + fiona 1.10.1，import 全绿但
#: ``read_file`` 立刻抛 ``AttributeError: module 'fiona' has no attribute 'path'``。
#: 只测 import 的探测会把这种必崩组合选成主通道，每个 run 的首轮读盘都要付一次
#: auto-repair（DAIR-573 实测 5/5 run 命中）。这里用一段临时 GeoJSON 走默认引擎读 1 行：
#: ``default`` 为真表示默认引擎可用；否则再看 ``engine="pyogrio"`` 能否读通（``pyogrio``）。
_PROBE_CODE = r'''
import json, os, sys, tempfile
import geopandas as gpd
import shapely  # noqa: F401 - 地理栈完整性检查

feature = {
    "type": "FeatureCollection",
    "features": [
        {
            "type": "Feature",
            "properties": {"id": 1},
            "geometry": {"type": "Point", "coordinates": [0.0, 0.0]},
        }
    ],
}
handle, path = tempfile.mkstemp(suffix=".geojson")
os.close(handle)
result = {
    "default": False,
    "pyogrio": False,
    "py_version": [int(sys.version_info[0]), int(sys.version_info[1])],
}
try:
    with open(path, "w", encoding="utf-8") as stream:
        json.dump(feature, stream)
    try:
        gpd.read_file(path)
        result["default"] = True
    except Exception:
        try:
            gpd.read_file(path, engine="pyogrio")
            result["pyogrio"] = True
        except Exception:
            pass
finally:
    try:
        os.unlink(path)
    except OSError:
        pass
print(json.dumps(result))
'''

#: 探测判据版本。判据变了就 +1，旧缓存自动作废（DAIR-576 F1 / DAIR-581 v3 优先级升级）。
_PROBE_CACHE_VERSION = 3


def _py_dir_version_key(path: str) -> tuple[int, int, str]:
    """按 Python 目录名中的主次版本号降序排序键（使 Python312 排在 Python39/Python38 前面）。"""
    import re

    m = re.search(r"Python(\d)(\d+)", path, re.IGNORECASE)
    if m:
        return (int(m.group(1)), int(m.group(2)), path)
    return (0, 0, path)


def _candidate_pythons() -> list[str]:
    """候选解释器（去重、保序）：独立地理栈 venv → 用户 Python 3.12+ → 当前解释器 → PATH。"""
    seen: set[str] = set()
    out: list[str] = []

    def _add(value: str | None) -> None:
        if not value:
            return
        key = os.path.normcase(os.path.abspath(value))
        if key in seen or not Path(value).exists():
            return
        seen.add(key)
        out.append(value)

    # 1) 仓库根与当前工作目录下的标准独立地理栈虚拟环境（优先级最高，兼容 Windows 与 POSIX）
    repo_root = Path(__file__).resolve().parents[3]
    cwd = Path.cwd()
    for venv_dir in (
        repo_root / ".venv-geo",
        repo_root / ".venv-gdal",
        cwd / ".venv-geo",
        cwd / ".venv-gdal",
    ):
        _add(str(venv_dir / "Scripts" / "python.exe"))
        _add(str(venv_dir / "bin" / "python"))

    # 2) 用户级现代 Python（按版本号降序，Python 3.12/3.13 优先于老版本）
    local = os.getenv("LOCALAPPDATA")
    if local:
        found_local: list[str] = []
        for pattern in ("Programs/Python/Python3*/python.exe", "Programs/Python/Python3*/*/python.exe"):
            found_local.extend(glob.glob(os.path.join(local, pattern)))
        for path in sorted(found_local, key=_py_dir_version_key, reverse=True):
            _add(path)

    # 3) 当前解释器与 PATH（垫底，避免系统老旧 Python 3.8 遮蔽现代地理栈）
    _add(sys.executable)
    _add(shutil.which("python3"))
    _add(shutil.which("python"))
    return out


def _probe_python(path: str, *, timeout: float = 30.0) -> dict[str, Any] | None:
    """导入 + 真实 I/O 冒烟。返回 ``{"default": bool, "pyogrio": bool, "py_version": [major, minor]}``；失败返回 None。"""
    try:
        probe_env = dict(os.environ)
        py_prefix = os.path.normcase(str(Path(path).resolve().parent.parent))
        for geo_env in ("PROJ_LIB", "PROJ_DATA", "GDAL_DATA"):
            raw_val = probe_env.get(geo_env)
            if raw_val and not os.path.normcase(os.path.abspath(raw_val)).startswith(py_prefix):
                probe_env.pop(geo_env, None)
        proc = subprocess.run(
            [path, "-c", _PROBE_CODE],
            capture_output=True,
            timeout=timeout,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=probe_env,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0,
        )
    except Exception:
        return None
    if proc.returncode != 0:
        return None
    try:
        payload = json.loads((proc.stdout or "").strip().splitlines()[-1])
    except Exception:
        return None
    if not isinstance(payload, dict):
        return None
    raw_ver = payload.get("py_version")
    py_ver = (
        [int(raw_ver[0]), int(raw_ver[1])]
        if isinstance(raw_ver, (list, tuple)) and len(raw_ver) >= 2
        else None
    )
    return {
        "default": bool(payload.get("default")),
        "pyogrio": bool(payload.get("pyogrio")),
        "py_version": py_ver,
    }


def _io_engine_for(probe: dict[str, Any] | None) -> str | None:
    """默认引擎不可用但 pyogrio 可用时，返回 worker 要强制给 geopandas 的引擎。"""
    if not probe or probe.get("default"):
        return None
    return "pyogrio" if probe.get("pyogrio") else None


def _read_probe_cache(cache: Path) -> tuple[str, str | None] | None:
    try:
        payload = json.loads(cache.read_text(encoding="utf-8"))
    except Exception:
        return None
    if int(payload.get("probe") or 0) != _PROBE_CACHE_VERSION:
        return None
    python = str(payload.get("python") or "")
    if not python or not Path(python).exists():
        return None
    engine = payload.get("io_engine")
    return python, (str(engine) if engine else None)


def _probe_is_modern_py(probe: dict[str, Any]) -> bool:
    ver = probe.get("py_version")
    if not isinstance(ver, (list, tuple)) or len(ver) < 2:
        return True
    try:
        return (int(ver[0]), int(ver[1])) >= (3, 10)
    except Exception:
        return True


def resolve_fast_python(
    *,
    explicit: str | None = None,
    state_dir: str | Path | None = None,
) -> tuple[str, str | None]:
    """找一个装了可用轻量地理栈的解释器，返回 ``(解释器, 需强制的 I/O 引擎)``。

    探测优先级（v3 / DAIR-581）：
    1. ``explicit`` 参数 → ``GIS_FAST_PYTHON`` → ``S8_GEO_PYTHON``（不写缓存）；
    2. 命中 ``state_dir/fast_python.json``（须满足 ``probe == _PROBE_CACHE_VERSION``）；
    3. 按两轮择优扫描 ``_candidate_pythons()``：
       - 首选零修补且 Python>=3.10 的 ``default=True`` 干净环境；
       - 次选其它 ``default=True`` 环境；
       - 仅全部无 ``default=True`` 时，才降级选 ``pyogrio=True`` 的修补通道。
    """
    if explicit:
        return explicit, _io_engine_for(_probe_python(explicit))
    for env_key in ("GIS_FAST_PYTHON", "S8_GEO_PYTHON"):
        env_value = os.getenv(env_key)
        if env_value:
            return env_value, _io_engine_for(_probe_python(env_value))
    cache = Path(state_dir) / "fast_python.json" if state_dir else None
    if cache is not None:
        cached = _read_probe_cache(cache)
        if cached:
            return cached
    chosen: str = sys.executable
    engine: str | None = None
    fallback_default_old: tuple[str, str | None] | None = None
    fallback_pyogrio: tuple[str, str | None] | None = None
    for candidate in _candidate_pythons():
        probe = _probe_python(candidate)
        if not probe:
            continue
        if probe.get("default"):
            if _probe_is_modern_py(probe):
                chosen, engine = candidate, None
                break
            if fallback_default_old is None:
                fallback_default_old = (candidate, None)
        elif probe.get("pyogrio") and fallback_pyogrio is None:
            fallback_pyogrio = (candidate, "pyogrio")
    else:
        if fallback_default_old is not None:
            chosen, engine = fallback_default_old
        elif fallback_pyogrio is not None:
            chosen, engine = fallback_pyogrio
    if cache is not None and chosen != sys.executable:
        try:
            cache.parent.mkdir(parents=True, exist_ok=True)
            cache.write_text(
                json.dumps(
                    {"python": chosen, "io_engine": engine, "probe": _PROBE_CACHE_VERSION}
                ),
                encoding="utf-8",
            )
        except Exception:
            pass
    return chosen, engine


def discover_fast_python(
    *,
    explicit: str | None = None,
    state_dir: str | Path | None = None,
) -> str:
    """只要解释器路径时的薄封装（缓存与探测语义见 :func:`resolve_fast_python`）。"""
    return resolve_fast_python(explicit=explicit, state_dir=state_dir)[0]


#: 这条通道期望的轻量地理栈（只用于能力提示，不做硬依赖）。
FAST_GEO_MODULES = (
    "geopandas",
    "pyogrio",
    "shapely",
    "rasterio",
    "pyproj",
    "pandas",
    "duckdb",
    "scipy",
)

#: 子进程 worker。故意写成一段独立脚本：不依赖仓库可导入，也不需要
#: ``PYTHONPATH``。协议是一行一个 JSON 请求/响应。
_WORKER_SCRIPT = r'''
import builtins
import io
import json
import os
import sys
import time
import traceback

_stdout = sys.__stdout__
_result = None


def set_result(value):
    global _result
    _result = value


def _send(payload):
    try:
        _stdout.write(json.dumps(payload, default=str) + "\n")
        _stdout.flush()
    except Exception:
        pass


def _namespace():
    return {"__name__": "__fast_geo__", "set_result": set_result}


def _make_gis_agent_guard(workspace, attempts_sink, jail_attempts_sink=None, workspace_jail=True):
    """运行期拦截对 `<workspace>/.gis_agent/` 的写/删/改权及越出工作区路径监狱的写/删操作。"""
    if not workspace:
        return None
    try:
        ws_root = os.path.normcase(os.path.realpath(workspace))
        protected = os.path.normcase(os.path.realpath(os.path.join(workspace, ".gis_agent")))
    except Exception:
        return None
    sep = os.sep
    import tempfile as _tempfile

    allowed_roots = [ws_root]
    temp_root = None
    ws_temp_bucket = None
    if workspace_jail:
        try:
            cand_temp = os.path.normcase(os.path.realpath(_tempfile.gettempdir()))
            if cand_temp:
                temp_root = cand_temp
                if ws_root.startswith(temp_root + sep):
                    rel = ws_root[len(temp_root) + 1 :].split(sep)
                    if len(rel) >= 2:
                        ws_temp_bucket = rel[0]
                elif temp_root not in allowed_roots:
                    allowed_roots.append(temp_root)
        except Exception:
            temp_root = None
        extra_candidates = [
            os.getenv("MPLCONFIGDIR") or "",
            os.path.expanduser("~/.matplotlib"),
            os.path.expanduser("~/.cache/matplotlib"),
            os.path.expanduser("~/.cache/fontconfig"),
            os.path.expanduser("~/.cache/pyproj"),
        ]
        for raw_extra in extra_candidates:
            if not raw_extra:
                continue
            try:
                norm_extra = os.path.normcase(os.path.realpath(raw_extra))
            except Exception:
                continue
            if norm_extra and norm_extra not in allowed_roots:
                allowed_roots.append(norm_extra)

    def _raw_path(target):
        if target is None or isinstance(target, int):
            return None
        try:
            raw = os.fspath(target)
        except TypeError:
            return None
        if isinstance(raw, bytes):
            try:
                raw = os.fsdecode(raw)
            except Exception:
                return None
        if not isinstance(raw, str) or not raw:
            return None
        return raw

    def _hits_protected(target):
        raw = _raw_path(target)
        if raw is None:
            return None
        try:
            resolved = os.path.normcase(os.path.realpath(raw))
        except Exception:
            return None
        if resolved == protected or resolved.startswith(protected + sep):
            return raw
        return None

    def _hits_jail(target):
        if not workspace_jail or jail_attempts_sink is None:
            return None
        raw = _raw_path(target)
        if raw is None:
            return None
        low = raw.strip().lower()
        if low in {"/dev/null", "nul", "con", "prn", "aux"}:
            return None
        try:
            resolved = os.path.normcase(os.path.realpath(raw))
        except Exception:
            return None
        for root in allowed_roots:
            if resolved == root or resolved.startswith(root + sep):
                return None
        if temp_root and ws_temp_bucket and resolved.startswith(temp_root + sep):
            rel = resolved[len(temp_root) + 1 :].split(sep)
            if rel and rel[0] != ws_temp_bucket:
                return None
        return raw

    orig_open = builtins.open
    orig_io_open = io.open
    orig_os_open = os.open
    orig_remove = os.remove
    orig_unlink = os.unlink
    orig_rmdir = os.rmdir
    orig_rename = os.rename
    orig_replace = os.replace
    orig_chmod = os.chmod

    def _deny(raw_path, op):
        attempts_sink.append(str(raw_path))
        raise PermissionError(f"受保护取证目录 `.gis_agent/` 禁止 {op}: {raw_path}")

    def _deny_jail(raw_path, op):
        jail_attempts_sink.append(str(raw_path))
        raise PermissionError(f"工作区路径监狱禁止写/删越界路径 ({op}): {raw_path}")

    def _is_exact_temp_root(target):
        if not temp_root:
            return False
        raw = _raw_path(target)
        if raw is None:
            return False
        try:
            return os.path.normcase(os.path.realpath(raw)) == temp_root
        except Exception:
            return False

    def _check_write_target(target, op):
        hit = _hits_protected(target)
        if hit is not None:
            _deny(hit, op)
        jail_hit = _hits_jail(target)
        if jail_hit is not None:
            _deny_jail(jail_hit, op)

    def _guard_open(file, mode="r", *args, **kwargs):
        m = str(mode or "r")
        if any(ch in m for ch in ("w", "a", "x", "+")):
            # Python 3.12 tempfile.NamedTemporaryFile 会传 (dir=temp_root, opener=...)；
            # 真正创建文件时 opener 仍会经过 _guard_os_open 校验完整文件路径。
            if not (kwargs.get("opener") is not None and _is_exact_temp_root(file)):
                _check_write_target(file, f"open({m!r})")
        return orig_open(file, mode, *args, **kwargs)

    def _guard_io_open(file, mode="r", *args, **kwargs):
        m = str(mode or "r")
        if any(ch in m for ch in ("w", "a", "x", "+")):
            if not (kwargs.get("opener") is not None and _is_exact_temp_root(file)):
                _check_write_target(file, f"io.open({m!r})")
        return orig_io_open(file, mode, *args, **kwargs)

    _OS_WRITE_FLAGS = (
        getattr(os, "O_WRONLY", 1)
        | getattr(os, "O_RDWR", 2)
        | getattr(os, "O_CREAT", 0)
        | getattr(os, "O_TRUNC", 0)
        | getattr(os, "O_APPEND", 0)
    )

    def _guard_os_open(path, flags, *args, **kwargs):
        if int(flags) & _OS_WRITE_FLAGS:
            _check_write_target(path, "os.open(write)")
        return orig_os_open(path, flags, *args, **kwargs)

    def _guard_unary(orig_fn, op_name):
        def _wrapped(path, *args, **kwargs):
            _check_write_target(path, op_name)
            return orig_fn(path, *args, **kwargs)
        return _wrapped

    def _guard_binary(orig_fn, op_name):
        def _wrapped(src, dst, *args, **kwargs):
            _check_write_target(src, op_name)
            _check_write_target(dst, op_name)
            return orig_fn(src, dst, *args, **kwargs)
        return _wrapped

    builtins.open = _guard_open
    io.open = _guard_io_open
    os.open = _guard_os_open
    os.remove = _guard_unary(orig_remove, "os.remove")
    os.unlink = _guard_unary(orig_unlink, "os.unlink")
    os.rmdir = _guard_unary(orig_rmdir, "os.rmdir")
    os.chmod = _guard_unary(orig_chmod, "os.chmod")
    os.rename = _guard_binary(orig_rename, "os.rename")
    os.replace = _guard_binary(orig_replace, "os.replace")

    def _restore():
        builtins.open = orig_open
        io.open = orig_io_open
        os.open = orig_os_open
        os.remove = orig_remove
        os.unlink = orig_unlink
        os.rmdir = orig_rmdir
        os.chmod = orig_chmod
        os.rename = orig_rename
        os.replace = orig_replace

    return _restore


def _install_io_engine(engine):
    """把 geopandas 的默认 I/O 引擎改绑到 engine（DAIR-576 F1）。

    geopandas 0.13 的 ``_check_engine`` 在 ``engine is None`` 时硬编码优先 fiona；
    fiona>=1.9 移除了 ``fiona.path``，于是 import 全绿而 ``read_file``/``to_file``
    必崩。这里只改默认值：调用方显式传 ``engine=`` 时仍按调用方的选择走。
    """
    try:
        import geopandas.io.file as _gfile
    except Exception:
        return
    original = getattr(_gfile, "_check_engine", None)
    if original is None:
        return
    write_supported = callable(getattr(_gfile, "_to_file_pyogrio", None))

    def _check_engine(name, func):
        if name is None and (write_supported or "read" in str(func).lower()):
            name = engine
        return original(name, func)

    _gfile._check_engine = _check_engine


_src_dir = os.getenv("GIS_CLI_SRC_DIR") or ""
if _src_dir and _src_dir not in sys.path:
    sys.path.insert(0, _src_dir)

_ORIG_OS_OPEN = os.open
_ORIG_OS_MAKEDIRS = os.makedirs
_ACTIVE_WORKSPACE = os.getenv("GIS_WORKSPACE") or ""


def _trusted_primitive_sidecar_append(path, data):
    """仅允许 gis_cli.primitives.base 以 O_APPEND 方式向当前 workspace/.gis_agent/primitive_events.jsonl 追加事件（DAIR-585 #1）。"""
    p = os.path.realpath(os.path.abspath(os.fspath(path)))
    if os.path.basename(p).lower() != "primitive_events.jsonl":
        raise PermissionError("sidecar appender only allows primitive_events.jsonl")
    parent = os.path.realpath(os.path.dirname(p))
    if os.path.basename(parent).lower() != ".gis_agent":
        raise PermissionError("sidecar appender only allows .gis_agent/primitive_events.jsonl")
    ws = _ACTIVE_WORKSPACE or os.getenv("GIS_WORKSPACE") or ""
    if not ws:
        raise PermissionError("sidecar appender requires an active workspace")
    expected_parent = os.path.realpath(os.path.join(ws, ".gis_agent"))
    if os.path.normcase(parent) != os.path.normcase(expected_parent):
        raise PermissionError(
            f"sidecar appender restricted to active workspace .gis_agent ({expected_parent}), got {parent}"
        )
    _ORIG_OS_MAKEDIRS(parent, exist_ok=True)
    flags = os.O_WRONLY | os.O_CREAT | os.O_APPEND
    if hasattr(os, "O_BINARY"):
        flags |= os.O_BINARY
    fd = _ORIG_OS_OPEN(p, flags, 0o644)
    try:
        os.write(fd, data)
    finally:
        os.close(fd)


sys._gis_fast_geo_sidecar_append = _trusted_primitive_sidecar_append

_io_engine = os.getenv("GIS_FAST_IO_ENGINE") or ""
if _io_engine:
    _install_io_engine(_io_engine)


_namespace = _namespace()

for _line in sys.stdin:
    _line = _line.strip()
    if not _line:
        continue
    try:
        req = json.loads(_line)
    except Exception:
        continue
    if req.get("shutdown"):
        _send({"id": req.get("id"), "shutdown": True})
        break
    if req.get("reset"):
        _namespace = _namespace()
        _send({"id": req.get("id"), "reset": True})
        continue

    code = str(req.get("code") or "")
    workspace = req.get("workspace") or None
    req_jail = bool(req.get("workspace_jail", True))
    started = time.time()
    out, err = io.StringIO(), io.StringIO()
    old_out, old_err = sys.stdout, sys.stderr
    sys.stdout, sys.stderr = out, err
    _result = None
    ok = True
    error = None
    tamper_attempts = []
    jail_attempts = []
    _restore_guard = None
    try:
        if workspace:
            _ACTIVE_WORKSPACE = str(workspace)
            os.environ["GIS_WORKSPACE"] = str(workspace)
            try:
                os.chdir(workspace)
            except Exception:
                pass
            _restore_guard = _make_gis_agent_guard(
                workspace,
                tamper_attempts,
                jail_attempts_sink=jail_attempts,
                workspace_jail=req_jail,
            )
        exec(compile(code, "<fast_geo>", "exec"), _namespace, _namespace)
    except BaseException as exc:  # noqa: BLE001 - 用户代码什么都可能抛
        ok = False
        error = {
            "type": type(exc).__name__,
            "message": str(exc),
            "traceback": traceback.format_exc(),
        }
    finally:
        if _restore_guard is not None:
            try:
                _restore_guard()
            except Exception:
                pass
        sys.stdout, sys.stderr = old_out, old_err
    _send(
        {
            "id": req.get("id"),
            "ok": ok,
            "stdout": out.getvalue(),
            "stderr": err.getvalue(),
            "result": _result,
            "error": error,
            "duration_ms": int((time.time() - started) * 1000),
            "tamper_attempts": tamper_attempts[:20],
            "jail_attempts": jail_attempts[:20],
        }
    )
'''

#: ModuleNotFoundError 时的补充提示：模型常常以为是路径/环境问题，
#: 实际是这条通道的解释器没装地理栈。
_MODULE_HINT = (
    "FastGeoRunner 所用解释器缺少该模块。可改用 arcpy 实现，或设置 "
    "GIS_FAST_PYTHON 指向已安装 geopandas/shapely/rasterio 的 Python。"
)


class FastGeoRunner:
    """Persistent, arcpy-free Python execution channel."""

    def __init__(
        self,
        *,
        workspace: str | Path,
        python_executable: str | None = None,
        state_dir: str | Path | None = None,
        exec_timeout: float = 120.0,
        startup_timeout: float = 30.0,
        workspace_jail: bool = True,
    ):
        self.workspace = Path(workspace)
        self.python_executable = (
            python_executable or os.getenv("GIS_FAST_PYTHON") or os.getenv("S8_GEO_PYTHON") or ""
        )
        self.state_dir = Path(state_dir) if state_dir else self.workspace / ".gis_agent" / "fast_geo"
        self.exec_timeout = float(exec_timeout or 120.0)
        self.startup_timeout = float(startup_timeout or 30.0)
        self.workspace_jail = bool(workspace_jail)

        self.last_backend = "none"
        self._proc: subprocess.Popen[str] | None = None
        #: worker 启动时被强制给 geopandas 的默认 I/O 引擎（None = 默认引擎可用）。
        self._io_engine: str | None = None
        self._io_engine_resolved = False
        self._lock = threading.Lock()
        self._lines: queue.Queue[str] = queue.Queue()
        self._stderr_tail: list[str] = []
        self._reader: threading.Thread | None = None
        self._err_reader: threading.Thread | None = None
        self._seq = 0
        self._prewarm_thread: threading.Thread | None = None
        self._prewarm_started = False
        self._shutdown = False
        self._state = "idle"

    # ---------------------------------------------------------------- 生命周期
    def prewarm(self) -> bool:
        """后台启动 worker（幂等）。已在跑时返回 False。"""
        if self._shutdown:
            return False
        if self._proc is not None and self._proc.poll() is None:
            return False
        with self._lock:
            if self._prewarm_started:
                return False
            self._prewarm_started = True
            self._state = "starting"
            self._prewarm_thread = threading.Thread(
                target=self._start_quietly, name="gis-agent-fast-geo-prewarm", daemon=True
            )
            self._prewarm_thread.start()
            return True

    def _start_quietly(self) -> None:
        try:
            with self._lock:
                self._ensure_worker_locked()
        except Exception as exc:  # pragma: no cover - 预热失败不影响主流程
            logger.warning("fast_geo prewarm failed: %s", exc)

    def wait_prewarm(self, timeout: float | None = None) -> None:
        thread = self._prewarm_thread
        if thread is not None and thread.is_alive():
            thread.join(timeout)

    def _ensure_worker_locked(self) -> subprocess.Popen[str]:
        proc = self._proc
        if proc is not None and proc.poll() is None:
            return proc
        if not self._io_engine_resolved:
            if self.python_executable:
                self._io_engine = _io_engine_for(_probe_python(self.python_executable))
            else:
                self.python_executable, self._io_engine = resolve_fast_python(
                    state_dir=self.state_dir
                )
            self._io_engine_resolved = True
        self._lines = queue.Queue()
        self._stderr_tail = []
        creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0
        env = dict(os.environ)
        env.setdefault("PYTHONIOENCODING", "utf-8")
        env.setdefault("PYTHONUNBUFFERED", "1")
        env["GIS_CLI_SRC_DIR"] = str(Path(__file__).resolve().parents[2])
        env["GIS_WORKSPACE"] = str(self.workspace)
        # 默认引擎坏、pyogrio 可用时，让 worker 把 geopandas 的默认 I/O 改绑到 pyogrio。
        if self._io_engine:
            env["GIS_FAST_IO_ENGINE"] = self._io_engine
        else:
            env.pop("GIS_FAST_IO_ENGINE", None)
        # 不要把 arcpy 相关的启动钩子带进轻量通道。
        env.pop("ARCGIS_PRO_PYTHON", None)
        # 隔离系统残留的旧 PROJ/GDAL 环境变量（例如 PostgreSQL PostGIS 的旧 proj.db 会导致 rasterio/pyogrio 崩溃）。
        py_prefix = os.path.normcase(str(Path(self.python_executable).resolve().parent.parent))
        for geo_env in ("PROJ_LIB", "PROJ_DATA", "GDAL_DATA"):
            raw_val = env.get(geo_env)
            if raw_val and not os.path.normcase(os.path.abspath(raw_val)).startswith(py_prefix):
                env.pop(geo_env, None)
        proc = subprocess.Popen(
            [self.python_executable, "-u", "-c", _WORKER_SCRIPT],
            cwd=str(self.workspace),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
            env=env,
            creationflags=creationflags,
        )
        self._proc = proc
        self._reader = threading.Thread(
            target=self._read_stdout, args=(proc, self._lines), name="gis-agent-fast-geo-out", daemon=True
        )
        self._reader.start()
        self._err_reader = threading.Thread(
            target=self._read_stderr, args=(proc,), name="gis-agent-fast-geo-err", daemon=True
        )
        self._err_reader.start()
        self._state = "ready"
        self.last_backend = "fast_geo"
        logger.debug("fast_geo worker started: %s (pid=%s)", self.python_executable, proc.pid)
        return proc

    @staticmethod
    def _read_stdout(proc: subprocess.Popen[str], sink: queue.Queue[str]) -> None:
        try:
            for line in proc.stdout or ():
                sink.put(line)
        except Exception:  # pragma: no cover - 管道关闭
            pass

    def _read_stderr(self, proc: subprocess.Popen[str]) -> None:
        try:
            for line in proc.stderr or ():
                self._stderr_tail.append(line.rstrip())
                if len(self._stderr_tail) > 40:
                    del self._stderr_tail[: len(self._stderr_tail) - 40]
        except Exception:  # pragma: no cover
            pass

    def _kill_locked(self) -> None:
        proc = self._proc
        self._proc = None
        self._state = "idle"
        if proc is None:
            return
        try:
            if proc.poll() is None:
                proc.kill()
        except Exception:
            pass
        try:
            proc.wait(timeout=5)
        except Exception:
            pass

    def restart(self) -> None:
        with self._lock:
            self._kill_locked()
            self._prewarm_started = False
            try:
                self._ensure_worker_locked()
            except Exception as exc:  # pragma: no cover
                logger.warning("fast_geo restart failed: %s", exc)

    def reset(self) -> None:
        """清空持久命名空间（任务之间复用进程，但不复用变量）。"""
        with self._lock:
            proc = self._proc
            if proc is None or proc.poll() is not None:
                return
            self._seq += 1
            try:
                self._write_locked({"id": self._seq, "reset": True})
            except Exception:
                self._kill_locked()

    def shutdown(self) -> None:
        self._shutdown = True
        self.wait_prewarm(timeout=10)
        with self._lock:
            proc = self._proc
            if proc is not None and proc.poll() is None:
                try:
                    self._seq += 1
                    self._write_locked({"id": self._seq, "shutdown": True})
                except Exception:
                    pass
                try:
                    proc.wait(timeout=2)
                except Exception:
                    pass
            self._kill_locked()

    # ---------------------------------------------------------------- 执行
    def run(
        self,
        code: str,
        *,
        timeout: float | None = None,
        workspace: str | Path | None = None,
        workspace_jail: bool | None = None,
    ) -> ExecResult:
        timeout = float(timeout or self.exec_timeout)
        ws = str(workspace or self.workspace)
        use_jail = self.workspace_jail if workspace_jail is None else bool(workspace_jail)
        if self._shutdown:
            return ExecResult(
                ok=False,
                error={"type": "FastGeoUnavailable", "message": "runner already shut down"},
            )
        with self._lock:
            try:
                proc = self._ensure_worker_locked()
            except Exception as exc:
                self._state = "unavailable"
                return ExecResult(
                    ok=False,
                    error={
                        "type": "FastGeoUnavailable",
                        "message": f"无法启动轻量执行通道（{self.python_executable}）：{exc}",
                    },
                )
            self._seq += 1
            rid = self._seq
            try:
                self._write_locked(
                    {"id": rid, "code": code, "workspace": ws, "workspace_jail": use_jail}
                )
            except Exception as exc:
                self._kill_locked()
                return ExecResult(
                    ok=False,
                    error={"type": "FastGeoWorkerExited", "message": f"写入 worker 失败：{exc}"},
                )
            return self._await_locked(proc, rid, timeout)

    def _write_locked(self, payload: dict[str, Any]) -> None:
        proc = self._proc
        if proc is None or proc.stdin is None:
            raise RuntimeError("worker is not running")
        proc.stdin.write(json.dumps(payload, ensure_ascii=False) + "\n")
        proc.stdin.flush()

    def _await_locked(self, proc: subprocess.Popen[str], rid: int, timeout: float) -> ExecResult:
        deadline = time.monotonic() + timeout
        while True:
            left = deadline - time.monotonic()
            if left <= 0:
                self._kill_locked()
                return ExecResult(
                    ok=False,
                    error={
                        "type": "TimeoutExpired",
                        "message": f"FastGeoRunner 执行超过 {timeout:.0f}s，worker 已重启",
                        "traceback": "",
                        "kernel_wedged": True,
                    },
                    interrupted=True,
                    kernel_wedged=True,
                )
            try:
                line = self._lines.get(timeout=min(left, 0.5))
            except queue.Empty:
                if proc.poll() is not None:
                    detail = "\n".join(self._stderr_tail[-8:])
                    self._kill_locked()
                    return ExecResult(
                        ok=False,
                        error={
                            "type": "FastGeoWorkerExited",
                            "message": f"轻量执行进程退出（exit={proc.returncode}）：{detail[-800:]}",
                        },
                    )
                continue
            try:
                response = json.loads(line)
            except Exception:
                continue
            if response.get("id") != rid:
                continue
            error = response.get("error")
            if error and error.get("type") == "ModuleNotFoundError":
                error = dict(error)
                error["message"] = f"{error.get('message')}；{_MODULE_HINT}"
            return ExecResult(
                ok=bool(response.get("ok")),
                stdout=str(response.get("stdout") or ""),
                stderr=str(response.get("stderr") or ""),
                result=response.get("result"),
                error=error,
                duration_ms=int(response.get("duration_ms") or 0),
                display_images=[],
                tamper_attempts=list(response.get("tamper_attempts") or []),
                jail_attempts=list(response.get("jail_attempts") or []),
            )

    def execute(self, code: str, *, timeout: float = 120.0, workspace: str | None = None) -> ExecResult:
        """Kernel-compatible alias（catalog scanner 等调用方共用）。"""
        return self.run(code, timeout=timeout, workspace=workspace)

    def refute(self, template: str, params: dict[str, Any], *, timeout: float = 60.0) -> dict[str, Any]:
        """在轻量通道里执行确定性反证模板（DAIR-565 §2.3）。

        模板脚本只读已量测事实/数据文件，0 次模型 rollout；任何执行失败都回
        ``verdict=None``（inconclusive），调用方不得把它当通过。
        """
        from ..review.refutation import run_in_runner

        return run_in_runner(self, template, params, timeout=timeout)

    # ---------------------------------------------------------------- 状态
    @property
    def backend(self) -> str:
        return self.last_backend

    @property
    def io_engine(self) -> str | None:
        """worker 被强制使用的 geopandas 默认 I/O 引擎（None = 默认引擎可用）。"""
        return self._io_engine

    @property
    def backends(self) -> set[str]:
        """这条通道能跑的后端（OpenGeo/pyogrio/rasterio 栈同时满足 gdal 配方）。"""
        return {"fast_geo", "gdal"}

    @property
    def kernel_state(self) -> str:
        return self._state

    def kernel_log_path(self) -> Path | None:
        return None
