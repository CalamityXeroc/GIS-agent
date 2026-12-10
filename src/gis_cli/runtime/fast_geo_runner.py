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

__all__ = ["FastGeoRunner", "FAST_GEO_MODULES", "discover_fast_python"]

#: 探测「这个解释器是不是装了轻量地理栈」的最小导入集。
_PROBE_CODE = "import geopandas, shapely, pyogrio"


def _candidate_pythons() -> list[str]:
    """候选解释器（去重、保序）：当前解释器 → PATH → 常见用户级安装。"""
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

    _add(sys.executable)
    _add(shutil.which("python"))
    _add(shutil.which("python3"))
    local = os.getenv("LOCALAPPDATA")
    if local:
        for pattern in ("Programs/Python/Python3*/python.exe", "Programs/Python/Python3*/*/python.exe"):
            for path in sorted(glob.glob(os.path.join(local, pattern)), reverse=True):
                _add(path)
    return out


def _probe_python(path: str, *, timeout: float = 20.0) -> bool:
    try:
        proc = subprocess.run(
            [path, "-c", _PROBE_CODE],
            capture_output=True,
            timeout=timeout,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0,
        )
        return proc.returncode == 0
    except Exception:
        return False


def discover_fast_python(
    *,
    explicit: str | None = None,
    state_dir: str | Path | None = None,
) -> str:
    """找一个装了 geopandas/shapely/pyogrio 的解释器；找不到退回当前解释器。

    结果缓存到 ``state_dir/fast_python.json``：探测本身要 1~2s，但每个工作区
    只付一次。显式参数与环境变量优先，且不写缓存（调用方自己的选择）。
    """
    if explicit:
        return explicit
    env_value = os.getenv("GIS_FAST_PYTHON")
    if env_value:
        return env_value
    cache = Path(state_dir) / "fast_python.json" if state_dir else None
    if cache is not None:
        try:
            cached = json.loads(cache.read_text(encoding="utf-8")).get("python")
            if cached and Path(cached).exists():
                return str(cached)
        except Exception:
            pass
    chosen = sys.executable
    for candidate in _candidate_pythons():
        if _probe_python(candidate):
            chosen = candidate
            break
    if cache is not None and chosen != sys.executable:
        try:
            cache.parent.mkdir(parents=True, exist_ok=True)
            cache.write_text(json.dumps({"python": chosen}), encoding="utf-8")
        except Exception:
            pass
    return chosen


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
    started = time.time()
    out, err = io.StringIO(), io.StringIO()
    old_out, old_err = sys.stdout, sys.stderr
    sys.stdout, sys.stderr = out, err
    _result = None
    ok = True
    error = None
    try:
        if workspace:
            try:
                os.chdir(workspace)
            except Exception:
                pass
        exec(compile(code, "<fast_geo>", "exec"), _namespace, _namespace)
    except BaseException as exc:  # noqa: BLE001 - 用户代码什么都可能抛
        ok = False
        error = {
            "type": type(exc).__name__,
            "message": str(exc),
            "traceback": traceback.format_exc(),
        }
    finally:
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
    ):
        self.workspace = Path(workspace)
        self.python_executable = python_executable or os.getenv("GIS_FAST_PYTHON") or ""
        self.state_dir = Path(state_dir) if state_dir else self.workspace / ".gis_agent" / "fast_geo"
        self.exec_timeout = float(exec_timeout or 120.0)
        self.startup_timeout = float(startup_timeout or 30.0)

        self.last_backend = "none"
        self._proc: subprocess.Popen[str] | None = None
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
        if not self.python_executable:
            self.python_executable = discover_fast_python(state_dir=self.state_dir)
        self._lines = queue.Queue()
        self._stderr_tail = []
        creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0
        env = dict(os.environ)
        env.setdefault("PYTHONIOENCODING", "utf-8")
        env.setdefault("PYTHONUNBUFFERED", "1")
        # 不要把 arcpy 相关的启动钩子带进轻量通道。
        env.pop("ARCGIS_PRO_PYTHON", None)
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
    ) -> ExecResult:
        timeout = float(timeout or self.exec_timeout)
        ws = str(workspace or self.workspace)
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
                self._write_locked({"id": rid, "code": code, "workspace": ws})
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
            )

    def execute(self, code: str, *, timeout: float = 120.0, workspace: str | None = None) -> ExecResult:
        """Kernel-compatible alias（catalog scanner 等调用方共用）。"""
        return self.run(code, timeout=timeout, workspace=workspace)

    # ---------------------------------------------------------------- 状态
    @property
    def backend(self) -> str:
        return self.last_backend

    @property
    def backends(self) -> set[str]:
        """这条通道能跑的后端。不声明 arcpy：含 arcpy 的代码由路由器分流。"""
        return {"fast_geo"}

    @property
    def kernel_state(self) -> str:
        return self._state

    def kernel_log_path(self) -> Path | None:
        return None
