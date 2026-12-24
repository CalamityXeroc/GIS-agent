# -*- coding: utf-8 -*-
"""模块 C GIS 专家原语统一底座（DAIR-579 / Stage 8a DAIR-581）。

核心契约：
1. 顶层零第三方地理包强依赖，确保在仅装核心依赖的 ``.venv`` 中 ``import gis_cli`` 零崩溃；
2. 统一 ``PrimitiveResult`` / ``InvariantCheck`` / ``CrossCheckReport`` 返回 Schema；
3. ``@primitive_entry`` 强制守门：凡存在 ``severity="blocking"`` 且 ``passed=False`` 的
   不变量，或启用并执行的 ``cross_check.passed == False``，一律强制 ``result.ok = False``；
4. 跨进程零竞态溯源落盘：以 ``O_APPEND`` 原子追加至 ``<workspace>/.gis_agent/primitive_events.jsonl``，
   由主进程 ``ProvenanceTracker.sync_primitive_events()`` 归并进 ``provenance.json``。
"""

from __future__ import annotations

import functools
import json
import logging
import os
import sys
import time
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Literal, Sequence, TypeVar

logger = logging.getLogger(__name__)

EngineTag = Literal[
    "fast_geo",
    "whitebox",
    "gdal_cli",
    "pyogrio_gdb_items",
    "pro_osgeo",
    "scipy_pure",
    "pysal",
    "pykrige",
    "networkx",
    "ezdxf",
    "xarray",
    "arcpy",
]

PrimitiveFamily = Literal["C1", "C2", "C3", "C4", "C5", "C6"]

SIDECAR_FILENAME = "primitive_events.jsonl"

_F = TypeVar("_F", bound=Callable[..., "PrimitiveResult"])


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass
class InvariantCheck:
    """单条原语内建物理/数学不变量检验记录。"""

    name: str
    passed: bool
    severity: Literal["blocking", "advisory"] = "blocking"
    blocking_code: str = ""
    claimed: Any = None
    measured: Any = None
    tol: float | None = None
    detail: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class CrossCheckReport:
    """双引擎独立交叉校验报告（仅 cross_check=True 时填充）。"""

    enabled: bool = False
    primary_engine: str = ""
    secondary_engine: str = ""
    metric_name: str = ""
    primary_value: Any = None
    secondary_value: Any = None
    max_rel_diff: float | None = None
    max_abs_diff: float | None = None
    tolerance: float = 0.005
    passed: bool = True
    skipped_reason: str = ""
    detail: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class PrimitiveResult:
    """所有模块 C 专家原语的统一结构化返回值。"""

    ok: bool
    primitive_id: str
    family: PrimitiveFamily
    engine_used: str
    cross_check: CrossCheckReport = field(default_factory=CrossCheckReport)
    outputs: dict[str, str] = field(default_factory=dict)
    diagnostics: dict[str, Any] = field(default_factory=dict)
    invariants_checked: list[InvariantCheck] = field(default_factory=list)
    provenance_ops: list[dict[str, Any]] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    error: dict[str, Any] | None = None
    elapsed_ms: int = 0

    @property
    def blocking_invariant_failures(self) -> list[InvariantCheck]:
        return [c for c in self.invariants_checked if (not c.passed) and c.severity == "blocking"]

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "primitive_id": self.primitive_id,
            "family": self.family,
            "engine_used": self.engine_used,
            "cross_check": self.cross_check.to_dict(),
            "outputs": dict(self.outputs),
            "diagnostics": dict(self.diagnostics),
            "invariants_checked": [c.to_dict() for c in self.invariants_checked],
            "provenance_ops": list(self.provenance_ops),
            "warnings": list(self.warnings),
            "error": dict(self.error) if isinstance(self.error, dict) else self.error,
            "elapsed_ms": self.elapsed_ms,
        }


def resolve_workspace(workspace: str | Path | None = None) -> Path | None:
    """按优先级解析工作区路径：显式参数 → GIS_WORKSPACE 环境变量 → 含 .gis_agent/output 的 CWD。"""
    if workspace is not None and str(workspace).strip():
        return Path(workspace).resolve()
    env_ws = os.getenv("GIS_WORKSPACE")
    if env_ws and env_ws.strip():
        return Path(env_ws).resolve()
    try:
        cwd = Path.cwd().resolve()
        if (cwd / ".gis_agent").is_dir() or (cwd / "output").is_dir():
            return cwd
    except Exception:
        pass
    return None


def normalize_output_path(path: str | Path, workspace: Path | None = None) -> str:
    """规范化输出路径：若位于 workspace 下优先返回 POSIX 相对路径，便于 provenance 与 V-B6 对齐。"""
    p = Path(path)
    if workspace is not None:
        try:
            return p.resolve().relative_to(workspace.resolve()).as_posix()
        except Exception:
            pass
    return p.as_posix()


def enforce_result_contract(result: PrimitiveResult) -> PrimitiveResult:
    """强制执行 PrimitiveResult.ok 铁律：阻断不变量失败或双引擎复核失败一律置 ok=False。"""
    failures = result.blocking_invariant_failures
    cc = result.cross_check
    cc_failed = bool(cc.enabled and (not cc.passed) and (not cc.skipped_reason))
    if failures or cc_failed:
        result.ok = False
        if result.error is None:
            reasons: list[str] = []
            for f in failures:
                reasons.append(f"{f.name}: {f.detail or 'invariant failed'}")
            if cc_failed:
                reasons.append(
                    f"cross_check({cc.primary_engine} vs {cc.secondary_engine}): "
                    f"{cc.detail or f'metric={cc.metric_name} rel_diff={cc.max_rel_diff}'}"
                )
            result.error = {
                "type": "PrimitiveInvariantViolation",
                "message": "；".join(reasons[:4]),
                "blocking_codes": sorted({f.blocking_code for f in failures if f.blocking_code}),
            }
    return result


def missing_dependency_result(
    primitive_id: str,
    family: PrimitiveFamily,
    missing_pkgs: Sequence[str],
    *,
    engine_used: str = "fast_geo",
    hint: str = "",
) -> PrimitiveResult:
    """构造结构化缺包结果，保证无第三方地理栈时绝不抛未捕获 ImportError。"""
    pkgs = [str(p) for p in missing_pkgs if p]
    default_hint = (
        f"当前解释器缺少可选地理包：{', '.join(pkgs)}。"
        '请运行 `python install.py --geo` 建置独立地理栈，或执行 `pip install -e ".[primitives]"`。'
    )
    return PrimitiveResult(
        ok=False,
        primitive_id=primitive_id,
        family=family,
        engine_used=engine_used,
        error={
            "type": "MissingDependency",
            "missing_packages": pkgs,
            "message": f"缺少依赖包: {', '.join(pkgs)}",
            "hint": hint or default_hint,
        },
    )


def _atomic_append_bytes(target: Path, payload: bytes) -> None:
    """优先走 FastGeoRunner 受信 append 钩子，否则直接 O_APPEND 原子追加。"""
    trusted = getattr(sys, "_gis_fast_geo_sidecar_append", None)
    if callable(trusted):
        trusted(target, payload)
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    flags = os.O_WRONLY | os.O_CREAT | os.O_APPEND
    if hasattr(os, "O_BINARY"):
        flags |= os.O_BINARY
    fd = os.open(str(target), flags, 0o644)
    try:
        os.write(fd, payload)
    finally:
        os.close(fd)


def emit_primitive_provenance(
    result: PrimitiveResult,
    workspace: str | Path | None = None,
) -> Path | None:
    """将单次原语执行结果原子追加写入 ``<workspace>/.gis_agent/primitive_events.jsonl``。"""
    ws = resolve_workspace(workspace)
    if ws is None:
        return None
    sidecar = ws / ".gis_agent" / SIDECAR_FILENAME
    norm_outputs = {k: normalize_output_path(v, ws) for k, v in (result.outputs or {}).items() if v}
    record = {
        "event_id": uuid.uuid4().hex,
        "timestamp": _now_iso(),
        "primitive_id": result.primitive_id,
        "family": result.family,
        "engine_used": result.engine_used,
        "ok": bool(result.ok),
        "outputs": norm_outputs,
        "provenance_ops": list(result.provenance_ops or []),
        "invariants_checked": [c.to_dict() for c in (result.invariants_checked or [])],
        "cross_check": result.cross_check.to_dict(),
        "warnings": list(result.warnings or [])[:12],
        "error": result.error,
        "elapsed_ms": int(result.elapsed_ms or 0),
    }
    try:
        line = json.dumps(record, ensure_ascii=False, default=str, separators=(",", ":")) + "\n"
        _atomic_append_bytes(sidecar, line.encode("utf-8"))
        return sidecar
    except Exception as exc:
        logger.debug("emit_primitive_provenance failed (%s): %s", sidecar, exc)
        return None


def sanitize_proj_gdal_env() -> None:
    """隔离指向当前解释器外部的陈旧 PROJ_LIB/PROJ_DATA/GDAL_DATA（防 PostGIS 旧 proj.db 破坏 rasterio/pyogrio）。"""
    prefix = os.path.normcase(os.path.abspath(sys.prefix))
    for var in ("PROJ_LIB", "PROJ_DATA", "GDAL_DATA"):
        val = os.environ.get(var)
        if val and not os.path.normcase(os.path.abspath(val)).startswith(prefix):
            os.environ.pop(var, None)


def primitive_entry(
    primitive_id: str,
    family: PrimitiveFamily,
    *,
    default_engine: str = "fast_geo",
) -> Callable[[_F], _F]:
    """专家原语统一装饰器：自动计时、强制 ok 铁律、捕获缺失依赖并原子落盘血缘。"""

    def _decorator(fn: _F) -> _F:
        @functools.wraps(fn)
        def _wrapped(*args: Any, **kwargs: Any) -> PrimitiveResult:
            t0 = time.monotonic()
            ws = kwargs.get("workspace")
            sanitize_proj_gdal_env()
            try:
                res = fn(*args, **kwargs)
            except ModuleNotFoundError as exc:
                mod = getattr(exc, "name", None) or str(exc)
                res = missing_dependency_result(primitive_id, family, [mod], engine_used=default_engine)
            except Exception as exc:
                res = PrimitiveResult(
                    ok=False,
                    primitive_id=primitive_id,
                    family=family,
                    engine_used=default_engine,
                    error={
                        "type": type(exc).__name__,
                        "message": str(exc),
                    },
                )
            if not res.primitive_id:
                res.primitive_id = primitive_id
            if not res.family:
                res.family = family
            elapsed = int((time.monotonic() - t0) * 1000)
            if res.elapsed_ms <= 0:
                res.elapsed_ms = elapsed
            enforce_result_contract(res)
            emit_primitive_provenance(res, workspace=ws)
            return res

        return _wrapped  # type: ignore[return-value]

    return _decorator


__all__ = [
    "CrossCheckReport",
    "EngineTag",
    "InvariantCheck",
    "PrimitiveFamily",
    "PrimitiveResult",
    "SIDECAR_FILENAME",
    "emit_primitive_provenance",
    "enforce_result_contract",
    "missing_dependency_result",
    "normalize_output_path",
    "primitive_entry",
    "resolve_workspace",
    "sanitize_proj_gdal_env",
]
