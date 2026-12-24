# -*- coding: utf-8 -*-
"""双引擎路由：FastGeoRunner 主通道 + ArcPy 按需独占（DAIR-567 5a）。

路由判据只有一条硬边界：**代码是否需要 ArcPy**。
- 显式 ``import arcpy`` / ``from arcpy`` → ArcPy；
- 写 ``.gdb`` / 打开 ``.aprx`` / 用 Network Analyst、Spatial Analyst 等独占 API
  → ArcPy（这些即使不 import 也必须走 ArcPy）；
- 其余（``.shp`` / ``.gpkg`` / ``.geojson`` / ``.tif`` / ``.csv`` / 统计 / 投影）
  → FastGeoRunner。

wedge 降级状态机（衔接 DAIR-562 F3）：
- ArcPy 通道任何一次 ``kernel_wedged``（含 repair 内的超时）→ ``DEGRADED_FAST_GEO``；
- 降级后再次提交**非独占** ArcPy 代码，不再进内核，直接返回 0.1s 的拒绝观察，
  防止同一段代码把整跑预算再吃一遍；
- ``.gdb`` / ``.aprx`` 这类没有替代通道的独占任务仍允许走 ArcPy（否则整类任务
  无法交付），失败由上层熔断处理。
"""

from __future__ import annotations

import logging
import re
from enum import Enum
from pathlib import Path
from typing import Any, Literal

from .code_runner import CodeRunner
from .fast_geo_runner import FastGeoRunner
from .kernel import ExecResult

logger = logging.getLogger(__name__)

__all__ = ["RouterMode", "classify_engine", "is_arcpy_exclusive", "DualEngineRunner"]

_ARCPY_IMPORT = re.compile(r"^\s*(?:import\s+arcpy\b|from\s+arcpy\b)", re.MULTILINE)

#: 即使不 import arcpy 也必须走 ArcPy 的独占标记。命中即不可降级。
_EXCLUSIVE_MARKERS = (
    ".gdb",
    ".aprx",
    "arcpy.mp",
    "ArcGISProject",
    "arcpy.na",
    "NetworkAnalyst",
    "arcpy.sa",
    "SpatialAnalyst",
    "arcpy.ddd",
    "arcpy.ia",
)

_DEGRADED_HINT = (
    "ArcPy 内核本轮已熔断降级（此前发生 kernel_wedged），请改用 "
    "geopandas/pyogrio/shapely/rasterio/pyproj（FastGeoRunner 已就绪）实现；"
    "只有 .gdb/.aprx/Network Analyst/Spatial Analyst 等独占任务才允许再走 ArcPy。"
)


class RouterMode(str, Enum):
    NORMAL = "normal"
    DEGRADED_FAST_GEO = "degraded"


def is_arcpy_exclusive(code: str) -> bool:
    """代码是否只能由 ArcPy 完成（不可降级到 FastGeoRunner）。"""
    text = code or ""
    lowered = text.lower()
    return any(marker.lower() in lowered for marker in _EXCLUSIVE_MARKERS)


def classify_engine(
    code: str,
    *,
    mode: RouterMode,
    prefer_fast_geo: bool = True,
) -> tuple[Literal["fast_geo", "arcpy"], str]:
    """返回 ``(目标通道, 原因)``。纯函数，供测试与 trace 使用。

    ``mode`` 目前不影响目标通道（降级拦截在 :class:`DualEngineRunner` 里做），
    但保留参数是为了让调用方在 trace 里能记下当时的模式。
    """
    if not prefer_fast_geo:
        return "arcpy", "fast_geo disabled"
    if _ARCPY_IMPORT.search(code or ""):
        return "arcpy", "import arcpy"
    if is_arcpy_exclusive(code or ""):
        return "arcpy", "arcpy-exclusive API/path"
    return "fast_geo", "pure python / open geostack"


class DualEngineRunner:
    """``CodeRunner``-compatible facade that routes between two channels."""

    def __init__(
        self,
        *,
        workspace: str | Path,
        python_executable: str | None = None,
        state_dir: str | Path | None = None,
        exec_timeout: float = 120.0,
        allow_subprocess_fallback: bool = True,
        prefer_fast_geo: bool = True,
        fast_python_executable: str | None = None,
        arcpy_runner: Any | None = None,
        fast_runner: Any | None = None,
        workspace_jail: bool = True,
    ):
        self.workspace = Path(workspace)
        self.prefer_fast_geo = bool(prefer_fast_geo)
        self.workspace_jail = bool(workspace_jail)
        self.arcpy = arcpy_runner or CodeRunner(
            workspace=self.workspace,
            python_executable=python_executable,
            state_dir=state_dir,
            exec_timeout=exec_timeout,
            allow_subprocess_fallback=allow_subprocess_fallback,
        )
        self.fast = fast_runner or FastGeoRunner(
            workspace=self.workspace,
            python_executable=fast_python_executable,
            state_dir=(Path(state_dir) / "fast_geo") if state_dir else None,
            exec_timeout=exec_timeout,
            workspace_jail=self.workspace_jail,
        )
        self.exec_timeout = float(exec_timeout or 120.0)
        self._mode = RouterMode.NORMAL
        self.last_backend = "none"

    # ---------------------------------------------------------------- 状态机
    @property
    def mode(self) -> RouterMode:
        return self._mode

    def mark_arcpy_wedged(self) -> None:
        if self._mode is not RouterMode.DEGRADED_FAST_GEO:
            logger.warning("arcpy kernel wedged: switching router to DEGRADED_FAST_GEO")
        self._mode = RouterMode.DEGRADED_FAST_GEO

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
        target, reason = classify_engine(
            code, mode=self._mode, prefer_fast_geo=self.prefer_fast_geo
        )
        if target == "arcpy":
            exclusive = is_arcpy_exclusive(code)
            if self._mode is RouterMode.DEGRADED_FAST_GEO and not exclusive:
                self.last_backend = "arcpy_blocked"
                # DAIR-583 P0-2：DEGRADED 拒绝是零执行策略拦截，不是内核超时挂死，严禁置 kernel_wedged=True。
                return ExecResult(
                    ok=False,
                    error={
                        "type": "ArcpyDegradedBlocked",
                        "message": _DEGRADED_HINT,
                        "reason": reason,
                        "degraded_refusal": True,
                        "kernel_wedged": False,
                    },
                    kernel_wedged=False,
                )
            result = self.arcpy.run(code, timeout=timeout, workspace=ws)
            self.last_backend = "arcpy"
            if getattr(result, "kernel_wedged", False):
                self.mark_arcpy_wedged()
            return result
        if isinstance(self.fast, FastGeoRunner):
            result = self.fast.run(
                code,
                timeout=timeout,
                workspace=ws,
                workspace_jail=self.workspace_jail if workspace_jail is None else bool(workspace_jail),
            )
        else:
            result = self.fast.run(code, timeout=timeout, workspace=ws)
        self.last_backend = "fast_geo"
        return result

    def execute(self, code: str, *, timeout: float = 120.0, workspace: str | None = None) -> ExecResult:
        return self.run(code, timeout=timeout, workspace=workspace)

    # ---------------------------------------------------------------- 生命周期
    def prewarm(self) -> bool:
        """只预热 FastGeo worker；ArcPy 首次命中时才懒启动（省 11~18s）。"""
        if self.prefer_fast_geo:
            return self.fast.prewarm()
        return self.arcpy.prewarm()

    def wait_prewarm(self, timeout: float | None = None) -> None:
        self.fast.wait_prewarm(timeout)

    def reset(self) -> None:
        self.fast.reset()
        self.arcpy.reset()

    def restart(self) -> None:
        self.fast.restart()
        self.arcpy.restart()

    def shutdown(self) -> None:
        for runner in (self.fast, self.arcpy):
            try:
                runner.shutdown()
            except Exception:  # pragma: no cover - 关闭失败不影响退出
                pass

    # ---------------------------------------------------------------- 兼容属性
    @property
    def backend(self) -> str:
        return self.last_backend

    @property
    def backends(self) -> set[str]:
        names = set(getattr(self.arcpy, "backends", set()) or set())
        names |= set(getattr(self.fast, "backends", set()) or set())
        return names

    @property
    def kernel_state(self) -> str:
        return str(getattr(self.arcpy, "kernel_state", "idle"))

    @property
    def kernel_notice(self) -> str:
        return str(getattr(self.arcpy, "kernel_notice", ""))

    def kernel_log_path(self) -> Path | None:
        try:
            return self.arcpy.kernel_log_path()
        except Exception:
            return None
