# -*- coding: utf-8 -*-
"""Stage 5a：双引擎路由 / FastGeoRunner / 去封装税 / 0.85 deadline 的无 ArcPy 验收。"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import pytest

from gis_cli.engine.runner import _resolve_run_deadline, build_engine
from gis_cli.runtime.fast_geo_runner import FastGeoRunner
from gis_cli.runtime.kernel import ExecResult
from gis_cli.runtime.router import (
    DualEngineRunner,
    RouterMode,
    classify_engine,
    is_arcpy_exclusive,
)


class _FakeRunner:
    def __init__(self, *, wedged: bool = False) -> None:
        self.calls: list[str] = []
        self.wedged = wedged
        self.exec_timeout = 120.0

    def run(self, code: str, *, timeout=None, workspace=None) -> ExecResult:
        self.calls.append(code)
        return ExecResult(
            ok=not self.wedged,
            result={"channel": "arcpy"},
            error={"type": "TimeoutExpired", "message": "wedged"} if self.wedged else None,
            kernel_wedged=self.wedged,
        )

    def execute(self, code: str, *, timeout: float = 120.0, workspace=None) -> ExecResult:
        return self.run(code, timeout=timeout, workspace=workspace)

    def prewarm(self) -> bool:
        return False

    def wait_prewarm(self, timeout=None) -> None:
        return None

    def reset(self) -> None:
        return None

    def restart(self) -> None:
        return None

    def shutdown(self) -> None:
        return None

    @property
    def backends(self) -> set[str]:
        return {"arcpy"}

    kernel_state = "idle"
    kernel_notice = ""

    def kernel_log_path(self):
        return None


class _FakeFast(_FakeRunner):
    @property
    def backends(self) -> set[str]:
        return {"fast_geo"}


# ---------------------------------------------------------------- 路由判据
@pytest.mark.parametrize(
    "code,expected",
    [
        ("import geopandas as gpd\nprint(1)", "fast_geo"),
        ("import arcpy\nprint(1)", "arcpy"),
        ("from arcpy import da", "arcpy"),
        ("out = 'x.gdb'", "arcpy"),
        ("arcpy.mp.ArcGISProject('a.aprx')", "arcpy"),
    ],
)
def test_classify_engine(code: str, expected: str) -> None:
    target, _reason = classify_engine(code, mode=RouterMode.NORMAL)
    assert target == expected


def test_exclusive_markers() -> None:
    assert is_arcpy_exclusive("arcpy.management.CreateFileGDB('x', 'a.gdb')")
    assert not is_arcpy_exclusive("import arcpy\narcpy.Project_management(a, b, sr)")


def test_dual_runner_routes_and_degrades() -> None:
    arcpy = _FakeRunner()
    fast = _FakeFast()
    runner = DualEngineRunner(
        workspace=Path("."), arcpy_runner=arcpy, fast_runner=fast
    )

    runner.run("print(1)")
    assert fast.calls == ["print(1)"]
    assert arcpy.calls == []

    runner.run("import arcpy\narcpy.Project_management(a, b, sr)")
    assert len(arcpy.calls) == 1
    assert runner.mode is RouterMode.NORMAL

    # 内核 wedge → 降级；后续非独占 arcpy 代码 0.1s 拦截，不再进内核
    arcpy.wedged = True
    runner.run("import arcpy\narcpy.Project_management(a, b, sr)")
    assert runner.mode is RouterMode.DEGRADED_FAST_GEO
    calls_before = len(arcpy.calls)
    blocked = runner.run("import arcpy\narcpy.Buffer_analysis(a, b, 10)")
    assert blocked.ok is False
    assert blocked.error["type"] == "ArcpyDegradedBlocked"
    assert len(arcpy.calls) == calls_before

    # 独占任务仍允许走 ArcPy（否则 .gdb/.aprx 类任务无法交付）
    runner.run("arcpy.management.CreateFileGDB('x', 'a.gdb')")
    assert len(arcpy.calls) == calls_before + 1


def test_fast_timeout_does_not_degrade_arcpy() -> None:
    """纯 FastGeo 超时不能废掉 ArcPy 通道（审查打回项 2）。"""
    arcpy = _FakeRunner()
    fast = _FakeFast(wedged=True)
    runner = DualEngineRunner(workspace=Path("."), arcpy_runner=arcpy, fast_runner=fast)

    timed_out = runner.run("import time\ntime.sleep(30)", timeout=1)
    assert timed_out.ok is False
    assert timed_out.kernel_wedged is True
    assert runner.mode is RouterMode.NORMAL

    # 之后的普通 arcpy 代码仍可正常进 ArcPy，不应返回 ArcpyDegradedBlocked
    result = runner.run("import arcpy\nprint(1)")
    assert result.ok is True
    assert len(arcpy.calls) == 1


def test_loop_wedge_record_does_not_mark_arcpy() -> None:
    """loop 的 wedge 记账不得再无条件调用 mark_arcpy_wedged（FastGeo 超时也会走这里）。"""
    from types import SimpleNamespace

    from gis_cli.engine.loop import AgentLoop
    from gis_cli.engine.state import Observation
    from gis_cli.engine.tool_codec import Action

    arcpy = _FakeRunner()
    arcpy.marked = False
    arcpy.mark_arcpy_wedged = lambda: setattr(arcpy, "marked", True)
    stub = SimpleNamespace(
        code_runner=arcpy,
        state=None,
        recorder=None,
        _kernel_wedged_count=0,
        _wedged_actions=set(),
        _emit=lambda *args, **kwargs: None,
    )
    AgentLoop._record_kernel_wedge(
        stub,
        Action(kind="tool", tool="execute_code", args={"code": "print(1)"}),
        Observation(
            ok=False,
            summary="FastGeo timeout",
            error={"type": "TimeoutExpired", "kernel_wedged": True},
        ),
    )
    assert arcpy.marked is False


# ---------------------------------------------------------------- FastGeo 执行
def test_fast_geo_runner_persists_namespace_and_result(tmp_path: Path) -> None:
    runner = FastGeoRunner(workspace=tmp_path, python_executable=sys.executable)
    try:
        first = runner.run("x = 41\nprint('hello')")
        assert first.ok, first.error
        assert "hello" in first.stdout
        second = runner.run("set_result({'x': x + 1})")
        assert second.ok, second.error
        assert second.result == {"x": 42}
    finally:
        runner.shutdown()


def test_fast_geo_runner_timeout_is_wedged_and_recovers(tmp_path: Path) -> None:
    runner = FastGeoRunner(workspace=tmp_path, python_executable=sys.executable)
    try:
        started = time.monotonic()
        timed_out = runner.run("import time\ntime.sleep(30)", timeout=0.5)
        assert timed_out.ok is False
        assert timed_out.kernel_wedged is True
        assert timed_out.error["type"] == "TimeoutExpired"
        assert time.monotonic() - started < 10
        again = runner.run("set_result('alive')")
        assert again.ok, again.error
        assert again.result == "alive"
    finally:
        runner.shutdown()


# ---------------------------------------------------------------- 去封装税 / deadline
def test_prompt_drops_hard_recipe_gate(tmp_path: Path) -> None:
    cfg_dir = tmp_path / "config"
    cfg_dir.mkdir(parents=True)
    (cfg_dir / "llm_config.json").write_text(
        json.dumps({"api_key": "sk-dummy", "base_url": "http://127.0.0.1:9/v1", "model": "dummy"}),
        encoding="utf-8",
    )
    bundle = build_engine(
        workspace=tmp_path, config_path=cfg_dir / "llm_config.json", refresh_catalog=False
    )
    try:
        from gis_cli.engine.state import TaskState

        bundle.loop.state = TaskState(run_id="t", goal="检查", workspace=str(tmp_path))
        prompt = bundle.loop._system_prompt()
        assert "配方执行失败 2 次以内不许改用 execute_code" not in prompt
        assert "配方不是硬性前置" in prompt
        assert "FastGeoRunner" in prompt
        # 软提示仍在：配方可用时优先
        assert "优先 run_recipe" in prompt
    finally:
        bundle.close()


def test_run_deadline_is_85_percent_of_outer_budget(monkeypatch) -> None:
    monkeypatch.delenv("GIS_OUTER_BUDGET_SECONDS", raising=False)
    assert _resolve_run_deadline({"run_deadline_seconds": 100}, {"run_deadline_seconds": 100}) == 85.0
    # 配置文件的显式软截止不打折
    assert _resolve_run_deadline({"run_deadline_seconds": 100}, None) == 100.0
    monkeypatch.setenv("GIS_OUTER_BUDGET_SECONDS", "200")
    assert _resolve_run_deadline({"run_deadline_seconds": 7200}, None) == 170.0
