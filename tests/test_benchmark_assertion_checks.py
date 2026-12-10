# -*- coding: utf-8 -*-
"""benchmark 接线：任务 yaml 的 ``assertions`` → step 级 ``checks``（DAIR-467）。

DAIR-466 的 task4a 真 run 里 ``step_verdict`` 事件 0 次、``task_graph`` 只在 4 次
``update_tasklist`` 那一步变过：runner 把 yaml ``requirements`` 整份交给 loop，
而 task4a 的需求没有 ``checks``，断言路径整轮跑不到。这里的规则是：

* 只挑**类型与廉价检查同名、语义一致**的断言（``ASSERTION_TO_CHECK``）；
* 不做降级推断（``raster_not_constant`` 不投影成 ``raster_exists``）；
* yaml 自己写了 ``checks`` 的任务（DAIR-458 那三条）原样保留，不叠加。
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

_REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_REPO / "benchmark"))

import runner  # noqa: E402  (benchmark/runner.py)
from assertion_checks import ASSERTION_TO_CHECK, checks_from_assertions  # noqa: E402

from gis_cli.engine.loop import AgentLoop, LoopConfig  # noqa: E402
from gis_cli.engine.state import Requirement, TaskState  # noqa: E402
from gis_cli.engine.tool_codec import Action  # noqa: E402
from gis_cli.engine.tools import EngineContext, build_default_registry  # noqa: E402
from gis_cli.trace.recorder import RunRecorder  # noqa: E402

TASKS = _REPO / "benchmark" / "tasks"


def _task(task_id: str) -> dict:
    return runner.load_task(TASKS / f"{task_id}.yaml")


# ------------------------------------------------------------------ 夹具
class _StubVerifier:
    def __init__(self, records: list[dict] | None = None) -> None:
        self._structural_cache = {("cached",): list(records or [])}

    def verify(self, state):
        return {"pass": True, "summary": "ok"}

    def structural_check(self, artifacts):  # pragma: no cover - 调了就说明违约
        raise AssertionError("step_verdict 不许新开内核往返")


class _CountingRunner:
    def __init__(self, result: dict | None = None) -> None:
        self.calls = 0
        self.result = result or {"output": "output/result_data.gdb/year_centers"}

    def run(self, code, timeout=None, workspace=None):
        self.calls += 1
        return SimpleNamespace(
            ok=True, stdout="", stderr="", result=self.result, error=None,
            display_images=[], duration_ms=1,
        )


def _make_loop(tmp_path: Path, records: list[dict] | None = None) -> AgentLoop:
    (tmp_path / "output").mkdir(parents=True, exist_ok=True)
    code_runner = _CountingRunner()
    loop = AgentLoop(
        workspace=tmp_path,
        llm_client=object(),
        registry=build_default_registry(),
        context=EngineContext(workspace=tmp_path, code_runner=code_runner),
        code_runner=code_runner,
        verifier=_StubVerifier(records),
        recorder=RunRecorder("run_bench_checks", tmp_path / ".gis_agent" / "traces"),
        config=LoopConfig(max_turns=3),
        auto_extract_requirements=False,
    )
    loop.state = TaskState(run_id="run_bench_checks", goal="测试", workspace=str(tmp_path))
    loop.context.state = loop.state
    return loop


# ------------------------------------------------------------------ 规则本身
def test_assertion_check_types_are_cheap():
    """转出来的类型必须都在 ``_CHEAP_CHECK_TYPES``，否则单步永远 skipped。"""
    assert ASSERTION_TO_CHECK <= AgentLoop._CHEAP_CHECK_TYPES


def test_no_inference_from_weak_assertions():
    """只转同名同口径的断言：不把「非常量/区间/文件存在」降级成廉价检查。"""
    checks = checks_from_assertions(
        [
            {"type": "raster_not_constant", "path": "output/result_data.gdb/kde_1982_1986"},
            {"type": "raster_stat_between", "path": "output/result_data.gdb/kde_1997_2001",
             "stat": "max", "value": [2.0, 12.0]},
            {"type": "feature_count_between", "path": "output/result_data.gdb/year_centers",
             "value": [18, 20]},
            {"type": "file_exists", "path": "output/成果图/分布中心迁移.jpg"},
            {"type": "crs_wkid", "path": "output/result_data.gdb/county", "value": 4508},
            {"type": "crs_wkid", "path": "output/result_data.gdb/county", "value": 4508},
            {"type": "vector_exists", "path": "input/animal_points.shp"},
        ]
    )
    assert checks == [{"type": "crs_wkid", "path": "output/result_data.gdb/county", "value": 4508}]


def test_task4a_assertions_become_checks():
    """task4a（DAIR-466 的复验任务）原本 4 条需求 0 条 checks，现在至少有 1 条。"""
    requirements = runner.requirements_for_task(_task("gis14_am_task4a_density_migration"))
    derived = [item for item in requirements if item["id"] == "assertions"]
    assert len(derived) == 1, "派生需求必须单独一条，不改动 r1–r4 的口径"
    assert [(check["type"], check["path"]) for check in derived[0]["checks"]] == [
        ("vector_exists", "output/result_data.gdb/year_centers"),
    ]
    for check in derived[0]["checks"]:
        assert check["type"] in AgentLoop._CHEAP_CHECK_TYPES
        assert check["path"].startswith("output/")


def test_requirements_with_checks_are_left_alone():
    """DAIR-458 已写 checks 的任务不叠加派生 checks（同一路径不许判两遍）。"""
    requirements = runner.requirements_for_task(_task("gis14_am_task2b_dem_landcover"))
    assert [item["id"] for item in requirements] == ["r1", "r2", "r3"]
    assert [check["type"] for item in requirements for check in item.get("checks") or []] == [
        "raster_exists", "crs_wkid", "raster_exists", "crs_wkid",
    ]


def _requirements(raw: list[dict]) -> list[Requirement]:
    return [Requirement.from_dict(item) for item in raw]


# ------------------------------------------------- 派生 checks 真的走到 step_verdict
def test_derived_check_reaches_a_step_verdict(tmp_path: Path):
    """task4a 的派生 check 命中产物 + 有事实 → ``checked=1 passed=1``（不是只写在配置里）。"""
    requirements = runner.requirements_for_task(_task("gis14_am_task4a_density_migration"))
    artifact = "output/result_data.gdb/year_centers"
    records = [
        {
            "path": str(tmp_path / artifact),
            "exists": True,
            "kind": "FeatureClass",
            "geom_type": "Point",
            "feature_count": 20,
            "fields": ["YEAR", "X", "Y", "N"],
            "wkid": 32610,
        }
    ]
    loop = _make_loop(tmp_path, records)
    loop.state.requirements = _requirements(requirements)
    loop.state.artifacts = [str(tmp_path / artifact)]

    observation, _ = loop._handle_action(
        Action(kind="tool", tool="execute_code", args={"code": "print('ok')", "description": "分布中心"})
    )

    verdict = observation.data["step_verdict"]
    assert (verdict["checked"], verdict["passed"], verdict["failed"]) == (1, 1, [])
    assert verdict["judged"] == [
        {"req": "assertions", "type": "vector_exists", "path": artifact, "ok": True}
    ]
    assert json.dumps(verdict)


