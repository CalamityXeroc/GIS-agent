# -*- coding: utf-8 -*-
"""S6-A2 执行前配方预检（一次性软闸）。

DAIR-498 实测事后提示采纳 0/3：提示挂在「本步 ``execute_code`` 已跑完」的
``tool_result`` 上，要采纳就得回头重做该步，模型都选择继续前进。这里把提示挪到
执行**之前**，并钉住五件事：

1. 预检命中 → 内核执行计数 = 0、``ok is True``、hint 含 recipe_id、trace 有
   ``recipe_hint`` 且 ``phase="pre"``；
2. 同一 recipe 第二次提交 → 直接执行（执行计数 +1）、不再拦、不再记 ``recipe_hint``；
3. DAIR-498 的两条误报 description → 无 hint、无 ``recipe_miss``；
4. 无候选 / ``recipe_preflight=False`` → 与 HEAD 一致（执行计数 +1）；
5. 预检回合不产生 ``step_verdict``、不触发 repair。

不需要 ArcGIS：执行器是假的（只数调用次数）。
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from gis_cli.datacatalog.contract import build_contract
from gis_cli.datacatalog.store import DatasetRecord
from gis_cli.engine.loop import AgentLoop, LoopConfig
from gis_cli.engine.state import Requirement, TaskState
from gis_cli.engine.tool_codec import Action
from gis_cli.engine.tools import EngineContext, build_default_registry
from gis_cli.recipes.planner import high_score_candidates, plan_recipes, recipe_miss_candidates
from gis_cli.recipes.store import RecipeLibrary
from gis_cli.trace.recorder import RunRecorder

#: 配方确实该管这一步（造数据闸 + 产物类型闸 + 匹配闸都过）。
DESC_PROJECT = "把县界投影到 4508，输出 output/县界4508.gdb/county"
GOAL_PROJECTION = "把县界投影到 4508 并算面积"
GOAL_NNI = "判断长颈鹿 1982-2001 年的分布模式是聚集、离散还是随机（平均最近邻），并统计羚羊类点位的土地覆盖比例"


class _CountingRunner:
    """只数调用次数的执行器：预检命中时一次都不许被调用。"""

    def __init__(self) -> None:
        self.calls = 0
        self.codes: list[str] = []
        self.backends = {"arcpy"}

    def run(self, code, timeout=None, workspace=None):  # noqa: ARG002 - 与真执行器同签名
        self.calls += 1
        self.codes.append(code)
        return SimpleNamespace(
            ok=True, stdout="", stderr="", result={}, error=None, display_images=[], duration_ms=1
        )


class _ExplodingRepairer:
    """预检回合不该走到修复：真被调用就炸。"""

    def run(self, **_kwargs):  # pragma: no cover - 调了就说明违约
        raise AssertionError("预检回合不许触发 repair")


class _Catalog:
    def __init__(self, records: list[DatasetRecord]) -> None:
        self._records = records

    def list_datasets(self, **_kwargs):
        return list(self._records)

    def counts(self):
        return {"vector": len(self._records)}


class _Verifier:
    def verify(self, state):  # noqa: ARG002 - 只给 finish 用
        return {"pass": True, "summary": "ok"}


def _records(tmp_path: Path) -> list[DatasetRecord]:
    return [
        DatasetRecord(
            path=str(tmp_path / "input" / "县界.shp"),
            kind="vector",
            name="县界",
            wkid=4490,
            crs_name="CGCS2000",
            fields=[{"name": "code", "type": "String", "length": 12}],
        ),
        DatasetRecord(
            path=str(tmp_path / "input" / "animal_points.shp"),
            kind="vector",
            name="animal_points",
            wkid=32610,
            crs_name="WGS_1984_UTM_Zone_10N",
            fields=[{"name": "NAME", "type": "String", "length": 50}],
        ),
        DatasetRecord(
            path=str(tmp_path / "input" / "landcover_clip.tif"),
            kind="raster",
            name="landcover_clip",
            wkid=32610,
            crs_name="WGS_1984_UTM_Zone_10N",
        ),
    ]


def _library() -> RecipeLibrary:
    library = RecipeLibrary(code_runner=_CountingRunner())
    library.load()
    return library


def _make_loop(
    tmp_path: Path,
    goal: str,
    *,
    preflight: bool = True,
    checks: list[dict] | None = None,
) -> tuple[AgentLoop, _CountingRunner]:
    (tmp_path / "output").mkdir(parents=True, exist_ok=True)
    runner = _CountingRunner()
    loop = AgentLoop(
        workspace=tmp_path,
        llm_client=object(),  # 直接调 _handle_action，用不到模型
        registry=build_default_registry(),
        context=EngineContext(workspace=tmp_path, code_runner=runner),
        code_runner=runner,
        catalog=_Catalog(_records(tmp_path)),
        recipes=_library(),
        verifier=_Verifier(),
        recorder=RunRecorder("run_preflight", tmp_path / ".gis_agent" / "traces"),
        config=LoopConfig(max_turns=3, recipe_preflight=preflight),
        auto_extract_requirements=False,
    )
    loop.repairer = _ExplodingRepairer()
    loop.state = TaskState(run_id="run_preflight", goal=goal, workspace=str(tmp_path))
    loop.context.state = loop.state
    loop.state.requirements = []
    if checks is not None:
        loop.state.requirements.append(Requirement(id="r1", text="产出 county", checks=checks))
    return loop, runner


def _exec(loop: AgentLoop, description: str = DESC_PROJECT):
    observation, _ = loop._handle_action(
        Action(kind="tool", tool="execute_code", args={"code": "print('ok')", "description": description})
    )
    return observation


def _trace(tmp_path: Path) -> list[dict]:
    path = tmp_path / ".gis_agent" / "traces" / "run_preflight.jsonl"
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def _events(tmp_path: Path, name: str) -> list[dict]:
    return [event for event in _trace(tmp_path) if event["event"] == name]


# ------------------------------------------------------------------ 验收 1


def test_preflight_blocks_before_execution(tmp_path: Path):
    """命中 → 内核执行计数 = 0、ok is True、hint 含 recipe_id、trace 有 phase="pre"。"""
    loop, runner = _make_loop(tmp_path, GOAL_PROJECTION)
    observation = _exec(loop)

    assert runner.calls == 0, "预检命中时不许执行代码"
    assert observation.ok is True, "预检不是失败：ok 必须保持 True"
    assert "这步有配方 `project_to_crs` 可用" in observation.hint
    assert "重新提交同一段 execute_code 即直接执行" in observation.hint
    # 提示要真能到模型眼前（Observation.to_message 是工具消息的渲染入口）
    assert "这步有配方" in observation.to_message()

    hints = _events(tmp_path, "recipe_hint")
    assert len(hints) == 1
    payload = hints[0]["payload"]
    assert payload["recipe_id"] == "project_to_crs"
    assert payload["phase"] == "pre"
    assert payload["score"] > 0
    # 预检回合没有执行代码 → 没有 recipe_miss（本步没「跳过」配方，是被拦下了）
    assert _events(tmp_path, "recipe_miss") == []
    results = _events(tmp_path, "tool_result")
    assert results and results[-1]["payload"]["ok"] is True


# ------------------------------------------------------------------ 验收 2


def test_second_submit_executes_and_never_blocks_again(tmp_path: Path):
    """同一 recipe 第二次提交 → 直接执行、不再拦、不再记 recipe_hint。"""
    loop, runner = _make_loop(tmp_path, GOAL_PROJECTION)

    first = _exec(loop)
    assert runner.calls == 0 and "这步有配方" in first.hint

    second = _exec(loop)
    assert runner.calls == 1, "第二次提交必须直接执行"
    assert second.hint == "", "同一 recipe 每 run 只拦一次，第二次不许再提示"

    hints = _events(tmp_path, "recipe_hint")
    assert len(hints) == 1 and hints[0]["payload"]["phase"] == "pre"
    # 被提示过之后仍然手写代码 → 这时才记 miss（事后口径，且不再追加提示）
    misses = _events(tmp_path, "recipe_miss")
    assert len(misses) == 1
    assert "project_to_crs" in misses[0]["payload"]["candidates"]


# ------------------------------------------------------------------ 验收 3


@pytest.mark.parametrize(
    "goal, description",
    [
        (GOAL_PROJECTION, "创建 temp_data.gdb 与 result_data.gdb，确认源坐标系"),
        (GOAL_NNI, "用消息解析+独立公式双校核计算NNI"),
    ],
)
def test_dair498_false_alarms_neither_hint_nor_miss(tmp_path: Path, goal: str, description: str):
    """DAIR-498 的两条误报：产物类型判不出来 → 不提示、不记 miss、照常执行。"""
    library = _library()
    plans = plan_recipes(goal, build_contract(_records(tmp_path), tmp_path, []), library)
    # 前提：只看规划分它们是高分候选（否则这个用例证明不了类型闸有效）
    assert high_score_candidates(plans), "前提：该目标应有高分候选"
    assert recipe_miss_candidates(plans, description, library) == []

    loop, runner = _make_loop(tmp_path, goal)
    observation = _exec(loop, description)

    assert runner.calls == 1, "没有候选就该照常执行"
    assert observation.ok is True
    assert observation.hint == ""
    assert _events(tmp_path, "recipe_hint") == []
    assert _events(tmp_path, "recipe_miss") == []


# ------------------------------------------------------------------ 验收 4


def test_no_candidates_matches_head(tmp_path: Path):
    """无候选 → 执行计数 +1、无 hint（与 HEAD 一致）。"""
    loop, runner = _make_loop(tmp_path, "今天心情不错，随便聊聊")
    observation = _exec(loop)

    assert runner.calls == 1
    assert observation.ok is True
    assert observation.hint == ""
    assert _events(tmp_path, "recipe_hint") == []


def test_disabled_preflight_matches_head(tmp_path: Path):
    """``recipe_preflight=False`` → 退回 HEAD：照常执行，提示走事后（phase="post"）。"""
    loop, runner = _make_loop(tmp_path, GOAL_PROJECTION, preflight=False)
    observation = _exec(loop)

    assert runner.calls == 1, "关掉预检必须照常执行"
    assert observation.ok is True
    # HEAD 的行为就是「执行完再提示」，不是「不提示」：hint 在、但 phase 是 post
    assert "这步有配方 `project_to_crs` 可用" in observation.hint
    hints = _events(tmp_path, "recipe_hint")
    assert len(hints) == 1 and hints[0]["payload"]["phase"] == "post"


# ------------------------------------------------------------------ 验收 5


def _seed_failed_check(tmp_path: Path, loop: AgentLoop) -> None:
    """让 ``_step_verdict`` 有活可干：一条已判失败的检查项 + 真实存在的产物。"""
    artifact = tmp_path / "output" / "county.shp"
    artifact.write_bytes(b"x")
    loop.state.requirements.append(
        Requirement(
            id="r1",
            text="产出 county",
            checks=[{"type": "vector_exists", "path": "output/county.shp"}],
        )
    )
    loop._failed_step_checks.add("output/county.shp")


def test_preflight_turn_skips_step_verdict_and_repair(tmp_path: Path):
    """预检回合不产生 ``step_verdict``、不触发 repair（对照组证明用例不空转）。"""
    control_dir = tmp_path / "control"
    control, _ = _make_loop(control_dir, GOAL_PROJECTION, preflight=False)
    _seed_failed_check(control_dir, control)
    _exec(control)
    assert _events(control_dir, "step_verdict"), "对照组前提：执行回合会写 step_verdict"

    pre_dir = tmp_path / "pre"
    loop, runner = _make_loop(pre_dir, GOAL_PROJECTION)
    _seed_failed_check(pre_dir, loop)
    observation = _exec(loop)

    assert runner.calls == 0
    assert observation.ok is True
    assert _events(pre_dir, "step_verdict") == [], "本步没执行，不能判 checks"
    assert _events(pre_dir, "repair_attempt") == []


# ------------------------------------------------------------ 防回退（DAIR-513）


def test_default_preflight_is_off():
    """防回退：默认值被改回去，全量 pytest 仍会全绿（DAIR-502 的教训）。"""
    assert LoopConfig().recipe_preflight is False
