# -*- coding: utf-8 -*-
"""S6-A 配方触发引导：``recipe_miss`` 提示一次 + 提示→采纳率度量。

S5 的结论是「推荐链进了上下文，没进推理」：``recipe_miss`` 原来只记账，模型
下一步根本不知道自己刚跳过了配方。这里钉住四件事：

1. 同一 ``recipe_id`` 一个 run 内只提示 1 次（连写两步同类代码不重复唠叨）；
2. 提示不改 ``observation.ok``、不触发 repair（S3 的「建议不拦截」）；
3. 无高分候选时既不记 ``recipe_miss`` 也不提示（沿用 S5 口径）；
4. ``bench_report`` 的「提示→采纳率」算得对，含「提示后未采纳」的负例与
   「之后 3 个 tool_call」的窗口边界。
"""

from __future__ import annotations

import importlib.util
import io
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from gis_cli.datacatalog.contract import build_contract
from gis_cli.datacatalog.store import DatasetRecord
from gis_cli.engine.loop import AgentLoop, LoopConfig
from gis_cli.engine.state import TaskState
from gis_cli.engine.tool_codec import Action
from gis_cli.engine.tools import EngineContext, build_default_registry
from gis_cli.recipes.store import RecipeLibrary
from gis_cli.trace.recorder import RunRecorder

REPO = Path(__file__).resolve().parents[1]
GOAL_PROJECTION = "把县界投影到 4508 并算面积"
#: 配方确实该管这一步（planner 的造数据闸 + 产物类型闸 + 匹配闸都过）
DESC_PROJECT = "把县界投影到 4508，输出 output/县界4508.gdb/county"
DESC_PROJECT_AGAIN = "再投影一次到 4508，覆盖 output/县界4508.gdb/county"


class _Runner:
    def __init__(self) -> None:
        self.backends = {"arcpy"}

    def run(self, code, timeout=None, workspace=None):  # noqa: ARG002 - 与真执行器同签名
        return SimpleNamespace(
            ok=True, stdout="", stderr="", result={}, error=None, display_images=[], duration_ms=1
        )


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


def _library() -> RecipeLibrary:
    library = RecipeLibrary(code_runner=_Runner())
    library.load()
    return library


def _records(tmp_path: Path) -> list[DatasetRecord]:
    return [
        DatasetRecord(
            path=str(tmp_path / "input" / "县界.shp"),
            kind="vector",
            name="县界",
            wkid=4490,
            crs_name="CGCS2000",
            fields=[{"name": "code", "type": "String", "length": 12}],
        )
    ]


def _make_loop(tmp_path: Path, goal: str) -> AgentLoop:
    runner = _Runner()
    loop = AgentLoop(
        workspace=tmp_path,
        llm_client=object(),  # 直接调 _handle_action，用不到模型
        registry=build_default_registry(),
        context=EngineContext(workspace=tmp_path, code_runner=runner),
        code_runner=runner,
        catalog=_Catalog(_records(tmp_path)),
        recipes=_library(),
        verifier=_Verifier(),
        recorder=RunRecorder("run_hint", tmp_path / ".gis_agent" / "traces"),
        # 本文件测的是**事后**提示（post）：执行前预检会先把第一次提交拦下来
        # （S6-A2），所以显式关掉；预检路径见 tests/test_recipe_preflight.py。
        config=LoopConfig(max_turns=3, recipe_preflight=False),
        auto_extract_requirements=False,
    )
    loop.state = TaskState(run_id="run_hint", goal=goal, workspace=str(tmp_path))
    loop.context.state = loop.state
    loop.state.requirements = []
    loop._recipe_contract_cache = (loop.state.requirements_digest(), build_contract(
        _records(tmp_path), tmp_path, []
    ))
    return loop


def _exec(loop: AgentLoop, description: str) -> Any:
    observation, _ = loop._handle_action(
        Action(kind="tool", tool="execute_code", args={"code": "print('ok')", "description": description})
    )
    return observation


def _trace(tmp_path: Path) -> list[dict]:
    path = tmp_path / ".gis_agent" / "traces" / "run_hint.jsonl"
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


# ------------------------------------------------------------------ 引擎侧


def test_hint_once_per_recipe_per_run(tmp_path: Path):
    """验收 1：同一 recipe_id 连续两次 miss → 只提示 1 次。"""
    loop = _make_loop(tmp_path, GOAL_PROJECTION)
    first = _exec(loop, DESC_PROJECT)
    second = _exec(loop, DESC_PROJECT_AGAIN)

    assert "这步有配方 `project_to_crs` 可用" in first.hint
    assert second.hint == "", "同一 recipe 第二次 miss 不许再提示"

    events = _trace(tmp_path)
    assert len([e for e in events if e["event"] == "recipe_miss"]) == 2
    hints = [e for e in events if e["event"] == "recipe_hint"]
    assert len(hints) == 1
    assert hints[0]["payload"]["recipe_id"] == "project_to_crs"
    assert hints[0]["payload"]["score"] > 0
    assert hints[0]["payload"]["step"] == 0  # 直调 _handle_action，未进轮次循环


def test_hint_does_not_change_ok_or_trigger_repair(tmp_path: Path):
    """验收 2：ok 在提示前后都是 True；不触发 repair、不中断。"""
    loop = _make_loop(tmp_path, GOAL_PROJECTION)
    observation = _exec(loop, DESC_PROJECT)

    assert observation.ok is True
    assert "这步有配方" in observation.hint
    # 提示要真能到模型眼前（Observation.to_message 是工具消息的渲染入口）
    assert "这步有配方" in observation.to_message()

    events = _trace(tmp_path)
    assert not [e for e in events if e["event"] == "repair_attempt"]
    results = [e for e in events if e["event"] == "tool_result"]
    assert results and results[-1]["payload"]["ok"] is True


def test_no_hint_without_high_score_candidates(tmp_path: Path):
    """验收 3：无高分候选 → 不提示、不记 recipe_miss（沿用 S5 口径）。"""
    loop = _make_loop(tmp_path, "今天心情不错，随便聊聊")
    observation = _exec(loop, DESC_PROJECT)

    assert observation.ok is True
    assert observation.hint == ""
    events = _trace(tmp_path)
    assert not [e for e in events if e["event"] in ("recipe_miss", "recipe_hint")]


# ------------------------------------------------------------------ 度量侧


def _load_bench_report():
    """``scripts/`` 不是包，按路径加载（同 tests/test_giscli_entry.py 的做法）。

    脚本在模块级就把 ``sys.stdout`` 换成了 UTF-8 wrapper（Windows 控制台编码问题），
    直接 import 会抢掉 pytest 的捕获对象并在 teardown 报 ``I/O operation on closed
    file``。这里给它一个带 ``.buffer`` 的桩，加载完立刻恢复。
    """

    class _StdoutStub:
        def __init__(self) -> None:
            self.buffer = io.BytesIO()

    path = REPO / "scripts" / "bench_report.py"
    spec = importlib.util.spec_from_file_location("_giscli_bench_report", path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    original = sys.stdout
    try:
        sys.stdout = _StdoutStub()
        spec.loader.exec_module(module)
    finally:
        sys.stdout = original
    return module


def _write_trace(path: Path, events: list[tuple[str, dict]]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "\n".join(
            json.dumps({"seq": i, "event": name, "payload": payload}, ensure_ascii=False)
            for i, (name, payload) in enumerate(events, 1)
        )
        + "\n",
        encoding="utf-8",
    )
    return path


def _hint(recipe_id: str, phase: str = "pre") -> tuple[str, dict]:
    return ("recipe_hint", {"recipe_id": recipe_id, "score": 62.0, "step": 3, "phase": phase})


def _call(tool: str, **args: Any) -> tuple[str, dict]:
    return ("tool_call", {"tool": tool, "args": args})


def test_hint_adoption_counts_hit_and_miss(tmp_path: Path):
    """验收 4：提示→采纳率算得对，且含「提示后未采纳」的负例。"""
    bench = _load_bench_report()

    adopted_trace = _write_trace(
        tmp_path / "traces" / "adopted.jsonl",
        [_call("execute_code", description="手写投影"), _hint("project_to_crs"),
         _call("run_recipe", recipe_id="project_to_crs")],
    )
    missed_trace = _write_trace(
        tmp_path / "traces" / "missed.jsonl",
        [_call("execute_code", description="手写投影"), _hint("project_to_crs"),
         _call("execute_code", description="又手写"), _call("finish")],
    )

    assert bench.trace_recipe_hint_adoption({"trace": str(adopted_trace)}) == {
        "hints": 1, "adopted": 1, "unadopted": 0, "rate": 1.0,
        "post_hints": 0, "post_adopted": 0, "legacy_hints": 0,
    }
    assert bench.trace_recipe_hint_adoption({"trace": str(missed_trace)}) == {
        "hints": 1, "adopted": 0, "unadopted": 1, "rate": 0.0,
        "post_hints": 0, "post_adopted": 0, "legacy_hints": 0,
    }

    section = bench.hint_adoption_section(
        [{"trace": str(adopted_trace)}, {"trace": str(missed_trace)},
         {"trace": str(tmp_path / "nope.jsonl")}]
    )
    assert section["tasks_with_hint"] == 2
    assert (section["hints"], section["adopted"], section["unadopted"]) == (2, 1, 1)
    assert section["rate"] == 0.5
    assert section["records_without_trace"] == 1


def test_hint_adoption_ignores_post_and_legacy_traces(tmp_path: Path):
    """S6-A2 验收：只统计 ``phase="pre"``；post 与无 phase 的旧 trace 单独计数不混算。"""
    bench = _load_bench_report()
    pre_trace = _write_trace(
        tmp_path / "traces" / "pre.jsonl",
        [_hint("project_to_crs", "pre"), _call("run_recipe", recipe_id="project_to_crs")],
    )
    post_trace = _write_trace(
        tmp_path / "traces" / "post.jsonl",
        [_hint("project_to_crs", "post"), _call("run_recipe", recipe_id="project_to_crs")],
    )
    legacy_trace = _write_trace(
        tmp_path / "traces" / "legacy.jsonl",
        [_hint("project_to_crs", ""), _call("run_recipe", recipe_id="project_to_crs")],
    )

    post = bench.trace_recipe_hint_adoption({"trace": str(post_trace)})
    assert (post["hints"], post["post_hints"], post["legacy_hints"]) == (0, 1, 0)
    assert post["rate"] is None, "post 提示不进新口径的分母"

    legacy = bench.trace_recipe_hint_adoption({"trace": str(legacy_trace)})
    assert (legacy["hints"], legacy["post_hints"], legacy["legacy_hints"]) == (0, 1, 1)

    section = bench.hint_adoption_section([{"trace": str(pre_trace)}, {"trace": str(post_trace)},
                                           {"trace": str(legacy_trace)}])
    assert (section["hints"], section["adopted"], section["rate"]) == (1, 1, 1.0)
    assert (section["post_hints"], section["post_adopted"], section["legacy_hints"]) == (2, 2, 1)
    assert section["tasks_with_pre_hint"] == 1
    assert section["tasks_with_hint"] == 3


def test_hint_adoption_window_is_three_tool_calls(tmp_path: Path):
    """「之后 3 步内」的边界：第 3 个 tool_call 算，第 4 个不算。"""
    bench = _load_bench_report()
    within = _write_trace(
        tmp_path / "traces" / "within.jsonl",
        [_hint("buffer_dissolve"), _call("catalog_query"), _call("execute_code"), _call(
            "run_recipe", recipe_id="buffer_dissolve")],
    )
    beyond = _write_trace(
        tmp_path / "traces" / "beyond.jsonl",
        [_hint("buffer_dissolve"), _call("catalog_query"), _call("execute_code"),
         _call("execute_code"), _call("run_recipe", recipe_id="buffer_dissolve")],
    )

    assert bench.trace_recipe_hint_adoption({"trace": str(within)})["adopted"] == 1
    assert bench.trace_recipe_hint_adoption({"trace": str(beyond)})["adopted"] == 0


def test_hint_ignores_other_recipe_and_other_task(tmp_path: Path):
    """采纳只认同 recipe_id；跨任务不串味（每条 record 各算各的 trace）。"""
    bench = _load_bench_report()
    wrong_recipe = _write_trace(
        tmp_path / "traces" / "wrong.jsonl",
        [_hint("project_to_crs"), _call("run_recipe", recipe_id="buffer_dissolve")],
    )
    hint_only = _write_trace(tmp_path / "traces" / "hint_only.jsonl", [_hint("project_to_crs")])
    adopted_elsewhere = _write_trace(
        tmp_path / "traces" / "elsewhere.jsonl", [_call("run_recipe", recipe_id="project_to_crs")]
    )

    assert bench.trace_recipe_hint_adoption({"trace": str(wrong_recipe)})["adopted"] == 0
    assert bench.trace_recipe_hint_adoption({"trace": str(hint_only)})["adopted"] == 0
    # 另一个任务里的 run_recipe 不能被算到这条 hint 头上
    section = bench.hint_adoption_section(
        [{"trace": str(hint_only)}, {"trace": str(adopted_elsewhere)}]
    )
    assert (section["hints"], section["adopted"]) == (1, 0)
