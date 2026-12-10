# -*- coding: utf-8 -*-
"""S4-A 长任务编排：``ProgressLedger``（连续 2 轮无新证据 → stall 提示）+ 70% 预警。

五条关键判据（DAIR-463 验收）：

1. 连续 2 轮无新证据 → ``stalled=True``，且 stall 提示只注入 1 次；
2. 之后出现新产物 → ``stalled`` 清零、``new_artifacts`` 正确；
3. ``step_verdict`` 的 ``checked`` 增量算新证据，不误判 stall；
4. 70% / 80% / 95% 阈值各触发一次（后两档是回归保护）；
5. ``finish`` 被调用后不再提示。

另加三条：trace 里有 ``progress_ledger`` 事件（字段稳定）、跳轮时一次只发最高档、
``run()`` 端到端不被账本改变结局（仍记 ``max_turns``）。

不需要 ArcGIS：账本只读 ``state.artifacts`` / ``tasklist`` / ``Observation``。
"""

from __future__ import annotations

import json
from pathlib import Path

from gis_cli.engine.llm_client import LLMResponse, ToolCall
from gis_cli.engine.loop import AgentLoop, LoopConfig
from gis_cli.engine.progress import ProgressLedger, TurnEvidence, is_noise_artifact
from gis_cli.engine.state import Observation, TaskState
from gis_cli.engine.tool_codec import Action
from gis_cli.engine.tools import EngineContext, build_default_registry
from gis_cli.trace.recorder import RunRecorder

TRACE = Path(".gis_agent") / "traces" / "run_progress.jsonl"


# --------------------------------------------------------------------------- 夹具
class _StubVerifier:
    def verify(self, state):
        return {"pass": True, "summary": "验收通过"}


class _ScriptedLLM:
    class _Cfg:
        model = "mock"

    config = _Cfg()

    def __init__(self, responses):
        self.responses = list(responses)

    def chat(self, messages, **kwargs):
        if self.responses:
            return self.responses.pop(0)
        return _tc("finish", {"summary": "done"})


def _tc(name: str, args: dict) -> LLMResponse:
    return LLMResponse(
        tool_calls=[ToolCall(id=f"c_{name}", name=name, arguments=args, raw_arguments=json.dumps(args))],
        model="mock",
    )


def _make_loop(
    tmp_path: Path,
    *,
    max_turns: int = 10,
    llm_client=None,
    verifier=None,
    config_kwargs: dict | None = None,
) -> AgentLoop:
    loop = AgentLoop(
        workspace=tmp_path,
        llm_client=llm_client or object(),
        registry=build_default_registry(),
        context=EngineContext(workspace=tmp_path),
        verifier=verifier or _StubVerifier(),
        recorder=RunRecorder("run_progress", tmp_path / ".gis_agent" / "traces"),
        config=LoopConfig(max_turns=max_turns, **(config_kwargs or {})),
        auto_extract_requirements=False,
    )
    loop.state = TaskState(run_id="run_progress", goal="测试", workspace=str(tmp_path))
    loop.context.state = loop.state
    return loop


def _action(name: str = "list_templates") -> Action:
    return Action(kind="tool", tool=name, args={})


def _round(loop: AgentLoop, observations=(), *, finish: bool = False, turn: int | None = None) -> None:
    """跑一轮 ``_track_progress``（与 loop 里 `_update_guards` 之后的调用同一条路径）。"""
    loop.state.turn = loop.state.turn + 1 if turn is None else turn
    actions = [_action("finish")] if finish else [_action()]
    loop._track_progress(list(observations), actions)


def _stall_prompts(loop: AgentLoop) -> list[str]:
    return [m["content"] for m in loop._messages if "请二选一" in str(m.get("content"))]


def _verdict_observation(checked: int) -> Observation:
    return Observation(
        ok=True,
        summary="本步断言",
        data={"step_verdict": {"checked": checked, "passed": checked, "failed": [], "skipped": []}},
    )


# ------------------------------------------------------- 1/2/5：stall 判定与提示
def test_two_empty_rounds_go_stalled_and_prompt_once(tmp_path: Path):
    loop = _make_loop(tmp_path)

    _round(loop)
    assert loop._progress.stalled is False
    assert loop._progress.stalled_rounds == 1
    assert _stall_prompts(loop) == []

    _round(loop)
    assert loop._progress.stalled is True
    assert loop._progress.stalled_rounds == 2
    assert len(_stall_prompts(loop)) == 1

    _round(loop)  # 还在空转
    assert loop._progress.stalled is True
    assert len(_stall_prompts(loop)) == 1, "同一次 stall 只提示一次"


def test_new_artifact_clears_stall_and_allows_a_later_prompt(tmp_path: Path):
    loop = _make_loop(tmp_path)
    _round(loop)
    _round(loop)
    assert loop._progress.stalled is True

    artifact = "output/result_data.gdb/county"
    loop.state.artifacts.append(artifact)
    _round(loop, [Observation(ok=True, summary="产出 county", artifacts=[artifact])])

    assert loop._progress.stalled is False
    assert loop._progress.stalled_rounds == 0
    assert loop._progress.summary()["new_artifacts"] == 1
    assert len(_stall_prompts(loop)) == 1, "恢复本身不该多一条提示"

    _round(loop)  # 恢复后再次空转 1 轮：还不够
    assert loop._progress.stalled is False
    _round(loop)  # 第 2 轮：可以再提示一次
    assert loop._progress.stalled is True
    assert len(_stall_prompts(loop)) == 2


def test_finish_call_clears_stall_and_suppresses_prompt(tmp_path: Path):
    loop = _make_loop(tmp_path)
    _round(loop)
    _round(loop)
    assert len(_stall_prompts(loop)) == 1

    _round(loop, [Observation(ok=True, summary="验收通过。完成")], finish=True)
    assert loop._progress.stalled is False
    assert loop._progress.summary()["finish_called"] is True

    _round(loop)  # finish 之后单轮空转不该立刻催
    assert loop._progress.stalled is False
    assert len(_stall_prompts(loop)) == 1


# ------------------------------------------------------- 3：checked 增量是新证据
def test_checked_delta_counts_as_evidence(tmp_path: Path):
    loop = _make_loop(tmp_path)
    _round(loop)
    assert loop._progress.stalled_rounds == 1

    _round(loop, [_verdict_observation(2)])

    assert loop._progress.stalled is False
    assert loop._progress.stalled_rounds == 0
    assert loop._progress.summary()["checked_delta"] == 2
    assert _stall_prompts(loop) == []


# ------------------------------------------------------- 4：70% / 80% / 95% 预警
def test_nudge_thresholds_fire_once_each(tmp_path: Path):
    loop = _make_loop(tmp_path, max_turns=100)
    loop._finish_nudges = set()
    # 给 70% 那条提示准备事实：最近 2 轮新增 1+2 个产物、2 条断言检查。
    loop.state.artifacts.append("output/a.tif")
    loop._progress.observe(1, [], loop.state)
    loop.state.artifacts.extend(["output/b.tif", "output/c.tif"])
    loop._progress.observe(2, [_verdict_observation(2)], loop.state)

    loop.state.turn = 69
    loop._maybe_nudge_finish()  # 69% → 不催
    assert loop._messages == []

    loop.state.turn = 70  # 70% → 第一次催，且要带账本事实
    loop._maybe_nudge_finish()
    assert len(loop._messages) == 1
    first = loop._messages[0]["content"]
    assert "已用 70/100 轮" in first
    assert "新产物 3 个" in first and "新增断言检查 2 条" in first

    loop._maybe_nudge_finish()  # 同阈值不重复
    assert len(loop._messages) == 1

    loop.state.turn = 80  # 80% → 既有文案不变
    loop._maybe_nudge_finish()
    assert len(loop._messages) == 2
    assert "已用 80/100 轮（剩 20 轮）" in loop._messages[1]["content"]
    assert "不要再重复出图/重算" in loop._messages[1]["content"]

    loop._maybe_nudge_finish()
    assert len(loop._messages) == 2

    loop.state.turn = 95  # 95% → 第三次
    loop._maybe_nudge_finish()
    assert len(loop._messages) == 3
    assert "已用 95/100 轮（剩 5 轮）" in loop._messages[2]["content"]

    loop._maybe_nudge_finish()
    assert len(loop._messages) == 3


def test_jumped_turn_emits_only_the_highest_nudge(tmp_path: Path):
    """一轮跨过多个阈值（续跑/跳轮）时只发最高一档，不连发 2~3 条。

    与 ``tests/test_engine_guardrails.py`` 里既有的「81% 只催一次」同一条约束：
    加 0.7 那一档不能把跳轮场景的 0.8 变成两条。
    """
    loop = _make_loop(tmp_path, max_turns=100)
    loop._finish_nudges = set()

    loop.state.turn = 50
    loop._maybe_nudge_finish()
    assert loop._messages == []

    loop.state.turn = 81  # 一次跨过 70/80
    loop._maybe_nudge_finish()
    assert len(loop._messages) == 1
    assert "已用 81/100 轮" in loop._messages[0]["content"]
    assert "新产物" not in loop._messages[0]["content"], "该发 80% 文案，不该发 70%"

    loop.state.turn = 96  # 跨过 95
    loop._maybe_nudge_finish()
    assert len(loop._messages) == 2
    assert "已用 96/100 轮" in loop._messages[1]["content"]


# ------------------------------------------------------- trace / 端到端
def test_progress_ledger_is_traced_with_stable_fields(tmp_path: Path):
    loop = _make_loop(tmp_path)
    _round(loop, [_verdict_observation(1)])

    lines = (tmp_path / TRACE).read_text(encoding="utf-8").splitlines()
    payloads = [
        json.loads(line)["payload"]
        for line in lines
        if json.loads(line).get("event") == "progress_ledger"
    ]
    assert payloads, "trace 里必须有 progress_ledger 事件"
    payload = payloads[-1]
    for key in ("turn", "stalled", "stalled_rounds", "new_artifacts", "checked_delta", "reason"):
        assert key in payload, f"缺少稳定字段 {key}"
    assert payload["turn"] == 1
    assert payload["checked_delta"] == 1
    assert json.dumps(payload)  # 必须可 JSON 序列化


def test_run_tracks_progress_without_changing_max_turns_semantics(tmp_path: Path):
    """端到端：账本只写 trace + 一条提示，结局仍是 max_turns（语义不变）。"""
    (tmp_path / "output").mkdir(parents=True, exist_ok=True)
    llm = _ScriptedLLM([_tc("list_templates", {"query": ""}) for _ in range(3)])
    loop = _make_loop(tmp_path, max_turns=3, llm_client=llm)

    state = loop.run("测试任务")

    assert state.status == "max_turns"
    assert state.turn == 3
    assert len(_stall_prompts(loop)) == 1
    payloads = [
        json.loads(line)["payload"]
        for line in (tmp_path / TRACE).read_text(encoding="utf-8").splitlines()
        if json.loads(line).get("event") == "progress_ledger"
    ]
    assert len(payloads) == 3
    assert payloads[0]["stalled"] is False
    assert payloads[1]["stalled"] is True and payloads[1]["stalled_rounds"] == 2
    assert payloads[2]["stalled"] is True


# ------------------------------------------------------- 账本自身的边界
def test_ledger_seeds_from_existing_state_without_double_counting(tmp_path: Path):
    """同一状态连着记两轮：第二轮不该把第一轮已见产物再算成“新增”。"""
    ledger = ProgressLedger()
    state = TaskState(run_id="r", goal="g", workspace=str(tmp_path))
    state.artifacts.extend(["output/a.tif", "output/b.tif"])

    first = ledger.observe(1, [], state)
    second = ledger.observe(2, [], state)
    assert first.new_artifacts == 2
    assert second.new_artifacts == 0
    assert TurnEvidence(turn=5).productive is False


# --------------------------------- 6：临时件 / 重出副本不算新证据（DAIR-467）
def test_temp_only_rounds_do_not_count_as_progress(tmp_path: Path):
    """只新增下划线/临时件/重出副本的轮次不算进展，连续 2 轮就 stall。

    DAIR-466 真 run 的 t40–t78（39 轮）全是这种重出图：路径集合差每轮都「有新
    产物」，``ok_executions`` 每轮都 >0，stall 只报过 2 轮。这里钉住修复后的口径。
    """
    noise = [
        "output/_mig2.jpg",
        "output/成果图/_test_raster.aprx",
        "output/tmp_v3_210740.aprx",
        "output/tmp_kde/kde_1982-1986.tif",
        "output/成果图/分布中心迁移_new.aprx",
        "output/mig_export_205701.aprx",
        "output/成果图/密度_1997_2001_210336.aprx",
        "output/_build_59804_69818.aprx",
    ]
    for path in noise:
        assert is_noise_artifact(path), f"{path} 应判成过程件"
    # 正常交付物一个都不许误伤
    for path in (
        "output/result_data.gdb/kde_1982_1986",
        "output/成果图/密度_1982_1986.jpg",
        "output/成果图/分布中心迁移.aprx",
        "output/分布中心.csv",
    ):
        assert not is_noise_artifact(path), f"{path} 是交付物，不该被忽略"

    ledger = ProgressLedger()
    state = TaskState(run_id="r", goal="g", workspace=str(tmp_path))
    state.artifacts.extend(noise[:4])
    first = ledger.observe(
        1, [Observation(ok=True, summary="出图", artifacts=noise[:4])], state
    )
    assert first.new_artifacts == 0 and first.ignored_artifacts == 4
    assert first.ok_executions == 0, "只产出临时件的执行不算证据"
    assert ledger.progressed is False
    assert ledger.stalled is False, "第 1 轮还不够"

    state.artifacts.extend(noise[4:])
    ledger.observe(2, [Observation(ok=True, summary="再导一遍", artifacts=noise[4:])], state)
    assert ledger.progressed is False
    assert ledger.stalled is True and ledger.stalled_rounds == 2
    assert ledger.summary()["new_artifacts"] == 0
    assert ledger.summary()["ignored_artifacts"] == 4


def test_real_deliverable_clears_stall_after_temp_rounds(tmp_path: Path):
    ledger = ProgressLedger()
    state = TaskState(run_id="r", goal="g", workspace=str(tmp_path))
    state.artifacts.append("output/_mig2.jpg")
    ledger.observe(1, [Observation(ok=True, summary="出图", artifacts=["output/_mig2.jpg"])], state)
    ledger.observe(2, [], state)
    assert ledger.stalled is True

    deliverable = "output/result_data.gdb/kde_1982_1986"
    state.artifacts.append(deliverable)
    record = ledger.observe(3, [Observation(ok=True, summary="产出栅格", artifacts=[deliverable])], state)
    assert record.new_artifacts == 1 and record.ok_executions == 1
    assert ledger.progressed is True
    assert ledger.stalled is False and ledger.stalled_rounds == 0


def test_extra_ignore_patterns_are_configurable(tmp_path: Path):
    """项目/任务可以追加规则（``LoopConfig.progress_ignore_patterns``）。"""
    ledger = ProgressLedger(extra_ignore_patterns=(r"(?:^|/)草稿/",))
    state = TaskState(run_id="r", goal="g", workspace=str(tmp_path))
    state.artifacts.append("output/草稿/kde_1982_1986.jpg")

    record = ledger.observe(1, [], state)
    assert record.new_artifacts == 0 and record.ignored_artifacts == 1

    loop = _make_loop(
        tmp_path, config_kwargs={"progress_ignore_patterns": (r"(?:^|/)草稿/",)}
    )
    loop.state.artifacts.append("output/草稿/kde_1982_1986.jpg")
    _round(loop)
    assert loop._progress.progressed is False, "配置的规则要接到 loop 的账本上"

def test_default_rules_can_be_turned_off(tmp_path: Path):
    """内置规则误伤某类交付物时的退路：关掉默认表，只剩项目自己的规则。"""
    state = TaskState(run_id="r", goal="g", workspace=str(tmp_path))
    state.artifacts.append("output/_mig2.jpg")

    old = ProgressLedger(use_default_patterns=False)
    assert old.observe(1, [], state).new_artifacts == 1, "关掉默认规则就该按旧口径算"

    new = ProgressLedger()
    assert new.observe(1, [], state).new_artifacts == 0


# ------------------------ 重判同一处失败不算新证据（DAIR-473）
def test_unchanged_rejudge_is_not_new_evidence(tmp_path: Path):
    """已判 false 的检查每步重判一次，但「结论没变」不许清零 stall。

    否则 DAIR-467 刚做出来的效果（重复出图窗口 stall 不再全 false）会被抹掉：
    每一步都带一条 ``checked=1``，账本永远认为「有新证据」。
    """
    loop = _make_loop(tmp_path)

    unchanged = Observation(
        ok=True,
        summary="本步断言",
        data={
            "step_verdict": {
                "checked": 1,
                "passed": 0,
                "failed": [{"req": "r1", "type": "raster_exists", "path": "output/a.gdb/b"}],
                "skipped": [],
                "rejudged": ["output/a.gdb/b"],
            }
        },
    )

    _round(loop, [unchanged])
    _round(loop, [unchanged])

    assert loop._progress.stalled is True, "结论没变的重判不算新证据"
    assert len(_stall_prompts(loop)) == 1

    # 对照组：真的翻案（重判后通过）算新证据
    flipped = Observation(
        ok=True,
        summary="本步断言",
        data={"step_verdict": {"checked": 1, "passed": 1, "failed": [], "skipped": [], "rejudged": []}},
    )
    _round(loop, [flipped])
    assert loop._progress.stalled is False
