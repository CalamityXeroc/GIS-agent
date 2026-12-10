# -*- coding: utf-8 -*-
"""S4-B 长任务编排：``TaskGraph``（节点带 acceptance，完成由证据/断言判定）。

五条关键判据（DAIR-464 验收）：

1. 无 ``requirement_ids`` 的旧式 ``update_tasklist`` → 图能建、节点不报错；
2. 绑定 requirement 且该 requirement 有 failed check → 节点不能 ``done``；
3. 节点 ``done`` 必须带 ``evidence``，空证据不置 done；
4. ``finish`` 前存在未完成节点 → 提示只发一次，``finish`` 仍可提交（``ok`` 不翻转）；
5. 旧 state JSON（无 ``requirement_ids``）反序列化不抛。

另加三条：``digest()`` 字段稳定、``task_graph`` 事件一轮只发一次、blocked 节点
不进 finish 提示。

不需要 ArcGIS：事实来自 verifier 的 ``_structural_cache``（与 step_verdict 测试同款）。
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

from gis_cli.engine.llm_client import LLMResponse, ToolCall
from gis_cli.engine.loop import AgentLoop, LoopConfig
from gis_cli.engine.state import Observation, Requirement, TaskItem, TaskState
from gis_cli.engine.task_graph import TaskGraph, TaskNode
from gis_cli.engine.tool_codec import Action
from gis_cli.engine.tools import EngineContext, build_default_registry
from gis_cli.trace.recorder import RunRecorder

ARTIFACT = "output/result_data.gdb/county"
TRACE = Path(".gis_agent") / "traces" / "run_graph.jsonl"


# --------------------------------------------------------------------------- 夹具
class _StubVerifier:
    def verify(self, state):
        return {"pass": True, "summary": "验收通过"}


class _FactVerifier(_StubVerifier):
    """只提供 ``structural_check`` 的缓存（绝不跑内核）。"""

    def __init__(self, records: list[dict] | None = None) -> None:
        self._structural_cache = {("cached",): list(records or [])}
        self.structural_calls = 0

    def structural_check(self, artifacts):  # pragma: no cover - 调了就说明违约
        self.structural_calls += 1
        raise AssertionError("task_graph 不许新开内核往返")


class _CountingRunner:
    def __init__(self, result: dict | None = None) -> None:
        self.calls = 0
        self.result = {"output": ARTIFACT} if result is None else result

    def run(self, code, timeout=None, workspace=None):
        self.calls += 1
        return SimpleNamespace(
            ok=True, stdout="", stderr="", result=self.result, error=None,
            display_images=[], duration_ms=1,
        )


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


def _county_fact(tmp_path: Path, **overrides) -> dict:
    record = {
        "path": str(tmp_path / ARTIFACT),
        "exists": True,
        "kind": "FeatureClass",
        "geom_type": "Polygon",
        "feature_count": 385,
        "fields": ["code", "name", "pop"],
        "wkid": 4547,
    }
    record.update(overrides)
    return record


def _make_loop(
    tmp_path: Path,
    *,
    verifier=None,
    runner: _CountingRunner | None = None,
    llm_client=None,
    max_turns: int = 10,
) -> AgentLoop:
    (tmp_path / "output").mkdir(parents=True, exist_ok=True)
    runner = runner or _CountingRunner()
    loop = AgentLoop(
        workspace=tmp_path,
        llm_client=llm_client or object(),
        registry=build_default_registry(),
        context=EngineContext(workspace=tmp_path, code_runner=runner),
        code_runner=runner,
        verifier=verifier or _StubVerifier(),
        recorder=RunRecorder("run_graph", tmp_path / ".gis_agent" / "traces"),
        config=LoopConfig(max_turns=max_turns),
        auto_extract_requirements=False,
    )
    loop.state = TaskState(run_id="run_graph", goal="测试", workspace=str(tmp_path))
    loop.context.state = loop.state
    return loop


def _tasklist(loop: AgentLoop, items: list[dict]) -> Observation:
    observation, _ = loop._handle_action(
        Action(kind="tool", tool="update_tasklist", args={"items": items})
    )
    return observation


def _exec(loop: AgentLoop) -> Observation:
    observation, _ = loop._handle_action(
        Action(kind="tool", tool="execute_code", args={"code": "print('ok')", "description": "产出 county"})
    )
    return observation


def _trace_events(tmp_path: Path) -> list[dict]:
    path = tmp_path / TRACE
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def _hint_messages(loop: AgentLoop) -> list[str]:
    return [
        str(message.get("content"))
        for message in loop._messages
        if message.get("role") == "user" and "[系统提示]" in str(message.get("content"))
    ]


# --------------------------------------- 1：旧式 update_tasklist（无绑定）仍能建图
def test_legacy_tasklist_without_binding_builds_graph(tmp_path: Path):
    loop = _make_loop(tmp_path)

    observation = _tasklist(
        loop,
        [
            {"id": "n1", "title": "整理数据", "status": "running"},
            {"id": "n2", "title": "整理数据", "status": "done", "evidence": "已核对 385 条"},
        ],
    )

    assert observation.ok is True
    assert [item.requirement_ids for item in loop.state.tasklist] == [[], []]
    nodes = {node.id: node for node in loop._task_graph.nodes}
    assert nodes["n1"].status == "doing"  # running → doing
    assert nodes["n1"].requirement_ids == []
    assert nodes["n2"].status == "done", "未绑定需求时仍可凭 evidence 走 done"
    digest = loop._task_graph.digest()
    assert digest["nodes"] == 2 and digest["done"] == 1 and digest["doing"] == 1
    assert digest["with_acceptance"] == 0


# ------------------------------ 2：绑定 requirement 且 check 判失败 → 不许 done
def test_failed_check_on_bound_requirement_blocks_done(tmp_path: Path):
    checks = [{"type": "feature_count_equal", "path": ARTIFACT, "value": 385}]
    loop = _make_loop(
        tmp_path,
        verifier=_FactVerifier([_county_fact(tmp_path, feature_count=120)]),
    )
    loop.state.requirements.append(Requirement(id="r1", text="产出 county", acceptance="385 条", checks=checks))

    _tasklist(
        loop,
        [{"id": "n1", "title": "产出 county", "status": "done", "evidence": "已产出", "requirement_ids": ["r1"]}],
    )
    node = loop._task_graph.node_for_requirements(["r1"])
    assert node is not None and node.status == "done"
    assert node.acceptance == "385 条"

    observation = _exec(loop)  # 本步产出命中 r1 的 check，且事实 120 ≠ 385

    assert observation.ok is True, "断言失败不许翻 observation.ok"
    assert observation.data["step_verdict"]["failed"]
    node = loop._task_graph.node_for_requirements(["r1"])
    assert node.status != "done", "失败检查是否决项"
    assert node.failed_checks, "失败必须落到节点上"
    assert "385" in node.failed_checks[0] and "120" in node.failed_checks[0]
    digest = loop._task_graph.digest()
    assert digest["done"] == 0 and digest["with_failed_checks"] == 1

    # 模型再写一次 done 也没用：旧的失败结论在重建时被继承
    _tasklist(
        loop,
        [{"id": "n1", "title": "产出 county", "status": "done", "evidence": "再报一次", "requirement_ids": ["r1"]}],
    )
    assert loop._task_graph.node_for_requirements(["r1"]).status == "doing"

    # 产物重写（同一路径）后要能翻案：失败检查每一步都重判，判据是**事实**而不是
    # 「这一步有没有新产物」（DAIR-473）。事实没变就不许清掉失败。
    _exec(loop)
    assert loop._task_graph.node_for_requirements(["r1"]).failed_checks, "事实还是 120≠385，不许清"

    # 真的修好了（事实变 385）→ 重判通过，旧失败清掉，节点才能 done
    loop.verifier._structural_cache = {("cached",): [_county_fact(tmp_path, feature_count=385)]}
    _exec(loop)
    assert loop._task_graph.node_for_requirements(["r1"]).failed_checks == []
    assert loop._task_graph.digest()["checks_failed"] == 0
    _tasklist(
        loop,
        [{"id": "n1", "title": "产出 county", "status": "done", "evidence": "已重跑", "requirement_ids": ["r1"]}],
    )
    assert loop._task_graph.node_for_requirements(["r1"]).status == "done"


# ------------------------------------------------ 3：done 必须带证据
def test_done_requires_evidence(tmp_path: Path):
    loop = _make_loop(tmp_path)

    _tasklist(loop, [{"id": "n1", "title": "出图", "status": "done"}])

    node = loop._task_graph.nodes[0]
    assert node.status == "doing", "空证据不置 done"
    assert loop._task_graph.digest()["done"] == 0


# ------------------------------ 4：finish 前提示只发一次，finish 仍可提交
def test_finish_nudge_once_and_finish_still_passes(tmp_path: Path):
    llm = _ScriptedLLM(
        [
            _tc(
                "update_tasklist",
                {
                    "items": [
                        {"id": "n1", "title": "产出 county", "status": "pending", "requirement_ids": ["r1"]},
                        {"id": "n2", "title": "出图", "status": "pending"},
                    ]
                },
            ),
            _tc("finish", {"summary": "已交付", "methodology": "裁剪", "artifacts": []}),
        ]
    )
    loop = _make_loop(tmp_path, llm_client=llm, max_turns=10)

    state = loop.run("测试任务", requirements=[{"id": "r1", "text": "产出 county"}])

    assert state.status == "completed", "未完成节点不许阻断 finish"
    hints = _hint_messages(loop)
    assert len(hints) == 1, "提示只发一次"
    assert "n1" in hints[0] and "n2" in hints[0]
    assert "仍会被受理" in hints[0]

    loop._nudge_unfinished_tasks()  # 再次调用也不重复
    assert len(_hint_messages(loop)) == 1


def test_binding_survives_status_only_updates(tmp_path: Path):
    loop = _make_loop(tmp_path)
    _tasklist(loop, [{"id": "n1", "title": "出图", "status": "pending", "requirement_ids": ["r1"]}])

    _tasklist(loop, [{"id": "n1", "title": "出图", "status": "running"}])
    assert loop.state.tasklist[0].requirement_ids == ["r1"], "没给绑定就别清掉"

    _tasklist(loop, [{"id": "n1", "title": "出图", "status": "running", "requirement_ids": []}])
    assert loop.state.tasklist[0].requirement_ids == [], "显式给空列表才算解绑"


# --------------------------------------- 5：旧 state JSON（无 requirement_ids）不抛
def test_old_state_json_without_requirement_ids_loads(tmp_path: Path):
    payload = {
        "run_id": "old",
        "goal": "旧任务",
        "workspace": str(tmp_path),
        "status": "completed",
        "requirements": [{"id": "r1", "text": "产出 county"}],
        "tasklist": [{"id": "n1", "title": "产出 county", "status": "done", "evidence": ""}],
        "artifacts": [],
    }
    path = tmp_path / "old_state.json"
    path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")

    state = TaskState.load(str(path))
    assert state.tasklist[0].requirement_ids == []

    graph = TaskGraph.from_state(state)
    assert graph.nodes[0].requirement_ids == []
    assert graph.nodes[0].status == "doing"  # done 无证据 → 不置 done

    # 缺字段的图/节点反序列化一律给默认值
    assert TaskGraph.from_dict({}).nodes == []
    assert TaskGraph.from_dict(None).nodes == []  # type: ignore[arg-type]
    assert TaskGraph.from_dict({"nodes": [{"id": "x"}]}).nodes[0].status == "pending"
    assert TaskNode.from_dict({"id": "y", "requirement_ids": None}).requirement_ids == []
    assert TaskItem.from_dict({"id": "z", "title": "t"}).requirement_ids == []


# ------------------------------------------------- 节点图自身的判定与自愈
def test_mark_clears_old_failure_after_a_passing_judgement(tmp_path: Path):
    state = TaskState(run_id="r", goal="g", workspace=str(tmp_path))
    state.requirements.append(
        Requirement(id="r1", text="产出 county", checks=[{"type": "feature_count_equal", "path": ARTIFACT, "value": 385}])
    )
    state.tasklist.append(TaskItem(id="n1", title="产出 county", status="running", requirement_ids=["r1"]))

    graph = TaskGraph.from_state(state)
    node = graph.node_for_requirements(["r1"])
    assert node.id == "n1"
    assert node.acceptance == "可机检 1 条断言"

    graph.mark("n1", False, "feature_count_equal 120≠385", requirement_id="r1")
    assert node.status == "doing" and node.failed_checks
    graph.mark("n1", True, "重跑后 385 条", requirement_id="r1")
    assert node.failed_checks == [], "重判通过后旧失败不再否决 done"

    state.tasklist[0].status = "done"
    state.tasklist[0].evidence = "county 385 条"
    graph = TaskGraph.from_state(state, previous=graph)
    assert graph.node_for_requirements(["r1"]).status == "done"

    assert graph.node_for_requirements([]) is None
    assert graph.mark("missing", True) is None


def test_task_graph_event_emitted_once_per_turn(tmp_path: Path):
    loop = _make_loop(tmp_path)
    loop.state.turn = 1

    _tasklist(loop, [{"id": "n1", "title": "出图", "status": "pending"}])
    _tasklist(loop, [{"id": "n1", "title": "出图", "status": "running"}])

    events = [event for event in _trace_events(tmp_path) if event.get("event") == "task_graph"]
    assert len(events) == 1, "同一轮里状态变两次也只发一次"
    payload = events[0]["payload"]
    for key in ("nodes", "done", "doing", "pending", "blocked", "with_acceptance"):
        assert key in payload, f"缺少稳定字段 {key}"
    assert payload["nodes"] == 1 and payload["done"] + payload["doing"] + payload["pending"] == 1

    loop.state.turn = 2
    _tasklist(loop, [{"id": "n1", "title": "出图", "status": "done", "evidence": "已出图"}])
    events = [event for event in _trace_events(tmp_path) if event.get("event") == "task_graph"]
    assert len(events) == 2
    assert events[1]["payload"]["done"] == 1


def test_blocked_nodes_are_not_listed_as_unfinished(tmp_path: Path):
    loop = _make_loop(tmp_path)
    _tasklist(loop, [{"id": "n1", "title": "缺数据", "status": "failed"}])

    assert [node.id for node in loop._task_graph.blocked_nodes()] == ["n1"]
    assert loop._task_graph.unfinished() == []
    loop._nudge_unfinished_tasks()
    assert _hint_messages(loop) == [], "blocked 节点不算未完成"
    assert loop._task_graph_nudged is False

    _tasklist(
        loop,
        [
            {"id": "n1", "title": "缺数据", "status": "failed"},
            {"id": "n2", "title": "出图", "status": "pending"},
        ],
    )
    loop._nudge_unfinished_tasks()
    hints = _hint_messages(loop)
    assert len(hints) == 1 and "n2" in hints[0] and "n1" not in hints[0]
    assert "1 个节点标记为 blocked" in hints[0]


# ------------------------------- 6：检查事实让非 update_tasklist 的步骤也发事件（DAIR-467）
def test_check_facts_change_digest_without_update_tasklist(tmp_path: Path):
    """DAIR-466 的失效形状：节点不绑需求，digest 只在 update_tasklist 那步变过。

    修复后产物命中需求的 checks（``requirements_hit``）与 step_verdict 判出的结论
    （``checks_judged``）都算机器证据，非 update_tasklist 的步骤也要发 ``task_graph``。
    """
    checks = [{"type": "feature_count_equal", "path": ARTIFACT, "value": 385}]
    loop = _make_loop(tmp_path, verifier=_FactVerifier([_county_fact(tmp_path)]))
    loop.state.requirements.append(Requirement(id="r1", text="产出 county", checks=checks))
    loop.state.turn = 1
    # 故意不写 requirement_ids：真 run 里模型从不绑定，节点判定不能只靠它
    _tasklist(loop, [{"id": "n1", "title": "产出 county", "status": "running"}])

    events = [event for event in _trace_events(tmp_path) if event.get("event") == "task_graph"]
    assert len(events) == 1
    assert events[0]["payload"]["requirements_hit"] == 0
    assert loop._task_graph.node_for_requirements(["r1"]) is None

    loop.state.turn = 2
    observation = _exec(loop)  # 产物命中 r1 的 check，事实 385 → 判通过

    assert observation.data["step_verdict"]["judged"] == [
        {"req": "r1", "type": "feature_count_equal", "path": ARTIFACT, "ok": True}
    ]
    events = [event for event in _trace_events(tmp_path) if event.get("event") == "task_graph"]
    assert len(events) == 2, "非 update_tasklist 的步骤也要发 digest 变化"
    payload = events[1]["payload"]
    assert payload["requirements_hit"] == 1 and payload["checks_judged"] == 1
    assert payload["checks_failed"] == 0
    assert payload["done"] == 0, "未绑定需求的节点不因命中而被判完成"

    # 再改一次任务清单：证据事实要继承下来，digest 不变就不发重复事件
    loop.state.turn = 3
    _tasklist(loop, [{"id": "n1", "title": "产出 county", "status": "running"}])
    events = [event for event in _trace_events(tmp_path) if event.get("event") == "task_graph"]
    assert len(events) == 2


# ------------------------------ 6：finish 后提示必须真的送到模型（DAIR-473 C）
class _RecordingLLM(_ScriptedLLM):
    """记下每次请求的 messages，供断言「提示有没有进到下一次调用里」。"""

    def __init__(self, responses):
        super().__init__(responses)
        self.sent: list[list[dict]] = []

    def chat(self, messages, **kwargs):
        self.sent.append([dict(message) for message in messages])
        return super().chat(messages, **kwargs)


def _events(tmp_path: Path, event: str) -> list[dict]:
    path = tmp_path / TRACE
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if json.loads(line).get("event") == event
    ]


def test_finish_nudge_reaches_the_model(tmp_path: Path):
    """finish 之后必须还有一次 LLM 调用，且那次请求里带着提示。

    两轮真 run 实测（DAIR-472）：``tool_result(finish)`` 后面直接是 ``run_end``，
    提示写进了 messages 却再没有 ``llm_request`` —— 这段逻辑等于 dead code。
    """
    llm = _RecordingLLM(
        [
            _tc(
                "update_tasklist",
                {"items": [{"id": "n1", "title": "产出 county", "status": "pending", "requirement_ids": ["r1"]}]},
            ),
            _tc("finish", {"summary": "已交付", "methodology": "裁剪", "artifacts": []}),
            _tc("finish", {"summary": "补充说明后再次交付", "methodology": "裁剪", "artifacts": []}),
        ]
    )
    loop = _make_loop(tmp_path, llm_client=llm, max_turns=10)

    state = loop.run("测试任务", requirements=[{"id": "r1", "text": "产出 county"}])

    assert state.status == "completed", "提示不阻断 finish"
    assert len(llm.sent) >= 3, "finish 之后要多给一轮（≥1 次 LLM 调用）"
    assert any("[系统提示]" in str(m.get("content")) for m in llm.sent[-1]), "提示必须进到下一次请求里"
    assert "n1" in str(llm.sent[-1])

    # trace 口径（基准那边就是这么查的）：finish 的 tool_result 之后还有 llm_result
    finish_seq = [e["seq"] for e in _events(tmp_path, "tool_result") if (e.get("payload") or {}).get("tool") == "finish"]
    result_seqs = [e["seq"] for e in _events(tmp_path, "llm_result")]
    assert finish_seq and any(seq > finish_seq[0] for seq in result_seqs)


def test_finish_stays_completed_when_model_does_not_finish_again(tmp_path: Path):
    """给了那一轮、模型却没再 finish：仍按已通过的验收收尾，不许拖成 max_turns。"""
    llm = _RecordingLLM(
        [
            _tc(
                "update_tasklist",
                {"items": [{"id": "n1", "title": "产出 county", "status": "pending", "requirement_ids": ["r1"]}]},
            ),
            _tc("finish", {"summary": "已交付", "methodology": "裁剪", "artifacts": []}),
            _tc("list_templates", {"query": ""}),  # 读了提示但没再 finish
        ]
    )
    loop = _make_loop(tmp_path, llm_client=llm, max_turns=3)  # 预算很小：拖一轮就撞上限

    state = loop.run("测试任务", requirements=[{"id": "r1", "text": "产出 county"}])

    assert state.status == "completed"
    assert state.turn == 3
