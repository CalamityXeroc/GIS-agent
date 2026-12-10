# -*- coding: utf-8 -*-
"""S3-B 每步断言：``step_verdict`` 进观察（建议，不拦截）。

五条硬判据（DAIR-453 验收）：

1. 本步产出命中 checks 且全过 → ``failed == []``，``ok`` 不变；
2. 命中且失败 → ``ok`` 仍为 True、``failed`` 非空、hint 被追加（不覆盖原 hint）；
3. 本步无新增产物 → 不产生 ``step_verdict``；
4. ``step_verdict_enabled=False`` → 一次量测都不做（连事实缓存都不读）；
5. 5 个 checks 的路径不新增 ``code_runner.run`` 调用（mock 计数）。

另加两条：非廉价类型（``topology.*``）只记 skipped；trace 里有一条
``step_verdict`` 事件。

不需要 ArcGIS：execute_code 的 code_runner 是假的，事实来自 verifier 的
``_structural_cache``（``structural_check`` 算过之后留下的记录）。
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

from gis_cli.engine.loop import AgentLoop, LoopConfig
from gis_cli.engine.state import Observation, Requirement, TaskState
from gis_cli.engine.tool_codec import Action
from gis_cli.engine.tools import EngineContext, build_default_registry
from gis_cli.requirements.extractor import normalize_checks
from gis_cli.trace.recorder import RunRecorder

ARTIFACT = "output/result_data.gdb/county"


def _key(kind: str, path: str = ARTIFACT, req: str = "r2") -> tuple[str, str, str]:
    """挂起队列的键：``(path, req, type)``（DAIR-462 起按检查项存，不再按 path）。"""
    return (path, req, kind)


class _CountingRunner:
    """只数调用次数的 code_runner（step_verdict 不许新增调用）。"""

    def __init__(self, result: dict | None = None) -> None:
        self.calls = 0
        self.codes: list[str] = []
        self.result = {"output": ARTIFACT} if result is None else result

    def run(self, code, timeout=None, workspace=None):
        self.calls += 1
        self.codes.append(code)
        return SimpleNamespace(
            ok=True, stdout="", stderr="", result=self.result, error=None,
            display_images=[], duration_ms=1,
        )


class _FactVerifier:
    """只提供 structural_check 的缓存（绝不跑内核）。"""

    def __init__(self, records: list[dict] | None = None) -> None:
        self._structural_cache = {("cached",): list(records or [])}
        self.structural_calls = 0

    def structural_check(self, artifacts):  # pragma: no cover - 调了就说明违约
        self.structural_calls += 1
        raise AssertionError("step_verdict 不许新开内核往返")

    def verify(self, state):
        return {"pass": True, "summary": "ok"}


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
    checks: list[dict] | None = None,
    facts: list[dict] | None = None,
    runner: _CountingRunner | None = None,
    verifier=None,
    enabled: bool = True,
) -> tuple[AgentLoop, _CountingRunner, _FactVerifier]:
    (tmp_path / "output").mkdir(parents=True, exist_ok=True)
    runner = runner or _CountingRunner()
    verifier = verifier or _FactVerifier(facts)
    loop = AgentLoop(
        workspace=tmp_path,
        llm_client=object(),  # 直接调 _handle_action，用不到模型
        registry=build_default_registry(),
        context=EngineContext(workspace=tmp_path, code_runner=runner),
        code_runner=runner,
        verifier=verifier,
        recorder=RunRecorder("run_step", tmp_path / ".gis_agent" / "traces"),
        config=LoopConfig(max_turns=3, step_verdict_enabled=enabled),
        auto_extract_requirements=False,
    )
    loop.state = TaskState(run_id="run_step", goal="测试", workspace=str(tmp_path))
    loop.context.state = loop.state
    if checks is not None:
        loop.state.requirements.append(Requirement(id="r2", text="产出 county", checks=checks))
    return loop, runner, verifier


def _exec(loop: AgentLoop) -> Observation:
    action = Action(
        kind="tool",
        tool="execute_code",
        args={"code": "print('ok')", "description": "产出 county"},
    )
    observation, _ = loop._handle_action(action)
    return observation


def _trace_events(tmp_path: Path) -> list[dict]:
    path = tmp_path / ".gis_agent" / "traces" / "run_step.jsonl"
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


# ---------------------------------------------------------------- 验收 1：全过
def test_step_verdict_all_pass_keeps_observation_ok(tmp_path: Path):
    checks = [
        {"type": "vector_exists", "path": ARTIFACT},
        {"type": "feature_count_equal", "path": ARTIFACT, "value": 385},
        {"type": "fields_present", "path": "output/result_data.gdb", "value": ["code", "name"]},
    ]
    loop, _, _ = _make_loop(tmp_path, checks=checks, facts=[_county_fact(tmp_path)])

    observation = _exec(loop)

    assert observation.ok is True
    verdict = observation.data["step_verdict"]
    assert verdict["failed"] == []
    assert (verdict["checked"], verdict["passed"]) == (3, 3)
    assert observation.hint == "" or "不符" not in observation.hint


# ------------------------------------------------------- 验收 2：失败只建议
def test_step_verdict_failure_is_advisory_only(tmp_path: Path):
    checks = [{"type": "feature_count_equal", "path": ARTIFACT, "value": 385}]
    loop, runner, verifier = _make_loop(
        tmp_path, checks=checks, facts=[_county_fact(tmp_path, feature_count=120)]
    )

    observation = _exec(loop)

    # 硬规则：ok 不许从 True 变 False，不许触发 repair（run 只被调 1 次）
    assert observation.ok is True
    assert runner.calls == 1
    assert verifier.structural_calls == 0
    verdict = observation.data["step_verdict"]
    assert verdict["failed"], "命中且失败必须给出 failed"
    assert verdict["failed"][0]["req"] == "r2"
    assert "385" in verdict["failed"][0]["detail"] and "120" in verdict["failed"][0]["detail"]
    assert "本步产物与需求 r2 不符" in observation.hint
    assert "先修再继续" in observation.hint
    assert loop.state.status != "failed"


def test_step_verdict_appends_hint_without_overwriting(tmp_path: Path):
    """原有 hint（如执行告警/卫生提示）必须保留，只在后面追加。"""
    loop, _, _ = _make_loop(
        tmp_path,
        checks=[{"type": "feature_count_equal", "path": ARTIFACT, "value": 385}],
        facts=[_county_fact(tmp_path, feature_count=120)],
    )
    loop.state.artifacts.append(str(tmp_path / ARTIFACT))
    observation = Observation(ok=True, summary="执行成功", data={}, hint="已有提示")

    loop._step_verdict(
        Action(kind="tool", tool="execute_code", args={}), observation
    )

    assert observation.hint.startswith("已有提示")
    assert "本步产物与需求 r2 不符" in observation.hint


# ------------------------------------------- 验收 3：本步无新增产物 → 静默
def test_step_verdict_silent_when_no_new_artifacts(tmp_path: Path):
    checks = [{"type": "feature_count_equal", "path": ARTIFACT, "value": 385}]
    loop, runner, _ = _make_loop(tmp_path, checks=checks, facts=[_county_fact(tmp_path)])

    first = _exec(loop)
    second = _exec(loop)  # 同一个产物，不算「本步新增」

    assert first.data["step_verdict"]["checked"] == 1
    assert not (isinstance(second.data, dict) and "step_verdict" in second.data)
    assert runner.calls == 2
    # trace 里也只记了一次（第二步没有 step_verdict 事件）
    events = [e for e in _trace_events(tmp_path) if e.get("event") == "step_verdict"]
    assert len(events) == 1


def test_step_verdict_silent_when_no_check_hits(tmp_path: Path):
    """产物与检查项路径不匹配 → 不产生 step_verdict（不制造噪声）。"""
    loop, _, _ = _make_loop(
        tmp_path,
        checks=[{"type": "vector_exists", "path": "output/other.gdb/roads"}],
        facts=[_county_fact(tmp_path)],
    )

    observation = _exec(loop)

    assert not (isinstance(observation.data, dict) and "step_verdict" in observation.data)


# ------------------------------------------------------- 验收 4：关闭即零开销
def test_step_verdict_disabled_touches_nothing(tmp_path: Path):
    class _ExplodingVerifier:
        structural_calls = 0

        @property
        def _structural_cache(self):
            raise AssertionError("step_verdict 关闭时不许读事实缓存")

        def structural_check(self, artifacts):  # pragma: no cover - 调了就说明违约
            raise AssertionError("step_verdict 不许新开内核往返")

        def verify(self, state):
            return {"pass": True, "summary": "ok"}

    checks = [{"type": "feature_count_equal", "path": ARTIFACT, "value": 385}]
    loop, runner, _ = _make_loop(
        tmp_path,
        checks=checks,
        verifier=_ExplodingVerifier(),
        enabled=False,
    )

    observation = _exec(loop)

    assert observation.ok is True
    assert runner.calls == 1
    assert not (isinstance(observation.data, dict) and "step_verdict" in observation.data)
    assert not [e for e in _trace_events(tmp_path) if e.get("event") == "step_verdict"]


# ------------------------------------------------- 验收 5：不新增内核往返
def test_step_verdict_with_five_checks_adds_no_kernel_call(tmp_path: Path):
    checks = [
        {"type": "vector_exists", "path": ARTIFACT},
        {"type": "crs_wkid", "path": ARTIFACT, "value": 4547},
        {"type": "feature_count_equal", "path": ARTIFACT, "value": 385},
        {"type": "fields_present", "path": ARTIFACT, "value": ["code"]},
        {"type": "count_equal", "path": ARTIFACT, "value": 385},
    ]
    loop, runner, verifier = _make_loop(
        tmp_path, checks=checks, facts=[_county_fact(tmp_path)]
    )

    observation = _exec(loop)

    assert runner.calls == 1, f"step_verdict 不许新增 code_runner.run 调用: {runner.codes}"
    assert verifier.structural_calls == 0
    verdict = observation.data["step_verdict"]
    assert verdict["checked"] == 5
    assert verdict["passed"] == 5
    assert verdict["failed"] == []


# ------------------------------------------------------ 其余类型只记 skipped
def test_step_verdict_skips_non_cheap_types(tmp_path: Path):
    checks = [
        {"type": "topology.no_overlap", "path": ARTIFACT},
        {"type": "feature_count_equal", "path": ARTIFACT, "value": 385},
    ]
    loop, runner, _ = _make_loop(tmp_path, checks=checks, facts=[_county_fact(tmp_path)])

    observation = _exec(loop)

    verdict = observation.data["step_verdict"]
    assert verdict["checked"] == 1
    assert verdict["skipped"] == [
        {"req": "r2", "type": "topology.no_overlap", "reason": "not cheap"}
    ]
    assert runner.calls == 1


def test_step_verdict_skips_when_no_cached_facts(tmp_path: Path):
    """有 checks 但结构体检还没跑过 → skipped，绝不自作主张开内核去量。"""
    checks = [{"type": "feature_count_equal", "path": ARTIFACT, "value": 385}]
    loop, runner, verifier = _make_loop(tmp_path, checks=checks, facts=[])

    observation = _exec(loop)

    verdict = observation.data["step_verdict"]
    assert verdict["checked"] == 0
    assert verdict["skipped"] == [
        {"req": "r2", "type": "feature_count_equal", "reason": "no cheap facts"}
    ]
    assert runner.calls == 1
    assert verifier.structural_calls == 0


# ---------------------------------------- 词表一致性：conservation.count_matches
def test_step_verdict_count_matches_failure_is_advisory(tmp_path: Path):
    """extractor 真实给出的 ``conservation.count_matches`` 必须能被 step 断言跑起来。

    这条经 ``normalize_checks`` 造 check（而不是手写 dict）：extractor 只保留
    registry 里的类型，手写别的类型会绕过词表，测不出「两侧脱节」这个 bug。
    """
    kept, _stats = normalize_checks(
        [{"type": "conservation.count_matches", "path": ARTIFACT, "expected": 385}], "r2"
    )
    assert [c["type"] for c in kept] == ["conservation.count_matches"]

    loop, runner, verifier = _make_loop(
        tmp_path, checks=kept, facts=[_county_fact(tmp_path, feature_count=120)]
    )

    observation = _exec(loop)

    # 建议不拦截：ok 不变、只跑一次代码、不新开内核往返
    assert observation.ok is True
    assert runner.calls == 1
    assert verifier.structural_calls == 0
    verdict = observation.data["step_verdict"]
    assert verdict["checked"] == 1
    detail = verdict["failed"][0]["detail"]
    assert "120" in detail and "385" in detail
    assert "不符" in observation.hint


def test_step_verdict_count_matches_all_pass(tmp_path: Path):
    """产出与需求一致时 ``conservation.count_matches`` 判过，不进 failed。"""
    kept, _stats = normalize_checks(
        [{"type": "conservation.count_matches", "path": ARTIFACT, "expected": 385}], "r2"
    )
    assert [c["type"] for c in kept] == ["conservation.count_matches"]

    loop, _, _ = _make_loop(tmp_path, checks=kept, facts=[_county_fact(tmp_path)])

    observation = _exec(loop)

    verdict = observation.data["step_verdict"]
    assert verdict["checked"] == 1
    assert verdict["passed"] == 1
    assert verdict["failed"] == []
    assert "不符" not in (observation.hint or "")


# ------------------------------- facts 缺口：验收之后再补判一次（DAIR-458）
def test_step_verdict_retries_pending_when_facts_arrive(tmp_path: Path):
    """产物刚写出那一步必然没有结构体检事实 → skipped；验收后事实到了要补判。

    真 run 里 ``_structural_cache`` 只在 ``verify_outputs`` 的 ``structural_check``
    里产生，所以「本步新增产物」的 check 一定先落 skipped。不补判的话基准路径上
    ``checked`` 恒为 0（DAIR-458 的验收 1 就量不到）。
    """
    checks = [{"type": "feature_count_equal", "path": ARTIFACT, "value": 385}]
    verifier = _FactVerifier([])  # 还没有任何事实
    loop, runner, _ = _make_loop(tmp_path, checks=checks, verifier=verifier)

    first = _exec(loop)

    verdict = first.data["step_verdict"]
    assert verdict["checked"] == 0
    assert verdict["skipped"] == [
        {"req": "r2", "type": "feature_count_equal", "reason": "no cheap facts"}
    ]
    assert loop._pending_step_checks == {_key("feature_count_equal")}

    # verify_outputs 跑完 structural_check → 事实落缓存（这里直接模拟落缓存）
    verifier._structural_cache[("after-verify",)] = [_county_fact(tmp_path)]
    observation = Observation(ok=True, summary="验收通过", data={})
    loop._step_verdict(Action(kind="tool", tool="verify_outputs", args={}), observation)

    verdict = observation.data["step_verdict"]
    assert (verdict["checked"], verdict["passed"]) == (1, 1)
    assert verdict["failed"] == []
    assert loop._pending_step_checks == set(), "判过的不许一直挂着"
    assert runner.calls == 1, "补判不许新开代码执行"
    events = [e for e in _trace_events(tmp_path) if e.get("event") == "step_verdict"]
    assert len(events) == 2


def test_step_verdict_retry_also_judges_failed_verification(tmp_path: Path):
    """验收不通过的那次也补判：事实已经算出来了，判不判与验收结论无关。"""
    checks = [{"type": "feature_count_equal", "path": ARTIFACT, "value": 385}]
    verifier = _FactVerifier([])
    loop, _, _ = _make_loop(tmp_path, checks=checks, verifier=verifier)
    _exec(loop)

    verifier._structural_cache[("after-verify",)] = [_county_fact(tmp_path, feature_count=120)]
    observation = Observation(ok=False, summary="验收不通过", data={})
    loop._step_verdict(Action(kind="tool", tool="verify_outputs", args={}), observation)

    assert observation.ok is False, "补判不许改 observation.ok"
    verdict = observation.data["step_verdict"]
    assert verdict["checked"] == 1 and verdict["failed"]
    assert "本步产物与需求 r2 不符" in observation.hint


def test_step_verdict_pending_survives_later_steps(tmp_path: Path):
    """两个产物先后写出：先挂起的 r1 不能被 r2 那一步覆盖掉（真 run 踩过）。"""
    # 用 ``crs_wkid``：工作区事实只给 ``exists``/``kind``、给不出 wkid，所以这两条
    # 一定先落 skipped（``vector_exists`` 自 DAIR-471 起会被文件系统直接判掉，
    # 测不到「挂起」这条路径）。
    checks = [
        {"type": "crs_wkid", "path": "output/a.gdb/alpha", "value": 32610},
        {"type": "crs_wkid", "path": "output/a.gdb/beta", "value": 32610},
    ]
    verifier = _FactVerifier([])
    loop, _, _ = _make_loop(tmp_path, checks=checks, verifier=verifier)
    alpha = str(tmp_path / "output/a.gdb/alpha")
    beta = str(tmp_path / "output/a.gdb/beta")
    loop.state.artifacts.append(alpha)
    loop._step_verdict(Action(kind="tool", tool="execute_code", args={}), Observation(ok=True, summary="a", data={}))
    loop.state.artifacts.append(beta)
    loop._step_verdict(Action(kind="tool", tool="execute_code", args={}), Observation(ok=True, summary="b", data={}))

    assert loop._pending_step_checks == {
        _key("crs_wkid", "output/a.gdb/alpha"),
        _key("crs_wkid", "output/a.gdb/beta"),
    }

    verifier._structural_cache[("after-verify",)] = [
        {"path": alpha, "exists": True, "kind": "FeatureClass", "geom_type": "Point", "wkid": 32610},
        {"path": beta, "exists": True, "kind": "FeatureClass", "geom_type": "Point", "wkid": 32610},
    ]
    observation = Observation(ok=True, summary="验收通过", data={})
    loop._step_verdict(Action(kind="tool", tool="verify_outputs", args={}), observation)

    verdict = observation.data["step_verdict"]
    assert (verdict["checked"], verdict["passed"]) == (2, 2)
    assert verdict["skipped"] == []
    assert loop._pending_step_checks == set()


def test_step_verdict_failed_step_parks_its_checks(tmp_path: Path):
    """失败的步骤不判定，但命中产物的检查项要挂起 —— 否则那批 checks 永远判不到。

    真 run 踩过：一次失败的 ``create_map`` 把已有的 landcover_clip 登记成产物，
    快照随之推进，r2 的 checks 再也没有“本步新增产物”可命中（DAIR-458）。
    """
    checks = [{"type": "raster_exists", "path": ARTIFACT}]
    verifier = _FactVerifier([])
    loop, runner, _ = _make_loop(tmp_path, checks=checks, verifier=verifier)
    loop.state.artifacts.append(str(tmp_path / ARTIFACT))
    observation = Observation(ok=False, summary="建图失败", data={})

    loop._step_verdict(Action(kind="tool", tool="create_map", args={}), observation)

    assert not (isinstance(observation.data, dict) and "step_verdict" in observation.data)
    assert loop._pending_step_checks == {_key("raster_exists")}

    verifier._structural_cache[("after-verify",)] = [
        {"path": str(tmp_path / ARTIFACT), "exists": True, "kind": "RasterDataset", "band_count": 1}
    ]
    retry_observation = Observation(ok=True, summary="验收通过", data={})
    loop._step_verdict(Action(kind="tool", tool="verify_outputs", args={}), retry_observation)

    assert retry_observation.data["step_verdict"]["checked"] == 1
    assert runner.calls == 0


def test_step_verdict_pending_not_retried_on_other_tools(tmp_path: Path):
    """挂起的检查项只在 verify_outputs 补判，别的动作不许重复刷 skipped。"""
    checks = [{"type": "feature_count_equal", "path": ARTIFACT, "value": 385}]
    loop, _, _ = _make_loop(tmp_path, checks=checks, facts=[])
    _exec(loop)

    observation = Observation(ok=True, summary="清单更新", data={})
    loop._step_verdict(Action(kind="tool", tool="update_tasklist", args={}), observation)

    assert not (isinstance(observation.data, dict) and "step_verdict" in observation.data)
    assert loop._pending_step_checks == {_key("feature_count_equal")}


# ------------------- 混合结局：已判过的那条不再重复判（DAIR-462）
def test_step_verdict_mixed_pending_judges_once(tmp_path: Path):
    """同一 path 两条 check、混合结局：判失败的那条不再每轮重刷（DAIR-462）。

    旧行为：pending 按 path 存、按 path 摘，加上验收补判把「已判 false 的 path」
    一起带上 → 连续 3 次 ``verify_outputs`` 各产出一条完全相同的 ``failed``，
    ``checked`` 每次 +1，hint 也重复追加。
    """
    checks = [
        {"type": "feature_count_equal", "path": ARTIFACT, "value": 385},
        {"type": "crs_wkid", "path": ARTIFACT, "value": 4547},
    ]
    verifier = _FactVerifier([])
    loop, runner, _ = _make_loop(tmp_path, checks=checks, verifier=verifier)
    # 成功的非 hook 工具登记产物：只挂起、不判定，两条都进 pending
    loop.state.artifacts.append(str(tmp_path / ARTIFACT))
    loop._step_verdict(
        Action(kind="tool", tool="create_map", args={}),
        Observation(ok=True, summary="建图成功", data={}),
    )
    assert loop._pending_step_checks == {
        _key("feature_count_equal"),
        _key("crs_wkid"),
    }

    # 有 feature_count 可判（120 ≠ 385），但记录永远没有 wkid
    verifier._structural_cache[("after-verify",)] = [
        _county_fact(tmp_path, feature_count=120, wkid=None)
    ]
    first = Observation(ok=True, summary="验收通过", data={})
    loop._step_verdict(Action(kind="tool", tool="verify_outputs", args={}), first)

    verdict = first.data["step_verdict"]
    assert [item["type"] for item in verdict["failed"]] == ["feature_count_equal"]
    assert "本步产物与需求 r2 不符" in first.hint

    for _ in range(2):
        again = Observation(ok=True, summary="验收通过", data={})
        loop._step_verdict(Action(kind="tool", tool="verify_outputs", args={}), again)
        payload = again.data.get("step_verdict") if isinstance(again.data, dict) else None
        assert not (payload or {}).get("failed"), "已判过的那条不许每轮重复判"
        assert "不符" not in (again.hint or "")
        assert loop._pending_step_checks == {_key("crs_wkid")}, "缺事实的那条仍挂着"
    assert runner.calls == 0


def test_step_verdict_skip_reported_once(tmp_path: Path):
    """事实永远不到：同一条 skipped 只记一次，pending 保留继续等（DAIR-462）。"""
    checks = [{"type": "crs_wkid", "path": ARTIFACT, "value": 4547}]
    verifier = _FactVerifier([])
    loop, runner, _ = _make_loop(tmp_path, checks=checks, verifier=verifier)

    _exec(loop)  # 产物写出那一步必然没有事实 → skipped + 挂起
    assert loop._pending_step_checks == {_key("crs_wkid")}

    for _ in range(3):
        observation = Observation(ok=True, summary="验收通过", data={})
        loop._step_verdict(Action(kind="tool", tool="verify_outputs", args={}), observation)
        assert loop._pending_step_checks == {_key("crs_wkid")}, "事实没到，挂起不许清"

    skips = [
        item
        for event in _trace_events(tmp_path)
        if event.get("event") == "step_verdict"
        for item in (event.get("payload") or {}).get("skipped") or []
    ]
    assert skips == [{"req": "r2", "type": "crs_wkid", "reason": "no cheap facts"}]
    assert runner.calls == 1


def test_step_verdict_successful_non_hook_artifact_parks(tmp_path: Path):
    """成功的 ``create_map`` 登记 check 指向的产物 → 挂起，下一次验收补判（DAIR-462）。

    旧行为：``ok=True`` 的非 hook 分支直接 return，产物已并入快照、之后永远不算
    「本步新增」→ 该 check 永久漏判（覆盖率缺口）。
    """
    checks = [{"type": "raster_exists", "path": ARTIFACT}]
    verifier = _FactVerifier([])
    loop, runner, _ = _make_loop(tmp_path, checks=checks, verifier=verifier)
    loop.state.artifacts.append(str(tmp_path / ARTIFACT))

    observation = Observation(ok=True, summary="建图成功", data={})
    loop._step_verdict(Action(kind="tool", tool="create_map", args={}), observation)

    assert not (isinstance(observation.data, dict) and "step_verdict" in observation.data)
    assert loop._pending_step_checks == {_key("raster_exists")}

    verifier._structural_cache[("after-verify",)] = [
        {"path": str(tmp_path / ARTIFACT), "exists": True, "kind": "RasterDataset", "band_count": 1}
    ]
    retry = Observation(ok=True, summary="验收通过", data={})
    loop._step_verdict(Action(kind="tool", tool="verify_outputs", args={}), retry)

    verdict = retry.data["step_verdict"]
    assert (verdict["checked"], verdict["passed"]) == (1, 1)
    assert loop._pending_step_checks == set()
    assert runner.calls == 0


# ------------------------ runner 传入 requirements 时 checks 的来源（防回退）
_BENCH_TASKS = Path(__file__).resolve().parents[1] / "benchmark" / "tasks"
_S4_TASKS = (
    "gis14_am_task2b_dem_landcover",
    "am_task1a_projection",
    "gis14_am_task3a_landcover_cloud_fix",
)


def _bench_requirements(task_id: str) -> list[Requirement]:
    """按 ``benchmark/runner.py`` 的路径取 requirements（yaml → Requirement.from_dict）。"""
    import yaml

    task = yaml.safe_load((_BENCH_TASKS / f"{task_id}.yaml").read_text(encoding="utf-8"))
    return [Requirement.from_dict(item) for item in task.get("requirements") or []]


def test_benchmark_task_checks_survive_the_runner_path():
    """benchmark 的 checks 必须写在任务 yaml 里：runner 直接传 requirements，不走提取器。

    没有这条，``step_verdict`` 在基准路径上恒 ``matched=0``（DAIR-455 量到 0/36）。
    """
    for task_id in _S4_TASKS:
        reqs = _bench_requirements(task_id)
        assert any(req.checks for req in reqs), f"{task_id} 的 requirements 没有 checks"
        for req in reqs:
            for check in req.checks:
                assert check["type"] in AgentLoop._CHEAP_CHECK_TYPES, (
                    f"{task_id}/{req.id}: {check['type']} 不是廉价类型，单步永远 skipped"
                )
                assert str(check["path"]).startswith("output/"), f"{task_id}/{req.id}: {check}"


def test_benchmark_task_check_reaches_a_step_verdict(tmp_path: Path):
    """yaml 里的 check 真能跑到 ``step_verdict``：命中产物 + 有事实 → checked>0。"""
    reqs = _bench_requirements("gis14_am_task2b_dem_landcover")
    assert [c["type"] for r in reqs for c in r.checks] == [
        "raster_exists", "crs_wkid", "raster_exists", "crs_wkid",
    ]
    facts = [
        {"path": str(tmp_path / "output/result_data.gdb/dem_clip"), "exists": True,
         "kind": "RasterDataset", "band_count": 1, "wkid": 32610},
        {"path": str(tmp_path / "output/result_data.gdb/landcover_clip"), "exists": True,
         "kind": "RasterDataset", "band_count": 1, "wkid": 32610},
    ]
    loop, runner, verifier = _make_loop(tmp_path, facts=facts)
    loop.state.requirements = reqs
    loop.state.artifacts = [str(tmp_path / "output/result_data.gdb/dem_clip")]

    observation = _exec(loop)

    verdict = observation.data["step_verdict"]
    assert (verdict["checked"], verdict["passed"]) == (2, 2)
    assert verdict["failed"] == []
    assert runner.calls == 1 and verifier.structural_calls == 0


# ------------------------------------- DAIR-471：不调 verify_outputs 也能判
def _write_filegdb(tmp_path: Path, members: list[str], *, raster: tuple[str, ...] = ()) -> Path:
    """造一个真 GDB 的系统目录（与真库同形：长度前缀 + UTF-8 名字）。

    GDB 内要素类/栅格在文件系统上没有路径，事实只能从 ``a00000001.gdbtable`` 读；
    栅格成员带 ``fras_ras_<名字>`` 辅助表（真库实测就是这样）。
    """
    gdb = tmp_path / "output" / "result_data.gdb"
    gdb.mkdir(parents=True, exist_ok=True)
    (gdb / "gdb").write_bytes(b"")
    (gdb / "timestamps").write_bytes(b"")
    payload = bytearray()
    for name in [*members, *(f"fras_ras_{item}" for item in raster)]:
        raw = name.encode("utf-8")
        payload += bytes([len(raw)]) + raw
    (gdb / "a00000001.gdbtable").write_bytes(bytes(payload))
    return gdb


def test_step_verdict_judges_filegdb_members_without_verify_outputs(tmp_path: Path):
    """不调 ``verify_outputs``：GDB 成员存在 → passed，不存在 → failed（DAIR-471）。

    这条走生产路径：``_handle_action`` → ``_step_verdict``，事实来自工作区文件系统
    （verifier 缓存是空的，``structural_check`` 一次都没跑）。
    """
    _write_filegdb(tmp_path, ["county", "kde_1982_1986"], raster=("kde_1982_1986",))
    checks = [
        {"type": "vector_exists", "path": "output/result_data.gdb/county"},
        {"type": "vector_exists", "path": "output/result_data.gdb/missing_fc"},
        {"type": "raster_exists", "path": "output/result_data.gdb/kde_1982_1986"},
    ]
    loop, runner, verifier = _make_loop(
        tmp_path,
        checks=checks,
        verifier=_FactVerifier([]),
        runner=_CountingRunner(result={"output": "output/result_data.gdb"}),
    )

    observation = _exec(loop)

    verdict = observation.data["step_verdict"]
    assert (verdict["checked"], verdict["passed"]) == (3, 2)
    assert verdict["skipped"] == []
    assert [item["path"] for item in verdict["judged"]] == [
        "output/result_data.gdb/county",
        "output/result_data.gdb/missing_fc",
        "output/result_data.gdb/kde_1982_1986",
    ]
    assert [item["path"] for item in verdict["failed"]] == ["output/result_data.gdb/missing_fc"]
    assert "不存在" in verdict["failed"][0]["detail"]
    # 硬边界：ok 不翻转、不触发 repair、不新开内核往返
    assert observation.ok is True
    assert runner.calls == 1 and verifier.structural_calls == 0
    assert loop.state.status != "failed"


def test_step_verdict_passes_existing_shapefile(tmp_path: Path):
    """普通文件产物（shapefile）：存在 → passed，同样不碰内核（DAIR-471）。"""
    (tmp_path / "output").mkdir(parents=True, exist_ok=True)
    (tmp_path / "output" / "county_pop.shp").write_bytes(b"x")
    checks = [{"type": "vector_exists", "path": "output/county_pop.shp"}]
    loop, runner, verifier = _make_loop(
        tmp_path,
        checks=checks,
        verifier=_FactVerifier([]),
        runner=_CountingRunner(result={"output": "output/county_pop.shp"}),
    )

    observation = _exec(loop)

    verdict = observation.data["step_verdict"]
    assert (verdict["checked"], verdict["passed"], verdict["failed"]) == (1, 1, [])
    assert runner.calls == 1 and verifier.structural_calls == 0


def test_step_verdict_fails_missing_product(tmp_path: Path):
    """产物不存在 → ``vector_exists`` 判 failed（不是 skipped），ok 仍为 True。"""
    checks = [{"type": "vector_exists", "path": "output/county_pop.shp"}]
    loop, runner, verifier = _make_loop(
        tmp_path,
        checks=checks,
        verifier=_FactVerifier([]),
        runner=_CountingRunner(result={"output": "output/county_pop.shp"}),
    )

    observation = _exec(loop)

    verdict = observation.data["step_verdict"]
    assert (verdict["checked"], verdict["passed"]) == (1, 0)
    assert verdict["failed"][0]["path"] == "output/county_pop.shp"
    assert "不存在" in verdict["failed"][0]["detail"]
    assert observation.ok is True
    assert runner.calls == 1 and verifier.structural_calls == 0


def test_step_verdict_skips_fake_gdb_instead_of_failing(tmp_path: Path):
    """``os.makedirs`` 建出来的假 GDB：读不到系统目录 → skipped，不许判 failed。"""
    (tmp_path / "output" / "result_data.gdb").mkdir(parents=True)
    checks = [{"type": "vector_exists", "path": "output/result_data.gdb/county"}]
    loop, _, _ = _make_loop(
        tmp_path,
        checks=checks,
        verifier=_FactVerifier([]),
        runner=_CountingRunner(result={"output": "output/result_data.gdb"}),
    )

    observation = _exec(loop)

    verdict = observation.data["step_verdict"]
    assert verdict["checked"] == 0
    assert verdict["skipped"] == [
        {"req": "r2", "type": "vector_exists", "reason": "no cheap facts"}
    ]


def test_step_verdict_fills_kind_from_workspace_when_cache_is_thin(tmp_path: Path):
    """内核没起来时缓存记录只有 ``exists``；kind 由工作区事实补上才能判（DAIR-471）。"""
    _write_filegdb(tmp_path, ["county"])
    thin = [{"path": str(tmp_path / ARTIFACT), "exists": True, "size": None}]
    loop, _, _ = _make_loop(
        tmp_path,
        checks=[{"type": "vector_exists", "path": ARTIFACT}],
        facts=thin,
    )

    observation = _exec(loop)

    verdict = observation.data["step_verdict"]
    assert (verdict["checked"], verdict["passed"]) == (1, 1)
    assert verdict["skipped"] == []


def test_step_verdict_ignores_container_kind_for_member_checks(tmp_path: Path):
    """``verify_outputs`` 只验过 GDB 容器时，容器记录不能代表成员（DAIR-500）。

    容器记录的 ``kind`` 是 ``Workspace``（arcpy ``Describe`` 对 GDB 目录的 dataType），
    不许盖掉工作区事实为成员判出的 ``FeatureClass``；容器的 ``exists`` 也不许把
    「库里没有这个成员」翻成存在。走生产路径 ``_handle_action`` → ``_step_verdict``。
    """
    _write_filegdb(tmp_path, ["county"])
    container = [
        {
            "path": str(tmp_path / "output/result_data.gdb"),
            "exists": True,
            "kind": "Workspace",
        }
    ]
    checks = [
        {"type": "vector_exists", "path": ARTIFACT},
        {"type": "vector_exists", "path": "output/result_data.gdb/missing_fc"},
    ]
    loop, runner, verifier = _make_loop(
        tmp_path,
        checks=checks,
        facts=container,
        runner=_CountingRunner(result={"output": "output/result_data.gdb"}),
    )

    observation = _exec(loop)

    verdict = observation.data["step_verdict"]
    assert (verdict["checked"], verdict["passed"]) == (2, 1)
    assert verdict["skipped"] == []
    assert [item["path"] for item in verdict["failed"]] == [
        "output/result_data.gdb/missing_fc"
    ]
    # 硬边界：ok 不翻转、不触发 repair、不新开内核往返
    assert observation.ok is True
    assert runner.calls == 1 and verifier.structural_calls == 0


def test_workspace_fact_is_conservative(tmp_path: Path):
    """判不出来就返回 ``None``（工作区外路径 / 不认识的扩展名 / 假 GDB）。"""
    from gis_cli.engine.cheap_facts import workspace_fact

    assert workspace_fact(tmp_path, "C:/tmp/x.shp") is None
    assert workspace_fact(tmp_path, "output/../x.shp") is None
    assert workspace_fact(tmp_path, "") is None
    (tmp_path / "output").mkdir(parents=True, exist_ok=True)
    assert workspace_fact(tmp_path, "output/missing.shp") == {
        "path": "output/missing.shp",
        "exists": False,
    }
    (tmp_path / "output" / "notes.xyz").write_text("x", encoding="utf-8")
    assert workspace_fact(tmp_path, "output/notes.xyz") is None


# ------------------------------------ 已经判 false 的 check 必须能翻案（DAIR-473）
def test_failed_check_is_rejudged_after_product_appears(tmp_path: Path):
    """产物后补上 → 下一步重判成 passed，不再停在 ``skipped: no cheap facts``。

    真 run 证据（DAIR-472，task2b）：``seq 25`` 判 ``dem_clip`` 不存在（当时确实
    没生成），``seq 124`` 产物早已生成，同一个 check 却变成 ``skipped: no cheap
    facts``，finish 时 ``checks_failed`` 仍是 1、节点 t2 永远出不了 done。
    """
    artifact = "output/result_data.gdb/dem_clip"
    loop, _, _ = _make_loop(
        tmp_path,
        checks=[{"type": "raster_exists", "path": artifact}],
        runner=_CountingRunner(result={"output": artifact}),
    )

    first = _exec(loop)
    verdict = first.data["step_verdict"]
    assert verdict["failed"] and verdict["failed"][0]["path"] == artifact
    assert "本步产物与需求 r2 不符" in first.hint
    assert loop._task_graph.digest()["checks_failed"] == 1

    # 产物真的生成了（同一路径，没有「新增产物」）：下一步必须重判，而不是跳过
    _write_filegdb(tmp_path, ["dem_clip"], raster=("dem_clip",))
    second = _exec(loop)

    verdict = second.data["step_verdict"]
    assert (verdict["checked"], verdict["passed"]) == (1, 1)
    assert verdict["failed"] == [] and verdict["skipped"] == []
    assert verdict["judged"] == [{"req": "r2", "type": "raster_exists", "path": artifact, "ok": True}]
    assert loop._task_graph.digest()["checks_failed"] == 0
    assert loop._failed_step_checks == set()
    # 同一处失败不重复催：只对新出现的失败发提示
    assert "不符" not in (second.hint or "")


def test_still_failing_check_keeps_reporting_once(tmp_path: Path):
    """事实没变（还是不存在）→ 每步都重判、但提示只发一次，不变成噪音。"""
    artifact = "output/result_data.gdb/dem_clip"
    loop, _, _ = _make_loop(
        tmp_path,
        checks=[{"type": "raster_exists", "path": artifact}],
        runner=_CountingRunner(result={"output": artifact}),
    )

    first = _exec(loop)
    second = _exec(loop)

    assert first.data["step_verdict"]["failed"]
    assert second.data["step_verdict"]["failed"], "事实没变就要继续判 false"
    assert second.data["step_verdict"]["skipped"] == []
    assert second.data["step_verdict"]["rejudged"] == [artifact], "结论没变的重判要标出来（不算新证据）"
    assert "不符" not in (second.hint or "")
    assert loop._failed_step_checks == {artifact}


# --------------------------------------------------- GDB 系统目录瞬时锁要重试（DAIR-473）
def test_gdb_catalog_read_retries_transient_lock(tmp_path: Path, monkeypatch):
    """同一 GDB 的两个成员，一个读到、一个撞上瞬时锁 → 不许把后者判成 skipped。"""
    from gis_cli.engine import cheap_facts

    gdb = _write_filegdb(tmp_path, ["dem_clip"], raster=("dem_clip",))
    real_read = Path.read_bytes
    calls = {"n": 0}

    def flaky_read(self):
        calls["n"] += 1
        if calls["n"] == 1:
            raise PermissionError("arcpy 正在写库")
        return real_read(self)

    monkeypatch.setattr(Path, "read_bytes", flaky_read)
    monkeypatch.setattr(cheap_facts.time, "sleep", lambda _seconds: None)

    fact = cheap_facts.workspace_fact(tmp_path, "output/result_data.gdb/dem_clip")

    assert fact == {"path": "output/result_data.gdb/dem_clip", "exists": True, "kind": "RasterDataset"}
    assert calls["n"] == 2, "第一次 PermissionError 后要重试一次"
    assert (gdb / "a00000001.gdbtable").exists()
