# -*- coding: utf-8 -*-
"""Unit tests for engine state and trace (no ArcGIS required)."""
from __future__ import annotations

import json
from pathlib import Path

from gis_cli.engine.state import Observation, Requirement, TaskState
from gis_cli.trace.recorder import RunRecorder


def test_tasklist_merge_and_digest():
    state = TaskState(run_id="r1", goal="g", workspace=".")
    state.apply_tasklist(
        [
            {"id": "t1", "title": "扫描数据", "status": "running"},
            {"id": "t2", "title": "生成代码", "status": "pending"},
        ]
    )
    assert [t.id for t in state.tasklist] == ["t1", "t2"]
    state.apply_tasklist([{"id": "t1", "title": "扫描数据", "status": "done", "evidence": "6 个图层"}])
    assert state.tasklist[0].status == "done"
    digest = state.tasklist_digest()
    assert "[x] t1" in digest and "[ ] t2" in digest


def test_artifacts_and_requirements_dedupe():
    state = TaskState(run_id="r1", goal="g", workspace=".")
    state.add_artifact("a.shp")
    state.add_artifact("a.shp")
    assert state.artifacts == ["a.shp"]
    state.add_requirements([{"id": "r1", "text": "投影到 4508"}])
    state.add_requirements([{"id": "r1", "text": "duplicate"}])
    assert len(state.requirements) == 1


def test_observation_message_truncates_bulk():
    obs = Observation(ok=True, summary="s", data={"blob": "x" * 50000})
    text = obs.to_message(max_chars=2000)
    assert len(text) <= 2200
    assert "truncated" in text


def test_recorder_writes_jsonl_and_report(tmp_path: Path):
    recorder = RunRecorder("run_test", tmp_path)
    recorder.record("turn", {"turn": 1})
    recorder.record("tool_call", {"tool": "execute_code", "args": {"code": "print(1)"}})
    recorder.record("llm_result", {"model": "m", "usage": {"total_tokens": 42}})
    summary = recorder.finish("completed")
    assert summary["turns"] == 1
    assert summary["tool_calls"] == 1
    assert summary["total_tokens"] == 42
    lines = recorder.jsonl_path.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) >= 4
    assert json.loads(lines[0])["event"] == "turn"
    assert recorder.report_path.exists()


# ------------------------------------------------------- S3-A：Requirement.checks
def test_requirement_from_dict_without_checks_is_backward_compatible():
    """历史 run 的 state 里没有 checks/soft：反序列化必须不炸且回落默认值。"""
    legacy = {"id": "r1", "text": "投影到 4508", "acceptance": "wkid=4508", "source": "extracted", "status": "unknown"}
    req = Requirement.from_dict(legacy)
    assert req.checks == []
    assert req.soft is False
    # TaskState.load 走的是同一个 from_dict，整单续跑也要过
    state = TaskState(run_id="r1", goal="g", workspace=".")
    state.requirements = [Requirement.from_dict(legacy)]
    assert state.requirements[0].checks == []


def test_requirement_checks_roundtrip(tmp_path: Path):
    checks = [
        {"type": "conservation.count_matches", "path": "output/result_data.gdb/county", "expected": 385},
        {"type": "topology.geometry_valid", "path": "output/result_data.gdb/county", "max_invalid": 0},
    ]
    req = Requirement(id="r1", text="投影", checks=checks, soft=False)
    again = Requirement.from_dict(req.to_dict())
    assert again.checks == checks
    assert again.soft is False
    assert req.to_dict()["checks"] == checks
    # TaskState.save/load（断点续跑）也要保住 checks
    state = TaskState(run_id="r1", goal="g", workspace=".", requirements=[req])
    target = tmp_path / "state.json"
    state.save(str(target))
    loaded = TaskState.load(str(target))
    assert loaded.requirements[0].checks == checks
    # 脏数据：checks 不是列表 / 元素不是对象 → 丢弃，不抛
    assert Requirement.from_dict({"id": "r2", "text": "x", "checks": "oops"}).checks == []
    assert Requirement.from_dict({"id": "r3", "text": "x", "checks": [None, {"type": "t"}]}).checks == [{"type": "t"}]


def test_requirements_digest_counts_machine_checkable_and_soft():
    state = TaskState(run_id="r1", goal="g", workspace=".")
    state.add_requirements(
        [
            {
                "id": "r1",
                "text": "要素数 385",
                "checks": [{"type": "conservation.count_matches", "path": "output/a.gdb/county", "expected": 385}],
            },
            {"id": "r2", "text": "按甲方习惯命名", "checks": [], "soft": True},
        ]
    )
    digest = state.requirements_digest()
    assert digest.splitlines()[-1] == "可机检 1 条 / 软需求 1 条"
