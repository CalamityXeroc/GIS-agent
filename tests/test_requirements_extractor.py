# -*- coding: utf-8 -*-
"""Unit tests for the requirement extractor (mock LLM, no network)."""
from __future__ import annotations

import json

from gis_cli.engine.llm_client import LLMResponse
from gis_cli.requirements.extractor import RequirementExtractor


class MockLLM:
    def __init__(self, content):
        self.content = content
        self.last_task_type = None

    def chat(self, messages, **kwargs):
        self.last_task_type = kwargs.get("task_type")
        return LLMResponse(content=self.content, model="mock")


def test_extract_parses_requirements():
    payload = json.dumps(
        {
            "requirements": [
                {"id": "r1", "text": "投影到4508", "acceptance": "wkid=4508"},
                {"id": "r2", "text": "保留name/code", "acceptance": "字段存在"},
            ]
        },
        ensure_ascii=False,
    )
    llm = MockLLM(payload)
    ex = RequirementExtractor(llm)
    reqs = ex.extract("把county投影到4508并保留属性")
    assert [r.id for r in reqs] == ["r1", "r2"]
    assert reqs[0].acceptance == "wkid=4508"
    assert reqs[0].source == "extracted"
    # extraction uses the requirements routing for the strong model
    assert llm.last_task_type == "requirements"


def test_extract_returns_empty_on_garbage():
    llm = MockLLM("这不是JSON")
    ex = RequirementExtractor(llm)
    assert ex.extract("任意目标") == []


def test_extract_skips_empty_items():
    payload = json.dumps({"requirements": [{"id": "r1", "text": ""}, {"id": "r2", "text": "有效"}]}, ensure_ascii=False)
    reqs = RequirementExtractor(MockLLM(payload)).extract("g")
    assert [r.id for r in reqs] == ["r2"]


# ------------------------------------------------- S3-A：checks 产出与 registry 过滤
class PromptCapturingLLM(MockLLM):
    def __init__(self, content):
        super().__init__(content)
        self.messages = None

    def chat(self, messages, **kwargs):
        self.messages = messages
        return super().chat(messages, **kwargs)


def _payload(*requirements):
    return json.dumps({"requirements": list(requirements)}, ensure_ascii=False)


def test_prompt_lists_registry_assertion_types():
    """清单必须来自 registry（不是手写死的），否则模型编的类型全会被丢。"""
    llm = PromptCapturingLLM(_payload({"id": "r1", "text": "x"}))
    RequirementExtractor(llm).extract("g")
    prompt = llm.messages[-1]["content"]
    for name in ("conservation.count_matches", "topology.geometry_valid", "dimension.crs_units"):
        assert f"`{name}`" in prompt
    assert "每条 check 必须带 path" in prompt


def test_extract_keeps_valid_checks_and_drops_unknown_type():
    llm = MockLLM(
        _payload(
            {
                "id": "r1",
                "text": "要素数 385",
                "checks": [
                    {"type": "conservation.count_matches", "path": "output/result.gdb/county", "expected": 385},
                    # 模型编的类型（原 issue 示例里的 feature_count_equal 也不在 registry）
                    {"type": "feature_count_equal", "path": "output/result.gdb/county", "value": 385},
                    "not-a-dict",
                ],
            }
        )
    )
    ex = RequirementExtractor(llm)
    reqs = ex.extract("g")
    assert [c["type"] for c in reqs[0].checks] == ["conservation.count_matches"]
    assert reqs[0].soft is False
    assert ex.last_check_stats == {
        "kept": 1,
        "dropped_unknown_type": 1,
        "dropped_no_path": 0,
        "dropped_path": 0,
        "dropped_malformed": 1,
    }


def test_extract_drops_checks_outside_output_dir():
    outside = [
        "input/source.gdb/county",       # 首段不是 output
        "output/../input/x.gdb/y",       # 用 .. 逃出 output
        "/abs/output/x.gdb/y",           # 绝对路径
        "E:/data/output/x.gdb/y",        # 盘符
    ]
    checks = [{"type": "topology.geometry_valid", "path": path} for path in outside]
    checks.append({"type": "topology.geometry_valid", "path": "./output\\a.gdb\\county"})  # 归一化后合格
    llm = MockLLM(_payload({"id": "r1", "text": "几何合法", "checks": checks}))
    ex = RequirementExtractor(llm)
    reqs = ex.extract("g")
    assert [c["path"] for c in reqs[0].checks] == ["output/a.gdb/county"]
    assert ex.last_check_stats == {
        "kept": 1,
        "dropped_unknown_type": 0,
        "dropped_no_path": 0,
        "dropped_path": 4,
        "dropped_malformed": 0,
    }


def test_extract_drops_checks_without_path():
    """没绑产物的 check 在 step 级永远命中不了：丢弃并单独计数。"""
    llm = MockLLM(
        _payload(
            {
                "id": "r1",
                "text": "要素数 385",
                "checks": [
                    {"type": "conservation.count_matches", "expected": 385},
                    {"type": "conservation.count_matches", "path": "", "expected": 385},
                ],
            }
        )
    )
    ex = RequirementExtractor(llm)
    reqs = ex.extract("g")
    assert reqs[0].checks == []
    assert ex.last_check_stats["dropped_no_path"] == 2
    assert ex.last_check_stats["dropped_path"] == 0


def test_extract_marks_soft_when_no_check_survives():
    llm = MockLLM(
        _payload(
            {"id": "r1", "text": "按甲方习惯命名", "checks": [], "soft": True},
            {"id": "r2", "text": "报告要好看", "checks": [{"type": "nope", "path": "output/x"}]},
        )
    )
    ex = RequirementExtractor(llm)
    reqs = ex.extract("g")
    assert [r.soft for r in reqs] == [True, True]
    assert reqs[1].checks == []
    assert ex.last_check_stats["dropped_unknown_type"] == 1
