# -*- coding: utf-8 -*-
"""验收判据的契约（DAIR-437）。

两件事各一组用例：

1. ``semantic["pass"]`` 必须由 ``per_requirement`` 重算，不能照抄模型自报值。
   实测失败模式：模型因一条 PARTIAL 写 ``pass:false``，整单被否决，而真正的
   否决判据（``failed_reqs``）只认 FAIL —— 这就是「跑完了但被自己误判否决」。
2. ``verify_outputs`` 回给模型的必须是瘦身版（全量 verdict 落盘），否则每轮
   上下文里都塞着几千字的 ``structural``/``semantic``。
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from types import SimpleNamespace

from gis_cli.engine.tools import EngineContext, build_default_registry
from gis_cli.engine.verifier import Verifier


class _Runner:
    """内核替身：只回产物记录，不碰 arcpy。"""

    def __init__(self, report: Path) -> None:
        self.report = report

    def run(self, code, timeout=None, workspace=None):
        return SimpleNamespace(
            ok=True, result={"records": [{"path": str(self.report), "exists": True}]}
        )


class _LLM:
    """按脚本回一份语义验收 JSON。"""

    class _Cfg:
        effective_vision = False

    config = _Cfg()

    def __init__(self, content: str) -> None:
        self.content = content
        self.calls = 0

    def chat(self, messages, **kwargs):
        self.calls += 1
        return SimpleNamespace(content=self.content, model="mock")


def _state(report: Path) -> SimpleNamespace:
    return SimpleNamespace(
        artifacts=[str(report)],
        requirements=[SimpleNamespace(to_dict=lambda: {"id": "r1", "text": "交一份统计报告"})],
        methodology="",
        final_summary="已完成",
        tasklist=[],
        goal="测试任务",
    )


def _verdict(tmp_path: Path, llm_json: str) -> dict:
    out = tmp_path / "output"
    out.mkdir(exist_ok=True)
    report = out / "报告.md"
    report.write_text("ok", encoding="utf-8")
    verifier = Verifier(
        workspace=tmp_path, code_runner=_Runner(report), llm_client=_LLM(llm_json)
    )
    return verifier.verify(_state(report))


def test_semantic_pass_recomputed_when_model_only_saw_a_partial(tmp_path, caplog):
    """PARTIAL-only + 模型自报 pass:false → 仍算通过（模型自报值留作 model_pass）。"""
    llm_json = json.dumps(
        {
            "pass": False,
            "per_requirement": [
                {"id": "r1", "status": "PARTIAL", "evidence": "有报告，但缺一列单位说明"}
            ],
            "missing": [],
            "repair_hint": "补单位说明",
        },
        ensure_ascii=False,
    )
    with caplog.at_level(logging.WARNING, logger="gis_cli.engine.verifier"):
        verdict = _verdict(tmp_path, llm_json)

    semantic = verdict["semantic"]
    assert semantic["pass"] is True, "PARTIAL 本来就不拦交付，不该照抄模型的 pass:false"
    assert semantic["model_pass"] is False, "模型自报值必须原样保留，供观测口径漂移"
    assert verdict["pass"] is True
    # 两者不一致是观测信号，必须留下 warning（别悄悄改掉）
    assert any("自报 pass" in record.getMessage() for record in caplog.records)


def test_semantic_pass_false_when_a_requirement_fails(tmp_path):
    """一条 FAIL → 语义验收不通过（自报 pass:true 也不能翻案）。"""
    llm_json = json.dumps(
        {
            "pass": True,
            "per_requirement": [
                {"id": "r1", "status": "PASS", "evidence": "报告在"},
                {"id": "r2", "status": "FAIL", "evidence": "坐标系不是 CGCS2000"},
            ],
            "missing": [],
            "repair_hint": "重投影到 CGCS2000",
        },
        ensure_ascii=False,
    )
    verdict = _verdict(tmp_path, llm_json)

    semantic = verdict["semantic"]
    assert semantic["pass"] is False, "有 FAIL 就是没通过，模型自报 pass:true 不算数"
    assert semantic["model_pass"] is True
    assert verdict["pass"] is False


def test_semantic_pass_falls_back_to_model_pass_without_per_requirement(tmp_path):
    """模型回 pass:false 但没给逐条结论 → fail-closed，不能算通过（DAIR-441）。"""
    llm_json = json.dumps(
        {"pass": False, "per_requirement": [], "missing": []}, ensure_ascii=False
    )
    verdict = _verdict(tmp_path, llm_json)

    semantic = verdict["semantic"]
    assert semantic["pass"] is False, "没有逐条结论时退回模型自报值，不许 fail-open"
    assert semantic["model_pass"] is False
    assert verdict["pass"] is False


class _StubVerifier:
    """直接回一份又大又全的 verdict，用来验 ``verify_outputs`` 的瘦身。"""

    def __init__(self, verdict: dict) -> None:
        self._verdict = verdict

    def verify(self, state):
        return dict(self._verdict)


def _bulky_verdict(count: int = 10) -> dict:
    """构造 10 个产物的完整 verdict（structural 全量 + semantic 逐条）。"""
    structural = [
        {
            "path": f"C:/ws/output/成果_{index}.shp",
            "exists": True,
            "kind": "Shapefile",
            "feature_count": 1200 + index,
            "crs": "CGCS2000_3_Degree_GK_CM_120E",
            "fields": ["OBJECTID", "NAME", "AREA", "POP", "CODE", "REMARK", "SHAPE_LENG"],
            "image": {"ok": True, "std": 41.2, "mean": 128.4, "size": 845213, "reason": ""},
        }
        for index in range(count)
    ]
    semantic = {
        "pass": False,
        "model_pass": False,
        "per_requirement": [
            {
                "id": f"req_{index}",
                "status": "PARTIAL",
                "evidence": "报告里有这张表，但缺少单位与数据来源说明，需补一段文字描述。" * 3,
            }
            for index in range(count)
        ],
        "missing": [f"缺失项 {index}：需要在成果里补一份说明文档" for index in range(8)],
        "repair_hint": "补齐坐标系说明与字段含义后重新验收",
    }
    problems = [f"产出不在 output 目录内: C:/ws/output/成果_{index}.shp" for index in range(8)]
    return {
        "pass": False,
        "summary": "验收未通过：结构检查问题: " + "；".join(problems[:5]),
        "structural": structural,
        "semantic": semantic,
        "hygiene": {"ok": True, "problems": [], "warnings": [], "detail": "", "summary": "卫生检查通过"},
        "compliance": {"level": "none", "blocked": False, "checked": 0, "findings": [], "summary": ""},
        "hard_block": False,
        "missing": semantic["missing"],
        "problems": problems,
        "repair_hint": semantic["repair_hint"],
    }


def _run_verify_outputs(tmp_path: Path, verdict: dict):
    ctx = EngineContext(workspace=tmp_path, verifier=_StubVerifier(verdict))
    return build_default_registry().execute("verify_outputs", {}, ctx)


def test_verify_outputs_body_is_slim_and_full_verdict_is_persisted(tmp_path):
    """10 个产物的 verdict：返回体 < 2KB，全量落盘且内容完整。"""
    verdict = _bulky_verdict(10)
    observation = _run_verify_outputs(tmp_path, verdict)

    body = json.dumps(observation.data, ensure_ascii=False)
    assert len(body.encode("utf-8")) < 2048, f"返回体还是太大（{len(body)} 字符）"
    # 瘦身：全量记录不该再回上下文
    assert "structural" not in observation.data and "semantic" not in observation.data
    assert observation.data["pass"] is False
    assert observation.data["summary"]
    assert observation.data["repair_hint"]
    # 前 5 条 + 总数：模型要能判断"还有多少没看到"
    assert len(observation.data["missing"]) == 5
    assert observation.data["missing_total"] == 8
    assert len(observation.data["problems"]) == 5
    assert observation.data["problems_total"] == 8

    # 全量 verdict 落盘：workspace 内、内容与 verify() 返回的一致
    verdict_path = observation.data["verdict_path"]
    assert verdict_path, "返回体必须给落盘路径"
    assert not Path(verdict_path).is_absolute(), "路径相对 workspace，模型按 workspace 解析"
    saved = json.loads((tmp_path / verdict_path).read_text(encoding="utf-8"))
    assert len(saved["structural"]) == 10
    assert len(saved["semantic"]["per_requirement"]) == 10
    assert saved["missing"] == verdict["missing"]
    assert len(json.dumps(saved, ensure_ascii=False)) > 4 * len(body), "落盘件应明显大于瘦身版"

    # 递增计数：再验一次落成 verdict_0002.json
    second = _run_verify_outputs(tmp_path, verdict)
    assert second.data["verdict_path"] != verdict_path
    assert second.data["verdict_path"].endswith("verdict_0002.json")
