# -*- coding: utf-8 -*-
"""图面质检（vision_check）block 模式与批量口径（DAIR-532）。

只查判据链：图面结论 → verification.problems/summary。不跑 arcpy、不联网：
识图模型用假客户端，图片用 Pillow 现场画（够大、方差够高，不会被判“空白图”）。
"""
from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

pytest.importorskip("PIL")
pytest.importorskip("numpy")


class _VisionLLM:
    """假识图模型：单张返回“中文方框”，批量只回第 1 张（模拟模型漏项）。"""

    class _Cfg:
        vision = True
        model = "fake-vision"

    config = _Cfg()

    def __init__(self, *, batch_indexes: tuple[int, ...] = (0,)) -> None:
        self.batch_indexes = batch_indexes
        self.calls: list[str] = []

    def chat(self, messages, **kwargs):
        from gis_cli.engine.llm_client import LLMResponse

        blobs = [m for m in messages if isinstance(m.get("content"), list)]
        assert blobs, "识图消息必须包含多模态内容"
        parts = blobs[0]["content"]
        images = [p for p in parts if isinstance(p, dict) and p.get("type") == "image_url"]
        if len(images) > 1:
            self.calls.append("batch")
            items = [
                {"index": i + 1, "text_ok": False, "issues": ["中文显示为方框"], "summary": "图面文字不可读"}
                for i in self.batch_indexes
            ]
            return LLMResponse(content=json.dumps({"images": items}, ensure_ascii=False), model="fake-vision")
        self.calls.append("single")
        return LLMResponse(
            content='{"text_ok": false, "issues": ["中文显示为方框"], "summary": "图面文字不可读"}',
            model="fake-vision",
        )


class _BrokenVisionLLM:
    """假识图模型：每次调用都抛异常（模拟网关 400 / 识图链路故障）。"""

    class _Cfg:
        vision = True
        model = "fake-vision"

    config = _Cfg()

    def chat(self, messages, **kwargs):
        raise RuntimeError("400 Bad Request: image input unsupported")


class _NoVisionLLM(_VisionLLM):
    """假纯文本模型：能调，但配置里没有识图能力。"""

    class _Cfg:
        vision = False
        model = "fake-text"

    config = _Cfg()


def _image(tmp_path, name: str):
    from PIL import Image
    import numpy as np

    rng = np.random.default_rng(7)
    arr = rng.integers(0, 255, size=(220, 220, 3), dtype="uint8")
    path = tmp_path / "output" / name
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(arr).save(path, quality=95)
    return path


def _state(*paths):
    return SimpleNamespace(
        artifacts=[str(p) for p in paths],
        requirements=[],  # 空需求 → 语义验收不参与，结论只由结构体检 + 图面质检决定
        goal="",
        methodology="",
        final_summary="",
        tasklist=[],
        created_at="",
    )


def _verifier(tmp_path, llm, mode: str):
    from gis_cli.engine.verifier import Verifier

    return Verifier(workspace=tmp_path, llm_client=llm, vision_mode=mode)


def test_vision_block_counts_as_failure_and_warn_does_not(tmp_path):
    """block：图面不合格 → 验收不通过且 summary 带“图面质检”；warn：只提醒，仍然通过。"""
    img = _image(tmp_path, "map.jpg")

    blocked = _verifier(tmp_path, _VisionLLM(), "block").verify(_state(img))
    assert blocked["pass"] is False
    assert any("图面质检" in item for item in blocked["problems"]), blocked["problems"]
    assert "图面质检" in blocked["summary"]
    assert blocked["structural"][0]["vision"]["ok"] is False

    warned = _verifier(tmp_path, _VisionLLM(), "warn").verify(_state(img))
    assert warned["pass"] is True
    assert "图面提醒" in warned["summary"]
    assert not warned["problems"]


def test_vision_off_is_skipped_and_does_not_block(tmp_path):
    img = _image(tmp_path, "map.jpg")
    res = _verifier(tmp_path, _VisionLLM(), "off").verify(_state(img))
    assert res["pass"] is True
    assert res["structural"][0]["vision"].get("skipped") is True


def test_vision_batch_fills_missing_indexes_one_by_one(tmp_path):
    """批量只回部分下标时，剩下的必须逐张补判——否则那张图等于没验过（fail-open）。"""
    a = _image(tmp_path, "a.jpg")
    b = _image(tmp_path, "b.jpg")
    llm = _VisionLLM(batch_indexes=(0,))
    res = _verifier(tmp_path, llm, "block").verify(_state(a, b))
    verdicts = {r["path"]: r.get("vision") for r in res["structural"] if isinstance(r.get("vision"), dict)}
    assert len(verdicts) == 2, verdicts
    assert all(v.get("ok") is False for v in verdicts.values()), verdicts
    assert "batch" in llm.calls and llm.calls.count("single") >= 1, llm.calls
    assert res["pass"] is False


@pytest.mark.parametrize("mode", ["block", "warn"])
def test_vision_call_failure_is_recorded_in_summary(tmp_path, mode):
    """识图调用失败必须留痕：不进 problems（链路故障≠交付缺陷），但 summary 要写明跳过。"""
    img = _image(tmp_path, "map.jpg")
    res = _verifier(tmp_path, _BrokenVisionLLM(), mode).verify(_state(img))
    assert res["pass"] is True
    assert res["structural"][0]["vision"].get("skipped") is True
    assert "图面提醒" in res["summary"], res["summary"]
    assert "识图" in res["summary"], res["summary"]
    assert "map.jpg" in res["summary"], res["summary"]
    assert not res["problems"], res["problems"]


def test_vision_model_without_vision_is_recorded_in_summary(tmp_path):
    """模型没开识图也算“跳过”，同样要在 summary 里留一句，不能装作查过了。"""
    img = _image(tmp_path, "map.jpg")
    res = _verifier(tmp_path, _NoVisionLLM(), "block").verify(_state(img))
    assert res["pass"] is True
    assert "图面提醒" in res["summary"], res["summary"]
    assert "模型未开启识图" in res["summary"], res["summary"]
    assert not res["problems"], res["problems"]


def test_vision_unreadable_image_is_recorded_in_summary(tmp_path, monkeypatch):
    """图片读不出来（文件锁 / 权限）也要留痕：IO 故障不进 problems，但 summary 不能一声不响。"""
    import gis_cli.runtime.image_input as image_input

    img = _image(tmp_path, "map.jpg")
    monkeypatch.setattr(image_input, "as_data_url", lambda *args, **kwargs: "")
    res = _verifier(tmp_path, _VisionLLM(), "block").verify(_state(img))
    assert res["pass"] is True
    assert res["structural"][0]["vision"].get("skipped") is True
    assert "图面提醒" in res["summary"], res["summary"]
    assert "图片无法读取" in res["summary"], res["summary"]
    assert not res["problems"], res["problems"]
