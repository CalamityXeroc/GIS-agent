# -*- coding: utf-8 -*-
"""版面体检的判定口径与文案单测（纯 Python，不需要 ArcGIS）。

对应 DAIR-61 的两条：

- B3 ``title_too_small``：工程里读不到图名字号时**不能算通过**，要标 ``unmeasured``；
- B6 ``legend_covers_data``：通过/不通过两条 detail 的阈值方向要读得通（占比高才是压住数据）。
"""
from __future__ import annotations

import pytest

from gis_cli.cartography.qc import _legend_cover_check, _title_size_check


# ------------------------------------------------------- B3 图名字号不可评测

def test_title_size_unreadable_is_marked_unmeasured_not_passed():
    check = _title_size_check(None, 12.0)
    assert check["name"] == "title_too_small"
    assert check["unmeasured"] is True
    assert check["ok"] is True                     # 不是缺陷：不挡交付闸门
    assert "不可评测" in check["detail"]
    assert "suggest_pt" not in check


def test_title_size_small_title_fails_with_suggestion():
    check = _title_size_check(8.0, 12.0)
    assert check["ok"] is False
    assert not check.get("unmeasured")
    assert "8.0pt" in check["detail"] and "12pt" in check["detail"]
    assert check["suggest_pt"] == 18.0


def test_title_size_big_enough_passes():
    check = _title_size_check(18.0, 12.0)
    assert check["ok"] is True
    assert not check.get("unmeasured")


# --------------------------------------------------- B6 图例压数据的文案方向

def test_legend_cover_detail_wording_for_pass():
    check = _legend_cover_check(0.18)
    assert check["name"] == "legend_covers_data"
    assert check["ok"] is True
    assert "0.18" in check["detail"]
    assert "未压住数据" in check["detail"]
    assert "超过" not in check["detail"]


def test_legend_cover_detail_wording_for_fail():
    check = _legend_cover_check(0.72)
    assert check["ok"] is False
    assert "0.72" in check["detail"]
    assert "判为压住数据" in check["detail"]
    assert "超过阈值 0.45" in check["detail"]


def test_legend_cover_threshold_is_exclusive_above():
    """阈值 0.45 本身算通过（>0.45 才算压住），与旧判定逻辑一致。"""
    assert _legend_cover_check(0.45)["ok"] is True
    assert _legend_cover_check(0.46)["ok"] is False


# ------------------------------------------------ DAIR-477 版面体检量测口径

from gis_cli.cartography.qc import (  # noqa: E402
    _box,
    _clean_division_down,
    _legend_data_coverage,
    _page_metrics,
    _scale_bar_advice,
)


class _Element:
    """arcpy 布局元素的最小替身：position 是**锚点**坐标，不是左下角。"""

    def __init__(self, anchor, x, y, w, h):
        self.anchor = anchor
        self.elementPositionX = x
        self.elementPositionY = y
        self.elementWidth = w
        self.elementHeight = h


class _Layout:
    pageWidth = 210.0
    pageHeight = 297.0
    pageUnits = "MILLIMETER"


def test_box_respects_top_left_anchor():
    """图例是 TOP_LEFT_CORNER：y 要给的是下边，不能把锚点当左下角（否则整块上移一个 height）。"""
    x, y, w, h = _box(_Element("TOP_LEFT_CORNER", 156.0, 95.0, 50.0, 60.0))
    assert (x, y, w, h) == (156.0, 35.0, 50.0, 60.0)


def test_box_respects_center_point_anchor():
    x, y, w, h = _box(_Element("CENTER_POINT", 184.1, 258.0444, 7.7186, 18.9))
    assert x == pytest.approx(180.2407, abs=1e-3)
    assert y == pytest.approx(248.5944, abs=1e-3)
    assert (w, h) == (7.7186, 18.9)


def test_box_keeps_bottom_left_anchor():
    assert _box(_Element("BOTTOM_LEFT_CORNER", 5.0, 16.0, 148.0, 258.0)) == (5.0, 16.0, 148.0, 258.0)


def _a4_image(path, size=(1240, 1754), fill=(255, 255, 255)):
    from PIL import Image, ImageDraw

    image = Image.new("RGB", size, fill)
    return image, ImageDraw.Draw(image)


def test_page_metrics_uses_page_width_not_declared_dpi(tmp_path):
    """A4 导出成 2480×3508（300dpi）时，不能按 spec 缺省的 250dpi 换算。"""
    path = tmp_path / "a4.png"
    image, _draw = _a4_image(path)
    image.save(path)
    mm2px, page_w, page_h = _page_metrics(_Layout(), str(path), {"dpi": 250})
    assert (page_w, page_h) == (210.0, 297.0)
    # 取横纵两个比例的平均值时容许极小的长宽比误差
    assert mm2px == pytest.approx((1240 / 210.0 + 1754 / 297.0) / 2.0, rel=1e-6)


def test_page_metrics_falls_back_to_dpi_when_image_is_not_the_page(tmp_path):
    path = tmp_path / "cropped.png"
    image, _draw = _a4_image(path, size=(1754, 1240))
    image.save(path)
    mm2px, _page_w, _page_h = _page_metrics(_Layout(), str(path), {"dpi": 250})
    assert mm2px == pytest.approx(250 / 25.4, rel=1e-6)


def _coverage(path, metrics, legend_box, frame_box):
    return _legend_data_coverage(str(path), metrics, legend_box, frame_box)


def test_legend_coverage_blank_corner_passes(tmp_path):
    """图例放在图框内的空白角：周边一圈只有图框底色 → 不算压数据。"""
    path = tmp_path / "blank.png"
    image, draw = _a4_image(path)
    mm2px = 1240 / 210.0
    draw.rectangle([0, 0, 1240, 1754], fill=(255, 255, 255))
    draw.rectangle(
        [int(5 * mm2px), int((297 - 274) * mm2px), int(205 * mm2px), int((297 - 16) * mm2px)],
        fill=(234, 240, 226),
    )
    image.save(path)
    coverage = _coverage(path, (mm2px, 210.0, 297.0), (150.0, 200.0, 40.0, 30.0), (5.0, 16.0, 200.0, 258.0))
    assert coverage is not None
    assert coverage < 0.45


def test_legend_coverage_dense_data_fails(tmp_path):
    """数据铺满图框（多级色斑）：图例周边一圈也是满的 → 判压数据。"""
    import numpy as np

    path = tmp_path / "dense.png"
    image, draw = _a4_image(path)
    mm2px = 1240 / 210.0
    left, top = int(5 * mm2px), int((297 - 274) * mm2px)
    right, bottom = int(205 * mm2px), int((297 - 16) * mm2px)
    # 四级色斑铺满整幅（最浅一级占 40%，模拟分级设色图的实际分布）
    palette = [(242, 240, 247), (188, 189, 220), (117, 107, 177), (84, 39, 136)]
    rng = np.random.default_rng(7)
    patch = 16
    for x in range(left, right, patch):
        for y in range(top, bottom, patch):
            color = palette[int(rng.choice(4, p=[0.4, 0.3, 0.2, 0.1]))]
            draw.rectangle([x, y, x + patch, y + patch], fill=color)
    image.save(path)
    coverage = _coverage(path, (mm2px, 210.0, 297.0), (150.0, 200.0, 40.0, 30.0), (5.0, 16.0, 200.0, 258.0))
    assert coverage is not None
    assert coverage > 0.45


def test_clean_division_down_km_and_meters():
    assert _clean_division_down(3083.85, in_km=False) == 2500.0
    assert _clean_division_down(2400.0, in_km=True) == 2000.0   # 入参恒为米
    assert _clean_division_down(0.0, in_km=True) == 0.0


def test_scale_bar_advice_never_returns_negative_width():
    """4a 实测：division=6,955,551m×2 段、元素宽 55mm、1:112,140 —— 旧公式给出 -34822.1mm。"""
    advice = _scale_bar_advice(112139.51, 2.0, 6955551.45, 55.0, in_km=False, frame_mm=148.0)
    assert advice["suggest_division_m"] == 2500.0
    assert advice["suggest_length_m"] == 5000.0
    assert advice["suggest_element_width_mm"] == pytest.approx(44.6, abs=0.1)
    assert advice["suggest_element_width_mm"] > 0
    text = advice["advice"]
    assert "条长(m)=元素宽(mm)×比例尺分母÷1000" in text
    assert "division 没跟元素宽一起改" in text
    assert "候选：" in text


def test_scale_bar_advice_without_element_width_stays_positive():
    advice = _scale_bar_advice(50000.0, 4.0, 3750.0, 0.0, in_km=False, frame_mm=120.0)
    assert advice["suggest_division_m"] > 0
    assert advice["suggest_length_m"] > 0


# --------------------------- check_layout 全链路（假 arcpy）: DAIR-477 三处修正

def _install_fake_arcpy(monkeypatch, elements, page=(210.0, 297.0, "MILLIMETER")):
    """最小 arcpy.mp 替身：只要能跑通 check_layout 的元素读取面。"""
    import sys
    import types

    class _Layout:
        pageWidth, pageHeight, pageUnits = page

        def listElements(self, *_args):
            return list(elements)

        def listMaps(self):
            return []

    class _Project:
        def __init__(self, _path):
            self._layout = _Layout()

        def listLayouts(self):
            return [self._layout]

        def listMaps(self):
            return []

    module = types.ModuleType("arcpy")
    module.mp = types.SimpleNamespace(ArcGISProject=_Project)
    monkeypatch.setitem(sys.modules, "arcpy", module)


class _CimElement:
    def __init__(self, name, anchor, x, y, w, h, definition=None):
        self.name = name
        self.anchor = anchor
        self.elementPositionX = x
        self.elementPositionY = y
        self.elementWidth = w
        self.elementHeight = h
        self._definition = definition

    def getDefinition(self, _version):
        if self._definition is None:
            raise RuntimeError("no definition")
        return self._definition


def test_check_layout_ignores_derived_scale_bar_division(monkeypatch, tmp_path):
    """units 缺失时 division 是元素宽反算的中间量 → scale_bar_not_round 记不可评测，不判负/不吐负数宽度。

    4a 实测：division=6,955,551（不是米）、元素宽 55mm、1:112,140，旧实现据此算出
    “建议元素宽 -34822.1mm”。
    """
    import types

    path = tmp_path / "a4.png"
    image, draw = _a4_image(path)
    draw.rectangle([40, 190, 2430, 3420], fill=(234, 240, 226))
    image.save(path)

    scale_bar_def = types.SimpleNamespace(
        division=6955551.45, divisions=2, subdivisions=1, units={}, unitLabel="千米",
    )
    elements = [
        _CimElement("Main Map", "BOTTOM_LEFT_CORNER", 5.0, 16.0, 148.0, 258.0),
        _CimElement("Legend", "TOP_LEFT_CORNER", 156.0, 95.0, 50.0, 60.0,
                    definition=types.SimpleNamespace(items=[])),
        _CimElement("Scale Bar", "BOTTOM_LEFT_CORNER", 8.0, 5.0, 55.0, 11.34, definition=scale_bar_def),
        _CimElement("North Arrow", "CENTER_POINT", 175.0, 250.0, 7.72, 18.9),
    ]
    # 地图框带相机比例尺
    elements[0].camera = types.SimpleNamespace(scale=112139.51)
    _install_fake_arcpy(monkeypatch, elements)

    from gis_cli.cartography.qc import check_layout

    aprx = tmp_path / "fake.aprx"
    aprx.write_bytes(b"fake")          # check_layout 只判存在性，内容由假 arcpy 提供
    verdict = check_layout(str(aprx), spec={}, image_path=str(path))

    by_name = {check["name"]: check for check in verdict["checks"]}
    scale_bar = by_name["scale_bar_not_round"]
    assert scale_bar["ok"] is True
    assert scale_bar["unmeasured"] is True
    assert "不可评测" in scale_bar["detail"]
    assert "suggest_element_width_mm" not in scale_bar       # 不再吐负数宽度
    # 图例在图框外：不该被算成压数据，也不该造出假压盖
    assert "legend_covers_data" not in by_name
    assert by_name["elements_overlap"]["ok"] is True
    assert verdict["ok"] is True


# ------------------- DAIR-479：visible=false 的元素不能被当作“已交付版面”

def _page_image_with_frame(path, *, legend_ink=False):
    """A4 白纸 + 浅绿图框；可选在图例框里画几笔（模拟叠加层真的画了图例）。"""
    path_ = path
    image, draw = _a4_image(path_)
    mm2px = 1240 / 210.0
    draw.rectangle([0, 0, 1240, 1754], fill=(255, 255, 255))
    draw.rectangle(
        [int(5 * mm2px), int((297 - 274) * mm2px), int(205 * mm2px), int((297 - 16) * mm2px)],
        fill=(234, 240, 226),
    )
    if legend_ink:
        for row in range(4):
            top = int((297 - (232 - row * 6)) * mm2px)
            draw.rectangle([int(152 * mm2px), top, int(186 * mm2px), top + 6], fill=(40, 40, 40))
    image.save(path_)
    return str(path_)


def _hidden_layout(image_path, *, visible_legend, spec=None):
    import types

    scale_bar_def = types.SimpleNamespace(division=2500.0, divisions=4, subdivisions=1,
                                          units={"uwkid": 9036}, unitLabel="千米")
    legend = _CimElement("Legend", "TOP_LEFT_CORNER", 150.0, 232.0, 40.0, 30.0,
                         definition=types.SimpleNamespace(items=[]))
    legend.visible = visible_legend
    scale_bar = _CimElement("Scale Bar", "BOTTOM_LEFT_CORNER", 6.0, 6.0, 50.0, 11.34, definition=scale_bar_def)
    scale_bar.visible = True
    frame = _CimElement("Main Map", "BOTTOM_LEFT_CORNER", 5.0, 16.0, 200.0, 258.0)
    frame.camera = types.SimpleNamespace(scale=377417.0)
    return [frame, legend, scale_bar]


def test_hidden_legend_without_overlay_entries_is_reported_missing(monkeypatch, tmp_path):
    """4a2 假通过的原形：工程内图例 visible=false，叠加层没有条目 → 交付图无图例，必须判负。"""
    image = _page_image_with_frame(tmp_path / "map.png", legend_ink=False)
    elements = _hidden_layout(image, visible_legend=False)
    _install_fake_arcpy(monkeypatch, elements)
    recipe = tmp_path / "fake.aprx"
    recipe.write_bytes(b"fake")

    from gis_cli.cartography.qc import check_layout

    verdict = check_layout(str(recipe), spec={"renderer": {"mode": "multi_layer", "legend_entries": []},
                                              "legend": {"x": 150.0, "y": 202.0, "w": 40.0, "h": 30.0}},
                           image_path=image)
    by_name = {check["name"]: check for check in verdict["checks"]}
    assert by_name["legend_missing"]["ok"] is False
    assert "交付图没有图例" in by_name["legend_missing"]["detail"]
    assert verdict["ok"] is False


def test_hidden_legend_with_overlay_entries_is_unmeasured_not_hidden_pass(monkeypatch, tmp_path):
    """工程内图例隐藏但叠加层画了图例：记“不可评测”而不是把隐藏元素当已交付布局。"""
    image = _page_image_with_frame(tmp_path / "map.png", legend_ink=True)
    elements = _hidden_layout(image, visible_legend=False)
    _install_fake_arcpy(monkeypatch, elements)
    recipe = tmp_path / "fake.aprx"
    recipe.write_bytes(b"fake")

    from gis_cli.cartography.qc import check_layout

    spec = {
        "renderer": {"mode": "multi_layer", "legend_entries": [
            {"label": "研究区", "color": "#CCEECC"},
            {"label": "分布中心", "color": "#B2182B"},
        ]},
        "legend": {"x": 150.0, "y": 202.0, "w": 40.0, "h": 30.0, "overlay_box": [150.0, 202.0, 40.0, 30.0]},
    }
    verdict = check_layout(str(recipe), spec=spec, image_path=image)
    by_name = {check["name"]: check for check in verdict["checks"]}
    assert by_name["legend_hidden"]["unmeasured"] is True
    assert by_name["legend_hidden"]["ok"] is True
    assert by_name.get("legend_missing") is None or by_name["legend_missing"]["ok"] is True
    # 交付图侧：图例框里有墨迹 → 不报缺失；周边空白 → 不报压数据
    assert by_name["legend_missing"]["ok"] is True


def test_hidden_legend_overlay_entries_but_blank_box_reports_missing(monkeypatch, tmp_path):
    """叠加层有条目却没真画上去（框里空）→ 交付图侧要能报“图例缺失”。"""
    image = _page_image_with_frame(tmp_path / "map.png", legend_ink=False)
    elements = _hidden_layout(image, visible_legend=False)
    _install_fake_arcpy(monkeypatch, elements)
    recipe = tmp_path / "fake.aprx"
    recipe.write_bytes(b"fake")

    from gis_cli.cartography.qc import check_layout

    spec = {
        "renderer": {"mode": "multi_layer", "legend_entries": [{"label": "研究区", "color": "#CCEECC"}]},
        "legend": {"x": 150.0, "y": 202.0, "w": 40.0, "h": 30.0, "overlay_box": [150.0, 202.0, 40.0, 30.0]},
    }
    verdict = check_layout(str(recipe), spec=spec, image_path=image)
    by_name = {check["name"]: check for check in verdict["checks"]}
    assert by_name["legend_missing"]["ok"] is False
    assert "没有内容" in by_name["legend_missing"]["detail"]
    assert verdict["ok"] is False


def test_hidden_scale_bar_fails_with_explicit_reason(monkeypatch, tmp_path):
    """4a aprx 实测 Scale Bar visible=false：交付图没有比例尺，不能再按几何判通过。"""
    image = _page_image_with_frame(tmp_path / "map.png")
    elements = _hidden_layout(image, visible_legend=True)
    elements[2].visible = False
    _install_fake_arcpy(monkeypatch, elements)
    recipe = tmp_path / "fake.aprx"
    recipe.write_bytes(b"fake")

    from gis_cli.cartography.qc import check_layout

    verdict = check_layout(str(recipe), spec={}, image_path=image)
    by_name = {check["name"]: check for check in verdict["checks"]}
    assert by_name["scale_bar_hidden"]["ok"] is False
    assert "交付图没有比例尺" in by_name["scale_bar_hidden"]["detail"]
    assert "scale_bar_not_round" not in by_name
    assert verdict["ok"] is False


def test_element_outside_page_is_caught_without_neatline_element(monkeypatch, tmp_path):
    """4a 的 Legend 框落在页面外（y=-66..10mm）：没有 Neatline 元素时退回页面边界也要拦住。"""
    image = _page_image_with_frame(tmp_path / "map.png")
    elements = _hidden_layout(image, visible_legend=True)
    for element in elements:
        if element.name == "Legend":
            element.elementPositionY = 10.0
            element.elementHeight = 76.0          # TOP_LEFT 锚点 → 下边 -66mm
            element.visible = True
    _install_fake_arcpy(monkeypatch, elements)
    recipe = tmp_path / "fake.aprx"
    recipe.write_bytes(b"fake")

    from gis_cli.cartography.qc import check_layout

    verdict = check_layout(str(recipe), spec={}, image_path=image)
    by_name = {check["name"]: check for check in verdict["checks"]}
    assert by_name["element_outside_neatline"]["ok"] is False
    assert "Legend" in by_name["element_outside_neatline"]["detail"]


def test_scale_bar_advice_warns_first_when_element_is_degenerate():
    """比例尺失真到 1:2.19e10 时元素宽只剩 0.x mm：提示先修比例尺，不再给取整建议。"""
    advice = _scale_bar_advice(21947264019.0, 4.0, 1.0, 0.4, in_km=True, frame_mm=148.0)
    assert "元素宽仅 0.4mm" in advice["advice"]
    assert "先修地图比例尺/元素宽" in advice["advice"]
    assert "suggest_element_width_mm" not in advice
