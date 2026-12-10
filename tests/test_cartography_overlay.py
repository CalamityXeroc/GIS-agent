# -*- coding: utf-8 -*-
"""导出图叠加层单测（PIL，不需要 ArcGIS）。

对应 DAIR-479 第 2 条：比例尺单位标签被裁（交付图上是 `Kilom`）。

旧实现按「元素右端 22mm × 整个元素高度」清：元素宽用**请求值**（ArcGIS 会把过宽的
请求夹到上限）→ 清除区与原生标签错位，把 `Kilometers` 切成 `Kilom`，还顺带擦掉最后
一个刻度数字。现在按「标签带」清 + 中文字号自适应右对齐，同一块区域清完就画。
"""
from __future__ import annotations

from PIL import Image, ImageDraw

from gis_cli.cartography.image_overlay import stamp_unit_label

#: 测试图按 150dpi 出（1240px / 210mm）。
_DPI = 150.0
_PAGE_W, _PAGE_H = 210.0, 297.0
_MM2PX = _DPI / 25.4


def _px(mm: float) -> int:
    return int(round(mm * _MM2PX))


def _row_top(y_mm: float) -> int:
    """版面坐标（y 向上）→ 像素行（y 向下）。"""
    return int(round((_PAGE_H - y_mm) * _MM2PX))


def _make_scale_bar_image(path, *, box=(6.0, 6.0, 50.0, 11.34)):
    """画一个「像导出的比例尺」的局部：黑白条 + 刻度数字行 + 条上沿的英文单位标签。"""
    image = Image.new("RGB", (int(_PAGE_W * _MM2PX), int(_PAGE_H * _MM2PX)), (255, 255, 255))
    draw = ImageDraw.Draw(image)
    x, y, w, h = box
    # 黑白条：元素底部 ~2.3mm，从元素左端 1mm 起
    bar_top, bar_bottom = y + 2.3, y + 0.7
    segments = 4
    for index in range(segments):
        left = x + 1.0 + index * (w * 0.6 / segments)
        right = left + w * 0.6 / segments
        draw.rectangle([_px(left), _row_top(bar_top), _px(right), _row_top(bar_bottom)],
                       fill=(0, 0, 0) if index % 2 == 0 else (255, 255, 255),
                       outline=(0, 0, 0))
    # 刻度数字行（标签带上方）
    draw.rectangle([_px(x + 1.0), _row_top(y + 6.4), _px(x + 4.0), _row_top(y + 5.4)],
                   fill=(0, 0, 0))
    # 原生英文单位标签：条右端、标签带内
    draw.rectangle([_px(x + w - 18.0), _row_top(y + 4.6), _px(x + w - 0.5), _row_top(y + 3.4)],
                   fill=(0, 0, 0))
    image.save(path)
    return str(path), box


def _ink_count(image_path, box_mm, band_mm):
    """标签带内的黑色像素数（判“清干净了/画上了”）。"""
    image = Image.open(image_path).convert("L")
    left = _px(box_mm[0])
    right = _px(box_mm[0] + box_mm[2])
    top = _row_top(box_mm[1] + band_mm[1])
    bottom = _row_top(box_mm[1] + band_mm[0])
    pixels = image.crop((left, top, right, bottom)).tobytes()
    return sum(1 for value in pixels if value < 128)


def test_unit_label_replaces_native_label_inside_band_only(tmp_path):
    image, box = _make_scale_bar_image(tmp_path / "bar.png")
    # 原生英文标签行 & 刻度数字行在替换前都有墨迹
    assert _ink_count(image, box, (2.9, 5.4)) > 100
    assert _ink_count(image, box, (5.4, 7.0)) > 50

    result = stamp_unit_label(image, "千米", box_mm=box, page_height_mm=_PAGE_H,
                              page_width_mm=_PAGE_W, dpi=_DPI)

    assert result["ok"] is True
    assert result["text"] == "千米"
    # 标签带：原生英文被清掉，中文画了出来（墨迹仍在，但只剩靠右的那一小段）
    band_ink = _ink_count(image, box, (2.9, 5.4))
    assert 0 < band_ink < 100
    # 刻度数字行（标签带上方）不能被擦掉 —— 旧实现按整个元素高度清就会擦掉它
    assert _ink_count(image, box, (5.4, 7.0)) > 50


def test_unit_label_clears_the_whole_band_to_page_safe_margin(tmp_path):
    """清除区必须一路到页面安全边距：否则原生 `Kilometers` 会残留 `Kilom`。"""
    image, box = _make_scale_bar_image(tmp_path / "bar.png")
    result = stamp_unit_label(image, "千米", box_mm=box, page_height_mm=_PAGE_H,
                              page_width_mm=_PAGE_W, dpi=_DPI)

    cleared_left, cleared_right = result["cleared_mm"]
    assert cleared_left <= box[0] + 1.0
    assert cleared_right >= box[0] + box[2] + 2.0
    assert cleared_right <= _PAGE_W - 3.0 + 1e-6
    # 原生标签原本在元素右端 -18mm 处，必须整段被清掉：该区间只剩中文（靠右）
    native_zone = (box[0] + box[2] - 18.0, 0.0, 15.0, 0.0)
    native_ink = _ink_count(image, (native_zone[0], box[1], native_zone[2], box[3]), (2.9, 5.4))
    assert native_ink < 60


def test_unit_label_shrinks_font_instead_of_overflowing(tmp_path):
    image, box = _make_scale_bar_image(tmp_path / "bar.png")
    long_text = "千米（Kilometers，1:377,417）"
    result = stamp_unit_label(image, long_text, box_mm=box, page_height_mm=_PAGE_H,
                              page_width_mm=_PAGE_W, dpi=_DPI, size_pt=12.0)
    assert result["ok"] is True
    assert result["text_width_mm"] <= (result["cleared_mm"][1] - result["cleared_mm"][0])


def test_unit_label_rejects_empty_box(tmp_path):
    image, _box = _make_scale_bar_image(tmp_path / "bar.png")
    result = stamp_unit_label(image, "千米", box_mm=(6.0, 6.0, 0.0, 11.34),
                              page_height_mm=_PAGE_H, page_width_mm=_PAGE_W, dpi=_DPI)
    assert result["ok"] is False
    assert "元素框为空" in result["detail"]
