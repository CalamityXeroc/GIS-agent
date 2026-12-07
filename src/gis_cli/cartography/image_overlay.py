# -*- coding: utf-8 -*-
"""导出图叠加层：把"按设计规格应该呈现、但 ArcGIS 3.6 布局文本控件做不到"的元素补上。

为什么需要它（实测结论，别删注释）：
- ArcGIS Pro 3.6 的布局独立文本元素（TEXT_ELEMENT）**字号与对齐无法通过 API 控制**：
  CIM 里 `CIMTextSymbol.height` 被忽略（8/20/30pt 都渲染成默认约 8pt），
  `element.textSize` 只读（回读恒为 0），`CIMTextGraphic` 会直接让进程静默崩溃。
- 因此标题按设计规格（字号/对齐/字体）在**导出后**用 Pillow 绘制到 JPG 上；
  布局里仍保留同名文本元素（默认字号），用户若要在 ArcGIS Pro 里手工调整也找得到。

依赖 Pillow；字体缺失时自动回退，不影响出图。
"""

from __future__ import annotations

import logging
import os
from pathlib import Path

logger = logging.getLogger(__name__)

#: 中文常见字体 → 字体文件候选（Windows）。
#: 注意：**不要**用 `simsunb.ttf`——那是 SimSun-ExtB（只有生僻扩展字），常见汉字会渲染成方框。
_FONT_CANDIDATES: dict[str, list[str]] = {
    "宋体": [r"C:\Windows\Fonts\simsun.ttc"],
    "黑体": [r"C:\Windows\Fonts\simhei.ttf", r"C:\Windows\Fonts\msyhbd.ttc"],
    "微软雅黑": [r"C:\Windows\Fonts\msyhbd.ttc", r"C:\Windows\Fonts\msyh.ttc"],
    "仿宋": [r"C:\Windows\Fonts\simfang.ttf", r"C:\Windows\Fonts\simsun.ttc"],
    "楷体": [r"C:\Windows\Fonts\simkai.ttf", r"C:\Windows\Fonts\simsun.ttc"],
}
_FALLBACK_FONTS = [
    r"C:\Windows\Fonts\simhei.ttf",
    r"C:\Windows\Fonts\msyh.ttc",
    r"C:\Windows\Fonts\simsun.ttc",
]


def resolve_font(font_name: str = "宋体", *, desired_bold: bool = True) -> str:
    """按字体名找可用字体文件（请求粗体时优先用自带粗体面的字体，否则用偏移绘制合成粗体）。"""
    candidates = list(_FONT_CANDIDATES.get(str(font_name).strip(), []))
    if desired_bold and str(font_name).strip() in ("微软雅黑", "黑体"):
        bold_faces = [p for p in candidates if "bd" in os.path.basename(p).lower()]
        candidates = bold_faces + [p for p in candidates if p not in bold_faces]
    for path in candidates + _FALLBACK_FONTS:
        if path and os.path.exists(path):
            return path
    return ""


def stamp_title(
    image_path: str,
    text: str,
    *,
    box_mm: tuple[float, float, float, float],
    page_height_mm: float,
    dpi: float,
    font_name: str = "宋体",
    size_pt: float = 20.0,
    color: str = "#000000",
    bold: bool = True,
    clear_box: bool = True,
    align: str = "center",
) -> dict:
    """在导出图上按 mm 坐标绘制标题，按 ``align``（left/center/right）在框内水平对齐。

    ``box_mm`` 为 ``(x, y, w, h)``，其中 y 以页面**左下角**为原点（与 LayoutSpec 一致）。
    默认 ``center``，与历史行为一致；缺省/未知值一律按居中处理。
    粗体在无粗体字体面时用**偏移重绘**合成，避免选到 SimSun-ExtB 这类只有生僻字的字体。
    返回 ``{"ok": bool, "font": 字体文件, "size_px": 像素字号, "align": 实际对齐, "detail": ...}``。
    """
    try:
        from PIL import Image, ImageDraw, ImageFont  # type: ignore
    except Exception as exc:  # pragma: no cover - 无 Pillow 环境
        return {"ok": False, "detail": f"Pillow 不可用: {exc}"}

    target = Path(image_path)
    if not target.exists():
        return {"ok": False, "detail": "图片不存在"}
    font_file = resolve_font(font_name)
    if not font_file:
        return {"ok": False, "detail": "找不到可用中文字体"}

    mm_to_px = float(dpi) / 25.4
    size_px = max(6, int(round(float(size_pt) * mm_to_px / (72.0 / 25.4))))
    try:
        font = ImageFont.truetype(font_file, size_px)
    except Exception as exc:
        return {"ok": False, "detail": f"字体加载失败: {exc}"}

    with Image.open(target) as img:
        canvas = img.convert("RGB")
    draw = ImageDraw.Draw(canvas)
    x, y, w, h = (float(v) for v in box_mm)
    left = x * mm_to_px
    top = (float(page_height_mm) - (y + h)) * mm_to_px
    right = (x + w) * mm_to_px
    bottom = (float(page_height_mm) - y) * mm_to_px
    if clear_box:
        draw.rectangle([left, top, right, bottom], fill="#FFFFFF")
    text = str(text or "").strip()
    if not text:
        canvas.save(target, quality=95)
        return {"ok": True, "font": font_file, "size_px": size_px, "detail": "空标题"}
    bbox = draw.textbbox((0, 0), text, font=font)
    text_w = bbox[2] - bbox[0]
    text_h = bbox[3] - bbox[1]
    align = str(align or "center").strip().lower()
    if align == "left":
        draw_x = left - bbox[0]
    elif align == "right":
        draw_x = right - text_w - bbox[0]
    else:
        align = "center"
        draw_x = left + (right - left - text_w) / 2.0 - bbox[0]
    draw_y = top + (bottom - top - text_h) / 2.0 - bbox[1]
    draw.text((draw_x, draw_y), text, font=font, fill=color)
    if bold:
        # 合成粗体：偏移重绘（SimSun 无粗体面，用 ExtB 会变方框）
        draw.text((draw_x + 1.0, draw_y), text, font=font, fill=color)
        draw.text((draw_x + 0.5, draw_y + 0.5), text, font=font, fill=color)
    canvas.save(target, quality=95)
    return {"ok": True, "font": os.path.basename(font_file), "size_px": size_px, "align": align,
            "text_width_mm": round(text_w / mm_to_px, 1), "box_w_mm": round(right - left, 1)}


def stamp_unit_label(
    image_path: str,
    text: str,
    *,
    box_mm: tuple[float, float, float, float],
    page_height_mm: float,
    dpi: float,
    page_width_mm: float = 0.0,
    font_name: str = "宋体",
    size_pt: float = 8.0,
    color: str = "#000000",
    label_band_mm: tuple[float, float] = (2.9, 5.4),
    page_margin_mm: float = 3.0,
) -> dict:
    """把比例尺的单位标签换成中文（ArcGIS 的 units/unitLabel 在 API 上改不动）。

    ``box_mm`` 为比例尺元素框 ``(x, y, w, h)``（y 以页面左下角为原点），必须是 ArcGIS
    **实际生效**的元素框（回读值），不能用请求值：ArcGIS 会把过宽的请求夹到上限，
    拿请求值算清除区就会与原生标签错位。

    为什么按「横条带」清：实测两次导出（DAIR-478 / DAIR-479 的 aprx）里，原生单位标签
    （``Kilometers``）都画在**条上沿的一行**——黑白条本身占元素底部约 2.3mm，单位标签在
    它上面约 1mm 高的一条带里，刻度数字又是再上面一行。以前按「元素右端 22mm × 整个元素
    高度」清：宽度一错位就把 ``Kilometers`` 切成 ``Kilom``（DAIR-479 交付图实测），还会
    顺带擦掉最后一个刻度数字。现在整条标签带横清到页面安全边距，再用中文字号自适应右对齐
    画回同一条带里——清除区与绘制区是同一条带，不会再切字，也不会碰条和刻度数字。
    """
    try:
        from PIL import Image, ImageDraw, ImageFont  # type: ignore
    except Exception as exc:  # pragma: no cover
        return {"ok": False, "detail": f"Pillow 不可用: {exc}"}
    target = Path(image_path)
    if not target.exists():
        return {"ok": False, "detail": "图片不存在"}
    font_file = resolve_font(font_name)
    if not font_file:
        return {"ok": False, "detail": "找不到可用中文字体"}
    mm_to_px = float(dpi) / 25.4
    x, y, w, h = (float(v) for v in box_mm)
    if w <= 0 or h <= 0:
        return {"ok": False, "detail": "比例尺元素框为空，无法定位单位标签"}
    # 标签带（元素坐标系，向上为正）：夹在元素框内，至少留 1mm 高
    band_low = float(label_band_mm[0])
    band_high = float(label_band_mm[1])
    band0 = min(max(y + band_low, y), y + h)
    band1 = min(max(y + band_high, band0 + 1.0), y + h)
    # 清除区：从元素左端 0.5mm 起横清到元素右端 +3mm，且不得越过页面安全边距
    left_mm = x + 0.5
    right_mm = x + w + 3.0
    if page_width_mm and page_width_mm > 0:
        right_mm = min(right_mm, float(page_width_mm) - float(page_margin_mm))
    right_mm = max(right_mm, left_mm + 5.0)
    available_mm = right_mm - left_mm - 1.0
    size_px = max(6, int(round(float(size_pt) * mm_to_px / (72.0 / 25.4))))
    font = ImageFont.truetype(font_file, size_px)
    with Image.open(target) as img:
        canvas = img.convert("RGB")
    draw = ImageDraw.Draw(canvas)
    # 字号自适应：中文单位标签再宽也不许超出清除区（否则又会被切）
    text = str(text or "").strip()
    while True:
        bbox = draw.textbbox((0, 0), text, font=font)
        text_mm = (bbox[2] - bbox[0]) / mm_to_px
        if text_mm <= available_mm or size_px <= 6:
            break
        size_px -= 1
        font = ImageFont.truetype(font_file, size_px)
    draw.rectangle(
        [left_mm * mm_to_px, (float(page_height_mm) - band1) * mm_to_px,
         right_mm * mm_to_px, (float(page_height_mm) - band0) * mm_to_px],
        fill="#FFFFFF",
    )
    # 右对齐到清除区右端（原生标签就贴在条的右端），垂直居中于标签带
    draw_x = right_mm * mm_to_px - 1.0 * mm_to_px - (bbox[2] - bbox[0]) - bbox[0]
    band_mid = (band0 + band1) / 2.0
    draw_y = (float(page_height_mm) - band_mid) * mm_to_px - (bbox[3] - bbox[1]) / 2.0 - bbox[1]
    draw.text((draw_x, draw_y), text, font=font, fill=color)
    canvas.save(target, quality=95)
    return {
        "ok": True, "font": os.path.basename(font_file), "text": text, "size_px": size_px,
        "band_mm": [round(band0, 2), round(band1, 2)],
        "cleared_mm": [round(left_mm, 2), round(right_mm, 2)],
        "text_width_mm": round((bbox[2] - bbox[0]) / mm_to_px, 1),
    }


def stamp_legend(
    image_path: str,
    entries: list[dict[str, str]],
    *,
    title: str = "",
    box_mm: tuple[float, float, float, float],
    page_height_mm: float,
    dpi: float,
    font_name: str = "宋体",
    label_pt: float = 9.0,
    title_pt: float = 11.0,
    swatch_mm: tuple[float, float] = (7.0, 5.0),
    clear_margin_mm: tuple[float, float, float, float] = (4.0, 6.0, 10.0, 10.0),
    clamp_mm: tuple[float, float, float, float] | None = None,
) -> dict:
    """按设计规格重绘图例（无边框、标题+色块+标签）。

    为什么重绘：ArcGIS 分级图例的标签是自动格式化的（`0.000000 - 2500.000000` 这种），
    而且 classBreak.label 无法通过 API 自定义（详见 docs/cartography.md 的 API 踩坑清单）。
    这里用我们自己的标签文本（如「少」「0 – 2,500」）重绘，导出图才是干净版本。
    """
    try:
        from PIL import Image, ImageDraw, ImageFont  # type: ignore
    except Exception as exc:  # pragma: no cover
        return {"ok": False, "detail": f"Pillow 不可用: {exc}"}
    target = Path(image_path)
    if not target.exists() or not entries:
        return {"ok": False, "detail": "图片不存在或无图例条目"}
    font_file = resolve_font(font_name)
    if not font_file:
        return {"ok": False, "detail": "找不到可用中文字体"}

    mm_to_px = float(dpi) / 25.4
    label_px = max(6, int(round(float(label_pt) * mm_to_px / (72.0 / 25.4))))
    title_px = max(7, int(round(float(title_pt) * mm_to_px / (72.0 / 25.4))))
    label_font = ImageFont.truetype(font_file, label_px)
    title_font = ImageFont.truetype(font_file, title_px)

    x, y, w, h = (float(v) for v in box_mm)
    left = x * mm_to_px
    right = (x + w) * mm_to_px
    top = (float(page_height_mm) - (y + h)) * mm_to_px
    bottom = (float(page_height_mm) - y) * mm_to_px

    with Image.open(target) as img:
        canvas = img.convert("RGB")
    draw = ImageDraw.Draw(canvas)
    # 清掉 ArcGIS 原图例：它的实际绘制范围会略大于回读框（自动排版），因此按边距扩大清除区
    mx0, my0, mx1, my1 = (float(v) for v in clear_margin_mm)
    clear_x0, clear_y0 = x - mx0, y - my1
    clear_x1, clear_y1 = x + w + mx1, y + h + my0
    if clamp_mm:
        cx, cy, cw, ch = (float(v) for v in clamp_mm)
        clear_x0 = max(clear_x0, cx)
        clear_y0 = max(clear_y0, cy)
        clear_x1 = min(clear_x1, cx + cw)
        clear_y1 = min(clear_y1, cy + ch)
    draw.rectangle([
        clear_x0 * mm_to_px,
        (float(page_height_mm) - clear_y1) * mm_to_px,
        clear_x1 * mm_to_px,
        (float(page_height_mm) - clear_y0) * mm_to_px,
    ], fill="#FFFFFF")

    pad = 1.2 * mm_to_px
    cursor_y = top + pad
    if title:
        tbox = draw.textbbox((0, 0), title, font=title_font)
        draw.text((left + pad, cursor_y - tbox[1]), title, font=title_font, fill="#000000")
        cursor_y += (tbox[3] - tbox[1]) + 1.6 * mm_to_px
    swatch_w, swatch_h = float(swatch_mm[0]) * mm_to_px, float(swatch_mm[1]) * mm_to_px
    row_h = max(swatch_h + 1.0 * mm_to_px, label_px * 1.45)
    drawn = 0
    for entry in entries:
        if cursor_y + row_h > bottom:
            break
        colour = str(entry.get("color") or "#CCCCCC")
        draw.rectangle([left + pad, cursor_y + (row_h - swatch_h) / 2,
                        left + pad + swatch_w, cursor_y + (row_h + swatch_h) / 2],
                       fill=colour, outline="#666666")
        text = str(entry.get("label") or "")
        tbox = draw.textbbox((0, 0), text, font=label_font)
        draw.text((left + pad + swatch_w + 1.5 * mm_to_px, cursor_y + (row_h - (tbox[3] - tbox[1])) / 2 - tbox[1]),
                  text, font=label_font, fill="#000000")
        cursor_y += row_h
        drawn += 1
    canvas.save(target, quality=95)
    return {"ok": True, "drawn": drawn, "font": os.path.basename(font_file)}


def _symbol_hex_placeholder() -> None:  # pragma: no cover - 占位，避免误删
    return None


def clear_rect(
    image_path: str,
    *,
    box_mm: tuple[float, float, float, float],
    page_height_mm: float,
    dpi: float,
) -> dict:
    """把指定矩形涂白（用于擦掉 ArcGIS 自动排版越出图框的图例残留）。"""
    try:
        from PIL import Image, ImageDraw  # type: ignore
    except Exception as exc:  # pragma: no cover
        return {"ok": False, "detail": f"Pillow 不可用: {exc}"}
    target = Path(image_path)
    if not target.exists():
        return {"ok": False, "detail": "图片不存在"}
    mm_to_px = float(dpi) / 25.4
    x, y, w, h = (float(v) for v in box_mm)
    if w <= 0 or h <= 0:
        return {"ok": False, "detail": "空矩形"}
    with Image.open(target) as img:
        canvas = img.convert("RGB")
    draw = ImageDraw.Draw(canvas)
    draw.rectangle([
        x * mm_to_px,
        (float(page_height_mm) - (y + h)) * mm_to_px,
        (x + w) * mm_to_px,
        (float(page_height_mm) - y) * mm_to_px,
    ], fill="#FFFFFF")
    canvas.save(target, quality=95)
    return {"ok": True, "cleared_mm": [x, y, w, h]}


def stroke_rect(
    image_path: str,
    *,
    box_mm: tuple[float, float, float, float],
    page_height_mm: float,
    dpi: float,
    width_mm: float = 0.35,
    color: str = "#000000",
) -> dict:
    """按 mm 框重描一条矩形边框（清理残留后修复图框线/图廓线用）。"""
    try:
        from PIL import Image, ImageDraw  # type: ignore
    except Exception as exc:  # pragma: no cover
        return {"ok": False, "detail": f"Pillow 不可用: {exc}"}
    target = Path(image_path)
    if not target.exists():
        return {"ok": False, "detail": "图片不存在"}
    mm_to_px = float(dpi) / 25.4
    x, y, w, h = (float(v) for v in box_mm)
    left, right = x * mm_to_px, (x + w) * mm_to_px
    bottom = (float(page_height_mm) - y) * mm_to_px
    top = (float(page_height_mm) - (y + h)) * mm_to_px
    line_px = max(1, int(round(float(width_mm) * mm_to_px)))
    with Image.open(target) as img:
        canvas = img.convert("RGB")
    draw = ImageDraw.Draw(canvas)
    draw.rectangle([left, top, right, bottom], outline=color, width=line_px)
    canvas.save(target, quality=95)
    return {"ok": True}


__all__ = ["stamp_title", "stamp_unit_label", "stamp_legend", "clear_rect", "stroke_rect", "resolve_font"]


# --------------------------------------------------------------------------- 迁移图
def map_to_px(
    points: list[tuple[float, float]],
    extent: dict,
    box_mm: tuple[float, float, float, float],
    *,
    page_height_mm: float,
    dpi: float,
) -> list[tuple[float, float]]:
    """地图数据坐标 → 导出图像素坐标（纯函数，便于单测）。

    约定与 LayoutSpec 一致：``box_mm`` 的 y 以页面**左下角**为原点，而图像像素 y 轴向下，
    因此最后一步要做 y 翻转。

    注意：``extent`` 必须是**渲染后实测**的地图框范围（MapFrame.getExtent），
    不能用设计值——相机按图框纵横比微调过，用设计值会让箭头整体偏移。
    """
    if not points:
        return []
    x, y, w, h = (float(v) for v in box_mm)
    xmin = float(extent.get("xmin", 0.0))
    ymin = float(extent.get("ymin", 0.0))
    width = float(extent.get("width") or (float(extent.get("xmax", 0.0)) - xmin) or 1.0)
    height = float(extent.get("height") or (float(extent.get("ymax", 0.0)) - ymin) or 1.0)
    mm_to_px = float(dpi) / 25.4
    out: list[tuple[float, float]] = []
    for px_x, px_y in points:
        mm_x = x + (float(px_x) - xmin) / width * w
        mm_y = y + (float(px_y) - ymin) / height * h
        out.append((mm_x * mm_to_px, (float(page_height_mm) - mm_y) * mm_to_px))
    return out


def _draw_arrow(draw: Any, start: tuple[float, float], end: tuple[float, float],
                color: str, width: int, head_px: float) -> None:
    """线段 + 箭头头部（实心三角形）。"""
    import math

    draw.line([start, end], fill=color, width=width)
    angle = math.atan2(end[1] - start[1], end[0] - start[0])
    spread = math.radians(22)
    tip = end
    left = (end[0] - head_px * math.cos(angle - spread), end[1] - head_px * math.sin(angle - spread))
    right = (end[0] - head_px * math.cos(angle + spread), end[1] - head_px * math.sin(angle + spread))
    draw.polygon([tip, left, right], fill=color)


def _arrow_points(item: dict) -> tuple[tuple[float, float], tuple[float, float]]:
    """从一条箭头配置里取 (起点, 终点)。

    同时接受两种写法，因为两边都有人写：
    - ``{"from": [x, y], "to": [x, y]}``（image_overlay 自己的文档）
    - ``{"x0": ..., "y0": ..., "x1": ..., "y1": ...}``（任务提示词与
      create_map 工具描述里给的例子）

    实测（14 届 4a-2）：只认 from/to 时，模型按提示词的 x0/y0/x1/y1 写，
    get("from") 取不到就默认 [0, 0]，19 条箭头全画到原点（drawn 还报 19），
    图上看不见箭头，模型只好反复改去猜。
    """
    start = item.get("from")
    end = item.get("to")
    if start is None and item.get("x0") is not None:
        start = [item.get("x0"), item.get("y0")]
    if end is None and item.get("x1") is not None:
        end = [item.get("x1"), item.get("y1")]
    return tuple(start or [0, 0]), tuple(end or [0, 0])


def _label_point(item: dict) -> tuple[float, float]:
    """从一条标注配置里取坐标（同时接受 ``{"x":..,"y":..}`` 与 ``{"at":[x,y]}``）。"""
    at = item.get("at")
    if at is not None:
        return tuple(at)
    return (item.get("x", 0), item.get("y", 0))


def stamp_arrows(
    image_path: str,
    arrows: list[dict],
    *,
    extent: dict,
    box_mm: tuple[float, float, float, float],
    page_height_mm: float,
    dpi: float,
    color: str = "#B2182B",
    width: int = 3,
    head_mm: float = 3.0,
    label_size_pt: float = 9.0,
    font_name: str = "微软雅黑",
    halo: bool = True,
) -> dict:
    """在导出图上画**方向箭头 + 年份标注**（分布中心迁移图用）。

    ``arrows`` 每项：``{"from": [x, y], "to": [x, y], "label": "1995"}``
    或 ``{"x0": .., "y0": .., "x1": .., "y1": .., "label": ..}``（数据坐标）。
    标签默认画在终点外侧；带白色描边光晕，压在深色底图上也能看清。
    """
    try:
        from PIL import Image, ImageDraw, ImageFont  # type: ignore
    except Exception as exc:  # pragma: no cover - 取决于 Pillow
        return {"ok": False, "detail": f"Pillow 不可用: {exc}"}
    if not arrows:
        return {"ok": True, "drawn": 0, "detail": "没有箭头需要绘制"}

    target = Path(image_path)
    if not target.exists():
        return {"ok": False, "detail": f"图片不存在: {target}"}

    pairs = [_arrow_points(item) for item in arrows]
    # 一条都用不了时不要假装成功：历史上 from/to 取不到就默认 [0,0]，
    # 19 条箭头全画到原点（drawn 还报 19），图上什么也看不见。
    usable = [pair for pair in pairs if pair[0] != (0, 0) or pair[1] != (0, 0)]
    if not usable:
        return {
            "ok": False,
            "drawn": 0,
            "detail": (
                "箭头坐标全是空的：每项需要 from/to（[[x,y],[x,y]]）"
                "或 x0/y0/x1/y1（数据坐标）"
            ),
        }
    flat = [tuple(point) for pair in pairs for point in pair]
    pixels = map_to_px(flat, extent, box_mm, page_height_mm=page_height_mm, dpi=dpi)
    font_file = resolve_font(font_name, desired_bold=False)
    size_px = max(8, int(round(float(label_size_pt) * (float(dpi) / 25.4) / (72.0 / 25.4))))

    try:
        with Image.open(target) as img:
            canvas = img.convert("RGB")
        draw = ImageDraw.Draw(canvas)
        head_px = max(4.0, float(head_mm) * float(dpi) / 25.4)
        font = ImageFont.truetype(font_file, size_px) if font_file else None
        for index, item in enumerate(arrows):
            start = pixels[index * 2]
            end = pixels[index * 2 + 1]
            _draw_arrow(draw, start, end, color, max(1, int(width)), head_px)
            label = str(item.get("label") or "")
            if not label:
                continue
            # 标签放在终点外侧 8% 处，避免压住箭头
            lx = end[0] + (end[0] - start[0]) * 0.08
            ly = end[1] + (end[1] - start[1]) * 0.08
            if font is not None:
                if halo:
                    for dx, dy in ((-2, 0), (2, 0), (0, -2), (0, 2), (-1, -1), (1, 1), (-1, 1), (1, -1)):
                        draw.text((lx + dx, ly + dy), label, font=font, fill="#FFFFFF")
                draw.text((lx, ly), label, font=font, fill=color)
            else:  # pragma: no cover - 无可用字体时退化
                draw.text((lx, ly), label, fill=color)
        canvas.save(target, quality=92)
    except Exception as exc:  # pragma: no cover
        return {"ok": False, "detail": f"绘制失败: {str(exc)[:120]}"}
    return {"ok": True, "drawn": len(arrows), "font": font_file, "size_px": size_px}


def stamp_point_labels(
    image_path: str,
    labels: list[dict],
    *,
    extent: dict,
    box_mm: tuple[float, float, float, float],
    page_height_mm: float,
    dpi: float,
    color: str = "#333333",
    size_pt: float = 9.0,
    font_name: str = "微软雅黑",
    offset_px: tuple[int, int] = (5, -14),
    halo: bool = True,
) -> dict:
    """在导出图上的给定数据坐标处写文字（逐年分布中心标年份用）。

    ``labels`` 每项：``{"at": [x, y], "text": "1995", "color": "#..."}``（数据坐标，可选覆盖颜色），
    也接受 ``{"x": .., "y": .., "text": ..}`` 的写法。
    """
    try:
        from PIL import Image, ImageDraw, ImageFont  # type: ignore
    except Exception as exc:  # pragma: no cover
        return {"ok": False, "detail": f"Pillow 不可用: {exc}"}
    if not labels:
        return {"ok": True, "drawn": 0, "detail": "没有标注需要绘制"}
    target = Path(image_path)
    if not target.exists():
        return {"ok": False, "detail": f"图片不存在: {target}"}

    points = [_label_point(item) for item in labels]
    pixels = map_to_px(points, extent, box_mm, page_height_mm=page_height_mm, dpi=dpi)
    font_file = resolve_font(font_name, desired_bold=False)
    size_px = max(8, int(round(float(size_pt) * (float(dpi) / 25.4) / (72.0 / 25.4))))
    try:
        with Image.open(target) as img:
            canvas = img.convert("RGB")
        draw = ImageDraw.Draw(canvas)
        font = ImageFont.truetype(font_file, size_px) if font_file else None
        for (px, py), item in zip(pixels, labels):
            text = str(item.get("text") or "")
            if not text:
                continue
            item_color = str(item.get("color") or color)
            tx, ty = px + offset_px[0], py + offset_px[1]
            if font is not None:
                if halo:
                    for dx, dy in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                        draw.text((tx + dx, ty + dy), text, font=font, fill="#FFFFFF")
                draw.text((tx, ty), text, font=font, fill=item_color)
            else:  # pragma: no cover
                draw.text((tx, ty), text, fill=item_color)
        canvas.save(target, quality=92)
    except Exception as exc:  # pragma: no cover
        return {"ok": False, "detail": f"绘制失败: {str(exc)[:120]}"}
    return {"ok": True, "drawn": len(labels), "font": font_file, "size_px": size_px}
