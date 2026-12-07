# -*- coding: utf-8 -*-
"""版面体检（layout QC）：出图后量测"图名/图例/比例尺/指北针/数据"是否达到专业惯例。

只做量测与判定，不给修法——修法在 :func:`design.suggest_fixes`，两者合起来构成
"设计 → 渲染 → 体检 → 微调 → 再渲染"的版面自修复闭环。

检查项（不通过项的名字与 :func:`design.suggest_fixes` 约定一致）：
- ``title_too_small`` / ``title_overflow``：图名字号与是否溢出图廓（字号读不到时该项标
  ``unmeasured``，即"不可评测"——不当作通过，见 :func:`_title_size_check`）
- ``title_not_centered``：图名是否水平居中
- ``legend_labels_unrounded``：图例标签是否残留多位小数（``11516.196000`` 这类）
- ``legend_covers_data``：图例叠放区是否压住数据
- ``scale_bar_not_round``：比例尺刻度是否为整数
- ``font_too_small``：正文（图例）字号是否低于打印可读下限
- ``elements_overlap`` / ``element_outside_neatline``：元素是否互相压盖/越出图廓
- ``map_frame_blank``：地图框内是否真的画上了数据
"""

from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Any

from . import styles as styles_mod

logger = logging.getLogger(__name__)

_LONG_DECIMAL = re.compile(r"\d+\.\d{3,}")
_ROUND_MANTISSAS = (1.0, 2.0, 2.5, 5.0)


def _arcpy():
    import arcpy  # type: ignore

    return arcpy


def _box(element: Any) -> tuple[float, float, float, float]:
    """元素在版面坐标里的矩形 ``(x, y, w, h)``，其中 ``y`` 是**下边**。

    ``elementPositionX/Y`` 是**锚点**坐标，不是左下角：实测 Pro 3.7 图例
    ``anchor='TOP_LEFT_CORNER'``、指北针 ``anchor='CENTER_POINT'``。以前一律当左下角，
    左上锚定的图例整块上移了一个 height、指北针右移了半个宽——于是把地图框里的图斑算进
    图例框、还造出 ``North Arrow×Legend`` 假压盖（DAIR-477：4a 图例框内 0.56、4a2 0.48
    两个“压数据”都是这么来的）。
    """
    x = float(getattr(element, "elementPositionX", 0.0))
    y = float(getattr(element, "elementPositionY", 0.0))
    w = float(getattr(element, "elementWidth", 0.0))
    h = float(getattr(element, "elementHeight", 0.0))
    anchor = str(getattr(element, "anchor", "") or "").upper()
    if anchor in ("CENTER_POINT", "CENTER"):
        return x - w / 2.0, y - h / 2.0, w, h
    if "TOP" in anchor:
        y -= h
    elif "MIDDLE" in anchor:
        y -= h / 2.0
    if "RIGHT" in anchor:
        x -= w
    elif anchor in ("TOP_CENTER", "BOTTOM_CENTER"):
        x -= w / 2.0
    return x, y, w, h


def _boxes_overlap(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> bool:
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    return not (ax + aw <= bx + 0.5 or bx + bw <= ax + 0.5 or ay + ah <= by + 0.5 or by + bh <= ay + 0.5)


def _near_round(value: float, *, tolerance: float = 0.05) -> bool:
    """是否接近整数刻度（渲染时元素宽度吸附会带来几 % 偏差）。"""
    if value <= 0:
        return False
    import math

    exponent = math.floor(math.log10(value))
    base = 10.0 ** exponent
    if base <= 0:
        return False
    steps = [m * base for m in (1.0, 2.0, 2.5, 4.0, 5.0, 10.0)]
    return any(abs(value - step) <= step * tolerance for step in steps)


def _is_clean_length(value_m: float, *, in_km: bool) -> bool:
    """刻度长度在**显示单位**下是否整齐（千米显示：0.5/1/2/2.5/5…；米显示：100/250/500/1000…）。"""
    if value_m <= 0:
        return False
    if in_km:
        km = value_m / 1000.0
        clean = (0.05, 0.1, 0.2, 0.25, 0.5, 1.0, 2.0, 2.5, 5.0, 10.0, 20.0, 25.0, 50.0, 100.0)
        return any(abs(km - candidate) <= candidate * 0.01 for candidate in clean)
    return _is_round(value_m) or _near_round(value_m, tolerance=0.02)


def _snap_integer(value: float) -> float:
    """把 ArcGIS 的浮点噪声（如 7500.000001）吸附回整数，其他值原样返回。"""
    nearest = round(value)
    return float(nearest) if abs(value - nearest) <= max(1e-3, abs(value) * 1e-9) else float(value)


#: 千米显示下允许的每格刻度（与 :func:`_is_clean_length` 的判定表一致）。
_KM_CLEAN = (0.05, 0.1, 0.2, 0.25, 0.5, 1.0, 2.0, 2.5, 5.0, 10.0, 20.0, 25.0, 50.0, 100.0)


def _clean_division_down(value_m: float, *, in_km: bool) -> float:
    """把每格地面长度**向下**吸附到显示单位下的整齐值（不向上取，避免超出元素宽）。"""
    if value_m <= 0:
        return 0.0
    if in_km:
        candidates = [item for item in _KM_CLEAN if item <= (value_m / 1000.0) * 1.0001]
        return (max(candidates) if candidates else _KM_CLEAN[0]) * 1000.0
    import math

    exponent = int(math.floor(math.log10(value_m)))
    candidates = [
        mantissa * 10.0 ** step
        for step in range(exponent, max(exponent - 3, -1), -1)
        for mantissa in (5.0, 4.0, 2.5, 2.0, 1.0)
    ]
    usable = [
        item for item in candidates
        if item <= value_m * 1.0001 and _is_clean_length(item, in_km=False)
    ]
    return max(usable) if usable else 0.0


def _element_visible(element: Any) -> bool:
    """元素是否可见（``visible`` 读不到时按可见处理）。

    为什么必须看这个：交付图可能是「工程内元素隐藏 + 导出图叠加层合成」。以前 qc 不看
    ``visible``，量的是被隐藏元素的几何：4a2 的图例 ``visible=false``、叠加层又没画出图例，
    交付图上根本没有图例，``legend_covers_data`` 却量出 0.02 并“通过”（DAIR-479 假通过）。
    """
    value = getattr(element, "visible", True)
    if isinstance(value, str):
        return value.strip().lower() not in ("false", "0", "no")
    try:
        return bool(value)
    except Exception:  # pragma: no cover - 怪对象的兜底
        return True


def _legend_overlay_entries(spec: dict[str, Any] | None) -> list[dict[str, str]]:
    return list(((spec or {}).get("renderer") or {}).get("legend_entries") or [])


def _title_overlay_drawn(spec: dict[str, Any] | None) -> bool:
    """工程内图名隐藏时，交付图图名是否由叠加层画（缺省 title_style 就是 overlay）。"""
    return str((spec or {}).get("title_style") or "overlay").strip().lower() != "element"


def _region_ink(
    image_path: str, metrics: tuple[float, float, float], box: tuple[float, float, float, float]
) -> float | None:
    """矩形内的“墨迹”占比（相对该区域最常见色）——用来判“这个框里到底画了东西没有”。

    图例框里应该有文字与色块；墨迹接近 0 = 框里是空的（图例没画出来）。
    """
    try:
        from PIL import Image  # type: ignore
        import numpy as np  # type: ignore

        with Image.open(image_path) as img:
            array = np.asarray(img.convert("RGB"))
    except Exception as exc:  # pragma: no cover
        logger.warning("图片量测失败: %s", exc)
        return None
    height_px, width_px = array.shape[:2]
    left, top, right, bottom = _px_rect(box, metrics)
    left, top = max(0, left), max(0, top)
    right, bottom = min(width_px, right), min(height_px, bottom)
    if right - left < 3 or bottom - top < 3:
        return None
    pixels = array[top:bottom, left:right].reshape(-1, 3)
    quantized = (pixels // 8).astype(int)
    keys = quantized[:, 0] * 4096 + quantized[:, 1] * 64 + quantized[:, 2]
    values, counts = np.unique(keys, return_counts=True)
    best = int(values[int(counts.argmax())])
    background = np.array(
        [(best // 4096) * 8 + 4, ((best // 64) % 64) * 8 + 4, (best % 64) * 8 + 4], dtype=int
    )
    ink = np.abs(pixels.astype(int) - background).max(axis=1)
    return float((ink > 12).mean())


def _legend_missing_check(ink: float, *, where: str = "图例框内墨迹占比") -> dict[str, Any]:
    """图例框里基本没东西 → 交付图没有图例（以前这种空框会以 ``0.02`` 被当成“未压数据”通过）。"""
    missing = ink < 0.01
    return {
        "name": "legend_missing", "ok": not missing,
        "detail": (f"{where} {ink:.2f}，图例框里没有内容——交付图无图例" if missing
                   else f"{where} {ink:.2f}，图例框里有内容"),
    }


def _scale_bar_advice(
    map_scale: float,
    divisions: float,
    division_m: float,
    bar_mm: float,
    *,
    in_km: bool,
    frame_mm: float = 0.0,
) -> dict[str, Any]:
    """把「刻度不是整数」翻译成**可执行**的建议：每格地面长度（显示单位取整）+ 段数 + 对应元素宽。

    以前按「条长 ∝ 元素宽」线性反算：``bar_mm + (目标条长 − 当前条长)×1000/比例尺``。
    元素宽已经装不下当前条长时这个式子会变负——实测 13,911,103 m 的条长算出
    **建议元素宽 -34822.1mm**（DAIR-477），模型照这个数改只会更错。

    条长的语义是 ``division × 段数``，实际又受元素宽约束（实测 ArcGIS 在
    ``fittingStrategy=AdjustDivision`` 下按元素宽反算 division，直接设 division 会被忽略），
    所以这里先算元素宽**最多能表示**多少米（恒为正），再在该上限内把每格向下取整。
    """
    if map_scale <= 0 or divisions <= 0:
        return {}
    if 0 < bar_mm < 1.0:
        # 比例尺失真（实测 1:21,947,264,019）时元素宽会退化到 0.x mm，
        # 这时给“每格取整”建议既用不上也误导：只能先修比例尺/元素宽本身。
        return {"advice": (
            f"元素宽仅 {bar_mm:.1f}mm（<1mm）：比例尺元素已退化，"
            "先修地图比例尺/元素宽，再谈刻度取整"
        )}
    unit = "千米" if in_km else "米"
    unit_div = 1000.0 if in_km else 1.0
    ground_total = division_m * divisions
    paper_total = ground_total * 1000.0 / map_scale
    # 元素宽能把多少地面长度画到纸上；拿不到元素宽时按图框宽的 60% 估
    usable_mm = bar_mm if bar_mm > 0 else frame_mm * 0.6
    capacity_m = usable_mm * map_scale / 1000.0
    parts = [
        "换算：条长(m)=元素宽(mm)×比例尺分母÷1000，每格=条长÷段数且须整齐"
        f"（{unit}显示取 0.5/1/2/2.5/5…）"
    ]
    if bar_mm > 0 and paper_total > max(bar_mm * 1.5, bar_mm + 2.0):
        parts.append(
            f"回读的 division×段数 换算纸面长 {paper_total:,.0f}mm，是元素宽 {bar_mm:.1f}mm 的"
            f" {paper_total / bar_mm:.0f} 倍——division 没跟元素宽一起改"
            "（只改 divisions/units 不会改刻度数值）"
        )
    if capacity_m <= 0:
        return {"advice": "；".join(parts)}
    cell = _clean_division_down(capacity_m / divisions, in_km=in_km)
    if cell <= 0:
        return {"advice": "；".join(parts)}
    total = cell * divisions
    width = total * 1000.0 / map_scale
    holder = f"元素宽 {bar_mm:.1f}mm" if bar_mm > 0 else f"可用宽度 {usable_mm:.1f}mm"
    parts.append(
        f"{holder} 在 1:{map_scale:,.0f} 下最多表示 {capacity_m:,.0f} m → "
        f"建议 division={cell / unit_div:g} {unit} × {int(divisions)} 段"
        f"（总 {total:,.0f} m，元素宽 {width:.1f}mm）"
    )
    candidates: list[str] = []
    probe = cell
    for _ in range(2):
        probe = _clean_division_down(probe * 0.95, in_km=in_km)
        if probe <= 0:
            break
        probe_total = probe * divisions
        candidates.append(
            f"{probe / unit_div:g} {unit}×{int(divisions)}={probe_total:,.0f} m"
            f"→{probe_total * 1000.0 / map_scale:.1f}mm"
        )
    if candidates:
        parts.append("候选：" + "；".join(candidates))
    result: dict[str, Any] = {
        "advice": "；".join(parts),
        "suggest_division_m": round(cell, 3),
        "suggest_length_m": round(total, 3),
    }
    if 20.0 <= width <= 200.0:
        result["suggest_element_width_mm"] = round(width, 1)
    return result


def _categorical_labels_detail(labels: list[str]) -> tuple[bool, str]:
    r"""分类图例（unique）的类名检查：只判“有没有把原始浮点当类名”。

    唯一值的类名是**数据值本身**（类别名），不是分级边界，所以不能沿用分级图例的
    “必须是整齐数值”：那会把 ``110101`` 这类编码、``1.2`` 这类取值永久判负，
    而 ``193833.858800001`` 这种噪声本应被 ``\d+\.\d{3,}`` 抓住（DAIR-32 实测）。
    """
    noisy = [match for text in labels for match in _LONG_DECIMAL.findall(text)]
    if noisy:
        return False, f"类名残留原始浮点 {noisy[:4]}"
    sample = [text for text in labels if text][:3]
    return True, (f"类名无原始浮点（{sample}）" if sample else "分类图例无可解析数值（类别图例）")


def _is_round(value: float) -> bool:
    """是否"整齐数值"：0 或整数且有效位后至少两位为零（如 1000/2500/7500；而 903/1375 不算）。"""
    if value == 0:
        return True
    if value < 0:
        return False
    import math

    if abs(value - round(value)) > 1e-9:
        return False
    integer = int(round(value))
    if integer < 100:
        return True
    exponent = max(0, math.floor(math.log10(integer)) - 1)
    if integer % (10 ** exponent) == 0:
        return True
    # 允许 12.5 这类半步值（如 12500 = 12.5×1000）
    if exponent >= 1:
        coarse = 10 ** (exponent - 1)
        return integer % coarse == 0 and (integer // coarse) % 5 == 0
    return False


def _cim_symbol_height(element: Any) -> float | None:
    """从 CIM 读文本元素字号；读不到返回 ``None``。

    实测（ArcGIS Pro 3.6，DAIR-61 B3）：本管线建出来的图名元素是
    ``CIMParagraphTextGraphic``，它的 ``graphic.symbol`` **恒为 None**；
    ``TEXT_ELEMENT.textSize`` 回读也是 ``0.0``。所以这个函数只对"真有 symbol"的
    文本元素有效，调用方不能把 ``None`` 当成"字号合格"。
    """
    try:
        definition = element.getDefinition("V3")
    except Exception:
        return None
    graphic = getattr(definition, "graphic", None)
    symbol = getattr(graphic, "symbol", None) if graphic is not None else None
    height = getattr(symbol, "height", None)
    try:
        return float(height) if height is not None else None
    except (TypeError, ValueError):
        return None


def _title_size_check(height_pt: float | None, min_title_pt: float) -> dict[str, Any]:
    """图名字号检查：读不到字号时记 **不可评测**（``unmeasured``），不能记满分。

    为什么不能把“读不到”当通过：那样 ``score.py`` 里 ``title_too_small`` 这 8 分
    结构性永不触发，等于少一个能验证的维度（DAIR-61 B3）。
    所以这里 ``ok=True``（不是缺陷，不挡交付闸门）但带 ``unmeasured=True``，
    :func:`score.score_layout` 会把它列进 ``unmeasured`` 而不是当成通过。
    """
    if height_pt is None:
        return {
            "name": "title_too_small", "ok": True, "unmeasured": True,
            "detail": "图名字号读不到（graphic.symbol 为空、textSize 回读 0）——该维度不可评测",
        }
    return {
        "name": "title_too_small", "ok": height_pt >= min_title_pt,
        "detail": f"图名字号 {height_pt:.1f}pt（下限 {min_title_pt:.0f}pt）",
        "suggest_pt": max(min_title_pt, 18.0),
    }


def _legend_cover_check(density: float, *, where: str = "图例框内非白像素占比") -> dict[str, Any]:
    """图面墨迹占比 → ``legend_covers_data``。

    文案要说清方向：**占比高才是压住数据**（图例底下本来就有图面内容才会被描上）。
    """
    covers = density > 0.45
    return {
        "name": "legend_covers_data", "ok": not covers,
        "detail": (f"{where} {density:.2f}，超过阈值 0.45，判为压住数据" if covers
                   else f"{where} {density:.2f}，低于阈值 0.45，未压住数据"),
    }


#: 页面单位 → 毫米（arcpy 的 ``Layout.pageUnits`` 返回大写单数，实测 ``'MILLIMETER'``）。
_UNIT_MM = {
    "MILLIMETER": 1.0, "MILLIMETERS": 1.0,
    "CENTIMETER": 10.0, "CENTIMETERS": 10.0,
    "METER": 1000.0, "METERS": 1000.0,
    "INCH": 25.4, "INCHES": 25.4,
    "POINT": 25.4 / 72.0, "POINTS": 25.4 / 72.0,
}


def _page_metrics(
    layout: Any, image_path: str, spec: dict[str, Any] | None
) -> tuple[float, float, float] | None:
    """返回 ``(每毫米像素数, 页宽 mm, 页高 mm)``——图片是版面导出，用图片像素宽 ÷ 版面页宽。

    为什么不能信 ``spec["dpi"]``：实测导出的是 300dpi（2480×3508px 的 A4），spec 里没有
    dpi 就按缺省 250 换算，所有像素框整体缩小 1.2 倍，图例框直接落到地图框的图斑上
    （DAIR-477：4a 量出 0.56「压数据」，实际图例在图框外的空白页边上）。
    """
    page = (spec or {}).get("page") or {}
    width = float(page.get("width_mm") or 0.0)
    height = float(page.get("height_mm") or 0.0)
    try:
        factor = _UNIT_MM.get(str(getattr(layout, "pageUnits", "") or "").upper(), 1.0)
        width = float(getattr(layout, "pageWidth", 0.0) or 0.0) * factor or width
        height = float(getattr(layout, "pageHeight", 0.0) or 0.0) * factor or height
    except (TypeError, ValueError):
        pass
    try:
        from PIL import Image  # type: ignore

        with Image.open(image_path) as img:
            pixels_w, pixels_h = img.size
    except Exception as exc:  # pragma: no cover
        logger.warning("图片量测失败: %s", exc)
        return None
    if width > 0 and height > 0:
        scale_x, scale_y = pixels_w / width, pixels_h / height
        # 横向/纵向长宽比对得上才认（图片确实是这张版面的导出，而不是裁剪或旋转过的）
        if abs(scale_x - scale_y) <= max(scale_x, scale_y) * 0.02:
            return (scale_x + scale_y) / 2.0, width, height
    dpi = float((spec or {}).get("dpi") or 250.0)
    return (
        dpi / 25.4,
        float(page.get("width_mm") or 210.0),
        float(page.get("height_mm") or 297.0),
    )


def _px_rect(
    box: tuple[float, float, float, float], metrics: tuple[float, float, float]
) -> tuple[int, int, int, int]:
    """版面 mm 矩形（y 为下边）→ 图片像素矩形 ``(left, top, right, bottom)``。"""
    x, y, w, h = box
    mm2px, _page_w, page_h = metrics
    return (
        int(round(x * mm2px)), int(round((page_h - (y + h)) * mm2px)),
        int(round((x + w) * mm2px)), int(round((page_h - y) * mm2px)),
    )


#: 判断「图例是不是压在数据上」时，量图例紧邻的这一圈（mm）。
_LEGEND_BAND_MM = 8.0


def _legend_data_coverage(
    image_path: str,
    metrics: tuple[float, float, float],
    legend_box: tuple[float, float, float, float],
    frame_box: tuple[float, float, float, float],
) -> float | None:
    """图例紧邻一圈（8mm、且落在地图框内）的图面墨迹占比——判「图例是否压在数据上」。

    为什么不量图例框**内**：框里同时计入图例自己的半透明底色、文字、色块——实测 4a2
    框内非白像素 0.83 全来自图例自身（图例底下有什么本来就被盖住看不见），这个量分不出
    「压住数据」和「图例有底色」。改量紧邻图例、且在图框内的一圈：数据铺满时这圈也是满的，
    图例放在空白角/图框外时接近 0（实测 4a2 0.17、4a 0.00；合成满覆盖图 0.54 → 判负）。

    「墨迹」= 既不是图框底色（取图框区域众数色）、也不是白纸（页边留白不能被算成数据）。
    """
    try:
        from PIL import Image  # type: ignore
        import numpy as np  # type: ignore

        with Image.open(image_path) as img:
            array = np.asarray(img.convert("RGB")).astype(float)
    except Exception as exc:  # pragma: no cover
        logger.warning("图片量测失败: %s", exc)
        return None
    height_px, width_px = array.shape[:2]

    def clip(rect: tuple[int, int, int, int]) -> tuple[int, int, int, int]:
        return (
            max(0, rect[0]), max(0, rect[1]),
            min(width_px, rect[2]), min(height_px, rect[3]),
        )

    legend = clip(_px_rect(legend_box, metrics))
    frame = clip(_px_rect(frame_box, metrics))
    band = clip(_px_rect(
        (legend_box[0] - _LEGEND_BAND_MM, legend_box[1] - _LEGEND_BAND_MM,
         legend_box[2] + 2 * _LEGEND_BAND_MM, legend_box[3] + 2 * _LEGEND_BAND_MM),
        metrics,
    ))
    if legend[2] - legend[0] < 2 or legend[3] - legend[1] < 2 or frame[2] - frame[0] < 2:
        return None
    band_mask = np.zeros((height_px, width_px), dtype=bool)
    band_mask[band[1]:band[3], band[0]:band[2]] = True
    band_mask[legend[1]:legend[3], legend[0]:legend[2]] = False
    frame_mask = np.zeros_like(band_mask)
    frame_mask[frame[1]:frame[3], frame[0]:frame[2]] = True
    band_mask &= frame_mask
    if int(band_mask.sum()) < 500:
        return None
    frame_pixels = array[frame[1]:frame[3]:4, frame[0]:frame[2]:4].reshape(-1, 3)
    if frame_pixels.size == 0:
        return None
    # 图框底色 = 图框区域最常见颜色（量化到 8 级，抗 JPEG 噪声与轻微渐变）
    quantized = (frame_pixels // 8).astype(int)
    keys = quantized[:, 0] * 4096 + quantized[:, 1] * 64 + quantized[:, 2]
    values, counts = np.unique(keys, return_counts=True)
    best = int(values[int(counts.argmax())])
    background = np.array(
        [(best // 4096) * 8 + 4, ((best // 64) % 64) * 8 + 4, (best % 64) * 8 + 4], dtype=float
    )
    pixels = array[band_mask]
    ink = np.minimum(
        np.abs(pixels - background).max(axis=1),
        np.abs(pixels - 255.0).max(axis=1),
    )
    return float((ink > 12.0).mean())


def _image_flatness(image_path: str, box_px: tuple[int, int, int, int] | None = None) -> tuple[float, float] | None:
    """返回 (非白像素占比, 灰度标准差)。

    实测（14 届四a 密度图）：淡色系（如 Purples 最浅一级 #F2F0F7）会把整幅有效图面
    判成"空白"——所以判空白不能只看非白占比，还要看画面是否有层次（标准差）。
    """
    try:
        from PIL import Image  # type: ignore
        import numpy as np  # type: ignore

        with Image.open(image_path) as img:
            array = np.asarray(img.convert("RGB"))
        if box_px:
            left, top, right, bottom = box_px
            array = array[max(0, top):max(0, bottom), max(0, left):max(0, right)]
        if array.size == 0:
            return None
        gray = array.mean(axis=2)
        return float((gray < 240).mean()), float(gray.std())
    except Exception as exc:  # pragma: no cover
        logger.warning("图片量测失败: %s", exc)
        return None


def check_layout(
    aprx_path: str,
    *,
    spec: dict[str, Any] | None = None,
    image_path: str = "",
    min_font_pt: float = 7.0,
) -> dict[str, Any]:
    """核验工程版面，返回 ``{"ok": bool, "checks": [...]}``。"""
    import os

    checks: list[dict[str, Any]] = []
    target = Path(aprx_path)
    if not target.exists():
        return {"ok": False, "checks": [{"name": "aprx_exists", "ok": False, "detail": "工程文件不存在"}]}

    from arcpy import mp  # type: ignore

    project = mp.ArcGISProject(str(target))
    layouts = project.listLayouts()
    if not layouts:
        return {"ok": False, "checks": [{"name": "layout_exists", "ok": False, "detail": "工程里没有布局"}]}
    layout = layouts[0]
    elements = {str(element.name): element for element in layout.listElements()}
    boxes = {name: _box(element) for name, element in elements.items()}
    # 图片像素 ↔ 版面 mm：用版面页宽反算，不信 spec 里的 dpi（导出 dpi 与声明值常不一致）
    metrics = (
        _page_metrics(layout, image_path, spec)
        if image_path and Path(image_path).exists() else None
    )

    neatline = boxes.get("Neatline")
    frame = boxes.get("Main Map")
    if spec:
        neat_spec = spec.get("neatline") or {}
        neatline = (neat_spec.get("x", 0.0), neat_spec.get("y", 0.0), neat_spec.get("w", 0.0), neat_spec.get("h", 0.0)) if neat_spec else neatline

    # 1) 图名
    title_element = elements.get("Map Title")
    title_hidden = title_element is not None and not _element_visible(title_element)
    if title_hidden:
        # 隐藏的工程元素不是“已交付布局”：要么叠加层真画了图名（记不可评测，几何不参与），
        # 要么交付图真的没有图名（失败）。
        if _title_overlay_drawn(spec):
            checks.append({
                "name": "title_hidden", "ok": True, "unmeasured": True,
                "detail": "工程内图名 visible=false：交付图图名由叠加层绘制，元素几何不作为已交付依据",
            })
        else:
            checks.append({
                "name": "title_hidden", "ok": False,
                "detail": "工程内图名 visible=false 且交付图没有叠加层图名：交付图无图名",
            })
    if title_element is not None and neatline and not title_hidden:
        nx, ny, nw, nh = neatline
        tx, ty, tw, th = boxes.get("Map Title", (0, 0, 0, 0))
        height_pt = _cim_symbol_height(title_element)
        min_title_pt = float((spec or {}).get("title", {}).get("min_pt") or 12.0)
        checks.append(_title_size_check(height_pt, min_title_pt))
        center_title = tx + tw / 2.0
        center_page = nx + nw / 2.0
        offset = abs(center_title - center_page)
        checks.append({
            "name": "title_not_centered", "ok": offset <= max(2.0, nw * 0.02),
            "detail": f"图名中心偏离页面中心 {offset:.1f}mm",
        })
        overflow = (tw > nw + 1.0) or (th > nh * 0.25)
        checks.append({
            "name": "title_overflow", "ok": not overflow,
            "detail": f"图名框 {tw:.0f}×{th:.0f}mm，图廓 {nw:.0f}×{nh:.0f}mm",
        })

    # 2) 图例
    legend_element = elements.get("Legend")
    if legend_element is not None:
        overlay_entries = _legend_overlay_entries(spec)
        legend_hidden = not _element_visible(legend_element)
        renderer_mode = str(((spec or {}).get("renderer") or {}).get("mode") or "")
        if legend_hidden:
            if overlay_entries:
                # 工程内图例隐藏、由叠加层出图例：位置类判定仍有效（叠加层画在设计框上），
                # 但“元素可见”本身不成立 → 另记一条不可评测，不当作已交付的工程图例。
                checks.append({
                    "name": "legend_hidden", "ok": True, "unmeasured": True,
                    "detail": (f"工程内图例 visible=false：交付图图例由叠加层绘制 "
                               f"{len(overlay_entries)} 条（位置仍按设计框判定）"),
                })
            else:
                # DAIR-479 的 4a2 就是这个形状：工程内图例隐藏 + 叠加层没条目 = 交付图无图例，
                # 以前照样 8/8（``legend_covers_data`` 量出 0.02 就判“未压数据”）。
                checks.append({
                    "name": "legend_missing", "ok": False,
                    "detail": "工程内图例 visible=false 且叠加层没有图例条目：交付图没有图例",
                })
        if overlay_entries:
            # 导出图里的图例是叠加层重绘的（干净标签）；ArcGIS 自身的标签格式只作备注，不参与判定
            overlay_text = [str(item.get("label") or "") for item in overlay_entries]
            if renderer_mode == "unique":
                ok_labels, detail = _categorical_labels_detail(overlay_text)
                checks.append({"name": "legend_labels_unrounded", "ok": ok_labels, "detail": detail})
            else:
                overlay_numbers = [_snap_integer(float(value))
                                   for text in overlay_text for value in re.findall(r"-?\d+(?:\.\d+)?", text)]
                overlay_loose = [value for value in overlay_numbers
                                 if not (_is_round(value) or _near_round(value, tolerance=0.02))]
                checks.append({
                    "name": "legend_labels_unrounded", "ok": not overlay_loose,
                    "detail": (f"图例（叠加重绘）分界值整齐（{overlay_numbers[:5]}）" if overlay_numbers and not overlay_loose
                               else (f"分界值不整齐 {overlay_loose[:4]}" if overlay_loose else "图例无可解析数值（分类图例）")),
                })
        try:
            definition = legend_element.getDefinition("V3")
            labels: list[str] = []
            font_sizes: list[float] = []
            for item in getattr(definition, "items", []) or []:
                symbol = getattr(item, "labelSymbol", None)
                if symbol is not None and getattr(symbol, "height", None):
                    font_sizes.append(float(symbol.height))
                for attr in ("heading", "label", "description"):
                    text = str(getattr(item, attr, "") or "")
                    if text:
                        labels.append(text)
            # 分级渲染器的标签在渲染器上（图例项里读不到文本），这里补读，否则发现不了未取整数字
            for map_obj in project.listMaps():
                for candidate in map_obj.listLayers():
                    try:
                        renderer = candidate.symbology.renderer
                    except Exception:
                        continue
                    for brk in (getattr(renderer, "classBreaks", None) or []):
                        text = str(getattr(brk, "label", "") or "")
                        if text:
                            labels.append(text)
                    for group in (getattr(renderer, "groups", None) or []):
                        for group_item in (getattr(group, "items", None) or []):
                            text = str(getattr(group_item, "label", "") or "")
                            if text:
                                labels.append(text)
            joined = " ".join(labels)
            if overlay_entries:
                joined = ""          # 已按叠加层条目校验过，避免对 ArcGIS 原始 6 位小数标签重复判负
            if not joined and not overlay_entries:
                mode = str(((spec or {}).get("renderer") or {}).get("mode") or "")
                if mode in ("multi_layer", "single", "raster_stretch", ""):
                    checks.append({"name": "legend_labels_unrounded", "ok": True,
                                   "detail": f"渲染模式 {mode or '未声明'}：无分级标签，跳过取整检查"})
                else:
                    checks.append({"name": "legend_labels_readable", "ok": False,
                                   "detail": "读不到图例/分级标签文本，无法确认是否取整"})
            renderer_types = []
            for map_obj in project.listMaps():
                for candidate in map_obj.listLayers():
                    try:
                        renderer_types.append(type(candidate.symbology.renderer).__name__)
                    except Exception:
                        continue
            is_raster = any("RasterStretch" in name for name in renderer_types)
            # 检查的是"分界值是否整齐"，而不是小数位数（ArcGIS 会按字段精度补 6 位小数）
            numbers = [_snap_integer(float(value)) for value in re.findall(r"-?\d+(?:\.\d+)?", joined)] if joined else []
            loose = [value for value in numbers if not (_is_round(value) or _near_round(value, tolerance=0.02))]
            bad = [] if (is_raster or not numbers) else loose[:5]
            if renderer_mode == "unique" and joined:
                # 分类图例（没叠加重绘时读的是 ArcGIS 原生标签）：类名是数据值本身，
                # 只判有没有原始浮点，不判“是否整齐”
                ok_labels, detail = _categorical_labels_detail(labels)
                checks.append({"name": "legend_labels_unrounded", "ok": ok_labels, "detail": detail})
            else:
                checks.append({
                    "name": "legend_labels_unrounded", "ok": not bad,
                    "detail": ("栅格拉伸渲染：图例标注数值范围，跳过取整检查" if is_raster
                               else (f"分界值不整齐 {bad}" if bad
                                     else f"分界值均为整齐数值（{numbers[:4]}…）" if numbers
                                     else "无分级标签")),
                })
            if font_sizes:
                smallest = min(font_sizes)
                checks.append({
                    "name": "font_too_small", "ok": smallest >= min_font_pt,
                    "detail": f"图例最小字号 {smallest:.1f}pt（下限 {min_font_pt:.1f}pt）",
                    "suggest_pt": max(min_font_pt, 9.0),
                })
        except Exception as exc:
            checks.append({"name": "legend_readable", "ok": False, "detail": f"图例读取失败: {str(exc)[:80]}"})

        if metrics and frame and not (legend_hidden and not overlay_entries):
            legend_box = boxes.get("Legend", (0, 0, 0, 0))
            # 图例整个在图框外时不存在“压数据”，不量（量了只会把页边/图斑算成墨迹）
            if _boxes_overlap(legend_box, frame):
                coverage = _legend_data_coverage(image_path, metrics, legend_box, frame)
                if coverage is not None:
                    checks.append(_legend_cover_check(
                        coverage, where="图例周边 %.0fmm 内图面墨迹占比" % _LEGEND_BAND_MM,
                    ))
        # 交付图侧：工程内图例隐藏时，图例实际由叠加层画在 ``legend.overlay_box``。
        # 如果那一块里基本没有墨迹，就说明叠加层没真的画出来 → 报“图例缺失”（以前报不出来）。
        if legend_hidden and overlay_entries and metrics:
            ink_box = boxes.get("Legend", (0, 0, 0, 0))
            overlay_box = ((spec or {}).get("legend") or {}).get("overlay_box")
            if isinstance(overlay_box, (list, tuple)) and len(overlay_box) == 4:
                ink_box = tuple(float(value) for value in overlay_box)
            ink = _region_ink(image_path, metrics, ink_box)  # type: ignore[arg-type]
            if ink is not None:
                checks.append(_legend_missing_check(ink))
        if frame:
            legend_box = boxes.get("Legend", (0, 0, 0, 0))
            if not (0 <= legend_box[0] and legend_box[0] + legend_box[2] <= frame[0] + frame[2] + 1e-6):
                checks.append({"name": "legend_position_sane", "ok": True,
                               "detail": "图例位于地图框外（满覆盖数据的预期行为）"})

    # 3) 比例尺：用回读的 division × divisions 反算条长（division 单位跟随显示单位）
    scale_bar = elements.get("Scale Bar")
    if scale_bar is not None and not _element_visible(scale_bar):
        # 隐藏的比例尺在交付图上不存在：不能靠它的几何判“版面合格”（4a aprx 实测全隐藏还判通过）。
        checks.append({
            "name": "scale_bar_hidden", "ok": False,
            "detail": ("比例尺元素 visible=false：交付图没有比例尺。不放就不要建元素"
                       "（decisions 写明省略），建了就置 visible=true"),
        })
        scale_bar = None
    if scale_bar is not None:
        definition = None
        divisions = None
        division_raw = 0.0
        try:
            definition = scale_bar.getDefinition("V3")
            divisions = getattr(definition, "divisions", None)
            division_raw = float(getattr(definition, "division", 0.0) or 0.0)
        except Exception:
            pass
        map_scale = 0.0
        frame_element = elements.get("Main Map")
        if frame_element is not None:
            try:
                map_scale = float(frame_element.camera.scale)
            except Exception:
                map_scale = 0.0
        bar_mm = float(getattr(scale_bar, "elementWidth", 0.0) or 0.0)
        units_obj = getattr(definition, "units", None) if definition is not None else None
        uwkid = 0
        if isinstance(units_obj, dict):
            uwkid = int(units_obj.get("uwkid") or 0)
        elif units_obj is not None:
            try:
                uwkid = int(getattr(units_obj, "uwkid", 0) or 0)
            except (TypeError, ValueError):
                uwkid = 0
        # 9001 = 米，9036 = 千米：只有这两种能换算成地面长度
        is_km = uwkid == 9036
        unit_known = uwkid in (9001, 9036)
        division_m = _snap_integer(division_raw) * (1000.0 if is_km else 1.0)
        details: list[str] = []
        if not unit_known:
            # 实测（Pro 3.7）：比例尺 units 缺失时，ArcGIS 按 fittingStrategy=AdjustDivision
            # 从元素宽反算 division，这个值是中间量（元素宽 55mm、1:112,140 下回读 6,955,551），
            # 既不是米也不是千米，拿来判“刻度是否整数”只能判出假失败（DAIR-477）。
            checks.append({
                "name": "scale_bar_not_round", "ok": True, "unmeasured": True,
                "detail": (
                    f"比例尺单位回读缺失（units 无 uwkid，unitLabel={getattr(definition, 'unitLabel', '')!r}）："
                    f"division={division_raw:,.0f} 是 ArcGIS 按元素宽反算的中间量，不能当刻度判定；"
                    f"该维度不可评测。要给可判定的刻度，请让比例尺元素带显式单位（米/千米）"
                ),
            })
        elif map_scale > 0 and divisions and division_m > 0:
            ground_length_m = division_m * float(divisions)
            # 刻度整齐与否要看**显示单位**：千米显示下 0.55 不算整齐，1/0.5/2 才算
            ok = _is_clean_length(division_m, in_km=is_km)
            details.append(
                f"条长 {ground_length_m:,.0f} m（每格 {division_m:,.0f} m，{int(divisions)} 段，"
                f"1:{map_scale:,.0f}，元素宽 {bar_mm:.1f}mm，单位={'千米' if is_km else '米'}）"
            )
            check = {"name": "scale_bar_not_round", "ok": bool(ok), "detail": "；".join(details)}
            if not ok:
                advice = _scale_bar_advice(
                    map_scale, float(divisions), division_m, bar_mm,
                    in_km=is_km, frame_mm=float(frame[2]) if frame else 0.0,
                )
                note = advice.pop("advice", "")
                if note:
                    check["detail"] += "；" + note
                check.update(advice)
            checks.append(check)
        else:
            checks.append({"name": "scale_bar_not_round", "ok": True,
                           "detail": "比例尺参数不足，跳过（缺地图比例尺或 division 回读）"})

    # 3.5) 图例必须在图框内（与图框线留边距），不能压图框
    spec_legend = (spec or {}).get("legend") or {}
    if elements.get("Legend") is not None and frame and not spec_legend.get("outside"):
        lx, ly, lw, lh = boxes.get("Legend", (0, 0, 0, 0))
        fx, fy, fw, fh = frame
        margin = float(spec_legend.get("frame_margin_mm") or 3.0)
        problems = []
        if lx < fx + margin - 0.6:
            problems.append(f"左越界 {fx + margin - lx:.1f}mm")
        if ly < fy + margin - 0.6:
            problems.append(f"下越界 {fy + margin - ly:.1f}mm")
        if lx + lw > fx + fw - margin + 0.6:
            problems.append(f"右越界 {lx + lw - (fx + fw - margin):.1f}mm")
        if ly + lh > fy + fh - margin + 0.6:
            problems.append(f"上越界 {ly + lh - (fy + fh - margin):.1f}mm")
        # 完全在图框内（留边距）
        fully_inside = (
            lx >= fx + margin - 0.6 and ly >= fy + margin - 0.6
            and lx + lw <= fx + fw - margin + 0.6 and ly + lh <= fy + fh - margin + 0.6
        )
        # 与图框边界相交（压线）——这才是真正要报的版面缺陷
        crosses_frame_edge = not (
            lx + lw <= fx + 0.6 or lx >= fx + fw - 0.6
            or ly + lh <= fy + 0.6 or ly >= fy + fh - 0.6
        )
        if fully_inside:
            checks.append({
                "name": "legend_outside_frame", "ok": True,
                "detail": "图例完全在图框内（留 %.1fmm 边距）" % margin,
            })
        elif not crosses_frame_edge:
            checks.append({
                "name": "legend_outside_frame", "ok": True,
                "detail": "图例整体在地图框外（设计选择：图面较密时避免压数据）；是否越出版面由 element_outside_neatline 判定",
            })
        else:
            checks.append({
                "name": "legend_outside_frame", "ok": False,
                "detail": "图例与图框压线（半进半出）：" + "、".join(problems) if problems else "图例与图框压线",
            })

    # 3.8) 单层边框：只看图（ArcGIS 保存时会重新套用地图框样式，CIM 里的 borderSymbol 不可作为判据）
    if metrics and frame and neatline:
        try:
            from PIL import Image  # type: ignore
            import numpy as np  # type: ignore

            with Image.open(image_path) as img:
                gray = np.asarray(img.convert("L"))
            mm2px, _page_w, page_h = metrics
            fx, fy, fw, fh = frame
            nx, ny, nw, nh = neatline
            top = int((page_h - (fy + fh)) * mm2px)
            bottom = int((page_h - fy) * mm2px)
            left = int(fx * mm2px)
            right = int((fx + fw) * mm2px)

            def dark_ratio(values) -> float:
                return float((values < 140).mean()) if len(values) else 0.0

            # 新架构：地图框 = 外框（唯一一层）。判据 = 外层有线 + 内侧没有第二条线
            outer_left = dark_ratio(gray[:, int(nx * mm2px)])
            outer_right = dark_ratio(gray[:, min(int((nx + nw) * mm2px), gray.shape[1] - 1)])
            outer_top = dark_ratio(gray[min(int((page_h - (ny + nh)) * mm2px), gray.shape[0] - 1), :])
            outer_ok = max(outer_left, outer_right, outer_top) >= 0.5
            inset = 8.0
            inner_left = dark_ratio(gray[max(0, top):bottom, int((nx + inset) * mm2px)])
            inner_right = dark_ratio(gray[max(0, top):bottom,
                                         min(int((nx + nw - inset) * mm2px), gray.shape[1] - 1)])
            inner_bottom = dark_ratio(gray[min(int((page_h - (ny + inset)) * mm2px), gray.shape[0] - 1), left:right])
            inner_lines = {k: round(v, 2) for k, v in
                           {"内左": inner_left, "内右": inner_right, "内下": inner_bottom}.items() if v > 0.35}
            checks.append({
                "name": "double_border", "ok": outer_ok and not inner_lines,
                "detail": ("仅外层一层边框（内侧无第二条线）" if outer_ok and not inner_lines
                           else (f"内侧仍有长直线 {inner_lines}（两层边框）" if inner_lines else "找不到外层边框")),
            })
        except Exception as exc:
            checks.append({"name": "double_border", "ok": True, "detail": f"图片判据不可用，跳过（{str(exc)[:50]}）"})

    # 4) 元素相互压盖 / 越出图廓
    def _drawn(name: str) -> bool:
        """元素在交付图上是否真的占位置：可见，或由叠加层代画（隐藏但叠加层画了）。"""
        element = elements.get(name)
        if element is None:
            return False
        if _element_visible(element):
            return True
        if name == "Legend":
            return bool(_legend_overlay_entries(spec))
        if name == "Map Title":
            return _title_overlay_drawn(spec)
        return False

    named = {k: v for k, v in boxes.items()
             if k in ("Legend", "Scale Bar", "North Arrow", "Map Title") and _drawn(k)}
    overlaps = []
    keys = list(named)
    for i in range(len(keys)):
        for j in range(i + 1, len(keys)):
            if _boxes_overlap(named[keys[i]], named[keys[j]]):
                overlaps.append(f"{keys[i]}×{keys[j]}")
    checks.append({"name": "elements_overlap", "ok": not overlaps, "detail": "、".join(overlaps) or "四要素互不压盖"})
    # 越界判定：没有 Neatline 元素（spec 也没给）时退回**页面**边界——
    # 以前只在存在 neatline 时才查，4a 的 Legend 框落在 y=-66..10mm（页面 297mm 高）也没人管。
    page_rect = None
    try:
        factor = _UNIT_MM.get(str(getattr(layout, "pageUnits", "") or "").upper(), 1.0)
        page_w = float(getattr(layout, "pageWidth", 0.0) or 0.0) * factor
        page_h = float(getattr(layout, "pageHeight", 0.0) or 0.0) * factor
        if page_w > 0 and page_h > 0:
            page_rect = (0.0, 0.0, page_w, page_h)
    except (TypeError, ValueError):
        page_rect = None
    bounds = neatline or page_rect
    if bounds:
        nx, ny, nw, nh = bounds
        strays = [k for k, (x, y, w, h) in boxes.items()
                  if _drawn(k) and (x < nx - 0.6 or y < ny - 0.6
                                    or x + w > nx + nw + 0.6 or y + h > ny + nh + 0.6)]
        checks.append({"name": "element_outside_neatline", "ok": not strays,
                       "detail": "、".join(strays[:4]) or "所有元素都在图廓内"})

    # 5) 地图框是否真画上数据
    if metrics and frame:
        stats = _image_flatness(image_path, _px_rect(frame, metrics))
        if stats is not None:
            density, spread = stats
            blank = density < 0.15 and spread < 3.0
            checks.append({"name": "map_frame_blank", "ok": not blank,
                           "detail": f"地图框内非白像素占比 {density:.2f}、灰度标准差 {spread:.1f}"
                                     f"（两者都低才算接近空白）"})

    ok_all = all(bool(check.get("ok")) for check in checks)
    return {"ok": ok_all, "checks": checks, "aprx": str(target)}


def summarize(result: dict[str, Any], limit: int = 6) -> str:
    failed = [c for c in (result.get("checks") or []) if not c.get("ok")]
    if not failed:
        return "版面体检全部通过"
    parts = [f"{c['name']}: {c.get('detail', '')}" for c in failed[:limit]]
    return "版面体检未通过 → " + "；".join(parts)


__all__ = ["check_layout", "summarize"]