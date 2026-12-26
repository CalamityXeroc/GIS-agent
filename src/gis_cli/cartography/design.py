# -*- coding: utf-8 -*-
"""制图设计规则引擎：``facts`` + ``intent`` → ``LayoutSpec``。

职责分工：
- 本模块做**决策**（纸张/朝向、图名格式与位置、图例要不要/放哪/多大、比例尺样式与整数刻度、
  指北针样式、配色、标注开关），并给出**每个决定的理由**（decisions）；
- :mod:`render` 只负责把 spec 落到 ArcGIS，不含任何判断；
- 纯 Python（不 import arcpy），因此可以用假 facts 做矩阵单测。

设计原则（来自用户参考图与制图惯例）：
1. 数据长宽比决定纸张朝向；近方形数据用竖版（图例/图名需要纵向空间）。
2. 图名顶部居中、字号按"一行放得下"反算并夹在 min/max 之间；太长则分两行。
3. 图例位置由**九宫格占用度**决定（放最空的角，避免压住数据）；数据满覆盖时移到图框外，
   但保证地图主体仍可见（用户要求：能看见图即可）。
4. 比例尺刻度必须是整数（1/2/4×10^k），单位随长度自动在「米/千米」间切换。
5. 图例是否加标题、是否放图例，遵循图种惯例：单一符号不放图例；多图层符号清单不加标题。
"""

from __future__ import annotations

import copy
import logging
import math
from typing import Any, Sequence

from . import facts as facts_mod
from .profiles import DEFAULT_PROFILE_NAME, load_profile

logger = logging.getLogger(__name__)

#: 纸张（竖版基准尺寸，mm）
PAPERS: dict[str, tuple[float, float]] = {"A4": (210.0, 297.0), "A3": (297.0, 420.0), "16:9": (338.0, 190.0)}

_SEMANTIC_LABELS: dict[int, list[str]] = {
    2: ["低", "高"],
    3: ["低", "中", "高"],
    4: ["低", "较低", "较高", "高"],
    5: ["少", "较少", "中", "较多", "多"],
    6: ["很少", "少", "较少", "较多", "多", "很多"],
    7: ["很低", "低", "较低", "中", "较高", "高", "很高"],
}

_MM_PER_PT = 25.4 / 72.0


# --------------------------------------------------------------------- intent

def normalize_intent(intent: dict[str, Any] | None) -> dict[str, Any]:
    """规整意图参数（缺省即自动）。

    注意：这里必须**保留调用方传入的自定义键**（如 ``class_bounds`` 统一分级、
    ``category_names`` 类别显示名）——以前是白名单重建，会把这类键静默丢掉，
    导致“传了参数却看不出效果”（实测：category_names 没进图例、class_bounds 不生效）。
    """
    data = dict(intent or {})
    normalized = dict(data)
    normalized.update(
        {
            "theme": str(data.get("theme", "") or "").strip(),
            "purpose": str(data.get("purpose", "分布") or "分布").strip(),
            "medium": str(data.get("medium", "") or "").strip(),          # print_A4 / screen_16_9 / ""（自动）
            "orientation": str(data.get("orientation", "auto") or "auto").strip(),
            "legend_labels": str(data.get("legend_labels", "") or "").strip(),  # range / semantic / both
            "style_profile": str(data.get("style_profile", "") or "").strip(),
            "title": str(data.get("title", "") or "").strip(),
            "subtitle": str(data.get("subtitle", "") or "").strip(),
            "region": str(data.get("region", "") or "").strip(),
            "scale": str(data.get("scale", "") or "").strip(),
            "map_kind": str(data.get("map_kind", "") or "").strip(),
            "classification": str(data.get("classification", "") or "").strip(),
            "field": str(data.get("field", "") or "").strip(),
            "legend_title": str(data.get("legend_title", "") or "").strip(),
            "color_ramp": str(data.get("color_ramp", "") or "").strip(),
            "category_colors": str(data.get("category_colors", "") or "").strip(),
            "category_names": str(data.get("category_names", "") or "").strip(),
            "class_bounds": data.get("class_bounds") or data.get("explicit_bounds") or "",
            "category_order": list(data.get("category_order") or []),
            "overrides": dict(data.get("overrides") or {}),
            "note": str(data.get("note", "") or "").strip(),
            "series_id": str(data.get("series_id", "") or "").strip(),
            "data_nature": str(data.get("data_nature", "") or "").strip(),
            "diverging_center": data.get("diverging_center", None),
            "legend_precision": data.get("legend_precision", None),
            "graticule": data.get("graticule", None),
            "inset": data.get("inset", None),
            "publication": bool(data.get("publication", False)),
            "approval_number": str(data.get("approval_number", "") or "").strip(),
            "label_field": str(data.get("label_field", "") or "").strip(),
            "labels_top_k": data.get("labels_top_k", None),
            "labels_repel": data.get("labels_repel", None),
        }
    )
    return normalized


# ------------------------------------------------------------------ 长度取整

def nice_length(value: float, *, mantissas: tuple[float, ...] = (1.0, 2.0, 4.0, 5.0)) -> float:
    """把长度吸附到 m×10^k（m∈{1,2,4,5}，含向上跨一档的 10×10^k），用于比例尺整数刻度。"""
    if value <= 0:
        return 0.0
    exponent = math.floor(math.log10(value))
    base = 10.0 ** exponent
    candidates = [mantissa * base for mantissa in mantissas]
    candidates.append(10.0 * base)  # 跨档：5000 与 10000 之间要能选到 10000
    best = min(candidates, key=lambda candidate: abs(value - candidate))
    return float(round(best, 6))


def nice_division(length_m: float) -> tuple[int, float]:
    """给定比例尺总长，选一个能让"每格刻度"也是整数的分割方式。"""
    for divisions in (4, 5, 3, 2):
        division = length_m / divisions
        snapped = nice_length(division, mantissas=(1.0, 2.0, 2.5, 5.0))
        if abs(snapped - division) <= division * 0.02 + 1e-9:
            return divisions, float(division)
    divisions = 4
    return divisions, float(length_m / divisions)


def format_class_labels(bounds: list[tuple[float, float]], mode: str = "semantic") -> list[str]:
    """把分级区间变成图例标签：语义化 / 取整区间 / 两者结合。

    ``bounds`` 为 ``[(下界, 上界), ...]``（由实际分级断点得到）。
    """
    mode = (mode or "semantic").lower()
    count = len(bounds)
    words = _SEMANTIC_LABELS.get(count) or _SEMANTIC_LABELS.get(
        min(_SEMANTIC_LABELS), ["低", "高"]
    )
    labels: list[str] = []
    for index, (low, high) in enumerate(bounds):
        word = words[min(index, len(words) - 1)] if index < len(words) else f"第{index + 1}级"
        rng = f"{_round_num(low)} – {_round_num(high)}"
        if mode == "range":
            labels.append(rng)
        elif mode == "both":
            labels.append(f"{word}（{rng}）")
        else:
            labels.append(word)
    return labels


def _round_num(value: float) -> str:
    """数值取整到 3 位有效数字，去掉多余小数（避免 11516.196000 这类噪声）。"""
    try:
        number = float(value)
    except (TypeError, ValueError):
        return str(value)
    if number == 0:
        return "0"
    magnitude = math.floor(math.log10(abs(number)))
    if magnitude >= 4:
        return f"{round(number / 1000.0):g} 千" if False else f"{int(round(number)):,}"
    digits = max(0, 2 - magnitude)
    text = f"{round(number, digits):.{digits}f}"
    return text.rstrip("0").rstrip(".") if "." in text else text


# ------------------------------------------------------------------- 主入口

def design_layout(
    facts: dict[str, Any],
    intent: dict[str, Any] | None = None,
    *,
    profile: dict[str, Any] | None = None,
    hints: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """产出布局规格（LayoutSpec）。

    Args:
        facts: :func:`facts.collect_map_facts` 的结果（或等价结构的假数据）
        intent: 语义意图（主题/用途/介质/朝向/图例标签…）
        profile: 风格档位（缺省按 intent.style_profile 加载）
        hints: 版面修复提示（由 :func:`suggest_fixes` 产出：强制朝向/图例角位/比例尺长度…）
    """
    intent = normalize_intent(intent)
    profile = profile or load_profile(intent.get("style_profile"))
    hints = dict(hints or {})
    decisions: list[dict[str, Any]] = []

    renderer = _plan_renderer(facts, intent, profile, decisions, hints=hints)
    title_text = str(hints.get("title_text") or intent.get("title") or _compose_title(intent, facts, renderer))
    page = _choose_page(facts, intent, profile, renderer, title_text, decisions, hints)
    extent = facts.get("extent") or {}
    occupancy = facts.get("corner_usage") or {}

    overrides = dict(intent.get("overrides") or {})
    legend_needed, legend_reason = _legend_needed(facts, intent, renderer)
    # 图例开关必须在**排版之前**定下来：needed=False 时求解器不算图例框（x/y/w/h 全 0），
    # 等 spec 算完再 override 打开就会拿 0×0 矩形造多边形（DAIR-480）。
    legend_needed, legend_reason = _consume_legend_overrides(legend_needed, legend_reason, overrides)
    legend = _plan_legend(facts, intent, profile, renderer, legend_needed, legend_reason, occupancy, hints, decisions)

    subtitle_text = str(hints.get("subtitle") or intent.get("subtitle") or "").strip()
    primary_crs = ((facts.get("primary") or {}).get("crs") or {})
    graticule_wanted = intent.get("graticule")
    if hints.get("graticule") is not None:
        graticule_wanted = bool(hints.get("graticule"))
    if graticule_wanted is None:
        has_crs = bool(
            primary_crs
            and any(primary_crs.get(k) for k in ("wkid", "epsg", "proj4", "wkt", "name", "is_projected", "is_geographic"))
        )
        graticule_wanted = has_crs
    graticule_for_geom = (
        _as_bool(overrides["graticule.enabled"]) if "graticule.enabled" in overrides else bool(graticule_wanted)
    )
    geometry = _solve_geometry(
        page,
        profile,
        title_text,
        legend,
        occupancy,
        decisions,
        hints,
        subtitle_text=subtitle_text,
        graticule_enabled=graticule_for_geom,
    )
    title_box = _plan_title(title_text, page, geometry, profile, decisions, hints)

    scale_bar = _plan_scale_bar(geometry, extent, profile, intent, decisions, hints, facts)
    if hints.get("scale_bar_element_width_mm"):
        scale_bar["element_width_mm"] = float(hints["scale_bar_element_width_mm"])
    north_arrow = _plan_north_arrow(geometry, facts, profile, intent, decisions, hints)
    labels = _plan_labels(facts, profile, decisions, intent=intent, hints=hints)
    if not graticule_wanted and intent.get("graticule") is None and hints.get("graticule") is None:
        graticule_wanted = abs(float(north_arrow.get("convergence_deg") or 0.0)) > 1.5
    inset_cfg = hints.get("inset") or intent.get("inset") or None

    spec: dict[str, Any] = {
        "profile": profile.get("name", DEFAULT_PROFILE_NAME),
        "intent": intent,
        "page": page,
        "neatline": geometry["neatline"],
        "title": {**title_box, "text": title_text, **({"subtitle": subtitle_text} if subtitle_text else {})},
        "map_frame": geometry["map_frame"],
        "legend": {**legend, **geometry["legend_box"]},
        "scale_bar": {**scale_bar, **{**geometry["scale_bar_box"],
                                        "visible": bool(scale_bar.get("visible", True))}},
        "north_arrow": {**north_arrow, **geometry["north_arrow_box"]},
        "renderer": renderer,
        "labels": labels,
        # 叠加层元素（迁移图的箭头/年份标注）：数据坐标，渲染后按实测地图框范围换算像素
        "overlay": dict(intent.get("overlay") or {}),
        "extent": {"padding": float(profile.get("extent_padding", 0.08)), "data": extent},
        "dpi": int(hints.get("dpi") or intent.get("dpi") or profile.get("dpi", 250)),
        "title_style": str(intent.get("title_style") or "overlay"),
        "crs": dict(primary_crs),
        "crs_epsg": primary_crs.get("wkid") or primary_crs.get("epsg"),
        "series_id": str(hints.get("series_id") or intent.get("series_id") or ""),
        "graticule": {"enabled": bool(graticule_wanted)},
        "graticule_present": bool(graticule_wanted),
        "inset": dict(inset_cfg) if isinstance(inset_cfg, dict) else inset_cfg,
        "publication": bool(intent.get("publication", False)),
        "approval_number": str(intent.get("approval_number") or ""),
        "note": str(intent.get("note") or ""),
        "decisions": decisions,
    }
    spec["design_note"] = _design_note(spec)
    return _apply_overrides(spec, overrides)


# ------------------------------------------------------------------ 纸张朝向

def _choose_page(
    facts: dict[str, Any],
    intent: dict[str, Any],
    profile: dict[str, Any],
    renderer: dict[str, Any],
    title_text: str,
    decisions: list[dict[str, Any]],
    hints: dict[str, Any],
) -> dict[str, Any]:
    aspect = float(facts.get("aspect") or 1.0)
    medium = intent.get("medium") or profile.get("medium", "print")
    want = str(hints.get("orientation") or intent.get("orientation") or profile.get("prefer_orientation") or "auto")
    candidates = _page_candidates(profile, medium)
    # 介质里点名了纸型就不再让"更小纸"规则插手（尊重用户/Agent 的明确选择）
    explicit_medium = str(intent.get("medium") or "").strip()
    if explicit_medium:
        for token in ("16:9", "A4", "A3"):
            if token in explicit_medium:
                filtered = [c for c in candidates if c["paper"] == token]
                candidates = filtered or candidates
                break
    if hints.get("paper"):
        candidates = [c for c in candidates if c["paper"] == hints["paper"]] or candidates
    if want in ("portrait", "landscape"):
        filtered = [c for c in candidates if c["orientation"] == want]
        candidates = filtered or candidates

    legend_box = _estimate_legend_size(renderer, profile, intent)
    rows = max(1, int(renderer.get("class_count") or 1))
    is_screen = str(profile.get("medium")) == "screen" or "screen" in str(medium)
    scored: list[tuple[float, dict[str, Any], str]] = []
    for page in candidates:
        neat = _neatline_box(page, profile)
        title_band = _title_band_height(title_text, page, profile)
        content = {
            "x": neat["x"] + profile.get("inner_margin_mm", 6.0),
            "y": neat["y"] + profile.get("inner_margin_mm", 6.0),
            "w": neat["w"] - 2 * profile.get("inner_margin_mm", 6.0),
            "h": neat["h"] - title_band - 2 * profile.get("inner_margin_mm", 6.0),
        }
        outside = bool(hints.get("legend_outside")) or (
            not hints.get("legend_outside") and _legend_outside_recommended(facts, profile, legend_box)
        )
        map_w = content["w"] - (legend_box[0] + 4.0 if outside else 0.0)
        map_box_aspect = map_w / max(content["h"], 1.0)
        fit = -abs(math.log(max(map_box_aspect, 1e-6) / max(aspect, 1e-6)))
        room = map_w * content["h"] - (0 if outside else legend_box[0] * legend_box[1])
        room_score = min(1.0, max(0.0, room / max(content["w"] * content["h"], 1.0)))
        score = fit * 2.0 + room_score * 0.5
        if is_screen and page["paper"] == "16:9":
            score += 0.6            # 屏幕汇报默认宽屏
        if renderer.get("mode") == "multi_layer" and page["orientation"] == "landscape":
            score += 0.1
        why = (
            f"数据长宽比 {aspect:.2f}，{page['paper']} {page['orientation']} 下地图框长宽比 "
            f"{map_box_aspect:.2f} 匹配最好（评分 {score:.2f}）"
        )
        scored.append((score, page, why))

    scored.sort(key=lambda item: -item[0])
    best_score, page, best_why = scored[0]
    # 制图惯例：能装下就用小纸（大纸会把字号相对拉小、也浪费纸）；
    # 同样能装下时优先档位里排在前面的纸张。
    preferred = [str(p) for p in (profile.get("preferred_papers") or [])]
    tolerance = 0.15
    allow_tiebreak = not explicit_medium
    for score, candidate, _why in (scored[1:] if allow_tiebreak else []):
        if best_score - score > tolerance:
            continue
        smaller = candidate["width_mm"] * candidate["height_mm"] < page["width_mm"] * page["height_mm"]
        better_order = (
            preferred.index(candidate["paper"]) < preferred.index(page["paper"])
            if (candidate["paper"] in preferred and page["paper"] in preferred)
            else False
        )
        if smaller or better_order:
            previous = f"{page['paper']} {page['orientation']}"
            page, best_why = candidate, (
                f"数据长宽比 {aspect:.2f}；{candidate['paper']} {candidate['orientation']} 与 {previous} "
                f"用地面积/匹配度接近，按惯例优先更小或更靠前的纸型"
            )
    decisions.append({"key": "page", "value": f"{page['paper']} {page['orientation']}",
                      "why": best_why or "唯一候选", "source": "rule"})
    if rows > 6 and page["orientation"] == "portrait":
        decisions.append({"key": "legend_rows", "value": rows,
                          "why": "图例条目较多，竖版仍有纵向空间；如过挤可切换 screen_report 档", "source": "rule"})
    return page


def _page_candidates(profile: dict[str, Any], medium: str) -> list[dict[str, Any]]:
    papers = list(profile.get("preferred_papers") or ["A4"])
    if medium in ("screen", "screen_16_9") and "16:9" not in papers:
        papers.append("16:9")
    out: list[dict[str, Any]] = []
    for paper in papers:
        if paper not in PAPERS:
            continue
        width, height = PAPERS[paper]
        if paper == "16:9":
            out.append({"paper": paper, "orientation": "landscape", "width_mm": width, "height_mm": height})
            continue
        out.append({"paper": paper, "orientation": "portrait", "width_mm": min(width, height),
                    "height_mm": max(width, height)})
        out.append({"paper": paper, "orientation": "landscape", "width_mm": max(width, height),
                    "height_mm": min(width, height)})
    if medium in ("print_A4",):
        out = [p for p in out if p["paper"] == "A4"] or out
    if medium in ("print_A3",):
        out = [p for p in out if p["paper"] == "A3"] or out
    return out


def _neatline_box(page: dict[str, Any], profile: dict[str, Any]) -> dict[str, float]:
    margin = float(profile.get("outer_margin_mm", 4.0))
    return {
        "x": margin,
        "y": margin,
        "w": page["width_mm"] - 2 * margin,
        "h": page["height_mm"] - 2 * margin,
        "line_width": 0.5,
    }


def _title_band_height(title_text: str, page: dict[str, Any], profile: dict[str, Any], *, subtitle_text: str = "") -> float:
    cfg = profile.get("title", {})
    pt = _title_font_pt(title_text, page, profile)
    lines = _title_lines(title_text, page, profile, pt)
    factor = float(cfg.get("two_line_factor", 1.25)) if lines > 1 else 1.0
    sub_h = 8.5 if str(subtitle_text or "").strip() else 0.0
    return pt * _MM_PER_PT * factor + float(cfg.get("band_gap_mm", 3.0)) * 2 + sub_h


def _title_box_width(page: dict[str, Any], profile: dict[str, Any]) -> float:
    neat = _neatline_box(page, profile)
    return neat["w"] - 2 * max(2.0, float(profile.get("inner_margin_mm", 6.0)) * 0.5)


def _title_font_pt(text: str, page: dict[str, Any], profile: dict[str, Any], *, chars: int | None = None) -> float:
    cfg = profile.get("title", {})
    length = max(1, chars if chars is not None else len(text))
    available_mm = _title_box_width(page, profile)
    per_char_mm = available_mm / length * 0.92
    pt = per_char_mm / _MM_PER_PT
    return float(min(max(pt, float(cfg.get("min_pt", 12.0))), float(cfg.get("max_pt", 20.0))))


def _title_lines(text: str, page: dict[str, Any], profile: dict[str, Any], pt: float) -> int:
    cfg = profile.get("title", {})
    limit = int(cfg.get("max_chars_per_line", 22))
    if len(text) <= limit:
        return 1
    # 一行放不下：先看缩到 min_pt 能否放下，否则分两行
    min_pt = float(cfg.get("min_pt", 12.0))
    width_mm = len(text) * min_pt * _MM_PER_PT / 0.92
    if width_mm <= _title_box_width(page, profile) and len(text) <= limit * 1.2:
        return 1
    return 2 if len(text) <= limit * 2 else 3


def _plan_title(
    text: str,
    page: dict[str, Any],
    geometry: dict[str, Any],
    profile: dict[str, Any],
    decisions: list[dict[str, Any]],
    hints: dict[str, Any],
) -> dict[str, Any]:
    cfg = profile.get("title", {})
    neat = geometry["neatline"]
    pt = float(hints.get("title_pt") or _title_font_pt(text, page, profile))
    lines = int(hints.get("title_lines") or _title_lines(text, page, profile, pt))
    row_mm = pt * _MM_PER_PT * (float(cfg.get("two_line_factor", 1.25)) if lines > 1 else 1.0)
    height = row_mm * lines
    gap = float(cfg.get("band_gap_mm", 3.0))
    box = {
        "x": neat["x"] + float(profile.get("inner_margin_mm", 6.0)) * 0.5,
        "y": neat["y"] + neat["h"] - gap - height,
        "w": neat["w"] - float(profile.get("inner_margin_mm", 6.0)),
        "h": height,
    }
    decisions.append({
        "key": "title",
        "value": f"{text}｜{pt:.1f}pt×{lines}行，顶部居中",
        "why": f"按可用宽度 {box['w']:.0f}mm 与 {len(text)} 字反算字号并夹在 "
               f"{cfg.get('min_pt', 12)}–{cfg.get('max_pt', 20)}pt 之间（参考图惯例：图名居中最醒目）",
        "source": "rule",
    })
    return {
        "font": cfg.get("font", "宋体"),
        "height_pt": round(pt, 2),
        "bold": bool(cfg.get("bold", True)),
        "lines": lines,
        "align": "center",
        "box": box,
    }


# ------------------------------------------------------------------- 标题文本

def _compose_title(intent: dict[str, Any], facts: dict[str, Any], renderer: dict[str, Any]) -> str:
    """``{区域}{尺度}{主题}{图种}``——缺哪段就略过，并去重（主题里已含尺度/图种时不重复拼接）。"""
    region = intent.get("region") or ""
    scale = intent.get("scale") or ""
    theme = intent.get("theme") or (renderer.get("field") or "专题")
    kind = intent.get("map_kind") or _default_map_kind(renderer)
    if scale and (theme.startswith(scale) or scale in theme):
        scale = ""
    if kind:
        core = kind.rstrip("图")
        if theme.endswith("图"):
            kind = ""
        elif core and core in theme:
            kind = "图"          # 主题已含“类型/分布”，只补一个“图”字
    return f"{region}{scale}{theme}{kind}".strip()


def _default_map_kind(renderer: dict[str, Any]) -> str:
    mode = renderer.get("mode")
    if mode in ("graduated", "unique", "multi_layer", "raster_stretch"):
        return "分布图"
    return "示意图"


# ---------------------------------------------------------------------- 渲染器

def _plan_renderer(
    facts: dict[str, Any],
    intent: dict[str, Any],
    profile: dict[str, Any],
    decisions: list[dict[str, Any]],
    *,
    hints: dict[str, Any] | None = None,
) -> dict[str, Any]:
    hints = dict(hints or {})
    layers = [l for l in (facts.get("layers") or []) if l.get("exists")]
    explicit = str(intent.get("mode") or "").strip()
    facts_mode = str(facts.get("render_mode") or "").strip()
    primary_is_raster = bool((facts.get("primary") or {}).get("is_raster"))
    field = intent.get("field") or ""
    profile_stats = facts_mod.field_profile(facts, field) if field else {}
    if not field:
        for layer in layers:
            stats = layer.get("field_stats") or {}
            if stats:
                field = next(iter(stats))
                profile_stats = stats[field]
                break

    continuous = bool(profile_stats.get("max") is not None and not profile_stats.get("values_top"))
    class_count = int(hints.get("class_count") or intent.get("class_count") or 5)
    method = "DefinedInterval"
    interval = None
    diverging_center = hints.get("diverging_center")
    if diverging_center is None:
        diverging_center = intent.get("diverging_center")
    if continuous:
        skew = float(profile_stats.get("skew") or 0.0)
        highest = float(profile_stats.get("max") or 0.0)
        lowest = float(profile_stats.get("min") or 0.0)
        want_method = str(hints.get("classification_method") or intent.get("classification") or "").strip().lower()
        method_aliases = {
            "quantile": "Quantile",
            "natural": "NaturalBreaks",
            "naturalbreaks": "NaturalBreaks",
            "fisher_jenks": "FisherJenks",
            "fisherjenks": "FisherJenks",
            "jenks": "FisherJenks",
            "head_tail": "HeadTailBreaks",
            "headtail": "HeadTailBreaks",
            "head_tail_breaks": "HeadTailBreaks",
            "diverging": "DivergingZeroCentered",
            "diverging_zero_centered": "DivergingZeroCentered",
            "interval": "DefinedInterval",
        }
        if want_method in method_aliases:
            method = method_aliases[want_method]
        elif diverging_center is not None and lowest < float(diverging_center) < highest:
            method = "DivergingZeroCentered"
        elif skew > 0.45:
            method = "Quantile"
        if method == "DefinedInterval":
            # 整数等间距：分界值整齐，图例数值不会出现 903.483788 这种噪声
            span = max(highest - lowest, 1e-9)
            interval = nice_length(max(span / max(class_count, 1), 1e-9), mantissas=(1.0, 2.0, 2.5, 5.0))
            if interval and interval > 0:
                class_count = max(2, min(9, int(round(span / interval)) or class_count))
        decisions.append({
            "key": "classification",
            "value": {
                "DefinedInterval": "等间距（整数分界）",
                "Quantile": "分位数",
                "NaturalBreaks": "自然断点",
                "FisherJenks": "Fisher-Jenks 最优自然断点",
                "HeadTailBreaks": "Head-Tail Breaks 重尾分级",
                "DivergingZeroCentered": "零点居中发散分级",
            }.get(method, method),
            "why": (f"数据偏斜 {skew:.2f}；等间距分界值取整数（间隔 {interval:g}），图例数值更规范"
                    if method == "DefinedInterval" else f"数据偏斜 {skew:.2f}"),
            "source": "rule",
        })
    if primary_is_raster and not explicit:
        mode = "raster_stretch"
    elif explicit:
        mode = explicit
    elif facts_mode in ("single", "multi_layer"):
        mode = facts_mode
    elif profile_stats.get("values_top"):
        mode = "unique"
    elif continuous:
        mode = "graduated"
    else:
        mode = facts_mode or "single"
    if mode == "unique" and profile_stats.get("values_top"):
        class_count = min(8, max(2, int(profile_stats.get("unique_count") or 2)))

    theme_text = " ".join([intent.get("theme", ""), field, intent.get("note", "")])
    ramp = str(hints.get("color_ramp") or intent.get("color_ramp") or _pick_ramp(theme_text, profile))
    if method == "DivergingZeroCentered" and not intent.get("color_ramp") and not hints.get("color_ramp"):
        ramp = "RdBu"
    colors = profile.get("colors", {}) if profile else {}
    palette = list(colors.get("categorical") or [])
    category_colors = intent.get("category_colors") or _auto_category_colors(profile_stats, palette)
    # 显式分级（统一图例）：多期/多图要能直接对比，必须用同一组分级上界。
    # DefinedInterval 每张图从各自最小值起算，做不到跨图统一。
    explicit_bounds = _parse_class_bounds(
        hints.get("colorbar_bounds") or intent.get("class_bounds") or intent.get("explicit_bounds")
    )
    if explicit_bounds:
        # 语义：给定的是**分级边界**（n 个边界 → n-1 级）。这样 "0,50,100" 读起来自然，
        # 也避免出现“首级区间倒置”（若把边界当上界，第一级会变成 数据最小值–第一个边界 ✗）。
        class_count = max(1, len(explicit_bounds) - 1)
        method = "Manual"
        interval = None
        decisions.append({
            "key": "explicit_bounds",
            "value": explicit_bounds,
            "why": f"指定 {class_count} 级显式分级（多图共用同一图例才能横向对比）",
            "source": "intent",
        })
    labels_mode = intent.get("legend_labels") or (profile.get("legend", {}) or {}).get("labels_mode", "semantic")
    resolved_mode = "unique" if mode == "unique" else ("graduated" if continuous and not primary_is_raster else mode)
    if primary_is_raster:
        resolved_mode = "raster_stretch"
    if resolved_mode == "unique":
        labels_mode = "value"  # 分类图例直接用类别名，不用语义词/区间
    elif resolved_mode == "raster_stretch":
        labels_mode = "range"

    data_nature = str(intent.get("data_nature") or "").strip().upper()
    if not data_nature:
        if resolved_mode == "unique":
            data_nature = "CATEGORICAL"
        elif method == "DivergingZeroCentered" or diverging_center is not None:
            data_nature = "DIVERGING"
        else:
            data_nature = "CONTINUOUS"

    if resolved_mode == "graduated" and ramp:
        decisions.append({"key": "color_ramp", "value": ramp,
                          "why": f"按主题关键词选择连续色带（主题：{theme_text.strip() or '未指定'}）", "source": "rule"})
    renderer_out: dict[str, Any] = {
        "mode": resolved_mode,
        "field": field,
        "continuous": continuous,
        "data_nature": data_nature,
        "class_count": class_count,
        "classification_method": method,
        "interval_size": interval,
        "explicit_bounds": explicit_bounds,
        "color_ramp": ramp,
        "cmap_name": ramp,
        "cmap_type": (
            "qualitative" if data_nature == "CATEGORICAL"
            else ("diverging" if data_nature == "DIVERGING" else "sequential")
        ),
        "category_colors": category_colors,
        "category_names": intent.get("category_names") or "",
        "category_order": list(intent.get("category_order") or []),
        "labels_mode": labels_mode,
        "nodata_color": colors.get("nodata_color", "#E8E8E8"),
        "field_stats": profile_stats,
        "layer_paths": [l.get("path") for l in layers],
        "series_id": str(hints.get("series_id") or intent.get("series_id") or ""),
    }
    if diverging_center is not None:
        renderer_out["norm_vcenter"] = float(diverging_center)
    elif method == "DivergingZeroCentered":
        renderer_out["norm_vcenter"] = 0.0
    if explicit_bounds:
        renderer_out["applied_bounds"] = list(explicit_bounds)
    return renderer_out


def _parse_class_bounds(raw: Any) -> list[float]:
    """解析显式分级上界（"0,50,100" 或 "[0,50,100]" 或列表）→ 升序去重 float 列表。

    用于“统一图例”：多张图传入同一组上界，图例才能横向对比（核密度多期图实测需求）。
    """
    values: list[float] = []
    if raw is None or raw == "":
        return values
    if isinstance(raw, (list, tuple)):
        items = list(raw)
    else:
        text = str(raw).strip().strip("[]()")
        items = [piece for piece in text.replace(";", ",").replace(" ｜ ", ",").split(",") if piece.strip()]
    for item in items:
        try:
            values.append(float(str(item).strip()))
        except (TypeError, ValueError):
            continue
    unique = sorted(set(values))
    return unique


def _pick_ramp(text: str, profile: dict[str, Any]) -> str:
    colors = (profile or {}).get("colors", {}) or {}
    keywords = colors.get("continuous_keywords") or {}
    lowered = (text or "").lower()
    for keyword, ramp in keywords.items():
        if keyword.lower() in lowered:
            if str(ramp).strip().lower() == "purples":
                return "YlGnBu"
            return ramp
    default_ramp = str(colors.get("default_ramp") or "YlGnBu").strip()
    if default_ramp.lower() == "purples":
        return "YlGnBu"
    return default_ramp or "YlGnBu"


def _auto_category_colors(stats: dict[str, Any], palette: list[str]) -> str:
    """按值出现次数给分类配色（次数多的用靠前颜色）。"""
    values = [item.get("value") for item in (stats.get("values_top") or [])]
    if not values or not palette:
        return ""
    parts = []
    for index, value in enumerate(values):
        parts.append(f"{value}:{palette[index % len(palette)]}")
    return ";".join(parts)


# ---------------------------------------------------------------------- 图例

def _legend_needed(
    facts: dict[str, Any], intent: dict[str, Any], renderer: dict[str, Any]
) -> tuple[bool, str]:
    mode = renderer.get("mode")
    layer_count = len([path for path in (renderer.get("layer_paths") or []) if path])
    if mode == "raster_stretch":
        return True, "栅格拉伸渲染必须给出色带图例（标注数值范围）"
    if mode == "single":
        # mode=single 只是“不做分类渲染”，不等于图上只有一种符号：本次叠加了多个图层时
        # 各图层符号不同，没有图例读者分不清（DAIR-480 的 4a2 实测：3 个图层判“单一符号”，
        # 交付图只能由模型用 PIL 手绘图例）。
        if layer_count > 1:
            return True, (f"mode=single 但本次叠加了 {layer_count} 个图层（各图层符号不同），"
                          "按多图层口径需要图例说明")
        return False, "图层为单一符号，图上无需图例（参考图惯例：服务圈单一符号图不放图例）"
    if mode == "graduated":
        return True, "分级设色必须给出图例，否则读者无法解读颜色"
    if mode == "unique":
        count = int(renderer.get("class_count") or 0)
        if count <= 1:
            return False, "唯一值只有 1 类，等价于单一符号"
        return True, f"唯一值 {count} 类需要图例区分"
    if mode == "multi_layer":
        return True, "多图层叠加需要用图例说明各图层符号"
    return False, "无需图例"


def _as_bool(value: Any) -> bool:
    """override 值转布尔（JSON 里可能是 "true"/"0" 这类字符串）。"""
    if isinstance(value, str):
        return value.strip().lower() not in ("", "0", "false", "no", "off")
    return bool(value)


def _consume_legend_overrides(
    needed: bool, reason: str, overrides: dict[str, Any]
) -> tuple[bool, str]:
    """在排版**之前**消化 ``legend.needed`` / ``legend.visible``，并给出最终口径。

    ``needed=False`` 时 :func:`_solve_geometry` 不计算图例框（x/y/w/h 全 0）。以前这两个键
    只在 spec 算完之后由 :func:`_apply_overrides` 改写，于是渲染层拿全 0 的矩形造多边形，
    arcpy 报「几何必须为有效的几何对象」，``create_map`` 整图失败（DAIR-480 实测两次）。
    提前消化后，图例框会按正常流程（尺寸估算 + 角位/图框外）补算；这两个键也因此不再
    出现在 ``ignored_overrides`` 里——它们是真的生效了。
    """
    forced = overrides.pop("legend.needed", None)
    visible = overrides.pop("legend.visible", None)
    if forced is None:
        forced = visible
    if forced is None:
        return needed, reason
    wanted = _as_bool(forced)
    if wanted == needed:
        return needed, reason
    if wanted:
        return True, "调用方用 overrides 强制打开图例（已按正常流程补算图例框）"
    return False, "调用方用 overrides 强制关闭图例"


def _format_est_bound(val: float) -> str:
    if abs(val) < 1e-12:
        return "0"
    if abs(val - round(val)) <= 1e-6 and abs(val) >= 1.0:
        return f"{int(round(val)):,}" if abs(val) >= 10000 else f"{int(round(val))}"
    if 0.0 < abs(val) < 1.0:
        text = f"{val:.2f}"
        if float(text) == 0.0:
            return f"{val:.1e}"
        return text.rstrip("0").rstrip(".") or "0"
    text = f"{val:.2f}"
    return text.rstrip("0").rstrip(".") or "0"


def _estimate_legend_size(
    renderer: dict[str, Any], profile: dict[str, Any], intent: dict[str, Any]
) -> tuple[float, float]:
    legend_cfg = profile.get("legend", {})
    font_pt = float(legend_cfg.get("font_pt", 9.0))
    title_pt = float(legend_cfg.get("title_pt", 11.0))
    swatch_w, swatch_h = legend_cfg.get("swatch_mm", [7.0, 5.0])
    pad = float(legend_cfg.get("pad_mm", 2.5))
    rows = max(1, int(renderer.get("class_count") or 1))
    mode = str(renderer.get("mode") or "")
    bounds = renderer.get("explicit_bounds") or renderer.get("applied_bounds") or []
    has_numeric_ranges = (
        mode in ("graduated", "raster_stretch")
        or (isinstance(bounds, (list, tuple)) and len(bounds) >= 2)
    )
    if has_numeric_ranges:
        if isinstance(bounds, (list, tuple)) and len(bounds) >= 2:
            range_labels = [
                f"{_format_est_bound(float(bounds[i]))} – {_format_est_bound(float(bounds[i + 1]))}"
                for i in range(len(bounds) - 1)
            ]
            longest = float(max((len(t) for t in range_labels), default=14))
        else:
            longest = 14.0
    else:
        labels = _estimate_labels(renderer, rows)
        longest = float(max((len(text) for text in labels), default=6))
    title = str(intent.get("legend_title") or intent.get("theme") or renderer.get("field") or "")
    if title:
        title_chars = len(title) * 1.15
        longest = max(longest, title_chars)
    width = pad * 2 + float(swatch_w) + 3.0 + longest * font_pt * _MM_PER_PT * 0.95
    if has_numeric_ranges:
        width = max(width, 36.0)
    width = min(width, 80.0)
    height = pad * 2 + (title_pt * _MM_PER_PT * 1.7 if title else 0.0) + rows * max(
        float(swatch_h) + 1.2, font_pt * _MM_PER_PT * float(legend_cfg.get("row_factor", 1.5))
    )
    return float(math.ceil(width)), float(math.ceil(height))


def _estimate_labels(renderer: dict[str, Any], rows: int) -> list[str]:
    mode = str(renderer.get("labels_mode") or "semantic")
    if mode == "range":
        return ["0000 – 0000"] * rows
    if mode == "both":
        return ["很多（0000 – 0000）"] * rows
    return _SEMANTIC_LABELS.get(rows, ["较低", "中", "较高"])[:rows] or ["中"]


def _legend_outside_recommended(
    facts: dict[str, Any], profile: dict[str, Any], legend_box: tuple[float, float]
) -> bool:
    """判断数据是否"铺满整框"——是则把图例移到图框外，保证地图主体可见。

    物理判据（用九宫格的**绝对**占用度，不用归一值）：**四个角都有墨迹**，且角上平均密度
    与中心同量级——这正是铺满整幅的栅格；城市型稀疏数据四角接近空白，不成立，图例留在框内。
    """
    grid = facts.get("occupancy") or []
    if len(grid) < 2 or not grid[0]:
        return False
    try:
        center = float(grid[1][1])
        corners = [float(grid[0][0]), float(grid[0][-1]), float(grid[-1][0]), float(grid[-1][-1])]
    except (IndexError, TypeError, ValueError):
        return False
    if center <= 0 or any(value <= 0 for value in corners):
        return False
    # 只要还有一个角明显比中心空，就能把图例放进图框（更省纸、也更符合参考图做法）
    return bool(min(corners) / center > 0.5)


def _plan_legend(
    facts: dict[str, Any],
    intent: dict[str, Any],
    profile: dict[str, Any],
    renderer: dict[str, Any],
    needed: bool,
    reason: str,
    occupancy: dict[str, float],
    hints: dict[str, Any],
    decisions: list[dict[str, Any]],
) -> dict[str, Any]:
    cfg = profile.get("legend", {})
    width, height = _estimate_legend_size(renderer, profile, intent)
    mode = renderer.get("mode")
    title = intent.get("legend_title") or ""
    if needed and not title and mode in ("graduated", "unique", "raster_stretch") and len(renderer.get("layer_paths") or []) <= 1:
        title = intent.get("theme") or ""
        if not title:
            decisions.append({"key": "legend_title", "value": "(无)",
                              "why": "主题未知：变量名缺失，暂不加图例标题以免误导", "source": "rule"})
    if mode == "multi_layer":
        title = ""
        decisions.append({"key": "legend_title", "value": "(无)",
                          "why": "多图层符号清单按惯例不加标题（参考图：医院点位/服务圈）", "source": "rule"})

    order = list(cfg.get("corner_order") or facts_mod.CORNER_KEYS)
    # 占用度优先（不遮挡数据），但**差距不大时回归档位惯例**（参考图：图例稳定放右下）
    usage_map = occupancy or {}
    preferred = next((candidate for candidate in order if candidate in facts_mod.CORNER_KEYS), "bottom_right")
    preferred_usage = float(usage_map.get(preferred, 0.0))

    def _corner_key(candidate: str) -> tuple[float, int]:
        return (float(usage_map.get(candidate, 0.0)), order.index(candidate) if candidate in order else 99)

    corner = str(hints.get("legend_corner") or "").strip() or min(facts_mod.CORNER_KEYS, key=_corner_key)
    emptied = float(usage_map.get(corner, 0.0)) <= preferred_usage * 0.6
    if corner != preferred and not emptied:
        decisions.append({
            "key": "legend_corner_pref", "value": f"改用惯例角位 {preferred}",
            "why": (f"最空角位 {corner} 的占用度 {usage_map.get(corner, 0.0):.2f} 与惯例角位 {preferred} "
                    f"{preferred_usage:.2f} 差距不大（未低于其 60%），按参考图惯例仍放 {preferred}"),
            "source": "rule",
        })
        corner = preferred
    move_target = str(hints.get("legend_move") or "").strip().lower()
    outside = bool(hints.get("legend_outside")) or move_target.startswith("outside") or (
        bool(cfg.get("allow_outside", True)) and _legend_outside_recommended(facts, profile, (width, height))
    )
    outside_side = "right"
    if move_target == "outside_bottom":
        outside_side = "bottom"
    elif move_target == "outside_left":
        outside_side = "left"
    elif move_target == "outside_top":
        outside_side = "top"
    elif move_target in facts_mod.CORNER_KEYS:
        corner = move_target
        outside = False
    if outside:
        decisions.append({"key": "legend_position", "value": f"图框外({outside_side})",
                          "why": "数据在四角/中心都很满（满覆盖）或 patch 指定外置，图例移到图框外保证地图主体完整",
                          "source": "rule"})
    else:
        decisions.append({"key": "legend_position", "value": corner,
                          "why": f"按九宫格占用度选择最空的角（{corner} 占用 {occupancy.get(corner, 0):.2f}）",
                          "source": "rule"})
    decisions.append({"key": "legend_needed", "value": "是" if needed else "否", "why": reason, "source": "rule"})
    legend_font_pt = float(hints.get("legend_font_pt") or hints.get("font_min_pt") or cfg.get("font_pt", 9.0))
    precision = hints.get("legend_precision")
    if precision is None:
        precision = intent.get("legend_precision")
    return {
        "needed": bool(needed),
        "title": title,
        "font_pt": max(6.0, legend_font_pt),
        "title_pt": float(cfg.get("title_pt", 11.0)),
        "border": bool(cfg.get("border", False)) or bool(outside and outside_side == "right"),
        "show_layer_name": bool(cfg.get("show_layer_name", False)),
        "class_count": int(renderer.get("class_count") or 0),
        "width_mm": width,
        "height_mm": height,
        "corner": corner if not outside else f"outside_{outside_side}" if outside_side != "right" else "outside",
        "outside": outside,
        "outside_side": outside_side if outside else "",
        "precision": int(precision) if precision is not None else 2,
        "swatch_mm": list(cfg.get("swatch_mm", [7.0, 5.0])),
    }


# ------------------------------------------------------------------ 版面求解

def _solve_geometry(
    page: dict[str, Any],
    profile: dict[str, Any],
    title_text: str,
    legend: dict[str, Any],
    occupancy: dict[str, float],
    decisions: list[dict[str, Any]],
    hints: dict[str, Any],
    *,
    subtitle_text: str = "",
    graticule_enabled: bool = True,
) -> dict[str, Any]:
    """先定标题带与图例占位，再给地图框取最大可用矩形，最后摆比例尺/指北针（不重叠）。"""
    neat = _neatline_box(page, profile)
    page_area = float(page["width_mm"]) * float(page["height_mm"])
    title_band = _title_band_height(title_text, page, profile, subtitle_text=subtitle_text)
    # 底部预留独立底注带（8.0 mm），启用经纬网时再额外预留左侧 13.0mm 与底部 6.5mm 外标注安全白带
    footer_band_mm = 8.0
    grat_left_mm = 13.0 if graticule_enabled else 0.0
    grat_bottom_mm = 6.5 if graticule_enabled else 0.0
    content = {
        "x": neat["x"] + grat_left_mm,
        "y": neat["y"] + footer_band_mm + grat_bottom_mm,
        "w": max(60.0, neat["w"] - grat_left_mm),
        "h": max(40.0, neat["h"] - title_band - footer_band_mm - grat_bottom_mm),
    }
    name_cfg = profile.get("north_arrow", {})
    na_size = float(min(max(page["width_mm"] * float(name_cfg.get("size_frac", 0.055)),
                            float(name_cfg.get("min_mm", 12.0))), float(name_cfg.get("max_mm", 20.0))))
    sb_w = float(min(content["w"] * 0.5, content["w"] * float((profile.get("scale_bar", {}) or {}).get("target_width_frac", 0.24)) + 12.0))

    legend_box: dict[str, float] = {"x": 0.0, "y": 0.0, "w": 0.0, "h": 0.0, "visible": bool(legend.get("needed"))}
    map_box = dict(content)
    north_box: dict[str, float] | None = None
    if legend.get("needed") and legend.get("outside"):
        outside_side = str(legend.get("outside_side") or "right").lower()
        if outside_side == "bottom":
            band_h = min(max(18.0, float(legend["height_mm"]) * 0.55), content["h"] * 0.25)
            gap_b = 6.5 if graticule_enabled else 3.0
            map_box["y"] = content["y"] + band_h + gap_b
            map_box["h"] = max(40.0, content["h"] - band_h - gap_b)
            legend_box.update({
                "x": content["x"] + 2.0,
                "y": content["y"] + 1.0,
                "w": max(40.0, content["w"] - 4.0),
                "h": band_h,
            })
        elif outside_side == "left":
            col_w = float(legend["width_mm"]) + 4.0
            map_box["x"] = content["x"] + col_w
            map_box["w"] = max(40.0, content["w"] - col_w)
            legend_box.update({
                "x": content["x"],
                "y": content["y"] + max(0.0, (content["h"] - float(legend["height_mm"])) / 2.0),
                "w": float(legend["width_mm"]),
                "h": float(legend["height_mm"]),
            })
        else:
            # 右侧外置信息栏：紧缩外留白（side_gap_mm=3.0），图例按条目数自然舒展并加细边框，
            # 指北针与收敛角小注居中编排于图例正上方，消除孤立窄栏感且保持零重叠与框内约束。
            side_gap_mm = 3.0
            na_gap_mm = 6.0
            n_rows = max(1, int(legend.get("class_count") or 5))
            natural_lg_h = max(float(legend["height_mm"]), min(content["h"] * 0.44, 16.0 + n_rows * 9.5))
            lg_h = min(natural_lg_h, max(24.0, content["h"] - na_size - na_gap_mm - 6.0))
            max_lg_w_area = (0.16 * page_area) / max(lg_h, 1.0)
            lg_w = min(max(float(legend["width_mm"]), 36.0), max(36.0, content["w"] * 0.28), max_lg_w_area)
            side_w = max(lg_w, na_size)
            col_w = side_w + side_gap_mm
            map_box["w"] = max(40.0, content["w"] - col_w)
            col_x = map_box["x"] + map_box["w"] + side_gap_mm
            lg_x = col_x + max(0.0, (side_w - lg_w) / 2.0)
            stack_h = lg_h + na_gap_mm + na_size
            top_pad = max(6.0, (content["h"] - stack_h) * 0.22)
            na_y = content["y"] + content["h"] - top_pad - na_size
            lg_y = na_y - na_gap_mm - lg_h
            max_top = content["y"] + content["h"]
            if lg_y < content["y"]:
                lg_y = content["y"]
                na_y = min(max_top - na_size, lg_y + lg_h + na_gap_mm)
            if na_y + na_size > max_top:
                na_y = max(content["y"] + lg_h + 4.0, max_top - na_size)
                lg_y = max(content["y"], na_y - na_gap_mm - lg_h)
            na_x = lg_x + (lg_w - na_size) / 2.0
            na_x = min(max(na_x, col_x), neat["x"] + neat["w"] - na_size)
            legend_box.update({
                "x": lg_x,
                "y": lg_y,
                "w": lg_w,
                "h": lg_h,
            })
            north_box = {"x": na_x, "y": na_y, "w": na_size, "h": na_size, "visible": True}
    elif legend.get("needed"):
        corner = str(legend.get("corner") or "bottom_right")
        # 图例必须完全落在图框**内部**，且与图框线留出安全边距（用户反馈：不能压图框）
        margin = float((profile.get("legend", {}) or {}).get("frame_margin_mm", 6.0))
        lg_h = float(legend["height_mm"])
        max_lg_w_area = (0.16 * page_area) / max(lg_h, 1.0)
        lg_w = min(float(legend["width_mm"]), max(36.0, map_box["w"] - 2 * margin), max_lg_w_area)
        left = corner.endswith("left")
        top = corner.startswith("top")
        legend_box.update({
            "x": map_box["x"] + (margin if left else map_box["w"] - lg_w - margin),
            "y": map_box["y"] + (map_box["h"] - lg_h - margin if top else margin),
            "w": lg_w,
            "h": lg_h,
        })
        decisions.append({
            "key": "legend_size",
            "value": f"{legend_box['w']:.0f}×{legend_box['h']:.0f} mm",
            "why": f"按 {int(legend.get('font_pt', 9))}pt 字号与 {int(legend.get('class_count') or 0) or 'n'} 条目的行高估算",
            "source": "rule",
        })

    # 比例尺：默认左下；被图例占了就移到中下
    sb_h = float(profile.get("scale_bar", {}).get("font_pt", 8.0)) * _MM_PER_PT * 2.6 + 4.0
    sb_x = map_box["x"] + 2.0
    sb_y = map_box["y"] + 2.0
    if legend.get("needed") and not legend.get("outside") and str(legend.get("corner", "")).startswith("bottom_left"):
        sb_x = map_box["x"] + (map_box["w"] - sb_w) / 2.0
    scale_bar_box = {"x": sb_x, "y": sb_y, "w": sb_w, "h": sb_h, "visible": True}

    # 指北针：右侧外置图例已在信息栏排在图例正上方；其余场景保持角位防碰撞
    if north_box is None:
        na_x = map_box["x"] + map_box["w"] - na_size - 3.0
        na_y = map_box["y"] + map_box["h"] - na_size - 3.0
        if legend.get("needed") and not legend.get("outside") and str(legend.get("corner", "")).startswith("top_right"):
            na_x = map_box["x"] + 3.0
        north_box = {"x": na_x, "y": na_y, "w": na_size, "h": na_size, "visible": True}
    return {"neatline": neat, "content": content, "map_frame": map_box,
            "legend_box": legend_box, "scale_bar_box": scale_bar_box, "north_arrow_box": north_box}


def _plan_scale_bar(
    geometry: dict[str, Any],
    extent: dict[str, float],
    profile: dict[str, Any],
    intent: dict[str, Any],
    decisions: list[dict[str, Any]],
    hints: dict[str, Any],
    facts: dict[str, Any] | None = None,
) -> dict[str, Any]:
    cfg = profile.get("scale_bar", {})
    crs = ((facts or {}).get("primary") or {}).get("crs") or {}
    if facts and crs and not crs.get("is_projected"):
        # 制图惯例：未投影（度）的地图上放米制比例尺是错误信息，宁可不放
        scale_mode = str(hints.get("scalebar_mode") or "graticule_interval")
        decisions.append({"key": "scale_bar", "value": "省略",
                          "why": "数据为地理坐标系（度），米制比例尺无意义；如需比例尺请先投影到投影坐标系",
                          "source": "rule"})
        return {"visible": False, "mode": scale_mode, "style_keywords": [], "divisions": 0, "subdivisions": 0,
                "units": "METERS", "unit_label": "", "length_m": 0.0, "division_m": 0.0,
                "bar_mm": 0.0, "map_scale": 0.0, "font_pt": float(cfg.get("font_pt", 8.0))}
    frame = geometry["map_frame"]
    pad = float(profile.get("extent_padding", 0.08))
    data_w = float(extent.get("width") or 0.0)
    data_h = float(extent.get("height") or 0.0)
    map_scale = 1.0
    if data_w > 0 and data_h > 0:
        padded_w = data_w * (1 + 2 * pad)
        padded_h = data_h * (1 + 2 * pad)
        map_scale = max(padded_w * 1000.0 / frame["w"], padded_h * 1000.0 / frame["h"])
    target_mm = frame["w"] * float(cfg.get("target_width_frac", 0.24))
    length_m = float(hints.get("scale_bar_length_m") or nice_length(target_mm * map_scale / 1000.0))
    divisions, division_m = nice_division(length_m)
    units, unit_label = ("KILOMETERS", "千米") if length_m >= 10000 else ("METERS", cfg.get("unit_label", "米"))
    bar_mm = length_m * 1000.0 / map_scale if map_scale else 0.0
    decisions.append({
        "key": "scale_bar",
        "value": f"{length_m:g} m / {divisions} 段，单位 {unit_label}（约 {bar_mm:.0f} mm）",
        "why": f"按地图比例尺 1:{map_scale:,.0f} 反算：取 m×10^k 中最接近图框宽 "
               f"{float(cfg.get('target_width_frac', 0.24)) * 100:.0f}% 的整数长度，保证刻度是整数",
        "source": "rule",
    })
    return {
        "visible": True,
        "style_keywords": list(cfg.get("style_keywords") or []),
        "divisions": int(divisions),
        "subdivisions": 1,
        "units": units,
        "unit_label": unit_label,
        "length_m": length_m,
        "division_m": division_m,
        "bar_mm": bar_mm,
        "map_scale": round(map_scale, 2),
        "font_pt": float(cfg.get("font_pt", 8.0)),
    }


def _plan_north_arrow(
    geometry: dict[str, Any],
    facts: dict[str, Any],
    profile: dict[str, Any],
    intent: dict[str, Any],
    decisions: list[dict[str, Any]],
    hints: dict[str, Any],
) -> dict[str, Any]:
    cfg = profile.get("north_arrow", {})
    needed = cfg.get("needed", "auto")
    if str(needed).lower() == "false":
        return {"needed": False, "style_keywords": [], "size_mm": 0.0}
    crs = (facts.get("primary") or {}).get("crs") or {}
    projected = bool(crs.get("is_projected"))
    extent = facts.get("extent") or {}
    convergence = 0.0
    if projected and extent.get("width") and extent.get("height"):
        cx = (float(extent.get("xmin", 0.0)) + float(extent.get("xmax", 0.0))) / 2.0
        cy = (float(extent.get("ymin", 0.0)) + float(extent.get("ymax", 0.0))) / 2.0
        crs_ref = crs.get("proj4") or crs.get("wkt") or crs.get("wkid") or crs.get("epsg")
        if crs_ref:
            convergence = compute_meridian_convergence(crs_ref, center_xy=(cx, cy))
    angle_deg = float(hints.get("north_arrow_angle_deg")) if hints.get("north_arrow_angle_deg") is not None else convergence
    decisions.append({
        "key": "north_arrow",
        "value": f"是（收敛角 {convergence:+.2f}°）" if (needed != "false" and abs(convergence) > 0.1) else ("是" if needed != "false" else "否"),
        "why": ("无经纬网/方里网标注时按惯例保留指北针；区域全图用八芒罗盘玫瑰"
                if projected else "未检出投影坐标系，方向参考意义有限，仍保留指北针"),
        "source": "rule",
    })
    return {
        "needed": True,
        "style_keywords": list(hints.get("north_arrow_keywords") or cfg.get("style_keywords") or []),
        "simple_keywords": list(cfg.get("simple_keywords") or []),
        "size_mm": float(geometry["north_arrow_box"]["w"]),
        "convergence_deg": round(float(convergence), 4),
        "angle_deg": round(float(angle_deg), 4),
    }


def _plan_labels(
    facts: dict[str, Any],
    profile: dict[str, Any],
    decisions: list[dict[str, Any]],
    *,
    intent: dict[str, Any] | None = None,
    hints: dict[str, Any] | None = None,
) -> dict[str, Any]:
    cfg = profile.get("labels", {})
    intent = intent or {}
    hints = hints or {}
    primary = facts.get("primary") or {}
    count = int(primary.get("feature_count") or 0)
    threshold = int(cfg.get("enable_below_features", 80))
    top_k_raw = hints.get("labels_top_k") if hints.get("labels_top_k") is not None else intent.get("labels_top_k")
    top_k = int(top_k_raw) if top_k_raw is not None else None
    repel = hints.get("labels_repel") if hints.get("labels_repel") is not None else intent.get("labels_repel")
    if repel is None:
        repel = True
    enabled = bool(count and count <= threshold)
    if top_k is not None and top_k > 0:
        enabled = True
    elif not enabled and count:
        decisions.append({"key": "labels", "value": "关闭",
                          "why": f"要素数 {count} 超过阈值 {threshold}，逐个标注会糊成一片", "source": "rule"})
    return {
        "enabled": enabled,
        "field": str(hints.get("label_field") or intent.get("label_field") or ""),
        "top_k": top_k,
        "repel": bool(repel),
        "font_pt": float(hints.get("font_min_pt") or profile.get("min_font_pt", 7.0)),
        "multipart_largest_only": True,
    }


def _design_note(spec: dict[str, Any]) -> str:
    page = spec["page"]
    bits = [
        f"{page['paper']} {page['orientation']}",
        f"图名 {spec['title']['height_pt']:.0f}pt",
    ]
    if spec["legend"].get("needed"):
        bits.append(f"图例{spec['legend'].get('corner')}")
    else:
        bits.append("不放图例")
    if spec["scale_bar"].get("visible", True):
        bits.append(f"比例尺 {spec['scale_bar']['length_m']:g}m/{spec['scale_bar']['unit_label']}")
    else:
        bits.append("不放比例尺")
    if spec["north_arrow"].get("needed"):
        bits.append("指北针")
    return "｜".join(bits)


#: 设计**不产出**、但渲染/体检层会读的覆盖键（点路径）。
#:
#: ``_apply_overrides`` 不允许凭空造键（造出来的键没人读就是"静默无效"），
#: 但这几个键确实是下游消费的字段，必须允许写：
#: - ``scale_bar.element_width_mm``：``apply._configure_scale_bar`` 用它校正比例尺元素宽度；
#: - ``legend.frame_margin_mm``：``apply`` / ``qc`` 用它算图例与图框的留边；
#: - ``title.min_pt``：``qc`` 用它算图名字号下限。
#: 新增条目之前先确认渲染层真的读它，否则又会变成静默无效。
_OVERRIDE_ONLY_PATHS = frozenset({
    "scale_bar.element_width_mm",
    "legend.frame_margin_mm",
    "title.min_pt",
})


def _apply_overrides(spec: dict[str, Any], overrides: dict[str, Any]) -> dict[str, Any]:
    """按点路径强制覆盖（如 ``{"legend.outside": True}``）。

    **没有生效**的覆盖不静默吞掉，而是记进 ``spec["ignored_overrides"]``
    （形如 ``[{"path": "legend.box.x", "reason": "..."}]``）：

    - 点路径在 spec 里不存在（如 ``legend.box.x``——legend 下只有扁平的 ``x``）；
    - 写入的值与设计算出来的值一样（本来就是这个值，图上不可能有变化）。

    以前这两种情况都默默无事发生，调用方看到的就是"传了 override 却没效果"（DAIR-61 B5）。
    设计不产出、但下游会读的键列在 :data:`_OVERRIDE_ONLY_PATHS`，照旧可写。
    """
    ignored: list[dict[str, str]] = []
    for path, value in (overrides or {}).items():
        key_path = str(path)
        parts = key_path.split(".")
        node: Any = spec
        missing = ""
        for part in parts[:-1]:
            if isinstance(node, dict) and part in node:
                node = node[part]
            else:
                missing = part
                break
        exists = not missing and isinstance(node, dict) and parts[-1] in node
        if missing or not isinstance(node, dict) or (not exists and key_path not in _OVERRIDE_ONLY_PATHS):
            ignored.append({"path": key_path,
                            "reason": f"点路径不存在：spec 里没有 {missing or key_path}"})
            continue
        if exists and node[parts[-1]] == value:
            ignored.append({"path": key_path,
                            "reason": f"写入值与设计值相同（{value!r}），不会带来任何变化"})
            continue
        node[parts[-1]] = value
    if ignored:
        logger.warning("override 未生效: %s",
                       "；".join(f"{item['path']}（{item['reason']}）" for item in ignored))
    spec["ignored_overrides"] = ignored
    return spec


# ------------------------------------------------------------------ 版面修复

def suggest_fixes(checks: list[dict[str, Any]]) -> dict[str, Any]:
    """把 QC 不通过项翻译成设计提示（供 :func:`design_layout` 的 ``hints`` 用）。"""
    hints: dict[str, Any] = {}
    for check in checks or []:
        if check.get("ok"):
            continue
        name = str(check.get("name", ""))
        if name == "title_too_small":
            hints["title_pt"] = float(check.get("suggest_pt") or 18.0)
        elif name == "title_overflow":
            hints["title_lines"] = 2
        elif name in ("legend_covers_data", "legend_over_data"):
            hints["legend_outside"] = True
        elif name == "element_outside_neatline":
            hints["legend_outside"] = hints.get("legend_outside", False)
        elif name == "scale_bar_too_long":
            shorter = check.get("suggest_length_m")
            if shorter:
                hints["scale_bar_length_m"] = float(shorter)
        elif name == "scale_bar_not_round":
            # 刻度取整只能靠「每格地面长度 + 段数 + 对应元素宽」一起改；单改元素宽修不出来，
            # 旧公式按元素宽线性反算还算出过 -34822.1mm 这种负数（DAIR-477）。
            length_hint = check.get("suggest_length_m")
            if length_hint:
                hints["scale_bar_length_m"] = float(length_hint)
            width_hint = check.get("suggest_element_width_mm")
            if width_hint:
                hints["scale_bar_element_width_mm"] = float(width_hint)
        elif name == "font_too_small":
            hints["legend_font_pt"] = float(check.get("suggest_pt") or 8.0)
    return hints


def empty_facts() -> dict[str, Any]:
    """无数据时的兜底 facts（便于单测与容错）。"""
    return {
        "layers": [],
        "extent": {"xmin": 0.0, "ymin": 0.0, "xmax": 0.0, "ymax": 0.0, "width": 0.0, "height": 0.0},
        "aspect": 1.0,
        "occupancy": [[0.0] * 3 for _ in range(3)],
        "corner_usage": {key: 0.0 for key in facts_mod.CORNER_KEYS},
        "primary": {},
        "layer_count": 0,
        "render_mode": "single",
    }


# --------------------------------------------------------- 模块 D 制图科学规则

def _finite_1d(values: Any):
    import numpy as np

    arr = np.asarray(values, dtype=float).ravel()
    arr = arr[np.isfinite(arr)]
    return arr


def classify_fisher_jenks(values: Any, k: int = 5) -> list[float]:
    """纯 NumPy 精确 Fisher-Jenks 一维最优自然断点分级，返回长度 ``k+1`` 升序边界。"""
    import numpy as np

    arr = np.sort(_finite_1d(values))
    if arr.size == 0:
        return [0.0, 1.0]
    vmin, vmax = float(arr[0]), float(arr[-1])
    if vmin == vmax:
        return [vmin, vmax]
    unique = np.unique(arr)
    k = max(2, min(int(k), int(unique.size)))
    if k >= unique.size:
        return [float(x) for x in unique]

    # 对超大数据（>1200）做等分位有序抽样，保证 O(k * n^2) < 50ms
    if arr.size > 1200:
        idx = np.linspace(0, arr.size - 1, 800, dtype=int)
        sample = arr[idx]
    else:
        sample = arr

    n = int(sample.size)
    # 前缀和加速区间方差 O(1) 查询
    prefix = np.concatenate([[0.0], np.cumsum(sample)])
    prefix2 = np.concatenate([[0.0], np.cumsum(sample * sample)])

    def _sse(start: int, end: int) -> float:
        cnt = end - start
        if cnt <= 1:
            return 0.0
        s1 = prefix[end] - prefix[start]
        s2 = prefix2[end] - prefix2[start]
        return float(max(0.0, s2 - (s1 * s1) / cnt))

    inf = float("inf")
    dp = np.full((k + 1, n + 1), inf, dtype=float)
    split = np.zeros((k + 1, n + 1), dtype=int)
    dp[0, 0] = 0.0
    for i in range(1, n + 1):
        dp[1, i] = _sse(0, i)
        split[1, i] = 0

    for c in range(2, k + 1):
        for i in range(c, n + 1):
            # 向量化遍历切点 j in [c-1, i-1]
            js = np.arange(c - 1, i)
            cnt = (i - js).astype(float)
            s1 = prefix[i] - prefix[js]
            s2 = prefix2[i] - prefix2[js]
            seg_sse = np.maximum(0.0, s2 - (s1 * s1) / cnt)
            costs = dp[c - 1, js] + seg_sse
            best_pos = int(np.argmin(costs))
            dp[c, i] = float(costs[best_pos])
            split[c, i] = int(js[best_pos])

    breaks = [vmax]
    cur = n
    for c in range(k, 1, -1):
        cut = int(split[c, cur])
        if 0 < cut < n:
            breaks.append(float(sample[cut - 1]))
        cur = cut
    breaks.append(vmin)
    ordered = sorted(set(float(b) for b in breaks))
    if len(ordered) < 2:
        return [vmin, vmax]
    return ordered


def classify_head_tail(values: Any, max_classes: int = 7, head_ratio: float = 0.4) -> list[float]:
    """Jiang (2013) Head/Tail Breaks：专为重尾幂律分布（核密度/人口密度）设计。"""
    import numpy as np

    arr = np.sort(_finite_1d(values))
    if arr.size == 0:
        return [0.0, 1.0]
    vmin, vmax = float(arr[0]), float(arr[-1])
    if vmin == vmax:
        return [vmin, vmax]
    breaks = [vmin]
    head = arr
    max_breaks = max(2, int(max_classes))
    while len(breaks) < max_breaks and head.size >= 4:
        mean_val = float(np.mean(head))
        next_head = head[head > mean_val]
        if next_head.size == 0 or next_head.size == head.size:
            break
        if mean_val > breaks[-1] + 1e-12:
            breaks.append(round(mean_val, 6))
        if (next_head.size / float(head.size)) > float(head_ratio):
            break
        head = next_head
    if vmax > breaks[-1] + 1e-12:
        breaks.append(vmax)
    if len(breaks) < 3:
        # 分布不够重尾时回退 Fisher-Jenks 保证至少 3 级层次
        return classify_fisher_jenks(arr, k=min(max_classes, 5))
    return sorted(set(float(b) for b in breaks))


def classify_diverging_zero_centered(values: Any, k: int = 6) -> list[float]:
    """零点居中发散分级：保证 ``0.0`` 严格落在边界数组正中索引（H5 硬约束）。"""
    import numpy as np

    arr = _finite_1d(values)
    if arr.size == 0:
        return [-1.0, 0.0, 1.0]
    half = max(1, int(k) // 2)
    neg = arr[arr < 0.0]
    pos = arr[arr > 0.0]
    neg_min = float(np.min(neg)) if neg.size else -float(max(abs(float(np.max(arr))), 1.0))
    pos_max = float(np.max(pos)) if pos.size else float(max(abs(float(np.min(arr))), 1.0))

    if neg.size >= half:
        neg_qs = np.linspace(0.0, 1.0, half + 1)[:-1]
        neg_edges = [float(np.quantile(neg, q)) for q in neg_qs]
        neg_edges[0] = neg_min
    else:
        neg_edges = [float(x) for x in np.linspace(neg_min, 0.0, half + 1)[:-1]]

    if pos.size >= half:
        pos_qs = np.linspace(0.0, 1.0, half + 1)[1:]
        pos_edges = [float(np.quantile(pos, q)) for q in pos_qs]
        pos_edges[-1] = pos_max
    else:
        pos_edges = [float(x) for x in np.linspace(0.0, pos_max, half + 1)[1:]]

    # 严格保序且防止端点重合
    neg_clean = sorted(set(round(v, 6) for v in neg_edges if v < 0.0))
    pos_clean = sorted(set(round(v, 6) for v in pos_edges if v > 0.0))
    while len(neg_clean) < half:
        neg_clean = [round(float(x), 6) for x in np.linspace(neg_min, 0.0, half + 1)[:-1]]
        break
    while len(pos_clean) < half:
        pos_clean = [round(float(x), 6) for x in np.linspace(0.0, pos_max, half + 1)[1:]]
        break
    # 对齐两侧长度，确保 0.0 严格位于中心索引 len(bounds)//2
    side_len = min(len(neg_clean), len(pos_clean))
    if side_len < 1:
        return [round(neg_min, 6), 0.0, round(pos_max, 6)]
    return neg_clean[:side_len] + [0.0] + pos_clean[-side_len:]


def _class_shares(arr: Any, bounds: Sequence[float]) -> list[float]:
    import numpy as np

    if arr.size == 0 or len(bounds) < 2:
        return []
    edges = np.asarray(bounds, dtype=float)
    counts, _ = np.histogram(arr, bins=edges)
    total = float(counts.sum()) or 1.0
    return [round(float(c) / total, 4) for c in counts]


def _nice_round_break(val: float, vmax: float) -> float:
    """自适应整洁取整：保持 2–3 位有效数字，当 vmax >= 0.1 时最多 2 位小数（防 H10 与 0.00 塌缩）。"""
    if val <= 0.0:
        return 0.0
    if vmax >= 0.1 and val < 0.01:
        return 0.01
    mag = math.floor(math.log10(val))
    if val >= 100.0:
        step = 10.0 ** max(0, mag - 2)
        return float(round(val / step) * step)
    if val >= 10.0:
        return float(round(val, 1))
    if val >= 1.0:
        return float(round(val, 1))
    if val >= 0.01:
        return float(round(val, 2))
    digits = max(2, min(6, 1 - mag))
    return float(round(val, digits))


def _nice_ceil_top(vmax: float) -> float:
    """末级上界整洁向上取整，保证 vmax <= top <= 1.02 * vmax。"""
    if vmax <= 0.0:
        return float(vmax)
    cap = vmax * 1.02
    mag = math.floor(math.log10(vmax))
    cand_steps: list[float] = []
    if vmax >= 100.0:
        cand_steps = [10.0 ** max(0, mag - 1) * 0.5, 10.0 ** max(0, mag - 2), 1.0, 0.1, 0.01]
    elif vmax >= 10.0:
        cand_steps = [1.0, 0.5, 0.1, 0.01]
    elif vmax >= 1.0:
        cand_steps = [0.5, 0.1, 0.05, 0.01]
    elif vmax >= 0.1:
        cand_steps = [0.05, 0.01]
    else:
        step = 10.0 ** (mag - 1)
        cand_steps = [step, step * 0.1]
    for step in cand_steps:
        if step <= 0.0:
            continue
        top = math.ceil(vmax / step - 1e-12) * step
        decimals = max(0, -math.floor(math.log10(step))) if step < 1.0 else 0
        top = round(top, min(decimals, 6))
        if vmax - 1e-12 <= top <= cap + 1e-12:
            return float(top)
    return float(round(vmax, 2) if round(vmax, 2) >= vmax else vmax)


def _fmt_bound_token(val: float) -> str:
    if abs(val) < 1e-12:
        return "0"
    if abs(val - round(val)) <= 1e-6 and abs(val) >= 1.0:
        return str(int(round(val)))
    if 0.0 < abs(val) < 1.0:
        text = f"{val:.2f}"
        if float(text) == 0.0:
            return f"{val:.1e}"
        return text.rstrip("0").rstrip(".") or "0"
    text = f"{val:.2f}"
    return text.rstrip("0").rstrip(".") or "0"


def _finalize_strict_k_bounds(raw_edges: Sequence[float], vmax: float, k: int) -> list[float]:
    """将 k+1 候选边界整洁取整并修复碰撞，确保严格递增、保留 k 级且相邻格式化标签互不重合。"""
    import numpy as np

    top = _nice_ceil_top(vmax)
    min_step = 0.01 if vmax >= 0.1 else max(vmax * 1e-4, 1e-6)
    cleaned: list[float] = [0.0]
    for raw in raw_edges[1:-1]:
        cleaned.append(_nice_round_break(float(raw), vmax))
    cleaned.append(top)

    def _is_valid(bnds: list[float]) -> bool:
        if len(bnds) != k + 1:
            return False
        if not all(bnds[i] < bnds[i + 1] for i in range(k)):
            return False
        toks = [_fmt_bound_token(x) for x in bnds]
        if any(toks[i] == toks[i + 1] for i in range(k)):
            return False
        labels = [f"{toks[i]} – {toks[i + 1]}" for i in range(k)]
        return len(set(labels)) == k

    if _is_valid(cleaned):
        return cleaned

    # 顺序修复：保证每步严格递增且格式化后与前值不同
    repaired = [0.0]
    for i in range(1, k):
        prev = repaired[-1]
        remaining = k - i
        hi_limit = top - remaining * min_step
        val = cleaned[i]
        if val <= prev or _fmt_bound_token(val) == _fmt_bound_token(prev):
            # 优先在 (prev, top) 之间按几何/线性插值取整洁值
            if prev > 0.0 and top > prev:
                step_val = prev * ((top / prev) ** (1.0 / (remaining + 1)))
            else:
                step_val = max(min_step, top / float(k * 20))
            val = _nice_round_break(step_val, vmax)
            if val <= prev or _fmt_bound_token(val) == _fmt_bound_token(prev):
                val = round(prev + min_step, 6)
        if val >= hi_limit and hi_limit > prev:
            val = round(prev + (top - prev) / float(remaining + 1), 2 if vmax >= 0.1 else 6)
            if val <= prev:
                val = round(prev + min_step, 6)
        repaired.append(float(val))
    repaired.append(top)

    if _is_valid(repaired):
        return repaired

    # 最终兜底：等比/线性均匀分配严格 k 级
    lo_pos = max(min_step, min(top * 0.01, top / float(k + 1)))
    if lo_pos < top:
        geo = np.geomspace(lo_pos, top, k)
        fb = [0.0] + [_nice_round_break(float(x), vmax) for x in geo[:-1]] + [top]
        if _is_valid(fb):
            return fb
    lin = np.linspace(0.0, top, k + 1)
    return [0.0] + [round(float(x), 2 if vmax >= 0.1 else 6) for x in lin[1:-1]] + [top]


def _classify_near_zero_heavy_tail(arr: Any, k: int) -> tuple[str, list[float], list[float]]:
    """近零堆积重尾非负分布专用分级：分离第 1 级低背景，正尾在等分位与对数几何断点间择优，严格保留 k 级。"""
    import numpy as np

    target_k = max(2, int(k))
    vmax = float(np.max(arr))
    eps_floor = max(vmax * 1e-4, 1e-6)
    pos = arr[arr > eps_floor]
    b1_floor = max(eps_floor, 0.01 if vmax >= 0.1 else eps_floor)

    candidates: list[tuple[str, list[float]]] = []

    if pos.size >= max(target_k, 2):
        # 候选 1：低背景 [0, b1] + 正值尾部等分位切分剩余 k-1 级
        b1_q = max(b1_floor, float(np.quantile(pos, 0.02)))
        tail_qs = [float(np.quantile(pos, j / float(target_k - 1))) for j in range(1, target_k - 1)]
        raw_q = [0.0, b1_q, *tail_qs, vmax]
        candidates.append(("HeavyTailQuantile", _finalize_strict_k_bounds(raw_q, vmax, target_k)))

        # 候选 2：低背景 [0, b1] + 正值尾部对数几何断点切分剩余 k-1 级
        lo_geo = max(b1_floor, float(np.quantile(pos, 0.05)))
        if lo_geo < vmax:
            geo = np.geomspace(lo_geo, vmax, target_k)
            raw_g = [0.0, *[float(x) for x in geo[:-1]], vmax]
            candidates.append(("LogGeometricBreaks", _finalize_strict_k_bounds(raw_g, vmax, target_k)))
    else:
        lo_geo = max(b1_floor, vmax / float(target_k * 10))
        if lo_geo < vmax:
            geo = np.geomspace(lo_geo, vmax, target_k)
            raw_g = [0.0, *[float(x) for x in geo[:-1]], vmax]
            candidates.append(("LogGeometricBreaks", _finalize_strict_k_bounds(raw_g, vmax, target_k)))

    if not candidates:
        lin = np.linspace(0.0, _nice_ceil_top(vmax), target_k + 1)
        bnds = [float(x) for x in lin]
        return "HeavyTailBreaks", bnds, _class_shares(arr, bnds)

    def _score(item: tuple[str, list[float]]) -> tuple[float, int, float]:
        _name, bnds = item
        sh = _class_shares(arr, bnds)
        if not sh:
            return (1.0, target_k, 1.0)
        max_sh = max(sh)
        tiny_cnt = sum(1 for s in sh if s < 0.005)
        tail_std = float(np.std(sh[1:])) if len(sh) > 1 else 0.0
        return (round(max_sh, 4), tiny_cnt, round(tail_std, 4))

    best_name, best_bounds = min(candidates, key=_score)
    return best_name, best_bounds, _class_shares(arr, best_bounds)


def classify_values(
    values: Any,
    method: str = "auto",
    k: int = 5,
    *,
    zero_centered: bool = False,
    max_single_class_share: float = 0.70,
) -> dict[str, Any]:
    """智能分级器：在 Fisher-Jenks / Head-Tail / Diverging Zero-Centered / Quantile 间优选并防断层。"""
    import numpy as np

    arr = _finite_1d(values)
    if arr.size == 0:
        return {"method": "empty", "bounds": [0.0, 1.0], "class_shares": [1.0], "zero_centered": False, "norm_vcenter": None}
    vmin, vmax = float(arr.min()), float(arr.max())
    key = str(method or "auto").strip().lower()

    if zero_centered or key in ("diverging", "diverging_zero_centered"):
        even_k = max(2, int(k) + (int(k) % 2))
        bounds = classify_diverging_zero_centered(arr, k=even_k)
        return {
            "method": "DivergingZeroCentered",
            "bounds": bounds,
            "class_shares": _class_shares(arr, bounds),
            "zero_centered": True,
            "norm_vcenter": 0.0,
        }

    # 近零堆积重尾非负分布检测：避免 Quantile 塌缩到 0.0 导致丢级与 0.00 – 0.00 标签重合
    if (
        key in ("auto", "head_tail", "headtail", "head_tail_breaks", "quantile")
        and vmin >= 0.0
        and vmax > 0.0
    ):
        eps_floor = max(vmax * 1e-4, 1e-6)
        if float(np.quantile(arr, 0.35)) <= eps_floor:
            chosen, bounds, shares = _classify_near_zero_heavy_tail(arr, k=int(k))
            return {
                "method": chosen,
                "bounds": [float(b) for b in bounds],
                "class_shares": shares,
                "zero_centered": False,
                "norm_vcenter": None,
            }

    if key == "auto":
        if vmin < 0.0 < vmax:
            even_k = max(2, int(k) + (int(k) % 2))
            bounds = classify_diverging_zero_centered(arr, k=even_k)
            return {
                "method": "DivergingZeroCentered",
                "bounds": bounds,
                "class_shares": _class_shares(arr, bounds),
                "zero_centered": True,
                "norm_vcenter": 0.0,
            }
        # 检测重尾偏度（三阶标准化矩 + 极值/中位数比）
        std = float(np.std(arr))
        skewness = float(np.mean(((arr - float(np.mean(arr))) / std) ** 3)) if std > 1e-12 else 0.0
        pos_arr = arr[arr > 0]
        med = float(np.median(pos_arr)) if pos_arr.size else 0.0
        heavy_tail = (skewness > 1.5) or (med > 0 and vmax / med > 8.0)
        key = "head_tail" if heavy_tail else "fisher_jenks"

    if key in ("head_tail", "headtail", "head_tail_breaks"):
        chosen = "HeadTailBreaks"
        bounds = classify_head_tail(arr, max_classes=max(int(k), 5))
    elif key == "quantile":
        chosen = "Quantile"
        qs = np.linspace(0.0, 1.0, max(2, int(k)) + 1)
        bounds = sorted(set(round(float(np.quantile(arr, q)), 6) for q in qs))
    else:
        chosen = "FisherJenks"
        bounds = classify_fisher_jenks(arr, k=int(k))

    shares = _class_shares(arr, bounds)
    # 防断层护栏：若非零堆积数据单级占比 > max_single_class_share，尝试重尾/分位数重切
    zero_frac = float(np.mean(arr == 0.0))
    if shares and max(shares) > float(max_single_class_share) and zero_frac < 0.65 and chosen != "Quantile":
        alt_bounds = classify_head_tail(arr, max_classes=max(int(k), 5)) if chosen != "HeadTailBreaks" else []
        alt_shares = _class_shares(arr, alt_bounds) if len(alt_bounds) >= 3 else []
        if alt_shares and max(alt_shares) < max(shares):
            bounds, shares, chosen = alt_bounds, alt_shares, "HeadTailBreaks"
        if max(shares) > float(max_single_class_share):
            qs = np.linspace(0.0, 1.0, max(2, int(k)) + 1)
            q_bounds = sorted(set(round(float(np.quantile(arr, q)), 6) for q in qs))
            q_shares = _class_shares(arr, q_bounds)
            if len(q_bounds) >= 3 and q_shares and max(q_shares) < max(shares):
                bounds, shares, chosen = q_bounds, q_shares, "Quantile"

    return {
        "method": chosen,
        "bounds": [float(b) for b in bounds],
        "class_shares": shares,
        "zero_centered": False,
        "norm_vcenter": None,
    }


def compute_shared_series_bounds(
    series_values: Any,
    *,
    method: str = "auto",
    k: int = 5,
    zero_centered: bool = False,
) -> dict[str, Any]:
    """多期小倍数图（同 ``series_id``）全局统一色标边界计算，确保各期 ``applied_bounds`` 严格一致。"""
    import numpy as np

    chunks = [_finite_1d(vals) for vals in (series_values or [])]
    chunks = [c for c in chunks if c.size > 0]
    if not chunks:
        return {"method": "empty", "bounds": [0.0, 1.0], "class_shares": [1.0], "zero_centered": False, "norm_vcenter": None}
    pooled = np.concatenate(chunks)
    return classify_values(pooled, method=method, k=k, zero_centered=zero_centered)


def compute_meridian_convergence(
    crs: Any,
    center_xy: tuple[float, float] | None = None,
    *,
    center_lonlat: tuple[float, float] | None = None,
) -> float:
    """基于 ``pyproj.Proj.get_factors(lon, lat).meridian_convergence`` 计算中心子午线收敛角 γ（度）。

    地理坐标系、无效 CRS 或柱面正轴投影返回 0.0。
    """
    try:
        from pyproj import CRS, Proj, Transformer  # type: ignore
    except Exception:
        return 0.0

    try:
        if isinstance(crs, int):
            crs_obj = CRS.from_epsg(crs)
        elif isinstance(crs, str) and crs.strip().isdigit():
            crs_obj = CRS.from_epsg(int(crs.strip()))
        else:
            crs_obj = CRS.from_user_input(crs)
    except Exception:
        return 0.0

    if crs_obj.is_geographic:
        return 0.0

    lon: float | None = None
    lat: float | None = None
    if center_lonlat is not None:
        lon, lat = float(center_lonlat[0]), float(center_lonlat[1])
    elif center_xy is not None:
        try:
            transformer = Transformer.from_crs(crs_obj, CRS.from_epsg(4326), always_xy=True)
            lon, lat = transformer.transform(float(center_xy[0]), float(center_xy[1]))
        except Exception:
            return 0.0
    if lon is None or lat is None or not (math.isfinite(lon) and math.isfinite(lat)):
        return 0.0
    if abs(lon) > 180.0 or abs(lat) > 90.0:
        return 0.0

    try:
        proj = Proj(crs_obj)
        factors = proj.get_factors(lon, lat)
        gamma = float(factors.meridian_convergence)
        return gamma if math.isfinite(gamma) else 0.0
    except Exception:
        return 0.0


def patch_spec_to_hints(
    patch_ops: list[dict[str, Any]] | dict[str, Any],
    *,
    current_spec: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """将合规白名单 ``patch_spec`` 翻译为 :func:`design_layout` 可消费的 ``hints`` 字典。"""
    targets = patch_ops.get("targets", []) if isinstance(patch_ops, dict) else list(patch_ops or [])
    hints: dict[str, Any] = {}
    overrides: dict[str, Any] = {}
    for item in targets:
        if not isinstance(item, dict):
            continue
        op = str(item.get("op") or "").strip()
        val = item.get("value")
        params = item.get("params") if isinstance(item.get("params"), dict) else {}
        if op == "legend.move":
            pos = str(val or "outside_bottom").strip().lower()
            hints["legend_move"] = pos
            if pos.startswith("outside"):
                hints["legend_outside"] = True
            elif pos in facts_mod.CORNER_KEYS:
                hints["legend_outside"] = False
                hints["legend_corner"] = pos
        elif op == "legend.precision":
            try:
                hints["legend_precision"] = max(0, min(2, int(val)))
            except (TypeError, ValueError):
                hints["legend_precision"] = 2
        elif op == "classification.method":
            hints["classification_method"] = str(val or "fisher_jenks").strip()
            if "classes" in params:
                try:
                    hints["class_count"] = max(2, min(9, int(params["classes"])))
                except (TypeError, ValueError):
                    pass
        elif op == "colorbar.bounds":
            parsed = _parse_class_bounds(val)
            if len(parsed) >= 2:
                hints["colorbar_bounds"] = parsed
        elif op == "colorbar.diverging_center":
            try:
                hints["diverging_center"] = float(val)
                hints["classification_method"] = "diverging_zero_centered"
            except (TypeError, ValueError):
                pass
        elif op == "labels.top_k":
            try:
                hints["labels_top_k"] = max(0, int(val))
            except (TypeError, ValueError):
                pass
        elif op == "labels.repel":
            hints["labels_repel"] = _as_bool(val)
        elif op == "font.min_pt":
            try:
                pt = max(6.0, float(val))
                hints["font_min_pt"] = pt
                hints["legend_font_pt"] = pt
            except (TypeError, ValueError):
                pass
        elif op == "scalebar.mode":
            hints["scalebar_mode"] = str(val or "graticule_interval").strip()
        elif op == "inset.add":
            hints["inset"] = val if isinstance(val, dict) else {"region": str(val or "south_sea")}
        elif op.startswith("title."):
            sub = op.split(".", 1)[1]
            if sub == "text":
                hints["title_text"] = str(val or "")
            elif sub in ("height_pt", "pt", "size"):
                try:
                    hints["title_pt"] = float(val)
                except (TypeError, ValueError):
                    pass
            elif sub == "lines":
                try:
                    hints["title_lines"] = int(val)
                except (TypeError, ValueError):
                    pass
            else:
                overrides[op] = val
        elif op.startswith("frame."):
            sub = op.split(".", 1)[1]
            if sub == "graticule":
                hints["graticule"] = _as_bool(val)
            else:
                overrides[op] = val
    if overrides:
        hints["overrides"] = overrides
    return hints


__all__ = [
    "design_layout",
    "normalize_intent",
    "nice_length",
    "nice_division",
    "format_class_labels",
    "suggest_fixes",
    "empty_facts",
    "PAPERS",
    "classify_fisher_jenks",
    "classify_head_tail",
    "classify_diverging_zero_centered",
    "classify_values",
    "compute_shared_series_bounds",
    "compute_meridian_convergence",
    "patch_spec_to_hints",
]