# -*- coding: utf-8 -*-
"""出版级制图确定性硬门禁（模块 D：H1–H14，零容忍阻断，零 arcpy 依赖）。

设计定位（严格遵循 DAIR-565 v1.1 §3.1–§3.2 与 DAIR-580 §3）：
- 与 :mod:`gis_cli.cartography.score` 彻底解耦——``score.py`` 继续只做可解释打分（信息），
  **本模块是唯一的确定性放行闸门**；
- 覆盖 **H1–H14** 全部 14 项确定性硬指标（含直接复用 ``qc.py`` 既有的图例 8mm 外环带 ``>0.45``
  压盖判定、H8 统一 **CIEDE2000 ΔE00 ≥ 15**、H12 分类图例覆盖、H13 子午线收敛角 1.5° 容差、
  H14 图例极值与附表量级一致性）；
- 判定纪律：**``unmeasured``（``ok=None``）在 blocking 模式下绝不当作 pass**；
- 每条检查均产出标准契约字段（含可一键复现的 ``repro`` CLI 命令），支持
  ``python -m gis_cli.cartography.gate --image <png> --spec <spec.json> [--only H2]`` 独立复现。
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

from . import color_metrics
from . import design as design_mod
from . import qc as qc_mod

_CJK_PROBE = "国土地类界线"
_LATIN_ONLY_HINTS = ("dejavu", "arial", "helvetica", "times", "courier", "liberation", "bitstream")
_METRIC_UNITS = frozenset({"m", "km", "meter", "meters", "kilometer", "kilometers", "米", "千米"})
_GEO_EPSGS = frozenset({4326, 4490, 4214, 4610, 4269, 4258})
_NUM_RE = re.compile(r"-?\d+(?:,\d{3})*(?:\.\d+)?")

#: H1–H14 标准名称映射
HARD_CHECK_IDS: tuple[str, ...] = tuple(f"H{i}" for i in range(1, 15))
HARD_CHECK_NAMES: dict[str, str] = {
    "H1": "font_cjk_missing",
    "H2": "legend_covers_data",
    "H3": "label_collision_rate",
    "H4": "series_bounds_mismatch",
    "H5": "diverging_center_unanchored",
    "H6": "metric_scalebar_on_geographic",
    "H7": "categorical_continuous_cmap",
    "H8": "colorblind_deltaE",
    "H9": "ink_ratio_extremes",
    "H10": "legend_label_precision",
    "H11": "scale_bar_not_round",
    "H12": "legend_category_coverage",
    "H13": "north_arrow_convergence",
    "H14": "legend_range_vs_table",
}


def _repro_cmd(check_id: str, image_path: str, spec_path: str) -> str:
    img = image_path or "<image.png>"
    sp = spec_path or "<map.spec.json>"
    return f"python -m gis_cli.cartography.gate --image {img} --spec {sp} --only {check_id}"


def _make_check(
    check_id: str,
    *,
    ok: bool | None,
    measured: dict[str, Any],
    threshold: dict[str, Any],
    where: str,
    detail: str,
    image_path: str = "",
    spec_path: str = "",
    level: str = "blocking",
    name: str = "",
) -> dict[str, Any]:
    return {
        "check_id": check_id,
        "name": name or HARD_CHECK_NAMES.get(check_id, check_id.lower()),
        "level": level,
        "ok": ok,
        "unmeasured": ok is None,
        "measured": measured,
        "threshold": threshold,
        "where": where,
        "repro": _repro_cmd(check_id, image_path, spec_path),
        "detail": detail,
    }


def _box_tuple(raw: Any) -> tuple[float, float, float, float] | None:
    if isinstance(raw, (list, tuple)) and len(raw) == 4:
        try:
            return (float(raw[0]), float(raw[1]), float(raw[2]), float(raw[3]))
        except (TypeError, ValueError):
            return None
    if isinstance(raw, Mapping) and all(k in raw for k in ("x", "y", "w", "h")):
        try:
            return (float(raw["x"]), float(raw["y"]), float(raw["w"]), float(raw["h"]))
        except (TypeError, ValueError):
            return None
    return None


def _parse_crs(spec: Mapping[str, Any]):
    try:
        from pyproj import CRS  # type: ignore
    except Exception:
        return None
    crs_block = spec.get("crs")
    candidates = []
    if isinstance(crs_block, Mapping):
        for k in ("wkt", "proj4", "wkid", "epsg", "name"):
            if crs_block.get(k):
                candidates.append(crs_block[k])
    elif crs_block:
        candidates.append(crs_block)
    if spec.get("crs_epsg"):
        candidates.append(spec["crs_epsg"])
    for cand in candidates:
        try:
            if isinstance(cand, int):
                return CRS.from_epsg(cand)
            s = str(cand).strip()
            if s.isdigit():
                return CRS.from_epsg(int(s))
            if s:
                return CRS.from_user_input(s)
        except Exception:
            continue
    return None


def _is_geographic_crs(spec: Mapping[str, Any]) -> bool | None:
    crs_obj = _parse_crs(spec)
    if crs_obj is not None:
        return bool(crs_obj.is_geographic)
    crs_block = spec.get("crs") if isinstance(spec.get("crs"), Mapping) else {}
    if "is_geographic" in crs_block:
        return bool(crs_block["is_geographic"])
    if "is_projected" in crs_block:
        return not bool(crs_block["is_projected"])
    epsg = spec.get("crs_epsg") or crs_block.get("wkid") or crs_block.get("epsg")
    if epsg is not None:
        try:
            return int(epsg) in _GEO_EPSGS
        except (TypeError, ValueError):
            pass
    return None


def _legend_entries(spec: Mapping[str, Any]) -> list[dict[str, Any]]:
    renderer = spec.get("renderer") if isinstance(spec.get("renderer"), Mapping) else {}
    raw = renderer.get("legend_entries") or spec.get("legend_items") or []
    return [dict(item) for item in raw if isinstance(item, Mapping)]


def _page_metrics_no_arcpy(image_path: str, spec: Mapping[str, Any]) -> tuple[float, float, float] | None:
    if not image_path or not Path(image_path).is_file():
        return None
    return qc_mod._page_metrics(None, image_path, dict(spec))


# ------------------------------------------------------------------ H1–H14 逐项实现

def _check_h1_font_cjk(spec: Mapping[str, Any], image_path: str, spec_path: str) -> dict[str, Any]:
    typo = spec.get("typography") if isinstance(spec.get("typography"), Mapping) else {}
    title = spec.get("title") if isinstance(spec.get("title"), Mapping) else {}
    font_path = str(typo.get("font_path") or typo.get("path") or "").strip()
    font_family = str(typo.get("font_family") or typo.get("family") or title.get("font") or "").strip()

    # 若渲染层显式标记了 cjk_verified=False，立即判红
    if typo.get("cjk_verified") is False:
        return _make_check(
            "H1", ok=False,
            measured={"font_family": font_family, "font_path": font_path, "cjk_verified": False},
            threshold={"tofu_count": 0},
            where="typography.font_family",
            detail=f"渲染字体 {font_family or '(未知)'} 未通过中文字形验证，存在方框(tofu)风险",
            image_path=image_path, spec_path=spec_path,
        )

    # 检测是否落入典型纯西文字体
    low_fam = font_family.lower()
    if low_fam and any(tok in low_fam for tok in _LATIN_ONLY_HINTS):
        return _make_check(
            "H1", ok=False,
            measured={"font_family": font_family, "font_path": font_path, "missing_chars": list(_CJK_PROBE)},
            threshold={"tofu_count": 0},
            where="typography.font_family",
            detail=f"字体落回纯西文字体 {font_family}，中文将渲染为方框(tofu)",
            image_path=image_path, spec_path=spec_path,
        )

    # 通过 FT2Font 实测探针字形表
    resolved_path = font_path
    if not resolved_path and font_family:
        try:
            from matplotlib import font_manager  # type: ignore

            alias = {"宋体": "SimSun", "黑体": "SimHei", "微软雅黑": "Microsoft YaHei", "仿宋": "FangSong", "楷体": "KaiTi"}
            cand = font_manager.findfont(alias.get(font_family, font_family), fallback_to_default=True)
            resolved_path = str(cand or "")
        except Exception:
            resolved_path = ""

    if not resolved_path or not Path(resolved_path).is_file():
        return _make_check(
            "H1", ok=None,
            measured={"font_family": font_family, "font_path": resolved_path},
            threshold={"tofu_count": 0},
            where="typography.font_path",
            detail="缺少字体路径或无法定位字体文件，无法验证中文字形（unmeasured）",
            image_path=image_path, spec_path=spec_path,
        )

    try:
        from matplotlib.ft2font import FT2Font  # type: ignore

        ft = FT2Font(resolved_path)
        cmap = ft.get_charmap()
        missing = [ch for ch in _CJK_PROBE if ord(ch) not in cmap or int(cmap[ord(ch)]) == 0]
        ok = len(missing) == 0
        return _make_check(
            "H1", ok=ok,
            measured={"font_family": font_family or Path(resolved_path).stem, "font_path": resolved_path, "missing_chars": missing},
            threshold={"tofu_count": 0},
            where=f"font={Path(resolved_path).name}",
            detail=(f"中文字形完备（探针「{_CJK_PROBE}」全部命中）" if ok else f"字体缺失中文探针字形 {missing}（将渲染方框）"),
            image_path=image_path, spec_path=spec_path,
        )
    except Exception as exc:
        return _make_check(
            "H1", ok=None,
            measured={"font_path": resolved_path, "error": str(exc)[:120]},
            threshold={"tofu_count": 0},
            where="typography.font_path",
            detail=f"字体解析失败，无法验证中文字形（unmeasured）: {exc}",
            image_path=image_path, spec_path=spec_path,
        )


def _check_h2_legend_covers_data(spec: Mapping[str, Any], image_path: str, spec_path: str) -> dict[str, Any]:
    """直接复用 ``qc.py`` 的 8mm 外环带 + 0.45 阈值（DAIR-565 v1.1 §3.2 过审定稿）。"""
    legend = spec.get("legend") if isinstance(spec.get("legend"), Mapping) else {}
    if not legend or not legend.get("needed", True):
        return _make_check(
            "H2", ok=True,
            measured={"coverage_ratio": 0.0, "legend_needed": False},
            threshold={"max": 0.45, "band_mm": qc_mod._LEGEND_BAND_MM},
            where="legend=none",
            detail="无图例，跳过压盖检查",
            image_path=image_path, spec_path=spec_path,
        )

    legend_box = _box_tuple(legend.get("overlay_box")) or _box_tuple(legend)
    frame_box = _box_tuple(spec.get("map_frame"))
    if legend.get("outside") and legend_box and frame_box and not qc_mod._boxes_overlap(legend_box, frame_box):
        return _make_check(
            "H2", ok=True,
            measured={"coverage_ratio": 0.0, "outside_frame": True},
            threshold={"max": 0.45, "band_mm": qc_mod._LEGEND_BAND_MM},
            where=f"legend.rect={list(legend_box)}",
            detail="图例整体位于地图框外，未压盖主数据区",
            image_path=image_path, spec_path=spec_path,
        )
    if not legend_box or not frame_box:
        return _make_check(
            "H2", ok=None,
            measured={"legend_box": legend_box, "frame_box": frame_box},
            threshold={"max": 0.45, "band_mm": qc_mod._LEGEND_BAND_MM},
            where="legend.rect",
            detail="缺少 legend 或 map_frame 几何框，无法量测图例压盖（unmeasured）",
            image_path=image_path, spec_path=spec_path,
        )
    if not qc_mod._boxes_overlap(legend_box, frame_box):
        return _make_check(
            "H2", ok=True,
            measured={"coverage_ratio": 0.0, "outside_frame": True},
            threshold={"max": 0.45, "band_mm": qc_mod._LEGEND_BAND_MM},
            where=f"legend.rect={list(legend_box)}",
            detail="图例框与地图框无交集，未压盖主数据区",
            image_path=image_path, spec_path=spec_path,
        )

    metrics = _page_metrics_no_arcpy(image_path, spec)
    if metrics is None:
        return _make_check(
            "H2", ok=None,
            measured={"image_path": image_path},
            threshold={"max": 0.45, "band_mm": qc_mod._LEGEND_BAND_MM},
            where=f"legend.rect={list(legend_box)}",
            detail="缺少可读取图片，无法执行 8mm 外环带像素压盖量测（unmeasured）",
            image_path=image_path, spec_path=spec_path,
        )
    coverage = qc_mod._legend_data_coverage(image_path, metrics, legend_box, frame_box)
    if coverage is None:
        return _make_check(
            "H2", ok=None,
            measured={"coverage_ratio": None},
            threshold={"max": 0.45, "band_mm": qc_mod._LEGEND_BAND_MM},
            where=f"legend.rect={list(legend_box)}",
            detail="图例 8mm 外环带有效像素不足，无法量测压盖（unmeasured）",
            image_path=image_path, spec_path=spec_path,
        )
    qc_verdict = qc_mod._legend_cover_check(coverage, where=f"图例周边 {qc_mod._LEGEND_BAND_MM:.0f}mm 外环带墨迹占比")
    return _make_check(
        "H2", ok=bool(qc_verdict["ok"]),
        measured={"coverage_ratio": round(float(coverage), 4), "band_mm": qc_mod._LEGEND_BAND_MM},
        threshold={"max": 0.45},
        where=f"legend.rect={[round(v, 1) for v in legend_box]}",
        detail=str(qc_verdict["detail"]),
        image_path=image_path, spec_path=spec_path,
    )


def _check_h3_label_collision(
    spec: Mapping[str, Any],
    image_path: str,
    spec_path: str,
    *,
    label_boxes: Sequence[Sequence[float]] | None = None,
) -> dict[str, Any]:
    labels_cfg = spec.get("labels") if isinstance(spec.get("labels"), Mapping) else {}
    boxes = list(label_boxes) if label_boxes is not None else labels_cfg.get("rendered_boxes")
    enabled = bool(labels_cfg.get("enabled", False))

    if boxes is None:
        if not enabled:
            return _make_check(
                "H3", ok=True,
                measured={"label_count": 0, "collision_rate": 0.0},
                threshold={"max_rate": 0.02},
                where="labels=disabled",
                detail="未启用要素注记，无碰撞",
                image_path=image_path, spec_path=spec_path,
            )
        return _make_check(
            "H3", ok=None,
            measured={"label_boxes": None, "enabled": True},
            threshold={"max_rate": 0.02},
            where="labels.rendered_boxes",
            detail="注记已启用但渲染层未回传 label_boxes，无法量测碰撞率（unmeasured，不得当 pass）",
            image_path=image_path, spec_path=spec_path,
        )

    valid_boxes: list[tuple[float, float, float, float]] = []
    for b in boxes:
        if isinstance(b, (list, tuple)) and len(b) == 4:
            x0, y0, x1, y1 = float(b[0]), float(b[1]), float(b[2]), float(b[3])
            valid_boxes.append((min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1)))
    n = len(valid_boxes)
    if n <= 1:
        return _make_check(
            "H3", ok=True,
            measured={"label_count": n, "collision_pairs": 0, "clipped_count": 0, "collision_rate": 0.0},
            threshold={"max_rate": 0.02},
            where="labels.rendered_boxes",
            detail=f"注记 {n} 条，无两两碰撞",
            image_path=image_path, spec_path=spec_path,
        )

    collision_pairs = 0
    for i in range(n):
        ax0, ay0, ax1, ay1 = valid_boxes[i]
        for j in range(i + 1, n):
            bx0, by0, bx1, by1 = valid_boxes[j]
            if not (ax1 <= bx0 or bx1 <= ax0 or ay1 <= by0 or by1 <= ay0):
                collision_pairs += 1

    clipped = 0
    frame_px = spec.get("map_frame_px")
    if isinstance(frame_px, (list, tuple)) and len(frame_px) == 4:
        fx0, fy0, fx1, fy1 = (float(v) for v in frame_px)
        for bx0, by0, bx1, by1 in valid_boxes:
            if bx0 < fx0 - 2.0 or by0 < fy0 - 2.0 or bx1 > fx1 + 2.0 or by1 > fy1 + 2.0:
                clipped += 1

    rate = (collision_pairs + clipped) / float(n)
    ok = rate <= 0.02
    return _make_check(
        "H3", ok=ok,
        measured={
            "label_count": n,
            "collision_pairs": collision_pairs,
            "clipped_count": clipped,
            "collision_rate": round(rate, 4),
        },
        threshold={"max_rate": 0.02},
        where="labels.rendered_boxes",
        detail=(
            f"注记 {n} 条，碰撞对 {collision_pairs}、裁切 {clipped}，碰撞率 {rate:.2%}（≤2%）"
            if ok
            else f"注记 {n} 条，碰撞对 {collision_pairs}、裁切 {clipped}，碰撞率 {rate:.2%} > 2%"
        ),
        image_path=image_path, spec_path=spec_path,
    )


def _extract_applied_bounds(spec: Mapping[str, Any]) -> list[float] | None:
    renderer = spec.get("renderer") if isinstance(spec.get("renderer"), Mapping) else {}
    raw = renderer.get("applied_bounds")
    if not raw:
        raw = spec.get("applied_bounds")
    if isinstance(raw, (list, tuple)) and len(raw) >= 2:
        try:
            return [float(x) for x in raw]
        except (TypeError, ValueError):
            return None
    return None


def _check_h4_series_bounds(
    spec: Mapping[str, Any],
    image_path: str,
    spec_path: str,
    *,
    peer_specs: Sequence[Mapping[str, Any]] | None = None,
) -> dict[str, Any]:
    series_id = str(spec.get("series_id") or (spec.get("renderer") or {}).get("series_id") or "").strip()
    peers = list(peer_specs or [])
    if series_id and peers:
        same_series = [
            p for p in peers
            if not str(p.get("series_id") or (p.get("renderer") or {}).get("series_id") or "").strip()
            or str(p.get("series_id") or (p.get("renderer") or {}).get("series_id") or "").strip() == series_id
        ]
    else:
        same_series = peers

    if not same_series:
        return _make_check(
            "H4", ok=True,
            measured={"series_id": series_id, "series_count": 1},
            threshold={"max_abs_diff": 1e-9},
            where="renderer.applied_bounds",
            detail="单幅地图，无跨期色标比对需求",
            image_path=image_path, spec_path=spec_path,
        )

    all_specs = [spec, *same_series]
    bounds_list = [_extract_applied_bounds(s) for s in all_specs]
    if any(b is None for b in bounds_list):
        missing_idx = [i for i, b in enumerate(bounds_list) if b is None]
        return _make_check(
            "H4", ok=False,
            measured={"series_id": series_id, "series_count": len(all_specs), "missing_indices": missing_idx},
            threshold={"max_abs_diff": 1e-9},
            where="renderer.applied_bounds",
            detail=f"系列 {series_id or '(未命名)'} 中第 {missing_idx} 份图缺失 applied_bounds",
            image_path=image_path, spec_path=spec_path,
        )

    ref = bounds_list[0]
    assert ref is not None
    max_diff = 0.0
    length_mismatch = False
    for other in bounds_list[1:]:
        assert other is not None
        if len(other) != len(ref):
            length_mismatch = True
            break
        diff = max((abs(a - b) for a, b in zip(ref, other)), default=0.0)
        max_diff = max(max_diff, diff)

    ok = (not length_mismatch) and (max_diff <= 1e-9)
    return _make_check(
        "H4", ok=ok,
        measured={
            "series_id": series_id,
            "series_count": len(all_specs),
            "length_mismatch": length_mismatch,
            "max_abs_diff": max_diff,
            "ref_bounds": ref,
        },
        threshold={"max_abs_diff": 1e-9},
        where="renderer.applied_bounds",
        detail=(
            f"{len(all_specs)} 期地图共享唯一 applied_bounds（max_diff={max_diff:.2e}）"
            if ok
            else f"{len(all_specs)} 期地图 applied_bounds 不一致（length_mismatch={length_mismatch}, max_diff={max_diff:.4g}）"
        ),
        image_path=image_path, spec_path=spec_path,
    )


def _check_h5_diverging_center(spec: Mapping[str, Any], image_path: str, spec_path: str) -> dict[str, Any]:
    renderer = spec.get("renderer") if isinstance(spec.get("renderer"), Mapping) else {}
    data_nature = str(renderer.get("data_nature") or spec.get("data_nature") or "").upper()
    cmap_type = str(renderer.get("cmap_type") or spec.get("cmap_type") or "").lower()
    cmap_name = str(renderer.get("cmap_name") or renderer.get("color_ramp") or spec.get("cmap_name") or "")
    vcenter = renderer.get("norm_vcenter", spec.get("norm_vcenter"))

    is_diverging = (
        data_nature == "DIVERGING"
        or cmap_type == "diverging"
        or color_metrics.classify_cmap_type(cmap_name) == "diverging"
        or vcenter is not None
    )
    if not is_diverging:
        return _make_check(
            "H5", ok=True,
            measured={"diverging": False},
            threshold={"center": 0.0, "tol": 1e-12},
            where="renderer.norm_vcenter",
            detail="非发散专题图，无需零点锚定",
            image_path=image_path, spec_path=spec_path,
        )

    bounds = _extract_applied_bounds(spec)
    reasons: list[str] = []
    if vcenter is not None and abs(float(vcenter)) >= 1e-12:
        reasons.append(f"norm_vcenter={vcenter} != 0")
    center_val: float | None = None
    if bounds is not None and len(bounds) >= 3:
        if len(bounds) % 2 == 0:
            reasons.append(f"边界数 {len(bounds)} 为偶数（类数为奇数），无法将 0 锚定于正中索引")
        else:
            center_idx = len(bounds) // 2
            center_val = float(bounds[center_idx])
            if abs(center_val) >= 1e-12:
                reasons.append(f"applied_bounds[{center_idx}]={center_val} != 0")
    elif vcenter is None:
        reasons.append("发散图缺失 norm_vcenter 与 applied_bounds，无法确认零点锚定")

    ok = len(reasons) == 0
    return _make_check(
        "H5", ok=ok,
        measured={"norm_vcenter": vcenter, "center_bound": center_val, "applied_bounds": bounds},
        threshold={"center": 0.0, "tol": 1e-12},
        where="renderer.applied_bounds / norm_vcenter",
        detail=("发散色带中心严格锚定 0" if ok else "发散色带未锚零：" + "；".join(reasons)),
        image_path=image_path, spec_path=spec_path,
    )


def _check_h6_geo_metric_scalebar(spec: Mapping[str, Any], image_path: str, spec_path: str) -> dict[str, Any]:
    sb = spec.get("scale_bar") if isinstance(spec.get("scale_bar"), Mapping) else {}
    visible = bool(sb.get("visible", False))
    if not visible:
        return _make_check(
            "H6", ok=True,
            measured={"scale_bar_visible": False},
            threshold={"forbid_metric_on_geographic": True},
            where="scale_bar",
            detail="未绘制米制比例尺（或已按地理坐标系规则省略）",
            image_path=image_path, spec_path=spec_path,
        )

    is_geo = _is_geographic_crs(spec)
    if is_geo is None:
        return _make_check(
            "H6", ok=None,
            measured={"crs_known": False, "scale_bar_visible": True},
            threshold={"forbid_metric_on_geographic": True},
            where="crs / scale_bar",
            detail="缺少 CRS 信息，无法核验米制比例尺与投影合法性（unmeasured）",
            image_path=image_path, spec_path=spec_path,
        )

    unit_raw = str(sb.get("unit") or sb.get("units") or sb.get("unit_label") or "m").strip().lower()
    mode = str(sb.get("mode") or "").strip().lower()
    is_metric = (unit_raw in _METRIC_UNITS or "meter" in unit_raw or "米" in unit_raw) and mode != "graticule_interval"
    ok = not (is_geo and is_metric)
    return _make_check(
        "H6", ok=ok,
        measured={"is_geographic": is_geo, "scale_bar_unit": unit_raw, "scale_bar_visible": True},
        threshold={"forbid_metric_on_geographic": True},
        where="scale_bar",
        detail=(
            "投影坐标系下使用米制比例尺，物理合法"
            if ok
            else f"地理坐标系（度）下非法绘制单值米制比例尺（unit={unit_raw}），须先投影或改用经纬网"
        ),
        image_path=image_path, spec_path=spec_path,
    )


def _check_h7_categorical_cmap(spec: Mapping[str, Any], image_path: str, spec_path: str) -> dict[str, Any]:
    renderer = spec.get("renderer") if isinstance(spec.get("renderer"), Mapping) else {}
    data_nature = str(renderer.get("data_nature") or spec.get("data_nature") or "").upper()
    mode = str(renderer.get("mode") or "").lower()
    is_cat = data_nature == "CATEGORICAL" or mode == "unique"
    if not is_cat:
        return _make_check(
            "H7", ok=True,
            measured={"categorical": False},
            threshold={"require_qualitative": True},
            where="renderer.cmap_name",
            detail="非分类专题图，跳过分类连续色带误用检查",
            image_path=image_path, spec_path=spec_path,
        )

    cmap_name = str(renderer.get("cmap_name") or renderer.get("color_ramp") or spec.get("cmap_name") or "").strip()
    cmap_type = str(renderer.get("cmap_type") or spec.get("cmap_type") or "").strip().lower()
    inferred = color_metrics.classify_cmap_type(cmap_name)
    is_qual = (cmap_name.lower() in color_metrics.QUALITATIVE_CMAP_NAMES) or (cmap_type == "qualitative" and inferred != "continuous")
    misused_continuous = (cmap_type in ("continuous", "sequential", "diverging") and not is_qual) or (
        inferred in ("continuous", "diverging") and not is_qual
    )
    ok = not misused_continuous
    return _make_check(
        "H7", ok=ok,
        measured={"data_nature": "CATEGORICAL", "cmap_name": cmap_name, "cmap_type": cmap_type or inferred},
        threshold={"require_qualitative": True},
        where="renderer.cmap_name",
        detail=(
            f"分类图使用定性色板（{cmap_name or cmap_type or '自定义分类色'}），语义正确"
            if ok
            else f"分类图误用连续/发散色带（cmap_name={cmap_name!r}, cmap_type={cmap_type or inferred!r}）"
        ),
        image_path=image_path, spec_path=spec_path,
    )


def _check_h8_colorblind_delta_e(spec: Mapping[str, Any], image_path: str, spec_path: str) -> dict[str, Any]:
    renderer = spec.get("renderer") if isinstance(spec.get("renderer"), Mapping) else {}
    entries = _legend_entries(spec)
    colors = [e["color"] for e in entries if e.get("color")]
    if not colors and isinstance(renderer.get("palette"), (list, tuple)):
        colors = list(renderer["palette"])
    if len(colors) < 2:
        class_cnt = int(renderer.get("class_count") or 0)
        if class_cnt >= 2 and (spec.get("legend") or {}).get("needed", False):
            return _make_check(
                "H8", ok=None,
                measured={"color_count": len(colors), "class_count": class_cnt},
                threshold={"min_delta_e00": 15.0, "formula": "CIEDE2000"},
                where="renderer.legend_entries",
                detail="多级分类缺少图例色值，无法计算色盲 ΔE00（unmeasured）",
                image_path=image_path, spec_path=spec_path,
            )
        return _make_check(
            "H8", ok=True,
            measured={"color_count": len(colors)},
            threshold={"min_delta_e00": 15.0, "formula": "CIEDE2000"},
            where="renderer.legend_entries",
            detail="单类别或无色阶对比，跳过 ΔE00 检查",
            image_path=image_path, spec_path=spec_path,
        )

    ok, stats = color_metrics.is_colorblind_safe(colors, min_delta_e=15.0, cvd_modes=("deuteranopia", "protanopia"))
    min_de = stats.get("min_delta_e")
    return _make_check(
        "H8", ok=ok,
        measured={
            "min_delta_e00": min_de,
            "worst_mode": stats.get("worst_mode"),
            "worst_pair": stats.get("worst_pair"),
            "color_count": len(colors),
        },
        threshold={"min_delta_e00": 15.0, "formula": "CIEDE2000", "cvd": ["deuteranopia", "protanopia"]},
        where="renderer.legend_entries",
        detail=(
            f"色盲模拟相邻类最小 CIEDE2000 ΔE00 = {min_de:.2f} ≥ 15.0（通过）"
            if ok
            else f"色盲模拟（{stats.get('worst_mode')}）相邻类 {stats.get('worst_pair')} ΔE00 = {min_de:.2f} < 15.0"
        ),
        image_path=image_path, spec_path=spec_path,
    )


def _check_h9_ink_ratio(spec: Mapping[str, Any], image_path: str, spec_path: str) -> dict[str, Any]:
    renderer = spec.get("renderer") if isinstance(spec.get("renderer"), Mapping) else {}
    is_raster = (
        str(renderer.get("mode") or "").strip().lower() in ("raster_stretch", "raster_unique")
        or bool(spec.get("primary_is_raster"))
    )
    max_ink_ratio = 0.92 if is_raster else 0.60
    max_pct_str = f"{int(round(max_ink_ratio * 100))}%"

    # 合规子项（DAIR-565 §3.7）：对外发布涉中国边界地图必须有审图号
    if spec.get("publication") and spec.get("involves_china_boundary") and not str(spec.get("approval_number") or "").strip():
        return _make_check(
            "H9", ok=False,
            measured={"publication": True, "involves_china_boundary": True, "approval_number": ""},
            threshold={"ink_ratio_range": [0.01, max_ink_ratio], "approval_number_required": True},
            where="approval_number",
            detail="对外发布涉中国边界地图缺失审图号（违反地图管理条例合规阻断）",
            image_path=image_path, spec_path=spec_path,
        )

    if not image_path or not Path(image_path).is_file():
        return _make_check(
            "H9", ok=None,
            measured={"image_path": image_path},
            threshold={"ink_ratio_range": [0.01, max_ink_ratio]},
            where="map_frame",
            detail="缺少可读取图片，无法量测非白像素墨迹比（unmeasured）",
            image_path=image_path, spec_path=spec_path,
        )

    frame_box = _box_tuple(spec.get("map_frame"))
    metrics = _page_metrics_no_arcpy(image_path, spec)
    box_px = qc_mod._px_rect(frame_box, metrics) if (frame_box and metrics) else None
    stats = qc_mod._image_flatness(image_path, box_px)
    if stats is None:
        return _make_check(
            "H9", ok=None,
            measured={"ink_ratio": None},
            threshold={"ink_ratio_range": [0.01, max_ink_ratio]},
            where="map_frame",
            detail="图片像素量测失败（unmeasured）",
            image_path=image_path, spec_path=spec_path,
        )
    ink_ratio, gray_std = stats
    ok = (0.01 <= ink_ratio <= max_ink_ratio) and (gray_std >= 1.5)
    return _make_check(
        "H9", ok=ok,
        measured={"ink_ratio": round(ink_ratio, 4), "gray_std": round(gray_std, 2), "primary_is_raster": is_raster},
        threshold={"min_ink_ratio": 0.01, "max_ink_ratio": max_ink_ratio},
        where="map_frame",
        detail=(
            f"主图框非白像素占比 {ink_ratio:.2%}（灰度标准差 {gray_std:.1f}），落在 [1%, {max_pct_str}] 合理区间"
            if ok
            else f"主图框非白像素占比 {ink_ratio:.2%}（灰度标准差 {gray_std:.1f}），超出 [1%, {max_pct_str}] 合理区间"
        ),
        image_path=image_path, spec_path=spec_path,
    )


def _check_h10_legend_precision(spec: Mapping[str, Any], image_path: str, spec_path: str) -> dict[str, Any]:
    legend = spec.get("legend") if isinstance(spec.get("legend"), Mapping) else {}
    entries = _legend_entries(spec)
    if not legend.get("needed", True) and not entries:
        return _make_check(
            "H10", ok=True,
            measured={"label_count": 0},
            threshold={"max_decimal_places": 2},
            where="legend.labels",
            detail="无图例标签，跳过小数精度检查",
            image_path=image_path, spec_path=spec_path,
        )
    if not entries:
        return _make_check(
            "H10", ok=None,
            measured={"label_count": 0},
            threshold={"max_decimal_places": 2},
            where="renderer.legend_entries",
            detail="需要图例但缺少 legend_entries，无法校验图例小数位（unmeasured）",
            image_path=image_path, spec_path=spec_path,
        )

    labels = [str(e.get("label") or "") for e in entries]
    noisy = [m for text in labels for m in qc_mod._LONG_DECIMAL.findall(text)]
    ok = len(noisy) == 0
    return _make_check(
        "H10", ok=ok,
        measured={"label_count": len(labels), "noisy_decimals": noisy[:6]},
        threshold={"max_decimal_places": 2},
        where="renderer.legend_entries",
        detail=(
            f"全部 {len(labels)} 条图例标签小数位 ≤2 位，规整无浮点噪声"
            if ok
            else f"图例标签残留超长小数（>2 位）：{noisy[:5]}"
        ),
        image_path=image_path, spec_path=spec_path,
    )


def _check_h11_scale_bar_round(spec: Mapping[str, Any], image_path: str, spec_path: str) -> dict[str, Any]:
    sb = spec.get("scale_bar") if isinstance(spec.get("scale_bar"), Mapping) else {}
    if not sb.get("visible", False):
        return _make_check(
            "H11", ok=True,
            measured={"visible": False},
            threshold={"clean_1_2_5": True},
            where="scale_bar",
            detail="比例尺未显示，跳过整数刻度检查",
            image_path=image_path, spec_path=spec_path,
        )
    divisions = float(sb.get("divisions") or 0)
    length_m = float(sb.get("length_m") or 0)
    division_m = float(sb.get("division_m") or (length_m / divisions if divisions > 0 else 0.0))
    if division_m <= 0:
        return _make_check(
            "H11", ok=None,
            measured={"length_m": length_m, "divisions": divisions, "division_m": division_m},
            threshold={"clean_1_2_5": True},
            where="scale_bar",
            detail="比例尺缺少 division_m/length_m，无法校验刻度是否整齐（unmeasured）",
            image_path=image_path, spec_path=spec_path,
        )
    unit_raw = str(sb.get("unit_label") or sb.get("units") or sb.get("unit") or "").lower()
    in_km = ("km" in unit_raw) or ("千米" in unit_raw) or ("kilometer" in unit_raw)
    ok = qc_mod._is_clean_length(division_m, in_km=in_km)
    return _make_check(
        "H11", ok=ok,
        measured={"division_m": division_m, "length_m": length_m, "divisions": int(divisions or 0), "in_km": in_km},
        threshold={"clean_1_2_5": True},
        where="scale_bar",
        detail=(
            f"比例尺单格刻度 {division_m:g} m（{'千米' if in_km else '米'}显示）为整齐整数序列"
            if ok
            else f"比例尺单格刻度 {division_m:g} m 非整齐整数序列"
        ),
        image_path=image_path, spec_path=spec_path,
    )


def _check_h12_legend_category_coverage(
    spec: Mapping[str, Any],
    image_path: str,
    spec_path: str,
    *,
    data_categories: Sequence[Any] | None = None,
) -> dict[str, Any]:
    renderer = spec.get("renderer") if isinstance(spec.get("renderer"), Mapping) else {}
    data_nature = str(renderer.get("data_nature") or spec.get("data_nature") or "").upper()
    mode = str(renderer.get("mode") or "").lower()
    is_cat = data_nature == "CATEGORICAL" or mode == "unique"
    if not is_cat:
        return _make_check(
            "H12", ok=True,
            measured={"categorical": False},
            threshold={"missing_categories": 0},
            where="renderer.legend_entries",
            detail="非分类专题图，跳过分类图例全覆盖检查",
            image_path=image_path, spec_path=spec_path,
        )

    expected_raw = (
        data_categories
        if data_categories is not None
        else (renderer.get("data_categories") or spec.get("data_categories"))
    )
    if expected_raw is None:
        top_vals = (renderer.get("field_stats") or {}).get("values_top") or []
        expected_raw = [item.get("value") for item in top_vals if isinstance(item, Mapping) and item.get("value") is not None]
    expected_set = {str(v).strip() for v in (expected_raw or []) if str(v).strip() != ""}
    if not expected_set:
        return _make_check(
            "H12", ok=None,
            measured={"expected_count": 0},
            threshold={"missing_categories": 0},
            where="renderer.legend_entries",
            detail="未提供分类数据唯一值清单，无法判定分类图例覆盖（unmeasured）",
            image_path=image_path, spec_path=spec_path,
        )

    entries = _legend_entries(spec)
    covered: set[str] = set()
    for item in entries:
        for key in ("code", "value", "label"):
            val = item.get(key)
            if val is not None and str(val).strip() != "":
                covered.add(str(val).strip())
    missing = sorted(expected_set - covered)
    ok = len(missing) == 0
    return _make_check(
        "H12", ok=ok,
        measured={"expected_categories": sorted(expected_set), "legend_covered_count": len(covered), "missing_categories": missing},
        threshold={"missing_categories": 0},
        where="renderer.legend_entries",
        detail=(
            f"图例完整覆盖全部 {len(expected_set)} 个数据类别"
            if ok
            else f"图例遗漏数据中实际存在的类别：{missing}"
        ),
        image_path=image_path, spec_path=spec_path,
    )


def _check_h13_north_arrow_convergence(spec: Mapping[str, Any], image_path: str, spec_path: str) -> list[dict[str, Any]]:
    """H13 子午线收敛角校验（DAIR-580 §3.2 定稿口径）：

    - **blocking**：``|γ − spec.north_arrow.angle_deg| ≤ 1.5°``；
    - **advisory（不进 blocking）**：``|γ| > 5°`` 且 ``graticule_present == False``。
    """
    na = spec.get("north_arrow") if isinstance(spec.get("north_arrow"), Mapping) else {}
    if not na.get("needed", True):
        return [
            _make_check(
                "H13", ok=True,
                measured={"north_arrow_needed": False},
                threshold={"max_angle_err_deg": 1.5},
                where="north_arrow",
                detail="未放置指北针，跳过收敛角校验",
                image_path=image_path, spec_path=spec_path,
            )
        ]

    crs_obj = _parse_crs(spec)
    if crs_obj is None:
        return [
            _make_check(
                "H13", ok=None,
                measured={"crs": None, "gamma_deg": None},
                threshold={"max_angle_err_deg": 1.5},
                where="north_arrow.angle_deg",
                detail="缺少 CRS，无法计算子午线收敛角 γ（unmeasured）",
                image_path=image_path, spec_path=spec_path,
            )
        ]
    if crs_obj.is_geographic:
        return [
            _make_check(
                "H13", ok=True,
                measured={"projected": False, "gamma_deg": 0.0},
                threshold={"max_angle_err_deg": 1.5},
                where="north_arrow",
                detail="地理坐标系无收敛角，γ=0°",
                image_path=image_path, spec_path=spec_path,
            )
        ]

    center_lonlat = spec.get("center_lonlat")
    ext_data = (spec.get("extent") or {}).get("data") if isinstance(spec.get("extent"), Mapping) else None
    if not isinstance(ext_data, Mapping):
        ext_data = spec.get("extent") if isinstance(spec.get("extent"), Mapping) else {}
    gamma: float | None = None
    if isinstance(center_lonlat, (list, tuple)) and len(center_lonlat) == 2:
        gamma = design_mod.compute_meridian_convergence(crs_obj, center_lonlat=(float(center_lonlat[0]), float(center_lonlat[1])))
    elif all(k in ext_data for k in ("xmin", "xmax", "ymin", "ymax")) and (float(ext_data["xmax"]) != float(ext_data["xmin"])):
        cx = (float(ext_data["xmin"]) + float(ext_data["xmax"])) / 2.0
        cy = (float(ext_data["ymin"]) + float(ext_data["ymax"])) / 2.0
        gamma = design_mod.compute_meridian_convergence(crs_obj, center_xy=(cx, cy))
    elif na.get("convergence_deg") is not None:
        gamma = float(na["convergence_deg"])

    if gamma is None:
        return [
            _make_check(
                "H13", ok=None,
                measured={"gamma_deg": None},
                threshold={"max_angle_err_deg": 1.5},
                where="north_arrow.angle_deg",
                detail="缺少图幅中心坐标，无法计算子午线收敛角 γ（unmeasured）",
                image_path=image_path, spec_path=spec_path,
            )
        ]

    # 未显式设置 angle_deg 时默认为 0°（未偏转竖直指北针）
    angle_deg = float(na.get("angle_deg", spec.get("north_arrow_angle_deg", 0.0)) or 0.0)
    err = abs(float(gamma) - angle_deg)
    ok = err <= 1.5
    out = [
        _make_check(
            "H13", ok=ok,
            measured={"gamma_deg": round(float(gamma), 4), "north_arrow_angle_deg": round(angle_deg, 4), "abs_err_deg": round(err, 4)},
            threshold={"max_angle_err_deg": 1.5},
            where="north_arrow.angle_deg",
            detail=(
                f"指北针偏转角 {angle_deg:+.2f}° 与真收敛角 γ={gamma:+.2f}° 误差 {err:.2f}° ≤ 1.5°"
                if ok
                else f"指北针偏转角 {angle_deg:+.2f}° 与真收敛角 γ={gamma:+.2f}° 偏差 {err:.2f}° > 1.5°（圆锥投影未按收敛角偏转）"
            ),
            image_path=image_path, spec_path=spec_path,
        )
    ]

    # 非阻塞提醒（严格按 DAIR-580 审查定论：只旋转指北针不加经纬网不误红）
    graticule_present = bool(spec.get("graticule_present", (spec.get("graticule") or {}).get("drawn", False)))
    if abs(float(gamma)) > 5.0 and not graticule_present:
        out.append(
            _make_check(
                "H13_advisory",
                name="conic_graticule_recommended",
                level="advisory",
                ok=False,
                measured={"gamma_deg": round(float(gamma), 4), "graticule_present": False},
                threshold={"recommend_graticule_above_deg": 5.0},
                where="graticule",
                detail=f"收敛角 |γ|={abs(gamma):.2f}° > 5° 且未绘制经纬网（建议补充经纬网，非阻断）",
                image_path=image_path, spec_path=spec_path,
            )
        )
    return out


def _check_h14_legend_range_vs_table(
    spec: Mapping[str, Any],
    image_path: str,
    spec_path: str,
    *,
    table_summary: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    tbl = table_summary if table_summary is not None else spec.get("table_summary")
    if not isinstance(tbl, Mapping):
        return _make_check(
            "H14", ok=True,
            measured={"table_provided": False},
            threshold={"ratio_range": [0.5, 2.0]},
            where="legend vs table",
            detail="未提供附表数值范围，跳过图数极值量级一致性检查",
            image_path=image_path, spec_path=spec_path,
        )

    t_min = tbl.get("value_min", tbl.get("min"))
    t_max = tbl.get("value_max", tbl.get("max"))
    if t_min is None and t_max is None:
        return _make_check(
            "H14", ok=True,
            measured={"table_provided": True, "table_min": None, "table_max": None},
            threshold={"ratio_range": [0.5, 2.0]},
            where="legend vs table",
            detail="附表未含数值极值，跳过 H14",
            image_path=image_path, spec_path=spec_path,
        )

    # 从 applied_bounds 或图例标签中提取图例数值范围
    nums: list[float] = []
    bounds = _extract_applied_bounds(spec)
    if bounds:
        nums = list(bounds)
    else:
        for entry in _legend_entries(spec):
            for m in _NUM_RE.findall(str(entry.get("label") or "")):
                try:
                    nums.append(float(m.replace(",", "")))
                except ValueError:
                    continue
    if not nums:
        return _make_check(
            "H14", ok=None,
            measured={"legend_numbers": [], "table_min": t_min, "table_max": t_max},
            threshold={"ratio_range": [0.5, 2.0]},
            where="renderer.applied_bounds / legend_entries",
            detail="图例无可读数值边界，无法核验与附表极值一致性（unmeasured）",
            image_path=image_path, spec_path=spec_path,
        )

    l_min, l_max = min(nums), max(nums)
    ratios: dict[str, float] = {}
    problems: list[str] = []

    if t_max is not None and abs(float(t_max)) > 1e-9:
        r_max = abs(l_max) / abs(float(t_max))
        ratios["max_ratio"] = round(r_max, 4)
        if not (0.5 <= r_max <= 2.0):
            problems.append(f"legend_max/table_max={r_max:.3g} ∉ [0.5, 2.0]（{l_max:g} vs {float(t_max):g}）")
    if t_min is not None and abs(float(t_min)) > 1e-9:
        r_min = abs(l_min) / abs(float(t_min))
        ratios["min_ratio"] = round(r_min, 4)
        if not (0.5 <= r_min <= 2.0):
            problems.append(f"legend_min/table_min={r_min:.3g} ∉ [0.5, 2.0]（{l_min:g} vs {float(t_min):g}）")

    ok = len(problems) == 0
    return _make_check(
        "H14", ok=ok,
        measured={"legend_min": l_min, "legend_max": l_max, "table_min": t_min, "table_max": t_max, **ratios},
        threshold={"ratio_range": [0.5, 2.0]},
        where="legend vs table",
        detail=("图例极值与附表量级一致" if ok else "图例极值与附表矛盾：" + "；".join(problems)),
        image_path=image_path, spec_path=spec_path,
    )


# --------------------------------------------------------------- 主闸门入口

def evaluate_hard_checks(
    spec: Mapping[str, Any],
    *,
    image_path: str = "",
    spec_path: str = "",
    only: Sequence[str] | None = None,
    peer_specs: Sequence[Mapping[str, Any]] | None = None,
    table_summary: Mapping[str, Any] | None = None,
    data_categories: Sequence[Any] | None = None,
    label_boxes: Sequence[Sequence[float]] | None = None,
) -> dict[str, Any]:
    """执行 H1–H14 确定性硬检查，返回结构化检查结果与阻断判定。

    ``passed`` 为 ``True`` 当且仅当所有 ``level=="blocking"`` 检查均 ``ok is True``
    （**任何 ``ok is False`` 或 ``ok is None`` / ``unmeasured`` 均阻断放行**）。
    """
    wanted = {str(c).strip().upper() for c in only} if only else set(HARD_CHECK_IDS)
    checks: list[dict[str, Any]] = []

    if "H1" in wanted:
        checks.append(_check_h1_font_cjk(spec, image_path, spec_path))
    if "H2" in wanted:
        checks.append(_check_h2_legend_covers_data(spec, image_path, spec_path))
    if "H3" in wanted:
        checks.append(_check_h3_label_collision(spec, image_path, spec_path, label_boxes=label_boxes))
    if "H4" in wanted:
        checks.append(_check_h4_series_bounds(spec, image_path, spec_path, peer_specs=peer_specs))
    if "H5" in wanted:
        checks.append(_check_h5_diverging_center(spec, image_path, spec_path))
    if "H6" in wanted:
        checks.append(_check_h6_geo_metric_scalebar(spec, image_path, spec_path))
    if "H7" in wanted:
        checks.append(_check_h7_categorical_cmap(spec, image_path, spec_path))
    if "H8" in wanted:
        checks.append(_check_h8_colorblind_delta_e(spec, image_path, spec_path))
    if "H9" in wanted:
        checks.append(_check_h9_ink_ratio(spec, image_path, spec_path))
    if "H10" in wanted:
        checks.append(_check_h10_legend_precision(spec, image_path, spec_path))
    if "H11" in wanted:
        checks.append(_check_h11_scale_bar_round(spec, image_path, spec_path))
    if "H12" in wanted:
        checks.append(_check_h12_legend_category_coverage(spec, image_path, spec_path, data_categories=data_categories))
    if "H13" in wanted:
        checks.extend(_check_h13_north_arrow_convergence(spec, image_path, spec_path))
    if "H14" in wanted:
        checks.append(_check_h14_legend_range_vs_table(spec, image_path, spec_path, table_summary=table_summary))

    hard_blocking = [c for c in checks if c.get("level") == "blocking" and c.get("ok") is not True]
    unmeasured = [c for c in checks if c.get("ok") is None]
    advisories = [c for c in checks if c.get("level") != "blocking" and c.get("ok") is not True]

    return {
        "passed": len(hard_blocking) == 0,
        "ok": len(hard_blocking) == 0,
        "checks": checks,
        "hard_blocking": hard_blocking,
        "unmeasured": unmeasured,
        "advisories": advisories,
        "failed_ids": [str(c["check_id"]) for c in hard_blocking],
    }


def evaluate_gate(
    spec: Mapping[str, Any],
    *,
    image_path: str = "",
    spec_path: str = "",
    vlm_review: Mapping[str, Any] | None = None,
    peer_specs: Sequence[Mapping[str, Any]] | None = None,
    table_summary: Mapping[str, Any] | None = None,
    data_categories: Sequence[Any] | None = None,
    label_boxes: Sequence[Sequence[float]] | None = None,
) -> dict[str, Any]:
    """统一制图闸门（DAIR-565 §3.1）：``hard_blocking`` 为空 ∧（若启用阻断级 VLM）10 维 VLM 通过。"""
    hard = evaluate_hard_checks(
        spec,
        image_path=image_path,
        spec_path=spec_path,
        peer_specs=peer_specs,
        table_summary=table_summary,
        data_categories=data_categories,
        label_boxes=label_boxes,
    )
    vlm_ok: bool | None = None
    vlm_blocking_fail = False
    if isinstance(vlm_review, Mapping):
        level = str(vlm_review.get("level") or "blocking").lower()
        verdict = str(vlm_review.get("verdict") or "").lower()
        valid = bool(vlm_review.get("ok", True))
        if not valid:
            vlm_ok = None
            vlm_blocking_fail = level == "blocking"
        else:
            vlm_ok = verdict == "pass"
            if level == "blocking" and not vlm_ok:
                vlm_blocking_fail = True

    passed = bool(hard["passed"]) and (not vlm_blocking_fail)
    return {
        "passed": passed,
        "ok": passed,
        "hard_qc": hard,
        "hard_blocking": hard["hard_blocking"],
        "vlm_ok": vlm_ok,
        "vlm_blocking_fail": vlm_blocking_fail,
        "vlm_review": dict(vlm_review) if isinstance(vlm_review, Mapping) else None,
        "failed_ids": list(hard["failed_ids"]) + (["VLM_10D"] if vlm_blocking_fail else []),
    }


def build_vlm_facts(
    hard_result: Mapping[str, Any],
    spec: Mapping[str, Any],
    *,
    table_summary: Mapping[str, Any] | None = None,
    task_label: str = "单幅专题图",
) -> dict[str, Any]:
    """生成 DAIR-580 §1.1 规范的去标识 ``facts_json``（只含状态码，严禁夹带缺陷名称）。"""
    status_map: dict[str, str] = {}
    for chk in hard_result.get("checks") or []:
        cid = str(chk.get("check_id") or "")
        if cid not in HARD_CHECK_IDS:
            continue
        ok = chk.get("ok")
        status_map[cid] = "unmeasured" if ok is None else ("pass" if ok else "fail")
    for cid in HARD_CHECK_IDS:
        status_map.setdefault(cid, "unmeasured")

    renderer = spec.get("renderer") if isinstance(spec.get("renderer"), Mapping) else {}
    legend = spec.get("legend") if isinstance(spec.get("legend"), Mapping) else {}
    tbl = dict(table_summary or spec.get("table_summary") or {})
    tbl.setdefault("classes", int(renderer.get("class_count") or len(_legend_entries(spec)) or 0))
    tbl.setdefault("legend_decimal_places", int(legend.get("precision", 2)))
    bounds = _extract_applied_bounds(spec)
    if bounds:
        tbl.setdefault("value_min", bounds[0])
        tbl.setdefault("value_max", bounds[-1])

    return {
        "task": task_label,
        "dpi": int(spec.get("dpi") or 300),
        "crs_epsg": spec.get("crs_epsg") or (spec.get("crs") or {}).get("wkid"),
        "hard_qc": status_map,
        "table": tbl,
    }


def gate_to_patch_spec(
    hard_result: Mapping[str, Any],
    spec: Mapping[str, Any],
    *,
    round_idx: int = 1,
) -> dict[str, Any]:
    """把确定性 H1–H14 失败项自动翻译为合规白名单 ``patch_spec``，驱动无头自动重绘闭环。"""
    targets: list[dict[str, Any]] = []
    for chk in hard_result.get("hard_blocking") or []:
        cid = str(chk.get("check_id") or "")
        detail = str(chk.get("detail") or cid)[:180]
        if cid == "H2":
            targets.append({"op": "legend.move", "value": "outside_bottom", "reason": f"H2 {detail}"})
        elif cid == "H3":
            cur_k = (spec.get("labels") or {}).get("top_k")
            new_k = max(5, int(cur_k * 0.6)) if cur_k else 12
            targets.append({"op": "labels.repel", "value": True, "reason": f"H3 {detail}"})
            targets.append({"op": "labels.top_k", "value": new_k, "reason": f"H3 缩减注记密度至 Top-{new_k}"})
        elif cid == "H5":
            targets.append({"op": "colorbar.diverging_center", "value": 0.0, "reason": f"H5 {detail}"})
        elif cid == "H6":
            targets.append({"op": "scalebar.mode", "value": "graticule_interval", "reason": f"H6 {detail}"})
        elif cid == "H10":
            targets.append({"op": "legend.precision", "value": 2, "reason": f"H10 {detail}"})
        elif cid == "H13":
            targets.append({"op": "frame.graticule", "value": True, "reason": f"H13 {detail}"})
    return {
        "schema_version": "patch_spec/1",
        "round": int(round_idx),
        "targets": targets,
        "must_not_change": ["data_values", "extent", "crs", "class_method_if_locked"],
    }


# --------------------------------------------------------------- CLI 复现入口

def _cli_main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="模块 D 确定性制图硬门禁（H1–H14）一键复现 CLI")
    parser.add_argument("--image", default="", help="渲染成果图片路径（PNG/JPG）")
    parser.add_argument("--spec", required=True, help="地图 .spec.json 路径")
    parser.add_argument("--only", default="", help="只跑指定检查 ID（逗号分隔，如 H2 或 H2,H8）")
    parser.add_argument("--peers", nargs="*", default=[], help="同系列其它 .spec.json 路径（用于 H4）")
    parser.add_argument("--table", default="", help="可选附表极值 JSON 路径（用于 H14）")
    args = parser.parse_args(list(argv) if argv is not None else None)

    spec_file = Path(args.spec)
    spec = json.loads(spec_file.read_text(encoding="utf-8"))
    peers = [json.loads(Path(p).read_text(encoding="utf-8")) for p in args.peers if Path(p).is_file()]
    table_summary = json.loads(Path(args.table).read_text(encoding="utf-8")) if args.table and Path(args.table).is_file() else None
    only = [x.strip().upper() for x in args.only.split(",") if x.strip()] if args.only else None

    result = evaluate_hard_checks(
        spec,
        image_path=args.image,
        spec_path=str(spec_file),
        only=only,
        peer_specs=peers or None,
        table_summary=table_summary,
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if result["passed"] else 1


__all__ = [
    "HARD_CHECK_IDS",
    "HARD_CHECK_NAMES",
    "evaluate_hard_checks",
    "evaluate_gate",
    "build_vlm_facts",
    "gate_to_patch_spec",
]

if __name__ == "__main__":
    sys.exit(_cli_main())
