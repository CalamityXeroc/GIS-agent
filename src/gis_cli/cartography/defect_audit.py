# -*- coding: utf-8 -*-
"""确定性草稿图缺陷体检模块（纯 NumPy + Pillow，零 ArcPy 依赖）。

对外提供 :func:`audit_map_defects`，面向任意 PNG/JPG 地图草稿或模块 D 出版图，
在 <150ms 内执行 6 项确定性客观体检（无题名/业务词表硬编码）：
1. ``low_dpi``：DPI 缺失或 < 250，或像素分辨率过低（< 800px）；
2. ``ink_ratio_extreme``：近空白（< 1.5%）或大面积黑图/过满（> 92%）；
3. ``palette_cvd_unsafe_or_rainbow``：主色红绿冲突/彩虹色带或线性 RGB CVD 模拟相邻 ΔE00 < 15；
4. ``border_clipping``：四条外边缘 2px 内存在高密度非白内容裁切信号；
5. ``missing_title_band``：顶部 10% 标题区墨量极低（< 0.2%）疑似缺图名；
6. ``spec_hard_gate_failed``：同目录 ``.spec.json`` 或传入 ``spec_path``/``metadata`` 的确定性硬门禁核验。
"""

from __future__ import annotations

import json
import math
import sqlite3
import struct
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from . import color_metrics
from . import design as design_mod
from . import gate as gate_mod

_METRIC_SCALEBAR_UNITS: frozenset[str] = frozenset(
    {"m", "km", "meter", "meters", "kilometer", "kilometers", "mi", "mile", "miles", "米", "千米", "公里"}
)
_NON_METRIC_SCALEBAR_UNITS: frozenset[str] = frozenset(
    {"deg", "degree", "degrees", "度", "none", "null", ""}
)


def _rgb_to_hsv_deg(rgb01: np.ndarray) -> tuple[float, float, float]:
    """单像素 ``[0, 1]`` RGB → ``(H_deg [0, 360), S [0, 1], V [0, 1])``。"""
    r, g, b = float(rgb01[0]), float(rgb01[1]), float(rgb01[2])
    cmax = max(r, g, b)
    cmin = min(r, g, b)
    delta = cmax - cmin
    if delta <= 1e-9:
        h = 0.0
    elif cmax == r:
        h = (60.0 * (((g - b) / delta) % 6.0)) % 360.0
    elif cmax == g:
        h = (60.0 * (((b - r) / delta) + 2.0)) % 360.0
    else:
        h = (60.0 * (((r - g) / delta) + 4.0)) % 360.0
    s = 0.0 if cmax <= 1e-9 else (delta / cmax)
    return h, s, cmax


def _extract_dominant_chromatic_colors(rgb_u8: np.ndarray, *, max_colors: int = 8) -> list[str]:
    """从 RGB 采样图中提取 Top 6–8 非背景/非灰阶主色（按正常视觉 ΔE00 去重抗锯齿杂色）。"""
    rgb = rgb_u8.reshape(-1, 3).astype(np.float32) / 255.0
    cmax = np.max(rgb, axis=1)
    cmin = np.min(rgb, axis=1)
    delta = cmax - cmin
    sat = np.where(cmax > 1e-6, delta / np.maximum(cmax, 1e-6), 0.0)

    # 过滤纯白/灰阶底衬、黑字边框与极暗杂点，保留有效专题色像素
    mask = (sat >= 0.14) & (delta >= 0.07) & (cmax >= 0.12) & ~((cmax > 0.97) & (sat < 0.14))
    chrom_u8 = rgb_u8.reshape(-1, 3)[mask]
    if chrom_u8.shape[0] < 20:
        return []

    # 16 阶量化分桶（快速、无 sklearn 依赖），用桶内真实均值代表颜色
    q = (chrom_u8 // 16).astype(np.int32)
    keys = (q[:, 0] << 8) | (q[:, 1] << 4) | q[:, 2]
    uniq_keys, inv_idx, counts = np.unique(keys, return_inverse=True, return_counts=True)
    order = np.argsort(-counts)

    min_count = max(5, int(chrom_u8.shape[0] * 0.004))
    kept_rgb: list[np.ndarray] = []
    kept_lab: list[np.ndarray] = []
    for pos in order[:36]:
        if int(counts[pos]) < min_count and len(kept_rgb) >= 2:
            break
        mean_rgb = np.mean(chrom_u8[inv_idx == pos], axis=0) / 255.0
        lab = color_metrics.srgb_to_lab(mean_rgb)
        # 正常视觉 ΔE00 < 12 视为同一色块的抗锯齿晕边，合并到高频主色
        if any(float(color_metrics.ciede2000(lab, existing)) < 12.0 for existing in kept_lab):
            continue
        kept_rgb.append(mean_rgb)
        kept_lab.append(lab)
        if len(kept_rgb) >= max_colors:
            break

    return [color_metrics.srgb_to_hex(c) for c in kept_rgb]


def _analyze_palette(
    dominant_hex: list[str],
    spec_colors: list[str] | None = None,
) -> tuple[float | None, dict[str, Any]]:
    """分析调色板色盲安全性与彩虹/红绿冲突信号。"""
    source_colors = list(spec_colors) if (spec_colors and len(spec_colors) >= 2) else list(dominant_hex)
    if len(source_colors) < 2:
        return None, {
            "colors": source_colors,
            "rainbow": False,
            "red_green_clash": False,
            "min_delta_e00": None,
            "worst_mode": "",
        }

    if spec_colors and len(spec_colors) >= 2:
        ordered_colors = list(spec_colors)
    else:
        # 纯像素提取无图例顺序时，按 CIE L* 排序评估相邻色阶区分度
        labs = [color_metrics.srgb_to_lab(color_metrics.parse_color_to_srgb(c)) for c in source_colors]
        ordered_colors = [c for _, c in sorted(zip([float(l[0]) for l in labs], source_colors), key=lambda x: x[0])]

    adj_stats = color_metrics.adjacent_delta_e00(ordered_colors, cvd_modes=("deuteranopia", "protanopia"))
    min_de = adj_stats.get("min_delta_e")
    worst_mode = str(adj_stats.get("worst_mode") or "")

    # 检查彩虹色带与红绿冲突（作用于像素主色与 spec 色板合并集合）
    hsv_colors = [
        (hx, *_rgb_to_hsv_deg(color_metrics.parse_color_to_srgb(hx)))
        for hx in source_colors
    ]
    red_like = [hx for hx, h, s, v in hsv_colors if s >= 0.40 and v >= 0.25 and (h <= 20.0 or h >= 340.0)]
    green_like = [hx for hx, h, s, v in hsv_colors if s >= 0.35 and v >= 0.25 and (75.0 <= h <= 155.0)]
    blue_cyan_like = [hx for hx, h, s, v in hsv_colors if s >= 0.35 and v >= 0.25 and (175.0 <= h <= 260.0)]
    hue_octants = {int(h // 45.0) for _hx, h, s, v in hsv_colors if s >= 0.45 and v >= 0.25}

    rainbow = bool(red_like and green_like and blue_cyan_like and len(hue_octants) >= 4)

    red_green_clash = False
    rg_min_de: float | None = None
    if red_like and green_like:
        for rc in red_like:
            for gc in green_like:
                for mode in ("deuteranopia", "protanopia"):
                    de = color_metrics.srgb_delta_e00(rc, gc, cvd_type=mode)
                    if rg_min_de is None or de < rg_min_de:
                        rg_min_de = de
                        if de < 15.0:
                            red_green_clash = True
                            if min_de is None or de < float(min_de):
                                min_de = round(de, 4)
                                worst_mode = mode

    return (round(float(min_de), 4) if min_de is not None else None), {
        "colors": ordered_colors,
        "rainbow": rainbow,
        "red_green_clash": red_green_clash,
        "rg_min_delta_e00": round(rg_min_de, 4) if rg_min_de is not None else None,
        "min_delta_e00": round(float(min_de), 4) if min_de is not None else None,
        "worst_mode": worst_mode,
        "hue_octants": len(hue_octants),
    }


def _to_finite_float(val: Any) -> float | None:
    if val is None or isinstance(val, bool):
        return None
    try:
        num = float(val)
    except (TypeError, ValueError):
        return None
    return num if math.isfinite(num) else None


def _circ_lon_diff_deg(lon_a: float, lon_b: float) -> float:
    return abs((lon_a - lon_b + 180.0) % 360.0 - 180.0)


def _area_of_use_deviation_deg(
    lon: float, lat: float, west: float, south: float, east: float, north: float
) -> tuple[float, float]:
    """计算经纬度点相对 ``area_of_use`` 包围盒的经向/纬向偏离（度）；在盒内返回 0.0。"""
    lat_dev = 0.0 if south <= lat <= north else (south - lat if lat < south else lat - north)
    in_lon = (west <= lon <= east) if west <= east else (lon >= west or lon <= east)
    lon_dev = 0.0 if in_lon else min(_circ_lon_diff_deg(lon, west), _circ_lon_diff_deg(lon, east))
    return float(lon_dev), float(lat_dev)


def _parse_crs_from_spec(spec: Mapping[str, Any]) -> tuple[Any | None, int | str | None]:
    """从元数据或完整 spec 解析 ``(pyproj.CRS, crs_epsg_or_label)``。"""
    try:
        from pyproj import CRS  # type: ignore
    except Exception:
        return None, None
    cands: list[Any] = []
    if spec.get("crs_epsg") is not None:
        cands.append(spec.get("crs_epsg"))
    crs_block = spec.get("crs")
    if isinstance(crs_block, Mapping):
        cands.extend(crs_block[k] for k in ("epsg", "wkid", "wkt", "proj4", "name") if crs_block.get(k) not in (None, ""))
    elif crs_block not in (None, ""):
        cands.append(crs_block)
    for cand in cands:
        try:
            if isinstance(cand, int) and not isinstance(cand, bool):
                return CRS.from_epsg(cand), int(cand)
            s = str(cand).strip()
            if not s:
                continue
            if s.isdigit():
                code = int(s)
                return CRS.from_epsg(code), code
            crs_obj = CRS.from_user_input(s)
            epsg = crs_obj.to_epsg()
            return crs_obj, (int(epsg) if epsg is not None else s)
        except Exception:
            continue
    return None, None


def _bbox_center_to_lonlat(
    bounds: tuple[float, float, float, float], crs_obj: Any | None
) -> tuple[float, float] | None:
    xmin, ymin, xmax, ymax = (float(v) for v in bounds)
    if not all(math.isfinite(v) for v in (xmin, ymin, xmax, ymax)):
        return None
    cx, cy = (xmin + xmax) / 2.0, (ymin + ymax) / 2.0
    if crs_obj is not None:
        try:
            from pyproj import CRS, Transformer  # type: ignore

            lon, lat = (cx, cy) if crs_obj.is_geographic else Transformer.from_crs(
                crs_obj, CRS.from_epsg(4326), always_xy=True
            ).transform(cx, cy)
            lon, lat = float(lon), float(lat)
            if math.isfinite(lon) and math.isfinite(lat) and abs(lon) <= 180.0 and abs(lat) <= 90.0:
                return (round(lon, 6), round(lat, 6))
            return None
        except Exception:
            return None
    return (round(cx, 6), round(cy, 6)) if (abs(cx) <= 180.0 and abs(cy) <= 90.0) else None


def _probe_shp_bounds_and_crs(shp_path: Path) -> tuple[tuple[float, float, float, float] | None, Any | None]:
    with shp_path.open("rb") as fh:
        hdr = fh.read(100)
    if len(hdr) < 68:
        return None, None
    bounds = tuple(float(v) for v in struct.unpack("<4d", hdr[36:68]))
    crs_obj = None
    prj = shp_path.with_suffix(".prj")
    if prj.is_file():
        try:
            from pyproj import CRS  # type: ignore

            wkt = prj.read_text(encoding="utf-8", errors="ignore").strip()
            if wkt:
                crs_obj = CRS.from_user_input(wkt)
        except Exception:
            crs_obj = None
    return bounds, crs_obj  # type: ignore[return-value]


def _walk_geojson_coords(coords: Any, acc: list[float]) -> None:
    if not isinstance(coords, (list, tuple)) or not coords:
        return
    if isinstance(coords[0], (int, float)) and len(coords) >= 2 and isinstance(coords[1], (int, float)):
        x, y = float(coords[0]), float(coords[1])
        if math.isfinite(x) and math.isfinite(y):
            acc[0], acc[1], acc[2], acc[3] = min(acc[0], x), min(acc[1], y), max(acc[2], x), max(acc[3], y)
        return
    for item in coords:
        _walk_geojson_coords(item, acc)


def _probe_geojson_bounds_and_crs(gj_path: Path) -> tuple[tuple[float, float, float, float] | None, Any | None]:
    if gj_path.stat().st_size > 20 * 1024 * 1024:
        return None, None
    raw = json.loads(gj_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        return None, None
    crs_obj = None
    try:
        from pyproj import CRS  # type: ignore

        props = (raw.get("crs") or {}).get("properties") if isinstance(raw.get("crs"), Mapping) else {}
        name = props.get("name") or props.get("code") if isinstance(props, Mapping) else None
        crs_obj = CRS.from_user_input(str(name)) if name else CRS.from_epsg(4326)
    except Exception:
        crs_obj = None
    top_bbox = raw.get("bbox")
    if isinstance(top_bbox, (list, tuple)) and len(top_bbox) >= 4:
        return (float(top_bbox[0]), float(top_bbox[1]), float(top_bbox[2]), float(top_bbox[3])), crs_obj
    acc = [float("inf"), float("inf"), float("-inf"), float("-inf")]
    for feat in (raw.get("features") if isinstance(raw.get("features"), list) else []):
        if isinstance(feat, Mapping) and isinstance(feat.get("geometry"), Mapping):
            _walk_geojson_coords(feat["geometry"].get("coordinates"), acc)
    if not all(math.isfinite(v) for v in acc) and isinstance(raw.get("coordinates"), list):
        _walk_geojson_coords(raw.get("coordinates"), acc)
    return ((acc[0], acc[1], acc[2], acc[3]), crs_obj) if all(math.isfinite(v) for v in acc) else (None, crs_obj)


def _probe_gpkg_bounds_and_crs(gpkg_path: Path) -> tuple[tuple[float, float, float, float] | None, Any | None]:
    con = sqlite3.connect(f"file:{gpkg_path}?mode=ro", uri=True, timeout=2.0)
    try:
        cur = con.cursor()
        cur.execute(
            "SELECT min_x, min_y, max_x, max_y, srs_id FROM gpkg_contents "
            "WHERE min_x IS NOT NULL AND max_x IS NOT NULL AND min_y IS NOT NULL AND max_y IS NOT NULL LIMIT 1"
        )
        row = cur.fetchone()
        if not row:
            return None, None
        bounds = (float(row[0]), float(row[1]), float(row[2]), float(row[3]))
        crs_obj = None
        if row[4] is not None:
            try:
                from pyproj import CRS  # type: ignore

                cur.execute(
                    "SELECT organization, organization_coordsys_id, definition FROM gpkg_spatial_ref_sys WHERE srs_id = ?",
                    (row[4],),
                )
                srow = cur.fetchone()
                if srow:
                    org, org_id, wkt = srow
                    if org and org_id and str(org).upper() == "EPSG":
                        crs_obj = CRS.from_epsg(int(org_id))
                    elif wkt and str(wkt).strip() not in ("", "undefined"):
                        crs_obj = CRS.from_user_input(str(wkt))
            except Exception:
                crs_obj = None
        return bounds, crs_obj
    finally:
        con.close()


def _probe_raster_bounds_and_crs(tif_path: Path) -> tuple[tuple[float, float, float, float] | None, Any | None]:
    try:
        import rasterio  # type: ignore
        from pyproj import CRS  # type: ignore
    except Exception:
        return None, None
    with rasterio.open(tif_path) as ds:
        b = ds.bounds
        return (float(b.left), float(b.bottom), float(b.right), float(b.top)), (
            CRS.from_user_input(ds.crs) if ds.crs is not None else None
        )


def _probe_sibling_geo_context(img_dir: Path) -> dict[str, Any] | None:
    """轻量只读探测同目录唯一主矢量（.shp/.gpkg/.geojson）或栅格（.tif）的中心经纬度与 CRS。"""
    try:
        if not img_dir.is_dir():
            return None
        vectors = [e for e in img_dir.iterdir() if e.is_file() and e.suffix.lower() in {".shp", ".gpkg", ".geojson"}]
        rasters = [e for e in img_dir.iterdir() if e.is_file() and e.suffix.lower() in {".tif", ".tiff"}]
        if len(vectors) == 1:
            target, kind = vectors[0], "vector"
        elif not vectors and len(rasters) == 1:
            target, kind = rasters[0], "raster"
        else:
            return None
        suf = target.suffix.lower()
        prober = {
            ".shp": _probe_shp_bounds_and_crs,
            ".geojson": _probe_geojson_bounds_and_crs,
            ".gpkg": _probe_gpkg_bounds_and_crs,
            ".tif": _probe_raster_bounds_and_crs,
            ".tiff": _probe_raster_bounds_and_crs,
        }.get(suf)
        if prober is None:
            return None
        bounds, crs_obj = prober(target)
        center_lonlat = _bbox_center_to_lonlat(bounds, crs_obj) if bounds is not None else None
        if bounds is None or center_lonlat is None:
            return None
        epsg_int = crs_obj.to_epsg() if crs_obj is not None else None
        return {
            "path": str(target),
            "kind": kind,
            "crs": (f"EPSG:{epsg_int}" if epsg_int is not None else (str(crs_obj) if crs_obj is not None else "")),
            "crs_epsg": int(epsg_int) if epsg_int is not None else None,
            "bounds": [round(v, 6) for v in bounds],
            "center_lonlat": center_lonlat,
        }
    except Exception:
        return None


def _load_spec_and_metadata(
    img_path: Path,
    *,
    spec_path: str | Path | None = None,
    metadata: Mapping[str, Any] | None = None,
) -> tuple[dict[str, Any] | None, str, bool]:
    """加载 ``.spec.json`` 或按优先级自动发现同目录 ``*_meta.json``/``metadata.json`` 并合并 ``metadata``。"""
    loaded: dict[str, Any] | None = None
    resolved_sp = ""
    candidates: list[Path] = []
    if spec_path:
        candidates.append(Path(spec_path).expanduser())
    else:
        img_dir, stem = img_path.parent, img_path.stem
        candidates.extend([img_path.with_suffix(".spec.json"), img_dir / f"{stem}_meta.json", img_dir / f"{stem}.meta.json"])
        parts = [p for p in stem.split("_") if p]
        for cut in range(len(parts) - 1, 0, -1):
            prefix = "_".join(parts[:cut])
            candidates.extend([img_dir / f"{prefix}_meta.json", img_dir / f"{prefix}.meta.json"])
        try:
            if img_dir.is_dir():
                sibling_metas = sorted(p for p in img_dir.glob("*_meta.json") if p.is_file())
                if len(sibling_metas) == 1:
                    candidates.append(sibling_metas[0])
        except OSError:
            pass
        candidates.append(img_dir / "metadata.json")

    seen: set[str] = set()
    for cand in candidates:
        key = str(cand).lower()
        if key in seen or not cand.is_file():
            continue
        seen.add(key)
        try:
            raw = json.loads(cand.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                loaded, resolved_sp = raw, str(cand)
                break
        except Exception:
            continue

    is_full = bool(loaded and isinstance(loaded.get("page"), dict) and isinstance(loaded.get("map_frame"), dict))
    if metadata and isinstance(metadata, Mapping):
        merged = dict(loaded or {})
        for k, v in metadata.items():
            if isinstance(v, Mapping) and isinstance(merged.get(k), dict):
                sub = dict(merged[k])
                sub.update(dict(v))
                merged[k] = sub
            else:
                merged[k] = v
        return merged, resolved_sp, is_full
    return loaded, resolved_sp, is_full


def format_defect_brief(defect: Mapping[str, Any]) -> str:
    """将单条缺陷格式化为带关键实测值的紧凑短语（供 ``view_image`` 与摘要使用）。"""
    code = str(defect.get("code") or "")
    m = defect.get("measured") if isinstance(defect.get("measured"), Mapping) else {}
    sev_cn = "阻断" if defect.get("severity") == "blocking" else "提示"
    detail = ""
    if code == "diverging_uncentered_zero":
        vc = _to_finite_float(m.get("norm_vcenter"))
        detail = "vcenter缺失!=0" if vc is None else f"vcenter={vc:g}!=0"
    elif code == "crs_projection_or_convergence_mismatch":
        cv = m.get("crs_epsg")
        parts = [f"EPSG:{cv}" if (isinstance(cv, int) or (isinstance(cv, str) and cv.isdigit())) else str(cv or "CRS")]
        g = _to_finite_float(m.get("meridian_convergence_deg"))
        if g is not None:
            parts.append(f"γ={g:+.1f}°")
        if m.get("out_of_area_of_use"):
            parts.append("越界")
        detail = ", ".join(parts)
    elif code == "legend_oversize_or_overlap":
        ar = _to_finite_float(m.get("area_ratio"))
        parts = ([f"{ar:.1%}"] if ar is not None else []) + (["越界"] if m.get("out_of_bounds") else [])
        detail = ",".join(parts)
    elif code == "label_overcrowding" and m.get("label_count") is not None:
        detail = f"{m['label_count']}>{m.get('threshold', 60)}"
    elif code == "scalebar_crs_or_distortion_invalid":
        md = _to_finite_float(m.get("max_distortion_ratio"))
        detail = "地理CRS+米制比例尺" if m.get("is_geographic") else (f"尺度畸变={md:.1%}" if md is not None else "")
    elif code == "palette_cvd_unsafe_or_rainbow":
        de = _to_finite_float(m.get("min_delta_e00"))
        parts = ([f"ΔE00={de:.1f}"] if de is not None else [])
        if m.get("rainbow"):
            parts.append("彩虹")
        if m.get("red_green_clash"):
            parts.append("红绿冲突")
        detail = ",".join(parts)
    elif code == "low_dpi":
        dpi = m.get("dpi")
        if isinstance(dpi, (list, tuple)) and len(dpi) >= 2:
            d0, d1 = _to_finite_float(dpi[0]), _to_finite_float(dpi[1])
            if d0 is not None and d1 is not None:
                detail = f"DPI={d0:g}x{d1:g}"
        elif m.get("width_px") and m.get("height_px"):
            detail = f"DPI缺失,{m['width_px']}x{m['height_px']}"
    elif code == "ink_ratio_extreme" and _to_finite_float(m.get("ink_ratio")) is not None:
        detail = f"墨量={float(m['ink_ratio']):.1%}"
    elif code == "border_clipping" and isinstance(m.get("clipped_sides"), (list, tuple)) and m.get("clipped_sides"):
        detail = f"边={'/'.join(str(s) for s in m['clipped_sides'])}"
    elif code == "missing_title_band" and _to_finite_float(m.get("top_band_ink_ratio")) is not None:
        detail = f"顶墨={float(m['top_band_ink_ratio']):.2%}"
    elif code == "spec_hard_gate_failed":
        detail = str(m.get("check_id") or "") or sev_cn
    return f"{code}({detail or sev_cn})"


def _is_valid_color_str(val: Any) -> bool:
    if not isinstance(val, str) or not val.strip():
        return False
    try:
        color_metrics.parse_color_to_srgb(val)
        return True
    except (TypeError, ValueError):
        return False


def _sanitize_spec_for_gate(spec: Mapping[str, Any]) -> dict[str, Any]:
    """构建传递给 gate.evaluate_hard_checks 的防御性副本，防止外部畸形 metadata 类型引发崩溃。"""
    clean = dict(spec)
    if "legend_items" in clean and not isinstance(clean["legend_items"], (list, tuple)):
        clean.pop("legend_items", None)
    for map_key in (
        "renderer",
        "page",
        "map_frame",
        "legend",
        "labels",
        "north_arrow",
        "scale_bar",
        "typography",
        "title",
        "extent",
    ):
        if map_key in clean and not isinstance(clean[map_key], Mapping):
            clean.pop(map_key, None)
    if isinstance(clean.get("renderer"), Mapping):
        rend_copy = dict(clean["renderer"])
        for seq_key in ("legend_entries", "palette", "applied_bounds", "breaks"):
            if seq_key in rend_copy and not isinstance(rend_copy[seq_key], (list, tuple)):
                rend_copy.pop(seq_key, None)
        clean["renderer"] = rend_copy
    return clean


def _make_defect(
    code: str,
    severity: str,
    measured: dict[str, Any],
    detail: str,
    fix_hint: str,
) -> dict[str, Any]:
    return {
        "code": code,
        "severity": severity,
        "measured": measured,
        "detail": detail,
        "fix_hint": fix_hint,
    }


def audit_map_defects(
    image_path: str | Path,
    *,
    spec_path: str | Path | None = None,
    metadata: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """对任意 PNG/JPG 地图草稿执行确定性客观体检（像素 + 可选 `.spec.json`/`metadata`）。"""
    from PIL import Image

    img_file = Path(image_path).expanduser()
    if not img_file.is_file():
        raise FileNotFoundError(f"地图图片不存在: {img_file}")

    defects: list[dict[str, Any]] = []

    with Image.open(img_file) as im:
        width_px, height_px = int(im.size[0]), int(im.size[1])
        raw_dpi = im.info.get("dpi")
        dpi: tuple[float, float] | None = None
        if isinstance(raw_dpi, (tuple, list)) and len(raw_dpi) >= 2:
            try:
                dx, dy = float(raw_dpi[0]), float(raw_dpi[1])
                if dx > 0 and dy > 0:
                    # PNG pHYs 以整数像素/米存储，换算回 DPI 常见 ±0.02 舍入尾差（如 72.009 / 299.999）
                    dx = float(round(dx)) if abs(dx - round(dx)) < 0.05 else round(dx, 2)
                    dy = float(round(dy)) if abs(dy - round(dy)) < 0.05 else round(dy, 2)
                    dpi = (dx, dy)
            except (TypeError, ValueError):
                dpi = None

        rgb_im = im.convert("RGB")

        # 4 条外边缘 2px 裁切检测（全分辨率 4 条细带，耗时 <2ms）
        b = min(2, width_px, height_px)
        edge_strips = {
            "top": np.asarray(rgb_im.crop((0, 0, width_px, b)), dtype=np.uint8),
            "bottom": np.asarray(rgb_im.crop((0, max(0, height_px - b), width_px, height_px)), dtype=np.uint8),
            "left": np.asarray(rgb_im.crop((0, 0, b, height_px)), dtype=np.uint8),
            "right": np.asarray(rgb_im.crop((max(0, width_px - b), 0, width_px, height_px)), dtype=np.uint8),
        }
        edge_ratios = {
            side: round(float(np.mean(np.any(strip < 240, axis=-1))), 4)
            for side, strip in edge_strips.items()
        }

        # 等比 NEAREST 降采样至最长边 <= 480px，避免双线性插值制造伪色并控制耗时 <100ms
        max_side = max(width_px, height_px)
        if max_side > 480:
            scale = 480.0 / float(max_side)
            ds_w = max(1, int(round(width_px * scale)))
            ds_h = max(1, int(round(height_px * scale)))
            ds_im = rgb_im.resize((ds_w, ds_h), resample=Image.Resampling.NEAREST)
        else:
            ds_im = rgb_im
        ds_arr = np.asarray(ds_im, dtype=np.uint8)

    # 1) low_dpi / 低分辨率检查
    low_res = min(width_px, height_px) < 800
    dpi_too_low = dpi is not None and min(dpi) < 250.0
    if low_res or dpi_too_low or dpi is None:
        severity = "blocking" if (low_res or dpi_too_low or min(width_px, height_px) < 1200) else "advisory"
        reasons = []
        if dpi is None:
            reasons.append("缺少 DPI 元数据")
        elif dpi_too_low:
            reasons.append(f"DPI={dpi[0]:g}×{dpi[1]:g} < 250")
        if low_res:
            reasons.append(f"分辨率 {width_px}×{height_px}px < 800px")
        defects.append(
            _make_defect(
                "low_dpi",
                severity,
                {"dpi": list(dpi) if dpi else None, "width_px": width_px, "height_px": height_px},
                "；".join(reasons),
                "导出时显式设置 dpi=300（不低于 250 DPI）并采用标准出版幅面（A4/16:9，宽/高 ≥ 800px）。",
            )
        )

    # 2) ink_ratio_extreme 检查
    non_white = np.any(ds_arr < 248, axis=-1)
    ink_ratio = round(float(np.mean(non_white)), 4)
    if ink_ratio < 0.015 or ink_ratio > 0.92:
        defects.append(
            _make_defect(
                "ink_ratio_extreme",
                "blocking",
                {"ink_ratio": ink_ratio, "range": [0.015, 0.92]},
                (
                    f"画面有效墨量过低（{ink_ratio:.2%} < 1.5%），疑似空白或图层未渲染"
                    if ink_ratio < 0.015
                    else f"画面有效墨量过高（{ink_ratio:.2%} > 92%），疑似黑图或大面积遮盖/无留白"
                ),
                "检查图层 CRS 与视野范围是否匹配、背景是否为纯白，并保留适当页面留白。",
            )
        )

    # 加载可选 .spec.json 与 metadata
    merged_spec, resolved_sp, is_full_spec = _load_spec_and_metadata(
        img_file, spec_path=spec_path, metadata=metadata
    )

    spec_palette: list[str] = []
    if isinstance(merged_spec, dict):
        rend = merged_spec.get("renderer") if isinstance(merged_spec.get("renderer"), Mapping) else {}
        raw_entries = rend.get("legend_entries")
        if not isinstance(raw_entries, (list, tuple)):
            raw_entries = merged_spec.get("legend_items")
        entries = raw_entries if isinstance(raw_entries, (list, tuple)) else []
        spec_palette = [
            str(e["color"])
            for e in entries
            if isinstance(e, Mapping) and _is_valid_color_str(e.get("color"))
        ]
        if not spec_palette and isinstance(rend.get("palette"), (list, tuple)):
            spec_palette = [str(c) for c in rend["palette"] if _is_valid_color_str(c)]
        if not spec_palette and isinstance(merged_spec.get("palette"), (list, tuple)):
            spec_palette = [str(c) for c in merged_spec["palette"] if _is_valid_color_str(c)]

    # 3) palette_cvd_unsafe_or_rainbow 检查
    dominant_colors = _extract_dominant_chromatic_colors(ds_arr, max_colors=8)
    palette_min_de, pal_info = _analyze_palette(dominant_colors, spec_colors=spec_palette or None)
    if pal_info["rainbow"] or pal_info["red_green_clash"] or (palette_min_de is not None and palette_min_de < 15.0):
        reasons = []
        if pal_info["rainbow"]:
            reasons.append(f"检出彩虹多色相混用（跨 {pal_info['hue_octants']} 个色相扇区）")
        if pal_info["red_green_clash"]:
            reasons.append(f"检出红绿高饱和冲突（色盲模拟 ΔE00={pal_info['rg_min_delta_e00']} < 15）")
        if palette_min_de is not None and palette_min_de < 15.0:
            reasons.append(f"主色在 {pal_info['worst_mode'] or 'CVD'} 模拟下最小 ΔE00={palette_min_de:.2f} < 15")
        defects.append(
            _make_defect(
                "palette_cvd_unsafe_or_rainbow",
                "blocking",
                pal_info,
                "；".join(reasons),
                "改用色盲安全色板（顺序推荐 YlGnBu/Cividis，发散用 RdBu，分类用 Okabe-Ito/Paired），杜绝 jet/rainbow 与红绿直配。",
            )
        )

    # 4) border_clipping 检查
    clipped_sides = [side for side, ratio in edge_ratios.items() if ratio > 0.15]
    if clipped_sides:
        defects.append(
            _make_defect(
                "border_clipping",
                "blocking",
                {"edge_ink_ratios": edge_ratios, "clipped_sides": clipped_sides},
                f"外边缘 2px 存在高密度非白内容裁切信号（超限边：{', '.join(clipped_sides)}，最大占比 {max(edge_ratios.values()):.1%}）",
                "增大页面外边距（≥4mm）并检查标题、图例与主图框是否越出画布边界。",
            )
        )

    # 5) missing_title_band 检查
    top_h = max(1, int(round(ds_arr.shape[0] * 0.10)))
    top_band = ds_arr[:top_h, :, :]
    top_ink_ratio = round(float(np.mean(np.any(top_band < 235, axis=-1))), 5)
    if top_ink_ratio < 0.002:
        defects.append(
            _make_defect(
                "missing_title_band",
                "blocking",
                {"top_band_ink_ratio": top_ink_ratio, "threshold": 0.002},
                f"顶部 10% 标题区有效墨量仅 {top_ink_ratio:.4%}（< 0.2%），疑似缺失图名",
                "在页面顶部居中补充规范中文主标题（12–20pt 加粗）及必要的副标题/期次说明。",
            )
        )

    # 6) 元数据驱动的 5 项通用制图科学确定性体检（零题名/地区/词表硬编码）
    if isinstance(merged_spec, dict) and merged_spec:
        rend = merged_spec.get("renderer") if isinstance(merged_spec.get("renderer"), Mapping) else {}

        # 6.1) diverging_uncentered_zero（H5）
        raw_cmap = next(
            (
                cand.strip()
                for cand in (
                    merged_spec.get("cmap"),
                    merged_spec.get("cmap_name"),
                    rend.get("cmap"),
                    rend.get("cmap_name"),
                    rend.get("color_ramp"),
                )
                if isinstance(cand, str) and cand.strip()
            ),
            "",
        )
        norm_vmin = _to_finite_float(merged_spec.get("norm_vmin"))
        if norm_vmin is None:
            norm_vmin = _to_finite_float(rend.get("norm_vmin"))
        norm_vmax = _to_finite_float(merged_spec.get("norm_vmax"))
        if norm_vmax is None:
            norm_vmax = _to_finite_float(rend.get("norm_vmax"))
        norm_vcenter = _to_finite_float(merged_spec.get("norm_vcenter"))
        if norm_vcenter is None:
            norm_vcenter = _to_finite_float(rend.get("norm_vcenter"))
        if raw_cmap.lower() in color_metrics.DIVERGING_CMAP_NAMES and norm_vmin is not None and norm_vmax is not None and norm_vmin < 0.0 < norm_vmax:
            if norm_vcenter is None or abs(norm_vcenter) > 0.05 * max(abs(norm_vmin), abs(norm_vmax)):
                defects.append(_make_defect(
                    "diverging_uncentered_zero", "blocking",
                    {"cmap": raw_cmap, "norm_vmin": norm_vmin, "norm_vmax": norm_vmax, "norm_vcenter": norm_vcenter, "expected_vcenter": 0.0},
                    f"发散色带 {raw_cmap} 跨零区间 [{norm_vmin:g}, {norm_vmax:g}] 未锚零"
                    + ("（缺失 norm_vcenter）" if norm_vcenter is None else f"（norm_vcenter={norm_vcenter:g}，偏离 >5%）"),
                    "使用 TwoSlopeNorm(vmin=..., vcenter=0.0, vmax=...) 或零点居中对称边界重新映射发散色带。",
                ))

        # 解析 CRS 与同目录空间数据中心经纬度（仅当元数据含 CRS 时按需探测同目录空间数据）
        crs_obj, crs_epsg_val = _parse_crs_from_spec(merged_spec)
        center_lonlat: tuple[float, float] | None = None
        if crs_obj is not None:
            geo_ctx = _probe_sibling_geo_context(img_file.parent)
            if geo_ctx is not None and isinstance(geo_ctx.get("center_lonlat"), (list, tuple)) and len(geo_ctx["center_lonlat"]) == 2:
                glc, gtc = _to_finite_float(geo_ctx["center_lonlat"][0]), _to_finite_float(geo_ctx["center_lonlat"][1])
                if glc is not None and gtc is not None and abs(glc) <= 180.0 and abs(gtc) <= 90.0:
                    center_lonlat = (glc, gtc)
            elif isinstance(merged_spec.get("center_lonlat"), (list, tuple)) and len(merged_spec["center_lonlat"]) == 2:
                lc, tc = _to_finite_float(merged_spec["center_lonlat"][0]), _to_finite_float(merged_spec["center_lonlat"][1])
                if lc is not None and tc is not None and abs(lc) <= 180.0 and abs(tc) <= 90.0:
                    center_lonlat = (lc, tc)
            elif is_full_spec and not crs_obj.is_geographic:
                ext_blk = merged_spec.get("extent")
                ext_data = ext_blk.get("data") if isinstance(ext_blk, Mapping) else None
                if isinstance(ext_data, Mapping) and all(k in ext_data for k in ("xmin", "xmax", "ymin", "ymax")):
                    b_vals = tuple(_to_finite_float(ext_data.get(k)) for k in ("xmin", "ymin", "xmax", "ymax"))
                    if all(v is not None for v in b_vals):
                        bt = (float(b_vals[0]), float(b_vals[1]), float(b_vals[2]), float(b_vals[3]))  # type: ignore[arg-type]
                        if bt[2] != bt[0] and bt[3] != bt[1]:
                            center_lonlat = _bbox_center_to_lonlat(bt, crs_obj)

        # 6.2) crs_projection_or_convergence_mismatch（H1/H2）
        if crs_obj is not None and not crs_obj.is_geographic and center_lonlat is not None:
            lon, lat = center_lonlat
            aou = getattr(crs_obj, "area_of_use", None)
            aou_dict = None
            out_of_area = False
            if aou is not None:
                aou_vals = tuple(
                    _to_finite_float(getattr(aou, k, None)) for k in ("west", "south", "east", "north")
                )
                if all(v is not None for v in aou_vals):
                    aw, as_, ae, an = (float(v) for v in aou_vals)  # type: ignore[arg-type]
                    aou_dict = {"name": str(getattr(aou, "name", "") or ""), "bounds": [aw, as_, ae, an]}
                    lon_dev, lat_dev = _area_of_use_deviation_deg(lon, lat, aw, as_, ae, an)
                    out_of_area = bool(lon_dev > 20.0 or lat_dev > 15.0)
            try:
                gamma = _to_finite_float(
                    design_mod.compute_meridian_convergence(
                        crs_epsg_val if isinstance(crs_epsg_val, int) else crs_obj,
                        center_lonlat=(lon, lat),
                    )
                )
            except Exception:
                gamma = None
            na_block = merged_spec.get("north_arrow") if isinstance(merged_spec.get("north_arrow"), Mapping) else {}
            na_needed_raw = na_block.get("needed", True) if na_block else True
            na_needed = True if na_needed_raw is None else bool(na_needed_raw)
            na_angle = _to_finite_float(merged_spec.get("north_arrow_angle_deg"))
            if na_angle is None:
                na_angle = _to_finite_float(na_block.get("angle_deg"))
            conv_mismatch = bool(
                na_needed
                and gamma is not None
                and abs(gamma) > 3.0
                and na_angle is not None
                and abs(gamma - na_angle) > 3.0
            )
            if out_of_area or conv_mismatch:
                reasons = []
                if out_of_area:
                    reasons.append(f"数据中心 ({lon:.2f}°, {lat:.2f}°) 明显落于投影 CRS({crs_epsg_val}) 适用范围外")
                if conv_mismatch and gamma is not None and na_angle is not None:
                    reasons.append(f"真实子午线收敛角 γ={gamma:+.2f}°（|γ|>3°），指北针角度 {na_angle:+.2f}° 偏差 {abs(gamma - na_angle):.2f}° > 3°")
                defects.append(_make_defect(
                    "crs_projection_or_convergence_mismatch", "blocking",
                    {
                        "crs_epsg": crs_epsg_val, "center_lonlat": [round(lon, 6), round(lat, 6)],
                        "area_of_use": aou_dict, "out_of_area_of_use": out_of_area,
                        "meridian_convergence_deg": round(float(gamma), 4) if gamma is not None else None,
                        "north_arrow_angle_deg": na_angle,
                    },
                    "；".join(reasons),
                    "重投影至覆盖研究区的本地等积/UTM/高斯-克吕格投影，并按子午线收敛角 γ 校准指北针及添加经纬网。",
                ))

        # 6.3) legend_oversize_or_overlap（H3）
        raw_leg = merged_spec.get("legend_bbox_norm")
        if raw_leg is None and isinstance(merged_spec.get("legend"), Mapping):
            raw_leg = merged_spec["legend"].get("bbox_norm")
        if isinstance(raw_leg, (list, tuple)) and len(raw_leg) == 4:
            vals = [_to_finite_float(v) for v in raw_leg]
            if all(v is not None for v in vals):
                lx, ly, lw, lh = (float(v) for v in vals)  # type: ignore[arg-type]
                if lw >= 0.0 and lh >= 0.0:
                    area_ratio = lw * lh
                    out_b = lx < -1e-6 or ly < -1e-6 or (lx + lw) > 1.0 + 1e-6 or (ly + lh) > 1.0 + 1e-6
                    if area_ratio > 0.16 or lh > 0.65 or lw > 0.40 or out_b:
                        reasons = (
                            ([f"图例占画幅 {area_ratio:.1%} > 16%"] if area_ratio > 0.16 else [])
                            + ([f"图例高占比 {lh:.1%} > 65%"] if lh > 0.65 else [])
                            + ([f"图例宽占比 {lw:.1%} > 40%"] if lw > 0.40 else [])
                            + ([f"图例框 [{lx:.3f}, {ly:.3f}, {lw:.3f}, {lh:.3f}] 越界"] if out_b else [])
                        )
                        defects.append(_make_defect(
                            "legend_oversize_or_overlap", "blocking",
                            {"legend_bbox_norm": [round(lx, 4), round(ly, 4), round(lw, 4), round(lh, 4)], "area_ratio": round(area_ratio, 4), "width_ratio": round(lw, 4), "height_ratio": round(lh, 4), "out_of_bounds": out_b},
                            "；".join(reasons),
                            "收紧图例字号与条数（分级≤6 类）并将图例移至主图框外独立侧栏，控制图例占画幅 ≤16% 且不压盖主图。",
                        ))

        # 6.4) label_overcrowding（H9）
        lbl_blk = merged_spec.get("labels") if isinstance(merged_spec.get("labels"), Mapping) else {}
        lbl_cnt = _to_finite_float(merged_spec.get("label_count") if "label_count" in merged_spec else lbl_blk.get("label_count", lbl_blk.get("count")))
        has_lbl_filter = any(bool(merged_spec.get(k)) for k in ("label_avoidance", "avoid_overlap", "collision_resolved", "top_k", "label_top_k")) or any(
            bool(lbl_blk.get(k)) for k in ("label_avoidance", "avoid_overlap", "collision_resolved", "top_k", "label_top_k", "filtered")
        )
        if lbl_cnt is not None and lbl_cnt > 60.0 and not has_lbl_filter:
            cnt_disp: int | float = int(lbl_cnt) if float(lbl_cnt).is_integer() else round(lbl_cnt, 2)
            defects.append(_make_defect(
                "label_overcrowding", "blocking", {"label_count": cnt_disp, "threshold": 60},
                f"未声明避让/top_k 过滤且标注总数 {cnt_disp} > 60，图面注记严重过密重叠",
                "按关键极值/典型代表做 top_k 抽稀（≤20–60 条）并启用注记碰撞避让，避免全要素堆叠标注。",
            ))

        # 6.5) scalebar_crs_or_distortion_invalid（H6）
        sb_blk = merged_spec.get("scale_bar") if isinstance(merged_spec.get("scale_bar"), Mapping) else {}
        raw_sb_u = merged_spec.get("scale_bar_unit")
        if not isinstance(raw_sb_u, str):
            raw_sb_u = None
        if raw_sb_u is None and sb_blk and sb_blk.get("visible") and str(sb_blk.get("mode") or "").strip().lower() != "graticule_interval":
            cand_u = sb_blk.get("unit") or sb_blk.get("units") or sb_blk.get("unit_label")
            raw_sb_u = cand_u if isinstance(cand_u, str) and cand_u.strip() else "m"
        sb_u = raw_sb_u.strip() if isinstance(raw_sb_u, str) else ""
        sb_low = sb_u.lower()
        has_metric_sb = bool(sb_u and sb_low not in _NON_METRIC_SCALEBAR_UNITS and (sb_low in _METRIC_SCALEBAR_UNITS or "meter" in sb_low or "米" in sb_low))
        if crs_obj is not None:
            if has_metric_sb and crs_obj.is_geographic:
                defects.append(_make_defect(
                    "scalebar_crs_or_distortion_invalid", "blocking",
                    {"crs_epsg": crs_epsg_val, "scale_bar_unit": sb_u, "is_geographic": True, "areal_scale": None, "meridional_scale": None, "parallel_scale": None},
                    f"地理坐标系 CRS({crs_epsg_val}) 下错误绘制米制比例尺（单位={sb_u}）",
                    "重投影至合适的本地米制投影坐标系后再绘制比例尺，或改用经纬网刻度替代米制比例尺。",
                ))
            elif not crs_obj.is_geographic and center_lonlat is not None:
                try:
                    from pyproj import Proj  # type: ignore

                    lon, lat = center_lonlat
                    f = Proj(crs_obj).get_factors(lon, lat)
                    a_s, m_s, p_s = _to_finite_float(getattr(f, "areal_scale", None)), _to_finite_float(getattr(f, "meridional_scale", None)), _to_finite_float(getattr(f, "parallel_scale", None))
                    devs = [abs(v - 1.0) for v in (a_s, m_s, p_s) if v is not None]
                    max_dev = max(devs) if devs else 0.0
                    if max_dev > 0.15:
                        a_str = f"{a_s:.3f}" if a_s is not None else "N/A"
                        m_str = f"{m_s:.3f}" if m_s is not None else "N/A"
                        p_str = f"{p_s:.3f}" if p_s is not None else "N/A"
                        defects.append(_make_defect(
                            "scalebar_crs_or_distortion_invalid", "blocking",
                            {
                                "crs_epsg": crs_epsg_val, "scale_bar_unit": sb_u or None, "is_geographic": False,
                                "center_lonlat": [round(lon, 6), round(lat, 6)],
                                "areal_scale": round(a_s, 4) if a_s is not None else None,
                                "meridional_scale": round(m_s, 4) if m_s is not None else None,
                                "parallel_scale": round(p_s, 4) if p_s is not None else None,
                                "max_distortion_ratio": round(max_dev, 4), "threshold": 0.15,
                            },
                            f"投影 CRS({crs_epsg_val}) 在中心 ({lon:.2f}°, {lat:.2f}°) 尺度畸变过大（areal={a_str}, meridional={m_str}, parallel={p_str}，最大偏离 {max_dev:.1%} > 15%）",
                            "改用研究区适用本地等积投影或 UTM/高斯-克吕格分带投影，将尺度畸变控制在 1% 以内。",
                        ))
                except Exception:
                    pass

    # 7) spec_hard_gate_failed 检查（同目录 .spec.json 或传入 spec_path / metadata）
    if isinstance(merged_spec, dict) and merged_spec:
        try:
            gate_res = gate_mod.evaluate_hard_checks(
                _sanitize_spec_for_gate(merged_spec),
                image_path=str(img_file),
                spec_path=resolved_sp,
            )
        except (TypeError, AttributeError, ValueError):
            gate_res = {"checks": []}
        for chk in gate_res.get("checks") or []:
            if chk.get("level") != "blocking":
                continue
            ok_val = chk.get("ok")
            # 仅传入局部 metadata（无完整 .spec.json）时，跳过因缺字段产生的 unmeasured，仅拦截明确 ok is False 的违约项
            if ok_val is True:
                continue
            if not is_full_spec and ok_val is None:
                continue
            cid = str(chk.get("check_id") or "")
            cname = str(chk.get("name") or "")
            cdetail = str(chk.get("detail") or "")
            defects.append(
                _make_defect(
                    "spec_hard_gate_failed",
                    "blocking",
                    {"check_id": cid, "check_name": cname, "ok": ok_val, "measured": chk.get("measured") or {}},
                    f"{cid}({cname}): {cdetail}",
                    f"按确定性门禁 {cid} 修复对应制图要素（如投影/比例尺匹配、分类定性色板、图例避让或色标统一）。",
                )
            )

    blocking_count = sum(1 for d in defects if d.get("severity") == "blocking")
    advisory_count = len(defects) - blocking_count
    ok = blocking_count == 0
    metadata_source = Path(resolved_sp).name if resolved_sp else ""

    dpi_desc = f"{dpi[0]:g}×{dpi[1]:g}" if dpi else "缺失"
    de_desc = f"{palette_min_de:.1f}" if palette_min_de is not None else "N/A"
    meta_desc = f", 元数据源={metadata_source}" if metadata_source else ""
    if defects:
        codes = ", ".join(format_defect_brief(d) for d in defects)
        summary = (
            f"体检未通过：{width_px}×{height_px}px, DPI={dpi_desc}, 墨量={ink_ratio:.1%}, "
            f"CVD最小ΔE00={de_desc}{meta_desc}; 缺陷 {len(defects)} 项（blocking={blocking_count}, advisory={advisory_count}）: {codes}"
        )
    else:
        summary = (
            f"体检通过：{width_px}×{height_px}px, DPI={dpi_desc}, 墨量={ink_ratio:.1%}, "
            f"CVD最小ΔE00={de_desc}{meta_desc}; 0 项缺陷"
        )

    return {
        "ok": ok,
        "image": str(img_file),
        "width_px": width_px,
        "height_px": height_px,
        "dpi": dpi,
        "ink_ratio": ink_ratio,
        "palette_min_delta_e00": palette_min_de,
        "metadata_source": metadata_source,
        "spec_path": resolved_sp,
        "defects": defects,
        "summary": summary,
    }


__all__ = ["audit_map_defects", "format_defect_brief"]
