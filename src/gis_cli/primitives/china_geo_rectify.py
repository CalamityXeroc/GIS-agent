# -*- coding: utf-8 -*-
"""模块 C5：中国坐标系反演与非线性偏移纠偏原语（Stage 8a / DAIR-581）。

包含 3 个通用确定性原语（零题面硬编码、顶层零第三方强依赖）：
1. ``detect_and_fix_china_crs``：CGCS2000/西安80/北京54 全量 3°/6° 带号指纹 + 控制点 / 外轮廓 Polygon IOU 反演与纠偏；
2. ``gcj02_bd09_rectify``：GCJ-02 / BD-09 非线性偏移自动探测（干净数据 0 误改）+ 向量化牛顿-拉夫森高精度反演（<0.5 m）；
3. ``datum_transform_7param``：布尔沙-沃尔夫七参数基准转换（显式参数或 >=3 控制点最小二乘拟合）。
"""

from __future__ import annotations

import csv
import math
import statistics
from pathlib import Path
from typing import Any, Literal, Mapping, Sequence

from .base import (
    CrossCheckReport,
    InvariantCheck,
    PrimitiveResult,
    missing_dependency_result,
    normalize_output_path,
    primitive_entry,
    resolve_workspace,
)

# ------------------------------------------------------------ 全量中国 EPSG 字典

CHINA_EPSG_CATALOG: dict[str, dict[str, tuple[int, ...]]] = {
    "CGCS2000": {
        "3deg_zone": tuple(range(4513, 4534)),      # Zone 25..45 (CM 75E..135E)
        "3deg_nozone": tuple(range(4534, 4555)),    # CM 75E..135E
        "6deg_zone": tuple(range(4491, 4502)),      # Zone 13..23 (CM 75E..135E)
        "6deg_nozone": tuple(range(4502, 4513)),    # CM 75E..135E
        "geographic": (4490,),
    },
    "Xian80": {
        "3deg_zone": tuple(range(2349, 2370)),      # Zone 25..45
        "3deg_nozone": tuple(range(2370, 2391)),    # CM 75E..135E
        "6deg_zone": tuple(range(2327, 2338)),      # Zone 13..23
        "6deg_nozone": tuple(range(2338, 2349)),    # CM 75E..135E
        "geographic": (4610,),
    },
    "Beijing54": {
        "3deg_zone": tuple(range(2401, 2422)),      # Zone 25..45
        "3deg_nozone": tuple(range(2422, 2443)),    # CM 75E..135E
        "6deg_zone": tuple(range(21413, 21424)),    # Zone 13..23
        "6deg_nozone": tuple(range(21453, 21464)),  # CM 75E..135E
        "geographic": (4214,),
    },
    "WGS84": {
        "utm_north": tuple(range(32643, 32654)),    # UTM 43N..53N
        "global": (3857, 6933),
        "geographic": (4326,),
    },
}


def _datum_rank(epsg: int, candidate_datums: Sequence[str]) -> int:
    order = {d: idx for idx, d in enumerate(candidate_datums)}
    for dname, groups in CHINA_EPSG_CATALOG.items():
        if any(epsg in codes for codes in groups.values()):
            return order.get(dname, 99)
    return 99


def _epsg_central_meridian_and_band(epsg: int) -> tuple[float | None, float | None]:
    """返回中国分带 EPSG 的 (中央经线 lon0, 半带宽 deg)。"""
    # CGCS2000 3° / 6°
    if 4513 <= epsg <= 4533:
        return 75.0 + 3.0 * (epsg - 4513), 1.5
    if 4534 <= epsg <= 4554:
        return 75.0 + 3.0 * (epsg - 4534), 1.5
    if 4491 <= epsg <= 4501:
        return 75.0 + 6.0 * (epsg - 4491), 3.0
    if 4502 <= epsg <= 4512:
        return 75.0 + 6.0 * (epsg - 4502), 3.0
    # Xian80 3° / 6°
    if 2349 <= epsg <= 2369:
        return 75.0 + 3.0 * (epsg - 2349), 1.5
    if 2370 <= epsg <= 2390:
        return 75.0 + 3.0 * (epsg - 2370), 1.5
    if 2327 <= epsg <= 2337:
        return 75.0 + 6.0 * (epsg - 2327), 3.0
    if 2338 <= epsg <= 2348:
        return 75.0 + 6.0 * (epsg - 2338), 3.0
    # Beijing54 3° / 6°
    if 2401 <= epsg <= 2421:
        return 75.0 + 3.0 * (epsg - 2401), 1.5
    if 2422 <= epsg <= 2442:
        return 75.0 + 3.0 * (epsg - 2422), 1.5
    if 21413 <= epsg <= 21423:
        return 75.0 + 6.0 * (epsg - 21413), 3.0
    if 21453 <= epsg <= 21463:
        return 75.0 + 6.0 * (epsg - 21453), 3.0
    # UTM North
    if 32601 <= epsg <= 32660:
        zone = epsg - 32600
        return -183.0 + 6.0 * zone, 3.0
    return None, None


def _build_candidate_pool(
    bbox: Sequence[float],
    candidate_datums: Sequence[str],
    ref_lon: float | None = None,
) -> list[int]:
    """根据原始坐标范围、参考经度与允许基准构建候选 EPSG 池（有序去重）。"""
    xmin, ymin, xmax, ymax = [float(v) for v in bbox[:4]]
    cx = 0.5 * (xmin + xmax)
    allowed = tuple(candidate_datums)
    pool: list[int] = []

    def _add_if_allowed(code: int) -> None:
        if code in pool:
            return
        for dname in allowed:
            groups = CHINA_EPSG_CATALOG.get(dname, {})
            if any(code in codes for codes in groups.values()):
                pool.append(code)
                return
        # UTM/全局投影在允许 WGS84 或宽泛反演时保留
        if "WGS84" in allowed and (32601 <= code <= 32760 or code in (3857, 6933)):
            pool.append(code)

    # 1) 8位带号直接精准定位
    if 25_000_000.0 <= cx <= 45_999_999.0:
        zone = int(cx // 1_000_000)
        if 25 <= zone <= 45:
            idx = zone - 25
            for dname in allowed:
                codes = CHINA_EPSG_CATALOG.get(dname, {}).get("3deg_zone", ())
                if idx < len(codes):
                    _add_if_allowed(codes[idx])
    elif 13_000_000.0 <= cx <= 23_999_999.0:
        zone = int(cx // 1_000_000)
        if 13 <= zone <= 23:
            idx = zone - 13
            for dname in allowed:
                codes = CHINA_EPSG_CATALOG.get(dname, {}).get("6deg_zone", ())
                if idx < len(codes):
                    _add_if_allowed(codes[idx])
        if cx <= 15_500_000.0:
            _add_if_allowed(3857)
    elif -500_000.0 <= xmin and xmax <= 1_500_000.0 and 1_000_000.0 <= 0.5 * (ymin + ymax) <= 6_800_000.0:
        # 无带号 GK / UTM：根据参考经度优先围绕近邻中央经线排布
        if ref_lon is not None:
            for dname in allowed:
                groups = CHINA_EPSG_CATALOG.get(dname, {})
                for key in ("3deg_nozone", "6deg_nozone"):
                    for code in groups.get(key, ()):
                        cm, _ = _epsg_central_meridian_and_band(code)
                        if cm is not None and abs(cm - ref_lon) <= 9.0:
                            _add_if_allowed(code)
            utm_z = int(math.floor((ref_lon + 180.0) / 6.0)) + 1
            for dz in (0, -1, 1):
                z = utm_z + dz
                if 1 <= z <= 60:
                    _add_if_allowed(32600 + z)
        # 补充全量无带号兜底
        for dname in allowed:
            groups = CHINA_EPSG_CATALOG.get(dname, {})
            for key in ("3deg_nozone", "6deg_nozone", "utm_north"):
                for code in groups.get(key, ()):
                    _add_if_allowed(code)
    else:
        for code in (3857, 6933, 4490, 4326):
            _add_if_allowed(code)

    # 通用兜底（确保 Web Mercator / 等积 / 地理系可被检出）
    for code in (3857, 6933, 4490, 4326):
        _add_if_allowed(code)
    return pool


def _utm_epsg_from_lonlat(lon: float, lat: float) -> int:
    zone = max(1, min(60, int(math.floor((lon + 180.0) / 6.0)) + 1))
    return (32600 if lat >= 0.0 else 32700) + zone


def _sample_boundary_points(geom: Any, max_points: int = 128) -> list[tuple[float, float]]:
    """沿几何外边界均匀抽取至多 max_points 个代表点（供对称边界距离计算）。"""
    from shapely.geometry import LineString, MultiLineString

    boundary = geom.boundary if hasattr(geom, "boundary") else geom
    if boundary is None or boundary.is_empty:
        return []
    lines: list[LineString] = []
    if isinstance(boundary, LineString):
        lines = [boundary]
    elif isinstance(boundary, MultiLineString):
        lines = list(boundary.geoms)
    elif hasattr(boundary, "geoms"):
        for g in boundary.geoms:
            if isinstance(g, LineString):
                lines.append(g)
    if not lines:
        try:
            c = geom.centroid
            return [(float(c.x), float(c.y))]
        except Exception:
            return []
    total_len = sum(ln.length for ln in lines)
    if total_len <= 0:
        return []
    pts: list[tuple[float, float]] = []
    for ln in lines:
        n_seg = max(2, int(round(max_points * (ln.length / total_len))))
        for i in range(n_seg):
            p = ln.interpolate((i + 0.5) / n_seg, normalized=True)
            pts.append((float(p.x), float(p.y)))
    return pts[:max_points]


# ===================================================================== (1) detect_and_fix_china_crs


@primitive_entry("c5.detect_and_fix_china_crs", "C5")
def detect_and_fix_china_crs(
    src_path: str | Path,
    *,
    dst_path: str | Path | None = None,
    target_crs: int | str | None = None,
    control_points_csv: str | Path | None = None,
    reference_layer: str | Path | None = None,
    apply_fix: bool = True,
    candidate_datums: Sequence[Literal["CGCS2000", "Xian80", "Beijing54", "WGS84"]] = (
        "CGCS2000",
        "Xian80",
        "Beijing54",
        "WGS84",
    ),
    max_residual_m: float = 50.0,
    min_outline_iou: float = 0.90,
    cross_check: bool = False,
    workspace: str | Path | None = None,
) -> PrimitiveResult:
    """中国坐标系全量带号指纹 + 控制点/外轮廓 Polygon IOU 三层反演与纠偏。"""
    try:
        import geopandas as gpd
        import numpy as np
        import shapely
        from pyproj import CRS, Geod, Transformer
        from shapely.geometry import Point, box
        from shapely.ops import unary_union
    except ModuleNotFoundError as exc:
        return missing_dependency_result(
            "c5.detect_and_fix_china_crs",
            "C5",
            [getattr(exc, "name", None) or "geopandas"],
        )

    from ..forensics.china_crs import (
        analyze_crs,
        invert_crs_with_control_points,
        is_wkid_geographic,
        load_control_points_csv,
    )

    ws = resolve_workspace(workspace)
    src_p = Path(src_path)
    if not src_p.exists():
        return PrimitiveResult(
            ok=False,
            primitive_id="c5.detect_and_fix_china_crs",
            family="C5",
            engine_used="fast_geo",
            error={"type": "FileNotFoundError", "message": f"输入文件不存在: {src_p}"},
        )

    is_raster = src_p.suffix.lower() in {".tif", ".tiff"}
    gdf = None
    src_geom_union = None
    geom_kind = "Polygon"
    declared_wkid: int | None = None
    declared_name = ""
    coord_bbox: list[float] = []

    if is_raster:
        try:
            import rasterio
        except ModuleNotFoundError as exc:
            return missing_dependency_result("c5.detect_and_fix_china_crs", "C5", [getattr(exc, "name", None) or "rasterio"])
        with rasterio.open(src_p) as ds:
            if ds.crs is not None:
                try:
                    declared_wkid = ds.crs.to_epsg()
                except Exception:
                    declared_wkid = None
                declared_name = str(ds.crs)
            b = ds.bounds
            coord_bbox = [float(b.left), float(b.bottom), float(b.right), float(b.top)]
            src_geom_union = box(*coord_bbox)
    else:
        gdf = gpd.read_file(src_p)
        if gdf.empty:
            return PrimitiveResult(
                ok=False,
                primitive_id="c5.detect_and_fix_china_crs",
                family="C5",
                engine_used="fast_geo",
                error={"type": "EmptyDataset", "message": f"矢量图层无要素: {src_p}"},
            )
        if gdf.crs is not None:
            try:
                declared_wkid = gdf.crs.to_epsg()
            except Exception:
                declared_wkid = None
            declared_name = str(gdf.crs)
        tb = gdf.total_bounds
        coord_bbox = [float(tb[0]), float(tb[1]), float(tb[2]), float(tb[3])]
        valid_geoms = [g for g in gdf.geometry if g is not None and not g.is_empty]
        if valid_geoms:
            gtypes = {g.geom_type for g in valid_geoms}
            if any("Polygon" in t for t in gtypes):
                geom_kind = "Polygon"
            elif any("Line" in t for t in gtypes):
                geom_kind = "Line"
            else:
                geom_kind = "Point"
            src_geom_union = unary_union(valid_geoms)

    base_crs_report = analyze_crs(
        declared_wkid=declared_wkid,
        declared_name=declared_name,
        coord_bbox=coord_bbox,
    )
    verdict = base_crs_report.crs_verdict

    inferred_epsg: int | None = None
    inferred_candidates: list[dict[str, Any]] = []
    inversion_tier = "none"
    best_residual_m: float | None = None
    best_outline_iou: float | None = None
    best_containment_rate: float | None = None
    datum_shift_suspect = False

    # 如果声明 CONSISTENT 且无外部纠偏依据，保持原 CRS 不误改（A3 阴性干净对照 0 误改）
    if verdict == "CONSISTENT" and control_points_csv is None and reference_layer is None:
        inferred_epsg = declared_wkid
        inversion_tier = "consistent_declared"
    else:
        # L1: 控制点 CSV 反演（矢量按名称/编码匹配质心）
        if control_points_csv is not None and gdf is not None:
            cps = load_control_points_csv(control_points_csv)
            if cps:
                name_cols = [
                    c
                    for c in gdf.columns
                    if c != gdf.geometry.name
                    and str(c).lower() in ("name", "county", "code", "adcode", "id", "名称", "县名")
                ]
                centroids_by_name: dict[str, tuple[float, float]] = {}
                for col in name_cols:
                    for val, geom in zip(gdf[col], gdf.geometry):
                        if geom is None or geom.is_empty:
                            continue
                        key = str(val or "").strip()
                        if key and key not in centroids_by_name:
                            c_pt = geom.centroid
                            centroids_by_name[key] = (float(c_pt.x), float(c_pt.y))
                l1_scored, datum_shift_suspect = invert_crs_with_control_points(
                    coord_bbox, centroids_by_name, cps
                )
                # 按允许基准过滤
                allowed_set = set()
                for dn in candidate_datums:
                    for codes in CHINA_EPSG_CATALOG.get(dn, {}).values():
                        allowed_set.update(codes)
                l1_filtered = [c for c in l1_scored if int(c["epsg"]) in allowed_set] or l1_scored
                if l1_filtered:
                    inferred_candidates = l1_filtered
                    inferred_epsg = int(l1_filtered[0]["epsg"])
                    best_residual_m = float(l1_filtered[0]["residual_m"])
                    inversion_tier = "L1_control_points"

        # L2: 外轮廓 Polygon IOU / 边界对称中位距离反演（无控制点也可精准锁定无带号 3°/6° CRS）
        if inferred_epsg is None and reference_layer is not None and src_geom_union is not None:
            ref_gdf = gpd.read_file(reference_layer)
            ref_valid = [g for g in ref_gdf.geometry if g is not None and not g.is_empty]
            if ref_valid:
                ref_crs = ref_gdf.crs if ref_gdf.crs is not None else CRS.from_epsg(4490)
                ref_4326 = ref_gdf.set_crs(ref_crs, allow_override=True).to_crs(4326)
                ref_union_4326 = unary_union([g for g in ref_4326.geometry if g is not None and not g.is_empty])
                ref_centroid = ref_union_4326.centroid
                ref_lon, ref_lat = float(ref_centroid.x), float(ref_centroid.y)
                local_utm = _utm_epsg_from_lonlat(ref_lon, ref_lat)
                ref_utm_gdf = ref_4326.to_crs(local_utm)
                ref_union_m = unary_union([g for g in ref_utm_gdf.geometry if g is not None and not g.is_empty])
                ref_minx, ref_miny, ref_maxx, ref_maxy = ref_union_m.bounds
                ref_area_m2 = float(ref_union_m.area)
                ref_bpts = _sample_boundary_points(ref_union_m, max_points=128)
                ref_boundary = ref_union_m.boundary if ref_area_m2 > 0 else ref_union_m

                pool = _build_candidate_pool(coord_bbox, candidate_datums, ref_lon=ref_lon)
                l2_scored: list[dict[str, Any]] = []
                for epsg in pool:
                    try:
                        cand_crs = CRS.from_epsg(epsg)
                        # 若源坐标明显是米制，跳过地理系候选
                        if cand_crs.is_geographic and (max(abs(coord_bbox[0]), abs(coord_bbox[2])) > 180.5):
                            continue
                        tf_to_utm = Transformer.from_crs(cand_crs, local_utm, always_xy=True)
                        # 快速 4 角 bbox 筛选
                        bx = [coord_bbox[0], coord_bbox[2], coord_bbox[2], coord_bbox[0]]
                        by = [coord_bbox[1], coord_bbox[1], coord_bbox[3], coord_bbox[3]]
                        ux, uy = tf_to_utm.transform(bx, by)
                        if not all(math.isfinite(v) for v in (*ux, *uy)):
                            continue
                        c_minx, c_maxx = min(ux), max(ux)
                        c_miny, c_maxy = min(uy), max(uy)
                        # 包络距离参考轮廓 > 150 km 直接淘汰
                        pad_m = 150_000.0
                        if c_maxx < ref_minx - pad_m or c_minx > ref_maxx + pad_m or c_maxy < ref_miny - pad_m or c_miny > ref_maxy + pad_m:
                            continue

                        def _tf_coords(coords: Any, _tf: Any = tf_to_utm) -> Any:
                            c_arr = np.asarray(coords, dtype=np.float64)
                            nx, ny = _tf.transform(c_arr[:, 0], c_arr[:, 1])
                            out_c = c_arr.copy()
                            out_c[:, 0] = nx
                            out_c[:, 1] = ny
                            return out_c

                        cand_geom = shapely.transform(
                            src_geom_union,
                            _tf_coords,
                            include_z=(src_geom_union.has_z if hasattr(src_geom_union, "has_z") else False),
                        )
                        if cand_geom.is_empty:
                            continue
                        if not cand_geom.is_valid:
                            cand_geom = cand_geom.buffer(0)

                        iou_val = 0.0
                        contain_rate = 0.0
                        if geom_kind == "Polygon" and ref_area_m2 > 0 and cand_geom.area > 0:
                            inter_a = float(cand_geom.intersection(ref_union_m).area)
                            union_a = float(cand_geom.union(ref_union_m).area)
                            iou_val = inter_a / max(union_a, 1e-9)
                        else:
                            # 点/线按落入参考面缓冲比例计分
                            ref_buf = ref_union_m.buffer(max(max_residual_m, 50.0))
                            if hasattr(cand_geom, "geoms"):
                                sub_g = list(cand_geom.geoms)
                            else:
                                sub_g = [cand_geom]
                            in_cnt = sum(1 for sg in sub_g if ref_buf.contains(sg) or ref_buf.intersects(sg))
                            contain_rate = in_cnt / max(len(sub_g), 1)
                            iou_val = contain_rate

                        cand_bpts = _sample_boundary_points(cand_geom, max_points=128)
                        cand_boundary = cand_geom.boundary if cand_geom.area > 0 else cand_geom
                        d_list: list[float] = []
                        for px, py in cand_bpts:
                            d_list.append(float(Point(px, py).distance(ref_boundary)))
                        for px, py in ref_bpts:
                            d_list.append(float(Point(px, py).distance(cand_boundary)))
                        sym_med = float(statistics.median(d_list)) if d_list else 1e9

                        # 检验物理带域适配度（区分同中央经线的 3° 带与 6° 带，例如 CM 99E 在 102°E 属 6° 带 4506 而非 3° 带 4542）
                        cm_deg, half_band = _epsg_central_meridian_and_band(epsg)
                        in_band_domain = True
                        band_excess_deg = 0.0
                        if cm_deg is not None and half_band is not None:
                            # 检查实际要素中心与边界是否落在分带标称范围内
                            r_min_lon, _r_min_lat, r_max_lon, _r_max_lat = ref_union_4326.bounds
                            # 用实际偏移超过半带宽的程度度量
                            excess = max(
                                0.0,
                                abs(ref_lon - cm_deg) - (half_band + 0.05),
                                max(abs(r_min_lon - cm_deg), abs(r_max_lon - cm_deg)) - (half_band + 0.25),
                            )
                            band_excess_deg = excess
                            in_band_domain = excess <= 0.0

                        l2_scored.append(
                            {
                                "epsg": epsg,
                                "outline_iou": round(iou_val, 6),
                                "containment_rate": round(contain_rate, 6),
                                "sym_median_dist_m": round(sym_med, 3),
                                "in_band_domain": in_band_domain,
                                "band_excess_deg": round(band_excess_deg, 4),
                                "datum_rank": _datum_rank(epsg, candidate_datums),
                                "half_band": half_band or 99.0,
                                "confidence": round(min(0.99, max(0.05, iou_val)), 4),
                                "reason": f"外轮廓 IOU={iou_val:.4f}, 对称边界中位距={sym_med:.2f}m",
                            }
                        )
                    except Exception:
                        continue

                if l2_scored:
                    # 排序策略：
                    # 1) IOU 高者胜（分档到 1e-3 避免浮点微差压过带域与基准优先级）；
                    # 2) 对称边界中位距小者胜（精确到 1m）；
                    # 3) 要素完全落入分带标称范围内者优先（同 CM 下自动区分 3° 与 6°）；
                    # 4) 允许基准顺序优先（CGCS2000 优于 Xian80/Beijing54）。
                    l2_scored.sort(
                        key=lambda item: (
                            -round(float(item["outline_iou"]), 3),
                            round(float(item["sym_median_dist_m"]), 0),
                            0 if item["in_band_domain"] else 1,
                            float(item["band_excess_deg"]),
                            int(item["datum_rank"]),
                            float(item["half_band"]),
                        )
                    )
                    inferred_candidates = l2_scored[:8]
                    top = l2_scored[0]
                    inferred_epsg = int(top["epsg"])
                    best_outline_iou = float(top["outline_iou"])
                    best_containment_rate = float(top["containment_rate"])
                    best_residual_m = float(top["sym_median_dist_m"])
                    inversion_tier = "L2_outline_iou"

        # L3: 8位带号坐标指纹反演（零控制点、零参考层也能唯一解析 25..45 / 13..23 带号）
        if inferred_epsg is None:
            pool = _build_candidate_pool(coord_bbox, candidate_datums)
            cx = 0.5 * (coord_bbox[0] + coord_bbox[2])
            if (25_000_000.0 <= cx <= 45_999_999.0 or 13_000_000.0 <= cx <= 23_999_999.0) and pool:
                inferred_epsg = pool[0]
                inferred_candidates = [
                    {"epsg": c, "confidence": 0.90 if i == 0 else 0.72, "reason": "8位带号坐标指纹"}
                    for i, c in enumerate(pool[:4])
                ]
                inversion_tier = "L3_zone_fingerprint"
            elif base_crs_report.inferred_wkid is not None:
                inferred_epsg = int(base_crs_report.inferred_wkid)
                inferred_candidates = list(base_crs_report.inferred_candidates)
                inversion_tier = "L3_forensics_fingerprint"
            elif verdict == "CONSISTENT" and declared_wkid is not None:
                inferred_epsg = declared_wkid
                inversion_tier = "consistent_declared"

    # 2) 应用纠偏（set_crs allow_override=True，绝不误用 to_crs）+ 可选重投影写盘
    outputs: dict[str, str] = {}
    out_crs_str = ""
    out_geodesic_rel_err: float | None = None
    final_target_crs = None
    if target_crs is not None:
        final_target_crs = (
            CRS.from_epsg(int(target_crs)) if isinstance(target_crs, int) else CRS.from_user_input(target_crs)
        )

    if apply_fix and dst_path is not None and inferred_epsg is not None:
        dst_p = Path(dst_path)
        dst_p.parent.mkdir(parents=True, exist_ok=True)
        inferred_crs = CRS.from_epsg(int(inferred_epsg))
        if is_raster:
            import rasterio

            if final_target_crs is not None and final_target_crs != inferred_crs:
                # 先在临时路径修正源 CRS 标签，再安全重投影
                import tempfile

                from .raster_conservation import align_and_resample_raster

                with tempfile.TemporaryDirectory() as td:
                    fixed_tmp = Path(td) / "fixed_crs.tif"
                    with rasterio.open(src_p) as ds:
                        prof = ds.profile.copy()
                        prof["crs"] = inferred_crs
                        with rasterio.open(fixed_tmp, "w", **prof) as dst_tmp:
                            dst_tmp.write(ds.read())
                    al_res = align_and_resample_raster(
                        fixed_tmp, dst_p, target_crs=target_crs, workspace=workspace
                    )
                    if not al_res.ok:
                        return al_res
                out_crs_str = f"EPSG:{final_target_crs.to_epsg()}" if final_target_crs.to_epsg() else str(final_target_crs)
            else:
                with rasterio.open(src_p) as ds:
                    prof = ds.profile.copy()
                    prof["crs"] = inferred_crs
                    with rasterio.open(dst_p, "w", **prof) as dst_ds:
                        dst_ds.write(ds.read())
                out_crs_str = f"EPSG:{inferred_epsg}"
        else:
            assert gdf is not None
            fixed_gdf = gdf.set_crs(epsg=int(inferred_epsg), allow_override=True)
            if final_target_crs is not None:
                fixed_gdf = fixed_gdf.to_crs(final_target_crs)
                out_epsg = final_target_crs.to_epsg()
                out_crs_str = f"EPSG:{out_epsg}" if out_epsg else str(final_target_crs)
            else:
                out_crs_str = f"EPSG:{inferred_epsg}"
            fixed_gdf.to_file(dst_p)

            # 若写出投影面层，做平面 vs GRS80 椭球面积一致性硬校验（拦截误投 EPSG:3857）
            out_crs_obj = fixed_gdf.crs
            if (
                geom_kind == "Polygon"
                and out_crs_obj is not None
                and not out_crs_obj.is_geographic
                and final_target_crs is not None
            ):
                planar_m2 = float(fixed_gdf.geometry.area.sum())
                g4326 = fixed_gdf.to_crs(4326)
                geod = Geod(ellps="GRS80")
                geod_m2 = 0.0
                for gm in g4326.geometry:
                    if gm is not None and not gm.is_empty:
                        a_m2, _ = geod.geometry_area_perimeter(gm)
                        geod_m2 += abs(float(a_m2))
                if geod_m2 > 0:
                    out_geodesic_rel_err = abs(planar_m2 - geod_m2) / geod_m2

        outputs["dst_path"] = normalize_output_path(dst_p, ws)

    # 3) 内建物理不变量校验
    invariants: list[InvariantCheck] = []
    needs_resolution = verdict in ("CONTRADICTED_LIE", "MISSING")
    invariants.append(
        InvariantCheck(
            name="crs_verdict_resolved",
            passed=(inferred_epsg is not None) if needs_resolution else True,
            severity="blocking",
            blocking_code="CRS_LIE_UNRESOLVED",
            claimed=f"EPSG:{declared_wkid}" if declared_wkid else verdict,
            measured=f"EPSG:{inferred_epsg}" if inferred_epsg else None,
            detail=f"输入判定 {verdict} -> 锁定 EPSG:{inferred_epsg}（层级 {inversion_tier}）",
        )
    )

    if inversion_tier == "L1_control_points" and best_residual_m is not None:
        invariants.append(
            InvariantCheck(
                name="residual_or_iou_within_bound",
                passed=best_residual_m <= max_residual_m,
                severity="blocking",
                blocking_code="CRS_LIE_UNRESOLVED",
                claimed=f"<= {max_residual_m}m",
                measured=round(best_residual_m, 3),
                tol=max_residual_m,
                detail=f"控制点中位残差 {best_residual_m:.2f}m <= {max_residual_m}m",
            )
        )
    elif inversion_tier == "L2_outline_iou" and best_outline_iou is not None:
        bound_ok = (
            best_outline_iou >= min_outline_iou
            if geom_kind == "Polygon"
            else (best_containment_rate or best_outline_iou) >= 0.95
        )
        invariants.append(
            InvariantCheck(
                name="residual_or_iou_within_bound",
                passed=bound_ok,
                severity="blocking",
                blocking_code="CRS_LIE_UNRESOLVED",
                claimed=min_outline_iou if geom_kind == "Polygon" else 0.95,
                measured=round(best_outline_iou, 6),
                tol=min_outline_iou,
                detail=f"外轮廓 IOU={best_outline_iou:.4f}, 对称边界中位距={best_residual_m:.2f}m",
            )
        )

    if out_geodesic_rel_err is not None:
        invariants.append(
            InvariantCheck(
                name="geodesic_area_consistency",
                passed=out_geodesic_rel_err <= 0.015,
                severity="blocking",
                blocking_code="CONSERVATION_OR_AREA_VIOLATION",
                claimed="<= 1.5%",
                measured=round(out_geodesic_rel_err, 6),
                tol=0.015,
                detail=f"目标投影 {out_crs_str} 平面面积与 GRS80 椭球面积相对差 {out_geodesic_rel_err*100:.3f}%",
            )
        )

    # 4) 可选双引擎交叉校验（独立 pyproj 往返坐标残差 + 椭球面积复核）
    cc = CrossCheckReport(enabled=bool(cross_check))
    if cross_check and inferred_epsg is not None:
        cc.primary_engine = "fast_geo"
        cc.secondary_engine = "scipy_pure"
        cc.metric_name = "crs_roundtrip_max_err_m"
        cc.tolerance = 0.1
        try:
            tf_fwd = Transformer.from_crs(inferred_epsg, 4326, always_xy=True)
            tf_inv = Transformer.from_crs(4326, inferred_epsg, always_xy=True)
            cx = 0.5 * (coord_bbox[0] + coord_bbox[2])
            cy = 0.5 * (coord_bbox[1] + coord_bbox[3])
            xs = [coord_bbox[0], coord_bbox[2], cx]
            ys = [coord_bbox[1], coord_bbox[3], cy]
            lons, lats = tf_fwd.transform(xs, ys)
            rx, ry = tf_inv.transform(lons, lats)
            if is_wkid_geographic(inferred_epsg):
                errs = [
                    math.hypot((a - b) * 111320.0 * math.cos(math.radians(cy)), (c - d) * 110574.0)
                    for a, b, c, d in zip(xs, rx, ys, ry)
                ]
            else:
                errs = [math.hypot(a - b, c - d) for a, b, c, d in zip(xs, rx, ys, ry)]
            max_err = max(errs)
            cc.primary_value = 0.0
            cc.secondary_value = round(max_err, 6)
            cc.max_abs_diff = round(max_err, 6)
            cc.max_rel_diff = round(max_err, 6)
            cc.passed = max_err <= cc.tolerance
            cc.detail = f"EPSG:{inferred_epsg} <-> 4326 独立往返残差 {max_err:.6f}m"
        except Exception as exc:
            cc.skipped_reason = f"roundtrip_error:{exc}"

    prov_op: dict[str, Any] = {
        "op": "detect_and_fix_china_crs",
        "src_path": str(src_p),
        "dst_path": outputs.get("dst_path", ""),
        "source_crs_used": f"EPSG:{inferred_epsg}" if inferred_epsg else None,
        "target_crs": out_crs_str or (f"EPSG:{inferred_epsg}" if inferred_epsg else None),
    }
    if final_target_crs is not None and out_crs_str:
        prov_op["area_crs"] = out_crs_str

    return PrimitiveResult(
        ok=True,
        primitive_id="c5.detect_and_fix_china_crs",
        family="C5",
        engine_used="fast_geo",
        cross_check=cc,
        outputs=outputs,
        diagnostics={
            "declared_wkid": declared_wkid,
            "declared_name": declared_name,
            "crs_verdict": verdict,
            "inferred_epsg": inferred_epsg,
            "inversion_tier": inversion_tier,
            "median_residual_m": round(best_residual_m, 3) if best_residual_m is not None else None,
            "outline_iou": round(best_outline_iou, 6) if best_outline_iou is not None else None,
            "datum_shift_suspect": datum_shift_suspect,
            "candidates": inferred_candidates,
            "geodesic_area_rel_err": round(out_geodesic_rel_err, 6) if out_geodesic_rel_err is not None else None,
        },
        invariants_checked=invariants,
        provenance_ops=[prov_op],
    )


# ===================================================================== (2) gcj02_bd09_rectify


_MARS_A = 6378245.0
_MARS_EE = 0.00669342162296594323
_X_PI = math.pi * 3000.0 / 180.0


def _in_china_mask(lon: Any, lat: Any) -> Any:
    return (lon >= 72.004) & (lon <= 137.8347) & (lat >= 0.8293) & (lat <= 55.8271)


def _wgs84_to_gcj02_vec(lon: Any, lat: Any) -> tuple[Any, Any]:
    """向量化标准 WGS84 -> GCJ-02 正向加密函数（境外坐标恒等透传）。"""
    import numpy as np

    lon = np.asarray(lon, dtype=np.float64)
    lat = np.asarray(lat, dtype=np.float64)
    inside = _in_china_mask(lon, lat)
    out_lon = lon.copy()
    out_lat = lat.copy()
    if not np.any(inside):
        return out_lon, out_lat

    lo = lon[inside]
    la = lat[inside]
    x = lo - 105.0
    y = la - 35.0
    pi = np.pi

    dlat = (
        -100.0 + 2.0 * x + 3.0 * y + 0.2 * y * y + 0.1 * x * y + 0.2 * np.sqrt(np.abs(x))
        + (20.0 * np.sin(6.0 * x * pi) + 20.0 * np.sin(2.0 * x * pi)) * (2.0 / 3.0)
        + (20.0 * np.sin(y * pi) + 40.0 * np.sin(y / 3.0 * pi)) * (2.0 / 3.0)
        + (160.0 * np.sin(y / 12.0 * pi) + 320.0 * np.sin(y * pi / 30.0)) * (2.0 / 3.0)
    )
    dlon = (
        300.0 + x + 2.0 * y + 0.1 * x * x + 0.1 * x * y + 0.1 * np.sqrt(np.abs(x))
        + (20.0 * np.sin(6.0 * x * pi) + 20.0 * np.sin(2.0 * x * pi)) * (2.0 / 3.0)
        + (20.0 * np.sin(x * pi) + 40.0 * np.sin(x / 3.0 * pi)) * (2.0 / 3.0)
        + (150.0 * np.sin(x / 12.0 * pi) + 300.0 * np.sin(x / 30.0 * pi)) * (2.0 / 3.0)
    )
    radlat = la / 180.0 * pi
    magic = np.sin(radlat)
    magic = 1.0 - _MARS_EE * magic * magic
    sqrtmagic = np.sqrt(magic)
    dlat = (dlat * 180.0) / ((_MARS_A * (1.0 - _MARS_EE)) / (magic * sqrtmagic) * pi)
    dlon = (dlon * 180.0) / (_MARS_A / sqrtmagic * np.cos(radlat) * pi)
    out_lon[inside] = lo + dlon
    out_lat[inside] = la + dlat
    return out_lon, out_lat


def _gcj02_to_bd09_vec(lon: Any, lat: Any) -> tuple[Any, Any]:
    import numpy as np

    lon = np.asarray(lon, dtype=np.float64)
    lat = np.asarray(lat, dtype=np.float64)
    inside = _in_china_mask(lon, lat)
    out_lon = lon.copy()
    out_lat = lat.copy()
    if not np.any(inside):
        return out_lon, out_lat
    lo = lon[inside]
    la = lat[inside]
    z = np.sqrt(lo * lo + la * la) + 0.00002 * np.sin(la * _X_PI)
    theta = np.arctan2(la, lo) + 0.000003 * np.cos(lo * _X_PI)
    out_lon[inside] = z * np.cos(theta) + 0.0065
    out_lat[inside] = z * np.sin(theta) + 0.006
    return out_lon, out_lat


def _bd09_to_gcj02_vec(
    lon: Any,
    lat: Any,
    *,
    max_iter: int = 8,
    tol_deg: float = 1e-11,
) -> tuple[Any, Any]:
    """高精度 BD-09 -> GCJ-02 逆变换（初值解析近似 + 迭代精化至 <1e-6 m）。"""
    import numpy as np

    lon = np.asarray(lon, dtype=np.float64)
    lat = np.asarray(lat, dtype=np.float64)
    inside = _in_china_mask(lon, lat)
    out_lon = lon.copy()
    out_lat = lat.copy()
    if not np.any(inside):
        return out_lon, out_lat
    lo_obs = lon[inside]
    la_obs = lat[inside]
    x = lo_obs - 0.0065
    y = la_obs - 0.006
    z = np.sqrt(x * x + y * y) - 0.00002 * np.sin(y * _X_PI)
    theta = np.arctan2(y, x) - 0.000003 * np.cos(x * _X_PI)
    cur_lo = z * np.cos(theta)
    cur_la = z * np.sin(theta)
    # 几步不动点/阻尼精化消除 1-step 近似遗留的 ~0.11m 误差
    for _ in range(max(1, int(max_iter))):
        fwd_lo, fwd_la = _gcj02_to_bd09_vec(cur_lo, cur_la)
        err_lo = fwd_lo - lo_obs
        err_la = fwd_la - la_obs
        if float(np.max(np.maximum(np.abs(err_lo), np.abs(err_la)))) < tol_deg:
            break
        cur_lo = cur_lo - err_lo
        cur_la = cur_la - err_la
    out_lon[inside] = cur_lo
    out_lat[inside] = cur_la
    return out_lon, out_lat


def _gcj02_to_wgs84_newton(
    lon_obs: Any,
    lat_obs: Any,
    *,
    max_iter: int = 12,
    tol_deg: float = 1e-9,
) -> tuple[Any, Any, int]:
    """向量化 2D 牛顿-拉夫森逆变换 GCJ-02 -> WGS84（典型 3~4 步收敛至 <1e-10°，即 <0.01 mm）。"""
    import numpy as np

    lon_obs = np.asarray(lon_obs, dtype=np.float64)
    lat_obs = np.asarray(lat_obs, dtype=np.float64)
    inside = _in_china_mask(lon_obs, lat_obs)
    if not np.any(inside):
        return lon_obs.copy(), lat_obs.copy(), 0

    f_lo, f_la = _wgs84_to_gcj02_vec(lon_obs, lat_obs)
    # 一次解析近似初值
    cur_lo = 2.0 * lon_obs - f_lo
    cur_la = 2.0 * lat_obs - f_la
    h = 1e-6
    iters_used = 0

    for k in range(max(1, int(max_iter))):
        iters_used = k + 1
        g_lo, g_la = _wgs84_to_gcj02_vec(cur_lo, cur_la)
        r_lo = g_lo - lon_obs
        r_la = g_la - lat_obs
        max_res = float(np.max(np.maximum(np.abs(r_lo[inside]), np.abs(r_la[inside]))))
        if max_res < tol_deg:
            break

        # 中心差分 2x2 雅可比矩阵
        gp_lo_x, gp_la_x = _wgs84_to_gcj02_vec(cur_lo + h, cur_la)
        gm_lo_x, gm_la_x = _wgs84_to_gcj02_vec(cur_lo - h, cur_la)
        gp_lo_y, gp_la_y = _wgs84_to_gcj02_vec(cur_lo, cur_la + h)
        gm_lo_y, gm_la_y = _wgs84_to_gcj02_vec(cur_lo, cur_la - h)

        j00 = (gp_lo_x - gm_lo_x) / (2.0 * h)
        j10 = (gp_la_x - gm_la_x) / (2.0 * h)
        j01 = (gp_lo_y - gm_lo_y) / (2.0 * h)
        j11 = (gp_la_y - gm_la_y) / (2.0 * h)

        det = j00 * j11 - j01 * j10
        safe_det = np.where(np.abs(det) > 1e-12, det, 1.0)
        d_lo = np.where(inside, (j11 * r_lo - j01 * r_la) / safe_det, 0.0)
        d_la = np.where(inside, (-j10 * r_lo + j00 * r_la) / safe_det, 0.0)
        cur_lo = cur_lo - d_lo
        cur_la = cur_la - d_la

        if float(np.max(np.maximum(np.abs(d_lo[inside]), np.abs(d_la[inside])))) < tol_deg:
            break

    out_lo = np.where(inside, cur_lo, lon_obs)
    out_la = np.where(inside, cur_la, lat_obs)
    return out_lo, out_la, iters_used


def _transform_datum_vec(
    lon: Any,
    lat: Any,
    src_datum: str,
    dst_datum: str,
    *,
    max_iter: int = 12,
    tol_deg: float = 1e-9,
) -> tuple[Any, Any, int]:
    """在 wgs84/cgcs2000/gcj02/bd09 之间执行向量化高精度坐标转换。"""
    import numpy as np

    s = "wgs84" if src_datum == "cgcs2000" else src_datum
    d = "wgs84" if dst_datum == "cgcs2000" else dst_datum
    lon_arr = np.asarray(lon, dtype=np.float64)
    lat_arr = np.asarray(lat, dtype=np.float64)
    if s == d:
        return lon_arr.copy(), lat_arr.copy(), 0

    iters = 0
    # Step 1: 统一转至 WGS84（或 GCJ02）
    if s == "wgs84":
        w_lo, w_la = lon_arr, lat_arr
    elif s == "gcj02":
        if d == "bd09":
            b_lo, b_la = _gcj02_to_bd09_vec(lon_arr, lat_arr)
            return b_lo, b_la, 0
        w_lo, w_la, iters = _gcj02_to_wgs84_newton(lon_arr, lat_arr, max_iter=max_iter, tol_deg=tol_deg)
    elif s == "bd09":
        g_lo, g_la = _bd09_to_gcj02_vec(lon_arr, lat_arr)
        if d == "gcj02":
            return g_lo, g_la, 0
        w_lo, w_la, iters = _gcj02_to_wgs84_newton(g_lo, g_la, max_iter=max_iter, tol_deg=tol_deg)
    else:
        raise ValueError(f"Unsupported src_datum: {src_datum!r}")

    # Step 2: 由 WGS84 转至目标基准
    if d == "wgs84":
        return w_lo, w_la, iters
    if d == "gcj02":
        g_lo, g_la = _wgs84_to_gcj02_vec(w_lo, w_la)
        return g_lo, g_la, iters
    if d == "bd09":
        g_lo, g_la = _wgs84_to_gcj02_vec(w_lo, w_la)
        b_lo, b_la = _gcj02_to_bd09_vec(g_lo, g_la)
        return b_lo, b_la, iters
    raise ValueError(f"Unsupported dst_datum: {dst_datum!r}")


def _median_distance_to_reference_m(
    lons: Any,
    lats: Any,
    reference_layer: Path | None,
    control_points: Sequence[tuple[float, float]] | None,
) -> float | None:
    import numpy as np
    from pyproj import Transformer

    if len(lons) == 0:
        return None
    med_lon = float(np.median(lons))
    med_lat = float(np.median(lats))
    utm_epsg = _utm_epsg_from_lonlat(med_lon, med_lat)
    tf = Transformer.from_crs(4326, utm_epsg, always_xy=True)
    px, py = tf.transform(lons, lats)

    if control_points is not None and len(control_points) == len(lons):
        rx, ry = tf.transform([c[0] for c in control_points], [c[1] for c in control_points])
        dists = np.hypot(np.asarray(px) - np.asarray(rx), np.asarray(py) - np.asarray(ry))
        return float(np.median(dists))

    if reference_layer is not None:
        import geopandas as gpd
        from shapely.geometry import Point
        from shapely.strtree import STRtree

        ref_gdf = gpd.read_file(reference_layer)
        if ref_gdf.crs is None:
            ref_gdf = ref_gdf.set_crs(4326)
        ref_utm = ref_gdf.to_crs(utm_epsg)
        ref_geoms = [g for g in ref_utm.geometry if g is not None and not g.is_empty]
        if not ref_geoms:
            return None
        tree = STRtree(ref_geoms)
        dists_list: list[float] = []
        for x_v, y_v in zip(px, py):
            pt = Point(float(x_v), float(y_v))
            idx = tree.nearest(pt)
            dists_list.append(float(pt.distance(ref_geoms[int(idx)])))
        return float(statistics.median(dists_list)) if dists_list else None
    return None


@primitive_entry("c5.gcj02_bd09_rectify", "C5")
def gcj02_bd09_rectify(
    src_path: str | Path,
    dst_path: str | Path,
    *,
    src_datum: Literal["auto", "gcj02", "bd09", "wgs84"] = "auto",
    dst_datum: Literal["wgs84", "cgcs2000", "gcj02", "bd09"] = "wgs84",
    lon_col: str | None = None,
    lat_col: str | None = None,
    reference_layer: str | Path | None = None,
    control_points_csv: str | Path | None = None,
    max_iter: int = 12,
    tol_deg: float = 1e-9,
    auto_detect_min_improvement_ratio: float = 0.50,
    cross_check: bool = False,
    workspace: str | Path | None = None,
) -> PrimitiveResult:
    """GCJ-02 / BD-09 非线性偏移探测与向量化牛顿迭代高精度反演（<0.5 m）。"""
    try:
        import numpy as np
        from pyproj import Geod
    except ModuleNotFoundError as exc:
        return missing_dependency_result("c5.gcj02_bd09_rectify", "C5", [getattr(exc, "name", None) or "numpy"])

    ws = resolve_workspace(workspace)
    src_p = Path(src_path)
    dst_p = Path(dst_path)
    if not src_p.is_file():
        return PrimitiveResult(
            ok=False,
            primitive_id="c5.gcj02_bd09_rectify",
            family="C5",
            engine_used="fast_geo",
            error={"type": "FileNotFoundError", "message": f"输入文件不存在: {src_p}"},
        )

    suffix = src_p.suffix.lower()
    is_tabular = suffix in {".csv", ".xlsx", ".xls"}
    warnings: list[str] = []

    df = None
    gdf = None
    orig_crs = None
    eff_lon_col = lon_col
    eff_lat_col = lat_col
    sample_lons = None
    sample_lats = None
    in_feature_count = 0

    if is_tabular:
        try:
            import pandas as pd
        except ModuleNotFoundError as exc:
            return missing_dependency_result("c5.gcj02_bd09_rectify", "C5", [getattr(exc, "name", None) or "pandas"])
        if suffix == ".csv":
            df = pd.read_csv(src_p)
        else:
            df = pd.read_excel(src_p)
        low_map = {str(c).strip().lower(): c for c in df.columns}
        if eff_lon_col is None:
            eff_lon_col = next(
                (low_map[k] for k in ("lon", "lng", "longitude", "x", "gcj_lon", "bd_lon", "经度") if k in low_map),
                None,
            )
        if eff_lat_col is None:
            eff_lat_col = next(
                (low_map[k] for k in ("lat", "latitude", "y", "gcj_lat", "bd_lat", "纬度") if k in low_map),
                None,
            )
        if not eff_lon_col or not eff_lat_col:
            return PrimitiveResult(
                ok=False,
                primitive_id="c5.gcj02_bd09_rectify",
                family="C5",
                engine_used="fast_geo",
                error={"type": "ValueError", "message": f"未能识别经纬度列（现有列: {list(df.columns)}）"},
            )
        valid_rows = df[eff_lon_col].notna() & df[eff_lat_col].notna()
        in_feature_count = int(valid_rows.sum())
        all_lons = df.loc[valid_rows, eff_lon_col].astype(float).to_numpy()
        all_lats = df.loc[valid_rows, eff_lat_col].astype(float).to_numpy()
        sample_lons, sample_lats = all_lons, all_lats
    else:
        try:
            import geopandas as gpd
        except ModuleNotFoundError as exc:
            return missing_dependency_result("c5.gcj02_bd09_rectify", "C5", [getattr(exc, "name", None) or "geopandas"])
        gdf = gpd.read_file(src_p)
        orig_crs = gdf.crs
        if orig_crs is not None and not orig_crs.is_geographic:
            gdf_geo = gdf.to_crs(4326)
        else:
            gdf_geo = gdf
        valid_mask_g = gdf_geo.geometry.notna() & (~gdf_geo.geometry.is_empty)
        in_feature_count = int(valid_mask_g.sum())
        rep_pts = gdf_geo.loc[valid_mask_g, "geometry"].representative_point()
        sample_lons = rep_pts.x.to_numpy(dtype=np.float64)
        sample_lats = rep_pts.y.to_numpy(dtype=np.float64)

    # 1) 自动偏移探测（仅对中国境内坐标 + 严格防误纠偏守门）
    inside_sample = _in_china_mask(sample_lons, sample_lats)
    n_inside = int(np.sum(inside_sample))
    d_raw: float | None = None
    d_gcj: float | None = None
    d_bd: float | None = None
    d_after: float | None = None
    detected_src = src_datum

    ref_p = Path(reference_layer) if reference_layer is not None else None
    cp_pairs: list[tuple[float, float]] | None = None
    if control_points_csv is not None and Path(control_points_csv).is_file():
        from ..forensics.china_crs import load_control_points_csv

        cps = load_control_points_csv(control_points_csv)
        if cps and len(cps) == len(sample_lons):
            cp_pairs = [(float(c["lon"]), float(c["lat"])) for c in cps]

    if src_datum == "auto":
        if n_inside == 0:
            detected_src = "wgs84"
        elif ref_p is None and cp_pairs is None:
            detected_src = "wgs84"
            warnings.append("src_datum='auto' 但未提供 reference_layer 或 control_points_csv，保守保持 wgs84 原样透传。")
        else:
            in_lons = sample_lons[inside_sample]
            in_lats = sample_lats[inside_sample]
            step = max(1, len(in_lons) // 500)
            s_lo = in_lons[::step][:500]
            s_la = in_lats[::step][:500]
            sub_cp = cp_pairs[::step][:500] if cp_pairs is not None and n_inside == len(sample_lons) else None

            d_raw = _median_distance_to_reference_m(s_lo, s_la, ref_p, sub_cp)
            g_lo, g_la, _ = _transform_datum_vec(s_lo, s_la, "gcj02", "wgs84", max_iter=max_iter, tol_deg=tol_deg)
            d_gcj = _median_distance_to_reference_m(g_lo, g_la, ref_p, sub_cp)
            b_lo, b_la, _ = _transform_datum_vec(s_lo, s_la, "bd09", "wgs84", max_iter=max_iter, tol_deg=tol_deg)
            d_bd = _median_distance_to_reference_m(b_lo, b_la, ref_p, sub_cp)

            candidates_d = []
            if d_gcj is not None:
                candidates_d.append(("gcj02", d_gcj))
            if d_bd is not None:
                candidates_d.append(("bd09", d_bd))
            candidates_d.sort(key=lambda item: item[1])

            if (
                d_raw is not None
                and candidates_d
                and d_raw > 80.0
                and candidates_d[0][1] < d_raw * (1.0 - float(auto_detect_min_improvement_ratio))
            ):
                detected_src = candidates_d[0][0]
                d_after = candidates_d[0][1]
            else:
                detected_src = "wgs84"
                d_after = d_raw
    elif ref_p is not None or cp_pairs is not None:
        in_lons = sample_lons[inside_sample]
        in_lats = sample_lats[inside_sample]
        if len(in_lons) > 0:
            step = max(1, len(in_lons) // 500)
            s_lo, s_la = in_lons[::step][:500], in_lats[::step][:500]
            d_raw = _median_distance_to_reference_m(s_lo, s_la, ref_p, None)
            t_lo, t_la, _ = _transform_datum_vec(s_lo, s_la, detected_src, dst_datum, max_iter=max_iter, tol_deg=tol_deg)
            d_after = _median_distance_to_reference_m(t_lo, t_la, ref_p, None)

    # 2) 全量高精度坐标转换与落盘
    dst_p.parent.mkdir(parents=True, exist_ok=True)
    iters_used = 0
    all_src_lo = None
    all_src_la = None
    all_dst_lo = None
    all_dst_la = None
    out_feature_count = 0

    if is_tabular:
        assert df is not None and eff_lon_col is not None and eff_lat_col is not None
        out_df = df.copy()
        valid_rows = out_df[eff_lon_col].notna() & out_df[eff_lat_col].notna()
        all_src_lo = out_df.loc[valid_rows, eff_lon_col].to_numpy(dtype=np.float64, copy=True)
        all_src_la = out_df.loc[valid_rows, eff_lat_col].to_numpy(dtype=np.float64, copy=True)
        all_dst_lo, all_dst_la, iters_used = _transform_datum_vec(
            all_src_lo, all_src_la, detected_src, dst_datum, max_iter=max_iter, tol_deg=tol_deg
        )
        out_df.loc[valid_rows, eff_lon_col] = all_dst_lo
        out_df.loc[valid_rows, eff_lat_col] = all_dst_la
        out_feature_count = int(valid_rows.sum())
        if dst_p.suffix.lower() in {".xlsx", ".xls"}:
            out_df.to_excel(dst_p, index=False)
        else:
            out_df.to_csv(dst_p, index=False, encoding="utf-8-sig")
    else:
        import shapely

        assert gdf is not None
        work_gdf = gdf.to_crs(4326) if (orig_crs is not None and not orig_crs.is_geographic) else gdf.copy()

        def _vec_fn(coords: Any) -> Any:
            nonlocal iters_used
            c_arr = np.asarray(coords, dtype=np.float64)
            new_lo, new_la, it_k = _transform_datum_vec(
                c_arr[:, 0], c_arr[:, 1], detected_src, dst_datum, max_iter=max_iter, tol_deg=tol_deg
            )
            iters_used = max(iters_used, it_k)
            out_c = c_arr.copy()
            out_c[:, 0] = new_lo
            out_c[:, 1] = new_la
            return out_c

        new_geoms = [
            shapely.transform(g, _vec_fn, include_z=(g.has_z if hasattr(g, "has_z") else False))
            if (g is not None and not g.is_empty)
            else g
            for g in work_gdf.geometry
        ]
        work_gdf = work_gdf.set_geometry(new_geoms)
        out_epsg = 4490 if dst_datum == "cgcs2000" else 4326
        work_gdf = work_gdf.set_crs(epsg=out_epsg, allow_override=True)
        if orig_crs is not None and not orig_crs.is_geographic:
            work_gdf = work_gdf.to_crs(orig_crs)
        work_gdf.to_file(dst_p)
        out_feature_count = int((work_gdf.geometry.notna() & (~work_gdf.geometry.is_empty)).sum())

        # 用代表点做往返精度校验
        all_src_lo, all_src_la = sample_lons, sample_lats
        all_dst_lo, all_dst_la, _ = _transform_datum_vec(
            all_src_lo, all_src_la, detected_src, dst_datum, max_iter=max_iter, tol_deg=tol_deg
        )

    # 3) 往返误差硬校验（<0.5 m）
    geod = Geod(ellps="GRS80")
    max_rt_m = 0.0
    if len(all_src_lo) > 0:
        rt_lo, rt_la, _ = _transform_datum_vec(
            all_dst_lo, all_dst_la, dst_datum, detected_src, max_iter=max_iter, tol_deg=tol_deg
        )
        _, _, dists_m = geod.inv(all_src_lo, all_src_la, rt_lo, rt_la)
        finite_d = np.asarray(dists_m, dtype=np.float64)
        finite_d = finite_d[np.isfinite(finite_d)]
        max_rt_m = float(np.max(finite_d)) if finite_d.size > 0 else 0.0

    is_identity = (
        ("wgs84" if detected_src == "cgcs2000" else detected_src)
        == ("wgs84" if dst_datum == "cgcs2000" else dst_datum)
    )
    invariants: list[InvariantCheck] = [
        InvariantCheck(
            name="roundtrip_precision_submeter",
            passed=max_rt_m < 0.5,
            severity="blocking",
            blocking_code="CRS_LIE_UNRESOLVED",
            claimed="< 0.5m",
            measured=round(max_rt_m, 6),
            tol=0.5,
            detail=f"全量点往返最大误差 {max_rt_m:.6f}m（要求 < 0.5m）",
        ),
        InvariantCheck(
            name="feature_count_preserved",
            passed=out_feature_count == in_feature_count,
            severity="blocking",
            blocking_code="CONSERVATION_OR_AREA_VIOLATION",
            claimed=in_feature_count,
            measured=out_feature_count,
            detail=f"输入有效要素 {in_feature_count} -> 输出 {out_feature_count}",
        ),
    ]
    if (ref_p is not None or cp_pairs is not None) and (not is_identity) and d_raw is not None and d_after is not None:
        invariants.append(
            InvariantCheck(
                name="reference_alignment_improved",
                passed=d_after < d_raw,
                severity="blocking",
                blocking_code="CRS_LIE_UNRESOLVED",
                claimed=f"< {d_raw:.2f}m",
                measured=round(d_after, 3),
                detail=f"距参考要素中位距离 {d_raw:.2f}m -> {d_after:.2f}m",
            )
        )

    # 4) 可选双引擎交叉校验（scipy.optimize.root method='hybr' 独立求解）
    cc = CrossCheckReport(enabled=bool(cross_check))
    if cross_check and not is_identity and len(all_src_lo) > 0:
        cc.primary_engine = "fast_geo"
        cc.secondary_engine = "scipy_pure"
        cc.metric_name = "newton_vs_scipy_hybr_max_diff_m"
        cc.tolerance = 0.01
        try:
            from scipy.optimize import root

            in_idx = np.where(_in_china_mask(all_src_lo, all_src_la))[0]
            if in_idx.size == 0:
                cc.skipped_reason = "no_points_inside_china"
            else:
                step = max(1, in_idx.size // 100)
                pick = in_idx[::step][:100]
                max_diff_m = 0.0
                for idx_i in pick:
                    obs_lo = float(all_src_lo[idx_i])
                    obs_la = float(all_src_la[idx_i])
                    if detected_src == "bd09":
                        g_lo_arr, g_la_arr = _bd09_to_gcj02_vec([obs_lo], [obs_la])
                        target_gcj = (float(g_lo_arr[0]), float(g_la_arr[0]))
                    else:
                        target_gcj = (obs_lo, obs_la)

                    if detected_src in ("gcj02", "bd09") and dst_datum in ("wgs84", "cgcs2000"):
                        def _resid(xy: Any, _t: tuple[float, float] = target_gcj) -> Any:
                            fl, fa = _wgs84_to_gcj02_vec([xy[0]], [xy[1]])
                            return [float(fl[0]) - _t[0], float(fa[0]) - _t[1]]

                        sol = root(_resid, [target_gcj[0], target_gcj[1]], method="hybr", tol=1e-11)
                        s_lo, s_la = float(sol.x[0]), float(sol.x[1])
                    else:
                        s_lo, s_la = float(all_dst_lo[idx_i]), float(all_dst_la[idx_i])

                    _, _, dm = geod.inv(float(all_dst_lo[idx_i]), float(all_dst_la[idx_i]), s_lo, s_la)
                    max_diff_m = max(max_diff_m, abs(float(dm)))
                cc.primary_value = 0.0
                cc.secondary_value = round(max_diff_m, 6)
                cc.max_abs_diff = round(max_diff_m, 6)
                cc.max_rel_diff = round(max_diff_m, 6)
                cc.passed = max_diff_m < cc.tolerance
                cc.detail = f"向量化牛顿法 vs scipy.optimize.root(hybr) 最大坐标差 {max_diff_m:.6f}m"
        except Exception as exc:
            cc.skipped_reason = f"scipy_root_unavailable:{exc}"

    rect_tag = f"{detected_src}_to_{dst_datum}"
    return PrimitiveResult(
        ok=True,
        primitive_id="c5.gcj02_bd09_rectify",
        family="C5",
        engine_used="fast_geo",
        cross_check=cc,
        outputs={"dst_path": normalize_output_path(dst_p, ws)},
        diagnostics={
            "requested_src_datum": src_datum,
            "detected_datum": detected_src,
            "dst_datum": dst_datum,
            "datum_rectification": rect_tag,
            "identity_passthrough": is_identity,
            "points_inside_china": n_inside,
            "feature_count": out_feature_count,
            "newton_iterations": iters_used,
            "max_roundtrip_err_m": round(max_rt_m, 6),
            "median_dist_raw_m": round(d_raw, 3) if d_raw is not None else None,
            "median_dist_gcj_m": round(d_gcj, 3) if d_gcj is not None else None,
            "median_dist_bd_m": round(d_bd, 3) if d_bd is not None else None,
            "median_dist_after_m": round(d_after, 3) if d_after is not None else None,
            "cgcs2000_wgs84_note": "CGCS2000 与 WGS84 在 2000 历元平面差 <0.1m，按高精度工程等价处理。"
            if dst_datum == "cgcs2000"
            else "",
        },
        invariants_checked=invariants,
        provenance_ops=[
            {
                "op": "gcj02_rectify" if not is_identity else "datum_check_identity",
                "src_path": str(src_p),
                "dst_path": normalize_output_path(dst_p, ws),
                "datum_rectification": rect_tag,
                "domain_facts": {
                    "datum_rectification": rect_tag,
                },
            }
        ],
        warnings=warnings,
    )


# ===================================================================== (3) datum_transform_7param


@primitive_entry("c5.datum_transform_7param", "C5")
def datum_transform_7param(
    src_path: str | Path,
    dst_path: str | Path,
    *,
    src_crs: int | str,
    dst_crs: int | str,
    towgs84_7param: tuple[float, float, float, float, float, float, float] | None = None,
    control_points_csv: str | Path | None = None,
    workspace: str | Path | None = None,
) -> PrimitiveResult:
    """布尔沙-沃尔夫七参数基准转换（支持显式参数或 >=3 控制点最小二乘拟合）。"""
    try:
        import geopandas as gpd
        import numpy as np
        import shapely
        from pyproj import CRS, Transformer
    except ModuleNotFoundError as exc:
        return missing_dependency_result(
            "c5.datum_transform_7param",
            "C5",
            [getattr(exc, "name", None) or "pyproj"],
        )

    ws = resolve_workspace(workspace)
    src_p = Path(src_path)
    dst_p = Path(dst_path)
    if not src_p.is_file():
        return PrimitiveResult(
            ok=False,
            primitive_id="c5.datum_transform_7param",
            family="C5",
            engine_used="fast_geo",
            error={"type": "FileNotFoundError", "message": f"输入文件不存在: {src_p}"},
        )

    c_src = CRS.from_epsg(int(src_crs)) if isinstance(src_crs, int) else CRS.from_user_input(src_crs)
    c_dst = CRS.from_epsg(int(dst_crs)) if isinstance(dst_crs, int) else CRS.from_user_input(dst_crs)
    src_ellps = c_src.ellipsoid
    dst_ellps = c_dst.ellipsoid
    src_a = float(src_ellps.semi_major_metre)
    src_rf = float(src_ellps.inverse_flattening)
    dst_a = float(dst_ellps.semi_major_metre)
    dst_rf = float(dst_ellps.inverse_flattening)

    fit_rmse_m: float | None = None
    params_7 = towgs84_7param

    if params_7 is None:
        if control_points_csv is None or not Path(control_points_csv).is_file():
            return PrimitiveResult(
                ok=False,
                primitive_id="c5.datum_transform_7param",
                family="C5",
                engine_used="fast_geo",
                error={"type": "ValueError", "message": "必须提供 towgs84_7param 或 control_points_csv（至少 3 个同名控制点）"},
            )
        try:
            from scipy.optimize import least_squares
        except ModuleNotFoundError as exc:
            return missing_dependency_result("c5.datum_transform_7param", "C5", [getattr(exc, "name", None) or "scipy"])

        rows = list(csv.DictReader(Path(control_points_csv).read_text(encoding="utf-8-sig").splitlines()))
        if len(rows) < 3:
            return PrimitiveResult(
                ok=False,
                primitive_id="c5.datum_transform_7param",
                family="C5",
                engine_used="fast_geo",
                error={"type": "ValueError", "message": f"拟合七参数至少需要 3 个控制点，实际仅 {len(rows)} 个"},
            )
        low = {k.strip().lower(): k for k in rows[0].keys() if k}
        sx_k = next((low[k] for k in ("src_x", "src_lon", "x1", "lon1") if k in low), None)
        sy_k = next((low[k] for k in ("src_y", "src_lat", "y1", "lat1") if k in low), None)
        sz_k = next((low[k] for k in ("src_z", "z1", "h1") if k in low), None)
        dx_k = next((low[k] for k in ("dst_x", "dst_lon", "x2", "lon2") if k in low), None)
        dy_k = next((low[k] for k in ("dst_y", "dst_lat", "y2", "lat2") if k in low), None)
        dz_k = next((low[k] for k in ("dst_z", "z2", "h2") if k in low), None)
        if not all((sx_k, sy_k, dx_k, dy_k)):
            return PrimitiveResult(
                ok=False,
                primitive_id="c5.datum_transform_7param",
                family="C5",
                engine_used="fast_geo",
                error={"type": "ValueError", "message": "控制点 CSV 需包含 src_x/src_y/dst_x/dst_y 列"},
            )

        tf_src_geog = Transformer.from_crs(c_src, c_src.geodetic_crs, always_xy=True)
        tf_dst_geog = Transformer.from_crs(c_dst, c_dst.geodetic_crs, always_xy=True)
        to_cart_src = Transformer.from_pipeline(f"+proj=cart +a={src_a} +rf={src_rf}")
        to_cart_dst = Transformer.from_pipeline(f"+proj=cart +a={dst_a} +rf={dst_rf}")

        src_xyz_list = []
        dst_xyz_list = []
        for r in rows:
            slon, slat = tf_src_geog.transform(float(r[sx_k]), float(r[sy_k]))
            sz = float(r[sz_k]) if sz_k and r.get(sz_k) else 0.0
            dlon, dlat = tf_dst_geog.transform(float(r[dx_k]), float(r[dy_k]))
            dz = float(r[dz_k]) if dz_k and r.get(dz_k) else 0.0
            src_xyz_list.append(to_cart_src.transform(math.radians(slon), math.radians(slat), sz))
            dst_xyz_list.append(to_cart_dst.transform(math.radians(dlon), math.radians(dlat), dz))

        P1 = np.asarray(src_xyz_list, dtype=np.float64)
        P2 = np.asarray(dst_xyz_list, dtype=np.float64)
        arcsec_to_rad = math.pi / (180.0 * 3600.0)

        def _bw_residuals(p: Any) -> Any:
            dx, dy, dz, rx_as, ry_as, rz_as, ds_ppm = p
            rx, ry, rz = rx_as * arcsec_to_rad, ry_as * arcsec_to_rad, rz_as * arcsec_to_rad
            scale = 1.0 + ds_ppm * 1e-6
            # Position-vector convention (matches PROJ +proj=helmert +convention=position_vector)
            x1, y1, z1 = P1[:, 0], P1[:, 1], P1[:, 2]
            xp = dx + scale * (x1 - rz * y1 + ry * z1)
            yp = dy + scale * (rz * x1 + y1 - rx * z1)
            zp = dz + scale * (-ry * x1 + rx * y1 + z1)
            return np.concatenate([xp - P2[:, 0], yp - P2[:, 1], zp - P2[:, 2]])

        lsq = least_squares(_bw_residuals, np.zeros(7, dtype=np.float64))
        params_7 = tuple(float(v) for v in lsq.x)
        res_vec = _bw_residuals(lsq.x).reshape(3, -1)
        fit_rmse_m = float(np.sqrt(np.mean(np.sum(res_vec * res_vec, axis=0))))

    dx, dy, dz, rx, ry, rz, ds = [float(v) for v in params_7]
    pipeline_str = (
        f"+proj=pipeline "
        f"+step +proj=unitconvert +xy_in=deg +xy_out=rad "
        f"+step +proj=cart +a={src_a} +rf={src_rf} "
        f"+step +proj=helmert +x={dx} +y={dy} +z={dz} +rx={rx} +ry={ry} +rz={rz} +s={ds} +convention=position_vector "
        f"+step +inv +proj=cart +a={dst_a} +rf={dst_rf} "
        f"+step +proj=unitconvert +xy_in=rad +xy_out=deg"
    )
    tf_to_src_geog = Transformer.from_crs(c_src, c_src.geodetic_crs, always_xy=True)
    tf_helmert = Transformer.from_pipeline(pipeline_str)
    tf_from_dst_geog = Transformer.from_crs(c_dst.geodetic_crs, c_dst, always_xy=True)

    gdf = gpd.read_file(src_p)
    in_cnt = len(gdf)

    def _apply_7p(coords: Any) -> Any:
        c = np.asarray(coords, dtype=np.float64)
        glon, glat = tf_to_src_geog.transform(c[:, 0], c[:, 1])
        hlon, hlat = tf_helmert.transform(glon, glat)
        nx, ny = tf_from_dst_geog.transform(hlon, hlat)
        out_c = c.copy()
        out_c[:, 0] = nx
        out_c[:, 1] = ny
        return out_c

    new_geoms = [
        shapely.transform(g, _apply_7p, include_z=(g.has_z if hasattr(g, "has_z") else False))
        if (g is not None and not g.is_empty)
        else g
        for g in gdf.geometry
    ]
    out_gdf = gdf.set_geometry(new_geoms).set_crs(c_dst, allow_override=True)
    dst_p.parent.mkdir(parents=True, exist_ok=True)
    out_gdf.to_file(dst_p)

    invariants = [
        InvariantCheck(
            name="feature_count_preserved",
            passed=len(out_gdf) == in_cnt,
            severity="blocking",
            blocking_code="CONSERVATION_OR_AREA_VIOLATION",
            claimed=in_cnt,
            measured=len(out_gdf),
        )
    ]
    if fit_rmse_m is not None:
        invariants.append(
            InvariantCheck(
                name="control_point_fit_rmse",
                passed=fit_rmse_m <= 5.0,
                severity="blocking",
                blocking_code="CRS_LIE_UNRESOLVED",
                claimed="<= 5.0m",
                measured=round(fit_rmse_m, 6),
                tol=5.0,
                detail=f"七参数控制点拟合 RMSE = {fit_rmse_m:.4f}m",
            )
        )

    dst_epsg = c_dst.to_epsg()
    return PrimitiveResult(
        ok=True,
        primitive_id="c5.datum_transform_7param",
        family="C5",
        engine_used="fast_geo",
        outputs={"dst_path": normalize_output_path(dst_p, ws)},
        diagnostics={
            "towgs84_7param": [round(float(v), 6) for v in params_7],
            "fit_rmse_m": round(fit_rmse_m, 6) if fit_rmse_m is not None else None,
            "feature_count": len(out_gdf),
        },
        invariants_checked=invariants,
        provenance_ops=[
            {
                "op": "datum_transform_7param",
                "src_path": str(src_p),
                "dst_path": normalize_output_path(dst_p, ws),
                "target_crs": f"EPSG:{dst_epsg}" if dst_epsg else str(c_dst),
                "domain_facts": {
                    "datum_rectification": f"{c_src.to_epsg() or 'custom'}_7param_to_{dst_epsg or 'custom'}",
                },
            }
        ],
    )


__all__ = [
    "CHINA_EPSG_CATALOG",
    "datum_transform_7param",
    "detect_and_fix_china_crs",
    "gcj02_bd09_rectify",
]
