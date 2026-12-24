# -*- coding: utf-8 -*-
"""矢量全量拓扑体检器（R-A3 / DAIR-564 §2.1）：消灭 150 面硬截断。

三层自适应执行引擎（确保既在装有 shapely/pyogrio 的环境毫秒级全量精算，也在精简
``.venv`` 下自动借 FastGeo Python 或纯 Python 准确检出重码/重复几何/轴对齐重叠）：
1. 进程内 ``shapely.STRtree`` + ``pyogrio``（WKB 哈希瞬间秒杀重复几何 + DE-9IM ``2********`` 剔除纯共边）；
2. 当前解释器缺 ``shapely`` 时，若探测到可用 ``fast_python``（``resolve_fast_python``）且未禁用子进程，
   在单文件硬超时（默认 5.0s）内调用一次轻量子进程跑 ``STRtree``；
3. 纯 Python 零外部地理包兜底：精确读取 ``.shp/.dbf/.geojson``，检出全部重复几何重叠（如 385 县
   8,386 km² 重复面）、重码键重叠、轴对齐矩形重叠、环自相交，并用 ``pyproj.Geod(ellps="GRS80")``
   算精确椭球面积。
"""

from __future__ import annotations

import collections
import hashlib
import json
import math
import os
import sqlite3
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

from .china_crs import is_wkid_geographic
from .schema import TopologyForensics

#: 参与重码键检测的候选键字段名（小写）。
_KEY_FIELD_CANDIDATES = (
    "code", "adcode", "xzqdm", "id", "fid", "county_id", "city_id", "name", "county", "名称", "代码",
)

#: 缓存 fast_python 探测结果（单进程只探测一次）。
_FAST_PY_CACHE: tuple[bool, str | None, str | None] = (False, None, None)


def _cached_fast_python() -> tuple[str | None, str | None]:
    global _FAST_PY_CACHE
    if os.getenv("GIS_FORENSICS_NO_SUBPROCESS") == "1":
        return None, None
    if _FAST_PY_CACHE[0]:
        return _FAST_PY_CACHE[1], _FAST_PY_CACHE[2]
    try:
        from ..runtime.fast_geo_runner import resolve_fast_python

        py, eng = resolve_fast_python()
        if py and os.path.normcase(os.path.abspath(py)) != os.path.normcase(os.path.abspath(sys.executable)):
            _FAST_PY_CACHE = (True, py, eng)
            return py, eng
    except Exception:
        pass
    _FAST_PY_CACHE = (True, None, None)
    return None, None


def _ring_signed_area(ring: Sequence[Sequence[float]]) -> float:
    if len(ring) < 3:
        return 0.0
    acc = 0.0
    for i in range(len(ring) - 1):
        x1, y1 = float(ring[i][0]), float(ring[i][1])
        x2, y2 = float(ring[i + 1][0]), float(ring[i + 1][1])
        acc += x1 * y2 - x2 * y1
    return acc * 0.5


def _ring_centroid(ring: Sequence[Sequence[float]]) -> tuple[float, float]:
    if not ring:
        return 0.0, 0.0
    a = cx = cy = 0.0
    for i in range(len(ring) - 1):
        x0, y0 = float(ring[i][0]), float(ring[i][1])
        x1, y1 = float(ring[i + 1][0]), float(ring[i + 1][1])
        c = x0 * y1 - x1 * y0
        a += c
        cx += (x0 + x1) * c
        cy += (y0 + y1) * c
    if abs(a) < 1e-12:
        n = len(ring)
        return (sum(float(p[0]) for p in ring) / n, sum(float(p[1]) for p in ring) / n)
    return cx / (3.0 * a), cy / (3.0 * a)


_GRS80_GEOD: Any = None


def _get_grs80_geod() -> Any:
    global _GRS80_GEOD
    if _GRS80_GEOD is None:
        from pyproj import Geod

        _GRS80_GEOD = Geod(ellps="GRS80")
    return _GRS80_GEOD


def _polygon_area_geodesic_m2(rings: Sequence[Sequence[Sequence[float]]]) -> float:
    """用缓存的 pyproj.Geod(ellps='GRS80') 精确计算经纬度多边形面积（m²）。"""
    try:
        geod = _get_grs80_geod()
        signed_total = 0.0
        for idx, ring in enumerate(rings):
            if len(ring) < 3:
                continue
            lons = [float(p[0]) for p in ring]
            lats = [float(p[1]) for p in ring]
            area, _ = geod.polygon_area_perimeter(lons, lats)
            if idx == 0:
                signed_total += abs(area)
            else:
                if _ring_signed_area(ring) * _ring_signed_area(rings[0]) < 0:
                    signed_total -= abs(area)
                else:
                    signed_total += abs(area)
        return max(0.0, float(signed_total))
    except Exception:
        from ..engine.cheap_facts import _geodesic_ring_area_m2

        signed = 0.0
        for ring in rings:
            pts = [(float(p[0]), float(p[1])) for p in ring if len(p) >= 2]
            signed += _geodesic_ring_area_m2(pts)
        return abs(signed)


def _fast_geom_bucket(
    rings: Sequence[Sequence[Sequence[float]]],
    bbox: Sequence[float],
    area_m2: float,
) -> tuple[Any, ...]:
    """O(1) 几何预分桶键（零顶点字符串拼接）；仅对同桶候选做精确坐标哈希确认重复面。"""
    lens = tuple(len(r) for r in rings[:8])
    return (
        len(rings),
        lens,
        round(float(bbox[0]), 4),
        round(float(bbox[1]), 4),
        round(float(bbox[2]), 4),
        round(float(bbox[3]), 4),
        round(float(area_m2), 0),
    )


def _canonical_rings_hash(rings: Sequence[Sequence[Sequence[float]]]) -> str:
    """几何规范化指纹（用于确认同桶候选是否为精确重复面）。"""
    h = hashlib.sha1()
    for ring in rings:
        h.update(f"R{len(ring)}:".encode("ascii"))
        for p in ring:
            h.update(f"{round(float(p[0]), 6)},{round(float(p[1]), 6)};".encode("ascii"))
    return h.hexdigest()


def _bbox_of_rings(rings: Sequence[Sequence[Sequence[float]]]) -> list[float] | None:
    xmin = ymin = float("inf")
    xmax = ymax = float("-inf")
    found = False
    for ring in rings:
        for p in ring:
            x, y = float(p[0]), float(p[1])
            if x < xmin:
                xmin = x
            if x > xmax:
                xmax = x
            if y < ymin:
                ymin = y
            if y > ymax:
                ymax = y
            found = True
    return [xmin, ymin, xmax, ymax] if found else None


def _bbox_overlap_pairs(boxes: list[list[float]]) -> list[tuple[int, int]]:
    order = sorted(range(len(boxes)), key=lambda i: boxes[i][0])
    active: list[int] = []
    pairs: list[tuple[int, int]] = []
    for i in order:
        x0, y0, x1, y1 = boxes[i]
        active = [j for j in active if boxes[j][2] >= x0]
        for j in active:
            if y0 <= boxes[j][3] and boxes[j][1] <= y1:
                pairs.append((j, i) if j < i else (i, j))
        active.append(i)
    return pairs


def _is_axis_rect(ring: Sequence[Sequence[float]]) -> bool:
    if len(ring) != 5:
        return False
    xs = {round(float(p[0]), 7) for p in ring}
    ys = {round(float(p[1]), 7) for p in ring}
    return len(xs) == 2 and len(ys) == 2


def _rect_intersection_area(b1: Sequence[float], b2: Sequence[float]) -> float:
    w = min(b1[2], b2[2]) - max(b1[0], b2[0])
    h = min(b1[3], b2[3]) - max(b1[1], b2[1])
    return w * h if w > 0.0 and h > 0.0 else 0.0


def _detect_duplicate_key_groups(
    attrs: list[dict[str, Any]],
    overlapping_pairs: set[tuple[int, int]],
) -> list[dict[str, Any]]:
    if not attrs:
        return []
    sample_keys = list(attrs[0].keys())
    key_fields = [k for k in sample_keys if k.lower() in _KEY_FIELD_CANDIDATES]
    if not key_fields:
        return []
    # 只取最像唯一键的字段（优先 code/adcode/id，其次 name）
    priority = {name: idx for idx, name in enumerate(_KEY_FIELD_CANDIDATES)}
    key_fields.sort(key=lambda k: priority.get(k.lower(), 99))

    groups_out: list[dict[str, Any]] = []
    seen_field_pairs: set[tuple[str, str]] = set()
    for kf in key_fields[:2]:
        by_val: dict[str, list[int]] = collections.defaultdict(list)
        for idx, row in enumerate(attrs):
            val = row.get(kf)
            if val is None:
                continue
            s = str(val).strip()
            if s:
                by_val[s].append(idx)
        # 若该字段几乎全相同（例如 province 列），不是主键字段
        if len(by_val) < max(2, int(len(attrs) * 0.5)):
            continue
        for val, idxs in sorted(by_val.items()):
            if len(idxs) < 2:
                continue
            has_overlap = any(
                (min(a, b), max(a, b)) in overlapping_pairs
                for ii, a in enumerate(idxs)
                for b in idxs[ii + 1 :]
            )
            if has_overlap and (kf, val) not in seen_field_pairs:
                seen_field_pairs.add((kf, val))
                groups_out.append({"key_field": kf, "key": val, "count": len(idxs), "indices": idxs[:6]})
        if groups_out:
            break
    return groups_out


def extract_vector_metadata(path: str | Path, *, include_centroids: bool = True) -> dict[str, Any]:
    """轻量读取矢量文件的 CRS、bbox、要素数、字段名与按 name/code 索引的要素质心（<30ms）。"""
    p = Path(path)
    suffix = p.suffix.lower()
    if suffix == ".shp":
        from ..engine.cheap_facts import read_dbf_stats, read_prj_crs, read_shp_geometry_summary
        from ..report.shapefile_view import _open_pair, read_attributes, read_geometries, record_count

        crs_name, wkid = read_prj_crs(p)
        geom_sum = read_shp_geometry_summary(p) or {}
        dbf = read_dbf_stats(p) or {}
        bbox = geom_sum.get("bbox")
        geom_type = str(geom_sum.get("geom_type") or "")
        count = int(geom_sum.get("feature_count") or dbf.get("feature_count") or 0)
        centroids_by_name: dict[str, tuple[float, float]] = {}
        extremal_pts: list[tuple[float, float]] = []
        if include_centroids:
            try:
                fields = dbf.get("fields") or []
                name_field = next(
                    (f for f in fields if f.lower() in ("name", "county", "code", "adcode", "名称")),
                    None,
                )
                if 0 < count <= 5000:
                    with _open_pair(p) as (_shp, shx):
                        total = record_count(_shp, shx)
                    ids = list(range(min(total, 5000)))
                    attrs = read_attributes(p, ids, [name_field]) or [] if name_field else [{} for _ in ids]
                    geoms = read_geometries(p, ids)
                    pt_minx = pt_maxx = pt_miny = pt_maxy = None
                    for attr, g in zip(attrs, geoms):
                        key = str(attr.get(name_field) or "").strip() if name_field else ""
                        if "rings" in g and g["rings"]:
                            best = max(g["rings"], key=lambda r: abs(_ring_signed_area(r)))
                            if key:
                                centroids_by_name[key] = _ring_centroid(best)
                            for pt in best[:: max(1, len(best) // 16)]:
                                px, py = float(pt[0]), float(pt[1])
                                if pt_minx is None or px < pt_minx[0]:
                                    pt_minx = (px, py)
                                if pt_maxx is None or px > pt_maxx[0]:
                                    pt_maxx = (px, py)
                                if pt_miny is None or py < pt_miny[1]:
                                    pt_miny = (px, py)
                                if pt_maxy is None or py > pt_maxy[1]:
                                    pt_maxy = (px, py)
                        elif "x" in g and "y" in g:
                            px, py = float(g["x"]), float(g["y"])
                            if key:
                                centroids_by_name[key] = (px, py)
                    extremal_pts = [pt for pt in (pt_minx, pt_maxx, pt_miny, pt_maxy) if pt is not None]
            except Exception:
                pass
        return {
            "declared_wkid": wkid if wkid and wkid > 0 else None,
            "declared_name": crs_name,
            "coord_bbox": bbox,
            "geom_type": geom_type,
            "feature_count": count,
            "fields": dbf.get("fields") or [],
            "centroids_by_name": centroids_by_name,
            "extremal_points": extremal_pts,
        }

    if suffix in {".geojson", ".json"}:
        from ..review.facts import _crs_from_text, _polygon_parts

        try:
            raw = json.loads(p.read_text(encoding="utf-8-sig"))
        except Exception:
            return {"declared_wkid": None, "declared_name": "", "coord_bbox": None, "geom_type": "", "feature_count": 0, "fields": [], "centroids_by_name": {}}
        features = raw.get("features") if isinstance(raw, dict) else []
        if not isinstance(features, list):
            features = []
        crs = _crs_from_text(json.dumps(raw.get("crs") or ""))
        xmin = ymin = float("inf")
        xmax = ymax = float("-inf")
        geom_types: set[str] = set()
        fields: set[str] = set()
        centroids: dict[str, tuple[float, float]] = {}
        for feat in features:
            if not isinstance(feat, Mapping):
                continue
            props = feat.get("properties") or {}
            if isinstance(props, Mapping):
                fields.update(str(k) for k in props.keys())
            geom = feat.get("geometry") or {}
            if not isinstance(geom, Mapping):
                continue
            gtype = str(geom.get("type") or "")
            if gtype:
                geom_types.add(gtype)
            outers, _ = _polygon_parts(geom)
            if outers:
                bb = _bbox_of_rings(outers)
                if bb:
                    xmin, ymin = min(xmin, bb[0]), min(ymin, bb[1])
                    xmax, ymax = max(xmax, bb[2]), max(ymax, bb[3])
                if isinstance(props, Mapping):
                    nk = next((k for k in props if str(k).lower() in ("name", "county", "code", "adcode", "名称")), None)
                    if nk and props.get(nk):
                        best = max(outers, key=lambda r: abs(_ring_signed_area(r)))
                        centroids[str(props[nk]).strip()] = _ring_centroid(best)
            elif gtype == "Point":
                coords = geom.get("coordinates") or []
                if len(coords) >= 2:
                    x, y = float(coords[0]), float(coords[1])
                    xmin, ymin = min(xmin, x), min(ymin, y)
                    xmax, ymax = max(xmax, x), max(ymax, y)
        bbox = [xmin, ymin, xmax, ymax] if math.isfinite(xmin) else None
        gtype_main = "Polygon" if any("Polygon" in g for g in geom_types) else (next(iter(geom_types), ""))
        return {
            "declared_wkid": crs.get("wkid"),
            "declared_name": str(crs.get("name") or ""),
            "coord_bbox": bbox,
            "geom_type": gtype_main,
            "feature_count": len(features),
            "fields": sorted(fields),
            "centroids_by_name": centroids,
        }

    # .gpkg 兜底（借 ingest/formats.py）
    try:
        from ..ingest.formats import describe_vector

        desc = describe_vector(p)
        item = desc[0] if isinstance(desc, list) and desc else (desc if isinstance(desc, dict) else {})
        return {
            "declared_wkid": item.get("wkid"),
            "declared_name": str(item.get("crs_name") or ""),
            "coord_bbox": item.get("extent"),
            "geom_type": str(item.get("geom_type") or ""),
            "feature_count": int(item.get("feature_count") or 0),
            "fields": [f.get("name", "") for f in (item.get("fields") or []) if isinstance(f, dict)],
            "centroids_by_name": {},
        }
    except Exception:
        return {"declared_wkid": None, "declared_name": "", "coord_bbox": None, "geom_type": "", "feature_count": 0, "fields": [], "centroids_by_name": {}}


#: 在 fast_python 子进程中运行的全量 STRtree 拓扑扫描脚本（零 geopandas 导入，纯 pyogrio.raw + shapely + pyproj，<0.8s）。
_FAST_TOPO_SCRIPT = r'''
import collections, json, sys, time
from pathlib import Path
import numpy as np
import pyogrio.raw as _raw
import shapely
from shapely.strtree import STRtree

path = Path(sys.argv[1])
effective_epsg = int(sys.argv[2]) if sys.argv[2] != "None" else None
is_geo = sys.argv[3] == "1"
max_seconds = float(sys.argv[4])
started = time.monotonic()

key_cands = ("code", "adcode", "xzqdm", "id", "fid", "county_id", "city_id", "name", "county", "名称", "代码")
meta, _fids, wkb_arr, fields_arr = _raw.read(path)
raw_fields = meta.get("fields")
field_names = list(raw_fields) if raw_fields is not None else []
n = len(wkb_arr)
key_indices = [(idx, name) for idx, name in enumerate(field_names) if name.lower() in key_cands]
attrs = []
if key_indices:
    for row_i in range(n):
        attrs.append({
            name: (None if fields_arr[idx][row_i] is None else str(fields_arr[idx][row_i]).strip())
            for idx, name in key_indices
        })

geoms_raw = shapely.from_wkb(wkb_arr)
poly_indices = []
poly_geoms = []
multipart = 0
invalid = 0
for idx, g in enumerate(geoms_raw):
    if g is None or g.is_empty:
        continue
    gt = g.geom_type
    if gt in ("MultiPolygon", "MultiLineString", "MultiPoint"):
        multipart += 1
    if not g.is_valid:
        invalid += 1
    if gt in ("Polygon", "MultiPolygon"):
        poly_indices.append(idx)
        poly_geoms.append(g)

if not poly_geoms:
    print(json.dumps({
        "feature_count": n, "invalid_geom_count": invalid, "self_intersection_count": invalid,
        "overlap_pair_count": 0, "overlap_area_m2": 0.0, "overlap_ratio": 0.0,
        "duplicate_key_overlap_groups": [], "multipart_count": multipart,
        "sum_feature_area_m2": 0.0, "unioned_net_area_m2": None,
        "duplicate_geom_overlap_area_m2": 0.0, "truncated": False,
    }))
    sys.exit(0)

# 若原始几何是地理坐标（度），用 pyproj.Transformer 向量化投影到 EPSG:6933（全球等积，无需导入 geopandas！）
if is_geo:
    from pyproj import Transformer
    tf = Transformer.from_crs(effective_epsg or 4326, 6933, always_xy=True)
    def _proj_geom(g):
        coords = shapely.get_coordinates(g)
        xs, ys = tf.transform(coords[:, 0], coords[:, 1])
        return shapely.set_coordinates(g, np.column_stack((xs, ys)))
    geoms = [_proj_geom(g) for g in poly_geoms]
else:
    geoms = poly_geoms

areas = [float(g.area) for g in geoms]
sum_area = float(sum(areas))
wkb_hashes = [wkb_arr[idx] for idx in poly_indices]
tree = STRtree(geoms)
ii, jj = tree.query(geoms, predicate="intersects")

ov_area = 0.0
dup_ov_area = 0.0
ov_pairs = 0
ov_pair_set = set()
truncated = False
for i, j in zip(ii, jj):
    i, j = int(i), int(j)
    if i >= j:
        continue
    if time.monotonic() - started > max_seconds:
        truncated = True
        break
    if wkb_hashes[i] == wkb_hashes[j]:
        a = areas[i]
        if a > 1e-6:
            ov_area += a
            dup_ov_area += a
            ov_pairs += 1
            ov_pair_set.add((poly_indices[i], poly_indices[j]))
        continue
    a_g, b_g = geoms[i], geoms[j]
    try:
        if not shapely.relate_pattern(a_g, b_g, "2********"):
            continue
        inter = a_g.intersection(b_g)
        ia = float(inter.area) if (inter is not None and not inter.is_empty) else 0.0
    except Exception:
        ia = 0.0
    if ia > 1e-6:
        ov_area += ia
        ov_pairs += 1
        ov_pair_set.add((poly_indices[i], poly_indices[j]))

net_area = max(0.0, sum_area - ov_area)
dup_groups = []
if attrs and ov_pair_set:
    priority = {name: idx for idx, name in enumerate(key_cands)}
    ordered_cols = sorted([name for _, name in key_indices], key=lambda c: priority.get(c.lower(), 99))
    for kf in ordered_cols[:2]:
        by_val = collections.defaultdict(list)
        for idx, row in enumerate(attrs):
            val = row.get(kf)
            if val:
                by_val[val].append(idx)
        if len(by_val) < max(2, int(len(attrs) * 0.5)):
            continue
        for val, idxs in sorted(by_val.items()):
            if len(idxs) < 2:
                continue
            if any((min(a, b), max(a, b)) in ov_pair_set for ii2, a in enumerate(idxs) for b in idxs[ii2 + 1:]):
                dup_groups.append({"key_field": kf, "key": val, "count": len(idxs), "indices": idxs[:6]})
        if dup_groups:
            break

ratio = ov_area / max(sum_area, 1e-9) if sum_area > 0 else 0.0
print(json.dumps({
    "feature_count": n,
    "invalid_geom_count": invalid,
    "self_intersection_count": invalid,
    "overlap_pair_count": ov_pairs,
    "overlap_area_m2": round(ov_area, 4),
    "overlap_ratio": round(ratio, 6),
    "duplicate_key_overlap_groups": dup_groups,
    "multipart_count": multipart,
    "sum_feature_area_m2": round(sum_area, 4),
    "unioned_net_area_m2": round(net_area, 4),
    "duplicate_geom_overlap_area_m2": round(dup_ov_area, 4),
    "truncated": truncated,
}, ensure_ascii=False))
'''


def _scan_with_inprocess_shapely(
    path: Path,
    *,
    effective_epsg: int | None,
    is_geo: bool,
    max_seconds: float,
) -> TopologyForensics | None:
    """Tier 1: 当前解释器直接有 shapely（+ GeoJSON 或 pyogrio）时进程内执行。"""
    try:
        import shapely
        from shapely.geometry import Polygon, MultiPolygon, shape as _shape
        from shapely.ops import unary_union
        from shapely.strtree import STRtree
    except Exception:
        return None

    started = time.monotonic()
    suffix = path.suffix.lower()
    attrs: list[dict[str, Any]] = []
    poly_indices: list[int] = []
    poly_geoms: list[Any] = []
    total_count = 0
    multipart = 0
    invalid = 0

    if suffix in {".geojson", ".json"}:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
        features = data.get("features") if isinstance(data, dict) else []
        if not isinstance(features, list):
            return None
        total_count = len(features)
        for idx, feat in enumerate(features):
            if not isinstance(feat, Mapping):
                continue
            attrs.append(dict(feat.get("properties") or {}) if isinstance(feat.get("properties"), Mapping) else {})
            geom_raw = feat.get("geometry")
            if not isinstance(geom_raw, Mapping):
                continue
            try:
                g = _shape(geom_raw)
            except Exception:
                continue
            if g.is_empty:
                continue
            if g.geom_type.startswith("Multi"):
                multipart += 1
            if not g.is_valid:
                invalid += 1
            if g.geom_type in ("Polygon", "MultiPolygon"):
                poly_indices.append(idx)
                poly_geoms.append(g)
    else:
        try:
            import pyogrio

            gdf = pyogrio.read_dataframe(path)
            total_count = len(gdf)
            key_cols = [c for c in gdf.columns if c != "geometry" and c.lower() in _KEY_FIELD_CANDIDATES]
            if key_cols:
                for _, row in gdf[key_cols].iterrows():
                    attrs.append({c: (None if row[c] is None else str(row[c]).strip()) for c in key_cols})
            for idx, g in enumerate(gdf.geometry.values):
                if g is None or g.is_empty:
                    continue
                if g.geom_type.startswith("Multi"):
                    multipart += 1
                if not g.is_valid:
                    invalid += 1
                if g.geom_type in ("Polygon", "MultiPolygon"):
                    poly_indices.append(idx)
                    poly_geoms.append(g)
        except Exception:
            if suffix != ".shp":
                return None
            # 纯 Python 读 .shp 再转 shapely
            from ..report.shapefile_view import _open_pair, read_attributes, read_geometries, record_count
            from ..engine.cheap_facts import read_dbf_stats

            with _open_pair(path) as (_shp, shx):
                total_count = record_count(_shp, shx)
            ids = list(range(total_count))
            geoms_esri = read_geometries(path, ids)
            dbf = read_dbf_stats(path) or {}
            key_cols = [c for c in (dbf.get("fields") or []) if c.lower() in _KEY_FIELD_CANDIDATES]
            attrs = read_attributes(path, ids, key_cols) or [] if key_cols else []
            for idx, g_dict in enumerate(geoms_esri):
                rings = g_dict.get("rings")
                if not rings:
                    continue
                if len(rings) > 1:
                    # 简单构造 Polygon(外环, 内环) 或 MultiPolygon
                    outers = [r for r in rings if _ring_signed_area(r) <= 0] or [rings[0]]
                    holes = [r for r in rings if r not in outers]
                    if len(outers) > 1:
                        multipart += 1
                        g = MultiPolygon([Polygon(r) for r in outers])
                    else:
                        g = Polygon(outers[0], holes)
                else:
                    g = Polygon(rings[0])
                if not g.is_valid:
                    invalid += 1
                poly_indices.append(idx)
                poly_geoms.append(g)

    if not poly_geoms:
        return TopologyForensics(
            feature_count=total_count,
            invalid_geom_count=invalid,
            self_intersection_count=invalid,
            overlap_pair_count=0,
            overlap_area_m2=0.0,
            overlap_ratio=0.0,
            duplicate_key_overlap_groups=[],
            multipart_count=multipart,
            sum_feature_area_m2=0.0,
            unioned_net_area_m2=None,
        )

    if is_geo:
        try:
            from pyproj import Transformer
            from shapely.ops import transform as _shp_transform

            tf = Transformer.from_crs(effective_epsg or 4326, 6933, always_xy=True)
            geoms = [_shp_transform(tf.transform, g) for g in poly_geoms]
        except Exception:
            geoms = poly_geoms
    else:
        geoms = poly_geoms

    sum_area = float(sum(float(g.area) for g in geoms))
    wkb_hashes = [g.wkb for g in geoms]
    tree = STRtree(geoms)
    ii, jj = tree.query(geoms, predicate="intersects")

    ov_area = 0.0
    dup_ov_area = 0.0
    ov_pairs = 0
    ov_pair_set: set[tuple[int, int]] = set()
    truncated = False
    for i, j in zip(ii, jj):
        i, j = int(i), int(j)
        if i >= j:
            continue
        if time.monotonic() - started > max_seconds:
            truncated = True
            break
        if wkb_hashes[i] == wkb_hashes[j]:
            a = float(geoms[i].area)
            if a > 1e-6:
                ov_area += a
                dup_ov_area += a
                ov_pairs += 1
                ov_pair_set.add((poly_indices[i], poly_indices[j]))
            continue
        try:
            if not shapely.relate_pattern(geoms[i], geoms[j], "2********"):
                continue
            inter = geoms[i].intersection(geoms[j])
            ia = float(inter.area) if (inter is not None and not inter.is_empty) else 0.0
        except Exception:
            ia = 0.0
        if ia > 1e-6:
            ov_area += ia
            ov_pairs += 1
            ov_pair_set.add((poly_indices[i], poly_indices[j]))

    net_area = max(0.0, sum_area - ov_area)
    if not truncated and len(geoms) <= 1500 and ov_pairs > 0 and (time.monotonic() - started) < max_seconds * 0.45:
        try:
            involved = {idx for pair in ov_pair_set for idx in pair}
            idx_to_pos = {orig: pos for pos, orig in enumerate(poly_indices)}
            inv_geoms = [geoms[idx_to_pos[k]] for k in involved if k in idx_to_pos]
            if inv_geoms:
                inv_sum = sum(float(g.area) for g in inv_geoms)
                inv_union = float(unary_union(inv_geoms).area)
                net_area = max(0.0, sum_area - max(0.0, inv_sum - inv_union))
        except Exception:
            pass

    dup_groups = _detect_duplicate_key_groups(attrs, ov_pair_set)
    ratio = ov_area / max(sum_area, 1e-9) if sum_area > 0 else 0.0
    return TopologyForensics(
        feature_count=total_count,
        invalid_geom_count=invalid,
        self_intersection_count=invalid,
        overlap_pair_count=ov_pairs,
        overlap_area_m2=round(ov_area, 4),
        overlap_ratio=round(ratio, 6),
        duplicate_key_overlap_groups=dup_groups,
        multipart_count=multipart,
        sum_feature_area_m2=round(sum_area, 4),
        unioned_net_area_m2=round(net_area, 4),
        duplicate_geom_overlap_area_m2=round(dup_ov_area, 4),
        truncated=truncated,
    )


def _scan_with_fast_python_subprocess(
    path: Path,
    *,
    effective_epsg: int | None,
    is_geo: bool,
    max_seconds: float,
) -> TopologyForensics | None:
    """Tier 2: 通过 FastGeo Python 跑一次轻量 STRtree（用于当前 .venv 缺 shapely 时）。"""
    fast_py, _io_engine = _cached_fast_python()
    if not fast_py:
        return None
    try:
        proc = subprocess.run(
            [
                fast_py,
                "-c",
                _FAST_TOPO_SCRIPT,
                str(path),
                str(effective_epsg) if effective_epsg is not None else "None",
                "1" if is_geo else "0",
                str(max(0.5, float(max_seconds))),
            ],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=max(2.0, float(max_seconds) + 3.0),
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0,
        )
    except Exception:
        return None
    if proc.returncode != 0 or not proc.stdout.strip():
        return None
    try:
        payload = json.loads(proc.stdout.strip().splitlines()[-1])
        return TopologyForensics.from_dict(payload)
    except Exception:
        return None


def _gpkg_blob_to_wkb(blob: bytes | memoryview | bytearray) -> bytes | None:
    """剥离 GeoPackage Standard Binary Geometry 头（GPB）返回标准 WKB；空几何或损坏返回 None。"""
    raw = bytes(blob)
    if len(raw) < 8:
        return None
    if raw[:2] != b"GP":
        return raw if len(raw) >= 5 else None
    flags = raw[3]
    if flags & 0x10:  # empty geometry
        return None
    env_code = (flags >> 1) & 0x07
    env_sizes = {0: 0, 1: 32, 2: 48, 3: 48, 4: 64}
    env_len = env_sizes.get(env_code)
    if env_len is None:
        return None
    offset = 8 + env_len
    if offset >= len(raw):
        return None
    return raw[offset:]


def _scan_pure_python_fallback(
    path: Path,
    *,
    effective_epsg: int | None,
    is_geo: bool,
    max_seconds: float,
) -> TopologyForensics:
    """Tier 3: 纯 Python 兜底（精确捕获重复几何重叠、重码重叠、轴对齐矩形重叠与自相交）。"""
    from ..review.facts import _polygon_parts, _ring_self_intersects

    started = time.monotonic()
    suffix = path.suffix.lower()
    rings_list: list[list[list[list[float]]]] = []
    boxes: list[list[float]] = []
    areas: list[float] = []
    buckets: list[tuple[Any, ...]] = []
    poly_indices: list[int] = []
    attrs: list[dict[str, Any]] = []
    total_count = 0
    multipart = 0
    self_inter = 0

    if suffix == ".shp":
        from ..engine.cheap_facts import read_dbf_stats
        from ..report.shapefile_view import _open_pair, read_attributes, read_geometries, record_count

        with _open_pair(path) as (_shp, shx):
            total_count = record_count(_shp, shx)
        ids = list(range(total_count))
        geoms_esri = read_geometries(path, ids)
        dbf = read_dbf_stats(path) or {}
        key_cols = [c for c in (dbf.get("fields") or []) if c.lower() in _KEY_FIELD_CANDIDATES]
        attrs = read_attributes(path, ids, key_cols) or [] if key_cols else []
        for idx, g in enumerate(geoms_esri):
            rings = g.get("rings")
            if not rings:
                continue
            if len(rings) > 1:
                outers = [r for r in rings if _ring_signed_area(r) <= 0]
                if len(outers) > 1:
                    multipart += 1
            if (time.monotonic() - started) < max_seconds * 0.25 and any(
                len(r) <= 250 and _ring_self_intersects(r) for r in rings
            ):
                self_inter += 1
            bb = _bbox_of_rings(rings)
            if bb is None:
                continue
            if is_geo:
                area_m2 = _polygon_area_geodesic_m2(rings)
            else:
                area_m2 = abs(sum(_ring_signed_area(r) for r in rings))
            poly_indices.append(idx)
            rings_list.append(rings)
            boxes.append(bb)
            areas.append(area_m2)
            buckets.append(_fast_geom_bucket(rings, bb, area_m2))
    elif suffix in {".geojson", ".json"}:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
        features = data.get("features") if isinstance(data, dict) else []
        if not isinstance(features, list):
            features = []
        total_count = len(features)
        for idx, feat in enumerate(features):
            if not isinstance(feat, Mapping):
                continue
            props = feat.get("properties")
            attrs.append(dict(props) if isinstance(props, Mapping) else {})
            geom = feat.get("geometry")
            if not isinstance(geom, Mapping):
                continue
            gtype = str(geom.get("type") or "")
            if gtype.startswith("Multi"):
                multipart += 1
            outers, holes = _polygon_parts(geom)
            if not outers:
                continue
            all_rings = outers + holes
            if (time.monotonic() - started) < max_seconds * 0.25 and any(
                len(r) <= 250 and _ring_self_intersects(r) for r in all_rings
            ):
                self_inter += 1
            bb = _bbox_of_rings(outers)
            if bb is None:
                continue
            if is_geo:
                area_m2 = _polygon_area_geodesic_m2(outers) - _polygon_area_geodesic_m2(holes)
            else:
                area_m2 = sum(abs(_ring_signed_area(r)) for r in outers) - sum(abs(_ring_signed_area(r)) for r in holes)
            poly_indices.append(idx)
            rings_list.append(outers)
            boxes.append(bb)
            areas.append(max(0.0, area_m2))
            buckets.append(_fast_geom_bucket(all_rings, bb, max(0.0, area_m2)))
    elif suffix == ".gpkg":
        from ..report.filegdb_view import esri_geometry_from_wkb

        conn: sqlite3.Connection | None = None
        try:
            try:
                conn = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
            except sqlite3.Error:
                conn = sqlite3.connect(str(path))
            row_meta = conn.execute(
                """
                SELECT c.table_name, g.column_name
                FROM gpkg_contents c
                LEFT JOIN gpkg_geometry_columns g ON c.table_name = g.table_name
                WHERE c.data_type = 'features'
                ORDER BY c.table_name
                LIMIT 1
                """
            ).fetchone()
            if row_meta and row_meta[0] and row_meta[1]:
                table_name = str(row_meta[0])
                geom_col = str(row_meta[1])
                q_table = '"' + table_name.replace('"', '""') + '"'
                q_geom = '"' + geom_col.replace('"', '""') + '"'
                col_rows = conn.execute(f"PRAGMA table_info({q_table})").fetchall()
                key_cols = [
                    str(c[1])
                    for c in col_rows
                    if str(c[1]).lower() in _KEY_FIELD_CANDIDATES and str(c[1]) != geom_col
                ]
                select_cols = [q_geom] + ['"' + k.replace('"', '""') + '"' for k in key_cols]
                cursor = conn.execute(f"SELECT {', '.join(select_cols)} FROM {q_table}")
                for idx, db_row in enumerate(cursor):
                    total_count += 1
                    attrs.append({k: db_row[pos + 1] for pos, k in enumerate(key_cols)} if key_cols else {})
                    blob = db_row[0]
                    if not isinstance(blob, (bytes, bytearray, memoryview)):
                        continue
                    wkb = _gpkg_blob_to_wkb(blob)
                    if not wkb:
                        continue
                    try:
                        g = esri_geometry_from_wkb(wkb)
                    except Exception:
                        continue
                    rings = g.get("rings")
                    if not rings:
                        continue
                    if len(rings) > 1:
                        outers = [r for r in rings if _ring_signed_area(r) <= 0]
                        if len(outers) > 1:
                            multipart += 1
                    if (time.monotonic() - started) < max_seconds * 0.25 and any(
                        len(r) <= 250 and _ring_self_intersects(r) for r in rings
                    ):
                        self_inter += 1
                    bb = _bbox_of_rings(rings)
                    if bb is None:
                        continue
                    if is_geo:
                        area_m2 = _polygon_area_geodesic_m2(rings)
                    else:
                        area_m2 = abs(sum(_ring_signed_area(r) for r in rings))
                    poly_indices.append(idx)
                    rings_list.append(rings)
                    boxes.append(bb)
                    areas.append(area_m2)
                    buckets.append(_fast_geom_bucket(rings, bb, area_m2))
        except Exception:
            pass
        finally:
            if conn is not None:
                conn.close()

    sum_area = float(sum(areas))
    candidates = _bbox_overlap_pairs(boxes)
    ov_area = 0.0
    dup_ov_area = 0.0
    ov_pairs = 0
    ov_pair_set: set[tuple[int, int]] = set()
    truncated = False

    # 计算地理度²→m²的局部换算系数（仅用于轴对齐矩形纯 Python 回退）
    deg2_to_m2 = 1.0
    if is_geo and boxes:
        mean_lat = sum(0.5 * (b[1] + b[3]) for b in boxes) / len(boxes)
        deg2_to_m2 = (111320.0 * max(0.01, math.cos(math.radians(mean_lat)))) * 110574.0

    # 先 O(N) 预分桶 + 精确哈希秒杀全部重复几何重叠（不依赖 max_seconds 截断，385 县 <5ms！）
    by_bucket: dict[tuple[Any, ...], list[int]] = collections.defaultdict(list)
    for pos, bk in enumerate(buckets):
        by_bucket[bk].append(pos)
    for idxs in by_bucket.values():
        if len(idxs) < 2:
            continue
        exact_by_hash: dict[str, list[int]] = collections.defaultdict(list)
        for pos in idxs:
            exact_by_hash[_canonical_rings_hash(rings_list[pos])].append(pos)
        for same in exact_by_hash.values():
            if len(same) < 2:
                continue
            for k1 in range(len(same)):
                for k2 in range(k1 + 1, len(same)):
                    i, j = same[k1], same[k2]
                    a = areas[i]
                    if a > 1e-6:
                        ov_area += a
                        dup_ov_area += a
                        ov_pairs += 1
                        ov_pair_set.add((min(poly_indices[i], poly_indices[j]), max(poly_indices[i], poly_indices[j])))

    for i, j in candidates:
        if (min(poly_indices[i], poly_indices[j]), max(poly_indices[i], poly_indices[j])) in ov_pair_set:
            continue
        if time.monotonic() - started > max_seconds:
            truncated = True
            break
        r_a = rings_list[i][0]
        r_b = rings_list[j][0]
        if _is_axis_rect(r_a) and _is_axis_rect(r_b):
            inter_native = _rect_intersection_area(boxes[i], boxes[j])
            ia = inter_native * (deg2_to_m2 if is_geo else 1.0)
            if ia > 1e-6:
                ov_area += ia
                ov_pairs += 1
                ov_pair_set.add((min(poly_indices[i], poly_indices[j]), max(poly_indices[i], poly_indices[j])))

    dup_groups = _detect_duplicate_key_groups(attrs, ov_pair_set)
    ratio = ov_area / max(sum_area, 1e-9) if sum_area > 0 else 0.0
    net_area = max(0.0, sum_area - ov_area) if sum_area > 0 else None
    return TopologyForensics(
        feature_count=total_count,
        invalid_geom_count=self_inter,
        self_intersection_count=self_inter,
        overlap_pair_count=ov_pairs,
        overlap_area_m2=round(ov_area, 4),
        overlap_ratio=round(ratio, 6),
        duplicate_key_overlap_groups=dup_groups,
        multipart_count=multipart,
        sum_feature_area_m2=round(sum_area, 4),
        unioned_net_area_m2=round(net_area, 4) if net_area is not None else None,
        duplicate_geom_overlap_area_m2=round(dup_ov_area, 4),
        truncated=truncated,
    )


def scan_vector_topology(
    path: str | Path,
    *,
    effective_epsg: int | None = None,
    declared_name: str = "",
    coord_bbox: Sequence[float] | None = None,
    max_seconds: float = 5.0,
    allow_fast_python: bool = True,
) -> TopologyForensics:
    """全量矢量拓扑扫描（自动择优：进程内 shapely → FastGeo Python → 纯 Python 兜底）。"""
    p = Path(path)
    is_geo = is_wkid_geographic(effective_epsg, declared_name)
    if is_geo is None and coord_bbox and len(coord_bbox) >= 4:
        is_geo = (
            -180.5 <= float(coord_bbox[0]) <= 180.5
            and -180.5 <= float(coord_bbox[2]) <= 180.5
            and -90.5 <= float(coord_bbox[1]) <= 90.5
            and -90.5 <= float(coord_bbox[3]) <= 90.5
        )
    # 即使声明为地理坐标系，只要实际坐标是米制（如 A1 谎报 4326），面积必须按米算而不是按度算！
    if is_geo and coord_bbox and len(coord_bbox) >= 4:
        if max(abs(float(coord_bbox[0])), abs(float(coord_bbox[2]))) > 180.5 or max(abs(float(coord_bbox[1])), abs(float(coord_bbox[3]))) > 90.5:
            is_geo = False

    res = _scan_with_inprocess_shapely(
        p, effective_epsg=effective_epsg, is_geo=bool(is_geo), max_seconds=max_seconds
    )
    if res is not None:
        return res

    if allow_fast_python and p.suffix.lower() in {".shp", ".gpkg", ".geojson", ".json"}:
        res = _scan_with_fast_python_subprocess(
            p, effective_epsg=effective_epsg, is_geo=bool(is_geo), max_seconds=max_seconds
        )
        if res is not None:
            return res

    return _scan_pure_python_fallback(
        p, effective_epsg=effective_epsg, is_geo=bool(is_geo), max_seconds=max_seconds
    )


__all__ = ["extract_vector_metadata", "scan_vector_topology"]
