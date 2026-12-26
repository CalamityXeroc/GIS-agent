# -*- coding: utf-8 -*-
"""出版级无头 Python 制图渲染后端（模块 D，彻底解除对 ``.aprx`` / ``arcpy`` 依赖）。

严格消费与 :mod:`gis_cli.cartography.apply` 相同的统一 ``LayoutSpec``：
- 支持 300 DPI PNG / PDF / SVG 导出；
- 自动选择并校验真正包含中文字形的字体（避免方框 tofu），写入 ``spec["typography"]``；
- 支持 ``cartopy`` 圆锥/等积投影经纬网（Graticule），缺失或离线时平滑回退纯 ``matplotlib + pyproj`` 经纬网；
- 基于 ``pyproj.Proj.get_factors(lon, lat).meridian_convergence`` 按中心子午线收敛角 γ 自动偏转指北针；
- 黑白交替整数刻度比例尺（地理坐标系自动禁用或转经纬网模式，杜绝 H6 违规）；
- 多部件面强制仅在最大面积子部件标注 1 次，结合 ``adjustText``（缺失时回退内置确定性避让求解器）并回传 ``labels.rendered_boxes`` 供 H3 校验；
- 多期小倍数图（同 ``series_id``）强制全局统一并锁定唯一 ``renderer.applied_bounds``；
- 内置智能分级（Fisher-Jenks / Head-Tail Breaks / Diverging Zero-Centered）与 ColorBrewer 色盲安全配色（ΔE00 ≥ 15）。
"""

from __future__ import annotations

import copy
import hashlib
import json
import logging
import math
import os
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from . import color_metrics
from . import design as design_mod
from . import facts as facts_mod
from .profiles import load_profile

logger = logging.getLogger(__name__)

#: 中文字体首选顺序（覆盖 Windows / Linux / macOS 常见出版字体）
_CJK_FONT_CANDIDATES: tuple[str, ...] = (
    "Microsoft YaHei",
    "SimHei",
    "SimSun",
    "NSimSun",
    "FangSong",
    "KaiTi",
    "Noto Sans CJK SC",
    "Noto Serif CJK SC",
    "Source Han Sans SC",
    "Source Han Serif SC",
    "WenQuanYi Micro Hei",
    "WenQuanYi Zen Hei",
    "PingFang SC",
    "STHeiti",
    "STSong",
)

#: 常见中文字体文件名兜底（matplotlib 字体缓存未命中时直接扫描系统字体目录）
_CJK_FONT_FILES: tuple[str, ...] = (
    "msyh.ttc",
    "msyh.ttf",
    "simhei.ttf",
    "simsun.ttc",
    "simsun.ttf",
    "simkai.ttf",
    "simfang.ttf",
    "NotoSansCJK-Regular.ttc",
    "NotoSansSC-Regular.otf",
    "wqy-microhei.ttc",
)

_CJK_PROBE_TEXT = "国土地类界线"


# ------------------------------------------------------------------ 字体保障

def _font_supports_cjk(font_path: str | Path, probe: str = _CJK_PROBE_TEXT) -> bool:
    """检查字体文件是否真实包含全部中文探针字符（glyph index != 0，零 tofu）。"""
    path = Path(font_path)
    if not path.is_file():
        return False
    try:
        from matplotlib.ft2font import FT2Font  # type: ignore

        font = FT2Font(str(path))
        charmap = font.get_charmap()
        return all(ord(ch) in charmap and int(charmap[ord(ch)]) != 0 for ch in probe)
    except Exception:
        return False


def select_cjk_font(preferred: str = "") -> dict[str, Any]:
    """查找并配置支持中文无方框的字体，返回 ``{"family", "path", "cjk_verified"}``。

    当 ``preferred`` 为默认 ``"宋体"`` / ``"SimSun"`` 时，若系统存在支持真粗体的现代无衬线中文字体
    （如 ``Microsoft YaHei`` / ``Noto Sans CJK SC`` / ``Source Han Sans SC`` / ``SimHei``），
    优先选用后者以消除 Windows 上 SimSun 缺失 bold 字形导致的告警与全角括号间距异常；
    显式指定非宋体字体（如 ``KaiTi`` / ``FangSong``）仍予以尊重。
    """
    import matplotlib  # type: ignore
    from matplotlib import font_manager  # type: ignore

    pref_raw = str(preferred or "").strip()
    pref_map = {
        "宋体": "SimSun",
        "黑体": "SimHei",
        "微软雅黑": "Microsoft YaHei",
        "仿宋": "FangSong",
        "楷体": "KaiTi",
    }
    mapped = pref_map.get(pref_raw, pref_raw) if pref_raw else ""
    is_default_song = (not pref_raw) or (mapped.lower() in ("simsun", "nsimsun"))

    # 1) 索引 matplotlib 已注册字体，并识别具备真粗体（weight >= 600）的字体族
    by_name: dict[str, str] = {}
    bold_families: set[str] = set()
    for entry in font_manager.fontManager.ttflist:
        fam = str(getattr(entry, "name", "") or "")
        fpath = str(getattr(entry, "fname", "") or "")
        if not (fam and fpath):
            continue
        if fam not in by_name:
            by_name[fam] = fpath
        weight_raw = getattr(entry, "weight", 400)
        is_bold = False
        if isinstance(weight_raw, (int, float)):
            is_bold = float(weight_raw) >= 600.0
        elif isinstance(weight_raw, str):
            wlow = weight_raw.strip().lower()
            is_bold = wlow in ("bold", "semibold", "demibold", "heavy", "black") or (wlow.isdigit() and int(wlow) >= 600)
        if is_bold:
            bold_families.add(fam)

    modern_sans = (
        "Microsoft YaHei",
        "Noto Sans CJK SC",
        "Source Han Sans SC",
        "Source Han Sans CN",
        "SimHei",
        "PingFang SC",
        "WenQuanYi Micro Hei",
    )

    preferred_list: list[str] = []
    if is_default_song:
        # 先挑具备真粗体的现代中文字体，再挑可用现代无衬线，最后回退 SimSun 与全候选表
        for name in modern_sans:
            if name in bold_families and name not in preferred_list:
                preferred_list.append(name)
        for name in modern_sans:
            if name not in preferred_list:
                preferred_list.append(name)
        if mapped and mapped not in preferred_list:
            preferred_list.append(mapped)
    else:
        preferred_list.append(mapped)
    for name in _CJK_FONT_CANDIDATES:
        if name not in preferred_list:
            preferred_list.append(name)

    for fam in preferred_list:
        fpath = by_name.get(fam)
        if fpath and _font_supports_cjk(fpath):
            matplotlib.rcParams["font.sans-serif"] = [fam, "DejaVu Sans"]
            matplotlib.rcParams["axes.unicode_minus"] = False
            return {"family": fam, "path": fpath, "cjk_verified": True, "has_bold": fam in bold_families}

    # 2) 扫描 Windows/Linux 常见字体目录
    search_dirs = [
        Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts",
        Path("/usr/share/fonts"),
        Path("/usr/local/share/fonts"),
        Path.home() / ".local/share/fonts",
    ]
    for folder in search_dirs:
        if not folder.is_dir():
            continue
        for fname in _CJK_FONT_FILES:
            candidate = folder / fname
            if candidate.is_file() and _font_supports_cjk(candidate):
                try:
                    font_manager.fontManager.addfont(str(candidate))
                    prop = font_manager.FontProperties(fname=str(candidate))
                    fam = prop.get_name()
                    matplotlib.rcParams["font.sans-serif"] = [fam, "DejaVu Sans"]
                    matplotlib.rcParams["axes.unicode_minus"] = False
                    return {"family": fam, "path": str(candidate), "cjk_verified": True, "has_bold": fam in bold_families}
                except Exception:
                    continue

    # 3) 兜底（如实标注 cjk_verified=False，绝不伪装通过）
    fallback_path = font_manager.findfont("DejaVu Sans")
    return {"family": "DejaVu Sans", "path": str(fallback_path), "cjk_verified": False, "has_bold": False}


# --------------------------------------------------------------- CRS 与几何

def _parse_crs_obj(crs_input: Any):
    if crs_input is None or crs_input == "":
        return None
    try:
        from pyproj import CRS  # type: ignore

        if isinstance(crs_input, CRS):
            return crs_input
        if isinstance(crs_input, dict):
            for key in ("proj4", "wkt", "wkid", "epsg", "name"):
                val = crs_input.get(key)
                if val:
                    return _parse_crs_obj(val)
            return None
        if isinstance(crs_input, int):
            return CRS.from_epsg(crs_input)
        text = str(crs_input).strip()
        if not text:
            return None
        if text.isdigit():
            return CRS.from_epsg(int(text))
        return CRS.from_user_input(text)
    except Exception:
        return None


def _crs_metadata(crs_input: Any) -> dict[str, Any]:
    crs_obj = _parse_crs_obj(crs_input)
    if crs_obj is None:
        if isinstance(crs_input, dict):
            return dict(crs_input)
        return {"wkid": None, "name": "", "is_projected": False, "is_geographic": False, "unit": ""}
    epsg = crs_obj.to_epsg()
    unit = ""
    try:
        if crs_obj.axis_info:
            unit = str(crs_obj.axis_info[0].unit_name or "")
    except Exception:
        unit = ""
    try:
        wkt = crs_obj.to_wkt()
    except Exception:
        wkt = ""
    return {
        "wkid": int(epsg) if epsg is not None else None,
        "epsg": int(epsg) if epsg is not None else None,
        "name": str(crs_obj.name or ""),
        "is_projected": bool(crs_obj.is_projected),
        "is_geographic": bool(crs_obj.is_geographic),
        "unit": unit,
        "wkt": wkt,
    }


def _ring_area(coords: Sequence[Sequence[float]]) -> float:
    if len(coords) < 3:
        return 0.0
    xs = np.asarray([p[0] for p in coords], dtype=float)
    ys = np.asarray([p[1] for p in coords], dtype=float)
    return float(0.5 * abs(np.dot(xs, np.roll(ys, -1)) - np.dot(ys, np.roll(xs, -1))))


def _ring_centroid(coords: Sequence[Sequence[float]]) -> tuple[float, float]:
    if not coords:
        return (0.0, 0.0)
    pts = np.asarray([[p[0], p[1]] for p in coords], dtype=float)
    if len(pts) < 3:
        return (float(pts[:, 0].mean()), float(pts[:, 1].mean()))
    x0, y0 = pts[:, 0], pts[:, 1]
    x1, y1 = np.roll(x0, -1), np.roll(y0, -1)
    cross = x0 * y1 - x1 * y0
    area2 = float(np.sum(cross))
    if abs(area2) < 1e-12:
        return (float(x0.mean()), float(y0.mean()))
    cx = float(np.sum((x0 + x1) * cross) / (3.0 * area2))
    cy = float(np.sum((y0 + y1) * cross) / (3.0 * area2))
    return (cx, cy)


def _geom_to_geojson(geom: Any) -> dict[str, Any]:
    """把 Shapely 几何或 GeoJSON dict 统一成 GeoJSON dict（零 shapely 硬依赖）。"""
    if isinstance(geom, dict) and "type" in geom:
        return geom
    if hasattr(geom, "__geo_interface__"):
        return dict(geom.__geo_interface__)
    raise TypeError(f"不支持的几何对象类型: {type(geom).__name__}")


def _extract_polygon_parts(geom_dict: dict[str, Any]) -> list[tuple[list[list[float]], list[list[list[float]]]]]:
    """抽取 Polygon / MultiPolygon 的全部部件：[(exterior_ring, [hole_rings...]), ...]。"""
    gtype = str(geom_dict.get("type") or "")
    coords = geom_dict.get("coordinates") or []
    if gtype == "Polygon" and coords:
        return [(coords[0], list(coords[1:]))]
    if gtype == "MultiPolygon" and coords:
        parts = []
        for poly in coords:
            if poly:
                parts.append((poly[0], list(poly[1:])))
        return parts
    return []


def _largest_part_label_point(geom_obj: Any, geom_dict: dict[str, Any]) -> tuple[float, float] | None:
    """多部件面强制仅在**最大面积子部件**上取代表点（绝不在所有碎岛上重复注记）。"""
    gtype = str(geom_dict.get("type") or "")
    if gtype in ("Polygon", "MultiPolygon"):
        parts = _extract_polygon_parts(geom_dict)
        if not parts:
            return None
        # 若原始对象为 Shapely，优先用 Shapely 最大部件 + representative_point（保证严格落在面内）
        if hasattr(geom_obj, "geoms") and gtype == "MultiPolygon":
            try:
                largest = max(list(geom_obj.geoms), key=lambda g: float(getattr(g, "area", 0.0)))
                pt = largest.representative_point()
                return (float(pt.x), float(pt.y))
            except Exception:
                pass
        if hasattr(geom_obj, "representative_point") and gtype == "Polygon":
            try:
                pt = geom_obj.representative_point()
                return (float(pt.x), float(pt.y))
            except Exception:
                pass
        # 纯 Python 兜底：选外环面积最大部件，取重心（若重心落在外环外则回退外环中位点）
        best_ext, _holes = max(parts, key=lambda p: _ring_area(p[0]))
        cx, cy = _ring_centroid(best_ext)
        return (cx, cy)
    if gtype == "Point":
        c = geom_dict.get("coordinates") or []
        return (float(c[0]), float(c[1])) if len(c) >= 2 else None
    if gtype == "MultiPoint":
        c = geom_dict.get("coordinates") or []
        return (float(c[0][0]), float(c[0][1])) if c and len(c[0]) >= 2 else None
    if gtype == "LineString":
        c = geom_dict.get("coordinates") or []
        if not c:
            return None
        mid = c[len(c) // 2]
        return (float(mid[0]), float(mid[1]))
    if gtype == "MultiLineString":
        lines = geom_dict.get("coordinates") or []
        if not lines:
            return None
        longest = max(lines, key=len)
        mid = longest[len(longest) // 2]
        return (float(mid[0]), float(mid[1]))
    return None


def _geom_bbox(geom_dict: dict[str, Any]) -> tuple[float, float, float, float] | None:
    xs: list[float] = []
    ys: list[float] = []

    def _walk(node: Any) -> None:
        if not isinstance(node, (list, tuple)) or not node:
            return
        if isinstance(node[0], (int, float)) and len(node) >= 2:
            xs.append(float(node[0]))
            ys.append(float(node[1]))
        else:
            for child in node:
                _walk(child)

    _walk(geom_dict.get("coordinates"))
    if not xs:
        return None
    return (min(xs), min(ys), max(xs), max(ys))


def _geom_area_proxy(geom_obj: Any, geom_dict: dict[str, Any]) -> float:
    if hasattr(geom_obj, "area"):
        try:
            return float(geom_obj.area)
        except Exception:
            pass
    parts = _extract_polygon_parts(geom_dict)
    return float(sum(_ring_area(ext) for ext, _ in parts))


# --------------------------------------------------------------- 图层统一加载

def _load_layer(item: Any, *, default_field: str = "") -> dict[str, Any]:
    """统一加载矢量/栅格图层（支持路径、GeoDataFrame、内存字典；缺失 geopandas/rasterio 自动降级）。"""
    # 1) 内存字典（直接矢量/栅格）
    if isinstance(item, dict) and ("features" in item or "array" in item):
        ltype = str(item.get("type") or ("raster" if "array" in item else "vector")).lower()
        crs_meta = _crs_metadata(item.get("crs"))
        if ltype == "raster":
            arr = np.asarray(item["array"], dtype=float)
            ext = item.get("extent")
            if isinstance(ext, dict):
                bbox = (float(ext["xmin"]), float(ext["ymin"]), float(ext["xmax"]), float(ext["ymax"]))
            else:
                bbox = tuple(float(v) for v in ext)  # type: ignore[arg-type]
            return {
                "kind": "raster",
                "name": str(item.get("name") or "raster"),
                "role": str(item.get("role") or "primary"),
                "path": str(item.get("path") or ""),
                "array": arr,
                "nodata": item.get("nodata"),
                "extent": {
                    "xmin": bbox[0], "ymin": bbox[1], "xmax": bbox[2], "ymax": bbox[3],
                    "width": abs(bbox[2] - bbox[0]), "height": abs(bbox[3] - bbox[1]),
                },
                "crs": crs_meta,
                "data_nature": str(item.get("data_nature") or ""),
                "exists": True,
            }
        # vector dict
        features = []
        raw_feats = list(item.get("features") or [])
        bboxes = []
        for idx, feat in enumerate(raw_feats):
            g_raw = feat.get("geometry")
            props = dict(feat.get("properties") or {})
            g_dict = _geom_to_geojson(g_raw)
            bb = _geom_bbox(g_dict)
            if bb:
                bboxes.append(bb)
            features.append({"id": feat.get("id", idx), "geometry": g_dict, "_geom_obj": g_raw, "properties": props})
        if bboxes:
            xmin = min(b[0] for b in bboxes)
            ymin = min(b[1] for b in bboxes)
            xmax = max(b[2] for b in bboxes)
            ymax = max(b[3] for b in bboxes)
        else:
            xmin = ymin = xmax = ymax = 0.0
        gtypes = {str(f["geometry"].get("type") or "") for f in features}
        geom_type = "Polygon" if any("Polygon" in g for g in gtypes) else (
            "Polyline" if any("Line" in g for g in gtypes) else "Point"
        )
        return {
            "kind": "vector",
            "name": str(item.get("name") or "vector"),
            "role": str(item.get("role") or "primary"),
            "path": str(item.get("path") or ""),
            "features": features,
            "geom_type": geom_type,
            "field": str(item.get("field") or default_field or ""),
            "label_field": str(item.get("label_field") or ""),
            "extent": {
                "xmin": xmin, "ymin": ymin, "xmax": xmax, "ymax": ymax,
                "width": abs(xmax - xmin), "height": abs(ymax - ymin),
            },
            "crs": crs_meta,
            "data_nature": str(item.get("data_nature") or ""),
            "exists": True,
        }

    # 2) GeoDataFrame（duck typing，避免顶层 import geopandas）
    if hasattr(item, "geometry") and hasattr(item, "crs") and hasattr(item, "iterrows"):
        features = []
        bboxes = []
        geom_col = getattr(item, "geometry", None)
        for idx, row in item.iterrows():
            geom = row[geom_col.name] if hasattr(geom_col, "name") else row.geometry
            if geom is None or getattr(geom, "is_empty", False):
                continue
            g_dict = _geom_to_geojson(geom)
            bb = _geom_bbox(g_dict)
            if bb:
                bboxes.append(bb)
            props = {k: row[k] for k in item.columns if k != getattr(geom_col, "name", "geometry")}
            features.append({"id": idx, "geometry": g_dict, "_geom_obj": geom, "properties": props})
        xmin = min((b[0] for b in bboxes), default=0.0)
        ymin = min((b[1] for b in bboxes), default=0.0)
        xmax = max((b[2] for b in bboxes), default=0.0)
        ymax = max((b[3] for b in bboxes), default=0.0)
        gtypes = {str(f["geometry"].get("type") or "") for f in features}
        geom_type = "Polygon" if any("Polygon" in g for g in gtypes) else (
            "Polyline" if any("Line" in g for g in gtypes) else "Point"
        )
        return {
            "kind": "vector",
            "name": "layer",
            "role": "primary",
            "path": "",
            "features": features,
            "geom_type": geom_type,
            "field": default_field,
            "label_field": "",
            "extent": {"xmin": xmin, "ymin": ymin, "xmax": xmax, "ymax": ymax,
                       "width": abs(xmax - xmin), "height": abs(ymax - ymin)},
            "crs": _crs_metadata(getattr(item, "crs", None)),
            "data_nature": "",
            "exists": True,
        }

    # 3) 文件路径或带 path 的字典
    if isinstance(item, dict):
        path = Path(str(item.get("path") or ""))
        role = str(item.get("role") or "primary")
        field = str(item.get("field") or default_field or "")
        label_field = str(item.get("label_field") or "")
        explicit_crs = item.get("crs")
        data_nature = str(item.get("data_nature") or "")
    else:
        path = Path(str(item))
        role = "primary"
        field = default_field
        label_field = ""
        explicit_crs = None
        data_nature = ""

    suffix = path.suffix.lower()
    if suffix in (".tif", ".tiff", ".img", ".asc"):
        import rasterio  # type: ignore

        with rasterio.open(path) as ds:
            arr = ds.read(1).astype(float)
            nodata = ds.nodata
            if nodata is not None and not np.isnan(nodata):
                arr = np.where(arr == nodata, np.nan, arr)
            b = ds.bounds
            crs_meta = _crs_metadata(explicit_crs or ds.crs)
        return {
            "kind": "raster",
            "name": path.stem,
            "role": role,
            "path": str(path),
            "array": arr,
            "nodata": nodata,
            "extent": {"xmin": float(b.left), "ymin": float(b.bottom), "xmax": float(b.right), "ymax": float(b.top),
                       "width": abs(float(b.right) - float(b.left)), "height": abs(float(b.top) - float(b.bottom))},
            "crs": crs_meta,
            "data_nature": data_nature,
            "exists": True,
        }

    if suffix in (".geojson", ".json"):
        raw = json.loads(path.read_text(encoding="utf-8"))
        crs_hint = explicit_crs or raw.get("crs") or 4326
        if isinstance(crs_hint, dict) and "properties" in crs_hint:
            crs_hint = crs_hint["properties"].get("name") or 4326
        loaded = _load_layer(
            {
                "type": "vector",
                "name": path.stem,
                "role": role,
                "path": str(path),
                "features": raw.get("features") or [],
                "crs": crs_hint,
                "field": field,
                "label_field": label_field,
                "data_nature": data_nature,
            },
            default_field=field,
        )
        return loaded

    # 其余矢量文件（.shp / .gpkg / .fgb 等）用 geopandas
    import geopandas as gpd  # type: ignore

    gdf = gpd.read_file(path)
    loaded = _load_layer(gdf, default_field=field)
    loaded.update({
        "name": path.stem,
        "role": role,
        "path": str(path),
        "label_field": label_field,
        "data_nature": data_nature,
    })
    if explicit_crs is not None:
        loaded["crs"] = _crs_metadata(explicit_crs)
    return loaded


def _compute_data_checksum(layers: Sequence[dict[str, Any]]) -> dict[str, str]:
    """计算数据值、空间范围与 CRS 的确定性 SHA-256 指纹，供重绘闭环 ``must_not_change`` 核验。"""
    h_vals = hashlib.sha256()
    h_ext = hashlib.sha256()
    h_crs = hashlib.sha256()
    for lyr in layers:
        ext = lyr.get("extent") or {}
        h_ext.update(json.dumps(
            [round(float(ext.get(k, 0.0)), 6) for k in ("xmin", "ymin", "xmax", "ymax")],
            separators=(",", ":"),
        ).encode("utf-8"))
        crs = lyr.get("crs") or {}
        h_crs.update(json.dumps(
            {"wkid": crs.get("wkid"), "wkt": crs.get("wkt", crs.get("proj4", "")), "is_projected": bool(crs.get("is_projected"))},
            sort_keys=True,
        ).encode("utf-8"))
        if lyr.get("kind") == "raster":
            arr = np.asarray(lyr["array"], dtype=np.float64)
            finite = np.where(np.isfinite(arr), np.round(arr, 6), -999999.0)
            h_vals.update(finite.tobytes())
        else:
            field = lyr.get("field") or ""
            vals = []
            for feat in lyr.get("features") or []:
                props = feat.get("properties") or {}
                vals.append(props.get(field) if field else sorted(props.items()))
            h_vals.update(json.dumps(vals, ensure_ascii=False, default=str, sort_keys=True).encode("utf-8"))
    return {
        "data_values": h_vals.hexdigest(),
        "extent": h_ext.hexdigest(),
        "crs": h_crs.hexdigest(),
    }


def collect_facts_py(layers: Sequence[Any], *, field: str = "") -> dict[str, Any]:
    """纯 Python 无头制图事实采集（输出与 :func:`facts.collect_map_facts` 完全同构，零 arcpy）。"""
    loaded = [_load_layer(item, default_field=field) for item in (layers or [])]
    fact_layers: list[dict[str, Any]] = []
    for lyr in loaded:
        ext = lyr["extent"]
        grid = [[0.0] * facts_mod.GRID for _ in range(facts_mod.GRID)]
        field_stats: dict[str, Any] = {}
        data_categories: list[str] = []

        if lyr["kind"] == "raster":
            arr = np.asarray(lyr["array"], dtype=float)
            valid = np.isfinite(arr)
            rows, cols = valid.shape[:2]
            step_r = max(1, rows // 120)
            step_c = max(1, cols // 120)
            for r in range(0, rows, step_r):
                for c in range(0, cols, step_c):
                    if valid[r, c]:
                        gx = min(facts_mod.GRID - 1, int(c / max(cols, 1) * facts_mod.GRID))
                        gy = min(facts_mod.GRID - 1, int(r / max(rows, 1) * facts_mod.GRID))
                        grid[gy][gx] += 1.0
            vals = arr[valid]
            if vals.size:
                unique_vals = np.unique(vals)
                is_cat = (
                    str(lyr.get("data_nature") or "").upper() == "CATEGORICAL"
                    or (unique_vals.size <= 16 and np.all(np.abs(unique_vals - np.round(unique_vals)) < 1e-6))
                )
                stat_key = field or "value"
                if is_cat:
                    counts = [(str(int(round(v)) if abs(v - round(v)) < 1e-6 else v), int(np.sum(vals == v))) for v in unique_vals]
                    counts.sort(key=lambda kv: (-kv[1], kv[0]))
                    data_categories = [k for k, _ in counts]
                    field_stats[stat_key] = {
                        "field": stat_key,
                        "type": "Integer",
                        "unique_count": len(counts),
                        "values_top": [{"value": k, "count": c} for k, c in counts[:16]],
                        "null_rate": round(float(1.0 - valid.mean()), 4),
                    }
                else:
                    vmin, vmax = float(vals.min()), float(vals.max())
                    mean_v = float(vals.mean())
                    p50 = float(np.median(vals))
                    span = (vmax - vmin) or 1.0
                    field_stats[stat_key] = {
                        "field": stat_key,
                        "type": "Double",
                        "min": vmin,
                        "max": vmax,
                        "p25": float(np.quantile(vals, 0.25)),
                        "p50": p50,
                        "p75": float(np.quantile(vals, 0.75)),
                        "mean": round(mean_v, 6),
                        "skew": round(abs(p50 - mean_v) / span, 4),
                        "sample_count": int(vals.size),
                        "null_rate": round(float(1.0 - valid.mean()), 4),
                    }
            fact_layers.append({
                "path": lyr["path"] or lyr["name"],
                "role": lyr["role"],
                "exists": True,
                "is_raster": True,
                "data_type": "RasterDataset",
                "geom_type": "",
                "feature_count": None,
                "crs": lyr["crs"],
                "extent": ext,
                "occupancy": grid,
                "field_stats": field_stats,
                "data_categories": data_categories,
            })
        else:
            feats = lyr["features"]
            w = ext["width"] or 1.0
            h = ext["height"] or 1.0
            for feat in feats:
                pt = _largest_part_label_point(feat.get("_geom_obj"), feat["geometry"])
                if pt is None:
                    continue
                gx = min(facts_mod.GRID - 1, max(0, int((pt[0] - ext["xmin"]) / w * facts_mod.GRID)))
                gy = min(facts_mod.GRID - 1, max(0, int((pt[1] - ext["ymin"]) / h * facts_mod.GRID)))
                weight = max(_geom_area_proxy(feat.get("_geom_obj"), feat["geometry"]), 1.0)
                grid[facts_mod.GRID - 1 - gy][gx] += weight
            target_field = lyr.get("field") or field
            if target_field:
                num_vals: list[float] = []
                cat_counts: dict[str, int] = {}
                nulls = 0
                categorical = str(lyr.get("data_nature") or "").upper() == "CATEGORICAL"
                for feat in feats:
                    v = (feat.get("properties") or {}).get(target_field)
                    if v is None or (isinstance(v, float) and not math.isfinite(v)):
                        nulls += 1
                        continue
                    if not categorical and isinstance(v, (int, float)) and not isinstance(v, bool):
                        num_vals.append(float(v))
                    else:
                        categorical = True
                        key = str(v)
                        cat_counts[key] = cat_counts.get(key, 0) + 1
                total = max(1, len(feats))
                if categorical or cat_counts:
                    # 把已收集的数字也并入分类计数（混合情形）
                    for nv in num_vals:
                        key = str(int(nv)) if abs(nv - round(nv)) < 1e-6 else str(nv)
                        cat_counts[key] = cat_counts.get(key, 0) + 1
                    top = sorted(cat_counts.items(), key=lambda kv: (-kv[1], kv[0]))
                    data_categories = [k for k, _ in top]
                    field_stats[target_field] = {
                        "field": target_field,
                        "type": "String",
                        "unique_count": len(top),
                        "values_top": [{"value": k, "count": c} for k, c in top[:20]],
                        "null_rate": round(nulls / total, 4),
                    }
                elif num_vals:
                    arr = np.asarray(num_vals, dtype=float)
                    vmin, vmax = float(arr.min()), float(arr.max())
                    mean_v = float(arr.mean())
                    p50 = float(np.median(arr))
                    span = (vmax - vmin) or 1.0
                    field_stats[target_field] = {
                        "field": target_field,
                        "type": "Double",
                        "min": vmin,
                        "max": vmax,
                        "p25": float(np.quantile(arr, 0.25)),
                        "p50": p50,
                        "p75": float(np.quantile(arr, 0.75)),
                        "mean": round(mean_v, 6),
                        "skew": round(abs(p50 - mean_v) / span, 4),
                        "sample_count": int(arr.size),
                        "null_rate": round(nulls / total, 4),
                    }
            fact_layers.append({
                "path": lyr["path"] or lyr["name"],
                "role": lyr["role"],
                "exists": True,
                "is_raster": False,
                "data_type": "FeatureClass",
                "geom_type": lyr["geom_type"],
                "feature_count": len(feats),
                "crs": lyr["crs"],
                "extent": ext,
                "occupancy": grid,
                "field_stats": field_stats,
                "data_categories": data_categories,
            })
    return facts_mod.normalize_facts({"layers": fact_layers, "field": field})


# --------------------------------------------------------------- Cartopy 探测

def _try_cartopy_projection(crs_obj: Any, *, allow_cartopy: bool = True):
    """尝试构造 Cartopy 投影对象；cartopy 不可用或投影不匹配时返回 ``None``（平滑回退 matplotlib+pyproj）。"""
    if not allow_cartopy or crs_obj is None:
        return None
    try:
        import cartopy.crs as ccrs  # type: ignore
    except Exception:
        return None
    try:
        if crs_obj.is_geographic:
            return ccrs.PlateCarree()
        cf = crs_obj.to_cf()
        grid_name = str(cf.get("grid_mapping_name") or "").lower()
        if grid_name == "albers_conical_equal_area":
            sp = cf.get("standard_parallel") or (25.0, 47.0)
            if isinstance(sp, (int, float)):
                sp = (float(sp), float(sp))
            return ccrs.AlbersEqualArea(
                central_longitude=float(cf.get("longitude_of_central_meridian", 0.0)),
                central_latitude=float(cf.get("latitude_of_projection_origin", 0.0)),
                false_easting=float(cf.get("false_easting", 0.0)),
                false_northing=float(cf.get("false_northing", 0.0)),
                standard_parallels=(float(sp[0]), float(sp[-1])),
            )
        if grid_name == "lambert_conformal_conic":
            sp = cf.get("standard_parallel") or (30.0, 60.0)
            if isinstance(sp, (int, float)):
                sp = (float(sp), float(sp))
            return ccrs.LambertConformal(
                central_longitude=float(cf.get("longitude_of_central_meridian", 0.0)),
                central_latitude=float(cf.get("latitude_of_projection_origin", 0.0)),
                false_easting=float(cf.get("false_easting", 0.0)),
                false_northing=float(cf.get("false_northing", 0.0)),
                standard_parallels=(float(sp[0]), float(sp[-1])),
            )
        epsg = crs_obj.to_epsg()
        if epsg is not None:
            return ccrs.epsg(int(epsg))
    except Exception:
        return None
    return None


# --------------------------------------------------------------- 绘图元素辅助

def _format_bound_value(val: float, precision: int = 2) -> str:
    prec = max(0, min(2, int(precision)))
    if abs(val) < 1e-12:
        return "0"
    if abs(val - round(val)) <= 1e-6 and abs(val) >= 1.0:
        return f"{int(round(val)):,}" if abs(val) >= 10000 else f"{int(round(val))}"
    if 0.0 < abs(val) < 1.0:
        use_prec = max(prec, 2)
        text = f"{val:.{use_prec}f}"
        if float(text) == 0.0:
            # 极小非零值切科学计数，避免 0.00 – 0.00 塌缩且不触发 H10 超长小数
            return f"{val:.1e}"
        if "." in text:
            text = text.rstrip("0").rstrip(".")
        return text or "0"
    text = f"{val:.{prec}f}"
    if "." in text:
        text = text.rstrip("0").rstrip(".")
    return text or "0"


def _infer_display_precision(labels: Sequence[str]) -> int:
    """从已格式化图例标签反推实际小数位数（0–2），回写至 spec.legend.precision 保证零矛盾。"""
    import re

    max_dec = 0
    for lbl in labels:
        for m in re.finditer(r"(?<![eE])(?:\d+)\.(\d+)(?![eE])", str(lbl)):
            max_dec = max(max_dec, len(m.group(1)))
    return min(2, max_dec)


def _format_deg_min(val: float, hemi: str) -> str:
    """将十进制度格式化为出版级度分标注（如 114°15'E / 30°N）。"""
    a = abs(float(val))
    deg = int(math.floor(a + 1e-9))
    mins = (a - deg) * 60.0
    if mins < 0.05:
        return f"{deg}°{hemi}"
    if abs(mins - round(mins)) < 0.05:
        m_int = int(round(mins))
        if m_int >= 60:
            return f"{deg + 1}°{hemi}"
        return f"{deg}°{m_int:02d}'{hemi}"
    return f"{deg}°{mins:.1f}'{hemi}"


def _draw_polygon_feature(ax: Any, geom_dict: dict[str, Any], *, facecolor: str, edgecolor: str = "#555555", linewidth: float = 0.45, alpha: float = 0.92, zorder: int = 2) -> None:
    from matplotlib.patches import PathPatch  # type: ignore
    from matplotlib.path import Path as MplPath  # type: ignore

    parts = _extract_polygon_parts(geom_dict)
    for ext, holes in parts:
        rings = [ext] + list(holes)
        verts: list[tuple[float, float]] = []
        codes: list[int] = []
        for ring in rings:
            if len(ring) < 3:
                continue
            pts = [(float(p[0]), float(p[1])) for p in ring]
            if pts[0] != pts[-1]:
                pts.append(pts[0])
            verts.extend(pts)
            codes.append(MplPath.MOVETO)
            codes.extend([MplPath.LINETO] * (len(pts) - 2))
            codes.append(MplPath.CLOSEPOLY)
        if verts:
            patch = PathPatch(
                MplPath(verts, codes),
                facecolor=facecolor,
                edgecolor=edgecolor,
                linewidth=linewidth,
                alpha=alpha,
                zorder=zorder,
            )
            ax.add_patch(patch)


def _draw_pyproj_graticule(ax: Any, crs_obj: Any, xlim: tuple[float, float], ylim: tuple[float, float], *, font_pt: float = 8.5) -> bool:
    """无 cartopy 时基于 ``pyproj.Transformer`` 精确绘制圆锥/等积/UTM 投影经纬网与外框外侧度分标注。"""
    if crs_obj is None:
        return False
    try:
        from pyproj import CRS, Transformer  # type: ignore

        wgs84 = CRS.from_epsg(4326)
        if crs_obj.is_geographic:
            lon_min, lon_max = xlim
            lat_min, lat_max = ylim
            fwd = None
        else:
            inv = Transformer.from_crs(crs_obj, wgs84, always_xy=True)
            fwd = Transformer.from_crs(wgs84, crs_obj, always_xy=True)
            xs = np.linspace(xlim[0], xlim[1], 12)
            ys = np.linspace(ylim[0], ylim[1], 12)
            gx, gy = np.meshgrid(xs, ys)
            lons, lats = inv.transform(gx.ravel(), gy.ravel())
            valid = np.isfinite(lons) & np.isfinite(lats)
            if not np.any(valid):
                return False
            lon_min, lon_max = float(np.min(lons[valid])), float(np.max(lons[valid]))
            lat_min, lat_max = float(np.min(lats[valid])), float(np.max(lats[valid]))

        def _nice_deg_step(span: float, max_lines: int = 4) -> float:
            target = max(span / float(max_lines), 1.0 / 60.0)
            steps = (
                1.0 / 60.0,
                2.0 / 60.0,
                5.0 / 60.0,
                10.0 / 60.0,
                15.0 / 60.0,
                30.0 / 60.0,
                1.0,
                2.0,
                5.0,
                10.0,
                15.0,
                20.0,
            )
            for s in steps:
                if s >= target:
                    return s
            return 20.0

        dlon = _nice_deg_step(lon_max - lon_min, max_lines=4)
        dlat = _nice_deg_step(lat_max - lat_min, max_lines=4)
        lon_ticks = np.arange(math.floor(lon_min / dlon) * dlon, lon_max + dlon * 0.5, dlon)
        lat_ticks = np.arange(math.floor(lat_min / dlat) * dlat, lat_max + dlat * 0.5, dlat)
        lbl_size = max(8.5, float(font_pt))
        x_span = max(xlim[1] - xlim[0], 1e-9)
        y_span = max(ylim[1] - ylim[0], 1e-9)

        placed_lon_xs: list[float] = []
        for lon in lon_ticks:
            lat_line = np.linspace(lat_min - dlat, lat_max + dlat, 80)
            lon_line = np.full_like(lat_line, lon)
            if fwd is not None:
                px, py = fwd.transform(lon_line, lat_line)
            else:
                px, py = lon_line, lat_line
            ax.plot(px, py, color="#7A7A7A", linestyle="--", linewidth=0.5, alpha=0.55, zorder=1)
            if len(placed_lon_xs) >= 5:
                continue
            # 精确求经线与图框下边线 y=ylim[0] 的交点，置于图框下边线外侧
            lx: float | None = None
            diff_y = py - ylim[0]
            cross = np.where((diff_y[:-1] * diff_y[1:]) <= 0)[0]
            for c_idx in cross:
                y0, y1 = float(py[c_idx]), float(py[c_idx + 1])
                x0, x1 = float(px[c_idx]), float(px[c_idx + 1])
                t = 0.0 if abs(y1 - y0) < 1e-12 else (ylim[0] - y0) / (y1 - y0)
                cand_x = x0 + t * (x1 - x0)
                if xlim[0] + 0.03 * x_span <= cand_x <= xlim[1] - 0.03 * x_span:
                    lx = cand_x
                    break
            if lx is None:
                mask = (px >= xlim[0] + 0.03 * x_span) & (px <= xlim[1] - 0.03 * x_span) & (py >= ylim[0]) & (py <= ylim[1])
                if np.any(mask):
                    idx = int(np.argmin(np.abs(py[mask] - ylim[0])))
                    if abs(float(py[mask][idx]) - ylim[0]) <= 0.12 * y_span:
                        lx = float(px[mask][idx])
            if lx is not None and all(abs(lx - prev) >= 0.14 * x_span for prev in placed_lon_xs):
                placed_lon_xs.append(lx)
                hemi = "E" if lon >= 0 else "W"
                ax.annotate(
                    _format_deg_min(float(lon), hemi),
                    xy=(lx, ylim[0]),
                    xytext=(0.0, -4.5),
                    textcoords="offset points",
                    fontsize=lbl_size,
                    color="#3A3A3A",
                    ha="center",
                    va="top",
                    clip_on=False,
                    annotation_clip=False,
                    zorder=6,
                )

        placed_lat_ys: list[float] = []
        for lat in lat_ticks:
            lon_line = np.linspace(lon_min - dlon, lon_max + dlon, 80)
            lat_line = np.full_like(lon_line, lat)
            if fwd is not None:
                px, py = fwd.transform(lon_line, lat_line)
            else:
                px, py = lon_line, lat_line
            ax.plot(px, py, color="#7A7A7A", linestyle="--", linewidth=0.5, alpha=0.55, zorder=1)
            if len(placed_lat_ys) >= 5:
                continue
            # 精确求纬线与图框左边线 x=xlim[0] 的交点，置于图框左边线外侧
            ly: float | None = None
            diff_x = px - xlim[0]
            cross = np.where((diff_x[:-1] * diff_x[1:]) <= 0)[0]
            for c_idx in cross:
                x0, x1 = float(px[c_idx]), float(px[c_idx + 1])
                y0, y1 = float(py[c_idx]), float(py[c_idx + 1])
                t = 0.0 if abs(x1 - x0) < 1e-12 else (xlim[0] - x0) / (x1 - x0)
                cand_y = y0 + t * (y1 - y0)
                if ylim[0] + 0.03 * y_span <= cand_y <= ylim[1] - 0.03 * y_span:
                    ly = cand_y
                    break
            if ly is None:
                mask = (px >= xlim[0]) & (px <= xlim[1]) & (py >= ylim[0] + 0.03 * y_span) & (py <= ylim[1] - 0.03 * y_span)
                if np.any(mask):
                    idx = int(np.argmin(np.abs(px[mask] - xlim[0])))
                    if abs(float(px[mask][idx]) - xlim[0]) <= 0.12 * x_span:
                        ly = float(py[mask][idx])
            if ly is not None and all(abs(ly - prev) >= 0.14 * y_span for prev in placed_lat_ys):
                placed_lat_ys.append(ly)
                hemi = "N" if lat >= 0 else "S"
                ax.annotate(
                    _format_deg_min(float(lat), hemi),
                    xy=(xlim[0], ly),
                    xytext=(-4.5, 0.0),
                    textcoords="offset points",
                    fontsize=lbl_size,
                    color="#3A3A3A",
                    ha="right",
                    va="center",
                    clip_on=False,
                    annotation_clip=False,
                    zorder=6,
                )
        return True
    except Exception as exc:
        logger.debug("pyproj graticule fallback failed: %s", exc)
        return False


def _draw_north_arrow(
    fig: Any,
    box_mm: dict[str, float],
    page_w: float,
    page_h: float,
    *,
    angle_deg: float = 0.0,
    gamma_deg: float | None = None,
    is_projected: bool = False,
) -> None:
    """在指定版面框内绘制按子午线收敛角 γ 自动偏转的出版级指北针及收敛角小注。"""
    from matplotlib.patches import Polygon as MplPolygon  # type: ignore

    rect = [box_mm["x"] / page_w, box_mm["y"] / page_h, max(box_mm["w"] / page_w, 0.01), max(box_mm["h"] / page_h, 0.01)]
    ax_na = fig.add_axes(rect, zorder=12)
    ax_na.set_xlim(-1.25, 1.25)
    ax_na.set_ylim(-1.65, 1.45)
    ax_na.set_aspect("equal")
    ax_na.axis("off")

    # 按收敛角 γ 旋转指北针（正收敛角使真北相对格网北顺时针/逆时针偏转）
    rad = math.radians(-float(angle_deg))
    c, s = math.cos(rad), math.sin(rad)

    def _rot(pts: Sequence[tuple[float, float]]) -> list[tuple[float, float]]:
        return [(x * c - y * s, x * s + y * c) for x, y in pts]

    left_half = _rot([(0.0, 0.92), (-0.42, -0.68), (0.0, -0.32)])
    right_half = _rot([(0.0, 0.92), (0.42, -0.68), (0.0, -0.32)])
    ax_na.add_patch(MplPolygon(left_half, closed=True, facecolor="#1A1A1A", edgecolor="#1A1A1A", linewidth=0.8))
    ax_na.add_patch(MplPolygon(right_half, closed=True, facecolor="#FFFFFF", edgecolor="#1A1A1A", linewidth=0.8))
    nx, ny = _rot([(0.0, 1.18)])[0]
    ax_na.text(nx, ny, "N", ha="center", va="center", fontsize=9.5, fontweight="bold", color="#1A1A1A")

    g_val = float(angle_deg if gamma_deg is None else gamma_deg)
    if is_projected or abs(g_val) >= 0.05:
        caption = f"格网北/真北\nγ={g_val:+.2f}°"
        ax_na.text(
            0.0,
            -0.96,
            caption,
            ha="center",
            va="top",
            fontsize=8.5,
            linespacing=1.08,
            color="#333333",
            clip_on=False,
        )


def _estimate_text_width_mm(text: str, font_pt: float, *, bold: bool = False) -> float:
    """估算中英混排文本的物理宽度（mm），用于图例框自适应扩宽兜底。"""
    mm_per_pt = 25.4 / 72.0
    scale = 1.08 if bold else 1.0
    units = 0.0
    for ch in str(text or ""):
        if ord(ch) > 0x7F:
            units += 1.08
        elif ch in (" ", ".", ",", ":", ";", "i", "l", "|", "'"):
            units += 0.42
        else:
            units += 0.66
    return units * float(font_pt) * mm_per_pt * scale


def _draw_scale_bar(
    fig: Any,
    box_mm: dict[str, float],
    page_w: float,
    page_h: float,
    *,
    length_m: float,
    divisions: int,
    unit_label: str,
    bar_mm: float,
    font_pt: float = 8.5,
) -> Any:
    """绘制黑白交替整数刻度比例尺（窄幅防刻度粘连 + 右端独立单位注记）。"""
    from matplotlib.patches import Rectangle  # type: ignore

    if length_m <= 0 or divisions <= 0:
        return None
    width_mm = max(bar_mm, 18.0)
    use_w = min(width_mm, max(box_mm.get("w", width_mm), width_mm))
    use_h = max(float(box_mm.get("h", 11.5) or 11.5), 11.5)
    rect = [box_mm["x"] / page_w, box_mm["y"] / page_h, use_w / page_w, max(use_h / page_h, 0.032)]
    ax_sb = fig.add_axes(rect, zorder=12)
    ax_sb.set_xlim(-0.08, 1.32)
    ax_sb.set_ylim(-0.2, 1.32)
    ax_sb.axis("off")

    # 白色半透明底衬提高可读性（完整包裹右侧独立单位文字）
    ax_sb.add_patch(Rectangle((-0.07, -0.14), 1.38, 1.40, facecolor="#FFFFFF", edgecolor="none", alpha=0.85, zorder=1))

    is_km = unit_label in ("千米", "km", "KM")
    scale_div = 1000.0 if is_km else 1.0
    step_val = (length_m / divisions) / scale_div
    seg_w = 1.0 / divisions
    for idx in range(divisions):
        face = "#1A1A1A" if idx % 2 == 0 else "#FFFFFF"
        ax_sb.add_patch(Rectangle((idx * seg_w, 0.14), seg_w, 0.30, facecolor=face, edgecolor="#1A1A1A", linewidth=0.7, zorder=2))

    eff_font = max(8.5, float(font_pt))
    if (use_w / max(divisions, 1)) < 14.0 and divisions >= 4:
        tick_indices = [0, divisions // 2, divisions]
    else:
        tick_indices = list(range(divisions + 1))

    for idx in tick_indices:
        val = idx * step_val
        label = f"{int(round(val))}" if abs(val - round(val)) < 1e-6 else f"{val:g}"
        ax_sb.text(idx * seg_w, 0.64, label, ha="center", va="bottom", fontsize=eff_font, color="#1A1A1A", zorder=3)

    if str(unit_label or "").strip():
        ax_sb.text(
            1.04,
            0.30,
            str(unit_label).strip(),
            ha="left",
            va="center",
            fontsize=eff_font,
            color="#1A1A1A",
            clip_on=False,
            zorder=3,
        )
    return ax_sb


def _draw_legend(
    fig: Any,
    box_mm: dict[str, float],
    page_w: float,
    page_h: float,
    *,
    entries: Sequence[dict[str, str]],
    title: str = "",
    font_pt: float = 9.0,
    title_pt: float = 10.5,
    horizontal: bool = False,
    border: bool = False,
    outside: bool = False,
    map_frame_mm: Mapping[str, float] | None = None,
) -> dict[str, float]:
    """绘制出版级图例（支持纵向角位/外右侧 与 横向底部外置，含实际文本宽度自适应兜底）。"""
    from matplotlib.patches import Rectangle  # type: ignore

    out_box = {
        "x": float(box_mm["x"]),
        "y": float(box_mm["y"]),
        "w": float(box_mm["w"]),
        "h": float(box_mm["h"]),
    }
    if not entries:
        return out_box

    eff_font_pt = max(9.0, float(font_pt))
    eff_title_pt = max(10.5, float(title_pt))

    # 纵向图例按实际 entries 与 title 估算物理所需最小宽度，不足时在画幅与 ≤16% 面积约束内自动扩宽
    if not horizontal:
        max_label_mm = max((_estimate_text_width_mm(str(item.get("label") or ""), eff_font_pt) for item in entries), default=0.0)
        title_mm = _estimate_text_width_mm(title, eff_title_pt, bold=True) if title else 0.0
        # 左侧留白 + 色块 + 色块与文字间距 + 文字宽 + 右侧留白
        label_needed = max_label_mm + 16.0
        title_needed = (title_mm + 5.5) / 0.90 if title else 0.0
        min_needed_mm = math.ceil(max(label_needed, title_needed))
        max_area_w = (0.16 * float(page_w) * float(page_h)) / max(out_box["h"], 1.0)
        if out_box["w"] < min_needed_mm:
            target_w = min(float(min_needed_mm), max_area_w)
            if not outside and map_frame_mm is not None:
                mf_x = float(map_frame_mm["x"])
                mf_w = float(map_frame_mm["w"])
                mf_right = mf_x + mf_w
                target_w = min(target_w, max(out_box["w"], mf_w - 4.0))
                if target_w > out_box["w"]:
                    new_x = out_box["x"]
                    if new_x + target_w > mf_right - 2.0:
                        new_x = max(mf_x + 2.0, mf_right - 2.0 - target_w)
                    out_box["x"] = new_x
                    out_box["w"] = target_w
            else:
                right_limit = float(page_w) - 4.0
                max_avail = max(out_box["w"], right_limit - out_box["x"])
                target_w = min(target_w, max_avail)
                if target_w > out_box["w"]:
                    out_box["w"] = target_w

    rect = [
        max(0.0, out_box["x"] / page_w),
        max(0.0, out_box["y"] / page_h),
        max(0.02, min(1.0 - max(0.0, out_box["x"] / page_w), out_box["w"] / page_w)),
        max(0.02, min(1.0 - max(0.0, out_box["y"] / page_h), out_box["h"] / page_h)),
    ]
    ax_lg = fig.add_axes(rect, zorder=13)
    ax_lg.set_xlim(0.0, 1.0)
    ax_lg.set_ylim(0.0, 1.0)
    ax_lg.axis("off")

    edge = "#444444" if border else "#CCCCCC"
    ax_lg.add_patch(Rectangle((0.0, 0.0), 1.0, 1.0, facecolor="#FFFFFF", edgecolor=edge, linewidth=0.65, alpha=0.95, zorder=1))

    n = len(entries)
    if horizontal:
        if title:
            ax_lg.text(0.02, 0.92, title, ha="left", va="top", fontsize=eff_title_pt, fontweight="bold", color="#111111", zorder=3)
        col_w = 0.96 / max(n, 1)
        for idx, item in enumerate(entries):
            x0 = 0.02 + idx * col_w
            sw = min(0.045, col_w * 0.25)
            ax_lg.add_patch(Rectangle((x0, 0.22), sw, 0.36, facecolor=item["color"], edgecolor="#333333", linewidth=0.45, zorder=2))
            ax_lg.text(x0 + sw + 0.012, 0.40, str(item["label"]), ha="left", va="center", fontsize=eff_font_pt, color="#1A1A1A", zorder=3)
    else:
        has_title = bool(title)
        rows = n + (1 if has_title else 0)
        row_h = 0.90 / max(rows, 1)
        cur_y = 0.95
        pad_x = min(0.06, 2.6 / max(out_box["w"], 20.0))
        swatch_frac = min(0.16, 6.8 / max(out_box["w"], 20.0))
        gap_frac = min(0.05, 2.2 / max(out_box["w"], 20.0))
        text_x = pad_x + swatch_frac + gap_frac
        if has_title:
            ax_lg.text(pad_x, cur_y - row_h * 0.45, title, ha="left", va="center", fontsize=eff_title_pt, fontweight="bold", color="#111111", zorder=3)
            cur_y -= row_h
        for item in entries:
            box_h = row_h * 0.58
            y0 = cur_y - row_h * 0.78
            ax_lg.add_patch(Rectangle((pad_x, y0), swatch_frac, box_h, facecolor=item["color"], edgecolor="#333333", linewidth=0.45, zorder=2))
            ax_lg.text(text_x, y0 + box_h * 0.5, str(item["label"]), ha="left", va="center", fontsize=eff_font_pt, color="#1A1A1A", zorder=3)
            cur_y -= row_h
    return out_box


def _boxes_intersect(a: Sequence[float], b: Sequence[float], pad: float = 0.0) -> bool:
    return not (a[2] + pad <= b[0] or b[2] + pad <= a[0] or a[3] + pad <= b[1] or b[3] + pad <= a[1])


def _repel_labels_deterministic(
    fig: Any,
    ax: Any,
    text_artists: list[Any],
    *,
    max_iters: int = 35,
) -> list[list[float]]:
    """无 adjustText（或 adjustText 后仍有残留碰撞）时的确定性注记避让 + 框内裁剪，返回像素 bbox 列表。"""
    if not text_artists:
        return []
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    frame_bb = ax.get_window_extent(renderer)
    fx0, fy0, fx1, fy1 = float(frame_bb.x0), float(frame_bb.y0), float(frame_bb.x1), float(frame_bb.y1)
    inv_trans = ax.transData.inverted()

    for _ in range(max_iters):
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        bbs = [t.get_window_extent(renderer) for t in text_artists]
        moved = False
        for i in range(len(text_artists)):
            bi = [float(bbs[i].x0), float(bbs[i].y0), float(bbs[i].x1), float(bbs[i].y1)]
            dx, dy = 0.0, 0.0
            # 与图框边界保持内缩，避免裁切
            if bi[0] < fx0 + 2.0:
                dx += (fx0 + 2.0) - bi[0]
            elif bi[2] > fx1 - 2.0:
                dx -= bi[2] - (fx1 - 2.0)
            if bi[1] < fy0 + 2.0:
                dy += (fy0 + 2.0) - bi[1]
            elif bi[3] > fy1 - 2.0:
                dy -= bi[3] - (fy1 - 2.0)
            for j in range(len(text_artists)):
                if i == j:
                    continue
                bj = [float(bbs[j].x0), float(bbs[j].y0), float(bbs[j].x1), float(bbs[j].y1)]
                if _boxes_intersect(bi, bj, pad=1.0):
                    cix, ciy = (bi[0] + bi[2]) / 2.0, (bi[1] + bi[3]) / 2.0
                    cjx, cjy = (bj[0] + bj[2]) / 2.0, (bj[1] + bj[3]) / 2.0
                    vx, vy = cix - cjx, ciy - cjy
                    if abs(vx) < 1e-3 and abs(vy) < 1e-3:
                        vx, vy = (1.0 if i < j else -1.0), (1.0 if i % 2 == 0 else -1.0)
                    ox = min(bi[2], bj[2]) - max(bi[0], bj[0]) + 2.0
                    oy = min(bi[3], bj[3]) - max(bi[1], bj[1]) + 2.0
                    if oy <= ox:
                        dy += (oy * 0.6) if vy >= 0 else -(oy * 0.6)
                    else:
                        dx += (ox * 0.6) if vx >= 0 else -(ox * 0.6)
            if abs(dx) > 0.3 or abs(dy) > 0.3:
                pos = text_artists[i].get_position()
                px, py = ax.transData.transform(pos)
                nx, ny = inv_trans.transform((px + dx, py + dy))
                text_artists[i].set_position((float(nx), float(ny)))
                moved = True
        if not moved:
            break

    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    out_boxes: list[list[float]] = []
    for t in text_artists:
        bb = t.get_window_extent(renderer)
        out_boxes.append([round(float(bb.x0), 2), round(float(bb.y0), 2), round(float(bb.x1), 2), round(float(bb.y1), 2)])
    return out_boxes


# --------------------------------------------------------------- 主渲染入口

def render_map(
    spec: dict[str, Any],
    layers: Sequence[Any],
    output_path: str | Path,
    *,
    use_cartopy: bool = True,
    use_adjust_text: bool = True,
    write_spec_sidecar: bool = True,
) -> dict[str, Any]:
    """基于统一 ``LayoutSpec`` 无头渲染出版级 PNG/PDF 并写出 ``.spec.json`` 边车。

    不依赖 ``arcpy`` 或 ``.aprx``；缺失 ``cartopy`` / ``adjustText`` 时自动平滑回退。
    """
    import matplotlib  # type: ignore

    matplotlib.use("Agg", force=True)
    import matplotlib.pyplot as plt  # type: ignore
    from matplotlib.colors import BoundaryNorm, ListedColormap  # type: ignore
    from matplotlib.patches import Rectangle  # type: ignore

    spec_out = copy.deepcopy(spec)
    out_file = Path(output_path).expanduser()
    out_file.parent.mkdir(parents=True, exist_ok=True)

    renderer_spec = spec_out.setdefault("renderer", {})
    field = str(renderer_spec.get("field") or "")
    loaded = [_load_layer(item, default_field=field) for item in (layers or [])]
    if not loaded:
        raise ValueError("render_map 至少需要一个有效图层")

    primary = next((l for l in loaded if l.get("role") == "primary"), loaded[0])
    spec_out["primary_is_raster"] = bool(primary["kind"] == "raster")
    crs_meta = primary.get("crs") or spec_out.get("crs") or {}
    crs_obj = _parse_crs_obj(crs_meta)

    # 1) 中文字体保障
    title_font_pref = str((spec_out.get("title") or {}).get("font") or "")
    typo = select_cjk_font(title_font_pref)
    spec_out["typography"] = typo

    # 2) 页面与 DPI
    page = spec_out.get("page") or {"paper": "A4", "orientation": "portrait", "width_mm": 210.0, "height_mm": 297.0}
    page_w = float(page.get("width_mm") or 210.0)
    page_h = float(page.get("height_mm") or 297.0)
    dpi = int(spec_out.get("dpi") or 300)
    spec_out["dpi"] = dpi

    fig = plt.figure(figsize=(page_w / 25.4, page_h / 25.4), dpi=dpi, facecolor="#FFFFFF")

    # 3) 确定主图框与联合空间范围
    map_frame = spec_out.get("map_frame") or {"x": 10.0, "y": 14.0, "w": page_w - 20.0, "h": page_h - 36.0}
    frame_rect = [
        float(map_frame["x"]) / page_w,
        float(map_frame["y"]) / page_h,
        float(map_frame["w"]) / page_w,
        float(map_frame["h"]) / page_h,
    ]
    cartopy_proj = _try_cartopy_projection(crs_obj, allow_cartopy=use_cartopy)
    cartopy_used = False
    if cartopy_proj is not None:
        try:
            ax = fig.add_axes(frame_rect, projection=cartopy_proj, facecolor="#FFFFFF")
            cartopy_used = True
        except Exception:
            ax = fig.add_axes(frame_rect, facecolor="#FFFFFF")
    else:
        ax = fig.add_axes(frame_rect, facecolor="#FFFFFF")

    ext_all = facts_mod.union_extent(loaded)
    ext_cfg = spec_out.get("extent") or {}
    raw_pad = ext_cfg.get("padding")
    explicit_pad_override = "extent.padding" in ((spec_out.get("intent") or {}).get("overrides") or {})
    if primary["kind"] == "raster" and not explicit_pad_override and (raw_pad is None or abs(float(raw_pad) - 0.08) < 1e-9):
        pad_frac = 0.03
    else:
        pad_frac = float(raw_pad if raw_pad is not None else 0.08)
    dw = ext_all["width"] or 1.0
    dh = ext_all["height"] or 1.0
    xlim = (ext_all["xmin"] - dw * pad_frac, ext_all["xmax"] + dw * pad_frac)
    ylim = (ext_all["ymin"] - dh * pad_frac, ext_all["ymax"] + dh * pad_frac)
    if cartopy_used:
        try:
            ax.set_extent([xlim[0], xlim[1], ylim[0], ylim[1]], crs=cartopy_proj)
            ax.set_xlim(xlim)
            ax.set_ylim(ylim)
        except Exception:
            ax.set_xlim(xlim)
            ax.set_ylim(ylim)
    else:
        ax.set_xlim(xlim)
        ax.set_ylim(ylim)
        ax.set_aspect("equal", adjustable="box")

    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_edgecolor("#222222")
        spine.set_linewidth(0.8)

    # 4) 分级、配色与主图层渲染
    legend_entries: list[dict[str, Any]] = []
    applied_bounds: list[float] = []
    data_categories: list[str] = []
    precision = int((spec_out.get("legend") or {}).get("precision", 2))
    data_nature = str(renderer_spec.get("data_nature") or primary.get("data_nature") or "").upper()
    mode = str(renderer_spec.get("mode") or "")
    if not data_nature:
        if mode == "unique":
            data_nature = "CATEGORICAL"
        elif renderer_spec.get("norm_vcenter") is not None or str(renderer_spec.get("classification_method") or "") == "DivergingZeroCentered":
            data_nature = "DIVERGING"
        else:
            data_nature = "CONTINUOUS"

    # 渲染辅助/底图层先画
    context_layers = [l for l in loaded if l is not primary]
    for ctx in context_layers:
        if ctx["kind"] == "vector":
            for feat in ctx["features"]:
                gtype = str(feat["geometry"].get("type") or "")
                if "Polygon" in gtype:
                    _draw_polygon_feature(ax, feat["geometry"], facecolor="none", edgecolor="#666666", linewidth=0.6, alpha=0.8, zorder=3)
                elif "Line" in gtype:
                    coords = feat["geometry"].get("coordinates") or []
                    lines = [coords] if gtype == "LineString" else coords
                    for line in lines:
                        if len(line) >= 2:
                            arr = np.asarray(line, dtype=float)
                            ax.plot(arr[:, 0], arr[:, 1], color="#666666", linewidth=0.7, zorder=3)

    # 主图层渲染
    preferred_cmap = str(renderer_spec.get("cmap_name") or renderer_spec.get("color_ramp") or "")
    explicit_bounds = [float(x) for x in (renderer_spec.get("explicit_bounds") or renderer_spec.get("applied_bounds") or [])]

    if primary["kind"] == "raster":
        arr = np.asarray(primary["array"], dtype=float)
        valid_vals = arr[np.isfinite(arr)]
        p_ext = primary["extent"]
        im_extent = [p_ext["xmin"], p_ext["xmax"], p_ext["ymin"], p_ext["ymax"]]

        if data_nature == "CATEGORICAL":
            uniq = sorted(set(float(v) for v in np.unique(valid_vals))) if valid_vals.size else [1.0]
            data_categories = [str(int(round(v)) if abs(v - round(v)) < 1e-6 else v) for v in uniq]
            cmap_name, colors = color_metrics.pick_colorblind_safe_palette("categorical", len(uniq), preferred=preferred_cmap)
            cat_names = _parse_kv_map(renderer_spec.get("category_names"))
            cmap = ListedColormap(colors[: len(uniq)])
            boundaries = [u - 0.5 for u in uniq] + [uniq[-1] + 0.5]
            norm = BoundaryNorm(boundaries, len(uniq))
            ax.imshow(arr, extent=im_extent, origin="upper", cmap=cmap, norm=norm, interpolation="nearest", zorder=2)
            for code_str, col in zip(data_categories, colors):
                legend_entries.append({"code": code_str, "label": cat_names.get(code_str, code_str), "color": col})
            renderer_spec["cmap_name"] = cmap_name
            renderer_spec["cmap_type"] = "qualitative"
        else:
            zero_centered = (data_nature == "DIVERGING") or (renderer_spec.get("norm_vcenter") is not None)
            if len(explicit_bounds) >= 2:
                bounds = list(explicit_bounds)
                if zero_centered and not any(abs(b) < 1e-12 for b in bounds):
                    cls_res = design_mod.classify_values(valid_vals, method="diverging_zero_centered", k=max(4, len(bounds) - 1), zero_centered=True)
                    bounds = cls_res["bounds"]
            else:
                cls_method = str(renderer_spec.get("classification_method") or "auto")
                if cls_method == "DefinedInterval":
                    cls_method = "auto"
                cls_res = design_mod.classify_values(
                    valid_vals,
                    method=cls_method,
                    k=int(renderer_spec.get("class_count") or 5),
                    zero_centered=zero_centered,
                )
                bounds = cls_res["bounds"]
                if cls_res.get("zero_centered"):
                    data_nature = "DIVERGING"
                    renderer_spec["norm_vcenter"] = 0.0
            n_cls = max(1, len(bounds) - 1)
            pal_kind = "diverging" if data_nature == "DIVERGING" else "sequential"
            cmap_name, colors = color_metrics.pick_colorblind_safe_palette(pal_kind, n_cls, preferred=preferred_cmap)
            cmap = ListedColormap(colors[:n_cls])
            norm = BoundaryNorm(bounds, n_cls, clip=True)
            ax.imshow(arr, extent=im_extent, origin="upper", cmap=cmap, norm=norm, interpolation="nearest", zorder=2)
            applied_bounds = [float(b) for b in bounds]
            for i in range(n_cls):
                lo, hi = bounds[i], bounds[i + 1]
                legend_entries.append({
                    "code": f"class_{i + 1}",
                    "label": f"{_format_bound_value(lo, precision)} – {_format_bound_value(hi, precision)}",
                    "color": colors[i],
                })
            renderer_spec["cmap_name"] = cmap_name
            renderer_spec["cmap_type"] = "diverging" if pal_kind == "diverging" else "sequential"
    else:
        feats = primary["features"]
        target_field = field or str(primary.get("field") or "")
        if data_nature == "CATEGORICAL" and target_field:
            raw_cats = []
            for f in feats:
                v = (f.get("properties") or {}).get(target_field)
                if v is not None and str(v) not in raw_cats:
                    raw_cats.append(str(v))
            order = list(renderer_spec.get("category_order") or [])
            if order:
                ordered = [str(c) for c in order if str(c) in raw_cats] + [c for c in raw_cats if c not in order]
            else:
                ordered = raw_cats
            data_categories = list(ordered)
            cmap_name, colors = color_metrics.pick_colorblind_safe_palette("categorical", max(2, len(ordered)), preferred=preferred_cmap)
            cat_color_map = _parse_kv_map(renderer_spec.get("category_colors"))
            cat_names = _parse_kv_map(renderer_spec.get("category_names"))
            explicit_cat_colors = bool((spec_out.get("intent") or {}).get("category_colors"))
            candidate_by_cat = {cat: cat_color_map.get(cat, colors[i % len(colors)]) for i, cat in enumerate(ordered)}
            candidate_list = [candidate_by_cat[c] for c in ordered]
            # DAIR-560 §3.2：若自动配色未通过色盲 ΔE00 ≥ 15 校验，自动替换为 ColorBrewer/Okabe-Ito 色盲安全色板
            if not explicit_cat_colors and len(candidate_list) >= 2:
                cvd_ok, _ = color_metrics.is_colorblind_safe(candidate_list, min_delta_e=15.0)
                if not cvd_ok:
                    color_by_cat = {cat: colors[i % len(colors)] for i, cat in enumerate(ordered)}
                else:
                    color_by_cat = candidate_by_cat
            else:
                color_by_cat = candidate_by_cat
            for feat in feats:
                val = str((feat.get("properties") or {}).get(target_field, ""))
                fc = color_by_cat.get(val, renderer_spec.get("nodata_color", "#E8E8E8"))
                _draw_vector_generic(ax, feat["geometry"], color=fc)
            for cat in ordered:
                legend_entries.append({"code": cat, "label": cat_names.get(cat, cat), "color": color_by_cat[cat]})
            renderer_spec["cmap_name"] = cmap_name
            renderer_spec["cmap_type"] = "qualitative"
        elif target_field:
            vals = []
            for f in feats:
                v = (f.get("properties") or {}).get(target_field)
                if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v)):
                    vals.append(float(v))
            zero_centered = (data_nature == "DIVERGING") or (renderer_spec.get("norm_vcenter") is not None)
            if len(explicit_bounds) >= 2:
                bounds = list(explicit_bounds)
                if zero_centered and not any(abs(b) < 1e-12 for b in bounds):
                    cls_res = design_mod.classify_values(vals, method="diverging_zero_centered", k=max(4, len(bounds) - 1), zero_centered=True)
                    bounds = cls_res["bounds"]
            else:
                cls_method = str(renderer_spec.get("classification_method") or "auto")
                if cls_method == "DefinedInterval":
                    cls_method = "auto"
                cls_res = design_mod.classify_values(
                    vals,
                    method=cls_method,
                    k=int(renderer_spec.get("class_count") or 5),
                    zero_centered=zero_centered,
                )
                bounds = cls_res["bounds"]
                if cls_res.get("zero_centered"):
                    data_nature = "DIVERGING"
                    renderer_spec["norm_vcenter"] = 0.0
            n_cls = max(1, len(bounds) - 1)
            pal_kind = "diverging" if data_nature == "DIVERGING" else "sequential"
            cmap_name, colors = color_metrics.pick_colorblind_safe_palette(pal_kind, n_cls, preferred=preferred_cmap)
            applied_bounds = [float(b) for b in bounds]
            edges = np.asarray(bounds, dtype=float)
            for feat in feats:
                v = (feat.get("properties") or {}).get(target_field)
                if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(float(v)):
                    idx = int(np.searchsorted(edges[1:-1], float(v), side="right"))
                    idx = max(0, min(n_cls - 1, idx))
                    fc = colors[idx]
                else:
                    fc = str(renderer_spec.get("nodata_color") or "#E8E8E8")
                _draw_vector_generic(ax, feat["geometry"], color=fc)
            for i in range(n_cls):
                lo, hi = bounds[i], bounds[i + 1]
                legend_entries.append({
                    "code": f"class_{i + 1}",
                    "label": f"{_format_bound_value(lo, precision)} – {_format_bound_value(hi, precision)}",
                    "color": colors[i],
                })
            renderer_spec["cmap_name"] = cmap_name
            renderer_spec["cmap_type"] = "diverging" if pal_kind == "diverging" else "sequential"
        else:
            for feat in feats:
                _draw_vector_generic(ax, feat["geometry"], color="#4292C6")
            renderer_spec["cmap_name"] = "single"
            renderer_spec["cmap_type"] = "qualitative"

    # 5) 经纬网（Graticule）：只要有 CRS 且未显式关闭，投影与地理坐标系一律默认绘制经纬网与度标注
    cx = (ext_all["xmin"] + ext_all["xmax"]) / 2.0
    cy = (ext_all["ymin"] + ext_all["ymax"]) / 2.0
    gamma = design_mod.compute_meridian_convergence(crs_obj, center_xy=(cx, cy)) if crs_obj is not None else 0.0
    grat_cfg = spec_out.get("graticule") if isinstance(spec_out.get("graticule"), dict) else {}
    if grat_cfg.get("enabled") is False:
        graticule_on = False
    elif crs_obj is not None:
        graticule_on = True
    else:
        graticule_on = bool(grat_cfg.get("enabled", False))
    graticule_drawn = False
    if graticule_on:
        if cartopy_used:
            try:
                from matplotlib.ticker import MaxNLocator  # type: ignore

                gl = ax.gridlines(
                    draw_labels=True,
                    x_inline=False,
                    y_inline=False,
                    xpadding=4.0,
                    ypadding=4.0,
                    linewidth=0.5,
                    color="#7A7A7A",
                    alpha=0.55,
                    linestyle="--",
                )
                gl.top_labels = False
                gl.right_labels = False
                gl.left_labels = True
                gl.bottom_labels = True
                gl.rotate_labels = False
                gl.xlocator = MaxNLocator(4)
                gl.ylocator = MaxNLocator(4)
                gl.xlabel_style = {"size": 8.5, "color": "#3A3A3A"}
                gl.ylabel_style = {"size": 8.5, "color": "#3A3A3A"}
                graticule_drawn = True
            except Exception:
                graticule_drawn = _draw_pyproj_graticule(ax, crs_obj, xlim, ylim, font_pt=8.5)
        else:
            graticule_drawn = _draw_pyproj_graticule(ax, crs_obj, xlim, ylim, font_pt=8.5)
    spec_out["graticule_present"] = bool(graticule_drawn)
    spec_out["graticule"] = {"enabled": bool(graticule_on), "drawn": bool(graticule_drawn)}

    # 6) 多部件最大面注记 + adjustText / 内置确定性避让 + bbox 回传
    labels_cfg = spec_out.setdefault("labels", {})
    label_boxes: list[list[float]] = []
    adjust_text_used = False
    if labels_cfg.get("enabled") and primary["kind"] == "vector":
        label_field = str(labels_cfg.get("field") or primary.get("label_field") or "")
        if not label_field:
            # 寻找常见名称字段
            sample_props = (primary["features"][0].get("properties") or {}) if primary["features"] else {}
            for cand in ("name", "NAME", "county", "COUNTY", "label", "LABEL", "id", "ID"):
                if cand in sample_props:
                    label_field = cand
                    break
        if label_field:
            candidates = []
            for feat in primary["features"]:
                props = feat.get("properties") or {}
                txt = str(props.get(label_field) or "").strip()
                if not txt:
                    continue
                pt = _largest_part_label_point(feat.get("_geom_obj"), feat["geometry"])
                if pt is None:
                    continue
                rank_val = props.get(field) if field else None
                try:
                    score_rank = abs(float(rank_val)) if rank_val is not None else _geom_area_proxy(feat.get("_geom_obj"), feat["geometry"])
                except (TypeError, ValueError):
                    score_rank = _geom_area_proxy(feat.get("_geom_obj"), feat["geometry"])
                candidates.append((score_rank, txt, pt))
            candidates.sort(key=lambda item: -item[0])
            top_k = labels_cfg.get("top_k")
            if top_k is not None:
                candidates = candidates[: max(0, int(top_k))]
            font_pt = max(6.5, float(labels_cfg.get("font_pt") or 7.5))
            artists = [
                ax.text(
                    pt[0], pt[1], txt,
                    fontsize=font_pt, color="#1F1F1F", ha="center", va="center", zorder=8,
                    bbox={"boxstyle": "round,pad=0.12", "facecolor": "#FFFFFF", "edgecolor": "none", "alpha": 0.65},
                )
                for _rank, txt, pt in candidates
            ]
            if artists and bool(labels_cfg.get("repel", True)):
                if use_adjust_text:
                    try:
                        from adjustText import adjust_text  # type: ignore

                        adjust_text(artists, ax=ax, expand=(1.15, 1.25), only_move={"text": "xy"})
                        adjust_text_used = True
                    except Exception:
                        adjust_text_used = False
                label_boxes = _repel_labels_deterministic(fig, ax, artists)
            elif artists:
                fig.canvas.draw()
                rend = fig.canvas.get_renderer()
                for t in artists:
                    bb = t.get_window_extent(rend)
                    label_boxes.append([round(float(bb.x0), 2), round(float(bb.y0), 2), round(float(bb.x1), 2), round(float(bb.y1), 2)])
    labels_cfg["rendered_boxes"] = label_boxes
    labels_cfg["rendered_count"] = len(label_boxes)
    labels_cfg["adjust_text_used"] = adjust_text_used

    # 7) 标题与可选副标题
    title_cfg = spec_out.setdefault("title", {})
    title_text = str(title_cfg.get("text") or "").strip()
    subtitle_text = str(title_cfg.get("subtitle") or (spec_out.get("intent") or {}).get("subtitle") or "").strip()
    if subtitle_text:
        title_cfg["subtitle"] = subtitle_text
    if title_text:
        tbox = title_cfg.get("box") or {"x": 8.0, "y": page_h - 18.0, "w": page_w - 16.0, "h": 12.0}
        tx = (float(tbox["x"]) + float(tbox["w"]) / 2.0) / page_w
        title_bottom_mm = float(tbox["y"])
        title_h_mm = float(tbox["h"])
        frame_top_mm = float(map_frame["y"]) + float(map_frame["h"])
        ty_mm = title_bottom_mm + title_h_mm / 2.0
        sub_y_mm: float | None = None
        if subtitle_text:
            gap_below_title = title_bottom_mm - frame_top_mm
            if gap_below_title < 6.5:
                need = 6.5 - gap_below_title
                max_shift = max(0.0, page_h - 2.0 - (title_bottom_mm + title_h_mm))
                shift = min(need, max_shift)
                ty_mm += shift
                sub_y_mm = max(frame_top_mm + 3.0, (title_bottom_mm + shift + frame_top_mm) / 2.0)
            else:
                sub_y_mm = max(frame_top_mm + 3.0, (frame_top_mm + title_bottom_mm) / 2.0)
            title_cfg["subtitle_y_mm"] = round(float(sub_y_mm), 2)
        fig.text(
            tx, ty_mm / page_h, title_text,
            ha="center", va="center",
            fontsize=float(title_cfg.get("height_pt") or 16.0),
            fontweight="bold" if title_cfg.get("bold", True) else "normal",
            color="#111111",
            zorder=15,
        )
        if subtitle_text and sub_y_mm is not None:
            fig.text(
                tx, sub_y_mm / page_h, subtitle_text,
                ha="center", va="center",
                fontsize=10.5,
                color="#333333",
                zorder=15,
            )

    # 8) 指北针（按收敛角 γ 自动偏转并加注收敛角说明）
    na_cfg = spec_out.setdefault("north_arrow", {"needed": True})
    na_cfg["convergence_deg"] = round(float(gamma), 4)
    if na_cfg.get("angle_deg") is None:
        na_cfg["angle_deg"] = round(float(gamma), 4)
    is_proj_crs = bool(crs_obj is not None and crs_obj.is_projected)
    if na_cfg.get("needed", True):
        na_box = {
            "x": float(na_cfg.get("x", map_frame["x"] + map_frame["w"] - 18.0)),
            "y": float(na_cfg.get("y", map_frame["y"] + map_frame["h"] - 18.0)),
            "w": float(na_cfg.get("w", na_cfg.get("size_mm", 14.0)) or 14.0),
            "h": float(na_cfg.get("h", na_cfg.get("size_mm", 14.0)) or 14.0),
        }
        _draw_north_arrow(
            fig,
            na_box,
            page_w,
            page_h,
            angle_deg=float(na_cfg["angle_deg"]),
            gamma_deg=float(gamma),
            is_projected=is_proj_crs,
        )

    # 9) 比例尺（地理坐标系自动抑制，防止 H6）
    sb_cfg = spec_out.setdefault("scale_bar", {})
    is_geo = bool(crs_obj is not None and crs_obj.is_geographic)
    if is_geo and not sb_cfg.get("_force_metric_for_test", False):
        sb_cfg["visible"] = False
        sb_cfg["mode"] = sb_cfg.get("mode") or "graticule_interval"
    frame_w_mm = float(map_frame["w"])
    resolved_map_scale = float(sb_cfg.get("map_scale") or 0.0)
    if resolved_map_scale <= 0 and not is_geo and frame_w_mm > 0:
        resolved_map_scale = (xlim[1] - xlim[0]) * 1000.0 / frame_w_mm
        sb_cfg["map_scale"] = round(resolved_map_scale, 2)
    if sb_cfg.get("visible", False):
        # 用实测地图框比例尺计算精确整数比例尺
        map_scale = resolved_map_scale
        length_m = float(sb_cfg.get("length_m") or 0.0)
        if length_m <= 0 and map_scale > 0:
            length_m = design_mod.nice_length(frame_w_mm * 0.24 * map_scale / 1000.0)
            divs, div_m = design_mod.nice_division(length_m)
            sb_cfg["length_m"] = length_m
            sb_cfg["divisions"] = divs
            sb_cfg["division_m"] = div_m
            sb_cfg["units"] = "KILOMETERS" if length_m >= 10000 else "METERS"
            sb_cfg["unit_label"] = "千米" if length_m >= 10000 else "米"
            sb_cfg["bar_mm"] = round(length_m * 1000.0 / map_scale, 2)
        _draw_scale_bar(
            fig,
            {
                "x": float(sb_cfg.get("x", map_frame["x"] + 3.0)),
                "y": float(sb_cfg.get("y", map_frame["y"] + 3.0)),
                "w": float(sb_cfg.get("w", 55.0)),
                "h": float(sb_cfg.get("h", 10.0)),
            },
            page_w,
            page_h,
            length_m=float(sb_cfg.get("length_m", 0.0)),
            divisions=int(sb_cfg.get("divisions", 4) or 4),
            unit_label=str(sb_cfg.get("unit_label") or "米"),
            bar_mm=float(sb_cfg.get("bar_mm", 45.0) or 45.0),
            font_pt=max(8.5, float(sb_cfg.get("font_pt", 8.5) or 8.5)),
        )

    # 10) 图例
    lg_cfg = spec_out.setdefault("legend", {})
    if legend_entries and data_nature != "CATEGORICAL":
        lg_cfg["precision"] = _infer_display_precision([str(e.get("label") or "") for e in legend_entries])
    if lg_cfg.get("needed", bool(legend_entries)) and legend_entries:
        lg_box = {
            "x": float(lg_cfg.get("x", map_frame["x"] + map_frame["w"] - 42.0)),
            "y": float(lg_cfg.get("y", map_frame["y"] + 6.0)),
            "w": float(lg_cfg.get("w", lg_cfg.get("width_mm", 38.0)) or 38.0),
            "h": float(lg_cfg.get("h", lg_cfg.get("height_mm", 42.0)) or 42.0),
        }
        horizontal = str(lg_cfg.get("outside_side") or "") == "bottom" or str(lg_cfg.get("corner") or "") == "outside_bottom"
        drawn_lg_box = _draw_legend(
            fig,
            lg_box,
            page_w,
            page_h,
            entries=legend_entries,
            title=str(lg_cfg.get("title") or ""),
            font_pt=max(9.0, float(lg_cfg.get("font_pt", 9.0) or 9.0)),
            title_pt=max(10.5, float(lg_cfg.get("title_pt", 10.5) or 10.5)),
            horizontal=horizontal,
            border=bool(lg_cfg.get("border", False)),
            outside=bool(lg_cfg.get("outside", False)),
            map_frame_mm=map_frame,
        )
        lg_cfg["x"] = drawn_lg_box["x"]
        lg_cfg["y"] = drawn_lg_box["y"]
        lg_cfg["w"] = drawn_lg_box["w"]
        lg_cfg["h"] = drawn_lg_box["h"]
        lg_cfg["overlay_box"] = [drawn_lg_box["x"], drawn_lg_box["y"], drawn_lg_box["w"], drawn_lg_box["h"]]

    # 11) 可选附图（如南海诸岛 / 局部放大）
    inset_cfg = spec_out.get("inset")
    if isinstance(inset_cfg, dict) and inset_cfg:
        corner = str(inset_cfg.get("corner") or "bottom_left")
        iw, ih = 28.0, 32.0
        ix = map_frame["x"] + 3.0 if "left" in corner else map_frame["x"] + map_frame["w"] - iw - 3.0
        iy = map_frame["y"] + 15.0 if "bottom" in corner else map_frame["y"] + map_frame["h"] - ih - 3.0
        ax_in = fig.add_axes([ix / page_w, iy / page_h, iw / page_w, ih / page_h], facecolor="#F7FAFC", zorder=11)
        ax_in.set_xticks([])
        ax_in.set_yticks([])
        ax_in.text(0.5, 0.5, str(inset_cfg.get("label") or inset_cfg.get("region") or "附图"),
                   ha="center", va="center", fontsize=8.5, color="#333333")

    # 12) 独立底注带说明栏（数学基础三方互证：CRS + 比例尺 + 收敛角 + 分级法 + 来源备注）+ 可选审图号
    footer_parts: list[str] = []
    user_note = str(spec_out.get("note") or (spec_out.get("intent") or {}).get("note") or "").strip()
    crs_wkid = crs_meta.get("wkid") or crs_meta.get("epsg") or spec_out.get("crs_epsg")
    if "crs:" not in user_note.lower():
        if crs_wkid:
            footer_parts.append(f"CRS: EPSG:{crs_wkid}")
        elif crs_meta.get("name"):
            footer_parts.append(f"CRS: {crs_meta['name']}")
        elif crs_obj is not None:
            footer_parts.append(f"CRS: {crs_obj.name}")
    if sb_cfg.get("visible", False) and resolved_map_scale > 0:
        footer_parts.append(f"比例尺 1:{resolved_map_scale:,.0f}（米制）")
    elif sb_cfg.get("visible", False):
        footer_parts.append("比例尺模式: 米制")
    elif is_geo:
        footer_parts.append("比例尺模式: 经纬网度标注")
    if is_proj_crs or (not is_geo and crs_obj is not None):
        footer_parts.append(f"收敛角 γ={float(gamma):+.2f}°")
    cls_method_lbl = str(renderer_spec.get("classification_method") or "").strip()
    if cls_method_lbl and data_nature != "CATEGORICAL":
        if spec_out.get("series_id"):
            footer_parts.append(f"分级: 共享分级({cls_method_lbl})")
        else:
            footer_parts.append(f"分级: {cls_method_lbl}")
    if user_note:
        footer_parts.append(user_note)
    footer_text = " | ".join(p for p in footer_parts if p)
    approval = str(spec_out.get("approval_number") or "").strip()
    neat_y = float((spec_out.get("neatline") or {}).get("y", 4.0))
    footer_y = (neat_y + 1.5) / page_h
    spec_out["footer_y"] = round(float(footer_y), 6)
    if footer_text:
        if approval and len(footer_text) > 84:
            footer_text = footer_text[:81] + "..."
        fig.text(
            float(map_frame["x"]) / page_w,
            footer_y,
            footer_text,
            ha="left",
            va="bottom",
            fontsize=8.5,
            color="#333333",
            zorder=15,
        )
        spec_out["footer_note"] = footer_text
    if approval:
        fig.text(
            (float(map_frame["x"]) + float(map_frame["w"]) - 2.0) / page_w,
            footer_y,
            f"审图号：{approval}",
            ha="right",
            va="bottom",
            fontsize=8.5,
            color="#444444",
            zorder=15,
        )

    # 13) 记录图框像素范围与完整元数据，导出高分辨率图像
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()
    fb = ax.get_window_extent(rend)
    spec_out["map_frame_px"] = [round(float(fb.x0), 2), round(float(fb.y0), 2), round(float(fb.x1), 2), round(float(fb.y1), 2)]

    fig.savefig(str(out_file), dpi=dpi, facecolor="#FFFFFF")
    plt.close(fig)

    # 14) 回写规范化渲染元数据与数据校验和
    renderer_spec["data_nature"] = data_nature
    renderer_spec["legend_entries"] = legend_entries
    if applied_bounds:
        renderer_spec["applied_bounds"] = applied_bounds
    if data_categories:
        renderer_spec["data_categories"] = data_categories
    legend_colors = [str(e["color"]) for e in legend_entries if e.get("color")]
    if len(legend_colors) >= 2:
        _cvd_ok, _cvd_stats = color_metrics.is_colorblind_safe(legend_colors, min_delta_e=15.0)
        if _cvd_stats.get("min_delta_e") is not None:
            renderer_spec["palette_min_delta_e00"] = float(_cvd_stats["min_delta_e"])
    spec_out["crs"] = crs_meta
    spec_out["crs_epsg"] = crs_meta.get("wkid") or crs_meta.get("epsg")
    spec_out["backend"] = "python_cartopy" if cartopy_used else "python_matplotlib"
    spec_out["cartopy_used"] = cartopy_used
    spec_out["adjust_text_used"] = adjust_text_used
    spec_out["checksums"] = _compute_data_checksum(loaded)

    spec_path = out_file.with_suffix(".spec.json")
    if write_spec_sidecar:
        spec_path.write_text(json.dumps(spec_out, ensure_ascii=False, indent=2), encoding="utf-8")

    return {
        "output": str(out_file),
        "spec_path": str(spec_path) if write_spec_sidecar else "",
        "spec": spec_out,
        "backend": spec_out["backend"],
        "cartopy_used": cartopy_used,
        "adjust_text_used": adjust_text_used,
        "applied_bounds": list(applied_bounds),
        "label_boxes": label_boxes,
        "checksums": spec_out["checksums"],
        "size": out_file.stat().st_size if out_file.exists() else 0,
    }


def _draw_vector_generic(ax: Any, geom_dict: dict[str, Any], *, color: str) -> None:
    gtype = str(geom_dict.get("type") or "")
    if "Polygon" in gtype:
        _draw_polygon_feature(ax, geom_dict, facecolor=color)
    elif gtype == "LineString":
        arr = np.asarray(geom_dict.get("coordinates") or [], dtype=float)
        if arr.ndim == 2 and arr.shape[0] >= 2:
            ax.plot(arr[:, 0], arr[:, 1], color=color, linewidth=1.1, zorder=2)
    elif gtype == "MultiLineString":
        for line in geom_dict.get("coordinates") or []:
            arr = np.asarray(line, dtype=float)
            if arr.ndim == 2 and arr.shape[0] >= 2:
                ax.plot(arr[:, 0], arr[:, 1], color=color, linewidth=1.1, zorder=2)
    elif gtype == "Point":
        c = geom_dict.get("coordinates") or []
        if len(c) >= 2:
            ax.scatter([float(c[0])], [float(c[1])], color=color, s=24, edgecolors="#222222", linewidths=0.4, zorder=4)
    elif gtype == "MultiPoint":
        pts = np.asarray(geom_dict.get("coordinates") or [], dtype=float)
        if pts.ndim == 2 and pts.shape[0] >= 1:
            ax.scatter(pts[:, 0], pts[:, 1], color=color, s=24, edgecolors="#222222", linewidths=0.4, zorder=4)


def _parse_kv_map(raw: Any) -> dict[str, str]:
    if isinstance(raw, dict):
        return {str(k): str(v) for k, v in raw.items()}
    out: dict[str, str] = {}
    for pair in str(raw or "").split(";"):
        if ":" in pair:
            k, v = pair.split(":", 1)
            out[k.strip()] = v.strip()
    return out


# --------------------------------------------------------------- 多期小倍数图联动

def render_series_py(
    periods: Sequence[dict[str, Any]],
    *,
    series_id: str,
    field: str = "",
    classification: str = "auto",
    k: int | None = None,
    zero_centered: bool = False,
    explicit_bounds: Sequence[float] | str | None = None,
    color_ramp: str = "",
    note: str = "",
    legend_title: str = "",
    use_cartopy: bool = True,
    use_adjust_text: bool = True,
) -> dict[str, Any]:
    """渲染同一 ``series_id`` 的多期专题图，强制跨期共享唯一 ``applied_bounds``。

    Args:
        periods: 每期为 ``{"layers": [...], "output_path": ..., "intent": {...}, "hints": {...}}``。
        series_id: 系列标识，写入每张图的 ``spec["series_id"]`` 与 ``spec["renderer"]["series_id"]``。
    """
    if not periods:
        raise ValueError("periods 不能为空")

    # 0) 解析显式共享边界与共享元信息（尊重调用方显式 explicit_bounds/class_bounds，绝不覆盖）
    raw_explicit = explicit_bounds
    inferred_k = k
    inferred_ramp = str(color_ramp or "").strip()
    inferred_note = str(note or "").strip()
    inferred_lg_title = str(legend_title or "").strip()
    for item in periods:
        p_int = item.get("intent") or {}
        if not raw_explicit:
            raw_explicit = p_int.get("explicit_bounds") or p_int.get("class_bounds")
        if inferred_k is None and p_int.get("class_count"):
            try:
                inferred_k = int(p_int["class_count"])
            except (TypeError, ValueError):
                pass
        if not inferred_ramp and p_int.get("color_ramp"):
            inferred_ramp = str(p_int["color_ramp"]).strip()
        if not inferred_note and p_int.get("note"):
            inferred_note = str(p_int["note"]).strip()
        if not inferred_lg_title and p_int.get("legend_title"):
            inferred_lg_title = str(p_int["legend_title"]).strip()
    target_k = max(2, int(inferred_k or 5))
    parsed_explicit = design_mod._parse_class_bounds(raw_explicit)

    # 1) 汇总所有期的数值；若无显式边界则计算唯一全局分级边界
    shared_zero_centered = bool(zero_centered)
    if len(parsed_explicit) >= 2:
        shared_bounds = [float(b) for b in parsed_explicit]
        cls_method_name = "Manual"
        if shared_bounds[0] < 0.0 < shared_bounds[-1] and any(abs(b) < 1e-12 for b in shared_bounds):
            shared_zero_centered = True
    else:
        series_arrays: list[np.ndarray] = []
        for item in periods:
            p_field = str((item.get("intent") or {}).get("field") or field or "")
            loaded = [_load_layer(lyr, default_field=p_field) for lyr in (item.get("layers") or [])]
            primary = next((l for l in loaded if l.get("role") == "primary"), loaded[0])
            if primary["kind"] == "raster":
                arr = np.asarray(primary["array"], dtype=float)
                series_arrays.append(arr[np.isfinite(arr)])
            else:
                tf = p_field or primary.get("field") or ""
                vals = [
                    float((f.get("properties") or {})[tf])
                    for f in primary["features"]
                    if tf and isinstance((f.get("properties") or {}).get(tf), (int, float))
                    and not isinstance((f.get("properties") or {}).get(tf), bool)
                    and math.isfinite(float((f.get("properties") or {})[tf]))
                ]
                if vals:
                    series_arrays.append(np.asarray(vals, dtype=float))

        shared = design_mod.compute_shared_series_bounds(
            series_arrays, method=classification, k=target_k, zero_centered=zero_centered
        )
        shared_bounds = [float(b) for b in shared["bounds"]]
        cls_method_name = str(shared.get("method") or classification or "auto")
        shared_zero_centered = bool(shared.get("zero_centered"))

    # 2) 用同一 shared_bounds 逐期设计并渲染
    results: list[dict[str, Any]] = []
    total_periods = len(periods)
    lo_str = _format_bound_value(shared_bounds[0], 2)
    hi_str = _format_bound_value(shared_bounds[-1], 2)
    n_classes = max(1, len(shared_bounds) - 1)
    if not inferred_note:
        inferred_note = f"{total_periods}期统一{n_classes}级（{cls_method_name}，全局值域{lo_str}–{hi_str}）"
    if not inferred_ramp and not shared_zero_centered:
        inferred_ramp = "YlGnBu"
    for idx, item in enumerate(periods, start=1):
        intent = copy.deepcopy(dict(item.get("intent") or {}))
        p_field = str(intent.get("field") or field or "")
        intent["series_id"] = series_id
        intent["class_bounds"] = list(shared_bounds)
        intent["class_count"] = n_classes
        if inferred_ramp and not str(intent.get("color_ramp") or "").strip():
            intent["color_ramp"] = inferred_ramp
        if inferred_note and not str(intent.get("note") or "").strip():
            intent["note"] = inferred_note
        if inferred_lg_title and not str(intent.get("legend_title") or "").strip():
            intent["legend_title"] = inferred_lg_title
        if not str(intent.get("subtitle") or "").strip():
            intent["subtitle"] = (
                f"第 {idx}/{total_periods} 期 · {total_periods} 期统一共享分级"
                f"（{cls_method_name}，全局值域 {lo_str}–{hi_str}）"
            )
        if shared_zero_centered:
            intent["diverging_center"] = 0.0
            intent.setdefault("data_nature", "DIVERGING")
        facts = item.get("facts") or collect_facts_py(item.get("layers") or [], field=p_field)
        profile = load_profile(intent.get("style_profile"))
        hints = dict(item.get("hints") or {})
        hints["series_id"] = series_id
        hints["colorbar_bounds"] = list(shared_bounds)
        hints["class_count"] = n_classes
        spec = design_mod.design_layout(facts, intent, profile=profile, hints=hints)
        spec["dpi"] = int(intent.get("dpi") or 300)
        spec.setdefault("renderer", {})["classification_method"] = cls_method_name
        res = render_map(
            spec,
            item.get("layers") or [],
            item["output_path"],
            use_cartopy=use_cartopy,
            use_adjust_text=use_adjust_text,
            write_spec_sidecar=True,
        )
        results.append(res)

    return {
        "series_id": series_id,
        "shared_bounds": shared_bounds,
        "classification_method": cls_method_name,
        "count": len(results),
        "maps": results,
    }


__all__ = [
    "select_cjk_font",
    "collect_facts_py",
    "render_map",
    "render_series_py",
]
