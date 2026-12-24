# -*- coding: utf-8 -*-
"""云原生与企业级数据接入 B（P4-1b）：COG / STAC / OGC API Features / PostGIS / 境内地理编码。

设计硬边界：
1. **模块顶层零重依赖**：绝不在顶层 import ``rasterio`` / ``httpx`` / ``psycopg`` /
   ``psycopg2`` / ``pyproj`` / ``shapely`` / ``numpy``，全部在函数体内延迟导入；
2. **整型栅格一律 NEAREST**：``read_cog_window`` 严禁对整型/分类栅格使用双线性或三次卷积，
   并严格保留 ``nodata``；
3. **PostGIS 只读 Fail-Closed & 凭据脱敏**：任何非单条 ``SELECT``/``WITH`` 或含写/管理关键字
   的 SQL 一律拒绝；所有报错文本严禁泄露 DSN 密码或地理编码 ``api_key``；
4. **中国坐标系口径透明**：天地图标明 ``EPSG:4490``，高德标明 ``GCJ-02`` 与纠偏提示。
"""

from __future__ import annotations

import datetime as _dt
import decimal
import json
import math
import os
import re
import warnings
from pathlib import Path
from typing import Any, Literal, Mapping, Sequence
from urllib.parse import quote, urljoin, urlsplit

from .cloud_native import _strip_leading_comments, _strip_sql_comments_and_strings
from .csv_points import IngestError

MISSING_RASTERIO_MSG = "读取/裁剪 COG 需安装可选依赖 [cloud]/[gdal]（rasterio）"
MISSING_HTTPX_MSG = "访问 STAC / OGC API / 地理编码需安装可选依赖 httpx"
MISSING_PSYCOPG_MSG = "PostGIS 直连需安装可选依赖 [cloud]（psycopg 或 psycopg2）"

READONLY_SQL_ERROR_MSG = "PostGIS 仅允许只读 SELECT/WITH 查询"

AMAP_GCJ02_WARNING = (
    "高德坐标为 GCJ-02 加密坐标，与 WGS84/CGCS2000 叠加前请使用模块 C5 `gcj02_to_wgs84` 纠偏"
)

_INT_DTYPES = frozenset(
    {
        "bool",
        "int8",
        "uint8",
        "int16",
        "uint16",
        "int32",
        "uint32",
        "int64",
        "uint64",
    }
)
_SUPPORTED_RESAMPLING = frozenset(
    {"auto", "nearest", "bilinear", "cubic", "average", "mode", "max", "min"}
)

_POSTGIS_READONLY_START_RE = re.compile(r"^\s*(SELECT|WITH)\b", re.IGNORECASE)
_POSTGIS_FORBIDDEN_SQL_RE = re.compile(
    r"\b("
    r"INSERT|UPDATE|DELETE|DROP|ALTER|CREATE|TRUNCATE|COPY|GRANT|REVOKE|"
    r"VACUUM|CALL|DO|EXEC|EXECUTE|SET|RESET|MERGE"
    r")\b",
    re.IGNORECASE,
)

_URL_SECRET_RE = re.compile(r"(://[^:/@\s]+:)([^@\s]+)(@)")
_KV_SECRET_RE = re.compile(
    r"(?i)\b(password|passwd|pwd)\s*=\s*('(?:''|[^'])*'|\"(?:\"\"|[^\"])*\"|\S+)"
)
_QUERY_KEY_RE = re.compile(r"(?i)([?&](?:tk|key|api_key|apikey|token)=)([^&\s]+)")
_WKT_SRID_RE = re.compile(r"^\s*SRID\s*=\s*\d+\s*;\s*", re.IGNORECASE)
_WKT_TYPE_RE = re.compile(r"^\s*([A-Z]+)\s*(?:\(\s*(.*)\s*\)|EMPTY)\s*$", re.IGNORECASE | re.DOTALL)


# ------------------------------------------------------------------ 通用辅助
def _redact_dsn(text: str, dsn: str = "") -> str:
    """将报错或日志中的 DSN 密码脱敏为 ``***``。"""
    out = str(text or "")
    if dsn:
        secrets: list[str] = []
        try:
            parsed = urlsplit(dsn)
            if parsed.password:
                secrets.append(parsed.password)
        except ValueError:
            pass
        for match in _KV_SECRET_RE.finditer(dsn):
            val = match.group(2).strip().strip("'\"")
            if val:
                secrets.append(val)
        for secret in sorted(set(secrets), key=len, reverse=True):
            out = out.replace(secret, "***")
            encoded = quote(secret, safe="")
            if encoded != secret:
                out = out.replace(encoded, "***")
    out = _URL_SECRET_RE.sub(r"\1***\3", out)
    out = _KV_SECRET_RE.sub(r"\1=***", out)
    return out


def _redact_api_key(text: str, api_key: str = "") -> str:
    """将报错文本中的地理编码 API Key 脱敏为 ``***``。"""
    out = str(text or "")
    if api_key:
        out = out.replace(api_key, "***")
        encoded = quote(api_key, safe="")
        if encoded != api_key:
            out = out.replace(encoded, "***")
    out = _QUERY_KEY_RE.sub(r"\1***", out)
    return out


def _validate_bbox(bbox: Sequence[float]) -> tuple[float, float, float, float]:
    if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
        raise IngestError(f"bbox 必须包含 4 个数值 [minx, miny, maxx, maxy]，收到：{bbox!r}")
    try:
        minx, miny, maxx, maxy = (float(v) for v in bbox)
    except (TypeError, ValueError) as exc:
        raise IngestError(f"bbox 坐标必须为数字：{bbox!r}") from exc
    if not all(math.isfinite(v) for v in (minx, miny, maxx, maxy)):
        raise IngestError(f"bbox 坐标包含非有限值：{bbox!r}")
    if minx >= maxx or miny >= maxy:
        raise IngestError(f"bbox 必须满足 minx < maxx 且 miny < maxy：{bbox!r}")
    return minx, miny, maxx, maxy


def _source_stem(source: str) -> str:
    if "://" in source:
        path_part = urlsplit(source).path
        return Path(path_part).stem or path_part.strip("/") or source
    return Path(source).stem or source


def _json_safe(value: Any) -> Any:
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, decimal.Decimal):
        num = float(value)
        return num if math.isfinite(num) else None
    if isinstance(value, (bytes, bytearray, memoryview)):
        return f"<bytes:{len(value)}>"
    if isinstance(value, (_dt.datetime, _dt.date, _dt.time)):
        return value.isoformat()
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    return str(value)


def _normalize_nodata(value: Any) -> int | float | None:
    if value is None:
        return None
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, int):
        return value
    try:
        fval = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(fval):
        return None
    return fval


def _register_record(
    catalog: Any,
    record_kwargs: dict[str, Any],
    *,
    source: str,
    license_tag: str,
    extra: dict[str, Any] | None = None,
) -> Any:
    from ..datacatalog.store import DatasetRecord
    from . import register_dataset

    rec = DatasetRecord(**record_kwargs)
    return register_dataset(
        catalog,
        rec,
        source=source,
        license=license_tag,
        extra=extra,
    )


def _split_top_level(text: str) -> list[str]:
    parts: list[str] = []
    depth = 0
    start = 0
    for idx, ch in enumerate(text):
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
        elif ch == "," and depth == 0:
            chunk = text[start:idx].strip()
            if chunk:
                parts.append(chunk)
            start = idx + 1
    tail = text[start:].strip()
    if tail:
        parts.append(tail)
    return parts


def _parse_wkt_coords(text: str) -> list[list[float]]:
    coords: list[list[float]] = []
    for item in text.split(","):
        nums = [float(tok) for tok in item.strip().split()]
        if len(nums) >= 2:
            coords.append(nums[:3] if len(nums) >= 3 else nums[:2])
    return coords


def _parse_wkt_to_geojson(wkt: str) -> dict[str, Any]:
    """轻量 WKT → GeoJSON 解析（先尝试 shapely，缺失时回退标准库支持基础几何）。"""
    cleaned = _WKT_SRID_RE.sub("", wkt).strip()
    try:
        from shapely import wkt as shapely_wkt  # type: ignore[import-not-found]

        return dict(shapely_wkt.loads(cleaned).__geo_interface__)
    except ImportError:
        pass

    match = _WKT_TYPE_RE.match(cleaned)
    if not match:
        raise IngestError(f"无法解析 WKT 几何：{cleaned[:80]}")
    gtype = match.group(1).upper()
    body = match.group(2)
    if body is None:
        return {"type": gtype.title(), "coordinates": []}

    if gtype == "POINT":
        pts = _parse_wkt_coords(body)
        if not pts:
            raise IngestError(f"无效 POINT WKT：{cleaned[:80]}")
        return {"type": "Point", "coordinates": pts[0]}
    if gtype == "LINESTRING":
        return {"type": "LineString", "coordinates": _parse_wkt_coords(body)}
    if gtype == "POLYGON":
        rings = [_parse_wkt_coords(r.strip().strip("()")) for r in _split_top_level(body)]
        return {"type": "Polygon", "coordinates": rings}
    if gtype == "MULTIPOINT":
        pts = [_parse_wkt_coords(p.strip().strip("()"))[0] for p in _split_top_level(body)]
        return {"type": "MultiPoint", "coordinates": pts}
    if gtype == "MULTILINESTRING":
        lines = [_parse_wkt_coords(ln.strip().strip("()")) for ln in _split_top_level(body)]
        return {"type": "MultiLineString", "coordinates": lines}
    if gtype == "MULTIPOLYGON":
        polys = [
            [_parse_wkt_coords(r.strip().strip("()")) for r in _split_top_level(poly.strip().strip("()"))]
            for poly in _split_top_level(body)
        ]
        return {"type": "MultiPolygon", "coordinates": polys}
    raise IngestError(f"暂不支持的 WKT 几何类型（安装 shapely 可扩展支持）：{gtype}")


def _to_geojson_geometry(raw: Any) -> dict[str, Any] | None:
    if raw is None:
        return None
    if isinstance(raw, dict):
        if "type" in raw and ("coordinates" in raw or "geometries" in raw):
            return raw
        raise IngestError(f"不支持的 GeoJSON 几何对象：{list(raw.keys())}")
    if isinstance(raw, str):
        stripped = raw.strip()
        if not stripped:
            return None
        if stripped.startswith("{"):
            try:
                parsed = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise IngestError(f"ST_AsGeoJSON 解析失败：{exc}") from exc
            if not isinstance(parsed, dict) or "type" not in parsed:
                raise IngestError("ST_AsGeoJSON 结果不是合法 GeoJSON 对象")
            return parsed
        return _parse_wkt_to_geojson(stripped)
    raise IngestError(f"无法将列值转换为 GeoJSON 几何：{type(raw).__name__}")


def _extract_crs_wkid(crs_obj: Any) -> tuple[str, int | None]:
    if crs_obj is None:
        return "", None
    wkid = crs_obj.to_epsg()
    if wkid is not None:
        return f"EPSG:{int(wkid)}", int(wkid)
    return str(crs_obj.to_string()), None


# ------------------------------------------------------------ 1. COG 窗口读取
def describe_cog(source: str | Path) -> dict[str, Any]:
    """读取 COG / GeoTIFF 的概览金字塔、分块布局、CRS、波段、dtype、NoData 与范围。"""
    try:
        import rasterio  # type: ignore[import-not-found]
    except ImportError as exc:
        raise IngestError(MISSING_RASTERIO_MSG) from exc

    source_str = str(source)
    if "://" not in source_str and not Path(source_str).is_file():
        raise IngestError(f"栅格文件不存在：{source_str}")

    try:
        with rasterio.open(source_str) as ds:
            block_shapes = [[int(h), int(w)] for h, w in (ds.block_shapes or [])]
            is_tiled = bool(ds.profile.get("tiled", False))
            overviews = {int(b): [int(f) for f in ds.overviews(b)] for b in ds.indexes}
            has_overviews = any(bool(levels) for levels in overviews.values())
            single_block = bool(
                block_shapes
                and block_shapes[0][0] >= int(ds.height)
                and block_shapes[0][1] >= int(ds.width)
            )
            is_cog_layout = bool(is_tiled and (has_overviews or single_block))
            crs_name, wkid = _extract_crs_wkid(ds.crs)
            bounds = [
                float(ds.bounds.left),
                float(ds.bounds.bottom),
                float(ds.bounds.right),
                float(ds.bounds.top),
            ]
            res = ds.res
            cell_size = float(res[0]) if res else None
            nodata = _normalize_nodata(ds.nodata)
            dtypes = [str(dt) for dt in ds.dtypes]
            primary_dtype = dtypes[0] if dtypes else ""
            extra = {
                "format": "cog" if is_cog_layout else "geotiff",
                "is_tiled": is_tiled,
                "is_cog_layout": is_cog_layout,
                "band_count": int(ds.count),
                "dtypes": dtypes,
                "block_shapes": block_shapes,
                "overviews": overviews,
            }
            return {
                "path": source_str,
                "kind": "raster",
                "container": "",
                "name": _source_stem(source_str),
                "crs_name": crs_name,
                "wkid": wkid,
                "geom_type": "",
                "feature_count": None,
                "extent": bounds,
                "fields": [],
                "bounds": bounds,
                "width": int(ds.width),
                "height": int(ds.height),
                "band_count": int(ds.count),
                "dtype": primary_dtype,
                "dtypes": dtypes,
                "nodata": nodata,
                "cell_size": cell_size,
                "is_tiled": is_tiled,
                "block_shapes": block_shapes,
                "overviews": overviews,
                "is_cog_layout": is_cog_layout,
                "raster": {
                    "band_count": int(ds.count),
                    "cell_size": cell_size,
                    "min": None,
                    "max": None,
                    "mean": None,
                    "nodata": None if nodata is None else float(nodata),
                    "width": int(ds.width),
                    "height": int(ds.height),
                    "extra": extra,
                },
                "extra": extra,
            }
    except IngestError:
        raise
    except Exception as exc:
        raise IngestError(f"读取 COG 元数据失败：{source_str}：{exc}") from exc


def read_cog_window(
    source: str | Path,
    bbox: Sequence[float],
    out_tif: str | Path,
    *,
    bbox_crs: str | int = "EPSG:4326",
    target_crs: str | int | None = None,
    bands: Sequence[int] | None = None,
    resampling: str = "auto",
    catalog: Any = None,
    source_tag: str = "cloud",
    license_tag: str = "unknown",
) -> dict[str, Any]:
    """按 ``bbox`` 窗口按需读取 COG 并写入本地 GeoTIFF（绝不整景读入内存）。"""
    bbox_vals = _validate_bbox(bbox)
    resampling_req = str(resampling or "auto").strip().lower()
    if resampling_req not in _SUPPORTED_RESAMPLING:
        raise IngestError(
            f"不支持的重采样方法：{resampling!r}（可选：{'/'.join(sorted(_SUPPORTED_RESAMPLING))}）"
        )

    try:
        import rasterio  # type: ignore[import-not-found]
        from rasterio.crs import CRS  # type: ignore[import-not-found]
        from rasterio.enums import Resampling  # type: ignore[import-not-found]
        from rasterio.warp import (  # type: ignore[import-not-found]
            calculate_default_transform,
            reproject,
            transform_bounds,
        )
        from rasterio.windows import Window, from_bounds  # type: ignore[import-not-found]
    except ImportError as exc:
        raise IngestError(MISSING_RASTERIO_MSG) from exc

    source_str = str(source)
    if "://" not in source_str and not Path(source_str).is_file():
        raise IngestError(f"栅格文件不存在：{source_str}")

    out_path = Path(out_tif)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    warnings_list: list[str] = []

    try:
        with rasterio.open(source_str) as ds:
            if bands is None:
                selected_bands = [int(b) for b in ds.indexes]
            else:
                selected_bands = [int(b) for b in bands]
                if not selected_bands:
                    raise IngestError("bands 不能为空")
                valid = set(ds.indexes)
                bad = [b for b in selected_bands if b not in valid]
                if bad:
                    raise IngestError(f"波段编号超出范围 {sorted(valid)}：{bad}")

            selected_dtypes = [str(ds.dtypes[b - 1]).lower() for b in selected_bands]
            has_int_band = any(dt in _INT_DTYPES for dt in selected_dtypes)

            if has_int_band:
                if resampling_req in {"auto", "nearest"}:
                    resampling_used = "nearest"
                else:
                    resampling_used = "nearest"
                    msg = (
                        f"整型/分类栅格（{','.join(sorted(set(selected_dtypes)))}）禁用 "
                        f"{resampling_req} 重采样，已强制回退为 nearest 以保留离散分类码"
                    )
                    warnings_list.append(msg)
                    warnings.warn(msg, UserWarning, stacklevel=2)
            else:
                resampling_used = "bilinear" if resampling_req == "auto" else resampling_req

            resampling_enum = getattr(Resampling, resampling_used)

            src_bbox_crs = CRS.from_user_input(bbox_crs)
            if ds.crs is not None and src_bbox_crs != ds.crs:
                minx, miny, maxx, maxy = transform_bounds(
                    src_bbox_crs, ds.crs, *bbox_vals, densify_pts=21
                )
            else:
                minx, miny, maxx, maxy = bbox_vals

            raw_win = from_bounds(minx, miny, maxx, maxy, transform=ds.transform)
            full_win = Window(0, 0, ds.width, ds.height)
            try:
                clipped = raw_win.intersection(full_win)
            except Exception as exc:
                raise IngestError(f"查询 bbox 与源栅格范围不相交：{bbox_vals}") from exc

            win = clipped.round_offsets().round_lengths()
            try:
                win = win.intersection(full_win)
            except Exception as exc:
                raise IngestError(f"查询 bbox 与源栅格范围不相交：{bbox_vals}") from exc
            if win.width <= 0 or win.height <= 0:
                raise IngestError(f"查询 bbox 落在源栅格范围之外：{bbox_vals}")

            data = ds.read(selected_bands, window=win)
            win_transform = ds.window_transform(win)
            nodata_raw = ds.nodata
            nodata = _normalize_nodata(nodata_raw)
            out_crs = ds.crs
            out_transform = win_transform
            out_data = data
            reprojected = False

            if target_crs is not None:
                dst_crs = CRS.from_user_input(target_crs)
                if ds.crs is None:
                    raise IngestError("源栅格缺少 CRS，无法重投影到 target_crs")
                if dst_crs != ds.crs:
                    win_bounds = rasterio.windows.bounds(win, ds.transform)
                    dst_transform, dst_width, dst_height = calculate_default_transform(
                        ds.crs,
                        dst_crs,
                        int(win.width),
                        int(win.height),
                        *win_bounds,
                    )
                    import numpy as np  # type: ignore[import-not-found]

                    fill_val = nodata_raw if nodata_raw is not None else 0
                    dst_arr = np.full(
                        (len(selected_bands), int(dst_height), int(dst_width)),
                        fill_val,
                        dtype=data.dtype,
                    )
                    reproject(
                        source=data,
                        destination=dst_arr,
                        src_transform=win_transform,
                        src_crs=ds.crs,
                        dst_transform=dst_transform,
                        dst_crs=dst_crs,
                        src_nodata=nodata_raw,
                        dst_nodata=nodata_raw,
                        resampling=resampling_enum,
                    )
                    out_data = dst_arr
                    out_transform = dst_transform
                    out_crs = dst_crs
                    reprojected = True

            out_count, out_height, out_width = (
                int(out_data.shape[0]),
                int(out_data.shape[1]),
                int(out_data.shape[2]),
            )
            profile: dict[str, Any] = {
                "driver": "GTiff",
                "height": out_height,
                "width": out_width,
                "count": out_count,
                "dtype": out_data.dtype,
                "crs": out_crs,
                "transform": out_transform,
                "nodata": nodata_raw,
                "compress": "deflate",
            }
            with rasterio.open(str(out_path), "w", **profile) as dst:
                dst.write(out_data)
                out_bounds = [
                    float(dst.bounds.left),
                    float(dst.bounds.bottom),
                    float(dst.bounds.right),
                    float(dst.bounds.top),
                ]
                cell_size = float(dst.res[0]) if dst.res else None

            out_crs_name, out_wkid = _extract_crs_wkid(out_crs)
            win_info = {
                "col_off": int(win.col_off),
                "row_off": int(win.row_off),
                "width": int(win.width),
                "height": int(win.height),
            }
    except IngestError:
        raise
    except Exception as exc:
        raise IngestError(f"COG 窗口读取失败：{source_str}：{exc}") from exc

    if catalog is not None:
        stat = out_path.stat()
        _register_record(
            catalog,
            {
                "path": str(out_path),
                "kind": "raster",
                "container": "",
                "name": out_path.stem,
                "mtime": stat.st_mtime,
                "size": stat.st_size,
                "crs_name": out_crs_name,
                "wkid": out_wkid,
                "extent": out_bounds,
                "raster": {
                    "band_count": out_count,
                    "cell_size": cell_size,
                    "min": None,
                    "max": None,
                    "mean": None,
                    "nodata": None if nodata is None else float(nodata),
                    "width": out_width,
                    "height": out_height,
                    "extra": {
                        "format": "geotiff",
                        "origin": source_str,
                        "resampling": resampling_used,
                        "window": win_info,
                    },
                },
            },
            source=source_tag,
            license_tag=license_tag,
            extra={
                "format": "geotiff",
                "origin": source_str,
                "resampling_used": resampling_used,
                "warnings": warnings_list,
            },
        )

    return {
        "output": str(out_path),
        "source": source_str,
        "bbox": list(bbox_vals),
        "bbox_crs": str(bbox_crs),
        "crs_name": out_crs_name,
        "wkid": out_wkid,
        "width": out_width,
        "height": out_height,
        "band_count": out_count,
        "bands": selected_bands,
        "dtype": str(out_data.dtype),
        "nodata": nodata,
        "resampling_requested": resampling_req,
        "resampling_used": resampling_used,
        "warnings": warnings_list,
        "bounds": out_bounds,
        "window": win_info,
        "reprojected": reprojected,
        "registered": catalog is not None,
    }


# ------------------------------------------------------------ 2. STAC 目录检索
def _is_cog_or_tiff_asset(meta: Mapping[str, Any]) -> bool:
    href = str(meta.get("href") or "").strip()
    if not href:
        return False
    media_type = str(meta.get("type") or "").lower()
    if "image/tiff" in media_type:
        return True
    path_lower = urlsplit(href).path.lower()
    return path_lower.endswith((".tif", ".tiff"))


def search_stac_catalog(
    endpoint: str,
    *,
    collections: Sequence[str] | None = None,
    bbox: Sequence[float] | None = None,
    datetime_range: str | None = None,
    query: Mapping[str, Any] | None = None,
    limit: int = 20,
    timeout: float = 20.0,
    client: Any = None,
) -> dict[str, Any]:
    """向标准 STAC API ``/search`` 发起只读检索并提取影像项与 COG asset href。"""
    base = str(endpoint or "").strip().rstrip("/")
    if not base:
        raise IngestError("STAC endpoint 不能为空")
    limit_int = int(limit)
    if limit_int <= 0:
        raise IngestError(f"limit 必须为正整数，收到：{limit}")

    payload: dict[str, Any] = {"limit": limit_int}
    if collections:
        payload["collections"] = [str(c) for c in collections]
    if bbox is not None:
        payload["bbox"] = list(_validate_bbox(bbox))
    if datetime_range:
        payload["datetime"] = str(datetime_range)
    if query:
        payload["query"] = dict(query)

    search_url = f"{base}/search"
    try:
        import httpx  # type: ignore[import-not-found]
    except ImportError as exc:
        if client is None:
            raise IngestError(MISSING_HTTPX_MSG) from exc
        httpx = None  # type: ignore[assignment]

    try:
        if client is not None:
            resp = client.post(search_url, json=payload)
        else:
            with httpx.Client(timeout=float(timeout)) as http_client:
                resp = http_client.post(search_url, json=payload)
        resp.raise_for_status()
        data = resp.json()
    except Exception as exc:
        raise IngestError(f"STAC 检索失败（{search_url}）：{exc}") from None

    if not isinstance(data, dict):
        raise IngestError("STAC 响应不是 JSON 对象")

    features = data.get("features") or []
    items: list[dict[str, Any]] = []
    for feat in features:
        if not isinstance(feat, dict):
            continue
        props = feat.get("properties") if isinstance(feat.get("properties"), dict) else {}
        assets_raw = feat.get("assets") if isinstance(feat.get("assets"), dict) else {}
        cog_assets: dict[str, dict[str, Any]] = {}
        for key, meta in assets_raw.items():
            if not isinstance(meta, dict) or not _is_cog_or_tiff_asset(meta):
                continue
            cog_assets[str(key)] = {
                "href": str(meta["href"]),
                "type": str(meta.get("type") or ""),
                "title": str(meta.get("title") or ""),
                "roles": [str(r) for r in (meta.get("roles") or [])],
            }
        items.append(
            {
                "id": str(feat.get("id") or ""),
                "collection": str(feat.get("collection") or ""),
                "datetime": str(props.get("datetime") or props.get("start_datetime") or ""),
                "bbox": feat.get("bbox"),
                "cloud_cover": props.get("eo:cloud_cover"),
                "assets": cog_assets,
            }
        )

    return {
        "endpoint": base,
        "search_url": search_url,
        "count": len(items),
        "number_matched": data.get("numberMatched"),
        "items": items,
    }


# ------------------------------------------------------ 3. OGC API Features 直连
def query_ogc_api_features(
    endpoint: str,
    collection: str,
    *,
    bbox: Sequence[float] | None = None,
    limit: int = 1000,
    max_pages: int = 10,
    out_geojson: str | Path | None = None,
    timeout: float = 20.0,
    catalog: Any = None,
    license_tag: str = "unknown",
    client: Any = None,
) -> dict[str, Any]:
    """沿 ``rel="next"`` 分页只读抓取 OGC API Features 集合，可选落盘并登记 catalog。"""
    base = str(endpoint or "").strip().rstrip("/")
    coll = str(collection or "").strip()
    if not base or not coll:
        raise IngestError("OGC API endpoint 与 collection 均不能为空")
    limit_int = int(limit)
    max_pages_int = int(max_pages)
    if limit_int <= 0 or max_pages_int <= 0:
        raise IngestError("limit 与 max_pages 必须为正整数")

    params_first: dict[str, Any] = {"limit": limit_int}
    if bbox is not None:
        bbox_vals = _validate_bbox(bbox)
        params_first["bbox"] = ",".join(str(v) for v in bbox_vals)

    first_url = f"{base}/collections/{quote(coll, safe='')}/items"

    try:
        import httpx  # type: ignore[import-not-found]
    except ImportError as exc:
        if client is None:
            raise IngestError(MISSING_HTTPX_MSG) from exc
        httpx = None  # type: ignore[assignment]

    features: list[dict[str, Any]] = []
    pages_fetched = 0
    truncated = False
    seen_urls: set[str] = set()
    next_url: str | None = first_url
    max_total = limit_int * max_pages_int

    def _fetch_all(http_client: Any) -> None:
        nonlocal pages_fetched, truncated, next_url
        while next_url and pages_fetched < max_pages_int:
            if next_url in seen_urls:
                break
            seen_urls.add(next_url)
            if pages_fetched == 0:
                resp = http_client.get(next_url, params=params_first)
            else:
                resp = http_client.get(next_url)
            resp.raise_for_status()
            payload = resp.json()
            if not isinstance(payload, dict):
                raise IngestError("OGC API Features 响应不是 JSON 对象")
            page_features = payload.get("features") or []
            if not isinstance(page_features, list):
                raise IngestError("OGC API Features 响应缺少 features 数组")
            remaining = max_total - len(features)
            if len(page_features) > remaining:
                features.extend(page_features[:remaining])
                truncated = True
                pages_fetched += 1
                break
            features.extend(page_features)
            pages_fetched += 1

            found_next: str | None = None
            for link in payload.get("links") or []:
                if (
                    isinstance(link, dict)
                    and str(link.get("rel") or "").lower() == "next"
                    and link.get("href")
                ):
                    found_next = urljoin(next_url, str(link["href"]))
                    break
            if found_next and pages_fetched >= max_pages_int:
                truncated = True
            next_url = found_next

    try:
        if client is not None:
            _fetch_all(client)
        else:
            with httpx.Client(timeout=float(timeout)) as http_client:
                _fetch_all(http_client)
    except IngestError:
        raise
    except Exception as exc:
        raise IngestError(f"OGC API Features 请求失败（{first_url}）：{exc}") from None

    fc: dict[str, Any] = {
        "type": "FeatureCollection",
        "name": coll,
        "features": features,
    }
    out_path_str: str | None = None
    geo_meta: dict[str, Any] | None = None
    registered = False

    if out_geojson is not None:
        from .formats import describe_geojson

        out_path = Path(out_geojson)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(fc, ensure_ascii=False), encoding="utf-8")
        out_path_str = str(out_path)
        geo_meta = describe_geojson(out_path)
        if catalog is not None:
            stat = out_path.stat()
            _register_record(
                catalog,
                {
                    "path": out_path_str,
                    "kind": geo_meta["kind"],
                    "container": "",
                    "name": geo_meta["name"],
                    "mtime": stat.st_mtime,
                    "size": stat.st_size,
                    "crs_name": geo_meta["crs_name"],
                    "wkid": geo_meta["wkid"],
                    "geom_type": geo_meta["geom_type"],
                    "feature_count": geo_meta["feature_count"],
                    "extent": geo_meta["extent"],
                    "fields": geo_meta["fields"],
                    "extra": geo_meta["extra"],
                },
                source="ogc_api",
                license_tag=license_tag,
                extra={"endpoint": base, "collection": coll, "pages_fetched": pages_fetched},
            )
            registered = True

    return {
        "endpoint": base,
        "collection": coll,
        "feature_count": len(features),
        "pages_fetched": pages_fetched,
        "truncated": truncated,
        "output": out_path_str,
        "registered": registered,
        "metadata": geo_meta,
        "feature_collection": None if out_geojson is not None else fc,
    }


# ------------------------------------------------------------ 4. PostGIS 只读直连
def validate_readonly_sql(sql: str) -> str:
    """严格 Fail-Closed 校验：仅允许单条 ``SELECT`` 或 ``WITH ... SELECT`` 查询。"""
    if not isinstance(sql, str) or "\x00" in sql:
        raise IngestError(READONLY_SQL_ERROR_MSG)
    raw = sql.strip()
    if not raw:
        raise IngestError(READONLY_SQL_ERROR_MSG)

    sanitized = _strip_sql_comments_and_strings(raw)
    sanitized_trimmed = sanitized.strip()
    if sanitized_trimmed.endswith(";"):
        sanitized_trimmed = sanitized_trimmed[:-1].rstrip()
    if ";" in sanitized_trimmed:
        raise IngestError(READONLY_SQL_ERROR_MSG)

    head = _strip_leading_comments(raw)
    if not _POSTGIS_READONLY_START_RE.match(head):
        raise IngestError(READONLY_SQL_ERROR_MSG)

    if _POSTGIS_FORBIDDEN_SQL_RE.search(sanitized_trimmed):
        raise IngestError(READONLY_SQL_ERROR_MSG)

    cleaned = raw[:-1].rstrip() if raw.endswith(";") else raw
    if not cleaned:
        raise IngestError(READONLY_SQL_ERROR_MSG)
    return cleaned


def _connect_postgis(dsn: str, connection_factory: Any = None) -> Any:
    if connection_factory is not None:
        return connection_factory(dsn)
    try:
        import psycopg  # type: ignore[import-not-found]
    except ImportError:
        psycopg = None  # type: ignore[assignment]
    if psycopg is not None:
        return psycopg.connect(dsn)
    try:
        import psycopg2  # type: ignore[import-not-found]
    except ImportError as exc:
        raise IngestError(MISSING_PSYCOPG_MSG) from exc
    return psycopg2.connect(dsn)


def query_postgis_readonly(
    dsn: str,
    sql: str,
    *,
    params: Sequence[Any] | Mapping[str, Any] | None = None,
    geom_column: str = "geom",
    limit: int = 50_000,
    out_geojson: str | Path | None = None,
    catalog: Any = None,
    connection_factory: Any = None,
) -> dict[str, Any]:
    """以只读事务直连 PostGIS 执行受限查询，可选输出 GeoJSON 并登记 catalog。"""
    cleaned_sql = validate_readonly_sql(sql)
    limit_int = int(limit)
    if limit_int <= 0:
        raise IngestError(f"limit 必须为正整数，收到：{limit}")

    try:
        conn = _connect_postgis(dsn, connection_factory=connection_factory)
    except IngestError:
        raise
    except Exception as exc:
        raise IngestError(f"PostGIS 连接失败：{_redact_dsn(str(exc), dsn)}") from None

    cursor = None
    try:
        cursor = conn.cursor()
        cursor.execute("SET TRANSACTION READ ONLY")
        wrapped_sql = f"SELECT * FROM ({cleaned_sql}) AS _q LIMIT {limit_int + 1}"
        if params is not None:
            cursor.execute(wrapped_sql, params)
        else:
            cursor.execute(wrapped_sql)
        desc = cursor.description or []
        columns = [
            str(d[0] if isinstance(d, (tuple, list)) else getattr(d, "name", d))
            for d in desc
        ]
        raw_rows = cursor.fetchall() or []
        truncated = len(raw_rows) > limit_int
        if truncated:
            raw_rows = raw_rows[:limit_int]
    except IngestError:
        raise
    except Exception as exc:
        raise IngestError(f"PostGIS 查询失败：{_redact_dsn(str(exc), dsn)}") from None
    finally:
        if cursor is not None:
            try:
                cursor.close()
            except Exception:
                pass
        try:
            conn.rollback()
        except Exception:
            pass
        try:
            conn.close()
        except Exception:
            pass

    geom_idx = columns.index(geom_column) if geom_column in columns else -1
    features: list[dict[str, Any]] = []
    for row in raw_rows:
        geometry = _to_geojson_geometry(row[geom_idx]) if geom_idx >= 0 else None
        props = {
            col: _json_safe(val)
            for idx, (col, val) in enumerate(zip(columns, row))
            if idx != geom_idx
        }
        features.append(
            {
                "type": "Feature",
                "geometry": geometry,
                "properties": props,
            }
        )

    fc: dict[str, Any] = {
        "type": "FeatureCollection",
        "features": features,
    }
    out_path_str: str | None = None
    geo_meta: dict[str, Any] | None = None
    registered = False

    if out_geojson is not None:
        from .formats import describe_geojson

        out_path = Path(out_geojson)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(fc, ensure_ascii=False), encoding="utf-8")
        out_path_str = str(out_path)
        geo_meta = describe_geojson(out_path)
        if catalog is not None:
            stat = out_path.stat()
            _register_record(
                catalog,
                {
                    "path": out_path_str,
                    "kind": geo_meta["kind"],
                    "container": "",
                    "name": geo_meta["name"],
                    "mtime": stat.st_mtime,
                    "size": stat.st_size,
                    "crs_name": geo_meta["crs_name"],
                    "wkid": geo_meta["wkid"],
                    "geom_type": geo_meta["geom_type"],
                    "feature_count": geo_meta["feature_count"],
                    "extent": geo_meta["extent"],
                    "fields": geo_meta["fields"],
                    "extra": geo_meta["extra"],
                },
                source="postgis",
                license_tag="unknown",
                extra={"dsn": _redact_dsn(dsn, dsn), "geom_column": geom_column},
            )
            registered = True

    return {
        "columns": columns,
        "feature_count": len(features),
        "truncated": truncated,
        "geom_column": geom_column,
        "output": out_path_str,
        "registered": registered,
        "metadata": geo_meta,
        "feature_collection": None if out_geojson is not None else fc,
    }


# -------------------------------------------------------- 5. 境内合规地理编码
def geocode_china_address(
    address: str,
    *,
    provider: Literal["tianditu", "amap"] = "tianditu",
    api_key: str | None = None,
    city: str | None = None,
    timeout: float = 10.0,
    client: Any = None,
) -> dict[str, Any]:
    """境内合规地理编码适配器（天地图 ``EPSG:4490`` / 高德 ``GCJ-02``）。"""
    addr = str(address or "").strip()
    if not addr:
        raise IngestError("address 不能为空")

    prov = str(provider or "").strip().lower()
    if prov not in {"tianditu", "amap"}:
        raise IngestError(f"不支持的地理编码服务：{provider!r}（仅支持 tianditu / amap）")

    env_name = "TIANDITU_KEY" if prov == "tianditu" else "AMAP_KEY"
    token = (api_key or "").strip() or os.environ.get(env_name, "").strip()
    if not token:
        raise IngestError(
            f"{prov} 地理编码缺少 API Key，请传入 api_key 或设置环境变量 {env_name}"
        )

    try:
        import httpx  # type: ignore[import-not-found]
    except ImportError as exc:
        if client is None:
            raise IngestError(MISSING_HTTPX_MSG) from exc
        httpx = None  # type: ignore[assignment]

    if prov == "tianditu":
        keyword = f"{city.strip()}{addr}" if city and city.strip() not in addr else addr
        url = "https://api.tianditu.gov.cn/geocoder"
        params = {
            "ds": json.dumps({"keyWord": keyword}, ensure_ascii=False),
            "tk": token,
        }
    else:
        url = "https://restapi.amap.com/v3/geocode/geo"
        params = {"address": addr, "key": token}
        if city and city.strip():
            params["city"] = city.strip()

    try:
        if client is not None:
            resp = client.get(url, params=params)
        else:
            with httpx.Client(timeout=float(timeout)) as http_client:
                resp = http_client.get(url, params=params)
        resp.raise_for_status()
        data = resp.json()
    except Exception as exc:
        raise IngestError(f"{prov} 地理编码请求失败：{_redact_api_key(str(exc), token)}") from None

    if not isinstance(data, dict):
        raise IngestError(f"{prov} 地理编码响应不是 JSON 对象")

    if prov == "tianditu":
        status = str(data.get("status") or "").lower()
        loc = data.get("location")
        if status not in {"0", "ok"} or not isinstance(loc, dict):
            msg = str(data.get("msg") or "未命中地址")
            raise IngestError(f"tianditu 地理编码失败：{_redact_api_key(msg, token)}")
        try:
            lon = float(loc["lon"])
            lat = float(loc["lat"])
        except (KeyError, TypeError, ValueError) as exc:
            raise IngestError("tianditu 地理编码响应缺少有效 lon/lat") from exc
        return {
            "provider": "tianditu",
            "address": addr,
            "lon": lon,
            "lat": lat,
            "crs": "EPSG:4490",
            "gcj02_warning": False,
            "warning": "",
            "level": str(loc.get("level") or ""),
            "formatted_address": str(loc.get("keyWord") or keyword),
            "source": "geocoder",
            "license": "天地图条款",
        }

    # amap
    geocodes = data.get("geocodes")
    if str(data.get("status") or "") != "1" or not isinstance(geocodes, list) or not geocodes:
        msg = str(data.get("info") or "未命中地址")
        raise IngestError(f"amap 地理编码失败：{_redact_api_key(msg, token)}")
    first = geocodes[0] if isinstance(geocodes[0], dict) else {}
    loc_str = str(first.get("location") or "")
    parts = loc_str.split(",")
    if len(parts) != 2:
        raise IngestError("amap 地理编码响应缺少有效 location")
    try:
        lon, lat = float(parts[0]), float(parts[1])
    except ValueError as exc:
        raise IngestError("amap 地理编码响应坐标无效") from exc
    return {
        "provider": "amap",
        "address": addr,
        "lon": lon,
        "lat": lat,
        "crs": "GCJ-02",
        "gcj02_warning": True,
        "warning": AMAP_GCJ02_WARNING,
        "level": str(first.get("level") or ""),
        "formatted_address": str(first.get("formatted_address") or addr),
        "source": "geocoder",
        "license": "unknown",
    }


__all__ = [
    "AMAP_GCJ02_WARNING",
    "describe_cog",
    "geocode_china_address",
    "query_ogc_api_features",
    "query_postgis_readonly",
    "read_cog_window",
    "search_stac_catalog",
    "validate_readonly_sql",
]
