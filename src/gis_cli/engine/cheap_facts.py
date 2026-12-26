# -*- coding: utf-8 -*-
"""不碰内核的廉价结构事实（DAIR-471）。

``AgentLoop._step_verdict`` 的事实原来只有 ``Verifier.structural_check`` 的缓存，
而那份缓存只有 ``verify_outputs`` 会写。模型整轮不调 ``verify_outputs`` 时
（DAIR-469 真 run：37 次工具调用里 0 次），派生 check 永远停在
``skipped: no cheap facts``，S4-B「节点完成由断言判定」拿不到机器证据。

这里补一层**纯文件系统**的事实来源，一次判定 0.1ms 级，不开内核往返：

- 普通产物（``.shp`` / ``.tif`` / ``.csv`` …）：``Path.exists()`` + 扩展名定 kind；
- File GDB 内的成员（``xxx.gdb/name``）：真 GDB 的成员名都登记在系统目录
  ``a00000001.gdbtable`` 里（``runtime/gdb.py`` 也把它当真 GDB 的标记），直接读
  这个文件找名字。**不能**用 ``os.path.exists`` 判：GDB 内要素类/栅格在文件系统
  上根本没有对应路径（实测 task2b 的 ``result_data.gdb/dem_clip`` 断言全过，
  ``os.path.exists`` 却是 False），这也是 ``verifier._artifact_exists`` 注释里
  记过的坑。

判不出来一律返回 ``None``（调用方记 ``skipped``），**不猜**：假 GDB、读不到系统
目录、不认识的扩展名都退回 skipped。真 GDB 里的栅格数据集带 ``fras_ras_<名字>``
辅助表，没有这张表就按要素类算（两套真 GDB 实测对得上）。
"""

from __future__ import annotations

import collections
import csv
import json
import math
import re
import struct
import time
from pathlib import Path
from typing import Any, Mapping

#: 扩展名 → 结构体检记录里的 ``kind``（与 ``Verifier.structural_check`` 同词表）。
_VECTOR_KIND = {
    ".shp": "ShapeFile",
    ".geojson": "FeatureClass",
    ".gpkg": "FeatureClass",
    ".kml": "FeatureClass",
}
_RASTER_KIND = {
    ".tif": "RasterDataset",
    ".tiff": "RasterDataset",
    ".img": "RasterDataset",
    ".dem": "RasterDataset",
    ".asc": "RasterDataset",
    ".jpg": "RasterDataset",
    ".jpeg": "RasterDataset",
    ".png": "RasterDataset",
    ".bmp": "RasterDataset",
}
_TABLE_KIND = {
    ".csv": "Table",
    ".xlsx": "Table",
    ".xlsm": "Table",
    ".xls": "Table",
    ".dbf": "Table",
}

#: File GDB 的系统目录（成员名 → 对象）文件名。
_GDB_CATALOG = "a00000001.gdbtable"
#: File GDB 里栅格数据集的辅助表前缀：有它 = 该成员是栅格，不是要素类。
_GDB_RASTER_MARKER = "fras_ras_"
_GDB_SUFFIX = ".gdb"


def workspace_fact(workspace: str | Path, path: str) -> dict[str, Any] | None:
    """工作区相对路径 → 一条结构体检形状的事实（``path`` / ``exists`` / ``kind``）。

    返回 ``None`` = 判不出来（调用方记 skipped）。
    """
    text = str(path or "").strip().replace("\\", "/").strip("/")
    if not text:
        return None
    lowered = text.lower()
    if ":" in lowered or ".." in lowered.split("/"):
        # 绝对路径 / 上跳路径：不属于工作区产物，不猜。
        return None
    index = lowered.find(_GDB_SUFFIX + "/")
    if index >= 0:
        return _gdb_member_fact(Path(workspace), text, lowered, index)
    return _file_fact(Path(workspace), text, lowered)


def _file_fact(workspace: Path, text: str, lowered: str) -> dict[str, Any] | None:
    try:
        exists = (workspace / text).exists()
    except OSError:
        return None
    if not exists:
        # 不存在：``*_exists`` 类检查可以直接判 failed（类型未知也不影响）。
        return {"path": text, "exists": False}
    suffix = Path(lowered).suffix
    kind = _VECTOR_KIND.get(suffix) or _RASTER_KIND.get(suffix) or _TABLE_KIND.get(suffix)
    if kind is None:
        return None
    return {"path": text, "exists": True, "kind": kind}


def _gdb_member_fact(
    workspace: Path, text: str, lowered: str, index: int
) -> dict[str, Any] | None:
    container = workspace / text[: index + len(_GDB_SUFFIX)]
    member = text[index + len(_GDB_SUFFIX) + 1 :]
    if not member or "/" in member:
        # 只判库内一层的成员（``gdb/子库/成员`` 这种嵌套不猜）。
        return None
    try:
        catalog = _read_catalog(container)
    except OSError:
        # 库目录本身不在 → 成员必然不存在；库在但读不到系统目录（假 GDB /
        # 不认识的版本）→ 不猜。
        try:
            if not container.is_dir():
                return {"path": text, "exists": False}
        except OSError:
            pass
        return None
    catalog = catalog.lower()
    if not _member_present(catalog, member):
        return {"path": text, "exists": False}
    is_raster = _member_present(catalog, _GDB_RASTER_MARKER + member)
    return {
        "path": text,
        "exists": True,
        "kind": "RasterDataset" if is_raster else "FeatureClass",
    }


def _read_catalog(container: Path) -> bytes:
    """读 File GDB 的系统目录，读不到先短重试一次（DAIR-473）。

    arcpy 正在写库时 ``a00000001.gdbtable`` 会短暂被独占锁住，一次 ``read_bytes``
    就抛 PermissionError。真 run 实测：同一步里 ``landcover_clip`` 能判、
    ``dem_clip`` 判不了（两次读取相差毫秒），于是 check 停在 ``skipped: no cheap
    facts``、那条旧 false 永远不翻案。重试一次即可消除这种瞬时锁。
    """
    path = container / _GDB_CATALOG
    try:
        return path.read_bytes()
    except OSError:
        time.sleep(0.05)
        return path.read_bytes()


def _member_present(catalog: bytes, name: str) -> bool:
    """系统目录里有没有这个成员名（大小写不敏感，按名字边界匹配）。

    成员名是「长度前缀 + UTF-8 字节」写进去的，所以先按精确形态找；名字里带中文
    时前缀可能是字符数而不是字节数，再退回「前后都不是名字字符」的边界匹配。
    """
    needle = name.encode("utf-8").lower()
    if not needle:
        return False
    if len(needle) < 256 and bytes([len(needle)]) + needle in catalog:
        return True
    start = 0
    while True:
        index = catalog.find(needle, start)
        if index < 0:
            return False
        end = index + len(needle)
        before = catalog[index - 1] if index else 0
        after = catalog[end] if end < len(catalog) else 0
        if not _is_name_byte(before) and not _is_name_byte(after):
            return True
        start = index + 1


def _is_name_byte(value: int) -> bool:
    """成员名里可能出现的字节（小写 ASCII 字母/数字/下划线，或 UTF-8 多字节）。"""
    return value >= 0x80 or value == 0x5F or 0x30 <= value <= 0x39 or 0x61 <= value <= 0x7A


# ------------------------------------------- 纯 Python 快速 Shapefile/DBF/CSV 量测（DAIR-562 F5/F7）
#: WGS84 等积球半径（米）：用于经纬度 shapefile 的毫秒级真实面积计算（相对 4547 误差 ~0.02%）。
_WGS84_AUTHALIC_R = 6371007.1809

_BATCH_COL_CANDIDATES = (
    "batch", "year", "period", "phase", "edition", "term",
    "批次", "年份", "期次", "时期", "年度",
)
_VALUE_COL_CANDIDATES = (
    "area_value", "area", "area_val", "val", "value", "面积", "面积值",
)
_SUBTOTAL_TOKENS = frozenset(
    {"小计", "合计", "总计", "汇总", "全省", "全国", "total", "subtotal", "grand total", "summary"}
)
_SUBTOTAL_SUFFIXES = ("小计", "合计", "总计", "汇总")
_ROW_ID_COLS = frozenset(
    {"record_id", "row_id", "id", "index", "fid", "objectid", "oid", "序号"}
)
_FIELD_UNIT_FACTORS_M2: tuple[tuple[str, float], ...] = (
    ("_km2", 1_000_000.0),
    ("km2", 1_000_000.0),
    ("_ha", 10_000.0),
    ("_m2", 1.0),
    ("_mu", 2000.0 / 3.0),
)


def _decode_dbf_text(raw: bytes) -> str:
    for enc in ("utf-8", "gb18030", "latin-1"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    return raw.decode("utf-8", errors="replace")


def read_dbf_stats(dbf_path: str | Path) -> dict[str, Any] | None:
    """纯 Python 读 shapefile 伴生 ``.dbf``：返回要素数、字段名与数值字段 sum/min/max/mean。

    对非标准/过小占位文件（如单测写的 ``b'x'``）安全返回 ``None``。
    """
    path = Path(dbf_path)
    if path.suffix.lower() == ".shp":
        path = path.with_suffix(".dbf")
    try:
        if not path.is_file() or path.stat().st_size < 33:
            return None
        data = path.read_bytes()
    except OSError:
        return None
    if len(data) < 33:
        return None
    num_rec, hdr_len, rec_len = struct.unpack_from("<IHH", data, 4)
    if hdr_len < 33 or rec_len < 1 or hdr_len > len(data):
        return None

    fields: list[tuple[str, str, int]] = []
    pos = 32
    while pos + 32 <= hdr_len and data[pos] != 0x0D:
        name = _decode_dbf_text(data[pos : pos + 11].split(b"\x00", 1)[0]).strip()
        ftype = chr(data[pos + 11])
        flen = data[pos + 16]
        if name and flen > 0:
            fields.append((name, ftype, flen))
        pos += 32
    if not fields:
        return None

    sums: dict[str, float] = {}
    mins: dict[str, float] = {}
    maxs: dict[str, float] = {}
    counts: dict[str, int] = {}
    active = 0
    offset = hdr_len
    for _ in range(num_rec):
        if offset + rec_len > len(data):
            break
        if data[offset] != 0x2A:  # 非删除标记
            active += 1
            p = offset + 1
            for name, ftype, flen in fields:
                raw_chunk = data[p : p + flen]
                p += flen
                if ftype in ("F", "N"):
                    text = raw_chunk.decode("ascii", errors="ignore").strip()
                    if not text or text == "*":
                        continue
                    try:
                        val = float(text)
                    except ValueError:
                        continue
                    if not math.isfinite(val):
                        continue
                    sums[name] = sums.get(name, 0.0) + val
                    counts[name] = counts.get(name, 0) + 1
                    mins[name] = val if name not in mins else min(mins[name], val)
                    maxs[name] = val if name not in maxs else max(maxs[name], val)
        offset += rec_len

    field_stats = {
        name: {
            "count": counts[name],
            "sum": round(sums[name], 6),
            "min": round(mins[name], 6),
            "max": round(maxs[name], 6),
            "mean": round(sums[name] / counts[name], 6) if counts[name] else None,
        }
        for name in counts
    }
    return {
        "feature_count": active,
        "fields": [name for name, _, _ in fields],
        "field_stats": field_stats,
    }


def _prj_crs_info(shp_path: Path) -> tuple[bool | None, float]:
    """从 ``.prj`` 判断是否投影系以及线性单位换算到米的系数（读不到返回 ``(None, 1.0)``）。"""
    prj = shp_path.with_suffix(".prj")
    try:
        if not prj.is_file():
            return None, 1.0
        text = prj.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None, 1.0
    upper = text.upper()
    if "PROJCS[" in upper:
        if 'UNIT["FOOT' in upper or "US_SURVEY_FOOT" in upper:
            return True, 0.3048
        return True, 1.0
    if "GEOGCS[" in upper:
        return False, 1.0
    return None, 1.0


_WKT_HEAD_RE = re.compile(r'^\s*(PROJCS|GEOGCS)\s*\[\s*"([^"]+)"', re.IGNORECASE)
_WKT_AUTH_RE = re.compile(r'AUTHORITY\s*\[\s*"EPSG"\s*,\s*"(\d+)"\s*\]', re.IGNORECASE)
_CGCS2000_3DEG_CM_RE = re.compile(r"^cgcs2000_3_degree_gk_cm_(\d+)e$", re.IGNORECASE)
_CGCS2000_3DEG_ZONE_RE = re.compile(r"^cgcs2000_3_degree_gk_zone_(\d+)$", re.IGNORECASE)
_CGCS2000_6DEG_CM_RE = re.compile(r"^cgcs2000_gk_cm_(\d+)e$", re.IGNORECASE)
_CGCS2000_6DEG_ZONE_RE = re.compile(r"^cgcs2000_gk_zone_(\d+)$", re.IGNORECASE)
_XIAN80_3DEG_CM_RE = re.compile(r"^xian_1980_3_degree_gk_cm_(\d+)e$", re.IGNORECASE)
_BJ54_3DEG_CM_RE = re.compile(r"^beijing_1954_3_degree_gk_cm_(\d+)e$", re.IGNORECASE)
_WGS84_UTM_RE = re.compile(r"^wgs_1984_utm_zone_(\d+)([ns])$", re.IGNORECASE)

_KNOWN_CRS_WKID: dict[str, int] = {
    "gcs_wgs_1984": 4326,
    "wgs_1984": 4326,
    "wgs 84": 4326,
    "gcs_china_geodetic_coordinate_system_2000": 4490,
    "cgcs2000": 4490,
    "gcs_xian_1980": 4610,
    "gcs_beijing_1954": 4214,
    "wgs_1984_web_mercator_auxiliary_sphere": 3857,
    "wgs_1984_web_mercator": 3857,
    "wgs 84 / pseudo-mercator": 3857,
    "wgs 84 / nsidc ease-grid 2.0 global": 6933,
    "wgs_1984_nsidc_ease_grid_2_0_global": 6933,
}


def _top_level_epsg_from_wkt(text: str) -> int | None:
    """只取最外层 PROJCS/GEOGCS 节点的 AUTHORITY["EPSG", "..."]，避免误抓内层 SPHEROID/GEOGCS。"""
    depth = 0
    in_quote = False
    for idx, ch in enumerate(text):
        if ch == '"':
            in_quote = not in_quote
            continue
        if in_quote:
            continue
        if ch == "[":
            depth += 1
        elif ch == "]":
            depth = max(0, depth - 1)
        elif depth == 1 and ch in ("A", "a") and text[idx : idx + 9].upper() == "AUTHORITY":
            m = _WKT_AUTH_RE.match(text[idx : idx + 48])
            if m:
                try:
                    return int(m.group(1))
                except ValueError:
                    pass
    return None


def _wkid_from_crs_name(crs_name: str, wkt_kind: str = "") -> int | None:
    low = str(crs_name or "").strip().lower()
    if not low:
        return None
    if low in _KNOWN_CRS_WKID:
        if low == "cgcs2000" and wkt_kind.upper() == "PROJCS":
            return None
        return _KNOWN_CRS_WKID[low]
    m = _CGCS2000_3DEG_CM_RE.match(low)
    if m:
        lon = int(m.group(1))
        if 75 <= lon <= 135 and (lon - 75) % 3 == 0:
            return 4534 + (lon - 75) // 3
    m = _CGCS2000_3DEG_ZONE_RE.match(low)
    if m:
        zone = int(m.group(1))
        if 25 <= zone <= 45:
            return 4513 + (zone - 25)
    m = _CGCS2000_6DEG_CM_RE.match(low)
    if m:
        lon = int(m.group(1))
        if 75 <= lon <= 135 and (lon - 75) % 6 == 0:
            return 4502 + (lon - 75) // 6
    m = _CGCS2000_6DEG_ZONE_RE.match(low)
    if m:
        zone = int(m.group(1))
        if 13 <= zone <= 23:
            return 4491 + (zone - 13)
    m = _XIAN80_3DEG_CM_RE.match(low)
    if m:
        lon = int(m.group(1))
        if 75 <= lon <= 135 and (lon - 75) % 3 == 0:
            return 2370 + (lon - 75) // 3
    m = _BJ54_3DEG_CM_RE.match(low)
    if m:
        lon = int(m.group(1))
        if 75 <= lon <= 135 and (lon - 75) % 3 == 0:
            return 2422 + (lon - 75) // 3
    m = _WGS84_UTM_RE.match(low)
    if m:
        zone = int(m.group(1))
        hemi = m.group(2).lower()
        if 1 <= zone <= 60:
            return (32600 if hemi == "n" else 32700) + zone
    return None


def read_prj_crs(shp_path: str | Path) -> tuple[str, int | None]:
    """纯 Python 解析 shapefile 伴生 ``.prj``，返回 ``(crs_name, wkid)``（<0.5ms）。

    - 无 ``.prj``：返回 ``("Unknown", 0)``（与 ArcPy Describe 一致）；
    - 有 ``.prj`` 但纯 Python 无法唯一确定 EPSG：返回 ``(crs_name, None)``，交由调用方回退 ArcPy。
    """
    prj = Path(shp_path).with_suffix(".prj")
    if not prj.is_file():
        return "Unknown", 0
    try:
        text = prj.read_text(encoding="utf-8", errors="replace").strip()
    except OSError:
        return "Unknown", None
    if not text:
        return "Unknown", 0
    m = _WKT_HEAD_RE.match(text)
    wkt_kind = m.group(1).upper() if m else ""
    crs_name = m.group(2).strip() if m else ""
    wkid = _top_level_epsg_from_wkt(text)
    if wkid is None and crs_name:
        wkid = _wkid_from_crs_name(crs_name, wkt_kind)
    if wkid is None:
        try:
            from pyproj import CRS as _PyprojCRS  # type: ignore

            epsg = _PyprojCRS.from_wkt(text).to_epsg()
            if epsg is not None:
                wkid = int(epsg)
        except Exception:
            pass
    return crs_name, wkid


def _geodesic_ring_area_m2(ring: list[tuple[float, float]]) -> float:
    """WGS84 等积球面多边形环面积（带符号，m²）。"""
    if len(ring) < 3:
        return 0.0
    acc = 0.0
    for idx in range(len(ring) - 1):
        lon1, lat1 = math.radians(ring[idx][0]), math.radians(ring[idx][1])
        lon2, lat2 = math.radians(ring[idx + 1][0]), math.radians(ring[idx + 1][1])
        acc += (lon2 - lon1) * (2.0 + math.sin(lat1) + math.sin(lat2))
    return -acc * (_WGS84_AUTHALIC_R * _WGS84_AUTHALIC_R) / 2.0


def _planar_ring_area(ring: list[tuple[float, float]]) -> float:
    """平面多边形环面积（带符号，Shoelace）。"""
    if len(ring) < 3:
        return 0.0
    acc = 0.0
    for idx in range(len(ring) - 1):
        x1, y1 = ring[idx]
        x2, y2 = ring[idx + 1]
        acc += x1 * y2 - x2 * y1
    return -acc / 2.0


def read_shp_geometry_summary(shp_path: str | Path) -> dict[str, Any] | None:
    """纯 Python 读 ``.shp`` 几何：要素数、类型、bbox 与实地总面积（m² / km²）。"""
    path = Path(shp_path)
    try:
        if not path.is_file() or path.stat().st_size < 100:
            return None
        data = path.read_bytes()
    except OSError:
        return None
    if len(data) < 100:
        return None
    file_code = struct.unpack_from(">i", data, 0)[0]
    if file_code != 9994:
        return None
    shape_type = struct.unpack_from("<i", data, 32)[0]
    xmin, ymin, xmax, ymax = struct.unpack_from("<dddd", data, 36)
    is_projected, linear_to_m = _prj_crs_info(path)
    # 坐标值域物理校验：即使 .prj 谎报 GEOGCS，只要坐标越出 [-180,180]×[-90,90]，就不可能是经纬度
    in_lonlat_range = (
        -180.1 <= xmin <= 180.1
        and -180.1 <= xmax <= 180.1
        and -90.1 <= ymin <= 90.1
        and -90.1 <= ymax <= 90.1
    )
    if is_projected is None:
        is_projected = not in_lonlat_range
    elif is_projected is False and not in_lonlat_range:
        is_projected = True

    geom_map = {
        1: "Point", 11: "Point", 21: "Point", 8: "Multipoint", 18: "Multipoint", 28: "Multipoint",
        3: "Polyline", 13: "Polyline", 23: "Polyline",
        5: "Polygon", 15: "Polygon", 25: "Polygon",
    }
    geom_type = geom_map.get(shape_type, "")
    count = 0
    total_area_m2 = 0.0
    pos = 100
    while pos + 8 <= len(data):
        _rec_num, content_words = struct.unpack_from(">ii", data, pos)
        pos += 8
        content_bytes = content_words * 2
        if content_bytes < 4 or pos + content_bytes > len(data):
            break
        rec_type = struct.unpack_from("<i", data, pos)[0]
        count += 1
        if rec_type in (5, 15, 25) and content_bytes >= 44:
            num_parts, num_pts = struct.unpack_from("<ii", data, pos + 36)
            parts_end = pos + 44 + 4 * num_parts
            pts_end = parts_end + 16 * num_pts
            if num_parts > 0 and num_pts >= 3 and pts_end <= pos + content_bytes:
                parts = list(struct.unpack_from(f"<{num_parts}i", data, pos + 44))
                parts.append(num_pts)
                pts = [
                    struct.unpack_from("<dd", data, parts_end + i * 16)
                    for i in range(num_pts)
                ]
                poly_signed = 0.0
                for idx in range(num_parts):
                    ring = pts[parts[idx] : parts[idx + 1]]
                    if is_projected:
                        poly_signed += _planar_ring_area(ring) * (linear_to_m * linear_to_m)
                    else:
                        poly_signed += _geodesic_ring_area_m2(ring)
                total_area_m2 += abs(poly_signed)
        pos += content_bytes

    out: dict[str, Any] = {
        "feature_count": count,
        "geom_type": geom_type,
        "is_projected": is_projected,
        "bbox": [xmin, ymin, xmax, ymax],
    }
    if geom_type == "Polygon" and total_area_m2 > 0:
        out["area_total_m2"] = total_area_m2
        out["area_total_km2"] = total_area_m2 / 1_000_000.0
    return out


def read_shapefile_summary(shp_path: str | Path) -> dict[str, Any] | None:
    """组合 ``.shp`` 几何面积与 ``.dbf`` 字段统计（毫秒级纯 Python，不碰内核）。"""
    path = Path(shp_path)
    geom = read_shp_geometry_summary(path)
    dbf = read_dbf_stats(path)
    if geom is None and dbf is None:
        return None
    merged: dict[str, Any] = {"path": str(path), "exists": True, "kind": "ShapeFile"}
    if geom:
        merged.update(geom)
    if dbf:
        merged["fields"] = dbf["fields"]
        merged["field_stats"] = dbf["field_stats"]
        if merged.get("feature_count") is None:
            merged["feature_count"] = dbf["feature_count"]
    return merged


def read_csv_batch_ledger(
    csv_path: str | Path,
    *,
    group_field: str = "",
    value_field: str = "",
) -> dict[str, Any] | None:
    """从 CSV 台账中识别分组（batch/year）与数值列，返回按分组汇总结果。"""
    path = Path(csv_path)
    try:
        if not path.is_file() or path.stat().st_size > 32 * 1024 * 1024:
            return None
        text = None
        for enc in ("utf-8-sig", "utf-8", "gb18030"):
            try:
                text = path.read_text(encoding=enc)
                break
            except UnicodeDecodeError:
                continue
        if text is None:
            return None
    except OSError:
        return None

    rows = list(csv.DictReader(text.splitlines()))
    if not rows:
        return None
    cols = [str(c).strip() for c in (rows[0].keys() or []) if c]
    low_map = {c.lower(): c for c in cols}

    # 定位分组列
    grp_col = group_field if group_field in cols else low_map.get(group_field.lower(), "")
    if not grp_col:
        for cand in _BATCH_COL_CANDIDATES:
            if cand in low_map:
                grp_col = low_map[cand]
                break
    if not grp_col:
        return None

    # 定位面积数值列
    val_col = value_field if value_field in cols else low_map.get(value_field.lower(), "")
    if not val_col:
        for cand in _VALUE_COL_CANDIDATES:
            if cand in low_map:
                val_col = low_map[cand]
                break
    if not val_col:
        return None

    raw_uncleaned_sums: dict[str, float] = collections.defaultdict(float)
    raw_uncleaned_counts: dict[str, int] = collections.Counter()
    batch_sums: dict[str, float] = collections.defaultdict(float)
    batch_counts: dict[str, int] = collections.Counter()
    subtotal_rows_skipped = 0
    duplicate_rows_skipped = 0
    seen_rows: set[tuple[tuple[str, str], ...]] = set()
    dedup_cols = [c for c in cols if c.lower() not in _ROW_ID_COLS]

    for row in rows:
        b = str(row.get(grp_col) or "").strip()
        raw = str(row.get(val_col) or "").strip().replace(",", "")
        if not b or not raw:
            continue
        try:
            v = float(raw)
        except ValueError:
            continue
        if not math.isfinite(v):
            continue
        raw_uncleaned_sums[b] += v
        raw_uncleaned_counts[b] += 1

        # 1) 小计/汇总行过滤：任一非数值字段值命中通用汇总词或以汇总后缀结尾则跳过
        is_subtotal = False
        for c in cols:
            if c == val_col:
                continue
            cell = str(row.get(c) or "").strip()
            if not cell:
                continue
            low_cell = cell.lower()
            try:
                float(low_cell.replace(",", ""))
                continue
            except ValueError:
                pass
            if low_cell in _SUBTOTAL_TOKENS or any(cell.endswith(suf) for suf in _SUBTOTAL_SUFFIXES):
                is_subtotal = True
                break
        if is_subtotal:
            subtotal_rows_skipped += 1
            continue

        # 2) 完全重复行去重（剔除序号列后按规范行键值去重）
        row_key = tuple((c, str(row.get(c) or "").strip()) for c in dedup_cols)
        if row_key in seen_rows:
            duplicate_rows_skipped += 1
            continue
        seen_rows.add(row_key)

        batch_sums[b] += v
        batch_counts[b] += 1

    if len(batch_sums) >= 2:
        final_sums = dict(batch_sums)
        final_counts = dict(batch_counts)
    elif len(raw_uncleaned_sums) >= 2:
        final_sums = dict(raw_uncleaned_sums)
        final_counts = dict(raw_uncleaned_counts)
    else:
        return None
    return {
        "path": str(path),
        "group_field": grp_col,
        "value_field": val_col,
        "row_count": len(rows),
        "batch_raw_sums": final_sums,
        "batch_counts": final_counts,
        "raw_uncleaned_sums": dict(raw_uncleaned_sums),
        "subtotal_rows_skipped": subtotal_rows_skipped,
        "duplicate_rows_skipped": duplicate_rows_skipped,
    }


def _field_unit_m2(field_name: str) -> float | None:
    low = field_name.lower()
    for suffix, factor in _FIELD_UNIT_FACTORS_M2:
        if low.endswith(suffix):
            return factor
    return None


def _pick_area_fields(field_stats: Mapping[str, Any]) -> tuple[list[str], str | None, float]:
    """从 shapefile 数值字段里识别分量面积字段（如 farm_km2/built_km2）与总面积字段（如 total_km2）。"""
    area_cols: list[tuple[str, float]] = []
    for name in field_stats:
        factor = _field_unit_m2(name)
        if factor is not None:
            area_cols.append((name, factor))
    if not area_cols:
        return [], None, 1_000_000.0
    total_col: str | None = None
    total_factor = area_cols[0][1]
    parts: list[str] = []
    for name, factor in area_cols:
        low = name.lower()
        if any(k in low for k in ("total", "sum", "all", "合计", "总")):
            total_col = name
            total_factor = factor
        else:
            parts.append(name)
    # 排除 buf_ha / d_area_km2 这类非覆盖分量字段（缓冲面面积必然 > 原面面积、变化量可正可负）
    parts = [
        p for p in parts
        if not any(tok in p.lower() for tok in ("buf", "buffer", "delta", "diff", "change", "d_area"))
    ]
    return parts, total_col, total_factor


def _read_decisions_json(workspace: Path) -> dict[str, Any] | None:
    dec = workspace / "output" / "decisions.json"
    if not dec.is_file():
        return None
    try:
        data = json.loads(dec.read_text(encoding="utf-8-sig"))
        return data if isinstance(data, dict) else None
    except Exception:
        return None


def run_workspace_conservation_checks(
    workspace: str | Path,
    *,
    target_path: str | None = None,
    rel_tol: float = 0.02,
    shift_threshold: float = 10.0,
) -> list[dict[str, Any]]:
    """纯 Python 确定性守恒 + 分组量纲检查（DAIR-562 F5，毫秒级，不标 not cheap）。

    同时覆盖两类检查：
    1. ``conservation.sum_equals``：分量和（如 ``Σ(farm_km2 + built_km2)``）= 整体字段及参照县域面积（相对误差 ≤2%）；
    2. ``dimension.unit_feasibility``：若 ``input/`` 存在分批次面积台账 CSV，对每个 batch 枚举候选单位
       要求「合计×单位÷参照面积 ∈ (0,1]」，跨期 ≥10× 剧变则判「单位随批次切换」，并核对产出是否匹配。
    """
    from ..review.assertions import evaluate_unit_feasibility

    ws = Path(workspace)
    out_dir = ws / "output"
    in_dir = ws / "input"
    results: list[dict[str, Any]] = []

    # 1) 定位目标输出矢量（优先 target_path，否则扫描 output/*.shp）
    out_shps: list[Path] = []
    if target_path:
        p = Path(target_path)
        if not p.is_absolute():
            p = ws / p
        if p.is_file() and p.suffix.lower() == ".shp":
            out_shps.append(p)
    elif out_dir.is_dir():
        for shp in sorted(out_dir.glob("*.shp")):
            if not shp.name.startswith("_"):
                out_shps.append(shp)

    # 2) 找输入侧参照多边形（若输出本身是面图层也可用自身几何面积）与分批次台账 CSV
    ledgers: list[dict[str, Any]] = []
    if in_dir.is_dir():
        for csv_file in sorted(in_dir.rglob("*.csv")):
            info = read_csv_batch_ledger(csv_file)
            if info is not None:
                ledgers.append(info)

    ref_poly_summary: dict[str, Any] | None = None
    if in_dir.is_dir():
        for shp in sorted(in_dir.glob("*.shp")):
            s = read_shapefile_summary(shp)
            if s and s.get("geom_type") == "Polygon" and s.get("area_total_m2"):
                ref_poly_summary = s
                break

    decisions = _read_decisions_json(ws)
    declared_unit_factors = (
        decisions.get("unit_factors") if isinstance(decisions, dict) and isinstance(decisions.get("unit_factors"), dict) else None
    )

    # 3) 逐个输出 shapefile 检查 conservation.sum_equals 与 dimension.unit_feasibility
    checked_ledger = False
    for shp in out_shps:
        summary = read_shapefile_summary(shp)
        if not summary:
            continue
        rel_shp = str(shp.resolve().relative_to(ws.resolve())).replace("\\", "/")
        fstats = summary.get("field_stats") or {}
        part_fields, total_field, unit_m2 = _pick_area_fields(fstats)
        if not part_fields and not total_field:
            continue

        ref_area_m2 = summary.get("area_total_m2") or (ref_poly_summary or {}).get("area_total_m2")
        parts_sum = sum(float(fstats[f]["sum"]) for f in part_fields) if part_fields else None
        total_val = float(fstats[total_field]["sum"]) if total_field and total_field in fstats else None
        output_sum = parts_sum if parts_sum is not None else total_val
        output_total_m2 = (output_sum * unit_m2) if output_sum is not None else None

        # 3a) 分量内部加和：Σ(parts) == total_field
        if part_fields and total_field and parts_sum is not None and total_val is not None:
            base = abs(total_val) or abs(parts_sum) or 1.0
            rel_diff = abs(parts_sum - total_val) / base
            if rel_diff > rel_tol:
                results.append(
                    {
                        "type": "conservation.sum_equals",
                        "path": rel_shp,
                        "ok": False,
                        "detail": (
                            f"分量和 Σ({'+'.join(part_fields)})={parts_sum:,.2f} "
                            f"与 {total_field}={total_val:,.2f} 偏差 {rel_diff*100:.2f}% > {rel_tol*100:.1f}%"
                        ),
                    }
                )

        # 3b) 分批次台账量纲可行性（dimension.unit_feasibility）+ 分量和 vs 县域参照面积（conservation.sum_equals）
        if ledgers and ref_area_m2 and output_total_m2 is not None:
            checked_ledger = True
            ledger = ledgers[0]
            uf = evaluate_unit_feasibility(
                ledger["batch_raw_sums"],
                float(ref_area_m2),
                output_total_m2=output_total_m2,
                declared_unit_factors=declared_unit_factors,
                shift_threshold=shift_threshold,
                rel_tol=rel_tol,
            )
            results.append(
                {
                    "type": "dimension.unit_feasibility",
                    "path": rel_shp,
                    "ok": bool(uf.get("ok")),
                    "detail": str(uf.get("detail") or ""),
                    "data": uf,
                }
            )
            # 外部面积守恒：Σ(farm+built) vs 县域总面积（相对误差 ≤ 2%）
            rel_ref = abs(output_total_m2 - float(ref_area_m2)) / float(ref_area_m2)
            ratio_ref = output_total_m2 / float(ref_area_m2)
            sum_ok = rel_ref <= rel_tol
            # 若存在分批次单位切换且推断合计与参照面积吻合（或产出超出参照面积），明确给出守恒判决
            inferred_km2 = uf.get("inferred_total_km2")
            ref_km2 = float(ref_area_m2) / 1e6
            inferred_matches_ref = (
                inferred_km2 is not None
                and ref_km2 > 0
                and abs(float(inferred_km2) - ref_km2) / ref_km2 <= rel_tol
            )
            if ratio_ref > 1.0 + rel_tol or inferred_matches_ref or sum_ok:
                label = f"Σ({'+'.join(part_fields)})" if part_fields else str(total_field)
                results.append(
                    {
                        "type": "conservation.sum_equals",
                        "path": rel_shp,
                        "ok": bool(sum_ok),
                        "detail": (
                            f"{label}={output_total_m2/1e6:,.2f} km² 与县域参照面积 "
                            f"{ref_km2:,.2f} km² {'一致' if sum_ok else '不守恒'}"
                            f"（相对误差 {rel_ref*100:.2f}%，容差 {rel_tol*100:.1f}%）"
                        ),
                    }
                )
        elif ref_area_m2 and output_total_m2 is not None and part_fields:
            # 无台账 CSV 时：若分量面积之和物理上超过参照多边形总面积（> 1 + rel_tol），同样判红
            ratio_ref = output_total_m2 / float(ref_area_m2)
            if ratio_ref > 1.0 + rel_tol:
                results.append(
                    {
                        "type": "conservation.sum_equals",
                        "path": rel_shp,
                        "ok": False,
                        "detail": (
                            f"分量和 Σ({'+'.join(part_fields)})={output_total_m2/1e6:,.2f} km² "
                            f"超过参照总面积 {float(ref_area_m2)/1e6:,.2f} km²（占比 {ratio_ref:.2f} > 1.00）"
                        ),
                    }
                )

    # 若尚未生成输出 shp 但已有台账 + decisions.json，仍可做一次台账级预检
    if not checked_ledger and ledgers and ref_poly_summary and ref_poly_summary.get("area_total_m2") and decisions is not None:
        ledger = ledgers[0]
        uf = evaluate_unit_feasibility(
            ledger["batch_raw_sums"],
            float(ref_poly_summary["area_total_m2"]),
            output_total_m2=None,
            declared_unit_factors=declared_unit_factors,
            shift_threshold=shift_threshold,
            rel_tol=rel_tol,
        )
        results.append(
            {
                "type": "dimension.unit_feasibility",
                "path": "output/decisions.json",
                "ok": bool(uf.get("ok")),
                "detail": str(uf.get("detail") or ""),
                "data": uf,
            }
        )

    return results


def _ops_entry_ok(item: Any) -> bool:
    """``decisions.ops`` 的一条记录是否有效：非空字符串，或非空对象（如 op/detail）。"""
    if isinstance(item, str):
        return bool(item.strip())
    if isinstance(item, Mapping):
        return any(str(value).strip() for value in item.values() if isinstance(value, str))
    return False


def verify_decisions_fast(workspace: str | Path) -> dict[str, Any]:
    """写完 ``output/decisions.json`` 立即执行的确定性前置校验（DAIR-562 F7，<50ms，零 LLM）。"""
    ws = Path(workspace)
    dec_path = ws / "output" / "decisions.json"
    failed: list[dict[str, Any]] = []
    checked = 0
    passed = 0

    if not dec_path.is_file():
        return {"ok": True, "checked": 0, "passed": 0, "failed": [], "summary": ""}

    checked += 1
    try:
        data = json.loads(dec_path.read_text(encoding="utf-8-sig"))
    except Exception as exc:
        failed.append({"type": "decisions.valid_json", "path": "output/decisions.json", "detail": f"JSON 解析失败: {exc}"})
        return {"ok": False, "checked": checked, "passed": 0, "failed": failed, "summary": f"decisions.json 非法 JSON: {exc}"}

    if not isinstance(data, dict):
        failed.append({"type": "decisions.valid_json", "path": "output/decisions.json", "detail": "decisions.json 根对象必须是 JSON object"})
        return {"ok": False, "checked": checked, "passed": 0, "failed": failed, "summary": "decisions.json 不是 JSON 对象"}
    passed += 1

    # ops 必须是非空数组：元素可以是字符串，也可以是 {"op","detail"} 这类对象。
    # 只接受字符串时与 provenance_guard 的 append-only 互斥：模型先写了对象数组，
    # 再被要求改成字符串数组，而 append-only 禁止改已有条目 → 永远改不对（DAIR-593）。
    if "ops" in data:
        checked += 1
        ops = data.get("ops")
        if isinstance(ops, list) and len(ops) > 0 and all(_ops_entry_ok(x) for x in ops):
            passed += 1
        else:
            failed.append(
                {
                    "type": "decisions.ops_nonempty",
                    "path": "output/decisions.json",
                    "detail": "decisions.ops 必须为非空数组，元素为字符串或含 op/detail 的对象",
                }
            )

    # 叠加运行守恒与量纲可行性检查（不标 not cheap）
    for item in run_workspace_conservation_checks(ws):
        checked += 1
        if item.get("ok"):
            passed += 1
        else:
            failed.append(
                {
                    "type": str(item.get("type") or "conservation"),
                    "path": str(item.get("path") or "output/decisions.json"),
                    "detail": str(item.get("detail") or ""),
                }
            )

    summary = (
        f"决策前置校验通过（{passed}/{checked}）"
        if not failed
        else f"决策前置校验发现 {len(failed)} 项问题：" + "；".join(f["detail"] for f in failed[:3])
    )
    return {
        "ok": not failed,
        "checked": checked,
        "passed": passed,
        "failed": failed,
        "summary": summary,
    }
