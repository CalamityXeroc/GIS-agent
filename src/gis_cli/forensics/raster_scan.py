# -*- coding: utf-8 -*-
"""栅格语义判别与物理像元尺度体检（R-A4 / DAIR-564 §2.1）。

支持两层读取：
1. ``rasterio`` 快速通道（若当前解释器已安装，窗口采样 <= 2048×2048，<0.2s）；
2. 纯 Python GeoTIFF IFD 解析 + ``.tfw/.prj/.vat.dbf`` + Pillow/NumPy 采样兜底，
   保证在仅装基础依赖的 ``.venv`` 中也能完整读出 ``extent``、CRS、``dtype``、
   ``nodata``、唯一值与物理米制像元尺寸。
"""

from __future__ import annotations

import math
import struct
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import numpy as np

from .china_crs import is_wkid_geographic
from .schema import RasterForensics, RasterNature, ResamplingMethod

_MAX_SAMPLE_DIM = 2048
_CATEGORICAL_MAX_UNIQUE = 64

# GeoTIFF / TIFF IFD 常量
_TIFF_TYPE_INFO: dict[int, tuple[int, str]] = {
    1: (1, "B"),   # BYTE
    2: (1, "s"),   # ASCII
    3: (2, "H"),   # SHORT
    4: (4, "I"),   # LONG
    5: (8, "II"),  # RATIONAL
    6: (1, "b"),   # SBYTE
    8: (2, "h"),   # SSHORT
    9: (4, "i"),   # SLONG
    11: (4, "f"),  # FLOAT
    12: (8, "d"),  # DOUBLE
    16: (8, "Q"),  # LONG8 (BigTIFF)
    17: (8, "q"),  # SLONG8 (BigTIFF)
}

_PIL_MODE_DTYPE: dict[str, str] = {
    "1": "uint8",
    "L": "uint8",
    "P": "uint8",
    "I": "int32",
    "I;16": "uint16",
    "I;16B": "uint16",
    "I;16L": "uint16",
    "I;16S": "int16",
    "F": "float32",
    "RGB": "uint8",
    "RGBA": "uint8",
}

_CATEGORICAL_NAME_HINTS = (
    "landcover", "landuse", "lulc", "clcd", "lc_", "class", "zone", "mask", "type", "地类", "土地利用",
)


def _read_worldfile(path: Path) -> tuple[float, float, float, float] | None:
    """读取伴生 world file（.tfw / .tifw / .wld），返回 (dx, dy, origin_x, origin_y)。"""
    candidates = [
        path.with_suffix(".tfw"),
        path.with_suffix(".tifw"),
        path.with_suffix(".wld"),
        Path(str(path) + "w"),
    ]
    for cand in candidates:
        if not cand.is_file():
            continue
        try:
            lines = [ln.strip() for ln in cand.read_text(encoding="utf-8", errors="replace").splitlines() if ln.strip()]
            if len(lines) >= 6:
                a, _d, _b, e, c, f = [float(lines[i]) for i in range(6)]
                # worldfile c,f 是左上角像元中心；转成左上角外边界原点
                origin_x = c - 0.5 * a
                origin_y = f - 0.5 * e
                return abs(a), abs(e), origin_x, origin_y
        except Exception:
            continue
    return None


def _parse_geotiff_tags(path: Path) -> dict[int, Any]:
    """纯 Python 解析 TIFF / BigTIFF 首个 IFD 的关键地理标签（毫秒级，不加载像素）。"""
    tags: dict[int, Any] = {}
    try:
        with open(path, "rb") as fh:
            head = fh.read(16)
            if len(head) < 8:
                return tags
            if head[:2] == b"II":
                endian = "<"
            elif head[:2] == b"MM":
                endian = ">"
            else:
                return tags
            magic = struct.unpack_from(endian + "H", head, 2)[0]
            if magic == 42:
                is_big = False
                ifd_offset = struct.unpack_from(endian + "I", head, 4)[0]
                fh.seek(ifd_offset)
                count_bytes = fh.read(2)
                if len(count_bytes) < 2:
                    return tags
                num_entries = struct.unpack_from(endian + "H", count_bytes, 0)[0]
                entry_size = 12
                val_inline_max = 4
            elif magic == 43:
                is_big = True
                ifd_offset = struct.unpack_from(endian + "Q", head, 8)[0]
                fh.seek(ifd_offset)
                count_bytes = fh.read(8)
                if len(count_bytes) < 8:
                    return tags
                num_entries = struct.unpack_from(endian + "Q", count_bytes, 0)[0]
                entry_size = 20
                val_inline_max = 8
            else:
                return tags

            wanted = {256, 257, 258, 277, 339, 33550, 33922, 34264, 34735, 34737, 42113}
            raw_entries = fh.read(min(num_entries, 512) * entry_size)
            for idx in range(len(raw_entries) // entry_size):
                base = idx * entry_size
                if not is_big:
                    tag, ttype, count = struct.unpack_from(endian + "HHI", raw_entries, base)
                    raw_val = raw_entries[base + 8 : base + 12]
                else:
                    tag, ttype, count = struct.unpack_from(endian + "HHQ", raw_entries, base)
                    raw_val = raw_entries[base + 12 : base + 20]
                if tag not in wanted or ttype not in _TIFF_TYPE_INFO or count <= 0 or count > 4096:
                    continue
                unit_size, fmt_char = _TIFF_TYPE_INFO[ttype]
                total_bytes = unit_size * count
                if total_bytes <= val_inline_max:
                    blob = raw_val[:total_bytes]
                else:
                    offset = struct.unpack_from(endian + ("Q" if is_big else "I"), raw_val, 0)[0]
                    fh.seek(offset)
                    blob = fh.read(total_bytes)
                    if len(blob) < total_bytes:
                        continue
                if ttype == 2:
                    tags[tag] = blob.split(b"\x00", 1)[0].decode("utf-8", errors="replace").strip()
                elif ttype == 5:
                    vals = struct.unpack_from(endian + "II" * count, blob, 0)
                    tags[tag] = [vals[2 * i] / vals[2 * i + 1] if vals[2 * i + 1] else 0.0 for i in range(count)]
                else:
                    vals = list(struct.unpack_from(endian + fmt_char * count, blob, 0))
                    tags[tag] = vals[0] if count == 1 else vals
    except Exception:
        return tags
    return tags


def _crs_from_geokeys(tags: dict[int, Any], path: Path) -> tuple[int | None, str]:
    """从 GeoKeyDirectoryTag / GeoAsciiParamsTag / .prj / .aux.xml 提取声明 CRS。"""
    wkid: int | None = None
    crs_name = ""
    geokeys = tags.get(34735)
    if isinstance(geokeys, list) and len(geokeys) >= 4:
        num_keys = int(geokeys[3])
        for i in range(num_keys):
            base = 4 + i * 4
            if base + 3 >= len(geokeys):
                break
            key_id, tiff_tag_loc, _cnt, val_off = geokeys[base : base + 4]
            if tiff_tag_loc == 0 and key_id == 3072 and val_off not in (0, 32767):
                wkid = int(val_off)
                break
            if tiff_tag_loc == 0 and key_id == 2048 and val_off not in (0, 32767) and wkid is None:
                wkid = int(val_off)
    ascii_params = tags.get(34737)
    if isinstance(ascii_params, str) and ascii_params.strip():
        crs_name = ascii_params.split("|")[0].strip()

    # 补充 .prj（很多 ArcGIS 导出的 tif 带 .prj 或 .aux.xml）
    if wkid is None:
        try:
            from ..engine.cheap_facts import read_prj_crs

            prj_name, prj_wkid = read_prj_crs(path)
            if prj_wkid and prj_wkid > 0:
                wkid = prj_wkid
                crs_name = crs_name or prj_name
        except Exception:
            pass

    if wkid is None:
        aux = Path(str(path) + ".aux.xml")
        if aux.is_file():
            try:
                root = ET.fromstring(aux.read_text(encoding="utf-8", errors="replace"))
                srs_node = root.find(".//SRS")
                if srs_node is not None and srs_node.text:
                    from ..engine.cheap_facts import _top_level_epsg_from_wkt, _WKT_HEAD_RE, _wkid_from_crs_name

                    wkt = srs_node.text.strip()
                    wkid = _top_level_epsg_from_wkt(wkt)
                    m = _WKT_HEAD_RE.match(wkt)
                    if m:
                        crs_name = crs_name or m.group(2).strip()
                        if wkid is None:
                            wkid = _wkid_from_crs_name(m.group(2).strip(), m.group(1))
                    if wkid is None:
                        try:
                            from pyproj import CRS

                            epsg = CRS.from_wkt(wkt).to_epsg()
                            if epsg:
                                wkid = int(epsg)
                        except Exception:
                            pass
            except Exception:
                pass

    if wkid is not None and not crs_name:
        try:
            from pyproj import CRS

            crs_name = str(CRS.from_epsg(wkid).name or f"EPSG:{wkid}")
        except Exception:
            crs_name = f"EPSG:{wkid}"
    return wkid, crs_name


def _dtype_from_tiff_tags(tags: dict[int, Any], fallback_mode: str = "") -> str:
    bps = tags.get(258)
    if isinstance(bps, list):
        bps = bps[0] if bps else None
    sfmt = tags.get(339)
    if isinstance(sfmt, list):
        sfmt = sfmt[0] if sfmt else 1
    if sfmt is None:
        sfmt = 1
    if bps is not None:
        bps = int(bps)
        if bps < 8:
            bps = 8
        if sfmt == 3:
            return f"float{bps}"
        if sfmt == 2:
            return f"int{bps}"
        return f"uint{bps}"
    return _PIL_MODE_DTYPE.get(fallback_mode, "unknown")


def _cell_size_meters(
    dx: float,
    dy: float,
    extent: list[float],
    wkid: int | None,
    crs_name: str,
) -> tuple[float, float] | None:
    if dx <= 0 or dy <= 0:
        return None
    is_geo = is_wkid_geographic(wkid, crs_name)
    if is_geo is None and len(extent) == 4:
        # 若范围落在经纬度且像元尺寸 < 1°，按地理坐标系换算
        if -180.5 <= extent[0] <= 180.5 and -90.5 <= extent[1] <= 90.5 and dx < 1.0 and dy < 1.0:
            is_geo = True
        else:
            is_geo = False
    if is_geo:
        center_lat = 0.5 * (extent[1] + extent[3]) if len(extent) == 4 else 0.0
        cos_lat = max(0.01, math.cos(math.radians(center_lat)))
        return (round(dx * 111320.0 * cos_lat, 4), round(dy * 110574.0, 4))
    return (round(dx, 4), round(dy, 4))


def _classify_raster_nature(
    *,
    dtype: str,
    unique_count: int | None,
    has_vat: bool,
    path: Path,
) -> tuple[RasterNature, ResamplingMethod]:
    low_dtype = str(dtype or "").lower()
    is_float = "float" in low_dtype
    is_int = any(tok in low_dtype for tok in ("uint", "int", "byte", "bool")) and not is_float
    if is_float:
        return "CONTINUOUS", "BILINEAR"
    if is_int:
        if unique_count is not None and unique_count <= 2:
            return "BINARY_MASK", "NEAREST"
        if (unique_count is not None and unique_count <= _CATEGORICAL_MAX_UNIQUE) or has_vat:
            return "CATEGORICAL", "NEAREST"
        if any(tok in path.name.lower() for tok in _CATEGORICAL_NAME_HINTS) and (unique_count is None or unique_count <= 256):
            return "CATEGORICAL", "NEAREST"
        return "CONTINUOUS", "BILINEAR"
    return "UNKNOWN", "NEAREST"


def _sample_array_stats(
    arr: np.ndarray,
    nodata: float | None,
) -> tuple[int | None, list[float], float | None]:
    flat = arr.ravel()
    total = int(flat.size)
    if total == 0:
        return 0, [], None
    if np.issubdtype(flat.dtype, np.floating):
        valid_mask = np.isfinite(flat)
        if nodata is not None and math.isfinite(nodata):
            valid_mask &= flat != nodata
    else:
        valid_mask = np.ones(total, dtype=bool)
        if nodata is not None and math.isfinite(nodata):
            valid_mask &= flat != nodata
    nodata_ratio = round(float(1.0 - (int(valid_mask.sum()) / total)), 6) if nodata is not None else None
    valid = flat[valid_mask]
    if valid.size == 0:
        return 0, [], nodata_ratio
    uniq = np.unique(valid)
    u_count = int(uniq.size)
    u_vals = [float(v) for v in uniq[: _CATEGORICAL_MAX_UNIQUE + 1]] if u_count <= _CATEGORICAL_MAX_UNIQUE else []
    return u_count, u_vals, nodata_ratio


def profile_raster_forensics(path: str | Path) -> tuple[RasterForensics, int | None, str]:
    """对栅格做语义判别、物理像元尺度、NoData 与 extent 体检。

    返回 ``(RasterForensics, declared_wkid, declared_crs_name)``。
    """
    p = Path(path)
    has_vat = Path(str(p) + ".vat.dbf").is_file() or p.with_suffix(".vat.dbf").is_file()

    # 1) 优先 rasterio（若当前解释器已装）
    try:
        import rasterio  # type: ignore

        with rasterio.open(p) as src:
            width, height = int(src.width), int(src.height)
            dtype = str(src.dtypes[0] if src.dtypes else "unknown")
            nodata = float(src.nodata) if src.nodata is not None else None
            bounds = src.bounds
            extent = [float(bounds.left), float(bounds.bottom), float(bounds.right), float(bounds.top)]
            dx, dy = abs(float(src.res[0])), abs(float(src.res[1]))
            origin = (float(src.transform.c), float(src.transform.f))
            wkid = None
            crs_name = ""
            if src.crs is not None:
                try:
                    wkid = src.crs.to_epsg()
                except Exception:
                    wkid = None
                crs_name = str(src.crs)
            # 抽样读取 <= 2048×2048
            out_h = min(height, _MAX_SAMPLE_DIM)
            out_w = min(width, _MAX_SAMPLE_DIM)
            arr = src.read(1, out_shape=(out_h, out_w))
            u_count, u_vals, nodata_ratio = _sample_array_stats(arr, nodata)
            nature, resampling = _classify_raster_nature(
                dtype=dtype, unique_count=u_count, has_vat=has_vat, path=p
            )
            csm = _cell_size_meters(dx, dy, extent, wkid, crs_name)
            return (
                RasterForensics(
                    data_nature=nature,
                    recommended_resampling=resampling,
                    dtype=dtype,
                    unique_value_count=u_count,
                    cell_size_native=(dx, dy),
                    cell_size_meters_at_center_lat=csm,
                    nodata_value=nodata,
                    nodata_ratio=nodata_ratio,
                    grid_origin_xy=origin,
                    extent=extent,
                    unique_values=u_vals,
                ),
                wkid,
                crs_name,
            )
    except Exception:
        pass

    # 2) 纯 Python GeoTIFF IFD + worldfile + Pillow/NumPy 兜底（零外部 GIS 包依赖）
    tags = _parse_geotiff_tags(p)
    width = int(tags.get(256) or 0)
    height = int(tags.get(257) or 0)
    wkid, crs_name = _crs_from_geokeys(tags, p)

    nodata: float | None = None
    raw_nodata = tags.get(42113)
    if isinstance(raw_nodata, str) and raw_nodata.strip():
        try:
            nodata = float(raw_nodata.strip())
        except ValueError:
            nodata = None

    dx = dy = 0.0
    origin_x = origin_y = 0.0
    has_geo = False

    pixel_scale = tags.get(33550)
    tiepoint = tags.get(33922)
    model_tf = tags.get(34264)
    if isinstance(pixel_scale, list) and len(pixel_scale) >= 2 and isinstance(tiepoint, list) and len(tiepoint) >= 6:
        dx = abs(float(pixel_scale[0]))
        dy = abs(float(pixel_scale[1]))
        # origin = tiepoint_xy - ij * scale
        origin_x = float(tiepoint[3]) - float(tiepoint[0]) * dx
        origin_y = float(tiepoint[4]) + float(tiepoint[1]) * dy
        has_geo = dx > 0 and dy > 0
    elif isinstance(model_tf, list) and len(model_tf) >= 16:
        dx = abs(float(model_tf[0]))
        dy = abs(float(model_tf[5]))
        origin_x = float(model_tf[3])
        origin_y = float(model_tf[7])
        has_geo = dx > 0 and dy > 0
    else:
        wf = _read_worldfile(p)
        if wf is not None:
            dx, dy, origin_x, origin_y = wf
            has_geo = dx > 0 and dy > 0

    arr: np.ndarray | None = None
    pil_mode = ""
    try:
        from PIL import Image

        prev_max = Image.MAX_IMAGE_PIXELS
        Image.MAX_IMAGE_PIXELS = None
        try:
            with Image.open(p) as img:
                pil_mode = str(img.mode or "")
                if width <= 0 or height <= 0:
                    width, height = img.size
                step_x = max(1, (width + _MAX_SAMPLE_DIM - 1) // _MAX_SAMPLE_DIM)
                step_y = max(1, (height + _MAX_SAMPLE_DIM - 1) // _MAX_SAMPLE_DIM)
                raw_arr = np.asarray(img)
                if raw_arr.ndim == 3:
                    raw_arr = raw_arr[:, :, 0]
                arr = raw_arr[::step_y, ::step_x]
        finally:
            Image.MAX_IMAGE_PIXELS = prev_max
    except Exception:
        arr = None

    dtype = _dtype_from_tiff_tags(tags, fallback_mode=pil_mode)
    if arr is not None and dtype == "unknown":
        dtype = str(arr.dtype)

    if has_geo and width > 0 and height > 0:
        extent = [
            round(origin_x, 8),
            round(origin_y - height * dy, 8),
            round(origin_x + width * dx, 8),
            round(origin_y, 8),
        ]
    else:
        extent = []

    if arr is not None:
        u_count, u_vals, nodata_ratio = _sample_array_stats(arr, nodata)
    else:
        u_count, u_vals, nodata_ratio = None, [], None

    nature, resampling = _classify_raster_nature(
        dtype=dtype, unique_count=u_count, has_vat=has_vat, path=p
    )
    csm = _cell_size_meters(dx, dy, extent, wkid, crs_name) if has_geo else None

    return (
        RasterForensics(
            data_nature=nature,
            recommended_resampling=resampling,
            dtype=dtype,
            unique_value_count=u_count,
            cell_size_native=(dx, dy),
            cell_size_meters_at_center_lat=csm,
            nodata_value=nodata,
            nodata_ratio=nodata_ratio,
            grid_origin_xy=(origin_x, origin_y),
            extent=extent,
            unique_values=u_vals,
        ),
        wkid,
        crs_name,
    )


__all__ = ["profile_raster_forensics"]
