# -*- coding: utf-8 -*-
"""栅格出图（DAIR-422）：读窗口 → 拉伸 → 色带/RGB 合成 → PNG。

前端只拿这张 PNG 按 bbox 铺到地图上（``/api/catalog/raster/image.png?id=…``），
不在浏览器里解码原始数据。三个**已定**的取舍写在这里，免得后来人当成 bug：

1. **不做瓦片/金字塔**：整幅栅格降采样成**一张** PNG（长边 ≤ :data:`MAX_SIZE`）。
   缩小可用；放大超过原生分辨率会糊，这是本期的取舍。
2. **像素级重投影**：源 CRS 不是 4326/3857 时，先用 ``gdal.Warp`` 在内存里
   （``format='MEM'``，不落临时文件）warp 到 EPSG:4326，拉伸/色带/RGB 合成跑在
   warp 后的数据上，四至取自 warp 结果的 geotransform。这就补掉了 DAIR-422 声明
   的取舍「bbox 转了、像素没转」——那个口径下 32610 的栅格贴上去会偏 350m–1.6km。
   源本来就是 4326/3857 时**走原路径**（像素不用动）给 ``reproject="none"``；
   认不出坐标系、或只有 arcpy 兜底（没有 GDAL 就没法 warp）时给 ``"bbox-only"``，
   前端据此挂提示；连四至都算不出来时是 ``None``（``bbox`` 也给 null，不谎报 4326）。
3. **一个哈希一张图**：路径 + mtime + 文件大小 + 全部渲染参数进 sha256，
   PNG 与元数据（``<hash>.json``）落 ``.gis_agent/raster_cache/``。命中缓存时
   只 stat + 读 json，``elapsed_ms`` 因此是真实的个位数毫秒。

读取后端（按优先级）：

- ``osgeo.gdal``：纯读窗口，**不起 ArcGIS 内核、不占 ArcGIS 锁**；
- in-process ``arcpy`` + numpy：没有 GDAL 时兜底（``Resample`` 到目标尺寸后再读，
  不整幅进内存；同样不经过 ``CodeRunner`` 内核）；
- 两者都没有 → ``raster_backend_unavailable``（路由映射成 503，不抛栈）。

内存纪律：``ReadAsArray(xoff, yoff, xsize, ysize, buf_xsize, buf_ysize)`` 让 GDAL
在**读取时**降采样 —— 4096×3072 的栅格也不会整幅进内存，缓冲区就是目标尺寸
（≤ 2048×2048×4B ≈ 16MB），统计值也从这份降采样缓冲上算。``gdal.Dataset``
在 ``finally`` 里 ``= None`` 释放。
"""

from __future__ import annotations

import hashlib
import io
import json
import logging
import math
import os
import re
import shutil
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

import numpy as np

try:  # 纯 Python 重投影（与预览接口同一套降级口径：缺了给 null，不谎报 4326）
    from pyproj import CRS, Transformer

    _HAS_PYPROJ = True
except ImportError:  # pragma: no cover - 环境 312/313 都已装 pyproj
    _HAS_PYPROJ = False

logger = logging.getLogger(__name__)

#: 元数据结构版本：改字段契约时 +1，旧缓存整体失效。
#: v2（DAIR-426）：``reproject`` 多了 ``"pixel"``，缓存键多了源 CRS / warp 参数。
SCHEMA = 2

#: warp 的目标坐标系与重采样方式（也进缓存键：换口径必须换图）。
WARP_DST_SRS = "EPSG:4326"
WARP_RESAMPLE = "bilinear"
#: warp 线程数：GDAL 自己按条带切输出，实测 4096×3072 → 1024×768 从 300ms 降到
#: 135ms，且结果逐像素不变。上限 4 避免小图多核空转。
WARP_THREADS = min(4, os.cpu_count() or 1)

#: PNG + 元数据缓存目录（相对 workspace）。
CACHE_SUBDIR = Path(".gis_agent") / "raster_cache"

#: ``size`` 取值范围：长边像素数（不是宽，也不是面积）。
MIN_SIZE = 16
MAX_SIZE = 2048
DEFAULT_SIZE = 1024

#: ``percent`` 拉伸的缺省百分位。
DEFAULT_PERCENT = (2.0, 98.0)
#: ``stddev`` 拉伸的缺省倍数（均值 ± 2σ）。
STDDEV_K = 2.0

STRETCHES = ("minmax", "percent", "stddev")
RAMP_NAMES = ("gray", "terrain", "viridis")
DEFAULT_RAMP = "gray"

#: 这些后缀打不开时按 ``raster_unreadable`` 报（其余后缀按 ``not_raster``）。
RASTER_SUFFIXES = {
    ".tif",
    ".tiff",
    ".img",
    ".dem",
    ".asc",
    ".bil",
    ".bip",
    ".bsq",
    ".jp2",
    ".png",
    ".jpg",
    ".jpeg",
    ".bmp",
    ".gif",
    ".vrt",
    ".hgt",
    ".nc",
    ".grd",
    ".mrf",
}

#: 色带锚点：（位置 0~1, RGB）。不引 matplotlib，够用且可审计。
#: viridis 取原始 10 个控制点；terrain 是常见的「水—草—黄—褐—雪」顺序。
_RAMP_ANCHORS: dict[str, tuple[tuple[float, tuple[int, int, int]], ...]] = {
    "gray": (
        (0.0, (0, 0, 0)),
        (1.0, (255, 255, 255)),
    ),
    "viridis": (
        (0.000, (68, 1, 84)),
        (0.111, (72, 40, 120)),
        (0.222, (62, 73, 137)),
        (0.333, (49, 104, 142)),
        (0.444, (38, 130, 142)),
        (0.556, (31, 158, 137)),
        (0.667, (53, 183, 121)),
        (0.778, (109, 205, 89)),
        (0.889, (180, 222, 44)),
        (1.000, (253, 231, 37)),
    ),
    "terrain": (
        (0.00, (51, 51, 153)),
        (0.12, (0, 102, 178)),
        (0.25, (0, 160, 200)),
        (0.35, (60, 170, 120)),
        (0.45, (110, 190, 90)),
        (0.58, (200, 215, 120)),
        (0.70, (190, 155, 95)),
        (0.85, (150, 115, 85)),
        (1.00, (245, 245, 245)),
    ),
}

_RAMPS: dict[str, np.ndarray] = {}


class RasterRenderError(RuntimeError):
    """渲染失败。``code`` / ``reason`` 直接进路由的 detail，``status`` 是 HTTP 码。"""

    def __init__(self, code: str, reason: str, *, status: int = 422, **extra: Any) -> None:
        super().__init__(reason)
        self.code = code
        self.reason = reason
        self.status = status
        self.extra = extra

    def detail(self) -> dict[str, Any]:
        return {"code": self.code, "reason": self.reason, **self.extra}


@dataclass(slots=True)
class _Sample:
    """一个波段的降采样缓冲 + NoData/掩膜。"""

    data: np.ndarray
    mask: np.ndarray | None = None
    nodata: float | None = None
    dtype_name: str = ""


@dataclass(slots=True)
class _RasterWindow:
    """一次读取的结果（源尺寸 + 按需波段）。

    ``width``/``height`` 是**源**栅格尺寸（响应里的 ``source_size``）；读取缓冲
    可能已经被 warp 成 4326 的 ``bw×bh``，此时 ``bounds``/``wkt`` 描述的是 warp
    后的数据集，``reproject`` 标成 ``"pixel"``。
    """

    width: int
    height: int
    band_count: int
    samples: list[_Sample] = field(default_factory=list)
    bounds: tuple[float, float, float, float] | None = None
    wkt: str = ""
    #: 像素是否已经重投影：``"pixel"``（warp 过）/ ``"none"``（源就是 4326/3857）。
    reproject: str = "none"
    #: 源坐标系标签（给前端显示，warp 后仍然是源 CRS 而不是 4326）。
    crs: str | None = None


# ---------------------------------------------------------------- 后端发现
#: 惰性探测的缓存；``None`` 表示"已确认没有该后端"（测试可 monkeypatch 成 None）。
_UNSET = object()
_gdal_cache: Any = _UNSET
_arcpy_cache: Any = _UNSET


def _load_gdal() -> Any:
    global _gdal_cache
    if _gdal_cache is _UNSET:
        try:
            from osgeo import gdal  # type: ignore
        except Exception:  # pragma: no cover - .venv 里没有 osgeo
            gdal = None
        _gdal_cache = gdal
    return _gdal_cache


def _gdal_error(gdal: Any) -> str:
    """GDAL 最近一次错误（没开 exceptions 时靠它拿到可读原因）。"""
    try:
        return str(gdal.GetLastErrorMsg() or "").strip()
    except Exception:  # pragma: no cover
        return ""


def _load_arcpy() -> Any:
    global _arcpy_cache
    if _arcpy_cache is _UNSET:
        try:
            import arcpy  # type: ignore
        except Exception:  # 没有 Pro 的机器
            arcpy = None
        _arcpy_cache = arcpy
    return _arcpy_cache


def backend_name() -> str:
    """当前可用后端：``gdal`` / ``arcpy`` / ``""``（都没有）。"""
    if _load_gdal() is not None:
        return "gdal"
    if _load_arcpy() is not None:
        return "arcpy"
    return ""


# ---------------------------------------------------------------- 参数解析
def _parse_bands(raw: str) -> list[int]:
    text = str(raw or "").strip()
    parts = [item.strip() for item in text.split(",") if item.strip()]
    if not parts:
        parts = ["1"]
    try:
        indexes = [int(item) for item in parts]
    except ValueError:
        raise RasterRenderError(
            "bad_bands", f"bands 必须是波段序号（1 起）：{text!r}"
        ) from None
    if len(indexes) not in (1, 3):
        raise RasterRenderError(
            "bad_bands", f"bands 只接受 1 个（单波段）或 3 个（R,G,B）序号：{text!r}"
        )
    if any(index < 1 for index in indexes):
        raise RasterRenderError("bad_bands", "波段序号从 1 开始，不能小于 1")
    if len(set(indexes)) != len(indexes):
        raise RasterRenderError("bad_bands", f"bands 里有重复波段：{text!r}")
    return indexes


def _parse_percent(raw: str) -> tuple[float, float]:
    text = str(raw or "").strip()
    if not text:
        return DEFAULT_PERCENT
    parts = [item.strip() for item in text.split(",")]
    if len(parts) != 2:
        raise RasterRenderError(
            "bad_percent", f"percent 必须是「低,高」两个 0–100 的数（例：2,98）：{text!r}"
        )
    try:
        low, high = float(parts[0]), float(parts[1])
    except ValueError:
        raise RasterRenderError(
            "bad_percent", f"percent 必须是数字：{text!r}"
        ) from None
    if not (0.0 <= low < high <= 100.0):
        raise RasterRenderError(
            "bad_percent", f"percent 必须满足 0 ≤ 低 < 高 ≤ 100：{text!r}"
        )
    return low, high


def _buffer_size(width: int, height: int, target: int) -> tuple[int, int]:
    """按「长边 ≤ target」等比算缓冲区尺寸；比原生还小时不放大。"""
    longest = max(width, height)
    if longest <= target:
        return width, height
    scale = target / float(longest)
    return max(1, int(round(width * scale))), max(1, int(round(height * scale)))


def _open_failure(path: Path, reason: str) -> RasterRenderError:
    """打不开时区分「不是栅格」与「是栅格但读不了」。"""
    suffix = path.suffix.lower()
    if suffix in RASTER_SUFFIXES or not suffix:
        return RasterRenderError(
            "raster_unreadable", f"栅格读取失败：{reason or '文件无法打开'}", path=str(path)
        )
    return RasterRenderError(
        "not_raster",
        f"该文件不是栅格（后缀 {suffix or '无'}）：只能对 .tif / .img 等栅格出图",
        path=str(path),
    )


# ---------------------------------------------------------------- GDAL 读取
def _nodata_mask(array: np.ndarray, nodata: float | None) -> np.ndarray | None:
    if nodata is None:
        return None
    value = float(nodata)
    if math.isnan(value):
        return np.isnan(array)
    if math.isinf(value):
        return np.isinf(array)
    return array == np.float32(value)


def _gdal_bounds(ds: Any, width: int, height: int) -> tuple[float, float, float, float] | None:
    """四至（源坐标系）：把四个角都算一遍，兼容带旋转项的 geotransform。"""
    gt = ds.GetGeoTransform(can_return_null=True)
    if not gt or (gt[0] == 0 and gt[1] == 0):
        return None
    xs = [gt[0], gt[0] + gt[1] * width, gt[0] + gt[2] * height, gt[0] + gt[1] * width + gt[2] * height]
    ys = [gt[3], gt[3] + gt[4] * width, gt[3] + gt[5] * height, gt[3] + gt[4] * width + gt[5] * height]
    return (min(xs), min(ys), max(xs), max(ys))


def _crs_equals(crs: Any, code: int) -> bool:
    """与 EPSG:code 是否同一坐标系（忽略轴顺序）。

    GeoTIFF 里读回来的 WKT 经常丢了根节点的 ``AUTHORITY``，pyproj 匹配不到 EPSG
    而 ``equals`` 默认又按轴顺序比 —— 不忽略的话 4326 的小图会被误判成「其它
    坐标系」而去 warp。
    """
    try:
        return bool(crs.equals(CRS.from_epsg(code), ignore_axis_order=True))
    except TypeError:  # pragma: no cover - pyproj < 3.3 没有 ignore_axis_order
        return bool(crs.equals(CRS.from_epsg(code)))
    except Exception:  # pragma: no cover
        return False


def _epsg_of(crs: Any) -> int | None:
    """CRS → EPSG 码。没 AUTHORITY 的 WKT 只认领「等价于 4326/3857」，其余不猜。"""
    try:
        code = crs.to_epsg()
    except Exception:  # pragma: no cover
        code = None
    if code is not None:
        return int(code)
    for known in (4326, 3857):
        if _crs_equals(crs, known):
            return known
    return None


def _crs_info(wkt: str) -> tuple[str | None, int | None]:
    """WKT → (给前端显示的标签, EPSG 码)；认不出就是 ``(None, None)``。"""
    if not wkt or not _HAS_PYPROJ:
        return None, None
    try:
        crs = CRS.from_user_input(wkt)
    except Exception:
        return None, None
    code = _epsg_of(crs)
    return (f"EPSG:{code}" if code else (crs.name or None)), code


def _is_fast_crs(wkt: str, epsg: int | None) -> bool:
    """4326/3857（含 OGC:CRS84 这类同义 WKT）就是图上的坐标系，像素不用动。"""
    if epsg in (4326, 3857):
        return True
    if not wkt or not _HAS_PYPROJ:
        return False
    try:
        crs = CRS.from_user_input(wkt)
    except Exception:
        return False
    return _epsg_of(crs) in (4326, 3857)


def _warp_bounds(
    bounds: tuple[float, float, float, float] | None, wkt: str
) -> tuple[float, float, float, float] | None:
    """源四至 → EPSG:4326 的外接矩形（densify=21，含 UTM 边缘的弯曲）。

    warp 的 ``outputBounds`` 取这个矩形，所以转型后的数据集不会裁掉源边缘；
    转不了（认不出坐标系 / 极地、跨日界线给出 inf）就返回 None，调用方退回旧口径。
    """
    if bounds is None or not wkt or not _HAS_PYPROJ:
        return None
    try:
        source = CRS.from_user_input(wkt)
        transformer = Transformer.from_crs(
            source, CRS.from_epsg(4326), always_xy=True
        )
        west, south, east, north = transformer.transform_bounds(
            *bounds, densify_pts=21
        )
    except Exception as exc:
        logger.warning("栅格 warp 目标范围计算失败：%s", exc)
        return None
    if not all(math.isfinite(value) for value in (west, south, east, north)):
        return None
    if not (west < east and south < north):  # pragma: no cover - 退化四至
        return None
    return (west, south, east, north)


def _warp_to_4326(
    gdal: Any,
    ds: Any,
    bw: int,
    bh: int,
    output_bounds: tuple[float, float, float, float],
    path: Path,
) -> Any:
    """在内存里把栅格 warp 到 EPSG:4326（MEM，不落临时文件，调用方负责释放）。"""
    try:
        warped = gdal.Warp(
            "",
            ds,
            format="MEM",
            dstSRS=WARP_DST_SRS,
            width=int(bw),
            height=int(bh),
            outputBounds=output_bounds,
            resampleAlg=WARP_RESAMPLE,
            # 源没有 nodata 时，源足迹之外靠 alpha=0 标出（不然是黑边）。
            dstAlpha=True,
            warpOptions=[f"NUM_THREADS={WARP_THREADS}"],
        )
    except Exception as exc:
        raise _open_failure(path, f"重投影到 {WARP_DST_SRS} 失败：{exc}") from exc
    if warped is None:
        raise _open_failure(
            path,
            f"重投影到 {WARP_DST_SRS} 失败："
            f"{_gdal_error(gdal) or 'warper 没有返回数据集'}",
        )
    return warped


def _gdal_mask(
    gdal: Any,
    band: Any,
    width: int,
    height: int,
    bw: int,
    bh: int,
    array: np.ndarray,
    nodata: float | None,
) -> np.ndarray | None:
    """透明掩膜 = 掩膜波段为 0 的像素 ∪ NoData 像素。"""
    mask: np.ndarray | None = None
    try:
        mask_band = band.GetMaskBand()
        flags = int(mask_band.GetMaskFlags())
    except Exception:  # pragma: no cover - 老格式没有掩膜
        mask_band, flags = None, 0
    if mask_band is not None and flags != int(gdal.GMF_ALL_VALID):
        try:
            raw = mask_band.ReadAsArray(0, 0, width, height, buf_xsize=bw, buf_ysize=bh)
        except Exception:  # pragma: no cover
            raw = None
        if raw is not None:
            mask = np.asarray(raw) == 0
    nodata_mask = _nodata_mask(array, nodata)
    if nodata_mask is not None:
        mask = nodata_mask if mask is None else (mask | nodata_mask)
    return mask


def _read_with_gdal(
    gdal: Any, path: Path, indexes: Sequence[int], target: int
) -> _RasterWindow:
    # 不调 gdal.UseExceptions()：那是**全局**开关，会把同进程里 ogr 的失败也从
    # 「返回 None」变成抛异常（filegdb_view 靠 None 判错）。这里两种模式都接住：
    # 抛就取异常文案，不抛就取 GetLastErrorMsg()。
    try:
        ds = gdal.Open(str(path), gdal.GA_ReadOnly)
    except Exception as exc:
        raise _open_failure(path, str(exc) or _gdal_error(gdal)) from exc
    if ds is None:
        raise _open_failure(path, _gdal_error(gdal) or "GDAL 打不开该文件")
    try:
        width, height = int(ds.RasterXSize), int(ds.RasterYSize)
        band_count = int(ds.RasterCount)
        if width <= 0 or height <= 0 or band_count <= 0:
            raise _open_failure(path, "该文件没有栅格像素")
        if max(indexes) > band_count:
            raise RasterRenderError(
                "bad_bands",
                f"波段 {max(indexes)} 超出范围（该栅格只有 {band_count} 个波段）",
                band_count=band_count,
            )
        bw, bh = _buffer_size(width, height, target)
        source_wkt = ds.GetProjection() or ""
        crs_label, epsg = _crs_info(source_wkt)
        read_ds = ds
        read_w, read_h = width, height
        reproject = "none"
        warped = None
        if not _is_fast_crs(source_wkt, epsg):
            # 像素级重投影：非 4326/3857 一律先 warp（DAIR-426）。目标范围用
            # pyproj 的 densify=21 外接矩形（含 UTM 边缘的弯曲，不裁掉边缘像素），
            # 之后 bbox 直接读 warp 结果的 geotransform。
            out_bounds = _warp_bounds(_gdal_bounds(ds, width, height), source_wkt)
            if out_bounds is None:
                # 认不出坐标系/转不了——退回旧口径，让前端照旧挂提示。
                reproject = "bbox-only"
            else:
                warped = _warp_to_4326(gdal, ds, bw, bh, out_bounds, path)
                read_ds = warped
                read_w, read_h = int(warped.RasterXSize), int(warped.RasterYSize)
                reproject = "pixel"
        # dstAlpha 让 warp 出来的填充区（源足迹之外）有 alpha=0，源没有 nodata
        # 时也不会变成黑边；它是最后一个波段。
        alpha_band = None
        if warped is not None and int(warped.RasterCount) == band_count + 1:
            alpha_band = warped.GetRasterBand(int(warped.RasterCount))
        alpha_zeros = None
        if alpha_band is not None:
            alpha = alpha_band.ReadAsArray(0, 0, read_w, read_h)
            if alpha is not None:
                alpha_zeros = np.asarray(alpha) == 0
        samples: list[_Sample] = []
        for index in indexes:
            band = read_ds.GetRasterBand(index)
            if band is None:  # pragma: no cover
                raise _open_failure(path, f"取不到第 {index} 波段")
            try:
                # 关键：buf 尺寸 = 目标尺寸，GDAL 在读取时降采样，不整幅进内存。
                # warp 过的数据集已经就是 bw×bh，buf 与它相等，等于不再重采样。
                raw = band.ReadAsArray(
                    0, 0, read_w, read_h, buf_xsize=bw, buf_ysize=bh
                )
            except Exception as exc:
                raise _open_failure(path, f"读第 {index} 波段失败：{exc}") from exc
            if raw is None:
                raise _open_failure(
                    path, f"读第 {index} 波段失败：{_gdal_error(gdal) or '未知原因'}"
                )
            array = np.ascontiguousarray(raw, dtype=np.float32)
            nodata = band.GetNoDataValue()
            mask = _gdal_mask(gdal, band, read_w, read_h, bw, bh, array, nodata)
            if alpha_zeros is not None:
                mask = alpha_zeros if mask is None else (mask | alpha_zeros)
            # 报给用户的是**源**波段的 nodata：warp 之后目标波段常常没有补
            # nodata 元数据（透明由 alpha 波段承担），但用户关心的是原值。
            source_band = ds.GetRasterBand(index)
            source_nodata = source_band.GetNoDataValue() if warped is not None else nodata
            samples.append(
                _Sample(
                    data=array,
                    mask=mask,
                    nodata=None if source_nodata is None else float(source_nodata),
                    # 统计里报**源**波段的类型（warp 会改写出图缓冲的 dtype）
                    dtype_name=gdal.GetDataTypeName(source_band.DataType),
                )
            )
        return _RasterWindow(
            width=width,
            height=height,
            band_count=band_count,
            samples=samples,
            bounds=_gdal_bounds(read_ds, read_w, read_h),
            wkt=read_ds.GetProjection() or "",
            reproject=reproject,
            crs=crs_label,
        )
    finally:
        # GDAL 的 Dataset 必须显式释放：Windows 上不释放会一直攥着文件锁。
        # MEM warper 同样要显式释放，否则大栅格连续请求会一直涨 RSS。
        warped = None
        ds = None


# ---------------------------------------------------------------- arcpy 兜底
def _read_with_arcpy(
    arcpy: Any, path: Path, indexes: Sequence[int], target: int, cache_dir: Path
) -> _RasterWindow:
    """没有 GDAL 时的兜底：``Resample`` 到目标尺寸后再读成 numpy（不整幅进内存）。"""
    try:
        desc = arcpy.Describe(str(path))
        width = int(getattr(desc, "width", 0) or 0)
        height = int(getattr(desc, "height", 0) or 0)
        band_count = int(getattr(desc, "bandCount", 0) or 0)
        extent = desc.extent
        xmin, ymin = float(extent.XMin), float(extent.YMin)
        xmax, ymax = float(extent.XMax), float(extent.YMax)
    except Exception as exc:
        raise _open_failure(path, f"arcpy 打不开该文件：{exc}") from exc
    if width <= 0 or height <= 0 or band_count <= 0:
        raise _open_failure(path, "arcpy 读不到栅格尺寸/波段（可能不是栅格）")
    if max(indexes) > band_count:
        raise RasterRenderError(
            "bad_bands",
            f"波段 {max(indexes)} 超出范围（该栅格只有 {band_count} 个波段）",
            band_count=band_count,
        )

    bw, bh = _buffer_size(width, height, target)
    cell = max((xmax - xmin) / bw, (ymax - ymin) / bh)
    scratch = Path(cache_dir) / f"_arcpy_{os.getpid()}_{time.time_ns()}"
    out_tif = scratch / "resampled.tif"
    resampled = None
    try:
        scratch.mkdir(parents=True, exist_ok=True)
        arcpy.management.Resample(str(path), str(out_tif), cell, "NEAREST")
        resampled = arcpy.Raster(str(out_tif))
        nodata = getattr(resampled, "noDataValue", None)
        array = np.asarray(arcpy.RasterToNumPyArray(resampled))
        if array.ndim == 2:
            array = array[np.newaxis, ...]
        if array.ndim != 3 or array.shape[0] < max(indexes):
            raise _open_failure(path, f"arcpy 返回了意外的数组形状 {array.shape}")
        samples: list[_Sample] = []
        for index in indexes:
            band_array = np.ascontiguousarray(array[index - 1], dtype=np.float32)
            samples.append(
                _Sample(
                    data=band_array,
                    mask=_nodata_mask(band_array, nodata),
                    nodata=None if nodata is None else float(nodata),
                    dtype_name=str(array.dtype),
                )
            )
        wkt = ""
        try:
            wkt = desc.spatialReference.exportToString() or ""
        except Exception:  # pragma: no cover - 坐标系未知
            wkt = ""
        return _RasterWindow(
            width=width,
            height=height,
            band_count=band_count,
            samples=samples,
            bounds=(xmin, ymin, xmax, ymax),
            wkt=wkt,
            # 这条兜底没有 GDAL，warp 不了：非 4326/3857 只能继续 bbox-only。
            reproject="none",
            crs=_crs_info(wkt)[0],
        )
    except RasterRenderError:
        raise
    except Exception as exc:
        raise _open_failure(path, f"arcpy 读取栅格失败：{exc}") from exc
    finally:
        # Resample 的临时 tif 会被 arcpy 攥住到对象释放为止（Windows 文件锁）：
        # 先扔对象、再 Delete、最后才 rmtree，否则缓存目录会攒一堆 _arcpy_* 垃圾。
        resampled = None
        try:
            if out_tif.exists():
                arcpy.management.Delete(str(out_tif))
        except Exception:  # pragma: no cover - 删不掉就交给 rmtree 兜底
            pass
        shutil.rmtree(scratch, ignore_errors=True)


def _read_raster(
    path: Path, indexes: Sequence[int], target: int, cache_dir: Path
) -> _RasterWindow:
    gdal = _load_gdal()
    if gdal is not None:
        return _read_with_gdal(gdal, path, indexes, target)
    arcpy = _load_arcpy()
    if arcpy is not None:
        return _read_with_arcpy(arcpy, path, indexes, target, cache_dir)
    raise RasterRenderError(
        "raster_backend_unavailable",
        "当前解释器没有 GDAL，请用 giscli web 启动（arcgispro-py3 自带 osgeo）",
        status=503,
        suggestion="用 giscli web 启动服务（ArcGIS Pro 的 arcgispro-py3 自带 GDAL），或运行 giscli doctor 检查环境",
    )


# ---------------------------------------------------------------- 拉伸 / 上色
def _stretch_bounds(
    sample: _Sample, mode: str, percent: tuple[float, float]
) -> tuple[float | None, float | None, float | None, float | None]:
    """→ (拉伸下界, 拉伸上界, 数据 min, 数据 max)；全 NoData 时四个都是 None。"""
    data = sample.data
    valid = data.ravel() if sample.mask is None else data[~sample.mask]
    if valid.size == 0:
        return None, None, None, None
    vmin = float(valid.min())
    vmax = float(valid.max())
    if mode == "percent":
        low = float(np.percentile(valid, percent[0]))
        high = float(np.percentile(valid, percent[1]))
    elif mode == "stddev":
        mean = float(valid.mean())
        sigma = float(valid.std())
        low = mean - STDDEV_K * sigma
        high = mean + STDDEV_K * sigma
    else:
        low, high = vmin, vmax
    # 拉伸界收进真实数据范围：否则 stddev 会把对比度摊平（永远到不了 0/255）。
    low = max(low, vmin)
    high = min(high, vmax)
    if not high > low:  # 常量栅格 / 分位点重合
        low, high = vmin, vmax
    return low, high, vmin, vmax


def _normalize(data: np.ndarray, low: float | None, high: float | None) -> np.ndarray:
    if low is None or high is None:
        return np.zeros(data.shape, dtype=np.float32)
    span = high - low
    if span <= 0:  # 常量栅格：画中灰，别除零
        return np.full(data.shape, 0.5, dtype=np.float32)
    norm = (data - low) / span
    return np.clip(norm, 0.0, 1.0, out=norm)


def _to_u8(norm: np.ndarray) -> np.ndarray:
    return np.clip(norm * 255.0 + 0.5, 0.0, 255.0).astype(np.uint8)


def _ramp_lut(name: str) -> np.ndarray:
    lut = _RAMPS.get(name)
    if lut is not None:
        return lut
    anchors = _RAMP_ANCHORS[name]
    positions = np.array([item[0] for item in anchors], dtype=np.float64)
    colors = np.array([item[1] for item in anchors], dtype=np.float64)
    xs = np.linspace(0.0, 1.0, 256)
    lut = np.stack(
        [np.interp(xs, positions, colors[:, channel]) for channel in range(3)], axis=-1
    )
    lut = np.clip(lut + 0.5, 0, 255).astype(np.uint8)
    _RAMPS[name] = lut
    return lut


def _colorize(norm: np.ndarray, name: str) -> np.ndarray:
    return _ramp_lut(name)[_to_u8(norm)]


def _render_samples(
    indexes: Sequence[int],
    samples: Sequence[_Sample],
    stretch: str,
    percent: tuple[float, float],
    ramp: str,
) -> tuple[np.ndarray, list[dict[str, Any]], str]:
    """→ (RGBA 数组, 逐波段统计, 实际用的色带)。"""
    normalized: list[np.ndarray] = []
    per_band: list[dict[str, Any]] = []
    alpha: np.ndarray | None = None
    for index, sample in zip(indexes, samples):
        low, high, vmin, vmax = _stretch_bounds(sample, stretch, percent)
        normalized.append(_normalize(sample.data, low, high))
        per_band.append(
            {
                "band": int(index),
                "dtype": sample.dtype_name,
                "min": vmin,
                "max": vmax,
                "lo": low,
                "hi": high,
                "nodata": _json_number(sample.nodata),
            }
        )
        if sample.mask is not None:
            alpha = sample.mask.copy() if alpha is None else (alpha | sample.mask)

    height, width = normalized[0].shape
    rgba = np.empty((height, width, 4), dtype=np.uint8)
    if len(normalized) == 1:
        rgb = _colorize(normalized[0], ramp)
        ramp_used = ramp
    else:
        rgb = np.stack([_to_u8(item) for item in normalized], axis=-1)
        ramp_used = "rgb"
    rgba[..., :3] = rgb
    if alpha is None:
        rgba[..., 3] = 255
    else:
        rgba[..., 3] = np.where(alpha, 0, 255).astype(np.uint8)
    return rgba, per_band, ramp_used


def _json_number(value: float | None) -> float | None:
    """NaN / inf 不能进 JSON（会写成非法的 ``NaN``），映射成 null。"""
    if value is None:
        return None
    number = float(value)
    return number if math.isfinite(number) else None


def _encode_png(rgba: np.ndarray) -> bytes:
    from PIL import Image

    buffer = io.BytesIO()
    Image.fromarray(rgba).save(buffer, format="PNG", compress_level=6)
    return buffer.getvalue()


# ---------------------------------------------------------------- 坐标转换
def _to_4326(
    bounds: tuple[float, float, float, float] | None, wkt: str
) -> tuple[list[float] | None, str | None]:
    """栅格四至 → EPSG:4326；同时给出 ``reproject`` 标记。

    只给没做过像素级 warp 的路径用（arcpy 兜底 / 认不出 CRS 时退回旧口径）：
    4326 与 3857 的像素本来就在图上的坐标系里，标记为 ``"none"``；其余为
    ``"bbox-only"``（只转了四至）。
    """
    if bounds is None or not _HAS_PYPROJ:
        return None, None
    try:
        source = CRS.from_user_input(wkt) if wkt else None
    except Exception:
        source = None
    if source is None:
        return None, None
    try:
        epsg = _epsg_of(source)
    except Exception:  # pragma: no cover
        epsg = None
    if epsg == 4326:
        return [round(float(value), 8) for value in bounds], "none"
    try:
        transformer = Transformer.from_crs(source, CRS.from_epsg(4326), always_xy=True)
        west, south, east, north = transformer.transform_bounds(*bounds, densify_pts=21)
    except Exception as exc:  # pragma: no cover - 认不出的坐标系
        logger.warning("栅格 bbox 重投影失败：%s", exc)
        return None, None
    if not all(math.isfinite(value) for value in (west, south, east, north)):
        return None, None
    return (
        [round(west, 8), round(south, 8), round(east, 8), round(north, 8)],
        # 3857 的像素本来就是 Web Mercator，只有标签要换，不算「只转四至」。
        "none" if epsg == 3857 else "bbox-only",
    )


# ---------------------------------------------------------------- 缓存
_HEX32 = re.compile(r"^[0-9a-f]{32}$")


def cache_path(cache_dir: str | Path, digest: str) -> Path:
    """哈希 id → PNG 路径（只认 32 位十六进制，杜绝路径穿越）。"""
    name = str(digest or "").strip().lower()
    if not _HEX32.match(name):
        raise RasterRenderError("bad_id", "图片 id 不合法（应为 32 位十六进制）")
    return Path(cache_dir) / f"{name}.png"


#: 源 CRS 探针的内存缓存：仅用于缓存键，按 (path, mtime, size) 记。
_CRS_MEMO: dict[tuple[str, float, int], str] = {}
_CRS_MEMO_LIMIT = 512


def _source_crs_key(path: Path, mtime: float, file_size: int) -> str:
    """缓存键里的源 CRS（只读头，按文件身份记下来，命中缓存不重复 open）。

    同一个 path+mtime+size 的文件的 CRS 不会变，所以这个值对同一份数据是稳定的；
    旧口径（v1）的图不会混进来，因为键里还带了 ``dst`` 与 ``resample``。
    """
    key = (str(path), float(mtime), int(file_size))
    cached = _CRS_MEMO.get(key)
    if cached is not None:
        return cached
    label = "unknown"
    gdal = _load_gdal()
    if gdal is not None:
        ds = None
        try:
            ds = gdal.Open(str(path), gdal.GA_ReadOnly)
            if ds is not None:
                label = _crs_info(ds.GetProjection() or "")[0] or "unknown"
        except Exception:  # pragma: no cover - 打不开就交给读取路径报错
            label = "unknown"
        finally:
            ds = None
    if len(_CRS_MEMO) >= _CRS_MEMO_LIMIT:  # pragma: no cover - 正常不会撞到
        _CRS_MEMO.clear()
    _CRS_MEMO[key] = label
    return label


def _cache_key(
    path: Path,
    mtime: float,
    file_size: int,
    indexes: Sequence[int],
    stretch: str,
    percent: tuple[float, float],
    ramp: str,
    size: int,
    src_crs: str = "unknown",
) -> str:
    return "|".join(
        [
            f"v{SCHEMA}",
            str(path),
            f"{mtime:.6f}",
            str(int(file_size)),
            ",".join(str(index) for index in indexes),
            stretch,
            f"{percent[0]:g},{percent[1]:g}",
            ramp,
            str(int(size)),
            # DAIR-426：旧口径（只转 bbox）的图不能当成新图用，键里带源 CRS +
            # 目标 CRS + 重采样方式；位图本身就对应这三者。
            f"src={src_crs}",
            f"dst={WARP_DST_SRS}",
            f"resample={WARP_RESAMPLE}",
        ]
    )


def _read_cache(png_file: Path, meta_file: Path) -> dict[str, Any] | None:
    if not png_file.is_file():
        return None
    try:
        if png_file.stat().st_size <= 0:  # pragma: no cover - 写一半崩了
            return None
        payload = json.loads(meta_file.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(payload, dict) or not payload.get("png_url"):
        return None
    return payload


def _write_cache(png_file: Path, meta_file: Path, png: bytes, payload: dict[str, Any]) -> None:
    suffix = f".{os.getpid()}.tmp"
    tmp_png = png_file.with_name(png_file.name + suffix)
    tmp_meta = meta_file.with_name(meta_file.name + suffix)
    tmp_png.write_bytes(png)
    tmp_meta.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp_png, png_file)
    os.replace(tmp_meta, meta_file)


# ---------------------------------------------------------------- 对外入口
def render_raster_image(
    path: str | Path,
    cache_dir: str | Path,
    *,
    bands: str = "1",
    stretch: str = "minmax",
    percent: str = "2,98",
    ramp: str = DEFAULT_RAMP,
    size: int = DEFAULT_SIZE,
    refresh: bool = False,
) -> dict[str, Any]:
    """栅格 → PNG + 元数据（命中缓存时不再读数据文件）。

    返回体（与路由契约一致）::

        {png_url, width, height, bbox, bands, band_count, stretch, ramp,
         stats: {per_band: [{band,dtype,min,max,lo,hi,nodata}], nodata},
         crs, reproject, source_size, cached, elapsed_ms}

    ``bands`` 是 1 个序号（单波段，按 ``ramp`` 上色）或 3 个（R,G,B 逐波段拉伸后
    合成，``ramp`` 被忽略、返回体里给 ``"rgb"``）。``size`` 是**长边**像素上限。
    非 4326/3857 的栅格会先在内存里 warp 到 4326 再出图（``reproject="pixel"``），
    ``bbox`` 因此与图上的像元逐位对齐。
    """
    started = time.perf_counter()
    raster_path = Path(path)
    indexes = _parse_bands(bands)
    percent_pair = _parse_percent(percent)
    stretch_name = str(stretch or "minmax").strip().lower()
    if stretch_name not in STRETCHES:
        raise RasterRenderError(
            "bad_stretch", f"stretch 只接受 {' / '.join(STRETCHES)}：{stretch!r}"
        )
    ramp_name = str(ramp or DEFAULT_RAMP).strip().lower()
    if ramp_name not in RAMP_NAMES:
        raise RasterRenderError(
            "bad_ramp", f"ramp 只接受 {' / '.join(RAMP_NAMES)}：{ramp!r}"
        )
    try:
        target = int(size)
    except (TypeError, ValueError):
        raise RasterRenderError("bad_size", f"size 必须是整数：{size!r}") from None
    if not MIN_SIZE <= target <= MAX_SIZE:
        raise RasterRenderError(
            "bad_size", f"size 必须在 {MIN_SIZE}–{MAX_SIZE} 之间：{target}"
        )

    try:
        stat = raster_path.stat()
    except OSError as exc:
        raise RasterRenderError(
            "not_found", f"数据文件不存在：{exc}", status=404, path=str(raster_path)
        ) from exc
    if not raster_path.is_file():
        raise RasterRenderError(
            "not_found", "数据文件不存在", status=404, path=str(raster_path)
        )

    digest = hashlib.sha256(
        _cache_key(
            raster_path,
            stat.st_mtime,
            stat.st_size,
            indexes,
            stretch_name,
            percent_pair,
            ramp_name,
            target,
            _source_crs_key(raster_path, stat.st_mtime, stat.st_size),
        ).encode("utf-8")
    ).hexdigest()[:32]
    cache_dir = Path(cache_dir)
    png_file = cache_path(cache_dir, digest)
    meta_file = cache_dir / f"{digest}.json"

    if not refresh:
        cached = _read_cache(png_file, meta_file)
        if cached is not None:
            cached["cached"] = True
            cached["elapsed_ms"] = round((time.perf_counter() - started) * 1000, 2)
            return cached

    raster = _read_raster(raster_path, indexes, target, cache_dir)
    rgba, per_band, ramp_used = _render_samples(
        indexes, raster.samples, stretch_name, percent_pair, ramp_name
    )
    if raster.reproject == "pixel":
        # 已经把像元 warp 到 4326，四至就是 warp 结果的 geotransform，不再转。
        if raster.bounds is None:  # pragma: no cover - warp 结果一定有 geotransform
            bbox, reproject = None, "bbox-only"
        else:
            bbox = [round(float(value), 8) for value in raster.bounds]
            reproject = "pixel"
    else:
        bbox, reproject = _to_4326(raster.bounds, raster.wkt)
    height, width = rgba.shape[0], rgba.shape[1]
    payload: dict[str, Any] = {
        "path": str(raster_path),
        "png_url": f"/api/catalog/raster/image.png?id={digest}",
        "width": width,
        "height": height,
        "bbox": bbox,
        "bands": list(indexes),
        "band_count": int(raster.band_count),
        "stretch": stretch_name,
        "ramp": ramp_used,
        "stats": {
            "per_band": per_band,
            "nodata": per_band[0]["nodata"] if per_band else None,
        },
        "crs": raster.crs,
        "reproject": reproject,
        "source_size": [int(raster.width), int(raster.height)],
    }
    png = _encode_png(rgba)
    try:
        cache_dir.mkdir(parents=True, exist_ok=True)
        _write_cache(png_file, meta_file, png, payload)
    except OSError as exc:  # pragma: no cover - 缓存目录只读时仍然把这次的图给出去
        logger.warning("栅格出图缓存写入失败 %s: %s", png_file, exc)
    payload["cached"] = False
    payload["elapsed_ms"] = round((time.perf_counter() - started) * 1000, 2)
    return payload


__all__ = [
    "CACHE_SUBDIR",
    "DEFAULT_SIZE",
    "MAX_SIZE",
    "MIN_SIZE",
    "RasterRenderError",
    "backend_name",
    "cache_path",
    "render_raster_image",
]
