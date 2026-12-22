# -*- coding: utf-8 -*-
"""CRS 真伪矛盾判定与中国坐标系指纹反演（R-A1 / R-A2，纯 pyproj + 数学公式）。

核心规则：
- R-A1：声明地理坐标系而坐标超出 [-180,180]×[-90,90] → ``CONTRADICTED_LIE``；
        声明米制投影坐标系而坐标完全落在经纬度范围 → ``CONTRADICTED_LIE``；
        无 .prj / wkid=0 → ``MISSING``。
- R-A2：中国 3°/6° 分带加带号指纹（13–23 六度带、25–45 三度带）、无带号 GK/UTM 指纹、
        Web Mercator 3857 指纹；若有控制点 CSV 或同工作区可信参考图层，基于 pyproj
        遍历候选 EPSG 计算残差，高置信（残差 <50m）输出唯一 ``inferred_wkid``。
"""

from __future__ import annotations

import csv
import math
import statistics
from pathlib import Path
from typing import Any, Mapping, Sequence

from .schema import CrsForensics, CrsVerdict

#: 明确为地理坐标系的常用 EPSG 集合。
GEOGRAPHIC_WKIDS: frozenset[int] = frozenset(
    {
        4326,  # WGS 84
        4490,  # CGCS2000
        4480,  # CGCS2000 (3D)
        4479,  # CGCS2000 (geocentric)
        4610,  # Xian 1980
        4214,  # Beijing 1954
        4258,  # ETRS89
        4269,  # NAD83
        4267,  # NAD27
        4283,  # GDA94
        4322,  # WGS 72
        4617,  # NAD83(CSRS)
        4979,  # WGS 84 (3D)
    }
)

_GEOGRAPHIC_NAME_HINTS = ("gcs_", "geographic", "longlat", "地理", "geogcs")
_PROJECTED_NAME_HINTS = (
    "projcs",
    "utm",
    "mercator",
    "gauss",
    "gk",
    "albers",
    "lambert",
    "ease",
    "projected",
    "transverse",
)

#: 常见中国投影 EPSG 族（优先 CGCS2000，再覆盖 UTM / Web Mercator / Xian80 / BJ54 / 等积）。
CHINA_NO_ZONE_CGCS2000_3DEG = tuple(range(4534, 4555))  # CM 75E .. 135E
CHINA_ZONE_CGCS2000_3DEG = tuple(range(4513, 4534))     # Zone 25 .. 45
CHINA_NO_ZONE_CGCS2000_6DEG = tuple(range(4502, 4513))  # CM 75E .. 135E (step 6)
CHINA_ZONE_CGCS2000_6DEG = tuple(range(4491, 4502))     # Zone 13 .. 23
CHINA_UTM_NORTH = tuple(range(32643, 32654))            # UTM 43N .. 53N
CHINA_NO_ZONE_XIAN80_3DEG = tuple(range(2370, 2391))    # CM 75E .. 135E
CHINA_ZONE_XIAN80_3DEG = tuple(range(2349, 2370))       # Zone 25 .. 45
CHINA_NO_ZONE_BJ54_3DEG = tuple(range(2422, 2443))      # CM 75E .. 135E
CHINA_ZONE_BJ54_3DEG = tuple(range(2401, 2422))         # Zone 25 .. 45
CHINA_EQUAL_AREA = (6933, 3410)


def is_wkid_geographic(wkid: int | None, crs_name: str = "") -> bool | None:
    """判定一个声明的 CRS 是地理坐标系（True）、投影坐标系（False）还是未知（None）。"""
    if wkid is not None and wkid > 0:
        if int(wkid) in GEOGRAPHIC_WKIDS:
            return True
        try:
            from pyproj import CRS

            crs = CRS.from_epsg(int(wkid))
            return bool(crs.is_geographic)
        except Exception:
            pass
        if (
            2000 <= wkid < 4000
            or 4491 <= wkid <= 4554
            or 32601 <= wkid <= 32760
            or wkid in (3857, 3395, 6933, 3410, 102025, 102100)
        ):
            return False
    low = str(crs_name or "").strip().lower()
    if not low or low in {"unknown", "none"}:
        return None
    if any(tok in low for tok in _PROJECTED_NAME_HINTS):
        return False
    if any(tok in low for tok in _GEOGRAPHIC_NAME_HINTS):
        return True
    return None


def _bbox_in_lonlat_range(bbox: Sequence[float]) -> bool:
    if len(bbox) < 4:
        return False
    xmin, ymin, xmax, ymax = (float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3]))
    if not all(math.isfinite(v) for v in (xmin, ymin, xmax, ymax)):
        return False
    return -180.5 <= xmin <= 180.5 and -180.5 <= xmax <= 180.5 and -90.5 <= ymin <= 90.5 and -90.5 <= ymax <= 90.5


def _bbox_is_metric_scale(bbox: Sequence[float]) -> bool:
    if len(bbox) < 4:
        return False
    xmin, ymin, xmax, ymax = (float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3]))
    if not all(math.isfinite(v) for v in (xmin, ymin, xmax, ymax)):
        return False
    return max(abs(xmin), abs(xmax)) > 180.5 or max(abs(ymin), abs(ymax)) > 90.5


def fingerprint_china_crs(bbox: Sequence[float]) -> list[dict[str, Any]]:
    """仅凭坐标包络做中国坐标系 / Web Mercator / UTM 指纹粗筛（R-A2，零外部数据）。"""
    if len(bbox) < 4:
        return []
    xmin, ymin, xmax, ymax = (float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3]))
    if not all(math.isfinite(v) for v in (xmin, ymin, xmax, ymax)):
        return []
    cx = 0.5 * (xmin + xmax)
    cy = 0.5 * (ymin + ymax)
    candidates: list[dict[str, Any]] = []

    # 1) 经纬度范围
    if _bbox_in_lonlat_range(bbox):
        in_china = 70.0 <= cx <= 140.0 and 15.0 <= cy <= 56.0
        candidates.append(
            {
                "epsg": 4326,
                "confidence": 0.65 if in_china else 0.75,
                "residual_m": None,
                "reason": "坐标落在经纬度范围 [-180,180]×[-90,90]（WGS84）",
            }
        )
        if in_china:
            candidates.append(
                {
                    "epsg": 4490,
                    "confidence": 0.65,
                    "residual_m": None,
                    "reason": "坐标落在中国经纬度范围（CGCS2000）",
                }
            )
        return candidates

    # 2) 中国 3° 带加带号（X ∈ [25_000_000, 45_999_999], Y ∈ [1_500_000, 6_500_000]）
    if 25_000_000.0 <= cx <= 45_999_999.0 and 1_000_000.0 <= cy <= 6_500_000.0:
        zone = int(cx // 1_000_000)
        if 25 <= zone <= 45:
            cm = 3 * zone
            cgcs_epsg = 4513 + (zone - 25)
            xian_epsg = 2349 + (zone - 25)
            bj54_epsg = 2401 + (zone - 25)
            candidates.append(
                {
                    "epsg": cgcs_epsg,
                    "confidence": 0.90,
                    "residual_m": None,
                    "reason": f"8位东坐标带号 {zone}（3°带 CM {cm}°E），CGCS2000",
                }
            )
            candidates.append(
                {
                    "epsg": xian_epsg,
                    "confidence": 0.75,
                    "residual_m": None,
                    "reason": f"8位东坐标带号 {zone}（3°带 CM {cm}°E），Xian 1980",
                }
            )
            candidates.append(
                {
                    "epsg": bj54_epsg,
                    "confidence": 0.60,
                    "residual_m": None,
                    "reason": f"8位东坐标带号 {zone}（3°带 CM {cm}°E），Beijing 1954",
                }
            )
            return candidates

    # 3) 中国 6° 带加带号（X ∈ [13_000_000, 23_999_999], Y ∈ [1_500_000, 6_500_000]）
    if 13_000_000.0 <= cx <= 23_999_999.0 and 1_000_000.0 <= cy <= 6_500_000.0:
        zone = int(cx // 1_000_000)
        if 13 <= zone <= 23:
            cm = 6 * zone - 3
            cgcs_epsg = 4491 + (zone - 13)
            xian_epsg = 2327 + (zone - 13)
            candidates.append(
                {
                    "epsg": cgcs_epsg,
                    "confidence": 0.88,
                    "residual_m": None,
                    "reason": f"8位东坐标带号 {zone}（6°带 CM {cm}°E），CGCS2000",
                }
            )
            candidates.append(
                {
                    "epsg": xian_epsg,
                    "confidence": 0.72,
                    "residual_m": None,
                    "reason": f"8位东坐标带号 {zone}（6°带 CM {cm}°E），Xian 1980",
                }
            )
            # 若同时落在 Web Mercator 范围（X 13M~15.5M，例如中国东部），也保留 3857 备选
            if cx <= 15_500_000.0 and 1_800_000.0 <= cy <= 7_500_000.0:
                candidates.append(
                    {
                        "epsg": 3857,
                        "confidence": 0.65,
                        "residual_m": None,
                        "reason": "坐标同时落在 Web Mercator（EPSG:3857）中国东部范围",
                    }
                )
            return candidates

    # 4) Web Mercator 强疑似（X ∈ [7_000_000, 15_500_000], Y ∈ [1_800_000, 7_500_000]）
    if 7_000_000.0 <= cx <= 15_500_000.0 and 1_800_000.0 <= cy <= 7_500_000.0:
        candidates.append(
            {
                "epsg": 3857,
                "confidence": 0.85,
                "residual_m": None,
                "reason": "坐标范围符合中国区域 Web Mercator（EPSG:3857）特征",
            }
        )
        candidates.append(
            {
                "epsg": 6933,
                "confidence": 0.40,
                "residual_m": None,
                "reason": "可选全球圆柱等积投影（EPSG:6933）",
            }
        )
        return candidates

    # 5) 无带号高斯-克吕格 / UTM（500km 东伪偏移）
    if -500_000.0 <= xmin and xmax <= 1_500_000.0 and 1_500_000.0 <= cy <= 6_500_000.0:
        candidates.append(
            {
                "epsg": 4547,
                "confidence": 0.45,
                "residual_m": None,
                "reason": "坐标符合无带号高斯-克吕格（500km 东伪偏移）或 UTM 特征，需控制点/参考图层精定中央经线",
            }
        )
        candidates.append(
            {
                "epsg": 32650,
                "confidence": 0.35,
                "residual_m": None,
                "reason": "无带号米制坐标备选 UTM 北半球分带",
            }
        )
        return candidates

    # 6) 全球范围 Web Mercator（非中国区域，如北美/欧洲）
    if abs(cx) <= 20_050_000.0 and abs(cy) <= 20_050_000.0 and max(abs(cx), abs(cy)) > 1_500_000.0:
        candidates.append(
            {
                "epsg": 3857,
                "confidence": 0.50,
                "residual_m": None,
                "reason": "米制坐标量级符合 Web Mercator（EPSG:3857）范围",
            }
        )
    return candidates


def load_control_points_csv(path: str | Path) -> list[dict[str, Any]]:
    """读取控制点 CSV（自动识别 name/code + lon/lat 列）。"""
    p = Path(path)
    if not p.is_file() or p.stat().st_size > 2 * 1024 * 1024:
        return []
    text = None
    for enc in ("utf-8-sig", "utf-8", "gb18030", "gbk"):
        try:
            text = p.read_text(encoding=enc)
            break
        except UnicodeDecodeError:
            continue
    if not text:
        return []
    rows = list(csv.DictReader(text.splitlines()))
    if not rows:
        return []
    cols = [str(c).strip() for c in (rows[0].keys() or []) if c]
    low = {c.lower(): c for c in cols}
    lon_col = next((low[k] for k in ("lon", "lng", "longitude", "x", "经度") if k in low), None)
    lat_col = next((low[k] for k in ("lat", "latitude", "y", "纬度") if k in low), None)
    if not lon_col or not lat_col:
        return []
    name_col = next(
        (low[k] for k in ("name", "county", "code", "adcode", "id", "名称", "县名") if k in low),
        None,
    )
    out: list[dict[str, Any]] = []
    for row in rows[:500]:
        try:
            lon = float(str(row.get(lon_col) or "").strip())
            lat = float(str(row.get(lat_col) or "").strip())
        except ValueError:
            continue
        if not (-180.0 <= lon <= 180.0 and -90.0 <= lat <= 90.0):
            continue
        item: dict[str, Any] = {"lon": lon, "lat": lat}
        if name_col:
            item["name"] = str(row.get(name_col) or "").strip()
            item["key_field"] = name_col
        out.append(item)
    return out


def _candidate_epsg_pool(bbox: Sequence[float], sample_lons: Sequence[float] = ()) -> list[int]:
    """根据坐标范围和样本经度生成需要测试的 EPSG 候选池。"""
    pool: list[int] = []
    xmin, ymin, xmax, ymax = (float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3]))
    cx = 0.5 * (xmin + xmax)

    # 带号优先
    if 25_000_000.0 <= cx <= 45_999_999.0:
        zone = int(cx // 1_000_000)
        if 25 <= zone <= 45:
            pool.extend([4513 + (zone - 25), 2349 + (zone - 25), 2401 + (zone - 25)])
    elif 13_000_000.0 <= cx <= 23_999_999.0:
        zone = int(cx // 1_000_000)
        if 13 <= zone <= 23:
            pool.extend([4491 + (zone - 13), 2327 + (zone - 13)])

    # 若有经度样本，先围绕样本经度缩窄中央经线候选（极快且准）
    if sample_lons:
        mean_lon = sum(sample_lons) / len(sample_lons)
        # 3° 带 CM
        cm3 = int(round(mean_lon / 3.0) * 3)
        for delta in (0, -3, 3, -6, 6):
            cm = cm3 + delta
            if 75 <= cm <= 135:
                idx = (cm - 75) // 3
                pool.extend([4534 + idx, 4513 + idx, 2370 + idx, 2349 + idx, 2422 + idx, 2401 + idx])
        # 6° 带 CM
        for zone6 in range(13, 24):
            if abs((6 * zone6 - 3) - mean_lon) <= 9.0:
                pool.extend([4491 + (zone6 - 13), 4502 + (zone6 - 13)])
        # UTM
        utm_zone = int(math.floor((mean_lon + 180.0) / 6.0)) + 1
        for dz in (0, -1, 1):
            z = utm_zone + dz
            if 1 <= z <= 60:
                pool.append(32600 + z)
    else:
        pool.extend(CHINA_NO_ZONE_CGCS2000_3DEG)
        pool.extend(CHINA_NO_ZONE_CGCS2000_6DEG)
        pool.extend(CHINA_UTM_NORTH)
        pool.extend(CHINA_NO_ZONE_XIAN80_3DEG)
        pool.extend(CHINA_NO_ZONE_BJ54_3DEG)

    pool.extend([3857, 6933, 3410, 4326, 4490])
    # 去重保序
    seen: set[int] = set()
    ordered: list[int] = []
    for code in pool:
        if code not in seen:
            seen.add(code)
            ordered.append(code)
    return ordered


def _gcj02_offset_estimate(lon: float, lat: float) -> tuple[float, float]:
    """WGS84 → GCJ-02 近似前向偏移（仅用于检测是否存在 200~700m 加密偏移嫌疑）。"""
    a = 6378245.0
    ee = 0.00669342162296594323
    x = lon - 105.0
    y = lat - 35.0
    dlat = (
        -100.0 + 2.0 * x + 3.0 * y + 0.2 * y * y + 0.1 * x * y + 0.2 * math.sqrt(abs(x))
        + (20.0 * math.sin(6.0 * x * math.pi) + 20.0 * math.sin(2.0 * x * math.pi)) * 2.0 / 3.0
        + (20.0 * math.sin(y * math.pi) + 40.0 * math.sin(y / 3.0 * math.pi)) * 2.0 / 3.0
        + (160.0 * math.sin(y / 12.0 * math.pi) + 320.0 * math.sin(y * math.pi / 30.0)) * 2.0 / 3.0
    )
    dlon = (
        300.0 + x + 2.0 * y + 0.1 * x * x + 0.1 * x * y + 0.1 * math.sqrt(abs(x))
        + (20.0 * math.sin(6.0 * x * math.pi) + 20.0 * math.sin(2.0 * x * math.pi)) * 2.0 / 3.0
        + (20.0 * math.sin(x * math.pi) + 40.0 * math.sin(x / 3.0 * math.pi)) * 2.0 / 3.0
        + (150.0 * math.sin(x / 12.0 * math.pi) + 300.0 * math.sin(x / 30.0 * math.pi)) * 2.0 / 3.0
    )
    radlat = lat / 180.0 * math.pi
    magic = math.sin(radlat)
    magic = 1.0 - ee * magic * magic
    sqrtmagic = math.sqrt(magic)
    dlat = (dlat * 180.0) / ((a * (1.0 - ee)) / (magic * sqrtmagic) * math.pi)
    dlon = (dlon * 180.0) / (a / sqrtmagic * math.cos(radlat) * math.pi)
    return lon + dlon, lat + dlat


def invert_crs_with_control_points(
    bbox: Sequence[float],
    feature_centroids_by_name: Mapping[str, tuple[float, float]],
    control_points: Sequence[Mapping[str, Any]],
) -> tuple[list[dict[str, Any]], bool]:
    """用控制点 (name, lon, lat) 与图层要素质心反推真实 EPSG，同时检查 GCJ-02 偏移嫌疑。"""
    matched: list[tuple[float, float, float, float]] = []
    for cp in control_points:
        name = str(cp.get("name") or "").strip()
        if not name or name not in feature_centroids_by_name:
            continue
        ax, ay = feature_centroids_by_name[name]
        matched.append((float(cp["lon"]), float(cp["lat"]), float(ax), float(ay)))
    if not matched:
        return [], False

    try:
        from pyproj import CRS, Transformer
    except Exception:
        return [], False

    lons = [m[0] for m in matched]
    pool = _candidate_epsg_pool(bbox, sample_lons=lons)
    scored: list[dict[str, Any]] = []
    # 现代基准优先微调（CGCS2000 优于 Xian80 优于 BJ54 仅用于残差极接近时排序稳定性）
    for epsg in pool:
        try:
            crs = CRS.from_epsg(epsg)
            tf = Transformer.from_crs(4326, crs, always_xy=True)
            dists: list[float] = []
            for lon, lat, ax, ay in matched:
                px, py = tf.transform(lon, lat)
                if not (math.isfinite(px) and math.isfinite(py)):
                    dists = []
                    break
                if crs.is_geographic:
                    # 地理坐标系按中心纬度折算米
                    dx_m = (px - ax) * 111320.0 * math.cos(math.radians(lat))
                    dy_m = (py - ay) * 110574.0
                    dists.append(math.hypot(dx_m, dy_m))
                else:
                    dists.append(math.hypot(px - ax, py - ay))
            if not dists:
                continue
            med = float(statistics.median(dists))
            max_d = float(max(dists))
        except Exception:
            continue
        if med <= 5000.0:
            conf = max(0.05, min(0.99, 1.0 - med / 5000.0))
            if med < 50.0:
                conf = round(max(0.92, 0.99 - med / 1000.0), 4)
            else:
                conf = round(conf, 4)
            scored.append(
                {
                    "epsg": epsg,
                    "confidence": conf,
                    "residual_m": round(med, 2),
                    "max_residual_m": round(max_d, 2),
                    "matched_points": len(matched),
                    "reason": f"控制点({len(matched)}个)反演中位残差 {med:.2f}m（最大 {max_d:.2f}m）",
                }
            )

    scored.sort(key=lambda item: (float(item["residual_m"]), -float(item["confidence"])))

    # 检查是否存在 GCJ-02 偏移嫌疑：若最优残差落在 150~900m，测试对控制点做 GCJ-02 变换后残差是否骤降至 <60m
    datum_shift_suspect = False
    if scored and 150.0 <= float(scored[0]["residual_m"]) <= 900.0:
        best_epsg = int(scored[0]["epsg"])
        try:
            tf = Transformer.from_crs(4326, best_epsg, always_xy=True)
            gcj_dists = []
            for lon, lat, ax, ay in matched:
                glon, glat = _gcj02_offset_estimate(lon, lat)
                px, py = tf.transform(glon, glat)
                gcj_dists.append(math.hypot(px - ax, py - ay))
            if gcj_dists and statistics.median(gcj_dists) < 60.0:
                datum_shift_suspect = True
        except Exception:
            pass

    return scored[:8], datum_shift_suspect


def invert_crs_with_reference_bbox(
    bbox: Sequence[float],
    reference_lonlat_bbox: Sequence[float],
    reference_extremal_points: Sequence[tuple[float, float]] = (),
) -> list[dict[str, Any]]:
    """无控制点 CSV 时，借同工作区可信经纬度参考图层的包络/极值顶点反推缺失/谎报的投影 EPSG。"""
    if len(bbox) < 4 or len(reference_lonlat_bbox) < 4:
        return []
    if not _bbox_in_lonlat_range(reference_lonlat_bbox) or not _bbox_is_metric_scale(bbox):
        return []
    try:
        from pyproj import CRS, Transformer
    except Exception:
        return []

    rxmin, rymin, rxmax, rymax = [float(v) for v in reference_lonlat_bbox[:4]]
    txmin, tymin, txmax, tymax = [float(v) for v in bbox[:4]]
    span_x = max(abs(txmax - txmin), 1.0)
    span_y = max(abs(tymax - tymin), 1.0)
    sample_lons = [rxmin, 0.5 * (rxmin + rxmax), rxmax]
    pool = _candidate_epsg_pool(bbox, sample_lons=sample_lons)

    # 若提供了参考图层的真实极值/采样边界顶点，直接投影它们比投影矩形四角精确得多（避免非矩形中国省县域四角空区误差）
    if reference_extremal_points:
        ref_pts = [(float(p[0]), float(p[1])) for p in reference_extremal_points]
    else:
        ref_pts = [
            (rxmin, rymin), (rxmin, rymax), (rxmax, rymin), (rxmax, rymax),
            (0.5 * (rxmin + rxmax), rymin), (0.5 * (rxmin + rxmax), rymax),
            (rxmin, 0.5 * (rymin + rymax)), (rxmax, 0.5 * (rymin + rymax)),
        ]
    scored: list[dict[str, Any]] = []
    for epsg in pool:
        if epsg in GEOGRAPHIC_WKIDS:
            continue
        try:
            crs = CRS.from_epsg(epsg)
            if crs.is_geographic:
                continue
            tf = Transformer.from_crs(4326, crs, always_xy=True)
            xs, ys = [], []
            for lon, lat in ref_pts:
                px, py = tf.transform(lon, lat)
                if not (math.isfinite(px) and math.isfinite(py)):
                    xs = []
                    break
                xs.append(px)
                ys.append(py)
            if not xs:
                continue
            pxmin, pxmax = min(xs), max(xs)
            pymin, pymax = min(ys), max(ys)
            err = max(
                abs(pxmin - txmin),
                abs(pxmax - txmax),
                abs(pymin - tymin),
                abs(pymax - tymax),
            )
            rel = err / max(span_x, span_y)
        except Exception:
            continue
        if rel < 0.03:
            # 优先 CGCS2000，避免 4547 与 2383 在包络上几乎重合时排序漂移
            datum_tiebreak = 0 if (4491 <= epsg <= 4554) else (1 if epsg in (3857, 6933) or 32601 <= epsg <= 32760 else 2)
            conf = round(max(0.60, min(0.98, 0.99 - rel * 10.0)), 4)
            scored.append(
                {
                    "epsg": epsg,
                    "confidence": conf,
                    "residual_m": round(err, 2),
                    "rel_bbox_err": round(rel, 5),
                    "_tiebreak": datum_tiebreak,
                    "reason": f"参考图层包络投影对齐误差 {err:.1f}m（相对跨度 {rel*100:.2f}%）",
                }
            )
    scored.sort(key=lambda item: (round(float(item["residual_m"]) / 25.0), int(item["_tiebreak"]), float(item["residual_m"])))
    for item in scored:
        item.pop("_tiebreak", None)
    return scored[:6]


def analyze_crs(
    *,
    declared_wkid: int | None,
    declared_name: str,
    coord_bbox: Sequence[float] | None,
    control_points: Sequence[Mapping[str, Any]] = (),
    feature_centroids_by_name: Mapping[str, tuple[float, float]] | None = None,
    reference_lonlat_bbox: Sequence[float] | None = None,
    reference_extremal_points: Sequence[tuple[float, float]] = (),
) -> CrsForensics:
    """执行 R-A1 真伪矛盾检测 + R-A2 中国坐标系指纹/控制点反演。"""
    bbox_list = [round(float(v), 6) for v in coord_bbox[:4]] if coord_bbox and len(coord_bbox) >= 4 else None
    declared_clean = int(declared_wkid) if declared_wkid and int(declared_wkid) > 0 else None
    decl_is_geo = is_wkid_geographic(declared_clean, declared_name)

    verdict: CrsVerdict = "AMBIGUOUS"
    if declared_clean is None and (not declared_name or declared_name.strip().lower() in {"unknown", "none"}):
        verdict = "MISSING"
    elif bbox_list is None:
        verdict = "CONSISTENT" if decl_is_geo is not None else "AMBIGUOUS"
    else:
        in_lonlat = _bbox_in_lonlat_range(bbox_list)
        is_metric = _bbox_is_metric_scale(bbox_list)
        span = max(abs(bbox_list[2] - bbox_list[0]), abs(bbox_list[3] - bbox_list[1]))
        if decl_is_geo is True and is_metric:
            verdict = "CONTRADICTED_LIE"
        elif decl_is_geo is False and in_lonlat and span > 1e-6:
            # 米制投影下几乎不可能所有坐标落在 [-180,180]×[-90,90]（除非极小局部坐标，仍高度可疑）
            # 只有明显经纬度区间（如 lon>1 或 lat>1 且范围合理）判谎报，避免 [0, 100] 合成单测米制方块误判！
            xmin, ymin, xmax, ymax = bbox_list
            looks_like_lonlat = (
                (abs(xmin) > 10.0 or abs(xmax) > 10.0)
                and (abs(ymin) > 5.0 or abs(ymax) > 5.0)
                and (xmax - xmin) <= 60.0
                and (ymax - ymin) <= 60.0
                and (xmin >= 70.0 or xmin <= -10.0 or ymin >= 10.0 or ymin <= -10.0)
            )
            # 进一步防护：若声明明确是常见投影（如 32610/3857/4547）且坐标像真实经纬度（小数度范围，不在 (0,0)-(100,100) 原点合成块）
            if looks_like_lonlat and not (0.0 <= xmin <= 10.0 and 0.0 <= ymin <= 10.0):
                verdict = "CONTRADICTED_LIE"
            else:
                verdict = "CONSISTENT"
        elif decl_is_geo is True and in_lonlat:
            verdict = "CONSISTENT"
        elif decl_is_geo is False and is_metric:
            verdict = "CONSISTENT"
        else:
            verdict = "AMBIGUOUS"

    candidates: list[dict[str, Any]] = []
    inferred_wkid: int | None = None
    datum_shift_suspect = False

    if bbox_list is not None and verdict in ("CONTRADICTED_LIE", "MISSING", "AMBIGUOUS"):
        # 1) 优先用控制点精算反演
        if control_points and feature_centroids_by_name:
            cp_cands, datum_shift_suspect = invert_crs_with_control_points(
                bbox_list, feature_centroids_by_name, control_points
            )
            if cp_cands:
                candidates = cp_cands
                best = cp_cands[0]
                if best.get("residual_m") is not None and float(best["residual_m"]) < 50.0:
                    inferred_wkid = int(best["epsg"])

        # 2) 无控制点或未高置信命中时，用同工作区参考图层包络反演
        if inferred_wkid is None and reference_lonlat_bbox is not None:
            ref_cands = invert_crs_with_reference_bbox(
                bbox_list, reference_lonlat_bbox, reference_extremal_points=reference_extremal_points
            )
            if ref_cands:
                if not candidates:
                    candidates = ref_cands
                else:
                    seen_codes = {int(c["epsg"]) for c in candidates}
                    candidates.extend(c for c in ref_cands if int(c["epsg"]) not in seen_codes)
                top = ref_cands[0]
                if float(top.get("rel_bbox_err", 1.0)) <= 0.02:
                    inferred_wkid = int(top["epsg"])

        # 3) 纯坐标指纹兜底（含中国 3°/6° 带号直接锁定）
        fp_cands = fingerprint_china_crs(bbox_list)
        if not candidates:
            candidates = fp_cands
        else:
            seen_codes = {int(c["epsg"]) for c in candidates}
            candidates.extend(c for c in fp_cands if int(c["epsg"]) not in seen_codes)

        if inferred_wkid is None and candidates:
            top = candidates[0]
            # 8 位带号或高置信 Web Mercator（>=0.85）直接作为高置信推断
            if float(top.get("confidence", 0.0)) >= 0.85:
                inferred_wkid = int(top["epsg"])
    elif verdict == "CONSISTENT":
        inferred_wkid = declared_clean

    return CrsForensics(
        declared_wkid=declared_clean,
        declared_name=str(declared_name or ""),
        coord_bbox=bbox_list,
        crs_verdict=verdict,
        inferred_wkid=inferred_wkid,
        inferred_candidates=candidates[:6],
        datum_shift_suspect=datum_shift_suspect,
    )


__all__ = [
    "GEOGRAPHIC_WKIDS",
    "analyze_crs",
    "fingerprint_china_crs",
    "invert_crs_with_control_points",
    "invert_crs_with_reference_bbox",
    "is_wkid_geographic",
    "load_control_points_csv",
]
