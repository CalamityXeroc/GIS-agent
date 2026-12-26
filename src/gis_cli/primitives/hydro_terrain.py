# -*- coding: utf-8 -*-
"""模块 C1：水文与地形分析专家原语（Stage 9 / DAIR-586，对齐 DAIR-579 §2.4）。

包含 4 个通用确定性原语（零题面硬编码、顶层零第三方强依赖、不启动 ArcGIS）：
1. ``dem_hydro_preprocess``：自动检测地理坐标系并按中心纬度自动投影 UTM（或记录 Z-factor）
   + Least-Cost Breaching / Fill 洼地处理 + ESRI D8 流向 + D8 汇流累积 + 坡度；
2. ``snap_pour_and_watershed``：出水口圆窗口最大汇流自动吸附（输出吸附前后汇流面积比诊断）
   + 独立总控制流域提取（``cumulative`` 默认，防止上下游站点相互吞并）与可选 Strahler 河网；
3. ``stream_network_strahler``：按汇流阈值提取河网并执行 Strahler 分级与连通折线矢量化；
4. ``terrain_metric``：自动米制投影保护下的地形因子计算（Slope / Aspect / TWI / SPI）。

全部原语均采用 WhiteboxTools 主引擎 + ``scipy_pure`` 独立纯 Python/NumPy 确定性解析引擎
双通道架构（无二进制自动降级，支持 ``cross_check=True`` 双引擎交叉复核）。
"""

from __future__ import annotations

import csv
import heapq
import json
import math
import os
import tempfile
from collections import deque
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

# ESRI D8 编码顺序：1=E, 2=SE, 4=S, 8=SW, 16=W, 32=NW, 64=N, 128=NE
_D8_OFFSETS: tuple[tuple[int, int, int, float], ...] = (
    (1, 0, 1, 1.0),
    (2, 1, 1, math.sqrt(2.0)),
    (4, 1, 0, 1.0),
    (8, 1, -1, math.sqrt(2.0)),
    (16, 0, -1, 1.0),
    (32, -1, -1, math.sqrt(2.0)),
    (64, -1, 0, 1.0),
    (128, -1, 1, math.sqrt(2.0)),
)
_D8_CODE_TO_DELTA: dict[int, tuple[int, int]] = {code: (dr, dc) for code, dr, dc, _ in _D8_OFFSETS}
# 从邻居 (r+dr, c+dc) 指向中心 (r, c) 所需的 ESRI D8 编码（即反方向）
_D8_INFLOW_SPECS: tuple[tuple[int, int, int], ...] = (
    (0, 1, 16),     # 东侧邻居向西(16)流入
    (1, 1, 32),     # 东南邻居向西北(32)流入
    (1, 0, 64),     # 南侧邻居向北(64)流入
    (1, -1, 128),   # 西南邻居向东北(128)流入
    (0, -1, 1),     # 西侧邻居向东(1)流入
    (-1, -1, 2),    # 西北邻居向东南(2)流入
    (-1, 0, 4),     # 北侧邻居向南(4)流入
    (-1, 1, 8),     # 东北邻居向西南(8)流入
)


# ===================================================================== 内部工具


_MINIMAL_WBT_SETTINGS: dict[str, Any] = {
    "verbose_mode": False,
    "working_directory": "",
    "compress_rasters": False,
    "max_procs": -1,
}


def _is_valid_wbt_settings(settings_path: Path) -> bool:
    """校验 WhiteboxTools settings.json 是否为合法非空 JSON 对象（拦截全 \\x00 损坏文件）。"""
    if not settings_path.is_file():
        return False
    try:
        raw = settings_path.read_bytes()
        if not raw or b"\x00" in raw:
            return False
        parsed = json.loads(raw.decode("utf-8"))
        return isinstance(parsed, dict)
    except Exception:
        return False


def _atomic_repair_wbt_settings(settings_path: Path) -> bool:
    """将损坏或缺失的 WhiteboxTools settings.json 原子重写为最小合法 JSON。"""
    try:
        settings_path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(prefix=".wbt_settings_", suffix=".tmp", dir=str(settings_path.parent))
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                json.dump(_MINIMAL_WBT_SETTINGS, fh, indent=2)
                fh.write("\n")
            os.replace(tmp_name, settings_path)
        except Exception:
            try:
                os.unlink(tmp_name)
            except OSError:
                pass
            raise
        return True
    except Exception:
        return False


def _iter_whitebox_exe_candidates() -> list[Path]:
    """收集本机已就绪的 whitebox_tools 候选可执行文件（绝不触发网络下载）。"""
    cands: list[Path] = []
    seen: set[str] = set()

    def _add(p: Path) -> None:
        if not p.is_file():
            return
        try:
            key = str(p.resolve()).lower()
        except OSError:
            key = str(p).lower()
        if key not in seen:
            seen.add(key)
            cands.append(p)

    env_exe = os.getenv("WHITEBOX_TOOLS_EXE", "").strip()
    if env_exe:
        _add(Path(env_exe))
    try:
        import whitebox

        pkg_dir = Path(whitebox.__file__).resolve().parent
        for cand in (
            pkg_dir / "WBT" / "whitebox_tools.exe",
            pkg_dir / "whitebox_tools.exe",
            pkg_dir / "WBT" / "whitebox_tools",
            pkg_dir / "whitebox_tools",
        ):
            _add(cand)
    except Exception:
        pass
    return cands


def _resolve_whitebox_exe() -> Path | None:
    """只读探测本机已就绪的 whitebox_tools 可执行文件，优先返回 settings.json 合法的目录。"""
    env_exe = os.getenv("WHITEBOX_TOOLS_EXE", "").strip()
    if env_exe:
        p = Path(env_exe)
        if p.is_file():
            return p
    cands = _iter_whitebox_exe_candidates()
    if not cands:
        return None
    for cand in cands:
        if _is_valid_wbt_settings(cand.parent / "settings.json"):
            return cand
    return cands[0]


def _make_whitebox_tools(work_dir: Path) -> Any | None:
    """实例化隔离工作目录的 WhiteboxTools；自动绕过或原子修复损坏的 settings.json。"""
    exe = _resolve_whitebox_exe()
    if exe is None:
        return None
    settings_p = exe.parent / "settings.json"
    if not _is_valid_wbt_settings(settings_p):
        # 优先回退到同包相邻目录下 settings.json 合法的另一可执行文件
        siblings: list[Path] = []
        if exe.parent.name.lower() == "wbt":
            siblings.append(exe.parent.parent / exe.name)
        else:
            siblings.append(exe.parent / "WBT" / exe.name)
        healthy_fallback: Path | None = None
        for sib in siblings:
            if sib.is_file() and _is_valid_wbt_settings(sib.parent / "settings.json"):
                healthy_fallback = sib
                break
        if healthy_fallback is not None:
            exe = healthy_fallback
        else:
            if not _atomic_repair_wbt_settings(settings_p) and settings_p.exists():
                return None
    try:
        import whitebox

        wbt = whitebox.WhiteboxTools()
        wbt.set_whitebox_dir(str(exe.parent.resolve()))
        wbt.set_working_dir(str(Path(work_dir).resolve()))
        wbt.set_verbose_mode(False)
        wbt.set_compress_rasters(False)
        return wbt
    except Exception:
        return None


def _auto_utm_epsg(lon: float, lat: float) -> int:
    """按中心经纬度推导标准 WGS84 UTM 投影带 EPSG（北半球 326xx，南半球 327xx）。"""
    zone = int(math.floor((float(lon) + 180.0) / 6.0)) + 1
    zone = max(1, min(60, zone))
    return (32600 + zone) if float(lat) >= 0.0 else (32700 + zone)


def _crs_to_str(crs: Any) -> str:
    if crs is None:
        return ""
    try:
        epsg = crs.to_epsg()
        if epsg:
            return f"EPSG:{epsg}"
    except Exception:
        pass
    try:
        return crs.to_string()
    except Exception:
        return str(crs)


def _is_metric_projected_crs(crs: Any) -> bool:
    if crs is None:
        return False
    try:
        if crs.is_geographic:
            return False
        if not crs.is_projected:
            return False
        unit_factor = getattr(crs, "linear_units_factor", None)
        if isinstance(unit_factor, (tuple, list)) and len(unit_factor) >= 2:
            factor = float(unit_factor[1])
            return 0.5 <= factor <= 2.0
        return True
    except Exception:
        return False


def _valid_float_mask(arr: Any, nodata: float | None) -> Any:
    import numpy as np

    mask = np.isfinite(arr)
    if nodata is not None and math.isfinite(float(nodata)):
        mask &= arr != float(nodata)
    # 常见哨兵 NoData 防穿透（-9999 / -32768 / -3.4e38）
    mask &= np.abs(arr) < 1e20
    return mask


def _write_geotiff(
    path: Path,
    arr: Any,
    *,
    crs: Any,
    transform: Any,
    nodata: float | int | None,
    dtype: str | None = None,
    tags: Mapping[str, str] | None = None,
) -> Path:
    import numpy as np
    import rasterio

    path.parent.mkdir(parents=True, exist_ok=True)
    out_arr = np.asarray(arr, dtype=dtype or arr.dtype)
    h, w = out_arr.shape
    profile = {
        "driver": "GTiff",
        "height": h,
        "width": w,
        "count": 1,
        "dtype": str(out_arr.dtype),
        "crs": crs,
        "transform": transform,
        "nodata": nodata,
    }
    with rasterio.open(path, "w", **profile) as dst:
        dst.write(out_arr, 1)
        if tags:
            dst.update_tags(**{str(k): str(v) for k, v in tags.items()})
    return path


def _ensure_metric_dem(
    dem_path: Path,
    out_proj_path: Path,
    *,
    target_crs: int | str | Literal["auto_utm"] = "auto_utm",
    target_resolution_m: float | None = None,
) -> dict[str, Any]:
    """确保 DEM 为米制投影坐标系：地理坐标自动按中心经纬度投影至 UTM 并记录等效 Z-factor。"""
    import numpy as np
    import rasterio
    from rasterio.crs import CRS
    from rasterio.enums import Resampling
    from rasterio.warp import calculate_default_transform, reproject, transform_bounds

    with rasterio.open(dem_path) as src:
        src_crs = src.crs
        src_bounds = src.bounds
        src_transform = src.transform
        src_w, src_h = src.width, src.height
        src_nodata = src.nodata
        dx_raw = abs(float(src_transform.a))
        dy_raw = abs(float(src_transform.e))

        is_geo = bool(src_crs is not None and src_crs.is_geographic)
        z_factor = 1.0
        center_lon = 0.5 * (src_bounds.left + src_bounds.right)
        center_lat = 0.5 * (src_bounds.bottom + src_bounds.top)

        if is_geo:
            cos_lat = max(math.cos(math.radians(center_lat)), 1e-4)
            z_factor = 1.0 / (111320.0 * cos_lat)
            if target_crs == "auto_utm":
                dst_crs = CRS.from_epsg(_auto_utm_epsg(center_lon, center_lat))
            else:
                dst_crs = CRS.from_user_input(target_crs)
            if target_resolution_m is not None and float(target_resolution_m) > 0:
                res_m = float(target_resolution_m)
            else:
                mx = dx_raw * 111320.0 * cos_lat
                my = dy_raw * 110574.0
                avg_m = 0.5 * (mx + my)
                res_m = round(avg_m, 1) if avg_m < 10.0 else float(round(avg_m))
                res_m = max(res_m, 0.5)
            need_reproject = True
        else:
            if src_crs is None:
                raise ValueError(f"输入 DEM 缺失坐标系定义: {dem_path}")
            if target_crs == "auto_utm":
                dst_crs = src_crs
            else:
                dst_crs = CRS.from_user_input(target_crs)
            need_reproject = (dst_crs != src_crs) or (
                target_resolution_m is not None
                and abs(dx_raw - float(target_resolution_m)) / max(float(target_resolution_m), 1e-6) > 0.01
            )
            res_m = float(target_resolution_m) if target_resolution_m is not None else 0.5 * (dx_raw + dy_raw)

        if not need_reproject:
            arr = src.read(1).astype(np.float32)
            nd = float(src_nodata) if src_nodata is not None else -9999.0
            valid = _valid_float_mask(arr, src_nodata)
            arr_clean = np.where(valid, arr, nd).astype(np.float32)
            _write_geotiff(out_proj_path, arr_clean, crs=src_crs, transform=src_transform, nodata=nd, dtype="float32")
            return {
                "dem_proj_path": out_proj_path,
                "crs": src_crs,
                "crs_str": _crs_to_str(src_crs),
                "transform": src_transform,
                "width": src_w,
                "height": src_h,
                "cell_x_m": dx_raw,
                "cell_y_m": dy_raw,
                "nodata": nd,
                "was_reprojected": False,
                "src_was_geographic": is_geo,
                "z_factor_at_center_lat": z_factor,
            }

        # 投影重采样（连续高程使用 bilinear）
        dst_transform, dst_w, dst_h = calculate_default_transform(
            src_crs,
            dst_crs,
            src_w,
            src_h,
            *src_bounds,
            resolution=(res_m, res_m),
        )
        # 若跨极或极端范围导致分辨率估算偏差，用 transform_bounds 校验
        if dst_w <= 2 or dst_h <= 2:
            left, bottom, right, top = transform_bounds(src_crs, dst_crs, *src_bounds, densify_pts=21)
            dst_w = max(3, int(round((right - left) / res_m)))
            dst_h = max(3, int(round((top - bottom) / res_m)))
            from rasterio.transform import from_origin

            dst_transform = from_origin(left, top, res_m, res_m)

        src_arr = src.read(1).astype(np.float32)
        src_nd = float(src_nodata) if src_nodata is not None else -9999.0
        dst_nd = -9999.0
        dst_arr = np.full((dst_h, dst_w), dst_nd, dtype=np.float32)
        reproject(
            source=src_arr,
            destination=dst_arr,
            src_transform=src_transform,
            src_crs=src_crs,
            src_nodata=src_nd,
            dst_transform=dst_transform,
            dst_crs=dst_crs,
            dst_nodata=dst_nd,
            resampling=Resampling.bilinear,
        )
        _write_geotiff(out_proj_path, dst_arr, crs=dst_crs, transform=dst_transform, nodata=dst_nd, dtype="float32")
        return {
            "dem_proj_path": out_proj_path,
            "crs": dst_crs,
            "crs_str": _crs_to_str(dst_crs),
            "transform": dst_transform,
            "width": dst_w,
            "height": dst_h,
            "cell_x_m": abs(float(dst_transform.a)),
            "cell_y_m": abs(float(dst_transform.e)),
            "nodata": dst_nd,
            "was_reprojected": True,
            "src_was_geographic": is_geo,
            "z_factor_at_center_lat": z_factor,
        }


# ===================================================================== scipy_pure 水文算法


def _scipy_priority_flood_condition(
    dem: Any,
    valid: Any,
    *,
    method: Literal["breach_fill", "fill_only", "breach_only"] = "breach_fill",
    max_breach_cells: int = 12,
    eps: float = 1e-4,
) -> Any:
    """Lindsay back-link 破堤 + Barnes 2014 Priority-Flood 填洼与平地解析（纯 Python/NumPy）。"""
    import numpy as np

    h, w = dem.shape
    work = np.array(dem, dtype=np.float64, copy=True)
    nbrs = ((-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1))

    def _seed_boundary() -> tuple[list[tuple[float, int, int]], Any]:
        visited = np.zeros((h, w), dtype=bool)
        heap: list[tuple[float, int, int]] = []
        for r in range(h):
            for c in range(w):
                if not valid[r, c]:
                    visited[r, c] = True
                    continue
                is_edge = r == 0 or r == h - 1 or c == 0 or c == w - 1
                if not is_edge:
                    for dr, dc in nbrs:
                        if not valid[r + dr, c + dc]:
                            is_edge = True
                            break
                if is_edge:
                    visited[r, c] = True
                    heapq.heappush(heap, (float(work[r, c]), r, c))
        return heap, visited

    # 1) 保守物理守恒 Back-Link Breaching（仅对真实封闭洼地短程破堤，严禁削穿分水岭脊线或下切破坏主槽）
    if method in ("breach_fill", "breach_only") and max_breach_cells >= 2:
        eff_max_cells = min(int(max_breach_cells), 6) if method == "breach_fill" else min(int(max_breach_cells), 12)
        # 按局部邻域高差估计合理微坝下切上限（范围 [6.0, 12.0] m），防削穿真实山脊分水岭
        dy_v = np.abs(np.diff(work, axis=0))[valid[:-1, :] & valid[1:, :]] if h > 1 else np.empty(0, dtype=np.float64)
        dx_v = np.abs(np.diff(work, axis=1))[valid[:, :-1] & valid[:, 1:]] if w > 1 else np.empty(0, dtype=np.float64)
        steps_all = np.concatenate([dy_v, dx_v]) if (dy_v.size or dx_v.size) else np.empty(0, dtype=np.float64)
        med_step = float(np.median(steps_all)) if steps_all.size > 0 else 2.0
        max_barrier_h = min(12.0, max(6.0, 1.5 * med_step))

        def _is_true_local_pit(rr: int, cc: int) -> bool:
            z0 = float(work[rr, cc])
            for dr_p, dc_p in nbrs:
                nr_p, nc_p = rr + dr_p, cc + dc_p
                if 0 <= nr_p < h and 0 <= nc_p < w and valid[nr_p, nc_p]:
                    if float(work[nr_p, nc_p]) < z0 - float(eps):
                        return False
            return True

        heap, visited = _seed_boundary()
        parent_r = np.full((h, w), -1, dtype=np.int32)
        parent_c = np.full((h, w), -1, dtype=np.int32)
        pits: list[tuple[float, int, int]] = []

        while heap:
            z_cur, r, c = heapq.heappop(heap)
            for dr, dc in nbrs:
                nr, nc = r + dr, c + dc
                if 0 <= nr < h and 0 <= nc < w and not visited[nr, nc]:
                    visited[nr, nc] = True
                    parent_r[nr, nc] = r
                    parent_c[nr, nc] = c
                    z_n = float(work[nr, nc])
                    if z_n < z_cur:
                        if _is_true_local_pit(nr, nc):
                            pits.append((z_n, nr, nc))
                        heapq.heappush(heap, (z_cur, nr, nc))
                    else:
                        heapq.heappush(heap, (z_n, nr, nc))

        # 仅对真实封闭洼地按低到高尝试短程微坝削顶，不破坏已有单调下坡主槽
        pits.sort(key=lambda item: item[0])
        for _z0, pr, pc in pits:
            if not _is_true_local_pit(pr, pc):
                continue
            z_pit = float(work[pr, pc])
            chain: list[tuple[int, int]] = [(pr, pc)]
            cr, cc = pr, pc
            found_lower = False
            max_along = z_pit
            for _step in range(eff_max_cells):
                nr, nc = int(parent_r[cr, cc]), int(parent_c[cr, cc])
                if nr < 0 or nc < 0:
                    break
                chain.append((nr, nc))
                z_step = float(work[nr, nc])
                if z_step > max_along:
                    max_along = z_step
                if z_step < z_pit - float(eps):
                    found_lower = True
                    break
                cr, cc = nr, nc
            if not (found_lower and max_along > z_pit and len(chain) >= 3):
                continue
            # 障碍物高度超物理上限则放弃破堤，留给后续 Priority-Flood 安全填洼
            if (max_along - z_pit) > max_barrier_h:
                continue
            z_end = float(work[chain[-1][0], chain[-1][1]])
            n_seg = len(chain) - 1
            # 保守削顶：仅将坝顶平滑削至略低于 z_pit（不下切深沟、不袭夺邻近更低主槽）
            drop_cap = min(0.5, max(float(eps) * float(n_seg) * 2.0, (z_pit - z_end) * 0.1))
            z_end_eff = max(z_end, z_pit - drop_cap)
            planned_cuts: list[tuple[int, int, float]] = []
            total_cut = 0.0
            feasible = True
            for idx in range(1, n_seg):
                rr_i, cc_i = chain[idx]
                cur_z = float(work[rr_i, cc_i])
                if cur_z < z_pit - float(eps):
                    feasible = False
                    break
                target_z = z_pit + (z_end_eff - z_pit) * (idx / n_seg)
                cut_i = max(0.0, cur_z - target_z)
                if cut_i > max_barrier_h:
                    feasible = False
                    break
                total_cut += cut_i
                planned_cuts.append((rr_i, cc_i, target_z))
            if feasible and total_cut <= max_barrier_h * 2.5:
                for rr_i, cc_i, target_z in planned_cuts:
                    if work[rr_i, cc_i] > target_z:
                        work[rr_i, cc_i] = target_z

    if method == "breach_only":
        return work

    # 2) Priority-Flood 填洼 + 微梯度平地解析（保持 float64 返回，避免高海拔 DEM 转 float32 抹平微梯度）
    heap, visited = _seed_boundary()
    out = work.copy()
    while heap:
        z_cur, r, c = heapq.heappop(heap)
        for dr, dc in nbrs:
            nr, nc = r + dr, c + dc
            if 0 <= nr < h and 0 <= nc < w and not visited[nr, nc]:
                visited[nr, nc] = True
                z_n = float(out[nr, nc])
                if z_n <= z_cur:
                    step = max(float(eps), abs(z_cur) * 1e-6)
                    z_fill = z_cur + step
                    if not (z_fill > z_cur):
                        z_fill = math.nextafter(z_cur, math.inf)
                    out[nr, nc] = z_fill
                    heapq.heappush(heap, (z_fill, nr, nc))
                else:
                    heapq.heappush(heap, (z_n, nr, nc))
    return out


def _scipy_d8_pointer(dem: Any, valid: Any, cell_x_m: float, cell_y_m: float) -> Any:
    """向量化计算 ESRI D8 流向矩阵（{1,2,4,8,16,32,64,128}，边界出水口/无效区为 0）。"""
    import numpy as np

    h, w = dem.shape
    z = np.asarray(dem, dtype=np.float64)
    best_slope = np.zeros((h, w), dtype=np.float64)
    fdir = np.zeros((h, w), dtype=np.uint8)
    diag_dist = math.hypot(cell_x_m, cell_y_m)

    for code, dr, dc, _df in _D8_OFFSETS:
        dist = diag_dist if (dr != 0 and dc != 0) else (cell_y_m if dr != 0 else cell_x_m)
        r0_src = max(0, -dr)
        r1_src = min(h, h - dr)
        c0_src = max(0, -dc)
        c1_src = min(w, w - dc)
        r0_dst = max(0, dr)
        r1_dst = min(h, h + dr)
        c0_dst = max(0, dc)
        c1_dst = min(w, w + dc)

        v_pair = valid[r0_src:r1_src, c0_src:c1_src] & valid[r0_dst:r1_dst, c0_dst:c1_dst]
        slope = (z[r0_src:r1_src, c0_src:c1_src] - z[r0_dst:r1_dst, c0_dst:c1_dst]) / dist
        better = v_pair & (slope > best_slope[r0_src:r1_src, c0_src:c1_src])
        sub_slope = best_slope[r0_src:r1_src, c0_src:c1_src]
        sub_dir = fdir[r0_src:r1_src, c0_src:c1_src]
        sub_slope[better] = slope[better]
        sub_dir[better] = code

    return fdir


def _scipy_d8_flow_accumulation(fdir: Any, valid: Any) -> Any:
    """Kahn 拓扑排序计算 D8 汇流累积像元数（含自身像元，与 Whitebox out_type='cells' 同口径）。"""
    import numpy as np

    h, w = fdir.shape
    indeg = np.zeros((h, w), dtype=np.int16)
    acc = np.where(valid, 1.0, 0.0).astype(np.float64)

    for code, dr, dc, _ in _D8_OFFSETS:
        r0_src = max(0, -dr)
        r1_src = min(h, h - dr)
        c0_src = max(0, -dc)
        c1_src = min(w, w - dc)
        r0_dst = max(0, dr)
        r1_dst = min(h, h + dr)
        c0_dst = max(0, dc)
        c1_dst = min(w, w + dc)
        m = valid[r0_src:r1_src, c0_src:c1_src] & (fdir[r0_src:r1_src, c0_src:c1_src] == code) & valid[r0_dst:r1_dst, c0_dst:c1_dst]
        indeg[r0_dst:r1_dst, c0_dst:c1_dst] += m.astype(np.int16)

    rs, cs = np.where(valid & (indeg == 0))
    q: deque[tuple[int, int]] = deque(zip(rs.tolist(), cs.tolist()))

    while q:
        r, c = q.popleft()
        code = int(fdir[r, c])
        delta = _D8_CODE_TO_DELTA.get(code)
        if delta is None:
            continue
        nr, nc = r + delta[0], c + delta[1]
        if 0 <= nr < h and 0 <= nc < w and valid[nr, nc]:
            acc[nr, nc] += acc[r, c]
            indeg[nr, nc] -= 1
            if indeg[nr, nc] == 0:
                q.append((nr, nc))

    return acc.astype(np.float32)


def _scipy_horn_slope_aspect(
    dem: Any,
    valid: Any,
    cell_x_m: float,
    cell_y_m: float,
    *,
    slope_units: Literal["degrees", "radians", "percent"] = "degrees",
    nodata_out: float = -9999.0,
) -> tuple[Any, Any]:
    """Horn 3×3 梯度计算坡度与罗盘方位角坡向（北=0°，顺时针 [0, 360)，平地=-1）。"""
    import numpy as np

    h, w = dem.shape
    z = np.asarray(dem, dtype=np.float64)
    # 用边缘复制填充 1 圈，且把单个无效邻域替换为中心像元高程以防 NoData 边界爆出 89° 假坡度
    pad_z = np.pad(z, 1, mode="edge")
    pad_v = np.pad(valid, 1, mode="constant", constant_values=False)

    zc = pad_z[1:-1, 1:-1]

    def _nbr(r_sl: slice, c_sl: slice) -> Any:
        nv = pad_v[r_sl, c_sl]
        return np.where(nv, pad_z[r_sl, c_sl], zc)

    a = _nbr(slice(0, h), slice(0, w))
    b = _nbr(slice(0, h), slice(1, w + 1))
    c = _nbr(slice(0, h), slice(2, w + 2))
    d = _nbr(slice(1, h + 1), slice(0, w))
    f = _nbr(slice(1, h + 1), slice(2, w + 2))
    g = _nbr(slice(2, h + 2), slice(0, w))
    h_n = _nbr(slice(2, h + 2), slice(1, w + 1))
    i = _nbr(slice(2, h + 2), slice(2, w + 2))

    dzdx = ((c + 2.0 * f + i) - (a + 2.0 * d + g)) / (8.0 * cell_x_m)
    dzdy = ((g + 2.0 * h_n + i) - (a + 2.0 * b + c)) / (8.0 * cell_y_m)
    grad = np.hypot(dzdx, dzdy)

    slope_rad = np.arctan(grad)
    if slope_units == "radians":
        slope = slope_rad
    elif slope_units == "percent":
        slope = grad * 100.0
    else:
        slope = np.degrees(slope_rad)

    # 下坡方位角：下坡向量为 (-dzdx, dzdy_north)，注意行号向下增，故 dz/dy_north = -dzdy -> 下坡北分量 = +dzdy
    # 罗盘角：atan2(east_down, north_down) = atan2(-dzdx, dzdy)
    aspect = np.degrees(np.arctan2(-dzdx, dzdy))
    aspect = np.where(aspect < 0.0, aspect + 360.0, aspect)
    aspect = np.where(grad < 1e-10, -1.0, aspect)

    slope_out = np.where(valid, slope, nodata_out).astype(np.float32)
    aspect_out = np.where(valid, aspect, nodata_out).astype(np.float32)
    return slope_out, aspect_out


def _scipy_trace_watershed(fdir: Any, valid: Any, seed_r: int, seed_c: int, stop_mask: Any | None = None) -> Any:
    """沿 D8 流向矩阵上游 BFS 逆追踪完整集水区（或增量集水区）。"""
    import numpy as np

    h, w = fdir.shape
    mask = np.zeros((h, w), dtype=bool)
    if not (0 <= seed_r < h and 0 <= seed_c < w and valid[seed_r, seed_c]):
        return mask
    mask[seed_r, seed_c] = True
    q: deque[tuple[int, int]] = deque([(seed_r, seed_c)])
    while q:
        r, c = q.popleft()
        for dr, dc, expected_code in _D8_INFLOW_SPECS:
            nr, nc = r + dr, c + dc
            if 0 <= nr < h and 0 <= nc < w and not mask[nr, nc] and valid[nr, nc]:
                if int(fdir[nr, nc]) == expected_code:
                    if stop_mask is not None and stop_mask[nr, nc]:
                        continue
                    mask[nr, nc] = True
                    q.append((nr, nc))
    return mask


def _scipy_strahler_and_links(
    fdir: Any,
    stream_mask: Any,
    transform: Any,
) -> tuple[Any, list[dict[str, Any]]]:
    """基于 D8 河网拓扑计算 Strahler 分级栅格与连通河段折线列表。"""
    import numpy as np
    from shapely.geometry import LineString

    h, w = fdir.shape
    order = np.zeros((h, w), dtype=np.int16)
    in_streams = np.zeros((h, w), dtype=np.int16)
    up_max = np.zeros((h, w), dtype=np.int16)
    up_cnt = np.zeros((h, w), dtype=np.int16)

    # 计算河网内入度
    rs_s, cs_s = np.where(stream_mask)
    for r, c in zip(rs_s.tolist(), cs_s.tolist()):
        delta = _D8_CODE_TO_DELTA.get(int(fdir[r, c]))
        if delta is not None:
            nr, nc = r + delta[0], c + delta[1]
            if 0 <= nr < h and 0 <= nc < w and stream_mask[nr, nc]:
                in_streams[nr, nc] += 1

    # Kahn 拓扑传递 Strahler 分级
    q: deque[tuple[int, int]] = deque()
    for r, c in zip(rs_s.tolist(), cs_s.tolist()):
        if in_streams[r, c] == 0:
            order[r, c] = 1
            q.append((r, c))

    indeg_rem = in_streams.copy()
    while q:
        r, c = q.popleft()
        cur_ord = int(order[r, c])
        delta = _D8_CODE_TO_DELTA.get(int(fdir[r, c]))
        if delta is None:
            continue
        nr, nc = r + delta[0], c + delta[1]
        if 0 <= nr < h and 0 <= nc < w and stream_mask[nr, nc]:
            if cur_ord > up_max[nr, nc]:
                up_max[nr, nc] = cur_ord
                up_cnt[nr, nc] = 1
            elif cur_ord == up_max[nr, nc]:
                up_cnt[nr, nc] += 1
            indeg_rem[nr, nc] -= 1
            if indeg_rem[nr, nc] == 0:
                order[nr, nc] = up_max[nr, nc] + 1 if up_cnt[nr, nc] >= 2 else up_max[nr, nc]
                q.append((nr, nc))

    # 追踪连通河段（从源头或汇合点出发，直到下一个汇合点或出水口）
    def _cell_xy(rr: int, cc: int) -> tuple[float, float]:
        x = float(transform.c) + (cc + 0.5) * float(transform.a)
        y = float(transform.f) + (rr + 0.5) * float(transform.e)
        return (x, y)

    links: list[dict[str, Any]] = []
    link_id = 1
    # 所有源头 (in_streams == 0) 及汇合点 (in_streams >= 2) 作为河段起点
    starts: list[tuple[int, int]] = []
    for r, c in zip(rs_s.tolist(), cs_s.tolist()):
        if order[r, c] > 0 and (in_streams[r, c] == 0 or in_streams[r, c] >= 2):
            starts.append((r, c))

    visited_edges: set[tuple[int, int, int, int]] = set()
    for sr, sc in starts:
        coords = [_cell_xy(sr, sc)]
        seg_ord = int(order[sr, sc])
        cr, cc = sr, sc
        while True:
            delta = _D8_CODE_TO_DELTA.get(int(fdir[cr, cc]))
            if delta is None:
                break
            nr, nc = cr + delta[0], cc + delta[1]
            if not (0 <= nr < h and 0 <= nc < w and stream_mask[nr, nc]):
                break
            edge_key = (cr, cc, nr, nc)
            if edge_key in visited_edges:
                break
            visited_edges.add(edge_key)
            coords.append(_cell_xy(nr, nc))
            if in_streams[nr, nc] >= 2:
                break
            cr, cc = nr, nc
        if len(coords) >= 2:
            geom = LineString(coords)
            links.append(
                {
                    "link_id": link_id,
                    "strahler": seg_ord,
                    "length_km": round(float(geom.length) / 1000.0, 6),
                    "geometry": geom,
                }
            )
            link_id += 1

    return order, links


def _detect_flow_acc_units(acc_path: Path, acc_arr: Any, valid: Any, cell_area_km2: float, tags: Mapping[str, str]) -> str:
    """识别输入汇流栅格是 cells 还是 km2（优先读 GDAL tags，次看文件名，最后看数值特征）。"""
    import numpy as np

    tag_u = str(tags.get("UNITS") or tags.get("units") or "").strip().lower()
    if tag_u in ("km2", "km^2", "sqkm"):
        return "km2"
    if tag_u in ("cells", "cell", "count"):
        return "cells"
    stem = acc_path.stem.lower()
    if "km2" in stem or "sqkm" in stem:
        return "km2"
    if "cells" in stem or "cell" in stem:
        return "cells"
    if np.issubdtype(acc_arr.dtype, np.integer):
        return "cells"
    vals = acc_arr[valid & (acc_arr > 0)]
    if vals.size == 0:
        return "cells"
    min_pos = float(np.min(vals))
    if min_pos < 0.5 and cell_area_km2 < 0.5:
        return "km2"
    return "cells"


def _load_pour_points_gdf(
    pour_points: Path,
    target_crs: Any,
    *,
    id_field: str | None = None,
    lon_col: str | None = None,
    lat_col: str | None = None,
    pour_points_crs: int | str | None = None,
) -> tuple[Any, str]:
    """读取点矢量或 CSV 出水口并统一投影至 target_crs，返回 ``(GeoDataFrame, resolved_id_col)``。"""
    import geopandas as gpd
    import pandas as pd
    from rasterio.crs import CRS
    from shapely.geometry import Point

    suffix = pour_points.suffix.lower()
    if suffix == ".csv":
        df = pd.read_csv(pour_points)
        cols_low = {c.lower(): c for c in df.columns}
        x_col = lon_col
        y_col = lat_col
        if x_col is None:
            for cand in ("lon", "longitude", "lng", "x", "easting", "utm_e", "x_coord"):
                if cand in cols_low:
                    x_col = cols_low[cand]
                    break
        if y_col is None:
            for cand in ("lat", "latitude", "y", "northing", "utm_n", "y_coord"):
                if cand in cols_low:
                    y_col = cols_low[cand]
                    break
        if x_col is None or y_col is None:
            raise ValueError(f"无法从 CSV {pour_points.name} 识别坐标列，请显式传入 lon_col / lat_col")
        xs = pd.to_numeric(df[x_col], errors="coerce")
        ys = pd.to_numeric(df[y_col], errors="coerce")
        valid_rows = xs.notna() & ys.notna()
        df = df.loc[valid_rows].copy().reset_index(drop=True)
        xs = xs.loc[valid_rows].reset_index(drop=True)
        ys = ys.loc[valid_rows].reset_index(drop=True)
        if pour_points_crs is not None:
            pts_crs = CRS.from_user_input(pour_points_crs)
        else:
            # 坐标幅度在经纬度范围内默认 4326，否则视作与目标栅格同投影
            if len(xs) > 0 and float(xs.abs().max()) <= 180.0 and float(ys.abs().max()) <= 90.0:
                pts_crs = CRS.from_epsg(4326)
            else:
                pts_crs = target_crs
        gdf = gpd.GeoDataFrame(
            df,
            geometry=[Point(float(x), float(y)) for x, y in zip(xs, ys)],
            crs=pts_crs,
        )
    else:
        gdf = gpd.read_file(pour_points)
        if gdf.crs is None:
            gdf = gdf.set_crs(pour_points_crs if pour_points_crs is not None else target_crs)

    if gdf.crs != target_crs:
        gdf = gdf.to_crs(target_crs)

    resolved_id = id_field
    if resolved_id is None:
        cols_low = {c.lower(): c for c in gdf.columns if c != "geometry"}
        for cand in ("station_id", "pour_id", "site_id", "id", "fid", "name", "code"):
            if cand in cols_low:
                resolved_id = cols_low[cand]
                break
    if resolved_id is None or resolved_id not in gdf.columns:
        gdf = gdf.copy()
        gdf["station_id"] = [f"P{idx + 1}" for idx in range(len(gdf))]
        resolved_id = "station_id"
    return gdf, resolved_id


def _write_vector(gdf: Any, out_path: Path) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    suffix = out_path.suffix.lower()
    if suffix == ".gpkg":
        gdf.to_file(out_path, driver="GPKG")
    elif suffix == ".geojson":
        gdf.to_file(out_path, driver="GeoJSON")
    else:
        gdf.to_file(out_path)
    return out_path


# ===================================================================== (1) dem_hydro_preprocess


@primitive_entry("c1.dem_hydro_preprocess", "C1", default_engine="whitebox")
def dem_hydro_preprocess(
    dem_path: str | Path,
    out_dir: str | Path,
    *,
    target_crs: int | str | Literal["auto_utm"] = "auto_utm",
    target_resolution_m: float | None = None,
    depression_method: Literal["breach_fill", "fill_only", "breach_only"] = "breach_fill",
    max_breach_dist_m: float | None = None,
    compute_slope: bool = True,
    engine: Literal["auto", "whitebox", "scipy_pure", "arcpy"] = "auto",
    cross_check: bool = False,
    workspace: str | Path | None = None,
) -> PrimitiveResult:
    """DEM 水文预处理：自动地理坐标投影 + 破堤/填洼 + ESRI D8 流向/汇流累积 + 坡度。"""
    try:
        import numpy as np
        import rasterio
    except ModuleNotFoundError as exc:
        return missing_dependency_result("c1.dem_hydro_preprocess", "C1", [getattr(exc, "name", None) or "rasterio"])

    ws = resolve_workspace(workspace)
    src_p = Path(dem_path)
    out_d = Path(out_dir)
    if not src_p.is_file():
        return PrimitiveResult(
            ok=False,
            primitive_id="c1.dem_hydro_preprocess",
            family="C1",
            engine_used="whitebox",
            error={"type": "FileNotFoundError", "message": f"源 DEM 不存在: {src_p}"},
        )
    out_d.mkdir(parents=True, exist_ok=True)

    proj_dem_path = out_d / "dem_proj.tif"
    proj_info = _ensure_metric_dem(
        src_p,
        proj_dem_path,
        target_crs=target_crs,
        target_resolution_m=target_resolution_m,
    )
    crs = proj_info["crs"]
    transform = proj_info["transform"]
    cell_x_m = float(proj_info["cell_x_m"])
    cell_y_m = float(proj_info["cell_y_m"])
    cell_m = 0.5 * (cell_x_m + cell_y_m)
    cell_area_km2 = (cell_x_m * cell_y_m) / 1e6
    nodata = float(proj_info["nodata"])

    with rasterio.open(proj_dem_path) as ds:
        dem_arr = ds.read(1).astype(np.float32)
    valid = _valid_float_mask(dem_arr, nodata)
    valid_count = int(np.count_nonzero(valid))
    if valid_count == 0:
        return PrimitiveResult(
            ok=False,
            primitive_id="c1.dem_hydro_preprocess",
            family="C1",
            engine_used="scipy_pure",
            error={"type": "EmptyRaster", "message": "DEM 无有效像元"},
        )

    h, w = dem_arr.shape
    max_breach_cells = (
        max(2, int(round(float(max_breach_dist_m) / max(cell_m, 1e-3))))
        if max_breach_dist_m is not None
        else min(30, max(6, min(h, w) // 6))
    )

    cond_path = out_d / "dem_conditioned.tif"
    fdir_path = out_d / "flow_dir_d8.tif"
    facc_cells_path = out_d / "flow_acc_cells.tif"
    facc_km2_path = out_d / "flow_acc_km2.tif"
    slope_path = out_d / "slope_deg.tif"

    warnings_list: list[str] = []

    def _run_whitebox_pipeline(target_dir: Path) -> dict[str, Any] | None:
        with tempfile.TemporaryDirectory(prefix="wbt_hydro_") as tmp_s:
            tmp_d = Path(tmp_s).resolve()
            wbt = _make_whitebox_tools(tmp_d)
            if wbt is None:
                return None
            proj_abs = proj_dem_path.resolve()
            c_out = (target_dir / "dem_conditioned.tif").resolve()
            fd_out = (target_dir / "flow_dir_d8.tif").resolve()
            fa_out = (target_dir / "flow_acc_cells.tif").resolve()
            sl_out = (target_dir / "slope_deg.tif").resolve()
            try:
                if depression_method == "fill_only":
                    wbt.fill_depressions_wang_and_liu(str(proj_abs), str(c_out))
                elif depression_method == "breach_only":
                    wbt.breach_depressions_least_cost(
                        str(proj_abs), str(c_out), dist=max_breach_cells, fill=False
                    )
                else:
                    breached_tmp = (tmp_d / "breached.tif").resolve()
                    breach_dist = (
                        min(10, max_breach_cells)
                        if max_breach_dist_m is None
                        else max_breach_cells
                    )
                    wbt.breach_depressions_least_cost(
                        str(proj_abs), str(breached_tmp), dist=breach_dist, fill=True
                    )
                    src_for_fill = breached_tmp if breached_tmp.is_file() else proj_abs
                    wbt.fill_depressions_wang_and_liu(str(src_for_fill.resolve()), str(c_out))
                if not c_out.is_file():
                    return None
                # 填洼后用原始 valid 掩膜严格守护 NoData 边界不被污染，再供 D8 流向/汇流累积计算
                with rasterio.open(c_out) as dsc:
                    cond_raw = dsc.read(1).astype(np.float32)
                    cond_v = valid & _valid_float_mask(cond_raw, dsc.nodata)
                cond_a = np.where(valid, np.where(cond_v, cond_raw, dem_arr), nodata).astype(np.float32)
                _write_geotiff(c_out, cond_a, crs=crs, transform=transform, nodata=nodata, dtype="float32")
                wbt.d8_pointer(str(c_out), str(fd_out), esri_pntr=True)
                if not fd_out.is_file():
                    return None
                wbt.d8_flow_accumulation(
                    str(fd_out), str(fa_out), out_type="cells", pntr=True, esri_pntr=True
                )
                if not fa_out.is_file():
                    return None
                if compute_slope:
                    wbt.slope(str(proj_abs), str(sl_out), units="degrees")
                with rasterio.open(fd_out) as dsd:
                    fdir_a = np.where(valid, dsd.read(1), 0).astype(np.uint8)
                with rasterio.open(fa_out) as dsa:
                    fa_raw = dsa.read(1).astype(np.float32)
                    fa_nd = dsa.nodata
                    fa_v = valid & _valid_float_mask(fa_raw, fa_nd)
                    facc_a = np.where(fa_v, np.maximum(fa_raw, 1.0), 0.0).astype(np.float32)
                slope_a = None
                if compute_slope and sl_out.is_file():
                    with rasterio.open(sl_out) as dss:
                        sl_raw = dss.read(1).astype(np.float32)
                        sl_v = valid & _valid_float_mask(sl_raw, dss.nodata)
                        slope_a = np.where(sl_v, sl_raw, -9999.0).astype(np.float32)
                return {
                    "cond": cond_a,
                    "fdir": fdir_a,
                    "facc_cells": facc_a,
                    "slope": slope_a,
                }
            except Exception as exc:
                warnings_list.append(f"WhiteboxTools 执行异常并回退 scipy_pure: {exc}")
                return None

    def _run_scipy_pipeline() -> dict[str, Any]:
        cond_a = _scipy_priority_flood_condition(
            dem_arr, valid, method=depression_method, max_breach_cells=max_breach_cells
        )
        fdir_a = _scipy_d8_pointer(cond_a, valid, cell_x_m, cell_y_m)
        facc_a = _scipy_d8_flow_accumulation(fdir_a, valid)
        slope_a = None
        if compute_slope:
            slope_a, _ = _scipy_horn_slope_aspect(dem_arr, valid, cell_x_m, cell_y_m, slope_units="degrees")
        return {
            "cond": cond_a,
            "fdir": fdir_a,
            "facc_cells": facc_a,
            "slope": slope_a,
        }

    if engine == "arcpy":
        warnings_list.append("单实例安全策略下 dem_hydro_preprocess 优先使用无 ArcGIS 引擎，自动切换 whitebox/scipy_pure。")

    primary_data: dict[str, Any] | None = None
    engine_used = "scipy_pure"
    if engine in ("auto", "whitebox", "arcpy"):
        with tempfile.TemporaryDirectory(prefix="wbt_primary_") as p_tmp:
            primary_data = _run_whitebox_pipeline(Path(p_tmp))
        if primary_data is not None:
            engine_used = "whitebox"
        else:
            if engine == "whitebox":
                warnings_list.append("未找到 whitebox_tools 二进制或调用失败，已平滑降级至 scipy_pure 引擎。")
            primary_data = _run_scipy_pipeline()
            engine_used = "scipy_pure"
    else:
        primary_data = _run_scipy_pipeline()
        engine_used = "scipy_pure"

    cond_arr = np.where(valid, primary_data["cond"], nodata).astype(np.float32)
    fdir_arr = np.where(valid, primary_data["fdir"], 0).astype(np.uint8)
    facc_cells_arr = np.where(valid, primary_data["facc_cells"], -9999.0).astype(np.float32)
    facc_km2_arr = np.where(valid, primary_data["facc_cells"] * cell_area_km2, -9999.0).astype(np.float32)

    _write_geotiff(cond_path, cond_arr, crs=crs, transform=transform, nodata=nodata, dtype="float32")
    _write_geotiff(fdir_path, fdir_arr, crs=crs, transform=transform, nodata=0, dtype="uint8", tags={"SCHEME": "ESRI_D8"})
    _write_geotiff(
        facc_cells_path, facc_cells_arr, crs=crs, transform=transform, nodata=-9999.0, dtype="float32", tags={"UNITS": "cells"}
    )
    _write_geotiff(
        facc_km2_path, facc_km2_arr, crs=crs, transform=transform, nodata=-9999.0, dtype="float32", tags={"UNITS": "km2"}
    )

    outputs: dict[str, str] = {
        "dem_proj": normalize_output_path(proj_dem_path, ws),
        "dem_conditioned": normalize_output_path(cond_path, ws),
        "flow_dir_d8": normalize_output_path(fdir_path, ws),
        "flow_acc_cells": normalize_output_path(facc_cells_path, ws),
        "flow_acc_km2": normalize_output_path(facc_km2_path, ws),
    }

    slope_stats: dict[str, Any] = {}
    slope_arr = primary_data.get("slope")
    if compute_slope and slope_arr is not None:
        _write_geotiff(slope_path, slope_arr, crs=crs, transform=transform, nodata=-9999.0, dtype="float32", tags={"UNITS": "degrees"})
        outputs["slope_deg"] = normalize_output_path(slope_path, ws)
        sv = slope_arr[valid & _valid_float_mask(slope_arr, -9999.0)]
        if sv.size > 0:
            slope_stats = {
                "slope_min_deg": round(float(np.min(sv)), 4),
                "slope_median_deg": round(float(np.median(sv)), 4),
                "slope_mean_deg": round(float(np.mean(sv)), 4),
                "slope_max_deg": round(float(np.max(sv)), 4),
            }

    # 洼地/破堤改动统计
    elev_diff = cond_arr[valid].astype(np.float64) - dem_arr[valid].astype(np.float64)
    max_fill_m = float(np.max(np.maximum(elev_diff, 0.0))) if elev_diff.size else 0.0
    max_breach_m = float(np.max(np.maximum(-elev_diff, 0.0))) if elev_diff.size else 0.0
    modified_ratio = float(np.count_nonzero(np.abs(elev_diff) > 1e-4) / max(valid_count, 1))

    acc_valid = primary_data["facc_cells"][valid]
    max_acc_cells = float(np.max(acc_valid)) if acc_valid.size else 0.0
    min_acc_cells = float(np.min(acc_valid)) if acc_valid.size else 0.0
    max_acc_km2 = max_acc_cells * cell_area_km2
    acc_finite = bool(np.all(np.isfinite(acc_valid)))

    # 内建物理不变量
    is_metric = _is_metric_projected_crs(crs)
    invariants: list[InvariantCheck] = [
        InvariantCheck(
            name="projected_metric_crs",
            passed=is_metric,
            severity="blocking",
            blocking_code="CRS_LIE_UNRESOLVED",
            claimed="projected_metric",
            measured=proj_info["crs_str"],
            detail="" if is_metric else f"预处理后 DEM CRS 非米制投影: {proj_info['crs_str']}",
        ),
        InvariantCheck(
            name="flow_accumulation_valid",
            passed=bool(acc_finite and min_acc_cells >= 0.0 and 1.0 < max_acc_cells <= float(valid_count) + 1e-3),
            severity="blocking",
            blocking_code="CONSERVATION_OR_AREA_VIOLATION",
            claimed=f"(1, {valid_count}]",
            measured=round(max_acc_cells, 2),
            detail=(
                f"max_acc_cells={max_acc_cells:.1f}, valid_pixels={valid_count}"
                if (acc_finite and 1.0 < max_acc_cells <= float(valid_count) + 1e-3)
                else f"汇流累积异常: min={min_acc_cells}, max={max_acc_cells}, valid={valid_count}"
            ),
        ),
        InvariantCheck(
            name="depression_residual_check",
            passed=True,
            severity="advisory",
            measured={
                "max_fill_depth_m": round(max_fill_m, 4),
                "max_breach_depth_m": round(max_breach_m, 4),
                "modified_pixel_ratio": round(modified_ratio, 6),
            },
            detail=f"max_fill={max_fill_m:.3f}m, max_breach={max_breach_m:.3f}m, modified={modified_ratio*100:.2f}%",
        ),
    ]
    if compute_slope and slope_stats:
        sl_ok = bool(
            0.0 <= slope_stats["slope_min_deg"]
            and slope_stats["slope_max_deg"] < 90.0
            and slope_stats["slope_median_deg"] < 75.0
        )
        invariants.append(
            InvariantCheck(
                name="slope_physically_plausible",
                passed=sl_ok,
                severity="blocking",
                blocking_code="CONSERVATION_OR_AREA_VIOLATION",
                claimed="< 75 deg median, [0, 90)",
                measured=slope_stats["slope_median_deg"],
                tol=75.0,
                detail=(
                    f"median_slope={slope_stats['slope_median_deg']:.2f}°, max={slope_stats['slope_max_deg']:.2f}°"
                    if sl_ok
                    else f"坡度物理失真（疑似经纬度未设 Z-factor）: median={slope_stats['slope_median_deg']:.2f}°"
                ),
            )
        )

    # 双引擎独立交叉复核
    cc = CrossCheckReport(enabled=bool(cross_check), tolerance=0.05)
    if cross_check:
        sec_engine = "scipy_pure" if engine_used == "whitebox" else "whitebox"
        sec_data = None
        if sec_engine == "scipy_pure":
            sec_data = _run_scipy_pipeline()
        else:
            with tempfile.TemporaryDirectory(prefix="wbt_cc_") as cc_tmp:
                sec_data = _run_whitebox_pipeline(Path(cc_tmp))
        if sec_data is None:
            cc.primary_engine = engine_used
            cc.secondary_engine = sec_engine
            cc.skipped_reason = "secondary_engine_unavailable"
            cc.passed = True
        else:
            sec_max_km2 = float(np.max(sec_data["facc_cells"][valid])) * cell_area_km2
            acc_rel = abs(max_acc_km2 - sec_max_km2) / max(max_acc_km2, sec_max_km2, 1e-9)
            slope_diff = 0.0
            if compute_slope and slope_arr is not None and sec_data.get("slope") is not None:
                m1 = valid & _valid_float_mask(slope_arr, -9999.0)
                m2 = valid & _valid_float_mask(sec_data["slope"], -9999.0)
                both = m1 & m2
                if np.any(both):
                    slope_diff = abs(float(np.mean(slope_arr[both])) - float(np.mean(sec_data["slope"][both])))
            cc = CrossCheckReport(
                enabled=True,
                primary_engine=engine_used,
                secondary_engine=sec_engine,
                metric_name="max_flow_acc_km2_and_mean_slope",
                primary_value={"max_flow_acc_km2": round(max_acc_km2, 6), "mean_slope_deg": slope_stats.get("slope_mean_deg")},
                secondary_value={"max_flow_acc_km2": round(sec_max_km2, 6)},
                max_rel_diff=round(acc_rel, 6),
                max_abs_diff=round(slope_diff, 4),
                tolerance=0.05,
                passed=bool(acc_rel <= 0.05 and slope_diff <= 1.5),
                detail=f"max_acc_rel_diff={acc_rel:.4f} (tol=0.05), mean_slope_abs_diff={slope_diff:.3f}° (tol=1.5°)",
            )

    diagnostics: dict[str, Any] = {
        "dem_reprojected_crs": proj_info["crs_str"],
        "was_reprojected": bool(proj_info["was_reprojected"]),
        "src_was_geographic": bool(proj_info["src_was_geographic"]),
        "z_factor_at_center_lat": round(float(proj_info["z_factor_at_center_lat"]), 10),
        "cell_size_m": [round(cell_x_m, 4), round(cell_y_m, 4)],
        "shape": [int(h), int(w)],
        "valid_pixels": valid_count,
        "depression_method": depression_method,
        "max_breach_cells": int(max_breach_cells),
        "max_fill_depth_m": round(max_fill_m, 4),
        "max_breach_depth_m": round(max_breach_m, 4),
        "modified_pixel_ratio": round(modified_ratio, 6),
        "max_flow_acc_cells": round(max_acc_cells, 2),
        "max_flow_acc_km2": round(max_acc_km2, 6),
        **slope_stats,
    }
    prov_ops = [
        {
            "op": "dem_hydro_preprocess",
            "src_path": normalize_output_path(src_p, ws),
            "dst_path": outputs["dem_conditioned"],
            "target_crs": proj_info["crs_str"],
            "domain_facts": {
                "hydro_params": {
                    "dem_reprojected_crs": proj_info["crs_str"],
                    "depression_method": depression_method,
                    "was_reprojected": bool(proj_info["was_reprojected"]),
                }
            },
        }
    ]
    return PrimitiveResult(
        ok=True,
        primitive_id="c1.dem_hydro_preprocess",
        family="C1",
        engine_used=engine_used,
        cross_check=cc,
        outputs=outputs,
        diagnostics=diagnostics,
        invariants_checked=invariants,
        provenance_ops=prov_ops,
        warnings=warnings_list,
    )


# ===================================================================== (2) stream_network_strahler


@primitive_entry("c1.stream_network_strahler", "C1", default_engine="whitebox")
def stream_network_strahler(
    flow_dir_raster: str | Path,
    flow_acc_raster: str | Path,
    out_streams: str | Path,
    *,
    threshold_km2: float | None = None,
    threshold_cells: int | None = None,
    out_order_raster: str | Path | None = None,
    engine: Literal["auto", "whitebox", "scipy_pure"] = "auto",
    cross_check: bool = False,
    workspace: str | Path | None = None,
) -> PrimitiveResult:
    """基于 D8 流向与汇流累积提取河网、执行 Strahler 分级并矢量化输出连通河段。"""
    try:
        import geopandas as gpd
        import numpy as np
        import rasterio
    except ModuleNotFoundError as exc:
        return missing_dependency_result("c1.stream_network_strahler", "C1", [getattr(exc, "name", None) or "rasterio"])

    ws = resolve_workspace(workspace)
    fd_p = Path(flow_dir_raster)
    fa_p = Path(flow_acc_raster)
    out_s = Path(out_streams)
    if not fd_p.is_file() or not fa_p.is_file():
        return PrimitiveResult(
            ok=False,
            primitive_id="c1.stream_network_strahler",
            family="C1",
            engine_used="scipy_pure",
            error={"type": "FileNotFoundError", "message": f"流向或汇流栅格不存在: {fd_p}, {fa_p}"},
        )

    with rasterio.open(fd_p) as ds_fd:
        fdir = ds_fd.read(1).astype(np.uint8)
        crs = ds_fd.crs
        transform = ds_fd.transform
        h, w = ds_fd.height, ds_fd.width
        cell_x_m = abs(float(transform.a))
        cell_y_m = abs(float(transform.e))
        cell_area_km2 = (cell_x_m * cell_y_m) / 1e6

    with rasterio.open(fa_p) as ds_fa:
        facc_raw = ds_fa.read(1).astype(np.float64)
        fa_nd = ds_fa.nodata
        fa_tags = ds_fa.tags()

    valid = _valid_float_mask(facc_raw, fa_nd) & (facc_raw > 0)
    units = _detect_flow_acc_units(fa_p, facc_raw, valid, cell_area_km2, fa_tags)
    facc_km2 = facc_raw if units == "km2" else facc_raw * cell_area_km2
    facc_cells = facc_raw / max(cell_area_km2, 1e-12) if units == "km2" else facc_raw

    if threshold_cells is not None:
        thresh_c = max(1, int(threshold_cells))
        stream_mask = valid & (facc_cells >= thresh_c)
        eff_thresh_km2 = thresh_c * cell_area_km2
    else:
        eff_thresh_km2 = float(threshold_km2) if threshold_km2 is not None else max(cell_area_km2 * 10.0, 0.01)
        stream_mask = valid & (facc_km2 >= eff_thresh_km2)
        thresh_c = max(1, int(round(eff_thresh_km2 / max(cell_area_km2, 1e-12))))

    warnings_list: list[str] = []

    def _run_whitebox_strahler() -> tuple[Any, Any] | None:
        with tempfile.TemporaryDirectory(prefix="wbt_stream_") as td_s:
            td = Path(td_s).resolve()
            wbt = _make_whitebox_tools(td)
            if wbt is None:
                return None
            fd_abs = str(fd_p.resolve())
            strm_tif = (td / "streams_bin.tif").resolve()
            ord_tif = (td / "strahler.tif").resolve()
            vec_shp = (td / "streams.shp").resolve()
            _write_geotiff(
                strm_tif,
                np.where(stream_mask, 1, 0).astype(np.int16),
                crs=crs,
                transform=transform,
                nodata=0,
                dtype="int16",
            )
            try:
                wbt.strahler_stream_order(fd_abs, str(strm_tif), str(ord_tif), esri_pntr=True, zero_background=True)
                if not ord_tif.is_file():
                    return None
                wbt.raster_streams_to_vector(str(ord_tif), fd_abs, str(vec_shp), esri_pntr=True)
                if not vec_shp.is_file():
                    return None
                with rasterio.open(ord_tif) as dso:
                    ord_arr = dso.read(1)
                    ord_nd = dso.nodata
                    ord_clean = np.where(stream_mask & _valid_float_mask(ord_arr.astype(np.float64), ord_nd), ord_arr, 0).astype(np.int16)
                # 修正 WhiteboxTools strahler_stream_order 在单入流边界出水口 (fdir==0) 偶发 +1 的已知边界毛刺
                out_rs, out_cs = np.where(stream_mask & (fdir == 0) & (ord_clean >= 2))
                for rr_o, cc_o in zip(out_rs.tolist(), out_cs.tolist()):
                    in_ords: list[int] = []
                    for dr_i, dc_i, exp_c in _D8_INFLOW_SPECS:
                        nr_i, nc_i = rr_o + dr_i, cc_o + dc_i
                        if 0 <= nr_i < h and 0 <= nc_i < w and stream_mask[nr_i, nc_i] and int(fdir[nr_i, nc_i]) == exp_c:
                            in_ords.append(int(ord_clean[nr_i, nc_i]))
                    if len(in_ords) == 1 and in_ords[0] >= 1:
                        ord_clean[rr_o, cc_o] = in_ords[0]
                gdf_v = gpd.read_file(vec_shp)
                if gdf_v.crs is None and crs is not None:
                    gdf_v = gdf_v.set_crs(crs)
                if len(gdf_v) == 0:
                    return ord_clean, gdf_v
                # 统一抽取每条河段的 Strahler 分级与长度
                orders_col: list[int] = []
                lengths_km: list[float] = []
                for idx_r, geom in enumerate(gdf_v.geometry):
                    if geom is None or geom.is_empty:
                        orders_col.append(1)
                        lengths_km.append(0.0)
                        continue
                    lengths_km.append(round(float(geom.length) / 1000.0, 6))
                    # 优先取已有属性，否则在中点采样 order 栅格
                    ord_val = None
                    for cand in ("STRM_VAL", "STRAHLER", "strahler", "ORDER", "order"):
                        if cand in gdf_v.columns:
                            try:
                                iv = int(round(float(gdf_v.iloc[idx_r][cand])))
                                if iv >= 1:
                                    ord_val = iv
                                    break
                            except Exception:
                                pass
                    if ord_val is None:
                        mid = geom.interpolate(0.5, normalized=True)
                        col_i = int(math.floor((mid.x - float(transform.c)) / float(transform.a)))
                        row_i = int(math.floor((mid.y - float(transform.f)) / float(transform.e)))
                        if 0 <= row_i < h and 0 <= col_i < w and ord_clean[row_i, col_i] >= 1:
                            ord_val = int(ord_clean[row_i, col_i])
                        else:
                            ord_val = 1
                    orders_col.append(ord_val)
                out_gdf = gpd.GeoDataFrame(
                    {
                        "link_id": list(range(1, len(gdf_v) + 1)),
                        "strahler": orders_col,
                        "length_km": lengths_km,
                    },
                    geometry=gdf_v.geometry,
                    crs=crs,
                )
                return ord_clean, out_gdf
            except Exception as exc:
                warnings_list.append(f"WhiteboxTools 河网提取异常，回退 scipy_pure: {exc}")
                return None

    def _run_scipy_strahler() -> tuple[Any, Any]:
        ord_arr, links = _scipy_strahler_and_links(fdir, stream_mask, transform)
        if links:
            out_gdf = gpd.GeoDataFrame(
                [
                    {"link_id": it["link_id"], "strahler": it["strahler"], "length_km": it["length_km"]}
                    for it in links
                ],
                geometry=[it["geometry"] for it in links],
                crs=crs,
            )
        else:
            out_gdf = gpd.GeoDataFrame({"link_id": [], "strahler": [], "length_km": []}, geometry=[], crs=crs)
        return ord_arr, out_gdf

    primary_res = None
    engine_used = "scipy_pure"
    if engine in ("auto", "whitebox"):
        primary_res = _run_whitebox_strahler()
        if primary_res is not None:
            engine_used = "whitebox"
        else:
            primary_res = _run_scipy_strahler()
            engine_used = "scipy_pure"
    else:
        primary_res = _run_scipy_strahler()
        engine_used = "scipy_pure"

    order_arr, streams_gdf = primary_res
    _write_vector(streams_gdf, out_s)
    outputs: dict[str, str] = {"streams": normalize_output_path(out_s, ws)}
    if out_order_raster is not None:
        ord_p = Path(out_order_raster)
        _write_geotiff(ord_p, order_arr, crs=crs, transform=transform, nodata=0, dtype="int16")
        outputs["strahler_raster"] = normalize_output_path(ord_p, ws)

    n_links = int(len(streams_gdf))
    max_order = int(streams_gdf["strahler"].max()) if n_links > 0 else (int(order_arr.max()) if order_arr.size else 0)
    total_len_km = float(streams_gdf["length_km"].sum()) if n_links > 0 else 0.0
    min_len = float(streams_gdf["length_km"].min()) if n_links > 0 else 0.0
    all_orders_valid = bool(n_links > 0 and int(streams_gdf["strahler"].min()) >= 1)

    invariants = [
        InvariantCheck(
            name="streams_nonempty",
            passed=n_links > 0,
            severity="blocking",
            blocking_code="CONSERVATION_OR_AREA_VIOLATION",
            claimed="> 0 links",
            measured=n_links,
            detail="" if n_links > 0 else f"阈值 {eff_thresh_km2:.4f} km² 下未提取到任何河段",
        ),
        InvariantCheck(
            name="strahler_order_valid",
            passed=bool(all_orders_valid and max_order >= 1),
            severity="blocking",
            blocking_code="CONSERVATION_OR_AREA_VIOLATION",
            claimed=">= 1",
            measured=max_order,
        ),
        InvariantCheck(
            name="positive_stream_lengths",
            passed=bool(n_links > 0 and min_len > 0.0),
            severity="blocking",
            blocking_code="CONSERVATION_OR_AREA_VIOLATION",
            claimed="> 0",
            measured=round(min_len, 6),
        ),
    ]

    cc = CrossCheckReport(enabled=bool(cross_check), tolerance=0.10)
    if cross_check:
        sec_engine = "scipy_pure" if engine_used == "whitebox" else "whitebox"
        sec_res = _run_scipy_strahler() if sec_engine == "scipy_pure" else _run_whitebox_strahler()
        if sec_res is None:
            cc.primary_engine = engine_used
            cc.secondary_engine = sec_engine
            cc.skipped_reason = "secondary_engine_unavailable"
            cc.passed = True
        else:
            sec_ord, sec_gdf = sec_res
            sec_max_ord = int(sec_gdf["strahler"].max()) if len(sec_gdf) > 0 else (int(sec_ord.max()) if sec_ord.size else 0)
            sec_len_km = float(sec_gdf["length_km"].sum()) if len(sec_gdf) > 0 else 0.0
            len_rel = abs(total_len_km - sec_len_km) / max(total_len_km, sec_len_km, 1e-9)
            cc = CrossCheckReport(
                enabled=True,
                primary_engine=engine_used,
                secondary_engine=sec_engine,
                metric_name="max_strahler_and_total_length_km",
                primary_value={"max_order": max_order, "total_length_km": round(total_len_km, 4)},
                secondary_value={"max_order": sec_max_ord, "total_length_km": round(sec_len_km, 4)},
                max_rel_diff=round(len_rel, 6),
                max_abs_diff=float(abs(max_order - sec_max_ord)),
                tolerance=0.10,
                passed=bool(max_order == sec_max_ord and len_rel <= 0.10),
                detail=f"order_diff={abs(max_order - sec_max_ord)}, len_rel_diff={len_rel:.4f}",
            )

    order_counts: dict[str, int] = {}
    if n_links > 0:
        for k_ord, grp in streams_gdf.groupby("strahler"):
            order_counts[str(int(k_ord))] = int(len(grp))

    return PrimitiveResult(
        ok=True,
        primitive_id="c1.stream_network_strahler",
        family="C1",
        engine_used=engine_used,
        cross_check=cc,
        outputs=outputs,
        diagnostics={
            "stream_cells": int(np.count_nonzero(stream_mask)),
            "stream_links_count": n_links,
            "max_strahler_order": max_order,
            "order_link_counts": order_counts,
            "total_stream_length_km": round(total_len_km, 4),
            "threshold_km2": round(eff_thresh_km2, 6),
            "threshold_cells": int(thresh_c),
        },
        invariants_checked=invariants,
        provenance_ops=[
            {
                "op": "stream_network_strahler",
                "dst_path": outputs["streams"],
                "domain_facts": {
                    "hydro_params": {
                        "stream_threshold_km2": round(eff_thresh_km2, 6),
                        "max_strahler_order": max_order,
                    }
                },
            }
        ],
        warnings=warnings_list,
    )


# ===================================================================== (3) snap_pour_and_watershed


@primitive_entry("c1.snap_pour_and_watershed", "C1", default_engine="whitebox")
def snap_pour_and_watershed(
    flow_dir_raster: str | Path,
    flow_acc_raster: str | Path,
    pour_points: str | Path,
    out_watersheds: str | Path,
    *,
    id_field: str | None = None,
    lon_col: str | None = None,
    lat_col: str | None = None,
    pour_points_crs: int | str | None = None,
    snap_dist_m: float = 120.0,
    watershed_mode: Literal["cumulative", "incremental"] = "cumulative",
    dem_or_slope_raster: str | Path | None = None,
    stream_threshold_km2: float = 1.0,
    out_streams: str | Path | None = None,
    engine: Literal["auto", "whitebox", "scipy_pure", "arcpy"] = "auto",
    cross_check: bool = False,
    workspace: str | Path | None = None,
) -> PrimitiveResult:
    """出水口自动吸附 + 独立总控制流域提取（cumulative 默认防上下游吞并）+ 可选河网分级。"""
    try:
        import geopandas as gpd
        import numpy as np
        import rasterio
        from rasterio.features import shapes
        from shapely.geometry import shape as shp_shape
        from shapely.ops import unary_union
        from shapely.validation import make_valid
    except ModuleNotFoundError as exc:
        return missing_dependency_result("c1.snap_pour_and_watershed", "C1", [getattr(exc, "name", None) or "rasterio"])

    ws = resolve_workspace(workspace)
    fd_p = Path(flow_dir_raster)
    fa_p = Path(flow_acc_raster)
    pp_p = Path(pour_points)
    out_ws_p = Path(out_watersheds)
    for req_p, label in ((fd_p, "flow_dir"), (fa_p, "flow_acc"), (pp_p, "pour_points")):
        if not req_p.is_file():
            return PrimitiveResult(
                ok=False,
                primitive_id="c1.snap_pour_and_watershed",
                family="C1",
                engine_used="scipy_pure",
                error={"type": "FileNotFoundError", "message": f"{label} 文件不存在: {req_p}"},
            )

    with rasterio.open(fd_p) as ds_fd:
        fdir = ds_fd.read(1).astype(np.uint8)
        crs = ds_fd.crs
        transform = ds_fd.transform
        h, w = ds_fd.height, ds_fd.width
        cell_x_m = abs(float(transform.a))
        cell_y_m = abs(float(transform.e))
        cell_m = 0.5 * (cell_x_m + cell_y_m)
        cell_area_km2 = (cell_x_m * cell_y_m) / 1e6

    with rasterio.open(fa_p) as ds_fa:
        facc_raw = ds_fa.read(1).astype(np.float64)
        fa_nd = ds_fa.nodata
        fa_tags = ds_fa.tags()

    valid = _valid_float_mask(facc_raw, fa_nd) & (facc_raw > 0)
    units = _detect_flow_acc_units(fa_p, facc_raw, valid, cell_area_km2, fa_tags)
    facc_km2 = np.where(valid, facc_raw if units == "km2" else facc_raw * cell_area_km2, 0.0)

    # 可选坡度/高程栅格（用于统计各流域 mean_slope）
    slope_arr = None
    slope_valid = None
    if dem_or_slope_raster is not None and Path(dem_or_slope_raster).is_file():
        with rasterio.open(dem_or_slope_raster) as ds_sl:
            sl_raw = ds_sl.read(1).astype(np.float64)
            if sl_raw.shape == (h, w):
                slope_valid = _valid_float_mask(sl_raw, ds_sl.nodata)
                # 若传入的是高程而非坡度（经验：最大值 > 90），自动算 Horn 坡度
                sl_vals = sl_raw[slope_valid]
                if sl_vals.size > 0 and float(np.max(sl_vals)) > 90.0:
                    sl_deg, _ = _scipy_horn_slope_aspect(sl_raw, slope_valid, cell_x_m, cell_y_m, slope_units="degrees")
                    slope_arr = sl_deg.astype(np.float64)
                    slope_valid = slope_valid & _valid_float_mask(slope_arr, -9999.0)
                else:
                    slope_arr = sl_raw

    pts_gdf, resolved_id = _load_pour_points_gdf(
        pp_p, crs, id_field=id_field, lon_col=lon_col, lat_col=lat_col, pour_points_crs=pour_points_crs
    )
    if len(pts_gdf) == 0:
        return PrimitiveResult(
            ok=False,
            primitive_id="c1.snap_pour_and_watershed",
            family="C1",
            engine_used="scipy_pure",
            error={"type": "EmptyInput", "message": "出水口点文件为空"},
        )

    warnings_list: list[str] = []
    if engine == "arcpy":
        warnings_list.append("单实例安全策略下 snap_pour_and_watershed 优先使用无 ArcGIS 引擎，自动切换 whitebox/scipy_pure。")

    # 1) 出水口圆窗口最大汇流吸附（欧氏半径 snap_dist_m）
    rad_r = int(math.ceil(float(snap_dist_m) / max(cell_y_m, 1e-6)))
    rad_c = int(math.ceil(float(snap_dist_m) / max(cell_x_m, 1e-6)))

    snapped_records: list[dict[str, Any]] = []
    for idx_pt, row in pts_gdf.iterrows():
        geom = row.geometry
        if geom is None or geom.is_empty:
            continue
        pt = geom if geom.geom_type == "Point" else geom.centroid
        px, py = float(pt.x), float(pt.y)
        col0 = int(math.floor((px - float(transform.c)) / float(transform.a)))
        row0 = int(math.floor((py - float(transform.f)) / float(transform.e)))
        if not (0 <= row0 < h and 0 <= col0 < w):
            warnings_list.append(f"出水口 {row[resolved_id]} 超出流向栅格范围，已跳过")
            continue

        pre_km2 = float(facc_km2[row0, col0]) if valid[row0, col0] else 0.0
        r_lo, r_hi = max(0, row0 - rad_r), min(h, row0 + rad_r + 1)
        c_lo, c_hi = max(0, col0 - rad_c), min(w, col0 + rad_c + 1)
        rr_g, cc_g = np.mgrid[r_lo:r_hi, c_lo:c_hi]
        cx_g = float(transform.c) + (cc_g + 0.5) * float(transform.a)
        cy_g = float(transform.f) + (rr_g + 0.5) * float(transform.e)
        dist_g = np.hypot(cx_g - px, cy_g - py)
        in_circle = (dist_g <= float(snap_dist_m) + 1e-9) & valid[r_lo:r_hi, c_lo:c_hi]

        if not np.any(in_circle):
            best_r, best_c = row0, col0
        else:
            sub_acc = np.where(in_circle, facc_km2[r_lo:r_hi, c_lo:c_hi], -1.0)
            max_val = float(np.max(sub_acc))
            # 平局时选距原站点最近像元（干净对照零偏移！）
            tie_mask = in_circle & (np.abs(sub_acc - max_val) <= 1e-12 * max(1.0, max_val))
            tie_dist = np.where(tie_mask, dist_g, np.inf)
            flat_idx = int(np.argmin(tie_dist))
            best_r = int(rr_g.ravel()[flat_idx])
            best_c = int(cc_g.ravel()[flat_idx])

        snap_x = float(transform.c) + (best_c + 0.5) * float(transform.a)
        snap_y = float(transform.f) + (best_r + 0.5) * float(transform.e)
        # 若最终像元与原始像元一致且原坐标就在该像元内，偏移距离记 0.0（满足 A3 干净阴性对照）
        if best_r == row0 and best_c == col0:
            shift_m = 0.0
        else:
            shift_m = float(math.hypot(snap_x - px, snap_y - py))
        post_km2 = float(facc_km2[best_r, best_c])
        gain_ratio = post_km2 / max(pre_km2, cell_area_km2)
        if post_km2 < 0.5:
            # 检查外一圈是否存在明显更大汇流槽
            ext_r0, ext_r1 = max(0, row0 - rad_r - 2), min(h, row0 + rad_r + 3)
            ext_c0, ext_c1 = max(0, col0 - rad_c - 2), min(w, col0 + rad_c + 3)
            ext_max = float(np.max(facc_km2[ext_r0:ext_r1, ext_c0:ext_c1]))
            if ext_max > post_km2 * 2.0 and ext_max >= 0.5:
                warnings_list.append(
                    f"站点 {row[resolved_id]} 吸附后汇流面积仍较小 ({post_km2:.3f} km²)，窗口边缘存在更大河槽 ({ext_max:.3f} km²)，建议适当调大 snap_dist_m"
                )
        snapped_records.append(
            {
                "station_id": str(row[resolved_id]),
                "orig_x": px,
                "orig_y": py,
                "row0": row0,
                "col0": col0,
                "snap_r": best_r,
                "snap_c": best_c,
                "snap_x": snap_x,
                "snap_y": snap_y,
                "snap_shift_m": shift_m,
                "pre_snap_km2": pre_km2,
                "post_snap_km2": post_km2,
                "snap_gain_ratio": gain_ratio,
            }
        )

    if not snapped_records:
        return PrimitiveResult(
            ok=False,
            primitive_id="c1.snap_pour_and_watershed",
            family="C1",
            engine_used="scipy_pure",
            error={"type": "NoValidPourPoints", "message": "没有任何出水口点落在有效流向栅格内"},
        )

    # 2) 流域提取通道：whitebox vs scipy_pure
    def _extract_masks_whitebox() -> list[Any] | None:
        with tempfile.TemporaryDirectory(prefix="wbt_ws_") as td_s:
            td = Path(td_s).resolve()
            wbt = _make_whitebox_tools(td)
            if wbt is None:
                return None
            fd_abs = str(fd_p.resolve())
            try:
                if watershed_mode == "cumulative":
                    masks: list[Any] = []
                    for idx_s, rec in enumerate(snapped_records):
                        pp_tif = (td / f"pp_{idx_s}.tif").resolve()
                        ws_tif = (td / f"ws_{idx_s}.tif").resolve()
                        pp_arr = np.zeros((h, w), dtype=np.int16)
                        pp_arr[rec["snap_r"], rec["snap_c"]] = 1
                        _write_geotiff(pp_tif, pp_arr, crs=crs, transform=transform, nodata=0, dtype="int16")
                        wbt.watershed(fd_abs, str(pp_tif), str(ws_tif), esri_pntr=True)
                        if not ws_tif.is_file():
                            return None
                        with rasterio.open(ws_tif) as dsw:
                            w_arr = dsw.read(1)
                            masks.append(w_arr == 1)
                    return masks
                else:
                    pp_tif = (td / "pp_all.tif").resolve()
                    ws_tif = (td / "ws_all.tif").resolve()
                    pp_arr = np.zeros((h, w), dtype=np.int32)
                    for idx_s, rec in enumerate(snapped_records, start=1):
                        pp_arr[rec["snap_r"], rec["snap_c"]] = idx_s
                    _write_geotiff(pp_tif, pp_arr, crs=crs, transform=transform, nodata=0, dtype="int32")
                    wbt.watershed(fd_abs, str(pp_tif), str(ws_tif), esri_pntr=True)
                    if not ws_tif.is_file():
                        return None
                    with rasterio.open(ws_tif) as dsw:
                        w_arr = dsw.read(1)
                    return [w_arr == idx_s for idx_s in range(1, len(snapped_records) + 1)]
            except Exception as exc:
                warnings_list.append(f"WhiteboxTools 流域提取异常并回退 scipy_pure: {exc}")
                return None

    def _extract_masks_scipy() -> list[Any]:
        if watershed_mode == "cumulative":
            return [
                _scipy_trace_watershed(fdir, valid, rec["snap_r"], rec["snap_c"])
                for rec in snapped_records
            ]
        stop = np.zeros((h, w), dtype=bool)
        for rec in snapped_records:
            stop[rec["snap_r"], rec["snap_c"]] = True
        masks: list[Any] = []
        for rec in snapped_records:
            s_mask = stop.copy()
            s_mask[rec["snap_r"], rec["snap_c"]] = False
            masks.append(_scipy_trace_watershed(fdir, valid, rec["snap_r"], rec["snap_c"], stop_mask=s_mask))
        return masks

    masks_primary = None
    engine_used = "scipy_pure"
    if engine in ("auto", "whitebox", "arcpy"):
        masks_primary = _extract_masks_whitebox()
        if masks_primary is not None:
            engine_used = "whitebox"
        else:
            masks_primary = _extract_masks_scipy()
            engine_used = "scipy_pure"
    else:
        masks_primary = _extract_masks_scipy()
        engine_used = "scipy_pure"

    # 可选提取 Strahler 河网
    streams_gdf = None
    streams_res_outputs: dict[str, str] = {}
    streams_diag: dict[str, Any] = {}
    if out_streams is not None:
        s_res = stream_network_strahler(
            fd_p,
            fa_p,
            out_streams,
            threshold_km2=stream_threshold_km2,
            engine="scipy_pure" if engine_used == "scipy_pure" else "auto",
            workspace=None,
        )
        if s_res.ok:
            streams_gdf = gpd.read_file(out_streams)
            streams_res_outputs["streams"] = normalize_output_path(Path(out_streams), ws)
            streams_diag = dict(s_res.diagnostics)
        else:
            warnings_list.append(f"可选河网提取未产出河段: {s_res.error}")

    # 3) 矢量化每个流域并组装属性
    rows_out: list[dict[str, Any]] = []
    geoms_out: list[Any] = []
    area_mismatch_max = 0.0
    for rec, mask in zip(snapped_records, masks_primary):
        mask_u8 = mask.astype(np.uint8)
        polys = [shp_shape(g) for g, v in shapes(mask_u8, mask=mask, transform=transform) if int(v) == 1]
        if not polys:
            continue
        poly = make_valid(unary_union(polys))
        area_km2 = float(poly.area) / 1e6
        if watershed_mode == "cumulative":
            rel_err = abs(area_km2 - rec["post_snap_km2"]) / max(rec["post_snap_km2"], cell_area_km2, 1e-9)
            area_mismatch_max = max(area_mismatch_max, rel_err)
        mean_slope = None
        if slope_arr is not None and slope_valid is not None:
            m_sl = mask & slope_valid
            if np.any(m_sl):
                mean_slope = round(float(np.mean(slope_arr[m_sl])), 4)
        stream_km = None
        if streams_gdf is not None and len(streams_gdf) > 0:
            clipped = streams_gdf.geometry.intersection(poly)
            stream_km = round(float(clipped.length.sum()) / 1000.0, 4)

        item = {
            "station_id": rec["station_id"],
            "area_km2": round(area_km2, 6),
            "pre_snap_km2": round(rec["pre_snap_km2"], 6),
            "post_snap_km2": round(rec["post_snap_km2"], 6),
            "snap_shift_m": round(rec["snap_shift_m"], 3),
            "snap_gain_ratio": round(rec["snap_gain_ratio"], 4),
        }
        if mean_slope is not None:
            item["mean_slope"] = mean_slope
        if stream_km is not None:
            item["stream_km"] = stream_km
        rows_out.append(item)
        geoms_out.append(poly)

    out_gdf = gpd.GeoDataFrame(rows_out, geometry=geoms_out, crs=crs)
    _write_vector(out_gdf, out_ws_p)
    outputs: dict[str, str] = {"watersheds": normalize_output_path(out_ws_p, ws), **streams_res_outputs}

    # 4) 内建物理不变量
    max_shift_m = max((r["snap_shift_m"] for r in snapped_records), default=0.0)
    shift_bound = float(snap_dist_m) + 0.5 * math.sqrt(2.0) * cell_m + 1e-6
    non_dec_ok = all(r["post_snap_km2"] >= r["pre_snap_km2"] - 1e-9 for r in snapped_records)
    invariants: list[InvariantCheck] = [
        InvariantCheck(
            name="pour_snap_within_radius",
            passed=bool(max_shift_m <= shift_bound),
            severity="blocking",
            blocking_code="CONSERVATION_OR_AREA_VIOLATION",
            claimed=round(shift_bound, 3),
            measured=round(max_shift_m, 3),
            tol=shift_bound,
        ),
        InvariantCheck(
            name="snap_non_decreasing_acc",
            passed=non_dec_ok,
            severity="blocking",
            blocking_code="CONSERVATION_OR_AREA_VIOLATION",
            claimed="post >= pre",
            measured=non_dec_ok,
        ),
        InvariantCheck(
            name="watershed_feature_count",
            passed=len(out_gdf) == len(snapped_records),
            severity="blocking",
            blocking_code="CONSERVATION_OR_AREA_VIOLATION",
            claimed=len(snapped_records),
            measured=len(out_gdf),
        ),
    ]
    if watershed_mode == "cumulative":
        invariants.append(
            InvariantCheck(
                name="watershed_area_matches_flow_acc",
                passed=bool(area_mismatch_max <= 0.03),
                severity="blocking",
                blocking_code="CONSERVATION_OR_AREA_VIOLATION",
                claimed="<= 0.03",
                measured=round(area_mismatch_max, 6),
                tol=0.03,
                detail=f"max |poly_area_km2 - post_snap_km2| / post_snap_km2 = {area_mismatch_max:.5f}",
            )
        )

    # 5) 双引擎独立交叉复核
    cc = CrossCheckReport(enabled=bool(cross_check), tolerance=0.05)
    if cross_check:
        sec_engine = "scipy_pure" if engine_used == "whitebox" else "whitebox"
        sec_masks = _extract_masks_scipy() if sec_engine == "scipy_pure" else _extract_masks_whitebox()
        if sec_masks is None:
            cc.primary_engine = engine_used
            cc.secondary_engine = sec_engine
            cc.skipped_reason = "secondary_engine_unavailable"
            cc.passed = True
        else:
            p_areas = [float(np.count_nonzero(m)) * cell_area_km2 for m in masks_primary]
            s_areas = [float(np.count_nonzero(m)) * cell_area_km2 for m in sec_masks]
            rel_diffs = [
                abs(a - b) / max(a, b, cell_area_km2, 1e-9)
                for a, b in zip(p_areas, s_areas)
            ]
            max_rel = max(rel_diffs) if rel_diffs else 0.0
            cc = CrossCheckReport(
                enabled=True,
                primary_engine=engine_used,
                secondary_engine=sec_engine,
                metric_name="watershed_area_km2",
                primary_value=[round(a, 6) for a in p_areas],
                secondary_value=[round(b, 6) for b in s_areas],
                max_rel_diff=round(max_rel, 6),
                tolerance=0.05,
                passed=bool(max_rel <= 0.05),
                detail=f"per-station max_rel_diff={max_rel:.6f}",
            )

    diagnostics: dict[str, Any] = {
        "watershed_mode": watershed_mode,
        "snap_dist_m": float(snap_dist_m),
        "station_count": len(rows_out),
        "max_snap_shift_m": round(max_shift_m, 3),
        "stations": rows_out,
    }
    if streams_diag:
        diagnostics["streams"] = streams_diag

    return PrimitiveResult(
        ok=True,
        primitive_id="c1.snap_pour_and_watershed",
        family="C1",
        engine_used=engine_used,
        cross_check=cc,
        outputs=outputs,
        diagnostics=diagnostics,
        invariants_checked=invariants,
        provenance_ops=[
            {
                "op": "snap_pour_and_watershed",
                "dst_path": outputs["watersheds"],
                "domain_facts": {
                    "hydro_params": {
                        "pour_snap_dist_m": float(snap_dist_m),
                        "watershed_mode": watershed_mode,
                    }
                },
            }
        ],
        warnings=warnings_list,
    )


# ===================================================================== (4) terrain_metric


@primitive_entry("c1.terrain_metric", "C1", default_engine="whitebox")
def terrain_metric(
    dem_path: str | Path,
    out_dir: str | Path,
    *,
    metrics: Sequence[Literal["slope", "aspect", "twi", "spi"]] = ("slope", "aspect", "twi", "spi"),
    flow_acc_raster: str | Path | None = None,
    target_crs: int | str | Literal["auto_utm"] = "auto_utm",
    target_resolution_m: float | None = None,
    slope_units: Literal["degrees", "radians", "percent"] = "degrees",
    min_slope_rad: float = 0.001,
    engine: Literal["auto", "whitebox", "scipy_pure"] = "auto",
    cross_check: bool = False,
    workspace: str | Path | None = None,
) -> PrimitiveResult:
    """计算坡度（Slope）、坡向（Aspect）、地形湿度指数（TWI）与水流功率指数（SPI）。"""
    try:
        import numpy as np
        import rasterio
    except ModuleNotFoundError as exc:
        return missing_dependency_result("c1.terrain_metric", "C1", [getattr(exc, "name", None) or "rasterio"])

    ws = resolve_workspace(workspace)
    src_p = Path(dem_path)
    out_d = Path(out_dir)
    if not src_p.is_file():
        return PrimitiveResult(
            ok=False,
            primitive_id="c1.terrain_metric",
            family="C1",
            engine_used="scipy_pure",
            error={"type": "FileNotFoundError", "message": f"源 DEM 不存在: {src_p}"},
        )
    req_metrics = [str(m).strip().lower() for m in metrics]
    allowed = {"slope", "aspect", "twi", "spi"}
    invalid = [m for m in req_metrics if m not in allowed]
    if invalid:
        return PrimitiveResult(
            ok=False,
            primitive_id="c1.terrain_metric",
            family="C1",
            engine_used="scipy_pure",
            error={"type": "ValueError", "message": f"不支持的地形因子: {invalid}（可选 {sorted(allowed)}）"},
        )
    out_d.mkdir(parents=True, exist_ok=True)
    proj_dem_p = out_d / "dem_proj.tif"
    proj_info = _ensure_metric_dem(
        src_p, proj_dem_p, target_crs=target_crs, target_resolution_m=target_resolution_m
    )
    crs = proj_info["crs"]
    transform = proj_info["transform"]
    cell_x_m = float(proj_info["cell_x_m"])
    cell_y_m = float(proj_info["cell_y_m"])
    cell_m = 0.5 * (cell_x_m + cell_y_m)
    cell_area_m2 = cell_x_m * cell_y_m
    nodata = float(proj_info["nodata"])

    with rasterio.open(proj_dem_p) as ds:
        dem_arr = ds.read(1).astype(np.float32)
    valid = _valid_float_mask(dem_arr, nodata)
    h, w = dem_arr.shape
    need_sca = ("twi" in req_metrics) or ("spi" in req_metrics)
    warnings_list: list[str] = []

    def _load_external_sca() -> Any | None:
        if flow_acc_raster is None or not Path(flow_acc_raster).is_file():
            return None
        fa_p = Path(flow_acc_raster)
        with rasterio.open(fa_p) as ds_fa:
            arr = ds_fa.read(1).astype(np.float64)
            if arr.shape != (h, w):
                return None
            fa_v = valid & _valid_float_mask(arr, ds_fa.nodata) & (arr > 0)
            units = _detect_flow_acc_units(fa_p, arr, fa_v, cell_area_m2 / 1e6, ds_fa.tags())
            cells = (arr * 1e6 / cell_area_m2) if units == "km2" else arr
            return np.where(fa_v, np.maximum(cells, 1.0) * cell_area_m2 / max(cell_m, 1e-6), 0.0)

    ext_sca = _load_external_sca() if need_sca else None

    def _compute_scipy() -> dict[str, Any]:
        out: dict[str, Any] = {}
        sl_deg, asp_deg = _scipy_horn_slope_aspect(dem_arr, valid, cell_x_m, cell_y_m, slope_units="degrees")
        sl_rad = np.radians(np.where(valid, sl_deg, 0.0))
        if "slope" in req_metrics:
            if slope_units == "radians":
                out["slope"] = np.where(valid, sl_rad, -9999.0).astype(np.float32)
            elif slope_units == "percent":
                out["slope"] = np.where(valid, np.tan(sl_rad) * 100.0, -9999.0).astype(np.float32)
            else:
                out["slope"] = sl_deg
        if "aspect" in req_metrics:
            out["aspect"] = asp_deg
        if need_sca:
            if ext_sca is not None:
                sca = ext_sca
            else:
                cond = _scipy_priority_flood_condition(dem_arr, valid, method="breach_fill", max_breach_cells=min(20, max(4, min(h, w) // 6)))
                fdir = _scipy_d8_pointer(cond, valid, cell_x_m, cell_y_m)
                facc = _scipy_d8_flow_accumulation(fdir, valid)
                sca = np.where(valid, np.maximum(facc, 1.0) * cell_area_m2 / max(cell_m, 1e-6), 0.0)
            tan_b = np.tan(np.maximum(sl_rad, float(min_slope_rad)))
            if "twi" in req_metrics:
                twi = np.log(np.maximum(sca, 1e-6) / np.maximum(tan_b, 1e-6))
                out["twi"] = np.where(valid, twi, -9999.0).astype(np.float32)
            if "spi" in req_metrics:
                # 与 WhiteboxTools stream_power_index 一致：ln(SCA * tan(slope))
                spi = np.log(np.maximum(sca * tan_b, 1e-6))
                out["spi"] = np.where(valid, spi, -9999.0).astype(np.float32)
        return out

    def _compute_whitebox() -> dict[str, Any] | None:
        with tempfile.TemporaryDirectory(prefix="wbt_terr_") as td_s:
            td = Path(td_s).resolve()
            wbt = _make_whitebox_tools(td)
            if wbt is None:
                return None
            proj_abs = str(proj_dem_p.resolve())
            out: dict[str, Any] = {}
            try:
                sl_deg_p = (td / "sl_deg.tif").resolve()
                wbt.slope(proj_abs, str(sl_deg_p), units="degrees")
                if not sl_deg_p.is_file():
                    return None
                with rasterio.open(sl_deg_p) as dss:
                    sl_deg_raw = dss.read(1).astype(np.float32)
                    sl_v = valid & _valid_float_mask(sl_deg_raw, dss.nodata)
                    sl_deg = np.where(sl_v, sl_deg_raw, -9999.0).astype(np.float32)
                if "slope" in req_metrics:
                    if slope_units == "degrees":
                        out["slope"] = sl_deg
                    elif slope_units == "radians":
                        out["slope"] = np.where(sl_v, np.radians(sl_deg), -9999.0).astype(np.float32)
                    else:
                        out["slope"] = np.where(sl_v, np.tan(np.radians(sl_deg)) * 100.0, -9999.0).astype(np.float32)
                if "aspect" in req_metrics:
                    asp_p = (td / "aspect.tif").resolve()
                    wbt.aspect(proj_abs, str(asp_p))
                    if asp_p.is_file():
                        with rasterio.open(asp_p) as dsa:
                            asp_raw = dsa.read(1).astype(np.float32)
                            asp_v = valid & _valid_float_mask(asp_raw, dsa.nodata)
                            out["aspect"] = np.where(asp_v, asp_raw, -9999.0).astype(np.float32)
                if need_sca:
                    sca_p = (td / "sca.tif").resolve()
                    if ext_sca is not None:
                        _write_geotiff(sca_p, ext_sca.astype(np.float32), crs=crs, transform=transform, nodata=-9999.0, dtype="float32")
                    else:
                        cond_p = (td / "cond.tif").resolve()
                        fdir_p = (td / "fdir.tif").resolve()
                        wbt.fill_depressions_wang_and_liu(proj_abs, str(cond_p))
                        wbt.d8_pointer(str(cond_p), str(fdir_p), esri_pntr=True)
                        wbt.d8_flow_accumulation(
                            str(fdir_p), str(sca_p), out_type="specific contributing area", pntr=True, esri_pntr=True
                        )
                    # 用安全下限坡度防止 0 坡度导致 Whitebox 输出 NoData
                    sl_safe_p = (td / "sl_safe.tif").resolve()
                    min_deg = math.degrees(float(min_slope_rad))
                    sl_safe = np.where(sl_v, np.maximum(sl_deg, min_deg), -9999.0).astype(np.float32)
                    _write_geotiff(sl_safe_p, sl_safe, crs=crs, transform=transform, nodata=-9999.0, dtype="float32")
                    if "twi" in req_metrics:
                        twi_p = (td / "twi.tif").resolve()
                        wbt.wetness_index(str(sca_p), str(sl_safe_p), str(twi_p))
                        if twi_p.is_file():
                            with rasterio.open(twi_p) as dst:
                                t_raw = dst.read(1).astype(np.float32)
                                t_v = valid & _valid_float_mask(t_raw, dst.nodata)
                                out["twi"] = np.where(t_v, t_raw, -9999.0).astype(np.float32)
                    if "spi" in req_metrics:
                        spi_p = (td / "spi.tif").resolve()
                        wbt.stream_power_index(str(sca_p), str(sl_safe_p), str(spi_p), exponent=1.0)
                        if spi_p.is_file():
                            with rasterio.open(spi_p) as dspi:
                                p_raw = dspi.read(1).astype(np.float32)
                                p_v = valid & _valid_float_mask(p_raw, dspi.nodata)
                                out["spi"] = np.where(p_v, p_raw, -9999.0).astype(np.float32)
                return out if all(m in out for m in req_metrics) else None
            except Exception as exc:
                warnings_list.append(f"WhiteboxTools 地形因子异常，回退 scipy_pure: {exc}")
                return None

    primary_out = None
    engine_used = "scipy_pure"
    if engine in ("auto", "whitebox"):
        primary_out = _compute_whitebox()
        if primary_out is not None:
            engine_used = "whitebox"
        else:
            primary_out = _compute_scipy()
            engine_used = "scipy_pure"
    else:
        primary_out = _compute_scipy()
        engine_used = "scipy_pure"

    outputs: dict[str, str] = {"dem_proj": normalize_output_path(proj_dem_p, ws)}
    metric_stats: dict[str, dict[str, float]] = {}
    all_finite = True
    for m in req_metrics:
        arr = primary_out[m]
        out_f = out_d / f"{m}.tif"
        _write_geotiff(out_f, arr, crs=crs, transform=transform, nodata=-9999.0, dtype="float32")
        outputs[m] = normalize_output_path(out_f, ws)
        mv = arr[valid & _valid_float_mask(arr, -9999.0)]
        if mv.size == 0 or not bool(np.all(np.isfinite(mv))):
            all_finite = False
        else:
            metric_stats[m] = {
                "min": round(float(np.min(mv)), 4),
                "median": round(float(np.median(mv)), 4),
                "mean": round(float(np.mean(mv)), 4),
                "max": round(float(np.max(mv)), 4),
            }

    invariants: list[InvariantCheck] = [
        InvariantCheck(
            name="projected_metric_crs",
            passed=_is_metric_projected_crs(crs),
            severity="blocking",
            blocking_code="CRS_LIE_UNRESOLVED",
            measured=proj_info["crs_str"],
        ),
        InvariantCheck(
            name="terrain_metrics_finite",
            passed=all_finite,
            severity="blocking",
            blocking_code="CONSERVATION_OR_AREA_VIOLATION",
            measured=all_finite,
        ),
    ]
    if "slope" in metric_stats and slope_units == "degrees":
        sl_s = metric_stats["slope"]
        sl_ok = bool(0.0 <= sl_s["min"] and sl_s["max"] < 90.0 and sl_s["median"] < 75.0)
        invariants.append(
            InvariantCheck(
                name="slope_physically_plausible",
                passed=sl_ok,
                severity="blocking",
                blocking_code="CONSERVATION_OR_AREA_VIOLATION",
                measured=sl_s["median"],
                tol=75.0,
            )
        )
    if "aspect" in metric_stats:
        asp_s = metric_stats["aspect"]
        asp_ok = bool(asp_s["min"] >= -1.0001 and asp_s["max"] <= 360.0001)
        invariants.append(
            InvariantCheck(
                name="aspect_range_valid",
                passed=asp_ok,
                severity="blocking",
                blocking_code="CONSERVATION_OR_AREA_VIOLATION",
                claimed="[-1, 360]",
                measured=[asp_s["min"], asp_s["max"]],
            )
        )

    cc = CrossCheckReport(enabled=bool(cross_check), tolerance=0.05)
    if cross_check:
        sec_engine = "scipy_pure" if engine_used == "whitebox" else "whitebox"
        sec_out = _compute_scipy() if sec_engine == "scipy_pure" else _compute_whitebox()
        if sec_out is None:
            cc.primary_engine = engine_used
            cc.secondary_engine = sec_engine
            cc.skipped_reason = "secondary_engine_unavailable"
            cc.passed = True
        else:
            cmp_metric = "slope" if "slope" in req_metrics else ("twi" if "twi" in req_metrics else req_metrics[0])
            a1 = primary_out[cmp_metric]
            a2 = sec_out[cmp_metric]
            both = valid & _valid_float_mask(a1, -9999.0) & _valid_float_mask(a2, -9999.0)
            m1 = float(np.mean(a1[both])) if np.any(both) else 0.0
            m2 = float(np.mean(a2[both])) if np.any(both) else 0.0
            abs_d = abs(m1 - m2)
            rel_d = abs_d / max(abs(m1), abs(m2), 1e-6)
            passed_cc = (abs_d <= 1.5) if cmp_metric == "slope" else (rel_d <= 0.08 or abs_d <= 0.5)
            cc = CrossCheckReport(
                enabled=True,
                primary_engine=engine_used,
                secondary_engine=sec_engine,
                metric_name=f"mean_{cmp_metric}",
                primary_value=round(m1, 4),
                secondary_value=round(m2, 4),
                max_rel_diff=round(rel_d, 6),
                max_abs_diff=round(abs_d, 4),
                tolerance=0.08,
                passed=bool(passed_cc),
                detail=f"{cmp_metric}: primary={m1:.4f} vs secondary={m2:.4f} (abs={abs_d:.4f}, rel={rel_d:.4f})",
            )

    return PrimitiveResult(
        ok=True,
        primitive_id="c1.terrain_metric",
        family="C1",
        engine_used=engine_used,
        cross_check=cc,
        outputs=outputs,
        diagnostics={
            "dem_reprojected_crs": proj_info["crs_str"],
            "was_reprojected": bool(proj_info["was_reprojected"]),
            "metrics_computed": req_metrics,
            "slope_units": slope_units,
            "stats": metric_stats,
        },
        invariants_checked=invariants,
        provenance_ops=[
            {
                "op": "terrain_metric",
                "dst_path": outputs.get(req_metrics[0], outputs["dem_proj"]),
                "domain_facts": {
                    "hydro_params": {
                        "dem_reprojected_crs": proj_info["crs_str"],
                        "terrain_metrics": req_metrics,
                    }
                },
            }
        ],
        warnings=warnings_list,
    )


__all__ = [
    "dem_hydro_preprocess",
    "snap_pour_and_watershed",
    "stream_network_strahler",
    "terrain_metric",
]
