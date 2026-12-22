# -*- coding: utf-8 -*-
"""模块 C4：栅格守恒与土地利用专家原语（Stage 8a / DAIR-581）。

包含 3 个通用确定性原语（零题面硬编码、顶层零第三方强依赖）：
1. ``align_and_resample_raster``：分类/连续自动锁定重采样 + 格网原点/参考栅格严格对齐 + 0 伪编码硬校验；
2. ``landuse_transition_matrix``：多期土地利用转移矩阵（自动对齐 + 行列边际零误差审计）；
3. ``conserved_count_upscale``：人口/计数栅格升尺度总量守恒（面密度零边界膨胀投影还原 + 子像元积分双引擎复核 + 可选行政区汇总守恒）。
"""

from __future__ import annotations

import csv
import math
import shutil
import subprocess
import tempfile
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


def _phase_residual(offset: float, step: float) -> float:
    """计算格网原点相位残差 min(r, 1-r)，r = (offset / step) mod 1。"""
    if step <= 0:
        return 0.0
    r = (offset / step) % 1.0
    return float(min(r, 1.0 - r))


def _row_pixel_areas_m2(
    crs: Any,
    transform: Any,
    width: int,
    height: int,
) -> tuple[Any, bool]:
    """计算每行单像元的物理面积（m²），返回 ``(1D float64 array[height], used_geodesic)``。"""
    import numpy as np
    from pyproj import Geod, Transformer

    dx = abs(float(transform.a))
    dy = abs(float(transform.e))
    epsg = None
    try:
        epsg = crs.to_epsg() if crs is not None else None
    except Exception:
        epsg = None

    if crs is not None and (crs.is_geographic or epsg == 3857):
        geod = Geod(ellps="GRS80")
        tf = None if crs.is_geographic else Transformer.from_crs(crs, 4326, always_xy=True)
        cx_mid = float(transform.c) + 0.5 * width * float(transform.a)
        areas = np.empty(height, dtype=np.float64)
        x0 = cx_mid
        x1 = cx_mid + float(transform.a)
        for r in range(height):
            y0 = float(transform.f) + r * float(transform.e)
            y1 = y0 + float(transform.e)
            xs = [x0, x1, x1, x0, x0]
            ys = [y0, y0, y1, y1, y0]
            if tf is not None:
                lons, lats = tf.transform(xs, ys)
            else:
                lons, lats = xs, ys
            a_m2, _ = geod.polygon_area_perimeter(lons, lats)
            areas[r] = abs(float(a_m2))
        return areas, True

    return np.full(height, dx * dy, dtype=np.float64), False


def _pick_safe_categorical_nodata(dtype_str: str, unique_vals: set[float]) -> float | int | None:
    low = dtype_str.lower()
    if "uint8" in low:
        for cand in (255, 0, 254, 253):
            if float(cand) not in unique_vals:
                return cand
        return None
    if "uint16" in low:
        for cand in (65535, 0, 65534):
            if float(cand) not in unique_vals:
                return cand
        return None
    if "uint32" in low:
        for cand in (4294967295, 0):
            if float(cand) not in unique_vals:
                return cand
        return None
    if "int" in low and "float" not in low:
        for cand in (-9999, -32768, 0, -1):
            if float(cand) not in unique_vals:
                if "int8" in low and not (-128 <= cand <= 127):
                    continue
                if "int16" in low and not (-32768 <= cand <= 32767):
                    continue
                return cand
        return None
    return -9999.0


def _valid_mask(arr: Any, nodata: float | None, extra_nodata: Sequence[float] = ()) -> Any:
    import numpy as np

    if np.issubdtype(arr.dtype, np.floating):
        mask = np.isfinite(arr)
    else:
        mask = np.ones(arr.shape, dtype=bool)
    if nodata is not None and math.isfinite(float(nodata)):
        mask &= arr != nodata
    for nd in extra_nodata:
        if nd is not None and math.isfinite(float(nd)):
            mask &= arr != nd
    return mask


# ===================================================================== (1) align_and_resample_raster


@primitive_entry("c4.align_and_resample_raster", "C4")
def align_and_resample_raster(
    src_raster: str | Path,
    dst_raster: str | Path,
    *,
    reference_raster: str | Path | None = None,
    target_crs: int | str | None = None,
    target_resolution: float | tuple[float, float] | None = None,
    resampling: Literal["auto", "nearest", "mode", "bilinear", "cubic", "average"] = "auto",
    data_nature: Literal["auto", "categorical", "continuous", "binary_mask"] = "auto",
    snap_origin: tuple[float, float] | None = None,
    nodata: float | None = None,
    cross_check: bool = False,
    workspace: str | Path | None = None,
) -> PrimitiveResult:
    """分类/连续自动锁定重采样 + 格网原点/参考栅格严格对齐。"""
    try:
        import numpy as np
        import rasterio
        from rasterio.crs import CRS
        from rasterio.enums import Resampling
        from rasterio.transform import Affine
        from rasterio.warp import calculate_default_transform, reproject, transform_bounds
    except ModuleNotFoundError as exc:
        return missing_dependency_result("c4.align_and_resample_raster", "C4", [getattr(exc, "name", None) or "rasterio"])

    ws = resolve_workspace(workspace)
    src_p = Path(src_raster)
    dst_p = Path(dst_raster)
    if not src_p.is_file():
        return PrimitiveResult(
            ok=False,
            primitive_id="c4.align_and_resample_raster",
            family="C4",
            engine_used="fast_geo",
            error={"type": "FileNotFoundError", "message": f"源栅格不存在: {src_p}"},
        )

    # 1) 判定栅格性质（自动对接模块 A forensics.raster_scan）
    forensics_nature = ""
    if data_nature == "auto":
        try:
            from ..forensics.raster_scan import profile_raster_forensics

            rf, _wkid, _cname = profile_raster_forensics(src_p)
            forensics_nature = str(rf.data_nature or "")
            if forensics_nature == "BINARY_MASK":
                eff_nature = "binary_mask"
            elif forensics_nature == "CATEGORICAL":
                eff_nature = "categorical"
            elif forensics_nature == "CONTINUOUS":
                eff_nature = "continuous"
            else:
                eff_nature = "continuous"
        except Exception:
            eff_nature = "continuous"
    else:
        eff_nature = str(data_nature).strip().lower()

    is_categorical = eff_nature in ("categorical", "binary_mask")
    req_resamp = str(resampling or "auto").strip().lower()

    # 2) 分类栅格重采样硬锁：严禁 BILINEAR/CUBIC/AVERAGE
    if is_categorical and req_resamp in ("bilinear", "cubic", "average"):
        inv = InvariantCheck(
            name="categorical_resampling_lock",
            passed=False,
            severity="blocking",
            blocking_code="CATEGORICAL_VALUE_CORRUPTION",
            claimed=req_resamp.upper(),
            measured="NEAREST/MODE",
            detail=(
                f"分类/掩膜栅格（data_nature={eff_nature}）严禁使用 {req_resamp.upper()} 重采样，"
                "会产生不存在的插值伪地类编码；请改用 nearest、mode 或 auto。"
            ),
        )
        return PrimitiveResult(
            ok=False,
            primitive_id="c4.align_and_resample_raster",
            family="C4",
            engine_used="fast_geo",
            diagnostics={"data_nature": eff_nature, "requested_resampling": req_resamp},
            invariants_checked=[inv],
            error={"type": "CategoricalResamplingBlocked", "message": inv.detail},
        )

    if req_resamp == "auto":
        method_str = "nearest" if is_categorical else "bilinear"
    else:
        method_str = req_resamp

    resamp_enum_map = {
        "nearest": Resampling.nearest,
        "mode": Resampling.mode,
        "bilinear": Resampling.bilinear,
        "cubic": Resampling.cubic,
        "average": Resampling.average,
    }
    if method_str not in resamp_enum_map:
        return PrimitiveResult(
            ok=False,
            primitive_id="c4.align_and_resample_raster",
            family="C4",
            engine_used="fast_geo",
            error={"type": "ValueError", "message": f"不支持的重采样算法: {method_str!r}"},
        )
    resamp_enum = resamp_enum_map[method_str]

    with rasterio.open(src_p) as src:
        src_crs = src.crs
        if src_crs is None:
            return PrimitiveResult(
                ok=False,
                primitive_id="c4.align_and_resample_raster",
                family="C4",
                engine_used="fast_geo",
                error={"type": "MissingCRS", "message": f"源栅格缺少 CRS 定义: {src_p}"},
            )
        src_dtype = str(src.dtypes[0])
        src_nodata = src.nodata
        band1 = src.read(1)
        src_v_mask = _valid_mask(band1, src_nodata)
        src_unique_vals: set[float] = set()
        if is_categorical:
            valid_px = band1[src_v_mask]
            if valid_px.size > 0:
                src_unique_vals = {float(v) for v in np.unique(valid_px)}

        # 解析目标 CRS 与格网
        ref_origin: tuple[float, float] | None = None
        ref_crs = None
        ref_transform = None
        ref_width = None
        ref_height = None
        if reference_raster is not None:
            ref_p = Path(reference_raster)
            if not ref_p.is_file():
                return PrimitiveResult(
                    ok=False,
                    primitive_id="c4.align_and_resample_raster",
                    family="C4",
                    engine_used="fast_geo",
                    error={"type": "FileNotFoundError", "message": f"参考栅格不存在: {ref_p}"},
                )
            with rasterio.open(ref_p) as ref:
                ref_crs = ref.crs
                ref_transform = ref.transform
                ref_width = int(ref.width)
                ref_height = int(ref.height)
                ref_origin = (float(ref_transform.c), float(ref_transform.f))

        if target_crs is not None:
            dst_crs = CRS.from_epsg(int(target_crs)) if isinstance(target_crs, int) else CRS.from_user_input(target_crs)
        elif ref_crs is not None:
            dst_crs = ref_crs
        else:
            dst_crs = src_crs

        res_tuple: tuple[float, float] | None = None
        if target_resolution is not None:
            if isinstance(target_resolution, (tuple, list)):
                res_tuple = (abs(float(target_resolution[0])), abs(float(target_resolution[1])))
            else:
                r_val = abs(float(target_resolution))
                res_tuple = (r_val, r_val)

        eff_snap_origin = snap_origin if snap_origin is not None else ref_origin
        snap_applied = False

        if reference_raster is not None and target_crs is None and res_tuple is None and snap_origin is None:
            # 严格绑定参考栅格完整网格（CRS + transform + width + height）
            dst_transform = ref_transform
            dst_width = int(ref_width)
            dst_height = int(ref_height)
            snap_applied = True
        elif eff_snap_origin is not None:
            # 按参考原点或显式 snap_origin 进行 tap 整数格网对齐
            minx, miny, maxx, maxy = transform_bounds(src_crs, dst_crs, *src.bounds, densify_pts=21)
            if res_tuple is not None:
                rx, ry = res_tuple
            elif ref_transform is not None and dst_crs == ref_crs:
                rx, ry = abs(float(ref_transform.a)), abs(float(ref_transform.e))
            else:
                tmp_tf, _, _ = calculate_default_transform(src_crs, dst_crs, src.width, src.height, *src.bounds)
                rx, ry = abs(float(tmp_tf.a)), abs(float(tmp_tf.e))
            x0, y0 = float(eff_snap_origin[0]), float(eff_snap_origin[1])
            left = x0 + math.floor((minx - x0) / rx + 1e-9) * rx
            right = x0 + math.ceil((maxx - x0) / rx - 1e-9) * rx
            top = y0 + math.ceil((maxy - y0) / ry - 1e-9) * ry
            bottom = y0 + math.floor((miny - y0) / ry + 1e-9) * ry
            dst_width = max(1, int(round((right - left) / rx)))
            dst_height = max(1, int(round((top - bottom) / ry)))
            dst_transform = Affine(rx, 0.0, left, 0.0, -ry, top)
            snap_applied = True
        else:
            dst_transform, dst_width, dst_height = calculate_default_transform(
                src_crs,
                dst_crs,
                src.width,
                src.height,
                *src.bounds,
                resolution=res_tuple,
            )

        # NoData 设置（分类栅格严防外部补零变伪地类）
        if nodata is not None:
            dst_nodata = nodata
        elif src_nodata is not None:
            dst_nodata = src_nodata
        elif is_categorical:
            dst_nodata = _pick_safe_categorical_nodata(src_dtype, src_unique_vals)
        else:
            dst_nodata = float("nan") if "float" in src_dtype.lower() else -9999.0

        dst_profile = src.profile.copy()
        dst_profile.update(
            driver="GTiff",
            crs=dst_crs,
            transform=dst_transform,
            width=int(dst_width),
            height=int(dst_height),
            nodata=dst_nodata,
            compress="LZW",
        )
        dst_p.parent.mkdir(parents=True, exist_ok=True)
        dst_bands: list[Any] = []
        with rasterio.open(dst_p, "w", **dst_profile) as dst:
            for b_idx in range(1, src.count + 1):
                src_band = band1 if b_idx == 1 else src.read(b_idx)
                fill_val = dst_nodata if dst_nodata is not None else 0
                dst_arr = np.full((dst_height, dst_width), fill_val, dtype=src_band.dtype)
                reproject(
                    source=src_band,
                    destination=dst_arr,
                    src_transform=src.transform,
                    src_crs=src_crs,
                    src_nodata=src_nodata,
                    dst_transform=dst_transform,
                    dst_crs=dst_crs,
                    dst_nodata=dst_nodata,
                    resampling=resamp_enum,
                )
                dst.write(dst_arr, b_idx)
                if b_idx == 1:
                    dst_bands.append(dst_arr)

        out_arr = dst_bands[0]
        out_v_mask = _valid_mask(out_arr, dst_nodata)
        valid_count = int(out_v_mask.sum())
        out_dx = abs(float(dst_transform.a))
        out_dy = abs(float(dst_transform.e))

    # 3) 内建物理不变量校验
    invariants: list[InvariantCheck] = []
    if is_categorical:
        invariants.append(
            InvariantCheck(
                name="categorical_resampling_lock",
                passed=True,
                severity="blocking",
                blocking_code="CATEGORICAL_VALUE_CORRUPTION",
                claimed=method_str.upper(),
                measured=method_str.upper(),
                detail=f"分类栅格已锁定安全重采样 {method_str.upper()}",
            )
        )
        out_valid = out_arr[out_v_mask]
        out_unique_vals = {float(v) for v in np.unique(out_valid)} if out_valid.size > 0 else set()
        spurious = sorted(out_unique_vals - src_unique_vals)
        invariants.append(
            InvariantCheck(
                name="zero_spurious_categories",
                passed=len(spurious) == 0,
                severity="blocking",
                blocking_code="CATEGORICAL_VALUE_CORRUPTION",
                claimed=sorted(out_unique_vals)[:32],
                measured=sorted(src_unique_vals)[:32],
                detail=(
                    "输出类别集合为输入合法子集（0 伪编码）"
                    if not spurious
                    else f"输出出现输入不存在的伪地类编码: {spurious[:16]}"
                ),
            )
        )
    else:
        out_unique_vals = set()

    if snap_applied and eff_snap_origin is not None:
        rx_phase = _phase_residual(float(dst_transform.c) - float(eff_snap_origin[0]), out_dx)
        ry_phase = _phase_residual(float(dst_transform.f) - float(eff_snap_origin[1]), out_dy)
        max_phase = max(rx_phase, ry_phase)
        invariants.append(
            InvariantCheck(
                name="grid_origin_aligned",
                passed=max_phase <= 0.01,
                severity="blocking",
                blocking_code="CONSERVATION_OR_AREA_VIOLATION",
                claimed=0.0,
                measured=round(max_phase, 6),
                tol=0.01,
                detail=f"格网原点相位残差 x={rx_phase:.6f}px, y={ry_phase:.6f}px",
            )
        )

    if res_tuple is not None and not dst_crs.is_geographic:
        rel_x = abs(out_dx - res_tuple[0]) / max(res_tuple[0], 1e-9)
        rel_y = abs(out_dy - res_tuple[1]) / max(res_tuple[1], 1e-9)
        max_res_err = max(rel_x, rel_y)
        invariants.append(
            InvariantCheck(
                name="physical_cell_size_consistent",
                passed=max_res_err <= 0.01,
                severity="blocking",
                blocking_code="CONSERVATION_OR_AREA_VIOLATION",
                claimed=list(res_tuple),
                measured=[round(out_dx, 6), round(out_dy, 6)],
                tol=0.01,
                detail=f"输出物理像元边长相对误差 {max_res_err * 100:.4f}%",
            )
        )

    invariants.append(
        InvariantCheck(
            name="valid_pixel_nonempty",
            passed=valid_count > 0,
            severity="blocking",
            blocking_code="CONSERVATION_OR_AREA_VIOLATION",
            claimed=">0",
            measured=valid_count,
            detail=f"有效非 NoData 像元数 = {valid_count}",
        )
    )

    # 4) 可选双引擎交叉校验（gdalwarp CLI 或 pyproj 独立反查）
    cc = CrossCheckReport(enabled=bool(cross_check))
    if cross_check and valid_count > 0:
        cc.primary_engine = "fast_geo"
        gdalwarp_exe = shutil.which("gdalwarp")
        if gdalwarp_exe:
            cc.secondary_engine = "gdal_cli"
            cc.metric_name = "valid_pixel_ratio_diff"
            cc.tolerance = 0.005
            with tempfile.TemporaryDirectory() as td:
                tmp_out = Path(td) / "cc_warp.tif"
                minx = float(dst_transform.c)
                maxy = float(dst_transform.f)
                maxx = minx + dst_width * out_dx
                miny = maxy - dst_height * out_dy
                cmd = [
                    gdalwarp_exe,
                    "-q",
                    "-overwrite",
                    "-t_srs",
                    dst_crs.to_wkt(),
                    "-te",
                    str(minx),
                    str(miny),
                    str(maxx),
                    str(maxy),
                    "-ts",
                    str(dst_width),
                    str(dst_height),
                    "-r",
                    method_str,
                ]
                if dst_nodata is not None and math.isfinite(float(dst_nodata)):
                    cmd.extend(["-dstnodata", str(dst_nodata)])
                cmd.extend([str(src_p), str(tmp_out)])
                try:
                    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
                    if proc.returncode == 0 and tmp_out.is_file():
                        with rasterio.open(tmp_out) as cc_ds:
                            cc_arr = cc_ds.read(1)
                            cc_valid = int(_valid_mask(cc_arr, cc_ds.nodata).sum())
                        rel_diff = abs(valid_count - cc_valid) / max(valid_count, cc_valid, 1)
                        cc.primary_value = valid_count
                        cc.secondary_value = cc_valid
                        cc.max_rel_diff = round(float(rel_diff), 6)
                        cc.passed = rel_diff <= cc.tolerance
                        cc.detail = f"rasterio valid={valid_count} vs gdalwarp valid={cc_valid} (rel_diff={rel_diff:.6f})"
                    else:
                        cc.skipped_reason = f"gdalwarp_exit_{proc.returncode}"
                except Exception as exc:
                    cc.skipped_reason = f"gdalwarp_error:{exc}"
        else:
            # 无 gdalwarp 时使用 pyproj 独立坐标反查验证抽样点一致性
            try:
                from pyproj import Transformer

                cc.secondary_engine = "scipy_pure"
                cc.metric_name = "sample_point_agreement"
                cc.tolerance = 0.02
                tf_inv = Transformer.from_crs(dst_crs, src_crs, always_xy=True)
                ys_idx, xs_idx = np.where(out_v_mask)
                step = max(1, len(ys_idx) // 128)
                s_rows, s_cols = ys_idx[::step][:128], xs_idx[::step][:128]
                d_xs = float(dst_transform.c) + (s_cols + 0.5) * float(dst_transform.a)
                d_ys = float(dst_transform.f) + (s_rows + 0.5) * float(dst_transform.e)
                sx, sy = tf_inv.transform(d_xs, d_ys)
                with rasterio.open(src_p) as src2:
                    inv_src_tf = ~src2.transform
                    sx_a, sy_a = np.asarray(sx, dtype=np.float64), np.asarray(sy, dtype=np.float64)
                    s_cols_f = inv_src_tf.a * sx_a + inv_src_tf.b * sy_a + inv_src_tf.c
                    s_rows_f = inv_src_tf.d * sx_a + inv_src_tf.e * sy_a + inv_src_tf.f
                    sc_i = np.floor(s_cols_f).astype(int)
                    sr_i = np.floor(s_rows_f).astype(int)
                    in_b = (sr_i >= 0) & (sr_i < src2.height) & (sc_i >= 0) & (sc_i < src2.width)
                    if in_b.any():
                        src_ref_vals = band1[sr_i[in_b], sc_i[in_b]].astype(float)
                        dst_chk_vals = out_arr[s_rows[in_b], s_cols[in_b]].astype(float)
                        if is_categorical:
                            match_rate = float(np.mean(src_ref_vals == dst_chk_vals))
                            cc.primary_value = round(match_rate, 6)
                            cc.secondary_value = 1.0
                            cc.max_rel_diff = round(1.0 - match_rate, 6)
                            cc.passed = match_rate >= 0.90
                        else:
                            denom = max(float(np.nanstd(src_ref_vals)), float(np.nanmean(np.abs(src_ref_vals))), 1.0)
                            rel_mae = float(np.nanmean(np.abs(src_ref_vals - dst_chk_vals))) / denom
                            cc.primary_value = round(float(np.nanmean(dst_chk_vals)), 6)
                            cc.secondary_value = round(float(np.nanmean(src_ref_vals)), 6)
                            cc.max_rel_diff = round(rel_mae, 6)
                            cc.passed = rel_mae <= 0.10
                    else:
                        cc.skipped_reason = "no_overlapping_sample_points"
            except Exception as exc:
                cc.skipped_reason = f"cross_check_error:{exc}"

    dst_epsg = None
    try:
        dst_epsg = dst_crs.to_epsg()
    except Exception:
        dst_epsg = None
    cell_m = round(0.5 * (out_dx + out_dy), 4) if not dst_crs.is_geographic else None

    return PrimitiveResult(
        ok=True,
        primitive_id="c4.align_and_resample_raster",
        family="C4",
        engine_used="fast_geo",
        cross_check=cc,
        outputs={"dst_raster": normalize_output_path(dst_p, ws)},
        diagnostics={
            "data_nature": eff_nature,
            "forensics_nature": forensics_nature,
            "resampling_method": method_str.upper(),
            "dst_crs": f"EPSG:{dst_epsg}" if dst_epsg else str(dst_crs),
            "dst_shape": [int(dst_height), int(dst_width)],
            "dst_cell_size": [round(out_dx, 6), round(out_dy, 6)],
            "dst_origin": [float(dst_transform.c), float(dst_transform.f)],
            "snap_grid_applied": snap_applied,
            "valid_pixel_count": valid_count,
            "src_unique_values": sorted(src_unique_vals)[:64] if is_categorical else None,
            "dst_unique_values": sorted(out_unique_vals)[:64] if is_categorical else None,
        },
        invariants_checked=invariants,
        provenance_ops=[
            {
                "op": "align_and_resample_raster",
                "src_path": str(src_p),
                "dst_path": normalize_output_path(dst_p, ws),
                "target_crs": f"EPSG:{dst_epsg}" if dst_epsg else str(dst_crs),
                "resampling_method": method_str.upper(),
                "resample_cell_m": cell_m,
                "snap_grid_applied": snap_applied,
                "domain_facts": {
                    "resampling_method": method_str.upper(),
                    "snap_grid_applied": snap_applied,
                    **({"resample_cell_m": cell_m} if cell_m is not None else {}),
                },
            }
        ],
    )


# ===================================================================== (2) landuse_transition_matrix


@primitive_entry("c4.landuse_transition_matrix", "C4")
def landuse_transition_matrix(
    pre_raster: str | Path,
    post_raster: str | Path,
    out_csv: str | Path,
    *,
    auto_align: bool = True,
    aligned_post_raster: str | Path | None = None,
    class_labels: Mapping[int, str] | None = None,
    area_unit: Literal["km2", "ha", "m2"] = "km2",
    nodata_values: Sequence[float] = (),
    rel_tol: float = 0.005,
    out_pivot_csv: str | Path | None = None,
    cross_check: bool = False,
    workspace: str | Path | None = None,
) -> PrimitiveResult:
    """多期土地利用转移矩阵（自动近邻对齐 + 行列边际与总面积零误差审计）。"""
    try:
        import numpy as np
        import rasterio
    except ModuleNotFoundError as exc:
        return missing_dependency_result("c4.landuse_transition_matrix", "C4", [getattr(exc, "name", None) or "rasterio"])

    ws = resolve_workspace(workspace)
    pre_p = Path(pre_raster)
    post_p = Path(post_raster)
    out_csv_p = Path(out_csv)
    unit_div_map = {"m2": 1.0, "ha": 10_000.0, "km2": 1_000_000.0}
    if area_unit not in unit_div_map:
        return PrimitiveResult(
            ok=False,
            primitive_id="c4.landuse_transition_matrix",
            family="C4",
            engine_used="fast_geo",
            error={"type": "ValueError", "message": f"不支持的面积单位: {area_unit!r}"},
        )
    unit_div = unit_div_map[area_unit]

    if not pre_p.is_file() or not post_p.is_file():
        return PrimitiveResult(
            ok=False,
            primitive_id="c4.landuse_transition_matrix",
            family="C4",
            engine_used="fast_geo",
            error={"type": "FileNotFoundError", "message": f"输入栅格缺失: pre={pre_p}, post={post_p}"},
        )

    warnings: list[str] = []
    with rasterio.open(pre_p) as ds_pre, rasterio.open(post_p) as ds_post:
        crs_same = ds_pre.crs == ds_post.crs
        shape_same = (ds_pre.width == ds_post.width) and (ds_pre.height == ds_post.height)
        pre_dx, pre_dy = abs(float(ds_pre.transform.a)), abs(float(ds_pre.transform.e))
        post_dx, post_dy = abs(float(ds_post.transform.a)), abs(float(ds_post.transform.e))
        res_same = (
            abs(pre_dx - post_dx) / max(pre_dx, 1e-12) <= 0.001
            and abs(pre_dy - post_dy) / max(pre_dy, 1e-12) <= 0.001
        )
        origin_same = (
            abs(float(ds_pre.transform.c) - float(ds_post.transform.c)) <= 0.01 * max(pre_dx, 1e-12)
            and abs(float(ds_pre.transform.f) - float(ds_post.transform.f)) <= 0.01 * max(pre_dy, 1e-12)
        )
        grids_aligned = bool(crs_same and shape_same and res_same and origin_same)

    tmp_dir_ctx = None
    eff_post_p = post_p
    aligned_applied = False
    if not grids_aligned:
        if not auto_align:
            inv = InvariantCheck(
                name="grid_alignment_precondition",
                passed=False,
                severity="blocking",
                blocking_code="CONSERVATION_OR_AREA_VIOLATION",
                detail=(
                    f"两期栅格格网未对齐（crs_same={crs_same}, shape_same={shape_same}, "
                    f"res_same={res_same}, origin_same={origin_same}），且 auto_align=False，禁止直接叠加。"
                ),
            )
            return PrimitiveResult(
                ok=False,
                primitive_id="c4.landuse_transition_matrix",
                family="C4",
                engine_used="fast_geo",
                invariants_checked=[inv],
                error={"type": "GridMisalignmentError", "message": inv.detail},
            )
        if aligned_post_raster is not None:
            eff_post_p = Path(aligned_post_raster)
        else:
            tmp_dir_ctx = tempfile.TemporaryDirectory()
            eff_post_p = Path(tmp_dir_ctx.name) / "post_aligned.tif"
        align_res = align_and_resample_raster(
            post_p,
            eff_post_p,
            reference_raster=pre_p,
            resampling="nearest",
            data_nature="categorical",
            workspace=workspace,
        )
        if not align_res.ok:
            if tmp_dir_ctx is not None:
                tmp_dir_ctx.cleanup()
            return PrimitiveResult(
                ok=False,
                primitive_id="c4.landuse_transition_matrix",
                family="C4",
                engine_used="fast_geo",
                invariants_checked=align_res.invariants_checked,
                error=align_res.error,
            )
        aligned_applied = True

    try:
        with rasterio.open(pre_p) as ds_pre, rasterio.open(eff_post_p) as ds_post:
            pre_arr = ds_pre.read(1)
            post_arr = ds_post.read(1)
            pre_crs = ds_pre.crs
            pre_tf = ds_pre.transform
            height, width = pre_arr.shape
            pre_valid = _valid_mask(pre_arr, ds_pre.nodata, nodata_values)
            post_valid = _valid_mask(post_arr, ds_post.nodata, nodata_values)
            common_valid = pre_valid & post_valid

            try:
                if pre_crs is not None and pre_crs.to_epsg() == 3857:
                    warnings.append("源栅格为 EPSG:3857（存在面积变形），已自动采用 GRS80 椭球逐行像元面积核算。")
            except Exception:
                pass

            row_areas_m2, used_geodesic = _row_pixel_areas_m2(pre_crs, pre_tf, width, height)
            pre_valid_cnt = int(pre_valid.sum())
            post_valid_cnt = int(post_valid.sum())
            common_cnt = int(common_valid.sum())

            if common_cnt == 0:
                return PrimitiveResult(
                    ok=False,
                    primitive_id="c4.landuse_transition_matrix",
                    family="C4",
                    engine_used="fast_geo",
                    invariants_checked=[
                        InvariantCheck(
                            name="common_valid_nonempty",
                            passed=False,
                            severity="blocking",
                            blocking_code="CONSERVATION_OR_AREA_VIOLATION",
                            detail="两期栅格无公共有效非 NoData 像元。",
                        )
                    ],
                    error={"type": "EmptyOverlapError", "message": "两期栅格无公共有效像元"},
                )

            rows_idx, _cols_idx = np.where(common_valid)
            pre_v = np.rint(pre_arr[common_valid]).astype(np.int64)
            post_v = np.rint(post_arr[common_valid]).astype(np.int64)
            px_area_unit = row_areas_m2[rows_idx] / unit_div

            classes = sorted({int(c) for c in np.unique(pre_v)} | {int(c) for c in np.unique(post_v)})
            k = len(classes)
            cls_to_i = {c: i for i, c in enumerate(classes)}
            # 向量化映射至 [0..k-1]
            lut_keys = np.asarray(classes, dtype=np.int64)
            pre_i = np.searchsorted(lut_keys, pre_v)
            post_i = np.searchsorted(lut_keys, post_v)
            pair_code = pre_i * k + post_i

            # 主通道：np.unique 组合分组汇总
            u_codes, inv_idx, u_counts = np.unique(pair_code, return_inverse=True, return_counts=True)
            u_areas = np.zeros(len(u_codes), dtype=np.float64)
            np.add.at(u_areas, inv_idx, px_area_unit)

            count_mat = np.zeros((k, k), dtype=np.int64)
            area_mat = np.zeros((k, k), dtype=np.float64)
            for code_val, cnt_val, area_val in zip(u_codes, u_counts, u_areas):
                r_c, c_c = divmod(int(code_val), k)
                count_mat[r_c, c_c] = int(cnt_val)
                area_mat[r_c, c_c] = float(area_val)

            # 单期公共有效区独立面积（用于边际恒等校验）
            pre_single_area = np.bincount(pre_i, weights=px_area_unit, minlength=k)
            post_single_area = np.bincount(post_i, weights=px_area_unit, minlength=k)
            row_sums = area_mat.sum(axis=1)
            col_sums = area_mat.sum(axis=0)
            grand_total = float(area_mat.sum())
            pre_total = float(pre_single_area.sum())
            post_total = float(post_single_area.sum())

            # 写出标准长表 CSV
            out_csv_p.parent.mkdir(parents=True, exist_ok=True)
            area_col = f"area_{area_unit}"
            has_labels = bool(class_labels)
            header = ["from_class", "to_class", "pixel_count", area_col]
            if has_labels:
                header.extend(["from_name", "to_name"])
            with open(out_csv_p, "w", encoding="utf-8-sig", newline="") as fh:
                writer = csv.writer(fh)
                writer.writerow(header)
                for i_from, c_from in enumerate(classes):
                    for i_to, c_to in enumerate(classes):
                        cnt = int(count_mat[i_from, i_to])
                        if cnt == 0:
                            continue
                        row = [c_from, c_to, cnt, f"{area_mat[i_from, i_to]:.6f}"]
                        if has_labels:
                            row.extend([str(class_labels.get(c_from, c_from)), str(class_labels.get(c_to, c_to))])
                        writer.writerow(row)

            outputs: dict[str, str] = {"transition_csv": normalize_output_path(out_csv_p, ws)}
            if aligned_post_raster is not None and aligned_applied:
                outputs["aligned_post_raster"] = normalize_output_path(eff_post_p, ws)

            if out_pivot_csv is not None:
                piv_p = Path(out_pivot_csv)
                piv_p.parent.mkdir(parents=True, exist_ok=True)
                col_names = [
                    str(class_labels.get(c, c)) if has_labels else str(c)
                    for c in classes
                ]
                with open(piv_p, "w", encoding="utf-8-sig", newline="") as fh:
                    writer = csv.writer(fh)
                    writer.writerow(["from_class"] + col_names + ["total"])
                    for i_from, c_from in enumerate(classes):
                        r_label = str(class_labels.get(c_from, c_from)) if has_labels else str(c_from)
                        writer.writerow(
                            [r_label]
                            + [f"{area_mat[i_from, i_to]:.6f}" for i_to in range(k)]
                            + [f"{row_sums[i_from]:.6f}"]
                        )
                    writer.writerow(
                        ["total"]
                        + [f"{col_sums[i_to]:.6f}" for i_to in range(k)]
                        + [f"{grand_total:.6f}"]
                    )
                outputs["pivot_csv"] = normalize_output_path(piv_p, ws)

            # 边际与总量不变量校验
            row_errs = [
                abs(float(row_sums[i]) - float(pre_single_area[i])) / max(float(pre_single_area[i]), 1e-12)
                for i in range(k)
                if pre_single_area[i] > 0 or row_sums[i] > 0
            ]
            col_errs = [
                abs(float(col_sums[j]) - float(post_single_area[j])) / max(float(post_single_area[j]), 1e-12)
                for j in range(k)
                if post_single_area[j] > 0 or col_sums[j] > 0
            ]
            max_row_err = max(row_errs) if row_errs else 0.0
            max_col_err = max(col_errs) if col_errs else 0.0
            grand_err = max(
                abs(grand_total - pre_total) / max(pre_total, 1e-12),
                abs(grand_total - post_total) / max(post_total, 1e-12),
            )
            overlap_ratio = common_cnt / max(min(pre_valid_cnt, post_valid_cnt), 1)
            invariants = [
                InvariantCheck(
                    name="row_marginal_conserved",
                    passed=max_row_err <= rel_tol,
                    severity="blocking",
                    blocking_code="CONSERVATION_OR_AREA_VIOLATION",
                    claimed=0.0,
                    measured=round(max_row_err, 9),
                    tol=rel_tol,
                    detail=f"行边际最大相对误差 {max_row_err:.2e} <= {rel_tol}",
                ),
                InvariantCheck(
                    name="col_marginal_conserved",
                    passed=max_col_err <= rel_tol,
                    severity="blocking",
                    blocking_code="CONSERVATION_OR_AREA_VIOLATION",
                    claimed=0.0,
                    measured=round(max_col_err, 9),
                    tol=rel_tol,
                    detail=f"列边际最大相对误差 {max_col_err:.2e} <= {rel_tol}",
                ),
                InvariantCheck(
                    name="grand_total_conserved",
                    passed=grand_err <= 1e-6,
                    severity="blocking",
                    blocking_code="CONSERVATION_OR_AREA_VIOLATION",
                    claimed=round(pre_total, 6),
                    measured=round(grand_total, 6),
                    tol=1e-6,
                    detail=f"转移总面积 {grand_total:.6f} {area_unit}，相对误差 {grand_err:.2e}",
                ),
                InvariantCheck(
                    name="overlap_coverage_reported",
                    passed=(1.0 - overlap_ratio) <= 0.02,
                    severity="advisory",
                    claimed=1.0,
                    measured=round(overlap_ratio, 6),
                    tol=0.02,
                    detail=f"公共有效像元占比 {overlap_ratio * 100:.2f}%（pre={pre_valid_cnt}, post={post_valid_cnt}, common={common_cnt}）",
                ),
            ]

            # 双引擎交叉验证：纯 numpy.bincount 独立通道复核主对角线与总面积
            cc = CrossCheckReport(enabled=bool(cross_check))
            if cross_check:
                cc.primary_engine = "fast_geo"
                cc.secondary_engine = "scipy_pure"
                cc.metric_name = "transition_diag_and_total_rel_diff"
                cc.tolerance = 0.005
                cc_mat = np.bincount(pair_code, weights=px_area_unit, minlength=k * k).reshape((k, k))
                diag_diff = float(np.max(np.abs(np.diag(area_mat) - np.diag(cc_mat))))
                tot_diff = abs(grand_total - float(cc_mat.sum()))
                max_rel = max(diag_diff, tot_diff) / max(grand_total, 1e-12)
                cc.primary_value = round(grand_total, 6)
                cc.secondary_value = round(float(cc_mat.sum()), 6)
                cc.max_rel_diff = round(max_rel, 12)
                cc.max_abs_diff = round(max(diag_diff, tot_diff), 12)
                cc.passed = max_rel <= cc.tolerance
                cc.detail = f"主对角与总量交叉复核最大相对误差 {max_rel:.2e}"

            return PrimitiveResult(
                ok=True,
                primitive_id="c4.landuse_transition_matrix",
                family="C4",
                engine_used="fast_geo",
                cross_check=cc,
                outputs=outputs,
                diagnostics={
                    "classes": classes,
                    "area_unit": area_unit,
                    "grand_total_area": round(grand_total, 6),
                    "pre_valid_pixels": pre_valid_cnt,
                    "post_valid_pixels": post_valid_cnt,
                    "common_valid_pixels": common_cnt,
                    "overlap_coverage_ratio": round(overlap_ratio, 6),
                    "auto_aligned": aligned_applied,
                    "used_geodesic_pixel_area": used_geodesic,
                    "max_row_marginal_rel_err": max_row_err,
                    "max_col_marginal_rel_err": max_col_err,
                    "matrix_area": {
                        f"{classes[i]}->{classes[j]}": round(float(area_mat[i, j]), 6)
                        for i in range(k)
                        for j in range(k)
                        if count_mat[i, j] > 0
                    },
                },
                invariants_checked=invariants,
                provenance_ops=[
                    {
                        "op": "transition_matrix",
                        "src_path": str(pre_p),
                        "dst_path": normalize_output_path(out_csv_p, ws),
                        "resampling_method": "NEAREST",
                        "snap_grid_applied": bool(aligned_applied or grids_aligned),
                        "domain_facts": {
                            "resampling_method": "NEAREST",
                            "snap_grid_applied": bool(aligned_applied or grids_aligned),
                        },
                    }
                ],
                warnings=warnings,
            )
    finally:
        if tmp_dir_ctx is not None:
            tmp_dir_ctx.cleanup()


# ===================================================================== (3) conserved_count_upscale


def _upscale_density_reproject(
    arr: Any,
    valid: Any,
    src_crs: Any,
    src_transform: Any,
    dst_crs: Any,
    dst_transform: Any,
    dst_width: int,
    dst_height: int,
    src_row_areas_m2: Any,
    dst_row_areas_m2: Any,
    target_resolution_m: float,
    nodata_out: float,
) -> tuple[Any, Any]:
    """面密度投影还原（含源外围零填充以彻底消除边界部分像元膨胀）。"""
    import numpy as np
    from rasterio.enums import Resampling
    from rasterio.transform import Affine
    from rasterio.warp import reproject

    h, w = arr.shape
    # 计算源像元近似米制尺寸，在外围补足 >= 2 个目标像元宽度的 0.0 缓冲圈，
    # 保证所有与有效区接触的目标像元均完全落在源阵列内，从而 GDAL average 自动按精确重叠面积加权且零边界膨胀。
    approx_src_m = math.sqrt(max(float(np.median(src_row_areas_m2)), 1e-6))
    pad_cells = max(4, min(64, int(math.ceil(2.5 * target_resolution_m / max(approx_src_m, 1e-3)))))

    rho_pad = np.zeros((h + 2 * pad_cells, w + 2 * pad_cells), dtype=np.float64)
    mask_pad = np.zeros((h + 2 * pad_cells, w + 2 * pad_cells), dtype=np.float64)

    rho_inner = np.zeros((h, w), dtype=np.float64)
    rho_inner[valid] = arr[valid] / np.broadcast_to(src_row_areas_m2[:, None], (h, w))[valid]
    rho_pad[pad_cells : pad_cells + h, pad_cells : pad_cells + w] = rho_inner
    mask_pad[pad_cells : pad_cells + h, pad_cells : pad_cells + w] = valid.astype(np.float64)

    pad_transform = Affine(
        src_transform.a,
        src_transform.b,
        float(src_transform.c) - pad_cells * float(src_transform.a),
        src_transform.d,
        src_transform.e,
        float(src_transform.f) - pad_cells * float(src_transform.e),
    )

    rho_dst = np.zeros((dst_height, dst_width), dtype=np.float64)
    mask_dst = np.zeros((dst_height, dst_width), dtype=np.float64)
    reproject(
        source=rho_pad,
        destination=rho_dst,
        src_transform=pad_transform,
        src_crs=src_crs,
        src_nodata=None,
        dst_transform=dst_transform,
        dst_crs=dst_crs,
        dst_nodata=None,
        resampling=Resampling.average,
    )
    reproject(
        source=mask_pad,
        destination=mask_dst,
        src_transform=pad_transform,
        src_crs=src_crs,
        src_nodata=None,
        dst_transform=dst_transform,
        dst_crs=dst_crs,
        dst_nodata=None,
        resampling=Resampling.average,
    )

    counts = np.maximum(0.0, rho_dst) * dst_row_areas_m2[:, None]
    out_valid = mask_dst > 1e-9
    out = np.where(out_valid, counts, float(nodata_out)).astype(np.float64)
    return out, out_valid


def _upscale_exact_subpixel_sum(
    arr: Any,
    valid: Any,
    src_crs: Any,
    src_transform: Any,
    dst_crs: Any,
    dst_transform: Any,
    dst_width: int,
    dst_height: int,
    nodata_out: float,
) -> tuple[Any, Any]:
    """精确子像元积分累加（独立于 GDAL warp 的第二引擎，总质量机器精度守恒）。"""
    import numpy as np
    from pyproj import Transformer

    ys_v, xs_v = np.where(valid)
    n_valid = int(ys_v.size)
    counts = np.zeros((dst_height, dst_width), dtype=np.float64)
    touched = np.zeros((dst_height, dst_width), dtype=bool)
    if n_valid == 0:
        return np.full((dst_height, dst_width), float(nodata_out), dtype=np.float64), touched

    # 根据有效像元数自适应选择子像元细分阶数 k×k（保证内存与速度可控）
    if n_valid <= 100_000:
        sub_k = 4
    elif n_valid <= 500_000:
        sub_k = 2
    else:
        sub_k = 1

    offsets = (np.arange(sub_k, dtype=np.float64) + 0.5) / float(sub_k)
    tf = Transformer.from_crs(src_crs, dst_crs, always_xy=True)
    inv_dst = ~dst_transform
    vals_v = arr[ys_v, xs_v].astype(np.float64) / float(sub_k * sub_k)

    # 分块处理防大数组内存峰值
    chunk_size = 200_000
    for start in range(0, n_valid, chunk_size):
        end = min(start + chunk_size, n_valid)
        yc = ys_v[start:end].astype(np.float64)
        xc = xs_v[start:end].astype(np.float64)
        vc = vals_v[start:end]
        for oy in offsets:
            sy = float(src_transform.f) + (yc + oy) * float(src_transform.e)
            for ox in offsets:
                sx = float(src_transform.c) + (xc + ox) * float(src_transform.a)
                dx_arr, dy_arr = tf.transform(sx, sy)
                dx_a, dy_a = np.asarray(dx_arr, dtype=np.float64), np.asarray(dy_arr, dtype=np.float64)
                dcol_f = inv_dst.a * dx_a + inv_dst.b * dy_a + inv_dst.c
                drow_f = inv_dst.d * dx_a + inv_dst.e * dy_a + inv_dst.f
                dcol = np.floor(dcol_f).astype(np.int64)
                drow = np.floor(drow_f).astype(np.int64)
                in_b = (drow >= 0) & (drow < dst_height) & (dcol >= 0) & (dcol < dst_width)
                if in_b.any():
                    np.add.at(counts, (drow[in_b], dcol[in_b]), vc[in_b])
                    touched[drow[in_b], dcol[in_b]] = True

    out = np.where(touched, np.maximum(0.0, counts), float(nodata_out)).astype(np.float64)
    return out, touched


@primitive_entry("c4.conserved_count_upscale", "C4")
def conserved_count_upscale(
    src_raster: str | Path,
    dst_raster: str | Path,
    *,
    target_crs: int | str,
    target_resolution_m: float,
    method: Literal["density_reproject", "exact_subpixel_sum"] = "density_reproject",
    zonal_polygons: str | Path | None = None,
    zonal_id_field: str | None = None,
    out_zonal_vector: str | Path | None = None,
    zonal_sum_field: str = "count_sum",
    zonal_density_field: str = "count_dens",
    nodata_out: float = -9999.0,
    conserve_tol: float = 0.005,
    cross_check: bool = False,
    workspace: str | Path | None = None,
) -> PrimitiveResult:
    """人口/事件计数栅格升尺度总量守恒（消灭 BILINEAR/NEAREST 导致的 100× 缩水或膨胀）。"""
    try:
        import numpy as np
        import rasterio
        from rasterio.crs import CRS
        from rasterio.transform import Affine
        from rasterio.warp import transform_bounds
    except ModuleNotFoundError as exc:
        return missing_dependency_result("c4.conserved_count_upscale", "C4", [getattr(exc, "name", None) or "rasterio"])

    ws = resolve_workspace(workspace)
    src_p = Path(src_raster)
    dst_p = Path(dst_raster)
    res_m = float(target_resolution_m)
    if res_m <= 0:
        return PrimitiveResult(
            ok=False,
            primitive_id="c4.conserved_count_upscale",
            family="C4",
            engine_used="fast_geo",
            error={"type": "ValueError", "message": f"target_resolution_m 必须 > 0，收到 {target_resolution_m}"},
        )
    if not src_p.is_file():
        return PrimitiveResult(
            ok=False,
            primitive_id="c4.conserved_count_upscale",
            family="C4",
            engine_used="fast_geo",
            error={"type": "FileNotFoundError", "message": f"源栅格不存在: {src_p}"},
        )

    dst_crs = CRS.from_epsg(int(target_crs)) if isinstance(target_crs, int) else CRS.from_user_input(target_crs)
    if dst_crs.is_geographic:
        return PrimitiveResult(
            ok=False,
            primitive_id="c4.conserved_count_upscale",
            family="C4",
            engine_used="fast_geo",
            invariants_checked=[
                InvariantCheck(
                    name="target_cell_size_metric",
                    passed=False,
                    severity="blocking",
                    blocking_code="CONSERVATION_OR_AREA_VIOLATION",
                    detail=f"target_crs={target_crs} 为地理坐标系（度），计数守恒升尺度必须使用米制等积/投影坐标系。",
                )
            ],
            error={"type": "InvalidTargetCRS", "message": f"target_crs 不能为地理坐标系: {target_crs}"},
        )

    with rasterio.open(src_p) as src:
        src_crs = src.crs
        if src_crs is None:
            return PrimitiveResult(
                ok=False,
                primitive_id="c4.conserved_count_upscale",
                family="C4",
                engine_used="fast_geo",
                error={"type": "MissingCRS", "message": f"源栅格缺少 CRS: {src_p}"},
            )
        raw_arr = src.read(1).astype(np.float64)
        base_valid = _valid_mask(raw_arr, src.nodata)
        neg_count = int((base_valid & (raw_arr < 0.0)).sum())
        valid = base_valid & (raw_arr >= 0.0)
        src_total = float(raw_arr[valid].sum())
        src_row_areas, _ = _row_pixel_areas_m2(src_crs, src.transform, src.width, src.height)

        minx, miny, maxx, maxy = transform_bounds(src_crs, dst_crs, *src.bounds, densify_pts=32)
        # 外扩 1 格防任何边界有效像元被网格截断
        minx = math.floor(minx / res_m) * res_m - res_m
        miny = math.floor(miny / res_m) * res_m - res_m
        maxx = math.ceil(maxx / res_m) * res_m + res_m
        maxy = math.ceil(maxy / res_m) * res_m + res_m
        dst_width = max(1, int(round((maxx - minx) / res_m)))
        dst_height = max(1, int(round((maxy - miny) / res_m)))
        dst_transform = Affine(res_m, 0.0, minx, 0.0, -res_m, maxy)
        dst_row_areas, _ = _row_pixel_areas_m2(dst_crs, dst_transform, dst_width, dst_height)

        if method == "exact_subpixel_sum":
            out_arr, out_valid = _upscale_exact_subpixel_sum(
                raw_arr, valid, src_crs, src.transform, dst_crs, dst_transform, dst_width, dst_height, nodata_out
            )
            primary_engine = "scipy_pure"
        else:
            out_arr, out_valid = _upscale_density_reproject(
                raw_arr,
                valid,
                src_crs,
                src.transform,
                dst_crs,
                dst_transform,
                dst_width,
                dst_height,
                src_row_areas,
                dst_row_areas,
                res_m,
                nodata_out,
            )
            primary_engine = "fast_geo"

        # 落盘 float32 GeoTIFF（若数值超大则保持 float64）
        out_dtype = "float64" if src_total > 1e12 else "float32"
        dst_p.parent.mkdir(parents=True, exist_ok=True)
        with rasterio.open(
            dst_p,
            "w",
            driver="GTiff",
            height=dst_height,
            width=dst_width,
            count=1,
            dtype=out_dtype,
            crs=dst_crs,
            transform=dst_transform,
            nodata=float(nodata_out),
            compress="LZW",
        ) as dst:
            dst.write(out_arr.astype(out_dtype), 1)

        # 双引擎交叉验证
        cc = CrossCheckReport(enabled=bool(cross_check))
        if cross_check:
            cc.primary_engine = primary_engine
            cc.metric_name = "total_count_and_spatial_conserved"
            cc.tolerance = conserve_tol
            if method == "density_reproject":
                cc.secondary_engine = "scipy_pure"
                alt_arr, alt_valid = _upscale_exact_subpixel_sum(
                    raw_arr, valid, src_crs, src.transform, dst_crs, dst_transform, dst_width, dst_height, nodata_out
                )
            else:
                cc.secondary_engine = "fast_geo"
                alt_arr, alt_valid = _upscale_density_reproject(
                    raw_arr,
                    valid,
                    src_crs,
                    src.transform,
                    dst_crs,
                    dst_transform,
                    dst_width,
                    dst_height,
                    src_row_areas,
                    dst_row_areas,
                    res_m,
                    nodata_out,
                )
            p_tot = float(out_arr[out_valid].sum())
            s_tot = float(alt_arr[alt_valid].sum())
            rel_tot = abs(p_tot - s_tot) / max(src_total, 1e-9)
            cc.primary_value = round(p_tot, 4)
            cc.secondary_value = round(s_tot, 4)
            cc.max_rel_diff = round(rel_tot, 6)
            cc.max_abs_diff = round(abs(p_tot - s_tot), 4)
            cc.passed = rel_tot <= cc.tolerance
            cc.detail = f"{cc.primary_engine}={p_tot:,.2f} vs {cc.secondary_engine}={s_tot:,.2f} (rel_diff={rel_tot*100:.4f}%)"

    dst_valid_vals = out_arr[out_valid]
    dst_total = float(dst_valid_vals.sum()) if dst_valid_vals.size > 0 else 0.0
    dst_min = float(dst_valid_vals.min()) if dst_valid_vals.size > 0 else 0.0
    mass_rel_err = abs(dst_total - src_total) / max(src_total, 1e-9)
    out_dx, out_dy = abs(float(dst_transform.a)), abs(float(dst_transform.e))
    cell_rel_err = max(abs(out_dx - res_m), abs(out_dy - res_m)) / res_m

    invariants: list[InvariantCheck] = [
        InvariantCheck(
            name="mass_conservation_raster",
            passed=mass_rel_err <= conserve_tol,
            severity="blocking",
            blocking_code="CONSERVATION_OR_AREA_VIOLATION",
            claimed=round(src_total, 4),
            measured=round(dst_total, 4),
            tol=conserve_tol,
            detail=f"升尺度前后总量 {src_total:,.2f} -> {dst_total:,.2f}（相对误差 {mass_rel_err*100:.4f}% <= {conserve_tol*100:.2f}%）",
        ),
        InvariantCheck(
            name="non_negative_counts",
            passed=bool(dst_min >= -1e-9 and np.all(np.isfinite(dst_valid_vals))),
            severity="blocking",
            blocking_code="CONSERVATION_OR_AREA_VIOLATION",
            claimed=">=0",
            measured=round(dst_min, 6),
            detail=f"有效像元最小值={dst_min:.6f}（已过滤源负值像元 {neg_count} 个）",
        ),
        InvariantCheck(
            name="target_cell_size_metric",
            passed=cell_rel_err <= 0.01,
            severity="blocking",
            blocking_code="CONSERVATION_OR_AREA_VIOLATION",
            claimed=res_m,
            measured=round(0.5 * (out_dx + out_dy), 4),
            tol=0.01,
            detail=f"目标米制像元 {out_dx:.2f}m×{out_dy:.2f}m",
        ),
    ]

    outputs: dict[str, str] = {"dst_raster": normalize_output_path(dst_p, ws)}
    zonal_diag: dict[str, Any] | None = None

    # 可选行政区面积加权精确汇总（4× 子像元光栅化，保证相邻多边形边界零重复/零丢失）
    if zonal_polygons is not None:
        try:
            import geopandas as gpd
            from pyproj import Geod
            from rasterio.features import rasterize
        except ModuleNotFoundError as exc:
            return missing_dependency_result("c4.conserved_count_upscale", "C4", [getattr(exc, "name", None) or "geopandas"])

        z_p = Path(zonal_polygons)
        gdf = gpd.read_file(z_p)
        gdf_proj = gdf.to_crs(dst_crs)
        gdf_4326 = gdf_proj.to_crs(4326)
        geod = Geod(ellps="GRS80")

        # 4× 子像元划分以获得高精度部分像元面积加权汇总
        sub = 4 if (dst_width * dst_height) <= 400_000 else 2
        sub_h, sub_w = dst_height * sub, dst_width * sub
        sub_tf = Affine(
            dst_transform.a / sub,
            0.0,
            dst_transform.c,
            0.0,
            dst_transform.e / sub,
            dst_transform.f,
        )
        shapes = [
            (geom, idx + 1)
            for idx, geom in enumerate(gdf_proj.geometry)
            if geom is not None and not geom.is_empty
        ]
        zone_id_grid = rasterize(
            shapes,
            out_shape=(sub_h, sub_w),
            transform=sub_tf,
            fill=0,
            dtype="int32",
            all_touched=False,
        )
        # 每个目标像元值等分为 sub*sub 份
        valid_counts = np.where(out_valid, out_arr, 0.0) / float(sub * sub)
        sub_counts = np.repeat(np.repeat(valid_counts, sub, axis=0), sub, axis=1)

        n_zones = len(gdf_proj)
        zone_sums = np.bincount(zone_id_grid.ravel(), weights=sub_counts.ravel(), minlength=n_zones + 1)[1:]
        covered_mask = zone_id_grid > 0
        raster_in_zones_total = float(sub_counts[covered_mask].sum())

        areas_km2: list[float] = []
        densities: list[float] = []
        for idx, geom4326 in enumerate(gdf_4326.geometry):
            if geom4326 is None or geom4326.is_empty:
                a_km2 = 0.0
            else:
                a_m2, _ = geod.geometry_area_perimeter(geom4326)
                a_km2 = abs(float(a_m2)) / 1_000_000.0
            areas_km2.append(round(a_km2, 6))
            densities.append(round(float(zone_sums[idx]) / a_km2, 6) if a_km2 > 0 else 0.0)

        gdf_proj[zonal_sum_field] = [round(float(v), 4) for v in zone_sums]
        gdf_proj["area_km2"] = areas_km2
        gdf_proj[zonal_density_field] = densities

        if out_zonal_vector is not None:
            oz_p = Path(out_zonal_vector)
            oz_p.parent.mkdir(parents=True, exist_ok=True)
            gdf_proj.to_file(oz_p)
            outputs["zonal_vector"] = normalize_output_path(oz_p, ws)

        zonal_total = float(zone_sums.sum())
        zonal_ref = raster_in_zones_total if raster_in_zones_total > 0 else dst_total
        zonal_rel_err = abs(zonal_total - zonal_ref) / max(zonal_ref, 1e-9)
        invariants.append(
            InvariantCheck(
                name="zonal_sum_conserved",
                passed=zonal_rel_err <= 0.01,
                severity="blocking",
                blocking_code="CONSERVATION_OR_AREA_VIOLATION",
                claimed=round(zonal_ref, 4),
                measured=round(zonal_total, 4),
                tol=0.01,
                detail=f"行政区汇总总量 {zonal_total:,.2f} vs 研究区栅格总量 {zonal_ref:,.2f}（误差 {zonal_rel_err*100:.4f}%）",
            )
        )
        zonal_diag = {
            "zone_count": n_zones,
            "zonal_sum_total": round(zonal_total, 4),
            "raster_inside_zones_total": round(raster_in_zones_total, 4),
            "zonal_rel_err": round(zonal_rel_err, 6),
            "zonal_id_field": zonal_id_field,
        }

    dst_epsg = None
    try:
        dst_epsg = dst_crs.to_epsg()
    except Exception:
        dst_epsg = None
    crs_str = f"EPSG:{dst_epsg}" if dst_epsg else str(dst_crs)
    prov_method = "density_reproject_multiply" if method == "density_reproject" else "exact_subpixel_sum"

    return PrimitiveResult(
        ok=True,
        primitive_id="c4.conserved_count_upscale",
        family="C4",
        engine_used=primary_engine,
        cross_check=cc,
        outputs=outputs,
        diagnostics={
            "method": method,
            "target_crs": crs_str,
            "target_resolution_m": res_m,
            "src_total_count": round(src_total, 4),
            "dst_total_count": round(dst_total, 4),
            "mass_conservation_rel_err": round(mass_rel_err, 6),
            "dst_shape": [dst_height, dst_width],
            "negative_src_pixels_ignored": neg_count,
            "zonal": zonal_diag,
        },
        invariants_checked=invariants,
        provenance_ops=[
            {
                "op": "conserved_count_upscale",
                "src_path": str(src_p),
                "dst_path": normalize_output_path(dst_p, ws),
                "area_crs": crs_str,
                "target_crs": crs_str,
                "resampling_method": prov_method,
                "resample_cell_m": res_m,
                "snap_grid_applied": False,
                "domain_facts": {
                    "resampling_method": prov_method,
                    "resample_cell_m": res_m,
                    "snap_grid_applied": False,
                },
            }
        ],
    )


__all__ = [
    "align_and_resample_raster",
    "conserved_count_upscale",
    "landuse_transition_matrix",
]
