# -*- coding: utf-8 -*-
"""模块 C6：多源异构专业格式接入原语（Stage 8a / DAIR-581）。

包含 3 个通用确定性原语（零题面硬编码、顶层零第三方强依赖）：
1. ``normalize_netcdf_cf``：NetCDF 经度 0..360° 滚回 [-180,180] + 倒置纬度北上南下对齐 + 5 点地理回查守恒；
2. ``read_gdb_with_domains``：FileGDB Coded Value Domain 免 ArcPy 自动解码（GDB_Items XML / ogrinfo -json / pro osgeo）并保留原码；
3. ``ingest_cad_dxf``：CAD DXF 嵌套 Block 递归展开 + 多段线闭合构面 + 控制点 2D 仿射/相似配准与 RMSE 校验。
"""

from __future__ import annotations

import csv
import json
import math
import shutil
import subprocess
import tempfile
import xml.etree.ElementTree as ET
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


# ===================================================================== (1) normalize_netcdf_cf


def _find_cf_coord(ds_coords: Mapping[str, Any], dims: Sequence[str], kind: Literal["lon", "lat", "time"]) -> str | None:
    """按 CF-Conventions 属性（standard_name / axis / units）及常见命名识别经度/纬度/时间坐标。"""
    std_targets = {
        "lon": {"longitude", "grid_longitude"},
        "lat": {"latitude", "grid_latitude"},
        "time": {"time"},
    }[kind]
    axis_target = {"lon": "x", "lat": "y", "time": "t"}[kind]
    unit_hints = {
        "lon": ("degrees_east", "degree_east", "degrees_e"),
        "lat": ("degrees_north", "degree_north", "degrees_n"),
        "time": ("since",),
    }[kind]
    name_candidates = {
        "lon": ("lon", "longitude", "x", "lons", "long"),
        "lat": ("lat", "latitude", "y", "lats"),
        "time": ("time", "t", "date", "valid_time"),
    }[kind]

    search_names = list(dims) + [k for k in ds_coords.keys() if k not in dims]
    for name in search_names:
        obj = ds_coords.get(name)
        attrs = getattr(obj, "attrs", None) or {}
        std = str(attrs.get("standard_name") or "").strip().lower()
        axis = str(attrs.get("axis") or "").strip().lower()
        units = str(attrs.get("units") or "").strip().lower()
        if std in std_targets or axis == axis_target:
            return str(name)
        if any(h in units for h in unit_hints):
            return str(name)
    for name in search_names:
        if str(name).strip().lower() in name_candidates:
            return str(name)
    return None


def _aggregate_time_axis(arr: Any, time_axis: int, time_agg: str, time_index: int | str | None) -> Any:
    import numpy as np

    if time_agg == "first":
        return np.take(arr, 0, axis=time_axis)
    if time_agg == "last":
        return np.take(arr, -1, axis=time_axis)
    if time_agg == "index":
        idx = int(time_index) if time_index is not None else 0
        return np.take(arr, idx, axis=time_axis)
    if time_agg == "sum":
        return np.nansum(arr, axis=time_axis)
    if time_agg == "min":
        return np.nanmin(arr, axis=time_axis)
    if time_agg == "max":
        return np.nanmax(arr, axis=time_axis)
    return np.nanmean(arr, axis=time_axis)


@primitive_entry("c6.normalize_netcdf_cf", "C6")
def normalize_netcdf_cf(
    nc_path: str | Path,
    out_raster: str | Path,
    *,
    variable: str | None = None,
    time_agg: Literal["mean", "sum", "min", "max", "first", "last", "index"] = "mean",
    time_index: int | str | None = None,
    target_crs: int | str | None = None,
    clip_geom: str | Path | None = None,
    roll_lon_to_180: Literal["auto", "always", "never"] = "auto",
    fix_inverted_lat: Literal["auto", "always", "never"] = "auto",
    cross_check: bool = False,
    workspace: str | Path | None = None,
) -> PrimitiveResult:
    """NetCDF 经度 0..360° 滚回 [-180,180] + 倒置纬度北上对齐 + 5 点地理回查守恒。"""
    try:
        import numpy as np
        import rasterio
        from rasterio.crs import CRS
        from rasterio.transform import Affine
    except ModuleNotFoundError as exc:
        return missing_dependency_result("c6.normalize_netcdf_cf", "C6", [getattr(exc, "name", None) or "rasterio"])

    ws = resolve_workspace(workspace)
    nc_p = Path(nc_path)
    out_p = Path(out_raster)
    if not nc_p.is_file():
        return PrimitiveResult(
            ok=False,
            primitive_id="c6.normalize_netcdf_cf",
            family="C6",
            engine_used="xarray",
            error={"type": "FileNotFoundError", "message": f"NetCDF 文件不存在: {nc_p}"},
        )

    engine_used = "xarray"
    raw_lons = None
    raw_lats = None
    raw_2d = None
    selected_var = variable
    lon_name = ""
    lat_name = ""
    time_name = None

    try:
        import xarray as xr

        with xr.open_dataset(nc_p) as ds:
            if selected_var is None:
                for vname, da in ds.data_vars.items():
                    if str(vname).lower().endswith(("_bnds", "_bounds")):
                        continue
                    if da.ndim >= 2:
                        selected_var = str(vname)
                        break
            if not selected_var or selected_var not in ds.data_vars:
                return PrimitiveResult(
                    ok=False,
                    primitive_id="c6.normalize_netcdf_cf",
                    family="C6",
                    engine_used="xarray",
                    error={"type": "KeyError", "message": f"未找到可用数据变量: {selected_var!r}（可选: {list(ds.data_vars)}）"},
                )
            da = ds[selected_var]
            lon_name = _find_cf_coord(ds.coords, list(da.dims), "lon") or ""
            lat_name = _find_cf_coord(ds.coords, list(da.dims), "lat") or ""
            time_name = _find_cf_coord(ds.coords, list(da.dims), "time")
            if not lon_name or not lat_name:
                return PrimitiveResult(
                    ok=False,
                    primitive_id="c6.normalize_netcdf_cf",
                    family="C6",
                    engine_used="xarray",
                    error={"type": "ValueError", "message": f"未能识别经纬度维度（dims={da.dims}, coords={list(ds.coords)}）"},
                )

            if time_name and time_name in da.dims:
                if time_agg == "index" and isinstance(time_index, str):
                    da = da.sel({time_name: time_index})
                else:
                    t_axis = da.dims.index(time_name)
                    arr_t = np.asarray(da.values, dtype=np.float64)
                    agg_vals = _aggregate_time_axis(arr_t, t_axis, time_agg, time_index)
                    rem_dims = [d for d in da.dims if d != time_name]
                    da = xr.DataArray(agg_vals, dims=rem_dims, coords={d: da.coords[d] for d in rem_dims if d in da.coords})

            # 压缩其余单元素维度（如 level=1）
            for d in list(da.dims):
                if d not in (lat_name, lon_name):
                    da = da.isel({d: 0})
            da = da.transpose(lat_name, lon_name)
            raw_lons = np.asarray(ds.coords[lon_name].values, dtype=np.float64).ravel()
            raw_lats = np.asarray(ds.coords[lat_name].values, dtype=np.float64).ravel()
            raw_2d = np.asarray(da.values, dtype=np.float64)
    except ModuleNotFoundError:
        try:
            from netCDF4 import Dataset
        except ModuleNotFoundError:
            return missing_dependency_result("c6.normalize_netcdf_cf", "C6", ["xarray", "netCDF4"])
        engine_used = "fast_geo"
        with Dataset(nc_p, "r") as ncds:
            var_objs = {k: ncds.variables[k] for k in ncds.variables}
            if selected_var is None:
                for vname, vobj in var_objs.items():
                    if vname in ncds.dimensions or vname.lower().endswith(("_bnds", "_bounds")):
                        continue
                    if len(vobj.dimensions) >= 2:
                        selected_var = vname
                        break
            if not selected_var or selected_var not in var_objs:
                return PrimitiveResult(
                    ok=False,
                    primitive_id="c6.normalize_netcdf_cf",
                    family="C6",
                    engine_used=engine_used,
                    error={"type": "KeyError", "message": f"未找到数据变量: {selected_var!r}"},
                )
            vobj = var_objs[selected_var]
            dims = list(vobj.dimensions)
            lon_name = next((d for d in dims if d.lower() in ("lon", "longitude", "x")), "")
            lat_name = next((d for d in dims if d.lower() in ("lat", "latitude", "y")), "")
            time_name = next((d for d in dims if d.lower() in ("time", "t")), None)
            if not lon_name or not lat_name:
                return PrimitiveResult(
                    ok=False,
                    primitive_id="c6.normalize_netcdf_cf",
                    family="C6",
                    engine_used=engine_used,
                    error={"type": "ValueError", "message": f"无法识别经纬度维度: {dims}"},
                )
            arr = np.ma.filled(vobj[:], np.nan).astype(np.float64)
            cur_dims = list(dims)
            if time_name and time_name in cur_dims:
                t_ax = cur_dims.index(time_name)
                arr = _aggregate_time_axis(arr, t_ax, time_agg, time_index)
                cur_dims.pop(t_ax)
            while len(cur_dims) > 2:
                for i_d, d in enumerate(cur_dims):
                    if d not in (lat_name, lon_name):
                        arr = np.take(arr, 0, axis=i_d)
                        cur_dims.pop(i_d)
                        break
            if cur_dims != [lat_name, lon_name]:
                arr = arr.T
            raw_lons = np.asarray(ncds.variables[lon_name][:], dtype=np.float64).ravel()
            raw_lats = np.asarray(ncds.variables[lat_name][:], dtype=np.float64).ravel()
            raw_2d = arr

    assert raw_lons is not None and raw_lats is not None and raw_2d is not None
    lons = raw_lons.copy()
    lats = raw_lats.copy()
    arr2d = raw_2d.copy()

    # 1) 经度 0..360° 滚回 [-180, 180]
    raw_lon_max = float(np.nanmax(lons))
    raw_lon_min = float(np.nanmin(lons))
    should_roll = (roll_lon_to_180 == "always") or (roll_lon_to_180 == "auto" and raw_lon_max > 180.0)
    nc_lon_rolled = False
    if should_roll:
        lons = ((lons + 180.0) % 360.0) - 180.0
        lon_order = np.argsort(lons)
        lons = lons[lon_order]
        arr2d = arr2d[:, lon_order]
        nc_lon_rolled = True
    elif len(lons) >= 2 and lons[0] > lons[-1]:
        lon_order = np.argsort(lons)
        lons = lons[lon_order]
        arr2d = arr2d[:, lon_order]

    # 2) 倒置纬度对齐 GeoTIFF 北上南下规范（第 0 行 = lat_max，transform.e < 0）
    input_lat_descending = bool(len(lats) >= 2 and lats[0] > lats[-1])
    nc_lat_flipped = False
    if fix_inverted_lat == "never":
        lats_out = lats
        arr_out = arr2d
        dy_signed = float(lats_out[1] - lats_out[0]) if len(lats_out) >= 2 else -0.1
    else:
        lat_order_north_up = np.argsort(lats)[::-1]
        lats_out = lats[lat_order_north_up]
        arr_out = arr2d[lat_order_north_up, :]
        dy_signed = -abs(float(np.median(np.diff(lats_out)))) if len(lats_out) >= 2 else -0.1
        nc_lat_flipped = bool(input_lat_descending or fix_inverted_lat == "always")

    dx = abs(float(np.median(np.diff(lons)))) if len(lons) >= 2 else 0.1
    dy = abs(dy_signed)
    west = float(lons[0]) - 0.5 * dx
    north = float(lats_out[0]) + 0.5 * dy if dy_signed < 0 else float(lats_out[0]) - 0.5 * dy
    transform_4326 = Affine(dx, 0.0, west, 0.0, dy_signed, north)

    nodata_val = -9999.0
    write_arr = np.where(np.isfinite(arr_out), arr_out, nodata_val).astype(np.float32)

    out_p.parent.mkdir(parents=True, exist_ok=True)
    tmp_ctx = None
    geo_tif_p = out_p
    if target_crs is not None:
        tmp_ctx = tempfile.TemporaryDirectory()
        geo_tif_p = Path(tmp_ctx.name) / "norm_4326.tif"

    try:
        with rasterio.open(
            geo_tif_p,
            "w",
            driver="GTiff",
            height=int(write_arr.shape[0]),
            width=int(write_arr.shape[1]),
            count=1,
            dtype="float32",
            crs=CRS.from_epsg(4326),
            transform=transform_4326,
            nodata=nodata_val,
            compress="LZW",
        ) as dst:
            dst.write(write_arr, 1)

        # 3) 核心防上下颠倒 / 经度滚错硬校验：从原始 NetCDF 抽 5 个有效格点按地理坐标反查 GeoTIFF
        valid_rc = np.argwhere(np.isfinite(raw_2d))
        sample_points: list[tuple[int, int, float, float, float]] = []
        if len(valid_rc) > 0:
            idxs = np.linspace(0, len(valid_rc) - 1, min(5, len(valid_rc)), dtype=int)
            for idx_i in dict.fromkeys(int(i) for i in idxs):
                rr, cc_i = int(valid_rc[idx_i][0]), int(valid_rc[idx_i][1])
                lo_raw = float(raw_lons[cc_i])
                la_raw = float(raw_lats[rr])
                lo_norm = (((lo_raw + 180.0) % 360.0) - 180.0) if should_roll else lo_raw
                val_raw = float(raw_2d[rr, cc_i])
                sample_points.append((rr, cc_i, lo_norm, la_raw, val_raw))

        max_rt_err = 0.0
        rt_ok = True
        with rasterio.open(geo_tif_p) as chk:
            chk_tf = chk.transform
            for _rr, _cc, lo_n, la_n, val_raw in sample_points:
                sampled = list(chk.sample([(lo_n, la_n)]))[0]
                val_out = float(sampled[0])
                tol_pt = 1e-4 * max(1.0, abs(val_raw))
                err = abs(val_out - val_raw)
                max_rt_err = max(max_rt_err, err)
                if not math.isfinite(val_out) or err > tol_pt:
                    rt_ok = False

        # 若指定 target_crs，安全重投影到最终 out_p
        final_tf = chk_tf
        if target_crs is not None:
            from .raster_conservation import align_and_resample_raster

            proj_res = align_and_resample_raster(
                geo_tif_p,
                out_p,
                target_crs=target_crs,
                data_nature="continuous",
                resampling="bilinear",
                workspace=workspace,
            )
            if not proj_res.ok:
                return proj_res
            with rasterio.open(out_p) as fds:
                final_tf = fds.transform

        # 可选按 clip_geom 掩膜统计
        clip_stats: dict[str, Any] | None = None
        if clip_geom is not None:
            import geopandas as gpd
            from rasterio.mask import mask as rio_mask

            clip_gdf = gpd.read_file(clip_geom)
            with rasterio.open(out_p) as rds:
                if clip_gdf.crs is None:
                    clip_gdf = clip_gdf.set_crs(rds.crs)
                elif clip_gdf.crs != rds.crs:
                    clip_gdf = clip_gdf.to_crs(rds.crs)
                clipped, _ = rio_mask(rds, list(clip_gdf.geometry), crop=True, nodata=nodata_val)
                band_c = clipped[0].astype(np.float64)
                vmask = np.isfinite(band_c) & (band_c != nodata_val)
                if vmask.any():
                    vals = band_c[vmask]
                    clip_stats = {
                        "valid_pixels": int(vals.size),
                        "mean": round(float(np.mean(vals)), 6),
                        "min": round(float(np.min(vals)), 6),
                        "max": round(float(np.max(vals)), 6),
                        "sum": round(float(np.sum(vals)), 6),
                    }

        # 双引擎交叉校验（直接用 netCDF4.Dataset 独立读取 5 点比对）
        cc = CrossCheckReport(enabled=bool(cross_check))
        if cross_check and sample_points:
            cc.primary_engine = engine_used
            cc.secondary_engine = "fast_geo"
            cc.metric_name = "netcdf4_direct_5pt_max_abs_diff"
            cc.tolerance = 1e-4
            try:
                from netCDF4 import Dataset

                with Dataset(nc_p, "r") as ncds, rasterio.open(geo_tif_p) as chk:
                    vobj = ncds.variables[selected_var]
                    dims_nc = list(vobj.dimensions)
                    raw_nc = np.ma.filled(vobj[:], np.nan).astype(np.float64)
                    if time_name and time_name in dims_nc:
                        t_ax = dims_nc.index(time_name)
                        raw_nc = _aggregate_time_axis(raw_nc, t_ax, time_agg, time_index)
                        dims_nc.pop(t_ax)
                    while len(dims_nc) > 2:
                        for i_d, d in enumerate(dims_nc):
                            if d not in (lat_name, lon_name):
                                raw_nc = np.take(raw_nc, 0, axis=i_d)
                                dims_nc.pop(i_d)
                                break
                    if dims_nc != [lat_name, lon_name]:
                        raw_nc = raw_nc.T
                    max_cc_err = 0.0
                    for rr, cc_i, lo_n, la_n, _vr in sample_points:
                        v_nc = float(raw_nc[rr, cc_i])
                        v_tif = float(list(chk.sample([(lo_n, la_n)]))[0][0])
                        max_cc_err = max(max_cc_err, abs(v_nc - v_tif))
                    cc.primary_value = 0.0
                    cc.secondary_value = round(max_cc_err, 8)
                    cc.max_abs_diff = round(max_cc_err, 8)
                    cc.max_rel_diff = round(max_cc_err, 8)
                    cc.passed = max_cc_err <= max(cc.tolerance, 1e-4)
                    cc.detail = f"netCDF4 直接抽样 5 点与 GeoTIFF 最大差 {max_cc_err:.2e}"
            except Exception as exc:
                cc.skipped_reason = f"netCDF4_cross_check_error:{exc}"
    finally:
        if tmp_ctx is not None:
            tmp_ctx.cleanup()

    lon_min_out = float(np.nanmin(lons))
    lon_max_out = float(np.nanmax(lons))
    lon_valid = (-180.0 - 1e-6) <= lon_min_out and lon_max_out <= (180.0 + 1e-6)
    north_up_ok = bool(float(final_tf.e) < 0.0 and float(final_tf.a) > 0.0)

    invariants = [
        InvariantCheck(
            name="lon_range_valid",
            passed=lon_valid,
            severity="blocking",
            blocking_code="CRS_LIE_UNRESOLVED",
            claimed="[-180, 180]",
            measured=[round(lon_min_out, 6), round(lon_max_out, 6)],
            detail=f"规范化经度范围 [{lon_min_out:.4f}, {lon_max_out:.4f}]（原始 [{raw_lon_min:.4f}, {raw_lon_max:.4f}]）",
        ),
        InvariantCheck(
            name="lat_orientation_north_up",
            passed=north_up_ok,
            severity="blocking",
            blocking_code="CONSERVATION_OR_AREA_VIOLATION",
            claimed="transform.a > 0 and transform.e < 0",
            measured=[round(float(final_tf.a), 6), round(float(final_tf.e), 6)],
            detail=f"输出仿射矩阵 a={final_tf.a:.6f}, e={final_tf.e:.6f}",
        ),
        InvariantCheck(
            name="geo_point_value_roundtrip",
            passed=bool(rt_ok and len(sample_points) > 0),
            severity="blocking",
            blocking_code="CONSERVATION_OR_AREA_VIOLATION",
            claimed="<= 1e-4",
            measured=round(max_rt_err, 8),
            tol=1e-4,
            detail=f"5 个地理抽样点回查 GeoTIFF 最大绝对误差 {max_rt_err:.2e}",
        ),
    ]

    return PrimitiveResult(
        ok=True,
        primitive_id="c6.normalize_netcdf_cf",
        family="C6",
        engine_used=engine_used,
        cross_check=cc,
        outputs={"out_raster": normalize_output_path(out_p, ws)},
        diagnostics={
            "variable": selected_var,
            "lon_dim": lon_name,
            "lat_dim": lat_name,
            "time_dim": time_name,
            "time_agg": time_agg,
            "raw_lon_range": [round(raw_lon_min, 6), round(raw_lon_max, 6)],
            "normalized_lon_range": [round(lon_min_out, 6), round(lon_max_out, 6)],
            "nc_lon_rolled": nc_lon_rolled,
            "input_lat_descending": input_lat_descending,
            "nc_lat_flipped": nc_lat_flipped,
            "shape": [int(write_arr.shape[0]), int(write_arr.shape[1])],
            "roundtrip_max_abs_err": round(max_rt_err, 8),
            "clip_stats": clip_stats,
        },
        invariants_checked=invariants,
        provenance_ops=[
            {
                "op": "normalize_netcdf_cf",
                "src_path": str(nc_p),
                "dst_path": normalize_output_path(out_p, ws),
                "target_crs": str(target_crs) if target_crs else "EPSG:4326",
                "domain_facts": {
                    "hetero_fixes": {
                        "nc_lon_rolled": nc_lon_rolled,
                        "nc_lat_flipped": nc_lat_flipped,
                    }
                },
            }
        ],
    )


# ===================================================================== (2) read_gdb_with_domains


def _norm_code_key(val: Any) -> str:
    """将整型/浮点型/字符串编码归一为统一可比键（如 1.0 -> '1'）。"""
    if val is None:
        return ""
    if isinstance(val, bool):
        return str(val)
    if isinstance(val, int):
        return str(val)
    if isinstance(val, float):
        if not math.isfinite(val):
            return ""
        if abs(val - round(val)) < 1e-9:
            return str(int(round(val)))
        return str(val)
    s = str(val).strip()
    try:
        fv = float(s)
        if math.isfinite(fv) and abs(fv - round(fv)) < 1e-9 and ("." in s):
            return str(int(round(fv)))
    except ValueError:
        pass
    return s


def _parse_gdb_items_xml_rows(
    rows: Sequence[tuple[str, str]],
    target_layer: str | None,
) -> tuple[dict[str, dict[str, str]], dict[str, str]]:
    """解析 FileGDB ``GDB_Items`` 表中的 XML 定义，提取域字典与字段绑定关系。"""
    domains: dict[str, dict[str, str]] = {}
    field_bindings: dict[str, str] = {}
    target_low = str(target_layer or "").strip().lower()

    for row_name, xml_text in rows:
        if not xml_text or "<" not in str(xml_text):
            continue
        try:
            root = ET.fromstring(str(xml_text))
        except Exception:
            continue

        tag_low = root.tag.split("}")[-1].lower()

        # 1) 抽取 Coded Value Domain 定义
        if "codedvaluedomain" in tag_low or root.find(".//CodedValues") is not None:
            dom_name_el = root.find(".//DomainName")
            dom_name = (
                dom_name_el.text.strip()
                if (dom_name_el is not None and dom_name_el.text)
                else str(row_name or "").strip()
            )
            coded_map: dict[str, str] = {}
            for cv in root.findall(".//CodedValue"):
                code_el = cv.find("Code")
                name_el = cv.find("Name")
                if code_el is None or name_el is None or code_el.text is None:
                    continue
                c_key = _norm_code_key(code_el.text.strip())
                coded_map[c_key] = (name_el.text or "").strip()
            if dom_name and coded_map:
                domains[dom_name] = coded_map

        # 2) 抽取图层字段与 Domain 绑定
        if any(tok in tag_low for tok in ("featureclass", "tableinfo", "detable", "defeatureclass")):
            layer_el = root.find("Name")
            layer_nm = (
                layer_el.text.strip()
                if (layer_el is not None and layer_el.text)
                else str(row_name or "").strip()
            )
            if target_low and layer_nm and layer_nm.lower() != target_low:
                continue
            for finfo in root.findall(".//GPFieldInfoEx"):
                fn_el = finfo.find("Name")
                dn_el = finfo.find("DomainName")
                if fn_el is not None and dn_el is not None and fn_el.text and dn_el.text:
                    field_bindings[fn_el.text.strip()] = dn_el.text.strip()
            for fld in root.findall(".//Field"):
                fn_el = fld.find("Name")
                dn_el = fld.find("./Domain/DomainName")
                if dn_el is None:
                    dn_el = fld.find("DomainName")
                if fn_el is not None and dn_el is not None and fn_el.text and dn_el.text:
                    field_bindings.setdefault(fn_el.text.strip(), dn_el.text.strip())

    return domains, field_bindings


def _extract_domains_tier1_pyogrio(gdb_p: Path, layer_name: str) -> tuple[dict[str, dict[str, str]], dict[str, str]]:
    import pyogrio

    items_df = pyogrio.read_dataframe(gdb_p, sql="SELECT Name, Definition FROM GDB_Items")
    if items_df is None or items_df.empty:
        return {}, {}
    name_col = next((c for c in items_df.columns if str(c).lower() == "name"), items_df.columns[0])
    def_col = next((c for c in items_df.columns if str(c).lower() == "definition"), items_df.columns[-1])
    rows = [
        (str(n or ""), str(d or ""))
        for n, d in zip(items_df[name_col].tolist(), items_df[def_col].tolist())
    ]
    return _parse_gdb_items_xml_rows(rows, layer_name)


def _find_ogrinfo_exe() -> str | None:
    exe = shutil.which("ogrinfo")
    if exe:
        return exe
    for cand in (r"E:\PostgreSQL\bin\ogrinfo.EXE", r"C:\OSGeo4W\bin\ogrinfo.exe"):
        if Path(cand).is_file():
            return cand
    return None


def _extract_domains_tier2a_ogrinfo(gdb_p: Path, layer_name: str) -> tuple[dict[str, dict[str, str]], dict[str, str]]:
    exe = _find_ogrinfo_exe()
    if not exe:
        return {}, {}
    proc = subprocess.run(
        [exe, "-json", "-so", str(gdb_p), layer_name],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=30,
    )
    if proc.returncode != 0 or not proc.stdout.strip():
        return {}, {}
    payload = json.loads(proc.stdout)
    domains: dict[str, dict[str, str]] = {}
    for dname, dobj in (payload.get("domains") or {}).items():
        if not isinstance(dobj, Mapping):
            continue
        cv = dobj.get("codedValues")
        if isinstance(cv, Mapping):
            domains[str(dname)] = {_norm_code_key(k): str(v) for k, v in cv.items()}
    bindings: dict[str, str] = {}
    for lyr in payload.get("layers") or ():
        if not isinstance(lyr, Mapping):
            continue
        for fld in lyr.get("fields") or ():
            if isinstance(fld, Mapping) and fld.get("name") and fld.get("domainName"):
                bindings[str(fld["name"])] = str(fld["domainName"])
    return domains, bindings


def _extract_domains_tier2b_pro_osgeo(gdb_p: Path, layer_name: str) -> tuple[dict[str, dict[str, str]], dict[str, str]]:
    candidates = [
        Path(r"E:\ArcGISPro3.7\bin\Python\envs\arcgispro-py3\python.exe"),
        Path(r"C:\Program Files\ArcGIS\Pro\bin\Python\envs\arcgispro-py3\python.exe"),
    ]
    pro_py = next((str(p) for p in candidates if p.is_file()), None)
    if not pro_py:
        return {}, {}
    probe_script = (
        "import json, sys; from osgeo import gdal; gdal.UseExceptions(); "
        "ds = gdal.OpenEx(sys.argv[1], gdal.OF_VECTOR); "
        "doms = {}; "
        "for n in (ds.GetFieldDomainNames() or []): "
        "  d = ds.GetFieldDomain(n); "
        "  ev = d.GetEnumeration() if d else None; "
        "  if ev: doms[n] = {str(k): str(v) for k, v in ev.items()}; "
        "lyr = ds.GetLayerByName(sys.argv[2]); "
        "defn = lyr.GetLayerDefn() if lyr else None; "
        "binds = {}; "
        "for i in range(defn.GetFieldCount() if defn else 0): "
        "  fd = defn.GetFieldDefn(i); dn = fd.GetDomainName(); "
        "  if dn: binds[fd.GetName()] = dn; "
        "print(json.dumps({'domains': doms, 'bindings': binds}, ensure_ascii=False))"
    )
    proc = subprocess.run(
        [pro_py, "-c", probe_script, str(gdb_p), layer_name],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=30,
    )
    if proc.returncode != 0 or not proc.stdout.strip():
        return {}, {}
    payload = json.loads(proc.stdout.strip().splitlines()[-1])
    doms = {
        str(k): {_norm_code_key(ck): str(cv) for ck, cv in v.items()}
        for k, v in (payload.get("domains") or {}).items()
        if isinstance(v, Mapping)
    }
    binds = {str(k): str(v) for k, v in (payload.get("bindings") or {}).items()}
    return doms, binds


@primitive_entry("c6.read_gdb_with_domains", "C6")
def read_gdb_with_domains(
    gdb_path: str | Path,
    layer: str | None = None,
    *,
    out_vector: str | Path | None = None,
    decode_domains: bool = True,
    decoded_suffix: str = "_label",
    keep_raw_codes: bool = True,
    target_crs: int | str | None = None,
    engine_preference: Literal["auto", "pyogrio_gdb_items", "ogrinfo_json", "pro_osgeo", "arcpy"] = "auto",
    cross_check: bool = False,
    workspace: str | Path | None = None,
) -> PrimitiveResult:
    """FileGDB Coded Value Domain 自动解码并保留原码（免 ArcPy 三层回退链）。"""
    try:
        import geopandas as gpd
        import pyogrio
    except ModuleNotFoundError as exc:
        return missing_dependency_result("c6.read_gdb_with_domains", "C6", [getattr(exc, "name", None) or "pyogrio"])

    ws = resolve_workspace(workspace)
    gdb_p = Path(gdb_path)
    if not gdb_p.exists():
        return PrimitiveResult(
            ok=False,
            primitive_id="c6.read_gdb_with_domains",
            family="C6",
            engine_used="pyogrio_gdb_items",
            error={"type": "FileNotFoundError", "message": f"数据集不存在: {gdb_p}"},
        )

    # 自动选定目标图层（跳过 GDB_* 系统元数据表）
    layers_info = pyogrio.list_layers(gdb_p)
    available_layers = [str(row[0]) for row in layers_info]
    target_layer = layer
    if not target_layer:
        non_sys = [nm for nm in available_layers if not nm.upper().startswith("GDB_")]
        target_layer = non_sys[0] if non_sys else (available_layers[0] if available_layers else None)
    if not target_layer:
        return PrimitiveResult(
            ok=False,
            primitive_id="c6.read_gdb_with_domains",
            family="C6",
            engine_used="pyogrio_gdb_items",
            error={"type": "ValueError", "message": f"数据集中未发现可读图层: {gdb_p}"},
        )

    gdf = pyogrio.read_dataframe(gdb_p, layer=target_layer)
    in_feature_count = len(gdf)
    warnings: list[str] = []

    domains: dict[str, dict[str, str]] = {}
    bindings: dict[str, str] = {}
    domain_engine = "pyogrio_gdb_items"

    if decode_domains:
        tier_order = (
            [engine_preference]
            if engine_preference != "auto"
            else ["pyogrio_gdb_items", "ogrinfo_json", "pro_osgeo"]
        )
        for tier in tier_order:
            try:
                if tier == "pyogrio_gdb_items":
                    d, b = _extract_domains_tier1_pyogrio(gdb_p, target_layer)
                elif tier == "ogrinfo_json":
                    d, b = _extract_domains_tier2a_ogrinfo(gdb_p, target_layer)
                elif tier == "pro_osgeo":
                    d, b = _extract_domains_tier2b_pro_osgeo(gdb_p, target_layer)
                else:
                    d, b = {}, {}
                if d or b:
                    domains, bindings = d, b
                    domain_engine = tier
                    break
            except Exception:
                continue

    # 保持原编码快照供 raw_codes_preserved 不变量核验
    raw_snapshots: dict[str, list[Any]] = {}
    decoded_fields: list[str] = []
    unmapped_codes: dict[str, list[str]] = {}
    total_non_null = 0
    total_mapped = 0

    if decode_domains and domains and bindings:
        col_lookup = {str(c).lower(): str(c) for c in gdf.columns}
        for bind_field, dom_name in bindings.items():
            actual_col = col_lookup.get(bind_field.lower())
            dom_map = domains.get(dom_name)
            if not actual_col or not dom_map:
                continue
            raw_series = gdf[actual_col]
            raw_snapshots[actual_col] = raw_series.tolist()
            decoded_vals: list[str | None] = []
            missing_set: set[str] = set()
            for v in raw_series.tolist():
                if v is None or (isinstance(v, float) and math.isnan(v)):
                    decoded_vals.append(None)
                    continue
                total_non_null += 1
                key = _norm_code_key(v)
                if key in dom_map:
                    decoded_vals.append(dom_map[key])
                    total_mapped += 1
                else:
                    decoded_vals.append(None)
                    missing_set.add(key)
            if missing_set:
                unmapped_codes[actual_col] = sorted(missing_set)
            if keep_raw_codes:
                gdf[f"{actual_col}{decoded_suffix}"] = decoded_vals
            else:
                gdf[actual_col] = decoded_vals
            decoded_fields.append(actual_col)

    # 可选重投影与写盘
    outputs: dict[str, str] = {}
    dbf_field_map: dict[str, str] = {}
    if out_vector is not None:
        out_p = Path(out_vector)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_gdf = gdf.to_crs(target_crs) if (target_crs is not None and gdf.crs is not None) else gdf
        if out_p.suffix.lower() == ".shp":
            long_cols = [c for c in out_gdf.columns if c != out_gdf.geometry.name and len(str(c)) > 10]
            if long_cols:
                warnings.append(
                    f"输出为 Shapefile，字段 {long_cols} 超过 DBF 10 字符上限可能被截断；建议优先输出 .gpkg 或 .geojson。"
                )
                for col in long_cols:
                    dbf_field_map[str(col)] = str(col)[:10]
        out_gdf.to_file(out_p)
        outputs["out_vector"] = normalize_output_path(out_p, ws)
        out_feature_count = len(out_gdf)
    else:
        out_feature_count = len(gdf)

    # 不变量校验
    raw_preserved = True
    if keep_raw_codes:
        for col, orig_list in raw_snapshots.items():
            if col not in gdf.columns or gdf[col].tolist() != orig_list:
                raw_preserved = False
                break

    coverage = (total_mapped / total_non_null) if total_non_null > 0 else 1.0
    invariants = [
        InvariantCheck(
            name="raw_codes_preserved",
            passed=raw_preserved,
            severity="blocking",
            blocking_code="CONSERVATION_OR_AREA_VIOLATION",
            detail=f"保留原始编码列 {list(raw_snapshots.keys())} 未被改写" if raw_preserved else "原编码列被修改或丢失",
        ),
        InvariantCheck(
            name="domain_decode_coverage",
            passed=(coverage >= 0.99) if decoded_fields else True,
            severity="blocking",
            blocking_code="CONSERVATION_OR_AREA_VIOLATION",
            claimed=">= 0.99",
            measured=round(coverage, 6),
            tol=0.01,
            detail=(
                f"域编码命中率 {coverage*100:.2f}%（{total_mapped}/{total_non_null}）"
                if decoded_fields
                else "图层未绑定 Coded Value Domain（干净透传）"
            ),
        ),
        InvariantCheck(
            name="feature_count_preserved",
            passed=out_feature_count == in_feature_count,
            severity="blocking",
            blocking_code="CONSERVATION_OR_AREA_VIOLATION",
            claimed=in_feature_count,
            measured=out_feature_count,
        ),
    ]

    # 双引擎交叉校验（Tier 1 vs Tier 2a 域字典比对）
    cc = CrossCheckReport(enabled=bool(cross_check))
    if cross_check:
        cc.primary_engine = domain_engine
        cc.secondary_engine = "ogrinfo_json" if domain_engine != "ogrinfo_json" else "pyogrio_gdb_items"
        cc.metric_name = "domain_dictionary_exact_match"
        cc.tolerance = 0.0
        try:
            if cc.secondary_engine == "ogrinfo_json":
                d2, _b2 = _extract_domains_tier2a_ogrinfo(gdb_p, target_layer)
            else:
                d2, _b2 = _extract_domains_tier1_pyogrio(gdb_p, target_layer)
            if not domains and not d2:
                cc.passed = True
                cc.detail = "双通道均确认无 Coded Value Domain"
            elif not d2:
                cc.skipped_reason = "secondary_domain_reader_unavailable_for_format"
            else:
                matched = all(d2.get(k) == v for k, v in domains.items())
                cc.primary_value = len(domains)
                cc.secondary_value = len(d2)
                cc.max_rel_diff = 0.0 if matched else 1.0
                cc.passed = matched
                cc.detail = "双通道域字典键与枚举映射 100% 吻合" if matched else "双通道抽取域映射存在差异"
        except Exception as exc:
            cc.skipped_reason = f"domain_cross_check_error:{exc}"

    return PrimitiveResult(
        ok=True,
        primitive_id="c6.read_gdb_with_domains",
        family="C6",
        engine_used=domain_engine,
        cross_check=cc,
        outputs=outputs,
        diagnostics={
            "layer": target_layer,
            "available_layers": available_layers,
            "feature_count": out_feature_count,
            "domains_found": {k: len(v) for k, v in domains.items()},
            "field_bindings": bindings,
            "decoded_fields": decoded_fields,
            "decode_coverage": round(coverage, 6),
            "unmapped_codes": unmapped_codes,
            "dbf_field_map": dbf_field_map,
        },
        invariants_checked=invariants,
        provenance_ops=[
            {
                "op": "read_gdb_with_domains",
                "src_path": str(gdb_p),
                "dst_path": outputs.get("out_vector", ""),
                "domain_facts": {
                    "hetero_fixes": {
                        "gdb_domain_decoded": bool(decoded_fields),
                        "decoded_fields": decoded_fields,
                    }
                },
            }
        ],
        warnings=warnings,
    )


# ===================================================================== (3) ingest_cad_dxf


def _load_dxf_control_points(
    control_points_csv: str | Path | None,
    control_points: Sequence[Mapping[str, float]] | None,
) -> list[tuple[float, float, float, float]]:
    """读取 2D 配准控制点列表，返回 ``[(src_x, src_y, dst_x, dst_y), ...]``。"""
    raw_rows: list[Mapping[str, Any]] = []
    if control_points is not None:
        raw_rows = list(control_points)
    elif control_points_csv is not None:
        p = Path(control_points_csv)
        if p.is_file():
            text = None
            for enc in ("utf-8-sig", "utf-8", "gb18030", "gbk"):
                try:
                    text = p.read_text(encoding=enc)
                    break
                except UnicodeDecodeError:
                    continue
            if text:
                raw_rows = list(csv.DictReader(text.splitlines()))
    if not raw_rows:
        return []

    low = {str(k).strip().lower(): k for k in raw_rows[0].keys() if k}
    sx_k = next((low[k] for k in ("local_x", "src_x", "cad_x", "x_local", "x_src", "sx") if k in low), None)
    sy_k = next((low[k] for k in ("local_y", "src_y", "cad_y", "y_local", "y_src", "sy") if k in low), None)
    dx_k = next((low[k] for k in ("utm_e", "dst_x", "target_x", "x_target", "easting", "x_dst", "tx") if k in low), None)
    dy_k = next((low[k] for k in ("utm_n", "dst_y", "target_y", "y_target", "northing", "y_dst", "ty") if k in low), None)
    if not all((sx_k, sy_k, dx_k, dy_k)):
        return []
    pts: list[tuple[float, float, float, float]] = []
    for r in raw_rows:
        try:
            pts.append((float(r[sx_k]), float(r[sy_k]), float(r[dx_k]), float(r[dy_k])))
        except (TypeError, ValueError):
            continue
    return pts


def _fit_2d_affine(pts: Sequence[tuple[float, float, float, float]]) -> tuple[list[float], float, float]:
    """拟合 2D 仿射（n>=3）或等角相似（n==2）矩阵 ``[a, b, d, e, xoff, yoff]`` 与 ``(rmse, max_err)``。"""
    import numpy as np

    n = len(pts)
    if n < 2:
        raise ValueError("控制点数量不足（至少需要 2 个点）")
    arr = np.asarray(pts, dtype=np.float64)
    sx, sy, dx, dy = arr[:, 0], arr[:, 1], arr[:, 2], arr[:, 3]

    if n == 2:
        vx, vy = sx[1] - sx[0], sy[1] - sy[0]
        ux, uy = dx[1] - dx[0], dy[1] - dy[0]
        denom = vx * vx + vy * vy
        if denom < 1e-12:
            raise ValueError("2 个源控制点重合，无法拟合相似变换")
        a = (vx * ux + vy * uy) / denom
        b = (vy * ux - vx * uy) / denom
        xoff = dx[0] - (a * sx[0] + b * sy[0])
        yoff = dy[0] - (-b * sx[0] + a * sy[0])
        mat = [float(a), float(b), float(-b), float(a), float(xoff), float(yoff)]
    else:
        M = np.column_stack([sx, sy, np.ones(n, dtype=np.float64)])
        if int(np.linalg.matrix_rank(M)) < 3:
            raise ValueError("控制点共线（秩 < 3），无法求解 6 参数 2D 仿射变换")
        px, *_ = np.linalg.lstsq(M, dx, rcond=None)
        py, *_ = np.linalg.lstsq(M, dy, rcond=None)
        mat = [float(px[0]), float(px[1]), float(py[0]), float(py[1]), float(px[2]), float(py[2])]

    a, b, d, e, xoff, yoff = mat
    pred_x = a * sx + b * sy + xoff
    pred_y = d * sx + e * sy + yoff
    errs = np.hypot(pred_x - dx, pred_y - dy)
    rmse = float(np.sqrt(np.mean(errs * errs)))
    max_err = float(np.max(errs))
    return mat, rmse, max_err


def _expand_dxf_entities(
    entities: Any,
    *,
    expand_blocks: bool,
    inherited_layer: str | None = None,
    depth: int = 0,
    stats: dict[str, int],
) -> list[tuple[Any, str]]:
    """递归展开 DXF INSERT/BLOCK 实体，返回 ``[(leaf_entity, effective_layer), ...]``。"""
    out: list[tuple[Any, str]] = []
    if depth > 16:
        return out
    for ent in entities:
        etype = ent.dxftype()
        ent_layer = str(getattr(ent.dxf, "layer", "0") or "0")
        eff_layer = inherited_layer if (ent_layer == "0" and inherited_layer) else ent_layer
        if etype == "INSERT":
            stats["insert_count"] += 1
            if expand_blocks:
                stats["blocks_expanded_count"] += 1
                try:
                    sub = list(ent.virtual_entities())
                except Exception:
                    sub = []
                out.extend(
                    _expand_dxf_entities(
                        sub,
                        expand_blocks=True,
                        inherited_layer=eff_layer,
                        depth=depth + 1,
                        stats=stats,
                    )
                )
            continue
        out.append((ent, eff_layer))
    return out


def _dxf_entity_to_geom(
    ent: Any,
    *,
    close_polylines: bool,
    close_tol: float,
) -> tuple[Any | None, str]:
    """将单个 DXF 实体转换为 Shapely 几何体及实体类型。"""
    from shapely.geometry import LineString, Polygon

    etype = ent.dxftype()
    if etype == "LWPOLYLINE":
        has_bulge = False
        try:
            raw_pts = list(ent.get_points("xyb"))
            has_bulge = any(abs(float(p[2])) > 1e-9 for p in raw_pts)
        except Exception:
            raw_pts = []
        if has_bulge:
            try:
                from ezdxf import path as ez_path

                p_obj = ez_path.make_path(ent)
                pts = [(float(v.x), float(v.y)) for v in p_obj.flattening(max(close_tol * 0.5, 1e-3))]
            except Exception:
                pts = [(float(p[0]), float(p[1])) for p in raw_pts]
        else:
            pts = [(float(p[0]), float(p[1])) for p in raw_pts]
        if len(pts) < 2:
            return None, etype
        is_closed = bool(getattr(ent, "closed", False))
        gap = math.hypot(pts[0][0] - pts[-1][0], pts[0][1] - pts[-1][1])
        if (is_closed or (close_polylines and gap <= close_tol)) and len(pts) >= 3:
            if gap > 0:
                pts.append(pts[0])
            poly = Polygon(pts)
            return (poly if not poly.is_empty else None), etype
        return LineString(pts), etype

    if etype == "POLYLINE":
        pts = [(float(v.dxf.location.x), float(v.dxf.location.y)) for v in ent.vertices]
        if len(pts) < 2:
            return None, etype
        is_closed = bool(getattr(ent, "is_closed", False))
        gap = math.hypot(pts[0][0] - pts[-1][0], pts[0][1] - pts[-1][1])
        if (is_closed or (close_polylines and gap <= close_tol)) and len(pts) >= 3:
            if gap > 0:
                pts.append(pts[0])
            poly = Polygon(pts)
            return (poly if not poly.is_empty else None), etype
        return LineString(pts), etype

    if etype == "LINE":
        s = ent.dxf.start
        e = ent.dxf.end
        p0 = (float(s.x), float(s.y))
        p1 = (float(e.x), float(e.y))
        if math.hypot(p0[0] - p1[0], p0[1] - p1[1]) <= 1e-12:
            return None, etype
        return LineString([p0, p1]), etype

    if etype == "CIRCLE":
        c = ent.dxf.center
        r = abs(float(ent.dxf.radius))
        if r <= 0:
            return None, etype
        pts = [
            (float(c.x) + r * math.cos(2.0 * math.pi * i / 64), float(c.y) + r * math.sin(2.0 * math.pi * i / 64))
            for i in range(65)
        ]
        return Polygon(pts), etype

    if etype in ("ARC", "ELLIPSE", "SPLINE"):
        try:
            pts = [(float(v.x), float(v.y)) for v in ent.flattening(max(close_tol * 0.5, 1e-3))]
        except Exception:
            return None, etype
        if len(pts) < 2:
            return None, etype
        gap = math.hypot(pts[0][0] - pts[-1][0], pts[0][1] - pts[-1][1])
        if close_polylines and gap <= close_tol and len(pts) >= 3:
            if gap > 0:
                pts.append(pts[0])
            return Polygon(pts), etype
        return LineString(pts), etype

    return None, etype


@primitive_entry("c6.ingest_cad_dxf", "C6")
def ingest_cad_dxf(
    dxf_path: str | Path,
    out_vector: str | Path,
    *,
    layers: Sequence[str] | None = None,
    expand_blocks: bool = True,
    close_polylines: bool = True,
    close_tol: float = 1e-2,
    polygonize_lines: bool = True,
    control_points_csv: str | Path | None = None,
    control_points: Sequence[Mapping[str, float]] | None = None,
    target_crs: int | str | None = None,
    max_rmse_m: float = 2.0,
    cross_check: bool = False,
    workspace: str | Path | None = None,
) -> PrimitiveResult:
    """CAD DXF 嵌套 Block 递归展开 + 闭合构面 + 控制点 2D 仿射/相似配准。"""
    try:
        import ezdxf
        import geopandas as gpd
        import numpy as np
        from shapely import make_valid
        from shapely.affinity import affine_transform
        from shapely.geometry import LineString, MultiPolygon, Polygon
        from shapely.ops import polygonize, unary_union
    except ModuleNotFoundError as exc:
        return missing_dependency_result("c6.ingest_cad_dxf", "C6", [getattr(exc, "name", None) or "ezdxf"])

    ws = resolve_workspace(workspace)
    dxf_p = Path(dxf_path)
    out_p = Path(out_vector)
    if not dxf_p.is_file():
        return PrimitiveResult(
            ok=False,
            primitive_id="c6.ingest_cad_dxf",
            family="C6",
            engine_used="ezdxf",
            error={"type": "FileNotFoundError", "message": f"DXF 文件不存在: {dxf_p}"},
        )

    doc = ezdxf.readfile(str(dxf_p))
    msp = doc.modelspace()
    stats = {"insert_count": 0, "blocks_expanded_count": 0}
    expanded = _expand_dxf_entities(msp, expand_blocks=expand_blocks, stats=stats)

    allowed_layers = {str(ly).strip().lower() for ly in layers} if layers is not None else None
    records: list[dict[str, Any]] = []
    loose_lines_by_layer: dict[str, list[Any]] = {}

    for ent, eff_layer in expanded:
        if allowed_layers is not None and eff_layer.lower() not in allowed_layers:
            continue
        geom, etype = _dxf_entity_to_geom(ent, close_polylines=close_polylines, close_tol=close_tol)
        if geom is None or geom.is_empty:
            continue
        if isinstance(geom, LineString) and polygonize_lines:
            loose_lines_by_layer.setdefault(eff_layer, []).append(geom)
        else:
            records.append({"dxf_layer": eff_layer, "entity_type": etype, "geometry": geom})

    # 散落线段按图层构面
    polygonized_count = 0
    for lyr_name, l_list in loose_lines_by_layer.items():
        if polygonize_lines and len(l_list) >= 3:
            noded = unary_union(l_list)
            polys = [p for p in polygonize(noded) if p is not None and not p.is_empty and p.area > 0]
            if polys:
                for p in polys:
                    records.append({"dxf_layer": lyr_name, "entity_type": "POLYGONIZED_LINES", "geometry": p})
                    polygonized_count += 1
                continue
        for ln in l_list:
            records.append({"dxf_layer": lyr_name, "entity_type": "LINE", "geometry": ln})

    # 统一 make_valid 修复自相交
    clean_records: list[dict[str, Any]] = []
    for rec in records:
        g = rec["geometry"]
        if not g.is_valid:
            g = make_valid(g)
        if g is None or g.is_empty:
            continue
        if g.geom_type == "GeometryCollection":
            for sub in g.geoms:
                if isinstance(sub, (Polygon, MultiPolygon, LineString)) and not sub.is_empty:
                    clean_records.append({**rec, "geometry": sub})
        else:
            clean_records.append({**rec, "geometry": g})

    # 控制点 2D 仿射 / 相似配准
    cp_list = _load_dxf_control_points(control_points_csv, control_points)
    affine_mat: list[float] | None = None
    rmse_m: float | None = None
    max_pt_err_m: float | None = None
    area_before = sum(float(r["geometry"].area) for r in clean_records if hasattr(r["geometry"], "area"))
    area_after = area_before

    if cp_list:
        affine_mat, rmse_m, max_pt_err_m = _fit_2d_affine(cp_list)
        for rec in clean_records:
            g_t = affine_transform(rec["geometry"], affine_mat)
            if not g_t.is_valid:
                g_t = make_valid(g_t)
            rec["geometry"] = g_t
        area_after = sum(float(r["geometry"].area) for r in clean_records if hasattr(r["geometry"], "area"))

    gdf = gpd.GeoDataFrame(clean_records, geometry="geometry") if clean_records else gpd.GeoDataFrame(columns=["dxf_layer", "entity_type", "geometry"], geometry="geometry")
    if target_crs is not None:
        from pyproj import CRS

        t_crs = CRS.from_epsg(int(target_crs)) if isinstance(target_crs, int) else CRS.from_user_input(target_crs)
        gdf = gdf.set_crs(t_crs, allow_override=True)

    outputs: dict[str, str] = {}
    if len(gdf) > 0:
        out_p.parent.mkdir(parents=True, exist_ok=True)
        gdf.to_file(out_p)
        outputs["out_vector"] = normalize_output_path(out_p, ws)

    all_valid = bool(len(gdf) > 0 and all(bool(g is not None and not g.is_empty and g.is_valid) for g in gdf.geometry))
    invariants = [
        InvariantCheck(
            name="geometries_nonempty_and_valid",
            passed=all_valid,
            severity="blocking",
            blocking_code="TOPOLOGY_OVERLAP_UNHANDLED",
            claimed=">0 valid geometries",
            measured=len(gdf),
            detail=f"导出有效合法几何 {len(gdf)} 个（构面 {polygonized_count} 个）",
        )
    ]
    if cp_list and rmse_m is not None:
        invariants.append(
            InvariantCheck(
                name="affine_rmse_within_bound",
                passed=rmse_m <= max_rmse_m,
                severity="blocking",
                blocking_code="CRS_LIE_UNRESOLVED",
                claimed=f"<= {max_rmse_m}m",
                measured=round(rmse_m, 6),
                tol=max_rmse_m,
                detail=f"控制点({len(cp_list)}个) 2D 配准 RMSE={rmse_m:.4f}m, 最大残差={max_pt_err_m:.4f}m",
            )
        )
    if stats["insert_count"] > 0 and expand_blocks:
        invariants.append(
            InvariantCheck(
                name="block_expansion_effective",
                passed=bool(stats["blocks_expanded_count"] > 0 and len(gdf) > 0),
                severity="blocking",
                blocking_code="CONSERVATION_OR_AREA_VIOLATION",
                claimed=">0 expanded geometries",
                measured=len(gdf),
                detail=f"递归展开 {stats['blocks_expanded_count']} 个 INSERT 块，导出 {len(gdf)} 个几何",
            )
        )

    # 双引擎交叉校验（scipy.linalg.lstsq 独立求解 + 面积缩放行列式 |det(A)| 验证）
    cc = CrossCheckReport(enabled=bool(cross_check))
    if cross_check:
        cc.primary_engine = "ezdxf"
        cc.secondary_engine = "scipy_pure"
        cc.metric_name = "affine_area_det_rel_err"
        cc.tolerance = 1e-6
        if affine_mat is not None and len(cp_list) >= 3:
            try:
                from scipy.linalg import lstsq as sp_lstsq

                arr = np.asarray(cp_list, dtype=np.float64)
                M = np.column_stack([arr[:, 0], arr[:, 1], np.ones(len(cp_list))])
                px2, *_ = sp_lstsq(M, arr[:, 2])
                py2, *_ = sp_lstsq(M, arr[:, 3])
                a2, b2, d2, e2 = float(px2[0]), float(px2[1]), float(py2[0]), float(py2[1])
                det_a = abs(a2 * e2 - b2 * d2)
                if area_before > 0 and det_a > 0:
                    ratio_measured = area_after / area_before
                    rel_err = abs(ratio_measured - det_a) / det_a
                    cc.primary_value = round(ratio_measured, 10)
                    cc.secondary_value = round(det_a, 10)
                    cc.max_rel_diff = round(rel_err, 12)
                    cc.passed = rel_err < 1e-6
                    cc.detail = f"变换面积比 {ratio_measured:.8f} vs 理论 |det(A)|={det_a:.8f} (误差 {rel_err:.2e})"
                else:
                    mat_diff = float(np.max(np.abs(np.array([affine_mat[0], affine_mat[1], affine_mat[2], affine_mat[3]]) - np.array([a2, b2, d2, e2]))))
                    cc.max_abs_diff = mat_diff
                    cc.max_rel_diff = mat_diff
                    cc.passed = mat_diff < 1e-6
            except Exception as exc:
                cc.skipped_reason = f"scipy_lstsq_error:{exc}"
        else:
            cc.skipped_reason = "no_affine_georeferencing_applied"

    return PrimitiveResult(
        ok=True,
        primitive_id="c6.ingest_cad_dxf",
        family="C6",
        engine_used="ezdxf",
        cross_check=cc,
        outputs=outputs,
        diagnostics={
            "feature_count": len(gdf),
            "insert_entities_seen": stats["insert_count"],
            "blocks_expanded_count": stats["blocks_expanded_count"],
            "polygonized_from_lines": polygonized_count,
            "control_points_count": len(cp_list),
            "affine_matrix": [round(v, 8) for v in affine_mat] if affine_mat else None,
            "dxf_affine_rmse_m": round(rmse_m, 6) if rmse_m is not None else None,
            "dxf_affine_max_err_m": round(max_pt_err_m, 6) if max_pt_err_m is not None else None,
            "area_before": round(area_before, 6),
            "area_after": round(area_after, 6),
        },
        invariants_checked=invariants,
        provenance_ops=[
            {
                "op": "ingest_cad_dxf",
                "src_path": str(dxf_p),
                "dst_path": outputs.get("out_vector", ""),
                "target_crs": str(target_crs) if target_crs else None,
                "domain_facts": {
                    "hetero_fixes": {
                        "dxf_block_expanded": stats["blocks_expanded_count"] > 0,
                        **({"dxf_affine_rmse_m": round(rmse_m, 6)} if rmse_m is not None else {}),
                    }
                },
            }
        ],
    )


__all__ = [
    "ingest_cad_dxf",
    "normalize_netcdf_cf",
    "read_gdb_with_domains",
]
