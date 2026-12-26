# -*- coding: utf-8 -*-
"""模块 C3：空间统计与地统计专家原语（Stage 9 / DAIR-586，对齐 DAIR-579 §2.6）。

包含 3 个通用确定性原语（零题面硬编码、顶层零第三方强依赖、不启动 ArcGIS）：
1. ``optimal_spatial_weights``：自动检出 Queen/Rook 孤岛要素，按策略无缝切换无孤岛空间权重
   （支持增量空间自相关曲线诊断、``queen_plus_knn``、``knn``、``distance_band_auto``），
   无孤岛干净图层保持原始邻接零误改；
2. ``moran_gi_fdr``：全局 Moran's I + 局部 Getis-Ord Gi*（含自身像元 ``star=True``，零孤岛 NaN）
   + Benjamini-Hochberg / BY / Bonferroni 多重检验 FDR 校正；``libpysal/esda/statsmodels``
   主引擎 + ``scipy_pure`` 独立解析交叉校验（数值差 ``<1e-5``，热点 Jaccard=1.0）；
3. ``kriging_with_diagnostics``：偏度/异常值诊断与自动对数变换（带对数正态偏差修正回推）
   + Spherical/Exponential/Gaussian/Linear 多半变异函数自动拟合 + 原尺度 LOOCV RMSE 择优
   + IDW 基线对照 + 预测面与预测标准误差面 GeoTIFF 输出（``pykrige`` 主引擎 + ``scipy_pure`` 复核）。
"""

from __future__ import annotations

import json
import math
import warnings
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


# ===================================================================== 内部工具


def _auto_utm_epsg(lon: float, lat: float) -> int:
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


def _ensure_metric_gdf(gdf: Any, target_crs: int | str | None = None) -> tuple[Any, str, bool]:
    if target_crs is not None:
        if gdf.crs is None:
            gdf = gdf.set_crs(target_crs)
            return gdf, _crs_to_str(gdf.crs), False
        gdf2 = gdf.to_crs(target_crs)
        return gdf2, _crs_to_str(gdf2.crs), gdf.crs != gdf2.crs

    if gdf.crs is not None and gdf.crs.is_geographic:
        minx, miny, maxx, maxy = gdf.total_bounds
        epsg = _auto_utm_epsg(0.5 * (minx + maxx), 0.5 * (miny + maxy))
        gdf2 = gdf.to_crs(epsg=epsg)
        return gdf2, f"EPSG:{epsg}", True
    return gdf, _crs_to_str(gdf.crs), False


def _find_col(columns: Sequence[str], explicit: str | None, candidates: Sequence[str]) -> str | None:
    col_map = {str(c).lower(): str(c) for c in columns}
    if explicit is not None:
        if explicit in columns:
            return explicit
        return col_map.get(str(explicit).lower())
    for cand in candidates:
        if cand.lower() in col_map:
            return col_map[cand.lower()]
    return None


def _write_vector(gdf: Any, out_path: Path) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    suf = out_path.suffix.lower()
    if suf == ".gpkg":
        gdf.to_file(out_path, driver="GPKG")
    elif suf == ".geojson":
        gdf.to_file(out_path, driver="GeoJSON")
    else:
        gdf.to_file(out_path)
    return out_path


def _write_geotiff(
    path: Path,
    arr: Any,
    *,
    crs: Any,
    transform: Any,
    nodata: float = -9999.0,
) -> Path:
    import numpy as np
    import rasterio

    path.parent.mkdir(parents=True, exist_ok=True)
    out = np.asarray(arr, dtype=np.float32)
    h, w = out.shape
    with rasterio.open(
        path,
        "w",
        driver="GTiff",
        height=h,
        width=w,
        count=1,
        dtype="float32",
        crs=crs,
        transform=transform,
        nodata=nodata,
    ) as dst:
        dst.write(out, 1)
    return path


def _neighbors_to_csr(neighbors: Mapping[int, Sequence[int]], n: int, *, row_standardize: bool) -> Any:
    import numpy as np
    from scipy.sparse import csr_matrix

    rows: list[int] = []
    cols: list[int] = []
    vals: list[float] = []
    for i in range(n):
        nbrs = [int(j) for j in neighbors.get(i, ()) if int(j) != i]
        # 去重保序
        nbrs = list(dict.fromkeys(nbrs))
        if not nbrs:
            continue
        w_val = (1.0 / len(nbrs)) if row_standardize else 1.0
        for j in nbrs:
            rows.append(i)
            cols.append(j)
            vals.append(w_val)
    return csr_matrix((vals, (rows, cols)), shape=(n, n), dtype=np.float64)


def _scipy_moran_analytical(y: Any, W_csr: Any, *, permutations: int = 999, seed: int = 42) -> dict[str, float]:
    """纯 SciPy/NumPy 全局 Moran's I（含 Cliff-Ord 正态近似 z/p 与置换检验 p_sim）。"""
    import numpy as np
    from scipy import stats

    y_arr = np.asarray(y, dtype=np.float64)
    n = len(y_arr)
    z = y_arr - float(np.mean(y_arr))
    denom = float(np.dot(z, z))
    s0 = float(W_csr.sum())
    if n < 3 or denom <= 1e-18 or s0 <= 1e-18:
        return {"moran_i": 0.0, "moran_ei": -1.0 / max(n - 1, 1), "moran_z": 0.0, "moran_p_norm": 1.0, "moran_p_sim": 1.0}

    wz = np.asarray(W_csr @ z, dtype=np.float64).ravel()
    moran_i = (n / s0) * float(np.dot(z, wz)) / denom
    ei = -1.0 / (n - 1.0)

    # S1 = 0.5 * sum_i sum_j (w_ij + w_ji)^2; S2 = sum_i (row_sum_i + col_sum_i)^2
    W_sym = W_csr + W_csr.T
    s1 = 0.5 * float(W_sym.multiply(W_sym).sum())
    r_sums = np.asarray(W_csr.sum(axis=1), dtype=np.float64).ravel()
    c_sums = np.asarray(W_csr.sum(axis=0), dtype=np.float64).ravel()
    s2 = float(np.sum((r_sums + c_sums) ** 2))

    # 正态假定方差（与 esda.Moran.vi_norm 一致）
    n2 = float(n * n)
    var_norm = ((n2 * s1 - n * s2 + 3.0 * s0 * s0) / (s0 * s0 * (n2 - 1.0))) - (ei * ei)
    var_norm = max(var_norm, 1e-18)
    z_norm = (moran_i - ei) / math.sqrt(var_norm)
    p_norm = float(2.0 * stats.norm.sf(abs(z_norm)))

    p_sim = p_norm
    if permutations > 0:
        rng = np.random.default_rng(int(seed))
        ge_cnt = 0
        obs_abs = abs(moran_i - ei)
        for _ in range(int(permutations)):
            zp = rng.permutation(z)
            wzp = np.asarray(W_csr @ zp, dtype=np.float64).ravel()
            ip = (n / s0) * float(np.dot(zp, wzp)) / denom
            if abs(ip - ei) >= obs_abs - 1e-15:
                ge_cnt += 1
        p_sim = float((ge_cnt + 1) / (int(permutations) + 1))

    return {
        "moran_i": float(moran_i),
        "moran_ei": float(ei),
        "moran_z": float(z_norm),
        "moran_p_norm": min(1.0, max(0.0, p_norm)),
        "moran_p_sim": min(1.0, max(0.0, p_sim)),
    }


def _scipy_gi_star(y: Any, W_bin_csr: Any) -> tuple[Any, Any]:
    """Ord & Getis (1995) 解析局部 Getis-Ord Gi*（含自身像元 w_ii=1，与 esda.G_Local(transform='B', star=True) 数值等价至 1e-15）。"""
    import numpy as np
    from scipy import stats
    from scipy.sparse import eye as sp_eye

    y_arr = np.asarray(y, dtype=np.float64)
    n = len(y_arr)
    W_star = W_bin_csr.copy().tocsr()
    # 强制置对角元 w_ii = 1.0
    W_star.setdiag(0.0)
    W_star.eliminate_zeros()
    W_star = (W_star + sp_eye(n, format="csr", dtype=np.float64)).tocsr()

    y_bar = float(np.mean(y_arr))
    s_val = math.sqrt(max(float(np.mean(y_arr * y_arr)) - y_bar * y_bar, 0.0))
    if s_val <= 1e-15 or n <= 2:
        zeros = np.zeros(n, dtype=np.float64)
        ones = np.ones(n, dtype=np.float64)
        return zeros, ones

    wi = np.asarray(W_star.sum(axis=1), dtype=np.float64).ravel()
    wi2 = np.asarray(W_star.multiply(W_star).sum(axis=1), dtype=np.float64).ravel()
    wy = np.asarray(W_star @ y_arr, dtype=np.float64).ravel()

    rad = np.maximum((n * wi2 - wi * wi) / (n - 1.0), 0.0)
    denom = s_val * np.sqrt(rad)
    gi_z = np.where(denom > 1e-15, (wy - y_bar * wi) / np.where(denom > 1e-15, denom, 1.0), 0.0)
    gi_p_raw = np.clip(2.0 * stats.norm.sf(np.abs(gi_z)), 0.0, 1.0)
    return gi_z, gi_p_raw


def _scipy_fdr_adjust(
    p_values: Any,
    method: Literal["bh", "by", "bonferroni", "none"] = "bh",
) -> Any:
    """纯 NumPy 多重检验 p 值校正（BH / BY / Bonferroni，与 statsmodels.multipletests 数值等价至 1e-15）。"""
    import numpy as np

    p = np.clip(np.asarray(p_values, dtype=np.float64), 0.0, 1.0)
    m = len(p)
    if m == 0 or method == "none":
        return p.copy()
    if method == "bonferroni":
        return np.clip(p * m, 0.0, 1.0)
    order = np.argsort(p, kind="mergesort")
    ranked = p[order]
    ranks = np.arange(1, m + 1, dtype=np.float64)
    c_m = 1.0 if method == "bh" else float(np.sum(1.0 / ranks))
    adj_sorted = ranked * (m * c_m / ranks)
    adj_sorted = np.minimum.accumulate(adj_sorted[::-1])[::-1]
    adj_sorted = np.clip(adj_sorted, 0.0, 1.0)
    out = np.empty(m, dtype=np.float64)
    out[order] = adj_sorted
    return out


def _build_base_contiguity(gdf: Any, base_contiguity: Literal["queen", "rook"]) -> tuple[dict[int, list[int]], str]:
    """用 libpysal（或回退 shapely STRtree）构建基础 Queen/Rook 邻接字典（索引 0..n-1）。"""
    n = len(gdf)
    try:
        import libpysal

        gdf_idx = gdf.reset_index(drop=True)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            if base_contiguity == "rook":
                w = libpysal.weights.Rook.from_dataframe(gdf_idx, use_index=True, silence_warnings=True)
            else:
                w = libpysal.weights.Queen.from_dataframe(gdf_idx, use_index=True, silence_warnings=True)
        nbrs: dict[int, list[int]] = {}
        for i in range(n):
            nbrs[i] = [int(j) for j in w.neighbors.get(i, ()) if int(j) != i]
        return nbrs, "pysal"
    except Exception:
        from shapely.strtree import STRtree

        geoms = list(gdf.geometry)
        tree = STRtree(geoms)
        nbrs = {i: [] for i in range(n)}
        for i, gi in enumerate(geoms):
            if gi is None or gi.is_empty:
                continue
            for j_raw in tree.query(gi, predicate="intersects"):
                j = int(j_raw)
                if j <= i:
                    continue
                gj = geoms[j]
                if gj is None or gj.is_empty:
                    continue
                if base_contiguity == "queen":
                    connected = True
                else:
                    inter = gi.intersection(gj)
                    connected = (not inter.is_empty) and (
                        inter.geom_type in ("LineString", "MultiLineString", "Polygon", "MultiPolygon")
                        or float(getattr(inter, "length", 0.0)) > 0.0
                    )
                if connected:
                    nbrs[i].append(j)
                    nbrs[j].append(i)
        return nbrs, "scipy_pure"


def _make_libpysal_w(neighbors: Mapping[int, Sequence[int]], n: int, *, transform: str = "R") -> Any | None:
    try:
        import libpysal

        clean_nbrs = {i: [int(j) for j in neighbors.get(i, ()) if int(j) != i] for i in range(n)}
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            w = libpysal.weights.W(clean_nbrs, silence_warnings=True)
            w.transform = transform
        return w
    except Exception:
        return None


# ===================================================================== (1) optimal_spatial_weights


@primitive_entry("c3.optimal_spatial_weights", "C3", default_engine="pysal")
def optimal_spatial_weights(
    vector_path: str | Path,
    *,
    id_field: str | None = None,
    value_field: str | None = None,
    base_contiguity: Literal["queen", "rook"] = "queen",
    island_policy: Literal["auto", "queen_plus_knn", "knn", "distance_band_auto", "keep"] = "auto",
    knn_k: int = 6,
    island_knn_k: int = 3,
    row_standardize: bool = True,
    target_crs: int | str | None = None,
    workspace: str | Path | None = None,
) -> PrimitiveResult:
    """自动检出 Queen/Rook 孤岛并按策略构建无孤岛空间权重矩阵（干净无孤岛图层零误改）。"""
    try:
        import geopandas as gpd
        import numpy as np
        import pandas as pd
        from scipy.spatial import cKDTree
    except ModuleNotFoundError as exc:
        return missing_dependency_result("c3.optimal_spatial_weights", "C3", [getattr(exc, "name", None) or "geopandas"])

    ws = resolve_workspace(workspace)
    vp = Path(vector_path)
    if not vp.is_file():
        return PrimitiveResult(
            ok=False,
            primitive_id="c3.optimal_spatial_weights",
            family="C3",
            engine_used="pysal",
            error={"type": "FileNotFoundError", "message": f"矢量文件不存在: {vp}"},
        )

    gdf_raw = gpd.read_file(vp)
    n = len(gdf_raw)
    if n < 3:
        return PrimitiveResult(
            ok=False,
            primitive_id="c3.optimal_spatial_weights",
            family="C3",
            engine_used="pysal",
            error={"type": "InsufficientFeatures", "message": f"空间权重至少需要 3 个要素，当前仅 {n} 个"},
        )

    gdf, crs_str, was_reprojected = _ensure_metric_gdf(gdf_raw.reset_index(drop=True), target_crs=target_crs)
    cols = [c for c in gdf.columns if c != "geometry"]
    resolved_id = _find_col(cols, id_field, ("id", "fid", "code", "adcode", "county_id", "region_id", "name"))
    ids = [str(v) for v in gdf[resolved_id].tolist()] if resolved_id is not None else [str(i) for i in range(n)]

    # 1) 基础邻接与孤岛精准检出
    base_nbrs, engine_used = _build_base_contiguity(gdf, base_contiguity)
    island_idxs = [i for i in range(n) if len(base_nbrs.get(i, ())) == 0]
    islands_detected = [ids[i] for i in island_idxs]

    centroids = gdf.geometry.centroid
    coords = np.column_stack([centroids.x.to_numpy(dtype=np.float64), centroids.y.to_numpy(dtype=np.float64)])
    tree = cKDTree(coords)

    final_nbrs: dict[int, list[int]] = {i: list(base_nbrs.get(i, ())) for i in range(n)}
    final_method = str(base_contiguity)
    bw_or_k: float | int | None = None
    inc_curve: list[dict[str, Any]] = []
    policy_note = "no_islands_kept_base"

    def _build_knn(k_val: int) -> dict[int, list[int]]:
        k_eff = max(1, min(int(k_val), n - 1))
        _dists, idxs = tree.query(coords, k=k_eff + 1)
        out: dict[int, list[int]] = {}
        for i in range(n):
            row = [int(j) for j in np.atleast_1d(idxs[i]).tolist() if int(j) != i][:k_eff]
            out[i] = row
        return out

    def _build_queen_plus_knn(k_isl: int) -> dict[int, list[int]]:
        k_eff = max(1, min(int(k_isl), n - 1))
        out: dict[int, set[int]] = {i: set(base_nbrs.get(i, ())) for i in range(n)}
        _dists, idxs = tree.query(coords, k=k_eff + 1)
        for i in island_idxs:
            nearest = [int(j) for j in np.atleast_1d(idxs[i]).tolist() if int(j) != i][:k_eff]
            for j in nearest:
                out[i].add(j)
                out[j].add(i)
        return {i: sorted(s) for i, s in out.items()}

    def _min_conn_dist() -> float:
        d2, _ = tree.query(coords, k=2)
        return float(np.max(d2[:, 1])) * 1.001

    def _build_dist_band(radius: float) -> dict[int, list[int]]:
        ball = tree.query_ball_point(coords, r=float(radius))
        return {i: [int(j) for j in ball[i] if int(j) != i] for i in range(n)}

    # 2) 若存在孤岛且策略非 keep，按规则切换无孤岛权重
    if island_idxs and island_policy != "keep":
        if island_policy == "knn":
            k_eff = max(1, min(int(knn_k), n - 1))
            final_nbrs = _build_knn(k_eff)
            final_method = "knn"
            bw_or_k = k_eff
            policy_note = "explicit_knn"
        elif island_policy == "queen_plus_knn":
            k_eff = max(1, min(int(island_knn_k), n - 1))
            final_nbrs = _build_queen_plus_knn(k_eff)
            final_method = f"{base_contiguity}_plus_knn"
            bw_or_k = k_eff
            policy_note = "explicit_contiguity_plus_knn"
        elif island_policy == "distance_band_auto":
            d_min = _min_conn_dist()
            final_nbrs = _build_dist_band(d_min)
            final_method = "distance_band"
            bw_or_k = round(d_min, 3)
            policy_note = "explicit_distance_band_min_connected"
        else:
            # auto 策略：若提供 value_field 且 n >= 20，运行增量空间自相关曲线诊断
            d_min = _min_conn_dist()
            chosen_dist_peak: tuple[float, float, dict[int, list[int]]] | None = None
            if value_field is not None and value_field in gdf.columns and n >= 20:
                y_vals = pd.to_numeric(gdf[value_field], errors="coerce").to_numpy(dtype=np.float64)
                if np.all(np.isfinite(y_vals)) and float(np.std(y_vals)) > 1e-12:
                    minx, miny, maxx, maxy = gdf.total_bounds
                    diag_span = math.hypot(maxx - minx, maxy - miny)
                    d_hi = max(d_min * 1.5, min(d_min * 3.0, diag_span * 0.5))
                    bands = np.linspace(d_min, d_hi, 8)
                    for b_dist in bands:
                        cand_n = _build_dist_band(float(b_dist))
                        mean_nb = sum(len(v) for v in cand_n.values()) / n
                        W_cand = _neighbors_to_csr(cand_n, n, row_standardize=True)
                        m_res = _scipy_moran_analytical(y_vals, W_cand, permutations=0)
                        inc_curve.append(
                            {
                                "distance_m": round(float(b_dist), 2),
                                "moran_i": round(m_res["moran_i"], 5),
                                "moran_z": round(m_res["moran_z"], 4),
                                "mean_neighbors": round(mean_nb, 2),
                            }
                        )
                    # 寻找首个显著峰值且未把主陆地压成近完全图（避免离岸远岛拉爆全局带宽）
                    max_allowed_mean_nb = min(0.35 * n, 24.0)
                    for idx_c, pt_c in enumerate(inc_curve):
                        if pt_c["mean_neighbors"] > max_allowed_mean_nb:
                            continue
                        is_local_peak = (
                            (idx_c == 0 or pt_c["moran_z"] >= inc_curve[idx_c - 1]["moran_z"])
                            and (idx_c == len(inc_curve) - 1 or pt_c["moran_z"] >= inc_curve[idx_c + 1]["moran_z"])
                        )
                        if is_local_peak and pt_c["moran_z"] >= 1.96:
                            chosen_dist_peak = (
                                float(pt_c["distance_m"]),
                                float(pt_c["moran_z"]),
                                _build_dist_band(float(pt_c["distance_m"])),
                            )
                            break

            if chosen_dist_peak is not None:
                final_nbrs = chosen_dist_peak[2]
                final_method = "distance_band"
                bw_or_k = round(chosen_dist_peak[0], 3)
                policy_note = f"auto_incremental_moran_peak(z={chosen_dist_peak[1]:.2f})"
            elif len(island_idxs) < 0.5 * n:
                # 多数陆地要素有真实邻接（典型如沿海省份+少量离岸海岛）→ 保留陆地邻接 + 对孤岛补对称 KNN
                k_eff = max(1, min(int(island_knn_k), n - 1))
                final_nbrs = _build_queen_plus_knn(k_eff)
                final_method = f"{base_contiguity}_plus_knn"
                bw_or_k = k_eff
                policy_note = "auto_contiguity_plus_island_knn"
            else:
                k_eff = max(1, min(int(knn_k), n - 1))
                final_nbrs = _build_knn(k_eff)
                final_method = "knn"
                bw_or_k = k_eff
                policy_note = "auto_knn"

    # 3) 构建稀疏权重矩阵与 libpysal.weights.W 对象
    W_bin = _neighbors_to_csr(final_nbrs, n, row_standardize=False)
    W_final = _neighbors_to_csr(final_nbrs, n, row_standardize=bool(row_standardize))
    w_libpysal = _make_libpysal_w(final_nbrs, n, transform=("R" if row_standardize else "B"))
    if w_libpysal is not None:
        engine_used = "pysal"

    cardinalities = [len(final_nbrs.get(i, ())) for i in range(n)]
    min_nb = min(cardinalities) if cardinalities else 0
    max_nb = max(cardinalities) if cardinalities else 0
    mean_nb = sum(cardinalities) / max(n, 1)
    remaining_islands = [ids[i] for i, c in enumerate(cardinalities) if c == 0]

    # 4) 内建不变量
    diag_nnz = int(np.count_nonzero(W_final.diagonal()))
    row_sums = np.asarray(W_final.sum(axis=1), dtype=np.float64).ravel()
    non_isl_mask = np.array(cardinalities, dtype=np.int64) > 0
    max_row_sum_err = (
        float(np.max(np.abs(row_sums[non_isl_mask] - 1.0)))
        if (row_standardize and np.any(non_isl_mask))
        else 0.0
    )

    invariants: list[InvariantCheck] = [
        InvariantCheck(
            name="no_self_neighbors_in_contiguity",
            passed=(diag_nnz == 0),
            severity="blocking",
            blocking_code="CONSERVATION_OR_AREA_VIOLATION",
            claimed=0,
            measured=diag_nnz,
        ),
    ]
    if island_policy != "keep":
        invariants.append(
            InvariantCheck(
                name="zero_islands_after_fix",
                passed=(min_nb >= 1),
                severity="blocking",
                blocking_code="TOPOLOGY_OVERLAP_UNHANDLED",
                claimed=">= 1 neighbor",
                measured=min_nb,
                detail="" if min_nb >= 1 else f"仍残留孤岛: {remaining_islands[:10]}",
            )
        )
    if row_standardize:
        invariants.append(
            InvariantCheck(
                name="row_weights_sum_to_one",
                passed=(max_row_sum_err <= 1e-9),
                severity="blocking",
                blocking_code="CONSERVATION_OR_AREA_VIOLATION",
                claimed=1.0,
                measured=round(1.0 - max_row_sum_err, 12),
                tol=1e-9,
            )
        )

    diagnostics: dict[str, Any] = {
        "feature_count": n,
        "crs": crs_str,
        "was_reprojected": was_reprojected,
        "base_contiguity": base_contiguity,
        "island_policy": island_policy,
        "policy_note": policy_note,
        "islands_detected": islands_detected,
        "islands_count": len(islands_detected),
        "remaining_islands": remaining_islands,
        "weights_method": final_method,
        "bandwidth_or_k": bw_or_k,
        "row_standardize": bool(row_standardize),
        "min_neighbors": int(min_nb),
        "max_neighbors": int(max_nb),
        "mean_neighbors": round(float(mean_nb), 4),
    }
    if inc_curve:
        diagnostics["incremental_moran_curve"] = inc_curve

    res = PrimitiveResult(
        ok=True,
        primitive_id="c3.optimal_spatial_weights",
        family="C3",
        engine_used=engine_used,
        outputs={},
        diagnostics=diagnostics,
        invariants_checked=invariants,
        provenance_ops=[
            {
                "op": "optimal_spatial_weights",
                "src_path": normalize_output_path(vp, ws),
                "target_crs": crs_str,
                "domain_facts": {
                    "spatial_stats_params": {
                        "islands_detected": islands_detected,
                        "weights_method": final_method,
                        "bandwidth_or_k": bw_or_k,
                    }
                },
            }
        ],
    )
    res._weights_bundle = {  # type: ignore[attr-defined]
        "neighbors": final_nbrs,
        "w_libpysal": w_libpysal,
        "w_bin_csr": W_bin,
        "w_csr": W_final,
        "ids": ids,
        "crs": crs_str,
        "islands_detected": islands_detected,
        "weights_method": final_method,
        "bandwidth_or_k": bw_or_k,
    }
    return res


# ===================================================================== (2) moran_gi_fdr


@primitive_entry("c3.moran_gi_fdr", "C3", default_engine="pysal")
def moran_gi_fdr(
    vector_path: str | Path,
    value_field: str,
    out_vector: str | Path,
    *,
    id_field: str | None = None,
    weights_result: PrimitiveResult | Any | None = None,
    weights_kwargs: Mapping[str, Any] | None = None,
    fdr_method: Literal["bh", "by", "bonferroni", "none"] = "bh",
    alpha: float = 0.05,
    permutations: int = 999,
    seed: int = 42,
    out_diag_json: str | Path | None = None,
    cross_check: bool = False,
    workspace: str | Path | None = None,
) -> PrimitiveResult:
    """全局 Moran's I + 局部 Getis-Ord Gi*（含自身像元）+ 多重检验 FDR 校正。"""
    try:
        import geopandas as gpd
        import numpy as np
        import pandas as pd
        from scipy import stats
    except ModuleNotFoundError as exc:
        return missing_dependency_result("c3.moran_gi_fdr", "C3", [getattr(exc, "name", None) or "scipy"])

    ws = resolve_workspace(workspace)
    vp = Path(vector_path)
    if not vp.is_file() and not vp.is_absolute() and ws is not None and (ws / vp).is_file():
        vp = ws / vp
    out_p = Path(out_vector)
    if not vp.is_file():
        return PrimitiveResult(
            ok=False,
            primitive_id="c3.moran_gi_fdr",
            family="C3",
            engine_used="pysal",
            error={"type": "FileNotFoundError", "message": f"矢量文件不存在: {vp}"},
        )

    gdf = gpd.read_file(vp).reset_index(drop=True)
    if value_field not in gdf.columns:
        return PrimitiveResult(
            ok=False,
            primitive_id="c3.moran_gi_fdr",
            family="C3",
            engine_used="pysal",
            error={"type": "KeyError", "message": f"图层缺少数值字段 {value_field!r}"},
        )
    y = pd.to_numeric(gdf[value_field], errors="coerce").to_numpy(dtype=np.float64)
    if not np.all(np.isfinite(y)):
        bad_cnt = int(np.count_nonzero(~np.isfinite(y)))
        return PrimitiveResult(
            ok=False,
            primitive_id="c3.moran_gi_fdr",
            family="C3",
            engine_used="pysal",
            error={"type": "InvalidValues", "message": f"字段 {value_field!r} 存在 {bad_cnt} 个 NaN/Inf 缺失值，请先显式清洗"},
        )

    # 1) 解析或自动构建无孤岛空间权重
    if weights_result is None:
        w_kw = dict(weights_kwargs or {})
        for dup_k in ("vector_path", "id_field", "value_field"):
            w_kw.pop(dup_k, None)
        w_kw.setdefault("workspace", None)
        w_res = optimal_spatial_weights(vp, id_field=id_field, value_field=value_field, **w_kw)
        if not w_res.ok:
            return PrimitiveResult(
                ok=False,
                primitive_id="c3.moran_gi_fdr",
                family="C3",
                engine_used="pysal",
                error=w_res.error,
                invariants_checked=list(w_res.invariants_checked),
            )
        wb = getattr(w_res, "_weights_bundle")
    elif isinstance(weights_result, PrimitiveResult) and hasattr(weights_result, "_weights_bundle"):
        wb = getattr(weights_result, "_weights_bundle")
    elif isinstance(weights_result, Mapping) and "w_bin_csr" in weights_result:
        wb = dict(weights_result)
    else:
        return PrimitiveResult(
            ok=False,
            primitive_id="c3.moran_gi_fdr",
            family="C3",
            engine_used="pysal",
            error={"type": "TypeError", "message": "weights_result 需为 optimal_spatial_weights 返回的 PrimitiveResult"},
        )

    n = len(y)
    neighbors = wb["neighbors"]
    W_bin = wb["w_bin_csr"]
    W_row = wb["w_csr"]
    ids = wb["ids"]
    islands_detected = list(wb.get("islands_detected") or [])
    weights_method = str(wb.get("weights_method") or "unknown")

    # 2) 主引擎 pysal (libpysal + esda + statsmodels) vs 独立解析引擎 scipy_pure
    def _run_pysal() -> dict[str, Any] | None:
        try:
            import esda
            from statsmodels.stats.multitest import multipletests
        except ModuleNotFoundError:
            return None
        w_r = _make_libpysal_w(neighbors, n, transform="R")
        w_b = _make_libpysal_w(neighbors, n, transform="B")
        if w_r is None or w_b is None:
            return None
        np.random.seed(int(seed))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            mi = esda.Moran(y, w_r, permutations=int(permutations))
            gl = esda.G_Local(y, w_b, transform="B", star=True, permutations=0)
        gi_z = np.asarray(gl.Zs, dtype=np.float64)
        gi_p_raw = np.clip(2.0 * stats.norm.sf(np.abs(gi_z)), 0.0, 1.0)
        if fdr_method == "none":
            gi_p_fdr = gi_p_raw.copy()
        else:
            sm_map = {"bh": "fdr_bh", "by": "fdr_by", "bonferroni": "bonferroni"}
            _rej, p_adj, _, _ = multipletests(gi_p_raw, alpha=float(alpha), method=sm_map[fdr_method])
            gi_p_fdr = np.clip(np.asarray(p_adj, dtype=np.float64), 0.0, 1.0)
        return {
            "moran_i": float(mi.I),
            "moran_ei": float(mi.EI),
            "moran_z": float(mi.z_norm),
            "moran_p_norm": float(mi.p_norm),
            "moran_p_sim": float(mi.p_sim) if permutations > 0 else float(mi.p_norm),
            "gi_z": gi_z,
            "gi_p_raw": gi_p_raw,
            "gi_p_fdr": gi_p_fdr,
        }

    def _run_scipy_pure() -> dict[str, Any]:
        m_dict = _scipy_moran_analytical(y, W_row, permutations=int(permutations), seed=int(seed))
        gi_z, gi_p_raw = _scipy_gi_star(y, W_bin)
        gi_p_fdr = _scipy_fdr_adjust(gi_p_raw, method=fdr_method)
        return {
            **m_dict,
            "gi_z": gi_z,
            "gi_p_raw": gi_p_raw,
            "gi_p_fdr": gi_p_fdr,
        }

    warnings_list: list[str] = []
    primary = _run_pysal()
    if primary is not None:
        engine_used = "pysal"
    else:
        warnings_list.append("未安装 esda/statsmodels，moran_gi_fdr 自动切换至 scipy_pure 解析引擎。")
        primary = _run_scipy_pure()
        engine_used = "scipy_pure"

    gi_z = primary["gi_z"]
    gi_p_raw = primary["gi_p_raw"]
    gi_p_fdr = primary["gi_p_fdr"]

    clusters = [
        "hotspot" if (gi_z[i] > 0.0 and gi_p_fdr[i] < float(alpha)) else (
            "coldspot" if (gi_z[i] < 0.0 and gi_p_fdr[i] < float(alpha)) else "not_significant"
        )
        for i in range(n)
    ]
    raw_clusters = [
        "hotspot" if (gi_z[i] > 0.0 and gi_p_raw[i] < float(alpha)) else (
            "coldspot" if (gi_z[i] < 0.0 and gi_p_raw[i] < float(alpha)) else "not_significant"
        )
        for i in range(n)
    ]

    n_raw_sig = sum(1 for c in raw_clusters if c != "not_significant")
    n_fdr_sig = sum(1 for c in clusters if c != "not_significant")
    n_hot = sum(1 for c in clusters if c == "hotspot")
    n_cold = sum(1 for c in clusters if c == "coldspot")
    hotspot_ids = [ids[i] for i, c in enumerate(clusters) if c == "hotspot"]
    coldspot_ids = [ids[i] for i, c in enumerate(clusters) if c == "coldspot"]

    out_gdf = gdf.copy()
    out_gdf["gi_z"] = np.round(gi_z, 6)
    out_gdf["gi_p_raw"] = np.round(gi_p_raw, 8)
    out_gdf["gi_p_fdr"] = np.round(gi_p_fdr, 8)
    out_gdf["cluster"] = clusters
    _write_vector(out_gdf, out_p)
    outputs: dict[str, str] = {"result_vector": normalize_output_path(out_p, ws)}

    # 3) 内建物理/统计不变量
    zero_nan_ok = bool(
        np.all(np.isfinite(gi_z)) and np.all(np.isfinite(gi_p_raw)) and np.all(np.isfinite(gi_p_fdr))
    )
    p_bounds_ok = bool(
        zero_nan_ok
        and float(np.min(gi_p_raw)) >= -1e-12
        and float(np.max(gi_p_fdr)) <= 1.0 + 1e-12
        and bool(np.all(gi_p_fdr + 1e-12 >= gi_p_raw))
        and n_fdr_sig <= n_raw_sig
    )
    mi_val = float(primary["moran_i"])
    moran_ok = bool(math.isfinite(mi_val) and -1.5 <= mi_val <= 1.5)

    invariants = [
        InvariantCheck(
            name="zero_nan_gi_scores",
            passed=zero_nan_ok,
            severity="blocking",
            blocking_code="CONSERVATION_OR_AREA_VIOLATION",
            measured=zero_nan_ok,
        ),
        InvariantCheck(
            name="p_value_bounds_and_fdr_monotonicity",
            passed=p_bounds_ok,
            severity="blocking",
            blocking_code="CONSERVATION_OR_AREA_VIOLATION",
            claimed=f"n_fdr_sig <= n_raw_sig ({n_raw_sig})",
            measured=n_fdr_sig,
        ),
        InvariantCheck(
            name="moran_i_finite",
            passed=moran_ok,
            severity="blocking",
            blocking_code="CONSERVATION_OR_AREA_VIOLATION",
            claimed="[-1.5, 1.5]",
            measured=round(mi_val, 6),
        ),
    ]

    # 4) 双引擎独立交叉校验（pysal vs scipy_pure）
    cc = CrossCheckReport(enabled=bool(cross_check), tolerance=1e-5)
    if cross_check:
        sec_engine = "scipy_pure" if engine_used == "pysal" else "pysal"
        sec = _run_scipy_pure() if sec_engine == "scipy_pure" else _run_pysal()
        if sec is None:
            cc.primary_engine = engine_used
            cc.secondary_engine = sec_engine
            cc.skipped_reason = "secondary_engine_unavailable"
            cc.passed = True
        else:
            z_diff = float(np.max(np.abs(gi_z - sec["gi_z"])))
            p_diff = float(np.max(np.abs(gi_p_fdr - sec["gi_p_fdr"])))
            hot_p = {ids[i] for i in range(n) if gi_z[i] > 0.0 and gi_p_fdr[i] < float(alpha)}
            hot_s = {ids[i] for i in range(n) if sec["gi_z"][i] > 0.0 and sec["gi_p_fdr"][i] < float(alpha)}
            union = hot_p | hot_s
            jaccard = (len(hot_p & hot_s) / len(union)) if union else 1.0
            cc = CrossCheckReport(
                enabled=True,
                primary_engine=engine_used,
                secondary_engine=sec_engine,
                metric_name="gi_z_max_abs_diff_and_hotspot_jaccard",
                primary_value={"moran_i": round(mi_val, 6), "n_hot": len(hot_p)},
                secondary_value={"moran_i": round(float(sec["moran_i"]), 6), "n_hot": len(hot_s)},
                max_rel_diff=round(1.0 - jaccard, 8),
                max_abs_diff=float(z_diff),
                tolerance=1e-5,
                passed=bool(z_diff < 1e-5 and p_diff < 1e-5 and jaccard == 1.0),
                detail=f"max|Δz|={z_diff:.2e}, max|Δp_fdr|={p_diff:.2e}, hotspot_jaccard={jaccard:.4f}",
            )

    diagnostics: dict[str, Any] = {
        "feature_count": n,
        "value_field": value_field,
        "weights_method": weights_method,
        "islands_detected": islands_detected,
        "fdr_method": fdr_method,
        "alpha": float(alpha),
        "moran_i": round(mi_val, 6),
        "moran_ei": round(float(primary["moran_ei"]), 6),
        "moran_z": round(float(primary["moran_z"]), 6),
        "moran_p_norm": round(float(primary["moran_p_norm"]), 8),
        "moran_p_sim": round(float(primary["moran_p_sim"]), 8),
        "n_raw_sig": n_raw_sig,
        "n_fdr_sig": n_fdr_sig,
        "n_hotspots": n_hot,
        "n_coldspots": n_cold,
        "hotspot_ids": hotspot_ids,
        "coldspot_ids": coldspot_ids,
    }
    if out_diag_json is not None:
        dj = Path(out_diag_json)
        dj.parent.mkdir(parents=True, exist_ok=True)
        dj.write_text(json.dumps(diagnostics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        outputs["diagnostics"] = normalize_output_path(dj, ws)

    return PrimitiveResult(
        ok=True,
        primitive_id="c3.moran_gi_fdr",
        family="C3",
        engine_used=engine_used,
        cross_check=cc,
        outputs=outputs,
        diagnostics=diagnostics,
        invariants_checked=invariants,
        provenance_ops=[
            {
                "op": "moran_gi_fdr",
                "src_path": normalize_output_path(vp, ws),
                "dst_path": outputs["result_vector"],
                "domain_facts": {
                    "spatial_stats_params": {
                        "islands_detected": islands_detected,
                        "weights_method": weights_method,
                        "fdr_method": fdr_method,
                        "n_raw_sig": n_raw_sig,
                        "n_fdr_sig": n_fdr_sig,
                    }
                },
            }
        ],
        warnings=warnings_list,
    )


# ===================================================================== (3) kriging_with_diagnostics


def _variogram_eval(model: str, h: Any, params: Mapping[str, float]) -> Any:
    """标准半变异函数求值（与 PyKrige 定义严格对齐：spherical / exponential / gaussian / linear）。"""
    import numpy as np

    h_arr = np.asarray(h, dtype=np.float64)
    nug = max(float(params["nugget"]), 0.0)
    if model == "linear":
        slope = max(float(params["slope"]), 0.0)
        return np.where(h_arr > 0.0, nug + slope * h_arr, 0.0)
    psill = max(float(params["psill"]), 1e-12)
    rng = max(float(params["range"]), 1e-9)
    if model == "spherical":
        u = np.minimum(h_arr / rng, 1.0)
        val = nug + psill * (1.5 * u - 0.5 * u * u * u)
    elif model == "exponential":
        val = nug + psill * (1.0 - np.exp(-3.0 * h_arr / rng))
    else:  # gaussian（与 PyKrige 一致：s = 4/7 * range，或 exp(-3*(h/r)^2)）
        val = nug + psill * (1.0 - np.exp(-((h_arr / (rng * (4.0 / 7.0))) ** 2)))
    return np.where(h_arr > 0.0, val, 0.0)


def _ok_matrix_and_loocv(
    dist_mat: Any,
    z_work: Any,
    model: str,
    params: Mapping[str, float],
) -> tuple[Any, Any, Any, float]:
    """用协方差增广普通克里金矩阵与 Dubrule (1983) 恒等式求精确 LOOCV 预测值与方差。"""
    import numpy as np

    n = len(z_work)
    gamma = _variogram_eval(model, dist_mat, params)
    # 协方差形式 C = pseudo_sill - gamma（对 linear 亦完全精确，因 sum(lambda)=1 消去常数）
    pseudo_sill = (
        max(float(params["nugget"]) + float(params["psill"]), float(np.max(gamma)))
        if model != "linear"
        else float(np.max(gamma)) + 1.0
    )
    pseudo_sill = max(pseudo_sill, 1e-9)
    C = pseudo_sill - gamma
    np.fill_diagonal(C, pseudo_sill + max(1e-10 * pseudo_sill, 1e-12))

    K = np.zeros((n + 1, n + 1), dtype=np.float64)
    K[:n, :n] = C
    K[:n, n] = 1.0
    K[n, :n] = 1.0
    K[n, n] = 0.0

    try:
        K_inv = np.linalg.inv(K)
    except np.linalg.LinAlgError:
        K_inv = np.linalg.pinv(K)

    z_aug = np.zeros(n + 1, dtype=np.float64)
    z_aug[:n] = z_work
    alpha_vec = K_inv @ z_aug
    diag_q = np.diag(K_inv)[:n]
    safe_q = np.where(np.abs(diag_q) > 1e-14, diag_q, 1e-14)
    mu_loo = z_work - alpha_vec[:n] / safe_q
    var_loo = np.where(diag_q > 1e-14, 1.0 / safe_q, float(np.var(z_work)))
    var_loo = np.maximum(var_loo, 0.0)
    return K_inv, mu_loo, var_loo, pseudo_sill


def _scipy_fit_variogram(dist_mat: Any, z_work: Any, model: str, nlags: int) -> dict[str, float]:
    """纯 SciPy 经验半变异函数分箱与加权最小二乘参数拟合。"""
    import numpy as np
    from scipy.optimize import least_squares

    n = len(z_work)
    iu, ju = np.triu_indices(n, k=1)
    d_pairs = dist_mat[iu, ju]
    sv_pairs = 0.5 * ((z_work[iu] - z_work[ju]) ** 2)
    max_d = float(np.max(d_pairs)) if d_pairs.size else 1.0
    var_z = max(float(np.var(z_work)), 1e-9)

    edges = np.linspace(0.0, max_d * 1.0001, max(4, int(nlags)) + 1)
    lags_h: list[float] = []
    lags_g: list[float] = []
    lags_w: list[float] = []
    for k in range(len(edges) - 1):
        m = (d_pairs >= edges[k]) & (d_pairs < edges[k + 1])
        cnt = int(np.count_nonzero(m))
        if cnt > 0:
            lags_h.append(float(np.mean(d_pairs[m])))
            lags_g.append(float(np.mean(sv_pairs[m])))
            lags_w.append(math.sqrt(cnt))
    if len(lags_h) < 2:
        if model == "linear":
            return {"slope": var_z / max(max_d, 1e-6), "nugget": 0.05 * var_z, "psill": var_z, "sill": 1.05 * var_z, "range": max_d}
        return {"psill": 0.95 * var_z, "range": 0.5 * max_d, "nugget": 0.05 * var_z, "sill": var_z}

    lh = np.asarray(lags_h, dtype=np.float64)
    lg = np.asarray(lags_g, dtype=np.float64)
    lw = np.asarray(lags_w, dtype=np.float64)

    if model == "linear":
        def _res_lin(p: Any) -> Any:
            return lw * ((p[1] + p[0] * lh) - lg)

        x0 = np.array([var_z / max(max_d, 1e-6), 0.05 * var_z], dtype=np.float64)
        sol = least_squares(_res_lin, x0, bounds=([0.0, 0.0], [np.inf, np.inf]))
        slope, nug = float(sol.x[0]), float(sol.x[1])
        psill = max(slope * max_d, 1e-9)
        return {"slope": slope, "nugget": nug, "psill": psill, "sill": nug + psill, "range": max_d}

    def _res_m(p: Any) -> Any:
        pred = _variogram_eval(model, lh, {"psill": p[0], "range": p[1], "nugget": p[2]})
        return lw * (pred - lg)

    x0 = np.array([0.85 * var_z, 0.5 * max_d, 0.1 * var_z], dtype=np.float64)
    lb = np.array([1e-9, max(1e-3, 0.02 * max_d), 0.0], dtype=np.float64)
    ub = np.array([max(20.0 * var_z, 1e-3), max(3.0 * max_d, 1.0), max(5.0 * var_z, 1e-3)], dtype=np.float64)
    x0 = np.clip(x0, lb, ub)
    sol = least_squares(_res_m, x0, bounds=(lb, ub))
    psill, rng, nug = float(sol.x[0]), float(sol.x[1]), float(sol.x[2])
    return {"psill": psill, "range": rng, "nugget": nug, "sill": psill + nug}


def _scipy_predict_grid(
    pts_xy: Any,
    z_work: Any,
    K_inv: Any,
    pseudo_sill: float,
    model: str,
    params: Mapping[str, float],
    gx: Any,
    gy: Any,
) -> tuple[Any, Any]:
    """用已分解的增广克里金逆矩阵分块预测规则格网均值与方差（零 OOM）。"""
    import numpy as np
    from scipy.spatial.distance import cdist

    n = len(z_work)
    nx_g, ny_g = len(gx), len(gy)
    xx, yy = np.meshgrid(gx, gy)  # shape (ny_g, nx_g)
    targets = np.column_stack([xx.ravel(), yy.ravel()])
    m_tot = len(targets)

    z_aug = np.zeros(n + 1, dtype=np.float64)
    z_aug[:n] = z_work
    weights_z = K_inv @ z_aug  # (n+1,)

    pred_flat = np.empty(m_tot, dtype=np.float64)
    var_flat = np.empty(m_tot, dtype=np.float64)
    chunk = 1024
    for s0 in range(0, m_tot, chunk):
        s1 = min(m_tot, s0 + chunk)
        d_blk = cdist(targets[s0:s1], pts_xy)  # (b, n)
        c_blk = pseudo_sill - _variogram_eval(model, d_blk, params)
        rhs = np.ones((s1 - s0, n + 1), dtype=np.float64)
        rhs[:, :n] = c_blk
        # pred = rhs @ (K_inv @ z_aug)
        pred_flat[s0:s1] = rhs @ weights_z
        # var = C(0) - sum_i rhs_i * (K_inv @ rhs^T)_i
        sol_blk = rhs @ K_inv  # (b, n+1)
        var_blk = pseudo_sill - np.sum(rhs * sol_blk, axis=1)
        var_flat[s0:s1] = np.maximum(var_blk, 0.0)

    return pred_flat.reshape((ny_g, nx_g)), var_flat.reshape((ny_g, nx_g))


@primitive_entry("c3.kriging_with_diagnostics", "C3", default_engine="pykrige")
def kriging_with_diagnostics(
    points_path: str | Path,
    value_field: str,
    out_pred_raster: str | Path,
    out_stderr_raster: str | Path,
    *,
    grid_resolution_m: float,
    bounds: tuple[float, float, float, float] | None = None,
    mask_polygon: str | Path | None = None,
    target_crs: int | str | None = None,
    candidate_models: Sequence[Literal["spherical", "exponential", "gaussian", "linear"]] = ("spherical", "exponential", "gaussian"),
    transform: Literal["auto", "none", "log"] = "auto",
    skew_threshold: float = 1.5,
    non_negative: bool = True,
    nlags: int = 8,
    idw_power: float = 2.0,
    out_diag_json: str | Path | None = None,
    cross_check: bool = False,
    workspace: str | Path | None = None,
) -> PrimitiveResult:
    """普通克里金插值与全量地统计诊断（自动偏度对数变换 + 多模型 LOOCV 择优 + IDW 对照 + 预测方差栅格）。"""
    try:
        import geopandas as gpd
        import numpy as np
        import pandas as pd
        from rasterio.transform import from_origin
        from scipy import stats
        from scipy.spatial.distance import cdist
    except ModuleNotFoundError as exc:
        return missing_dependency_result("c3.kriging_with_diagnostics", "C3", [getattr(exc, "name", None) or "scipy"])

    ws = resolve_workspace(workspace)
    pp = Path(points_path)
    pred_p = Path(out_pred_raster)
    se_p = Path(out_stderr_raster)
    if not pp.is_file():
        return PrimitiveResult(
            ok=False,
            primitive_id="c3.kriging_with_diagnostics",
            family="C3",
            engine_used="pykrige",
            error={"type": "FileNotFoundError", "message": f"监测点文件不存在: {pp}"},
        )
    if float(grid_resolution_m) <= 0.0:
        return PrimitiveResult(
            ok=False,
            primitive_id="c3.kriging_with_diagnostics",
            family="C3",
            engine_used="pykrige",
            error={"type": "ValueError", "message": f"grid_resolution_m 必须为正数: {grid_resolution_m}"},
        )

    # 1) 读取并投影监测点，清洗缺失值与聚合重合坐标
    if pp.suffix.lower() == ".csv":
        from shapely.geometry import Point

        df = pd.read_csv(pp)
        x_col = _find_col(df.columns, None, ("x", "easting", "utm_e", "lon", "longitude", "lng"))
        y_col = _find_col(df.columns, None, ("y", "northing", "utm_n", "lat", "latitude"))
        if x_col is None or y_col is None:
            return PrimitiveResult(
                ok=False,
                primitive_id="c3.kriging_with_diagnostics",
                family="C3",
                engine_used="pykrige",
                error={"type": "ValueError", "message": f"点表 CSV 缺少坐标列: {list(df.columns)}"},
            )
        xs_c = pd.to_numeric(df[x_col], errors="coerce")
        ys_c = pd.to_numeric(df[y_col], errors="coerce")
        keep = xs_c.notna() & ys_c.notna()
        df = df.loc[keep].copy().reset_index(drop=True)
        in_crs = target_crs or ("EPSG:4326" if (float(xs_c.abs().max()) <= 180.0 and float(ys_c.abs().max()) <= 90.0) else None)
        gdf_raw = gpd.GeoDataFrame(df, geometry=[Point(float(x), float(y)) for x, y in zip(xs_c[keep], ys_c[keep])], crs=in_crs)
    else:
        gdf_raw = gpd.read_file(pp)

    if value_field not in gdf_raw.columns:
        return PrimitiveResult(
            ok=False,
            primitive_id="c3.kriging_with_diagnostics",
            family="C3",
            engine_used="pykrige",
            error={"type": "KeyError", "message": f"点图层缺少字段 {value_field!r}"},
        )

    gdf, crs_str, was_reprojected = _ensure_metric_gdf(gdf_raw, target_crs=target_crs)
    vals_num = pd.to_numeric(gdf[value_field], errors="coerce").to_numpy(dtype=np.float64)
    valid_pts = np.isfinite(vals_num) & (~gdf.geometry.isna().to_numpy()) & (~gdf.geometry.is_empty.to_numpy())
    gdf = gdf.loc[valid_pts].reset_index(drop=True)
    vals_num = vals_num[valid_pts]

    if len(vals_num) < 4:
        return PrimitiveResult(
            ok=False,
            primitive_id="c3.kriging_with_diagnostics",
            family="C3",
            engine_used="pykrige",
            error={"type": "InsufficientSamples", "message": f"有效样本点不足 4 个（当前 {len(vals_num)} 个）"},
        )

    raw_xy = np.column_stack(
        [
            [float(g.centroid.x) for g in gdf.geometry],
            [float(g.centroid.y) for g in gdf.geometry],
        ]
    )
    # 聚合完全重合坐标（防止克里金矩阵奇异）
    coord_buckets: dict[tuple[int, int], list[tuple[float, float, float]]] = {}
    for (xi, yi), zi in zip(raw_xy, vals_num):
        key = (int(round(xi * 1e3)), int(round(yi * 1e3)))
        coord_buckets.setdefault(key, []).append((float(xi), float(yi), float(zi)))
    dup_merged = len(vals_num) - len(coord_buckets)
    pts_x = np.array([sum(p[0] for p in grp) / len(grp) for grp in coord_buckets.values()], dtype=np.float64)
    pts_y = np.array([sum(p[1] for p in grp) / len(grp) for grp in coord_buckets.values()], dtype=np.float64)
    z_orig = np.array([sum(p[2] for p in grp) / len(grp) for grp in coord_buckets.values()], dtype=np.float64)
    pts_xy = np.column_stack([pts_x, pts_y])
    n_pts = len(z_orig)

    # 2) 偏度/异常值诊断与自动对数变换
    skew_val = float(stats.skew(z_orig)) if float(np.std(z_orig)) > 1e-12 else 0.0
    kurt_val = float(stats.kurtosis(z_orig)) if float(np.std(z_orig)) > 1e-12 else 0.0
    q1, q3 = float(np.percentile(z_orig, 25)), float(np.percentile(z_orig, 75))
    iqr = q3 - q1
    iqr_outliers = int(np.count_nonzero((z_orig < q1 - 1.5 * iqr) | (z_orig > q3 + 1.5 * iqr)))
    med_z = float(np.median(z_orig))
    mad_z = float(np.median(np.abs(z_orig - med_z)))
    mad_outliers = int(np.count_nonzero(np.abs(z_orig - med_z) > 3.5 * 1.4826 * mad_z)) if mad_z > 1e-12 else 0

    if transform == "log" and float(np.min(z_orig)) < 0.0:
        return PrimitiveResult(
            ok=False,
            primitive_id="c3.kriging_with_diagnostics",
            family="C3",
            engine_used="pykrige",
            error={"type": "ValueError", "message": "数据含负值，无法应用对数变换"},
        )
    use_log = (transform == "log") or (
        transform == "auto" and skew_val > float(skew_threshold) and float(np.min(z_orig)) >= 0.0
    )
    log_eps = 0.0
    if use_log:
        pos = z_orig[z_orig > 0.0]
        if float(np.min(z_orig)) <= 0.0:
            log_eps = (1e-3 * float(np.median(pos))) if pos.size > 0 else 1e-6
        z_work = np.log(z_orig + log_eps)
        transform_applied = "log"
    else:
        z_work = z_orig.copy()
        transform_applied = "none"

    max_log_var = min(max(float(np.var(z_work)) * 4.0, 2.0), 10.0) if use_log else 0.0

    def _back_transform(mu_w: Any, var_w: Any) -> tuple[Any, Any]:
        v_pos = np.maximum(np.asarray(var_w, dtype=np.float64), 0.0)
        mu_a = np.asarray(mu_w, dtype=np.float64)
        if use_log:
            v_c = np.minimum(v_pos, max_log_var)
            pred_o = np.exp(mu_a + 0.5 * v_c) - log_eps
            se_o = np.sqrt(np.maximum(0.0, (np.exp(v_c) - 1.0) * np.exp(2.0 * mu_a + v_c)))
        else:
            pred_o = mu_a
            se_o = np.sqrt(v_pos)
        if non_negative:
            pred_o = np.maximum(pred_o, 0.0)
        return pred_o, np.maximum(se_o, 0.0)

    # 3) 距离矩阵与 IDW 基线原尺度 LOOCV
    dist_mat = cdist(pts_xy, pts_xy)
    with np.errstate(divide="ignore"):
        w_idw = np.where(dist_mat > 0.0, 1.0 / (np.where(dist_mat > 0.0, dist_mat, 1.0) ** float(idw_power)), 0.0)
    idw_den = np.sum(w_idw, axis=1)
    pred_idw = np.where(idw_den > 0.0, (w_idw @ z_orig) / np.where(idw_den > 0.0, idw_den, 1.0), float(np.mean(z_orig)))
    idw_rmse = float(np.sqrt(np.mean((pred_idw - z_orig) ** 2)))
    idw_mae = float(np.mean(np.abs(pred_idw - z_orig)))

    def _eval_metrics(pred_o: Any) -> dict[str, float]:
        err = pred_o - z_orig
        rmse = float(np.sqrt(np.mean(err * err)))
        mae = float(np.mean(np.abs(err)))
        ss_tot = float(np.sum((z_orig - float(np.mean(z_orig))) ** 2))
        r2 = (1.0 - float(np.sum(err * err)) / ss_tot) if ss_tot > 1e-12 else 0.0
        return {"loocv_rmse": rmse, "loocv_mae": mae, "loocv_r2": r2}

    # 4) 网格坐标与可选掩膜准备
    res_m = float(grid_resolution_m)
    mask_gdf = None
    if mask_polygon is not None and Path(mask_polygon).is_file():
        mask_gdf = gpd.read_file(mask_polygon)
        if gdf.crs is not None and mask_gdf.crs is not None and mask_gdf.crs != gdf.crs:
            mask_gdf = mask_gdf.to_crs(gdf.crs)
    if bounds is not None:
        minx, miny, maxx, maxy = (float(bounds[0]), float(bounds[1]), float(bounds[2]), float(bounds[3]))
    elif mask_gdf is not None and len(mask_gdf) > 0:
        minx, miny, maxx, maxy = [float(v) for v in mask_gdf.total_bounds]
    else:
        minx, maxx = float(np.min(pts_x)) - res_m, float(np.max(pts_x)) + res_m
        miny, maxy = float(np.min(pts_y)) - res_m, float(np.max(pts_y)) + res_m

    w_cols = max(2, int(math.ceil((maxx - minx) / res_m)))
    h_rows = max(2, int(math.ceil((maxy - miny) / res_m)))
    gx = minx + (np.arange(w_cols, dtype=np.float64) + 0.5) * res_m
    # GeoTIFF 北上南下：第 0 行对应 maxy - 0.5*res_m
    gy_north_up = maxy - (np.arange(h_rows, dtype=np.float64) + 0.5) * res_m
    transform_out = from_origin(minx, maxy, res_m, res_m)

    # 5) 多模型拟合与 LOOCV 择优（pykrige 主引擎 vs scipy_pure 独立引擎）
    models = [str(m).strip().lower() for m in candidate_models]
    warnings_list: list[str] = []

    def _fit_all_pykrige() -> tuple[list[dict[str, Any]], dict[str, Any]] | None:
        try:
            from pykrige.ok import OrdinaryKriging
        except ModuleNotFoundError:
            return None
        summaries: list[dict[str, Any]] = []
        artifacts_by_m: dict[str, Any] = {}
        max_d = float(np.max(dist_mat)) if dist_mat.size else 1.0
        for m in models:
            try:
                ok_obj = OrdinaryKriging(
                    pts_x, pts_y, z_work, variogram_model=m, nlags=int(nlags), enable_plotting=False, verbose=False
                )
                raw_p = [float(v) for v in ok_obj.variogram_model_parameters]
                if m == "linear":
                    p_dict = {
                        "slope": max(raw_p[0], 0.0),
                        "nugget": max(raw_p[1], 0.0),
                        "psill": max(raw_p[0] * max_d, 1e-9),
                        "sill": max(raw_p[1], 0.0) + max(raw_p[0] * max_d, 1e-9),
                        "range": max(max_d, 1e-6),
                    }
                else:
                    psill = max(raw_p[0], 1e-9)
                    rng = max(raw_p[1], 1e-6)
                    nug = max(raw_p[2], 0.0)
                    p_dict = {"psill": psill, "range": rng, "nugget": nug, "sill": psill + nug}
                K_inv, mu_loo, var_loo, p_sill = _ok_matrix_and_loocv(dist_mat, z_work, m, p_dict)
                pred_loo, _se_loo = _back_transform(mu_loo, var_loo)
                m_stats = _eval_metrics(pred_loo)
                rec = {
                    "model": m,
                    "nugget": round(p_dict["nugget"], 6),
                    "sill": round(p_dict["sill"], 6),
                    "range": round(p_dict["range"], 4),
                    **{k: round(v, 6) for k, v in m_stats.items()},
                }
                summaries.append(rec)
                artifacts_by_m[m] = {"ok_obj": ok_obj, "params": p_dict, "K_inv": K_inv, "pseudo_sill": p_sill}
            except Exception as exc:
                warnings_list.append(f"pykrige 模型 {m} 拟合失败: {exc}")
        if not summaries:
            return None
        return summaries, artifacts_by_m

    def _fit_all_scipy() -> tuple[list[dict[str, Any]], dict[str, Any]]:
        summaries: list[dict[str, Any]] = []
        artifacts_by_m: dict[str, Any] = {}
        for m in models:
            p_dict = _scipy_fit_variogram(dist_mat, z_work, m, int(nlags))
            K_inv, mu_loo, var_loo, p_sill = _ok_matrix_and_loocv(dist_mat, z_work, m, p_dict)
            pred_loo, _se_loo = _back_transform(mu_loo, var_loo)
            m_stats = _eval_metrics(pred_loo)
            rec = {
                "model": m,
                "nugget": round(p_dict["nugget"], 6),
                "sill": round(p_dict["sill"], 6),
                "range": round(p_dict["range"], 4),
                **{k: round(v, 6) for k, v in m_stats.items()},
            }
            summaries.append(rec)
            artifacts_by_m[m] = {"params": p_dict, "K_inv": K_inv, "pseudo_sill": p_sill}
        return summaries, artifacts_by_m

    pyk_res = _fit_all_pykrige()
    if pyk_res is not None:
        engine_used = "pykrige"
        model_summaries, model_artifacts = pyk_res
    else:
        warnings_list.append("未安装 pykrige，kriging_with_diagnostics 自动切换至 scipy_pure 独立求解器。")
        engine_used = "scipy_pure"
        model_summaries, model_artifacts = _fit_all_scipy()

    best_rec = min(model_summaries, key=lambda r: float(r["loocv_rmse"]))
    best_model = str(best_rec["model"])
    best_art = model_artifacts[best_model]
    best_rmse = float(best_rec["loocv_rmse"])

    # 6) 生成全网预测面与预测标准误差面
    if engine_used == "pykrige" and "ok_obj" in best_art:
        z_grid_w, ss_grid_w = best_art["ok_obj"].execute("grid", gx, gy_north_up)
        z_grid_w = np.asarray(z_grid_w, dtype=np.float64)
        ss_grid_w = np.asarray(ss_grid_w, dtype=np.float64)
    else:
        z_grid_w, ss_grid_w = _scipy_predict_grid(
            pts_xy,
            z_work,
            best_art["K_inv"],
            best_art["pseudo_sill"],
            best_model,
            best_art["params"],
            gx,
            gy_north_up,
        )

    pred_grid, se_grid = _back_transform(z_grid_w, ss_grid_w)

    # 可选多边形掩膜裁剪
    valid_grid = np.isfinite(pred_grid) & np.isfinite(se_grid)
    if mask_gdf is not None and len(mask_gdf) > 0:
        from rasterio.features import geometry_mask

        outside = geometry_mask(list(mask_gdf.geometry), out_shape=(h_rows, w_cols), transform=transform_out, invert=False)
        valid_grid &= ~outside

    nodata_out = -9999.0
    pred_out = np.where(valid_grid, pred_grid, nodata_out).astype(np.float32)
    se_out = np.where(valid_grid, se_grid, nodata_out).astype(np.float32)
    _write_geotiff(pred_p, pred_out, crs=gdf.crs, transform=transform_out, nodata=nodata_out)
    _write_geotiff(se_p, se_out, crs=gdf.crs, transform=transform_out, nodata=nodata_out)

    outputs: dict[str, str] = {
        "pred_raster": normalize_output_path(pred_p, ws),
        "stderr_raster": normalize_output_path(se_p, ws),
    }

    # 7) 内建物理与地统计不变量
    p_vals = pred_grid[valid_grid]
    se_vals = se_grid[valid_grid]
    min_pred = float(np.min(p_vals)) if p_vals.size else 0.0
    min_se = float(np.min(se_vals)) if se_vals.size else 0.0
    se_finite = bool(se_vals.size > 0 and np.all(np.isfinite(se_vals)) and min_se >= 0.0)
    min_all_rmse = min(float(r["loocv_rmse"]) for r in model_summaries)
    best_is_min = abs(best_rmse - min_all_rmse) <= 1e-12
    bp = best_art["params"]
    vario_valid = bool(bp["nugget"] >= 0.0 and bp["sill"] >= bp["nugget"] - 1e-12 and bp["range"] > 0.0)

    invariants: list[InvariantCheck] = [
        InvariantCheck(
            name="variance_non_negative",
            passed=se_finite,
            severity="blocking",
            blocking_code="CONSERVATION_OR_AREA_VIOLATION",
            claimed=">= 0 and finite",
            measured=round(min_se, 6),
        ),
        InvariantCheck(
            name="loocv_best_selected",
            passed=best_is_min,
            severity="blocking",
            blocking_code="CONSERVATION_OR_AREA_VIOLATION",
            claimed=round(min_all_rmse, 6),
            measured=round(best_rmse, 6),
        ),
        InvariantCheck(
            name="variogram_params_valid",
            passed=vario_valid,
            severity="blocking",
            blocking_code="CONSERVATION_OR_AREA_VIOLATION",
            measured={
                "nugget": round(bp["nugget"], 6),
                "sill": round(bp["sill"], 6),
                "range": round(bp["range"], 4),
            },
        ),
    ]
    if non_negative:
        invariants.insert(
            0,
            InvariantCheck(
                name="non_negative_prediction",
                passed=bool(p_vals.size > 0 and np.all(np.isfinite(p_vals)) and min_pred >= 0.0),
                severity="blocking",
                blocking_code="CONSERVATION_OR_AREA_VIOLATION",
                claimed=">= 0.0",
                measured=round(min_pred, 6),
            ),
        )

    # 8) 双引擎独立交叉校验（pykrige vs scipy_pure）
    cc = CrossCheckReport(enabled=bool(cross_check), tolerance=0.05)
    if cross_check:
        sec_engine = "scipy_pure" if engine_used == "pykrige" else "pykrige"
        sec_res = _fit_all_scipy() if sec_engine == "scipy_pure" else _fit_all_pykrige()
        if sec_res is None:
            cc.primary_engine = engine_used
            cc.secondary_engine = sec_engine
            cc.skipped_reason = "secondary_engine_unavailable"
            cc.passed = True
        else:
            sec_summaries, _ = sec_res
            sec_best = min(sec_summaries, key=lambda r: float(r["loocv_rmse"]))
            sec_rmse = float(sec_best["loocv_rmse"])
            rel_diff = abs(best_rmse - sec_rmse) / max(best_rmse, sec_rmse, 1e-9)
            cc = CrossCheckReport(
                enabled=True,
                primary_engine=engine_used,
                secondary_engine=sec_engine,
                metric_name="best_loocv_rmse",
                primary_value={"model": best_model, "loocv_rmse": round(best_rmse, 6)},
                secondary_value={"model": sec_best["model"], "loocv_rmse": round(sec_rmse, 6)},
                max_rel_diff=round(rel_diff, 6),
                max_abs_diff=round(abs(best_rmse - sec_rmse), 6),
                tolerance=0.05,
                passed=bool(rel_diff <= 0.05),
                detail=f"primary({best_model})={best_rmse:.4f} vs secondary({sec_best['model']})={sec_rmse:.4f} (rel={rel_diff:.4f})",
            )

    rmse_gain_vs_idw = (idw_rmse - best_rmse) / max(idw_rmse, 1e-12)
    diagnostics: dict[str, Any] = {
        "crs": crs_str,
        "was_reprojected": was_reprojected,
        "sample_count": n_pts,
        "duplicate_coords_merged": int(dup_merged),
        "skewness": round(skew_val, 4),
        "kurtosis": round(kurt_val, 4),
        "iqr_outliers": iqr_outliers,
        "mad_outliers": mad_outliers,
        "transform_requested": transform,
        "transform_applied": transform_applied,
        "log_shift_eps": log_eps,
        "best_model": best_model,
        "best_loocv_rmse": round(best_rmse, 6),
        "best_loocv_mae": round(float(best_rec["loocv_mae"]), 6),
        "best_loocv_r2": round(float(best_rec["loocv_r2"]), 6),
        "variogram_params": {
            "nugget": round(bp["nugget"], 6),
            "sill": round(bp["sill"], 6),
            "range": round(bp["range"], 4),
        },
        "candidate_models_eval": model_summaries,
        "idw_baseline": {
            "power": float(idw_power),
            "loocv_rmse": round(idw_rmse, 6),
            "loocv_mae": round(idw_mae, 6),
            "rmse_gain_vs_idw": round(rmse_gain_vs_idw, 6),
        },
        "grid_shape": [int(h_rows), int(w_cols)],
        "grid_resolution_m": res_m,
        "pred_min": round(min_pred, 6),
        "pred_max": round(float(np.max(p_vals)), 6) if p_vals.size else 0.0,
        "stderr_min": round(min_se, 6),
        "stderr_max": round(float(np.max(se_vals)), 6) if se_vals.size else 0.0,
    }
    if out_diag_json is not None:
        dj = Path(out_diag_json)
        dj.parent.mkdir(parents=True, exist_ok=True)
        dj.write_text(json.dumps(diagnostics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        outputs["diagnostics"] = normalize_output_path(dj, ws)

    return PrimitiveResult(
        ok=True,
        primitive_id="c3.kriging_with_diagnostics",
        family="C3",
        engine_used=engine_used,
        cross_check=cc,
        outputs=outputs,
        diagnostics=diagnostics,
        invariants_checked=invariants,
        provenance_ops=[
            {
                "op": "kriging_with_diagnostics",
                "src_path": normalize_output_path(pp, ws),
                "dst_path": outputs["pred_raster"],
                "target_crs": crs_str,
                "domain_facts": {
                    "spatial_stats_params": {
                        "kriging_model": best_model,
                        "transform_applied": transform_applied,
                        "loocv_rmse": round(best_rmse, 6),
                        "idw_rmse": round(idw_rmse, 6),
                    }
                },
            }
        ],
        warnings=warnings_list,
    )


__all__ = [
    "kriging_with_diagnostics",
    "moran_gi_fdr",
    "optimal_spatial_weights",
]
