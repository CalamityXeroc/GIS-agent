# -*- coding: utf-8 -*-
"""强制空间数据体检器总入口（Harness v2 模块 A / DAIR-564 §2.2）。

自动扫描工作区 ``input/``（或指定目录）全部矢量、栅格、表格文件，产出结构化
:class:`GeoForensicsReport` 并落盘 ``<workspace>/.gis_agent/forensics.json``：
- R-A1 / R-A2：CRS 真伪矛盾检测 + 中国分带/控制点/参考图层反演；
- R-A3：STRtree 全量拓扑重叠与重码检测（无 150 面截断，单文件硬超时 5s）；
- R-A4：栅格 CATEGORICAL vs CONTINUOUS 语义判别与物理像元尺度 + 补齐 extent；
- 表格分组量级断层指纹（15×/100×/1500×/10000×）+ 跨图层一致性格网与守恒预检。
"""

from __future__ import annotations

import logging
import math
import os
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .china_crs import analyze_crs, is_wkid_geographic, load_control_points_csv
from .raster_scan import profile_raster_forensics
from .schema import CrsForensics, DatasetForensics, GeoForensicsReport
from .table_anomaly import profile_table_forensics
from .topology_scan import extract_vector_metadata, scan_vector_topology

logger = logging.getLogger(__name__)

_VECTOR_EXTS = {".shp", ".gpkg", ".geojson"}
_RASTER_EXTS = {".tif", ".tiff"}
_TABLE_EXTS = {".csv", ".xlsx", ".xlsm"}
_SKIP_DIRS = {
    ".git", "__pycache__", ".venv", "node_modules", ".gis_agent",
    ".gis_agent_memory", ".gis_agent_state", ".pytest_cache", "output",
}


def _rel_posix(path: Path, workspace: Path) -> str:
    try:
        return path.resolve().relative_to(workspace.resolve()).as_posix()
    except Exception:
        return path.as_posix()


def _discover_inputs(workspace: Path, input_dir: Path | None) -> list[Path]:
    root = input_dir if input_dir is not None else (workspace / "input" if (workspace / "input").is_dir() else workspace)
    if not root.exists():
        return []
    if root.is_file():
        return [root]
    found: list[Path] = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [
            d for d in sorted(dirnames)
            if d.lower() not in _SKIP_DIRS and not d.startswith(".") and not d.lower().endswith(".gdb")
        ]
        cur = Path(dirpath)
        for fname in sorted(filenames):
            if fname.startswith(".") or fname.startswith("~$"):
                continue
            p = cur / fname
            ext = p.suffix.lower()
            if ext in _VECTOR_EXTS or ext in _RASTER_EXTS or ext in _TABLE_EXTS:
                found.append(p)
    return found


def _bbox_iou(a: list[float], b: list[float]) -> float:
    if len(a) < 4 or len(b) < 4:
        return 0.0
    ix = min(a[2], b[2]) - max(a[0], b[0])
    iy = min(a[3], b[3]) - max(a[1], b[1])
    if ix <= 0 or iy <= 0:
        return 0.0
    inter = ix * iy
    area_a = max(0.0, (a[2] - a[0]) * (a[3] - a[1]))
    area_b = max(0.0, (b[2] - b[0]) * (b[3] - b[1]))
    union = area_a + area_b - inter
    return inter / union if union > 0 else 0.0


def _bbox_to_wgs84(bbox: list[float], crs_info: CrsForensics) -> list[float] | None:
    """将 CONSISTENT 图层的原生包络换算到 EPSG:4326（always_xy=True），异常返回 None。"""
    if crs_info.crs_verdict != "CONSISTENT" or len(bbox) < 4:
        return None
    try:
        xmin, ymin, xmax, ymax = (float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3]))
    except (TypeError, ValueError):
        return None
    if not all(math.isfinite(v) for v in (xmin, ymin, xmax, ymax)):
        return None
    try:
        import pyproj

        src_crs = None
        if crs_info.declared_wkid is not None and int(crs_info.declared_wkid) > 0:
            try:
                src_crs = pyproj.CRS.from_epsg(int(crs_info.declared_wkid))
            except Exception:
                src_crs = None
        if src_crs is None:
            cname = str(crs_info.declared_name or "").strip()
            if not cname:
                return None
            src_crs = pyproj.CRS.from_user_input(cname)
        tf = pyproj.Transformer.from_crs(src_crs, "EPSG:4326", always_xy=True)
        wxmin, wymin, wxmax, wymax = tf.transform_bounds(xmin, ymin, xmax, ymax, densify_pts=21)
        vals = (float(wxmin), float(wymin), float(wxmax), float(wymax))
        if not all(math.isfinite(v) for v in vals):
            return None
        if vals[0] > vals[2] or vals[1] > vals[3]:
            return None
        return [round(v, 6) for v in vals]
    except Exception:
        return None


def _same_declared_crs(ca: CrsForensics, cb: CrsForensics) -> bool:
    """判断两图层声明的 CRS 是否一致（wkid 相等，或均无 wkid 时规范化名称相等）。"""
    if ca.declared_wkid is not None and cb.declared_wkid is not None:
        return int(ca.declared_wkid) == int(cb.declared_wkid)
    if ca.declared_wkid is None and cb.declared_wkid is None:
        na = " ".join(str(ca.declared_name or "").strip().lower().split())
        nb = " ".join(str(cb.declared_name or "").strip().lower().split())
        return bool(na) and na == nb
    return False


def _collect_control_points(files: list[Path]) -> list[dict[str, Any]]:
    cps: list[dict[str, Any]] = []
    # 优先文件名含 control / gcp / pt 的 CSV
    csvs = [p for p in files if p.suffix.lower() == ".csv"]
    csvs.sort(key=lambda p: (0 if any(tok in p.name.lower() for tok in ("control", "gcp", "point", "控制点")) else 1, p.name))
    for p in csvs:
        loaded = load_control_points_csv(p)
        if loaded:
            cps.extend(loaded)
    return cps


def run_workspace_forensics(
    workspace: str | Path,
    *,
    input_dir: str | Path | None = None,
    max_seconds_per_file: float = 5.0,
    save: bool = True,
    allow_fast_python: bool = True,
) -> GeoForensicsReport:
    """对工作区输入数据执行强制空间体检，返回并落盘 :class:`GeoForensicsReport`。"""
    t0 = time.monotonic()
    ws = Path(workspace)
    in_dir = Path(input_dir) if input_dir is not None else None
    files = _discover_inputs(ws, in_dir)
    control_points = _collect_control_points(files)

    # 第一遍：预扫矢量元数据，找出可信的经纬度参考图层包络（用于无控制点 CSV 的 B2 类缺失 CRS 反演）
    vector_files = [p for p in files if p.suffix.lower() in _VECTOR_EXTS]
    vector_meta: dict[Path, dict[str, Any]] = {}
    reference_lonlat_bbox: list[float] | None = None
    reference_extremal_points: list[tuple[float, float]] = []
    for vp in vector_files:
        try:
            meta = extract_vector_metadata(vp)
        except Exception as exc:
            logger.debug("forensics metadata failed %s: %s", vp, exc)
            meta = {}
        vector_meta[vp] = meta
        bb = meta.get("coord_bbox")
        wkid = meta.get("declared_wkid")
        cname = str(meta.get("declared_name") or "")
        if (
            reference_lonlat_bbox is None
            and isinstance(bb, list)
            and len(bb) >= 4
            and is_wkid_geographic(wkid, cname) is True
            and -180.5 <= bb[0] <= 180.5
            and -180.5 <= bb[2] <= 180.5
            and -90.5 <= bb[1] <= 90.5
            and -90.5 <= bb[3] <= 90.5
        ):
            reference_lonlat_bbox = bb
            reference_extremal_points = list(meta.get("extremal_points") or [])

    datasets: dict[str, DatasetForensics] = {}
    critical_alerts: list[str] = []

    # 1) 矢量体检
    for vp in vector_files:
        rel = _rel_posix(vp, ws)
        meta = vector_meta.get(vp) or {}
        alerts: list[dict[str, Any]] = []
        crs = analyze_crs(
            declared_wkid=meta.get("declared_wkid"),
            declared_name=str(meta.get("declared_name") or ""),
            coord_bbox=meta.get("coord_bbox"),
            control_points=control_points,
            feature_centroids_by_name=meta.get("centroids_by_name"),
            reference_lonlat_bbox=reference_lonlat_bbox,
            reference_extremal_points=reference_extremal_points,
        )
        if crs.crs_verdict == "CONTRADICTED_LIE":
            inf_txt = f"反推真实坐标系 EPSG:{crs.inferred_wkid}" if crs.inferred_wkid else "请结合控制点核实真实投影"
            msg = (
                f"{rel}: 声明 CRS={crs.declared_name or crs.declared_wkid} 与坐标包络 "
                f"{crs.coord_bbox} 物理矛盾（CONTRADICTED_LIE），{inf_txt}，严禁直接按声明 CRS 计算/填报！"
            )
            alerts.append({"severity": "CRITICAL", "code": "CRS_CONTRADICTED_LIE", "message": msg})
            critical_alerts.append(msg)
        elif crs.crs_verdict == "MISSING":
            inf_txt = f"反推候选 EPSG:{crs.inferred_wkid}" if crs.inferred_wkid else "坐标系缺失"
            msg = f"{rel}: 缺少坐标系定义（MISSING，包络 {crs.coord_bbox}），{inf_txt}，计算前必须先 DefineProjection。"
            alerts.append({"severity": "CRITICAL", "code": "CRS_MISSING", "message": msg})
            critical_alerts.append(msg)
        if crs.datum_shift_suspect:
            msg = f"{rel}: 控制点残差呈 200~800m 系统偏移，疑似 GCJ-02/BD-09 加密坐标偏移。"
            alerts.append({"severity": "WARNING", "code": "DATUM_SHIFT_SUSPECT", "message": msg})

        effective_epsg = crs.inferred_wkid or crs.declared_wkid
        topo = None
        try:
            topo = scan_vector_topology(
                vp,
                effective_epsg=effective_epsg,
                declared_name=crs.declared_name,
                coord_bbox=crs.coord_bbox,
                max_seconds=max_seconds_per_file,
                allow_fast_python=allow_fast_python,
            )
            if topo.overlap_pair_count > 0 and (topo.overlap_ratio >= 0.001 or topo.duplicate_key_overlap_groups):
                ov_km2 = topo.overlap_area_m2 / 1e6
                dup_txt = (
                    f"，含 {len(topo.duplicate_key_overlap_groups)} 组重码重叠"
                    if topo.duplicate_key_overlap_groups
                    else ""
                )
                sev = "CRITICAL" if topo.overlap_ratio >= 0.005 or topo.duplicate_key_overlap_groups else "WARNING"
                msg = (
                    f"{rel}: 检出 {topo.overlap_pair_count} 对面重叠（重叠面积 {ov_km2:,.2f} km²，"
                    f"占比 {topo.overlap_ratio * 100:.2f}%{dup_txt}），直接求和面积会静默通胀！"
                )
                alerts.append({"severity": sev, "code": "TOPOLOGY_OVERLAP", "message": msg})
                if sev == "CRITICAL":
                    critical_alerts.append(msg)
            if topo.invalid_geom_count > 0:
                msg = f"{rel}: 检出 {topo.invalid_geom_count} 个非法/自相交几何，面积或叠加前请先修复几何。"
                alerts.append({"severity": "WARNING", "code": "INVALID_GEOMETRY", "message": msg})
        except Exception as exc:
            logger.debug("topology scan failed %s: %s", vp, exc)

        datasets[rel] = DatasetForensics(
            path=rel,
            kind="vector",
            crs=crs,
            topology=topo,
            alerts=alerts,
        )

    # 2) 栅格体检
    raster_files = [p for p in files if p.suffix.lower() in _RASTER_EXTS]
    for rp in raster_files:
        rel = _rel_posix(rp, ws)
        alerts = []
        try:
            rf, r_wkid, r_crs_name = profile_raster_forensics(rp)
            rcrs = analyze_crs(
                declared_wkid=r_wkid,
                declared_name=r_crs_name,
                coord_bbox=rf.extent if len(rf.extent) == 4 else None,
            )
            if rcrs.crs_verdict in ("CONTRADICTED_LIE", "MISSING"):
                msg = f"{rel}: 栅格坐标系异常（{rcrs.crs_verdict}，extent={rf.extent}）。"
                alerts.append({"severity": "CRITICAL", "code": f"CRS_{rcrs.crs_verdict}", "message": msg})
                critical_alerts.append(msg)
            if rf.data_nature in ("CATEGORICAL", "BINARY_MASK"):
                msg = (
                    f"{rel}: 分类栅格（{rf.data_nature}, dtype={rf.dtype}, unique={rf.unique_value_count}），"
                    f"重投影/重采样必须使用 {rf.recommended_resampling}，严禁 BILINEAR/CUBIC！"
                )
                alerts.append({"severity": "WARNING", "code": "CATEGORICAL_RASTER_LOCK", "message": msg})
            if rcrs.crs_verdict == "CONSISTENT" and is_wkid_geographic(rcrs.declared_wkid, rcrs.declared_name):
                if rf.cell_size_meters_at_center_lat:
                    mx, my = rf.cell_size_meters_at_center_lat
                    msg = (
                        f"{rel}: 地理坐标系栅格（原生像元 {rf.cell_size_native[0]:g}°×{rf.cell_size_native[1]:g}°，"
                        f"中心纬度折算约 {mx:.1f}m×{my:.1f}m），若需求指定米制像元请先投影再重采样，严禁拿度当米！"
                    )
                    alerts.append({"severity": "WARNING", "code": "GEOGRAPHIC_RASTER_CELL_UNIT", "message": msg})
            datasets[rel] = DatasetForensics(
                path=rel,
                kind="raster",
                crs=rcrs,
                raster=rf,
                alerts=alerts,
            )
        except Exception as exc:
            logger.debug("raster forensics failed %s: %s", rp, exc)

    # 3) 表格/台账体检
    table_files = [p for p in files if p.suffix.lower() in _TABLE_EXTS]
    for tp in table_files:
        rel = _rel_posix(tp, ws)
        alerts = []
        try:
            tf = profile_table_forensics(tp)
            for jump in tf.batch_scale_jumps:
                msg = (
                    f"{rel}: 按 `{jump['group_col']}` 分组时数值列 `{jump['val_col']}` 出现 "
                    f"{jump['ratio']}× 量级断层（{jump['high_group']} 中位数 {jump['high_median']:g} vs "
                    f"{jump['low_group']} 中位数 {jump['low_median']:g}，强疑似 `{jump['unit_hint']}` 混填单位），"
                    "汇总前必须核对各批次物理单位并做面积守恒反演！"
                )
                alerts.append({"severity": "CRITICAL", "code": "BATCH_SCALE_JUMP", "message": msg})
                critical_alerts.append(msg)
            for kcol, ktype in tf.key_type_candidates.items():
                if ktype in ("int_str_mixed", "leading_zero_code"):
                    msg = f"{rel}: 关联键候选列 `{kcol}` 呈 {ktype} 特征，属性连接前请统一转字符串并保留前导零。"
                    alerts.append({"severity": "WARNING", "code": "KEY_TYPE_RISK", "message": msg})
            datasets[rel] = DatasetForensics(
                path=rel,
                kind="table",
                table=tf,
                alerts=alerts,
            )
        except Exception as exc:
            logger.debug("table forensics failed %s: %s", tp, exc)

    # 4) 跨图层联合告警（CRS 异构 / 包络不相交 / 栅格格网原点错位 / 台账与面面积守恒预检）
    cross_layer_alerts: list[dict[str, Any]] = []
    vec_entries = [(k, v) for k, v in datasets.items() if v.kind == "vector" and v.crs is not None]
    if len(vec_entries) >= 2:
        wkids = {
            k: (v.crs.inferred_wkid or v.crs.declared_wkid)
            for k, v in vec_entries
            if v.crs is not None
        }
        distinct_wkids = {w for w in wkids.values() if w is not None}
        if len(distinct_wkids) >= 2:
            msg = f"多矢量图层坐标系不一致（{wkids}），叠加/空间连接前必须统一投影！"
            cross_layer_alerts.append({"severity": "WARNING", "code": "CROSS_LAYER_CRS_MISMATCH", "message": msg})
        # 检查包络不相交（按 CRS 可信度与一致性分情况判定，避免合法多 CRS 产生假红）
        wgs84_bbox_cache: dict[str, list[float] | None] = {}

        def _cached_wgs84_bbox(key: str, bbox: list[float], crs_info: CrsForensics) -> list[float] | None:
            if key not in wgs84_bbox_cache:
                wgs84_bbox_cache[key] = _bbox_to_wgs84(bbox, crs_info)
            return wgs84_bbox_cache[key]

        for idx_a in range(len(vec_entries)):
            ka, va = vec_entries[idx_a]
            ca = va.crs
            ba = ca.coord_bbox if ca else None
            if not ba or ca is None:
                continue
            for idx_b in range(idx_a + 1, len(vec_entries)):
                kb, vb = vec_entries[idx_b]
                cb = vb.crs
                bb = cb.coord_bbox if cb else None
                if not bb or cb is None:
                    continue
                untrusted = ca.crs_verdict in ("MISSING", "CONTRADICTED_LIE") or cb.crs_verdict in (
                    "MISSING",
                    "CONTRADICTED_LIE",
                )
                if untrusted:
                    if _bbox_iou(ba, bb) == 0.0:
                        msg = f"跨图层原生包络完全不相交（IOU=0）：{ka} {ba} vs {kb} {bb}（极可能是 CRS 差异或缺失）。"
                        cross_layer_alerts.append(
                            {"severity": "CRITICAL", "code": "CROSS_LAYER_BBOX_DISJOINT", "message": msg}
                        )
                        critical_alerts.append(msg)
                elif ca.crs_verdict == "CONSISTENT" and cb.crs_verdict == "CONSISTENT":
                    if _same_declared_crs(ca, cb):
                        if _bbox_iou(ba, bb) == 0.0:
                            msg = f"跨图层原生包络完全不相交（IOU=0）：{ka} {ba} vs {kb} {bb}（极可能是 CRS 差异或缺失）。"
                            cross_layer_alerts.append(
                                {"severity": "CRITICAL", "code": "CROSS_LAYER_BBOX_DISJOINT", "message": msg}
                            )
                            critical_alerts.append(msg)
                    else:
                        wa = _cached_wgs84_bbox(ka, ba, ca)
                        wb = _cached_wgs84_bbox(kb, bb, cb)
                        if wa is not None and wb is not None and _bbox_iou(wa, wb) == 0.0:
                            msg = (
                                f"跨图层统一换算至 EPSG:4326 后地理包络完全不相交（IOU=0）："
                                f"{ka} {wa} vs {kb} {wb}（疑似真分带错位或跨区误配）。"
                            )
                            cross_layer_alerts.append(
                                {"severity": "CRITICAL", "code": "CROSS_LAYER_BBOX_DISJOINT", "message": msg}
                            )
                            critical_alerts.append(msg)
                elif _same_declared_crs(ca, cb) and _bbox_iou(ba, bb) == 0.0:
                    msg = f"跨图层原生包络完全不相交（IOU=0）：{ka} {ba} vs {kb} {bb}（极可能是 CRS 差异或缺失）。"
                    cross_layer_alerts.append(
                        {"severity": "CRITICAL", "code": "CROSS_LAYER_BBOX_DISJOINT", "message": msg}
                    )
                    critical_alerts.append(msg)

    # 跨栅格格网原点偏移检查
    ras_entries = [(k, v) for k, v in datasets.items() if v.kind == "raster" and v.raster is not None]
    for idx_a in range(len(ras_entries)):
        ka, va = ras_entries[idx_a]
        ra = va.raster
        if ra is None or ra.cell_size_native[0] <= 0:
            continue
        for idx_b in range(idx_a + 1, len(ras_entries)):
            kb, vb = ras_entries[idx_b]
            rb = vb.raster
            if rb is None or rb.cell_size_native[0] <= 0:
                continue
            dx = ra.cell_size_native[0]
            dy = ra.cell_size_native[1]
            rem_x = abs((rb.grid_origin_xy[0] - ra.grid_origin_xy[0]) / dx) % 1.0
            rem_y = abs((rb.grid_origin_xy[1] - ra.grid_origin_xy[1]) / dy) % 1.0
            off_x = min(rem_x, 1.0 - rem_x)
            off_y = min(rem_y, 1.0 - rem_y)
            if off_x > 0.05 or off_y > 0.05:
                msg = (
                    f"跨栅格格网原点错位：{ka} vs {kb}（偏移 x={off_x:.2f} 像元, y={off_y:.2f} 像元），"
                    "叠加前必须设 snapRaster/对齐格网原点！"
                )
                cross_layer_alerts.append({"severity": "WARNING", "code": "RASTER_GRID_MISALIGNED", "message": msg})

    # 台账 vs 空间面面积守恒预检
    poly_ref = next(
        (
            (k, v)
            for k, v in vec_entries
            if v.topology is not None and v.topology.sum_feature_area_m2 > 0
        ),
        None,
    )
    if poly_ref is not None:
        ref_key, ref_ds = poly_ref
        ref_area_m2 = (
            ref_ds.topology.unioned_net_area_m2
            if ref_ds.topology and ref_ds.topology.unioned_net_area_m2
            else (ref_ds.topology.sum_feature_area_m2 if ref_ds.topology else 0.0)
        )
        for tk, tds in datasets.items():
            if tds.kind != "table" or tds.table is None or not tds.table.batch_scale_jumps:
                continue
            from ..review.assertions import evaluate_unit_feasibility

            jump = tds.table.batch_scale_jumps[0]
            group_sums = jump.get("group_sums") or {}
            if len(group_sums) >= 2 and ref_area_m2 > 0:
                uf = evaluate_unit_feasibility(group_sums, ref_area_m2)
                if uf.get("unit_switched") and uf.get("inferred_batch_units"):
                    msg = (
                        f"台账-空间面积守恒预检（{tk} vs {ref_key}）：各批次最佳单位组合为 "
                        f"{uf['inferred_batch_units']}（预期合计 {uf.get('inferred_total_km2')} km²，"
                        f"参照面面积 {uf.get('ref_area_km2')} km²），禁止按单一单位直接汇总！"
                    )
                    cross_layer_alerts.append(
                        {
                            "severity": "CRITICAL",
                            "code": "LEDGER_MIXED_UNIT_PRECHECK",
                            "message": msg,
                            "inferred_batch_units": uf["inferred_batch_units"],
                            "inferred_total_km2": uf.get("inferred_total_km2"),
                            "ref_area_km2": uf.get("ref_area_km2"),
                        }
                    )
                    critical_alerts.append(msg)

    report = GeoForensicsReport(
        schema_version="1.0",
        generated_at=datetime.now(timezone.utc).isoformat(),
        elapsed_ms=int((time.monotonic() - t0) * 1000),
        datasets=datasets,
        cross_layer_alerts=cross_layer_alerts,
        critical_alerts=list(dict.fromkeys(critical_alerts)),
    )
    if save:
        try:
            report.save(ws / ".gis_agent" / "forensics.json")
        except Exception as exc:
            logger.debug("save forensics.json failed: %s", exc)
    return report


def load_forensics_report(workspace: str | Path) -> GeoForensicsReport | None:
    """从 ``<workspace>/.gis_agent/forensics.json`` 读取最近一次体检报告。"""
    return GeoForensicsReport.load(Path(workspace) / ".gis_agent" / "forensics.json")


__all__ = ["load_forensics_report", "run_workspace_forensics"]
