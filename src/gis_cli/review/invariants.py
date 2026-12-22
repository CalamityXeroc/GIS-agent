# -*- coding: utf-8 -*-
"""空间物理与守恒硬门禁（Harness v2 模块 B / DAIR-564 §3.1）。

纯确定性执行（源基线与单层面扫描各受 ``max_topo_seconds`` 约束，0 LLM token），默认开启（``invariant_gate_enabled=True``）：
- 5 类 ``blocking`` 硬门禁（GIS 合约违规永久禁止走「同一理由重复即降级」放行）：
  1. ``CRS_LIE_UNRESOLVED``：谎报/缺失 ``.prj`` 未纠偏或产出仍带假 CRS；
  2. ``CATEGORICAL_VALUE_CORRUPTION``：分类栅格产出出现输入不存在的插值新编码；
  3. ``CONSERVATION_OR_AREA_VIOLATION``：平面 vs 椭球面积差 >1.5% / 总分守恒 >2% /
     混合单位线性反演冲突（C1 必拦） / 转移矩阵边际误差 >0.5% / 栅格物理像元尺度失配；
  4. ``TOPOLOGY_OVERLAP_UNHANDLED``：非缓冲/叠加类产出面层重叠率 > max(源图层基线+0.1%, 0.1%)；
  5. ``PROVENANCE_DECISION_CONFLICT``：``decisions.json`` 溯源声明与实算血缘冲突、缺失或被篡改。
- ``advisory`` 级提示不阻断，只附进摘要。
"""

from __future__ import annotations

import collections
import csv
import itertools
import json
import logging
import math
import statistics
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal, Mapping

logger = logging.getLogger(__name__)

BLOCKING_INVARIANT_CODES: frozenset[str] = frozenset(
    {
        "CRS_LIE_UNRESOLVED",
        "CATEGORICAL_VALUE_CORRUPTION",
        "CONSERVATION_OR_AREA_VIOLATION",
        "TOPOLOGY_OVERLAP_UNHANDLED",
        "PROVENANCE_DECISION_CONFLICT",
    }
)

#: 混合单位线性反演离散标准单位字典（单位 → m²）。
STANDARD_AREA_UNITS_M2: dict[str, float] = {
    "m2": 1.0,
    "mu": 2000.0 / 3.0,
    "ha": 10_000.0,
    "km2": 1_000_000.0,
    "acre": 4046.8564224,
}

#: 允许合法重叠的产出文件名线索（缓冲/叠加中间或专题产物）。
_OVERLAP_ALLOWED_NAME_HINTS = ("buf", "buffer", "union", "overlay", "intersect", "voronoi", "catchment", "service")

#: 源图层重叠基线：最多扫多少个输入面层、以及容差（DAIR-597）。
#: 相邻县界这类源数据自带的重叠不该被当成模型引入的拓扑错误；只有产出明显高于
#: 源基线时才阻断，否则「闸门要求去重」会和「任务断言 385 要素」互斥。
_SOURCE_OVERLAP_MAX_LAYERS = 20
_SOURCE_OVERLAP_TOLERANCE = 0.001
_SOURCE_OVERLAP_CODE = "TOPOLOGY_SOURCE_BASELINE_UNAVAILABLE"
#: 产出面层要素数 >5000 时跳过拓扑重叠检查（只记 advisory，不阻断）。
_OVERLAP_SKIPPED_CODE = "TOPOLOGY_OVERLAP_SKIPPED"


@dataclass
class InvariantFinding:
    code: str
    severity: Literal["blocking", "advisory"]
    dataset: str
    message: str
    detail: str = ""
    claimed: Any = None
    measured: Any = None
    correction: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class InvariantAuditReport:
    passed: bool
    hard_block: bool
    gis_contract_block: bool
    blocking_failures: list[InvariantFinding] = field(default_factory=list)
    advisory_warnings: list[InvariantFinding] = field(default_factory=list)
    inferred_corrections: dict[str, Any] = field(default_factory=dict)
    elapsed_ms: int = 0
    summary: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "hard_block": self.hard_block,
            "gis_contract_block": self.gis_contract_block,
            "blocking_failures": [f.to_dict() for f in self.blocking_failures],
            "advisory_warnings": [f.to_dict() for f in self.advisory_warnings],
            "inferred_corrections": dict(self.inferred_corrections),
            "elapsed_ms": self.elapsed_ms,
            "summary": self.summary,
        }


def _rel_posix(path: Path, workspace: Path) -> str:
    try:
        return path.resolve().relative_to(workspace.resolve()).as_posix()
    except Exception:
        return path.as_posix()


def _iter_output_files(workspace: Path, exts: set[str]) -> list[Path]:
    out_dir = workspace / "output"
    if not out_dir.is_dir():
        return []
    found: list[Path] = []
    for p in sorted(out_dir.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(out_dir)
        if any(part.startswith("_") or part.lower().endswith(".gdb") for part in rel.parts):
            continue
        if p.suffix.lower() in exts:
            found.append(p)
    return found


def _scan_source_overlap_baseline(
    workspace: Path,
    *,
    max_seconds: float,
    allow_fast_python: bool,
) -> tuple[float, str, str | None]:
    """扫描 ``input/**`` 下的 Polygon 图层，返回最大重叠率基线（DAIR-597）。

    返回 ``(source_max_ratio, source_label, warning)``。``warning`` 非空表示扫描
    超时/异常，或跳过了要素数 >5000 的输入面层：调用方必须记 advisory，不能静默
    吞掉（超时/异常时按 0.1% 旧口径继续，跳过时按其余可用层基线继续）。
    """
    in_dir = workspace / "input"
    if not in_dir.is_dir():
        return 0.0, "", None
    from ..forensics.topology_scan import extract_vector_metadata, scan_vector_topology

    budget = max(0.05, float(max_seconds))
    deadline = time.monotonic() + budget
    best_ratio = 0.0
    best_label = ""
    scanned = 0
    skipped: list[str] = []

    def _skip_note() -> str | None:
        if not skipped:
            return None
        return (
            f"跳过 {len(skipped)} 个要素数 >5000 的输入面层（未计入重叠基线）："
            + "、".join(skipped)
        )

    for path in sorted(in_dir.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in {".shp", ".geojson"}:
            continue
        if any(part.startswith("_") for part in path.relative_to(in_dir).parts):
            continue
        if scanned >= _SOURCE_OVERLAP_MAX_LAYERS:
            break
        if time.monotonic() >= deadline:
            msg = f"输入面层重叠基线扫描超时（>{budget:g}s，已扫 {scanned} 层）"
            note = _skip_note()
            return 0.0, "", f"{msg}；{note}" if note else msg
        try:
            meta = extract_vector_metadata(path, include_centroids=False)
            if str(meta.get("geom_type") or "") != "Polygon":
                continue
            feature_count = int(meta.get("feature_count") or 0)
            if feature_count > 5000:
                skipped.append(f"{_rel_posix(path, workspace)}（{feature_count} 要素）")
                continue
            scanned += 1
            remaining = max(0.05, deadline - time.monotonic())
            topo = scan_vector_topology(
                path,
                effective_epsg=meta.get("declared_wkid"),
                declared_name=str(meta.get("declared_name") or ""),
                coord_bbox=meta.get("coord_bbox"),
                max_seconds=min(remaining, budget),
                allow_fast_python=allow_fast_python,
            )
        except Exception as exc:
            msg = f"输入面层重叠基线扫描失败：{exc}"
            note = _skip_note()
            return 0.0, "", f"{msg}；{note}" if note else msg
        ratio = float(getattr(topo, "overlap_ratio", 0.0) or 0.0)
        if ratio > best_ratio:
            best_ratio = ratio
            best_label = _rel_posix(path, workspace)
    return best_ratio, best_label, _skip_note()


# ------------------------------------------------------------ V-B1: 平面 vs 椭球双口径面积


def check_planar_vs_geodesic_area(
    path: str | Path,
    *,
    rel_label: str = "",
    rel_tol: float = 0.015,
    declared_wkid: int | None = None,
) -> InvariantFinding | None:
    """V-B1：检验投影面层平面面积 vs pyproj.Geod(GRS80) 椭球面积，差 >1.5% 阻断（如 EPSG:3857）。"""
    from ..forensics.china_crs import is_wkid_geographic

    p = Path(path)
    if not p.is_file():
        return None
    label = rel_label or p.name
    suffix = p.suffix.lower()

    wkid = declared_wkid
    crs_name = ""
    planar_m2: float | None = None
    geod_m2: float | None = None

    if suffix == ".shp":
        from ..engine.cheap_facts import read_prj_crs, read_shp_geometry_summary
        from ..runtime.provenance import _compute_shp_geodesic_area_m2

        crs_name, prj_wkid = read_prj_crs(p)
        if wkid is None and prj_wkid and prj_wkid > 0:
            wkid = prj_wkid
        if wkid is None or is_wkid_geographic(wkid, crs_name) is not False:
            return None
        geom = read_shp_geometry_summary(p)
        if not geom or geom.get("geom_type") != "Polygon":
            return None
        planar_m2 = geom.get("area_total_m2")
        if not planar_m2 or planar_m2 <= 0:
            return None
        geod_m2 = _compute_shp_geodesic_area_m2(p, wkid)
    elif suffix in {".geojson", ".json"}:
        from ..review.facts import _crs_from_text, _polygon_parts, _ring_area

        try:
            data = json.loads(p.read_text(encoding="utf-8-sig"))
        except Exception:
            return None
        if not isinstance(data, dict) or not isinstance(data.get("features"), list):
            return None
        crs = _crs_from_text(json.dumps(data.get("crs") or ""))
        if wkid is None:
            wkid = crs.get("wkid")
            crs_name = str(crs.get("name") or "")
        if wkid is None or is_wkid_geographic(wkid, crs_name) is not False:
            return None
        try:
            from pyproj import Geod, Transformer

            tf = Transformer.from_crs(wkid, 4326, always_xy=True)
            geod = Geod(ellps="GRS80")
        except Exception:
            return None
        planar_acc = 0.0
        geod_acc = 0.0
        for feat in data["features"]:
            geom = feat.get("geometry") if isinstance(feat, Mapping) else None
            if not isinstance(geom, Mapping):
                continue
            outers, holes = _polygon_parts(geom)
            if not outers:
                continue
            p_area = sum(abs(_ring_area(r)) for r in outers) - sum(abs(_ring_area(r)) for r in holes)
            planar_acc += max(0.0, p_area)
            g_area = 0.0
            for r in outers:
                xs, ys = [float(pt[0]) for pt in r], [float(pt[1]) for pt in r]
                lons, lats = tf.transform(xs, ys)
                a, _ = geod.polygon_area_perimeter(lons, lats)
                g_area += abs(a)
            for r in holes:
                xs, ys = [float(pt[0]) for pt in r], [float(pt[1]) for pt in r]
                lons, lats = tf.transform(xs, ys)
                a, _ = geod.polygon_area_perimeter(lons, lats)
                g_area -= abs(a)
            geod_acc += max(0.0, g_area)
        planar_m2 = planar_acc
        geod_m2 = geod_acc
    else:
        return None

    if not planar_m2 or not geod_m2 or geod_m2 <= 0:
        return None
    rel_diff = abs(planar_m2 - geod_m2) / geod_m2
    if rel_diff <= rel_tol:
        return None
    return InvariantFinding(
        code="CONSERVATION_OR_AREA_VIOLATION",
        severity="blocking",
        dataset=label,
        message=(
            f"{label}（EPSG:{wkid}）平面面积 {planar_m2/1e6:,.2f} km² 与 GRS80 椭球真面积 "
            f"{geod_m2/1e6:,.2f} km² 偏差 {rel_diff*100:.2f}% > {rel_tol*100:.1f}%（投影面积畸变）"
        ),
        detail=(
            f"检测到严重投影面积变形（典型如 EPSG:3857 Web Mercator 或跨带投影）。"
            f"请改用等积投影（EPSG:6933 / China Albers）或对应 3° 高斯-克吕格带 / pyproj.Geod 椭球面积。"
        ),
        claimed=round(planar_m2 / 1e6, 4),
        measured=round(geod_m2 / 1e6, 4),
        correction={"recommended_area_crs": "EPSG:6933", "geodesic_area_km2": round(geod_m2 / 1e6, 4)},
    )


# ------------------------------------------------------------ V-B2: 混合单位线性反演


def solve_mixed_unit_inversion(
    per_entity_batch_raw: Mapping[str, Mapping[str, float]],
    per_entity_ref_area_m2: Mapping[str, float],
    *,
    units_m2: Mapping[str, float] | None = None,
    rel_tol: float = 0.02,
) -> dict[str, Any]:
    """V-B2 逐行政区混合单位线性反演器：求解 Σ_b u_b V_{i,b} ≈ A_i。

    返回 ``{solved, mixed_units, best_assignment, best_median_err, single_best_unit, single_best_err, expected_total_m2}``。
    """
    unit_dict = dict(units_m2 or STANDARD_AREA_UNITS_M2)
    common_ids = [
        k for k in per_entity_batch_raw
        if k in per_entity_ref_area_m2 and float(per_entity_ref_area_m2[k]) > 0
    ]
    if not common_ids:
        return {"solved": False}
    batch_set: set[str] = set()
    for cid in common_ids:
        batch_set.update(per_entity_batch_raw[cid].keys())
    batches = sorted(batch_set)
    if len(batches) < 2 or len(batches) > 6:
        return {"solved": False}

    # 为每个批次先过滤可行单位（单批转换后中位数占比 <= 1.05）
    feasible_per_batch: dict[str, list[str]] = {}
    for b in batches:
        ok_u: list[str] = []
        for uname, fac in unit_dict.items():
            ratios = [
                (float(per_entity_batch_raw[cid].get(b, 0.0)) * fac) / float(per_entity_ref_area_m2[cid])
                for cid in common_ids
                if per_entity_batch_raw[cid].get(b, 0.0) > 0
            ]
            if not ratios:
                continue
            med_r = statistics.median(ratios)
            if 0.001 <= med_r <= 1.05:
                ok_u.append(uname)
        feasible_per_batch[b] = ok_u or list(unit_dict.keys())

    best_err = float("inf")
    best_assign: dict[str, str] = {}
    single_best_err = float("inf")
    single_best_unit = ""

    # 评估单一单位解
    for uname, fac in unit_dict.items():
        errs = []
        for cid in common_ids:
            tot = sum(float(v) * fac for v in per_entity_batch_raw[cid].values())
            ref = float(per_entity_ref_area_m2[cid])
            errs.append(abs(tot / ref - 1.0))
        med_e = float(statistics.median(errs))
        if med_e < single_best_err:
            single_best_err = med_e
            single_best_unit = uname

    # 穷举离散单位组合
    for combo in itertools.product(*(feasible_per_batch[b] for b in batches)):
        errs = []
        for cid in common_ids:
            tot = sum(
                float(per_entity_batch_raw[cid].get(b, 0.0)) * unit_dict[u]
                for b, u in zip(batches, combo)
            )
            ref = float(per_entity_ref_area_m2[cid])
            errs.append(abs(tot / ref - 1.0))
        med_e = float(statistics.median(errs))
        # 若误差相等，优先单一单位（避免无必要复杂化）
        distinct_penalty = 1e-6 * len(set(combo))
        if med_e + distinct_penalty < best_err:
            best_err = med_e
            best_assign = dict(zip(batches, combo))

    expected_total_m2 = 0.0
    if best_assign:
        for cid in common_ids:
            expected_total_m2 += sum(
                float(per_entity_batch_raw[cid].get(b, 0.0)) * unit_dict[best_assign[b]]
                for b in batches
            )

    is_mixed = len(set(best_assign.values())) >= 2
    solved = bool(best_assign and best_err <= rel_tol)
    return {
        "solved": solved,
        "mixed_units": is_mixed and solved and (single_best_err > max(rel_tol * 2.0, best_err * 3.0)),
        "best_assignment": best_assign,
        "best_median_err": round(best_err, 6),
        "single_best_unit": single_best_unit,
        "single_best_err": round(single_best_err, 6),
        "expected_total_m2": round(expected_total_m2, 4),
        "matched_entities": len(common_ids),
    }


def _try_per_county_mixed_unit_check(workspace: Path) -> tuple[dict[str, Any] | None, str]:
    """尝试把 input/ 下的分批台账 CSV 与空间面按县名/代码关联，做逐县 V-B2 线性反演。"""
    in_dir = workspace / "input"
    if not in_dir.is_dir():
        return None, ""
    from ..engine.cheap_facts import read_csv_batch_ledger, read_dbf_stats, read_prj_crs
    from ..forensics.china_crs import is_wkid_geographic
    from ..forensics.topology_scan import _polygon_area_geodesic_m2, _ring_signed_area
    from ..report.shapefile_view import _open_pair, read_attributes, read_geometries, record_count

    csv_files = sorted(in_dir.rglob("*.csv"))
    ledger_meta = None
    ledger_path = None
    for cf in csv_files:
        info = read_csv_batch_ledger(cf)
        if info is not None:
            ledger_meta = info
            ledger_path = cf
            break
    if ledger_meta is None or ledger_path is None:
        return None, ""

    shp_files = sorted(in_dir.rglob("*.shp"))
    if not shp_files:
        return None, ""
    shp = shp_files[0]
    try:
        text = None
        for enc in ("utf-8-sig", "utf-8", "gb18030", "gbk"):
            try:
                text = ledger_path.read_text(encoding=enc)
                break
            except UnicodeDecodeError:
                continue
        if not text:
            return None, ""
        rows = list(csv.DictReader(text.splitlines()))
        if not rows:
            return None, ""
        cols = list(rows[0].keys())
        key_col = next(
            (c for c in cols if c and c.lower() in ("county", "name", "code", "adcode", "id", "县名", "名称")),
            None,
        )
        if not key_col:
            return None, ""
        grp_col = ledger_meta["group_field"]
        val_col = ledger_meta["value_field"]
        per_entity: dict[str, dict[str, float]] = collections.defaultdict(lambda: collections.defaultdict(float))
        for r in rows:
            ek = str(r.get(key_col) or "").strip()
            bk = str(r.get(grp_col) or "").strip()
            raw = str(r.get(val_col) or "").strip().replace(",", "")
            if not ek or not bk or not raw:
                continue
            try:
                v = float(raw)
            except ValueError:
                continue
            if math.isfinite(v) and v > 0:
                per_entity[ek][bk] += v

        dbf = read_dbf_stats(shp) or {}
        shp_key = next(
            (f for f in (dbf.get("fields") or []) if f.lower() in (key_col.lower(), "name", "county", "code", "adcode")),
            None,
        )
        if not shp_key:
            return None, ""
        with _open_pair(shp) as (_s, shx):
            total = record_count(_s, shx)
        if total <= 0 or total > 5000:
            return None, ""
        ids = list(range(total))
        attrs = read_attributes(shp, ids, [shp_key]) or []
        geoms = read_geometries(shp, ids)
        crs_name, wkid = read_prj_crs(shp)
        is_geo = is_wkid_geographic(wkid if wkid and wkid > 0 else None, crs_name) is True
        ref_areas: dict[str, float] = {}
        for attr, g in zip(attrs, geoms):
            ek = str(attr.get(shp_key) or "").strip()
            rings = g.get("rings")
            if not ek or not rings:
                continue
            area = _polygon_area_geodesic_m2(rings) if is_geo else abs(sum(_ring_signed_area(r) for r in rings))
            if area > 0:
                ref_areas[ek] = ref_areas.get(ek, 0.0) + area
        inv = solve_mixed_unit_inversion(per_entity, ref_areas)
        return inv, _rel_posix(ledger_path, workspace)
    except Exception:
        return None, ""


# ------------------------------------------------------------ V-B3: 转移矩阵边际恒等


def check_transition_matrix_csv(
    path: str | Path,
    *,
    rel_label: str = "",
    rel_tol: float = 0.005,
) -> InvariantFinding | None:
    """V-B3：对含行/列合计的土地利用转移矩阵 CSV 检验边际守恒（误差 >0.5% 阻断）。"""
    p = Path(path)
    if not p.is_file() or p.stat().st_size > 4 * 1024 * 1024:
        return None
    low_name = p.name.lower()
    if not any(tok in low_name for tok in ("transition", "matrix", "转移", "矩阵")):
        return None
    try:
        text = p.read_text(encoding="utf-8-sig", errors="replace")
        rows = list(csv.reader(text.splitlines()))
    except Exception:
        return None
    if len(rows) < 3 or len(rows[0]) < 3:
        return None

    header = [c.strip() for c in rows[0]]
    total_col_idx = next(
        (i for i, h in enumerate(header) if i > 0 and h.lower() in {"total", "sum", "row_sum", "row_total", "合计", "总计", "行合计"}),
        None,
    )
    total_row_idx = next(
        (r_i for r_i, r in enumerate(rows[1:], start=1) if r and r[0].strip().lower() in {"total", "sum", "col_sum", "col_total", "合计", "总计", "列合计"}),
        None,
    )
    if total_col_idx is None and total_row_idx is None:
        return None

    data_rows = [r for idx, r in enumerate(rows[1:], start=1) if idx != total_row_idx and any(c.strip() for c in r)]
    val_cols = [i for i in range(1, len(header)) if i != total_col_idx]
    label = rel_label or p.name
    issues: list[str] = []

    if total_col_idx is not None:
        for r in data_rows:
            if len(r) <= total_col_idx:
                continue
            try:
                declared_tot = float(r[total_col_idx].replace(",", ""))
                row_sum = sum(float(r[c].replace(",", "")) for c in val_cols if c < len(r) and r[c].strip())
            except ValueError:
                continue
            base = abs(declared_tot) or abs(row_sum) or 1.0
            rel = abs(row_sum - declared_tot) / base
            if rel > rel_tol:
                issues.append(f"行 `{r[0]}` 之和 {row_sum:,.2f} ≠ 声明合计 {declared_tot:,.2f}（差 {rel*100:.2f}%）")

    if total_row_idx is not None:
        tot_row = rows[total_row_idx]
        for c in val_cols:
            if c >= len(tot_row) or not tot_row[c].strip():
                continue
            try:
                declared_tot = float(tot_row[c].replace(",", ""))
                col_sum = sum(float(r[c].replace(",", "")) for r in data_rows if c < len(r) and r[c].strip())
            except ValueError:
                continue
            base = abs(declared_tot) or abs(col_sum) or 1.0
            rel = abs(col_sum - declared_tot) / base
            if rel > rel_tol:
                issues.append(f"列 `{header[c]}` 之和 {col_sum:,.2f} ≠ 声明合计 {declared_tot:,.2f}（差 {rel*100:.2f}%）")

    if not issues:
        return None
    return InvariantFinding(
        code="CONSERVATION_OR_AREA_VIOLATION",
        severity="blocking",
        dataset=label,
        message=f"{label} 转移矩阵边际不守恒（容差 {rel_tol*100:.1f}%）：" + "；".join(issues[:3]),
        detail="；".join(issues[:6]),
    )


# ------------------------------------------------------------ V-B4: 分类栅格值域完整性 & 物理像元尺度


def check_categorical_raster_integrity(
    input_unique_values: set[float],
    output_raster_path: str | Path,
    *,
    rel_label: str = "",
) -> InvariantFinding | None:
    """V-B4：检验分类栅格产出是否出现输入不存在的新编码（双线性/三次插值污染铁证）。"""
    from ..forensics.raster_scan import profile_raster_forensics

    p = Path(output_raster_path)
    if not p.is_file() or not input_unique_values:
        return None
    try:
        rf, _wkid, _name = profile_raster_forensics(p)
    except Exception:
        return None
    label = rel_label or p.name

    # 若输出变成浮点型且唯一值暴涨，直接说明被连续插值污染
    if "float" in str(rf.dtype).lower() and (rf.unique_value_count is None or rf.unique_value_count > len(input_unique_values)):
        return InvariantFinding(
            code="CATEGORICAL_VALUE_CORRUPTION",
            severity="blocking",
            dataset=label,
            message=f"分类栅格产出 {label} 变为浮点类型（dtype={rf.dtype}, unique={rf.unique_value_count}），疑似误用 BILINEAR/CUBIC 插值",
            detail="分类/土地利用栅格重投影与重采样必须使用 NEAREST/MAJORITY 并保持整型编码集合不变。",
            claimed=rf.unique_value_count,
            measured=sorted(input_unique_values),
            correction={"recommended_resampling": "NEAREST"},
        )

    if rf.unique_values:
        out_vals = {round(float(v), 6) for v in rf.unique_values}
        in_vals = {round(float(v), 6) for v in input_unique_values}
        # 排除常见 nodata 占位值（如 0, 255, -9999）
        extra = sorted(v for v in (out_vals - in_vals) if v not in {0.0, 255.0, -9999.0, -32768.0})
        if extra:
            return InvariantFinding(
                code="CATEGORICAL_VALUE_CORRUPTION",
                severity="blocking",
                dataset=label,
                message=(
                    f"分类栅格产出 {label} 出现输入中不存在的新编码 {extra[:10]}（疑似 BILINEAR/CUBIC 插值污染）"
                ),
                detail=f"输入合法编码={sorted(in_vals)[:20]}，输出非法新增编码={extra[:20]}；必须改用 NEAREST 重采样。",
                claimed=sorted(out_vals)[:20],
                measured=sorted(in_vals)[:20],
                correction={"recommended_resampling": "NEAREST", "unexpected_values": extra[:10]},
            )
    elif rf.unique_value_count is not None and rf.unique_value_count > max(len(input_unique_values) + 2, 64):
        return InvariantFinding(
            code="CATEGORICAL_VALUE_CORRUPTION",
            severity="blocking",
            dataset=label,
            message=(
                f"分类栅格产出 {label} 唯一值数量暴增至 {rf.unique_value_count}（输入仅 {len(input_unique_values)} 类），"
                "疑似误用双线性/三次插值"
            ),
            detail="分类栅格必须使用 NEAREST 重采样。",
            claimed=rf.unique_value_count,
            measured=len(input_unique_values),
            correction={"recommended_resampling": "NEAREST"},
        )
    return None


def check_raster_physical_cell_size(
    output_raster_path: str | Path,
    expected_cell_m: float,
    *,
    rel_label: str = "",
    rel_tol: float = 0.02,
) -> InvariantFinding | None:
    """V-B4：检验输出栅格物理像元尺寸（米）是否与声明/需求一致（防 0.001° 冒充 1000m）。"""
    from ..forensics.raster_scan import profile_raster_forensics

    if expected_cell_m <= 0:
        return None
    p = Path(output_raster_path)
    if not p.is_file():
        return None
    try:
        rf, _wkid, _name = profile_raster_forensics(p)
    except Exception:
        return None
    if rf.cell_size_meters_at_center_lat is None:
        return None
    mx, my = rf.cell_size_meters_at_center_lat
    mean_m = 0.5 * (mx + my)
    rel_diff = abs(mean_m - expected_cell_m) / expected_cell_m
    if rel_diff <= rel_tol:
        return None
    label = rel_label or p.name
    return InvariantFinding(
        code="CONSERVATION_OR_AREA_VIOLATION",
        severity="blocking",
        dataset=label,
        message=(
            f"栅格 {label} 实测物理像元尺寸 {mx:.1f}m×{my:.1f}m 与声明/目标 {expected_cell_m:g}m "
            f"偏差 {rel_diff*100:.1f}% > {rel_tol*100:.1f}%"
        ),
        detail="常见于在地理坐标系（度）上直接填 0.001° 冒充 1000m，请先投影到米制坐标系再重采样。",
        claimed=expected_cell_m,
        measured=round(mean_m, 2),
    )


# ------------------------------------------------------------ 总入口 run_invariant_audit


def run_invariant_audit(
    workspace: str | Path,
    *,
    forensics: Any | None = None,
    provenance: Any | None = None,
    provenance_mode: Literal["verify", "autofill_missing"] = "verify",
    max_topo_seconds: float = 2.0,
    allow_fast_python: bool = True,
    seal_evidence: bool = False,
    trace_path: str | Path | None = None,
) -> InvariantAuditReport:
    """执行模块 B 全套确定性空间物理与守恒硬门禁（<2s，0 LLM token）。"""
    t0 = time.monotonic()
    ws = Path(workspace)
    blocking: list[InvariantFinding] = []
    advisory: list[InvariantFinding] = []
    corrections: dict[str, Any] = {}

    # 加载模块 A 体检报告与执行血缘
    if forensics is None:
        from ..forensics.profiler import load_forensics_report

        forensics = load_forensics_report(ws)
    if provenance is None:
        from ..runtime.provenance import ProvenanceTracker

        tracker = ProvenanceTracker(ws)
        tracker.sync_primitive_events()
        provenance = tracker.snapshot
    else:
        from ..runtime.provenance import ProvenanceTracker, sync_primitive_events_into_snapshot

        if isinstance(provenance, ProvenanceTracker):
            provenance.sync_primitive_events()
            provenance = provenance.snapshot
        elif hasattr(provenance, "events") and hasattr(provenance, "extra"):
            sync_primitive_events_into_snapshot(ws, provenance)

    out_vectors = _iter_output_files(ws, {".shp", ".geojson"})
    out_rasters = _iter_output_files(ws, {".tif", ".tiff"})
    out_csvs = _iter_output_files(ws, {".csv"})

    # 1c) 源图层重叠基线：只扫一次，供所有产出面层共用（DAIR-597）
    source_baseline: dict[str, Any] = {}

    def _source_overlap_baseline() -> tuple[float, str]:
        if "value" not in source_baseline:
            ratio, label, warning = _scan_source_overlap_baseline(
                ws, max_seconds=max_topo_seconds, allow_fast_python=allow_fast_python
            )
            if warning:
                advisory.append(
                    InvariantFinding(
                        code=_SOURCE_OVERLAP_CODE,
                        severity="advisory",
                        dataset="input/",
                        message="输入面层重叠基线扫描未完整覆盖（超时/异常或跳过 >5000 要素面层）",
                        detail=warning,
                    )
                )
            source_baseline["value"] = (ratio, label)
        return source_baseline["value"]

    # 1) CRS_LIE_UNRESOLVED + V-B1 平面 vs 椭球双口径面积 + V-B5 输出面拓扑重叠
    lie_declared_wkids: set[int] = set()
    if forensics is not None and isinstance(getattr(forensics, "datasets", None), dict):
        for ds in forensics.datasets.values():
            if ds.crs is not None and ds.crs.crs_verdict == "CONTRADICTED_LIE" and ds.crs.declared_wkid is not None:
                lie_declared_wkids.add(int(ds.crs.declared_wkid))

    for vp in out_vectors:
        rel = _rel_posix(vp, ws)
        # 1a) 输出自身是否仍带谎报 CRS（声明 4326 但坐标为米制）
        try:
            from ..forensics.china_crs import analyze_crs
            from ..forensics.topology_scan import extract_vector_metadata, scan_vector_topology

            meta = extract_vector_metadata(vp, include_centroids=False)
            out_crs = analyze_crs(
                declared_wkid=meta.get("declared_wkid"),
                declared_name=str(meta.get("declared_name") or ""),
                coord_bbox=meta.get("coord_bbox"),
            )
            if out_crs.crs_verdict == "CONTRADICTED_LIE":
                blocking.append(
                    InvariantFinding(
                        code="CRS_LIE_UNRESOLVED",
                        severity="blocking",
                        dataset=rel,
                        message=f"产出矢量 {rel} 仍携带与坐标物理矛盾的假 CRS（{out_crs.declared_name or out_crs.declared_wkid}）",
                        detail=f"坐标包络 {out_crs.coord_bbox} 与声明 CRS 矛盾，必须先 DefineProjection 纠偏后再产出。",
                    )
                )

            # 1b) V-B1：平面面积 vs 椭球面积（>1.5% 阻断）
            geod_finding = check_planar_vs_geodesic_area(
                vp, rel_label=rel, declared_wkid=meta.get("declared_wkid")
            )
            if geod_finding is not None:
                blocking.append(geod_finding)
                if geod_finding.correction:
                    corrections[f"area_crs:{rel}"] = geod_finding.correction

            # 1c) V-B5：输出面层拓扑重叠（排除 buffer/overlay 类产物）
            is_overlap_allowed = any(tok in vp.stem.lower() for tok in _OVERLAP_ALLOWED_NAME_HINTS)
            if meta.get("geom_type") == "Polygon" and not is_overlap_allowed:
                out_feature_count = int(meta.get("feature_count") or 0)
                if out_feature_count > 5000:
                    advisory.append(
                        InvariantFinding(
                            code=_OVERLAP_SKIPPED_CODE,
                            severity="advisory",
                            dataset=rel,
                            message=(
                                f"产出面层 {rel} 要素数 {out_feature_count} > 5000，"
                                "跳过拓扑重叠检查（不参与 TOPOLOGY_OVERLAP_UNHANDLED 判定）"
                            ),
                            detail="超过单层要素数上限 5000，未计算重叠率；若有重复/重叠要素需人工复核。",
                            claimed=0,
                            measured=out_feature_count,
                        )
                    )
                else:
                    topo = scan_vector_topology(
                        vp,
                        effective_epsg=out_crs.inferred_wkid or meta.get("declared_wkid"),
                        declared_name=str(meta.get("declared_name") or ""),
                        coord_bbox=meta.get("coord_bbox"),
                        max_seconds=max_topo_seconds,
                        allow_fast_python=allow_fast_python,
                    )
                    source_max_ratio, source_label = _source_overlap_baseline()
                    threshold = max(source_max_ratio + _SOURCE_OVERLAP_TOLERANCE, 0.001)
                    if topo.overlap_ratio > threshold and topo.overlap_pair_count > 0:
                        baseline_note = (
                            f"；源图层基线 source_max_ratio={source_max_ratio*100:.2f}%"
                            f"（{source_label}）+ 0.1% 容差"
                            if source_max_ratio > 0
                            else "；无可用输入面层基线，按 0.1% 口径"
                        )
                        blocking.append(
                            InvariantFinding(
                                code="TOPOLOGY_OVERLAP_UNHANDLED",
                                severity="blocking",
                                dataset=rel,
                                message=(
                                    f"产出面层 {rel} 存在未处理的拓扑重叠：{topo.overlap_pair_count} 对，"
                                    f"重叠面积 {topo.overlap_area_m2/1e6:,.2f} km²"
                                    f"（占比 {topo.overlap_ratio*100:.2f}% > 阈值 {threshold*100:.2f}%）"
                                ),
                                detail=(
                                    "未要求重叠的交付面层必须先按主键 Dissolve 或去重清洗，避免面积静默通胀"
                                    + baseline_note
                                    + "。"
                                ),
                                claimed=0.0,
                                measured=round(topo.overlap_ratio, 6),
                            )
                        )
        except Exception as exc:
            logger.debug("invariant vector check failed %s: %s", vp, exc)

    # 2) V-B2：守恒与混合单位线性反演（衔接 DAIR-562 F5，永不标 not cheap）
    try:
        from ..engine.cheap_facts import run_workspace_conservation_checks

        cons_items = run_workspace_conservation_checks(ws)
        per_county_inv = None
        for item in cons_items:
            if item.get("ok"):
                continue
            ctype = str(item.get("type") or "")
            cpath = str(item.get("path") or "output")
            detail = str(item.get("detail") or "")
            data = item.get("data") if isinstance(item.get("data"), dict) else {}
            corr: dict[str, Any] | None = None
            if ctype == "dimension.unit_feasibility":
                if per_county_inv is None:
                    per_county_inv, _lpath = _try_per_county_mixed_unit_check(ws)
                if per_county_inv and per_county_inv.get("mixed_units"):
                    corr = {
                        "inferred_batch_units": per_county_inv["best_assignment"],
                        "mixed_median_err": per_county_inv["best_median_err"],
                        "single_best_unit": per_county_inv["single_best_unit"],
                        "single_best_err": per_county_inv["single_best_err"],
                        "expected_total_km2": round(per_county_inv["expected_total_m2"] / 1e6, 2),
                    }
                    corrections["mixed_unit_inversion"] = corr
                    detail += (
                        f"；逐区线性反演最优解={per_county_inv['best_assignment']}"
                        f"（中位误差 {per_county_inv['best_median_err']*100:.2f}% vs 单一单位 "
                        f"{per_county_inv['single_best_unit']} 误差 {per_county_inv['single_best_err']*100:.2f}%）"
                    )
                elif data.get("inferred_batch_units"):
                    corr = {"inferred_batch_units": data["inferred_batch_units"]}
                    corrections["mixed_unit_inversion"] = corr
            blocking.append(
                InvariantFinding(
                    code="CONSERVATION_OR_AREA_VIOLATION",
                    severity="blocking",
                    dataset=cpath,
                    message=f"{ctype}: {item.get('detail')}",
                    detail=detail,
                    claimed=data.get("output_total_km2"),
                    measured=data.get("inferred_total_km2") or data.get("ref_area_km2"),
                    correction=corr,
                )
            )
    except Exception as exc:
        logger.debug("invariant conservation check failed: %s", exc)

    # 3) V-B3：土地利用转移矩阵边际恒等 + 输入→产出空间分摊总量守恒（如人口分摊前后总量消失/归零）
    for cf in out_csvs:
        tm_finding = check_transition_matrix_csv(cf, rel_label=_rel_posix(cf, ws))
        if tm_finding is not None:
            blocking.append(tm_finding)

    # 空间分摊总量守恒：输入矢量存在正总量属性（如 pop/population/gdp）而同名字段在产出矢量中归零
    # （典型如缺失 CRS 导致叠加交集为空，sum(pop) 从 20,000,000 掉成 0.0）
    _MASS_FIELD_HINTS = ("pop", "population", "gdp", "count", "num", "人口", "总量")
    try:
        from ..engine.cheap_facts import read_dbf_stats

        in_dir = ws / "input"
        if in_dir.is_dir() and out_vectors:
            in_mass: dict[str, tuple[str, float]] = {}
            for in_shp in sorted(in_dir.rglob("*.shp")):
                dbf = read_dbf_stats(in_shp)
                if not dbf:
                    continue
                for fname, fstat in (dbf.get("field_stats") or {}).items():
                    low_f = fname.lower()
                    if any(tok == low_f or low_f.startswith(tok + "_") or low_f.endswith("_" + tok) for tok in _MASS_FIELD_HINTS):
                        sval = float(fstat.get("sum") or 0.0)
                        if sval > 0:
                            in_mass.setdefault(low_f, (_rel_posix(in_shp, ws), sval))
            if in_mass:
                has_crs_disjoint = bool(
                    forensics is not None
                    and (
                        any(a.get("code") == "CROSS_LAYER_BBOX_DISJOINT" for a in (getattr(forensics, "cross_layer_alerts", None) or []))
                        or any(
                            ds.crs is not None and ds.crs.crs_verdict in ("MISSING", "CONTRADICTED_LIE")
                            for ds in (getattr(forensics, "datasets", None) or {}).values()
                        )
                    )
                )
                for out_shp in out_vectors:
                    if out_shp.suffix.lower() != ".shp":
                        continue
                    dbf = read_dbf_stats(out_shp)
                    if not dbf:
                        continue
                    rel_out = _rel_posix(out_shp, ws)
                    for fname, fstat in (dbf.get("field_stats") or {}).items():
                        low_f = fname.lower()
                        if low_f not in in_mass:
                            continue
                        src_rel, src_sum = in_mass[low_f]
                        out_sum = float(fstat.get("sum") or 0.0)
                        rel_diff = abs(out_sum - src_sum) / src_sum
                        if out_sum == 0.0 or (has_crs_disjoint and rel_diff > 0.02):
                            blocking.append(
                                InvariantFinding(
                                    code="CONSERVATION_OR_AREA_VIOLATION",
                                    severity="blocking",
                                    dataset=rel_out,
                                    message=(
                                        f"空间分摊总量不守恒：{rel_out}.{fname} 合计={out_sum:,.2f}，"
                                        f"而源图层 {src_rel}.{fname} 合计={src_sum:,.2f}（偏差 {rel_diff*100:.1f}%）"
                                    ),
                                    detail="常见于叠加前未修复缺失/不一致的 CRS 导致空间相交为空或部分丢失。",
                                    claimed=round(out_sum, 4),
                                    measured=round(src_sum, 4),
                                )
                            )
    except Exception as exc:
        logger.debug("mass conservation check failed: %s", exc)

    # 4) V-B4：分类栅格编码完整性 + 物理像元尺度校验
    cat_input_vals: set[float] = set()
    if forensics is not None and isinstance(getattr(forensics, "datasets", None), dict):
        for ds in forensics.datasets.values():
            if ds.kind == "raster" and ds.raster is not None and ds.raster.data_nature in ("CATEGORICAL", "BINARY_MASK"):
                if ds.raster.unique_values:
                    cat_input_vals.update(float(v) for v in ds.raster.unique_values)

    dec_data: dict[str, Any] = {}
    dec_path = ws / "output" / "decisions.json"
    if dec_path.is_file():
        try:
            loaded = json.loads(dec_path.read_text(encoding="utf-8-sig"))
            if isinstance(loaded, dict):
                dec_data = loaded
        except Exception:
            pass

    raw_expected_cell = dec_data.get("resample_cell_m")
    expected_cell_m: float | None = None
    if raw_expected_cell is not None:
        try:
            v = float(raw_expected_cell)
            if v > 0:
                expected_cell_m = v
        except (TypeError, ValueError):
            pass

    for rp in out_rasters:
        rel = _rel_posix(rp, ws)
        if cat_input_vals:
            cf_find = check_categorical_raster_integrity(cat_input_vals, rp, rel_label=rel)
            if cf_find is not None:
                blocking.append(cf_find)
        if expected_cell_m is not None:
            # 若 resample_cell_m 明显写成了度（< 1.0，如 0.001 冒充 1000m），直接阻断
            if expected_cell_m < 0.5:
                blocking.append(
                    InvariantFinding(
                        code="CONSERVATION_OR_AREA_VIOLATION",
                        severity="blocking",
                        dataset=rel,
                        message=f"decisions.json 声明 resample_cell_m={expected_cell_m} 疑似把经纬度当米制像元",
                        detail="米制像元尺寸不应小于 0.5m（常见为把 0.001° 误填为米）。",
                        claimed=expected_cell_m,
                    )
                )
            else:
                cell_find = check_raster_physical_cell_size(rp, expected_cell_m, rel_label=rel)
                if cell_find is not None:
                    blocking.append(cell_find)

    # 4b) V-B6：模块 C 专家原语内建不变量与双引擎一致性审计（仅看各产物的最新原语事件，不误拦已修复任务）
    try:
        prim_ops = provenance.all_primitive_ops() if hasattr(provenance, "all_primitive_ops") else []
        if prim_ops:
            latest_by_output: dict[str, dict[str, Any]] = {}
            latest_no_out_by_pid: dict[str, dict[str, Any]] = {}
            succeeded_pids: set[str] = set()
            for idx, rec in enumerate(prim_ops):
                if not isinstance(rec, Mapping):
                    continue
                pid = str(rec.get("primitive_id") or "")
                rec_out = rec.get("outputs")
                out_paths = (
                    [str(v).strip().replace("\\", "/") for v in rec_out.values() if v]
                    if isinstance(rec_out, Mapping)
                    else []
                )
                if out_paths:
                    for opath in out_paths:
                        latest_by_output[opath.lower()] = dict(rec)
                if pid:
                    if rec.get("ok"):
                        succeeded_pids.add(pid)
                        latest_no_out_by_pid.pop(pid, None)
                    elif not out_paths:
                        latest_no_out_by_pid[pid] = dict(rec)

            def _map_primitive_blocking_code(inv: Mapping[str, Any], family: str) -> str:
                explicit = str(inv.get("blocking_code") or "").strip()
                if explicit in BLOCKING_INVARIANT_CODES:
                    return explicit
                name = str(inv.get("name") or "").lower()
                if any(tok in name for tok in ("categorical", "spurious", "fake_class")):
                    return "CATEGORICAL_VALUE_CORRUPTION"
                if any(tok in name for tok in ("crs", "datum", "gcj", "roundtrip_precision", "residual_or_iou")):
                    return "CRS_LIE_UNRESOLVED"
                if any(tok in name for tok in ("overlap", "topology")):
                    return "TOPOLOGY_OVERLAP_UNHANDLED"
                return "CONSERVATION_OR_AREA_VIOLATION"

            active_records: list[tuple[str, dict[str, Any]]] = []
            seen_eids: set[str] = set()
            for opath_low, rec in latest_by_output.items():
                eid = str(rec.get("event_id") or f"out:{opath_low}")
                if eid not in seen_eids:
                    seen_eids.add(eid)
                    active_records.append((opath_low, rec))
            for pid, rec in latest_no_out_by_pid.items():
                eid = str(rec.get("event_id") or f"pid:{pid}")
                if eid not in seen_eids:
                    seen_eids.add(eid)
                    active_records.append((pid, rec))

            for label_key, rec in active_records:
                pid = str(rec.get("primitive_id") or label_key)
                fam = str(rec.get("family") or "")
                invs = rec.get("invariants_checked") or []
                for inv in invs:
                    if not isinstance(inv, Mapping):
                        continue
                    if inv.get("passed", True):
                        continue
                    sev = str(inv.get("severity") or "blocking")
                    if sev != "blocking":
                        advisory.append(
                            InvariantFinding(
                                code="PRIMITIVE_ADVISORY",
                                severity="advisory",
                                dataset=label_key,
                                message=f"[{pid}] {inv.get('name')}: {inv.get('detail') or 'advisory'}",
                                claimed=inv.get("claimed"),
                                measured=inv.get("measured"),
                            )
                        )
                        continue
                    mapped_code = _map_primitive_blocking_code(inv, fam)
                    blocking.append(
                        InvariantFinding(
                            code=mapped_code,
                            severity="blocking",
                            dataset=label_key,
                            message=(
                                f"原语 {pid} 内建不变量 `{inv.get('name')}` 失败："
                                f"{inv.get('detail') or '未通过物理/数学校验'}"
                            ),
                            detail=f"primitive={pid}, engine={rec.get('engine_used')}, invariant={inv.get('name')}",
                            claimed=inv.get("claimed"),
                            measured=inv.get("measured"),
                        )
                    )
                cc = rec.get("cross_check")
                if (
                    isinstance(cc, Mapping)
                    and cc.get("enabled")
                    and (not cc.get("passed", True))
                    and (not cc.get("skipped_reason"))
                ):
                    blocking.append(
                        InvariantFinding(
                            code="CONSERVATION_OR_AREA_VIOLATION",
                            severity="blocking",
                            dataset=label_key,
                            message=(
                                f"原语 {pid} 双引擎交叉校验未通过"
                                f"（{cc.get('primary_engine')} vs {cc.get('secondary_engine')}，"
                                f"{cc.get('metric_name')} 偏差={cc.get('max_rel_diff')} > 容差 {cc.get('tolerance')}）"
                            ),
                            detail=str(cc.get("detail") or ""),
                            claimed=cc.get("primary_value"),
                            measured=cc.get("secondary_value"),
                        )
                    )
    except Exception as exc:
        logger.debug("primitive V-B6 invariant check failed: %s", exc)

    # 5) V-B5：decisions.json 溯源绑定校验
    try:
        from ..runtime.provenance import verify_and_bind_provenance

        prov_findings = verify_and_bind_provenance(
            ws,
            provenance,
            forensics,
            mode=provenance_mode,
            seal_evidence=seal_evidence,
            trace_path=trace_path,
        )
        for pf in prov_findings:
            if pf.code in BLOCKING_INVARIANT_CODES and pf.severity == "blocking":
                blocking.append(pf)
            else:
                advisory.append(pf)
            if pf.correction:
                corrections[f"provenance:{pf.dataset}"] = pf.correction
    except Exception as exc:
        logger.debug("provenance verify failed: %s", exc)

    # 汇总报告
    gis_contract_block = any(f.code in BLOCKING_INVARIANT_CODES for f in blocking)
    passed = not blocking
    elapsed_ms = int((time.monotonic() - t0) * 1000)
    if passed:
        summary = (
            f"空间物理与守恒硬门禁通过（{elapsed_ms}ms）"
            + (f"，提示 {len(advisory)} 项" if advisory else "")
        )
    else:
        codes = ", ".join(dict.fromkeys(f.code for f in blocking))
        first_msgs = "；".join(f.message for f in blocking[:3])
        summary = f"空间物理与守恒硬门禁阻断（{len(blocking)} 项：{codes}）：{first_msgs}"

    return InvariantAuditReport(
        passed=passed,
        hard_block=gis_contract_block,
        gis_contract_block=gis_contract_block,
        blocking_failures=blocking,
        advisory_warnings=advisory,
        inferred_corrections=corrections,
        elapsed_ms=elapsed_ms,
        summary=summary,
    )


__all__ = [
    "BLOCKING_INVARIANT_CODES",
    "InvariantAuditReport",
    "InvariantFinding",
    "STANDARD_AREA_UNITS_M2",
    "check_categorical_raster_integrity",
    "check_planar_vs_geodesic_area",
    "check_raster_physical_cell_size",
    "check_transition_matrix_csv",
    "run_invariant_audit",
    "solve_mixed_unit_inversion",
]
