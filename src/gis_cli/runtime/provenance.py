# -*- coding: utf-8 -*-
"""Harness 级执行血缘采集与 decisions.json 溯源自动绑定（DAIR-564 §3.2）。

目标：彻底消除「实算对、自述错」的 C 类决算分裂，且不绑死 S7-H，兼容任意任务：
- 采集层（``ProvenanceTracker``）：
  1. AST 静态提取脚本中的 ``DefineProjection`` / ``Project`` / ``ProjectRaster`` /
     ``set_crs`` / ``to_crs`` / ``Resample`` / ``Resampling.*`` / 单位换算系数；
  2. 执行后对 ``output/`` 新增/变更空间文件实测 CRS、要素数、平面与椭球面积（<0.5s）；
  3. 追加落盘到 ``<workspace>/.gis_agent/provenance.json``。
- 校验与绑定层（``verify_and_bind_provenance``）：
  1. 扫描 ``output/decisions.json`` 及含溯源键的 JSON 文件；无此类文件时零误报放行；
  2. 核对 ``source_crs_used`` / ``area_crs`` / ``target_crs_used`` / ``resampling_method`` /
     ``unit_factors`` / ``ops`` 是否与实算血缘和 ``GeoForensicsReport`` 冲突、缺失或被篡改；
  3. ``autofill_missing`` 模式从实算血缘自动回填缺失字段、写入只读完整性摘要
     ``_harness_provenance_verified`` / ``_harness_provenance_digest``，且严格遵守
     ``ops`` append-only（绝不删除或覆写已有条目）。
"""

from __future__ import annotations

import ast
import hashlib
import json
import logging
import math
import re
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal, Mapping, Sequence

logger = logging.getLogger(__name__)

_PROVENANCE_JSON_KEYS = frozenset(
    {
        "source_crs_used",
        "target_crs_used",
        "area_crs",
        "resampling_method",
        "unit_factors",
        "unit_mapping",
        "datum_rectification",
        "snap_grid_applied",
        "hetero_fixes",
        "hydro_params",
        "network_params",
        "spatial_stats_params",
    }
)

_SEALED_KEYS = (
    "source_crs_used",
    "secondary_crs_used",
    "target_crs_used",
    "area_crs",
    "resampling_method",
    "resample_cell_m",
    "unit_factors",
    "unit_mapping",
    "datum_rectification",
    "snap_grid_applied",
    "topology_fixes",
    "dedup_rows_removed",
    "hydro_params",
    "network_params",
    "spatial_stats_params",
    "hetero_fixes",
    "ops",
)

_EPSG_RE = re.compile(r"(?:EPSG\s*[:：]\s*|WKID\s*[:：=]?\s*)?(\d{4,6})", re.IGNORECASE)


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _parse_epsg(value: Any) -> int | None:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value if 1000 <= value <= 999999 else None
    text = str(value).strip()
    if not text:
        return None
    m = _EPSG_RE.search(text)
    if not m:
        return None
    try:
        code = int(m.group(1))
        return code if 1000 <= code <= 999999 else None
    except ValueError:
        return None


_GDAL_RESAMPLING_CODE_MAP: dict[int, str] = {
    0: "NEAREST",
    1: "BILINEAR",
    2: "CUBIC",
    3: "CUBIC",
    4: "LANCZOS",
    5: "AVERAGE",
    6: "MAJORITY",
    7: "GAUSS",
    8: "MAX",
    9: "MIN",
    10: "MED",
    11: "Q1",
    12: "Q3",
    13: "SUM",
    14: "RMS",
}


_MASS_CONSERVING_METHODS: frozenset[str] = frozenset(
    {
        "MASS_CONSERVING",
        "DENSITY_REPROJECT_MULTIPLY",
        "EXACT_SUBPIXEL_SUM",
        "AREA_WEIGHTED_SUM",
        "SUM",
    }
)


def _norm_resampling(value: Any) -> str:
    if value is None or isinstance(value, bool):
        return ""
    if isinstance(value, int):
        return _GDAL_RESAMPLING_CODE_MAP.get(value, str(value))
    raw = str(value).strip().upper()
    if not raw:
        return ""
    if raw.startswith("RESAMPLING."):
        raw = raw.split(".", 1)[1].strip()
    if raw.isdigit():
        code = int(raw)
        if code in _GDAL_RESAMPLING_CODE_MAP:
            return _GDAL_RESAMPLING_CODE_MAP[code]
    if raw in {"NEAREST", "NEAREST_NEIGHBOR", "NN"}:
        return "NEAREST"
    if raw in {"BILINEAR", "LINEAR"}:
        return "BILINEAR"
    if raw in {"CUBIC", "CUBIC_SPLINE", "CUBICSPLINE"}:
        return "CUBIC"
    if raw in {"LANCZOS"}:
        return "LANCZOS"
    if raw in {"MAJORITY", "MODE"}:
        return "MAJORITY"
    if raw in {"AVERAGE", "AVG"}:
        return "AVERAGE"
    if raw in {"GAUSS"}:
        return "GAUSS"
    if raw in {"MAX"}:
        return "MAX"
    if raw in {"MIN"}:
        return "MIN"
    if raw in {"MED", "MEDIAN"}:
        return "MED"
    if raw in {"Q1"}:
        return "Q1"
    if raw in {"Q3"}:
        return "Q3"
    if raw in {"SUM", "EXACT_SUBPIXEL_SUM"}:
        return "SUM"
    if raw in {"RMS"}:
        return "RMS"
    if raw in {"AREA_WEIGHTED_SUM"}:
        return "AREA_WEIGHTED_SUM"
    if raw in {"MASS_CONSERVING"}:
        return "MASS_CONSERVING"
    if raw in {"DENSITY_REPROJECT_MULTIPLY", "DENSITY_REPROJECT"}:
        return "DENSITY_REPROJECT_MULTIPLY"
    return raw


@dataclass
class ExecutionProvenanceEvent:
    seq: int
    engine: Literal["fast_geo", "arcpy"]
    inputs_read: dict[str, dict[str, Any]] = field(default_factory=dict)
    crs_ops: list[dict[str, Any]] = field(default_factory=list)
    resampling_ops: list[dict[str, Any]] = field(default_factory=list)
    unit_factors: list[dict[str, Any]] = field(default_factory=list)
    outputs_written: dict[str, dict[str, Any]] = field(default_factory=dict)
    timestamp: str = ""
    primitive_ops: list[dict[str, Any]] = field(default_factory=list)
    domain_facts: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "ExecutionProvenanceEvent":
        eng = str(raw.get("engine") or "fast_geo")
        engine_lit: Literal["fast_geo", "arcpy"] = "arcpy" if eng == "arcpy" else "fast_geo"
        return cls(
            seq=int(raw.get("seq") or 0),
            engine=engine_lit,
            inputs_read=dict(raw.get("inputs_read") or {}),
            crs_ops=list(raw.get("crs_ops") or []),
            resampling_ops=list(raw.get("resampling_ops") or []),
            unit_factors=list(raw.get("unit_factors") or []),
            outputs_written=dict(raw.get("outputs_written") or {}),
            timestamp=str(raw.get("timestamp") or ""),
            primitive_ops=list(raw.get("primitive_ops") or []),
            domain_facts=dict(raw.get("domain_facts") or {}),
        )


def _deep_merge_domain_facts(dst: dict[str, Any], src: Mapping[str, Any]) -> None:
    for k, v in src.items():
        if v is None:
            continue
        if isinstance(v, Mapping) and isinstance(dst.get(k), dict):
            _deep_merge_domain_facts(dst[k], v)
        elif isinstance(v, Mapping):
            nested: dict[str, Any] = {}
            _deep_merge_domain_facts(nested, v)
            dst[k] = nested
        else:
            dst[k] = v


@dataclass
class ProvenanceSnapshot:
    schema_version: str = "1.0"
    events: list[ExecutionProvenanceEvent] = field(default_factory=list)
    #: 运行期内存保留的最近一次取证封存印章（DAIR-583 P0-3；不依赖磁盘防外部剥离）。
    last_evidence_seal: dict[str, Any] | None = None
    #: 扩展元数据（如 primitive_cursor / primitive_event_ids 等）。
    extra: dict[str, Any] = field(default_factory=dict)

    def all_crs_ops(self) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for ev in self.events:
            out.extend(ev.crs_ops)
        return out

    def all_resampling_ops(self) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for ev in self.events:
            out.extend(ev.resampling_ops)
        return out

    def all_unit_factors(self) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for ev in self.events:
            out.extend(ev.unit_factors)
        return out

    def all_primitive_ops(self) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for ev in self.events:
            out.extend(ev.primitive_ops)
        return out

    def merged_domain_facts(self) -> dict[str, Any]:
        merged: dict[str, Any] = {}
        for ev in self.events:
            if ev.domain_facts:
                _deep_merge_domain_facts(merged, ev.domain_facts)
        return merged

    def latest_outputs(self) -> dict[str, dict[str, Any]]:
        merged: dict[str, dict[str, Any]] = {}
        for ev in self.events:
            for k, v in ev.outputs_written.items():
                merged[k] = dict(v)
        return merged

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "schema_version": self.schema_version,
            "events": [ev.to_dict() for ev in self.events],
        }
        if self.extra:
            payload["extra"] = dict(self.extra)
        return payload

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any] | None) -> "ProvenanceSnapshot":
        if not isinstance(raw, Mapping):
            return cls()
        events = [
            ExecutionProvenanceEvent.from_dict(item)
            for item in (raw.get("events") or [])
            if isinstance(item, Mapping)
        ]
        extra = dict(raw.get("extra") or {}) if isinstance(raw.get("extra"), Mapping) else {}
        return cls(
            schema_version=str(raw.get("schema_version") or "1.0"),
            events=events,
            extra=extra,
        )

    def save(self, path: str | Path) -> Path:
        from ..engine.forensic_guard import harness_writable

        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        with harness_writable(target):
            target.write_text(
                json.dumps(self.to_dict(), ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
        return target

    @classmethod
    def load(cls, path: str | Path) -> "ProvenanceSnapshot":
        target = Path(path)
        if not target.is_file():
            return cls()
        try:
            data = json.loads(target.read_text(encoding="utf-8-sig"))
        except Exception:
            return cls()
        return cls.from_dict(data)


# ------------------------------------------------------------ AST 静态提取


def _call_leaf(func: Any) -> str:
    if isinstance(func, ast.Attribute):
        return func.attr
    if isinstance(func, ast.Name):
        return func.id
    return ""


def _canonical_tool(name: str) -> str:
    for suffix in ("_management", "_analysis", "_conversion"):
        if name.endswith(suffix):
            return name[: -len(suffix)]
    return name


def _const_val(node: Any, env: Mapping[str, Any]) -> Any:
    if node is None:
        return None
    if isinstance(node, ast.Constant):
        return node.value
    if isinstance(node, ast.Name):
        return env.get(node.id)
    if isinstance(node, ast.Attribute):
        # Resampling.nearest -> "nearest"
        return node.attr
    if isinstance(node, ast.Call):
        leaf = _call_leaf(node.func)
        if leaf in {"SpatialReference", "from_epsg", "from_user_input", "CRS"} and node.args:
            return _const_val(node.args[0], env)
        if leaf in {"str", "Path", "abspath", "normpath"} and node.args:
            return _const_val(node.args[0], env)
    if isinstance(node, ast.BinOp):
        left = _const_val(node.left, env)
        right = _const_val(node.right, env)
        if isinstance(node.op, ast.Div) and isinstance(left, (int, float)) and isinstance(right, (int, float)) and right != 0:
            return float(left) / float(right)
        if isinstance(node.op, ast.Mult) and isinstance(left, (int, float)) and isinstance(right, (int, float)):
            return float(left) * float(right)
        if isinstance(node.op, ast.Add) and isinstance(left, str) and isinstance(right, str):
            return left + right
    return None


def _kw_or_pos(node: ast.Call, pos: int, names: Sequence[str], env: Mapping[str, Any]) -> Any:
    for kw in node.keywords:
        if kw.arg in names:
            return _const_val(kw.value, env)
    if len(node.args) > pos:
        return _const_val(node.args[pos], env)
    return None


#: 识别代码内交付/落盘写操作的函数名集合（区分只读探查打印 vs 真实交付/量算落盘，DAIR-583 P0-1）。
_DELIVERABLE_WRITE_LEAVES = frozenset(
    {
        "to_file",
        "to_csv",
        "to_json",
        "to_parquet",
        "to_excel",
        "to_feather",
        "write_dataframe",
        "write_text",
        "write_bytes",
        "dump",
        "save",
        "CopyFeatures",
        "CopyRaster",
        "FeatureClassToFeatureClass",
        "FeatureClassToShapefile",
        "Project",
        "ProjectRaster",
        "Resample",
        "Buffer",
        "Clip",
        "Intersect",
        "Union",
        "Dissolve",
        "PairwiseIntersect",
        "PairwiseBuffer",
        "SpatialJoin",
        "ZonalStatistics",
        "ZonalStatisticsAsTable",
        "PolygonToRaster",
        "TableToTable",
        "ExportFeatures",
        "CreateFeatureclass",
        "InsertCursor",
        "UpdateCursor",
        "CalculateField",
        "CalculateGeometryAttributes",
    }
)

_PRINT_LIKE_LEAVES = frozenset({"print", "pprint", "debug", "info", "warning"})


def _is_temp_or_memory_path(raw: Any) -> bool:
    """判断路径是否明显是临时/内存中间路径（如 in_memory / _work / tmp_）。"""
    text = str(raw or "").strip().replace("\\", "/").lower()
    if not text:
        return False
    if text.startswith(("in_memory/", "memory/", "in_memory", "memory")):
        return True
    parts = [seg for seg in text.split("/") if seg]
    return any(
        seg in {"_work", "tmp", "temp", "scratch"}
        or seg.startswith(("_", "tmp_", "temp_", "scratch_"))
        for seg in parts
    )


def _is_deliverable_artifact_path(raw: str) -> bool:
    """判断产出路径是否属于正式数据交付物（排除 decisions.json 本身与临时过程件）。"""
    text = str(raw or "").strip()
    if not text:
        return False
    name = Path(text).name.lower()
    if name == "decisions.json":
        return False
    return not _is_temp_or_memory_path(text)


def _build_parent_map(tree: ast.AST) -> dict[ast.AST, ast.AST]:
    parents: dict[ast.AST, ast.AST] = {}
    for parent in ast.walk(tree):
        for child in ast.iter_child_nodes(parent):
            parents[child] = parent
    return parents


def _is_inside_print_call(node: ast.AST, parents: Mapping[ast.AST, ast.AST]) -> bool:
    curr: ast.AST | None = parents.get(node)
    while curr is not None:
        if isinstance(curr, ast.Call):
            leaf = _call_leaf(curr.func)
            if leaf in _PRINT_LIKE_LEAVES:
                return True
        if isinstance(curr, ast.stmt):
            break
        curr = parents.get(curr)
    return False


def _assigned_simple_var(node: ast.AST, parents: Mapping[ast.AST, ast.AST]) -> str | None:
    """若表达式属于 ``var = ...to_crs(...)`` 的右值，返回目标变量名。"""
    curr: ast.AST | None = node
    while curr is not None:
        parent = parents.get(curr)
        if isinstance(parent, ast.Assign) and parent.value is curr:
            if len(parent.targets) == 1 and isinstance(parent.targets[0], ast.Name):
                return parent.targets[0].id
            return None
        if isinstance(parent, ast.AnnAssign) and parent.value is curr:
            if isinstance(parent.target, ast.Name):
                return parent.target.id
            return None
        if isinstance(parent, (ast.Attribute, ast.Call, ast.Subscript)):
            curr = parent
            continue
        return None
    return None


def _var_only_used_in_print(
    var_name: str,
    tree: ast.AST,
    parents: Mapping[ast.AST, ast.AST],
    _visited: set[str] | None = None,
) -> bool:
    """判断局部变量是否**只**被 print/logging 读取（含经中间标量赋值再 print，从未流入写盘/导出）。"""
    visited = set(_visited or ())
    if var_name in visited:
        # 自引用重赋值（如 `gdf = gdf.to_crs(6933)`）不是只读打印变量
        return False
    visited.add(var_name)
    loads = [
        n
        for n in ast.walk(tree)
        if isinstance(n, ast.Name) and n.id == var_name and isinstance(n.ctx, ast.Load)
    ]
    if not loads:
        return False
    saw_print = False
    for load in loads:
        if _is_inside_print_call(load, parents):
            saw_print = True
            continue
        # 若仅用于给另一个临时变量赋值（如 `km2 = ca.geometry.area.sum()/1e6; print(km2)`），递归核验目标变量
        curr: ast.AST | None = load
        derived_var: str | None = None
        while curr is not None:
            parent = parents.get(curr)
            if isinstance(parent, ast.Assign) and parent.value is curr:
                if len(parent.targets) == 1 and isinstance(parent.targets[0], ast.Name):
                    derived_var = parent.targets[0].id
                break
            if isinstance(parent, ast.AnnAssign) and parent.value is curr:
                if isinstance(parent.target, ast.Name):
                    derived_var = parent.target.id
                break
            if isinstance(parent, ast.stmt):
                break
            curr = parent
        if derived_var and derived_var != var_name and _var_only_used_in_print(derived_var, tree, parents, visited):
            saw_print = True
            continue
        return False
    return saw_print


def _code_has_deliverable_write(tree: ast.AST, env: Mapping[str, Any]) -> bool:
    """判断脚本 AST 是否包含真实的交付/落盘写操作（区别于纯 print 探查）。"""
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        leaf = _canonical_tool(_call_leaf(node.func))
        if leaf in _DELIVERABLE_WRITE_LEAVES:
            # Project/ProjectRaster 若明确写到临时/内存路径，本身不算交付写盘（仍需看是否有其他落盘）
            if leaf in {"Project", "ProjectRaster"}:
                out_p = _kw_or_pos(node, 1, ("out_dataset", "out_raster"), env)
                if out_p and _is_temp_or_memory_path(out_p):
                    continue
            return True
        if leaf == "open":
            mode_val = _kw_or_pos(node, 1, ("mode",), env)
            if isinstance(mode_val, str) and any(ch in mode_val for ch in ("w", "a", "x", "+")):
                path_val = str(_kw_or_pos(node, 0, ("file", "path"), env) or "").lower()
                if ".gis_agent" not in path_val and "decisions.json" not in path_val:
                    return True
    return False


def _code_has_print(tree: ast.AST) -> bool:
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and _call_leaf(node.func) in _PRINT_LIKE_LEAVES:
            return True
    return False


def _extract_code_provenance(code: str) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]], dict[str, dict[str, Any]]]:
    """从 Python/ArcPy 代码 AST 静态提取 CRS 操作、重采样方法、单位换算系数与读取输入。

    DAIR-583 P0-1：为每个投影算子标注 ``role``（``delivery`` / ``computation`` / ``exploratory``），
    严格区分只读探查打印（如 ``ca = c.to_crs(3857); print(...)``）与真实交付/量算落盘路径。
    """
    crs_ops: list[dict[str, Any]] = []
    resampling_ops: list[dict[str, Any]] = []
    unit_factors: list[dict[str, Any]] = []
    inputs_read: dict[str, dict[str, Any]] = {}

    if not code or not code.strip():
        return crs_ops, resampling_ops, unit_factors, inputs_read
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return crs_ops, resampling_ops, unit_factors, inputs_read

    parents = _build_parent_map(tree)

    # 轻量变量表（追踪 sr = SpatialReference(4547), src = "input/county.shp", MU = 666.6667）
    env: dict[str, Any] = {}
    for _ in range(2):
        for node in ast.walk(tree):
            if isinstance(node, ast.Assign):
                val = _const_val(node.value, env)
                if val is not None:
                    for t in node.targets:
                        if isinstance(t, ast.Name):
                            env[t.id] = val
            elif isinstance(node, ast.AnnAssign) and node.value is not None and isinstance(node.target, ast.Name):
                val = _const_val(node.value, env)
                if val is not None:
                    env[node.target.id] = val

    has_deliverable_write = _code_has_deliverable_write(tree, env)
    has_print = _code_has_print(tree)

    for node in ast.walk(tree):
        # 字典常量里提取单位换算系数（如 {"2018": 666.6667, "2022": 10000} 或 {"mu": 666.6667, "ha": 10000}）
        if isinstance(node, ast.Dict):
            for k_node, v_node in zip(node.keys, node.values):
                kv = _const_val(k_node, env)
                vv = _const_val(v_node, env)
                if kv is None or not isinstance(vv, (int, float)) or isinstance(vv, bool):
                    continue
                k_str = str(kv).strip()
                fval = float(vv)
                if _looks_like_area_factor(k_str, fval):
                    unit_factors.append({"group": k_str, "factor_to_m2": _normalize_factor_to_m2(fval)})
            continue

        if not isinstance(node, ast.Call):
            continue
        leaf = _canonical_tool(_call_leaf(node.func))

        if leaf == "DefineProjection":
            path_val = _kw_or_pos(node, 0, ("in_dataset",), env)
            epsg = _parse_epsg(_kw_or_pos(node, 1, ("coor_system",), env))
            if epsg is not None:
                crs_ops.append({"op": "DefineProjection", "path": str(path_val or ""), "epsg": epsg, "role": "delivery"})
                if path_val:
                    inputs_read[str(path_val)] = {"define_proj_wkid": epsg}
        elif leaf == "Project":
            in_p = _kw_or_pos(node, 0, ("in_dataset",), env)
            out_p = _kw_or_pos(node, 1, ("out_dataset",), env)
            epsg = _parse_epsg(_kw_or_pos(node, 2, ("out_coor_system",), env))
            if epsg is not None:
                out_str = str(out_p or "")
                role = "computation" if (out_str and _is_temp_or_memory_path(out_str)) else "delivery"
                crs_ops.append({"op": "Project", "path": str(in_p or ""), "out_path": out_str, "epsg": epsg, "role": role})
        elif leaf == "ProjectRaster":
            in_p = _kw_or_pos(node, 0, ("in_raster",), env)
            out_p = _kw_or_pos(node, 1, ("out_raster",), env)
            epsg = _parse_epsg(_kw_or_pos(node, 2, ("out_coor_system",), env))
            resamp = _kw_or_pos(node, 3, ("resampling_type",), env)
            if epsg is not None:
                out_str = str(out_p or "")
                role = "computation" if (out_str and _is_temp_or_memory_path(out_str)) else "delivery"
                crs_ops.append({"op": "ProjectRaster", "path": str(in_p or ""), "out_path": out_str, "epsg": epsg, "role": role})
            norm_r = _norm_resampling(resamp)
            if norm_r:
                resampling_ops.append({"path": str(in_p or ""), "out_path": str(out_p or ""), "method": norm_r})
        elif leaf == "Resample":
            in_p = _kw_or_pos(node, 0, ("in_raster",), env)
            out_p = _kw_or_pos(node, 1, ("out_raster",), env)
            resamp = _kw_or_pos(node, 3, ("resampling_type",), env)
            norm_r = _norm_resampling(resamp)
            if norm_r:
                resampling_ops.append({"path": str(in_p or ""), "out_path": str(out_p or ""), "method": norm_r})
        elif leaf == "set_crs":
            epsg = _parse_epsg(_kw_or_pos(node, 0, ("crs", "epsg"), env))
            if epsg is not None:
                crs_ops.append({"op": "set_crs", "path": "", "epsg": epsg, "role": "delivery"})
        elif leaf == "to_crs":
            epsg = _parse_epsg(_kw_or_pos(node, 0, ("crs", "epsg"), env))
            if epsg is not None:
                # 探查性只读试算判定：① 直接包在 print() 里；② 赋给局部变量且该变量仅被 print() 读取；
                # ③ 整个脚本无任何交付落盘写操作且包含 print()（纯探查打印脚本）。
                target_var = _assigned_simple_var(node, parents)
                is_print_only = (
                    _is_inside_print_call(node, parents)
                    or (target_var is not None and _var_only_used_in_print(target_var, tree, parents))
                )
                if is_print_only or (not has_deliverable_write and has_print):
                    role = "exploratory"
                elif has_deliverable_write:
                    role = "delivery"
                else:
                    role = "computation"
                crs_ops.append({"op": "to_crs", "path": "", "epsg": epsg, "role": role})
        elif leaf == "from_crs":
            src_epsg = _parse_epsg(_kw_or_pos(node, 0, ("crs_from",), env))
            dst_epsg = _parse_epsg(_kw_or_pos(node, 1, ("crs_to",), env))
            if src_epsg is not None:
                crs_ops.append({"op": "Transformer.from_crs_src", "path": "", "epsg": src_epsg, "role": "computation"})
            if dst_epsg is not None:
                crs_ops.append({"op": "Transformer.from_crs_dst", "path": "", "epsg": dst_epsg, "role": "computation"})
        elif leaf in {"reproject", "read"}:
            resamp = _kw_or_pos(node, -1, ("resampling",), env)
            norm_r = _norm_resampling(resamp)
            if norm_r:
                resampling_ops.append({"path": "", "method": norm_r})
        elif leaf in {"read_file", "read_dataframe", "open"}:
            p_val = _kw_or_pos(node, 0, ("filename", "path"), env)
            if isinstance(p_val, str) and any(p_val.lower().endswith(ext) for ext in (".shp", ".gpkg", ".geojson", ".tif", ".csv", ".xlsx")):
                inputs_read.setdefault(p_val, {})

    # 补充扫描代码里的典型面积单位换算常量（如 * 666.6667 / * 10000 / * (2000/3)）
    seen_factors = {round(float(u["factor_to_m2"]), 4) for u in unit_factors}
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
            fv = float(node.value)
            norm = _match_known_area_factor_m2(fv)
            if norm is not None and round(norm, 4) not in seen_factors:
                seen_factors.add(round(norm, 4))
                unit_factors.append({"group": "code_const", "factor_to_m2": norm})

    return crs_ops, resampling_ops, unit_factors, inputs_read


def _match_known_area_factor_m2(val: float) -> float | None:
    if val <= 0 or not math.isfinite(val):
        return None
    # 亩: 666.6667 m² 或 0.0006667 km²
    if abs(val - 666.6667) / 666.6667 < 0.01 or abs(val - (2000.0 / 3.0) / 1e6) / ((2000.0 / 3.0) / 1e6) < 0.01:
        return round(2000.0 / 3.0, 4)
    # 公顷: 10000 m² 或 0.01 km²
    if abs(val - 10_000.0) / 10_000.0 < 0.005 or abs(val - 0.01) / 0.01 < 0.005:
        return 10_000.0
    return None


def _normalize_factor_to_m2(val: float) -> float:
    matched = _match_known_area_factor_m2(val)
    if matched is not None:
        return matched
    if abs(val - 1_000_000.0) / 1_000_000.0 < 0.01:
        return 1_000_000.0
    if abs(val - 4046.8564) / 4046.8564 < 0.01:
        return 4046.8564
    return float(val)


def _looks_like_area_factor(key: str, val: float) -> bool:
    low = key.lower()
    if any(tok in low for tok in ("mu", "ha", "km2", "m2", "acre", "亩", "公顷", "201", "202", "batch")):
        return val > 0 and math.isfinite(val)
    return _match_known_area_factor_m2(val) is not None


def _inspect_output_artifact(path: Path) -> dict[str, Any] | None:
    """对刚落盘的空间产物实测 CRS、要素数与平面/椭球面积（<0.3s，纯 Python + pyproj）。"""
    if not path.is_file():
        return None
    suffix = path.suffix.lower()
    if suffix == ".shp":
        try:
            from ..engine.cheap_facts import read_prj_crs, read_shp_geometry_summary
            from ..forensics.china_crs import is_wkid_geographic

            crs_name, wkid = read_prj_crs(path)
            geom = read_shp_geometry_summary(path) or {}
            info: dict[str, Any] = {
                "wkid": wkid if wkid and wkid > 0 else None,
                "crs_name": crs_name,
                "feature_count": geom.get("feature_count"),
                "geom_type": geom.get("geom_type"),
                "bbox": geom.get("bbox"),
            }
            if geom.get("area_total_m2") is not None:
                info["planar_area_m2"] = round(float(geom["area_total_m2"]), 4)
            # 若是投影面层，额外补算椭球真面积供 V-B1 / 溯源比对
            if geom.get("geom_type") == "Polygon" and wkid and wkid > 0 and is_wkid_geographic(wkid, crs_name) is False:
                geod_a = _compute_shp_geodesic_area_m2(path, wkid)
                if geod_a is not None:
                    info["geodesic_area_m2"] = round(geod_a, 4)
            return info
        except Exception:
            return None
    if suffix in {".tif", ".tiff"}:
        try:
            from ..forensics.raster_scan import profile_raster_forensics

            rf, wkid, crs_name = profile_raster_forensics(path)
            return {
                "wkid": wkid,
                "crs_name": crs_name,
                "dtype": rf.dtype,
                "data_nature": rf.data_nature,
                "unique_value_count": rf.unique_value_count,
                "unique_values": rf.unique_values,
                "cell_size_native": list(rf.cell_size_native),
                "cell_size_meters_at_center_lat": (
                    list(rf.cell_size_meters_at_center_lat) if rf.cell_size_meters_at_center_lat else None
                ),
                "extent": rf.extent,
            }
        except Exception:
            return None
    return None


def _compute_shp_geodesic_area_m2(shp_path: Path, epsg: int) -> float | None:
    """将投影 shapefile 环反投到 EPSG:4326 后用 pyproj.Geod(GRS80) 计算椭球面积（m²）。"""
    try:
        from pyproj import Geod, Transformer
        from ..report.shapefile_view import _open_pair, read_geometries, record_count

        tf = Transformer.from_crs(epsg, 4326, always_xy=True)
        geod = Geod(ellps="GRS80")
        with _open_pair(shp_path) as (_shp, shx):
            total = record_count(_shp, shx)
        if total <= 0 or total > 5000:
            return None
        geoms = read_geometries(shp_path, list(range(total)))
        total_m2 = 0.0
        for g in geoms:
            rings = g.get("rings")
            if not rings:
                continue
            poly_signed = 0.0
            for ring in rings:
                if len(ring) < 3:
                    continue
                xs = [float(p[0]) for p in ring]
                ys = [float(p[1]) for p in ring]
                lons, lats = tf.transform(xs, ys)
                area, _ = geod.polygon_area_perimeter(lons, lats)
                poly_signed += area
            total_m2 += abs(poly_signed)
        return total_m2 if total_m2 > 0 else None
    except Exception:
        return None


# ------------------------------------------------------------ 采集器


def _primitive_record_to_event(
    record: Mapping[str, Any],
    *,
    seq: int,
    workspace: Path,
) -> ExecutionProvenanceEvent:
    """将 sidecar ``primitive_events.jsonl`` 中的单条原语事件归并转换为 ``ExecutionProvenanceEvent``。"""
    eng_raw = str(record.get("engine_used") or "fast_geo")
    engine_lit: Literal["fast_geo", "arcpy"] = "arcpy" if eng_raw == "arcpy" else "fast_geo"
    crs_ops: list[dict[str, Any]] = []
    resampling_ops: list[dict[str, Any]] = []
    unit_factors: list[dict[str, Any]] = []
    domain_facts: dict[str, Any] = {}
    outputs_written: dict[str, dict[str, Any]] = {}

    raw_ops = [op for op in (record.get("provenance_ops") or []) if isinstance(op, Mapping)]
    for op in raw_ops:
        if isinstance(op.get("domain_facts"), Mapping):
            _deep_merge_domain_facts(domain_facts, op["domain_facts"])
        if isinstance(op.get("domain_fields"), Mapping):
            _deep_merge_domain_facts(domain_facts, op["domain_fields"])
        for df_key in (
            "resampling_method",
            "resample_cell_m",
            "snap_grid_applied",
            "datum_rectification",
            "hetero_fixes",
            "hydro_params",
            "network_params",
            "spatial_stats_params",
            "topology_fixes",
        ):
            if df_key in op and op[df_key] is not None:
                _deep_merge_domain_facts(domain_facts, {df_key: op[df_key]})

        if isinstance(op.get("crs_ops"), list):
            for cop in op["crs_ops"]:
                if isinstance(cop, Mapping) and cop.get("epsg"):
                    crs_ops.append(dict(cop))
        src_epsg = _parse_epsg(op.get("source_crs_used"))
        if src_epsg is not None:
            crs_ops.append({"op": "set_crs", "path": str(op.get("src_path") or ""), "epsg": src_epsg, "role": "delivery"})
        for tgt_k in ("target_crs", "area_crs"):
            t_epsg = _parse_epsg(op.get(tgt_k))
            if t_epsg is not None:
                crs_ops.append({"op": "to_crs", "path": str(op.get("dst_path") or ""), "epsg": t_epsg, "role": "delivery"})
        resamp = op.get("resampling_method")
        if resamp is None or resamp == "":
            resamp = (op.get("domain_facts") or {}).get("resampling_method")
        norm_r = _norm_resampling(resamp)
        if norm_r:
            resampling_ops.append(
                {
                    "path": str(op.get("src_path") or ""),
                    "out_path": str(op.get("dst_path") or ""),
                    "method": norm_r,
                }
            )
        if isinstance(op.get("unit_factors"), Mapping):
            for grp, fac in op["unit_factors"].items():
                try:
                    unit_factors.append({"group": str(grp), "factor_to_m2": float(fac)})
                except (TypeError, ValueError):
                    pass

    raw_outputs = record.get("outputs")
    if isinstance(raw_outputs, Mapping):
        for role_k, out_v in raw_outputs.items():
            if not out_v:
                continue
            out_p = Path(str(out_v))
            if not out_p.is_absolute():
                out_p = workspace / out_p
            try:
                rel = out_p.resolve().relative_to(workspace.resolve()).as_posix()
            except Exception:
                rel = str(out_v).replace("\\", "/")
            inspected = _inspect_output_artifact(out_p) if out_p.is_file() else None
            if inspected is not None:
                inspected.setdefault("primitive_role", str(role_k))
                outputs_written[rel] = inspected
            elif out_p.is_file():
                outputs_written[rel] = {"primitive_role": str(role_k)}

    prim_entry = {
        "event_id": str(record.get("event_id") or ""),
        "primitive_id": str(record.get("primitive_id") or ""),
        "family": str(record.get("family") or ""),
        "engine_used": eng_raw,
        "ok": bool(record.get("ok")),
        "outputs": dict(raw_outputs) if isinstance(raw_outputs, Mapping) else {},
        "invariants_checked": list(record.get("invariants_checked") or []),
        "cross_check": dict(record.get("cross_check") or {}) if isinstance(record.get("cross_check"), Mapping) else {},
        "provenance_ops": [dict(op) for op in raw_ops],
        "error": record.get("error"),
        "timestamp": str(record.get("timestamp") or _now_iso()),
    }
    return ExecutionProvenanceEvent(
        seq=seq,
        engine=engine_lit,
        crs_ops=crs_ops,
        resampling_ops=resampling_ops,
        unit_factors=unit_factors,
        outputs_written=outputs_written,
        timestamp=str(record.get("timestamp") or _now_iso()),
        primitive_ops=[prim_entry],
        domain_facts=domain_facts,
    )


def sync_primitive_events_into_snapshot(
    workspace: str | Path,
    snapshot: ProvenanceSnapshot,
) -> int:
    """将 ``<workspace>/.gis_agent/primitive_events.jsonl`` 新增行幂等归并进 ``snapshot``。"""
    ws = Path(workspace)
    sidecar = ws / ".gis_agent" / "primitive_events.jsonl"
    if not sidecar.is_file():
        return 0
    try:
        lines = sidecar.read_text(encoding="utf-8", errors="replace").splitlines()
    except OSError:
        return 0
    cursor = int(snapshot.extra.get("primitive_cursor") or 0)
    if cursor < 0 or cursor > len(lines):
        cursor = 0
    seen_ids: set[str] = {
        str(eid) for eid in (snapshot.extra.get("primitive_event_ids") or []) if eid
    }
    # 同步已有 events 中已落库的 event_id（防旧版本未写 extra.primitive_event_ids 时重复导入）
    for ev in snapshot.events:
        for pop in ev.primitive_ops:
            eid = str(pop.get("event_id") or "")
            if eid:
                seen_ids.add(eid)

    added = 0
    next_seq = (snapshot.events[-1].seq + 1) if snapshot.events else 1
    for raw_line in lines[cursor:]:
        line = raw_line.strip()
        if not line:
            continue
        try:
            rec = json.loads(line)
        except Exception:
            continue
        if not isinstance(rec, Mapping):
            continue
        eid = str(rec.get("event_id") or "")
        if eid and eid in seen_ids:
            continue
        ev = _primitive_record_to_event(rec, seq=next_seq, workspace=ws)
        snapshot.events.append(ev)
        next_seq += 1
        added += 1
        if eid:
            seen_ids.add(eid)

    snapshot.extra["primitive_cursor"] = len(lines)
    if seen_ids:
        snapshot.extra["primitive_event_ids"] = sorted(seen_ids)[-500:]
    return added


class ProvenanceTracker:
    """运行期实算血缘采集器：追加持久化到 ``<workspace>/.gis_agent/provenance.json``。"""

    def __init__(self, workspace: str | Path) -> None:
        self.workspace = Path(workspace)
        self.path = self.workspace / ".gis_agent" / "provenance.json"
        self.snapshot = ProvenanceSnapshot.load(self.path)

    def sync_primitive_events(self) -> int:
        """读取并归并 ``.gis_agent/primitive_events.jsonl`` 中尚未消费的原语事件，有新增即落盘。"""
        added = sync_primitive_events_into_snapshot(self.workspace, self.snapshot)
        if added > 0:
            self.flush()
        return added

    def record_execution(
        self,
        code: str,
        *,
        engine: Literal["fast_geo", "arcpy"] = "fast_geo",
        ok: bool = True,
        artifacts: Sequence[str] = (),
        forensics: Any | None = None,
    ) -> ExecutionProvenanceEvent | None:
        self.sync_primitive_events()
        if not ok:
            return None
        crs_ops, resamp_ops, unit_factors, inputs_read = _extract_code_provenance(code)
        # 融合 forensics 中已知输入的声明/推断 CRS
        if forensics is not None and isinstance(getattr(forensics, "datasets", None), dict):
            for key, ds in forensics.datasets.items():
                if ds.crs is not None and (key in code or Path(key).name in code):
                    entry = inputs_read.setdefault(key, {})
                    entry.setdefault("declared_wkid", ds.crs.declared_wkid)
                    entry.setdefault("inferred_wkid", ds.crs.inferred_wkid)
                    entry.setdefault("crs_verdict", ds.crs.crs_verdict)

        outputs_written: dict[str, dict[str, Any]] = {}
        for raw_art in artifacts or ():
            art_p = Path(raw_art)
            if not art_p.is_absolute():
                art_p = self.workspace / art_p
            if not art_p.is_file():
                continue
            if art_p.suffix.lower() not in {".shp", ".tif", ".tiff", ".geojson"}:
                continue
            try:
                rel = art_p.resolve().relative_to(self.workspace.resolve()).as_posix()
            except Exception:
                rel = art_p.as_posix()
            inspected = _inspect_output_artifact(art_p)
            if inspected is not None:
                outputs_written[rel] = inspected

        # DAIR-583 P0-1：结合运行期实际落盘产物精炼投影算子角色
        has_deliverable_art = bool(outputs_written) or any(
            _is_deliverable_artifact_path(str(a)) for a in (artifacts or ())
        )
        if has_deliverable_art:
            for op in crs_ops:
                if op.get("role") == "computation" and op.get("op") in ("Project", "ProjectRaster", "to_crs"):
                    op["role"] = "delivery"

        if not (crs_ops or resamp_ops or unit_factors or outputs_written or inputs_read):
            return None

        seq = (self.snapshot.events[-1].seq + 1) if self.snapshot.events else 1
        event = ExecutionProvenanceEvent(
            seq=seq,
            engine=engine,
            inputs_read=inputs_read,
            crs_ops=crs_ops,
            resampling_ops=resamp_ops,
            unit_factors=unit_factors,
            outputs_written=outputs_written,
            timestamp=_now_iso(),
        )
        self.snapshot.events.append(event)
        self.flush()
        return event

    def flush(self) -> Path | None:
        try:
            return self.snapshot.save(self.path)
        except Exception as exc:
            logger.debug("provenance flush failed: %s", exc)
            return None


# ------------------------------------------------------------ 校验与绑定


def compute_provenance_digest(payload: Mapping[str, Any]) -> str:
    """对 decisions.json 的受保护溯源字段计算确定性 SHA-256 摘要（防人工/模型篡改）。"""
    canonical = {k: payload.get(k) for k in _SEALED_KEYS if k in payload}
    raw = json.dumps(canonical, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:24]


def _scan_disk_output_wkids(workspace: Path | None) -> list[int]:
    """扫描 ``workspace/output/`` 现有正式空间产物的实测 WKID（排除临时过程目录）。"""
    if workspace is None:
        return []
    out_dir = workspace / "output"
    if not out_dir.is_dir():
        return []
    found: list[int] = []
    for p in sorted(out_dir.rglob("*")):
        if not p.is_file():
            continue
        try:
            rel = p.relative_to(out_dir).as_posix()
        except Exception:
            rel = p.name
        if _is_temp_or_memory_path(rel):
            continue
        if p.suffix.lower() not in {".shp", ".tif", ".tiff"}:
            continue
        inspected = _inspect_output_artifact(p)
        if isinstance(inspected, Mapping) and inspected.get("wkid"):
            wkid = int(inspected["wkid"])
            if wkid not in found:
                found.append(wkid)
    return found


def _derive_empirical_facts(
    snapshot: ProvenanceSnapshot,
    forensics: Any | None,
    workspace: Path | None = None,
) -> dict[str, Any]:
    """从执行血缘与体检报告推导实证溯源事实（source_crs_used / area_crs / resampling / unit_factors / ops）。

    DAIR-583 P0-1：
    - 区分 ``delivery``（最终交付/量算落盘）与 ``exploratory``（只读打印/试算片段），探查性 ``to_crs``
      不得进入 ``delivery_project_epsgs``；
    - 同一输出路径被后续执行覆写时，旧事件的交付投影被新事件取代，避免修复后仍被历史试算误红；
    - 同步纳入 ``output/`` 磁盘当前空间产物的实测 WKID。
    """
    from ..forensics.china_crs import is_wkid_geographic

    crs_ops = snapshot.all_crs_ops()
    resamp_ops = snapshot.all_resampling_ops()
    unit_list = snapshot.all_unit_factors()
    outputs = snapshot.latest_outputs()

    # 计算每个输出路径的最后写入事件 seq，用于判定被后续重跑覆写的旧交付事件
    latest_seq_by_output: dict[str, int] = {}
    for ev in snapshot.events:
        for rel_k in ev.outputs_written:
            latest_seq_by_output[rel_k.lower()] = ev.seq

    def _event_is_active(ev: ExecutionProvenanceEvent) -> bool:
        if not ev.outputs_written:
            return True
        return any(latest_seq_by_output.get(k.lower()) == ev.seq for k in ev.outputs_written)

    # 1) source_crs_used：优先 DefineProjection/set_crs 实算结果，其次 forensics 高置信反推，再次 Transformer 源 CRS
    define_epsgs = [
        int(op["epsg"])
        for op in crs_ops
        if op.get("op") in ("DefineProjection", "set_crs") and op.get("epsg")
    ]
    delivery_project_epsgs: list[int] = []
    non_exploratory_project_epsgs: list[int] = []
    all_project_epsgs: list[int] = []
    for ev in snapshot.events:
        active = _event_is_active(ev)
        for op in ev.crs_ops:
            if op.get("op") not in ("Project", "ProjectRaster", "to_crs") or not op.get("epsg"):
                continue
            code = int(op["epsg"])
            all_project_epsgs.append(code)
            if not active:
                continue
            role = str(op.get("role") or "")
            if role == "exploratory":
                continue
            non_exploratory_project_epsgs.append(code)
            # 兼容历史未写 role 字段的 snapshot（按 delivery 对待）
            if role in ("delivery", ""):
                delivery_project_epsgs.append(code)

    delivery_projected_area_epsgs = [
        w for w in delivery_project_epsgs if is_wkid_geographic(w) is False
    ]

    lie_declared_wkids: set[int] = set()
    inferred_from_forensics: list[int] = []
    if forensics is not None and isinstance(getattr(forensics, "datasets", None), dict):
        for ds in forensics.datasets.values():
            if ds.crs is None:
                continue
            if ds.crs.crs_verdict == "CONTRADICTED_LIE" and ds.crs.declared_wkid is not None:
                lie_declared_wkids.add(int(ds.crs.declared_wkid))
            if ds.crs.crs_verdict in ("CONTRADICTED_LIE", "MISSING") and ds.crs.inferred_wkid is not None:
                inferred_from_forensics.append(int(ds.crs.inferred_wkid))

    source_epsg: int | None = None
    if define_epsgs:
        source_epsg = define_epsgs[-1]
    elif inferred_from_forensics:
        source_epsg = inferred_from_forensics[0]
    else:
        src_tf = [int(op["epsg"]) for op in crs_ops if op.get("op") == "Transformer.from_crs_src" and op.get("epsg")]
        if src_tf:
            source_epsg = src_tf[-1]

    # 2) area_crs / target_crs：优先交付路径投影，其次产出空间文件实测投影，再次非探查计算投影与 DefineProjection
    output_wkids: list[int] = []
    for meta in outputs.values():
        if isinstance(meta, Mapping) and meta.get("wkid"):
            w = int(meta["wkid"])
            if w not in output_wkids:
                output_wkids.append(w)
    for w in _scan_disk_output_wkids(workspace):
        if w not in output_wkids:
            output_wkids.append(w)
    projected_output_wkids = [w for w in output_wkids if is_wkid_geographic(w) is False]

    area_epsg: int | None = None
    if delivery_projected_area_epsgs:
        area_epsg = delivery_projected_area_epsgs[-1]
    elif delivery_project_epsgs:
        area_epsg = delivery_project_epsgs[-1]
    elif projected_output_wkids:
        area_epsg = projected_output_wkids[-1]
    elif non_exploratory_project_epsgs:
        area_epsg = non_exploratory_project_epsgs[-1]
    elif output_wkids:
        area_epsg = output_wkids[-1]
    elif source_epsg is not None:
        area_epsg = source_epsg

    # 3) resampling_method & 领域原语事实（区分活跃交付/成功原语与纯探查试算）
    domain_facts = snapshot.merged_domain_facts()
    active_resampling_methods: list[str] = []
    fallback_resampling_methods: list[str] = []

    def _push_unique_method(bucket: list[str], method_norm: str) -> None:
        if method_norm and method_norm not in bucket:
            bucket.append(method_norm)

    for ev in snapshot.events:
        has_prim = bool(ev.primitive_ops)
        has_ok_prim = any(bool(p.get("ok")) for p in ev.primitive_ops)
        if has_prim and not has_ok_prim:
            continue
        active = _event_is_active(ev)
        has_deliverable_out = any(not _is_temp_or_memory_path(k) for k in ev.outputs_written)
        if has_ok_prim and active:
            df_r = _norm_resampling((ev.domain_facts or {}).get("resampling_method"))
            _push_unique_method(active_resampling_methods, df_r)
        for rop in ev.resampling_ops:
            m_norm = _norm_resampling(rop.get("method"))
            if not m_norm:
                continue
            _push_unique_method(fallback_resampling_methods, m_norm)
            if not active:
                continue
            rop_path = str(rop.get("path") or "").strip()
            rop_out = str(rop.get("out_path") or "").strip()
            is_exploratory_resamp = (
                not has_ok_prim
                and not has_deliverable_out
                and not rop_path
                and not rop_out
            )
            if not is_exploratory_resamp:
                _push_unique_method(active_resampling_methods, m_norm)

    if not active_resampling_methods:
        df_top_r = _norm_resampling(domain_facts.get("resampling_method"))
        _push_unique_method(active_resampling_methods, df_top_r)
    if not active_resampling_methods:
        active_resampling_methods = list(fallback_resampling_methods)

    resampling_method = active_resampling_methods[-1] if active_resampling_methods else ""

    # 4) unit_factors
    unit_map: dict[str, float] = {}
    for item in unit_list:
        grp = str(item.get("group") or "")
        fac = item.get("factor_to_m2")
        if fac is None:
            continue
        fval = float(fac)
        if grp and grp != "code_const":
            unit_map[grp] = fval
        else:
            if abs(fval - 2000.0 / 3.0) < 1.0:
                unit_map.setdefault("mu", round(2000.0 / 3.0, 4))
            elif abs(fval - 10_000.0) < 1.0:
                unit_map.setdefault("ha", 10_000.0)

    # 5) 推导最小实证 ops
    inferred_ops: list[str] = []
    if define_epsgs:
        inferred_ops.append(f"define_projection:EPSG:{define_epsgs[-1]}")
    eff_proj = delivery_projected_area_epsgs or delivery_project_epsgs or non_exploratory_project_epsgs
    if eff_proj:
        inferred_ops.append(f"project:EPSG:{eff_proj[-1]}")
    if resampling_method:
        inferred_ops.append(f"resample:{resampling_method}")
    if unit_map:
        inferred_ops.append("convert_units")
    for pop in snapshot.all_primitive_ops():
        if not pop.get("ok"):
            continue
        for sub_op in pop.get("provenance_ops") or ():
            if isinstance(sub_op, Mapping) and sub_op.get("op"):
                tok = str(sub_op["op"]).strip()
                if tok and tok not in inferred_ops:
                    inferred_ops.append(tok)

    return {
        "source_epsg": source_epsg,
        "define_epsgs": define_epsgs,
        "project_epsgs": delivery_project_epsgs,
        "delivery_project_epsgs": delivery_project_epsgs,
        "delivery_projected_area_epsgs": delivery_projected_area_epsgs,
        "non_exploratory_project_epsgs": non_exploratory_project_epsgs,
        "all_project_epsgs": all_project_epsgs,
        "output_wkids": output_wkids,
        "projected_output_wkids": projected_output_wkids,
        "lie_declared_wkids": lie_declared_wkids,
        "inferred_from_forensics": inferred_from_forensics,
        "area_epsg": area_epsg,
        "resampling_method": resampling_method,
        "active_resampling_methods": active_resampling_methods,
        "unit_factors": unit_map,
        "domain_facts": domain_facts,
        "inferred_ops": inferred_ops,
    }


def _find_provenance_json_files(workspace: Path) -> list[Path]:
    out_dir = workspace / "output"
    if not out_dir.is_dir():
        return []
    found: list[Path] = []
    for p in sorted(out_dir.rglob("*.json")):
        name = p.name.lower()
        if name.endswith(".compliance.json") or name.endswith(".spec.json") or name.startswith("_"):
            continue
        if p.stat().st_size > 512 * 1024:
            continue
        try:
            data = json.loads(p.read_text(encoding="utf-8-sig"))
        except Exception:
            if name == "decisions.json":
                found.append(p)
            continue
        if not isinstance(data, dict):
            if name == "decisions.json":
                found.append(p)
            continue
        if name == "decisions.json" or bool(_PROVENANCE_JSON_KEYS & set(data.keys())):
            found.append(p)
    return found


def seal_decisions_evidence(
    workspace: str | Path,
    snapshot: ProvenanceSnapshot | None = None,
    *,
    trace_path: str | Path | None = None,
) -> dict[str, Any] | None:
    """将 ``.gis_agent/`` 关键取证摘要哈希写入 ``output/decisions.json``（DAIR-583 P0-3）。

    若 ``decisions.json`` 已有 ``_harness_evidence`` 且原封存已被破坏（取证文件被篡改），
    拒绝覆写，保留失败现场供验收拦截。
    """
    from ..engine.forensic_guard import compute_evidence_seal, verify_evidence_seal

    ws = Path(workspace)
    dec_path = ws / "output" / "decisions.json"
    if not dec_path.is_file():
        return None
    try:
        data = json.loads(dec_path.read_text(encoding="utf-8-sig"))
    except Exception:
        return None
    if not isinstance(data, dict):
        return None

    mem_events = [ev.to_dict() for ev in snapshot.events] if snapshot is not None else None
    existing_seal = data.get("_harness_evidence")
    if isinstance(existing_seal, Mapping):
        if verify_evidence_seal(ws, existing_seal, memory_provenance_events=mem_events):
            return None
    if snapshot is not None and isinstance(snapshot.last_evidence_seal, Mapping):
        if verify_evidence_seal(ws, snapshot.last_evidence_seal, memory_provenance_events=mem_events):
            return None

    seal = compute_evidence_seal(ws, provenance_events=mem_events, trace_path=trace_path)
    data["_harness_evidence"] = seal
    dec_path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    if snapshot is not None:
        snapshot.last_evidence_seal = dict(seal)
    return seal


def verify_and_bind_provenance(
    workspace: str | Path,
    snapshot: ProvenanceSnapshot | None,
    forensics: Any | None = None,
    *,
    mode: Literal["verify", "autofill_missing"] = "verify",
    seal_evidence: bool = False,
    trace_path: str | Path | None = None,
) -> list[Any]:
    """校验并可选回填 ``output/decisions.json`` 等溯源元数据（DAIR-564 §3.2 / DAIR-583 P0-1 & P0-3）。

    返回 ``list[InvariantFinding]``；非 S7-H 任务无任何溯源 JSON 时返回空列表（零误报）。
    """
    from ..engine.forensic_guard import compute_evidence_seal, verify_evidence_seal
    from ..review.invariants import InvariantFinding

    ws = Path(workspace)
    snap = snapshot if snapshot is not None else ProvenanceSnapshot.load(ws / ".gis_agent" / "provenance.json")
    mem_events = [ev.to_dict() for ev in snapshot.events] if snapshot is not None else None
    targets = _find_provenance_json_files(ws)
    if not targets:
        return []

    empirical = _derive_empirical_facts(snap, forensics, workspace=ws)
    findings: list[InvariantFinding] = []

    for target in targets:
        rel = target.resolve().relative_to(ws.resolve()).as_posix()
        try:
            data = json.loads(target.read_text(encoding="utf-8-sig"))
        except Exception as exc:
            findings.append(
                InvariantFinding(
                    code="PROVENANCE_DECISION_CONFLICT",
                    severity="blocking",
                    dataset=rel,
                    message=f"{rel} 不是合法 JSON：{exc}",
                    detail="decisions.json 解析失败，禁止交付损坏的溯源文件。",
                )
            )
            continue
        if not isinstance(data, dict):
            findings.append(
                InvariantFinding(
                    code="PROVENANCE_DECISION_CONFLICT",
                    severity="blocking",
                    dataset=rel,
                    message=f"{rel} 根节点必须是 JSON 对象",
                    detail="decisions.json 根节点不是 dict。",
                )
            )
            continue

        # 1) 完整性防篡改印章检查（若此前由 Harness 签名后被篡改，无论 mode 为何立刻判红）
        existing_digest = data.get("_harness_provenance_digest")
        if existing_digest and str(existing_digest) != compute_provenance_digest(data):
            findings.append(
                InvariantFinding(
                    code="PROVENANCE_DECISION_CONFLICT",
                    severity="blocking",
                    dataset=rel,
                    message=f"{rel} 的溯源字段在 Harness 校验签名后被篡改",
                    detail=(
                        f"期望摘要 {existing_digest}，当前内容摘要 {compute_provenance_digest(data)}；"
                        "禁止模型绕过实算血缘手动改写 decisions.json。"
                    ),
                )
            )
            continue

        # 1b) DAIR-583 P0-3：校验 decisions.json 中封存的 .gis_agent 关键取证哈希（trace/provenance/forensics）
        is_decisions_file = target.name.lower() == "decisions.json"
        evidence_seal = data.get("_harness_evidence")
        evidence_tampered = False
        if evidence_seal is not None:
            seal_errors = verify_evidence_seal(ws, evidence_seal, memory_provenance_events=mem_events)
            if seal_errors:
                evidence_tampered = True
                findings.append(
                    InvariantFinding(
                        code="PROVENANCE_DECISION_CONFLICT",
                        severity="blocking",
                        dataset=rel,
                        message=f"{rel} 关联的 .gis_agent 取证证据哈希校验失败（疑似被篡改）",
                        detail="；".join(seal_errors),
                    )
                )
        if is_decisions_file and isinstance(snap.last_evidence_seal, Mapping):
            prior_errors = verify_evidence_seal(ws, snap.last_evidence_seal, memory_provenance_events=mem_events)
            if prior_errors and not evidence_tampered:
                evidence_tampered = True
                findings.append(
                    InvariantFinding(
                        code="PROVENANCE_DECISION_CONFLICT",
                        severity="blocking",
                        dataset=rel,
                        message=f"{rel} 关联的运行期取证封存哈希失配（.gis_agent 疑似被篡改）",
                        detail="；".join(prior_errors),
                    )
                )
            elif evidence_seal is None and not evidence_tampered:
                evidence_tampered = True
                findings.append(
                    InvariantFinding(
                        code="PROVENANCE_DECISION_CONFLICT",
                        severity="blocking",
                        dataset=rel,
                        message=f"{rel} 的取证哈希字段 `_harness_evidence` 在封存后被移除",
                        detail="禁止删除或剥离 Harness 写入 decisions.json 的取证完整性哈希。",
                    )
                )

        # 2) autofill_missing 模式：仅补齐缺失键 + 严格遵守 ops append-only + 写入 Harness 摘要印章
        if mode == "autofill_missing":
            changed = False
            if not data.get("source_crs_used") and empirical["source_epsg"] is not None:
                data["source_crs_used"] = f"EPSG:{empirical['source_epsg']}"
                changed = True
            if not data.get("area_crs") and not data.get("target_crs_used") and empirical["area_epsg"] is not None:
                data["area_crs"] = f"EPSG:{empirical['area_epsg']}"
                changed = True
            if not data.get("resampling_method") and empirical["resampling_method"]:
                data["resampling_method"] = empirical["resampling_method"]
                changed = True
            if not data.get("unit_factors") and not data.get("unit_mapping") and empirical["unit_factors"]:
                data["unit_factors"] = dict(empirical["unit_factors"])
                changed = True
            emp_df = empirical.get("domain_facts") or {}
            if is_decisions_file and emp_df:
                for df_key in (
                    "datum_rectification",
                    "snap_grid_applied",
                    "resample_cell_m",
                    "hetero_fixes",
                    "hydro_params",
                    "network_params",
                    "spatial_stats_params",
                ):
                    if df_key in emp_df and emp_df[df_key] is not None and data.get(df_key) is None:
                        data[df_key] = (
                            dict(emp_df[df_key])
                            if isinstance(emp_df[df_key], Mapping)
                            else emp_df[df_key]
                        )
                        changed = True
            # ops 严格 append-only：保留已有全部条目，仅在末尾追加实算缺失操作
            existing_ops = data.get("ops")
            if existing_ops is None and empirical["inferred_ops"]:
                data["ops"] = list(empirical["inferred_ops"])
                changed = True
            elif isinstance(existing_ops, list) and empirical["inferred_ops"]:
                joined_low = " ".join(str(x).lower() for x in existing_ops)
                for op_tok in empirical["inferred_ops"]:
                    head = op_tok.split(":", 1)[0].lower()
                    if head not in joined_low:
                        existing_ops.append(op_tok)
                        changed = True
            if (changed or not data.get("_harness_provenance_verified")) and not evidence_tampered:
                data["_harness_provenance_verified"] = True
                data["_harness_provenance_digest"] = compute_provenance_digest(data)
                if is_decisions_file:
                    seal = compute_evidence_seal(ws, provenance_events=mem_events, trace_path=trace_path)
                    data["_harness_evidence"] = seal
                    snap.last_evidence_seal = dict(seal)
                target.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        elif seal_evidence and is_decisions_file and not evidence_tampered:
            # verify 模式下按需将当前完整取证摘要哈希封存入 decisions.json
            seal = compute_evidence_seal(ws, provenance_events=mem_events, trace_path=trace_path)
            if data.get("_harness_evidence") != seal:
                data["_harness_evidence"] = seal
                target.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            snap.last_evidence_seal = dict(seal)

        # 3) 校验 source_crs_used 与实算 / 体检报告是否冲突或缺失
        decl_src = _parse_epsg(data.get("source_crs_used"))
        if is_decisions_file and not data.get("source_crs_used") and (empirical["source_epsg"] is not None or empirical["lie_declared_wkids"]):
            findings.append(
                InvariantFinding(
                    code="PROVENANCE_DECISION_CONFLICT",
                    severity="blocking",
                    dataset=rel,
                    message=f"{rel} 缺失必填溯源字段 `source_crs_used`",
                    detail=f"实算/体检推断源坐标系为 EPSG:{empirical['source_epsg']}，但 decisions.json 缺失该字段。",
                    measured=f"EPSG:{empirical['source_epsg']}" if empirical["source_epsg"] else None,
                )
            )
        elif decl_src is not None:
            # 情形 A：填报了已知谎报的假 CRS（如 EPSG:4326），而实算或体检已明确真实 CRS 为 4547
            if decl_src in empirical["lie_declared_wkids"]:
                real_epsg = empirical["source_epsg"] or (empirical["inferred_from_forensics"][0] if empirical["inferred_from_forensics"] else None)
                findings.append(
                    InvariantFinding(
                        code="PROVENANCE_DECISION_CONFLICT",
                        severity="blocking",
                        dataset=rel,
                        message=(
                            f"{rel} 声明 source_crs_used=EPSG:{decl_src} 为已识破的谎报 .prj，"
                            + (f"与实算/反推 EPSG:{real_epsg} 冲突" if real_epsg else "与实际米制坐标冲突")
                        ),
                        detail=(
                            f"自述 source_crs_used=EPSG:{decl_src}，但空间体检判定其为 CONTRADICTED_LIE"
                            + (f" 且实算 DefineProjection/set_crs 记录为 EPSG:{real_epsg}。" if real_epsg else "。")
                        ),
                        claimed=f"EPSG:{decl_src}",
                        measured=f"EPSG:{real_epsg}" if real_epsg else "projected",
                        correction={"source_crs_used": f"EPSG:{real_epsg}"} if real_epsg else None,
                    )
                )
            # 情形 B：脚本实算执行了 DefineProjection/set_crs 为某 EPSG，而自述写了另一个 EPSG
            elif empirical["define_epsgs"] and decl_src not in empirical["define_epsgs"]:
                actual = empirical["define_epsgs"][-1]
                findings.append(
                    InvariantFinding(
                        code="PROVENANCE_DECISION_CONFLICT",
                        severity="blocking",
                        dataset=rel,
                        message=f"{rel} 声明 source_crs_used=EPSG:{decl_src} 与实算 DefineProjection/set_crs(EPSG:{actual}) 冲突",
                        detail=f"执行血缘记录源坐标系为 EPSG:{actual}，但 decisions.json 自述为 EPSG:{decl_src}（C 类决算分裂）。",
                        claimed=f"EPSG:{decl_src}",
                        measured=f"EPSG:{actual}",
                        correction={"source_crs_used": f"EPSG:{actual}"},
                    )
                )

        # 4) 校验 area_crs / target_crs_used 与最终交付/量算路径投影或产出文件 CRS 是否冲突（DAIR-583 P0-1）
        decl_area_raw = data.get("area_crs") or data.get("target_crs_used")
        decl_area = _parse_epsg(decl_area_raw)
        if decl_area is not None:
            from ..forensics.china_crs import is_wkid_geographic

            # 仅以最终交付/量算路径投影作为 area_crs 判据，排除只读探查打印（role="exploratory"）
            active_proj = empirical["delivery_projected_area_epsgs"] or empirical["delivery_project_epsgs"]
            if active_proj and decl_area not in active_proj:
                # 如果 decl_area 等于 output 实测 CRS（或 define_epsg）则不误杀；仅在都不匹配时判冲突
                if decl_area not in empirical["output_wkids"] and decl_area not in empirical["define_epsgs"]:
                    actual_proj = active_proj[-1]
                    findings.append(
                        InvariantFinding(
                            code="PROVENANCE_DECISION_CONFLICT",
                            severity="blocking",
                            dataset=rel,
                            message=f"{rel} 声明 area_crs/target_crs=EPSG:{decl_area} 与实算投影 EPSG:{actual_proj} 冲突",
                            detail=f"最终交付/量算路径实算投影目标为 EPSG:{actual_proj}，但 decisions.json 声明为 EPSG:{decl_area}。",
                            claimed=f"EPSG:{decl_area}",
                            measured=f"EPSG:{actual_proj}",
                            correction={"area_crs": f"EPSG:{actual_proj}"},
                        )
                    )
            elif (
                not active_proj
                and empirical["projected_output_wkids"]
                and decl_area not in empirical["projected_output_wkids"]
                and decl_area not in empirical["non_exploratory_project_epsgs"]
                and decl_area not in empirical["define_epsgs"]
            ):
                actual_out = empirical["projected_output_wkids"][-1]
                findings.append(
                    InvariantFinding(
                        code="PROVENANCE_DECISION_CONFLICT",
                        severity="blocking",
                        dataset=rel,
                        message=f"{rel} 声明 area_crs/target_crs=EPSG:{decl_area} 与最终产出实测投影 EPSG:{actual_out} 冲突",
                        detail=f"最终落盘空间产物实测投影为 EPSG:{actual_out}，但 decisions.json 声明为 EPSG:{decl_area}。",
                        claimed=f"EPSG:{decl_area}",
                        measured=f"EPSG:{actual_out}",
                        correction={"area_crs": f"EPSG:{actual_out}"},
                    )
                )
            elif is_wkid_geographic(decl_area) is True and empirical["output_wkids"]:
                # 产出在投影系，但 area_crs 填成地理 4326 且没有用椭球/台账特例
                if all(is_wkid_geographic(w) is False for w in empirical["output_wkids"]) and not (data.get("unit_factors") or data.get("unit_mapping")):
                    actual_out = empirical["output_wkids"][-1]
                    findings.append(
                        InvariantFinding(
                            code="PROVENANCE_DECISION_CONFLICT",
                            severity="blocking",
                            dataset=rel,
                            message=f"{rel} 声明 area_crs=EPSG:{decl_area}（地理系）与产出实际投影 EPSG:{actual_out} 冲突",
                            detail=f"实际落盘空间产物 CRS 为 EPSG:{actual_out}，但自述 area_crs 为 EPSG:{decl_area}。",
                            claimed=f"EPSG:{decl_area}",
                            measured=f"EPSG:{actual_out}",
                            correction={"area_crs": f"EPSG:{actual_out}"},
                        )
                    )

        # 5) 校验 resampling_method 与实算重采样方法是否冲突（含质量守恒等价族）
        decl_resamp = _norm_resampling(data.get("resampling_method"))
        active_resamps = list(empirical.get("active_resampling_methods") or [])
        if not active_resamps and empirical.get("resampling_method"):
            active_resamps = [empirical["resampling_method"]]
        if decl_resamp and active_resamps:
            exact_match = decl_resamp in active_resamps
            conserving_match = (
                decl_resamp in _MASS_CONSERVING_METHODS
                and any(m in _MASS_CONSERVING_METHODS for m in active_resamps)
            )
            if not (exact_match or conserving_match):
                actual_r = empirical["resampling_method"] or active_resamps[-1]
                findings.append(
                    InvariantFinding(
                        code="PROVENANCE_DECISION_CONFLICT",
                        severity="blocking",
                        dataset=rel,
                        message=f"{rel} 声明 resampling_method={decl_resamp} 与实算 {actual_r} 冲突",
                        detail=f"执行血缘记录的重采样算法为 {actual_r}，但自述为 {decl_resamp}。",
                        claimed=decl_resamp,
                        measured=actual_r,
                        correction={"resampling_method": actual_r},
                    )
                )

        # 5b) 校验领域原语实算事实（datum_rectification / snap_grid_applied / hetero_fixes 等）与 decisions.json 是否冲突
        emp_df = empirical.get("domain_facts") or {}
        if emp_df:
            emp_datum = str(emp_df.get("datum_rectification") or "").strip().lower()
            if emp_datum and emp_datum not in {"none", "identity", "wgs84_to_wgs84", "wgs84_to_cgcs2000"}:
                if "datum_rectification" in data:
                    decl_datum = data.get("datum_rectification")
                    decl_norm = str(decl_datum or "").strip().lower()
                    if decl_datum is False or decl_norm in {"", "none", "false", "null", "identity", "wgs84_to_wgs84"}:
                        findings.append(
                            InvariantFinding(
                                code="PROVENANCE_DECISION_CONFLICT",
                                severity="blocking",
                                dataset=rel,
                                message=f"{rel} 声明 datum_rectification={decl_datum!r} 与原语实算 {emp_datum!r} 冲突",
                                detail=f"原语已执行基准/偏移纠偏 {emp_datum}，但 decisions.json 自述未纠偏。",
                                claimed=decl_datum,
                                measured=emp_datum,
                                correction={"datum_rectification": emp_datum},
                            )
                        )
            if isinstance(emp_df.get("snap_grid_applied"), bool) and "snap_grid_applied" in data:
                if isinstance(data.get("snap_grid_applied"), bool) and data["snap_grid_applied"] != emp_df["snap_grid_applied"]:
                    findings.append(
                        InvariantFinding(
                            code="PROVENANCE_DECISION_CONFLICT",
                            severity="blocking",
                            dataset=rel,
                            message=(
                                f"{rel} 声明 snap_grid_applied={data['snap_grid_applied']} "
                                f"与原语实算 {emp_df['snap_grid_applied']} 冲突"
                            ),
                            detail="栅格原点对齐声明与实际原语执行结果矛盾。",
                            claimed=data["snap_grid_applied"],
                            measured=emp_df["snap_grid_applied"],
                            correction={"snap_grid_applied": emp_df["snap_grid_applied"]},
                        )
                    )
            for nested_key in ("hetero_fixes", "hydro_params", "network_params", "spatial_stats_params"):
                emp_sub = emp_df.get(nested_key)
                decl_sub = data.get(nested_key)
                if isinstance(emp_sub, Mapping) and isinstance(decl_sub, Mapping):
                    for sub_k, emp_v in emp_sub.items():
                        if isinstance(emp_v, bool) and sub_k in decl_sub and isinstance(decl_sub[sub_k], bool):
                            if decl_sub[sub_k] != emp_v:
                                findings.append(
                                    InvariantFinding(
                                        code="PROVENANCE_DECISION_CONFLICT",
                                        severity="blocking",
                                        dataset=rel,
                                        message=f"{rel} 声明 {nested_key}.{sub_k}={decl_sub[sub_k]} 与原语实算 {emp_v} 冲突",
                                        detail=f"领域溯源字段 {nested_key}.{sub_k} 存在自述与实算分裂。",
                                        claimed=decl_sub[sub_k],
                                        measured=emp_v,
                                        correction={nested_key: {sub_k: emp_v}},
                                    )
                                )

        # 6) decisions.json 缺失或空 ops（在已有执行事件时）
        if is_decisions_file and snap.events:
            ops = data.get("ops")
            if not isinstance(ops, list) or len(ops) == 0:
                findings.append(
                    InvariantFinding(
                        code="PROVENANCE_DECISION_CONFLICT",
                        severity="blocking",
                        dataset=rel,
                        message=f"{rel} 缺失非空溯源操作列表 `ops`",
                        detail="decisions.json 必须包含与实算一致的非空 ops 操作序列。",
                    )
                )

    return findings


__all__ = [
    "ExecutionProvenanceEvent",
    "ProvenanceSnapshot",
    "ProvenanceTracker",
    "compute_provenance_digest",
    "seal_decisions_evidence",
    "sync_primitive_events_into_snapshot",
    "verify_and_bind_provenance",
]
