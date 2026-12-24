# -*- coding: utf-8 -*-
"""Verifier-Guided Test-Time Compute 调度器（DAIR-565 §1.2–§1.4，v1.1 定稿）。

四件事，全部**确定性**（不读自然语言、不让模型自觉）：

1. **升级触发**：T0（首次即升 N=2）只读 ``GeoForensicsReport`` 的结构化事实；
   T1（首验未全绿 → N=4）只读 gate 结果；T2 是收敛/熔断，禁止升级。
   N 在一次 run 内只增不减，每次升级都带触发器 ID 与证据快照。
2. **策略级多样性**：每条路径是 5 元组（面积口径/引擎/假设/算法/参数），
   至少 2 个轴与其它路径不同；只差 temperature/seed 的伪多样性不计有效路径。
3. **物理隔离**：路径 i 的输出根固定 ``output/path_{i}/``；FastGeo 可并行，
   ArcPy 通道强制串行（持久内核单实例独占）。
4. **三阶段选解**：硬筛（``ok=None`` 绝不等于通过）→ 数值共识聚类
   （簇大小=1 且 N≥2 → ``CONSENSUS_ABSENT``）→ 词典序决胜（不用加权和）。
"""

from __future__ import annotations

import hashlib
import json
import math
import statistics
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

#: T0 触发器（首次体检即升 N=2）。
T0_CRS_LIE = "T0_CRS_LIE"
T0_UNIT_GAP = "T0_UNIT_GAP"
T0_OVERLAP = "T0_OVERLAP"
T0_CATEGORICAL_RESAMPLE = "T0_CATEGORICAL_RESAMPLE"
T0_GRID_MISALIGN = "T0_GRID_MISALIGN"
#: T1 触发器（首验未全绿 → N=4）。
T1_NOT_GREEN = "T1_NOT_GREEN"
T1_PROVENANCE_SPLIT = "T1_PROVENANCE_SPLIT"
T1_STALLED = "T1_STALLED"
#: T2 停止原因（禁止升级）。
T2_BUDGET = "budget"
T2_CONSENSUS = "consensus"
T2_DUPLICATE = "duplicate_strategy"

T0_TRIGGERS = (T0_CRS_LIE, T0_UNIT_GAP, T0_OVERLAP, T0_CATEGORICAL_RESAMPLE, T0_GRID_MISALIGN)
T1_TRIGGERS = (T1_NOT_GREEN, T1_PROVENANCE_SPLIT, T1_STALLED)

#: 单位断层档带（与 forensics.table_anomaly.SCALE_JUMP_BANDS 同源）。
_UNIT_GAP_BANDS: tuple[tuple[float, float], ...] = (
    (8.0, 20.0),
    (80.0, 120.0),
    (500.0, 1500.0),
    (8000.0, 12000.0),
)

#: 任务类型 → (指标向量键, 相对容差)。键在路径间取交集；无交集 = 无共识证据。
TASK_METRICS: dict[str, tuple[tuple[str, ...], float]] = {
    "area": (("total_area", "zone_area", "share"), 0.005),
    "count": (("total_count", "zone_count"), 1e-6),
    "transition": (("row_marginal", "col_marginal", "diagonal"), 0.005),
    "hydro": (("basin_area", "river_length", "covered_pop"), 0.02),
    "network": (("reachable_pop", "mean_travel_time", "coverage"), 0.02),
    "spatial_stats": (("moran_i", "gi_star_set", "loocv_rmse"), 0.02),
}

#: 策略 5 轴。``temperature`` / ``seed`` 不在其中——它们制造的是伪多样性。
AXES: tuple[str, ...] = ("area_basis", "engine", "hypothesis", "algorithm", "params")


@dataclass(frozen=True)
class StrategySpec:
    """一条求解路径（5 元组 + 输出根）。"""

    path_id: str
    area_basis: str
    engine: str
    hypothesis: Mapping[str, Any] = field(default_factory=dict)
    algorithm: str = "native"
    params: Mapping[str, Any] = field(default_factory=dict)
    output_root: str = ""

    def axes(self) -> dict[str, Any]:
        return {
            "area_basis": self.area_basis,
            "engine": self.engine,
            "hypothesis": dict(self.hypothesis),
            "algorithm": self.algorithm,
            "params": dict(self.params),
        }

    def fingerprint(self) -> str:
        payload = json.dumps(self.axes(), sort_keys=True, ensure_ascii=False, default=str)
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]

    def diversity(self, other: "StrategySpec") -> int:
        """与另一路径不同的轴数（≥2 才算有效多样性）。"""
        mine, theirs = self.axes(), other.axes()
        return sum(1 for axis in AXES if mine[axis] != theirs[axis])

    def to_dict(self) -> dict[str, Any]:
        return {
            "path_id": self.path_id,
            **self.axes(),
            "output_root": self.output_root,
            "fingerprint": self.fingerprint(),
        }


@dataclass
class PathResult:
    """一条路径的执行结果（gate 集合 + 关键指标 + 成本）。"""

    path_id: str
    gates: list[Mapping[str, Any]] = field(default_factory=list)
    metrics: dict[str, float] = field(default_factory=dict)
    wall_clock_s: float = 0.0
    advisory_count: int = 0
    error: str = ""

    def blocking_failures(self) -> list[Mapping[str, Any]]:
        return [gate for gate in self.gates if _gate_blocks(gate)]


@dataclass(frozen=True)
class TTCPlan:
    profile: str
    lane: str
    n_paths: int
    triggers: tuple[dict[str, Any], ...] = ()
    strategies: tuple[StrategySpec, ...] = ()
    task_type: str = "area"

    def to_dict(self) -> dict[str, Any]:
        return {
            "profile": self.profile,
            "lane": self.lane,
            "n_paths": self.n_paths,
            "triggers": [dict(item) for item in self.triggers],
            "strategies": [spec.to_dict() for spec in self.strategies],
            "task_type": self.task_type,
        }


@dataclass(frozen=True)
class Selection:
    status: str  # SELECTED / CONSENSUS_ABSENT / UNRESOLVED
    selected_path: str | None
    cluster_members: tuple[str, ...] = ()
    consensus_metrics: Mapping[str, float] = field(default_factory=dict)
    rejected: tuple[dict[str, Any], ...] = ()
    confidence: str = "high"
    advisory: tuple[str, ...] = ()
    n_paths: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "selected_path": self.selected_path,
            "cluster_members": list(self.cluster_members),
            "consensus_metrics": dict(self.consensus_metrics),
            "rejected": [dict(item) for item in self.rejected],
            "confidence": self.confidence,
            "advisory": list(self.advisory),
            "n_paths": self.n_paths,
        }


# ------------------------------------------------------------------ 归一化工具
def _get(obj: Any, *path: str, default: Any = None) -> Any:
    current = obj
    for key in path:
        if current is None:
            return default
        if isinstance(current, Mapping):
            current = current.get(key, default)
        else:
            current = getattr(current, key, default)
    return current


def _as_float(value: Any) -> float | None:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if math.isfinite(out) else None


def _gate_blocks(gate: Mapping[str, Any] | Any) -> bool:
    """``ok is not True`` 且级别为 blocking → 阻断（``ok=None`` 也算）。"""
    level = str(_get(gate, "level", default=None) or _get(gate, "severity", default=None) or "blocking").lower()
    if level != "blocking":
        return False
    has_ok = ("ok" in gate) if isinstance(gate, Mapping) else hasattr(gate, "ok")
    if has_ok:
        # 显式 ok=None（skipped/inconclusive）绝不等于通过。
        return _get(gate, "ok") is not True
    # InvariantFinding 形状：没有 ok 字段，severity=blocking 即失败。
    severity = str(_get(gate, "severity", default="") or "").lower()
    return severity == "blocking" or bool(_get(gate, "code", default=None))


def _gate_name(gate: Mapping[str, Any] | Any) -> str:
    return str(
        _get(gate, "check_id", default=None)
        or _get(gate, "name", default=None)
        or _get(gate, "code", default=None)
        or "gate"
    )


def _rejected_reason(result: PathResult) -> str:
    failures = result.blocking_failures()
    if failures:
        return "blocking:" + ",".join(_gate_name(g) for g in failures[:5])
    if result.error:
        return f"error:{result.error}"
    return "unknown"


# ------------------------------------------------------------------ 触发器
def evaluate_t0_triggers(forensics: Any | None) -> list[dict[str, Any]]:
    """从 ``GeoForensicsReport``（对象或其 ``to_dict()``）判定 T0 触发器。"""
    if forensics is None:
        return []
    datasets = _get(forensics, "datasets", default={}) or {}
    if isinstance(datasets, Sequence) and not isinstance(datasets, (str, bytes)):
        items = [(str(_get(ds, "path", default=f"ds{i}")), ds) for i, ds in enumerate(datasets)]
    elif isinstance(datasets, Mapping):
        items = [(str(key), value) for key, value in datasets.items()]
    else:
        items = []

    triggers: list[dict[str, Any]] = []

    def _add(trigger_id: str, path: str, **evidence: Any) -> None:
        triggers.append({"id": trigger_id, "path": path, "evidence": evidence})

    raster_infos: list[dict[str, Any]] = []
    for path, dataset in items:
        verdict = str(_get(dataset, "crs", "crs_verdict", default="") or "").upper()
        if verdict == "CONTRADICTED_LIE":
            _add(T0_CRS_LIE, path, crs_verdict=verdict,
                 declared_wkid=_get(dataset, "crs", "declared_wkid"),
                 inferred_wkid=_get(dataset, "crs", "inferred_wkid"))
        elif verdict in {"MISSING", "AMBIGUOUS"}:
            _add(T0_CRS_LIE, path, crs_verdict=verdict)

        jumps = _get(dataset, "table", "batch_scale_jumps", default=[]) or []
        gap_ratio = _as_float(_get(dataset, "table", "gap_ratio", default=None))
        hit_ratios: list[float] = []
        if gap_ratio is not None and any(lo <= gap_ratio <= hi for lo, hi in _UNIT_GAP_BANDS):
            hit_ratios.append(gap_ratio)
        for jump in jumps:
            ratio = _as_float(_get(jump, "ratio", default=None))
            if ratio is not None and any(lo <= ratio <= hi for lo, hi in _UNIT_GAP_BANDS):
                hit_ratios.append(ratio)
        if hit_ratios:
            _add(T0_UNIT_GAP, path, ratios=sorted(hit_ratios), bands=list(_UNIT_GAP_BANDS))

        overlap = _as_float(_get(dataset, "topology", "overlap_ratio", default=None))
        if overlap is not None and overlap > 1e-3:
            _add(T0_OVERLAP, path, overlap_ratio=overlap,
                 overlap_pair_count=_get(dataset, "topology", "overlap_pair_count", default=0))

        raster = _get(dataset, "raster", default=None)
        nature = str(_get(raster, "data_nature", default="") or "").upper()
        resampling = str(_get(raster, "recommended_resampling", default="") or "").upper()
        if nature == "CATEGORICAL" and resampling not in {"NEAREST", "MODE"}:
            _add(T0_CATEGORICAL_RESAMPLE, path, data_nature=nature, recommended_resampling=resampling)
        if raster is not None:
            csm = _get(raster, "cell_size_meters_at_center_lat", default=None)
            csn = _get(raster, "cell_size_native", default=None)
            cell = csm if isinstance(csm, (list, tuple)) and len(csm) >= 2 else csn
            cell_xy: tuple[float, float] | None = None
            if isinstance(cell, (list, tuple)) and len(cell) >= 2:
                cx, cy = _as_float(cell[0]), _as_float(cell[1])
                if cx is not None and cy is not None and cx > 0 and cy > 0:
                    cell_xy = (cx, cy)
            wkid = _get(dataset, "crs", "inferred_wkid", default=None) or _get(dataset, "crs", "declared_wkid", default=None)
            raster_infos.append({"path": path, "nature": nature, "cell": cell_xy, "wkid": wkid})

    # 分类栅格跨分辨率 / 跨 CRS 重采样：多栅格中存在分类/二值栅格，且分辨率或坐标系不一致，
    # 说明对齐/叠加必然触发分类栅格重采样（NEAREST vs MODE 口径分歧），应触发 T0_CATEGORICAL_RESAMPLE。
    if not any(item["id"] == T0_CATEGORICAL_RESAMPLE for item in triggers) and len(raster_infos) >= 2:
        cat_rasters = [info for info in raster_infos if info["nature"] in {"CATEGORICAL", "BINARY_MASK"}]
        if cat_rasters:
            cells = [(info["path"], info["cell"]) for info in raster_infos if info["cell"] is not None]
            res_mismatch = False
            for i in range(len(cells)):
                for j in range(i + 1, len(cells)):
                    (cx_a, cy_a), (cx_b, cy_b) = cells[i][1], cells[j][1]
                    if _relative_diff(cx_a, cx_b) > 0.01 or _relative_diff(cy_a, cy_b) > 0.01:
                        res_mismatch = True
                        break
                if res_mismatch:
                    break
            wkids = {info["wkid"] for info in raster_infos if info["wkid"] is not None}
            crs_mismatch = len(wkids) >= 2
            if res_mismatch or crs_mismatch:
                _add(
                    T0_CATEGORICAL_RESAMPLE,
                    cat_rasters[0]["path"],
                    reason=(
                        "cross_resolution_categorical_resample"
                        if res_mismatch
                        else "cross_crs_categorical_resample"
                    ),
                    categorical_rasters=[info["path"] for info in cat_rasters],
                    resolutions={p: list(c) for p, c in cells},
                    wkids=sorted(int(w) for w in wkids) if crs_mismatch else [],
                )

    for alert in _get(forensics, "cross_layer_alerts", default=[]) or []:
        code = str(_get(alert, "code", default="") or "").upper()
        message = str(_get(alert, "message", default="") or "")
        if "GRID_MISALIGN" in code or "原点偏移" in message:
            _add(T0_GRID_MISALIGN, str(_get(alert, "path", default="cross_layer")), code=code, message=message[:200])
    return triggers


# ------------------------------------------------------------------ 策略构造
#: 基础 4 路径模板：两两之间至少 2 个轴不同（不是 temperature/seed）。
_BASE_STRATEGIES: tuple[dict[str, Any], ...] = (
    {"area_basis": "planar_ea", "engine": "fastgeo", "hypothesis": {}, "algorithm": "native", "params": {}},
    {"area_basis": "geodesic", "engine": "fastgeo", "hypothesis": {}, "algorithm": "geodesic_sum", "params": {"geod": True}},
    {"area_basis": "planar_ea", "engine": "gdal", "hypothesis": {"epsg": 4547}, "algorithm": "native", "params": {}},
    {"area_basis": "planar_ea", "engine": "fastgeo", "hypothesis": {"unit": "ha"}, "algorithm": "cross_check", "params": {}},
)


def _apply_trigger(spec: dict[str, Any], triggers: Sequence[Mapping[str, Any]], index: int) -> dict[str, Any]:
    """把触发器的事实折进路径假设（每条路径押不同的解释，验证器才有区分度）。"""
    out = {
        "area_basis": spec["area_basis"],
        "engine": spec["engine"],
        "hypothesis": dict(spec["hypothesis"]),
        "algorithm": spec["algorithm"],
        "params": dict(spec["params"]),
    }
    ids = {str(item.get("id") or "") for item in triggers}
    # path_0 押一种解释，其余三条押相反解释：两两仍保持 ≥2 轴差异，
    # 避免触发后只剩「引擎」一个轴（伪多样性不计有效路径）。
    flag = 0 if index == 0 else 1
    if T0_CRS_LIE in ids:
        out["hypothesis"]["epsg"] = 4547 if flag == 0 else 4548
    if T0_UNIT_GAP in ids:
        out["hypothesis"]["unit"] = "ha" if flag == 0 else "mu"
    if T0_OVERLAP in ids:
        out["hypothesis"]["overlap_policy"] = "keep_measured" if flag == 0 else "dedupe"
    if T0_CATEGORICAL_RESAMPLE in ids:
        out["params"]["resampling"] = "mode" if flag == 0 else "nearest"
    if T0_GRID_MISALIGN in ids:
        out["params"]["align"] = "area_conserving" if flag == 0 else "tap"
    return out


def build_strategies(
    triggers: Sequence[Mapping[str, Any]] = (),
    *,
    n_paths: int = 1,
    task_type: str = "area",
) -> list[StrategySpec]:
    """构造 ``n_paths`` 条**有效多样性**路径（两两 ≥2 轴不同）。"""
    count = max(1, min(4, int(n_paths)))
    specs: list[StrategySpec] = []
    for index in range(count):
        base = _apply_trigger(_BASE_STRATEGIES[index % len(_BASE_STRATEGIES)], triggers, index)
        spec = StrategySpec(
            path_id=f"path_{index}",
            area_basis=str(base["area_basis"]),
            engine=str(base["engine"]),
            hypothesis=dict(base["hypothesis"]),
            algorithm=str(base["algorithm"]),
            params={**dict(base["params"]), "task_type": task_type},
            output_root=f"output/path_{index}/",
        )
        if any(spec.fingerprint() == other.fingerprint() for other in specs):
            continue
        specs.append(spec)
    return specs


def prepare_output_roots(workspace: str | Path, specs: Iterable[StrategySpec]) -> list[Path]:
    """创建 ``output/path_{i}/`` 隔离目录（路径之间零共享写）。"""
    roots: list[Path] = []
    for spec in specs:
        root = Path(workspace) / spec.output_root
        root.mkdir(parents=True, exist_ok=True)
        roots.append(root)
    return roots


# ------------------------------------------------------------------ 选解
def _relative_diff(a: float, b: float) -> float:
    return abs(a - b) / max(abs(a), abs(b), 1e-12)


def _metric_keys(results: Sequence[PathResult], task_type: str) -> tuple[str, ...]:
    wanted, _tol = TASK_METRICS.get(task_type, ((), 0.01))
    shared = set(results[0].metrics) if results else set()
    for item in results[1:]:
        shared &= set(item.metrics)
    preferred = [key for key in wanted if key in shared]
    if preferred:
        return tuple(preferred)
    return tuple(sorted(shared))


def _connected(a: PathResult, b: PathResult, keys: Sequence[str], tolerance: float) -> bool:
    if not keys:
        return False
    for key in keys:
        av, bv = _as_float(a.metrics.get(key)), _as_float(b.metrics.get(key))
        if av is None or bv is None:
            return False
        if _relative_diff(av, bv) > tolerance:
            return False
    return True


def _clusters(results: Sequence[PathResult], keys: Sequence[str], tolerance: float) -> list[list[PathResult]]:
    parent = list(range(len(results)))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i in range(len(results)):
        for j in range(i + 1, len(results)):
            if _connected(results[i], results[j], keys, tolerance):
                ri, rj = find(i), find(j)
                if ri != rj:
                    parent[rj] = ri
    groups: dict[int, list[PathResult]] = {}
    for i, item in enumerate(results):
        groups.setdefault(find(i), []).append(item)
    out = list(groups.values())
    out.sort(key=lambda group: (-len(group), min(item.path_id for item in group)))
    return out


def _median(values: Sequence[float]) -> float:
    """偶数个取中间两数均值（取上中位数会让 N=2 系统性偏向 path_1）。"""
    return float(statistics.median(values)) if values else 0.0


def _deviation(result: PathResult, cluster: Sequence[PathResult], keys: Sequence[str]) -> float:
    if not keys or not cluster:
        return 0.0
    worst = 0.0
    for key in keys:
        values = [v for v in (_as_float(item.metrics.get(key)) for item in cluster) if v is not None]
        value = _as_float(result.metrics.get(key))
        if value is None or not values:
            continue
        center = _median(values)
        # 以簇中位数为分母（对称口径）：N=2 时两条路径的偏差严格相等，
        # 决胜交给墙钟/path_id，避免系统性偏向数值更大的那条。
        worst = max(worst, abs(value - center) / max(abs(center), 1e-12))
    return worst


def _lexicographic_key(result: PathResult, cluster: Sequence[PathResult], keys: Sequence[str]) -> tuple[Any, ...]:
    return (
        len(result.blocking_failures()),
        int(result.advisory_count),
        # 量化到 1e-9：对称情形的浮点噪声不应压过墙钟/path_id 决胜。
        round(_deviation(result, cluster, keys), 9),
        round(float(result.wall_clock_s), 3),
        result.path_id,
    )


# ------------------------------------------------------------------ 调度器
class TTCScheduler:
    """单调升级状态机 + 三阶段选解器。"""

    def __init__(
        self,
        *,
        profile: str = "standard",
        lane: str = "A",
        max_paths: int = 1,
        max_llm_calls_per_task: int = 30,
        run_deadline_seconds: float = 1200.0,
        task_type: str = "area",
    ) -> None:
        self.profile = profile
        self.lane = lane
        self.max_paths = max(1, min(4, int(max_paths)))
        self.max_llm_calls_per_task = max(1, int(max_llm_calls_per_task))
        self.run_deadline_seconds = float(run_deadline_seconds)
        self.task_type = task_type
        self.n_paths = 1
        self.triggers: list[dict[str, Any]] = []
        self.escalations: list[dict[str, Any]] = []
        self._seen_fingerprints: set[str] = set()
        self._lock = threading.Lock()

    @classmethod
    def from_proof(cls, proof: Mapping[str, Any] | None, *, task_type: str = "area") -> "TTCScheduler":
        data = dict(proof or {})
        return cls(
            profile=str(data.get("profile") or "standard"),
            lane=str(data.get("lane") or "A"),
            max_paths=int(data.get("best_of_n") or 1),
            max_llm_calls_per_task=int(data.get("max_llm_calls_per_task") or 30),
            run_deadline_seconds=float(data.get("run_deadline_seconds") or 1200.0),
            task_type=task_type,
        )

    # -------------------------------------------------------------- 计划
    def plan(self, forensics: Any | None = None, *, task_type: str | None = None) -> TTCPlan:
        """按档位与 T0 事实产出首轮计划。A/B 道永不扩路。"""
        self.task_type = task_type or self.task_type
        found = evaluate_t0_triggers(forensics)
        self.triggers = [dict(item) for item in found]
        if self.lane in {"A", "B"}:
            n = 1
        else:
            n = 2 if found else 1
            n = max(n, self.n_paths)  # 单调：已升级过的 N 不因重算计划回退
        n = min(n, self.max_paths)
        self.n_paths = n
        specs = build_strategies(found, n_paths=n, task_type=self.task_type)
        return TTCPlan(
            profile=self.profile,
            lane=self.lane,
            n_paths=len(specs),
            triggers=tuple(self.triggers),
            strategies=tuple(specs),
            task_type=self.task_type,
        )

    def register_strategy(self, spec: StrategySpec) -> bool:
        """登记路径指纹；重复策略返回 ``False``（T2_DUPLICATE，禁止重复执行）。"""
        with self._lock:
            fingerprint = spec.fingerprint()
            if fingerprint in self._seen_fingerprints:
                return False
            self._seen_fingerprints.add(fingerprint)
            return True

    # -------------------------------------------------------------- 升级
    def on_gate_results(
        self,
        path_id: str,
        gates: Sequence[Mapping[str, Any]],
        *,
        stalled_rounds: int = 0,
        provenance_conflict: bool = False,
    ) -> dict[str, Any] | None:
        """首验 gate 结果 → T1 升级（只增不减）。A/B 道单路，永久关闭扩路。"""
        if self.lane in {"A", "B"}:
            return None
        failures = [gate for gate in gates if _gate_blocks(gate)]
        hit: list[str] = []
        evidence: dict[str, Any] = {"path_id": path_id}
        if failures:
            hit.append(T1_NOT_GREEN)
            evidence["blocking"] = [_gate_name(gate) for gate in failures[:8]]
        if provenance_conflict:
            hit.append(T1_PROVENANCE_SPLIT)
        if int(stalled_rounds) >= 2:
            hit.append(T1_STALLED)
            evidence["stalled_rounds"] = int(stalled_rounds)
        if not hit:
            return None
        target = min(self.max_paths, 4)
        previous = self.n_paths
        if target > self.n_paths:
            self.n_paths = target
        record = {
            "trigger": hit,
            "previous_n": previous,
            "n": self.n_paths,
            "applied": self.n_paths > previous,
            "evidence": evidence,
        }
        self.escalations.append(record)
        return record

    # -------------------------------------------------------------- T2
    def budget_stop(
        self,
        *,
        elapsed_s: float,
        llm_calls: int = 0,
        run_deadline_seconds: float | None = None,
        max_llm_calls: int | None = None,
    ) -> str | None:
        deadline = float(self.run_deadline_seconds if run_deadline_seconds is None else run_deadline_seconds)
        call_cap = int(max_llm_calls or self.max_llm_calls_per_task)
        if deadline > 0 and float(elapsed_s) >= 0.85 * deadline:
            return T2_BUDGET
        if int(llm_calls) >= call_cap:
            return T2_BUDGET
        return None

    def consensus_stop(self, results: Sequence[PathResult], *, task_type: str | None = None) -> str | None:
        """已有 ≥2 条路径通过全部 blocking 且指标在容差内 → 提前收敛。"""
        green = [item for item in results if not item.blocking_failures()]
        if len(green) < 2:
            return None
        keys = _metric_keys(green, task_type or self.task_type)
        tolerance = TASK_METRICS.get(task_type or self.task_type, ((), 0.01))[1]
        clusters = _clusters(green, keys, tolerance)
        if clusters and len(clusters[0]) >= 2:
            return T2_CONSENSUS
        return None

    # -------------------------------------------------------------- 执行
    def execute(
        self,
        specs: Sequence[StrategySpec],
        executor: Callable[[StrategySpec], PathResult],
        *,
        deadline_s: float | None = None,
        max_workers: int | None = None,
        llm_calls: int = 0,
    ) -> tuple[list[PathResult], str | None]:
        """按隔离目录执行路径；FastGeo 可并行，ArcPy/GDAL 强制串行。

        ``executor(spec)`` 由调用方提供（真实 run / 测试替身）。返回
        ``(results, stop_reason)``；``stop_reason`` ∈ {budget, consensus,
        duplicate_strategy, None}。
        """
        deadline = float(self.run_deadline_seconds if deadline_s is None else deadline_s)
        start = time.monotonic()
        unique: list[StrategySpec] = []
        for spec in list(specs)[: self.max_paths]:
            if not self.register_strategy(spec):
                return [], T2_DUPLICATE
            unique.append(spec)
        if not unique:
            return [], None

        results: list[PathResult] = []

        def _budget() -> str | None:
            return self.budget_stop(elapsed_s=time.monotonic() - start, run_deadline_seconds=deadline)

        if any(spec.engine != "fastgeo" for spec in unique) or (max_workers or 1) <= 1:
            for spec in unique:
                reason = _budget()
                if reason:
                    return results, reason
                try:
                    results.append(executor(spec))
                except Exception as exc:  # 单条路径崩溃不能拖垮整轮选解
                    results.append(PathResult(path_id=spec.path_id, error=str(exc)[:300]))
                if self.consensus_stop(results):
                    return results, T2_CONSENSUS
            return results, None

        workers = max(1, min(int(max_workers or self.max_paths), len(unique)))
        ordered: dict[str, PathResult] = {}
        with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="ttc-path") as pool:
            futures = {pool.submit(executor, spec): spec for spec in unique}
            for future in as_completed(futures):
                spec = futures[future]
                try:
                    ordered[spec.path_id] = future.result()
                except Exception as exc:  # 单条路径崩溃不能拖垮整轮选解
                    ordered[spec.path_id] = PathResult(path_id=spec.path_id, error=str(exc)[:300])
                results = [ordered[item.path_id] for item in unique if item.path_id in ordered]
                if self.consensus_stop(results):
                    for pending in futures:
                        pending.cancel()
                    return results, T2_CONSENSUS
        return [ordered[spec.path_id] for spec in unique if spec.path_id in ordered], None

    # -------------------------------------------------------------- 选解
    def select(
        self,
        candidates: Sequence[PathResult],
        *,
        task_type: str | None = None,
        tolerance: float | None = None,
    ) -> Selection:
        """三阶段选解：硬筛 → 共识聚类 → 词典序（§1.4，顺序不可交换）。"""
        task = task_type or self.task_type
        n_paths = len(candidates)
        if n_paths == 0:
            return Selection(status="UNRESOLVED", selected_path=None, n_paths=0,
                             advisory=("no_candidate_paths",))

        survivors = [item for item in candidates if not item.blocking_failures()]
        rejected: list[dict[str, Any]] = [
            {"path": item.path_id, "reason": _rejected_reason(item)}
            for item in candidates
            if item.blocking_failures()
        ]
        if not survivors:
            return Selection(
                status="UNRESOLVED",
                selected_path=None,
                rejected=tuple(rejected),
                confidence="low",
                advisory=("all_paths_blocked", "禁止用平均/投票伪造解"),
                n_paths=n_paths,
            )

        keys = _metric_keys(survivors, task)
        tol = float(TASK_METRICS.get(task, ((), 0.01))[1] if tolerance is None else tolerance)
        clusters = _clusters(survivors, keys, tol)
        best_cluster = clusters[0]
        consensus_metrics = {
            key: _median([v for v in (_as_float(item.metrics.get(key)) for item in best_cluster) if v is not None])
            for key in keys
        }

        if len(best_cluster) >= 2:
            chosen = min(best_cluster, key=lambda item: _lexicographic_key(item, best_cluster, keys))
            others = [item for item in survivors if item.path_id not in {x.path_id for x in best_cluster}]
            for item in others:
                rejected.append({"path": item.path_id, "reason": "outside_consensus_cluster"})
            return Selection(
                status="SELECTED",
                selected_path=chosen.path_id,
                cluster_members=tuple(item.path_id for item in best_cluster),
                consensus_metrics=consensus_metrics,
                rejected=tuple(rejected),
                confidence="high" if chosen.advisory_count == 0 else "medium",
                n_paths=n_paths,
            )

        if n_paths == 1:
            only = survivors[0]
            return Selection(
                status="SELECTED",
                selected_path=only.path_id,
                cluster_members=(only.path_id,),
                consensus_metrics=consensus_metrics,
                rejected=tuple(rejected),
                confidence="medium",
                advisory=("single_path_no_cross_check",),
                n_paths=1,
            )

        # 簇大小 = 1 且 N≥2：没有第二条路径印证，禁止默认取先完成的那条。
        chosen = min(survivors, key=lambda item: _lexicographic_key(item, survivors, keys))
        for item in survivors:
            if item.path_id != chosen.path_id:
                rejected.append({"path": item.path_id, "reason": "no_numeric_consensus"})
        return Selection(
            status="CONSENSUS_ABSENT",
            selected_path=chosen.path_id,
            cluster_members=(chosen.path_id,),
            consensus_metrics=consensus_metrics,
            rejected=tuple(rejected),
            confidence="low",
            advisory=("no_second_path_corroboration", "关键数字请人工复核"),
            n_paths=n_paths,
        )


__all__ = [
    "AXES",
    "PathResult",
    "Selection",
    "StrategySpec",
    "T0_CATEGORICAL_RESAMPLE",
    "T0_CRS_LIE",
    "T0_GRID_MISALIGN",
    "T0_OVERLAP",
    "T0_TRIGGERS",
    "T0_UNIT_GAP",
    "T1_NOT_GREEN",
    "T1_PROVENANCE_SPLIT",
    "T1_STALLED",
    "T1_TRIGGERS",
    "T2_BUDGET",
    "T2_CONSENSUS",
    "T2_DUPLICATE",
    "TASK_METRICS",
    "TTCPlan",
    "TTCScheduler",
    "build_strategies",
    "evaluate_t0_triggers",
    "prepare_output_roots",
]
