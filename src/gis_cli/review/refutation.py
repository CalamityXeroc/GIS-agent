# -*- coding: utf-8 -*-
"""反证式自检：四类**纯确定性**反证模板（DAIR-565 §2.2 / §2.3）。

为什么是「反证」而不是再加一条断言：C1 类错误的死因不是「没算」，而是
「算了 0.627 之后没有一个假设去反驳它」。断言问「分项和 == 总量吗」，
反证问「**如果单位假设是错的，我们会看到什么指纹**」。四类模板都只读
已量测的数值事实，0 次额外模型 rollout，A/B/C 三车道都能跑。

三条硬规则（§2.2）：

1. 每条 :class:`RefutationTask` 都带可执行脚本与真实输出；没有输出 = ``inconclusive``；
2. ``verdict=None``（无法判定）**不是通过**——blocking 语义下等同失败；
3. 反证优先于确认：``verdict=True`` 表示**原假设被推翻**，应触发 blocking finding。

模板函数既可在进程内直接调用（单测/断言库），也可通过
:func:`build_script` 生成自包含脚本交给 ``FastGeoRunner`` 在独立解释器里跑
（``run_in_runner``）——后者是「在 FastGeoRunner 上落地」的通道。
"""

from __future__ import annotations

import itertools
import json
import math
import statistics
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from .invariants import STANDARD_AREA_UNITS_M2

#: 模板 ID（与 DAIR-565 §2.3 一一对应）。
TEMPLATE_UNIT_BATCH_SWITCH = "UNIT_BATCH_SWITCH"
TEMPLATE_PRJ_DECLARED_LIE = "PRJ_DECLARED_LIE"
TEMPLATE_TOPOLOGY_OVERLAP_INFLATION = "TOPOLOGY_OVERLAP_INFLATION"
TEMPLATE_RASTER_UPSCALE_MEAN_VS_SUM = "RASTER_UPSCALE_MEAN_VS_SUM"

TEMPLATE_IDS: tuple[str, ...] = (
    TEMPLATE_UNIT_BATCH_SWITCH,
    TEMPLATE_PRJ_DECLARED_LIE,
    TEMPLATE_TOPOLOGY_OVERLAP_INFLATION,
    TEMPLATE_RASTER_UPSCALE_MEAN_VS_SUM,
)

#: ``data_nature`` 取值归一（栅格反证的前置判据，判错会让结论反向）。
_COUNT_NATURES = frozenset({"COUNT", "COUNTS", "COUNTER", "CENSUS"})
_DENSITY_NATURES = frozenset({"DENSITY", "DENSITIES", "RATE"})


@dataclass(frozen=True)
class RefutationTask:
    """一条结构化反证记录（§2.2 契约）。"""

    ref_id: str
    template: str
    hypothesis: str
    counter_hypothesis: str
    decision_rule: str
    expected_signature: dict[str, Any] = field(default_factory=dict)
    #: ``True`` = 原假设被推翻（触发 blocking）；``False`` = 未推翻；``None`` = 无法判定（≠通过）。
    verdict: bool | None = None
    evidence: dict[str, Any] = field(default_factory=dict)
    script: str = ""
    attempts: int = 1

    @property
    def status(self) -> str:
        if self.verdict is True:
            return "refuted"
        if self.verdict is False:
            return "not_refuted"
        return "inconclusive"

    @property
    def blocking(self) -> bool:
        """被推翻的原假设是 GIS 合约违规，按 blocking 处理。"""
        return self.verdict is True

    def to_dict(self) -> dict[str, Any]:
        return {
            "ref_id": self.ref_id,
            "template": self.template,
            "hypothesis": self.hypothesis,
            "counter_hypothesis": self.counter_hypothesis,
            "decision_rule": self.decision_rule,
            "expected_signature": dict(self.expected_signature),
            "verdict": self.verdict,
            "status": self.status,
            "blocking": self.blocking,
            "evidence": dict(self.evidence),
            "script": self.script,
            "attempts": self.attempts,
        }


def _inconclusive(
    template: str,
    ref_id: str,
    hypothesis: str,
    counter: str,
    rule: str,
    reason: str,
    *,
    evidence: Mapping[str, Any] | None = None,
    script: str = "",
) -> RefutationTask:
    payload = dict(evidence or {})
    payload.setdefault("reason", reason)
    return RefutationTask(
        ref_id=ref_id,
        template=template,
        hypothesis=hypothesis,
        counter_hypothesis=counter,
        decision_rule=rule,
        verdict=None,
        evidence=payload,
        script=script,
    )


def _num(value: Any) -> float | None:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if math.isfinite(out) else None


# ------------------------------------------------------------ 模板 1：单位批次切换
def refute_unit_batch_switch(
    rows: Sequence[Mapping[str, Any]],
    area_m2: Mapping[str, float],
    *,
    region_key: str = "region",
    batch_key: str = "batch",
    value_key: str = "area",
    units: Mapping[str, float] | None = None,
    max_combos: int = 5000,
) -> RefutationTask:
    """C1 类：逐批不同单位 vs 单批统一单位（§2.3 模板 1）。

    ``area_m2`` 是各区域的**椭球真面积**（m²），由 forensics/Geod 提供——
    没有它就无法判「哪套单位解释更贴近真值」，只能 inconclusive。
    """
    ref_id = "R-UNIT-001"
    hypothesis = "所有批次面积单位相同（单一单位假设）"
    counter = "不同批次使用不同单位（逐批切换假设）"
    rule = (
        "best_mixed.median_abs_rel_err < 0.02 且 "
        "best_single.median_abs_rel_err > 10 × best_mixed 且 best_mixed.cv < 0.15"
    )
    unit_map = {str(k): float(v) for k, v in (units or STANDARD_AREA_UNITS_M2).items() if float(v) > 0}

    batches = sorted({str(row.get(batch_key) or "") for row in rows if row.get(batch_key)})
    regions = {str(row.get(region_key) or "") for row in rows if row.get(region_key)}
    if not batches or not regions:
        return _inconclusive(
            TEMPLATE_UNIT_BATCH_SWITCH, ref_id, hypothesis, counter, rule,
            "台账缺批次或区域列，无法构造残差表",
            evidence={"batches": batches, "regions": sorted(regions)},
        )
    matched = {r: float(area_m2[r]) for r in regions if r in area_m2 and float(area_m2[r]) > 0}
    if not matched:
        return _inconclusive(
            TEMPLATE_UNIT_BATCH_SWITCH, ref_id, hypothesis, counter, rule,
            "没有与 area_m2 对齐的区域，无法判定单位口径",
            evidence={"batches": batches, "regions": sorted(regions), "area_m2_keys": sorted(area_m2)},
        )

    clean: list[dict[str, Any]] = []
    for row in rows:
        region = str(row.get(region_key) or "")
        batch = str(row.get(batch_key) or "")
        value = _num(row.get(value_key))
        if region in matched and batch and value is not None:
            clean.append({"region": region, "batch": batch, "value": value})
    if not clean:
        return _inconclusive(
            TEMPLATE_UNIT_BATCH_SWITCH, ref_id, hypothesis, counter, rule,
            "数值列无法解析为有限数",
        )

    # 先算组合数再决定是否 product：7 批×5 单位已 78,125 元组，12 批 ≈ 2.4 亿，
    # 先构造再判上限会直接把进程内存打爆（review 打回项 2）。
    total_combos = len(unit_map) ** len(batches)
    if total_combos > max_combos:
        return _inconclusive(
            TEMPLATE_UNIT_BATCH_SWITCH, ref_id, hypothesis, counter, rule,
            f"单位组合数 {total_combos} 超过上限 {max_combos}（批次过多）",
            evidence={"batches": batches, "combos": total_combos},
        )
    combos = list(itertools.product(unit_map.items(), repeat=len(batches)))

    def _residual(combo: Sequence[tuple[str, float]]) -> dict[str, Any]:
        per_batch = {batch: combo[i] for i, batch in enumerate(batches)}
        sums = {region: 0.0 for region in matched}
        for item in clean:
            factor = per_batch[item["batch"]][1]
            sums[item["region"]] += item["value"] * factor
        rel = [sums[r] / matched[r] - 1.0 for r in matched]
        mean = sum(rel) / len(rel)
        std = math.sqrt(sum((x - mean) ** 2 for x in rel) / len(rel)) if len(rel) > 1 else 0.0
        return {
            "units": {batch: per_batch[batch][0] for batch in batches},
            "median_abs_rel_err": float(statistics.median([abs(x) for x in rel])) if rel else 1.0,
            "cv": float(std / max(abs(mean), 1e-12)),
        }

    table = [_residual(combo) for combo in combos]
    table.sort(key=lambda item: item["median_abs_rel_err"])
    best_mixed = table[0]
    singles = [item for item in table if len(set(item["units"].values())) == 1]
    best_single = min(singles, key=lambda item: item["median_abs_rel_err"]) if singles else None

    refuted: bool | None
    if best_single is None:
        refuted = None
    else:
        refuted = bool(
            best_mixed["median_abs_rel_err"] < 0.02
            and best_single["median_abs_rel_err"]
            > max(10.0 * best_mixed["median_abs_rel_err"], 1e-9)
            and best_mixed["cv"] < 0.15
        )
    return RefutationTask(
        ref_id=ref_id,
        template=TEMPLATE_UNIT_BATCH_SWITCH,
        hypothesis=hypothesis,
        counter_hypothesis=counter,
        decision_rule=rule,
        expected_signature={
            "best_mixed_median_abs_rel_err": "<0.02",
            "best_single_over_mixed": ">10",
            "best_mixed_cv": "<0.15",
        },
        verdict=refuted,
        evidence={
            "batches": batches,
            "regions_matched": sorted(matched),
            "best_mixed": best_mixed,
            "best_single": best_single,
            "residual_top": table[:5],
        },
    )


# ------------------------------------------------------------ 模板 2：.prj 谎报
_CHINA_GK_CANDIDATES: tuple[int, ...] = tuple(range(4491, 4555)) + tuple(range(2327, 2391)) + tuple(range(2401, 2443))


def _parse_epsg(value: int | str | None) -> int | None:
    """归一化 EPSG 写法（``4326`` / ``"EPSG:4326"``）；非法值返回 ``None``。"""
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value if value > 0 else None
    text = str(value).strip().upper()
    if text.startswith("EPSG:"):
        text = text[5:].strip()
    try:
        code = int(text)
    except (TypeError, ValueError):
        return None
    return code if code > 0 else None


def refute_prj_declared_lie(
    xs: Sequence[float],
    ys: Sequence[float],
    *,
    declared_is_geographic: bool,
    control_points: Sequence[Sequence[float]] | None = None,
    declared_epsg: int | str | None = None,
    candidates: Sequence[int] | None = None,
    src_epsg: str = "EPSG:4490",
) -> RefutationTask:
    """A1 类：``.prj`` 声明的坐标系与坐标量级/控制点矛盾（§2.3 模板 2）。

    判据看的是**声明值自身的控制点残差**，不是 EPSG 代码字面相等：

    - 量级矛盾（声明地理却超界/反向）与声明值无关，直接推翻；
    - 声明值残差 ``<50m`` → 声明自洽（``verdict=False``），即使另有 4490 等
      几何等价 CRS 更贴近也不判红（4326/4490 境内差 <1m）；
    - 声明值残差 ``>=50m`` 且存在 ``<50m`` 的反推候选 → 谎报（``verdict=True``）；
    - 声明值残差 ``>=50m`` 但没有任何 ``<50m`` 候选（如 GCJ-02 ~500m 偏移）
      → ``verdict=None``（inconclusive，绝不假绿）；
    - 缺 ``declared_epsg`` / 非法 EPSG / 无控制点 → ``verdict=None``。
    """
    ref_id = "R-PRJ-001"
    hypothesis = "``.prj`` 声明的坐标系是真实的"
    counter = "``.prj`` 是假的（坐标实为投影坐标或另一套 CRS）"
    rule = (
        "量级矛盾优先；控制点：声明值残差 <50m 判自洽；"
        "声明值 >=50m 且存在 <50m 反推候选才判谎报"
    )
    xsv = [v for v in (_num(x) for x in xs) if v is not None]
    ysv = [v for v in (_num(y) for y in ys) if v is not None]
    if not xsv or not ysv:
        return _inconclusive(
            TEMPLATE_PRJ_DECLARED_LIE, ref_id, hypothesis, counter, rule,
            "坐标为空或无法解析",
        )
    xmax, ymax = max(abs(v) for v in xsv), max(abs(v) for v in ysv)
    bbox = [min(xsv), min(ysv), max(xsv), max(ysv)]
    declared_code = _parse_epsg(declared_epsg)

    contradiction = ""
    if declared_is_geographic and (xmax > 180 or ymax > 90):
        contradiction = "声明地理坐标系但坐标超界"
    elif (not declared_is_geographic) and xmax <= 180 and ymax <= 90:
        contradiction = "声明投影坐标系但坐标像经纬度"

    inferred: dict[str, Any] | None = None
    if control_points:
        inferred = _infer_epsg(
            control_points,
            candidates=candidates,
            src_epsg=src_epsg,
            declared_epsg=declared_code,
        )
    inferred_epsg = inferred.get("inferred_epsg") if inferred else None
    best_residual = inferred.get("median_residual_m") if inferred else None
    declared_residual = inferred.get("declared_residual_m") if inferred else None

    if contradiction:
        return RefutationTask(
            ref_id=ref_id,
            template=TEMPLATE_PRJ_DECLARED_LIE,
            hypothesis=hypothesis,
            counter_hypothesis=counter,
            decision_rule=rule,
            expected_signature={
                "declared_is_geographic": declared_is_geographic,
                "declared_epsg": declared_code,
                "coord_bbox": bbox,
            },
            verdict=True,
            evidence={
                "reason": contradiction,
                "coord_bbox": bbox,
                "declared_epsg": declared_code,
                "declared_residual_m": declared_residual,
                "inferred": inferred,
            },
        )

    if inferred is None:
        return _inconclusive(
            TEMPLATE_PRJ_DECLARED_LIE, ref_id, hypothesis, counter, rule,
            "无控制点且量级不矛盾：不得默认采信声明",
            evidence={
                "coord_bbox": bbox,
                "declared_epsg": declared_code,
                "declared_residual_m": None,
            },
        )

    if declared_code is None:
        if best_residual is not None and float(best_residual) < 50.0:
            reason = "缺少 declared_epsg：控制点只能给出候选，不足以推翻声明"
        else:
            reason = "缺少 declared_epsg 且无法稳定反推任何候选 CRS（中位残差 >=50m）"
        return _inconclusive(
            TEMPLATE_PRJ_DECLARED_LIE, ref_id, hypothesis, counter, rule,
            reason,
            evidence={
                "coord_bbox": bbox,
                "declared_epsg": None,
                "declared_residual_m": None,
                "inferred": inferred,
            },
        )

    if declared_residual is None:
        return _inconclusive(
            TEMPLATE_PRJ_DECLARED_LIE, ref_id, hypothesis, counter, rule,
            f"声明 EPSG:{declared_code} 无法评分（非法或 pyproj 不支持）",
            evidence={
                "coord_bbox": bbox,
                "declared_epsg": declared_code,
                "declared_residual_m": None,
                "inferred": inferred,
            },
        )

    evidence = {
        "coord_bbox": bbox,
        "declared_epsg": declared_code,
        "declared_residual_m": declared_residual,
        "inferred": inferred,
    }
    if float(declared_residual) < 50.0:
        return RefutationTask(
            ref_id=ref_id,
            template=TEMPLATE_PRJ_DECLARED_LIE,
            hypothesis=hypothesis,
            counter_hypothesis=counter,
            decision_rule=rule,
            expected_signature={
                "declared_is_geographic": declared_is_geographic,
                "declared_epsg": declared_code,
                "declared_residual_m": "<50",
                "coord_bbox": bbox,
            },
            verdict=False,
            evidence={
                **evidence,
                "reason": (
                    f"声明 EPSG:{declared_code} 控制点残差 "
                    f"{float(declared_residual):.1f}m <50m，声明自洽"
                ),
            },
        )

    if (
        inferred_epsg is not None
        and best_residual is not None
        and float(best_residual) < 50.0
    ):
        return RefutationTask(
            ref_id=ref_id,
            template=TEMPLATE_PRJ_DECLARED_LIE,
            hypothesis=hypothesis,
            counter_hypothesis=counter,
            decision_rule=rule,
            expected_signature={
                "declared_is_geographic": declared_is_geographic,
                "declared_epsg": declared_code,
                "declared_residual_m": ">=50",
                "inferred_epsg": inferred_epsg,
                "coord_bbox": bbox,
            },
            verdict=True,
            evidence={
                **evidence,
                "reason": (
                    f"声明 EPSG:{declared_code} 残差 {float(declared_residual):.1f}m ≥50m，"
                    f"与声明 EPSG:{declared_code} 不符；"
                    f"反推 EPSG:{inferred_epsg} 残差 {float(best_residual):.1f}m <50m"
                ),
            },
        )

    return _inconclusive(
        TEMPLATE_PRJ_DECLARED_LIE, ref_id, hypothesis, counter, rule,
        (
            f"声明 EPSG:{declared_code} 残差 {float(declared_residual):.1f}m ≥50m，"
            "但没有 <50m 的候选可反推（偏移无法归因到具体 CRS）"
        ),
        evidence=evidence,
    )


def _infer_epsg(
    control_points: Sequence[Sequence[float]],
    *,
    candidates: Sequence[int] | None = None,
    src_epsg: str = "EPSG:4490",
    declared_epsg: int | None = None,
) -> dict[str, Any] | None:
    try:
        from pyproj import CRS, Transformer
    except Exception:
        return None
    epsgs: list[int] = []
    for epsg in (
        list(candidates)
        if candidates
        else list(_CHINA_GK_CANDIDATES) + [4326, 4490, 6933, 3857]
    ):
        code = _parse_epsg(epsg)
        if code is not None and code not in epsgs:
            epsgs.append(code)
    # 声明值必须参与评分：显式候选池可能不含它（4326 声明命中 4490 的假红根因）。
    if declared_epsg is not None and int(declared_epsg) not in epsgs:
        epsgs.append(int(declared_epsg))
    scored: list[dict[str, Any]] = []
    for epsg in epsgs:
        try:
            crs = CRS.from_epsg(epsg)
            transformer = Transformer.from_crs(src_epsg, crs, always_xy=True)
            residuals: list[float] = []
            for item in control_points:
                if len(item) < 4:
                    continue
                x, y, lon, lat = (_num(v) for v in item[:4])
                if None in (x, y, lon, lat):
                    continue
                px, py = transformer.transform(lon, lat)
                if not (math.isfinite(px) and math.isfinite(py)):
                    residuals = []
                    break
                if crs.is_geographic:
                    # 地理系输出是「度」：按控制点纬度折算米（与 forensics/china_crs 同源）。
                    dx_m = (px - x) * 111320.0 * max(abs(math.cos(math.radians(lat))), 1e-6)
                    dy_m = (py - y) * 110574.0
                    residuals.append(math.hypot(dx_m, dy_m))
                else:
                    residuals.append(math.hypot(px - x, py - y))
            if not residuals:
                continue
            scored.append(
                {
                    "epsg": int(epsg),
                    "median_residual_m": float(statistics.median(residuals)),
                    "max_residual_m": float(max(residuals)),
                    "n": len(residuals),
                }
            )
        except Exception:
            continue
    if not scored:
        return None
    declared = int(declared_epsg) if declared_epsg is not None else None
    scored.sort(
        key=lambda item: (
            item["median_residual_m"],
            0 if declared is not None and item["epsg"] == declared else 1,
            item["epsg"],
        )
    )
    best = dict(scored[0])
    second = scored[1]["median_residual_m"] if len(scored) > 1 else None
    best["inferred_epsg"] = best["epsg"] if best["median_residual_m"] < 50.0 else None
    best["second_best_median_residual_m"] = second
    best["separation_ok"] = bool(
        second is None or second > 2.0 * max(best["median_residual_m"], 1e-9)
    )
    best["candidates_scored"] = len(scored)
    declared_row = next((item for item in scored if item["epsg"] == declared), None)
    best["declared_epsg"] = declared
    best["declared_residual_m"] = (
        float(declared_row["median_residual_m"]) if declared_row is not None else None
    )
    return best


# ------------------------------------------------------------ 模板 3：重叠通胀
def refute_topology_overlap_inflation(
    *,
    geoms: Iterable[Any] | None = None,
    sum_area: float | None = None,
    union_area: float | None = None,
    threshold: float = 1e-3,
    max_pairs: int = 50,
) -> RefutationTask:
    """面积通胀：``sum(feature.area)`` 不等于图层净面积（§2.3 模板 3）。

    有 ``geoms``（shapely 几何）时精算并集与重叠对；只有两个面积数时走纯数值分支
    （单测/事实已量测的场景）。
    """
    ref_id = "R-TOPO-001"
    hypothesis = "sum(feature.area) 就是图层净面积"
    counter = "面要素之间存在重叠，求和面积被通胀"
    rule = f"(sum_area - union_area) / sum_area > {threshold} → 推翻"

    pairs: list[list[Any]] = []
    overlap_area = 0.0
    if geoms is not None:
        try:
            import shapely
            from shapely.strtree import STRtree
        except Exception as exc:  # pragma: no cover - 环境缺 shapely
            return _inconclusive(
                TEMPLATE_TOPOLOGY_OVERLAP_INFLATION, ref_id, hypothesis, counter, rule,
                f"shapely 不可用：{exc}",
            )
        items = [g for g in geoms if g is not None and not getattr(g, "is_empty", False)]
        if not items:
            return _inconclusive(
                TEMPLATE_TOPOLOGY_OVERLAP_INFLATION, ref_id, hypothesis, counter, rule,
                "没有有效几何",
            )
        sum_area = float(sum(g.area for g in items))
        try:
            union_area = float(shapely.union_all(items).area)
        except Exception:
            from shapely.ops import unary_union

            union_area = float(unary_union(items).area)
        try:
            tree = STRtree(items)
            for i, geom in enumerate(items):
                for j in tree.query(geom, predicate="intersects"):
                    j = int(j)
                    if j <= i:
                        continue
                    inter = geom.intersection(items[j]).area
                    if inter > 0:
                        pairs.append([i, j, float(inter)])
                        overlap_area += float(inter)
        except Exception:
            # 旧版 shapely 没有 predicate 参数：退回 O(n²) 但只在小样本上做。
            if len(items) <= 800:
                for i in range(len(items)):
                    for j in range(i + 1, len(items)):
                        inter = items[i].intersection(items[j]).area
                        if inter > 0:
                            pairs.append([i, j, float(inter)])
                            overlap_area += float(inter)

    total = _num(sum_area)
    net = _num(union_area)
    if total is None or net is None or total <= 0:
        return _inconclusive(
            TEMPLATE_TOPOLOGY_OVERLAP_INFLATION, ref_id, hypothesis, counter, rule,
            "缺少可用的 sum_area / union_area",
        )
    ratio = (total - net) / max(total, 1e-12)
    pairs.sort(key=lambda item: item[2], reverse=True)
    return RefutationTask(
        ref_id=ref_id,
        template=TEMPLATE_TOPOLOGY_OVERLAP_INFLATION,
        hypothesis=hypothesis,
        counter_hypothesis=counter,
        decision_rule=rule,
        expected_signature={"inflation_ratio": f">{threshold}", "overlap_pairs": ">=1"},
        verdict=bool(ratio > threshold),
        evidence={
            "sum_area": total,
            "union_area": net,
            "net_area": net,
            "inflation_ratio": ratio,
            "overlap_area": overlap_area,
            "overlap_pairs": pairs[:max_pairs],
            "overlap_pair_count": len(pairs),
        },
    )


# ------------------------------------------------------------ 模板 4：栅格升尺度
def _close(a: float, b: float, rel: float = 0.10) -> bool:
    return abs(a - b) <= rel * max(abs(a), abs(b), 1e-12)


def refute_raster_upscale_mean_vs_sum(
    src_total: float,
    dst_total: float,
    *,
    cell_area_ratio: float,
    data_nature: str,
    band: tuple[float, float] = (0.5, 1.5),
) -> RefutationTask:
    """升尺度时均值/求和口径混淆（§2.3 模板 4）。

    **前置**：``data_nature`` 必须先由 forensics 判定 ``COUNT`` vs ``DENSITY``；
    判错会让结论反向，所以 UNKNOWN 一律 ``verdict=None``。
    """
    ref_id = "R-RAS-001"
    hypothesis = "升尺度后总量守恒"
    counter = "计数型栅格被均值重采样，每个粗像元只保留 1/cell_area_ratio 的量"
    rule = f"COUNT: ratio∉{band} 且 ratio≈cell_area_ratio 或 1/cell_area_ratio；DENSITY 同式但方向相反"
    src, dst, car = _num(src_total), _num(dst_total), _num(cell_area_ratio)
    nature = str(data_nature or "").strip().upper()
    if src is None or dst is None or car is None or src <= 0 or car <= 0:
        return _inconclusive(
            TEMPLATE_RASTER_UPSCALE_MEAN_VS_SUM, ref_id, hypothesis, counter, rule,
            "缺少 src_total / dst_total / cell_area_ratio",
            evidence={"data_nature": nature},
        )
    ratio = dst / src
    in_band = band[0] <= ratio <= band[1]
    scale_hit = _close(ratio, car) or _close(ratio, 1.0 / car)
    if nature in _COUNT_NATURES:
        verdict: bool | None = bool((not in_band) and scale_hit)
    elif nature in _DENSITY_NATURES:
        # 密度栅格升尺度应保持数值（ratio≈1）；出现像元面积倍率说明口径混了。
        verdict = bool((not in_band) and scale_hit)
    else:
        verdict = None
    return RefutationTask(
        ref_id=ref_id,
        template=TEMPLATE_RASTER_UPSCALE_MEAN_VS_SUM,
        hypothesis=hypothesis,
        counter_hypothesis=counter,
        decision_rule=rule,
        expected_signature={
            "ratio": "≈cell_area_ratio 或 1/cell_area_ratio（COUNT 被均值化）",
            "data_nature": nature,
        },
        verdict=verdict,
        evidence={
            "src_total": src,
            "dst_total": dst,
            "ratio": ratio,
            "cell_area_ratio": car,
            "data_nature": nature,
            "in_band": in_band,
            "scale_hit": scale_hit,
            "reason": "" if verdict is not None else "data_nature 未知：先判 COUNT vs DENSITY",
        },
    )


def raster_total(path: str) -> tuple[float, float]:
    """栅格总量 = Σ(value × 像元面积)，返回 ``(total, cell_area)``。"""
    import numpy as np
    import rasterio

    with rasterio.open(path) as ds:
        array = ds.read(1, masked=True).astype("float64")
        cell = abs(float(ds.transform.a) * float(ds.transform.e))
        return float(np.nansum(array.filled(np.nan)) * cell), cell


def refute_raster_upscale_from_paths(
    src_path: str,
    dst_path: str,
    *,
    data_nature: str,
) -> RefutationTask:
    """读两个栅格文件算总量后调用纯数值判定（FastGeo 脚本入口）。"""
    try:
        src_total, src_cell = raster_total(src_path)
        dst_total, dst_cell = raster_total(dst_path)
    except Exception as exc:
        return _inconclusive(
            TEMPLATE_RASTER_UPSCALE_MEAN_VS_SUM,
            "R-RAS-001",
            "升尺度后总量守恒",
            "计数型栅格被均值重采样",
            "ratio 与像元面积倍率比较",
            f"栅格读取失败：{exc}",
            evidence={"src_path": src_path, "dst_path": dst_path},
        )
    return refute_raster_upscale_mean_vs_sum(
        src_total,
        dst_total,
        cell_area_ratio=(dst_cell / src_cell) if src_cell > 0 else 0.0,
        data_nature=data_nature,
    )


# ------------------------------------------------------------ FastGeo 执行通道
def _script_body(template: str, params: Mapping[str, Any]) -> str:
    params_text = json.dumps(dict(params), ensure_ascii=False)
    if template == TEMPLATE_UNIT_BATCH_SWITCH:
        return (
            "import csv, json\n"
            "from gis_cli.review.refutation import refute_unit_batch_switch\n"
            f"P = json.loads({json.dumps(params_text)})\n"
            "with open(P['csv_path'], encoding=P.get('encoding', 'utf-8'), newline='') as fh:\n"
            "    rows = list(csv.DictReader(fh))\n"
            "task = refute_unit_batch_switch(\n"
            "    rows, P['area_m2'],\n"
            "    region_key=P.get('region_key', 'region'),\n"
            "    batch_key=P.get('batch_key', 'batch'),\n"
            "    value_key=P.get('value_key', 'area'),\n"
            ")\n"
            "set_result(task.to_dict())\n"
        )
    if template == TEMPLATE_PRJ_DECLARED_LIE:
        return (
            "import json\n"
            "from gis_cli.review.refutation import refute_prj_declared_lie\n"
            f"P = json.loads({json.dumps(params_text)})\n"
            "task = refute_prj_declared_lie(\n"
            "    P['xs'], P['ys'],\n"
            "    declared_is_geographic=bool(P['declared_is_geographic']),\n"
            "    control_points=P.get('control_points'),\n"
            "    declared_epsg=P.get('declared_epsg'),\n"
            "    candidates=P.get('candidates'),\n"
            "    src_epsg=P.get('src_epsg', 'EPSG:4490'),\n"
            ")\n"
            "set_result(task.to_dict())\n"
        )
    if template == TEMPLATE_TOPOLOGY_OVERLAP_INFLATION:
        return (
            "import json\n"
            "from gis_cli.review.refutation import (\n"
            "    RefutationTask,\n"
            "    TEMPLATE_TOPOLOGY_OVERLAP_INFLATION,\n"
            "    refute_topology_overlap_inflation,\n"
            ")\n"
            f"P = json.loads({json.dumps(params_text)})\n"
            "if 'sum_area' in P and 'union_area' in P:\n"
            "    task = refute_topology_overlap_inflation(\n"
            "        sum_area=float(P['sum_area']), union_area=float(P['union_area']),\n"
            "        threshold=float(P.get('threshold', 1e-3)),\n"
            "    )\n"
            "else:\n"
            "    import geopandas as gpd\n"
            "    gdf = gpd.read_file(P['path'])\n"
            "    geoms = [g for g in gdf.geometry if g is not None and not getattr(g, 'is_empty', False)]\n"
            "    poly_geoms = [g for g in geoms if getattr(g, 'geom_type', '') in ('Polygon', 'MultiPolygon')]\n"
            "    thr = float(P.get('threshold', 1e-3))\n"
            "    if P.get('skip_non_polygon') and geoms and not poly_geoms:\n"
            "        task = RefutationTask(\n"
            "            ref_id='R-TOPO-001',\n"
            "            template=TEMPLATE_TOPOLOGY_OVERLAP_INFLATION,\n"
            "            hypothesis='sum(feature.area) 就是图层净面积',\n"
            "            counter_hypothesis='面要素之间存在重叠，求和面积被通胀',\n"
            "            decision_rule=f'(sum_area - union_area) / sum_area > {thr} → 推翻',\n"
            "            verdict=False,\n"
            "            evidence={\n"
            "                'reason': '输出图层非面要素，不适用面重叠通胀反证',\n"
            "                'geom_types': sorted({str(getattr(g, 'geom_type', '')) for g in geoms}),\n"
            "            },\n"
            "        )\n"
            "    else:\n"
            "        task = refute_topology_overlap_inflation(\n"
            "            geoms=poly_geoms if P.get('skip_non_polygon') else geoms,\n"
            "            threshold=thr,\n"
            "        )\n"
            "set_result(task.to_dict())\n"
        )
    if template == TEMPLATE_RASTER_UPSCALE_MEAN_VS_SUM:
        return (
            "import json\n"
            "from gis_cli.review.refutation import refute_raster_upscale_from_paths\n"
            f"P = json.loads({json.dumps(params_text)})\n"
            "task = refute_raster_upscale_from_paths(\n"
            "    P['src_path'], P['dst_path'], data_nature=P.get('data_nature', 'UNKNOWN'),\n"
            ")\n"
            "set_result(task.to_dict())\n"
        )
    raise ValueError(f"unknown refutation template: {template}")


def build_script(template: str, params: Mapping[str, Any]) -> str:
    """生成自包含脚本（FastGeoRunner 里 ``set_result`` 回传 ``RefutationTask``）。"""
    if template not in TEMPLATE_IDS:
        raise ValueError(f"unknown refutation template: {template}")
    return _script_body(template, params)


def run_in_runner(runner: Any, template: str, params: Mapping[str, Any], *, timeout: float = 60.0) -> dict[str, Any]:
    """在 ``FastGeoRunner``（或任何 ``run(code, timeout=...)`` 通道）里执行模板。

    任何执行/解析失败都返回 ``verdict=None``（inconclusive），绝不静默当通过。
    """
    script = build_script(template, params)
    try:
        result = runner.run(script, timeout=timeout)
    except Exception as exc:  # pragma: no cover - runner 自身异常
        return _inconclusive(template, template, "", "", "", f"runner 异常：{exc}", script=script).to_dict()
    if not getattr(result, "ok", False):
        error = getattr(result, "error", None) or {}
        return _inconclusive(
            template, template, "", "", "",
            f"执行失败：{error.get('type') or 'unknown'} {error.get('message') or ''}".strip(),
            script=script,
        ).to_dict()
    payload = getattr(result, "result", None)
    if not isinstance(payload, Mapping):
        return _inconclusive(template, template, "", "", "", "脚本未返回结构化结果", script=script).to_dict()
    out = dict(payload)
    out["script"] = script
    if out.get("verdict") is not None and not isinstance(out.get("verdict"), bool):
        out["verdict"] = None
    return out


def template_catalog() -> list[dict[str, str]]:
    """四类模板的机读清单（注入 Critic Prompt / 报告用）。"""
    return [
        {
            "template": TEMPLATE_UNIT_BATCH_SWITCH,
            "hypothesis": "所有批次面积单位相同",
            "counter_hypothesis": "不同批次使用不同单位",
        },
        {
            "template": TEMPLATE_PRJ_DECLARED_LIE,
            "hypothesis": ".prj 声明的坐标系是真实的",
            "counter_hypothesis": ".prj 是假的（坐标实为投影坐标或另一套 CRS）",
        },
        {
            "template": TEMPLATE_TOPOLOGY_OVERLAP_INFLATION,
            "hypothesis": "sum(feature.area) 就是图层净面积",
            "counter_hypothesis": "面要素重叠导致求和面积通胀",
        },
        {
            "template": TEMPLATE_RASTER_UPSCALE_MEAN_VS_SUM,
            "hypothesis": "升尺度后总量守恒",
            "counter_hypothesis": "计数栅格被均值重采样导致量级丢失",
        },
    ]


# ------------------------------------------------------------ 工作区事实适配器
#: forensics 语义 → 反证模板的 ``data_nature`` 词表。离散整型（分类/掩膜）按计数
#: 口径核对总量守恒；连续场按密度口径核对数值量级不因重采样被乘除面积倍率。
#: UNKNOWN 一律不自动归并（证据不足 → 不生成任务，避免把未知当通过）。
_FORENSICS_NATURE_TO_REFUTATION: dict[str, str] = {
    "CATEGORICAL": "COUNT",
    "BINARY_MASK": "COUNT",
    "COUNT": "COUNT",
    "COUNTS": "COUNT",
    "CONTINUOUS": "DENSITY",
    "DENSITY": "DENSITY",
}


def _fact_get(obj: Any, key: str, default: Any = None) -> Any:
    if obj is None:
        return default
    if isinstance(obj, Mapping):
        return obj.get(key, default)
    return getattr(obj, key, default)


def _load_forensics_for_tasks(ws: Path, forensics: Any) -> Any:
    if forensics is not None:
        return forensics
    try:
        from ..forensics.profiler import load_forensics_report

        return load_forensics_report(ws)
    except Exception:
        return None


def _load_provenance_for_tasks(ws: Path, provenance: Any) -> Any:
    if provenance is not None:
        return provenance
    try:
        from ..runtime.provenance import ProvenanceSnapshot

        return ProvenanceSnapshot.load(ws / ".gis_agent" / "provenance.json")
    except Exception:
        return None


def _iter_forensics_datasets(forensics: Any) -> list[tuple[str, Any]]:
    datasets = _fact_get(forensics, "datasets", None)
    out: list[tuple[str, Any]] = []
    if isinstance(datasets, Mapping):
        for key, ds in datasets.items():
            if ds is not None:
                out.append((str(key), ds))
    elif isinstance(datasets, (list, tuple)):
        for ds in datasets:
            if ds is not None:
                out.append((str(_fact_get(ds, "path", "") or ""), ds))
    return out


def _find_region_column(csv_path: Path, area_truth: Mapping[str, Any]) -> str | None:
    """在 CSV 表头里找与真实面积字典键匹配的区域列（只用真实数据，不猜列名）。"""
    import csv

    keys = {str(k) for k in area_truth}
    if not keys:
        return None
    best_col = ""
    best_hits = 0
    try:
        with csv_path.open("r", encoding="utf-8-sig", newline="") as fh:
            reader = csv.DictReader(fh)
            rows = list(itertools.islice(reader, 200))
            fields = list(reader.fieldnames or [])
    except Exception:
        return None
    for col in fields:
        hits = len({str(row.get(col) or "") for row in rows} & keys)
        if hits > best_hits:
            best_col, best_hits = col, hits
    return best_col if best_hits > 0 else None


#: 产出矢量面层扫描扩展名及允许合法重叠的专题文件名线索（不含 union，union 产出应无重叠）。
_VECTOR_OUTPUT_EXTS: frozenset[str] = frozenset({".gpkg", ".shp", ".geojson", ".fgb"})
_OVERLAP_SKIP_OUTPUT_HINTS: tuple[str, ...] = (
    "buf", "buffer", "overlay", "intersect", "voronoi", "catchment", "service",
)


def _is_input_dataset_path(rel: str, ws: Path) -> bool:
    """判断 forensics 数据集路径是否指向只读输入目录（``input/``）。"""
    norm = str(rel or "").replace("\\", "/").strip()
    if not norm:
        return False
    if norm.startswith("./"):
        norm = norm[2:]
    if norm.startswith("input/") or norm == "input":
        return True
    try:
        p = Path(rel)
        if not p.is_absolute():
            p = ws / p
        p.resolve().relative_to((ws / "input").resolve())
        return True
    except Exception:
        return False


def _iter_output_vector_files(ws: Path) -> list[Path]:
    """扫描工作区 ``output/`` 下的矢量产出（跳过临时目录、.gdb 内部及父级 TTC ``path_*`` 目录）。"""
    out_dir = ws / "output"
    if not out_dir.is_dir():
        return []
    found: list[Path] = []
    for p in sorted(out_dir.rglob("*")):
        if not p.is_file():
            continue
        try:
            rel = p.relative_to(out_dir)
        except ValueError:
            continue
        parts = rel.parts
        if any(part.startswith("_") or part.lower().endswith(".gdb") for part in parts):
            continue
        if len(parts) >= 2 and parts[0].startswith("path_"):
            continue
        if p.suffix.lower() not in _VECTOR_OUTPUT_EXTS:
            continue
        if any(tok in p.stem.lower() for tok in _OVERLAP_SKIP_OUTPUT_HINTS):
            continue
        found.append(p.resolve())
    return found


def collect_refutation_tasks(
    workspace: str | Path,
    *,
    forensics: Any | None = None,
    provenance: Any | None = None,
) -> list[dict[str, Any]]:
    """从工作区真实量测事实收集可执行的反证任务（不针对任务名/题面硬编码）。

    只生成**证据充分**的任务：模板参数全部来自 forensics 报告 / provenance 血缘 /
    真实落盘文件；证据不足的模板不生成任务（不会被当成"已通过"写进结果）。
    返回元素 ``{template, params, target, reason[, advisory_only]}``，可直接交给
    ``FastGeoRunner.refute(template, params, timeout=60.0)``。
    """
    ws = Path(workspace)
    report = _load_forensics_for_tasks(ws, forensics)
    prov = _load_provenance_for_tasks(ws, provenance)
    tasks: list[dict[str, Any]] = []
    seen: set[tuple[str, str]] = set()

    def _add(
        template: str,
        params: dict[str, Any],
        *,
        target: str,
        reason: str,
        advisory_only: bool = False,
    ) -> None:
        try:
            key = (template, json.dumps(params, sort_keys=True, ensure_ascii=False, default=str))
        except Exception:
            key = (template, repr(sorted(params.items())))
        if key in seen:
            return
        seen.add(key)
        entry: dict[str, Any] = {
            "template": template,
            "params": params,
            "target": target,
            "reason": reason,
        }
        if advisory_only:
            entry["advisory_only"] = True
        tasks.append(entry)

    def _resolve(raw: Any) -> Path | None:
        text = str(raw or "").strip()
        if not text:
            return None
        p = Path(text)
        if not p.is_absolute():
            p = ws / p
        try:
            p = p.resolve()
        except Exception:
            pass
        return p if p.is_file() else None

    from ..forensics.china_crs import is_wkid_geographic

    raster_inputs: dict[Path, str] = {}
    table_datasets: list[tuple[str, Any]] = []

    for key, ds in _iter_forensics_datasets(report):
        rel = str(_fact_get(ds, "path", "") or key or "")
        kind = str(_fact_get(ds, "kind", "") or "")

        # 1) .prj 谎报：forensics 判为可疑/矛盾才取证（CONSISTENT 已有实测结论）
        crs = _fact_get(ds, "crs")
        if crs is not None:
            declared_code = _parse_epsg(_fact_get(crs, "declared_wkid"))
            declared_name = str(_fact_get(crs, "declared_name", "") or "")
            bbox = _fact_get(crs, "coord_bbox")
            crs_verdict = str(_fact_get(crs, "crs_verdict", "") or "")
            inferred = _parse_epsg(_fact_get(crs, "inferred_wkid"))
            if declared_code is not None and isinstance(bbox, (list, tuple)) and len(bbox) >= 4:
                is_geo = is_wkid_geographic(declared_code, declared_name)
                suspicious = (
                    crs_verdict != "CONSISTENT"
                    or bool(_fact_get(crs, "datum_shift_suspect", False))
                    or (inferred is not None and inferred != declared_code)
                )
                if is_geo is not None and suspicious:
                    try:
                        xs = [float(bbox[0]), float(bbox[2])]
                        ys = [float(bbox[1]), float(bbox[3])]
                    except (TypeError, ValueError):
                        xs = []
                        ys = []
                    if xs and ys:
                        _add(
                            TEMPLATE_PRJ_DECLARED_LIE,
                            {"xs": xs, "ys": ys, "declared_is_geographic": bool(is_geo),
                             "declared_epsg": int(declared_code)},
                            target=rel, reason=f"forensics crs_verdict={crs_verdict or 'UNKNOWN'}",
                        )

        # 2) 重叠通胀：输入面层只读且 T0_OVERLAP 本身要求对重叠输入做去重；
        #    若 output/ 已存在矢量产出则改为核验产出面层是否已去重（blocking）；
        #    若无矢量产出则仅对只读输入留证 advisory_only，避免永远 blocking 死锁。
        topo = _fact_get(ds, "topology")
        if topo is not None and not bool(_fact_get(topo, "truncated", False)):
            overlap_pairs = int(_fact_get(topo, "overlap_pair_count", 0) or 0)
            overlap_ratio = _num(_fact_get(topo, "overlap_ratio")) or 0.0
            if overlap_pairs > 0 or overlap_ratio >= 1e-3:
                is_input = _is_input_dataset_path(rel, ws)
                src_resolved = _resolve(rel)
                out_vectors = (
                    [
                        p for p in _iter_output_vector_files(ws)
                        if src_resolved is None or p != src_resolved
                    ]
                    if is_input
                    else []
                )
                if is_input and out_vectors:
                    for out_vec in out_vectors[:4]:
                        try:
                            out_rel = out_vec.relative_to(ws.resolve()).as_posix()
                        except Exception:
                            out_rel = out_vec.name
                        _add(
                            TEMPLATE_TOPOLOGY_OVERLAP_INFLATION,
                            {
                                "path": str(out_vec),
                                "threshold": 1e-3,
                                "skip_non_polygon": True,
                            },
                            target=out_rel,
                            reason=(
                                f"输入面层 {rel} 存在重叠"
                                f"（overlap_pair_count={overlap_pairs} ratio={overlap_ratio}），"
                                f"核验产出面层 {out_rel} 是否已去重"
                            ),
                            advisory_only=False,
                        )
                else:
                    sum_a = _num(_fact_get(topo, "sum_feature_area_m2"))
                    net_a = _num(_fact_get(topo, "unioned_net_area_m2"))
                    params: dict[str, Any] = {"threshold": 1e-3}
                    if sum_a is not None and net_a is not None and sum_a > 0:
                        params.update({"sum_area": sum_a, "union_area": net_a})
                    else:
                        if src_resolved is None:
                            params = {}
                        else:
                            params["path"] = str(src_resolved)
                    if params:
                        _add(
                            TEMPLATE_TOPOLOGY_OVERLAP_INFLATION,
                            params,
                            target=rel,
                            reason=(
                                f"只读输入面层存在重叠（overlap_pair_count={overlap_pairs} ratio={overlap_ratio}），"
                                "无矢量产出可核验，仅作 advisory 提醒核对净面积口径"
                                if is_input
                                else f"topology overlap_pair_count={overlap_pairs} ratio={overlap_ratio}"
                            ),
                            advisory_only=is_input,
                        )

        # 3) 栅格升尺度：收集输入栅格及其实测语义
        raster = _fact_get(ds, "raster")
        if raster is not None:
            raw_nature = str(_fact_get(raster, "data_nature", "") or "").strip().upper()
            mapped = _FORENSICS_NATURE_TO_REFUTATION.get(raw_nature)
            file_path = _resolve(rel)
            if mapped and file_path is not None:
                raster_inputs[file_path] = mapped
        if kind == "table":
            table_datasets.append((rel, ds))

    # 栅格配对：优先 provenance 里记录的真实 src→dst 血缘，其次唯一输入×输出栅格
    pairs: list[tuple[Path, Path, str]] = []
    events = _fact_get(prov, "events", []) or []
    try:
        iter_events = list(events)
    except TypeError:
        iter_events = []
    for ev in iter_events:
        ops: list[Any] = []
        ops.extend(list(_fact_get(ev, "resampling_ops", []) or []))
        for pop in list(_fact_get(ev, "primitive_ops", []) or []):
            ops.extend(list(_fact_get(pop, "provenance_ops", []) or []))
        for op in ops:
            src = _resolve(_fact_get(op, "src_path") or _fact_get(op, "path"))
            dst = _resolve(_fact_get(op, "dst_path") or _fact_get(op, "out_path"))
            if src is None or dst is None or src == dst:
                continue
            if src.suffix.lower() not in {".tif", ".tiff"} or dst.suffix.lower() not in {".tif", ".tiff"}:
                continue
            nature = raster_inputs.get(src)
            if nature:
                pairs.append((src, dst, nature))
    if not pairs and len(raster_inputs) == 1:
        src, nature = next(iter(raster_inputs.items()))
        out_dir = ws / "output"
        if out_dir.is_dir():
            outs = sorted(
                p.resolve()
                for p in out_dir.rglob("*")
                if p.is_file() and p.suffix.lower() in {".tif", ".tiff"}
            )
            for dst in outs[:4]:
                if dst != src:
                    pairs.append((src, dst, nature))
    for src, dst, nature in pairs:
        try:
            s_rel = src.relative_to(ws.resolve()).as_posix()
        except Exception:
            s_rel = src.name
        try:
            d_rel = dst.relative_to(ws.resolve()).as_posix()
        except Exception:
            d_rel = dst.name
        _add(
            TEMPLATE_RASTER_UPSCALE_MEAN_VS_SUM,
            {"src_path": str(src), "dst_path": str(dst), "data_nature": nature},
            target=f"{s_rel}->{d_rel}", reason=f"栅格升尺度配对（data_nature={nature}）",
        )

    # 4) 单位批次切换：表格量级断层 + provenance 真面积字典才可取证
    area_truth: Mapping[str, Any] | None = None
    if prov is not None:
        try:
            merged = (
                prov.merged_domain_facts()
                if hasattr(prov, "merged_domain_facts")
                else _fact_get(prov, "domain_facts", {})
            )
        except Exception:
            merged = {}
        if isinstance(merged, Mapping):
            for name in ("region_area_m2", "area_m2"):
                candidate = merged.get(name)
                if isinstance(candidate, Mapping) and candidate:
                    area_truth = candidate
                    break
    if area_truth:
        for rel, ds in table_datasets:
            jumps = list(_fact_get(_fact_get(ds, "table"), "batch_scale_jumps", []) or [])
            if not jumps:
                continue
            csv_path = _resolve(rel)
            if csv_path is None or csv_path.suffix.lower() != ".csv":
                continue
            jump = jumps[0] if isinstance(jumps[0], Mapping) else {}
            batch_key = str(jump.get("group_col") or "")
            value_key = str(jump.get("val_col") or "")
            region_key = _find_region_column(csv_path, area_truth)
            if not (batch_key and value_key and region_key):
                continue
            truth = {
                str(k): float(v)
                for k, v in area_truth.items()
                if _num(v) is not None
            }
            if not truth:
                continue
            _add(
                TEMPLATE_UNIT_BATCH_SWITCH,
                {"csv_path": str(csv_path), "area_m2": truth, "region_key": region_key,
                 "batch_key": batch_key, "value_key": value_key},
                target=rel, reason=f"表格量级断层 {batch_key}/{value_key} + provenance 真面积",
            )

    return tasks


__all__ = [
    "RefutationTask",
    "TEMPLATE_IDS",
    "TEMPLATE_PRJ_DECLARED_LIE",
    "TEMPLATE_RASTER_UPSCALE_MEAN_VS_SUM",
    "TEMPLATE_TOPOLOGY_OVERLAP_INFLATION",
    "TEMPLATE_UNIT_BATCH_SWITCH",
    "build_script",
    "collect_refutation_tasks",
    "raster_total",
    "refute_prj_declared_lie",
    "refute_raster_upscale_from_paths",
    "refute_raster_upscale_mean_vs_sum",
    "refute_topology_overlap_inflation",
    "refute_unit_batch_switch",
    "run_in_runner",
    "template_catalog",
]
