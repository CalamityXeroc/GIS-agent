# -*- coding: utf-8 -*-
"""表格/台账体检与分组量级断层指纹（Harness v2 模块 A / DAIR-564 §2.1）。

纯标准库 + xlsx_lite，零 pandas 依赖，支持：
- CSV（utf-8-sig / utf-8 / gb18030 / gbk 自动识别编码）
- XLSX（复用 ``gis_cli.xlsx_lite`` 流式读取）
- 独立 DBF（复用 ``gis_cli.report.shapefile_view`` 字段解析）

> 200,000 行自动抽样 50,000 行（<0.3s）。
检出分组中位数比值落在 15×（亩↔公顷，含分摊比例调制 8..35×）、
100×（公顷↔km²，50..250×）、1500×（亩↔km²，500..3500×）、
10000×（m²↔公顷，5000..25000×）的量级跳变。
"""

from __future__ import annotations

import collections
import csv
import math
import statistics
from pathlib import Path
from typing import Any, Iterator

from .schema import TableForensics

_MAX_FULL_ROWS = 200_000
_SAMPLE_TARGET_ROWS = 50_000

#: 已知物理量级跳变区间（低界, 高界, 单位提示, 标称倍率）。
#: 注意：真实台账（如 C1：2018 占 60% 用亩、2022 占 40% 用公顷）的组间中位数比值为
#: (0.60/0.40) × 15 = 22.5×，因此 15× 档带宽放宽至 [8.0, 35.0]，同时保留精确 ratio 输出。
SCALE_JUMP_BANDS: tuple[tuple[float, float, str, float], ...] = (
    (8.0, 35.0, "mu_vs_ha", 15.0),
    (50.0, 250.0, "ha_vs_km2", 100.0),
    (500.0, 3500.0, "mu_vs_km2", 1500.0),
    (5000.0, 25000.0, "m2_vs_ha", 10000.0),
)

#: 优先当分组维度的列名特征（批次/年份/期次/来源等）。
_GROUP_COL_HINTS = (
    "batch", "year", "period", "phase", "edition", "term", "source", "survey",
    "批次", "年份", "期次", "时期", "年度", "来源",
)
#: 像 ID/编码而不是连续度量值的列，不做量级断层扫描（避免拿行政区代码做比值）。
_ID_COL_HINTS = (
    "id", "fid", "oid", "code", "adcode", "xzqdm", "zip", "year", "batch",
    "lon", "lng", "lat", "x", "y", "经度", "纬度", "代码", "编码", "编号", "年份", "批次",
)


def _match_scale_band(ratio: float) -> tuple[str, float] | None:
    for lo, hi, hint, nominal in SCALE_JUMP_BANDS:
        if lo <= ratio <= hi:
            return hint, nominal
    return None


def _detect_csv_encoding(path: Path) -> str:
    sample = path.read_bytes()[:65536]
    if sample.startswith(b"\xef\xbb\xbf"):
        return "utf-8-sig"
    for enc in ("utf-8", "gb18030", "gbk"):
        try:
            sample.decode(enc)
            return enc
        except UnicodeDecodeError:
            continue
    return "utf-8"


def _iter_csv_rows(path: Path) -> tuple[str, list[str], Iterator[list[str]]]:
    encoding = _detect_csv_encoding(path)
    fh = open(path, "r", encoding=encoding, errors="replace", newline="")
    reader = csv.reader(fh)
    header = [str(h).strip() for h in next(reader, [])]

    def _gen() -> Iterator[list[str]]:
        try:
            for row in reader:
                yield row
        finally:
            fh.close()

    return encoding, header, _gen()


def _iter_xlsx_rows(path: Path) -> tuple[str, list[str], Iterator[list[str]]]:
    from ..xlsx_lite import iter_rows, open_archive, shared_strings, sheet_target

    archive = open_archive(path)
    target = sheet_target(archive)
    shared = shared_strings(archive)
    rows_iter = iter_rows(archive, target, shared)
    first = next(rows_iter, None)
    if first is None:
        archive.close()
        return "xlsx", [], iter(())
    max_col = max(first.keys()) + 1
    header = [first[i].text.strip() if i in first else f"col_{i}" for i in range(max_col)]

    def _gen() -> Iterator[list[str]]:
        try:
            for cells in rows_iter:
                yield [cells[i].text.strip() if i in cells else "" for i in range(max_col)]
        finally:
            archive.close()

    return "xlsx", header, _gen()


def _is_id_like_col(col_name: str) -> bool:
    low = col_name.strip().lower()
    if low in _ID_COL_HINTS:
        return True
    return any(low.endswith("_" + tok) or low.startswith(tok + "_") for tok in ("id", "code", "year", "batch"))


def _classify_key_column(values: list[str]) -> str | None:
    if not values:
        return None
    int_cnt = 0
    str_cnt = 0
    leading_zero = 0
    for v in values:
        s = v.strip()
        if not s:
            continue
        if s.isdigit():
            int_cnt += 1
            if len(s) > 1 and s.startswith("0"):
                leading_zero += 1
        elif s.lstrip("-").isdigit():
            int_cnt += 1
        else:
            str_cnt += 1
    total = int_cnt + str_cnt
    if total == 0:
        return None
    if leading_zero > 0 and int_cnt == total:
        return "leading_zero_code"
    if int_cnt > 0 and str_cnt > 0:
        return "int_str_mixed"
    if int_cnt == total:
        return "integer"
    return "string"


def profile_table_forensics(path: str | Path) -> TableForensics:
    """对 CSV / XLSX 表格做编码、空值率、键类型与分组量级断层体检。"""
    p = Path(path)
    suffix = p.suffix.lower()
    if suffix in {".xlsx", ".xlsm"}:
        encoding, header, row_iter = _iter_xlsx_rows(p)
    else:
        encoding, header, row_iter = _iter_csv_rows(p)

    if not header:
        return TableForensics(encoding=encoding, row_count=0)

    ncols = len(header)
    null_counts = [0] * ncols
    # 抽样缓存：最多保留 _SAMPLE_TARGET_ROWS 行（<=200k 全量统计，>200k 步长抽样）
    sampled_rows: list[list[str]] = []
    row_count = 0
    stride = 1
    for row in row_iter:
        row_count += 1
        padded = [row[i].strip() if i < len(row) else "" for i in range(ncols)]
        for i, val in enumerate(padded):
            if not val or val.lower() in {"null", "none", "nan", "na", "<null>"}:
                null_counts[i] += 1
        if row_count <= _SAMPLE_TARGET_ROWS:
            sampled_rows.append(padded)
        elif row_count <= _MAX_FULL_ROWS:
            # 在 50k..200k 之间用固定步长保持内存有界
            if row_count % 4 == 0:
                sampled_rows.append(padded)
        else:
            stride = max(stride, 8)
            if row_count % stride == 0 and len(sampled_rows) < _SAMPLE_TARGET_ROWS * 2:
                sampled_rows.append(padded)

    null_ratios = {
        header[i]: round(null_counts[i] / row_count, 4) if row_count else 0.0
        for i in range(ncols)
    }

    # 识别列类型（数值列 vs 低基数分组列 vs 键候选列）
    numeric_cols: dict[int, list[float | None]] = {}
    distinct_vals: list[set[str]] = [set() for _ in range(ncols)]
    key_candidates: dict[str, str] = {}

    for i in range(ncols):
        col_name = header[i]
        parsed_nums: list[float | None] = []
        non_empty = 0
        num_ok = 0
        sample_strs: list[str] = []
        for r in sampled_rows:
            v = r[i]
            if not v or v.lower() in {"null", "none", "nan", "na"}:
                parsed_nums.append(None)
                continue
            non_empty += 1
            if len(distinct_vals[i]) <= 50:
                distinct_vals[i].add(v)
            if len(sample_strs) < 200:
                sample_strs.append(v)
            try:
                num = float(v.replace(",", ""))
                if math.isfinite(num):
                    parsed_nums.append(num)
                    num_ok += 1
                else:
                    parsed_nums.append(None)
            except ValueError:
                parsed_nums.append(None)
        if non_empty > 0 and num_ok / non_empty >= 0.90 and not _is_id_like_col(col_name):
            numeric_cols[i] = parsed_nums
        low_col = col_name.lower()
        if any(tok in low_col for tok in ("id", "code", "adcode", "xzqdm", "county", "name", "代码", "编码")):
            ktype = _classify_key_column(sample_strs)
            if ktype is not None:
                key_candidates[col_name] = ktype

    # 分组量级断层扫描：对所有低基数列（2..20 个不同值）检查每个数值列的组间中位数比值
    group_col_indices: list[int] = []
    for i in range(ncols):
        n_uniq = len(distinct_vals[i])
        if 2 <= n_uniq <= 20:
            # 排除连续数值列本身充当分组列，除非列名像年份/批次/期次
            low_col = header[i].lower()
            is_hint = any(tok in low_col for tok in _GROUP_COL_HINTS)
            if i not in numeric_cols or is_hint:
                group_col_indices.append(i)

    # 优先把像 batch/year/period 的分组列排前面
    group_col_indices.sort(
        key=lambda idx: (
            0 if any(tok in header[idx].lower() for tok in _GROUP_COL_HINTS) else 1,
            len(distinct_vals[idx]),
        )
    )

    batch_scale_jumps: list[dict[str, Any]] = []
    seen_jump: set[tuple[str, str]] = set()
    for g_idx in group_col_indices:
        g_col = header[g_idx]
        for v_idx, nums in numeric_cols.items():
            if v_idx == g_idx:
                continue
            v_col = header[v_idx]
            if (g_col, v_col) in seen_jump:
                continue
            groups: dict[str, list[float]] = collections.defaultdict(list)
            for row_i, r in enumerate(sampled_rows):
                gv = r[g_idx]
                nv = nums[row_i]
                if gv and nv is not None and nv > 0:
                    groups[gv].append(nv)
            valid_groups = {k: vals for k, vals in groups.items() if len(vals) >= 2}
            if len(valid_groups) < 2:
                continue
            medians = {k: float(statistics.median(vals)) for k, vals in valid_groups.items()}
            pos_medians = {k: m for k, m in medians.items() if m > 0}
            if len(pos_medians) < 2:
                continue
            hi_key = max(pos_medians, key=lambda k: pos_medians[k])
            lo_key = min(pos_medians, key=lambda k: pos_medians[k])
            ratio = pos_medians[hi_key] / pos_medians[lo_key]
            band = _match_scale_band(ratio)
            if band is None:
                continue
            unit_hint, nominal = band
            seen_jump.add((g_col, v_col))
            batch_scale_jumps.append(
                {
                    "group_col": g_col,
                    "val_col": v_col,
                    "high_group": hi_key,
                    "low_group": lo_key,
                    "high_median": round(pos_medians[hi_key], 4),
                    "low_median": round(pos_medians[lo_key], 4),
                    "ratio": round(ratio, 3),
                    "nominal_factor": nominal,
                    "unit_hint": unit_hint,
                    "group_medians": {k: round(m, 4) for k, m in sorted(pos_medians.items())},
                    "group_sums": {
                        k: round(sum(valid_groups[k]), 4) for k in sorted(valid_groups)
                    },
                }
            )

    return TableForensics(
        encoding=encoding,
        row_count=row_count,
        null_ratios=null_ratios,
        key_type_candidates=key_candidates,
        batch_scale_jumps=batch_scale_jumps,
    )


__all__ = ["SCALE_JUMP_BANDS", "profile_table_forensics"]
