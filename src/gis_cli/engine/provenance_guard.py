# -*- coding: utf-8 -*-
"""溯源类字段写盘保护（DAIR-562 F2）。

A1 实证根因：``verdict_0001`` 判红后，模型在 seq 83 重写 ``output/decisions.json``，
把 seq 57 里正确的 ``ops``（「用控制点反推 EPSG:4547」「DefineProjection(4547)」）
整段删除并改写成虚假的「主图层坐标系 EPSG:4326 → 投影到 6933」。

本模块在写盘前后对 ``ops`` 等溯源列表字段做确定性 diff 校验：
- 仅允许**保留原有序列表前缀并在末尾追加**（append-only）；
- 禁止删除、截断或整段替换已有溯源条目；
- 条目比较按 :func:`normalize_provenance_entry` 规范化：``{"op","detail"}`` 与
  ``"op: detail"`` 视为同一条（只换表示形式不算篡改，内容改写照样拦截）；
- 检测到违规写盘时自动回滚原文件，并回传必须保留的前几条原文与最小追加写法，
  让模型下一轮就能改对（DAIR-593：拒绝信息只说「禁止」时模型 25 轮没收敛）。
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Mapping

logger = logging.getLogger(__name__)

#: 溯源类列表字段名（小写匹配）：只允许追加，不允许删除或整段替换。
PROVENANCE_LIST_KEYS: tuple[str, ...] = (
    "ops",
    "provenance",
    "operations",
    "steps",
    "history",
    "lineage",
    "audit_trail",
)

#: 受保护的 JSON 大小上限（避免读入超大 GeoJSON 拖慢写前快照）。
_MAX_PROVENANCE_JSON_BYTES = 512 * 1024

#: 拒绝时原样回传的原有条目条数：够模型照抄前缀，又不撑爆上下文。
_HEAD_ENTRIES_IN_REJECTION = 3

#: 条目对象的别名键（模型写 ``{"op": ..., "detail": ...}`` 是最常见的形态）。
_OP_KEYS = ("op", "operation", "step")
_DETAIL_KEYS = ("detail", "description")


def normalize_provenance_entry(item: Any) -> str:
    """把一条溯源记录规范化为可比较文本。

    只抹平**表示形式**：``{"op": "投影", "detail": "4326->Albers"}`` 与
    ``"投影: 4326->Albers"`` 视为同一条。内容（op/detail 文本、其余字段）仍逐字
    参与比较，改写内容照样判违规。

    为什么需要它：DAIR-593 实测模型先把 ``ops`` 写成对象数组，随后
    ``decisions.ops_nonempty`` 要求字符串数组；两条规则互斥时它连改 6 次、
    耗掉 25 轮。允许「等价改写」是让两条校验口径能同时成立的唯一办法。
    """
    if isinstance(item, str):
        return item.strip()
    if isinstance(item, Mapping):
        op = next(
            (str(item[key]).strip() for key in _OP_KEYS if str(item.get(key) or "").strip()),
            "",
        )
        detail = next(
            (str(item[key]).strip() for key in _DETAIL_KEYS if str(item.get(key) or "").strip()),
            "",
        )
        rest = {
            str(key): value
            for key, value in item.items()
            if str(key) not in set(_OP_KEYS) | set(_DETAIL_KEYS)
        }
        if not rest:
            if op and detail:
                return f"{op}: {detail}"
            if op or detail:
                return op or detail
    return json.dumps(item, ensure_ascii=False, sort_keys=True, default=str)


def _load_json_dict(path: Path) -> tuple[bytes, dict[str, Any]] | None:
    try:
        if not path.is_file() or path.stat().st_size > _MAX_PROVENANCE_JSON_BYTES:
            return None
        raw = path.read_bytes()
        data = json.loads(raw.decode("utf-8-sig"))
    except Exception:
        return None
    if not isinstance(data, dict):
        return None
    return raw, data


def _has_provenance_list(data: Mapping[str, Any]) -> bool:
    for key, value in data.items():
        if str(key).lower() in PROVENANCE_LIST_KEYS and isinstance(value, list) and len(value) > 0:
            return True
    return False


def snapshot_provenance_files(output_dir: str | Path) -> dict[Path, tuple[bytes, dict[str, Any]]]:
    """写前快照：收集 ``output/`` 下所有带非空溯源列表（如 ``ops``）的 JSON 文件。"""
    root = Path(output_dir)
    snapshots: dict[Path, tuple[bytes, dict[str, Any]]] = {}
    if not root.is_dir():
        return snapshots
    for path in sorted(root.rglob("*.json")):
        if path.name.lower().endswith(".compliance.json"):
            continue
        loaded = _load_json_dict(path)
        if loaded is None:
            continue
        raw, data = loaded
        if path.name.lower() == "decisions.json" or _has_provenance_list(data):
            snapshots[path] = (raw, data)
    return snapshots


def validate_provenance_diff(
    before: Mapping[str, Any],
    after: Mapping[str, Any],
) -> list[dict[str, Any]]:
    """校验溯源列表字段的写盘 diff：只允许保留原有前缀并在末尾追加。

    返回违规列表；空列表 = 合规（未改动或纯追加）。
    """
    violations: list[dict[str, Any]] = []
    if not isinstance(before, Mapping) or not isinstance(after, Mapping):
        return violations
    for key, prev in before.items():
        if str(key).lower() not in PROVENANCE_LIST_KEYS:
            continue
        if not isinstance(prev, list) or not prev:
            continue
        if key not in after or not isinstance(after.get(key), list):
            violations.append(
                {
                    "field": str(key),
                    "reason": f"溯源字段 `{key}` 被删除或改为非数组（原有 {len(prev)} 条记录）",
                    "before_len": len(prev),
                    "after_len": 0,
                    "removed": list(prev),
                }
            )
            continue
        curr = after[key]
        prev_norm = [normalize_provenance_entry(item) for item in prev]
        curr_norm = [normalize_provenance_entry(item) for item in curr[: len(prev)]]
        if len(curr) < len(prev) or curr_norm != prev_norm:
            removed = [item for item in prev if item not in curr]
            replaced_indices = [
                idx
                for idx in range(min(len(prev), len(curr)))
                if prev_norm[idx] != curr_norm[idx]
            ]
            violations.append(
                {
                    "field": str(key),
                    "reason": (
                        f"溯源字段 `{key}` 只允许在末尾追加：前 {len(prev)} 条必须原样保留，"
                        f"新记录只能 append 到末尾（原有 {len(prev)} 条，写入后 {len(curr)} 条，"
                        f"变更位置 {replaced_indices[:5]}，缺失 {len(removed)} 条）"
                    ),
                    "before_len": len(prev),
                    "after_len": len(curr),
                    "replaced_indices": replaced_indices[:10],
                    "removed": removed[:5],
                    # 拒绝信息必须能直接照做：给回必须保留的前几条原文 + 最小追加写法。
                    "head": list(prev[:_HEAD_ENTRIES_IN_REJECTION]),
                    "append_recipe": (
                        f'd = json.load(open("output/decisions.json", encoding="utf-8"))\n'
                        f'd["{key}"] = d["{key}"][:{len(prev)}] + ["新步骤：<一句话>"]\n'
                        f'json.dump(d, open("output/decisions.json", "w", encoding="utf-8"), '
                        f"ensure_ascii=False, indent=2)"
                    ),
                }
            )
    return violations


def enforce_provenance_append_only(
    snapshots: Mapping[Path, tuple[bytes, dict[str, Any]]],
    *,
    restore_on_violation: bool = True,
) -> list[dict[str, Any]]:
    """执行后比对写盘结果；若溯源列表被替换/删除，回滚原文件并返回违规明细。"""
    all_violations: list[dict[str, Any]] = []
    for path, (raw_before, before_data) in snapshots.items():
        if not _has_provenance_list(before_data):
            continue
        if not path.exists():
            violation = {
                "path": str(path),
                "field": "ops",
                "reason": f"包含溯源记录的文件 `{path.name}` 被删除（溯源记录只允许追加）",
            }
            all_violations.append(violation)
            if restore_on_violation:
                try:
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_bytes(raw_before)
                except OSError as exc:
                    logger.warning("restore provenance file failed %s: %s", path, exc)
            continue
        loaded_after = _load_json_dict(path)
        if loaded_after is None:
            # 写坏了 JSON（破坏已有溯源）：同样回滚
            violation = {
                "path": str(path),
                "field": "ops",
                "reason": f"文件 `{path.name}` 被改写为非法 JSON，破坏原有溯源记录",
            }
            all_violations.append(violation)
            if restore_on_violation:
                try:
                    path.write_bytes(raw_before)
                except OSError as exc:
                    logger.warning("restore corrupted provenance file failed %s: %s", path, exc)
            continue
        raw_after, after_data = loaded_after
        if raw_after == raw_before:
            continue
        diffs = validate_provenance_diff(before_data, after_data)
        if diffs:
            for item in diffs:
                all_violations.append({"path": str(path), **item})
            if restore_on_violation:
                try:
                    path.write_bytes(raw_before)
                except OSError as exc:
                    logger.warning("rollback provenance file failed %s: %s", path, exc)
    return all_violations


def write_json_append_only(path: str | Path, payload: Mapping[str, Any]) -> tuple[bool, list[dict[str, Any]]]:
    """带 append-only diff 校验的 JSON 写盘工具函数（供单测与工具直接调用）。"""
    target = Path(path)
    if target.exists():
        loaded = _load_json_dict(target)
        if loaded is not None:
            _, before = loaded
            diffs = validate_provenance_diff(before, payload)
            if diffs:
                return False, [{"path": str(target), **item} for item in diffs]
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(dict(payload), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return True, []


__all__ = [
    "PROVENANCE_LIST_KEYS",
    "enforce_provenance_append_only",
    "normalize_provenance_entry",
    "snapshot_provenance_files",
    "validate_provenance_diff",
    "write_json_append_only",
]
