# -*- coding: utf-8 -*-
"""溯源类字段写盘保护（DAIR-562 F2）。

A1 实证根因：``verdict_0001`` 判红后，模型在 seq 83 重写 ``output/decisions.json``，
把 seq 57 里正确的 ``ops``（「用控制点反推 EPSG:4547」「DefineProjection(4547)」）
整段删除并改写成虚假的「主图层坐标系 EPSG:4326 → 投影到 6933」。

本模块在写盘前后对 ``ops`` 等溯源列表字段做确定性 diff 校验：
- 仅允许**保留原有序列表前缀并在末尾追加**（append-only）；
- 禁止删除、截断或整段替换已有溯源条目；
- 检测到违规写盘时自动回滚原文件并返回结构化 diff 违规信息。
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
        if len(curr) < len(prev) or curr[: len(prev)] != prev:
            removed = [item for item in prev if item not in curr]
            replaced_indices = [
                idx
                for idx in range(min(len(prev), len(curr)))
                if prev[idx] != curr[idx]
            ]
            violations.append(
                {
                    "field": str(key),
                    "reason": (
                        f"溯源字段 `{key}` 只允许在末尾追加，禁止删除或整段替换已有记录"
                        f"（原有 {len(prev)} 条，写入后 {len(curr)} 条，"
                        f"变更位置 {replaced_indices[:5]}，缺失 {len(removed)} 条）"
                    ),
                    "before_len": len(prev),
                    "after_len": len(curr),
                    "replaced_indices": replaced_indices[:10],
                    "removed": removed[:5],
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
    "snapshot_provenance_files",
    "validate_provenance_diff",
    "write_json_append_only",
]
