# -*- coding: utf-8 -*-
"""trace 的离线失败聚合（S6-C）：回答「这周最常失败的是什么、修了没有」。

纯只读：不写 trace、不改 run 状态、不联网、不调 LLM。唯一的仓库内依赖是
``runtime/error_memory.match()``（与运行时同一套正则），只读不写。

口径（写死在这里，改口径要同步改 ``tests/test_trace_analytics.py``）：

1. 一条「失败」= 一个 ``tool_call`` 步内的一条错误事件。错误事件是
   ``tool_result``（仅 ``ok is False``）/ ``repair_attempt`` / ``tool_error`` /
   ``llm_error`` / ``run_error``。
2. **按步去重**：同一 (run, step, tool, 错误类型) 只计一次。必须去重的原因是
   ``execute_code`` 失败会同时写 ``repair_attempt.error``（原始错误）和
   ``tool_result.summary``（「修复后仍失败: …」），同一处失败会有两条文本；
   不去重会把「缺 arcpy」这类错误算成两倍。
3. 错误类型（``type``）按「先结构后笼统」提取，纯正则、顺序即优先级：
   版面/验收/guard/配方/工程/模型等结构前缀 → arcpy ``ERROR nnnnnn`` → 内核超时
   → ``No module named`` → 异常类名 → 断言 → ``other``。
4. **是否已覆盖**：把错误原文喂给 ``error_memory.match()``，再加上 trace 里
   ``error_memory`` 事件已经命中的 key（运行时实际给出的提示）。只有该类型的
   **每一次**出现都命中，才算「已覆盖」；命中一部分记为「部分覆盖 x/y」，仍计入
   待补候选——6% 的命中率等于没修。
"""

from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from typing import Any, Iterable, Sequence

from ..runtime import error_memory

#: 错误事件的类型名。``tool_result`` 还要额外看 ``payload.ok is False``。
ERROR_EVENTS = ("tool_result", "repair_attempt", "tool_error", "llm_error", "run_error")

#: 结构化的失败前缀（来自工具 summary / 校验器，比异常类名更能说明「哪一环坏了」）。
_SIGNATURES = (
    ("qc:layout", "成图版面体检未通过", r"版面体检未通过"),
    ("verify:structure", "验收结构检查未通过", r"验收未通过[：:]\s*结构检查问题"),
    ("verify:missing", "验收缺失产物", r"验收未通过[：:]\s*缺失"),
    ("verify:failed", "验收未通过", r"验收未通过"),
    ("guard:rejected", "被 preflight guard 拒绝", r"拒绝执行[：:]"),
    ("recipe:not_found", "配方不存在", r"配方不存在"),
    ("qc:project", "工程核验未通过", r"工程核验未通过"),
    ("llm:unavailable", "模型不可用/全部失败", r"All models failed|LLM call failed"),
    ("tool:internal", "工具内部异常", r"工具\s*\S+\s*内部异常"),
    ("tool:unknown", "未知工具名", r"未知工具[：:]?\s*\S*"),
)

_ARCPY_CODE = re.compile(r"ERROR\s+(\d{6})")
_TIMEOUT = re.compile(r"KernelTimeout|TimeoutExpired|执行超时|timed out|timeout after", re.IGNORECASE)
_MODULE_MISSING = re.compile(r"No module named\s+['\"]?([\w.]+)")
_EXC_NAME = re.compile(r"\b([A-Za-z_][\w.]*(?:Error|Exception|Interrupt|Exit))\b")
#: ``error_memory`` 事件里的提示形如 ``[错误记忆/field-539] …``。
_MEMORY_KEY = re.compile(r"\[错误记忆/([\w-]+)\]")

OTHER = "other"


# ------------------------------------------------------------------ 读 trace

def _payload(event: dict[str, Any]) -> dict[str, Any]:
    payload = event.get("payload")
    return payload if isinstance(payload, dict) else {}


def _read_jsonl(path: Path) -> tuple[list[dict[str, Any]], int]:
    """读一个 trace 文件，返回 (事件列表, 坏行数)。坏行跳过并计数，不静默吞。"""
    events: list[dict[str, Any]] = []
    bad = 0
    try:
        handle = path.open(encoding="utf-8", errors="replace")
    except OSError:
        return events, 1
    with handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                event = json.loads(line)
            except (json.JSONDecodeError, ValueError):
                bad += 1
                continue
            if not isinstance(event, dict) or "event" not in event:
                bad += 1
                continue
            events.append(event)
    return events, bad


def _parse_epoch(text: Any) -> float | None:
    """ISO 时间戳 → epoch 秒。认 ``Z`` 结尾；解析不了返回 None（不因此丢 run）。"""
    if not text:
        return None
    raw = str(text).strip()
    if raw.endswith("Z"):
        raw = raw[:-1] + "+00:00"
    try:
        moment = datetime.fromisoformat(raw)
    except ValueError:
        return None
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=timezone.utc)
    return moment.timestamp()


def _task_from_path(path: Path) -> str:
    """从基准的目录结构里取任务 id：``<batch>/<task_id>/workspace/.gis_agent/traces``。"""
    parts = path.parts
    if "workspace" in parts:
        index = parts.index("workspace")
        if index >= 1:
            return parts[index - 1]
    return ""


def _meta(path: Path, events: Sequence[dict[str, Any]], bad: int) -> dict[str, Any]:
    """从一个文件的事件里取 run 级元信息（任务名、状态、起跑时间）。"""
    task = ""
    status = None
    started_at = None
    for event in events:
        name = event.get("event")
        payload = _payload(event)
        if name == "run_start":
            started_at = started_at or event.get("ts")
            task = task or str(payload.get("goal") or "")
        elif name == "run_end":
            started_at = started_at or payload.get("started_at") or event.get("ts")
            status = status or payload.get("status")
            task = task or str(payload.get("goal") or "")
    # 任务 id（``gis14_am_task4a_density_migration``）比 goal 前 80 字更能区分任务：
    # 同一批基准的 goal 往往共享一大段相同开头，只贴 goal 会让「典型任务」列全一样。
    task = _task_from_path(path) or " ".join(task.split())[:80]
    return {
        "path": str(path),
        "run_id": path.stem,
        "task": task,
        "status": status,
        "started_at": started_at,
        "epoch": _parse_epoch(started_at),
        "bad_lines": bad,
        "events": list(events),
    }


def load_trace_files(paths: Iterable[str | Path], *, since: Any = None) -> list[dict[str, Any]]:
    """按文件列表读 run（``bench_report`` 用：它只有 report 里的 trace 路径）。"""
    since_epoch = _as_epoch(since)
    runs: list[dict[str, Any]] = []
    for raw in paths:
        path = Path(raw)
        events, bad = _read_jsonl(path)
        run = _meta(path, events, bad)
        # 解析不出起跑时间的 run 一律保留：宁可多算，不要因为缺字段静默丢数据。
        if since_epoch is not None and run["epoch"] is not None and run["epoch"] < since_epoch:
            continue
        runs.append(run)
    return runs


def load_runs(trace_dir: str | Path, *, since: Any = None) -> list[dict[str, Any]]:
    """读一个 trace 目录（或单个 jsonl 文件）下的全部 run。

    ``since`` 可以是 epoch 秒、``datetime`` 或 ISO 字符串；给了就只保留起跑时间
    不早于它的 run。目录按 ``*.jsonl`` 递归找，``.md`` 报告忽略。
    """
    root = Path(trace_dir)
    if root.is_file():
        return load_trace_files([root], since=since)
    if not root.is_dir():
        return []
    return load_trace_files(sorted(root.rglob("*.jsonl")), since=since)


def _as_epoch(value: Any) -> float | None:
    if value is None:
        return None
    if isinstance(value, datetime):
        moment = value if value.tzinfo else value.replace(tzinfo=timezone.utc)
        return moment.timestamp()
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return float(value)
    return _parse_epoch(value)


def bad_line_count(runs: Iterable[dict[str, Any]]) -> int:
    """所有 run 的坏 jsonl 行合计（供看板/报告打印，别让容错变成静默）。"""
    return sum(int(run.get("bad_lines") or 0) for run in runs)


# ------------------------------------------------------------------ 分类

def classify_error(text: Any) -> tuple[str, str]:
    """错误原文 → (稳定 type id, 人读说明)。纯正则，顺序即优先级。"""
    haystack = str(text or "")
    for kind, title, pattern in _SIGNATURES:
        if re.search(pattern, haystack):
            return kind, title
    found = _ARCPY_CODE.search(haystack)
    if found:
        return f"arcpy:{found.group(1)}", f"arcpy 错误码 {found.group(1)}"
    if _TIMEOUT.search(haystack):
        return "kernel:timeout", "内核执行超时"
    found = _MODULE_MISSING.search(haystack)
    if found:
        return f"import:{found.group(1)}", f"缺少模块 {found.group(1)}"
    found = _EXC_NAME.search(haystack)
    if found:
        name = found.group(1).split(".")[-1]
        return f"exc:{name}", name
    if "assert" in haystack.lower() or "断言" in haystack:
        return "assertion", "断言未通过"
    return OTHER, "其他"


@lru_cache(maxsize=512)
def _memory_keys(text: str) -> tuple[str, ...]:
    """错误原文命中的 error_memory key（只读 ``match()``，不改条目）。"""
    try:
        return tuple(hit.key for hit in error_memory.match(text, limit=3))
    except Exception:  # pragma: no cover - error_memory 本身出错不该拖垮看板
        return ()


def _run_errors(run: dict[str, Any]) -> list[dict[str, Any]]:
    """一个 run 里的失败步（已按步去重），附带已命中的 error_memory key。"""
    events = run.get("events") or []
    # 第一遍：收集每一步的 error_memory 命中（该事件可能出现在错误事件之前或之后）。
    step_memory: dict[int, set[str]] = defaultdict(set)
    step = 0
    for event in events:
        name = event.get("event")
        if name == "tool_call":
            step += 1
        elif name == "error_memory":
            hint = str(_payload(event).get("hint") or "")
            step_memory[step].update(_MEMORY_KEY.findall(hint))

    # 第二遍：抽错误事件，按 (step, tool, type) 去重。
    found: list[dict[str, Any]] = []
    seen: set[tuple[int, str, str]] = set()
    step = 0
    current_tool: str | None = None
    for event in events:
        name = event.get("event")
        payload = _payload(event)
        if name == "tool_call":
            step += 1
            current_tool = str(payload.get("tool") or "") or None
            continue
        text = ""
        tool = current_tool or "<unknown>"
        if name == "tool_result":
            if payload.get("ok") is not False:
                continue
            text = str(payload.get("summary") or payload.get("error") or "")
            tool = str(payload.get("tool") or tool)
        elif name == "repair_attempt":
            text = str(payload.get("error") or "")
        elif name in ERROR_EVENTS:  # 剩下的 tool_error / llm_error / run_error
            text = str(payload.get("error") or payload.get("message") or payload.get("summary") or "")
            tool = str(payload.get("tool") or (current_tool or "<run>"))
        if not text.strip():
            continue
        kind, title = classify_error(text)
        key = (step, tool, kind)
        if key in seen:
            continue
        seen.add(key)
        keys = set(step_memory.get(step, ())) | set(_memory_keys(text[:2000]))
        found.append(
            {
                "run": run.get("run_id"),
                "task": run.get("task") or "",
                "step": step,
                "tool": tool,
                "type": kind,
                "title": title,
                "text": text[:400],
                "memory_keys": sorted(keys),
            }
        )
    return found


# ------------------------------------------------------------------ 聚合

def error_breakdown(runs: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    """按错误类型聚合：type / count / 涉及工具 / 典型任务 / 覆盖情况。"""
    agg: dict[str, dict[str, Any]] = {}
    for run in runs:
        for err in _run_errors(run):
            row = agg.get(err["type"])
            if row is None:
                row = agg[err["type"]] = {
                    "type": err["type"],
                    "title": err["title"],
                    "count": 0,
                    "covered_count": 0,
                    "tools": Counter(),
                    "tasks": Counter(),
                    "memory_keys": set(),
                    "example": err["text"],
                }
            row["count"] += 1
            row["tools"][err["tool"]] += 1
            if err["task"]:
                row["tasks"][err["task"]] += 1
            if err["memory_keys"]:
                row["covered_count"] += 1
                row["memory_keys"].update(err["memory_keys"])

    rows: list[dict[str, Any]] = []
    for row in agg.values():
        rows.append(
            {
                "type": row["type"],
                "title": row["title"],
                "count": row["count"],
                "covered_count": row["covered_count"],
                # 口径 4：只有每一次都命中才算已覆盖。
                "covered": row["covered_count"] >= row["count"],
                "tools": [name for name, _ in row["tools"].most_common()],
                "tasks": [name for name, _ in row["tasks"].most_common(3)],
                "memory_keys": sorted(row["memory_keys"]),
                "example": row["example"],
            }
        )
    rows.sort(key=lambda item: (-item["count"], item["type"]))
    return rows


def tool_failure_rates(runs: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    """每个工具：调用次数 / 失败次数 / 失败率。

    失败按步算：同一 ``(run, step, tool)`` 内出现过任一错误事件只算 1 次失败，
    **repair 后修好也算**——它确实失败过一次，正是失败学习要统计的东西。

    按 ``(step, tool)`` 而不是 ``error_breakdown`` 的 ``(step, tool, type)`` 去重：
    后者是「哪类错误最常见」的口径，同一步两种错误类型会给同一工具记两次失败，
    ``failure_rate`` 会算出 >1 的无意义值（DAIR-503）。
    """
    calls: Counter = Counter()
    failures: Counter = Counter()
    for run in runs:
        for event in run.get("events") or []:
            if event.get("event") == "tool_call":
                calls[str(_payload(event).get("tool") or "<unlabeled>")] += 1
        failed_steps = {(err["step"], err["tool"] or "<unlabeled>") for err in _run_errors(run)}
        for _, tool in failed_steps:
            failures[tool] += 1

    rows: list[dict[str, Any]] = []
    for tool in set(calls) | set(failures):
        count = calls[tool]
        failed = failures[tool]
        rows.append(
            {
                "tool": tool,
                "calls": count,
                "failures": failed,
                "failure_rate": round(failed / count, 4) if count else None,
            }
        )
    rows.sort(key=lambda item: (-item["failures"], -item["calls"], item["tool"]))
    return rows


def repeat_offenders(runs: Iterable[dict[str, Any]], min_count: int = 3) -> list[dict[str, Any]]:
    """同类错误出现 ≥ ``min_count`` 次的（阈值取闭区间：2 次不算、3 次算）。"""
    return [row for row in error_breakdown(runs) if row["count"] >= min_count]


def guard_candidates(runs: Iterable[dict[str, Any]], min_count: int = 3) -> list[dict[str, Any]]:
    """待补 preflight guard 候选：≥ ``min_count`` 次且没有被 error_memory 完全覆盖。

    只出清单——不生成 guard 代码、不改 ``error_memory.py``。
    """
    return [row for row in repeat_offenders(runs, min_count=min_count) if not row["covered"]]


# ------------------------------------------------------------------ 输出

def _cell(value: Any) -> str:
    text = " ".join(str(value).split())
    return text.replace("|", "\\|") or "—"


def _short(text: Any, limit: int = 40) -> str:
    text = " ".join(str(text or "").split())
    return text if len(text) <= limit else text[: limit - 1] + "…"


def _coverage_cell(row: dict[str, Any]) -> str:
    total = row["count"]
    covered = row["covered_count"]
    keys = "、".join(row.get("memory_keys") or [])
    if row.get("covered"):
        return f"已覆盖（{keys}）" if keys else "已覆盖"
    if covered:
        return f"部分覆盖 {covered}/{total}" + (f"（{keys}）" if keys else "")
    return "**待补**"


def to_markdown(
    rows: Sequence[dict[str, Any]],
    *,
    top: int | None = None,
    title: str | None = None,
    show_coverage: bool = True,
) -> str:
    """把 ``error_breakdown`` / ``repeat_offenders`` 的结果渲染成 markdown 表。"""
    selected = list(rows[:top]) if top else list(rows)
    lines: list[str] = []
    if title:
        lines.extend([title, ""])
    if not selected:
        lines.append("无失败记录。")
        return "\n".join(lines)

    header = ["#", "错误类型", "次数", "涉及工具", "典型任务"]
    if show_coverage:
        header.append("是否已有 error_memory 条目")
    lines.append("| " + " | ".join(header) + " |")
    lines.append("|" + "---|" * len(header))

    for index, row in enumerate(selected, 1):
        type_cell = row["type"]
        if row.get("title") and row["title"] != row["type"]:
            type_cell = f"{type_cell}（{row['title']}）"
        tools = "、".join(row.get("tools") or []) or "—"
        tasks = "；".join(_short(task) for task in (row.get("tasks") or [])[:2]) or "—"
        cells = [str(index), type_cell, str(row["count"]), tools, tasks]
        if show_coverage:
            cells.append(_coverage_cell(row))
        lines.append("| " + " | ".join(_cell(cell) for cell in cells) + " |")
    return "\n".join(lines)


__all__ = [
    "ERROR_EVENTS",
    "bad_line_count",
    "classify_error",
    "error_breakdown",
    "guard_candidates",
    "load_runs",
    "load_trace_files",
    "repeat_offenders",
    "to_markdown",
    "tool_failure_rates",
]
