# -*- coding: utf-8 -*-
"""``trace/analytics.py`` + ``scripts/fail_board.py`` 的失败学习口径（S6-C）。

钉住四件事，都是「数字不可信」的典型来源：

1. 坏 jsonl 行**跳过并计数**，不是静默吞掉（``bad_lines`` / ``bad_line_count``）；
2. ``repeat_offenders`` 的阈值是闭区间（2 次不算、3 次算）；
3. ``error_memory`` 已有条目的错误标「已覆盖」而不是列进「待补 guard 候选」；
4. 同一步里 ``repair_attempt``（原始错误）+ ``tool_result``（「修复后仍失败」）
   是同一处失败，只能算一次——否则「缺 arcpy」这类错误会被算成两倍。
"""

from __future__ import annotations

import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

from gis_cli.trace import analytics

REPO = Path(__file__).resolve().parents[1]
FAIL_BOARD = REPO / "scripts" / "fail_board.py"
BENCH_REPORT = REPO / "scripts" / "bench_report.py"

TS = "2026-12-01T00:00:00+00:00"


def _write_trace(path: Path, events: list[tuple[str, dict[str, Any]]], ts: str = TS) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "\n".join(
            json.dumps({"seq": index, "ts": ts, "event": name, "payload": payload}, ensure_ascii=False)
            for index, (name, payload) in enumerate(events, 1)
        )
        + "\n",
        encoding="utf-8",
    )
    return path


def _trace_with_failures(
    root: Path,
    name: str,
    summary: str,
    times: int,
    *,
    ts: str = TS,
    tool: str = "execute_code",
) -> Path:
    """造一个 run：``times`` 个失败步，每步 ``tool`` 失败且 summary 相同。"""
    events: list[tuple[str, dict[str, Any]]] = [("run_start", {"goal": "测试任务"})]
    for _ in range(times):
        events.append(("tool_call", {"tool": tool}))
        events.append(("tool_result", {"tool": tool, "ok": False, "summary": summary}))
    events.append(("run_end", {"status": "failed"}))
    return _write_trace(root / "traces" / f"{name}.jsonl", events, ts=ts)


def _run_script(args: list[str]) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, *args],
        cwd=str(REPO),
        capture_output=True,
        text=True,
        timeout=120,
        encoding="utf-8",
        errors="replace",
    )


# ---------------------------------------------------------------- load_runs

def test_load_runs_skips_bad_jsonl_lines_and_counts(tmp_path: Path) -> None:
    traces = tmp_path / "traces"
    traces.mkdir()
    _write_trace(
        traces / "run_ok.jsonl",
        [
            ("run_start", {"goal": "列出要素类"}),
            ("tool_call", {"tool": "execute_code"}),
            (
                "tool_result",
                {
                    "tool": "execute_code",
                    "ok": False,
                    "summary": "代码执行失败: [ModuleNotFoundError] No module named 'arcpy'",
                },
            ),
            ("run_end", {"status": "failed"}),
        ],
    )
    # 三种坏行：非 JSON、JSON 但不是 dict、dict 但没有 event 字段
    (traces / "run_bad.jsonl").write_text('{ not json\n[1, 2, 3]\n{"payload": {}}\n', encoding="utf-8")
    (traces / "notes.md").write_text("忽略：不是 jsonl", encoding="utf-8")

    runs = analytics.load_runs(traces)
    by_id = {run["run_id"]: run for run in runs}

    assert set(by_id) == {"run_ok", "run_bad"}
    assert by_id["run_ok"]["bad_lines"] == 0
    assert len(by_id["run_ok"]["events"]) == 4
    # 坏行跳过但必须计数（不是静默吞掉）
    assert by_id["run_bad"]["bad_lines"] == 3
    assert by_id["run_bad"]["events"] == []
    assert analytics.bad_line_count(runs) == 3


# ---------------------------------------------------------------- 阈值边界

def test_repeat_offenders_threshold_is_inclusive(tmp_path: Path) -> None:
    two = analytics.load_runs(
        _trace_with_failures(tmp_path / "two", "r", "代码执行失败: [TypeError] expected a raster", 2)
    )
    assert analytics.repeat_offenders(two, min_count=3) == []
    assert [row["count"] for row in analytics.repeat_offenders(two, min_count=2)] == [2]

    three = analytics.load_runs(
        _trace_with_failures(tmp_path / "three", "r", "代码执行失败: [ValueError] I/O operation on closed file.", 3)
    )
    rows = analytics.repeat_offenders(three, min_count=3)
    assert [row["type"] for row in rows] == ["exc:ValueError"]
    assert rows[0]["count"] == 3


# ---------------------------------------------------------------- error_memory 覆盖

def test_error_breakdown_marks_error_memory_covered(tmp_path: Path) -> None:
    covered = analytics.load_runs(
        _trace_with_failures(
            tmp_path / "covered",
            "r",
            "代码执行失败: [ExecuteError] ERROR 000539: 字段名或表达式不合法",
            3,
        )
    )
    row = analytics.error_breakdown(covered)[0]
    assert row["type"] == "arcpy:000539"
    assert row["covered"] is True
    assert "field-539" in row["memory_keys"]
    assert analytics.guard_candidates(covered) == []

    uncovered = analytics.load_runs(
        _trace_with_failures(
            tmp_path / "uncovered",
            "r",
            "代码执行失败: [ModuleNotFoundError] No module named 'arcpy'",
            3,
        )
    )
    row = analytics.error_breakdown(uncovered)[0]
    assert row["type"] == "import:arcpy"
    assert row["covered"] is False
    assert row["memory_keys"] == []
    assert [item["type"] for item in analytics.guard_candidates(uncovered)] == ["import:arcpy"]


def test_error_memory_event_marks_step_covered(tmp_path: Path) -> None:
    """运行时给出的 ``error_memory`` 提示也算覆盖，哪怕 summary 里没有可匹配的原文。"""
    path = _write_trace(
        tmp_path / "traces" / "run_hint.jsonl",
        [
            ("run_start", {"goal": "g"}),
            ("tool_call", {"tool": "execute_code"}),
            ("error_memory", {"hint": "[错误记忆/field-539] 字段名或表达式不合法 → 先列出真实字段名"}),
            ("tool_result", {"tool": "execute_code", "ok": False, "summary": "修复后仍失败: 字段值不合法"}),
            ("run_end", {"status": "failed"}),
        ],
    )
    row = analytics.error_breakdown(analytics.load_runs(path))[0]
    assert row["covered"] is True
    assert row["memory_keys"] == ["field-539"]


# ---------------------------------------------------------------- 按步去重

def test_repair_attempt_and_tool_result_in_same_step_count_once(tmp_path: Path) -> None:
    path = _write_trace(
        tmp_path / "traces" / "run_dedup.jsonl",
        [
            ("run_start", {"goal": "g"}),
            ("tool_call", {"tool": "execute_code"}),
            (
                "repair_attempt",
                {
                    "attempt": 1,
                    "error": "代码执行失败: [ModuleNotFoundError] No module named 'arcpy'",
                    "ok": False,
                },
            ),
            (
                "tool_result",
                {
                    "tool": "execute_code",
                    "ok": False,
                    "summary": "修复后仍失败: [ModuleNotFoundError] No module named 'arcpy'",
                },
            ),
            ("run_end", {"status": "failed"}),
        ],
    )
    rows = analytics.error_breakdown(analytics.load_runs(path))
    assert [row["type"] for row in rows] == ["import:arcpy"]
    assert rows[0]["count"] == 1


# ---------------------------------------------------------------- 工具失败率

def test_tool_failure_rates_counts_step_failures(tmp_path: Path) -> None:
    path = _write_trace(
        tmp_path / "traces" / "run_tools.jsonl",
        [
            ("run_start", {"goal": "g"}),
            ("tool_call", {"tool": "execute_code"}),
            ("tool_result", {"tool": "execute_code", "ok": False, "summary": "代码执行失败: [TypeError] bad"}),
            ("tool_call", {"tool": "catalog_query"}),
            ("tool_result", {"tool": "catalog_query", "ok": True, "summary": "找到 3 个匹配"}),
            ("tool_call", {"tool": "execute_code"}),
            ("tool_result", {"tool": "execute_code", "ok": True, "summary": "完成"}),
            ("run_end", {"status": "completed"}),
        ],
    )
    rows = {row["tool"]: row for row in analytics.tool_failure_rates(analytics.load_runs(path))}

    assert rows["execute_code"]["calls"] == 2
    assert rows["execute_code"]["failures"] == 1
    assert rows["execute_code"]["failure_rate"] == 0.5
    assert rows["catalog_query"]["calls"] == 1
    assert rows["catalog_query"]["failures"] == 0
    assert rows["catalog_query"]["failure_rate"] == 0.0


def test_tool_failure_rates_counts_one_failure_per_step(tmp_path: Path) -> None:
    """同一步两种错误类型只算 1 次失败（否则 failure_rate 会 >1）。

    ``error_breakdown`` 按 (step, tool, type) 计数是「哪类错误最常见」的口径；
    ``tool_failure_rates`` 问的是「这一步失败了没有」，所以按 (step, tool) 去重（DAIR-503）。
    """
    path = _write_trace(
        tmp_path / "traces" / "run_two_types.jsonl",
        [
            ("run_start", {"goal": "g"}),
            ("tool_call", {"tool": "execute_code"}),
            (
                "tool_result",
                {"tool": "execute_code", "ok": False, "summary": "代码执行失败: [TypeError] bad"},
            ),
            # 同一步的第二类错误（repair 的原始错误）：同一处失败，不许再计一次。
            ("repair_attempt", {"error": "OSError: locked"}),
            ("run_end", {"status": "failed"}),
        ],
    )
    rows = {row["tool"]: row for row in analytics.tool_failure_rates(analytics.load_runs(path))}

    assert rows["execute_code"]["calls"] == 1
    assert rows["execute_code"]["failures"] == 1
    assert rows["execute_code"]["failure_rate"] == 1.0


# ---------------------------------------------------------------- fail_board CLI

def test_fail_board_marks_covered_error_as_covered_not_candidate(tmp_path: Path) -> None:
    covered = tmp_path / "covered"
    _trace_with_failures(covered, "r", "代码执行失败: [ExecuteError] ERROR 000539: 字段名不合法", 3)
    uncovered = tmp_path / "uncovered"
    _trace_with_failures(uncovered, "r", "代码执行失败: [ModuleNotFoundError] No module named 'arcpy'", 3)

    proc = _run_script(
        [
            str(FAIL_BOARD),
            "--days",
            "0",
            "--top",
            "10",
            "--traces-dir",
            str(covered),
            "--traces-dir",
            str(uncovered),
        ]
    )
    assert proc.returncode == 0, proc.stderr

    # 上表：000539 有 error_memory 条目 → 已覆盖
    assert "已覆盖（field-539）" in proc.stdout

    # 候选段：只有没有条目的 import:arcpy 进候选
    assert "## 待补 preflight guard 候选" in proc.stdout
    candidates = proc.stdout.split("## 待补 preflight guard 候选", 1)[1]
    assert "import:arcpy" in candidates
    assert "arcpy:000539" not in candidates
    assert "待补 1 类" in proc.stdout


def test_fail_board_days_filter_excludes_old_runs(tmp_path: Path) -> None:
    old = tmp_path / "old"
    _trace_with_failures(
        old,
        "run_old",
        "代码执行失败: [ModuleNotFoundError] No module named 'arcpy'",
        1,
        ts="2020-01-01T00:00:00+00:00",
    )

    recent = _run_script([str(FAIL_BOARD), "--days", "30", "--traces-dir", str(old)])
    assert recent.returncode == 0, recent.stderr
    assert "有效 run: 0" in recent.stdout
    assert "无失败记录" in recent.stdout

    everything = _run_script([str(FAIL_BOARD), "--days", "0", "--traces-dir", str(old)])
    assert everything.returncode == 0, everything.stderr
    assert "有效 run: 1" in everything.stdout
    assert "失败步（按步去重）: 1" in everything.stdout


def test_fail_board_excludes_probe_and_local_runs_by_default(tmp_path: Path) -> None:
    """探针任务 / 仓库直下的闲聊冒烟 trace 默认不进候选，``--include-probes`` 可看回来。

    为什么钉住（DAIR-503）：``import:arcpy`` 那 28 次全来自「你好啊，你有什么功能」
    「用 arcpy 列出当前工作空间里的要素类」这类探针，却被列成「待补 preflight guard
    候选」——基准里的真任务从来不会缺 arcpy。
    """
    # 1) 基准里的探针任务：task_id 以 probe_ 开头（与 bench_report 同一套前缀）
    _trace_with_failures(
        tmp_path / "batch" / "probe_chat" / "workspace",
        "r",
        "代码执行失败: [ModuleNotFoundError] No module named 'arcpy'",
        3,
    )
    # 2) 仓库直下的交互 run：有 .gis_agent/traces、没有 workspace
    _write_trace(
        tmp_path / "local" / ".gis_agent" / "traces" / "run_chat.jsonl",
        [
            ("run_start", {"goal": "你好啊，你有什么功能"}),
            ("tool_call", {"tool": "execute_code"}),
            (
                "tool_result",
                {"tool": "execute_code", "ok": False, "summary": "代码执行失败: [ModuleNotFoundError] No module named 'arcpy'"},
            ),
            ("tool_call", {"tool": "execute_code"}),
            (
                "tool_result",
                {"tool": "execute_code", "ok": False, "summary": "代码执行失败: [ModuleNotFoundError] No module named 'arcpy'"},
            ),
            ("tool_call", {"tool": "execute_code"}),
            (
                "tool_result",
                {"tool": "execute_code", "ok": False, "summary": "代码执行失败: [ModuleNotFoundError] No module named 'arcpy'"},
            ),
            ("run_end", {"status": "stopped"}),
        ],
    )
    # 3) 真基准任务：非探针前缀、在 workspace 下
    _trace_with_failures(
        tmp_path / "batch2" / "am_task1a_projection" / "workspace",
        "r",
        "代码执行失败: [ValueError] I/O operation on closed file.",
        3,
    )

    default = _run_script([str(FAIL_BOARD), "--days", "0", "--top", "10", "--traces-dir", str(tmp_path)])
    assert default.returncode == 0, default.stderr
    assert "有效 run: 1" in default.stdout
    assert "已排除探针/本机交互 run 2 个" in default.stdout
    candidates = default.stdout.split("## 待补 preflight guard 候选", 1)[1]
    assert "exc:ValueError" in candidates
    assert "import:arcpy" not in candidates

    with_probes = _run_script(
        [
            str(FAIL_BOARD),
            "--days",
            "0",
            "--top",
            "10",
            "--traces-dir",
            str(tmp_path),
            "--include-probes",
        ]
    )
    assert with_probes.returncode == 0, with_probes.stderr
    assert "有效 run: 3" in with_probes.stdout
    assert "已排除探针/本机交互 run" not in with_probes.stdout
    assert "import:arcpy" in with_probes.stdout.split("## 待补 preflight guard 候选", 1)[1]


# ---------------------------------------------------------------- bench_report 接线

def test_bench_report_failure_section_reuses_analytics(tmp_path: Path) -> None:
    reports = tmp_path / "reports"
    reports.mkdir()
    trace = _trace_with_failures(
        tmp_path / "src", "r", "代码执行失败: [ModuleNotFoundError] No module named 'arcpy'", 3
    )
    (reports / "task.json").write_text(
        json.dumps(
            {
                "task_id": "task_demo",
                "status": "failed",
                "success": False,
                "duration_seconds": 12.0,
                "turns": 4,
                "timestamp": datetime.now().isoformat(timespec="seconds"),
                "trace": str(trace),
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    out = tmp_path / "baseline.json"
    proc = _run_script([str(BENCH_REPORT), "--reports-dir", str(reports), "--out", str(out)])
    assert proc.returncode == 0, proc.stderr
    assert "## 失败 Top 10" in proc.stdout
    assert "import:arcpy" in proc.stdout

    baseline = json.loads(out.read_text(encoding="utf-8"))
    failures = baseline["failures"]
    assert failures["traces"] == 1
    assert failures["bad_lines"] == 0
    assert failures["failures"] == 3
    assert [row["type"] for row in failures["rows"]] == ["import:arcpy"]
    assert failures["guard_candidate_types"] == ["import:arcpy"]
