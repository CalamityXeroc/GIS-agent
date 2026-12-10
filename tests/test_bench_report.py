# -*- coding: utf-8 -*-
"""bench_report.py 的容错边界：坏 JSON 与带时区的 timestamp 都不许崩。

为什么值得一个测试（DAIR-438 打回项 2）：``recent_subset`` 里 ``since`` 是
naive datetime，而 ``datetime.fromisoformat("2026-11-30T10:00:00+08:00")``
返回 **aware** datetime，两者比较会抛
``TypeError: can't compare offset-naive and offset-aware datetimes``。
这个异常不在 ``except ValueError`` 的捕获范围内，所以只要 runner 某天写了
带偏移量的 timestamp，整个脚本（不只是那一条记录）就崩在「最近 30 天」子集上，
违反 S1-A 定下的「坏数据一律跳过并计数，不许崩」。

这里用 subprocess 真跑一遍脚本，同时钉住三件事：坏 JSON 计入 ``skipped``、
带 ``+08:00`` 的记录照常进主表与最近 30 天子集、脚本只往 ``--out`` 指定的
临时路径写文件（不污染仓库里的 ``benchmark/baselines/``）。
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SCRIPT = REPO / "scripts" / "bench_report.py"
REPO_BASELINE = REPO / "benchmark" / "baselines" / "2026-12-01.json"


def test_bench_report_survives_aware_timestamp_and_bad_json(tmp_path: Path) -> None:
    reports = tmp_path / "reports"
    reports.mkdir()

    # 带 +08:00 偏移量、且落在最近 30 天内：修复前会在 recent_subset 抛 TypeError。
    aware_stamp = (
        datetime.now(timezone(timedelta(hours=8))) - timedelta(days=1)
    ).isoformat(timespec="seconds")
    (reports / "tz_record.json").write_text(
        json.dumps(
            {
                "task_id": "tz_task",
                "status": "completed",
                "success": True,
                "duration_seconds": 12.5,
                "turns": 4,
                "timestamp": aware_stamp,
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    (reports / "broken.json").write_text("{ not json", encoding="utf-8")

    # 结尾 Z 的写法：3.10 的 fromisoformat 不认，得先归一化成 +00:00
    z_stamp = (
        datetime.now(timezone.utc) - timedelta(days=2)
    ).isoformat(timespec="seconds").replace("+00:00", "Z")
    (reports / "z_record.json").write_text(
        json.dumps(
            {
                "task_id": "z_task",
                "status": "completed",
                "success": True,
                "duration_seconds": 30.0,
                "turns": 6,
                "timestamp": z_stamp,
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    repo_baseline_mtime = REPO_BASELINE.stat().st_mtime_ns if REPO_BASELINE.exists() else None

    out = tmp_path / "baseline.json"
    proc = subprocess.run(
        [sys.executable, str(SCRIPT), "--reports-dir", str(reports), "--out", str(out)],
        cwd=str(REPO),
        capture_output=True,
        text=True,
        timeout=120,
        encoding="utf-8",
        errors="replace",
    )

    assert proc.returncode == 0, proc.stderr
    baseline = json.loads(out.read_text(encoding="utf-8"))

    # 坏 JSON 跳过并计数，不是崩
    assert baseline["skipped"]["bad_json"] == 1
    assert "broken.json" in baseline["skipped"]["bad_files"]

    # 带时区的那两条照常进主表，并落进最近 30 天子集（说明是被正确比较，而非被跳过）
    assert baseline["total"] == 2
    assert baseline["strict_success"]["count"] == 2
    assert baseline["recent_30d"]["total"] == 2

    # 只写 --out 指定的路径，仓库里的基线文件没被动过
    if repo_baseline_mtime is not None:
        assert REPO_BASELINE.stat().st_mtime_ns == repo_baseline_mtime


def test_bench_report_default_does_not_touch_repo_baseline(tmp_path: Path) -> None:
    """默认调用（不传 --out、不传 --write-baseline）只打印，不许覆盖入库基线。

    为什么值得钉住（DAIR-497 打回项）：``f96db1c5`` 之前 ``--out`` 的默认值就是
    ``BASELINE_PATH``，脚本每跑一次 ``benchmark/baselines/2026-12-01.json`` 就变 ``M``
    ——工作区永远脏、基线口径永远对不上 HEAD（S1 被 DAIR-438 打回两次的失败模式）。
    上面那条端到端测试显式传了 ``--out``，默认值改回去它照样全绿，所以必须有一条
    **不带 ``--out``** 的用例把默认路径钉死。

    基线路径用 ``GIS_BENCH_BASELINE`` 注入到 tmp（DAIR-503）：即使默认值真被改回去，
    写的也是 tmp 文件，不需要「写坏 → finally 还原」——那个窗口里被 SIGKILL 会把
    入库基线留在被覆盖状态。
    """
    reports = tmp_path / "reports"
    reports.mkdir()
    fake_baseline = tmp_path / "baseline_should_not_be_written.json"
    # 放 1 条最小 record，让脚本走完整条主表路径，而不是空目录直接返回。
    (reports / "default_path_record.json").write_text(
        json.dumps(
            {
                "task_id": "default_path_task",
                "status": "completed",
                "success": True,
                "duration_seconds": 10.0,
                "turns": 3,
                "timestamp": datetime.now().isoformat(timespec="seconds"),
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    before_mtime = REPO_BASELINE.stat().st_mtime_ns

    proc = subprocess.run(
        [sys.executable, str(SCRIPT), "--reports-dir", str(reports)],
        cwd=str(REPO),
        capture_output=True,
        text=True,
        timeout=120,
        encoding="utf-8",
        errors="replace",
        # 把「入库基线」指到 tmp（DAIR-503）：默认值就算被改回去，写的也是 tmp 文件，
        # 仓库基线全程不碰——原先「写坏 → finally 还原」之间被 SIGKILL 会留下脏基线。
        env=dict(os.environ, GIS_BENCH_BASELINE=str(fake_baseline)),
    )

    assert proc.returncode == 0, proc.stderr
    assert "基线未写入" in proc.stdout
    # 默认路径根本没落盘；仓库基线的 mtime 也没动（防「硬编码路径」式回退）。
    assert not fake_baseline.exists()
    assert REPO_BASELINE.stat().st_mtime_ns == before_mtime


def test_bench_report_adoption_note_is_not_read_as_broken_instrumentation(tmp_path: Path) -> None:
    """`phase="pre"` 归零不许被读成「埋点坏了」（DAIR-518）。

    为什么值得钉住：DAIR-512 决策 B 把 `recipe_preflight` 默认关掉之后，任何新 run 的
    trace 都不会再有 `phase="pre"` 的 `recipe_hint`。旧文案「无 run_recipe/execute_code 记录」
    与「无 phase=pre 的 recipe_hint 记录。」都没说是预期，看板读者会当成埋点故障（DAIR-515
    残留风险 1 已兑现）。这条用例把「必须显式说明 + 旧歧义文案不许回潮」两件事一起钉住：
    §采纳率表与提示表两个空分支都要出同一句口径说明。
    """
    reports = tmp_path / "reports"
    reports.mkdir()
    # 只有 1 条 record、没有 trace：两个空分支（无 run_recipe/execute_code、无 pre 提示）都会走到。
    (reports / "no_trace_record.json").write_text(
        json.dumps(
            {
                "task_id": "no_trace_task",
                "status": "completed",
                "success": True,
                "duration_seconds": 12.0,
                "turns": 3,
                "timestamp": datetime.now().isoformat(timespec="seconds"),
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    proc = subprocess.run(
        [sys.executable, str(SCRIPT), "--reports-dir", str(reports), "--out", str(tmp_path / "b.json")],
        cwd=str(REPO),
        capture_output=True,
        text=True,
        timeout=120,
        encoding="utf-8",
        errors="replace",
    )
    assert proc.returncode == 0, proc.stderr
    text = proc.stdout

    note = (
        "`recipe_preflight` 默认关（DAIR-512 决策 B）→ `phase=\"pre\"` 归零是预期，"
        "不是埋点故障；观测看 `phase=\"post\"`。"
    )
    # 采纳率表 + 提示表两个空分支都出这句说明，读者不必猜。
    assert text.count(note) >= 2, text
    # 旧歧义文案不许回潮。
    assert "无 run_recipe/execute_code 记录）" not in text
    assert '无 ``phase="pre"`` 的 recipe_hint 记录。' not in text
    assert "见下方口径说明" in text
