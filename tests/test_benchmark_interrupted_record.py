# -*- coding: utf-8 -*-
"""DAIR-473 A：被外层 timeout 硬杀也要落一条 record。

DAIR-472 的第 1/6 条真 run（`gis14_am_task4a_density_migration`）trace 里有
95 轮 / 2688.4s，但 `benchmark/reports/` 下没有任何 record —— 那条 run 直接
从统计里消失，`max_turns` 分子被稀释。

根因是 Git Bash 的 GNU `timeout` 对原生 Windows Python 走 TerminateProcess：
Python 的 SIGTERM 处理器**不会执行**（实测：脚本里装了 handler，`timeout 3`
仍然 exit 124、handler 一行没跑）。所以只能边跑边落盘：文件一开始就是
`interrupted_timeout` 口径，正常收尾时删掉换成正式 report。

这里用 `Popen.kill()`（Windows 上就是 TerminateProcess，与 `timeout` 等价）
验三件事：

1. 被硬杀之后 `*_interrupted.json` 还在，含 turns / duration / status；
2. 断言未评估被如实标出（`assertions_evaluated=false`），不伪造通过；
3. 正常收尾 `finish()` 会把心跳文件删掉（正式 report 接管）。
"""

from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

_REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_REPO / "benchmark"))

import runner  # noqa: E402  (benchmark/runner.py)


#: 子进程：起一个 InterruptedRecord，把 turns 一路推到 1000，然后一直挂着等被杀。
_CHILD = """
import sys, time
from pathlib import Path

repo = Path(sys.argv[1])
sys.path.insert(0, str(repo / "benchmark"))
import runner

runner.PARTIAL_HEARTBEAT_SECONDS = 0.05
record = runner.InterruptedRecord(Path(sys.argv[2]), "gis14_fake_long_task", "假长任务")
record.start()
for turn in range(1, 100000):
    record.turns = turn
    time.sleep(0.02)
"""


def _wait_for_turns(path: Path, minimum: int, timeout: float = 30.0) -> dict:
    """等到心跳文件里的 turns >= minimum（有界轮询，不 sleep 固定时长）。"""
    deadline = time.time() + timeout
    last: dict = {}
    while time.time() < deadline:
        if path.exists():
            try:
                last = json.loads(path.read_text(encoding="utf-8"))
            except (json.JSONDecodeError, OSError):
                last = {}
            if int(last.get("turns") or 0) >= minimum:
                return last
        time.sleep(0.05)
    raise AssertionError(f"心跳文件没长到 turns>={minimum}: {last}")


def test_hard_kill_leaves_interrupted_record(tmp_path: Path):
    report_dir = tmp_path / "reports"
    proc = subprocess.Popen(
        [sys.executable, "-c", _CHILD, str(_REPO), str(report_dir)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    try:
        files = list(report_dir.glob("*_interrupted.json"))
        # 文件名在 start() 里就定下来了，等它出现
        deadline = time.time() + 30
        while not files and time.time() < deadline:
            time.sleep(0.05)
            files = list(report_dir.glob("*_interrupted.json"))
        assert files, "起跑就该有 interrupted 心跳文件"
        path = files[0]
        assert path.name.startswith("gis14_fake_long_task_")
        assert path.name.endswith("_interrupted.json")

        _wait_for_turns(path, 3)
    finally:
        proc.kill()  # TerminateProcess：与 Git Bash 的 timeout 等价，Python 侧没有收尾机会
        proc.wait(timeout=30)

    record = json.loads(path.read_text(encoding="utf-8"))
    assert record["status"] == "interrupted_timeout"
    assert record["task_id"] == "gis14_fake_long_task"
    assert int(record["turns"]) >= 3
    assert float(record["duration_seconds"]) > 0
    assert record["assertions"] == [] and record["assertions_evaluated"] is False
    assert record["assertions_total"] == 0 and record["success"] is False
    assert record["report_path"] == str(path)


def test_finish_removes_heartbeat_file(tmp_path: Path):
    report_dir = tmp_path / "reports"
    record = runner.InterruptedRecord(report_dir, "gis14_fake_task", "假任务")
    record.start()
    assert record.path.exists()
    record.finish()
    assert not record.path.exists(), "正常收尾要删掉心跳文件，否则会多算一条 interrupted"


def test_heartbeat_picks_up_turn_events(tmp_path: Path):
    """``on_event`` 必须吃 ``turn`` 事件：被硬杀时 turns 只能从心跳里拿。"""
    report_dir = tmp_path / "reports"
    record = runner.InterruptedRecord(report_dir, "gis14_fake_task", "假任务")
    record.on_event("turn", {"turn": 7})
    record.on_event("tool_result", {"tool": "execute_code"})
    record.on_event("turn", {"turn": 5})  # 乱序也不许回退
    assert record.turns == 7


def _wait_until(path: Path, predicate, what: str, timeout: float = 30.0) -> dict:
    """等到心跳文件满足 predicate（有界轮询）。"""
    deadline = time.time() + timeout
    last: dict = {}
    while time.time() < deadline:
        if path.exists():
            try:
                last = json.loads(path.read_text(encoding="utf-8"))
            except (json.JSONDecodeError, OSError):
                last = {}
            if predicate(last):
                return last
        time.sleep(0.05)
    raise AssertionError(f"{what} 没发生，最后一次读到: {last}")


def test_heartbeat_survives_path_trace_provider(tmp_path: Path):
    """DAIR-476：trace_provider 返回 ``pathlib.Path`` 时心跳不能死。

    真实现场：record 起跑时 ``trace_provider`` 还是 None（bundle 未构建），第 1 次
    心跳正常；bundle 建好后 provider 指向 ``recorder.jsonl_path``（WindowsPath），
    第 2 次心跳在 ``json.dumps`` 里抛 ``TypeError``，而 ``_write`` 只 ``except OSError``
    → 线程带着异常退出，文件永远停在第一次心跳（turns=0 / duration=10.0 /
    trace=null / usage={}），DAIR-473 的「边跑边落心跳」只做到了头 10 秒。

    Path 必须降级成字符串，且第 2、3 次心跳之后 turns / duration 仍在增长。
    """
    old_interval = runner.PARTIAL_HEARTBEAT_SECONDS
    runner.PARTIAL_HEARTBEAT_SECONDS = 0.05
    record = runner.InterruptedRecord(tmp_path, "gis14_fake_task", "假任务")
    record.usage_provider = lambda: {"prompt_tokens": 120, "completion_tokens": 8}
    try:
        record.start()  # 第 1 次心跳：provider 还是 None（与真实现场一致）
        first = json.loads(record.path.read_text(encoding="utf-8"))
        record.trace_provider = lambda: tmp_path / "run_fake.jsonl"  # Path，不是 str
        record.turns = 4
        second = _wait_until(
            record.path,
            lambda d: int(d.get("turns") or 0) >= 4
            and float(d.get("duration_seconds") or 0) > float(first["duration_seconds"]),
            "第 2 次心跳（provider 已换成 Path）",
        )
        assert record._thread is not None and record._thread.is_alive(), (
            "心跳线程被序列化异常打死了"
        )
        assert isinstance(second["trace"], str), f"trace 必须是字符串: {second['trace']!r}"
        assert second["trace"].endswith("run_fake.jsonl")
        assert second["usage"] == {"prompt_tokens": 120, "completion_tokens": 8}

        record.turns = 9
        third = _wait_until(
            record.path,
            lambda d: int(d.get("turns") or 0) >= 9
            and float(d.get("duration_seconds") or 0) > float(second["duration_seconds"]),
            "第 3 次心跳（turns/duration 继续增长）",
        )
        assert third["trace"] == second["trace"]
    finally:
        record.finish()
        runner.PARTIAL_HEARTBEAT_SECONDS = old_interval
