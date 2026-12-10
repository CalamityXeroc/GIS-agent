# -*- coding: utf-8 -*-
"""``benchmark/runner.py`` 的 stdout 编码（DAIR-550）。

compare.py 起 ``runner.py`` 子进程时 stdout 是文件/管道，Python 用 locale 编码
（中文 Windows 上是 gbk）；``trap_4326_area_buffer`` 的任务名里带 ``米²``（``\\xb2``），
gbk 编不出 → ``print`` 抛 ``UnicodeEncodeError`` → 整格被判 ``runner_error``。
用 ``PYTHONIOENCODING=gbk`` 把环境钉死，红/绿两个方向都验。
"""

from __future__ import annotations

import io
import os
import subprocess
import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_REPO / "benchmark"))

import runner  # noqa: E402  (benchmark/runner.py)

_SCRIPT = """
import sys
sys.path.insert(0, {bench!r})
import runner

if sys.argv[1:] != ["--no-fix"]:
    runner._force_utf8_stdout()
print("=== [trap_4326_area_buffer] 米² ===")
"""


def _run(tmp_path: Path, *extra: str) -> tuple[int, bytes, str]:
    script = tmp_path / "print_task_name.py"
    script.write_text(_SCRIPT.format(bench=str(_REPO / "benchmark")), encoding="utf-8")
    out = tmp_path / "out.txt"
    env = dict(os.environ, PYTHONIOENCODING="gbk")
    with open(out, "wb") as handle:
        proc = subprocess.run(
            [sys.executable, str(script), *extra],
            cwd=str(_REPO),
            stdout=handle,
            stderr=subprocess.PIPE,
            env=env,
            timeout=120,
        )
    return proc.returncode, out.read_bytes(), proc.stderr.decode("utf-8", "replace")


def test_gbk_stdout_crashes_without_fix(tmp_path):
    """红：不重配 stdout 时，gbk 编不出 ``²``，整轮跑崩（复现 DAIR-550 的 runner_error）。"""
    rc, data, err = _run(tmp_path, "--no-fix")
    assert rc != 0
    assert "UnicodeEncodeError" in err and "gbk" in err
    assert data == b""


def test_force_utf8_stdout_survives_gbk_task_name(tmp_path):
    """绿：``_force_utf8_stdout()`` 之后同样一行 print 正常输出 UTF-8。"""
    rc, data, err = _run(tmp_path)
    assert rc == 0, err
    assert "米²" in data.decode("utf-8")


def test_runner_main_reconfigures_stdout(monkeypatch):
    """``main()`` 必须自己调一次 —— compare.py 起的是 ``python runner.py`` 子进程。"""
    calls: list[int] = []
    monkeypatch.setattr(runner, "_force_utf8_stdout", lambda: calls.append(1))
    monkeypatch.setattr(runner.sys, "argv", ["runner.py", "--task", "__dair550_missing_task__"])
    monkeypatch.setattr(runner.sys, "stdout", io.StringIO())
    assert runner.main() == 0
    assert calls == [1]
