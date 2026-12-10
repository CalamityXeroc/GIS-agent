# -*- coding: utf-8 -*-
"""超时必须真结束内核进程，且总耗时不超预算（DAIR-470）。

DAIR-469 真 run（`79612dc4`）turn 31 的 ``execute_code(timeout_seconds=400)``
花了 **1019.4s**。拆开看是 3 段：

- 03:36:58→03:37:52 首次执行 53s（真报错，不是超时）；
- 03:37:52→03:45:22 修复重跑 450s（= 400s 超时 + 硬杀）；
- 03:45:22→03:53:58 修复重跑 516s（同上，含内核冷启动）。

也就是说单次执行本身在 400s+15s 内就被硬杀了，17 分钟是**修复循环给每次重跑
重新计一份 400s**。这里同时验两件事：

1. ``_execute_raw`` 超时后硬杀内核进程，并在 ``timeout + grace`` 内返回；
2. 修复循环与首次执行共用一个墙钟预算，不会把 400s 的调用重跑成 1019s。
"""

from __future__ import annotations

import threading
import time
from types import SimpleNamespace

import pytest

from gis_cli.engine.repair import CodeRepairer
from gis_cli.engine.state import Observation
from gis_cli.runtime.code_runner import CodeRunner
from gis_cli.runtime.kernel import ArcpyKernel, KernelTimeout


# --------------------------------------------------------------- 内核超时路径
class _WedgedChannels:
    """永远不回 idle 的通道替身（模拟卡在原生调用里的内核）。"""

    def execute(self, code: str) -> str:
        return "msg-1"

    def get_iopub_msg(self, timeout=None):
        time.sleep(min(float(timeout or 0.01), 0.02))  # 别忙等烧 CPU
        raise RuntimeError("no iopub message")

    def get_shell_msg(self, timeout=None):
        raise RuntimeError("no shell message")

    def stop_channels(self) -> None:
        pass


def _wedged_kernel() -> tuple[ArcpyKernel, list[bool]]:
    killed: list[bool] = []

    class _Km:
        def shutdown_kernel(self, now=False, restart=False):
            killed.append(bool(now))

        def is_alive(self) -> bool:
            return False

    kernel = ArcpyKernel.__new__(ArcpyKernel)
    kernel._started = True
    kernel._exec_count = 0
    kernel._exec_lock = threading.RLock()
    kernel.watchdog_grace = 30.0  # 让 watchdog 晚于超时路径，测的是超时路径自己
    kernel.interrupt_grace = 0.05
    kernel.hard_kill_timeout = 1.0
    kernel._km = _Km()
    kernel._kc = _WedgedChannels()
    kernel.interrupt = lambda: None
    return kernel, killed


def test_timeout_hard_kills_the_process_within_budget():
    kernel, killed = _wedged_kernel()
    started = time.monotonic()
    with pytest.raises(KernelTimeout):
        kernel._execute_raw("while True: pass", timeout=0.5)
    elapsed = time.monotonic() - started

    assert killed == [True], "超时必须硬杀内核进程（shutdown_kernel(now=True)）"
    assert kernel._km is None and kernel._kc is None, "杀完必须清句柄，否则下一次 start() 会留僵尸"
    assert kernel._started is False
    assert elapsed <= 0.5 * 1.2, f"超时总开销 {elapsed:.2f}s 超出 timeout×1.2"


def test_hard_kill_is_bounded_when_shutdown_itself_wedges():
    """``shutdown_kernel`` 自己卡住时不能把预算又撑破一次。"""

    class _SlowKm:
        def shutdown_kernel(self, now=False, restart=False):
            time.sleep(5.0)

    kernel = ArcpyKernel.__new__(ArcpyKernel)
    kernel.hard_kill_timeout = 0.2
    started = time.monotonic()
    assert kernel._hard_kill_bounded(_SlowKm()) is False
    assert time.monotonic() - started < 1.0


def test_code_runner_surfaces_kernel_timeout_as_timeoutexpired():
    runner = CodeRunner.__new__(CodeRunner)
    runner.exec_timeout = 1.0
    runner.allow_subprocess_fallback = False
    runner.last_backend = "kernel"
    runner.workspace = "."

    class _Kernel:
        def execute(self, code, *, timeout, workspace):
            raise KernelTimeout(
                "Execution exceeded 1.0s and did not stop after interrupt; kernel process killed"
            )

    runner._ensure_kernel = lambda: _Kernel()
    result = runner.run("x = 1", timeout=1.0)

    assert result.ok is False
    assert (result.error or {}).get("type") == "TimeoutExpired"


# --------------------------------------------------------------- 修复共用预算
class _HangingRunner:
    """每次执行都吃满自己拿到的 timeout（模拟卡住的内核）。"""

    def __init__(self) -> None:
        self.timeouts: list[float] = []

    def run(self, code, timeout=None, workspace=None):
        self.timeouts.append(float(timeout or 0.0))
        time.sleep(min(float(timeout or 0.0), 5.0))
        # 每次错误文案不同：否则修复侧「同一指纹只修一次」会先一步停下，
        # 测不到预算本身
        return SimpleNamespace(
            ok=False,
            stdout="",
            stderr="",
            result=None,
            error={"type": "TimeoutExpired", "message": f"did not stop after interrupt #{len(self.timeouts)}"},
            display_images=[],
        )


class _FakeLlm:
    def chat(self, *a, **kw):
        return SimpleNamespace(content='{"thought": "t", "code": "print(1)", "give_up": false}')


def _failed() -> Observation:
    return Observation(ok=False, summary="执行失败", error={"type": "TimeoutExpired", "message": "x"})


def _repairer(runner: _HangingRunner) -> CodeRepairer:
    return CodeRepairer(
        llm_client=_FakeLlm(),
        code_runner=runner,
        max_attempts=4,
        llm_budget_seconds=1.0,
        max_repair_seconds=600.0,
        min_attempt_seconds=0.05,
    )


def test_repair_attempts_share_one_wall_clock_budget():
    """400s 的预算不能被重跑成 3×400s（DAIR-469 的 1019.4s）。"""
    runner = _HangingRunner()
    budget = 0.5
    started = time.monotonic()
    obs, _, attempts = _repairer(runner).run(
        intent="d",
        code="x",
        observation=_failed(),
        timeout=budget,
        deadline=started + budget,
    )
    elapsed = time.monotonic() - started

    assert obs.ok is False
    assert len(attempts) == 1, "第一次就吃满了预算，不该再开第二轮"
    assert elapsed <= budget * 1.2, f"修复总耗时 {elapsed:.2f}s 超出预算×1.2"
    assert max(runner.timeouts) <= budget + 0.01, "单次重跑不许超过剩余预算"


def test_without_deadline_each_attempt_gets_the_full_timeout():
    """对照组：没有 deadline 时同一段代码会被重跑 4 次 —— 正是要修的形状。"""
    runner = _HangingRunner()
    budget = 0.15
    started = time.monotonic()
    _repairer(runner).run(intent="d", code="x", observation=_failed(), timeout=budget)
    elapsed = time.monotonic() - started

    assert len(runner.timeouts) == 4
    assert elapsed > budget * 3, "旧行为：每个 attempt 各算一份 timeout"


def test_loop_gives_repair_the_same_step_budget(tmp_path):
    """``timeout_seconds`` 是整步预算：修复拿到的是同一个 deadline，不是新的一份。"""
    captured: dict = {}

    class _Repairer:
        def run(self, **kw):
            captured.update(kw)
            return (Observation(ok=False, summary="x"), "c", [])

    class _Registry:
        def execute(self, tool, args, ctx):
            return Observation(ok=False, summary="fail", error={"type": "E", "message": "m"})

    loop = _loop(tmp_path, _Repairer(), _Registry())
    action = SimpleNamespace(
        kind="tool", tool="execute_code",
        args={"code": "x", "timeout_seconds": 400, "description": "d"},
        parse_error=None,
    )

    started = time.monotonic()
    loop._run_code_with_repair(action)

    assert captured["timeout"] == 400.0
    deadline = captured["deadline"]
    assert deadline is not None
    assert abs((deadline - started) - 400.0) < 5.0, "deadline 必须从首次执行前算起"


def _loop(tmp_path, repairer, registry):
    from gis_cli.engine.loop import AgentLoop

    loop = AgentLoop.__new__(AgentLoop)
    loop.repairer = repairer
    loop.config = SimpleNamespace(exec_timeout=600.0)
    loop.context = SimpleNamespace(exec_timeout=600.0, max_exec_timeout=0.0)
    loop.workspace = tmp_path
    loop.state = SimpleNamespace(goal="g", add_artifact=lambda p: None)
    loop.recorder = SimpleNamespace(record=lambda *a, **k: None)
    loop._emit = lambda *a, **k: None
    loop._recipes_digest = lambda text: ""
    loop._catalog_digest = lambda: ""
    loop.use_error_memory = False
    loop.catalog = None
    loop._check_workspace_hygiene = lambda obs: None
    loop._collect_design_note = lambda obs: None
    loop.registry = registry
    return loop


def test_execute_code_step_is_bounded_even_when_every_run_hangs(tmp_path):
    """整步预算的端到端复现：首次执行 + 修复重跑都“卡满”，总耗时不超预算×1.2。

    旧行为就是 DAIR-469 的 1019.4s：首次执行 + 每轮修复各拿一份 timeout。
    """
    budget = 0.5
    runner = _HangingRunner()

    class _Registry:
        def execute(self, tool, args, ctx):
            time.sleep(budget * 0.6)  # 首次执行卡掉 60% 预算
            return Observation(
                ok=False, summary="执行失败", error={"type": "TimeoutExpired", "message": "#0"}
            )

    loop = _loop(tmp_path, _repairer(runner), _Registry())
    action = SimpleNamespace(
        kind="tool", tool="execute_code",
        args={"code": "x", "timeout_seconds": budget, "description": "d"},
        parse_error=None,
    )
    started = time.monotonic()
    obs = loop._run_code_with_repair(action)
    elapsed = time.monotonic() - started

    assert obs.ok is False
    assert elapsed <= budget * 1.2, f"整步耗时 {elapsed:.2f}s 超出 {budget}×1.2"
    assert max(runner.timeouts) <= budget * 0.4 + 0.05, "重跑只拿剩下的时间"


# ------------------------------------------------ 挂死超时不进修复循环（DAIR-473 D）
_WEDGED = (
    "[TimeoutExpired] Execution exceeded 566.1s and did not stop after interrupt; "
    "kernel process killed"
)


def _code_action(code: str = "x", timeout_seconds: float = 600) -> SimpleNamespace:
    return SimpleNamespace(
        kind="tool",
        tool="execute_code",
        args={"code": code, "timeout_seconds": timeout_seconds, "description": "d"},
        parse_error=None,
    )


def test_wedged_kernel_timeout_skips_repair_loop(tmp_path):
    """内核挂死（did not stop）是「这步不能这么跑」，不是代码写错：不再修一遍。

    DAIR-472 实测：`seq 16` 566.1s 超时后进修复循环，整步墙钟 663.6s（全 run 58%），
    最后还是同一条 TimeoutExpired —— 修复循环只多烧了 97s。
    """

    class _Repairer:
        def __init__(self) -> None:
            self.calls = 0

        def run(self, **kw):
            self.calls += 1
            raise AssertionError("挂死超时不该再进修复循环")

    class _Registry:
        def execute(self, tool, args, ctx):
            return Observation(
                ok=False,
                summary=f"代码执行失败: {_WEDGED}",
                error={"type": "TimeoutExpired", "message": _WEDGED},
            )

    repairer = _Repairer()
    loop = _loop(tmp_path, repairer, _Registry())

    observation = loop._run_code_with_repair(_code_action())

    assert observation.ok is False, "失败语义不变"
    assert repairer.calls == 0


def test_ordinary_code_error_still_goes_to_repair(tmp_path):
    """对照组：普通代码错误照旧进修复循环（repair 语义没动）。"""

    class _Repairer:
        def __init__(self) -> None:
            self.calls = 0

        def run(self, **kw):
            self.calls += 1
            return (Observation(ok=False, summary="还是错"), "c", [])

    class _Registry:
        def execute(self, tool, args, ctx):
            return Observation(
                ok=False,
                summary="代码执行失败: [RuntimeError] 字段不存在",
                error={"type": "RuntimeError", "message": "字段不存在"},
            )

    repairer = _Repairer()
    loop = _loop(tmp_path, repairer, _Registry())

    loop._run_code_with_repair(_code_action())

    assert repairer.calls == 1
