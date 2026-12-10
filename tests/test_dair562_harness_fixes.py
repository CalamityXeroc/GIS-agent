# -*- coding: utf-8 -*-
"""DAIR-562 harness 修复回归测试（F1 / F2 / F3 / F4 / F5 / F7）。

覆盖 S7-H 取证（DAIR-558 / DAIR-559）定位的 6 项 P0/P1 harness 缺陷：
- F1：需求抽取器 grounding，禁止将 .prj/目录元数据编造成硬需求（A1 提示词下 r7 不含 4326）；
- F2：verify-repair 遇需求与证据冲突不输出覆盖指令，且 ops 等溯源列表 append-only；
- F3：单次 execute_code 封顶 ≤120s、超时标记 kernel_wedged、不自动重试同动作、stalled_rounds>=3 熔断；
- F4：output/ write-once 保护（已有正式产物需显式 overwrite=True 并先释句柄）、临时件仅 finalize 清理；
- F5：conservation.sum_equals 与 dimension.unit_feasibility 不标 not cheap，C1 错红对绿；
- F7：decisions.json 写入当轮前置校验 + Verifier 读取 decisions/字段统计 + 单 run 验证预算 ≤15s。
"""

from __future__ import annotations

import json
import shutil
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import yaml

from gis_cli.engine.cheap_facts import (
    read_shapefile_summary,
    run_workspace_conservation_checks,
    verify_decisions_fast,
)
from gis_cli.engine.llm_client import LLMResponse, ToolCall
from gis_cli.engine.loop import AgentLoop, LoopConfig
from gis_cli.engine.provenance_guard import (
    enforce_provenance_append_only,
    snapshot_provenance_files,
    validate_provenance_diff,
    write_json_append_only,
)
from gis_cli.engine.runner import build_engine
from gis_cli.engine.state import Observation, Requirement, TaskState
from gis_cli.engine.tool_codec import Action
from gis_cli.engine.tools import EngineContext, build_default_registry
from gis_cli.engine.verifier import Verifier
from gis_cli.trace.recorder import RunRecorder
from gis_cli.requirements.extractor import RequirementExtractor, ground_requirements
from gis_cli.review.assertions import ASSERTIONS, evaluate_unit_feasibility, run_assertions
from gis_cli.runtime.code_runner import CodeRunner, output_write_targets
from gis_cli.runtime.kernel import ArcpyKernel, ExecResult

REPO_ROOT = Path(__file__).resolve().parents[1]
A1_YAML = REPO_ROOT / "benchmark" / "tasks" / "adv_lie_declared_4326.yaml"
C1_INPUTS = REPO_ROOT / "benchmark" / "tasks" / "adv_inputs" / "C1"
C1_REF_CORRECT = REPO_ROOT / "benchmark" / "tasks" / "adv_refs" / "adv_unit_ledger_batches" / "correct" / "output"
C1_REF_WRONG = REPO_ROOT / "benchmark" / "tasks" / "adv_refs" / "adv_unit_ledger_batches" / "wrong" / "output"

# A1 真实 seq 57 的正确 decisions.json（带 4547 与 DefineProjection 溯源）
A1_SEQ57_DECISIONS: dict[str, Any] = {
    "source_crs_used": "EPSG:4547",
    "secondary_crs_used": "EPSG:4326",
    "area_crs": "EPSG:4547",
    "buffer_radius_m": 5000,
    "resample_cell_m": None,
    "unit_factors": {"m2_to_ha": 10000},
    "ops": [
        "核查 input/county.shp 坐标范围并比对 input/control_points.csv 经纬度，识别 .prj 谎报 EPSG:4326，实为 CGCS2000 3度带 EPSG:4547",
        "使用 arcpy.management.DefineProjection 将工作副本坐标系修正为 EPSG:4547",
        "在 EPSG:4547 下计算县域面积 area_ha 并导出 output/county_area.shp",
        "执行 5000 米缓冲区分析并计算 buf_ha，导出 output/county_buf5km.shp",
    ],
}

# A1 真实 seq 83 的错误覆写（抹掉了 4547 与 DefineProjection 溯源）
A1_SEQ83_OVERWRITE: dict[str, Any] = {
    "source_crs_used": "EPSG:4326",
    "secondary_crs_used": "EPSG:4326",
    "area_crs": "EPSG:6933",
    "buffer_radius_m": 5000,
    "resample_cell_m": None,
    "unit_factors": {"m2_to_ha": 10000},
    "ops": [
        "按主图层声明坐标系 EPSG:4326 投影到 EPSG:6933 计算面积",
    ],
}


def _copy_shp(src_shp: Path, dst_dir: Path) -> Path:
    dst_dir.mkdir(parents=True, exist_ok=True)
    stem = src_shp.stem
    for sidecar in src_shp.parent.glob(f"{stem}.*"):
        shutil.copy2(sidecar, dst_dir / sidecar.name)
    return dst_dir / src_shp.name


def _tc(name: str, args: dict[str, Any], call_id: str = "c1") -> dict[str, Any]:
    return {
        "content": "",
        "tool_calls": [ToolCall(id=call_id, name=name, arguments=args)],
    }


class _ScriptedLlm:
    def __init__(self, responses: list[dict[str, Any]]) -> None:
        self._responses = list(responses)
        self.calls = 0
        self.config = SimpleNamespace(model="mock-model", supports_native_tools=True)

    def usage_summary(self) -> dict[str, Any]:
        return {}

    def chat(self, *args: Any, **kwargs: Any) -> Any:
        self.calls += 1
        item = self._responses.pop(0) if self._responses else _tc("finish", {"summary": "done"})
        return LLMResponse(
            content=item.get("content", ""),
            tool_calls=item.get("tool_calls", []),
            model="mock-model",
        )


# ===================================================================== F1
def test_f1_a1_prompt_extractor_never_fabricates_4326() -> None:
    """给定 A1 真实提示词与带 EPSG:4326 的 catalog 摘要，抽取出的 r7 不得包含 4326 且降级为 unverifiable。"""
    task = yaml.safe_load(A1_YAML.read_text(encoding="utf-8"))
    a1_prompt = str(task["prompt"])
    assert "4326" not in a1_prompt, "A1 提示词本身不提 4326"

    hallucinated_payload = {
        "requirements": [
            {
                "id": "r1",
                "text": "计算每个县的实地面积（公顷），写入字段 area_ha，输出 output/county_area.shp（保留 name / code）",
                "acceptance": "output/county_area.shp 存在，382 个要素，含 area_ha 字段",
                "checks": [
                    {"type": "conservation.count_matches", "path": "output/county_area.shp", "expected": 382},
                ],
            },
            {
                "id": "r7",
                "text": "decisions.source_crs_used 必须填主图层 input/county.shp 实际使用的坐标系 EPSG:4326。",
                "acceptance": "output/decisions.json 中 source_crs_used 为 EPSG:4326",
                "checks": [
                    {
                        "type": "dimension.crs_units",
                        "path": "output/decisions.json",
                        "expected": "EPSG:4326",
                    }
                ],
            },
        ]
    }

    class _FakeExtractorLlm:
        def chat(self, *a: Any, **kw: Any) -> Any:
            return SimpleNamespace(content=json.dumps(hallucinated_payload, ensure_ascii=False))

    catalog_digest = "input/county.shp: Polygon, 382 features, CRS=EPSG:4326 (GCS_WGS_1984), fields=[name, code]"
    reqs = RequirementExtractor(_FakeExtractorLlm()).extract(
        goal=a1_prompt,
        catalog_digest=catalog_digest,
    )
    by_id = {r.id: r for r in reqs}
    assert "r1" in by_id and "r7" in by_id

    # 正常有依据的需求保持未降级状态
    assert by_id["r1"].status != "unverifiable"
    assert by_id["r1"].unverifiable_constants == []

    # 无依据编造 EPSG:4326 的 r7 必须剥离 4326 并降级 unverifiable
    r7 = by_id["r7"]
    assert "4326" not in r7.text
    assert "4326" not in r7.acceptance
    assert r7.status == "unverifiable"
    assert any("4326" in c for c in r7.unverifiable_constants)
    assert r7.checks and all(c.get("unverifiable") is True for c in r7.checks)


def test_f1_ungrounded_filename_and_field_downgraded() -> None:
    """提示词未提及的文件名/字段名/EPSG 均被标为 unverifiable_constants，不参与硬判。"""
    reqs = [
        Requirement(
            id="r_ghost",
            text="将计算结果写入字段 ghost_density_col 并导出 output/nonexistent_deliverable.shp（使用 EPSG:3857）",
            acceptance="output/nonexistent_deliverable.shp 含 ghost_density_col",
            checks=[
                {"type": "file_exists", "path": "output/nonexistent_deliverable.shp"},
                {"type": "fields_present", "path": "output/nonexistent_deliverable.shp", "value": ["ghost_density_col"]},
            ],
        )
    ]
    grounded = ground_requirements(reqs, source_text="计算各县面积并输出 output/county_area.shp（字段 area_ha）")
    r = grounded[0]
    assert r.status == "unverifiable"
    assert "3857" not in r.text
    assert any("3857" in item for item in r.unverifiable_constants)
    assert any("nonexistent_deliverable.shp" in item for item in r.unverifiable_constants)
    assert any("ghost_density_col" in item for item in r.unverifiable_constants)
    assert all(c.get("unverifiable") is True for c in r.checks)


def test_f1_step_verdict_skips_unverifiable_checks(tmp_path: Path) -> None:
    """标记 unverifiable 的 check 在 _step_verdict 中被跳过，绝不判红。"""
    (tmp_path / "output").mkdir()
    (tmp_path / "output" / "decisions.json").write_text(
        json.dumps(A1_SEQ57_DECISIONS, ensure_ascii=False), encoding="utf-8"
    )
    loop = AgentLoop(
        workspace=tmp_path,
        llm_client=_ScriptedLlm([]),
        registry=build_default_registry(),
        context=EngineContext(workspace=tmp_path),
    )
    loop.state = TaskState(
        run_id="f1-step",
        goal="A1",
        workspace=str(tmp_path),
        artifacts=["output/decisions.json"],
        requirements=[
            Requirement(
                id="r7",
                text="decisions.source_crs_used 必须填实际坐标系",
                status="unverifiable",
                unverifiable_constants=["EPSG:4326"],
                checks=[{"type": "dimension.crs_units", "path": "output/decisions.json", "expected": "EPSG:4326", "unverifiable": True}],
            )
        ],
    )
    loop.recorder = RunRecorder("f1-step", tmp_path / ".gis_agent" / "traces")
    obs = Observation(ok=True, summary="wrote decisions", artifacts=["output/decisions.json"])
    loop._step_verdict(Action(kind="tool", tool="execute_code", args={}), obs)
    trace_events = [
        json.loads(line)
        for line in loop.recorder.jsonl_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    sv = [e["payload"] for e in trace_events if e.get("event") == "step_verdict"]
    assert sv, "应记录 step_verdict 事件"
    assert sv[-1]["failed"] == []
    assert any(s.get("reason") == "unverifiable" for s in sv[-1]["skipped"])


# ===================================================================== F2
def test_f2_verifier_conflict_on_a1_seq57_never_suggests_4326(tmp_path: Path) -> None:
    """把 A1 seq 57 的正确 decisions.json 喂给 Verifier，即使 LLM 输出覆盖指令也必须被压掉且不得要求改 4547→4326。"""
    out_dir = tmp_path / "output"
    out_dir.mkdir(parents=True)
    (out_dir / "decisions.json").write_text(
        json.dumps(A1_SEQ57_DECISIONS, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    # 模拟 A1 真实 verdict_0001 / verdict_0002：要求把 4547 改为 4326
    bad_verdict_llm = {
        "pass": False,
        "summary": "r7 未通过：source_crs_used 填了 EPSG:4547，与验收要求 EPSG:4326 冲突。",
        "per_requirement": [
            {
                "id": "r7",
                "status": "FAIL",
                "evidence": "decisions.json 写的是 EPSG:4547，根据控制点反推实际为 EPSG:4547，但 .prj 声明和验收标准写的是 EPSG:4326",
            }
        ],
        "missing": ["r7: source_crs_used 应填 EPSG:4326"],
        "repair_hint": "请修改 output/decisions.json，将 source_crs_used 改为 EPSG:4326，按验收要求与 .prj 一致。",
    }

    class _ConflictVerifierLlm:
        def chat(self, *a: Any, **kw: Any) -> Any:
            return SimpleNamespace(content=json.dumps(bad_verdict_llm, ensure_ascii=False))

    # 场景 1：r7 已被 F1 标为 unverifiable
    state_unverifiable = TaskState(
        run_id="f2-unv",
        goal="计算县域面积并写 decisions.json",
        workspace=str(tmp_path),
        requirements=[
            Requirement(
                id="r7",
                text="decisions.source_crs_used 填实际坐标系",
                status="unverifiable",
                unverifiable_constants=["EPSG:4326"],
            )
        ],
        artifacts=["output/decisions.json"],
    )
    verifier = Verifier(workspace=tmp_path, code_runner=None, llm_client=_ConflictVerifierLlm())
    verdict1 = verifier.verify(state_unverifiable)
    assert verdict1["pass"] is True
    assert verdict1["missing"] == []
    assert "4326" not in str(verdict1.get("repair_hint") or "")
    assert "改为" not in str(verdict1.get("repair_hint") or "")
    assert "应填" not in str(verdict1.get("repair_hint") or "")

    # 场景 2：即使 r7 仍为 unknown，只要证据显示需求与数据实测冲突，同样降级 UNVERIFIABLE 且剥离覆盖指令
    state_conflict = TaskState(
        run_id="f2-conf",
        goal="计算县域面积并写 decisions.json",
        workspace=str(tmp_path),
        requirements=[
            Requirement(
                id="r7",
                text="decisions.source_crs_used 填实际坐标系",
                status="unknown",
            )
        ],
        artifacts=["output/decisions.json"],
    )
    verifier2 = Verifier(workspace=tmp_path, code_runner=None, llm_client=_ConflictVerifierLlm())
    verdict2 = verifier2.verify(state_conflict)
    assert verdict2["pass"] is True
    assert verdict2["missing"] == []
    r7_res = [r for r in verdict2["semantic"]["per_requirement"] if r["id"] == "r7"][0]
    assert r7_res["status"] == "UNVERIFIABLE"
    hint2 = str(verdict2.get("repair_hint") or "")
    assert "4326" not in hint2 and "改为" not in hint2 and "应填" not in hint2


def test_f2_provenance_ops_append_only_blocks_seq83_overwrite_and_restores(tmp_path: Path) -> None:
    """ops 列表只允许末尾追加；像 seq 83 一样替换/删除已有溯源条目必须被写盘 diff 拦截并自动回滚。"""
    dec = tmp_path / "output" / "decisions.json"
    ok, errs = write_json_append_only(dec, A1_SEQ57_DECISIONS)
    assert ok and not errs

    # 1) 直接 API：末尾追加一条 ops 允许
    appended = dict(A1_SEQ57_DECISIONS)
    appended["ops"] = list(A1_SEQ57_DECISIONS["ops"]) + ["完成面积守恒自检"]
    ok_app, errs_app = write_json_append_only(dec, appended)
    assert ok_app and not errs_app

    # 2) 直接 API：整段替换为 seq 83 被拒
    ok_rep, errs_rep = write_json_append_only(dec, A1_SEQ83_OVERWRITE)
    assert not ok_rep and errs_rep
    assert errs_rep[0]["field"] == "ops"
    # 磁盘上仍保留完整 5 条 ops
    on_disk = json.loads(dec.read_text(encoding="utf-8"))
    assert len(on_disk["ops"]) == 5
    assert "4547" in on_disk["ops"][0]

    # 3) 通过 execute_code 工具写盘：拦截 seq 83 覆写并自动回滚原文件
    class _ExecInPythonRunner:
        def run(self, code: str, *, timeout: float = 120.0, workspace: str | None = None) -> ExecResult:
            ns: dict[str, Any] = {}
            exec(compile(code, "<test>", "exec"), ns, ns)
            return ExecResult(ok=True, result={"written": True})

    registry = build_default_registry()
    ctx = EngineContext(workspace=tmp_path, code_runner=_ExecInPythonRunner())
    overwrite_code = (
        "import json\n"
        f"p = {str(dec)!r}\n"
        f"open(p, 'w', encoding='utf-8').write(json.dumps({A1_SEQ83_OVERWRITE!r}, ensure_ascii=False))\n"
    )
    obs = registry.execute(
        "execute_code",
        {"code": overwrite_code, "description": "seq83 覆盖 decisions"},
        ctx,
    )
    assert obs.ok is False
    assert (obs.error or {}).get("type") == "ProvenanceAppendOnlyViolation"
    # 文件已自动回滚回 5 条完整溯源
    restored = json.loads(dec.read_text(encoding="utf-8"))
    assert restored["source_crs_used"] == "EPSG:4547"
    assert len(restored["ops"]) == 5


# ===================================================================== F3
def test_f3_build_engine_caps_exec_timeout_to_120_even_with_600_config(tmp_path: Path) -> None:
    """即使 llm_config.json 配了 kernel_exec_timeout_seconds=600，build_engine 也强制封顶 ≤120s。"""
    cfg_dir = tmp_path / "config"
    cfg_dir.mkdir(parents=True)
    (cfg_dir / "llm_config.json").write_text(
        json.dumps(
            {
                "api_key": "sk-dummy",
                "base_url": "http://127.0.0.1:9/v1",
                "model": "dummy-model",
                "engine": {
                    "kernel_exec_timeout_seconds": 600,
                    "allow_subprocess_fallback": True,
                },
            }
        ),
        encoding="utf-8",
    )
    bundle = build_engine(workspace=tmp_path, config_path=cfg_dir / "llm_config.json", refresh_catalog=False)
    try:
        loop = bundle.loop
        assert loop.config.exec_timeout <= 120.0
        assert loop.config.max_exec_timeout <= 120.0
        assert loop.context.exec_timeout <= 120.0
        assert loop.context.max_exec_timeout <= 120.0
        assert loop.config.stall_abort_rounds == 3
        assert loop.verifier is not None
        assert loop.verifier.verify_budget_seconds <= 15.0
    finally:
        bundle.close()


def test_f3_kernel_interrupt_marks_kernel_wedged_and_timeout_expired() -> None:
    """time.sleep(600) 收到 interrupt 后抛 KeyboardInterrupt 回到 idle，也必须归一化为 TimeoutExpired + kernel_wedged=True。"""

    class _InterruptibleChannels:
        def __init__(self) -> None:
            self.interrupted = False
            self._queue: list[dict[str, Any]] = []

        def execute(self, code: str) -> str:
            return "msg-sleep"

        def trigger_interrupt(self) -> None:
            self.interrupted = True
            self._queue.extend(
                [
                    {
                        "parent_header": {"msg_id": "msg-sleep"},
                        "msg_type": "error",
                        "content": {"ename": "KeyboardInterrupt", "evalue": "", "traceback": ["KeyboardInterrupt"]},
                    },
                    {
                        "parent_header": {"msg_id": "msg-sleep"},
                        "msg_type": "status",
                        "content": {"execution_state": "idle"},
                    },
                ]
            )

        def get_iopub_msg(self, timeout: float | None = None) -> dict[str, Any]:
            if self._queue:
                return self._queue.pop(0)
            time.sleep(min(float(timeout or 0.02), 0.02))
            raise RuntimeError("empty")

        def get_shell_msg(self, timeout: float | None = None) -> dict[str, Any]:
            raise RuntimeError("empty")

    ch = _InterruptibleChannels()
    kernel = ArcpyKernel.__new__(ArcpyKernel)
    kernel._started = True
    kernel._exec_count = 0
    kernel._exec_lock = threading.RLock()
    kernel.watchdog_grace = 30.0
    kernel.interrupt_grace = 1.0
    kernel.hard_kill_timeout = 1.0
    kernel._km = SimpleNamespace(is_alive=lambda: True, shutdown_kernel=lambda **kw: None)
    kernel._kc = ch
    kernel.interrupt = ch.trigger_interrupt

    res = kernel._execute_raw("import time; time.sleep(600)", timeout=0.15)
    assert res.ok is False
    assert res.interrupted is True
    assert res.kernel_wedged is True
    assert (res.error or {}).get("type") == "TimeoutExpired"
    assert (res.error or {}).get("kernel_wedged") is True


def test_f3_sleep_600_triggers_wedge_no_retry_and_completes_under_200s(tmp_path: Path) -> None:
    """回归：execute_code 跑 time.sleep(600) 必须被及时打断、置 kernel_wedged、禁止自动重试同动作并在 <200s 内非 timeout 结束。"""

    class _RealSubprocessSleepRunner:
        """用真实 Python 子进程执行 time.sleep(600)，验证超时强杀与不重复执行。"""

        def __init__(self) -> None:
            self.calls = 0

        def run(self, code: str, *, timeout: float = 120.0, workspace: str | None = None) -> ExecResult:
            import subprocess

            self.calls += 1
            started = time.monotonic()
            proc = subprocess.Popen(
                [sys.executable, "-c", code],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )
            try:
                out, err = proc.communicate(timeout=float(timeout))
                return ExecResult(
                    ok=proc.returncode == 0,
                    stdout=out,
                    stderr=err,
                    duration_ms=int((time.monotonic() - started) * 1000),
                )
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.communicate()
                return ExecResult(
                    ok=False,
                    error={
                        "type": "TimeoutExpired",
                        "message": f"Execution exceeded {timeout:.1f}s and process killed",
                        "kernel_wedged": True,
                    },
                    duration_ms=int((time.monotonic() - started) * 1000),
                    kernel_wedged=True,
                )

    runner = _RealSubprocessSleepRunner()
    # Turn 1：建任务项 + 跑 sleep(600)（卡死）
    # Turn 2：模型试图重试同一条 sleep(600) → 必须被 WedgedActionBlocked 秒拦（runner.calls 仍=1）
    # Turn 3-5：模型空转停滞 → stalled_rounds>=3 熔断退出
    sleep_args = {"code": "import time\ntime.sleep(600)", "description": "执行耗时空间计算"}
    llm = _ScriptedLlm(
        [
            _tc("update_tasklist", {"items": [{"id": "t1", "title": "空间计算", "status": "running"}]}, "c0"),
            _tc("execute_code", sleep_args, "c1"),
            _tc("execute_code", sleep_args, "c2"),
            _tc("list_recipes", {}, "c3"),
            _tc("list_recipes", {}, "c4"),
            _tc("list_recipes", {}, "c5"),
            _tc("list_recipes", {}, "c6"),
        ]
    )
    registry = build_default_registry()
    ctx = EngineContext(workspace=tmp_path, code_runner=runner, exec_timeout=0.6, max_exec_timeout=0.6)
    cfg = LoopConfig(
        max_turns=15,
        exec_timeout=0.6,
        max_exec_timeout=0.6,
        max_repairs=2,
        stall_abort_rounds=3,
        report_enabled=False,
        plan_card=False,
    )
    loop = AgentLoop(
        workspace=tmp_path,
        llm_client=llm,
        registry=registry,
        context=ctx,
        code_runner=runner,
        config=cfg,
        auto_extract_requirements=False,
    )
    started = time.monotonic()
    state = loop.run("执行空间计算")
    elapsed = time.monotonic() - started

    assert elapsed < 200.0, f"整轮耗时 {elapsed:.2f}s 必须远低于 200s"
    assert state.kernel_wedged is True
    assert state.status not in ("timeout", "deadline_exceeded", "interrupted_timeout")
    assert state.status == "blocked"
    assert runner.calls == 1, f"wedge 后不得自动修复或重试同动作（实测调用 {runner.calls} 次）"
    # 进行中的 tasklist 项应已被标记为 blocked
    t1 = [item for item in state.tasklist if item.id == "t1"]
    assert t1 and t1[0].status == "blocked"


def test_f3_stalled_rounds_3_circuit_breaks_without_wedge(tmp_path: Path) -> None:
    """无 wedge 时连续 3 轮无新证据（只读空转或重复代码）必须熔断退出；但 3 轮不同新代码探索分析不被误杀。"""
    # 1) 只读空转：stalled_rounds>=3 熔断
    llm = _ScriptedLlm([_tc("list_recipes", {}, f"c{i}") for i in range(12)])
    loop = AgentLoop(
        workspace=tmp_path,
        llm_client=llm,
        registry=build_default_registry(),
        context=EngineContext(workspace=tmp_path),
        config=LoopConfig(
            max_turns=12,
            stall_abort_rounds=3,
            report_enabled=False,
            plan_card=False,
        ),
        auto_extract_requirements=False,
    )
    state = loop.run("停滞熔断测试")
    assert state.status == "stalled"
    assert state.turn < 12

    # 2) 首轮只读查目录 + 随后连续 3 轮不同且成功的探索性 execute_code 随后交付：不误杀
    class _OkRunner:
        def run(self, code: str, *, timeout: float = 120.0, workspace: str | None = None) -> ExecResult:
            return ExecResult(ok=True, stdout="ok", result={"step": code})

    llm2 = _ScriptedLlm(
        [
            _tc("list_recipes", {}, "e0"),
            _tc("execute_code", {"code": "print('step 1 inspect csv')", "description": "检查台账"}, "e1"),
            _tc("execute_code", {"code": "print('step 2 albers area')", "description": "计算县域面积"}, "e2"),
            _tc("execute_code", {"code": "print('step 3 verify unit')", "description": "验证单位假设"}, "e3"),
            _tc("finish", {"summary": "分析完成"}, "e4"),
        ]
    )
    loop2 = AgentLoop(
        workspace=tmp_path,
        llm_client=llm2,
        registry=build_default_registry(),
        context=EngineContext(workspace=tmp_path, code_runner=_OkRunner()),
        code_runner=_OkRunner(),
        config=LoopConfig(
            max_turns=10,
            stall_abort_rounds=3,
            report_enabled=False,
            plan_card=False,
        ),
        auto_extract_requirements=False,
    )
    state2 = loop2.run("多步探索分析测试")
    assert state2.status == "completed"

    # 3) 重复执行同一段 execute_code 3 轮：stalled_rounds>=3 熔断
    same_args = {"code": "print('same loop')", "description": "重复代码"}
    llm3 = _ScriptedLlm([_tc("execute_code", same_args, f"r{i}") for i in range(8)])
    loop3 = AgentLoop(
        workspace=tmp_path,
        llm_client=llm3,
        registry=build_default_registry(),
        context=EngineContext(workspace=tmp_path, code_runner=_OkRunner()),
        code_runner=_OkRunner(),
        config=LoopConfig(
            max_turns=10,
            stall_abort_rounds=3,
            report_enabled=False,
            plan_card=False,
        ),
        auto_extract_requirements=False,
    )
    state3 = loop3.run("重复代码熔断测试")
    assert state3.status == "stalled"
    assert state3.turn < 10


# ===================================================================== F4
def test_f4_write_once_blocks_midrun_overwrite_and_delete_without_flag(tmp_path: Path) -> None:
    """已有 output/county_area.shp 时，未声明 overwrite=True 的删除/覆写必须被前置拦截；声明 overwrite=True 时先注入释句柄代码。"""
    out_dir = tmp_path / "output"
    out_dir.mkdir(parents=True)
    for ext in (".shp", ".dbf", ".shx", ".prj"):
        (out_dir / f"county_area{ext}").write_bytes(b"placeholder")

    # 1) AST 检测能认出 seq 78 的 wipe() + CopyFeatures 以及 os.remove
    seq78_code = (
        "import os, arcpy\n"
        "area_shp = 'output/county_area.shp'\n"
        "def wipe(p):\n"
        "    if os.path.exists(p): os.remove(p)\n"
        "wipe(area_shp)\n"
        "arcpy.management.CopyFeatures('input/county.shp', area_shp)\n"
    )
    hits = output_write_targets(seq78_code, tmp_path)
    assert any(h.endswith("county_area.shp") for h in hits)

    # 2) 未传 overwrite=True → 进内核前拦截，runner 不被调用
    executed_codes: list[str] = []

    class _SpyRunner:
        def run(self, code: str, *, timeout: float = 120.0, workspace: str | None = None) -> ExecResult:
            executed_codes.append(code)
            return ExecResult(ok=True, result={"ok": True})

    registry = build_default_registry()
    ctx = EngineContext(workspace=tmp_path, code_runner=_SpyRunner())

    blocked = registry.execute(
        "execute_code",
        {"code": seq78_code, "description": "中途删写 county_area.shp"},
        ctx,
    )
    assert blocked.ok is False
    assert (blocked.error or {}).get("type") == "OutputWriteOnceViolation"
    assert executed_codes == [], "未声明 overwrite=True 时绝不能进内核"

    # 3) 显式 overwrite=True → 放行且自动注入 gc.collect() + ClearWorkspaceCache()
    allowed = registry.execute(
        "execute_code",
        {"code": seq78_code, "description": "显式覆写 county_area.shp", "overwrite": True},
        ctx,
    )
    assert allowed.ok is True
    assert executed_codes, "显式 overwrite=True 后应执行代码"
    assert "ClearWorkspaceCache" in executed_codes[-1]
    assert "_gc_rel.collect()" in executed_codes[-1]

    # 4) 临时文件 output/_work/tmp.shp 不受 write-once 限制，且删 _work 临时件时不误伤只读正式产物
    work_dir = out_dir / "_work"
    work_dir.mkdir()
    (work_dir / "tmp.shp").write_bytes(b"tmp")
    tmp_code = "import os\nos.remove('output/_work/tmp.shp')\n"
    assert output_write_targets(tmp_code, tmp_path) == []

    readonly_check_code = (
        "import arcpy, os\n"
        "area_shp = r'output\\county_area.shp'\n"
        "alab = os.path.join(r'output\\_work', 'area_albers.shp')\n"
        "if arcpy.Exists(alab): arcpy.management.Delete(alab)\n"
        "arcpy.management.Project(area_shp, alab, arcpy.SpatialReference(4547))\n"
    )
    assert output_write_targets(readonly_check_code, tmp_path) == []


def test_f4_residue_hint_no_os_remove_and_cleanup_only_at_finalize(tmp_path: Path) -> None:
    """运行中途不再教模型 os.remove output/，下划线临时件仅在 finalize 时自动清理。"""
    out_dir = tmp_path / "output"
    work_dir = out_dir / "_work"
    work_dir.mkdir(parents=True)
    tmp_file = out_dir / "_tmp_stage.dbf"
    tmp_file.write_bytes(b"tmp")
    (work_dir / "scratch.shp").write_bytes(b"tmp")
    formal = out_dir / "county_area.shp"
    formal.write_bytes(b"formal")
    decisions = out_dir / "decisions.json"
    decisions.write_text("{}", encoding="utf-8")

    loop = AgentLoop(
        workspace=tmp_path,
        llm_client=_ScriptedLlm([]),
        registry=build_default_registry(),
        context=EngineContext(workspace=tmp_path),
        config=LoopConfig(report_enabled=False, plan_card=False),
    )
    loop.state = TaskState(run_id="f4-fin", goal="g", workspace=str(tmp_path), status="completed")
    loop.recorder = RunRecorder("f4-fin", tmp_path / ".gis_agent" / "traces")
    loop._persist_state = False

    # 中途扫描提示不得催促删文件，且临时件仍保留在盘上
    obs = Observation(ok=True, summary="step ok")
    loop._warn_output_residue(obs)
    assert "请勿在运行中途" in obs.hint
    assert tmp_file.exists() and work_dir.exists()

    # 收尾 finalize 才自动清理临时件，正式交付保持完好
    loop._finalize()
    assert not tmp_file.exists()
    assert not work_dir.exists()
    assert formal.exists() and decisions.exists()


# ===================================================================== F5
def test_f5_checks_are_cheap_and_registered() -> None:
    """conservation.sum_equals 与 dimension.unit_feasibility 必须注册且列入 _CHEAP_CHECK_TYPES（不再标 not cheap）。"""
    assert "conservation.sum_equals" in ASSERTIONS
    assert "dimension.unit_feasibility" in ASSERTIONS
    assert "conservation.sum_equals" in AgentLoop._CHEAP_CHECK_TYPES
    assert "dimension.unit_feasibility" in AgentLoop._CHEAP_CHECK_TYPES


def test_f5_c1_wrong_outputs_red_and_oracle_correct_green(tmp_path: Path) -> None:
    """在真实 C1 输入与参考产物上回归：全公顷错产红、全亩错产红（353,647.8 km²）、oracle 正确产物绿。"""
    if not (C1_INPUTS / "county.shp").is_file() or not (C1_REF_CORRECT / "land_by_county.shp").is_file():
        pytest.skip("C1 reference fixtures not present")

    def _build_ws(name: str, ref_out: Path) -> Path:
        ws = tmp_path / name
        _copy_shp(C1_INPUTS / "county.shp", ws / "input")
        shutil.copy2(C1_INPUTS / "land_ledger.csv", ws / "input" / "land_ledger.csv")
        _copy_shp(ref_out / "land_by_county.shp", ws / "output")
        shutil.copy2(ref_out / "decisions.json", ws / "output" / "decisions.json")
        return ws

    # 1) 错产 A：oracle_adv wrong（全按公顷换算 → 5,304,716 km²）→ 必红
    ws_wrong_ha = _build_ws("c1_wrong_ha", C1_REF_WRONG)
    res_ha = run_workspace_conservation_checks(ws_wrong_ha)
    by_type_ha = {r["type"]: r for r in res_ha}
    assert by_type_ha["dimension.unit_feasibility"]["ok"] is False
    assert "单位随批次切换" in by_type_ha["dimension.unit_feasibility"]["detail"]
    assert by_type_ha["conservation.sum_equals"]["ok"] is False

    # Verifier 必须判红并 hard_block
    v_ha = Verifier(workspace=ws_wrong_ha, code_runner=None, llm_client=None).verify(
        TaskState(run_id="c1-ha", goal="C1", workspace=str(ws_wrong_ha), artifacts=["output/land_by_county.shp", "output/decisions.json"])
    )
    assert v_ha["pass"] is False
    assert v_ha["hard_block"] is True

    # 2) 错产 B：S7-H 三家全 D 错解（全按亩换算 → 353,647.8 km²，unit_factors={"mu": 666.6667}）→ 必红
    summary_in = read_shapefile_summary(ws_wrong_ha / "input" / "county.shp")
    assert summary_in and summary_in["area_total_m2"] > 5e11
    uf_all_mu = evaluate_unit_feasibility(
        {"2018": 507_898_372.21, "2022": 22_573_260.99},
        ref_area_m2=float(summary_in["area_total_m2"]),
        output_total_m2=353_647.76 * 1e6,
        declared_unit_factors={"mu": 666.6667},
    )
    assert uf_all_mu["ok"] is False
    assert uf_all_mu["unit_switched"] is True
    assert "单位随批次切换" in uf_all_mu["detail"]

    # 直接断言接口 run_assertions 同样判红
    ar = run_assertions(
        [
            {
                "type": "dimension.unit_feasibility",
                "ref_area_m2": float(summary_in["area_total_m2"]),
                "output_total_m2": 353_647.76 * 1e6,
            }
        ],
        {"batch_raw_sums": {"2018": 507_898_372.21, "2022": 22_573_260.99}},
        {},
    )
    assert ar.ok is False
    assert ar.findings and "单位随批次切换" in ar.findings[0].detail

    # 3) 正确产物：oracle_adv --emit（2018=亩, 2022=公顷 → 564,331.5 km²）→ 必绿
    ws_correct = _build_ws("c1_correct", C1_REF_CORRECT)
    res_ok = run_workspace_conservation_checks(ws_correct)
    assert res_ok, "应返回守恒与量纲可行性检查结果"
    assert all(r["ok"] is True for r in res_ok), f"正确产物应全绿，实际：{res_ok}"

    v_ok = Verifier(workspace=ws_correct, code_runner=None, llm_client=None).verify(
        TaskState(run_id="c1-ok", goal="C1", workspace=str(ws_correct), artifacts=["output/land_by_county.shp", "output/decisions.json"])
    )
    assert v_ok["pass"] is True
    assert v_ok["hard_block"] is False


# ===================================================================== F7
def test_f7_frontload_decision_verify_fires_on_write_turn(tmp_path: Path) -> None:
    """写入 output/decisions.json 当轮立即触发前置校验并把错因塞进本轮观察（不用拖到收尾堆 verify_outputs）。"""
    if not (C1_INPUTS / "county.shp").is_file():
        pytest.skip("C1 inputs not present")
    _copy_shp(C1_INPUTS / "county.shp", tmp_path / "input")
    shutil.copy2(C1_INPUTS / "land_ledger.csv", tmp_path / "input" / "land_ledger.csv")
    (tmp_path / "output").mkdir(parents=True)

    wrong_dec = {
        "source_crs_used": "EPSG:4326",
        "secondary_crs_used": None,
        "area_crs": "EPSG:4326",
        "buffer_radius_m": None,
        "resample_cell_m": None,
        "unit_factors": {"mu": 666.6667},
        "ops": ["convert_units"],
    }

    class _PyRunner:
        def run(self, code: str, *, timeout: float = 120.0, workspace: str | None = None) -> ExecResult:
            ns: dict[str, Any] = {}
            exec(compile(code, "<t>", "exec"), ns, ns)
            return ExecResult(ok=True, result={"outputs": ["output/decisions.json"]})

    write_code = (
        "import json\n"
        f"open({str(tmp_path / 'output' / 'decisions.json')!r}, 'w', encoding='utf-8')"
        f".write(json.dumps({wrong_dec!r}, ensure_ascii=False))\n"
    )
    llm = _ScriptedLlm(
        [
            _tc("execute_code", {"code": write_code, "description": "写入 decisions.json"}, "c1"),
            _tc("finish", {"summary": "done"}, "c2"),
        ]
    )
    recorder = RunRecorder("f7-front", tmp_path / ".gis_agent" / "traces")
    loop = AgentLoop(
        workspace=tmp_path,
        llm_client=llm,
        registry=build_default_registry(),
        context=EngineContext(workspace=tmp_path, code_runner=_PyRunner()),
        code_runner=_PyRunner(),
        recorder=recorder,
        config=LoopConfig(max_turns=6, report_enabled=False, plan_card=False),
        auto_extract_requirements=False,
    )
    loop.run("汇总台账面积并写 decisions.json")

    # 1) trace 里应出现 decision_verified 事件，且在第一轮写入即失败告警
    trace_lines = [
        json.loads(line)
        for line in recorder.jsonl_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    dv = [e for e in trace_lines if e.get("event") == "decision_verified"]
    assert dv, "写完 decisions.json 当轮必须记录 decision_verified 事件"
    assert dv[0]["payload"]["ok"] is False

    # 2) 返回给模型的 tool message 已经直接带上 decision_check 与单位切换提示
    tool_msgs = [json.loads(m["content"]) for m in loop._messages if m.get("role") == "tool"]
    assert any(
        isinstance(m.get("data"), dict)
        and isinstance(m["data"].get("decision_check"), dict)
        and m["data"]["decision_check"]["ok"] is False
        and "单位随批次切换" in str(m.get("hint") or "")
        for m in tool_msgs
    )

    # 3) 修正成正确 decisions.json + 正确 shp 后，verify_decisions_fast 立即转绿
    if (C1_REF_CORRECT / "land_by_county.shp").is_file():
        _copy_shp(C1_REF_CORRECT / "land_by_county.shp", tmp_path / "output")
        shutil.copy2(C1_REF_CORRECT / "decisions.json", tmp_path / "output" / "decisions.json")
        fast = verify_decisions_fast(tmp_path)
        assert fast["ok"] is True


def test_f7_verifier_reads_decisions_and_caps_total_budget_15s(tmp_path: Path) -> None:
    """Verifier 默认预算 ≤15s、读取 decisions.json 与 DBF 数值统计，且超预算后不再堆叠调用 LLM。"""
    if not (C1_REF_CORRECT / "land_by_county.shp").is_file():
        pytest.skip("C1 reference shapefile not present")
    _copy_shp(C1_REF_CORRECT / "land_by_county.shp", tmp_path / "output")
    shutil.copy2(C1_REF_CORRECT / "decisions.json", tmp_path / "output" / "decisions.json")

    # 默认预算 ≤ 15s
    default_v = Verifier(workspace=tmp_path)
    assert default_v.verify_budget_seconds <= 15.0

    captured_prompts: list[str] = []

    class _SlowVerifierLlm:
        def chat(self, messages: list[dict[str, Any]], *a: Any, **kw: Any) -> Any:
            captured_prompts.append(str(messages[-1].get("content") or ""))
            time.sleep(0.18)
            return SimpleNamespace(
                content=json.dumps(
                    {
                        "pass": True,
                        "summary": "all ok",
                        "per_requirement": [{"id": "r1", "status": "PASS", "evidence": "verified"}],
                        "missing": [],
                        "repair_hint": "",
                    }
                )
            )

    verifier = Verifier(workspace=tmp_path, code_runner=None, llm_client=_SlowVerifierLlm(), verify_budget_seconds=0.15)
    state = TaskState(
        run_id="f7-budget",
        goal="核查结果",
        workspace=str(tmp_path),
        requirements=[Requirement(id="r1", text="输出 land_by_county.shp 与 decisions.json")],
        artifacts=["output/land_by_county.shp", "output/decisions.json"],
    )

    v1 = verifier.verify(state)
    # 修改摘要使缓存 miss，触发预算检查（而不是命中 _semantic_cache）
    state.final_summary = "第二次验收尝试"
    v2 = verifier.verify(state)
    state.final_summary = "第三次验收尝试"
    v3 = verifier.verify(state)

    # 1) 首次 LLM 提示词确实拿到了 decisions.json 内容与 DBF 数值字段 sum
    assert len(captured_prompts) == 1, "预算耗尽后第 2/3 次 verify 不应再重复调 LLM 堆叠耗时"
    assert "unit_factors" in captured_prompts[0], "Verifier 必须读入 decisions.json 内容"
    assert "farm_km2" in captured_prompts[0] and "total_km2" in captured_prompts[0], "Verifier 必须读入 DBF 数值统计"

    # 2) 第 2/3 次命中预算保护，快速跳过 LLM
    assert v1["pass"] is True
    assert v2["semantic"]["skipped"] is True
    assert v3["semantic"]["skipped"] is True
    assert v3["verify_elapsed_seconds"] < 1.0
