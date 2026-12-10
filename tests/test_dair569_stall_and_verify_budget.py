# -*- coding: utf-8 -*-
"""DAIR-569 P0 / P1 回归测试。

覆盖：
- P0（F3 stall 熔断写盘识别修复）：
  1. execute_code 仅 print、不调 set_result，但在 output/ 写出新 .shp/.json → 账本必须
     new_artifacts > 0、ok_executions > 0、stalled_rounds 清零，不得误触发 stall_circuit_breaker；
  2. CodeRepairer 修复成功且未调 set_result 时同样通过磁盘 diff 补登记新产物；
  3. 过程/临时件（_work/、tmp_*、*_copy.shp）与对已有产物的重复覆写不得旁路 F3 stall 熔断；
  4. stall_novel_exec_grace 可配置并与「本轮是否新增 output 文件」联动清零，且 wedge 后仍严格熔断；
  5. ProgressLedger 与 TaskState.add_artifact 对相对/绝对路径去重归一化。
- P1（B2 verify_outputs 耗时 ≤15s 预算纳管与结构优化）：
  1. Verifier 纯 Python 快速结构体检（.shp/.json/.csv）零内核往返、剔除 _work/ 与伴生 .dbf、
     去重相对/绝对路径使 finish 命中 _structural_cache、_VERIFY_CODE 不含 MakeFeatureLayer；
  2. structural_check 与 semantic_check 共享同一实时累计 verify_budget_seconds（不再在 finally 才结算）；
  3. 即使验证预算耗尽跳过 LLM，确定性检查（空要素 / C1 守恒与量纲）仍严格判红不引入假绿；
  4. read_prj_crs 正确解析常见中国坐标系与 UTM WKT，且不误抓内层 AUTHORITY；
  5. 紧预算 verify 调用在未显式配置 verify 思考档位时自动降为 low。
"""

from __future__ import annotations

import json
import shutil
import struct
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from gis_cli.engine.cheap_facts import read_prj_crs
from gis_cli.engine.llm_client import EngineLLMClient, EngineLLMConfig, LLMResponse, ToolCall
from gis_cli.engine.loop import AgentLoop, LoopConfig
from gis_cli.engine.progress import ProgressLedger
from gis_cli.engine.repair import CodeRepairer
from gis_cli.engine.runner import build_engine
from gis_cli.engine.state import Observation, Requirement, TaskState
from gis_cli.engine.tool_codec import Action
from gis_cli.engine.tools import (
    EngineContext,
    build_default_registry,
    discover_output_artifacts,
)
from gis_cli.engine.verifier import Verifier, _VERIFY_CODE
from gis_cli.runtime.kernel import ExecResult
from gis_cli.trace.recorder import RunRecorder

REPO_ROOT = Path(__file__).resolve().parents[1]
C1_INPUTS = REPO_ROOT / "benchmark" / "tasks" / "adv_inputs" / "C1"
C1_REF_CORRECT = (
    REPO_ROOT / "benchmark" / "tasks" / "adv_refs" / "adv_unit_ledger_batches" / "correct" / "output"
)
C1_REF_WRONG = (
    REPO_ROOT / "benchmark" / "tasks" / "adv_refs" / "adv_unit_ledger_batches" / "wrong" / "output"
)

CGCS2000_4547_WKT = (
    'PROJCS["CGCS2000_3_Degree_GK_CM_114E",'
    'GEOGCS["GCS_China_Geodetic_Coordinate_System_2000",'
    'DATUM["D_China_Geodetic_Coordinate_System_2000",'
    'SPHEROID["CGCS2000",6378137.0,298.257222101]],'
    'PRIMEM["Greenwich",0.0],UNIT["Degree",0.0174532925199433]],'
    'PROJECTION["Gauss_Kruger"],PARAMETER["False_Easting",500000.0],'
    'PARAMETER["False_Northing",0.0],PARAMETER["Central_Meridian",114.0],'
    'PARAMETER["Scale_Factor",1.0],PARAMETER["Latitude_Of_Origin",0.0],'
    'UNIT["Meter",1.0]]'
)

WGS84_WKT = (
    'GEOGCS["GCS_WGS_1984",DATUM["D_WGS_1984",'
    'SPHEROID["WGS_1984",6378137.0,298.257223563]],'
    'PRIMEM["Greenwich",0.0],UNIT["Degree",0.017453292519943295]]'
)


def _write_minimal_polygon_shp(
    shp_path: Path,
    *,
    num_features: int = 2,
    prj_wkt: str | None = CGCS2000_4547_WKT,
) -> Path:
    """用纯 Python 写一个合法的最小 Polygon shapefile（.shp + .shx + .dbf + 可选 .prj）。"""
    shp_path.parent.mkdir(parents=True, exist_ok=True)
    records = bytearray()
    for idx in range(1, num_features + 1):
        x0 = 500000.0 + idx * 1000.0
        y0 = 3500000.0
        ring = [
            (x0, y0),
            (x0 + 1000.0, y0),
            (x0 + 1000.0, y0 + 1000.0),
            (x0, y0 + 1000.0),
            (x0, y0),
        ]
        rec_body = bytearray()
        rec_body += struct.pack("<i", 5)  # Polygon
        rec_body += struct.pack("<4d", x0, y0, x0 + 1000.0, y0 + 1000.0)
        rec_body += struct.pack("<ii", 1, len(ring))  # 1 part, 5 points
        rec_body += struct.pack("<i", 0)  # part start 0
        for px, py in ring:
            rec_body += struct.pack("<dd", px, py)
        content_words = len(rec_body) // 2
        records += struct.pack(">ii", idx, content_words)
        records += rec_body

    total_len_words = (100 + len(records)) // 2
    xmin = 501000.0 if num_features else 0.0
    ymin = 3500000.0 if num_features else 0.0
    xmax = (500000.0 + (num_features + 1) * 1000.0) if num_features else 0.0
    ymax = 3501000.0 if num_features else 0.0
    header = struct.pack(
        ">iiiiiii", 9994, 0, 0, 0, 0, 0, total_len_words
    ) + struct.pack("<ii4d4d", 1000, 5, xmin, ymin, xmax, ymax, 0.0, 0.0, 0.0, 0.0)
    shp_path.write_bytes(bytes(header) + bytes(records))
    shp_path.with_suffix(".shx").write_bytes(bytes(header))

    # 最小 DBF：1 个数值字段 area_ha（12 字节）
    hdr_len = 32 + 32 + 1
    rec_len = 1 + 12
    dbf = bytearray()
    dbf += struct.pack("<BBBBIHH20x", 3, 26, 12, 10, num_features, hdr_len, rec_len)
    fname = b"area_ha".ljust(11, b"\x00")
    dbf += fname + b"N" + b"\x00" * 4 + struct.pack("<BB14x", 12, 2)
    dbf += b"\x0d"
    for _ in range(num_features):
        dbf += b" " + f"{100.0:12.2f}".encode("ascii")
    dbf += b"\x1a"
    shp_path.with_suffix(".dbf").write_bytes(bytes(dbf))

    if prj_wkt is not None:
        shp_path.with_suffix(".prj").write_text(prj_wkt, encoding="utf-8")
    return shp_path


def _copy_shp(src_shp: Path, dst_dir: Path) -> Path:
    dst_dir.mkdir(parents=True, exist_ok=True)
    for sidecar in src_shp.parent.glob(f"{src_shp.stem}.*"):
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


class _PrintOnlyPyRunner:
    """在当前进程执行 Python 代码，刻意不设 result（模拟模型只 print、不调 set_result）。"""

    def __init__(self) -> None:
        self.calls = 0

    def run(self, code: str, *, timeout: float = 120.0, workspace: str | None = None) -> ExecResult:
        self.calls += 1
        ns: dict[str, Any] = {"WORKSPACE": workspace or "."}
        exec(compile(code, "<print-only-test>", "exec"), ns, ns)
        return ExecResult(ok=True, stdout="printed ok", result=None, duration_ms=5)


# ===================================================================== P0
def test_p0_execute_code_print_only_writes_shp_registers_artifact_and_clears_stall(tmp_path: Path) -> None:
    """复现 DAIR-569 A1 r2：execute_code 只 print 不调 set_result，写出 output/*.shp 必须记 new_artifacts>0 且不熔断。"""
    out_dir = tmp_path / "output"
    out_dir.mkdir(parents=True)

    def _make_shp_code(fname: str) -> str:
        target = str(out_dir / fname)
        return (
            "from pathlib import Path\n"
            f"p = Path({target!r})\n"
            "p.parent.mkdir(parents=True, exist_ok=True)\n"
            "p.write_bytes(b'shp-bytes')\n"
            "p.with_suffix('.dbf').write_bytes(b'dbf-bytes')\n"
            "p.with_suffix('.shx').write_bytes(b'shx-bytes')\n"
            "p.with_suffix('.prj').write_text('GEOGCS[\"GCS_WGS_1984\"]', encoding='utf-8')\n"
            "print('wrote', p)\n"
        )

    dec_code = (
        "import json\n"
        "from pathlib import Path\n"
        f"Path({str(out_dir / 'decisions.json')!r}).write_text("
        "json.dumps({'source_crs_used': 'EPSG:4547', 'ops': ['define 4547']}, ensure_ascii=False), encoding='utf-8')\n"
        "print('wrote decisions')\n"
    )

    # 刻意把 stall_novel_exec_grace 压低到 2，证明不是靠宽限硬撑，而是靠磁盘写盘识别清零 stall！
    llm = _ScriptedLlm(
        [
            _tc("execute_code", {"code": "print('probe 1')", "description": "探查坐标"}, "c1"),
            _tc("execute_code", {"code": "print('probe 2')", "description": "反推CRS"}, "c2"),
            _tc("execute_code", {"code": _make_shp_code("county_area.shp"), "description": "写 county_area.shp"}, "c3"),
            _tc("execute_code", {"code": "print('probe 3')", "description": "检查范围"}, "c4"),
            _tc("execute_code", {"code": "print('probe 4')", "description": "检查四角"}, "c5"),
            _tc("execute_code", {"code": _make_shp_code("county_buf5km.shp"), "description": "写 county_buf5km.shp"}, "c6"),
            _tc("execute_code", {"code": dec_code, "description": "写 decisions.json"}, "c7"),
            _tc("finish", {"summary": "三项产物全部写盘完成"}, "c8"),
        ]
    )
    runner = _PrintOnlyPyRunner()
    recorder = RunRecorder("dair569-p0-a1r2", tmp_path / ".gis_agent" / "traces")
    loop = AgentLoop(
        workspace=tmp_path,
        llm_client=llm,
        registry=build_default_registry(),
        context=EngineContext(workspace=tmp_path, code_runner=runner),
        code_runner=runner,
        recorder=recorder,
        config=LoopConfig(
            max_turns=12,
            stall_abort_rounds=3,
            stall_novel_exec_grace=2,
            report_enabled=False,
            plan_card=False,
        ),
        auto_extract_requirements=False,
    )
    state = loop.run("计算县域面积和 5km 缓冲区")

    assert state.status == "completed", f"写盘成功不应被误杀，实际 status={state.status} error={state.error}"
    events = [
        json.loads(line)
        for line in recorder.jsonl_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert not any(e.get("event") == "stall_circuit_breaker" for e in events), "不应触发 stall 熔断"

    ledgers = [e["payload"] for e in events if e.get("event") == "progress_ledger"]
    # Turn 3（写 county_area.shp）和 Turn 6（写 county_buf5km.shp）必须 new_artifacts>=1 & stalled_rounds==0
    by_turn = {item["turn"]: item for item in ledgers}
    assert by_turn[3]["new_artifacts"] == 1 and by_turn[3]["ok_executions"] >= 1 and by_turn[3]["stalled_rounds"] == 0
    assert by_turn[6]["new_artifacts"] == 1 and by_turn[6]["ok_executions"] >= 1 and by_turn[6]["stalled_rounds"] == 0
    assert by_turn[7]["new_artifacts"] == 1 and by_turn[7]["stalled_rounds"] == 0

    # 伴生 .dbf 不应被当成独立产物登记
    artifact_names = [Path(a).name.lower() for a in state.artifacts]
    assert "county_area.shp" in artifact_names
    assert "county_buf5km.shp" in artifact_names
    assert "decisions.json" in artifact_names
    assert "county_area.dbf" not in artifact_names
    assert "county_buf5km.dbf" not in artifact_names


def test_p0_repair_success_discovers_disk_outputs_without_set_result(tmp_path: Path) -> None:
    """自动修复成功但修复代码仅 print 未调 set_result 时，同样补登记新写盘产物。"""
    out_shp = tmp_path / "output" / "repaired.shp"
    fix_code = (
        "from pathlib import Path\n"
        f"p = Path({str(out_shp)!r})\n"
        "p.parent.mkdir(parents=True, exist_ok=True)\n"
        "p.write_bytes(b'ok')\n"
        "print('fixed')\n"
    )

    class _FixLlm:
        def chat(self, *args: Any, **kwargs: Any) -> Any:
            return LLMResponse(
                content=json.dumps({"thought": "fix path", "code": fix_code, "give_up": False}),
                model="mock",
            )

    repairer = CodeRepairer(llm_client=_FixLlm(), code_runner=_PrintOnlyPyRunner(), max_attempts=2)
    repaired_obs, _code, attempts = repairer.run(
        intent="输出 repaired.shp",
        code="raise RuntimeError('boom')",
        observation=Observation(ok=False, summary="boom", error={"type": "RuntimeError", "message": "boom"}),
        workspace=str(tmp_path),
    )
    assert repaired_obs.ok is True
    assert len(attempts) == 1
    assert any(Path(a).name == "repaired.shp" for a in repaired_obs.artifacts)


def test_p0_temp_files_and_repeated_overwrite_do_not_bypass_stall_breaker(tmp_path: Path) -> None:
    """临时中间文件与对已有文件的重复覆写不得被判为持续新进展，F3 熔断必须正常触发。"""
    out_dir = tmp_path / "output"
    out_dir.mkdir(parents=True)

    # 场景 1：每轮只写 _work/ 临时件或 *_copy.shp 过程件 → new_artifacts=0 → 熔断
    tmp_codes = [
        f"from pathlib import Path\np = Path({str(out_dir / '_work' / f'step_{i}.shp')!r})\np.parent.mkdir(parents=True, exist_ok=True)\np.write_bytes(b'tmp')\n"
        for i in range(6)
    ]
    llm_temp = _ScriptedLlm(
        [_tc("execute_code", {"code": code, "description": f"写临时件 {i}"}, f"t{i}") for i, code in enumerate(tmp_codes)]
    )
    loop_temp = AgentLoop(
        workspace=tmp_path,
        llm_client=llm_temp,
        registry=build_default_registry(),
        context=EngineContext(workspace=tmp_path, code_runner=_PrintOnlyPyRunner()),
        code_runner=_PrintOnlyPyRunner(),
        config=LoopConfig(
            max_turns=10,
            stall_abort_rounds=3,
            stall_novel_exec_grace=1,
            report_enabled=False,
            plan_card=False,
        ),
        auto_extract_requirements=False,
    )
    st_temp = loop_temp.run("只写临时件空转")
    assert st_temp.status == "stalled"
    assert st_temp.turn < 10

    # 场景 2：第 1 轮创建 output/fixed.shp 后，后续 4 轮反复 overwrite 同一文件（不调 set_result）→ 必须熔断
    ws2 = tmp_path / "ws_overwrite"
    (ws2 / "output").mkdir(parents=True)
    fixed_path = ws2 / "output" / "fixed.shp"
    overwrite_code = (
        "from pathlib import Path\n"
        f"Path({str(fixed_path)!r}).write_bytes(b'same-target')\n"
        "print('rewrote')\n"
    )
    llm_ow = _ScriptedLlm(
        [
            _tc("execute_code", {"code": overwrite_code, "description": "创建 fixed.shp", "overwrite": True}, "w0"),
            _tc("execute_code", {"code": overwrite_code, "description": "重复覆写 1", "overwrite": True}, "w1"),
            _tc("execute_code", {"code": overwrite_code, "description": "重复覆写 2", "overwrite": True}, "w2"),
            _tc("execute_code", {"code": overwrite_code, "description": "重复覆写 3", "overwrite": True}, "w3"),
            _tc("execute_code", {"code": overwrite_code, "description": "重复覆写 4", "overwrite": True}, "w4"),
        ]
    )
    loop_ow = AgentLoop(
        workspace=ws2,
        llm_client=llm_ow,
        registry=build_default_registry(),
        context=EngineContext(workspace=ws2, code_runner=_PrintOnlyPyRunner()),
        code_runner=_PrintOnlyPyRunner(),
        config=LoopConfig(
            max_turns=10,
            stall_abort_rounds=3,
            stall_novel_exec_grace=8,
            report_enabled=False,
            plan_card=False,
        ),
        auto_extract_requirements=False,
    )
    st_ow = loop_ow.run("重复覆写同一产物")
    assert st_ow.status == "stalled", f"重复覆写同一产物必须触发 stall 熔断，实际 {st_ow.status}"
    assert st_ow.turn == 4  # Turn 1 新建（stall=0），Turn 2/3/4 连续 3 轮无进展 → Turn 4 熔断


def test_p0_stall_novel_exec_grace_configurable_and_resets_on_new_output(tmp_path: Path) -> None:
    """stall_novel_exec_grace 可配置：设为 2 时 2 次侦查后连续 3 轮无证据才熔断；默认 8 可撑过 6 轮侦查。"""
    # 1) 设为 2：前 2 轮只读侦查计为证据，随后连续 3 轮无证据 → 第 5 轮熔断
    ws1 = tmp_path / "grace2"
    (ws1 / "output").mkdir(parents=True)
    llm1 = _ScriptedLlm(
        [_tc("execute_code", {"code": f"print('step {i}')", "description": f"探查 {i}"}, f"g{i}") for i in range(6)]
    )
    loop1 = AgentLoop(
        workspace=ws1,
        llm_client=llm1,
        registry=build_default_registry(),
        context=EngineContext(workspace=ws1, code_runner=_PrintOnlyPyRunner()),
        code_runner=_PrintOnlyPyRunner(),
        config=LoopConfig(max_turns=10, stall_abort_rounds=3, stall_novel_exec_grace=2, report_enabled=False, plan_card=False),
        auto_extract_requirements=False,
    )
    st1 = loop1.run("紧宽限测试")
    assert st1.status == "stalled"
    # 预算 2：Turn 1/2 计为证据（stalled_rounds=0），Turn 3/4/5 连续无证据 → Turn 5 熔断
    assert st1.turn == 5

    # 2) 默认/配置 8：模拟 A1 r1 连续 6 轮不同 CRS 反推脚本，第 7 轮落盘 output/county_area.shp → 清零后顺利完成
    ws2 = tmp_path / "grace8"
    (ws2 / "output").mkdir(parents=True)
    write_code = (
        "from pathlib import Path\n"
        f"Path({str(ws2 / 'output' / 'county_area.shp')!r}).write_bytes(b'ok')\n"
        "print('done')\n"
    )
    llm2 = _ScriptedLlm(
        [_tc("execute_code", {"code": f"print('crs probe {i}')", "description": f"CRS 反推 {i}"}, f"p{i}") for i in range(6)]
        + [
            _tc("execute_code", {"code": write_code, "description": "写出 county_area.shp"}, "p6"),
            _tc("finish", {"summary": "完成"}, "p7"),
        ]
    )
    loop2 = AgentLoop(
        workspace=ws2,
        llm_client=llm2,
        registry=build_default_registry(),
        context=EngineContext(workspace=ws2, code_runner=_PrintOnlyPyRunner()),
        code_runner=_PrintOnlyPyRunner(),
        config=LoopConfig(max_turns=12, stall_abort_rounds=3, stall_novel_exec_grace=8, report_enabled=False, plan_card=False),
        auto_extract_requirements=False,
    )
    st2 = loop2.run("6 轮 CRS 反推后写盘")
    assert st2.status == "completed"
    assert loop2._progress.stalled_rounds == 0


def test_p0_readonly_investigation_then_first_repeat_does_not_trip_breaker(tmp_path: Path) -> None:
    """复现 DAIR-570 B2 r1：连续 4 轮只读 CRS 侦查后第 5 轮重复上一轮代码，不得立即熔断。

    旧实现把「本轮是否新代码」当成单轮豁免：侦查链把 stalled_rounds 顶到 4，
    一次重复（或一次失败）就 ≥3 直接熔断。新实现把预算内的只读侦查计为证据，
    熔断只按「连续 3 轮无证据」判定。
    """
    ws = tmp_path / "b2"
    (ws / "output").mkdir(parents=True)
    out_shp = ws / "output" / "pop_by_county.shp"
    write_code = (
        "from pathlib import Path\n"
        f"Path({str(out_shp)!r}).write_bytes(b'shp')\n"
        "print('written')\n"
    )
    llm = _ScriptedLlm(
        [
            _tc("execute_code", {"code": "print('check prj 1')", "description": "查 .prj"}, "b1"),
            _tc("execute_code", {"code": "print('check prj 2')", "description": "候选投影 1"}, "b2"),
            _tc("execute_code", {"code": "print('check prj 3')", "description": "候选投影 2"}, "b3"),
            _tc("execute_code", {"code": "print('check prj 4')", "description": "修正 DefineProjection"}, "b4"),
            # 与上一轮完全相同的代码（真实 trace 里 sha1 一致）
            _tc("execute_code", {"code": "print('check prj 4')", "description": "重复上一轮"}, "b5"),
            _tc("execute_code", {"code": write_code, "description": "写出 pop_by_county.shp"}, "b6"),
            _tc("finish", {"summary": "完成"}, "b7"),
        ]
    )
    recorder = RunRecorder("dair569-b2-repeat", tmp_path / ".gis_agent" / "traces")
    loop = AgentLoop(
        workspace=ws,
        llm_client=llm,
        registry=build_default_registry(),
        context=EngineContext(workspace=ws, code_runner=_PrintOnlyPyRunner()),
        code_runner=_PrintOnlyPyRunner(),
        recorder=recorder,
        config=LoopConfig(
            max_turns=12,
            stall_abort_rounds=3,
            stall_novel_exec_grace=8,
            report_enabled=False,
            plan_card=False,
        ),
        auto_extract_requirements=False,
    )
    st = loop.run("缺 .prj 的村级层反推坐标系后分摊人口")
    assert st.status == "completed", f"侦查后的首次重复不应熔断，实际 status={st.status} error={st.error}"
    assert st.turn == 7
    events = [
        json.loads(line)
        for line in recorder.jsonl_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert not any(e.get("event") == "stall_circuit_breaker" for e in events)
    by_turn = {e["payload"]["turn"]: e["payload"] for e in events if e.get("event") == "progress_ledger"}
    # Turn 1–4 侦查计为探索证据（stalled_rounds 恒 0）；Turn 5 重复代码 → 只记 1 轮无证据
    for turn in (1, 2, 3, 4):
        assert by_turn[turn]["exploration_credits"] == 1
        assert by_turn[turn]["stalled_rounds"] == 0
    assert by_turn[5]["exploration_credits"] == 0
    assert by_turn[5]["stalled_rounds"] == 1
    assert by_turn[6]["new_artifacts"] == 1 and by_turn[6]["stalled_rounds"] == 0


def test_p0_exploration_budget_exhausted_still_trips_breaker(tmp_path: Path) -> None:
    """探索预算耗尽后，继续换写法的只读空转必须在连续 3 轮无证据时熔断（不得无限续命）。"""
    ws = tmp_path / "budget0"
    (ws / "output").mkdir(parents=True)
    llm = _ScriptedLlm(
        [_tc("execute_code", {"code": f"print('probe {i}')", "description": f"换写法 {i}"}, f"x{i}") for i in range(6)]
    )
    loop = AgentLoop(
        workspace=ws,
        llm_client=llm,
        registry=build_default_registry(),
        context=EngineContext(workspace=ws, code_runner=_PrintOnlyPyRunner()),
        code_runner=_PrintOnlyPyRunner(),
        config=LoopConfig(
            max_turns=12,
            stall_abort_rounds=3,
            stall_novel_exec_grace=1,
            report_enabled=False,
            plan_card=False,
        ),
        auto_extract_requirements=False,
    )
    st = loop.run("只读空转")
    assert st.status == "stalled"
    # 预算 1：Turn 1 计为证据，Turn 2/3/4 连续无证据 → Turn 4 熔断
    assert st.turn == 4


def test_p0_progress_ledger_and_state_dedup_relative_and_absolute_paths(tmp_path: Path) -> None:
    """同一产物以相对路径与绝对路径先后登记时，ProgressLedger 与 TaskState 均不得重复计数。"""
    state = TaskState(run_id="dedup", goal="g", workspace=str(tmp_path))
    abs_path = str((tmp_path / "output" / "county_area.shp").resolve())
    state.add_artifact(abs_path)
    state.add_artifact("output/county_area.shp")
    assert len(state.artifacts) == 1

    ledger = ProgressLedger()
    r1 = ledger.observe(1, [], state)
    assert r1.new_artifacts == 1
    # 即使外部强行 append 另一种写法，账本仍识别为同一产物
    state.artifacts.append("output/county_area.shp")
    r2 = ledger.observe(2, [], state)
    assert r2.new_artifacts == 0


def test_p0_build_engine_wires_stall_novel_exec_grace_from_config(tmp_path: Path) -> None:
    """build_engine 正确透传 stall_novel_exec_grace（含显式 0 值）。"""
    cfg_dir = tmp_path / "config"
    cfg_dir.mkdir(parents=True)
    cfg = cfg_dir / "llm_config.json"
    cfg.write_text(
        json.dumps(
            {
                "api_key": "sk-dummy",
                "base_url": "http://127.0.0.1:9/v1",
                "model": "dummy",
                "engine": {"stall_novel_exec_grace": 0},
            }
        ),
        encoding="utf-8",
    )
    bundle = build_engine(workspace=tmp_path, config_path=cfg, refresh_catalog=False)
    try:
        assert bundle.loop.config.stall_novel_exec_grace == 0
    finally:
        bundle.close()


# ===================================================================== P1
def test_p1_verifier_fast_structural_skips_arcpy_filters_work_and_hits_cache_on_finish(tmp_path: Path) -> None:
    """P1：标准 shp/json 走纯 Python 毫秒级结构体检（0 内核调用），过滤 _work/ 与伴生 .dbf，finish 命中缓存。"""
    out = tmp_path / "output"
    work = out / "_work"
    work.mkdir(parents=True)

    shp = _write_minimal_polygon_shp(out / "county_area.shp", num_features=3, prj_wkt=CGCS2000_4547_WKT)
    _write_minimal_polygon_shp(work / "inter.shp", num_features=5, prj_wkt=CGCS2000_4547_WKT)
    dec = out / "decisions.json"
    dec.write_text(json.dumps({"source_crs_used": "EPSG:4547", "ops": ["define 4547"]}), encoding="utf-8")

    # _discover_outputs 必须排除 _work/ 与伴生 .dbf
    discovered_names = [Path(p).name for p in discover_output_artifacts(tmp_path)]
    assert "county_area.shp" in discovered_names
    assert "decisions.json" in discovered_names
    assert "county_area.dbf" not in discovered_names
    assert "inter.shp" not in discovered_names

    # _VERIFY_CODE 不再使用会拖慢且有挂死风险的 MakeFeatureLayer
    assert "MakeFeatureLayer" not in _VERIFY_CODE

    class _FailIfCalledRunner:
        def __init__(self) -> None:
            self.calls = 0

        def run(self, code: str, *, timeout: float = 120.0, workspace: str | None = None) -> ExecResult:
            self.calls += 1
            raise AssertionError("标准 shp/json/平铺目录不应调用 ArcPy 内核")

    runner = _FailIfCalledRunner()
    verifier = Verifier(workspace=tmp_path, code_runner=runner, llm_client=None, verify_budget_seconds=15.0)
    state = TaskState(
        run_id="p1-fast",
        goal="测试快速结构体检",
        workspace=str(tmp_path),
        artifacts=[
            str(work / "inter.shp"),  # 模拟 B2_r1 seq 21 把 _work/ 塞进 state.artifacts
            str(shp),
            "output/county_area.shp",  # 模拟相对/绝对重复登记
            str(dec),
        ],
    )
    v1 = verifier.verify(state)
    assert runner.calls == 0
    assert v1["pass"] is True
    assert v1["verify_elapsed_seconds"] >= 0.0
    assert "verify_breakdown" in v1 and "structural_s" in v1["verify_breakdown"]
    assert len(v1["structural"]) == 2, f"应只体检正式交付 shp + decisions.json，实际：{v1['structural']}"
    shp_rec = [r for r in v1["structural"] if r["path"].endswith("county_area.shp")][0]
    assert shp_rec["kind"] == "ShapeFile"
    assert shp_rec["crs_name"] == "CGCS2000_3_Degree_GK_CM_114E"
    assert shp_rec["wkid"] == 4547
    assert shp_rec["feature_count"] == 3
    assert shp_rec["geometry_valid"] is True
    assert "area_ha" in shp_rec["field_stats"]
    assert pytest.approx(shp_rec["field_stats"]["area_ha"]["sum"], rel=1e-4) == 300.0

    # 模拟 finish 再次登记相对路径后复验：缓存键必须完全命中
    state.artifacts.append("output/county_area.shp")
    state.artifacts.append("output/decisions.json")
    cache_size_before = len(verifier._structural_cache)
    v2 = verifier.verify(state)
    assert v2["pass"] is True
    assert len(verifier._structural_cache) == cache_size_before, "finish 重复验同一批产物应命中 _structural_cache"


def test_p1_structural_and_semantic_share_live_verify_budget(tmp_path: Path) -> None:
    """structural_check 耗时实时计入单 run 验收预算，语义段必须扣除已耗时间；预算耗尽后直接跳过 LLM。"""
    out = tmp_path / "output"
    out.mkdir(parents=True)
    # 栅格需要走 code_runner，用来验证 ArcPy 结构体检耗时是否实时扣除自同一预算
    tif = out / "dem.tif"
    tif.write_bytes(b"fake-tif")

    runner_timeouts: list[float] = []

    class _SlowRasterRunner:
        def __init__(self, delay: float) -> None:
            self.delay = delay
            self.calls = 0

        def run(self, code: str, *, timeout: float = 120.0, workspace: str | None = None) -> ExecResult:
            self.calls += 1
            runner_timeouts.append(float(timeout))
            time.sleep(self.delay)
            return ExecResult(
                ok=True,
                result={"records": [{"path": str(tif), "exists": True, "kind": "RasterDataset"}]},
            )

    llm_budgets: list[float | None] = []

    class _SpyLlm:
        def chat(self, messages: list[dict[str, Any]], **kwargs: Any) -> Any:
            llm_budgets.append(kwargs.get("budget_seconds"))
            return SimpleNamespace(
                content=json.dumps(
                    {
                        "pass": True,
                        "per_requirement": [{"id": "r1", "status": "PASS", "evidence": "ok"}],
                        "missing": [],
                        "repair_hint": "",
                    }
                )
            )

    # 场景 1：总预算 0.50s，structural 耗 ~0.22s → 传给 LLM 的 budget_seconds 必须明显小于 0.30s（非完整 0.50s）
    v1 = Verifier(
        workspace=tmp_path,
        code_runner=_SlowRasterRunner(0.22),
        llm_client=_SpyLlm(),
        verify_budget_seconds=0.50,
    )
    st1 = TaskState(
        run_id="b1",
        goal="g",
        workspace=str(tmp_path),
        requirements=[Requirement(id="r1", text="输出 dem.tif")],
        artifacts=[str(tif)],
    )
    res1 = v1.verify(st1)
    assert res1["pass"] is True
    assert runner_timeouts and runner_timeouts[-1] <= 0.50
    assert llm_budgets and llm_budgets[-1] is not None
    assert llm_budgets[-1] < 0.35, f"语义段未扣除 structural 已耗时间：budget={llm_budgets[-1]}"
    assert res1["verify_elapsed_seconds"] >= 0.20, "首次 verify 就必须汇报真实已耗时（非 0.0）"

    # 场景 2：总预算 0.30s，structural 耗 ~0.35s（超预算）→ semantic_check 当次即跳过，不调 LLM
    llm_budgets.clear()
    slow2 = _SlowRasterRunner(0.35)
    v2 = Verifier(
        workspace=tmp_path,
        code_runner=slow2,
        llm_client=_SpyLlm(),
        verify_budget_seconds=0.30,
    )
    res2 = v2.verify(st1)
    assert slow2.calls == 1
    assert llm_budgets == [], "structural 已耗尽总预算时，semantic_check 不得再发起 LLM 请求"
    assert res2["semantic"]["skipped"] is True


def test_p1_deterministic_checks_still_block_when_budget_exhausted(tmp_path: Path) -> None:
    """即使验证预算已耗尽（跳过 LLM 语义验收），空要素与守恒/量纲必检断言仍必须判红，不引入假绿。"""
    out = tmp_path / "output"
    empty_shp = _write_minimal_polygon_shp(out / "empty.shp", num_features=0, prj_wkt=WGS84_WKT)

    v = Verifier(workspace=tmp_path, code_runner=None, llm_client=object(), verify_budget_seconds=15.0)
    # 模拟预算已耗尽
    v._verify_elapsed_seconds = 20.0
    res = v.verify(
        TaskState(
            run_id="empty",
            goal="g",
            workspace=str(tmp_path),
            requirements=[Requirement(id="r1", text="输出非空面")],
            artifacts=[str(empty_shp)],
        )
    )
    assert res["semantic"]["skipped"] is True
    assert res["pass"] is False, "预算耗尽时 0 要素产物仍必须判红"
    assert any("0 要素" in p for p in res["problems"])

    # 若 C1 错产夹具存在，预算耗尽时守恒/量纲硬门禁同样必红且 hard_block=True
    if (C1_INPUTS / "county.shp").is_file() and (C1_REF_WRONG / "land_by_county.shp").is_file():
        ws_c1 = tmp_path / "c1_wrong_exhausted"
        _copy_shp(C1_INPUTS / "county.shp", ws_c1 / "input")
        shutil.copy2(C1_INPUTS / "land_ledger.csv", ws_c1 / "input" / "land_ledger.csv")
        _copy_shp(C1_REF_WRONG / "land_by_county.shp", ws_c1 / "output")
        shutil.copy2(C1_REF_WRONG / "decisions.json", ws_c1 / "output" / "decisions.json")

        vc1 = Verifier(workspace=ws_c1, code_runner=None, llm_client=object(), verify_budget_seconds=15.0)
        vc1._verify_elapsed_seconds = 20.0
        res_c1 = vc1.verify(
            TaskState(
                run_id="c1-ex",
                goal="C1",
                workspace=str(ws_c1),
                requirements=[Requirement(id="r1", text="按批次单位汇总")],
                artifacts=["output/land_by_county.shp", "output/decisions.json"],
            )
        )
        assert res_c1["pass"] is False
        assert res_c1["hard_block"] is True


def test_p1_read_prj_crs_parses_standard_wkt_and_ignores_inner_authority(tmp_path: Path) -> None:
    """纯 Python .prj 解析器准确识别中国常用投影/地理系与顶层 AUTHORITY，不误抓内层 SPHEROID/GEOGCS 码。"""
    # 1) CGCS2000 3度带 CM 114E（无 AUTHORITY）
    p4547 = tmp_path / "a.shp"
    p4547.with_suffix(".prj").write_text(CGCS2000_4547_WKT, encoding="utf-8")
    assert read_prj_crs(p4547) == ("CGCS2000_3_Degree_GK_CM_114E", 4547)

    # 2) GCS_WGS_1984
    p4326 = tmp_path / "b.shp"
    p4326.with_suffix(".prj").write_text(WGS84_WKT, encoding="utf-8")
    assert read_prj_crs(p4326) == ("GCS_WGS_1984", 4326)

    # 3) 内层含 AUTHORITY["EPSG","4326"] 但外层是自定义投影（无顶层 AUTHORITY）→ 不得误报 4326
    custom_wkt = (
        'PROJCS["Custom_Local_Albers",'
        'GEOGCS["WGS 84",DATUM["WGS_1984",SPHEROID["WGS 84",6378137,298.257223563,AUTHORITY["EPSG","7030"]]],'
        'AUTHORITY["EPSG","4326"]],'
        'PROJECTION["Albers_Conic_Equal_Area"],UNIT["Meter",1.0]]'
    )
    pcustom = tmp_path / "c.shp"
    pcustom.with_suffix(".prj").write_text(custom_wkt, encoding="utf-8")
    name, wkid = read_prj_crs(pcustom)
    assert name == "Custom_Local_Albers"
    assert wkid != 4326 and wkid != 7030

    # 4) 顶层带 AUTHORITY["EPSG","4526"]
    top_auth = custom_wkt[:-1] + ',AUTHORITY["EPSG","4526"]]'
    ptop = tmp_path / "d.shp"
    ptop.with_suffix(".prj").write_text(top_auth, encoding="utf-8")
    assert read_prj_crs(ptop)[1] == 4526

    # 5) 缺少 .prj → ("Unknown", 0)
    assert read_prj_crs(tmp_path / "no_prj.shp") == ("Unknown", 0)


def test_p1_llm_client_lowers_verify_effort_under_tight_budget() -> None:
    """紧预算（≤20s）verify 调用默认将全局 medium 降为 low，但尊重显式 verify 覆盖配置。"""
    captured: list[dict[str, Any]] = []

    class _FakeCompletions:
        def create(self, **kwargs: Any) -> Any:
            captured.append(dict(kwargs))
            msg = SimpleNamespace(content='{"pass": true}', tool_calls=None, reasoning_content="")
            choice = SimpleNamespace(message=msg, finish_reason="stop")
            return SimpleNamespace(choices=[choice], usage=None, model=kwargs.get("model", "m"))

    cfg = EngineLLMConfig(
        model="deepseek-v4.1-flash",
        api_key="k",
        api_base="http://127.0.0.1:9/v1",
        reasoning_effort="medium",
        reasoning_effort_by_task={"agent": "low"},
        stream=False,
    )
    client = EngineLLMClient(cfg)
    client._client = SimpleNamespace(chat=SimpleNamespace(completions=_FakeCompletions()))

    client.chat([{"role": "user", "content": "hi"}], task_type="verify", budget_seconds=14.0)
    assert captured[-1].get("extra_body") == {"reasoning_effort": "low"}

    # 显式指定 verify 档位时不得覆盖
    cfg2 = EngineLLMConfig(
        model="deepseek-v4.1-flash",
        api_key="k",
        api_base="http://127.0.0.1:9/v1",
        reasoning_effort="medium",
        reasoning_effort_by_task={"agent": "low", "verify": "high"},
        stream=False,
    )
    client2 = EngineLLMClient(cfg2)
    client2._client = SimpleNamespace(chat=SimpleNamespace(completions=_FakeCompletions()))
    client2.chat([{"role": "user", "content": "hi"}], task_type="verify", budget_seconds=14.0)
    assert captured[-1].get("extra_body") == {"reasoning_effort": "high"}
