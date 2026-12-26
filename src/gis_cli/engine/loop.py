# -*- coding: utf-8 -*-
"""The engine loop: bounded observe -> decide -> act with code self-repair.

The loop keeps an explicit, user-visible task list, but unlike the legacy
plan-then-execute engine the model sees every observation and can change
course. GIS work is done through ``execute_code``; failures are repaired with
the real traceback and the real data schema.
"""

from __future__ import annotations

import gc
import json
import logging
import math
import os
import shutil
import struct
import time
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from ..trace.recorder import RunRecorder, new_run_id
from .cheap_facts import run_workspace_conservation_checks, verify_decisions_fast, workspace_fact
from .llm_client import LLMError, LLMTimeoutError
from .progress import STALL_ROUNDS, ProgressLedger, is_noise_artifact
from .repair import CodeRepairer
from .state import Observation, Requirement, TaskState
from .task_graph import TaskGraph
from .tool_codec import Action, AutoCodec, Protocol
from .tools import (
    diff_created_output_artifacts,
    discover_output_artifacts,
    snapshot_output_artifacts,
)

logger = logging.getLogger(__name__)

_ROAD_NETWORK_FIELD_MARKERS: frozenset[str] = frozenset(
    {"oneway", "f_zlev", "t_zlev", "zlev", "z_level", "speed_kmh"}
)


def _read_dbf_field_names(dbf_path: Path) -> set[str]:
    """轻量只读解析 Shapefile 同名 .dbf 文件头字段名（小写集合，单文件 <1ms，零外部依赖）。"""
    names: set[str] = set()
    try:
        with dbf_path.open("rb") as fh:
            hdr = fh.read(32)
            if len(hdr) < 32:
                return names
            header_len = struct.unpack("<H", hdr[8:10])[0]
            body_len = min(max(0, header_len - 32), 65536)
            if body_len < 32:
                return names
            buf = fh.read(body_len)
    except OSError:
        return names
    pos = 0
    while pos + 32 <= len(buf):
        if buf[pos] == 0x0D:
            break
        raw_name = buf[pos : pos + 11].split(b"\x00", 1)[0]
        if raw_name:
            try:
                field_name = raw_name.decode("utf-8").strip().lower()
            except UnicodeDecodeError:
                field_name = raw_name.decode("gbk", errors="ignore").strip().lower()
            if field_name:
                names.add(field_name)
        pos += 32
    return names


@dataclass
class LoopConfig:
    """Runtime knobs for the agent loop."""

    max_turns: int = 60
    max_repairs: int = 0
    #: 单次失败允许的总修复时长（墙钟秒）。修不好就该回主循环换思路。
    max_repair_seconds: float = 120.0
    #: 成功后要不要把这次运行沉淀成配方：
    #: ``suggest``（默认，只提示不调模型）/ ``auto``（后台蒸馏）/ ``off``。
    #: 默认不自动：网关抖动时多一次 LLM 往返会把成功路径拖慢。
    distill_after_success: str = "suggest"
    exec_timeout: float = 120.0
    #: 单工具执行硬上限（秒，DAIR-562 F3）；0 = 不额外封顶。
    max_exec_timeout: float = 120.0
    #: 连续无新证据达到该轮数即触发熔断终止（DAIR-562 F3：stalled_rounds >= 3）；<=0 表示关闭。
    stall_abort_rounds: int = 3
    #: 无 wedge 时，每个「有真实进展」的周期内最多把多少次「新代码/新只读探索 + 成功执行 + 无产物」
    #: 的探索计为证据（W7-3：默认 35，预算耗尽后仍按连续 stalled_rounds 严格熔断）。
    #: 设为 0 表示只读侦查一律不算证据；任何新产物/覆写更新/断言检查/清单变化/finish 都会重置预算。
    stall_novel_exec_grace: int = 35
    #: system prompt 里最多列多少个技能（每个约 120 字符）。P1-0 默认 8，full 模式恢复 40。
    skills_max: int = 8
    #: 是否扫描宿主机全局技能目录（~/.agents/skills 等）；默认 False 避免无关技能噪音。
    skills_include_global: bool = False
    #: 是否在 system prompt 展开全量 47 配方表；默认 False 仅给紧凑索引，设为 True 恢复完整表。
    prompt_include_recipe_catalog: bool = False
    #: 是否在 system prompt 注入推荐配方链；默认 False（计划卡 _build_plan_card 不受影响）。
    prompt_include_recipe_plan: bool = False
    #: execute_code 命中高分配方时是否改写 observation.hint（S6-A 事后提示）；默认 False，仅记 recipe_miss。
    recipe_miss_hint: bool = False
    #: auto_extract_requirements="auto" 时的长目标字符阈值（达标或传入 doc_paths 才触发 Turn-0 提取）。
    auto_extract_min_goal_chars: int = 1200
    #: 工具面口径（"slim" | "full"），写入 state.metadata 与 system_prompt trace 供 A/B 审计。
    tool_surface: str = "slim"
    tool_protocol: str = "auto"
    context_soft_limit_tokens: int = 120_000
    keep_recent_messages: int = 24
    #: 图片块按固定成本估算 token（不能按 base64 字符串长度算）
    image_token_cost: int = 1_500
    #: 压缩滞回：超过软上限后要多出一截才压（避免在阈值上反复抖动）
    compact_hysteresis: float = 1.2
    #: 待压缩的消息至少这么多条才值一次 LLM 往返
    compact_min_messages: int = 8
    max_finish_rejections: int = 3
    #: 挂在 system prompt 最前面的身份说明。子代理用它声明「你是子代理、
    #: 内核共享、ask_user 不可用」；主代理留空。
    role_preamble: str = ""
    verbose: bool = False
    max_diagnosis_turns: int = 3
    escalate_after_failures: int = 2
    #: 一轮里最多并发几个**只读**工具（catalog_query / read_file …）。
    #: 1 = 完全串行（旧行为）。只并连续的只读动作，写操作与 execute_code 仍串行。
    max_parallel_readonly: int = 3
    # 整跑截止时间：网关半死不活时，单轮 LLM 调用可能反复重试几十分钟，
    # 若无总截止，一次 run 会整夜空转（实测 11.7h/22 轮）。到时后置 deadline_exceeded。
    run_deadline_seconds: float = 7200.0
    #: 单次 LLM 调用被硬墙钟打断后允许连续重试几轮；超过就按 llm_unavailable 收尾。
    #: DAIR-593 实测一次调用挂死 22 分钟、trace 零事件：必须让它有界且可重试。
    llm_timeout_retries: int = 2
    #: 执行前打印 5 行计划卡（P0-3）。非交互时只打印不拦截；闸门由调用方注入。
    plan_card: bool = True
    #: 计划卡上的合规标记。只写提示，不做判定（判定在 P1）。
    plan_compliance: str = "未送审，仅内部使用（不做合规判定）"
    #: 「e 修改」最多改几轮：改到第 3 次还在改，说明该重新描述任务，不是改卡。
    plan_max_revisions: int = 3

    #: 验收通过后自动生成成果包（单文件 HTML + PDF，P0-4）。
    #: 关掉只影响成果包，不影响验收与产物登记。
    report_enabled: bool = True

    #: 确定性空间物理与守恒硬门禁（DAIR-564 §3.1，默认开启，<2s，0 LLM token）。
    invariant_gate_enabled: bool = True
    #: 写盘或验收时是否允许 Harness 自动回填 decisions.json 缺失溯源字段（append-only）。
    provenance_autofill_missing: bool = False
    #: 模块 C 确定性 GIS 专家原语开关（默认开启，系统提示仅注入 <=240 token 紧凑速查表）。
    primitives_enabled: bool = True

    # ---- 分析正确性双复核（P1-5 / W5）----
    #: 默认关：复核 subagent 的 token 会翻倍，只在交付级任务里开。
    review_enabled: bool = False
    #: 复核发现 error 时是否阻断 finish。默认只提示：复核误杀不应该毁掉一份好交付。
    review_block_on_fail: bool = False
    #: 开启复核时，finish 前必须先调用 review_result（否则第 2 次 finish 波过）。
    review_require_before_finish: bool = True

    #: 每步之后把「本步新增产物 vs 需求 checks」的结论塞进观察（S3-B）。
    #: **只建议、不拦截**：不改 ``ok``、不中断循环、不触发 repair。
    #: 关闭时 ``_step_verdict`` 直接返回，不读产物、不碰缓存（零开销）。
    step_verdict_enabled: bool = True

    #: 执行前的配方预检（S6-A2）：``execute_code`` 跑之前先看这步有没有高分配方，
    #: 命中就**拦一次**（返回 ok=True 的观察、不执行代码），同一 recipe 每 run 只拦
    #: 一次，第二次提交同一段代码直接执行。关掉即完全退回 S6 的事后提示。
    #: 依据：DAIR-498 实测事后提示采纳 0/3——提示挂在「本步已跑完」的 tool_result
    #: 上，要采纳得回头重做该步，模型都选择继续前进。
    #: 默认关（DAIR-512 决策 B：累计 0/4 采纳，每次拦截只加 1 轮）。
    recipe_preflight: bool = False

    #: 追加到 ``progress.DEFAULT_IGNORE_PATTERNS`` 之后的「不算新证据」规则（正则）。
    #: 默认只留内置规则：项目/任务想额外忽略哪些过程件，往这里加即可（DAIR-467）。
    progress_ignore_patterns: tuple[str, ...] = ()
    #: 是否启用内置忽略规则（默认开）；关掉即退回「路径集合差」的旧口径。
    progress_ignore_defaults: bool = True

    #: 运行口径证据（DAIR-565 §1.5）：``profile`` / ``lane`` / ``best_of_n`` /
    #: ``reasoning_effort``。由 ``ttc_config.resolve_profile`` 产出，run 开始时
    #: 强制写进 ``state.metadata["model_proof"]``；缺它该次 run 不进结论表。
    model_proof: dict[str, Any] | None = None
    #: P3-3：执行权限档位与工作区路径监狱开关（默认 auto + 开启路径监狱）。
    permission_mode: str = "auto"
    workspace_jail: bool = True


_DIAGNOSIS_TOOLS = {"catalog_query", "read_document", "list_recipes"}

_ALLOWED_ROOT = {"input", "output", ".gis_agent", "config", "logs", "README.md"}

#: ``tool_result`` 透出的 ``observation.data`` 白名单键（DAIR-487）：``bound_params`` /
#: ``ambiguous`` 以前只写在工具消息原文里，trace jsonl 里 grep 不到，基准侧算「自动绑定
#: 命中率」得去翻 ``runs/run_*.messages.json``。只白名单这两个键：整个 ``data`` 倒进
#: trace 既涨体积又混进大段结果，对指标没用。
_TRACE_DATA_KEYS = ("bound_params", "ambiguous", "kernel_wedged")

#: 这几类是确定性门禁/熔断拒绝，不交给自动代码修复循环重跑。
_NO_REPAIR_ERROR_TYPES = frozenset(
    {
        "OutputWriteOnceViolation",
        "ProvenanceAppendOnlyViolation",
        "WedgedActionBlocked",
        "ArcpyDegradedBlocked",
        "GisAgentTamperBlocked",
        "GisAgentTamperViolation",
        "StepBudgetExhausted",
        "PermissionDenied",
        "WorkspaceJailViolation",
        "HookBlocked",
    }
)


#: 非内核挂死（策略拒绝/共享步预算耗尽）错误类型：绝不计入 kernel_wedged（DAIR-583 P0-2）。
_NON_WEDGE_ERROR_TYPES = frozenset(
    {
        "ArcpyDegradedBlocked",
        "StepBudgetExhausted",
        "SharedBudgetExhausted",
        "PermissionDenied",
        "WorkspaceJailViolation",
        "HookBlocked",
    }
)


def _phase3d_compact_audit(audit: Any) -> dict[str, Any]:
    """阶段 3d Critic 上下文用：不变量审计压缩摘要（控制 prompt/元数据体积）。"""
    if not isinstance(audit, Mapping):
        return {}
    failures = audit.get("blocking_failures")
    compact_failures = [
        {"code": str(item.get("code") or ""), "message": str(item.get("message") or "")[:200]}
        for item in (failures if isinstance(failures, (list, tuple)) else [])[:10]
        if isinstance(item, Mapping)
    ]
    return {
        "passed": bool(audit.get("passed")),
        "summary": str(audit.get("summary") or "")[:400],
        "blocking_failures": compact_failures,
    }


def _phase3d_compact_critic(result: Mapping[str, Any]) -> dict[str, Any]:
    """异构 Critic 结果的可落盘摘要（保留判定/隔离证据，裁掉大段 raw 文本）。"""
    _KEYS_F = ("code", "severity", "message")
    _KEYS_R = ("ref_id", "hypothesis", "counter_hypothesis", "verdict", "attempts")
    raw_f = result.get("findings")
    findings = [
        {k: item.get(k) for k in _KEYS_F if item.get(k) is not None}
        for item in (raw_f if isinstance(raw_f, (list, tuple)) else [])[:20]
        if isinstance(item, Mapping)
    ]
    raw_r = result.get("refutations")
    refs = [
        {k: item.get(k) for k in _KEYS_R}
        for item in (raw_r if isinstance(raw_r, (list, tuple)) else [])[:10]
        if isinstance(item, Mapping)
    ]
    rejected = result.get("rejected")
    usage = result.get("usage")
    out = {
        "ok": result.get("ok"),
        "verdict": str(result.get("verdict") or "inconclusive"),
        "accepted": bool(result.get("accepted")),
        "critic_model": str(result.get("critic_model") or ""),
        "requested_critic_model": str(result.get("requested_critic_model") or ""),
        "same_family": bool(result.get("same_family")),
        "isolation_level": str(result.get("isolation_level") or ""),
        "fallback_to_solver": bool(result.get("fallback_to_solver")),
        "model_swapped": bool(result.get("model_swapped")),
        "finish_reason": str(result.get("finish_reason") or ""),
        "rejected": [str(x) for x in rejected][:20] if isinstance(rejected, (list, tuple)) else [],
        "findings": findings,
        "refutations": refs,
        "error": str(result.get("error") or "")[:500],
        "parse_error": str(result.get("parse_error") or "")[:300],
        "raw_length": int(result.get("raw_length") or 0),
        "usage": dict(usage) if isinstance(usage, Mapping) else {},
    }
    raw_excerpt = str(result.get("raw_excerpt") or "")
    if raw_excerpt and (not out["accepted"] or out["error"] or out["parse_error"]):
        out["raw_excerpt"] = raw_excerpt[:500]
    return out


def _is_wedged_kernel_timeout(observation: Any) -> bool:
    """这次失败是不是「内核超时/挂死」的 execute_code 失败（DAIR-473 / DAIR-562 F3 / DAIR-583 P0-2）。

    明确排除两类非挂死情形：
    - ``ArcpyDegradedBlocked`` / ``degraded_refusal``（DEGRADED 下零执行策略拒绝）；
    - ``StepBudgetExhausted`` / ``budget_exhausted``（首次 + 自动修复共享步预算耗尽）。
    """
    error = getattr(observation, "error", None) or {}
    data = getattr(observation, "data", None)
    if isinstance(data, dict) and (data.get("degraded_refusal") or data.get("budget_exhausted")):
        return False
    if isinstance(error, dict):
        if error.get("degraded_refusal") or error.get("budget_exhausted"):
            return False
        if error.get("type") in _NON_WEDGE_ERROR_TYPES:
            return False
    if isinstance(data, dict) and data.get("kernel_wedged"):
        return True
    if not isinstance(error, dict):
        return False
    if error.get("kernel_wedged"):
        return True
    if error.get("type") != "TimeoutExpired":
        return False
    msg = str(error.get("message") or "").lower()
    return (
        "did not stop" in msg
        or "kernel process killed" in msg
        or "interrupted" in msg
        or "timed out" in msg
        or "exceeded" in msg
    )


def _action_wedge_fingerprints(action: Action) -> set[str]:
    """为会触发 wedge 的动作计算归一化指纹集合，阻止 wedge 后同动作自动重试（DAIR-562 F3）。"""
    import hashlib

    tool = str(getattr(action, "tool", "") or "")
    args = getattr(action, "args", None) or {}
    fps: set[str] = set()
    code = str(args.get("code", "") or "")
    if code.strip():
        # 去掉注释行与多余空白后的规范化代码哈希
        norm_lines = [
            " ".join(line.split())
            for line in code.splitlines()
            if line.strip() and not line.strip().startswith("#")
        ]
        norm_code = "\n".join(norm_lines)
        digest = hashlib.sha1(norm_code.encode("utf-8")).hexdigest()[:16]
        fps.add(f"{tool}:code:{digest}")
    desc = " ".join(str(args.get("description", "") or "").split()).lower()
    if desc and len(desc) >= 4:
        fps.add(f"{tool}:desc:{desc[:120]}")
    if not fps:
        raw = json.dumps(args, ensure_ascii=False, sort_keys=True, default=str)
        fps.add(f"{tool}:args:{hashlib.sha1(raw.encode('utf-8')).hexdigest()[:16]}")
    return fps


def _normalize_tool_arg(value: Any) -> Any:
    """递归规范化工具参数（去除首尾空白、统一路径分隔符）供探索信用去重。"""
    if isinstance(value, str):
        return value.strip().replace("\\", "/")
    if isinstance(value, Mapping):
        return {str(k): _normalize_tool_arg(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_normalize_tool_arg(v) for v in value]
    return value


def _tool_call_fingerprint(action: Action) -> str:
    """为工具调用计算 `工具名 + 规范化参数` 指纹，防止重复相同调用刷探索预算。"""
    import hashlib

    tool = str(getattr(action, "tool", "") or "")
    args = _normalize_tool_arg(getattr(action, "args", None) or {})
    raw = json.dumps(args, ensure_ascii=False, sort_keys=True, default=str)
    digest = hashlib.sha1(raw.encode("utf-8")).hexdigest()[:16]
    return f"{tool}:args:{digest}"


def _snapshot_output_signatures(
    workspace: str | Path,
) -> dict[str, tuple[str, int, int]]:
    """返回 ``output/`` 下正式文件的 ``{norm_key: (resolved_path, mtime_ns, size)}`` 快照。"""
    return snapshot_output_artifacts(workspace)


def _diff_updated_output_artifacts(
    before: Mapping[str, tuple[str, int, int]],
    after: Mapping[str, tuple[str, int, int]],
    ignore_patterns: Sequence[str] = (),
) -> list[str]:
    """返回已存在且 ``(mtime_ns, size)`` 发生真实变化的非噪音正式交付物路径。"""
    updated: list[str] = []
    for key, (path, mtime_ns, size) in after.items():
        if key not in before:
            continue
        _prev_path, prev_mtime_ns, prev_size = before[key]
        if (mtime_ns, size) == (prev_mtime_ns, prev_size):
            continue
        if is_noise_artifact(path, ignore_patterns):
            continue
        updated.append(path)
    return updated


class AgentLoop:
    """Bounded agent loop with tool calling and code repair."""

    def __init__(
        self,
        *,
        workspace: str | Path,
        llm_client: Any,
        registry: Any,
        context: Any,
        code_runner: Any = None,
        catalog: Any = None,
        verifier: Any = None,
        recipes: Any = None,
        recorder: RunRecorder | None = None,
        config: LoopConfig | None = None,
        on_event: Callable[[str, dict[str, Any]], None] | None = None,
        auto_extract_requirements: bool | str = "auto",
        use_error_memory: bool = True,
        use_project_log: bool = True,
        catalog_prewarmer: Any = None,
        should_stop: Callable[[], bool] | None = None,
        plan_gate: Any = None,
        provenance_tracker: Any = None,
        permission_gate: Any = None,
        hooks: Any = None,
    ):
        self.workspace = Path(workspace)
        self.llm = llm_client
        self.registry = registry
        self.context = context
        self.code_runner = code_runner
        self.catalog = catalog
        self.verifier = verifier
        self.recipes = recipes
        self.recorder = recorder
        self.config = config or LoopConfig()
        self.on_event = on_event
        self.auto_extract_requirements = auto_extract_requirements
        self.use_error_memory = use_error_memory
        self.use_project_log = use_project_log
        #: 数据目录后台预热器（启动不扫时用；``start_prewarm`` 与首轮 LLM 重叠）
        self.catalog_prewarmer = catalog_prewarmer
        #: 外部停止条件（子代理用它继承父的「用户中断」）。每轮开头检查一次。
        self.should_stop = should_stop
        #: 计划卡确认闸门（``ui.plan_card.PlanGate`` 之类，只要实现 ``ask(card)``）。
        #: ``None`` = 只打印计划卡、不等人（子代理与无头调用走这条路）。
        self.plan_gate = plan_gate
        self.provenance_tracker = provenance_tracker or getattr(context, "provenance", None)
        #: P3-3 执行权限闸门与生命周期 Hooks（未传时从 context 取）。
        self.permission_gate = (
            permission_gate if permission_gate is not None else getattr(context, "permission_gate", None)
        )
        self.hooks = hooks if hooks is not None else getattr(context, "hooks", None)
        #: ``run()`` 的持久化开关：子代理只留 trace，不写 runs/ 与项目日志。
        self._persist_state = True
        self._hints_seen: list[str] = []
        self._design_notes: list[str] = []
        self._hygiene_warned: set[str] = set()
        self._finish_summary: str = ""
        #: 推荐配方链缓存（S5-A）：计划卡、系统提示、recipe_miss 埋点共用一份，
        #: 按（目标, 需求清单）缓存——每次 execute_code 成功都重算会白花 10~20ms。
        self._recipe_plan_cache: tuple[tuple[str, str], list[dict[str, Any]]] | None = None
        #: 配方规划用的数据契约缓存（同上一并缓存，口径同 ``build_contract``）。
        self._recipe_contract_cache: tuple[str, Any] | None = None
        #: 本 run 已经提示过的配方（S6-A）：同一 recipe 只提示 1 次，否则模型连续
        #: 几步写代码就会连收同样的话，hint 变成噪音。
        self._recipe_hinted: set[str] = set()
        self.codec = AutoCodec(llm_client, protocol=Protocol(self.config.tool_protocol))
        self.repairer = (
            CodeRepairer(
                llm_client=llm_client,
                code_runner=code_runner,
                max_attempts=self.config.max_repairs,
                max_repair_seconds=self.config.max_repair_seconds,
            )
            if (code_runner is not None and int(self.config.max_repairs or 0) > 0)
            else None
        )
        self.state: TaskState | None = None
        self._messages: list[dict[str, Any]] = []
        self._finish_rejections = 0
        #: 双复核：finish 被“还没 review_result”拦过一次后置 True，避免无限拦。
        self._review_missing_nudged = False
        #: 上一次被拒时的（缺失/问题签名, 产物清单）：两者都没变就说明“再拒也没用”
        self._last_rejection: tuple[tuple, tuple] | None = None
        #: 已发过的收尾提醒阈值（0.8 / 0.95），避免每轮重复提醒
        self._finish_nudges: set[float] = set()
        self._diagnosis_streak = 0
        self._consecutive_failures = 0
        #: 连续被硬墙钟打断的 LLM 调用次数（成功一次即清零）。
        self._llm_timeouts = 0
        #: ``_run_actions`` 中“本动作导致应停止”的标记（ask_user / finish）
        self._stopped_on: Action | None = None
        #: 上一步结束时的产物快照：用来算「本步新增产物」（step_verdict）。
        #: 每个 action 结束都会刷新（含非 execute_code 的工具），否则 create_map
        #: 之类产生的产物会被算到下一步头上。
        self._last_step_artifacts: set[str] = set()
        #: 命中 check、但当时还没有结构体检事实的检查项 ``(path, req, type)``。事实只在
        #: ``verify_outputs`` 里由 ``structural_check`` 产生，产物刚写出的那一步必然
        #: 查不到；留到下一次验收之后再判，否则真 run 恒 ``checked=0``（DAIR-458）。
        #: 按检查项存而不是按 path：同一 path 上混合结局时，已判过的那条不再被兄弟
        #: 拖着重判（DAIR-462）。
        self._pending_step_checks: set[tuple[str, str, str]] = set()
        #: 已判 false 的检查项路径（DAIR-473）：产物后来补上了要能翻案，否则
        #: ``check_facts`` 里那条 false 永远留着，节点永远出不了 done。
        self._failed_step_checks: set[str] = set()
        #: 已上报过的 skipped ``(req, type, reason)``：事实永远不到的挂起项每轮验收
        #: 都会被重新看一眼，但同一条只往 trace 记一次（DAIR-462）。
        self._reported_step_skips: set[tuple[str, str, str]] = set()
        #: 每轮「有没有新证据」的账本（S4-A）：连续 2 轮无新证据就提示模型
        #: 二选一——调用 finish 收尾，或明确换方法重规划。只读事实，不改运行语义。
        self._progress = ProgressLedger(
            extra_ignore_patterns=self.config.progress_ignore_patterns,
            use_default_patterns=self.config.progress_ignore_defaults,
            exploration_budget=int(
                35
                if getattr(self.config, "stall_novel_exec_grace", None) is None
                else self.config.stall_novel_exec_grace
            ),
        )
        #: 任务节点图（S4-B）：节点是否完成由证据/断言判定，不信模型自报。
        self._task_graph = TaskGraph()
        #: 上一次真正发出去的 digest（只在变化时发，轮次内不重复发）。
        self._task_graph_digest: dict[str, Any] | None = None
        #: 上一次发 task_graph 事件的轮次（同一轮第二次变化留到下一轮）。
        self._task_graph_emitted_turn: int = -1
        #: finish 前「还有节点没完成」的提示是否已发（整个 run 只发一次）。
        self._task_graph_nudged: bool = False
        #: finish 已经通过验收、但提示刚发出去：再放一轮让模型读到它（DAIR-473）。
        #: 值为剩余轮数，0 = 没有待放的 grace 轮。
        self._finish_grace: int = 0
        #: 导致内核 wedge 的动作指纹集合（DAIR-562 F3：wedge 后禁止自动重试同一动作）。
        self._wedged_actions: set[str] = set()
        #: 本次 run 内核 wedge 累计次数（>=2 立即熔断）。
        self._kernel_wedged_count: int = 0
        #: 本次 run 是否执行过 execute_code / run_recipe（用于区分初期只读侦查与中途空转）。
        self._has_executed_code: bool = False
        #: 已成功执行过的 execute_code 代码指纹集合（区分「新代码探索分析」与「重复空转」）。
        self._seen_exec_fingerprints: set[str] = set()
        #: 所有已调用过的工具/代码指纹集合（用于识别连续重复同调用死循环）。
        self._seen_any_call_fingerprints: set[str] = set()
        #: 连续仅重复先前相同调用的轮数（防死循环绕过熔断）。
        self._consecutive_repeat_turns: int = 0
        #: 本次 run 是否实际产出或更新过正式交付物。
        self._has_run_deliverables: bool = False
        #: output/ 已有正式产物时的收口宽限是否已触发（发生真实新产物进展时重置）。
        self._final_delivery_nudge_used: bool = False
        #: 本周期是否已发过「探索预算耗尽、连续 1/N 轮无产物」提前收敛提示。
        self._budget_exhausted_prompted: bool = False
        #: output/ 磁盘正式产物快照（用于每轮识别「未调 set_result 但新写盘/更新」的产出）。
        self._disk_output_snapshot: dict[str, tuple[str, int, int]] = _snapshot_output_signatures(
            self.workspace
        )
        #: 上一次看到的 output/decisions.json mtime（用于写完决策立即触发前置校验，DAIR-562 F7）。
        self._decisions_mtime: float = 0.0

    # ------------------------------------------------------------------ public
    def run(
        self,
        goal: str,
        *,
        requirements: list[Requirement | dict[str, Any]] | None = None,
        doc_paths: list[str] | None = None,
        reset_runner: bool = True,
        persist_state: bool = True,
    ) -> TaskState:
        """Run one task to completion (or to an ``ask_user`` pause).

        ``reset_runner=False``：不清内核。子代理必须传 False —— 父代理在内核里
        攒的变量（df、投影对象）是它下一步要用的，清了就等于把父的活重做。
        ``persist_state=False``：不写 ``.gis_agent/runs/`` 与项目日志。子运行若
        落成正式 run，蒸馏与断点续跑会把它当成「最近一次成功运行」挑走。
        """
        run_id = new_run_id()
        self.recorder = self.recorder or RunRecorder(run_id, self.workspace / ".gis_agent" / "traces")
        self.state = TaskState(run_id=run_id, goal=goal, workspace=str(self.workspace))
        self._ttc_scheduler = None
        self._ttc_plan = None
        proof = getattr(self.config, "model_proof", None)
        if isinstance(proof, dict) and proof:
            # 口径证据必须随 run 落盘：A 道 best_of_n!=1 时基准侧据此作废该格。
            self.state.metadata["model_proof"] = dict(proof)
            from .ttc import TTCScheduler

            self._ttc_scheduler = TTCScheduler.from_proof(proof)
        self._last_step_artifacts = set()
        self._pending_step_checks = set()
        self._failed_step_checks = set()
        self._reported_step_skips = set()
        self._recipe_hinted = set()
        self._progress = ProgressLedger(
            extra_ignore_patterns=self.config.progress_ignore_patterns,
            use_default_patterns=self.config.progress_ignore_defaults,
            exploration_budget=int(
                35
                if getattr(self.config, "stall_novel_exec_grace", None) is None
                else self.config.stall_novel_exec_grace
            ),
        )
        self._task_graph = TaskGraph()
        self._task_graph_digest = None
        self._task_graph_emitted_turn = -1
        self._task_graph_nudged = False
        self._finish_grace = 0
        self._review_missing_nudged = False
        self._wedged_actions = set()
        self._kernel_wedged_count = 0
        self._has_executed_code = False
        self._seen_exec_fingerprints = set()
        self._seen_any_call_fingerprints = set()
        self._consecutive_repeat_turns = 0
        self._has_run_deliverables = False
        self._final_delivery_nudge_used = False
        self._budget_exhausted_prompted = False
        self._disk_output_snapshot = _snapshot_output_signatures(self.workspace)
        self._decisions_mtime = self._current_decisions_mtime()
        self._deadline = None
        self.context.state = self.state
        self.context.recorder = self.recorder
        self.context.gis_agent_frozen = False
        for item in requirements or []:
            if isinstance(item, Requirement):
                self.state.requirements.append(item)
            elif isinstance(item, dict):
                self.state.requirements.append(Requirement.from_dict(item))

        # Auto-extract requirements when none were provided (doc -> checklist).
        if not self.state.requirements and self._should_auto_extract_requirements(goal, doc_paths):
            # 先给可见反馈再调模型：这一步是一次完整的 LLM 往返（数秒到二十几秒），
            # 静默时用户会以为提交没成功而重复输入（实测反馈）。
            self._emit("note", {"text": "正在分析需求…"})
            try:
                extracted = self._extract_requirements(goal, doc_paths)
            except LLMError as exc:
                # 模型层整体不可用（坏 api_base / key）：后面每一轮都会一样失败，
                # 现在就收尾。再跑下去只会把 8×N 次重试和内核预热全白烧一遍，
                # 界面却一直停在“正在分析需求…”（DAIR-257 实测 692s）。
                self._persist_state = persist_state
                self._emit("run_start", {"goal": goal, "run_id": run_id})
                self.recorder.record(
                    "run_start", {"goal": goal, "workspace": str(self.workspace)}
                )
                self.state.status = "llm_unavailable"
                self.state.error = f"LLM 不可用: {exc}"
                self.recorder.record("llm_error", {"error": str(exc)[:500]})
                self._emit("llm_error", {"error": str(exc)[:300]})
                self._finalize()
                return self.state
            if extracted:
                self.state.requirements.extend(extracted)
                self.recorder.record(
                    "requirements_extracted",
                    {"count": len(extracted), "items": [r.to_dict() for r in extracted]},
                )
                self._emit(
                    "requirements_extracted",
                    {"count": len(extracted), "requirements": self.state.requirements_digest()},
                )

        self._persist_state = persist_state
        self._emit("run_start", {"goal": goal, "run_id": run_id})
        self.recorder.record("run_start", {"goal": goal, "workspace": str(self.workspace)})

        if reset_runner and self.code_runner is not None:
            try:
                self.code_runner.reset()
            except Exception as exc:
                logger.warning("code runner reset failed: %s", exc)

        # 数据目录后台扫描：与首轮模型调用重叠（启动时不扫，界面才能立刻可用）。
        # 先启动再拼 system prompt：摘要里能如实写上“正在扫描”，
        # 真正的数据由 catalog_query 工具在需要时等扫描完再给。
        self._start_catalog_prewarm(kernel=False)

        # 执行前先给人看一张 5 行计划卡（P0-3）：非交互只打印，TTY 等人确认。
        # 放在目录扫描之后：“用什么”才能列到刚扫出来的数据集；
        # 内核先不预热——用户按 q 取消时不该白起一次内核（实测 12~17s）。
        if not self._confirm_plan_or_continue(goal, doc_paths):
            self.state.status = "cancelled"
            self.state.error = "计划未确认（用户取消）"
            self.recorder.record("plan_cancelled", {"reason": self.state.error})
            self._emit("plan_cancelled", {"reason": self.state.error})
            self._finalize()
            return self.state

        self._start_catalog_prewarm()  # 计划已确认：现在才预热内核（扫描幂等，不会重跑）

        sys_prompt_text = self._system_prompt()
        self._messages = [
            {"role": "system", "content": sys_prompt_text},
            {"role": "user", "content": self._initial_user_message(goal, doc_paths)},
        ]
        # messages 在**计划确认之后**才拼：`e` 改的那一句已并回 state.requirements，
        # system prompt 会照 requirements_digest() 的口径带上去。留一条 trace，
        # 事后能核实“模型当时看到的到底是哪一版需求”，并落盘工具面元数据供 A/B 审计。
        tool_names = list(self.registry.names()) if hasattr(self.registry, "names") else []
        try:
            schema_chars = len(json.dumps(self.registry.schemas(), ensure_ascii=False))
        except Exception:
            schema_chars = 0
        auto_extract_mode = self._auto_extract_mode()
        harness_surface = {
            "tool_surface": str(getattr(self.config, "tool_surface", "slim") or "slim"),
            "tool_count": len(tool_names),
            "system_prompt_chars": len(sys_prompt_text),
            "schema_chars": schema_chars,
            "max_repairs": int(self.config.max_repairs),
            "auto_extract_mode": auto_extract_mode,
        }
        self.state.metadata["harness_surface"] = harness_surface
        self.recorder.record(
            "system_prompt",
            {
                "chars": len(sys_prompt_text),
                "requirements": self.state.requirements_digest(),
                **harness_surface,
            },
        )
        self._deadline = (
            time.monotonic() + self.config.run_deadline_seconds
            if self.config.run_deadline_seconds and self.config.run_deadline_seconds > 0
            else None
        )

        # DAIR-618：lane C 且体检触发多路径（plan.n_paths >= 2）→ TTC execute/select 接管。
        # A/B 道与未触发的 C 道（n_paths == 1）零额外执行，原主循环行为不变。
        self._maybe_run_ttc_multipath(goal, doc_paths)

        while self.state.turn < self.config.max_turns and (
            self.state.status == "running" or self._finish_grace > 0
        ):
            grace_turn = self._finish_grace > 0
            if grace_turn:
                # finish 已通过验收、提示也发了：这一轮只让模型读到提示，
                # 不再用 stop / deadline 改写一次已经通过验收的状态（DAIR-473）。
                self._finish_grace = 0
            if not grace_turn and self.should_stop is not None and self.should_stop():
                # 父任务被中断（用户 Ctrl-C）：子代理不能继续跑——它会一直占着
                # 内核与 LLM 配额，而父已经在等下一次输入了。
                self.state.status = "stopped"
                self.state.error = "父任务已停止"
                self._emit("stop_requested", {"reason": self.state.error})
                break
            if not grace_turn and self._deadline is not None and time.monotonic() > self._deadline:
                # 优雅收尾协议（DAIR-564 §4.2）：flush 血缘 + 跑 <2s 确定性硬门禁 + 落盘 _interrupted.json
                self._graceful_deadline_flush()
                self.state.status = "deadline_exceeded"
                self.state.error = (
                    f"整跑截止时间已到（run_deadline_seconds={self.config.run_deadline_seconds:g}s，"
                    f"已完成 {self.state.turn} 轮）。通常是模型网关长时间不可用导致单轮反复重试；"
                    "任务状态已落盘到 .gis_agent/runs/，产物与 trace 均保留，排查网关后重跑本任务即可"
                    "（同目录已有产物会被覆盖前备份）。"
                )
                self.recorder.record("deadline_exceeded", {"turns": self.state.turn, "error": self.state.error})
                self._emit("deadline_exceeded", {"turns": self.state.turn, "error": self.state.error})
                break
            self.state.turn += 1
            self.recorder.record("turn", {"turn": self.state.turn})
            self._emit("turn", {"turn": self.state.turn, "tasklist": self.state.tasklist_digest()})

            self._compact_if_needed()
            task_type = (
                "agent_strong"
                if self._consecutive_failures >= max(1, self.config.escalate_after_failures)
                else "agent"
            )
            self._sanitize_messages()
            # 上游首字之前可能安静几分钟（网关缓冲/排队）。先告诉界面“在等模型”，
            # 否则状态行只有“运行中 · 未开始 · 4m02s”，用户看到的就是一片哑屏（DAIR-312）。
            self._emit(
                "llm_request",
                {"model": self.llm.config.model, "turn": self.state.turn, "task_type": task_type},
            )
            try:
                response, actions = self.codec.call(
                    self._messages,
                    self.registry.schemas(),
                    task_type=task_type,
                    temperature=0.1,
                    on_delta=self._on_llm_delta,
                )
            except Exception as exc:
                # Gateway/network outage: stop gracefully instead of crashing.
                if isinstance(exc, LLMTimeoutError):
                    # 单次调用被硬墙钟放弃：落 llm_timeout 事件，前几次按失败重试下一轮，
                    # 而不是静默挂死（DAIR-593：22 分钟零事件）或一次判死整跑。
                    self._llm_timeouts += 1
                    timeout_payload = {
                        "turn": self.state.turn,
                        "model": str(getattr(getattr(self.llm, "config", None), "model", "")),
                        "timeout_seconds": float(getattr(exc, "timeout_seconds", 0.0) or 0.0),
                        "attempt": self._llm_timeouts,
                        "error": str(exc)[:300],
                    }
                    self.recorder.record("llm_timeout", timeout_payload)
                    self._emit("llm_timeout", timeout_payload)
                    if (
                        not grace_turn
                        and self._llm_timeouts < max(1, int(self.config.llm_timeout_retries))
                    ):
                        continue
                if grace_turn:
                    # grace 轮只是让模型读到 finish 后的提示：模型掉线不该把一次
                    # 已经通过验收的 run 抹成 llm_unavailable（DAIR-473）。
                    self.recorder.record("llm_error", {"error": str(exc)[:500]})
                    self._emit("llm_error", {"error": str(exc)[:300]})
                    break
                self.state.status = "llm_unavailable"
                self.state.error = f"LLM 不可用: {exc}"
                self.recorder.record("llm_error", {"error": str(exc)[:500]})
                self._emit("llm_error", {"error": str(exc)[:300]})
                break
            self._llm_timeouts = 0
            self.recorder.record(
                "llm_result",
                {
                    "model": response.model,
                    "task_type": task_type,
                    "usage": response.usage,
                    "tool_calls": [a.to_dict() for a in actions],
                    "content": response.content[:2000],
                },
            )
            self._emit(
                "llm_result",
                {
                    "model": response.model,
                    "actions": [a.to_dict() for a in actions],
                    # UI 状态行要显示 token 用量：这里必须带上（trace 里早就有，事件里之前漏了）
                    "usage": getattr(response, "usage", None) or {},
                },
            )

            if not actions:
                self._append_assistant(response.content, [])
                self._append_user("请继续：使用工具执行下一步，或调用 finish 交付。")
                continue

            self._append_assistant(response.content, response.tool_calls, actions)

            stop = False
            turn_observations: list[Observation] = []
            for action, observation in self._run_actions(actions):
                if observation is not None:
                    turn_observations.append(observation)
                    self._append_observation(observation, action)
                if self._stopped_on is action:
                    stop = True
                    break

            self._append_turn_images(turn_observations)
            # finish 时若还有节点没完成 / 检查没过：给一条提示，并再放一轮让它读到
            # （只发一次，不阻断、不翻 ok）。放在观察落地之后：消息序列不能插在
            # tool_call 与其结果之间。以前提示写完就 break，模型永远读不到（DAIR-473）。
            if any(action.kind == "tool" and action.tool == "finish" for action in actions):
                if self._nudge_unfinished_tasks() and self.state.turn < self.config.max_turns:
                    stop = False
                    self._finish_grace = 1

            # Speed guardrails: exploration budget + failure escalation.
            self._update_guards(actions, turn_observations)
            # 账本放在守卫之后：守卫按轮次催收尾，账本记「这几轮到底有没有新东西」；
            # 连续 stalled_rounds >= stall_abort_rounds（默认 3）触发熔断（DAIR-562 F3）。
            if self._track_progress(turn_observations, actions):
                stop = True
            if self._kernel_wedged_count >= 2 and self.state.status == "running":
                self.state.status = "blocked"
                self.state.error = (
                    f"内核连续超时挂死（kernel_wedged={self._kernel_wedged_count} 次），已熔断终止"
                )
                if self.recorder is not None:
                    self.recorder.record(
                        "kernel_wedge_circuit_breaker",
                        {"turn": self.state.turn, "wedged_count": self._kernel_wedged_count},
                    )
                self._emit(
                    "kernel_wedge_circuit_breaker",
                    {"turn": self.state.turn, "wedged_count": self._kernel_wedged_count},
                )
                stop = True
            if stop:
                break

        if self.state.status == "running":
            self.state.status = "max_turns" if self.state.turn >= self.config.max_turns else "stopped"
            self.state.error = "达到最大轮次仍未完成" if self.state.status == "max_turns" else ""
        self._finalize()
        return self.state

    def resume(self, user_message: str) -> TaskState:
        """Resume after an ``ask_user`` pause."""
        if self.state is None:
            raise RuntimeError("No task to resume")
        self.state.status = "running"
        self._append_user(user_message)
        return self._continue()

    # ------------------------------------------------------- 断点续跑
    #: 这几种状态可以续（模型/网络中断、时限、轮次用尽），其余（completed 等）不续。
    RESUMABLE_STATUSES = ("llm_unavailable", "deadline_exceeded", "max_turns", "stopped", "failed")

    def find_checkpoint(self) -> tuple[str, str] | None:
        """在 ``.gis_agent/runs/`` 里找最近一次可续的运行。

        返回 ``(state_json, messages_json)``；没找到返回 None。
        """
        runs_dir = self.workspace / ".gis_agent" / "runs"
        if not runs_dir.is_dir():
            return None
        candidates: list[tuple[float, Path]] = []
        for path in runs_dir.glob("*.json"):
            if path.name.endswith(".messages.json"):
                continue
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
            except Exception:
                continue
            if str(data.get("status") or "") not in self.RESUMABLE_STATUSES:
                continue
            messages = runs_dir / f"{path.stem}.messages.json"
            if not messages.exists():
                continue  # 没有消息历史就无法续跑（旧版本留下的状态）
            try:
                candidates.append((path.stat().st_mtime, path))
            except OSError:
                continue
        if not candidates:
            return None
        _mtime, latest = max(candidates, key=lambda item: item[0])
        return str(latest), str(runs_dir / f"{latest.stem}.messages.json")

    def resume_from_checkpoint(self) -> TaskState:
        """从最近一次未完成的运行继续跑（网关抖动 / 撞时限后不用从头再来）。

        与 ``resume()`` 的区别：那个用于 ``ask_user`` 暂停（状态在内存里）；
        这个从磁盘恢复——模型消息历史、清单、产物都在，接着往下跑。
        """
        found = self.find_checkpoint()
        if found is None:
            raise RuntimeError("没有可续跑的断点（.gis_agent/runs/ 下无未完成运行或缺少消息历史）")
        state_path, messages_path = found
        state = TaskState.load(state_path)
        try:
            messages = json.loads(Path(messages_path).read_text(encoding="utf-8"))
        except Exception as exc:
            raise RuntimeError(f"断点里的消息历史读取失败: {exc}") from exc
        if not isinstance(messages, list) or not messages:
            raise RuntimeError("断点里的消息历史为空，无法续跑")

        self.state = state
        self._messages = messages
        if self.context is not None:
            self.context.state = state
        # 断点的轮次可能已经用尽（max_turns）：续跑必须再给一份预算，
        # 否则 while turn < max_turns 直接不成立，续跑等于空转
        # （实测 14 届任务二a：60/60 续跑只把旧总结又打印了一遍）。
        self.config.max_turns = int(state.turn) + max(1, int(self.config.max_turns))
        # 续跑的 trace 写新文件（带 resumed 标记），状态仍回写原 checkpoint，
        # 这样反复续跑不会不断产生新的可续断点。
        if self.recorder is None:
            self.recorder = RunRecorder(new_run_id(), self.workspace / ".gis_agent" / "traces")
        self._deadline = (
            time.monotonic() + self.config.run_deadline_seconds
            if self.config.run_deadline_seconds and self.config.run_deadline_seconds > 0
            else None
        )
        state.status = "running"
        state.error = ""
        if self.recorder is not None:
            self.recorder.record(
                "resumed",
                {"from_run": state.run_id, "turn": state.turn, "messages": len(messages)},
            )
        self._emit("resumed", {"turn": state.turn, "messages": len(messages)})
        self._append_user(
            "[系统提示] 上一次运行中断了（模型网关不可用或超时），已从断点恢复。"
            "已完成的产物与清单都在，请接着未完成的步骤继续，不要从头重做。"
        )
        # 续跑也要重置「本步新增产物」快照：否则第一个 execute_code 会把断点前的
        # 历史产物全当本步新增，命中过期 check，往 hint 里塞过期断言（DAIR-456）。
        self._last_step_artifacts = set(state.artifacts)
        self._disk_output_snapshot = snapshot_output_artifacts(self.workspace)
        # 节点图从恢复的 tasklist 重建（旧 state 没有 requirement_ids 也给默认值）。
        self._task_graph = TaskGraph.from_state(state)
        return self._continue()

    # ------------------------------------------------------- speed guardrails
    def _update_guards(self, actions: list[Action], observations: list[Observation]) -> None:
        """Exploration budget nudge + failure escalation counters."""
        # 收尾提醒：轮次用到 80% 还没调 finish 就催一次。
        # 实测 14 届任务四a：120 轮里 finish 调用 0 次——产物早就合格（断言 12/12），
        # 模型却一直在打磨，直到撞轮次上限，status 只能记成 max_turns。
        # 这类任务本该以 completed 收尾，预算也不该浪费在重复出图上。
        self._maybe_nudge_finish()
        if not actions:
            return
        if all(a.kind == "tool" and a.tool in _DIAGNOSIS_TOOLS for a in actions):
            self._diagnosis_streak += 1
            if self._diagnosis_streak > self.config.max_diagnosis_turns:
                self._append_user(
                    f"[系统提示] 数据侦查已连续 {self._diagnosis_streak} 轮，超过预算 "
                    f"{self.config.max_diagnosis_turns} 轮。请基于已有信息立即开始执行"
                    "（update_tasklist / execute_code），不要再做只读侦查。"
                )
        else:
            self._diagnosis_streak = 0

        if observations and any(o.ok for o in observations):
            self._consecutive_failures = 0
        elif observations:
            self._consecutive_failures += 1

    def _maybe_nudge_finish(self) -> None:
        """轮次快用尽时提醒模型收尾（每个阈值只提一次）。"""
        limit = int(getattr(self.config, "max_turns", 0) or 0)
        if limit <= 0 or self.state is None:
            return
        turn = int(self.state.turn or 0)
        # 70% 那一档是 S4-A 加的（DAIR-463）：光说「轮次不多了」模型不会动，
        # 要把账本里的事实（最近两轮新增了什么）一起给它。
        # 同一轮可能跨过多个阈值（续跑/跳轮）：只发最高那一档，免得一轮里连发
        # 2~3 条；跨过的全部标成已发，避免下一轮又补发一条过期的 70% 提醒。
        # 这样 0.8 / 0.95 在跳轮场景下的既有行为（一次一条）不变。
        crossed = [
            threshold
            for threshold in (0.7, 0.8, 0.95)
            if turn >= limit * threshold and threshold not in self._finish_nudges
        ]
        if not crossed:
            return
        self._finish_nudges.update(crossed)
        threshold = max(crossed)
        remaining = max(0, limit - turn)
        if threshold == 0.7:
            ledger = getattr(self, "_progress", None)
            recent = (
                ledger.recent()
                if ledger is not None
                else {"rounds": 0, "new_artifacts": 0, "checked_delta": 0}
            )
            if recent["rounds"]:
                facts = (
                    f"最近 {recent['rounds']} 轮：新产物 {recent['new_artifacts']} 个、"
                    f"新增断言检查 {recent['checked_delta']} 条。"
                )
            else:
                facts = "账本里还没有可用的轮次记录。"
            self._append_user(
                f"[系统提示] 已用 {turn}/{limit} 轮（剩 {remaining} 轮）。"
                f"{facts}"
                "如果交付物已经齐备，请**立刻**调用 finish 说明成果与关键数值；"
                "如果还在打磨，请明确换一种方法重规划，不要重复同样的调用。"
            )
            return
        self._append_user(
            f"[系统提示] 已用 {turn}/{limit} 轮（剩 {remaining} 轮）。"
            "如果交付物已经齐备，请**立刻**调用 finish 说明成果与关键数值；"
            "不要再重复出图/重算——继续打磨会直接撞轮次上限，反而交不出结论。"
        )

    def _list_formal_output_paths(self, *, limit: int = 8) -> list[str]:
        """列出工作区 ``output/`` 下过滤噪音后的正式产物相对路径。"""
        existing_outputs: list[str] = []
        for raw_path in discover_output_artifacts(self.workspace, limit=40):
            if is_noise_artifact(raw_path, self._progress._ignore):
                continue
            try:
                rel = (
                    Path(raw_path)
                    .resolve()
                    .relative_to(self.workspace.resolve())
                    .as_posix()
                )
            except (OSError, ValueError):
                rel = str(raw_path).replace("\\", "/")
            existing_outputs.append(rel)
            if len(existing_outputs) >= limit:
                break
        return existing_outputs

    def _track_progress(
        self, observations: list[Observation], actions: list[Action]
    ) -> bool:
        """每轮记一次新证据并写 trace；连续 2 轮空转提示，连续 ≥3 轮触发熔断（DAIR-562 F3 / DAIR-569 P0 / W6-2）。

        返回 True 表示触发了熔断，主循环应立即退出。
        """
        # 每轮同步扫描 output/ 磁盘正式产物的 (mtime_ns, size) 快照：
        # 1) 新增非噪音文件 → 兜底登记「仅 print 未调 set_result」的产出；
        # 2) 已存在非噪音文件且 (mtime_ns, size) 变化 → 仅当本轮对应执行工具 ok=True 且代码指纹为新指纹时，
        #    记为 updated_deliverables，防止同代码重复覆写刷预算。
        prev_disk = getattr(self, "_disk_output_snapshot", None)
        if prev_disk is None:
            prev_disk = {}
        current_disk = _snapshot_output_signatures(self.workspace)
        disk_created = diff_created_output_artifacts(prev_disk, current_disk)
        disk_updated_raw = _diff_updated_output_artifacts(
            prev_disk, current_disk, self._progress._ignore
        )
        self._disk_output_snapshot = current_disk
        disk_deliverables = [
            path for path in disk_created if not is_noise_artifact(path, self._progress._ignore)
        ]

        novel_ok_exec = False
        novel_write_exec = False
        seen_fps = getattr(self, "_seen_exec_fingerprints", None)
        if seen_fps is None:
            seen_fps = set()
            self._seen_exec_fingerprints = seen_fps
        seen_any_fps = getattr(self, "_seen_any_call_fingerprints", None)
        if seen_any_fps is None:
            seen_any_fps = set()
            self._seen_any_call_fingerprints = seen_any_fps

        turn_call_fps: list[str] = []
        for act, obs in zip(actions, observations):
            if getattr(act, "kind", "") != "tool":
                continue
            tool_name = str(getattr(act, "tool", "") or "")
            if tool_name == "execute_code":
                code_fps_all = {fp for fp in _action_wedge_fingerprints(act) if ":code:" in fp}
                call_fp = next(iter(sorted(code_fps_all)), "") or _tool_call_fingerprint(act)
            else:
                call_fp = _tool_call_fingerprint(act)
            if call_fp:
                turn_call_fps.append(call_fp)

            if not getattr(obs, "ok", False):
                continue
            if tool_name in ("execute_code", "run_recipe", "run_primitive", "create_map"):
                if self.state is not None and getattr(self.state, "kernel_wedged", False):
                    self.state.kernel_wedged = False
                    payload = {
                        "turn": int(self.state.turn or 0),
                        "wedged_count": int(self._kernel_wedged_count),
                    }
                    if self.recorder is not None:
                        self.recorder.record("kernel_recovered", payload)
                    self._emit("kernel_recovered", payload)
                if tool_name == "execute_code":
                    code_fps = {fp for fp in _action_wedge_fingerprints(act) if ":code:" in fp}
                    if code_fps and not (code_fps <= seen_fps):
                        novel_ok_exec = True
                        novel_write_exec = True
                        seen_fps.update(code_fps)
                    continue
                if tool_name == "run_recipe":
                    tool_fp = _tool_call_fingerprint(act)
                    if tool_fp and tool_fp not in seen_fps:
                        novel_write_exec = True
                        seen_fps.add(tool_fp)
                    continue
            if tool_name in (
                "run_primitive",
                "create_map",
                "view_image",
                "read_file",
                "catalog_query",
                "verify_outputs",
            ):
                tool_fp = _tool_call_fingerprint(act)
                if tool_fp and tool_fp not in seen_fps:
                    novel_ok_exec = True
                    if tool_name in ("run_primitive", "create_map"):
                        novel_write_exec = True
                    seen_fps.add(tool_fp)

        turn_all_repeated = bool(turn_call_fps) and all(fp in seen_any_fps for fp in turn_call_fps)
        seen_any_fps.update(turn_call_fps)

        updated_deliverables = list(disk_updated_raw) if novel_write_exec else []
        if (disk_deliverables or updated_deliverables) and self.state is not None:
            for path in disk_deliverables:
                self.state.add_artifact(path)
            for path in updated_deliverables:
                self.state.add_artifact(path)
        if disk_deliverables and self.state is not None:
            for act, obs in zip(actions, observations):
                if (
                    getattr(act, "kind", "") == "tool"
                    and getattr(act, "tool", "")
                    in ("execute_code", "run_recipe", "run_primitive", "create_map")
                    and getattr(obs, "ok", False)
                ):
                    existing_obs = set()
                    for existing_p in getattr(obs, "artifacts", None) or []:
                        if not existing_p:
                            continue
                        try:
                            existing_obs.add(str(Path(str(existing_p)).resolve()).lower().replace("\\", "/"))
                        except OSError:
                            existing_obs.add(str(existing_p).lower().replace("\\", "/"))
                    for path in disk_deliverables:
                        try:
                            norm_p = str(Path(path).resolve()).lower().replace("\\", "/")
                        except OSError:
                            norm_p = path.lower().replace("\\", "/")
                        if norm_p not in existing_obs:
                            obs.artifacts.append(path)
                            existing_obs.add(norm_p)
                    break

        finish_called = any(a.kind == "tool" and a.tool == "finish" for a in actions)
        record = self._progress.observe(
            int(self.state.turn or 0),
            observations,
            self.state,
            finish_called=finish_called,
            novel_executions=1 if novel_ok_exec else 0,
            updated_artifacts=len(updated_deliverables),
        )
        if record.new_artifacts > 0 or record.updated_artifacts > 0:
            self._has_run_deliverables = True
            self._final_delivery_nudge_used = False
        elif record.ok_executions > 0:
            self._has_run_deliverables = True

        # 被用户停止 / ask_user 暂停 / finish 已收尾的这一轮不算「完整的一轮」：
        # 不再发账本事件（收尾顺序是 stop_requested → run_end，后面不该再插事件）。
        if self.state.status != "running":
            return False
        summary = self._progress.summary()
        if self._progress.stalled_rounds == 0:
            self._budget_exhausted_prompted = False
            self._consecutive_repeat_turns = 0
        elif turn_all_repeated:
            self._consecutive_repeat_turns = int(getattr(self, "_consecutive_repeat_turns", 0)) + 1
        else:
            self._consecutive_repeat_turns = 0
        if self.recorder is not None:
            self.recorder.record("progress_ledger", summary)
        self._emit("progress_ledger", summary)

        # DAIR-562 F3 / DAIR-569 P0 / W6-2：连续 stalled_rounds >= stall_abort_rounds（默认 3）触发熔断。
        # 保留既有边界，并在「非 wedge + 本次运行已产齐 output/ 正式产物 + 非连续重复同调用死循环 + 尚未触发过宽限」时
        # 给予一次最多 2 轮的收口宽限，催促立刻 verify_outputs / finish，避免 9/9 已过却被 stalled 强杀。
        abort_at = int(getattr(self.config, "stall_abort_rounds", 3) or 0)
        limit = int(getattr(self.config, "max_turns", 0) or 0)
        in_initial_diag_grace = (
            not getattr(self, "_has_executed_code", False)
            and getattr(self, "_kernel_wedged_count", 0) == 0
            and self._diagnosis_streak > 0
            and self._diagnosis_streak <= int(getattr(self.config, "max_diagnosis_turns", 3) or 3) + 1
        )
        if (
            abort_at > 0
            and self._progress.stalled_rounds >= abort_at
            and not (limit > 0 and int(self.state.turn or 0) >= limit)
            and not in_initial_diag_grace
        ):
            wedged = bool(getattr(self.state, "kernel_wedged", False))
            has_run_deliverables = bool(getattr(self, "_has_run_deliverables", False)) or any(
                not is_noise_artifact(p, self._progress._ignore)
                for p in (getattr(self.state, "artifacts", None) or [])
            )
            formal_outputs = (
                self._list_formal_output_paths(limit=8)
                if (not wedged and has_run_deliverables)
                else []
            )
            if (
                not wedged
                and formal_outputs
                and not getattr(self, "_final_delivery_nudge_used", False)
                and int(getattr(self, "_consecutive_repeat_turns", 0)) < abort_at
            ):
                self._final_delivery_nudge_used = True
                self._progress.stalled_rounds = max(0, abort_at - 2)
                self._progress.stalled = self._progress.stalled_rounds >= STALL_ROUNDS
                if not self._progress.stalled:
                    self._progress.reason = ""
                    self._progress._prompted = False
                listing = "、".join(formal_outputs)
                self._append_user(
                    f"[系统提示] 检测到 output/ 已有正式产物（{listing}），已进入最终收口宽限。"
                    "请立刻调用 verify_outputs 核验或直接调用 finish 完成交付；"
                    "若继续空转无新进展且未调用 finish，将在宽限轮次后触发熔断终止（status=stalled）。"
                )
                nudge_payload = {
                    "turn": int(self.state.turn or 0),
                    "formal_outputs": formal_outputs,
                    "stalled_rounds_after": int(self._progress.stalled_rounds),
                    "threshold": abort_at,
                }
                if self.recorder is not None:
                    self.recorder.record("final_delivery_nudge", nudge_payload)
                self._emit("final_delivery_nudge", nudge_payload)
                return False

            self.state.status = "blocked" if wedged else "stalled"
            self.state.error = (
                f"连续 {self._progress.stalled_rounds} 轮无新进展"
                f"（stalled_rounds={self._progress.stalled_rounds} ≥ {abort_at}），已触发熔断终止"
                + ("（此前发生 kernel_wedged）" if wedged else "")
            )
            payload = {
                "turn": int(self.state.turn or 0),
                "stalled_rounds": int(self._progress.stalled_rounds),
                "threshold": abort_at,
                "kernel_wedged": wedged,
                "status": self.state.status,
            }
            if self.recorder is not None:
                self.recorder.record("stall_circuit_breaker", payload)
            self._emit("stall_circuit_breaker", payload)
            return True

        if (
            abort_at >= 2
            and self._progress.stalled_rounds == 1
            and int(summary.get("exploration_budget_left", 0) or 0) == 0
            and not getattr(self, "_budget_exhausted_prompted", False)
        ):
            self._budget_exhausted_prompted = True
            self._append_user(
                f"[系统提示] 本阶段只读探索预算已用尽（连续 1/{abort_at} 轮无正式产物）。"
                "请立即把已计算的核心结果写入 output/ 正式文件，或更新任务清单/调用 finish 交付；"
                "再继续纯只读探索将触发熔断终止。"
            )
            return False

        if not self._progress.needs_stall_prompt():
            return False
        self._progress.mark_stall_prompted()
        used = f"已用 {self.state.turn}/{limit} 轮" if limit > 0 else f"已用 {self.state.turn} 轮"
        warning_block = ""
        if abort_at > 0 and self._progress.stalled_rounds == abort_at - 1:
            existing_outputs = self._list_formal_output_paths(limit=8)
            listing = ""
            if existing_outputs:
                listing = "\n当前 output/ 已有正式产物：" + "、".join(existing_outputs)
            warning_block = (
                f"{listing}\n"
                "警告：下一轮若仍无新正式产出落盘且未调用 finish，"
                "系统将直接触发熔断终止（status=stalled）。"
                "若主要成果已在 output/ 中齐备，请立刻调用 finish 交付！"
            )
        self._append_user(
            f"[系统提示] 最近 {self._progress.stalled_rounds} 轮没有新增产物、没有新增断言检查，"
            f"任务清单也没有变化（{used}）。{warning_block}\n请二选一：\n"
            "1）交付物已齐备 → **立刻**调用 finish 说明成果与关键数值；\n"
            "2）还没做完 → 明确换一种方法重规划（换什么数据/工具/参数），"
            "不要重复同样的调用。"
        )
        return False

    # ------------------------------------------------------------- task graph
    def _track_task_graph(self, action: Action, observation: Observation) -> None:
        """把这一步的产物/断言结论落到任务节点上（S4-B）。

        只记账：不改 ``observation.ok``、不触发 repair、不碰 ``state.status``。
        ``update_tasklist`` 重建节点结构；其它工具按「本步产物命中的 checks」
        把节点置 ``doing`` 并写证据，``step_verdict`` 的 ``failed`` 记到节点上
        （有失败检查的节点不能 ``done``）。
        """
        if self.state is None:
            return
        if action.tool == "update_tasklist":
            self._task_graph = TaskGraph.from_state(self.state, previous=self._task_graph)
            self._emit_task_graph_if_changed()
            return
        verdict = observation.data.get("step_verdict") if isinstance(observation.data, dict) else None
        failed = [item for item in (verdict or {}).get("failed") or [] if isinstance(item, dict)]
        judged = [item for item in (verdict or {}).get("judged") or [] if isinstance(item, dict)]
        if judged:
            # 检查事实（机器证据）记在图上：没有这条，未绑定需求的节点图在真 run 里
            # 只在 update_tasklist 那一步变过，之后永远不动（DAIR-466：末次 digest 停在 t80）。
            self._task_graph.record_checks(judged)
            # 判过的检查翻成通过 → 把该需求留在节点上的旧失败一并清掉，否则
            # "产物早就好了、节点却永远不许 done"（DAIR-472：t2 卡在 r1 的旧失败上）。
            for item in judged:
                if not item.get("ok"):
                    continue
                req_id = str(item.get("req") or "")
                node = self._task_graph.node_for_requirements([req_id])
                if node is not None:
                    self._task_graph.mark(node.id, True, "", requirement_id=req_id)
        failed_reqs = {str(item.get("req") or "") for item in failed}
        evidence = self._task_evidence(action, observation)
        # 产物命中了哪些需求的 checks → 这些节点算「动过」。没绑定需求的节点不猜。
        hit_reqs = self._requirements_hit_by(observation.artifacts)
        if hit_reqs:
            self._task_graph.record_hits(hit_reqs)
        for req_id in hit_reqs:
            if req_id in failed_reqs:
                continue
            node = self._task_graph.node_for_requirements([req_id])
            if node is not None:
                self._task_graph.mark(node.id, True, evidence, requirement_id=req_id)
        for item in failed:
            req_id = str(item.get("req") or "")
            node = self._task_graph.node_for_requirements([req_id])
            if node is None:
                continue
            detail = f"{item.get('type') or 'check'} {item.get('detail') or ''}".strip()
            self._task_graph.mark(node.id, False, detail, requirement_id=req_id)
        self._emit_task_graph_if_changed()

    def _requirements_hit_by(self, artifacts: list[str] | None) -> list[str]:
        """本步产物命中了哪些需求的 check ``path``（只做字符串匹配，不碰文件系统）。"""
        paths = {str(path) for path in (artifacts or []) if path}
        if not paths or self.state is None:
            return []
        hit: list[str] = []
        for requirement in self.state.requirements:
            for check in requirement.checks or []:
                if not isinstance(check, dict):
                    continue
                check_path = str(check.get("path") or "").strip()
                if check_path and self._path_hits_any(check_path, paths):
                    hit.append(requirement.id)
                    break
        return hit

    @staticmethod
    def _task_evidence(action: Action, observation: Observation) -> str:
        """节点证据：工具名 + 观察摘要 + 本步产物（截短，进 digest/trace 不撑体积）。"""
        parts = [str(action.tool or "")]
        summary = str(observation.summary or "").strip()
        if summary:
            parts.append(summary[:80])
        artifacts = [str(path) for path in (observation.artifacts or []) if path]
        if artifacts:
            more = "…" if len(artifacts) > 3 else ""
            parts.append("产物 " + ", ".join(artifacts[:3]) + more)
        return "｜".join(part for part in parts if part)

    def _emit_task_graph_if_changed(self) -> None:
        """节点图状态变化时发一次 ``task_graph`` 事件（同一轮不重复发）。"""
        if not self._task_graph.nodes:
            return
        digest = self._task_graph.digest()
        if digest == self._task_graph_digest:
            return
        turn = int(self.state.turn or 0) if self.state is not None else 0
        # 同一轮里的第二次变化不发，留给下一轮（trace 体积要可控）；
        # 不清 ``_task_graph_digest``，所以下一轮只要有变化就会带上最新状态发出。
        if turn == self._task_graph_emitted_turn:
            return
        self._task_graph_digest = digest
        self._task_graph_emitted_turn = turn
        if self.recorder is not None:
            self.recorder.record("task_graph", digest)
        self._emit("task_graph", digest)

    def _nudge_unfinished_tasks(self) -> bool:
        """finish 时若还有未完成节点 / 判失败的检查，给模型一条提示。

        返回 True = 确实发了一条提示，调用方据此再放一轮（``_finish_grace``）。
        以前提示写进 messages 之后循环立刻 break，模型一次都读不到 —— 两轮真 run
        实测（DAIR-472）：finish 之后没有任何 ``llm_request``，这段逻辑等于 dead code。
        只发一次、不阻断 finish、不翻 ``Observation.ok``。
        """
        if self._task_graph_nudged:
            return False
        unfinished = self._task_graph.unfinished()
        failed_checks = sum(1 for ok in self._task_graph.check_facts.values() if not ok)
        if not unfinished and not failed_checks:
            return False
        self._task_graph_nudged = True
        listed = "；".join(
            f"{node.id} {node.title}（{node.status}）" for node in unfinished[:8]
        )
        more = f"（另有 {len(unfinished) - 8} 条）" if len(unfinished) > 8 else ""
        blocked = len(self._task_graph.blocked_nodes())
        blocked_note = f"另有 {blocked} 个节点标记为 blocked；" if blocked else ""
        checks_note = (
            f"另有 {failed_checks} 条检查项被判失败；" if failed_checks else ""
        )
        self._append_user(
            f"[系统提示] 任务清单里还有 {len(unfinished)} 个节点没有完成：{listed}{more}。"
            f"{blocked_note}{checks_note}本次 finish 仍会被受理；如果这些节点其实已经做完，"
            "请补上证据/断言说明；如果没做完，请继续做完再交付。"
        )
        return True

    # ------------------------------------------------------------------ actions
    def _run_actions(
        self, actions: list[Action]
    ) -> list[tuple[Action, Observation | None]]:
        """执行本轮所有动作，**按原顺序**返回 ``(action, observation)``。

        并行的理由：模型一轮里经常同时发多个只读查询（如一次查三个数据集），
        串行时每个都要等一次完整的“读文件/查目录”。多个只读工具之间没有
        依赖，并发能省下真实等待。

        只并**连续的**一段只读动作（不跨越写操作），因为写操作可能依赖前面
        只读动作的结果，且顺序不能动。

        顺序保证：结果按 ``actions`` 的下标回填，而 ``_append_observation`` 在
        调用方按同一顺序做 —— 否则 tool_call_id 与结果会错配，模型会看到
        “参数是 A 的结果却是 B”。
        """
        results: list[tuple[Action, Observation | None]] = []
        self._stopped_on: Action | None = None
        index = 0
        total = len(actions)
        while index < total:
            action = actions[index]
            # 用户已请求停止（request_stop / web 停止按钮）：本轮剩余动作一个都不再发起。
            # 检查必须放在 _handle_action 之前 —— 那里做的第一件事就是记 tool_call，
            # 晚了就会留下“停止之后还在开新工具”的轨迹（B4 实测：停止后仍继续
            # execute_code，run 要等当前工具返回才变 stopped）。
            if self._stop_pending():
                skipped = total - index
                base = str(self.state.error or "用户中断").strip()
                self.state.error = f"用户停止（跳过后续工具 {skipped} 个）：{base}"
                break
            # 参数解析失败：不执行，直接给一条失败观察
            if action.parse_error:
                results.append(
                    (
                        action,
                        Observation(
                            ok=False,
                            summary=f"工具参数解析失败: {action.parse_error}",
                            error={"type": "ArgumentParseError", "message": action.parse_error},
                            hint="请重新输出合法的 JSON 参数。",
                        ),
                    )
                )
                index += 1
                continue

            # 收集一段连续的只读动作
            batch: list[Action] = []
            while (
                index + len(batch) < total
                and not actions[index + len(batch)].parse_error
                and self._is_parallelizable(actions[index + len(batch)])
            ):
                batch.append(actions[index + len(batch)])

            if len(batch) > 1:
                results.extend(self._run_readonly_batch(batch))
                index += len(batch)
                continue

            # 单个动作（或写操作）：串行
            observation, should_stop = self._handle_action(action)
            results.append((action, observation))
            index += 1
            if should_stop:
                self._stopped_on = action
                break
        return results

    def _is_parallelizable(self, action: Action) -> bool:
        """这个动作能否与其他只读动作并发。"""
        if action.kind != "tool":
            return False
        checker = getattr(self.registry, "is_readonly", None)
        return bool(checker and checker(action.tool))

    def _run_readonly_batch(
        self, batch: list[Action]
    ) -> list[tuple[Action, Observation | None]]:
        """并发执行一组只读动作，结果按原顺序返回。"""
        if len(batch) <= 1:
            observation, _ = self._handle_action(batch[0])
            return [(batch[0], observation)]

        ordered: list[Observation | None] = [None] * len(batch)
        workers = max(1, min(int(self.config.max_parallel_readonly), len(batch)))

        def _work(position: int, action: Action) -> None:
            try:
                observation, _ = self._handle_action(action)
            except Exception as exc:  # pragma: no cover - 防御
                logger.exception("parallel tool %s crashed", action.tool)
                observation = Observation(
                    ok=False,
                    summary=f"工具 {action.tool} 内部异常: {exc}",
                    error={"type": type(exc).__name__, "message": str(exc)},
                )
            ordered[position] = observation

        if workers == 1:
            for position, action in enumerate(batch):
                _work(position, action)
        else:
            from concurrent.futures import ThreadPoolExecutor

            with ThreadPoolExecutor(max_workers=workers, thread_name_prefix="gis-agent-ro") as pool:
                for future in [pool.submit(_work, i, a) for i, a in enumerate(batch)]:
                    future.result()
        return [(action, ordered[i]) for i, action in enumerate(batch)]

    def _handle_action(self, action: Action) -> tuple[Observation, bool]:
        """Execute one action; returns (observation, should_stop)."""
        # recorder 是可选的（未传时 `run()` 才惰性建；单测也可能不建）。
        # 这里曾直接调 self.recorder.record(...) —— 没有 recorder 时直接崩。
        if self.recorder is not None:
            self.recorder.record(
                "tool_call",
                {"tool": action.tool, "args": self._safe_args(action.args, for_trace=True)},
                # 代码块是 trace 里最有价值的证据（复盘 / 配方蒸馏都靠它），
                # 不能被默认的 4000 字符上限切掉。
                max_str=20000,
            )
        self._emit("tool_call", {"tool": action.tool, "args": self._safe_args(action.args)})

        # P3-3：工具执行前依次过 ① PermissionGate 权限分层/路径监狱 ② pre_tool Hook
        if self.permission_gate is not None:
            is_ro = bool(self.registry.is_readonly(action.tool)) if self.registry is not None else False
            allowed, err_type, reason = self.permission_gate.check_tool(
                action.tool, action.args or {}, is_readonly=is_ro
            )
            if not allowed:
                blocked_obs = Observation(
                    ok=False,
                    summary=f"权限拒绝：{reason}",
                    error={"type": err_type or "PermissionDenied", "message": reason},
                )
                if self.recorder is not None:
                    ev_name = "workspace_jail_blocked" if err_type == "WorkspaceJailViolation" else "permission_denied"
                    self.recorder.record(ev_name, {"tool": action.tool, "error_type": err_type, "reason": reason})
                    self.recorder.record(
                        "tool_result",
                        {"tool": action.tool, "ok": False, "summary": blocked_obs.summary, "artifacts": []},
                    )
                self._emit("tool_result", {"tool": action.tool, "ok": False, "summary": blocked_obs.summary})
                return blocked_obs, False

        if self.hooks is not None:
            pre_dec = self.hooks.run(
                "pre_tool",
                {"tool": action.tool, "args": dict(action.args or {}), "workspace": str(self.workspace)},
            )
            if not pre_dec.allow:
                blocked_obs = Observation(
                    ok=False,
                    summary=f"Hook 阻断（pre_tool）：{pre_dec.reason}",
                    error={"type": "HookBlocked", "message": pre_dec.reason},
                    hint=pre_dec.extra_hint,
                )
                if self.recorder is not None:
                    self.recorder.record(
                        "hook_blocked",
                        {"event": "pre_tool", "tool": action.tool, "reason": pre_dec.reason},
                    )
                    self.recorder.record(
                        "tool_result",
                        {"tool": action.tool, "ok": False, "summary": blocked_obs.summary, "artifacts": []},
                    )
                self._emit("tool_result", {"tool": action.tool, "ok": False, "summary": blocked_obs.summary})
                return blocked_obs, False

        if action.tool == "finish":
            return self._handle_finish(action)
        if action.tool == "ask_user":
            observation = self.registry.execute("ask_user", action.args, self.context)
            self.state.status = "awaiting_user"
            if self.recorder is not None:
                self.recorder.record("tool_result", {"tool": action.tool, "observation": observation.to_dict()})
            return observation, True

        if action.tool == "execute_code":
            self._has_executed_code = True
            # DAIR-562 F3：wedge 后同一动作禁止自动重试，直接置 blocked 返回（不进内核、不进 repair）。
            fps = _action_wedge_fingerprints(action)
            if fps & getattr(self, "_wedged_actions", set()):
                observation = Observation(
                    ok=False,
                    summary="已熔断（blocked）：该动作此前触发内核超时挂死（kernel_wedged=true），禁止重复执行同一动作。",
                    data={"kernel_wedged": True, "blocked": True},
                    error={
                        "type": "WedgedActionBlocked",
                        "message": "同一动作在 kernel_wedged 后不得自动重试，该步骤已置 blocked",
                        "kernel_wedged": True,
                    },
                    hint="不要重复提交导致内核挂死的代码；请立即换用纯 Python/轻量方式，或汇总当前已完成产出调用 finish。",
                )
                preflight = False
            else:
                # S6-A2：提示改到执行**前**（一次性软闸）。命中时不执行代码，返回
                # ok=True 的观察；同一 recipe 每 run 只拦一次，第二次提交直接执行。
                observation = self._preflight_recipe(action)
                preflight = observation is not None
                if not preflight:
                    observation = self._run_code_with_repair(action)
                    if _is_wedged_kernel_timeout(observation):
                        self._record_kernel_wedge(action, observation)
                    elif observation.ok:
                        # 埋点 + 提示：有高分配方候选却写了代码。每 recipe 每 run 只提示一次，
                        # 不阻断、不改 ok、不触发 repair。
                        self._note_recipe_miss(action, observation)
        else:
            if action.tool == "run_recipe":
                self._has_executed_code = True
            preflight = False
            observation = self.registry.execute(action.tool, action.args, self.context)
            observation = self._enrich_failure(observation)

        if observation.artifacts:
            for path in observation.artifacts:
                self.state.add_artifact(path)
        self._check_workspace_hygiene(observation)
        self._collect_design_note(observation)
        if self.recorder is not None:
            payload: dict[str, Any] = {
                "tool": action.tool,
                "ok": observation.ok,
                "summary": observation.summary,
                "artifacts": observation.artifacts,
            }
            # 自动绑定结果也要进 trace（DAIR-487）：否则 S5 的「绑定命中率」不可观测。
            if isinstance(observation.data, dict):
                for key in _TRACE_DATA_KEYS:
                    if key in observation.data:
                        payload[key] = observation.data[key]
            # 质量分也要进 trace：不然基准只能让模型把分数抄进 markdown，抄错/漏抄
            # 都查不出来（实测 DAIR-57 就是这么取数的）。只留 total + 三维度 +
            # 扣分项名字（详见 ``brief_quality``），detail 全文不进 trace。
            quality = None
            if isinstance(observation.data, dict) and observation.data.get("quality"):
                from ..cartography.score import brief_quality

                quality = brief_quality(observation.data["quality"])
            if quality is not None:
                payload["quality"] = quality
            self.recorder.record("tool_result", payload)
        # step 级断言放在 tool_result 之后：trace 里 ``tool_result → step_verdict``
        # 的间隔就是这一步断言的真实耗时（DAIR-455 要按这个量）。
        # 预检回合没有执行代码、也没有新产物：不能判 checks（S6-A2）。
        if not preflight:
            self._step_verdict(action, observation)
            self._frontload_decision_verify(action, observation)
        # 任务节点图（S4-B）：把本步产物/断言结论落到节点上（只记账）。
        self._track_task_graph(action, observation)
        if self.hooks is not None:
            post_dec = self.hooks.run(
                "post_tool",
                {
                    "tool": action.tool,
                    "args": dict(action.args or {}),
                    "ok": observation.ok,
                    "summary": observation.summary,
                    "artifacts": list(observation.artifacts or []),
                    "workspace": str(self.workspace),
                },
            )
            if post_dec.extra_hint:
                observation.hint = (
                    (observation.hint + "\n" + post_dec.extra_hint)
                    if observation.hint
                    else post_dec.extra_hint
                )
            if self.recorder is not None and (post_dec.extra_hint or post_dec.reason or post_dec.metadata):
                self.recorder.record(
                    "hook_post_tool",
                    {
                        "tool": action.tool,
                        "extra_hint": post_dec.extra_hint,
                        "reason": post_dec.reason,
                        "metadata": post_dec.metadata,
                    },
                )
        self._emit("tool_result", {"tool": action.tool, "ok": observation.ok, "summary": observation.summary})
        return observation, False

    def _current_decisions_mtime(self) -> float:
        try:
            path = self.workspace / "output" / "decisions.json"
            return path.stat().st_mtime if path.is_file() else 0.0
        except OSError:
            return 0.0

    def _frontload_decision_verify(self, action: Action, observation: Observation) -> None:
        """DAIR-562 F7：写完 output/decisions.json 当轮立即触发确定性前置校验（<50ms）。

        失败时把具体问题挂到本轮 observation.hint，当轮修复，避免拖到尾部堆叠多次
        verify_outputs（B2 实测尾部 3 次全失败共 40.7s）。
        """
        if action.tool not in ("execute_code", "run_recipe") or not observation.ok:
            return
        mtime = self._current_decisions_mtime()
        if mtime <= 0.0 or mtime == getattr(self, "_decisions_mtime", 0.0):
            return
        self._decisions_mtime = mtime
        dec_path = str((self.workspace / "output" / "decisions.json").resolve())
        if self.state is not None:
            self.state.add_artifact(dec_path)
        if dec_path not in observation.artifacts:
            observation.artifacts.append(dec_path)
        result = verify_decisions_fast(self.workspace)
        if not result or not result.get("checked"):
            return
        if isinstance(observation.data, dict):
            observation.data["decision_check"] = result
        elif observation.data is None:
            observation.data = {"decision_check": result}
        if not result.get("ok"):
            note = f"[决策前置校验未通过，请本轮立即修复] {result.get('summary')}"
            observation.hint = (observation.hint + "\n" + note) if observation.hint else note
        if self.recorder is not None:
            self.recorder.record("decision_verified", result)

    def _record_kernel_wedge(self, action: Action, observation: Observation) -> None:
        """记录内核超时挂死（DAIR-562 F3 / DAIR-583 P0-2）：置 kernel_wedged=True、拉黑同动作、把活跃步骤置 blocked。

        防重入保护：``ArcpyDegradedBlocked``（零执行拒绝）与 ``StepBudgetExhausted``
        （共享步预算耗尽）绝对不计 wedge、不递增 ``_kernel_wedged_count``。

        降级标记不在这里做：只有 **ArcPy 通道**的 wedge 才该切
        ``DEGRADED_FAST_GEO``，由 ``DualEngineRunner.run`` 在 arcpy 路径上自己判断；
        FastGeo 超时同样带 ``kernel_wedged=True``，在这里无条件 mark 会误废 ArcPy
        通道（DAIR-567 审查打回）。
        """
        err = getattr(observation, "error", None)
        obs_data = getattr(observation, "data", None)
        if (
            (isinstance(err, dict) and (err.get("type") in _NON_WEDGE_ERROR_TYPES or err.get("degraded_refusal") or err.get("budget_exhausted")))
            or (isinstance(obs_data, dict) and (obs_data.get("degraded_refusal") or obs_data.get("budget_exhausted")))
        ):
            return
        if self.state is not None:
            self.state.kernel_wedged = True
            for item in self.state.tasklist:
                if item.status == "running":
                    item.status = "blocked"
                    item.detail = "kernel_wedged: 单工具执行超时熔断，已终止当前步骤"
        self._kernel_wedged_count = getattr(self, "_kernel_wedged_count", 0) + 1
        if not hasattr(self, "_wedged_actions") or self._wedged_actions is None:
            self._wedged_actions = set()
        self._wedged_actions.update(_action_wedge_fingerprints(action))
        if isinstance(observation.data, dict):
            observation.data["kernel_wedged"] = True
            observation.data["blocked"] = True
        else:
            observation.data = {"kernel_wedged": True, "blocked": True}
        if isinstance(observation.error, dict):
            observation.error["kernel_wedged"] = True
        note = (
            "内核超时挂死（kernel_wedged=true）已中断并置当前步骤为 blocked；"
            "严禁重试同一代码/动作，请改用轻量方案或汇总现有产出调用 finish。"
            "涉及大路网/水文/栅格重算切忌手写纯 Python O(N²) 循环，"
            "优先改用 run_primitive（如 build_clean_road_network / isochrone_service_area / dem_hydro_preprocess）快速完成。"
        )
        if note not in (observation.hint or ""):
            observation.hint = (observation.hint + "\n" + note) if observation.hint else note
        if self.recorder is not None:
            self.recorder.record(
                "kernel_wedged",
                {
                    "tool": action.tool,
                    "turn": int(getattr(self.state, "turn", 0) or 0),
                    "wedged_count": self._kernel_wedged_count,
                    "summary": observation.summary[:300],
                },
            )
        self._emit(
            "kernel_wedged",
            {
                "tool": action.tool,
                "turn": int(getattr(self.state, "turn", 0) or 0),
                "wedged_count": self._kernel_wedged_count,
            },
        )

    # ------------------------------------------------------------- step verdict
    #: step 级断言只跑「结构体检已算过」的廉价类型（配方校验口径）。
    #: 其余类型（review 的 ``topology.*`` / ``dimension.*`` / 其余 ``conservation.*``）
    #: 需要新开内核量测，本步一律记 skipped —— 不许为此新开内核往返。
    #: ``conservation.count_matches`` 必须在内：``extractor`` 只保留 registry 里的类型，
    #: 模型给的就是这个名字，缺了它两侧词表零交集、真实 run 恒 ``checked=0``（DAIR-456）。
    _CHEAP_CHECK_TYPES = frozenset(
        {
            "vector_exists",
            "raster_exists",
            "crs_wkid",
            "feature_count_equal",
            "fields_present",
            "count_equal",
            "conservation.count_matches",
            "conservation.sum_equals",
            "dimension.unit_feasibility",
            "geodesic.planar_vs_ellipsoid",
            "conservation.mixed_unit_inversion",
            "conservation.transition_matrix",
            "raster.categorical_integrity",
            "raster.grid_alignment",
            "provenance.decision_matches_execution",
        }
    )

    def _step_verdict(self, action: Action, observation: Observation) -> None:
        """把「本步新增产物」与需求 ``checks`` 对一遍，结论写进观察（**建议，不拦截**）。

        硬规则（S3-B）：绝不改 ``observation.ok``、不中断循环、不触发 repair。
        S2 的教训是守卫一旦能拦，一次误报就要 4 轮返工；这里只往观察里加
        ``data["step_verdict"]`` 与一句 hint，让模型自己决定要不要修。

        事实优先复用 ``Verifier.structural_check`` 已经算过并缓存的记录，缺的用
        ``cheap_facts.workspace_fact`` 从工作区文件系统补（DAIR-471）；两条路都
        **不新开内核往返**。都拿不到事实的检查项记 ``skipped``，并在下一次
        ``verify_outputs`` 之后再判一次；已经判 false 的检查项在钩子步重判（DAIR-473）——
        产物后来补上了要能翻案，否则那条 false 永远留在节点上。挂起队列按检查项
        ``(path, req, type)`` 存，验收补判只判挂起的那几条，已判过的不跟着同一 path
        的兄弟每轮重刷（DAIR-462）。
        """
        if not self.config.step_verdict_enabled:
            return
        if self.state is None:
            return
        current = set(self.state.artifacts)
        if not any(bool(getattr(req, "checks", None)) for req in (self.state.requirements or ())):
            self._last_step_artifacts = current
            return
        fresh = current - self._last_step_artifacts
        self._last_step_artifacts = current
        # 钩子本来只挂在 execute_code / run_recipe 成功后。再加一条：上一次因「事实还没到」
        # 而跳过的检查项，在 ``verify_outputs`` 这一步补判一次 —— 事实就是那一步产生的，
        # 不补判的话基准路径上 ``checked`` 恒为 0（DAIR-458）。验收失败的那次也算：
        # 事实已经算出来了，判不判与验收结论无关。
        verify = action.tool == "verify_outputs"
        retry = verify and bool(self._pending_step_checks)
        hook = action.tool in ("execute_code", "run_recipe")
        if not (observation.ok or retry):
            # 失败的步骤不判定（不往失败上加断言噪声），但命中本步产物的廉价检查项要挂起：
            # 产物确实被登记了，等下一次验收有事实了再判。既不判也不挂起，这些 checks
            # 就永远判不到了（DAIR-458 实测：一次失败的 ``create_map`` 把已有的
            # landcover_clip 登记成产物，r2 的 checks 就此丢掉）。
            # 只挂 ``fresh``：已判 false 的那条已经在重判队列里，再挂进 pending 会让
            # 验收补判把同一条失败每轮重刷一遍（DAIR-462）。
            if fresh:
                self._pending_step_checks |= self._cheap_check_keys_hitting(fresh)
            return
        if hook:
            # 已判 false 的检查项每一步都重判一次（纯文件系统读取，0.1ms 级）：产物补上
            # 之后要能翻案，否则那条 false 永远留在 check_facts 里，节点永远出不了 done
            # （DAIR-472：dem_clip 在 seq 25 判 false，产物早已生成，finish 时仍是 1）。
            scope = self._check_keys_hitting(fresh) | self._check_keys_hitting(self._failed_step_checks)
        elif retry or (verify and fresh):
            # 补判只判「挂起的那几条」+ 本步新增产物命中的检查项：挂起队列按检查项存，
            # 同一 path 上已判过的那条不再被兄弟拖着重判（DAIR-462）。
            scope = self._check_keys_hitting(fresh) | set(self._pending_step_checks)
        else:
            # 成功的非 hook 工具（create_map 等）也会登记产物：只挂起、不判定，
            # 交给下一次验收补判；否则它永远不再算「本步新增」，那条 check 永久漏判
            # （DAIR-462）。
            self._pending_step_checks |= self._cheap_check_keys_hitting(fresh)
            return
        if not scope and not (hook and fresh):
            return

        facts = self._cached_structural_facts()
        checked = 0
        passed = 0
        matched = 0
        # 之前挂着的先继承下来：本步若没轮到它们（scope 里没有），不能丢。
        pending: set[tuple[str, str, str]] = set(self._pending_step_checks)
        failed: list[dict[str, Any]] = []
        #: 本步**新**判失败的检查（提示只给这些）：重判同一处失败不重复催模型。
        newly_failed: list[dict[str, Any]] = []
        skipped: list[dict[str, Any]] = []
        #: 本步**真的判出结论**的检查（含通过），供 TaskGraph 记账（DAIR-467）。
        judged: list[dict[str, Any]] = []
        #: 重判了、结论还是 false 的检查。它们不算「新证据」，否则账本会把
        #: 「一直没修好」误当成每轮都有进展，stall 永远不会报（DAIR-467 的效果会被抹掉）。
        rejudged: list[str] = []
        was_failed = set(self._failed_step_checks)
        for requirement in self.state.requirements:
            for check in requirement.checks or []:
                if not isinstance(check, dict):
                    continue
                check_path = str(check.get("path") or "").strip()
                if not check_path:
                    continue
                kind = str(check.get("type") or "")
                key = (check_path, requirement.id, kind)
                if key not in scope:
                    continue
                matched += 1
                # DAIR-562 F1：未能在题面 grounding 的检查项降级为 unverifiable，不参与判决。
                if check.get("unverifiable") or str(getattr(requirement, "status", "")).lower() == "unverifiable":
                    self._note_skip(skipped, requirement.id, kind, "unverifiable")
                    pending.discard(key)
                    continue
                if kind not in self._CHEAP_CHECK_TYPES:
                    self._note_skip(skipped, requirement.id, kind, "not cheap")
                    continue
                if kind in {"conservation.sum_equals", "dimension.unit_feasibility"}:
                    verdict, detail = self._eval_cheap_check(kind, check, {"path": check_path})
                else:
                    record = self._cheap_fact(check_path, facts)
                    verdict, detail = self._eval_cheap_check(kind, check, record) if record else (None, "")
                if verdict is None:
                    self._note_skip(skipped, requirement.id, kind, "no cheap facts")
                    # 产物还在就留到下一次验收之后再判；产物已被删掉的不再挂着。
                    if self._path_hits_any(check_path, current):
                        pending.add(key)
                    continue
                pending.discard(key)
                checked += 1
                judged.append(
                    {"req": requirement.id, "type": kind, "path": check_path, "ok": bool(verdict)}
                )
                if verdict:
                    passed += 1
                    self._failed_step_checks.discard(check_path)
                else:
                    item = {
                        "req": requirement.id,
                        "type": kind,
                        "detail": detail,
                        "path": check_path,
                    }
                    failed.append(item)
                    if check_path not in was_failed:
                        newly_failed.append(item)
                    else:
                        rejudged.append(check_path)
                    self._failed_step_checks.add(check_path)

        # DAIR-562 F5：本步刚写出带面积字段的 shapefile / decisions.json 时，自动跑毫秒级
        # 纯 Python 守恒 + 分组量纲检查（conservation.sum_equals / dimension.unit_feasibility），
        # 即使需求提取器未显式写出这两条 check 也能第一时间拦截。
        if hook and fresh:
            seen_types = {(item.get("type"), item.get("path")) for item in judged}
            for item in run_workspace_conservation_checks(self.workspace):
                ctype = str(item.get("type") or "")
                cpath = str(item.get("path") or "")
                if (ctype, cpath) in seen_types:
                    continue
                if cpath and not self._path_hits_any(cpath, fresh) and cpath != "output/decisions.json":
                    continue
                matched += 1
                checked += 1
                ok_flag = bool(item.get("ok"))
                judged.append({"req": "auto", "type": ctype, "path": cpath, "ok": ok_flag})
                if ok_flag:
                    passed += 1
                else:
                    fail_entry = {
                        "req": "auto",
                        "type": ctype,
                        "detail": str(item.get("detail") or ""),
                        "path": cpath,
                    }
                    failed.append(fail_entry)
                    newly_failed.append(fail_entry)
        # DAIR-564 §3.1：单步写盘检测到 decisions.json 或新空间产物时，非阻断附加快速
        # 确定性 invariant_flags 到 step_verdict 与 hint，促使模型当轮修正（绝不改 observation.ok）。
        invariant_flags: list[dict[str, Any]] = []
        if hook and fresh and getattr(self.config, "invariant_gate_enabled", True):
            try:
                from ..review.invariants import run_invariant_audit

                prov_snap = (
                    getattr(self.provenance_tracker, "snapshot", None)
                    if self.provenance_tracker is not None
                    else None
                )
                inv_rep = run_invariant_audit(
                    self.workspace,
                    forensics=self._get_forensics_report(run_if_missing=False),
                    provenance=prov_snap,
                    provenance_mode="verify",
                    max_topo_seconds=1.0,
                    allow_fast_python=False,
                )
                for f in inv_rep.blocking_failures:
                    invariant_flags.append(
                        {
                            "code": f.code,
                            "severity": f.severity,
                            "dataset": f.dataset,
                            "message": f.message,
                        }
                    )
                    if not any(f.message in str(item.get("detail") or "") for item in failed):
                        matched += 1
                        checked += 1
                        fail_entry = {
                            "req": "invariant",
                            "type": f.code,
                            "detail": f.message,
                            "path": f.dataset,
                        }
                        failed.append(fail_entry)
                        newly_failed.append(fail_entry)
                        judged.append({"req": "invariant", "type": f.code, "path": f.dataset, "ok": False})
            except Exception as exc:
                logger.debug("step invariant flags failed: %s", exc)

        # 产物已被删掉的挂起项一并清掉，不然后面每次验收都白判一遍。
        self._pending_step_checks = {key for key in pending if self._path_hits_any(key[0], current)}
        if not matched:
            return
        # 只剩被去重的 skipped（没判出新结论）：不发空事件，别往 trace 里加噪声（DAIR-462）。
        if not (checked or skipped or failed):
            return

        payload = {
            "checked": checked,
            "passed": passed,
            "failed": failed,
            "skipped": skipped,
            "judged": judged,
            # 结论没变的重判（不算新证据；progress 账本会把它从 checked 里扣掉）
            "rejudged": rejudged,
        }
        if invariant_flags:
            payload["invariant_flags"] = invariant_flags
        if isinstance(observation.data, dict):
            observation.data["step_verdict"] = payload
        elif observation.data is None:
            observation.data = {"step_verdict": payload}
        else:
            observation.data = {"result": observation.data, "step_verdict": payload}
        if newly_failed:
            first = newly_failed[0]
            more = f"（另有 {len(newly_failed) - 1} 条）" if len(newly_failed) > 1 else ""
            note = f"本步产物与需求 {first['req']} 不符：{first['detail']}{more}（先修再继续）"
            observation.hint = (observation.hint + "\n" + note) if observation.hint else note
        if self.recorder is not None:
            self.recorder.record("step_verdict", payload)

    def _cheap_fact(
        self, check_path: str, facts: dict[str, dict[str, Any]]
    ) -> dict[str, Any] | None:
        """一条检查项的事实：``verify_outputs`` 缓存优先，缺字段用工作区事实补齐。

        缓存是 arcpy 量过的，最准；但它只有 ``verify_outputs`` 会写（DAIR-469 真 run
        一次都没调），而且内核没起来时那份记录只有 ``exists``/``size``、没有 ``kind``。
        所以再叠一层 ``cheap_facts.workspace_fact``（纯文件系统，不开内核往返）：
        缓存缺什么就用它补，缓存完全没有就直接用它。两处都没有返回 ``None``，
        调用方记 ``skipped``（**不猜**）。

        前缀匹配到的是另一个对象（GDB 容器 ↔ 成员）时，缓存只在工作区事实缺该
        字段时补位：容器记录的 ``exists``/``kind`` 不能拿来代表成员（DAIR-500）。
        """
        cached = self._cached_record(check_path, facts)
        fallback = workspace_fact(self.workspace, check_path)
        if cached is None:
            return fallback
        if fallback is None:
            return cached
        if self._rel_norm(str(cached.get("path") or "")) == self._rel_norm(check_path):
            # 同一对象：arcpy 量过的缓存更准，盖掉工作区事实。
            merged = dict(fallback)
            merged.update({key: value for key, value in cached.items() if value is not None})
            return merged
        # 前缀命中的是容器（``x.gdb``）↔ 成员的另一端，不是同一个对象：
        # 以检查项自己路径上的工作区事实为准，容器记录只补它缺的字段。
        # 否则容器的 ``kind``（GDB 目录的 dataType 是 ``Workspace``）会把成员判出的
        # ``FeatureClass`` 盖掉，成员 check 永远 ``skipped: no cheap facts``（DAIR-500）。
        merged = dict(cached)
        merged.update({key: value for key, value in fallback.items() if value is not None})
        return merged

    def _check_keys_hitting(self, targets: set[str]) -> set[tuple[str, str, str]]:
        """命中 ``targets`` 的检查项键 ``(path, req, type)``（含非廉价类型：留给 skipped 记账）。"""
        keys: set[tuple[str, str, str]] = set()
        if not targets:
            return keys
        for requirement in self.state.requirements:
            for check in requirement.checks or []:
                if not isinstance(check, dict):
                    continue
                check_path = str(check.get("path") or "").strip()
                if check_path and self._path_hits_any(check_path, targets):
                    keys.add((check_path, requirement.id, str(check.get("type") or "")))
        return keys

    def _cheap_check_keys_hitting(self, targets: set[str]) -> set[tuple[str, str, str]]:
        """命中 ``targets`` 的**廉价**检查项键（挂起队列用；没算事实，只是记账）。"""
        return {
            key for key in self._check_keys_hitting(targets) if key[2] in self._CHEAP_CHECK_TYPES
        }

    def _note_skip(
        self, skipped: list[dict[str, Any]], req_id: str, kind: str, reason: str
    ) -> None:
        """同一条 ``(req, type, reason)`` 的 skipped 只记一次（DAIR-462）。

        事实永远不到的挂起项每轮验收都会被重新看一眼，但每轮都往 trace 里写一条
        内容相同的 skipped 只是噪声；pending 保留继续等事实。
        """
        key = (req_id, kind, reason)
        if key in self._reported_step_skips:
            return
        self._reported_step_skips.add(key)
        skipped.append({"req": req_id, "type": kind, "reason": reason})

    def _cached_structural_facts(self) -> dict[str, dict[str, Any]]:
        """摊平 ``Verifier.structural_check`` 的缓存：工作区相对路径 → 最近一次事实。

        只读缓存，绝不主动调 ``structural_check``（那是一次内核往返）。缓存键含
        产物 mtime/size，后写入的条目更新，所以「后写覆盖先写」就是最新事实。
        """
        cache = getattr(self.verifier, "_structural_cache", None)
        if not isinstance(cache, dict):
            return {}
        try:
            entries = list(cache.values())
        except Exception:
            return {}
        facts: dict[str, dict[str, Any]] = {}
        for records in entries:
            for record in records or []:
                if not isinstance(record, dict):
                    continue
                path = str(record.get("path") or "").strip()
                if path:
                    facts[self._rel_norm(path)] = record
        return facts

    def _workspace_norm(self) -> str:
        """工作区绝对路径的归一化形态（缓存：``resolve()`` 在 Windows 上约 1ms）。"""
        cached = getattr(self, "_ws_norm_cache", None)
        if cached is None:
            try:
                cached = str(self.workspace.resolve())
            except Exception:
                cached = str(self.workspace)
            cached = cached.replace("\\", "/").rstrip("/").lower()
            self._ws_norm_cache = cached
        return cached

    def _rel_norm(self, path: str) -> str:
        """统一成「工作区相对、正斜杠、小写」的路径，供前缀匹配与事实查找。

        只用字符串比较，**不碰文件系统**：``Path.resolve()`` 在 Windows 上每次
        约 1ms（nt._getfinalpathname），每步跑十几个就是十几毫秒，比断言本身贵。
        """
        text = str(path or "").strip().replace("\\", "/")
        if not text:
            return ""
        ws = self._workspace_norm()
        lowered = text.lower()
        if lowered == ws:
            return ""
        if lowered.startswith(ws + "/"):
            text = text[len(ws) + 1 :]
        return text.strip("/").lower()

    def _path_hits_any(self, check_path: str, fresh: set[str]) -> bool:
        """检查项的 ``path`` 与本步新增产物是否前缀匹配（两个方向都算）。"""
        wanted = self._rel_norm(check_path)
        if not wanted:
            return False
        for artifact in fresh:
            got = self._rel_norm(artifact)
            if not got:
                continue
            if got == wanted or got.startswith(wanted + "/") or wanted.startswith(got + "/"):
                return True
        return False

    def _cached_record(self, check_path: str, facts: dict[str, dict[str, Any]]) -> dict[str, Any] | None:
        """按检查项路径找事实；``.gdb`` 内外互相指向时退一步按前缀找。"""
        wanted = self._rel_norm(check_path)
        if not wanted:
            return None
        record = facts.get(wanted)
        if record is not None:
            return record
        for key, candidate in facts.items():
            if key.startswith(wanted + "/") or wanted.startswith(key + "/"):
                return candidate
        return None

    def _eval_cheap_check(
        self, kind: str, check: dict[str, Any], record: dict[str, Any]
    ) -> tuple[bool | None, str]:
        """用一条已缓存的结构体检记录判一个廉价检查项。

        返回 ``(None, "")`` = 事实不够、判不了（调用方记 skipped），**不许猜**。
        ``count_equal`` 与 ``feature_count_equal`` 同口径（要素/行数相等）：代码里
        没有叫 ``count_equal`` 的断言实现，只有配方断言 ``feature_count_equal``。
        ``conservation.count_matches`` 取 ``expected``（任务声明的期望值）与
        ``feature_count`` 比，与 ``assertions._count_matches`` 的语义一致。
        """
        expected = check.get("value", check.get("expected"))
        exists = record.get("exists")
        record_kind = str(record.get("kind") or "")
        is_raster = record_kind == "RasterDataset" or "band_count" in record
        is_vector = record_kind in {"FeatureClass", "ShapeFile", "Table"} or bool(record.get("geom_type"))
        if kind in {"vector_exists", "raster_exists"}:
            if exists is None:
                return None, ""
            if not exists:
                return False, f"{check.get('path')} 不存在"
            if kind == "raster_exists":
                if is_raster:
                    return True, ""
                if is_vector:
                    return False, f"{check.get('path')} 实际是 {record_kind or '矢量'}，不是栅格"
                return None, ""
            if is_vector:
                return True, ""
            if is_raster:
                return False, f"{check.get('path')} 实际是栅格，不是矢量"
            return None, ""
        if kind == "crs_wkid":
            wkid = record.get("wkid")
            if wkid is None or expected is None:
                return None, ""
            try:
                ok = int(wkid) == int(expected)
            except (TypeError, ValueError):
                return None, ""
            return ok, f"wkid={wkid}，需求={expected}"
        if kind in {"feature_count_equal", "count_equal", "conservation.count_matches"}:
            count = record.get("feature_count")
            if count is None or expected is None:
                return None, ""
            try:
                ok = int(count) == int(expected)
            except (TypeError, ValueError):
                return None, ""
            return ok, f"要素数={count}，需求={expected}"
        if kind == "fields_present":
            fields = record.get("fields")
            if not isinstance(fields, list):
                return None, ""
            raw_required = expected if isinstance(expected, (list, tuple)) else [expected]
            required = [str(item) for item in raw_required if item is not None]
            if not required:
                return None, ""
            present = [str(item) for item in fields]
            missing = [item for item in required if item not in present]
            return not missing, f"缺字段 {missing}（现有 {len(present)} 个）"
        if kind in {"conservation.sum_equals", "dimension.unit_feasibility"}:
            check_path = str(check.get("path") or record.get("path") or "").strip() or None
            rel_tol = float(check.get("rel_tol", 0.02) or 0.02)
            shift_threshold = float(check.get("shift_threshold", 10.0) or 10.0)
            outcomes = run_workspace_conservation_checks(
                self.workspace,
                target_path=check_path if (check_path and check_path.lower().endswith(".shp")) else None,
                rel_tol=rel_tol,
                shift_threshold=shift_threshold,
            )
            matched_outcomes = [item for item in outcomes if item.get("type") == kind]
            if not matched_outcomes:
                return None, ""
            failed_items = [item for item in matched_outcomes if not item.get("ok")]
            if failed_items:
                return False, "；".join(str(item.get("detail") or "") for item in failed_items[:3])
            return True, str(matched_outcomes[0].get("detail") or "")
        return None, ""

    def _check_workspace_hygiene(self, observation: Observation) -> None:
        """根目录意外项 + output/ 下过程残留，都及时提醒。"""
        try:
            strays = sorted(
                p.name
                for p in self.workspace.iterdir()
                if p.name not in _ALLOWED_ROOT and not p.name.startswith(".")
            )
        except Exception:
            return
        fresh = [name for name in strays if name not in self._hygiene_warned]
        if fresh:
            self._hygiene_warned.update(fresh)
            note = (
                "工作区根目录出现预期外的项："
                + ", ".join(fresh[:5])
                + "。产出必须写在 output/ 下；这通常是 Windows 路径反斜杠转义错误"
                "（如 `\"...\\data\\...\"`）导致，请核对路径（用原始字符串或正斜杠）并清理误建目录。"
            )
            observation.hint = (observation.hint + "\n" + note) if observation.hint else note
            self.recorder and self.recorder.record("workspace_hygiene", {"strays": fresh[:8]})
        # output/ 的残留要单独扫：根目录干净不代表交付目录干净
        self._warn_output_residue(observation)

    def _warn_output_residue(self, observation: Observation) -> None:
        """output/ 下的下划线临时件要**及时**提醒，别拖到最终验收。

        实测 14 届任务二a：模型把 `_mp_fix.shp/.dbf` 落在 output/ 里，一直到
        交付卫生断言才被抳住——那时 60 轮已经用尽，模型想清也来不及了。
        这里每轮扫一遍（只扫两层、跳过 .gdb），把清单塞进观察提示。
        """
        out = self.workspace / "output"
        if not out.is_dir():
            return
        found: list[str] = []
        try:
            for entry in os.scandir(out):
                if entry.is_file() and entry.name.startswith("_"):
                    found.append(entry.name)
                elif entry.is_dir() and not entry.name.lower().endswith(".gdb"):
                    for sub in os.scandir(entry.path):
                        if sub.is_file() and sub.name.startswith("_"):
                            found.append(f"{entry.name}/{sub.name}")
        except OSError:
            return
        fresh = sorted(n for n in found if n not in self._hygiene_warned)
        if not fresh:
            return
        self._hygiene_warned.update(fresh)
        note = (
            "output/ 下发现过程残留（下划线开头的临时件）："
            + "、".join(fresh[:5])
            + "。请勿在运行中途用 os.remove 删写 output/ 文件（易触发 ArcPy 数据集锁死）；"
            "临时件将在 run 收尾自动清理。"
        )
        observation.hint = (observation.hint + "\n" + note) if observation.hint else note
        self.recorder and self.recorder.record("output_residue", {"files": fresh[:8]})

    def _collect_design_note(self, observation: Observation) -> None:
        """把制图配方回传的"设计说明"记下来，写入项目日志（下次同主题出图可沿用）。"""
        data = observation.data if isinstance(observation.data, dict) else {}
        candidates = [data, data.get("result"), data.get("design"), data.get("spec")]
        for candidate in candidates:
            if not isinstance(candidate, dict):
                continue
            note = candidate.get("design_note") or candidate.get("summary_note")
            if note and str(note) not in self._design_notes:
                self._design_notes.append(str(note)[:400])
                self.recorder and self.recorder.record("map_design", {"design_note": str(note)[:400]})
                return

    def _run_code_with_repair(self, action: Action) -> Observation:
        # 整个 execute_code 调用（首次执行 + 所有修复重跑）共用一个墙钟预算：
        # 超时是**这一步**的上限，不是每次执行的上限。否则 400s 的调用会被
        # 修复循环重跑 3 次、变成 1019s（DAIR-470 真 run 实测）。
        from .tools import effective_exec_timeout

        budget = effective_exec_timeout(action.args, self.context, self.config.exec_timeout)
        cfg_cap = float(getattr(self.config, "max_exec_timeout", 0.0) or 0.0)
        if cfg_cap > 0:
            budget = min(budget, cfg_cap)
        if getattr(self, "_kernel_wedged_count", 0) > 0:
            # 发生过内核挂死后收紧单步上限，避免再次长挂拖死整 run（DAIR-562 F3）。
            budget = min(budget, 45.0)
        deadline = time.monotonic() + budget
        args_with_budget = dict(action.args or {})
        args_with_budget["timeout_seconds"] = budget
        observation = self.registry.execute("execute_code", args_with_budget, self.context)
        observation = self._enrich_failure(observation)
        if observation.ok or self.repairer is None:
            return observation
        err_type = str((observation.error or {}).get("type") or "")
        if err_type in _NO_REPAIR_ERROR_TYPES:
            return observation
        if _is_wedged_kernel_timeout(observation):
            # 内核挂死后修复循环只会把同一段代码再跑一遍（DAIR-472 / DAIR-562 F3）。
            # 超时是「这步不能这么跑」，不是「代码写错」，直接交回主循环置 blocked。
            return observation

        catalog_digest = self._focused_catalog_digest(str(action.args.get("code", "")))
        recipes_digest = self._recipes_digest(str(action.args.get("description", "")))

        def _on_attempt(record: Any) -> None:
            self.recorder.record("repair_attempt", record.to_dict())
            self._emit("repair_attempt", record.to_dict())

        initial_engine: str | None = None
        if isinstance(observation.data, dict):
            raw_eng = str(observation.data.get("engine") or "").strip().lower()
            if raw_eng in ("fast_geo", "arcpy"):
                initial_engine = raw_eng

        try:
            repair_kwargs: dict[str, Any] = {
                "intent": str(action.args.get("description", "") or self.state.goal),
                "code": str(action.args.get("code", "") or ""),
                "observation": observation,
                "catalog_digest": catalog_digest,
                "recipes_digest": recipes_digest,
                "timeout": budget,
                "workspace": str(self.workspace),
                "on_attempt": _on_attempt,
                "deadline": deadline,
                "preferred_engine": initial_engine,
                "gis_agent_frozen": bool(getattr(self.context, "gis_agent_frozen", False)),
                "recorder": self.recorder,
            }
            try:
                repaired, fixed_code, attempts = self.repairer.run(**repair_kwargs)
            except TypeError:
                # 兼容仅声明旧签名的单测桩对象
                for extra_k in ("preferred_engine", "gis_agent_frozen", "recorder"):
                    repair_kwargs.pop(extra_k, None)
                repaired, fixed_code, attempts = self.repairer.run(**repair_kwargs)
        except Exception as exc:
            # 修复本身出错（最典型的是修复时模型网关断了）不能把整个 run 拖死：
            # 以前 LLMError 会一路冒到 runner，整次运行记成 runner_error、产物作废。
            # 修复是可选加速——交回原始失败观察，下一轮模型调用若也不通，
            # 循环会按 llm_unavailable 优雅退出（已跑出的产物不受影响）。
            logger.warning("repair failed: %s", exc)
            self.recorder.record("repair_error", {"error": str(exc)[:300]})
            self._emit("repair_error", {"error": str(exc)[:200]})
            return observation
        if repaired.ok:
            for path in repaired.artifacts:
                self.state.add_artifact(path)
            # DAIR-583 P0-1 & P0-3：自动修复成功后同样补记执行血缘并封存 decisions.json 取证哈希
            try:
                from ..forensics.profiler import load_forensics_report
                from ..runtime.provenance import (
                    ProvenanceTracker,
                    seal_decisions_evidence,
                    verify_and_bind_provenance,
                )

                tracker = self.provenance_tracker or getattr(self.context, "provenance", None)
                if tracker is None:
                    tracker = ProvenanceTracker(self.workspace)
                    self.provenance_tracker = tracker
                    if self.context is not None:
                        self.context.provenance = tracker
                eng_raw = str(
                    (repaired.data.get("engine") if isinstance(repaired.data, dict) else "")
                    or getattr(self.code_runner, "last_backend", "")
                    or "fast_geo"
                )
                eng_lit = "arcpy" if "arcpy" in eng_raw.lower() else "fast_geo"
                forensics_rep = load_forensics_report(self.workspace)
                tracker.record_execution(
                    fixed_code or str(action.args.get("code", "") or ""),
                    engine=eng_lit,
                    ok=True,
                    artifacts=repaired.artifacts,
                    forensics=forensics_rep,
                )
                if (self.workspace / "output" / "decisions.json").is_file():
                    if self.recorder is not None and hasattr(self.recorder, "flush"):
                        self.recorder.flush()
                    trace_p = getattr(self.recorder, "jsonl_path", None)
                    if getattr(self.config, "provenance_autofill_missing", False):
                        verify_and_bind_provenance(
                            self.workspace,
                            tracker.snapshot,
                            forensics_rep,
                            mode="autofill_missing",
                            seal_evidence=True,
                            trace_path=trace_p,
                        )
                    else:
                        seal_decisions_evidence(
                            self.workspace,
                            tracker.snapshot,
                            trace_path=trace_p,
                        )
            except Exception as exc:
                logger.debug("repaired execution provenance record failed: %s", exc)
            return Observation(
                ok=True,
                summary=f"{repaired.summary}（自动修复 {len(attempts)} 次）",
                data=repaired.data,
                artifacts=repaired.artifacts,
                images=repaired.images,
            )
        return Observation(
            ok=False,
            summary=f"{repaired.summary}；自动修复 {len(attempts)} 次仍未成功",
            data=repaired.data,
            error=repaired.error,
            hint=repaired.hint,
        )

    def _handle_finish(self, action: Action) -> tuple[Observation, bool]:
        observation = self.registry.execute("finish", action.args, self.context)
        self._finish_summary = str(observation.summary or "")
        # finish 是提前返回的：这里显式补一条 tool_result 事件，界面才能把答复
        # 渲染成独立的 "● Agent" 块（否则答复只存在于 final_summary 里，用户看不到）。
        self.recorder.record(
            "tool_result",
            {"tool": "finish", "ok": observation.ok, "summary": observation.summary, "artifacts": observation.artifacts},
        )
        self._emit("tool_result", {"tool": "finish", "ok": observation.ok, "summary": observation.summary})
        gate = self._finish_review_gate(observation)
        if gate is not None:
            return gate, False
        if self.verifier is not None:
            verdict = self.verifier.verify(self.state)
        elif getattr(self.config, "invariant_gate_enabled", True):
            # 即使未配置 LLM Verifier，确定性空间物理与守恒硬门禁依然必跑（DAIR-564 §3.1）
            from ..review.invariants import run_invariant_audit

            prov_snap = (
                getattr(self.provenance_tracker, "snapshot", None)
                if self.provenance_tracker is not None
                else None
            )
            inv_rep = run_invariant_audit(
                self.workspace,
                forensics=self._get_forensics_report(run_if_missing=False),
                provenance=prov_snap,
                provenance_mode="autofill_missing" if getattr(self.config, "provenance_autofill_missing", False) else "verify",
            )
            verdict = {
                "pass": inv_rep.passed,
                "summary": inv_rep.summary,
                "invariant_audit": inv_rep.to_dict(),
                "gis_contract_block": inv_rep.gis_contract_block,
                "hard_block": inv_rep.hard_block,
                "problems": [f"{f.code}: {f.message}" for f in inv_rep.blocking_failures],
                "missing": [],
                "repair_hint": "；".join(f.detail or f.message for f in inv_rep.blocking_failures[:3]),
            }
        else:
            verdict = {"pass": True, "summary": "未配置验证器"}
        # T1 触发器：首验未全绿 → 记录 N=4 升级决策（只增不减，A 道不触发）。
        self._record_ttc_escalation(verdict)
        # DAIR-617 Phase 3d 真执行接线：B 道确定性反证 / C 道异构 Critic。
        # A 道（model_proof 两项均 False 或无 proof）原样返回：零额外调用、零行为变化。
        verdict = self._apply_phase3d_verification(verdict)
        # 双复核结论进验收数据（成果包/溯源/UI 都能看到）；没开启时不塞空字段。
        review = dict(getattr(self.state, "review", {}) or {})
        if getattr(self.config, "review_enabled", False) and review:
            verdict = {**verdict, "review": review}
        # 同一套证据被同一个理由连拒多次时，再拒一次也不可能变好（实测：组合任务
        # 连拒 4 次，每次 40~80s 的语义验收，产物一个字节都没变，最后 status=failed）。
        # 产物清单没变且拒绝理由完全一致 → 降级通过，但把原因写进 summary。
        signature = self._rejection_signature(verdict)
        artifacts_now = self._artifact_signature()
        repeated = bool(
            not verdict.get("pass")
            # 合规阻断与 5 类 GIS 合约硬门禁（DAIR-564 §3.1）永久禁止走同理由重复降级放行：
            # 宁可明确 status="failed" 暴露物理/守恒/溯源错误，绝不静默洗白为 C/D。
            and not verdict.get("hard_block")
            and not verdict.get("gis_contract_block")
            # 签名全空 = 没拿到任何具体理由，那就不存在“同一理由”，不许降级
            and any(signature)
            and self._last_rejection is not None
            and self._last_rejection == (signature, artifacts_now)
        )
        self._last_rejection = (signature, artifacts_now) if not verdict.get("pass") else None
        if repeated:
            verdict = dict(verdict)
            verdict["pass"] = True
            verdict["degraded"] = True
            verdict["summary"] = "验收降级通过（同一理由重复拒绝且产物未变）：" + str(verdict.get("summary", ""))
        if self.hooks is not None:
            verify_dec = self.hooks.run(
                "on_verify",
                {
                    "verdict": dict(verdict),
                    "artifacts": list(getattr(self.state, "artifacts", None) or []),
                    "workspace": str(self.workspace),
                    "summary": str(observation.summary or ""),
                },
            )
            if not verify_dec.allow:
                verdict = dict(verdict)
                verdict["pass"] = False
                v_reason = verify_dec.reason or "on_verify hook 未通过"
                problems = list(verdict.get("problems") or [])
                problems.append(f"HOOK_ON_VERIFY: {v_reason}")
                verdict["problems"] = problems
                verdict["summary"] = f"{verdict.get('summary') or ''}；Hook(on_verify) 阻断：{v_reason}".lstrip("；")
                if verify_dec.extra_hint:
                    old_hint = str(verdict.get("repair_hint") or "")
                    verdict["repair_hint"] = f"{old_hint}\n{verify_dec.extra_hint}".strip()
                if self.recorder is not None:
                    self.recorder.record(
                        "hook_blocked",
                        {"event": "on_verify", "reason": v_reason},
                    )
        self.recorder.record("verification", verdict)
        self._emit("verification", verdict)

        # DAIR-583 P1-4：把显式语义验收状态写入 TaskState.verification，确保落盘 run JSON 与报告可见
        sem_obj = verdict.get("semantic") if isinstance(verdict.get("semantic"), dict) else {}
        sem_status = str(verdict.get("semantic_status") or sem_obj.get("status") or "")
        if not sem_status:
            if sem_obj.get("unavailable"):
                sem_status = "unavailable"
            elif sem_obj.get("skipped"):
                sem_status = "skipped"
            elif sem_obj.get("pass") is True:
                sem_status = "passed"
            elif sem_obj.get("pass") is False:
                sem_status = "failed"
            else:
                sem_status = "skipped"
        sem_verified = bool(
            verdict.get("semantic_verified")
            if "semantic_verified" in verdict
            else (sem_status == "passed" and sem_obj.get("pass") is True)
        )
        sem_unavail = bool(
            verdict.get("semantic_unavailable")
            if "semantic_unavailable" in verdict
            else (sem_status == "unavailable" or bool(sem_obj.get("unavailable")))
        )
        ver_level = str(
            verdict.get("verification_level")
            or ("full" if (verdict.get("pass") and sem_verified) else ("deterministic_only" if verdict.get("pass") else "failed"))
        )
        if self.state is not None:
            self.state.verification = {
                "pass": bool(verdict.get("pass")),
                "degraded": bool(verdict.get("degraded", False)),
                "semantic_status": sem_status,
                "semantic_verified": sem_verified,
                "semantic_unavailable": sem_unavail,
                "verification_level": ver_level,
                "semantic_note": str(sem_obj.get("error") or sem_obj.get("note") or "")[:300],
                "summary": str(verdict.get("summary") or "")[:500],
            }

        if verdict.get("pass"):
            self.state.status = "completed"
            self._build_deliverables(verdict)
            if self.hooks is not None:
                self.hooks.run(
                    "on_finish",
                    {
                        "verdict": dict(verdict),
                        "artifacts": list(getattr(self.state, "artifacts", None) or []),
                        "workspace": str(self.workspace),
                        "summary": str(observation.summary or ""),
                    },
                )
                if self.recorder is not None:
                    self.recorder.record("hook_on_finish", {"ok": True})
            if verdict.get("degraded"):
                prefix = "验收降级通过"
            elif sem_unavail:
                prefix = f"确定性检查通过（语义验收{sem_status}，未计入完整验收通过）"
            else:
                prefix = "验收通过"
            return (
                Observation(
                    ok=True,
                    summary=f"{prefix}。{observation.summary}",
                    data=verdict,
                ),
                True,
            )

        # DAIR-583 P0-3：finish 验收未通过后同样冻结 `.gis_agent/` 为只读，防止模型反写取证
        from .forensic_guard import freeze_gis_agent_dir

        if self.context is not None:
            self.context.gis_agent_frozen = True
        frozen_files = freeze_gis_agent_dir(self.workspace)
        if self.recorder is not None:
            self.recorder.record(
                "gis_agent_frozen",
                {"trigger": "finish_verification_failed", "files": len(frozen_files)},
            )

        self._finish_rejections += 1
        if self._finish_rejections > self.config.max_finish_rejections:
            self.state.status = "failed"
            self.state.error = "多次验收未通过：" + str(verdict.get("summary"))
            return (Observation(ok=False, summary=f"验收多次未通过，终止：{verdict.get('summary')}", data=verdict), True)

        feedback = Observation(
            ok=False,
            summary=f"验收未通过（第 {self._finish_rejections} 次）：{verdict.get('summary')}",
            data=verdict,
            hint=str(verdict.get("repair_hint", "") or ""),
        )
        return feedback, False

    def _finish_review_gate(self, observation: Observation) -> Observation | None:
        """finish 前的双复核闸门：返回 None = 放行，返回 Observation = 拒绝本次 finish。

        三种情况：
        1. 还没复核 / 复核后又改了产物 → 要求先 review_result（只拦一次，第二次放行并留痕）；
        2. 复核 fail 且 ``review_block_on_fail`` → 拒绝，最多拒绝 max_finish_rejections 次；
        3. 其余（pass / 未开启阻断）→ 把复核结论挂到 finish 观察与摘要上。
        """
        if not getattr(self.config, "review_enabled", False):
            return None
        review = dict(getattr(self.state, "review", {}) or {})
        signature = sorted(str(x) for x in (self.state.artifacts or []))
        status = str(review.get("status") or "")
        fresh = bool(review.get("signature")) and list(review.get("signature") or []) == signature
        if not review or (status == "pass" and not fresh):
            if getattr(self.config, "review_require_before_finish", True) and not self._review_missing_nudged:
                self._review_missing_nudged = True
                return Observation(
                    ok=False,
                    summary="双复核未完成：请先调用 review_result 提交结论（claim.summary + metrics + data_paths）。",
                    data={"review": review or {"status": "missing"}},
                    hint=(
                        "复核者只看数据 + 结论，不看你的步骤；claim 里把关键数字与单位写清"
                        "（总量/分区明细/面积/密度/要素数），data_paths 要给产物路径。"
                    ),
                )
            # 第二次仍不复核：放行但必须留痕（不能让“没复核”看起来像“复核通过”）
            self.state.review = {
                **review,
                "status": "missing",
                "summary": "未执行双复核（模型未调用 review_result）",
                "signature": signature,
            }
            note = "；注意：本任务开启了双复核，但没有执行 review_result。"
            observation.summary = (observation.summary or "") + note
            observation.hint = ((observation.hint + "\n") if observation.hint else "") + note.lstrip("；")
            if self.recorder is not None:
                self.recorder.record("second_review", {"status": "missing", "signature": signature})
            return None
        if status == "fail" and getattr(self.config, "review_block_on_fail", False):
            if self._finish_rejections < int(self.config.max_finish_rejections or 3):
                self._finish_rejections += 1
                return Observation(
                    ok=False,
                    summary=f"双复核未通过（第 {self._finish_rejections} 次）：{review.get('summary') or ''}",
                    data=review,
                    hint="按 findings 里的 claimed/measured 差异修正结果或补上可解释原因，然后重新 review_result，再 finish。",
                )
            note = "；双复核连续未通过，已放行——请人工复核 findings。"
            observation.summary = (observation.summary or "") + note
            observation.hint = ((observation.hint + "\n") if observation.hint else "") + note.lstrip("；")

        data = dict(observation.data) if isinstance(observation.data, dict) else {}
        data["review"] = review
        observation.data = data
        observation.summary = (observation.summary or "") + "；双复核：" + str(review.get("summary") or status)
        if self.recorder is not None:
            self.recorder.record("second_review", review)
        return None

    # ------------------------------------------------------------ deliverables
    def _build_deliverables(self, verdict: dict[str, Any]) -> None:
        """验收通过后生成单文件成果包（P0-4 步 d）。

        放在验收**之后**：报告里的"验证"段要写验收结论，提前生成只能是空的。
        任何失败都只记日志，不影响交付状态 —— 成果包是附加物。
        """
        if not getattr(self.config, "report_enabled", True) or self.state is None:
            return
        try:
            from ..report import build_deliverables

            result = build_deliverables(
                workspace=self.workspace,
                state=self.state,
                verdict=verdict,
                catalog=self.catalog,
                code_runner=getattr(self.context, "code_runner", None),
                trace_path=getattr(self.recorder, "jsonl_path", None),
                recipes=self.recipes,
            )
        except Exception as exc:  # pragma: no cover - 成果包不能拖垮交付
            logger.warning("成果包生成失败（不影响交付）: %s", exc)
            return
        if not result.paths:
            return
        for path in result.paths:
            self.state.add_artifact(path)
        payload = {
            "files": result.paths,
            "layers": result.layers,
            "images": result.images,
            "notes": result.notes,
        }
        self.recorder.record("deliverables", payload)
        self._emit("deliverables", payload)

    # ------------------------------------------------------------ requirements
    @staticmethod
    def _rejection_signature(verdict: dict[str, Any]) -> tuple:
        """拒绝理由的指纹（缺失项 + 结构问题 + 逐条需求 FAIL/PARTIAL）。

        只比 missing/problems 是不够的：验收的通过判据里 ``failed_reqs`` 单独一条
        就能否决，而它只出现在 ``semantic.per_requirement`` 里。漏了它，
        “第一次缺直方图、第二次坐标系不对”会是同一个签名 → 误判成同一问题而降级通过。
        """
        missing = tuple(sorted(str(item) for item in (verdict.get("missing") or [])))
        problems = tuple(sorted(str(item) for item in (verdict.get("problems") or [])))
        semantic = verdict.get("semantic") or {}
        failed = tuple(
            sorted(
                f"{item.get('id')}:{str(item.get('status', '')).upper()}"
                for item in (semantic.get("per_requirement") or [])
                if str(item.get("status", "")).upper() in {"FAIL", "PARTIAL"}
            )
        )
        return (missing, problems, failed)

    def _artifact_signature(self) -> tuple:
        """产物指纹：路径 + mtime/size（库内条目看库目录里所有文件）。

        只比路径时，“原地改了同一个文件”等于“没改”，降级判据会误判。
        """
        paths = [str(item) for item in (getattr(self.state, "artifacts", []) or [])]
        signer = getattr(self.verifier, "artifact_signature", None)
        if callable(signer):
            try:
                return tuple(signer(paths))
            except Exception:  # pragma: no cover - 指纹失败就退回路径比较
                pass
        return tuple(sorted(paths))

    def _auto_extract_mode(self) -> str:
        mode = self.auto_extract_requirements
        if isinstance(mode, bool):
            return "always" if mode else "off"
        text = str(mode or "").strip().lower()
        if text == "auto":
            return "auto"
        return "always" if bool(mode) else "off"

    def _should_auto_extract_requirements(self, goal: str, doc_paths: list[str] | None) -> bool:
        mode = self.auto_extract_requirements
        if isinstance(mode, bool):
            return mode
        text = str(mode or "").strip().lower()
        if text == "auto":
            threshold = max(0, int(getattr(self.config, "auto_extract_min_goal_chars", 1200)))
            return bool(doc_paths) or len(str(goal or "").strip()) >= threshold
        return bool(mode)

    def _extract_requirements(self, goal: str, doc_paths: list[str] | None) -> list[Requirement]:
        """Best-effort requirement extraction from the goal and documents.

        模型层整体不可用时向上抛（``provider_wide``）：让 ``run()`` 立刻收尾，
        而不是带着默认需求再白跑一轮必然失败的调用。
        """
        try:
            from ..requirements.extractor import RequirementExtractor

            # 这一步也是一次完整 LLM 往返（实测被网关缓冲拖到 311s）：先把
            # “在等模型”告诉界面，否则状态行只有“未开始 · N 分钟”（DAIR-312）。
            self._emit(
                "llm_request",
                {"model": self.llm.config.model, "turn": 0, "stage": "分析需求"},
            )
            extractor = RequirementExtractor(self.llm)
            return extractor.extract(
                goal,
                doc_paths=doc_paths,
                catalog_digest=self._catalog_digest(),
            )
        except LLMError:
            raise
        except Exception as exc:
            logger.warning("requirement extraction error: %s", exc)
            return []

    # ------------------------------------------------------------ plan card
    def _plan_records(self) -> tuple[list[Any], int]:
        """给计划卡用的数据目录记录与登记总数（拿不到就空——计划卡不能拦住主流程）。"""
        if self.catalog is None:
            return [], 0
        try:
            prewarmer = self.catalog_prewarmer
            if prewarmer is not None and getattr(prewarmer, "busy", False):
                # 目录还在后台扫：最多等 3 秒。计划卡要的是“已登记”，
                # 不是“扫完”；为了它把启动拖住比少列两个数据集更亏。
                prewarmer.wait_ready(timeout=3.0)
            records = list(self.catalog.list_datasets(limit=200) or [])
        except Exception as exc:
            logger.warning("plan card catalog read failed: %s", exc)
            records = []
        registered = 0
        counter = getattr(self.catalog, "counts", None)
        if callable(counter):
            try:
                registered = sum(int(n) for n in (counter() or {}).values())
            except Exception:  # pragma: no cover - 计数失败就退回列表长度
                registered = 0
        return records, registered

    def _recipe_contract(self) -> Any | None:
        """配方规划用的数据契约（按需求清单缓存；拿不到就 None，不影响主流程）。"""
        try:
            from ..datacatalog.contract import build_contract

            digest = self.state.requirements_digest() if self.state is not None else ""
            if self._recipe_contract_cache is not None and self._recipe_contract_cache[0] == digest:
                return self._recipe_contract_cache[1]
            records, _ = self._plan_records()
            contract = build_contract(
                records,
                self.workspace,
                list(self.state.requirements) if self.state is not None else [],
            )
            self._recipe_contract_cache = (digest, contract)
            return contract
        except Exception as exc:  # pragma: no cover - 规划器不能拦住主流程
            logger.warning("recipe contract failed: %s", exc)
            return None

    def _recipe_plan(self, goal: str) -> list[dict[str, Any]]:
        """本任务的推荐配方链（纯规则、最多 3 条；出错返回空列表）。"""
        if self.recipes is None:
            return []
        key = (str(goal or ""), self.state.requirements_digest() if self.state is not None else "")
        if self._recipe_plan_cache is not None and self._recipe_plan_cache[0] == key:
            return self._recipe_plan_cache[1]
        try:
            from ..recipes.planner import plan_recipes

            plans = plan_recipes(key[0], self._recipe_contract(), self.recipes)
        except Exception as exc:  # pragma: no cover - 规划器不能拦住主流程
            logger.warning("recipe plan failed: %s", exc)
            plans = []
        self._recipe_plan_cache = (key, plans)
        return plans

    def _recipe_plan_section(self) -> str:
        """系统提示里的「推荐配方链」段：默认关闭（prompt_include_recipe_plan=False），开启且有候选时才出现。"""
        if not getattr(self.config, "prompt_include_recipe_plan", False):
            return ""
        try:
            from ..ui.plan_card import recipe_lines

            lines = recipe_lines(self._recipe_plan(str(getattr(self.state, "goal", "") or "")))
        except Exception as exc:  # pragma: no cover - 防御性
            logger.debug("recipe plan section failed: %s", exc)
            return ""
        if not lines:
            return ""
        return (
            "## 推荐配方链（按任务目标匹配）\n"
            + "\n".join(lines)
            + "\n\n"
        )

    def _preflight_recipe(self, action: Action) -> Observation | None:
        """执行前的配方预检（S6-A2）：命中就拦一次，不执行代码。

        判据与事后埋点同一套（``recipes.planner.recipe_miss_candidates``：高分候选
        ∩ 本步确实该用它 ∩ 产物类型一致）。命中且该 recipe 本 run 未提示过时返回
        **ok=True** 的观察——这不是失败：不触发 repair、不记 ``step_verdict``、
        不要求用户确认、不改任何工具 schema。同一 recipe 第二次提交直接返回 None
        （调用方照常执行），所以代价上限是每个 recipe 多 1 轮。

        默认已关（DAIR-512 决策 B）：做「执行前提示」实验时显式传
        ``LoopConfig(recipe_preflight=True)``。
        """
        if not self.config.recipe_preflight:
            return None
        if self.recipes is None or self.state is None:
            return None
        try:
            from ..recipes.planner import recipe_miss_candidates

            plans = self._recipe_plan(str(self.state.goal or ""))
            if not plans:
                return None
            description = str(action.args.get("description", "") or "")
            candidates = recipe_miss_candidates(plans, description, self.recipes)
            if not candidates:
                return None
            # 一步最多拦一条，且只看分数最高的那条（与事后埋点同一口径）：
            # 否则一步命中两条候选时会连拦两轮，代价从「每步 1 轮」变成「每步 2 轮」。
            recipe_id = candidates[0]
            if recipe_id in self._recipe_hinted:
                # 已经提示过（pre 或 post）：第二次提交直接执行。
                return None
            self._recipe_hinted.add(recipe_id)
            scores = {str(item.get("recipe_id")): item.get("score") for item in plans}
            score = scores.get(recipe_id)
            if self.recorder is not None:
                self.recorder.record(
                    "recipe_hint",
                    {
                        "recipe_id": recipe_id,
                        "score": score,
                        "step": self.state.turn,
                        "phase": "pre",
                    },
                )
            return Observation(
                ok=True,
                summary=(
                    f"代码未执行：这步有配方 `{recipe_id}` 可用（预检，同一 recipe 每 run 只拦一次）。"
                    "先用 run_recipe；若确不用，重新提交同一段 execute_code 即直接执行。"
                ),
                hint=self._recipe_hint_text(recipe_id, score, phase="pre"),
            )
        except Exception as exc:  # pragma: no cover - 预检失败不能拦住主流程
            logger.debug("recipe preflight failed: %s", exc)
            return None

    def _note_recipe_miss(self, action: Action, observation: Observation) -> None:
        """execute_code 成功后记一条 ``recipe_miss``，并给模型提示一次（S6-A）。

        「该用配方却写了代码」的判据在 ``recipes.planner.recipe_miss_candidates``：
        规划里有高分候选、且**本步 description 确实落在该候选管的事上**才记。
        只看规划分时「检查字段类型 / 核对坐标系 / 删临时层」全被记成 miss（DAIR-486
        12 条里 8 条误报），采用率口径就不可信了。

        S5 的结论是「推荐链进了上下文，没进推理」：原来这里只记账，模型下一步根本
        不知道自己刚跳过了配方。所以再往 ``observation.hint`` 补一句话——但**同一
        recipe 每 run 只补一次**（``_recipe_hinted``）。仍然不许改 ``observation.ok``、
        不许中断、不许触发 repair（S3 的「建议不拦截」）。
        """
        if self.recipes is None or self.recorder is None or self.state is None:
            return
        try:
            from ..recipes.planner import recipe_miss_candidates

            plans = self._recipe_plan(str(self.state.goal or ""))
            description = str(action.args.get("description", "") or "")
            candidates = recipe_miss_candidates(plans, description, self.recipes)
            if not candidates:
                return
            self.recorder.record(
                "recipe_miss",
                {
                    "candidates": candidates,
                    "description": description[:200],
                },
            )
            if not getattr(self.config, "recipe_miss_hint", False):
                return
            scores = {str(item.get("recipe_id")): item.get("score") for item in plans}
            # 一步最多提示一条，且只提示分数最高的那条；它已经提示过就不再叨叨
            # （同一 recipe 重复 miss 时再贴第二条候选，等于把 hint 变成操作目录）。
            recipe_id = candidates[0]
            if recipe_id in self._recipe_hinted:
                return
            self._recipe_hinted.add(recipe_id)
            score = scores.get(recipe_id)
            observation.hint = (
                (observation.hint + "\n") if observation.hint else ""
            ) + self._recipe_hint_text(recipe_id, score)
            self.recorder.record(
                "recipe_hint",
                {
                    "recipe_id": recipe_id,
                    "score": score,
                    "step": self.state.turn,
                    "phase": "post",
                },
            )
        except Exception as exc:  # pragma: no cover - 埋点失败不能影响主流程
            logger.debug("recipe_miss hook failed: %s", exc)

    @staticmethod
    def _recipe_hint_text(recipe_id: str, score: Any, *, phase: str = "post") -> str:
        """一句提示（≤3 行）：有配方、怎么查参数、什么时候才该自写代码。

        ``phase="pre"`` 是执行前拦下来的那一轮：必须说清「重新提交即直接执行」，
        否则模型会以为被硬拦死、转去找别的路。
        """
        shown = f"{float(score):g}" if isinstance(score, (int, float)) else "—"
        head = (
            f"这步有配方 `{recipe_id}` 可用（score={shown}；参数见 list_recipes {recipe_id}）。"
        )
        if phase == "pre":
            return head + (
                f"先用 run_recipe {recipe_id}；若确不用，重新提交同一段 execute_code 即直接执行"
                "（同一 recipe 每 run 只拦一次）。"
            )
        return head + "下次同类操作可优先用 run_recipe；不适用就直接自写代码。"

    def _build_plan_card(self, goal: str, *,
                         requirements: list[Requirement] | None = None,
                         revisions: list[str] | None = None) -> Any:
        """按当前需求清单重建计划卡（纯渲染，不调模型）。"""
        from ..ui.plan_card import build_plan_card

        records, registered = self._plan_records()
        return build_plan_card(
            goal,
            requirements if requirements is not None else list(self.state.requirements),
            records,
            workspace=self.workspace,
            revisions=revisions or [],
            compliance=self.config.plan_compliance,
            registered=registered or None,
            recipe_plans=self._recipe_plan(goal),
        )

    def _revise_plan(
        self, goal: str, revision: str, doc_paths: list[str] | None
    ) -> list[Requirement]:
        """把用户的一句话改动并回需求清单（重抽一次；失败就当成一条新需求）。"""
        amended = f"{goal}\n\n## 用户修正（以此为准）\n{revision}"
        revised: list[Requirement] = []
        if self._should_auto_extract_requirements(amended, doc_paths):
            revised = self._extract_requirements(amended, doc_paths)
        if not revised:
            revised = list(self.state.requirements)
            revised.append(
                Requirement(
                    id=f"user{len(revised) + 1}",
                    text=revision,
                    acceptance="",
                    source="user",
                )
            )
        return revised

    def _confirm_plan(self, goal: str, doc_paths: list[str] | None) -> bool:
        """执行前发计划卡并等确认。返回 False = 用户取消，不该继续跑。

        非交互（或没注入闸门）时只发事件／记 trace，不读 stdin：CI 与脚本
        不能因为一张卡片而挂住。
        """
        if not self.config.plan_card:
            return True

        card = self._build_plan_card(goal)
        revisions: list[str] = []
        interactive = bool(getattr(self.plan_gate, "interactive", False))
        max_rounds = max(1, int(self.config.plan_max_revisions))
        shown = False

        for round_no in range(1, max_rounds + 1):
            self._emit_plan_card(card, interactive=interactive, round_no=round_no)
            shown = True

            if self.plan_gate is None:
                return True
            # chat 的闸门会真的挂起（引擎线程不读 stdin）：把暂停态同时写进
            # state 与 trace，界面/trace 都能回答“这次 run 在计划卡上等过”。
            pausing = bool(getattr(self.plan_gate, "pauses", False))
            try:
                if pausing:
                    self._enter_plan_pending(round_no, card)
                decision = self.plan_gate.ask(card)
            except Exception as exc:  # 闸门炸了不能把任务拖死（stdin 已关闭等）
                logger.warning("plan gate failed (continuing): %s", exc)
                self._emit("plan_card_auto_start", {"reason": f"计划确认不可用（{exc}），直接开始"})
                return True
            finally:
                if pausing:
                    self._leave_plan_pending()
            action = str(getattr(decision, "action", "start") or "start")
            revision = str(getattr(decision, "text", "") or "").strip()
            self.recorder.record("plan_decision", {"round": round_no, "action": action, "text": revision})
            if action == "cancel":
                logger.info("plan card cancelled by user")
                return False
            if action != "revise":
                return True

            if not revision:
                return True
            revised = self._revise_plan(goal, revision, doc_paths)
            if revised:
                self.state.requirements = list(revised)
            revisions.append(revision)
            self.recorder.record(
                "plan_revised",
                {"revision": revision, "requirements": self.state.requirements_digest()},
            )
            card = self._build_plan_card(goal, revisions=revisions)
            shown = False

        # 改到轮次上限还在改：按最后一版开始。最后一版没展示过就先发出去，
        # 否则跑的是一个用户没看过的计划。
        if not shown:
            self._emit_plan_card(card, interactive=False, round_no=max_rounds + 1)
        self._emit(
            "plan_card_auto_start",
            {"reason": f"已修改 {len(revisions)} 次，按当前计划开始"},
        )
        return True

    def _enter_plan_pending(self, round_no: int, card: Any) -> None:
        """进入 ``plan_pending`` 暂停态：run 停在计划闸门上。

        这里只改状态与 trace；**不读 stdin**。读键的是 UI 线程（chat 的
        prompt_toolkit 会话），引擎线程停在闸门自己的 Event 上。
        """
        if self.state is None:
            return
        self.state.status = "plan_pending"
        self.recorder.record("plan_pending", {"round": round_no, "text": card.render(interactive=True)})
        self._emit("plan_pending", {"round": round_no})

    def _leave_plan_pending(self) -> None:
        """离开暂停态（没进过就什么都不做）。

        本方法在 ``finally:`` 里调，所以**自己绝不能抛**：这里冒出的异常会顶掉
        刚刚拿到的答复，外层按“计划卡出错 → 当作已确认”继续 —— 用户按的 ``q``
        就被静默改成了 start（DAIR-38）。发事件失败只记日志，状态复位照旧。
        """
        if self.state is not None and self.state.status == "plan_pending":
            self.state.status = "running"
        try:
            self._emit("plan_decided", {})
        except Exception as exc:  # pragma: no cover - 防御性
            logger.warning("plan_decided emit failed (decision kept): %s", exc)

    def _emit_plan_card(self, card: Any, *, interactive: bool, round_no: int) -> None:
        """发一张计划卡（事件 + trace 同源，事后能回答“当时确认的是什么”）。"""
        payload = card.to_dict()
        payload["text"] = card.render(interactive=interactive)
        payload["round"] = round_no
        self.recorder.record("plan_card", payload)
        self._emit("plan_card", payload)

    def _confirm_plan_or_continue(self, goal: str, doc_paths: list[str] | None) -> bool:
        """计划卡永远不能拦住任务：自身出错就当“已确认”继续。

        fail-open 也要**看得见**（与内层闸门失败一致：trace 一条 + 屏幕一条），
        否则“计划卡被跳过了”只能去翻日志文件才知道（DAIR-38）。
        """
        try:
            return self._confirm_plan(goal, doc_paths)
        except Exception as exc:  # pragma: no cover - 防御性
            logger.warning("plan card failed (continuing): %s", exc)
            if self.recorder is not None:
                self.recorder.record("plan_card_failed", {"error": str(exc)[:500]})
            self._emit("plan_card_auto_start", {"reason": f"计划卡出错（{exc}），直接开始"})
            return True

    # ------------------------------------------------------------- messages
    # ------------------------------------------------------------ error memory
    def _enrich_failure(self, observation: Observation) -> Observation:
        """Append distilled fix suggestions to a failing observation's hint.

        也处理**成功但带 stderr 告警**的观察：matplotlib 缺字形（图里中文变方框）
        只写 stderr，若只在失败时匹配，这类问题永远看不见。
        """
        if not self.use_error_memory:
            return observation
        data = observation.data if isinstance(observation.data, dict) else {}
        stderr_text = str(data.get("stderr") or "")
        if observation.ok and not stderr_text:
            return observation
        try:
            from ..runtime.error_memory import enrich_hint

            error = observation.error or {}
            text = " ".join(
                [
                    str(observation.summary or ""),
                    str(error.get("type", "")),
                    str(error.get("message", "")),
                    str(error.get("traceback", ""))[-2000:],
                    str(error.get("stderr", ""))[-1500:],
                    stderr_text[-1500:],
                ]
            )
            enriched = enrich_hint(observation.hint or "", text)
            if enriched and enriched != (observation.hint or ""):
                observation.hint = enriched
                for line in enriched.splitlines():
                    if line.startswith("[错误记忆/") and line not in self._hints_seen:
                        self._hints_seen.append(line)
                self.recorder and self.recorder.record(
                    "error_memory", {"hint": observation.hint[:600]}
                )
        except Exception as exc:  # pragma: no cover - 记忆模块不能影响主流程
            logger.warning("error memory failed: %s", exc)
        return observation

    def _task_contract_hint(self) -> str:
        """按需注入任务特定契约细则（如 decisions.json/ops），避免污染常规任务。"""
        goal = str(getattr(self.state, "goal", "") or "") if self.state is not None else ""
        req_digest = self.state.requirements_digest() if self.state is not None else ""
        haystack = f"{goal}\n{req_digest}".lower()
        has_decisions = (
            "decisions.json" in haystack
            or (self.workspace / "output" / "decisions.json").is_file()
        )
        if not has_decisions:
            return ""
        return (
            "## 决策与溯源契约（按需）\n"
            "- 写完 `output/decisions.json` 后系统会自动执行前置决策与守恒校验；"
            "若当轮提示未通过请立即修正。\n"
            "- `ops` 是数组：保留已有条目原样，只把新步骤 append 到末尾"
            "（元素用字符串或 `{op, detail}` 对象），禁止整段重写。\n\n"
        )

    def _has_tool(self, name: str) -> bool:
        try:
            return self.registry is not None and self.registry.get(name) is not None
        except Exception:
            return False

    def _system_prompt(self) -> str:
        output_dir = self.workspace / "output"
        req_digest = self.state.requirements_digest() if self.state is not None else ""
        recipe_count = len(self.recipes.all()) if self.recipes is not None else 0
        if getattr(self.config, "prompt_include_recipe_catalog", False):
            recipe_section = (
                f"## 操作目录（可用配方，共 {recipe_count} 个；"
                "按需选用配方或高阶原语，常规操作直接用 execute_code）\n"
                f"{self._recipe_catalog()}"
            )
        else:
            recipe_section = (
                f"## 操作目录（可用配方，共 {recipe_count} 个）\n"
                "常规分析直接用 `execute_code`；需要标准流程时先调 `list_recipes(query)` 按关键词检索，再按需 `run_recipe`。"
            )
        ask_clause = (
            "能从数据目录/文档推断的信息不要问用户；只在关键信息确实缺失时用 ask_user。"
            if self._has_tool("ask_user")
            else "能从数据目录/文档推断的信息自行核实并直接执行，不中断等待。"
        )
        map_check_clause = (
            "check_map_project 看 .aprx 里的渲染器与版面要素；"
            if self._has_tool("check_map_project")
            else ""
        )
        return (
            (self.config.role_preamble + "\n" if self.config.role_preamble else "")
            + "你是一个资深 GIS 智能体，目标是把用户的自然语言需求转化为可复现的 GIS 方法论并完成实际操作。\n\n"
            "## 工作环境\n"
            f"- 工作区: {self.workspace}\n"
            f"- 输入数据目录: {self.workspace / 'input'}\n"
            f"- 输出目录: {output_dir}（所有产出必须写到这里或其后代路径）\n"
            "- 执行环境: 双引擎模式（默认 FastGeoRunner：geopandas/pyogrio/shapely/rasterio/pyproj/duckdb/scipy 零冷启；"
            "ArcPy 仅用于 .gdb/.aprx 与 Network/Spatial Analyst 等独占工具，按需启动）\n\n"
            "## 工作原则\n"
            f"0. **输出位置（硬性）**：所有产出（.gdb/.shp/.tif/地图/表）必须写入 {output_dir} 下，"
            "例如 CreateFileGDB 的第一参数用输出目录，不要直接写到工作区根目录。\n"
            "1. **数据先行**：写任何代码前先用 catalog_query 确认真实字段名、几何类型、坐标系；禁止臆造字段名。\n"
            "2. **可见计划与工具选择**：超过 3 步的复杂任务建议使用 `update_tasklist` 呈现进度，简单任务无需先建清单。\n"
            "   - 常规矢量/栅格/表格计算直接用 execute_code（优先 geopandas/pyogrio/shapely/rasterio/pyproj）；\n"
            "   - 仅复杂专业流程与出版级制图（create_map）按需调用高阶专家原语/配方；"
            "有现成配方时可优先 run_recipe（更稳、自带校验），但配方不是硬性前置，不适用就直接写代码。\n"
            "3. **代码即行动**：具体 GIS 操作通过 execute_code 完成。代码失败时根据真实 traceback 修正思路。\n"
            "4. **投影正确**：距离/面积/密度分析必须先投影到合适的投影坐标系（全国用 Albers，局部用高斯-克吕格/UTM）；仅展示可用 Web Mercator。\n"
            "5. **按需制图与制图完整**：仅当用户明确要求出图/专题图/可视化地图时才调用 `create_map`（纯数值、表格或图层/栅格处理任务交付规定产物后直接验收 `finish`，勿额外画图）。"
            "出图必须包含图名、图例、比例尺、指北针并绑定数据图层，优先用 `create_map`；多张图共用图例时每张都传**同一个** explicit_bounds。\n"
            "6. **自检交付**：确认产出满足需求后再调用 verify_outputs（最多 1 次，勿在尾部反复调用）与 finish。\n"
            f"7. **少问多做**：{ask_clause}\n"
            "8. **中文输出**：与用户交流、任务清单、方法论说明全部用中文。\n\n"
            + self._delegate_hint()
            + self._review_hint()
            + "## 关于工具边界（省时间用）\n"
            "- 每个工具的 description 就是它的全部参数说明，**不要去读 gis_cli 的源码**猜开关。\n"
            f"- 查数据用 catalog_query；看图用 view_image；{map_check_clause}"
            "出图走 `create_map`，不要在 execute_code 里手拼 arcpy.mp 布局代码。\n\n"
            "## 方法论纪律（常驻，违反会导致返工）\n"
            "- **先看后算**：任何计算前先确认真实字段名/几何类型/坐标系/要素数；禁止凭常识猜字段名（中文名会被 DBF 截断）。\n"
            "- **坐标系最贵**：距离/面积/密度/缓冲必须先投影到同一投影坐标系；动手前核对源 CRS，错一次全盘重做。\n"
            "- **缺失值不编造**：空值/null/NoData 必须如实报告或按方法说明处理，不得静默当 0 或直接丢弃；空值数量写进结论。\n"
            "- **单位与量纲**：面积 m²/km²、人口 人/万人、比例 0-1/0-100 要统一并写明换算系数。\n"
            "- **数字要守恒**：交付前用独立途径核对总量（如分摊前后合计、分区合计 vs 全体合计），差异超 1% 必须查清或说明。\n"
            "- **方法可复现**：结论里写清公式、数据源、筛选条件与统计范围。\n"
            "- **按规范命名**：分类编码的类别名一律用任务给定的代码表，报告与图例都不能只给编码或自创名称。\n"
            "- **输出与临时件**：正式产出写 `output/`，迭代修正可直接覆盖；过程临时件放 `output/_work/`，收尾自动清理。\n"
            "- **坑要记下**：踩到的工具/API/数据坑写进 finish 说明，系统会记入项目日志。\n\n"
            + self._task_contract_hint()
            + f"## 数据目录摘要\n{self._catalog_digest()}\n\n"
            + self._forensics_alerts_section()
            + self._primitives_hint_section()
            + f"## 需求清单\n{req_digest or '（由你从用户需求中提炼，复杂任务可用 update_tasklist 呈现）'}\n\n"
            + self._recipe_plan_section()
            + recipe_section
            + self._skills_section()
            + self._project_instructions_section()
        )

    def _project_instructions_section(self) -> str:
        """注入 ``<workspace>/AGENTS.md``（仅读工作区自身，绝不向上遍历父目录；缺失返回空串）。"""
        from .security import load_workspace_instructions

        text, _path = load_workspace_instructions(self.workspace)
        if not text:
            return ""
        return f"\n\n## 项目指令（workspace/AGENTS.md）\n{text}"

    def _delegate_hint(self) -> str:
        """有 delegate 工具时，明说什么时候该拆（否则模型一律自己干）。

        实测：glm-5.3-flash 在 28 轮的组合任务（两个互不依赖的交付）上也不会
        主动派子代理——工具描述写在 schema 里，模型仍然倾向自己做完。
        代价是长任务每轮重发整段历史（平方级）。所以这里给一条带门槛的指引：
        只有「≥2 块、每块预计 >10 轮」才拆。子代理自己看不到 delegate，
        这段对它不出现，免得它去找一个不存在的工具。
        """
        try:
            if self.registry.get("delegate") is None:
                return ""
        except Exception:
            return ""
        return (
            "9. **能拆才拆**：任务里有 **≥2 块互不依赖、每块预计 >10 轮** 的交付时"
            "（例如“4 张密度图”和“迁移图”），先 update_tasklist 拆开，再对其中一块调用 "
            "delegate（task 必须自包含：数据路径/字段/坐标系/输出位置/验收标准）。"
            "3~5 步的小活儿不要派——每个子代理的固定开销约 1.5 万 token，拆小了更贵。\n\n"
        )

    def _review_hint(self) -> str:
        """开启双复核时，说明交付前必须做的复核（默认不出现）。"""
        if not getattr(self.config, "review_enabled", False):
            return ""
        try:
            if self.registry.get("review_result") is None:
                return ""
        except Exception:
            return ""
        return (
            "10. **交付前双复核**：调用 review_result 提交 claim（summary + metrics + data_paths + units）。"
            "复核者看不到你的过程，只按数据独立验算；fail 时按 findings 里的 claimed/measured 修正后"
            "重新复核。本任务开启了双复核，finish 前必须有一次（且产物变更后要重做）。\n\n"
        )

    def _skills_section(self) -> str:
        """技能的 system prompt 段（只放名字+描述；真用时才读全文）。

        这是“自然语言触发技能”的关键：描述常驻上下文，模型才能判断
        “用户说要写 Word 文档”→ 该用 docx 技能 → 调 run_skill 读全文。
        只放描述是刻意的（见 pi/Claude 的 progressive disclosure），
        111 个技能如果全文常驻会直接爆上下文。
        """
        try:
            from ..skills.catalog import discover_skills, skills_prompt_section

            cfg = getattr(self, "config", None)
            include_global = bool(getattr(cfg, "skills_include_global", False))
            found = discover_skills(self.workspace, include_global=include_global)
            if not found:
                return ""
            logger.info("已发现 %s 个技能", len(found))
            limit = int(getattr(cfg, "skills_max", 8) or 8)
            is_slim = str(getattr(cfg, "tool_surface", "slim") or "slim").lower() != "full"
            return "\n\n" + skills_prompt_section(found, max_skills=max(1, limit), compact=is_slim)
        except Exception as exc:  # pragma: no cover - 技能扫描失败不影响主流程
            logger.warning("技能发现失败: %s", exc)
            return ""

    def _initial_user_message(self, goal: str, doc_paths: list[str] | None) -> str:
        text = ""
        if self.use_project_log:
            try:
                from .project_log import relevant_digest as _log_digest

                # 按**相关性**挑历史结论（而不只是最近几条）：
                # 同一个 workspace 里可能已跑过几十个任务，只取最近会把
                # “上次同类任务踩过的坑”挤出窗口（详见 relevant_digest）。
                recent = _log_digest(self.workspace, goal)
                if recent:
                    text += recent + "\n\n"
            except Exception as exc:  # pragma: no cover
                logger.warning("project log digest failed: %s", exc)
        text += f"任务目标：\n{goal}\n"
        if doc_paths:
            text += "\n相关文档（可先用 read_document 读取）：\n"
            text += "\n".join(f"- {p}" for p in doc_paths)
        text += "\n请开始执行。"
        return text

    def _recipe_catalog(self) -> str:
        """紧凑操作目录（不再反复 list_recipes 就能看到全部可用操作）。"""
        if self.recipes is None:
            return "（未配置配方库）"
        try:
            if hasattr(self.recipes, "catalog_digest"):
                return self.recipes.catalog_digest()
            return self._recipes_digest("")
        except Exception as exc:
            logger.warning("recipe catalog failed: %s", exc)
            return self._recipes_digest("")

    def _append_assistant(
        self,
        content: str,
        tool_calls: list[Any] | None = None,
        actions: list[Action] | None = None,
    ) -> None:
        protocol = self.codec.protocol_for(self.llm.config.model)
        if protocol == Protocol.NATIVE and tool_calls:
            message: dict[str, Any] = {"role": "assistant", "content": content or ""}
            message["tool_calls"] = [
                {
                    "id": call.id,
                    "type": "function",
                    "function": {"name": call.name, "arguments": call.raw_arguments or "{}"},
                }
                for call in tool_calls
            ]
            self._messages.append(message)
        else:
            self._messages.append({"role": "assistant", "content": content or ""})

    def _sanitize_messages(self) -> None:
        """保证消息序列合法：role=tool 必须紧跟带 tool_calls 的 assistant 消息。

        严格端点（实测 DeepSeek）会直接 400：
        ``Messages with role 'tool' must be a response to a preceding message with 'tool_calls'``。
        上下文压缩、协议切换、附图插入都可能破坏这个顺序，这里统一兜底修正：
        孤立的 tool 消息降级成 user 文本（内容完整保留，不丢信息）。
        """
        fixed: list[dict[str, Any]] = []
        pending: set[str] = set()
        for message in self._messages:
            role = str(message.get("role", ""))
            if role == "assistant":
                pending = {
                    str(call.get("id"))
                    for call in (message.get("tool_calls") or [])
                    if isinstance(call, dict) and call.get("id")
                }
                fixed.append(message)
                continue
            if role == "tool":
                tool_id = str(message.get("tool_call_id") or "")
                if tool_id and tool_id in pending:
                    pending.discard(tool_id)
                    fixed.append(message)
                else:
                    fixed.append({"role": "user", "content": str(message.get("content") or "")})
                continue
            if role == "user":
                pending.clear()
            fixed.append(message)
        if len(fixed) != len(self._messages):
            logger.debug("消息序列已修正：%d -> %d", len(self._messages), len(fixed))
        self._messages = fixed

    def _append_user(self, content: str) -> None:
        self._messages.append({"role": "user", "content": content})

    def inject_user_message(self, text: str) -> bool:
        """运行中注入一条用户消息（交互界面的"纠偏/补充"）。

        由 UI 线程调用，工作线程在下一轮开始时自然读到；返回是否已注入。
        运行已结束（或文本为空）时返回 ``False``，由调用方决定改成排队或新开轮次。
        """
        content = (text or "").strip()
        if not content:
            return False
        if self.state.status not in ("running", "awaiting_user"):
            return False
        self._append_user(content)
        try:
            self.recorder.record("user_injection", {"text": content[:2000]})
        except Exception:
            pass
        self._emit("user_injection", {"text": content[:400]})
        return True

    def _stop_pending(self) -> bool:
        """用户已请求停止、而循环还没走到收尾（``request_stop()`` 置的 stopped）。

        只认 ``stopped``：``completed`` / ``failed`` / ``awaiting_user`` 分别由
        finish / ask_user 自己收尾，走的是 ``_stopped_on``。
        """
        return self.state is not None and self.state.status == "stopped"

    def request_stop(self, reason: str = "用户中断") -> bool:
        """请求尽快停止：把状态从 running 改掉，工作线程在下一个检查点退出。

        引擎每轮开头判断 ``status == "running"``，``_run_actions`` 在**每个动作
        之前**也查一次 —— 已请求停止时本轮剩下的工具一个都不再发起（正在跑的
        那个照常返回，不做硬杀）。所以不需要信号/异步机制。
        """
        if self.state.status != "running":
            return False
        self.state.status = "stopped"
        self.state.error = reason
        try:
            self.recorder.record("stop_requested", {"reason": reason})
        except Exception:
            pass
        self._emit("stop_requested", {"reason": reason})
        return True

    def _append_observation(self, observation: Observation, action: Action) -> None:
        protocol = self.codec.protocol_for(self.llm.config.model)
        payload = observation.to_message()
        if protocol == Protocol.NATIVE and action.tool_call_id:
            self._messages.append(
                {"role": "tool", "tool_call_id": action.tool_call_id, "content": payload}
            )
        else:
            self._messages.append(
                {"role": "user", "content": f"工具 {action.tool} 的返回：\n{payload}"}
            )

    def _vision_enabled(self) -> bool:
        """配置里开了识图、且客户端声明支持时才附图。"""
        try:
            config = getattr(self.llm, "config", None)
            # ``effective_vision`` 会把 vision_mode=auto 按模型名折算；
            # 老配置没有这个属性时退回原来的布尔开关。
            enabled = getattr(config, "effective_vision", None)
            if enabled is None:
                enabled = bool(getattr(config, "vision", False))
            if not enabled:
                return False
            # 上游拒过图（如 400 "replace the image"）就不要再附：每轮白碰一次
            # 400 不仅浪费时间，还会把当轮对话搞脏。
            if getattr(self.llm, "vision_rejected", False):
                return False
            return True
        except Exception:  # pragma: no cover - 配置对象异常不影响主流程
            return False

    def _append_turn_images(self, observations: list[Observation]) -> None:
        """模型能识图时，把观察到的图片附进对话，让它自己核对图面。

        这正是过去“中文变方框的图一路通过验收”的补救：模型能看图，
        就能在图面上发现标题/图例不可读、地图被裁、图幅空白等问题。
        """
        if not self._vision_enabled():
            return
        try:
            from ..runtime.image_input import as_data_url, is_image_path

            candidates: list[str] = []
            for observation in observations:
                candidates += [str(item) for item in (observation.images or [])]
                candidates += [str(p) for p in (observation.artifacts or []) if is_image_path(p)]
            seen: set[str] = set()
            candidates = [c for c in candidates if not (c in seen or seen.add(c))]
            parts = []
            for item in candidates[:2]:
                url = as_data_url(item)
                if url:
                    parts.append({"type": "image_url", "image_url": {"url": url}})
            if not parts:
                return
            self._messages.append(
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "text",
                            "text": (
                                "上面工具的图片产出（请核对图面：图名/图例/比例尺是否齐全且可读，"
                                "中文有没有变成方框或乱码，图幅是否被裁切/过大面积空白）。"
                            ),
                        },
                        *parts,
                    ],
                }
            )
            if self.recorder is not None:
                self.recorder.record("vision_images", {"count": len(parts), "files": candidates[:2]})
        except Exception as exc:  # pragma: no cover - 附图失败不影响主流程
            logger.debug("attach observation images failed: %s", exc)

    # ------------------------------------------------------------ compaction
    def _estimate_tokens(self) -> int:
        """粗略估算对话 token 数（用于决定何时压缩）。

        关键：**图片块必须按固定成本算**，不能把 base64 当文本。
        实测坑：一张 400KB 的图 base64 后有 53 万字符，旧公式
        ``len(str(content))//2`` 算出 26.7 万 token（软上限才 12 万）——
        于是每附一张图就必定触发压缩，而压缩本身又是一次完整 LLM 调用。
        实测一个 32 轮的 run 里压了 16 次，后半段每轮白多一次往返。
        视觉 token 由模型侧计，这里只估"有没有图"，量级对就够了。
        """
        total = 0
        image_cost = max(1, int(self.config.image_token_cost))
        for message in self._messages:
            content = message.get("content")
            if isinstance(content, list):
                for part in content:
                    if not isinstance(part, dict):
                        total += len(str(part)) // 2
                        continue
                    ptype = part.get("type")
                    if ptype == "image_url":
                        total += image_cost
                    elif ptype == "text":
                        total += len(str(part.get("text") or "")) // 2
                    else:
                        total += len(str(part)) // 2
                continue
            total += len(str(content or "")) // 2
        return total

    def _compact_if_needed(self) -> None:
        """上下文超限时压缩早期消息（带滞回与最少条数门槛）。

        滞回的必要性：旧逻辑"超一点就压"，而压缩后 tail 里可能仍超限，
        于是每轮都压一次（实测连压 16 轮，每轮多一次 LLM 往返）。
        现在要求超出软上限的一截（``compact_hysteresis``）才动手，
        且待压缩内容至少有 ``compact_min_messages`` 条——不够就不值一次调用。
        """
        estimated = self._estimate_tokens()
        threshold = self.config.context_soft_limit_tokens
        if threshold <= 0 or estimated < threshold * max(1.0, self.config.compact_hysteresis):
            return
        keep = self.config.keep_recent_messages
        if len(self._messages) <= keep + 2:
            return
        head = self._messages[:2]
        middle = self._messages[2:-keep]
        tail = self._messages[-keep:]
        if len(middle) < max(1, self.config.compact_min_messages):
            # 没多少可压的：压了也降不下来，白花一次调用
            return
        summary = self._summarize(middle)
        self._messages = head + [
            {"role": "user", "content": f"[进展摘要（早期轮次已压缩）]\n{summary}"}
        ] + tail
        if self.recorder is not None:
            self.recorder.record(
                "context_compacted",
                {"summarized_messages": len(middle), "estimated_tokens": estimated},
            )

    def _summarize(self, messages: list[dict[str, Any]]) -> str:
        joined = []
        for message in messages[-40:]:
            role = message.get("role")
            content = str(message.get("content") or "")[:1500]
            joined.append(f"{role}: {content}")
        prompt = (
            "请把下面的 GIS 任务执行记录压缩成事实摘要，保留：数据路径、字段名、坐标系、"
            "关键决策与参数、已产出的文件、失败原因与教训。不要省略具体名称与路径。\n\n"
            + "\n".join(joined)[:30000]
        )
        try:
            response = self.llm.chat(
                [{"role": "user", "content": prompt}], task_type="compact", max_tokens=3000
            )
            return response.content.strip() or "（摘要为空）"
        except Exception as exc:
            logger.warning("compaction failed: %s", exc)
            return "（摘要生成失败，保留最近消息）"

    # ---------------------------------------------------------------- helpers
    def _get_forensics_report(self, *, run_if_missing: bool = False) -> Any | None:
        """读取工作区空间数据体检报告（优先已落盘缓存；必要时按需生成并缓存）。"""
        cached = getattr(self, "_forensics_report_cache", None)
        if cached is not None:
            self._record_ttc_plan(cached)
            return cached
        try:
            from ..forensics.profiler import load_forensics_report, run_workspace_forensics

            report = load_forensics_report(self.workspace)
            if report is None and run_if_missing and (self.workspace / "input").is_dir():
                report = run_workspace_forensics(self.workspace, save=True)
            if report is not None:
                self._forensics_report_cache = report
            self._record_ttc_plan(report)
            return report
        except Exception as exc:  # pragma: no cover - 体检异常不阻断主循环
            logger.debug("forensics report load failed: %s", exc)
            return None

    def _record_ttc_plan(self, report: Any) -> None:
        """按体检事实产出 TTC 计划并落进 run 元数据（DAIR-618 起由多路径编排消费）。"""
        scheduler = getattr(self, "_ttc_scheduler", None)
        if scheduler is None or self.state is None or report is None:
            return
        if "ttc_plan" in self.state.metadata:
            return
        try:
            plan = scheduler.plan(report)
            self._ttc_plan = plan
            payload = plan.to_dict()
            self.state.metadata["ttc_plan"] = payload
            self.recorder.record("ttc_plan", payload)
            self._emit("ttc_plan", payload)
        except Exception as exc:  # pragma: no cover - 计划失败不阻断主循环
            logger.debug("ttc plan failed: %s", exc)

    def _record_ttc_escalation(self, verdict: Mapping[str, Any] | None) -> None:
        """首验 gate 结果喂给 T1 触发器；升级记录只增不减。"""
        scheduler = getattr(self, "_ttc_scheduler", None)
        audit = (verdict or {}).get("invariant_audit") if isinstance(verdict, Mapping) else None
        if scheduler is None or self.state is None or not isinstance(audit, Mapping):
            return
        gates = list(audit.get("blocking_failures") or [])
        # 只有溯源冲突才记 T1_PROVENANCE_SPLIT；其他 GIS 合约阻断走 T1_NOT_GREEN。
        provenance_conflict = any(
            "PROVENANCE" in str((gate or {}).get("code") or "") for gate in gates
        )
        try:
            record = scheduler.on_gate_results(
                "main", gates, provenance_conflict=provenance_conflict
            )
            if record:
                self.state.metadata.setdefault("ttc_escalation", []).append(record)
                self.recorder.record("ttc_escalation", record)
                self._emit("ttc_escalation", record)
        except Exception as exc:  # pragma: no cover
            logger.debug("ttc escalation failed: %s", exc)

    # ------------------------------- Phase 3d 真执行接线 B（DAIR-618 TTC 多路径）
    def _ttc_multipath_ready(self) -> bool:
        """lane C（best_of_n>=2）且体检计划产出 >=2 条策略路径时才进入多路径。

        A/B 道（best_of_n==1）与未触发 T0 的 C 道（n_paths==1）必须零多路径执行。
        """
        scheduler = getattr(self, "_ttc_scheduler", None)
        plan = getattr(self, "_ttc_plan", None)
        if scheduler is None or plan is None or self.state is None:
            return False
        proof = getattr(self.config, "model_proof", None)
        if not isinstance(proof, Mapping):
            return False
        try:
            best_of_n = int(proof.get("best_of_n") or 1)
        except (TypeError, ValueError):
            return False
        lane = str(proof.get("lane") or getattr(scheduler, "lane", "") or "")
        if lane != "C" or best_of_n < 2:
            return False
        strategies = getattr(plan, "strategies", ()) or ()
        return int(getattr(plan, "n_paths", 0) or 0) >= 2 and len(strategies) >= 2

    def _ttc_remaining_deadline_s(self) -> float | None:
        deadline = getattr(self, "_deadline", None)
        if deadline is None:
            return None
        return max(0.0, float(deadline) - time.monotonic())

    def _maybe_run_ttc_multipath(self, goal: str, doc_paths: list[str] | None) -> bool:
        """主流程钩子：满足条件时执行多路径 TTC 并在选解后直接收口。

        返回 True = 已由多路径分支决定终态（主循环跳过）；False = 保持原单路主循环。
        编排自身故障降级回单路主循环，绝不拖垮整轮。
        """
        if not self._ttc_multipath_ready():
            return False
        try:
            return self._run_ttc_multipath(goal, doc_paths)
        except Exception as exc:  # pragma: no cover - 编排异常降级回单路
            logger.warning("TTC multipath orchestration failed: %s", exc)
            if self.recorder is not None:
                self.recorder.record(
                    "ttc_multipath_error", {"error": f"{type(exc).__name__}: {exc}"[:500]}
                )
            self._emit("ttc_multipath_error", {"error": str(exc)[:300]})
            if self.state is not None:
                self.state.status = "running"
            return False

    def _run_ttc_multipath(self, goal: str, doc_paths: list[str] | None) -> bool:
        """lane C 多路径：execute（隔离输出根）→ select（三阶段固定顺序）→ 发布被选路径。"""
        from .ttc import prepare_output_roots

        scheduler = self._ttc_scheduler
        plan = self._ttc_plan
        strategies = list(plan.strategies)
        # 每条路径固定 output/path_{i}/ 隔离根（互不共享写）。
        prepare_output_roots(self.workspace, strategies)

        path_states: dict[str, dict[str, Any]] = {}
        remaining = self._ttc_remaining_deadline_s()
        deadline_s = float(remaining) if remaining is not None else 0.0
        executor = self._make_ttc_path_executor(
            path_states,
            deadline_s=deadline_s,
            goal=goal,
            doc_paths=doc_paths,
        )
        # 路径是完整 agent 解（共享 LLM 客户端与持久内核）：串行执行最安全；
        # TTCScheduler.execute 自身仍负责 ArcPy/GDAL 串行与预算/共识早停。
        results, stop_reason = scheduler.execute(
            strategies,
            executor,
            deadline_s=deadline_s,
            max_workers=1,
            llm_calls=0,
        )
        # 异常路径不得被当作“无 gate 的幸存者”：补一条硬门禁。
        for item in results:
            if item.error and not item.blocking_failures():
                item.gates.append(
                    {
                        "check_id": "TTC_PATH_ERROR",
                        "level": "blocking",
                        "ok": False,
                        "message": str(item.error)[:300],
                    }
                )

        selection = scheduler.select(results, task_type=plan.task_type)
        payload = selection.to_dict()
        if self.state is not None:
            self.state.metadata["ttc_selection"] = payload
            self.state.metadata["ttc_execution"] = {
                "stop_reason": stop_reason,
                "task_type": plan.task_type,
                "n_paths_planned": int(getattr(plan, "n_paths", 0) or 0),
                "results": [
                    {
                        "path_id": item.path_id,
                        "wall_clock_s": round(float(item.wall_clock_s), 3),
                        "advisory_count": int(item.advisory_count),
                        "blocking": len(item.blocking_failures()),
                        "error": str(item.error)[:300],
                    }
                    for item in results
                ],
            }
        if self.recorder is not None:
            self.recorder.record("ttc_selection", payload)
        self._emit("ttc_selection", payload)

        if selection.status == "UNRESOLVED" or not selection.selected_path:
            if self.state is not None:
                self.state.status = "failed"
                self.state.error = (
                    "TTC 多路径选解 UNRESOLVED：所有候选路径均未通过硬门禁"
                    "（禁止用平均/投票伪造解）"
                )
                self.state.verification = {
                    "pass": False,
                    "verification_level": "failed",
                    "summary": self.state.error,
                }
            return True

        selected_spec = next(
            (spec for spec in strategies if spec.path_id == selection.selected_path), None
        )
        entry = path_states.get(selection.selected_path) or {}
        child_state = entry.get("state")
        published: list[str] = []
        if selected_spec is not None:
            published = self._publish_ttc_selection(
                selected_spec, child_state, path_ws=entry.get("path_ws")
            )
        self._adopt_ttc_selected_state(child_state, path_states, published)
        return True

    def _make_ttc_path_executor(
        self,
        path_states: dict[str, dict[str, Any]],
        *,
        deadline_s: float = 0.0,
        goal: str = "",
        doc_paths: list[str] | None = None,
    ) -> Callable[[Any], Any]:
        """构造 ``executor(spec) -> PathResult``：隔离执行单路径并采集硬门禁/指标。"""
        from .ttc import PathResult, _gate_blocks

        def executor(spec: Any) -> Any:
            started = time.monotonic()
            path_id = str(getattr(spec, "path_id", "path"))
            try:
                state, path_ws = self._solve_ttc_path(
                    spec,
                    deadline_s=deadline_s,
                    goal=goal,
                    doc_paths=doc_paths,
                )
            except Exception as exc:
                # 单条路径崩溃隔离：不拖垮整轮，记阻断结果交给硬筛淘汰。
                logger.warning("TTC path %s crashed: %s", path_id, exc)
                message = f"{type(exc).__name__}: {exc}"[:300]
                result = PathResult(
                    path_id=path_id,
                    gates=[
                        {
                            "check_id": "TTC_PATH_ERROR",
                            "level": "blocking",
                            "ok": False,
                            "message": message,
                        }
                    ],
                    wall_clock_s=time.monotonic() - started,
                    error=message,
                )
                self._record_ttc_path_result(result, state=None)
                return result

            gates, advisory_count = self._collect_ttc_path_gates(path_ws)
            metrics = self._collect_ttc_path_metrics(Path(path_ws) / "output")
            error = ""
            if str(getattr(state, "status", "")) != "completed":
                error = str(
                    getattr(state, "error", "") or getattr(state, "status", "") or "not completed"
                )[:300]
                if not any(_gate_blocks(gate) for gate in gates):
                    gates = list(gates) + [
                        {
                            "check_id": "TTC_PATH_NOT_COMPLETED",
                            "level": "blocking",
                            "ok": False,
                            "message": error,
                        }
                    ]
            result = PathResult(
                path_id=path_id,
                gates=list(gates),
                metrics=metrics,
                wall_clock_s=time.monotonic() - started,
                advisory_count=int(advisory_count),
                error=error,
            )
            path_states[path_id] = {"state": state, "path_ws": path_ws}
            self._record_ttc_path_result(result, state=state)
            return result

        return executor

    def _record_ttc_path_result(self, result: Any, *, state: Any) -> None:
        payload = {
            "path_id": str(getattr(result, "path_id", "")),
            "status": str(
                getattr(state, "status", "")
                or ("crashed" if getattr(result, "error", "") else "")
            ),
            "wall_clock_s": round(float(getattr(result, "wall_clock_s", 0.0) or 0.0), 3),
            "blocking": len(result.blocking_failures()),
            "advisory_count": int(getattr(result, "advisory_count", 0) or 0),
            "error": str(getattr(result, "error", "") or "")[:300],
            "metrics_keys": sorted(result.metrics)[:12],
        }
        if self.recorder is not None:
            self.recorder.record("ttc_path_result", payload)
        self._emit("ttc_path_result", payload)

    @staticmethod
    def _ttc_path_preamble(spec: Any) -> str:
        """把策略 5 元组（hypothesis/algorithm 等）注入该路径的 system prompt。"""
        hyp = dict(getattr(spec, "hypothesis", None) or {})
        params = dict(getattr(spec, "params", None) or {})
        lines = [
            f"## TTC 策略路径（{getattr(spec, 'path_id', 'path')}）",
            "- 你是高算力多路径求解的一条独立策略路径；只在本路径隔离输出根写产物，不要读写其它路径目录。",
            f"- 面积/口径(area_basis): {getattr(spec, 'area_basis', '')}",
            f"- 引擎(engine): {getattr(spec, 'engine', '')}",
            f"- 算法(algorithm): {getattr(spec, 'algorithm', '')}",
            f"- 假设(hypothesis): {json.dumps(hyp, ensure_ascii=False, sort_keys=True, default=str)}",
            f"- 参数(params): {json.dumps(params, ensure_ascii=False, sort_keys=True, default=str)}",
            f"- 本路径输出根(output_root): {getattr(spec, 'output_root', '')}",
            "",
        ]
        return "\n".join(lines)

    @staticmethod
    def _is_ttc_dir_link(path: Path) -> bool:
        try:
            if path.is_symlink() or getattr(path, "is_junction", lambda: False)():
                return True
            return path.exists() and path.resolve() != Path(os.path.abspath(str(path)))
        except OSError:
            return False

    @classmethod
    def _bind_ttc_output_root(cls, out_root: Path, real_output: Path) -> None:
        """把正式隔离根 ``output/path_{i}/`` 绑定到该路径的真实隔离写目录。"""
        out_root = Path(out_root)
        real_output = Path(real_output)
        try:
            if out_root.exists() or os.path.lexists(str(out_root)):
                if cls._is_ttc_dir_link(out_root):
                    try:
                        if out_root.resolve() == real_output.resolve():
                            return
                    except OSError:
                        pass
                    os.rmdir(str(out_root))
                elif out_root.is_dir():
                    try:
                        out_root.rmdir()  # prepare_output_roots 建的空目录
                    except OSError:
                        return
        except OSError:
            return
        cls._link_ttc_workspace_dir(real_output, out_root)

    @staticmethod
    def _link_ttc_workspace_dir(source: Path, link: Path, *, empty_dir: bool = False) -> None:
        """为路径隔离工作区建目录映射（Windows junction / POSIX symlink）。"""
        source = Path(source).resolve()
        link = Path(link)
        try:
            if link.exists():
                return
            if os.path.lexists(str(link)):
                # 悬空旧链接（目标已被发布/移除）：先安全移除链接本身，绝不动目标。
                try:
                    os.rmdir(str(link))
                except OSError:
                    return
        except OSError:
            return
        link.parent.mkdir(parents=True, exist_ok=True)
        if not source.exists():
            if empty_dir:
                link.mkdir(parents=True, exist_ok=True)
            return
        try:
            if os.name == "nt":
                import _winapi

                _winapi.CreateJunction(str(source), str(link.resolve()))
            else:
                os.symlink(str(source), str(link), target_is_directory=True)
        except OSError as exc:
            logger.debug("TTC workspace link failed %s -> %s: %s", link, source, exc)
            if empty_dir:
                try:
                    link.mkdir(parents=True, exist_ok=True)
                except OSError:
                    pass

    def _solve_ttc_path(
        self,
        spec: Any,
        *,
        deadline_s: float = 0.0,
        goal: str = "",
        doc_paths: list[str] | None = None,
    ) -> tuple[TaskState, Path]:
        """在隔离工作区/隔离输出根下运行单条策略路径的完整 agent 解。"""
        from ..runtime.provenance import ProvenanceTracker
        from .tools import EngineContext

        path_id = str(getattr(spec, "path_id", "path"))
        out_root = self.workspace / str(
            getattr(spec, "output_root", "") or f"output/{path_id}"
        )
        path_ws = self.workspace / ".ttc" / path_id
        path_ws.mkdir(parents=True, exist_ok=True)
        # 路径 workspace/output 是真实目录（所有 resolve/relative_to 审计都在路径自身写域内），
        # 正式隔离根 output/path_{i}/ 链接到它：在 spec.output_root 可直接看到该路径产物。
        real_output = path_ws / "output"
        real_output.mkdir(parents=True, exist_ok=True)
        self._bind_ttc_output_root(out_root, real_output)
        self._link_ttc_workspace_dir(
            self.workspace / "input", path_ws / "input", empty_dir=True
        )
        if (self.workspace / "config").is_dir():
            self._link_ttc_workspace_dir(self.workspace / "config", path_ws / "config")

        # 体检事实与父工作区同源（同一输入数据），但路径写域互不共享。
        report = getattr(self, "_forensics_report_cache", None)
        if report is None:
            report = self._get_forensics_report(run_if_missing=False)
        if report is not None:
            gis_dir = path_ws / ".gis_agent"
            gis_dir.mkdir(parents=True, exist_ok=True)
            try:
                payload = report.to_dict() if hasattr(report, "to_dict") else dict(report)
                (gis_dir / "forensics.json").write_text(
                    json.dumps(payload, ensure_ascii=False, indent=2, default=str) + "\n",
                    encoding="utf-8",
                )
            except Exception as exc:
                logger.debug("copy forensics to TTC path failed: %s", exc)

        proof = getattr(self.config, "model_proof", None)
        child_proof = dict(proof) if isinstance(proof, Mapping) else None
        if child_proof is not None:
            # 子路径不再递归触发多路径；其余车道开关（反证/Critic）保持原档位。
            child_proof["best_of_n"] = 1
        overrides: dict[str, Any] = {
            "plan_card": False,
            "report_enabled": False,
            "distill_after_success": "off",
            "review_enabled": False,
            "review_require_before_finish": False,
            "model_proof": child_proof,
            "role_preamble": self._ttc_path_preamble(spec),
        }
        child_deadline = self._ttc_remaining_deadline_s()
        if child_deadline is not None:
            overrides["run_deadline_seconds"] = max(1.0, float(child_deadline))
        child_config = replace(self.config, **overrides)

        child_registry = self.registry
        try:
            keep = [
                name
                for name in self.registry.names()
                if name not in ("delegate", "ask_user", "review_result")
            ]
            if keep:
                child_registry = self.registry.subset(keep)
        except Exception:
            pass

        tracker = ProvenanceTracker(path_ws)
        parent_verifier = self.verifier or getattr(self.context, "verifier", None)
        child_verifier: Any = None
        if parent_verifier is not None and hasattr(parent_verifier, "for_workspace"):
            child_verifier = parent_verifier.for_workspace(
                path_ws,
                code_runner=self.code_runner,
                provenance_tracker=tracker,
            )

        if isinstance(self.context, EngineContext):
            child_context = replace(self.context)
            child_context.workspace = path_ws
            child_context.state = None
            child_context.recorder = None
            child_context.code_runner = self.code_runner
            child_context.catalog = self.catalog
            child_context.verifier = child_verifier
            child_context.recipes = self.recipes
            child_context.llm = self.llm
            child_context.gis_agent_frozen = False
            child_context.output_dir = real_output
            child_context.backup_dir = path_ws / ".gis_agent" / "backups"
            try:
                child_context.extra = dict(child_context.extra or {})
            except Exception:
                pass
        else:
            child_context = self.context
        child_context.provenance = tracker

        requirements: list[Any] = []
        for req in self.state.requirements if self.state is not None else []:
            try:
                requirements.append(Requirement.from_dict(req.to_dict()))
            except Exception:
                requirements.append(req)

        child = AgentLoop(
            workspace=path_ws,
            llm_client=self.llm,
            registry=child_registry,
            context=child_context,
            code_runner=self.code_runner,
            catalog=self.catalog,
            verifier=child_verifier,
            recipes=self.recipes,
            recorder=None,
            config=child_config,
            on_event=None,
            auto_extract_requirements=False,
            use_error_memory=self.use_error_memory,
            use_project_log=False,
            catalog_prewarmer=None,
            should_stop=self.should_stop,
            plan_gate=None,
            provenance_tracker=tracker,
        )
        state = child.run(
            goal or (self.state.goal if self.state is not None else ""),
            requirements=requirements,
            doc_paths=doc_paths,
            reset_runner=False,
            persist_state=False,
        )
        return state, path_ws

    def _collect_ttc_path_gates(self, path_ws: Path) -> tuple[list[dict[str, Any]], int]:
        """采集单路径硬门禁（模块 B 不变量 + advisory 提示）。"""
        from ..review.invariants import run_invariant_audit

        try:
            report = run_invariant_audit(
                path_ws,
                forensics=self._get_forensics_report(run_if_missing=False),
                provenance=None,
                provenance_mode=(
                    "autofill_missing"
                    if getattr(self.config, "provenance_autofill_missing", False)
                    else "verify"
                ),
                max_topo_seconds=2.0,
            )
        except Exception as exc:
            return (
                [
                    {
                        "check_id": "TTC_INVARIANT_AUDIT_ERROR",
                        "level": "blocking",
                        "ok": False,
                        "message": str(exc)[:300],
                    }
                ],
                0,
            )
        gates = [finding.to_dict() for finding in report.blocking_failures]
        gates += [finding.to_dict() for finding in report.advisory_warnings]
        return gates, len(report.advisory_warnings)

    def _collect_ttc_path_metrics(self, out_root: Path) -> dict[str, float]:
        """路径关键指标：decisions.json 数值字段 + 输出 shapefile 确定性汇总。"""
        metrics: dict[str, float] = {}
        if not out_root.is_dir():
            return metrics

        def _put(key: str, value: Any) -> None:
            if isinstance(value, bool) or value is None:
                return
            try:
                number = float(value)
            except (TypeError, ValueError):
                return
            if math.isfinite(number):
                metrics[str(key)] = number

        def _collect_json_metrics(json_path: Path) -> None:
            if not json_path.is_file():
                return
            try:
                data = json.loads(json_path.read_text(encoding="utf-8-sig"))
            except Exception:
                return

            def _walk(node: Mapping[str, Any], prefix: str = "") -> None:
                for key, value in node.items():
                    name = str(key)
                    if name.startswith("_"):
                        continue
                    full = f"{prefix}.{name}" if prefix else name
                    if isinstance(value, Mapping):
                        _walk(value, full)
                    elif isinstance(value, (int, float)) and not isinstance(value, bool):
                        _put(full, value)

            if isinstance(data, Mapping):
                _walk(data)

        _collect_json_metrics(out_root / "decisions.json")
        if not metrics:
            # 无 decisions.json 时，读取顶层 summary.json / *_summary.json 的确定性数值字段供跨路径共识比较
            for cand in sorted(out_root.glob("*.json")):
                low = cand.name.lower()
                if low.startswith("_") or low == "decisions.json":
                    continue
                if low == "summary.json" or low.endswith("_summary.json"):
                    _collect_json_metrics(cand)

        try:
            from .cheap_facts import read_shapefile_summary

            shps = sorted(
                path
                for path in out_root.rglob("*.shp")
                if not any(
                    part.startswith("_") for part in path.relative_to(out_root).parts
                )
            )
        except Exception:
            shps = []
        for shp in shps[:12]:
            try:
                summary = read_shapefile_summary(shp)
            except Exception:
                summary = None
            if not isinstance(summary, Mapping):
                continue
            rel = shp.relative_to(out_root).as_posix()
            _put(f"{rel}.feature_count", summary.get("feature_count"))
            _put(f"{rel}.area_total_m2", summary.get("area_total_m2"))
            field_stats = summary.get("field_stats")
            if isinstance(field_stats, Mapping):
                for field, stat in field_stats.items():
                    if isinstance(stat, Mapping):
                        _put(f"{rel}.{field}.sum", stat.get("sum"))
                        _put(f"{rel}.{field}.mean", stat.get("mean"))
        return metrics

    @staticmethod
    def _merge_move_ttc_path(src: Path, dst: Path) -> None:
        if src.is_dir() and not src.is_symlink():
            if dst.is_symlink() or (dst.exists() and not dst.is_dir()):
                try:
                    dst.unlink()
                except OSError:
                    pass
            dst.mkdir(parents=True, exist_ok=True)
            for child in list(src.iterdir()):
                AgentLoop._merge_move_ttc_path(child, dst / child.name)
            try:
                src.rmdir()
            except OSError:
                pass
            return
        try:
            if dst.is_dir() and not dst.is_symlink():
                shutil.rmtree(dst)
            elif dst.exists() or dst.is_symlink():
                dst.unlink()
        except OSError:
            pass
        try:
            shutil.move(str(src), str(dst))
        except (PermissionError, OSError):
            if not src.is_file():
                raise
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(str(src), str(dst))
            try:
                src.unlink()
            except OSError:
                pass

    def _publish_ttc_selection(
        self, spec: Any, child_state: Any, *, path_ws: Path | None = None
    ) -> list[str]:
        """仅把被选路径产物发布到正式 ``output/``；非选路径留在 ``output/path_{i}/``。"""
        formal = self.workspace / "output"
        formal.mkdir(parents=True, exist_ok=True)
        path_id = str(getattr(spec, "path_id", "path"))
        out_root = self.workspace / str(
            getattr(spec, "output_root", "") or f"output/{path_id}"
        )
        source = (
            Path(path_ws) / "output"
            if path_ws is not None and (Path(path_ws) / "output").is_dir()
            else out_root
        )
        rel_files: list[str] = []
        if source.is_dir() and source.resolve() != formal.resolve():
            for path in sorted(source.rglob("*")):
                if path.is_file():
                    try:
                        rel_files.append(path.relative_to(source).as_posix())
                    except ValueError:
                        pass
            gc.collect()
            for entry in list(source.iterdir()):
                self._merge_move_ttc_path(entry, formal / entry.name)
        # 被选路径已被发布：移除其正式隔离根链接/空目录（非选路径的 output/path_{i}/ 保留留证）。
        if out_root.resolve() != formal.resolve():
            try:
                if out_root.is_symlink():
                    out_root.unlink()
                elif self._is_ttc_dir_link(out_root):
                    os.rmdir(str(out_root))
                elif out_root.is_dir():
                    out_root.rmdir()
            except OSError:
                pass
        published: list[str] = []
        for rel in rel_files:
            target = formal / rel
            if target.exists():
                published.append(str(target))
        return published

    def _adopt_ttc_selected_state(
        self,
        child_state: Any,
        path_states: Mapping[str, Mapping[str, Any]],
        published: list[str],
    ) -> None:
        if self.state is None:
            return
        if child_state is not None:
            self.state.final_summary = str(getattr(child_state, "final_summary", "") or "")
            self.state.methodology = str(getattr(child_state, "methodology", "") or "")
            self.state.verification = dict(getattr(child_state, "verification", None) or {})
            self.state.status = str(getattr(child_state, "status", "") or "failed")
            self.state.error = str(getattr(child_state, "error", "") or "")
            child_meta = getattr(child_state, "metadata", None)
            if isinstance(child_meta, Mapping):
                for key in ("refutation", "hetero_critic"):
                    if key in child_meta:
                        self.state.metadata[key] = child_meta[key]
                        if self.recorder is not None:
                            self.recorder.record(key, child_meta[key])
        else:
            self.state.status = "completed"
        turns = 0
        for entry in path_states.values():
            st = entry.get("state") if isinstance(entry, Mapping) else None
            turns += int(getattr(st, "turn", 0) or 0)
        self.state.turn = turns
        for path in published:
            self.state.add_artifact(path)

    # ------------------------------------------- Phase 3d 真执行接线（DAIR-617）
    def _apply_phase3d_verification(self, verdict: Mapping[str, Any]) -> dict[str, Any]:
        """按 ``model_proof`` 车道执行确定性反证 / 异构 Critic（A 道零额外调用）。

        调用顺序：先 B/C 道共用的确定性反证（``refutation=True``），确定性检查
        （含反证）通过后 C 道才调用异构 Critic（``hetero_critic=True``）。
        任何异常都不拖垮主循环，但失败 / inconclusive / 同族回退绝不当作通过。
        """
        out = dict(verdict or {})
        proof = getattr(self.config, "model_proof", None)
        if not isinstance(proof, Mapping):
            return out
        refutation_on = bool(proof.get("refutation"))
        critic_on = bool(proof.get("hetero_critic"))
        if not refutation_on and not critic_on:
            return out
        if refutation_on:
            try:
                out = self._run_refutation_gate(out)
            except Exception as exc:  # pragma: no cover - 异常也必须按不通过处理
                out = self._phase3d_block(
                    out,
                    code="REFUTATION_GATE_ERROR",
                    detail=f"确定性反证执行异常（不得视为通过）：{exc}",
                    hint="反证执行异常，不得放行；修复反证通道/工作区事实后重新 finish。",
                    advisory=True,
                )
        if critic_on and out.get("pass"):
            try:
                out = self._run_hetero_critic_gate(out)
            except Exception as exc:  # pragma: no cover - 异常也必须按不通过处理
                out = self._phase3d_block(
                    out,
                    code="HETERO_CRITIC_ERROR",
                    detail=f"异构 Critic 执行异常（不得视为通过）：{exc}",
                    hint="异构 Critic 异常，不得放行；修复 Critic 通道后重新 finish。",
                    advisory=True,
                )
        return out

    def _phase3d_block(
        self,
        verdict: Mapping[str, Any],
        *,
        code: str,
        detail: str,
        hint: str,
        advisory: bool = False,
    ) -> dict[str, Any]:
        """把 Phase 3d 检查失败写进 verdict：不放行 + 永久禁止同理由降级洗白。"""
        out = dict(verdict)
        out["pass"] = False
        # 与 5 类 GIS 合约硬门禁同口径：走 _rejection_signature 的 repeated 降级豁免，
        # 绝不因“同一理由连拒”被静默洗成通过。
        out["gis_contract_block"] = True
        problems = list(out.get("problems") or [])
        msg = f"{code}: {detail}"
        if msg not in problems:
            problems.append(msg)
        out["problems"] = problems
        old_hint = str(out.get("repair_hint") or "")
        out["repair_hint"] = f"{old_hint}；{hint}" if old_hint else hint
        if advisory:
            adv = list(out.get("advisory") or [])
            adv.append(msg)
            out["advisory"] = adv
        base_summary = str(out.get("summary") or "")
        out["summary"] = f"{base_summary}；{detail}" if base_summary else detail
        return out

    def _run_refutation_gate(self, verdict: Mapping[str, Any]) -> dict[str, Any]:
        """B 道：对当前工作区跑确定性反证模板（0 次模型调用）。"""
        from ..review.refutation import collect_refutation_tasks

        out = dict(verdict)
        forensics = self._get_forensics_report(run_if_missing=False)
        tracker = getattr(self, "provenance_tracker", None)
        snapshot = getattr(tracker, "snapshot", None) if tracker is not None else None
        tasks = collect_refutation_tasks(self.workspace, forensics=forensics, provenance=snapshot)
        runner = getattr(self.code_runner, "fast", None) or self.code_runner
        results: list[dict[str, Any]] = []
        for task in tasks:
            template = str(task.get("template") or "")
            params = dict(task.get("params") or {})
            target = str(task.get("target") or "")
            advisory_only = bool(task.get("advisory_only", False))
            if runner is not None and hasattr(runner, "refute"):
                try:
                    raw = runner.refute(template, params, timeout=60.0)
                    item = dict(raw) if isinstance(raw, Mapping) else {
                        "verdict": None,
                        "reason": "反证返回非结构化结果",
                    }
                except Exception as exc:
                    item = {"verdict": None, "reason": f"反证执行异常：{exc}"}
            else:
                item = {"verdict": None, "reason": "无可用反证执行通道（code_runner 缺失）"}
            raw_verdict = item.get("verdict")
            if raw_verdict is not True and raw_verdict is not False:
                item["verdict"] = None
            item["template"] = str(item.get("template") or template)
            item["target"] = target
            target_norm = target.replace("\\", "/")
            item["target_scope"] = (
                "input"
                if (advisory_only or target_norm.startswith("input/"))
                else ("output" if target_norm.startswith("output/") else "workspace")
            )
            if task.get("reason"):
                item["task_reason"] = str(task.get("reason"))[:200]
            item["advisory_only"] = advisory_only
            if advisory_only:
                item["blocking"] = False
            item["status"] = (
                "refuted"
                if item["verdict"] is True
                else ("not_refuted" if item["verdict"] is False else "inconclusive")
            )
            results.append(item)

        blocking_refuted = [
            item for item in results
            if item.get("verdict") is True and not item.get("advisory_only")
        ]
        advisory_refuted = [
            item for item in results
            if item.get("verdict") is True and item.get("advisory_only")
        ]
        blocking_inconclusive = [
            item for item in results
            if item.get("verdict") is None and not item.get("advisory_only")
        ]
        payload = {
            "enabled": True, "tasks": len(tasks), "results": results,
            "refuted": len(blocking_refuted),
            "advisory_refuted": len(advisory_refuted),
            "inconclusive": len(blocking_inconclusive),
            "ok": not blocking_refuted and not blocking_inconclusive,
        }
        out["refutation"] = payload
        if self.state is not None:
            self.state.metadata["refutation"] = payload
        if self.recorder is not None:
            self.recorder.record("refutation", payload)
        self._emit("refutation", payload)

        if advisory_refuted:
            adv = list(out.get("advisory") or [])
            for item in advisory_refuted:
                msg = (
                    f"REFUTATION_ADVISORY: 只读输入 {item.get('target') or 'input'} "
                    f"命中 {item.get('template')}（不阻断交付，请确认产出口径已去重）"
                )
                if msg not in adv:
                    adv.append(msg)
            out["advisory"] = adv

        for item in blocking_refuted:
            evidence = item.get("evidence")
            reason = ""
            if isinstance(evidence, Mapping):
                reason = str(evidence.get("reason") or "")
            reason = reason or str(item.get("reason") or item.get("summary") or "")
            detail = (
                f"反证模板 {item.get('template')} 推翻原假设"
                f"（{item.get('target') or 'workspace'}）"
            )
            if reason:
                detail = f"{detail}：{reason}"
            out = self._phase3d_block(
                out,
                code="REFUTATION_REFUTED",
                detail=detail,
                hint=f"按反证证据修正 {item.get('target') or '工作区'} 的口径/做法后重新 finish。",
            )
        if not blocking_refuted:
            for item in blocking_inconclusive:
                evidence = item.get("evidence")
                reason = ""
                if isinstance(evidence, Mapping):
                    reason = str(evidence.get("reason") or "")
                reason = reason or str(item.get("reason") or "证据不足")
                out = self._phase3d_block(
                    out,
                    code="REFUTATION_INCONCLUSIVE",
                    detail=(
                        f"反证模板 {item.get('template')} 无法判定"
                        f"（inconclusive，不得当通过）：{reason}"
                    ),
                    hint="补齐可取证的实测事实后重新 finish；inconclusive 不得当通过。",
                    advisory=True,
                )
        return out

    def _run_hetero_critic_gate(self, verdict: Mapping[str, Any]) -> dict[str, Any]:
        """C 道：确定性检查通过后调用异构 Critic（glm-5.2）；只有干净的 pass 才放行。"""
        from ..review.hetero_critic import HeteroCritic

        out = dict(verdict)
        llm = getattr(self, "llm", None)
        solver_model = str(getattr(getattr(llm, "config", None), "model", "") or "")
        critic_model = "glm-5.2"
        llm_max_tokens = int(getattr(getattr(llm, "config", None), "max_tokens", 0) or 0)
        remaining = self._ttc_remaining_deadline_s()
        critic_budget = (
            min(240.0, max(60.0, float(remaining)))
            if remaining is not None
            else 240.0
        )
        critic = HeteroCritic(
            llm_client=llm,
            solver_model=solver_model,
            critic_model=critic_model,
            max_tokens=max(24000, llm_max_tokens),
            budget_seconds=critic_budget,
        )
        refutation_payload = (
            out.get("refutation") if isinstance(out.get("refutation"), Mapping) else {}
        )
        refutations = [
            dict(item)
            for item in (refutation_payload.get("results") or [])
            if isinstance(item, Mapping)
        ]
        claim = {
            "summary": str(out.get("summary") or self._finish_summary or "")[:1200],
            "goal": str(getattr(self.state, "goal", "") or "")[:600],
            "artifacts": [str(a) for a in (getattr(self.state, "artifacts", None) or [])][:20],
        }
        facts = {
            "verdict_pass": bool(out.get("pass")),
            "problems": [str(x) for x in (out.get("problems") or [])][:10],
            "invariant_audit": _phase3d_compact_audit(out.get("invariant_audit")),
            "refutation": {
                "tasks": refutation_payload.get("tasks", 0),
                "refuted": refutation_payload.get("refuted", 0),
                "inconclusive": refutation_payload.get("inconclusive", 0),
            },
        }
        try:
            raw_result = critic.review(claim, facts, refutations=refutations)
        except Exception as exc:
            raw_result = {
                "ok": None, "verdict": "inconclusive", "accepted": False,
                "rejected": ["critic_exception"], "error": str(exc),
                "solver_model": solver_model, "critic_model": critic_model,
                "requested_critic_model": critic_model, "isolation_level": "unknown",
                "findings": [], "refutations": [],
            }
        payload = _phase3d_compact_critic(
            raw_result if isinstance(raw_result, Mapping) else {"verdict": "inconclusive", "accepted": False}
        )
        payload["solver_model"] = solver_model
        out["hetero_critic"] = payload
        if self.state is not None:
            self.state.metadata["hetero_critic"] = payload
        if self.recorder is not None:
            self.recorder.record("hetero_critic", payload)
        self._emit("hetero_critic", payload)

        critic_verdict = str(payload.get("verdict") or "inconclusive").strip().lower()
        isolation = str(payload.get("isolation_level") or "")
        rejected = [str(x) for x in (payload.get("rejected") or [])]
        findings = payload.get("findings") or []
        finding_text = "；".join(
            str((item or {}).get("message") or (item or {}).get("code") or "")
            for item in findings
            if isinstance(item, Mapping)
        ).strip("；")

        clean_pass = (
            critic_verdict == "pass"
            and bool(payload.get("accepted"))
            and isolation == "hetero_model"
            and not bool(payload.get("fallback_to_solver"))
            and not bool(payload.get("model_swapped"))
        )
        if clean_pass:
            return out
        if critic_verdict == "fail":
            detail = "异构 Critic 判 fail"
            extra = finding_text or "；".join(rejected)
            if extra:
                detail = f"{detail}：{extra}"
            out = self._phase3d_block(
                out,
                code="HETERO_CRITIC_FAIL",
                detail=detail,
                hint="按异构 Critic findings 修正结论/产物后重新 finish。",
            )
            return out
        reason = str(payload.get("error") or "") or "；".join(rejected) or "inconclusive"
        if bool(payload.get("fallback_to_solver")) or isolation != "hetero_model":
            reason = f"同族回退/模型隔离失效（isolation={isolation or 'unknown'}）：{reason}"
        out = self._phase3d_block(
            out,
            code="HETERO_CRITIC_INCONCLUSIVE",
            detail=f"异构 Critic 未给出可用 pass（verdict={critic_verdict}）：{reason}",
            hint="异构 Critic inconclusive 不得当通过；补齐证据或修复 Critic 通道后重新 finish。",
            advisory=True,
        )
        return out

    def _forensics_alerts_section(self) -> str:
        """系统提示中的空间数据体检告警段：仅在存在 CRITICAL/WARNING 时渲染，无告警零污染。"""
        try:
            from ..datacatalog.summary import build_forensics_alerts

            report = self._get_forensics_report(run_if_missing=True)
            alerts = build_forensics_alerts(report, max_items=12)
            if not alerts:
                return ""
            return f"## 空间数据体检告警（硬事实）\n{alerts}\n\n"
        except Exception as exc:  # pragma: no cover
            logger.debug("forensics alerts section failed: %s", exc)
            return ""

    def _primitives_hint_section(self) -> str:
        """渐进式模块 C 专家原语速查表（常驻 <=240 token + 按数据后缀/体检信号增量追加）。"""
        if not getattr(self.config, "primitives_enabled", True):
            return ""
        try:
            from ..primitives.registry import format_compact_cheatsheet

            sheet = format_compact_cheatsheet()
        except Exception as exc:  # pragma: no cover
            logger.debug("primitives cheatsheet failed: %s", exc)
            return ""

        lines = [
            "## GIS 专家原语（水文/3D路网/Moran·Gi*/栅格守恒/GCJ02/NC·GDB·DXF优先run_primitive，常规execute_code）",
            sheet,
        ]

        # 数据触发增量提示（纯按文件后缀与模块 A 体检信号，零题名硬编码；空工作区增量=0 字符）
        triggers: list[str] = []
        in_dir = self.workspace / "input"
        exts: set[str] = set()
        tif_names: list[str] = []
        shp_paths: list[Path] = []
        if in_dir.is_dir():
            try:
                for root_s, dirs, files in os.walk(in_dir):
                    rel_depth = len(Path(root_s).relative_to(in_dir).parts)
                    for d in list(dirs):
                        if d.lower().endswith(".gdb"):
                            exts.add(".gdb")
                    for fn in files:
                        suf = Path(fn).suffix.lower()
                        exts.add(suf)
                        if suf in {".tif", ".tiff"}:
                            tif_names.append(fn.lower())
                        elif suf == ".shp" and len(shp_paths) < 32:
                            shp_paths.append(Path(root_s) / fn)
                    if rel_depth >= 2:
                        dirs[:] = []
            except OSError:
                pass
            hetero_hits = sorted(exts & {".nc", ".gdb", ".dxf"})
            if hetero_hits:
                triggers.append(
                    f"检测到异构专业格式 {'/'.join(hetero_hits)}：优先用 C6（normalize_netcdf_cf / read_gdb_with_domains / ingest_cad_dxf）。"
                )

        # 数据驱动探测 3D/有向路网矢量（只读 .dbf 头部字段名或已就绪 catalog 非阻塞读取，零题名硬编码）
        has_road_vector = False
        for shp_p in shp_paths:
            dbf_p = shp_p.with_suffix(".dbf")
            if dbf_p.is_file() and len(_read_dbf_field_names(dbf_p) & _ROAD_NETWORK_FIELD_MARKERS) >= 2:
                has_road_vector = True
                break
        if (
            not has_road_vector
            and bool(exts & {".shp", ".gpkg", ".geojson"})
            and self.catalog is not None
            and not bool(getattr(self.catalog_prewarmer, "busy", False))
        ):
            try:
                for ds_rec in self.catalog.list_datasets(kind="vector", limit=64):
                    fset = {
                        str(getattr(f, "name", None) or (f.get("name") if isinstance(f, Mapping) else "")).strip().lower()
                        for f in (getattr(ds_rec, "fields", None) or ())
                    }
                    if len(fset & _ROAD_NETWORK_FIELD_MARKERS) >= 2:
                        has_road_vector = True
                        break
            except Exception:
                pass

        report = self._get_forensics_report(run_if_missing=False)
        raster_natures: list[str] = []
        if report is not None and isinstance(getattr(report, "datasets", None), dict):
            has_crs_issue = False
            has_cat_or_misaligned = False
            for ds in report.datasets.values():
                crs_f = getattr(ds, "crs", None)
                if crs_f is not None and (
                    getattr(crs_f, "crs_verdict", "") in ("CONTRADICTED_LIE", "MISSING")
                    or bool(getattr(crs_f, "datum_shift_suspect", False))
                ):
                    has_crs_issue = True
                ras_f = getattr(ds, "raster", None)
                if ras_f is not None:
                    nature = str(getattr(ras_f, "data_nature", "") or "")
                    if nature:
                        raster_natures.append(nature)
                    if nature in ("CATEGORICAL", "BINARY_MASK"):
                        has_cat_or_misaligned = True
            for alert in getattr(report, "cross_layer_alerts", None) or ():
                code = str(alert.get("code") or "") if isinstance(alert, dict) else ""
                if "ORIGIN" in code or "ALIGN" in code or "GRID" in code:
                    has_cat_or_misaligned = True
            if has_crs_issue:
                triggers.append("体检检出 CRS 谎报/缺失或偏移嫌疑：按需调用 C5（detect_and_fix_china_crs / gcj02_bd09_rectify）。")
            if has_cat_or_misaligned:
                # DAIR-597：只对「分类栅格重采样」加强制约束；其余原语保持按需，
                # Stage 9 的「配方非硬性前置」措辞与 ≤240 token 常驻速查表不变。
                triggers.append(
                    "体检检出分类栅格或格网错位：分类栅格重采样必须先调 "
                    "c4.align_and_resample_raster（整型/分类一律 NEAREST），禁止用 execute_code 直接重采样；"
                    "其余 C4 原语按需调用。"
                )

        # 按 input/ 数据形态按需附 1 行核心原语签名，减少 help: 往返税（空工作区零增量）
        has_tif = bool(exts & {".tif", ".tiff"})
        has_dem_hint = any(
            any(tok in fn for tok in ("dem", "elev", "dtm", "dsm", "terrain", "srtm", "alos", "aster"))
            for fn in tif_names
        )
        pure_categorical_rasters = bool(raster_natures) and all(
            n in ("CATEGORICAL", "BINARY_MASK") for n in raster_natures
        )
        if has_tif and (has_dem_hint or not pure_categorical_rasters):
            triggers.append(
                "C1核心签名：dem_hydro_preprocess(dem_path, out_dir, target_crs, target_resolution_m, depression_method='breach_fill', compute_slope=True, engine='auto')；"
                "snap_pour_and_watershed(flow_dir_raster, flow_acc_raster, pour_points, out_watersheds, id_field, lon_col, lat_col, pour_points_crs, snap_dist_m, watershed_mode='cumulative', dem_or_slope_raster, stream_threshold_km2, out_streams, engine='auto')；"
                "stream_network_strahler(flow_dir_raster, flow_acc_raster, out_streams, threshold_km2, threshold_cells, out_order_raster)。"
            )
        if has_tif:
            triggers.append(
                "C4核心签名：align_and_resample_raster(src_raster, dst_raster, reference_raster, target_crs, target_resolution, resampling='auto', data_nature='auto')；"
                "landuse_transition_matrix(pre_raster, post_raster, out_csv, auto_align=True, area_unit='km2', out_pivot_csv)；"
                "conserved_count_upscale(src_raster, dst_raster, target_crs, target_resolution_m, method='density_reproject', zonal_polygons, zonal_id_field, out_zonal_vector, zonal_sum_field='count_sum', zonal_density_field='count_dens')。"
            )
        if has_road_vector:
            triggers.append(
                "检测到含方向/高程层级字段的路网矢量：3D 有向路网建图与等时圈服务区必须优先调用 "
                'run_primitive("build_clean_road_network", ...) + run_primitive("isochrone_service_area", ...)，'
                "禁止在 execute_code 手写 Dijkstra/邻接表；完整常用签名："
                "build_clean_road_network(roads_path, id_field, f_zlev_field, t_zlev_field, oneway_field, speed_field, fclass_field, cost_unit='minutes', endpoint_snap_m=0.5, nodize_same_z=False, out_graph_path, out_diag_json)；"
                "isochrone_service_area(network_or_roads, facilities_path, cutoffs, demands_path, demand_id_field, demand_weight_field, snap_max_m, demand_access_max_m, prefer_ground_z=True, cost_unit='minutes', direction='from_facility', out_demands_vector, out_isochrone_vector, out_diag_json)。"
            )
            triggers.append(
                "C3核心签名：optimal_spatial_weights(vector_path, id_field, value_field, base_contiguity, island_policy, knn_k)；"
                "moran_gi_fdr(vector_path, value_field, id_field, alpha, fdr_method, out_vector, out_diag_json)。"
            )
        elif exts & {".shp", ".gpkg", ".geojson"}:
            triggers.append(
                "C2/C3核心签名：build_clean_road_network(roads_path, id_field, f_zlev_field, t_zlev_field, oneway_field, speed_field, out_graph_path)；"
                "isochrone_service_area(network_or_roads, facilities_path, cutoffs, demands_path, demand_id_field, demand_weight_field, out_demands_vector)；"
                "optimal_spatial_weights(vector_path, id_field, value_field, base_contiguity, island_policy, knn_k)；"
                "moran_gi_fdr(vector_path, value_field, id_field, alpha, fdr_method, out_vector, out_diag_json)。"
            )

        # 多栅格 / 草稿图条件触发制图引导（空工作区增量=0 字符，严守 slim <= 6000 预算）
        has_input_draft_img = bool(exts & {".png", ".jpg", ".jpeg"})
        has_output_draft_img = False
        if not has_input_draft_img:
            out_dir = self.workspace / "output"
            if out_dir.is_dir():
                try:
                    for p_img in out_dir.iterdir():
                        if p_img.is_file() and p_img.suffix.lower() in {".png", ".jpg", ".jpeg"}:
                            has_output_draft_img = True
                            break
                except OSError:
                    pass
        if len(tif_names) >= 2:
            triggers.append(
                '多期专题图优先 create_map(backend="python", layers=[], output_path="", '
                'series=[{"layers":[...],"output_path":...,"title":...},...]) '
                "一次完成统一共享分级、经纬网与 300 DPI 出版出图，勿手写 matplotlib。"
            )
        if has_input_draft_img:
            triggers.append(
                "检测到输入草稿图：先调 view_image 获取客观图面体检"
                "（或 execute_code 调 from gis_cli.cartography import audit_map_defects），"
                '定位全部缺陷后用 create_map(backend="python") 一次重绘出版级成图。'
            )
        elif not (len(tif_names) >= 2) and has_output_draft_img:
            triggers.append(
                '专题出图/草稿升级优先 create_map(backend="python", ...) '
                "一次完成经纬网、色盲安全色带与 300 DPI 出版出图，勿手写 matplotlib。"
            )

        if triggers:
            lines.append("数据触发提示：" + " ".join(triggers))
        return "\n".join(lines) + "\n\n"

    def _catalog_digest(self) -> str:
        if self.catalog is None:
            return "（未配置数据目录）"
        scanning = bool(getattr(self.catalog_prewarmer, "busy", False))
        try:
            from ..datacatalog.summary import build_digest

            digest = build_digest(self.catalog, max_datasets=30, max_fields=24, with_samples=False)
            if scanning:
                # 启动不再阻塞扫描：首次运行时目录可能还是空的。
                # 这里必须讲清楚，否则模型会以为“没有数据”而直接放弃。
                digest += (
                    "\n（注：数据目录正在后台扫描中。若上面为空或不全，"
                    "直接调用 catalog_query 即可——它会等扫描完成再返回真实字段。）"
                )
            return digest
        except Exception as exc:
            logger.warning("catalog digest failed: %s", exc)
            return "（数据目录读取失败）"

    def _focused_catalog_digest(self, code: str) -> str:
        """Catalog digest limited to datasets referenced by the failing code."""
        if self.catalog is None:
            return ""
        try:
            import re

            from ..datacatalog.summary import build_focused_digest

            tokens = set(re.findall(r"[A-Za-z_][\w.\-]{2,}", code))
            tokens |= set(re.findall(r"[\u4e00-\u9fff]{2,}", code))
            digest = build_focused_digest(
                self.catalog, sorted(tokens), max_datasets=6, max_fields=12
            )
            if digest:
                return digest
        except Exception as exc:
            logger.warning("focused digest failed: %s", exc)
        return self._catalog_digest()[:3500]

    def _recipes_digest(self, query: str) -> str:
        if self.recipes is None:
            return "（未配置配方库）"
        try:
            items = self.recipes.search(query)
            if not items:
                return "（暂无匹配配方）"
            lines = []
            for item in items[:8]:
                params = ", ".join(item.get("params", {}).keys()) if isinstance(item.get("params"), dict) else ""
                lines.append(f"- {item.get('id')}: {item.get('name')} — {item.get('description', '')[:120]}（参数: {params}）")
            return "\n".join(lines)
        except Exception as exc:
            logger.warning("recipes digest failed: %s", exc)
            return "（配方库读取失败）"

    def _safe_args(self, args: dict[str, Any], *, for_trace: bool = False) -> dict[str, Any]:
        """记录/推送用的参数副本。

        ``code`` 默认截到 400 字符——那是给**界面预览**用的。但 trace 还要被
        事后复盘和配方蒸馏读：实测蒸馏时只能看到每个代码块的前 400 字符，
        模型拼出来的“泛化配方”自然是垃圾。所以写 trace 时不截（由 recorder
        的 max_str 封顶）。
        """
        limit = 20000 if for_trace else 400
        safe = {}
        for key, value in (args or {}).items():
            if key == "code" and isinstance(value, str):
                safe["code"] = value[:limit] + ("..." if len(value) > limit else "")
            else:
                safe[key] = value
        return safe

    def _start_catalog_prewarm(self, *, kernel: bool = True) -> None:
        """启动后台预热：数据目录扫描 + 内核启动（幂等；无预热器时只起内核）。

        两者都是"用户已经发了任务、但还没用到"的资源：
        - 目录扫描：与首轮 LLM 调用重叠；
        - 内核启动（实测 11.6~17.6s，大头是 import arcpy）：与两者重叠，
          这样第一个 execute_code 到达时内核已经就绪。

        ``kernel=False``：只扫地目录。计划卡要在扫描后建（才有“用什么”），
        但卡没确认前用户随时可能取消，那时起内核就是白烧。
        """
        if self.catalog_prewarmer is not None:
            try:
                if self.catalog_prewarmer.start():
                    self._emit("catalog_scan", {"state": "started"})
                    self.recorder and self.recorder.record("catalog_scan", {"state": "started"})
            except Exception as exc:  # pragma: no cover - 扫描失败不影响任务
                logger.warning("catalog prewarm start failed: %s", exc)
        if kernel and self.code_runner is not None and hasattr(self.code_runner, "prewarm"):
            try:
                self.code_runner.prewarm()
            except Exception as exc:  # pragma: no cover - 预热失败不影响任务
                logger.debug("kernel prewarm failed: %s", exc)

    def _on_llm_delta(self, kind: str, text: str) -> None:
        """模型流式增量 → 界面事件（``llm_delta``）。

        只转发，不做任何决策；界面不在时（基准/单测）开销就是一次函数调用。
        """
        self._emit("llm_delta", {"kind": kind, "text": text})

    def _emit(self, event: str, payload: dict[str, Any]) -> None:
        if self.on_event:
            try:
                self.on_event(event, payload)
            except Exception:
                pass

    def _graceful_deadline_flush(self) -> None:
        """触发 run_deadline 时优雅收尾：flush provenance.json + 跑 <2s 确定性硬门禁 + 写 _interrupted.json。"""
        try:
            if self.provenance_tracker is not None and hasattr(self.provenance_tracker, "flush"):
                self.provenance_tracker.flush()
        except Exception:
            pass
        inv_payload: dict[str, Any] | None = None
        if getattr(self.config, "invariant_gate_enabled", True):
            try:
                from ..review.invariants import run_invariant_audit

                prov_snap = (
                    getattr(self.provenance_tracker, "snapshot", None)
                    if self.provenance_tracker is not None
                    else None
                )
                inv_payload = run_invariant_audit(
                    self.workspace,
                    forensics=self._get_forensics_report(run_if_missing=False),
                    provenance=prov_snap,
                    max_topo_seconds=1.0,
                    allow_fast_python=False,
                ).to_dict()
            except Exception:
                inv_payload = None
        try:
            state_dir = self.workspace / ".gis_agent"
            state_dir.mkdir(parents=True, exist_ok=True)
            (state_dir / "_interrupted.json").write_text(
                json.dumps(
                    {
                        "reason": "deadline_exceeded",
                        "turn": int(getattr(self.state, "turn", 0) or 0),
                        "run_deadline_seconds": self.config.run_deadline_seconds,
                        "artifacts": list(getattr(self.state, "artifacts", []) or []),
                        "invariant_audit": inv_payload,
                    },
                    ensure_ascii=False,
                    indent=2,
                )
                + "\n",
                encoding="utf-8",
            )
        except Exception:
            pass

    def _cleanup_temp_outputs(self) -> None:
        """DAIR-562 F4：临时件/过程目录仅在 run 收尾执行清理（先释放内核锁，绝不碰正式交付物）。"""
        import shutil

        out_dir = self.workspace / "output"
        if not out_dir.is_dir():
            return
        # 仅在 run 正常完成时清理临时过程目录/文件；异常退出时保留现场便于排障
        if self.state is None or self.state.status != "completed":
            return
        # 先温和释放 ArcPy 工作区缓存（若内核仍在运行）
        if self.code_runner is not None and getattr(self.code_runner, "kernel_state", "idle") == "ready":
            try:
                self.code_runner.run(
                    "import gc\ngc.collect()\ntry:\n    import arcpy\n    arcpy.management.ClearWorkspaceCache()\nexcept Exception:\n    pass\n",
                    timeout=15.0,
                    workspace=str(self.workspace),
                )
            except Exception:
                pass
        cleaned: list[str] = []
        try:
            for entry in list(out_dir.iterdir()):
                name = entry.name
                low = name.lower()
                is_temp_dir = entry.is_dir() and not low.endswith(".gdb") and (
                    name.startswith("_") or low.startswith(("tmp_", "temp_", "scratch_"))
                )
                is_temp_file = entry.is_file() and (
                    name.startswith("_") or low.endswith((".tmp", ".bak"))
                )
                if is_temp_dir:
                    shutil.rmtree(entry, ignore_errors=True)
                    cleaned.append(name + "/")
                elif is_temp_file:
                    try:
                        entry.unlink()
                        cleaned.append(name)
                    except OSError:
                        pass
        except OSError:
            return
        if cleaned and self.recorder is not None:
            self.recorder.record("final_temp_cleanup", {"removed": cleaned[:20]})

    def _finalize(self) -> None:
        if self.state is None:
            return
        self._cleanup_temp_outputs()
        if self._persist_state:
            try:
                self.state.save(str(self.workspace / ".gis_agent" / "runs" / f"{self.state.run_id}.json"))
            except Exception as exc:
                logger.warning("failed to save run state: %s", exc)
            # 消息历史也要落盘，否则“续跑”无从恢复上下文（state 里只有清单/产物）。
            # 单独一个文件：messages 可能上百 KB，别把状态文件撞成日志。
            try:
                import json as _json
                from .forensic_guard import harness_writable

                target = self.workspace / ".gis_agent" / "runs" / f"{self.state.run_id}.messages.json"
                with harness_writable(target):
                    target.write_text(_json.dumps(self._messages, ensure_ascii=False), encoding="utf-8")
            except Exception as exc:
                logger.warning("failed to save messages: %s", exc)
        if self.recorder is not None:
            self.recorder.finish(
                self.state.status,
                {
                    "goal": self.state.goal,
                    "artifacts": self.state.artifacts,
                    "turns": self.state.turn,
                    # 停止原因（“用户停止（跳过后续工具 N 个）”）要进 trace 的 run_end，
                    # 否则事后只能看到 status=stopped，不知道为什么停。
                    "error": self.state.error,
                    # 显式语义验收状态（DAIR-583 P1-4）
                    "verification": dict(getattr(self.state, "verification", None) or {}),
                    # token 用量与缓存命中率：以前只在日志后缀里一闪而过，
                    # 跑完就无法回答“这次花了多少 / 缓存命中率如何”。
                    "usage": self._usage_summary(),
                },
            )
        if self.use_project_log and self._persist_state:
            self._write_project_log()
        self._emit("run_end", self.state.to_dict())

    def _usage_summary(self) -> dict[str, Any]:
        """本次 run 的 token 用量汇总（客户端不支持时返回空结构）。"""
        try:
            getter = getattr(self.llm, "usage_summary", None)
            if callable(getter):
                return getter()
        except Exception as exc:  # pragma: no cover - 统计不能影响收尾
            logger.debug("usage summary failed: %s", exc)
        return {}

    def _write_project_log(self) -> None:
        """把本次运行的事实结论追加到项目日志（确定性，不调用模型）。"""
        try:
            from .project_log import record_run

            record_run(
                self.workspace,
                goal=self.state.goal,
                status=self.state.status,
                turns=self.state.turn,
                artifacts=self.state.artifacts,
                summary=self._finish_summary or self.state.error or "",
                hints=self._hints_seen,
                design_notes=self._design_notes,
                run_id=self.state.run_id,
            )
        except Exception as exc:  # pragma: no cover
            logger.warning("project log write failed: %s", exc)

    def _continue(self) -> TaskState:
        """Continue an interrupted run with existing messages."""
        if self.state is None:
            raise RuntimeError("No task to continue")
        while self.state.turn < self.config.max_turns and self.state.status == "running":
            self.state.turn += 1
            if self.recorder is not None:
                self.recorder.record("turn", {"turn": self.state.turn, "resumed": True})
            self._compact_if_needed()
            self._sanitize_messages()
            try:
                response, actions = self.codec.call(
                    self._messages,
                    self.registry.schemas(),
                    task_type="agent",
                    temperature=0.1,
                    on_delta=self._on_llm_delta,
                )
            except Exception as exc:
                self.state.status = "llm_unavailable"
                self.state.error = f"LLM 不可用: {exc}"
                if self.recorder is not None:
                    self.recorder.record("llm_error", {"error": str(exc)[:500]})
                break
            self._append_assistant(response.content, response.tool_calls, actions)
            stop = False
            # 每轮都新建：续跑轮的工具观察也要附图/进对话。
            # 踩过的坑：这里曾经直接引用 ``turn_observations``，而它只在 ``run()``
            # 的作用域里定义 —— 任何走 resume 的路径都 NameError，ask_user
            # （模型“关键信息缺失时才问”的合法出口）用户答完必崩。
            turn_observations: list[Observation] = []
            for action, observation in self._run_actions(actions):
                if observation is not None:
                    turn_observations.append(observation)
                    self._append_observation(observation, action)
                if self._stopped_on is action:
                    stop = True
                    break
            self._append_turn_images(turn_observations)
            if stop:
                break
        if self.state.status == "running":
            self.state.status = "max_turns" if self.state.turn >= self.config.max_turns else "stopped"
        self._finalize()
        return self.state
