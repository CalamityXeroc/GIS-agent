# -*- coding: utf-8 -*-
"""子代理：把一段自包含的子任务放进**独立对话上下文**里跑完，只把结论带回父会话。

为什么需要：长任务里所有中间过程都挤在一条消息列表里，每轮都要重发整段历史，
越跑越贵，还会撞 ``max_turns``（实测 4a 跑满 120 轮）。子代理复用同一个
``AgentLoop``，但给它自己的 messages / TaskState / trace —— **对话隔离**；
ArcPy 内核、workspace、CodeRunner 仍然共享：内核是单例 + 串行执行锁，开第二个
既要重新 ``import arcpy``（~15s）又会和 ArcGIS Pro 抢 GP，收益远小于代价。

对外只有一个入口：``SubAgentRunner``。``runner.build_engine`` 建好它、把
``runner.run`` 塞进 ``ctx.extra["subagent_factory"]``，``delegate`` 工具在调用时取用。
"""

from __future__ import annotations

import concurrent.futures
import json
import logging
import threading
import time
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Mapping, Sequence

from ..review import (
    ReviewClaim,
    ReviewVerdict,
    assertion_catalog,
    parse_review_payload,
)
from ..runtime.fast_geo_runner import FastGeoRunner
from ..runtime.router import DualEngineRunner
from ..trace.recorder import RunRecorder
from .loop import AgentLoop
from .state import Observation
from .tool_codec import extract_json_object
from .tools import EngineContext

logger = logging.getLogger(__name__)

DEFAULT_MAX_PER_RUN = 3
DEFAULT_MAX_TURNS = 30
MIN_MAX_TURNS = 5
MAX_MAX_TURNS = 60
DEFAULT_TIMEOUT_SECONDS = 900.0
#: 子代理的上下文软上限（比父小：子任务本来就该是短对话）
CHILD_CONTEXT_SOFT_LIMIT = 60_000
#: 子代理单次 execute_code 的超时（父默认 600s）。卡死的 GP 调用要尽快失败：
#: 600s 那一档实测让一次卡死吃掉 10 分钟，而子代理的产出往往不需要那么久。
DEFAULT_EXEC_TIMEOUT_SECONDS = 300.0
#: 子代理 system prompt 里最多列几个技能（父默认 40 个 / 13k 字符）。
CHILD_SKILLS_MAX = 12
#: 子代理不能用的工具：delegate 防递归，ask_user 会让子任务停下来等人，
#: review_result 防“复核者再复核”的无限套娃。
SUBAGENT_EXCLUDED_TOOLS = ("delegate", "ask_user", "review_result")

ROLE_PREAMBLE = """## 你是子代理（subagent）

- 你看不到父代理的对话历史：**任务描述就是你的全部上下文**，数据路径/字段/坐标系/输出位置都在里面。
- 不要去猜父代理做过什么；缺信息先用 catalog_query / read_document 自己查，查不到再在 finish 里说明。
- 父代理只能看到你的 finish 摘要：摘要必须写「结论 + 产物路径 + 关键参数（坐标系/字段/阈值/分级）」，不要写过程流水账。
- 你与父代理共享同一个工作区和 ArcPy 内核：不要清空内核变量，不要删你没创建的产物；
  自己的变量一律加 `sa_` 前缀（如 `sa_pts` / `sa_df`），别覆盖父代理的同名变量。
- 你没有 ask_user（父在等你，不能停下来问人），也不能再派子代理。
"""

#: 复核子代理能用的工具：**只读数据 + 跑断言 + 复算**，不给任何写产物/改任务的入口。
REVIEW_TOOLS = ("assertion_check", "catalog_query", "read_file", "execute_code", "finish")

REVIEW_ACCEPTANCE = (
    "对 claim 里的每条断言用 assertion_check 跑一遍，并用数据独立复算关键数字；"
    'finish 的 summary 必须是严格 JSON：'
    '{"verdict":"pass|fail","findings":[{"code":"...","severity":"error|warning",'
    '"detail":"...","claimed":...,"measured":...}],"checked":["..."],"notes":"..."}'
)

REVIEW_PREAMBLE = """## 你是独立复核子代理（blind reviewer）

- **你看不到主代理的步骤、日志、中间推理和 trace**：任务描述里只有「任务目标 + 主代理结论（claim）
  + 系统量测的数据摘要（facts） + 断言库」。这是刻意的：看到过程就会被过程带走，变成复述。
- 不要猜主代理是怎么做的，也不要评价方法是否优雅；只判定**数字、几何、单位**对不对。
- 先调用 assertion_check 跑本任务的断言；断言只是下限，关键数字要自己用 execute_code 从数据复算
  （只读，不写产物；变量加 `rv_` 前缀，别覆盖主代理的内核变量）。
- 不要复述 claim 的结论；发现不一致就写进 findings，并给出 claimed / measured 两个数。
- 没有发现就 verdict=pass、findings=[]；不确定的写 warning，不要写 error。
- finish 的 summary 必须是**严格 JSON**（不要 markdown 代码块）：
  {"verdict":"pass|fail","findings":[{"code":"conservation.partition_mismatch","severity":"error","detail":"...","claimed":...,"measured":...}],"checked":["conservation.sum_equals"],"notes":"..."}
"""

#: 复核 prompt 里 facts 的字符上限（再大就截断，避免把子代理的上下文一次打满）。
REVIEW_FACTS_MAX_CHARS = 22_000


def _compact_facts(facts: Mapping[str, Any], limit: int = REVIEW_FACTS_MAX_CHARS) -> str:
    """把量测事实压成复核 prompt 能装下的大小（保留断言要用的数字）。"""
    datasets = facts.get("datasets") if isinstance(facts, Mapping) else None
    compact: dict[str, Any] = {"datasets": {}}
    if isinstance(datasets, Mapping):
        for path, entry in list(datasets.items())[:20]:
            if not isinstance(entry, Mapping):
                continue
            keep = {
                key: entry[key]
                for key in (
                    "exists", "kind", "count", "crs", "geometry_types", "area_total", "area_unit",
                    "bbox", "invalid_count", "overlap_ratio", "cell_size", "stats", "coverage", "contents",
                    "relations",
                )
                if key in entry
            }
            if isinstance(entry.get("fields"), Mapping):
                keep["fields"] = {
                    str(name): {k: v for k, v in stats.items() if k in ("sum", "min", "max", "count", "mean")}
                    for name, stats in entry["fields"].items()
                    if isinstance(stats, Mapping)
                }
            if isinstance(entry.get("group_sums"), Mapping):
                keep["group_sums"] = {
                    str(name): dict(list(values.items())[:60])
                    for name, values in entry["group_sums"].items()
                    if isinstance(values, Mapping)
                }
            compact["datasets"][str(path)] = keep
    text = json.dumps(compact, ensure_ascii=False, default=str)
    if len(text) > limit:
        text = text[:limit] + "\n…（facts 过长已截断，完整内容可用 assertion_check(paths=...) 重新量测）"
    return text


def build_review_task(
    claim: ReviewClaim,
    facts: Mapping[str, Any],
    assertions: list[dict[str, Any]] | None = None,
) -> str:
    """拼复核任务：**只有**目标 + 结论 + 数据摘要 + 断言库，没有任何主轨迹。"""
    specs = list(assertions if assertions is not None else claim.assertions)
    catalog_lines = [
        f"- `{item['type']}`（{item['family']}）：{item['summary']}；参数：{item['params']}"
        for item in assertion_catalog()
    ]
    return (
        "## 复核对象\n\n"
        "### 1. 任务目标\n"
        f"{claim.goal or '（未提供）'}\n\n"
        "### 2. 主代理给出的结论（claim，可能含错误；不要复述）\n"
        f"```json\n{json.dumps(claim.to_dict(), ensure_ascii=False, indent=2, default=str)}\n```\n\n"
        "### 3. 数据与产物量测摘要（facts，系统直接从数据量测）\n"
        f"```json\n{_compact_facts(facts)}\n```\n\n"
        "### 4. 本任务的断言清单\n"
        f"```json\n{json.dumps(specs, ensure_ascii=False, indent=2, default=str)}\n```\n\n"
        "### 5. 断言库（assertion_check 的 type 只能取这些）\n"
        + "\n".join(catalog_lines)
        + "\n\n## 要求\n"
        "1. 调用 assertion_check：把上面的断言清单原样传进 `assertions`，`paths` 传 claim.data_paths，"
        "`claim` 传 claim，`group_fields` 按需声明（例如 {\"POP\": \"ZONE\"}）。"
        "系统会重新量测数据；也可把上面的 facts 直接传给 `facts` 参数复用。\n"
        "2. 断言只是下限：关键数字（总量/分区合计/面积/密度）自己用 execute_code 从数据复算一遍；"
        "只读，不创建/修改任何产物。\n"
        "3. 只判数据与结论是否一致，不评价做法；发现不一致写 finding（claimed / measured 都要有）。\n"
        "4. 完成后调用 finish，summary 输出严格 JSON（schema 见上）。\n"
    )


def _verdict_from_result(result: SubtaskResult) -> ReviewVerdict:
    """把复核子代理的 finish 摘要解析成 :class:`ReviewVerdict`（解析失败=unparsed）。"""
    payload = extract_json_object(result.summary) if result.summary else None
    if isinstance(payload, Mapping):
        verdict = parse_review_payload(payload, raw=result.summary)
        # 没跑完的子代理即使 self-report pass 也不能算通过
        if not result.ok and verdict.status == "pass":
            verdict.status = result.status or "error"
    elif result.ok:
        verdict = ReviewVerdict(
            status="unparsed",
            raw=result.summary[:8000],
            notes="复核者没有按约定输出 JSON 判定",
        )
    else:
        verdict = ReviewVerdict(
            status=result.status or "error",
            raw=result.summary[:8000],
            notes=result.summary[:500],
        )
    verdict.subtask_id = result.subtask_id
    verdict.turns = result.turns
    verdict.tokens = result.tokens
    verdict.elapsed_s = result.elapsed_s
    verdict.trace = result.trace
    verdict.error = result.error or verdict.error
    return verdict


@dataclass
class SubtaskResult:
    """一个子代理的最终结果（父代理能看到的**全部**信息）。"""

    subtask_id: str
    status: str
    summary: str
    methodology: str = ""
    artifacts: list[str] = field(default_factory=list)
    turns: int = 0
    elapsed_s: float = 0.0
    tokens: int = 0
    trace: str = ""
    error: str = ""
    #: 子代理跑的时候内核被看门狗硬杀并重启过（父的内核变量已丢）
    kernel_restarted: bool = False
    #: 执行模式（``parallel_fast_geo`` / ``sequential_fast_geo`` / ``sequential_arcpy_safe``）
    execution_mode: str = ""
    #: 回给父的观察体上限（``engine.subagent_result_max_chars``）
    max_chars: int = 4000

    @property
    def ok(self) -> bool:
        return self.status == "completed"

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "subtask_id": self.subtask_id,
            "status": self.status,
            "summary": self.summary,
            "methodology": self.methodology,
            "artifacts": list(self.artifacts),
            "turns": self.turns,
            "elapsed_s": round(self.elapsed_s, 1),
            "tokens": self.tokens,
            "trace": self.trace,
            "error": self.error,
            "kernel_restarted": self.kernel_restarted,
        }
        if self.execution_mode:
            payload["execution_mode"] = self.execution_mode
        return payload

    def to_observation(self) -> Observation:
        """转成父代理看到的那条工具返回。

        子代理的意义就是省上下文，所以这里对摘要做硬截断（结构字段保留，
        模型仍然拿得到产物路径与状态）；完整内容在 trace 里。
        """
        max_chars = int(self.max_chars or 4000)
        payload = self.to_dict()
        if len(payload["summary"]) > 1500:
            payload["summary"] = payload["summary"][:1500] + "…（摘要过长已截断）"
        text = json.dumps(payload, ensure_ascii=False)
        if len(text) > max_chars:
            payload["summary"] = payload["summary"][:600] + "…（已截断，完整内容见 trace）"
            text = json.dumps(payload, ensure_ascii=False)[:max_chars]
        head = "子代理完成" if self.ok else f"子代理未完成（{self.status}）"
        return Observation(
            ok=self.ok,
            summary=f"{head}：{self.summary[:600]}",
            data=payload,
            artifacts=list(self.artifacts),
            error=None if self.ok else {"type": "SubagentNotCompleted", "message": self.status or "unknown"},
            hint=(
                "注意：子代理执行期间内核被看门狗重启过，你在内核里的变量已丢失，需要重新建立。"
                if self.kernel_restarted
                else ("" if self.ok else "可以缩小范围重派一次，或改用 execute_code 自己完成这一段。")
            ),
        )


def _usage_total(client: Any) -> int:
    try:
        summary = client.usage_summary() or {}
    except Exception:
        return 0
    return int(summary.get("prompt_tokens", 0) or 0) + int(summary.get("completion_tokens", 0) or 0)


class SubAgentRunner:
    """一个父 loop 对应一个 runner（记录已派数量、转发子代理事件）。"""

    def __init__(
        self,
        parent: AgentLoop,
        *,
        max_per_run: int = DEFAULT_MAX_PER_RUN,
        max_turns: int = DEFAULT_MAX_TURNS,
        timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS,
        exec_timeout_seconds: float = DEFAULT_EXEC_TIMEOUT_SECONDS,
        result_max_chars: int = 4000,
        max_reviews_per_run: int = 1,
        review_max_turns: int = 20,
        review_timeout_seconds: float = 600.0,
        review_exec_timeout_seconds: float = 300.0,
    ) -> None:
        self.parent = parent
        self.max_per_run = max(1, int(max_per_run))
        self.max_turns = self._clamp_turns(max_turns)
        self.timeout_seconds = float(timeout_seconds or DEFAULT_TIMEOUT_SECONDS)
        self.exec_timeout = max(60.0, float(exec_timeout_seconds or DEFAULT_EXEC_TIMEOUT_SECONDS))
        self.result_max_chars = int(result_max_chars or 4000)
        #: 复核单独计数：W5 的 token 翻倍，交付级任务默认只复核一次
        self.max_reviews_per_run = max(1, int(max_reviews_per_run))
        self.review_max_turns = self._clamp_turns(review_max_turns)
        self.review_timeout = float(review_timeout_seconds or 600.0)
        self.review_exec_timeout = max(60.0, float(review_exec_timeout_seconds or 300.0))
        self._used = 0
        self._reviews = 0
        self._lock = threading.Lock()
        self._emit_lock = threading.Lock()

    # ------------------------------------------------------------------ public
    def can_run_parallel(
        self, subtasks: Sequence[Mapping[str, Any]] | None = None
    ) -> bool:
        """当前父执行器是否处于无 ArcPy 独占锁的安全并发路径（FastGeo/GDAL）。"""
        runner = getattr(self.parent, "code_runner", None)
        if runner is None:
            return False
        if isinstance(runner, FastGeoRunner):
            return True
        if isinstance(runner, DualEngineRunner):
            fast = getattr(runner, "fast", None)
            if not isinstance(fast, FastGeoRunner):
                return False
            items = list(subtasks or [])
            explicit_backends = [
                str(item.get("backend") or "").strip().lower()
                for item in items
                if isinstance(item, Mapping) and str(item.get("backend") or "").strip()
            ]
            if any(b == "arcpy" for b in explicit_backends):
                return False
            if items and len(explicit_backends) == len(items) and all(
                b == "fast_geo" for b in explicit_backends
            ):
                return True
            if bool(getattr(runner, "prefer_fast_geo", False)):
                return True
            arcpy_state = str(getattr(getattr(runner, "arcpy", None), "kernel_state", "") or "")
            return arcpy_state == "unavailable"
        return False

    def _spawn_isolated_fast_geo_runner(self, state_dir: Path) -> FastGeoRunner:
        """为并发子代理新实例化独立 ``FastGeoRunner``（绝不共享进程或命名空间）。"""
        parent_runner = getattr(self.parent, "code_runner", None)
        base: Any = None
        if isinstance(parent_runner, FastGeoRunner):
            base = parent_runner
        elif isinstance(parent_runner, DualEngineRunner) and isinstance(
            getattr(parent_runner, "fast", None), FastGeoRunner
        ):
            base = parent_runner.fast
        ws = Path(getattr(base, "workspace", self.parent.workspace)) if base is not None else self.parent.workspace
        py_exec = (getattr(base, "python_executable", None) or None) if base is not None else None
        base_timeout = float(getattr(base, "exec_timeout", self.exec_timeout) or self.exec_timeout) if base is not None else self.exec_timeout
        startup_timeout = float(getattr(base, "startup_timeout", 30.0) or 30.0) if base is not None else 30.0
        ws_jail = bool(getattr(base, "workspace_jail", True)) if base is not None else True
        return FastGeoRunner(
            workspace=ws,
            python_executable=py_exec,
            state_dir=state_dir,
            exec_timeout=min(base_timeout, self.exec_timeout),
            startup_timeout=startup_timeout,
            workspace_jail=ws_jail,
        )

    def run_parallel(
        self,
        subtasks: Sequence[Mapping[str, Any]],
        *,
        max_parallel: int = 3,
    ) -> list[SubtaskResult]:
        """批量执行子任务：FastGeo 无 Pro 路径并发隔离，ArcPy 路径强制串行。"""
        items = list(subtasks or [])
        if not items:
            return []
        can_parallel = self.can_run_parallel(items)
        cap = max(1, min(int(max_parallel or 3), 3))

        results: list[SubtaskResult | None] = [None] * len(items)
        runnable: list[tuple[int, str, Mapping[str, Any]]] = []
        with self._lock:
            for idx, raw in enumerate(items):
                self._used += 1
                sid = f"sa{self._used}"
                if self._used > self.max_per_run:
                    results[idx] = SubtaskResult(
                        subtask_id=sid,
                        status="refused",
                        summary=f"本次运行最多派 {self.max_per_run} 个子代理，已达上限，剩下的请自己做。",
                        error="subagent limit reached",
                    )
                    continue
                task_text = str((raw or {}).get("task") or "").strip() if isinstance(raw, Mapping) else ""
                if len(task_text) < 10:
                    results[idx] = SubtaskResult(
                        subtask_id=sid,
                        status="refused",
                        summary="task 太短：子代理看不到你的对话，任务必须自包含",
                        error="task must be self-contained",
                    )
                    continue
                runnable.append((idx, sid, raw))

        if can_parallel and len(runnable) > 1 and cap > 1:
            mode = "parallel_fast_geo"
        elif can_parallel:
            mode = "sequential_fast_geo"
        else:
            mode = "sequential_arcpy_safe"

        for idx, res in enumerate(results):
            if res is not None and not res.execution_mode:
                res.execution_mode = mode

        def _run_one(entry: tuple[int, str, Mapping[str, Any]]) -> tuple[int, SubtaskResult]:
            idx, sid, raw = entry
            task_text = str(raw.get("task") or "").strip()
            acceptance = str(raw.get("acceptance") or "")
            max_turns = raw.get("max_turns")
            tools = raw.get("tools")
            if mode == "parallel_fast_geo":
                sub_state_dir = self.parent.workspace / ".gis_agent" / "subagents" / sid
                sub_state_dir.mkdir(parents=True, exist_ok=True)
                isolated_runner = self._spawn_isolated_fast_geo_runner(sub_state_dir)
                try:
                    res = self._execute(
                        sid=sid,
                        task=task_text,
                        acceptance=acceptance,
                        max_turns=max_turns,
                        tools=tools,
                        role_preamble=ROLE_PREAMBLE,
                        kind="子代理",
                        timeout_seconds=self.timeout_seconds,
                        exec_timeout=self.exec_timeout,
                        result_max_chars=self.result_max_chars,
                        code_runner_override=isolated_runner,
                        state_dir_override=sub_state_dir,
                        execution_mode=mode,
                    )
                finally:
                    try:
                        isolated_runner.shutdown()
                    except Exception:
                        logger.warning("failed to shutdown isolated FastGeoRunner for %s", sid)
                return idx, res
            res = self._execute(
                sid=sid,
                task=task_text,
                acceptance=acceptance,
                max_turns=max_turns,
                tools=tools,
                role_preamble=ROLE_PREAMBLE,
                kind="子代理",
                timeout_seconds=self.timeout_seconds,
                exec_timeout=self.exec_timeout,
                result_max_chars=self.result_max_chars,
                execution_mode=mode,
            )
            return idx, res

        if mode == "parallel_fast_geo":
            workers = min(cap, len(runnable))
            with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
                futures = [pool.submit(_run_one, entry) for entry in runnable]
                for fut in concurrent.futures.as_completed(futures):
                    idx, res = fut.result()
                    if not res.execution_mode:
                        res.execution_mode = mode
                    results[idx] = res
        else:
            for entry in runnable:
                idx, res = _run_one(entry)
                if not res.execution_mode:
                    res.execution_mode = mode
                results[idx] = res

        return [r for r in results if r is not None]

    def run(
        self,
        *,
        task: str,
        acceptance: str = "",
        max_turns: int | None = None,
        tools: list[str] | None = None,
    ) -> SubtaskResult:
        """跑一段子任务；任何失败都折成 ``SubtaskResult``，不抛异常。"""
        with self._lock:
            self._used += 1
            sid = f"sa{self._used}"
            over_limit = self._used > self.max_per_run
        if over_limit:
            return SubtaskResult(
                subtask_id=sid,
                status="refused",
                summary=f"本次运行最多派 {self.max_per_run} 个子代理，已达上限，剩下的请自己做。",
                error="subagent limit reached",
            )
        return self._execute(
            sid=sid,
            task=task,
            acceptance=acceptance,
            max_turns=max_turns,
            tools=tools,
            role_preamble=ROLE_PREAMBLE,
            kind="子代理",
            timeout_seconds=self.timeout_seconds,
            exec_timeout=self.exec_timeout,
            result_max_chars=self.result_max_chars,
        )

    def run_review(
        self,
        *,
        claim: ReviewClaim | Mapping[str, Any],
        facts: Mapping[str, Any],
        assertions: list[dict[str, Any]] | None = None,
    ) -> ReviewVerdict:
        """跑一次**只看数据 + 结论**的复核，返回结构化判定（不抛异常）。

        与 :meth:`run` 的关键差别：任务描述由 :func:`build_review_task` 现拼，
        **不包含**父 loop 的任何消息/日志/中间推理；工具表只留只读复核所需的 5 个；
        子代理配置里关掉 ``review_enabled``，防止复核者再触发一次复核。
        """
        self._reviews += 1
        sid = f"rv{self._reviews}"
        if self._reviews > self.max_reviews_per_run:
            return ReviewVerdict(
                subtask_id=sid,
                status="refused",
                notes=f"本次运行最多复核 {self.max_reviews_per_run} 次，已达上限",
                error="review limit reached",
            )
        claim_obj = claim if isinstance(claim, ReviewClaim) else ReviewClaim.from_dict(claim)
        raw_specs = assertions if assertions is not None else claim_obj.assertions
        task = build_review_task(claim_obj, facts, raw_specs)
        result = self._execute(
            sid=sid,
            task=task,
            acceptance=REVIEW_ACCEPTANCE,
            max_turns=self.review_max_turns,
            tools=list(REVIEW_TOOLS),
            role_preamble=REVIEW_PREAMBLE,
            kind="复核子代理",
            timeout_seconds=self.review_timeout,
            exec_timeout=self.review_exec_timeout,
            result_max_chars=8000,
        )
        return _verdict_from_result(result)

    # --------------------------------------------------------------- internal
    def _execute(
        self,
        *,
        sid: str,
        task: str,
        acceptance: str,
        max_turns: int | None,
        tools: list[str] | None,
        role_preamble: str,
        kind: str,
        timeout_seconds: float,
        exec_timeout: float,
        result_max_chars: int,
        code_runner_override: Any | None = None,
        state_dir_override: Path | None = None,
        execution_mode: str = "",
    ) -> SubtaskResult:
        budget = self._clamp_turns(max_turns or self.max_turns)
        deadline_budget = self._deadline_budget(timeout_seconds)
        if deadline_budget < 60:
            result = SubtaskResult(
                subtask_id=sid,
                status="refused",
                summary=f"父任务剩余时间不足（{deadline_budget:.0f}s），{kind}来不及跑完，请自己完成。",
                error="insufficient parent budget",
                execution_mode=execution_mode,
            )
            self._emit_end(sid, result)
            return result
        self._emit(
            "subagent_start",
            {"subtask_id": sid, "task": task[:200], "max_turns": budget, "timeout_s": round(deadline_budget),
             "kind": kind},
        )

        allowed = [n for n in self.parent.registry.names() if n not in SUBAGENT_EXCLUDED_TOOLS]
        if tools:
            # finish 永远保留：收窄 tools 时把它过滤掉，子代理就永远交不了差，
            # 只能撞 max_turns（docs/subagent.md 里的契约也是这么写的）。
            wanted = {str(x) for x in tools} | {"finish"}
            allowed = [n for n in allowed if n in wanted]
        if not allowed:
            result = SubtaskResult(
                subtask_id=sid,
                status="refused",
                summary=f"{kind}的工具表为空（tools 收窄过度），请放宽 tools 或自己完成。",
                error="empty tool subset",
                execution_mode=execution_mode,
            )
            self._emit_end(sid, result)
            return result

        parent_run = str(getattr(getattr(self.parent, "state", None), "run_id", "") or "run")
        recorder = RunRecorder(f"{parent_run}__{sid}", self.parent.workspace / ".gis_agent" / "traces")
        config = replace(
            self.parent.config,
            max_turns=budget,
            run_deadline_seconds=deadline_budget,
            context_soft_limit_tokens=min(
                int(self.parent.config.context_soft_limit_tokens or CHILD_CONTEXT_SOFT_LIMIT),
                CHILD_CONTEXT_SOFT_LIMIT,
            ),
            # 子代理的成功运行不沉淀配方：它只是父任务的一段，蒸馏价值归父
            distill_after_success="off",
            # 子代理没有“人”可确认计划卡：打印出去也只是刷屏，直接关掉
            plan_card=False,
            # 子任务的产物由父代理统一交付：子层出一份“成果包”只会把半成品
            # 写成正式报告，且会和父的同名文件抢字
            report_enabled=False,
            role_preamble=role_preamble,
            # 子代理的卡死要尽快失败，别用父那档 600s
            exec_timeout=min(float(self.parent.config.exec_timeout or 600.0), exec_timeout),
            # 技能目录 111 条占 13k 字符，子任务用不到那么多
            skills_max=CHILD_SKILLS_MAX,
            # 复核子代理的 finish 不能再触发一次复核（套娃会把 token 翻成四倍）
            review_enabled=False,
            review_require_before_finish=False,
        )
        # 不能直接复用父的 ctx：run() 会把 context.state 覆盖成子状态，
        # 父的工具随后读到的就是子状态了。
        context = replace(self.parent.context) if isinstance(self.parent.context, EngineContext) else self.parent.context
        if isinstance(context, EngineContext):
            context.extra = dict(context.extra)
            if state_dir_override is not None:
                context.extra["subagent_state_dir"] = str(state_dir_override)
                context.provenance = None
        active_runner = code_runner_override if code_runner_override is not None else self.parent.code_runner
        if code_runner_override is not None:
            try:
                context.code_runner = code_runner_override
            except Exception:
                pass
        # execute_code 的默认超时取的是 ctx.exec_timeout，不只是 config
        try:
            context.exec_timeout = config.exec_timeout
            # 模型可以自己传 timeout_seconds，这里兜住：子代理不允许超过自己的上限
            parent_cap = float(getattr(context, "max_exec_timeout", 0.0) or 0.0)
            context.max_exec_timeout = min(exec_timeout, parent_cap) if parent_cap > 0 else exec_timeout
        except Exception:
            pass

        child = AgentLoop(
            workspace=self.parent.workspace,
            llm_client=self.parent.llm,
            registry=self.parent.registry.subset(allowed),
            context=context,
            code_runner=active_runner,
            catalog=self.parent.catalog,
            # 验收交给父代理：子层的 finish 若跑父的 Verifier，会拿**父任务的整任务要求**
            # 去判一段子任务（还要对整个 output/ 做结构体检），子任务必然被拒 3 次后记 failed。
            # 子代理的产物由父的 verify_outputs / finish 统一验收。
            verifier=None,
            recipes=self.parent.recipes,
            recorder=recorder,
            config=config,
            on_event=self._child_event(sid),
            # 子代理的任务描述就是规格，不需要再花一次 LLM 往返抽取需求
            auto_extract_requirements=False,
            use_project_log=False,
            should_stop=self._parent_stopped,
        )

        requirements = (
            [{"id": "SA1", "text": acceptance, "acceptance": acceptance, "source": "delegate"}]
            if acceptance
            else None
        )
        tokens_before = _usage_total(self.parent.llm)
        kernel_before = getattr(active_runner, "_kernel", None)
        started = time.monotonic()
        try:
            state = child.run(task, requirements=requirements, reset_runner=False, persist_state=False)
            status = str(state.status)
            summary = str(state.final_summary or "")
            methodology = str(state.methodology or "")
            artifacts = list(state.artifacts or [])
            turns = int(state.turn or 0)
            error = str(state.error or "")
        except Exception as exc:  # 子代理崩了不能拖垮父
            logger.exception("%s %s crashed", kind, sid)
            status, summary, methodology, artifacts, turns = "error", "", "", [], 0
            error = f"{type(exc).__name__}: {exc}"
        elapsed = time.monotonic() - started
        if status != "completed" and not summary:
            summary = error or f"{kind}状态 {status}，没有给出结论"

        result = SubtaskResult(
            subtask_id=sid,
            status=status,
            summary=summary,
            methodology=methodology,
            artifacts=artifacts,
            turns=turns,
            elapsed_s=elapsed,
            tokens=max(0, _usage_total(self.parent.llm) - tokens_before),
            trace=self._relative(recorder.jsonl_path),
            error=error,
            # 看门狗硬杀内核后 CodeRunner 会重建一个新的：父的内核变量已经没了，
            # 这个信号必须回给父，否则它会拿旧变量名继续写代码然后连错几次。
            kernel_restarted=(
                code_runner_override is None
                and kernel_before is not None
                and getattr(active_runner, "_kernel", None) is not kernel_before
            ),
            execution_mode=execution_mode,
            max_chars=result_max_chars,
        )
        self._emit_end(sid, result)
        return result

    # ----------------------------------------------------------------- helpers
    @staticmethod
    def _clamp_turns(value: Any) -> int:
        try:
            turns = int(value)
        except (TypeError, ValueError):
            turns = DEFAULT_MAX_TURNS
        return max(MIN_MAX_TURNS, min(MAX_MAX_TURNS, turns))

    def _deadline_budget(self, timeout_seconds: float | None = None) -> float:
        """子代理的墙钟预算 = min(自己的上限, 父的剩余 - 30s 收尾余量)。

        不夹的话，父只剩 3 分钟时子代理仍按 900s 跑：父会被子拖着一起超时，
        而超时后父已经没有余量做收尾了。
        """
        budget = float(timeout_seconds if timeout_seconds is not None else self.timeout_seconds)
        deadline = getattr(self.parent, "_deadline", None)
        if deadline is not None:
            budget = min(budget, deadline - time.monotonic() - 30.0)
        return max(0.0, budget)

    def _parent_stopped(self) -> bool:
        state = getattr(self.parent, "state", None)
        return state is not None and str(getattr(state, "status", "running")) != "running"

    def _relative(self, path: Any) -> str:
        try:
            return str(path.relative_to(self.parent.workspace)).replace("\\", "/")
        except Exception:
            return str(path).replace("\\", "/")

    def _emit(self, event: str, payload: dict[str, Any]) -> None:
        emit = getattr(self.parent, "_emit", None)
        if callable(emit):
            try:
                with self._emit_lock:
                    emit(event, payload)
            except Exception:  # pragma: no cover - 事件只是展示
                pass

    def _emit_end(self, sid: str, result: SubtaskResult) -> None:
        self._emit(
            "subagent_end",
            {
                "subtask_id": sid,
                "status": result.status,
                "summary": result.summary[:1200],
                "turns": result.turns,
                "elapsed_s": round(result.elapsed_s, 1),
                "artifacts": len(result.artifacts),
            },
        )

    def _child_event(self, sid: str):
        """把子代理的工具事件转成 UI 认的 ``subagent_*``（其余事件不转发，避免刷屏）。"""

        def _forward(kind: str, payload: dict[str, Any]) -> None:
            if kind == "tool_call":
                self._emit(
                    "subagent_tool",
                    {"subtask_id": sid, "tool": payload.get("tool"), "args": payload.get("args") or {}},
                )
            elif kind == "tool_result" and not payload.get("ok", True):
                self._emit(
                    "subagent_warn",
                    {"subtask_id": sid, "tool": payload.get("tool"), "summary": payload.get("summary") or ""},
                )

        return _forward
