# -*- coding: utf-8 -*-
"""Code repair loop: feed errors back to the model and retry.

This is the single highest-leverage reliability feature: instead of treating a
failed ``execute_code`` as terminal, the engine asks the model to fix the code
using the real traceback and the real data schema.
"""

from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .state import Observation
from .tool_codec import extract_json_object

logger = logging.getLogger(__name__)


@dataclass
class RepairAttempt:
    """One repair round."""

    attempt: int
    error: str
    code: str
    thought: str = ""
    ok: bool = False
    observation: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "attempt": self.attempt,
            "error": self.error,
            "thought": self.thought,
            "ok": self.ok,
            "code_preview": self.code[:1200],
            "observation": self.observation,
        }


def _extract_code_block(text: str) -> str:
    """Extract the largest fenced code block from a model reply."""
    import re

    blocks = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text, re.DOTALL)
    if not blocks:
        return ""
    return max(blocks, key=len).strip()


class CodeRepairer:
    """Bounded self-repair for execute_code failures."""

    def __init__(
        self,
        *,
        llm_client: Any,
        code_runner: Any,
        max_attempts: int = 4,
        llm_budget_seconds: float = 150.0,
        max_repair_seconds: float = 120.0,
        min_attempt_seconds: float = 5.0,
    ):
        self.llm_client = llm_client
        self.code_runner = code_runner
        self.max_attempts = max(1, int(max_attempts))
        #: 单次失败允许的**总**修复时长（墙钟）。修复是加速手段：一直修不好说明
        #: 方向错了，该把错误原样交回主循环让模型换思路（例如先去 print 看数据），
        #: 而不是把整跑预算耗在同一个错上。实测 14 届任务二a：3000s 里 2700s
        #: 花在同一个 CSV 解析失败的反复修复上，最后撞时限。
        self.max_repair_seconds = float(max_repair_seconds or 0)
        #: 剩余预算少于这么多秒就不再开新一轮：开了也跑不完，只会把调用方
        #: 给的超时又撑破一次（DAIR-470：400s 的 execute_code 被修复循环重跑成 1019s）。
        self.min_attempt_seconds = float(min_attempt_seconds or 0)
        #: 单次修复调用的 LLM 预算上限（含重试/退避）。
        #: 修复只是加速手段：修不好就退回主循环让模型看错误，不值得等满
        #: 420s + 8 次退避（实测一次能烧 950s，14 届任务四a 第 7 轮）。
        self.llm_budget_seconds = float(llm_budget_seconds or 0) or None

    # ------------------------------------------------------------------ public
    def run(
        self,
        *,
        intent: str,
        code: str,
        observation: Observation,
        catalog_digest: str = "",
        recipes_digest: str = "",
        timeout: float = 120.0,
        workspace: str | None = None,
        on_attempt: Any = None,
        deadline: float | None = None,
        preferred_engine: str | None = None,
        gis_agent_frozen: bool = False,
        recorder: Any = None,
    ) -> tuple[Observation, str, list[RepairAttempt]]:
        """Repair failed code until it works or attempts are exhausted.

        ``deadline`` 是 ``time.monotonic()`` 口径的绝对截止时刻：本次 execute_code
        调用（首次执行 + 所有修复重跑）共用一个墙钟预算。每次重跑只拿“剩下的时间”，
        预算不够就不再开新一轮 —— 超时是**这一步**的上限，不是每次执行的上限。

        DAIR-583 P0-2 / P0-3：
        - 沿用首次执行引擎（``preferred_engine="fast_geo"`` 时禁止修复代码擅自切到 ArcPy）；
        - 共享步预算耗尽触发的剩余超时不置 ``kernel_wedged``、不降级路由器；
        - ``ArcpyDegradedBlocked`` 不置 ``kernel_wedged``；
        - 同步启用 ``.gis_agent/`` 静态写拦截与前后取证快照回滚保护。
        """
        from ..runtime.router import RouterMode, classify_engine, is_arcpy_exclusive
        from .forensic_guard import (
            detect_static_gis_agent_write,
            freeze_gis_agent_dir,
            snapshot_forensic_files,
            verify_and_restore_forensic_files,
        )

        attempts: list[RepairAttempt] = []
        current_code = code
        current_obs = observation
        seen_fingerprints: set[str] = set()
        started = time.monotonic()

        # 确定首次执行引擎（DAIR-583 P0-2：fast_geo 首发则修复仍沿用 fast_geo）
        init_engine = str(preferred_engine or "").strip().lower()
        if not init_engine and isinstance(observation.data, dict):
            raw_eng = str(observation.data.get("engine") or "").strip().lower()
            if raw_eng in ("fast_geo", "arcpy"):
                init_engine = raw_eng
        if not init_engine and hasattr(self.code_runner, "prefer_fast_geo"):
            try:
                mode_now = getattr(self.code_runner, "mode", RouterMode.NORMAL)
                init_engine, _ = classify_engine(
                    code,
                    mode=mode_now,
                    prefer_fast_geo=bool(getattr(self.code_runner, "prefer_fast_geo", True)),
                )
            except Exception:
                init_engine = ""
        initial_err_type = str((observation.error or {}).get("type") or "")

        for attempt in range(1, self.max_attempts + 1):
            if current_obs.ok:
                return current_obs, current_code, attempts
            if self.max_repair_seconds and time.monotonic() - started > self.max_repair_seconds:
                logger.info("repair stopped: exceeded %.0fs wall clock", self.max_repair_seconds)
                break
            if not self._has_budget(deadline):
                logger.info("repair stopped: execute_code budget exhausted")
                break
            fingerprint = self._fingerprint(current_obs)
            if fingerprint in seen_fingerprints:
                logger.info("repair stopped: repeated identical failure")
                break
            seen_fingerprints.add(fingerprint)

            # 决定本轮修复建议的引擎（若 ArcPy 处于 DEGRADED 且非独占，同样引导使用 fast_geo）
            router_mode = getattr(self.code_runner, "mode", None)
            effective_engine = init_engine
            if router_mode is RouterMode.DEGRADED_FAST_GEO and not is_arcpy_exclusive(current_code):
                effective_engine = "fast_geo"
            if init_engine == "fast_geo" and initial_err_type == "ModuleNotFoundError":
                # FastGeo 解释器确实缺库时才允许切换引擎
                effective_engine = ""

            fix = self._ask_for_fix(
                intent=intent,
                code=current_code,
                observation=current_obs,
                catalog_digest=catalog_digest,
                recipes_digest=recipes_digest,
                history=attempts,
                budget_seconds=self._llm_budget(deadline),
                preferred_engine=effective_engine or None,
            )
            # 问模型也可能吃掉大半预算：拿到修复代码后再看一眼，跑不动就不跑了。
            if not self._has_budget(deadline):
                logger.info("repair stopped: budget exhausted while asking for a fix")
                break
            record = RepairAttempt(
                attempt=attempt,
                error=current_obs.summary,
                code=str(fix.get("code", "") or ""),
                thought=str(fix.get("thought", "") or ""),
            )
            if fix.get("give_up") or not record.code.strip():
                record.observation = {"give_up": True, "reason": fix.get("reason", "")}
                attempts.append(record)
                if on_attempt:
                    on_attempt(record)
                current_obs = Observation(
                    ok=False,
                    summary=f"修复放弃：{fix.get('reason') or '模型未能给出可用修复代码'}",
                    data=current_obs.data,
                    error=current_obs.error,
                    hint=str(fix.get("reason", "")),
                )
                break

            rejected = self._rejected_before_kernel(record.code)
            if rejected is not None:
                # 禁止路径（内核里开 .aprx）在 _execute_code 就拦过一次；修复重跑
                # 走的是 code_runner，绕开了那道门 —— 这里再拦一次，别让“换个写法
                # 再来一遍”把同一个死法重演 4 次。
                record.ok = False
                record.observation = {"error": rejected.error}
                attempts.append(record)
                if on_attempt:
                    on_attempt(record)
                current_obs = rejected
                current_code = record.code
                continue

            # DAIR-583 P0-3：修复重跑同样禁止写/删/改 `.gis_agent/` 取证目录
            tamper_hit = detect_static_gis_agent_write(record.code)
            if tamper_hit:
                err_obj = {"type": "GisAgentTamperBlocked", "message": tamper_hit}
                record.ok = False
                record.observation = {"error": err_obj}
                attempts.append(record)
                if on_attempt:
                    on_attempt(record)
                if recorder is not None:
                    recorder.record(
                        "forensic_tamper_detected",
                        {"source": "repair_static", "detail": tamper_hit, "code_preview": record.code[:400]},
                    )
                current_obs = Observation(
                    ok=False,
                    summary=f"拒绝执行：{tamper_hit}",
                    error=err_obj,
                    hint="严禁修改或删除 .gis_agent/ 取证文件，请修正业务分析代码。",
                )
                current_code = record.code
                break

            # DAIR-583 P0-2：fast_geo 首发且非缺库错误时，禁止修复代码擅自引入 import arcpy 切到无 geopandas 的 ArcPy 解释器
            if effective_engine == "fast_geo" and not is_arcpy_exclusive(record.code):
                target_eng, _ = classify_engine(record.code, mode=RouterMode.NORMAL, prefer_fast_geo=True)
                if target_eng == "arcpy":
                    err_obj = {
                        "type": "EngineMismatchBlocked",
                        "message": (
                            "首次执行在 fast_geo（geopandas/shapely/pyproj）通道，自动修复必须沿用 "
                            "fast_geo 通道，禁止引入 import arcpy（请改用 os.path.exists 检查路径）。"
                        ),
                    }
                    record.ok = False
                    record.observation = {"error": err_obj}
                    attempts.append(record)
                    if on_attempt:
                        on_attempt(record)
                    current_obs = Observation(
                        ok=False,
                        summary=f"拒绝切换引擎：{err_obj['message']}",
                        error=err_obj,
                        hint="删除 import arcpy 和 arcpy.Exists，改用 os.path.exists / pathlib.Path.exists，并在 fast_geo 纯 Python 栈内完成修复。",
                    )
                    current_code = record.code
                    continue

            attempt_timeout = float(timeout)
            budget_capped = False
            if deadline is not None:
                remaining = deadline - time.monotonic()
                if remaining < attempt_timeout:
                    budget_capped = True
                    attempt_timeout = max(0.01, remaining)
            from .provenance_guard import enforce_provenance_append_only, snapshot_provenance_files
            from .tools import diff_created_output_artifacts, extract_outputs, snapshot_output_artifacts

            prov_snapshots = (
                snapshot_provenance_files(Path(workspace) / "output") if workspace else {}
            )
            out_before = snapshot_output_artifacts(workspace) if workspace else {}
            if recorder is not None and hasattr(recorder, "flush"):
                recorder.flush()
            forensic_snap = snapshot_forensic_files(workspace) if workspace else None
            if workspace and gis_agent_frozen:
                freeze_gis_agent_dir(workspace)

            prev_router_mode = getattr(self.code_runner, "_mode", None)
            result = self.code_runner.run(record.code, timeout=attempt_timeout, workspace=workspace)

            if forensic_snap is not None:
                forensic_violations = verify_and_restore_forensic_files(
                    forensic_snap,
                    frozen=gis_agent_frozen,
                    denied_writes=list(getattr(result, "tamper_attempts", None) or []),
                )
                if forensic_violations:
                    if recorder is not None and hasattr(recorder, "reopen_at_end"):
                        recorder.reopen_at_end()
                    if recorder is not None:
                        recorder.record(
                            "forensic_tamper_detected",
                            {
                                "source": "repair_runtime",
                                "frozen": gis_agent_frozen,
                                "violations": forensic_violations[:10],
                                "code_preview": record.code[:400],
                            },
                        )
                    err_obj = {
                        "type": "GisAgentTamperViolation",
                        "message": "修复代码试图修改或删除 .gis_agent/ 取证文件（已拦截回滚）",
                        "violations": forensic_violations,
                    }
                    record.ok = False
                    record.observation = {"stdout": (result.stdout or "")[-2000:], "error": err_obj}
                    attempts.append(record)
                    if on_attempt:
                        on_attempt(record)
                    current_obs = Observation(
                        ok=False,
                        summary="修复代码篡改 .gis_agent/ 取证目录（已自动回滚并留证）",
                        data={"violations": forensic_violations},
                        error=err_obj,
                        hint="严禁写入或修改 .gis_agent/ 下任何取证文件，请仅修正业务代码与 output/ 产物。",
                    )
                    current_code = record.code
                    break

            prov_violations = (
                enforce_provenance_append_only(prov_snapshots, restore_on_violation=True)
                if prov_snapshots
                else []
            )
            if prov_violations:
                first_v = prov_violations[0]
                recipe = str(first_v.get("append_recipe") or "")
                record.ok = False
                record.observation = {
                    "stdout": (result.stdout or "")[-2000:],
                    "error": {
                        "type": "ProvenanceAppendOnlyViolation",
                        "message": str(first_v.get("reason") or "溯源字段禁止整段替换"),
                        "violations": prov_violations,
                        "head": first_v.get("head"),
                        "append_recipe": recipe,
                    },
                }
                attempts.append(record)
                if on_attempt:
                    on_attempt(record)
                current_obs = Observation(
                    ok=False,
                    summary=f"修复代码违反溯源只追加规则（已回滚）：{first_v.get('reason')}",
                    data={"violations": prov_violations},
                    error=record.observation["error"],
                    hint=(
                        "ops 等溯源列表只允许在末尾追加；head 是必须原样保留的前几条，"
                        "照这个写法改：\n" + recipe
                    ),
                )
                current_code = record.code
                break
            record.ok = bool(result.ok)
            record.observation = {
                "stdout": (result.stdout or "")[-2000:],
                "error": result.error,
            }
            attempts.append(record)
            if on_attempt:
                on_attempt(record)

            if result.ok:
                artifacts = extract_outputs(result.result, workspace or ".")
                if workspace:
                    out_after = snapshot_output_artifacts(workspace)
                    disk_created = diff_created_output_artifacts(
                        out_before, out_after, existing=artifacts
                    )
                    if disk_created:
                        artifacts = list(artifacts) + disk_created
                backend_used = str(
                    getattr(self.code_runner, "last_backend", "")
                    or getattr(self.code_runner, "backend", "")
                    or effective_engine
                    or "fast_geo"
                )
                current_obs = Observation(
                    ok=True,
                    summary=f"修复成功（第 {attempt} 次）：{record.thought[:120]}",
                    data={
                        "stdout": (result.stdout or "")[-4000:],
                        "result": result.result,
                        "engine": "arcpy" if "arcpy" in backend_used.lower() else "fast_geo",
                    },
                    artifacts=artifacts,
                    images=result.display_images[:3],
                )
                current_code = record.code
                return current_obs, current_code, attempts

            err = dict(result.error) if isinstance(result.error, dict) else (result.error or {})
            is_degraded_refusal = isinstance(err, dict) and (
                err.get("type") == "ArcpyDegradedBlocked" or bool(err.get("degraded_refusal"))
            )
            raw_wedged = not is_degraded_refusal and bool(
                getattr(result, "kernel_wedged", False)
                or getattr(result, "interrupted", False)
                or (isinstance(err, dict) and bool(err.get("kernel_wedged")))
            )
            raw_timeout = raw_wedged or (
                not is_degraded_refusal
                and isinstance(err, dict)
                and err.get("type") == "TimeoutExpired"
            )
            # DAIR-583 P0-2：共享步预算（首次 + 修复重跑共用 deadline）剩余量耗尽不得置 kernel_wedged
            shared_budget_exhausted = bool(
                raw_timeout
                and budget_capped
                and deadline is not None
                and (
                    attempt_timeout < float(timeout) * 0.85
                    or time.monotonic() >= deadline - 0.5
                )
            )
            if shared_budget_exhausted:
                if (
                    prev_router_mode is RouterMode.NORMAL
                    and getattr(self.code_runner, "_mode", None) is RouterMode.DEGRADED_FAST_GEO
                ):
                    try:
                        self.code_runner._mode = RouterMode.NORMAL
                    except Exception:
                        pass
                if isinstance(err, dict):
                    orig_msg = str(err.get("message") or "")
                    err["type"] = "StepBudgetExhausted"
                    err["message"] = f"本步共享执行预算已耗尽（剩余 {attempt_timeout:.2f}s）：{orig_msg}"
                    err["budget_exhausted"] = True
                    err["kernel_wedged"] = False
                current_obs = Observation(
                    ok=False,
                    summary=(
                        f"本步共享执行预算已耗尽（剩余 {attempt_timeout:.1f}s，非内核挂死）："
                        f"{err.get('message') if isinstance(err, dict) else ''}"
                    ),
                    data={
                        "stdout": (result.stdout or "")[-2000:],
                        "stderr": (result.stderr or "")[-1500:],
                        "budget_exhausted": True,
                        "kernel_wedged": False,
                    },
                    error=err if isinstance(err, dict) else {"type": "StepBudgetExhausted", "budget_exhausted": True, "kernel_wedged": False},
                    hint="本步首次执行与自动修复的共享墙钟预算已用完（并非内核挂死），请拆分步骤或在下一轮直接用轻量方案执行。",
                )
                current_code = record.code
                break

            if is_degraded_refusal:
                if isinstance(err, dict):
                    err["kernel_wedged"] = False
                    err["degraded_refusal"] = True
                current_obs = Observation(
                    ok=False,
                    summary=f"修复后被降级策略拒绝（未计入 kernel_wedged）: [ArcpyDegradedBlocked] {err.get('message') if isinstance(err, dict) else ''}",
                    data={
                        "stdout": (result.stdout or "")[-2000:],
                        "stderr": (result.stderr or "")[-1500:],
                        "degraded_refusal": True,
                        "kernel_wedged": False,
                    },
                    error=err if isinstance(err, dict) else result.error,
                    hint="ArcPy 通道已降级，请改用 geopandas/pyogrio/shapely/rasterio/pyproj（禁止 import arcpy）。",
                )
                current_code = record.code
                break

            wedged = raw_wedged
            if wedged and isinstance(err, dict):
                err["kernel_wedged"] = True
            current_obs = Observation(
                ok=False,
                summary=f"修复后仍失败: [{err.get('type') if isinstance(err, dict) else ''}] {err.get('message') if isinstance(err, dict) else ''}",
                data={
                    "stdout": (result.stdout or "")[-2000:],
                    "stderr": (result.stderr or "")[-1500:],
                    **({"kernel_wedged": True} if wedged else {}),
                },
                error=err if isinstance(err, dict) else result.error,
                hint=current_obs.hint,
            )
            current_code = record.code
            if wedged:
                # DAIR-562 F3：修复 attempt 内触发内核超时/wedge 后严禁继续自动重试，立即跳出。
                logger.warning("repair stopped immediately after kernel wedge on attempt %d", attempt)
                break

        return current_obs, current_code, attempts

    # ------------------------------------------------------------------ prompt
    def _has_budget(self, deadline: float | None) -> bool:
        """截止时刻前还够开一轮吗（``deadline=None`` 表示调用方没给预算）。"""
        if deadline is None:
            return True
        return (deadline - time.monotonic()) > self.min_attempt_seconds

    def _llm_budget(self, deadline: float | None) -> float | None:
        """单次修复的 LLM 预算，再按剩余墙钟封顶（别让问模型吃掉全部预算）。"""
        if deadline is None:
            return self.llm_budget_seconds
        left = max(0.0, deadline - time.monotonic())
        if self.llm_budget_seconds is None:
            return left
        return min(float(self.llm_budget_seconds), left)

    @staticmethod
    def _rejected_before_kernel(code: str) -> Observation | None:
        """静态禁止路径的拒绝观察（与 execute_code 同一套判定）。"""
        from .tools import aprx_open_violation

        return aprx_open_violation(code)

    def _ask_for_fix(
        self,
        *,
        intent: str,
        code: str,
        observation: Observation,
        catalog_digest: str,
        recipes_digest: str,
        history: list[RepairAttempt],
        budget_seconds: float | None = None,
        preferred_engine: str | None = None,
    ) -> dict[str, Any]:
        error = observation.error or {}
        history_text = "\n".join(
            f"- 第{a.attempt}次: {a.thought[:160]} -> {'成功' if a.ok else '仍失败'}" for a in history
        ) or "（无）"
        if preferred_engine == "fast_geo":
            role_line = (
                "你是一名 Python GIS 专家（FastGeoRunner 轻量通道：geopandas/pyogrio/shapely/rasterio/pyproj/pandas）。"
                "下面这段 Python 代码执行失败了，请修正它。\n\n"
            )
            rule3 = (
                "3. 必须沿用当前 FastGeoRunner 纯 Python 通道修复，严禁引入 `import arcpy` 或 `arcpy.Exists`"
                "（请用 `os.path.exists` / `pathlib.Path.exists` 检查输入）；输出路径写到 workspace/output 下。\n"
            )
        else:
            role_line = "你是一名 GIS/ArcPy 专家。下面这段 ArcPy 代码执行失败了，请修正它。\n\n"
            rule3 = "3. 用 arcpy.Exists 检查输入，输出路径写到 workspace/output 下。\n"
        prompt = (
            role_line
            + f"## 任务意图\n{intent}\n\n"
            + f"## 失败代码\n```python\n{code[:8000]}\n```\n\n"
            + f"## 错误\n类型: {error.get('type', '')}\n消息: {error.get('message', '')}\n"
            + f"traceback:\n{(error.get('traceback') or '')[-2500:]}\n\n"
            + f"## 标准输出（尾部）\n{(observation.data or {}).get('stdout', '')[-1500:] if isinstance(observation.data, dict) else ''}\n\n"
            + f"## 数据目录（真实字段名/坐标系，禁止臆造）\n{catalog_digest[:3500]}\n\n"
            + f"## 可参考的已验证配方\n{recipes_digest[:2500]}\n\n"
            + f"## 之前的修复尝试\n{history_text}\n\n"
            + "要求：\n"
            + "1. 只修正错误，不要改变任务的业务目标。\n"
            + "2. 字段名必须来自上面的数据目录；坐标系必须明确。\n"
            + rule3
            + "4. 用 set_result({...}) 返回关键结果与输出路径。\n"
            + "5. 如果确实无法修复，给出 give_up 与原因。\n\n"
            + "只输出一个 JSON 对象：\n"
            + '{"thought": "修正思路", "code": "完整可执行代码", "give_up": false, "reason": ""}'
        )
        response = self.llm_client.chat(
            [
                {"role": "system", "content": "你只输出一个 JSON 对象，不要 markdown 代码块。"},
                {"role": "user", "content": prompt},
            ],
            task_type="code_repair",
            temperature=0.1,
            budget_seconds=budget_seconds,
        )
        payload = extract_json_object(response.content)
        if isinstance(payload, dict):
            return payload

        # Reasoning models may burn the token budget on reasoning_content and
        # return an empty/partial answer. Retry once with a bigger budget, then
        # fall back to extracting a fenced code block.
        if not (response.content or "").strip() or response.finish_reason == "length":
            try:
                retry = self.llm_client.chat(
                    [
                        {"role": "system", "content": "你只输出一个 JSON 对象。直接给结论，不要长篇推理。"},
                        {"role": "user", "content": prompt},
                    ],
                    task_type="code_repair",
                    temperature=0.1,
                    max_tokens=32000,
                    budget_seconds=budget_seconds,
                )
                payload = extract_json_object(retry.content)
                if isinstance(payload, dict):
                    return payload
                response = retry
            except Exception as exc:  # pragma: no cover - defensive
                logger.warning("repair retry failed: %s", exc)

        code = _extract_code_block(response.content or "")
        if code:
            return {"thought": "从回复的代码块中提取", "code": code}
        return {"give_up": True, "reason": f"修复响应无法解析: {response.content[:300]}"}

    @staticmethod
    def _fingerprint(observation: Observation) -> str:
        error = observation.error or {}
        text = f"{error.get('type', '')}|{error.get('message', '')}"
        return " ".join(text.split()).lower()[:300]
