# -*- coding: utf-8 -*-
"""异构 Critic：规避同源 self-preference 的**可执行反证**复核（DAIR-565 §2.4/§2.5）。

三条与现有 ``review_result`` 的本质差别：

1. **模型异构**：求解用 ``deepseek-v4.1-flash``（家族 f），Critic 用 ``glm-5.2``
   （家族 e，DAIR-580 实测 1.78s、裸 JSON 可用）。但配置里写对名字不算数——
   以**网关实际返回的 ``model``** 为准，返回被静默替换即降级为 ``same_model_blind``。
2. **输出必须是结构化反证**：每条 ``RefutationTask`` 要带可执行脚本与真实输出，
   只有自然语言点评一律拒收；``ok=None`` / 缺字段 / 解析失败都记
   ``inconclusive``，**永不等于通过**。
3. **脱敏**：``same_model_blind`` 回退时剥掉作者线索、把产物路径重标成
   ``artifact_A/B/C``，并声明 ``isolation_level`` 进报告。
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

from .refutation import template_catalog

#: 模型家族前缀（网关 ``/v1/models`` 的 vendor 字段拉不到时的离线兜底）。
#: 只写实测/公开可确认的家族；未知模型返回 ``unknown:<prefix>``，不冒充异构。
_FAMILY_HINTS: tuple[tuple[str, str], ...] = (
    ("deepseek", "f"),
    ("glm", "e"),
    ("gpt", "a"),
    ("o1", "a"),
    ("o3", "a"),
    ("claude", "anthropic"),
    ("gemini", "google"),
    ("qwen", "qwen"),
    ("llama", "meta"),
    ("mistral", "mistral"),
)

_JSON_BLOCK = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.DOTALL)
# 只在 Python 字符串值上匹配 Windows/POSIX 文件路径：
# - Windows 盘符路径禁止吞掉尾部的引号/反斜杠/定界符；
# - 相对路径首段以字母或下划线开头，避免误伤 380/324/320、1/cell_area_ratio 等数值比值。
_PATH_TOKEN = re.compile(
    r"(?<![\w./\\])(?:"
    r"[A-Za-z]:[\\/]+[^\s\"'，。；,;)\]}<>\\]+(?:[\\/]+[^\s\"'，。；,;)\]}<>\\]+)*"
    r"|"
    r"(?:[A-Za-z_][\w.]*(?:-[\w.]+)*/)+[\w.]+(?:-[\w.]+)*"
    r")"
)
_BLIND_STRIP_KEYS = frozenset({"author", "author_id", "run_id"})

#: 允许的 Critic 结论。
VERDICTS = ("pass", "fail", "inconclusive")


def _artifact_alias(index: int) -> str:
    """稳定的路径别名：前 26 个用 artifact_A..Z，之后用 artifact_27+（不越界产生反斜杠）。"""
    if index < 26:
        return f"artifact_{chr(ord('A') + index)}"
    return f"artifact_{index + 1}"


def _raw_excerpt(text: str, *, limit: int = 600) -> str:
    """保留截断友好的原始响应片段（超长时保留头尾各半，便于定位截断或语法错）。"""
    if not text:
        return ""
    if len(text) <= limit:
        return text
    half = max(40, (limit - 15) // 2)
    return f"{text[:half]} ...[+{len(text) - 2 * half} chars]... {text[-half:]}"


def model_family(model: str) -> str:
    """模型名 → 家族标识（``f`` / ``e`` / …）。未知模型不与他者判同族。"""
    name = str(model or "").strip().lower()
    if not name:
        return "unknown"
    for hint, family in _FAMILY_HINTS:
        if name.startswith(hint) or f"/{hint}" in name or f"-{hint}" in name:
            return family
    return f"unknown:{name.split('-')[0]}"


def same_family(solver_model: str, critic_model: str) -> bool:
    solver, critic = model_family(solver_model), model_family(critic_model)
    return bool(solver and critic and solver == critic)


def isolation_level_for(solver_model: str, critic_model: str) -> str:
    return "same_model_blind" if same_family(solver_model, critic_model) else "hetero_model"


def _extract_json_with_error(text: str) -> tuple[dict[str, Any] | None, str]:
    """从自由文本里取第一个合法 JSON 对象，同时返回失败原因供取证。

    使用 ``json.JSONDecoder.raw_decode`` 而非手写花括号计数，避免 JSON 字符串内的
    Python 字典/f-string 花括号干扰解析。
    """
    if not text or not text.strip():
        return None, "empty_response"
    stripped = text.strip()
    first_err = ""
    try:
        direct = json.loads(stripped)
        if isinstance(direct, dict):
            return direct, ""
        first_err = f"top_level_not_object:{type(direct).__name__}"
    except json.JSONDecodeError as exc:
        first_err = str(exc)

    for match in _JSON_BLOCK.finditer(stripped):
        try:
            value = json.loads(match.group(1))
        except json.JSONDecodeError as exc:
            first_err = first_err or str(exc)
            continue
        if isinstance(value, dict):
            return value, ""

    decoder = json.JSONDecoder()
    pos = stripped.find("{")
    if pos < 0:
        return None, first_err or "no_json_object_found"
    while pos >= 0:
        try:
            value, _end = decoder.raw_decode(stripped, pos)
            if isinstance(value, dict):
                return value, ""
        except json.JSONDecodeError as exc:
            first_err = str(exc)
        pos = stripped.find("{", pos + 1)
    return None, first_err or "json_decode_failed"


def _extract_json(text: str) -> dict[str, Any] | None:
    """从自由文本里取第一个 JSON 对象（不依赖 engine 层，保持 review 包自洽）。"""
    parsed, _err = _extract_json_with_error(text)
    return parsed


def blind_payload(payload: Mapping[str, Any]) -> dict[str, Any]:
    """把作者线索与路径序号替换成稳定别名（同一次复核内可复现）。

    在结构化对象树上逐字符串叶子替换，绝不对序列化后的 JSON 文本做正则替换
    （否则会吃掉 Windows 路径/嵌套脚本里的 ``\\"`` 转义反斜杠，导致 JSON 损坏）。
    """
    normalized = json.loads(json.dumps(payload, ensure_ascii=False, default=str))
    tokens: set[str] = set()

    def _collect(node: Any) -> None:
        if isinstance(node, str):
            for match in _PATH_TOKEN.finditer(node):
                tokens.add(match.group(0))
        elif isinstance(node, dict):
            for key, val in node.items():
                if str(key) in _BLIND_STRIP_KEYS:
                    continue
                _collect(val)
        elif isinstance(node, list):
            for item in node:
                _collect(item)

    _collect(normalized)
    sorted_tokens = sorted(tokens)
    aliases = {token: _artifact_alias(index) for index, token in enumerate(sorted_tokens)}
    # 替换时按长度降序，避免短路径先把长路径的尾部子串替换掉
    replace_order = sorted(aliases.items(), key=lambda item: (-len(item[0]), item[0]))

    def _rewrite(node: Any) -> Any:
        if isinstance(node, str):
            out = node
            for token, alias in replace_order:
                if token in out:
                    out = out.replace(token, alias)
            return out
        if isinstance(node, dict):
            return {
                key: _rewrite(val)
                for key, val in node.items()
                if str(key) not in _BLIND_STRIP_KEYS
            }
        if isinstance(node, list):
            return [_rewrite(item) for item in node]
        return node

    blinded = _rewrite(normalized)
    if isinstance(blinded, dict):
        blinded["_isolation_note"] = "路径与作者已脱敏；候选路径以 artifact_X 标注"
    return blinded


def _valid_refutation(item: Any, *, min_attempts: int = 1) -> tuple[bool, str]:
    if not isinstance(item, Mapping):
        return False, "not_object"
    for key in ("ref_id", "hypothesis", "counter_hypothesis", "script", "output"):
        if not str(item.get(key) or "").strip():
            return False, f"missing_{key}"
    attempts_raw = item.get("attempts")
    if isinstance(attempts_raw, bool):
        return False, "attempts_not_int"
    if attempts_raw is None:
        attempts = 1
    else:
        try:
            attempts = int(attempts_raw)
        except (TypeError, ValueError):
            attempts = 1
    floor = max(1, int(min_attempts))
    if attempts < floor:
        return False, f"attempts_{attempts}<{floor}"
    verdict = item.get("verdict")
    if not isinstance(verdict, bool):
        # 反证记录本身也必须给明确 bool；None = 无法判定，不算「反证失败」。
        return False, "refutation_verdict_not_bool"
    return True, ""


def validate_critic_output(
    payload: Mapping[str, Any] | str | None,
    *,
    solver_model: str,
    critic_model: str,
    min_attempts: int = 3,
    require_refutations: bool = True,
) -> dict[str, Any]:
    """校验 Critic 输出；不合格一律降为 ``inconclusive``（§2.5）。"""
    raw_text = payload if isinstance(payload, str) else ""
    parse_error = ""
    if isinstance(payload, str):
        parsed, parse_error = _extract_json_with_error(payload)
    elif isinstance(payload, Mapping):
        parsed = dict(payload)
    else:
        parsed = None
        parse_error = "payload_none"
    same = same_family(solver_model, critic_model)
    base = {
        "solver_model": solver_model,
        "critic_model": critic_model,
        "same_family": same,
        "isolation_level": isolation_level_for(solver_model, critic_model),
        "refutations": [],
        "findings": [],
        "rejected": [],
        "raw": parsed,
        "raw_length": len(raw_text),
        "raw_excerpt": _raw_excerpt(raw_text) if raw_text else "",
        "parse_error": parse_error,
    }
    if not isinstance(parsed, dict):
        base.update(
            {
                "ok": None,
                "verdict": "inconclusive",
                "accepted": False,
                "error": parse_error or "unparseable critic response",
            }
        )
        base["rejected"].append("unparseable")
        return base

    ok_raw = parsed.get("ok")
    ok = ok_raw if isinstance(ok_raw, bool) else None
    verdict = str(parsed.get("verdict") or "").strip().lower()
    rejected: list[str] = []

    refutations_raw = parsed.get("refutations")
    refutations: list[dict[str, Any]] = []
    if isinstance(refutations_raw, Sequence) and not isinstance(refutations_raw, (str, bytes)):
        for item in refutations_raw:
            # 单条反证只需结构完整且 attempts >= 1；min_attempts 门禁按有效反证累计尝试次数
            # 在 verdict == "pass" 时校验，避免模型输出 3 条独立反证（各 attempts=1）时被逐条拒收。
            valid, reason = _valid_refutation(item, min_attempts=1)
            if valid:
                entry = dict(item)
                raw_attempts = entry.get("attempts")
                try:
                    entry["attempts"] = int(raw_attempts) if raw_attempts is not None else 1
                except (TypeError, ValueError):
                    entry["attempts"] = 1
                refutations.append(entry)
            else:
                rejected.append(f"refutation:{reason}")
    elif require_refutations:
        rejected.append("missing_refutations")

    total_attempts = sum(int(item.get("attempts", 1)) for item in refutations)
    if ok is None:
        rejected.append("ok_not_boolean")
    if verdict not in VERDICTS:
        rejected.append("verdict_invalid")
        verdict = "inconclusive"

    if verdict == "pass":
        if require_refutations and not refutations:
            rejected.append("pass_without_valid_refutation")
        elif require_refutations and total_attempts < min_attempts:
            rejected.append(f"insufficient_refutation_attempts:{total_attempts}<{min_attempts}")
        if ok is not True:
            rejected.append("pass_with_ok_not_true")
        if any(item.get("verdict") is True for item in refutations):
            rejected.append("pass_with_refuted_hypothesis")
        if rejected:
            verdict = "inconclusive"
            ok = None
    elif verdict == "fail" and ok is None:
        # fail 但 ok 缺失：结论本身可用（保守），但标记不可采纳为 pass。
        rejected.append("fail_without_ok")
        ok = False

    accepted = bool(ok is not None and verdict in ("pass", "fail") and not rejected)
    base.update(
        {
            "ok": ok,
            "verdict": verdict,
            "accepted": accepted,
            "total_attempts": total_attempts,
            "refutations": refutations,
            "findings": list(parsed.get("findings") or []) if isinstance(parsed.get("findings"), list) else [],
            "rejected": rejected,
        }
    )
    return base


@dataclass
class HeteroCritic:
    """异构 Critic 调用器（测试可注入任意 ``chat()`` 兼容客户端）。"""

    llm_client: Any
    solver_model: str
    critic_model: str = "glm-5.2"
    min_attempts: int = 3
    max_tokens: int = 24000
    retry_max_tokens: int = 32000
    retry_on_truncation: bool = True
    budget_seconds: float = 240.0
    require_refutations: bool = True

    @property
    def same_family(self) -> bool:
        return same_family(self.solver_model, self.critic_model)

    @property
    def isolation_level(self) -> str:
        return isolation_level_for(self.solver_model, self.critic_model)

    def _messages(
        self,
        claim: Mapping[str, Any],
        facts: Mapping[str, Any],
        refutations: Sequence[Mapping[str, Any]],
        *,
        concise_retry: bool = False,
    ) -> list[dict[str, str]]:
        blinded = blind_payload({"claim": dict(claim), "facts": dict(facts), "known_refutations": list(refutations)})
        system = (
            "你是独立反证复核者，看不到主代理的对话与步骤。"
            "先找反例、再谈确认：对每个结论构造可执行的 Python 反证脚本，并附上脚本真实输出。"
            f"只有累计至少尝试 {self.min_attempts} 次反证仍未推翻结论，才允许 verdict=pass"
            f"（所有有效 refutations 的 attempts 之和必须 >= {self.min_attempts}："
            f"例如输出 {self.min_attempts} 条独立反证且每条 attempts=1，或输出 1 条覆盖 {self.min_attempts} 个反例检查的反证并填 attempts={self.min_attempts}）。"
            "【关键极性约束】refutations[].verdict 表示「原假设是否被推翻」："
            "false = 未被推翻（反证未成立、原假设成立/验证通过），"
            "true = 已被推翻（发现致命反例）。"
            "当顶层 verdict=\"pass\" 且 ok=true 时，每条 refutations[].verdict 必须为 false；"
            "若任一条 refutations[].verdict 为 true，顶层必须给 verdict=\"fail\"（ok=false）而非 \"pass\"。"
            "【输入/产出口径】known_refutations 中 target_scope=\"output\" 的条目核验的是已处理产出产物（如去重后的输出图层），"
            "其 verdict=false / overlap=0 说明产出已正确去重，不代表原始输入无重叠。"
            "直接输出单个裸 JSON 对象（不要用 Markdown ```json 代码块包裹，不要输出自然语言解释），字段："
            "ok(bool|null)、verdict(pass|fail|inconclusive)、"
            "refutations[{ref_id,hypothesis,counter_hypothesis,script,output,verdict(bool:false=未被推翻/通过,true=已被推翻),attempts(int>=1)}]、"
            "findings[{code,severity,message}]。"
            "没有脚本或没有真实输出的一律视为 inconclusive。"
            f"控制思考与输出篇幅：保留 1-{max(3, self.min_attempts)} 条关键反证（若 verdict=pass 务必保证各条 attempts 之和 >= {self.min_attempts}），"
            "每条脚本 <=20 行、output <=200 字，不要长篇推理，确保完整输出单个合法裸 JSON 对象。"
            "可复用模板：" + json.dumps(template_catalog(), ensure_ascii=False)
        )
        if concise_retry:
            system += (
                " 上次响应因长度截断未能输出完整 JSON：本次务必大幅压缩思考过程，"
                f"仅输出 1-2 条最关键反证（每条脚本 <=12 行；若 verdict=pass 必须保证各条 attempts 之和 >= {self.min_attempts}，例如单条 attempts={self.min_attempts}；"
                "牢记 refutations[].verdict 极性：false=未被推翻/通过、true=已被推翻，verdict=\"pass\" 且 ok=true 时每条 refutations[].verdict 必须为 false，否则顶层必须为 verdict=\"fail\"），"
                "直接输出完整可解析的裸 JSON 对象（不要用 Markdown ```json 代码块包裹）。"
            )
        return [
            {"role": "system", "content": system},
            {"role": "user", "content": json.dumps(blinded, ensure_ascii=False, default=str)},
        ]

    def _finalize_response(
        self,
        response: Any,
        *,
        requested: str,
        used_fallback: bool,
        used_max_tokens: int,
    ) -> dict[str, Any]:
        actual_model = str(getattr(response, "model", "") or requested)
        finish_reason = str(getattr(response, "finish_reason", "") or "")
        result = validate_critic_output(
            str(getattr(response, "content", "") or ""),
            solver_model=self.solver_model,
            critic_model=actual_model,
            min_attempts=self.min_attempts,
            require_refutations=self.require_refutations,
        )
        result["requested_critic_model"] = requested
        result["fallback_to_solver"] = used_fallback
        result["model_swapped"] = bool(actual_model and actual_model != requested)
        result["finish_reason"] = finish_reason
        result["effective_max_tokens"] = int(used_max_tokens)
        usage = getattr(response, "usage", None)
        result["usage"] = dict(usage) if isinstance(usage, Mapping) else {}
        if finish_reason == "length" and "unparseable" in result["rejected"]:
            result["rejected"].append("truncated_max_tokens")
            base_err = str(result.get("error") or result.get("parse_error") or "JSON truncated")
            result["error"] = f"响应被 max_tokens={used_max_tokens} 截断（finish_reason=length）：{base_err}"
        if result["model_swapped"]:
            # 网关静默替换：异构声明失效，按实际模型重算隔离级别。
            result["rejected"].append(f"critic_model_swapped:{requested}→{actual_model}")
            if result["verdict"] == "pass":
                result["verdict"] = "inconclusive"
                result["ok"] = None
                result["accepted"] = False
        return result

    def review(
        self,
        claim: Mapping[str, Any],
        facts: Mapping[str, Any],
        *,
        refutations: Sequence[Mapping[str, Any]] | None = None,
        allow_same_model_fallback: bool = True,
    ) -> dict[str, Any]:
        """调用 Critic 并返回校验后的结论；任何失败都不返回 ``pass``。"""
        started = time.monotonic()
        messages = self._messages(claim, facts, refutations or [])
        requested = self.critic_model
        used_fallback = False
        used_max_tokens = int(self.max_tokens)
        try:
            response = self._chat(requested, messages, max_tokens=used_max_tokens)
        except Exception as exc:
            if allow_same_model_fallback and not same_family(self.solver_model, requested):
                used_fallback = True
                requested = self.solver_model
                try:
                    response = self._chat(requested, messages, max_tokens=used_max_tokens)
                except Exception as exc2:
                    return self._unavailable(f"hetero critic 与回退均失败：{exc2}", requested)
            else:
                return self._unavailable(f"critic 不可用：{exc}", requested)

        result = self._finalize_response(
            response,
            requested=requested,
            used_fallback=used_fallback,
            used_max_tokens=used_max_tokens,
        )

        # 推理模型（如 glm-5.2 在 max reasoning_effort 下）可能将首次 max_tokens 耗尽在思考上，
        # 导致 content 为空/半截 JSON 且 finish_reason="length"。在预算允许内最多放大重试 1 次。
        if (
            self.retry_on_truncation
            and "truncated_max_tokens" in result["rejected"]
            and not result["model_swapped"]
        ):
            remaining_s = float(self.budget_seconds) - (time.monotonic() - started)
            if remaining_s >= 15.0 or self.budget_seconds <= 0:
                retry_tokens = max(int(self.retry_max_tokens), used_max_tokens)
                retry_budget = (
                    min(float(self.budget_seconds), max(90.0, remaining_s))
                    if self.budget_seconds > 0
                    else self.budget_seconds
                )
                retry_messages = self._messages(
                    claim, facts, refutations or [], concise_retry=True
                )
                try:
                    retry_resp = self._chat(
                        requested,
                        retry_messages,
                        max_tokens=retry_tokens,
                        budget_seconds=retry_budget,
                    )
                    retry_result = self._finalize_response(
                        retry_resp,
                        requested=requested,
                        used_fallback=used_fallback,
                        used_max_tokens=retry_tokens,
                    )
                    retry_result["truncation_retried"] = True
                    return retry_result
                except Exception:
                    # 重试失败或单响应桩耗尽时保留首次截断取证，不掩盖原始失败原因。
                    pass

        return result

    def _chat(
        self,
        model: str,
        messages: list[dict[str, str]],
        *,
        max_tokens: int | None = None,
        budget_seconds: float | None = None,
    ) -> Any:
        return self.llm_client.chat(
            messages,
            model=model,
            task_type="critic",
            temperature=0.0,
            max_tokens=self.max_tokens if max_tokens is None else int(max_tokens),
            budget_seconds=self.budget_seconds if budget_seconds is None else float(budget_seconds),
        )

    def _unavailable(self, reason: str, critic_model: str) -> dict[str, Any]:
        return {
            "ok": None,
            "verdict": "inconclusive",
            "accepted": False,
            "rejected": ["critic_unavailable"],
            "error": reason,
            "solver_model": self.solver_model,
            "critic_model": critic_model,
            "same_family": same_family(self.solver_model, critic_model),
            "isolation_level": isolation_level_for(self.solver_model, critic_model),
            "refutations": [],
            "findings": [],
            "raw": None,
        }


__all__ = [
    "HeteroCritic",
    "VERDICTS",
    "blind_payload",
    "isolation_level_for",
    "model_family",
    "same_family",
    "validate_critic_output",
]
