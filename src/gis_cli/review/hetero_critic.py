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
_PATH_TOKEN = re.compile(r"(?<![\w])(?:[A-Za-z]:[\\/][^\s\"'，。；]+|[\w.\-]+/[^\s\"'，。；]+)")

#: 允许的 Critic 结论。
VERDICTS = ("pass", "fail", "inconclusive")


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


def _extract_json(text: str) -> dict[str, Any] | None:
    """从自由文本里取第一个 JSON 对象（不依赖 engine 层，保持 review 包自洽）。"""
    if not text:
        return None
    for match in _JSON_BLOCK.finditer(text):
        try:
            value = json.loads(match.group(1))
        except Exception:
            continue
        if isinstance(value, dict):
            return value
    stripped = text.strip()
    start = stripped.find("{")
    if start < 0:
        return None
    depth = 0
    for index in range(start, len(stripped)):
        char = stripped[index]
        if char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                try:
                    value = json.loads(stripped[start : index + 1])
                except Exception:
                    return None
                return value if isinstance(value, dict) else None
    return None


def blind_payload(payload: Mapping[str, Any]) -> dict[str, Any]:
    """把作者线索与路径序号替换成稳定别名（同一次复核内可复现）。"""
    text = json.dumps(payload, ensure_ascii=False, default=str)
    tokens = sorted({match.group(0) for match in _PATH_TOKEN.finditer(text)})
    aliases = {token: f"artifact_{chr(ord('A') + index)}" for index, token in enumerate(tokens)}
    for token, alias in aliases.items():
        text = text.replace(token, alias)
    blinded = json.loads(text)
    if isinstance(blinded, dict):
        blinded.pop("author", None)
        blinded.pop("author_id", None)
        blinded.pop("run_id", None)
        blinded["_isolation_note"] = "路径与作者已脱敏；候选路径以 artifact_X 标注"
    return blinded


def _valid_refutation(item: Any, *, min_attempts: int) -> tuple[bool, str]:
    if not isinstance(item, Mapping):
        return False, "not_object"
    for key in ("ref_id", "hypothesis", "counter_hypothesis", "script", "output"):
        if not str(item.get(key) or "").strip():
            return False, f"missing_{key}"
    attempts = item.get("attempts")
    try:
        attempts = int(attempts)
    except (TypeError, ValueError):
        attempts = 1
    if attempts < min_attempts:
        return False, f"attempts_{attempts}<{min_attempts}"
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
    parsed = _extract_json(payload) if isinstance(payload, str) else (dict(payload) if isinstance(payload, Mapping) else None)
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
    }
    if not isinstance(parsed, dict):
        base.update({"ok": None, "verdict": "inconclusive", "accepted": False})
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
            valid, reason = _valid_refutation(item, min_attempts=min_attempts)
            if valid:
                refutations.append(dict(item))
            else:
                rejected.append(f"refutation:{reason}")
    elif require_refutations:
        rejected.append("missing_refutations")

    if ok is None:
        rejected.append("ok_not_boolean")
    if verdict not in VERDICTS:
        rejected.append("verdict_invalid")
        verdict = "inconclusive"

    if verdict == "pass":
        if require_refutations and not refutations:
            rejected.append("pass_without_valid_refutation")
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
    max_tokens: int = 2000
    budget_seconds: float = 180.0
    require_refutations: bool = True

    @property
    def same_family(self) -> bool:
        return same_family(self.solver_model, self.critic_model)

    @property
    def isolation_level(self) -> str:
        return isolation_level_for(self.solver_model, self.critic_model)

    def _messages(self, claim: Mapping[str, Any], facts: Mapping[str, Any], refutations: Sequence[Mapping[str, Any]]) -> list[dict[str, str]]:
        blinded = blind_payload({"claim": dict(claim), "facts": dict(facts), "known_refutations": list(refutations)})
        system = (
            "你是独立反证复核者，看不到主代理的对话与步骤。"
            "先找反例、再谈确认：对每个结论构造可执行的 Python 反证脚本，并附上脚本真实输出。"
            f"至少尝试 {self.min_attempts} 次反证仍失败，才允许 verdict=pass。"
            "只输出一个 JSON 对象，字段：ok(bool|null)、verdict(pass|fail|inconclusive)、"
            "refutations[{ref_id,hypothesis,counter_hypothesis,script,output,verdict(bool),attempts(int)}]、"
            "findings[{code,severity,message}]。"
            "没有脚本或没有真实输出的一律视为 inconclusive；不要输出自然语言解释。"
            "可复用模板：" + json.dumps(template_catalog(), ensure_ascii=False)
        )
        return [
            {"role": "system", "content": system},
            {"role": "user", "content": json.dumps(blinded, ensure_ascii=False, default=str)},
        ]

    def review(
        self,
        claim: Mapping[str, Any],
        facts: Mapping[str, Any],
        *,
        refutations: Sequence[Mapping[str, Any]] | None = None,
        allow_same_model_fallback: bool = True,
    ) -> dict[str, Any]:
        """调用 Critic 并返回校验后的结论；任何失败都不返回 ``pass``。"""
        messages = self._messages(claim, facts, refutations or [])
        requested = self.critic_model
        used_fallback = False
        try:
            response = self._chat(requested, messages)
        except Exception as exc:
            if allow_same_model_fallback and not same_family(self.solver_model, requested):
                used_fallback = True
                requested = self.solver_model
                try:
                    response = self._chat(requested, messages)
                except Exception as exc2:
                    return self._unavailable(f"hetero critic 与回退均失败：{exc2}", requested)
            else:
                return self._unavailable(f"critic 不可用：{exc}", requested)

        actual_model = str(getattr(response, "model", "") or requested)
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
        usage = getattr(response, "usage", None)
        result["usage"] = dict(usage) if isinstance(usage, Mapping) else {}
        if result["model_swapped"]:
            # 网关静默替换：异构声明失效，按实际模型重算隔离级别。
            result["rejected"].append(f"critic_model_swapped:{requested}→{actual_model}")
            if result["verdict"] == "pass":
                result["verdict"] = "inconclusive"
                result["ok"] = None
                result["accepted"] = False
        return result

    def _chat(self, model: str, messages: list[dict[str, str]]) -> Any:
        return self.llm_client.chat(
            messages,
            model=model,
            task_type="critic",
            temperature=0.0,
            max_tokens=self.max_tokens,
            budget_seconds=self.budget_seconds,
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
