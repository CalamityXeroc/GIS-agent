# -*- coding: utf-8 -*-
"""三车道运行档位契约（DAIR-565 §1.1 / §1.5，DAIR-580 实测修正）。

为什么要单独一层，而不是直接在 ``runner.build_engine`` 里读几个键：

- **口径必须可审计**。A 道（``standard``）是「领先 50%+」结论的唯一合法来源，
  它必须与 ``pi`` / ``codex`` 同算力：``best_of_n=1``、``reasoning_effort=low``、
  不开异构 Critic / 跨引擎。C 道（``high_assurance``）是不计成本档，必须
  ``reasoning_effort="max"``。两条口径一旦混用，基准数字就作废。
- **实测修正**：本网关 ``high`` 相对 ``low`` 只有 1.08×（无放大），``max`` 才是
  2.91×；``medium`` 不在模型声明集合内，会把整份预算烧在思考上并返回空 content。
  所以档位解析必须把 ``medium`` / ``xhigh`` 这类未声明值**改写**成合法值并留证
  （``coerced``），而不是原样透传给网关静默失效。
- ``model_proof`` 写进运行元数据（``state.metadata``），缺它该次 run 不能进结论表。

三档：

===============  ====  ==========  ============  ==================
profile          lane  best_of_n   effort       用途
===============  ====  ==========  ============  ==================
standard         A     1           low           公平对照（主实验）
verified_single  B     1           low           同算力 + 确定性反证
high_assurance   C     2..4        max           能力上限（不计成本）
===============  ====  ==========  ============  ==================
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field, replace
from typing import Any, Mapping

#: 档位 → 汇报车道。A 道是唯一可用于「领先 50%+」结论的车道。
LANE_BY_PROFILE: dict[str, str] = {
    "standard": "A",
    "verified_single": "B",
    "high_assurance": "C",
}

#: 网关实测声明集合（``deepseek-v4.1-flash``：low/high/max）。``medium`` 是坏值。
DECLARED_EFFORTS: frozenset[str] = frozenset({"low", "high", "max"})
#: 未声明/已知坏值 → 按车道改写的目标值。
_COERCED_EFFORT: dict[str, str] = {
    "standard": "low",
    "verified_single": "low",
    "high_assurance": "max",
}

#: C 道每路径必带的 ttc 开关；A/B 道的值在 ``_DEFAULT_PROFILES`` 里写死。
_DEFAULT_PROFILES: dict[str, dict[str, Any]] = {
    "standard": {
        "best_of_n": 1,
        "reasoning_effort": "low",
        "reasoning_effort_by_task": {"agent": "low"},
        "run_deadline_seconds": 1200.0,
        "max_turns": 60,
        "kernel_exec_timeout_seconds": 120.0,
        "llm_max_concurrency": 1,
        "subagent_max_per_run": 3,
        "ttc": {
            "cross_engine": False,
            "hetero_critic": False,
            "refutation": False,
            "redraw_rounds": 1,
            "max_llm_calls_per_task": 30,
            "max_tokens_multiplier": 1.0,
        },
    },
    "verified_single": {
        # B 道 = A 道算力 + 确定性验证器/反证：单路、同 effort，不额外开模型。
        "best_of_n": 1,
        "reasoning_effort": "low",
        "reasoning_effort_by_task": {"agent": "low"},
        "run_deadline_seconds": 1200.0,
        "max_turns": 60,
        "kernel_exec_timeout_seconds": 120.0,
        "llm_max_concurrency": 1,
        "subagent_max_per_run": 3,
        "ttc": {
            "cross_engine": False,
            "hetero_critic": False,
            "refutation": True,
            "redraw_rounds": 1,
            "max_llm_calls_per_task": 30,
            "max_tokens_multiplier": 1.0,
        },
    },
    "high_assurance": {
        "best_of_n": 4,
        "reasoning_effort": "max",
        "reasoning_effort_by_task": {
            "agent": "max",
            "planning": "max",
            "verify": "max",
            "recovery": "max",
            "critic": "max",
        },
        "run_deadline_seconds": 3600.0,
        "max_turns": 120,
        "kernel_exec_timeout_seconds": 120.0,
        "llm_max_concurrency": 4,
        "subagent_max_per_run": 4,
        "ttc": {
            "cross_engine": True,
            "hetero_critic": True,
            "refutation": True,
            "redraw_rounds": 3,
            "max_llm_calls_per_task": 40,
            "max_tokens_multiplier": 8.0,
        },
    },
}


def _as_float(value: Any, default: float) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _as_int(value: Any, default: int) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


@dataclass(frozen=True)
class TTCProfile:
    """一次 run 的算力档位（不可变；升级只发生在 ``ttc.TTCScheduler`` 内部）。"""

    name: str
    lane: str
    best_of_n: int
    reasoning_effort: str
    reasoning_effort_by_task: Mapping[str, str] = field(default_factory=dict)
    run_deadline_seconds: float = 1200.0
    max_turns: int = 60
    kernel_exec_timeout_seconds: float = 120.0
    llm_max_concurrency: int = 1
    subagent_max_per_run: int = 3
    cross_engine: bool = False
    hetero_critic: bool = False
    refutation: bool = False
    redraw_rounds: int = 1
    max_llm_calls_per_task: int = 30
    max_tokens_multiplier: float = 1.0
    #: 档位来源（``env`` / ``config`` / ``default``），进 ``model_proof`` 便于审计。
    source: str = "default"
    #: 被改写的非法配置项（如 ``reasoning_effort: medium → low``），进 ``model_proof``。
    coerced: tuple[str, ...] = ()

    # ---------------------------------------------------------------- 契约
    def engine_overrides(self) -> dict[str, Any]:
        """合并进 ``engine`` 配置段的键（runner 在建 loop/LLM 之前套用）。"""
        return {
            "profile": self.name,
            "max_turns": self.max_turns,
            "run_deadline_seconds": self.run_deadline_seconds,
            "kernel_exec_timeout_seconds": self.kernel_exec_timeout_seconds,
            "llm_max_concurrency": self.llm_max_concurrency,
            "subagent_max_per_run": self.subagent_max_per_run,
            "ttc": {
                "best_of_n": self.best_of_n,
                "cross_engine": self.cross_engine,
                "hetero_critic": self.hetero_critic,
                "refutation": self.refutation,
                "redraw_rounds": self.redraw_rounds,
                "max_llm_calls_per_task": self.max_llm_calls_per_task,
                "max_tokens_multiplier": self.max_tokens_multiplier,
            },
        }

    def model_proof(self) -> dict[str, Any]:
        """写进 ``state.metadata["model_proof"]`` 的运行口径证据。"""
        return {
            "profile": self.name,
            "lane": self.lane,
            "best_of_n": self.best_of_n,
            "best_of_n_effective": self.best_of_n,
            "reasoning_effort": self.reasoning_effort,
            "reasoning_effort_by_task": dict(self.reasoning_effort_by_task),
            "cross_engine": self.cross_engine,
            "hetero_critic": self.hetero_critic,
            "refutation": self.refutation,
            "redraw_rounds": self.redraw_rounds,
            "max_llm_calls_per_task": self.max_llm_calls_per_task,
            "max_tokens_multiplier": self.max_tokens_multiplier,
            "run_deadline_seconds": self.run_deadline_seconds,
            "source": self.source,
            "coerced": list(self.coerced),
        }


def _coerce_effort(name: str, effort: str, coerced: list[str], *, key: str) -> str:
    text = str(effort or "").strip().lower()
    if text in DECLARED_EFFORTS:
        return text
    target = _COERCED_EFFORT[name]
    coerced.append(f"{key}:{text or '<empty>'}→{target}")
    return target


def _force_effort(
    target: str,
    effort: str,
    by_task: dict[str, str],
    coerced: list[str],
) -> tuple[str, dict[str, str]]:
    """车道硬规则：A/B 道锁 ``low``，C 道锁 ``max``（配置写错也按硬规则改写并留证）。"""
    if effort != target:
        coerced.append(f"reasoning_effort:{effort or '<empty>'}→{target}")
        effort = target
    for key, value in list(by_task.items()):
        if value != target:
            coerced.append(f"reasoning_effort_by_task.{key}:{value}→{target}")
            by_task[key] = target
    if not by_task:
        by_task = {"agent": target}
    return effort, by_task


def _build(name: str, raw: Mapping[str, Any], *, source: str) -> TTCProfile:
    """把配置段套上**车道硬规则**。硬规则优先于配置：配错也不能破坏口径。"""
    base = dict(_DEFAULT_PROFILES[name])
    merged = {**base, **{k: v for k, v in raw.items() if v is not None}}
    ttc_raw = dict(base.get("ttc") or {})
    ttc_raw.update({k: v for k, v in (raw.get("ttc") or {}).items() if v is not None})
    coerced: list[str] = []

    effort = _coerce_effort(
        name, str(merged.get("reasoning_effort") or ""), coerced, key="reasoning_effort"
    )
    by_task_raw = merged.get("reasoning_effort_by_task")
    by_task = (
        {str(k).strip().lower(): str(v).strip() for k, v in by_task_raw.items() if str(v).strip()}
        if isinstance(by_task_raw, Mapping)
        else {}
    )
    for key, value in list(by_task.items()):
        by_task[key] = _coerce_effort(name, value, coerced, key=f"reasoning_effort_by_task.{key}")

    best_of_n = max(1, _as_int(merged.get("best_of_n"), base["best_of_n"]))
    cross_engine = bool(ttc_raw.get("cross_engine", base["ttc"]["cross_engine"]))
    hetero_critic = bool(ttc_raw.get("hetero_critic", base["ttc"]["hetero_critic"]))
    refutation = bool(ttc_raw.get("refutation", base["ttc"]["refutation"]))

    if name == "standard":
        # A 道永久关闭 TTC / 异构 Critic / 跨引擎：任何一项打开都会让同算力对照失效。
        if best_of_n != 1:
            coerced.append(f"best_of_n:{best_of_n}→1")
        best_of_n = 1
        cross_engine = hetero_critic = refutation = False
        effort, by_task = _force_effort("low", effort, by_task, coerced)
    elif name == "verified_single":
        # B 道 = A 道算力 + 确定性反证：单路、同 effort，不额外开模型。
        if best_of_n != 1:
            coerced.append(f"best_of_n:{best_of_n}→1")
        best_of_n = 1
        cross_engine = hetero_critic = False
        refutation = True
        effort, by_task = _force_effort("low", effort, by_task, coerced)
    else:  # high_assurance
        # C 道：N 有上界 4（验证器分辨力决定收益，N>4 边际递减）；满血档只认 max。
        clamped = min(4, max(2, best_of_n))
        if clamped != best_of_n:
            coerced.append(f"best_of_n:{best_of_n}→{clamped}")
        best_of_n = clamped
        effort, by_task = _force_effort("max", effort, by_task, coerced)
        cross_engine = hetero_critic = refutation = True

    return TTCProfile(
        name=name,
        lane=LANE_BY_PROFILE[name],
        best_of_n=best_of_n,
        reasoning_effort=effort,
        reasoning_effort_by_task=by_task,
        run_deadline_seconds=_as_float(merged.get("run_deadline_seconds"), base["run_deadline_seconds"]),
        max_turns=max(1, _as_int(merged.get("max_turns"), base["max_turns"])),
        kernel_exec_timeout_seconds=min(
            120.0,
            _as_float(merged.get("kernel_exec_timeout_seconds"), base["kernel_exec_timeout_seconds"]),
        ),
        llm_max_concurrency=max(1, _as_int(merged.get("llm_max_concurrency"), base["llm_max_concurrency"])),
        subagent_max_per_run=max(1, _as_int(merged.get("subagent_max_per_run"), base["subagent_max_per_run"])),
        cross_engine=cross_engine,
        hetero_critic=hetero_critic,
        refutation=refutation,
        redraw_rounds=max(1, _as_int(ttc_raw.get("redraw_rounds"), base["ttc"]["redraw_rounds"])),
        max_llm_calls_per_task=max(
            1, _as_int(ttc_raw.get("max_llm_calls_per_task"), base["ttc"]["max_llm_calls_per_task"])
        ),
        max_tokens_multiplier=max(
            1.0, _as_float(ttc_raw.get("max_tokens_multiplier"), base["ttc"]["max_tokens_multiplier"])
        ),
        source=source,
        coerced=tuple(coerced),
    )


def normalize_profile_name(name: Any) -> str:
    text = str(name or "").strip().lower()
    return text if text in LANE_BY_PROFILE else "standard"


def resolve_profile(
    engine_cfg: Mapping[str, Any] | None,
    *,
    environ: Mapping[str, str] | None = None,
    override_profile: Any = None,
) -> TTCProfile:
    """解析本次 run 的档位。

    优先级：显式 ``override_profile`` > ``GIS_AGENT_PROFILE`` 环境变量 > ``engine.profile`` > ``standard``。
    ``high_assurance`` **绝不**成为默认值（§1.1.2 硬规则）。
    """
    cfg = dict(engine_cfg or {})
    env = os.environ if environ is None else environ
    override_value = str(override_profile or "").strip()
    env_value = str(env.get("GIS_AGENT_PROFILE") or "").strip()
    if override_value:
        source = "override"
        requested = override_value
    elif env_value:
        source = "env"
        requested = env_value
    elif str(cfg.get("profile") or "").strip():
        source = "config"
        requested = str(cfg.get("profile") or "")
    else:
        source = "default"
        requested = "standard"
    name = normalize_profile_name(requested)
    profiles = cfg.get("profiles") if isinstance(cfg.get("profiles"), Mapping) else {}
    raw = profiles.get(name) if isinstance(profiles.get(name), Mapping) else {}
    return _build(name, raw, source=source)


def with_profile(profile: TTCProfile, **changes: Any) -> TTCProfile:
    """测试/调用方按需覆写单个字段（仍不绕过车道硬规则之外的语义）。"""
    return replace(profile, **changes)


def apply_profile(llm_config: Any, profile: TTCProfile) -> None:
    """把档位落到 ``EngineLLMConfig``（思考档位、并发）。"""
    try:
        llm_config.reasoning_effort = profile.reasoning_effort
        llm_config.reasoning_effort_by_task = dict(profile.reasoning_effort_by_task)
        llm_config.max_concurrency = int(profile.llm_max_concurrency)
    except Exception:  # pragma: no cover - 配置对象只读时不该毁掉启动
        pass


def record_model_proof(state: Any, profile: TTCProfile) -> dict[str, Any]:
    """把 ``model_proof`` 写进 ``TaskState.metadata``（run JSON 随之落盘）。"""
    proof = profile.model_proof()
    metadata = getattr(state, "metadata", None)
    if not isinstance(metadata, dict):
        metadata = {}
        setattr(state, "metadata", metadata)
    metadata["model_proof"] = proof
    return proof


__all__ = [
    "DECLARED_EFFORTS",
    "LANE_BY_PROFILE",
    "TTCProfile",
    "apply_profile",
    "normalize_profile_name",
    "record_model_proof",
    "resolve_profile",
    "with_profile",
]
