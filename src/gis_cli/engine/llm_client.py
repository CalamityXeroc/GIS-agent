# -*- coding: utf-8 -*-
"""Engine LLM client: robust OpenAI-compatible chat with tool calling.

This is the LLM layer for the new agent loop. It intentionally avoids the
legacy BAML/prompt-optimizer stack and focuses on:

- native tool calling (with graceful degradation handled by tool_codec)
- reasoning-model support (``reasoning_content``)
- strict single-flight concurrency (many gateways cap concurrent requests)
- retry with exponential backoff on 429/5xx/timeouts
- model fallback list
"""

from __future__ import annotations

import json
import logging
import os
import random
import re
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)


class LLMError(RuntimeError):
    """Raised when an LLM call fails after all retries.

    ``provider_wide`` 表示失败是**整条链路**的问题（api_base 连不上 / api_key 被拒），
    换候选模型必然重蹈覆辙 —— 调用方据此直接放弃，而不是把 8 次重试 × N 个模型
    全烧完（DAIR-257 实测：坏配置起 run 要 11m32s 才报错）。
    """

    def __init__(
        self,
        message: str,
        *,
        status_code: int | None = None,
        body: str = "",
        provider_wide: bool = False,
    ):
        super().__init__(message)
        self.status_code = status_code
        self.body = body
        self.provider_wide = provider_wide


class LLMTimeoutError(LLMError):
    """单次请求超过墙钟上限（上游卡死，流式看门狗也打断不了）。

    DAIR-593 实测：一次 agent 调用挂死 22 分钟，期间 trace 零事件，直到外层
    ``timeout 1800`` 硬杀。仅靠「到点关流」不可靠——SDK 的 SSE 解析器在收心跳
    注释行时不会把控制权交回 chunk 循环，跨线程 ``stream.close()`` 也不保证能
    唤醒阻塞中的 socket 读。所以由调用方用线程 join 硬性放弃本次调用，让引擎
    至少落一条 ``llm_timeout`` 事件并按失败重试。
    """

    def __init__(
        self,
        message: str,
        *,
        timeout_seconds: float = 0.0,
        model: str = "",
        provider_wide: bool = False,
    ) -> None:
        super().__init__(message, status_code=None, provider_wide=provider_wide)
        self.timeout_seconds = float(timeout_seconds or 0.0)
        self.model = str(model or "")


def _call_with_hard_deadline(fn: Any, timeout: float, *, model: str = "") -> Any:
    """在守护线程里跑一次阻塞请求；到点仍未返回就抛 ``LLMTimeoutError``。

    放弃的 worker 是 daemon 线程，不阻塞进程退出；信号量由调用方（主线程）持有，
    所以被放弃的调用不会卡死后续请求。
    """
    box: dict[str, Any] = {}

    def _target() -> None:
        try:
            box["value"] = fn()
        except BaseException as exc:  # noqa: BLE001 - 原样转抛给主线程
            box["error"] = exc

    worker = threading.Thread(target=_target, name="llm-call", daemon=True)
    worker.start()
    worker.join(max(0.05, float(timeout)))
    if worker.is_alive():
        raise LLMTimeoutError(
            f"LLM 请求超过 {float(timeout):.0f}s 未返回（上游疑似卡死），已放弃本次调用",
            timeout_seconds=float(timeout),
            model=model,
        )
    if "error" in box:
        raise box["error"]
    return box.get("value")


@dataclass
class ToolCall:
    """A normalized tool call emitted by the model."""

    id: str
    name: str
    arguments: dict[str, Any] = field(default_factory=dict)
    raw_arguments: str = ""
    parse_error: str = ""


@dataclass
class LLMResponse:
    """Normalized chat completion response."""

    content: str = ""
    reasoning: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    finish_reason: str = "stop"
    usage: dict[str, int] = field(default_factory=dict)
    model: str = ""
    raw: dict[str, Any] = field(default_factory=dict)

    @property
    def total_tokens(self) -> int:
        return int(self.usage.get("total_tokens", 0) or 0)


#: 能识图的模型家族（名字片段匹配，小写）。
#: **默认不附图**：上游对“看不见图”的模型通常不报错（实测 glm-5.3-flash 会静默收下
#: 图片），于是每张图都白烧 token，模型还要花一轮解释“我看不到图”。只认名单内的。
#: 这是**兜底**（网关元数据拉不到时才用），所以只写实测确认过的家族。
_VISION_MODEL_HINTS = (
    "gpt-4o", "gpt-4.1", "gpt-5", "claude-3", "claude-4", "claude-sonnet", "claude-opus",
    "gemini", "qwen-vl", "qwen2-vl", "qwen2.5-vl", "glm-4v", "glm-4.5v", "glm-5",
    "glm-5.3-flashx", "internvl", "llava", "pixtral", "minicpm-v",
)

#: 命中上面的家族名、但**实测看不见图**的型号。
#: ``glm-5.3-flash``（vision=false）与 ``glm-5.3-flashx``（vision=true）只差一个
#: 字母，所以这里按「片段右侧不再接字母数字」匹配（见 ``_hint_matches``），
#: 否则 ``glm-5.3-flash`` 会把 ``glm-5.3-flashx`` 的排除规则也吃掉。
_NON_VISION_MODEL_HINTS = ("glm-5.3-flash",)

#: ``/v1/models`` 的元数据缓存：``{api_base: {model_id: supports_vision}}``。
#: 每个 api_base 只拉一次；拉不到就记 ``{}``（静默回退名字名单，不再反复撞墙）。
_VISION_METADATA_CACHE: dict[str, dict[str, bool]] = {}
#: 拉元数据的超时（秒）。网关坏掉时不能把首轮拖住。
_VISION_METADATA_TIMEOUT = 5.0


def _hint_matches(name: str, hint: str) -> bool:
    """名字片段匹配，但要求命中处右侧不再接字母数字。

    没有这条边界，``_NON_VISION_MODEL_HINTS`` 的 ``glm-5.3-flash`` 会在
    ``glm-5.3-flashx`` 上命中（反之亦然），有视觉的型号被误判成看不见图。
    """
    start = 0
    while True:
        idx = name.find(hint, start)
        if idx < 0:
            return False
        end = idx + len(hint)
        if end >= len(name) or not name[end].isalnum():
            return True
        start = idx + 1


def _entry_supports_vision(entry: dict) -> bool | None:
    """单条 ``/v1/models`` 记录 → 能否识图；没有可判字段时返回 ``None``。"""
    for key in ("supports_vision", "supports_images", "vision"):
        value = entry.get(key)
        if isinstance(value, bool):
            return value
    capabilities = entry.get("capabilities")
    if isinstance(capabilities, dict) and isinstance(capabilities.get("vision"), bool):
        return capabilities["vision"]
    architecture = entry.get("architecture")
    modalities = architecture.get("input_modalities") if isinstance(architecture, dict) else None
    if not isinstance(modalities, list):
        modalities = entry.get("input_modalities")
    if isinstance(modalities, list):
        return "image" in {str(item).strip().lower() for item in modalities}
    return None


def _fetch_vision_metadata(api_base: str, api_key: str) -> dict[str, bool]:
    """从 ``{api_base}/models`` 拉「模型 → 能否识图」；任何失败都返回空 dict。"""
    import urllib.request

    url = api_base.rstrip("/") + "/models"
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    try:
        request = urllib.request.Request(url, headers=headers)
        with urllib.request.urlopen(request, timeout=_VISION_METADATA_TIMEOUT) as response:
            payload = json.loads(response.read().decode("utf-8", "replace"))
    except Exception as exc:  # 网关不可达 / 未配置 / 返回不是 JSON —— 一律静默回退
        logger.debug("vision metadata unavailable (%s): %s", url, exc)
        return {}
    entries = payload.get("data") if isinstance(payload, dict) else None
    if not isinstance(entries, list):
        return {}
    out: dict[str, bool] = {}
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        model_id = str(entry.get("id") or "").strip()
        if not model_id:
            continue
        declared = _entry_supports_vision(entry)
        if declared is not None:
            out[model_id] = declared
    return out


def vision_metadata(api_base: str, api_key: str = "") -> dict[str, bool]:
    """该网关声明的「模型 → 能否识图」；按 api_base 缓存一次，失败即记空。"""
    key = str(api_base or "").strip().rstrip("/")
    if not key:
        return {}
    if key not in _VISION_METADATA_CACHE:
        _VISION_METADATA_CACHE[key] = _fetch_vision_metadata(key, api_key)
    return _VISION_METADATA_CACHE[key]


def reset_vision_metadata_cache() -> None:
    """清空元数据缓存（测试用；网关恢复后想重试也调它）。"""
    _VISION_METADATA_CACHE.clear()


def model_supports_vision(model: str, *, api_base: str = "", api_key: str = "") -> bool:
    """模型能不能识图。

    优先用网关 ``/v1/models`` 的元数据（``supports_vision`` /
    ``architecture.input_modalities``）——写死的名字名单永远追不上网关上新；
    拿不到（未配置 / 不可达 / 不认识这个 id）再回退名字名单。**任何失败都不抛错**。
    """
    name = str(model or "").strip()
    if not name:
        return False
    if api_base:
        declared = vision_metadata(api_base, api_key).get(name)
        if declared is not None:
            return declared
    lowered = name.lower()
    if any(_hint_matches(lowered, hint) for hint in _NON_VISION_MODEL_HINTS):
        return False
    return any(_hint_matches(lowered, hint) for hint in _VISION_MODEL_HINTS)


def _parse_vision_mode(data: dict, engine: dict) -> str:
    """``auto`` | ``on`` | ``off``；兼容旧的布尔 ``vision``。"""
    raw = str(engine.get("vision_mode", data.get("vision_mode", "")) or "").strip().lower()
    if raw in {"auto", "on", "off"}:
        return raw
    return "on" if bool(data.get("vision", engine.get("vision", False))) else "auto"


@dataclass
class EngineLLMConfig:
    """Configuration for the engine LLM client."""

    model: str = ""
    api_key: str = ""
    api_base: str = ""
    #: 供应商标识（``llm_config.json`` 的 ``provider`` 字段）。
    #: ``anthropic`` 走 Messages API 适配层，其余一律按 OpenAI 兼容协议。
    provider: str = ""
    temperature: float = 0.2
    max_tokens: int = 16000
    timeout: float = 900.0
    # 单模型整轮（含重试）的绝对时间上限；网关拉锯时不再无限缠绵。
    total_timeout: float = 420.0
    fallback_models: list[str] = field(default_factory=list)
    # 熔断：同一模型连续失败（超时/连不上）达到阈值后冷却一段时间，先走备用模型。
    # 冷却时长按“连续冷却次数”指数升级（300→600→1200…上限 cooldown_max_seconds）：
    # 实测网关坏掉的主模型会反复“冷却到期→重试→再挂 420s”，不带升级的话每轮白烧 7~14 分钟。
    model_failure_threshold: int = 2
    model_cooldown_seconds: float = 300.0
    model_cooldown_max_seconds: float = 3600.0
    # 已经被冷却过的模型再次被尝试时，用更短的预算——网关卡死时每次尝试要烧满
    # total_timeout（实测 420s），反复重试会把整个任务预算吃光。
    reduced_timeout_seconds: float = 120.0
    # 多模态：模型能识图时，把产出图（地图/统计图）附进对话，让它自己看一眼核对；
    # 也可用于图面质检（中文是否变方框、图例是否被裁掉）。
    vision: bool = False
    #: 识图开关：auto（按模型能力，默认）/ on（强制附）/ off（强制不附）
    vision_mode: str = "auto"
    routing_rules: dict[str, list[str]] = field(default_factory=dict)
    max_concurrency: int = 1
    retry_count: int = 6
    backoff_seconds: float = 8.0
    max_backoff_seconds: float = 90.0
    # 抗网关抖动：部分网关的负载均衡会把长连接踩到坏后端，表现为成串 504；
    # 关掉 keep-alive 让每次请求重新建连（默认 True，保持原行为）。
    http_keepalive: bool = True
    # 思考档位（reasoning_effort）。实测部分推理模型默认**不返回** reasoning_content，
    # 必须显式传该字段才有思考内容；空串 = 不传（兼容不支持它的网关）。
    reasoning_effort: str = ""
    #: 按任务类型覆盖思考档位，如 ``{"agent": "low", "planning": "medium"}``。
    #: 实测（deepseek-v4.1-flash-intl）交互轮换 low：首字 5.11s→2.37s、
    #: 总耗时 8.72s→5.80s，而输出质量相当；规划/验收这类“想清楚更重要”的
    #: 环节保持默认档位。空字典 = 全部用 reasoning_effort。
    reasoning_effort_by_task: dict[str, str] = field(default_factory=dict)
    # 流式输出：模型边生成边把正文/思考推给界面（用户不必盯着空屏等整段跑完）。
    # 组装后的返回值与非流式完全一致，调用方无感；网关不支持时自动降级。
    stream: bool = True
    #: 单次流式请求的最短预算。太短的预算会被上游的慢启动误判成卡死，
    #: 所以即使外层只剩几秒也至少给这么久（测试里可调小以免拖慢 CI）。
    min_stream_budget_seconds: float = 30.0

    @property
    def effective_vision(self) -> bool:
        """真正要不要附图：``auto`` 时按模型能力判断，别指望上游会报错提醒。

        ``auto`` 优先问网关 ``/v1/models``（结果按 api_base 缓存），拉不到才按
        模型名兜底——``deepseek-v4.1-flash`` / ``glm-5.3-flashx`` 这类不在名单里
        但确实有视觉的型号，只靠名字会判成看不见图。
        """
        if self.vision_mode == "off":
            return False
        if self.vision_mode == "on":
            return True
        return model_supports_vision(self.model, api_base=self.api_base, api_key=self.api_key)

    @classmethod
    def from_file(cls, path: str | Path) -> "EngineLLMConfig":
        data: dict[str, Any] = {}
        p = Path(path)
        if p.exists():
            with open(p, "r", encoding="utf-8") as fh:
                data = json.load(fh)
        engine = data.get("engine", {}) if isinstance(data.get("engine"), dict) else {}
        return cls(
            model=str(data.get("model", cls.model)),
            api_key=str(data.get("api_key", "") or ""),
            api_base=str(data.get("api_base", "") or ""),
            provider=str(data.get("provider", "") or "").strip().lower(),
            temperature=float(data.get("temperature", cls.temperature)),
            max_tokens=int(data.get("max_tokens", cls.max_tokens)),
            timeout=float(data.get("timeout", cls.timeout)),
            total_timeout=float(engine.get("request_total_timeout_seconds", data.get("total_timeout", 420.0))),
            vision=bool(data.get("vision", engine.get("vision", False))),
            vision_mode=_parse_vision_mode(data, engine),
            reasoning_effort=str(
                engine.get("reasoning_effort", data.get("reasoning_effort", "")) or ""
            ).strip(),
            reasoning_effort_by_task={
                str(k).strip().lower(): str(v).strip()
                for k, v in (engine.get("reasoning_effort_by_task", {}) or {}).items()
                if str(v).strip()
            },
            stream=bool(engine.get("stream", data.get("stream", True))),
            http_keepalive=bool(data.get("http_keepalive", engine.get("http_keepalive", True))),
            fallback_models=[str(m) for m in data.get("fallback_models", []) if str(m).strip()],
            model_failure_threshold=int(engine.get("model_failure_threshold", data.get("model_failure_threshold", 2))),
            model_cooldown_seconds=float(engine.get("model_cooldown_seconds", data.get("model_cooldown_seconds", 300.0))),
            routing_rules={
                str(k).lower(): [str(v) for v in vals]
                for k, vals in (data.get("routing_rules") or {}).items()
                if isinstance(vals, list)
            },
            max_concurrency=max(1, int(engine.get("llm_max_concurrency", 1))),
            retry_count=max(1, int(engine.get("request_retry", data.get("retry_count", 6)))),
            backoff_seconds=float(engine.get("request_backoff_seconds", 8.0)),
            max_backoff_seconds=float(engine.get("request_max_backoff_seconds", 90.0)),
        )

    def effort_for(self, task_type: str | None = None) -> str:
        """该任务类型的思考档位（按任务覆盖优先，否则用全局值）。"""
        key = (task_type or "").strip().lower()
        if key:
            override = self.reasoning_effort_by_task.get(key)
            if override:
                return override
        return (self.reasoning_effort or "").strip()

    def models_for(self, task_type: str | None = None, explicit: str | None = None) -> list[str]:
        """Return ordered candidate models for a task type."""
        candidates: list[str] = []

        def _add(name: str | None) -> None:
            name = (name or "").strip()
            if name and name not in candidates:
                candidates.append(name)

        _add(explicit)
        key = (task_type or "").strip().lower()
        if key:
            for model in self.routing_rules.get(key, []):
                _add(model)
        _add(self.model)
        for model in self.fallback_models:
            _add(model)
        return candidates


_RETRYABLE_STATUS = {408, 409, 425, 429, 500, 502, 503, 504}

#: 鉴权类状态：同一个 api_key / api_base 对所有候选模型都一样，换模型没有意义。
_AUTH_STATUS = {401, 403}

#: 网关级 5xx（502/503/504）单模型尝试上限。
#: 配置里 ``request_retry`` 常是 8，坏网关时 8 次指数退避会把一次 run 拖到十几分钟；
#: 但只试 2 次也太敏感（一次 10s 量级的抖动就判死），取 3 次（退避 3s、6s）。
_GATEWAY_MAX_ATTEMPTS = 3

#: 5xx 抖动窗口（秒）：首次 5xx 之后至少还试这么久，才把整个网关判死。
#: 候选模型多时就是这个窗口的上限；候选全试完（单模型配置也包含）也提前给结论。
_GATEWAY_WINDOW_SECONDS = 20.0


class _StreamUnsupported(RuntimeError):
    """上游不真的支持流式（忽略 stream 参数或直接报错）——内部的回退信号。"""

    def __init__(self, message: str, *, status: int | None = None):
        super().__init__(message)
        self.status = status


def _usage_dict(raw_usage: Any) -> dict[str, int]:
    """把 SDK 的 usage 对象转成 dict（多取前缀缓存字段，供缓存命中率统计）。"""
    out: dict[str, int] = {}
    for key in ("prompt_tokens", "completion_tokens", "total_tokens"):
        try:
            out[key] = int(getattr(raw_usage, key, 0) or 0)
        except Exception:
            out[key] = 0
    for key in ("prompt_cache_hit_tokens", "prompt_cache_miss_tokens", "cached_tokens"):
        value = getattr(raw_usage, key, None)
        if value is not None:
            try:
                out[key] = int(value)
            except Exception:
                pass
    return out


def _looks_like_complete_response(obj: Any) -> bool:
    """判断上游给的是"完整响应"而不是 chunk 迭代器。

    为什么要显式判：SDK 的响应对象是 pydantic 模型（带 ``__iter__``），
    拿它去 ``for`` 会迭代出字段元组，看起来"有值"但绝不是 chunk；
    以前这种误判会静默地组出一个空回答。
    """
    if obj is None:
        return False
    # 迭代器/生成器就是我们要的流
    if hasattr(obj, "__next__"):
        return False
    # 已解析的完整响应：有 choices 且首个 choice 带 message（而非 delta）
    choices = getattr(obj, "choices", None)
    if choices:
        first = choices[0]
        if hasattr(first, "message"):
            return True
        if hasattr(first, "delta"):
            return False
    # 没法判断时：能当迭代用就当流
    return not hasattr(obj, "__iter__")


def _emit_delta(on_delta: Any, kind: str, text: str) -> None:
    """回调界面（异常一律吞掉：渲染绝不能把模型调用搞挂）。"""
    if on_delta is None:
        return
    try:
        on_delta(kind, text)
    except Exception:  # pragma: no cover - 渲染层问题不影响请求
        pass


def _timing_suffix(response: Any) -> str:
    """日志后缀：token 用量、是否流式、首字之前的等待看不见就写总量。"""
    try:
        usage = getattr(response, "usage", None) or {}
        if not isinstance(usage, dict):
            usage = {}
        raw = getattr(response, "raw", None) or {}
        bits = [f"in={usage.get('prompt_tokens', 0)}", f"out={usage.get('completion_tokens', 0)}"]
        cached = usage.get("prompt_cache_hit_tokens") or usage.get("cached_tokens") or 0
        if cached:
            bits.append(f"cached={cached}")
        if isinstance(raw, dict) and raw.get("streamed"):
            bits.append(f"chars={raw.get('emitted_chars', 0)}")
        return "  " + " ".join(bits)
    except Exception:  # pragma: no cover
        return ""


class EngineLLMClient:
    """Single-flight, retrying chat client with tool-calling support."""

    def __init__(self, config: EngineLLMConfig):
        self.config = config
        self._client: Any = None
        self._lock = threading.Lock()
        self._semaphore = threading.BoundedSemaphore(max(1, config.max_concurrency))
        self._consecutive_429 = 0
        #: 用量统计：``{model: {calls, prompt_tokens, completion_tokens,
        #: cached_tokens, failures}}``。
        #:
        #: 为什么要聚合：以前只在日志后缀里写 ``cached=N``，跑完就没了 ——
        #: 无法回答“这个任务花了多少 token / 前缀缓存命中率多少 / 哪个模型
        #: 在烧钱”。聚合后由 loop 在 ``run_end`` 写进 trace，
        #: ``scripts/latency_report.py --cost`` 可汇总。
        self.usage_totals: dict[str, dict[str, int]] = {}
        #: 上游拒过图（400）后置位：调用方据此不再附图，省下每轮的无效请求
        self.vision_rejected = False
        #: 上游不吃流式（代理忽略 stream 或直接报错）后置位：后续一律走非流式
        self._stream_unsupported = False
        self._failures: dict[str, int] = {}
        self._cooldown_until: dict[str, float] = {}
        self._cooldown_strikes: dict[str, int] = {}
        #: Anthropic 适配器（懒加载；只有 provider=anthropic 时才会被用到）
        self._anthropic_adapter: Any = None

    # ------------------------------------------------------------------ setup
    @property
    def client(self) -> Any:
        if self._client is None:
            try:
                from openai import OpenAI
            except ImportError as exc:  # pragma: no cover - dependency guard
                raise LLMError("openai package is required for EngineLLMClient") from exc
            kwargs: dict[str, Any] = {}
            if not bool(getattr(self.config, "http_keepalive", True)):
                # 抗网关抖动：禁用长连接复用，避免连接池粘在被 LB 判死的后端上
                try:
                    import httpx

                    kwargs["http_client"] = httpx.Client(
                        timeout=self.config.timeout,
                        limits=httpx.Limits(max_keepalive_connections=0, keepalive_expiry=0.0),
                    )
                except Exception:
                    pass
            self._client = OpenAI(
                api_key=self.config.api_key,
                base_url=self.config.api_base or None,
                timeout=self.config.timeout,
                max_retries=0,  # we own retries
                **kwargs,
            )
        return self._client

    # ------------------------------------------------------------------- chat
    def chat(
        self,
        messages: list[dict[str, Any]],
        *,
        tools: list[dict[str, Any]] | None = None,
        tool_choice: str | dict[str, Any] | None = None,
        task_type: str | None = None,
        model: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        response_format: dict[str, Any] | None = None,
        on_delta: Any = None,
        budget_seconds: float | None = None,
    ) -> LLMResponse:
        """Send a chat completion, retrying transient failures.

        ``budget_seconds`` 只给这一次调用封顶（含重试与退避）。自动修复这类
        “能修就快、修不了就算了”的场景需要它：默认 420s 预算叠上 8 次退避，
        一次修复能吃掉 16 分钟（实测 14 届任务四a：第 7 轮卡了 950s），
        而修复失败本来就会退回主循环让模型看错误，不值得等这么久。

        ``on_delta(kind, text)`` 在流式模式下被逐块调用（``kind`` 为
        ``"content"``/``"reasoning"``），供界面边生成边显示；不传则静默累积。
        **返回值与非流式逐字段一致**，调用方无需关心是否流式。

        Raises ``LLMError`` when every candidate model has been exhausted.
        """
        candidates = self.config.models_for(task_type=task_type, explicit=model)
        if not candidates:
            raise LLMError(
                "未配置模型：请在 config/llm_config.json 中填写 model（可同时配置 fallback_models）"
            )
        candidates = self._order_by_health(candidates)

        overall_deadline = (
            time.monotonic() + float(budget_seconds)
            if budget_seconds and budget_seconds > 0
            else time.monotonic() + float(self.config.total_timeout)
        )
        last_error: Exception | None = None
        gateway_failures = 0
        gateway_since: float | None = None
        gateway_down = False
        stopped_early = False
        attempted = False
        for candidate in candidates:
            call_budget = overall_deadline - time.monotonic()
            # 第一个候选必须真的试一次：总预算本来就很小时（如 total_timeout=0.4s），
            # 在这里提前 break 会得到 "Last error: None" 的空失败。
            if attempted and call_budget <= 0.5:
                stopped_early = True
                break
            attempted = True
            try:
                response = self._chat_once(
                    messages,
                    model=candidate,
                    tools=tools,
                    tool_choice=tool_choice,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    response_format=response_format,
                    on_delta=on_delta,
                    task_type=task_type,
                    budget_seconds=call_budget,
                )
                self._record_success(candidate)
                self._record_usage(candidate, response)
                return response
            except LLMError as exc:
                last_error = exc
                self._record_failure(candidate, exc)
                logger.warning("model %s failed: %s", candidate, exc)
                if exc.provider_wide:
                    # 地址连不上 / 鉴权失败：候选模型共用同一个 base_url + key，
                    # 继续换模型只是把同一份等待重复 N 遍。
                    stopped_early = True
                    break
                if exc.status_code is not None and 500 <= exc.status_code < 600:
                    gateway_failures += 1
                    gateway_since = gateway_since or time.monotonic()
                    # 网关抖动窗口：5xx（尤其反代 502/504）成串出现，刚试一个模型就判死
                    # 会把 10~20s 的抖动升级成整个 run 的 llm_unavailable。
                    if time.monotonic() - gateway_since >= _GATEWAY_WINDOW_SECONDS:
                        gateway_down = True
                        stopped_early = True
                        logger.warning(
                            "网关持续 %s 已超过 %.0fs，停止试其他模型",
                            exc.status_code,
                            _GATEWAY_WINDOW_SECONDS,
                        )
                        break
                continue
        if not stopped_early and candidates and gateway_failures >= len(candidates):
            # 每个候选都撞上 5xx：不是某个模型坏了，是整条链路（单模型配置也算）。
            gateway_down = True
        if isinstance(last_error, LLMTimeoutError):
            # 保留超时类型：引擎据此落 llm_timeout 事件并重试，而不是当链路故障收尾。
            raise LLMTimeoutError(
                f"All models timed out. Last error: {last_error}",
                timeout_seconds=last_error.timeout_seconds,
                model=last_error.model,
                provider_wide=False,
            )
        raise LLMError(
            f"All models failed. Last error: {last_error}",
            status_code=_status_code(last_error),
            body=_error_body(last_error),
            # 网关整体 5xx 或链路级错误才值得让上层首轮收尾；
            # 单模型超时/协议错仍应该换候选模型。
            provider_wide=gateway_down or bool(getattr(last_error, "provider_wide", False)),
        )

    # -------------------------------------------------------------- 模型熔断
    def _order_by_health(self, candidates: list[str]) -> list[str]:
        """把处于冷却期的模型排到最后（没别的选择时仍会尝试）。"""
        now = time.monotonic()

        def cooling(candidate: str) -> bool:
            until = self._cooldown_until.get(candidate, 0.0)
            if until and until <= now:
                self._cooldown_until.pop(candidate, None)
                self._failures.pop(candidate, None)
                return False
            return until > now

        healthy = [c for c in candidates if not cooling(c)]
        cooling_models = [c for c in candidates if cooling(c)]
        if cooling_models:
            logger.warning("模型冷却中，先试其他模型: %s", ", ".join(cooling_models))
        return healthy + cooling_models

    def _record_success(self, model: str) -> None:
        self._failures.pop(model, None)
        self._cooldown_until.pop(model, None)
        self._cooldown_strikes.pop(model, None)

    # -------------------------------------------------------------- 用量统计
    def _record_usage(self, model: str, response: Any) -> None:
        """把一次成功调用的 token 用量累加到 ``usage_totals``。"""
        usage = getattr(response, "usage", None)
        if not isinstance(usage, dict):
            usage = {}
        prompt = int(usage.get("prompt_tokens", 0) or 0)
        completion = int(usage.get("completion_tokens", 0) or 0)
        cached = int(
            usage.get("prompt_cache_hit_tokens") or usage.get("cached_tokens") or 0
        )
        with self._lock:
            slot = self.usage_totals.setdefault(
                model,
                {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0, "cached_tokens": 0},
            )
            slot["calls"] += 1
            slot["prompt_tokens"] += prompt
            slot["completion_tokens"] += completion
            slot["cached_tokens"] += cached

    def usage_summary(self) -> dict[str, Any]:
        """汇总用量（含缓存命中率）。无数据时返回空结构。

        命中率 = 命中缓存的 prompt token / 全部 prompt token。
        它直接对应钱：命中的部分通常按更低的价计费，命中率跌下来就说明
        提示词前缀在变（系统提示、数据目录摘要、日志摘要被改动）。
        """
        with self._lock:
            totals = {name: dict(values) for name, values in self.usage_totals.items()}
        prompt_all = sum(item["prompt_tokens"] for item in totals.values())
        cached_all = sum(item["cached_tokens"] for item in totals.values())
        return {
            "by_model": totals,
            "prompt_tokens": prompt_all,
            "completion_tokens": sum(i["completion_tokens"] for i in totals.values()),
            "cached_tokens": cached_all,
            "calls": sum(i["calls"] for i in totals.values()),
            "cache_hit_rate": (cached_all / prompt_all) if prompt_all else 0.0,
        }

    def _record_failure(self, model: str, exc: Exception) -> None:
        """连续超时/连接失败达阈值后冷却该模型（网关卡死时不再白等）。

        冷却时长指数升级：同一模型反复“冷却到期又失败”时，下一次冷却翻倍，
        避免整个 run 反复在坏模型上白烧 420s/次。
        """
        if getattr(exc, "status_code", None) not in (None, 429):
            return
        self._failures[model] = self._failures.get(model, 0) + 1
        if self._failures[model] < max(1, self.config.model_failure_threshold):
            return
        strikes = self._cooldown_strikes.get(model, 0)
        self._cooldown_strikes[model] = strikes + 1
        base = max(1.0, float(self.config.model_cooldown_seconds))
        cooldown = min(base * (2 ** strikes), max(base, float(self.config.model_cooldown_max_seconds)))
        self._cooldown_until[model] = time.monotonic() + cooldown
        logger.warning(
            "模型 %s 连续失败 %s 次（第 %s 次冷却），冷却 %.0f 秒",
            model,
            self._failures[model],
            strikes + 1,
            cooldown,
        )

    def _chat_once(
        self,
        messages: list[dict[str, Any]],
        *,
        model: str,
        tools: list[dict[str, Any]] | None,
        tool_choice: str | dict[str, Any] | None,
        temperature: float | None,
        max_tokens: int | None,
        response_format: dict[str, Any] | None,
        on_delta: Any = None,
        task_type: str | None = None,
        budget_seconds: float | None = None,
    ) -> LLMResponse:
        payload: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "temperature": self.config.temperature if temperature is None else temperature,
            "max_tokens": self.config.max_tokens if max_tokens is None else max_tokens,
        }
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = tool_choice or "auto"
        if response_format:
            payload["response_format"] = response_format
        effort = self.config.effort_for(task_type)
        explicit_budget = bool(budget_seconds and budget_seconds > 0)
        if (
            explicit_budget
            and float(budget_seconds) <= 20.0
            and (task_type or "").strip().lower() == "verify"
            and "verify" not in (self.config.reasoning_effort_by_task or {})
            and effort.lower() in {"medium", "high"}
        ):
            # 验收预算紧张（如 F7/DAIR-569 默认 15s）且未显式指定 verify 思考档位时降为 low，
            # 避免推理模型将整份预算耗尽在长思考上导致语义验收超时降级。
            effort = "low"
        if effort:
            # 走 extra_body 而不是顶层：OpenAI SDK 对未知顶层字段会直接拒绝，
            # 而各家 OpenAI 兼容网关都从 body 里读这个字段。
            payload["extra_body"] = {"reasoning_effort": effort}

        last_error: Exception | None = None
        conn_failures = 0
        budget = float(self.config.total_timeout)
        if explicit_budget:
            # 调用方显式封顶（如自动修复 / F7 验收预算）：见 chat() 的说明
            budget = min(budget, float(budget_seconds))
        if self._cooldown_strikes.get(model):
            # 该模型本回合已经超时/断连过 → 缩短单次尝试预算，快速失败换下一个模型
            budget = min(budget, float(self.config.reduced_timeout_seconds or budget))
        deadline = time.monotonic() + budget
        budget_exhausted = False
        vision_stripped = False
        attempts_made = 0
        for attempt in range(1, self.config.retry_count + 1):
            remaining_budget = deadline - time.monotonic()
            if remaining_budget <= 0:
                budget_exhausted = True
                break
            attempts_made = attempt
            min_call_timeout = min(2.0, budget) if explicit_budget else 30.0
            with self._semaphore:
                try:
                    started = time.perf_counter()
                    # 本次尝试的真实剩余预算：min_call_timeout 只是「至少给多久」，
                    # 硬墙钟必须按剩余预算算，否则 total_timeout 会被 min_call_timeout 撑破。
                    attempt_left = max(0.05, deadline - time.monotonic())
                    hard_timeout = attempt_left + (1.0 if explicit_budget else 5.0)
                    if self._use_anthropic():
                        # Anthropic 官方是 Messages API，与 OpenAI 形状不同：
                        # 交给适配层做消息/工具/流式转换，重试仍由本方法负责。
                        response = _call_with_hard_deadline(
                            lambda: self._anthropic_once(
                                messages,
                                model=model,
                                tools=tools,
                                tool_choice=tool_choice,
                                temperature=payload["temperature"],
                                max_tokens=payload["max_tokens"],
                                on_delta=on_delta,
                                timeout=max(min_call_timeout, remaining_budget),
                            ),
                            hard_timeout,
                            model=model,
                        )
                    elif self.config.stream and not self._stream_unsupported:
                        try:
                            response = _call_with_hard_deadline(
                                lambda: self._stream_once(
                                    payload,
                                    model,
                                    deadline=deadline,
                                    on_delta=on_delta,
                                    explicit_budget=explicit_budget,
                                ),
                                hard_timeout,
                                model=model,
                            )
                        except _StreamUnsupported as exc:
                            # 网关不支持流式（有些代理直接忽略 stream 参数或报错）：
                            # 关掉后续流式尝试，本回合用非流式重来一次。
                            self._stream_unsupported = True
                            logger.info(
                                "上游不支持流式（%s），改用非流式：%s",
                                getattr(exc, "status", None),
                                str(exc)[:160],
                            )
                            continue
                    else:
                        response = _call_with_hard_deadline(
                            lambda: self._normalize(
                                self.client.chat.completions.create(
                                    **payload, timeout=max(min_call_timeout, remaining_budget)
                                ),
                                model,
                            ),
                            hard_timeout,
                            model=model,
                        )
                    self._consecutive_429 = 0
                    logger.info(
                        "[timing] llm.%-18s %7.2fs%s",
                        getattr(response, "model", model),
                        time.perf_counter() - started,
                        _timing_suffix(response),
                    )
                    return response
                except LLMError:
                    raise
                except Exception as exc:  # provider-specific exception types
                    status = _status_code(exc)
                    body = _error_body(exc)
                    # Anthropic：max_tokens 超过模型上限直接 400（claude-3-5 上限 8192，
                    # 而本地配置常写 16000）。压到 8192 重试一次，别让整轮 run 判死。
                    if (
                        self._use_anthropic()
                        and status == 400
                        and "max_tokens" in (body or "").lower()
                        and int(payload.get("max_tokens") or 0) > 8192
                    ):
                        payload["max_tokens"] = 8192
                        logger.warning("Anthropic 拒绝 max_tokens，已降到 8192 重试")
                        continue
                    retryable = status is None or status in _RETRYABLE_STATUS
                    if not retryable:
                        # 识图是**可选增强**，不能让附图把整个任务拖死。实测上游会拒图：
                        # 400 "Please start a new conversation, replace the image, and try again"，
                        # 以前直接抛 LLMError → 整轮 run 判 llm_unavailable（14 届 4a-1 实测，
                        # 只跑了 7 轮就死，而栅格产物其实已经做完了）。
                        # 这里把图摘掉重试一次：文字与统计数据还在，任务可以继续。
                        if not vision_stripped and _has_images(payload["messages"]):
                            payload["messages"] = _strip_images(payload["messages"])
                            vision_stripped = True
                            # 记住“上游不吃图”：否则每轮附图都要白碰一次 400。
                            self.vision_rejected = True
                            logger.warning(
                                "上游拒绝图片（%s），已摘掉图片重试：%s", status, (body or "")[:160]
                            )
                            continue
                        # 网关直接拒 stream 参数（400/422）时不能让任务死：
                        # 关掉流式并用同一个模型重试一次（非流式语义完全一样，
                        # 只是拿不到逐字输出）。鉴权失败跟流式无关，不白花这一次。
                        if (
                            self.config.stream
                            and not self._stream_unsupported
                            and status not in _AUTH_STATUS
                        ):
                            self._stream_unsupported = True
                            logger.warning(
                                "上游拒绝流式（%s），改用非流式重试：%s", status, (body or "")[:160]
                            )
                            continue
                        raise LLMError(
                            f"Non-retryable LLM error ({status}): {body or exc}",
                            status_code=status,
                            body=body,
                            provider_wide=status in _AUTH_STATUS,
                        ) from exc
                    last_error = exc
                    delay = self._backoff_delay(attempt, status)
                    if status == 429:
                        self._consecutive_429 += 1
                    elif status is None:
                        # Gateway unreachable: fail fast so the caller can switch models.
                        conn_failures += 1
                    logger.warning(
                        "LLM call failed (attempt %s/%s, status=%s): %s -- sleeping %.1fs",
                        attempt,
                        self.config.retry_count,
                        status,
                        body[:200] if body else exc,
                        delay,
                    )
                    if conn_failures >= 2:
                        break
                    if (
                        status is not None
                        and 500 <= status < 600
                        and attempt >= _GATEWAY_MAX_ATTEMPTS
                    ):
                        # 网关级 5xx：别在同一个模型上把 8 次退避全烧完
                        break
                    left_before_sleep = deadline - time.monotonic()
                    if left_before_sleep <= 0:
                        budget_exhausted = True
                        break
                    time.sleep(min(delay, left_before_sleep) if explicit_budget else delay)
        reason = (
            f"超过全局超时 {budget:.0f}s" if budget_exhausted
            else f"{attempts_made or self.config.retry_count} 次尝试"
        )
        raise LLMError(
            f"LLM call failed after {reason}: {last_error}",
            status_code=_status_code(last_error),
            body=_error_body(last_error),
            # 只有**真的连不上地址**（ConnectError/ConnectTimeout/DNS）才是链路问题；
            # 读超时/连接被重置/协议错/看门狗超时都是单个模型的事，仍要换候选模型
            # （DAIR-271 P3：以前只看 status is None，把快失败的单模型问题升级成链路问题）。
            provider_wide=bool(
                not budget_exhausted and conn_failures and _is_link_failure(last_error)
            ),
        )

    # ------------------------------------------------------------- Anthropic
    def _use_anthropic(self) -> bool:
        """要不要走 Messages API 适配层。

        两个判据：``provider`` 显式声明（配置页选 Anthropic 预设），或地址本身
        指向 Anthropic（用户手填了官方地址但没改 provider）。
        """
        provider = str(getattr(self.config, "provider", "") or "").strip().lower()
        if provider in ("anthropic", "claude"):
            return True
        from .anthropic_adapter import is_anthropic_base

        return is_anthropic_base(self.config.api_base)

    @property
    def anthropic(self) -> Any:
        """懒加载的适配器（复用同一个 httpx 连接池）。"""
        if self._anthropic_adapter is None:
            from .anthropic_adapter import AnthropicAdapter

            self._anthropic_adapter = AnthropicAdapter(
                api_key=self.config.api_key,
                base_url=self.config.api_base,
                timeout=self.config.timeout,
            )
        return self._anthropic_adapter

    def _anthropic_once(
        self,
        messages: list[dict[str, Any]],
        *,
        model: str,
        tools: list[dict[str, Any]] | None,
        tool_choice: str | dict[str, Any] | None,
        temperature: float | None,
        max_tokens: int | None,
        on_delta: Any = None,
        timeout: float | None = None,
    ) -> LLMResponse:
        """单次 Anthropic 调用，结果包成与 OpenAI 路径等价的 ``LLMResponse``。"""
        data = self.anthropic.complete(
            messages=messages,
            model=model,
            tools=tools,
            tool_choice=tool_choice,
            temperature=temperature,
            max_tokens=max_tokens,
            stream=bool(self.config.stream and not self._stream_unsupported),
            on_delta=on_delta,
            timeout=timeout,
        )
        tool_calls: list[ToolCall] = []
        for raw in data.get("tool_calls") or []:
            args = raw.get("arguments")
            if not isinstance(args, dict):
                args = {"value": args} if args not in (None, "") else {}
            tool_calls.append(
                ToolCall(
                    id=str(raw.get("id") or f"call_{len(tool_calls)}"),
                    name=str(raw.get("name") or ""),
                    arguments=args,
                    raw_arguments=json.dumps(args, ensure_ascii=False),
                )
            )
        return LLMResponse(
            content=str(data.get("content") or ""),
            reasoning=str(data.get("reasoning") or ""),
            tool_calls=tool_calls,
            finish_reason=str(data.get("finish_reason") or "stop"),
            usage=dict(data.get("usage") or {}),
            model=str(data.get("model") or model),
        )

    # ------------------------------------------------------------------ 流式
    def _stream_once(
        self,
        payload: dict[str, Any],
        model: str,
        *,
        deadline: float,
        on_delta: Any = None,
        explicit_budget: bool = False,
    ) -> LLMResponse:
        """流式请求，边收边回调，最终组装成与非流式等价的 LLMResponse。

        兼容要点（实测 workbuddy 反代 / CodeBuddy 上游）：
        - ``delta.content`` / ``delta.reasoning_content`` 逐块到达；
        - ``delta.tool_calls`` 分片：首块带 ``id``/``name``，后续块只补 ``arguments``
          片段且可能不带 ``index`` 以外字段 —— 必须按 ``index`` 累积拼接；
        - ``usage`` 只出现在末尾那个 chunk（有时只在 ``[DONE]`` 前最后一个）。

        上游忽略 ``stream`` 参数（当成非流式返回）时抬 ``_StreamUnsupported``，
        由调用方回退到非流式重试。
        """
        floor_s = 0.25 if explicit_budget else self.config.min_stream_budget_seconds
        remaining = max(floor_s, deadline - time.monotonic())
        # httpx 的 read timeout 是“每次读”的超时：上游只要持续发心跳或慢速吐字，
        # 它永远不会触发。实测 workbuddy 反代卡死时，420s 预算的调用挂了 2700s+，
        # 整个任务就此静默（14 届任务二a 实测）。注意在 chunk 循环里检查时间
        # 也没用——SDK 的 SSE 解析器会丢弃注释心跳行，循环根本不转。
        # 所以用看门狗线程到点强制关流，让阻塞中的读取报错退出。
        stream_deadline = time.monotonic() + remaining
        stream = self.client.chat.completions.create(
            **payload, stream=True, timeout=remaining
        )
        stream_done = threading.Event()
        stream_timed_out = threading.Event()

        def _stream_guard() -> None:
            if not stream_done.wait(remaining):
                stream_timed_out.set()
                try:
                    stream.close()
                except Exception:  # pragma: no cover - best effort
                    pass

        threading.Thread(target=_stream_guard, daemon=True).start()

        if _looks_like_complete_response(stream):
            # 上游把 stream 参数忽略了，直接返回完整响应。
            # 这里必须显式识别：SDK 的响应对象是 pydantic 模型，带 __iter__，
            # 直接 for 循环会静默地迭代出 (字段名, 值) 元组而不是 chunk。
            # 既然完整结果已经拿到，就按非流式处理（不再多发一次请求）。
            self._stream_unsupported = True
            logger.info("上游忽略了 stream 参数（返回完整响应），按非流式处理")
            return self._normalize(stream, model)

        content_parts: list[str] = []
        reasoning_parts: list[str] = []
        # index -> {id, name, arguments}；arguments 是分片拼起来的字符串
        calls: dict[int, dict[str, str]] = {}
        finish_reason = "stop"
        usage: dict[str, int] = {}
        emitted = 0
        saw_chunk = False
        try:
            for chunk in stream:
                if time.monotonic() > stream_deadline:
                    raise TimeoutError(
                        f"流式响应超过预算 {remaining:.0f}s 仍未结束（上游疑似卡死）"
                    )
                saw_chunk = True
                raw_usage = getattr(chunk, "usage", None)
                if raw_usage is not None:
                    usage = _usage_dict(raw_usage)
                choices = getattr(chunk, "choices", None) or []
                if not choices:
                    continue
                choice = choices[0]
                if getattr(choice, "finish_reason", None):
                    finish_reason = str(choice.finish_reason)
                delta = getattr(choice, "delta", None)
                if delta is None:
                    continue
                text = getattr(delta, "content", None)
                if text:
                    content_parts.append(str(text))
                    emitted += len(str(text))
                    _emit_delta(on_delta, "content", str(text))
                think = getattr(delta, "reasoning_content", None)
                if think:
                    reasoning_parts.append(str(think))
                    emitted += len(str(think))
                    _emit_delta(on_delta, "reasoning", str(think))
                for raw_call in getattr(delta, "tool_calls", None) or []:
                    index = int(getattr(raw_call, "index", 0) or 0)
                    slot = calls.setdefault(
                        index, {"id": "", "name": "", "arguments": ""}
                    )
                    call_id = getattr(raw_call, "id", None)
                    if call_id:
                        slot["id"] = str(call_id)
                    fn = getattr(raw_call, "function", None)
                    if fn is not None:
                        name = getattr(fn, "name", None)
                        if name:
                            slot["name"] = str(name)
                        args = getattr(fn, "arguments", None)
                        if args:
                            slot["arguments"] += str(args)
        except Exception:
            if stream_timed_out.is_set():
                raise TimeoutError(
                    f"流式响应超过预算 {remaining:.0f}s 仍未结束（上游疑似卡死）"
                ) from None
            raise
        finally:
            stream_done.set()
        if not saw_chunk:
            # 一个 chunk 都没收到：上游可能把 stream 忽略了。交给非流式重试。
            raise _StreamUnsupported("stream returned no chunks (upstream may ignore 'stream')")

        tool_calls: list[ToolCall] = []
        for index in sorted(calls):
            slot = calls[index]
            args, parse_error = _parse_arguments(slot["arguments"])
            tool_calls.append(
                ToolCall(
                    id=slot["id"] or f"call_{index}",
                    name=slot["name"],
                    arguments=args,
                    raw_arguments=slot["arguments"],
                    parse_error=parse_error,
                )
            )
        return LLMResponse(
            content="".join(content_parts),
            reasoning="".join(reasoning_parts),
            tool_calls=tool_calls,
            finish_reason=finish_reason,
            usage=usage,
            model=model,
            raw={"streamed": True, "emitted_chars": emitted},
        )

    def _backoff_delay(self, attempt: int, status: int | None) -> float:
        if status == 429:
            # Gateways with a hard concurrency cap need patient backoff.
            base = max(self.config.backoff_seconds, 10.0) * (1.6 ** min(self._consecutive_429, 4))
            delay = min(base * (2 ** (attempt - 1)), self.config.max_backoff_seconds)
            jittered = delay * (0.8 + 0.4 * random.random())
            return min(jittered, self.config.max_backoff_seconds)
        # Connection/DNS errors: short delay, switch model quickly.
        return min(3.0 * (2 ** (attempt - 1)), 15.0)

    @staticmethod
    def _normalize(response: Any, model: str) -> LLMResponse:
        choice = response.choices[0]
        message = choice.message
        content = getattr(message, "content", None) or ""
        reasoning = getattr(message, "reasoning_content", None) or ""
        tool_calls: list[ToolCall] = []
        for raw_call in getattr(message, "tool_calls", None) or []:
            fn = getattr(raw_call, "function", None)
            raw_args = getattr(fn, "arguments", "") or ""
            args, parse_error = _parse_arguments(raw_args)
            tool_calls.append(
                ToolCall(
                    id=str(getattr(raw_call, "id", "") or f"call_{len(tool_calls)}"),
                    name=str(getattr(fn, "name", "") or ""),
                    arguments=args,
                    raw_arguments=raw_args,
                    parse_error=parse_error,
                )
            )
        usage_obj = getattr(response, "usage", None)
        usage: dict[str, int] = {}
        if usage_obj is not None:
            usage = _usage_dict(usage_obj)
        return LLMResponse(
            content=content,
            reasoning=reasoning,
            tool_calls=tool_calls,
            finish_reason=str(getattr(choice, "finish_reason", "stop") or "stop"),
            usage=usage,
            model=model,
        )


def _parse_arguments(raw: str) -> tuple[dict[str, Any], str]:
    """Parse tool-call arguments, tolerating provider quirks."""
    text = (raw or "").strip()
    if not text:
        return {}, ""
    try:
        parsed = json.loads(text)
        if isinstance(parsed, dict):
            return parsed, ""
        return {"value": parsed}, ""
    except Exception:
        pass
    try:
        import json5  # type: ignore

        parsed = json5.loads(text)
        if isinstance(parsed, dict):
            return parsed, ""
        return {"value": parsed}, ""
    except Exception as exc:
        return {}, f"argument JSON parse failed: {exc}"


def _has_images(messages: list[dict[str, Any]]) -> bool:
    """对话里有没有多模态图片块。"""
    for message in messages:
        content = message.get("content")
        if isinstance(content, list) and any(
            isinstance(part, dict) and part.get("type") == "image_url" for part in content
        ):
            return True
    return False


def _strip_images(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """把对话里的图片块换成一行文字说明，保留其余文本。

    上游拒图时用：摘掉图片后对话仍然完整（文字、工具结果、统计数据都在），
    只是模型看不到图。比让整个 run 判 llm_unavailable 强得多。
    """
    stripped: list[dict[str, Any]] = []
    for message in messages:
        content = message.get("content")
        if not isinstance(content, list):
            stripped.append(message)
            continue
        texts = [
            str(part.get("text") or "")
            for part in content
            if isinstance(part, dict) and part.get("type") == "text"
        ]
        image_count = sum(
            1 for part in content if isinstance(part, dict) and part.get("type") == "image_url"
        )
        if image_count:
            texts.append(f"（{image_count} 张图片已因上游不支持而省略，请依据文本与统计结果判断）")
        merged = "\n".join(t for t in texts if t).strip()
        stripped.append({**message, "content": merged or "（图片已省略）"})
    return stripped


def _status_code(exc: Exception | None) -> int | None:
    if exc is None:
        return None
    for attr in ("status_code", "status", "code"):
        value = getattr(exc, attr, None)
        if isinstance(value, int):
            return value
    match = re.search(r"\b(4\d{2}|5\d{2})\b", str(exc))
    return int(match.group(1)) if match else None


def _error_body(exc: Exception | None) -> str:
    if exc is None:
        return ""
    body = getattr(exc, "body", None)
    if body is not None:
        return json.dumps(body, ensure_ascii=False) if not isinstance(body, str) else body
    response = getattr(exc, "response", None)
    if response is not None:
        text = getattr(response, "text", "")
        if text:
            return str(text)
    return str(exc)


def _is_link_failure(exc: Exception | None) -> bool:
    """是不是「地址连不上」这类链路级失败（而不是单个模型的一次失败）。

    只看 httpx 的 ``ConnectError`` / ``ConnectTimeout``（它们会包住
    ``ConnectionRefusedError`` / ``socket.gaierror`` 等）；SDK 把真正的底层异常放在
    ``__cause__`` 里，所以沿 cause/context 链走一遍。

    刻意**不**算链路失败：读超时（``ReadTimeout``）、连接被重置
    （``RemoteProtocolError``/``ReadError``）、TLS 握手错、看门狗抛的 ``TimeoutError``
    —— 这些只能说明这个模型/这条长连接有问题，换候选模型完全可能成功（DAIR-271 P3）。
    """
    try:
        import socket

        import httpx
    except Exception:  # pragma: no cover - 没装 httpx 时退回保守判断
        return False
    #: 真的连不上：拒连 / DNS / 建连超时。**不含** ConnectionResetError（连接被重置）
    #: —— 那是已建立的长连接碰到坏后端，换候选模型应该能好。
    link_types = (httpx.ConnectError, httpx.ConnectTimeout, ConnectionRefusedError, socket.gaierror)
    current = exc
    seen: set[int] = set()
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        if isinstance(current, link_types):
            return True
        cause = current.__cause__
        current = cause if cause is not None else current.__context__
    return False


def load_llm_config(path: str | Path | None = None) -> EngineLLMConfig:
    """读引擎配置：``path`` 为空时按 workspace → ``GIS_LLM_CONFIG`` → 仓库 config 解析。"""
    return EngineLLMConfig.from_file(Path(path) if path is not None else default_config_path())


def default_config_path(workspace: str | Path | None = None) -> Path:
    """Resolve the engine config path (workspace first, then repo config)."""
    if workspace is not None:
        candidate = Path(workspace) / "config" / "llm_config.json"
        if candidate.exists():
            return candidate
    env_path = os.environ.get("GIS_LLM_CONFIG")
    if env_path:
        return Path(env_path)
    return Path(__file__).resolve().parents[3] / "config" / "llm_config.json"
