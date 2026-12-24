# -*- coding: utf-8 -*-
"""轻量生命周期 Hooks 注册表（P3-3 / DAIR-650）。

支持四个事件：``pre_tool``、``post_tool``、``on_verify``、``on_finish``。
- 可通过 Python API ``registry.register(...)`` 注册内存回调；
- 可选读取 ``<workspace>/.gis_agent/hooks.json`` 声明式轻量规则钩子（文件不存在返回空表）；
- ``command`` 钩子强制单次超时 ``<= 10s``，绝不加载重包，异常按 ``fail_closed`` 策略隔离，绝不崩毁 ``AgentLoop``。
"""

from __future__ import annotations

import json
import logging
import re
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

logger = logging.getLogger(__name__)

HOOK_EVENTS: tuple[str, ...] = ("pre_tool", "post_tool", "on_verify", "on_finish")

#: 仅这两个事件允许通过 allow=False 阻断流程。
_BLOCKABLE_EVENTS: frozenset[str] = frozenset({"pre_tool", "on_verify"})

#: 声明式 command 钩子单次硬超时上限（秒）。
_MAX_COMMAND_TIMEOUT: float = 10.0


@dataclass
class HookDecision:
    """单次 Hook 或整链 Hook 的聚合决策。"""

    allow: bool = True
    reason: str = ""
    extra_hint: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class _RegisteredHook:
    event: str
    callback: Callable[[dict[str, Any]], HookDecision | Mapping[str, Any] | None]
    name: str = ""
    fail_closed: bool = False


def _coerce_decision(raw: Any) -> HookDecision:
    if raw is None:
        return HookDecision(allow=True)
    if isinstance(raw, HookDecision):
        return raw
    if isinstance(raw, Mapping):
        meta = raw.get("metadata")
        return HookDecision(
            allow=bool(raw.get("allow", True)),
            reason=str(raw.get("reason") or ""),
            extra_hint=str(raw.get("extra_hint") or ""),
            metadata=dict(meta) if isinstance(meta, Mapping) else {},
        )
    return HookDecision(allow=True)


def _match_tool(spec_tool: Any, tool_name: str) -> bool:
    if spec_tool is None or spec_tool == "" or spec_tool == "*":
        return True
    if isinstance(spec_tool, (list, tuple, set)):
        return any(_match_tool(item, tool_name) for item in spec_tool)
    pattern = str(spec_tool).strip()
    if not pattern:
        return True
    if pattern == tool_name:
        return True
    try:
        return bool(re.search(pattern, tool_name))
    except re.error:
        return False


def _match_path_regex(pattern: str, payload: Mapping[str, Any]) -> bool:
    if not pattern:
        return True
    try:
        compiled = re.compile(pattern)
    except re.error:
        return False
    haystacks: list[str] = []
    for key in ("args", "artifacts", "verdict", "summary"):
        val = payload.get(key)
        if val is not None:
            try:
                haystacks.append(json.dumps(val, ensure_ascii=False, default=str))
            except Exception:
                haystacks.append(str(val))
    blob = "\n".join(haystacks)
    return bool(compiled.search(blob))


def _build_spec_callback(
    spec: Mapping[str, Any],
    *,
    workspace: Path,
) -> Callable[[dict[str, Any]], HookDecision | None]:
    tool_filter = spec.get("tool", spec.get("tools"))
    path_regex = str(spec.get("path_regex") or "")
    command = spec.get("command")
    action = str(spec.get("action") or "").strip().lower()
    reason = str(spec.get("reason") or "")
    extra_hint = str(spec.get("extra_hint") or spec.get("hint") or "")
    raw_timeout = spec.get("timeout", _MAX_COMMAND_TIMEOUT)
    try:
        timeout = min(max(0.1, float(raw_timeout)), _MAX_COMMAND_TIMEOUT)
    except (TypeError, ValueError):
        timeout = _MAX_COMMAND_TIMEOUT

    def _callback(payload: dict[str, Any]) -> HookDecision | None:
        tool_name = str(payload.get("tool") or "")
        if not _match_tool(tool_filter, tool_name):
            return None
        if not _match_path_regex(path_regex, payload):
            return None

        if command:
            serialized = json.dumps(payload, ensure_ascii=False, default=str)
            use_shell = isinstance(command, str)
            proc = subprocess.run(
                command,
                shell=use_shell,
                input=serialized,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                cwd=str(workspace) if workspace.is_dir() else None,
                timeout=timeout,
            )
            stdout = (proc.stdout or "").strip()
            stderr = (proc.stderr or "").strip()
            if stdout.startswith("{"):
                try:
                    parsed = json.loads(stdout)
                    if isinstance(parsed, Mapping):
                        return _coerce_decision(parsed)
                except Exception:
                    pass
            if proc.returncode != 0:
                return HookDecision(
                    allow=False,
                    reason=reason or stderr or stdout or f"hook command exited {proc.returncode}",
                    extra_hint=extra_hint,
                    metadata={"returncode": proc.returncode},
                )
            return HookDecision(
                allow=True,
                reason=reason,
                extra_hint=extra_hint or stdout,
                metadata={"returncode": 0},
            )

        if action in {"block", "deny"}:
            return HookDecision(
                allow=False,
                reason=reason or f"声明式 hook 阻断（tool={tool_name or '*'}）",
                extra_hint=extra_hint,
            )
        if action == "hint" or extra_hint:
            return HookDecision(allow=True, reason=reason, extra_hint=extra_hint)
        return HookDecision(allow=True, reason=reason)

    return _callback


class HookRegistry:
    """按事件顺序执行轻量回调钩子的注册表。"""

    def __init__(self) -> None:
        self._hooks: dict[str, list[_RegisteredHook]] = {ev: [] for ev in HOOK_EVENTS}

    def register(
        self,
        event: str,
        callback: Callable[[dict[str, Any]], HookDecision | Mapping[str, Any] | None],
        *,
        name: str = "",
        fail_closed: bool = False,
    ) -> None:
        ev = str(event or "")
        if ev not in HOOK_EVENTS:
            allowed = ", ".join(HOOK_EVENTS)
            raise ValueError(f"未知 hook 事件: {event!r}（允许值: {allowed}）")
        self._hooks[ev].append(
            _RegisteredHook(
                event=ev,
                callback=callback,
                name=name or getattr(callback, "__name__", "hook"),
                fail_closed=bool(fail_closed),
            )
        )

    def has_hooks(self, event: str) -> bool:
        return bool(self._hooks.get(event))

    @classmethod
    def load_workspace_hooks(
        cls,
        workspace: str | Path,
        extra_specs: Sequence[Mapping[str, Any]] | None = None,
    ) -> "HookRegistry":
        """加载可选 ``<workspace>/.gis_agent/hooks.json`` 及额外声明式规则。"""
        registry = cls()
        ws = Path(workspace)
        specs: list[Mapping[str, Any]] = []

        hooks_file = ws / ".gis_agent" / "hooks.json"
        if hooks_file.is_file():
            try:
                raw = json.loads(hooks_file.read_text(encoding="utf-8-sig"))
                if isinstance(raw, Mapping) and isinstance(raw.get("hooks"), list):
                    specs.extend(item for item in raw["hooks"] if isinstance(item, Mapping))
                elif isinstance(raw, list):
                    specs.extend(item for item in raw if isinstance(item, Mapping))
                else:
                    logger.warning("hooks.json 格式非法（需为对象含 hooks 列表或数组）: %s", hooks_file)
            except Exception as exc:
                logger.warning("读取 hooks.json 失败（已忽略，不阻断引擎）: %s (%s)", hooks_file, exc)

        if extra_specs:
            specs.extend(item for item in extra_specs if isinstance(item, Mapping))

        for idx, spec in enumerate(specs):
            event = str(spec.get("event") or "").strip()
            if event not in HOOK_EVENTS:
                logger.warning("忽略未知事件 hook 规则 #%d: %r", idx, event)
                continue
            name = str(spec.get("name") or f"spec_{event}_{idx}")
            fail_closed = bool(spec.get("fail_closed", False))
            cb = _build_spec_callback(spec, workspace=ws)
            registry.register(event, cb, name=name, fail_closed=fail_closed)

        return registry

    def run(self, event: str, payload: Mapping[str, Any]) -> HookDecision:
        """按注册顺序执行指定事件的全部 hooks。"""
        ev = str(event or "")
        if ev not in HOOK_EVENTS:
            allowed = ", ".join(HOOK_EVENTS)
            raise ValueError(f"未知 hook 事件: {event!r}（允许值: {allowed}）")
        entries = self._hooks.get(ev)
        if not entries:
            return HookDecision(allow=True)

        data = dict(payload or {})
        hints: list[str] = []
        reasons: list[str] = []
        metadata: dict[str, Any] = {}
        blockable = ev in _BLOCKABLE_EVENTS

        for entry in entries:
            try:
                decision = _coerce_decision(entry.callback(data))
            except Exception as exc:
                logger.warning("hook %s (%s) 异常: %s", entry.name, ev, exc)
                if entry.fail_closed and blockable:
                    return HookDecision(
                        allow=False,
                        reason=f"hook {entry.name} 执行异常（fail-closed）: {exc}",
                        extra_hint="\n".join(hints),
                        metadata={**metadata, "error_hook": entry.name},
                    )
                metadata.setdefault("hook_errors", []).append(f"{entry.name}: {exc}")
                continue

            if decision.extra_hint:
                hints.append(decision.extra_hint)
            if decision.reason:
                reasons.append(decision.reason)
            if decision.metadata:
                metadata.update(decision.metadata)
            if not decision.allow and blockable:
                return HookDecision(
                    allow=False,
                    reason=decision.reason or f"hook {entry.name} 阻断 {ev}",
                    extra_hint="\n".join(hints),
                    metadata={**metadata, "blocked_by": entry.name},
                )

        return HookDecision(
            allow=True,
            reason="；".join(reasons),
            extra_hint="\n".join(hints),
            metadata=metadata,
        )


__all__ = ["HOOK_EVENTS", "HookDecision", "HookRegistry"]
