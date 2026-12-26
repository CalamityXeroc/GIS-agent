# -*- coding: utf-8 -*-
"""Engine assembly: build a ready-to-run AgentLoop from workspace + config."""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping

from .llm_client import EngineLLMClient, EngineLLMConfig, default_config_path
from .ttc_config import apply_profile, resolve_profile
from .loop import AgentLoop, LoopConfig
from .tools import (
    ADVANCED_MAP_TOOL_NAMES,
    REVIEW_TOOL_NAMES,
    TEMPLATE_TOOL_NAMES,
    EngineContext,
    build_default_registry,
)
from .verifier import Verifier

logger = logging.getLogger(__name__)


@dataclass
class EngineBundle:
    """All components of a running engine."""

    loop: AgentLoop
    llm: EngineLLMClient
    catalog: Any
    code_runner: Any
    recipes: Any
    verifier: Verifier
    context: EngineContext
    workspace: Path
    #: 民生模板库（``templates/<id>/manifest.yaml``）。
    templates: Any = None
    #: 数据目录后台预热器（``None`` = 启动时已同步扫完）
    prewarmer: Any = None
    #: 外部 MCP Client 管理器（默认 ``None`` = 未配置任何外部 MCP server，零开销）
    mcp_manager: Any = None

    def close(self) -> None:
        try:
            if self.mcp_manager is not None:
                self.mcp_manager.close()
        except Exception:
            pass
        try:
            if self.code_runner is not None:
                self.code_runner.shutdown()
        except Exception:
            pass
        try:
            if self.catalog is not None:
                self.catalog.close()
        except Exception:
            pass

    # ------------------------------------------------------------ 配方沉淀
    def _runs_dir(self) -> Path:
        return self.workspace / ".gis_agent" / "runs"

    def trace_path_for(self, run_id: str) -> str | None:
        """按 run_id 找 trace 文件（没有就返回 None）。"""
        if not run_id:
            return None
        path = self.workspace / ".gis_agent" / "traces" / f"{run_id}.jsonl"
        return str(path) if path.exists() else None

    def latest_completed_state(self, run_id: str | None = None) -> tuple[Any, str | None]:
        """找一次 **completed** 的运行（默认取最新），返回 ``(state, trace_path)``。

        为什么不用 ``loop.state``：CLI 里引擎是新建的，还没跑过任务；
        用户想要的是“把上一次成功的活儿沉淀成配方”。
        """
        import json as _json

        from .state import TaskState

        runs = self._runs_dir()
        if not runs.is_dir():
            return None, None
        candidates: list[tuple[float, Path, str]] = []
        for path in runs.glob("*.json"):
            if path.name.endswith(".messages.json"):
                continue
            try:
                data = _json.loads(path.read_text(encoding="utf-8"))
            except Exception:
                continue
            status = str(data.get("status") or "")
            rid = str(data.get("run_id") or path.stem)
            if run_id is not None and rid != run_id:
                continue
            if status != "completed":
                continue
            try:
                candidates.append((path.stat().st_mtime, path, rid))
            except OSError:
                continue
        if not candidates:
            return None, None
        _mtime, path, rid = max(candidates, key=lambda item: item[0])
        try:
            return TaskState.load(str(path)), self.trace_path_for(rid)
        except Exception:
            return None, None

    def distill(
        self,
        state: Any = None,
        *,
        adopt: bool = False,
        replay: bool = False,
        extra_snippets: list[str] | None = None,
        run_id: str | None = None,
    ) -> dict[str, Any]:
        """把一次**成功**运行蒸馏成候选配方。

        链路：收 execute_code 片段 → 模型泛化 → 净化 → 静态门禁 → 写候选目录
        （→ 可选回放验证 → 可选采纳）。

        ``state`` 不传时从 ``.gis_agent/runs/`` 里找**最近一次 completed** 的运行
        （``run_id`` 可指定）。返回字典（不抛异常）：
        ``{ok, reason?, recipe, gate, candidate, replay?, adopted}``。
        """
        from ..recipes.distiller import RecipeDistiller
        from ..recipes.lifecycle import RecipeLifecycle
        from ..recipes.lifecycle import sanitize_distilled

        trace: str | None = None
        if state is None:
            state, trace = self.latest_completed_state(run_id)
        if state is None:
            return {
                "ok": False,
                "reason": "没有可蒸馏的运行（没有 completed 状态的历史运行）"
                if run_id is None
                else f"找不到运行 {run_id} 的 completed 状态",
            }
        if str(getattr(state, "status", "")) != "completed":
            return {
                "ok": False,
                "reason": f"运行状态是 {getattr(state, 'status', '?')}，只有 completed 才值得沉淀",
            }

        snippets = list(extra_snippets or [])
        if not snippets:
            if trace is None:
                trace = self.trace_path_for(getattr(state, "run_id", ""))
            if trace:
                snippets = RecipeDistiller.collect_successful_code(trace)
        if not snippets:
            return {
                "ok": False,
                "reason": "本次运行没有可泛化的 execute_code 片段（全部走配方/工具，没什么可沉淀的）",
            }

        distiller = RecipeDistiller(self.llm, self.recipes)
        recipe = distiller.distill(
            goal=str(getattr(state, "goal", "") or ""),
            methodology=str(getattr(state, "methodology", "") or ""),
            final_summary=str(getattr(state, "final_summary", "") or ""),
            code_snippets=snippets,
            artifacts=list(getattr(state, "artifacts", []) or []),
        )
        if recipe is None:
            return {"ok": False, "reason": "模型没有产出可解析的配方（见日志）"}

        lifecycle = RecipeLifecycle(self.recipes, self.workspace, code_runner=self.code_runner)
        # 蒸馏结果先净化（槽位多余引号 / 默认值里的源绝对路径），再过门禁。
        # 净化不掉的（真正的硬编码）就交给门禁拦下。
        notes = sanitize_distilled(recipe, source_workspace=str(self.workspace))
        gate = lifecycle.static_gate(recipe, source_workspace=str(self.workspace))
        candidate = lifecycle.save_candidate(
            recipe,
            provenance=f"run:{getattr(state, 'run_id', '')}",
            gate=gate,
            extra={
                "goal": str(getattr(state, "goal", "") or "")[:500],
                "artifacts": list(getattr(state, "artifacts", []) or [])[:10],
            },
        )
        result: dict[str, Any] = {
            "ok": gate.ok,
            "recipe": recipe.to_dict(),
            "gate": gate.to_dict(),
            "candidate": str(candidate),
            "adopted": None,
            "sanitized": notes,
        }

        if replay and gate.ok:
            replay_result = lifecycle.replay(recipe.id).to_dict()
            result["replay"] = replay_result
            # 回放不过就不算成功——否则调用方会以为“已通过验证”。
            if not replay_result.get("ok"):
                result["ok"] = False
                result["reason"] = "回放验证未通过：" + str(
                    next((c["detail"] for c in replay_result.get("checks", []) if not c.get("ok")), "")
                )[:200]

        if adopt and gate.ok and (not replay or (result.get("replay") or {}).get("ok")):
            target, note = lifecycle.adopt(recipe.id)
            result["adopted"] = str(target) if target else None
            result["adopt_note"] = note
            if target is None:
                result["ok"] = False
        return result


def load_engine_config(workspace: str | Path, config_path: str | Path | None = None) -> tuple[EngineLLMConfig, dict[str, Any]]:
    """Load LLM + engine config, returning (llm_config, engine_dict)."""
    path = Path(config_path) if config_path else default_config_path(workspace)
    llm_config = EngineLLMConfig.from_file(path)
    engine_dict: dict[str, Any] = {}
    if path.exists():
        import json

        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(data.get("engine"), dict):
                engine_dict = data["engine"]
        except Exception as exc:
            logger.warning("failed to read engine config: %s", exc)
    return llm_config, engine_dict


def _resolve_run_deadline(
    engine_cfg: dict[str, Any], engine_overrides: dict[str, Any] | None
) -> float:
    """引擎软截止：外层硬超时 ``outer_budget_seconds`` 的 85%。

    兼容三种来源（优先级从高到低）：
    1. ``engine_overrides["outer_budget_seconds"]``；
    2. 环境变量 ``GIS_OUTER_BUDGET_SECONDS``（benchmark 子进程注入）；
    3. 运行时 ``engine_overrides["run_deadline_seconds"]`` —— benchmark runner 用
       任务 YAML 的 ``timeout_seconds`` 覆盖这个键，它的语义是**外层硬超时**，
       所以同样按 outer 预算处理。

    配置文件的 ``run_deadline_seconds`` 是显式软截止，不再打折。
    """
    overrides = engine_overrides or {}
    explicit = engine_cfg.get("run_deadline_seconds")
    outer = engine_cfg.get("outer_budget_seconds")
    if outer is None:
        env_value = os.getenv("GIS_OUTER_BUDGET_SECONDS")
        if env_value:
            try:
                outer = float(env_value)
            except ValueError:
                outer = None
    if outer is None and overrides.get("run_deadline_seconds") is not None:
        outer = overrides.get("run_deadline_seconds")
    if outer is not None and float(outer) > 0:
        return max(1.0, float(outer) * 0.85)
    if explicit is not None and float(explicit) > 0:
        return float(explicit)
    return 7200.0


def _resolve_tool_surface(
    engine_cfg: dict[str, Any], engine_overrides: dict[str, Any] | None
) -> str:
    """解析运行时工具面口径：overrides > 环境变量 GIS_AGENT_TOOL_SURFACE > engine_cfg > 'slim'。"""
    overrides = engine_overrides or {}
    candidates = (
        overrides.get("tool_surface"),
        os.environ.get("GIS_AGENT_TOOL_SURFACE"),
        engine_cfg.get("tool_surface"),
    )
    for raw in candidates:
        if raw is None:
            continue
        text = str(raw).strip().lower()
        if text in ("slim", "full"):
            return text
    return "slim"


def _workspace_has_aprx(ws: Path) -> bool:
    """有限深度（≤2 层，仅 ws / ws/input / ws/output）检测工作区是否已有 .aprx 工程文件。"""
    roots = (ws, ws / "input", ws / "output")
    for root in roots:
        try:
            if not root.is_dir():
                continue
            for entry in root.iterdir():
                name = entry.name
                if entry.is_file() and name.lower().endswith(".aprx"):
                    return True
                # 仅在 input/ 与 output/ 下再看 1 层子目录（相对 ws 深度 ≤2），跳过 .gis_agent / .gdb
                if root != ws and entry.is_dir() and not name.startswith(".") and not name.lower().endswith(".gdb"):
                    try:
                        for sub in entry.iterdir():
                            if sub.is_file() and sub.name.lower().endswith(".aprx"):
                                return True
                    except OSError:
                        continue
        except OSError:
            continue
    return False


def _resolve_auto_extract_mode(engine_cfg: dict[str, Any], *, is_full: bool) -> bool | str:
    raw = engine_cfg.get("auto_extract_requirements")
    if raw is None:
        return True if is_full else "auto"
    if isinstance(raw, bool):
        return raw
    text = str(raw).strip().lower()
    if text == "auto":
        return "auto"
    if text in ("false", "0", "no", "off"):
        return False
    if text in ("true", "1", "yes", "on"):
        return True
    return bool(raw)


def build_engine(
    workspace: str | Path,
    *,
    config_path: str | Path | None = None,
    python_executable: str | None = None,
    refresh_catalog: bool = True,
    on_event: Callable[[str, dict[str, Any]], None] | None = None,
    verbose: bool = False,
    engine_overrides: dict[str, Any] | None = None,
    plan_gate: Any = None,
) -> EngineBundle:
    """Assemble the engine and optionally warm the catalog.

    ``engine_overrides`` 允许调用方（如 benchmark runner）按任务覆盖 engine 段配置。
    外层硬超时用 ``outer_budget_seconds``（或环境变量 ``GIS_OUTER_BUDGET_SECONDS``）
    传入，引擎内部按 ``0.85 * outer`` 设软截止，给收尾校验与落盘留 15%。
    ``plan_gate`` 是执行前的计划卡闸门（``ui.plan_card.PlanGate``）：
    留 ``None`` = 只打印计划卡、不等输入（子代理 / benchmark 走这条路）。
    """
    from ..datacatalog.scanner import refresh_catalog as do_refresh
    from ..datacatalog.store import Catalog
    from ..recipes.store import RecipeLibrary
    from ..runtime.code_runner import CodeRunner
    from ..runtime.provenance import ProvenanceTracker
    from ..runtime.router import DualEngineRunner
    from ..runtime.timing import StageTimer
    from ..templates.store import TemplateLibrary

    _total = StageTimer("build_engine.total")
    ws = Path(workspace)
    state_dir = ws / ".gis_agent"
    state_dir.mkdir(parents=True, exist_ok=True)

    llm_config, engine_cfg = load_engine_config(ws, config_path)
    # DAIR-565 §1.1：先解析三车道档位，再套任务级覆写。A 道（standard）锁
    # best_of_n=1 / effort=low，C 道（high_assurance）锁 effort=max；口径混用
    # 会让「领先 50%+」的基准数字作废，所以这一步必须早于 loop/LLM 构造。
    profile_cfg = engine_cfg
    override_profiles = (
        engine_overrides.get("profiles")
        if engine_overrides and isinstance(engine_overrides.get("profiles"), Mapping)
        else None
    )
    if override_profiles:
        base_profiles = engine_cfg.get("profiles") if isinstance(engine_cfg.get("profiles"), Mapping) else {}
        profile_cfg = {**engine_cfg, "profiles": {**base_profiles, **override_profiles}}
    profile = resolve_profile(
        profile_cfg,
        override_profile=(engine_overrides.get("profile") if engine_overrides else None),
    )
    engine_cfg = {
        **engine_cfg,
        **{k: v for k, v in profile.engine_overrides().items() if v is not None},
    }
    if engine_overrides:
        engine_cfg = {**engine_cfg, **{k: v for k, v in engine_overrides.items() if v is not None}}
    apply_profile(llm_config, profile)
    llm = EngineLLMClient(llm_config)

    catalog = Catalog(state_dir / "catalog.db")
    # DAIR-562 F3：单工具执行硬上限 ≤120s（即使 config 仍写 600s 也按上限封顶）。
    max_exec_timeout = float(engine_cfg.get("max_exec_timeout_seconds", 120.0) or 120.0)
    raw_exec_timeout = float(engine_cfg.get("kernel_exec_timeout_seconds", 120.0) or 120.0)
    exec_timeout = min(raw_exec_timeout, max_exec_timeout) if max_exec_timeout > 0 else raw_exec_timeout
    # 双引擎（DAIR-567 5a）：默认 FastGeoRunner 主通道 + ArcPy 按需懒启动。
    # ``dual_engine=False`` 完全退回旧的单 ArcPy 内核行为。
    from .hooks import HookRegistry
    from .security import PermissionGate, resolve_permission_mode

    permission_mode = resolve_permission_mode(engine_cfg, engine_overrides)
    workspace_jail = bool(engine_cfg.get("workspace_jail", True))
    permission_gate = PermissionGate(
        mode=permission_mode,
        workspace=ws,
        workspace_jail=workspace_jail,
        approval_callback=engine_cfg.get("approval_callback"),
    )
    hooks = HookRegistry.load_workspace_hooks(ws, extra_specs=engine_cfg.get("hooks"))

    if bool(engine_cfg.get("dual_engine", True)):
        code_runner = DualEngineRunner(
            workspace=ws,
            python_executable=python_executable,
            state_dir=state_dir / "kernel",
            exec_timeout=exec_timeout,
            allow_subprocess_fallback=bool(engine_cfg.get("allow_subprocess_fallback", True)),
            prefer_fast_geo=bool(engine_cfg.get("fast_geo_first", True)),
            fast_python_executable=str(engine_cfg.get("fast_geo_python") or "") or None,
            workspace_jail=workspace_jail,
        )
    else:
        code_runner = CodeRunner(
            workspace=ws,
            python_executable=python_executable,
            state_dir=state_dir / "kernel",
            exec_timeout=exec_timeout,
        )
    _recipes_timer = StageTimer("recipes.load")
    recipes = RecipeLibrary(
        user_dir=ws / "recipes",
        code_runner=code_runner,
        catalog=catalog,
    )
    recipes.load()
    _recipes_timer.done(count=len(recipes.all()))
    # 模板库只是 manifest 的加载器（几十 KiB YAML），启动时同步读完即可；
    # 真正执行发生在 run_template 里，按模板自己的 backend 声明门禁。
    templates = TemplateLibrary(user_dir=ws / "templates", recipes=recipes, code_runner=code_runner)
    templates.load()
    # DAIR-564 §3.1/3.2：确定性空间物理与守恒硬门禁默认开启（<2s，0 LLM token），
    # 与高算力 LLM 双复核 review_enabled（默认 False）彻底解耦。
    invariant_gate_enabled = bool(engine_cfg.get("invariant_gate_enabled", True))
    provenance_autofill_missing = bool(engine_cfg.get("provenance_autofill_missing", False))
    provenance_tracker = ProvenanceTracker(ws)
    verifier = Verifier(
        workspace=ws,
        code_runner=code_runner,
        llm_client=llm,
        hygiene_mode=str(engine_cfg.get("hygiene_check", "warn")),
        vision_mode=str(engine_cfg.get("vision_check", "warn")),
        # 卫生判据参数：与配方侧 deliverable_hygiene_ok 用同一套键，
        # 避免“同一份交付物配方判不过、验收判过”的两套口径。
        hygiene_max_duplicate_families=int(
            engine_cfg.get("hygiene_max_duplicate_families", 0) or 0
        ),
        hygiene_ratio_limit=float(engine_cfg.get("hygiene_ratio_limit", 5.0) or 0.0),
        hygiene_forbid_suffixes=[
            str(item)
            for item in (engine_cfg.get("hygiene_forbid_suffixes") or [])
            if str(item).strip()
        ]
        or None,
        verify_budget_seconds=float(engine_cfg.get("verify_budget_seconds", 15.0) or 15.0),
        invariant_gate_enabled=invariant_gate_enabled,
        provenance_tracker=provenance_tracker,
        provenance_autofill_missing=provenance_autofill_missing,
        carto_gate_mode=str(engine_cfg.get("carto_gate_mode", "warn")),
        carto_critic_enabled=bool(engine_cfg.get("carto_critic_enabled", False)),
    )
    registry = build_default_registry()
    tool_surface = _resolve_tool_surface(engine_cfg, engine_overrides)
    is_full = tool_surface == "full"

    def _cfg_or(key: str, default: Any) -> Any:
        val = engine_cfg.get(key)
        return default if val is None else val

    skills_include_global = bool(_cfg_or("skills_include_global", is_full))
    skills_max = int(_cfg_or("skills_max", 40 if is_full else 8))
    prompt_include_recipe_catalog = bool(_cfg_or("prompt_include_recipe_catalog", is_full))
    prompt_include_recipe_plan = bool(_cfg_or("prompt_include_recipe_plan", is_full))
    recipe_miss_hint = bool(_cfg_or("recipe_miss_hint", is_full))
    recipe_soft_hint_enabled = bool(_cfg_or("recipe_soft_hint_enabled", is_full))
    auto_extract_min_goal_chars = int(_cfg_or("auto_extract_min_goal_chars", 1200))
    auto_extract_requirements = _resolve_auto_extract_mode(engine_cfg, is_full=is_full)
    if is_full:
        max_repairs = int(_cfg_or("max_repairs", 4))
    else:
        ov_repairs = (engine_overrides or {}).get("max_repairs")
        if ov_repairs is not None:
            max_repairs = int(ov_repairs)
        elif engine_cfg.get("slim_max_repairs") is not None:
            max_repairs = int(engine_cfg["slim_max_repairs"])
        else:
            # W6-1：slim 模式默认关闭 execute_code 内部隐式 auto_repair（traceback 直接回主循环），
            # 仅当 engine_overrides["max_repairs"] 或 engine_cfg["slim_max_repairs"] 显式提供时开启。
            max_repairs = 0

    # 子代理默认关：它是真金白银的 token，不该偷偷开。关掉时把工具从表里
    # **剔除**而不是留着报错——留着模型会白花一轮去调一个不可用的工具。
    # slim 面下除非显式通过 engine_overrides / subagent_in_slim / high_assurance 开启，
    # 否则不自动塞入 delegate，避免旧本地配置中的 subagent_enabled 撑破瘦身工具面。
    raw_subagent_enabled = bool(engine_cfg.get("subagent_enabled", False))
    if is_full:
        subagent_enabled = raw_subagent_enabled
    else:
        subagent_enabled = raw_subagent_enabled and (
            bool((engine_overrides or {}).get("subagent_enabled"))
            or bool(engine_cfg.get("subagent_in_slim", False))
            or profile.name == "high_assurance"
        )
    if not subagent_enabled:
        registry = registry.subset([name for name in registry.names() if name != "delegate"])
    # 双复核同理：默认关。关掉时 assertion_check / review_result 都不进工具表，
    # 免得模型把“没开”当成“工具坏了”反复重试（W5 的 token 是翻倍的）。
    review_enabled = bool(engine_cfg.get("review_enabled", False))
    if not review_enabled:
        registry = registry.subset([name for name in registry.names() if name not in REVIEW_TOOL_NAMES])
    # 模块 C 专家原语聚合工具（默认开；关闭时从工具表剔除避免模型误调用）
    primitives_enabled = bool(engine_cfg.get("primitives_enabled", True))
    if not primitives_enabled:
        registry = registry.subset([name for name in registry.names() if name != "run_primitive"])

    if not is_full:
        hidden_tools: set[str] = set()
        if not bool(engine_cfg.get("templates_in_agent_tools", False)):
            hidden_tools |= set(TEMPLATE_TOOL_NAMES)
        if not bool(engine_cfg.get("skills_tool_always", False)):
            from ..skills.catalog import discover_skills

            if not discover_skills(ws, include_global=skills_include_global):
                hidden_tools.add("run_skill")
        if not bool(engine_cfg.get("advanced_map_tools", False)) and not _workspace_has_aprx(ws):
            hidden_tools |= set(ADVANCED_MAP_TOOL_NAMES)
        raw_ask_user = engine_cfg.get("ask_user_enabled")
        ask_user_enabled = (plan_gate is not None) if raw_ask_user is None else bool(raw_ask_user)
        if not ask_user_enabled:
            hidden_tools.add("ask_user")
        if not bool(engine_cfg.get("web_search_enabled", False)):
            hidden_tools.add("web_search")
        if hidden_tools:
            registry = registry.subset([name for name in registry.names() if name not in hidden_tools])
    else:
        if engine_cfg.get("ask_user_enabled") is False:
            registry = registry.subset([name for name in registry.names() if name != "ask_user"])

    # 外部 MCP Client（P3-2）：默认零开销——没有 mcp_servers.json 时不 import、
    # 不起子进程、不向 registry 增加任何工具；有配置时逐 server 隔离发现并挂入。
    mcp_manager: Any = None
    if bool(engine_cfg.get("mcp_client_enabled", True)):
        from ..mcp.client import MCPClientManager, load_mcp_server_configs

        mcp_configs = load_mcp_server_configs(ws, config_path=engine_cfg.get("mcp_config_path"))
        if mcp_configs:
            mcp_manager = MCPClientManager(mcp_configs)
            try:
                mcp_manager.discover_tools()
                for mcp_tool in mcp_manager.build_engine_tools():
                    registry.register(mcp_tool)
            except Exception as exc:
                logger.warning("MCP client 工具发现失败（已隔离，不阻断引擎）: %s", exc)

    context = EngineContext(
        workspace=ws,
        catalog=catalog,
        code_runner=code_runner,
        recipes=recipes,
        templates=templates,
        verifier=verifier,
        output_dir=ws / "output",
        backup_dir=Path(engine_cfg.get("backup_dir", ws / ".gis_agent" / "backups")),
        auto_backup=bool(engine_cfg.get("auto_backup_destructive", True)),
        exec_timeout=exec_timeout,
        max_exec_timeout=max_exec_timeout,
        # S5-B：run_recipe 缺的必填参数按契约自动绑定（唯一定位才填）。
        recipe_autobind=bool(engine_cfg.get("recipe_autobind", True)),
        recipe_soft_hint_enabled=recipe_soft_hint_enabled,
        skills_include_global=skills_include_global,
        provenance=provenance_tracker,
        provenance_autofill_missing=provenance_autofill_missing,
        write_once_guard=bool(engine_cfg.get("write_once_guard", False)),
        provenance_append_only_guard=bool(engine_cfg.get("provenance_append_only_guard", False)),
        permission_mode=permission_mode,
        workspace_jail=workspace_jail,
        permission_gate=permission_gate,
        hooks=hooks,
    )
    if mcp_manager is not None:
        context.extra["mcp_manager"] = mcp_manager

    loop_config = LoopConfig(
        max_turns=int(engine_cfg.get("max_turns", 60)),
        max_repairs=max_repairs,
        max_repair_seconds=min(
            float(engine_cfg.get("max_repair_seconds", 120.0) or 120.0),
            exec_timeout,
        ),
        distill_after_success=str(engine_cfg.get("distill_after_success", "suggest") or "suggest"),
        exec_timeout=exec_timeout,
        max_exec_timeout=max_exec_timeout,
        stall_abort_rounds=int(engine_cfg.get("stall_abort_rounds", 3) or 3),
        stall_novel_exec_grace=int(
            20 if engine_cfg.get("stall_novel_exec_grace") is None else engine_cfg.get("stall_novel_exec_grace")
        ),
        skills_max=max(1, skills_max),
        skills_include_global=skills_include_global,
        prompt_include_recipe_catalog=prompt_include_recipe_catalog,
        prompt_include_recipe_plan=prompt_include_recipe_plan,
        recipe_miss_hint=recipe_miss_hint,
        auto_extract_min_goal_chars=auto_extract_min_goal_chars,
        tool_surface=tool_surface,
        tool_protocol=str(engine_cfg.get("tool_protocol", "auto")),
        context_soft_limit_tokens=int(engine_cfg.get("context_soft_limit_tokens", 120_000)),
        image_token_cost=int(engine_cfg.get("image_token_cost", 1_500)),
        compact_hysteresis=float(engine_cfg.get("compact_hysteresis", 1.2)),
        compact_min_messages=int(engine_cfg.get("compact_min_messages", 8)),
        max_diagnosis_turns=int(engine_cfg.get("exploration_turn_budget", 3)),
        escalate_after_failures=int(engine_cfg.get("escalate_after_failures", 2)),
        run_deadline_seconds=_resolve_run_deadline(engine_cfg, engine_overrides),
        report_enabled=bool(engine_cfg.get("report_enabled", True)),
        invariant_gate_enabled=invariant_gate_enabled,
        provenance_autofill_missing=provenance_autofill_missing,
        primitives_enabled=primitives_enabled,
        review_enabled=review_enabled,
        review_block_on_fail=bool(engine_cfg.get("review_block_on_fail", False)),
        review_require_before_finish=bool(engine_cfg.get("review_require_before_finish", True)),
        # 每步断言（S3-B）：只建议不拦截；置 false 即零开销。
        step_verdict_enabled=bool(engine_cfg.get("step_verdict_enabled", True)),
        # 账本的「不算新证据」规则（DAIR-467）：默认规则之外再追加配置里的正则。
        progress_ignore_patterns=tuple(
            str(item) for item in (engine_cfg.get("progress_ignore_patterns") or ())
        ),
        progress_ignore_defaults=bool(engine_cfg.get("progress_ignore_defaults", True)),
        # DAIR-565 §1.5：model_proof 随 run 落盘（profile/lane/best_of_n/effort）。
        model_proof=profile.model_proof(),
        permission_mode=permission_mode,
        workspace_jail=workspace_jail,
        verbose=verbose,
    )

    # 数据目录后台预热器：``refresh_catalog=False``（启动不阻塞）时用它，
    # 与首轮模型调用重叠；``catalog_query`` 首次用到目录时会等它完成。
    from ..datacatalog.prewarm import CatalogPrewarmer

    prewarmer: Any = None
    if not refresh_catalog:
        prewarmer = CatalogPrewarmer(catalog=catalog, code_runner=code_runner, workspace=ws)
        context.extra["prewarmer"] = prewarmer

    loop = AgentLoop(
        workspace=ws,
        llm_client=llm,
        registry=registry,
        context=context,
        code_runner=code_runner,
        catalog=catalog,
        verifier=verifier,
        recipes=recipes,
        config=loop_config,
        on_event=on_event,
        auto_extract_requirements=auto_extract_requirements,
        catalog_prewarmer=prewarmer,
        plan_gate=plan_gate,
        provenance_tracker=provenance_tracker,
        permission_gate=permission_gate,
        hooks=hooks,
    )
    context.state = loop.state  # updated per run in loop.run

    if subagent_enabled or review_enabled:
        from .subagent import SubAgentRunner

        # 一个 runner 同时承载 delegate 与双复核：两者计数独立，共享同一个父 loop。
        subagent_runner = SubAgentRunner(
            loop,
            max_per_run=int(engine_cfg.get("subagent_max_per_run", 3)),
            max_turns=int(engine_cfg.get("subagent_max_turns", 30)),
            timeout_seconds=float(engine_cfg.get("subagent_timeout_seconds", 900)),
            exec_timeout_seconds=float(engine_cfg.get("subagent_exec_timeout_seconds", 300)),
            result_max_chars=int(engine_cfg.get("subagent_result_max_chars", 4000)),
            max_reviews_per_run=int(engine_cfg.get("review_max_per_run", 1)),
            review_max_turns=int(engine_cfg.get("review_max_turns", 20)),
            review_timeout_seconds=float(engine_cfg.get("review_timeout_seconds", 600)),
            review_exec_timeout_seconds=float(engine_cfg.get("review_exec_timeout_seconds", 300)),
        )
        # 工具 handler 在调用时才取工厂，所以可以在 loop 建好后再挂
        if subagent_enabled:
            context.extra["subagent_factory"] = subagent_runner.run
            context.extra["subagent_runner"] = subagent_runner
            logger.info(
                "subagent enabled (max_per_run=%s, max_turns=%s)",
                subagent_runner.max_per_run,
                subagent_runner.max_turns,
            )
        if review_enabled:
            context.extra["review_factory"] = subagent_runner.run_review
            logger.info(
                "second review enabled (max_per_run=%s, max_turns=%s)",
                subagent_runner.max_reviews_per_run,
                subagent_runner.review_max_turns,
            )

    bundle = EngineBundle(
        loop=loop,
        llm=llm,
        catalog=catalog,
        code_runner=code_runner,
        recipes=recipes,
        templates=templates,
        verifier=verifier,
        context=context,
        workspace=ws,
        prewarmer=prewarmer,
        mcp_manager=mcp_manager,
    )

    if refresh_catalog:
        timer = StageTimer("catalog.refresh")
        try:
            existing_roots = _candidate_data_roots(ws)
            if existing_roots:
                # ``workspace=``：落库前把路径归一成工作区相对写法（DAIR-335）。
                # 漏了它就是「预热写相对、任务启动写绝对」两份记录并存的根因
                # （web 任务每条都走 refresh_catalog=True）。
                stats = do_refresh(
                    catalog, existing_roots, code_runner, workspace=ws, force=False
                )
                logger.info("catalog refreshed: %s", stats)
                timer.done(
                    discovered=stats.discovered,
                    scanned=stats.scanned,
                    skipped=stats.skipped,
                )
            else:
                timer.done(roots=0)
        except Exception as exc:
            timer.done(error=str(exc)[:60])
            logger.warning("catalog refresh failed (continuing): %s", exc)
        _total.done(refresh=True)
        return bundle

    _total.done(refresh=False, prewarm="deferred")
    return bundle


def _candidate_data_roots(workspace: Path) -> list[str]:
    """Find likely data roots, supporting both repo-root and workspace layouts."""
    candidates = [
        workspace / "input",
        workspace / "workspace" / "input",
        workspace / "data",
        workspace / "output",
        workspace / "workspace" / "output",
    ]
    roots = [str(p) for p in candidates if p.exists()]
    if roots:
        return roots
    # Fall back to the workspace itself so ad-hoc layouts still work.
    return [str(workspace)]
