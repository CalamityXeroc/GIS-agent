# -*- coding: utf-8 -*-
"""GISagent MCP Server（纯标准库 stdio JSON-RPC 2.0 + 6 个受控高价值工具）。

红线：**绝不注册或暴露裸 ``execute_code``**；写文件输出路径必须落在 workspace
之内；``initialize`` / ``tools/list`` 不触发 LLM 调用，也不冷启动 ArcGIS Pro
（``DualEngineRunner`` / 数据目录 / 模板库 / trace 全部按需惰性装配）。
"""

from __future__ import annotations

import copy
import logging
import sys
import time
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any, Mapping

from .protocol import (
    INTERNAL_ERROR,
    INVALID_PARAMS,
    INVALID_REQUEST,
    JSONRPCError,
    METHOD_NOT_FOUND,
    MCP_PROTOCOL_VERSION,
    SUPPORTED_PROTOCOL_VERSIONS,
    decode_message,
    encode_message,
    format_tool_result,
    make_error,
    make_result,
)

logger = logging.getLogger(__name__)

#: 精选暴露的 6 个受控高价值工具（**不含 execute_code**）。
EXPOSED_MCP_TOOLS: tuple[str, ...] = (
    "catalog_query",
    "forensics_audit",
    "run_primitive",
    "verify_invariants",
    "create_publication_map",
    "run_template",
)


def _server_version() -> str:
    try:
        from importlib.metadata import version

        return version("gis-task-cli")
    except Exception:
        return "0.8.0"


def _tool_def(
    name: str,
    description: str,
    properties: dict[str, Any],
    *,
    required: tuple[str, ...] = (),
    read_only: bool = False,
) -> dict[str, Any]:
    schema: dict[str, Any] = {"type": "object", "properties": properties}
    if required:
        schema["required"] = list(required)
    return {
        "name": name,
        "description": description,
        "inputSchema": schema,
        "annotations": {"readOnlyHint": bool(read_only)},
    }


_TOOL_DEFINITIONS: tuple[dict[str, Any], ...] = (
    _tool_def(
        "catalog_query",
        "查询工作区数据目录（路径/类型/坐标系/要素数/字段/来源许可）；可选先刷新目录。",
        {
            "refresh": {"type": "boolean", "description": "是否先重新扫描工作区数据目录（默认 false）"},
            "kind": {"type": "string", "description": "类型过滤：vector/feature_class/raster/table/project/gdb"},
            "search": {"type": "string", "description": "关键词（匹配名称或路径）"},
            "limit": {"type": "integer", "description": "返回条数上限（默认 20，最大 200）", "minimum": 1, "maximum": 200},
        },
        read_only=True,
    ),
    _tool_def(
        "forensics_audit",
        "对工作区输入数据执行强制空间体检（CRS 谎言/缺失、混合单位台账、拓扑重叠等）并返回完整报告。",
        {
            "input_dir": {"type": "string", "description": "可选：输入目录（相对 workspace，默认 workspace/input）"},
            "max_seconds_per_file": {"type": "number", "description": "单文件体检时间上限秒（默认 5.0）"},
            "save": {"type": "boolean", "description": "是否落盘 .gis_agent/forensics.json（默认 true）"},
        },
        read_only=True,
    ),
    _tool_def(
        "run_primitive",
        "调用模块 C 确定性 GIS 专家原语：action=list 列全部、describe 查签名、run 执行单个原语。",
        {
            "action": {"type": "string", "enum": ["list", "describe", "run"], "default": "run", "description": "动作（默认 run）"},
            "name": {"type": "string", "description": "原语函数名或 primitive_id（describe/run 必填）"},
            "params": {"type": "object", "description": "原语关键字参数（run 用；输出路径必须落在 workspace/output 内）"},
            "overwrite": {"type": "boolean", "description": "允许覆盖已有 output 产出（默认 false）"},
            "cross_check": {"type": "boolean", "description": "是否启用双引擎交叉校验（默认 false）"},
            "engine": {"type": "string", "enum": ["auto", "fast_geo", "scipy_pure", "arcpy"], "default": "auto"},
            "timeout_seconds": {"type": "number", "description": "执行超时秒（默认 120）"},
        },
    ),
    _tool_def(
        "verify_invariants",
        "执行空间物理与守恒硬门禁（run_invariant_audit），可选附带地图合规检查/合规边车摘要。",
        {
            "max_topo_seconds": {"type": "number", "description": "拓扑检查时间上限秒（默认 2.0）"},
            "map_path": {"type": "string", "description": "可选：成图路径（读取同名 .compliance.json 边车重算合规结论）"},
            "layers": {"type": "array", "items": {"type": "string"}, "description": "可选：参与合规检查的图层路径"},
            "approval_number": {"type": "string", "description": "可选：已取得的审图号"},
            "watermark": {"type": "string", "description": "可选：未送审/内部使用水印文字"},
            "audience": {"type": "string", "enum": ["public", "internal"], "description": "用途：public 对外（默认）/ internal 内部"},
            "rules_path": {"type": "string", "description": "可选：自定义合规规则库 YAML 路径（workspace 内）"},
        },
        read_only=True,
    ),
    _tool_def(
        "create_publication_map",
        "无头出版级制图（模块 D）：传图层与 output_path，默认 backend=python，返回 PNG/.spec.json/H1–H14 门禁/合规边车。",
        {
            "layers": {"type": "array", "items": {"type": "string"}, "description": "至少一个图层路径（workspace 内）"},
            "output_path": {"type": "string", "description": "成图输出路径（workspace 内，如 output/map.png）"},
            "title": {"type": "string"},
            "theme": {"type": "string"},
            "region": {"type": "string"},
            "scale": {"type": "string"},
            "purpose": {"type": "string"},
            "medium": {"type": "string"},
            "orientation": {"type": "string"},
            "legend_labels": {"type": "array", "items": {"type": "string"}},
            "style_profile": {"type": "string"},
            "field": {"type": "string", "description": "分级/分类字段"},
            "name": {"type": "string"},
            "mode": {"type": "string", "description": "渲染模式（unique/graduated 等）"},
            "explicit_bounds": {"type": "array", "items": {"type": "number"}},
            "class_bounds": {"type": "array", "items": {"type": "number"}},
            "classification": {"type": "string"},
            "color_ramp": {"type": "string"},
            "category_names": {"type": "array", "items": {"type": "string"}},
            "category_colors": {"type": "array", "items": {"type": "string"}},
            "category_order": {"type": "array", "items": {"type": "string"}},
            "legend_title": {"type": "string"},
            "map_kind": {"type": "string"},
            "note": {"type": "string"},
            "approval_number": {"type": "string"},
            "watermark": {"type": "string"},
            "audience": {"type": "string", "enum": ["public", "internal"]},
            "overlay": {"type": "object"},
            "overrides": {"type": "object"},
            "fields": {"type": "array", "items": {"type": "string"}},
            "backend": {"type": "string", "enum": ["auto", "arcpy", "python"], "default": "python"},
            "timeout_seconds": {"type": "number", "description": "制图超时秒（默认 900）"},
        },
        required=("layers", "output_path"),
    ),
    _tool_def(
        "run_template",
        "民生模板：action=list 列出模板与可运行后端；action=run 按 manifest 跑配方链并逐步断言。",
        {
            "action": {"type": "string", "enum": ["list", "run"], "default": "run", "description": "动作（默认 run）"},
            "query": {"type": "string", "description": "action=list 时的关键词过滤"},
            "template_id": {"type": "string", "description": "模板 id（action=run 必填）"},
            "data": {"type": "object", "description": "输入名 → 路径/值"},
            "output_dir": {"type": "string", "description": "可选：产物目录（workspace 内）"},
            "timeout_seconds": {"type": "number", "description": "每步执行超时秒"},
        },
    ),
)

_TOOL_DEF_BY_NAME: dict[str, dict[str, Any]] = {item["name"]: item for item in _TOOL_DEFINITIONS}

#: create_publication_map 透传给 engine create_map 的参数白名单。
_MAP_PASSTHROUGH_KEYS: tuple[str, ...] = (
    "title", "theme", "region", "scale", "purpose", "medium", "orientation",
    "legend_labels", "style_profile", "field", "name", "mode", "explicit_bounds",
    "class_bounds", "classification", "color_ramp", "category_names", "category_colors",
    "category_order", "legend_title", "map_kind", "note", "approval_number",
    "watermark", "audience", "overlay", "overrides", "fields", "table_summary",
    "peer_specs", "timeout_seconds", "backend",
)

_OUTPUT_PARAM_PREFIXES = ("out_", "dst_", "aligned_")


def list_tool_schemas() -> list[dict[str, Any]]:
    """返回 6 个暴露工具的 ``{name, description, inputSchema, annotations}`` 清单。"""
    return copy.deepcopy(list(_TOOL_DEFINITIONS))


def _clamp_int(value: Any, low: int, high: int, default: int) -> int:
    try:
        num = int(value)
    except (TypeError, ValueError):
        return default
    return max(low, min(high, num))


def _clamp_float(value: Any, low: float, high: float, default: float) -> float:
    try:
        num = float(value)
    except (TypeError, ValueError):
        return default
    return max(low, min(high, num))


def _observation(
    ok: bool,
    summary: str,
    *,
    data: Any = None,
    artifacts: list[str] | None = None,
    error: Any = None,
    hint: str = "",
) -> dict[str, Any]:
    if isinstance(error, dict):
        err: dict[str, Any] | None = dict(error)
    elif error:
        err = {"type": "Error", "message": str(error)}
    else:
        err = None
    return {
        "ok": bool(ok),
        "summary": str(summary),
        "data": data if data is not None else {},
        "artifacts": [str(item) for item in (artifacts or [])],
        "error": err,
        "hint": str(hint or ""),
    }


def _from_observation(obs: Any) -> dict[str, Any]:
    return _observation(
        bool(getattr(obs, "ok", False)),
        str(getattr(obs, "summary", "") or ""),
        data=getattr(obs, "data", None),
        artifacts=list(getattr(obs, "artifacts", None) or []),
        error=getattr(obs, "error", None),
        hint=str(getattr(obs, "hint", "") or ""),
    )


class GISAgentMCPServer:
    """标准 MCP stdio 服务端：协议握手 + 6 个受控工具 + 全量 trace。"""

    def __init__(
        self,
        workspace: str | Path,
        *,
        config_path: str | Path | None = None,
        trace_session_id: str | None = None,
        code_runner: Any = None,
    ) -> None:
        self.workspace = Path(workspace).expanduser().resolve()
        self.config_path = Path(config_path).expanduser() if config_path else None
        self.trace_session_id = str(trace_session_id or self._default_session_id())
        self._code_runner = code_runner
        self._catalog: Any = None
        self._recorder: Any = None
        self._recipes: Any = None
        self._templates: Any = None
        self._registry: Any = None
        self._closed = False

    # ------------------------------------------------------------ lazy wiring
    @staticmethod
    def _default_session_id() -> str:
        return f"{datetime.now().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:8]}"

    @property
    def trace_path(self) -> Path:
        return self.workspace / ".gis_agent" / "traces" / f"mcp_{self.trace_session_id}.jsonl"

    def _get_catalog(self) -> Any:
        if self._catalog is None:
            from ..datacatalog.store import Catalog

            self._catalog = Catalog(self.workspace / ".gis_agent" / "catalog.db")
        return self._catalog

    def _get_recorder(self) -> Any:
        if self._recorder is None:
            from ..trace.recorder import RunRecorder

            self._recorder = RunRecorder(
                f"mcp_{self.trace_session_id}",
                self.workspace / ".gis_agent" / "traces",
            )
        return self._recorder

    def _get_code_runner(self) -> Any:
        if self._code_runner is None:
            from ..runtime.router import DualEngineRunner

            self._code_runner = DualEngineRunner(
                workspace=self.workspace,
                state_dir=self.workspace / ".gis_agent" / "kernel",
                exec_timeout=120.0,
                prefer_fast_geo=True,
            )
        return self._code_runner

    def _get_recipes(self) -> Any:
        if self._recipes is None:
            from ..recipes.store import RecipeLibrary

            library = RecipeLibrary(
                user_dir=self.workspace / "recipes",
                code_runner=self._get_code_runner(),
                catalog=self._get_catalog(),
            )
            library.load()
            self._recipes = library
        return self._recipes

    def _get_templates(self) -> Any:
        if self._templates is None:
            from ..templates.store import TemplateLibrary

            library = TemplateLibrary(
                user_dir=self.workspace / "templates",
                recipes=self._get_recipes(),
                code_runner=self._get_code_runner(),
            )
            library.load()
            self._templates = library
        return self._templates

    def _get_registry(self) -> Any:
        if self._registry is None:
            from ..engine.tools import build_default_registry

            self._registry = build_default_registry()
        return self._registry

    def _light_context(self) -> Any:
        from ..engine.tools import EngineContext

        return EngineContext(workspace=self.workspace, output_dir=self.workspace / "output")

    def _engine_context(self) -> Any:
        from ..engine.tools import EngineContext

        return EngineContext(
            workspace=self.workspace,
            catalog=self._get_catalog(),
            code_runner=self._get_code_runner(),
            recipes=self._get_recipes(),
            templates=self._get_templates(),
            recorder=self._get_recorder(),
            output_dir=self.workspace / "output",
            exec_timeout=120.0,
            write_once_guard=True,
        )

    def _record(self, event: str, payload: dict[str, Any], *, duration_ms: int = 0) -> None:
        try:
            self._get_recorder().record(event, payload, duration_ms=duration_ms)
        except Exception:  # trace 失败绝不拖垮工具调用
            logger.debug("mcp trace record failed: %s", event, exc_info=True)

    # ---------------------------------------------------------------- paths
    def _resolve_ws_path(self, raw: Any, *, label: str = "path", must_exist: bool = False) -> Path:
        text = str(raw or "").strip()
        if not text:
            raise ValueError(f"{label} 不能为空")
        candidate = Path(text).expanduser()
        resolved = candidate.resolve() if candidate.is_absolute() else (self.workspace / candidate).resolve()
        if resolved != self.workspace and self.workspace not in resolved.parents:
            raise ValueError(f"{label} 必须位于 workspace 内: {text!r}")
        if must_exist and not resolved.exists():
            raise ValueError(f"{label} 不存在: {text!r}")
        return resolved

    def _path_error(self, exc: ValueError, *, output: bool = False) -> dict[str, Any]:
        return _observation(
            False,
            str(exc),
            error={"type": "OutputPathViolation" if output else "PathViolation", "message": str(exc)},
        )

    # ------------------------------------------------------------- protocol
    def tool_schemas(self) -> list[dict[str, Any]]:
        return list_tool_schemas()

    def _initialize_result(self, params: Mapping[str, Any]) -> dict[str, Any]:
        requested = str(params.get("protocolVersion") or "").strip()
        version = requested if requested in SUPPORTED_PROTOCOL_VERSIONS else MCP_PROTOCOL_VERSION
        return {
            "protocolVersion": version,
            "capabilities": {"tools": {"listChanged": False}},
            "serverInfo": {"name": "gisagent-mcp", "version": _server_version()},
        }

    def handle_request(self, message: Mapping[str, Any]) -> dict[str, Any] | None:
        if not isinstance(message, Mapping):
            return make_error(None, INVALID_REQUEST, "Invalid Request: message must be a JSON object")
        is_notification = "id" not in message
        req_id = message.get("id")
        method = message.get("method")
        if message.get("jsonrpc") not in (None, "2.0"):
            return None if is_notification else make_error(
                req_id, INVALID_REQUEST, "Invalid Request: jsonrpc must be '2.0'"
            )
        if not isinstance(method, str) or not method.strip():
            return None if is_notification else make_error(
                req_id, INVALID_REQUEST, "Invalid Request: method is required"
            )
        method = method.strip()
        if method == "notifications/initialized":
            return None
        if method.startswith("notifications/"):
            return None
        params = message.get("params")
        if params is None:
            params = {}
        if not isinstance(params, Mapping):
            return None if is_notification else make_error(
                req_id, INVALID_PARAMS, "Invalid params: params must be a JSON object"
            )
        if method == "initialize":
            result = self._initialize_result(params)
            return None if is_notification else make_result(req_id, result)
        if method == "ping":
            return None if is_notification else make_result(req_id, {})
        if method == "tools/list":
            return None if is_notification else make_result(req_id, {"tools": self.tool_schemas()})
        if method == "tools/call":
            if is_notification:
                self._dispatch_tools_call(None, params, notify_only=True)
                return None
            return self._dispatch_tools_call(req_id, params)
        if is_notification:
            return None
        return make_error(req_id, METHOD_NOT_FOUND, f"Method not found: {method}")

    def _dispatch_tools_call(
        self,
        req_id: Any,
        params: Mapping[str, Any],
        *,
        notify_only: bool = False,
    ) -> dict[str, Any] | None:
        raw_name = params.get("name")
        if not isinstance(raw_name, str) or not raw_name.strip():
            if notify_only:
                return None
            return make_error(req_id, INVALID_PARAMS, "Invalid params: tool name is required")
        name = raw_name.strip()
        arguments = params.get("arguments")
        if arguments is None:
            arguments = {}
        if not isinstance(arguments, Mapping):
            if notify_only:
                return None
            return make_error(req_id, INVALID_PARAMS, "Invalid params: arguments must be a JSON object")
        args = dict(arguments)
        started = time.perf_counter()
        self._record("mcp_tool_call", {"tool": name, "args": args})
        if name not in EXPOSED_MCP_TOOLS:
            duration_ms = int((time.perf_counter() - started) * 1000)
            message = f"工具未暴露或不存在: {name}"
            error = {"type": "ToolNotExposed", "message": message, "allowed": list(EXPOSED_MCP_TOOLS)}
            self._record(
                "mcp_tool_result",
                {"tool": name, "ok": False, "summary": message, "artifacts": [], "error": error, "duration_ms": duration_ms},
                duration_ms=duration_ms,
            )
            if notify_only:
                return None
            return make_error(req_id, INVALID_PARAMS, message, data={"isError": True, **error})
        try:
            obs = self._dispatch_tool(name, args)
        except Exception as exc:
            logger.exception("mcp tool %s crashed", name)
            obs = _observation(False, f"工具 {name} 内部异常: {exc}", error={"type": type(exc).__name__, "message": str(exc)})
        duration_ms = int((time.perf_counter() - started) * 1000)
        self._record(
            "mcp_tool_result",
            {
                "tool": name,
                "ok": obs["ok"],
                "summary": obs["summary"],
                "artifacts": obs["artifacts"],
                "error": obs["error"],
                "duration_ms": duration_ms,
            },
            duration_ms=duration_ms,
        )
        if notify_only:
            return None
        return make_result(req_id, format_tool_result(obs, summary=obs["summary"], is_error=not obs["ok"]))

    def _dispatch_tool(self, name: str, args: dict[str, Any]) -> dict[str, Any]:
        handler = {
            "catalog_query": self._tool_catalog_query,
            "forensics_audit": self._tool_forensics_audit,
            "run_primitive": self._tool_run_primitive,
            "verify_invariants": self._tool_verify_invariants,
            "create_publication_map": self._tool_create_publication_map,
            "run_template": self._tool_run_template,
        }[name]
        return handler(args)

    # ---------------------------------------------------------------- tools
    def _tool_catalog_query(self, args: dict[str, Any]) -> dict[str, Any]:
        refresh = bool(args.get("refresh", False))
        kind = str(args.get("kind") or "").strip() or None
        search = str(args.get("search") or "").strip()
        limit = _clamp_int(args.get("limit", 20), 1, 200, 20)
        refresh_stats: dict[str, Any] | None = None
        if refresh:
            from ..datacatalog.prewarm import candidate_roots
            from ..datacatalog.scanner import refresh_catalog

            try:
                stats = refresh_catalog(
                    self._get_catalog(),
                    candidate_roots(self.workspace),
                    self._get_code_runner(),
                    workspace=self.workspace,
                )
            except Exception as exc:
                return _observation(False, f"数据目录刷新失败: {exc}", error={"type": type(exc).__name__, "message": str(exc)})
            refresh_stats = {
                key: getattr(stats, key)
                for key in ("discovered", "scanned", "skipped", "removed", "merged", "errors", "kernel_unavailable")
            }
        try:
            catalog = self._get_catalog()
            records = catalog.list_datasets(kind=kind, name_like=search or None, limit=limit)
            counts = catalog.counts()
        except Exception as exc:
            return _observation(False, f"数据目录查询失败: {exc}", error={"type": type(exc).__name__, "message": str(exc)})
        from ..datacatalog.summary import record_to_dict

        matches = [record_to_dict(record) for record in records]
        summary = f"数据目录查询：{len(matches)} 条匹配"
        if kind:
            summary += f"（kind={kind}）"
        if search:
            summary += f"（关键词: {search}）"
        if refresh_stats is not None:
            summary += f"；刷新 scanned={refresh_stats.get('scanned')} skipped={refresh_stats.get('skipped')}"
            if refresh_stats.get("kernel_unavailable"):
                summary += f"（{refresh_stats['kernel_unavailable']}）"
        return _observation(
            True,
            summary,
            data={"matches": matches, "counts": counts, "refresh": refresh_stats},
        )

    def _tool_forensics_audit(self, args: dict[str, Any]) -> dict[str, Any]:
        input_dir: Path | None = None
        raw_dir = args.get("input_dir")
        if raw_dir not in (None, ""):
            try:
                input_dir = self._resolve_ws_path(raw_dir, label="input_dir", must_exist=True)
            except ValueError as exc:
                return self._path_error(exc)
        max_seconds = _clamp_float(args.get("max_seconds_per_file", 5.0), 0.1, 120.0, 5.0)
        save = bool(args.get("save", True))
        from ..forensics.profiler import run_workspace_forensics

        try:
            report = run_workspace_forensics(
                self.workspace,
                input_dir=input_dir,
                max_seconds_per_file=max_seconds,
                save=save,
            )
        except Exception as exc:
            return _observation(False, f"空间体检失败: {exc}", error={"type": type(exc).__name__, "message": str(exc)})
        data = report.to_dict()
        summary = (
            f"空间体检完成：{len(report.datasets)} 个数据集，"
            f"critical 告警 {len(report.critical_alerts)} 条，跨层告警 {len(report.cross_layer_alerts)} 条"
        )
        return _observation(True, summary, data=data)

    def _validate_primitive_param_paths(self, params: Mapping[str, Any]) -> dict[str, Any] | None:
        for key, value in params.items():
            if not isinstance(value, str):
                continue
            text = value.strip()
            if not text:
                continue
            parts = Path(text.replace("\\", "/")).parts
            looks_path = ".." in parts or "/" in text or "\\" in text or Path(text).is_absolute()
            if not looks_path:
                continue
            candidate = Path(text).expanduser()
            resolved = candidate.resolve() if candidate.is_absolute() else (self.workspace / candidate).resolve()
            if resolved != self.workspace and self.workspace not in resolved.parents:
                output = str(key).strip().lower().startswith(_OUTPUT_PARAM_PREFIXES)
                return _observation(
                    False,
                    f"路径越界：参数 {key}={value!r} 必须位于 workspace 内",
                    error={
                        "type": "OutputPathViolation" if output else "PathViolation",
                        "param": str(key),
                        "path": value,
                        "message": f"path {value!r} must stay inside workspace",
                    },
                )
        return None

    def _tool_run_primitive(self, args: dict[str, Any]) -> dict[str, Any]:
        action = str(args.get("action") or "run").strip().lower()
        if action not in ("list", "describe", "run"):
            return _observation(
                False,
                f"不支持的 action: {action}（可选 list/describe/run）",
                error={"type": "BadArgs", "message": "invalid action"},
            )
        if action == "list":
            obs = self._get_registry().execute("run_primitive", {"name": "list"}, self._light_context())
            return _from_observation(obs)
        name = str(args.get("name") or "").strip()
        if not name:
            return _observation(False, "缺少必填参数 name", error={"type": "BadArgs", "message": "name is required"})
        if action == "describe":
            from ..primitives.registry import format_primitive_help, get_primitive_spec

            spec = get_primitive_spec(name)
            if spec is None:
                return _observation(
                    False,
                    f"未注册的 GIS 专家原语: {name}",
                    error={"type": "UnknownPrimitive", "message": f"Unknown primitive: {name}"},
                )
            return _observation(
                True,
                f"原语说明：{spec.name}",
                data={"spec": spec.to_dict(), "help": format_primitive_help(f"help:{name}")},
            )
        params = args.get("params")
        if params is None:
            params = {}
        if not isinstance(params, Mapping):
            return _observation(
                False,
                "params 必须是 JSON 对象（关键字参数字典）",
                error={"type": "BadArgs", "message": "params must be an object"},
            )
        param_dict = dict(params)
        path_error = self._validate_primitive_param_paths(param_dict)
        if path_error is not None:
            return path_error
        engine_args: dict[str, Any] = {"name": name, "params": param_dict}
        for key in ("overwrite", "cross_check", "engine", "timeout_seconds"):
            if args.get(key) is not None:
                engine_args[key] = args[key]
        obs = self._get_registry().execute("run_primitive", engine_args, self._engine_context())
        return _from_observation(obs)

    def _tool_verify_invariants(self, args: dict[str, Any]) -> dict[str, Any]:
        max_topo = _clamp_float(args.get("max_topo_seconds", 2.0), 0.1, 60.0, 2.0)
        map_path: Path | None = None
        if args.get("map_path") not in (None, ""):
            try:
                map_path = self._resolve_ws_path(args["map_path"], label="map_path")
            except ValueError as exc:
                return self._path_error(exc)
        layers: list[str] = []
        raw_layers = args.get("layers")
        if raw_layers not in (None, ""):
            if isinstance(raw_layers, str):
                raw_layers = [raw_layers]
            if not isinstance(raw_layers, (list, tuple)):
                return _observation(False, "layers 必须是路径数组", error={"type": "BadArgs", "message": "layers must be a list"})
            for item in raw_layers:
                try:
                    layers.append(str(self._resolve_ws_path(item, label="layers")))
                except ValueError as exc:
                    return self._path_error(exc)
        rules_path: str | None = None
        if args.get("rules_path") not in (None, ""):
            try:
                rules_path = str(self._resolve_ws_path(args["rules_path"], label="rules_path", must_exist=True))
            except ValueError as exc:
                return self._path_error(exc)

        from ..review.invariants import run_invariant_audit

        try:
            report = run_invariant_audit(self.workspace, max_topo_seconds=max_topo)
        except Exception as exc:
            return _observation(False, f"不变量审计失败: {exc}", error={"type": type(exc).__name__, "message": str(exc)})
        data = report.to_dict()
        compliance: dict[str, Any] | None = None
        try:
            from ..compliance import check_map
            from ..compliance.facts import catalog_rows_for, context_from_spec
            from ..compliance.store import report_from_sidecar

            if map_path is not None:
                sidecar_report = report_from_sidecar(map_path)
                if sidecar_report is not None:
                    compliance = sidecar_report.to_dict()
                else:
                    compliance = {
                        "status": "no_sidecar",
                        "map_path": str(map_path),
                        "message": "未找到合规边车 .compliance.json",
                    }
            elif layers or any(args.get(key) not in (None, "") for key in ("approval_number", "watermark", "audience", "title")):
                catalog_rows = None
                try:
                    catalog_rows = catalog_rows_for(self._get_catalog(), layers)
                except Exception:
                    catalog_rows = None
                context = context_from_spec(
                    {},
                    layers=layers,
                    catalog_rows=catalog_rows,
                    intent={
                        "title": args.get("title") or "",
                        "approval_number": args.get("approval_number") or "",
                        "watermark": args.get("watermark") or "",
                        "audience": args.get("audience") or "public",
                    },
                )
                compliance = check_map(context, rules_path=rules_path).to_dict()
        except Exception as exc:
            compliance = {"status": "error", "message": str(exc)}
        if compliance is not None:
            data["compliance"] = compliance
        summary = (
            f"不变量审计：{'通过' if report.passed else '未通过'}"
            f"（blocking {len(report.blocking_failures)} 项，advisory {len(report.advisory_warnings)} 项）"
        )
        if compliance is not None and compliance.get("summary"):
            summary += f"；{compliance['summary']}"
        return _observation(bool(report.passed), summary, data=data)

    def _tool_create_publication_map(self, args: dict[str, Any]) -> dict[str, Any]:
        raw_layers = args.get("layers")
        if not isinstance(raw_layers, (list, tuple)) or not raw_layers:
            return _observation(
                False,
                "缺少 layers（至少一个图层路径）",
                error={"type": "BadArgs", "message": "layers is required"},
            )
        layers: list[str] = []
        for item in raw_layers:
            try:
                layers.append(str(self._resolve_ws_path(item, label="layers", must_exist=True)))
            except ValueError as exc:
                return self._path_error(exc)
        raw_output = args.get("output_path")
        if not str(raw_output or "").strip():
            return _observation(False, "缺少 output_path", error={"type": "BadArgs", "message": "output_path is required"})
        try:
            output_path = self._resolve_ws_path(raw_output, label="output_path")
        except ValueError as exc:
            return self._path_error(exc, output=True)
        backend = str(args.get("backend") or "python").strip().lower()
        if backend not in ("auto", "arcpy", "python"):
            return _observation(
                False,
                f"不支持的 backend: {backend}（可选 auto/arcpy/python）",
                error={"type": "BadArgs", "message": f"backend={backend!r}"},
            )
        output_path.parent.mkdir(parents=True, exist_ok=True)
        engine_args: dict[str, Any] = {
            "layers": layers,
            "output_path": str(output_path),
            "backend": backend,
        }
        for key in _MAP_PASSTHROUGH_KEYS:
            if key in ("backend",):
                continue
            if key in args and args[key] is not None:
                engine_args[key] = args[key]

        obs = self._get_registry().execute("create_map", engine_args, self._engine_context())
        payload = dict(obs.data) if isinstance(obs.data, dict) else {}
        artifacts = [str(item) for item in (obs.artifacts or [])]
        output = str(payload.get("output") or output_path)
        spec_path = payload.get("spec_path")
        if not spec_path:
            candidate_spec = Path(output).with_suffix(".spec.json")
            spec_path = str(candidate_spec) if candidate_spec.is_file() else None
        if spec_path and str(spec_path) not in artifacts:
            artifacts.append(str(spec_path))
        try:
            from ..compliance.store import sidecar_path

            compliance_candidate = sidecar_path(output)
        except Exception:
            compliance_candidate = Path(output).with_name(Path(output).stem + ".compliance.json")
        compliance_path = payload.get("compliance_sidecar")
        if not compliance_path and compliance_candidate.is_file():
            compliance_path = str(compliance_candidate)
        if compliance_path and str(compliance_path) not in artifacts:
            artifacts.append(str(compliance_path))
        hard_qc = payload.get("hard_qc") if isinstance(payload.get("hard_qc"), dict) else {}
        gate = {
            "passed": payload.get("passed"),
            "status": payload.get("status"),
            "hard_failed_ids": payload.get("hard_failed_ids") or hard_qc.get("failed_ids") or [],
            "remaining_defects": payload.get("remaining_defects") or [],
            "hard_qc": hard_qc,
        }
        data = {
            "output": output,
            "spec_path": spec_path,
            "compliance_path": compliance_path,
            "passed": payload.get("passed"),
            "status": payload.get("status"),
            "hard_qc": hard_qc,
            "gate": gate,
            "compliance": payload.get("compliance") or {},
            "result": payload,
        }
        return _observation(
            bool(obs.ok),
            str(obs.summary or ""),
            data=data,
            artifacts=artifacts,
            error=obs.error,
            hint=str(obs.hint or ""),
        )

    def _tool_run_template(self, args: dict[str, Any]) -> dict[str, Any]:
        action = str(args.get("action") or "run").strip().lower()
        if action not in ("list", "run"):
            return _observation(
                False,
                f"不支持的 action: {action}（可选 list/run）",
                error={"type": "BadArgs", "message": "invalid action"},
            )
        if action == "list":
            query = str(args.get("query") or "").strip()
            obs = self._get_registry().execute("list_templates", {"query": query}, self._engine_context())
            return _from_observation(obs)
        template_id = str(args.get("template_id") or "").strip()
        if not template_id:
            return _observation(False, "缺少 template_id", error={"type": "BadArgs", "message": "template_id is required"})
        raw_data = args.get("data")
        if raw_data is None:
            raw_data = {}
        if not isinstance(raw_data, Mapping):
            return _observation(False, "data 必须是对象（输入名 → 路径/值）", error={"type": "BadArgs", "message": "data must be an object"})
        template_data: dict[str, Any] = {}
        for key, value in raw_data.items():
            if isinstance(value, str) and ("/" in value or "\\" in value or value.startswith(".")):
                try:
                    resolved = self._resolve_ws_path(value, label=f"data.{key}")
                except ValueError as exc:
                    return self._path_error(exc)
                template_data[key] = str(resolved)
            else:
                template_data[key] = value
        engine_args: dict[str, Any] = {"template_id": template_id, "data": template_data}
        if args.get("output_dir") not in (None, ""):
            try:
                engine_args["output_dir"] = str(self._resolve_ws_path(args["output_dir"], label="output_dir"))
            except ValueError as exc:
                return self._path_error(exc, output=True)
        if args.get("timeout_seconds") is not None:
            try:
                engine_args["timeout_seconds"] = float(args["timeout_seconds"])
            except (TypeError, ValueError):
                return _observation(False, "timeout_seconds 必须是数字", error={"type": "BadArgs", "message": "timeout_seconds must be numeric"})
        obs = self._get_registry().execute("run_template", engine_args, self._engine_context())
        return _from_observation(obs)

    # ---------------------------------------------------------------- stdio
    def serve_stdio(self, stdin: Any = None, stdout: Any = None) -> int:
        """逐行读 stdin、写 stdout（仅合法 JSON-RPC 行），EOF 优雅关闭。"""
        in_stream = stdin if stdin is not None else sys.stdin
        out_stream = stdout if stdout is not None else sys.stdout
        try:
            while True:
                line = in_stream.readline()
                if line == "":
                    break
                if not line.strip():
                    continue
                req_id: Any = None
                try:
                    message = decode_message(line)
                    req_id = message.get("id")
                    response = self.handle_request(message)
                except JSONRPCError as exc:
                    response = make_error(req_id, exc.code, exc.message, data=exc.data)
                except Exception as exc:
                    logger.exception("mcp stdio loop error")
                    response = make_error(req_id, INTERNAL_ERROR, f"Internal error: {exc}")
                if response is not None:
                    out_stream.write(encode_message(response))
                    out_stream.flush()
        except KeyboardInterrupt:
            pass
        finally:
            self.close()
        return 0

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self._recorder is not None:
            try:
                self._recorder.finish("closed")
            except Exception:
                pass
        if self._catalog is not None:
            try:
                self._catalog.close()
            except Exception:
                pass
        if self._code_runner is not None:
            try:
                if hasattr(self._code_runner, "shutdown"):
                    self._code_runner.shutdown()
                elif hasattr(self._code_runner, "close"):
                    self._code_runner.close()
            except Exception:
                pass


#: 对外短名（``from gis_cli.mcp import MCPServer``）。
MCPServer = GISAgentMCPServer


def create_mcp_server(
    workspace: str | Path,
    *,
    config_path: str | Path | None = None,
    trace_session_id: str | None = None,
    code_runner: Any = None,
) -> GISAgentMCPServer:
    """构造 :class:`GISAgentMCPServer`（惰性装配，零 LLM / 零 ArcGIS 冷启动）。"""
    return GISAgentMCPServer(
        workspace,
        config_path=config_path,
        trace_session_id=trace_session_id,
        code_runner=code_runner,
    )


__all__ = [
    "EXPOSED_MCP_TOOLS",
    "GISAgentMCPServer",
    "MCPServer",
    "create_mcp_server",
    "list_tool_schemas",
]
