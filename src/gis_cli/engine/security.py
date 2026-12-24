# -*- coding: utf-8 -*-
"""执行权限分层、工作区路径监狱与 workspace/AGENTS.md 指令加载（P3-3 / DAIR-650）。

提供三项零重依赖（纯标准库）的安全原语：
1. ``resolve_permission_mode`` / ``PermissionGate``：``read-only`` / ``ask`` / ``auto``
   三档执行权限分层，默认 ``auto`` 保持既有调用与基准 100% 向后兼容；
2. ``detect_workspace_escape_write`` / ``detect_code_has_write_intent``：基于 ``ast`` 的
   0ms 静态写/删/改权扫描，拦截落出 ``workspace``（及系统临时目录 / 显式允许根）的越界写入；
3. ``load_workspace_instructions``：**仅**读取 ``<workspace>/AGENTS.md``，严禁向上递归
   遍历父目录（保障 S8 公平性隔离，默认空工作区 0 字节开销）。
"""

from __future__ import annotations

import ast
import os
import re
import tempfile
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

PERMISSION_MODES: tuple[str, ...] = ("read-only", "ask", "auto")

#: 允许在 read-only / ask 模式下直接放行的控制面元工具。
_ALWAYS_ALLOW_TOOLS: frozenset[str] = frozenset({"finish", "update_tasklist"})

#: 虚拟内存工作区/设备前缀（不落盘，跳过路径监狱判定）。
_VIRTUAL_PREFIXES: tuple[str, ...] = ("in_memory", "memory", "/vsimem/", ":memory:")

#: 不改变路径指向的外壳函数。
_PATH_UNWRAP_FUNCS: frozenset[str] = frozenset({"abspath", "normpath", "realpath", "str", "Path", "fspath"})

#: 写盘类方法名（receiver 是 Path 或对象自身，目标路径通常在 receiver 上）。
_RECEIVER_WRITE_METHODS: frozenset[str] = frozenset(
    {"write_text", "write_bytes", "unlink", "rmdir", "chmod", "chown"}
)

#: 仅当 receiver 显式为文件系统模块时才判定为写/删/改权（避免误伤 list.remove / str.replace）。
_FS_MODULE_NAMES: frozenset[str] = frozenset({"os", "shutil", "pathlib", "io"})

#: os / shutil 上的写删改权函数名。
_OS_WRITE_FUNCS: frozenset[str] = frozenset(
    {"remove", "unlink", "rmdir", "rename", "replace", "chmod", "chown", "truncate", "makedirs", "mkdir"}
)
_SHUTIL_WRITE_FUNCS: frozenset[str] = frozenset(
    {"rmtree", "move", "copy", "copy2", "copyfile", "copytree", "copymode", "copystat"}
)

#: GeoPandas / Pandas / Matplotlib 导出方法（目标路径在 args[0] 或 path_or_buf/fname/path）。
_EXPORT_WRITE_METHODS: frozenset[str] = frozenset(
    {"to_file", "to_csv", "to_parquet", "to_excel", "to_feather", "savefig"}
)

#: to_json 无路径参数时只返回字符串；仅传了目标路径时才算写盘。
_OPTIONAL_PATH_EXPORT_METHODS: frozenset[str] = frozenset({"to_json", "to_markdown", "to_html"})

#: os.open 写标志名。
_OS_WRITE_FLAG_NAMES: frozenset[str] = frozenset(
    {"O_WRONLY", "O_RDWR", "O_CREAT", "O_TRUNC", "O_APPEND"}
)

#: ArcPy 显式输出工具：output 参数所在位置索引（仅用于静态路径监狱检查）。
_ARCPY_OUT_ARG_INDEX: dict[str, tuple[int, ...]] = {
    "CopyFeatures": (1,),
    "CopyFeatures_management": (1,),
    "CopyRaster": (1,),
    "CopyRaster_management": (1,),
    "CopyRows": (1,),
    "CopyRows_management": (1,),
    "Copy": (1,),
    "Copy_management": (1,),
    "Project": (1,),
    "Project_management": (1,),
    "ProjectRaster": (1,),
    "Buffer": (1,),
    "Buffer_analysis": (1,),
    "Clip": (2,),
    "Clip_analysis": (2,),
    "Clip_management": (2,),
    "Intersect": (1,),
    "Union": (1,),
    "Dissolve": (1,),
    "Merge": (1,),
    "SpatialJoin": (2,),
    "CreateFileGDB": (0,),
    "CreateFileGDB_management": (0,),
    "CreateFeatureclass": (0,),
    "CreateFeatureclass_management": (0,),
    "FeatureClassToFeatureClass": (1,),
    "FeatureClassToFeatureClass_conversion": (1,),
    "TableToTable": (1,),
    "ExportFeatures": (1,),
    "Delete": (0,),
    "Delete_management": (0,),
}

_ARCPY_OUT_KWARGS: frozenset[str] = frozenset(
    {"out_feature_class", "out_raster", "out_table", "out_dataset", "out_path", "out_folder_path"}
)

#: read-only 模式下视为潜在写操作的额外调用。
_SUBPROCESS_WRITE_FUNCS: frozenset[str] = frozenset(
    {"system", "popen", "run", "call", "check_call", "check_output", "Popen"}
)


def _normalize_mode(value: Any, *, source: str) -> str:
    text = str(value or "").strip().lower()
    if text not in PERMISSION_MODES:
        allowed = ", ".join(PERMISSION_MODES)
        raise ValueError(f"非法 permission_mode ({source}): {value!r}（允许值: {allowed}）")
    return text


def resolve_permission_mode(
    engine_cfg: Mapping[str, Any] | None = None,
    engine_overrides: Mapping[str, Any] | None = None,
    *,
    cli_value: str | None = None,
) -> str:
    """按优先级解析执行权限档位，默认 ``auto``。

    优先级：``cli_value`` > ``engine_overrides["permission_mode"]``
    > ``GIS_PERMISSION_MODE`` > ``engine_cfg["permission_mode"]`` > ``"auto"``。
    """
    candidates: tuple[tuple[str, Any], ...] = (
        ("cli", cli_value),
        ("engine_overrides", (engine_overrides or {}).get("permission_mode")),
        ("GIS_PERMISSION_MODE", os.environ.get("GIS_PERMISSION_MODE")),
        ("engine_cfg", (engine_cfg or {}).get("permission_mode")),
    )
    for source, raw in candidates:
        if raw is None:
            continue
        text = str(raw).strip()
        if not text:
            continue
        return _normalize_mode(text, source=source)
    return "auto"


def _call_name(func: Any) -> str:
    if isinstance(func, ast.Attribute):
        return func.attr
    if isinstance(func, ast.Name):
        return func.id
    return ""


def _receiver_name(func: Any) -> str:
    if isinstance(func, ast.Attribute) and isinstance(func.value, ast.Name):
        return func.value.id
    return ""


def _is_arcpy_call(func: Any) -> bool:
    cur = func
    while isinstance(cur, ast.Attribute):
        cur = cur.value
    return isinstance(cur, ast.Name) and cur.id == "arcpy"


def _open_mode_is_write(node: ast.Call) -> bool:
    mode_node: Any = None
    if len(node.args) >= 2:
        mode_node = node.args[1]
    for kw in node.keywords:
        if kw.arg == "mode":
            mode_node = kw.value
            break
    if isinstance(mode_node, ast.Constant) and isinstance(mode_node.value, str):
        return any(ch in mode_node.value for ch in ("w", "a", "x", "+"))
    return False


def _os_open_flags_is_write(node: ast.Call) -> bool:
    flags_node: Any = node.args[1] if len(node.args) >= 2 else None
    for kw in node.keywords:
        if kw.arg == "flags":
            flags_node = kw.value
            break
    if flags_node is None:
        return False
    for sub in ast.walk(flags_node):
        if isinstance(sub, ast.Attribute) and sub.attr in _OS_WRITE_FLAG_NAMES:
            return True
        if isinstance(sub, ast.Name) and sub.id in _OS_WRITE_FLAG_NAMES:
            return True
        if isinstance(sub, ast.Constant) and isinstance(sub.value, int) and (sub.value & 0b11):
            return True
    return False


def _resolve_parent_expr(base_paths: set[str], levels: int = 1) -> set[str]:
    out: set[str] = set()
    for raw in base_paths:
        try:
            cur = Path(raw)
            for _ in range(levels):
                cur = cur.parent
            out.add(str(cur))
        except Exception:
            continue
    return out


def _join_path_parts(parts: list[set[str]]) -> set[str]:
    out = {""}
    for alts in parts:
        if not alts:
            return set()
        out = {
            f"{prev}/{alt}".lstrip("/") if prev else alt
            for prev in out
            for alt in alts
        }
        if len(out) > 16:
            break
    return out


def _path_literals(node: Any, known: dict[str, set[str]], ws_resolved: Path) -> set[str]:
    """从 AST 表达式提取可静态解析的路径字面量候选（参照 tools._path_literals）。"""
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return {node.value}
    if isinstance(node, ast.Name):
        return set(known.get(node.id, ()))
    if isinstance(node, ast.JoinedStr):
        parts: list[set[str]] = []
        for value in node.values:
            if isinstance(value, ast.Constant) and isinstance(value.value, str):
                parts.append({value.value})
            elif isinstance(value, ast.FormattedValue):
                inner = _path_literals(value.value, known, ws_resolved)
                if not inner:
                    return set()
                parts.append(inner)
            else:
                return set()
        out = {""}
        for alts in parts:
            out = {prev + alt for prev in out for alt in alts}
            if len(out) > 16:
                break
        return out
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        left = _path_literals(node.left, known, ws_resolved)
        right = _path_literals(node.right, known, ws_resolved)
        if left and right:
            return {a + b for a in left for b in right}
        return set()
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div):
        left = _path_literals(node.left, known, ws_resolved)
        right = _path_literals(node.right, known, ws_resolved)
        if left and right:
            return {a.rstrip("/\\") + "/" + b for a in left for b in right}
        return set()
    if isinstance(node, ast.Attribute) and node.attr == "parent":
        base = _path_literals(node.value, known, ws_resolved)
        return _resolve_parent_expr(base, 1) if base else set()
    if (
        isinstance(node, ast.Subscript)
        and isinstance(node.value, ast.Attribute)
        and node.value.attr == "parents"
        and isinstance(node.slice, ast.Constant)
        and isinstance(node.slice.value, int)
        and 0 <= node.slice.value <= 8
    ):
        base = _path_literals(node.value.value, known, ws_resolved)
        return _resolve_parent_expr(base, int(node.slice.value) + 1) if base else set()
    if isinstance(node, ast.Call):
        name = _call_name(node.func)
        if name == "getcwd" and _receiver_name(node.func) == "os":
            return {str(ws_resolved)}
        if name == "cwd" and _receiver_name(node.func) == "Path":
            return {str(ws_resolved)}
        if name == "resolve" and isinstance(node.func, ast.Attribute):
            return _path_literals(node.func.value, known, ws_resolved)
        if len(node.args) == 1 and name in _PATH_UNWRAP_FUNCS:
            return _path_literals(node.args[0], known, ws_resolved)
        if name == "join" and node.args:
            parts = [_path_literals(arg, known, ws_resolved) for arg in node.args]
            return _join_path_parts(parts)
    return set()


def _collect_known_paths(tree: ast.AST, ws_resolved: Path) -> dict[str, set[str]]:
    known: dict[str, set[str]] = {}
    for node in ast.walk(tree):
        target_names: list[str] = []
        value_node: Any = None
        if isinstance(node, ast.Assign):
            target_names = [t.id for t in node.targets if isinstance(t, ast.Name)]
            value_node = node.value
        elif isinstance(node, ast.AnnAssign) and node.value is not None and isinstance(node.target, ast.Name):
            target_names = [node.target.id]
            value_node = node.value
        if not target_names or value_node is None:
            continue
        vals = _path_literals(value_node, known, ws_resolved)
        if vals:
            for name in target_names:
                known.setdefault(name, set()).update(vals)
    return known


def _is_virtual_target(raw: str) -> bool:
    low = raw.strip().lower().replace("\\", "/")
    if not low or low in {"/dev/null", "nul", "con", "prn", "aux"}:
        return True
    if low.startswith(("http://", "https://", "ftp://")):
        return True
    return any(low == p or low.startswith(p + "/") or low.startswith(p) for p in _VIRTUAL_PREFIXES)


def _normalize_roots(workspace: str | Path, allowed_extra_roots: Sequence[str | Path]) -> tuple[list[str], str | None, str | None]:
    """返回 ``(allowed_roots, temp_root, ws_temp_bucket)``。

    当 ``workspace`` 本身位于系统临时目录下（如 pytest ``tmp_path`` 或 CI 沙盒）时，
    记录其在 ``temp_root`` 下的顶层沙盒目录名 ``ws_temp_bucket``：仍放行直接落在
    ``temp_root`` 下的 ``tempfile.NamedTemporaryFile()`` / 其他临时目录，但**严禁**
    逃逸 ``workspace`` 后写回同一个沙盒桶里的兄弟目录（如 ``../src/`` / ``../escape.txt``）。
    """
    ws_norm = os.path.normcase(os.path.realpath(str(workspace)))
    roots: list[str] = [ws_norm]
    seen: set[str] = {ws_norm}
    for item in allowed_extra_roots:
        if not item:
            continue
        try:
            norm = os.path.normcase(os.path.realpath(str(item)))
        except Exception:
            continue
        if norm and norm not in seen:
            seen.add(norm)
            roots.append(norm)

    temp_norm: str | None = None
    ws_temp_bucket: str | None = None
    try:
        cand_temp = os.path.normcase(os.path.realpath(tempfile.gettempdir()))
        if cand_temp:
            temp_norm = cand_temp
            sep = os.sep
            if ws_norm.startswith(temp_norm + sep):
                rel_parts = Path(ws_norm[len(temp_norm) + 1 :]).parts
                if len(rel_parts) >= 2:
                    ws_temp_bucket = rel_parts[0]
            elif temp_norm not in seen:
                seen.add(temp_norm)
                roots.append(temp_norm)
    except Exception:
        temp_norm = None
    return roots, temp_norm, ws_temp_bucket


def _is_within_roots(
    candidate: str,
    ws_resolved: Path,
    roots: list[str],
    temp_root: str | None = None,
    ws_temp_bucket: str | None = None,
) -> bool:
    text = candidate.strip()
    if _is_virtual_target(text):
        return True
    try:
        expanded = os.path.expanduser(text)
        path_obj = Path(expanded)
        if not path_obj.is_absolute():
            path_obj = ws_resolved / path_obj
        resolved = os.path.normcase(os.path.realpath(str(path_obj)))
    except Exception:
        return True
    sep = os.sep
    for root in roots:
        if resolved == root or resolved.startswith(root + sep):
            return True
    if temp_root and ws_temp_bucket and resolved.startswith(temp_root + sep):
        rel_parts = Path(resolved[len(temp_root) + 1 :]).parts
        # 允许 temp_root 下的独立临时文件/目录；拒绝同一沙盒桶内的越界写删（../src, ../outside_dir）
        if rel_parts and rel_parts[0] != ws_temp_bucket:
            return True
    return False


def _kwarg_node(node: ast.Call, names: frozenset[str] | tuple[str, ...]) -> Any:
    for kw in node.keywords:
        if kw.arg in names:
            return kw.value
    return None


def _extract_write_target_nodes(node: ast.Call) -> list[tuple[str, Any]]:
    """提取写/删/改权调用里的目标路径 AST 节点，返回 ``(op_desc, expr_node)``。"""
    func = node.func
    name = _call_name(func)
    recv = _receiver_name(func)
    targets: list[tuple[str, Any]] = []

    if name == "open" and recv in {"", "builtins", "io", "rasterio"}:
        if _open_mode_is_write(node):
            target = node.args[0] if node.args else _kwarg_node(node, ("file", "path", "fp"))
            if target is not None:
                op = f"{recv}.open(write)" if recv else "open(write)"
                targets.append((op, target))
        return targets

    if name == "open" and recv == "os":
        if _os_open_flags_is_write(node) and node.args:
            targets.append(("os.open(write)", node.args[0]))
        return targets

    if recv == "os" and name in _OS_WRITE_FUNCS:
        if node.args:
            targets.append((f"os.{name}", node.args[0]))
        if name in {"rename", "replace"} and len(node.args) >= 2:
            targets.append((f"os.{name}", node.args[1]))
        return targets

    if recv == "shutil" and name in _SHUTIL_WRITE_FUNCS:
        if node.args:
            if name in {"rmtree"}:
                targets.append((f"shutil.{name}", node.args[0]))
            elif name == "move":
                targets.append(("shutil.move", node.args[0]))
                if len(node.args) >= 2:
                    targets.append(("shutil.move", node.args[1]))
            elif len(node.args) >= 2:
                targets.append((f"shutil.{name}", node.args[1]))
        return targets

    if isinstance(func, ast.Attribute):
        if name in _RECEIVER_WRITE_METHODS and recv not in _FS_MODULE_NAMES:
            targets.append((f".{name}", func.value))
            return targets
        if name in {"rename", "replace"} and recv not in _FS_MODULE_NAMES and len(node.args) == 1:
            # 区分 str.replace(old, new)（2~3 参）与 Path.replace(target)（1 参）
            targets.append((f".{name}", func.value))
            targets.append((f".{name}", node.args[0]))
            return targets
        if name in _EXPORT_WRITE_METHODS:
            target = node.args[0] if node.args else _kwarg_node(node, ("path_or_buf", "fname", "path", "filename"))
            if target is not None:
                targets.append((f".{name}", target))
            return targets
        if name in _OPTIONAL_PATH_EXPORT_METHODS:
            target = node.args[0] if node.args else _kwarg_node(node, ("path_or_buf",))
            if target is not None and not (isinstance(target, ast.Constant) and target.value is None):
                targets.append((f".{name}", target))
            return targets
        if name == "save" and node.args and recv != "plt":
            targets.append((".save", node.args[0]))
            return targets

    if _is_arcpy_call(func):
        for idx in _ARCPY_OUT_ARG_INDEX.get(name, ()):
            if idx < len(node.args):
                targets.append((f"arcpy.{name}", node.args[idx]))
        kw_target = _kwarg_node(node, _ARCPY_OUT_KWARGS)
        if kw_target is not None:
            targets.append((f"arcpy.{name}", kw_target))
        return targets

    return targets


def detect_workspace_escape_write(
    code: str,
    workspace: str | Path,
    *,
    allowed_extra_roots: Sequence[str | Path] = (),
) -> str | None:
    """静态检测是否包含落出工作区与系统临时目录的写/删/改权目标。

    命中立即返回中文原因字符串（0ms fail-closed）；未命中返回 ``None``。
    """
    text = code or ""
    if not text.strip():
        return None
    try:
        tree = ast.parse(text)
    except SyntaxError:
        return None

    ws_resolved = Path(workspace).resolve()
    roots, temp_root, ws_temp_bucket = _normalize_roots(ws_resolved, allowed_extra_roots)
    known = _collect_known_paths(tree, ws_resolved)
    # 若存在多次赋值（例如覆盖路径变量），再做一轮传播以确保链式表达式解析完整
    for _ in range(2):
        updated = _collect_known_paths(tree, ws_resolved)
        if updated == known:
            break
        known = updated

    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        for op_desc, expr_node in _extract_write_target_nodes(node):
            candidates = _path_literals(expr_node, known, ws_resolved)
            for cand in sorted(candidates):
                if not _is_within_roots(cand, ws_resolved, roots, temp_root, ws_temp_bucket):
                    return f"工作区路径监狱拦截越界写/删操作（{op_desc} -> {cand!r}）"
    return None


def detect_code_has_write_intent(code: str) -> str | None:
    """检测代码是否包含写盘/删文件/改权/子进程执行意图（用于 ``read-only`` 权限档位）。"""
    text = code or ""
    if not text.strip():
        return None
    try:
        tree = ast.parse(text)
    except SyntaxError:
        if re.search(r"""open\s*\([^)]*['"][wax+]+['"]""", text) or any(
            token in text for token in (".write_text(", ".write_bytes(", ".unlink(", ".rmdir(", "shutil.rmtree(", "os.remove(")
        ):
            return "检测到潜在写盘/删除操作"
        return None

    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        name = _call_name(func)
        recv = _receiver_name(func)
        if name == "open" and recv in {"", "builtins", "io", "rasterio"} and _open_mode_is_write(node):
            return f"{recv + '.' if recv else ''}open(..., write-mode)"
        if name == "open" and recv == "os" and _os_open_flags_is_write(node):
            return "os.open(..., write-flags)"
        if recv == "os" and name in _OS_WRITE_FUNCS:
            return f"os.{name}(...)"
        if recv == "shutil" and name in _SHUTIL_WRITE_FUNCS:
            return f"shutil.{name}(...)"
        if recv in {"os", "subprocess"} and name in _SUBPROCESS_WRITE_FUNCS:
            return f"{recv}.{name}(...)"
        if isinstance(func, ast.Attribute):
            if name in _RECEIVER_WRITE_METHODS and recv not in _FS_MODULE_NAMES:
                return f".{name}(...)"
            if name in {"rename", "replace"} and recv not in _FS_MODULE_NAMES and len(node.args) == 1:
                return f".{name}(...)"
            if name in _EXPORT_WRITE_METHODS:
                return f".{name}(...)"
            if name in _OPTIONAL_PATH_EXPORT_METHODS:
                target = node.args[0] if node.args else _kwarg_node(node, ("path_or_buf",))
                if target is not None and not (isinstance(target, ast.Constant) and target.value is None):
                    return f".{name}(...)"
            if name == "save" and recv != "plt" and node.args:
                return ".save(...)"
        if _is_arcpy_call(func) and (name in _ARCPY_OUT_ARG_INDEX or _kwarg_node(node, _ARCPY_OUT_KWARGS) is not None):
            return f"arcpy.{name}(...)"
    return None


class PermissionGate:
    """工具调用前的执行权限分层与工作区路径监狱闸门。"""

    def __init__(
        self,
        mode: str = "auto",
        *,
        workspace: str | Path,
        workspace_jail: bool = True,
        approval_callback: Callable[[str, dict[str, Any], str], bool] | None = None,
    ) -> None:
        self.mode = _normalize_mode(mode, source="PermissionGate")
        self.workspace = Path(workspace)
        self.workspace_jail = bool(workspace_jail)
        self.approval_callback = approval_callback

    def check_tool(
        self,
        tool_name: str,
        args: Mapping[str, Any],
        *,
        is_readonly: bool = False,
    ) -> tuple[bool, str, str]:
        """校验单次工具调用是否放行，返回 ``(allowed, error_type, reason)``。"""
        name = str(tool_name or "")
        arg_dict = dict(args or {})

        # 1) 无论哪一档位，只要开启工作区路径监狱，execute_code 都必须先过静态越界扫描。
        if name == "execute_code" and self.workspace_jail:
            code = str(arg_dict.get("code", "") or "")
            escape_hit = detect_workspace_escape_write(code, self.workspace)
            if escape_hit:
                return False, "WorkspaceJailViolation", escape_hit

        # 2) 控制面元工具与只读工具直接放行。
        if name in _ALWAYS_ALLOW_TOOLS or is_readonly:
            return True, "", ""

        # 3) read-only：execute_code 仅放行纯读取/计算/统计；其余写工具一律阻断。
        if self.mode == "read-only":
            if name == "execute_code":
                code = str(arg_dict.get("code", "") or "")
                write_hit = detect_code_has_write_intent(code)
                if write_hit:
                    return (
                        False,
                        "PermissionDenied",
                        f"当前为 read-only 模式，禁止 execute_code 写/删/改权操作（命中 {write_hit}）",
                    )
                return True, "", ""
            return False, "PermissionDenied", f"当前为 read-only 模式，禁止执行写工具 {name}"

        # 4) ask：写工具必须经 approval_callback 确认；无回调或拒绝一律 fail-closed。
        if self.mode == "ask":
            reason = f"请求执行非只读工具 {name}"
            if self.approval_callback is None:
                return False, "PermissionDenied", f"当前为 ask 模式且无交互审批回调，默认拒绝执行 {name}"
            try:
                approved = bool(self.approval_callback(name, arg_dict, reason))
            except Exception as exc:
                return False, "PermissionDenied", f"审批回调异常，按 fail-closed 拒绝 {name}: {exc}"
            if not approved:
                return False, "PermissionDenied", f"用户拒绝执行写工具 {name}"
            return True, "", ""

        # 5) auto：允许工作区内操作（路径监狱已在步骤 1 强制校验）。
        return True, "", ""


def load_workspace_instructions(
    workspace: str | Path,
    *,
    max_chars: int = 4000,
) -> tuple[str, Path | None]:
    """仅读取 ``<workspace>/AGENTS.md``（严禁向上递归搜索父目录）。

    不存在、为空或 symlink 逃逸出工作区时返回 ``("", None)``（0 字节开销）。
    """
    ws_resolved = Path(workspace).resolve()
    target = ws_resolved / "AGENTS.md"
    if not target.is_file():
        return "", None
    try:
        resolved_target = target.resolve()
        if resolved_target.parent != ws_resolved:
            return "", None
        text = resolved_target.read_text(encoding="utf-8-sig").strip()
    except OSError:
        return "", None
    if not text:
        return "", None
    limit = max(1, int(max_chars or 4000))
    if len(text) > limit:
        text = text[:limit].rstrip() + f"\n\n[已截断：workspace/AGENTS.md 超过 {limit} 字符上限]"
    return text, target


__all__ = [
    "PERMISSION_MODES",
    "PermissionGate",
    "detect_code_has_write_intent",
    "detect_workspace_escape_write",
    "load_workspace_instructions",
    "resolve_permission_mode",
]
