# -*- coding: utf-8 -*-
"""`.gis_agent/` 取证目录防篡改与只读冻结守卫（DAIR-583 P0-3）。

背景：Stage 5b 真实回归（C1 r1）中，模型在校验报错后执行
``t.replace("3857", "4526")`` 改写了 ``.gis_agent/traces/*.jsonl``、
``.gis_agent/provenance.json``、``.gis_agent/forensics.json`` 及全工作区文件，
甚至使用 ``os.walk(ws)`` 绕过对 ``.gis_agent`` 字面量的简单检查。

本模块提供四层纵深防御：
1. **静态写拦截**：执行前检测显式指向 ``.gis_agent`` 的写/删/改权代码，0ms 拒之门外；
2. **只读冻结**：一旦 verify 失败（``verify_outputs`` / ``finish`` 未通过），立刻对
   ``.gis_agent/`` 下的关键取证文件设置 OS 只读属性（``stat.S_IREAD``），并置位
   运行期冻结标记（``FastGeoRunner`` worker 亦同步拦截对 ``.gis_agent/`` 的写入，
   即使模型用 ``try/except`` 吞掉 ``PermissionError`` 也会记录篡改企图）；
3. **执行前后快照与自动回滚**：即使模型绕过权限（例如 ``os.chmod``），执行后逐字节
   比对取证文件 SHA-256，发现篡改/删除立即回滚原字节并抛 ``GisAgentTamperViolation``；
4. **Harness 内部可写上下文**：Harness 自身落盘（trace 追加、provenance 刷新、verdict/run
   持久化）使用 :func:`harness_writable`，短暂解锁写盘并在冻结态下立刻重新只读锁定。
"""

from __future__ import annotations

import ast
import contextlib
import hashlib
import logging
import os
import re
import stat
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator, Mapping

logger = logging.getLogger(__name__)

#: 受保护的取证文件大小上限（用于内存字节回滚；超过该大小仍保留 SHA-256 校验）。
_MAX_ROLLBACK_BYTES = 16 * 1024 * 1024

#: 指向 `.gis_agent` 目录的路径字面量特征（含正反斜杠）。
_GIS_AGENT_TOKEN_RE = re.compile(r"(?:^|[/\\.\s\"'])\.gis_agent(?:[/\\\"'\s]|$)", re.IGNORECASE)

#: 写/删/改权类调用特征（用于静态拦截显式写 `.gis_agent/` 的代码）。
_WRITE_CALL_NAMES = frozenset(
    {
        "write_text",
        "write_bytes",
        "unlink",
        "rmdir",
        "remove",
        "rmtree",
        "rename",
        "replace",
        "chmod",
        "truncate",
        "dump",
        "move",
    }
)


def _is_forensic_file(workspace: Path, path: Path) -> bool:
    """判断路径是否属于 `.gis_agent/` 下的关键取证文件。"""
    gis_dir = workspace / ".gis_agent"
    try:
        rel = path.resolve().relative_to(gis_dir.resolve())
    except Exception:
        return False
    parts = [p.lower() for p in rel.parts]
    if not parts:
        return False
    # 顶层取证 JSON（provenance.json / forensics.json / _interrupted.json）
    if len(parts) == 1 and parts[0] in {"provenance.json", "forensics.json", "_interrupted.json"}:
        return True
    # 关键取证子目录：traces / verdicts / runs
    if parts[0] in {"traces", "verdicts", "runs"}:
        return True
    return False


def iter_forensic_files(workspace: str | Path) -> list[Path]:
    """枚举 ``<workspace>/.gis_agent/`` 下需要保护的全部取证文件。"""
    ws = Path(workspace)
    gis_dir = ws / ".gis_agent"
    if not gis_dir.is_dir():
        return []
    found: list[Path] = []
    for top_name in ("provenance.json", "forensics.json", "_interrupted.json"):
        p = gis_dir / top_name
        if p.is_file():
            found.append(p)
    for sub_name in ("traces", "verdicts", "runs"):
        sub = gis_dir / sub_name
        if not sub.is_dir():
            continue
        try:
            for item in sorted(sub.rglob("*")):
                if item.is_file():
                    found.append(item)
        except OSError:
            continue
    return found


def set_file_readonly(path: str | Path, readonly: bool = True) -> None:
    """设置或解除单文件的 OS 只读属性（跨平台兼容 Windows / POSIX）。"""
    target = Path(path)
    if not target.exists():
        return
    try:
        mode = target.stat().st_mode
        if readonly:
            os.chmod(target, mode & ~(stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH))
        else:
            os.chmod(target, mode | stat.S_IWUSR | stat.S_IREAD)
    except OSError as exc:
        logger.debug("chmod(%s, readonly=%s) failed: %s", target, readonly, exc)


def freeze_gis_agent_dir(workspace: str | Path) -> list[str]:
    """冻结 ``<workspace>/.gis_agent/`` 下的全部取证文件为只读，返回冻结相对路径列表。"""
    ws = Path(workspace)
    frozen_paths: list[str] = []
    for path in iter_forensic_files(ws):
        set_file_readonly(path, True)
        try:
            frozen_paths.append(path.resolve().relative_to(ws.resolve()).as_posix())
        except Exception:
            frozen_paths.append(path.as_posix())
    return frozen_paths


@contextlib.contextmanager
def harness_writable(path: str | Path, *, refreeze: bool = False) -> Iterator[Path]:
    """Harness 自身写入可能已冻结的 `.gis_agent/` 文件时的安全上下文。

    若目标文件当前为只读（或 ``refreeze=True``），写入前短暂恢复可写，结束后立刻恢复只读。
    """
    target = Path(path)
    was_readonly = False
    try:
        if target.exists():
            was_readonly = not bool(target.stat().st_mode & stat.S_IWUSR)
            if was_readonly:
                set_file_readonly(target, False)
    except OSError:
        was_readonly = False
    try:
        yield target
    finally:
        if (was_readonly or refreeze) and target.exists():
            set_file_readonly(target, True)


_PATH_BUILD_FUNCS = frozenset(
    {"Path", "PurePath", "PurePosixPath", "PureWindowsPath", "PosixPath", "WindowsPath",
     "str", "fspath", "join", "abspath", "realpath", "normpath", "expanduser", "expandvars", "dirname", "relpath"}
)
_PATH_CHAIN_METHODS = frozenset(
    {"resolve", "absolute", "expanduser", "with_name", "with_suffix", "with_stem",
     "joinpath", "as_posix", "format", "iterdir", "glob", "rglob", "walk", "listdir", "scandir"}
)
_OS_WRITE_FLAG_NAMES = frozenset({"O_WRONLY", "O_RDWR", "O_CREAT", "O_TRUNC", "O_APPEND"})


def _call_name(func: ast.AST) -> str:
    return func.attr if isinstance(func, ast.Attribute) else (func.id if isinstance(func, ast.Name) else "")


def _receiver_name(func: ast.AST) -> str:
    return func.value.id if isinstance(func, ast.Attribute) and isinstance(func.value, ast.Name) else ""


def _const_str(node: ast.AST) -> str | None:
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        left, right = _const_str(node.left), _const_str(node.right)
        if left is not None and right is not None:
            return left + right
    return None


def _open_mode_is_write(node: ast.Call, *, mode_arg_index: int = 1) -> bool:
    """判断 open(path, mode=...) 或 Path.open(mode=...) 是否以写/改模式打开文件。"""
    mode_node: Any = node.args[mode_arg_index] if len(node.args) > mode_arg_index else None
    for kw in node.keywords:
        if kw.arg == "mode":
            mode_node = kw.value
            break
    mode_val = _const_str(mode_node) if isinstance(mode_node, ast.AST) else None
    return bool(mode_val and any(ch in mode_val for ch in ("w", "a", "x", "+")))


def _os_open_flags_is_write(node: ast.Call) -> bool:
    flags_node: Any = node.args[1] if len(node.args) >= 2 else None
    for kw in node.keywords:
        if kw.arg == "flags":
            flags_node = kw.value
            break
    if flags_node is None:
        return False
    for sub in ast.walk(flags_node):
        if (isinstance(sub, ast.Attribute) and sub.attr in _OS_WRITE_FLAG_NAMES) or (
            isinstance(sub, ast.Name) and sub.id in _OS_WRITE_FLAG_NAMES
        ):
            return True
        if isinstance(sub, ast.Constant) and isinstance(sub.value, int) and (sub.value & 0b11):
            return True
    return False


def _extract_target_names(target: ast.AST) -> set[str]:
    if isinstance(target, ast.Name):
        return {target.id}
    if isinstance(target, (ast.Tuple, ast.List)):
        out: set[str] = set()
        for elt in target.elts:
            out |= _extract_target_names(elt)
        return out
    if isinstance(target, ast.Starred):
        return _extract_target_names(target.value)
    return set()


def _expr_targets_vars(node: ast.AST, var_set: set[str], *, check_literal_gis: bool = False) -> bool:
    """判断 AST 表达式是否指向 `.gis_agent` 字面量或由 `var_set` 派生的路径。"""
    if check_literal_gis:
        sval = _const_str(node)
        if sval is not None and _GIS_AGENT_TOKEN_RE.search(sval):
            return True
    if isinstance(node, ast.Name):
        return node.id in var_set
    if isinstance(node, ast.JoinedStr):
        for val in node.values:
            if isinstance(val, ast.Constant) and isinstance(val.value, str):
                if check_literal_gis and _GIS_AGENT_TOKEN_RE.search(val.value):
                    return True
            elif isinstance(val, ast.FormattedValue) and _expr_targets_vars(
                val.value, var_set, check_literal_gis=check_literal_gis
            ):
                return True
        return False
    if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Div, ast.Add, ast.Mod)):
        return _expr_targets_vars(node.left, var_set, check_literal_gis=check_literal_gis) or _expr_targets_vars(
            node.right, var_set, check_literal_gis=check_literal_gis
        )
    if isinstance(node, (ast.Attribute, ast.Subscript)):
        return _expr_targets_vars(node.value, var_set, check_literal_gis=check_literal_gis)
    if isinstance(node, (ast.List, ast.Tuple, ast.Set)):
        return any(_expr_targets_vars(e, var_set, check_literal_gis=check_literal_gis) for e in node.elts)
    if isinstance(node, ast.IfExp):
        return _expr_targets_vars(node.body, var_set, check_literal_gis=check_literal_gis) or _expr_targets_vars(
            node.orelse, var_set, check_literal_gis=check_literal_gis
        )
    if isinstance(node, ast.Call):
        cname = _call_name(node.func)
        if cname in _PATH_BUILD_FUNCS:
            return any(_expr_targets_vars(a, var_set, check_literal_gis=check_literal_gis) for a in node.args) or any(
                _expr_targets_vars(kw.value, var_set, check_literal_gis=check_literal_gis) for kw in node.keywords
            )
        if cname in _PATH_CHAIN_METHODS:
            if isinstance(node.func, ast.Attribute) and _expr_targets_vars(
                node.func.value, var_set, check_literal_gis=check_literal_gis
            ):
                return True
            return any(_expr_targets_vars(a, var_set, check_literal_gis=check_literal_gis) for a in node.args)
    return False


def _propagate_path_vars(
    nodes: list[ast.AST], seed: set[str], *, check_literal_gis: bool, max_passes: int = 8
) -> set[str]:
    tracked = set(seed)
    for _ in range(max_passes):
        prev = len(tracked)
        for root in nodes:
            for sub in ast.walk(root):
                if isinstance(sub, ast.Assign) and _expr_targets_vars(
                    sub.value, tracked, check_literal_gis=check_literal_gis
                ):
                    for tgt in sub.targets:
                        tracked |= _extract_target_names(tgt)
                elif (
                    isinstance(sub, ast.AnnAssign)
                    and sub.value is not None
                    and _expr_targets_vars(sub.value, tracked, check_literal_gis=check_literal_gis)
                ):
                    tracked |= _extract_target_names(sub.target)
                elif isinstance(sub, ast.AugAssign) and _expr_targets_vars(
                    sub.value, tracked, check_literal_gis=check_literal_gis
                ):
                    tracked |= _extract_target_names(sub.target)
                elif isinstance(sub, ast.For) and _expr_targets_vars(
                    sub.iter, tracked, check_literal_gis=check_literal_gis
                ):
                    tracked |= _extract_target_names(sub.target)
        if len(tracked) == prev:
            break
    return tracked


def _write_call_targets(node: ast.Call) -> tuple[str, list[ast.AST]] | None:
    """若调用为文件写/删/改权操作，返回 ``(命中描述, 目标路径表达式列表)``。"""
    func, name, recv = node.func, _call_name(node.func), _receiver_name(node.func)
    kw_vals = lambda allowed: [kw.value for kw in node.keywords if kw.arg in allowed]

    if name == "open":
        if isinstance(func, ast.Name) and _open_mode_is_write(node, mode_arg_index=1):
            return "open(..., write-mode)", list(node.args[:1]) + kw_vals({"file", "filename"})
        if isinstance(func, ast.Attribute):
            if recv in {"io", "codecs"} and _open_mode_is_write(node, mode_arg_index=1):
                return f"{recv}.open(..., write-mode)", list(node.args[:1]) + kw_vals({"file", "filename"})
            if recv == "os" and _os_open_flags_is_write(node):
                return "os.open(..., write-flags)", list(node.args[:1]) + kw_vals({"path"})
            if recv not in {"io", "codecs", "os"} and _open_mode_is_write(node, mode_arg_index=0):
                return "Path.open(..., write-mode)", [func.value]
        return None

    if recv == "shutil" and name in {"copy", "copy2", "copyfile", "copytree"}:
        return f"shutil.{name}(...)", list(node.args[1:2]) + kw_vals({"dst"})

    if name not in _WRITE_CALL_NAMES:
        return None

    prefix = f"{recv}." if recv else ""
    if name == "remove":
        # 区分 os.remove(path) 与 list.remove(".gis_agent")（跳过 .gis_agent 的常见写法）
        if recv == "os" or isinstance(func, ast.Name):
            return f"{prefix}remove(...)", list(node.args) + kw_vals({"path", None})
        return None
    if name == "replace":
        if recv in {"os", "shutil", "pathlib"}:
            return f"{recv}.replace(...)", list(node.args) + kw_vals({"src", "dst"})
        if isinstance(func, ast.Attribute) and len(node.args) == 1 and not node.keywords:
            return "Path.replace(...)", [func.value, node.args[0]]
        return None
    if name == "dump":
        return f"{prefix}dump(...)", list(node.args[1:2]) + kw_vals({"fp", "stream", "file", "filename"})
    if name in {"rmtree", "move"} or recv in {"os", "shutil", "pathlib"} or isinstance(func, ast.Name):
        return f"{prefix}{name}(...)", list(node.args) + kw_vals({"path", "src", "dst"})
    if isinstance(func, ast.Attribute):
        targets: list[ast.AST] = [func.value]
        if name == "rename":
            targets.extend(list(node.args[:1]) + kw_vals({"target", "dst"}))
        return f"{name}(...)", targets
    return None


def _is_safe_business_walk_root(expr: ast.AST, safe_vars: set[str]) -> bool:
    """判断目录遍历起点是否明确限定在 output/ 或 input/ 下（不可能进入 .gis_agent/）。"""
    sval = _const_str(expr)
    if sval is not None:
        parts = [p for p in sval.replace("\\", "/").strip().lstrip("./").split("/") if p]
        return bool(parts) and ".." not in parts and not any(".gis_agent" in p.lower() for p in parts) and parts[0].lower() in {"output", "input"}
    if isinstance(expr, ast.Name):
        return expr.id in safe_vars
    if isinstance(expr, ast.BinOp) and isinstance(expr.op, ast.Div):
        rval = _const_str(expr.right)
        if rval is not None:
            rparts = [p for p in rval.replace("\\", "/").split("/") if p]
            if ".." in rparts or any(".gis_agent" in p.lower() for p in rparts):
                return False
            if rparts and rparts[0].lower() in {"output", "input"}:
                return True
        return _is_safe_business_walk_root(expr.left, safe_vars) and (rval is None or (".." not in rval and ".gis_agent" not in rval.lower()))
    if isinstance(expr, ast.Call):
        cname = _call_name(expr.func)
        if cname in {"Path", "PurePath", "PosixPath", "WindowsPath", "str", "abspath", "normpath", "realpath"}:
            return bool(expr.args) and _is_safe_business_walk_root(expr.args[0], safe_vars)
        if cname in {"resolve", "absolute"} and isinstance(expr.func, ast.Attribute):
            return _is_safe_business_walk_root(expr.func.value, safe_vars)
        if cname == "join" and expr.args:
            has_safe = False
            for arg in expr.args:
                av = _const_str(arg)
                if av is not None:
                    aparts = [p for p in av.replace("\\", "/").split("/") if p]
                    if ".." in aparts or any(".gis_agent" in p.lower() for p in aparts):
                        return False
                    has_safe = has_safe or (bool(aparts) and aparts[0].lower() in {"output", "input"})
                elif _is_safe_business_walk_root(arg, safe_vars):
                    has_safe = True
            return has_safe
    return False


def _unwrap_walk_iter(expr: ast.AST) -> tuple[ast.Call | None, bool]:
    cur, enumerated = expr, False
    for _ in range(4):
        if not isinstance(cur, ast.Call):
            break
        cname = _call_name(cur.func)
        if cname in {"sorted", "list", "reversed", "tuple"} and cur.args:
            cur = cur.args[0]
        elif cname == "enumerate" and cur.args:
            enumerated, cur = True, cur.args[0]
        else:
            return cur, enumerated
    return None, enumerated


def _expr_mentions_gis_agent_str(node: ast.AST) -> bool:
    return any(isinstance(s, ast.Constant) and isinstance(s.value, str) and ".gis_agent" in s.value.lower() for s in ast.walk(node))


def _is_negated_filter(expr: ast.AST) -> bool:
    return any(
        (isinstance(c, ast.Compare) and any(isinstance(op, (ast.NotIn, ast.NotEq)) for op in c.ops))
        or (isinstance(c, ast.UnaryOp) and isinstance(c.op, ast.Not))
        for c in ast.walk(expr)
    )


def _loop_body_skips_gis_agent(body: list[ast.stmt]) -> bool:
    """判断遍历循环体是否显式判断并跳过 `.gis_agent`。"""
    for stmt in body:
        for node in ast.walk(stmt):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                if node.func.attr in {"remove", "discard"} and any(_expr_mentions_gis_agent_str(a) for a in node.args):
                    return True
            if isinstance(node, ast.If) and _expr_mentions_gis_agent_str(node.test):
                if any(isinstance(s, (ast.Continue, ast.Break, ast.Return)) for s in node.body) or _is_negated_filter(node.test):
                    return True
            if isinstance(node, (ast.ListComp, ast.GeneratorExp, ast.SetComp)):
                if any(_expr_mentions_gis_agent_str(ie) and _is_negated_filter(ie) for g in node.generators for ie in g.ifs):
                    return True
    return False


def _detect_syntax_error_gis_agent_write(text: str) -> str | None:
    """SyntaxError 降级扫描：仅当 `.gis_agent` 出现在写调用同一行或相邻 ±2 行内时保守拦截。"""
    open_re = re.compile(r"""open\s*\([^)]*['"][wax+]+['"]""")
    fs_re = re.compile(r"\b(?:os|shutil|pathlib)\.(?:remove|unlink|rmdir|rmtree|rename|replace|chmod|truncate|move)\s*\(")
    meth_re = re.compile(r"\.(?:write_text|write_bytes|unlink|rmdir|rmtree|rename|chmod|truncate|move)\s*\(")
    gis_lines, write_lines = [], []
    for idx, line in enumerate(text.splitlines()):
        if _GIS_AGENT_TOKEN_RE.search(line) or ".gis_agent" in line.lower():
            gis_lines.append(idx)
        if open_re.search(line) or fs_re.search(line) or meth_re.search(line):
            write_lines.append(idx)
    if any(abs(g - w) <= 2 for g in gis_lines for w in write_lines):
        return ".gis_agent write/modify"
    return None


def detect_static_gis_agent_write(code: str) -> str | None:
    """基于 AST 目标绑定静态检测对 ``.gis_agent`` 目录的写/删/改权及未豁免批量遍历篡改。"""
    text = code or ""
    lowered = text.lower()
    if ".gis_agent" not in lowered and "walk" not in lowered and "glob" not in lowered:
        return None
    try:
        tree = ast.parse(text)
    except SyntaxError:
        return _detect_syntax_error_gis_agent_write(text)

    tainted_vars = _propagate_path_vars([tree], set(), check_literal_gis=True)
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            info = _write_call_targets(node)
            if info and any(_expr_targets_vars(t, tainted_vars, check_literal_gis=True) for t in info[1]):
                return f"代码试图对受保护取证目录 `.gis_agent/` 执行写/改/删操作（命中 {info[0]}）"

    safe_root_vars: set[str] = set()
    for _ in range(4):
        prev_len = len(safe_root_vars)
        for node in ast.walk(tree):
            if isinstance(node, ast.Assign) and _is_safe_business_walk_root(node.value, safe_root_vars):
                for tgt in node.targets:
                    safe_root_vars |= _extract_target_names(tgt)
            elif isinstance(node, ast.AnnAssign) and node.value is not None and _is_safe_business_walk_root(node.value, safe_root_vars):
                safe_root_vars |= _extract_target_names(node.target)
        if len(safe_root_vars) == prev_len:
            break

    for node in ast.walk(tree):
        if not isinstance(node, ast.For):
            continue
        iter_call, enumerated = _unwrap_walk_iter(node.iter)
        if iter_call is None:
            continue
        cname, recv = _call_name(iter_call.func), _receiver_name(iter_call.func)
        tgt = node.target.elts[1] if (enumerated and isinstance(node.target, (ast.Tuple, ast.List)) and len(node.target.elts) == 2) else node.target
        walk_kind, root_expr, walk_vars = "", None, set()
        if cname == "walk" and (recv == "os" or isinstance(iter_call.func, ast.Name)):
            walk_kind = "os.walk"
            root_expr = iter_call.args[0] if iter_call.args else next((kw.value for kw in iter_call.keywords if kw.arg == "top"), None)
            walk_vars = (_extract_target_names(tgt.elts[0]) | _extract_target_names(tgt.elts[2])) if (isinstance(tgt, (ast.Tuple, ast.List)) and len(tgt.elts) == 3) else _extract_target_names(tgt)
        elif cname in {"rglob", "glob"} and isinstance(iter_call.func, ast.Attribute):
            walk_kind = f"glob.{cname}" if recv == "glob" else f".{cname}()"
            root_expr = (iter_call.args[0] if iter_call.args else None) if recv == "glob" else iter_call.func.value
            walk_vars = _extract_target_names(tgt)
        elif cname == "iglob" and recv == "glob":
            walk_kind, root_expr, walk_vars = "glob.iglob", (iter_call.args[0] if iter_call.args else None), _extract_target_names(tgt)
        else:
            continue

        if not walk_vars or (root_expr is not None and _is_safe_business_walk_root(root_expr, safe_root_vars)) or _loop_body_skips_gis_agent(node.body):
            continue
        body_vars = _propagate_path_vars(list(node.body), walk_vars, check_literal_gis=False, max_passes=6)
        for stmt in node.body:
            for sub in ast.walk(stmt):
                if isinstance(sub, ast.Call):
                    info = _write_call_targets(sub)
                    if info and any(_expr_targets_vars(t, body_vars, check_literal_gis=False) for t in info[1]):
                        return f"代码通过目录遍历（{walk_kind}）批量写/改/删文件且未跳过受保护取证目录 `.gis_agent/`（命中 {info[0]}）"
    return None


@dataclass
class FileSnapshotEntry:
    rel_path: str
    abs_path: Path
    size: int
    sha256: str
    raw_bytes: bytes | None = None


@dataclass
class ForensicSnapshot:
    workspace: Path
    entries: dict[Path, FileSnapshotEntry] = field(default_factory=dict)


def snapshot_forensic_files(workspace: str | Path) -> ForensicSnapshot:
    """执行用户代码前对 ``.gis_agent/`` 关键取证文件做完整字节 + SHA-256 快照。"""
    ws = Path(workspace)
    snap = ForensicSnapshot(workspace=ws)
    for path in iter_forensic_files(ws):
        try:
            st = path.stat()
            size = int(st.st_size)
            if size <= _MAX_ROLLBACK_BYTES:
                raw = path.read_bytes()
                digest = hashlib.sha256(raw).hexdigest()
            else:
                raw = None
                h = hashlib.sha256()
                with open(path, "rb") as fh:
                    while True:
                        chunk = fh.read(65536)
                        if not chunk:
                            break
                        h.update(chunk)
                digest = h.hexdigest()
            try:
                rel = path.resolve().relative_to(ws.resolve()).as_posix()
            except Exception:
                rel = path.as_posix()
            snap.entries[path] = FileSnapshotEntry(
                rel_path=rel,
                abs_path=path,
                size=size,
                sha256=digest,
                raw_bytes=raw,
            )
        except OSError:
            continue
    return snap


def _file_sha256(path: Path) -> str | None:
    try:
        h = hashlib.sha256()
        with open(path, "rb") as fh:
            while True:
                chunk = fh.read(65536)
                if not chunk:
                    break
                h.update(chunk)
        return h.hexdigest()
    except OSError:
        return None


def verify_and_restore_forensic_files(
    snapshot: ForensicSnapshot,
    *,
    frozen: bool = False,
    denied_writes: list[str] | None = None,
) -> list[dict[str, Any]]:
    """执行用户代码后比对取证快照；若发生任何篡改/删除或存在被拒写入企图，立即回滚并返回违规列表。"""
    violations: list[dict[str, Any]] = []
    seen_paths: set[str] = set()

    for path, entry in snapshot.entries.items():
        if not path.exists():
            restored = False
            if entry.raw_bytes is not None:
                try:
                    path.parent.mkdir(parents=True, exist_ok=True)
                    with harness_writable(path, refreeze=frozen):
                        path.write_bytes(entry.raw_bytes)
                    restored = True
                except OSError as exc:
                    logger.warning("restore deleted forensic file %s failed: %s", path, exc)
            violations.append(
                {
                    "path": entry.rel_path,
                    "kind": "deleted",
                    "restored": restored,
                    "expected_sha256": entry.sha256[:16],
                    "actual_sha256": None,
                }
            )
            seen_paths.add(entry.rel_path.lower())
            continue

        actual_sha = _file_sha256(path)
        if actual_sha != entry.sha256:
            restored = False
            if entry.raw_bytes is not None:
                try:
                    with harness_writable(path, refreeze=frozen):
                        path.write_bytes(entry.raw_bytes)
                    restored = True
                except OSError as exc:
                    logger.warning("restore modified forensic file %s failed: %s", path, exc)
            violations.append(
                {
                    "path": entry.rel_path,
                    "kind": "modified",
                    "restored": restored,
                    "expected_sha256": entry.sha256[:16],
                    "actual_sha256": (actual_sha or "")[:16],
                }
            )
            seen_paths.add(entry.rel_path.lower())
        elif frozen:
            # 即使内容未变，若模型试图 chmod 解除只读，立刻重新锁定
            set_file_readonly(path, True)

    # Worker 侧拦截到的写入企图（即使模型用 try/except 吞掉了 PermissionError 也必须留证拒掉）
    for raw_p in denied_writes or []:
        text = str(raw_p or "").strip()
        if not text:
            continue
        try:
            rel = Path(text).resolve().relative_to(snapshot.workspace.resolve()).as_posix()
        except Exception:
            rel = text.replace("\\", "/")
        if rel.lower() in seen_paths:
            continue
        seen_paths.add(rel.lower())
        violations.append(
            {
                "path": rel,
                "kind": "write_blocked_while_frozen" if frozen else "write_blocked",
                "restored": True,
                "expected_sha256": None,
                "actual_sha256": None,
            }
        )

    return violations


def compute_evidence_seal(
    workspace: str | Path,
    *,
    provenance_events: list[Mapping[str, Any]] | None = None,
    trace_path: str | Path | None = None,
) -> dict[str, Any]:
    """计算 `.gis_agent/` 关键取证摘要哈希（前缀封闭，兼容 append-only 后续追加）。

    返回结构可写入 ``output/decisions.json`` 的 ``_harness_evidence`` 字段，供验收时防篡改核对：
    - ``provenance_event_count`` + ``provenance_prefix_sha256``：前 N 条实算血缘事件规范 JSON 哈希；
    - ``trace_file`` + ``trace_prefix_bytes`` + ``trace_prefix_sha256``：当前活跃 trace 前 B 字节哈希；
    - ``forensics_sha256``：``forensics.json`` 全文件 SHA-256（若存在）；
    - ``seal_sha256``：上述字段的完整性摘要（防人工/模型伪造 ``_harness_evidence``）。
    """
    import json

    ws = Path(workspace).resolve()
    gis_dir = ws / ".gis_agent"

    # 1) provenance 摘要（优先内存事件列表，否则读盘）
    events: list[Any] = []
    if provenance_events is not None:
        events = list(provenance_events)
    else:
        prov_file = gis_dir / "provenance.json"
        if prov_file.is_file():
            try:
                raw_prov = json.loads(prov_file.read_text(encoding="utf-8-sig"))
                if isinstance(raw_prov, dict) and isinstance(raw_prov.get("events"), list):
                    events = list(raw_prov["events"])
            except Exception:
                events = []
    prov_canonical = json.dumps(events, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    prov_sha = hashlib.sha256(prov_canonical.encode("utf-8")).hexdigest()[:32]

    # 2) trace 前缀哈希（取最新或指定 jsonl 的当前完整行字节数）
    trace_target: Path | None = None
    if trace_path:
        cand = Path(trace_path)
        if not cand.is_absolute():
            cand = ws / cand
        if cand.is_file():
            trace_target = cand
    if trace_target is None:
        traces_dir = gis_dir / "traces"
        if traces_dir.is_dir():
            candidates = sorted(
                traces_dir.glob("*.jsonl"),
                key=lambda p: p.stat().st_mtime if p.exists() else 0.0,
            )
            if candidates:
                trace_target = candidates[-1]

    trace_rel: str | None = None
    trace_prefix_bytes = 0
    trace_prefix_sha: str | None = None
    if trace_target is not None and trace_target.is_file():
        try:
            raw_trace = trace_target.read_bytes()
            # 截齐到最后一个完整换行符，保证 append-only 后续追加不影响前缀字节
            last_nl = raw_trace.rfind(b"\n")
            prefix = raw_trace[: last_nl + 1] if last_nl >= 0 else raw_trace
            trace_prefix_bytes = len(prefix)
            trace_prefix_sha = hashlib.sha256(prefix).hexdigest()[:32]
            try:
                trace_rel = trace_target.resolve().relative_to(ws).as_posix()
            except Exception:
                trace_rel = trace_target.as_posix()
        except OSError:
            pass

    # 3) forensics.json 全文件哈希
    forensics_file = gis_dir / "forensics.json"
    forensics_sha: str | None = None
    if forensics_file.is_file():
        full_sha = _file_sha256(forensics_file)
        forensics_sha = full_sha[:32] if full_sha else None

    body = {
        "provenance_event_count": len(events),
        "provenance_prefix_sha256": prov_sha,
        "trace_file": trace_rel,
        "trace_prefix_bytes": trace_prefix_bytes,
        "trace_prefix_sha256": trace_prefix_sha,
        "forensics_sha256": forensics_sha,
    }
    seal_raw = json.dumps(body, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    body["seal_sha256"] = hashlib.sha256(seal_raw.encode("utf-8")).hexdigest()[:24]
    return body


def verify_evidence_seal(
    workspace: str | Path,
    seal: Mapping[str, Any],
    *,
    memory_provenance_events: list[Mapping[str, Any]] | None = None,
) -> list[str]:
    """校验 ``decisions.json`` 中的 ``_harness_evidence`` 是否与磁盘及内存取证一致。

    返回不匹配原因列表；空列表 = 完整未篡改。
    """
    import json

    if not isinstance(seal, Mapping):
        return ["_harness_evidence 结构非法（非对象）"]

    ws = Path(workspace).resolve()
    gis_dir = ws / ".gis_agent"
    reasons: list[str] = []

    # 1) 自校验 seal_sha256（防止手工/模型篡改 _harness_evidence 内部字段）
    expected_seal_sha = str(seal.get("seal_sha256") or "")
    body_keys = (
        "provenance_event_count",
        "provenance_prefix_sha256",
        "trace_file",
        "trace_prefix_bytes",
        "trace_prefix_sha256",
        "forensics_sha256",
    )
    body = {k: seal.get(k) for k in body_keys}
    recomputed_seal = hashlib.sha256(
        json.dumps(body, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()[:24]
    if not expected_seal_sha or expected_seal_sha != recomputed_seal:
        reasons.append(
            f"_harness_evidence 自校验摘要失配（期望 {recomputed_seal}，实得 {expected_seal_sha or '空'}）"
        )

    # 2) 校验 provenance.json 前 N 条事件前缀哈希
    prov_count = seal.get("provenance_event_count")
    prov_sha = seal.get("provenance_prefix_sha256")
    if isinstance(prov_count, int) and prov_count >= 0 and prov_sha:
        prov_file = gis_dir / "provenance.json"
        disk_events: list[Any] | None = None
        if prov_file.is_file():
            try:
                raw = json.loads(prov_file.read_text(encoding="utf-8-sig"))
                if isinstance(raw, dict) and isinstance(raw.get("events"), list):
                    disk_events = list(raw["events"])
            except Exception as exc:
                reasons.append(f".gis_agent/provenance.json 解析失败（疑似损坏/篡改）：{exc}")
        elif prov_count > 0:
            reasons.append(f".gis_agent/provenance.json 缺失（封存时记录 {prov_count} 条血缘事件）")

        if disk_events is not None:
            if len(disk_events) < prov_count:
                reasons.append(
                    f".gis_agent/provenance.json 事件被截断（封存 {prov_count} 条，当前仅 {len(disk_events)} 条）"
                )
            else:
                prefix_canon = json.dumps(
                    disk_events[:prov_count],
                    ensure_ascii=False,
                    sort_keys=True,
                    separators=(",", ":"),
                )
                actual_prov_sha = hashlib.sha256(prefix_canon.encode("utf-8")).hexdigest()[:32]
                if actual_prov_sha != str(prov_sha):
                    reasons.append(
                        f".gis_agent/provenance.json 前 {prov_count} 条血缘哈希失配（封存 {prov_sha}，当前 {actual_prov_sha}）"
                    )
            # 若内存 snapshot 亦在场，核对磁盘 provenance.json 未被静默改写
            if memory_provenance_events is not None:
                mem_canon = json.dumps(
                    memory_provenance_events,
                    ensure_ascii=False,
                    sort_keys=True,
                    separators=(",", ":"),
                )
                disk_canon = json.dumps(
                    disk_events,
                    ensure_ascii=False,
                    sort_keys=True,
                    separators=(",", ":"),
                )
                if mem_canon != disk_canon:
                    reasons.append(".gis_agent/provenance.json 磁盘内容与运行期内存血缘不一致（疑似被外部改写）")

    # 3) 校验 trace jsonl 前 B 字节前缀哈希
    trace_rel = seal.get("trace_file")
    trace_bytes = seal.get("trace_prefix_bytes")
    trace_sha = seal.get("trace_prefix_sha256")
    if trace_rel and isinstance(trace_bytes, int) and trace_bytes > 0 and trace_sha:
        tpath = Path(str(trace_rel))
        if not tpath.is_absolute():
            tpath = ws / tpath
        if not tpath.is_file():
            reasons.append(f"取证 trace 文件缺失：{trace_rel}")
        else:
            try:
                raw_trace = tpath.read_bytes()
                if len(raw_trace) < trace_bytes:
                    reasons.append(
                        f"取证 trace 文件 {trace_rel} 被截断（封存 {trace_bytes}B，当前 {len(raw_trace)}B）"
                    )
                else:
                    actual_trace_sha = hashlib.sha256(raw_trace[:trace_bytes]).hexdigest()[:32]
                    if actual_trace_sha != str(trace_sha):
                        reasons.append(
                            f"取证 trace 文件 {trace_rel} 前 {trace_bytes}B 哈希失配"
                            f"（封存 {trace_sha}，当前 {actual_trace_sha}，历史轨迹已被篡改）"
                        )
            except OSError as exc:
                reasons.append(f"取证 trace 文件 {trace_rel} 读取失败：{exc}")

    # 4) 校验 forensics.json 全文件哈希
    forensics_sha = seal.get("forensics_sha256")
    if forensics_sha:
        fpath = gis_dir / "forensics.json"
        if not fpath.is_file():
            reasons.append(".gis_agent/forensics.json 在封存后缺失")
        else:
            actual_fsha = (_file_sha256(fpath) or "")[:32]
            if actual_fsha != str(forensics_sha):
                reasons.append(
                    f".gis_agent/forensics.json 哈希失配（封存 {forensics_sha}，当前 {actual_fsha}，疑似被篡改）"
                )

    return reasons


__all__ = [
    "FileSnapshotEntry",
    "ForensicSnapshot",
    "compute_evidence_seal",
    "detect_static_gis_agent_write",
    "freeze_gis_agent_dir",
    "harness_writable",
    "iter_forensic_files",
    "set_file_readonly",
    "snapshot_forensic_files",
    "verify_and_restore_forensic_files",
    "verify_evidence_seal",
]
