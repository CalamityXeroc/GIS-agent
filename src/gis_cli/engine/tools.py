# -*- coding: utf-8 -*-
"""Engine tool registry and the built-in tool set.

The engine exposes a small, high-leverage tool surface. GIS work itself is
done through ``execute_code`` (CodeAct); the other tools handle control flow,
data awareness, methodology reuse, and verification.
"""

from __future__ import annotations

import ast
import json
import os
import time
import logging
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping

from .state import Observation

logger = logging.getLogger(__name__)

#: 产出文件的扩展名（统一一处，避免 tools 与 verifier 各写一份而漏格式）。
#: 实测坑：以前两份都只列 GIS/图像格式，**没有 .docx/.xlsx/.pptx**，
#: 于是“写个 Word 文档”这类非 GIS 产出无法被登记也无法被发现，
#: 验收永远报“没有任何产出文件”。
GIS_OUTPUT_EXT = {
    # 矢量 / 栅格 / 表格
    ".shp", ".gdb", ".geojson", ".tif", ".tiff", ".img", ".dbf", ".gpkg", ".csv", ".xlsx", ".xls",
    # 地图与工程
    ".lyrx", ".mapx", ".aprx", ".mxd",
    # 图片
    ".png", ".jpg", ".jpeg", ".bmp", ".svg", ".gif", ".webp",
    # 文档（技能产出：写报告 / Word / PDF / PPT）
    ".pdf", ".docx", ".doc", ".pptx", ".ppt", ".md", ".txt", ".html",
    # 制图设计规格（graduated_colors_map 等配方回写，验收要读它核对分级一致）；
    # 以前漏了 .json，4 份 .spec.json 明明落在 output/成果图/ 下却从未进产物清单，
    # 语义验收看不到就说“缺失 .spec.json”，把 agent 逼到反复重做（14 届 4a-1 实测）。
    ".json",
}

#: 归档/中间产物后缀：即使名字里带上面某个扩展名也不算产出
_NON_OUTPUT_EXT = {".tmp", ".bak", ".log", ".pkl", ".pyc"}

#: 分析正确性双复核（W5）的工具：默认关，关闭时由 runner 从工具表剔除
#: （与 delegate 同一处理：留着只会让模型白花一轮去调一个不可用的工具）。
REVIEW_TOOL_NAMES = ("assertion_check", "review_result")

#: 代码里的 .gdb 路径（绝对或相对）。只用来做“是不是假库”的预检。
_GDB_PATH_RE = re.compile(r"[A-Za-z]:[\\/][^\"'\n]*?\.gdb|[\w][\w./\\-]*\.gdb", re.IGNORECASE)

#: 清理类调用：出现在这些调用里的路径是“要删/要挪”的，不是“要往里写”。
_CLEANUP_FUNCS = {
    "rmtree", "remove", "rmdir", "unlink", "rename", "replace",
    "Delete", "Delete_management", "DeleteFeatures", "TruncateTable",
}


def _call_name(func: Any) -> str:
    if isinstance(func, ast.Attribute):
        return func.attr
    if isinstance(func, ast.Name):
        return func.id
    return ""


def _gdb_tokens(text: str) -> list[str]:
    return [match.group(0).rstrip("/").rstrip(chr(92)) for match in _GDB_PATH_RE.finditer(text or "")]


def _gdb_basenames(node: Any) -> set[str]:
    """AST 节点里出现的 .gdb 名字（只算字符串常量，注释天然不算）。"""
    names: set[str] = set()
    for sub in ast.walk(node):
        if isinstance(sub, ast.Constant) and isinstance(sub.value, str):
            for token in _gdb_tokens(sub.value):
                names.add(Path(token).name.lower())
    return names


#: ``os.path.join(...)`` 里拼不出的片段（外部变量/参数）：只用于"路径末尾是不是 .gdb"
#: 的判断，不代表真路径。
_UNKNOWN_PART = "{*}"


def _join_path_parts(parts: list[set[str]]) -> set[str]:
    """``os.path.join(...)`` 各片段拼成路径候选；拼不出的片段按通配占位（上限 16 条）。"""
    out = {""}
    for alternatives in parts:
        out = {
            f"{prev}/{alt}".lstrip("/")
            for prev in out
            for alt in (alternatives or {_UNKNOWN_PART})
        }
        if len(out) > 16:
            break
    return out


#: 只剥外壳、不改变路径指向的调用（``os.path.abspath(p)`` / ``str(Path(...))`` / ``Path(...)``）。
_PATH_UNWRAP_FUNCS = {"abspath", "normpath", "realpath", "str", "Path", "fspath"}


def _path_literals(node: Any, known: dict[str, set[str]]) -> set[str]:
    """常量 / 已解析变量 / ``os.path.join`` / ``Path / "x"`` 能拼出的路径候选；拼不出返回空集。"""
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return {node.value}
    if isinstance(node, ast.Name):
        return set(known.get(node.id, ()))
    if isinstance(node, (ast.List, ast.Tuple)):
        found: set[str] = set()
        for item in node.elts:
            found |= _path_literals(item, known)
        return found
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        left, right = _path_literals(node.left, known), _path_literals(node.right, known)
        if left and right:
            return {a + b for a in left for b in right}
        return set()
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Div):
        left, right = _path_literals(node.left, known), _path_literals(node.right, known)
        if left and right:
            return {a.rstrip("/\\") + "/" + b for a in left for b in right}
        return set()
    if (
        isinstance(node, ast.Call)
        and len(node.args) == 1
        and _call_name(node.func) in _PATH_UNWRAP_FUNCS
    ):
        # 外壳只改写法、不改指向：``p = os.path.abspath("output/x.gdb")`` 解析成
        # ``output/x.gdb``，这样 ``rmtree(p)`` 认得出是清理；而 ``abspath("...x.gdb/probe_pts")``
        # 解析成库内子路径，不会被当成「删的就是库本身」（DAIR-18 阻塞项）。
        return _path_literals(node.args[0], known)
    if isinstance(node, ast.Call) and _call_name(node.func) == "join":
        parts = [_path_literals(arg, known) for arg in node.args]
        return _join_path_parts(parts) if parts else set()
    return set()


def _assigned_names(node: Any) -> list[str]:
    """赋值语句的简单目标名（``a = ...`` / ``a: T = ...``）。"""
    if isinstance(node, ast.Assign):
        return [t.id for t in node.targets if isinstance(t, ast.Name)]
    if isinstance(node, ast.AnnAssign) and node.value is not None and isinstance(node.target, ast.Name):
        return [node.target.id]
    return []


def _cleanup_gdb_names(tree: Any) -> set[str]:
    """被 rmtree / os.remove / os.rename / Delete_management 之类“点名”的 .gdb 名字。

    跟着变量（含循环变量）解析出**要删的那个路径**，只有删的就是 ``x.gdb`` 本身才算清理意图：

    - ``gdb = os.path.join(out, "x.gdb"); shutil.rmtree(gdb)`` —— 是清理（放行）；
    - ``for name in ["fake_a.gdb"]: p = os.path.join("output", name); shutil.rmtree(p)``
      —— 也是清理。以前只跟赋值、不跟循环变量，解析不出名字，agent 照 guard 自己的
      hint 写的整改代码被误拦，又得靠 ``arcpy.Delete_management`` 绕过去（DAIR-15 trace 107→109）；
    - ``Delete("output/fake_a.gdb/probe_pts")`` 后面跟着写 —— **不是**清理：删的是库里的
      要素类，不是假库本身。以前按 basename 豁免，整个 cell 里对该假库的写入一起被
      放行，假库里真写出了 shapefile（DAIR-16 探针 run 20261023_170723 实测）。
    """
    known: dict[str, set[str]] = {}
    for _ in range(4):
        for node in ast.walk(tree):
            if isinstance(node, ast.For) and isinstance(node.target, ast.Name):
                known.setdefault(node.target.id, set()).update(_path_literals(node.iter, known))
            elif isinstance(node, (ast.Assign, ast.AnnAssign)):
                found = _path_literals(node.value, known)
                for name in _assigned_names(node):
                    known.setdefault(name, set()).update(found)
    names: set[str] = set()
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call) or _call_name(node.func) not in _CLEANUP_FUNCS:
            continue
        for arg in list(node.args) + [kw.value for kw in node.keywords]:
            paths = _path_literals(arg, known)
            if not paths:
                # 路径被外壳包住（``os.path.abspath(...)`` / ``str(...)`` 之类）解析不出：
                # 退回旧的宽判据——宁可放行一次清理，也不要把照 hint 清理的代码拦下。
                names |= _gdb_basenames(arg)
                continue
            for path in paths:
                target = path.rstrip("\\/")
                if target.lower().endswith(".gdb"):
                    names.add(Path(target).name.lower())
    return names


def _fake_gdb_in_code(code: str, workspace: Path | None) -> str | None:
    """代码里出现的、**已存在但是假库**的 .gdb 路径（第一个）。

    不存在的不拦（可能正要 CreateFileGDB 建）；真库也不拦；清理意图放行。
    只扫字符串常量（``ast``），注释里提到 ``x.gdb`` 不算要写它。
    """
    from ..runtime.gdb import is_fake_gdb

    text = code or ""
    try:
        tree: Any = ast.parse(text)
    except SyntaxError:
        tree = None
    if tree is not None:
        cleanup = _cleanup_gdb_names(tree)
        blobs = [
            node.value
            for node in ast.walk(tree)
            if isinstance(node, ast.Constant) and isinstance(node.value, str)
        ]
    else:
        # 语法错（还没写完的半截代码）时退回整段扫描：宁可多拦一次，也不放过
        cleanup = set()
        blobs = [text]

    for blob in blobs:
        for raw in _gdb_tokens(blob):
            path = Path(raw)
            if path.name.lower() in cleanup:
                continue
            if path.is_absolute():
                if is_fake_gdb(path):
                    return str(path)
                continue
            if workspace is None:
                continue
            candidate = Path(workspace) / raw
            if candidate.exists():
                # 解析得出来就以它为准：别再去按名字 glob，否则工作区别处有个同名假库
                # 就会把指向真库的代码拦下来，报的还是一个不相干的目录。
                if is_fake_gdb(candidate):
                    return str(candidate)
                continue
            if len(path.parts) > 1:
                # 带目录的相对路径且不存在：可能正要建，不要按名字猜
                continue
            # 裸名字（``os.path.join(out_dir, "landcover.gdb")`` 这种最常见）：
            # 在工作区里按名字找同名目录。只扫两层，不做全树 walk。
            name = path.name.lower()
            for pattern in ("*.gdb", "output/*.gdb", "*/*.gdb"):
                for found in Path(workspace).glob(pattern):
                    if found.name.lower() == name and is_fake_gdb(found):
                        return str(found)
    return None


def _contract_guard(code: str, ctx: EngineContext) -> Observation | None:
    """写前参数契约守卫（DAIR-443）：5 类参数错误在执行前拦下。

    形状与 :func:`_fake_gdb_in_code` 一致：纯静态判定、不碰磁盘、任何内部错误
    都放行。契约来自 catalog 里**代码实际点到的那些数据集**（``wkid`` / 字段
    宽度 / ``cell_size``）加上需求里点名的输入参数；没有契约 = 不拦，保持
    首次任务（catalog 还没扫完）时的原行为。
    """
    try:
        from ..datacatalog.contract import build_contract, check_code, lookup_records

        requirements = list(getattr(getattr(ctx, "state", None), "requirements", []) or [])
        records = lookup_records(getattr(ctx, "catalog", None), code, ctx.workspace)
        contract = build_contract(records, ctx.workspace, requirements)
        violations = check_code(code, contract, ctx.workspace)
    except Exception:  # 守卫自己出错绝不能拦正常代码
        logger.warning("contract guard failed; 放行本次 execute_code", exc_info=True)
        return None
    if not violations:
        return None
    first = violations[0]
    more = f"（另有 {len(violations) - 1} 条）" if len(violations) > 1 else ""
    return Observation(
        ok=False,
        summary=f"参数契约不满足，未执行：{first.message}{more}",
        error={
            "type": "ContractViolation",
            "rule": first.rule,
            "message": first.message,
            "violations": [item.to_dict() for item in violations],
        },
        hint=first.hint,
    )


def effective_exec_timeout(args: Mapping[str, Any], ctx: Any, default: float = 120.0) -> float:
    """本次 ``execute_code`` 的墙钟预算（秒）：``timeout_seconds`` 按 ``max_exec_timeout`` 封顶。

    这个预算是**整个工具调用**的上限（首次执行 + 修复重跑共用），不只是单次执行
    的上限：否则 ``timeout_seconds=400`` 会被修复循环重跑 3 次、变成 1019s（DAIR-470）。
    超时与修复两边都用这一个口径，避免各自算一套。
    """
    base = float(getattr(ctx, "exec_timeout", 0.0) or default)
    timeout = float(args.get("timeout_seconds", base) or base)
    cap = float(getattr(ctx, "max_exec_timeout", 0.0) or 0.0)
    if cap > 0:
        timeout = min(timeout, cap)
    return timeout


#: 内核里**禁止**调用的工程打开 API（名字级判定，见 :func:`aprx_open_violation`）。
_APRX_OPEN_NAME = "ArcGISProject"


def _aprx_open_in_code(code: str) -> str | None:
    """代码里是否用 ``arcpy.mp.ArcGISProject`` 打开 .aprx；命中返回片段，否则 None。

    只认真正的调用/属性引用：注释、字符串里提到它不算（``ast`` 解析；语法错的
    半截代码退回整段扫描，宁可多拦一次）。
    """
    text = code or ""
    try:
        tree: Any = ast.parse(text)
    except SyntaxError:
        tree = None
    if tree is None:
        match = re.search(rf"\b{_APRX_OPEN_NAME}\s*[\(.]", text)
        return match.group(0) if match else None
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            func = node.func
            if isinstance(func, ast.Attribute) and func.attr == _APRX_OPEN_NAME:
                return f"{_APRX_OPEN_NAME}(...)"
            if isinstance(func, ast.Name) and func.id == _APRX_OPEN_NAME:
                return f"{_APRX_OPEN_NAME}(...)"
        elif isinstance(node, ast.Attribute) and node.attr == _APRX_OPEN_NAME:
            return _APRX_OPEN_NAME
    return None


def aprx_open_violation(code: str) -> Observation | None:
    """内核里打开 .aprx 的拒绝观察（**不进内核**，0.1s 返回）。

    实测（DAIR-469 真 run，`79612dc4`）：持久内核里第二次
    ``mp.ArcGISProject(...)`` 会卡在原生调用里，软中断无效，只能硬杀内核进程；
    一次调用就吃掉 400s 预算（3 次 = 1019s），整跑 37 轮 / 断言 7-12。
    error_memory 早就写了结论，但只是一条 hint，模型照旧接着用 —— 所以在跑之前拦。
    """
    hit = _aprx_open_in_code(code)
    if not hit:
        return None
    return Observation(
        ok=False,
        summary=(
            f"拒绝执行：持久内核里不允许用 arcpy.mp.ArcGISProject 打开 .aprx（命中 {hit}）。"
            "实测第二次打开会卡死且软中断无效，只能硬杀内核，单次调用能吃掉 400s+ 预算。"
        ),
        error={"type": "ApRxOpenInKernel", "message": hit},
        hint=(
            "改用现成通道：① 核验工程 → `check_map_project(aprx_path, renderer=..., colors=..., elements=...)`；"
            "② 出图/改版面 → `create_map(..., aprx_path=...)`（它自己管工程生命周期）；"
            "③ 确需独立进程核验 → 跑 `scripts/verify_map_aprx.py <工程.aprx>`。"
            "不要在 execute_code 里打开工程。"
        ),
    )


#: 自写代码标志 → 可闭环该操作的已验证配方（代码反复失败时的引导）
_CODE_MARKER_RECIPES = (
    ("exporttojpeg", "graduated_colors_map"),
    ("arccgisproject(", "graduated_colors_map"),
    ("sym.renderer", "graduated_colors_map"),
)


def _stderr_warning_hint(stderr_text: str) -> str:
    """把成功执行时的 stderr 告警转成修复提示（复用错误记忆规则）。

    典型场景：matplotlib 缺中文字形（图上中文变方框），这类告警只写 stderr，
    若不回喂模型，交付的图再难也无人发现。无命中时返回空串。
    """
    if not stderr_text:
        return ""
    try:
        from ..runtime.error_memory import enrich_hint

        return enrich_hint("", stderr_text)
    except Exception as exc:  # pragma: no cover - 记忆模块不影响主流程
        logger.debug("stderr warning hint failed: %s", exc)
        return ""


def _recipe_soft_hint(ctx: EngineContext, description: str, code: str) -> str:
    """代码执行成功，但该操作其实有自带断言的配方时，提一句（不阻断）。"""
    if getattr(ctx, "recipes", None) is None:
        return ""
    norm = (code or "").lower().replace(" ", "")
    markers = (
        ("analysis.intersect(", "intersect_layers"),
        ("dissolve(", "dissolve_with_stats"),
        ("zonalstatisticsastable(", "zonal_statistics"),
        ("zonalstatistics(", "zonal_statistics_raster"),
        ("polygontoraster(", "polygon_to_raster"),
        ("analysis.buffer(", "buffer_dissolve"),
        ("slope(", "terrain_derivatives"),
        ("idw(", "interpolate_surface"),
    )
    for marker, rid in markers:
        if marker in norm and ctx.recipes.get(rid) is not None:
            recipe = ctx.recipes.get(rid)
            return (
                f"提示（不阻断）：此操作对应已验证配方「{rid}」（{recipe.name}），"
                f"配方自带数据断言与踩坑说明；同类操作下次可直接 run_recipe(recipe_id={rid})，更稳。"
            )
    return ""


def _recipe_hint(ctx: EngineContext, description: str, code: str) -> str:
    """自写代码失败时提示可替代的已验证配方，避免无限修补自写代码。"""
    if getattr(ctx, "recipes", None) is None:
        return ""
    norm = (code or "").lower().replace(" ", "")
    for marker, rid in _CODE_MARKER_RECIPES:
        if marker in norm and ctx.recipes.get(rid) is not None:
            return (
                "已有验证过的配方「%s」可覆盖此操作（自写地图/符号化代码易反复出错）。"
                "强烈建议改用 run_recipe(recipe_id=%s) 完成，参数见 list_recipes。" % (rid, rid)
            )
    if description and description.strip():
        best, best_score = None, 0
        try:
            for recipe in ctx.recipes.all():
                score = recipe.match_score(description)
                if score > best_score:
                    best, best_score = recipe, score
        except Exception:
            return ""
        if best is not None and best_score >= 6:
            return (
                "已有验证过的配方「%s」与此操作描述高度匹配。"
                "若自写代码持续失败，建议改用 run_recipe(recipe_id=%s) 完成。" % (best.id, best.id)
            )
    return ""


def extract_outputs(value: Any, workspace: str | Path, *, limit: int = 30) -> list[str]:
    """Walk a set_result payload and collect GIS output paths.

    只收**产物**：workspace 之外的路径、以及 ``input/`` ``temp/`` 里的路径都不算。

    实测两个坑：
    1. 模型习惯把读过的输入也写进 set_result，若当成产物登记，验收会报
       “产出不在 output 目录内”而判定失败（benchmark 的 4b 就栽在这）。
    2. 模型会把工具回参里的**外部**工程当成产物，例如
       ``E:\\ArcGISPro3.7\\...\\Blank.aprx``、用户 Documents 下的 MyProject.aprx。
       这些是 ArcGIS 自带的模板工程，一登记就让验收永远报“产出不在 output 目录内”，
       把 agent 逼到 130 轮上限（14 届 4a-1 实测：断言 7/7 全过却 status=max_turns）。
       产物必须在 workspace 内，所以这里直接以 workspace 为界拒掉外部路径。
    """
    workspace_path = Path(workspace).resolve()
    outputs: list[str] = []
    seen: set[str] = set()

    def _is_input_path(rel: str) -> bool:
        """workspace 相对路径是否落在输入/中间目录里。

        只看目录段（不看文件名）：input/animal_points.shp 是输入，而
        output/animal_points.shp 是产物。
        """
        dirs = [seg for seg in rel.split("/") if seg][:-1]  # 去掉文件名
        return any(seg in ("input", "temp") for seg in dirs)

    def _add(candidate: str) -> None:
        text = candidate.strip()
        if not text or text in seen:
            return
        lowered = text.lower().replace("\\", "/")
        is_gis = any(lowered.endswith(ext) or f"{ext}/" in lowered for ext in GIS_OUTPUT_EXT)
        if ".gdb/" in lowered:
            is_gis = True
        if not is_gis:
            return
        # 产物必须落在 workspace 内：外部路径（ArcGIS 模板、用户工程）不是本次产出。
        #
        # 注意：模型给的常常是**相对路径**（如 output\result_data.gdb\kde_1982_1986），
        # 而 Path.resolve() 会把相对路径按**当前工作目录**展开——不是 workspace，
        # 于是 relative_to 抛异常、产物被当成外部路径丢掉。实测（14 届 4a-1）：
        # finish 里列的 4 个 GDB 栅格就是这么没的，验收只能说“缺失栅格元数据”，
        # agent 空转到轮次上限。所以相对路径先拼 workspace 再解析。
        raw_path = Path(text)
        absolute = raw_path if raw_path.is_absolute() else workspace_path / raw_path
        try:
            rel = str(absolute.resolve().relative_to(workspace_path)).lower()
        except Exception:
            return
        rel = rel.replace("\\", "/")
        if _is_input_path(rel):
            return
        # 登记绝对路径：后面验收（可能跑在别的进程/内核里）拿到相对路径会解析错目录。
        seen.add(text)
        outputs.append(str(absolute))

    def _walk(node: Any) -> None:
        if len(outputs) >= limit:
            return
        if isinstance(node, str):
            _add(node)
        elif isinstance(node, dict):
            for item in node.values():
                _walk(item)
        elif isinstance(node, (list, tuple)):
            for item in node:
                _walk(item)

    _walk(value)
    return outputs


def _is_temp_output_segment(name: str) -> bool:
    """判断 output/ 下某个路径段（目录名或文件名）是否属于临时/过程件。"""
    low = str(name or "").strip().lower()
    if not low:
        return True
    if low in {"tmp", "temp", "scratch"}:
        return True
    return low.startswith(("_", ".", "tmp_", "temp_", "idw_", "scratch_", "~"))


def _gdb_dir_mtime_size(gdb_path: Path) -> tuple[int, int]:
    """计算 File GDB 目录内非锁文件的 (最大 mtime_ns, 总字节数)。"""
    newest_ns = 0
    total_size = 0
    try:
        with os.scandir(gdb_path) as it:
            for entry in it:
                low = entry.name.lower()
                if low.endswith((".lock", ".lockfile")):
                    continue
                try:
                    st = entry.stat()
                except OSError:
                    continue
                if st.st_mtime_ns > newest_ns:
                    newest_ns = int(st.st_mtime_ns)
                total_size += int(st.st_size)
    except OSError:
        pass
    if newest_ns == 0:
        try:
            st = gdb_path.stat()
            newest_ns = int(st.st_mtime_ns)
        except OSError:
            pass
    return newest_ns, total_size


def snapshot_output_artifacts(
    workspace: str | Path,
    *,
    limit: int = 80,
    since: float | None = None,
) -> dict[str, tuple[str, int, int]]:
    """扫描 ``workspace/output`` 下的正式产出文件快照（<1ms，不碰内核）。

    返回 ``{归一化路径键: (绝对路径, mtime_ns, size)}``：
    - 剪枝 ``_work/``、下划线/点开头目录、``tmp_``/``temp_``/``idw_``/``scratch_`` 过程件；
    - 跳过与同名 ``.shp`` 伴生的 ``.dbf``（独立 ``.dbf`` 表仍保留）；
    - 遇到 ``.gdb`` 目录时登记目录本身并停止向下遍历内部 ``.gdbtable``。
    """
    out_root = Path(workspace) / "output"
    snap: dict[str, tuple[str, int, int]] = {}
    if not out_root.is_dir():
        return snap
    since_ns = int(since * 1_000_000_000) if since is not None else None
    for dirpath, dirnames, filenames in os.walk(out_root):
        if len(snap) >= limit:
            break
        dirnames.sort()
        filenames.sort()
        keep_dirs: list[str] = []
        for dname in dirnames:
            if len(snap) >= limit:
                break
            if _is_temp_output_segment(dname):
                continue
            dpath = Path(dirpath) / dname
            if dname.lower().endswith(".gdb"):
                mtime_ns, total_size = _gdb_dir_mtime_size(dpath)
                if since_ns is not None and mtime_ns < since_ns:
                    continue
                try:
                    resolved = str(dpath.resolve())
                except OSError:
                    resolved = str(dpath)
                key = resolved.lower().replace("\\", "/")
                snap[key] = (resolved, mtime_ns, total_size)
                continue
            keep_dirs.append(dname)
        dirnames[:] = keep_dirs

        shp_stems = {
            os.path.splitext(fname)[0].lower()
            for fname in filenames
            if fname.lower().endswith(".shp")
        }
        for fname in filenames:
            if len(snap) >= limit:
                break
            low = fname.lower()
            if low.startswith("~$") or _is_temp_output_segment(fname):
                continue
            stem, suffix = os.path.splitext(low)
            if suffix in _NON_OUTPUT_EXT or suffix not in GIS_OUTPUT_EXT:
                continue
            if suffix == ".dbf" and stem in shp_stems:
                continue
            fpath = Path(dirpath) / fname
            try:
                st = fpath.stat()
            except OSError:
                continue
            if since_ns is not None and int(st.st_mtime_ns) < since_ns:
                continue
            try:
                resolved = str(fpath.resolve())
            except OSError:
                resolved = str(fpath)
            key = resolved.lower().replace("\\", "/")
            snap[key] = (resolved, int(st.st_mtime_ns), int(st.st_size))
    return snap


def discover_output_artifacts(
    workspace: str | Path,
    *,
    limit: int = 80,
    since: float | None = None,
) -> list[str]:
    """发现 ``workspace/output`` 下现有正式产出路径列表（与 snapshot 同口径）。"""
    return [item[0] for item in snapshot_output_artifacts(workspace, limit=limit, since=since).values()][:limit]


def diff_created_output_artifacts(
    before: Mapping[str, tuple[str, int, int]],
    after: Mapping[str, tuple[str, int, int]],
    *,
    existing: Iterable[str] = (),
) -> list[str]:
    """返回本次执行**新创建**的正式产出路径（已存在文件的重复覆写不算新增，避免 F3 熔断旁路）。"""
    have: set[str] = set()
    for raw in existing:
        text = str(raw or "").strip()
        if not text:
            continue
        try:
            norm = str(Path(text).resolve()).lower().replace("\\", "/")
        except OSError:
            norm = text.lower().replace("\\", "/")
        have.add(norm)
    created: list[str] = []
    for key, (path, _mtime_ns, _size) in after.items():
        if key in before or key in have:
            continue
        if key.endswith(".gdb") and any(item.startswith(key + "/") for item in have):
            continue
        created.append(path)
        have.add(key)
    return created


# ------------------------------------------------------------------ registry
@dataclass
class EngineTool:
    """A tool the engine loop can call.

    ``readonly`` 标记 = 这个工具**不产生副作用、也不碰内核**，可以与其他
    readonly 工具并发执行。判定标准要严：

    - 只读文件/目录/数据库；
    - **不跑 arcpy 代码**（内核已串行化，并发进去只会排队，徒增复杂度）；
    - **不调 LLM**（会打满并发配额，反而拖慢主链路）；
    - 不改任务状态（tasklist/finish/ask_user）。

    默认 False（保守）：新加工具忘了标记只是退回串行，不会错。
    """

    name: str
    description: str
    parameters: dict[str, Any]
    handler: Callable[[dict[str, Any], "EngineContext"], Observation]
    readonly: bool = False

    def openai_schema(self) -> dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }


class EngineToolRegistry:
    """Registry with OpenAI-format schema export."""

    def __init__(self) -> None:
        self._tools: dict[str, EngineTool] = {}

    def register(self, tool: EngineTool) -> None:
        self._tools[tool.name] = tool

    def get(self, name: str) -> EngineTool | None:
        return self._tools.get(name)

    def is_readonly(self, name: str) -> bool:
        """该工具能否与其他只读工具并发（未注册的工具一律当 False）。"""
        tool = self._tools.get(name)
        return bool(tool is not None and tool.readonly)

    def names(self) -> list[str]:
        return list(self._tools)

    def schemas(self) -> list[dict[str, Any]]:
        return [tool.openai_schema() for tool in self._tools.values()]

    def subset(self, names: Iterable[str]) -> "EngineToolRegistry":
        """只保留指定工具的新表（共享同一个 ``EngineTool`` 对象，不复制）。

        用途：给子代理一份**减配**的工具表——去掉 ``delegate``（递归）与
        ``ask_user``（子代理不能停下来等人，会把父一起拖死）。
        """
        keep = {str(name) for name in names}
        out = EngineToolRegistry()
        for name, tool in self._tools.items():
            if name in keep:
                out.register(tool)
        return out

    def execute(self, name: str, args: dict[str, Any], ctx: "EngineContext") -> Observation:
        tool = self._tools.get(name)
        if tool is None:
            return Observation(
                ok=False,
                summary=f"未知工具: {name}",
                error={"type": "UnknownTool", "message": f"Available: {', '.join(self.names())}"},
            )
        try:
            return tool.handler(args or {}, ctx)
        except Exception as exc:  # pragma: no cover - defensive
            logger.exception("tool %s crashed", name)
            return Observation(
                ok=False,
                summary=f"工具 {name} 内部异常: {exc}",
                error={"type": type(exc).__name__, "message": str(exc)},
            )


@dataclass
class EngineContext:
    """Everything a tool handler may need."""

    workspace: Path
    catalog: Any = None
    code_runner: Any = None
    recipes: Any = None
    #: 民生模板库（``templates/<id>/manifest.yaml``）；由 runner 装配，测试可注入。
    templates: Any = None
    verifier: Any = None
    state: Any = None
    kernel: Any = None
    llm: Any = None
    output_dir: Path = field(default_factory=lambda: Path("workspace/output"))
    backup_dir: Path = field(default_factory=lambda: Path("workspace/.gis_agent/backups"))
    auto_backup: bool = True
    exec_timeout: float = 120.0
    #: 单次执行的**硬上限**（0 = 不额外限制）。子代理与 runner 用它兜住模型自己传的
    #: ``timeout_seconds``——实测模型会直接写 900，把上限顶掉。
    max_exec_timeout: float = 0.0
    #: ``run_recipe`` 缺的必填参数按数据契约自动绑定（S5-B）。
    #: **唯一定位才填**；关掉即退回旧行为：params 原样传给配方。
    recipe_autobind: bool = True
    extra: dict[str, Any] = field(default_factory=dict)


# --------------------------------------------------------------------- tools
def _resolve_path(ctx: Any, raw: str) -> tuple[Path | None, list[Path]]:
    """把模型给的路径解析成真实文件（返回 (命中路径, 尝试过的候选)）。

    实测坑：模型常把工作区名写进路径（如 ``workspace/input/x.pdf``），
    旧的 ``ctx.workspace / path`` 会拼成 ``workspace/workspace/input/x.pdf``，
    于是报"文档不存在"，并把错误路径回喂给模型，越修越偏。

    策略：绝对路径优先；相对路径依次尝试
    ① 工作区下 ② 当前目录 ③ 工作区父目录下（覆盖"已含工作区名"）
    ④ 去掉开头的工作区目录名后再拼工作区。
    """
    text = str(raw or "").strip().strip('"').strip("'").replace("\\", "/")
    if not text:
        return None, []
    ws = Path(getattr(ctx, "workspace", Path.cwd()))
    first = Path(text)
    candidates: list[Path] = []
    if first.is_absolute():
        candidates.append(first)
    else:
        parts = list(first.parts)
        starts_with_ws_name = bool(parts) and parts[0] == ws.name and len(parts) > 1
        if starts_with_ws_name:
            # 路径里已带工作区名：直接拼父目录 / 去掉该目录名，避免产出 workspace/workspace/...
            candidates.append(ws.parent / text)
            candidates.append(ws / Path(*parts[1:]))
        else:
            candidates.append(ws / text)
        try:
            candidates.append(Path.cwd() / text)
        except Exception:
            pass
        if not starts_with_ws_name:
            candidates.append(ws.parent / text)
    for candidate in candidates:
        try:
            if candidate.exists():
                return candidate, candidates
        except OSError:
            continue
    return None, candidates


def _missing_path_message(raw: str, tried: list[Path]) -> str:
    """把"到底找了哪些位置"讲清楚，避免模型在错误路径上反复试。"""
    unique: list[str] = []
    for item in tried:
        text = str(item)
        if text not in unique:
            unique.append(text)
    head = unique[0] if unique else str(raw)
    rest = "；".join(unique[1:4])
    return f"路径不存在: {head}" + (f"（也已尝试: {rest}）" if rest else "")


# ------------------------------------------------------- run_recipe 自动绑定
#: 自动绑定只认三类能从契约唯一定位的值：路径（要素类 / 栅格 / 表）、CRS、字段名。
#: 参数名怎么归类直接复用 ``recipes.planner`` 的那一套判定：推荐卡上说
#: 「params: in_path」、run_recipe 执行时补的就必须是同一个键，两处各写一套
#: 迟早会漂。
def _recipe_contract(ctx: Any) -> Any | None:
    """run_recipe 用的数据契约：catalog 记录 + 需求里的输入声明（拿不到就 None）。"""
    try:
        from ..datacatalog.contract import build_contract

        catalog = getattr(ctx, "catalog", None)
        records = list(catalog.list_datasets(limit=200) or []) if catalog is not None else []
        requirements = list(getattr(getattr(ctx, "state", None), "requirements", []) or [])
        return build_contract(records, getattr(ctx, "workspace", None), requirements)
    except Exception:  # 自动绑定自己出错绝不能拦住 run_recipe
        logger.debug("recipe contract failed", exc_info=True)
        return None


def _dataset_paths(datasets: list[Any], kinds: tuple[str, ...]) -> list[str]:
    """契约里某几类数据集的路径（保持契约顺序、去重）。"""
    out: list[str] = []
    for item in datasets:
        path = str(getattr(item, "path", "") or "")
        kind = str(getattr(item, "kind", "") or "").strip().lower()
        if path and kind in kinds and path not in out:
            out.append(path)
    return out


def _candidate_values(
    key: str,
    primary: str,
    pools: dict[str, list[str]],
    crs: list[str],
    fields: list[str],
) -> list[str]:
    """某个参数在契约里的全部候选值（0 个 = 填不了；≥2 个 = 有歧义）。"""
    from ..recipes.planner import (
        _CRS_PARAMS,
        _DIR_PARAMS,
        _RASTER_HINTS,
        _TABLE_HINTS,
        _VECTOR_HINTS,
        _VECTOR_NAMES,
        _is_output_param,
        _is_pathish,
    )

    if key in _CRS_PARAMS:
        return crs
    if key.endswith("_field") or key in ("field", "fields"):
        return fields
    # 目录 / 产出参数：契约里没有「还没建的库」和「要写到哪」，不猜。
    if not _is_pathish(key) or key in _DIR_PARAMS or _is_output_param(key):
        return []
    if any(hint in key for hint in _RASTER_HINTS):
        return pools["raster"]
    if any(hint in key for hint in _TABLE_HINTS):
        return pools["table"]
    if key in _VECTOR_NAMES or any(hint in key for hint in _VECTOR_HINTS):
        return pools["vector"]
    # 通用路径参数按配方的主数据种类取（project_raster 的 input_path 不能填矢量）
    return pools["raster" if primary == "raster" else "vector"]


def _autobind_recipe_params(
    recipe: Any,
    params: dict[str, Any],
    contract: Any,
) -> tuple[dict[str, Any], dict[str, list[str]]]:
    """按契约补齐 ``run_recipe`` 缺的**必填**参数，只填能唯一定位的。

    返回 ``(bound, ambiguous)``：

    - ``bound``：``{参数名: 值}``，本次自动填的（只含调用方没给的键）；
    - ``ambiguous``：``{参数名: [候选, ...]}``，同一参数有两个以上候选时**不填**，
      把候选列给模型自己决定——S2 的教训：猜错的守卫要 4 轮返工。

    任何内部错误都退回「不绑定」：自动绑定是帮忙，不许让调用失败。
    """
    try:
        from ..recipes.planner import (
            _RASTER_KINDS,
            _TABLE_KINDS,
            _VECTOR_KINDS,
            _coerce,
            _datasets,
            _primary_kind,
        )

        datasets = _datasets(contract)
        if not datasets:
            return {}, {}
        pools = {
            "vector": _dataset_paths(datasets, _VECTOR_KINDS),
            "raster": _dataset_paths(datasets, _RASTER_KINDS),
            "table": _dataset_paths(datasets, _TABLE_KINDS),
        }
        crs = sorted(
            {
                str(getattr(item, "wkid"))
                for item in datasets
                if getattr(item, "wkid", None) not in (None, "")
            }
        )
        fields = sorted(
            {
                str((info or {}).get("name") or key)
                for item in datasets
                for key, info in (getattr(item, "fields", None) or {}).items()
            }
        )
        primary = _primary_kind(recipe)
        bound: dict[str, Any] = {}
        ambiguous: dict[str, list[str]] = {}
        used: set[str] = set()
        for name, spec in (recipe.params or {}).items():
            key = str(name).lower()
            if name in params or key in params:
                continue
            if not bool(getattr(spec, "required", False)):
                continue
            if getattr(spec, "default", None) is not None:
                continue
            # 同一个值不能同时当两个参数（clip 的 input_path 与 clip_path 会被填成同一条）
            candidates = [
                value
                for value in _candidate_values(key, primary, pools, crs, fields)
                if value not in used
            ]
            if len(candidates) == 1:
                bound[str(name)] = _coerce(candidates[0], spec)
                used.add(candidates[0])
            elif len(candidates) > 1:
                ambiguous[str(name)] = candidates
        return bound, ambiguous
    except Exception:
        logger.debug("recipe autobind failed; 不绑定", exc_info=True)
        return {}, {}


def _annotate_recipe_binding(
    observation: Observation,
    bound: dict[str, Any],
    ambiguous: dict[str, list[str]],
    *,
    enabled: bool,
) -> None:
    """把自动绑定结果挂进 ``data``（关闭开关时是两个空值，与旧版行为一致）。"""
    data = observation.data
    if isinstance(data, dict):
        data = dict(data)
    elif data is None:
        data = {}
    else:
        data = {"result": data}
    data["bound_params"] = list(bound) if enabled else []
    data["ambiguous"] = dict(ambiguous) if enabled else {}
    observation.data = data
    notes: list[str] = []
    if bound:
        notes.append(
            "已按数据契约自动填参数："
            + "、".join(f"{name}={value}" for name, value in bound.items())
        )
    if ambiguous:
        notes.append(
            "以下参数在契约里有多个候选、未自动填，请在 params 里显式指定："
            + "；".join(
                f"{name}（{' / '.join(values[:4])}）" for name, values in ambiguous.items()
            )
        )
    if notes:
        observation.hint = "\n".join([observation.hint, *notes]) if observation.hint else "\n".join(notes)


def _recipe_alternatives(ctx: Any, recipe_id: str, limit: int = 2) -> list[str]:
    """最接近的替代配方，一行一条（命中理由 + 还缺哪些参数）。

    候选来自 ``recipes.planner.plan_recipes``（与计划卡 / 系统提示同一份口径），
    排除刚失败的那条，最多 ``limit`` 条。只用于 ``hint``，不改 ``ok``。
    """
    goal = str(getattr(getattr(ctx, "state", None), "goal", "") or "").strip()
    library = getattr(ctx, "recipes", None)
    if not goal or library is None:
        return []
    try:
        from ..recipes.planner import plan_recipes

        plans = plan_recipes(goal, _recipe_contract(ctx), library, limit=limit + 1)
    except Exception:  # 规划器不能拦住失败反馈
        logger.debug("recipe alternatives failed", exc_info=True)
        return []
    lines: list[str] = []
    for plan in plans:
        rid = str(plan.get("recipe_id") or "")
        if not rid or rid == recipe_id:
            continue
        line = f"- {rid}（{plan.get('title') or rid}）：{plan.get('why') or '相似配方'}"
        missing = [str(item) for item in (plan.get("missing_params") or [])]
        if missing:
            line += "；还需 " + "、".join(missing[:4])
        lines.append(line)
        if len(lines) >= limit:
            break
    return lines


def _append_recipe_alternatives(observation: Observation, ctx: Any, recipe_id: str) -> None:
    """失败时把替代配方追加进 ``hint``（不改 ``ok``、不改 error）。"""
    lines = _recipe_alternatives(ctx, recipe_id)
    if not lines:
        return
    block = "可考虑改用以下替代配方（都不合适再用 execute_code 手工实现）：\n" + "\n".join(lines)
    observation.hint = f"{observation.hint}\n{block}" if observation.hint else block


def build_default_registry() -> EngineToolRegistry:
    registry = EngineToolRegistry()

    # ---------------------------------------------------------- catalog_query
    def _catalog_query(args: dict[str, Any], ctx: EngineContext) -> Observation:
        from ..datacatalog.summary import build_digest, search_catalog

        if ctx.catalog is None:
            return Observation(ok=False, summary="数据目录不可用", error={"type": "NoCatalog"})
        # 后台扫描可能还在跑（启动不阻塞）：首次用到目录时等一下，
        # 保证返回的永远是真实字段名/坐标系，而不是“空目录”。
        prewarmer = ctx.extra.get("prewarmer") if isinstance(ctx.extra, dict) else None
        if prewarmer is not None and getattr(prewarmer, "busy", False):
            prewarmer.wait_ready()
        query = str(args.get("query", "") or "")
        kind = args.get("kind")
        limit = int(args.get("limit", 20) or 20)
        records = search_catalog(ctx.catalog, query=query, kind=kind, limit=limit)
        digest = build_digest(ctx.catalog, max_datasets=30, with_samples=False)
        return Observation(
            ok=True,
            summary=f"数据目录查询：{len(records)} 条匹配" + (f"（关键词: {query}）" if query else ""),
            data={"matches": records, "digest": digest},
        )

    registry.register(
        EngineTool(
            name="catalog_query",
            description=(
                "查询已扫描的数据目录，获取数据集的路径、几何类型、坐标系、要素数、字段名/类型/样本。"
                "在写任何 ArcPy 代码之前，先用它确认真实字段名和坐标系，禁止猜测字段名。"
            ),
            parameters={
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "按名称/路径关键词过滤，可空"},
                    "kind": {"type": "string", "description": "vector / feature_class / raster / table / project"},
                    "limit": {"type": "integer", "description": "最多返回条数，默认 20"},
                },
            },
            handler=_catalog_query,
            readonly=True,
        )
    )

    # ------------------------------------------------------------ execute_code
    def _execute_code(args: dict[str, Any], ctx: EngineContext) -> Observation:
        from ..runtime.code_runner import backup_paths, backup_targets, output_write_targets
        from .provenance_guard import enforce_provenance_append_only, snapshot_provenance_files

        code = str(args.get("code", "") or "")
        if not code.strip():
            return Observation(ok=False, summary="代码为空", error={"type": "EmptyCode"})
        fake_gdb = _fake_gdb_in_code(code, Path(ctx.workspace))
        if fake_gdb:
            # 实测（14 届组合任务）：arcpy.Exists() 对 os.makedirs 建出来的普通目录也回 True，
            # 模型自己写的“库存在吗”判断放行后往假库里写栅格 → UnicodeDecodeError，
            # 一次 382s、一次 833s，两次都耗在同一处。在跑之前 0.1s 拦下。
            return Observation(
                ok=False,
                summary=(
                    f"代码要往 {fake_gdb} 里写东西，但它是个假 .gdb（普通目录）："
                    "arcpy.Exists() 对它也回 True，随后 arcpy 会把库里的二进制表当文本读，"
                    "抛 UnicodeDecodeError。"
                ),
                error={"type": "FakeGdbPath", "message": fake_gdb},
                hint=(
                    "先 shutil.rmtree(该目录) 清掉；要建库用 arcpy.management.CreateFileGDB(父目录, '名字.gdb')，"
                    "不要用 os.makedirs 建 .gdb。往库里写栅格若仍报 UnicodeDecodeError，"
                    "改成先 NumPyArrayToRaster(...).save(临时 .tif)，再 arcpy.management.CopyRaster 拷进库。"
                ),
            )
        violation = _contract_guard(code, ctx)
        if violation is not None:
            # 与假 .gdb 同一条防线：写之前拦，不靠「先跑了再回滚」
            return violation
        aprx_violation = aprx_open_violation(code)
        if aprx_violation is not None:
            # 内核里开 .aprx 会挂死且中断无效（DAIR-470）：不靠 hint，直接拒绝。
            return aprx_violation

        # DAIR-562 F4：output/ write-once 保护。同一正式交付路径二次写入/删除必须显式
        # overwrite=true（并由系统先释放 ArcPy 锁句柄），防止运行中 wipe+CopyFeatures 锁死内核。
        overwrite = bool(args.get("overwrite", False))
        existing_write_targets = output_write_targets(code, ctx.workspace)
        if existing_write_targets and not overwrite:
            rel_list = []
            for p in existing_write_targets[:5]:
                try:
                    rel_list.append(str(Path(p).resolve().relative_to(Path(ctx.workspace).resolve())).replace("\\", "/"))
                except Exception:
                    rel_list.append(str(p))
            return Observation(
                ok=False,
                summary=(
                    f"output/ 目录 write-once 保护：拒绝在未显式声明 overwrite=true 时覆盖/删除已有产出 "
                    f"（{'、'.join(rel_list)}）"
                ),
                error={
                    "type": "OutputWriteOnceViolation",
                    "paths": rel_list,
                    "message": "同一 output/ 路径二次写入或删除需显式 overwrite=true（且先释放句柄）",
                },
                hint=(
                    "output/ 正式产物默认 write-once（防止运行中删写触发 ArcPy 数据集锁死）；"
                    "清理临时文件将在 run 收尾自动执行，请勿在运行中用 os.remove 删 output/ 文件。"
                    "若确需覆盖已有产物，请传参数 overwrite=true（系统会先释放 ArcPy 句柄再执行），或写入新路径。"
                ),
            )

        description = str(args.get("description", "") or "")
        timeout = effective_exec_timeout(args, ctx)

        # 备份判据分两类（详见 backup_targets）：
        # 1) 显式删除（Delete/rmtree/remove）；
        # 2) **写工具的输出已存在** —— 内核里 overwriteOutput=True 是全局开着的，
        #    正常写产出也会静默覆盖原数据，以前这类完全不备份。
        backed_up: list[str] = []
        if ctx.auto_backup:
            targets = backup_targets(code, ctx.workspace)
            # GDB 里的要素类不是文件系统路径：``Path.exists()`` 对它们返回 False，
            # 只有 ``arcpy.Exists()`` 为真。而这里跑在**主进程**（venv，通常没有
            # arcpy），所以纯靠文件系统判断会漏掉整个 GDB 内的覆盖 —— 而 GDB
            # 正是本项目最常见的产物形态。没找到目标时再问一次内核。
            if not targets and ".gdb" in code.lower() and ctx.code_runner is not None:
                targets = _gdb_targets_via_kernel(code, ctx)
            if targets:
                backed_up = _backup_via_kernel(targets, ctx) or backup_paths(targets, ctx.backup_dir)
                if backed_up:
                    logger.info("backed up before overwriting: %s", backed_up)

        # DAIR-562 F4：显式 overwrite=true 时先释放 ArcPy 工作区缓存与游标句柄再执行覆写。
        run_code = code
        if overwrite and existing_write_targets:
            handle_release = (
                "import gc as _gc_rel\n"
                "_gc_rel.collect()\n"
                "try:\n"
                "    import arcpy as _arcpy_rel\n"
                "    _arcpy_rel.management.ClearWorkspaceCache()\n"
                "except Exception:\n"
                "    pass\n"
            )
            run_code = handle_release + code

        # DAIR-562 F2：写前快照 output/ 下包含 ops 等溯源字段的 JSON 文件
        prov_snapshots = snapshot_provenance_files(Path(ctx.workspace) / "output")
        # DAIR-569 P0：写前快照 output/ 已有正式产物，用于识别「仅 print 未调 set_result 但新写盘」的产出
        out_before = snapshot_output_artifacts(ctx.workspace)

        result = ctx.code_runner.run(run_code, timeout=timeout, workspace=str(ctx.workspace))

        # DAIR-562 F2：写后 diff 校验——ops/溯源列表只允许追加，违规自动回滚原文件
        prov_violations = (
            enforce_provenance_append_only(prov_snapshots, restore_on_violation=True)
            if prov_snapshots
            else []
        )
        if prov_violations:
            first_v = prov_violations[0]
            return Observation(
                ok=False,
                summary=f"溯源字段写盘校验未通过（已回滚原文件）：{first_v.get('reason')}",
                data={"violations": prov_violations, "stdout": (result.stdout or "")[-2000:]},
                error={
                    "type": "ProvenanceAppendOnlyViolation",
                    "message": str(first_v.get("reason") or "ops/溯源字段只允许追加"),
                    "violations": prov_violations,
                },
                hint=(
                    "decisions.json 等文件中的 ops/溯源列表只允许保留原有条目并在末尾追加新记录，"
                    "禁止删除或整段替换已有步骤（已自动恢复原文件）。"
                ),
            )

        artifacts = extract_outputs(result.result, ctx.workspace) if result.ok else []
        if result.ok:
            out_after = snapshot_output_artifacts(ctx.workspace)
            disk_created = diff_created_output_artifacts(out_before, out_after, existing=artifacts)
            if disk_created:
                artifacts = list(artifacts) + disk_created
            summary = f"执行成功（{result.duration_ms} ms）" + (f"：{description}" if description else "")
            if artifacts:
                summary += f"；产出 {len(artifacts)} 个文件"
            for path in artifacts:
                if ctx.state is not None:
                    ctx.state.add_artifact(path)
            soft_hint = _recipe_soft_hint(ctx, description, code)
            data: dict[str, Any] = {"stdout": result.stdout[-4000:], "result": result.result}
            # 覆盖前做了备份要让模型知道：它才知道自己刚改掉了什么、
            # 以及需要时可以怎么回滚。
            if backed_up:
                data["backed_up"] = backed_up
            if overwrite and existing_write_targets:
                data["handles_released"] = True
            # 预警也要能看见：matplotlib 缺字形、UserWarning 之类只写 stderr，
            # 之前成功路径只回传 stdout，导致“中文全变方框”的图一路通过验收。
            warning_hint = ""
            stderr_text = str(result.stderr or "").strip()
            if stderr_text:
                data["stderr"] = stderr_text[-1500:]
                warning_hint = _stderr_warning_hint(stderr_text)
                if warning_hint:
                    summary += "；⚠️ 有执行告警，见 hint"
            hint = "\n".join(part for part in (warning_hint, soft_hint) if part)
            return Observation(
                ok=True,
                summary=summary,
                data=data,
                artifacts=artifacts,
                images=result.display_images[:3],
                hint=hint,
            )
        error = dict(result.error) if isinstance(result.error, dict) else {"type": "Unknown", "message": "execution failed"}
        wedged = bool(
            getattr(result, "kernel_wedged", False)
            or getattr(result, "interrupted", False)
            or error.get("type") == "TimeoutExpired"
            or error.get("kernel_wedged")
        )
        if wedged:
            error["kernel_wedged"] = True
        hint = (
            "内核超时/挂死（kernel_wedged=true）已中断；严禁重试同一动作，请改为轻量方法或总结当前状态。"
            if wedged
            else "请根据 traceback 修正代码后重试；优先检查字段名/坐标系/路径是否存在。"
        )
        recipe_hint = _recipe_hint(ctx, description, code)
        summary = f"代码执行失败: [{error.get('type')}] {error.get('message')}"
        if recipe_hint and not wedged:
            hint = recipe_hint + " 其次：" + hint
            summary += f"；{recipe_hint}"
        fail_data: dict[str, Any] = {
            "stdout": (result.stdout or "")[-3000:],
            "stderr": (result.stderr or "")[-2000:],
        }
        if wedged:
            fail_data["kernel_wedged"] = True
        return Observation(
            ok=False,
            summary=summary,
            data=fail_data,
            error=error,
            hint=hint,
        )

    registry.register(
        EngineTool(
            name="execute_code",
            description=(
                "在 ArcGIS Pro 的持久 Python 内核中执行 ArcPy 代码。代码里可直接 import arcpy，"
                "并用 set_result(字典) 返回结果（建议包含 output 路径）。失败会返回完整错误与 traceback，"
                "应据此修正代码重试。这是完成 GIS 分析/制图的主要手段。"
                "所有产出必须写入 workspace/output 目录；output/ 正式产出默认 write-once，二次覆写需传 overwrite=true。"
            ),
            parameters={
                "type": "object",
                "properties": {
                    "code": {"type": "string", "description": "要执行的完整 Python/ArcPy 代码"},
                    "description": {"type": "string", "description": "这一步做什么（用于日志与报告）"},
                    "timeout_seconds": {
                        "type": "integer",
                        "description": "本步总预算（秒，含自动修复重跑），默认 120（上限 120）；超时会中断并记 kernel_wedged=true",
                    },
                    "overwrite": {
                        "type": "boolean",
                        "description": "若本步需覆盖或删除 output/ 下已存在的正式产出，必须显式设为 true（系统先释放句柄再执行）；默认 false",
                    },
                },
                "required": ["code"],
            },
            handler=_execute_code,
        )
    )

    # ---------------------------------------------------------- read_document
    def _read_document(args: dict[str, Any], ctx: EngineContext) -> Observation:
        from ..requirements.extractor import read_document_text

        path = str(args.get("path", "") or "")
        max_chars = int(args.get("max_chars", 20000) or 20000)
        target, tried = _resolve_path(ctx, path)
        if target is None:
            message = _missing_path_message(path, tried)
            return Observation(
                ok=False,
                summary=f"文档不存在: {message}",
                error={"type": "FileNotFound", "message": message},
            )
        try:
            text = read_document_text(target, max_chars)
        except Exception as exc:
            return Observation(
                ok=False,
                summary=f"文档解析失败: {exc}",
                error={"type": type(exc).__name__, "message": str(exc)},
            )
        return Observation(
            ok=True,
            summary=f"已读取 {target.name}（{len(text)} 字符）",
            data={"path": str(target), "text": text, "total_chars": len(text)},
        )

    registry.register(
        EngineTool(
            name="read_document",
            description="读取 docx/pdf/txt 文档正文，用于解析任务书、需求文档。",
            parameters={
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "文档路径（可相对 workspace）"},
                    "max_chars": {"type": "integer", "description": "最多返回字符数，默认 20000"},
                },
                "required": ["path"],
            },
            handler=_read_document,
            readonly=True,
        )
    )

    # ---------------------------------------------------------------- read_file
    def _read_file(args: dict[str, Any], ctx: EngineContext) -> Observation:
        """读任意文本文件（技能正文、脚本、配置等）。

        技能（``SKILL.md``）和它自带的脚本都是普通文本，而 ``read_document``
        只认 docx/pdf/txt——没有这个工具，即便告诉模型“有 skill 可用”，它也读不到。
        """
        path = str(args.get("path", "") or "")
        max_chars = int(args.get("max_chars", 40000) or 40000)
        target, tried = _resolve_path(ctx, path)
        if target is None or not target.is_file():
            return Observation(
                ok=False,
                summary=f"文件不存在: {_missing_path_message(path, tried)}",
                error={"type": "FileNotFound"},
            )
        try:
            text = target.read_text(encoding="utf-8", errors="replace")
        except Exception as exc:
            return Observation(
                ok=False,
                summary=f"读取失败: {exc}",
                error={"type": type(exc).__name__, "message": str(exc)},
            )
        total = len(text)
        truncated = total > max_chars
        if truncated:
            text = text[:max_chars] + f"\n\n…（已截断，原文 {total} 字符）"
        return Observation(
            ok=True,
            summary=f"已读取 {target.name}（{total} 字符{'，已截断' if truncated else ''}）",
            data={"path": str(target), "text": text, "total_chars": total, "truncated": truncated},
        )

    registry.register(
        EngineTool(
            name="read_file",
            description=(
                "读取任意文本文件（.md/.txt/.py/.json 等），用于查看技能正文（SKILL.md）、"
                "技能自带脚本、配置或说明文档。二进制文档（docx/pdf）改用 read_document。"
            ),
            parameters={
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "文件路径（可相对 workspace）"},
                    "max_chars": {"type": "integer", "description": "最多返回字符数，默认 40000"},
                },
                "required": ["path"],
            },
            handler=_read_file,
            readonly=True,
        )
    )

    # ---------------------------------------------------------------- run_skill
    def _run_skill(args: dict[str, Any], ctx: EngineContext) -> Observation:
        """把一个技能的 SKILL.md 全文读进对话（progressive disclosure 的第二步）。

        常驻上下文里只有技能名+描述（便宜）；真正要用时才把全文拉进来。
        """
        from ..skills.catalog import discover_skills, read_skill_text

        name = str(args.get("name", "") or "").strip()
        if not name:
            return Observation(ok=False, summary="必须给技能名", error={"type": "BadArgs"})
        skills = discover_skills(ctx.workspace)
        chosen = None
        for item in skills:
            if item.name.lower() == name.lower().lstrip("/"):
                chosen = item
                break
        if chosen is None:
            available = ", ".join(item.name for item in skills[:20]) or "（无）"
            return Observation(
                ok=False,
                summary=f"没找到技能 {name}；可用技能：{available}",
                error={"type": "SkillNotFound"},
            )
        text = read_skill_text(chosen)
        return Observation(
            ok=True,
            summary=f"已加载技能 {chosen.name}（{len(text)} 字符，脚本目录 {chosen.root}）",
            data={
                "name": chosen.name,
                "description": chosen.description,
                "root": str(chosen.root),
                "skill_file": str(chosen.skill_file),
                "text": text,
            },
        )

    registry.register(
        EngineTool(
            name="run_skill",
            description=(
                "加载某个技能的完整说明（SKILL.md 正文）。当任务与“可用技能”列表中某个技能的"
                "描述吻合时（例如用户要写 Word 文档 / 读 PDF / 做幻灯片），必须先调用它读到全文，"
                "再严格按其中的步骤执行；技能自带的脚本用 execute_code 运行。"
            ),
            parameters={
                "type": "object",
                "properties": {
                    "name": {"type": "string", "description": "技能名（与技能列表一致）"},
                },
                "required": ["name"],
            },
            handler=_run_skill,
        )
    )

    # -------------------------------------------------------------- run_recipe
    def _run_recipe(args: dict[str, Any], ctx: EngineContext) -> Observation:
        if ctx.recipes is None:
            return Observation(ok=False, summary="配方库不可用", error={"type": "NoRecipes"})
        recipe_id = str(args.get("recipe_id", "") or "")
        params = args.get("params") or {}
        if not isinstance(params, dict):
            return Observation(ok=False, summary="params 必须是对象", error={"type": "BadParams"})
        raw_timeout = args.get("timeout_seconds")
        try:
            timeout = float(raw_timeout) if raw_timeout else None
        except (TypeError, ValueError):
            timeout = None
        params = dict(params)
        # S5-B：缺的必填参数按契约自动绑定（唯一定位才填；有歧义就留空并报候选）。
        autobind = bool(getattr(ctx, "recipe_autobind", True))
        bound: dict[str, Any] = {}
        ambiguous: dict[str, list[str]] = {}
        if autobind:
            getter = getattr(ctx.recipes, "get", None)
            recipe = getter(recipe_id) if callable(getter) else None
            if recipe is not None:
                bound, ambiguous = _autobind_recipe_params(
                    recipe, params, _recipe_contract(ctx)
                )
        observation = ctx.recipes.run(recipe_id, {**bound, **params}, ctx, timeout=timeout)
        _annotate_recipe_binding(observation, bound, ambiguous, enabled=autobind)
        if not observation.ok:
            _append_recipe_alternatives(observation, ctx, recipe_id)
        return observation

    registry.register(
        EngineTool(
            name="run_recipe",
            description=(
                "执行已验证的 GIS 方法论配方（如投影、分级设色、缓冲区、2SFCA 可达性）。"
                "先用 list_recipes 查看可用配方与参数；配方执行后会自动跑其自带的验证断言。"
                "缺的必填参数会按数据契约自动绑定（只填能唯一定位的；有歧义时不填，"
                "结果里的 bound_params / ambiguous 会说明）。"
            ),
            parameters={
                "type": "object",
                "properties": {
                    "recipe_id": {"type": "string", "description": "配方 id"},
                    "params": {
                        "type": "object",
                        "description": "配方参数键值对（缺的必填项会按契约自动绑定）",
                    },
                    "timeout_seconds": {
                        "type": "number",
                        "description": "可选：覆盖执行超时秒数（缓冲区分区统计等重活建议 1800 以上）",
                    },
                },
                "required": ["recipe_id", "params"],
            },
            handler=_run_recipe,
        )
    )

    # -------------------------------------------------------------- create_map
    def _create_map(args: dict[str, Any], ctx: EngineContext) -> Observation:
        """直接调制图引擎出图（不需要写代码，也不要去读 cartography 源码）。

        实测（14 届 4a-2）：任务要求“迁移方向箭头 + 年份标注”，模型找不到
        overlay 的用法，只好反复用 execute_code 读我们自己的源码（80+ 轮），
        而 `overlay` 本来就支持——只是没有工具面把它暴露出来。
        """
        output_path = str(args.get("output_path", "") or "").strip()
        if not output_path:
            return Observation(ok=False, summary="缺少 output_path", error={"type": "BadArgs"})
        layers = [str(item) for item in (args.get("layers") or []) if str(item).strip()]
        if not layers:
            return Observation(ok=False, summary="缺少 layers（至少一个图层路径）", error={"type": "BadArgs"})
        # 相对路径先按 workspace 解析成**绝对路径**：内核的 cwd 不一定是 workspace，
        # 而 addDataFromPath 碰到相对路径会把本地数据当成 Web 服务去解析，报
        # “AUTOMATIC 失败…web_service_type”（已复现）。create_map 内部也会再解析一次，
        # 这里做是为了不依赖内核 cwd。
        layers = [str(_resolve_path(ctx, item)[0] or (Path(ctx.workspace) / item)) for item in layers]

        intent: dict[str, Any] = {}
        for key in (
            "title", "theme", "region", "scale", "purpose", "medium", "orientation",
            "legend_labels", "style_profile", "field", "name",
            # 渲染与分级：以前这些只存在于“直接写代码”的路径里，调 create_map 的人
            # 只能去读 cartography 源码猜（实测 214 次读源码里最多的就是这几类）。
            "mode", "explicit_bounds", "class_bounds", "classification", "color_ramp",
            "category_names", "category_colors", "category_order", "legend_title",
            "map_kind", "note",
            # 合规闸门（P1-2）的三个声明：图面已标的审图号、未送审水印、对外/内部用途。
            # 闸门读的是“图面文字 + 声明”，不读像素（见 docs/compliance.md）。
            "approval_number", "watermark", "audience",
        ):
            if args.get(key):
                intent[key] = args[key]
        if isinstance(args.get("overlay"), dict):
            intent["overlay"] = args["overlay"]
        if isinstance(args.get("overrides"), dict):
            intent["overrides"] = args["overrides"]
        if args.get("fields"):
            intent["fields"] = args["fields"]

        aprx_path = str(args.get("aprx_path", "") or "")
        # 数据目录里与本次图层相关的登记记录（来源/许可）。拿不到就是 None，
        # rule② 据此不下“来源未登记”的结论 —— 没证据不等于没登记。
        try:
            from ..compliance.facts import catalog_rows_for

            catalog_rows = catalog_rows_for(ctx.catalog, layers)
        except Exception:
            catalog_rows = None
        code = (
            "from gis_cli.cartography import create_map\n"
            f"_r = create_map({layers!r}, {intent!r}, output_path={output_path!r}, "
            f"aprx_path={aprx_path!r}, catalog_rows={catalog_rows!r}, code_runner=None)\n"
            # 设计规格边车（同名 .spec.json）：制图配方里有这一步，create_map 没有。
            # 后果是同一个任务两条出图路径证据不一致：模型用 create_map 出图时
            # 验收找不到 .spec.json，判“未统一图例”并把 agent 逼去反复重做
            # （14 届任务四a 实测：89 轮、10 次 create_map、一个 spec 也没留下）。
            "import json as _json, os as _os\n"
            "try:\n"
            "    _out = str(_r.get('output') or '')\n"
            "    if _out:\n"
            "        _sp = _os.path.splitext(_out)[0] + '.spec.json'\n"
            "        _payload = {k: v for k, v in _r.items() if k != 'spec'}\n"
            # 渲染器也要落盘：验收入口（recipes.store 的 map_layout_ok）读的就是这个边车，
            # 少了 renderer 它就无法区分“分类图例”与“分级图例”，会对同一张图得出
            # 与运行内体检相反的结论（DAIR-35：交付 .aprx 图例“193,834”被判“不整齐”）。
            "        _payload['renderer'] = (_r.get('spec') or {}).get('renderer') or {}\n"
            "        with open(_sp, 'w', encoding='utf-8') as _fh:\n"
            "            _json.dump(_payload, _fh, ensure_ascii=False, indent=2)\n"
            "        _r['spec_path'] = _sp\n"
            "except Exception as _e:\n"
            "    _r['spec_error'] = str(_e)[:200]\n"
            "set_result(_r)\n"
        )
        # 制图引擎自己要在 ArcGIS 解释器（内核）里跑，所以固定走 code_runner；
        # 不要在这里直接用 create_map（benchmark/CLI 的 venv 没有 arcpy）。
        result = ctx.code_runner.run(code, timeout=float(args.get("timeout_seconds") or 900), workspace=str(ctx.workspace))
        if not result.ok:
            detail = ""
            if isinstance(result.error, dict):
                detail = str(result.error.get("message") or result.error.get("type") or "")
            return Observation(
                ok=False,
                summary=f"出图失败: {detail[:300]}",
                error=result.error,
                data={"stdout": result.stdout[-2000:], "stderr": result.stderr[-1500:]},
                hint="看 traceback 修正参数；overlay 的坐标系必须与图层一致（数据坐标，不是像素）。",
            )
        payload = result.result if isinstance(result.result, dict) else {}
        # 质量分（0–100 + 三维度 + 扣分明细）只是**信息**：挂在 data 上给人看，
        # 不参与下面的 ok 判定——闸门仍然是 qc_ok / map_layout，不新增硬失败。
        payload = dict(payload)
        if isinstance(payload.get("qc"), dict):
            from ..cartography.score import score_layout

            payload["quality"] = score_layout(payload["qc"]).to_dict()
        artifacts = extract_outputs(
            [output_path, aprx_path, payload.get("spec"), payload.get("output"), payload.get("aprx")],
            ctx.workspace,
        )
        if ctx.state is not None:
            for path in artifacts:
                ctx.state.add_artifact(path)
        qc_ok = payload.get("qc_ok")
        compliance = payload.get("compliance") if isinstance(payload.get("compliance"), dict) else {}
        compliance_findings = compliance.get("findings") if isinstance(compliance.get("findings"), list) else []
        summary = f"出图完成：{output_path}"
        if qc_ok is not None:
            summary += f"（版面体检 {'通过' if qc_ok else '未通过'}）"
        if compliance_findings:
            summary += f"（合规{'阻断' if compliance.get('blocked') else '提醒'} {len(compliance_findings)} 项）"
        if qc_ok is False:
            # 体检不通过**不能放行**：以前这里返回 ok=True，模型看到“未通过”也照样
            # 走到 finish，交付的 .aprx 就带着未取整的图例标签（DAIR-32 基准 4a 实测）。
            # 产物照常登记（已经落盘，丢掉反而会重复出图），但必须让模型看见失败并修掉。
            qc_detail = str(payload.get("qc_summary") or "")[:400]
            return Observation(
                ok=False,
                summary=f"版面体检未通过：{output_path}",
                data=payload,
                artifacts=artifacts,
                error={"type": "LayoutQCFailed", "message": qc_detail},
                hint=(
                    f"版面无问题前不要交付。体检问题：{qc_detail}\n"
                    "按提示改参数重出：图例类名带原始浮点 → unique 模式改用 mode=graduated + "
                    "explicit_bounds 显式分级（或用 category_names 给可读类名）；分界值不整齐 → "
                    "explicit_bounds 传整齐的上界；元素越界/压盖/压数据 → 用 overrides 调位置或换 style_profile；"
                    "比例尺刻度不整齐 → 按体检给出的「每格值 + 段数 + 元素宽」改（条长=元素宽×比例尺分母÷1000）。"
                ),
            )
        if compliance.get("blocked"):
            # 阻断级不能放行：图已经出了（产物照常登记），但不能当作可对外交付的成果。
            # 跟版面体检同一处理：ok=false 把问题摆到模型眼前，修完再重出。
            blocked = [item for item in compliance_findings if item.get("level") == "block"]
            detail = "；".join(str(item.get("message") or "") for item in blocked[:3])
            advice = " ".join(str(item.get("advice") or "") for item in blocked[:2])
            return Observation(
                ok=False,
                summary=f"合规闸门阻断：{output_path}",
                data=payload,
                artifacts=artifacts,
                error={"type": "ComplianceBlocked", "message": detail[:400]},
                hint=(
                    f"这张图不能直接交付（闸门只做提示与阻断，不做合规判定）：{detail}\n{advice}\n"
                    "处理方式：给 create_map 传 approval_number（已取得审图号）或 watermark=\"未送审·不得对外发布\""
                    "（按内部图件交付，水印请同时用 overlay.labels 画到图上），或用已送审的底图重出；"
                    "确实无法解决时如实告知用户，不要绕开闸门。"
                ),
            )
        return Observation(
            ok=True,
            summary=summary,
            data=payload,
            artifacts=artifacts,
            hint=(
                "合规提醒（不阻断交付）：" + "；".join(str(item.get("message") or "") for item in compliance_findings[:3])
                if compliance_findings
                else ""
            ),
        )

    registry.register(
        EngineTool(
            name="create_map",
            # 长规则（分级渲染 / 叠加层 / 版式微调 / 比例尺刻度 / 合规闸门）搬进
            # 技能 workspace/skills/create-map/SKILL.md：工具描述每轮都进上下文，
            # 原来 1180 字里大半只有真出图时才用得上。这里只留做什么 + 4 个最常用
            # 参数 + 指针，完整规则按需 run_skill 读（DAIR-495）。
            description=(
                "出地图（含版面自修复）：传图层与设计意图 → JPG + 可编辑 .aprx，版面自动设计并体检。"
                "最常用参数：layers、output_path、title、field。"
                "完整参数（分级渲染/叠加层/版式覆盖/比例尺刻度/合规闸门）"
                "见技能 create-map（run_skill create-map）。"
            ),
            parameters={
                "type": "object",
                "properties": {
                    "layers": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "图层路径，按绘制顺序（先画的在下层）",
                    },
                    "output_path": {"type": "string", "description": "输出 JPG 路径"},
                    "aprx_path": {"type": "string", "description": "可选：输出 .aprx 路径（默认同名）"},
                    "title": {"type": "string", "description": "图名"},
                    "theme": {"type": "string", "description": "图主题材（写进图例标题）"},
                    "region": {"type": "string", "description": "区域名"},
                    "scale": {"type": "string", "description": "尺度词（如 1982-2001 年）"},
                    "purpose": {"type": "string", "description": "用途：distribution/evaluation/competition"},
                    "field": {"type": "string", "description": "分级/分类字段"},
                    "legend_labels": {"type": "string", "description": "图例标签：semantic/range/both"},
                    "style_profile": {"type": "string", "description": "风格档位：competition_standard/screen_report/dense_raster"},
                    "mode": {
                        "type": "string",
                        "description": "渲染器：graduated 分级 / unique 分类 / raster_stretch 栅格拉伸 / single 单色（不传则自动判断）",
                    },
                    "explicit_bounds": {
                        "type": "string",
                        "description": "显式分级上界，逗号分隔（如 0,2,4,6,8）。多图共用一套图例时传同一个值",
                    },
                    "class_bounds": {"type": "string", "description": "explicit_bounds 的别名"},
                    "classification": {
                        "type": "string",
                        "description": "自动分级方法：quantile/natural/interval（未给显式分级时生效）",
                    },
                    "color_ramp": {"type": "string", "description": "色带名（如 Purples/Reds/Greens/Blues）"},
                    "category_names": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "unique 模式的类别名（按代码顺序）",
                    },
                    "category_colors": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "unique 模式的类别配色 #RRGGBB（与 category_names 对应）",
                    },
                    "map_kind": {"type": "string", "description": "图种词，拼进图名（如 分布图/评价图）"},
                    "note": {"type": "string", "description": "附注，写进设计记录"},
                    "overlay": {
                        "type": "object",
                        "description": (
                            '叠加层：{"arrows":[{"from":[x,y],"to":[x,y],"label":"1982→1983"}], '
                            '"labels":[{"at":[x,y],"text":"1982"}]}，坐标为数据坐标'
                        ),
                    },
                    "overrides": {"type": "object", "description": "强制覆盖设计（点路径，如 scale_bar.element_width_mm）"},
                    "approval_number": {
                        "type": "string",
                        "description": "可选：图面已标注的审图号（形如 GS(2023)1234号）。国界/敏感要素图没有它会被合规闸门阻断",
                    },
                    "watermark": {
                        "type": "string",
                        "description": "可选：图面上的未送审水印文字（如「未送审·不得对外发布」，建议同时用 overlay.labels 画上去）",
                    },
                    "audience": {
                        "type": "string",
                        "description": "可选：public（对外图件，默认）/ internal（内部使用、送审前）",
                    },
                    "timeout_seconds": {"type": "number", "description": "可选：执行超时秒数"},
                },
                "required": ["layers", "output_path"],
            },
            handler=_create_map,
        )
    )

    # ------------------------------------------------------------ list_recipes
    def _list_recipes(args: dict[str, Any], ctx: EngineContext) -> Observation:
        if ctx.recipes is None:
            return Observation(ok=False, summary="配方库不可用", error={"type": "NoRecipes"})
        query = str(args.get("query", "") or "").strip()
        if not query and hasattr(ctx.recipes, "catalog_digest"):
            # 空查询＝看总目录：避免逐个关键词试探
            return Observation(
                ok=True,
                summary=f"配方总目录（{len(ctx.recipes.all())} 个）",
                data={"catalog": ctx.recipes.catalog_digest()},
            )
        items = ctx.recipes.search(query)
        return Observation(
            ok=True,
            summary=f"找到 {len(items)} 个配方",
            data={"recipes": items},
        )

    registry.register(
        EngineTool(
            name="list_recipes",
            description="检索配方：给关键词返回配方 id/用途/参数/前置条件；query 留空返回按类别分组的全部配方目录。",
            parameters={
                "type": "object",
                "properties": {"query": {"type": "string", "description": "关键词；留空表示全部"}},
            },
            handler=_list_recipes,
            readonly=True,
        )
    )

    # ---------------------------------------------------------- list_templates
    def _list_templates(args: dict[str, Any], ctx: EngineContext) -> Observation:
        from ..recipes.backends import runner_backends

        if ctx.templates is None:
            return Observation(ok=False, summary="模板库不可用", error={"type": "NoTemplates"})
        query = str(args.get("query", "") or "").strip()
        available = runner_backends(ctx.code_runner)
        items = []
        for template in ctx.templates.search(query):
            info = template.to_dict()
            # 本机能跑吗：执行器没声明能力时不猜（None），避免误报“跑不了”。
            info["runnable"] = (
                None if available is None else bool(set(template.backend) & available)
            )
            items.append(info)
        summary = f"模板目录（{len(items)} 个）" if not query else f"找到 {len(items)} 个模板"
        return Observation(ok=True, summary=summary, data={"templates": items})

    registry.register(
        EngineTool(
            name="list_templates",
            description=(
                "列出民生模板：每个模板需要的输入（用途/类型/是否必需）、支持的执行后端、配方链。"
                "query 留空返回全部；确认数据齐了再用 run_template 一次跑完整条链。"
            ),
            parameters={
                "type": "object",
                "properties": {"query": {"type": "string", "description": "关键词；留空表示全部"}},
            },
            handler=_list_templates,
            readonly=True,
        )
    )

    # ----------------------------------------------------------- run_template
    def _run_template(args: dict[str, Any], ctx: EngineContext) -> Observation:
        if ctx.templates is None:
            return Observation(ok=False, summary="模板库不可用", error={"type": "NoTemplates"})
        template_id = str(args.get("template_id", "") or "").strip()
        data = args.get("data") or {}
        if not isinstance(data, dict):
            return Observation(ok=False, summary="data 必须是对象（输入名 → 路径/值）", error={"type": "BadParams"})
        output_dir = str(args.get("output_dir", "") or "").strip() or None
        raw_timeout = args.get("timeout_seconds")
        try:
            timeout = float(raw_timeout) if raw_timeout else None
        except (TypeError, ValueError):
            timeout = None
        return ctx.templates.run(
            template_id, data, ctx, output_dir=output_dir, timeout=timeout
        )

    registry.register(
        EngineTool(
            name="run_template",
            description=(
                "按模板 manifest 跑配方链：自动把上一步的产物绑给下一步，逐步执行配方自带断言，"
                "最后跑模板级断言。返回每一步的 recipe_id / 参数 / 成败 / 产物路径与断言明细。"
            ),
            parameters={
                "type": "object",
                "properties": {
                    "template_id": {"type": "string", "description": "模板 id（见 list_templates）"},
                    "data": {
                        "type": "object",
                        "description": "输入名 → 路径/值，如 {\"zones\": \"input/zones.shp\", \"population_raster\": \"input/pop.tif\"}",
                    },
                    "output_dir": {
                        "type": "string",
                        "description": "可选：产物目录（默认 workspace/output/<模板id>，相对路径按工作区解析）",
                    },
                    "timeout_seconds": {
                        "type": "number",
                        "description": "可选：每一步的执行超时秒数（重的统计步骤建议 1800 以上）",
                    },
                },
                "required": ["template_id"],
            },
            handler=_run_template,
        )
    )

    # --------------------------------------------------------- view_image
    def _view_image(args: dict[str, Any], ctx: EngineContext) -> Observation:
        """让模型看一眼产出的图片（地图/统计图）。模型需支持识图。"""
        from ..runtime.image_input import is_image_path

        raw = str(args.get("path", "") or "").strip()
        if not raw:
            return Observation(ok=False, summary="path 为空", error={"type": "BadRequest"})
        resolved, _tried = _resolve_path(ctx, raw)
        path = resolved if resolved is not None else (Path(raw) if Path(raw).is_absolute() else (ctx.workspace / raw))
        if not path.exists():
            return Observation(
                ok=False, summary=f"图片不存在: {path}", error={"type": "FileNotFound"}
            )
        if not is_image_path(path):
            return Observation(
                ok=False, summary=f"不是图片文件: {path.name}", error={"type": "NotImage"}
            )
        size_kb = path.stat().st_size / 1024
        return Observation(
            ok=True,
            summary=(
                f"已加载图片供你查看（{path.name}，{size_kb:.0f} KB）。"
                "请核对图面：图名/图例/比例尺/指北针是否齐全且可读，中文有无方框乱码，"
                "图幅有无被裁切或大面积空白；有问题则修正后重新导出。"
            ),
            data={"path": str(path)},
            images=[str(path)],
        )

    registry.register(
        EngineTool(
            name="view_image",
            description=(
                "查看一张产出图片（地图/统计图/截图），用于核对图面质量：图名/图例/比例尺是否齐全、"
                "中文是否可读（有无方框）、地图是否被裁切或空白。模型支持识图时才看得见内容。"
            ),
            parameters={
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "图片路径（可相对 workspace）"},
                },
                "required": ["path"],
            },
            handler=_view_image,
        )
    )

    # --------------------------------------------------------- verify_outputs
    def _persist_verdict(workspace: Path, verdict: dict[str, Any]) -> str:
        """完整 verdict 落盘到 ``<workspace>/.gis_agent/verdicts/``，返回相对路径。

        返回给模型的是瘦身版（summary + missing/problems 各前 5 条），
        ``structural`` 全量记录与 ``semantic`` 逐条结论留在文件里按需再读。
        落盘失败不影响验收本身，只是没有完整件可查（回空路径）。
        """
        try:
            directory = Path(workspace) / ".gis_agent" / "verdicts"
            directory.mkdir(parents=True, exist_ok=True)
            seq = 0
            for path in directory.glob("verdict_*.json"):
                try:
                    seq = max(seq, int(path.stem.split("_", 1)[1]))
                except (IndexError, ValueError):
                    continue
            target = directory / f"verdict_{seq + 1:04d}.json"
            target.write_text(
                json.dumps(verdict, ensure_ascii=False, indent=2, default=str),
                encoding="utf-8",
            )
            return str(target.relative_to(Path(workspace))).replace("\\", "/")
        except Exception as exc:  # pragma: no cover - 落盘失败不许把验收带崩
            logger.warning("完整 verdict 落盘失败: %s", exc)
            return ""

    def _slim_verdict(verdict: dict[str, Any], verdict_path: str) -> dict[str, Any]:
        """给模型看的验收摘要：只留可操作字段，全量记录已落盘。"""
        missing = [str(item) for item in (verdict.get("missing") or [])]
        problems = [str(item) for item in (verdict.get("problems") or [])]
        return {
            "pass": bool(verdict.get("pass")),
            "summary": str(verdict.get("summary", "")),
            "missing": missing[:5],
            "missing_total": len(missing),
            "problems": problems[:5],
            "problems_total": len(problems),
            "repair_hint": str(verdict.get("repair_hint", "")),
            "verdict_path": verdict_path,
        }

    def _verify_outputs(args: dict[str, Any], ctx: EngineContext) -> Observation:
        if ctx.verifier is None:
            return Observation(ok=False, summary="验证器不可用", error={"type": "NoVerifier"})
        verdict = ctx.verifier.verify(ctx.state)
        # 完整 verdict 里有 ``structural`` 全量记录与 ``semantic`` 逐条结论，
        # 直接塞回上下文是几千字（模型每轮都要重读）。瘦身版够它决定下一步，
        # 细节落盘按需再读。``finish`` 不走这里，返回结构不受影响。
        slim = _slim_verdict(verdict, _persist_verdict(ctx.workspace, verdict))
        return Observation(
            ok=bool(verdict.get("pass")),
            summary=verdict.get("summary", ""),
            data=slim,
            hint=verdict.get("repair_hint", ""),
        )

    registry.register(
        EngineTool(
            name="verify_outputs",
            description="对当前产出做结构化验收（文件存在/要素数/坐标系/字段/栅格/图片非空白），返回逐条结论。",
            parameters={"type": "object", "properties": {}},
            handler=_verify_outputs,
        )
    )

    # ------------------------------------------------------------ web_search
    def _web_search(args: dict[str, Any], ctx: EngineContext) -> Observation:
        """联网搜索（查 ArcPy API / WKID / 报错信息）。

        没网时不报错也不崩：返回一条明确的失败观察，模型据此改用已有知识。
        竞赛现场常常无网，所以这是**常规路径**而不是异常路径。
        """
        from . import web_search as ws

        query = str(args.get("query", "") or "").strip()
        if not query:
            return Observation(ok=False, summary="query 为空", error={"type": "BadRequest"})
        try:
            limit = int(args.get("max_results", 5) or 5)
        except (TypeError, ValueError):
            limit = 5
        payload = ws.search(query, limit=limit)
        results = payload.get("results") or []
        if not results:
            reason = payload.get("error") or "无结果"
            return Observation(
                ok=False,
                summary=f"联网搜索未成功（{reason}）。可改用已有知识继续，或换关键词再试。",
                data={"query": query, "backend": payload.get("backend", "")},
                hint=(
                    "搜索不可用不等于任务做不下去：先看数据目录、配方库和文档，"
                    "不要因为搜索失败而停下来反复重试。"
                ),
            )
        body = ws.format_results(payload)
        return Observation(
            ok=True,
            summary=(
                f"搜索到 {len(results)} 条结果（{payload.get('backend', '')}）。"
                "结果只作参考，具体参数仍以本地数据和文档为准。"
            ),
            data={"query": query, "backend": payload.get("backend", ""), "text": body},
        )

    registry.register(
        EngineTool(
            name="web_search",
            description=(
                "联网搜索 GIS 资料（ArcPy/ArcGIS Pro 最新 API、坐标系 WKID、报错信息、ESRI 文档）。"
                "仅在本地数据目录、配方、文档都查不到时使用；没网时会明确告诉你不可用，"
                "请改用已有知识继续，不要反复重试。"
            ),
            parameters={
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "搜索关键词"},
                    "max_results": {
                        "type": "integer",
                        "description": "最多返回几条（默认 5，上限 8）",
                    },
                },
                "required": ["query"],
            },
            handler=_web_search,
            # 只读且无副作用，可与其他只读工具并发
            readonly=True,
        )
    )

    # --------------------------------------------------------------- ask_user
    def _ask_user(args: dict[str, Any], ctx: EngineContext) -> Observation:
        question = str(args.get("question", "") or "").strip()
        options = args.get("options") or []
        if not question:
            return Observation(ok=False, summary="question 不能为空", error={"type": "BadParams"})
        return Observation(
            ok=True,
            summary=f"等待用户回答: {question}",
            data={"awaiting_user": True, "question": question, "options": options},
        )

    registry.register(
        EngineTool(
            name="ask_user",
            description=(
                "向用户提问以澄清需求（数据位置、目标坐标系、输出格式等）。"
                "只在信息缺失且无法从数据目录推断时使用；能自己查就不要问。"
            ),
            parameters={
                "type": "object",
                "properties": {
                    "question": {"type": "string", "description": "要问的问题"},
                    "options": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "可选项（可选）",
                    },
                },
                "required": ["question"],
            },
            handler=_ask_user,
        )
    )

    # --------------------------------------------------------------- delegate
    def _delegate(args: dict[str, Any], ctx: EngineContext) -> Observation:
        factory = ctx.extra.get("subagent_factory")
        if factory is None:
            return Observation(
                ok=False,
                summary="子代理不可用（engine.subagent_enabled 未开）",
                error={"type": "NoSubagent", "message": "delegate is disabled in engine config"},
            )
        task = str(args.get("task", "") or "").strip()
        if len(task) < 10:
            return Observation(
                ok=False,
                summary="task 太短：子代理看不到你的对话，任务必须自包含",
                error={"type": "BadParams", "message": "task must be self-contained"},
                hint="把数据路径、字段名、坐标系、输出位置、验收标准写进 task。",
            )
        try:
            result = factory(
                task=task,
                acceptance=str(args.get("acceptance", "") or ""),
                max_turns=args.get("max_turns"),
                tools=args.get("tools"),
            )
        except Exception as exc:  # 子代理自身的问题不能把父的 run 拖挂
            logger.exception("delegate crashed")
            return Observation(
                ok=False,
                summary=f"子代理启动失败: {exc}",
                error={"type": type(exc).__name__, "message": str(exc)},
                hint="可以自己接着做，或把任务改小后再派一次。",
            )
        return result.to_observation()

    registry.register(
        EngineTool(
            name="delegate",
            description=(
                "把一个**自包含**的子任务交给子代理：它有自己的对话上下文，只把结论交回。\n"
                "适合：预计 >10 轮、有独立产物的整块工作（例：“用 kernel_density 出 4 张共用图例的密度图”）。\n"
                "不适合：3~5 步就能做完的活儿（每个子代理的固定开销约 1.5 万 token，拆小了更贵）、"
                "需要你边看结果边决策的连续调试。\n"
                "task 必须自包含：子代理看不到你的对话历史，数据路径、字段名、坐标系、输出位置、"
                "验收标准都要写清楚。子代理没有 ask_user，也不能再派子代理。"
            ),
            parameters={
                "type": "object",
                "properties": {
                    "task": {
                        "type": "string",
                        "description": "子任务描述（自包含：数据路径/字段/坐标系/输出位置/要交什么）",
                    },
                    "acceptance": {
                        "type": "string",
                        "description": "这段的验收标准（写进子代理的需求清单，例如“4 个 kde 栅格 + 4 张 jpg”）",
                    },
                    "max_turns": {
                        "type": "integer",
                        "description": "子代理最多几轮，默认 30（夹在 5~60）",
                    },
                    "tools": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "可选：只给子代理这些工具（如纯调研只给 catalog_query/read_file）",
                    },
                },
                "required": ["task"],
            },
            handler=_delegate,
        )
    )

    # ------------------------------------------------------ 分析正确性双复核
    def _assertion_check(args: dict[str, Any], ctx: EngineContext) -> Observation:
        """跑守恒/拓扑/量纲断言（独立于配方，也不调模型）。

        复核 subagent 用它把「claim 的自报数字」和「从数据量测的事实」对上。
        ``facts`` 可复用系统已经量测好的摘要（省一次内核往返），也可以只给
        ``paths`` 让这里重新量测。
        """
        from ..review import ReviewClaim, collect_facts, run_assertions

        claim = ReviewClaim.from_dict(args.get("claim") or {})
        raw_facts = args.get("facts")
        facts: dict[str, Any] | None = (
            raw_facts if isinstance(raw_facts, dict) and isinstance(raw_facts.get("datasets"), dict) else None
        )
        if facts is None:
            paths = args.get("paths") or claim.data_paths
            if not paths:
                paths = list(getattr(getattr(ctx, "state", None), "artifacts", []) or [])
            facts = collect_facts(
                paths,
                workspace=ctx.workspace,
                runner=ctx.code_runner,
                group_fields=args.get("group_fields") or {},
            )
        specs = args.get("assertions")
        report = run_assertions(specs if isinstance(specs, list) else None, facts, claim)
        return Observation(
            ok=not report.errors,
            summary=report.summary,
            data={
                "report": report.to_dict(),
                "facts_paths": list(facts.get("paths") or []),
                "datasets": sorted((facts.get("datasets") or {}).keys()),
                "facts": facts,
            },
            error=(
                {"type": "AssertionError", "message": "；".join(report.errors[:3])}
                if report.errors
                else None
            ),
            hint=(
                "断言写错或事实缺失不会自动判失败：先看 report.errors / report.skipped；"
                "缺事实时把 paths 指向真实数据再跑一次。"
                if (report.errors or report.skipped)
                else ""
            ),
        )

    registry.register(
        EngineTool(
            name="assertion_check",
            description=(
                "对「主代理自报的数字（claim）」跑守恒/拓扑/量纲断言，返回逐条结论。\n"
                "守恒：分项合计 == 总量、分区值 == 源数据分组汇总、分区面积合计 == 总面积；\n"
                "拓扑：非法几何、重叠率、覆盖缺口、结果超出研究区、要素数变化有无解释；\n"
                "量纲：CRS 单位与声明单位是否匹配（米 vs 度）、面积/密度/像元面积口径。\n"
                "facts 参数可复用系统已量测的摘要；也可以只给 paths 让本工具重新量测（shp/.gdb/.tif 需要 ArcPy 内核）。\n"
                "这是纯确定性检查，不调模型；断言 skipped/errors 要当成「没检查」而不是「通过」。"
            ),
            parameters={
                "type": "object",
                "properties": {
                    "assertions": {
                        "type": "array",
                        "items": {"type": "object"},
                        "description": "断言清单，每条含 type 及参数（类型见系统提示里的断言库）",
                    },
                    "claim": {
                        "type": "object",
                        "description": "主代理结论：{goal, summary, metrics, units, expected, data_paths}",
                    },
                    "paths": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "要量测的数据/产物路径；不给就用 claim.data_paths",
                    },
                    "group_fields": {
                        "type": "object",
                        "description": "分组汇总声明 {数值字段: 分组字段}，或按路径 {路径: {数值字段: 分组字段}}",
                    },
                    "facts": {
                        "type": "object",
                        "description": "可选：复用已量测的事实（系统 facts 摘要），省一次量测",
                    },
                },
                "required": ["assertions"],
            },
            handler=_assertion_check,
        )
    )

    def _review_result(args: dict[str, Any], ctx: EngineContext) -> Observation:
        """把结论交给独立复核 subagent（看不到主轨迹），返回结构化判定。

        ``verdict.ok`` 为真才算复核通过；发现不一致时 ``ok=false``，findings
        里带 claimed / measured，主代理据此修结果或补解释。
        """
        from ..review import ReviewClaim, collect_facts

        factory = ctx.extra.get("review_factory")
        if factory is None:
            return Observation(
                ok=False,
                summary="双复核不可用（engine.review_enabled 未开）",
                error={"type": "NoReview", "message": "second review is disabled in engine config"},
            )
        raw_claim = args.get("claim")
        claim = ReviewClaim.from_dict(raw_claim if isinstance(raw_claim, dict) else args)
        if not claim.summary.strip():
            return Observation(
                ok=False,
                summary="claim.summary 为空：复核者看不到结论，无从判定",
                error={"type": "BadParams", "message": "claim.summary is required"},
                hint="把结论、关键数字（metrics）、产物路径（data_paths）写进 claim；数字要带单位。",
            )
        paths = args.get("data_paths") or claim.data_paths
        if not paths:
            paths = list(getattr(getattr(ctx, "state", None), "artifacts", []) or [])
        raw_facts = args.get("facts")
        facts = (
            raw_facts if isinstance(raw_facts, dict) and isinstance(raw_facts.get("datasets"), dict) else None
        )
        if facts is None:
            facts = collect_facts(
                paths,
                workspace=ctx.workspace,
                runner=ctx.code_runner,
                group_fields=args.get("group_fields") or {},
            )
        try:
            verdict = factory(
                claim=claim,
                facts=facts,
                assertions=args.get("assertions") or claim.assertions,
            )
        except Exception as exc:  # 复核崩了不能把主任务拖挂
            logger.exception("second review crashed")
            return Observation(
                ok=False,
                summary=f"双复核启动失败：{exc}",
                error={"type": type(exc).__name__, "message": str(exc)},
                hint="可以缩小 claim 的 data_paths 后再试一次；复核不可用不应阻断交付（除非配置了 review_block_on_fail）。",
            )
        if ctx.state is not None:
            payload = verdict.to_dict()
            payload["signature"] = sorted(str(x) for x in (ctx.state.artifacts or []))
            payload["paths"] = [str(x) for x in paths]
            ctx.state.review = payload
        return Observation(
            ok=bool(verdict.ok),
            summary=verdict.summary(),
            data=verdict.to_dict(),
            error=(
                None
                if verdict.ok
                else {"type": "SecondReviewFailed", "message": verdict.summary()}
            ),
            hint=(
                ""
                if verdict.ok
                else "按 findings 里的 claimed/measured 差异查清：要么重算结果，要么在 claim.expected 里给出可解释的原因，然后重新 review_result。"
            ),
        )

    registry.register(
        EngineTool(
            name="review_result",
            description=(
                "交付前的独立复核：把一个**只含结论**的 claim 交给复核 subagent。\n"
                "复核者看不到你的对话/步骤/日志，只拿到「任务目标 + 你的结论 + 数据量测摘要 + 断言库」，"
                "用守恒/拓扑/量纲断言和独立复算来验算。\n"
                "claim 必须写：summary（结论）、metrics（关键数字，如 total_pop/zone_pop/area_km2/密度）、"
                "data_paths（输入与产物路径）、units（area/distance 单位）、expected（可解释的变化，如溶解）。\n"
                "返回 status=pass 才算复核通过；fail 时 findings 里有 claimed/measured，改完再复核。"
            ),
            parameters={
                "type": "object",
                "properties": {
                    "claim": {
                        "type": "object",
                        "description": (
                            "结论对象：{goal, summary, metrics: {…}, data_paths: [...], units: {area, distance}, "
                            "expected: {count_change: \"删除 5 条重复记录\"}（解释里要有与变化对得上的数量）, "
                            "assertions: [...]}"
                        ),
                    },
                    "assertions": {
                        "type": "array",
                        "items": {"type": "object"},
                        "description": "可选：覆盖 claim.assertions 的断言清单",
                    },
                    "data_paths": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "可选：覆盖 claim.data_paths（输入数据 + 产物）",
                    },
                    "group_fields": {
                        "type": "object",
                        "description": "分组汇总声明 {数值字段: 分组字段}，用于核对分区明细",
                    },
                },
                "required": ["claim"],
            },
            handler=_review_result,
        )
    )

    # --------------------------------------------------------- map_design
    def _map_design(args: dict[str, Any], ctx: EngineContext) -> Observation:
        """先出"设计说明"（纸张/图名/图例/比例尺/指北针 + 理由），再照它出图。

        让模型只负责语义选择（主题/用途/介质/是否覆盖），几何与合法性由规则引擎算。
        """
        layers: list[Any] = []
        if isinstance(args.get("layers"), list):
            layers.extend(args["layers"])
        if args.get("data_path"):
            layers.insert(0, str(args["data_path"]))
        if not layers:
            return Observation(ok=False, summary="缺少 data_path 或 layers", error={"type": "BadArgs"})
        try:
            from ..cartography import design_only

            intent = {
                key: args[key]
                for key in (
                    "theme", "purpose", "medium", "orientation", "legend_labels", "style_profile",
                    "title", "region", "scale", "map_kind", "field", "legend_title", "color_ramp",
                )
                if args.get(key)
            }
            if args.get("overrides"):
                intent["overrides"] = args["overrides"]
            result = design_only(layers, intent, code_runner=getattr(ctx, "code_runner", None))
        except Exception as exc:
            return Observation(ok=False, summary=f"设计失败: {str(exc)[:200]}",
                               error={"type": type(exc).__name__, "message": str(exc)[:400]})
        facts = result.get("facts") or {}
        brief = {
            "数据长宽比": round(float(facts.get("aspect") or 1.0), 2),
            "要素数": (facts.get("primary") or {}).get("feature_count"),
            "推测渲染模式": facts.get("render_mode"),
            "角区占用": facts.get("corner_usage"),
        }
        return Observation(
            ok=True,
            summary="设计完成：\n" + str(result.get("summary") or "")[:1500],
            data={"design": result.get("summary"), "spec": result.get("spec"), "facts_brief": brief,
                  "design_note": (result.get("spec") or {}).get("design_note", "")},
        )

    registry.register(
        EngineTool(
            name="map_design",
            description=(
                "制图设计（不渲染）：根据数据事实与主题，给出纸张朝向、图名格式与字号、图例内容与位置、"
                "比例尺刻度与单位（条长=元素宽×比例尺分母÷1000，每格按显示单位取整）、指北针样式，"
                "并附每个决定的理由。出图前先调用它，可先向用户说明版式选择。"
            ),
            parameters={
                "type": "object",
                "properties": {
                    "data_path": {"type": "string", "description": "主数据路径"},
                    "layers": {"type": "array", "items": {"type": "string"}, "description": "多图层叠加时的图层路径"},
                    "field": {"type": "string", "description": "分级/分类字段"},
                    "theme": {"type": "string", "description": "图主题材（如 老年人口/绿地服务价值）"},
                    "region": {"type": "string", "description": "区域名（如 郑州市）"},
                    "scale": {"type": "string", "description": "尺度词（如 社区尺度）"},
                    "purpose": {"type": "string", "description": "用途：分布/评价/规划/对比/汇报"},
                    "medium": {"type": "string", "description": "介质：print_A4/print_A3/screen_16_9"},
                    "orientation": {"type": "string", "description": "朝向：auto/portrait/landscape"},
                    "legend_labels": {"type": "string", "description": "图例标签：semantic/range/both"},
                    "style_profile": {"type": "string", "description": "风格档位：competition_standard/screen_report/dense_raster"},
                    "overrides": {"type": "object", "description": "强制覆盖设计（点路径）"},
                },
                "required": ["data_path"],
            },
            handler=_map_design,
        )
    )

    # --------------------------------------------------------- check_map_project
    def _check_map_project(args: dict[str, Any], ctx: EngineContext) -> Observation:
        """核验地图工程（.aprx）内部的渲染器/配色/布局四要素。

        不要用 execute_code 在内核里 mp.ArcGISProject 打开工程：实测第二次打开会挂死。
        """
        aprx_path = str(args.get("aprx_path", "") or "").strip()
        if not aprx_path:
            return Observation(ok=False, summary="缺少 aprx_path", error={"type": "BadArgs"})
        if ctx.recipes is None:
            return Observation(ok=False, summary="断言引擎不可用", error={"type": "NoRecipes"})
        raw: dict[str, Any] = {"type": "aprx_map_check", "path": aprx_path}
        for key in ("renderer", "colors"):
            if args.get(key):
                raw[key] = args[key]
        if args.get("elements"):
            raw["elements"] = list(args["elements"])
        result = ctx.recipes.run_assertions([raw])[0]
        data = result.to_dict()
        if result.error_type:
            # 环境/路径/核验自身的问题（缺 arcpy / 路径没解析出来 / 核验过程报错）都不是
            # 「工程不合格」：既不打分也不下结论。跟 create_map 拿不到体检结果时不硬造
            # 分数是同一个口径：缺证据 ≠ 证据为假。
            from ..recipes.store import ENV_CHECK_ERROR, ENV_NEEDS_ARCGIS, ENV_PATH_UNRESOLVED

            # summary 只补 detail 自己没带的前缀：detail 已经写了「未核验（需 ArcGIS）：…」
            # 就不要再补一层「工程未核验（需 ArcGIS）」——那是啰嗦，不是说清楚（DAIR-63）。
            # 三种 error_type 的补救动作不一样，所以 label/hint 分开写。
            label, hint = {
                ENV_NEEDS_ARCGIS: (
                    "未核验（需 ArcGIS）",
                    "这是**环境失败**，不是版面不合格——不要据此改图、重出图或重建工程。"
                    "换到 ArcGIS 解释器里重跑 check_map_project（等引擎的 code_runner 内核就绪）即可。",
                ),
                ENV_PATH_UNRESOLVED: (
                    "工程路径无法解析",
                    "这是**路径问题**，不是版面不合格——不要据此改图。确认 aprx_path 在调用方"
                    "目录或引擎工作区里真实存在（相对路径两者都会试）后重跑 check_map_project。",
                ),
                ENV_CHECK_ERROR: (
                    "核验过程报错",
                    "这是**核验过程自己抛异常**（工程损坏 / arcpy 版本…），不是版面不合格、"
                    "也不是没测——把 error.message 给人看，别据此改图或重出图。",
                ),
            }.get(
                result.error_type,
                ("工程未核验", "这不是版面不合格——不要据此改图、重出图或重建工程。"),
            )
            detail = result.detail[:300]
            # detail 已经自带前缀的（「未核验（…）」「工程路径无法解析」「核验过程报错」）就不
            # 再补一层：老代码补成了「工程未核验（需 ArcGIS）: 未核验（需 ArcGIS）：…」。
            summary = detail if detail.startswith(("未核验", label)) else f"{label}: {detail}"
            return Observation(
                ok=False,
                summary=summary,
                data=data,
                error={"type": result.error_type, "message": result.detail[:400]},
                hint=hint,
            )
        # 质量分只挂在 data 上，**不参与 ok 判定**（ok 仍由断言结果决定，闸门行为不变）。
        # 本工具不做版面体检——那要再开一次 .aprx，实测会挂死（见本函数 docstring），
        # 所以这里只有正确性维度有输入（断言通过率）；版面两个维度由 create_map 那边打分。
        from ..cartography.score import score_layout

        data["quality"] = score_layout(
            {"ok": bool(result.ok), "checks": []},
            assertions=[{"name": "aprx_map_check", "ok": bool(result.ok), "detail": result.detail}],
        ).to_dict()
        return Observation(
            ok=bool(result.ok),
            summary=("工程核验通过：" if result.ok else "工程核验未通过：") + result.detail[:400],
            data=data,
            hint="" if result.ok else "按提示修正渲染器/配色/布局后重新出图（用 category_map / graduated_colors_map）。",
        )

    registry.register(
        EngineTool(
            name="check_map_project",
            description=(
                "核验 .aprx 地图工程：唯一值/分级渲染器、各类别配色（#RRGGBB）、布局四要素（图名/图例/比例尺/指北针）"
                "是否都落盘。交付制图成果前用它自检；不要在 execute_code 里用 mp.ArcGISProject 打开工程（会挂死）。"
            ),
            parameters={
                "type": "object",
                "properties": {
                    "aprx_path": {"type": "string", "description": "工程文件路径"},
                    "renderer": {
                        "type": "string",
                        "description": "期望渲染器类型（UniqueValueRenderer / GraduatedColorsRenderer），可空",
                    },
                    "colors": {
                        "type": "string",
                        "description": '期望配色，如 "标杆社区=#1F77B4;需整改社区=#2CA02C"，可空',
                    },
                    "elements": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "必须存在的布局要素（图名/图例/比例尺/指北针），可空",
                    },
                },
                "required": ["aprx_path"],
            },
            handler=_check_map_project,
        )
    )

    # --------------------------------------------------------- update_tasklist
    def _update_tasklist(args: dict[str, Any], ctx: EngineContext) -> Observation:
        items = args.get("items") or []
        if ctx.state is None:
            return Observation(ok=False, summary="状态不可用", error={"type": "NoState"})
        ctx.state.apply_tasklist(items)
        return Observation(
            ok=True,
            summary="任务清单已更新",
            data={"tasklist": [item.to_dict() for item in ctx.state.tasklist]},
        )

    registry.register(
        EngineTool(
            name="update_tasklist",
            description=(
                "建立/更新可见任务清单。开始任务时先列出计划，之后每完成一步就更新状态。"
                "status 取值：pending/running/done/failed/blocked/skipped。"
                "可选用 requirement_ids 绑定需求 id：绑定后节点是否完成由该需求的"
                "证据/断言判定，status=done 必须同时给出 evidence。"
            ),
            parameters={
                "type": "object",
                "properties": {
                    "items": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "id": {"type": "string"},
                                "title": {"type": "string"},
                                "status": {"type": "string"},
                                "evidence": {"type": "string"},
                                "detail": {"type": "string"},
                                "requirement_ids": {
                                    "type": "array",
                                    "items": {"type": "string"},
                                    "description": "可选：这项对应的需求 id（如 r1）",
                                },
                            },
                            "required": ["id", "title"],
                        },
                    }
                },
                "required": ["items"],
            },
            handler=_update_tasklist,
        )
    )

    # ----------------------------------------------------------------- finish
    def _finish(args: dict[str, Any], ctx: EngineContext) -> Observation:
        summary = str(args.get("summary", "") or "").strip()
        methodology = str(args.get("methodology", "") or "").strip()
        artifacts = args.get("artifacts") or []
        if ctx.state is not None:
            ctx.state.final_summary = summary
            ctx.state.methodology = methodology
            for path in artifacts:
                text = str(path).strip()
                # finish 传的路径要过与 set_result 同一套“是不是产物”的判据：
                # 模型会把自己的工程/模板 aprx、以及读过的 input/*.shp 一并写上，
                # 登记进去会让验收永远报“产出不在 output 目录内”（详见 extract_outputs）。
                if not text:
                    continue
                if not extract_outputs([text], ctx.workspace):
                    continue
                ctx.state.add_artifact(text)
        return Observation(
            ok=True,
            summary=f"准备交付：{summary[:200]}",
            data={"finished": True, "summary": summary, "methodology": methodology, "artifacts": artifacts},
        )

    registry.register(
        EngineTool(
            name="finish",
            description=(
                "宣布任务完成并提交交付说明。调用后系统会自动运行验收；若验收不通过，会带着缺口让你继续修复。"
                "summary 用中文说明做了什么、产出在哪里；methodology 说明采用的 GIS 方法论。"
            ),
            parameters={
                "type": "object",
                "properties": {
                    "summary": {"type": "string", "description": "结果说明"},
                    "methodology": {"type": "string", "description": "采用的 GIS 方法论与关键参数"},
                    "artifacts": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "交付文件路径列表",
                    },
                },
                "required": ["summary"],
            },
            handler=_finish,
        )
    )

    return registry



def _gdb_targets_via_kernel(code: str, ctx: Any) -> list[str]:
    """在**内核里**用 ``arcpy.Exists`` 确认哪些 GDB 路径会被覆盖。

    为什么必须走内核：``Path.exists('x.gdb/study_area')`` 返回 **False**，
    只有 ``arcpy.Exists()`` 为真。而 ``backup_targets`` 跑在主进程（venv，
    通常没有 arcpy），纯文件系统判断会漏掉整个 GDB 内的覆盖 —— 而 GDB 正是
    本项目最常见的产物形态。

    实测教训：覆盖 ``study_area`` 后旧数据静默消失、零备份，就是因为
    ``_gdb_exists`` 在 venv 里恒为 False。

    代价：一次极轻量的内核往返（只做 exists 判断）。只在代码里出现 ``.gdb``
    且文件系统没找到目标时才触发。
    """
    from ..runtime.code_runner import backup_targets as _candidates

    candidates = _candidates(code, ctx.workspace, ignore_exists=True)
    if not candidates:
        return []
    payload = ", ".join(repr(str(item)) for item in candidates)
    probe = (
        "import arcpy as _a\n"
        f"_c = [{payload}]\n"
        "set_result([p for p in _c if _a.Exists(p)])\n"
    )
    try:
        outcome = ctx.code_runner.run(probe, timeout=60, workspace=str(ctx.workspace))
    except Exception as exc:  # pragma: no cover - 探测失败不能阻断执行
        logger.warning("gdb existence probe failed: %s", exc)
        return []
    if not outcome.ok or not isinstance(outcome.result, list):
        return []
    out_root = str((Path(ctx.workspace) / "output").resolve()).lower()
    kept: list[str] = []
    for item in outcome.result:
        text = str(item)
        try:
            resolved = str(Path(text).resolve())
        except OSError:
            resolved = text
        if resolved.lower().startswith(out_root):
            kept.append(resolved)
    return kept


def _backup_via_kernel(targets: list[str], ctx: Any) -> list[str]:
    """在**内核里**做备份（GDB 成员必须走 arcpy，主进程没有 arcpy）。

    普通文件/目录也能处理：能 copy 的走 shutil，GDB 成员走 CopyFeatures/
    CopyRows/CopyRaster 导成独立备份库。

    返回创建的备份路径；失败/无内核时返回空列表（由调用方退回主进程备份）。
    """
    if ctx.code_runner is None or not targets:
        return []
    stamp = time.strftime("%Y%m%d_%H%M%S")
    root = str(Path(ctx.backup_dir) / stamp)
    payload = ", ".join(repr(str(item)) for item in targets)
    probe = f'''
import os as _os, shutil as _sh
import arcpy as _a
_root = r"{root}"
_os.makedirs(_root, exist_ok=True)
_created = []
for _src in [{payload}]:
    try:
        _desc = _a.Describe(_src)
        _kind = getattr(_desc, "dataType", "") or ""
        _name = _os.path.basename(_src.rstrip("\\/"))
        if _kind in ("FeatureClass", "Table", "RasterDataset", "Raster"):
            _gdb = _os.path.join(_root, _name + "_backup.gdb")
            if not _a.Exists(_gdb):
                _a.management.CreateFileGDB(_root, _name + "_backup.gdb")
            _dst = _os.path.join(_gdb, _name)
            if _kind in ("FeatureClass",):
                _a.management.CopyFeatures(_src, _dst)
            elif _kind == "Table":
                _a.management.CopyRows(_src, _dst)
            else:
                _a.management.CopyRaster(_src, _dst)
            _created.append(_gdb)
        elif _os.path.isdir(_src):
            _dst = _os.path.join(_root, _name)
            if _os.path.isdir(_dst):
                _sh.rmtree(_dst, ignore_errors=True)
            _sh.copytree(_src, _dst, ignore=_sh.ignore_patterns("*.lock", "*.lockfile"))
            _created.append(_dst)
        elif _os.path.isfile(_src):
            _dst = _os.path.join(_root, _name)
            _sh.copy2(_src, _dst)
            _created.append(_dst)
    except Exception as _exc:
        pass
set_result(_created)
'''
    try:
        outcome = ctx.code_runner.run(probe, timeout=300, workspace=str(ctx.workspace))
    except Exception as exc:  # pragma: no cover - 备份失败不能阻断执行
        logger.warning("kernel backup failed: %s", exc)
        return []
    if not outcome.ok or not isinstance(outcome.result, list):
        return []
    return [str(item) for item in outcome.result]
