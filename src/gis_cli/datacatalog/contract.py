# -*- coding: utf-8 -*-
"""数据集参数契约（L1）：把「模型自己记得的参数」变成可校验的声明。

背景（DAIR-443 / S2 L1）：S1 基准里最贵的一类失败不是慢，是**跑完了算错**——
在地理坐标系上算面积、往 254 宽的 DBF 字段写 300 字、拿整型 ID 去 Join 字符串
ID……这些在 arcpy 里全都**不报错**（静默截断 / 单位是度² / 悄悄 Join 不上），
只在几十分钟后的断言里露馅。本模块把它们做成「写代码之前就能判定的静态规则」，
由 ``engine/tools.py::_execute_code`` 在真正执行前调用。

三条设计原则（顺序就是优先级）：

1. **零误报优先**：只认 AST 里能确定的东西（字符串常量、明确的关键字实参、
   已知的 arcpy 调用名）。解析不出就不拦，``logger.debug`` 记一条。误报会让
   agent 反复改本来正确的代码，比漏拦贵得多。
2. **没有契约就不拦**：契约只从「需求里点名的输入参数」与「catalog 里的真实
   元数据」来；两者都没有 = 空契约 = 完全保持原行为（首次任务、catalog 还没
   扫完时不许把正常代码拦死）。
3. **守卫自己不许抛**：``check_code`` 内部任何异常都只记日志并返回空列表
   （与 ``_fake_gdb_in_code`` 的 OSError 处理同款）。

规则与稳定 ``rule_id``（测试与 trace 都按它断言）：

============  ==============  ===============================================
rule_id       契约字段        拦什么
============  ==============  ===============================================
``geo_area``  wkid / crs      地理坐标系上直接算面积（度²）
``dbf_width`` field.length    往窄字段写超长字符串（DBF length 是 GBK 字节，arcpy 静默截断）
``null_stats``null_ratio      空值直接参与 mean/sum（TypeError 或算错）
``grid_snap`` cell_size       不同格网的两栅格直接做代数/统计，未设 snapRaster
``id_type``   field.type      字符串 ID 与整型 ID 直接 Join，未先归一
============  ==============  ===============================================

**已知不拦**（宁可漏拦，理由见 DAIR-443 报告）：``SHAPE@AREA`` 光标读取、
``!shape.length!`` 长度、``TableToNumPyArray`` 之后的 numpy 聚合、老式
``arcpy.InsertCursor`` 的 ``row.field = ...`` 写法——它们要么判定不了
「是不是真在算面积」，要么需要运行期数据。

**产物（``output/`` 下）不建契约**：产物是本次要（重）写的对象，上一次跑出来
的字段宽度 / 坐标系可能已经过期，拿它判「新代码写超长」会把改宽字段、换投影
这些合法操作拦下来。5 个坑全部是**输入**参数问题，所以只对非产物建契约。

语法错（还没写完的半截代码）时**不做契约判定**：本模块的每条规则都依赖
「这个参数指向哪个数据集」，文本扫描解析不出数据集，只会误报。
"""

from __future__ import annotations

import ast
import logging
import re
from dataclasses import dataclass, field
from typing import Any, Iterable, Sequence

logger = logging.getLogger(__name__)

__all__ = [
    "DataContract",
    "DatasetParams",
    "Violation",
    "build_contract",
    "check_code",
    "code_path_candidates",
    "lookup_records",
]

#: 明确是「地理坐标系」的 EPSG/WKID。**白名单而不是区间判断**：EPSG 4500–4999
#: 里既有地理坐标系（4490 CGCS2000）也有投影坐标系（4547 CGCS2000 / GK CM 114E），
#: 按区间猜必然误报。不认识的一律当「未知」→ 不拦。
_GEOGRAPHIC_WKIDS = frozenset(
    {
        4326,  # WGS 84
        4490,  # CGCS2000
        4480,  # CGCS2000 (3D)
        4479,  # CGCS2000 (geocentric)
        4258,  # ETRS89
        4269,  # NAD83
        4267,  # NAD27
        4283,  # GDA94
        4214,  # Beijing 1954
        4610,  # Xian 1980
        4322,  # WGS 72
        4617,  # NAD83(CSRS)
        4979,  # WGS 84 (3D)
    }
)

#: 坐标系名字里的地理坐标系线索（ArcGIS 的 GCS_* / Geographic ...）。
_GEOGRAPHIC_NAME_HINTS = ("gcs_", "geographic", "地理")

#: 投影目标建议（错误提示要带**实际可用的值**，不能只说「先投影」）。
_PROJECTED_SUGGEST = {
    4490: "4547（CGCS2000 / 3-degree Gauss-Kruger CM 114E；117E 用 4548）",
    4326: "对应 UTM 带（如 32650）",
    4214: "对应 Beijing 1954 3-degree GK 带",
    4610: "对应 Xian 1980 3-degree GK 带",
}

#: 看起来像数据路径的字面量（只有这些才值得去 catalog 反查）。
_DATA_EXTS = (
    "shp", "gdb", "geojson", "gpkg", "kml", "tif", "tiff", "img", "dem", "asc",
    "dbf", "csv", "xlsx", "xls", "aprx", "lyrx",
)
_PATH_RE = re.compile(
    r"[^\s\"'(),;:，。；]+\.(?:" + "|".join(_DATA_EXTS) + r")"
    r"(?:[/\\][^\s\"'(),;:，。；]+)?",
    re.IGNORECASE,
)

#: 会「按格网逐像元运算」的工具：两个不同 cell_size 的输入直接算 = 静默重采样。
_GRID_FUNCS = frozenset(
    {
        "CellStatistics",
        "Con",
        "Plus", "Minus", "Times", "Divide",
        "GreaterThan", "GreaterThanEqual", "LessThan", "LessThanEqual", "EqualTo",
        "RasterCalculator",
        "WeightedSum", "WeightedOverlay",
    }
)

#: 投影类工具：出现在代码里就把输出路径记成「已投影」。
_PROJECT_FUNCS = frozenset({"Project", "ProjectRaster"})

#: 会把格网对齐到目标的工具：它们内部的输入不算「未对齐输入」（否则
#: ``Con(a > 0, Resample(b))`` 这种正确写法会被误拦）。
_RESAMPLE_FUNCS = frozenset(
    {"Resample", "ProjectRaster", "Aggregate"}
)

#: 聚合函数：直接吃含 None 的序列会 TypeError 或算错。
_AGG_NAMES = frozenset({"mean", "sum", "median", "stdev", "std", "average"})

#: Join 类工具。
_JOIN_FUNCS = frozenset({"JoinField", "AddJoin"})

#: 已知调用的实参名（位置实参不够时按关键字取）。
_ARG_KEYWORDS = {
    "CalculateGeometryAttributes": ("in_features", "geometry_properties"),
    "CalculateField": ("in_table", "field", "expression"),
    "InsertCursor": ("in_table", "field_names"),
    "UpdateCursor": ("in_table", "field_names"),
    "SearchCursor": ("in_table", "field_names"),
    "JoinField": ("in_data", "in_field", "join_table", "join_field"),
    "AddJoin": ("in_layer_or_view", "in_field", "join_table", "join_field"),
    "ProjectRaster": ("in_raster", "out_raster", "out_coor_system", "resampling_type"),
    "Resample": ("in_raster", "out_raster", "cell_size", "resampling_type"),
}

_STR_TYPES = frozenset({"string", "text", "char", "varchar", "guid"})
_INT_TYPES = frozenset({"integer", "smallinteger", "oid", "objectid", "long", "int32", "int64"})

#: 需求里「输入 WKID 4490」这种点名声明（只认明确说是输入/源的句子：
#: 「成果坐标系 WKID 4490」不能当成输入坐标系，否则会误拦正确代码）。
#: 第 1 组是「输入」与「WKID / 格网」之间的跨度：跨度里出现成果/输出字样时整句
#: 不算输入声明——「输入数据为 x.shp，成果用 WKID 4490」跨一个逗号正好落进 20
#: 字符窗口，不挡住就会把成果的 4490 覆盖到输入数据集上（真实的 4547 被抹掉）。
_DECLARED_WKID_RE = re.compile(
    r"(?:输入|源数据|原始数据|数据源)([^。；;\n]{0,20}?)(?:WKID|EPSG)[^0-9]{0,6}(\d{4,6})",
    re.IGNORECASE,
)
_DECLARED_CELL_RE = re.compile(
    r"(?:输入|源数据|原始数据|数据源)([^。；;\n]{0,20}?)(?:格网|分辨率|cell_?size)[^0-9。；;\n]{0,8}(\d+(?:\.\d+)?)",
    re.IGNORECASE,
)

#: 声明跨度里出现这些词 = 说的是**成果**参数，不是输入参数（见上面的注释）。
_OUTPUT_HINTS = ("成果", "输出", "结果", "产出")


# ------------------------------------------------------------------ 小工具


def _dotted(node: Any) -> str:
    """``arcpy.management.Project`` → ``"arcpy.management.Project"``。"""
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        base = _dotted(node.value)
        return f"{base}.{node.attr}" if base else node.attr
    return ""


def _call_name(func: Any) -> str:
    if isinstance(func, ast.Attribute):
        return func.attr
    if isinstance(func, ast.Name):
        return func.id
    return ""


def _canonical(name: str) -> str:
    """``CalculateField_management`` / ``CalculateField`` 是同一个工具。"""
    return name[: -len("_management")] if name.endswith("_management") else name


def _strip_root(text: str, workspace: Any) -> str:
    """去掉工作区前缀、统一成 ``/`` 分隔（保留大小写，显示用）。"""
    raw = str(text or "").replace("\\", "/").strip().strip('"').strip("'")
    if not raw:
        return ""
    root = str(workspace or "").replace("\\", "/").rstrip("/")
    if root:
        low, rlow = raw.lower(), root.lower()
        if low == rlow:
            return ""
        if low.startswith(rlow + "/"):
            raw = raw[len(root) + 1:]
    return raw.strip("/")


def _norm(text: str, workspace: Any = None) -> str:
    return _strip_root(text, workspace).lower()


def _is_output(path: str) -> bool:
    """产物路径（``output/`` 下）：它的元数据**不当作契约**。

    产物是本次要（重）写的对象：上一次跑出来的字段宽度 / 坐标系可能已经过期，
    拿它判「新代码写超长」会把正确代码拦下来（改宽字段、换投影都是合法操作）。
    本模块的 5 个坑全部是**输入**参数问题，所以只对非产物建契约。
    """
    low = _norm(path)
    return low == "output" or low.startswith("output/") or low.startswith("workspace/output/")


def _expression_literal(expression: str) -> str | None:
    """``CalculateField`` 表达式里的纯字符串字面量（``'"ABC"'`` → ``ABC``）。

    只有「整个表达式就是一个带引号的常量」才算——带字段引用或运算符的一律
    返回 None（宁可不拦，也不能把 ``'a' + 'b'`` 当成长度 7 的字符串）。
    """
    text = str(expression or "").strip()
    if len(text) >= 2 and text[0] == text[-1] and text[0] in ("'", '"'):
        if text[0] not in text[1:-1]:
            return text[1:-1]
    return None


def _arg(node: ast.Call, index: int) -> ast.expr | None:
    """第 ``index`` 个实参：先位置，再按已知关键字名。"""
    if len(node.args) > index:
        return node.args[index]
    names = _ARG_KEYWORDS.get(_canonical(_call_name(node.func)), ())
    if index < len(names):
        for kw in node.keywords:
            if kw.arg == names[index]:
                return kw.value
    return None


def _strings_under(node: Any) -> list[str]:
    """节点下所有字符串常量（表达式 / 属性列表 / 文档字符串都算）。"""
    if node is None:
        return []
    return [
        sub.value
        for sub in ast.walk(node)
        if isinstance(sub, ast.Constant) and isinstance(sub.value, str)
    ]


def _expr_strings(node: Any, env: dict[str, set[str]], depth: int = 0) -> set[str]:
    """把表达式能静态确定的字符串都收集出来（宁多勿少，只用于「像不像某数据集」）。"""
    if node is None or depth > 6:
        return set()
    if isinstance(node, ast.Constant):
        return {node.value} if isinstance(node.value, str) else set()
    if isinstance(node, ast.Name):
        return set(env.get(node.id, ()))
    if isinstance(node, ast.JoinedStr):
        parts: list[str] = []
        for value in node.values:
            if isinstance(value, ast.Constant) and isinstance(value.value, str):
                parts.append(value.value)
            else:
                inner = _expr_strings(getattr(value, "value", None), env, depth + 1)
                parts.append(next(iter(inner)) if len(inner) == 1 else "*")
        return {"".join(parts)}
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
        left = _expr_strings(node.left, env, depth + 1)
        right = _expr_strings(node.right, env, depth + 1)
        return set(list({a + b for a in left for b in right})[:8]) if left and right else set()
    if isinstance(node, ast.Call):
        dotted = _dotted(node.func)
        if dotted.endswith("path.join"):
            parts = [_expr_strings(arg, env, depth + 1) for arg in node.args]
            if not parts or any(not part for part in parts):
                return set()
            combos = [""]
            for part in parts:
                combos = [
                    (base + "/" if base and not base.endswith("/") else base) + item
                    for base in combos
                    for item in part
                ][:8]
            return set(combos)
        if dotted in {"os.path.abspath", "os.path.normpath", "os.fspath", "str"} and node.args:
            return _expr_strings(node.args[0], env, depth + 1)
    return set()


def _assigned_strings(node: Any, env: dict[str, set[str]]) -> list[tuple[str, set[str]]]:
    """``x = ...`` / ``for x in [...]`` 里能静态确定的字符串。"""
    pairs: list[tuple[str, set[str]]] = []
    if isinstance(node, ast.Assign):
        targets, value = node.targets, node.value
    elif isinstance(node, ast.AnnAssign) and node.value is not None:
        targets, value = [node.target], node.value
    elif isinstance(node, ast.For) and isinstance(node.target, ast.Name):
        targets, value = [node.target], node.iter
    else:
        return pairs
    strings = _expr_strings(value, env)
    if not strings:
        return pairs
    for target in targets:
        if isinstance(target, ast.Name):
            pairs.append((target.id, strings))
    return pairs


def _collect_env(tree: ast.AST) -> dict[str, set[str]]:
    """变量名 → 可能的字符串值（迭代到不动点，最多 3 轮；超过 8 个值的丢掉）。"""
    env: dict[str, set[str]] = {}
    for _ in range(3):
        changed = False
        for node in ast.walk(tree):
            for name, values in _assigned_strings(node, env):
                bucket = env.setdefault(name, set())
                if not values <= bucket:
                    bucket |= values
                    changed = True
        if not changed:
            break
    return {name: values for name, values in env.items() if len(values) <= 8}


def _const_str(node: Any, env: dict[str, set[str]], depth: int = 0) -> str | None:
    """常量字符串求值（含 ``"x" * 300`` / 拼接 / f-string 常量段）；解析不出回 None。"""
    if node is None or depth > 4:
        return None
    if isinstance(node, ast.Constant):
        return node.value if isinstance(node.value, str) else None
    if isinstance(node, ast.Name):
        values = env.get(node.id)
        return next(iter(values)) if values and len(values) == 1 else None
    if isinstance(node, ast.JoinedStr):
        parts: list[str] = []
        for value in node.values:
            if isinstance(value, ast.Constant) and isinstance(value.value, str):
                parts.append(value.value)
            else:
                inner = _const_str(getattr(value, "value", None), env, depth + 1)
                if inner is None:
                    return None
                parts.append(inner)
        return "".join(parts)
    if isinstance(node, ast.Subscript):
        # ``("长" * 300)[:250]`` 这类「先造长串再切片」很常见：解析不出就漏拦，
        # 而它恰恰是最容易写出超宽值（arcpy 静默截断）的形态。
        base = _const_str(node.value, env, depth + 1)
        if base is None:
            return None
        key = node.slice
        if isinstance(key, ast.Slice):
            if key.step is not None:
                return None
            lower = _const_int(key.lower, env) if key.lower is not None else None
            upper = _const_int(key.upper, env) if key.upper is not None else None
            if (key.lower is not None and lower is None) or (key.upper is not None and upper is None):
                return None
            try:
                return base[lower:upper]
            except Exception:  # 兜底：求值异常只能放行，不许吞掉后续规则
                return None
        index = _const_int(key, env)
        if index is None or not -len(base) <= index < len(base):
            return None  # 越界常量索引求值不出 → 放行，不许让 IndexError 冒泡
        return base[index]
    if isinstance(node, ast.BinOp):
        left = _const_str(node.left, env, depth + 1)
        right = _const_str(node.right, env, depth + 1)
        if isinstance(node.op, ast.Add) and left is not None and right is not None:
            return left + right
        if isinstance(node.op, ast.Mult):
            left_int = _const_int(node.left, env)
            right_int = _const_int(node.right, env)
            if left is not None and right_int is not None:
                text, times = left, right_int
            elif right is not None and left_int is not None:
                text, times = right, left_int
            else:
                return None
            if times < 0 or times > 10000:
                return None
            return text * times
    return None


def _const_int(node: Any, env: dict[str, set[str]]) -> int | None:
    if isinstance(node, ast.Constant) and isinstance(node.value, int) and not isinstance(node.value, bool):
        return node.value
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        # ``s[:-50]`` 这类负下界：不认 ``-50`` 就等于整段放行（漏拦方向）。
        value = _const_int(node.operand, env)
        return -value if value is not None else None
    if isinstance(node, ast.Name):
        values = env.get(node.id)
        if values and len(values) == 1:
            try:
                return int(next(iter(values)))
            except (TypeError, ValueError):
                return None
    return None


def _const_str_list(node: Any) -> list[str] | None:
    """``["a", "b"]`` / ``"a"`` → 字段名列表；``["*"]`` 之类交给调用方判断。"""
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return [node.value]
    if isinstance(node, (ast.List, ast.Tuple)):
        out: list[str] = []
        for element in node.elts:
            if isinstance(element, ast.Constant) and isinstance(element.value, str):
                out.append(element.value)
            else:
                return None
        return out
    return None


def _field_leaf(name: str) -> str:
    """``"街道.code"`` / ``"code"`` → ``"code"``。"""
    return str(name or "").strip().split(".")[-1]


def _snippet(text: str, limit: int = 90) -> str:
    flat = " ".join(str(text or "").split())
    return flat if len(flat) <= limit else flat[: limit - 1] + "…"


# ------------------------------------------------------------------ 数据模型


@dataclass
class DatasetParams:
    """一个数据集的参数（来自 catalog 的真实元数据，或被需求声明覆盖）。"""

    path: str
    kind: str = ""
    crs_name: str = ""
    wkid: int | None = None
    #: 小写字段名 → {name, type, length, null_ratio, samples}
    fields: dict[str, dict[str, Any]] = field(default_factory=dict)
    cell_size: float | None = None
    #: 参数是否来自需求里点名的声明（计划卡上要标出来，别冒充实测）
    declared: bool = False
    #: 模块 A 体检结果（DAIR-564 §2.2）：真伪 CRS 契约与分类栅格语义
    inferred_wkid: int | None = None
    crs_verdict: str = "CONSISTENT"
    raster_nature: str = ""

    @property
    def is_geographic(self) -> bool:
        # 模块 A 判定 .prj 谎报或缺失且已有高置信反推 EPSG 时，按真实推断坐标系判定，
        # 绝不再把「假 4326 真 4547 米制数据」误当地理坐标系拦截（DAIR-564 §2.2）。
        if self.crs_verdict in ("CONTRADICTED_LIE", "MISSING") and self.inferred_wkid is not None:
            try:
                inf = int(self.inferred_wkid)
                if inf in _GEOGRAPHIC_WKIDS:
                    return True
                from ..forensics.china_crs import is_wkid_geographic

                geo = is_wkid_geographic(inf)
                if geo is not None:
                    return geo
                return False
            except Exception:
                return False
        if self.wkid is not None:
            try:
                if int(self.wkid) in _GEOGRAPHIC_WKIDS:
                    return True
            except (TypeError, ValueError):
                pass
        name = str(self.crs_name or "").strip().lower()
        return bool(name) and any(hint in name for hint in _GEOGRAPHIC_NAME_HINTS)

    def field_info(self, name: str) -> dict[str, Any] | None:
        return self.fields.get(_field_leaf(name).lower())

    def field_width(self, name: str) -> int:
        info = self.field_info(name) or {}
        try:
            return int(info.get("length") or 0)
        except (TypeError, ValueError):
            return 0

    def field_kind(self, name: str) -> str:
        info = self.field_info(name) or {}
        kind = str(info.get("type") or "").strip().lower()
        if kind in _STR_TYPES:
            return "str"
        if kind in _INT_TYPES:
            return "int"
        return ""

    def nullable(self, name: str) -> bool:
        """字段里**实测出现过空值**才算（``nullable=True`` 太宽，几乎每个字段都真）。"""
        info = self.field_info(name) or {}
        ratio = info.get("null_ratio")
        if ratio is not None:
            try:
                if float(ratio) > 0:
                    return True
            except (TypeError, ValueError):
                pass
        for sample in info.get("samples") or []:
            if sample is None or (isinstance(sample, str) and sample.strip() == "<Null>"):
                return True
        return False

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "path": self.path,
            "kind": self.kind,
            "crs_name": self.crs_name,
            "wkid": self.wkid,
            "is_geographic": self.is_geographic,
            "cell_size": self.cell_size,
            "declared": self.declared,
            "field_widths": {
                info.get("name", key): info.get("length")
                for key, info in self.fields.items()
                if info.get("length")
            },
            "field_types": {info.get("name", key): info.get("type") for key, info in self.fields.items()},
        }
        if self.inferred_wkid is not None:
            payload["inferred_wkid"] = self.inferred_wkid
        if self.crs_verdict and self.crs_verdict != "CONSISTENT":
            payload["crs_verdict"] = self.crs_verdict
        if self.raster_nature:
            payload["raster_nature"] = self.raster_nature
        return payload


@dataclass
class Violation:
    """一条契约违规（rule 是稳定 id，测试与 trace 都按它断言）。"""

    rule: str
    message: str
    hint: str = ""
    dataset: str = ""
    line: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "rule": self.rule,
            "message": self.message,
            "hint": self.hint,
            "dataset": self.dataset,
            "line": self.line,
        }


@dataclass
class DataContract:
    """一批数据集的参数契约（可 JSON 序列化）。"""

    #: 小写相对路径 → 参数
    datasets: dict[str, DatasetParams] = field(default_factory=dict)
    #: 需求里抽出来、但定位不到数据集的声明（只展示，不参与拦截）
    declared: dict[str, Any] = field(default_factory=dict)
    #: 参数来源：requirements / catalog
    sources: list[str] = field(default_factory=list)

    def is_empty(self) -> bool:
        return not self.datasets

    def match(self, text: str, workspace: Any = None) -> DatasetParams | None:
        """把代码里的一个路径字面量对到唯一数据集；对不上或有多条都返回 None。

        只做「整条相对路径相等」与「绝对路径以它结尾」；裸名字（gdb 里的要素类
        ``county``）才按末段匹配——``output/x.shp`` 不能因为同名就连到
        ``input/x.shp`` 上，那会把输入字段宽度套到新建产物上。
        """
        key = _norm(text, workspace)
        if not key:
            return None
        if key in self.datasets:
            return self.datasets[key]
        if "/" not in key:
            hits = [ds for k, ds in self.datasets.items() if k.rsplit("/", 1)[-1] == key]
        else:
            hits = [ds for k, ds in self.datasets.items() if key.endswith("/" + k)]
        unique = list({id(ds): ds for ds in hits}.values())
        return unique[0] if len(unique) == 1 else None

    def only(self, paths: Iterable[str]) -> "DataContract":
        """只保留点名的那些数据集（计划卡只展示本次要用的）。"""
        keep: dict[str, DatasetParams] = {}
        for path in paths or ():
            ds = self.match(str(path))
            if ds is not None:
                keep[_norm(ds.path)] = ds
        return DataContract(datasets=keep, declared=dict(self.declared), sources=list(self.sources))

    def param_rows(self, limit: int = 3) -> list[str]:
        """计划卡「参数」页的每一行（纯展示，不做判定）。

        没有任何参数元数据的数据集不占行——否则首次任务会在卡上列一排
        「无参数元数据」，反而把卡撑长。
        """
        rendered: list[tuple[DatasetParams, list[str]]] = []
        for ds in self.datasets.values():
            bits: list[str] = []
            if ds.wkid is not None:
                bits.append(f"WKID {ds.wkid}" + ("（地理坐标系）" if ds.is_geographic else ""))
            elif ds.crs_name:
                bits.append(ds.crs_name)
            if ds.cell_size:
                bits.append(f"格网 {ds.cell_size:g} m")
            text_widths = [
                int(info["length"])
                for info in ds.fields.values()
                if info.get("length") and str(info.get("type", "")).lower() in _STR_TYPES
            ]
            if text_widths:
                bits.append(f"字段 {len(ds.fields)} 个（文本最宽 {max(text_widths)}）")
            elif ds.fields:
                bits.append(f"字段 {len(ds.fields)} 个")
            if bits:
                rendered.append((ds, bits))
        rows = [
            f"{ds.path}：" + " / ".join(bits) + ("（需求声明）" if ds.declared else "")
            for ds, bits in rendered[:limit]
        ]
        if len(rendered) > limit:
            rows.append(f"…另有 {len(rendered) - limit} 个数据集")
        for key, value in self.declared.items():
            rows.append(f"需求声明：{key} = {value}")
        return rows

    def to_dict(self) -> dict[str, Any]:
        return {
            "sources": list(self.sources),
            "declared": dict(self.declared),
            "datasets": [ds.to_dict() for ds in self.datasets.values()],
        }


# ------------------------------------------------------------------ 建契约


def _field_map(record: Any) -> dict[str, dict[str, Any]]:
    fields: dict[str, dict[str, Any]] = {}
    for raw in getattr(record, "fields", None) or []:
        if not isinstance(raw, dict):
            continue
        name = str(raw.get("name") or "").strip()
        if not name:
            continue
        fields[name.lower()] = {
            "name": name,
            "type": str(raw.get("type") or ""),
            "length": raw.get("length"),
            "null_ratio": raw.get("null_ratio"),
            "samples": raw.get("samples") or [],
        }
    return fields


def _cell_size(record: Any) -> float | None:
    raster = getattr(record, "raster", None) or {}
    if not isinstance(raster, dict):
        return None
    raw = raster.get("cell_size")
    try:
        return float(raw) if raw not in (None, "") else None
    except (TypeError, ValueError):
        return None


def _dataset_from_record(record: Any, workspace: Any) -> DatasetParams | None:
    path = _strip_root(str(getattr(record, "path", "") or ""), workspace)
    if not path:
        return None
    wkid = getattr(record, "wkid", None)
    try:
        wkid = int(wkid) if wkid not in (None, "") else None
    except (TypeError, ValueError):
        wkid = None
    extra = getattr(record, "extra", None)
    forensics = extra.get("forensics") if isinstance(extra, dict) and isinstance(extra.get("forensics"), dict) else {}
    raw_inf = forensics.get("inferred_wkid")
    try:
        inferred_wkid = int(raw_inf) if raw_inf not in (None, "") else None
    except (TypeError, ValueError):
        inferred_wkid = None
    crs_verdict = str(forensics.get("crs_verdict") or "CONSISTENT")
    raster_nature = str(forensics.get("raster_nature") or "")
    return DatasetParams(
        path=path,
        kind=str(getattr(record, "kind", "") or ""),
        crs_name=str(getattr(record, "crs_name", "") or ""),
        wkid=wkid,
        fields=_field_map(record),
        cell_size=_cell_size(record),
        inferred_wkid=inferred_wkid,
        crs_verdict=crs_verdict,
        raster_nature=raster_nature,
    )


def _requirement_text(item: Any) -> str:
    if isinstance(item, str):
        return item
    text = getattr(item, "text", "")
    acceptance = getattr(item, "acceptance", "")
    return f"{text or ''} {acceptance or ''}".strip()


def _input_declaration(pattern: Any, sentence: str) -> Any:
    """句子里「明确说输入」的声明；跨度里提到成果/输出时不算（跨逗号的成果声明）。"""
    for match in pattern.finditer(sentence):
        if not any(hint in match.group(1) for hint in _OUTPUT_HINTS):
            return match
    return None


def _apply_declared(contract: DataContract, requirements: Sequence[Any]) -> None:
    """需求里「输入 WKID …」这类点名声明覆盖 catalog（优先级 ① > ②）。

    只认两类句子：**明确说输入/源**、且**点名了一个数据集**。别的写法一律只
    记进 ``declared`` 供计划卡展示——「成果坐标系 WKID 4490」若被当成输入坐标系，
    就会把正确代码拦下来，误报比漏拦贵。
    """
    for item in requirements or ():
        text = _requirement_text(item)
        if not text:
            continue
        for sentence in re.split(r"[。；;\n]", text):
            if not sentence.strip():
                continue
            wkid_match = _input_declaration(_DECLARED_WKID_RE, sentence)
            cell_match = _input_declaration(_DECLARED_CELL_RE, sentence)
            if not wkid_match and not cell_match:
                continue
            named = [
                ds
                for ds in contract.datasets.values()
                if any(
                    len(name) >= 2 and name in sentence
                    for name in (ds.path.rsplit("/", 1)[-1], ds.path.rsplit("/", 1)[-1].rsplit(".", 1)[0])
                )
            ]
            if len(named) == 1:
                ds = named[0]
                if wkid_match:
                    ds.wkid = int(wkid_match.group(2))
                    ds.declared = True
                    contract.sources = sorted(set(contract.sources) | {"requirements"})
                if cell_match and ds.cell_size is None:
                    ds.cell_size = float(cell_match.group(2))
                    ds.declared = True
                    contract.sources = sorted(set(contract.sources) | {"requirements"})
                continue
            if wkid_match:
                contract.declared.setdefault("输入 WKID", int(wkid_match.group(2)))
            if cell_match:
                contract.declared.setdefault("格网", float(cell_match.group(2)))


def build_contract(
    records: Iterable[Any],
    workspace: Any = None,
    requirements: Sequence[Any] = (),
) -> DataContract:
    """由 catalog 记录（+ 需求声明）建契约；没有任何记录时返回空契约。"""
    datasets: dict[str, DatasetParams] = {}
    for record in records or ():
        params = _dataset_from_record(record, workspace)
        if params is None or _is_output(params.path):
            continue
        datasets[_norm(params.path)] = params
    contract = DataContract(
        datasets=datasets,
        sources=["catalog"] if datasets else [],
    )
    if datasets and requirements:
        _apply_declared(contract, requirements)
    return contract


# --------------------------------------------------- 从代码反查 catalog 记录


def code_path_candidates(code: str, workspace: Any = None) -> list[str]:
    """代码里出现的、像数据路径的字面量（相对 workspace，保留大小写）。

    只用于「拿这些路径去 catalog 反查记录」，不做任何判定；注释里的路径天然
    不算（注释不是 AST 节点），但**裸字符串语句 / 文档字符串**也不算——它们
    只是说明文字，照着它们建契约会连上代码根本没用到的数据集。
    """
    text = str(code or "")
    try:
        tree = ast.parse(text)
    except SyntaxError:
        return sorted({match.group(0) for match in _PATH_RE.finditer(text)})

    statement_strings = {
        id(sub.value)
        for sub in ast.walk(tree)
        if isinstance(sub, ast.Expr) and isinstance(sub.value, ast.Constant)
    }
    env = _collect_env(tree)
    texts: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str) and id(node) not in statement_strings:
            texts.add(node.value)
    for values in env.values():
        texts |= values
    candidates: set[str] = set()
    for blob in texts:
        for match in _PATH_RE.finditer(blob):
            candidates.add(_strip_root(match.group(0), workspace))
        stripped = _strip_root(blob, workspace)
        if stripped and _PATH_RE.fullmatch(stripped):
            candidates.add(stripped)
    return sorted(c for c in candidates if c)


def _lookup_one(catalog: Any, key: str, workspace: Any) -> Any | None:
    rel = _strip_root(key, workspace)
    if not rel:
        return None
    for variant in (rel, rel.replace("/", "\\")):
        try:
            record = catalog.get(variant)
        except Exception:  # catalog 读失败不能拖垮守卫
            logger.debug("contract: catalog.get(%r) 失败", variant, exc_info=True)
            record = None
        if record is not None:
            return record
    leaf = rel.rsplit("/", 1)[-1]
    if not leaf:
        return None
    rows: list[Any] = []
    for kwargs in ({"name_like": leaf}, {"path_like": leaf}):
        try:
            rows.extend(catalog.list_datasets(limit=20, **kwargs) or [])
        except Exception:
            logger.debug("contract: catalog.list_datasets(%r) 失败", kwargs, exc_info=True)
    unique = {str(getattr(row, "path", "")): row for row in rows if getattr(row, "path", "")}
    exact = [row for key_, row in unique.items() if _norm(key_, workspace) == _norm(rel)]
    if len(exact) == 1:
        return exact[0]
    by_name = [
        row
        for row in unique.values()
        if _strip_root(str(row.path), workspace).rsplit("/", 1)[-1].lower() == leaf.lower()
        or str(getattr(row, "name", "") or "").lower() == leaf.lower()
    ]
    # 同名多条 = 分不清是哪份数据：宁可不建契约（不拦），也不猜。
    return by_name[0] if len(by_name) == 1 else None


def lookup_records(catalog: Any, code: str, workspace: Any = None) -> list[Any]:
    """按代码里出现的路径，从 catalog 反查数据集记录（去重、宁缺勿滥）。"""
    if catalog is None:
        return []
    found: dict[str, Any] = {}
    for key in code_path_candidates(code, workspace):
        record = _lookup_one(catalog, key, workspace)
        if record is not None:
            found.setdefault(str(getattr(record, "path", "")), record)
    return list(found.values())


# ------------------------------------------------------------------ 判定


class _Ctx:
    """一次判定用的上下文：AST、变量表、已投影的路径。"""

    def __init__(self, tree: ast.AST, contract: DataContract, workspace: Any) -> None:
        self.tree = tree
        self.contract = contract
        self.workspace = workspace
        self.env = _collect_env(tree)
        #: 变量名 → [(行号, 赋值右侧)]。**所有**赋值都记（不只推导式）：聚合实参是
        #: 名字时只认调用之前最后一次绑定——``vals = [未过滤]`` 之后同名重绑成
        #: ``vals = [v for v in vals if v is not None]`` / ``list(filter(...))`` 是
        #: 正确代码，拿第一次绑定判违规就是误报。
        self.assigns: dict[str, list[tuple[int, ast.expr]]] = {}
        for node in ast.walk(tree):
            if isinstance(node, ast.Assign):
                for target in node.targets:
                    if isinstance(target, ast.Name):
                        self.assigns.setdefault(target.id, []).append((node.lineno, node.value))
        self.projected: set[str] = set()
        self.projected_names: set[str] = set()
        self._scan_projected()

    def last_binding(self, name: str, before_line: int) -> ast.expr | None:
        """名字在 ``before_line`` 之前最后一次被赋的值（同名重绑只认最后一次）。"""
        rows = [row for row in self.assigns.get(name, ()) if row[0] < before_line]
        return max(rows, key=lambda row: row[0])[1] if rows else None

    def _scan_projected(self) -> None:
        # 输出路径：**所有**调用形态都算（``Project(...)`` 单独写一行同样是投影）；
        # 变量名只从 ``ast.Assign`` 取（名字只在那里出现）。
        for node in ast.walk(self.tree):
            if isinstance(node, ast.Call) and _canonical(_call_name(node.func)) in _PROJECT_FUNCS:
                for text in _expr_strings(_arg(node, 1), self.env):
                    self.projected.add(_norm(text, self.workspace))
        for node in ast.walk(self.tree):
            if not isinstance(node, ast.Assign) or not isinstance(node.value, ast.Call):
                continue
            if _canonical(_call_name(node.value.func)) not in _PROJECT_FUNCS:
                continue
            for target in node.targets:
                if isinstance(target, ast.Name):
                    self.projected_names.add(target.id)

    def dataset(self, node: Any) -> DatasetParams | None:
        for text in _expr_strings(node, self.env):
            params = self.contract.match(text, self.workspace)
            if params is not None:
                return params
        logger.debug("contract: 解析不出数据集，跳过判定：%s", _snippet(ast.dump(node) if node is not None else ""))
        return None

    def is_projected(self, node: Any) -> bool:
        if isinstance(node, ast.Name) and node.id in self.projected_names:
            return True
        return any(_norm(text, self.workspace) in self.projected for text in _expr_strings(node, self.env))

    def datasets_in(self, node: Any) -> list[DatasetParams]:
        """节点（含子表达式）里能对上的所有数据集，不进入重采样工具内部。"""
        found: dict[str, DatasetParams] = {}
        for sub in _walk_pruned(node, _RESAMPLE_FUNCS):
            if isinstance(sub, ast.Name):
                texts = self.env.get(sub.id, set())
            elif isinstance(sub, ast.Constant) and isinstance(sub.value, str):
                texts = {sub.value}
            else:
                continue
            for text in texts:
                params = self.contract.match(text, self.workspace)
                if params is not None:
                    found[params.path] = params
        return list(found.values())


def _walk_pruned(node: Any, skip_calls: frozenset[str]):
    """深度遍历 AST，但**不进入**指定调用内部（它们的输出已经换过格网）。"""
    yield node
    if isinstance(node, ast.Call) and _canonical(_call_name(node.func)) in skip_calls:
        return
    for child in ast.iter_child_nodes(node):
        yield from _walk_pruned(child, skip_calls)


def _dedupe(violations: list[Violation]) -> list[Violation]:
    """同一规则对同一数据集只报一次（同一条代码里可能命中多处）。"""
    seen: set[tuple[str, str]] = set()
    out: list[Violation] = []
    for violation in violations:
        key = (violation.rule, violation.dataset)
        if key in seen:
            continue
        seen.add(key)
        out.append(violation)
    return out


def _check_geo_area(ctx: _Ctx) -> list[Violation]:
    """地理坐标系上算面积：``CalculateGeometryAttributes(..., "AREA")`` / ``!shape.area!``。"""
    out: list[Violation] = []
    for node in ast.walk(ctx.tree):
        if not isinstance(node, ast.Call):
            continue
        name = _canonical(_call_name(node.func))
        target = _arg(node, 0)
        if name == "CalculateGeometryAttributes":
            asks_area = any(text.strip().upper() == "AREA" for text in _strings_under(_arg(node, 1)))
            if not asks_area:
                continue
            # 显式给了计算坐标系（关键字 coordinate_system 或第 5 个位置实参）就是
            # 「按这个坐标系算几何」：输入自身是 4490 也算得出平方米，不能再按输入 CRS 拦。
            if any(keyword.arg == "coordinate_system" for keyword in node.keywords) or len(node.args) > 4:
                continue
        elif name == "CalculateField":
            expression = " ".join(_strings_under(_arg(node, 2))).lower()
            if "!shape.area!" not in expression:
                continue
        else:
            continue
        params = ctx.dataset(target)
        if params is None or not params.is_geographic or ctx.is_projected(target):
            continue
        label = f"WKID {params.wkid}" if params.wkid is not None else (params.crs_name or "地理坐标系")
        suggestion = _PROJECTED_SUGGEST.get(int(params.wkid or 0), "对应投影坐标系（EPSG 3xxx / 45xx）")
        out.append(
            Violation(
                rule="geo_area",
                dataset=params.path,
                line=getattr(node, "lineno", 0),
                message=f"{params.path} 是地理坐标系（{label}），在它上面算 AREA 得到的是「度²」，不是平方米。",
                hint=(
                    f"先 arcpy.management.Project_management(输入, 投影后的要素类, {suggestion}) 再算面积；"
                    "或改用 AREA_GEODESIC（测地线面积）。"
                ),
            )
        )
    return out


def _cursor_writes(tree: ast.AST, cursor_call: ast.Call) -> list[ast.Call]:
    """与某次 ``InsertCursor``/``UpdateCursor`` 创建绑定的行写入调用。"""
    writers = {"insertRow", "updateRow"}

    def calls_on(name: str, scope: ast.AST) -> list[ast.Call]:
        return [
            call
            for call in ast.walk(scope)
            if isinstance(call, ast.Call)
            and _call_name(call.func) in writers
            and isinstance(call.func, ast.Attribute)
            and isinstance(call.func.value, ast.Name)
            and call.func.value.id == name
        ]

    for node in ast.walk(tree):
        if isinstance(node, ast.With):
            for item in node.items:
                if item.context_expr is cursor_call and isinstance(item.optional_vars, ast.Name):
                    return calls_on(item.optional_vars.id, node)
        if isinstance(node, ast.Assign) and node.value is cursor_call:
            for target in node.targets:
                if isinstance(target, ast.Name):
                    return calls_on(target.id, tree)
    return []


def _dbf_bytes(value: str) -> int:
    """DBF 文本字段的 ``length`` 是**字节**数（本项目按 GBK 代码页），不是字符数。

    ``errors="replace"`` 保证任何输入都不抛（守卫自己不许崩）。
    """
    return len(value.encode("gbk", "replace"))


def _check_dbf_width(ctx: _Ctx) -> list[Violation]:
    """往窄字段写超长字符串：``insertRow`` / ``updateRow`` / ``CalculateField`` 里的常量串。

    CJK 在 GBK 下每字 2 字节，所以必须按字节比较：``("长"*300)[:250]`` 是 250 个
    字符但 500 字节，写进 ``length=254`` 的字段照样被 arcpy 静默截断。
    """
    out: list[Violation] = []
    for node in ast.walk(ctx.tree):
        if not isinstance(node, ast.Call):
            continue
        name = _canonical(_call_name(node.func))
        if name == "CalculateField":
            params = ctx.dataset(_arg(node, 0))
            field = _const_str(_arg(node, 1), ctx.env)
            expression = _const_str(_arg(node, 2), ctx.env)
            width = params.field_width(field) if params is not None and field else 0
            value = _expression_literal(expression) if expression and "!" not in expression else None
            size = _dbf_bytes(value) if value is not None else 0
            if params is None or not field or value is None or width <= 0 or size <= width:
                continue
            out.append(
                Violation(
                    rule="dbf_width",
                    dataset=params.path,
                    line=getattr(node, "lineno", 0),
                    message=(
                        f"{params.path} 的字段 {field} 宽度只有 {width} 字节，"
                        f"CalculateField 要写 {size} 字节（{len(value)} 个字符，GBK）"
                        "——arcpy 会静默截断，不报错。"
                    ),
                    hint=(
                        f"该字段 length={width} 字节，当前值 {size} 字节（GBK），"
                        f"截到 ≤{width} 字节或先扩字段；"
                        "DBF 文本字段最长 254 字节，超过要拆字段或改存到 CSV/GDB。"
                    ),
                )
            )
            continue
        if name not in {"InsertCursor", "UpdateCursor"}:
            continue
        fields = _const_str_list(_arg(node, 1))
        if not fields or "*" in fields:
            continue
        params = ctx.dataset(_arg(node, 0))
        if params is None:
            continue
        for write in _cursor_writes(ctx.tree, node):
            if not write.args:
                continue
            row = write.args[0]
            if not isinstance(row, (ast.Tuple, ast.List)):
                continue
            for index, element in enumerate(row.elts[: len(fields)]):
                value = _const_str(element, ctx.env)
                width = params.field_width(fields[index])
                size = _dbf_bytes(value) if value is not None else 0
                if value is None or width <= 0 or size <= width:
                    continue
                out.append(
                    Violation(
                        rule="dbf_width",
                        dataset=params.path,
                        line=getattr(write, "lineno", 0),
                        message=(
                            f"{params.path} 的字段 {fields[index]} 宽度只有 {width} 字节，"
                            f"要写 {size} 字节（{len(value)} 个字符，GBK）"
                            "——arcpy 会静默截断，不报错。"
                        ),
                        hint=(
                            f"该字段 length={width} 字节，当前值 {size} 字节（GBK），"
                            f"先截到 ≤{width} 字节或扩字段；"
                            "DBF 文本字段最长 254 字节，超过要拆字段或改存到 CSV/GDB。"
                        ),
                    )
                )
                break
    return out


def _target_names(node: Any) -> set[str]:
    """推导式目标的变量名（``(v,)`` / ``r`` / ``[a, b]``）。"""
    if isinstance(node, ast.Name):
        return {node.id}
    if isinstance(node, (ast.Tuple, ast.List)):
        names: set[str] = set()
        for element in node.elts:
            names |= _target_names(element)
        return names
    return set()


def _filters_none(comp: ast.comprehension) -> bool:
    """推导式里有没有把空值滤掉（``if x is not None`` / 真值判断 ``if x``）。"""
    names = _target_names(comp.target)
    for condition in comp.ifs:
        if any(isinstance(sub, ast.Constant) and sub.value is None for sub in ast.walk(condition)):
            return True
        # ``if v`` 也把 None 滤掉了（虽然同时滤掉 0/空串，但不会再 TypeError）
        if isinstance(condition, ast.Name) and condition.id in names:
            return True
    return False


def _check_null_stats(ctx: _Ctx) -> list[Violation]:
    """空值直接参与聚合：``mean([v for v in cursor(...)])`` 且字段实测有空值。"""
    out: list[Violation] = []
    for node in ast.walk(ctx.tree):
        if not isinstance(node, ast.Call) or _canonical(_call_name(node.func)) not in _AGG_NAMES:
            continue
        for argument in node.args:
            candidates: list[ast.expr] = []
            if isinstance(argument, (ast.ListComp, ast.GeneratorExp, ast.SetComp)):
                candidates = [argument]
            elif isinstance(argument, ast.Name):
                # 先赋给变量再聚合（``vals = [...]; mean(vals)``）是最常见的写法；
                # 只认调用之前**最后一次**绑定——同名重绑成已过滤的列表是正确代码。
                binding = ctx.last_binding(argument.id, node.lineno)
                candidates = [binding] if binding is not None else []
            for comp_expr in candidates:
                if not isinstance(comp_expr, (ast.ListComp, ast.GeneratorExp, ast.SetComp)):
                    continue
                for comp in comp_expr.generators:
                    if not isinstance(comp.iter, ast.Call) or _canonical(_call_name(comp.iter.func)) != "SearchCursor":
                        continue
                    fields = _const_str_list(_arg(comp.iter, 1))
                    if not fields or len(fields) != 1 or fields[0] in {"*", "OID@"}:
                        continue
                    params = ctx.dataset(_arg(comp.iter, 0))
                    if params is None or not params.nullable(fields[0]) or _filters_none(comp):
                        continue
                    out.append(
                        Violation(
                            rule="null_stats",
                            dataset=params.path,
                            line=getattr(node, "lineno", 0),
                            message=(
                                f"{params.path} 的字段 {fields[0]} 实测含空值，"
                                f"直接 {_call_name(node.func)}() 会 TypeError 或把结果算偏。"
                            ),
                            hint=(
                                "聚合前先过滤：[... for (v,) in arcpy.da.SearchCursor(...) if v is not None]，"
                                f"或把 {fields[0]} 的空值先 CalculateField 填成 0/均值并记录口径。"
                            ),
                        )
                    )
                    break
    return out


def _snap_declared(tree: ast.AST) -> bool:
    """代码里有没有设 ``snapRaster`` / ``cellSize``（显式对齐就不拦）。"""
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign):
            for target in node.targets:
                dotted = _dotted(target).lower()
                if dotted.endswith("env.snapraster") or dotted.endswith("env.cellsize"):
                    return True
        if isinstance(node, ast.Call) and _canonical(_call_name(node.func)) == "EnvManager":
            if any(kw.arg in {"snapRaster", "cellSize"} for kw in node.keywords):
                return True
    return False


def _check_grid_snap(ctx: _Ctx) -> list[Violation]:
    """不同 cell_size 的两栅格直接做代数/统计，且没设 snapRaster。"""
    if _snap_declared(ctx.tree):
        return []
    out: list[Violation] = []
    for node in ast.walk(ctx.tree):
        if not isinstance(node, ast.Call) or _canonical(_call_name(node.func)) not in _GRID_FUNCS:
            continue
        params: dict[str, DatasetParams] = {}
        for argument in node.args:
            for found in ctx.datasets_in(argument):
                if found.cell_size:
                    params[found.path] = found
        if len(params) < 2:
            continue
        sizes = {round(float(ds.cell_size or 0), 6) for ds in params.values()}
        if len(sizes) < 2:
            continue
        detail = "、".join(f"{ds.path}={ds.cell_size:g}m" for ds in params.values())
        first = next(iter(params.values()))
        out.append(
            Violation(
                rule="grid_snap",
                dataset=first.path,
                line=getattr(node, "lineno", 0),
                message=(
                    f"{_call_name(node.func)} 的输入格网不一致（{detail}），"
                    "arcpy 会按第一个输入静默重采样，结果位置/数值都对不上。"
                ),
                hint=(
                    f"先 arcpy.env.snapRaster = {first.path}（或 arcpy.env.cellSize = {first.cell_size:g}），"
                    "必要时再 Resample_management 把格网统一到同一 cell_size 与 extent。"
                ),
            )
        )
    return out


def _normalizes_keys(tree: ast.AST) -> bool:
    """代码里有没有先把 Join 键归一（``str(!id!)`` / ``int(!id!)`` / ``.astype(str)``）。"""
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        name = _canonical(_call_name(node.func))
        if name == "CalculateField":
            for text in _strings_under(_arg(node, 2)):
                if re.search(r"\b(?:str|int)\s*\(", text) and re.search(r"![^!\n]+!", text):
                    return True
        if name == "astype" and node.args:
            argument = node.args[0]
            if isinstance(argument, ast.Name) and argument.id in {"str", "int", "int64", "str_"}:
                return True
            if _const_str(argument, {}) in {"str", "int", "int64", "str_"}:
                return True
    return False


def _check_id_type(ctx: _Ctx) -> list[Violation]:
    """字符串 ID 与整型 ID 直接 Join，未先归一。"""
    out: list[Violation] = []
    normalizes = _normalizes_keys(ctx.tree)
    for node in ast.walk(ctx.tree):
        if not isinstance(node, ast.Call) or _canonical(_call_name(node.func)) not in _JOIN_FUNCS:
            continue
        left = ctx.dataset(_arg(node, 0))
        right = ctx.dataset(_arg(node, 2))
        left_field = _const_str(_arg(node, 1), ctx.env)
        right_field = _const_str(_arg(node, 3), ctx.env)
        if left is None or right is None or not left_field or not right_field:
            continue
        left_kind = left.field_kind(left_field)
        right_kind = right.field_kind(right_field)
        if {left_kind, right_kind} != {"str", "int"} or normalizes:
            continue
        out.append(
            Violation(
                rule="id_type",
                dataset=left.path,
                line=getattr(node, "lineno", 0),
                message=(
                    f"{left.path}.{_field_leaf(left_field)} 是字符串，"
                    f"{right.path}.{_field_leaf(right_field)} 是整型——直接 Join 匹配不上（不报错，结果为空/丢行）。"
                ),
                hint=(
                    "先 AddField 一个统一类型的键，再 CalculateField(..., 'str(!id!)')（或 'int(!id!)'）归一，"
                    "然后用新键 JoinField；两侧都归一后再 Join。"
                ),
            )
        )
    return out


_CONTINUOUS_RESAMPLING = frozenset({"bilinear", "cubic", "cubic_spline", "lanczos", "average"})


def _resampling_value(node: Any, env: dict[str, set[str]]) -> str:
    """提取重采样方法名（支持字符串字面量 ``"BILINEAR"`` 与 ``Resampling.bilinear`` 属性）。"""
    text = _const_str(node, env)
    if text:
        return text.strip().lower()
    if isinstance(node, ast.Attribute):
        return str(node.attr or "").strip().lower()
    if isinstance(node, ast.Name):
        vals = env.get(node.id)
        if vals and len(vals) == 1:
            return next(iter(vals)).strip().lower()
    return ""


def _check_categorical_bilinear_guard(ctx: _Ctx) -> list[Violation]:
    """分类/二值栅格严禁使用 BILINEAR/CUBIC 重采样（DAIR-564 §2.2）。"""
    out: list[Violation] = []
    # 代码里引用的所有分类栅格（给 rasterio.warp.reproject 等未直接传路径字符串的调用兜底定位）
    cat_datasets = [
        ds for ds in ctx.contract.datasets.values()
        if str(ds.raster_nature or "").upper() in ("CATEGORICAL", "BINARY_MASK")
    ]
    if not cat_datasets:
        return out

    code_cat_refs = [
        ds for ds in ctx.datasets_in(ctx.tree)
        if str(ds.raster_nature or "").upper() in ("CATEGORICAL", "BINARY_MASK")
    ]

    for node in ast.walk(ctx.tree):
        if not isinstance(node, ast.Call):
            continue
        name = _canonical(_call_name(node.func))
        if name in {"ProjectRaster", "Resample"}:
            target = _arg(node, 0)
            resamp_node = _arg(node, 3)
            resamp = _resampling_value(resamp_node, ctx.env)
            if resamp not in _CONTINUOUS_RESAMPLING:
                continue
            params = ctx.dataset(target)
            if params is None or str(params.raster_nature or "").upper() not in ("CATEGORICAL", "BINARY_MASK"):
                continue
            out.append(
                Violation(
                    rule="categorical_bilinear_guard",
                    dataset=params.path,
                    line=getattr(node, "lineno", 0),
                    message=(
                        f"{params.path} 是分类栅格（{params.raster_nature}），"
                        f"{name} 使用 resampling_type={resamp.upper()} 会静默插值制造虚假地类编码！"
                    ),
                    hint="分类/土地利用/掩膜栅格重投影或重采样必须改为 NEAREST（或 MAJORITY）。",
                )
            )
            continue

        # rasterio.warp.reproject(..., resampling=Resampling.bilinear/cubic)
        if name in {"reproject", "read"}:
            resamp_kw = next((kw.value for kw in node.keywords if kw.arg == "resampling"), None)
            if resamp_kw is None:
                continue
            resamp = _resampling_value(resamp_kw, ctx.env)
            if resamp not in _CONTINUOUS_RESAMPLING:
                continue
            # 先从调用参数找具体数据集，否则关联本脚本中明确打开的唯一分类栅格
            params = None
            for arg in list(node.args) + [kw.value for kw in node.keywords]:
                cand = ctx.dataset(arg)
                if cand is not None and str(cand.raster_nature or "").upper() in ("CATEGORICAL", "BINARY_MASK"):
                    params = cand
                    break
            if params is None and len(code_cat_refs) == 1:
                params = code_cat_refs[0]
            if params is None:
                continue
            out.append(
                Violation(
                    rule="categorical_bilinear_guard",
                    dataset=params.path,
                    line=getattr(node, "lineno", 0),
                    message=(
                        f"{params.path} 是分类栅格（{params.raster_nature}），"
                        f"{name} 使用 Resampling.{resamp} 会静默插值污染分类编码！"
                    ),
                    hint="分类栅格请改为 Resampling.nearest（或 Resampling.mode）。",
                )
            )
    return out


def check_code(code: str, contract: DataContract, workspace: Any = None) -> list[Violation]:
    """静态检查一段 ArcPy/GeoPython 代码是否违反契约（写之前判定，不碰磁盘）。

    空契约、语法错、任何内部异常 → 返回空列表（不拦）。这是**故意的**：
    守卫的价值是零误报，拦不住正确代码比漏拦一条更贵。
    """
    if not code or contract is None or contract.is_empty():
        return []
    try:
        tree = ast.parse(code)
    except SyntaxError:
        logger.debug("contract: 代码语法不完整，跳过契约判定")
        return []
    try:
        ctx = _Ctx(tree, contract, workspace)
        violations: list[Violation] = []
        for rule in (
            _check_geo_area,
            _check_dbf_width,
            _check_null_stats,
            _check_grid_snap,
            _check_id_type,
            _check_categorical_bilinear_guard,
        ):
            violations.extend(rule(ctx))
        return _dedupe(violations)
    except Exception:  # 守卫自己出错绝不能拦正常代码
        logger.warning("contract: 判定过程异常，放行本次代码", exc_info=True)
        return []
