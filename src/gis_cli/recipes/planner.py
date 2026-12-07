# -*- coding: utf-8 -*-
"""配方规划器（S5-A）：任务目标 + 数据契约 → 1~3 条推荐配方链。

为什么要它：47 个配方自带断言与踩坑说明，模型却写了 1773 段 execute_code 只调了
150 次 run_recipe —— 流程里缺「先选方法、再执行」这一步。这里在动手前把
「这道题该用哪 1~3 条配方」摆到计划卡与系统提示里。

**纯规则、不调 LLM**：多一次模型往返就多一次延迟与幻觉，而配方匹配本身就是关键词
问题。打分直接复用 ``Recipe.match_score``（id/name 命中 +6、description +3、每个
trigger +4），本模块只补它不做的两件事：

1. **切查询词**：``match_score`` 按空白切词再做子串匹配，整句中文既不是任何配方的
   id/name 子串、也不是任何触发词的超串，得分恒为 0。所以把目标切成 2~4 字片段
   （中文）+ 英文词/编号（直取），不引入分词依赖；
2. **可用性与前置条件**：后端不可用的配方直接剔除（与 ``store._backend_note`` 同
   口径，可用后端取自执行器自己的 ``runner.backends`` 声明）；配方自己的前置条件
   （如「已投影到投影坐标系」）与绑定到的数据不符时降权，并把原因写进 ``why``。

返回 ``[]`` 是合法结果：没有候选就不硬凑（计划卡整段不显示）。
"""

from __future__ import annotations

import logging
import re
from typing import Any

from .backends import DEFAULT_BACKEND, runner_backends
from .schema import Recipe

logger = logging.getLogger(__name__)

#: 默认最多推荐几条（计划卡与系统提示都按这个宽度设计）。
DEFAULT_LIMIT = 3

#: 单次规划最多用多少个查询词。长任务提示动辄上千字，2~4 字片段会到几百个：
#: 不封顶一是把每个配方的打分都堆高（同一触发词被多个片段重复计分），
#: 二是单次规划会超过 50ms 预算。实测 60 个词在 1400 字的目标上约 11ms。
MAX_TOKENS = 60

#: 「高分候选」判据（给 recipe_miss 埋点用，见 :func:`high_score_candidates`)：
#: ``match_score`` 是逐词累加，同一个任务写得越长总分越高（实测 130 字的目标
#: top=59，1400 字的目标 top=52 但十条候选都过 10 分），所以不能只用绝对阈值：
#: 绝对下限 ``MISS_MIN_SCORE=10`` ≈ 名称命中(6)+一个触发词(4)，或三个触发词；
#: 再要求不低于最高分的一半，避免把长目标里的弱候选全记成「该用没用」。
MISS_MIN_SCORE = 10
MISS_RELATIVE_RATIO = 0.5

#: 只看规划分会把「检查字段类型 / 核对坐标系 / 删临时层」也记成「该用配方没用」
#: （DAIR-486 实测 12 条里 8 条是这种误报）。所以 ``recipe_miss`` 再叠两道闸：
#:
#: 1. **本步得在造数据**：描述里得有一个造数据的动作词（投影/去重/缓冲/聚合…），
#:    没有就判不了，宁可不记；若**首动词**是只读动作（检查/核对/清理…），还得另有
#:    产出词（创建/写入/输出…）才算——「核对投影后的坐标范围」不记，
#:    「核对坐标系并创建两个 GDB，写入 county_wgs84」要记；
#: 2. **命中的是这一条候选**：用本步 description 与候选配方自己的触发词/名称/描述
#:    算一次 ``match_score``，低于 ``STEP_MATCH_MIN_SCORE`` 不算（与规划分同一口径）。
_STEP_READONLY_PREFIXES = (
    "检查",
    "校验",
    "验证",
    "核验",
    "检验",
    "核查",
    "查看",
    "读取",
    "核对",
    "确认",
    "比对",
    "比较",
    "列出",
    "清理",
    "删除",
    "移除",
)
#: 「这一步会造出新数据」的动作词。故意不收「统计」：它既可能是只读汇总也可能是
#: 空间统计，交给第二条闸（配方匹配分）判，别在这里一刀切。
_STEP_ACTION_WORDS = (
    "投影",
    "project",
    "转换",
    "转成",
    "定义坐标系",
    "定义投影",
    "去重",
    "删除重复",
    "缓冲",
    "融合",
    "叠加",
    "相交",
    "裁剪",
    "擦除",
    "合并",
    "聚合",
    "汇总",
    "连接",
    "插值",
    "栅格化",
    "矢量化",
    "简化",
    "提取",
    "计算",
    "生成",
    "创建",
    "新建",
    "写入",
    "导出",
    "输出",
    "修复",
    "筛选",
    "分类",
    "制图",
    "出图",
    "重采样",
)

#: 首动词是只读动作时，得另有这些「真的在写东西」的词才能算造数据。
_STEP_CREATE_WORDS = (
    "创建",
    "新建",
    "写入",
    "输出",
    "导出",
    "生成",
    "保存",
    "写出",
)

#: 「产物类型」闸（S6-A2）：只有这四类产物能被配方认领，且**只认具体产物**——
#: 文件后缀 / 数据形态名词。通用动词（创建/生成/计算/处理）一律不算，它们正是
#: DAIR-498 两条误报（「创建两个 GDB」→ define_then_project、「计算 NNI」→
#: raster_calculator）的共因。判不出类型就**不提示**（宁可漏，不许猜）。
#: 注意 ``.gdb`` 单独出现不算矢量：文件地理数据库是**容器**，建两个空库不产出数据。
_STEP_KIND_EVIDENCE: tuple[tuple[str, tuple[str, ...]], ...] = (
    (
        "raster",
        (".tif", ".tiff", ".img", ".jp2", ".grd", "tiff", "栅格", "影像", "像元", "dem"),
    ),
    (
        "vector",
        (".shp", ".gpkg", ".gdb/", ".gdb\\", "要素类", "矢量", "点要素", "面要素", "线要素", "转点"),
    ),
    ("table", (".csv", ".xlsx", ".dbf", "统计表", "属性表", "频数表", "汇总表", "输出表")),
    (
        "map",
        (
            ".aprx",
            ".mxd",
            ".pdf",
            ".jpg",
            ".jpeg",
            ".png",
            ".html",
            ".kml",
            "地图",
            "制图",
            "布局",
        ),
    ),
)

#: 配方 ``validation`` 里的产物判据 → 产物类型（输出参数没写清时的第二证据）。
#: ``file_exists`` 太弱（表/JSON/报告都用它），不在这里猜。
_RECIPE_VALIDATION_KIND = {
    "vector_exists": "vector",
    "feature_count_gt": "vector",
    "fields_present": "vector",
    "crs_wkid": "vector",
    "raster_exists": "raster",
    "raster_not_constant": "raster",
    "image_not_blank": "map",
}

#: 配方侧的产物证据（**只看数据形态名词**）：输出参数的描述里会同时列出各后端
#: 的路径后缀（「.dbf 或 .gdb/表名；gdal 后端：.csv 或 .gpkg」），按后缀判会一半
#: 落在矢量、一半落在表。名词不会歧义。
_RECIPE_KIND_EVIDENCE: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("raster", ("栅格", "影像", "像元")),
    ("vector", ("要素类", "点要素", "面要素", "线要素", "矢量", "图层")),
    ("table", ("统计表", "属性表", "输出表", "表路径", "表名", "频数表", "汇总表")),
    #: 不收「出图」：它是「输出图层」的子串，会把矢量的输出参数误判成地图。
    ("map", ("地图", "制图", "布局", "jpg", "地图文档")),
)

#: 本步 description 与**该条**候选配方的匹配下限：与规划分同一口径（≈ 名称命中
#: 6 + 一个触发词 4）。
STEP_MATCH_MIN_SCORE = MISS_MIN_SCORE

#: 每缺一个**输入数据**参数降一档：输入都定位不到的配方多半不是这道题的主配方
#: （实测：缓冲任务里 zone_raster_sum 靠「缓冲区」触发词拿到高分，但 zone/raster
#: 输入一个都定位不到；buffer_dissolve 参数全齐，应该排前面）。
#: 只算输入路径：output_path / target_key / statistics 这类由模型按需求自己给的
#: 参数不算「定位不到」（属性表挂接天然要 3 个必填参数，不能因此掉到建库后面）。
MISSING_PARAM_DISCOUNT = 0.85

_CJK_RUN = re.compile(r"[\u4e00-\u9fff]+")
_LATIN = re.compile(r"[A-Za-z][A-Za-z0-9_.+-]+")
_NUMBER = re.compile(r"\d{3,}")

#: 每个 CJK 连续段里各长度片段最多取几个（按步长抽样，保住整段覆盖）。
_SPAN_CAP = {2: 24, 3: 10, 4: 6}

#: 会被当成「产出」的路径后缀（与计划卡的 ``_OUTPUT_EXTS`` 同一口径）。
_OUTPUT_EXT = (
    ".gdb",
    ".shp",
    ".gpkg",
    ".csv",
    ".xlsx",
    ".dbf",
    ".tif",
    ".tiff",
    ".jpg",
    ".jpeg",
    ".png",
    ".aprx",
    ".mxd",
    ".pdf",
    ".html",
    ".kml",
)
_PATH_SPLIT = re.compile(r"[\s，,;；、。：:()（）\[\]【】\"'`]+")

#: 目标里点名目标坐标系的三类写法（先 EPSG/WKID 显式，再「投影到 4508」）。
_CRS_PATTERNS = (
    re.compile(r"epsg\s*[:：]?\s*(\d{4,6})", re.IGNORECASE),
    re.compile(r"wkid\s*[:：]?\s*(\d{4,6})", re.IGNORECASE),
    re.compile(r"(?:投影到|投影为|转换到|坐标系为|坐标系是|目标坐标系)\s*(?:epsg\s*[:：]?\s*)?(\d{4,6})"),
)

#: 配方前置条件里「必须先投影」的说法（命中就检查绑定到的数据是不是地理坐标系）。
_PROJECTED_HINTS = ("投影坐标系", "米制", "距离单位", "米单位")

_VECTOR_KINDS = ("vector", "feature_class")
_RASTER_KINDS = ("raster",)
_TABLE_KINDS = ("table",)

_CRS_PARAMS = ("target_srid", "srid", "wkid", "epsg", "target_crs", "crs", "spatial_reference")
_RASTER_HINTS = ("raster", "dem", "image", "grid")
_TABLE_HINTS = ("table", "csv", "dbf")
#: 参数名里的数据种类提示：有提示就按提示取，没有才按配方的主 domain 猜。
_VECTOR_HINTS = ("zone", "point", "polygon", "line", "feature", "vector", "layer")
#: 不带 ``_path`` 后缀、但确实是一个数据集的参数名。
_VECTOR_NAMES = ("points", "point", "zones", "zone", "features", "feature", "fc", "layer", "input", "source", "dataset", "in_features")
#: 目录 / 容器参数：拿一个数据集路径去填是错的（建库的父目录不是库本身）。
_DIR_PARAMS = ("out_dir", "output_dir", "work_dir", "gdb_path", "workspace_gdb", "parent_dir", "folder")
#: 距离类参数：目标里写了「500 米」就直接填（按参数声明的类型收敛）。
_DISTANCE_PARAMS = ("distance", "buffer_distance", "radius", "buffer_radius", "search_distance")
_DISTANCE = re.compile(
    r"(\d+(?:\.\d+)?)\s*(千米|公里|米|km(?![a-z])|kilometers?\b|meters?\b|m(?![a-z]))",
    re.IGNORECASE,
)
_DISTANCE_UNITS = {
    "米": "Meters",
    "m": "Meters",
    "meter": "Meters",
    "meters": "Meters",
    "千米": "Kilometers",
    "公里": "Kilometers",
    "km": "Kilometers",
    "kilometer": "Kilometers",
    "kilometers": "Kilometers",
}


def _sample(items: list[str], cap: int) -> list[str]:
    """按步长抽样到 ``cap`` 个（不是截断：截断会让长目标后半段的关键词永远取不到）。"""
    if len(items) <= cap:
        return items
    step = len(items) / cap
    return [items[int(i * step)] for i in range(cap)]


def query_tokens(goal: str) -> list[str]:
    """把任务目标切成查询词：中文 2~4 字片段 + 英文词/编号直取（不引入分词依赖）。"""
    text = str(goal or "")
    tokens = [m.group(0).lower() for m in _LATIN.finditer(text)]
    tokens += [m.group(0) for m in _NUMBER.finditer(text)]
    grams: list[str] = []
    for match in _CJK_RUN.finditer(text):
        run = match.group(0)
        for size, cap in _SPAN_CAP.items():
            span = [run[i : i + size] for i in range(len(run) - size + 1)]
            grams.extend(_sample(span, cap))
    seen: set[str] = set()
    unique: list[str] = []
    for gram in grams:
        if gram not in seen:
            seen.add(gram)
            unique.append(gram)
    return tokens + _sample(unique, MAX_TOKENS)


# ---------------------------------------------------------------- 契约取值


def _datasets(contract: Any | None) -> list[Any]:
    """契约里的数据集（契约可能是 None / 空 / 任何实现，一律防御性读取）。"""
    if contract is None:
        return []
    raw = getattr(contract, "datasets", None) or {}
    try:
        return [item for item in raw.values()] if isinstance(raw, dict) else list(raw)
    except (TypeError, AttributeError):
        return []


def _kind(dataset: Any) -> str:
    return str(getattr(dataset, "kind", "") or "").strip().lower()


def _in_kinds(dataset: Any, kinds: tuple[str, ...]) -> bool:
    return _kind(dataset) in kinds


def _name_in_goal(dataset: Any, low_goal: str) -> bool:
    """数据名（文件名或去掉后缀的名字）在目标里出现过 —— 多候选时用它定位。"""
    path = str(getattr(dataset, "path", "") or "").replace("\\", "/")
    leaf = path.rsplit("/", 1)[-1]
    for name in (leaf, leaf.rsplit(".", 1)[0]):
        if len(name) >= 2 and name.lower() in low_goal:
            return True
    return False


def _pick_dataset(candidates: list[Any], low_goal: str) -> Any | None:
    """只填能唯一定位的：唯一一个候选，或多候选里只有一个在目标里被点名。"""
    if len(candidates) == 1:
        return candidates[0]
    named = [item for item in candidates if _name_in_goal(item, low_goal)]
    return named[0] if len(named) == 1 else None


def _goal_outputs(goal: str) -> list[str]:
    """目标里点名的产出路径（带产出后缀且带目录；光一个文件名说不清是输入还是产出）。"""
    out: list[str] = []
    for token in _PATH_SPLIT.split(str(goal or "").replace("\\", "/")):
        raw = token.strip("，,。;；、()（）[]【】\"'`")
        if "/" not in raw or not raw.lower().endswith(_OUTPUT_EXT):
            continue
        if raw not in out:
            out.append(raw)
    return out


def _goal_crs(goal: str) -> str | None:
    """目标里点名的目标坐标系（EPSG/WKID 优先；「投影到 4508」这类取最后一次）。"""
    text = str(goal or "")
    for pattern in _CRS_PATTERNS[:2]:
        found = pattern.findall(text)
        if found:
            # 同一句里常先写源坐标系、后写目标坐标系（「4326 → 投影到 4508」）
            return found[-1]
    match = _CRS_PATTERNS[2].search(text)
    return match.group(1) if match else None


def _goal_distance(goal: str) -> tuple[float, str] | None:
    """目标里写的距离（数值 + 人话单位名）；没写就 None。"""
    match = _DISTANCE.search(str(goal or ""))
    if match is None:
        return None
    try:
        number = float(match.group(1))
    except (TypeError, ValueError):
        return None
    return number, _DISTANCE_UNITS.get(match.group(2).lower(), "Meters")


def _unique_wkid(datasets: list[Any]) -> str | None:
    wkids = {
        str(getattr(item, "wkid"))
        for item in datasets
        if getattr(item, "wkid", None) not in (None, "")
    }
    return next(iter(wkids)) if len(wkids) == 1 else None


def _pick_field(datasets: list[Any], low_goal: str) -> str | None:
    """目标里点名的字段（契约里有同名且唯一时才算定位到）。"""
    hits: dict[str, str] = {}
    for dataset in datasets:
        for key, info in (getattr(dataset, "fields", None) or {}).items():
            name = str((info or {}).get("name") or key)
            if len(name) >= 2 and name.lower() in low_goal:
                hits.setdefault(name.lower(), name)
    return next(iter(hits.values())) if len(hits) == 1 else None


class _Bindings:
    """一次规划里从契约抽出来的可用值：全部「唯一定位」才填，否则为 None。"""

    def __init__(self, contract: Any | None, goal: str) -> None:
        self.datasets = _datasets(contract)
        low = str(goal or "").lower()
        self.vectors = [d for d in self.datasets if _in_kinds(d, _VECTOR_KINDS)]
        self.rasters = [d for d in self.datasets if _in_kinds(d, _RASTER_KINDS)]
        self.tables = [d for d in self.datasets if _in_kinds(d, _TABLE_KINDS)]
        self.vector = _pick_dataset(self.vectors, low)
        self.raster = _pick_dataset(self.rasters, low)
        self.table = _pick_dataset(self.tables, low)
        self.crs = _goal_crs(goal) or _unique_wkid(self.datasets)
        self.field = _pick_field(self.datasets, low)
        self.distance = _goal_distance(goal)
        outputs = _goal_outputs(goal)
        # 目标里点了两个产出路径时不知道哪个属于哪条配方 → 不填（进 missing_params）
        self.output = outputs[0] if len(outputs) == 1 else None

    @staticmethod
    def _for_param(candidates: list[Any], picked: Any | None, key: str) -> Any | None:
        """多候选时用参数名再定一次（``points`` → 名字里带 point 的那一个）。"""
        if picked is not None:
            return picked
        stem = key.rsplit("_", 1)[0].rstrip("s")
        if len(stem) < 2:
            return None
        hits = [item for item in candidates if stem in str(getattr(item, "path", "")).lower()]
        return hits[0] if len(hits) == 1 else None


# ---------------------------------------------------------------- 参数绑定


def _is_pathish(key: str) -> bool:
    """参数是不是在要一个路径/数据集（而不是名字、字段列表、表达式）。"""
    return key.endswith(("_path", "_table", "_layer", "_feature")) or key in (
        "path",
        "input",
        "source",
        "dataset",
        "table",
        "layer",
    )


def _is_input_param(key: str) -> bool:
    """参数是不是「一个输入数据集」（缺它 = 输入定位不到，而不是模型自己填个名字就行）。"""
    return _is_pathish(key) and key not in _DIR_PARAMS and not _is_output_param(key)


def _is_output_param(key: str) -> bool:
    if key in _DIR_PARAMS:
        # 目录参数/父目录参数不能拿一个产出数据集路径去填
        return False
    return key.startswith("output") or key.startswith("out_") or key in ("result_path", "dest_path")


def _coerce(value: Any, spec: Any) -> Any:
    """按配方声明的类型收敛（``target_srid`` 声明 integer 时给 int）。"""
    if str(getattr(spec, "type", "") or "").lower() in ("integer", "int"):
        try:
            return int(str(value).strip())
        except (TypeError, ValueError):
            return value
    return value


def _distance_value(distance: tuple[float, str] | None, spec: Any) -> Any:
    """按参数声明的类型给距离：number 给裸数值，string 给 ``"500 Meters"`` 这种带单位写法。"""
    if distance is None:
        return None
    number, unit = distance
    if str(getattr(spec, "type", "") or "").lower() in ("number", "integer", "int", "float"):
        return int(number) if number.is_integer() else number
    return f"{number:g} {unit}"


def _primary_kind(recipe: Recipe) -> str:
    """配方的主数据种类：用于没有参数名提示时决定通用 ``*_path`` 该填哪类数据。"""
    domain = f"{getattr(recipe, 'domain', '')} {getattr(recipe, 'category', '')}".lower()
    return "raster" if "raster" in domain else "vector"


def _bind_params(recipe: Recipe, bindings: _Bindings) -> tuple[dict[str, Any], list[str]]:
    """把契约里能唯一定位的值填进 ``params``，其余必填项进 ``missing_params``。"""
    bound: dict[str, Any] = {}
    missing: list[str] = []
    used: set[str] = set()
    primary = _primary_kind(recipe)
    for name, spec in (recipe.params or {}).items():
        key = str(name).lower()
        value: Any = None
        pathish = _is_pathish(key)
        if key in _DIR_PARAMS:
            value = None
        elif _is_output_param(key):
            value = bindings.output
        elif key in _CRS_PARAMS:
            value = bindings.crs
        elif key.endswith("_field") or key in ("field", "fields"):
            value = bindings.field
        elif key in _DISTANCE_PARAMS:
            value = _distance_value(bindings.distance, spec)
        elif pathish and any(hint in key for hint in _RASTER_HINTS):
            value = getattr(bindings._for_param(bindings.rasters, bindings.raster, key), "path", None)
        elif pathish and any(hint in key for hint in _TABLE_HINTS):
            value = getattr(bindings._for_param(bindings.tables, bindings.table, key), "path", None)
        elif key in _VECTOR_NAMES or (pathish and any(hint in key for hint in _VECTOR_HINTS)):
            value = getattr(bindings._for_param(bindings.vectors, bindings.vector, key), "path", None)
        elif pathish:
            # 通用路径参数按配方的主数据种类取（project_raster 的 input_path 不能填矢量）
            if primary == "raster":
                value = getattr(bindings.raster, "path", None)
            else:
                value = getattr(bindings._for_param(bindings.vectors, bindings.vector, key), "path", None)
        # 同一个数据集不能同时当两个参数（clip 的 input_path 与 clip_path、
        # point_centers 的 out_centers 与 out_lines 都会被填成同一条）
        if value in (None, "") or str(value) in used:
            value = None
        if value is not None:
            bound[str(name)] = _coerce(value, spec)
            used.add(str(value))
        elif bool(getattr(spec, "required", False)) and getattr(spec, "default", None) is None:
            missing.append(str(name))
    return bound, missing


def _precondition_notes(recipe: Recipe, datasets: list[Any]) -> tuple[float, list[str]]:
    """配方前置条件与绑定到的数据不符时降权，并给出人话原因。"""
    text = " ".join(str(item) for item in (recipe.preconditions or []))
    if not any(hint in text for hint in _PROJECTED_HINTS):
        return 1.0, []
    geographic = [item for item in datasets if bool(getattr(item, "is_geographic", False))]
    if not geographic:
        return 1.0, []
    path = str(getattr(geographic[0], "path", "") or "输入数据")
    return 0.5, [f"{path} 是地理坐标系（度），本配方要求投影坐标系，先投影再算"]


# ---------------------------------------------------------------- 主入口


def _match_reason(recipe: Recipe, tokens: list[str]) -> str:
    """``why`` 的前半句：命中了哪些触发词（没有就退回名称/描述）。"""
    triggers: list[str] = []
    for token in tokens:
        for trigger in recipe.triggers or ():
            low = str(trigger).lower()
            if low and (token in low or low in token) and low not in triggers:
                triggers.append(low)
    if triggers:
        return "命中「" + "、".join(triggers[:2]) + "」"
    for token in tokens:
        if token and (token in recipe.id.lower() or token in recipe.name.lower()):
            return f"名称匹配「{token}」"
    return "描述匹配"


def _expected(bound: dict[str, Any]) -> str:
    """预计产物：绑到的产出参数值；没有就留空（卡片上不印箭头）。"""
    for name, value in bound.items():
        if _is_output_param(str(name).lower()) and value:
            return str(value)
    return ""


def plan_recipes(
    goal: str,
    contract: Any | None,
    library: Any,
    limit: int = DEFAULT_LIMIT,
) -> list[dict]:
    """按任务目标挑 1~``limit`` 条最值得先试的配方（纯规则，不调 LLM）。

    返回 ``[{recipe_id, title, score, why, params, missing_params, expected}]``，
    按 ``score`` 降序。``score`` = ``Recipe.match_score(query)`` × 前置条件折扣
    （0.5 表示「数据是地理坐标系，本配方要求投影坐标系」）× 缺输入折扣
    （每缺一个输入数据参数 ×0.85）。

    无候选返回 ``[]``：宁可计划卡上不出现这一段，也不硬凑一条不相关的配方。
    """
    if library is None or limit <= 0:
        return []
    tokens = query_tokens(goal)
    if not tokens:
        return []
    query = " ".join(tokens)
    try:
        # 多取一些候选：后端不可用的会被剔除，别让它们占掉 limit 名额
        hits = library.search(query, limit=max(limit * 4, 12))
    except Exception as exc:  # pragma: no cover - 配方库读坏了不能拦住主流程
        logger.warning("recipe search failed: %s", exc)
        return []
    available = runner_backends(getattr(library, "code_runner", None))
    bindings = _Bindings(contract, goal)
    plans: list[dict] = []
    for item in hits or ():
        recipe = library.get(str((item or {}).get("id") or ""))
        if recipe is None:
            continue
        declared = list(recipe.backend or [DEFAULT_BACKEND])
        if available is not None and not (set(declared) & available):
            # 硬前置条件（本机跑不了这个后端）：剔除，不占推荐名额
            logger.debug(
                "recipe %s dropped: 本机缺后端 %s（声明 %s，可用 %s）",
                recipe.id,
                ",".join(declared),
                declared,
                sorted(available),
            )
            continue
        raw = float(recipe.match_score(query))
        if raw <= 0:
            continue
        bound, missing = _bind_params(recipe, bindings)
        discount, notes = _precondition_notes(recipe, [bindings.vector, bindings.raster])
        discount *= MISSING_PARAM_DISCOUNT ** sum(1 for name in missing if _is_input_param(name.lower()))
        why = "；".join(part for part in [_match_reason(recipe, tokens), *notes] if part)
        plans.append(
            {
                "recipe_id": recipe.id,
                "title": recipe.name,
                "score": round(raw * discount, 1),
                "why": why,
                "params": bound,
                "missing_params": missing,
                "expected": _expected(bound),
            }
        )
    plans.sort(key=lambda item: (-item["score"], item["recipe_id"]))
    return plans[:limit]


def high_score_candidates(plans: list[dict]) -> list[str]:
    """从一次规划结果里挑「该用没用」的高分候选（``recipe_miss`` 埋点用）。

    判据见 :data:`MISS_MIN_SCORE` / :data:`MISS_RELATIVE_RATIO`：低分候选只是
    描述里撞了几个词，记成 miss 只会让 ``bench_report`` 的采用率失真。
    """
    if not plans:
        return []
    scores = [float(item.get("score") or 0) for item in plans]
    floor = max(MISS_MIN_SCORE, max(scores) * MISS_RELATIVE_RATIO)
    return [str(item["recipe_id"]) for item, score in zip(plans, scores) if score >= floor]


def step_produces_data(description: str) -> bool:
    """这一步是不是在造新数据（而不是读字段 / 核对坐标系 / 删临时层）。

    只看 description：``execute_code`` 的 args 里没有别的证据。判据见
    :data:`_STEP_ACTION_WORDS` / :data:`_STEP_READONLY_PREFIXES` /
    :data:`_STEP_CREATE_WORDS`。
    """
    text = str(description or "").strip()
    if not text:
        return False
    low = text.lower()
    if not any(word in low for word in _STEP_ACTION_WORDS):
        return False
    if low.startswith(_STEP_READONLY_PREFIXES):
        # 首动词是只读动作：得真的在写东西才算（「核对坐标系并创建 GDB」 vs
        # 「核对投影后的坐标范围」）
        return any(word in low for word in _STEP_CREATE_WORDS)
    return True


def step_matches_recipe(description: str, recipe: Recipe) -> bool:
    """本步 description 是否落在该配方管的事情上（触发词/名称/描述命中）。"""
    tokens = query_tokens(description)
    if not tokens:
        return False
    return recipe.match_score(" ".join(tokens)) >= STEP_MATCH_MIN_SCORE


def _kinds_in(
    text: str,
    evidence_table: tuple[tuple[str, tuple[str, ...]], ...] = _STEP_KIND_EVIDENCE,
) -> set[str]:
    """文本里出现了哪几类**具体产物**证据。"""
    low = str(text or "").lower()
    if not low:
        return set()
    return {
        kind
        for kind, evidence in evidence_table
        if any(word in low for word in evidence)
    }


def step_artifact_kind(description: str) -> str | None:
    """这一步要产出的数据种类（vector / raster / table / map）；判不出返回 None。

    只认具体产物证据（后缀、数据形态名词），不认通用动词（DAIR-498：3 次提示里
    2 次是「创建两个 GDB」「计算 NNI」这种没有产物的步骤）。同时命中两类
    （如「栅格取像元后输出 .shp」）也算判不出：宁可漏，不许猜。
    """
    kinds = _kinds_in(description)
    return kinds.pop() if len(kinds) == 1 else None


def recipe_artifact_kind(recipe: Recipe) -> str | None:
    """配方产出的数据种类（vector / raster / table / map）；判不出返回 None。

    证据优先级：输出参数的描述 → ``validation`` 的产物判据 → 明确的 domain
    （``raster`` / ``cartography``）。任何一步判出两类冲突就按判不出处理。
    """
    output_text: list[str] = []
    for name, param in (recipe.params or {}).items():
        low = str(name).lower()
        if low.startswith("out") or "output" in low:
            output_text.append(low)
            output_text.append(str(param.description or ""))
    kinds = _kinds_in(" ".join(output_text), _RECIPE_KIND_EVIDENCE)
    if len(kinds) == 1:
        return kinds.pop()
    if kinds:
        return None
    for item in recipe.validation or ():
        if isinstance(item, dict):
            kind = _RECIPE_VALIDATION_KIND.get(str(item.get("type") or ""))
            if kind:
                kinds.add(kind)
    if len(kinds) == 1:
        return kinds.pop()
    if kinds:
        return None
    domain = str(recipe.domain or "").lower()
    if domain == "raster":
        return "raster"
    if domain == "cartography":
        return "map"
    return None


def recipe_miss_candidates(
    plans: list[dict],
    description: str,
    library: Any,
) -> list[str]:
    """「该用配方却写了代码」的配方 id：高分候选 ∩ 本步确实该用它。

    与 :func:`high_score_candidates` 的区别：那个只看「本次规划有没有高分候选」，
    于是探查/校验/清理步也被记成 miss；这里再用本步 ``description`` 过三道闸：

    1. 造数据判定（:func:`step_produces_data`）；
    2. **产物类型**（S6-A2）：本步产出的种类与配方产出的种类必须一致；本步判不出
       类型就不提示（DAIR-498 两条误报都栽在这一闸上）；
    3. 与该候选配方自己的匹配分（:func:`step_matches_recipe`）。
    """
    if library is None or not step_produces_data(description):
        return []
    step_kind = step_artifact_kind(description)
    if step_kind is None:
        return []
    kept: list[str] = []
    for recipe_id in high_score_candidates(plans):
        recipe = library.get(recipe_id)
        if recipe is None:
            continue
        if recipe_artifact_kind(recipe) != step_kind:
            continue
        if step_matches_recipe(description, recipe):
            kept.append(recipe_id)
    return kept


__all__ = [
    "DEFAULT_LIMIT",
    "MAX_TOKENS",
    "MISS_MIN_SCORE",
    "MISS_RELATIVE_RATIO",
    "MISSING_PARAM_DISCOUNT",
    "STEP_MATCH_MIN_SCORE",
    "high_score_candidates",
    "plan_recipes",
    "query_tokens",
    "recipe_artifact_kind",
    "recipe_miss_candidates",
    "step_artifact_kind",
    "step_matches_recipe",
    "step_produces_data",
]
