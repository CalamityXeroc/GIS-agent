# -*- coding: utf-8 -*-
"""配方规划器（S5-A）：目标 + 契约 → 1~3 条推荐配方链 + recipe_miss 埋点。

不需要 ArcGIS：规划是纯规则，埋点走 ``_handle_action`` 的假执行器。
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from gis_cli.datacatalog.contract import build_contract
from gis_cli.datacatalog.store import DatasetRecord
from gis_cli.engine.loop import AgentLoop, LoopConfig
from gis_cli.engine.state import Requirement, TaskState
from gis_cli.engine.tool_codec import Action
from gis_cli.engine.tools import EngineContext, build_default_registry
from gis_cli.recipes.planner import (
    MISS_MIN_SCORE,
    high_score_candidates,
    plan_recipes,
    recipe_artifact_kind,
    recipe_miss_candidates,
    step_artifact_kind,
    step_produces_data,
)
from gis_cli.recipes.store import RecipeLibrary
from gis_cli.trace.recorder import RunRecorder
from gis_cli.ui.plan_card import build_plan_card

COUNTY = "input/县界.shp"


class _Runner:
    """规划只看 ``runner.backends``；执行返回成功（埋点测试用）。"""

    def __init__(self, backends: set[str] | None = None) -> None:
        if backends is not None:
            self.backends = backends

    def run(self, code, timeout=None, workspace=None):  # noqa: ARG002 - 与真执行器同签名
        return SimpleNamespace(
            ok=True, stdout="", stderr="", result={}, error=None, display_images=[], duration_ms=1
        )


class _Catalog:
    def __init__(self, records: list[DatasetRecord]) -> None:
        self._records = records

    def list_datasets(self, **_kwargs):
        return list(self._records)

    def counts(self):
        return {"vector": len(self._records)}


class _Verifier:
    def verify(self, state):  # noqa: ARG002 - 只给 finish 用
        return {"pass": True, "summary": "ok"}


def _library(runner: Any = None) -> RecipeLibrary:
    library = RecipeLibrary(code_runner=runner)
    library.load()
    return library


def _records(workspace: Path, *, wkid: int = 4490, crs_name: str = "CGCS2000") -> list[DatasetRecord]:
    return [
        DatasetRecord(
            path=str(workspace / "input" / "县界.shp"),
            kind="vector",
            name="县界",
            wkid=wkid,
            crs_name=crs_name,
            fields=[
                {"name": "code", "type": "String", "length": 12},
                {"name": "NAME", "type": "String", "length": 20},
            ],
        )
    ]


def _contract(tmp_path: Path, **kwargs) -> Any:
    return build_contract(_records(tmp_path, **kwargs), tmp_path, [])


# ------------------------------------------------------------------ 规划


def test_plan_recipes_binds_contract_path_and_target_crs(tmp_path: Path):
    """验收 1：真实目标 → 非空、recipe_id 合理、params 里有契约里的路径。"""
    plans = plan_recipes("把县界投影到 4508 并算面积", _contract(tmp_path), _library())

    assert plans, "「投影到 4508」必须能匹配到投影类配方"
    top = plans[0]
    assert top["recipe_id"] in ("project_to_crs", "define_then_project"), top
    assert top["params"].get("input_path", "").endswith("县界.shp")
    assert top["params"].get("target_srid") == 4508, "目标里点名的 EPSG 必须填进 target_srid"
    assert "output_path" in top["missing_params"], "目标没写产出路径，必须报缺而不是瞎填"
    assert top["why"], "每条推荐都要写清命中理由"
    assert 0 < top["score"] <= 60


def test_plan_recipes_returns_empty_and_card_hides_section(tmp_path: Path):
    """验收 2：无候选 → []；计划卡整段不出现（不印「无推荐」噪声）。"""
    assert plan_recipes("今天心情不错，随便聊聊", _contract(tmp_path), _library()) == []

    card = build_plan_card("今天心情不错，随便聊聊", [], _records(tmp_path), workspace=tmp_path)
    assert card.recipe_lines == []
    assert "推荐配方" not in card.render()
    assert "推荐配方" not in [row["label"] for row in card.to_dict()["rows"]]


def test_plan_recipes_drops_unavailable_backend_with_reason(tmp_path: Path, caplog):
    """验收 3a：后端不可用的配方被剔除，原因写进日志（不占推荐名额）。"""
    library = _library(_Runner(backends={"gdal"}))
    with caplog.at_level(logging.DEBUG, logger="gis_cli.recipes.planner"):
        plans = plan_recipes("把县界投影到 4508 并算面积", _contract(tmp_path), library)

    ids = [plan["recipe_id"] for plan in plans]
    assert "project_raster" not in ids, "project_raster 只声明 arcpy，本机只有 gdal 时必须剔除"
    assert ids, "可用的 project_to_crs（arcpy+gdal）必须还在"
    assert any(
        "project_raster" in record.getMessage() and "gdal" in record.getMessage()
        for record in caplog.records
    ), "剔除原因要能事后查到（哪个配方、缺哪个后端）"


def test_plan_recipes_downweights_geographic_input_with_reason(tmp_path: Path):
    """验收 3b：前置条件（必须先投影）与数据不符 → 降权 + why 写明原因。"""
    geographic = _contract(tmp_path, wkid=4326, crs_name="GCS_WGS_1984")
    plans = plan_recipes(
        "对县界做 500 米缓冲区，融合成一个面，输出 output/缓冲.gdb",
        geographic,
        _library(),
    )
    buffer = next((plan for plan in plans if plan["recipe_id"] == "buffer_dissolve"), None)
    assert buffer is not None, plans
    assert "地理坐标系" in buffer["why"], buffer["why"]
    assert buffer["params"].get("distance") == "500 Meters", "目标里写的距离要按声明类型填"
    assert buffer["expected"].endswith("缓冲.gdb")
    # 同一配方在投影坐标系下不该被降权：分数必须比地理坐标系时高
    projected = plan_recipes(
        "对县界做 500 米缓冲区，融合成一个面，输出 output/缓冲.gdb",
        _contract(tmp_path, wkid=4547, crs_name="CGCS2000_3_Degree_GK_CM_117E"),
        _library(),
    )
    buffer_projected = next(plan for plan in projected if plan["recipe_id"] == "buffer_dissolve")
    assert buffer_projected["score"] > buffer["score"]
    assert "地理坐标系" not in buffer_projected["why"]


def test_high_score_candidates_ignores_weak_matches(tmp_path: Path):
    """验收 4a：只有高分候选才算「该用没用」，弱候选不记。"""
    strong = plan_recipes("把县界投影到 4508 并算面积", _contract(tmp_path), _library())
    candidates = high_score_candidates(strong)
    assert "project_to_crs" in candidates

    # 弱候选：分数全在阈值以下 → 一个都不记
    weak = [
        {"recipe_id": "buffer_dissolve", "score": float(MISS_MIN_SCORE - 1)},
        {"recipe_id": "clip_layer", "score": 3.0},
    ]
    assert high_score_candidates(weak) == []
    assert high_score_candidates([]) == []


# ------------------------------------------------------------------ 计划卡 / 系统提示


def test_plan_card_renders_recipe_chain_after_params(tmp_path: Path):
    plans = [
        {
            "recipe_id": "buffer_dissolve",
            "title": "缓冲区分析并融合",
            "score": 32.0,
            "why": "命中「缓冲区」",
            "params": {"input_path": "input/县界.shp"},
            "missing_params": ["output_path"],
            "expected": "output/缓冲.gdb",
        }
    ]
    card = build_plan_card(
        "对县界做缓冲区",
        [],
        _records(tmp_path),
        workspace=tmp_path,
        recipe_plans=plans,
    )

    rows = card.rows()
    labels = [label for label, _ in rows]
    assert "推荐配方" in labels
    assert labels.index("推荐配方") > labels.index("怎么验")
    assert labels.index("推荐配方") < labels.index("合规")
    line = dict(rows)["推荐配方"]
    assert line.startswith("r1 用 buffer_dissolve")
    assert "命中「缓冲区」" in line
    assert "params: input_path" in line
    assert "缺 output_path" in line
    assert "预计产物 output/缓冲.gdb" in line
    assert card.to_dict()["recipes"] == card.recipe_lines


def _make_loop(tmp_path: Path, goal: str, *, library: RecipeLibrary) -> AgentLoop:
    runner = _Runner()
    loop = AgentLoop(
        workspace=tmp_path,
        llm_client=object(),  # 直接调 _handle_action / _system_prompt，用不到模型
        registry=build_default_registry(),
        context=EngineContext(workspace=tmp_path, code_runner=runner),
        code_runner=runner,
        catalog=_Catalog(_records(tmp_path)),
        recipes=library,
        verifier=_Verifier(),
        recorder=RunRecorder("run_recipe_miss", tmp_path / ".gis_agent" / "traces"),
        # 本文件测的是**事后**埋点（recipe_miss / post 提示），执行前预检会先把
        # 第一次提交拦下来（S6-A2），所以显式关掉；预检路径见 test_recipe_preflight.py。
        config=LoopConfig(max_turns=3, recipe_preflight=False),
        auto_extract_requirements=False,
    )
    loop.state = TaskState(run_id="run_recipe_miss", goal=goal, workspace=str(tmp_path))
    loop.context.state = loop.state
    return loop


def _exec(loop: AgentLoop, description: str = "手写投影：把县界投影到 4508，输出 output/县界4508.gdb/county") -> None:
    observation, _ = loop._handle_action(
        Action(kind="tool", tool="execute_code", args={"code": "print('ok')", "description": description})
    )
    assert observation.ok


def _trace(tmp_path: Path) -> list[dict]:
    path = tmp_path / ".gis_agent" / "traces" / "run_recipe_miss.jsonl"
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def test_recipe_miss_only_recorded_for_high_score_candidates(tmp_path: Path):
    """验收 4b：execute_code 成功且有高分候选 → 记一条；无候选 → 不记。"""
    loop = _make_loop(tmp_path, "把县界投影到 4508 并算面积", library=_library())
    _exec(loop)
    misses = [event for event in _trace(tmp_path) if event["event"] == "recipe_miss"]
    assert len(misses) == 1
    payload = misses[0]["payload"]
    assert "project_to_crs" in payload["candidates"]
    assert payload["description"].startswith("手写投影")

    quiet = _make_loop(tmp_path, "今天心情不错，随便聊聊", library=_library())
    quiet.recorder = RunRecorder("run_quiet", tmp_path / "traces_quiet")
    _exec(quiet)
    quiet_trace = (tmp_path / "traces_quiet" / "run_quiet.jsonl").read_text(encoding="utf-8")
    assert '"recipe_miss"' not in quiet_trace


#: DAIR-486 那 12 条 ``recipe_miss`` 的 description（逐条抄自 trace）：
#: DAIR-486 那 3 条真 run 的目标（逐字抄自 trace 的 ``run_start.goal``）。
GOAL_PROJECTION = (
    "完成以下两步，不要做其他事（所有产出必须放在 workspace/output/ 下）：\n"
    "1. 确认 county.shp 的坐标系为 WGS_1984 地理坐标系（EPSG:4326）；若不是则先定义。\n"
    "   将结果写入 workspace/output/temp_data.gdb 中的 county_wgs84。\n"
    "2. 将其真实投影（Project，不是 DefineProjection 贴标签）到 CGCS2000 6 度带高斯-克吕格\n"
    "   CM 111E（EPSG:4508），结果写入 workspace/output/result_data.gdb 中的 county。\n"
    "完成后简要说明你的方法论。\n"
)
GOAL_TOPOLOGY = (
    "完成拓扑检查与修复，不要做其他事（所有产出必须放在 workspace/output/ 下）：\n"
    "1. 将 county.shp 真实投影到 CGCS2000 6 度带高斯-克吕格 CM 111E（EPSG:4508），\n"
    "   结果写入 workspace/output/result_data.gdb/county。\n"
    "2. 对该 county 做拓扑检查，找出重叠/重复的面要素。注意：应聚焦“同一关键字段\n"
    "   （code）下的重复记录”，从每组重复中保留面积最大的一个、其余删除；\n"
    "   不要做全局传递性合并（A 与 B 重叠、B 与 C 重叠就把 A/C 也连成一组），那会误删大量\n"
    "   正常要素。结果写入 workspace/output/result_data.gdb/county_1。\n"
    "3. 必须完整保留原始属性字段（至少 name、code），不允许只留几何。\n"
    "完成后说明你用了什么判定方法、删除了几个要素。\n"
)
GOAL_AGGREGATE_HOTSPOT = (
    "完成以下操作，不要做其他事（所有产出必须放在 workspace/output/ 下）：\n"
    "1. population.CSV 只提供区县中心点经纬度（CenterLon/CenterLat）和 2011-2020 逐年人口，没有公共键。\n"
    "   先将 CSV 转点（WGS84）并投影到 EPSG:4508，与 county 空间连接，得到\n"
    "   workspace/output/result_data.gdb/county_pop（EPSG:4508，385 要素，含 Y2011..Y2020）。\n"
    "   建议直接调用配方：run_recipe recipe_id=csv_points_spatial_join。\n"
    "2. 把 city 面要素投影到 EPSG:4508（run_recipe recipe_id=project_to_crs，target_srid=4508），\n"
    "   输出 workspace/output/result_data.gdb/city_4508。\n"
    "3. 按空间位置把 county_pop 的 Y2011/Y2012/Y2013/Y2020 汇总（SUM）到每个地级市，\n"
    "   结果回写到 city 面要素：workspace/output/result_data.gdb/city_pop\n"
    "   （49 个地市，字段形如 SUM_Y2011..，同时生成 SRC_COUNT）。\n"
    "4. 基于 city_pop，分别对 2011、2012、2013 年人口做热点分析（Getis-Ord Gi*），\n"
    "   识别高值集聚（热点）与低值集聚（冷点）区域，输出三个要素类。\n"
)

#: DAIR-486 的 4 条真 miss（逐字抄自 trace）。S6-A2 加了「产物类型」闸之后，
#: 这 4 条 description 都判不出产物类型（没有 ``.shp`` / ``.gdb/名称`` / 要素类 / 栅格
#: 这类**具体产物**证据），按「宁可漏、不许猜」不再提示——这是 DAIR-505 的**有意变更**，
#: 不是回归；用下面 ``DAIR505_TYPED_MISSES`` 钉住「有产物类型时真 miss 仍保留」。
DAIR486_UNTYPED_MISSES = (
    (GOAL_PROJECTION, "核对坐标系并创建两个 GDB，写入 county_wgs84", "define_then_project"),
    (GOAL_PROJECTION, "Project 到 EPSG:4508 并核对坐标范围", "project_to_crs"),
    (GOAL_TOPOLOGY, "创建GDB并投影到4508", "project_to_crs"),
    (GOAL_TOPOLOGY, "按code去重保留最大面积，输出county_1", "topology_repair_keep_attrs"),
)

#: 同上 4 条真 miss 改写成带产物类型（``.gdb/名称`` 是 project_to_crs 自己声明的
#: 规范输出形式）——类型闸不能把真 miss 一起枪掉。
DAIR505_TYPED_MISSES = (
    (GOAL_PROJECTION, "核对坐标系并创建两个 GDB，写入 temp_data.gdb/county_wgs84", "define_then_project"),
    (GOAL_PROJECTION, "Project 到 EPSG:4508，输出 output/result_data.gdb/county", "project_to_crs"),
    (GOAL_TOPOLOGY, "创建GDB并投影到4508，写入 result_data.gdb/county", "project_to_crs"),
    (GOAL_TOPOLOGY, "按code去重保留最大面积，输出 output/result_data.gdb/county_1", "topology_repair_keep_attrs"),
)

#: DAIR-498 实测的两条**误报**（S6 出口 3 次提示里 2 次）：产物类型判不出来，
#: 所以既不能出 hint、也不能记 ``recipe_miss``。
DAIR498_FALSE_ALARMS = (
    (GOAL_PROJECTION, "创建 temp_data.gdb 与 result_data.gdb，确认源坐标系"),
    (
        "本工作区有野生动物点位 input/animal_points.shp 与 landcover_clip.tif。"
        "请判断长颈鹿分布是聚集、离散还是随机（平均最近邻）。",
        "用消息解析+独立公式双校核计算NNI",
    ),
)

#: 同上的 8 条误报（探查 / 校验 / 清理 / 建空库——配方不做这些）。
DAIR486_FALSE_ALARMS = (
    (GOAL_TOPOLOGY, "检查 code 重复情况"),
    (GOAL_TOPOLOGY, "校验残余重复与重叠"),
    (GOAL_TOPOLOGY, "验证被删要素确与保留要素重叠"),
    (GOAL_TOPOLOGY, "清理临时层并最终核对"),
    (GOAL_AGGREGATE_HOTSPOT, "创建结果GDB并检查字段"),
    (GOAL_AGGREGATE_HOTSPOT, "检查county_pop字段类型与坐标系"),
    (GOAL_AGGREGATE_HOTSPOT, "核查人口守恒与未匹配区县"),
    (GOAL_AGGREGATE_HOTSPOT, "清理中间件并核对成果"),
)

#: DAIR-504：S6 出口实测（``am_task1a_projection``）里「核验投影结果…」被记成 miss——
#: ``_STEP_READONLY_PREFIXES`` 缺「核验」。``(description, 是否应记 miss)``：
#: 第 3 条 DAIR-504 当时按「建库 + 确认坐标系」维持记 miss；S6-A2 的产物类型闸上线后
#: （DAIR-505 明确要求这条不再提示）改判**不记**：建两个空 GDB 不产出数据。
DAIR504_READONLY_VERB_CASES = (
    ("核验投影结果单位为米、坐标与原始度坐标不同、要素数一致", False),
    ("校验trend分布/字段/投影", False),
    ("创建 temp_data.gdb 与 result_data.gdb，确认源坐标系", False),
)


@pytest.mark.parametrize("goal, description, expected", DAIR505_TYPED_MISSES)
def test_recipe_miss_gate_keeps_typed_true_misses(tmp_path: Path, goal: str, description: str, expected: str):
    """S6-A2：带产物类型的真 miss 过滤后必须还在（类型闸不能连真的也枪掉）。"""
    library = _library()
    plans = plan_recipes(goal, _contract(tmp_path), library)
    assert high_score_candidates(plans), f"前提：{goal} 应有高分候选"
    kept = recipe_miss_candidates(plans, description, library)
    assert expected in kept, f"真 miss 被过滤掉了：{description} -> {kept}"


@pytest.mark.parametrize("goal, description, _expected", DAIR486_UNTYPED_MISSES)
def test_recipe_miss_gate_drops_untyped_steps(tmp_path: Path, goal: str, description: str, _expected: str):
    """S6-A2 有意变更：判不出产物类型的步骤不提示（DAIR-505「宁可漏、不许猜」）。

    这 4 条是 DAIR-486 时代按「配方确实该管这一步」记下的真 miss，但 description 里
    没有任何具体产物证据。事后提示实测 0/3 采纳（DAIR-498），分母里塞这种提示只会
    拉低采纳率而不产生行动，所以类型闸一律不提示。
    """
    library = _library()
    plans = plan_recipes(goal, _contract(tmp_path), library)
    assert high_score_candidates(plans), f"前提：{goal} 应有高分候选"
    assert step_artifact_kind(description) is None, "前提：这几条判不出产物类型"
    assert recipe_miss_candidates(plans, description, library) == []


@pytest.mark.parametrize("goal, description", DAIR498_FALSE_ALARMS)
def test_recipe_miss_gate_drops_dair498_false_alarms(tmp_path: Path, goal: str, description: str):
    """DAIR-505 验收 3：S6 出口的两条误报不再出 hint、不再记 recipe_miss。"""
    library = _library()
    plans = plan_recipes(goal, _contract(tmp_path), library)
    assert recipe_miss_candidates(plans, description, library) == []
    assert step_artifact_kind(description) is None


@pytest.mark.parametrize("goal, description", DAIR486_FALSE_ALARMS)
def test_recipe_miss_gate_drops_inspection_steps(tmp_path: Path, goal: str, description: str):
    """验收 2 + 3（后半）：探查/校验/清理步不记 miss（DAIR-486 的 8 条误报）。"""
    library = _library()
    plans = plan_recipes(goal, _contract(tmp_path), library)
    # 前提：只看规划分的话这几条都会被记成 miss（否则这个用例证明不了闸门有效）
    assert high_score_candidates(plans), f"前提：{goal} 应有高分候选"
    assert recipe_miss_candidates(plans, description, library) == []


@pytest.mark.parametrize("description, records_miss", DAIR504_READONLY_VERB_CASES)
def test_recipe_miss_gate_readonly_verbs(tmp_path: Path, description: str, records_miss: bool):
    """DAIR-504 验收 1：核验/校验步不记 miss；「建库 + 确认坐标系」也改判不记（S6-A2）。"""
    library = _library()
    plans = plan_recipes(GOAL_PROJECTION, _contract(tmp_path), library)
    assert high_score_candidates(plans), "前提：该目标应有高分候选"
    kept = recipe_miss_candidates(plans, description, library)
    if records_miss:
        assert "define_then_project" in kept, f"边界步应维持现状（记 miss）：{description} -> {kept}"
    else:
        assert kept == [], f"核验/校验步不该记 miss：{description} -> {kept}"


def test_step_artifact_kind_only_accepts_concrete_products():
    """产物类型闸（S6-A2）：只认具体产物，不认通用动词；判不出/判出两类都不提示。"""
    assert step_artifact_kind("输出 output/县界4508.gdb/county") == "vector"
    assert step_artifact_kind("结果写入 output/result.shp") == "vector"
    assert step_artifact_kind("CSV转点、投影4508、空间连接") == "vector"
    assert step_artifact_kind("栅格计算密度分摊，输出 output/density.tif") == "raster"
    assert step_artifact_kind("导出中心点表 output/centers.csv") == "table"
    assert step_artifact_kind("出图：输出 output/密度图.jpg") == "map"
    # 容器 / 通用动词 / 同时两类 → 判不出
    assert step_artifact_kind("创建 temp_data.gdb 与 result_data.gdb") is None
    assert step_artifact_kind("计算 NNI") is None
    assert step_artifact_kind("把栅格取像元值后写出 output/points.shp") is None
    assert step_artifact_kind("") is None


def test_recipe_artifact_kind_from_output_param_and_validation():
    """配方侧同样只认产物：输出参数描述优先，其次 validation 判据，再次 domain。"""
    library = _library()
    assert recipe_artifact_kind(library.get("project_to_crs")) == "vector"
    assert recipe_artifact_kind(library.get("raster_calculator")) == "raster"
    assert recipe_artifact_kind(library.get("category_map")) == "map"
    # 输出参数描述为空 → 靠 validation 的 vector_exists
    assert recipe_artifact_kind(library.get("spatial_join_summary")) == "vector"
    # 输出参数写着「输出表」→ 表（即使 domain 是 raster）
    assert recipe_artifact_kind(library.get("zonal_statistics")) == "table"


def test_step_produces_data_distinguishes_inspection_from_action():
    """首动词 / 动作词两道闸各自生效（不依赖配方库）。"""
    assert step_produces_data("按 code 去重保留最大面积")
    assert step_produces_data("Project 到 EPSG:4508 并核对坐标范围"), "动作在前，后面附带核对也算"
    assert step_produces_data("核对坐标系并创建两个 GDB，写入 county_wgs84"), "只读开头但真在写数据"
    assert not step_produces_data("检查字段类型与坐标系")
    assert not step_produces_data("核对投影后的坐标范围"), "只读开头且不写东西：不记"
    assert not step_produces_data("清理临时层并最终核对")
    assert not step_produces_data(
        "核验投影结果单位为米、坐标与原始度坐标不同、要素数一致"
    ), "DAIR-504：核验 = 只读"
    assert not step_produces_data("检验CSV点与county空间关系"), "DAIR-504：检验 = 只读"
    assert step_produces_data(
        "核验后重新投影并输出 output/县界4508.gdb"
    ), "只读开头但另有产出词：照记"
    assert not step_produces_data(""), "空描述判不了，宁可不记"


def test_recipe_miss_gate_ignores_inspection_steps_in_loop(tmp_path: Path):
    """验收 2（埋点侧）：探查步不记，配方形状的步骤照记。"""
    loop = _make_loop(tmp_path, "把县界投影到 4508 并算面积", library=_library())
    _exec(loop, "检查字段类型与坐标系")
    _exec(loop, "把县界投影到 4508，输出 output/县界4508.gdb/county")
    misses = [event for event in _trace(tmp_path) if event["event"] == "recipe_miss"]
    assert len(misses) == 1, "只有投影那一步该记 miss"
    assert misses[0]["payload"]["description"].startswith("把县界投影")
    assert "project_to_crs" in misses[0]["payload"]["candidates"]


def test_system_prompt_carries_recipe_chain_and_rule(tmp_path: Path):
    """推荐链必须进模型上下文（只加一句话而链子只给用户看 = 那句话落空）。

    S6-A：那段不能是口号，得是带分支和次数上限的判断链（DAIR-494）。
    """
    loop = _make_loop(tmp_path, "把县界投影到 4508 并算面积", library=_library())
    prompt = loop._system_prompt()

    assert "配方执行失败 2 次以内不许改用 execute_code" not in prompt
    assert "配方不是硬性前置" in prompt
    assert "常规矢量/栅格/表格计算直接用 execute_code" in prompt
    assert "确需自写代码时，说明为什么配方不适用" not in prompt
    assert "## 推荐配方链" in prompt
    assert "r1 用 project_to_crs" in prompt


def test_requirements_do_not_break_planner(tmp_path: Path):
    """需求清单（含 checks）不影响规划：契约只取数据集与声明。"""
    loop = _make_loop(tmp_path, "把县界投影到 4508 并算面积", library=_library())
    loop.state.requirements.append(
        Requirement(id="r1", text="投影到 EPSG:4508", acceptance="坐标是米级")
    )
    plans = loop._recipe_plan(loop.state.goal)
    assert plans and plans[0]["recipe_id"] in ("project_to_crs", "define_then_project")
