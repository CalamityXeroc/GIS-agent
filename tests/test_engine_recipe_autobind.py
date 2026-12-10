# -*- coding: utf-8 -*-
"""run_recipe 参数自动绑定（S5-B）：唯一定位才填 + 失败给替代配方。

不需要 ArcGIS：配方库与执行器都是假的，绑定只读契约（catalog 记录 + 需求声明）。
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from gis_cli.datacatalog.store import DatasetRecord
from gis_cli.engine.loop import AgentLoop, LoopConfig
from gis_cli.engine.state import Observation, TaskState
from gis_cli.engine.tool_codec import Action
from gis_cli.engine.tools import EngineContext, build_default_registry
from gis_cli.recipes.schema import Recipe, RecipeParam
from gis_cli.trace.recorder import RunRecorder

GOAL = "裁剪县界后做 500 米缓冲区并融合，输出 output/缓冲.gdb"


class _Catalog:
    def __init__(self, records: list[DatasetRecord]) -> None:
        self._records = records

    def list_datasets(self, **_kwargs) -> list[DatasetRecord]:
        return list(self._records)


class _Library:
    """假配方库：记下 ``run()`` 收到的 params；``search/get`` 供 plan_recipes 用。"""

    def __init__(self, recipes: list[Recipe], *, ok: bool = True, hint: str = "") -> None:
        self.recipes = {recipe.id: recipe for recipe in recipes}
        self.ok = ok
        self.hint = hint
        self.calls: list[dict[str, Any]] = []
        #: ``plan_recipes`` 会问执行器声明了哪些后端；None = 不知道就不过滤。
        self.code_runner = None

    def get(self, recipe_id: str) -> Recipe | None:
        return self.recipes.get(recipe_id)

    def search(self, query: str = "", limit: int = 8) -> list[dict[str, Any]]:  # noqa: ARG002
        return [recipe.to_dict() for recipe in self.recipes.values()][:limit]

    def run(self, recipe_id: str, params: dict[str, Any], ctx: Any, *, timeout=None) -> Observation:
        self.calls.append({"recipe_id": recipe_id, "params": dict(params), "timeout": timeout})
        if self.ok:
            return Observation(ok=True, summary=f"配方 {recipe_id} 执行成功", data={"result": {}})
        return Observation(
            ok=False,
            summary=f"配方 {recipe_id} 执行失败: 断言未通过",
            data={"stdout": ""},
            error={"type": "AssertionFailed"},
            hint=self.hint,
        )


def _record(tmp_path: Path, rel: str, *, kind: str = "vector", wkid: int | None = 4547) -> DatasetRecord:
    return DatasetRecord(
        path=str(tmp_path / rel),
        kind=kind,
        name=Path(rel).stem,
        wkid=wkid,
        crs_name="CGCS2000_3_Degree_GK_CM_117E",
        fields=[{"name": "code", "type": "String", "length": 12}],
    )


def _recipe(recipe_id: str, **params: Any) -> Recipe:
    return Recipe(
        id=recipe_id,
        name=recipe_id,
        domain="vector",
        triggers=["缓冲区", "裁剪", "融合"],
        params={
            name: RecipeParam(
                name,
                type=str(spec.get("type", "string")),
                required=bool(spec.get("required", False)),
            )
            for name, spec in params.items()
        },
    )


def _buffer_recipe() -> Recipe:
    return _recipe(
        "buffer_dissolve",
        input_path={"required": True},
        output_path={"required": True},
        distance={"required": True},
    )


def _ctx(
    tmp_path: Path,
    library: _Library,
    records: list[DatasetRecord],
    *,
    autobind: bool = True,
) -> EngineContext:
    return EngineContext(
        workspace=tmp_path,
        catalog=_Catalog(records),
        recipes=library,
        state=TaskState(run_id="run_autobind", goal=GOAL, workspace=str(tmp_path)),
        recipe_autobind=autobind,
    )


def _run_recipe(ctx: EngineContext, params: dict[str, Any], recipe_id: str = "buffer_dissolve") -> Observation:
    tool = build_default_registry().get("run_recipe")
    assert tool is not None
    return tool.handler({"recipe_id": recipe_id, "params": params}, ctx)


# ---------------------------------------------------------------- 自动绑定


def test_autobind_fills_unique_path_from_contract(tmp_path: Path):
    """验收 1：契约里唯一路径 → 自动绑定，bound_params 含该键、配方也真收到它。"""
    library = _Library([_buffer_recipe()])
    ctx = _ctx(tmp_path, library, [_record(tmp_path, "input/县界.shp")])

    observation = _run_recipe(ctx, {"distance": "500 Meters"})

    assert observation.ok
    assert observation.data["bound_params"] == ["input_path"]
    assert observation.data["ambiguous"] == {}
    assert library.calls[0]["params"] == {
        "distance": "500 Meters",
        "input_path": "input/县界.shp",
    }, "自动绑定的值必须真的传给配方，而不只是写在返回体里"
    assert "output_path" not in library.calls[0]["params"], "产出路径不能拿输入数据去填"


def test_autobind_skips_param_with_two_candidates(tmp_path: Path):
    """验收 2：同一参数两个候选 → **不绑定**，进 ambiguous 且调用照常执行。"""
    library = _Library([_buffer_recipe()])
    ctx = _ctx(
        tmp_path,
        library,
        [_record(tmp_path, "input/县界.shp"), _record(tmp_path, "input/乡镇.shp")],
    )

    observation = _run_recipe(ctx, {"distance": "500 Meters"})

    assert observation.ok, "有歧义只是不填参数，不许让调用失败"
    assert observation.data["bound_params"] == []
    assert list(observation.data["ambiguous"]) == ["input_path"]
    assert len(observation.data["ambiguous"]["input_path"]) == 2
    assert "input_path" not in library.calls[0]["params"]
    assert "显式指定" in observation.hint, "歧义要提示模型自己给参数"


def test_autobind_disabled_keeps_params_untouched(tmp_path: Path):
    """验收 3：recipe_autobind=False → bound_params 为空，run() 收到的 params 与传入一致。"""
    library = _Library([_buffer_recipe()])
    ctx = _ctx(
        tmp_path,
        library,
        [_record(tmp_path, "input/县界.shp")],
        autobind=False,
    )
    params = {"distance": "500 Meters"}

    observation = _run_recipe(ctx, params)

    assert observation.data["bound_params"] == []
    assert observation.data["ambiguous"] == {}
    assert library.calls[0]["params"] == params, "关掉开关后必须逐键一致，不许偷偷补参数"


# ---------------------------------------------------------------- 替代配方


def test_failure_keeps_ok_and_lists_two_alternatives(tmp_path: Path):
    """验收 4：配方失败 → ok 不变，hint 追加 2 条替代配方（不含失败的那条）。"""
    library = _Library(
        [
            _buffer_recipe(),
            _recipe("clip_layer", input_path={"required": True}),
            _recipe("dissolve_with_stats", input_path={"required": True}),
            _recipe("erase_layer", input_path={"required": True}),
        ],
        ok=False,
        hint="请检查配方断言失败项。",
    )
    ctx = _ctx(tmp_path, library, [_record(tmp_path, "input/县界.shp")])

    observation = _run_recipe(ctx, {"distance": "500 Meters"})

    assert observation.ok is False, "替代配方只进 hint，不许改 ok"
    assert observation.error == {"type": "AssertionFailed"}
    alternatives = [line for line in observation.hint.splitlines() if line.startswith("- ")]
    assert len(alternatives) == 2, observation.hint
    assert "buffer_dissolve" not in " ".join(alternatives), "刚失败的那条不能当替代"
    assert "clip_layer" in observation.hint
    assert "dissolve_with_stats" in observation.hint
    assert "erase_layer" not in observation.hint, "只给最接近的 2 条，不硬凑"
    assert "请检查配方断言失败项。" in observation.hint, "原有 hint 不能被覆盖"


def test_autobind_crs_only_when_unique_and_never_overrides_input(tmp_path: Path):
    """第 5 条：CRS 唯一定位才填（按声明类型转 int）；显式传入的参数一律不覆盖。"""
    recipe = _recipe(
        "project_to_crs",
        input_path={"required": True},
        target_srid={"required": True, "type": "integer"},
    )
    records = [_record(tmp_path, "input/县界.shp", wkid=4547)]
    library = _Library([recipe])

    unique = _run_recipe(_ctx(tmp_path, library, records), {}, recipe_id="project_to_crs")
    assert unique.data["bound_params"] == ["input_path", "target_srid"]
    assert library.calls[0]["params"]["target_srid"] == 4547, "integer 参数要转成 int 再传"

    # 两个不同坐标系 → 目标坐标系有歧义，不填
    two_crs = [_record(tmp_path, "input/县界.shp", wkid=4547), _record(tmp_path, "input/乡镇.shp", wkid=4490)]
    ambiguous = _run_recipe(_ctx(tmp_path, library, two_crs), {}, recipe_id="project_to_crs")
    assert ambiguous.data["ambiguous"]["target_srid"] == ["4490", "4547"]

    # 调用方显式给的参数不覆盖（哪怕契约里有唯一候选）
    explicit = _run_recipe(
        _ctx(tmp_path, library, records),
        {"input_path": "input/我自己指定.shp", "target_srid": 4527},
        recipe_id="project_to_crs",
    )
    assert explicit.data["bound_params"] == []
    assert library.calls[-1]["params"] == {"input_path": "input/我自己指定.shp", "target_srid": 4527}


# ---------------------------------------------------------------- trace 可观测性


class _Verifier:
    def verify(self, state):  # noqa: ARG002 - 只给 finish 用
        return {"pass": True, "summary": "ok"}


def _trace_loop(
    tmp_path: Path,
    library: _Library,
    *,
    autobind: bool,
    ctx: EngineContext | None = None,
) -> AgentLoop:
    """走真 ``_handle_action`` 的循环：只有这样才能看到 trace 里到底写了什么。"""
    if ctx is None:
        ctx = _ctx(tmp_path, library, [_record(tmp_path, "input/县界.shp")], autobind=autobind)
    loop = AgentLoop(
        workspace=tmp_path,
        llm_client=object(),  # 只调 _handle_action，用不到模型
        registry=build_default_registry(),
        context=ctx,
        catalog=ctx.catalog,
        recipes=library,
        verifier=_Verifier(),
        recorder=RunRecorder("run_bind_trace", tmp_path / ".gis_agent" / "traces"),
        config=LoopConfig(max_turns=3),
        auto_extract_requirements=False,
    )
    loop.state = TaskState(run_id="run_bind_trace", goal=GOAL, workspace=str(tmp_path))
    ctx.state = loop.state
    return loop


def _tool_result_payload(tmp_path: Path) -> dict[str, Any]:
    path = tmp_path / ".gis_agent" / "traces" / "run_bind_trace.jsonl"
    events = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    results = [event for event in events if event["event"] == "tool_result"]
    assert len(results) == 1, results
    return results[0]["payload"]


def test_trace_tool_result_carries_bound_params(tmp_path: Path):
    """验收 1：run_recipe 的自动绑定结果必须进 trace（否则基准侧只能去翻 messages.json）。"""
    library = _Library([_buffer_recipe()])
    loop = _trace_loop(tmp_path, library, autobind=True)

    observation, _ = loop._handle_action(
        Action(
            kind="tool",
            tool="run_recipe",
            args={"recipe_id": "buffer_dissolve", "params": {"distance": "500 Meters"}},
        )
    )

    assert observation.ok
    payload = _tool_result_payload(tmp_path)
    assert payload["tool"] == "run_recipe"
    assert payload["bound_params"] == ["input_path"]
    assert payload["ambiguous"] == {}


def test_trace_tool_result_carries_ambiguous(tmp_path: Path):
    """验收 1（歧义侧）：没敢绑的参数也得进 trace，否则「绑定命中率」少了分母。"""
    library = _Library([_buffer_recipe()])
    ctx = _ctx(
        tmp_path,
        library,
        [_record(tmp_path, "input/县界.shp"), _record(tmp_path, "input/乡镇.shp")],
    )
    loop = _trace_loop(tmp_path, library, autobind=True, ctx=ctx)

    loop._handle_action(
        Action(
            kind="tool",
            tool="run_recipe",
            args={"recipe_id": "buffer_dissolve", "params": {"distance": "500 Meters"}},
        )
    )

    payload = _tool_result_payload(tmp_path)
    assert payload["bound_params"] == []
    assert len(payload["ambiguous"]["input_path"]) == 2


def test_trace_tool_result_autobind_off_is_empty(tmp_path: Path):
    """验收 1（后半）：``recipe_autobind=False`` 时两个字段都在、但都是空值。"""
    library = _Library([_buffer_recipe()])
    loop = _trace_loop(tmp_path, library, autobind=False)

    observation, _ = loop._handle_action(
        Action(
            kind="tool",
            tool="run_recipe",
            args={"recipe_id": "buffer_dissolve", "params": {"distance": "500 Meters"}},
        )
    )

    assert observation.ok
    payload = _tool_result_payload(tmp_path)
    assert payload["bound_params"] == []
    assert payload["ambiguous"] == {}
    assert library.calls[0]["params"] == {"distance": "500 Meters"}, "关掉开关不许偷偷补参数"
