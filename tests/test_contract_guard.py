# -*- coding: utf-8 -*-
"""参数契约写前守卫（DAIR-443）：5 条规则 × 负例被拦 / 正例放行。

范式照 ``tests/test_recipe_fake_gdb_guard.py``：每条规则都成对写——负例断言
``ok is False`` / ``error["type"] == "ContractViolation"`` / ``error["rule"]``
对得上，并且 **``code_runner.run`` 一次都没被调用**（证明是「写之前」拦的）；
正例断言放行（防误报，与负例同等重要）。

不需要 ArcGIS：契约只读 catalog 元数据 + 静态 AST，代码从不真正执行。
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from gis_cli.datacatalog.store import Catalog, DatasetRecord
from gis_cli.engine.tools import EngineContext, build_default_registry


class _CountingRunner:
    """只数调用次数的 code_runner（负例必须为 0）。"""

    def __init__(self) -> None:
        self.codes: list[str] = []

    def run(self, code, timeout=None, workspace=None):
        self.codes.append(code)
        return SimpleNamespace(
            ok=True, stdout="", stderr="", result=None, error=None,
            display_images=[], duration_ms=1,
        )


# --------------------------------------------------------------- 测试数据

STREET = DatasetRecord(
    path="input/街道边界.shp",
    kind="vector",
    name="街道边界",
    wkid=4490,
    crs_name="CGCS2000",
    fields=[
        {"name": "code", "type": "String", "length": 20},
        {"name": "name", "type": "String", "length": 254},
        {"name": "pop", "type": "Integer", "length": 9, "null_ratio": 0.12},
    ],
)
POP = DatasetRecord(
    path="input/人口.csv",
    kind="table",
    name="人口",
    fields=[
        {"name": "id", "type": "Integer", "length": 9},
        {"name": "id_txt", "type": "String", "length": 12},
    ],
)
LC_2010 = DatasetRecord(
    path="input/lc2010.tif", kind="raster", name="lc2010", wkid=4547,
    raster={"cell_size": 30.0, "band_count": 1},
)
LC_2020 = DatasetRecord(
    path="input/lc2020.tif", kind="raster", name="lc2020", wkid=4547,
    raster={"cell_size": 10.0, "band_count": 1},
)
PROJECTED = DatasetRecord(
    path="input/街道_4547.shp", kind="vector", name="街道_4547",
    wkid=4547, crs_name="CGCS2000_3_Degree_GK_CM_117E",
    fields=[{"name": "code", "type": "String", "length": 20}],
)


def _ctx(tmp_path: Path, records: list[DatasetRecord] | None = None) -> tuple[EngineContext, _CountingRunner]:
    catalog = None
    if records is not None:
        catalog = Catalog(tmp_path / "catalog.db")
        for record in records:
            catalog.upsert(record)
    runner = _CountingRunner()
    ctx = EngineContext(workspace=tmp_path, code_runner=runner, catalog=catalog)
    return ctx, runner


def _run(ctx: EngineContext, code: str):
    return build_default_registry().execute("execute_code", {"code": code}, ctx)


def _assert_blocked(obs, runner: _CountingRunner, rule: str) -> None:
    assert obs.ok is False, obs.summary
    assert obs.error and obs.error["type"] == "ContractViolation"
    assert obs.error["rule"] == rule, obs.error
    assert obs.hint, "违规必须带修复建议"
    assert runner.codes == [], "拦下来就不该再执行代码（不是先跑了再回滚）"


# ------------------------------------------------- 1. geo_area（地理坐标系算面积）


def test_geo_area_on_geographic_crs_is_blocked(tmp_path: Path):
    ctx, runner = _ctx(tmp_path, [STREET])
    code = (
        'import arcpy\n'
        'fc = r"input/街道边界.shp"\n'
        'arcpy.management.CalculateGeometryAttributes(fc, [["面积", "AREA"]], area_unit="SQUARE_METERS")\n'
    )
    obs = _run(ctx, code)
    _assert_blocked(obs, runner, "geo_area")
    assert "4490" in obs.summary and "4547" in obs.hint


def test_geo_area_field_calculator_is_blocked(tmp_path: Path):
    ctx, runner = _ctx(tmp_path, [STREET])
    code = (
        'import arcpy\n'
        'fc = r"input/街道边界.shp"\n'
        'arcpy.management.CalculateField(fc, "面积", "!shape.area!", "PYTHON3")\n'
    )
    _assert_blocked(_run(ctx, code), runner, "geo_area")


def test_geo_area_after_projection_is_allowed(tmp_path: Path):
    ctx, runner = _ctx(tmp_path, [STREET])
    code = (
        'import arcpy\n'
        'fc = r"input/街道边界.shp"\n'
        'out = r"output/街道_4547.shp"\n'
        'arcpy.management.Project(fc, out, arcpy.SpatialReference(4547))\n'
        'arcpy.management.CalculateGeometryAttributes(out, [["面积", "AREA"]])\n'
    )
    obs = _run(ctx, code)
    assert obs.ok is True, obs.summary
    assert runner.codes, "正确代码不该被拦"


def test_geo_area_geodesic_is_allowed(tmp_path: Path):
    ctx, runner = _ctx(tmp_path, [STREET])
    code = (
        'import arcpy\n'
        'fc = r"input/街道边界.shp"\n'
        'arcpy.management.CalculateGeometryAttributes(fc, [["面积", "AREA_GEODESIC"]])\n'
    )
    assert _run(ctx, code).ok is True


def test_geo_area_with_explicit_coordinate_system_is_allowed(tmp_path: Path):
    """``coordinate_system=`` 就是「按这个坐标系算几何」：输入自身是 4490 也算得出平方米。"""
    ctx, runner = _ctx(tmp_path, [STREET])
    code = (
        'import arcpy\n'
        'arcpy.management.CalculateGeometryAttributes(r"input/街道边界.shp", [["面积", "AREA"]],\n'
        '    area_unit="SQUARE_METERS", coordinate_system=arcpy.SpatialReference(4547))\n'
    )
    assert _run(ctx, code).ok is True


def test_geo_area_after_statement_form_projection_is_allowed(tmp_path: Path):
    """``Project(...)`` 单独写一行（不赋值）同样是投影，不能因为写法不同就拦。"""
    ctx, runner = _ctx(tmp_path, [STREET])
    code = (
        'import arcpy\n'
        'fc = r"input/街道边界.shp"\n'
        'arcpy.management.Project(fc, fc, arcpy.SpatialReference(4547))\n'
        'arcpy.management.CalculateGeometryAttributes(fc, [["面积", "AREA"]])\n'
    )
    assert _run(ctx, code).ok is True


def test_geo_area_on_projected_crs_is_allowed(tmp_path: Path):
    ctx, runner = _ctx(tmp_path, [PROJECTED])
    code = (
        'import arcpy\n'
        'fc = r"input/街道_4547.shp"\n'
        'arcpy.management.CalculateGeometryAttributes(fc, [["面积", "AREA"]])\n'
    )
    assert _run(ctx, code).ok is True


# ------------------------------------------------- 2. dbf_width（字段静默截断）


def test_dbf_width_overflow_is_blocked(tmp_path: Path):
    ctx, runner = _ctx(tmp_path, [STREET])
    code = (
        'import arcpy\n'
        'fc = r"input/街道边界.shp"\n'
        'with arcpy.da.UpdateCursor(fc, ["name"]) as cur:\n'
        '    for row in cur:\n'
        '        cur.updateRow(("长" * 300,))\n'
    )
    obs = _run(ctx, code)
    _assert_blocked(obs, runner, "dbf_width")
    assert "254" in obs.summary and "300" in obs.summary


def test_dbf_width_insert_cursor_is_blocked(tmp_path: Path):
    ctx, runner = _ctx(tmp_path, [STREET])
    code = (
        'import arcpy\n'
        'fc = r"input/街道边界.shp"\n'
        'cur = arcpy.da.InsertCursor(fc, ["code"])\n'
        'cur.insertRow(("A" * 300,))\n'
    )
    _assert_blocked(_run(ctx, code), runner, "dbf_width")


def test_dbf_width_truncated_write_is_allowed(tmp_path: Path):
    """截断要按**字节**算：100 个汉字 = 200 字节，在 length=254 内。"""
    ctx, runner = _ctx(tmp_path, [STREET])
    code = (
        'import arcpy\n'
        'fc = r"input/街道边界.shp"\n'
        'with arcpy.da.UpdateCursor(fc, ["name"]) as cur:\n'
        '    for row in cur:\n'
        '        cur.updateRow((("长" * 300)[:100],))\n'
    )
    assert _run(ctx, code).ok is True


def test_dbf_width_cjk_bytes_overflow_is_blocked(tmp_path: Path):
    """CJK 按字符截断不够：250 字 = 500 字节 > 254，arcpy 仍会静默截断。"""
    ctx, runner = _ctx(tmp_path, [STREET])
    code = (
        'import arcpy\n'
        'fc = r"input/街道边界.shp"\n'
        'with arcpy.da.UpdateCursor(fc, ["name"]) as cur:\n'
        '    for row in cur:\n'
        '        cur.updateRow((("长" * 300)[:250],))\n'
    )
    obs = _run(ctx, code)
    _assert_blocked(obs, runner, "dbf_width")
    assert "254" in obs.summary and "500" in obs.summary
    assert "字节" in obs.hint and "500" in obs.hint


def test_dbf_width_cjk_within_bytes_is_allowed(tmp_path: Path):
    """100 个汉字 = 200 字节，不超 254，不能误拦。"""
    ctx, runner = _ctx(tmp_path, [STREET])
    code = (
        'import arcpy\n'
        'fc = r"input/街道边界.shp"\n'
        'with arcpy.da.UpdateCursor(fc, ["name"]) as cur:\n'
        '    for row in cur:\n'
        '        cur.updateRow(("长" * 100,))\n'
    )
    obs = _run(ctx, code)
    assert obs.ok is True, obs.summary
    assert runner.codes, "正确代码不该被拦"


def test_dbf_width_out_of_range_index_does_not_swallow_later_rules(tmp_path: Path):
    """越界常量索引求值不出就放行，不许让 IndexError 吞掉后续规则（DAIR-449）。"""
    ctx, runner = _ctx(tmp_path, [STREET])
    code = (
        'import arcpy, statistics\n'
        'fc = r"input/街道边界.shp"\n'
        'with arcpy.da.UpdateCursor(fc, ["name"]) as cur:\n'
        '    for row in cur:\n'
        '        cur.updateRow(("abc"[10],))\n'
        'vals = [v for (v,) in arcpy.da.SearchCursor(fc, ["pop"])]\n'
        'print(statistics.mean(vals))\n'
    )
    _assert_blocked(_run(ctx, code), runner, "null_stats")


def test_dbf_width_out_of_range_index_is_not_blocked(tmp_path: Path):
    """越界索引本身不是契约违规：求值不出 → 放行（零误报优先）。"""
    ctx, runner = _ctx(tmp_path, [STREET])
    code = (
        'import arcpy\n'
        'fc = r"input/街道边界.shp"\n'
        'with arcpy.da.UpdateCursor(fc, ["name"]) as cur:\n'
        '    for row in cur:\n'
        '        cur.updateRow(("abc"[10],))\n'
    )
    obs = _run(ctx, code)
    assert obs.ok is True, obs.summary
    assert runner.codes, "正确代码不该被拦"


def test_dbf_width_negative_upper_slice_overflow_is_blocked(tmp_path: Path):
    """``("长" * 300)[:-50]`` = 250 字 = 500 字节 > 254：负下界必须能求值。"""
    ctx, runner = _ctx(tmp_path, [STREET])
    code = (
        'import arcpy\n'
        'fc = r"input/街道边界.shp"\n'
        'with arcpy.da.UpdateCursor(fc, ["name"]) as cur:\n'
        '    for row in cur:\n'
        '        cur.updateRow((("长" * 300)[:-50],))\n'
    )
    obs = _run(ctx, code)
    _assert_blocked(obs, runner, "dbf_width")
    assert "254" in obs.summary and "500" in obs.summary


def test_dbf_width_negative_upper_slice_within_bytes_is_allowed(tmp_path: Path):
    """``("长" * 300)[:-200]`` = 100 字 = 200 字节，在 254 内 → 放行。"""
    ctx, runner = _ctx(tmp_path, [STREET])
    code = (
        'import arcpy\n'
        'fc = r"input/街道边界.shp"\n'
        'with arcpy.da.UpdateCursor(fc, ["name"]) as cur:\n'
        '    for row in cur:\n'
        '        cur.updateRow((("长" * 300)[:-200],))\n'
    )
    obs = _run(ctx, code)
    assert obs.ok is True, obs.summary
    assert runner.codes, "正确代码不该被拦"


def test_dbf_width_short_write_is_allowed(tmp_path: Path):
    ctx, runner = _ctx(tmp_path, [STREET])
    code = (
        'import arcpy\n'
        'fc = r"input/街道边界.shp"\n'
        'with arcpy.da.UpdateCursor(fc, ["code"]) as cur:\n'
        '    for row in cur:\n'
        '        cur.updateRow(("A" * 20,))\n'
    )
    assert _run(ctx, code).ok is True


def test_dbf_width_calculate_field_overflow_is_blocked(tmp_path: Path):
    ctx, runner = _ctx(tmp_path, [STREET])
    code = (
        'import arcpy\n'
        'fc = r"input/街道边界.shp"\n'
        'arcpy.management.CalculateField(fc, "name", "\\"" + "长" * 300 + "\\"", "PYTHON3")\n'
    )
    obs = _run(ctx, code)
    _assert_blocked(obs, runner, "dbf_width")
    assert "CalculateField" in obs.summary


def test_dbf_width_calculate_field_within_width_is_allowed(tmp_path: Path):
    ctx, runner = _ctx(tmp_path, [STREET])
    code = (
        'import arcpy\n'
        'fc = r"input/街道边界.shp"\n'
        'arcpy.management.CalculateField(fc, "name", "\\"" + "长" * 100 + "\\"", "PYTHON3")\n'
    )
    assert _run(ctx, code).ok is True


def test_output_dataset_metadata_is_not_a_contract(tmp_path: Path):
    """产物（output/）的旧元数据不当契约：改宽字段 / 换投影都是合法操作。"""
    stale_output = DatasetRecord(
        path="output/成果.shp",
        kind="vector",
        name="成果",
        wkid=4490,
        crs_name="CGCS2000",
        fields=[{"name": "name", "type": "String", "length": 20}],
    )
    ctx, runner = _ctx(tmp_path, [stale_output])
    code = (
        'import arcpy\n'
        'fc = r"output/成果.shp"\n'
        'with arcpy.da.UpdateCursor(fc, ["name"]) as cur:\n'
        '    for row in cur:\n'
        '        cur.updateRow(("A" * 100,))\n'
    )
    assert _run(ctx, code).ok is True

    area = (
        'import arcpy\n'
        'arcpy.management.CalculateGeometryAttributes(r"output/成果.shp", [["面积", "AREA"]])\n'
    )
    assert _run(ctx, area).ok is True


# ------------------------------------------------- 3. null_stats（空值参与统计）


def test_null_stats_without_filter_is_blocked(tmp_path: Path):
    ctx, runner = _ctx(tmp_path, [STREET])
    code = (
        'import arcpy, statistics\n'
        'fc = r"input/街道边界.shp"\n'
        'vals = [v for (v,) in arcpy.da.SearchCursor(fc, ["pop"])]\n'
        'avg = statistics.mean(vals)\n'
    )
    obs = _run(ctx, code)
    _assert_blocked(obs, runner, "null_stats")
    assert "pop" in obs.summary and "None" in obs.hint


def test_null_stats_rebound_to_filtered_comprehension_is_allowed(tmp_path: Path):
    """先取全量、再同名重绑成已过滤的列表：聚合用的是干净数据，不能拦。"""
    ctx, runner = _ctx(tmp_path, [STREET])
    code = (
        'import arcpy, statistics\n'
        'fc = r"input/街道边界.shp"\n'
        'vals = [v for (v,) in arcpy.da.SearchCursor(fc, ["pop"])]\n'
        'vals = [v for v in vals if v is not None]\n'
        'print(statistics.mean(vals))\n'
    )
    assert _run(ctx, code).ok is True


def test_null_stats_rebound_with_filter_call_is_allowed(tmp_path: Path):
    """``vals = list(filter(...))`` 同名重绑后聚合：同样不能拦。"""
    ctx, runner = _ctx(tmp_path, [STREET])
    code = (
        'import arcpy, statistics\n'
        'fc = r"input/街道边界.shp"\n'
        'vals = [v for (v,) in arcpy.da.SearchCursor(fc, ["pop"])]\n'
        'vals = list(filter(lambda x: x is not None, vals))\n'
        'print(statistics.mean(vals))\n'
    )
    assert _run(ctx, code).ok is True


def test_null_stats_inline_is_blocked(tmp_path: Path):
    ctx, runner = _ctx(tmp_path, [STREET])
    code = (
        'import arcpy\n'
        'fc = r"input/街道边界.shp"\n'
        'total = sum(v for (v,) in arcpy.da.SearchCursor(fc, ["pop"]))\n'
    )
    _assert_blocked(_run(ctx, code), runner, "null_stats")


def test_null_stats_with_filter_is_allowed(tmp_path: Path):
    ctx, runner = _ctx(tmp_path, [STREET])
    code = (
        'import arcpy, statistics\n'
        'fc = r"input/街道边界.shp"\n'
        'vals = [v for (v,) in arcpy.da.SearchCursor(fc, ["pop"]) if v is not None]\n'
        'avg = statistics.mean(vals)\n'
    )
    assert _run(ctx, code).ok is True


def test_null_stats_with_truthy_filter_is_allowed(tmp_path: Path):
    """``if v`` 也把 None 滤掉了（虽然同时滤掉 0，但不会再 TypeError）。"""
    ctx, runner = _ctx(tmp_path, [STREET])
    code = (
        'import arcpy, statistics\n'
        'fc = r"input/街道边界.shp"\n'
        'vals = [v for (v,) in arcpy.da.SearchCursor(fc, ["pop"]) if v]\n'
        'avg = statistics.mean(vals)\n'
    )
    assert _run(ctx, code).ok is True


def test_null_stats_on_field_without_nulls_is_allowed(tmp_path: Path):
    ctx, runner = _ctx(tmp_path, [STREET])
    code = (
        'import arcpy, statistics\n'
        'fc = r"input/街道边界.shp"\n'
        'vals = [v for (v,) in arcpy.da.SearchCursor(fc, ["code"])]\n'
        'print(len(vals))\n'
    )
    assert _run(ctx, code).ok is True


# ------------------------------------------------- 4. grid_snap（格网不对齐）


def test_grid_snap_mismatch_is_blocked(tmp_path: Path):
    ctx, runner = _ctx(tmp_path, [LC_2010, LC_2020])
    code = (
        'import arcpy\n'
        'from arcpy.sa import CellStatistics\n'
        'a = r"input/lc2010.tif"\n'
        'b = r"input/lc2020.tif"\n'
        'out = CellStatistics([a, b], "SUM")\n'
        'out.save(r"output/lc_sum.tif")\n'
    )
    obs = _run(ctx, code)
    _assert_blocked(obs, runner, "grid_snap")
    assert "30" in obs.summary and "10" in obs.summary


def test_grid_snap_con_without_snap_is_blocked(tmp_path: Path):
    ctx, runner = _ctx(tmp_path, [LC_2010, LC_2020])
    code = (
        'import arcpy\n'
        'from arcpy.sa import Con\n'
        'out = Con(r"input/lc2010.tif" > 0, r"input/lc2020.tif")\n'
    )
    _assert_blocked(_run(ctx, code), runner, "grid_snap")


def test_grid_snap_with_snapraster_is_allowed(tmp_path: Path):
    ctx, runner = _ctx(tmp_path, [LC_2010, LC_2020])
    code = (
        'import arcpy\n'
        'from arcpy.sa import CellStatistics\n'
        'a = r"input/lc2010.tif"\n'
        'b = r"input/lc2020.tif"\n'
        'arcpy.env.snapRaster = a\n'
        'arcpy.env.cellSize = 30\n'
        'out = CellStatistics([a, b], "SUM")\n'
    )
    assert _run(ctx, code).ok is True


def test_grid_snap_same_cell_size_is_allowed(tmp_path: Path):
    ctx, runner = _ctx(tmp_path, [LC_2010, DatasetRecord(
        path="input/lc2021.tif", kind="raster", name="lc2021",
        raster={"cell_size": 30.0, "band_count": 1},
    )])
    code = (
        'import arcpy\n'
        'from arcpy.sa import CellStatistics\n'
        'out = CellStatistics([r"input/lc2010.tif", r"input/lc2021.tif"], "SUM")\n'
    )
    assert _run(ctx, code).ok is True


# ------------------------------------------------- 5. id_type（ID 类型不一致）


def test_join_id_type_mismatch_is_blocked(tmp_path: Path):
    ctx, runner = _ctx(tmp_path, [STREET, POP])
    code = (
        'import arcpy\n'
        'left = r"input/街道边界.shp"\n'
        'right = r"input/人口.csv"\n'
        'arcpy.management.JoinField(left, "code", right, "id")\n'
    )
    obs = _run(ctx, code)
    _assert_blocked(obs, runner, "id_type")
    assert "code" in obs.summary and "id" in obs.summary


def test_addjoin_id_type_mismatch_is_blocked(tmp_path: Path):
    ctx, runner = _ctx(tmp_path, [STREET, POP])
    code = (
        'import arcpy\n'
        'arcpy.management.AddJoin(r"input/街道边界.shp", "code", r"input/人口.csv", "id")\n'
    )
    _assert_blocked(_run(ctx, code), runner, "id_type")


def test_join_after_key_normalization_is_allowed(tmp_path: Path):
    ctx, runner = _ctx(tmp_path, [STREET, POP])
    code = (
        'import arcpy\n'
        'left = r"input/街道边界.shp"\n'
        'right = r"input/人口.csv"\n'
        'arcpy.management.CalculateField(right, "id_txt", "str(!id!)", "PYTHON3")\n'
        'arcpy.management.JoinField(left, "code", right, "id_txt")\n'
    )
    assert _run(ctx, code).ok is True


def test_join_same_type_is_allowed(tmp_path: Path):
    ctx, runner = _ctx(tmp_path, [STREET, POP])
    code = (
        'import arcpy\n'
        'arcpy.management.JoinField(r"input/街道边界.shp", "code", r"input/人口.csv", "id_txt")\n'
    )
    assert _run(ctx, code).ok is True


# --------------------------------------------------------------- 降级 / 兜底


def test_no_catalog_means_no_contract_and_no_blocking(tmp_path: Path):
    """没有契约 = 保持原行为（首次任务 / catalog 还没扫完）。"""
    ctx, runner = _ctx(tmp_path, None)
    code = (
        'import arcpy\n'
        'fc = r"input/街道边界.shp"\n'
        'arcpy.management.CalculateGeometryAttributes(fc, [["面积", "AREA"]])\n'
    )
    obs = _run(ctx, code)
    assert obs.ok is True, obs.summary
    assert runner.codes, "空契约不许拦代码"


def test_guard_internal_error_lets_code_run(tmp_path: Path, monkeypatch):
    """守卫自己出错必须放行（与 is_fake_gdb 的 OSError 处理同款）。"""
    import gis_cli.datacatalog.contract as contract_module

    def _boom(*args, **kwargs):
        raise RuntimeError("contract exploded")

    monkeypatch.setattr(contract_module, "check_code", _boom)
    ctx, runner = _ctx(tmp_path, [STREET])
    obs = _run(ctx, 'import arcpy\nprint("ok")\n')
    assert obs.ok is True, obs.summary
    assert runner.codes, "守卫异常不许拦正常代码"


def test_half_written_code_is_not_blocked(tmp_path: Path):
    """语法错（还没写完）时不做契约判定：解析不出数据集，文本扫描只会误报。"""
    ctx, runner = _ctx(tmp_path, [STREET])
    obs = _run(ctx, 'import arcpy\narcpy.management.CalculateGeometryAttributes("input/街道边界.shp", [["面积", "AREA"]]\n')
    assert obs.ok is True, obs.summary
    assert runner.codes


def test_management_suffix_is_the_same_tool(tmp_path: Path):
    """``JoinField_management`` / ``JoinField`` 是同一个工具，不能因为写法不同就漏拦。"""
    ctx, runner = _ctx(tmp_path, [STREET, POP])
    code = (
        'import arcpy\n'
        'arcpy.JoinField_management(r"input/街道边界.shp", "code", r"input/人口.csv", "id")\n'
    )
    _assert_blocked(_run(ctx, code), runner, "id_type")


def test_requirement_declared_input_wkid_overrides_catalog(tmp_path: Path):
    """契约来源①：需求里**明确说输入**且点名数据集时，覆盖 catalog（优先级高于 ②）。"""
    from gis_cli.datacatalog.contract import build_contract
    from gis_cli.engine.state import Requirement

    bare = DatasetRecord(path="input/街道边界.shp", kind="vector", name="街道边界")
    contract = build_contract(
        [bare], tmp_path, [Requirement(id="r1", text="输入 WKID 4490 的 街道边界.shp 上算面积")]
    )
    params = contract.match("input/街道边界.shp", tmp_path)
    assert params is not None and params.wkid == 4490 and params.declared is True


def test_requirement_output_crs_is_not_treated_as_input_crs(tmp_path: Path):
    """「成果坐标系 WKID 4490」不能当成输入坐标系——那是误报源，宁可不拦。"""
    from gis_cli.datacatalog.contract import build_contract
    from gis_cli.engine.state import Requirement

    bare = DatasetRecord(path="input/街道边界.shp", kind="vector", name="街道边界")
    contract = build_contract(
        [bare], tmp_path, [Requirement(id="r1", text="成果用 街道边界.shp 的坐标系 WKID 4490")]
    )
    params = contract.match("input/街道边界.shp", tmp_path)
    assert params is not None and params.wkid is None


def test_requirement_same_sentence_output_crs_is_not_input_crs(tmp_path: Path):
    """「输入数据为 x.shp，成果用 WKID 4490」：成果的 4490 不能覆盖输入的真实 4547。"""
    from gis_cli.datacatalog.contract import build_contract, check_code
    from gis_cli.engine.state import Requirement

    contract = build_contract(
        [PROJECTED], tmp_path, [Requirement(id="r1", text="输入数据为 街道_4547.shp，成果用 WKID 4490")]
    )
    params = contract.match("input/街道_4547.shp", tmp_path)
    assert params is not None and params.wkid == 4547 and params.declared is False

    code = (
        'import arcpy\n'
        'arcpy.management.CalculateGeometryAttributes(r"input/街道_4547.shp", [["面积", "AREA"]])\n'
    )
    assert [v.rule for v in check_code(code, contract, tmp_path)] == []


def test_contract_is_json_serializable(tmp_path: Path):
    """契约要能落 trace / 给 web 看（dataclass 不能带不可序列化的东西）。"""
    import json

    from gis_cli.datacatalog.contract import build_contract

    contract = build_contract([STREET, LC_2010], tmp_path)
    payload = json.loads(json.dumps(contract.to_dict(), ensure_ascii=False))
    assert payload["sources"] == ["catalog"]
    assert {item["path"] for item in payload["datasets"]} == {"input/街道边界.shp", "input/lc2010.tif"}
    assert payload["datasets"][0]["field_widths"]
