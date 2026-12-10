# -*- coding: utf-8 -*-
"""Stage 5a：4 处已确认 GIS 专业 Bug 的最小可复现用例（无 ArcPy）。

每个用例对应 DAIR-560 报告里的一条缺陷；修复前红、修复后绿。
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

from gis_cli.datacatalog import contract as contract_mod
from gis_cli.recipes.schema import Recipe
from gis_cli.review.facts import crs_facts_from_epsg, measure_vector_fast

BUILTIN = Path(__file__).resolve().parents[1] / "src" / "gis_cli" / "recipes" / "builtin"


# ---------------------------------------------------------------- F1 分类栅格
class _FakeManagement:
    def __init__(self, unique_count: str = "8") -> None:
        self.unique_count = unique_count
        self.project_calls: list[dict] = []

    def Delete(self, path: str) -> None:  # noqa: N802 - 与 arcpy 同名
        return None

    def GetRasterProperties(self, path: str, prop: str):  # noqa: N802
        return SimpleNamespace(getOutput=lambda _i=0: self.unique_count)

    def ProjectRaster(self, **kwargs):  # noqa: N802
        self.project_calls.append(kwargs)
        return None


def _run_project_raster(monkeypatch, tmp_path: Path, *, pixel_type: str, unique_count: str, explicit: str | None = None):
    recipe = Recipe.from_yaml(BUILTIN / "project_raster.yaml")
    assert "resampling_type" in recipe.params, "project_raster 必须暴露重采样参数"
    params = {
        "input_path": str(tmp_path / "in.tif"),
        "output_path": str(tmp_path / "out" / "o.tif"),
        "target_srid": 4548,
        "cell_size": 0,
    }
    if explicit is not None:
        params["resampling_type"] = explicit
    code = recipe.render(params)

    management = _FakeManagement(unique_count)
    results: list[dict] = []

    def _exists(path: str) -> bool:
        return str(path) == params["input_path"]

    def _describe(path: str):
        return SimpleNamespace(
            spatialReference=SimpleNamespace(factoryCode=4326),
            pixelType=pixel_type,
        )

    fake_arcpy = SimpleNamespace(
        env=SimpleNamespace(overwriteOutput=False),
        Exists=_exists,
        Describe=_describe,
        SpatialReference=lambda code: SimpleNamespace(factoryCode=code),
        management=management,
        Raster=lambda path: SimpleNamespace(
            meanCellWidth=30.0, minimum=1, maximum=8, width=10, height=10
        ),
    )
    monkeypatch.setitem(sys.modules, "arcpy", fake_arcpy)
    namespace = {"__name__": "__recipe_test__", "set_result": results.append}
    exec(compile(code, "<project_raster>", "exec"), namespace, namespace)
    assert len(management.project_calls) == 1
    return management.project_calls[0]["resampling_type"], results[0]


def test_project_raster_categorical_uses_nearest(monkeypatch, tmp_path: Path) -> None:
    """整型分类栅格（U8、8 个类别）AUTO 必须选 NEAREST，不能插值出假类别。"""
    method, result = _run_project_raster(
        monkeypatch, tmp_path, pixel_type="U8", unique_count="8"
    )
    assert method == "NEAREST"
    assert result["resampling_type"] == "NEAREST"


def test_project_raster_continuous_uses_bilinear(monkeypatch, tmp_path: Path) -> None:
    """浮点连续栅格（F32）AUTO 仍用 BILINEAR。"""
    method, _ = _run_project_raster(
        monkeypatch, tmp_path, pixel_type="F32", unique_count="999999"
    )
    assert method == "BILINEAR"


def test_project_raster_integer_many_classes_uses_nearest(monkeypatch, tmp_path: Path) -> None:
    """>64 类的整型分类栅格同样必须 NEAREST（审查打回项 1）。

    旧判据「整型且唯一值≤64」会把 100 类土地利用栅格放回 BILINEAR，
    静默插值出不存在的类别码；现在整型像素一律 NEAREST，不依赖唯一值计数。
    """
    method, result = _run_project_raster(
        monkeypatch, tmp_path, pixel_type="U8", unique_count="100"
    )
    assert method == "NEAREST"
    assert result["resampling_type"] == "NEAREST"


def test_project_raster_explicit_method_wins(monkeypatch, tmp_path: Path) -> None:
    """显式指定 CUBIC 时不再走 AUTO 判定。"""
    method, _ = _run_project_raster(
        monkeypatch, tmp_path, pixel_type="U8", unique_count="8", explicit="CUBIC"
    )
    assert method == "CUBIC"


# ---------------------------------------------------------------- F2 带号
def test_contract_4547_is_cm_114e() -> None:
    """EPSG:4547 是 CGCS2000 3 度带 CM 114E；117E 是 4548。"""
    suggest = contract_mod._PROJECTED_SUGGEST[4490]
    assert "114E" in suggest
    assert "117E 用 4548" in suggest
    source = Path(contract_mod.__file__).read_text(encoding="utf-8")
    assert "4547 CGCS2000 / GK CM 117E" not in source


# ---------------------------------------------------------------- F3 MORAN 口径
def test_local_morans_i_error_message_not_4527_albers() -> None:
    """4527 是 CGCS2000 3° 带 GK，不是 Albers；报错文案不能误导。"""
    recipe = Recipe.from_yaml(BUILTIN / "local_morans_i.yaml")
    code = recipe.render(
        {
            "input_path": "in.shp",
            "field_name": "POP",
            "output_path": "out.shp",
        }
    )
    assert "4527 Albers" not in code
    assert "6933/Albers" in code


# ---------------------------------------------------------------- F4 全量拓扑
def test_crs_facts_cover_cgcs2000_zones() -> None:
    """4548/4527/6933 都必须判为投影坐标系（旧白名单只认 4547）。"""
    for code in (4547, 4548, 4527, 6933):
        facts = crs_facts_from_epsg(code)
        assert facts["is_projected"] is True, (code, facts)
    assert crs_facts_from_epsg(4326)["is_projected"] is False
    assert crs_facts_from_epsg(32610)["linear_unit"] == "Meter"


def _rect_ring(x: float, y: float, size: float = 10.0) -> list[list[float]]:
    return [
        [x, y],
        [x + size, y],
        [x + size, y + size],
        [x, y + size],
        [x, y],
    ]


def test_measure_vector_fast_full_topology_beyond_150(tmp_path: Path) -> None:
    """>150 面（403 面）仍做全量拓扑：3 组重叠必须全部检出，不能截断。"""
    features = []
    for row in range(20):
        for col in range(20):
            features.append(
                {
                    "type": "Feature",
                    "properties": {"id": row * 20 + col},
                    "geometry": {
                        "type": "Polygon",
                        "coordinates": [_rect_ring(col * 12.0, row * 12.0)],
                    },
                }
            )
    # 3 组刻意重叠：偏移 2m，交叠 8m × 8m = 64
    for index in range(3):
        features.append(
            {
                "type": "Feature",
                "properties": {"id": 1000 + index},
                "geometry": {
                    "type": "Polygon",
                    "coordinates": [_rect_ring(index * 12.0 + 2.0, 2.0)],
                },
            }
        )
    path = tmp_path / "overlap.geojson"
    path.write_text(
        json.dumps({"type": "FeatureCollection", "features": features}),
        encoding="utf-8",
    )

    facts = measure_vector_fast(path)
    assert facts["count"] == 403
    assert facts["topology_truncated"] is False
    assert facts["overlap_pair_count"] == 3, facts
    assert abs(facts["overlap_area"] - 3 * 64.0) < 1e-6, facts
    assert facts["overlap_approx"] is False
