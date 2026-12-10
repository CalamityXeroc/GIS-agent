# -*- coding: utf-8 -*-
"""`raster_cell_size_between`：判产物像元尺寸，不判 yaml 声明（S7-H 文献复核 R7）。"""

from __future__ import annotations

from gis_cli.recipes.store import RecipeLibrary


def _lib(cell: dict | None) -> RecipeLibrary:
    lib = RecipeLibrary(code_runner=None)
    lib._raster_cell_size_m = lambda path: cell  # type: ignore[assignment]
    return lib


def test_cell_size_in_band_passes():
    lib = _lib({"x": 1000.0, "y": 1000.0, "crs": 32610})
    verdict = lib._check("raster_cell_size_between", "out.tif", [990, 1010], {"value": [990, 1010]}, None)
    assert verdict.ok, verdict.detail


def test_degree_pixel_pretending_to_be_1km_is_red():
    # 0.001° 在北京纬度约 85 m（经向）/ 110 m（纬向）——面积可能仍然"对"，尺寸不对
    lib = _lib({"x": 85.2, "y": 110.6, "crs": 4326})
    verdict = lib._check("raster_cell_size_between", "out.tif", [990, 1010], {"value": [990, 1010]}, None)
    assert not verdict.ok
    assert "x=85.20" in verdict.detail


def test_thousand_degrees_is_red():
    lib = _lib({"x": 111_320_000.0, "y": 110_574_000.0, "crs": 4326})
    verdict = lib._check("raster_cell_size_between", "out.tif", [990, 1010], {"value": [990, 1010]}, None)
    assert not verdict.ok


def test_unreadable_raster_is_red_not_silent():
    lib = _lib(None)
    verdict = lib._check("raster_cell_size_between", "missing.tif", [990, 1010], {"value": [990, 1010]}, None)
    assert not verdict.ok
    assert "读取失败" in verdict.detail
