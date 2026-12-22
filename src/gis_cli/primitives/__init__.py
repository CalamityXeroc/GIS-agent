# -*- coding: utf-8 -*-
"""模块 C GIS 专家原语统一懒加载门面（DAIR-579 / Stage 8a DAIR-581）。

所有子模块均采用 ``__getattr__`` 惰性导入，确保在仅装核心依赖的 ``.venv`` 中
``import gis_cli.primitives`` 零第三方地理包导入开销与零崩溃风险。
"""

from __future__ import annotations

import importlib
from typing import Any

from .base import (
    CrossCheckReport,
    EngineTag,
    InvariantCheck,
    PrimitiveFamily,
    PrimitiveResult,
    SIDECAR_FILENAME,
    emit_primitive_provenance,
    enforce_result_contract,
    missing_dependency_result,
    primitive_entry,
)
from .registry import (
    PRIMITIVE_SPECS,
    PrimitiveSpec,
    format_compact_cheatsheet,
    format_primitive_help,
    get_primitive_spec,
    list_primitives,
    resolve_primitive_callable,
)

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    # C1: 水文与地形分析
    "dem_hydro_preprocess": ("gis_cli.primitives.hydro_terrain", "dem_hydro_preprocess"),
    "snap_pour_and_watershed": ("gis_cli.primitives.hydro_terrain", "snap_pour_and_watershed"),
    "stream_network_strahler": ("gis_cli.primitives.hydro_terrain", "stream_network_strahler"),
    "terrain_metric": ("gis_cli.primitives.hydro_terrain", "terrain_metric"),
    # C2: 路网拓扑与可达性
    "build_clean_road_network": ("gis_cli.primitives.network_access", "build_clean_road_network"),
    "isochrone_service_area": ("gis_cli.primitives.network_access", "isochrone_service_area"),
    "e2sfca_accessibility": ("gis_cli.primitives.network_access", "e2sfca_accessibility"),
    # C3: 空间统计与地统计
    "optimal_spatial_weights": ("gis_cli.primitives.spatial_geostats", "optimal_spatial_weights"),
    "moran_gi_fdr": ("gis_cli.primitives.spatial_geostats", "moran_gi_fdr"),
    "kriging_with_diagnostics": ("gis_cli.primitives.spatial_geostats", "kriging_with_diagnostics"),
    # C4: 栅格守恒与土地利用
    "align_and_resample_raster": ("gis_cli.primitives.raster_conservation", "align_and_resample_raster"),
    "landuse_transition_matrix": ("gis_cli.primitives.raster_conservation", "landuse_transition_matrix"),
    "conserved_count_upscale": ("gis_cli.primitives.raster_conservation", "conserved_count_upscale"),
    # C5: 中国坐标系与偏移纠偏
    "detect_and_fix_china_crs": ("gis_cli.primitives.china_geo_rectify", "detect_and_fix_china_crs"),
    "gcj02_bd09_rectify": ("gis_cli.primitives.china_geo_rectify", "gcj02_bd09_rectify"),
    "datum_transform_7param": ("gis_cli.primitives.china_geo_rectify", "datum_transform_7param"),
    # C6: 多源异构专业接入
    "normalize_netcdf_cf": ("gis_cli.primitives.hetero_ingest", "normalize_netcdf_cf"),
    "read_gdb_with_domains": ("gis_cli.primitives.hetero_ingest", "read_gdb_with_domains"),
    "ingest_cad_dxf": ("gis_cli.primitives.hetero_ingest", "ingest_cad_dxf"),
}


def __getattr__(name: str) -> Any:
    target = _LAZY_EXPORTS.get(name)
    if target is not None:
        mod_name, attr_name = target
        mod = importlib.import_module(mod_name)
        return getattr(mod, attr_name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals().keys()) | set(_LAZY_EXPORTS.keys()))


__all__ = [
    "CrossCheckReport",
    "EngineTag",
    "InvariantCheck",
    "PRIMITIVE_SPECS",
    "PrimitiveFamily",
    "PrimitiveResult",
    "PrimitiveSpec",
    "SIDECAR_FILENAME",
    "align_and_resample_raster",
    "build_clean_road_network",
    "conserved_count_upscale",
    "datum_transform_7param",
    "dem_hydro_preprocess",
    "detect_and_fix_china_crs",
    "e2sfca_accessibility",
    "emit_primitive_provenance",
    "enforce_result_contract",
    "format_compact_cheatsheet",
    "format_primitive_help",
    "gcj02_bd09_rectify",
    "get_primitive_spec",
    "ingest_cad_dxf",
    "isochrone_service_area",
    "kriging_with_diagnostics",
    "landuse_transition_matrix",
    "list_primitives",
    "missing_dependency_result",
    "moran_gi_fdr",
    "normalize_netcdf_cf",
    "optimal_spatial_weights",
    "primitive_entry",
    "read_gdb_with_domains",
    "resolve_primitive_callable",
    "snap_pour_and_watershed",
    "stream_network_strahler",
    "terrain_metric",
]
