# -*- coding: utf-8 -*-
"""模块 C 专家原语元信息注册表（供 run_primitive 聚合工具与渐进式披露提示复用）。"""

from __future__ import annotations

import importlib
import inspect
from dataclasses import asdict, dataclass
from typing import Any, Callable

from .base import PrimitiveFamily


@dataclass(frozen=True)
class PrimitiveSpec:
    """单个专家原语的注册元信息（按需懒加载，不触发第三方地理包导入）。"""

    name: str
    primitive_id: str
    family: PrimitiveFamily
    module: str
    func_name: str
    summary: str
    required_pkgs: tuple[str, ...]
    preferred_runner: str = "fast_geo"
    supports_cross_check: bool = True

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


PRIMITIVE_SPECS: tuple[PrimitiveSpec, ...] = (
    # ---- C1: 水文与地形分析（Stage 9 / Phase 3b） ----
    PrimitiveSpec(
        name="dem_hydro_preprocess",
        primitive_id="c1.dem_hydro_preprocess",
        family="C1",
        module="gis_cli.primitives.hydro_terrain",
        func_name="dem_hydro_preprocess",
        summary="地理坐标 DEM 自动投影米制 + 破堤/填洼 + ESRI D8 流向/汇流累积与坡度（Whitebox/scipy_pure）",
        required_pkgs=("rasterio", "numpy", "pyproj"),
    ),
    PrimitiveSpec(
        name="snap_pour_and_watershed",
        primitive_id="c1.snap_pour_and_watershed",
        family="C1",
        module="gis_cli.primitives.hydro_terrain",
        func_name="snap_pour_and_watershed",
        summary="出水口最大汇流圆窗口吸附（输出前后汇流比）+ 独立总控制流域提取与可选 Strahler 河网",
        required_pkgs=("rasterio", "geopandas", "shapely", "numpy"),
    ),
    PrimitiveSpec(
        name="stream_network_strahler",
        primitive_id="c1.stream_network_strahler",
        family="C1",
        module="gis_cli.primitives.hydro_terrain",
        func_name="stream_network_strahler",
        summary="基于 D8 流向与汇流累积提取河网、执行 Strahler 分级并矢量化连通河段",
        required_pkgs=("rasterio", "geopandas", "shapely", "numpy"),
    ),
    PrimitiveSpec(
        name="terrain_metric",
        primitive_id="c1.terrain_metric",
        family="C1",
        module="gis_cli.primitives.hydro_terrain",
        func_name="terrain_metric",
        summary="自动米制投影保护下计算 Slope/Aspect/TWI/SPI 地形因子（Whitebox/scipy_pure 双引擎）",
        required_pkgs=("rasterio", "numpy", "pyproj"),
    ),
    # ---- C2: 路网拓扑与可达性（Stage 9 / Phase 3b） ----
    PrimitiveSpec(
        name="build_clean_road_network",
        primitive_id="c2.build_clean_road_network",
        family="C2",
        module="gis_cli.primitives.network_access",
        func_name="build_clean_road_network",
        summary="3D 立交分层（z_level/bridge/tunnel 不误打断）+ oneway 校验 + 连通分量与断头孤岛诊断",
        required_pkgs=("networkx", "geopandas", "shapely"),
        supports_cross_check=False,
    ),
    PrimitiveSpec(
        name="isochrone_service_area",
        primitive_id="c2.isochrone_service_area",
        family="C2",
        module="gis_cli.primitives.network_access",
        func_name="isochrone_service_area",
        summary="多源 Dijkstra 等时圈与沿线插值截断 + 地面层优先吸附 + 光锥上界与 csgraph 复核",
        required_pkgs=("networkx", "scipy", "geopandas", "shapely"),
    ),
    PrimitiveSpec(
        name="e2sfca_accessibility",
        primitive_id="c2.e2sfca_accessibility",
        family="C2",
        module="gis_cli.primitives.network_access",
        func_name="e2sfca_accessibility",
        summary="路网/OD 增强两步移动搜索法（E2SFCA）+ 供需加权总额恒等守恒与低可达盲区识别",
        required_pkgs=("scipy", "networkx", "geopandas", "pandas", "numpy"),
    ),
    # ---- C3: 空间统计与地统计（Stage 9 / Phase 3b） ----
    PrimitiveSpec(
        name="optimal_spatial_weights",
        primitive_id="c3.optimal_spatial_weights",
        family="C3",
        module="gis_cli.primitives.spatial_geostats",
        func_name="optimal_spatial_weights",
        summary="自动检出 Queen/Rook 孤岛并切换无孤岛权重（含增量 Moran 诊断；无孤岛干净图层零误改）",
        required_pkgs=("geopandas", "scipy", "numpy"),
        supports_cross_check=False,
    ),
    PrimitiveSpec(
        name="moran_gi_fdr",
        primitive_id="c3.moran_gi_fdr",
        family="C3",
        module="gis_cli.primitives.spatial_geostats",
        func_name="moran_gi_fdr",
        summary="全局 Moran's I + 局部 Getis-Ord Gi*（零孤岛 NaN）+ BH/BY/Bonferroni FDR 多重检验校正",
        required_pkgs=("geopandas", "scipy", "numpy"),
    ),
    PrimitiveSpec(
        name="kriging_with_diagnostics",
        primitive_id="c3.kriging_with_diagnostics",
        family="C3",
        module="gis_cli.primitives.spatial_geostats",
        func_name="kriging_with_diagnostics",
        summary="偏度自动对数变换 + 多半变异函数 LOOCV RMSE 择优 + IDW 对照 + 预测值与标准误差栅格",
        required_pkgs=("geopandas", "rasterio", "scipy", "numpy"),
    ),
    # ---- C4: 栅格守恒与土地利用（Stage 8a） ----
    PrimitiveSpec(
        name="align_and_resample_raster",
        primitive_id="c4.align_and_resample_raster",
        family="C4",
        module="gis_cli.primitives.raster_conservation",
        func_name="align_and_resample_raster",
        summary="分类/连续自动锁定重采样 + 格网原点/参考栅格严格对齐，0 伪编码硬校验",
        required_pkgs=("rasterio", "numpy", "pyproj"),
    ),
    PrimitiveSpec(
        name="landuse_transition_matrix",
        primitive_id="c4.landuse_transition_matrix",
        family="C4",
        module="gis_cli.primitives.raster_conservation",
        func_name="landuse_transition_matrix",
        summary="多期土地利用转移矩阵（自动近邻对齐 + 行列边际与总面积零误差守恒审计）",
        required_pkgs=("rasterio", "numpy"),
    ),
    PrimitiveSpec(
        name="conserved_count_upscale",
        primitive_id="c4.conserved_count_upscale",
        family="C4",
        module="gis_cli.primitives.raster_conservation",
        func_name="conserved_count_upscale",
        summary="人口/事件计数栅格升尺度总量守恒（面密度投影还原 + 可选行政区汇总守恒）",
        required_pkgs=("rasterio", "numpy", "pyproj"),
    ),
    # ---- C5: 中国坐标系与偏移纠偏（Stage 8a） ----
    PrimitiveSpec(
        name="detect_and_fix_china_crs",
        primitive_id="c5.detect_and_fix_china_crs",
        family="C5",
        module="gis_cli.primitives.china_geo_rectify",
        func_name="detect_and_fix_china_crs",
        summary="CGCS2000/西安80/北京54 全量带号指纹 + 控制点/外轮廓 Polygon IOU 反演与纠偏",
        required_pkgs=("geopandas", "pyogrio", "shapely", "pyproj"),
    ),
    PrimitiveSpec(
        name="gcj02_bd09_rectify",
        primitive_id="c5.gcj02_bd09_rectify",
        family="C5",
        module="gis_cli.primitives.china_geo_rectify",
        func_name="gcj02_bd09_rectify",
        summary="GCJ-02/BD-09 非线性偏移自动探测（干净数据 0 误改）+ 牛顿迭代高精度反演 (<0.5m)",
        required_pkgs=("numpy", "pyproj"),
    ),
    PrimitiveSpec(
        name="datum_transform_7param",
        primitive_id="c5.datum_transform_7param",
        family="C5",
        module="gis_cli.primitives.china_geo_rectify",
        func_name="datum_transform_7param",
        summary="布尔沙-沃尔夫七参数基准转换（支持显式参数或 ≥3 控制点最小二乘拟合）",
        required_pkgs=("pyproj", "numpy", "scipy"),
        supports_cross_check=False,
    ),
    # ---- C6: 多源异构专业接入（Stage 8a） ----
    PrimitiveSpec(
        name="normalize_netcdf_cf",
        primitive_id="c6.normalize_netcdf_cf",
        family="C6",
        module="gis_cli.primitives.hetero_ingest",
        func_name="normalize_netcdf_cf",
        summary="NetCDF 经度 0..360° 滚回 [-180,180] + 倒置纬度北上对齐 + 5 点地理回查守恒",
        required_pkgs=("xarray", "netCDF4", "rasterio", "numpy"),
    ),
    PrimitiveSpec(
        name="read_gdb_with_domains",
        primitive_id="c6.read_gdb_with_domains",
        family="C6",
        module="gis_cli.primitives.hetero_ingest",
        func_name="read_gdb_with_domains",
        summary="FileGDB Coded Value Domain 免 ArcPy 自动解码（GDB_Items XML / ogrinfo -json / pro osgeo）并保留原码",
        required_pkgs=("pyogrio", "geopandas"),
    ),
    PrimitiveSpec(
        name="ingest_cad_dxf",
        primitive_id="c6.ingest_cad_dxf",
        family="C6",
        module="gis_cli.primitives.hetero_ingest",
        func_name="ingest_cad_dxf",
        summary="CAD DXF 嵌套 Block 递归展开 + 闭合构面 + 控制点 2D 仿射/相似配准与 RMSE 校验",
        required_pkgs=("ezdxf", "shapely", "geopandas", "numpy"),
    ),
)

_BY_NAME: dict[str, PrimitiveSpec] = {s.name: s for s in PRIMITIVE_SPECS}
_BY_ID: dict[str, PrimitiveSpec] = {s.primitive_id: s for s in PRIMITIVE_SPECS}


def list_primitives(family: str | None = None) -> list[dict[str, Any]]:
    """列出已注册原语（可按族 C1..C6 过滤）。"""
    fam = family.upper() if family else None
    return [s.to_dict() for s in PRIMITIVE_SPECS if fam is None or s.family == fam]


def get_primitive_spec(name_or_id: str) -> PrimitiveSpec | None:
    """按函数名或 primitive_id 查找原语元信息。"""
    key = str(name_or_id or "").strip()
    return _BY_NAME.get(key) or _BY_ID.get(key)


def resolve_primitive_callable(name_or_id: str) -> Callable[..., Any]:
    """懒加载并返回原语函数对象；未注册时抛 KeyError。"""
    spec = get_primitive_spec(name_or_id)
    if spec is None:
        raise KeyError(f"Unknown GIS primitive: {name_or_id!r}")
    mod = importlib.import_module(spec.module)
    return getattr(mod, spec.func_name)


def format_compact_cheatsheet() -> str:
    """生成紧凑（<=240 token）原语速查表，供渐进式提示注入。"""
    grouped: dict[str, list[str]] = {}
    for spec in PRIMITIVE_SPECS:
        grouped.setdefault(spec.family, []).append(spec.name)
    lines = ["`from gis_cli.primitives import ...` 或 `run_primitive(name, params, cross_check)`（查签名 `help:<名>`）："]
    for fam in sorted(grouped):
        lines.append(f"- {fam}: {', '.join(grouped[fam])}")
    return "\n".join(lines)


def format_primitive_help(name_or_id: str | None = None) -> str:
    """按需返回全部原语清单或单个原语签名与说明（零子进程、零重型第三方包导入）。"""
    if not name_or_id or str(name_or_id).strip().lower() == "list":
        lines = [f"已注册 {len(PRIMITIVE_SPECS)} 个确定性 GIS 专家原语（传 name='help:<原语名>' 查看参数签名）："]
        for spec in PRIMITIVE_SPECS:
            cc_tag = " [cross_check]" if spec.supports_cross_check else ""
            lines.append(f"- [{spec.family}] {spec.name}{cc_tag}: {spec.summary}")
        return "\n".join(lines)

    key = str(name_or_id).strip()
    if key.lower().startswith("help:"):
        key = key.split(":", 1)[1].strip()
    spec = get_primitive_spec(key)
    if spec is None:
        return f"未找到原语 {key!r}。可用原语：{', '.join(s.name for s in PRIMITIVE_SPECS)}"
    sig_str = "(...)"
    doc_first = ""
    try:
        fn = resolve_primitive_callable(spec.name)
        sig_str = str(inspect.signature(fn))
        doc_first = (inspect.getdoc(fn) or "").splitlines()[0] if inspect.getdoc(fn) else ""
    except Exception:
        pass
    lines = [
        f"原语: {spec.name} ({spec.primitive_id}, 族 {spec.family})",
        f"签名: {spec.name}{sig_str}",
        f"说明: {spec.summary}",
        f"依赖包: {', '.join(spec.required_pkgs)} | 支持 cross_check: {spec.supports_cross_check}",
    ]
    if doc_first and doc_first != spec.summary:
        lines.append(f"文档: {doc_first}")
    return "\n".join(lines)


__all__ = [
    "PRIMITIVE_SPECS",
    "PrimitiveSpec",
    "format_compact_cheatsheet",
    "format_primitive_help",
    "get_primitive_spec",
    "list_primitives",
    "resolve_primitive_callable",
]
