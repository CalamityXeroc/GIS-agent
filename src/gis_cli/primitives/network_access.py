# -*- coding: utf-8 -*-
"""模块 C2：路网拓扑与可达性专家原语（Stage 9 / DAIR-586，对齐 DAIR-579 §2.5）。

包含 3 个通用确定性原语（免 ArcGIS Network Analyst 许可、零题面硬编码、顶层零第三方强依赖）：
1. ``build_clean_road_network``：严格按 ``f_zlev``/``t_zlev``/``z_level``/``bridge``/``tunnel``
   构建 3D 节点图，区分同层平面交叉与跨层立交（绝不盲目 2D 打断立交桥），强制校验 ``oneway``
   单行方向并审计最大连通分量占比与断头孤岛路段清单；
2. ``isochrone_service_area``：多源 Dijkstra 等时圈与沿线精确插值截断 + 设施/需求地面层
   优先吸附 + 光锥物理速度上界不变量 + ``scipy.sparse.csgraph.dijkstra`` 独立交叉校验；
3. ``e2sfca_accessibility``：基于真实路网/OD 的增强两步移动搜索法（E2SFCA），内置严格
   供需加权总额守恒恒等式 ``sum(P_j * A_j) == sum(S_k)`` 硬检验与稀疏矩阵/显式循环双引擎校验。
"""

from __future__ import annotations

import json
import math
import pickle
from pathlib import Path
from typing import Any, Literal, Mapping, Sequence

from .base import (
    CrossCheckReport,
    InvariantCheck,
    PrimitiveResult,
    missing_dependency_result,
    normalize_output_path,
    primitive_entry,
    resolve_workspace,
)


# ===================================================================== 内部工具


def _auto_utm_epsg(lon: float, lat: float) -> int:
    zone = int(math.floor((float(lon) + 180.0) / 6.0)) + 1
    zone = max(1, min(60, zone))
    return (32600 + zone) if float(lat) >= 0.0 else (32700 + zone)


def _crs_to_str(crs: Any) -> str:
    if crs is None:
        return ""
    try:
        epsg = crs.to_epsg()
        if epsg:
            return f"EPSG:{epsg}"
    except Exception:
        pass
    try:
        return crs.to_string()
    except Exception:
        return str(crs)


def _ensure_metric_gdf(gdf: Any, target_crs: int | str | None = None) -> tuple[Any, str, bool]:
    """若矢量处于地理坐标系，按中心经纬度自动投影至米制 UTM（或用户指定 target_crs）。"""
    if target_crs is not None:
        if gdf.crs is None:
            gdf = gdf.set_crs(target_crs)
            return gdf, _crs_to_str(gdf.crs), False
        gdf2 = gdf.to_crs(target_crs)
        return gdf2, _crs_to_str(gdf2.crs), gdf.crs != gdf2.crs

    if gdf.crs is not None and gdf.crs.is_geographic:
        minx, miny, maxx, maxy = gdf.total_bounds
        epsg = _auto_utm_epsg(0.5 * (minx + maxx), 0.5 * (miny + maxy))
        gdf2 = gdf.to_crs(epsg=epsg)
        return gdf2, f"EPSG:{epsg}", True
    return gdf, _crs_to_str(gdf.crs), False


def _find_col(columns: Sequence[str], explicit: str | None, candidates: Sequence[str]) -> str | None:
    col_map = {str(c).lower(): str(c) for c in columns}
    if explicit is not None:
        if explicit in columns:
            return explicit
        return col_map.get(str(explicit).lower())
    for cand in candidates:
        if cand.lower() in col_map:
            return col_map[cand.lower()]
    return None


def _parse_int_z(val: Any) -> int | None:
    if val is None:
        return None
    if isinstance(val, bool):
        return 1 if val else 0
    if isinstance(val, (int, float)):
        if isinstance(val, float) and not math.isfinite(val):
            return None
        return int(round(float(val)))
    s = str(val).strip().lower()
    if not s or s in ("nan", "none", "null"):
        return None
    try:
        return int(round(float(s)))
    except ValueError:
        return None


def _parse_flag(val: Any) -> bool:
    if val is None:
        return False
    if isinstance(val, bool):
        return val
    if isinstance(val, (int, float)):
        return math.isfinite(float(val)) and float(val) != 0.0
    s = str(val).strip().lower()
    return s in ("1", "y", "yes", "true", "t", "bridge", "tunnel", "viaduct", "overpass")


def _parse_oneway(val: Any) -> Literal["FT", "TF", "B"]:
    """严格对齐 DAIR-579 §2.5 单行道编码规范。"""
    if val is None:
        return "B"
    if isinstance(val, bool):
        return "FT" if val else "B"
    if isinstance(val, (int, float)):
        if not math.isfinite(float(val)):
            return "B"
        iv = int(round(float(val)))
        if iv == 1:
            return "FT"
        if iv == -1:
            return "TF"
        return "B"
    s = str(val).strip().upper()
    if s in ("FT", "F", "1", "YES", "TRUE", "FORWARD"):
        return "FT"
    if s in ("TF", "T", "-1", "REVERSE", "BACKWARD"):
        return "TF"
    return "B"


def _node_key(x: float, y: float, z: int, snap_m: float) -> tuple[int, int, int]:
    s = max(float(snap_m), 1e-6)
    return (int(round(x / s)), int(round(y / s)), int(z))


def _write_vector(gdf: Any, out_path: Path) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    suf = out_path.suffix.lower()
    if suf == ".gpkg":
        gdf.to_file(out_path, driver="GPKG")
    elif suf == ".geojson":
        gdf.to_file(out_path, driver="GeoJSON")
    else:
        gdf.to_file(out_path)
    return out_path


def _serialize_graph_json(G: Any, out_path: Path) -> Path:
    """将路网图轻量序列化为 JSON，便于跨进程 run_primitive 复用。"""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    node_list = []
    node_to_idx: dict[Any, int] = {}
    for idx, (n, ndata) in enumerate(G.nodes(data=True)):
        node_to_idx[n] = idx
        node_list.append(
            {
                "idx": idx,
                "key": list(n),
                "x": float(ndata.get("x", 0.0)),
                "y": float(ndata.get("y", 0.0)),
                "z": int(ndata.get("z", 0)),
            }
        )
    edge_list = []
    for u, v, edata in G.edges(data=True):
        edge_list.append(
            {
                "u": node_to_idx[u],
                "v": node_to_idx[v],
                "seg_id": str(edata.get("seg_id", "")),
                "length_m": float(edata.get("length_m", 0.0)),
                "travel_min": float(edata.get("travel_min", 0.0)),
                "cost": float(edata.get("cost", 0.0)),
                "speed_kmh": float(edata.get("speed_kmh", 40.0)),
                "fz": int(edata.get("fz", 0)),
                "tz": int(edata.get("tz", 0)),
                "oneway": str(edata.get("oneway", "B")),
                "coords": [[float(pt[0]), float(pt[1])] for pt in (edata.get("coords") or ())],
            }
        )
    payload = {
        "graph_meta": {
            "crs": G.graph.get("crs", ""),
            "cost_unit": G.graph.get("cost_unit", "minutes"),
            "max_speed_kmh": float(G.graph.get("max_speed_kmh", 40.0)),
            "endpoint_snap_m": float(G.graph.get("endpoint_snap_m", 0.5)),
            "respect_z_level": bool(G.graph.get("respect_z_level", False)),
            "respect_oneway": bool(G.graph.get("respect_oneway", False)),
            "overpass_crossings_respected": int(G.graph.get("overpass_crossings_respected", 0)),
            "island_segments_count": int(G.graph.get("island_segments_count", 0)),
        },
        "nodes": node_list,
        "edges": edge_list,
    }
    out_path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    return out_path


def _deserialize_graph_json(path: Path) -> Any:
    import networkx as nx

    payload = json.loads(path.read_text(encoding="utf-8"))
    meta = payload.get("graph_meta") or {}
    G = nx.MultiDiGraph(**meta)
    idx_to_key: dict[int, tuple[int, int, int]] = {}
    for nd in payload.get("nodes") or ():
        key = (int(nd["key"][0]), int(nd["key"][1]), int(nd["key"][2]))
        idx_to_key[int(nd["idx"])] = key
        G.add_node(key, x=float(nd["x"]), y=float(nd["y"]), z=int(nd["z"]))
    for ed in payload.get("edges") or ():
        u = idx_to_key[int(ed["u"])]
        v = idx_to_key[int(ed["v"])]
        coords = [(float(p[0]), float(p[1])) for p in (ed.get("coords") or ())]
        G.add_edge(
            u,
            v,
            seg_id=str(ed.get("seg_id", "")),
            length_m=float(ed.get("length_m", 0.0)),
            travel_min=float(ed.get("travel_min", 0.0)),
            cost=float(ed.get("cost", 0.0)),
            speed_kmh=float(ed.get("speed_kmh", 40.0)),
            fz=int(ed.get("fz", 0)),
            tz=int(ed.get("tz", 0)),
            oneway=str(ed.get("oneway", "B")),
            coords=coords,
        )
    return G


_COMMON_VECTOR_SUFFIXES = frozenset(
    {
        ".shp",
        ".gpkg",
        ".geojson",
        ".fgb",
        ".kml",
        ".gml",
        ".tab",
        ".parquet",
        ".geoparquet",
    }
)


def _resolve_input_path(path_like: str | Path, workspace: Path | None) -> Path:
    """将相对输入路径优先在 cwd 解析，不存在时结合 workspace 解析，避免子进程 cwd 差异。"""
    p = Path(path_like)
    if p.is_file() or p.is_absolute() or workspace is None:
        return p
    cand = workspace / p
    return cand if cand.is_file() else p


def _looks_like_graph_json(path: Path) -> bool:
    """判断路径是否为序列化的路网 JSON 图（兼容 .json/.pkl/.graph 及任意非常见矢量后缀）。"""
    if not path.is_file():
        return False
    suf = path.suffix.lower()
    if suf in _COMMON_VECTOR_SUFFIXES:
        return False
    try:
        with path.open("rb") as fh:
            head = fh.read(8192).decode("utf-8", errors="ignore").lstrip()
    except OSError:
        return False
    if not head.startswith("{"):
        return False
    if '"FeatureCollection"' in head or ('"type"' in head and '"features"' in head):
        return False
    if '"graph_meta"' in head and '"nodes"' in head:
        return True
    if suf in {".json", ".pkl", ".graph"} and ('"graph_meta"' in head or '"nodes"' in head):
        return True
    return False


def _serialize_graph_pickle(G: Any, out_path: Path) -> Path:
    """将路网图序列化为标准二进制 pickle，供 pickle.load 与 _resolve_graph 双向互通。"""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("wb") as fh:
        pickle.dump(G, fh, protocol=pickle.HIGHEST_PROTOCOL)
    return out_path


def _deserialize_graph_file(path: Path) -> Any | None:
    """双向读取序列化路网图：优先嗅探 JSON 图，其次兼容标准二进制 .pkl/.pickle。"""
    import networkx as nx

    if not path.is_file():
        return None
    if _looks_like_graph_json(path):
        return _deserialize_graph_json(path)
    suf = path.suffix.lower()
    if suf in _COMMON_VECTOR_SUFFIXES:
        return None
    should_try_pickle = suf in {".pkl", ".pickle"}
    if not should_try_pickle:
        try:
            with path.open("rb") as fh:
                b0 = fh.read(1)
            should_try_pickle = b0 == b"\x80"
        except OSError:
            should_try_pickle = False
    if should_try_pickle:
        try:
            with path.open("rb") as fh:
                obj = pickle.load(fh)
            if isinstance(obj, nx.Graph):
                return obj
        except Exception:
            return None
    return None


def _resolve_graph(
    network_or_roads: Any,
    *,
    cost_unit: Literal["minutes", "meters"] = "minutes",
    network_kwargs: Mapping[str, Any] | None = None,
    workspace: Path | None = None,
) -> tuple[Any, dict[str, Any]]:
    """从 PrimitiveResult / NetworkX 图 / 序列化图文件(.json/.pkl/.pickle/.graph 等) / 道路矢量路径统一解析路网图句柄。"""
    import networkx as nx

    if isinstance(network_or_roads, nx.Graph):
        return network_or_roads, dict(network_or_roads.graph)
    if isinstance(network_or_roads, PrimitiveResult):
        mem_g = getattr(network_or_roads, "_graph", None)
        if mem_g is not None:
            return mem_g, dict(network_or_roads.diagnostics)
        g_out = (network_or_roads.outputs or {}).get("graph")
        if g_out:
            gp = _resolve_input_path(g_out, workspace)
            loaded = _deserialize_graph_file(gp)
            if loaded is not None:
                return loaded, dict(network_or_roads.diagnostics)
        raise ValueError("传入的 build_clean_road_network PrimitiveResult 不含内存图句柄或已落盘 graph 文件")
    p = _resolve_input_path(network_or_roads, workspace)
    loaded = _deserialize_graph_file(p)
    if loaded is not None:
        return loaded, dict(loaded.graph)
    kw = dict(network_kwargs or {})
    kw.pop("roads_path", None)
    kw.setdefault("cost_unit", cost_unit)
    kw.setdefault("workspace", None)
    net_res = build_clean_road_network(p, **kw)
    if not net_res.ok:
        raise RuntimeError(f"构建路网失败: {net_res.error}")
    return getattr(net_res, "_graph"), dict(net_res.diagnostics)


def _snap_points_to_graph(
    points_xy: Sequence[tuple[float, float]],
    G: Any,
    *,
    max_dist_m: float,
    prefer_ground_z: bool = True,
) -> list[tuple[Any | None, float]]:
    """用 cKDTree 将点集吸附至最近路网节点，默认优先 z==0 地面节点防误吸到头顶高架桥。"""
    import numpy as np
    from scipy.spatial import cKDTree

    nodes = list(G.nodes(data=True))
    if not nodes:
        return [(None, float("inf")) for _ in points_xy]

    all_keys = [n for n, _ in nodes]
    all_xy = np.array([[float(d["x"]), float(d["y"])] for _, d in nodes], dtype=np.float64)
    all_tree = cKDTree(all_xy)

    ground_idx = [i for i, (_, d) in enumerate(nodes) if int(d.get("z", 0)) == 0]
    ground_tree = None
    ground_keys: list[Any] = []
    if prefer_ground_z and ground_idx:
        ground_keys = [all_keys[i] for i in ground_idx]
        ground_tree = cKDTree(all_xy[ground_idx])

    out: list[tuple[Any | None, float]] = []
    for px, py in points_xy:
        pt = np.array([px, py], dtype=np.float64)
        chosen_key = None
        chosen_dist = float("inf")
        if ground_tree is not None:
            d_g, i_g = ground_tree.query(pt)
            if float(d_g) <= float(max_dist_m):
                chosen_key = ground_keys[int(i_g)]
                chosen_dist = float(d_g)
        if chosen_key is None:
            d_a, i_a = all_tree.query(pt)
            if float(d_a) <= float(max_dist_m):
                # prefer_ground_z=True 时仅当无地面节点或该点附近确实仅有非零层节点才回退
                if not prefer_ground_z or ground_tree is None:
                    chosen_key = all_keys[int(i_a)]
                    chosen_dist = float(d_a)
        out.append((chosen_key, chosen_dist))
    return out


def _read_points_layer(
    path: Path,
    target_crs: Any,
    *,
    id_field: str | None = None,
) -> tuple[Any, str]:
    """读取矢量点或 CSV 点表并投至 target_crs。"""
    import geopandas as gpd
    import pandas as pd
    from shapely.geometry import Point

    if path.suffix.lower() == ".csv":
        df = pd.read_csv(path)
        x_col = _find_col(df.columns, None, ("x", "easting", "utm_e", "lon", "longitude", "lng"))
        y_col = _find_col(df.columns, None, ("y", "northing", "utm_n", "lat", "latitude"))
        if x_col is None or y_col is None:
            raise ValueError(f"点表 CSV {path.name} 缺少坐标列")
        xs = pd.to_numeric(df[x_col], errors="coerce")
        ys = pd.to_numeric(df[y_col], errors="coerce")
        keep = xs.notna() & ys.notna()
        df = df.loc[keep].copy().reset_index(drop=True)
        xs = xs.loc[keep].reset_index(drop=True)
        ys = ys.loc[keep].reset_index(drop=True)
        in_crs = "EPSG:4326" if (len(xs) > 0 and float(xs.abs().max()) <= 180.0 and float(ys.abs().max()) <= 90.0) else target_crs
        gdf = gpd.GeoDataFrame(df, geometry=[Point(float(x), float(y)) for x, y in zip(xs, ys)], crs=in_crs)
    else:
        gdf = gpd.read_file(path)
        if gdf.crs is None and target_crs:
            gdf = gdf.set_crs(target_crs)
    if target_crs and gdf.crs is not None:
        if _crs_to_str(gdf.crs) != str(target_crs):
            gdf = gdf.to_crs(target_crs)
    resolved_id = _find_col(
        [c for c in gdf.columns if c != "geometry"],
        id_field,
        ("id", "fid", "node_id", "facility_id", "supply_id", "demand_id", "site_id", "code", "name"),
    )
    if resolved_id is None:
        gdf = gdf.copy()
        gdf["_auto_id"] = [str(i) for i in range(len(gdf))]
        resolved_id = "_auto_id"
    return gdf, resolved_id


# ===================================================================== (1) build_clean_road_network


@primitive_entry("c2.build_clean_road_network", "C2", default_engine="networkx")
def build_clean_road_network(
    roads_path: str | Path,
    *,
    id_field: str | None = None,
    f_zlev_field: str | None = None,
    t_zlev_field: str | None = None,
    z_level_field: str | None = None,
    bridge_field: str | None = None,
    tunnel_field: str | None = None,
    oneway_field: str | None = None,
    speed_field: str | None = None,
    fclass_field: str | None = None,
    default_speed_kmh: float = 40.0,
    fclass_speed_map: Mapping[str, float] | None = None,
    cost_unit: Literal["minutes", "meters"] = "minutes",
    endpoint_snap_m: float = 0.5,
    nodize_same_z: bool = False,
    target_crs: int | str | None = None,
    out_graph_path: str | Path | None = None,
    out_diag_json: str | Path | None = None,
    workspace: str | Path | None = None,
) -> PrimitiveResult:
    """构建严格 3D 立交分层与单行方向约束的清洁路网有向图，并审计连通分量与断头孤岛。"""
    try:
        import geopandas as gpd
        import networkx as nx
        from shapely.geometry import LineString, MultiPoint, Point
        from shapely.ops import split as shp_split
        from shapely.strtree import STRtree
    except ModuleNotFoundError as exc:
        return missing_dependency_result("c2.build_clean_road_network", "C2", [getattr(exc, "name", None) or "networkx"])

    ws = resolve_workspace(workspace)
    rp = _resolve_input_path(roads_path, ws)
    if not rp.is_file():
        return PrimitiveResult(
            ok=False,
            primitive_id="c2.build_clean_road_network",
            family="C2",
            engine_used="networkx",
            error={"type": "FileNotFoundError", "message": f"道路文件不存在: {rp}"},
        )

    gdf_raw = gpd.read_file(rp)
    if len(gdf_raw) == 0:
        return PrimitiveResult(
            ok=False,
            primitive_id="c2.build_clean_road_network",
            family="C2",
            engine_used="networkx",
            error={"type": "EmptyInput", "message": "道路图层为空"},
        )

    gdf, crs_str, was_reprojected = _ensure_metric_gdf(gdf_raw, target_crs=target_crs)
    cols = [c for c in gdf.columns if c != "geometry"]

    col_id = _find_col(cols, id_field, ("seg_id", "road_id", "edge_id", "osm_id", "id", "fid"))
    col_fz = _find_col(cols, f_zlev_field, ("f_zlev", "from_zlev", "z_from", "start_z"))
    col_tz = _find_col(cols, t_zlev_field, ("t_zlev", "to_zlev", "z_to", "end_z"))
    col_zl = _find_col(cols, z_level_field, ("z_level", "zlev", "z", "layer", "elev_level"))
    col_br = _find_col(cols, bridge_field, ("bridge", "is_bridge", "overpass"))
    col_tu = _find_col(cols, tunnel_field, ("tunnel", "is_tunnel", "underpass"))
    col_ow = _find_col(cols, oneway_field, ("oneway", "one_way", "dir", "direction"))
    col_sp = _find_col(cols, speed_field, ("speed_kmh", "maxspeed", "speed", "spd_kmh"))
    col_fc = _find_col(cols, fclass_field, ("fclass", "highway", "road_class", "class", "type"))

    fclass_map_low = {str(k).strip().lower(): float(v) for k, v in (fclass_speed_map or {}).items() if float(v) > 0}

    # 1) 拆解 MultiLineString 并解析属性
    segments: list[dict[str, Any]] = []
    for row_idx, row in gdf.iterrows():
        geom = row.geometry
        if geom is None or geom.is_empty:
            continue
        if geom.geom_type == "LineString":
            parts = [geom]
        elif geom.geom_type == "MultiLineString":
            parts = [g for g in geom.geoms if not g.is_empty]
        else:
            continue

        base_id = str(row[col_id]) if col_id is not None else str(row_idx)
        # 解析起终点 z 层
        fz: int | None = _parse_int_z(row[col_fz]) if col_fz is not None else None
        tz: int | None = _parse_int_z(row[col_tz]) if col_tz is not None else None
        if fz is None or tz is None:
            zl = _parse_int_z(row[col_zl]) if col_zl is not None else None
            if zl is not None:
                fz = zl if fz is None else fz
                tz = zl if tz is None else tz
        if fz is None or tz is None:
            is_br = _parse_flag(row[col_br]) if col_br is not None else False
            is_tu = _parse_flag(row[col_tu]) if col_tu is not None else False
            z_inf = 1 if is_br else (-1 if is_tu else 0)
            fz = z_inf if fz is None else fz
            tz = z_inf if tz is None else tz

        ow = _parse_oneway(row[col_ow]) if col_ow is not None else "B"

        spd = float(default_speed_kmh)
        if col_sp is not None:
            try:
                sv = float(row[col_sp])
                if math.isfinite(sv) and sv > 0:
                    spd = sv
            except (TypeError, ValueError):
                pass
        elif col_fc is not None and fclass_map_low:
            fc_v = str(row[col_fc] or "").strip().lower()
            if fc_v in fclass_map_low:
                spd = fclass_map_low[fc_v]

        for p_idx, line in enumerate(parts):
            if float(line.length) <= 1e-6:
                continue
            seg_id = base_id if len(parts) == 1 else f"{base_id}#{p_idx}"
            segments.append(
                {
                    "seg_id": seg_id,
                    "geom": line,
                    "fz": int(fz),
                    "tz": int(tz),
                    "oneway": ow,
                    "speed_kmh": spd,
                }
            )

    if not segments:
        return PrimitiveResult(
            ok=False,
            primitive_id="c2.build_clean_road_network",
            family="C2",
            engine_used="networkx",
            error={"type": "EmptyGeometry", "message": "道路图层无有效 LineString 几何"},
        )

    # 2) STRtree 扫描 2D 内部相交：区分跨层立交（绝不打断）与同层平面交叉（可选打断）
    geoms = [s["geom"] for s in segments]
    tree = STRtree(geoms)
    tol_end = max(float(endpoint_snap_m), 1e-4)
    overpass_pairs: set[tuple[int, int]] = set()
    same_z_split_pts: dict[int, list[Any]] = {}
    same_z_crossings = 0

    def _is_endpoint_of(pt: Any, line: Any) -> bool:
        c0 = Point(line.coords[0])
        c1 = Point(line.coords[-1])
        return pt.distance(c0) <= tol_end or pt.distance(c1) <= tol_end

    def _extract_points(inter: Any) -> list[Any]:
        if inter.is_empty:
            return []
        if inter.geom_type == "Point":
            return [inter]
        if inter.geom_type == "MultiPoint":
            return list(inter.geoms)
        if inter.geom_type == "GeometryCollection":
            pts: list[Any] = []
            for sub in inter.geoms:
                pts.extend(_extract_points(sub))
            return pts
        return []

    for i, gi in enumerate(geoms):
        cand_indices = tree.query(gi, predicate="intersects")
        for j_raw in cand_indices:
            j = int(j_raw)
            if j <= i:
                continue
            gj = geoms[j]
            inter = gi.intersection(gj)
            pts = _extract_points(inter)
            if not pts:
                continue
            # 只要存在非双端共点的内部交点，就属于几何跨线
            interior_pts = [p for p in pts if not (_is_endpoint_of(p, gi) and _is_endpoint_of(p, gj))]
            if not interior_pts:
                continue
            si, sj = segments[i], segments[j]
            same_flat_z = (si["fz"] == si["tz"] == sj["fz"] == sj["tz"])
            if not same_flat_z:
                overpass_pairs.add((i, j))
            else:
                same_z_crossings += 1
                if nodize_same_z:
                    same_z_split_pts.setdefault(i, []).extend(interior_pts)
                    same_z_split_pts.setdefault(j, []).extend(interior_pts)

    # 可选仅对同层平面交叉执行打断
    final_segments: list[dict[str, Any]] = []
    for idx_s, seg in enumerate(segments):
        pts_to_split = same_z_split_pts.get(idx_s)
        if nodize_same_z and pts_to_split:
            splitter = MultiPoint(pts_to_split)
            try:
                split_res = shp_split(seg["geom"], splitter)
                sub_lines = [g for g in split_res.geoms if g.geom_type == "LineString" and g.length > 1e-6]
            except Exception:
                sub_lines = [seg["geom"]]
            for sub_i, sl in enumerate(sub_lines):
                final_segments.append(
                    {
                        **seg,
                        "seg_id": f"{seg['seg_id']}_p{sub_i}" if len(sub_lines) > 1 else seg["seg_id"],
                        "geom": sl,
                    }
                )
        else:
            final_segments.append(seg)

    # 3) 构建 MultiDiGraph（3D 节点键 + 单行方向严格建边）
    has_z_active = bool(
        (col_fz is not None and col_tz is not None)
        or col_zl is not None
        or col_br is not None
        or col_tu is not None
        or any(s["fz"] != 0 or s["tz"] != 0 for s in final_segments)
    )
    has_oneway_active = bool(col_ow is not None and any(s["oneway"] != "B" for s in final_segments))

    G = nx.MultiDiGraph(
        crs=crs_str,
        cost_unit=cost_unit,
        endpoint_snap_m=float(endpoint_snap_m),
        respect_z_level=has_z_active,
        respect_oneway=has_oneway_active,
        overpass_crossings_respected=len(overpass_pairs),
    )

    max_speed_kmh = 0.0
    oneway_seg_records: list[
        tuple[str, str, tuple[int, int, int], tuple[int, int, int], str]
    ] = []
    elevated_nodes: set[tuple[int, int, int]] = set()
    ground_nodes: set[tuple[int, int, int]] = set()
    self_loop_segments_count = 0
    seg_id_counts: dict[str, int] = {}
    for seg in final_segments:
        sid_key = str(seg["seg_id"])
        seg_id_counts[sid_key] = seg_id_counts.get(sid_key, 0) + 1
    duplicate_seg_id_count = sum(1 for cnt in seg_id_counts.values() if cnt > 1)

    for seg_idx, seg in enumerate(final_segments):
        coords = [(float(pt[0]), float(pt[1])) for pt in seg["geom"].coords]
        x0, y0 = coords[0]
        x1, y1 = coords[-1]
        u = _node_key(x0, y0, seg["fz"], endpoint_snap_m)
        v = _node_key(x1, y1, seg["tz"], endpoint_snap_m)
        if u == v:
            self_loop_segments_count += 1
        if u not in G:
            G.add_node(u, x=x0, y=y0, z=seg["fz"])
        if v not in G:
            G.add_node(v, x=x1, y=y1, z=seg["tz"])
        if seg["fz"] == 0:
            ground_nodes.add(u)
        else:
            elevated_nodes.add(u)
        if seg["tz"] == 0:
            ground_nodes.add(v)
        else:
            elevated_nodes.add(v)

        length_m = float(seg["geom"].length)
        spd = float(seg["speed_kmh"])
        max_speed_kmh = max(max_speed_kmh, spd)
        travel_min = length_m / (spd * 1000.0 / 60.0)
        cost = travel_min if cost_unit == "minutes" else length_m
        ow = seg["oneway"]
        edge_uid = f"{seg['seg_id']}#r{seg_idx}"
        attrs_fwd = {
            "seg_id": seg["seg_id"],
            "_edge_uid": edge_uid,
            "length_m": length_m,
            "travel_min": travel_min,
            "cost": cost,
            "speed_kmh": spd,
            "fz": seg["fz"],
            "tz": seg["tz"],
            "oneway": ow,
            "coords": coords,
        }
        attrs_rev = {
            **attrs_fwd,
            "fz": seg["tz"],
            "tz": seg["fz"],
            "coords": list(reversed(coords)),
        }
        if ow == "FT":
            G.add_edge(u, v, **attrs_fwd)
            oneway_seg_records.append((edge_uid, str(seg["seg_id"]), u, v, "FT"))
        elif ow == "TF":
            G.add_edge(v, u, **attrs_rev)
            oneway_seg_records.append((edge_uid, str(seg["seg_id"]), v, u, "TF"))
        else:
            G.add_edge(u, v, **attrs_fwd)
            G.add_edge(v, u, **attrs_rev)

    G.graph["max_speed_kmh"] = max_speed_kmh if max_speed_kmh > 0 else float(default_speed_kmh)

    # 4) 连通分量与断头孤岛诊断（按无向视图最大路段数分量为主分量）
    UG = nx.Graph()
    for n in G.nodes():
        UG.add_node(n)
    for u, v, d in G.edges(data=True):
        UG.add_edge(u, v)

    comps = list(nx.connected_components(UG))
    comp_seg_ids: list[set[str]] = []
    node_to_comp: dict[Any, int] = {}
    for cid, cnodes in enumerate(comps):
        for n in cnodes:
            node_to_comp[n] = cid
        comp_seg_ids.append(set())
    for u, _v, d in G.edges(data=True):
        cid = node_to_comp[u]
        comp_seg_ids[cid].add(str(d["seg_id"]))

    main_cid = max(range(len(comps)), key=lambda i: (len(comp_seg_ids[i]), len(comps[i])))
    total_unique_segs = len({s["seg_id"] for s in final_segments})
    main_seg_count = len(comp_seg_ids[main_cid])
    island_edge_ids = sorted(
        sid for cid, sset in enumerate(comp_seg_ids) if cid != main_cid for sid in sset
    )
    island_segments_count = len(island_edge_ids)
    main_ratio = main_seg_count / max(total_unique_segs, 1)
    G.graph["island_segments_count"] = island_segments_count

    # 5) 内建物理不变量校验
    positive_ok = all(
        float(d["length_m"]) > 0.0 and float(d["travel_min"]) > 0.0 and float(d["cost"]) > 0.0
        for _, _, d in G.edges(data=True)
    )
    z_sep_ok = len(elevated_nodes & ground_nodes) == 0
    oneway_ok = True
    for edge_uid, _sid, src_n, dst_n, _ow in oneway_seg_records:
        # 确认该独立有向边 (_edge_uid) 正向边真实存在
        fwd_edges = G.get_edge_data(src_n, dst_n) or {}
        if not any(ed.get("_edge_uid") == edge_uid for ed in fwd_edges.values()):
            oneway_ok = False
            break
        # 闭合环路/立交匝道/短环段吸附到同一 3D 节点（自环）时跳过反向边检查
        if src_n == dst_n:
            continue
        # 校验该独立有向边 (_edge_uid) 绝不存在反向边
        rev_edges = G.get_edge_data(dst_n, src_n) or {}
        if any(ed.get("_edge_uid") == edge_uid for ed in rev_edges.values()):
            oneway_ok = False
            break

    invariants = [
        InvariantCheck(
            name="positive_edge_costs",
            passed=positive_ok,
            severity="blocking",
            blocking_code="CONSERVATION_OR_AREA_VIOLATION",
            measured=positive_ok,
        ),
        InvariantCheck(
            name="z_level_separation_preserved",
            passed=z_sep_ok,
            severity="blocking",
            blocking_code="TOPOLOGY_OVERLAP_UNHANDLED",
            claimed="0 shared ground/elevated nodes",
            measured=len(elevated_nodes & ground_nodes),
            detail=f"overpass_crossings_respected={len(overpass_pairs)}",
        ),
        InvariantCheck(
            name="oneway_direction_enforced",
            passed=oneway_ok,
            severity="blocking",
            blocking_code="TOPOLOGY_OVERLAP_UNHANDLED",
            claimed=len(oneway_seg_records),
            measured=oneway_ok,
        ),
        InvariantCheck(
            name="connectivity_audited",
            passed=bool(0.0 < main_ratio <= 1.0 and island_segments_count >= 0),
            severity="blocking",
            blocking_code="TOPOLOGY_OVERLAP_UNHANDLED",
            measured=round(main_ratio, 6),
            detail=f"components={len(comps)}, main_ratio={main_ratio:.4f}, islands={island_segments_count}",
        ),
    ]

    diagnostics: dict[str, Any] = {
        "crs": crs_str,
        "was_reprojected": was_reprojected,
        "cost_unit": cost_unit,
        "node_count": int(G.number_of_nodes()),
        "directed_edge_count": int(G.number_of_edges()),
        "segment_count": total_unique_segs,
        "max_speed_kmh": round(float(G.graph["max_speed_kmh"]), 3),
        "respect_z_level": has_z_active,
        "respect_oneway": has_oneway_active,
        "overpass_crossings_respected": len(overpass_pairs),
        "same_z_crossings_detected": same_z_crossings,
        "oneway_segments_count": len(oneway_seg_records),
        "self_loop_segments_count": self_loop_segments_count,
        "duplicate_seg_id_count": duplicate_seg_id_count,
        "component_count": len(comps),
        "main_component_edge_ratio": round(main_ratio, 6),
        "island_segments_count": island_segments_count,
        "island_edge_ids": island_edge_ids[:100],
    }

    outputs: dict[str, str] = {}
    if out_graph_path is not None:
        gp = Path(out_graph_path)
        if gp.suffix.lower() in {".pkl", ".pickle"}:
            _serialize_graph_pickle(G, gp)
        else:
            _serialize_graph_json(G, gp)
        outputs["graph"] = normalize_output_path(gp, ws)
    if out_diag_json is not None:
        dp = Path(out_diag_json)
        dp.parent.mkdir(parents=True, exist_ok=True)
        dp.write_text(json.dumps(diagnostics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        outputs["diagnostics"] = normalize_output_path(dp, ws)

    res = PrimitiveResult(
        ok=True,
        primitive_id="c2.build_clean_road_network",
        family="C2",
        engine_used="networkx",
        outputs=outputs,
        diagnostics=diagnostics,
        invariants_checked=invariants,
        provenance_ops=[
            {
                "op": "build_clean_road_network",
                "src_path": normalize_output_path(rp, ws),
                "dst_path": outputs.get("graph", ""),
                "target_crs": crs_str,
                "domain_facts": {
                    "network_params": {
                        "respect_z_level": has_z_active,
                        "respect_oneway": has_oneway_active,
                        "island_segments_detected": island_segments_count,
                        "overpass_crossings_respected": len(overpass_pairs),
                    }
                },
            }
        ],
    )
    res._graph = G  # type: ignore[attr-defined]
    return res


# ===================================================================== (2) isochrone_service_area


@primitive_entry("c2.isochrone_service_area", "C2", default_engine="networkx")
def isochrone_service_area(
    network_or_roads: Any,
    facilities_path: str | Path,
    *,
    cutoffs: Sequence[float] = (10.0,),
    cost_unit: Literal["minutes", "meters"] = "minutes",
    demands_path: str | Path | None = None,
    demand_id_field: str | None = None,
    demand_weight_field: str | None = None,
    snap_max_m: float = 200.0,
    demand_access_max_m: float = 200.0,
    prefer_ground_z: bool = True,
    direction: Literal["from_facility", "to_facility"] = "from_facility",
    out_demands_vector: str | Path | None = None,
    out_isochrone_vector: str | Path | None = None,
    out_diag_json: str | Path | None = None,
    network_kwargs: Mapping[str, Any] | None = None,
    cross_check: bool = False,
    workspace: str | Path | None = None,
) -> PrimitiveResult:
    """多源 Dijkstra 等时圈与服务区覆盖分析（支持沿线插值截断、3D 地面优先吸附与光锥校验）。"""
    try:
        import geopandas as gpd
        import networkx as nx
        import numpy as np
        from scipy.sparse import csr_matrix
        from scipy.sparse.csgraph import dijkstra as csgraph_dijkstra
        from scipy.spatial import cKDTree
        from shapely.geometry import LineString, Point
        from shapely.ops import substring, unary_union
        from shapely.validation import make_valid
    except ModuleNotFoundError as exc:
        return missing_dependency_result("c2.isochrone_service_area", "C2", [getattr(exc, "name", None) or "networkx"])

    ws = resolve_workspace(workspace)
    fac_p = _resolve_input_path(facilities_path, ws)
    if not fac_p.is_file():
        return PrimitiveResult(
            ok=False,
            primitive_id="c2.isochrone_service_area",
            family="C2",
            engine_used="networkx",
            error={"type": "FileNotFoundError", "message": f"设施文件不存在: {fac_p}"},
        )

    sorted_cutoffs = sorted({float(c) for c in cutoffs if float(c) > 0})
    if not sorted_cutoffs:
        return PrimitiveResult(
            ok=False,
            primitive_id="c2.isochrone_service_area",
            family="C2",
            engine_used="networkx",
            error={"type": "ValueError", "message": "cutoffs 必须至少包含一个正阈值"},
        )
    max_cutoff = sorted_cutoffs[-1]

    G, net_meta = _resolve_graph(
        network_or_roads, cost_unit=cost_unit, network_kwargs=network_kwargs, workspace=ws
    )
    crs_str = str(G.graph.get("crs") or net_meta.get("crs") or "")
    max_speed_kmh = float(G.graph.get("max_speed_kmh") or net_meta.get("max_speed_kmh") or 60.0)

    fac_gdf, fac_id_col = _read_points_layer(fac_p, crs_str or None)
    fac_pts = [
        (float(g.x), float(g.y)) if g.geom_type == "Point" else (float(g.centroid.x), float(g.centroid.y))
        for g in fac_gdf.geometry
    ]
    snapped_facs = _snap_points_to_graph(
        fac_pts, G, max_dist_m=float(snap_max_m), prefer_ground_z=bool(prefer_ground_z)
    )
    source_nodes: list[Any] = []
    routed_fac_xy: list[tuple[float, float]] = []
    unrouted_facs: list[str] = []
    warnings_list: list[str] = []

    for idx_f, ((nkey, sdist), xy) in enumerate(zip(snapped_facs, fac_pts)):
        fid = str(fac_gdf.iloc[idx_f][fac_id_col])
        if nkey is None:
            unrouted_facs.append(fid)
        else:
            source_nodes.append(nkey)
            routed_fac_xy.append(xy)
    if unrouted_facs:
        warnings_list.append(f"{len(unrouted_facs)} 个设施超过 snap_max_m={snap_max_m}m 无法吸附至路网: {unrouted_facs[:10]}")
    if not source_nodes:
        return PrimitiveResult(
            ok=False,
            primitive_id="c2.isochrone_service_area",
            family="C2",
            engine_used="networkx",
            error={"type": "NoRoutedFacilities", "message": "没有任何设施吸附到有效路网节点"},
        )

    # 压缩平行边为最小阻抗简单有向图用于最短路
    G_simple = nx.DiGraph()
    for n, nd in G.nodes(data=True):
        G_simple.add_node(n, **nd)
    for u, v, ed in G.edges(data=True):
        c = float(ed["cost"])
        if G_simple.has_edge(u, v):
            if c < G_simple[u][v]["cost"]:
                G_simple[u][v]["cost"] = c
        else:
            G_simple.add_edge(u, v, cost=c)

    G_eff = G_simple.reverse(copy=False) if direction == "to_facility" else G_simple
    unique_sources = list(dict.fromkeys(source_nodes))
    node_dist: dict[Any, float] = nx.multi_source_dijkstra_path_length(
        G_eff, unique_sources, cutoff=max_cutoff, weight="cost"
    )

    # 沿线精确插值截断并构建各阈值等时圈面
    iso_rows: list[dict[str, Any]] = []
    iso_geoms: list[Any] = []
    buf_m = min(max(float(demand_access_max_m) * 0.25, 25.0), 100.0)
    prev_poly = None

    def _edge_iter():
        if direction == "to_facility":
            for u, v, ed in G.edges(data=True):
                coords = list(reversed(ed.get("coords") or []))
                yield v, u, ed, coords
        else:
            for u, v, ed in G.edges(data=True):
                coords = list(ed.get("coords") or [])
                yield u, v, ed, coords

    cutoff_summary: dict[str, dict[str, Any]] = {}
    for c_val in sorted_cutoffs:
        segs_at_c: list[Any] = []
        for u, _v, ed, coords in _edge_iter():
            du = node_dist.get(u)
            if du is None or du > c_val + 1e-12:
                continue
            c_edge = float(ed["cost"])
            if len(coords) < 2:
                continue
            line = LineString(coords)
            if du + c_edge <= c_val + 1e-12:
                segs_at_c.append(line)
            else:
                frac = max(0.0, min(1.0, (c_val - du) / max(c_edge, 1e-12)))
                if frac > 1e-6:
                    sub = substring(line, 0.0, frac * line.length)
                    if not sub.is_empty:
                        segs_at_c.append(sub)
        if segs_at_c:
            poly = make_valid(unary_union([g.buffer(buf_m) for g in segs_at_c]))
        else:
            pts_src = [Point(G.nodes[n]["x"], G.nodes[n]["y"]).buffer(buf_m) for n in unique_sources]
            poly = make_valid(unary_union(pts_src))
        if prev_poly is not None:
            poly = make_valid(unary_union([prev_poly, poly]))
        prev_poly = poly
        area_km2 = float(poly.area) / 1e6
        iso_rows.append({"cutoff": c_val, "cost_unit": cost_unit, "area_km2": round(area_km2, 6)})
        iso_geoms.append(poly)
        cutoff_summary[f"{c_val:g}"] = {
            "cutoff": c_val,
            "reachable_nodes": sum(1 for d in node_dist.values() if d <= c_val + 1e-12),
            "area_km2": round(area_km2, 6),
        }

    outputs: dict[str, str] = {}
    if out_isochrone_vector is not None:
        iso_p = Path(out_isochrone_vector)
        iso_gdf = gpd.GeoDataFrame(iso_rows, geometry=iso_geoms, crs=crs_str or None)
        _write_vector(iso_gdf, iso_p)
        outputs["isochrones"] = normalize_output_path(iso_p, ws)

    # 需求点覆盖计算（地面优先过滤，防止高架正下方地面需求非法下穿高架）
    lightcone_ok = True
    no_neg_ok = True
    max_lightcone_violation_m = 0.0
    max_speed_m_per_unit = (max_speed_kmh * 1000.0 / 60.0) if cost_unit == "minutes" else 1.0
    lightcone_bound_m = max_cutoff * max_speed_m_per_unit + float(snap_max_m) + float(demand_access_max_m) + 1.0

    if demands_path is not None:
        dem_p = _resolve_input_path(demands_path, ws)
        if not dem_p.is_file():
            return PrimitiveResult(
                ok=False,
                primitive_id="c2.isochrone_service_area",
                family="C2",
                engine_used="networkx",
                error={"type": "FileNotFoundError", "message": f"需求点文件不存在: {dem_p}"},
            )
        dem_gdf, res_dem_id = _read_points_layer(dem_p, crs_str or None, id_field=demand_id_field)
        w_col = _find_col([c for c in dem_gdf.columns if c != "geometry"], demand_weight_field, ("pop", "population", "weight", "demand"))

        # 构建可达点采样池（所有可达节点 + 沿可达边等距插值点，按 prefer_ground_z 过滤高架层）
        sample_xy: list[tuple[float, float]] = []
        sample_cost: list[float] = []
        has_ground_reachable = any(int(G.nodes[n].get("z", 0)) == 0 for n in node_dist)

        for n, d_val in node_dist.items():
            nz = int(G.nodes[n].get("z", 0))
            if prefer_ground_z and has_ground_reachable and nz != 0:
                continue
            sample_xy.append((float(G.nodes[n]["x"]), float(G.nodes[n]["y"])))
            sample_cost.append(float(d_val))

        for u, _v, ed, coords in _edge_iter():
            du = node_dist.get(u)
            if du is None or du > max_cutoff + 1e-12:
                continue
            if prefer_ground_z and has_ground_reachable and (int(ed.get("fz", 0)) != 0 and int(ed.get("tz", 0)) != 0):
                continue
            c_edge = float(ed["cost"])
            if len(coords) < 2:
                continue
            line = LineString(coords)
            usable = min(1.0, (max_cutoff - du) / max(c_edge, 1e-12))
            if usable <= 0.0:
                continue
            n_sub = max(2, min(12, int(math.ceil((line.length * usable) / max(float(demand_access_max_m) * 0.5, 25.0)))))
            for k_i in range(1, n_sub + 1):
                frac = usable * (k_i / n_sub)
                pt = line.interpolate(frac * line.length)
                sample_xy.append((float(pt.x), float(pt.y)))
                sample_cost.append(du + frac * c_edge)

        sample_arr = np.array(sample_xy, dtype=np.float64) if sample_xy else np.empty((0, 2), dtype=np.float64)
        sample_tree = cKDTree(sample_arr) if len(sample_arr) > 0 else None
        fac_tree = cKDTree(np.array(routed_fac_xy, dtype=np.float64))

        dem_out = dem_gdf.copy()
        travel_costs: list[float | None] = []
        cov_cols: dict[str, list[int]] = {f"covered_{c:g}": [] for c in sorted_cutoffs}

        for idx_d, row in dem_out.iterrows():
            g = row.geometry
            pt = g if g.geom_type == "Point" else g.centroid
            dx, dy = float(pt.x), float(pt.y)
            best_t: float | None = None
            if sample_tree is not None:
                cand_idxs = sample_tree.query_ball_point([dx, dy], r=float(demand_access_max_m))
                if cand_idxs:
                    # 吸附至最近可达路网点（防止在接入半径内提前“瞬移”抄近道，同距取最低阻抗）
                    dists_c = np.hypot(sample_arr[cand_idxs, 0] - dx, sample_arr[cand_idxs, 1] - dy)
                    min_d = float(np.min(dists_c))
                    nearest_cands = [cand_idxs[k_i] for k_i, dc in enumerate(dists_c) if float(dc) <= min_d + 1e-6]
                    best_t = min(sample_cost[ci] for ci in nearest_cands)
            travel_costs.append(round(best_t, 6) if best_t is not None else None)
            if best_t is not None and best_t < -1e-9:
                no_neg_ok = False
            if best_t is not None and best_t <= max_cutoff + 1e-9:
                euclid_d, _ = fac_tree.query([dx, dy])
                if float(euclid_d) > lightcone_bound_m:
                    lightcone_ok = False
                    max_lightcone_violation_m = max(max_lightcone_violation_m, float(euclid_d) - lightcone_bound_m)
            for c_val in sorted_cutoffs:
                cov_cols[f"covered_{c_val:g}"].append(1 if (best_t is not None and best_t <= c_val + 1e-9) else 0)

        dem_out["travel_cost"] = travel_costs
        for cname, vals in cov_cols.items():
            dem_out[cname] = np.asarray(vals, dtype=np.int32)

        weights_arr = (
            np.asarray(dem_out[w_col].fillna(0.0), dtype=np.float64)
            if w_col is not None
            else np.ones(len(dem_out), dtype=np.float64)
        )
        total_weight = float(np.sum(weights_arr))
        for c_val in sorted_cutoffs:
            mask_c = np.array(cov_cols[f"covered_{c_val:g}"], dtype=bool)
            cov_cnt = int(np.count_nonzero(mask_c))
            cov_w = float(np.sum(weights_arr[mask_c]))
            cutoff_summary[f"{c_val:g}"].update(
                {
                    "covered_demands": cov_cnt,
                    "total_demands": len(dem_out),
                    "covered_weight": round(cov_w, 4),
                    "total_weight": round(total_weight, 4),
                    "covered_weight_ratio": round(cov_w / max(total_weight, 1e-9), 6),
                }
            )
        if out_demands_vector is not None:
            dp_v = Path(out_demands_vector)
            _write_vector(dem_out, dp_v)
            outputs["demands"] = normalize_output_path(dp_v, ws)

    # 单调性不变量校验
    mono_ok = True
    prev_area = -1.0
    prev_cnt = -1
    prev_w = -1.0
    for c_val in sorted_cutoffs:
        cs = cutoff_summary[f"{c_val:g}"]
        if cs["area_km2"] + 1e-9 < prev_area:
            mono_ok = False
        prev_area = cs["area_km2"]
        if "covered_demands" in cs:
            if cs["covered_demands"] < prev_cnt or cs["covered_weight"] + 1e-9 < prev_w:
                mono_ok = False
            prev_cnt = cs["covered_demands"]
            prev_w = cs["covered_weight"]

    invariants = [
        InvariantCheck(
            name="cutoff_monotonicity",
            passed=mono_ok,
            severity="blocking",
            blocking_code="CONSERVATION_OR_AREA_VIOLATION",
            measured=mono_ok,
        ),
        InvariantCheck(
            name="network_within_euclidean_lightcone",
            passed=lightcone_ok,
            severity="blocking",
            blocking_code="CONSERVATION_OR_AREA_VIOLATION",
            claimed=round(lightcone_bound_m, 2),
            measured=round(max_lightcone_violation_m, 3),
            detail="" if lightcone_ok else f"超光锥距离违例 {max_lightcone_violation_m:.2f}m（疑似速度或时间单位换算错）",
        ),
        InvariantCheck(
            name="no_negative_travel_time",
            passed=no_neg_ok,
            severity="blocking",
            blocking_code="CONSERVATION_OR_AREA_VIOLATION",
            measured=no_neg_ok,
        ),
    ]

    # 双引擎独立交叉校验：scipy.sparse.csgraph.dijkstra
    cc = CrossCheckReport(enabled=bool(cross_check), tolerance=1e-6)
    if cross_check:
        all_nodes = list(G_eff.nodes())
        idx_map = {n: i for i, n in enumerate(all_nodes)}
        rows_sp: list[int] = []
        cols_sp: list[int] = []
        vals_sp: list[float] = []
        for u, v, ed in G_eff.edges(data=True):
            rows_sp.append(idx_map[u])
            cols_sp.append(idx_map[v])
            vals_sp.append(float(ed["cost"]))
        n_tot = len(all_nodes)
        mat = csr_matrix((vals_sp, (rows_sp, cols_sp)), shape=(n_tot, n_tot), dtype=np.float64)
        src_idxs = [idx_map[n] for n in unique_sources]
        cs_dists = csgraph_dijkstra(mat, directed=True, indices=src_idxs, min_only=True, limit=max_cutoff)

        max_abs = 0.0
        mismatch_nodes = 0
        for n, ni in idx_map.items():
            d_nx = node_dist.get(n)
            d_sp = float(cs_dists[ni])
            in_nx = d_nx is not None and d_nx <= max_cutoff + 1e-9
            in_sp = math.isfinite(d_sp) and d_sp <= max_cutoff + 1e-9
            if in_nx != in_sp:
                # 边界容差过滤
                if in_nx and d_nx > max_cutoff - 1e-7:
                    continue
                if in_sp and d_sp > max_cutoff - 1e-7:
                    continue
                mismatch_nodes += 1
            elif in_nx and in_sp:
                max_abs = max(max_abs, abs(float(d_nx) - d_sp))
        cc = CrossCheckReport(
            enabled=True,
            primary_engine="networkx",
            secondary_engine="scipy_pure",
            metric_name="dijkstra_node_distances",
            primary_value=len(node_dist),
            secondary_value=int(np.count_nonzero(np.isfinite(cs_dists))),
            max_rel_diff=round(max_abs / max(max_cutoff, 1e-9), 10),
            max_abs_diff=float(max_abs),
            tolerance=1e-6,
            passed=bool(mismatch_nodes == 0 and max_abs <= 1e-6),
            detail=f"max_abs_diff={max_abs:.2e}, mismatch_nodes={mismatch_nodes}",
        )

    diagnostics: dict[str, Any] = {
        "cost_unit": cost_unit,
        "direction": direction,
        "cutoffs": sorted_cutoffs,
        "routed_facilities": len(routed_fac_xy),
        "unrouted_facilities": unrouted_facs,
        "reachable_nodes_total": len(node_dist),
        "cutoffs_summary": cutoff_summary,
        "respect_z_level": bool(G.graph.get("respect_z_level", False)),
        "respect_oneway": bool(G.graph.get("respect_oneway", False)),
        **(
            {"demands_fields": ["travel_cost", *(f"covered_{c:g}" for c in sorted_cutoffs)]}
            if demands_path is not None
            else {}
        ),
    }
    if out_diag_json is not None:
        dj = Path(out_diag_json)
        dj.parent.mkdir(parents=True, exist_ok=True)
        dj.write_text(json.dumps(diagnostics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        outputs["diagnostics"] = normalize_output_path(dj, ws)

    return PrimitiveResult(
        ok=True,
        primitive_id="c2.isochrone_service_area",
        family="C2",
        engine_used="networkx",
        cross_check=cc,
        outputs=outputs,
        diagnostics=diagnostics,
        invariants_checked=invariants,
        provenance_ops=[
            {
                "op": "isochrone_service_area",
                "dst_path": outputs.get("isochrones") or outputs.get("demands") or "",
                "domain_facts": {
                    "network_params": {
                        "respect_z_level": bool(G.graph.get("respect_z_level", False)),
                        "respect_oneway": bool(G.graph.get("respect_oneway", False)),
                        "cutoffs": sorted_cutoffs,
                    }
                },
            }
        ],
        warnings=warnings_list,
    )


# ===================================================================== (3) e2sfca_accessibility


def _decay_weight(
    dist: float,
    threshold: float,
    decay: Literal["gaussian", "step", "linear", "power"],
    gaussian_beta: float | None,
    step_zones: Sequence[tuple[float, float]] | None,
) -> float:
    if dist < 0.0 or dist > threshold + 1e-12:
        return 0.0
    if decay == "gaussian":
        beta = float(gaussian_beta) if (gaussian_beta is not None and float(gaussian_beta) > 0) else (
            -(threshold * threshold) / (2.0 * math.log(0.01))
        )
        return float(math.exp(-(dist * dist) / (2.0 * beta)))
    if decay == "linear":
        return max(0.0, 1.0 - dist / max(threshold, 1e-12))
    if decay == "power":
        return float((1.0 + dist) ** (-1.5))
    # step
    zones = sorted(step_zones, key=lambda x: float(x[0])) if step_zones else [
        (threshold / 3.0, 1.0),
        (2.0 * threshold / 3.0, 0.68),
        (threshold, 0.22),
    ]
    for upper, w in zones:
        if dist <= float(upper) + 1e-12:
            return float(w)
    return 0.0


@primitive_entry("c2.e2sfca_accessibility", "C2", default_engine="scipy_pure")
def e2sfca_accessibility(
    supply_path: str | Path,
    demand_path: str | Path,
    *,
    supply_capacity_field: str,
    demand_weight_field: str,
    supply_id_field: str | None = None,
    demand_id_field: str | None = None,
    od_matrix: str | Path | None = None,
    network_or_roads: Any | None = None,
    threshold: float = 30.0,
    decay: Literal["gaussian", "step", "linear", "power"] = "gaussian",
    gaussian_beta: float | None = None,
    step_zones: Sequence[tuple[float, float]] | None = None,
    underserved_quantile: float = 0.10,
    out_demand_vector: str | Path | None = None,
    out_diag_json: str | Path | None = None,
    conservation_tol: float = 1e-3,
    cross_check: bool = False,
    workspace: str | Path | None = None,
) -> PrimitiveResult:
    """增强两步移动搜索法（E2SFCA），内置严格供需加权恒等式 sum(P_j * A_j) == sum(S_k) 硬检验。"""
    try:
        import geopandas as gpd
        import networkx as nx
        import numpy as np
        import pandas as pd
        from scipy.sparse import csr_matrix
        from scipy.spatial import cKDTree
    except ModuleNotFoundError as exc:
        return missing_dependency_result("c2.e2sfca_accessibility", "C2", [getattr(exc, "name", None) or "scipy"])

    ws = resolve_workspace(workspace)
    sp_p = _resolve_input_path(supply_path, ws)
    dp_p = _resolve_input_path(demand_path, ws)
    if not sp_p.is_file() or not dp_p.is_file():
        return PrimitiveResult(
            ok=False,
            primitive_id="c2.e2sfca_accessibility",
            family="C2",
            engine_used="scipy_pure",
            error={"type": "FileNotFoundError", "message": f"供给或需求文件不存在: {sp_p}, {dp_p}"},
        )

    warnings_list: list[str] = []
    G = None
    crs_str = ""
    if network_or_roads is not None and od_matrix is None:
        G, net_meta = _resolve_graph(network_or_roads, cost_unit="minutes", workspace=ws)
        crs_str = str(G.graph.get("crs") or net_meta.get("crs") or "")

    sup_gdf, sup_id_col = _read_points_layer(sp_p, crs_str or None, id_field=supply_id_field)
    dem_gdf, dem_id_col = _read_points_layer(dp_p, crs_str or (_crs_to_str(sup_gdf.crs) if sup_gdf.crs is not None else None), id_field=demand_id_field)

    if supply_capacity_field not in sup_gdf.columns:
        return PrimitiveResult(
            ok=False,
            primitive_id="c2.e2sfca_accessibility",
            family="C2",
            engine_used="scipy_pure",
            error={"type": "KeyError", "message": f"供给图层缺少容量字段 {supply_capacity_field!r}"},
        )
    if demand_weight_field not in dem_gdf.columns:
        return PrimitiveResult(
            ok=False,
            primitive_id="c2.e2sfca_accessibility",
            family="C2",
            engine_used="scipy_pure",
            error={"type": "KeyError", "message": f"需求图层缺少权重字段 {demand_weight_field!r}"},
        )

    sup_ids = [str(v) for v in sup_gdf[sup_id_col].tolist()]
    dem_ids = [str(v) for v in dem_gdf[dem_id_col].tolist()]
    sup_id_to_i = {sid: i for i, sid in enumerate(sup_ids)}
    dem_id_to_j = {did: j for j, did in enumerate(dem_ids)}

    S = np.asarray(pd.to_numeric(sup_gdf[supply_capacity_field], errors="coerce").fillna(0.0), dtype=np.float64)
    P = np.asarray(pd.to_numeric(dem_gdf[demand_weight_field], errors="coerce").fillna(0.0), dtype=np.float64)
    n_s, n_d = len(S), len(P)

    eff_beta = (
        float(gaussian_beta)
        if (decay == "gaussian" and gaussian_beta is not None and float(gaussian_beta) > 0)
        else (-(float(threshold) ** 2) / (2.0 * math.log(0.01)) if decay == "gaussian" else None)
    )

    # 1) 构建 OD 阻抗对 (s_idx, d_idx, cost)
    od_pairs: list[tuple[int, int, float]] = []
    od_source = "od_matrix"
    if od_matrix is not None:
        if isinstance(od_matrix, (str, Path)):
            od_p = _resolve_input_path(od_matrix, ws)
            if od_p.suffix.lower() == ".json":
                od_df = pd.DataFrame(json.loads(od_p.read_text(encoding="utf-8")))
            else:
                od_df = pd.read_csv(od_p)
        elif isinstance(od_matrix, pd.DataFrame):
            od_df = od_matrix
        else:
            od_df = pd.DataFrame(od_matrix)
        c_s = _find_col(od_df.columns, None, ("supply_id", "origin_id", "from_id", "facility_id", "source_id", "o"))
        c_d = _find_col(od_df.columns, None, ("demand_id", "dest_id", "destination_id", "to_id", "target_id", "d"))
        c_c = _find_col(od_df.columns, None, ("cost", "travel_min", "travel_time", "time_min", "distance", "dist", "impedance"))
        if c_s is None or c_d is None or c_c is None:
            return PrimitiveResult(
                ok=False,
                primitive_id="c2.e2sfca_accessibility",
                family="C2",
                engine_used="scipy_pure",
                error={"type": "ValueError", "message": f"OD 矩阵缺少起终点或阻抗列，当前列: {list(od_df.columns)}"},
            )
        for r_s, r_d, r_c in zip(od_df[c_s], od_df[c_d], od_df[c_c]):
            si = sup_id_to_i.get(str(r_s))
            dj = dem_id_to_j.get(str(r_d))
            if si is None or dj is None:
                continue
            try:
                cv = float(r_c)
            except (TypeError, ValueError):
                continue
            if math.isfinite(cv) and 0.0 <= cv <= float(threshold) + 1e-12:
                od_pairs.append((si, dj, cv))
    elif G is not None:
        od_source = "road_network"
        G_simple = nx.DiGraph()
        for n, nd in G.nodes(data=True):
            G_simple.add_node(n, **nd)
        for u, v, ed in G.edges(data=True):
            c = float(ed["cost"])
            if not G_simple.has_edge(u, v) or c < G_simple[u][v]["cost"]:
                G_simple.add_edge(u, v, cost=c)

        sup_xy = [(float(g.centroid.x), float(g.centroid.y)) for g in sup_gdf.geometry]
        dem_xy = [(float(g.centroid.x), float(g.centroid.y)) for g in dem_gdf.geometry]
        snap_radius = max(500.0, float(threshold) * 100.0)
        sup_snapped = _snap_points_to_graph(sup_xy, G, max_dist_m=snap_radius, prefer_ground_z=True)
        dem_snapped = _snap_points_to_graph(dem_xy, G, max_dist_m=snap_radius, prefer_ground_z=True)

        dem_by_node: dict[Any, list[int]] = {}
        for j, (nkey, _sd) in enumerate(dem_snapped):
            if nkey is not None:
                dem_by_node.setdefault(nkey, []).append(j)

        for i, (s_node, _sd) in enumerate(sup_snapped):
            if s_node is None:
                continue
            dists = nx.single_source_dijkstra_path_length(G_simple, s_node, cutoff=float(threshold), weight="cost")
            for nkey, d_val in dists.items():
                for j in dem_by_node.get(nkey, ()):
                    od_pairs.append((i, j, float(d_val)))
    else:
        od_source = "euclidean_fallback"
        warnings_list.append("未提供 od_matrix 或 network_or_roads，已显式回退欧氏直线距离计算 OD（非真实路网）。")
        sup_gdf, _, _ = _ensure_metric_gdf(sup_gdf)
        dem_gdf = dem_gdf.to_crs(sup_gdf.crs) if (sup_gdf.crs is not None and dem_gdf.crs != sup_gdf.crs) else dem_gdf
        sup_xy = np.array([[float(g.centroid.x), float(g.centroid.y)] for g in sup_gdf.geometry], dtype=np.float64)
        dem_xy = np.array([[float(g.centroid.x), float(g.centroid.y)] for g in dem_gdf.geometry], dtype=np.float64)
        tree_d = cKDTree(dem_xy)
        for i in range(n_s):
            idxs = tree_d.query_ball_point(sup_xy[i], r=float(threshold))
            for j in idxs:
                dist = float(np.linalg.norm(sup_xy[i] - dem_xy[j]))
                od_pairs.append((i, int(j), dist))

    # 2) 主引擎：scipy.sparse 矩阵运算 E2SFCA
    # 若存在重复 (si, dj) 取最小阻抗
    best_od: dict[tuple[int, int], float] = {}
    for si, dj, cv in od_pairs:
        prev = best_od.get((si, dj))
        if prev is None or cv < prev:
            best_od[(si, dj)] = cv

    rows_w: list[int] = []
    cols_w: list[int] = []
    vals_w: list[float] = []
    for (si, dj), cv in best_od.items():
        wv = _decay_weight(cv, float(threshold), decay, eff_beta, step_zones)
        if wv > 0.0:
            rows_w.append(si)
            cols_w.append(dj)
            vals_w.append(wv)

    W_csr = csr_matrix((vals_w, (rows_w, cols_w)), shape=(n_s, n_d), dtype=np.float64)
    D_k = np.asarray(W_csr @ P, dtype=np.float64).ravel()
    reached_mask = D_k > 0.0
    R_k = np.zeros(n_s, dtype=np.float64)
    R_k[reached_mask] = S[reached_mask] / D_k[reached_mask]
    A_j = np.asarray(W_csr.T @ R_k, dtype=np.float64).ravel()

    unreached_supply_ids = [sup_ids[i] for i in range(n_s) if not reached_mask[i]]
    reached_supply_total = float(np.sum(S[reached_mask]))
    total_supply = float(np.sum(S))
    total_demand = float(np.sum(P))
    weighted_access_total = float(np.dot(P, A_j))
    cons_rel_err = abs(weighted_access_total - reached_supply_total) / max(reached_supply_total, 1e-9)
    weighted_mean_access = weighted_access_total / max(total_demand, 1e-9)
    theoretical_mean_access = reached_supply_total / max(total_demand, 1e-9)

    # 低可达盲区识别（均匀分布不误标盲区）
    a_span = float(np.max(A_j) - np.min(A_j)) if n_d > 0 else 0.0
    if n_d == 0 or a_span <= 1e-12:
        underserved_flags = [False] * n_d
        q_thresh = float(np.min(A_j)) if n_d > 0 else 0.0
    else:
        n_bottom = max(1, int(math.floor(n_d * float(underserved_quantile) + 1e-9)))
        order_asc = np.argsort(A_j, kind="mergesort")
        q_thresh = float(A_j[order_asc[n_bottom - 1]])
        underserved_flags = [bool(A_j[j] <= q_thresh + 1e-12) for j in range(n_d)]

    underserved_ids = [dem_ids[j] for j, flg in enumerate(underserved_flags) if flg]

    outputs: dict[str, str] = {}
    if out_demand_vector is not None:
        out_df = dem_gdf.copy()
        out_df["access_idx"] = np.round(A_j, 8)
        out_df["underserved_flag"] = underserved_flags
        dv_p = Path(out_demand_vector)
        _write_vector(out_df, dv_p)
        outputs["demands"] = normalize_output_path(dv_p, ws)

    # 3) 内建数学恒等式不变量
    non_neg_ok = bool(np.all(np.isfinite(A_j)) and (n_d == 0 or float(np.min(A_j)) >= -1e-12))
    cons_ok = bool(cons_rel_err <= float(conservation_tol))
    invariants = [
        InvariantCheck(
            name="e2sfca_supply_demand_conservation",
            passed=cons_ok,
            severity="blocking",
            blocking_code="CONSERVATION_OR_AREA_VIOLATION",
            claimed=round(reached_supply_total, 6),
            measured=round(weighted_access_total, 6),
            tol=float(conservation_tol),
            detail=f"sum(P_j*A_j)={weighted_access_total:.6f} vs sum(S_reached)={reached_supply_total:.6f} (rel_err={cons_rel_err:.2e})",
        ),
        InvariantCheck(
            name="accessibility_non_negative",
            passed=non_neg_ok,
            severity="blocking",
            blocking_code="CONSERVATION_OR_AREA_VIOLATION",
            measured=float(np.min(A_j)) if n_d > 0 else 0.0,
        ),
    ]

    # 4) 双引擎独立交叉校验：显式双层字典循环
    cc = CrossCheckReport(enabled=bool(cross_check), tolerance=1e-10)
    if cross_check:
        w_dict: dict[int, list[tuple[int, float]]] = {}
        for si, dj, wv in zip(rows_w, cols_w, vals_w):
            w_dict.setdefault(si, []).append((dj, wv))
        r_loop = [0.0] * n_s
        for si, pairs in w_dict.items():
            dk = sum(float(P[dj]) * wv for dj, wv in pairs)
            if dk > 0.0:
                r_loop[si] = float(S[si]) / dk
        a_loop = [0.0] * n_d
        for si, pairs in w_dict.items():
            rk = r_loop[si]
            if rk > 0.0:
                for dj, wv in pairs:
                    a_loop[dj] += rk * wv
        a_loop_arr = np.asarray(a_loop, dtype=np.float64)
        max_abs = float(np.max(np.abs(A_j - a_loop_arr))) if n_d > 0 else 0.0
        scale = max(float(np.max(np.abs(A_j))) if n_d > 0 else 0.0, 1e-12)
        max_rel = max_abs / scale
        cc = CrossCheckReport(
            enabled=True,
            primary_engine="scipy_pure",
            secondary_engine="python_loop",
            metric_name="e2sfca_access_idx",
            primary_value=round(weighted_access_total, 8),
            secondary_value=round(float(np.dot(P, a_loop_arr)), 8),
            max_rel_diff=float(max_rel),
            max_abs_diff=float(max_abs),
            tolerance=1e-10,
            passed=bool(max_rel <= 1e-10),
            detail=f"sparse vs loop max_rel_diff={max_rel:.2e}",
        )

    diagnostics: dict[str, Any] = {
        "od_source": od_source,
        "od_pairs_used": len(vals_w),
        "threshold": float(threshold),
        "decay": decay,
        "gaussian_beta": round(float(eff_beta), 6) if eff_beta is not None else None,
        "supply_count": n_s,
        "demand_count": n_d,
        "total_supply": round(total_supply, 4),
        "reached_supply_total": round(reached_supply_total, 4),
        "unreached_supply_ids": unreached_supply_ids,
        "total_demand": round(total_demand, 4),
        "weighted_access_total": round(weighted_access_total, 6),
        "conservation_rel_err": float(cons_rel_err),
        "weighted_mean_access": round(weighted_mean_access, 8),
        "theoretical_mean_access": round(theoretical_mean_access, 8),
        "access_min": round(float(np.min(A_j)), 8) if n_d > 0 else 0.0,
        "access_median": round(float(np.median(A_j)), 8) if n_d > 0 else 0.0,
        "access_max": round(float(np.max(A_j)), 8) if n_d > 0 else 0.0,
        "underserved_quantile": float(underserved_quantile),
        "underserved_threshold": round(q_thresh, 8),
        "underserved_ids": underserved_ids,
        "accessibility_by_id": {dem_ids[j]: round(float(A_j[j]), 8) for j in range(n_d)},
    }
    if out_diag_json is not None:
        dj = Path(out_diag_json)
        dj.parent.mkdir(parents=True, exist_ok=True)
        dj.write_text(json.dumps(diagnostics, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        outputs["diagnostics"] = normalize_output_path(dj, ws)

    return PrimitiveResult(
        ok=True,
        primitive_id="c2.e2sfca_accessibility",
        family="C2",
        engine_used="scipy_pure",
        cross_check=cc,
        outputs=outputs,
        diagnostics=diagnostics,
        invariants_checked=invariants,
        provenance_ops=[
            {
                "op": "e2sfca_accessibility",
                "dst_path": outputs.get("demands") or outputs.get("diagnostics") or "",
                "domain_facts": {
                    "network_params": {
                        "e2sfca_decay": decay,
                        "e2sfca_threshold": float(threshold),
                        "e2sfca_conservation_rel_err": float(cons_rel_err),
                    }
                },
            }
        ],
        warnings=warnings_list,
    )


__all__ = [
    "build_clean_road_network",
    "e2sfca_accessibility",
    "isochrone_service_area",
]
