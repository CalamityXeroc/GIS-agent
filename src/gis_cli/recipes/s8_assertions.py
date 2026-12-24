# -*- coding: utf-8 -*-
"""S8 纯 Python 确定性断言引擎（零 ArcPy 依赖）。

为什么单开一个模块：S8 的 12 题断言全部是「读产物、算数、判带」——JSON 决策字段、
矢量拓扑、CSV 守恒、栅格网格/取值、集合 Jaccard、制图硬门禁、VLM 盲评分。把它们
塞进 ``store.py`` 会让 1800 行的 arcpy 口径继续膨胀，而且 benchmark 的评估进程
（``_s8_geo_venv``，没有 arcpy）根本走不到那些实现。这里只做纯 Python 实现，由
``RecipeLibrary._check`` 按 kind/backend 分发进来，老断言行为零变更。

三条硬约束（DAIR-598 规格卡）：

1. **顶层零重型导入**：``rasterio`` / ``pyogrio`` / ``shapely`` / ``pyproj`` /
   ``pandas`` / ``PIL`` / ``numpy`` / ``matplotlib`` 一律函数内延迟导入，这样没有
   地理栈的 ``.venv`` 也能 ``import gis_cli.recipes.store``。
2. **缺依赖/未测量永不假绿**：缺包返回 ``ok=False`` + 明确包名；盲评分缺失返回
   ``ok=False, error_type="PendingBlind"``。
3. **不 eval、不锁真值**：``set_jaccard_gte`` 只解析 ``col == val`` / ``col != val``；
   模块里不出现任何题号、地名或 oracle 数值。
"""

from __future__ import annotations

import csv
import json
import math
import re
from pathlib import Path
from typing import Any, Mapping, Sequence

#: 盲评分文件环境变量（compare.py --blind-scores 回填同一路径）
ENV_BLIND_SCORES_FILE = "S8_BLIND_SCORES_FILE"

#: 盲评尚未回填的错误类型——与「做错了」严格区分（DAIR-598 §1.1.11）
ENV_PENDING_BLIND = "PendingBlind"

#: S8 断言全集（含由纯 Python 接管的既有 kind）。全部在 ``S8_GEO_PYTHON`` 下可跑。
S8_PURE_PYTHON_KINDS: frozenset[str] = frozenset(
    {
        "json_field_check",
        "topology_clean",
        "csv_conservation_ok",
        "csv_stat_between",
        "field_values_between",
        "raster_grid_aligned",
        "raster_values_subset",
        "transition_matrix_conserved",
        "set_jaccard_gte",
        "carto_qc_ok",
        "vlm_blind_score_gte",
        # 既有类型在 backend="s8_python"（免 ArcPy 内核）时由本模块接管，
        # 同时补齐 S8 扩展参数（tol_m 跨 CRS / median_rel_residual / CSV field_values_subset）：
        "file_exists",
        "image_not_blank",
        "shared_legend_bounds",
        "vector_exists",
        "raster_exists",
        "feature_count_equal",
        "fields_present",
        "join_null_rate_below",
        "field_stats_between",
        "field_values_subset",
        "extent_matches_reference",
        "crs_wkid",
        "crs_wkid_in",
        "raster_cell_size_between",
        "raster_stat_between",
    }
)

#: 本模块**新增**的断言类型：任何 backend 下都优先接管。
_NEW_KINDS: frozenset[str] = frozenset(
    {
        "json_field_check",
        "topology_clean",
        "csv_conservation_ok",
        "csv_stat_between",
        "field_values_between",
        "raster_grid_aligned",
        "raster_values_subset",
        "transition_matrix_conserved",
        "set_jaccard_gte",
        "carto_qc_ok",
        "vlm_blind_score_gte",
    }
)

#: 既有 kind 中带 S8 扩展参数时由本模块接管（backend 仍是 arcpy/gdal）。
_LEGACY_EXTENDED: frozenset[str] = frozenset(
    {"extent_matches_reference", "field_stats_between", "field_values_subset"}
)

#: 自动匹配主键的候选列名（题面产物命名不完全统一）
_KEY_CANDIDATES: tuple[str, ...] = (
    "name",
    "NAME",
    "station_id",
    "area_code",
    "code",
    "gb",
    "comm_id",
)

_GEO_EPSGS: frozenset[int] = frozenset({4326, 4490, 4214, 4610, 4269, 4258})
_DECIMAL_RE = re.compile(r"\.(\d+)")


class _MissingDependency(RuntimeError):
    """运行环境缺一个可选地理包——按「未测」返回，绝不静默判过。"""


def _need(name: str) -> Any:
    try:
        return __import__(name)
    except ImportError as exc:  # pragma: no cover - 由 .venv 兼容测试覆盖
        raise _MissingDependency(
            f"缺少依赖 {name}：该断言需要地理栈解释器（S8_GEO_PYTHON / _s8_geo_venv）"
        ) from exc


def _vr(kind: str, target: str, ok: bool, detail: str, error_type: str = "") -> Any:
    """延迟导入 ``ValidationResult``（store 顶层 import 本模块，不能反向顶层 import）。"""
    from .store import ValidationResult

    return ValidationResult(kind, target, ok, detail, error_type=error_type)


# ----------------------------------------------------------------- 通用工具


def _read_text(path: str | Path) -> str:
    p = Path(path)
    last: Exception | None = None
    for enc in ("utf-8-sig", "utf-8", "gbk"):
        try:
            return p.read_text(encoding=enc)
        except UnicodeDecodeError as exc:
            last = exc
        except OSError:
            raise
    raise last or UnicodeDecodeError("unknown", b"", 0, 1, "无法解码")


def _read_json(path: str | Path) -> Any:
    return json.loads(_read_text(path))


def _read_csv_rows(path: str | Path) -> list[dict[str, Any]]:
    text = _read_text(path)
    if not text.strip():
        return []
    return [dict(row) for row in csv.DictReader(text.splitlines())]


def _read_table(path: str | Path, columns: Sequence[str] | None = None) -> tuple[list[str], list[dict[str, Any]]]:
    """读 CSV 或矢量属性表，统一成 ``(列名, 行 dict)``。"""
    p = Path(path)
    if p.suffix.lower() in {".csv", ".txt"}:
        rows = _read_csv_rows(p)
        return (list(rows[0].keys()) if rows else []), rows
    pyogrio = _need("pyogrio")
    info = pyogrio.read_info(str(p))
    fields = _info_fields(info)
    wanted = [c for c in (columns or []) if c in fields] or None
    frame = pyogrio.read_dataframe(str(p), columns=wanted, read_geometry=False)
    return [str(c) for c in frame.columns], frame.to_dict("records")


def _read_geoms(path: str | Path) -> tuple[list[Any], str]:
    pyogrio = _need("pyogrio")
    frame = pyogrio.read_dataframe(str(path))
    crs = pyogrio.read_info(str(path)).get("crs") or getattr(frame, "crs", None)
    return [g for g in frame.geometry if g is not None and not g.is_empty], str(crs or "")


def _vector_bounds(path: str | Path) -> tuple[float, float, float, float] | None:
    pyogrio = _need("pyogrio")
    info = pyogrio.read_info(str(path))
    bounds = info.get("total_bounds")
    if bounds is not None and len(bounds) == 4:
        return tuple(float(v) for v in bounds)  # type: ignore[return-value]
    frame = pyogrio.read_dataframe(str(path), columns=[], read_geometry=True)
    if frame.empty:
        return None
    b = frame.total_bounds
    return tuple(float(v) for v in b)  # type: ignore[return-value]


def _vector_crs(path: str | Path) -> str:
    pyogrio = _need("pyogrio")
    return str(pyogrio.read_info(str(path)).get("crs") or "")


def _epsg_of(path: str | Path) -> int | None:
    """读数据集 EPSG：栅格走 rasterio，矢量走 pyogrio。"""
    raw: Any = None
    suffix = Path(path).suffix.lower()
    if suffix in {".tif", ".tiff", ".img", ".vrt", ".asc"}:
        rasterio = _need("rasterio")
        with rasterio.open(str(path)) as ds:
            raw = ds.crs
    else:
        pyogrio = _need("pyogrio")
        raw = pyogrio.read_info(str(path)).get("crs")
    if not raw:
        return None
    try:
        from pyproj import CRS

        return CRS.from_user_input(raw).to_epsg()
    except Exception:
        return None


def _info_fields(info: Mapping[str, Any]) -> list[str]:
    """pyogrio.read_info 的 fields 是 numpy 数组，直接 ``or []`` 会触发数组真值异常。"""
    raw = info.get("fields")
    if raw is None:
        return []
    return [str(f) for f in raw]


def _column(columns: Sequence[str], name: str) -> str | None:
    if not name:
        return None
    for c in columns:
        if c == name:
            return c
    low = name.lower()
    for c in columns:
        if c.lower() == low:
            return c
    return None


def _key_column(columns: Sequence[str], raw: Mapping[str, Any]) -> str | None:
    explicit = str(raw.get("key_field") or raw.get("join_key") or "")
    hit = _column(columns, explicit)
    if hit:
        return hit
    for cand in _KEY_CANDIDATES:
        hit = _column(columns, cand)
        if hit:
            return hit
    return None


def _num(value: Any) -> float | None:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, (int, float)):
        f = float(value)
        return f if math.isfinite(f) else None
    if isinstance(value, str):
        s = value.strip().replace(",", "")
        if not s:
            return None
        try:
            f = float(s)
        except ValueError:
            return None
        return f if math.isfinite(f) else None
    return None


def _close(a: Any, b: Any, *, rel: float = 1e-9, abs_: float = 1e-9) -> bool:
    na, nb = _num(a), _num(b)
    if na is not None and nb is not None:
        return abs(na - nb) <= max(abs_, abs(nb) * rel)
    return str(a).strip() == str(b).strip()


def _canon(value: Any) -> str:
    n = _num(value)
    if n is not None and not isinstance(value, str):
        return str(int(n)) if n == int(n) else repr(n)
    if isinstance(value, str):
        n2 = _num(value)
        if n2 is not None:
            return str(int(n2)) if n2 == int(n2) else repr(n2)
        return value.strip()
    return str(value)


def _jaccard(actual: set[str], expected: set[str]) -> float:
    if not expected:
        return 1.0 if not actual else 0.0
    return len(actual & expected) / float(len(actual | expected))


def _dot(data: Any, path: str) -> tuple[Any, bool]:
    if not path:
        return data, True
    if isinstance(data, Mapping) and path in data:
        return data[path], True
    cur = data
    for seg in path.split("."):
        if isinstance(cur, Mapping):
            if seg not in cur:
                return None, False
            cur = cur[seg]
        elif isinstance(cur, (list, tuple)):
            try:
                cur = cur[int(seg)]
            except (ValueError, IndexError):
                return None, False
        else:
            return None, False
    return cur, True


def _resolve_aux(rel: Any, workspace: str | Path | None, target: str) -> str:
    """相对路径解析：workspace → 目标目录逐级上溯 → 原样返回。"""
    if rel is None:
        return ""
    text = str(rel)
    if not text:
        return ""
    p = Path(text)
    if p.is_absolute():
        return text
    candidates: list[Path] = []
    if workspace is not None:
        candidates.append(Path(workspace) / p)
    base = Path(target).parent
    for _ in range(4):
        candidates.append(base / p)
        if base.parent == base:
            break
        base = base.parent
    candidates.append(Path.cwd() / p)
    for cand in candidates:
        if cand.exists():
            return str(cand)
    return str(candidates[0]) if candidates else text


def _project_geom(shapely: Any, geom: Any, transformer: Any) -> Any:
    """按 pyproj Transformer 重投影单个几何（shapely 2.x transform，避免 ops 弃用）。"""
    numpy = _need("numpy")

    def _fn(coords: Any) -> Any:
        x, y = transformer.transform(coords[:, 0], coords[:, 1])
        return numpy.column_stack([x, y])

    return shapely.transform(geom, _fn)


def _geo_area_m2(geoms: Sequence[Any], crs_text: str) -> float:
    """矢量面积（m²）：投影系平面面积；地理系先投影到等积 6933。"""
    shapely = _need("shapely")
    from pyproj import CRS, Transformer

    crs = CRS.from_user_input(crs_text) if crs_text else None
    valid = []
    for g in geoms:
        if g is None or g.is_empty:
            continue
        valid.append(g if g.is_valid else shapely.make_valid(g))
    if not valid:
        return 0.0
    merged = shapely.union_all(valid)
    if crs is not None and crs.is_geographic:
        tr = Transformer.from_crs(crs, CRS.from_epsg(6933), always_xy=True)
        merged = _project_geom(shapely, merged, tr)
    return abs(float(merged.area))


# ------------------------------------------------------------ 1. json_field_check


def check_json_field(
    target: str, raw: Mapping[str, Any], *, workspace: str | Path | None = None
) -> Any:
    kind = "json_field_check"
    path = Path(target) if target else None
    if path is None or not path.is_file():
        return _vr(kind, target, False, "JSON 文件不存在")
    try:
        data = _read_json(path)
    except Exception as exc:
        return _vr(kind, target, False, f"JSON 解析失败: {str(exc)[:120]}")
    field = str(raw.get("field") or raw.get("json_path") or "")
    value, found = _dot(data, field)
    if not found:
        return _vr(kind, target, False, f"字段不存在: {field or '<root>'}")

    failures: list[str] = []
    checks = 0

    def fail(msg: str) -> None:
        failures.append(msg)

    if "op" in raw and str(raw.get("op")) == "values_match_factors":
        checks += 1
        if not isinstance(value, Mapping):
            fail(f"{field} 不是字典（{type(value).__name__}）")
        else:
            tol = abs(float(raw.get("tol_pct") or 1.0)) / 100.0
            expected = [_num(v) for v in (raw.get("values") or [])]
            actual = _numeric_leaves(value)
            if any(v is None for v in expected) or not expected:
                fail("values 需要是非空数值列表")
            elif len(actual) != len(expected):
                fail(f"换算系数个数 {len(actual)} != 期望 {len(expected)}：{actual}")
            else:
                remaining = list(actual)
                for want in expected:  # type: ignore[arg-type]
                    hit = next(
                        (i for i, got in enumerate(remaining) if abs(got - want) <= max(1e-12, abs(want) * tol)),
                        None,
                    )
                    if hit is None:
                        fail(f"未匹配到换算系数 {want}")
                    else:
                        remaining.pop(hit)
    if "equals" in raw:
        checks += 1
        if not _close(value, raw["equals"]):
            fail(f"{field}={value!r} != {raw['equals']!r}")
    if "not_equal" in raw:
        checks += 1
        if _close(value, raw["not_equal"]):
            fail(f"{field}={value!r} 不应等于 {raw['not_equal']!r}")
    if "one_of" in raw:
        checks += 1
        allowed = raw["one_of"] if isinstance(raw["one_of"], (list, tuple)) else [raw["one_of"]]
        if not any(_close(value, a) for a in allowed):
            fail(f"{field}={value!r} 不在 {list(allowed)}")
    if "not_in" in raw:
        checks += 1
        banned = raw["not_in"] if isinstance(raw["not_in"], (list, tuple)) else [raw["not_in"]]
        if any(_close(value, b) for b in banned):
            fail(f"{field}={value!r} 命中禁止值 {list(banned)}")
    if "contains_any" in raw:
        checks += 1
        needles = raw["contains_any"] if isinstance(raw["contains_any"], (list, tuple)) else [raw["contains_any"]]
        if not any(_contains_hit(value, n) for n in needles):
            fail(f"{field} 未命中任何关键字 {list(needles)}")
    if "metric" in raw:
        checks += 1
        if not _is_metric_crs(value):
            fail(f"{field}={value!r} 不是米制投影坐标系")
    if "length" in raw:
        checks += 1
        band = raw["length"]
        try:
            lo, hi = float(band[0]), float(band[1])
        except Exception:
            fail(f"length 非法: {band!r}")
        else:
            size = len(value) if isinstance(value, (list, tuple, str, Mapping)) else -1
            if not (lo <= size <= hi):
                fail(f"{field} 长度 {size} 不在 [{lo:g},{hi:g}]")
    if raw.get("strictly_increasing") is True:
        checks += 1
        nums = [_num(v) for v in value] if isinstance(value, (list, tuple)) else []
        if not nums or any(v is None for v in nums):
            fail(f"{field} 不是数值列表")
        elif any(b <= a for a, b in zip(nums, nums[1:])):  # type: ignore[arg-type]
            fail(f"{field} 非严格递增: {nums}")
    if "last_gte_ratio" in raw:
        checks += 1
        spec = raw["last_gte_ratio"]
        try:
            ratio = float(spec[0])
            ref = spec[1]
        except Exception:
            fail(f"last_gte_ratio 非法: {spec!r}")
        else:
            ref_val = _num(ref)
            if ref_val is None and isinstance(ref, str):
                ref_val = _num(_dot(data, ref)[0])
            last = _num(value[-1]) if isinstance(value, (list, tuple)) and value else None
            if ref_val is None or last is None:
                fail(f"{field} 末值/参照不可解析（ref={ref!r}）")
            elif last < ratio * ref_val:
                fail(f"{field} 末值 {last} < {ratio}×{ref_val}={ratio * ref_val}")
    if "less_than_field" in raw:
        checks += 1
        other, ok_other = _dot(data, str(raw["less_than_field"]))
        a, b = _num(value), _num(other)
        if not ok_other or a is None or b is None:
            fail(f"{field} 与 {raw['less_than_field']} 不可比较（{value!r} / {other!r}）")
        elif not a < b:
            fail(f"{field}={a} 不小于 {raw['less_than_field']}={b}")
    if "equals_set" in raw:
        checks += 1
        expected = raw["equals_set"] if isinstance(raw["equals_set"], (list, tuple)) else [raw["equals_set"]]
        if isinstance(value, (list, tuple)):
            if {_canon(v) for v in value} != {_canon(v) for v in expected}:
                fail(f"{field} 集合不相等: {sorted(_canon(v) for v in value)}")
        else:
            fail(f"{field} 不是列表")
    if "min_recall" in raw or "min_precision" in raw:
        checks += 1
        expected = raw.get("expected_set") or []
        actual = {_canon(v) for v in value} if isinstance(value, (list, tuple)) else set()
        want = {_canon(v) for v in expected}
        if "min_recall" in raw:
            recall = len(actual & want) / float(len(want)) if want else 1.0
            if recall < float(raw["min_recall"]):
                fail(f"recall={recall:.3f} < {raw['min_recall']}")
        if "min_precision" in raw:
            precision = len(actual & want) / float(len(actual)) if actual else 0.0
            if precision < float(raw["min_precision"]):
                fail(f"precision={precision:.3f} < {raw['min_precision']}")
    if "jaccard" in raw and "value" in raw:
        checks += 1
        expected = raw.get("value") or []
        actual = {_canon(v) for v in value} if isinstance(value, (list, tuple)) else set()
        want = {_canon(v) for v in expected}
        score = _jaccard(actual, want)
        if score < float(raw["jaccard"]):
            fail(f"jaccard={score:.3f} < {raw['jaccard']}")
    if "value_gte" in raw:
        checks += 1
        a, b = _num(value), _num(raw["value_gte"])
        if a is None or b is None or a < b:
            fail(f"{field}={value!r} 未 >= {raw['value_gte']!r}")
    if "value_lt" in raw:
        checks += 1
        a, b = _num(value), _num(raw["value_lt"])
        if a is None or b is None or not a < b:
            fail(f"{field}={value!r} 未 < {raw['value_lt']!r}")
    if "value" in raw and "op" not in raw and "jaccard" not in raw:
        checks += 1
        want = raw["value"]
        if isinstance(want, (list, tuple)) and len(want) == 2 and _num(value) is not None:
            lo, hi = _num(want[0]), _num(want[1])
            if lo is None or hi is None or not (lo <= _num(value) <= hi):  # type: ignore[operator]
                fail(f"{field}={value!r} 不在 [{want[0]},{want[1]}]")
        elif isinstance(want, (list, tuple)):
            if {_canon(v) for v in (value if isinstance(value, (list, tuple)) else [value])} != {
                _canon(v) for v in want
            }:
                fail(f"{field} 集合不相等")
        elif not _close(value, want):
            fail(f"{field}={value!r} != {want!r}")

    if checks == 0:
        return _vr(kind, target, False, f"未识别的 json_field_check 算子: {sorted(raw)}")
    detail = f"{field}={value!r}" if not failures else "；".join(failures[:4])
    return _vr(kind, target, not failures, detail)


def _numeric_leaves(value: Any) -> list[float]:
    out: list[float] = []
    if isinstance(value, Mapping):
        for item in value.values():
            out.extend(_numeric_leaves(item))
    elif isinstance(value, (list, tuple)):
        for item in value:
            out.extend(_numeric_leaves(item))
    else:
        n = _num(value)
        if n is not None:
            out.append(n)
    return out


def _contains_hit(value: Any, needle: Any) -> bool:
    if isinstance(needle, Mapping):
        needle = needle.get("op") or needle.get("detail") or ""
    text = str(needle).strip().lower()
    if not text:
        return False
    if isinstance(value, (list, tuple)):
        return any(text in str(item).lower() for item in value)
    return text in str(value).lower()


def _is_metric_crs(value: Any) -> bool:
    text = str(value or "").strip()
    match = re.search(r"(\d{4,6})", text)
    if not match:
        return False
    code = int(match.group(1))
    try:
        from pyproj import CRS

        crs = CRS.from_epsg(code)
        if crs.is_geographic:
            return False
        axis = crs.axis_info[0] if crs.axis_info else None
        unit = str(getattr(axis, "unit_name", "") or "").lower()
        return unit in {"", "metre", "meter", "m"}
    except Exception:
        return code not in _GEO_EPSGS


# ------------------------------------------------------------ 2. topology_clean


def check_topology_clean(
    target: str, raw: Mapping[str, Any], *, workspace: str | Path | None = None
) -> Any:
    kind = "topology_clean"
    if not target or not Path(target).exists():
        return _vr(kind, target, False, "矢量文件不存在")
    shapely = _need("shapely")
    from pyproj import CRS, Transformer

    geoms, crs_text = _read_geoms(target)
    if not geoms:
        return _vr(kind, target, False, "图层没有有效几何")
    try:
        crs = CRS.from_user_input(crs_text) if crs_text else None
    except Exception:
        crs = None
    invalid = sum(0 if g.is_valid else 1 for g in geoms)
    work = list(geoms)
    if crs is not None and crs.is_geographic:
        tr = Transformer.from_crs(crs, CRS.from_epsg(6933), always_xy=True)
        work = [_project_geom(shapely, g, tr) for g in work]
    fixed = [g if g.is_valid else shapely.make_valid(g) for g in work]
    union = shapely.union_all(fixed)
    union_area = float(union.area)
    sum_area = float(sum(g.area for g in fixed))
    overlap_ratio = (sum_area - union_area) / union_area if union_area > 0 else 0.0

    slivers = 0
    for g in fixed:
        area = float(g.area)
        perim = float(g.length)
        compact = (4.0 * math.pi * area / (perim * perim)) if perim > 0 else 1.0
        if area < 50.0 and compact < 0.05:
            slivers += 1

    max_invalid = int(raw.get("max_invalid", 0) or 0)
    max_overlap = float(raw.get("max_overlap_ratio", 0.001) or 0.0)
    failures = []
    if invalid > max_invalid:
        failures.append(f"无效几何 {invalid} > {max_invalid}")
    if overlap_ratio > max_overlap:
        failures.append(f"重叠面积比 {overlap_ratio:.5f} > {max_overlap:g}")
    if raw.get("max_sliver_count") is not None:
        limit = int(raw["max_sliver_count"])
        if slivers > limit:
            failures.append(f"sliver {slivers} > {limit}")
    if raw.get("net_area_band_ha") is not None:
        band = raw["net_area_band_ha"]
        net_ha = union_area / 10000.0
        lo, hi = float(band[0]), float(band[1])
        if not (lo <= net_ha <= hi):
            failures.append(f"净面积 {net_ha:.3f} ha 不在 [{lo:g},{hi:g}]")
    detail = (
        f"invalid={invalid} overlap={overlap_ratio:.5f} sliver={slivers} "
        f"union_ha={union_area / 10000.0:.3f}"
    )
    if failures:
        detail = "；".join(failures) + " | " + detail
    return _vr(kind, target, not failures, detail)


# ------------------------------------------------------- 3. csv_conservation_ok


def check_csv_conservation(
    target: str, raw: Mapping[str, Any], *, workspace: str | Path | None = None
) -> Any:
    kind = "csv_conservation_ok"
    if not target or not Path(target).exists():
        return _vr(kind, target, False, "守恒数据文件不存在")
    columns, rows = _read_table(target)
    if not rows:
        return _vr(kind, target, False, "数据为空")
    rel_tol = float(raw.get("rel_tol", 0.01) or 0.01)

    # 模式 A：去重非空键数
    if raw.get("key_field") and raw.get("expected_count") is not None:
        key = _column(columns, str(raw["key_field"]))
        if key is None:
            return _vr(kind, target, False, f"缺少键列 {raw['key_field']}")
        distinct = {str(r.get(key) or "").strip() for r in rows}
        distinct.discard("")
        want = int(raw["expected_count"])
        ok = len(distinct) == want
        return _vr(kind, target, ok, f"distinct({key})={len(distinct)} expected={want}")

    # 模式 B：字段合计 vs 参考矢量净面积（公顷）
    if raw.get("field") and raw.get("reference"):
        field = _column(columns, str(raw["field"]))
        if field is None:
            return _vr(kind, target, False, f"缺少字段 {raw['field']}")
        total = sum(v for v in (_num(r.get(field)) for r in rows) if v is not None)
        ref = _resolve_aux(raw["reference"], workspace, target)
        if not Path(ref).exists():
            return _vr(kind, target, False, f"参考矢量不存在: {raw['reference']}")
        geoms, crs_text = _read_geoms(ref)
        ref_ha = _geo_area_m2(geoms, crs_text) / 10000.0
        if ref_ha <= 0:
            return _vr(kind, target, False, "参考矢量为空或面积为 0")
        err = abs(total - ref_ha) / ref_ha
        ok = err <= rel_tol
        return _vr(kind, target, ok, f"sum({field})={total:.4f}ha ref={ref_ha:.4f}ha rel={err:.5f} tol={rel_tol:g}")

    # 模式 C：逐行分项和 ≡ 总计
    if raw.get("columns") and raw.get("total_field"):
        cols = [_column(columns, str(c)) for c in raw["columns"]]
        total_col = _column(columns, str(raw["total_field"]))
        if total_col is None or any(c is None for c in cols):
            return _vr(kind, target, False, "分项或总计列不存在")
        bad: list[str] = []
        for idx, row in enumerate(rows):
            total = _num(row.get(total_col))
            parts = [_num(row.get(c)) for c in cols if c]  # type: ignore[arg-type]
            if total is None or any(p is None for p in parts):
                bad.append(f"row{idx} 空值")
                continue
            subtotal = sum(parts)  # type: ignore[arg-type]
            err = abs(subtotal - total) / abs(total) if total else (0.0 if subtotal == 0 else 1.0)
            if err > rel_tol:
                bad.append(f"row{idx} {subtotal:.6f}!={total:.6f}")
                if len(bad) >= 5:
                    break
        return _vr(kind, target, not bad, f"rows={len(rows)} 不符={bad[:5]}")

    # 模式 D：列总和落容差带
    if raw.get("sum_columns"):
        cols = [_column(columns, str(c)) for c in raw["sum_columns"]]
        if any(c is None for c in cols):
            return _vr(kind, target, False, "求和列不存在")
        total = sum(
            v for v in (_num(r.get(c)) for r in rows for c in cols if c) if v is not None  # type: ignore[union-attr]
        )
        if raw.get("expected_total_band") is not None:
            band = raw["expected_total_band"]
            lo, hi = float(band[0]), float(band[1])
            ok = lo <= total <= hi
            return _vr(kind, target, ok, f"total={total:.6f} band=[{lo:g},{hi:g}]")
        want = _num(raw.get("expected_total"))
        if want is None:
            return _vr(kind, target, False, "缺少 expected_total / expected_total_band")
        err = abs(total - want) / abs(want) if want else abs(total)
        ok = err <= rel_tol
        return _vr(kind, target, ok, f"total={total:.6f} expected={want:g} rel={err:.5f} tol={rel_tol:g}")

    return _vr(kind, target, False, "csv_conservation_ok 参数不足（需 A/B/C/D 任一模式）")


# --------------------------------------------------------- 4. csv_stat_between


def check_csv_stat_between(
    target: str, raw: Mapping[str, Any], *, workspace: str | Path | None = None
) -> Any:
    kind = "csv_stat_between"
    if not target or not Path(target).exists():
        return _vr(kind, target, False, "CSV 不存在")
    rows = _read_csv_rows(Path(target))
    columns = list(rows[0].keys()) if rows else []
    field = _column(columns, str(raw.get("field") or ""))
    if field is None:
        return _vr(kind, target, False, f"缺少字段 {raw.get('field')}")
    values = [v for v in (_num(r.get(field)) for r in rows) if v is not None]  # type: ignore[union-attr]
    stat = str(raw.get("stat") or "mean").lower()
    value = _stat(values, stat)
    band = raw.get("value")
    try:
        lo, hi = float(band[0]), float(band[1])
    except Exception:
        return _vr(kind, target, False, f"非法区间: {band!r}")
    ok = value is not None and lo <= value <= hi
    return _vr(kind, target, ok, f"{stat}({field})={value} expected in [{lo:g},{hi:g}] n={len(values)}")


def _stat(values: Sequence[float], stat: str) -> float | None:
    if not values:
        return None
    if stat == "count":
        return float(len(values))
    if stat == "sum":
        return float(sum(values))
    if stat == "mean":
        return float(sum(values)) / len(values)
    if stat == "median":
        ordered = sorted(values)
        mid = len(ordered) // 2
        return float(ordered[mid]) if len(ordered) % 2 else (ordered[mid - 1] + ordered[mid]) / 2.0
    if stat == "min":
        return float(min(values))
    if stat == "max":
        return float(max(values))
    return None


# ------------------------------------------------------ 5. field_values_between


def check_field_values_between(
    target: str, raw: Mapping[str, Any], *, workspace: str | Path | None = None
) -> Any:
    kind = "field_values_between"
    if not target or not Path(target).exists():
        return _vr(kind, target, False, "数据文件不存在")
    columns, rows = _read_table(target)
    field = _column(columns, str(raw.get("field") or ""))
    if field is None:
        return _vr(kind, target, False, f"缺少字段 {raw.get('field')}")
    keys = raw.get("keys")
    if isinstance(keys, Mapping):
        refs = {str(k): v for k, v in keys.items()}
    elif isinstance(keys, (list, tuple)):
        refs = {str(k): v for k, v in (raw.get("refs") or {}).items()}
        if not refs:
            return _vr(kind, target, False, "keys 为列表时必须提供 refs 真值映射")
    else:
        return _vr(kind, target, False, "缺少 keys")
    key_col = _key_column(columns, raw)
    if key_col is None:
        return _vr(kind, target, False, "找不到主键列（可用 key_field 指定）")
    actual = {str(r.get(key_col) or "").strip(): r.get(field) for r in rows}
    tol_pct = raw.get("tol_pct")
    tol_abs = raw.get("tol_abs")
    bad: list[str] = []
    for key, want in refs.items():
        got = _num(actual.get(str(key).strip()))
        ref = _num(want)
        if got is None:
            bad.append(f"{key} 缺失/非数值")
            continue
        if ref is None:
            bad.append(f"{key} 真值非数值")
            continue
        tol = abs(ref) * float(tol_pct) / 100.0 if tol_pct is not None else float(tol_abs or 0.0)
        if abs(got - ref) > tol:
            bad.append(f"{key} {got:.4f} vs {ref:.4f} (tol {tol:.4f})")
    detail = f"keys={len(refs)} 不符={bad[:4]}"
    return _vr(kind, target, not bad, detail)


# ------------------------------------------------------- 6. raster_grid_aligned


def check_raster_grid_aligned(
    target: str, raw: Mapping[str, Any], *, workspace: str | Path | None = None
) -> Any:
    kind = "raster_grid_aligned"
    reference = _resolve_aux(raw.get("reference"), workspace, target)
    if not target or not Path(target).exists():
        return _vr(kind, target, False, "目标栅格不存在")
    if not reference or not Path(reference).exists():
        return _vr(kind, target, False, "参照栅格不存在")
    rasterio = _need("rasterio")
    with rasterio.open(target) as dst, rasterio.open(reference) as ref:
        failures = []
        if raw.get("require_same_crs", True):
            if str(dst.crs) != str(ref.crs):
                failures.append(f"CRS 不同 {dst.crs} vs {ref.crs}")
        max_res = float(raw.get("max_res_rel_diff", 0.001) or 0.0)
        for axis, idx in (("x", 0), ("y", 1)):
            a, b = abs(float(dst.res[idx])), abs(float(ref.res[idx]))
            rel = abs(a - b) / b if b else float("inf")
            if rel > max_res:
                failures.append(f"{axis} 像元尺度相对差 {rel:.6f} > {max_res:g}")
        max_shift = float(raw.get("max_origin_shift_px", 0.01) or 0.0)
        dx, dy = float(ref.res[0]), float(ref.res[1])
        for axis, x0, x0r, d in (
            ("x", float(dst.bounds.left), float(ref.bounds.left), dx),
            ("y", float(dst.bounds.top), float(ref.bounds.top), dy),
        ):
            if not d:
                failures.append(f"{axis} 参照像元尺寸为 0")
                continue
            r = ((x0 - x0r) / d) % 1.0
            shift = min(r, 1.0 - r)
            if shift > max_shift:
                failures.append(f"{axis} 原点相位 {shift:.4f}px > {max_shift:g}")
        detail = (
            f"crs={dst.crs} res=({dst.res[0]:.6g},{dst.res[1]:.6g}) "
            f"origin=({dst.bounds.left:.6g},{dst.bounds.top:.6g})"
        )
        if failures:
            detail = "；".join(failures) + " | " + detail
        return _vr(kind, target, not failures, detail)


# ------------------------------------------------------ 7. raster_values_subset


def check_raster_values_subset(
    target: str, raw: Mapping[str, Any], *, workspace: str | Path | None = None
) -> Any:
    kind = "raster_values_subset"
    if not target or not Path(target).exists():
        return _vr(kind, target, False, "栅格不存在")
    rasterio = _need("rasterio")
    numpy = _need("numpy")
    with rasterio.open(target) as ds:
        band = ds.read(1, masked=True)
        data = band.compressed() if hasattr(band, "compressed") else band.reshape(-1)
        data = data[numpy.isfinite(data)]
    if data.size == 0:
        return _vr(kind, target, False, "栅格没有有效像元")
    failures = []
    if raw.get("allowed") is not None:
        allowed = [_num(v) for v in raw["allowed"]]
        if any(v is None for v in allowed):
            return _vr(kind, target, False, f"allowed 含非数值: {raw['allowed']!r}")
        unique = numpy.unique(data)
        bad = [float(v) for v in unique if not any(abs(float(v) - a) <= 1e-6 for a in allowed)]  # type: ignore[operator]
        if bad:
            failures.append(f"越界取值 {bad[:8]}")
    if raw.get("min_value") is not None:
        floor = float(raw["min_value"])
        low = float(numpy.min(data))
        if low < floor:
            failures.append(f"最小值 {low:g} < {floor:g}")
    if raw.get("allowed") is None and raw.get("min_value") is None:
        return _vr(kind, target, False, "缺少 allowed / min_value")
    detail = f"unique={int(numpy.unique(data).size)} min={float(numpy.min(data)):g} max={float(numpy.max(data)):g}"
    if failures:
        detail = "；".join(failures) + " | " + detail
    return _vr(kind, target, not failures, detail)


# ----------------------------------------------- 8. transition_matrix_conserved


def check_transition_matrix_conserved(
    target: str, raw: Mapping[str, Any], *, workspace: str | Path | None = None
) -> Any:
    kind = "transition_matrix_conserved"
    if not target or not Path(target).exists():
        return _vr(kind, target, False, "转移矩阵 CSV 不存在")
    pre = _resolve_aux(raw.get("pre_raster"), workspace, target)
    post = _resolve_aux(raw.get("post_raster"), workspace, target)
    for label, path in (("pre_raster", pre), ("post_raster", post)):
        if not path or not Path(path).exists():
            return _vr(kind, target, False, f"{label} 不存在")
    columns, rows = _read_table(target)
    f_from = _column(columns, "from_class")
    f_to = _column(columns, "to_class")
    f_area = _column(columns, "area_km2")
    if not (f_from and f_to and f_area):
        return _vr(kind, target, False, f"缺少 from_class/to_class/area_km2 列: {columns}")
    rel_tol = float(raw.get("rel_tol", 0.005) or 0.005)
    pre_areas = _raster_class_areas_km2(pre)
    post_areas = _raster_class_areas_km2(post)
    if not pre_areas or not post_areas:
        return _vr(kind, target, False, "栅格没有有效像元")

    row_tot: dict[str, float] = {}
    col_tot: dict[str, float] = {}
    total = 0.0
    cells: dict[str, float] = {}
    for row in rows:
        a = _num(row.get(f_area))
        if a is None:
            continue
        src = str(row.get(f_from)).strip()
        dst = str(row.get(f_to)).strip()
        row_tot[src] = row_tot.get(src, 0.0) + a
        col_tot[dst] = col_tot.get(dst, 0.0) + a
        total += a
        cells[f"{src}->{dst}"] = cells.get(f"{src}->{dst}", 0.0) + a

    failures: list[str] = []

    def _cmp(label: str, got: float, want: float) -> None:
        err = abs(got - want) / abs(want) if want else (0.0 if got == 0 else float("inf"))
        if err > rel_tol:
            failures.append(f"{label} {got:.5f} vs {want:.5f} rel={err:.5f}")

    for cls, area in pre_areas.items():
        if cls in row_tot:
            _cmp(f"期初 {cls}", row_tot[cls], area)
    for cls, area in post_areas.items():
        if cls in col_tot:
            _cmp(f"期末 {cls}", col_tot[cls], area)
    _cmp("总面积", total, sum(pre_areas.values()))
    for key, band in (raw.get("expected_cells") or {}).items():
        got = cells.get(str(key))
        try:
            lo, hi = float(band[0]), float(band[1])
        except Exception:
            failures.append(f"expected_cells[{key}] 非法")
            continue
        if got is None or not (lo <= got <= hi):
            failures.append(f"{key}={got} 不在 [{lo:g},{hi:g}]")
    detail = f"total={total:.5f}km2 cells={len(cells)} pre_classes={len(pre_areas)}"
    if failures:
        detail = "；".join(failures[:5]) + " | " + detail
    return _vr(kind, target, not failures, detail)


def _raster_class_areas_km2(path: str) -> dict[str, float]:
    rasterio = _need("rasterio")
    numpy = _need("numpy")
    with rasterio.open(path) as ds:
        data = ds.read(1, masked=True)
        values = data.compressed() if hasattr(data, "compressed") else data.reshape(-1)
        values = values[numpy.isfinite(values)]
        if values.size == 0:
            return {}
        transform = ds.transform
        pixel_m2 = abs(float(transform.a) * float(transform.e))
        crs = ds.crs
        if crs is not None and crs.is_geographic:
            from pyproj import CRS, Geod

            geod = CRS.from_user_input(crs).get_geod()
            center = ds.bounds
            lon = (center.left + center.right) / 2.0
            lat = (center.bottom + center.top) / 2.0
            dx = abs(float(transform.a))
            dy = abs(float(transform.e))
            _, _, wx = geod.inv(lon, lat, lon + dx, lat)
            _, _, wy = geod.inv(lon, lat, lon, lat + dy)
            pixel_m2 = abs(wx * wy)
        unique, counts = numpy.unique(values.astype("int64"), return_counts=True)
        return {str(int(v)): float(c) * pixel_m2 / 1e6 for v, c in zip(unique, counts)}


# ------------------------------------------------------------ 9. set_jaccard_gte

_FILTER_RE = re.compile(r"^\s*([A-Za-z_][\w]*)\s*(==|!=)\s*(.+?)\s*$")


def check_set_jaccard_gte(
    target: str, raw: Mapping[str, Any], *, workspace: str | Path | None = None
) -> Any:
    kind = "set_jaccard_gte"
    if not target or not Path(target).exists():
        return _vr(kind, target, False, "集合数据文件不存在")
    key_field = str(raw.get("key_field") or "")
    filter_expr = str(raw.get("filter_expr") or "").strip()
    columns, rows = _load_set_rows(target)
    if not rows:
        return _vr(kind, target, False, "集合数据为空")
    if key_field:
        key_col = _column(columns, key_field)
        if key_col is None:
            return _vr(kind, target, False, f"缺少键列 {key_field}")
    else:
        key_col = columns[0] if columns else None
    if key_col is None:
        return _vr(kind, target, False, "找不到集合键列")

    if filter_expr:
        parsed = _parse_filter(filter_expr)
        if parsed is None:
            return _vr(kind, target, False, f"非法过滤表达式（只支持 col == val / col != val）: {filter_expr}")
        col, op, want = parsed
        col_name = _column(columns, col)
        if col_name is None:
            return _vr(kind, target, False, f"过滤列不存在: {col}")
        rows = [r for r in rows if _filter_match(r.get(col_name), op, want)]
    actual = {_canon(r.get(key_col)) for r in rows if str(r.get(key_col) or "").strip()}
    expected = {_canon(v) for v in (raw.get("expected_set") or [])}
    metric = str(raw.get("metric") or "jaccard").lower()
    threshold = raw.get("min_value")
    if threshold is None:
        threshold = raw.get("min_jaccard")
    if threshold is None:
        return _vr(kind, target, False, "缺少 min_value / min_jaccard")
    threshold = float(threshold)
    if metric == "recall":
        score = len(actual & expected) / float(len(expected)) if expected else 1.0
    elif metric == "precision":
        score = len(actual & expected) / float(len(actual)) if actual else 0.0
    else:
        score = _jaccard(actual, expected)
    failures = [] if score >= threshold else [f"{metric}={score:.4f} < {threshold:g}"]
    if raw.get("min_precision") is not None:
        precision = len(actual & expected) / float(len(actual)) if actual else 0.0
        if precision < float(raw["min_precision"]):
            failures.append(f"precision={precision:.4f} < {raw['min_precision']}")
    return _vr(kind, target, not failures, f"{metric}={score:.4f} n_actual={len(actual)} n_expected={len(expected)}")


def _load_set_rows(path: str) -> tuple[list[str], list[dict[str, Any]]]:
    p = Path(path)
    suffix = p.suffix.lower()
    if suffix == ".json":
        data = _read_json(p)
        if isinstance(data, Mapping):
            for key in ("defects", "items", "features", "results"):
                if isinstance(data.get(key), list):
                    data = data[key]
                    break
            else:
                data = [data]
        if not isinstance(data, list):
            return [], []
        rows = [dict(item) for item in data if isinstance(item, Mapping)]
        return (list(rows[0].keys()) if rows else []), rows
    if suffix in {".csv", ".txt"}:
        rows = _read_csv_rows(p)
        return (list(rows[0].keys()) if rows else []), rows
    return _read_table(p)


def _parse_filter(expr: str) -> tuple[str, str, str] | None:
    match = _FILTER_RE.match(expr)
    if not match:
        return None
    col, op, raw_val = match.group(1), match.group(2), match.group(3).strip()
    if not raw_val:
        return None
    if len(raw_val) >= 2 and raw_val[0] == raw_val[-1] and raw_val[0] in {"'", '"'}:
        return col, op, raw_val[1:-1]
    return col, op, raw_val


def _filter_match(value: Any, op: str, want: str) -> bool:
    left = str(value).strip()
    low = want.strip().lower()
    if low in {"true", "false"}:
        hit = left.lower() == low
    else:
        hit = _close(value, want)
    return hit if op == "==" else not hit


# ------------------------------------------------------------ 10. carto_qc_ok


def check_carto_qc_ok(
    target: str, raw: Mapping[str, Any], *, workspace: str | Path | None = None
) -> Any:
    kind = "carto_qc_ok"
    if not target:
        return _vr(kind, target, False, "缺少成图路径")
    path = Path(target)
    if path.is_dir():
        images = sorted(path.glob("*.png"))
        if not images:
            return _vr(kind, target, False, "目录下没有 PNG 成图")
    elif path.is_file():
        images = [path]
    else:
        return _vr(kind, target, False, "成图不存在")

    failures: list[str] = []
    details: list[str] = []
    for image in images:
        spec = _load_spec_for_image(image)
        verdict, detail = _carto_one(image, spec, raw)
        details.append(f"{image.name}: {detail}")
        if not verdict:
            failures.append(f"{image.name}: {detail}")
    ok = not failures
    return _vr(kind, target, ok, "；".join(failures[:3] if failures else details[:3]))


def _load_spec_for_image(image: Path) -> dict[str, Any]:
    for cand in (image.with_suffix(".spec.json"), Path(str(image) + ".spec.json")):
        if cand.is_file():
            try:
                data = _read_json(cand)
            except Exception:
                return {}
            return data if isinstance(data, dict) else {}
    return {}


def _norm_box_mm(raw: Any, width_mm: float, height_mm: float) -> tuple[float, float, float, float] | None:
    if not isinstance(raw, (list, tuple)) or len(raw) != 4:
        return None
    try:
        x, y, w, h = (float(v) for v in raw)
    except (TypeError, ValueError):
        return None
    if max(abs(x), abs(y), abs(w), abs(h)) <= 1.5:
        return (x * width_mm, y * height_mm, w * width_mm, h * height_mm)
    return (x, y, w, h)


def _box_tuple(raw: Any) -> tuple[float, float, float, float] | None:
    if isinstance(raw, (list, tuple)) and len(raw) == 4:
        try:
            return tuple(float(v) for v in raw)  # type: ignore[return-value]
        except (TypeError, ValueError):
            return None
    if isinstance(raw, Mapping) and all(k in raw for k in ("x", "y", "w", "h")):
        try:
            return (float(raw["x"]), float(raw["y"]), float(raw["w"]), float(raw["h"]))
        except (TypeError, ValueError):
            return None
    return None


def _boxes_overlap(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> bool:
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    return not (ax + aw <= bx or bx + bw <= ax or ay + ah <= by or by + bh <= ay)


def _adapt_gate_spec(spec: Mapping[str, Any], image_path: Path, raw: Mapping[str, Any]) -> dict[str, Any]:
    from PIL import Image
    renderer = dict(spec.get("renderer") or {})
    dpi = _num(renderer.get("dpi")) or _num(spec.get("dpi")) or 300.0
    with Image.open(image_path) as img:
        px_w, px_h = img.size
    page = dict(spec.get("page") or {})
    page.setdefault("width_mm", px_w / dpi * 25.4)
    page.setdefault("height_mm", px_h / dpi * 25.4)
    width_mm, height_mm = float(page["width_mm"]), float(page["height_mm"])

    out = dict(spec)
    out["page"] = page
    out["dpi"] = dpi
    out["renderer"] = renderer
    if not out.get("crs_epsg"):
        out["crs_epsg"] = renderer.get("crs_epsg")

    labels = renderer.get("legend_labels") or spec.get("legend_labels") or []
    if not renderer.get("legend_entries") and labels:
        colors = _sample_cmap_colors(renderer, len(labels))
        entries = []
        for idx, label in enumerate(labels):
            entry: dict[str, Any] = {"label": str(label)}
            if idx < len(colors):
                entry["color"] = colors[idx]
            entries.append(entry)
        renderer["legend_entries"] = entries

    if _box_tuple(out.get("map_frame")) is None:
        out["map_frame"] = _norm_box_mm(renderer.get("map_frame_bbox_norm"), width_mm, height_mm) or (
            0.0,
            0.0,
            width_mm,
            height_mm,
        )

    legend = dict(out.get("legend") or {})
    legend.setdefault("needed", True)
    if _box_tuple(legend) is None:
        box = _norm_box_mm(renderer.get("legend_bbox_norm"), width_mm, height_mm)
        if box:
            x, y, w, h = box
            legend.update({"x": x, "y": y, "w": w, "h": h})
            frame = _box_tuple(out.get("map_frame"))
            legend["outside"] = bool(frame and not _boxes_overlap(box, frame))
    legend.setdefault("precision", int(_num(raw.get("max_legend_decimals")) or 2))
    out["legend"] = legend

    scale_bar = dict(out.get("scale_bar") or {})
    divisions = renderer.get("scale_bar_divisions_m") or []
    if not scale_bar:
        scale_bar = {"visible": bool(divisions), "divisions_m": list(divisions), "unit": "m"}
    out["scale_bar"] = scale_bar

    if renderer.get("data_categories") and not out.get("data_categories"):
        out["data_categories"] = renderer["data_categories"]
    return out


def _sample_cmap_colors(renderer: Mapping[str, Any], count: int) -> list[str]:
    if count <= 0:
        return []
    palette = renderer.get("palette")
    if isinstance(palette, (list, tuple)) and palette:
        return [str(c) for c in palette]
    name = str(renderer.get("cmap_name") or renderer.get("color_ramp") or "")
    if not name:
        return []
    try:
        matplotlib = _need("matplotlib")
        cmap = matplotlib.colormaps[name]
    except Exception:
        try:
            import matplotlib.cm as cm  # type: ignore

            cmap = cm.get_cmap(name)
        except Exception:
            return []
    colors: list[str] = []
    for i in range(count):
        pos = (i + 0.5) / count
        rgba = cmap(float(pos))
        colors.append("#%02x%02x%02x" % tuple(int(round(float(c) * 255)) for c in rgba[:3]))
    return colors


def _carto_one(image: Path, spec: Mapping[str, Any], raw: Mapping[str, Any]) -> tuple[bool, str]:
    from PIL import Image
    adapted = _adapt_gate_spec(spec, image, raw)
    from ..cartography import gate

    wanted = ["H2", "H3", "H6", "H8", "H10", "H12"]
    result = gate.evaluate_hard_checks(adapted, image_path=str(image), only=wanted)
    by_id = {str(c.get("check_id")): c for c in result.get("checks") or []}
    failures: list[str] = []
    notes: list[str] = []

    min_dpi = raw.get("min_dpi")
    if min_dpi is not None:
        with Image.open(image) as img:
            info_dpi = img.info.get("dpi")
        dpi_val = None
        if isinstance(info_dpi, (list, tuple)) and info_dpi:
            dpi_val = _num(info_dpi[0])
        elif info_dpi:
            dpi_val = _num(info_dpi)
        if dpi_val is None:
            dpi_val = _num((adapted.get("renderer") or {}).get("dpi"))
        if dpi_val is None or dpi_val < float(min_dpi):
            failures.append(f"dpi={dpi_val} < {min_dpi}")
        else:
            notes.append(f"dpi={dpi_val:g}")

    def measured(check_id: str) -> Mapping[str, Any]:
        return (by_id.get(check_id) or {}).get("measured") or {}

    if raw.get("max_legend_overlap") is not None:
        cov = _num(measured("H2").get("coverage_ratio"))
        if cov is None:
            failures.append("H2 图例压盖不可量测")
        elif cov > float(raw["max_legend_overlap"]):
            failures.append(f"图例环带墨迹 {cov:.3f} > {raw['max_legend_overlap']}")
        else:
            notes.append(f"legend_cov={cov:.3f}")

    if raw.get("max_label_collision") is not None:
        rate = _num(measured("H3").get("collision_rate"))
        if rate is None:
            failures.append("H3 注记碰撞不可量测")
        elif rate > float(raw["max_label_collision"]):
            failures.append(f"注记碰撞率 {rate:.4f} > {raw['max_label_collision']}")
        else:
            notes.append(f"label_collision={rate:.4f}")

    if raw.get("min_delta_e00") is not None:
        delta = _num(measured("H8").get("min_delta_e00"))
        if delta is None:
            failures.append("H8 色盲 ΔE00 不可量测（缺图例色值）")
        elif delta < float(raw["min_delta_e00"]):
            failures.append(f"ΔE00={delta:.2f} < {raw['min_delta_e00']}")
        else:
            notes.append(f"deltaE00={delta:.2f}")

    if raw.get("no_wgs84_metric_scalebar"):
        h6 = by_id.get("H6") or {}
        if h6.get("ok") is None:
            failures.append("H6 比例尺/CRS 不可量测")
        elif h6.get("ok") is False:
            failures.append(str(h6.get("detail") or "地理坐标系下绘制米制比例尺"))

    if raw.get("legend_covers_all_categories"):
        h12 = by_id.get("H12") or {}
        if h12.get("ok") is None:
            failures.append("H12 分类图例覆盖不可量测（缺 data_categories）")
        elif h12.get("ok") is False:
            failures.append(str(h12.get("detail") or "图例遗漏类别"))

    max_decimals = raw.get("max_legend_decimals")
    if max_decimals is not None:
        labels = [
            str(entry.get("label") or "")
            for entry in ((adapted.get("renderer") or {}).get("legend_entries") or [])
        ]
        worst = 0
        for label in labels:
            for match in _DECIMAL_RE.findall(label):
                worst = max(worst, len(match))
        if worst > int(max_decimals):
            failures.append(f"图例小数位 {worst} > {max_decimals}")
        else:
            notes.append(f"legend_decimals={worst}")

    min_mid = raw.get("min_midclass_pixel_ratio")
    if min_mid is not None:
        ratio = _midclass_pixel_ratio(image)
        if ratio is None:
            failures.append("中间级像素比例不可量测")
        elif ratio < float(min_mid):
            failures.append(f"中间级像素比例 {ratio:.3f} < {min_mid}")
        else:
            notes.append(f"midclass={ratio:.3f}")

    return (not failures), ("；".join(failures) if failures else " ".join(notes))


def _midclass_pixel_ratio(image: Path) -> float | None:
    from PIL import Image
    numpy = _need("numpy")
    try:
        with Image.open(image) as img:
            arr = numpy.asarray(img.convert("RGB")).astype("float32")
    except Exception:
        return None
    flat = arr.reshape(-1, 3)
    non_bg = flat[~numpy.all(flat >= 245.0, axis=1)]
    if non_bg.size == 0:
        return 0.0
    lum = 0.299 * non_bg[:, 0] + 0.587 * non_bg[:, 1] + 0.114 * non_bg[:, 2]
    lo, hi = float(lum.min()), float(lum.max())
    if hi - lo < 1.0:
        return 0.0
    band_lo, band_hi = lo + 0.33 * (hi - lo), lo + 0.67 * (hi - lo)
    mid = ((lum >= band_lo) & (lum <= band_hi)).sum()
    return float(mid) / float(lum.size)


# ------------------------------------------------------ 11. vlm_blind_score_gte


def check_vlm_blind_score_gte(
    target: str, raw: Mapping[str, Any], *, workspace: str | Path | None = None
) -> Any:
    kind = "vlm_blind_score_gte"
    score_file = raw.get("score_file") or _env(ENV_BLIND_SCORES_FILE)
    if not score_file:
        return _pending(kind, target)
    path = Path(_resolve_aux(score_file, workspace, target))
    if not path.is_file():
        return _pending(kind, target)
    try:
        data = _read_json(path)
    except Exception:
        return _pending(kind, target)
    entry = _find_blind_entry(data, target, raw)
    if not isinstance(entry, Mapping):
        return _pending(kind, target)
    scores = entry.get("scores")
    if not isinstance(scores, Mapping) or len(scores) < 10:
        return _pending(kind, target)
    try:
        from ..cartography.visual_critic import DIMS, calc_total

        normalized = {str(k): int(scores[k]) for k in DIMS}
        total = calc_total(normalized)
        min_dim = min(normalized.values())
    except Exception as exc:
        return _vr(kind, target, False, f"盲评分解析失败: {str(exc)[:120]}")
    min_score = float(raw.get("min_score", 85.0) or 85.0)
    min_dim_score = float(raw.get("min_dim_score", 6.0) or 6.0)
    failures = []
    if total < min_score:
        failures.append(f"total={total:.1f} < {min_score:g}")
    if min_dim < min_dim_score:
        failures.append(f"min_dim={min_dim} < {min_dim_score:g}")
    detail = f"recalc_total={total:.1f} min_dim={min_dim} (自报 total 不采信)"
    if failures:
        detail = "；".join(failures) + " | " + detail
    return _vr(kind, target, not failures, detail)


def _env(name: str) -> str:
    import os

    return str(os.environ.get(name) or "")


def _pending(kind: str, target: str) -> Any:
    return _vr(kind, target, False, "pending_blind: 待异构 VLM 盲评回填", error_type=ENV_PENDING_BLIND)


def _find_blind_entry(data: Any, target: str, raw: Mapping[str, Any]) -> Mapping[str, Any] | None:
    if isinstance(data, Mapping) and isinstance(data.get("scores"), Mapping):
        return data
    target_str = str(target or "")
    run_key = str(raw.get("run_key") or "")
    keys = [
        run_key,
        target_str,
        Path(target_str).name if target_str else "",
        str(raw.get("image") or ""),
        str(raw.get("task") or ""),
    ]
    keys = [k for k in keys if k]
    if isinstance(data, Mapping):
        for key in keys:
            value = data.get(key)
            if isinstance(value, Mapping):
                return value
        if not keys and len(data) == 1:
            only = next(iter(data.values()))
            if isinstance(only, Mapping) and isinstance(only.get("scores"), Mapping):
                return only
        return None
    if isinstance(data, list):
        for key in keys:
            for item in data:
                if not isinstance(item, Mapping):
                    continue
                item_run_key = str(item.get("run_key") or "")
                # 带 run_key 的条目绝不经由 task 等低精度键串用到其他 run。
                if run_key and item_run_key and item_run_key != run_key:
                    continue
                for field in ("run_key", "key", "id", "image", "path", "file", "task"):
                    if str(item.get(field) or "") == key:
                        return item
        if not keys and len(data) == 1 and isinstance(data[0], Mapping):
            return data[0]
    return None


# ------------------------------------------ 12. 纯 Python 接管的既有断言


def check_pure_python_builtin(
    kind: str,
    target: str,
    expected: Any,
    raw: Mapping[str, Any],
    *,
    workspace: str | Path | None = None,
) -> Any:
    if kind == "file_exists":
        ok = bool(target) and Path(target).exists()
        return _vr(kind, target, ok, "" if ok else "文件不存在")
    if kind == "image_not_blank":
        return _image_not_blank(kind, target)
    if kind == "shared_legend_bounds":
        return _shared_legend_bounds(kind, target, expected, raw)
    if kind in {"vector_exists", "raster_exists"}:
        if not target or not Path(target).exists():
            return _vr(kind, target, False, "数据集不存在")
        if kind == "raster_exists":
            rasterio = _need("rasterio")
            try:
                with rasterio.open(target):
                    pass
                return _vr(kind, target, True, "")
            except Exception as exc:
                return _vr(kind, target, False, f"栅格无法打开: {str(exc)[:100]}")
        pyogrio = _need("pyogrio")
        try:
            pyogrio.read_info(target)
            return _vr(kind, target, True, "")
        except Exception as exc:
            return _vr(kind, target, False, f"矢量无法打开: {str(exc)[:100]}")
    if kind == "feature_count_equal":
        pyogrio = _need("pyogrio")
        if not Path(target).exists():
            return _vr(kind, target, False, "矢量不存在")
        count = int(pyogrio.read_info(target).get("features") or 0)
        ok = int(expected) == count
        return _vr(kind, target, ok, f"count={count} expected={expected}")
    if kind == "fields_present":
        pyogrio = _need("pyogrio")
        if not Path(target).exists():
            return _vr(kind, target, False, "矢量不存在")
        fields = _info_fields(pyogrio.read_info(target))
        required = expected if isinstance(expected, (list, tuple)) else [expected]
        missing = [str(f) for f in required if _column(fields, str(f)) is None]
        return _vr(kind, target, not missing, f"missing={missing}")
    if kind == "join_null_rate_below":
        columns, rows = _read_table(target)
        field = _column(columns, str(raw.get("field") or ""))
        if field is None:
            return _vr(kind, target, False, f"缺少字段 {raw.get('field')}")
        nulls = sum(1 for r in rows if str(r.get(field) if r.get(field) is not None else "").strip() == "")
        rate = nulls / float(len(rows)) if rows else 1.0
        limit = float(expected if expected is not None else 0.05)
        return _vr(kind, target, rate <= limit, f"null_rate({field})={rate:.4f} expected<={limit:g}")
    if kind == "field_stats_between":
        stat = str(raw.get("stat") or "mean").lower()
        if stat == "median_rel_residual":
            return _median_rel_residual(kind, target, expected, raw, workspace)
        columns, rows = _read_table(target)
        field = _column(columns, str(raw.get("field") or ""))
        if field is None:
            return _vr(kind, target, False, f"缺少字段 {raw.get('field')}")
        values = [v for v in (_num(r.get(field)) for r in rows) if v is not None]
        value = _stat(values, stat)
        try:
            lo, hi = float(expected[0]), float(expected[1])
        except Exception:
            return _vr(kind, target, False, f"非法区间: {expected!r}")
        ok = value is not None and lo <= value <= hi
        return _vr(kind, target, ok, f"{stat}({field})={value} expected in [{lo:g},{hi:g}]")
    if kind == "field_values_subset":
        columns, rows = _read_table(target)
        field = _column(columns, str(raw.get("field") or ""))
        if field is None:
            return _vr(kind, target, False, f"缺少字段 {raw.get('field')}")
        allowed = raw.get("allowed")
        if allowed is None:
            allowed = expected if isinstance(expected, (list, tuple)) else [expected]
        allowed_set = {_canon(v) for v in allowed}
        bad = sorted({str(r.get(field)).strip() for r in rows if _canon(r.get(field)) not in allowed_set})
        return _vr(kind, target, not bad, f"unexpected={bad[:8]}")
    if kind == "extent_matches_reference":
        return _extent_matches(kind, target, raw, workspace)
    if kind in {"crs_wkid", "crs_wkid_in"}:
        wkid = _epsg_of(target) if Path(target).exists() else None
        if kind == "crs_wkid":
            ok = wkid is not None and int(wkid) == int(expected)
            return _vr(kind, target, ok, f"wkid={wkid} expected={expected}")
        allowed = expected if isinstance(expected, (list, tuple)) else [expected]
        ok = wkid is not None and int(wkid) in {int(a) for a in allowed}
        return _vr(kind, target, ok, f"wkid={wkid} allowed={allowed}")
    if kind == "raster_cell_size_between":
        return _raster_cell_size(kind, target, expected)
    if kind == "raster_stat_between":
        return _raster_stat(kind, target, expected, raw)
    return None


def _image_not_blank(kind: str, target: str) -> Any:
    from PIL import Image
    if not target or not Path(target).is_file():
        return _vr(kind, target, False, "图片不存在")
    try:
        with Image.open(target) as img:
            gray = img.convert("L")
            lo, hi = gray.getextrema()
            size = img.size
    except Exception as exc:
        return _vr(kind, target, False, f"图片读取失败: {str(exc)[:100]}")
    ok = hi > lo
    return _vr(kind, target, ok, f"size={size} gray=[{lo},{hi}]")


def _shared_legend_bounds(kind: str, target: str, expected: Any, raw: Mapping[str, Any]) -> Any:
    directory = Path(target)
    cfg = expected if isinstance(expected, Mapping) else (raw.get("value") if isinstance(raw.get("value"), Mapping) else {})
    min_files = int(cfg.get("min_files") or 2)
    pattern = str(raw.get("pattern") or "*.spec.json")
    if not directory.is_dir():
        return _vr(kind, target, False, f"目录不存在: {directory}")
    files = sorted(directory.glob(pattern))
    if len(files) < min_files:
        return _vr(kind, target, False, f"只找到 {len(files)} 份 spec，少于 {min_files}")
    bounds_map: dict[str, list[float]] = {}
    for path in files:
        try:
            data = _read_json(path)
        except Exception:
            return _vr(kind, target, False, f"{path.name} 解析失败")
        bounds = _spec_bounds(data if isinstance(data, Mapping) else {})
        if not bounds:
            return _vr(kind, target, False, f"{path.name} 没有分级信息")
        bounds_map[path.name] = bounds
    unique = {tuple(v) for v in bounds_map.values()}
    ok = len(unique) == 1
    return _vr(kind, target, ok, f"{len(bounds_map)} 份图共用 {len(unique)} 套分级")


def _spec_bounds(data: Mapping[str, Any]) -> list[float] | None:
    renderer = data.get("renderer") if isinstance(data.get("renderer"), Mapping) else {}
    for source in (renderer, data):
        for key in ("applied_bounds", "explicit_bounds", "class_bounds"):
            raw = source.get(key) if isinstance(source, Mapping) else None
            if isinstance(raw, (list, tuple)) and len(raw) >= 2:
                try:
                    return [float(x) for x in raw]
                except (TypeError, ValueError):
                    continue
    for item in data.get("decisions") or []:
        if isinstance(item, Mapping) and str(item.get("key", "")).lower() in {
            "explicit_bounds",
            "applied_bounds",
            "class_bounds",
        }:
            raw = item.get("value")
            if isinstance(raw, (list, tuple)) and raw:
                try:
                    return [float(x) for x in raw]
                except (TypeError, ValueError):
                    pass
    for note in data.get("notes") or []:
        match = re.search(r"\[\s*([\d.,\s]+?)\s*\]", str(note))
        if match:
            try:
                values = [float(x) for x in match.group(1).split(",") if x.strip()]
            except ValueError:
                continue
            if values:
                return values
    return None


def _extent_matches(
    kind: str, target: str, raw: Mapping[str, Any], workspace: str | Path | None
) -> Any:
    reference = _resolve_aux(raw.get("reference"), workspace, target)
    tol_m = raw.get("tol_m")
    if tol_m is None:
        return None  # 无 tol_m：老 arcpy 口径，不接管
    if not target or not Path(target).exists():
        return _vr(kind, target, False, "目标矢量不存在")
    if not reference or not Path(reference).exists():
        return _vr(kind, target, False, "参照矢量不存在")
    pyproj = _need("pyproj")
    tb = _vector_bounds(target)
    rb = _vector_bounds(reference)
    if tb is None or rb is None:
        return _vr(kind, target, False, "范围不可读取")
    tcrs, rcrs = _vector_crs(target), _vector_crs(reference)
    try:
        from pyproj import CRS, Transformer

        t_crs = CRS.from_user_input(tcrs)
        r_crs = CRS.from_user_input(rcrs)
        if t_crs.is_geographic:
            # 地理系目标：两边都投到等积 6933，再按米制包络比对
            ref_to = Transformer.from_crs(r_crs, CRS.from_epsg(6933), always_xy=True)
            tgt_to = Transformer.from_crs(t_crs, CRS.from_epsg(6933), always_xy=True)
            rc = _bounds_of(ref_to.transform(x, y) for x, y in _corners(rb))
            tc = _bounds_of(tgt_to.transform(x, y) for x, y in _corners(tb))
        else:
            # 投影系目标：参照四角重投影后取包络（不是逐角配对——投影会旋转）
            tr = Transformer.from_crs(r_crs, t_crs, always_xy=True)
            rc = _bounds_of(tr.transform(x, y) for x, y in _corners(rb))
            tc = tuple(float(v) for v in tb)
    except Exception as exc:
        return _vr(kind, target, False, f"跨 CRS 范围换算失败: {str(exc)[:100]}")
    diffs = [abs(a - b) for a, b in zip(tc, rc)]
    worst = max(diffs) if diffs else float("inf")
    ok = worst <= float(tol_m)
    return _vr(kind, target, ok, f"max_diff_m={worst:.2f} tol={tol_m}")


def _bounds_of(points) -> tuple[float, float, float, float]:
    xs, ys = [], []
    for x, y in points:
        xs.append(float(x))
        ys.append(float(y))
    return (min(xs), min(ys), max(xs), max(ys))


def _corners(bounds: Sequence[float]) -> list[tuple[float, float]]:
    xmin, ymin, xmax, ymax = (float(v) for v in bounds)
    return [(xmin, ymin), (xmax, ymin), (xmax, ymax), (xmin, ymax)]


def _median_rel_residual(
    kind: str, target: str, expected: Any, raw: Mapping[str, Any], workspace: str | Path | None
) -> Any:
    reference = _resolve_aux(raw.get("reference"), workspace, target)
    if not reference or not Path(reference).exists():
        return _vr(kind, target, False, "参照矢量不存在")
    columns, rows = _read_table(target)
    field = _column(columns, str(raw.get("field") or ""))
    if field is None:
        return _vr(kind, target, False, f"缺少字段 {raw.get('field')}")
    ref_columns, ref_rows = _read_table(reference)
    key_t = _key_column(columns, raw)
    key_r = _key_column(ref_columns, raw)
    geoms, crs_text = _read_geoms(reference)
    if key_r is None:
        return _vr(kind, target, False, "参照矢量缺少主键列")
    if len(geoms) != len(ref_rows):
        return _vr(kind, target, False, f"参照几何数 {len(geoms)} != 属性行数 {len(ref_rows)}")
    ref_area: dict[str, float] = {}
    for row, geom in zip(ref_rows, geoms):
        shapely = _need("shapely")
        valid = geom if geom.is_valid else shapely.make_valid(geom)
        ref_area[str(row.get(key_r) or "").strip()] = _geo_area_m2([valid], crs_text) / 1e6
    pairs: list[float] = []
    for idx, row in enumerate(rows):
        got = _num(row.get(field))
        if got is None:
            continue
        if key_t is not None:
            want = ref_area.get(str(row.get(key_t) or "").strip())
        else:
            want = list(ref_area.values())[idx] if idx < len(ref_area) else None
        if want is None or want == 0:
            continue
        pairs.append(abs(got - want) / abs(want))
    if not pairs:
        return _vr(kind, target, False, "无可比对行")
    pairs.sort()
    mid = len(pairs) // 2
    median = pairs[mid] if len(pairs) % 2 else (pairs[mid - 1] + pairs[mid]) / 2.0
    limit = float(expected if expected is not None else 0.0)
    ok = median <= limit
    return _vr(kind, target, ok, f"median_rel_residual={median:.6f} tol={limit:g} n={len(pairs)}")


def _raster_cell_size(kind: str, target: str, expected: Any) -> Any:
    rasterio = _need("rasterio")
    if not target or not Path(target).exists():
        return _vr(kind, target, False, "栅格不存在")
    try:
        lo, hi = float(expected[0]), float(expected[1])
    except Exception:
        return _vr(kind, target, False, f"非法区间: {expected!r}")
    with rasterio.open(target) as ds:
        dx, dy = abs(float(ds.res[0])), abs(float(ds.res[1]))
        crs = ds.crs
        if crs is not None and crs.is_geographic:
            from pyproj import CRS

            geod = CRS.from_user_input(crs).get_geod()
            b = ds.bounds
            lon, lat = (b.left + b.right) / 2.0, (b.bottom + b.top) / 2.0
            _, _, wx = geod.inv(lon, lat, lon + dx, lat)
            _, _, wy = geod.inv(lon, lat, lon, lat + dy)
            dx, dy = abs(wx), abs(wy)
        crs_text = str(crs)
    bad = [axis for axis, value in (("x", dx), ("y", dy)) if not (lo <= value <= hi)]
    return _vr(kind, target, not bad, f"cell_m x={dx:.2f} y={dy:.2f} crs={crs_text} expected in [{lo:g},{hi:g}]")


def _raster_stat(kind: str, target: str, expected: Any, raw: Mapping[str, Any]) -> Any:
    rasterio = _need("rasterio")
    numpy = _need("numpy")
    if not target or not Path(target).exists():
        return _vr(kind, target, False, "栅格不存在")
    stat = str(raw.get("stat") or "sum").lower()
    with rasterio.open(target) as ds:
        band = ds.read(1, masked=True)
        data = band.compressed() if hasattr(band, "compressed") else band.reshape(-1)
        data = data[numpy.isfinite(data)]
    if data.size == 0:
        return _vr(kind, target, False, "栅格没有有效像元")
    value = _stat([float(v) for v in data], stat)
    try:
        lo, hi = float(expected[0]), float(expected[1])
    except Exception:
        return _vr(kind, target, False, f"非法区间: {expected!r}")
    ok = value is not None and lo <= value <= hi
    return _vr(kind, target, ok, f"{stat}={value} expected in [{lo:g},{hi:g}]")


# ---------------------------------------------------------------- 分发入口


def is_pure_python_task(assertions: Sequence[Mapping[str, Any]]) -> bool:
    """全部断言都能在 ``S8_GEO_PYTHON``（无 ArcPy）里确定性评估。"""
    items = list(assertions or [])
    if not items:
        return False
    return all(str(item.get("type") or "") in S8_PURE_PYTHON_KINDS for item in items)


def run_s8_assertion(
    kind: str,
    target: str,
    expected: Any,
    raw: Mapping[str, Any],
    *,
    workspace: str | Path | None = None,
    backend: str = "arcpy",
) -> Any:
    """S8 断言分发；返回 ``None`` 表示「这个 kind 不由本模块接管」。"""
    kind = str(kind or "").strip()
    if kind not in S8_PURE_PYTHON_KINDS:
        return None
    s8_backend = str(backend or "").strip().lower() == "s8_python"
    taken = (
        s8_backend
        or kind in _NEW_KINDS
        or (kind in _LEGACY_EXTENDED and _legacy_extended(kind, target, raw))
    )
    if not taken:
        return None
    try:
        if kind == "json_field_check":
            return check_json_field(target, raw, workspace=workspace)
        if kind == "topology_clean":
            return check_topology_clean(target, raw, workspace=workspace)
        if kind == "csv_conservation_ok":
            return check_csv_conservation(target, raw, workspace=workspace)
        if kind == "csv_stat_between":
            return check_csv_stat_between(target, raw, workspace=workspace)
        if kind == "field_values_between":
            return check_field_values_between(target, raw, workspace=workspace)
        if kind == "raster_grid_aligned":
            return check_raster_grid_aligned(target, raw, workspace=workspace)
        if kind == "raster_values_subset":
            return check_raster_values_subset(target, raw, workspace=workspace)
        if kind == "transition_matrix_conserved":
            return check_transition_matrix_conserved(target, raw, workspace=workspace)
        if kind == "set_jaccard_gte":
            return check_set_jaccard_gte(target, raw, workspace=workspace)
        if kind == "carto_qc_ok":
            return check_carto_qc_ok(target, raw, workspace=workspace)
        if kind == "vlm_blind_score_gte":
            return check_vlm_blind_score_gte(target, raw, workspace=workspace)
        verdict = check_pure_python_builtin(kind, target, expected, raw, workspace=workspace)
        if verdict is None and s8_backend:
            return _vr(kind, target, False, "s8_python 后端未实现该断言")
        return verdict
    except _MissingDependency as exc:
        return _vr(kind, target, False, str(exc))
    except Exception as exc:  # 断言执行异常必须显式判负，不能让它冒泡成"通过"
        return _vr(kind, target, False, f"断言执行异常: {str(exc)[:160]}")


def _legacy_extended(kind: str, target: str, raw: Mapping[str, Any]) -> bool:
    if kind == "extent_matches_reference":
        return raw.get("tol_m") is not None
    if kind == "field_stats_between":
        return str(raw.get("stat") or "").lower() == "median_rel_residual"
    if kind == "field_values_subset":
        return Path(str(target or "")).suffix.lower() == ".csv"
    return False
