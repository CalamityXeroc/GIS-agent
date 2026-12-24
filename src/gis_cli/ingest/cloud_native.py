# -*- coding: utf-8 -*-
"""云原生空间数据底座 A（P4-1a）：GeoParquet + DuckDB 离线高速通道。

设计硬边界：
1. **模块顶层零重依赖**：绝不在顶层 import ``duckdb`` / ``pyarrow`` /
   ``geopandas`` / ``shapely`` / ``pandas``，全部在函数体内延迟导入；
2. **离线优先、绝不隐式联网**：DuckDB 查询绝不自动执行 ``INSTALL spatial``
   或 ``INSTALL httpfs``；仅当本地已离线安装 ``spatial`` 扩展时才 ``LOAD spatial``；
3. **SQL 安全 fail-closed**：只读视图仅允许单条 ``SELECT`` / ``WITH``，
   拦截写操作、``ATTACH``、``COPY``、``INSTALL``、``LOAD`` 与分号多语句；
   分组聚合的列名与聚合函数一律先过实际 schema 与白名单校验。
"""

from __future__ import annotations

import csv
import datetime as _dt
import decimal
import json
import math
import re
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

from .csv_points import IngestError

MISSING_CLOUD_MSG = "读取 GeoParquet 需安装可选依赖 [cloud]（duckdb 或 pyarrow/geopandas）"
MISSING_CONVERT_MSG = "转换 GeoParquet 需安装可选依赖 [cloud]/[gdal]（geopandas 与 duckdb 或 pyarrow）"

_IDENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_METRIC_EXPR_RE = re.compile(
    r"^\s*(sum|avg|min|max|count)\s*\(\s*(\*|[A-Za-z_][A-Za-z0-9_]*)\s*\)\s*$",
    re.IGNORECASE,
)
_ALLOWED_AGG_FUNCS = frozenset({"sum", "avg", "min", "max", "count"})
_ALLOWED_COMPRESSIONS = frozenset({"zstd", "snappy", "gzip", "brotli", "uncompressed"})
_CONVERT_SRC_EXTS = frozenset({".shp", ".gpkg", ".geojson", ".json"})

_FORBIDDEN_SQL_RE = re.compile(
    r"\b("
    r"COPY|ATTACH|DETACH|INSTALL|LOAD|CREATE|DROP|INSERT|UPDATE|DELETE|"
    r"ALTER|REPLACE|TRUNCATE|MERGE|GRANT|REVOKE|PRAGMA|SET|RESET|"
    r"EXPORT|IMPORT|CALL|EXECUTE|USE|CHECKPOINT|VACUUM"
    r")\b",
    re.IGNORECASE,
)
_READONLY_START_RE = re.compile(r"^\s*(SELECT|WITH)\b", re.IGNORECASE)
_STRUCT_FIELD_RE = re.compile(r'("([^"]+)"|([A-Za-z_][A-Za-z0-9_]*))\s+')


def _strip_sql_comments_and_strings(sql: str) -> str:
    """剥离 SQL 注释与单引号字符串字面量，供只读门禁做关键字与分号扫描。"""
    out: list[str] = []
    i = 0
    n = len(sql)
    while i < n:
        ch = sql[i]
        nxt = sql[i + 1] if i + 1 < n else ""
        # 行注释 -- ...
        if ch == "-" and nxt == "-":
            i += 2
            while i < n and sql[i] != "\n":
                i += 1
            out.append(" ")
            continue
        # 块注释 /* ... */
        if ch == "/" and nxt == "*":
            i += 2
            while i + 1 < n and not (sql[i] == "*" and sql[i + 1] == "/"):
                i += 1
            i += 2
            out.append(" ")
            continue
        # 单引号字符串 '...'（支持 '' 转义）
        if ch == "'":
            i += 1
            while i < n:
                if sql[i] == "'":
                    if i + 1 < n and sql[i + 1] == "'":
                        i += 2
                        continue
                    i += 1
                    break
                i += 1
            out.append(" '' ")
            continue
        out.append(ch)
        i += 1
    return "".join(out)


def _strip_leading_comments(sql: str) -> str:
    i = 0
    n = len(sql)
    while i < n:
        while i < n and sql[i].isspace():
            i += 1
        if i + 1 < n and sql[i] == "-" and sql[i + 1] == "-":
            i += 2
            while i < n and sql[i] != "\n":
                i += 1
            continue
        if i + 1 < n and sql[i] == "/" and sql[i + 1] == "*":
            i += 2
            while i + 1 < n and not (sql[i] == "*" and sql[i + 1] == "/"):
                i += 1
            i += 2
            continue
        break
    return sql[i:]


def _validate_readonly_sql(sql: str) -> str:
    """只允许单条 SELECT / WITH 只读查询；写操作/挂载/扩展/多语句一律 fail-closed。"""
    if not isinstance(sql, str) or not sql.strip():
        raise IngestError("SQL 查询不能为空")
    if "\x00" in sql:
        raise IngestError("SQL 包含非法空字节")
    raw = sql.strip()
    if raw.endswith(";"):
        raw = raw[:-1].rstrip()
    if not raw:
        raise IngestError("SQL 查询不能为空")
    sanitized = _strip_sql_comments_and_strings(raw)
    if ";" in sanitized:
        raise IngestError("只读查询禁止包含分号或多语句")
    head = _strip_leading_comments(raw)
    if not _READONLY_START_RE.match(head):
        raise IngestError("只读查询仅允许单条 SELECT 或 WITH 语句")
    hit = _FORBIDDEN_SQL_RE.search(sanitized)
    if hit:
        raise IngestError(f"只读查询拒绝关键字：{hit.group(1).upper()}")
    return raw


def _validate_where_clause(where: str) -> str:
    """校验聚合过滤子句，拒绝注释、分号与非只读关键字。"""
    if not isinstance(where, str) or not where.strip():
        raise IngestError("where 条件不能为空串")
    if "\x00" in where:
        raise IngestError("where 条件包含非法空字节")
    if "--" in where or "/*" in where:
        raise IngestError("where 条件禁止包含 SQL 注释")
    sanitized = _strip_sql_comments_and_strings(where)
    if ";" in sanitized:
        raise IngestError("where 条件禁止包含分号或多语句")
    hit = _FORBIDDEN_SQL_RE.search(sanitized)
    if hit:
        raise IngestError(f"where 条件拒绝关键字：{hit.group(1).upper()}")
    return where.strip()


def _sql_string_literal(value: str) -> str:
    if "\x00" in value:
        raise IngestError("SQL 字符串参数包含非法空字节")
    return "'" + value.replace("'", "''") + "'"


def _sql_path_literal(path: Path) -> str:
    return _sql_string_literal(path.resolve().as_posix())


def _quote_ident(name: str) -> str:
    if "\x00" in name:
        raise IngestError("列名包含非法空字节")
    return '"' + name.replace('"', '""') + '"'


def _safe_view_name(view_name: str) -> str:
    if not isinstance(view_name, str) or not _IDENT_RE.match(view_name):
        raise IngestError(f"非法视图名：{view_name!r}（仅允许字母/数字/下划线且不以数字开头）")
    return view_name


def _try_load_spatial(con: Any) -> bool:
    """仅当本地已离线安装 DuckDB spatial 扩展时加载；绝不执行 INSTALL。"""
    try:
        row = con.execute(
            "SELECT installed, loaded FROM duckdb_extensions() WHERE extension_name = 'spatial'"
        ).fetchone()
    except Exception:
        return False
    if not row:
        return False
    installed, loaded = bool(row[0]), bool(row[1])
    if loaded:
        return True
    if not installed:
        return False
    try:
        con.execute("LOAD spatial")
        return True
    except Exception:
        return False


def _json_safe(value: Any) -> Any:
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, decimal.Decimal):
        num = float(value)
        return num if math.isfinite(num) else None
    if isinstance(value, (bytes, bytearray, memoryview)):
        return f"<bytes:{len(value)}>"
    if isinstance(value, (_dt.datetime, _dt.date, _dt.time)):
        return value.isoformat()
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    return str(value)


def _sample_text(value: Any) -> str | None:
    if value is None:
        return None
    if isinstance(value, (bytes, bytearray, memoryview)):
        return None
    text = str(value).strip()
    if not text:
        return None
    return text[:80]


def _parse_geo_metadata(raw: Any) -> dict[str, Any] | None:
    if raw is None:
        return None
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, (bytes, bytearray, memoryview)):
        try:
            text = bytes(raw).decode("utf-8")
        except UnicodeDecodeError:
            return None
    elif isinstance(raw, str):
        text = raw
    else:
        return None
    try:
        data = json.loads(text)
    except ValueError:
        return None
    return data if isinstance(data, dict) else None


def _extract_crs_info(crs_obj: Any) -> tuple[str, int | None]:
    if not crs_obj:
        return "", None
    if isinstance(crs_obj, dict):
        name = str(crs_obj.get("name") or "")
        cid = crs_obj.get("id")
        if isinstance(cid, dict):
            authority = str(cid.get("authority") or "").upper()
            code = cid.get("code")
            if authority == "EPSG" and code is not None:
                try:
                    wkid = int(code)
                    return name or f"EPSG:{wkid}", wkid
                except (TypeError, ValueError):
                    pass
        return name, None
    if isinstance(crs_obj, str):
        text = crs_obj.strip()
        m = re.match(r"^EPSG[:/]\s*(\d+)$", text, re.IGNORECASE)
        if m:
            wkid = int(m.group(1))
            return f"EPSG:{wkid}", wkid
        return text, None
    return "", None


def _normalize_geom_type(geometry_types: Any) -> str:
    if not isinstance(geometry_types, (list, tuple)):
        return ""
    cleaned = [str(g).strip() for g in geometry_types if str(g).strip()]
    unique = list(dict.fromkeys(cleaned))
    if not unique:
        return ""
    return unique[0] if len(unique) == 1 else "Mixed"


def _normalize_bbox(raw_bbox: Any) -> list[float] | None:
    if not isinstance(raw_bbox, (list, tuple)):
        return None
    try:
        nums = [float(x) for x in raw_bbox]
    except (TypeError, ValueError):
        return None
    if not all(math.isfinite(x) for x in nums):
        return None
    if len(nums) == 4:
        return nums
    if len(nums) == 6:
        # GeoParquet 3D bbox: [xmin, ymin, zmin, xmax, ymax, zmax]
        return [nums[0], nums[1], nums[3], nums[4]]
    return None


def _duckdb_type_to_catalog(dtype: str) -> str:
    upper = str(dtype or "").upper()
    if upper in {"GEOMETRY", "BLOB", "WKB_BLOB"}:
        return "Geometry" if upper == "GEOMETRY" else "Blob"
    if upper.startswith(("TINYINT", "SMALLINT", "INTEGER", "BIGINT", "HUGEINT", "INT", "UINT", "UTINYINT", "USMALLINT", "UBIGINT")):
        return "Integer"
    if upper.startswith(("FLOAT", "DOUBLE", "DECIMAL", "REAL")):
        return "Double"
    if upper.startswith("BOOL"):
        return "Boolean"
    if upper.startswith(("DATE", "TIMESTAMP")):
        return "Date"
    if upper.startswith(("VARCHAR", "CHAR", "STRING", "TEXT")):
        return "String"
    return str(dtype or "String")


def _extract_geo_fields(
    geo_meta: dict[str, Any] | None,
) -> tuple[str, str, str, int | None, str, list[float] | None]:
    """从 GeoParquet geo JSON 中提取核心元数据元组。"""
    if not geo_meta:
        return "", "", "", None, "", None
    geo_version = str(geo_meta.get("version") or "")
    primary_col = str(geo_meta.get("primary_column") or "")
    columns = geo_meta.get("columns") if isinstance(geo_meta.get("columns"), dict) else {}
    if not primary_col and columns:
        primary_col = str(next(iter(columns)))
    col_meta = columns.get(primary_col) if isinstance(columns.get(primary_col), dict) else {}
    crs_name, wkid = _extract_crs_info(col_meta.get("crs"))
    geom_type = _normalize_geom_type(col_meta.get("geometry_types"))
    extent = _normalize_bbox(col_meta.get("bbox"))
    return primary_col, geo_version, crs_name, wkid, geom_type, extent


def _describe_with_duckdb(file_path: Path) -> dict[str, Any]:
    import duckdb  # type: ignore[import-not-found]

    path_str = str(file_path)
    con = duckdb.connect(database=":memory:")
    try:
        geo_meta: dict[str, Any] | None = None
        try:
            kv_rows = con.execute(
                "SELECT key, value FROM parquet_kv_metadata(?)", [path_str]
            ).fetchall()
            for key, value in kv_rows:
                k = key.decode("utf-8", errors="ignore") if isinstance(key, (bytes, bytearray)) else str(key)
                if k == "geo":
                    geo_meta = _parse_geo_metadata(value)
                    break
        except Exception:
            geo_meta = None

        row_count: int | None = None
        try:
            meta_rows = con.execute(
                "SELECT num_rows FROM parquet_file_metadata(?)", [path_str]
            ).fetchall()
            if meta_rows:
                row_count = sum(int(r[0]) for r in meta_rows if r[0] is not None)
        except Exception:
            row_count = None
        if row_count is None:
            row_count = int(
                con.execute("SELECT COUNT(*) FROM read_parquet(?)", [path_str]).fetchone()[0]
            )

        compression = ""
        try:
            comp_rows = con.execute(
                "SELECT DISTINCT compression FROM parquet_metadata(?) WHERE compression IS NOT NULL",
                [path_str],
            ).fetchall()
            comps = sorted({str(r[0]).upper() for r in comp_rows if r[0]})
            compression = ",".join(comps)
        except Exception:
            compression = ""

        desc_rows = con.execute(
            "DESCRIBE SELECT * FROM read_parquet(?)", [path_str]
        ).fetchall()
        geom_col, geo_version, crs_name, wkid, geom_type, extent = _extract_geo_fields(geo_meta)

        has_geom_dtype = False
        col_entries: list[tuple[str, str, bool]] = []
        for row in desc_rows:
            col_name = str(row[0])
            col_type = str(row[1] or "")
            nullable = str(row[2] or "YES").upper() != "NO"
            if col_type.upper() == "GEOMETRY":
                has_geom_dtype = True
                if not geom_col:
                    geom_col = col_name
            col_entries.append((col_name, col_type, nullable))

        is_geoparquet = geo_meta is not None
        kind = "vector" if (is_geoparquet or has_geom_dtype) else "table"

        # 采样（跳过几何/二进制列），供 Catalog 字段预览
        sample_cols = [
            name
            for name, dtype, _ in col_entries
            if name != geom_col
            and dtype.upper() not in {"GEOMETRY", "BLOB", "WKB_BLOB"}
            and not dtype.upper().startswith("STRUCT(")
        ][:40]
        samples_map: dict[str, list[str]] = {c: [] for c in sample_cols}
        if sample_cols:
            sel = ", ".join(_quote_ident(c) for c in sample_cols)
            try:
                sample_rows = con.execute(
                    f"SELECT {sel} FROM read_parquet(?) LIMIT 20", [path_str]
                ).fetchall()
                for srow in sample_rows:
                    for c, val in zip(sample_cols, srow):
                        bucket = samples_map[c]
                        if len(bucket) >= 3:
                            continue
                        text = _sample_text(val)
                        if text is not None:
                            bucket.append(text)
            except Exception:
                pass

        # 若 geo 元数据缺 bbox 且存在 bbox struct 列，则补算全局范围
        if extent is None and kind == "vector":
            bbox_info = _detect_bbox_struct({name: dtype for name, dtype, _ in col_entries})
            if bbox_info is not None:
                bcol, (xmin_f, ymin_f, xmax_f, ymax_f) = bbox_info
                bc = _quote_ident(bcol)
                try:
                    erow = con.execute(
                        f"SELECT MIN({bc}.{_quote_ident(xmin_f)}), MIN({bc}.{_quote_ident(ymin_f)}), "
                        f"MAX({bc}.{_quote_ident(xmax_f)}), MAX({bc}.{_quote_ident(ymax_f)}) "
                        "FROM read_parquet(?)",
                        [path_str],
                    ).fetchone()
                    if erow and all(v is not None for v in erow):
                        extent = _normalize_bbox(list(erow))
                except Exception:
                    pass

        fields = [
            {
                "name": name,
                "alias": "",
                "type": _duckdb_type_to_catalog(dtype),
                "length": 0,
                "nullable": nullable,
                "samples": samples_map.get(name, []),
            }
            for name, dtype, nullable in col_entries
            if name != geom_col
        ]

        return {
            "path": path_str,
            "kind": kind,
            "container": "",
            "name": file_path.stem,
            "crs_name": crs_name,
            "wkid": wkid,
            "geom_type": geom_type,
            "feature_count": row_count,
            "extent": extent,
            "fields": fields,
            "extra": {
                "format": "geoparquet" if is_geoparquet else "parquet",
                "geometry_column": geom_col,
                "geo_version": geo_version,
                "compression": compression,
                "engine": "duckdb",
            },
        }
    finally:
        con.close()


def _describe_with_pyarrow(file_path: Path) -> dict[str, Any]:
    import pyarrow.parquet as pq  # type: ignore[import-not-found]

    pf = pq.ParquetFile(str(file_path))
    meta = pf.metadata
    kv = meta.metadata or {}
    geo_meta = _parse_geo_metadata(kv.get(b"geo"))
    geom_col, geo_version, crs_name, wkid, geom_type, extent = _extract_geo_fields(geo_meta)
    is_geoparquet = geo_meta is not None
    kind = "vector" if is_geoparquet else "table"

    compression = ""
    if meta.num_row_groups > 0:
        comps = {
            str(meta.row_group(0).column(i).compression).upper()
            for i in range(meta.num_columns)
        }
        compression = ",".join(sorted(c for c in comps if c))

    schema = pf.schema_arrow
    sample_table = None
    if meta.num_rows > 0 and meta.num_row_groups > 0:
        try:
            sample_table = pf.read_row_group(0).slice(0, 20)
        except Exception:
            sample_table = None

    fields: list[dict[str, Any]] = []
    for fld in schema:
        if fld.name == geom_col:
            continue
        samples: list[str] = []
        if sample_table is not None and fld.name in sample_table.column_names:
            for raw in sample_table[fld.name].to_pylist():
                text = _sample_text(raw)
                if text is not None:
                    samples.append(text)
                if len(samples) >= 3:
                    break
        fields.append(
            {
                "name": fld.name,
                "alias": "",
                "type": _duckdb_type_to_catalog(str(fld.type)),
                "length": 0,
                "nullable": bool(fld.nullable),
                "samples": samples,
            }
        )

    return {
        "path": str(file_path),
        "kind": kind,
        "container": "",
        "name": file_path.stem,
        "crs_name": crs_name,
        "wkid": wkid,
        "geom_type": geom_type,
        "feature_count": int(meta.num_rows),
        "extent": extent,
        "fields": fields,
        "extra": {
            "format": "geoparquet" if is_geoparquet else "parquet",
            "geometry_column": geom_col,
            "geo_version": geo_version,
            "compression": compression,
            "engine": "pyarrow",
        },
    }


def _describe_with_geopandas(file_path: Path) -> dict[str, Any]:
    import geopandas as gpd  # type: ignore[import-not-found]

    gdf = gpd.read_parquet(str(file_path))
    geom_col = str(gdf.geometry.name)
    crs_name = ""
    wkid: int | None = None
    if gdf.crs is not None:
        wkid = gdf.crs.to_epsg()
        crs_name = gdf.crs.name or (f"EPSG:{wkid}" if wkid else "")
    geom_types = sorted(gdf.geometry.geom_type.dropna().unique().tolist())
    extent = _normalize_bbox(list(gdf.total_bounds)) if len(gdf) > 0 else None
    fields = []
    for col in gdf.columns:
        if col == geom_col:
            continue
        samples = [
            t for t in (_sample_text(v) for v in gdf[col].head(20).tolist()) if t is not None
        ][:3]
        fields.append(
            {
                "name": str(col),
                "alias": "",
                "type": str(gdf[col].dtype),
                "length": 0,
                "nullable": True,
                "samples": samples,
            }
        )
    return {
        "path": str(file_path),
        "kind": "vector",
        "container": "",
        "name": file_path.stem,
        "crs_name": crs_name,
        "wkid": int(wkid) if wkid is not None else None,
        "geom_type": _normalize_geom_type(geom_types),
        "feature_count": int(len(gdf)),
        "extent": extent,
        "fields": fields,
        "extra": {
            "format": "geoparquet",
            "geometry_column": geom_col,
            "geo_version": "",
            "compression": "",
            "engine": "geopandas",
        },
    }


def describe_geoparquet(path: str | Path) -> dict[str, Any]:
    """读取 ``.parquet`` / ``.geoparquet`` 元数据并返回与 ``ingest/formats.py`` 对齐的字典。

    解析优先级：① ``duckdb``（零联网、原生读取 ``parquet_kv_metadata``）；
    ② ``pyarrow.parquet``；③ ``geopandas``；全部缺失时抛出 ``IngestError``。
    """
    file_path = Path(path)
    if not file_path.is_file():
        raise IngestError(f"文件不存在：{file_path}")

    errors: list[str] = []
    try:
        import duckdb  # noqa: F401
    except ImportError:
        errors.append("duckdb missing")
    else:
        return _describe_with_duckdb(file_path)

    try:
        import pyarrow.parquet  # noqa: F401
    except ImportError:
        errors.append("pyarrow missing")
    else:
        return _describe_with_pyarrow(file_path)

    try:
        import geopandas  # noqa: F401
    except ImportError:
        errors.append("geopandas missing")
    else:
        try:
            return _describe_with_geopandas(file_path)
        except Exception as exc:
            raise IngestError(f"读取 GeoParquet 失败：{file_path}：{exc}") from exc

    raise IngestError(MISSING_CLOUD_MSG)


def query_geoparquet_duckdb(
    path: str | Path,
    sql: str,
    *,
    params: Sequence[Any] | None = None,
    limit: int = 10_000,
    view_name: str = "dataset",
) -> dict[str, Any]:
    """在内存 DuckDB 中将目标 Parquet 注册为只读视图并执行受限 ``SELECT``/``WITH`` 查询。"""
    file_path = Path(path)
    if not file_path.is_file():
        raise IngestError(f"文件不存在：{file_path}")
    safe_view = _safe_view_name(view_name)
    cleaned_sql = _validate_readonly_sql(sql)
    limit_int = int(limit)
    if limit_int <= 0:
        raise IngestError(f"limit 必须为正整数，收到：{limit}")

    try:
        import duckdb  # type: ignore[import-not-found]
    except ImportError as exc:
        raise IngestError(MISSING_CLOUD_MSG) from exc

    t0 = time.perf_counter()
    con = duckdb.connect(database=":memory:")
    try:
        spatial_loaded = _try_load_spatial(con)
        path_lit = _sql_path_literal(file_path)
        con.execute(
            f"CREATE OR REPLACE TEMP VIEW {_quote_ident(safe_view)} "
            f"AS SELECT * FROM read_parquet({path_lit})"
        )
        wrapped = f"SELECT * FROM ({cleaned_sql}) AS _q LIMIT {limit_int + 1}"
        cursor = con.execute(wrapped, list(params)) if params is not None else con.execute(wrapped)
        columns = [str(d[0]) for d in (cursor.description or [])]
        raw_rows = cursor.fetchall()
        truncated = len(raw_rows) > limit_int
        if truncated:
            raw_rows = raw_rows[:limit_int]
        rows = [[_json_safe(cell) for cell in row] for row in raw_rows]
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "columns": columns,
            "rows": rows,
            "row_count": len(rows),
            "truncated": truncated,
            "elapsed_ms": round(elapsed_ms, 2),
            "spatial_extension_loaded": spatial_loaded,
        }
    except IngestError:
        raise
    except Exception as exc:
        raise IngestError(f"DuckDB 查询失败：{exc}") from exc
    finally:
        con.close()


def _detect_bbox_struct(schema_map: Mapping[str, str]) -> tuple[str, tuple[str, str, str, str]] | None:
    """检测 GeoParquet 1.1 ``bbox`` struct 列及其子字段名（支持 xmin/minx 两种命名）。"""
    for name, dtype in schema_map.items():
        if name.lower() != "bbox":
            continue
        if not str(dtype or "").upper().startswith("STRUCT("):
            continue
        inner = str(dtype)[7:-1]
        subfields: dict[str, str] = {}
        for m in _STRUCT_FIELD_RE.finditer(inner):
            fname = m.group(2) or m.group(3)
            if fname:
                subfields[fname.lower()] = fname
        if {"xmin", "ymin", "xmax", "ymax"}.issubset(subfields):
            return name, (
                subfields["xmin"],
                subfields["ymin"],
                subfields["xmax"],
                subfields["ymax"],
            )
        if {"minx", "miny", "maxx", "maxy"}.issubset(subfields):
            return name, (
                subfields["minx"],
                subfields["miny"],
                subfields["maxx"],
                subfields["maxy"],
            )
    return None


def _compile_metrics(
    metrics: Mapping[str, str],
    schema_map: Mapping[str, str],
) -> list[str]:
    """将指标映射校验并编译为白名单 SQL 聚合表达式。

    同时支持两种写法：
    1. ``{"area": "sum", "id": "count"}``（键为列名，值为白名单聚合函数）；
    2. ``{"total_area": "sum(area)", "n": "count(*)"}``（键为输出别名，值为 ``func(col)``）。
    """
    if not metrics:
        raise IngestError("metrics 不能为空")
    exprs: list[str] = []
    for key, spec in metrics.items():
        key_str = str(key).strip()
        spec_str = str(spec).strip()
        lower_spec = spec_str.lower()
        if lower_spec in _ALLOWED_AGG_FUNCS:
            if key_str == "*":
                if lower_spec != "count":
                    raise IngestError(f"聚合函数 {lower_spec} 不支持 '*'")
                exprs.append("COUNT(*) AS \"count\"")
                continue
            if key_str not in schema_map:
                raise IngestError(f"未知聚合列：{key_str}（可用列：{', '.join(schema_map)}）")
            alias = f"{lower_spec}_{key_str}"
            exprs.append(f"{lower_spec.upper()}({_quote_ident(key_str)}) AS {_quote_ident(alias)}")
            continue
        m = _METRIC_EXPR_RE.match(spec_str)
        if m:
            func = m.group(1).lower()
            target = m.group(2)
            if not _IDENT_RE.match(key_str):
                raise IngestError(f"非法指标别名：{key_str!r}")
            if target == "*":
                if func != "count":
                    raise IngestError(f"聚合函数 {func} 不支持 '*'")
                exprs.append(f"COUNT(*) AS {_quote_ident(key_str)}")
                continue
            if target not in schema_map:
                raise IngestError(f"未知聚合列：{target}（可用列：{', '.join(schema_map)}）")
            exprs.append(f"{func.upper()}({_quote_ident(target)}) AS {_quote_ident(key_str)}")
            continue
        raise IngestError(
            f"非法聚合指标 {key_str!r}: {spec_str!r}（仅允许 {'/'.join(sorted(_ALLOWED_AGG_FUNCS))}）"
        )
    return exprs


def geoparquet_aggregate(
    path: str | Path,
    *,
    group_by: Sequence[str],
    metrics: Mapping[str, str],
    where: str | None = None,
    bbox: Sequence[float] | None = None,
    bbox_columns: tuple[str, str, str, str] | None = None,
    out_csv: str | Path | None = None,
) -> dict[str, Any]:
    """面向十万至百万级图斑/属性表的 DuckDB 高速分组聚合入口（支持 bbox 空间下推过滤）。"""
    file_path = Path(path)
    if not file_path.is_file():
        raise IngestError(f"文件不存在：{file_path}")

    try:
        import duckdb  # type: ignore[import-not-found]
    except ImportError as exc:
        raise IngestError(MISSING_CLOUD_MSG) from exc

    t0 = time.perf_counter()
    con = duckdb.connect(database=":memory:")
    try:
        path_lit = _sql_path_literal(file_path)
        desc_rows = con.execute(f"DESCRIBE SELECT * FROM read_parquet({path_lit})").fetchall()
        schema_map: dict[str, str] = {str(r[0]): str(r[1] or "") for r in desc_rows}

        group_cols = [str(c) for c in group_by]
        for col in group_cols:
            if col not in schema_map:
                raise IngestError(f"未知分组列：{col}（可用列：{', '.join(schema_map)}）")
        metric_exprs = _compile_metrics(metrics, schema_map)

        where_parts: list[str] = []
        params: list[Any] = []
        bbox_applied = False

        if bbox is not None:
            norm_bbox = _normalize_bbox(list(bbox))
            if norm_bbox is None:
                raise IngestError("bbox 必须为 4 个有限数值 [minx, miny, maxx, maxy]")
            minx, miny, maxx, maxy = norm_bbox
            if minx > maxx or miny > maxy:
                raise IngestError(f"bbox 上下界非法：{norm_bbox}")
            if bbox_columns is not None:
                if len(bbox_columns) != 4:
                    raise IngestError("bbox_columns 必须包含 4 个列名：(xmin, ymin, xmax, ymax)")
                c_xmin, c_ymin, c_xmax, c_ymax = (str(c) for c in bbox_columns)
                for col in (c_xmin, c_ymin, c_xmax, c_ymax):
                    if col not in schema_map:
                        raise IngestError(f"未知 bbox 列：{col}（可用列：{', '.join(schema_map)}）")
                where_parts.append(
                    f"({_quote_ident(c_xmax)} >= ? AND {_quote_ident(c_xmin)} <= ? "
                    f"AND {_quote_ident(c_ymax)} >= ? AND {_quote_ident(c_ymin)} <= ?)"
                )
            else:
                detected = _detect_bbox_struct(schema_map)
                if detected is None:
                    raise IngestError(
                        "数据集不含 GeoParquet bbox struct 列，请显式传入 bbox_columns=(xmin, ymin, xmax, ymax)"
                    )
                bcol, (f_xmin, f_ymin, f_xmax, f_ymax) = detected
                bc = _quote_ident(bcol)
                where_parts.append(
                    f"({bc}.{_quote_ident(f_xmax)} >= ? AND {bc}.{_quote_ident(f_xmin)} <= ? "
                    f"AND {bc}.{_quote_ident(f_ymax)} >= ? AND {bc}.{_quote_ident(f_ymin)} <= ?)"
                )
            params.extend([minx, maxx, miny, maxy])
            bbox_applied = True

        if where is not None:
            safe_where = _validate_where_clause(where)
            where_parts.append(f"({safe_where})")

        select_parts = [_quote_ident(c) for c in group_cols] + metric_exprs
        sql = f"SELECT {', '.join(select_parts)} FROM read_parquet({path_lit})"
        if where_parts:
            sql += f" WHERE {' AND '.join(where_parts)}"
        if group_cols:
            group_clause = ", ".join(_quote_ident(c) for c in group_cols)
            sql += f" GROUP BY {group_clause} ORDER BY {group_clause}"

        cursor = con.execute(sql, params) if params else con.execute(sql)
        columns = [str(d[0]) for d in (cursor.description or [])]
        rows = [[_json_safe(cell) for cell in row] for row in cursor.fetchall()]

        out_csv_path: Path | None = None
        if out_csv is not None:
            out_csv_path = Path(out_csv)
            out_csv_path.parent.mkdir(parents=True, exist_ok=True)
            with out_csv_path.open("w", encoding="utf-8-sig", newline="") as fh:
                writer = csv.writer(fh)
                writer.writerow(columns)
                writer.writerows(rows)

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return {
            "columns": columns,
            "rows": rows,
            "row_count": len(rows),
            "elapsed_ms": round(elapsed_ms, 2),
            "bbox_applied": bbox_applied,
            "out_csv": str(out_csv_path) if out_csv_path is not None else None,
        }
    except IngestError:
        raise
    except Exception as exc:
        raise IngestError(f"GeoParquet 聚合失败：{exc}") from exc
    finally:
        con.close()


def _convert_with_duckdb(
    gdf: Any,
    dst: Path,
    *,
    compression: str,
    include_bbox: bool,
) -> dict[str, Any]:
    """当未安装 pyarrow 时，使用 DuckDB 写出带 GeoParquet 1.1 ``geo`` 元数据的文件。"""
    import duckdb  # type: ignore[import-not-found]
    import pandas as pd  # type: ignore[import-not-found]

    geom_col = str(gdf.geometry.name)
    non_geom_cols = [str(c) for c in gdf.columns if c != geom_col]
    df = pd.DataFrame({c: gdf[c].tolist() for c in non_geom_cols})
    wkbs = [bytes(b) if b is not None else None for b in gdf.geometry.to_wkb()]
    df[geom_col] = wkbs

    geom_types = sorted(gdf.geometry.geom_type.dropna().unique().tolist())
    extent = _normalize_bbox(list(gdf.total_bounds)) if len(gdf) > 0 else None

    col_meta: dict[str, Any] = {
        "encoding": "WKB",
        "geometry_types": geom_types,
    }
    if extent is not None:
        col_meta["bbox"] = extent
    if gdf.crs is not None:
        try:
            col_meta["crs"] = gdf.crs.to_json_dict()
        except Exception:
            pass

    if include_bbox:
        bounds = gdf.geometry.bounds
        df["__bbox_xmin"] = [float(v) if math.isfinite(v) else None for v in bounds["minx"]]
        df["__bbox_ymin"] = [float(v) if math.isfinite(v) else None for v in bounds["miny"]]
        df["__bbox_xmax"] = [float(v) if math.isfinite(v) else None for v in bounds["maxx"]]
        df["__bbox_ymax"] = [float(v) if math.isfinite(v) else None for v in bounds["maxy"]]
        col_meta["covering"] = {
            "bbox": {
                "xmin": ["bbox", "xmin"],
                "ymin": ["bbox", "ymin"],
                "xmax": ["bbox", "xmax"],
                "ymax": ["bbox", "ymax"],
            }
        }

    geo_meta = {
        "version": "1.1.0",
        "primary_column": geom_col,
        "columns": {geom_col: col_meta},
    }
    geo_json = json.dumps(geo_meta, ensure_ascii=False)

    con = duckdb.connect(database=":memory:")
    try:
        con.register("_src_gdf", df)
        dst_lit = _sql_path_literal(dst)
        geo_lit = _sql_string_literal(geo_json)
        comp_sql = compression.upper()
        if include_bbox:
            select_sql = (
                "SELECT * EXCLUDE (__bbox_xmin, __bbox_ymin, __bbox_xmax, __bbox_ymax), "
                "STRUCT_PACK(xmin := __bbox_xmin, ymin := __bbox_ymin, "
                "xmax := __bbox_xmax, ymax := __bbox_ymax) AS bbox FROM _src_gdf"
            )
        else:
            select_sql = "SELECT * FROM _src_gdf"
        con.execute(
            f"COPY ({select_sql}) TO {dst_lit} "
            f"(FORMAT PARQUET, COMPRESSION {comp_sql}, KV_METADATA {{geo: {geo_lit}}})"
        )
    finally:
        con.close()

    return {"extent": extent, "engine": "duckdb"}


def convert_to_geoparquet(
    src_path: str | Path,
    dst_path: str | Path,
    *,
    compression: str = "zstd",
    include_bbox: bool = True,
) -> dict[str, Any]:
    """将 ``.shp`` / ``.gpkg`` / ``.geojson`` 转为带 ``geo`` 元数据与 ``bbox`` 覆盖列的 GeoParquet。"""
    src = Path(src_path)
    dst = Path(dst_path)
    if not src.is_file():
        raise IngestError(f"源文件不存在：{src}")
    if src.suffix.lower() not in _CONVERT_SRC_EXTS:
        raise IngestError(
            f"不支持转换为 GeoParquet 的格式：{src.suffix or '(无后缀)'}（只认 .shp / .gpkg / .geojson）"
        )
    comp = str(compression or "zstd").strip().lower()
    if comp not in _ALLOWED_COMPRESSIONS:
        raise IngestError(
            f"不支持的压缩格式：{compression!r}（仅允许 {'/'.join(sorted(_ALLOWED_COMPRESSIONS))}）"
        )

    try:
        import geopandas as gpd  # type: ignore[import-not-found]
    except ImportError as exc:
        raise IngestError(MISSING_CONVERT_MSG) from exc

    gdf = gpd.read_file(str(src))
    dst.parent.mkdir(parents=True, exist_ok=True)
    extent = _normalize_bbox(list(gdf.total_bounds)) if len(gdf) > 0 else None
    engine = "geopandas"

    try:
        gdf.to_parquet(
            str(dst),
            compression=comp if comp != "uncompressed" else None,
            write_covering_bbox=bool(include_bbox),
        )
    except ImportError:
        try:
            meta = _convert_with_duckdb(
                gdf, dst, compression=comp, include_bbox=bool(include_bbox)
            )
            extent = meta["extent"]
            engine = meta["engine"]
        except ImportError as exc:
            raise IngestError(MISSING_CONVERT_MSG) from exc

    crs_name = ""
    wkid: int | None = None
    if gdf.crs is not None:
        wkid = gdf.crs.to_epsg()
        crs_name = gdf.crs.name or (f"EPSG:{wkid}" if wkid else "")

    return {
        "output": str(dst),
        "feature_count": int(len(gdf)),
        "compression": comp,
        "include_bbox": bool(include_bbox),
        "crs": crs_name,
        "wkid": int(wkid) if wkid is not None else None,
        "extent": extent,
        "size_bytes": dst.stat().st_size,
        "engine": engine,
    }


__all__ = [
    "MISSING_CLOUD_MSG",
    "MISSING_CONVERT_MSG",
    "convert_to_geoparquet",
    "describe_geoparquet",
    "geoparquet_aggregate",
    "query_geoparquet_duckdb",
]
