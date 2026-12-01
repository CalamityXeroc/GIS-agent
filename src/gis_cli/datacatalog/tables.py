# -*- coding: utf-8 -*-
"""属性表读取：把真实数据文件读成「字段清单 + 行」，交给 catalog 行缓存。

为什么先落缓存再查询（DAIR-328）：属性表要服务端分页/排序/筛选，而 ArcPy 的
``SearchCursor`` 只有 ``where_clause`` 字符串、没有参数化，也没有排序/分页。
所以这里**只做一次全表读取**（受 :data:`store.MAX_CACHE_ROWS` 限制），之后
所有查询都在 catalog 的 SQLite 行缓存上用绑定参数完成——用户输入永远不会
被拼进 SQL 或 ``where_clause``。

读取路径按格式分流：

- ``.geojson/.json``：标准库直读；
- ``.csv``：标准库直读（UTF-8 / GBK 自动回退）；
- ``.dbf``：标准库直读（编码按 ``.cpg`` → 头部 LDID → 试探兜底）；
- ``.xlsx/.xlsm``：标准库直读（ZIP + XML，日期按数字格式还原）；
- ``.gpkg`` 内的图层：SQLite 只读连接；
- ``.shp`` / ``.gdb`` 要素类：ArcPy 内核（一次 ``SearchCursor``）；无 arcpy 时
  抛 :class:`TableReadError`（503 + 原因），而不是崩。

所有上限都写在这里，调用方不需要重复判断：行数、字段数、单元格长度、
文件大小（``.geojson`` 直读时的内存保护）。
"""

from __future__ import annotations

import codecs
import csv
import json
import math
import sqlite3
import struct
from datetime import datetime
from pathlib import Path
from typing import Any

from .. import xlsx_lite
from .store import MAX_CACHE_ROWS, MAX_CELL_CHARS
from .scanner import gdb_content_mtime

#: 字段类型里能按数值比较/排序的那些（Esri Field.type 与 SQLite 声明类型混用）。
NUMERIC_TYPES = {
    "Double",
    "Single",
    "Integer",
    "SmallInteger",
    "BigInteger",
    "OID",
    "Float",
    "Float32",
    "Float64",
    "Int16",
    "Int32",
    "Int64",
    "Decimal",
    "REAL",
    "NUMERIC",
    "INTEGER",
    "FLOAT",
}

#: 直读格式的体积上限：超过就不进内存（提示改用内核/GDAL 或抽稀）。
MAX_DIRECT_BYTES = 64 * 1024 * 1024
#: 字段数上限：属性表宽到 120 列已经没有可用性，缓存也不再涨。
MAX_FIELDS = 120
#: GeoJSON 推断字段类型时最多看多少个要素（避免为推断类型扫全表）。
TYPE_SAMPLE_ROWS = 500

#: 能直读的属性表格式。
DIRECT_CSV = {".csv"}
DIRECT_JSON = {".geojson", ".json"}


class TableReadError(RuntimeError):
    """读不出属性表。``code`` 给 HTTP 层映射状态码用，``reason`` 给人看。"""

    def __init__(self, code: str, reason: str) -> None:
        super().__init__(reason)
        self.code = code
        self.reason = reason


def _cell(value: Any) -> Any:
    """单元格归一：只保留 JSON 原生类型，超长文本截断（并在 notes 里记账）。"""
    if value is None or isinstance(value, (bool, int, float)):
        return value
    if isinstance(value, (bytes, bytearray)):
        return f"<binary {len(value)} bytes>"
    text = value if isinstance(value, str) else str(value)
    return text[:MAX_CELL_CHARS]


def _infer_type(values: list[Any]) -> str:
    """按样本推断字段类型：全是整数 → Integer，全是数字 → Double，否则 String。"""
    seen_number = False
    seen_int = False
    for value in values:
        if value is None or value == "":
            continue
        if isinstance(value, bool):
            return "String"
        if isinstance(value, int):
            seen_int = True
            seen_number = True
            continue
        if isinstance(value, float):
            seen_number = True
            continue
        if isinstance(value, str):
            text = value.strip()
            try:
                number = float(text)
            except ValueError:
                return "String"
            seen_number = True
            if number.is_integer() and "." not in text and "e" not in text.lower():
                seen_int = True
    if not seen_number:
        return "String"
    return "Integer" if seen_int else "Double"


def _fields_from_rows(
    names: list[str], rows: list[dict[str, Any]], *, sample: int = TYPE_SAMPLE_ROWS
) -> list[dict[str, Any]]:
    fields = []
    for name in names[:MAX_FIELDS]:
        values = [row.get(name) for row in rows[:sample]]
        fields.append(
            {
                "name": name,
                "alias": "",
                "type": _infer_type(values),
                "length": 0,
            }
        )
    return fields


def _coerce_csv_rows(
    rows: list[dict[str, Any]], fields: list[dict[str, Any]]
) -> list[str]:
    """CSV 没有 NULL 语义，所以按推断出的字段类型把单元格改写成原生类型。

    空单元格 → ``None``（与 ArcGIS/QGIS 属性表的空值一致）；数值列转 int/float，
    否则排序会变成字符串比较（实测：``"100" < "8.0"``），分位断点也会错。
    转不动的单元格保留原文本并记一条 note，不静默丢数据。
    """
    notes: list[str] = []
    for field in fields:
        name = field["name"]
        numeric = field["type"] in NUMERIC_TYPES
        bad = 0
        for row in rows:
            value = row.get(name)
            if value is None or value == "":
                row[name] = None
                continue
            if not numeric:
                continue
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                continue
            try:
                number = float(str(value).strip())
            except (TypeError, ValueError):
                bad += 1
                continue
            row[name] = int(number) if field["type"] == "Integer" and number.is_integer() else number
        if bad:
            notes.append(f"字段 {name} 有 {bad} 个值不是数字，保留原文本")
    return notes


# --------------------------------------------------------------------- 直读
def _read_json(path: Path) -> dict[str, Any]:
    size = path.stat().st_size
    if size > MAX_DIRECT_BYTES:
        raise TableReadError(
            "too_large",
            f"GeoJSON 有 {size / 1048576:.1f}MB，超过直读上限 "
            f"{MAX_DIRECT_BYTES // 1048576}MB；请改用要素类或先抽稀",
        )
    try:
        payload = json.loads(path.read_text(encoding="utf-8", errors="replace"))
    except (OSError, ValueError) as exc:
        raise TableReadError("unreadable", f"GeoJSON 解析失败：{exc}") from exc

    features = payload.get("features") if isinstance(payload, dict) else None
    if features is None and isinstance(payload, dict) and payload.get("type") == "Feature":
        features = [payload]
    if not isinstance(features, list):
        raise TableReadError("unsupported", "该 JSON 不是 GeoJSON（没有 features 数组）")

    names: list[str] = []
    rows: list[dict[str, Any]] = []
    truncated = False
    for feature in features:
        if len(rows) >= MAX_CACHE_ROWS:
            truncated = True
            break
        properties = feature.get("properties") if isinstance(feature, dict) else None
        properties = properties if isinstance(properties, dict) else {}
        row = {}
        for key, value in properties.items():
            if len(names) < MAX_FIELDS and key not in names:
                names.append(key)
            if key in names:
                row[key] = _cell(value)
        rows.append(row)
    return {
        "fields": _fields_from_rows(names, rows),
        "rows": rows,
        "truncated": truncated,
        "source": "geojson",
        "notes": [],
    }


def _read_csv(path: Path) -> dict[str, Any]:
    size = path.stat().st_size
    if size > MAX_DIRECT_BYTES:
        raise TableReadError(
            "too_large",
            f"CSV 有 {size / 1048576:.1f}MB，超过直读上限 "
            f"{MAX_DIRECT_BYTES // 1048576}MB；请先抽稀",
        )
    last_error: Exception | None = None
    for encoding in ("utf-8-sig", "gbk"):
        try:
            with open(path, "r", encoding=encoding, newline="", errors="strict") as handle:
                reader = csv.DictReader(handle)
                names = list(reader.fieldnames or [])[:MAX_FIELDS]
                rows: list[dict[str, Any]] = []
                truncated = False
                for record in reader:
                    if len(rows) >= MAX_CACHE_ROWS:
                        truncated = True
                        break
                    rows.append({name: _cell(record.get(name)) for name in names})
            fields = _fields_from_rows(names, rows)
            notes = _coerce_csv_rows(rows, fields)
            if encoding != "utf-8-sig":
                notes.append(f"按 {encoding} 解码")
            return {
                "fields": fields,
                "rows": rows,
                "truncated": truncated,
                "source": "csv",
                "notes": notes,
            }
        except UnicodeDecodeError as exc:  # 换下一个编码再试
            last_error = exc
            continue
        except (OSError, csv.Error) as exc:
            raise TableReadError("unreadable", f"CSV 读取失败：{exc}") from exc
    raise TableReadError("unreadable", f"CSV 编码无法识别（UTF-8/GBK 都失败）：{last_error}")


def stat_key(path: Path) -> tuple[float, int]:
    """(mtime, size)；``.gdb`` 内的要素类看容器内容时间（读一次 GDB 会改目录 mtime）。"""
    try:
        stat = path.stat()
        return stat.st_mtime, stat.st_size
    except OSError:
        pass
    lowered = str(path).lower().replace("\\", "/")
    index = lowered.find(".gdb/")
    if index >= 0:
        try:
            return gdb_content_mtime(Path(str(path)[: index + 4])), 0
        except OSError:  # pragma: no cover - 目录都读不到
            return 0.0, 0
    return 0.0, 0


def split_gpkg(path: Path) -> tuple[Path, str] | None:
    """``…/x.gpkg/图层`` → (``…/x.gpkg``, 图层)；不是 gpkg 成员返回 None。"""
    text = str(path)
    lowered = text.lower().replace("\\", "/")
    index = lowered.find(".gpkg/")
    if index < 0:
        return None
    member = text[index + 6 :].strip("/\\")
    if not member:
        return None
    return Path(text[: index + 5]), member


def _quote_ident(name: str) -> str:
    """SQLite 标识符引用（名字来自库内 PRAGMA，不是用户输入；双写引号兜底）。"""
    return '"' + str(name).replace('"', '""') + '"'


def _read_gpkg(path: Path) -> dict[str, Any]:
    split = split_gpkg(path)
    if split is None:
        raise TableReadError("unsupported", "这是 .gpkg 文件本身，请选择其中的图层再打开属性表")
    container, layer = split
    if not container.is_file():
        raise TableReadError("not_found", "数据文件不存在")
    try:
        conn = sqlite3.connect(f"file:{container.as_posix()}?mode=ro", uri=True)
    except sqlite3.Error as exc:
        raise TableReadError("unreadable", f"打不开 GeoPackage：{exc}") from exc
    conn.row_factory = sqlite3.Row
    try:
        tables = {
            row[0]
            for row in conn.execute("SELECT table_name FROM gpkg_contents").fetchall()
        }
        if layer not in tables:
            raise TableReadError(
                "not_found", f"GeoPackage 里没有图层 {layer}（可用：{', '.join(sorted(tables))[:200]}）"
            )
        try:
            geometry_column = conn.execute(
                "SELECT column_name FROM gpkg_geometry_columns WHERE table_name = ?",
                (layer,),
            ).fetchone()
        except sqlite3.Error:
            geometry_column = None
        skip = {geometry_column[0]} if geometry_column else set()
        columns = [
            row["name"]
            for row in conn.execute(f"PRAGMA table_info({_quote_ident(layer)})").fetchall()
            if row["name"] not in skip
        ][:MAX_FIELDS]
        if not columns:
            raise TableReadError("unsupported", "该图层没有属性字段")
        select = ", ".join(_quote_ident(name) for name in columns)
        fetched = conn.execute(
            f"SELECT {select} FROM {_quote_ident(layer)} LIMIT ?", (MAX_CACHE_ROWS + 1,)
        ).fetchall()
    except sqlite3.Error as exc:
        raise TableReadError("unreadable", f"GeoPackage 读取失败：{exc}") from exc
    finally:
        conn.close()

    truncated = len(fetched) > MAX_CACHE_ROWS
    rows = [
        {name: _cell(row[name]) for name in columns} for row in fetched[:MAX_CACHE_ROWS]
    ]
    return {
        "fields": _fields_from_rows(columns, rows),
        "rows": rows,
        "truncated": truncated,
        "source": "gpkg",
        "notes": [],
    }


# ----------------------------------------------------------------- 独立表格文件
#: DBF 头部的语言驱动 ID（LDID，第 29 字节）→ Python 编码。只列能确定的老代码页，
#: 其余（含 0x00「未声明」）落到兜底链去试。
_DBF_LDID = {
    0x00: "ascii",
    0x01: "cp437",
    0x02: "cp850",
    0x03: "cp1252",  # Windows ANSI
    0x4D: "gbk",  # 936，简体中文
    0x4E: "cp949",
    0x4F: "cp950",
    0x57: "cp1252",
    0x58: "cp1252",
    0x59: "cp1252",
    0x64: "cp852",
    0x65: "cp866",
    0x66: "cp865",
    0xC8: "cp1250",
    0xC9: "cp1251",
    0xCA: "cp1254",
    0xCB: "cp1253",
}

#: ``.cpg`` 里常见的写法 → Python 编码（OGR / ArcGIS 写出来的几种）。
_CPG_ALIASES = {
    "utf8": "utf-8",
    "utf-8": "utf-8",
    "65001": "utf-8",
    "gbk": "gbk",
    "gb2312": "gbk",
    "gb18030": "gb18030",
    "936": "gbk",
    "cp936": "gbk",
    "ansi 936": "gbk",
    "big5": "cp950",
    "950": "cp950",
    "cp950": "cp950",
    "ascii": "ascii",
    "us-ascii": "ascii",
}

_DBF_HEADER = 32
_DBF_DESCRIPTOR = 32
_DBF_DELETED = 0x2A


class _DbfText:
    """按选定编码解 DBF 文本；个别字节解不开就替换并记账，不让整张表失败。"""

    def __init__(self, encoding: str) -> None:
        self.encoding = encoding
        self.bad = 0

    def __call__(self, raw: bytes) -> str:
        try:
            return raw.decode(self.encoding)
        except UnicodeDecodeError:
            self.bad += 1
            return raw.decode(self.encoding, errors="replace")


def _lookup_encoding(name: str) -> str | None:
    """``.cpg`` 里的编码名 → Python 编码；认不出返回 None（不猜）。"""
    text = name.strip().lower()
    if not text:
        return None
    text = _CPG_ALIASES.get(text, text)
    if text.isdigit():  # 直接写代码页号，例如 1252
        text = "cp" + text
    try:
        codecs.lookup(text)
    except LookupError:
        return None
    return text


def _dbf_cpg_encoding(path: Path) -> str | None:
    """读同名 ``.cpg``（大小写两种写法都看）。"""
    stem = path.with_suffix("")
    for candidate in (stem.with_suffix(".cpg"), stem.with_suffix(".CPG")):
        try:
            raw = candidate.read_bytes()
        except OSError:
            continue
        return _lookup_encoding(raw.decode("ascii", "ignore"))
    return None


def _dbf_encoding(path: Path, ldid: int, sample: bytes) -> tuple[str, str | None]:
    """``(编码, 兜底说明)``：``.cpg`` → 头部 LDID → gbk / utf-8 / latin-1 试解。"""
    declared = _dbf_cpg_encoding(path) or _DBF_LDID.get(ldid)
    if declared:
        try:
            sample.decode(declared)
            return declared, None
        except UnicodeDecodeError:
            pass
    for encoding in ("gbk", "utf-8", "latin-1"):
        if encoding == declared:
            continue
        try:
            sample.decode(encoding)
            return encoding, f"按 {encoding} 解码（DBF 头没声明可用编码）"
        except UnicodeDecodeError:
            continue
    return "latin-1", "按 latin-1 解码（无法判定编码）"


def _dbf_field_type(kind: str, decimals: int) -> str:
    if kind == "N":
        return "Integer" if decimals == 0 else "Double"
    if kind == "F":
        return "Double"
    if kind == "D":
        return "Date"
    if kind == "L":
        return "Boolean"
    return "String"


def _dbf_number(raw: bytes, decimals: int) -> int | float | None:
    text = raw.decode("ascii", "ignore").strip().strip("\x00")
    if not text or not text.strip("*"):  # 空值 / 溢出时 DBF 用 '*' 填满
        return None
    try:
        number = float(text)
    except ValueError:
        return None
    if not math.isfinite(number):
        return None
    if decimals == 0 and number.is_integer() and abs(number) < 2**53:
        return int(number)
    return number


def _dbf_date(raw: bytes) -> str | None:
    text = raw.decode("ascii", "ignore").strip()
    if len(text) != 8 or not text.isdigit() or text.startswith("0000"):
        return None
    try:
        moment = datetime.strptime(text, "%Y%m%d")
    except ValueError:  # 20240231 这类无效日期
        return None
    return moment.strftime("%Y-%m-%d")


def _dbf_logical(raw: bytes) -> bool | None:
    mark = raw[:1].decode("ascii", "ignore").upper()
    if mark in ("T", "Y", "1"):
        return True
    if mark in ("F", "N", "0"):
        return False
    return None


def _dbf_value(raw: bytes, kind: str, decimals: int, decode: _DbfText) -> Any:
    if kind == "C":
        return decode(raw).rstrip(" \x00")
    if kind in ("N", "F"):
        return _dbf_number(raw, decimals)
    if kind == "D":
        return _dbf_date(raw)
    if kind == "L":
        return _dbf_logical(raw)
    if kind == "M":  # 备注在 .dbt 里，本期不读
        return "<memo>"
    return decode(raw).rstrip(" \x00")


def _read_dbf(path: Path, *, max_rows: int = MAX_CACHE_ROWS) -> dict[str, Any]:
    """读独立 ``.dbf``（dBASE III/IV 表）：纯标准库，不需要 ArcGIS 内核。

    只读“表”本身（不读 ``.dbt`` 备注、不关联 ``.shp``）；跳过删除标记记录。
    """
    try:
        handle = open(path, "rb")
    except OSError as exc:
        raise TableReadError("unreadable", f"DBF 读取失败：{exc}") from exc

    with handle:
        header = handle.read(_DBF_HEADER)
        if len(header) < _DBF_HEADER:
            raise TableReadError(
                "unreadable", "DBF 读取失败：文件头不足 32 字节，不是有效的 .dbf"
            )
        records, header_len, record_len = struct.unpack("<IHH", header[4:12])
        ldid = header[29]
        if header_len < _DBF_HEADER + _DBF_DESCRIPTOR or record_len < 1:
            raise TableReadError(
                "unreadable",
                f"DBF 读取失败：头长度 {header_len} / 记录长度 {record_len} 不合法",
            )

        descriptors: list[bytes] = []
        position = _DBF_HEADER
        while position + _DBF_DESCRIPTOR <= header_len:
            raw = handle.read(_DBF_DESCRIPTOR)
            if len(raw) < _DBF_DESCRIPTOR:
                raise TableReadError("unreadable", "DBF 读取失败：字段描述符被截断")
            if raw[0] == 0x0D:
                break
            descriptors.append(raw)
            position += _DBF_DESCRIPTOR

        try:
            size = path.stat().st_size
        except OSError as exc:
            raise TableReadError("unreadable", f"DBF 读取失败：{exc}") from exc
        available = (size - header_len) // record_len
        if available < records:
            raise TableReadError(
                "unreadable",
                f"DBF 读取失败：头部声明 {records} 行，文件只装得下 {available} 行（文件被截断？）",
            )

        handle.seek(header_len)
        sample = handle.read(min(max(record_len * 8, 4096), 65536))
        encoding, encoding_note = _dbf_encoding(path, ldid, sample)
        decode = _DbfText(encoding)

        layout: list[tuple[str, str, int, int, int]] = []
        fields: list[dict[str, Any]] = []
        seen: set[str] = set()
        offset = 1  # 记录首字节是删除标记
        for index, raw in enumerate(descriptors[:MAX_FIELDS]):
            name = decode(raw[:11]).rstrip("\x00 \t").strip() or f"列{index + 1}"
            base, suffix = name, 2
            while name in seen:  # 极少数 DBF 会有重名字段，SQL 层要求字段名唯一
                name, suffix = f"{base}_{suffix}", suffix + 1
            kind = (raw[11:12].decode("ascii", "ignore") or "C").upper()
            length, decimals = raw[16], raw[17]
            if length <= 0:
                continue
            seen.add(name)
            layout.append((name, kind, length, decimals, offset))
            offset += length
            fields.append(
                {
                    "name": name,
                    "alias": "",
                    "type": _dbf_field_type(kind, decimals),
                    "length": length,
                }
            )
        if offset > record_len:
            raise TableReadError(
                "unreadable",
                f"DBF 读取失败：字段总长 {offset} 超过记录长度 {record_len}（头部损坏）",
            )

        rows: list[dict[str, Any]] = []
        skipped = 0
        truncated = False
        handle.seek(header_len)
        for index in range(records):
            if len(rows) >= max_rows:
                truncated = True
                break
            record = handle.read(record_len)
            if len(record) < record_len:
                raise TableReadError(
                    "unreadable", f"DBF 读取失败：第 {index + 1} 行不完整"
                )
            if record[0] == _DBF_DELETED:
                skipped += 1
                continue
            rows.append(
                {
                    name: _cell(_dbf_value(record[start : start + length], kind, decimals, decode))
                    for name, kind, length, decimals, start in layout
                }
            )

    notes: list[str] = []
    if encoding_note:
        notes.append(encoding_note)
    if decode.bad:
        notes.append(f"有 {decode.bad} 个单元格按 {encoding} 解码失败，已用 ? 代替")
    if skipped:
        notes.append(f"跳过 {skipped:,} 行已删除记录")
    if truncated:
        notes.append(f"表共 {records:,} 行记录，已缓存前 {len(rows):,} 行")
    return {
        "fields": fields,
        "rows": rows,
        "truncated": truncated,
        "source": "dbf",
        "notes": notes,
    }


def _xlsx_header_names(cells: dict[int, xlsx_lite.Cell]) -> list[str]:
    """表头行 → 字段名（空表头给 ``列N``，重名加后缀，保持 SQL 层的字段唯一性）。"""
    names: list[str] = []
    for index in range(max(cells) + 1):
        cell = cells.get(index)
        text = (cell.text if cell is not None else "").strip().lstrip("\ufeff")
        name = text or f"列{index + 1}"
        base, suffix = name, 2
        while name in names:
            name, suffix = f"{base}_{suffix}", suffix + 1
        names.append(name)
    return names


def _xlsx_value(cell: xlsx_lite.Cell, date_styles: set[int]) -> tuple[Any, str]:
    """单元格 → ``(值, 类型记号)``；日期按样式还原，数字保持数值类型。"""
    kind, text = cell.kind, cell.text
    if kind in {"s", "inlineStr", "str"}:
        return (text, "text") if text != "" else (None, "null")
    if kind == "b":
        return text.strip() == "1", "bool"
    if kind == "e":  # #N/A 之类的错误值按原文显示
        return text, "text"
    raw = text.strip()
    if not raw:
        return None, "null"
    try:
        number = float(raw)
    except ValueError:
        return text, "text"
    if not math.isfinite(number):
        return text, "text"
    if cell.style in date_styles:
        moment = xlsx_lite.excel_datetime(number)
        if moment is not None:
            return xlsx_lite.format_excel_datetime(moment), "date"
    if number.is_integer() and abs(number) < 2**53:
        return int(number), "int"
    return number, "float"


def _xlsx_field_type(marks: set[str]) -> str:
    """按列内出现过的类型记号定字段类型（全空列按 String，与 CSV 一致）。"""
    marks = marks - {"null"}
    if not marks:
        return "String"
    if marks == {"date"}:
        return "Date"
    if marks <= {"int"}:
        return "Integer"
    if marks <= {"int", "float"}:
        return "Double"
    if marks == {"bool"}:
        return "Boolean"
    return "String"


def _read_xlsx_table(path: Path, *, max_rows: int = MAX_CACHE_ROWS) -> dict[str, Any]:
    """读 ``.xlsx/.xlsm``：默认第一个工作表，其余表名写进 ``notes``。

    日期（内置 14–22/45–47、自定义里带 y/m/d/h:s 的格式）按序列号还原成
    ``YYYY-MM-DD``（带时间就加 ``HH:MM``）；非日期数字保持 int/float，否则排序
    会按字符串比（实测 ``"100" < "8.0"``）。
    """
    try:
        archive = xlsx_lite.open_archive(path)
    except xlsx_lite.XlsxError as exc:
        raise TableReadError("unreadable", str(exc)) from exc

    with archive:
        try:
            workbook = xlsx_lite.sheets(archive)
            shared = xlsx_lite.shared_strings(archive)
            date_styles = xlsx_lite.date_style_indexes(archive)
            names: list[str] = []
            rows: list[dict[str, Any]] = []
            marks: dict[str, set[str]] = {}
            truncated = False
            # 表头占一行；多读一行才知道是否超过 max_rows。
            stream = xlsx_lite.iter_rows(
                archive, workbook[0].target, shared, limit=max_rows + 2
            )
            for cells in stream:
                if not names:
                    names = _xlsx_header_names(cells)[:MAX_FIELDS]
                    marks = {name: set() for name in names}
                    continue
                if len(rows) >= max_rows:
                    truncated = True
                    break
                row: dict[str, Any] = {}
                for index, name in enumerate(names):
                    cell = cells.get(index)
                    if cell is None:
                        row[name] = None
                        continue
                    value, mark = _xlsx_value(cell, date_styles)
                    row[name] = _cell(value)
                    marks[name].add(mark)
                rows.append(row)
        except xlsx_lite.XlsxError as exc:
            raise TableReadError("unreadable", str(exc)) from exc

    fields = [
        {"name": name, "alias": "", "type": _xlsx_field_type(marks.get(name, set())), "length": 0}
        for name in names
    ]
    notes: list[str] = []
    others = [sheet.name for sheet in workbook[1:]]
    if others:
        notes.append("另有工作表：" + ", ".join(others))
    if truncated:
        notes.append(f"已缓存前 {len(rows):,} 行")
    return {
        "fields": fields,
        "rows": rows,
        "truncated": truncated,
        "source": "xlsx",
        "notes": notes,
    }


# --------------------------------------------------------------------- 内核
#: 内核取行模板。``__PATH__`` 等占位符一律用 ``json.dumps`` 注入，用户文本
#: 只能成为字符串字面量，进不了代码语法（这里也没有 where_clause）。
_KERNEL_TEMPLATE = r'''
import arcpy as _arcpy

_path = __PATH__
_limit = __LIMIT__
_max_fields = __MAX_FIELDS__


def _norm(value):
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, (bytes, bytearray)):
        return "<binary %d bytes>" % len(value)
    try:
        return value.isoformat()
    except Exception:
        return str(value)


_error = None
_fields = []
_rows = []
_total = None
try:
    _fields = [
        {
            "name": f.name,
            "alias": getattr(f, "aliasName", "") or "",
            "type": f.type,
            "length": int(getattr(f, "length", 0) or 0),
        }
        for f in _arcpy.ListFields(_path)
        if f.type not in ("Geometry", "Blob", "Raster")
    ][:_max_fields]
    _names = [f["name"] for f in _fields]
    try:
        _total = int(_arcpy.management.GetCount(_path)[0])
    except Exception:
        _total = None
    with _arcpy.da.SearchCursor(_path, _names) as _cursor:
        for _row in _cursor:
            if len(_rows) > _limit:
                break
            _rows.append([_norm(value) for value in _row])
except Exception as _exc:
    _error = str(_exc)

set_result({"fields": _fields, "rows": _rows, "total": _total, "error": _error})
'''


def build_kernel_code(path: str, *, limit: int = MAX_CACHE_ROWS, max_fields: int = MAX_FIELDS) -> str:
    """生成内核取行代码（路径/上限都是字面量，不含任何用户拼接的语法）。"""
    return (
        _KERNEL_TEMPLATE.replace("__PATH__", json.dumps(str(path), ensure_ascii=False))
        .replace("__LIMIT__", str(int(limit)))
        .replace("__MAX_FIELDS__", str(int(max_fields)))
    )


def _read_kernel(
    path: Path, *, code_runner: Any, timeout: float
) -> dict[str, Any]:
    if code_runner is None:
        raise TableReadError(
            "kernel_unavailable",
            "该格式（.gdb 要素类 / .shp）需要 ArcGIS 内核，当前环境没有 arcpy",
        )
    code = build_kernel_code(str(path))
    try:
        outcome = code_runner.run(code, timeout=timeout)
    except Exception as exc:  # 内核进程崩了
        raise TableReadError("kernel_unavailable", f"ArcGIS 内核调用失败：{exc}") from exc
    if not getattr(outcome, "ok", False):
        error = getattr(outcome, "error", None)
        if isinstance(error, dict):
            reason = str(error.get("message") or error.get("type") or "")
            probe = f"{error.get('type', '')} {error.get('message', '')}".lower()
        else:
            reason = str(error or "")
            probe = reason.lower()
        code_name = (
            "kernel_timeout"
            if "timeout" in probe or "timed out" in probe or "exceeded" in probe
            else "kernel_unavailable"
        )
        raise TableReadError(code_name, f"ArcGIS 内核读表失败：{reason or '未知原因'}")
    payload = getattr(outcome, "result", None)
    if not isinstance(payload, dict):
        raise TableReadError("unreadable", "ArcGIS 内核没有返回属性表")
    if payload.get("error"):
        raise TableReadError("unreadable", f"内核读不出该图层：{payload['error']}")

    fields = [item for item in payload.get("fields") or [] if item.get("name")]
    names = [item["name"] for item in fields]
    raw_rows = payload.get("rows") or []
    truncated = len(raw_rows) > MAX_CACHE_ROWS
    rows = [
        {name: _cell(value) for name, value in zip(names, row)}
        for row in raw_rows[:MAX_CACHE_ROWS]
    ]
    notes = []
    total = payload.get("total")
    if isinstance(total, int) and total > len(rows):
        notes.append(f"表共 {total:,} 行，已缓存前 {len(rows):,} 行")
    return {
        "fields": fields[:MAX_FIELDS],
        "rows": rows,
        "truncated": truncated,
        "source": "arcpy",
        "notes": notes,
        "source_total": total if isinstance(total, int) else None,
    }


# --------------------------------------------------------------------- 入口
def load_table(
    path: Path,
    *,
    code_runner: Any = None,
    timeout: float = 60.0,
    max_rows: int | None = None,
) -> dict[str, Any]:
    """读一个数据集的属性表 → ``{fields, rows, truncated, source, notes}``。

    失败抛 :class:`TableReadError`（带 ``code`` 与中文 ``reason``），绝不返回
    半截数据冒充完整表。``max_rows`` 只用于测试/调试，生产走 ``MAX_CACHE_ROWS``。
    """
    max_rows = MAX_CACHE_ROWS if max_rows is None else int(max_rows)
    suffix = path.suffix.lower()
    if suffix in DIRECT_JSON:
        result = _read_json(path)
    elif suffix in DIRECT_CSV:
        result = _read_csv(path)
    elif suffix == ".gpkg" or split_gpkg(path) is not None:
        result = _read_gpkg(path)
    elif suffix == ".dbf":
        result = _read_dbf(path, max_rows=max_rows)
    elif suffix in {".xlsx", ".xlsm"}:
        result = _read_xlsx_table(path, max_rows=max_rows)
    elif suffix == ".xls":
        raise TableReadError(
            "unsupported",
            "老式 .xls（二进制格式）读不了属性表；请用 Excel 另存为 .xlsx 或 .csv 后再打开",
        )
    elif suffix == ".kml":
        raise TableReadError(
            "unsupported", "KML 是 XML 结构，属性表暂不支持直读；请先转为 GeoJSON 或 GeoPackage"
        )
    elif suffix == ".shp" or ".gdb" in str(path).lower():
        result = _read_kernel(path, code_runner=code_runner, timeout=timeout)
    else:
        raise TableReadError("unsupported", f"该格式（{suffix or '未知'}）不支持属性表分页")
    if max_rows < len(result["rows"]):
        result["rows"] = result["rows"][:max_rows]
        result["truncated"] = True
    return result


__all__ = [
    "MAX_CACHE_ROWS",
    "MAX_FIELDS",
    "NUMERIC_TYPES",
    "TableReadError",
    "build_kernel_code",
    "load_table",
    "split_gpkg",
    "stat_key",
]
