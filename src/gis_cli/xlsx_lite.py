# -*- coding: utf-8 -*-
"""最小 OOXML（``.xlsx``）读取核心：只用标准库。

为什么自己写而不是引 openpyxl / pandas：本仓库「不装 ArcGIS 也能跑」「不加新
依赖」是硬约束（DAIR-419），而属性表只需要读单元格值与数字格式，不需要写公式、
样式或图表。

两个调用方：

- :mod:`gis_cli.ingest.csv_points` —— 把单元格全当文本，识别经纬度列；
- :mod:`gis_cli.datacatalog.tables` —— 要原生类型、日期格式与工作表清单。

这里只管「ZIP + XML → 行 → 单元格」，业务判断（表头、字段类型、截断）留在
调用方。行是**流式**产出的：命中行数上限就停止解析，不会把整张表先展开成 list。
"""

from __future__ import annotations

import math
import re
import zipfile
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Iterator
from xml.etree import ElementTree

MAIN = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"
REL = "{http://schemas.openxmlformats.org/officeDocument/2006/relationships}"
PKG_REL = "{http://schemas.openxmlformats.org/package/2006/relationships}"

#: Excel 内置的日期/时间格式编号：14–22（常规日期时间）、27–36（东亚日期）、
#: 45–47（分秒）、50–58（中文日期）。其余内置编号（0–13、37–44、48–49）
#: 都是数字/文本/货币/科学计数，按日期处理会把数字变成日期。
BUILTIN_DATE_FORMATS = frozenset(
    set(range(14, 23)) | set(range(27, 37)) | set(range(45, 48)) | set(range(50, 59))
)


class XlsxError(RuntimeError):
    """不是有效的 ``.xlsx``，或部件缺失/损坏。"""


@dataclass(frozen=True)
class Sheet:
    name: str
    target: str


@dataclass(frozen=True)
class Cell:
    """一个单元格：``text`` 是原始文本（共享字符串已解析），``kind`` 是 ``t`` 属性。"""

    text: str
    kind: str
    style: int


def open_archive(path) -> zipfile.ZipFile:
    """打开 .xlsx（ZIP 容器）；坏文件转成 :class:`XlsxError`。"""
    try:
        return zipfile.ZipFile(path)
    except zipfile.BadZipFile as exc:
        raise XlsxError(f"打不开 .xlsx（{exc}）。老式 .xls 请先另存为 .xlsx 或 .csv。") from exc
    except OSError as exc:
        raise XlsxError(f"打不开 .xlsx：{exc}") from exc


def column_index(ref: str) -> int:
    """``B12`` → 1（0 基列号）。"""
    letters = "".join(ch for ch in ref if ch.isalpha()).upper()
    index = 0
    for ch in letters:
        index = index * 26 + (ord(ch) - ord("A") + 1)
    return max(index - 1, 0)


def shared_strings(archive: zipfile.ZipFile) -> list[str]:
    """``xl/sharedStrings.xml`` 里的字符串池（没有这个部件就返回空表）。"""
    try:
        root = ElementTree.fromstring(archive.read("xl/sharedStrings.xml"))
    except (KeyError, ElementTree.ParseError):
        return []
    return [
        "".join(node.text or "" for node in si.iter(f"{MAIN}t"))
        for si in root.findall(f"{MAIN}si")
    ]


def sheets(archive: zipfile.ZipFile) -> list[Sheet]:
    """工作簿里的工作表，顺序同 Excel 标签页。"""
    try:
        workbook = ElementTree.fromstring(archive.read("xl/workbook.xml"))
        rels = ElementTree.fromstring(archive.read("xl/_rels/workbook.xml.rels"))
    except (KeyError, ElementTree.ParseError) as exc:
        raise XlsxError(f"不是有效的 .xlsx（缺少 workbook 部件）：{exc}") from exc

    targets: dict[str, str] = {}
    for rel in rels.findall(f"{PKG_REL}Relationship"):
        target = (rel.get("Target") or "").lstrip("/")
        if target:
            targets[rel.get("Id") or ""] = target if target.startswith("xl/") else f"xl/{target}"

    out: list[Sheet] = []
    for sheet in workbook.findall(f".//{MAIN}sheet"):
        name = sheet.get("name") or ""
        target = targets.get(sheet.get(f"{REL}id") or "")
        if not target:
            raise XlsxError(f"工作表 {name or '(无名)'} 指向的部件找不到。")
        out.append(Sheet(name=name, target=target))
    if not out:
        raise XlsxError("这个 .xlsx 里一个工作表都没有。")
    return out


def sheet_target(archive: zipfile.ZipFile, sheet: str | int | None = None) -> str:
    """要读的部件路径：默认第一个工作表，也可按名字或 1 基序号指定。"""
    entries = sheets(archive)
    if sheet is None:
        return entries[0].target
    if isinstance(sheet, int):
        if not 1 <= sheet <= len(entries):
            raise XlsxError(f"工作表序号 {sheet} 超出范围（共 {len(entries)} 个）。")
        return entries[sheet - 1].target
    wanted = str(sheet).strip()
    for entry in entries:
        if entry.name == wanted:
            return entry.target
    names = "/".join(entry.name for entry in entries)
    raise XlsxError(f"没找到工作表 {wanted}，现有：{names}")


def iter_rows(
    archive: zipfile.ZipFile,
    target: str,
    shared: list[str] | None = None,
    *,
    limit: int | None = None,
) -> Iterator[dict[int, Cell]]:
    """流式读一个工作表：``{列号: Cell}``，跳过整行为空的行。

    ``limit`` 命中后立即停止解析——50,000 行的表不必把后面的 XML 也读进内存。
    """
    if shared is None:
        shared = shared_strings(archive)
    try:
        stream = archive.open(target)
    except KeyError as exc:
        raise XlsxError(f"工作表部件缺失：{target}") from exc

    yielded = 0
    with stream:
        try:
            for _event, elem in ElementTree.iterparse(stream, events=("end",)):
                if elem.tag != f"{MAIN}row":
                    continue
                cells: dict[int, Cell] = {}
                fallback = 0
                for cell in elem.findall(f"{MAIN}c"):
                    ref = cell.get("r") or ""
                    index = column_index(ref) if ref else fallback
                    fallback = index + 1
                    ctype = cell.get("t") or ""
                    if ctype == "inlineStr":
                        node = cell.find(f"{MAIN}is")
                        text = (
                            "".join(t.text or "" for t in node.iter(f"{MAIN}t"))
                            if node is not None
                            else ""
                        )
                    else:
                        node = cell.find(f"{MAIN}v")
                        raw = node.text if node is not None and node.text is not None else ""
                        if ctype == "s":
                            try:
                                text = shared[int(raw)]
                            except (ValueError, IndexError):
                                text = ""
                        else:
                            text = raw
                    style_attr = cell.get("s")
                    try:
                        style = int(style_attr) if style_attr else -1
                    except ValueError:
                        style = -1
                    cells[index] = Cell(text=text, kind=ctype, style=style)
                elem.clear()
                if cells and any(cell.text.strip() for cell in cells.values()):
                    yield cells
                    yielded += 1
                    if limit is not None and yielded >= limit:
                        return
        except ElementTree.ParseError as exc:
            raise XlsxError(f"工作表 XML 解析失败（{target}）：{exc}") from exc


def _is_date_format(code: str) -> bool:
    """自定义数字格式是不是日期/时间。

    只看格式串里剩下的字母：去掉引号内的字面量（``0.00"m"``）、方括号里的
    颜色/区域/时长（``[Red]``、``[$-409]``、``[h]``）和转义字符后，还剩
    ``y/m/d/h/s`` 就是日期时间。``General`` 与纯数字格式里没有这些字母。
    """
    if not code:
        return False
    text = re.sub(r'"[^"]*"', "", code)
    text = re.sub(r"\[[^\]]*\]", "", text)
    text = re.sub(r"\\.", "", text)
    return bool(re.search(r"[ymdhs]", text.lower()))


def date_style_indexes(archive: zipfile.ZipFile) -> set[int]:
    """哪些 ``cellXfs`` 序号（单元格的 ``s`` 属性）要按日期显示。"""
    try:
        root = ElementTree.fromstring(archive.read("xl/styles.xml"))
    except (KeyError, ElementTree.ParseError):
        return set()

    custom: dict[int, str] = {}
    for node in root.iter(f"{MAIN}numFmt"):
        try:
            fmt_id = int(node.get("numFmtId") or "")
        except ValueError:
            continue
        custom[fmt_id] = node.get("formatCode") or ""

    out: set[int] = set()
    xfs = root.find(f"{MAIN}cellXfs")
    if xfs is None:
        return out
    for index, xf in enumerate(xfs.findall(f"{MAIN}xf")):
        try:
            fmt_id = int(xf.get("numFmtId") or "0")
        except ValueError:
            continue
        if fmt_id in BUILTIN_DATE_FORMATS or _is_date_format(custom.get(fmt_id, "")):
            out.add(index)
    return out


def excel_datetime(serial: float) -> datetime | None:
    """Excel 序列号 → 日期时间（处理 1900 闰年 bug）。越界返回 None。"""
    if not math.isfinite(serial) or serial < 0:
        return None
    # Excel 把 1900-02-29 当成存在（序列号 60）；那天之前要少算一天。
    base = datetime(1899, 12, 31) if serial < 60 else datetime(1899, 12, 30)
    try:
        return base + timedelta(days=serial)
    except OverflowError:
        return None


def format_excel_datetime(value: datetime) -> str:
    """``YYYY-MM-DD``；带时分就 ``YYYY-MM-DD HH:MM``（秒不展示）。

    序列号是「浮点天数」，08:30 反算出来是 08:29:59.999…，直接 strftime 会
    显示成 08:29。所以先四舍五入到分钟再判断是日期还是日期时间。
    """
    seconds = value.hour * 3600 + value.minute * 60 + value.second + value.microsecond / 1e6
    day_shift, minutes = divmod(int(round(seconds / 60)), 24 * 60)
    moment = value.replace(hour=0, minute=0, second=0, microsecond=0) + timedelta(
        days=day_shift, minutes=minutes
    )
    if moment.hour == 0 and moment.minute == 0:
        return moment.strftime("%Y-%m-%d")
    return moment.strftime("%Y-%m-%d %H:%M")


__all__ = [
    "BUILTIN_DATE_FORMATS",
    "Cell",
    "Sheet",
    "XlsxError",
    "column_index",
    "date_style_indexes",
    "excel_datetime",
    "format_excel_datetime",
    "iter_rows",
    "open_archive",
    "sheet_target",
    "sheets",
    "shared_strings",
]
