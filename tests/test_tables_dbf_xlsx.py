# -*- coding: utf-8 -*-
"""独立 ``.dbf`` / ``.xlsx`` 的属性表读取（DAIR-419）。

夹具全部**现场生成**（``struct`` 拼 DBF、``zipfile`` 拼最小 OOXML），
仓库里不放二进制样本。覆盖四类容易静默出错的地方：

- 编码：GBK 中文表头/值、``.cpg``、LDID 声明与兜底；
- 类型：N/F → int/float（不是字符串，否则排序变成字符串比大小）；
- 日期：Excel 序列号 ``45000`` 必须变成 ``2023-03-15``，而不是显示数字；
- 上限与坏文件：50,000 行处 ``truncated=True``，坏文件给可读原因而不是 struct 报错。
"""

from __future__ import annotations

import struct
import zipfile
from datetime import datetime
from pathlib import Path

import pytest

from gis_cli import xlsx_lite
from gis_cli.datacatalog.store import MAX_CACHE_ROWS
from gis_cli.datacatalog.tables import TableReadError, load_table

# --------------------------------------------------------------- DBF 夹具


def _write_dbf(
    path: Path,
    fields: list[tuple[str, str, int, int]],
    records: list[tuple[str, tuple[str, ...]]],
    *,
    encoding: str = "gbk",
    ldid: int = 0x4D,
) -> Path:
    """按 dBASE III 结构写一个真 ``.dbf``；``records`` 每项是 ``(标记, 值...)``。"""
    header_len = 32 + 32 * len(fields) + 1
    record_len = 1 + sum(item[2] for item in fields)
    header = bytearray(32)
    header[0] = 0x03  # dBASE III，无备注文件
    header[1:4] = bytes([124, 1, 2])  # 最后更新日期（不参与读取）
    struct.pack_into("<IHH", header, 4, len(records), header_len, record_len)
    header[29] = ldid

    out = bytearray(header)
    for name, kind, length, decimals in fields:
        raw = name.encode(encoding)[:11]
        descriptor = bytearray(32)
        descriptor[0 : len(raw)] = raw
        descriptor[11] = ord(kind)
        descriptor[16] = length
        descriptor[17] = decimals
        out += descriptor
    out += b"\x0d"

    for marker, values in records:
        record = bytearray(b" " * record_len)
        record[0] = ord(marker)
        offset = 1
        for (_name, _kind, length, _decimals), value in zip(fields, values):
            encoded = str(value).encode(encoding)[:length]
            record[offset : offset + len(encoded)] = encoded
            offset += length
        out += record
    out += b"\x1a"  # EOF 标记（ArcGIS 写出来的文件也带这一个字节）
    path.write_bytes(bytes(out))
    return path


_DBF_FIELDS = [
    ("名称", "C", 12, 0),
    ("数量", "N", 8, 0),
    ("面积", "F", 12, 3),
    ("日期", "D", 8, 0),
    ("有效", "L", 1, 0),
]

_DBF_RECORDS = [
    (" ", ("北京", "12", "1.500", "20240305", "T")),
    (" ", ("上海", "", "2.000", "20240229", "F")),
    ("*", ("已删除", "99", "0.100", "20240101", "T")),  # 删除标记 0x2A
    (" ", ("", "abc", "", "00000000", "?")),  # 空值/非法值
]


def test_dbf_decodes_gbk_and_skips_deleted_rows(tmp_path: Path):
    path = _write_dbf(tmp_path / "地块.dbf", _DBF_FIELDS, _DBF_RECORDS)
    result = load_table(path)

    assert result["source"] == "dbf"
    assert result["truncated"] is False
    assert [(f["name"], f["type"]) for f in result["fields"]] == [
        ("名称", "String"),
        ("数量", "Integer"),
        ("面积", "Double"),
        ("日期", "Date"),
        ("有效", "Boolean"),
    ]
    # 删除标记行不进表；其余三行按原顺序
    assert [row["名称"] for row in result["rows"]] == ["北京", "上海", ""]
    assert result["rows"][0] == {
        "名称": "北京",
        "数量": 12,
        "面积": 1.5,
        "日期": "2024-03-05",
        "有效": True,
    }
    assert result["rows"][1]["数量"] is None
    assert result["rows"][1]["日期"] == "2024-02-29"
    assert result["rows"][1]["有效"] is False
    # 非法数字/零日期/未定逻辑值 → None，不抛异常
    assert result["rows"][2]["数量"] is None
    assert result["rows"][2]["面积"] is None
    assert result["rows"][2]["日期"] is None
    assert result["rows"][2]["有效"] is None
    assert any("跳过 1 行已删除记录" in note for note in result["notes"])


def test_dbf_falls_back_to_guessed_encoding_and_says_so(tmp_path: Path):
    """LDID 声明为未指定（0x00）时按 GBK 试解，并在 notes 里写明。"""
    path = _write_dbf(tmp_path / "无声明.dbf", _DBF_FIELDS, _DBF_RECORDS, ldid=0x00)
    result = load_table(path)
    assert result["rows"][0]["名称"] == "北京"
    assert any("按 gbk 解码" in note for note in result["notes"])


def test_dbf_honours_cpg_sidecar(tmp_path: Path):
    """``.cpg`` 优先于头部 LDID：这里头部是 GBK，旁边声明 UTF-8。"""
    path = _write_dbf(
        tmp_path / "utf8.dbf", _DBF_FIELDS, _DBF_RECORDS, encoding="utf-8", ldid=0x4D
    )
    path.with_suffix(".cpg").write_text("UTF-8", encoding="ascii")
    result = load_table(path)
    assert result["rows"][0]["名称"] == "北京"
    assert not any("解码" in note for note in result["notes"])


def test_dbf_truncates_at_cache_limit(tmp_path: Path):
    fields = [("ID", "N", 8, 0), ("CODE", "C", 4, 0)]
    records = [(" ", (str(index), "A")) for index in range(MAX_CACHE_ROWS + 5)]
    path = _write_dbf(tmp_path / "big.dbf", fields, records, encoding="ascii", ldid=0x03)
    result = load_table(path)
    assert len(result["rows"]) == MAX_CACHE_ROWS
    assert result["truncated"] is True
    assert result["rows"][0]["ID"] == 0
    assert any("已缓存前 50,000 行" in note for note in result["notes"])


def test_dbf_reports_corrupt_file_as_unreadable(tmp_path: Path):
    path = _write_dbf(tmp_path / "broken.dbf", _DBF_FIELDS, _DBF_RECORDS)
    raw = path.read_bytes()
    path.write_bytes(raw[: 32 + 32 * len(_DBF_FIELDS) + 1 + 150])  # 头声明 4 行，只留 1 行
    with pytest.raises(TableReadError) as excinfo:
        load_table(path)
    assert excinfo.value.code == "unreadable"
    assert excinfo.value.reason.startswith("DBF 读取失败：")


# --------------------------------------------------------------- XLSX 夹具

_NS = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
_REL_NS = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
_PKG_NS = "http://schemas.openxmlformats.org/package/2006/relationships"

#: ``(值, 单元格类型, 样式序号)``；``None`` 表示这一格不存在（空单元格）。
_Cell = tuple[str, str, int | None]


def _sheet_xml(rows: list[list[_Cell | None]]) -> str:
    body = []
    for row_no, row in enumerate(rows, start=1):
        cells = []
        for col_no, cell in enumerate(row):
            if cell is None:
                continue
            value, ctype, style = cell
            ref = f"{chr(ord('A') + col_no)}{row_no}"
            attrs = f' r="{ref}"'
            if style is not None:
                attrs += f' s="{style}"'
            if ctype:
                attrs += f' t="{ctype}"'
            if ctype == "inlineStr":
                cells.append(f"<c{attrs}><is><t>{value}</t></is></c>")
            else:
                cells.append(f"<c{attrs}><v>{value}</v></c>")
        body.append(f'<row r="{row_no}">{"".join(cells)}</row>')
    return f'<worksheet xmlns="{_NS}"><sheetData>{"".join(body)}</sheetData></worksheet>'


_STYLES_XML = f"""<styleSheet xmlns="{_NS}">
  <numFmts count="1"><numFmt numFmtId="164" formatCode="yyyy/m/d h:mm"/></numFmts>
  <cellXfs count="3">
    <xf numFmtId="0" applyNumberFormat="0"/>
    <xf numFmtId="14" applyNumberFormat="1"/>
    <xf numFmtId="164" applyNumberFormat="1"/>
  </cellXfs>
</styleSheet>"""


def _write_xlsx(
    path: Path,
    sheets: list[tuple[str, list[list[_Cell | None]]]],
    *,
    styles: str | None = _STYLES_XML,
) -> Path:
    """拼最小 OOXML：``[Content_Types].xml`` + workbook + sheet + 共享字符串 + styles。"""
    shared: list[str] = []

    def sid(text: str) -> int:
        if text not in shared:
            shared.append(text)
        return shared.index(text)

    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr(
            "[Content_Types].xml",
            f'<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
            f'<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
            f'<Default Extension="xml" ContentType="application/xml"/>'
            f'<Override PartName="/xl/workbook.xml" '
            f'ContentType="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet.main+xml"/>'
            f"</Types>",
        )
        archive.writestr(
            "_rels/.rels",
            f'<Relationships xmlns="{_PKG_NS}">'
            f'<Relationship Id="rId1" Type="{_REL_NS}/officeDocument" Target="xl/workbook.xml"/>'
            f"</Relationships>",
        )
        entries = "".join(
            f'<sheet name="{name}" sheetId="{index}" r:id="rId{index}"/>'
            for index, (name, _rows) in enumerate(sheets, start=1)
        )
        archive.writestr(
            "xl/workbook.xml",
            f'<workbook xmlns="{_NS}" xmlns:r="{_REL_NS}"><sheets>{entries}</sheets></workbook>',
        )
        archive.writestr(
            "xl/_rels/workbook.xml.rels",
            f'<Relationships xmlns="{_PKG_NS}">'
            + "".join(
                f'<Relationship Id="rId{index}" Type="{_REL_NS}/worksheet" '
                f'Target="worksheets/sheet{index}.xml"/>'
                for index in range(1, len(sheets) + 1)
            )
            + "</Relationships>",
        )
        for index, (_name, rows) in enumerate(sheets, start=1):
            rendered: list[list[_Cell | None]] = []
            for row in rows:
                out_row: list[_Cell | None] = []
                for cell in row:
                    if cell is None:
                        out_row.append(None)
                        continue
                    value, ctype, style = cell
                    out_row.append((str(sid(value)), ctype, style) if ctype == "s" else (str(value), ctype, style))
                rendered.append(out_row)
            archive.writestr(f"xl/worksheets/sheet{index}.xml", _sheet_xml(rendered))
        archive.writestr(
            "xl/sharedStrings.xml",
            f'<sst xmlns="{_NS}">'
            + "".join(f"<si><t>{text}</t></si>" for text in shared)
            + "</sst>",
        )
        if styles is not None:
            archive.writestr("xl/styles.xml", styles)
    return path


def _xlsx_rows() -> list[list[_Cell | None]]:
    header = [
        ("名称", "s", None),
        ("数量", "s", None),
        ("单价", "s", None),
        ("日期", "s", None),
        ("时间", "s", None),
        ("备注", "s", None),
        ("有效", "s", None),
    ]
    return [
        header,
        # 45000 是 Excel 日期序列号：必须还原成 2023-03-15（不是数字）
        [("北京", "s", None), ("12", "n", None), ("3.5", "n", None),
         ("45000", "n", 1), ("45000.5", "n", 2), ("", "s", None), ("1", "b", None)],
        [("上海", "s", None), ("7", "n", None), ("0", "n", None),
         ("", "n", 1), None, None, ("0", "b", None)],
    ]


def test_xlsx_restores_dates_numbers_and_empty_cells(tmp_path: Path):
    path = _write_xlsx(tmp_path / "台账.xlsx", [("台账", _xlsx_rows())])
    result = load_table(path)

    assert result["source"] == "xlsx"
    assert result["truncated"] is False
    assert [(f["name"], f["type"]) for f in result["fields"]] == [
        ("名称", "String"),
        ("数量", "Integer"),
        ("单价", "Double"),
        ("日期", "Date"),
        ("时间", "Date"),
        ("备注", "String"),
        ("有效", "Boolean"),
    ]
    first, second = result["rows"]
    assert first["日期"] == "2023-03-15", "日期被读成 45000 这类序列号就是没修"
    assert first["时间"] == "2023-03-15 12:00"
    assert isinstance(first["数量"], int) and first["数量"] == 12
    assert isinstance(first["单价"], float) and first["单价"] == 3.5
    assert first["备注"] is None
    assert first["有效"] is True
    # 空日期 / 不存在的单元格 → None，不冒充 0 或空串
    assert second["日期"] is None
    assert second["时间"] is None
    assert second["备注"] is None
    assert second["有效"] is False


def test_xlsx_first_sheet_wins_and_others_are_listed(tmp_path: Path):
    extra = [[("只有表头", "s", None)]]
    path = _write_xlsx(
        tmp_path / "多表.xlsx",
        [("台账", _xlsx_rows()), ("附表", extra), ("归档", extra)],
    )
    result = load_table(path)
    assert result["rows"][0]["名称"] == "北京"
    notes = "；".join(result["notes"])
    assert "另有工作表：附表, 归档" in notes


def test_xlsx_without_styles_keeps_numbers_typed(tmp_path: Path):
    """没有 styles.xml 的工作表（不少手写导出就是这样）也要能读。"""
    path = _write_xlsx(
        tmp_path / "无样式.xlsx",
        [("Sheet1", [[("值", "s", None)], [("2.5", "n", None)]])],
        styles=None,
    )
    result = load_table(path)
    assert result["rows"] == [{"值": 2.5}]


def test_xlsx_truncates_at_cache_limit(tmp_path: Path):
    header: list[_Cell | None] = [("ID", "s", None)]
    rows = [header] + [[(str(index), "n", None)] for index in range(MAX_CACHE_ROWS + 5)]
    path = _write_xlsx(tmp_path / "big.xlsx", [("Sheet1", rows)])
    result = load_table(path)
    assert len(result["rows"]) == MAX_CACHE_ROWS
    assert result["truncated"] is True
    assert result["rows"][0]["ID"] == 0
    assert any("已缓存前 50,000 行" in note for note in result["notes"])


def test_xlsx_bad_file_is_reported_as_unreadable(tmp_path: Path):
    path = tmp_path / "坏.xlsx"
    path.write_bytes(b"not a zip file")
    with pytest.raises(TableReadError) as excinfo:
        load_table(path)
    assert excinfo.value.code == "unreadable"
    assert ".xls" in excinfo.value.reason  # 提示老格式要另存


# --------------------------------------------------------------- 接线/边界


def test_legacy_xls_points_at_save_as(tmp_path: Path):
    path = tmp_path / "老表.xls"
    path.write_bytes(b"\xd0\xcf\x11\xe0")  # OLE2 头，内容不重要
    with pytest.raises(TableReadError) as excinfo:
        load_table(path)
    assert excinfo.value.code == "unsupported"
    assert "另存为 .xlsx 或 .csv" in excinfo.value.reason


def test_excel_serial_handles_1900_leap_year_bug():
    """Excel 认为 1900-02-29 存在（序列号 60）；真实日历里没有这一天。"""
    assert xlsx_lite.excel_datetime(59) == datetime(1900, 2, 28)
    assert xlsx_lite.excel_datetime(60) == datetime(1900, 2, 28)
    assert xlsx_lite.excel_datetime(61) == datetime(1900, 3, 1)
    assert xlsx_lite.excel_datetime(-1) is None


def test_excel_time_rounds_to_the_minute():
    """浮点天数会把 08:30 算成 08:29:59.999…，显示时不能变成 08:29。"""
    serial = 45356 + 8.5 / 24
    assert xlsx_lite.format_excel_datetime(xlsx_lite.excel_datetime(serial)) == "2024-03-05 08:30"
    assert xlsx_lite.format_excel_datetime(datetime(2024, 3, 5)) == "2024-03-05"
