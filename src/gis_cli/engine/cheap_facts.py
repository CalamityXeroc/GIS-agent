# -*- coding: utf-8 -*-
"""不碰内核的廉价结构事实（DAIR-471）。

``AgentLoop._step_verdict`` 的事实原来只有 ``Verifier.structural_check`` 的缓存，
而那份缓存只有 ``verify_outputs`` 会写。模型整轮不调 ``verify_outputs`` 时
（DAIR-469 真 run：37 次工具调用里 0 次），派生 check 永远停在
``skipped: no cheap facts``，S4-B「节点完成由断言判定」拿不到机器证据。

这里补一层**纯文件系统**的事实来源，一次判定 0.1ms 级，不开内核往返：

- 普通产物（``.shp`` / ``.tif`` / ``.csv`` …）：``Path.exists()`` + 扩展名定 kind；
- File GDB 内的成员（``xxx.gdb/name``）：真 GDB 的成员名都登记在系统目录
  ``a00000001.gdbtable`` 里（``runtime/gdb.py`` 也把它当真 GDB 的标记），直接读
  这个文件找名字。**不能**用 ``os.path.exists`` 判：GDB 内要素类/栅格在文件系统
  上根本没有对应路径（实测 task2b 的 ``result_data.gdb/dem_clip`` 断言全过，
  ``os.path.exists`` 却是 False），这也是 ``verifier._artifact_exists`` 注释里
  记过的坑。

判不出来一律返回 ``None``（调用方记 ``skipped``），**不猜**：假 GDB、读不到系统
目录、不认识的扩展名都退回 skipped。真 GDB 里的栅格数据集带 ``fras_ras_<名字>``
辅助表，没有这张表就按要素类算（两套真 GDB 实测对得上）。
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

#: 扩展名 → 结构体检记录里的 ``kind``（与 ``Verifier.structural_check`` 同词表）。
_VECTOR_KIND = {
    ".shp": "ShapeFile",
    ".geojson": "FeatureClass",
    ".gpkg": "FeatureClass",
    ".kml": "FeatureClass",
}
_RASTER_KIND = {
    ".tif": "RasterDataset",
    ".tiff": "RasterDataset",
    ".img": "RasterDataset",
    ".dem": "RasterDataset",
    ".asc": "RasterDataset",
    ".jpg": "RasterDataset",
    ".jpeg": "RasterDataset",
    ".png": "RasterDataset",
    ".bmp": "RasterDataset",
}
_TABLE_KIND = {
    ".csv": "Table",
    ".xlsx": "Table",
    ".xlsm": "Table",
    ".xls": "Table",
    ".dbf": "Table",
}

#: File GDB 的系统目录（成员名 → 对象）文件名。
_GDB_CATALOG = "a00000001.gdbtable"
#: File GDB 里栅格数据集的辅助表前缀：有它 = 该成员是栅格，不是要素类。
_GDB_RASTER_MARKER = "fras_ras_"
_GDB_SUFFIX = ".gdb"


def workspace_fact(workspace: str | Path, path: str) -> dict[str, Any] | None:
    """工作区相对路径 → 一条结构体检形状的事实（``path`` / ``exists`` / ``kind``）。

    返回 ``None`` = 判不出来（调用方记 skipped）。
    """
    text = str(path or "").strip().replace("\\", "/").strip("/")
    if not text:
        return None
    lowered = text.lower()
    if ":" in lowered or ".." in lowered.split("/"):
        # 绝对路径 / 上跳路径：不属于工作区产物，不猜。
        return None
    index = lowered.find(_GDB_SUFFIX + "/")
    if index >= 0:
        return _gdb_member_fact(Path(workspace), text, lowered, index)
    return _file_fact(Path(workspace), text, lowered)


def _file_fact(workspace: Path, text: str, lowered: str) -> dict[str, Any] | None:
    try:
        exists = (workspace / text).exists()
    except OSError:
        return None
    if not exists:
        # 不存在：``*_exists`` 类检查可以直接判 failed（类型未知也不影响）。
        return {"path": text, "exists": False}
    suffix = Path(lowered).suffix
    kind = _VECTOR_KIND.get(suffix) or _RASTER_KIND.get(suffix) or _TABLE_KIND.get(suffix)
    if kind is None:
        return None
    return {"path": text, "exists": True, "kind": kind}


def _gdb_member_fact(
    workspace: Path, text: str, lowered: str, index: int
) -> dict[str, Any] | None:
    container = workspace / text[: index + len(_GDB_SUFFIX)]
    member = text[index + len(_GDB_SUFFIX) + 1 :]
    if not member or "/" in member:
        # 只判库内一层的成员（``gdb/子库/成员`` 这种嵌套不猜）。
        return None
    try:
        catalog = _read_catalog(container)
    except OSError:
        # 库目录本身不在 → 成员必然不存在；库在但读不到系统目录（假 GDB /
        # 不认识的版本）→ 不猜。
        try:
            if not container.is_dir():
                return {"path": text, "exists": False}
        except OSError:
            pass
        return None
    catalog = catalog.lower()
    if not _member_present(catalog, member):
        return {"path": text, "exists": False}
    is_raster = _member_present(catalog, _GDB_RASTER_MARKER + member)
    return {
        "path": text,
        "exists": True,
        "kind": "RasterDataset" if is_raster else "FeatureClass",
    }


def _read_catalog(container: Path) -> bytes:
    """读 File GDB 的系统目录，读不到先短重试一次（DAIR-473）。

    arcpy 正在写库时 ``a00000001.gdbtable`` 会短暂被独占锁住，一次 ``read_bytes``
    就抛 PermissionError。真 run 实测：同一步里 ``landcover_clip`` 能判、
    ``dem_clip`` 判不了（两次读取相差毫秒），于是 check 停在 ``skipped: no cheap
    facts``、那条旧 false 永远不翻案。重试一次即可消除这种瞬时锁。
    """
    path = container / _GDB_CATALOG
    try:
        return path.read_bytes()
    except OSError:
        time.sleep(0.05)
        return path.read_bytes()


def _member_present(catalog: bytes, name: str) -> bool:
    """系统目录里有没有这个成员名（大小写不敏感，按名字边界匹配）。

    成员名是「长度前缀 + UTF-8 字节」写进去的，所以先按精确形态找；名字里带中文
    时前缀可能是字符数而不是字节数，再退回「前后都不是名字字符」的边界匹配。
    """
    needle = name.encode("utf-8").lower()
    if not needle:
        return False
    if len(needle) < 256 and bytes([len(needle)]) + needle in catalog:
        return True
    start = 0
    while True:
        index = catalog.find(needle, start)
        if index < 0:
            return False
        end = index + len(needle)
        before = catalog[index - 1] if index else 0
        after = catalog[end] if end < len(catalog) else 0
        if not _is_name_byte(before) and not _is_name_byte(after):
            return True
        start = index + 1


def _is_name_byte(value: int) -> bool:
    """成员名里可能出现的字节（小写 ASCII 字母/数字/下划线，或 UTF-8 多字节）。"""
    return value >= 0x80 or value == 0x5F or 0x30 <= value <= 0x39 or 0x61 <= value <= 0x7A
