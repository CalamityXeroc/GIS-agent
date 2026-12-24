# -*- coding: utf-8 -*-
"""Output verifier: structural assertions + LLM requirement check.

The verifier is what makes "done" trustworthy: it refuses to accept an empty
or off-spec deliverable and produces a repair hint the loop can act on.
"""

from __future__ import annotations

import json
import logging
import math
import re
import time
from pathlib import Path
from typing import Any

from .tool_codec import extract_json_object

logger = logging.getLogger(__name__)

_VERIFY_CODE = r'''
import json as _json
import os as _os
import arcpy as _arcpy

_PATHS = {paths}

_arcpy.env.overwriteOutput = True

#: 图片后缀：Describe() 对 .jpg 也回 RasterDataset，会被当成栅格去读值域
_IMAGE_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".gif", ".webp"}


def _safe(fn, default=None):
    try:
        return fn()
    except Exception:
        return default


def _value_counts(name):
    """分类栅格的逐值像元数（只对少数值栅格做）。

    “修补后不含编码 10”这类需求，光有 min/max 证不了：验收只能回“缺直方图”，
    模型就去跑一遍 GP 生成 CSV 自证（实测为此多调 4 次 verify_outputs 共 206s）。
    先问 UNIQUEVALUECOUNT，<=20 才读像素；像元数 >50M 的直接跳过。
    """
    import numpy as _np

    unique = _safe(
        lambda: int(_arcpy.management.GetRasterProperties(name, "UNIQUEVALUECOUNT").getOutput(0))
    )
    if unique is None or unique < 1 or unique > 20:
        return None
    desc = _safe(lambda: _arcpy.Describe(name))
    pixels = _safe(lambda: int(desc.height) * int(desc.width), 0) or 0
    if pixels > 50_000_000:
        return None
    arr = _safe(lambda: _arcpy.RasterToNumPyArray(name, nodata_to_value=_np.nan))
    if arr is None:
        # 整型栅格不接受 nodata_to_value=NaN（"整型类型不支持 NaN"），退回裸读
        arr = _safe(lambda: _arcpy.RasterToNumPyArray(name))
    if arr is None:
        return None
    flat = arr.ravel()
    if _np.issubdtype(flat.dtype, _np.floating):
        flat = flat[~_np.isnan(flat)]
    else:
        nodata = _safe(lambda: float(_arcpy.Describe(name).noDataValue))
        if nodata is not None:
            flat = flat[flat != nodata]
    values, counts = _np.unique(flat, return_counts=True)
    return [{"value": float(v), "count": int(c)} for v, c in list(zip(values, counts))[:20]]


def _workspace_contents(p):
    """把 GDB 里的东西列出来。

    只回一个 ``kind=Workspace`` 的壳等于什么都没证：模型把 ``output/x.gdb`` 登记成
    产物时，验收看不见库里的栅格，就一直报“缺少仪器级证据”，逼它把栅格再导成 TIFF
    自证（实测为此多跑 5 个 execute_code + 4 次验收）。
    """
    out = []
    old = _arcpy.env.workspace
    try:
        _arcpy.env.workspace = p
        for name in (_arcpy.ListFeatureClasses() or [])[:20]:
            out.append({"name": name, "type": "FeatureClass"})
        for name in (_arcpy.ListRasters() or [])[:20]:
            item = {"name": name, "type": "Raster"}
            item["cell_size"] = _safe(lambda n=name: float(_arcpy.Describe(n).meanCellWidth))
            item["raster_min"] = _safe(
                lambda n=name: float(_arcpy.management.GetRasterProperties(n, "MINIMUM").getOutput(0))
            )
            item["raster_max"] = _safe(
                lambda n=name: float(_arcpy.management.GetRasterProperties(n, "MAXIMUM").getOutput(0))
            )
            item["value_counts"] = _safe(lambda n=name: _value_counts(n))
            out.append(item)
        for name in (_arcpy.ListTables() or [])[:10]:
            out.append({"name": name, "type": "Table"})
    finally:
        _arcpy.env.workspace = old
    return out


records = []
for _p in _PATHS:
    # GDB feature classes are not filesystem paths: trust arcpy.Exists first.
    rec = {"path": _p, "exists": bool(_os.path.exists(_p) or _arcpy.Exists(_p))}
    if not rec["exists"]:
        records.append(rec)
        continue
    rec["size"] = _safe(lambda p=_p: _os.path.getsize(p) if _os.path.isfile(p) else None)
    if _os.path.splitext(_p)[1].lower() in _IMAGE_EXT:
        # 图片只报存在/字节数；当成栅格去读值域既慢又没意义
        rec["kind"] = "Image"
        records.append(rec)
        continue
    if _arcpy.Exists(_p):
        desc = _safe(lambda p=_p: _arcpy.Describe(p))
        if desc is not None:
            sr = getattr(desc, "spatialReference", None)
            rec["kind"] = getattr(desc, "dataType", "") or ""
            rec["crs_name"] = getattr(sr, "name", "") if sr else ""
            rec["wkid"] = getattr(sr, "factoryCode", None) if sr else None
            rec["geom_type"] = getattr(desc, "shapeType", "") or ""
            rec["extent"] = _safe(lambda d=desc: [d.extent.XMin, d.extent.YMin, d.extent.XMax, d.extent.YMax])
            if rec["kind"] in ("FeatureClass", "ShapeFile") or rec["geom_type"]:
                rec["feature_count"] = _safe(lambda p=_p: int(_arcpy.management.GetCount(p)[0]))
                fields = _safe(lambda p=_p: _arcpy.ListFields(p), []) or []
                rec["fields"] = [f.name for f in fields]
                # GetCount 成功即表明要素类可读，不再额外构建内存图层重复计数（避免多余 GP 开销与内核挂死风险）
                rec["geometry_valid"] = (
                    rec["feature_count"] is not None and rec["feature_count"] >= 0
                )
            if rec["kind"] == "Workspace":
                rec["contents"] = _safe(lambda p=_p: _workspace_contents(p), []) or []
            if getattr(desc, "dataType", "") == "RasterDataset":
                rec["band_count"] = _safe(lambda p=_p: int(_arcpy.Describe(p).bandCount))
                rec["raster_min"] = _safe(lambda p=_p: float(_arcpy.management.GetRasterProperties(p, "MINIMUM").getOutput(0)))
                rec["raster_max"] = _safe(lambda p=_p: float(_arcpy.management.GetRasterProperties(p, "MAXIMUM").getOutput(0)))
                rec["value_counts"] = _safe(lambda p=_p: _value_counts(p))
    records.append(rec)

set_result({"records": records})
'''


def _mtime_key(path: Path) -> float:
    """文件 mtime（取不到时返回 0）——识图缓存的失效依据。"""
    try:
        return path.stat().st_mtime
    except OSError:
        return 0.0


def _shrink_json(value: Any, budget: int, depth: int = 0) -> Any:
    """递归缩水 JSON（保持结构合法），给“内容太长”的验收材料用。

    存在的理由：直接把 JSON 字符串切到 max_chars 会截在字符串中间，
    ``json.loads`` 随即抛 JSONDecodeError，把整个任务拖死（实测踩到）。
    这里只截长字符串、只留前几个列表项，得到的仍是合法 JSON。
    """
    if depth > 6:
        return "…"
    if isinstance(value, str):
        room = max(16, budget // 4)
        return value if len(value) <= room else value[: room - 1] + "…"
    if isinstance(value, list):
        kept = [_shrink_json(item, max(32, budget // 2), depth + 1) for item in value[:3]]
        if len(value) > 3:
            kept.append(f"…（共 {len(value)} 项）")
        return kept
    if isinstance(value, dict):
        share = max(32, budget // max(1, len(value)))
        return {str(k): _shrink_json(v, share, depth + 1) for k, v in list(value.items())[:12]}
    return value


def _artifact_exists(path: str) -> bool:
    """已删除的产物不该再算产物（文件系统或 GDB 语义都试一下）。

    注意：本函数可能跑在**没有 arcpy 的解释器**里（benchmark/CLI 的 venv）。
    GDB 内的要素类/栅格在文件系统上根本不存在，只有 arcpy 能判——此时
    “判不了”不能当成“不存在”，否则会把合法产物剔除（14 届 4a-1 实测：
    finish 里列的 4 个 kde_* 栅格全被剔除，验收只说“缺失栅格元数据”，
    agent 空转到轮次上限）。所以无法用 arcpy 时，把 GDB 内路径当作存在，
    交给后面跑在内核里的 structural_check 去实测。
    """
    try:
        if Path(path).exists():
            return True
    except Exception:
        pass
    normalized = str(path).lower().replace("\\", "/")
    in_gdb = ".gdb/" in normalized
    try:
        import arcpy  # type: ignore

        return bool(arcpy.Exists(path))
    except Exception:
        # 没有 arcpy：GDB 内要素判不了，不要当不存在（见 docstring）
        return in_gdb


#: 识别「需求与实测/过程证据冲突」的判词特征（DAIR-562 F2）。
_CONFLICT_RE = re.compile(
    r"(?:与(?:验收|需求|题面)?(?:要求|标准)?(?:存在)?冲突|需求(?:要求)?(?:存在)?冲突|"
    r"(?:过程|实测|控制点|坐标|数据实际|实际为|反推)[^。；\n]{0,50}(?:实际|反推|冲突|不一致|并非|不符)|"
    r"(?:控制点|实测|坐标范围|数据实际|过程证据|实际为|反推)[^。；\n]{0,60}(?:但|而|与)[^。；\n]{0,40}(?:\.prj|声明|验收|需求|要求|标准)|"
    r"(?:但|而)\s*(?:\.prj|声明|验收|需求|题面)[^。；\n]{0,30}(?:写的是|要求|声明|为|是)|"
    r"requirement\s+conflict|conflict\s+with\s+(?:observed|actual|evidence))",
    re.IGNORECASE,
)

#: 冲突/unverifiable 场景下禁止输出的「指令性覆盖修改」句式（DAIR-562 F2）。
_PRESCRIPTIVE_OVERRIDE_RE = re.compile(
    r"(?:按(?:验收|需求)要求|若严格按需求|应填|应改为|改为|改成|修正为|修改为|替换成|换成|覆写为|"
    r"需将[^。；\n]{0,40}(?:改|换|修正|填)|should\s+be\s+changed\s+to|change\s+[^\n.]{0,40}\s+to|"
    r"replace\s+[^\n.]{0,40}\s+with|overwrite\s+[^\n.]{0,40}\s+with)",
    re.IGNORECASE,
)


def _looks_like_conflict(text: str) -> bool:
    return bool(text and _CONFLICT_RE.search(str(text)))


def _sanitize_conflict_hint(hint: str) -> str:
    """在存在需求-实测冲突或 unverifiable 条款时，剥离「应该改成哪样」的指令性 hint。"""
    raw = str(hint or "").strip()
    if not raw:
        return ""
    # 按句拆分，仅保留不含覆盖性修改指令的中性陈述
    parts = [seg.strip() for seg in re.split(r"[。；;\n]+", raw) if seg.strip()]
    kept = [seg for seg in parts if not _PRESCRIPTIVE_OVERRIDE_RE.search(seg)]
    return "；".join(kept).strip()


def _sanitize_semantic_verdict(
    parsed: dict[str, Any],
    requirements: list[dict[str, Any]],
) -> dict[str, Any]:
    """确定性后处理语义验收结论（DAIR-562 F1 / F2）。

    1. 任何 ``status == "unverifiable"``（或含 ``unverifiable_constants``）的需求不得判
       FAIL、不得进 ``missing``，一律归为 ``UNVERIFIABLE``；
    2. 任何呈现「需求条款与实测/过程证据冲突」的逐条结论或缺失项不得判 FAIL，
       一律降级为 ``UNVERIFIABLE``；
    3. 出现上述冲突/unverifiable 时，剥离 ``repair_hint`` 里「应该改成哪样」的覆盖指令，
       禁止诱导模型篡改实测结论与溯源。
    """
    unverifiable_ids = {
        str(r.get("id") or "")
        for r in (requirements or [])
        if isinstance(r, dict)
        and (
            str(r.get("status", "")).lower() == "unverifiable"
            or bool(r.get("unverifiable_constants"))
        )
    }
    unverifiable_ids.discard("")

    conflict_ids: set[str] = set()
    unverifiable_notes: list[str] = []
    per_req = parsed.get("per_requirement")
    cleaned_per_req: list[dict[str, Any]] = []
    if isinstance(per_req, list):
        for item in per_req:
            if not isinstance(item, dict):
                continue
            entry = dict(item)
            rid = str(entry.get("id") or "")
            status = str(entry.get("status") or "").upper()
            evidence = str(entry.get("evidence") or "")
            is_unv = rid in unverifiable_ids or status in {"UNVERIFIABLE", "CONFLICT"}
            is_conflict = _looks_like_conflict(evidence)
            if is_unv or is_conflict:
                if rid:
                    conflict_ids.add(rid)
                if status in {"FAIL", "CONFLICT"} or is_unv:
                    entry["status"] = "UNVERIFIABLE"
                if evidence:
                    unverifiable_notes.append(f"{rid}: {evidence}" if rid else evidence)
            cleaned_per_req.append(entry)
        parsed["per_requirement"] = cleaned_per_req

    # 过滤掉指向 unverifiable / 冲突需求的 missing 条目
    raw_missing = parsed.get("missing") or []
    kept_missing: list[str] = []
    for m in raw_missing:
        text = str(m or "").strip()
        if not text:
            continue
        hit_id = any(
            re.search(rf"(?<![A-Za-z0-9_]){re.escape(rid)}(?![A-Za-z0-9_])", text)
            for rid in (unverifiable_ids | conflict_ids)
        )
        if hit_id or _looks_like_conflict(text):
            unverifiable_notes.append(text)
            continue
        kept_missing.append(text)
    parsed["missing"] = kept_missing
    if unverifiable_notes:
        parsed["unverifiable"] = list(dict.fromkeys(unverifiable_notes))

    # 若存在冲突或 unverifiable，严禁输出「应该改成哪样」的 repair_hint
    raw_hint = str(parsed.get("repair_hint") or "")
    has_conflict_or_unv = bool(
        conflict_ids or unverifiable_ids or unverifiable_notes or _looks_like_conflict(raw_hint)
    )
    if has_conflict_or_unv:
        sanitized = _sanitize_conflict_hint(raw_hint)
        has_real_failure = bool(kept_missing) or any(
            str(item.get("status", "")).upper() == "FAIL"
            for item in cleaned_per_req
        )
        parsed["repair_hint"] = sanitized if has_real_failure else ""
    return parsed


class Verifier:
    """Two-layer verifier: structural + semantic."""

    def __init__(
        self,
        *,
        workspace: str | Path,
        code_runner: Any = None,
        llm_client: Any = None,
        min_image_bytes: int = 8_000,
        hygiene_mode: str = "warn",
        vision_mode: str = "warn",
        hygiene_max_duplicate_families: int = 0,
        hygiene_ratio_limit: float = 5.0,
        hygiene_forbid_suffixes: list[str] | None = None,
        verify_budget_seconds: float = 15.0,
        invariant_gate_enabled: bool = True,
        provenance_tracker: Any = None,
        provenance_autofill_missing: bool = False,
        carto_gate_mode: str = "warn",
        carto_critic_enabled: bool = False,
    ):
        self.workspace = Path(workspace)
        self.code_runner = code_runner
        self.llm_client = llm_client
        self.min_image_bytes = min_image_bytes
        #: 确定性空间物理与守恒硬门禁（DAIR-564 §3.1，默认开启，<2s，0 LLM token）。
        self.invariant_gate_enabled = bool(invariant_gate_enabled)
        self.provenance_tracker = provenance_tracker
        self.provenance_autofill_missing = bool(provenance_autofill_missing)
        #: 单 run 验收耗时上限（秒，DAIR-562 F7）：超出后复用确定性检查与最近一次语义结果，
        #: 防止尾部反复堆叠 15s 级 LLM 验收。<=0 表示不设上限。
        self.verify_budget_seconds = float(verify_budget_seconds or 0.0)
        self._verify_elapsed_seconds: float = 0.0
        #: 当前正在执行中的 verify() 起始时刻（monotonic），供内部各阶段实时读取累计已耗预算（DAIR-569 P1）。
        self._active_verify_started: float | None = None
        self._verify_calls: int = 0
        self._last_semantic: dict[str, Any] | None = None
        # 交付卫生：warn（默认，仅提醒）| block（重复中间件/过程文件算验收不通过）| off
        self.hygiene_mode = str(hygiene_mode or "warn").lower()
        # 卫生判据参数（与配方侧的 deliverable_hygiene_ok 用同一套键，
        # 以前这里硬编码 0 / 5.0，导致同一份交付物“配方判不过、验收判过”）。
        self.hygiene_max_duplicate_families = max(0, int(hygiene_max_duplicate_families or 0))
        self.hygiene_ratio_limit = max(0.0, float(hygiene_ratio_limit or 0.0))
        self.hygiene_forbid_suffixes = (
            [str(item).lower() for item in hygiene_forbid_suffixes]
            if hygiene_forbid_suffixes
            else None
        )
        # 图面识图质检：让识图模型看图，判定中文是否可读/图面是否被裁；warn|block|off
        self.vision_mode = str(vision_mode or "warn").lower()
        #: 模块 D 制图确定性硬门禁（H1–H14）模式：warn（默认提醒）| block（阻断交付）| off
        self.carto_gate_mode = str(carto_gate_mode or "warn").lower()
        #: 是否对带 .spec.json 的专题图启用 10 维 VLM Visual Spatial Critic 盲评
        self.carto_critic_enabled = bool(carto_critic_enabled)
        self._carto_vlm_cache: dict[str, dict[str, Any]] = {}
        #: 识图结论缓存：``(路径, mtime) -> 结论``。
        #: 同一批产物在一个 run 里会被验两次（verify_outputs + finish），
        #: 没有缓存就要把每张图看两遍（实测验图开销高达 200s+）。
        self._vision_cache: dict[tuple[str, float], dict[str, Any]] = {}
        #: 语义验收结论缓存：``材料指纹 -> 结论``。
        #: ``verify_outputs`` 与 finish 的 ``verification`` 走的是同一个
        #: ``verify()``，同一批产物 + 同一份 summary 会各跑一次 45~64s 的
        #: 语义验收（实测组合任务 4 次 verify_outputs 共 206s）。材料没变就复用。
        self._semantic_cache: dict[str, dict[str, Any]] = {}
        #: 结构体检缓存：``签名 -> records``。
        #: 同一批产物一个 run 里会被验好几次（verify_outputs + 多次 finish），
        #: 每次都要跑一趟内核（实测 25 条 14~25s）。产物没变就别再问一次内核。
        self._structural_cache: dict[tuple, list[dict[str, Any]]] = {}
        #: 空间物理与守恒硬门禁缓存：``(产物签名, 血缘事件数) -> audit_dict``。
        self._invariant_cache: dict[tuple, dict[str, Any]] = {}

    def for_workspace(
        self,
        workspace: str | Path,
        *,
        code_runner: Any = None,
        provenance_tracker: Any = None,
    ) -> "Verifier":
        """构造绑定到隔离工作区（如 TTC 子路径 ``.ttc/path_i``）的独立 Verifier。

        保留父 Verifier 的验收策略开关，但清空全部缓存与预算计时器，并使
        ``workspace`` / ``provenance_tracker`` 与隔离工作区严格同源。
        """
        return Verifier(
            workspace=workspace,
            code_runner=self.code_runner if code_runner is None else code_runner,
            llm_client=self.llm_client,
            min_image_bytes=self.min_image_bytes,
            hygiene_mode=self.hygiene_mode,
            vision_mode=self.vision_mode,
            hygiene_max_duplicate_families=self.hygiene_max_duplicate_families,
            hygiene_ratio_limit=self.hygiene_ratio_limit,
            hygiene_forbid_suffixes=(
                list(self.hygiene_forbid_suffixes)
                if self.hygiene_forbid_suffixes
                else None
            ),
            verify_budget_seconds=self.verify_budget_seconds,
            invariant_gate_enabled=self.invariant_gate_enabled,
            provenance_tracker=provenance_tracker,
            provenance_autofill_missing=self.provenance_autofill_missing,
            carto_gate_mode=self.carto_gate_mode,
            carto_critic_enabled=self.carto_critic_enabled,
        )

    # --------------------------------------------------------------- budget
    def _current_verify_elapsed(self) -> float:
        """本次 run 迄今累计验收耗时（含当前正在进行的 verify 调用）。"""
        elapsed = float(self._verify_elapsed_seconds or 0.0)
        if self._active_verify_started is not None:
            elapsed += max(0.0, time.monotonic() - self._active_verify_started)
        return elapsed

    def _remaining_verify_budget(self) -> float | None:
        """剩余验收预算（秒）；verify_budget_seconds <= 0 时返回 None（不限）。"""
        if self.verify_budget_seconds <= 0:
            return None
        return max(0.0, self.verify_budget_seconds - self._current_verify_elapsed())

    # ------------------------------------------------------------- structural
    _PLAIN_TEXT_EXTS = frozenset({".csv", ".txt", ".md"})
    _PLAIN_FILE_EXTS = frozenset(
        {".json", ".html", ".pdf", ".docx", ".doc", ".pptx", ".ppt", ".xlsx", ".xls", ".svg"}
    )
    _IMAGE_FILE_EXTS = frozenset({".png", ".jpg", ".jpeg", ".bmp", ".gif", ".webp"})

    def _fast_structural_record(self, path: str) -> dict[str, Any] | None:
        """纯 Python 毫秒级结构体检（覆盖普通文件、图片与可完整解析的 shapefile）。

        仅在能够**完整**产出与 ArcPy 等价元数据时返回记录；GDB、栅格、损坏或未知 WKT
        的 shapefile 返回 None，交由 ArcPy 内核检查。
        """
        lowered = str(path).lower().replace("\\", "/")
        if ".gdb/" in lowered or lowered.endswith(".gdb"):
            return None
        target = Path(path)
        try:
            if not target.is_file():
                return None
            size = int(target.stat().st_size)
        except OSError:
            return None
        suffix = target.suffix.lower()
        if suffix in self._IMAGE_FILE_EXTS:
            return {
                "path": path,
                "exists": True,
                "size": size,
                "kind": "Image",
                "crs_name": "",
                "wkid": None,
                "geom_type": "",
                "extent": None,
            }
        if suffix in self._PLAIN_TEXT_EXTS or suffix in self._PLAIN_FILE_EXTS:
            return {
                "path": path,
                "exists": True,
                "size": size,
                "kind": "TextFile" if suffix in self._PLAIN_TEXT_EXTS else "File",
                "crs_name": "",
                "wkid": None,
                "geom_type": "",
                "extent": None,
            }
        if suffix != ".shp":
            return None
        try:
            from .cheap_facts import read_dbf_stats, read_prj_crs, read_shp_geometry_summary

            geom = read_shp_geometry_summary(target)
            dbf = read_dbf_stats(target)
            if geom is None or dbf is None:
                return None
            fc_geom = int(geom.get("feature_count") or 0)
            fc_dbf = int(dbf.get("feature_count") or 0)
            if fc_geom != fc_dbf:
                return None
            crs_name, wkid = read_prj_crs(target)
            if target.with_suffix(".prj").is_file() and wkid is None:
                # 未知自定义 WKT：交给 ArcPy Describe 解析精确 factoryCode
                return None
            bbox = geom.get("bbox")
            if fc_geom > 0 and (
                not isinstance(bbox, list)
                or len(bbox) != 4
                or not all(isinstance(v, (int, float)) and math.isfinite(float(v)) for v in bbox)
            ):
                return None
            fields = ["FID", "Shape"] + [
                f for f in (dbf.get("fields") or []) if f not in ("FID", "Shape")
            ]
            rec: dict[str, Any] = {
                "path": path,
                "exists": True,
                "size": size,
                "kind": "ShapeFile",
                "crs_name": crs_name,
                "wkid": wkid,
                "geom_type": str(geom.get("geom_type") or ""),
                "extent": bbox,
                "feature_count": fc_geom,
                "fields": fields,
                "geometry_valid": True,
                "field_stats": dbf.get("field_stats") or {},
            }
            if geom.get("area_total_km2") is not None:
                rec["area_total_km2"] = round(float(geom["area_total_km2"]), 4)
            return rec
        except Exception:
            return None

    def structural_check(self, artifacts: list[str]) -> list[dict[str, Any]]:
        """Check existence and GIS metadata for artifacts (pure-Python fast path + budget-bounded ArcPy)."""
        paths = [str(p) for p in artifacts if str(p).strip()]
        if not paths:
            return []
        cache_key = self._structural_key(paths)
        cached = self._structural_cache.get(cache_key)
        if cached is not None:
            logger.debug("structural_check 命中缓存（%d 条）", len(cached))
            return [dict(record) for record in cached]

        fast_by_path: dict[str, dict[str, Any]] = {}
        arcpy_paths: list[str] = []
        for path in paths:
            fast = self._fast_structural_record(path)
            if fast is not None:
                fast_by_path[path] = fast
            else:
                arcpy_paths.append(path)

        arcpy_by_path: dict[str, dict[str, Any]] = {}
        if arcpy_paths and self.code_runner is not None:
            remaining = self._remaining_verify_budget()
            min_struct = 0.25 if self.verify_budget_seconds >= 1.0 else 0.02
            if remaining is not None and remaining <= min_struct:
                logger.info(
                    "structural_check 剩余验收预算不足（%.2fs），跳过 ArcPy 内核检查改用纯 Python 兜底",
                    remaining,
                )
            else:
                if remaining is not None:
                    cap = (
                        min(remaining, self.verify_budget_seconds * 0.45)
                        if self.verify_budget_seconds >= 3.0
                        else remaining
                    )
                    arcpy_timeout = max(0.2, min(120.0, cap))
                else:
                    arcpy_timeout = 120.0
                code = _VERIFY_CODE.replace("{paths}", json.dumps(arcpy_paths, ensure_ascii=False))
                outcome = self.code_runner.run(code, timeout=arcpy_timeout)
                if outcome.ok and isinstance(outcome.result, dict):
                    for rec in outcome.result.get("records", []):
                        if isinstance(rec, dict) and rec.get("path"):
                            arcpy_by_path[str(rec["path"])] = rec

        results: list[dict[str, Any]] = []
        for path in paths:
            if path in fast_by_path:
                results.append(fast_by_path[path])
            elif path in arcpy_by_path:
                results.append(arcpy_by_path[path])
            else:
                # 内核检查失败或预算跳过时不能退回纯文件系统判断：GDB 内要素类/栅格会误报“产出不存在”。
                exists = _artifact_exists(path)
                target = Path(path)
                results.append(
                    {
                        "path": path,
                        "exists": exists,
                        "size": target.stat().st_size if exists and target.is_file() else None,
                    }
                )
        for record in results:
            path = str(record.get("path", ""))
            if Path(path).suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp"}:
                record["image"] = self._check_image(Path(path))
        self._enrich_structural_field_stats(results)
        # 读栅格会生成 .aux.xml，把父目录 mtime 改掉：用**读完之后**的签名当键，
        # 否则下一次永远 miss（实测第一次读完后第二、三次验收还会各花 20s+）。
        self._structural_cache[self._structural_key(paths)] = [dict(record) for record in results]
        return results

    def _enrich_structural_field_stats(self, records: list[dict[str, Any]]) -> None:
        """用纯 Python DBF 统计给 shapefile 补上数值字段 sum/min/max（<30ms，零内核开销）。"""
        try:
            from .cheap_facts import read_shapefile_summary
        except Exception:
            return
        for record in records:
            if not record.get("exists") or record.get("field_stats"):
                continue
            path = Path(str(record.get("path") or ""))
            if path.suffix.lower() != ".shp" or not path.is_file():
                continue
            summary = read_shapefile_summary(path)
            if not summary:
                continue
            if summary.get("field_stats"):
                record["field_stats"] = summary["field_stats"]
            if record.get("feature_count") is None and summary.get("feature_count") is not None:
                record["feature_count"] = summary["feature_count"]
            if summary.get("area_total_km2") is not None:
                record.setdefault("area_total_km2", round(float(summary["area_total_km2"]), 4))

    def _structural_key(self, paths: list[str]) -> tuple:
        """产物清单 + 每个路径的 (mtime, size) 签名。

        GDB 内的要素/栅格在文件系统上不存在，退一步用其父目录（``x.gdb``）的 mtime：
        库内增删条目会改变它。
        """
        parts: list[tuple[str, float, int | None]] = []
        dir_cache: dict[str, tuple[float, int]] = {}
        for path in paths:
            target = Path(path)
            try:
                stat = target.stat()
            except OSError:
                stat = None
            if stat is not None and not target.is_dir():
                parts.append((path, round(stat.st_mtime, 3), stat.st_size))
                continue
            # 目录形态的产物（``output/x.gdb`` 本身就会被 _discover_outputs 当产物）：
            # 目录自身的 mtime 不随库内数据文件变化，必须看目录里所有文件。
            dir_target = target if stat is not None else target.parent
            folder = str(dir_target).lower()
            if folder not in dir_cache:
                dir_cache[folder] = self._dir_signature(dir_target)
            mtime, size = dir_cache[folder]
            parts.append((path, mtime, size))
        return tuple(sorted(parts))

    @staticmethod
    def _dir_signature(folder: Path) -> tuple[float, int]:
        """目录内所有文件的 (最大 mtime, 总大小)。

        只看目录自身的 mtime 不够：**原地改库内条目**（追加要素、改属性、重算值）
        只改数据文件，不改目录时间戳 → 缓存命中，验收拿到的还是旧 feature_count。
        """
        newest = 0.0
        total = 0
        try:
            items = list(folder.iterdir())
        except OSError:
            return (0.0, 0)
        for item in items:
            try:
                stat = item.stat()
            except OSError:
                continue
            if stat.st_mtime > newest:
                newest = round(stat.st_mtime, 3)
            total += stat.st_size
        return (newest, total)

    @staticmethod
    def _run_started_at(state: Any) -> float | None:
        """本次 run 的起始时间戳（只用来过滤“历史产物”）。取不到就不过滤。"""
        from datetime import datetime

        raw = str(getattr(state, "created_at", "") or "")
        if not raw:
            return None
        try:
            return datetime.fromisoformat(raw.replace("Z", "+00:00")).timestamp() - 1.0
        except Exception:
            return None

    def artifact_signature(self, paths: list[str]) -> tuple:
        """产物指纹（路径 + mtime/size + 库目录内文件），供 loop 判“产物有没有变”。

        只比路径不够：模型原地改同一个文件（或往库里补要素）在纯路径比较下
        等于“没改”，会让“同一理由重复拒绝”的降级判据误判。
        """
        return self._structural_key([str(item) for item in paths if str(item).strip()])

    def _merge_discovered(self, artifacts: list[str], discovered: list[str]) -> list[str]:
        """把 output/ 下实际存在、但没登记过的产出补进产物清单。

        实测：模型用 ``csv`` 模块写的 ``output/分布中心.csv`` 从未进过 artifacts
        （工具只从 set_result / 代码里的字面量路径提产物），验收看不到它，就一直
        报“缺失该 CSV”，模型反复补证也无法自证——这是 4 次 finish 连拒的主因之一。

        已声明库内具体条目时不再补整个 ``.gdb`` 目录：目录只是弱证据，而且会
        把“库里有哪几个数据集”这个问题又推回给模型。
        """
        merged = list(artifacts)
        have = {str(Path(item).resolve()).lower().replace("\\", "/") for item in merged}
        for path in discovered:
            key = str(Path(path).resolve()).lower().replace("\\", "/")
            if key in have:
                continue
            if key.endswith(".gdb") and any(item.startswith(key + "/") for item in have):
                continue
            merged.append(path)
            have.add(key)
        return merged

    def _discover_outputs(self, *, limit: int = 50, since: float | None = None) -> list[str]:
        """Best-effort discovery of produced files under workspace/output.

        与 ``tools.discover_output_artifacts`` 共用同一套发现与过滤口径：
        剪枝 ``_work/`` 等过程目录、跳过伴生 ``.dbf``（独立 ``.dbf`` 表保留）、忽略 Office 锁文件。
        """
        from .tools import discover_output_artifacts

        return discover_output_artifacts(self.workspace, limit=limit, since=since)

    def _check_image(self, path: Path) -> dict[str, Any]:
        if not path.exists():
            return {"ok": False, "reason": "missing"}
        size = path.stat().st_size
        if size < self.min_image_bytes:
            return {"ok": False, "reason": f"file too small ({size} bytes)"}
        try:
            from PIL import Image  # type: ignore
            import numpy as np  # type: ignore

            with Image.open(path) as img:
                gray = img.convert("L")
                arr = np.asarray(gray, dtype="float32")
            std = float(arr.std())
            mean = float(arr.mean())
            # A blank canvas has near-zero variance.
            ok = std > 3.0
            return {
                "ok": ok,
                "std": round(std, 2),
                "mean": round(mean, 2),
                "size": size,
                "reason": "" if ok else "image appears blank (low variance)",
            }
        except Exception as exc:
            logger.debug("image check skipped: %s", exc)
            return {"ok": True, "reason": f"image check unavailable: {exc}"}

    # --------------------------------------------------------------- semantic
    def semantic_check(self, state: Any, structural: list[dict[str, Any]]) -> dict[str, Any]:
        """Ask the LLM to verify requirements against artifacts/methodology.

        DAIR-583 P1-4：LLM 异常/流超时/响应不可解析/预算耗尽严禁默认返回 ``pass: True``（假绿），
        一律显式标 ``pass: None`` 与 ``status="unavailable"|"skipped"``。
        """
        if self.llm_client is None or state is None:
            return {
                "pass": None,
                "status": "skipped",
                "skipped": True,
                "unavailable": False,
                "per_requirement": [],
                "missing": [],
                "repair_hint": "",
                "note": "semantic check skipped",
            }
        requirements = [r.to_dict() for r in getattr(state, "requirements", [])]
        if not requirements:
            return {
                "pass": None,
                "status": "skipped",
                "skipped": True,
                "unavailable": False,
                "per_requirement": [],
                "missing": [],
                "repair_hint": "",
                "note": "no requirements",
            }
        payload = {
            "goal": state.goal,
            "requirements": requirements,
            "methodology": getattr(state, "methodology", ""),
            "final_summary": getattr(state, "final_summary", ""),
            "artifacts": structural,
            "tasklist": [t.to_dict() for t in getattr(state, "tasklist", [])],
            # 设计规格（.spec.json）与决策文件（decisions.json）的**实际内容**。
            # 实测坑（B2 / A1）：以前只读 .spec.json、不读 decisions.json，验收连续 3 次
            # 报“缺失 decisions.json 实际内容”并耗掉 40.7s（DAIR-562 F2/F7）。
            "spec_contents": self._read_spec_contents(),
            "decisions_contents": self._read_decisions_contents(),
        }
        cache_key = self._semantic_key(payload)
        cached = self._semantic_cache.get(cache_key)
        if cached is not None:
            logger.debug("semantic_check 命中缓存（材料未变）")
            return dict(cached)
        elapsed_now = self._current_verify_elapsed()
        remaining_for_llm: float | None = None
        if self.verify_budget_seconds > 0:
            reserve = min(0.5, self.verify_budget_seconds * 0.1)
            remaining_for_llm = self.verify_budget_seconds - elapsed_now - reserve
            min_useful = 1.5 if self.verify_budget_seconds >= 3.0 else 0.01
            if remaining_for_llm < min_useful:
                logger.info(
                    "semantic_check 达到单 run 验收耗时上限（已耗 %.2fs / 上限 %.1fs），跳过 LLM 验收",
                    elapsed_now,
                    self.verify_budget_seconds,
                )
                if self._last_semantic is not None:
                    reused = dict(self._last_semantic)
                    reused["skipped"] = True
                    reused["note"] = "verify_budget_exhausted_reused"
                    return reused
                return {
                    "pass": None,
                    "status": "skipped",
                    "skipped": True,
                    "unavailable": True,
                    "per_requirement": [],
                    "missing": [],
                    "repair_hint": "",
                    "note": "verify_budget_exhausted",
                }
        prompt = (
            "你是 GIS 成果验收专家。请对照需求清单逐条验收下面的产出。\n"
            "只输出一个紧凑 JSON 对象（不要多余说明，每条 evidence 限 35 字以内只写关键实测字段/数字）：\n"
            '{"pass": true/false, "per_requirement": [{"id": "...", "status": "PASS|FAIL|PARTIAL|UNVERIFIABLE", '
            '"evidence": "..."}], "missing": ["..."], "repair_hint": "下一步应修复什么"}\n'
            "判定标准：产物必须真实存在且满足需求（坐标系/字段/要素数/图层/地图要素等）。"
            "如果需求无法从证据判断，标 PARTIAL 或 UNVERIFIABLE 并说明原因。\n"
            "防误改硬规则：\n"
            "1. status 为 unverifiable 的需求条目不得判 FAIL、不得写入 missing，标 UNVERIFIABLE。\n"
            "2. 若需求条文与实测/过程证据冲突（例如需求写了某 EPSG，但控制点/坐标范围表明真实坐标系不同），"
            "必须标 UNVERIFIABLE 而非 FAIL，且 repair_hint 严禁输出「应改为 X / 按验收要求应填 X」的修改指令。\n\n"
            f"验收材料：\n{json.dumps(payload, ensure_ascii=False, default=str)[:18000]}"
        )
        try:
            chat_kwargs: dict[str, Any] = {"task_type": "verify", "max_tokens": 1500}
            if remaining_for_llm is not None:
                chat_kwargs["budget_seconds"] = remaining_for_llm
            try:
                response = self.llm_client.chat(
                    [
                        {"role": "system", "content": "你只输出紧凑 JSON。"},
                        {"role": "user", "content": prompt},
                    ],
                    **chat_kwargs,
                )
            except TypeError:
                response = self.llm_client.chat(
                    [
                        {"role": "system", "content": "你只输出紧凑 JSON。"},
                        {"role": "user", "content": prompt},
                    ],
                    task_type="verify",
                )
            parsed = extract_json_object(response.content)
        except Exception as exc:
            logger.warning("semantic verification failed: %s", exc)
            failed_sem = {
                "pass": None,
                "status": "unavailable",
                "skipped": True,
                "unavailable": True,
                "error": str(exc)[:300],
                "per_requirement": [],
                "missing": [],
                "repair_hint": "",
                "note": f"llm error: {exc}",
            }
            self._last_semantic = dict(failed_sem)
            return failed_sem
        if not isinstance(parsed, dict):
            unparseable = {
                "pass": None,
                "status": "unavailable",
                "skipped": True,
                "unavailable": True,
                "error": "unparseable llm verdict",
                "per_requirement": [],
                "missing": [],
                "repair_hint": "",
                "note": "unparseable llm verdict",
            }
            self._last_semantic = dict(unparseable)
            return unparseable
        parsed.setdefault("per_requirement", [])
        parsed.setdefault("missing", [])
        parsed.setdefault("repair_hint", "")
        parsed = _sanitize_semantic_verdict(parsed, requirements)
        # 模型自报的 ``pass`` 只当参考，不放行判据：它常因一条 PARTIAL 就写
        # ``pass:false``，而真正的否决判据（``verify()`` 里的 ``failed_reqs``）
        # 只认 FAIL。照抄自报值等于让模型用一条本来不拦交付的理由把整单否掉
        # （「跑完了却被自己误判否决」，DAIR-437）。按逐条结论重算。
        model_pass = bool(parsed.get("pass", False))
        failed = [
            item
            for item in (parsed.get("per_requirement") or [])
            if isinstance(item, dict) and str(item.get("status", "")).upper() == "FAIL"
        ]
        # 逐条结论为空时退回模型自报值（fail-closed）：模型写 ``pass:false`` 却
        # 没给任何 per_requirement 的回复，重算公式会算成 True 直接放行，等于把
        # 否决权交给「什么都没说」。没结论就认模型自己的判断（DAIR-441）。
        parsed["pass"] = (not failed) if parsed["per_requirement"] else model_pass
        #: 模型自报值留作观测信号：与重算值不一致说明模型的判定口径在漂。
        parsed["model_pass"] = model_pass
        parsed["status"] = "passed" if parsed["pass"] else "failed"
        parsed["skipped"] = False
        parsed["unavailable"] = False
        if model_pass != parsed["pass"]:
            logger.warning(
                "语义验收模型自报 pass=%s，逐条结论有 %d 条 FAIL，按逐条结论记 pass=%s",
                model_pass,
                len(failed),
                parsed["pass"],
            )
        self._last_semantic = dict(parsed)
        self._semantic_cache[cache_key] = dict(parsed)
        while len(self._semantic_cache) > 8:  # 一个 run 里产物变几次，够用
            self._semantic_cache.pop(next(iter(self._semantic_cache)))
        return parsed

    @staticmethod
    def _semantic_key(payload: dict[str, Any]) -> str:
        """验收材料（需求/产物/摘要/规格）的指纹。材料没变，结论就不会变。"""
        import hashlib

        raw = json.dumps(payload, ensure_ascii=False, sort_keys=True, default=str)
        return hashlib.sha1(raw.encode("utf-8")).hexdigest()

    def _read_spec_contents(self, *, limit: int = 6, max_chars: int = 1200) -> list[dict[str, Any]]:
        """读出产出目录下 ``*.spec.json`` 的关键内容，供语义验收核对。

        只取**判据相关**的字段（分级边界/渲染器决策），不把整份设计文档塞进 prompt：
        ``.spec.json`` 可达 8 KB，整份塞进去会挤掉其它证据。
        """
        out: list[dict[str, Any]] = []
        out_root = self.workspace / "output"
        if not out_root.exists():
            return out
        for path in sorted(out_root.rglob("*.spec.json")):
            if len(out) >= limit:
                break
            try:
                raw = json.loads(path.read_text(encoding="utf-8"))
            except Exception:
                continue
            if not isinstance(raw, dict):
                continue
            keys = (
                "class_bounds", "bounds", "break_values", "class_breaks",
                "legend_class_bounds", "explicit_bounds", "renderer", "decisions",
                "title", "theme", "region", "scale", "purpose",
            )
            picked = {k: raw[k] for k in keys if k in raw}
            if not picked:
                picked = {"keys": sorted(raw.keys())[:20]}
            text = json.dumps(picked, ensure_ascii=False, default=str)
            if len(text) > max_chars:
                # 超长时**不能直接截断再 json.loads**：截在字符串中间会得到
                # 非法 JSON 并抛 JSONDecodeError，把整个任务拖死（实测：有
                # 孤立的 .spec.json 内容不完整 → 验收阶段崩 → run 直接挂）。
                # 这里改成保留结构地递归缩水，实在不行就退成纯文本。
                picked = _shrink_json(picked, max_chars)
                text = json.dumps(picked, ensure_ascii=False, default=str)
                if len(text) > max_chars:
                    picked = {"note": "内容过长，已省略", "raw_prefix": text[: max(0, max_chars - 40)]}
            out.append({
                "path": str(path.relative_to(self.workspace)).replace("\\", "/"),
                "content": picked,
            })
        return out

    def _read_decisions_contents(self, *, limit: int = 4, max_chars: int = 4000) -> list[dict[str, Any]]:
        """读出产出目录下 ``decisions.json`` 的实际内容，供语义验收核对（DAIR-562 F2/F7）。"""
        out: list[dict[str, Any]] = []
        out_root = self.workspace / "output"
        if not out_root.exists():
            return out
        for path in sorted(out_root.rglob("decisions.json")):
            if len(out) >= limit:
                break
            try:
                raw = json.loads(path.read_text(encoding="utf-8-sig"))
            except Exception:
                continue
            if not isinstance(raw, dict):
                continue
            text = json.dumps(raw, ensure_ascii=False, default=str)
            content: Any = raw
            if len(text) > max_chars:
                content = _shrink_json(raw, max_chars)
            out.append(
                {
                    "path": str(path.relative_to(self.workspace)).replace("\\", "/"),
                    "content": content,
                }
            )
        return out

    # -------------------------------------------------------------- hygiene
    def hygiene_findings(self) -> dict[str, Any]:
        """交付卫生观察：过程库重做残留、过程文件、体积比。

        默认只提醒（不阻断验收），因为工作过程中出现临时文件是正常的；
        ``hygiene_mode="block"`` 时把硬指标（重复中间件/过程文件）计入失败。
        """
        empty = {"ok": True, "problems": [], "warnings": [], "detail": ""}
        if self.hygiene_mode == "off":
            return empty
        try:
            from ..runtime.hygiene import dir_inventory, hygiene_report, summarize

            remaining = self._remaining_verify_budget()
            if remaining is not None and remaining <= 0.2:
                inventory, err = dir_inventory(None, str(self.workspace / "output"))
            else:
                inv_timeout = min(60.0, max(1.0, remaining)) if remaining is not None else 60.0
                inventory, err = dir_inventory(
                    self.code_runner, str(self.workspace / "output"), timeout=inv_timeout
                )
            if inventory is None:
                return {**empty, "warnings": [f"卫生检查跳过: {err}"]}
            problems, warnings_out, detail = hygiene_report(
                inventory,
                max_duplicate_families=self.hygiene_max_duplicate_families,
                forbid_suffixes=self.hygiene_forbid_suffixes,
                ratio_limit=self.hygiene_ratio_limit,
            )
            return {
                "ok": not problems,
                "problems": problems,
                "warnings": warnings_out,
                "detail": detail,
                "summary": summarize(problems, warnings_out),
            }
        except Exception as exc:  # pragma: no cover - 卫生检查不能影响验收主流程
            logger.debug("hygiene check failed: %s", exc)
            return {**empty, "warnings": [f"卫生检查异常: {str(exc)[:120]}"]}

    # ---------------------------------------------------------------- vision
    _VISION_PROMPT = (
        "你是地图/图表质检员。请检查这张图，只输出一个 JSON 对象：\n"
        '{"text_ok": true/false, "issues": ["..."], "summary": "一句话结论"}\n'
        "判定要点：标题、图例、比例尺、坐标轴文字是否可读——**中文若显示为方框(口口口)或乱码则 text_ok=false**；"
        "另外检查：图面是否被裁切、是否大面积空白、图例是否遮挡主体、地图要素是否缺失。"
        "**该有的要素缺失同样算问题**：地图要有图名、图例、比例尺，缺哪个写哪个；"
        "统计图要有图名、坐标轴或图例、单位，不要求比例尺。"
        "**issues 只能来自上述判据**：判据之外的问题不要写进 issues，宁可留空。"
        "没有问题时 issues 为空数组、text_ok=true。"
    )

    #: 一次调用同时检查多张图时的提示词（省去每张一次网络往返）
    #:
    #: 口径必须与单张 :attr:`_VISION_PROMPT` **逐字一致**：DAIR-532 实测同一对图，
    #: 单张判 `ok=False`、批量判 `ok=True`（3/3 复现，间隔 2s、同模型）。批量结果被引擎
    #: 直接采用，比单张松就等于「图越多判得越松」。所以这里显式要求「逐张独立、判据同单张」，
    #: 并点明缺图例/比例尺也算不合格，避免模型把多图当成一次整体印象打分。
    _VISION_BATCH_PROMPT = (
        "你是地图/图表质检员。下面依次给出 {count} 张图（顺序与编号一致）。\n"
        "只输出一个 JSON 对象：\n"
        '{{"images": [{{"index": 1, "text_ok": true, "issues": [], "summary": "一句话结论"}}]}}\n'
        "判定要点：标题、图例、比例尺、坐标轴文字是否可读——**中文若显示为方框(口口口)或乱码则 text_ok=false**；"
        "另外检查：图面是否被裁切、是否大面积空白、图例是否遮挡主体、地图要素是否缺失。"
        "**缺少图例、比例尺、图名等要素同样算问题**（写进 issues）：地图要有图名、图例、比例尺，"
        "统计图要有图名、坐标轴或图例、单位，不要求比例尺。\n"
        "**issues 只能来自上述判据**：判据之外的问题不要写进 issues，宁可留空。\n"
        "判定口径与单张质检完全一致：**每张图独立判定**，某张图只要命中上述任一问题，"
        "该张就 `text_ok=false` 且 issues 非空，不得因为其它图正常、或整批看起来还行而放宽。\n"
        "images 数组必须包含全部 {count} 项，index 从 1 开始。"
    )

    def vision_check_images(self, paths: list[Path]) -> dict[int, dict[str, Any]]:
        """一次调用质检多张图，返回 ``{下标: 结论}``。

        为什么要批量：实测收尾验收对 5 张图**逐张串行**调用，一次 run 光验图
        就花了 200s+（占该 run 总耗时 82%）。一次请求带多张图，往返从 N 次降为 1 次。
        任何失败都退回“逐张检查”的结果（``{}`` = 让调用方自己回退）。
        """
        if self.vision_mode == "off" or self.llm_client is None or not paths:
            return {}
        config = getattr(self.llm_client, "config", None)
        can_see = getattr(config, "effective_vision", None)
        if can_see is None:
            can_see = bool(getattr(config, "vision", False))
        if not can_see:
            return {}
        if getattr(self.llm_client, "vision_rejected", False):
            return {}
        try:
            from ..runtime.image_input import as_data_url

            parts: list[dict[str, Any]] = [
                {
                    "type": "text",
                    "text": self._VISION_BATCH_PROMPT.format(count=len(paths)),
                }
            ]
            used = 0
            for path in paths:
                url = as_data_url(str(path))
                if not url:
                    continue
                used += 1
                parts.append({"type": "text", "text": f"第 {used} 张：{path.name}"})
                parts.append({"type": "image_url", "image_url": {"url": url}})
            if used == 0:
                return {}
            response = self.llm_client.chat(
                [
                    {"role": "system", "content": "你只输出 JSON。"},
                    {"role": "user", "content": parts},
                ],
                task_type="verify",
            )
            parsed = extract_json_object(response.content) or {}
            items = parsed.get("images") if isinstance(parsed, dict) else None
            if not isinstance(items, list):
                return {}
            out: dict[int, dict[str, Any]] = {}
            for item in items:
                if not isinstance(item, dict):
                    continue
                try:
                    index = int(item.get("index", 0)) - 1
                except Exception:
                    continue
                if 0 <= index < len(paths):
                    out[index] = self._normalize_vision(item, model=getattr(response, "model", ""))
            return out
        except Exception as exc:  # pragma: no cover - 识图失败退回逐张路径
            logger.debug("batch vision check failed: %s", exc)
            return {}

    @staticmethod
    def _normalize_vision(parsed: dict[str, Any], *, model: str = "") -> dict[str, Any]:
        """把识图结论归一成统一结构。"""
        text_ok = bool(parsed.get("text_ok", True))
        issues = [str(item) for item in (parsed.get("issues") or [])][:5]
        return {
            "ok": text_ok and not issues,
            "text_ok": text_ok,
            "issues": issues,
            "summary": str(parsed.get("summary", ""))[:200],
            "model": model,
        }

    def _vision_verdicts(self, records: list[dict[str, Any]]) -> None:
        """给每条图片产物填上 ``record["vision"]``（批量 + 缓存）。

        - **批量**：多张图一次调用看完（实测逐张串行时 5 张图要 200s+）；
        - **缓存**：以 ``(路径, mtime)`` 为键。同一批产物在一个 run 里会被验两次
          （``verify_outputs`` 与 ``finish``），第二次直接命中缓存；图片改了
          mtime 就自动失效。

        """
        if not records:
            return
        keys = [(str(r.get("path", "")), _mtime_key(Path(str(r.get("path", ""))))) for r in records]
        missing = [i for i, key in enumerate(keys) if key not in self._vision_cache]
        if missing:
            paths = [Path(keys[i][0]) for i in missing]
            verdicts = self.vision_check_images(paths) if len(paths) > 1 else {}
            if not verdicts and len(paths) == 1:
                verdicts = {0: self.vision_check_image(paths[0])}
            # 批量只回了部分下标 → 剩下的逐张补（否则那张图永远没有 vision 结论，
            # 等于「没验过」按通过处理，是 fail-open）。批量整体失败时也走这条路。
            for index in range(len(paths)):
                if index in verdicts:
                    continue
                verdicts[index] = self.vision_check_image(Path(keys[missing[index]][0]))
            for index, verdict in verdicts.items():
                if 0 <= index < len(missing):
                    self._vision_cache[keys[missing[index]]] = verdict
        for record, key in zip(records, keys):
            verdict = self._vision_cache.get(key)
            if verdict is not None:
                record["vision"] = verdict

    def vision_check_image(self, path: Path) -> dict[str, Any]:
        """用识图模型核对一张产出的图（中文可读性、图面完整性）。

        跳过条件：开关关闭、无 LLM、模型不支持识图、图片读不出来。
        任何异常都不影响验收主流程。
        """
        if self.vision_mode == "off" or self.llm_client is None:
            return {"ok": True, "skipped": True}
        config = getattr(self.llm_client, "config", None)
        can_see = getattr(config, "effective_vision", None)
        if can_see is None:
            can_see = bool(getattr(config, "vision", False))
        if not can_see:
            return {"ok": True, "skipped": True, "reason": "模型未开启识图"}
        try:
            from ..runtime.image_input import as_data_url

            url = as_data_url(str(path))
            if not url:
                return {"ok": True, "skipped": True, "reason": "图片无法读取"}
            response = self.llm_client.chat(
                [
                    {"role": "system", "content": "你只输出 JSON。"},
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": self._VISION_PROMPT},
                            {"type": "image_url", "image_url": {"url": url}},
                        ],
                    },
                ],
                task_type="verify",
            )
            parsed = extract_json_object(response.content) or {}
        except Exception as exc:  # pragma: no cover - 识图失败不影响验收
            logger.debug("vision check failed: %s", exc)
            return {"ok": True, "skipped": True, "reason": f"识图调用失败: {str(exc)[:120]}"}
        return self._normalize_vision(parsed, model=getattr(response, "model", ""))

    def review_cartography_10d(
        self,
        image_path: str | Path,
        *,
        spec: dict[str, Any] | None = None,
        spec_path: str | Path | None = None,
        table_summary: dict[str, Any] | None = None,
        peer_specs: list[dict[str, Any]] | None = None,
        data_categories: list[Any] | None = None,
        compliance_level: str = "public",
        run_vlm: bool = True,
    ) -> dict[str, Any]:
        """模块 D 统一制图验收入口：H1–H14 确定性硬门禁 + 10 维去标识 VLM 盲评（DAIR-565 §3 / DAIR-580）。

        判定权完全归属 :func:`gis_cli.cartography.gate.evaluate_gate`：
        - VLM 不携带 ``response_format``；
        - ``total`` 严格由校验器按权重重算（不采信模型自报）；
        - 幂等缓存按图像与 Prompt 的 SHA-256 键控（重绘自动失效）。
        """
        from ..cartography import gate as carto_gate
        from ..cartography import visual_critic

        img = Path(image_path)
        sp_path = Path(spec_path) if spec_path else img.with_suffix(".spec.json")
        loaded_spec = dict(spec) if isinstance(spec, dict) else {}
        if not loaded_spec and sp_path.is_file():
            try:
                raw = json.loads(sp_path.read_text(encoding="utf-8"))
                if isinstance(raw, dict):
                    loaded_spec = raw
            except Exception as exc:
                logger.debug("读取 .spec.json 失败: %s", exc)

        hard_res = carto_gate.evaluate_hard_checks(
            loaded_spec,
            image_path=str(img),
            spec_path=str(sp_path) if sp_path.is_file() else "",
            peer_specs=peer_specs,
            table_summary=table_summary,
            data_categories=data_categories,
        )
        vlm_res: dict[str, Any] | None = None
        if run_vlm and self.vision_mode != "off" and self.llm_client is not None and img.is_file():
            facts = carto_gate.build_vlm_facts(
                hard_res,
                loaded_spec,
                table_summary=table_summary,
                task_label=f"系列 {loaded_spec.get('series_id')}" if loaded_spec.get("series_id") else "单幅专题图",
            )
            vlm_res = visual_critic.review_map_10d(
                img,
                facts=facts,
                llm_client=self.llm_client,
                compliance_level=compliance_level,
                cache=self._carto_vlm_cache,
            )

        return carto_gate.evaluate_gate(
            loaded_spec,
            image_path=str(img),
            spec_path=str(sp_path) if sp_path.is_file() else "",
            vlm_review=vlm_res,
            peer_specs=peer_specs,
            table_summary=table_summary,
            data_categories=data_categories,
        )

    def _carto_gate_checks(self, image_records: list[dict[str, Any]]) -> tuple[list[str], list[str]]:
        """对附带 ``.spec.json`` 的地图图像执行模块 D 确定性硬门禁（及可选 10 维 VLM 盲评）。"""
        if self.carto_gate_mode == "off" or not image_records:
            return [], []

        spec_by_img: dict[str, tuple[Path, dict[str, Any]]] = {}
        series_groups: dict[str, list[tuple[str, dict[str, Any]]]] = {}
        for record in image_records:
            img_path = Path(str(record.get("path") or ""))
            sp_path = img_path.with_suffix(".spec.json")
            if not sp_path.is_file():
                continue
            try:
                raw = json.loads(sp_path.read_text(encoding="utf-8"))
            except Exception:
                continue
            if not isinstance(raw, dict):
                continue
            key = str(img_path)
            spec_by_img[key] = (sp_path, raw)
            sid = str(raw.get("series_id") or (raw.get("renderer") or {}).get("series_id") or "").strip()
            if sid:
                series_groups.setdefault(sid, []).append((key, raw))

        blocking_msgs: list[str] = []
        warning_msgs: list[str] = []
        for record in image_records:
            key = str(record.get("path") or "")
            if key not in spec_by_img:
                continue
            sp_path, spec_dict = spec_by_img[key]
            sid = str(spec_dict.get("series_id") or (spec_dict.get("renderer") or {}).get("series_id") or "").strip()
            peers = [s for k, s in series_groups.get(sid, []) if k != key] if sid else None
            try:
                gate_res = self.review_cartography_10d(
                    key,
                    spec=spec_dict,
                    spec_path=sp_path,
                    peer_specs=peers or None,
                    run_vlm=self.carto_critic_enabled,
                )
            except Exception as exc:  # pragma: no cover
                logger.debug("carto gate check failed: %s", exc)
                continue
            record["carto_gate"] = gate_res
            if not gate_res.get("passed"):
                name = Path(key).name
                failed_ids = ",".join(gate_res.get("failed_ids") or [])
                msg = f"制图硬门禁（{name}）: 未通过 [{failed_ids}]"
                if self.carto_gate_mode == "block":
                    blocking_msgs.append(msg)
                else:
                    warning_msgs.append(msg)
        return blocking_msgs, warning_msgs

    # ----------------------------------------------------------------- verify
    def compliance_check(self, artifacts: list[str]) -> dict[str, Any]:
        """汇总本次产物的合规自检（``create_map`` 写的 ``.compliance.json`` 边车）。

        只读文件 + 跑规则（毫秒级），不碰 arcpy、不调模型。没有边车的产物
        （配方出图、旧版本出图）不计入，也不扣分 —— 没记录不等于有问题，
        但会在 ``checked`` 里如实写 0，不冒充“查过了」。
        """
        from ..compliance import NOTICE
        from ..compliance.store import aggregate, collect_reports

        try:
            entries = collect_reports(artifacts)
            return aggregate(entries)
        except Exception as exc:  # pragma: no cover - 汇总异常不许把验收带崩
            logger.debug("合规汇总失败: %s", exc)
            return {
                "level": "none",
                "blocked": False,
                "checked": 0,
                "images": [],
                "counts": {"block": 0, "warn": 0, "info": 0},
                "findings": [],
                "problems": [],
                "summary": f"合规闸门：汇总失败（{str(exc)[:80]}）",
                "notice": NOTICE,
            }

    def verify(self, state: Any) -> dict[str, Any]:
        """Full verification of the current state."""
        _verify_started = time.monotonic()
        prev_active = self._active_verify_started
        self._active_verify_started = _verify_started
        self._verify_calls += 1
        try:
            return self._verify_impl(state)
        finally:
            self._active_verify_started = prev_active
            self._verify_elapsed_seconds += max(0.0, time.monotonic() - _verify_started)

    @staticmethod
    def _dedupe_paths(paths: list[str]) -> list[str]:
        """按解析后的小写路径去重，防止相对/绝对写法重复导致 structural_check 缓存 miss。"""
        out: list[str] = []
        seen: set[str] = set()
        for raw in paths:
            text = str(raw or "").strip()
            if not text:
                continue
            try:
                key = str(Path(text).resolve()).lower().replace("\\", "/")
            except OSError:
                key = text.lower().replace("\\", "/")
            if key in seen:
                continue
            seen.add(key)
            out.append(text)
        return out

    def _filter_non_deliverable_structural(self, paths: list[str]) -> list[str]:
        """当已有正式交付物时，剔除 _work/ 等过程件及与 .shp 同名的伴生 .dbf（避免无谓 ArcPy 扫描）。"""
        from .tools import _is_temp_output_segment

        out_root = (self.workspace / "output").resolve()
        shp_stems: set[tuple[str, str]] = set()
        for p in paths:
            target = Path(p)
            if target.suffix.lower() == ".shp":
                try:
                    shp_stems.add((str(target.parent.resolve()).lower(), target.stem.lower()))
                except OSError:
                    shp_stems.add((str(target.parent).lower(), target.stem.lower()))

        formal: list[str] = []
        for p in paths:
            target = Path(p)
            try:
                resolved = target.resolve()
            except OSError:
                resolved = target
            # 跳过伴生 .dbf
            if target.suffix.lower() == ".dbf":
                parent_key = str(resolved.parent).lower()
                if (parent_key, target.stem.lower()) in shp_stems or resolved.with_suffix(".shp").is_file():
                    continue
            # 跳过 output/ 下的 _work/ 等临时子目录/过程件
            try:
                rel = resolved.relative_to(out_root)
                if any(_is_temp_output_segment(part) for part in rel.parts):
                    continue
            except ValueError:
                pass
            formal.append(p)
        return formal or paths

    def _verify_impl(self, state: Any) -> dict[str, Any]:
        # 已删除的产物（如误建后又清理的目录）要从产物清单里剔除，
        # 否则验收会一直报错，把 agent 逼去追根本不存在的文件。
        def _resolve_ws(raw_path: str) -> str:
            p = Path(raw_path)
            return raw_path if p.is_absolute() else str(self.workspace / p)

        artifacts = self._dedupe_paths(
            [
                _resolve_ws(str(path))
                for path in (getattr(state, "artifacts", []) or [])
                if str(path).strip() and _artifact_exists(_resolve_ws(str(path)))
            ]
        )
        if state is not None and hasattr(state, "artifacts"):
            state.artifacts = artifacts
        since = self._run_started_at(state)
        if not artifacts:
            # Outputs exist on disk but were never registered (e.g. code did
            # not set_result the paths) — discover them instead of failing.
            artifacts = self._discover_outputs(since=since)
            if artifacts and state is not None:
                for path in artifacts:
                    state.add_artifact(path)
        else:
            # 登记过一部分也要补：CSV/报告这类由普通 Python IO 写出的文件
            # 不会被工具提产物，漏了就让验收永远看不到（见 _merge_discovered）。
            artifacts = self._merge_discovered(artifacts, self._discover_outputs(since=since))
        problems: list[str] = []
        out_root = str((self.workspace / "output").resolve()).lower()
        ws_root = str(self.workspace.resolve()).lower()
        # workspace 之外的路径根本不是本次产出（ArcGIS 自带模板 aprx、用户 Documents 下的
        # 工程），是模型把工具回参当产物登记进来的。这种直接剔除，不要当成 blocked 问题——
        # 否则验收每次都不通过，agent 会空转到轮次上限（14 届 4a-1 实测：断言 7/7 全过
        # 却 status=max_turns）。真正该报的只是“在 workspace 内、但不在 output/ 下”。
        inside: list[str] = []
        for path in artifacts:
            resolved = str(Path(path).resolve()).lower()
            if not resolved.startswith(ws_root):
                continue
            inside.append(path)
            if not resolved.startswith(out_root):
                problems.append(f"产出不在 output 目录内: {path}")
        inside = self._dedupe_paths(inside)
        if state is not None and hasattr(state, "artifacts"):
            state.artifacts = inside
        artifacts = self._filter_non_deliverable_structural(inside)
        if not artifacts:
            problems.append("没有任何产出文件")
        # 结构体检要在剔除外部路径**之后**做，否则会去读 Blank.aprx 之类的无关文件。
        _t_struct = time.monotonic()
        structural = self.structural_check(artifacts)
        struct_s = round(max(0.0, time.monotonic() - _t_struct), 3)
        # 内核（有 arcpy）才判得准 GDB 内的要素类/栅格是否存在。模型中途建的
        # 中间产物（tmp_train / idw_p1 之类）删掉后仍留在 artifacts 里，若在此
        # 报“产出不存在”，验收就永远不过 —— 14 届任务二a 实测：模型被逼着重建
        # 已删的中间件，空转到 60 轮上限后改去建 result_data_v2.gdb。
        # 正确做法：以内核结论为准静默剔除，缺的交付物交给语义验收去点名。
        alive: list[str] = []
        for record in structural:
            if record.get("exists"):
                alive.append(str(record.get("path", "")))
        if state is not None and hasattr(state, "artifacts"):
            state.artifacts = alive
        if artifacts and not alive:
            # 登记过的产出全都不在了：这不是“中间件被清理”，是真的什么都没交。
            problems.append("没有任何产出文件（登记的产出均已不存在）")
        for record in structural:
            if not record.get("exists"):
                continue
            if record.get("feature_count") == 0:
                problems.append(f"产出为空（0 要素）: {record.get('path')}")
            if isinstance(record.get("image"), dict) and not record["image"].get("ok"):
                problems.append(
                    f"图片可能为空白: {record.get('path')} ({record['image'].get('reason')})"
                )

        _t_sem = time.monotonic()
        semantic = self.semantic_check(state, structural)
        sem_s = round(max(0.0, time.monotonic() - _t_sem), 3)
        _t_hyg = time.monotonic()
        hygiene = self.hygiene_findings()
        hyg_s = round(max(0.0, time.monotonic() - _t_hyg), 3)
        if hygiene.get("problems") and self.hygiene_mode == "block":
            problems.extend(f"交付卫生: {item}" for item in hygiene["problems"])

        # 合规闸门（P1-2）：只汇总 create_map 自己写的自检结论；阻断级否决交付。
        compliance = self.compliance_check(artifacts)
        blocked_findings = [
            item for item in (compliance.get("findings") or []) if item.get("level") == "block"
        ]

        # 确定性空间物理与守恒硬门禁（DAIR-564 §3.1，默认开启，<2s，0 LLM token）
        # + 兼容 DAIR-562 F5 的 conservation_checks 输出结构。
        _t_cons = time.monotonic()
        conservation_checks: list[dict[str, Any]] = []
        conservation_failed: list[dict[str, Any]] = []
        invariant_audit_dict: dict[str, Any] | None = None
        invariant_blocking: list[dict[str, Any]] = []
        invariant_advisory: list[str] = []
        gis_contract_block = False
        try:
            from .cheap_facts import run_workspace_conservation_checks

            conservation_checks = run_workspace_conservation_checks(self.workspace)
            conservation_failed = [item for item in conservation_checks if not item.get("ok")]
        except Exception as exc:  # pragma: no cover - 检查异常不应拖垮验收
            logger.debug("workspace conservation checks failed: %s", exc)

        if self.invariant_gate_enabled:
            try:
                from ..review.invariants import run_invariant_audit

                prov_snap = (
                    getattr(self.provenance_tracker, "snapshot", None)
                    if self.provenance_tracker is not None
                    else None
                )
                prov_len = len(getattr(prov_snap, "events", ()) or ()) if prov_snap is not None else 0
                inv_key = (self._structural_key(artifacts), prov_len, bool(self.provenance_autofill_missing))
                cached_inv = self._invariant_cache.get(inv_key)
                if cached_inv is not None:
                    invariant_audit_dict = dict(cached_inv)
                else:
                    remaining_inv = self._remaining_verify_budget()
                    use_fast_sub = remaining_inv is None or remaining_inv >= 3.0
                    topo_cap = min(1.5, max(0.2, remaining_inv * 0.4)) if remaining_inv is not None else 2.0
                    inv_report = run_invariant_audit(
                        self.workspace,
                        provenance=prov_snap,
                        provenance_mode="autofill_missing" if self.provenance_autofill_missing else "verify",
                        max_topo_seconds=topo_cap,
                        allow_fast_python=use_fast_sub,
                        seal_evidence=True,
                    )
                    invariant_audit_dict = inv_report.to_dict()
                    self._invariant_cache[inv_key] = dict(invariant_audit_dict)
                    # 若封存 _harness_evidence 刷新了 decisions.json，同步更新 structural 缓存键，避免下一次 verify 误 miss
                    post_struct_key = self._structural_key(artifacts)
                    if post_struct_key not in self._structural_cache:
                        self._structural_cache[post_struct_key] = [dict(record) for record in structural]
                        self._invariant_cache[(post_struct_key, prov_len, bool(self.provenance_autofill_missing))] = dict(
                            invariant_audit_dict
                        )
                gis_contract_block = bool(invariant_audit_dict.get("gis_contract_block"))
                for finding in invariant_audit_dict.get("blocking_failures") or []:
                    invariant_blocking.append(finding)
                    msg = f"{finding.get('code')}: {finding.get('message')}"
                    if msg not in problems:
                        problems.append(msg)
                for warn in invariant_audit_dict.get("advisory_warnings") or []:
                    invariant_advisory.append(f"{warn.get('code')}: {warn.get('message')}")
            except Exception as exc:  # pragma: no cover - 检查异常不应拖垮验收
                logger.debug("invariant audit failed: %s", exc)

        # 仅在 invariant_gate 未覆盖到某条 conservation_failed 时补入 problems（防重复展示）
        existing_problem_text = " ".join(problems)
        for item in conservation_failed:
            msg = f"{item.get('type')}: {item.get('detail')}"
            if msg not in existing_problem_text:
                problems.append(msg)
        if conservation_failed:
            gis_contract_block = True
        cons_s = round(max(0.0, time.monotonic() - _t_cons), 3)

        # 图面识图质检：中文是否可读、图例/图名是否齐全（模型支持识图时）
        _t_vis = time.monotonic()
        vision_warnings: list[str] = []
        image_records = [r for r in structural if isinstance(r.get("image"), dict)]
        carto_blocks, carto_warns = self._carto_gate_checks(image_records)
        if carto_blocks:
            problems.extend(carto_blocks)
        if carto_warns:
            vision_warnings.extend(carto_warns)
        self._vision_verdicts(image_records)
        vis_s = round(max(0.0, time.monotonic() - _t_vis), 3)
        for record in image_records:
            verdict = record.get("vision")
            if not isinstance(verdict, dict):
                continue
            if verdict.get("skipped"):
                # 识图链路故障 ≠ 交付缺陷：不进 problems（网关抖一下不该整批判红），
                # 但必须留痕——block 下静默放行等于「看见了才拦」这句承诺不成立。
                reason = str(verdict.get("reason", ""))
                if (
                    reason.startswith("识图调用失败")
                    or reason.startswith("模型未开启识图")
                    or reason.startswith("图片无法读取")
                ):
                    name = Path(str(record.get("path", ""))).name
                    vision_warnings.append(f"图面质检跳过（{name}）: {reason}")
                continue
            if not verdict.get("ok"):
                name = Path(str(record.get("path", ""))).name
                detail = verdict.get("summary") or "；".join(verdict.get("issues") or [])
                message = f"图面质检（{name}）: {detail or '模型判定图面有问题'}"
                if self.vision_mode == "block":
                    problems.append(message)
                else:
                    vision_warnings.append(message)

        missing = [str(m) for m in (semantic.get("missing") or [])]
        failed_reqs = [
            item
            for item in (semantic.get("per_requirement") or [])
            if str(item.get("status", "")).upper() == "FAIL"
        ]
        semantic_status = str(semantic.get("status") or "")
        if not semantic_status:
            if semantic.get("unavailable"):
                semantic_status = "unavailable"
            elif semantic.get("skipped"):
                semantic_status = "skipped"
            elif semantic.get("pass") is True:
                semantic_status = "passed"
            elif semantic.get("pass") is False:
                semantic_status = "failed"
            else:
                semantic_status = "skipped"
        semantic_failed = (semantic.get("pass") is False) or (semantic_status == "failed")
        semantic_verified = (semantic_status == "passed") and (semantic.get("pass") is True)
        semantic_unavailable = (semantic_status == "unavailable") or bool(semantic.get("unavailable"))
        passed = (
            not semantic_failed
            and not problems
            and not missing
            and not failed_reqs
            and not blocked_findings
        )
        verification_level = (
            "full"
            if (passed and semantic_verified)
            else ("deterministic_only" if passed else "failed")
        )

        summary_bits = []
        if problems:
            summary_bits.append("结构检查问题: " + "；".join(problems[:5]))
        if missing:
            summary_bits.append("缺失: " + "；".join(missing[:5]))
        if failed_reqs:
            summary_bits.append("未满足需求: " + "；".join(str(r.get("id")) for r in failed_reqs[:5]))
        if hygiene.get("summary"):
            prefix = "卫生问题: " if self.hygiene_mode == "block" else "卫生提醒: "
            summary_bits.append(prefix + str(hygiene["summary"])[:240])
        if vision_warnings:
            summary_bits.append("图面提醒: " + "；".join(vision_warnings[:2])[:240])
        if invariant_advisory:
            summary_bits.append("物理提醒: " + "；".join(invariant_advisory[:2])[:240])
        if compliance.get("checked") and (compliance.get("findings") or compliance.get("problems")):
            # 阻断项放最前面：它是这次验收最硬的理由；提示级放最后，不扰民
            if blocked_findings:
                summary_bits.insert(0, str(compliance.get("summary", ""))[:300])
            else:
                summary_bits.append(str(compliance.get("summary", ""))[:300])
        if passed:
            if semantic_unavailable:
                sem_reason = str(semantic.get("error") or semantic.get("note") or semantic_status)[:140]
                sem_label = "不可用" if semantic_status == "unavailable" else "已跳过"
                tail = f" | {' | '.join(summary_bits)}" if summary_bits else ""
                summary = (
                    f"确定性检查通过，但语义验收{sem_label}"
                    f"（{semantic_status}: {sem_reason}，未计入完整验收通过{tail}）"
                )
            else:
                # 通过也要把提醒带上（合规警告/卫生提醒/图面提醒）：只报"验收通过"
                # 等于把非阻断问题吞掉，用户看不到“图能交付但缺什么”。
                summary = "验收通过" + (f"（{' | '.join(summary_bits)}）" if summary_bits else "")
        else:
            summary = "验收未通过：" + " | ".join(summary_bits)

        base_hint = str(semantic.get("repair_hint", "") or "")
        compliance_hint = " ".join(str(item.get("advice") or "") for item in blocked_findings[:2]).strip()
        if blocked_findings:
            repair_hint = (compliance_hint + (" " + base_hint if base_hint else "")).strip() or (
                "按合规阻断项补齐审图号或未送审水印后再交付"
            )
        else:
            repair_hint = base_hint or ("；".join(problems[:5]) if problems else "")

        return {
            "pass": passed,
            "summary": summary,
            "structural": structural,
            "semantic": semantic,
            "semantic_status": semantic_status,
            "semantic_verified": semantic_verified,
            "semantic_unavailable": semantic_unavailable,
            "verification_level": verification_level,
            "hygiene": hygiene,
            "compliance": compliance,
            "conservation_checks": conservation_checks,
            "invariant_audit": invariant_audit_dict,
            #: GIS 合约类硬阻断（DAIR-564 §3.1）：5 类物理/守恒/溯源违规永久禁止走同理由重复降级放行。
            "gis_contract_block": bool(gis_contract_block),
            #: 合规阻断或确定性守恒/量纲/GIS合约失败不许“同一理由重复拒三次就降级放行”（见 loop._handle_finish）。
            "hard_block": bool(blocked_findings or conservation_failed or gis_contract_block),
            "missing": missing,
            "problems": problems,
            "repair_hint": repair_hint,
            "unverifiable": list(semantic.get("unverifiable") or []),
            "verify_elapsed_seconds": round(self._current_verify_elapsed(), 3),
            "verify_breakdown": {
                "structural_s": struct_s,
                "semantic_s": sem_s,
                "hygiene_s": hyg_s,
                "conservation_s": cons_s,
                "vision_s": vis_s,
            },
        }
