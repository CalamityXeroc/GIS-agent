# -*- coding: utf-8 -*-
"""Extract structured requirements from a task goal and/or documents.

This turns "普通人给的一份任务书" into a checkable requirement list the
verifier can grade against — the missing piece between natural language and
acceptance criteria.
"""

from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Any

from ..engine.tool_codec import extract_json_object
from ..review.assertions import ASSERTIONS, assertion_catalog
from . import Requirement

logger = logging.getLogger(__name__)

#: check 的 ``path`` 只允许落在产出的根目录下（相对 workspace）。
_OUTPUT_ROOT = "output"


def _normalize_check_path(raw: Any) -> str | None:
    """把 check 的 ``path`` 归一化成 ``output/...`` 相对路径；不合格返回 None。

    不合格 = 空 / 绝对路径 / 盘符 / 首段不是 ``output`` / 含 ``..``。
    """
    text = str(raw or "").strip().replace("\\", "/")
    while text.startswith("./"):
        text = text[2:]
    if not text or text.startswith("/") or ":" in text.split("/")[0]:
        return None
    parts = [part for part in text.split("/") if part]
    if not parts or parts[0] != _OUTPUT_ROOT or ".." in parts:
        return None
    return "/".join(parts)


def _empty_check_stats() -> dict[str, int]:
    """checks 过滤计数（kept / 各类丢弃）；调用方汇总后写 ``last_check_stats``。"""
    return {
        "kept": 0,
        "dropped_unknown_type": 0,
        "dropped_no_path": 0,
        "dropped_path": 0,
        "dropped_malformed": 0,
    }


def normalize_checks(raw_checks: Any, req_id: str = "") -> tuple[list[dict[str, Any]], dict[str, int]]:
    """过滤模型给出的 checks，返回 ``(kept, stats)``。

    丢弃规则（全部计数，不许静默带进 state）：
    - 不是对象 → ``dropped_malformed``；
    - ``type`` 不在 :data:`gis_cli.review.assertions.ASSERTIONS` → ``dropped_unknown_type``
      （模型编的断言名不能进 state，否则复核/step 断言只会报“未知断言类型”）；
    - 缺 ``path`` → ``dropped_no_path``（没绑产物的检查在 step 级永远命中不了）；
    - ``path`` 有但不在 ``output/`` 下 → ``dropped_path``。
    """
    stats = _empty_check_stats()
    kept: list[dict[str, Any]] = []
    if not isinstance(raw_checks, (list, tuple)):
        return kept, stats
    for raw in raw_checks:
        if not isinstance(raw, dict):
            stats["dropped_malformed"] += 1
            logger.warning("requirement %s: 丢弃非对象的 check: %r", req_id, raw)
            continue
        name = str(raw.get("type", "") or "").strip()
        if name not in ASSERTIONS:
            stats["dropped_unknown_type"] += 1
            logger.warning("requirement %s: 丢弃未知断言类型 %r", req_id, name)
            continue
        if not str(raw.get("path", "") or "").strip():
            stats["dropped_no_path"] += 1
            logger.warning("requirement %s: 丢弃没给 path 的 check: %r", req_id, name)
            continue
        path = _normalize_check_path(raw.get("path"))
        if path is None:
            stats["dropped_path"] += 1
            logger.warning("requirement %s: 丢弃 path 不在 output/ 下的 check: %r", req_id, raw.get("path"))
            continue
        spec = dict(raw)
        spec["type"] = name
        spec["path"] = path
        kept.append(spec)
        stats["kept"] += 1
    return kept, stats


def read_document_text(path: str | Path, max_chars: int = 24000) -> str:
    """Extract plain text from docx/pdf/txt (shared by tool + extractor)."""
    target = Path(path)
    suffix = target.suffix.lower()
    if suffix == ".docx":
        import docx  # type: ignore

        doc = docx.Document(str(target))
        parts = [p.text for p in doc.paragraphs if p.text.strip()]
        for table in doc.tables:
            for row in table.rows:
                parts.append(" | ".join(c.text.strip() for c in row.cells))
        text = "\n".join(parts)
    elif suffix == ".pdf":
        from pypdf import PdfReader  # type: ignore

        reader = PdfReader(str(target))
        text = "\n".join((page.extract_text() or "") for page in reader.pages)
    else:
        text = target.read_text(encoding="utf-8", errors="replace")
    return text[:max_chars]


#: 匹配明确 EPSG / WKID / SRID 代码（例如 EPSG:4326、WKID=4547）。
_EPSG_CODE_RE = re.compile(r"(?i)\b(?:EPSG|WKID|SRID)\s*[:=：]?\s*(\d{3,6})\b")
#: 坐标系上下文中裸写的 4~5 位 EPSG 编号（例如「坐标系 4326」）。
_CRS_NUM_RE = re.compile(r"(?i)(?:坐标系|投影|CRS|SRS)\s*[:=：为是]?\s*(\d{4,5})\b")
#: 文件名/路径常量（含扩展名，可选 .gdb/member）。
_FILENAME_RE = re.compile(
    r"(?<![A-Za-z0-9_])([A-Za-z0-9_./\\-]+\.(?:shp|gdb|tif|tiff|img|csv|dbf|json|geojson|gpkg|xlsx|xls|aprx|png|jpg|jpeg|pdf|docx|pptx|md|txt)(?:/[A-Za-z0-9_\u4e00-\u9fff-]+)?)",
    re.IGNORECASE,
)
#: 显式字段名（snake_case，排除断言名/通用词）。
_SNAKE_IDENT_RE = re.compile(r"\b([a-z][a-z0-9]*(?:_[a-z0-9]+)+)\b")
#: 反引号包裹的字段/标识。
_BACKTICK_FIELD_RE = re.compile(r"`([A-Za-z_][A-Za-z0-9_]*)`")
#: 「字段 X」/「列 X」语境里的字段名。
_FIELD_CONTEXT_RE = re.compile(r"(?:字段|属性列|列)\s*[:：]?\s*([A-Za-z][A-Za-z0-9_]{1,40})\b")
#: 文本中的具象数值（排除 r1/r7 需求编号、百分比容差、科学计数容差）。
_NUMBER_TOKEN_RE = re.compile(r"(?<![A-Za-z0-9_.])(\d+(?:\.\d+)?)\b")
#: 带 km/千米 单位的数量（用于把「5 km」推导为 grounded 的「5000」米）。
_KM_VALUE_RE = re.compile(r"(?<![A-Za-z0-9_.])(\d+(?:\.\d+)?)\s*(?:km|千米|公里)\b", re.IGNORECASE)

_IGNORED_IDENTIFIERS = frozenset(
    {
        "count_matches",
        "sum_equals",
        "matches_source",
        "partition_matches_source",
        "area_partition",
        "geometry_valid",
        "no_overlap",
        "within_extent",
        "count_change",
        "relation_count",
        "crs_units",
        "area_unit",
        "distance_unit",
        "value_range",
        "raster_cell_area",
        "unit_feasibility",
        "vector_exists",
        "raster_exists",
        "crs_wkid",
        "feature_count_equal",
        "fields_present",
        "count_equal",
        "feature_count",
        "source_path",
        "result_path",
        "extent_path",
        "total_path",
        "rel_tol",
        "abs_tol",
        "max_invalid",
        "max_ratio",
        "max_value",
        "min_value",
        "execute_code",
        "run_recipe",
        "verify_outputs",
        "catalog_query",
        "update_tasklist",
        "step_verdict",
        "non_null",
        "not_null",
        "utf_8",
    }
)

_BENIGN_NUMBERS = frozenset({"0", "1", "2", "3", "4", "5", "10", "100"})


def _grounded_number_set(source_text: str) -> set[str]:
    """题面原文中明确出现（或由题面单位直接换算得到）的数值集合。"""
    nums: set[str] = set()
    for match in _NUMBER_TOKEN_RE.finditer(source_text or ""):
        token = match.group(1)
        nums.add(token)
        try:
            val = float(token)
            if val.is_integer():
                nums.add(str(int(val)))
        except ValueError:
            pass
    # 题面写了「5 km」时，「5000」（米）属于等价换算，不应误伤为未 grounding。
    for match in _KM_VALUE_RE.finditer(source_text or ""):
        try:
            meters = float(match.group(1)) * 1000.0
            if meters.is_integer():
                nums.add(str(int(meters)))
            nums.add(f"{meters:g}")
        except ValueError:
            pass
    lowered = (source_text or "").lower()
    if "公顷" in lowered or re.search(r"\bha\b", lowered) or "_ha" in lowered:
        nums.add("10000")
    if "平方千米" in lowered or "平方公里" in lowered or "km2" in lowered or "km²" in lowered or "_km2" in lowered:
        nums.add("1000000")
    if "亩" in lowered or re.search(r"\bmu\b", lowered):
        nums.update({"666.667", "666.67", "666.6667", "666.6666667", "15"})
    return nums


def _is_epsg_grounded(code: str, source_text: str) -> bool:
    return bool(re.search(rf"(?<!\d){re.escape(code)}(?!\d)", source_text or ""))


def _is_filename_grounded(raw_path: str, source_text: str) -> bool:
    norm = raw_path.replace("\\", "/").strip("/")
    low_src = (source_text or "").lower().replace("\\", "/")
    if norm.lower() in low_src:
        return True
    base = norm.rsplit("/", 1)[-1].lower()
    if base and base in low_src:
        return True
    if ".gdb/" in norm.lower():
        container, member = norm.split(".gdb/", 1)
        container_name = (container.rsplit("/", 1)[-1] + ".gdb").lower()
        if container_name in low_src or member.lower() in low_src:
            return True
    return False


def _is_identifier_grounded(ident: str, source_text: str) -> bool:
    if not ident or ident.lower() in _IGNORED_IDENTIFIERS:
        return True
    pattern = rf"(?<![A-Za-z0-9_]){re.escape(ident)}(?![A-Za-z0-9_])"
    return bool(re.search(pattern, source_text or "", re.IGNORECASE))


def _is_number_grounded(token: str, grounded_nums: set[str]) -> bool:
    if token in _BENIGN_NUMBERS or token in grounded_nums:
        return True
    try:
        val = float(token)
        if val.is_integer() and str(int(val)) in grounded_nums:
            return True
    except ValueError:
        return True
    return False


def _scrub_epsg_from_text(text: str, ungrounded_codes: set[str]) -> str:
    """把文本中未在题面出现的 EPSG/WKID 代码剥离，避免把 .prj 声明伪造成硬需求。"""
    if not text or not ungrounded_codes:
        return text
    out = text
    for code in sorted(ungrounded_codes, key=len, reverse=True):
        # 剥掉「（EPSG:4326）」/「EPSG:4326」/「WKID=4326」等形态
        out = re.sub(
            rf"(?i)[（(]\s*(?:EPSG|WKID|SRID)\s*[:=：]?\s*{re.escape(code)}\s*[)）]",
            "",
            out,
        )
        out = re.sub(
            rf"(?i)\b(?:EPSG|WKID|SRID)\s*[:=：]?\s*{re.escape(code)}\b",
            "",
            out,
        )
        out = re.sub(
            rf"(?i)((?:坐标系|投影|CRS|SRS)\s*[:=：为是]?\s*){re.escape(code)}\b",
            r"\1",
            out,
        )
    # 清理剥离后残留的空括号、多余空格与重复标点
    out = re.sub(r"[（(]\s*[)）]", "", out)
    out = re.sub(r"\s{2,}", " ", out)
    out = re.sub(r"\s+([，。；,;：:])", r"\1", out)
    return out.strip()


def _extract_epsg_codes(text: str) -> set[str]:
    codes = {m.group(1) for m in _EPSG_CODE_RE.finditer(text or "")}
    codes |= {m.group(1) for m in _CRS_NUM_RE.finditer(text or "")}
    return codes


def ground_requirement(
    req: Requirement,
    source_text: str,
    *,
    catalog_digest: str = "",
) -> Requirement:
    """对单条提取出的需求做原文 grounding 校验（DAIR-562 F1）。

    规则：
    1. 任何具体常量（EPSG/WKID、文件名、字段名、数值）必须在题面/任务书原文
       ``source_text`` 中有依据（严禁仅来自 ``catalog_digest``）；
    2. 无法 grounding 的 EPSG/WKID 立即从 ``text`` / ``acceptance`` / ``checks`` 剥离；
    3. 只要存在任一无法 grounding 的常量，即记录进 ``unverifiable_constants``、
       将需求降级为 ``status = "unverifiable"``，并把涉及未 grounding 常量的 check
       标记 ``unverifiable = True``（不得参与后续否决判决）。
    """
    combined = f"{req.text}\n{req.acceptance}"
    grounded_nums = _grounded_number_set(source_text)
    ungrounded: list[str] = []
    ungrounded_epsg: set[str] = set()

    def _add(label: str) -> None:
        if label and label not in ungrounded:
            ungrounded.append(label)

    # 1) EPSG / WKID 码（文本 + acceptance）
    for code in sorted(_extract_epsg_codes(combined)):
        if not _is_epsg_grounded(code, source_text):
            ungrounded_epsg.add(code)
            _add(f"EPSG:{code}")

    # 2) 文件名 / 路径
    for match in _FILENAME_RE.finditer(combined):
        raw_path = match.group(1)
        if not _is_filename_grounded(raw_path, source_text):
            _add(raw_path)

    # 3) 字段名
    for match in _BACKTICK_FIELD_RE.finditer(combined):
        ident = match.group(1)
        if not _is_identifier_grounded(ident, source_text):
            _add(ident)
    for match in _SNAKE_IDENT_RE.finditer(combined):
        ident = match.group(1)
        if not _is_identifier_grounded(ident, source_text):
            _add(ident)
    for match in _FIELD_CONTEXT_RE.finditer(combined):
        ident = match.group(1)
        if not _is_identifier_grounded(ident, source_text):
            _add(ident)

    # 4) 文本中的具象数值（跳过紧跟 % 或在科学计数法/版本号/EPSG 中的数）
    for match in _NUMBER_TOKEN_RE.finditer(combined):
        token = match.group(1)
        if token in ungrounded_epsg:
            continue
        start, end = match.span(1)
        # 百分比容差（如 ≤2%、1%）或科学计数（1e-9）不视为硬业务常量
        tail = combined[end : end + 2]
        head = combined[max(0, start - 2) : start]
        if tail.startswith("%") or tail.lower().startswith("e") or head.lower().endswith(("e-", "e+", "r")):
            continue
        if len(token.split(".")[0]) >= 2 and not _is_number_grounded(token, grounded_nums):
            _add(token)

    # 5) checks 中的常量 grounding（不删除 check 本身，保留统计口径；标记 unverifiable=True）
    grounded_checks: list[dict[str, Any]] = []
    for raw_check in req.checks:
        check = dict(raw_check)
        check_ungrounded: list[str] = []
        ctype = str(check.get("type") or "")

        # check path
        cpath = str(check.get("path") or "")
        if cpath and not _is_filename_grounded(cpath, source_text):
            check_ungrounded.append(cpath)
            _add(cpath)

        # check 字段参数
        for fkey in ("field", "total_field", "group_field", "value_field"):
            fval = check.get(fkey)
            if isinstance(fval, str) and fval.strip() and not _is_identifier_grounded(fval.strip(), source_text):
                check_ungrounded.append(fval.strip())
                _add(fval.strip())
        for lkey in ("part_fields",):
            lval = check.get(lkey)
            if isinstance(lval, (list, tuple)):
                for item in lval:
                    if isinstance(item, str) and item.strip() and not _is_identifier_grounded(item.strip(), source_text):
                        check_ungrounded.append(item.strip())
                        _add(item.strip())

        # check 期望值 / EPSG
        for vkey in ("expected", "value"):
            if vkey not in check or check[vkey] is None:
                continue
            val = check[vkey]
            if ctype == "crs_wkid":
                code = str(val).strip()
                if code.isdigit() and not _is_epsg_grounded(code, source_text):
                    ungrounded_epsg.add(code)
                    check_ungrounded.append(f"EPSG:{code}")
                    _add(f"EPSG:{code}")
                    check[vkey] = None
            elif ctype == "fields_present":
                items = val if isinstance(val, (list, tuple)) else [val]
                for item in items:
                    s = str(item or "").strip()
                    if s and not _is_identifier_grounded(s, source_text):
                        check_ungrounded.append(s)
                        _add(s)
            elif isinstance(val, (int, float)) and not isinstance(val, bool):
                token = str(int(val)) if float(val).is_integer() else str(val)
                if not _is_number_grounded(token, grounded_nums):
                    check_ungrounded.append(token)
                    _add(token)
            elif isinstance(val, str):
                for code in _extract_epsg_codes(val):
                    if not _is_epsg_grounded(code, source_text):
                        ungrounded_epsg.add(code)
                        check_ungrounded.append(f"EPSG:{code}")
                        _add(f"EPSG:{code}")
                        check[vkey] = _scrub_epsg_from_text(val, ungrounded_epsg)

        if check_ungrounded:
            check["unverifiable"] = True
            check["unverifiable_constants"] = list(dict.fromkeys(check_ungrounded))
        grounded_checks.append(check)

    # 从文本与验收口径剥离所有未 grounding 的 EPSG 代码（确保 r7 不含凭空补出的 4326）
    if ungrounded_epsg:
        req.text = _scrub_epsg_from_text(req.text, ungrounded_epsg)
        req.acceptance = _scrub_epsg_from_text(req.acceptance, ungrounded_epsg)

    # 若数据目录里有某 EPSG/常量而题面原文没有，上面已剥离；最后更新状态
    req.checks = grounded_checks
    if ungrounded:
        req.unverifiable_constants = list(dict.fromkeys(ungrounded))
        req.status = "unverifiable"
    return req


def ground_requirements(
    requirements: list[Requirement],
    source_text: str,
    *,
    catalog_digest: str = "",
) -> list[Requirement]:
    """批量对需求列表执行原文 grounding。"""
    return [
        ground_requirement(req, source_text, catalog_digest=catalog_digest)
        for req in requirements
    ]


class RequirementExtractor:
    """LLM-backed requirement extraction with document support."""

    def __init__(self, llm_client: Any, max_doc_chars: int = 24000):
        self.llm_client = llm_client
        self.max_doc_chars = max_doc_chars
        #: 最近一次 ``extract`` 的 checks 过滤计数（供汇报/观测：kept / dropped_*）。
        self.last_check_stats: dict[str, int] = _empty_check_stats()

    def extract(
        self,
        goal: str,
        doc_paths: list[str] | None = None,
        catalog_digest: str = "",
    ) -> list[Requirement]:
        """Extract requirements; returns [] when extraction is not possible."""
        docs_block = ""
        for path in doc_paths or []:
            try:
                text = read_document_text(path, self.max_doc_chars)
            except Exception as exc:
                logger.warning("doc read failed %s: %s", path, exc)
                continue
            docs_block += f"\n\n### 文档：{Path(path).name}\n{text[:self.max_doc_chars]}"

        prompt = (
            "你是 GIS 需求分析专家。请把下面的任务目标（和任务书节选，如有）提炼成一份可验收的需求清单。\n"
            "每条需求必须：具体、可检验、带明确的验收标准（数据/字段/坐标系/数量/格式等可核对对象）。\n"
            "不要把“说明性/背景性”内容写成需求；不要编造数据里不存在的字段名。\n"
            "严格原文 grounding 规则（硬约束）：\n"
            "- 需求文本、验收标准与 checks 中出现的任何具体常量（文件名、字段名、EPSG 码、具体数值）必须能在「任务目标」或「任务书节选」原文中找到明确依据；\n"
            "- 严禁把数据目录扫描到的 .prj 声明（如 EPSG:4326 / GCS_WGS_1984）或目录元数据抄写成硬需求——输入数据的 .prj 可能谎报或缺失；题面写「实际使用的坐标系（EPSG:xxxx）」时不得补写具体 EPSG 码。\n"
            "每条需求尽量给 1~3 条机器可检的 checks，只输出一个 JSON 对象：\n"
            '{"requirements": [{"id": "r1", "text": "...", "acceptance": "...", '
            '"checks": [{"type": "conservation.count_matches", "path": "output/result_data.gdb/county", '
            '"expected": 385}]}]}\n'
            "checks 规则：\n"
            "- type 只能取下方断言库里的名字，不许自己编；\n"
            "- 每条 check 必须带 path：产物相对路径，且落在 output/ 下（如 output/result_data.gdb/county）；\n"
            "- 其余键按该断言的参数说明给；\n"
            "- 无法机器化的需求给 checks: [] 并标 soft: true，不要硬编一个。\n\n"
            + _assertion_catalog_block()
            + f"\n## 任务目标\n{goal}\n"
        )
        if docs_block:
            prompt += f"## 任务书节选{docs_block[:self.max_doc_chars]}\n"
        if catalog_digest:
            prompt += (
                "\n## 当前数据目录（仅参考输入存在性与字段名；严禁把目录中的 CRS/EPSG 或要素数抄写成需求硬常量）\n"
                f"{catalog_digest[:4000]}\n"
            )

        try:
            response = self.llm_client.chat(
                [
                    {"role": "system", "content": "你只输出一个 JSON 对象。"},
                    {"role": "user", "content": prompt},
                ],
                task_type="requirements",
                temperature=0.1,
            )
        except Exception as exc:
            if getattr(exc, "provider_wide", False):
                # 模型层整体不可用（连不上 / 鉴权失败）：吞掉只会让主循环再原样失败一遍，
                # 交给上层立刻收尾（DAIR-270：坏配置不得让用户干等）。
                raise
            logger.warning("requirement extraction failed: %s", exc)
            return []

        payload = extract_json_object(response.content)
        if not isinstance(payload, dict):
            return []
        items = payload.get("requirements") or []
        out: list[Requirement] = []
        stats = _empty_check_stats()
        for i, raw in enumerate(items, start=1):
            if not isinstance(raw, dict):
                continue
            text = str(raw.get("text", "") or "").strip()
            if not text:
                continue
            req_id = str(raw.get("id", "") or f"r{i}")
            checks, check_stats = normalize_checks(raw.get("checks"), req_id)
            for key, value in check_stats.items():
                stats[key] += value
            soft = bool(raw.get("soft", False))
            if not checks:
                # 一条都没留下（模型没给 / 全被过滤）= 这条需求现在不可机检。
                soft = True
            out.append(
                Requirement(
                    id=req_id,
                    text=text,
                    acceptance=str(raw.get("acceptance", "") or ""),
                    source="extracted",
                    checks=checks,
                    soft=soft,
                )
            )
        self.last_check_stats = stats
        dropped = sum(value for key, value in stats.items() if key != "kept")
        if dropped:
            logger.warning("requirements: checks 过滤统计 %s（丢弃 %d）", stats, dropped)
        source_text = f"{goal}\n{docs_block}"
        return ground_requirements(out, source_text, catalog_digest=catalog_digest)


def _assertion_catalog_block() -> str:
    """可用断言清单（直接取自 registry，不手写一份）。"""
    catalog = assertion_catalog()
    lines = [
        f"- `{item['type']}`（{item['family']}）：{item['summary']}；参数：{item['params']}"
        for item in catalog
    ]
    return f"## 可用断言类型（{len(catalog)} 条）\n" + "\n".join(lines) + "\n"
