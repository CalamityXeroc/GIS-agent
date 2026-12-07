# -*- coding: utf-8 -*-
"""Extract structured requirements from a task goal and/or documents.

This turns "普通人给的一份任务书" into a checkable requirement list the
verifier can grade against — the missing piece between natural language and
acceptance criteria.
"""

from __future__ import annotations

import logging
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
            prompt += f"\n## 当前数据目录（供参考，字段以此为准）\n{catalog_digest[:4000]}\n"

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
        return out


def _assertion_catalog_block() -> str:
    """可用断言清单（直接取自 registry，不手写一份）。"""
    catalog = assertion_catalog()
    lines = [
        f"- `{item['type']}`（{item['family']}）：{item['summary']}；参数：{item['params']}"
        for item in catalog
    ]
    return f"## 可用断言类型（{len(catalog)} 条）\n" + "\n".join(lines) + "\n"
