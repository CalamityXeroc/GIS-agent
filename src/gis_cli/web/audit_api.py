# -*- coding: utf-8 -*-
"""Harness v2 审计与制图质量 API（模块 A / B / D / 合规边车）。

严格保持轻量、只读、安全边界：
- 不 import ``gis_cli.ui`` / ``rich`` / ``gis_cli.engine`` 顶层模块；
- 所有文件路径均经 ``security.safe_path`` 校验，只返回相对 workspace 的 POSIX 路径；
- 图片路由 ``GET /api/runs/{run_id}/audit/image`` 仅放行 workspace 内合法图片后缀。
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any, Mapping

from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import FileResponse

from .security import safe_path
from .trace_api import TRACE_DIR, read_events

FORENSICS_FILE = Path(".gis_agent") / "forensics.json"
ALLOWED_IMAGE_SUFFIXES: frozenset[str] = frozenset({".png", ".jpg", ".jpeg", ".webp"})
_MEDIA_TYPES: dict[str, str] = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
}
_BEFORE_KEYS = (
    "before_image_rel_path",
    "before_image",
    "initial_image",
    "baseline_image",
    "before_path",
    "prev_image",
)
_BEFORE_STEM_SUFFIXES = ("_before", ".before", "_r0", "_round0", "_v0", "_initial")
_SKIP_DIRS = frozenset({".git", "__pycache__", ".venv", "node_modules", ".pytest_cache"})


def _valid_run_id(run_id: str) -> bool:
    return bool(run_id) and not any(sep in run_id for sep in ("/", "\\")) and run_id not in {".", ".."}


def _read_json_dict(path: Path) -> dict[str, Any] | None:
    try:
        if not path.is_file():
            return None
        data = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def _safe_rel_posix(ws: Path, candidate: str | Path) -> str | None:
    try:
        resolved = safe_path(ws, candidate)
        return resolved.relative_to(ws).as_posix()
    except (HTTPException, ValueError):
        return None


def _collect_forensics(ws: Path, events: list[dict[str, Any]]) -> dict[str, Any]:
    """模块 A：汇总 ``.gis_agent/forensics.json`` 与 trace 中的 ``forensics_*`` 事件。"""
    trace_events: list[dict[str, Any]] = []
    for event in events:
        name = str(event.get("event") or "")
        if name.startswith("forensics_"):
            payload = event.get("payload")
            trace_events.append(
                {
                    "event": name,
                    "ts": event.get("ts"),
                    "payload": payload if isinstance(payload, dict) else {},
                }
            )

    raw = _read_json_dict(ws / FORENSICS_FILE)
    if raw is None and not trace_events:
        return {
            "available": False,
            "schema_version": None,
            "generated_at": None,
            "elapsed_ms": None,
            "alert_count": 0,
            "severity_counts": {},
            "affected_datasets": [],
            "findings": [],
            "cross_layer_alerts": [],
            "critical_alerts": [],
            "dataset_count": 0,
            "trace_events": [],
        }

    datasets = raw.get("datasets") if raw and isinstance(raw.get("datasets"), Mapping) else {}
    cross_layer = (
        [item for item in raw.get("cross_layer_alerts") or [] if isinstance(item, Mapping)]
        if raw
        else []
    )
    critical = (
        [str(item) for item in (raw.get("critical_alerts") or []) if str(item).strip()]
        if raw
        else []
    )

    severity_counts: Counter[str] = Counter()
    affected: set[str] = set()
    findings: list[dict[str, Any]] = []

    for msg in critical:
        severity_counts["critical"] += 1
        findings.append({"severity": "critical", "code": "CRITICAL", "dataset": None, "message": msg})

    for alert in cross_layer:
        sev = str(alert.get("severity") or "warn").strip().lower()
        severity_counts[sev] += 1
        findings.append(
            {
                "severity": sev,
                "code": str(alert.get("code") or "CROSS_LAYER"),
                "dataset": None,
                "message": str(alert.get("message") or alert.get("detail") or ""),
            }
        )

    for rel_key, ds_raw in datasets.items():
        if not isinstance(ds_raw, Mapping):
            continue
        safe_rel = _safe_rel_posix(ws, ds_raw.get("path") or rel_key)
        ds_label = safe_rel or str(rel_key)
        alerts = [item for item in (ds_raw.get("alerts") or []) if isinstance(item, Mapping)]
        crs = ds_raw.get("crs") if isinstance(ds_raw.get("crs"), Mapping) else {}
        topo = ds_raw.get("topology") if isinstance(ds_raw.get("topology"), Mapping) else {}

        has_issue = bool(alerts)
        verdict = str(crs.get("crs_verdict") or "")
        if verdict and verdict != "CONSISTENT":
            has_issue = True
        if int(topo.get("overlap_pair_count") or 0) > 0 or int(topo.get("invalid_geom_count") or 0) > 0:
            has_issue = True

        if has_issue:
            affected.add(ds_label)

        for alert in alerts:
            sev = str(alert.get("severity") or "warn").strip().lower()
            severity_counts[sev] += 1
            findings.append(
                {
                    "severity": sev,
                    "code": str(alert.get("code") or "ALERT"),
                    "dataset": ds_label,
                    "message": str(alert.get("message") or alert.get("detail") or ""),
                }
            )

    return {
        "available": True,
        "schema_version": str(raw.get("schema_version") or "1.0") if raw else None,
        "generated_at": raw.get("generated_at") if raw else None,
        "elapsed_ms": raw.get("elapsed_ms") if raw else None,
        "alert_count": sum(severity_counts.values()),
        "severity_counts": dict(severity_counts),
        "affected_datasets": sorted(affected),
        "findings": findings,
        "cross_layer_alerts": [dict(item) for item in cross_layer],
        "critical_alerts": critical,
        "dataset_count": len(datasets),
        "trace_events": trace_events,
    }


def _collect_invariants(events: list[dict[str, Any]]) -> dict[str, Any]:
    """模块 B：从 trace 提取 ``invariant_audit`` / ``verification`` / ``refutation`` / ``model_proof``。"""
    model_proof: dict[str, Any] | None = None
    invariant_audit: dict[str, Any] | None = None
    verification: dict[str, Any] | None = None
    refutation: dict[str, Any] | None = None
    lane: str | None = None
    profile: str | None = None

    for event in events:
        name = str(event.get("event") or "")
        payload = event.get("payload")
        if not isinstance(payload, dict):
            continue
        if name == "run_start":
            if isinstance(payload.get("model_proof"), dict):
                model_proof = payload["model_proof"]
            if payload.get("lane"):
                lane = str(payload["lane"])
            if payload.get("profile"):
                profile = str(payload["profile"])
        elif name == "model_proof":
            model_proof = payload
        elif name == "invariant_audit":
            invariant_audit = payload
        elif name == "refutation":
            refutation = payload
        elif name == "verification":
            verification = payload
            if isinstance(payload.get("invariant_audit"), dict):
                invariant_audit = payload["invariant_audit"]
            if isinstance(payload.get("refutation"), dict):
                refutation = payload["refutation"]
            if isinstance(payload.get("model_proof"), dict):
                model_proof = payload["model_proof"]

    if model_proof:
        lane = str(model_proof.get("lane")) if model_proof.get("lane") is not None else lane
        profile = str(model_proof.get("profile")) if model_proof.get("profile") is not None else profile

    available = any(item is not None for item in (model_proof, invariant_audit, verification, refutation))
    if not available:
        return {
            "available": False,
            "passed": None,
            "blocking_findings": [],
            "advisory_findings": [],
            "hard_block": False,
            "gis_contract_block": False,
            "lane": None,
            "profile": None,
            "refutation_executed": False,
            "refutation": None,
            "model_proof": None,
            "summary": "",
        }

    passed: bool | None = None
    if invariant_audit is not None and isinstance(invariant_audit.get("passed"), bool):
        passed = invariant_audit["passed"]
    elif verification is not None and isinstance(verification.get("pass"), bool):
        passed = verification["pass"]

    blocking_raw = (
        (invariant_audit or {}).get("blocking_failures")
        or (invariant_audit or {}).get("blocking_findings")
        or []
    )
    advisory_raw = (
        (invariant_audit or {}).get("advisory_warnings")
        or (invariant_audit or {}).get("advisory_findings")
        or []
    )
    refutation_executed = bool(refutation is not None and refutation.get("enabled", True))
    summary = str((invariant_audit or {}).get("summary") or (verification or {}).get("summary") or "")

    return {
        "available": True,
        "passed": passed,
        "blocking_findings": list(blocking_raw) if isinstance(blocking_raw, list) else [],
        "advisory_findings": list(advisory_raw) if isinstance(advisory_raw, list) else [],
        "hard_block": bool((invariant_audit or {}).get("hard_block") or (verification or {}).get("hard_block")),
        "gis_contract_block": bool(
            (invariant_audit or {}).get("gis_contract_block")
            or (verification or {}).get("gis_contract_block")
        ),
        "lane": lane,
        "profile": profile,
        "refutation_executed": refutation_executed,
        "refutation": refutation,
        "model_proof": model_proof,
        "summary": summary,
    }


def _extract_image_strings(value: Any) -> list[str]:
    out: list[str] = []
    if isinstance(value, str):
        stripped = value.strip()
        if stripped and Path(stripped).suffix.lower() in ALLOWED_IMAGE_SUFFIXES:
            out.append(stripped)
    elif isinstance(value, list):
        for item in value:
            out.extend(_extract_image_strings(item))
    elif isinstance(value, Mapping):
        for sub in value.values():
            out.extend(_extract_image_strings(sub))
    return out


def _read_sidecar(img_path: Path, suffix: str) -> dict[str, Any] | None:
    cand1 = img_path.with_suffix(suffix)
    data = _read_json_dict(cand1)
    if data is not None:
        return data
    cand2 = img_path.with_name(img_path.name + suffix)
    return _read_json_dict(cand2)


def _find_before_image(ws: Path, img_path: Path, audit: dict[str, Any] | None) -> str | None:
    if audit:
        for key in _BEFORE_KEYS:
            val = audit.get(key)
            if isinstance(val, str) and val.strip():
                try:
                    resolved = safe_path(ws, val.strip())
                except HTTPException:
                    continue
                if resolved.is_file() and resolved.suffix.lower() in ALLOWED_IMAGE_SUFFIXES:
                    return resolved.relative_to(ws).as_posix()
    for tag in _BEFORE_STEM_SUFFIXES:
        cand = img_path.with_name(f"{img_path.stem}{tag}{img_path.suffix}")
        if cand.is_file():
            rel = _safe_rel_posix(ws, cand)
            if rel:
                return rel
    return None


def _parse_compliance(data: dict[str, Any] | None) -> dict[str, Any] | None:
    if not data:
        return None
    report = data.get("report") if isinstance(data.get("report"), Mapping) else {}
    raw_findings = report.get("hits")
    if not isinstance(raw_findings, list):
        raw_findings = report.get("findings") if isinstance(report.get("findings"), list) else data.get("findings")
    findings = [item for item in (raw_findings or []) if isinstance(item, Mapping)]
    level = str(data.get("level") or report.get("level") or "").strip().lower()
    if not level:
        if any(str(f.get("level") or "").lower() == "block" for f in findings):
            level = "block"
        elif any(str(f.get("level") or "").lower() == "warn" for f in findings):
            level = "warn"
        elif findings:
            level = "info"
        else:
            level = "none"
    blocked = bool(data.get("blocked") or report.get("blocked") or level == "block")
    context = data.get("context") if isinstance(data.get("context"), Mapping) else {}
    facts = report.get("facts") if isinstance(report.get("facts"), Mapping) else {}
    watermark = (
        data.get("watermark")
        or report.get("watermark")
        or context.get("watermark")
        or facts.get("watermark")
        or None
    )
    return {
        "blocked": blocked,
        "level": level,
        "findings": [dict(f) for f in findings],
        "watermark": watermark,
        "notice": data.get("notice") or report.get("notice"),
    }


def _collect_cartography(ws: Path, events: list[dict[str, Any]]) -> dict[str, Any]:
    """模块 D：扫描 trace 中 ``create_map`` 产物及 ``output/`` 下带边车的成图。"""
    candidates: list[Path] = []
    seen_resolved: set[str] = set()

    def _add(raw_path: str | Path) -> None:
        try:
            resolved = safe_path(ws, raw_path)
        except HTTPException:
            return
        if resolved.suffix.lower() not in ALLOWED_IMAGE_SUFFIXES or not resolved.is_file():
            return
        key = str(resolved).lower()
        if key in seen_resolved:
            return
        seen_resolved.add(key)
        candidates.append(resolved)

    for event in events:
        name = str(event.get("event") or "")
        payload = event.get("payload")
        if not isinstance(payload, dict):
            continue
        if (
            name in {"deliverables", "create_map"}
            or name.startswith("map_")
            or (name in {"tool_result", "tool_call"} and payload.get("tool") == "create_map")
        ):
            for img_str in _extract_image_strings(payload):
                _add(img_str)

    out_dir = ws / "output"
    if out_dir.is_dir():
        for path in sorted(out_dir.rglob("*")):
            if any(part in _SKIP_DIRS for part in path.parts):
                continue
            if not path.is_file() or path.suffix.lower() not in ALLOWED_IMAGE_SUFFIXES:
                continue
            has_sidecar = (
                _read_sidecar(path, ".carto_audit.json") is not None
                or _read_sidecar(path, ".spec.json") is not None
                or _read_sidecar(path, ".compliance.json") is not None
            )
            if has_sidecar:
                _add(path)

    # 先找出已被作为 before_image 引用的图，避免在列表中重复展示
    before_map: dict[str, str | None] = {}
    audits: dict[str, dict[str, Any] | None] = {}
    referenced_before: set[str] = set()
    for img in candidates:
        key = str(img).lower()
        audit = _read_sidecar(img, ".carto_audit.json")
        audits[key] = audit
        before_rel = _find_before_image(ws, img, audit)
        before_map[key] = before_rel
        if before_rel:
            referenced_before.add(before_rel.lower())

    maps: list[dict[str, Any]] = []
    for img in candidates:
        rel_path = img.relative_to(ws).as_posix()
        if rel_path.lower() in referenced_before:
            continue
        key = str(img).lower()
        audit = audits.get(key)
        spec = _read_sidecar(img, ".spec.json")
        compliance = _parse_compliance(_read_sidecar(img, ".compliance.json"))

        vlm_score: float | None = None
        quality_score: float | None = None
        redraw_round: int | None = None
        hard_passed: bool | None = None
        hard_failed_ids: list[str] = []
        if audit:
            raw_vlm = audit.get("vlm_calc_total")
            if raw_vlm is None:
                raw_vlm = audit.get("vlm_score")
            if raw_vlm is not None:
                try:
                    vlm_score = float(raw_vlm)
                except (TypeError, ValueError):
                    vlm_score = None
            raw_q = audit.get("quality_score")
            if raw_q is not None:
                try:
                    quality_score = float(raw_q)
                except (TypeError, ValueError):
                    quality_score = vlm_score
            else:
                quality_score = vlm_score
            raw_round = audit.get("best_round")
            if raw_round is None:
                raw_round = audit.get("rounds_executed")
            if raw_round is not None:
                try:
                    redraw_round = int(raw_round)
                except (TypeError, ValueError):
                    redraw_round = None
            if isinstance(audit.get("hard_passed"), bool):
                hard_passed = audit["hard_passed"]
            raw_failed = audit.get("hard_failed_ids")
            if isinstance(raw_failed, list):
                hard_failed_ids = [str(item) for item in raw_failed]
        if redraw_round is None and spec and spec.get("refine_rounds") is not None:
            try:
                redraw_round = int(spec["refine_rounds"])
            except (TypeError, ValueError):
                redraw_round = None

        maps.append(
            {
                "image_rel_path": rel_path,
                "before_image_rel_path": before_map.get(key),
                "hard_passed": hard_passed,
                "hard_failed_ids": hard_failed_ids,
                "quality_score": quality_score,
                "vlm_score": vlm_score,
                "vlm_verdict": audit.get("vlm_verdict") if audit else None,
                "status": audit.get("status") if audit else None,
                "passed": audit.get("passed") if audit else None,
                "redraw_round": redraw_round,
                "remaining_defects": list(audit.get("remaining_defects") or []) if audit else [],
                "round_summaries": list(audit.get("round_summaries") or []) if audit else [],
                "spec_title": spec.get("title") if spec else None,
                "compliance": compliance,
            }
        )

    return {
        "available": bool(maps),
        "count": len(maps),
        "maps": maps,
    }


def collect_run_audit(workspace: str | Path, run_id: str) -> dict[str, Any]:
    """汇总单个 run 的 Harness v2 审计信息（模块 A / B / D / 合规）。"""
    ws = Path(workspace).resolve()
    trace_available = False
    events: list[dict[str, Any]] = []
    if _valid_run_id(run_id):
        trace_path = safe_path(ws, TRACE_DIR / f"{run_id}.jsonl")
        if trace_path.is_file():
            trace_available = True
            events = read_events(ws, run_id)

    return {
        "run_id": run_id,
        "trace_available": trace_available,
        "forensics": _collect_forensics(ws, events),
        "invariants": _collect_invariants(events),
        "cartography": _collect_cartography(ws, events),
    }


def build_router(workspace: str | Path) -> APIRouter:
    ws = Path(workspace).resolve()
    router = APIRouter()

    @router.get("/api/runs/{run_id}/audit")
    def get_run_audit(run_id: str) -> dict[str, Any]:
        if not _valid_run_id(run_id):
            raise HTTPException(status_code=404, detail="run audit not found")
        result = collect_run_audit(ws, run_id)
        if not result["trace_available"] and not result["forensics"]["available"]:
            raise HTTPException(status_code=404, detail="run audit not found")
        return result

    @router.get("/api/runs/{run_id}/audit/image")
    def get_audit_image(
        run_id: str,
        path: str = Query(..., min_length=1, description="工作区内图片的相对路径"),
    ) -> FileResponse:
        del run_id  # 路由受 token 中间件保护，图片仅允许落在当前 workspace 内
        resolved = safe_path(ws, path)
        suffix = resolved.suffix.lower()
        if suffix not in ALLOWED_IMAGE_SUFFIXES:
            raise HTTPException(status_code=403, detail="unsupported image type")
        if not resolved.is_file():
            raise HTTPException(status_code=404, detail="image not found")
        return FileResponse(resolved, media_type=_MEDIA_TYPES[suffix])

    return router


__all__ = [
    "ALLOWED_IMAGE_SUFFIXES",
    "FORENSICS_FILE",
    "build_router",
    "collect_run_audit",
]
