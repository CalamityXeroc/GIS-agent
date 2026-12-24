# -*- coding: utf-8 -*-
"""Task state for the engine loop: task list, requirements, artifacts, history."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


VALID_STATUS = {"pending", "running", "done", "failed", "blocked", "skipped"}


@dataclass
class TaskItem:
    """One item on the visible task list."""

    id: str
    title: str
    status: str = "pending"
    evidence: str = ""
    detail: str = ""
    #: 绑定的需求 id（S4-B）：节点是否完成由这些需求的 ``checks`` 判定；
    #: 模型没给就留空，**不猜**（旧 state / 旧 trace 同样回落空列表）。
    requirement_ids: list[str] = field(default_factory=list)
    #: 前置依赖节点 id 列表（P4-3）：全部前置 ``done`` 后节点才进入就绪队列；
    #: 旧 state / 旧 trace 缺失时默认 ``[]``。
    depends_on: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "title": self.title,
            "status": self.status,
            "evidence": self.evidence,
            "detail": self.detail,
            "requirement_ids": list(self.requirement_ids),
            "depends_on": list(self.depends_on),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "TaskItem":
        status = str(data.get("status", "pending")).lower()
        item_id = str(data.get("id", "") or f"t{id(data) % 10000}")
        raw_ids = data.get("requirement_ids")
        requirement_ids = (
            [str(item).strip() for item in raw_ids if str(item).strip()]
            if isinstance(raw_ids, (list, tuple))
            else []
        )
        raw_deps = data.get("depends_on")
        depends_on: list[str] = []
        if isinstance(raw_deps, (list, tuple)):
            seen: set[str] = set()
            for raw_dep in raw_deps:
                dep = str(raw_dep).strip()
                if not dep or dep == item_id or dep in seen:
                    continue
                seen.add(dep)
                depends_on.append(dep)
        return cls(
            id=item_id,
            title=str(data.get("title", "") or ""),
            status=status if status in VALID_STATUS else "pending",
            evidence=str(data.get("evidence", "") or ""),
            detail=str(data.get("detail", "") or ""),
            requirement_ids=requirement_ids,
            depends_on=depends_on,
        )


@dataclass
class Requirement:
    """An extracted acceptance requirement."""

    id: str
    text: str
    acceptance: str = ""
    source: str = ""
    status: str = "unknown"
    #: 可机检断言（S3-A）：每条形如 ``{"type": <review.assertions.ASSERTIONS 的键>,
    #: "path": "output/...", ...参数}``。过滤（类型必须在 registry 里、path 必须在
    #: ``output/`` 下）在 extractor 侧做，这里只负责存取。
    checks: list[dict[str, Any]] = field(default_factory=list)
    #: 软需求：无法机器化验收（``checks`` 为空时 extractor 也会标上）。
    soft: bool = False
    #: 未能在题面/任务书原文中 grounding 的具体常量（文件名/字段名/EPSG/数值）；
    #: 非空时该需求降级为 ``status="unverifiable"`` 且不得参与否决判决（DAIR-562 F1）。
    unverifiable_constants: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "id": self.id,
            "text": self.text,
            "acceptance": self.acceptance,
            "source": self.source,
            "status": self.status,
            "checks": [dict(check) for check in self.checks if isinstance(check, dict)],
            "soft": bool(self.soft),
        }
        if self.unverifiable_constants:
            payload["unverifiable_constants"] = list(self.unverifiable_constants)
        return payload

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "Requirement":
        # 历史 run 的 state 里没有 checks/soft：必须回落默认值，否则续跑直接炸。
        raw_checks = data.get("checks")
        checks = (
            [dict(item) for item in raw_checks if isinstance(item, dict)]
            if isinstance(raw_checks, (list, tuple))
            else []
        )
        raw_unv = data.get("unverifiable_constants")
        unverifiable_constants = (
            [str(item).strip() for item in raw_unv if str(item).strip()]
            if isinstance(raw_unv, (list, tuple))
            else []
        )
        return cls(
            id=str(data.get("id", "") or ""),
            text=str(data.get("text", "") or ""),
            acceptance=str(data.get("acceptance", "") or ""),
            source=str(data.get("source", "") or ""),
            status=str(data.get("status", "unknown") or "unknown"),
            checks=checks,
            soft=bool(data.get("soft", False)),
            unverifiable_constants=unverifiable_constants,
        )


@dataclass
class Observation:
    """Normalized result of one action, fed back to the model."""

    ok: bool
    summary: str
    data: Any = None
    artifacts: list[str] = field(default_factory=list)
    error: dict[str, Any] | None = None
    hint: str = ""
    images: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "summary": self.summary,
            "data": self.data,
            "artifacts": self.artifacts,
            "error": self.error,
            "hint": self.hint,
            "images": self.images,
        }

    def to_message(self, max_chars: int = 12000) -> str:
        """Render for the model conversation, truncating bulky payloads."""
        payload = self.to_dict()
        text = json.dumps(payload, ensure_ascii=False, default=str)
        if len(text) > max_chars:
            payload["data"] = _truncate(payload.get("data"), 6000)
            payload["images"] = []
            text = json.dumps(payload, ensure_ascii=False, default=str)
        if len(text) > max_chars:
            text = text[:max_chars] + f"...[truncated {len(text) - max_chars} chars]"
        return text


def _truncate(value: Any, limit: int) -> Any:
    text = value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, default=str)
    if len(text) <= limit:
        return value
    return text[:limit] + f"...[truncated {len(text) - limit} chars]"


@dataclass
class TaskState:
    """Mutable state of one agent run."""

    run_id: str
    goal: str
    workspace: str
    requirements: list[Requirement] = field(default_factory=list)
    tasklist: list[TaskItem] = field(default_factory=list)
    artifacts: list[str] = field(default_factory=list)
    status: str = "running"
    error: str = ""
    turn: int = 0
    methodology: str = ""
    final_summary: str = ""
    #: 分析正确性双复核的最近一次判定（W5；含 signature = 复核时的产物清单）。
    #: ``signature`` 与当前产物不一致 = 复核后又改了交付物，finish 前要重做。
    review: dict[str, Any] = field(default_factory=dict)
    #: 本次 run 是否触发过内核超时挂死（DAIR-562 F3）。
    kernel_wedged: bool = False
    #: 验收结果摘要（DAIR-583 P1-4：显式记录 semantic_status / semantic_verified / verification_level）。
    verification: dict[str, Any] = field(default_factory=dict)
    #: 运行元数据（DAIR-565 §1.5）：``model_proof`` / ``ttc_plan`` / ``ttc_escalation``。
    #: 落进 run JSON，基准侧据此判「A 道 best_of_n==1」；缺失即该格作废。
    metadata: dict[str, Any] = field(default_factory=dict)
    created_at: str = field(default_factory=_now)

    # ------------------------------------------------------------- task list
    def apply_tasklist(self, items: list[dict[str, Any]]) -> None:
        """Merge a task-list update from the model."""
        by_id = {item.id: item for item in self.tasklist}
        order: list[str] = [item.id for item in self.tasklist]
        for raw in items:
            if not isinstance(raw, dict):
                continue
            item = TaskItem.from_dict(raw)
            if not item.id or not item.title:
                continue
            if item.id in by_id:
                existing = by_id[item.id]
                existing.title = item.title or existing.title
                existing.status = item.status
                if item.evidence:
                    existing.evidence = item.evidence
                if item.detail:
                    existing.detail = item.detail
                # 绑定只在模型**显式给出**时覆盖：后续只更新 status 的条目
                # 不该把已有绑定清掉（``from_dict`` 缺字段得到的是空列表）。
                if "requirement_ids" in raw:
                    existing.requirement_ids = list(item.requirement_ids)
                if "depends_on" in raw:
                    existing.depends_on = list(item.depends_on)
            else:
                by_id[item.id] = item
                order.append(item.id)
        self.tasklist = [by_id[i] for i in order if i in by_id]

    def add_artifact(self, path: str) -> None:
        if not path:
            return
        if path in self.artifacts:
            return
        from pathlib import Path

        def _norm(raw: str) -> str:
            text = str(raw or "").strip().replace("\\", "/")
            if not text:
                return ""
            p = Path(text)
            if not p.is_absolute() and self.workspace:
                p = Path(self.workspace) / p
            try:
                return str(p.resolve()).lower().replace("\\", "/")
            except OSError:
                return str(p).lower().replace("\\", "/")

        target_norm = _norm(path)
        if any(_norm(existing) == target_norm for existing in self.artifacts):
            return
        self.artifacts.append(path)

    def add_requirements(self, items: list[dict[str, Any]]) -> None:
        existing = {r.id for r in self.requirements}
        for raw in items:
            if not isinstance(raw, dict):
                continue
            req = Requirement.from_dict(raw)
            if req.id and req.id not in existing:
                self.requirements.append(req)
                existing.add(req.id)

    def tasklist_digest(self) -> str:
        if not self.tasklist:
            return "（尚未建立任务清单）"
        marks = {
            "pending": "[ ]",
            "running": "[~]",
            "done": "[x]",
            "failed": "[!]",
            "blocked": "[#]",
            "skipped": "[-]",
        }
        lines = []
        for item in self.tasklist:
            mark = marks.get(item.status, "[ ]")
            line = f"{mark} {item.id} {item.title}"
            if item.evidence:
                line += f"  ({item.evidence})"
            lines.append(line)
        return "\n".join(lines)

    def requirements_digest(self) -> str:
        if not self.requirements:
            return ""
        lines = []
        for req in self.requirements:
            line = f"- {req.id}: {req.text}"
            if req.acceptance:
                line += f"  [验收: {req.acceptance}]"
            lines.append(line)
        # 分类按「有没有可机检的 checks」算（不是按 soft 字段）：模型标了 soft 却
        # 给了 checks，或没标 soft 但 checks 被过滤光，都能保证 N + M = 需求总数。
        machine = sum(1 for req in self.requirements if req.checks)
        lines.append(f"可机检 {machine} 条 / 软需求 {len(self.requirements) - machine} 条")
        return "\n".join(lines)

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "goal": self.goal,
            "workspace": self.workspace,
            "status": self.status,
            "turn": self.turn,
            "requirements": [r.to_dict() for r in self.requirements],
            "tasklist": [t.to_dict() for t in self.tasklist],
            "artifacts": list(self.artifacts),
            "methodology": self.methodology,
            "final_summary": self.final_summary,
            "review": dict(self.review),
            "kernel_wedged": bool(self.kernel_wedged),
            "verification": dict(self.verification),
            "metadata": dict(self.metadata),
            "error": self.error,
            "created_at": self.created_at,
        }

    def save(self, path: str) -> None:
        from pathlib import Path
        from .forensic_guard import harness_writable

        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        with harness_writable(target):
            target.write_text(json.dumps(self.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str) -> "TaskState":
        """从 ``save()`` 写出的 JSON 还原任务状态（用于断点续跑）。"""
        from pathlib import Path

        data = json.loads(Path(path).read_text(encoding="utf-8"))
        state = cls(
            run_id=str(data.get("run_id") or ""),
            goal=str(data.get("goal") or ""),
            workspace=str(data.get("workspace") or ""),
            status=str(data.get("status") or "running"),
        )
        state.turn = int(data.get("turn") or 0)
        state.requirements = [Requirement.from_dict(x) for x in (data.get("requirements") or []) if isinstance(x, dict)]
        state.tasklist = [TaskItem.from_dict(x) for x in (data.get("tasklist") or []) if isinstance(x, dict)]
        state.artifacts = [str(x) for x in (data.get("artifacts") or [])]
        state.methodology = str(data.get("methodology") or "")
        state.final_summary = str(data.get("final_summary") or "")
        state.review = dict(data.get("review") or {}) if isinstance(data.get("review"), dict) else {}
        state.kernel_wedged = bool(data.get("kernel_wedged", False))
        state.verification = (
            dict(data.get("verification") or {})
            if isinstance(data.get("verification"), dict)
            else {}
        )
        state.metadata = (
            dict(data.get("metadata") or {}) if isinstance(data.get("metadata"), dict) else {}
        )
        state.error = str(data.get("error") or "")
        state.created_at = str(data.get("created_at") or "")
        return state
