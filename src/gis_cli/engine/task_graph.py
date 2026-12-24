# -*- coding: utf-8 -*-
"""任务节点图：把 ``update_tasklist`` 的字符串清单升级成「带验收口径的节点」。

S4-B（DAIR-464）补的是 ``ProgressLedger`` 之外的另一半：账本只回答「这一轮
有没有新证据」，本模块回答「证据落在哪个节点、这个节点算不算做完」。

完成判定（硬口径，不看模型自报）：

* ``status=done`` 必须带非空 ``evidence``；
* 绑定了 requirement 时，该 requirement 上判失败的 ``checks`` 是否决项 ——
  ``step_verdict`` 的 ``failed`` 经 ``mark(ok=False)`` 落到节点上。

本模块**只记账**：不改 ``Observation.ok``、不触发 repair、不碰状态机。
旧 state / 旧 trace 缺字段一律给默认值，反序列化不抛。
"""

from __future__ import annotations

import heapq
from dataclasses import dataclass, field
from typing import Any, Sequence

#: 节点状态。``TaskItem`` 的 ``running`` 归到 ``doing``，``failed`` / ``skipped``
#: 归到 ``blocked``：都不是「完成」，但也不该再被当成「还能继续推进」。
NODE_STATUS = ("pending", "doing", "done", "blocked")

_ITEM_STATUS = {
    "pending": "pending",
    "running": "doing",
    "doing": "doing",
    "done": "done",
    "failed": "blocked",
    "blocked": "blocked",
    "skipped": "blocked",
}

#: 证据串上限：digest 与 trace 会被反复读，别让一条 summary 撑爆。
EVIDENCE_LIMIT = 240


def _clip(text: str, limit: int = EVIDENCE_LIMIT) -> str:
    text = " ".join(str(text or "").split())
    return text if len(text) <= limit else text[: limit - 3] + "..."


def _str_list(raw: Any) -> list[str]:
    if not isinstance(raw, (list, tuple)):
        return []
    return [str(item).strip() for item in raw if str(item).strip()]


def _dep_list(raw: Any) -> list[str]:
    """保留非空依赖 id 并按声明顺序去重（保留自依赖以便 ``validate_dependencies`` 检出环）。"""
    if not isinstance(raw, (list, tuple)):
        return []
    out: list[str] = []
    seen: set[str] = set()
    for item in raw:
        dep = str(item).strip()
        if not dep or dep in seen:
            continue
        seen.add(dep)
        out.append(dep)
    return out


@dataclass
class TaskNode:
    """一个计划节点：带需求绑定与验收口径，完成与否由证据/断言决定。"""

    id: str
    title: str = ""
    #: 绑定的需求 id（``update_tasklist`` 的 item 可选字段）；空 = 未绑定，不猜。
    requirement_ids: list[str] = field(default_factory=list)
    #: 验收口径（绑定需求的 ``acceptance``；没有文案但有 checks 时给个数）。
    acceptance: str = ""
    status: str = "pending"
    evidence: str = ""
    #: 绑定需求上判失败的检查（``<req>:<type> <detail>``）。非空 = 不许 done。
    failed_checks: list[str] = field(default_factory=list)
    #: 前置依赖节点 id（P4-3）：全部 ``done`` 后节点才进入就绪队列。
    depends_on: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "title": self.title,
            "requirement_ids": list(self.requirement_ids),
            "acceptance": self.acceptance,
            "status": self.status,
            "evidence": self.evidence,
            "failed_checks": list(self.failed_checks),
            "depends_on": list(self.depends_on),
        }

    @classmethod
    def from_dict(cls, data: Any) -> "TaskNode":
        # 旧 state / 旧 trace 里没有 requirement_ids / failed_checks / depends_on：给默认值。
        if not isinstance(data, dict):
            return cls(id="")
        status = str(data.get("status") or "pending").lower()
        node = cls(
            id=str(data.get("id") or ""),
            title=str(data.get("title") or ""),
            requirement_ids=_str_list(data.get("requirement_ids")),
            acceptance=str(data.get("acceptance") or ""),
            status=status if status in NODE_STATUS else "pending",
            evidence=str(data.get("evidence") or ""),
            failed_checks=_str_list(data.get("failed_checks")),
            depends_on=_dep_list(data.get("depends_on")),
        )
        _apply_done_rule(node)
        return node


def _apply_done_rule(node: TaskNode) -> None:
    """``done`` 必须带证据、且没有被判失败的检查；否则降回 ``doing``。"""
    if node.status != "done":
        return
    if not node.evidence.strip() or node.failed_checks:
        node.status = "doing"


class TaskGraph:
    """计划节点集合。节点从 ``state.tasklist`` 来，检查结论由 loop 打上来。"""

    def __init__(self, nodes: Sequence[TaskNode] | None = None) -> None:
        self.nodes: list[TaskNode] = [node for node in (nodes or []) if node.id]
        #: ``step_verdict`` 判过的检查事实：key=``req|type|path``，值 True/False。
        #: 节点没绑定需求时这张表照样记（DAIR-466 真 run 的任务清单从不绑需求，
        #: 只靠节点的话证据路径整轮不触发）。
        self.check_facts: dict[str, bool] = {}
        #: 本步产物命中了哪些需求的 check 路径（只靠字符串匹配，不碰文件系统）。
        #: 真 run 里模型很少调 ``verify_outputs``，结构体检事实常常整轮没有，
        #: 所以「产物落到 check 路径上」也要作为机器证据记下来。
        self.hit_requirements: set[str] = set()

    # ------------------------------------------------------------- 构建
    @classmethod
    def from_state(
        cls, state: Any, previous: "TaskGraph | None" = None
    ) -> "TaskGraph":
        """按 ``state.tasklist`` 建图。

        ``previous`` 用来继承节点上的检查结论（``failed_checks``）与工具侧
        证据：``update_tasklist`` 每次只带模型写的字段，重建时不能把
        ``step_verdict`` 判出来的失败丢掉。
        """
        requirements = _requirements_by_id(state)
        carried = previous._by_id() if previous is not None else {}
        nodes: list[TaskNode] = []
        for item in getattr(state, "tasklist", None) or []:
            node_id = str(getattr(item, "id", "") or "").strip()
            title = str(getattr(item, "title", "") or "").strip()
            if not node_id or not title:
                continue
            raw_status = str(getattr(item, "status", "") or "").lower()
            node = TaskNode(
                id=node_id,
                title=title,
                requirement_ids=_str_list(getattr(item, "requirement_ids", None)),
                status=_ITEM_STATUS.get(raw_status, "pending"),
                evidence=_clip(str(getattr(item, "evidence", "") or "")),
                depends_on=_dep_list(getattr(item, "depends_on", None)),
            )
            old = carried.get(node_id)
            if old is not None:
                node.failed_checks = list(old.failed_checks)
                if not node.requirement_ids:
                    node.requirement_ids = list(old.requirement_ids)
                if not node.evidence:
                    node.evidence = old.evidence
            node.acceptance = _acceptance_for(node.requirement_ids, requirements)
            _apply_done_rule(node)
            nodes.append(node)
        graph = cls(nodes)
        if previous is not None:
            graph.check_facts = dict(previous.check_facts)
            graph.hit_requirements = set(previous.hit_requirements)
        return graph

    def to_dict(self) -> dict[str, Any]:
        return {"nodes": [node.to_dict() for node in self.nodes]}

    @classmethod
    def from_dict(cls, data: Any) -> "TaskGraph":
        raw = data.get("nodes") if isinstance(data, dict) else None
        nodes = [TaskNode.from_dict(item) for item in (raw or []) if isinstance(item, dict)]
        return cls(nodes)

    # ------------------------------------------------------------- 查询
    def node_for_requirements(self, requirement_ids: Sequence[str] | None) -> TaskNode | None:
        """找出绑定到这些需求之一的第一个节点（没绑定就返回 None，不猜）。"""
        wanted = {str(item) for item in (requirement_ids or []) if str(item)}
        if not wanted:
            return None
        for node in self.nodes:
            if wanted & set(node.requirement_ids):
                return node
        return None

    def blocked_nodes(self) -> list[TaskNode]:
        return [node for node in self.nodes if node.status == "blocked"]

    def unfinished(self) -> list[TaskNode]:
        """还没做完、也不是 blocked 的节点（``finish`` 前提示用）。"""
        return [node for node in self.nodes if node.status not in ("done", "blocked")]

    # ------------------------------------------------------------- DAG 依赖
    def find_cycles(self) -> list[str]:
        """检测自环与多节点有向环（DFS 三色法），返回可读环路描述列表。"""
        by_id = self._by_id()
        color: dict[str, int] = {node.id: 0 for node in self.nodes}  # 0=未访 1=栈中 2=完成
        stack: list[str] = []
        cycles: list[str] = []
        seen_cycles: set[tuple[str, ...]] = set()

        for node in self.nodes:
            if node.id in node.depends_on:
                key = (node.id, node.id)
                if key not in seen_cycles:
                    seen_cycles.add(key)
                    cycles.append(f"自环依赖: {node.id} -> {node.id}")

        def _dfs(nid: str) -> None:
            color[nid] = 1
            stack.append(nid)
            node = by_id.get(nid)
            if node is not None:
                for dep in node.depends_on:
                    if dep == nid or dep not in by_id:
                        continue
                    state = color.get(dep, 0)
                    if state == 0:
                        _dfs(dep)
                    elif state == 1:
                        idx = stack.index(dep)
                        loop_nodes = stack[idx:] + [dep]
                        canonical = tuple(sorted(stack[idx:]))
                        if canonical not in seen_cycles:
                            seen_cycles.add(canonical)
                            cycles.append(f"依赖环路: {' -> '.join(loop_nodes)}")
            stack.pop()
            color[nid] = 2

        for node in self.nodes:
            if color.get(node.id, 0) == 0:
                _dfs(node.id)
        return cycles

    def validate_dependencies(self) -> list[str]:
        """检测缺失依赖节点引用与有向环，空列表表示合法 DAG。"""
        by_id = self._by_id()
        errors: list[str] = []
        for node in self.nodes:
            for dep in node.depends_on:
                if dep != node.id and dep not in by_id:
                    errors.append(f"缺失依赖节点: {node.id} -> {dep}")
        errors.extend(self.find_cycles())
        return errors

    def unmet_dependencies(self, node_id: str) -> list[str]:
        """返回该节点尚未 ``done`` 的前置依赖 id 列表（含缺失引用）。"""
        by_id = self._by_id()
        node = by_id.get(str(node_id or "").strip())
        if node is None:
            return []
        unmet: list[str] = []
        seen: set[str] = set()
        for dep in node.depends_on:
            if dep in seen:
                continue
            seen.add(dep)
            target = by_id.get(dep)
            if target is None or target.status != "done":
                unmet.append(dep)
        return unmet

    def ready_nodes(self) -> list[TaskNode]:
        """返回状态为 ``pending`` 且所有前置依赖均已 ``done`` 的可执行节点。"""
        return [
            node
            for node in self.nodes
            if node.status == "pending" and not self.unmet_dependencies(node.id)
        ]

    def topological_order(self) -> list[str]:
        """合法 DAG 时返回稳定拓扑序（按声明顺序消歧）；含环时回退声明顺序不抛异常。"""
        declared = [node.id for node in self.nodes]
        if self.find_cycles():
            return declared
        index = {nid: idx for idx, nid in enumerate(declared)}
        by_id = self._by_id()
        indegree: dict[str, int] = {nid: 0 for nid in declared}
        dependents: dict[str, list[str]] = {nid: [] for nid in declared}
        for node in self.nodes:
            seen_deps: set[str] = set()
            for dep in node.depends_on:
                if dep in by_id and dep != node.id and dep not in seen_deps:
                    seen_deps.add(dep)
                    dependents[dep].append(node.id)
                    indegree[node.id] += 1
        heap: list[tuple[int, str]] = [
            (index[nid], nid) for nid in declared if indegree[nid] == 0
        ]
        heapq.heapify(heap)
        order: list[str] = []
        while heap:
            _, nid = heapq.heappop(heap)
            order.append(nid)
            for child_id in dependents[nid]:
                indegree[child_id] -= 1
                if indegree[child_id] == 0:
                    heapq.heappush(heap, (index[child_id], child_id))
        if len(order) != len(declared):
            return declared
        return order

    # ------------------------------------------------------------- 记账
    def record_hits(self, requirement_ids: Sequence[str] | None) -> None:
        """记下「本步产物落在了哪些需求的 check 路径上」（存在性级别的机器证据）。"""
        for req_id in requirement_ids or []:
            key = str(req_id or "").strip()
            if key:
                self.hit_requirements.add(key)

    def record_checks(self, judged: Sequence[Any] | None) -> None:
        """把 ``step_verdict`` 判过的检查结论记到图上（只记账，不碰节点状态）。

        ``judged`` 每条形如 ``{"req": "r1", "type": "raster_exists",
        "path": "output/...", "ok": true}``；digest 里的 ``checks_judged`` /
        ``checks_failed`` 随它变化，所以「非 update_tasklist 的步骤也能发事件」。
        """
        for item in judged or []:
            if not isinstance(item, dict):
                continue
            key = "|".join(
                str(item.get(field) or "") for field in ("req", "type", "path")
            )
            if not key.strip("|"):
                continue
            self.check_facts[key] = bool(item.get("ok"))

    def mark(
        self,
        node_id: str,
        ok: bool,
        evidence: str = "",
        *,
        requirement_id: str = "",
    ) -> TaskNode | None:
        """把一步的证据/断言结论落到节点上（找不到节点返回 None）。

        ``ok=True``：节点算「动过」→ ``doing`` + 证据；同时清掉该需求上旧的
        失败（产物可能已经修好，否则节点永远出不了 ``done``）。
        ``ok=False``：失败记进 ``failed_checks``，节点不许 ``done``。
        """
        node = self._by_id().get(str(node_id or "").strip())
        if node is None:
            return None
        note = _clip(evidence)
        if note and note not in node.evidence:
            merged = f"{node.evidence}｜{note}" if node.evidence else note
            node.evidence = merged if len(merged) <= EVIDENCE_LIMIT else "..." + merged[-(EVIDENCE_LIMIT - 3) :]
        req = str(requirement_id or "").strip()
        if ok:
            if req:
                node.failed_checks = [
                    item for item in node.failed_checks if not item.startswith(f"{req}:")
                ]
            if node.status not in ("done", "blocked"):
                node.status = "doing"
            return node
        entry = f"{req}:{note}" if req and note else note
        if entry and entry not in node.failed_checks:
            node.failed_checks.append(entry)
        if node.status in ("pending", "done"):
            node.status = "doing"
        return node

    # ------------------------------------------------------------- 统计
    def digest(self) -> dict[str, Any]:
        """可 JSON 序列化的节点图摘要（trace 与基准统计都读它，字段名固定）。"""
        counts = {status: 0 for status in NODE_STATUS}
        for node in self.nodes:
            counts[node.status] = counts.get(node.status, 0) + 1
        unfinished = self.unfinished()
        ready = self.ready_nodes()
        waiting_on_deps = sum(
            1
            for node in self.nodes
            if node.status == "pending" and self.unmet_dependencies(node.id)
        )
        dep_errors = self.validate_dependencies()
        return {
            "nodes": len(self.nodes),
            "done": counts["done"],
            "doing": counts["doing"],
            "pending": counts["pending"],
            "blocked": counts["blocked"],
            "with_acceptance": sum(1 for node in self.nodes if node.acceptance),
            "with_failed_checks": sum(1 for node in self.nodes if node.failed_checks),
            # 检查事实是「机器证据」：即使模型没给 requirement_ids，它一变就说明
            # 这一步真的推出了可验收的东西（不是只在改任务清单）。
            "requirements_hit": len(self.hit_requirements),
            "checks_judged": len(self.check_facts),
            "checks_failed": sum(1 for ok in self.check_facts.values() if not ok),
            "unfinished_ids": [node.id for node in unfinished][:8],
            "ready_ids": [node.id for node in ready][:8],
            "waiting_on_deps": waiting_on_deps,
            "dependency_errors": dep_errors[:4],
        }

    # ------------------------------------------------------------- 内部
    def _by_id(self) -> dict[str, TaskNode]:
        return {node.id: node for node in self.nodes}


def _requirements_by_id(state: Any) -> dict[str, Any]:
    pairs = (
        (str(getattr(req, "id", "") or ""), req)
        for req in (getattr(state, "requirements", None) or [])
    )
    return {req_id: req for req_id, req in pairs if req_id}


def _acceptance_for(requirement_ids: Sequence[str], requirements: dict[str, Any]) -> str:
    parts: list[str] = []
    for req_id in requirement_ids:
        req = requirements.get(req_id)
        if req is None:
            continue
        text = _clip(str(getattr(req, "acceptance", "") or "").strip(), 120)
        if not text:
            checks = getattr(req, "checks", None) or []
            if checks:
                text = f"可机检 {len(checks)} 条断言"
        if text and text not in parts:
            parts.append(text)
    return _clip("；".join(parts), 200)
