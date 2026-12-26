# -*- coding: utf-8 -*-
"""按轮记账「这一轮有没有产出新证据」（S4-A / DAIR-463）。

轮次不是花在“做事”上，而是花在“原地打磨”上：DAIR-455 的 4a 案例 120 轮里
``finish`` 调用 0 次，产物早已合格却一直重做，直到撞 ``max_turns``。
要打断这种空转，先得让 loop 知道「这轮到底有没有新东西」——这就是本模块。

本模块**只记账、不决策**：``AgentLoop`` 读到 ``stalled`` 后最多往对话里注入
一条提示，不改 ``Observation.ok``、不 break、不碰状态机语义。

「新证据」只算**交付物**：路径集合差会把「同一张图换个名字再导一遍」当成进展
（DAIR-466 task4a 实测：85 个新路径里 25 个是 ``_mig2.jpg`` / ``tmp_v3_210740.aprx``
这类临时件，16 轮的「新证据」只有临时件，stall 被反复清零）。所以下面有一组
可配置的忽略规则：``output/`` 下的下划线临时件、``tmp*`` 临时件、重出副本
（``_new`` / ``_copy``）与带时间戳的副本都不算新证据。
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence

from .state import Observation, TaskState

#: 连续多少轮没有新证据算「空转」
STALL_ROUNDS = 2

#: 默认「不算新证据」的路径规则（正则，作用于 ``output/`` 之后的相对路径）。
#: 依据 DAIR-466 真 run 的 85 个产物路径：``_mig2..15.jpg`` / ``_test_raster.*`` /
#: ``_build_*.aprx`` / ``tmp_kde/*.tif`` / ``mig_export_205701.aprx`` /
#: ``分布中心迁移_new.aprx``。规则只认「明显是过程件」的形状，正常交付物
#: （``output/result_data.gdb/kde_1982_1986``、``output/成果图/密度_1982_1986.jpg``）
#: 一个都不匹配。
DEFAULT_IGNORE_PATTERNS: tuple[str, ...] = (
    # 任一路径段以 _ / . 开头：_mig2.jpg、成果图/_test_raster.aprx、.~tmp
    r"(?:^|/)[_.]",
    # 临时目录 / 临时件：tmp_kde/kde_1982-1986.tif、tmp_v3_210740.aprx
    r"(?:^|/)(?:tmp|temp|scratch)(?:$|[/_.\-])",
    # 过程后缀：.tmp / .bak / .pkl / .log / .lock / .part / .swp
    r"\.(?:tmp|bak|pkl|log|lock|part|swp)$",
    # 重出副本：分布中心迁移_new.aprx、kde_1982_1986_copy.jpg
    r"[_\-](?:new|copy|old|test|tmp|bak|diag|probe)(?:\.[^./]+)?$",
    # 带时间戳的重出图副本：mig_export_205701.aprx、密度_1997_2001_210336.aprx
    # 只认「时分秒」形状（6 位、小时 00-23），所以 kde_1982_1986 这类期号不会被误伤。
    r"[_\-][0-2]\d[0-5]\d[0-5]\d(?:[_\-.]|$)",
)


def is_noise_artifact(
    path: str, patterns: Sequence[str] = DEFAULT_IGNORE_PATTERNS
) -> bool:
    """这个产物路径是否属于「过程件」（不进新证据账本）。"""
    relative = _relative_for_rules(path)
    if not relative:
        return False
    return any(re.search(pattern, relative, re.IGNORECASE) for pattern in patterns)


def _relative_for_rules(path: str) -> str:
    """取 ``output/`` 之后的相对路径（没有就只留文件名）。

    绝对路径里工作区目录名可能是 ``_bench`` / ``tmp`` 之类，按整条路径匹配会把
    所有产物都判成噪音，所以只判 ``output/`` 以下这一段。
    """
    text = str(path or "").replace("\\", "/").strip()
    lowered = text.lower()
    marker = "/output/"
    index = lowered.rfind(marker)
    if index >= 0:
        return text[index + len(marker) :]
    if lowered.startswith("output/"):
        return text[len("output/") :]
    return text.rsplit("/", 1)[-1]


@dataclass(frozen=True)
class TurnEvidence:
    """一轮的「新证据」指纹：全为 0 且没调 finish = 这一轮什么都没推进。"""

    turn: int
    new_artifacts: int = 0
    updated_artifacts: int = 0
    ok_executions: int = 0
    checked_delta: int = 0
    tasklist_changes: int = 0
    finish_called: bool = False
    #: 本轮新增但被判成过程件的路径数（只进 trace，不参与「有没有进展」）。
    ignored_artifacts: int = 0
    #: 计入「探索预算」的新代码成功执行次数（DAIR-569 复验 P0：只读侦查在预算内算证据）。
    exploration_credits: int = 0

    @property
    def productive(self) -> bool:
        return bool(
            self.new_artifacts
            or self.updated_artifacts
            or self.ok_executions
            or self.checked_delta
            or self.tasklist_changes
            or self.finish_called
            or self.exploration_credits
        )


class ProgressLedger:
    """每轮结束记一次新证据；连续 ``STALL_ROUNDS`` 轮无新证据即 ``stalled``。"""

    def __init__(
        self,
        extra_ignore_patterns: Iterable[str] = (),
        *,
        use_default_patterns: bool = True,
        exploration_budget: int = 35,
    ) -> None:
        self.turn = 0
        self.stalled = False
        #: 连续无新证据的轮数（出现新证据就清零）
        self.stalled_rounds = 0
        #: 进入 stalled 时的可读原因（未 stalled 时为空）
        self.reason = ""
        self._history: list[TurnEvidence] = []
        #: 只记**交付物**路径；过程件另存（用于统计本轮新增了多少噪音）。
        self._artifacts: set[str] = set()
        self._ignored: set[str] = set()
        #: 项目/任务级规则追加在默认规则之后（``LoopConfig.progress_ignore_patterns``）；
        #: ``use_default_patterns=False`` 时整套换掉默认表（默认规则误伤某类交付物时用）。
        self._ignore: tuple[str, ...] = (
            (tuple(DEFAULT_IGNORE_PATTERNS) if use_default_patterns else ())
            + tuple(str(item) for item in extra_ignore_patterns if str(item or "").strip())
        )
        self._tasklist: dict[str, tuple[str, str, str]] = {}
        #: 本次 stall 是否已经提示过（恢复后再次 stall 会重新允许提示）
        self._prompted = False
        #: 探索预算（DAIR-569 复验 P0）：每个「有真实进展」的周期内，最多把这么多次
        #: 「新代码 + 执行成功 + 无产物」的只读侦查计为证据。它不改变熔断阈值
        #: （仍是连续 ``stalled_rounds >= stall_abort_rounds`` 才熔断），只避免
        #: 长侦查链后的第一次重复/失败代码立刻触发熔断。
        self._exploration_budget = max(0, int(exploration_budget))
        self._exploration_left = self._exploration_budget

    # ------------------------------------------------------------- 记账
    def observe(
        self,
        turn: int,
        observations: Sequence[Observation] | None,
        state: TaskState | Any,
        *,
        finish_called: bool = False,
        novel_executions: int = 0,
        updated_artifacts: int = 0,
    ) -> TurnEvidence:
        """记下第 ``turn`` 轮的新证据，返回这一轮的指纹。

        ``finish_called`` 由调用方传：``Observation`` 不带工具名，光看观察
        分不出「finish 被调用了」还是「某个工具产出了同样的数据」。
        ``novel_executions`` 同样是调用方算的：本轮「首次出现的代码 + 执行成功」
        次数。只读侦查没有产物，光看 ``Observation`` 认不出来；预算内计为证据，
        预算耗尽后不再计（防「换个写法无限空转」）。
        ``updated_artifacts`` 由调用方算：本轮被新代码真实覆写更新（大小或 mtime 变化）
        的非噪音正式产物数量，视为真实进展并重置探索预算。
        """
        all_artifacts = _artifact_paths(state)
        ignored = {path for path in all_artifacts if is_noise_artifact(path, self._ignore)}
        artifacts = all_artifacts - ignored
        tasklist = _tasklist_signature(state)

        new_artifacts = len(artifacts - self._artifacts)
        updated_count = max(0, int(updated_artifacts or 0))
        ignored_artifacts = len(ignored - self._ignored)
        self._ignored = ignored
        tasklist_changes = sum(
            1 for key, value in tasklist.items() if self._tasklist.get(key) != value
        )
        # 清单里被删掉的条目也算变化（否则删光清单会被当成“什么都没发生”）。
        tasklist_changes += sum(1 for key in self._tasklist if key not in tasklist)
        self._artifacts = artifacts
        self._tasklist = tasklist

        ok_executions, checked_delta = _observation_evidence(observations, self._ignore)
        # 真实进展（产物/覆写更新/检查/清单/finish）重置探索预算；否则预算内的新代码侦查计为证据。
        real_progress = bool(
            new_artifacts
            or updated_count
            or ok_executions
            or checked_delta
            or tasklist_changes
            or finish_called
        )
        credits = 0
        if real_progress:
            self._exploration_left = self._exploration_budget
        elif novel_executions > 0 and self._exploration_left > 0:
            credits = min(int(novel_executions), self._exploration_left)
            self._exploration_left -= credits
        record = TurnEvidence(
            turn=int(turn),
            new_artifacts=new_artifacts,
            updated_artifacts=updated_count,
            ok_executions=ok_executions,
            checked_delta=checked_delta,
            tasklist_changes=tasklist_changes,
            finish_called=bool(finish_called),
            ignored_artifacts=ignored_artifacts,
            exploration_credits=credits,
        )
        self._history.append(record)
        self.turn = int(turn)

        if record.productive:
            self.stalled = False
            self.stalled_rounds = 0
            self.reason = ""
            self._prompted = False
        else:
            self.stalled_rounds += 1
            self.stalled = self.stalled_rounds >= STALL_ROUNDS
            self.reason = (
                f"连续 {self.stalled_rounds} 轮无新证据"
                f"（新产物 {record.new_artifacts} / 新增检查 {record.checked_delta} / "
                f"任务清单变化 {record.tasklist_changes} / finish {int(record.finish_called)}）"
                if self.stalled
                else ""
            )
        return record

    # ------------------------------------------------------------- 读出
    @property
    def progressed(self) -> bool:
        """最近一轮是否算「有新证据」（没有轮次记录时为假）。"""
        return bool(self._history and self._history[-1].productive)

    def summary(self) -> dict[str, Any]:
        """可 JSON 序列化的本轮账本（写 trace / 事件用，字段名保持稳定）。"""
        last = self._history[-1] if self._history else None
        return {
            "turn": int(self.turn),
            "stalled": bool(self.stalled),
            "stalled_rounds": int(self.stalled_rounds),
            "new_artifacts": int(last.new_artifacts) if last else 0,
            "updated_artifacts": int(last.updated_artifacts) if last else 0,
            "ignored_artifacts": int(last.ignored_artifacts) if last else 0,
            "checked_delta": int(last.checked_delta) if last else 0,
            "ok_executions": int(last.ok_executions) if last else 0,
            "tasklist_changes": int(last.tasklist_changes) if last else 0,
            "finish_called": bool(last.finish_called) if last else False,
            "exploration_credits": int(last.exploration_credits) if last else 0,
            "exploration_budget_left": int(self._exploration_left),
            "reason": self.reason,
        }

    def recent(self, rounds: int = STALL_ROUNDS) -> dict[str, int]:
        """最近 ``rounds`` 轮的合计（70% 预警拿它当事实，而不是只说“快没轮次了”）。"""
        window = self._history[-rounds:] if rounds > 0 else []
        return {
            "rounds": len(window),
            "new_artifacts": sum(item.new_artifacts for item in window),
            "checked_delta": sum(item.checked_delta for item in window),
        }

    def needs_stall_prompt(self) -> bool:
        """本次 stall 是否还没提示过（同一次 stall 只提示一次）。"""
        return bool(self.stalled and not self._prompted)

    def mark_stall_prompted(self) -> None:
        self._prompted = True


def _normalize_artifact_key(path: str, workspace: str = "") -> str:
    """将工作区内产物的绝对/相对路径统一为同一归一化键，避免同一文件因路径写法不同被重复计为新产物。"""
    text = str(path or "").strip().replace("\\", "/")
    if not text:
        return ""
    ws = str(workspace or "").strip().replace("\\", "/").rstrip("/")
    if ws:
        low_text = text.lower()
        low_ws = ws.lower()
        if low_text.startswith(low_ws + "/"):
            text = text[len(ws) + 1 :]
        else:
            try:
                ws_res = str(Path(workspace).resolve()).replace("\\", "/").rstrip("/")
                if low_text.startswith(ws_res.lower() + "/"):
                    text = text[len(ws_res) + 1 :]
            except Exception:
                pass
    return text.strip("/").lower()


def _artifact_paths(state: Any) -> set[str]:
    try:
        raw = list(getattr(state, "artifacts", None) or [])
    except TypeError:  # 状态对象坏了也不该把主循环带崩
        return set()
    ws = str(getattr(state, "workspace", "") or "")
    out: set[str] = set()
    for item in raw:
        if not item:
            continue
        key = _normalize_artifact_key(str(item), ws)
        if key:
            out.add(key)
    return out


def _tasklist_signature(state: Any) -> dict[str, tuple[str, str, str]]:
    signature: dict[str, tuple[str, str, str]] = {}
    for item in getattr(state, "tasklist", None) or []:
        key = str(getattr(item, "id", "") or getattr(item, "title", "") or "")
        if not key:
            continue
        signature[key] = (
            str(getattr(item, "status", "") or ""),
            str(getattr(item, "evidence", "") or ""),
            str(getattr(item, "detail", "") or ""),
        )
    return signature


def _observation_evidence(
    observations: Iterable[Observation] | None,
    ignore: Sequence[str] = DEFAULT_IGNORE_PATTERNS,
) -> tuple[int, int]:
    """``(ok 且产出交付物的次数, step_verdict 的 checked 合计)``。

    ``Observation`` 不带工具名，所以「执行类工具」只能按「ok 且产出**交付物**」来认：
    ``execute_code`` / ``run_recipe`` 是唯二会登记产物的路径。只产出临时件的那次
    执行不算证据——否则「反复出图」永远清零 stall（DAIR-466 实测 7/33 轮是这个原因）。
    """
    ok_executions = 0
    checked = 0
    for observation in observations or []:
        data = getattr(observation, "data", None)
        if isinstance(data, dict):
            verdict = data.get("step_verdict")
            if isinstance(verdict, dict):
                # 结论没变的重判（``rejudged``）不算新增检查：已判 false 的检查每一步
                # 都会重判一次（DAIR-473），全算进去的话账本永远有「新证据」、stall 失效。
                unchanged = len(verdict.get("rejudged") or [])
                checked += max(0, _as_int(verdict.get("checked")) - unchanged)
        produced = [str(item) for item in (getattr(observation, "artifacts", None) or []) if item]
        if getattr(observation, "ok", False) and any(
            not is_noise_artifact(path, ignore) for path in produced
        ):
            ok_executions += 1
    return ok_executions, checked


def _as_int(value: Any) -> int:
    try:
        return int(value or 0)
    except (TypeError, ValueError):
        return 0
