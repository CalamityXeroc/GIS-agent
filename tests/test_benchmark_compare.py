# -*- coding: utf-8 -*-
"""``benchmark/compare.py`` 的口径自检（DAIR-542）。

只测纯逻辑：公平性闸门、输入集合、模型取证、矩阵聚合。
**不跑 harness、不跑 arcpy** —— 真跑的证据在 ``benchmark/reports/compare_*``。
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_REPO / "benchmark"))
sys.path.insert(0, str(_REPO / "src"))

import compare  # noqa: E402  (benchmark/compare.py)

TASKS = _REPO / "benchmark" / "tasks"


def _task(name: str) -> dict:
    return compare.runner.load_task(TASKS / f"{name}.yaml")


def _record(**overrides):
    base = {
        "task": "t",
        "group": "gisagent",
        "run": 1,
        "status": "completed",
        "harness_status": "completed",
        "strict_success": False,
        "silent_wrong": True,
        "included": True,
        "invalid_reasons": [],
        "assertions": [],
        "assertions_passed": 4,
        "assertions_total": 5,
        "wall_seconds": 12.0,
        "model_proof": {"ok": True, "source": "trace", "weak": False},
        "tokens": None,
        "artifacts": 3,
        "failure_class": "assertion_red",
        "workspace": None,
        "log": None,
        "report": None,
        "kill": None,
        "zombie": None,
        "cmd": [],
    }
    base.update(overrides)
    return base


# --------------------------------------------------------------- 输入集合 / 闸门


def test_expected_inputs_covers_shapefile_sidecars():
    expected = compare.expected_inputs(_task("am_task1a_projection"))
    assert "county.shp" in expected
    # 少一个 .dbf 就是坏数据，sidecar 必须算在「应有的输入」里
    assert {"county.dbf", "county.shx", "county.prj"} <= expected


def test_fairness_reasons_clean_workspace_is_empty(tmp_path):
    project = tmp_path / "proj"
    workspace = project / "workspace"
    (workspace / "input").mkdir(parents=True)
    task = _task("am_task1a_projection")
    for name in compare.expected_inputs(task):
        (workspace / "input" / name).write_text("x", encoding="utf-8")
    assert compare.fairness_reasons(project, workspace, task) == []


def test_fairness_reasons_flags_planted_agents_md(tmp_path):
    project = tmp_path / "proj"
    workspace = project / "workspace"
    (workspace / "input").mkdir(parents=True)
    task = {"inputs": []}
    assert compare.fairness_reasons(project, workspace, task) == []
    (project / "AGENTS.md").write_text("毒饵", encoding="utf-8")
    reasons = compare.fairness_reasons(project, workspace, task)
    assert any("AGENTS.md" in reason for reason in reasons)


def test_fairness_reasons_flags_missing_and_extra_inputs(tmp_path):
    project = tmp_path / "proj"
    workspace = project / "workspace"
    (workspace / "input").mkdir(parents=True)
    task = _task("map_baseline_chart_cjk")
    reasons = compare.fairness_reasons(project, workspace, task)
    assert any(reason.startswith("输入缺失") for reason in reasons)
    for name in compare.expected_inputs(task):
        (workspace / "input" / name).write_text("x", encoding="utf-8")
    (workspace / "input" / "多出来的.csv").write_text("x", encoding="utf-8")
    reasons = compare.fairness_reasons(project, workspace, task)
    assert any(reason.startswith("输入多出") for reason in reasons)


def test_sibling_visible_flags_flat_layout(tmp_path):
    """DAIR-544 的旧布局：兄弟 run 就在项目目录上方两层。"""
    task_id = "trap_null_stats_rank_blind"
    mine = tmp_path / "ws" / f"{task_id}__codex__r1" / task_id
    other = tmp_path / "ws" / f"{task_id}__gisagent__r1" / task_id
    mine.mkdir(parents=True)
    other.mkdir(parents=True)
    hits = compare.sibling_visible(mine)
    assert any("__gisagent__r1" in hit for hit in hits)


def test_sibling_visible_clean_in_isolated_layout(tmp_path):
    """DAIR-545 的新布局：`ws/<key>/project/<task_id>`，兄弟 run 在 3 层之外。"""
    task_id = "trap_null_stats_rank_blind"
    mine = tmp_path / "ws" / f"{task_id}__codex__r1" / "project" / task_id
    mine.mkdir(parents=True)
    (tmp_path / "ws" / f"{task_id}__gisagent__r1").mkdir(parents=True)
    assert compare.sibling_visible(mine) == []
    # 把兄弟 run 放进本次 run 自己的根目录（旧越界路径的等价位置）→ 必须命中
    (mine.parents[1] / f"{task_id}__pi__r1").mkdir()
    hits = compare.sibling_visible(mine)
    assert any("__pi__r1" in hit for hit in hits)


def test_fairness_reasons_flags_sibling_visible(tmp_path):
    task_id = "trap_null_stats_rank_blind"
    project = tmp_path / "ws" / f"{task_id}__codex__r1" / "project" / task_id
    workspace = project / "workspace"
    (workspace / "input").mkdir(parents=True)
    task = {"inputs": []}
    assert compare.fairness_reasons(project, workspace, task) == []
    (project.parent / f"{task_id}__gisagent__r1").mkdir()
    reasons = compare.fairness_reasons(project, workspace, task)
    assert any(reason.startswith("sibling_visible") for reason in reasons)


# ------------------------------------------------------------------ harness 命令


def test_codex_prompt_goes_through_stdin(tmp_path, monkeypatch):
    """codex 的 prompt 不许再拼进 argv：`.cmd` shim 会把它截到第 1 行（DAIR-545）。"""
    monkeypatch.setenv("CODEX_BIN", "codex")
    task = {"id": "trap_null_stats_rank_blind", "prompt": "第一行\n第二行\n第三行"}
    workspace = tmp_path / "proj" / "ws"
    workspace.mkdir(parents=True)
    cfg = {"model": "deepseek-v4.1-flash", "api_base": "http://127.0.0.1:8789/v1", "api_key": "k"}
    cmd, _env, _cwd, stdin_text = compare.harness_command(
        "codex", task=task, workspace=workspace, run_dir=tmp_path / "run", cfg=cfg
    )
    assert cmd[-1] == "-"
    assert task["prompt"] not in cmd
    assert stdin_text == task["prompt"]


# --------------------------------------------------------------------- 模型取证


def test_gateway_records_filters_by_window(tmp_path, monkeypatch):
    usage = tmp_path / "usage.jsonl"
    rows = [
        {"at": 100.0, "model": "a", "system_sha": "sha-aaa"},
        {"at": 200.0, "model": "b", "system_sha": "sha-bbb"},
        {"at": 900.0, "model": "c", "system_sha": "sha-ccc"},
    ]
    usage.write_text("\n".join(json.dumps(row) for row in rows), encoding="utf-8")
    monkeypatch.setattr(compare, "GATEWAY_USAGE", usage)
    got = compare.gateway_records(150.0, 250.0)
    assert [item["model"] for item in got] == ["b"]


def test_model_proof_flags_fallback_from_harness_selfreport(tmp_path, monkeypatch):
    monkeypatch.setattr(compare, "gateway_records", lambda start, end: [])
    log = json.dumps({"type": "message_start", "message": {"model": "glm-5.2"}})
    proof = compare.collect_model_proof(
        "pi",
        expected="deepseek-v4.1-flash",
        workspace=tmp_path,
        report=None,
        log_text=log,
        started_at=0.0,
        ended_at=1.0,
    )
    assert proof["fallback"] is True
    assert proof["ok"] is False


def test_model_proof_no_proof_when_nothing_found(tmp_path, monkeypatch):
    monkeypatch.setattr(compare, "gateway_records", lambda start, end: [])
    proof = compare.collect_model_proof(
        "codex",
        expected="deepseek-v4.1-flash",
        workspace=tmp_path,
        report=None,
        log_text="",
        started_at=0.0,
        ended_at=1.0,
    )
    assert proof["no_proof"] is True
    assert proof["ok"] is False


def test_model_proof_prefers_attributed_gateway_records(tmp_path, monkeypatch):
    rows = [
        {"model": "deepseek-v4.1-flash", "system_sha": "802cc6a3", "iso": None},
        {"model": "glm-5.2", "system_sha": "deadbeef", "iso": None},
    ]
    monkeypatch.setattr(compare, "gateway_records", lambda start, end: rows)
    proof = compare.collect_model_proof(
        "codex",
        expected="deepseek-v4.1-flash",
        workspace=tmp_path,
        report=None,
        log_text="",
        started_at=0.0,
        ended_at=1.0,
    )
    assert proof["ok"] is True
    assert proof["weak"] is False  # 按 system_sha 认领到了本组记录
    # 别的 agent 的流量不进 sources、也不作废（网关是共享的）
    assert proof["sources"]["gateway"] == ["deepseek-v4.1-flash"]
    assert proof["foreign_models"] == []


# ----------------------------------------------------------------------- 矩阵


def test_aggregate_marks_denominator_mismatch():
    rows = compare.aggregate(
        [
            _record(assertions_total=5),
            _record(assertions_total=6, run=2),
        ]
    )
    assert rows[0]["denominator_mismatch"] is True


def test_wall_clock_n1_is_observation_only():
    assert "仅观测" in compare._fmt_wall([12.3])
    assert "中位" in compare._fmt_wall([1.0, 2.0, 3.0])


def test_matrix_two_groups_share_denominator(tmp_path):
    records = [
        _record(group="gisagent"),
        _record(group="pi", model_proof={"ok": True, "source": "gateway", "weak": False}),
    ]
    path = compare.write_matrix(
        out_dir=tmp_path,
        records=records,
        cfg={"model": "deepseek-v4.1-flash", "api_base": "http://127.0.0.1:8789/v1"},
        budget=600,
        runs=1,
        head="deadbeef",
        started_at="2026-12-08 19:00:00",
    )
    text = path.read_text(encoding="utf-8")
    table = [line for line in text.splitlines() if line.startswith("| `t` |")][:2]  # 结论表在前
    assert len(table) == 2
    assert all("4/5" in line for line in table)


def test_invalid_run_is_excluded_from_conclusion_table(tmp_path):
    records = [
        _record(status="invalid", included=False, invalid_reasons=["工作目录存在禁用条目 AGENTS.md"]),
    ]
    path = compare.write_matrix(
        out_dir=tmp_path,
        records=records,
        cfg={"model": "deepseek-v4.1-flash", "api_base": "http://127.0.0.1:8789/v1"},
        budget=60,
        runs=1,
        head="deadbeef",
        started_at="2026-12-08 19:00:00",
    )
    text = path.read_text(encoding="utf-8")
    assert "工作目录存在禁用条目 AGENTS.md" in text
    conclusion = [line for line in text.splitlines() if line.startswith("| `t` | gisagent |")]
    assert conclusion and "—" in conclusion[0]


def test_fairness_reasons_flags_repo_visible(tmp_path, monkeypatch):
    """blind 任务的答案键在仓库里：工作区在仓库内 → 该 run 不成立（DAIR-545 实测）。"""
    repo = tmp_path / "GIS_CLI"
    monkeypatch.setattr(compare, "REPO", repo)
    project = repo / "benchmark" / "reports" / "cmp" / "ws" / "k__codex__r1" / "project" / "t"
    workspace = project / "workspace"
    (workspace / "input").mkdir(parents=True)
    task = {"inputs": []}
    reasons = compare.fairness_reasons(project, workspace, task)
    assert any(reason.startswith("repo_visible") for reason in reasons)
    outside = tmp_path / "out" / "ws" / "k__codex__r1" / "project" / "t"
    (outside / "workspace" / "input").mkdir(parents=True)
    assert compare.fairness_reasons(outside, outside / "workspace", task) == []


def test_clean_env_drops_repo_path(monkeypatch, tmp_path):
    """环境里不能把仓库位置递给 harness（DAIR-545：codex 靠 PWD 找到答案键）。"""
    repo = tmp_path / "GIS_CLI"
    monkeypatch.setattr(compare, "REPO", repo)
    monkeypatch.setenv("PWD", str(repo))
    monkeypatch.setenv("OLDPWD", "/e/BST_lab")
    monkeypatch.setenv("VIRTUAL_ENV", str(repo / ".venv"))
    monkeypatch.setenv("PYTHONPATH", str(repo / "src"))
    monkeypatch.setenv("all_proxy", "socks5://127.0.0.1:1080")
    monkeypatch.setenv(
        "PATH", "C:/Windows" + os.pathsep + str(repo / "scripts") + os.pathsep + "E:/Node"
    )
    monkeypatch.setenv("all_proxy", "socks5://127.0.0.1:1080")
    env = compare.clean_env()
    for name in ("PWD", "OLDPWD", "VIRTUAL_ENV", "PYTHONPATH", "all_proxy"):
        assert name not in env
    # PATH 保留（harness 靠它找 node/python），但里面指向仓库的段要去掉
    segments = env["PATH"].split(os.pathsep)
    assert "C:/Windows" in segments and "E:/Node" in segments
    assert all(str(repo).lower() not in segment.lower() for segment in segments)


def test_clean_env_keeps_loopback_direct(monkeypatch):
    """系统代理开着时，httpx 会回落到**注册表**代理，把 127.0.0.1 的网关也劫走 → 502
    （DAIR-550：只 pop HTTP(S)_PROXY 不够，必须显式给 NO_PROXY）。"""
    monkeypatch.setenv("HTTP_PROXY", "http://127.0.0.1:33210")
    monkeypatch.setenv("https_proxy", "http://127.0.0.1:33210")
    monkeypatch.setenv("NO_PROXY", "example.com")
    env = compare.clean_env()
    assert "HTTP_PROXY" not in env and "https_proxy" not in env
    # 大小写两份都给：子进程只认其中一种写法时也要直连
    assert env["NO_PROXY"] == env["no_proxy"] == compare.LOOPBACK_NO_PROXY
    assert {"127.0.0.1", "localhost"} <= set(env["NO_PROXY"].split(","))
