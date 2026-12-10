# -*- coding: utf-8 -*-
"""create_map 描述瘦身（DAIR-495）。

``create_map`` 的工具描述每轮都进上下文，原来 1180 字里大半（分级渲染、叠加层、
版式微调、比例尺刻度、合规闸门）只有真出图时才用得上。现在描述只留
「做什么 + 4 个最常用参数 + 指针」，完整规则搬进技能 ``create-map``。

这里守三件事：
1. 描述确实短了（< 300 字符），且参数 schema 没被顺手改动；
2. 搬走的每一段都能在新位置（SKILL.md）读到——不许丢能力；
3. 技能真的能被发现，``read_file`` 读得到，系统提示里带它的路径。
"""

from __future__ import annotations

from pathlib import Path

import pytest

from gis_cli.engine.tools import EngineContext, build_default_registry
from gis_cli.skills.catalog import discover_skills, skills_prompt_section

REPO = Path(__file__).resolve().parents[1]
SKILL_FILE = REPO / "workspace" / "skills" / "create-map" / "SKILL.md"

#: 原长描述里每一段的标志句：搬走的内容必须能在 SKILL.md 里找到（逐段可追溯）。
MOVED_SECTIONS = [
    "同名可编辑 .aprx",              # 做什么 / 产出
    "cartography 源码",              # 「这些参数就是全部接口，别去读源码」
    "explicit_bounds",               # 分级渲染
    "`natural` / `interval`",
    "Purples",                       # 色带名
    "方向箭头",                       # 叠加层
    "x0/y0/x1/y1",
    "scale_bar.element_width_mm",     # 版式微调 overrides
    "条长(m)",                        # 比例尺刻度公式
    "scale_bar_not_round",
    "只改 divisions/units",           # 只改这两项不改每格刻度
    "不要带着未通过的版面去 finish",     # 硬约束
    "approval_number",                # 合规闸门
    "watermark",
    "audience=internal",
]


def _create_map():
    tool = build_default_registry().get("create_map")
    assert tool is not None
    return tool


# ------------------------------------------------------------------ 描述长度
def test_description_is_under_300_chars():
    """每轮都进上下文的那份描述必须 < 300 字符（实测原 1180）。"""
    description = _create_map().description
    assert len(description) < 300, f"create_map 描述 {len(description)} 字符，超过 300"


def test_description_keeps_what_to_do_params_and_pointer():
    """描述里要有：做什么 + 4 个最常用参数 + 指向技能的那一句。"""
    description = _create_map().description
    assert "出地图" in description
    for param in ("layers", "output_path", "title", "field"):
        assert param in description, f"最常用参数 {param} 没写进描述"
    assert "create-map" in description and "run_skill" in description


def test_parameter_schema_is_untouched():
    """只改 description：参数 schema 不许被顺手改动。"""
    parameters = _create_map().parameters
    assert parameters["required"] == ["layers", "output_path"]
    assert len(parameters["properties"]) == 26


# ------------------------------------------------------- 搬走的内容都能读到
@pytest.mark.parametrize("needle", MOVED_SECTIONS)
def test_every_moved_section_is_readable_in_skill(needle: str):
    text = SKILL_FILE.read_text(encoding="utf-8")
    assert needle in text, f"原描述里的「{needle}」在技能里找不到（能力被丢了）"


def test_skill_doc_is_substantially_longer_than_description():
    """搬走的正文不能比留下的描述还短（否则等于删掉了）。"""
    text = SKILL_FILE.read_text(encoding="utf-8")
    assert len(text) > 3 * len(_create_map().description)


# --------------------------------------------- 技能可发现 / 可读 / 提示带路径
def test_skill_is_discovered_for_a_benchmark_workspace():
    """基准工作区在仓库内 → 仓库自带的 workspace/skills 会被扫到。"""
    ws = REPO / "benchmark" / "runs" / "20990101_000000" / "demo" / "workspace"
    names = {item.name for item in discover_skills(ws, include_global=False)}
    assert "create-map" in names


def test_system_prompt_lists_skill_with_its_directory():
    """系统提示里要给出技能的目录路径（模型据此 read_file 也能读到）。"""
    ws = REPO / "benchmark" / "runs" / "20990101_000000" / "demo" / "workspace"
    section = skills_prompt_section(discover_skills(ws, include_global=False), max_skills=40)
    assert "create-map" in section
    assert str(SKILL_FILE.parent) in section


def test_read_file_reads_the_skill():
    """指针上写的读法（read_file 技能目录下的 SKILL.md）必须真的能读。"""
    registry = build_default_registry()
    ctx = EngineContext(workspace=REPO)
    observation = registry.execute(
        "read_file",
        {"path": "workspace/skills/create-map/SKILL.md"},
        ctx,
    )
    assert observation.ok is True, observation.summary
    assert "条长(m)" in observation.data["text"]
