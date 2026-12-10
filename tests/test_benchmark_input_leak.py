# -*- coding: utf-8 -*-
"""blind 任务输入 sidecar 的仓库路径泄漏（DAIR-547）。

DAIR-545 回跑里 codex 从 `animal_points.shp.xml` 的 ArcGIS 元数据读到
`E:\\BST_lab\\GIS_CLI\\benchmark\\runs\\…`，顺着它摸到仓库、读了带 `assertions:` 的
任务 yaml —— 那一格作废。两侧各测一条：

- `runner.prepare_workspace()` 拷 `.shp.xml` / `.qmd` 时洗掉仓库路径（二进制 sidecar 不动）；
- `compare.input_leaks_repo()` 在起进程前拦住「input/ 文本文件含仓库路径」。

不跑 arcpy、不起 harness、不联网。
"""

from __future__ import annotations

import sys
import xml.etree.ElementTree as ET
from pathlib import Path

_REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_REPO / "benchmark"))
sys.path.insert(0, str(_REPO / "src"))

import compare  # noqa: E402  (benchmark/compare.py)
import runner  # noqa: E402  (benchmark/runner.py)

#: 模拟 ArcGIS 元数据：lineage 里的绝对路径 + `<linkage>` 的盘符共享写法。
_LEAK_XML = (
    '<metadata xml:lang="zh"><Esri><DataProperties><lineage>'
    "<Process>CreateFeatureclass {abs_path}\\benchmark\\runs\\20260922_152144\\x.gdb animal_points</Process>"
    "</lineage><itemProps><itemLocation>"
    "<linkage>file://\\\\HOST\\{share_path}\\benchmark\\runs\\x.shp</linkage>"
    "</itemLocation></itemProps></DataProperties></Esri></metadata>"
)


def _fake_repo(tmp_path: Path, monkeypatch) -> Path:
    """把 `runner.REPO` / `compare.REPO` 指到一个临时「仓库」上。"""
    repo = tmp_path / "GIS_CLI"
    (repo / "benchmark").mkdir(parents=True)
    monkeypatch.setattr(runner, "REPO", repo)
    monkeypatch.setattr(compare, "REPO", repo)
    return repo


def _shapefile(repo: Path) -> Path:
    """在假仓库里造一组 shapefile（.shp/.dbf 二进制、.prj 文本、.shp.xml 带泄漏）。"""
    src_dir = repo / "workspace" / "input" / "第14届真题数据"
    src_dir.mkdir(parents=True)
    shp = src_dir / "animal_points.shp"
    shp.write_bytes(b"\x00\x00\x27\x0a\x00\x00\x00\x00")  # 二进制占位
    (src_dir / "animal_points.dbf").write_bytes(b"\x03\x19\x00\x00" + b"\x00" * 16)
    (src_dir / "animal_points.prj").write_text('PROJCS["WGS_1984_UTM_Zone_10N"]', encoding="utf-8")
    drive, _, tail = str(repo).partition(":\\")
    (src_dir / "animal_points.shp.xml").write_text(
        _LEAK_XML.format(abs_path=str(repo), share_path=f"{drive}$\\{tail}"),
        encoding="utf-8",
    )
    # `.qmd` 在本仓是 QGIS 元数据 **XML**（`<!DOCTYPE qgis …>`，如 `中国_省.qmd`），
    # 与 `.shp.xml` 一样会被标记串洗成非法 XML。
    (src_dir / "animal_points.qmd").write_text(
        "<!DOCTYPE qgis>\n<qgis><datasource>"
        f"{repo}\\benchmark\\runs\\x.shp"
        "</datasource></qgis>",
        encoding="utf-8",
    )
    return shp


def test_prepare_workspace_scrubs_repo_path_from_sidecar(tmp_path, monkeypatch):
    repo = _fake_repo(tmp_path, monkeypatch)
    shp = _shapefile(repo)
    task = {"id": "t", "inputs": [{"source": str(shp.relative_to(repo)).replace("\\", "/")}]}

    ws = runner.prepare_workspace(task, tmp_path / "run", carry=False)

    text = (ws / "input" / "animal_points.shp.xml").read_text(encoding="utf-8")
    assert runner.REDACTED_PATH in text
    for token in runner.repo_path_tokens():
        assert token not in text, f"仓库路径没洗掉: {token}"
    assert repo.parent.name not in text  # 上级目录也算泄漏（能一层层翻到仓库）
    # 占位符不能是标记串：`<redacted>` 插进元素文本就会让 `.shp.xml` 变成 mismatched tag
    # （DAIR-548 打回的那条 P0）。`.qmd`（本仓是 QGIS XML）同一条断言覆盖。
    qmd = (ws / "input" / "animal_points.qmd").read_text(encoding="utf-8")
    assert runner.REDACTED_PATH in qmd
    ET.fromstring((ws / "input" / "animal_points.shp.xml").read_bytes())
    ET.fromstring(qmd)


def test_prepare_workspace_leaves_binary_sidecars_byte_identical(tmp_path, monkeypatch):
    """只动文本 sidecar：`.shp/.dbf/.prj` 改了会坏数据。"""
    repo = _fake_repo(tmp_path, monkeypatch)
    shp = _shapefile(repo)
    task = {"id": "t", "inputs": [{"source": str(shp.relative_to(repo)).replace("\\", "/")}]}

    ws = runner.prepare_workspace(task, tmp_path / "run", carry=False)

    for name in ("animal_points.shp", "animal_points.dbf", "animal_points.prj"):
        assert (ws / "input" / name).read_bytes() == (shp.parent / name).read_bytes()


def test_scrub_keeps_expected_input_set_identical(tmp_path, monkeypatch):
    """`_SHAPEFILE_SIDECARS` 与 `compare.expected_inputs()` 共用清单：洗内容不改文件集合。"""
    repo = _fake_repo(tmp_path, monkeypatch)
    shp = _shapefile(repo)
    task = {"id": "t", "inputs": [{"source": str(shp.relative_to(repo)).replace("\\", "/")}]}

    ws = runner.prepare_workspace(task, tmp_path / "run", carry=False)

    assert compare.actual_inputs(ws) == compare.expected_inputs(task)


def test_fairness_reasons_flags_input_leaks_repo(tmp_path, monkeypatch):
    repo = _fake_repo(tmp_path, monkeypatch)
    project = tmp_path / "out" / "ws" / "t__codex__r1" / "project" / "t"
    workspace = project / "workspace"
    (workspace / "input").mkdir(parents=True)
    task = {"inputs": []}
    leaked = workspace / "input" / "animal_points.shp.xml"

    leaked.write_text(f"<Process>{repo}\\benchmark\\runs\\x.gdb</Process>", encoding="utf-8")
    reasons = compare.fairness_reasons(project, workspace, task)
    assert any(reason.startswith("input_leaks_repo") for reason in reasons)
    assert "animal_points.shp.xml" in " ".join(reasons)

    leaked.write_text(f"<Process>{runner.REDACTED_PATH}\\benchmark\\runs\\x.gdb</Process>", encoding="utf-8")
    reasons = compare.fairness_reasons(project, workspace, task)
    assert not [r for r in reasons if r.startswith("input_leaks_repo")]


def test_input_leaks_repo_skips_binary(tmp_path, monkeypatch):
    """`.dbf` 里出现路径字节是常态（属性值里带路径），不能因此把整批判 invalid。"""
    repo = _fake_repo(tmp_path, monkeypatch)
    workspace = tmp_path / "ws" / "workspace"
    (workspace / "input").mkdir(parents=True)
    (workspace / "input" / "animal_points.dbf").write_bytes(
        b"\x03\x19\x00\x00" + str(repo).encode("utf-8") + b"\x00\x00"
    )

    assert compare.input_leaks_repo(workspace) == []
