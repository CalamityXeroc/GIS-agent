# -*- coding: utf-8 -*-
"""持久内核里打开 .aprx 必须被拒（DAIR-470）。

DAIR-469 真 run（`79612dc4`）：3 次 ``execute_code`` 吃掉 69% 墙钟，全部是
持久内核里 ``arcpy.mp.ArcGISProject(...)`` 打开 .aprx。``error_memory`` 早在
seq 88 就写了「第二次打开会挂死且中断无效」，但只是一条 hint，模型照旧接着用
（seq 146/179/195）。这里验的是「跑之前就拒、不进内核」。
"""

from __future__ import annotations

from gis_cli.engine.tools import (
    EngineContext,
    _aprx_open_in_code,
    aprx_open_violation,
    build_default_registry,
)


class _SpyRunner:
    """内核替身：被调用就算失败（禁止路径不该走到这里）。"""

    def __init__(self) -> None:
        self.codes: list[str] = []

    def run(self, code, timeout=None, workspace=None):
        self.codes.append(code)
        raise AssertionError("禁止路径不该进内核")


def test_detects_the_three_shapes_of_aprx_open():
    assert _aprx_open_in_code("p = arcpy.mp.ArcGISProject(r'output/a.aprx')")
    assert _aprx_open_in_code("from arcpy import mp\np = mp.ArcGISProject(x)")
    assert _aprx_open_in_code("from arcpy.mp import ArcGISProject\np = ArcGISProject(x)")
    # 只取属性引用（没当场调用）也一样危险：下一次执行仍会打开工程
    assert _aprx_open_in_code("open_it = arcpy.mp.ArcGISProject")


def test_comments_and_strings_do_not_trip_the_guard():
    """注释/字符串里提到它不算 —— 否则“改用 create_map”这类说明性代码也会被拦。"""
    assert _aprx_open_in_code("# 不要用 arcpy.mp.ArcGISProject 打开工程\nprint(1)") is None
    assert _aprx_open_in_code('hint = "arcpy.mp.ArcGISProject(x)"\nprint(hint)') is None
    assert aprx_open_violation("import arcpy\narcpy.management.Buffer(a, b, '100 Meters')") is None


def test_execute_code_refuses_before_entering_the_kernel(tmp_path):
    runner = _SpyRunner()
    registry = build_default_registry()
    ctx = EngineContext(workspace=tmp_path, code_runner=runner)

    obs = registry.execute(
        "execute_code",
        {
            "code": (
                "import arcpy\n"
                "p = arcpy.mp.ArcGISProject(r'output/x.aprx')\n"
                "set_result({'ok': True})"
            ),
            "description": "打开工程检查版面",
        },
        ctx,
    )

    assert obs.ok is False
    assert (obs.error or {}).get("type") == "ApRxOpenInKernel"
    assert runner.codes == [], "拒绝路径不许进内核"
    hint = obs.hint or ""
    assert "check_map_project" in hint
    assert "create_map" in hint
    assert "verify_map_aprx.py" in hint


def test_repair_rewrite_is_also_refused_before_kernel():
    """修复重跑走的是 ``code_runner``，绕开了 execute_code 那道门 —— 这里也必须拦住。"""
    import json
    from types import SimpleNamespace

    from gis_cli.engine.repair import CodeRepairer
    from gis_cli.engine.state import Observation

    class _Runner:
        def __init__(self) -> None:
            self.codes: list[str] = []

        def run(self, code, timeout=None, workspace=None):
            self.codes.append(code)
            raise AssertionError("禁止路径不该进内核")

    class _Llm:
        def chat(self, *a, **kw):
            code = "import arcpy\narcpy.mp.ArcGISProject('x.aprx')"
            return SimpleNamespace(content=json.dumps({"thought": "t", "code": code}))

    runner = _Runner()
    obs, _, attempts = CodeRepairer(llm_client=_Llm(), code_runner=runner, max_attempts=1).run(
        intent="d",
        code="x",
        observation=Observation(
            ok=False, summary="fail", error={"type": "ApRxOpenInKernel", "message": "m"}
        ),
        timeout=10.0,
    )

    assert runner.codes == [], "修复重跑也不许进内核"
    assert obs.ok is False
    assert (obs.error or {}).get("type") == "ApRxOpenInKernel"
    assert attempts and attempts[0].ok is False
