"""Agent CLI 命令行接口。

提供与 GIS Agent 交互的命令行界面。
"""

from __future__ import annotations

import json
import os
import sys
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator, Optional

try:
    import typer
    from rich.panel import Panel
    from rich.table import Table
    from rich.text import Text

except ImportError:
    print("缺少必要的依赖包。请运行: pip install typer rich")
    sys.exit(1)

# 旧引擎（plan-then-execute）已整体迁入 ``gis_cli.legacy`` 并从打包中排除。
# 这里只剩新引擎命令：chat / loop / reload-skills / benchmark-models。
#
# 历史：旧引擎曾在模块顶层 import，把 pydantic/langchain 整条链拉进来
# （实测 0.75s，占 import 总耗时 1.12s 的 67%）。现在那些命令已删除，
# 新引擎启动只剩自己的依赖。

# 控制台自适应：把代码页尽量切到 UTF-8，并让 Python 流与控制台实际编码一致。
# 踩过的坑：无条件强制 stdout=UTF-8 时，GBK 控制台会把 UTF-8 字节按 GBK 解码 → 整屏乱码。
try:
    from ..ui.console_env import configure_stdio as _configure_stdio

    _CONSOLE_INFO = _configure_stdio()
except Exception:  # pragma: no cover - 极端环境兜底
    _CONSOLE_INFO = {}
    for _stream in (sys.stdout, sys.stderr):
        try:
            _stream.reconfigure(errors="replace")  # type: ignore[attr-defined]
        except Exception:
            pass

# 子命令的输出去同一个工厂：裸 ``Console()`` 会绕过“默认不上色”的策略，在不解析
# ANSI 的窗口里打出 ``?[38;5;..m``（DAIR-312）。
from ..ui.theme import make_console as _make_console  # noqa: E402


# 创建 CLI 应用
app = typer.Typer(
    name="gis-agent",
    help="GIS Agent - AI 驱动的 GIS 工作流助手",
    add_completion=False
)

console = _make_console()








@contextmanager
def _profile_env(profile: Optional[str]) -> Iterator[None]:
    """在 ``build_engine`` 期间临时设置 ``GIS_AGENT_PROFILE``，结束后恢复原值。

    ``profile`` 为空时不触碰环境变量（保持原有 config/default 解析行为）。
    """
    if not profile:
        yield
        return
    previous = os.environ.get("GIS_AGENT_PROFILE")
    os.environ["GIS_AGENT_PROFILE"] = str(profile)
    try:
        yield
    finally:
        if previous is None:
            os.environ.pop("GIS_AGENT_PROFILE", None)
        else:
            os.environ["GIS_AGENT_PROFILE"] = previous


@contextmanager
def _permission_mode_env(permission_mode: Optional[str]) -> Iterator[None]:
    """在 ``build_engine`` 期间临时设置 ``GIS_PERMISSION_MODE``，结束后恢复原值。"""
    if not permission_mode:
        yield
        return
    previous = os.environ.get("GIS_PERMISSION_MODE")
    os.environ["GIS_PERMISSION_MODE"] = str(permission_mode)
    try:
        yield
    finally:
        if previous is None:
            os.environ.pop("GIS_PERMISSION_MODE", None)
        else:
            os.environ["GIS_PERMISSION_MODE"] = previous


@app.command()
def chat(
    message: str = typer.Argument(None, help="首条任务（可省略，进入后再输入）"),
    workspace: Optional[Path] = typer.Option(None, "--workspace", "-w", help="工作空间目录"),
    config: Optional[Path] = typer.Option(None, "--config", "-c", help="llm_config.json 路径"),
    theme: str = typer.Option("system", "--theme", help="配色：system（跟随终端）/ dark / light"),
    no_color: bool = typer.Option(False, "--no-color", help="纯文本模式：不输出颜色（默认在老终端就是纯文本）"),
    color: bool = typer.Option(False, "--color", help="强制上色（确认终端支持 ANSI 时用）"),
    max_turns: int = typer.Option(0, "--max-turns", help="单任务最大轮次（0 表示用配置默认值）"),
    refresh_catalog: bool = typer.Option(False, "--refresh-catalog/--no-refresh-catalog", help="启动时同步扫全数据目录（默认不扫：改由首个任务后台扫描，启动更快）"),
    continue_last: bool = typer.Option(False, "--continue/--no-continue", help="接续上一次会话"),
    resume: str = typer.Option("", "--resume", help="接续指定会话 id"),
    no_web: bool = typer.Option(False, "--no-web", help="不自动启动 Web 控制台（等价 GIS_NO_WEB=1）"),
    profile: Optional[str] = typer.Option(
        None, "--profile", help="算力档位：standard / verified_single / high_assurance（默认 standard）"
    ),
    permission_mode: Optional[str] = typer.Option(
        None, "--permission-mode", help="执行权限档位：read-only / ask / auto（默认 auto）"
    ),
):
    """交互式对话（新引擎）：工具动作/结果实时呈现，运行中可纠偏，Esc 中断。"""
    from .interactive import InteractiveChat

    _startup_envcheck(workspace)
    _autostart_web(workspace, disabled=no_web)
    chat_session = InteractiveChat(
        workspace=workspace,
        config=config,
        theme_mode=theme,
        no_color=no_color,
        color=color,
        max_turns=max_turns,
        refresh_catalog=refresh_catalog,
        resume_id=resume,
        continue_last=continue_last,
    )
    with _profile_env(profile), _permission_mode_env(permission_mode):
        code = chat_session.run(message or "")
    raise typer.Exit(code=code)






@app.command("init")
def init_cmd(
    directory: Path = typer.Argument(..., help="项目目录（不存在会自动创建）"),
):
    """初始化项目目录：建 <dir> 与 <dir>/workspace/{input,output,temp}。

    目录不存在会自动建（含多级父目录）；已存在的文件不覆盖，重复执行不报错。
    之后就能 ``cd <dir> && giscli chat``，数据丢进 ``workspace/input``。
    """
    from .workspace import WorkspaceManager

    target = directory.expanduser()
    if not target.is_absolute():
        target = Path.cwd() / target
    try:
        # 建目录复用 workspace.py 的那一套（WorkspaceManager._ensure_dirs），
        # 别再写第二份 input/output/temp 清单 —— 漏一个就是启动就报错。
        workspace = WorkspaceManager(target / "workspace").workspace_path
        # mkdir 成功 ≠ 可写：目录可能只有读权限，落一个探针文件才算数
        probe = workspace / "temp" / ".giscli_write_probe"
        probe.write_text("", encoding="utf-8")
        probe.unlink()
    except OSError as exc:
        console.print(Text(f"初始化失败：{target}", style="red"))
        console.print(Text(f"  {exc}", style="red"))
        raise typer.Exit(code=1)

    console.print(Text(f"已初始化: {target}", style="green"))
    console.print(Text(f"工作区:   {workspace}"))
    console.print(Text(f"下一步:   cd {target} && giscli chat"))
    raise typer.Exit(code=0)





def _load_benchmark_tasks(tasks_file: Path | None) -> list[str] | None:
    if tasks_file is None:
        return None
    if not tasks_file.exists():
        raise FileNotFoundError(f"tasks 文件不存在: {tasks_file}")

    text = tasks_file.read_text(encoding="utf-8").strip()
    if not text:
        return []

    if tasks_file.suffix.lower() == ".json":
        import json

        payload = json.loads(text)
        if isinstance(payload, list):
            return [str(x).strip() for x in payload if str(x).strip()]
        raise ValueError("JSON tasks 文件必须是字符串数组")

    lines = [line.strip() for line in text.splitlines()]
    return [line for line in lines if line and not line.startswith("#")]








@app.command("resume-run")
def resume_run_cmd(
    workspace: Optional[Path] = typer.Option(None, "--workspace", "-w", help="工作空间目录"),
    config: Optional[Path] = typer.Option(None, "--config", "-c", help="llm_config.json 路径"),
    dry_run: bool = typer.Option(False, "--dry-run", help="只看有没有可续的断点，不真的跑"),
):
    """从断点续跑上一次中断的任务（网关抖动 / 撞时限后不用从头再来）。

    读 ``.gis_agent/runs/<run_id>.json`` + 同名 ``.messages.json``：
    模型上下文、需求清单、产物都在，接着往下跑。
    """
    from ..engine.runner import build_engine

    ws = (workspace or Path.cwd()).resolve()
    bundle = build_engine(workspace=ws, config_path=config)
    try:
        found = bundle.loop.find_checkpoint()
        if found is None:
            console.print(
                Panel.fit(
                    "没有可续跑的断点。\n\n"
                    "只有这些状态能续：llm_unavailable / deadline_exceeded / max_turns / stopped / failed，"
                    "且需要 .gis_agent/runs/ 下有配套的 .messages.json（旧版本运行没存消息历史）。",
                    title="无可续断点",
                )
            )
            raise typer.Exit(code=1)
        state_path, _messages_path = found
        console.print(Panel.fit(f"断点: {state_path}", title="发现可续运行"))
        if dry_run:
            raise typer.Exit(code=0)
        state = bundle.loop.resume_from_checkpoint()
        console.print(
            Panel.fit(
                f"status={state.status}\nturns={state.turn}\n"
                f"artifacts={len(state.artifacts)}\n\n{state.final_summary or state.error}",
                title="续跑结束",
            )
        )
        raise typer.Exit(code=0 if state.status == "completed" else 1)
    finally:
        bundle.close()


@app.command("distill")
def distill_cmd(
    workspace: Optional[Path] = typer.Option(None, "--workspace", "-w", help="工作空间目录"),
    config: Optional[Path] = typer.Option(None, "--config", "-c", help="llm_config.json 路径"),
    run_id: str = typer.Option("", "--run", help="指定 run_id（默认取最近一次 completed）"),
    adopt: bool = typer.Option(False, "--adopt", help="采纳进 workspace/recipes/（下次自动加载）"),
    replay: bool = typer.Option(False, "--replay", help="回放验证：用默认参数在隔离目录重跑一遍"),
    verify: str = typer.Option("", "--verify", help="只回放已有候选（不重新蒸馏）；加 --adopt 采纳该候选"),
    list_only: bool = typer.Option(False, "--list", help="只看已有候选，不蒸馏"),
    reject: str = typer.Option("", "--reject", help="删除指定候选"),
):
    """把一次成功运行沉淀成可复用配方（候选 → 门禁 → 可选回放 → 可选采纳）。

    只有 ``completed`` 的运行才值得沉淀；蒸馏出的配方先进候选目录，
    默认不自动进配方库。
    """
    from ..engine.runner import build_engine
    from ..recipes.lifecycle import RecipeLifecycle

    ws = (workspace or Path.cwd()).resolve()
    bundle = build_engine(workspace=ws, config_path=config, refresh_catalog=False)
    try:
        lifecycle = RecipeLifecycle(bundle.recipes, ws, code_runner=bundle.code_runner)

        if list_only:
            rows = lifecycle.list_candidates()
            if not rows:
                console.print(Panel.fit("还没有候选配方。跑完一个任务后执行 `gis-agent distill`。", title="候选配方"))
                raise typer.Exit(code=0)
            table = Table(title="候选配方", show_lines=False)
            for col in ("id", "名称", "门禁", "来源"):
                table.add_column(col)
            for row in rows:
                table.add_row(
                    str(row.get("id", "")),
                    str(row.get("name", ""))[:28],
                    "通过" if row.get("gate_ok") else "未通过",
                    str(row.get("provenance", ""))[:24],
                )
            console.print(table)
            raise typer.Exit(code=0)

        if reject:
            ok = lifecycle.reject(reject)
            console.print(f"{'已删除候选' if ok else '没有这个候选'}: {reject}")
            raise typer.Exit(code=0 if ok else 1)

        if verify:
            console.print(f"回放验证候选 {verify}…")
            res = lifecycle.replay(verify)
            lines = [f"回放: {'通过' if res.ok else '未通过'}"]
            for check in res.checks:
                lines.append(f"  [{'OK ' if check.ok else 'FAIL'}] {check.name}: {check.detail[:90]}")
            for warn in res.warnings:
                lines.append(f"  [警告] {warn[:100]}")
            # `--verify X --adopt`：采纳**刚回放过的那一个**。不加这个组合，
            # 只能先 --verify 再 --adopt，而 --adopt 会重新蒸馏出一个新候选，
            # 等于“验的不是采的那个”（实测踩到：回放通过的没被采纳）。
            if adopt:
                if not res.ok:
                    lines.append("回放未通过，不予采纳")
                    console.print(Panel.fit("\n".join(lines), title="回放验证"))
                    raise typer.Exit(code=1)
                adopted_path, note = lifecycle.adopt(verify)
                if adopted_path is None:
                    lines.append(f"采纳失败：{note}")
                else:
                    lines.append(f"已采纳: {adopted_path}（{note}；下次 build_engine 自动加载）")
            console.print(Panel.fit("\n".join(lines), title="回放验证"))
            raise typer.Exit(code=0 if res.ok else 1)

        console.print(f"正在从 {run_id or '最近一次 completed 运行'} 蒸馏配方…")
        result = bundle.distill(run_id=run_id or None, replay=replay, adopt=adopt)

        if not result.get("ok") and not result.get("recipe"):
            console.print(Panel.fit(str(result.get("reason") or "蒸馏失败"), title="未能蒸馏"))
            raise typer.Exit(code=1)

        gate = result.get("gate") or {}
        lines = [f"配方: {result['recipe']['id']} — {result['recipe']['name']}",
                 f"参数: {len(result['recipe'].get('params') or {})} 个",
                 f"门禁: {'通过' if gate.get('ok') else '未通过'}"]
        for check in gate.get("checks") or []:
            lines.append(f"  [{'OK ' if check['ok'] else 'FAIL'}] {check['name']}: {check['detail'][:90]}")
        for warn in gate.get("warnings") or []:
            lines.append(f"  [警告] {warn[:100]}")
        for note in result.get("sanitized") or []:
            lines.append(f"  [净化] {note[:100]}")

        replay_result = result.get("replay")
        if replay_result:
            lines.append(f"回放: {'通过' if replay_result.get('ok') else '未通过'}")
            for check in replay_result.get("checks") or []:
                lines.append(f"  [{'OK ' if check['ok'] else 'FAIL'}] {check['name']}: {check['detail'][:90]}")

        lines.append(f"候选文件: {result.get('candidate')}")
        if result.get("adopted"):
            lines.append(f"已采纳: {result['adopted']}（下次 build_engine 自动加载）")
        elif gate.get("ok"):
            lines.append("下一步：`gis-agent distill --replay` 回放验证，`--adopt` 采纳入库")
        console.print(Panel.fit("\n".join(lines), title="配方蒸馏"))
        raise typer.Exit(code=0 if result.get("ok") else 1)
    finally:
        bundle.close()


@app.command("reload-skills")
def reload_skills_cmd(
    workspace: Optional[Path] = typer.Option(None, "--workspace", "-w", help="工作空间目录")
):
    """热重载 workspace/skills 下的 SKILL.md 技能。"""
    agent = create_agent(workspace=workspace, dry_run=True, llm_enabled=False)
    count = agent.reload_custom_skills()
    console.print(Panel.fit(
        f"[bold green]技能重载完成[/bold green]\n\n已加载自定义技能数量: [bold]{count}[/bold]",
        title="SKILL.md Hot Reload"
    ))


















@app.command("benchmark-models")
def benchmark_models(
    models: str = typer.Option(
        "gpt-4o-mini,claude-3-5-sonnet-20241022,Qwen/Qwen3.5-32B",
        "--models",
        help="逗号分隔模型列表",
    ),
    repeats: int = typer.Option(1, "--repeats", "-r", help="每个任务重复次数"),
    tasks_file: Optional[Path] = typer.Option(None, "--tasks-file", help="任务列表文件（txt/json）"),
    workspace: Optional[Path] = typer.Option(None, "--workspace", "-w", help="工作空间目录"),
    max_turns: int = typer.Option(30, "--max-turns", help="单任务最大轮次"),
):
    """跨模型基准：跑**真实引擎循环**，测任务是否真的做完。

    成功判据是**验收通过**，不是"产出了非空计划"——"计划对"与"做得对"
    是两回事，真正会翻车的是多轮工具调用、代码自修复、验收收敛。
    """
    from .evaluation import EngineModelBenchmark

    workspace_root = workspace or Path.cwd()
    selected_models = [m.strip() for m in models.split(",") if m.strip()]
    if not selected_models:
        console.print("[bold red]未提供有效模型列表[/bold red]")
        raise typer.Exit(code=1)

    tasks = _load_benchmark_tasks(tasks_file)
    out_dir = workspace_root / "workspace" / "output" / "evaluation"

    cfg_path = workspace_root / "config" / "llm_config.json"
    report = EngineModelBenchmark(
        output_dir=out_dir,
        models=selected_models,
        tasks=tasks,
        repeats=max(1, repeats),
        config_path=str(cfg_path) if cfg_path.exists() else None,
        max_turns=max_turns,
    ).run()

    lines = [
        "[bold green]跨模型评测完成[/bold green]",
        "",
        f"[bold]Models:[/bold] {', '.join(selected_models)}",
        f"[bold]Tasks:[/bold] {len(report.tasks)}",
        f"[bold]Repeats:[/bold] {report.repeats}",
        f"[bold]Success Rate Gap:[/bold] {report.success_rate_gap:.2%}",
        f"[bold]Max Parse Error Rate:[/bold] {report.max_parse_error_rate:.2%}",
    ]
    # 主指标：验收通过率（"完成"不等于"过验收"）
    for metric in report.model_metrics:
        lines.append(
            f"  {metric.model}: 验收 {metric.verify_pass_rate:.0%} · "
            f"完成 {metric.completed_rate:.0%} · "
            f"平均 {metric.avg_turns:.1f} 轮 · {metric.avg_tokens:.0f} tokens"
        )
    lines += [
        "",
        f"[bold]JSON 报告:[/bold] {report.report_path}",
        f"[bold]Markdown 报告:[/bold] {str(Path(report.report_path).with_suffix('.md'))}",
    ]
    console.print(Panel.fit("\n".join(lines), title=title))






def _engine_version() -> str:
    """版本号（与交互界面一致，见 ui.theme.engine_version）。"""
    try:
        from ..ui.theme import engine_version

        return engine_version()
    except Exception:
        return ""


def _run_engine_task(
    task: str,
    workspace: Optional[Path],
    config: Optional[Path],
    refresh_catalog: bool = True,
    max_turns: int = 0,
    theme_mode: str = "system",
    no_color: bool = False,
    color: bool = False,
    yes: bool = False,
    profile: Optional[str] = None,
    permission_mode: Optional[str] = None,
) -> int:
    """Run one task with the new observe-decide-act engine.

    渲染统一走 :mod:`gis_cli.ui`：启动横幅 → 计划卡 → 工具动作/结果（可折叠）→ 验收 → 结果卡片 + 状态行。

    ``yes``：不等人确认计划卡（仍会打印）。非 TTY 下自动等同于 ``yes``。
    """
    from ..engine.runner import build_engine
    from ..ui import events as ui_events
    from ..ui import render as ui_render
    from ..ui import theme as ui_theme
    from ..ui import wiring as ui_wiring
    from ..ui.plan_card import PlanGate, can_ask

    ui_console = ui_theme.make_console(theme_mode, no_color=no_color, color=True if color else None)
    ws = workspace or Path.cwd()
    # 引擎内部日志写文件，不再直接刷到终端（实测：网关报错会把整段 JSON 打屏）
    ui_logging = __import__("gis_cli.ui.logging_setup", fromlist=["setup_engine_logging"])
    ui_logging.setup_engine_logging(ws)
    tracker = ui_events.StatusTracker(workspace=str(ws))
    store = ui_render.ToolOutputStore()
    interrupt = {"requested": False}

    def _on_event(name: str, payload: dict) -> None:
        tracker.apply(name, payload)
        if name == "tool_result":
            summary = str((payload or {}).get("summary", ""))
            if len(summary) > 200:
                store.add(str((payload or {}).get("tool", "")), summary)
        unit = ui_events.to_unit(name, payload)
        if unit is None:
            return
        if unit.kind == "final":
            return  # 由结果卡片统一呈现
        elapsed = tracker.action_elapsed if name == "tool_result" else None
        ui_console.print(ui_render.render_unit(unit, elapsed=elapsed))

    # 计划卡闸门：TTY 且没加 --yes 才真的停下来等人（其余只打印）。
    # 判定必须在 ``status(Live)`` **之外**：Live 期间 ``sys.stdout`` 是 rich 的
    # ``FileProxy``，``isatty()`` 恒为 False，真终端也会被误判成非交互（DAIR-37）。
    interactive_ok = can_ask()
    with ui_console.status("[gis.dim]启动引擎（加载数据目录/内核）…[/]"):
        try:
            with _profile_env(profile), _permission_mode_env(permission_mode):
                bundle = build_engine(
                    workspace=ws,
                    config_path=config,
                    refresh_catalog=refresh_catalog,
                    on_event=_on_event,
                    # 计划卡闸门：TTY 且没加 --yes 才真的停下来等人（其余只打印）
                    plan_gate=PlanGate(interactive=interactive_ok and not yes),
                )
        except Exception as exc:
            ui_console.print(Panel.fit(str(exc), title="引擎启动失败", border_style="red"))
            return 1

    if max_turns:
        bundle.loop.config.max_turns = max_turns

    # 内核起不来时打一行提示（带 kernel.log 路径）；此前只写 engine.log（DAIR-320）
    runner = getattr(bundle, "code_runner", None)

    def _on_kernel_state(updated: Any) -> None:
        notice = str(getattr(updated, "kernel_notice", "") or "")
        if notice:
            ui_console.print(ui_render.render_unit(ui_events.RenderUnit("warn", notice)))

    if runner is not None and hasattr(runner, "on_kernel_state_change"):
        runner.on_kernel_state_change = _on_kernel_state

    counts = {}
    try:
        counts = bundle.catalog.counts() or {}
    except Exception:
        counts = {}
    catalog_text = "、".join(f"{kind} {n}" for kind, n in counts.items()) or "空"
    try:
        recipes_count = len(bundle.recipes.all())
    except Exception:
        recipes_count = 0

    tracker.model = getattr(bundle.llm.config, "model", "") or ""
    tracker.provider = getattr(bundle.llm.config, "api_base", "") or ""
    tracker.status = "running"

    ui_console.print(
        ui_render.banner(
            model=tracker.model,
            api_base=tracker.provider,
            workspace=str(ws),
            catalog=catalog_text,
            recipes=recipes_count,
            session_id=str(getattr(bundle.loop.state, "run_id", "") or ""),
            kernel=ui_wiring.kernel_state_label(getattr(bundle, "code_runner", None)),
            version=_engine_version(),
        )
    )
    # ``--refresh-catalog`` 扫描时就真起内核：那时钩子还没挂上，提示已备好在执行器里
    if runner is not None:
        _on_kernel_state(runner)

    try:
        state = bundle.loop.run(task)
    except KeyboardInterrupt:
        ui_console.print("[gis.warn]已中断（Ctrl+C）[/]")
        try:
            bundle.close()
        except Exception:
            pass
        return 130

    payload = state.to_dict() if hasattr(state, "to_dict") else dict(state)
    # 状态行兜底：即便 run_end 没发出（异常/中断路径），也以最终 state 为准
    tracker.turn = int(getattr(state, "turn", tracker.turn) or tracker.turn)
    tracker.status = str(getattr(state, "status", tracker.status) or tracker.status)
    tracker.current_action = ""
    if not tracker.finished_at:
        import time as _time

        tracker.finished_at = _time.monotonic()
    ui_console.print()
    ui_console.print(ui_render.result_card(payload))

    trace_path = getattr(getattr(bundle.loop, "recorder", None), "jsonl_path", "")
    if trace_path:
        ui_console.print(Text(f"追踪 {trace_path}", style="gis.dim"))
    if state.status == "awaiting_user":
        ui_console.print(Text("引擎在等待你的回答：补充信息后再次运行，或在对话模式里直接回复。", style="gis.warn"))
    ui_console.print(ui_render.footer_text(tracker, width=ui_console.width))

    bundle.close()
    if state.status == "cancelled":
        # 用户主动取消不是失败：按中断码返回，别让 CI 把它当成任务出错
        return 130
    return 0 if state.status == "completed" else 1


@app.command()
def loop(
    task: str = typer.Argument(..., help="任务描述（自然语言）"),
    workspace: Optional[Path] = typer.Option(None, "--workspace", "-w", help="工作空间目录"),
    config: Optional[Path] = typer.Option(None, "--config", "-c", help="llm_config.json 路径"),
    refresh_catalog: bool = typer.Option(True, "--refresh-catalog/--no-refresh-catalog", help="执行前增量刷新数据目录"),
    max_turns: int = typer.Option(0, "--max-turns", help="最大轮次（0 表示用配置默认值）"),
    theme: str = typer.Option("system", "--theme", help="配色：system（跟随终端）/ dark / light"),
    no_color: bool = typer.Option(False, "--no-color", help="关闭颜色（老终端或重定向到文件时用）"),
    yes: bool = typer.Option(False, "--yes", "-y", help="不等计划确认，直接开始（CI / 脚本用；计划卡照常打印）"),
    profile: Optional[str] = typer.Option(
        None, "--profile", help="算力档位：standard / verified_single / high_assurance（默认 standard）"
    ),
    permission_mode: Optional[str] = typer.Option(
        None, "--permission-mode", help="执行权限档位：read-only / ask / auto（默认 auto）"
    ),
):
    """使用新引擎（观察-决策-执行循环 + 代码自修复）执行 GIS 任务。"""
    _startup_envcheck(workspace)
    raise typer.Exit(
        code=_run_engine_task(
            task,
            workspace,
            config,
            refresh_catalog,
            max_turns,
            theme,
            no_color,
            yes=yes,
            profile=profile,
            permission_mode=permission_mode,
        )
    )


# === 环境自检（doctor） ===

#: 体检结果的展示标签。只有 ``fail`` 影响退出码。
_DOCTOR_STATUS = {
    "pass": ("通过", "green"),
    "warn": ("注意", "yellow"),
    "fail": ("失败", "red"),
    "skip": ("跳过", "dim"),
}


def _render_doctor(report, title: str = "环境自检") -> Table:
    """体检结果 → 表格。

    建议单独一列而不是拼进详情：详情里有路径，路径里可能出现 ``[]``，
    拼进 markup 会被 rich 当成标签吞掉。
    """
    table = Table(title=title, header_style="bold")
    table.add_column("检查", no_wrap=True)
    table.add_column("结果", no_wrap=True)
    table.add_column("详情", overflow="fold")
    table.add_column("建议", overflow="fold")
    for check in report.checks:
        label, style = _DOCTOR_STATUS.get(check.status, (check.status, "white"))
        table.add_row(check.id, f"[{style}]{label}[/]", check.detail, check.hint or "")
    return table


def _print_doctor_summary(report) -> None:
    style = "green" if report.ok else "red"
    console.print(Text(report.summary, style=style))
    console.print(Text(f"用时 {report.elapsed_seconds:.1f}s", style="dim"))


def _startup_envcheck(workspace: Optional[Path]) -> None:
    """启动时的轻量体检：**只在有问题时说话**。

    外行不会主动敲 ``doctor``，他们只会在第一次任务失败时看到一堆看不懂的报错；
    所以在 chat/loop 启动前先花约 0.6s 判一次"缺不缺"，缺了就用同一套人话报告
    说清楚。这里不做真实 arcpy 导入（本机实测 10.7s，不能加到每次启动上）。

    自检自身出错时静默放过：诊断工具不能拦住主流程。
    """
    try:
        from ..envcheck import run_startup_checks

        report = run_startup_checks(workspace=workspace)
    except Exception:
        return
    if report.ok:
        return
    console.print(_render_doctor(report, title="环境自检：发现问题，任务可能跑不起来"))
    console.print(
        Text(
            "完整检查：gis-agent doctor    装齐依赖：gis-agent doctor --fix-install",
            style="dim",
        )
    )


@app.command("doctor")
def doctor_cmd(
    as_json: bool = typer.Option(False, "--json", help="机器可读输出（CI 用）"),
    deep: bool = typer.Option(False, "--deep", help="额外跑持久内核启动检查（多花约 20 秒）"),
    fix_install: bool = typer.Option(
        False, "--fix-install", help="把本包装进探测到的 arcgispro-py3，然后重新体检"
    ),
):
    """双轨体检本机环境：零授权 OpenGeo 地理栈 + 可选 ArcGIS Pro / arcpy。

    退出码：0 全部 pass/warn（含无 Pro 但 OpenGeo + 核心依赖就绪）；1 有 fail；2 doctor 自己崩了。
    """
    from ..envcheck import fix_install as run_fix_install
    from ..envcheck import run_checks

    try:
        if fix_install:
            outcome = run_fix_install()
            if as_json:
                # stdout 只留 JSON 契约，人看的进度走 stderr
                typer.echo(outcome.detail, err=True)
                if outcome.output:
                    typer.echo(outcome.output, err=True)
            else:
                title = "安装依赖" if outcome.ok else "安装失败"
                console.print(Panel.fit(Text(outcome.detail), title=title))
                if outcome.output:
                    console.print(Text(outcome.output, style="dim"))
        report = run_checks(deep=deep)
    except Exception as exc:  # doctor 自身崩了 → 退出码 2，别伪装成"环境有问题"
        if as_json:
            typer.echo(
                json.dumps(
                    {"ok": False, "summary": f"doctor 自身崩溃：{exc}", "checks": []},
                    ensure_ascii=True,
                    indent=2,
                )
            )
        else:
            console.print(Panel.fit(Text(f"doctor 自身崩溃：{exc}"), title="自检失败"))
        raise typer.Exit(code=2)

    if as_json:
        # ensure_ascii=True：中文路径在 GBK 控制台会被替换成 ?，JSON 也就废了。
        typer.echo(json.dumps(report.to_dict(), ensure_ascii=True, indent=2))
    else:
        console.print(_render_doctor(report))
        _print_doctor_summary(report)
    raise typer.Exit(code=report.exit_code)


def _autostart_web(workspace: Optional[Path], disabled: bool = False) -> None:
    """chat 启动时顺手把 Web 控制台拉起来（无窗口、单实例）。

    失败只 warning：控制台是附加能力，端口/依赖/权限任何一项出问题都不能
    把对话拦下来。URL 里已经带 token，别再单独打印 key。
    """
    if disabled or os.environ.get("GIS_NO_WEB", "").strip() not in {"", "0"}:
        return
    try:
        from ..web.autostart import ensure_panel

        status = ensure_panel(Path(workspace or Path.cwd()), open_browser=True)
    except Exception as exc:  # noqa: BLE001 - 自动启动绝不能让 chat 起不来
        console.print(Text(f"Web 控制台未启动：{exc}", style="yellow"))
        return
    if status.ok:
        # soft_wrap：URL 带 64 位 token，被终端宽度折断就没法复制了
        console.print(f"控制台: {status.url}", soft_wrap=True)
    else:
        console.print(Text(f"Web 控制台未启动：{status.error}", style="yellow"))


def _default_web_workspace() -> Path:
    """没给 ``--workspace`` 时选一个「有 run 记录」的根目录。

    仓库约定是 cwd 为工作空间根、数据放 ``./workspace``（README 的
    ``gis-agent chat --workspace .\\workspace``）。控制台只读，所以先看
    cwd 自己有没有 traces，没有再看 ``cwd/workspace``，都没有才退回 cwd——
    否则在本仓根目录直接 ``gis-agent web`` 会打开一个空控制台。

    面板状态（``web.pid``）优先于 traces：``web --stop`` 要能找到正在跑的那个
    面板，而刚起的 workspace 可能还没有任何 run 记录。
    """
    cwd = Path.cwd()
    candidates = (cwd, cwd / "workspace")
    for candidate in candidates:
        if (candidate / ".gis_agent" / "web.pid").exists():
            return candidate
    for candidate in candidates:
        if (candidate / ".gis_agent" / "traces").is_dir():
            return candidate
    return cwd


@app.command("web")
def web_cmd(
    host: str = typer.Option("127.0.0.1", "--host", help="监听地址（默认只绑本机）"),
    port: int = typer.Option(8760, "--port", help="监听端口"),
    no_browser: bool = typer.Option(False, "--no-browser", help="不自动打开浏览器"),
    stop: bool = typer.Option(False, "--stop", help="停止后台运行的控制台后退出"),
    token: str = typer.Option("", "--token", help="指定访问 token（默认读取/生成 .gis_agent/web_token）"),
    workspace: Optional[Path] = typer.Option(None, "--workspace", "-w", help="工作空间目录"),
    config: Optional[Path] = typer.Option(None, "--config", "-c", help="llm_config.json 路径"),
):
    """启动只读 Web 控制台（trace / 数据目录 / 配置）；``--stop`` 停掉后台实例。"""
    if stop:
        from ..web.autostart import stop_panel

        # 不需要 uvicorn：停进程只读 workspace 的 pid 文件
        console.print(stop_panel(Path(workspace or _default_web_workspace())))
        raise typer.Exit(code=0)

    try:
        import uvicorn
    except ImportError:
        console.print("缺少 Web 依赖：pip install -e .[web]")
        raise typer.Exit(code=1)

    from ..ui.logging_setup import setup_engine_logging
    from ..web.app import create_app
    from ..web.autostart import read_panel_state, restore_panel_state, write_panel_state
    from ..web.security import load_or_create_token

    ws = (workspace or _default_web_workspace()).resolve()
    # 引擎日志落 ``<workspace>/.gis_agent/logs/engine.log``（照 ``run`` / ``chat``）。
    # 目录扫描与视口索引预热只写日志、不写界面，没有这一行整个会话连日志文件都不
    # 会出现（DAIR-397 真机：十来次 ``gis web`` 会话里 engine.log 压根不存在）。
    setup_engine_logging(ws)
    resolved_token = token or load_or_create_token(ws)
    browse_host = "127.0.0.1" if host in {"0.0.0.0", "::"} else host
    url = f"http://{browse_host}:{port}/?token={resolved_token}"
    console.print(f"工作空间: {ws}")
    console.print(f"控制台: {url}")
    if not no_browser:
        import threading
        import webbrowser

        threading.Timer(1.0, lambda: webbrowser.open(url)).start()

    # 落 pid/port：自启路径（autostart._start）本来就写，手动起的实例也得写，
    # 否则 ``web --stop`` 找不到它而端口还在听（DAIR-270）。
    # uvicorn 是「先跑 lifespan startup、再 bind」，所以只能在这一步写；端口被占
    # 启动失败时由 restore_panel_state 把上一个活着的实例的记录写回去（DAIR-271 P1）。
    previous = read_panel_state(ws)
    write_panel_state(ws, os.getpid(), port)
    try:
        uvicorn.run(
            create_app(ws, token=resolved_token, config_path=config),
            host=host,
            port=port,
        )
    finally:
        restore_panel_state(ws, os.getpid(), previous)


# === MCP 服务端（P3-1：纯标准库 stdio JSON-RPC 2.0） ===
mcp_app = typer.Typer(name="mcp", help="MCP 服务端与客户端工具")
app.add_typer(mcp_app, name="mcp")


@mcp_app.command("serve")
def mcp_serve_cmd(
    workspace: Optional[Path] = typer.Option(None, "--workspace", "-w", help="工作空间目录"),
    stdio: bool = typer.Option(True, "--stdio/--no-stdio", help="stdio JSON-RPC 传输（默认开启）"),
    config: Optional[Path] = typer.Option(None, "--config", "-c", help="llm_config.json 路径（预留）"),
):
    """启动 MCP stdio 服务端：stdout 只输出合法 JSON-RPC，诊断日志走 stderr。"""
    if not stdio:
        typer.echo("mcp serve 仅支持 --stdio 传输", err=True)
        raise typer.Exit(code=2)
    # MCP stdio 协议要求 UTF-8 与 LF：覆盖 cli import 时按控制台代码页做的流配置。
    try:
        sys.stdin.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[union-attr]
    except Exception:
        pass
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="strict", newline="\n")  # type: ignore[union-attr]
    except Exception:
        pass
    try:
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")  # type: ignore[union-attr]
    except Exception:
        pass
    ws = (workspace or Path.cwd()).expanduser().resolve()
    from ..mcp.server import create_mcp_server

    server = create_mcp_server(ws, config_path=config)
    try:
        code = server.serve_stdio()
    finally:
        server.close()
    raise typer.Exit(code=code)


@mcp_app.command("list-tools")
def mcp_list_tools_cmd(
    as_json: bool = typer.Option(False, "--as-json", "--json", help="机器可读 JSON 输出"),
):
    """列出 MCP Server 暴露的 6 个受控工具（绝不暴露 execute_code）。"""
    from ..mcp.server import list_tool_schemas

    tools = list_tool_schemas()
    if as_json:
        typer.echo(json.dumps({"tools": tools}, ensure_ascii=True, indent=2))
        raise typer.Exit(code=0)
    table = Table(title="MCP 工具（6 个受控工具，绝不暴露 execute_code）", header_style="bold")
    table.add_column("工具", no_wrap=True)
    table.add_column("只读", no_wrap=True)
    table.add_column("说明", overflow="fold")
    for tool in tools:
        read_only = bool((tool.get("annotations") or {}).get("readOnlyHint"))
        table.add_row(tool["name"], "是" if read_only else "否", tool["description"])
    console.print(table)
    raise typer.Exit(code=0)


@mcp_app.command("install")
def mcp_install_cmd(
    client: str = typer.Argument(..., help="MCP 客户端：claude / cursor / codex"),
    workspace: Optional[Path] = typer.Option(None, "--workspace", "-w", help="工作空间目录"),
    config_path: Optional[Path] = typer.Option(None, "--config-path", help="自定义客户端配置文件路径"),
    dry_run: bool = typer.Option(False, "--dry-run", help="只预览合并结果，不写盘"),
):
    """把 GISagent MCP Server 合并进客户端配置（保留已有其他 server）。"""
    from ..mcp.installer import install_mcp_client_config

    ws = (workspace or Path.cwd()).expanduser().resolve()
    try:
        result = install_mcp_client_config(client, ws, config_path=config_path, dry_run=dry_run)
    except ValueError as exc:
        typer.echo(f"安装失败：{exc}", err=True)
        raise typer.Exit(code=1)
    typer.echo(json.dumps(result, ensure_ascii=True, indent=2))
    raise typer.Exit(code=0)


@mcp_app.command("status")
def mcp_status_cmd(
    workspace: Optional[Path] = typer.Option(None, "--workspace", "-w", help="工作空间目录"),
    config: Optional[Path] = typer.Option(None, "--config", "-c", help="mcp_servers.json 路径"),
    as_json: bool = typer.Option(False, "--json", help="机器可读 JSON 输出"),
):
    """列出已配置的外部 MCP server 名称、只读策略与连通状态。"""
    from ..mcp.client import MCPClientManager, load_mcp_server_configs

    ws = (workspace or Path.cwd()).expanduser().resolve()
    configs = load_mcp_server_configs(ws, config_path=config)
    manager = MCPClientManager(configs)
    try:
        manager.discover_tools()
        rows = manager.status()
    finally:
        manager.close()
    if as_json:
        typer.echo(json.dumps({"workspace": str(ws), "servers": rows}, ensure_ascii=True, indent=2))
        raise typer.Exit(code=0)
    if not rows:
        typer.echo("未配置外部 MCP server（config/mcp_servers.json 不存在或为空）")
        raise typer.Exit(code=0)
    table = Table(title="外部 MCP Server 状态", header_style="bold")
    table.add_column("名称", no_wrap=True)
    table.add_column("只读策略", no_wrap=True)
    table.add_column("连通", no_wrap=True)
    table.add_column("工具数", no_wrap=True)
    table.add_column("熔断", no_wrap=True)
    table.add_column("说明", overflow="fold")
    for row in rows:
        policy = "只读" if row["readonly_only"] else "可写"
        if row["readonly_only"] and row["allowed_write_tools"]:
            policy += f"(白名单 {len(row['allowed_write_tools'])})"
        table.add_row(
            str(row["name"]),
            policy,
            "是" if row["connected"] else "否",
            str(row["tool_count"]),
            "是" if row["circuit_open"] else "否",
            str(row["last_error"] or row["command"]),
        )
    console.print(table)
    raise typer.Exit(code=0)


@mcp_app.command("ping")
def mcp_ping_cmd(
    server_name: str = typer.Argument(..., help="外部 MCP server 名称"),
    workspace: Optional[Path] = typer.Option(None, "--workspace", "-w", help="工作空间目录"),
    config: Optional[Path] = typer.Option(None, "--config", "-c", help="mcp_servers.json 路径"),
):
    """单次连接并 ping 指定外部 MCP server，返回工具数与耗时。"""
    import time

    from ..mcp.client import StdioMCPClient, load_mcp_server_configs

    ws = (workspace or Path.cwd()).expanduser().resolve()
    configs = load_mcp_server_configs(ws, config_path=config)
    cfg = next((item for item in configs if item.name == server_name), None)
    if cfg is None:
        available = ", ".join(item.name for item in configs) or "无"
        typer.echo(f"未找到外部 MCP server: {server_name}（已配置: {available}）", err=True)
        raise typer.Exit(code=1)
    started = time.perf_counter()
    client = StdioMCPClient(cfg)
    ok = False
    tool_names: list[str] = []
    error = ""
    try:
        client.connect()
        ok = client.ping()
        if ok:
            tools = client.list_tools()
            tool_names = [str(item.get("name")) for item in tools if item.get("name")]
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
    finally:
        client.close()
    elapsed_ms = int((time.perf_counter() - started) * 1000)
    payload = {
        "server": cfg.name,
        "ok": bool(ok),
        "tool_count": len(tool_names),
        "tools": tool_names,
        "elapsed_ms": elapsed_ms,
    }
    if error:
        payload["error"] = error
    typer.echo(json.dumps(payload, ensure_ascii=True, indent=2))
    raise typer.Exit(code=0 if ok else 1)


# === 统一扩展包管理（P5-2b：gispack） ===
pack_app = typer.Typer(name="pack", help="GIS 配方/模板/技能扩展包管理")
app.add_typer(pack_app, name="pack")


def _pack_fail(prefix: str, exc: Exception, as_json: bool) -> None:
    if as_json:
        typer.echo(json.dumps({"ok": False, "error": str(exc)}, ensure_ascii=True, indent=2))
    else:
        typer.echo(f"{prefix}：{exc}", err=True)
    raise typer.Exit(code=1)


@pack_app.command("init")
def pack_init_cmd(
    directory: Path = typer.Argument(..., help="扩展包目标目录"),
    name: str = typer.Option(..., "--name", "-n", help="扩展包名称"),
    description: str = typer.Option("", "--description", "-d", help="扩展包描述"),
    author: str = typer.Option("", "--author", help="作者"),
    as_json: bool = typer.Option(False, "--json", help="机器可读 JSON 输出"),
):
    """生成最小合法 gispack.yaml 与示例配方/模板/SKILL.md 目录骨架。"""
    from ..packs.manager import init_pack_scaffold
    from ..packs.schema import PACK_MANIFEST_NAME, PackError

    try:
        pack_root = init_pack_scaffold(directory, name=name, description=description, author=author)
    except PackError as exc:
        _pack_fail("初始化扩展包失败", exc, as_json)
    payload = {"ok": True, "name": name, "path": str(pack_root), "manifest": str(pack_root / PACK_MANIFEST_NAME)}
    if as_json:
        typer.echo(json.dumps(payload, ensure_ascii=True, indent=2))
    else:
        console.print(Text(f"已创建扩展包骨架: {pack_root}", style="green"))
    raise typer.Exit(code=0)


@pack_app.command("validate")
def pack_validate_cmd(
    path: Path = typer.Argument(..., help="扩展包目录或 .gispack.zip 归档路径"),
    workspace: Optional[Path] = typer.Option(None, "--workspace", "-w", help="可选工作空间目录"),
    as_json: bool = typer.Option(False, "--json", help="机器可读 JSON 输出"),
):
    """执行扩展包静态门禁校验（schema / sha256 / 密钥 / 配方 / 模板 / SKILL.md）。"""
    from ..packs.manager import validate_pack

    result = validate_pack(path, workspace=workspace)
    if as_json:
        typer.echo(json.dumps(result.to_dict(), ensure_ascii=True, indent=2))
        raise typer.Exit(code=0 if result.ok else 1)
    table = Table(title="扩展包校验结果", header_style="bold")
    for col in ("检查项", "结果", "详情"):
        table.add_column(col, no_wrap=(col != "详情"), overflow="fold")
    for item in result.checks:
        table.add_row(str(item["name"]), "[green]通过[/]" if item["ok"] else "[red]失败[/]", str(item["detail"]))
    console.print(table)
    for warn in result.warnings:
        console.print(Text(f"警告: {warn}", style="yellow"))
    console.print(Text("扩展包校验通过" if result.ok else f"校验未通过（{len(result.errors)} 项错误）", style="green" if result.ok else "red"))
    raise typer.Exit(code=0 if result.ok else 1)


@pack_app.command("build")
def pack_build_cmd(
    src_dir: Path = typer.Argument(..., help="扩展包源码目录"),
    out: Path = typer.Option(..., "--out", "-o", help="输出 .gispack.zip 归档路径"),
    as_json: bool = typer.Option(False, "--json", help="机器可读 JSON 输出"),
):
    """校验源目录并构建带 sha256 的确定性 .gispack.zip 归档。"""
    from ..packs.manager import build_pack_archive
    from ..packs.schema import PackError

    try:
        result = build_pack_archive(src_dir, out)
    except PackError as exc:
        _pack_fail("打包失败", exc, as_json)
    if as_json:
        typer.echo(json.dumps(result, ensure_ascii=True, indent=2))
    else:
        console.print(Text(f"已打包 {result['name']}@{result['version']} -> {result['archive']}（{result['file_count']} 个文件）", style="green"))
    raise typer.Exit(code=0)


@pack_app.command("install")
def pack_install_cmd(
    source: Path = typer.Argument(..., help="扩展包目录或 .gispack.zip 归档路径"),
    workspace: Optional[Path] = typer.Option(None, "--workspace", "-w", help="工作空间目录"),
    force: bool = typer.Option(False, "--force", "-f", help="覆盖已安装的同名包或冲突文件"),
    as_json: bool = typer.Option(False, "--json", help="机器可读 JSON 输出"),
):
    """校验并将扩展包安装到工作区（配方 / 模板 / 技能安装即生效）。"""
    from ..packs.manager import install_pack
    from ..packs.schema import PackError

    ws = (workspace or Path.cwd()).expanduser().resolve()
    try:
        result = install_pack(source, ws, force=force)
    except PackError as exc:
        _pack_fail("安装失败", exc, as_json)
    if as_json:
        typer.echo(json.dumps(result, ensure_ascii=True, indent=2))
    else:
        console.print(Text(f"已安装 {result['name']}@{result['version']} 到 {result['workspace']}", style="green"))
    raise typer.Exit(code=0)


@pack_app.command("list")
def pack_list_cmd(
    workspace: Optional[Path] = typer.Option(None, "--workspace", "-w", help="工作空间目录"),
    as_json: bool = typer.Option(False, "--json", help="机器可读 JSON 输出"),
):
    """列出工作区已安装的扩展包。"""
    from ..packs.manager import list_installed_packs
    from ..packs.schema import PackError

    ws = (workspace or Path.cwd()).expanduser().resolve()
    try:
        packs = list_installed_packs(ws)
    except PackError as exc:
        _pack_fail("读取扩展包列表失败", exc, as_json)
    if as_json:
        typer.echo(json.dumps({"workspace": str(ws), "packs": packs}, ensure_ascii=True, indent=2))
        raise typer.Exit(code=0)
    if not packs:
        typer.echo("工作区尚未安装任何扩展包")
        raise typer.Exit(code=0)
    table = Table(title="已安装扩展包", header_style="bold")
    for col in ("名称", "版本", "构件", "说明"):
        table.add_column(col, no_wrap=(col != "说明"), overflow="fold")
    for item in packs:
        cnt = f"配方 {len(item.get('recipes') or [])} / 模板 {len(item.get('templates') or [])} / 技能 {len(item.get('skills') or [])}"
        table.add_row(str(item.get("name", "")), str(item.get("version", "")), cnt, str(item.get("description", "")))
    console.print(table)
    raise typer.Exit(code=0)


@pack_app.command("remove")
def pack_remove_cmd(
    pack_name: str = typer.Argument(..., help="待卸载的扩展包名称"),
    workspace: Optional[Path] = typer.Option(None, "--workspace", "-w", help="工作空间目录"),
    as_json: bool = typer.Option(False, "--json", help="机器可读 JSON 输出"),
):
    """安全卸载工作区中指定的扩展包（不误删用户自有文件）。"""
    from ..packs.manager import remove_pack
    from ..packs.schema import PackError

    ws = (workspace or Path.cwd()).expanduser().resolve()
    try:
        result = remove_pack(pack_name, ws)
    except PackError as exc:
        _pack_fail("卸载失败", exc, as_json)
    if as_json:
        typer.echo(json.dumps(result, ensure_ascii=True, indent=2))
    else:
        console.print(Text(f"已卸载 {result['name']}（移除 {len(result['removed_files'])} 个文件）", style="green"))
    raise typer.Exit(code=0)


def main():
    """主入口。"""
    argv = sys.argv[1:]
    # ``--new-window`` 必须在 typer 之前摘掉：它要能出现在任何子命令前后，
    # 又不能混进各子命令的业务选项里（见 agent/launcher.py 的说明）。
    from .launcher import NEW_WINDOW_FLAG, relaunch

    if NEW_WINDOW_FLAG in argv:
        raise SystemExit(relaunch(argv))
    # 产品名：gis_cli.boot 会设 GISCLI_PROG=giscli（不设的话 --help 里会写成
    # "python -m gis_cli.agent.cli"）；gis-agent 这个兼容别名不设，保持原样。
    app(prog_name=os.environ.get("GISCLI_PROG") or None)


if __name__ == "__main__":
    main()
