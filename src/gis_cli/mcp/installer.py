# -*- coding: utf-8 -*-
"""把 GISagent MCP Server 注册进常见 MCP 客户端配置（claude / cursor / codex）。

只做一件事：安全读取目标 JSON 配置，把 ``mcpServers[server_name]`` 合并进去，
**保留**已有的其他 server 与顶层键；``dry_run=True`` 只返回目标路径与合并后的
``mcpServers`` 片段，不写盘。
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any

SUPPORTED_MCP_CLIENTS: tuple[str, ...] = ("claude", "cursor", "codex")

#: 各客户端默认配置文件（Windows / POSIX 均落在用户主目录下）。
_DEFAULT_CONFIG_PATHS: dict[str, tuple[str, ...]] = {
    "claude": (".claude.json",),
    "cursor": (".cursor", "mcp.json"),
    "codex": (".codex", "mcp.json"),
}


def _default_config_path(client: str) -> Path:
    parts = _DEFAULT_CONFIG_PATHS[client]
    return Path.home().joinpath(*parts)


def build_client_entry(
    workspace: Path,
    *,
    python_executable: str | None = None,
    server_name: str = "gisagent",
) -> dict[str, Any]:
    """生成写入客户端配置的 server 条目（``server_name`` 仅用于调用方组织输出）。"""
    python = str(python_executable or sys.executable)
    resolved = Path(workspace).expanduser().resolve()
    return {
        "command": python,
        "args": [
            "-m",
            "gis_cli.agent.cli",
            "mcp",
            "serve",
            "--stdio",
            "--workspace",
            str(resolved),
        ],
        "env": {"PYTHONUTF8": "1"},
    }


def install_mcp_client_config(
    client: str,
    workspace: Path,
    *,
    config_path: Path | None = None,
    dry_run: bool = False,
    server_name: str = "gisagent",
    python_executable: str | None = None,
) -> dict[str, Any]:
    """合并写入 ``mcpServers[server_name]``；返回写入/干跑结果。

    已有配置不是合法 JSON 对象时抛 ``ValueError``，绝不静默覆盖用户文件。
    """
    name = str(client or "").strip().lower()
    if name not in SUPPORTED_MCP_CLIENTS:
        raise ValueError(
            f"不支持的 MCP 客户端: {client!r}（可选: {', '.join(SUPPORTED_MCP_CLIENTS)}）"
        )
    target = Path(config_path).expanduser() if config_path else _default_config_path(name)
    entry = build_client_entry(workspace, python_executable=python_executable, server_name=server_name)

    existing: dict[str, Any] = {}
    existed = target.is_file()
    if existed:
        try:
            loaded = json.loads(target.read_text(encoding="utf-8-sig"))
        except json.JSONDecodeError as exc:
            raise ValueError(f"目标配置不是合法 JSON，拒绝覆盖: {target}（{exc}）") from exc
        if not isinstance(loaded, dict):
            raise ValueError(f"目标配置顶层必须是 JSON 对象，拒绝覆盖: {target}")
        existing = loaded

    servers = existing.get("mcpServers")
    if not isinstance(servers, dict):
        servers = {}
    servers = dict(servers)
    servers[server_name] = entry
    merged = {**existing, "mcpServers": servers}

    if dry_run:
        return {
            "client": name,
            "config_path": str(target),
            "server_name": server_name,
            "entry": entry,
            "mcpServers": servers,
            "dry_run": True,
            "written": False,
        }

    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target.with_name(target.name + f".tmp.{os.getpid()}")
    try:
        tmp_path.write_text(json.dumps(merged, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        os.replace(tmp_path, target)
    finally:
        try:
            if tmp_path.exists():
                tmp_path.unlink()
        except OSError:
            pass

    return {
        "client": name,
        "config_path": str(target),
        "server_name": server_name,
        "entry": entry,
        "dry_run": False,
        "written": True,
        "created": not existed,
        "servers": sorted(servers),
    }


__all__ = [
    "SUPPORTED_MCP_CLIENTS",
    "build_client_entry",
    "install_mcp_client_config",
]
