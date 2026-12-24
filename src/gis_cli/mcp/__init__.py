# -*- coding: utf-8 -*-
"""GISagent MCP 包（纯标准库 stdio JSON-RPC 2.0 Server + 外部 Client 桥接）。

惰性导出：仅访问 ``gis_cli.mcp`` 属性时才导入协议层/服务端/安装器/客户端，
``import gis_cli.mcp`` 本身零第三方依赖、零副作用。
"""

from __future__ import annotations

from typing import Any

__all__ = [
    "MCPServer",
    "create_mcp_server",
    "EXPOSED_MCP_TOOLS",
    "install_mcp_client_config",
    "MCPServerConfig",
    "StdioMCPClient",
    "MCPClientManager",
    "load_mcp_server_configs",
]

_SERVER_EXPORTS = {"MCPServer", "create_mcp_server", "EXPOSED_MCP_TOOLS"}
_CLIENT_EXPORTS = {
    "MCPServerConfig",
    "StdioMCPClient",
    "MCPClientManager",
    "load_mcp_server_configs",
}


def __getattr__(name: str) -> Any:
    if name in _SERVER_EXPORTS:
        from . import server

        return getattr(server, name)
    if name == "install_mcp_client_config":
        from .installer import install_mcp_client_config

        return install_mcp_client_config
    if name in _CLIENT_EXPORTS:
        from . import client

        return getattr(client, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
