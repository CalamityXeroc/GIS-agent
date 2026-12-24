# -*- coding: utf-8 -*-
"""MCP stdio JSON-RPC 2.0 编解码与错误码（纯标准库，零额外依赖）。

本模块同时服务本单的 MCP Server（``gis_cli.mcp.server``）与下游 P3-2 的
MCP Client：协议层只做「一行 JSON = 一条消息」的 newline-delimited JSON-RPC
编解码、标准错误码与 MCP ``CallToolResult`` 组装，不碰任何业务状态。
"""

from __future__ import annotations

import json
from typing import Any, Mapping

#: 本服务端默认宣告的 MCP 协议版本（2024-11-05 起为官方 stdio 规范）。
MCP_PROTOCOL_VERSION = "2024-11-05"
#: 协商时接受的客户端版本：客户端要什么就回什么，未知版本回落默认值。
SUPPORTED_PROTOCOL_VERSIONS: tuple[str, ...] = (
    "2024-11-05",
    "2025-03-26",
    "2025-06-18",
)

#: JSON-RPC 2.0 标准错误码。
PARSE_ERROR = -32700
INVALID_REQUEST = -32600
METHOD_NOT_FOUND = -32601
INVALID_PARAMS = -32602
INTERNAL_ERROR = -32603

#: ``format_tool_result`` 的 text 内容上限（structuredContent 始终完整）。
_TEXT_LIMIT = 12000


class JSONRPCError(Exception):
    """JSON-RPC 2.0 错误，携带标准错误码与可选 data。"""

    def __init__(self, code: int, message: str, data: Any = None) -> None:
        super().__init__(str(message))
        self.code = int(code)
        self.message = str(message)
        self.data = data

    def to_error(self) -> dict[str, Any]:
        payload: dict[str, Any] = {"code": self.code, "message": self.message}
        if self.data is not None:
            payload["data"] = self.data
        return payload


def encode_message(payload: Mapping[str, Any]) -> str:
    """编码为单行 UTF-8 JSON + ``\\n``（MCP stdio newline-delimited JSON-RPC）。"""
    text = json.dumps(dict(payload), ensure_ascii=False, separators=(",", ":"), default=str)
    return text.replace("\r", "\\r").replace("\n", "\\n") + "\n"


def decode_message(line: str) -> dict[str, Any]:
    """解码一行 JSON-RPC 消息；畸形 JSON / 非对象抛 :class:`JSONRPCError`。"""
    if not isinstance(line, str):
        raise JSONRPCError(PARSE_ERROR, "Parse error: message must be text")
    text = line.strip()
    if not text:
        raise JSONRPCError(PARSE_ERROR, "Parse error: empty message")
    try:
        payload = json.loads(text)
    except json.JSONDecodeError as exc:
        raise JSONRPCError(PARSE_ERROR, f"Parse error: {exc.msg}") from exc
    if not isinstance(payload, dict):
        raise JSONRPCError(INVALID_REQUEST, "Invalid Request: message must be a JSON object")
    return payload


def make_result(req_id: Any, result: Mapping[str, Any]) -> dict[str, Any]:
    """构造成功响应。"""
    return {"jsonrpc": "2.0", "id": req_id, "result": dict(result)}


def make_error(req_id: Any, code: int, message: str, data: Any = None) -> dict[str, Any]:
    """构造错误响应。"""
    error: dict[str, Any] = {"code": int(code), "message": str(message)}
    if data is not None:
        error["data"] = data
    return {"jsonrpc": "2.0", "id": req_id, "error": error}


def format_tool_result(
    data: Mapping[str, Any],
    *,
    summary: str = "",
    is_error: bool = False,
) -> dict[str, Any]:
    """按 MCP ``CallToolResult`` 规范组装工具结果。

    返回 ``{"content": [{"type": "text", "text": ...}], "structuredContent": ...,
    "isError": bool}``；text 超长时截断，structuredContent 保留完整结构。
    """
    structured = dict(data) if isinstance(data, Mapping) else {"value": data}
    parts: list[str] = []
    if summary:
        parts.append(str(summary))
    if structured:
        parts.append(json.dumps(structured, ensure_ascii=False, default=str))
    text = "\n".join(parts)
    if len(text) > _TEXT_LIMIT:
        text = text[:_TEXT_LIMIT] + f"...[truncated {len(text) - _TEXT_LIMIT} chars]"
    return {
        "content": [{"type": "text", "text": text}],
        "structuredContent": structured,
        "isError": bool(is_error),
    }


__all__ = [
    "INTERNAL_ERROR",
    "INVALID_PARAMS",
    "INVALID_REQUEST",
    "JSONRPCError",
    "METHOD_NOT_FOUND",
    "MCP_PROTOCOL_VERSION",
    "PARSE_ERROR",
    "SUPPORTED_PROTOCOL_VERSIONS",
    "decode_message",
    "encode_message",
    "format_tool_result",
    "make_error",
    "make_result",
]
