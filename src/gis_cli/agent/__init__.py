"""GIS Agent 包。

只导出新引擎/共用符号（``vector_retriever`` 不依赖 pydantic/langchain/litellm），
保证 ``import gis_cli.agent`` 及其子模块不会拖入旧引擎的重依赖。

历史：此前这里用 PEP 562 ``__getattr__`` 把 ``GISAgent`` / ``Memory`` / ``LLMClient``
等旧名字惰性映射到 ``gis_cli.legacy.agent_legacy.*``。``gis_cli.legacy`` 已从打包
中排除（见 ``pyproject.toml``），这些映射在安装包里必然 ``ModuleNotFoundError``；
旧引擎已下线，故删除失效映射，只保留真实可用的导出。
"""

from __future__ import annotations

from .vector_retriever import (
    BaseVectorRetriever,
    HashingVectorRetriever,
    RetrieverMatch,
)

__all__ = [
    "BaseVectorRetriever",
    "HashingVectorRetriever",
    "RetrieverMatch",
]


def __dir__() -> list[str]:
    return sorted(__all__)
