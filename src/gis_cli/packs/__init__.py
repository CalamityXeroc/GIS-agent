# -*- coding: utf-8 -*-
"""GISagent 统一扩展包模块（``gispack``：配方 + 模板 + ``SKILL.md``），惰性导出。"""

from __future__ import annotations

from typing import Any

_SCHEMA_EXPORTS = {
    "PACK_MANIFEST_NAME", "PACK_NAME_RE", "SEMVER_RE",
    "PackError", "PackManifest", "load_pack_manifest", "manifest_to_yaml",
}
_MANAGER_EXPORTS = {
    "PackCheckResult", "init_pack_scaffold", "validate_pack",
    "build_pack_archive", "install_pack", "list_installed_packs", "remove_pack",
}
__all__ = sorted(_SCHEMA_EXPORTS | _MANAGER_EXPORTS)


def __getattr__(name: str) -> Any:
    if name in _SCHEMA_EXPORTS:
        from . import schema
        return getattr(schema, name)
    if name in _MANAGER_EXPORTS:
        from . import manager
        return getattr(manager, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
