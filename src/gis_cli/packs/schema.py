# -*- coding: utf-8 -*-
"""统一扩展包（``gispack``）清单 schema 与成员路径安全校验（纯标准库 + ``pyyaml``）。"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path, PureWindowsPath
from typing import Any

import yaml  # type: ignore

PACK_MANIFEST_NAME = "gispack.yaml"
PACK_NAME_RE = re.compile(r"^[a-z][a-z0-9_-]{1,63}$")
SEMVER_RE = re.compile(r"^\d+\.\d+\.\d+(?:-[0-9A-Za-z.-]+)?$")
_SHA256_RE = re.compile(r"^[0-9a-fA-F]{64}$")


class PackError(ValueError):
    """扩展包 schema、校验、打包、安装或卸载失败时抛出的明确异常。"""


def _validate_member_relpath(rel: str) -> Path:
    """严格校验包内相对路径（防 Zip-Slip、盘符、绝对路径、控制字符与非法前缀）。"""
    if not isinstance(rel, str) or not rel or rel != rel.strip():
        raise PackError(f"成员路径必须是非空且无首尾空白的字符串: {rel!r}")
    if any(ord(ch) < 32 or ord(ch) == 127 for ch in rel):
        raise PackError(f"成员路径包含控制字符: {rel!r}")
    if rel.startswith(("/", "\\", "~")) or PureWindowsPath(rel).drive or ":" in rel:
        raise PackError(f"成员路径不允许绝对路径、盘符、冒号或家目录前缀: {rel!r}")
    parts = rel.replace("\\", "/").split("/")
    if any(part in ("", ".", "..") for part in parts):
        raise PackError(f"成员路径含非法段或穿越（..）: {rel!r}")
    result = Path(*parts)
    if result.is_absolute():
        raise PackError(f"成员路径必须是相对路径: {rel!r}")
    return result


def _parse_member_list(raw: Any, field_name: str) -> tuple[str, ...]:
    if raw is None:
        return ()
    if not isinstance(raw, (list, tuple)):
        raise PackError(f"gispack.yaml 的 {field_name} 必须是路径列表")
    out, seen = [], set()
    for item in raw:
        if not isinstance(item, str):
            raise PackError(f"gispack.yaml 的 {field_name} 含非字符串条目: {item!r}")
        posix = _validate_member_relpath(item).as_posix()
        if posix in seen:
            raise PackError(f"gispack.yaml 的 {field_name} 存在重复路径: {posix}")
        seen.add(posix)
        out.append(posix)
    return tuple(out)


def _parse_sha256_map(raw: Any) -> dict[str, str]:
    if raw is None:
        return {}
    if not isinstance(raw, dict):
        raise PackError("gispack.yaml 的 sha256 必须是「相对路径: 64位十六进制哈希」映射")
    out: dict[str, str] = {}
    for key, value in raw.items():
        if not isinstance(key, str) or not isinstance(value, str):
            raise PackError(f"sha256 条目键值必须是字符串: {key!r}: {value!r}")
        posix = _validate_member_relpath(key).as_posix()
        digest = value.strip().lower()
        if not _SHA256_RE.match(digest):
            raise PackError(f"sha256 值格式非法（需 64 位 hex）: {posix} -> {value!r}")
        out[posix] = digest
    return out


@dataclass(frozen=True)
class PackManifest:
    """``gispack.yaml`` 强类型清单。"""

    name: str
    version: str
    description: str
    author: str = ""
    license: str = "MIT"
    recipes: tuple[str, ...] = ()
    templates: tuple[str, ...] = ()
    skills: tuple[str, ...] = ()
    sha256: dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "name": self.name, "version": self.version, "description": self.description,
            "author": self.author, "license": self.license,
            "recipes": list(self.recipes), "templates": list(self.templates), "skills": list(self.skills),
        }
        if self.sha256:
            payload["sha256"] = dict(sorted(self.sha256.items()))
        return payload

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "PackManifest":
        if not isinstance(data, dict):
            raise PackError("gispack.yaml 顶层必须是 YAML 映射")
        name = str(data.get("name", "") or "").strip()
        if not PACK_NAME_RE.match(name):
            raise PackError(f"扩展包 name={name!r} 不合法（需匹配 {PACK_NAME_RE.pattern}）")
        version = str(data.get("version", "") or "").strip()
        if not SEMVER_RE.match(version):
            raise PackError(f"扩展包 version={version!r} 不合法（需符合 SemVer，如 0.1.0）")
        description = str(data.get("description", "") or "").strip()
        if not description:
            raise PackError("gispack.yaml 缺少非空 description 字段")
        return cls(
            name=name, version=version, description=description,
            author=str(data.get("author", "") or "").strip(),
            license=str(data.get("license", "MIT") or "MIT").strip(),
            recipes=_parse_member_list(data.get("recipes"), "recipes"),
            templates=_parse_member_list(data.get("templates"), "templates"),
            skills=_parse_member_list(data.get("skills"), "skills"),
            sha256=_parse_sha256_map(data.get("sha256")),
        )


def load_pack_manifest(path: str | Path) -> PackManifest:
    """读取并校验 ``gispack.yaml``。"""
    manifest_path = Path(path)
    if not manifest_path.is_file():
        raise PackError(f"清单文件不存在: {manifest_path}")
    try:
        data = yaml.safe_load(manifest_path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise PackError(f"解析 {manifest_path.name} 失败: {exc}") from exc
    if not isinstance(data, dict):
        raise PackError(f"{manifest_path.name} 顶层必须是映射")
    return PackManifest.from_dict(data)


def manifest_to_yaml(manifest: PackManifest) -> str:
    """将 ``PackManifest`` 确定性序列化为 UTF-8 YAML 字符串。"""
    return yaml.safe_dump(manifest.to_dict(), allow_unicode=True, sort_keys=False)
