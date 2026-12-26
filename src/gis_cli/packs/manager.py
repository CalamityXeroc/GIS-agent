# -*- coding: utf-8 -*-
"""统一扩展包（``gispack``）脚手架、静态门禁校验、打包、安装与卸载管理器。"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import tempfile
import zipfile
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

import yaml  # type: ignore

from .schema import (
    PACK_MANIFEST_NAME, PACK_NAME_RE, PackError, PackManifest,
    _validate_member_relpath, load_pack_manifest, manifest_to_yaml,
)

MAX_UNCOMPRESSED_BYTES = 20 * 1024 * 1024
SECRET_PATTERN = re.compile(r"(^|[^A-Za-z0-9_-])sk-[A-Za-z0-9_-]{20,}")
_EXTRA_HARDCODED_PATH_PATTERNS = (
    (re.compile(r"[A-Za-z]:[\\/]"), "Windows 绝对路径"),
    (re.compile(r"(?<![\w.])/(?:home|mnt|Users|opt|srv|var)/"), "Unix 绝对路径"),
    (re.compile(r"benchmark[\\/]runs[\\/]"), "基准运行目录"),
)
_SAFE_DIR_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
REGISTRY_REL_PATH = Path(".gis_agent") / "packs" / "registry.json"
_DETERMINISTIC_ZIP_TIME = (2025, 1, 1, 0, 0, 0)


@dataclass
class PackCheckResult:
    """扩展包静态校验结果。"""

    ok: bool
    checks: list[dict[str, Any]] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    manifest: PackManifest | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok, "checks": list(self.checks), "errors": list(self.errors),
            "warnings": list(self.warnings),
            "manifest": self.manifest.to_dict() if self.manifest is not None else None,
        }


def _is_within(path: Path, root: Path) -> bool:
    try:
        path.resolve().relative_to(root.resolve())
        return True
    except (ValueError, OSError):
        return False


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _extract_zip_safely(zip_path: Path, dest_dir: Path) -> None:
    """全量路径/体积预检后再流式解压，杜绝 Zip-Slip、软链逃逸与 zip bomb。"""
    dest_root = dest_dir.resolve()
    try:
        zf = zipfile.ZipFile(zip_path, "r")
    except (zipfile.BadZipFile, OSError) as exc:
        raise PackError(f"无法打开归档文件 {zip_path.name}: {exc}") from exc

    with zf:
        declared_total, validated = 0, []
        for info in zf.infolist():
            if ((info.external_attr >> 16) & 0o170000) == 0o120000:
                raise PackError(f"归档包含禁止的符号链接条目: {info.filename!r}")
            if info.is_dir():
                if info.filename.rstrip("/"):
                    _validate_member_relpath(info.filename.rstrip("/"))
                continue
            rel_path = _validate_member_relpath(info.filename)
            declared_total += max(0, int(info.file_size))
            if declared_total > MAX_UNCOMPRESSED_BYTES:
                raise PackError(f"归档总解压体积超过上限（>{MAX_UNCOMPRESSED_BYTES // (1024 * 1024)}MB）")
            target = (dest_root / rel_path).resolve()
            if not _is_within(target, dest_root):
                raise PackError(f"归档条目试图逃逸目标目录（Zip-Slip）: {info.filename!r}")
            validated.append((info, target))

        actual_total = 0
        for info, target in validated:
            target.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(info, "r") as src, target.open("wb") as dst:
                for chunk in iter(lambda: src.read(65536), b""):
                    actual_total += len(chunk)
                    if actual_total > MAX_UNCOMPRESSED_BYTES:
                        raise PackError(f"归档实际解压体积超过上限（>{MAX_UNCOMPRESSED_BYTES // (1024 * 1024)}MB）")
                    dst.write(chunk)


@contextmanager
def _open_pack_root(source: str | Path) -> Iterator[Path]:
    src = Path(source).expanduser()
    if not src.exists():
        raise PackError(f"扩展包来源不存在: {src}")
    if src.is_dir():
        yield src.resolve()
        return
    if src.is_file() and src.suffix.lower() == ".zip":
        with tempfile.TemporaryDirectory(prefix="gispack_inspect_") as tmp:
            tmp_root = Path(tmp).resolve()
            _extract_zip_safely(src, tmp_root)
            yield tmp_root
        return
    raise PackError(f"不支持的扩展包来源（仅支持目录或 .gispack.zip / .zip）: {src}")


def _iter_bundle_files(entry: Path, pack_root: Path) -> list[Path]:
    if entry.parent.resolve() == pack_root.resolve():
        return [entry]
    return [p for p in sorted(entry.parent.rglob("*")) if p.is_file() and "__pycache__" not in p.parts]


def _collect_pack_files(pack_root: Path, manifest: PackManifest) -> dict[str, Path]:
    collected: dict[str, Path] = {}

    def _add(p: Path) -> None:
        if p.is_symlink() or not _is_within(p, pack_root):
            raise PackError(f"构件路径越界或为符号链接: {p}")
        rel = p.resolve().relative_to(pack_root.resolve()).as_posix()
        _validate_member_relpath(rel)
        collected[rel] = p.resolve()

    for rel in manifest.recipes:
        p = pack_root / _validate_member_relpath(rel)
        if p.is_file():
            _add(p)
    for rel in (*manifest.templates, *manifest.skills):
        p = pack_root / _validate_member_relpath(rel)
        if p.is_file():
            for sub in _iter_bundle_files(p, pack_root):
                _add(sub)
    return dict(sorted(collected.items()))


def _scan_text_for_secret(path: Path) -> bool:
    raw = path.read_bytes()
    return b"\x00" not in raw and SECRET_PATTERN.search(raw.decode("utf-8", errors="replace")) is not None


def _validate_template_bindings(template: Any) -> list[str]:
    from ..templates.schema import Binding, TemplateBindingError, resolve_bindings
    from ..templates.store import _out_path_problem

    problems: list[str] = []

    def _check(obj: Any, valid_steps: set[str], prefix: str, path_label: str) -> None:
        def _visit(b: Binding, loc: str) -> None:
            if b.kind == "data" and b.name not in template.data:
                problems.append(f"{prefix}.{loc} 引用了未声明的 $data.{b.name}")
            elif b.kind == "step" and b.step not in valid_steps:
                problems.append(f"{prefix}.{loc} 引用了无效步骤 $steps.{b.step}.{b.key}")
            elif b.kind == "out":
                err = _out_path_problem(b.path)
                if err:
                    problems.append(f"{prefix}.{loc} 非法输出路径 $out/{b.path}: {err}")
        try:
            resolve_bindings(obj, _visit, path=path_label)
        except TemplateBindingError as exc:
            problems.append(f"{prefix} 绑定语法错: {exc}")

    earlier: set[str] = set()
    for idx, step in enumerate(template.pipeline, start=1):
        _check(step.params, set(earlier), f"步骤 {idx}({step.id})", "params")
        for bname, bparams in sorted(step.params_by_backend.items()):
            _check(bparams, set(earlier), f"步骤 {idx}({step.id})", f"params_by_backend.{bname}")
        earlier.add(step.id)
    for idx, assertion in enumerate(template.assertions, start=1):
        _check(assertion, earlier, f"断言 {idx}", "assertion")
    return problems


def _check_extra_hardcoded_paths(recipe: Any) -> list[str]:
    texts = [
        ("code_template", getattr(recipe, "code_template", "") or ""),
        ("code_template_gdal", getattr(recipe, "code_template_gdal", "") or ""),
        *((f"params.{k}.default", s.default) for k, s in (getattr(recipe, "params", None) or {}).items() if isinstance(getattr(s, "default", None), str)),
    ]
    hits: list[str] = []
    for label, text in texts:
        for pat, desc in _EXTRA_HARDCODED_PATH_PATTERNS:
            m = pat.search(text) if text else None
            if m:
                hits.append(f"{label} 含{desc}: {text[max(0, m.start() - 10):m.end() + 30].splitlines()[0]}")
                break
    return hits


def _load_registry(ws: Path) -> dict[str, Any]:
    path = ws / REGISTRY_REL_PATH
    if not path.is_file():
        return {"packs": {}}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except Exception as exc:
        raise PackError(f"无法读取扩展包登记表 {path}: {exc}") from exc
    if not isinstance(data, dict) or not isinstance(data.get("packs"), dict):
        raise PackError(f"扩展包登记表格式损坏: {path}")
    return data


def _atomic_write_bytes(dst: Path, data: bytes, prefix: str = ".gispack_") -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=prefix, suffix=".tmp", dir=str(dst.parent))
    try:
        with os.fdopen(fd, "wb") as fh:
            fh.write(data)
        os.replace(tmp_name, dst)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def _save_registry(ws: Path, registry: dict[str, Any]) -> Path:
    path = ws / REGISTRY_REL_PATH
    _atomic_write_bytes(path, (json.dumps(registry, ensure_ascii=False, indent=2) + "\n").encode("utf-8"), ".registry_")
    return path


def init_pack_scaffold(target_dir: str | Path, *, name: str, description: str = "", author: str = "") -> Path:
    """生成最小合法 ``gispack.yaml`` + 示例配方/模板/``SKILL.md`` 目录骨架。"""
    pack_name = str(name or "").strip()
    if not PACK_NAME_RE.match(pack_name):
        raise PackError(f"扩展包名 {pack_name!r} 不合法（需匹配 {PACK_NAME_RE.pattern}）")

    pack_desc = (description or "").strip() or f"{pack_name} GIS 能力扩展包"
    ident = re.sub(r"[^a-z0-9_]", "_", pack_name.lower())
    recipe_id, template_id = f"{ident}_summary", f"{ident}_workflow"
    recipe_rel, template_rel, skill_rel = f"recipes/{recipe_id}.yaml", f"templates/{template_id}/manifest.yaml", f"skills/{pack_name}/SKILL.md"
    root = Path(target_dir).expanduser().resolve()

    recipe_payload = {
        "id": recipe_id, "name": f"{pack_name} 示例配方", "description": pack_desc,
        "domain": "general", "backend": ["gdal"], "version": "0.1.0",
        "params": {
            "input_path": {"type": "string", "required": True, "default": "input/sample.geojson", "description": "输入路径"},
            "output_path": {"type": "string", "required": True, "default": "output/summary.json", "description": "输出路径"},
        },
        "steps": ["读取输入路径状态并写出 JSON 摘要"],
        "code_template_gdal": (
            "import json\nfrom pathlib import Path\n"
            "src, dst = Path({{input_path}}), Path({{output_path}})\n"
            "dst.parent.mkdir(parents=True, exist_ok=True)\n"
            'dst.write_text(json.dumps({"input": src.name, "exists": src.exists()}, ensure_ascii=False), encoding="utf-8")\n'
            'set_result({"output": str(dst), "exists": src.exists()})\n'
        ),
        "validation": [{"type": "file_exists", "path": "{{output_path}}"}],
    }
    template_payload = {
        "id": template_id, "name": f"{pack_name} 示例模板", "description": pack_desc,
        "version": "0.1.0", "backend": ["gdal"],
        "data": {"source_layer": {"purpose": "输入空间数据图层", "type": "vector", "required": True}},
        "pipeline": [{"id": "summarize", "recipe_id": recipe_id, "params": {"input_path": "$data.source_layer", "output_path": "$out/summary.json"}}],
        "assertions": [{"type": "file_exists", "path": "$out/summary.json"}],
    }
    skill_text = f"---\nname: {pack_name}\ndescription: {pack_desc}\n---\n\n# {pack_name}\n\n{pack_desc}\n"
    manifest = PackManifest(
        name=pack_name, version="0.1.0", description=pack_desc, author=(author or "").strip(),
        license="MIT", recipes=(recipe_rel,), templates=(template_rel,), skills=(skill_rel,),
    )
    for rel, content in (
        (recipe_rel, yaml.safe_dump(recipe_payload, allow_unicode=True, sort_keys=False)),
        (template_rel, yaml.safe_dump(template_payload, allow_unicode=True, sort_keys=False)),
        (skill_rel, skill_text),
        (PACK_MANIFEST_NAME, manifest_to_yaml(manifest)),
    ):
        dst = root / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_text(content, encoding="utf-8")
    return root


def validate_pack(source: str | Path, *, workspace: str | Path | None = None) -> PackCheckResult:
    """对目录或 ``.gispack.zip`` 归档执行全量静态门禁校验。"""
    from ..recipes.lifecycle import RecipeLifecycle
    from ..recipes.schema import Recipe
    from ..skills.catalog import _split_frontmatter, parse_skill_file
    from ..templates.schema import Template

    checks, errors, warnings = [], [], []
    manifest: PackManifest | None = None

    def _rec(name: str, ok: bool, detail: str) -> None:
        checks.append({"name": name, "ok": ok, "detail": detail})
        if not ok:
            errors.append(f"[{name}] {detail}")

    try:
        with _open_pack_root(source) as pack_root:
            _rec("archive_safety", True, "来源与路径安全检查通过")
            manifest_path = pack_root / PACK_MANIFEST_NAME
            try:
                manifest = load_pack_manifest(manifest_path)
                _rec("manifest_schema", True, f"{manifest.name}@{manifest.version}")
            except PackError as exc:
                _rec("manifest_schema", False, str(exc))
                return PackCheckResult(ok=False, checks=checks, errors=errors, warnings=warnings, manifest=None)

            if not (manifest.recipes or manifest.templates or manifest.skills):
                warnings.append("扩展包未声明任何 recipe / template / skill")

            missing = [
                rel for rel in (*manifest.recipes, *manifest.templates, *manifest.skills)
                if not (pack_root / _validate_member_relpath(rel)).is_file()
                or (pack_root / _validate_member_relpath(rel)).is_symlink()
                or not _is_within(pack_root / _validate_member_relpath(rel), pack_root)
            ]
            _rec("declared_files_exist", not missing, "缺少声明构件: " + ", ".join(missing) if missing else "声明构件全部存在")
            all_files = _collect_pack_files(pack_root, manifest)

            if manifest.sha256:
                bad_hashes = []
                for rel, expected in sorted(manifest.sha256.items()):
                    t = pack_root / _validate_member_relpath(rel)
                    if not t.is_file() or t.is_symlink() or not _is_within(t, pack_root):
                        bad_hashes.append(f"{rel}(文件缺失)")
                    elif _sha256_file(t) != expected.lower():
                        bad_hashes.append(f"{rel}(sha256 不匹配)")
                _rec("sha256_integrity", not bad_hashes, "；".join(bad_hashes) if bad_hashes else f"全部 {len(manifest.sha256)} 项 sha256 匹配")
                uncovered = sorted(set(all_files) - set(manifest.sha256))
                if uncovered:
                    warnings.append(f"sha256 表未覆盖文件: {', '.join(uncovered[:5])}")

            secret_hits = [rel for rel, p in ((PACK_MANIFEST_NAME, manifest_path), *all_files.items()) if _scan_text_for_secret(p)]
            _rec("secret_scan", not secret_hits, "检测到疑似真实 API Key 泄露: " + ", ".join(secret_hits) if secret_hits else "未检出疑似真实 API Key")

            lifecycle = RecipeLifecycle(library=None, workspace=Path(workspace).resolve() if workspace else pack_root)
            seen_r, seen_t, seen_s = set(), set(), set()
            for rel in manifest.recipes:
                p = pack_root / _validate_member_relpath(rel)
                if not p.is_file():
                    continue
                try:
                    recipe = Recipe.from_yaml(p)
                except Exception as exc:
                    _rec(f"recipe:{rel}", False, f"YAML 解析失败: {exc}")
                    continue
                if recipe.id in seen_r:
                    _rec(f"recipe:{rel}", False, f"包内配方 id 重复: {recipe.id}")
                    continue
                seen_r.add(recipe.id)
                gate = lifecycle.static_gate(recipe)
                warnings.extend(f"[{rel}] {w}" for w in gate.warnings)
                extra = _check_extra_hardcoded_paths(recipe)
                failed = [f"{c.name}({c.detail})" for c in gate.checks if not c.ok] + [f"hardcoded_path({h})" for h in extra]
                _rec(f"recipe:{recipe.id or rel}", not failed, "；".join(failed) if failed else f"静态门禁通过（{len(gate.checks)} 项）")

            for rel in manifest.templates:
                p = pack_root / _validate_member_relpath(rel)
                if not p.is_file():
                    continue
                try:
                    tpl = Template.from_yaml(p)
                except Exception as exc:
                    _rec(f"template:{rel}", False, f"模板 manifest 非法: {exc}")
                    continue
                if tpl.id in seen_t:
                    _rec(f"template:{rel}", False, f"包内模板 id 重复: {tpl.id}")
                    continue
                seen_t.add(tpl.id)
                b_errs = _validate_template_bindings(tpl)
                _rec(f"template:{tpl.id}", not b_errs, "；".join(b_errs) if b_errs else f"schema 与 $ 绑定通过（{len(tpl.pipeline)} 步）")

            for rel in manifest.skills:
                p = pack_root / _validate_member_relpath(rel)
                if not p.is_file():
                    continue
                fm, _ = _split_frontmatter(p.read_text(encoding="utf-8", errors="replace"))
                info = parse_skill_file(p, source="gispack")
                if info is None or not str(fm.get("name") or "").strip() or not str(fm.get("description") or "").strip():
                    _rec(f"skill:{rel}", False, "SKILL.md 必须包含合法 YAML frontmatter（含非空 name 与 description）")
                elif not _SAFE_DIR_NAME_RE.match(info.name):
                    _rec(f"skill:{rel}", False, f"技能名 {info.name!r} 含非法目录字符")
                elif info.name in seen_s:
                    _rec(f"skill:{rel}", False, f"包内技能名重复: {info.name}")
                else:
                    seen_s.add(info.name)
                    _rec(f"skill:{info.name}", True, "SKILL.md frontmatter 校验通过")
    except PackError as exc:
        _rec("archive_safety", False, str(exc))
        return PackCheckResult(ok=False, checks=checks, errors=errors, warnings=warnings, manifest=manifest)

    return PackCheckResult(ok=not errors, checks=checks, errors=errors, warnings=warnings, manifest=manifest)


def build_pack_archive(source_dir: str | Path, out_zip: str | Path) -> dict[str, Any]:
    """校验源目录并打包为确定性排序的 ``.gispack.zip``（含构件 ``sha256``）。"""
    src_path = Path(source_dir).expanduser().resolve()
    if not src_path.is_dir():
        raise PackError(f"打包源目录不存在或不是目录: {src_path}")
    check = validate_pack(src_path)
    if not check.ok or check.manifest is None:
        raise PackError("扩展包静态校验未通过，拒绝打包：" + "；".join(check.errors))

    manifest = check.manifest
    files = _collect_pack_files(src_path, manifest)
    if sum(p.stat().st_size for p in files.values()) > MAX_UNCOMPRESSED_BYTES:
        raise PackError(f"扩展包文件总大小超限（>{MAX_UNCOMPRESSED_BYTES // (1024 * 1024)}MB）")

    hashes = {rel: _sha256_file(p) for rel, p in sorted(files.items())}
    signed = PackManifest(
        name=manifest.name, version=manifest.version, description=manifest.description,
        author=manifest.author, license=manifest.license,
        recipes=manifest.recipes, templates=manifest.templates, skills=manifest.skills, sha256=hashes,
    )
    out_path = Path(out_zip).expanduser().resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_zip = tempfile.mkstemp(prefix=".gispack_build_", suffix=".zip", dir=str(out_path.parent))
    os.close(fd)
    try:
        with zipfile.ZipFile(tmp_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for arcname, raw in [(PACK_MANIFEST_NAME, manifest_to_yaml(signed).encode("utf-8")), *((r, p.read_bytes()) for r, p in sorted(files.items()))]:
                zi = zipfile.ZipInfo(arcname, date_time=_DETERMINISTIC_ZIP_TIME)
                zi.compress_type = zipfile.ZIP_DEFLATED
                zf.writestr(zi, raw)
        os.replace(tmp_zip, out_path)
    except Exception:
        try:
            os.unlink(tmp_zip)
        except OSError:
            pass
        raise
    return {"ok": True, "name": signed.name, "version": signed.version, "archive": str(out_path), "file_count": len(files) + 1, "sha256": hashes}


def install_pack(source: str | Path, workspace: str | Path, *, force: bool = False) -> dict[str, Any]:
    """校验并将扩展包原子安装到工作区（配方 / 模板 / 技能安装即生效）。"""
    from ..recipes.schema import Recipe
    from ..skills.catalog import parse_skill_file
    from ..templates.schema import Template

    ws = Path(workspace).expanduser().resolve()
    check = validate_pack(source, workspace=ws)
    if not check.ok or check.manifest is None:
        raise PackError("扩展包校验未通过，拒绝安装：" + "；".join(check.errors))

    manifest = check.manifest
    registry = _load_registry(ws)
    existing = registry["packs"].get(manifest.name)

    with _open_pack_root(source) as pack_root:
        copy_plan, rec_ids, tpl_ids, sk_names, conflicts = [], [], [], [], []
        if existing is not None and not force:
            conflicts.append(f"pack:{manifest.name}（已安装版本 {existing.get('version', '?')}）")

        def _stage(entry: Path, dst_prefix: str, default_name: str) -> None:
            dst_dir = (ws / dst_prefix).resolve()
            if not _is_within(dst_dir, ws):
                raise PackError(f"目标目录越界: {dst_prefix}")
            if dst_dir.exists() and not force:
                conflicts.append(f"{dst_prefix}/")
            for sub in _iter_bundle_files(entry, pack_root):
                sub_rel = default_name if sub == entry and entry.parent.resolve() == pack_root.resolve() else sub.relative_to(entry.parent).as_posix()
                _validate_member_relpath(sub_rel)
                dst_rel = f"{dst_prefix}/{sub_rel}"
                dst_file = (ws / dst_rel).resolve()
                if not _is_within(dst_file, ws):
                    raise PackError(f"目标文件越界: {dst_rel}")
                copy_plan.append((sub, dst_file, dst_rel))

        for rel in manifest.recipes:
            src_f = pack_root / _validate_member_relpath(rel)
            rid = Recipe.from_yaml(src_f).id
            dst_rel = f"recipes/{rid}.yaml"
            dst_f = (ws / dst_rel).resolve()
            if not _is_within(dst_f, ws):
                raise PackError(f"目标路径越界: {dst_rel}")
            if dst_f.exists() and not force:
                conflicts.append(dst_rel)
            copy_plan.append((src_f, dst_f, dst_rel))
            rec_ids.append(rid)

        for rel in manifest.templates:
            src_m = pack_root / _validate_member_relpath(rel)
            tid = Template.from_yaml(src_m).id
            _stage(src_m, f"templates/{tid}", "manifest.yaml")
            tpl_ids.append(tid)

        for rel in manifest.skills:
            src_s = pack_root / _validate_member_relpath(rel)
            info = parse_skill_file(src_s, source="gispack")
            if info is None or not _SAFE_DIR_NAME_RE.match(info.name):
                raise PackError(f"非法技能构件: {rel}")
            _stage(src_s, f"skills/{info.name}", "SKILL.md")
            sk_names.append(info.name)

        if conflicts:
            raise PackError("安装冲突（传入 --force 可覆盖）: " + ", ".join(conflicts))

        ws.mkdir(parents=True, exist_ok=True)
        created, installed_files = [], []
        try:
            for src_f, dst_f, dst_rel in copy_plan:
                existed = dst_f.exists()
                _atomic_write_bytes(dst_f, src_f.read_bytes())
                if not existed:
                    created.append(dst_f)
                installed_files.append(dst_rel)
        except Exception:
            for p in reversed(created):
                try:
                    p.unlink()
                except OSError:
                    pass
            raise

        if force and isinstance(existing, dict):
            for rel_old in sorted(set(existing.get("files") or []) - set(installed_files)):
                try:
                    old_t = (ws / _validate_member_relpath(rel_old)).resolve()
                    if _is_within(old_t, ws) and old_t.is_file():
                        old_t.unlink()
                except (PackError, OSError):
                    pass

        record = {
            "name": manifest.name, "version": manifest.version, "description": manifest.description,
            "author": manifest.author, "license": manifest.license,
            "installed_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "source": str(Path(source).expanduser()),
            "recipes": sorted(rec_ids), "templates": sorted(tpl_ids), "skills": sorted(sk_names),
            "files": sorted(installed_files),
        }
        registry["packs"][manifest.name] = record
        reg_path = _save_registry(ws, registry)
    return {"ok": True, "workspace": str(ws), "registry": str(reg_path), **record}


def list_installed_packs(workspace: str | Path) -> list[dict[str, Any]]:
    """列出工作区已安装的扩展包记录（按包名排序）。"""
    packs = _load_registry(Path(workspace).expanduser().resolve()).get("packs") or {}
    return [dict(packs[name]) for name in sorted(packs)]


def remove_pack(name: str, workspace: str | Path) -> dict[str, Any]:
    """按登记清单安全卸载扩展包：逐项核对落于 workspace 内，绝不误删用户自有文件。"""
    ws = Path(workspace).expanduser().resolve()
    registry = _load_registry(ws)
    packs = registry.get("packs") or {}
    entry = packs.get(name)
    if not isinstance(entry, dict) or not isinstance(entry.get("files"), list):
        raise PackError(f"工作区未安装扩展包或登记损坏: {name}")

    targets: list[tuple[str, Path]] = []
    for item in entry["files"]:
        rel_path = _validate_member_relpath(str(item))
        cand = ws / rel_path
        if cand.is_symlink():
            raise PackError(f"拒绝删除符号链接: {item}")
        res = cand.resolve()
        if not _is_within(res, ws) or res == ws:
            raise PackError(f"登记路径越界（超出工作区）: {item}")
        targets.append((rel_path.as_posix(), res))

    removed_files, candidate_dirs = [], set()
    for rel_posix, target in targets:
        if target.is_file():
            target.unlink()
            removed_files.append(rel_posix)
            candidate_dirs.add(target.parent)

    protected = {ws, ws / "recipes", ws / "templates", ws / "skills"}
    removed_dirs = []
    for directory in sorted(candidate_dirs, key=lambda p: len(p.parts), reverse=True):
        cur = directory
        while _is_within(cur, ws) and cur not in protected:
            try:
                if cur.is_dir() and not any(cur.iterdir()):
                    cur.rmdir()
                    removed_dirs.append(cur.relative_to(ws).as_posix())
                    cur = cur.parent
                    continue
            except OSError:
                break
            break

    del packs[name]
    _save_registry(ws, registry)
    return {"ok": True, "name": name, "workspace": str(ws), "removed_files": removed_files, "removed_dirs": removed_dirs}
