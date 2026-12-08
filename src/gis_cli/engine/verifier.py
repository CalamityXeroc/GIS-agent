# -*- coding: utf-8 -*-
"""Output verifier: structural assertions + LLM requirement check.

The verifier is what makes "done" trustworthy: it refuses to accept an empty
or off-spec deliverable and produces a repair hint the loop can act on.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

from .tool_codec import extract_json_object

logger = logging.getLogger(__name__)

_VERIFY_CODE = r'''
import json as _json
import os as _os
import arcpy as _arcpy

_PATHS = {paths}

_arcpy.env.overwriteOutput = True

#: 图片后缀：Describe() 对 .jpg 也回 RasterDataset，会被当成栅格去读值域
_IMAGE_EXT = {".jpg", ".jpeg", ".png", ".bmp", ".gif", ".webp"}


def _safe(fn, default=None):
    try:
        return fn()
    except Exception:
        return default


def _value_counts(name):
    """分类栅格的逐值像元数（只对少数值栅格做）。

    “修补后不含编码 10”这类需求，光有 min/max 证不了：验收只能回“缺直方图”，
    模型就去跑一遍 GP 生成 CSV 自证（实测为此多调 4 次 verify_outputs 共 206s）。
    先问 UNIQUEVALUECOUNT，<=20 才读像素；像元数 >50M 的直接跳过。
    """
    import numpy as _np

    unique = _safe(
        lambda: int(_arcpy.management.GetRasterProperties(name, "UNIQUEVALUECOUNT").getOutput(0))
    )
    if unique is None or unique < 1 or unique > 20:
        return None
    desc = _safe(lambda: _arcpy.Describe(name))
    pixels = _safe(lambda: int(desc.height) * int(desc.width), 0) or 0
    if pixels > 50_000_000:
        return None
    arr = _safe(lambda: _arcpy.RasterToNumPyArray(name, nodata_to_value=_np.nan))
    if arr is None:
        # 整型栅格不接受 nodata_to_value=NaN（"整型类型不支持 NaN"），退回裸读
        arr = _safe(lambda: _arcpy.RasterToNumPyArray(name))
    if arr is None:
        return None
    flat = arr.ravel()
    if _np.issubdtype(flat.dtype, _np.floating):
        flat = flat[~_np.isnan(flat)]
    else:
        nodata = _safe(lambda: float(_arcpy.Describe(name).noDataValue))
        if nodata is not None:
            flat = flat[flat != nodata]
    values, counts = _np.unique(flat, return_counts=True)
    return [{"value": float(v), "count": int(c)} for v, c in list(zip(values, counts))[:20]]


def _workspace_contents(p):
    """把 GDB 里的东西列出来。

    只回一个 ``kind=Workspace`` 的壳等于什么都没证：模型把 ``output/x.gdb`` 登记成
    产物时，验收看不见库里的栅格，就一直报“缺少仪器级证据”，逼它把栅格再导成 TIFF
    自证（实测为此多跑 5 个 execute_code + 4 次验收）。
    """
    out = []
    old = _arcpy.env.workspace
    try:
        _arcpy.env.workspace = p
        for name in (_arcpy.ListFeatureClasses() or [])[:20]:
            out.append({"name": name, "type": "FeatureClass"})
        for name in (_arcpy.ListRasters() or [])[:20]:
            item = {"name": name, "type": "Raster"}
            item["cell_size"] = _safe(lambda n=name: float(_arcpy.Describe(n).meanCellWidth))
            item["raster_min"] = _safe(
                lambda n=name: float(_arcpy.management.GetRasterProperties(n, "MINIMUM").getOutput(0))
            )
            item["raster_max"] = _safe(
                lambda n=name: float(_arcpy.management.GetRasterProperties(n, "MAXIMUM").getOutput(0))
            )
            item["value_counts"] = _safe(lambda n=name: _value_counts(n))
            out.append(item)
        for name in (_arcpy.ListTables() or [])[:10]:
            out.append({"name": name, "type": "Table"})
    finally:
        _arcpy.env.workspace = old
    return out


records = []
for _p in _PATHS:
    # GDB feature classes are not filesystem paths: trust arcpy.Exists first.
    rec = {"path": _p, "exists": bool(_os.path.exists(_p) or _arcpy.Exists(_p))}
    if not rec["exists"]:
        records.append(rec)
        continue
    rec["size"] = _safe(lambda p=_p: _os.path.getsize(p) if _os.path.isfile(p) else None)
    if _os.path.splitext(_p)[1].lower() in _IMAGE_EXT:
        # 图片只报存在/字节数；当成栅格去读值域既慢又没意义
        rec["kind"] = "Image"
        records.append(rec)
        continue
    if _arcpy.Exists(_p):
        desc = _safe(lambda p=_p: _arcpy.Describe(p))
        if desc is not None:
            sr = getattr(desc, "spatialReference", None)
            rec["kind"] = getattr(desc, "dataType", "") or ""
            rec["crs_name"] = getattr(sr, "name", "") if sr else ""
            rec["wkid"] = getattr(sr, "factoryCode", None) if sr else None
            rec["geom_type"] = getattr(desc, "shapeType", "") or ""
            rec["extent"] = _safe(lambda d=desc: [d.extent.XMin, d.extent.YMin, d.extent.XMax, d.extent.YMax])
            if rec["kind"] in ("FeatureClass", "ShapeFile") or rec["geom_type"]:
                rec["feature_count"] = _safe(lambda p=_p: int(_arcpy.management.GetCount(p)[0]))
                fields = _safe(lambda p=_p: _arcpy.ListFields(p), []) or []
                rec["fields"] = [f.name for f in fields]
                rec["geometry_valid"] = _safe(
                    lambda p=_p: int(_arcpy.management.GetCount(
                        _arcpy.management.MakeFeatureLayer(p, "lyr_check").getOutput(0))[0]) >= 0
                )
            if rec["kind"] == "Workspace":
                rec["contents"] = _safe(lambda p=_p: _workspace_contents(p), []) or []
            if getattr(desc, "dataType", "") == "RasterDataset":
                rec["band_count"] = _safe(lambda p=_p: int(_arcpy.Describe(p).bandCount))
                rec["raster_min"] = _safe(lambda p=_p: float(_arcpy.management.GetRasterProperties(p, "MINIMUM").getOutput(0)))
                rec["raster_max"] = _safe(lambda p=_p: float(_arcpy.management.GetRasterProperties(p, "MAXIMUM").getOutput(0)))
                rec["value_counts"] = _safe(lambda p=_p: _value_counts(p))
    records.append(rec)

set_result({"records": records})
'''


def _mtime_key(path: Path) -> float:
    """文件 mtime（取不到时返回 0）——识图缓存的失效依据。"""
    try:
        return path.stat().st_mtime
    except OSError:
        return 0.0


def _shrink_json(value: Any, budget: int, depth: int = 0) -> Any:
    """递归缩水 JSON（保持结构合法），给“内容太长”的验收材料用。

    存在的理由：直接把 JSON 字符串切到 max_chars 会截在字符串中间，
    ``json.loads`` 随即抛 JSONDecodeError，把整个任务拖死（实测踩到）。
    这里只截长字符串、只留前几个列表项，得到的仍是合法 JSON。
    """
    if depth > 6:
        return "…"
    if isinstance(value, str):
        room = max(16, budget // 4)
        return value if len(value) <= room else value[: room - 1] + "…"
    if isinstance(value, list):
        kept = [_shrink_json(item, max(32, budget // 2), depth + 1) for item in value[:3]]
        if len(value) > 3:
            kept.append(f"…（共 {len(value)} 项）")
        return kept
    if isinstance(value, dict):
        share = max(32, budget // max(1, len(value)))
        return {str(k): _shrink_json(v, share, depth + 1) for k, v in list(value.items())[:12]}
    return value


def _artifact_exists(path: str) -> bool:
    """已删除的产物不该再算产物（文件系统或 GDB 语义都试一下）。

    注意：本函数可能跑在**没有 arcpy 的解释器**里（benchmark/CLI 的 venv）。
    GDB 内的要素类/栅格在文件系统上根本不存在，只有 arcpy 能判——此时
    “判不了”不能当成“不存在”，否则会把合法产物剔除（14 届 4a-1 实测：
    finish 里列的 4 个 kde_* 栅格全被剔除，验收只说“缺失栅格元数据”，
    agent 空转到轮次上限）。所以无法用 arcpy 时，把 GDB 内路径当作存在，
    交给后面跑在内核里的 structural_check 去实测。
    """
    try:
        if Path(path).exists():
            return True
    except Exception:
        pass
    normalized = str(path).lower().replace("\\", "/")
    in_gdb = ".gdb/" in normalized
    try:
        import arcpy  # type: ignore

        return bool(arcpy.Exists(path))
    except Exception:
        # 没有 arcpy：GDB 内要素判不了，不要当不存在（见 docstring）
        return in_gdb


class Verifier:
    """Two-layer verifier: structural + semantic."""

    def __init__(
        self,
        *,
        workspace: str | Path,
        code_runner: Any = None,
        llm_client: Any = None,
        min_image_bytes: int = 8_000,
        hygiene_mode: str = "warn",
        vision_mode: str = "warn",
        hygiene_max_duplicate_families: int = 0,
        hygiene_ratio_limit: float = 5.0,
        hygiene_forbid_suffixes: list[str] | None = None,
    ):
        self.workspace = Path(workspace)
        self.code_runner = code_runner
        self.llm_client = llm_client
        self.min_image_bytes = min_image_bytes
        # 交付卫生：warn（默认，仅提醒）| block（重复中间件/过程文件算验收不通过）| off
        self.hygiene_mode = str(hygiene_mode or "warn").lower()
        # 卫生判据参数（与配方侧的 deliverable_hygiene_ok 用同一套键，
        # 以前这里硬编码 0 / 5.0，导致同一份交付物“配方判不过、验收判过”）。
        self.hygiene_max_duplicate_families = max(0, int(hygiene_max_duplicate_families or 0))
        self.hygiene_ratio_limit = max(0.0, float(hygiene_ratio_limit or 0.0))
        self.hygiene_forbid_suffixes = (
            [str(item).lower() for item in hygiene_forbid_suffixes]
            if hygiene_forbid_suffixes
            else None
        )
        # 图面识图质检：让识图模型看图，判定中文是否可读/图面是否被裁；warn|block|off
        self.vision_mode = str(vision_mode or "warn").lower()
        #: 识图结论缓存：``(路径, mtime) -> 结论``。
        #: 同一批产物在一个 run 里会被验两次（verify_outputs + finish），
        #: 没有缓存就要把每张图看两遍（实测验图开销高达 200s+）。
        self._vision_cache: dict[tuple[str, float], dict[str, Any]] = {}
        #: 语义验收结论缓存：``材料指纹 -> 结论``。
        #: ``verify_outputs`` 与 finish 的 ``verification`` 走的是同一个
        #: ``verify()``，同一批产物 + 同一份 summary 会各跑一次 45~64s 的
        #: 语义验收（实测组合任务 4 次 verify_outputs 共 206s）。材料没变就复用。
        self._semantic_cache: dict[str, dict[str, Any]] = {}
        #: 结构体检缓存：``签名 -> records``。
        #: 同一批产物一个 run 里会被验好几次（verify_outputs + 多次 finish），
        #: 每次都要跑一趟内核（实测 25 条 14~25s）。产物没变就别再问一次内核。
        self._structural_cache: dict[tuple, list[dict[str, Any]]] = {}

    # ------------------------------------------------------------- structural
    def structural_check(self, artifacts: list[str]) -> list[dict[str, Any]]:
        """Check existence and ArcPy metadata for artifacts."""
        paths = [str(p) for p in artifacts if str(p).strip()]
        if not paths:
            return []
        cache_key = self._structural_key(paths)
        cached = self._structural_cache.get(cache_key)
        if cached is not None:
            logger.debug("structural_check 命中缓存（%d 条）", len(cached))
            return [dict(record) for record in cached]
        results: list[dict[str, Any]] = []
        if self.code_runner is not None:
            code = _VERIFY_CODE.replace("{paths}", json.dumps(paths, ensure_ascii=False))
            outcome = self.code_runner.run(code, timeout=300)
            if outcome.ok and isinstance(outcome.result, dict):
                results = list(outcome.result.get("records", []))
        # Ensure every artifact has a record even if ArcPy check failed.
        seen = {r.get("path") for r in results}
        for path in paths:
            if path not in seen:
                # 内核检查失败时不能退回文件系统判断：GDB 内要素类/栅格会误报“产出不存在”，
                # 反而把 agent 逼去重建已有数据。用 arcpy 感知的存在性判断。
                exists = _artifact_exists(path)
                target = Path(path)
                results.append(
                    {
                        "path": path,
                        "exists": exists,
                        "size": target.stat().st_size if exists and target.is_file() else None,
                    }
                )
        for record in results:
            path = str(record.get("path", ""))
            if Path(path).suffix.lower() in {".png", ".jpg", ".jpeg", ".bmp"}:
                record["image"] = self._check_image(Path(path))
        # 读栅格会生成 .aux.xml，把父目录 mtime 改掉：用**读完之后**的签名当键，
        # 否则下一次永远 miss（实测第一次读完后第二、三次验收还会各花 20s+）。
        self._structural_cache[self._structural_key(paths)] = [dict(record) for record in results]
        return results

    def _structural_key(self, paths: list[str]) -> tuple:
        """产物清单 + 每个路径的 (mtime, size) 签名。

        GDB 内的要素/栅格在文件系统上不存在，退一步用其父目录（``x.gdb``）的 mtime：
        库内增删条目会改变它。
        """
        parts: list[tuple[str, float, int | None]] = []
        dir_cache: dict[str, tuple[float, int]] = {}
        for path in paths:
            target = Path(path)
            try:
                stat = target.stat()
            except OSError:
                stat = None
            if stat is not None and not target.is_dir():
                parts.append((path, round(stat.st_mtime, 3), stat.st_size))
                continue
            # 目录形态的产物（``output/x.gdb`` 本身就会被 _discover_outputs 当产物）：
            # 目录自身的 mtime 不随库内数据文件变化，必须看目录里所有文件。
            dir_target = target if stat is not None else target.parent
            folder = str(dir_target).lower()
            if folder not in dir_cache:
                dir_cache[folder] = self._dir_signature(dir_target)
            mtime, size = dir_cache[folder]
            parts.append((path, mtime, size))
        return tuple(sorted(parts))

    @staticmethod
    def _dir_signature(folder: Path) -> tuple[float, int]:
        """目录内所有文件的 (最大 mtime, 总大小)。

        只看目录自身的 mtime 不够：**原地改库内条目**（追加要素、改属性、重算值）
        只改数据文件，不改目录时间戳 → 缓存命中，验收拿到的还是旧 feature_count。
        """
        newest = 0.0
        total = 0
        try:
            items = list(folder.iterdir())
        except OSError:
            return (0.0, 0)
        for item in items:
            try:
                stat = item.stat()
            except OSError:
                continue
            if stat.st_mtime > newest:
                newest = round(stat.st_mtime, 3)
            total += stat.st_size
        return (newest, total)

    @staticmethod
    def _run_started_at(state: Any) -> float | None:
        """本次 run 的起始时间戳（只用来过滤“历史产物”）。取不到就不过滤。"""
        from datetime import datetime

        raw = str(getattr(state, "created_at", "") or "")
        if not raw:
            return None
        try:
            return datetime.fromisoformat(raw.replace("Z", "+00:00")).timestamp() - 1.0
        except Exception:
            return None

    def artifact_signature(self, paths: list[str]) -> tuple:
        """产物指纹（路径 + mtime/size + 库目录内文件），供 loop 判“产物有没有变”。

        只比路径不够：模型原地改同一个文件（或往库里补要素）在纯路径比较下
        等于“没改”，会让“同一理由重复拒绝”的降级判据误判。
        """
        return self._structural_key([str(item) for item in paths if str(item).strip()])

    def _merge_discovered(self, artifacts: list[str], discovered: list[str]) -> list[str]:
        """把 output/ 下实际存在、但没登记过的产出补进产物清单。

        实测：模型用 ``csv`` 模块写的 ``output/分布中心.csv`` 从未进过 artifacts
        （工具只从 set_result / 代码里的字面量路径提产物），验收看不到它，就一直
        报“缺失该 CSV”，模型反复补证也无法自证——这是 4 次 finish 连拒的主因之一。

        已声明库内具体条目时不再补整个 ``.gdb`` 目录：目录只是弱证据，而且会
        把“库里有哪几个数据集”这个问题又推回给模型。
        """
        merged = list(artifacts)
        have = {str(Path(item).resolve()).lower().replace("\\", "/") for item in merged}
        for path in discovered:
            key = str(Path(path).resolve()).lower().replace("\\", "/")
            if key in have:
                continue
            if key.endswith(".gdb") and any(item.startswith(key + "/") for item in have):
                continue
            merged.append(path)
            have.add(key)
        return merged

    def _discover_outputs(self, *, limit: int = 50, since: float | None = None) -> list[str]:
        """Best-effort discovery of produced files under workspace/output.

        扩展名清单与 tools 共用一份（以前两边各写一份，都漏了 Office 格式，
        导致 Word/PPT 产出发现不了）。
        """
        from .tools import GIS_OUTPUT_EXT, _NON_OUTPUT_EXT

        found: list[str] = []
        out_root = self.workspace / "output"
        if not out_root.exists():
            return found
        for item in sorted(out_root.rglob("*")):
            if len(found) >= limit:
                break
            name = item.name.lower()
            suffix = item.suffix.lower()
            if suffix in _NON_OUTPUT_EXT or name.startswith("~$"):
                continue  # 中间产物与 Office 临时文件
            # 过程件（tmp_/idw_/scratch_ 前缀）不是交付物
            if name.startswith(("tmp_", "temp_", "idw_", "scratch_", "~")):
                continue
            # 只收**本次 run** 产出的东西：交互式 workspace/output 从不按 run 清理，
            # 历史产物并进 artifacts 会让语义验收把“上次交过的”判成“这次有”。
            if since is not None:
                try:
                    if item.stat().st_mtime < since:
                        continue
                except OSError:
                    continue
            if item.is_dir() and name.endswith(".gdb"):
                found.append(str(item))
            elif item.is_file() and suffix in GIS_OUTPUT_EXT:
                found.append(str(item))
        return found

    def _check_image(self, path: Path) -> dict[str, Any]:
        if not path.exists():
            return {"ok": False, "reason": "missing"}
        size = path.stat().st_size
        if size < self.min_image_bytes:
            return {"ok": False, "reason": f"file too small ({size} bytes)"}
        try:
            from PIL import Image  # type: ignore
            import numpy as np  # type: ignore

            with Image.open(path) as img:
                gray = img.convert("L")
                arr = np.asarray(gray, dtype="float32")
            std = float(arr.std())
            mean = float(arr.mean())
            # A blank canvas has near-zero variance.
            ok = std > 3.0
            return {
                "ok": ok,
                "std": round(std, 2),
                "mean": round(mean, 2),
                "size": size,
                "reason": "" if ok else "image appears blank (low variance)",
            }
        except Exception as exc:
            logger.debug("image check skipped: %s", exc)
            return {"ok": True, "reason": f"image check unavailable: {exc}"}

    # --------------------------------------------------------------- semantic
    def semantic_check(self, state: Any, structural: list[dict[str, Any]]) -> dict[str, Any]:
        """Ask the LLM to verify requirements against artifacts/methodology."""
        if self.llm_client is None or state is None:
            return {"pass": True, "per_requirement": [], "missing": [], "note": "semantic check skipped"}
        requirements = [r.to_dict() for r in getattr(state, "requirements", [])]
        if not requirements:
            return {"pass": True, "per_requirement": [], "missing": [], "note": "no requirements"}
        payload = {
            "goal": state.goal,
            "requirements": requirements,
            "methodology": getattr(state, "methodology", ""),
            "final_summary": getattr(state, "final_summary", ""),
            "artifacts": structural,
            "tasklist": [t.to_dict() for t in getattr(state, "tasklist", [])],
            # 设计规格（.spec.json）的**实际内容**。
            # 实测坑：以前只把 structural（路径+存在性）给模型，模型看不到
            # class_bounds 之类的实际值，于是无论 agent 做什么都回“无法确认四图
            # 分级是否一致”/“缺失 .spec.json”，把 agent 逼到反复重做直至轮次上限
            # （14 届 4a-1 实测：验收 problems 明明是空的）。
            "spec_contents": self._read_spec_contents(),
        }
        cache_key = self._semantic_key(payload)
        cached = self._semantic_cache.get(cache_key)
        if cached is not None:
            logger.debug("semantic_check 命中缓存（材料未变）")
            return dict(cached)
        prompt = (
            "你是 GIS 成果验收专家。请对照需求清单逐条验收下面的产出。\n"
            "只输出一个 JSON 对象，格式：\n"
            '{"pass": true/false, "per_requirement": [{"id": "...", "status": "PASS|FAIL|PARTIAL", '
            '"evidence": "..."}], "missing": ["..."], "repair_hint": "下一步应修复什么"}\n'
            "判定标准：产物必须真实存在且满足需求（坐标系/字段/要素数/图层/地图要素等）。"
            "如果需求无法从证据判断，标 PARTIAL 并说明原因。\n\n"
            f"验收材料：\n{json.dumps(payload, ensure_ascii=False, default=str)[:24000]}"
        )
        try:
            response = self.llm_client.chat(
                [
                    {"role": "system", "content": "你只输出 JSON。"},
                    {"role": "user", "content": prompt},
                ],
                task_type="verify",
            )
            parsed = extract_json_object(response.content)
        except Exception as exc:
            logger.warning("semantic verification failed: %s", exc)
            return {"pass": True, "per_requirement": [], "missing": [], "note": f"llm error: {exc}"}
        if not isinstance(parsed, dict):
            return {"pass": True, "per_requirement": [], "missing": [], "note": "unparseable llm verdict"}
        parsed.setdefault("per_requirement", [])
        parsed.setdefault("missing", [])
        parsed.setdefault("repair_hint", "")
        # 模型自报的 ``pass`` 只当参考，不放行判据：它常因一条 PARTIAL 就写
        # ``pass:false``，而真正的否决判据（``verify()`` 里的 ``failed_reqs``）
        # 只认 FAIL。照抄自报值等于让模型用一条本来不拦交付的理由把整单否掉
        # （「跑完了却被自己误判否决」，DAIR-437）。按逐条结论重算。
        model_pass = bool(parsed.get("pass", False))
        failed = [
            item
            for item in (parsed.get("per_requirement") or [])
            if isinstance(item, dict) and str(item.get("status", "")).upper() == "FAIL"
        ]
        # 逐条结论为空时退回模型自报值（fail-closed）：模型写 ``pass:false`` 却
        # 没给任何 per_requirement 的回复，重算公式会算成 True 直接放行，等于把
        # 否决权交给「什么都没说」。没结论就认模型自己的判断（DAIR-441）。
        parsed["pass"] = (not failed) if parsed["per_requirement"] else model_pass
        #: 模型自报值留作观测信号：与重算值不一致说明模型的判定口径在漂。
        parsed["model_pass"] = model_pass
        if model_pass != parsed["pass"]:
            logger.warning(
                "语义验收模型自报 pass=%s，逐条结论有 %d 条 FAIL，按逐条结论记 pass=%s",
                model_pass,
                len(failed),
                parsed["pass"],
            )
        self._semantic_cache[cache_key] = dict(parsed)
        while len(self._semantic_cache) > 8:  # 一个 run 里产物变几次，够用
            self._semantic_cache.pop(next(iter(self._semantic_cache)))
        return parsed

    @staticmethod
    def _semantic_key(payload: dict[str, Any]) -> str:
        """验收材料（需求/产物/摘要/规格）的指纹。材料没变，结论就不会变。"""
        import hashlib

        raw = json.dumps(payload, ensure_ascii=False, sort_keys=True, default=str)
        return hashlib.sha1(raw.encode("utf-8")).hexdigest()

    def _read_spec_contents(self, *, limit: int = 6, max_chars: int = 1200) -> list[dict[str, Any]]:
        """读出产出目录下 ``*.spec.json`` 的关键内容，供语义验收核对。

        只取**判据相关**的字段（分级边界/渲染器决策），不把整份设计文档塞进 prompt：
        ``.spec.json`` 可达 8 KB，整份塞进去会挤掉其它证据。
        """
        out: list[dict[str, Any]] = []
        out_root = self.workspace / "output"
        if not out_root.exists():
            return out
        for path in sorted(out_root.rglob("*.spec.json")):
            if len(out) >= limit:
                break
            try:
                raw = json.loads(path.read_text(encoding="utf-8"))
            except Exception:
                continue
            if not isinstance(raw, dict):
                continue
            keys = (
                "class_bounds", "bounds", "break_values", "class_breaks",
                "legend_class_bounds", "explicit_bounds", "renderer", "decisions",
                "title", "theme", "region", "scale", "purpose",
            )
            picked = {k: raw[k] for k in keys if k in raw}
            if not picked:
                picked = {"keys": sorted(raw.keys())[:20]}
            text = json.dumps(picked, ensure_ascii=False, default=str)
            if len(text) > max_chars:
                # 超长时**不能直接截断再 json.loads**：截在字符串中间会得到
                # 非法 JSON 并抛 JSONDecodeError，把整个任务拖死（实测：有
                # 孤立的 .spec.json 内容不完整 → 验收阶段崩 → run 直接挂）。
                # 这里改成保留结构地递归缩水，实在不行就退成纯文本。
                picked = _shrink_json(picked, max_chars)
                text = json.dumps(picked, ensure_ascii=False, default=str)
                if len(text) > max_chars:
                    picked = {"note": "内容过长，已省略", "raw_prefix": text[: max(0, max_chars - 40)]}
            out.append({
                "path": str(path.relative_to(self.workspace)).replace("\\", "/"),
                "content": picked,
            })
        return out

    # -------------------------------------------------------------- hygiene
    def hygiene_findings(self) -> dict[str, Any]:
        """交付卫生观察：过程库重做残留、过程文件、体积比。

        默认只提醒（不阻断验收），因为工作过程中出现临时文件是正常的；
        ``hygiene_mode="block"`` 时把硬指标（重复中间件/过程文件）计入失败。
        """
        empty = {"ok": True, "problems": [], "warnings": [], "detail": ""}
        if self.hygiene_mode == "off":
            return empty
        try:
            from ..runtime.hygiene import dir_inventory, hygiene_report, summarize

            inventory, err = dir_inventory(self.code_runner, str(self.workspace / "output"))
            if inventory is None:
                return {**empty, "warnings": [f"卫生检查跳过: {err}"]}
            problems, warnings_out, detail = hygiene_report(
                inventory,
                max_duplicate_families=self.hygiene_max_duplicate_families,
                forbid_suffixes=self.hygiene_forbid_suffixes,
                ratio_limit=self.hygiene_ratio_limit,
            )
            return {
                "ok": not problems,
                "problems": problems,
                "warnings": warnings_out,
                "detail": detail,
                "summary": summarize(problems, warnings_out),
            }
        except Exception as exc:  # pragma: no cover - 卫生检查不能影响验收主流程
            logger.debug("hygiene check failed: %s", exc)
            return {**empty, "warnings": [f"卫生检查异常: {str(exc)[:120]}"]}

    # ---------------------------------------------------------------- vision
    _VISION_PROMPT = (
        "你是地图/图表质检员。请检查这张图，只输出一个 JSON 对象：\n"
        '{"text_ok": true/false, "issues": ["..."], "summary": "一句话结论"}\n'
        "判定要点：标题、图例、比例尺、坐标轴文字是否可读——**中文若显示为方框(口口口)或乱码则 text_ok=false**；"
        "另外检查：图面是否被裁切、是否大面积空白、图例是否遮挡主体、地图要素是否缺失。"
        "**该有的要素缺失同样算问题**：地图要有图名、图例、比例尺，缺哪个写哪个；"
        "统计图要有图名、坐标轴或图例、单位，不要求比例尺。"
        "**issues 只能来自上述判据**：判据之外的问题不要写进 issues，宁可留空。"
        "没有问题时 issues 为空数组、text_ok=true。"
    )

    #: 一次调用同时检查多张图时的提示词（省去每张一次网络往返）
    #:
    #: 口径必须与单张 :attr:`_VISION_PROMPT` **逐字一致**：DAIR-532 实测同一对图，
    #: 单张判 `ok=False`、批量判 `ok=True`（3/3 复现，间隔 2s、同模型）。批量结果被引擎
    #: 直接采用，比单张松就等于「图越多判得越松」。所以这里显式要求「逐张独立、判据同单张」，
    #: 并点明缺图例/比例尺也算不合格，避免模型把多图当成一次整体印象打分。
    _VISION_BATCH_PROMPT = (
        "你是地图/图表质检员。下面依次给出 {count} 张图（顺序与编号一致）。\n"
        "只输出一个 JSON 对象：\n"
        '{{"images": [{{"index": 1, "text_ok": true, "issues": [], "summary": "一句话结论"}}]}}\n'
        "判定要点：标题、图例、比例尺、坐标轴文字是否可读——**中文若显示为方框(口口口)或乱码则 text_ok=false**；"
        "另外检查：图面是否被裁切、是否大面积空白、图例是否遮挡主体、地图要素是否缺失。"
        "**缺少图例、比例尺、图名等要素同样算问题**（写进 issues）：地图要有图名、图例、比例尺，"
        "统计图要有图名、坐标轴或图例、单位，不要求比例尺。\n"
        "**issues 只能来自上述判据**：判据之外的问题不要写进 issues，宁可留空。\n"
        "判定口径与单张质检完全一致：**每张图独立判定**，某张图只要命中上述任一问题，"
        "该张就 `text_ok=false` 且 issues 非空，不得因为其它图正常、或整批看起来还行而放宽。\n"
        "images 数组必须包含全部 {count} 项，index 从 1 开始。"
    )

    def vision_check_images(self, paths: list[Path]) -> dict[int, dict[str, Any]]:
        """一次调用质检多张图，返回 ``{下标: 结论}``。

        为什么要批量：实测收尾验收对 5 张图**逐张串行**调用，一次 run 光验图
        就花了 200s+（占该 run 总耗时 82%）。一次请求带多张图，往返从 N 次降为 1 次。
        任何失败都退回“逐张检查”的结果（``{}`` = 让调用方自己回退）。
        """
        if self.vision_mode == "off" or self.llm_client is None or not paths:
            return {}
        config = getattr(self.llm_client, "config", None)
        can_see = getattr(config, "effective_vision", None)
        if can_see is None:
            can_see = bool(getattr(config, "vision", False))
        if not can_see:
            return {}
        if getattr(self.llm_client, "vision_rejected", False):
            return {}
        try:
            from ..runtime.image_input import as_data_url

            parts: list[dict[str, Any]] = [
                {
                    "type": "text",
                    "text": self._VISION_BATCH_PROMPT.format(count=len(paths)),
                }
            ]
            used = 0
            for path in paths:
                url = as_data_url(str(path))
                if not url:
                    continue
                used += 1
                parts.append({"type": "text", "text": f"第 {used} 张：{path.name}"})
                parts.append({"type": "image_url", "image_url": {"url": url}})
            if used == 0:
                return {}
            response = self.llm_client.chat(
                [
                    {"role": "system", "content": "你只输出 JSON。"},
                    {"role": "user", "content": parts},
                ],
                task_type="verify",
            )
            parsed = extract_json_object(response.content) or {}
            items = parsed.get("images") if isinstance(parsed, dict) else None
            if not isinstance(items, list):
                return {}
            out: dict[int, dict[str, Any]] = {}
            for item in items:
                if not isinstance(item, dict):
                    continue
                try:
                    index = int(item.get("index", 0)) - 1
                except Exception:
                    continue
                if 0 <= index < len(paths):
                    out[index] = self._normalize_vision(item, model=getattr(response, "model", ""))
            return out
        except Exception as exc:  # pragma: no cover - 识图失败退回逐张路径
            logger.debug("batch vision check failed: %s", exc)
            return {}

    @staticmethod
    def _normalize_vision(parsed: dict[str, Any], *, model: str = "") -> dict[str, Any]:
        """把识图结论归一成统一结构。"""
        text_ok = bool(parsed.get("text_ok", True))
        issues = [str(item) for item in (parsed.get("issues") or [])][:5]
        return {
            "ok": text_ok and not issues,
            "text_ok": text_ok,
            "issues": issues,
            "summary": str(parsed.get("summary", ""))[:200],
            "model": model,
        }

    def _vision_verdicts(self, records: list[dict[str, Any]]) -> None:
        """给每条图片产物填上 ``record["vision"]``（批量 + 缓存）。

        - **批量**：多张图一次调用看完（实测逐张串行时 5 张图要 200s+）；
        - **缓存**：以 ``(路径, mtime)`` 为键。同一批产物在一个 run 里会被验两次
          （``verify_outputs`` 与 ``finish``），第二次直接命中缓存；图片改了
          mtime 就自动失效。

        """
        if not records:
            return
        keys = [(str(r.get("path", "")), _mtime_key(Path(str(r.get("path", ""))))) for r in records]
        missing = [i for i, key in enumerate(keys) if key not in self._vision_cache]
        if missing:
            paths = [Path(keys[i][0]) for i in missing]
            verdicts = self.vision_check_images(paths) if len(paths) > 1 else {}
            if not verdicts and len(paths) == 1:
                verdicts = {0: self.vision_check_image(paths[0])}
            # 批量只回了部分下标 → 剩下的逐张补（否则那张图永远没有 vision 结论，
            # 等于「没验过」按通过处理，是 fail-open）。批量整体失败时也走这条路。
            for index in range(len(paths)):
                if index in verdicts:
                    continue
                verdicts[index] = self.vision_check_image(Path(keys[missing[index]][0]))
            for index, verdict in verdicts.items():
                if 0 <= index < len(missing):
                    self._vision_cache[keys[missing[index]]] = verdict
        for record, key in zip(records, keys):
            verdict = self._vision_cache.get(key)
            if verdict is not None:
                record["vision"] = verdict

    def vision_check_image(self, path: Path) -> dict[str, Any]:
        """用识图模型核对一张产出的图（中文可读性、图面完整性）。

        跳过条件：开关关闭、无 LLM、模型不支持识图、图片读不出来。
        任何异常都不影响验收主流程。
        """
        if self.vision_mode == "off" or self.llm_client is None:
            return {"ok": True, "skipped": True}
        config = getattr(self.llm_client, "config", None)
        can_see = getattr(config, "effective_vision", None)
        if can_see is None:
            can_see = bool(getattr(config, "vision", False))
        if not can_see:
            return {"ok": True, "skipped": True, "reason": "模型未开启识图"}
        try:
            from ..runtime.image_input import as_data_url

            url = as_data_url(str(path))
            if not url:
                return {"ok": True, "skipped": True, "reason": "图片无法读取"}
            response = self.llm_client.chat(
                [
                    {"role": "system", "content": "你只输出 JSON。"},
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": self._VISION_PROMPT},
                            {"type": "image_url", "image_url": {"url": url}},
                        ],
                    },
                ],
                task_type="verify",
            )
            parsed = extract_json_object(response.content) or {}
        except Exception as exc:  # pragma: no cover - 识图失败不影响验收
            logger.debug("vision check failed: %s", exc)
            return {"ok": True, "skipped": True, "reason": f"识图调用失败: {str(exc)[:120]}"}
        return self._normalize_vision(parsed, model=getattr(response, "model", ""))

    # ----------------------------------------------------------------- verify
    def compliance_check(self, artifacts: list[str]) -> dict[str, Any]:
        """汇总本次产物的合规自检（``create_map`` 写的 ``.compliance.json`` 边车）。

        只读文件 + 跑规则（毫秒级），不碰 arcpy、不调模型。没有边车的产物
        （配方出图、旧版本出图）不计入，也不扣分 —— 没记录不等于有问题，
        但会在 ``checked`` 里如实写 0，不冒充“查过了」。
        """
        from ..compliance import NOTICE
        from ..compliance.store import aggregate, collect_reports

        try:
            entries = collect_reports(artifacts)
            return aggregate(entries)
        except Exception as exc:  # pragma: no cover - 汇总异常不许把验收带崩
            logger.debug("合规汇总失败: %s", exc)
            return {
                "level": "none",
                "blocked": False,
                "checked": 0,
                "images": [],
                "counts": {"block": 0, "warn": 0, "info": 0},
                "findings": [],
                "problems": [],
                "summary": f"合规闸门：汇总失败（{str(exc)[:80]}）",
                "notice": NOTICE,
            }

    def verify(self, state: Any) -> dict[str, Any]:
        """Full verification of the current state."""
        # 已删除的产物（如误建后又清理的目录）要从产物清单里剔除，
        # 否则验收会一直报错，把 agent 逼去追根本不存在的文件。
        artifacts = [path for path in (getattr(state, "artifacts", []) or []) if _artifact_exists(str(path))]
        if state is not None and hasattr(state, "artifacts"):
            state.artifacts = artifacts
        since = self._run_started_at(state)
        if not artifacts:
            # Outputs exist on disk but were never registered (e.g. code did
            # not set_result the paths) — discover them instead of failing.
            artifacts = self._discover_outputs(since=since)
            if artifacts and state is not None:
                for path in artifacts:
                    state.add_artifact(path)
        else:
            # 登记过一部分也要补：CSV/报告这类由普通 Python IO 写出的文件
            # 不会被工具提产物，漏了就让验收永远看不到（见 _merge_discovered）。
            artifacts = self._merge_discovered(artifacts, self._discover_outputs(since=since))
        problems: list[str] = []
        out_root = str((self.workspace / "output").resolve()).lower()
        ws_root = str(self.workspace.resolve()).lower()
        # workspace 之外的路径根本不是本次产出（ArcGIS 自带模板 aprx、用户 Documents 下的
        # 工程），是模型把工具回参当产物登记进来的。这种直接剔除，不要当成 blocked 问题——
        # 否则验收每次都不通过，agent 会空转到轮次上限（14 届 4a-1 实测：断言 7/7 全过
        # 却 status=max_turns）。真正该报的只是“在 workspace 内、但不在 output/ 下”。
        inside: list[str] = []
        for path in artifacts:
            resolved = str(Path(path).resolve()).lower()
            if not resolved.startswith(ws_root):
                continue
            inside.append(path)
            if not resolved.startswith(out_root):
                problems.append(f"产出不在 output 目录内: {path}")
        if state is not None and hasattr(state, "artifacts"):
            state.artifacts = inside
        artifacts = inside
        if not artifacts:
            problems.append("没有任何产出文件")
        # 结构体检要在剔除外部路径**之后**做，否则会去读 Blank.aprx 之类的无关文件。
        structural = self.structural_check(artifacts)
        # 内核（有 arcpy）才判得准 GDB 内的要素类/栅格是否存在。模型中途建的
        # 中间产物（tmp_train / idw_p1 之类）删掉后仍留在 artifacts 里，若在此
        # 报“产出不存在”，验收就永远不过 —— 14 届任务二a 实测：模型被逼着重建
        # 已删的中间件，空转到 60 轮上限后改去建 result_data_v2.gdb。
        # 正确做法：以内核结论为准静默剔除，缺的交付物交给语义验收去点名。
        alive: list[str] = []
        for record in structural:
            if record.get("exists"):
                alive.append(str(record.get("path", "")))
        if state is not None and hasattr(state, "artifacts"):
            state.artifacts = alive
        if artifacts and not alive:
            # 登记过的产出全都不在了：这不是“中间件被清理”，是真的什么都没交。
            problems.append("没有任何产出文件（登记的产出均已不存在）")
        for record in structural:
            if not record.get("exists"):
                continue
            if record.get("feature_count") == 0:
                problems.append(f"产出为空（0 要素）: {record.get('path')}")
            if isinstance(record.get("image"), dict) and not record["image"].get("ok"):
                problems.append(
                    f"图片可能为空白: {record.get('path')} ({record['image'].get('reason')})"
                )

        semantic = self.semantic_check(state, structural)
        hygiene = self.hygiene_findings()
        if hygiene.get("problems") and self.hygiene_mode == "block":
            problems.extend(f"交付卫生: {item}" for item in hygiene["problems"])

        # 合规闸门（P1-2）：只汇总 create_map 自己写的自检结论；阻断级否决交付。
        compliance = self.compliance_check(artifacts)
        blocked_findings = [
            item for item in (compliance.get("findings") or []) if item.get("level") == "block"
        ]

        # 图面识图质检：中文是否可读、图例/图名是否齐全（模型支持识图时）
        vision_warnings: list[str] = []
        image_records = [r for r in structural if isinstance(r.get("image"), dict)]
        self._vision_verdicts(image_records)
        for record in image_records:
            verdict = record.get("vision")
            if not isinstance(verdict, dict):
                continue
            if verdict.get("skipped"):
                # 识图链路故障 ≠ 交付缺陷：不进 problems（网关抖一下不该整批判红），
                # 但必须留痕——block 下静默放行等于「看见了才拦」这句承诺不成立。
                reason = str(verdict.get("reason", ""))
                if (
                    reason.startswith("识图调用失败")
                    or reason.startswith("模型未开启识图")
                    or reason.startswith("图片无法读取")
                ):
                    name = Path(str(record.get("path", ""))).name
                    vision_warnings.append(f"图面质检跳过（{name}）: {reason}")
                continue
            if not verdict.get("ok"):
                name = Path(str(record.get("path", ""))).name
                detail = verdict.get("summary") or "；".join(verdict.get("issues") or [])
                message = f"图面质检（{name}）: {detail or '模型判定图面有问题'}"
                if self.vision_mode == "block":
                    problems.append(message)
                else:
                    vision_warnings.append(message)

        missing = [str(m) for m in (semantic.get("missing") or [])]
        failed_reqs = [
            item
            for item in (semantic.get("per_requirement") or [])
            if str(item.get("status", "")).upper() == "FAIL"
        ]
        passed = (
            bool(semantic.get("pass", True))
            and not problems
            and not missing
            and not failed_reqs
            and not blocked_findings
        )

        summary_bits = []
        if problems:
            summary_bits.append("结构检查问题: " + "；".join(problems[:5]))
        if missing:
            summary_bits.append("缺失: " + "；".join(missing[:5]))
        if failed_reqs:
            summary_bits.append("未满足需求: " + "；".join(str(r.get("id")) for r in failed_reqs[:5]))
        if hygiene.get("summary"):
            prefix = "卫生问题: " if self.hygiene_mode == "block" else "卫生提醒: "
            summary_bits.append(prefix + str(hygiene["summary"])[:240])
        if vision_warnings:
            summary_bits.append("图面提醒: " + "；".join(vision_warnings[:2])[:240])
        if compliance.get("checked") and (compliance.get("findings") or compliance.get("problems")):
            # 阻断项放最前面：它是这次验收最硬的理由；提示级放最后，不扰民
            if blocked_findings:
                summary_bits.insert(0, str(compliance.get("summary", ""))[:300])
            else:
                summary_bits.append(str(compliance.get("summary", ""))[:300])
        if passed:
            # 通过也要把提醒带上（合规警告/卫生提醒/图面提醒）：只报"验收通过"
            # 等于把非阻断问题吞掉，用户看不到“图能交付但缺什么”。
            summary = "验收通过" + (f"（{' | '.join(summary_bits)}）" if summary_bits else "")
        else:
            summary = "验收未通过：" + " | ".join(summary_bits)

        base_hint = str(semantic.get("repair_hint", "") or "")
        compliance_hint = " ".join(str(item.get("advice") or "") for item in blocked_findings[:2]).strip()
        if blocked_findings:
            repair_hint = (compliance_hint + (" " + base_hint if base_hint else "")).strip() or (
                "按合规阻断项补齐审图号或未送审水印后再交付"
            )
        else:
            repair_hint = base_hint or ("；".join(problems[:5]) if problems else "")

        return {
            "pass": passed,
            "summary": summary,
            "structural": structural,
            "semantic": semantic,
            "hygiene": hygiene,
            "compliance": compliance,
            #: 合规阻断不许“同一理由重复拒三次就降级放行”（见 loop._handle_finish）：
            #: 版面问题可以商量，未审图的国界图不行。
            "hard_block": bool(blocked_findings),
            "missing": missing,
            "problems": problems,
            "repair_hint": repair_hint,
        }
