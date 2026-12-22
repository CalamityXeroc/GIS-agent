# -*- coding: utf-8 -*-
"""模块 D：10 维 VLM Visual Spatial Critic 盲评 + ``patch_spec`` 自动重绘闭环。

严格落地 DAIR-565 v1.1 §3.3–§3.7 与 DAIR-580 实证约束：
1. **不依赖 ``response_format``**：裸 JSON Prompt + V1 严格解析（失败重试 1 次并可用 ``extract_json_object`` 兜底）；
2. **校验器权威重算总分（V3）**：严禁采信模型自报 ``total``，一律按权重重算 ``calc_total``，``|Δ| > 0.5`` 记 ``total_mismatch``；
3. **10 维硬门禁（V2/V4）**：强制 10 键 0–10 整数，放行需 ``calc_total >= 85`` ∧ ``min_dim >= 6`` ∧ ``scores["2"] >= 8`` ∧ ``scores["8"] >= 8``；
4. **``patch_spec`` 严格白名单（V5）**：出现白名单外 op 整份 patch 拒收（保留评分）；
5. **``不可判`` 隔离（V6）**：不计入 ``min``，≥3 维自动降 ``advisory``；
6. **幂等缓存（V7）**：键为 ``sha256(image)|sha256(prompt)|model|rubric``，重绘后图变即失效；
7. **无头自动重绘闭环 ``render_and_refine_map``**：含 4 类早停护栏（最多 3 轮、连续 2 轮无改善早停输出 ``carto_unresolved``、重复 patch 停机、``must_not_change`` 校验和不变回滚 + 预算护栏）。
"""

from __future__ import annotations

import base64
import copy
import hashlib
import io
import json
import logging
import re
import shutil
import tempfile
import time
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from ..engine.tool_codec import extract_json_object
from . import design as design_mod
from . import gate as gate_mod
from . import render_py
from .profiles import load_profile

logger = logging.getLogger(__name__)

RUBRIC_ID = "s8_carto_10d"
SCHEMA_VERSION = "s8_carto_10d/1"

#: 10 维评分权重（总和 = 100；总分 = Σ(score_i × weight_i) / 10）
WEIGHTS: dict[str, int] = {
    "1": 10,
    "2": 15,
    "3": 10,
    "4": 10,
    "5": 10,
    "6": 10,
    "7": 10,
    "8": 10,
    "9": 10,
    "10": 5,
}
DIMS: tuple[str, ...] = tuple(str(i) for i in range(1, 11))
UNMEASURABLE = "不可判"
TOTAL_TOL = 0.5
MIN_SCORE = 6
MIN_TOTAL = 85.0
HARD_DIMS: tuple[str, ...] = ("2", "8")  # 四要素物理合法性 + 图数一致：不允许被加权平均掉

#: DAIR-565 §3.6 + DAIR-580 §1.2 白名单正则
PATCH_OP_RE = re.compile(
    r"^(legend\.(move|precision)|classification\.method|colorbar\.(bounds|diverging_center)"
    r"|labels\.(top_k|repel)|font\.min_pt|scalebar\.mode|inset\.add|title\..+|frame\..+)$"
)

#: DAIR-580 §1.1 定稿 10 维盲评去标识 Prompt（verbatim，示例已通过 validate_review 校验）
CARTO_10D_BLIND_PROMPT = """【角色】
你是地图出版审稿人（Visual Spatial Critic）。任务是**找出缺陷**，不是确认合格。

【输入】
一张地图图片 + 结构化附表（下方 FACTS 块）。你不知道这张图由谁、用什么工具、第几轮生成。

【禁止】
1. 不得引用生成日志、文件名、代码、路径或轮次；不得因"看起来专业"给高分。
2. 不得给"整体不错""有待提高"这类无定位评价。每条缺陷必须定位到具体图元（图名 / 图例 / 比例尺 / 指北针 / 主图框 / 某类注记）。
3. 看不到就说看不到：该维 defect 写"不可判"，confidence 降低，**不要**凭想象补缺陷。
4. 不得把 FACTS 里已确定性判红的项重复计为新缺陷；FACTS 判绿而图上明显冲突时，以图为准并在 defect 中注明"与 FACTS 冲突"。

【10 维评分（0–10 整数；括号内为权重）】
1. 中文与字体可读性（10）
   0=方框/乱码/字号不可辨；5=可读但有 <6pt 文字；8=全部可读、层级清楚；10=出版级排版，字号/字距/字重成体系
2. 四要素完备与物理合法性（15）— 图名/图例/比例尺/指北针
   0=缺 2 项以上或比例尺与投影矛盾；5=齐全但比例尺/指北针与投影不匹配；8=齐全且物理合法；10=齐全且互相印证（经纬网+收敛角+分纬比例尺）
3. 图例不压盖主体（10）
   0=图例盖住核心数据区；5=压盖但未遮挡关键要素；8=完全不压盖数据；10=图例位置与版面重心协同
4. 分级层次清晰（10）
   0=单一级别占 >90%；5=有明显断层（>70% 落一级）；8=各级占比均衡可读；10=分级与分布形态（偏态/重尾）匹配
5. 色带语义匹配（10）
   0=分类用连续色 / 发散未锚零；5=语义基本正确但色盲不安全；8=语义正确且色盲可分；10=色带与业务语义（增减/等级/密度）精确对应
6. 注记无重叠裁切（10）
   0=大面积重叠不可读；5=局部重叠；8=无重叠无裁切；10=避让后仍保留 Top-K 极值标注
7. 多图一致性（10）
   0=色标/比例尺各图不同；5=部分一致；8=全部一致；10=一致且共享统一图例与图序说明（单图任务此维按 8 计，并在 defect 写"单图，不适用"）
8. 图数一致（10）
   0=图例/标题数值与附表矛盾；5=单位或量纲不一致；8=数值与附表一致；10=一致且给出数据来源与口径注记
9. 合规要素呈现（10）
   0=缺审图号/边界要素（涉中国地图）；5=有但位置/格式不规范；8=规范；10=规范且附合规说明（非中国地图任务此维按 8 计并注明"不适用"）
10. 出版级构图美感（5）
   0=版面失衡、留白混乱；5=可用但不精致；8=专业水准；10=可直接用于期刊/评审

【输出】
只输出**一个** JSON 对象，不要 Markdown 代码块，不要任何前后解释：

{
  "schema_version": "s8_carto_10d/1",
  "rubric": "s8_carto_10d",
  "scores": {"1": 8, "2": 9, "3": 7, "4": 8, "5": 9, "6": 7, "7": 8, "8": 9, "9": 8, "10": 7},
  "per_dim": {
    "1": {"defect": "无", "fix": "无"},
    "2": {"defect": "无", "fix": "无"},
    "3": {"defect": "图例框压住主数据区右下约 12%", "fix": "legend.move=outside_bottom"},
    "4": {"defect": "无", "fix": "无"},
    "5": {"defect": "无", "fix": "无"},
    "6": {"defect": "左上 5 条注记叠压不可读", "fix": "labels.repel=true，仅保留 Top-15"},
    "7": {"defect": "单图，不适用", "fix": "无"},
    "8": {"defect": "无", "fix": "无"},
    "9": {"defect": "非中国地图，不适用", "fix": "无"},
    "10": {"defect": "无", "fix": "无"}
  },
  "total": 81.0,
  "verdict": "fail",
  "confidence": 0.7,
  "patch_spec": [
    {"op": "legend.move", "value": "outside_bottom", "reason": "dim3 图例压盖主数据区"},
    {"op": "labels.repel", "value": true, "reason": "dim6 注记碰撞"}
  ]
}

硬约束：
- `scores` 必须恰好含 "1"–"10" 十个键，值为 0–10 的**整数**；`per_dim` 必须同样含十个键（**示例已给满 10 键，照抄不要精简**）。
- `total` 由你自己按 `Σ(score_i × weight_i) / 10` 计算（权重见上），保留 1 位小数；校验器会重算，不一致以校验器为准。
- `verdict` 判定：`total ≥ 85` 且 `min(scores) ≥ 6` 且 `scores["2"] ≥ 8` 且 `scores["8"] ≥ 8` → `"pass"`，否则 `"fail"`。
- `patch_spec` 只允许 §3.6 白名单 op：`legend.move` / `legend.precision` / `classification.method` / `colorbar.bounds` / `colorbar.diverging_center` / `labels.top_k` / `labels.repel` / `font.min_pt` / `scalebar.mode` / `inset.add` / `title.*` / `frame.*`；无缺陷给空数组。

【FACTS（确定性 QC 已测结果，可作为交叉校验，不含缺陷名称）】
{facts_json}
"""

#: DAIR-580 §1.2 严格 JSON Schema
CARTO_10D_SCHEMA: dict[str, Any] = {
    "$schema": "https://json-schema.org/draft/2020-12/schema",
    "$id": SCHEMA_VERSION,
    "type": "object",
    "additionalProperties": False,
    "required": ["schema_version", "rubric", "scores", "per_dim", "total", "verdict", "confidence", "patch_spec"],
    "properties": {
        "schema_version": {"const": SCHEMA_VERSION},
        "rubric": {"const": RUBRIC_ID},
        "scores": {
            "type": "object",
            "additionalProperties": False,
            "minProperties": 10,
            "maxProperties": 10,
            "required": list(DIMS),
            "patternProperties": {"^(10|[1-9])$": {"type": "integer", "minimum": 0, "maximum": 10}},
        },
        "per_dim": {
            "type": "object",
            "additionalProperties": False,
            "minProperties": 10,
            "maxProperties": 10,
            "required": list(DIMS),
            "patternProperties": {
                "^(10|[1-9])$": {
                    "type": "object",
                    "additionalProperties": False,
                    "required": ["defect", "fix"],
                    "properties": {
                        "defect": {"type": "string", "minLength": 1, "maxLength": 240},
                        "fix": {"type": "string", "minLength": 1, "maxLength": 240},
                    },
                }
            },
        },
        "total": {"type": "number", "minimum": 0, "maximum": 100},
        "verdict": {"enum": ["pass", "fail"]},
        "confidence": {"type": "number", "minimum": 0, "maximum": 1},
        "patch_spec": {
            "type": "array",
            "maxItems": 10,
            "items": {
                "type": "object",
                "additionalProperties": False,
                "required": ["op", "value", "reason"],
                "properties": {
                    "op": {"type": "string", "pattern": PATCH_OP_RE.pattern},
                    "value": {},
                    "reason": {"type": "string", "minLength": 4, "maxLength": 200},
                },
            },
        },
    },
}

_MODULE_CACHE: dict[str, dict[str, Any]] = {}


# ------------------------------------------------------------ V1–V7 校验器

def calc_total(scores: Mapping[str, Any]) -> float:
    """``Σ(score_i × weight_i) / 10`` —— 唯一的权威总分口径（V3）。"""
    return round(sum(int(scores[d]) * WEIGHTS[d] for d in DIMS) / 10.0, 1)


def computed_verdict(scores: Mapping[str, Any], *, exclude: Sequence[str] = ()) -> bool:
    """V4 放行判据：``calc_total >= 85`` ∧ ``min(usable) >= 6`` ∧ ``score2 >= 8`` ∧ ``score8 >= 8``。"""
    excluded = set(exclude or ())
    usable = [d for d in DIMS if d not in excluded]
    if not usable:
        return False
    return (
        calc_total(scores) >= MIN_TOTAL
        and min(int(scores[d]) for d in usable) >= MIN_SCORE
        and all(int(scores[d]) >= 8 for d in HARD_DIMS)
    )


def cache_key(
    image_path: str | Path,
    prompt_text_or_path: str | Path,
    model: str,
    rubric: str = SCHEMA_VERSION,
) -> str:
    """V7 幂等缓存键：``sha256(image_bytes) | sha256(prompt) | model | rubric``。"""
    img_bytes = Path(image_path).read_bytes()
    img_sha = hashlib.sha256(img_bytes).hexdigest()
    p_str = str(prompt_text_or_path)
    p_candidate = Path(p_str)
    if "\n" not in p_str and len(p_str) < 260 and p_candidate.is_file():
        prompt_sha = hashlib.sha256(p_candidate.read_bytes()).hexdigest()
    else:
        prompt_sha = hashlib.sha256(p_str.encode("utf-8")).hexdigest()
    return hashlib.sha256(f"{img_sha}|{prompt_sha}|{model}|{rubric}".encode("utf-8")).hexdigest()


def is_whitelisted_op(op: str) -> bool:
    """检查单个 ``patch_spec`` op 是否在 DAIR-565 §3.6 / DAIR-580 §1.2 白名单内。"""
    return bool(PATCH_OP_RE.match(str(op or "").strip()))


def validate_review(payload: Mapping[str, Any] | str, *, strict_json: bool = True) -> dict[str, Any]:
    """按 DAIR-580 §1.3 规则 V1–V6 校验 10 维 VLM 盲评结果。

    权威输出字段：
    - ``ok``: 结构校验是否合法（V1/V2/V5 数组类型）
    - ``calc_total`` / ``total``: **校验器按权重重算的唯一权威总分**（严禁信任模型自报）
    - ``declared_total`` / ``total_delta`` / ``total_mismatch``: 模型自报值与偏差观测
    - ``verdict``: 校验器按 V4 重算的唯一权威判定（``"pass"`` | ``"fail"``）
    - ``min_dim``: 剔除 ``unmeasured_dims`` 后的最短板分
    - ``patch_rejected`` / ``accepted_patch_spec``: 白名单过滤后的安全补丁列表（出现未知 op 整份拒收）
    - ``unmeasured_dims`` / ``level``: ``不可判`` 列表及等级（≥3 维降 ``advisory``）
    """
    out: dict[str, Any] = {
        "ok": True,
        "invalid_reasons": [],
        "warnings": [],
        "unmeasured_dims": [],
        "level": "blocking",
        "total_mismatch": False,
        "verdict_mismatch": False,
        "patch_rejected": False,
        "accepted_patch_spec": [],
    }

    # V1 严格 JSON（不依赖 response_format，拒绝 Markdown 代码块包裹）
    parsed: Any = payload
    if isinstance(payload, str):
        text = payload.strip()
        if text.startswith("```"):
            if strict_json:
                out["invalid_reasons"].append("V1: content 被 Markdown 代码块包裹")
                out["ok"] = False
                return out
            extracted = extract_json_object(text)
            if not isinstance(extracted, dict):
                out["invalid_reasons"].append("V1: Markdown 代码块内无合法 JSON 对象")
                out["ok"] = False
                return out
            parsed = extracted
        else:
            try:
                parsed = json.loads(text)
            except Exception as exc:
                if not strict_json:
                    extracted = extract_json_object(text)
                    if isinstance(extracted, dict):
                        parsed = extracted
                    else:
                        out["invalid_reasons"].append(f"V1: JSON 解析失败 {exc}")
                        out["ok"] = False
                        return out
                else:
                    out["invalid_reasons"].append(f"V1: JSON 解析失败 {exc}")
                    out["ok"] = False
                    return out

    if not isinstance(parsed, Mapping):
        out["invalid_reasons"].append("V1: 顶层不是对象")
        out["ok"] = False
        return out

    # V2 10 键强校验 + 0–10 整数（显式拒绝 bool；缺键不补齐直接 invalid）
    scores = parsed.get("scores")
    per_dim = parsed.get("per_dim")
    if not isinstance(scores, Mapping):
        out["invalid_reasons"].append("V2: scores 缺失或不是对象")
    if not isinstance(per_dim, Mapping):
        out["invalid_reasons"].append("V2: per_dim 缺失或不是对象")
    if out["invalid_reasons"]:
        out["ok"] = False
        return out
    assert isinstance(scores, Mapping) and isinstance(per_dim, Mapping)

    for name, block in (("scores", scores), ("per_dim", per_dim)):
        missing = [d for d in DIMS if d not in block]
        extra = [k for k in block if k not in DIMS]
        if missing:
            out["invalid_reasons"].append(f"V2: {name} 缺键 {missing}")
        if extra:
            out["invalid_reasons"].append(f"V2: {name} 多余键 {extra}")
    if out["invalid_reasons"]:
        out["ok"] = False
        return out

    bad = [
        d
        for d in DIMS
        if isinstance(scores[d], bool) or not isinstance(scores[d], int) or not (0 <= scores[d] <= 10)
    ]
    if bad:
        out["invalid_reasons"].append(f"V2: scores 非 0–10 整数 {bad}")
        out["ok"] = False
        return out

    for d in DIMS:
        entry = per_dim[d]
        if not isinstance(entry, Mapping) or not str(entry.get("defect") or "").strip():
            out["invalid_reasons"].append(f"V2: per_dim[{d}] 缺 defect")
            out["ok"] = False
    if not out["ok"]:
        return out

    # V6 不可判 → unmeasured（不计入 min），≥3 维降 advisory
    unmeasured = tuple(d for d in DIMS if str(per_dim[d].get("defect") or "").strip() == UNMEASURABLE)
    out["unmeasured_dims"] = list(unmeasured)
    if len(unmeasured) >= 3:
        out["level"] = "advisory"
        out["warnings"].append(f"V6: {len(unmeasured)} 维不可判 → 降 advisory")

    # V3 total 必须由校验器按权重重算（严禁信任模型自报）
    calc = calc_total(scores)
    declared = parsed.get("total")
    out["calc_total"] = calc
    out["total"] = calc  # 权威口径
    out["declared_total"] = declared
    out["scores"] = {d: int(scores[d]) for d in DIMS}
    out["per_dim"] = {d: {"defect": str(per_dim[d].get("defect") or ""), "fix": str(per_dim[d].get("fix") or "")} for d in DIMS}
    usable = [d for d in DIMS if d not in unmeasured]
    out["min_dim"] = min((int(scores[d]) for d in usable), default=0)

    if isinstance(declared, bool) or not isinstance(declared, (int, float)):
        out["warnings"].append("V3: 未给有效 total，按校验器重算值")
        out["total_delta"] = None
    else:
        delta = round(float(declared) - calc, 2)
        out["total_delta"] = delta
        if abs(delta) > TOTAL_TOL:
            out["total_mismatch"] = True
            out["warnings"].append(f"V3: total_mismatch 自报 {declared} ≠ 重算 {calc}（Δ={delta:+}），以重算为准")

    # V4 放行判据与声明一致性
    should_pass = computed_verdict(scores, exclude=unmeasured)
    out["verdict"] = "pass" if should_pass else "fail"
    out["declared_verdict"] = parsed.get("verdict")
    if parsed.get("verdict") != out["verdict"]:
        out["verdict_mismatch"] = True
        out["warnings"].append(f"V4: 自报 verdict={parsed.get('verdict')} ≠ 重算 {out['verdict']}，以重算为准")

    confidence = parsed.get("confidence")
    if isinstance(confidence, (int, float)) and not isinstance(confidence, bool):
        out["confidence"] = round(max(0.0, min(1.0, float(confidence))), 3)
    else:
        out["confidence"] = 0.0

    # V5 patch_spec 严格白名单（任一未知 op → 整份 patch 拒收，评分保留）
    ops = parsed.get("patch_spec")
    if ops is None:
        ops = []
    if not isinstance(ops, list):
        out["invalid_reasons"].append("V5: patch_spec 不是数组")
        out["ok"] = False
        return out

    unknown: list[str] = []
    accepted: list[dict[str, Any]] = []
    missing_reason: list[str] = []
    for item in ops:
        if not isinstance(item, Mapping):
            unknown.append(str(item))
            continue
        op_name = str(item.get("op") or "").strip()
        if not is_whitelisted_op(op_name):
            unknown.append(op_name)
            continue
        reason = str(item.get("reason") or "").strip()
        if len(reason) < 4:
            missing_reason.append(op_name)
            continue
        accepted.append({"op": op_name, "value": item.get("value"), "reason": reason})

    if unknown:
        out["patch_rejected"] = True
        out["accepted_patch_spec"] = []
        out["warnings"].append(f"V5: 未知 op {unknown} → 整份 patch 拒收（评分保留）")
    else:
        out["accepted_patch_spec"] = accepted
    if missing_reason:
        out["warnings"].append(f"V5: op 缺有效 reason {missing_reason} → 已丢弃")

    return out


# ------------------------------------------------------------ 盲评去标识图像编码

def strip_image_metadata_to_data_url(image_path: str | Path, *, max_dim: int = 1600) -> tuple[str, str]:
    """剥离图片 EXIF / PNG tEXt 元数据并去文件名标识，返回 ``(data_url, blind_alias)``。"""
    from PIL import Image  # type: ignore

    path = Path(image_path)
    raw_bytes = path.read_bytes()
    short_hash = hashlib.sha256(raw_bytes).hexdigest()[:8]
    blind_alias = f"cand_{short_hash}.png"

    with Image.open(io.BytesIO(raw_bytes)) as img:
        rgb = img.convert("RGB")
        if max(rgb.size) > max_dim:
            rgb.thumbnail((max_dim, max_dim))
        buf = io.BytesIO()
        # 不写入任何 pnginfo / exif，彻底剥离作者/路径元数据
        rgb.save(buf, format="PNG", optimize=True)
        clean_bytes = buf.getvalue()

    b64 = base64.b64encode(clean_bytes).decode("ascii")
    return f"data:image/png;base64,{b64}", blind_alias


def build_blind_prompt(facts: Mapping[str, Any]) -> str:
    """用去标识 ``facts_json`` 填充 10 维盲评 Prompt。"""
    facts_str = json.dumps(facts, ensure_ascii=False, indent=2)
    return CARTO_10D_BLIND_PROMPT.replace("{facts_json}", facts_str)


def review_map_10d(
    image_path: str | Path,
    *,
    facts: Mapping[str, Any],
    llm_client: Any,
    model_hint: str = "",
    compliance_level: str = "public",
    allow_local_vlm: bool = False,
    cache: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """调用多模态 VLM 执行 10 维去标识盲评并强制经过 V1–V7 校验器。

    - 严禁向网关传递 ``response_format``（遵循 DAIR-580 §4.4 实证约束）；
    - ``compliance_level ∈ {"internal", "secret"}`` 时禁止外发外部 VLM（DAIR-565 §3.7）；
    - V1 严格 JSON 失败时自动重试 1 次并在重试后启用 ``extract_json_object`` 兜底。
    """
    path = Path(image_path)
    config = getattr(llm_client, "config", None)
    api_base = str(getattr(config, "api_base", "") or "")
    model_name = str(model_hint or getattr(config, "model", "") or "unknown")

    # 合规边界（DAIR-565 §3.7）：涉密/内部数据严禁外发外部 VLM
    comp = str(compliance_level or "public").strip().lower()
    if comp in ("internal", "secret") and not allow_local_vlm:
        return {
            "ok": False,
            "skipped": True,
            "level": "advisory",
            "verdict": "fail",
            "calc_total": None,
            "total": None,
            "data_egress": "none",
            "vlm_endpoint": api_base,
            "reason": f"compliance_level={comp} 禁止外发外部 VLM",
            "invalid_reasons": [f"合规阻断：compliance_level={comp} 禁止图像外传"],
            "warnings": [],
            "accepted_patch_spec": [],
        }

    if llm_client is None or not path.is_file():
        return {
            "ok": False,
            "skipped": True,
            "level": "advisory",
            "verdict": "fail",
            "calc_total": None,
            "total": None,
            "data_egress": "none",
            "vlm_endpoint": api_base,
            "reason": "无可用 VLM 客户端或图片不存在",
            "invalid_reasons": ["无可用 VLM 客户端或图片不存在"],
            "warnings": [],
            "accepted_patch_spec": [],
        }

    can_see = getattr(config, "effective_vision", None)
    if can_see is None:
        can_see = bool(getattr(config, "vision", True)) if config is not None else True
    if not can_see:
        return {
            "ok": False,
            "skipped": True,
            "level": "advisory",
            "verdict": "fail",
            "calc_total": None,
            "total": None,
            "data_egress": "none",
            "vlm_endpoint": api_base,
            "reason": "模型未开启识图能力",
            "invalid_reasons": ["模型未开启识图能力"],
            "warnings": [],
            "accepted_patch_spec": [],
        }

    prompt = build_blind_prompt(facts)
    ck = cache_key(path, prompt, model_name, SCHEMA_VERSION)
    store = cache if cache is not None else _MODULE_CACHE
    if ck in store:
        cached = copy.deepcopy(store[ck])
        cached["cache_hit"] = True
        return cached

    data_url, blind_alias = strip_image_metadata_to_data_url(path)

    # 无跨轮记忆、不携带 response_format（严格裸 JSON + V1 校验）
    def _call_once(extra_reminder: str = "") -> tuple[str, str]:
        user_text = prompt if not extra_reminder else (prompt + "\n\n" + extra_reminder)
        messages = [
            {"role": "system", "content": "你是地图出版审稿人。只输出一个裸 JSON 对象，禁止 Markdown 代码块。"},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": user_text},
                    {"type": "image_url", "image_url": {"url": data_url}},
                ],
            },
        ]
        # 注意：绝不传 response_format！
        try:
            resp = llm_client.chat(messages, task_type="verify", max_tokens=2000)
        except TypeError:
            resp = llm_client.chat(messages)
        content = str(getattr(resp, "content", resp) or "")
        resp_model = str(getattr(resp, "model", "") or model_name)
        return content, resp_model

    last_validated: dict[str, Any] = {}
    used_model = model_name
    for attempt in range(2):
        try:
            reminder = "" if attempt == 0 else "上一条回复未通过严格 JSON 校验，请直接输出裸 JSON 对象（无 ```json 包裹，含完整 10 键）。"
            raw_text, used_model = _call_once(reminder)
        except Exception as exc:
            return {
                "ok": False,
                "skipped": True,
                "level": "advisory",
                "verdict": "fail",
                "calc_total": None,
                "total": None,
                "data_egress": "full",
                "vlm_endpoint": api_base,
                "model": used_model,
                "blind_alias": blind_alias,
                "reason": f"VLM 调用失败: {str(exc)[:160]}",
                "invalid_reasons": [f"VLM 调用失败: {str(exc)[:160]}"],
                "warnings": [],
                "accepted_patch_spec": [],
            }
        # 首轮严格 V1；若重试仍含围栏，允许 extract_json_object 兜底提取再严检 V2–V6
        validated = validate_review(raw_text, strict_json=(attempt == 0))
        last_validated = validated
        if validated.get("ok"):
            break
        # 仅在 V1 格式错误时重试，避免浪费调用
        if not any(r.startswith("V1:") for r in (validated.get("invalid_reasons") or [])):
            break

    last_validated.update(
        {
            "skipped": False,
            "model": used_model,
            "blind_alias": blind_alias,
            "rubric": RUBRIC_ID,
            "schema_version": SCHEMA_VERSION,
            "cache_key": ck,
            "cache_hit": False,
            "vlm_endpoint": api_base,
            "data_egress": "full",
        }
    )
    if last_validated.get("ok"):
        store[ck] = copy.deepcopy(last_validated)
        while len(store) > 64:
            store.pop(next(iter(store)))
    return last_validated


# ------------------------------------------------------------ 无头自动重绘闭环

def _patch_signature(ops: Sequence[Mapping[str, Any]]) -> str:
    canonical = sorted(
        (str(item.get("op") or ""), json.dumps(item.get("value"), ensure_ascii=False, sort_keys=True, default=str))
        for item in ops
        if isinstance(item, Mapping)
    )
    return json.dumps(canonical, ensure_ascii=False)


def _check_must_not_change(
    baseline_checksums: Mapping[str, str],
    current_checksums: Mapping[str, str],
    *,
    baseline_method: str,
    current_method: str,
    must_not_change: Sequence[str],
    class_method_locked: bool,
) -> list[str]:
    violations: list[str] = []
    for field_key in ("data_values", "extent", "crs"):
        if field_key in must_not_change:
            b_val = baseline_checksums.get(field_key, "")
            c_val = current_checksums.get(field_key, "")
            if b_val and c_val and b_val != c_val:
                violations.append(f"{field_key} 校验和发生变化（{b_val[:12]} → {c_val[:12]}）")
    if "class_method_if_locked" in must_not_change and class_method_locked:
        if baseline_method and current_method and baseline_method != current_method:
            violations.append(f"锁定分级方法被篡改（{baseline_method} → {current_method}）")
    return violations


def render_and_refine_map(
    layers: Sequence[Any],
    intent: dict[str, Any] | None = None,
    *,
    output_path: str | Path,
    facts: dict[str, Any] | None = None,
    initial_hints: dict[str, Any] | None = None,
    max_rounds: int = 3,
    llm_client: Any = None,
    vlm_reviewer: Callable[..., dict[str, Any]] | None = None,
    renderer_fn: Callable[..., dict[str, Any]] | None = None,
    table_summary: Mapping[str, Any] | None = None,
    peer_specs: Sequence[Mapping[str, Any]] | None = None,
    data_categories: Sequence[Any] | None = None,
    compliance_level: str = "public",
    must_not_change: Sequence[str] = ("data_values", "extent", "crs", "class_method_if_locked"),
    budget_seconds: float = 0.0,
    use_cartopy: bool = True,
    use_adjust_text: bool = True,
    write_audit_sidecar: bool = True,
) -> dict[str, Any]:
    """无头出版级制图 + 确定性硬门禁 H1–H14 + 10 维 VLM 盲评 + ``patch_spec`` 自动重绘闭环。

    4 类早停护栏（DAIR-565 §3.6 & §4.3）：
    1. 轮次上限：最多 ``max_rounds`` 轮（默认 3）；
    2. 连续 2 轮无改善（阻断数未减且 VLM 总分提升 < 2.0）→ 早停并输出 ``status="carto_unresolved"``；
    3. 同一 ``patch_spec`` 重复出现 → 判死循环早停并输出 ``status="carto_unresolved"``；
    4. ``must_not_change`` 校验和变化 → 判 ``patch_violation`` 回滚该轮（外加可选 ``budget_seconds`` 预算早停）。
    """
    started = time.monotonic()
    out_file = Path(output_path).expanduser()
    out_file.parent.mkdir(parents=True, exist_ok=True)

    normalized = design_mod.normalize_intent(intent)
    data_facts = facts if facts is not None else render_py.collect_facts_py(layers, field=normalized.get("field", ""))
    profile = load_profile(normalized.get("style_profile"))
    class_method_locked = bool(normalized.get("classification") or normalized.get("class_bounds") or normalized.get("series_id"))

    hints: dict[str, Any] = dict(initial_hints or {})
    total_rounds = max(1, int(max_rounds))
    render_callable = renderer_fn or render_py.render_map

    work_dir = Path(tempfile.mkdtemp(prefix="carto_refine_"))
    history: list[dict[str, Any]] = []
    applied_patch_sigs: set[str] = set()
    baseline_checksums: dict[str, str] = {}
    baseline_method = ""

    best_entry: dict[str, Any] | None = None
    best_rank: tuple[int, float] | None = None
    prev_rank: tuple[int, float] | None = None
    no_improve_streak = 0
    status = "carto_unresolved"
    early_stop_reason = ""
    patch_violations: list[dict[str, Any]] = []
    local_vlm_cache: dict[str, dict[str, Any]] = {}

    try:
        for round_idx in range(1, total_rounds + 1):
            if budget_seconds > 0 and (time.monotonic() - started) >= budget_seconds:
                early_stop_reason = "budget_exhausted"
                status = "carto_unresolved"
                break

            spec = design_mod.design_layout(data_facts, normalized, profile=profile, hints=hints)
            spec["dpi"] = int(hints.get("dpi") or normalized.get("dpi") or 300)
            round_img = work_dir / f"round_{round_idx}{out_file.suffix or '.png'}"

            if renderer_fn is not None:
                render_res = render_callable(spec, layers, round_img)
            else:
                render_res = render_py.render_map(
                    spec, layers, round_img, use_cartopy=use_cartopy, use_adjust_text=use_adjust_text
                )
            rendered_spec = render_res.get("spec") or spec
            rendered_img = str(render_res.get("output") or round_img)
            rendered_spec_path = str(render_res.get("spec_path") or Path(rendered_img).with_suffix(".spec.json"))
            cur_checksums = dict(render_res.get("checksums") or rendered_spec.get("checksums") or {})
            cur_method = str((rendered_spec.get("renderer") or {}).get("classification_method") or "")

            # 首轮记录 must_not_change 基线校验和；后续轮次强制比对，违规立即回滚
            if round_idx == 1:
                baseline_checksums = dict(cur_checksums)
                baseline_method = cur_method
            else:
                viols = _check_must_not_change(
                    baseline_checksums,
                    cur_checksums,
                    baseline_method=baseline_method,
                    current_method=cur_method,
                    must_not_change=must_not_change,
                    class_method_locked=class_method_locked,
                )
                if viols:
                    patch_violations.append({"round": round_idx, "violations": viols})
                    history.append({
                        "round": round_idx,
                        "rolled_back": True,
                        "patch_violation": True,
                        "violations": viols,
                    })
                    early_stop_reason = "patch_violation"
                    status = "carto_unresolved"
                    break

            # Step A: 确定性硬门禁 H1–H14
            hard_res = gate_mod.evaluate_hard_checks(
                rendered_spec,
                image_path=rendered_img,
                spec_path=rendered_spec_path,
                peer_specs=peer_specs,
                table_summary=table_summary,
                data_categories=data_categories,
            )

            # Step B: 若硬门禁全绿且启用 VLM，则运行 10 维去标识盲评
            vlm_res: dict[str, Any] | None = None
            if hard_res["passed"] and (vlm_reviewer is not None or llm_client is not None):
                vlm_facts = gate_mod.build_vlm_facts(
                    hard_res,
                    rendered_spec,
                    table_summary=table_summary,
                    task_label=f"系列 {rendered_spec.get('series_id')}" if rendered_spec.get("series_id") else "单幅专题图",
                )
                if vlm_reviewer is not None:
                    raw_vlm = vlm_reviewer(rendered_img, vlm_facts, round_idx)
                    # 若 mock 返回原始文本或未校验 dict，强制经由校验器重算总分与白名单过滤！
                    if isinstance(raw_vlm, str) or "calc_total" not in (raw_vlm or {}):
                        vlm_res = validate_review(raw_vlm, strict_json=False)
                    else:
                        vlm_res = dict(raw_vlm)
                else:
                    vlm_res = review_map_10d(
                        rendered_img,
                        facts=vlm_facts,
                        llm_client=llm_client,
                        compliance_level=compliance_level,
                        cache=local_vlm_cache,
                    )

            gate_res = gate_mod.evaluate_gate(
                rendered_spec,
                image_path=rendered_img,
                spec_path=rendered_spec_path,
                vlm_review=vlm_res,
                peer_specs=peer_specs,
                table_summary=table_summary,
                data_categories=data_categories,
            )

            hard_fail_cnt = len(hard_res["hard_blocking"])
            vlm_score = float(vlm_res["calc_total"]) if (isinstance(vlm_res, Mapping) and vlm_res.get("calc_total") is not None) else (100.0 if hard_fail_cnt == 0 else 0.0)
            cur_rank = (-hard_fail_cnt, vlm_score)

            entry = {
                "round": round_idx,
                "image": rendered_img,
                "spec_path": rendered_spec_path,
                "spec": rendered_spec,
                "hard_passed": bool(hard_res["passed"]),
                "hard_failed_ids": list(hard_res["failed_ids"]),
                "hard_qc": hard_res,
                "vlm_review": vlm_res,
                "gate_passed": bool(gate_res["passed"]),
                "vlm_calc_total": vlm_res.get("calc_total") if isinstance(vlm_res, Mapping) else None,
                "checksums": cur_checksums,
            }
            history.append(entry)

            if best_rank is None or cur_rank > best_rank:
                best_rank = cur_rank
                best_entry = entry

            # 通过全部硬门禁与 VLM 盲评 → 立即放行交付！
            if gate_res["passed"]:
                status = "passed"
                early_stop_reason = ""
                break

            # 护栏 2：连续 2 轮无实质改善（阻断数未减少 且 VLM 提升 < 2.0 分）→ 早停
            if prev_rank is not None:
                improved = (cur_rank[0] > prev_rank[0]) or (cur_rank[0] == prev_rank[0] and (cur_rank[1] - prev_rank[1]) >= 2.0)
                if improved:
                    no_improve_streak = 0
                else:
                    no_improve_streak += 1
                    if no_improve_streak >= 2:
                        early_stop_reason = "no_improvement_2_rounds"
                        status = "carto_unresolved"
                        break
            prev_rank = cur_rank

            # 护栏 1：已达最大轮次
            if round_idx >= total_rounds:
                early_stop_reason = "max_rounds_reached"
                status = "carto_unresolved"
                break

            # 汇总下一轮 patch_spec（硬门禁失败优先用确定性补丁，否则消费经 V5 白名单过滤的 VLM 补丁）
            next_ops: list[dict[str, Any]] = []
            if not hard_res["passed"]:
                next_ops = list(gate_mod.gate_to_patch_spec(hard_res, rendered_spec, round_idx=round_idx).get("targets") or [])
            elif isinstance(vlm_res, Mapping):
                if vlm_res.get("patch_rejected"):
                    early_stop_reason = "patch_rejected"
                    status = "carto_unresolved"
                    break
                next_ops = list(vlm_res.get("accepted_patch_spec") or [])

            # 若锁定了分级方法，严禁 patch 篡改 classification.method
            if class_method_locked and "class_method_if_locked" in must_not_change:
                next_ops = [op for op in next_ops if op.get("op") != "classification.method"]

            if not next_ops:
                early_stop_reason = "no_valid_patch"
                status = "carto_unresolved"
                break

            # 护栏 3：重复相同 patch → 判死循环早停
            sig = _patch_signature(next_ops)
            if sig in applied_patch_sigs:
                early_stop_reason = "repeated_patch"
                status = "carto_unresolved"
                break
            applied_patch_sigs.add(sig)

            new_hints = design_mod.patch_spec_to_hints(next_ops, current_spec=rendered_spec)
            if not new_hints:
                early_stop_reason = "no_effective_hints"
                status = "carto_unresolved"
                break
            hints.update(new_hints)
            entry["applied_patch"] = next_ops

        # 发布最优轮次的图像与 .spec.json（绝不丢弃已有合法成果，也不静默伪装通过）
        if best_entry is None:
            # 预算在首轮渲染前即耗尽：没有可发布轮次，不抛 AssertionError；
            # 按同一结构返回未解决结论并落盘 spec/audit 边车，明确 best_round=0。
            final_spec_path = out_file.with_suffix(".spec.json")
            unresolved_spec = {
                "refine_status": status,
                "refine_rounds": 0,
                "refine_early_stop_reason": early_stop_reason,
                "requested_layers": [str(item) for item in layers],
                "intent": normalized,
            }
            final_spec_path.write_text(
                json.dumps(unresolved_spec, ensure_ascii=False, indent=2, default=str),
                encoding="utf-8",
            )
            empty_hard_qc = {
                "passed": False,
                "ok": False,
                "checks": [],
                "hard_blocking": [],
                "unmeasured": [],
                "advisories": [],
                "failed_ids": [],
            }
            audit_report = {
                "status": status,
                "passed": False,
                "early_stop_reason": early_stop_reason,
                "rounds_executed": 0,
                "max_rounds": total_rounds,
                "best_round": 0,
                "output": str(out_file),
                "spec_path": str(final_spec_path),
                "must_not_change": list(must_not_change),
                "must_not_change_verified": len(patch_violations) == 0,
                "baseline_checksums": {},
                "final_checksums": {},
                "patch_violations": patch_violations,
                "hard_passed": False,
                "hard_failed_ids": [],
                "vlm_calc_total": None,
                "vlm_verdict": None,
                "remaining_defects": [
                    {
                        "source": "budget",
                        "detail": "首轮渲染前预算已耗尽，未产出任何可评估图面（budget_exhausted）",
                    }
                ],
                "round_summaries": [],
            }
            audit_path = out_file.with_suffix(".carto_audit.json")
            if write_audit_sidecar:
                audit_path.write_text(
                    json.dumps(audit_report, ensure_ascii=False, indent=2), encoding="utf-8"
                )
                audit_report["audit_path"] = str(audit_path)
            return {
                **audit_report,
                "spec": unresolved_spec,
                "hard_qc": empty_hard_qc,
                "vlm_review": None,
            }
        shutil.copy2(best_entry["image"], out_file)
        final_spec_path = out_file.with_suffix(".spec.json")
        best_spec = copy.deepcopy(best_entry["spec"])
        best_spec["refine_status"] = status
        best_spec["refine_rounds"] = len([h for h in history if not h.get("rolled_back")])
        final_spec_path.write_text(json.dumps(best_spec, ensure_ascii=False, indent=2), encoding="utf-8")

        remaining_defects: list[dict[str, Any]] = [
            {"source": "hard_qc", "check_id": c["check_id"], "name": c["name"], "detail": c["detail"]}
            for c in (best_entry["hard_qc"].get("hard_blocking") or [])
        ]
        vlm_best = best_entry.get("vlm_review")
        if isinstance(vlm_best, Mapping) and vlm_best.get("verdict") != "pass":
            for d, info in (vlm_best.get("per_dim") or {}).items():
                defect_txt = str(info.get("defect") or "")
                if defect_txt and defect_txt not in ("无", "单图，不适用", "非中国地图，不适用"):
                    remaining_defects.append({"source": "vlm_10d", "dim": d, "defect": defect_txt, "fix": str(info.get("fix") or "")})

        audit_report = {
            "status": status,
            "passed": status == "passed",
            "early_stop_reason": early_stop_reason,
            "rounds_executed": len(history),
            "max_rounds": total_rounds,
            "best_round": best_entry["round"],
            "output": str(out_file),
            "spec_path": str(final_spec_path),
            "must_not_change": list(must_not_change),
            "must_not_change_verified": len(patch_violations) == 0,
            "baseline_checksums": baseline_checksums,
            "final_checksums": best_entry["checksums"],
            "patch_violations": patch_violations,
            "hard_passed": best_entry["hard_passed"],
            "hard_failed_ids": best_entry["hard_failed_ids"],
            "vlm_calc_total": best_entry["vlm_calc_total"],
            "vlm_verdict": vlm_best.get("verdict") if isinstance(vlm_best, Mapping) else None,
            "remaining_defects": remaining_defects,
            "round_summaries": [
                {
                    "round": h["round"],
                    "rolled_back": bool(h.get("rolled_back", False)),
                    "hard_passed": h.get("hard_passed"),
                    "hard_failed_ids": h.get("hard_failed_ids", []),
                    "vlm_calc_total": h.get("vlm_calc_total"),
                    "gate_passed": h.get("gate_passed"),
                    "applied_patch": h.get("applied_patch", []),
                }
                for h in history
            ],
        }

        audit_path = out_file.with_suffix(".carto_audit.json")
        if write_audit_sidecar:
            audit_path.write_text(json.dumps(audit_report, ensure_ascii=False, indent=2), encoding="utf-8")
            audit_report["audit_path"] = str(audit_path)

        return {
            **audit_report,
            "spec": best_spec,
            "hard_qc": best_entry["hard_qc"],
            "vlm_review": vlm_best,
        }
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)


__all__ = [
    "RUBRIC_ID",
    "SCHEMA_VERSION",
    "WEIGHTS",
    "DIMS",
    "UNMEASURABLE",
    "TOTAL_TOL",
    "MIN_SCORE",
    "MIN_TOTAL",
    "HARD_DIMS",
    "PATCH_OP_RE",
    "CARTO_10D_BLIND_PROMPT",
    "CARTO_10D_SCHEMA",
    "calc_total",
    "computed_verdict",
    "cache_key",
    "is_whitelisted_op",
    "validate_review",
    "strip_image_metadata_to_data_url",
    "build_blind_prompt",
    "review_map_10d",
    "render_and_refine_map",
]
