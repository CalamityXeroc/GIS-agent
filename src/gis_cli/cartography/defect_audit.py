# -*- coding: utf-8 -*-
"""确定性草稿图缺陷体检模块（纯 NumPy + Pillow，零 ArcPy 依赖）。

对外提供 :func:`audit_map_defects`，面向任意 PNG/JPG 地图草稿或模块 D 出版图，
在 <150ms 内执行 6 项确定性客观体检（无题名/业务词表硬编码）：
1. ``low_dpi``：DPI 缺失或 < 250，或像素分辨率过低（< 800px）；
2. ``ink_ratio_extreme``：近空白（< 1.5%）或大面积黑图/过满（> 92%）；
3. ``palette_cvd_unsafe_or_rainbow``：主色红绿冲突/彩虹色带或线性 RGB CVD 模拟相邻 ΔE00 < 15；
4. ``border_clipping``：四条外边缘 2px 内存在高密度非白内容裁切信号；
5. ``missing_title_band``：顶部 10% 标题区墨量极低（< 0.2%）疑似缺图名；
6. ``spec_hard_gate_failed``：同目录 ``.spec.json`` 或传入 ``spec_path``/``metadata`` 的确定性硬门禁核验。
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from . import color_metrics
from . import gate as gate_mod


def _rgb_to_hsv_deg(rgb01: np.ndarray) -> tuple[float, float, float]:
    """单像素 ``[0, 1]`` RGB → ``(H_deg [0, 360), S [0, 1], V [0, 1])``。"""
    r, g, b = float(rgb01[0]), float(rgb01[1]), float(rgb01[2])
    cmax = max(r, g, b)
    cmin = min(r, g, b)
    delta = cmax - cmin
    if delta <= 1e-9:
        h = 0.0
    elif cmax == r:
        h = (60.0 * (((g - b) / delta) % 6.0)) % 360.0
    elif cmax == g:
        h = (60.0 * (((b - r) / delta) + 2.0)) % 360.0
    else:
        h = (60.0 * (((r - g) / delta) + 4.0)) % 360.0
    s = 0.0 if cmax <= 1e-9 else (delta / cmax)
    return h, s, cmax


def _extract_dominant_chromatic_colors(rgb_u8: np.ndarray, *, max_colors: int = 8) -> list[str]:
    """从 RGB 采样图中提取 Top 6–8 非背景/非灰阶主色（按正常视觉 ΔE00 去重抗锯齿杂色）。"""
    rgb = rgb_u8.reshape(-1, 3).astype(np.float32) / 255.0
    cmax = np.max(rgb, axis=1)
    cmin = np.min(rgb, axis=1)
    delta = cmax - cmin
    sat = np.where(cmax > 1e-6, delta / np.maximum(cmax, 1e-6), 0.0)

    # 过滤纯白/灰阶底衬、黑字边框与极暗杂点，保留有效专题色像素
    mask = (sat >= 0.14) & (delta >= 0.07) & (cmax >= 0.12) & ~((cmax > 0.97) & (sat < 0.14))
    chrom_u8 = rgb_u8.reshape(-1, 3)[mask]
    if chrom_u8.shape[0] < 20:
        return []

    # 16 阶量化分桶（快速、无 sklearn 依赖），用桶内真实均值代表颜色
    q = (chrom_u8 // 16).astype(np.int32)
    keys = (q[:, 0] << 8) | (q[:, 1] << 4) | q[:, 2]
    uniq_keys, inv_idx, counts = np.unique(keys, return_inverse=True, return_counts=True)
    order = np.argsort(-counts)

    min_count = max(5, int(chrom_u8.shape[0] * 0.004))
    kept_rgb: list[np.ndarray] = []
    kept_lab: list[np.ndarray] = []
    for pos in order[:36]:
        if int(counts[pos]) < min_count and len(kept_rgb) >= 2:
            break
        mean_rgb = np.mean(chrom_u8[inv_idx == pos], axis=0) / 255.0
        lab = color_metrics.srgb_to_lab(mean_rgb)
        # 正常视觉 ΔE00 < 12 视为同一色块的抗锯齿晕边，合并到高频主色
        if any(float(color_metrics.ciede2000(lab, existing)) < 12.0 for existing in kept_lab):
            continue
        kept_rgb.append(mean_rgb)
        kept_lab.append(lab)
        if len(kept_rgb) >= max_colors:
            break

    return [color_metrics.srgb_to_hex(c) for c in kept_rgb]


def _analyze_palette(
    dominant_hex: list[str],
    spec_colors: list[str] | None = None,
) -> tuple[float | None, dict[str, Any]]:
    """分析调色板色盲安全性与彩虹/红绿冲突信号。"""
    source_colors = list(spec_colors) if (spec_colors and len(spec_colors) >= 2) else list(dominant_hex)
    if len(source_colors) < 2:
        return None, {
            "colors": source_colors,
            "rainbow": False,
            "red_green_clash": False,
            "min_delta_e00": None,
            "worst_mode": "",
        }

    if spec_colors and len(spec_colors) >= 2:
        ordered_colors = list(spec_colors)
    else:
        # 纯像素提取无图例顺序时，按 CIE L* 排序评估相邻色阶区分度
        labs = [color_metrics.srgb_to_lab(color_metrics.parse_color_to_srgb(c)) for c in source_colors]
        ordered_colors = [c for _, c in sorted(zip([float(l[0]) for l in labs], source_colors), key=lambda x: x[0])]

    adj_stats = color_metrics.adjacent_delta_e00(ordered_colors, cvd_modes=("deuteranopia", "protanopia"))
    min_de = adj_stats.get("min_delta_e")
    worst_mode = str(adj_stats.get("worst_mode") or "")

    # 检查彩虹色带与红绿冲突（作用于像素主色与 spec 色板合并集合）
    hsv_colors = [
        (hx, *_rgb_to_hsv_deg(color_metrics.parse_color_to_srgb(hx)))
        for hx in source_colors
    ]
    red_like = [hx for hx, h, s, v in hsv_colors if s >= 0.40 and v >= 0.25 and (h <= 20.0 or h >= 340.0)]
    green_like = [hx for hx, h, s, v in hsv_colors if s >= 0.35 and v >= 0.25 and (75.0 <= h <= 155.0)]
    blue_cyan_like = [hx for hx, h, s, v in hsv_colors if s >= 0.35 and v >= 0.25 and (175.0 <= h <= 260.0)]
    hue_octants = {int(h // 45.0) for _hx, h, s, v in hsv_colors if s >= 0.45 and v >= 0.25}

    rainbow = bool(red_like and green_like and blue_cyan_like and len(hue_octants) >= 4)

    red_green_clash = False
    rg_min_de: float | None = None
    if red_like and green_like:
        for rc in red_like:
            for gc in green_like:
                for mode in ("deuteranopia", "protanopia"):
                    de = color_metrics.srgb_delta_e00(rc, gc, cvd_type=mode)
                    if rg_min_de is None or de < rg_min_de:
                        rg_min_de = de
                        if de < 15.0:
                            red_green_clash = True
                            if min_de is None or de < float(min_de):
                                min_de = round(de, 4)
                                worst_mode = mode

    return (round(float(min_de), 4) if min_de is not None else None), {
        "colors": ordered_colors,
        "rainbow": rainbow,
        "red_green_clash": red_green_clash,
        "rg_min_delta_e00": round(rg_min_de, 4) if rg_min_de is not None else None,
        "min_delta_e00": round(float(min_de), 4) if min_de is not None else None,
        "worst_mode": worst_mode,
        "hue_octants": len(hue_octants),
    }


def _load_spec_and_metadata(
    img_path: Path,
    *,
    spec_path: str | Path | None = None,
    metadata: Mapping[str, Any] | None = None,
) -> tuple[dict[str, Any] | None, str, bool]:
    """加载同路径 `.spec.json` 并合并外部 `metadata`。

    Returns:
        ``(merged_spec, resolved_spec_path, is_full_spec)``
    """
    loaded: dict[str, Any] | None = None
    resolved_sp = ""
    candidates: list[Path] = []
    if spec_path:
        candidates.append(Path(spec_path).expanduser())
    else:
        candidates.append(img_path.with_suffix(".spec.json"))
    for cand in candidates:
        if cand.is_file():
            try:
                raw = json.loads(cand.read_text(encoding="utf-8"))
                if isinstance(raw, dict):
                    loaded = raw
                    resolved_sp = str(cand)
                    break
            except Exception:
                continue

    is_full = bool(loaded is not None and isinstance(loaded.get("page"), dict) and isinstance(loaded.get("map_frame"), dict))
    if metadata and isinstance(metadata, Mapping):
        merged = dict(loaded or {})
        for k, v in metadata.items():
            if isinstance(v, Mapping) and isinstance(merged.get(k), dict):
                sub = dict(merged[k])
                sub.update(dict(v))
                merged[k] = sub
            else:
                merged[k] = v
        return merged, resolved_sp, is_full
    return loaded, resolved_sp, is_full


def _make_defect(
    code: str,
    severity: str,
    measured: dict[str, Any],
    detail: str,
    fix_hint: str,
) -> dict[str, Any]:
    return {
        "code": code,
        "severity": severity,
        "measured": measured,
        "detail": detail,
        "fix_hint": fix_hint,
    }


def audit_map_defects(
    image_path: str | Path,
    *,
    spec_path: str | Path | None = None,
    metadata: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """对任意 PNG/JPG 地图草稿执行确定性客观体检（像素 + 可选 `.spec.json`/`metadata`）。"""
    from PIL import Image

    img_file = Path(image_path).expanduser()
    if not img_file.is_file():
        raise FileNotFoundError(f"地图图片不存在: {img_file}")

    defects: list[dict[str, Any]] = []

    with Image.open(img_file) as im:
        width_px, height_px = int(im.size[0]), int(im.size[1])
        raw_dpi = im.info.get("dpi")
        dpi: tuple[float, float] | None = None
        if isinstance(raw_dpi, (tuple, list)) and len(raw_dpi) >= 2:
            try:
                dx, dy = float(raw_dpi[0]), float(raw_dpi[1])
                if dx > 0 and dy > 0:
                    # PNG pHYs 以整数像素/米存储，换算回 DPI 常见 ±0.02 舍入尾差（如 72.009 / 299.999）
                    dx = float(round(dx)) if abs(dx - round(dx)) < 0.05 else round(dx, 2)
                    dy = float(round(dy)) if abs(dy - round(dy)) < 0.05 else round(dy, 2)
                    dpi = (dx, dy)
            except (TypeError, ValueError):
                dpi = None

        rgb_im = im.convert("RGB")

        # 4 条外边缘 2px 裁切检测（全分辨率 4 条细带，耗时 <2ms）
        b = min(2, width_px, height_px)
        edge_strips = {
            "top": np.asarray(rgb_im.crop((0, 0, width_px, b)), dtype=np.uint8),
            "bottom": np.asarray(rgb_im.crop((0, max(0, height_px - b), width_px, height_px)), dtype=np.uint8),
            "left": np.asarray(rgb_im.crop((0, 0, b, height_px)), dtype=np.uint8),
            "right": np.asarray(rgb_im.crop((max(0, width_px - b), 0, width_px, height_px)), dtype=np.uint8),
        }
        edge_ratios = {
            side: round(float(np.mean(np.any(strip < 240, axis=-1))), 4)
            for side, strip in edge_strips.items()
        }

        # 等比 NEAREST 降采样至最长边 <= 480px，避免双线性插值制造伪色并控制耗时 <100ms
        max_side = max(width_px, height_px)
        if max_side > 480:
            scale = 480.0 / float(max_side)
            ds_w = max(1, int(round(width_px * scale)))
            ds_h = max(1, int(round(height_px * scale)))
            ds_im = rgb_im.resize((ds_w, ds_h), resample=Image.Resampling.NEAREST)
        else:
            ds_im = rgb_im
        ds_arr = np.asarray(ds_im, dtype=np.uint8)

    # 1) low_dpi / 低分辨率检查
    low_res = min(width_px, height_px) < 800
    dpi_too_low = dpi is not None and min(dpi) < 250.0
    if low_res or dpi_too_low or dpi is None:
        severity = "blocking" if (low_res or dpi_too_low or min(width_px, height_px) < 1200) else "advisory"
        reasons = []
        if dpi is None:
            reasons.append("缺少 DPI 元数据")
        elif dpi_too_low:
            reasons.append(f"DPI={dpi[0]:g}×{dpi[1]:g} < 250")
        if low_res:
            reasons.append(f"分辨率 {width_px}×{height_px}px < 800px")
        defects.append(
            _make_defect(
                "low_dpi",
                severity,
                {"dpi": list(dpi) if dpi else None, "width_px": width_px, "height_px": height_px},
                "；".join(reasons),
                "导出时显式设置 dpi=300（不低于 250 DPI）并采用标准出版幅面（A4/16:9，宽/高 ≥ 800px）。",
            )
        )

    # 2) ink_ratio_extreme 检查
    non_white = np.any(ds_arr < 248, axis=-1)
    ink_ratio = round(float(np.mean(non_white)), 4)
    if ink_ratio < 0.015 or ink_ratio > 0.92:
        defects.append(
            _make_defect(
                "ink_ratio_extreme",
                "blocking",
                {"ink_ratio": ink_ratio, "range": [0.015, 0.92]},
                (
                    f"画面有效墨量过低（{ink_ratio:.2%} < 1.5%），疑似空白或图层未渲染"
                    if ink_ratio < 0.015
                    else f"画面有效墨量过高（{ink_ratio:.2%} > 92%），疑似黑图或大面积遮盖/无留白"
                ),
                "检查图层 CRS 与视野范围是否匹配、背景是否为纯白，并保留适当页面留白。",
            )
        )

    # 加载可选 .spec.json 与 metadata
    merged_spec, resolved_sp, is_full_spec = _load_spec_and_metadata(
        img_file, spec_path=spec_path, metadata=metadata
    )

    spec_palette: list[str] = []
    if isinstance(merged_spec, dict):
        rend = merged_spec.get("renderer") if isinstance(merged_spec.get("renderer"), Mapping) else {}
        entries = rend.get("legend_entries") or merged_spec.get("legend_items") or []
        spec_palette = [str(e["color"]) for e in entries if isinstance(e, Mapping) and e.get("color")]
        if not spec_palette and isinstance(rend.get("palette"), (list, tuple)):
            spec_palette = [str(c) for c in rend["palette"] if c]

    # 3) palette_cvd_unsafe_or_rainbow 检查
    dominant_colors = _extract_dominant_chromatic_colors(ds_arr, max_colors=8)
    palette_min_de, pal_info = _analyze_palette(dominant_colors, spec_colors=spec_palette or None)
    if pal_info["rainbow"] or pal_info["red_green_clash"] or (palette_min_de is not None and palette_min_de < 15.0):
        reasons = []
        if pal_info["rainbow"]:
            reasons.append(f"检出彩虹多色相混用（跨 {pal_info['hue_octants']} 个色相扇区）")
        if pal_info["red_green_clash"]:
            reasons.append(f"检出红绿高饱和冲突（色盲模拟 ΔE00={pal_info['rg_min_delta_e00']} < 15）")
        if palette_min_de is not None and palette_min_de < 15.0:
            reasons.append(f"主色在 {pal_info['worst_mode'] or 'CVD'} 模拟下最小 ΔE00={palette_min_de:.2f} < 15")
        defects.append(
            _make_defect(
                "palette_cvd_unsafe_or_rainbow",
                "blocking",
                pal_info,
                "；".join(reasons),
                "改用色盲安全色板（顺序推荐 YlGnBu/Cividis，发散用 RdBu，分类用 Okabe-Ito/Paired），杜绝 jet/rainbow 与红绿直配。",
            )
        )

    # 4) border_clipping 检查
    clipped_sides = [side for side, ratio in edge_ratios.items() if ratio > 0.15]
    if clipped_sides:
        defects.append(
            _make_defect(
                "border_clipping",
                "blocking",
                {"edge_ink_ratios": edge_ratios, "clipped_sides": clipped_sides},
                f"外边缘 2px 存在高密度非白内容裁切信号（超限边：{', '.join(clipped_sides)}，最大占比 {max(edge_ratios.values()):.1%}）",
                "增大页面外边距（≥4mm）并检查标题、图例与主图框是否越出画布边界。",
            )
        )

    # 5) missing_title_band 检查
    top_h = max(1, int(round(ds_arr.shape[0] * 0.10)))
    top_band = ds_arr[:top_h, :, :]
    top_ink_ratio = round(float(np.mean(np.any(top_band < 235, axis=-1))), 5)
    if top_ink_ratio < 0.002:
        defects.append(
            _make_defect(
                "missing_title_band",
                "blocking",
                {"top_band_ink_ratio": top_ink_ratio, "threshold": 0.002},
                f"顶部 10% 标题区有效墨量仅 {top_ink_ratio:.4%}（< 0.2%），疑似缺失图名",
                "在页面顶部居中补充规范中文主标题（12–20pt 加粗）及必要的副标题/期次说明。",
            )
        )

    # 6) spec_hard_gate_failed 检查（同目录 .spec.json 或传入 spec_path / metadata）
    if isinstance(merged_spec, dict) and merged_spec:
        gate_res = gate_mod.evaluate_hard_checks(
            merged_spec,
            image_path=str(img_file),
            spec_path=resolved_sp,
        )
        for chk in gate_res.get("checks") or []:
            if chk.get("level") != "blocking":
                continue
            ok_val = chk.get("ok")
            # 仅传入局部 metadata（无完整 .spec.json）时，跳过因缺字段产生的 unmeasured，仅拦截明确 ok is False 的违约项
            if ok_val is True:
                continue
            if not is_full_spec and ok_val is None:
                continue
            cid = str(chk.get("check_id") or "")
            cname = str(chk.get("name") or "")
            cdetail = str(chk.get("detail") or "")
            defects.append(
                _make_defect(
                    "spec_hard_gate_failed",
                    "blocking",
                    {"check_id": cid, "check_name": cname, "ok": ok_val, "measured": chk.get("measured") or {}},
                    f"{cid}({cname}): {cdetail}",
                    f"按确定性门禁 {cid} 修复对应制图要素（如投影/比例尺匹配、分类定性色板、图例避让或色标统一）。",
                )
            )

    blocking_count = sum(1 for d in defects if d.get("severity") == "blocking")
    advisory_count = len(defects) - blocking_count
    ok = blocking_count == 0

    dpi_desc = f"{dpi[0]:g}×{dpi[1]:g}" if dpi else "缺失"
    de_desc = f"{palette_min_de:.1f}" if palette_min_de is not None else "N/A"
    if defects:
        codes = ", ".join(f"{d['code']}({d['severity']})" for d in defects)
        summary = (
            f"体检未通过：{width_px}×{height_px}px, DPI={dpi_desc}, 墨量={ink_ratio:.1%}, "
            f"CVD最小ΔE00={de_desc}; 缺陷 {len(defects)} 项（blocking={blocking_count}, advisory={advisory_count}）: {codes}"
        )
    else:
        summary = (
            f"体检通过：{width_px}×{height_px}px, DPI={dpi_desc}, 墨量={ink_ratio:.1%}, "
            f"CVD最小ΔE00={de_desc}; 0 项缺陷"
        )

    return {
        "ok": ok,
        "image": str(img_file),
        "width_px": width_px,
        "height_px": height_px,
        "dpi": dpi,
        "ink_ratio": ink_ratio,
        "palette_min_delta_e00": palette_min_de,
        "defects": defects,
        "summary": summary,
    }


__all__ = ["audit_map_defects"]
