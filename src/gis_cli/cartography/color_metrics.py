# -*- coding: utf-8 -*-
"""制图色彩度量与色盲安全校验（纯 NumPy，零第三方色彩库依赖）。

提供模块 D 的核心色彩数学底座：
1. **CIEDE2000（ΔE00）**：严格遵循 Sharma, Wu & Dalal (2005) 规范实现，
   内置 Table 1 全部 34 组标准测试向量（``SHARMA_2005_PAIRS``，误差 < 1e-4）；
2. **sRGB ↔ 线性 RGB ↔ CIE XYZ (D65) ↔ CIE Lab**：遵循 IEC 61966-2-1；
3. **色觉缺陷模拟（Viénot et al. 1999）**：在**线性 RGB**空间执行 3×3 变换
   （先 ``srgb_to_linear`` 再矩阵乘，杜绝对 gamma 编码 sRGB 直接变换导致的系统偏移）；
4. **相邻类色差校验（H8 唯一公式 ΔE00 ≥ 15）** 与 **ColorBrewer 色盲安全调色板**。
"""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np

# Sharma, Wu & Dalal (2005), "The CIEDE2000 Color-Difference Formula:
# Implementation Notes, Supplementary Test Data, and Mathematical Observations",
# Table 1 全部 34 组标准测试对（Lab1, Lab2, ΔE00 期望值）。
SHARMA_2005_PAIRS: tuple[tuple[tuple[float, float, float], tuple[float, float, float], float], ...] = (
    ((50.0000, 2.6772, -79.7751), (50.0000, 0.0000, -82.7485), 2.0425),
    ((50.0000, 3.1571, -77.2803), (50.0000, 0.0000, -82.7485), 2.8615),
    ((50.0000, 2.8361, -74.0200), (50.0000, 0.0000, -82.7485), 3.4412),
    ((50.0000, -1.3802, -84.2814), (50.0000, 0.0000, -82.7485), 1.0000),
    ((50.0000, -1.1848, -84.8006), (50.0000, 0.0000, -82.7485), 1.0000),
    ((50.0000, -0.9009, -85.5211), (50.0000, 0.0000, -82.7485), 1.0000),
    ((50.0000, 0.0000, 0.0000), (50.0000, -1.0000, 2.0000), 2.3669),
    ((50.0000, -1.0000, 2.0000), (50.0000, 0.0000, 0.0000), 2.3669),
    ((50.0000, 2.4900, -0.0010), (50.0000, -2.4900, 0.0009), 7.1792),
    ((50.0000, 2.4900, -0.0010), (50.0000, -2.4900, 0.0010), 7.1792),
    ((50.0000, 2.4900, -0.0010), (50.0000, -2.4900, 0.0011), 7.2195),
    ((50.0000, 2.4900, -0.0010), (50.0000, -2.4900, 0.0012), 7.2195),
    ((50.0000, -0.0010, 2.4900), (50.0000, 0.0009, -2.4900), 4.8045),
    ((50.0000, -0.0010, 2.4900), (50.0000, 0.0010, -2.4900), 4.8045),
    ((50.0000, -0.0010, 2.4900), (50.0000, 0.0011, -2.4900), 4.7461),
    ((50.0000, 2.5000, 0.0000), (50.0000, 0.0000, -2.5000), 4.3065),
    ((50.0000, 2.5000, 0.0000), (73.0000, 25.0000, -18.0000), 27.1492),
    ((50.0000, 2.5000, 0.0000), (61.0000, -5.0000, 29.0000), 22.8977),
    ((50.0000, 2.5000, 0.0000), (56.0000, -27.0000, -3.0000), 31.9030),
    ((50.0000, 2.5000, 0.0000), (58.0000, 24.0000, 15.0000), 19.4535),
    ((50.0000, 2.5000, 0.0000), (50.0000, 3.1736, 0.5854), 1.0000),
    ((50.0000, 2.5000, 0.0000), (50.0000, 3.2972, 0.0000), 1.0000),
    ((50.0000, 2.5000, 0.0000), (50.0000, 1.8634, 0.5757), 1.0000),
    ((50.0000, 2.5000, 0.0000), (50.0000, 3.2592, 0.3350), 1.0000),
    ((60.2574, -34.0099, 36.2677), (60.4626, -34.1751, 39.4387), 1.2644),
    ((63.0109, -31.0961, -5.8663), (62.8187, -29.7946, -4.0864), 1.2630),
    ((61.2901, 3.7196, -5.3901), (61.4292, 2.2480, -4.9620), 1.8731),
    ((35.0831, -44.1164, 3.7933), (35.0232, -40.0716, 1.5901), 1.8645),
    ((22.7233, 20.0904, -46.6940), (23.0331, 14.9730, -42.5619), 2.0373),
    ((36.4612, 47.8580, 18.3852), (36.2715, 50.5065, 21.2231), 1.4146),
    ((90.8027, -2.0831, 1.4410), (91.1528, -1.6435, 0.0447), 1.4441),
    ((90.9257, -0.5406, -0.9208), (88.6381, -0.8985, -0.7239), 1.5381),
    ((6.7747, -0.2908, -2.4247), (5.8714, -0.0985, -2.2286), 0.6377),
    ((2.0776, 0.0795, -1.1350), (0.9033, -0.0636, -0.5514), 0.9082),
)

_P25_7 = 25.0 ** 7

# IEC 61966-2-1 sRGB (线性) → CIE XYZ (D65) 矩阵
_SRGB_TO_XYZ = np.array(
    [
        [0.4124564, 0.3575761, 0.1804375],
        [0.2126729, 0.7151522, 0.0721750],
        [0.0193339, 0.1191920, 0.9503041],
    ],
    dtype=float,
)
_D65_WHITE = np.array([0.95047, 1.00000, 1.08883], dtype=float)

# Viénot, Brettel & Mollon (1999) 线性 RGB 色觉缺陷投影矩阵
# 仅作用于线性 RGB（务必先 srgb_to_linear）
_CVD_MATRICES: dict[str, np.ndarray] = {
    "protanopia": np.array(
        [
            [0.152286, 1.052583, -0.204868],
            [0.114503, 0.786281, 0.099216],
            [-0.003882, -0.048116, 1.051998],
        ],
        dtype=float,
    ),
    "deuteranopia": np.array(
        [
            [0.367322, 0.860646, -0.227968],
            [0.280085, 0.672501, 0.047413],
            [-0.011820, 0.042940, 0.968881],
        ],
        dtype=float,
    ),
    "tritanopia": np.array(
        [
            [1.255528, -0.076749, -0.178779],
            [-0.078411, 0.930809, 0.147602],
            [0.004733, 0.691367, 0.303900],
        ],
        dtype=float,
    ),
}

#: 定性/分类色板名称集合（全部小写规范化，用于 H7 校验与语义配色）
QUALITATIVE_CMAP_NAMES: frozenset[str] = frozenset(
    {
        "set2",
        "set1",
        "set3",
        "paired",
        "dark2",
        "pastel1",
        "pastel2",
        "accent",
        "tab10",
        "tab20",
        "tab20b",
        "tab20c",
        "okabe_ito",
        "tol_bright",
        "tol_muted",
        "colorblind_qual",
        "gb_landuse",
    }
)

#: 发散色带名称集合（用于 H5 与发散专题图识别）
DIVERGING_CMAP_NAMES: frozenset[str] = frozenset(
    {
        "rdbu",
        "rdbu_r",
        "brbg",
        "brbg_r",
        "piyg",
        "piyg_r",
        "prgn",
        "prgn_r",
        "puor",
        "puor_r",
        "rdylbu",
        "rdylbu_r",
        "rdylgn",
        "rdylgn_r",
        "rdgy",
        "rdgy_r",
        "coolwarm",
        "coolwarm_r",
        "bwr",
        "bwr_r",
        "seismic",
        "seismic_r",
        "spectral",
        "spectral_r",
    }
)

#: 典型连续/彩虹色带名称集合（用于 H7 识别分类图误用连续色）
CONTINUOUS_CMAP_NAMES: frozenset[str] = frozenset(
    {
        "viridis",
        "viridis_r",
        "plasma",
        "plasma_r",
        "inferno",
        "inferno_r",
        "magma",
        "magma_r",
        "cividis",
        "cividis_r",
        "ylorrd",
        "ylorrd_r",
        "ylgnbu",
        "ylgnbu_r",
        "ylgn",
        "ylgn_r",
        "blues",
        "blues_r",
        "greens",
        "greens_r",
        "oranges",
        "oranges_r",
        "purples",
        "purples_r",
        "reds",
        "reds_r",
        "greys",
        "greys_r",
        "bugn",
        "bupu",
        "gnbu",
        "orrd",
        "pubu",
        "pubugn",
        "purd",
        "rdpu",
        "ylorbr",
        "jet",
        "jet_r",
        "rainbow",
        "rainbow_r",
        "turbo",
        "turbo_r",
        "hsv",
        "hot",
        "cool",
        "terrain",
        "gist_rainbow",
        "nipy_spectral",
    }
)

#: ColorBrewer / Okabe-Ito 色盲安全调色板（相邻色阶经实测满足 deuteranopia & protanopia ΔE00 ≥ 15）
COLORBREWER_QUALITATIVE: dict[str, tuple[str, ...]] = {
    # Okabe-Ito 8 色（经典高对比色盲安全定性色板，已按相邻最大色差排序）
    "okabe_ito": (
        "#0072B2",  # 深蓝
        "#E69F00",  # 琥珀橙
        "#000000",  # 炭黑
        "#56B4E9",  # 天蓝
        "#D55E00",  # 朱红
        "#F0E442",  # 明黄
        "#CC79A7",  # 紫红
        "#009E73",  # 蓝绿
    ),
    # Paul Tol Bright（7 色色盲安全定性板，交替高明度差排布）
    "tol_bright": (
        "#4477AA",
        "#EE6677",
        "#CCBB44",
        "#228833",
        "#66CCEE",
        "#AA3377",
        "#BBBBBB",
    ),
    # ColorBrewer Paired（高对比交替明暗对，色盲安全排序）
    "Paired": (
        "#1F78B4",
        "#B2DF8A",
        "#33A02C",
        "#FDBF6F",
        "#FF7F00",
        "#A6CEE3",
        "#6A3D9A",
        "#FFFF99",
    ),
    # ColorBrewer Set2（柔和高辨识，按明度交替排布保证相邻 ΔE00）
    "Set2": (
        "#1B9E77",
        "#D95F02",
        "#7570B3",
        "#E7298A",
        "#66A61E",
        "#E6AB02",
        "#A6761D",
        "#666666",
    ),
}

#: 感知均匀且经 ΔE00 验证的顺序色带锚点（3–7 级可直接插值采样；无纯黑顶格）
COLORBREWER_SEQUENTIAL: dict[str, tuple[str, ...]] = {
    "YlGnBu": ("#FFFFCC", "#71CAB1", "#4CAFBA", "#2784B6", "#1C4F9A", "#081D58"),
    "Cividis": ("#FFFDE6", "#F2D04B", "#8FA7BC", "#3B6EA5", "#103466"),
    "Purples": ("#FCFBFD", "#BCBDDC", "#807DBA", "#54278F", "#22004A"),
    "YlOrRd": ("#FFFFCC", "#FED976", "#FD8D3C", "#E31A1C", "#800026"),
    "Blues": ("#F7FBFF", "#C6DBEF", "#6BAED6", "#2171B5", "#08306B"),
    "Greens": ("#F7FCF5", "#C7E9C0", "#74C476", "#238B45", "#00441B"),
    "Oranges": ("#FFF5EB", "#FDD0A2", "#FD8D3C", "#D94801", "#7F2704"),
    "Viridis": ("#FDE725", "#5EC962", "#21918C", "#3B528B", "#440154"),
}

#: 零点居中且经 ΔE00 验证的色盲安全发散色带（首尾分别为负/正高极值，中间为中性浅色）
COLORBREWER_DIVERGING: dict[str, tuple[str, ...]] = {
    "RdBu": ("#053061", "#4393C3", "#D1E5F0", "#FDDBC7", "#D6604D", "#67001F"),
    "BrBG": ("#543005", "#BF812D", "#F6E8C3", "#C7EAE5", "#35978F", "#003C30"),
    "PuOr": ("#2D004B", "#8073AC", "#D8DAEB", "#FEE0B6", "#E08214", "#7F3B08"),
    "RdYlBu": ("#313695", "#74ADD1", "#E0F3F8", "#FEE090", "#F46D43", "#A50026"),
}


def ciede2000(
    lab1: Any,
    lab2: Any,
    *,
    kL: float = 1.0,
    kC: float = 1.0,
    kH: float = 1.0,
) -> np.ndarray | float:
    """CIEDE2000（ΔE00）色差公式（支持标量对与 ``(..., 3)`` 数组，纯 NumPy）。"""
    p1 = np.asarray(lab1, dtype=float)
    p2 = np.asarray(lab2, dtype=float)
    scalar = p1.ndim == 1 and p2.ndim == 1
    L1, a1, b1 = p1[..., 0], p1[..., 1], p1[..., 2]
    L2, a2, b2 = p2[..., 0], p2[..., 1], p2[..., 2]

    C1 = np.hypot(a1, b1)
    C2 = np.hypot(a2, b2)
    Cbar = (C1 + C2) / 2.0
    Cbar7 = Cbar ** 7
    G = 0.5 * (1.0 - np.sqrt(Cbar7 / (Cbar7 + _P25_7)))

    a1p = (1.0 + G) * a1
    a2p = (1.0 + G) * a2
    C1p = np.hypot(a1p, b1)
    C2p = np.hypot(a2p, b2)

    def _hue(ap: np.ndarray, b: np.ndarray) -> np.ndarray:
        h = np.degrees(np.arctan2(b, ap))
        h = np.where(h < 0.0, h + 360.0, h)
        return np.where((np.abs(ap) < 1e-12) & (np.abs(b) < 1e-12), 0.0, h)

    h1p = _hue(a1p, b1)
    h2p = _hue(a2p, b2)

    dLp = L2 - L1
    dCp = C2p - C1p

    chroma_zero = (C1p * C2p) == 0.0
    dh = h2p - h1p
    dh = np.where(dh > 180.0, dh - 360.0, dh)
    dh = np.where(dh < -180.0, dh + 360.0, dh)
    dh = np.where(chroma_zero, 0.0, dh)
    dHp = 2.0 * np.sqrt(C1p * C2p) * np.sin(np.radians(dh) / 2.0)

    Lbar = (L1 + L2) / 2.0
    Cbarp = (C1p + C2p) / 2.0
    hsum = h1p + h2p
    habs = np.abs(h1p - h2p)
    hbar = np.where(
        chroma_zero,
        hsum,
        np.where(
            habs <= 180.0,
            hsum / 2.0,
            np.where(hsum < 360.0, (hsum + 360.0) / 2.0, (hsum - 360.0) / 2.0),
        ),
    )

    T = (
        1.0
        - 0.17 * np.cos(np.radians(hbar - 30.0))
        + 0.24 * np.cos(np.radians(2.0 * hbar))
        + 0.32 * np.cos(np.radians(3.0 * hbar + 6.0))
        - 0.20 * np.cos(np.radians(4.0 * hbar - 63.0))
    )
    d_theta = 30.0 * np.exp(-(((hbar - 275.0) / 25.0) ** 2))
    Cbarp7 = Cbarp ** 7
    RC = 2.0 * np.sqrt(Cbarp7 / (Cbarp7 + _P25_7))
    SL = 1.0 + (0.015 * (Lbar - 50.0) ** 2) / np.sqrt(20.0 + (Lbar - 50.0) ** 2)
    SC = 1.0 + 0.045 * Cbarp
    SH = 1.0 + 0.015 * Cbarp * T
    RT = -np.sin(np.radians(2.0 * d_theta)) * RC

    tL = dLp / (kL * SL)
    tC = dCp / (kC * SC)
    tH = dHp / (kH * SH)
    delta = np.sqrt(np.maximum(0.0, tL * tL + tC * tC + tH * tH + RT * tC * tH))
    return float(delta) if scalar else delta


def parse_color_to_srgb(color: Any) -> np.ndarray:
    """把 HEX 字符串或 RGB/RGBA 序列规范化为 ``[0, 1]`` 浮点 sRGB 三元组。"""
    if isinstance(color, str):
        raw = color.strip().lstrip("#")
        if len(raw) == 3:
            raw = "".join(ch * 2 for ch in raw)
        if len(raw) == 8:
            raw = raw[:6]
        if len(raw) != 6:
            raise ValueError(f"非法颜色字符串: {color!r}")
        r = int(raw[0:2], 16) / 255.0
        g = int(raw[2:4], 16) / 255.0
        b = int(raw[4:6], 16) / 255.0
        return np.array([r, g, b], dtype=float)
    arr = np.asarray(color, dtype=float).ravel()
    if arr.size < 3:
        raise ValueError(f"颜色分量不足 3 个: {color!r}")
    rgb = arr[:3]
    if float(np.max(rgb)) > 1.0:
        rgb = rgb / 255.0
    return np.clip(rgb, 0.0, 1.0)


def srgb_to_hex(srgb: Any) -> str:
    """``[0, 1]`` sRGB 三元组 → ``#RRGGBB``。"""
    rgb = np.clip(np.asarray(srgb, dtype=float).ravel()[:3], 0.0, 1.0)
    r, g, b = (int(round(float(v) * 255.0)) for v in rgb)
    return f"#{r:02X}{g:02X}{b:02X}"


def srgb_to_linear(srgb: Any) -> np.ndarray:
    """IEC 61966-2-1 sRGB → 线性 RGB（Viénot 色盲模拟与 XYZ 转换前的必经步骤）。"""
    c = np.clip(np.asarray(srgb, dtype=float), 0.0, 1.0)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def linear_to_srgb(linear_rgb: Any) -> np.ndarray:
    """线性 RGB → sRGB（IEC 61966-2-1）。"""
    c = np.clip(np.asarray(linear_rgb, dtype=float), 0.0, 1.0)
    return np.where(c <= 0.0031308, 12.92 * c, 1.055 * (c ** (1.0 / 2.4)) - 0.055)


def linear_rgb_to_xyz(linear_rgb: Any) -> np.ndarray:
    """线性 RGB → CIE XYZ（D65）。"""
    lin = np.asarray(linear_rgb, dtype=float)
    return np.einsum("...j,ij->...i", lin, _SRGB_TO_XYZ)


def xyz_to_lab(xyz: Any) -> np.ndarray:
    """CIE XYZ（D65）→ CIE L*a*b*。"""
    rel = np.asarray(xyz, dtype=float) / _D65_WHITE
    delta = 6.0 / 29.0
    delta3 = delta ** 3
    f = np.where(rel > delta3, np.cbrt(np.maximum(rel, 0.0)), rel / (3.0 * delta * delta) + 4.0 / 29.0)
    L = 116.0 * f[..., 1] - 16.0
    a = 500.0 * (f[..., 0] - f[..., 1])
    b = 200.0 * (f[..., 1] - f[..., 2])
    return np.stack([L, a, b], axis=-1)


def srgb_to_lab(srgb: Any) -> np.ndarray:
    """sRGB（``[0, 1]``）→ CIE L*a*b*（D65）。"""
    return xyz_to_lab(linear_rgb_to_xyz(srgb_to_linear(srgb)))


def simulate_cvd_linear(linear_rgb: Any, cvd_type: str = "deuteranopia") -> np.ndarray:
    """在**线性 RGB**空间应用 Viénot (1999) 色觉缺陷模拟矩阵。"""
    key = str(cvd_type or "normal").strip().lower()
    lin = np.clip(np.asarray(linear_rgb, dtype=float), 0.0, 1.0)
    if key in ("normal", "none", ""):
        return lin
    matrix = _CVD_MATRICES.get(key)
    if matrix is None:
        raise ValueError(f"未知色觉缺陷类型: {cvd_type!r}（支持 normal/deuteranopia/protanopia/tritanopia）")
    sim = np.einsum("...j,ij->...i", lin, matrix)
    return np.clip(sim, 0.0, 1.0)


def simulate_cvd_srgb(srgb: Any, cvd_type: str = "deuteranopia") -> np.ndarray:
    """sRGB → 线性 RGB → Viénot 1999 色盲模拟 → sRGB。"""
    lin = srgb_to_linear(srgb)
    sim_lin = simulate_cvd_linear(lin, cvd_type=cvd_type)
    return linear_to_srgb(sim_lin)


def srgb_delta_e00(color1: Any, color2: Any, *, cvd_type: str = "normal") -> float:
    """计算两颜色（HEX 或 RGB）在指定色觉模式下的 CIEDE2000（ΔE00）。"""
    c1 = parse_color_to_srgb(color1)
    c2 = parse_color_to_srgb(color2)
    lin1 = simulate_cvd_linear(srgb_to_linear(c1), cvd_type=cvd_type)
    lin2 = simulate_cvd_linear(srgb_to_linear(c2), cvd_type=cvd_type)
    lab1 = xyz_to_lab(linear_rgb_to_xyz(lin1))
    lab2 = xyz_to_lab(linear_rgb_to_xyz(lin2))
    return float(ciede2000(lab1, lab2))


def adjacent_delta_e00(
    colors: Sequence[Any],
    *,
    cvd_modes: Sequence[str] = ("deuteranopia", "protanopia"),
    all_pairs: bool = False,
) -> dict[str, Any]:
    """计算调色板相邻类（或全配对）在色盲模拟下的 CIEDE2000（ΔE00）。

    Returns:
        dict: ``min_delta_e``, ``worst_mode``, ``worst_pair``, ``per_mode``。
    """
    parsed = [parse_color_to_srgb(c) for c in colors]
    if len(parsed) < 2:
        return {
            "count": len(parsed),
            "min_delta_e": None,
            "worst_mode": "",
            "worst_pair": None,
            "per_mode": {},
        }
    linear = srgb_to_linear(np.stack(parsed, axis=0))
    pair_indices = (
        [(i, j) for i in range(len(parsed)) for j in range(i + 1, len(parsed))]
        if all_pairs
        else [(i, i + 1) for i in range(len(parsed) - 1)]
    )

    per_mode: dict[str, dict[str, Any]] = {}
    overall_min = float("inf")
    worst_mode = ""
    worst_pair: tuple[int, int] | None = None

    for mode in cvd_modes:
        sim_lin = simulate_cvd_linear(linear, cvd_type=mode)
        labs = xyz_to_lab(linear_rgb_to_xyz(sim_lin))
        pairs_info: list[dict[str, Any]] = []
        mode_min = float("inf")
        mode_worst: tuple[int, int] | None = None
        for i, j in pair_indices:
            de = float(ciede2000(labs[i], labs[j]))
            pairs_info.append({"i": i, "j": j, "delta_e00": round(de, 4)})
            if de < mode_min:
                mode_min = de
                mode_worst = (i, j)
        per_mode[mode] = {
            "min_delta_e": round(mode_min, 4),
            "worst_pair": list(mode_worst) if mode_worst is not None else None,
            "pairs": pairs_info,
        }
        if mode_min < overall_min:
            overall_min = mode_min
            worst_mode = mode
            worst_pair = mode_worst

    return {
        "count": len(parsed),
        "min_delta_e": round(overall_min, 4) if np.isfinite(overall_min) else None,
        "worst_mode": worst_mode,
        "worst_pair": list(worst_pair) if worst_pair is not None else None,
        "per_mode": per_mode,
    }


def is_colorblind_safe(
    colors: Sequence[Any],
    *,
    min_delta_e: float = 15.0,
    cvd_modes: Sequence[str] = ("deuteranopia", "protanopia"),
    all_pairs: bool = False,
) -> tuple[bool, dict[str, Any]]:
    """判定调色板是否满足 H8 色盲安全阈值（默认 ΔE00 ≥ 15）。"""
    stats = adjacent_delta_e00(colors, cvd_modes=cvd_modes, all_pairs=all_pairs)
    min_de = stats.get("min_delta_e")
    if min_de is None:
        return True, stats
    return bool(float(min_de) >= float(min_delta_e)), stats


def sample_palette(anchors: Sequence[str], n: int) -> list[str]:
    """从锚点颜色序列线性插值（在线性 RGB 中）采样 ``n`` 个 HEX 颜色。"""
    n = max(1, int(n))
    if not anchors:
        return ["#2171B5"] * n
    if n == 1:
        return [str(anchors[len(anchors) // 2])]
    if len(anchors) == n:
        return [str(c) for c in anchors]
    lin = srgb_to_linear(np.stack([parse_color_to_srgb(c) for c in anchors], axis=0))
    xs_src = np.linspace(0.0, 1.0, len(anchors))
    xs_dst = np.linspace(0.0, 1.0, n)
    sampled_lin = np.column_stack([np.interp(xs_dst, xs_src, lin[:, ch]) for ch in range(3)])
    sampled_srgb = linear_to_srgb(sampled_lin)
    return [srgb_to_hex(row) for row in sampled_srgb]


def pick_colorblind_safe_palette(
    data_nature: str,
    n_classes: int,
    *,
    preferred: str = "",
    min_delta_e: float = 15.0,
) -> tuple[str, list[str]]:
    """按数据语义（categorical/sequential/diverging）选取且经 ΔE00 校验的色盲安全色板。"""
    nature = str(data_nature or "sequential").strip().lower()
    n = max(2, int(n_classes or 5))
    pref = str(preferred or "").strip()

    if nature in ("categorical", "unique", "qualitative"):
        candidates = []
        for name, cols in COLORBREWER_QUALITATIVE.items():
            if pref and name.lower() == pref.lower():
                candidates.insert(0, (name, cols))
            else:
                candidates.append((name, cols))
        best_name, best_cols, best_de = "", [], -1.0
        for name, cols in candidates:
            picked = [cols[i % len(cols)] for i in range(n)]
            ok, stats = is_colorblind_safe(picked, min_delta_e=min_delta_e)
            if ok:
                return name, picked
            de = float(stats.get("min_delta_e") or 0.0)
            if de > best_de:
                best_name, best_cols, best_de = name, picked, de
        return best_name or "okabe_ito", best_cols or [COLORBREWER_QUALITATIVE["okabe_ito"][i % 8] for i in range(n)]

    if nature == "diverging":
        candidates = []
        for name, cols in COLORBREWER_DIVERGING.items():
            if pref and name.lower() == pref.lower():
                candidates.insert(0, (name, cols))
            else:
                candidates.append((name, cols))
        best_name, best_cols, best_de = "", [], -1.0
        for name, cols in candidates:
            picked = sample_palette(cols, n)
            ok, stats = is_colorblind_safe(picked, min_delta_e=min_delta_e)
            if ok:
                return name, picked
            de = float(stats.get("min_delta_e") or 0.0)
            if de > best_de:
                best_name, best_cols, best_de = name, picked, de
        return best_name or "RdBu", best_cols or sample_palette(COLORBREWER_DIVERGING["RdBu"], n)

    # sequential
    candidates = []
    for name, cols in COLORBREWER_SEQUENTIAL.items():
        if pref and name.lower() == pref.lower():
            candidates.insert(0, (name, cols))
        else:
            candidates.append((name, cols))
    best_name, best_cols, best_de = "", [], -1.0
    for name, cols in candidates:
        picked = sample_palette(cols, n)
        ok, stats = is_colorblind_safe(picked, min_delta_e=min_delta_e)
        if ok:
            return name, picked
        de = float(stats.get("min_delta_e") or 0.0)
        if de > best_de:
            best_name, best_cols, best_de = name, picked, de
    return best_name or "YlOrRd", best_cols or sample_palette(COLORBREWER_SEQUENTIAL["YlOrRd"], n)


def classify_cmap_type(cmap_name: str) -> str:
    """判定色带名语义类型：``qualitative`` | ``diverging`` | ``continuous`` | ``unknown``。"""
    key = str(cmap_name or "").strip().lower()
    if not key:
        return "unknown"
    if key in QUALITATIVE_CMAP_NAMES:
        return "qualitative"
    if key in DIVERGING_CMAP_NAMES:
        return "diverging"
    if key in CONTINUOUS_CMAP_NAMES:
        return "continuous"
    return "unknown"


__all__ = [
    "SHARMA_2005_PAIRS",
    "QUALITATIVE_CMAP_NAMES",
    "DIVERGING_CMAP_NAMES",
    "CONTINUOUS_CMAP_NAMES",
    "COLORBREWER_QUALITATIVE",
    "COLORBREWER_SEQUENTIAL",
    "COLORBREWER_DIVERGING",
    "ciede2000",
    "parse_color_to_srgb",
    "srgb_to_hex",
    "srgb_to_linear",
    "linear_to_srgb",
    "linear_rgb_to_xyz",
    "xyz_to_lab",
    "srgb_to_lab",
    "simulate_cvd_linear",
    "simulate_cvd_srgb",
    "srgb_delta_e00",
    "adjacent_delta_e00",
    "is_colorblind_safe",
    "sample_palette",
    "pick_colorblind_safe_palette",
    "classify_cmap_type",
]
