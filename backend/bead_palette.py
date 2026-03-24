"""
MARD 拼豆标准色号数据库。

色号体系参考 MARD 品牌色号顺序对照表。
每条记录: (MARD色号, 中文名称, R, G, B)
"""

from __future__ import annotations

import numpy as np

# fmt: off
# (MARD色号, 中文名称, R, G, B)
BEAD_COLORS: list[tuple[str, str, int, int, int]] = [

    # ── A 系列：肤色 / 棕色 / 红色 / 灰色 ──

    ("A1",  "米白",       250, 245, 230),
    ("A2",  "白色",       255, 255, 255),
    ("A3",  "珍珠白",     245, 240, 225),
    ("A4",  "亮白",       248, 248, 248),
    ("A5",  "浅灰",       190, 190, 190),
    ("A6",  "中灰",       140, 140, 140),
    ("A7",  "银灰",       210, 210, 210),
    ("A8",  "深灰",       100, 100, 100),
    ("A9",  "炭灰",       55,  55,  55),
    ("A10", "浅肤",       245, 210, 180),
    ("A11", "肤色",       225, 180, 140),
    ("A12", "深肤",       210, 160, 120),
    ("A13", "浅棕",       195, 140, 100),
    ("A14", "卡其",       175, 130,  85),
    ("A15", "棕色",       150, 105,  60),
    ("A16", "深棕",       125,  82,  42),
    ("A17", "咖啡",       100,  65,  30),
    ("A18", "巧克力",      78,  48,  22),
    ("A19", "黑棕",        55,  32,  15),
    ("A20", "红棕",       140,  55,  30),
    ("A21", "暗红",       165,  25,  20),
    ("A22", "大红",       220,  35,  28),
    ("A23", "深红",       185,  25,  22),
    ("A24", "酒红",       145,  18,  22),
    ("A25", "暗酒红",     115,  12,  18),
    ("A26", "枣红",        85,   8,  15),

    # ── B 系列：粉色 / 紫色 / 蓝色 ──

    ("B1",  "浅粉",       255, 205, 210),
    ("B2",  "淡粉",       255, 225, 228),
    ("B3",  "藏蓝",        15,  22,  62),
    ("B4",  "深海蓝",      18,  40,  88),
    ("B5",  "暗蓝",        14,  28,  68),
    ("B6",  "墨蓝",         8,  12,  38),
    ("B7",  "深青",        12,  62,  82),
    ("B8",  "墨青",         8,  38,  52),
    ("B9",  "深青绿",      15,  65,  58),
    ("B10", "粉色",       240, 150, 160),
    ("B11", "玫粉",       232, 125, 138),
    ("B12", "桃粉",       218, 100, 118),
    ("B13", "桃红",       205,  75,  98),
    ("B14", "玫红",       190,  50,  78),
    ("B15", "品红",       175,  38,  68),
    ("B16", "紫红",       155,  30,  60),
    ("B17", "深紫红",     135,  25,  55),
    ("B18", "暗紫红",     110,  22,  48),
    ("B19", "紫色",        92,  28,  75),
    ("B20", "深紫",        72,  22,  82),
    ("B21", "暗紫",        58,  18,  88),
    ("B22", "蓝紫",        48,  20,  95),
    ("B23", "深蓝紫",      38,  18, 105),
    ("B24", "靛紫",        32,  15, 112),
    ("B25", "靛蓝",        28,  18, 125),
    ("B26", "蓝靛",        25,  25, 140),
    ("B27", "宝蓝",        22,  48, 160),
    ("B28", "皇家蓝",      28,  68, 178),
    ("B29", "钴蓝",        32,  88, 192),
    ("B30", "天蓝",        48, 130, 215),
    ("B31", "亮蓝",        65, 155, 230),
    ("B32", "浅蓝",        95, 178, 242),

    # ── C 系列：青色 / 绿色 / 黄色 / 黑色 ──

    ("C1",  "青绿",        25, 138, 110),
    ("C2",  "墨绿",        10,  48,  28),
    ("C3",  "深墨绿",      15,  72,  42),
    ("C4",  "森林绿",      22,  88,  48),
    ("C5",  "暗绿",        12,  58,  35),
    ("C6",  "黑绿",         8,  40,  22),
    ("C7",  "黑色",         8,   8,   8),
    ("C8",  "深炭",        22,  18,  15),
    ("C9",  "炭黑",        35,  30,  25),
    ("C10", "橄榄绿",      55, 105,  52),
    ("C11", "深草绿",      42, 115,  55),
    ("C12", "苔绿",        58, 110,  48),
    ("C13", "常青绿",      32, 125,  58),
    ("C14", "翠绿",        38, 148,  62),
    ("C15", "草绿",        55, 168,  72),
    ("C16", "绿色",        68, 185,  82),
    ("C17", "嫩绿",        88, 205,  98),
    ("C18", "亮绿",       110, 218, 108),
    ("C19", "黄绿",       140, 225, 100),
    ("C20", "浅黄绿",     168, 232, 112),
    ("C21", "青柠",       192, 238, 125),
    ("C22", "浅青柠",     212, 242, 145),
    ("C23", "奶绿",       228, 245, 168),
    ("C24", "浅黄",       242, 242, 175),
    ("C25", "米黄",       248, 245, 198),
    ("C26", "鹅黄",       250, 242, 175),
    ("C27", "柠檬黄",     255, 238, 105),
    ("C28", "明黄",       255, 225,  55),
    ("C29", "金黄",       248, 208,  35),

    # ── D 系列 ──

    ("D1",  "橄榄棕",      88,  75,  35),
]
# fmt: on

# ── 全量色板索引 ──
_all_palette_codes: list[str] = [c[0] for c in BEAD_COLORS]
_all_palette_names: list[str] = [c[1] for c in BEAD_COLORS]
_all_palette_rgb: np.ndarray | None = None


def _get_full_palette() -> np.ndarray:
    global _all_palette_rgb
    if _all_palette_rgb is None:
        _all_palette_rgb = np.array(
            [(r, g, b) for _, _, r, g, b in BEAD_COLORS], dtype=np.float64,
        )
    return _all_palette_rgb


# ── 鲜艳色号子集（排除所有灰色/暗色/模糊变体）──
VIVID_CODES: set[str] = {
    # 黑白
    "A2",   # 白色
    "C7",   # 黑色
    # 肤色/棕色（只保留代表色）
    "A10",  # 浅肤
    "A11",  # 肤色
    "A15",  # 棕色
    # 红色
    "A22",  # 大红
    # 粉色
    "B1",   # 浅粉
    "B2",   # 淡粉
    "B10",  # 粉色
    "B14",  # 玫红
    # 紫色
    "B19",  # 紫色
    # 蓝色
    "B27",  # 宝蓝
    "B30",  # 天蓝
    "B31",  # 亮蓝
    "B32",  # 浅蓝
    # 绿色
    "C14",  # 翠绿
    "C16",  # 绿色
    "C17",  # 嫩绿
    # 黄色
    "C27",  # 柠檬黄
    "C28",  # 明黄
    "C29",  # 金黄
    # 橙色/红棕
    "A20",  # 红棕
}

_vivid_indices: list[int] | None = None
_vivid_palette: np.ndarray | None = None
_vivid_codes: list[str] | None = None
_vivid_names: list[str] | None = None


def _get_vivid_palette() -> tuple[np.ndarray, list[str], list[str]]:
    global _vivid_indices, _vivid_palette, _vivid_codes, _vivid_names
    if _vivid_palette is None:
        full = _get_full_palette()
        _vivid_indices = [i for i, c in enumerate(BEAD_COLORS) if c[0] in VIVID_CODES]
        _vivid_palette = full[_vivid_indices]
        _vivid_codes = [_all_palette_codes[i] for i in _vivid_indices]
        _vivid_names = [_all_palette_names[i] for i in _vivid_indices]
    return _vivid_palette, _vivid_codes, _vivid_names


# ── 黑白常量 ──
_BLACK_CODE = "C7"
_BLACK_NAME = "黑色"
_BLACK_RGB  = np.array([8, 8, 8], dtype=np.uint8)
_WHITE_CODE = "A2"
_WHITE_NAME = "白色"
_WHITE_RGB  = np.array([255, 255, 255], dtype=np.uint8)

_DARK_LUMINANCE   = 100   # 亮度 < 此值 → 黑色
_GREY_SAT_LIMIT   = 0.12  # 饱和度 < 此值视为灰色
_GREY_WHITE_SPLIT = 180   # 灰色亮度 >= 此值 → 白色，否则 → 黑色
_GREY_RGB_SPREAD  = 15    # max(R,G,B)-min(R,G,B) < 此值 → 视为灰色

# MARD 色板中的纯灰色系色号（R≈G≈B）
_GREY_SAFE_CODES: set[str] = {"A2", "A4", "A5", "A6", "A7", "A8", "A9", "C7"}
_grey_safe_cache: list[tuple[int, float]] | None = None


def _get_grey_safe() -> list[tuple[int, float]]:
    """返回灰色安全色的 (index, luminance) 列表，按亮度排序。"""
    global _grey_safe_cache
    if _grey_safe_cache is None:
        palette = _get_full_palette()
        items = []
        for i, code in enumerate(_all_palette_codes):
            if code in _GREY_SAFE_CODES:
                r, g, b = palette[i]
                items.append((i, _luminance(r, g, b)))
        items.sort(key=lambda x: x[1])
        _grey_safe_cache = items
    return _grey_safe_cache


def _luminance(r: float, g: float, b: float) -> float:
    """感知亮度（ITU-R BT.601），范围 0-255。"""
    return 0.299 * r + 0.587 * g + 0.114 * b


_full_hsv_cache: np.ndarray | None = None


def _get_full_hsv() -> np.ndarray:
    """缓存完整 MARD 色板的 HSV 值，形状 (N, 3)。"""
    global _full_hsv_cache
    if _full_hsv_cache is None:
        from colorsys import rgb_to_hsv as _r2h
        palette = _get_full_palette()
        hsv_list = []
        for r, g, b in palette:
            hsv_list.append(_r2h(r / 255.0, g / 255.0, b / 255.0))
        _full_hsv_cache = np.array(hsv_list, dtype=np.float64)
    return _full_hsv_cache


def _hsv_distance(
    h1: float, s1: float, v1: float,
    h2: float, s2: float, v2: float,
) -> float:
    """
    HSV 加权感知距离。

    色相差（环形）权重最高，饱和度次之，亮度最低。
    这样红色永远优先匹配红系色号，不会跑到粉灰系。
    """
    dh = min(abs(h1 - h2), 1.0 - abs(h1 - h2))
    ds = abs(s1 - s2)
    dv = abs(v1 - v2)

    W_H = 4.0
    W_S = 2.0
    W_V = 1.0

    return (W_H * dh) ** 2 + (W_S * ds) ** 2 + (W_V * dv) ** 2


def snap_to_bead_colors(
    centers: np.ndarray,
    vivid: bool = True,
) -> tuple[np.ndarray, list[str], list[str]]:
    """
    将颜色中心吸附到 MARD 拼豆色号（完整 88 色）。

    策略（按优先级依次判断）:
      1. 纯黑区域：亮度极低 且 低饱和度 → 黑色 C7
      2. 灰色区域：饱和度 < 0.12 → 按亮度匹配最近的灰/黑/白
      3. 有彩色 → 在 HSV 空间匹配最近色号（色相优先）

    使用完整 88 色 MARD 色板，确保颜色映射更贴近原图。
    """
    from colorsys import rgb_to_hsv

    full_palette = _get_full_palette()
    full_hsv = _get_full_hsv()
    centers_f = centers.astype(np.float64)

    snapped = np.empty((len(centers_f), 3), dtype=np.uint8)
    codes: list[str] = []
    names: list[str] = []

    grey_safe = _get_grey_safe()

    for i in range(len(centers_f)):
        r, g, b = centers_f[i]
        lum = _luminance(r, g, b)
        h, s, v = rgb_to_hsv(r / 255.0, g / 255.0, b / 255.0)

        # Rule 0: 灰色保护 — R≈G≈B (差值<15) 强制只映射灰色系 MARD
        rgb_spread = float(max(r, g, b) - min(r, g, b))
        if rgb_spread < _GREY_RGB_SPREAD:
            best_idx, best_dist = grey_safe[0][0], float("inf")
            for gs_idx, gs_lum in grey_safe:
                d = abs(lum - gs_lum)
                if d < best_dist:
                    best_dist = d
                    best_idx = gs_idx
            snapped[i] = full_palette[best_idx].astype(np.uint8)
            codes.append(_all_palette_codes[best_idx])
            names.append(_all_palette_names[best_idx])
            continue

        # Rule 1: 极暗无彩 → 黑色
        if lum < 40 and s < 0.20:
            snapped[i] = _BLACK_RGB
            codes.append(_BLACK_CODE)
            names.append(_BLACK_NAME)
            continue

        # Rule 2: 低饱和 → 在灰度系列中按亮度找最近
        if s < _GREY_SAT_LIMIT:
            best_idx = 0
            best_dist = float("inf")
            for j in range(len(full_hsv)):
                _, ps, _ = full_hsv[j]
                if ps > 0.15:
                    continue
                pr, pg, pb = full_palette[j]
                p_lum = _luminance(pr, pg, pb)
                d = abs(lum - p_lum)
                if d < best_dist:
                    best_dist = d
                    best_idx = j
            snapped[i] = full_palette[best_idx].astype(np.uint8)
            codes.append(_all_palette_codes[best_idx])
            names.append(_all_palette_names[best_idx])
            continue

        # Rule 3: 有彩色 → 全色板 HSV 加权距离（色相优先）
        best_idx = 0
        best_dist = float("inf")
        for j in range(len(full_hsv)):
            ph, ps, pv = full_hsv[j]
            if ps < 0.05:
                continue
            d = _hsv_distance(h, s, v, ph, ps, pv)
            if d < best_dist:
                best_dist = d
                best_idx = j

        snapped[i] = full_palette[best_idx].astype(np.uint8)
        codes.append(_all_palette_codes[best_idx])
        names.append(_all_palette_names[best_idx])

    return snapped, codes, names
