"""
拼豆图像处理核心模块 —— 五步流水线，每步皆为独立可复用函数。

完整流程:
    Step 1  remove_bg()            自动抠图（rembg / U2Net）
    Step 2  trim_transparent()     裁剪主体，去掉透明边缘
    Step 3  center_crop_resize()   居中裁剪 + 缩放到目标网格分辨率
    Step 4  quantize_colors()      K-means 颜色量化
    Step 5  build_bead_grid()      构建拼豆网格数据

主入口:
    process_image_to_beads()       一键串联全部步骤
"""

from __future__ import annotations

import io
from dataclasses import dataclass

import numpy as np
import colorsys

from PIL import Image, ImageDraw, ImageFilter, ImageFont


# ===================================================================
# 数据结构
# ===================================================================

@dataclass
class ColorInfo:
    """单条颜色信息（编号从 1 开始）。"""
    index: int
    rgb: tuple[int, int, int]          # 渲染用色（接近原图的量化色）
    hex_code: str
    count: int
    bead_code: str = ""
    bead_name: str = ""
    bead_rgb: tuple[int, int, int] = (0, 0, 0)  # MARD 标准色 RGB


@dataclass
class BeadGrid:
    """颜色量化后的拼豆网格（纯数据）。"""
    grid: np.ndarray       # (H, W) uint16  颜色索引 0‥N-1
    palette: np.ndarray    # (N, 3) uint8   RGB 调色板
    counts: np.ndarray     # (N,)   int64   每种颜色的像素数
    width: int
    height: int
    extra: list[tuple[str, str]] | None = None  # [(色号, 名称), ...]


@dataclass
class ProcessResult:
    """完整处理结果：四张图 + 网格数据。"""
    grid_image: Image.Image        # 主图（彩色网格 + 标题 + 图例）
    numbered_image: Image.Image    # 编号版（每格标数字，方便对照）
    legend_image: Image.Image      # 独立颜色说明表（可单独打印）
    showcase_image: Image.Image    # 商品展示图（模拟实物效果）
    pixel_matrix: list[list[int]]
    colors: list[ColorInfo]
    width: int
    height: int


# ===================================================================
# Step 0 — 图片加载
# ===================================================================

def load_image(source: bytes | str | Image.Image) -> Image.Image:
    """统一加载图片，返回原始模式（可能是 RGB / RGBA / L 等）。"""
    if isinstance(source, Image.Image):
        return source.copy()
    if isinstance(source, (bytes, bytearray)):
        return Image.open(io.BytesIO(source))
    return Image.open(source)


# ===================================================================
# Step 1 — 自动抠图
# ===================================================================

def remove_bg(img: Image.Image, *, model: str = "u2net") -> Image.Image:
    """
    去除图片背景，返回 RGBA 图片。

    内部调用 rembg 库（基于 U2Net），首次使用会自动下载模型。
    """
    from rembg import remove, new_session

    buf_in = io.BytesIO()
    img.convert("RGB").save(buf_in, format="PNG")

    session = new_session(model)
    result_bytes: bytes = remove(buf_in.getvalue(), session=session)

    return Image.open(io.BytesIO(result_bytes)).convert("RGBA")


# ===================================================================
# Step 2 — 裁剪主体（去掉透明边缘）
# ===================================================================

def trim_transparent(img: Image.Image, padding: int = 0) -> Image.Image:
    """
    找到 RGBA 图片中不透明像素的最小外接矩形，裁掉四周的透明区域。

    对于 RGB 图片（无 alpha 通道）直接返回原图。

    参数:
        img:     输入图片
        padding: 主体四周额外保留的像素数（防止紧贴边缘）
    """
    if img.mode != "RGBA":
        return img

    alpha = np.array(img.split()[3])

    rows = np.any(alpha > 0, axis=1)
    cols = np.any(alpha > 0, axis=0)

    if not rows.any():
        return img

    y_min, y_max = int(np.argmax(rows)), int(alpha.shape[0] - 1 - np.argmax(rows[::-1]))
    x_min, x_max = int(np.argmax(cols)), int(alpha.shape[1] - 1 - np.argmax(cols[::-1]))

    x_min = max(0, x_min - padding)
    y_min = max(0, y_min - padding)
    x_max = min(img.width - 1, x_max + padding)
    y_max = min(img.height - 1, y_max + padding)

    return img.crop((x_min, y_min, x_max + 1, y_max + 1))


# ===================================================================
# Step 3 — 居中裁剪 + 缩放
# ===================================================================

def composite_on_bg(
    img: Image.Image,
    bg_color: tuple[int, int, int] = (255, 255, 255),
) -> Image.Image:
    """将 RGBA 图片合成到纯色背景上，返回 RGB 图片。"""
    if img.mode != "RGBA":
        return img.convert("RGB")
    background = Image.new("RGB", img.size, bg_color)
    background.paste(img, mask=img.split()[3])
    return background


def center_crop_resize(img: Image.Image, tw: int, th: int) -> Image.Image:
    """
    居中裁剪后缩放到恰好 tw×th，不变形。

    策略：按目标宽高比裁出原图中最大的居中区域，再 NEAREST 缩放（无抗锯齿）。
    """
    src_w, src_h = img.size
    target_ratio = tw / th
    src_ratio = src_w / src_h

    if src_ratio > target_ratio:
        crop_w = int(src_h * target_ratio)
        offset = (src_w - crop_w) // 2
        img = img.crop((offset, 0, offset + crop_w, src_h))
    elif src_ratio < target_ratio:
        crop_h = int(src_w / target_ratio)
        offset = (src_h - crop_h) // 2
        img = img.crop((0, offset, src_w, offset + crop_h))

    return img.resize((tw, th), Image.NEAREST)


def fit_subject_on_canvas(
    img: Image.Image,
    tw: int,
    th: int,
    fill_ratio: float = 0.82,
    bg_color: tuple[int, int, int] = (255, 255, 255),
) -> Image.Image:
    """
    将主体等比缩放到占画布 fill_ratio 比例，居中放置，不裁切。

    与 center_crop_resize 不同：
    - 不会裁掉主体任何部分
    - 主体自动放大到占画布 ~80%
    - 四周留白均匀（白色背景）
    """
    src_w, src_h = img.size
    area_w = max(1, int(tw * fill_ratio))
    area_h = max(1, int(th * fill_ratio))

    scale = min(area_w / src_w, area_h / src_h)
    new_w = max(1, int(src_w * scale))
    new_h = max(1, int(src_h * scale))

    subject = img.resize((new_w, new_h), Image.NEAREST)

    canvas = Image.new("RGB", (tw, th), bg_color)
    offset_x = (tw - new_w) // 2
    offset_y = (th - new_h) // 2
    canvas.paste(subject, (offset_x, offset_y))

    return canvas


# ===================================================================
# Step 3.5 — 饱和度预增强 & 量化后回拉
# ===================================================================

def _boost_image_saturation(img: Image.Image, factor: float = 1.35) -> Image.Image:
    """
    对整张图片在 HSV 空间提升饱和度，防止后续量化把鲜艳色拉灰。

    只增强有彩色像素（S > 0.08），不影响黑白灰。
    """
    from PIL import ImageEnhance
    return ImageEnhance.Color(img.convert("RGB")).enhance(factor)


def _saturate_centers(
    centers: np.ndarray,
    min_sat: float = 0.50,
    target_sat: float = 0.65,
) -> np.ndarray:
    """
    量化后的"饱和度回拉"：如果有彩色中心的饱和度低于 min_sat，
    强制提升到 target_sat，保证输出颜色鲜艳。

    跳过黑色（V<0.15）、白色（S<0.05 且 V>0.90）和灰色（S<0.08）。
    """
    from colorsys import rgb_to_hsv, hsv_to_rgb

    out = centers.copy().astype(np.float64)
    for i in range(len(out)):
        r, g, b = out[i] / 255.0
        h, s, v = rgb_to_hsv(r, g, b)

        if v < 0.15 or s < 0.08:
            continue

        if s < min_sat:
            s = target_sat
            v = min(v * 1.05, 1.0)
            r2, g2, b2 = hsv_to_rgb(h, s, v)
            out[i] = [r2 * 255, g2 * 255, b2 * 255]

    return np.clip(out, 0, 255).astype(np.uint8)


# ===================================================================
# Step 3.8 — 从原图提取主色（allowed_colors）
# ===================================================================

def extract_dominant_colors(
    img: Image.Image,
    n_colors: int,
) -> np.ndarray:
    """
    从原图（缩放前）提取 dominant colors 作为后续量化的约束色板。

    流程:
      1. 在原图上做大范围 median-cut（64 色候选）
      2. 按 pixel_count × (1 + saturation) 评分排序
      3. 贪心选取：每次选分最高且与已选颜色 RGB 距离 > 20 的
      4. 对选中的颜色做清洗：
         - 极暗无彩（lum<50, S<0.15）→ 纯黑 (0,0,0)
         - 极亮无彩（lum>220, S<0.15）→ 纯白 (255,255,255)
         - 低饱和中灰（S<0.10, 50<=lum<=220）→ 保留原值
         - 其余保留原值
      5. 保证至少包含黑色和白色（结构色）

    返回:
        allowed: (M, 3) uint8, M ≈ n_colors
    """
    from colorsys import rgb_to_hsv

    rgb_img = img.convert("RGB")

    n_candidates = min(64, max(n_colors * 6, 32))
    quantized = rgb_img.quantize(colors=n_candidates, method=Image.Quantize.MEDIANCUT, dither=0)
    pal_flat = quantized.getpalette()[:n_candidates * 3]
    candidates = np.array(pal_flat, dtype=np.uint8).reshape(-1, 3)

    q_arr = np.asarray(quantized, dtype=np.int32).ravel()
    counts = np.bincount(q_arr, minlength=len(candidates))
    total_px = max(1, int(counts.sum()))

    scores = np.zeros(len(candidates), dtype=np.float64)
    for i, (r, g, b) in enumerate(candidates):
        _, s, v = rgb_to_hsv(r / 255.0, g / 255.0, b / 255.0)
        px_ratio = counts[i] / total_px
        scores[i] = px_ratio * (1.0 + s * 1.5)

    ranked = np.argsort(-scores)

    MIN_DIST = 20.0
    selected: list[int] = []
    for idx in ranked:
        if len(selected) >= n_colors:
            break
        c = candidates[idx].astype(np.float64)
        too_close = any(
            np.sqrt(np.sum((c - candidates[si].astype(np.float64)) ** 2)) < MIN_DIST
            for si in selected
        )
        if not too_close:
            selected.append(int(idx))

    colors_out = []
    has_black = False
    has_white = False

    for idx in selected:
        r, g, b = candidates[idx]
        _, s, _ = rgb_to_hsv(r / 255.0, g / 255.0, b / 255.0)
        lum = 0.299 * r + 0.587 * g + 0.114 * b

        if s < 0.15 and lum < 50:
            colors_out.append(np.array([0, 0, 0], dtype=np.uint8))
            has_black = True
        elif s < 0.15 and lum > 220:
            colors_out.append(np.array([255, 255, 255], dtype=np.uint8))
            has_white = True
        else:
            colors_out.append(candidates[idx])

    if not has_black:
        colors_out.append(np.array([0, 0, 0], dtype=np.uint8))
    if not has_white:
        colors_out.append(np.array([255, 255, 255], dtype=np.uint8))

    seen: set[tuple[int, int, int]] = set()
    deduped = []
    for c in colors_out:
        key = (int(c[0]), int(c[1]), int(c[2]))
        if key not in seen:
            seen.add(key)
            deduped.append(c)

    return np.array(deduped, dtype=np.uint8)


def _dedup_snapped(
    rgb: np.ndarray,
    codes: list[str],
    names: list[str],
) -> dict:
    """
    对 snap 后的 MARD 颜色去重，返回唯一的 rgb/codes/names 集合。
    """
    seen: set[str] = set()
    out_rgb, out_codes, out_names = [], [], []
    for i in range(len(codes)):
        if codes[i] not in seen:
            seen.add(codes[i])
            out_rgb.append(rgb[i])
            out_codes.append(codes[i])
            out_names.append(names[i])
    return {
        "rgb": np.array(out_rgb, dtype=np.uint8),
        "codes": out_codes,
        "names": out_names,
    }


# ===================================================================
# Step 4 — 像素映射到 allowed_colors
# ===================================================================

def quantize_colors(
    img: Image.Image,
    n_colors: int,
    allowed_colors: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """
    将图片像素量化到指定色板。

    如果提供了 allowed_colors（从原图提取的主色），
    直接把每个像素映射到最近的 allowed color，
    不再做二次 median-cut（避免颜色偏移）。

    如果没提供 allowed_colors，退回 median-cut 自由提取。
    """
    from colorsys import rgb_to_hsv

    rgb_img = img.convert("RGB")
    pixels = np.asarray(rgb_img, dtype=np.float64).reshape(-1, 3)

    if allowed_colors is not None:
        centers = allowed_colors
    else:
        extra = min(n_colors * 3, 256)
        quantized = rgb_img.quantize(colors=extra, method=Image.Quantize.MEDIANCUT, dither=0)
        pal_flat = quantized.getpalette()[:extra * 3]
        q_centers = np.array(pal_flat, dtype=np.uint8).reshape(-1, 3)

        q_arr = np.asarray(quantized, dtype=np.int32).ravel()
        q_counts = np.bincount(q_arr, minlength=len(q_centers))

        scores = np.zeros(len(q_centers), dtype=np.float64)
        for i, (r, g, b) in enumerate(q_centers):
            scores[i] = _color_priority(float(r), float(g), float(b), int(q_counts[i]))

        ranked = np.argsort(-scores)
        selected: list[int] = []
        MIN_DIST = 25.0
        for idx in ranked:
            if len(selected) >= n_colors:
                break
            c = q_centers[idx].astype(np.float64)
            too_close = any(
                np.sqrt(np.sum((c - q_centers[si].astype(np.float64)) ** 2)) < MIN_DIST
                for si in selected
            )
            if not too_close:
                selected.append(int(idx))
        centers = q_centers[selected]

    centers_f = centers.astype(np.float64)
    dists = np.linalg.norm(pixels[:, None, :] - centers_f[None, :, :], axis=2)
    labels = dists.argmin(axis=1).astype(np.int32)

    # ── 灰色保护：灰色像素 (max-min < 15) 禁止映射到非灰色 ──
    _GREY_SPREAD = 15.0
    grey_center_mask = np.array([
        float(max(c[0], c[1], c[2]) - min(c[0], c[1], c[2])) < _GREY_SPREAD
        for c in centers_f
    ])
    grey_center_indices = np.where(grey_center_mask)[0]

    if len(grey_center_indices) > 0:
        px_max = pixels.max(axis=1)
        px_min = pixels.min(axis=1)
        grey_px_mask = (px_max - px_min) < _GREY_SPREAD

        if grey_px_mask.any():
            grey_centers_f = centers_f[grey_center_indices]
            grey_dists = np.linalg.norm(
                pixels[grey_px_mask, None, :] - grey_centers_f[None, :, :], axis=2,
            )
            best_local = grey_dists.argmin(axis=1)
            labels[grey_px_mask] = grey_center_indices[best_local].astype(np.int32)

    return labels, centers


# ===================================================================
# Step 4.2 — 异常颜色过滤（占比 < 1% 的颜色删除并重映射）
# ===================================================================

def filter_rare_colors(
    labels: np.ndarray,
    centers: np.ndarray,
    min_ratio: float = 0.01,
) -> tuple[np.ndarray, np.ndarray]:
    """
    删除占比低于 min_ratio 的稀有颜色，将其像素重映射到最近的保留色。

    避免"脏蓝色""奇怪颜色"等噪声色残留在最终结果中。
    """
    total = len(labels)
    n = len(centers)
    counts = np.bincount(labels, minlength=n)

    keep_mask = (counts / max(total, 1)) >= min_ratio
    keep_indices = np.where(keep_mask)[0]

    if len(keep_indices) == 0 or len(keep_indices) == n:
        return labels, centers

    kept_centers = centers[keep_indices].astype(np.float64)

    old_to_new = np.full(n, -1, dtype=np.int32)
    for new_i, old_i in enumerate(keep_indices):
        old_to_new[old_i] = new_i

    rare_indices = np.where(~keep_mask)[0]
    for ri in rare_indices:
        c = centers[ri].astype(np.float64)
        dists = np.sqrt(np.sum((kept_centers - c) ** 2, axis=1))
        old_to_new[ri] = int(dists.argmin())

    new_labels = old_to_new[labels]
    return new_labels, kept_centers.astype(np.uint8)


# ===================================================================
# 颜色优先级（所有合并决策共用）
# ===================================================================

def _color_priority(r: float, g: float, b: float, pixel_count: int = 0) -> float:
    """
    计算颜色保留优先级，值越高越应该保留。

    优先级构成：
      - 高饱和有彩色（红/粉/蓝等）  → 高优先
      - 纯黑色（轮廓描边）           → 高优先
      - 纯白色（背景）               → 中优先
      - 低饱和灰色 / 低对比色         → 低优先
      - 像素数量作为附加权重
    """
    from colorsys import rgb_to_hsv

    h, s, v = rgb_to_hsv(r / 255.0, g / 255.0, b / 255.0)
    lum = 0.299 * r + 0.587 * g + 0.114 * b

    if lum < 30 and s < 0.15:
        quality = 8.0
    elif lum > 240 and s < 0.05:
        quality = 3.0
    elif s < 0.10:
        quality = 0.5
    else:
        quality = 1.0 + s * 6.0 + min(v, 0.9) * 2.0

    px_weight = (pixel_count ** 0.5) if pixel_count > 0 else 0.0

    return quality * 100.0 + px_weight


# ===================================================================
# Step 4.5 — 合并相近颜色
# ===================================================================

def merge_similar_colors(
    labels: np.ndarray,
    centers: np.ndarray,
    threshold: float = 30,
) -> tuple[np.ndarray, np.ndarray]:
    """
    合并 RGB 欧式距离 < threshold 的中心色。

    按颜色优先级排序：高饱和色、黑色优先保留，灰色优先被吸收。
    合并时保留高优先色的 RGB（不做加权平均，保持颜色纯净）。
    """
    n = len(centers)
    centers_f = centers.astype(np.float64)

    counts = np.bincount(labels, minlength=n)
    priorities = np.array([
        _color_priority(centers_f[i][0], centers_f[i][1], centers_f[i][2], int(counts[i]))
        for i in range(n)
    ])
    order = np.argsort(-priorities)

    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for rank_i in range(len(order)):
        i = int(order[rank_i])
        ri = find(i)
        for rank_j in range(rank_i + 1, len(order)):
            j = int(order[rank_j])
            rj = find(j)
            if ri == rj:
                continue
            diff = centers_f[ri] - centers_f[rj]
            dist = np.sqrt(np.sum(diff ** 2))
            if dist < threshold:
                parent[rj] = ri

    groups: dict[int, list[int]] = {}
    for i in range(n):
        root = find(i)
        groups.setdefault(root, []).append(i)

    old_to_new = np.empty(n, dtype=np.int32)
    new_centers = []
    for new_idx, (root, members) in enumerate(groups.items()):
        new_centers.append(centers_f[root].clip(0, 255))
        for m in members:
            old_to_new[m] = new_idx

    new_labels = old_to_new[labels]
    new_centers_arr = np.array(new_centers, dtype=np.uint8)

    return new_labels, new_centers_arr


# ===================================================================
# Step 4.7 — 扁平化模式（flat_color_mode）
# ===================================================================

def _flatten_colors(
    labels: np.ndarray,
    centers: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """
    扁平化颜色：将同一色相区域的渐变合并为纯色块。

    算法：
      1. 按 HSV 色相将所有有彩色中心分组（色相桶宽 30°）
      2. 每组内只保留：主色（像素最多）+ 最多 1 个高光变体
      3. 高光变体：同组中亮度最高且与主色明度差 > 0.15 的色
      4. 组内其他色全部吸收到主色
      5. 黑/白/灰直接保留不参与分组
    """
    from colorsys import rgb_to_hsv

    n = len(centers)
    counts = np.bincount(labels, minlength=n)

    HUE_BUCKET = 30
    BG_SAT = 0.10
    V_DIFF_MIN = 0.15

    groups: dict[int, list[int]] = {}
    achromatic: list[int] = []

    for i, c in enumerate(centers):
        r, g, b = c
        h, s, v = rgb_to_hsv(r / 255.0, g / 255.0, b / 255.0)
        if s < BG_SAT:
            achromatic.append(i)
        else:
            bucket = int(h * 360) // HUE_BUCKET
            groups.setdefault(bucket, []).append(i)

    remap = np.arange(n, dtype=np.int32)

    for bucket, members in groups.items():
        if len(members) <= 1:
            continue

        members.sort(key=lambda i: -int(counts[i]))
        dominant = members[0]

        dom_r, dom_g, dom_b = centers[dominant]
        _, _, dom_v = rgb_to_hsv(dom_r / 255.0, dom_g / 255.0, dom_b / 255.0)

        highlight = None
        best_v = -1.0
        for m in members[1:]:
            mr, mg, mb = centers[m]
            _, ms, mv = rgb_to_hsv(mr / 255.0, mg / 255.0, mb / 255.0)
            if mv > dom_v + V_DIFF_MIN and mv > best_v:
                best_v = mv
                highlight = m

        for m in members[1:]:
            if m == highlight:
                continue
            remap[m] = dominant

    keep_set = set(int(remap[i]) for i in range(n))
    keep_list = sorted(keep_set)
    old_to_new = np.empty(n, dtype=np.int32)
    for new_i, old_i in enumerate(keep_list):
        old_to_new[old_i] = new_i
    for i in range(n):
        old_to_new[i] = old_to_new[int(remap[i])]

    new_labels = old_to_new[labels]
    new_centers = centers[keep_list]

    return new_labels, new_centers


# ===================================================================
# 卡通模式检测
# ===================================================================

def _detect_cartoon(img: Image.Image) -> bool:
    """
    自动检测图片是否为卡通/插画风格。

    判据：
      1. 实际颜色种类少（量化到 32 色后，主色 <=12 个占 95% 像素）
      2. 边界硬（相邻像素颜色差异的分布呈双峰：大量 0 + 大量高值）
    两个条件都满足才判定为卡通。
    """
    rgb = img.convert("RGB")
    small = rgb.resize((80, 80), Image.NEAREST)
    q = small.quantize(colors=32, method=Image.Quantize.MEDIANCUT, dither=0)
    arr = np.asarray(q, dtype=np.int32).ravel()
    counts = np.bincount(arr, minlength=32)
    sorted_counts = np.sort(counts)[::-1]
    total = max(1, int(sorted_counts.sum()))
    cum = 0
    dominant = 0
    for c in sorted_counts:
        cum += int(c)
        dominant += 1
        if cum >= total * 0.95:
            break
    few_colors = dominant <= 12

    pixels = np.asarray(small, dtype=np.float64)
    h_diff = np.abs(pixels[:, 1:, :] - pixels[:, :-1, :]).mean(axis=2).ravel()
    v_diff = np.abs(pixels[1:, :, :] - pixels[:-1, :, :]).mean(axis=2).ravel()
    all_diff = np.concatenate([h_diff, v_diff])
    low_ratio = (all_diff < 5).sum() / max(1, len(all_diff))
    high_ratio = (all_diff > 30).sum() / max(1, len(all_diff))
    flat_dominant = low_ratio > 0.70
    has_edges = high_ratio > 0.02

    return few_colors and flat_dominant and has_edges


# ===================================================================
# Step 5 — 构建拼豆网格
# ===================================================================

def build_bead_grid(
    labels: np.ndarray,
    centers: np.ndarray,
    width: int,
    height: int,
) -> BeadGrid:
    """
    将量化结果组装为 BeadGrid。

    颜色按使用频率降序重新编号（最常用的颜色索引为 0）。
    """
    unique_labels, raw_counts = np.unique(labels, return_counts=True)

    freq_order = np.argsort(-raw_counts)
    sorted_labels = unique_labels[freq_order]
    sorted_counts = raw_counts[freq_order]

    remap = np.empty(centers.shape[0], dtype=np.uint16)
    remap[sorted_labels] = np.arange(len(sorted_labels), dtype=np.uint16)

    grid = remap[labels].reshape(height, width)
    palette = centers[sorted_labels]

    return BeadGrid(grid=grid, palette=palette, counts=sorted_counts,
                    width=width, height=height)


# ===================================================================
# 主入口 — 一键串联全部步骤
# ===================================================================

def process_image_to_beads(
    image: bytes | str | Image.Image,
    size: tuple[int, int | None] = (32, None),
    colors: int = 8,
    *,
    do_remove_bg: bool = False,
    bg_color: tuple[int, int, int] = (255, 255, 255),
    cell_size: int = 20,
    show_numbers: bool = False,
    flat_color: bool = False,
    cartoon_mode: str = "auto",
) -> ProcessResult:
    """
    完整流水线：上传图片 → 拼豆网格 + 渲染图纸。

    参数:
        image:        图片字节 / 文件路径 / PIL Image
        size:         (宽, 高)，高为 None 则按原图比例自动计算
        colors:       最大颜色数量
        do_remove_bg: 是否先自动抠图
        bg_color:     抠图后透明区域的填充颜色
        cell_size:    渲染图纸中每格的像素大小
        flat_color:   扁平化模式
        cartoon_mode: 卡通模式 "auto" | "on" | "off"

    返回:
        ProcessResult（含网格图纸、像素矩阵、颜色统计）
    """
    target_w, target_h = size

    # Step 0: 加载
    img = load_image(image)

    # Step 1: 抠图（可选）
    if do_remove_bg:
        img = remove_bg(img)

    # Step 2: 裁剪主体
    if img.mode == "RGBA":
        img = trim_transparent(img, padding=2)

    # Step 2.5: RGBA → RGB（合成到背景色上）
    img = composite_on_bg(img, bg_color)

    # 自动计算高度
    if target_h is None:
        target_h = max(1, round(target_w * img.height / img.width))

    # ── 卡通模式检测（在缩放前用原尺寸图分析）──
    is_cartoon = False
    if cartoon_mode == "on":
        is_cartoon = True
    elif cartoon_mode == "auto":
        is_cartoon = _detect_cartoon(img)

    # Step 3.8: 从原图提取主色 → 立即映射到 MARD 色库
    #   这一步在缩放前进行，得到的 allowed_colors 全部是合法 MARD 色号
    from bead_palette import snap_to_bead_colors
    dominant = extract_dominant_colors(img, colors)
    snapped_dom, dom_codes, dom_names = snap_to_bead_colors(dominant)
    allowed_mard = _dedup_snapped(snapped_dom, dom_codes, dom_names)

    # Step 3: 主体放大 + 居中放置（占画布 ~82%，不裁切）
    img = fit_subject_on_canvas(img, target_w, target_h, fill_ratio=0.82, bg_color=bg_color)

    if is_cartoon:
        colors = min(colors, 8)
        flat_color = True
        merge_threshold = 50
        contrast_dist = 65
    else:
        merge_threshold = 30
        contrast_dist = 50

    # Step 4: 每个像素直接映射到合法 MARD 色（不产生中间色）
    labels, centers = quantize_colors(img, colors,
                                      allowed_colors=allowed_mard["rgb"])

    # Step 4.2: 异常颜色过滤（占比 < 1% 的颜色删除，像素重映射到最近保留色）
    labels, centers = filter_rare_colors(labels, centers, min_ratio=0.01)

    # Step 4.5: 合并相近颜色（保留大色 RGB，不会产生新色）
    labels, centers = merge_similar_colors(labels, centers, threshold=merge_threshold)

    # Step 4.7: 扁平化模式
    if flat_color:
        labels, centers = _flatten_colors(labels, centers)

    # Step 5: 构建拼豆网格
    bead = build_bead_grid(labels, centers, target_w, target_h)

    # Step 5.5: 二次吸附保障（centers 经 merge/flatten 后可能微变，再次确认合法性）
    snapped_rgb, bead_codes, bead_names = snap_to_bead_colors(bead.palette)

    # Step 5.6: 合并映射到同一 MARD 色号的条目
    bead, mard_palette = _merge_duplicate_bead_colors(
        bead, snapped_rgb, bead_codes, bead_names,
    )

    # Step 5.7: 颜色对比优化
    bead, mard_palette = _ensure_color_contrast(bead, mard_palette, min_distance=contrast_dist)

    # Step 6: 轮廓强化（边缘像素替换为黑色，提高主体辨识度）
    bead = strengthen_outline(bead, mard_palette)
    mard_palette = bead.palette

    # 渲染和材料清单都用 MARD 标准色（颜色纯净鲜艳）
    color_list = _build_color_info_list(
        mard_palette, bead.counts,
        [c[0] for c in bead.extra],
        [c[1] for c in bead.extra],
        mard_palette,
    )
    matrix = bead.grid.tolist()
    grid_image = render_blueprint(matrix, color_list, target_w, target_h, cell_size, show_numbers)
    numbered_image = render_numbered_sheet(matrix, color_list, target_w, target_h)
    legend_image = render_legend_sheet(color_list, target_w, target_h)
    showcase_image = render_showcase(matrix, color_list, target_w, target_h)

    DPI = (300, 300)
    for im in (grid_image, numbered_image, legend_image, showcase_image):
        im.info["dpi"] = DPI

    return ProcessResult(
        grid_image=grid_image,
        numbered_image=numbered_image,
        legend_image=legend_image,
        showcase_image=showcase_image,
        pixel_matrix=matrix,
        colors=color_list,
        width=target_w,
        height=target_h,
    )


# ===================================================================
# 兼容旧接口（供 main.py 平滑迁移）
# ===================================================================

def process_image(
    image_bytes: bytes,
    grid_width: int = 32,
    grid_height: int | None = None,
    n_colors: int = 8,
    cell_size: int = 20,
    *,
    do_remove_bg: bool = False,
    bg_color: tuple[int, int, int] = (255, 255, 255),
    show_numbers: bool = False,
    flat_color: bool = False,
    cartoon_mode: str = "auto",
) -> ProcessResult:
    """旧接口包装，内部委托给 process_image_to_beads。"""
    return process_image_to_beads(
        image=image_bytes,
        size=(grid_width, grid_height),
        colors=n_colors,
        do_remove_bg=do_remove_bg,
        bg_color=bg_color,
        cell_size=cell_size,
        show_numbers=show_numbers,
        flat_color=flat_color,
        cartoon_mode=cartoon_mode,
    )


# ===================================================================
# Step 6 — 轮廓强化
# ===================================================================

def _ensure_color_contrast(
    bead: BeadGrid,
    palette: np.ndarray,
    min_distance: float = 50,
) -> tuple[BeadGrid, np.ndarray]:
    """
    检查最终调色板中所有颜色对的 RGB 距离。
    距离 < min_distance 的一对，将低优先级色合并到高优先级色。

    高饱和色、黑色轮廓优先保留；灰色、低对比色优先被吸收。
    """
    grid = bead.grid.copy()
    pal = palette.astype(np.float64)
    counts = bead.counts.copy().astype(np.int64)
    extra = list(bead.extra or [])
    n = len(pal)

    merged_to = list(range(n))

    priorities = np.array([
        _color_priority(pal[i][0], pal[i][1], pal[i][2], int(counts[i]))
        for i in range(n)
    ])
    order = np.argsort(-priorities)

    for rank_i in range(len(order)):
        i = int(order[rank_i])
        if merged_to[i] != i:
            continue
        for rank_j in range(rank_i + 1, len(order)):
            j = int(order[rank_j])
            if merged_to[j] != j:
                continue
            diff = pal[i] - pal[j]
            dist = np.sqrt(np.sum(diff ** 2))
            if dist < min_distance:
                merged_to[j] = i

    remap = {}
    new_pal = []
    new_counts_list = []
    new_extra = []
    for i in range(n):
        root = merged_to[i]
        while merged_to[root] != root:
            root = merged_to[root]
        if root not in remap:
            new_idx = len(new_pal)
            remap[root] = new_idx
            new_pal.append(pal[root])
            new_counts_list.append(0)
            new_extra.append(extra[root] if root < len(extra) else ("", ""))
        remap[i] = remap[root]
        new_counts_list[remap[root]] += int(counts[i])

    idx_map = np.array([remap[i] for i in range(n)], dtype=np.uint16)
    new_grid = idx_map[grid]

    new_palette = np.array(new_pal, dtype=np.uint8)
    new_counts = np.array(new_counts_list, dtype=np.int64)

    new_bead = BeadGrid(
        grid=new_grid,
        palette=new_palette,
        counts=new_counts,
        width=bead.width,
        height=bead.height,
        extra=new_extra,
    )
    return new_bead, new_palette


def strengthen_outline(
    bead: BeadGrid,
    palette: np.ndarray,
    edge_threshold: float = 80,
    edge_color: tuple[int, int, int] = (0, 0, 0),
) -> BeadGrid:
    """
    自动识别主体边缘，将边缘像素替换为统一描边色（默认黑色）。

    算法：扫描每个像素，计算与上下左右四邻域的 RGB 欧式距离，
    若最大距离 > 阈值则判定为边缘。白色背景与有色区域的交界
    一定会被检测到，形成清晰轮廓。

    跳过已经是黑色的像素（避免重复处理）和纯白背景像素。
    """
    grid = bead.grid.copy()
    h, w = grid.shape
    pal = palette.astype(np.float64)
    edge_rgb = np.array(edge_color, dtype=np.float64)

    black_idx = None
    for i in range(len(pal)):
        if pal[i][0] + pal[i][1] + pal[i][2] < 60:
            black_idx = i
            break

    if black_idx is None:
        black_idx = len(pal)
        pal = np.vstack([pal, edge_rgb.reshape(1, 3)])
        new_counts = np.append(bead.counts, 0)
        new_extra = list(bead.extra or []) + [("C7", "黑色")]
    else:
        new_counts = bead.counts.copy()
        new_extra = list(bead.extra or [])

    edge_mask = np.zeros((h, w), dtype=bool)

    for r in range(h):
        for c in range(w):
            cur = pal[grid[r, c]]
            if cur[0] + cur[1] + cur[2] < 60:
                continue
            if cur[0] >= 240 and cur[1] >= 240 and cur[2] >= 240:
                continue

            max_dist = 0
            for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                nr, nc = r + dr, c + dc
                if 0 <= nr < h and 0 <= nc < w:
                    nb = pal[grid[nr, nc]]
                    diff = cur - nb
                    dist = np.sqrt(np.sum(diff ** 2))
                    if dist > max_dist:
                        max_dist = dist

            if max_dist > edge_threshold:
                edge_mask[r, c] = True

    edge_pixels = int(np.sum(edge_mask))
    if edge_pixels > 0:
        old_idx_at_edges = grid[edge_mask]
        for oi in np.unique(old_idx_at_edges):
            cnt = int(np.sum(old_idx_at_edges == oi))
            new_counts[oi] -= cnt
        new_counts[black_idx] += edge_pixels
        grid[edge_mask] = black_idx

    return BeadGrid(
        grid=grid,
        palette=np.clip(pal, 0, 255).astype(np.uint8),
        counts=np.array(new_counts, dtype=np.int64),
        width=w,
        height=h,
        extra=new_extra,
    )


# ===================================================================
# 辅助函数
# ===================================================================

def _merge_duplicate_bead_colors(
    bead: BeadGrid,
    snapped_rgb: np.ndarray,
    codes: list[str],
    names: list[str],
) -> tuple[BeadGrid, np.ndarray]:
    """
    当多个 K-means 聚类中心吸附到同一拼豆色号时，
    合并它们的网格索引和数量统计。

    使用原始 K-means 颜色的加权平均值作为显示色（保证图纸清晰），
    同时返回 MARD 标准色 RGB 供材料清单使用。

    返回:
        merged_bead: 合并后的 BeadGrid（palette 为加权平均显示色）
        mard_palette: (N, 3) uint8 MARD 标准色 RGB
    """
    original_palette = bead.palette.astype(np.float64)

    seen: dict[str, int] = {}
    old_to_new: dict[int, int] = {}
    display_accum: list[np.ndarray] = []   # 加权求和用
    mard_colors: list[np.ndarray] = []
    new_counts: list[int] = []
    new_extra: list[tuple[str, str]] = []

    for old_idx, code in enumerate(codes):
        cnt = int(bead.counts[old_idx])
        if code in seen:
            new_idx = seen[code]
            new_counts[new_idx] += cnt
            display_accum[new_idx] += original_palette[old_idx] * cnt
        else:
            new_idx = len(display_accum)
            seen[code] = new_idx
            display_accum.append(original_palette[old_idx] * cnt)
            mard_colors.append(snapped_rgb[old_idx])
            new_counts.append(cnt)
            new_extra.append((code, names[old_idx]))
        old_to_new[old_idx] = new_idx

    display_palette = np.array([
        (acc / max(1, cnt)).clip(0, 255)
        for acc, cnt in zip(display_accum, new_counts)
    ], dtype=np.uint8)

    remap = np.array([old_to_new[i] for i in range(len(codes))], dtype=np.uint16)
    merged_grid = remap[bead.grid]

    merged_bead = BeadGrid(
        grid=merged_grid,
        palette=display_palette,
        counts=np.array(new_counts, dtype=np.int64),
        width=bead.width,
        height=bead.height,
        extra=new_extra,
    )
    mard_palette = np.array(mard_colors, dtype=np.uint8)

    return merged_bead, mard_palette


_NEAR_BLACK_THRESHOLD = 60
_NEAR_WHITE_THRESHOLD = 720


def _sanitize_rgb(r: int, g: int, b: int) -> tuple[int, int, int]:
    """RGB 总和 < 60 强制纯黑，> 720 强制纯白，消除炭黑/深灰/亮白混杂。"""
    total = r + g + b
    if total < _NEAR_BLACK_THRESHOLD:
        return (0, 0, 0)
    if total > _NEAR_WHITE_THRESHOLD:
        return (255, 255, 255)
    return (r, g, b)


def _build_color_info_list(
    display_palette: np.ndarray,
    counts: np.ndarray,
    bead_codes: list[str] | None = None,
    bead_names: list[str] | None = None,
    mard_palette: np.ndarray | None = None,
) -> list[ColorInfo]:
    """numpy 调色板 + 计数 → ColorInfo 列表（编号从 1 开始），含颜色校验。"""
    n = len(display_palette)
    if bead_codes is None:
        bead_codes = [""] * n
    if bead_names is None:
        bead_names = [""] * n
    if mard_palette is None:
        mard_palette = display_palette

    result: list[ColorInfo] = []
    for i, (dp, mp, cnt, code, name) in enumerate(
        zip(display_palette, mard_palette, counts, bead_codes, bead_names)
    ):
        rgb = _sanitize_rgb(int(dp[0]), int(dp[1]), int(dp[2]))
        bead_rgb = _sanitize_rgb(int(mp[0]), int(mp[1]), int(mp[2]))
        result.append(ColorInfo(
            index=i + 1,
            rgb=rgb,
            hex_code=f"#{rgb[0]:02X}{rgb[1]:02X}{rgb[2]:02X}",
            count=int(cnt),
            bead_code=code,
            bead_name=name,
            bead_rgb=bead_rgb,
        ))
    return result


# ===================================================================
# 网格图纸渲染
# ===================================================================

def render_grid(
    matrix: list[list[int]],
    colors: list[ColorInfo],
    width: int,
    height: int,
    cell_size: int,
    show_numbers: bool = False,
    border_color: tuple[int, int, int] = (0, 0, 0),
    border_width: int = 1,
) -> Image.Image:
    """
    两层绘制拼豆网格图纸。

    第一层：只填充像素色块（无任何边框），保证颜色纯净不被污染。
    第二层：统一绘制所有网格线（固定颜色），覆盖在色块之上。
    两层完全独立，描边 100% 统一。
    """
    BOLD_EVERY = 10
    bw = border_width
    bold_w = bw + 1

    img_w = width * cell_size + bw
    img_h = height * cell_size + bw
    img = Image.new("RGB", (img_w, img_h), (255, 255, 255))
    draw = ImageDraw.Draw(img)

    # ── 第一层：纯色块（无边框） ──
    for r in range(height):
        for c in range(width):
            pixel_color = colors[matrix[r][c]].rgb
            x0 = c * cell_size + bw
            y0 = r * cell_size + bw
            x1 = (c + 1) * cell_size - 1
            y1 = (r + 1) * cell_size - 1
            draw.rectangle([x0, y0, x1, y1], fill=pixel_color)

    # ── 第二层：网格线（统一颜色，覆盖在色块之上） ──
    for c in range(width + 1):
        x = c * cell_size
        w = bold_w if c % BOLD_EVERY == 0 else bw
        draw.line([(x, 0), (x, img_h - 1)], fill=border_color, width=w)
    for r in range(height + 1):
        y = r * cell_size
        w = bold_w if r % BOLD_EVERY == 0 else bw
        draw.line([(0, y), (img_w - 1, y)], fill=border_color, width=w)

    # ── 第三层：编号（可选） ──
    if show_numbers and cell_size >= 16:
        _draw_cell_numbers(draw, matrix, colors, width, height, cell_size)

    # ── 校验：检测描边颜色是否统一 ──
    _verify_border_colors(img, width, height, cell_size, border_color)

    return img


def _verify_border_colors(
    img: Image.Image,
    width: int,
    height: int,
    cell_size: int,
    expected_color: tuple[int, int, int],
) -> None:
    """
    扫描网格线位置的实际像素，校验描边颜色是否统一。
    发现非预期颜色时打印警告并输出颜色分布。
    """
    import logging
    logger = logging.getLogger("render_verify")

    pixels = img.load()
    border_colors: dict[tuple[int, int, int], int] = {}

    for c in range(width + 1):
        x = c * cell_size
        if x >= img.width:
            continue
        for y in range(0, img.height, max(1, cell_size // 2)):
            color = pixels[x, y][:3] if len(pixels[x, y]) > 3 else pixels[x, y]
            border_colors[color] = border_colors.get(color, 0) + 1

    for r in range(height + 1):
        y = r * cell_size
        if y >= img.height:
            continue
        for x in range(0, img.width, max(1, cell_size // 2)):
            color = pixels[x, y][:3] if len(pixels[x, y]) > 3 else pixels[x, y]
            border_colors[color] = border_colors.get(color, 0) + 1

    unexpected = {c: n for c, n in border_colors.items() if c != expected_color}

    if unexpected:
        total = sum(border_colors.values())
        expected_count = border_colors.get(expected_color, 0)
        logger.warning(
            "描边校验: 发现 %d 种非预期颜色 (预期 %s 占 %.1f%%)",
            len(unexpected), expected_color, expected_count / total * 100,
        )
        for color, count in sorted(unexpected.items(), key=lambda x: -x[1])[:5]:
            logger.warning(
                "  异常颜色 RGB%s: %d 像素 (%.1f%%)",
                color, count, count / total * 100,
            )
    else:
        logger.info("描边校验通过: 所有网格线颜色统一为 %s", expected_color)


def _draw_cell_numbers(
    draw: ImageDraw.ImageDraw,
    matrix: list[list[int]],
    colors: list[ColorInfo],
    width: int,
    height: int,
    cell_size: int,
    offset_x: int = 0,
    offset_y: int = 0,
) -> None:
    """在格子中央绘制颜色编号。"""
    try:
        font = ImageFont.truetype("arial.ttf", max(8, cell_size // 3))
    except OSError:
        font = ImageFont.load_default()

    for r in range(height):
        for c in range(width):
            info = colors[matrix[r][c]]
            brightness = 0.299 * info.rgb[0] + 0.587 * info.rgb[1] + 0.114 * info.rgb[2]
            text_color = (255, 255, 255) if brightness < 128 else (0, 0, 0)
            cx = offset_x + c * cell_size + cell_size // 2
            cy = offset_y + r * cell_size + cell_size // 2
            draw.text((cx, cy), str(info.index),
                      fill=text_color, font=font, anchor="mm")


# ===================================================================
# 商品级图纸渲染（带标题、坐标、材料清单）
# ===================================================================

def _load_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for name in ("msyh.ttc", "msyhbd.ttc", "simhei.ttf", "arial.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def render_blueprint(
    matrix: list[list[int]],
    colors: list[ColorInfo],
    width: int,
    height: int,
    cell_size: int,
    show_numbers: bool = False,
    border_color: tuple[int, int, int] = (0, 0, 0),
    border_width: int = 1,
) -> Image.Image:
    """
    商品级拼豆图纸：网格 + 标题栏 + 行列坐标 + 材料清单图例。

    可直接打印或售卖，用户拿到图纸即可照着拼。
    """
    # ── 字体 ──
    font_title = _load_font(max(18, cell_size))
    font_sub   = _load_font(max(13, cell_size * 3 // 4))
    font_axis  = _load_font(max(10, cell_size * 2 // 3))
    font_legend = _load_font(max(12, cell_size * 3 // 5))
    font_legend_sm = _load_font(max(10, cell_size // 2))

    # ── 布局常量 ──
    TITLE_H     = max(60, cell_size * 4)
    AXIS_LEFT   = max(36, cell_size * 3)
    AXIS_TOP    = max(24, cell_size * 2)
    LEGEND_W    = max(220, cell_size * 14)
    LEGEND_PAD  = 16
    BOTTOM_PAD  = max(16, cell_size)
    AXIS_EVERY  = 5 if cell_size >= 12 else 10

    grid_px_w = width * cell_size + border_width
    grid_px_h = height * cell_size + border_width

    total_w = AXIS_LEFT + grid_px_w + LEGEND_PAD + LEGEND_W + LEGEND_PAD
    total_h = TITLE_H + AXIS_TOP + grid_px_h + BOTTOM_PAD

    img = Image.new("RGB", (total_w, total_h), (255, 255, 255))
    draw = ImageDraw.Draw(img)

    # ── 1. 标题栏 ──
    non_bg = [c for c in colors if not (c.rgb[0] >= 240 and c.rgb[1] >= 240 and c.rgb[2] >= 240)]
    total_beads = sum(c.count for c in non_bg)
    title_text = f"拼豆图纸 · {width}×{height}"
    sub_text = f"颜色 {len(non_bg)} 种 · 拼豆总计 {total_beads:,} 颗"

    draw.text((total_w // 2, TITLE_H // 2 - 12), title_text,
              fill=(30, 30, 30), font=font_title, anchor="mm")
    draw.text((total_w // 2, TITLE_H // 2 + 16), sub_text,
              fill=(100, 100, 100), font=font_sub, anchor="mm")

    draw.line([(AXIS_LEFT, TITLE_H - 1), (AXIS_LEFT + grid_px_w, TITLE_H - 1)],
              fill=(200, 200, 200), width=1)

    # ── 2. 渲染网格（复用现有两层绘制） ──
    gx = AXIS_LEFT
    gy = TITLE_H + AXIS_TOP

    bw = border_width
    bold_w = bw + 1
    BOLD_EVERY = 10

    for r in range(height):
        for c in range(width):
            pixel_color = colors[matrix[r][c]].rgb
            x0 = gx + c * cell_size + bw
            y0 = gy + r * cell_size + bw
            x1 = gx + (c + 1) * cell_size - 1
            y1 = gy + (r + 1) * cell_size - 1
            draw.rectangle([x0, y0, x1, y1], fill=pixel_color)

    for c in range(width + 1):
        x = gx + c * cell_size
        w = bold_w if c % BOLD_EVERY == 0 else bw
        draw.line([(x, gy), (x, gy + grid_px_h - 1)], fill=border_color, width=w)
    for r in range(height + 1):
        y = gy + r * cell_size
        w = bold_w if r % BOLD_EVERY == 0 else bw
        draw.line([(gx, y), (gx + grid_px_w - 1, y)], fill=border_color, width=w)

    if show_numbers and cell_size >= 16:
        _draw_cell_numbers(draw, matrix, colors, width, height, cell_size, gx, gy)

    # ── 3. 列坐标（顶部） ──
    for c in range(0, width + 1, AXIS_EVERY):
        x = gx + c * cell_size
        label = str(c) if c > 0 else ""
        if label:
            draw.text((x, gy - 4), label,
                      fill=(80, 80, 80), font=font_axis, anchor="mb")

    # ── 4. 行坐标（左侧） ──
    for r in range(0, height + 1, AXIS_EVERY):
        y = gy + r * cell_size
        label = str(r) if r > 0 else ""
        if label:
            draw.text((gx - 6, y), label,
                      fill=(80, 80, 80), font=font_axis, anchor="rm")

    # ── 5. 材料清单图例（右侧面板） ──
    lx = gx + grid_px_w + LEGEND_PAD
    ly = TITLE_H + AXIS_TOP

    draw.text((lx, ly), "所需材料",
              fill=(30, 30, 30), font=font_sub, anchor="la")
    ly += max(28, cell_size * 2)
    draw.line([(lx, ly), (lx + LEGEND_W - LEGEND_PAD * 2, ly)],
              fill=(200, 200, 200), width=1)
    ly += 8

    row_h = max(32, cell_size * 2)
    swatch_r = max(8, cell_size // 2)

    for ci in non_bg:
        if ly + row_h > total_h - BOTTOM_PAD:
            draw.text((lx, ly + 4), "...",
                      fill=(120, 120, 120), font=font_legend, anchor="la")
            break

        sx = lx + swatch_r + 2
        sy = ly + row_h // 2

        draw.ellipse(
            [sx - swatch_r, sy - swatch_r, sx + swatch_r, sy + swatch_r],
            fill=ci.rgb, outline=(180, 180, 180), width=1,
        )

        tx = sx + swatch_r + 8
        code_line = f"{ci.bead_code} {ci.bead_name}"
        draw.text((tx, sy - 2), code_line,
                  fill=(40, 40, 40), font=font_legend, anchor="lm")

        count_text = f"{ci.count:,} 颗"
        draw.text((lx + LEGEND_W - LEGEND_PAD * 2, sy - 2), count_text,
                  fill=(79, 70, 229), font=font_legend, anchor="rm")

        ly += row_h

    return img


def render_numbered_sheet(
    matrix: list[list[int]],
    colors: list[ColorInfo],
    width: int,
    height: int,
    border_color: tuple[int, int, int] = (0, 0, 0),
) -> Image.Image:
    """
    编号版图纸：每个格子显示颜色编号，白色背景 + 黑色文字/边框。

    格子大小固定 24px，保证编号清晰可读。用于对照主图进行拼装。
    """
    CELL = 24
    BOLD_EVERY = 10
    MARGIN_L = 36
    MARGIN_T = 48

    font_num = _load_font(11)
    font_axis = _load_font(10)
    font_title = _load_font(16)

    grid_w = width * CELL + 1
    grid_h = height * CELL + 1
    total_w = MARGIN_L + grid_w + 8
    total_h = MARGIN_T + grid_h + 8

    img = Image.new("RGB", (total_w, total_h), (255, 255, 255))
    draw = ImageDraw.Draw(img)

    draw.text((total_w // 2, 16), f"编号图纸 · {width}×{height}",
              fill=(30, 30, 30), font=font_title, anchor="mm")

    gx, gy = MARGIN_L, MARGIN_T

    for r in range(height):
        for c in range(width):
            info = colors[matrix[r][c]]
            x0 = gx + c * CELL
            y0 = gy + r * CELL
            bg = (245, 245, 245) if (r + c) % 2 == 0 else (255, 255, 255)
            draw.rectangle([x0 + 1, y0 + 1, x0 + CELL - 1, y0 + CELL - 1], fill=bg)
            draw.text((x0 + CELL // 2, y0 + CELL // 2), str(info.index),
                      fill=(30, 30, 30), font=font_num, anchor="mm")

    for c in range(width + 1):
        x = gx + c * CELL
        w = 2 if c % BOLD_EVERY == 0 else 1
        draw.line([(x, gy), (x, gy + grid_h - 1)], fill=border_color, width=w)
    for r in range(height + 1):
        y = gy + r * CELL
        w = 2 if r % BOLD_EVERY == 0 else 1
        draw.line([(gx, y), (gx + grid_w - 1, y)], fill=border_color, width=w)

    AXIS_EVERY = 5
    for c in range(0, width + 1, AXIS_EVERY):
        if c > 0:
            draw.text((gx + c * CELL, gy - 3), str(c),
                      fill=(80, 80, 80), font=font_axis, anchor="mb")
    for r in range(0, height + 1, AXIS_EVERY):
        if r > 0:
            draw.text((gx - 4, gy + r * CELL), str(r),
                      fill=(80, 80, 80), font=font_axis, anchor="rm")

    return img


def render_legend_sheet(
    colors: list[ColorInfo],
    grid_width: int,
    grid_height: int,
    pack_size: int = 50,
) -> Image.Image:
    """
    独立材料采购清单：编号 | 色块 | 色号 | 名称 | 用量 | 建议采购。

    A4 竖版友好，可单独打印。包含推荐购买量（向上取整到整包）。
    """
    non_bg = [c for c in colors if not (c.rgb[0] >= 240 and c.rgb[1] >= 240 and c.rgb[2] >= 240)]
    total_beads = sum(c.count for c in non_bg)
    total_buy = sum(((c.count + pack_size - 1) // pack_size) * pack_size for c in non_bg)
    total_packs = total_buy // pack_size

    font_title = _load_font(20)
    font_header = _load_font(13)
    font_body = _load_font(12)

    W = 720
    ROW_H = 36
    HEADER_H = 44
    TITLE_H = 80
    PAD = 24

    total_h = TITLE_H + HEADER_H + len(non_bg) * ROW_H + 100

    img = Image.new("RGB", (W, total_h), (255, 255, 255))
    draw = ImageDraw.Draw(img)

    draw.text((W // 2, 20), f"拼豆材料采购清单 · {grid_width}×{grid_height}",
              fill=(30, 30, 30), font=font_title, anchor="mt")
    draw.text((W // 2, 50),
              f"{len(non_bg)} 种颜色 · 用量 {total_beads:,} 颗 · 建议采购 {total_buy:,} 颗 ({total_packs}包×{pack_size}颗)",
              fill=(100, 100, 100), font=font_body, anchor="mt")

    y = TITLE_H
    cols = [PAD, 60, 100, 190, 290, 440, 580]
    headers = ["编号", "颜色", "色号", "名称", "实际用量", "建议采购", "包数"]

    draw.rectangle([PAD, y, W - PAD, y + HEADER_H], fill=(245, 245, 250))
    for i, h in enumerate(headers):
        draw.text((cols[i] + 4, y + HEADER_H // 2), h,
                  fill=(50, 50, 50), font=font_header, anchor="lm")
    y += HEADER_H

    draw.line([(PAD, y), (W - PAD, y)], fill=(200, 200, 200), width=2)

    for ci in non_bg:
        buy = ((ci.count + pack_size - 1) // pack_size) * pack_size
        packs = buy // pack_size

        row_bg = (252, 252, 255) if ci.index % 2 == 0 else (255, 255, 255)
        draw.rectangle([PAD, y, W - PAD, y + ROW_H], fill=row_bg)

        draw.text((cols[0] + 4, y + ROW_H // 2), str(ci.index),
                  fill=(30, 30, 30), font=font_body, anchor="lm")

        sr = 10
        sx = cols[1] + 4 + sr
        sy = y + ROW_H // 2
        draw.ellipse([sx - sr, sy - sr, sx + sr, sy + sr],
                     fill=ci.rgb, outline=(180, 180, 180), width=1)

        draw.text((cols[2] + 4, y + ROW_H // 2), ci.bead_code,
                  fill=(30, 30, 30), font=font_body, anchor="lm")

        draw.text((cols[3] + 4, y + ROW_H // 2), ci.bead_name,
                  fill=(30, 30, 30), font=font_body, anchor="lm")

        draw.text((cols[4] + 4, y + ROW_H // 2), f"{ci.count:,}",
                  fill=(80, 80, 80), font=font_body, anchor="lm")

        draw.text((cols[5] + 4, y + ROW_H // 2), f"{buy:,}",
                  fill=(79, 70, 229), font=font_body, anchor="lm")

        draw.text((cols[6] + 4, y + ROW_H // 2), f"{packs} 包",
                  fill=(79, 70, 229), font=font_body, anchor="lm")

        y += ROW_H
        draw.line([(PAD, y), (W - PAD, y)], fill=(230, 230, 230), width=1)

    y += 12
    draw.rectangle([PAD, y, W - PAD, y + ROW_H + 8], fill=(240, 240, 250))
    draw.text((cols[3] + 4, y + (ROW_H + 8) // 2), "合计",
              fill=(30, 30, 30), font=font_header, anchor="lm")
    draw.text((cols[4] + 4, y + (ROW_H + 8) // 2), f"{total_beads:,}",
              fill=(30, 30, 30), font=font_header, anchor="lm")
    draw.text((cols[5] + 4, y + (ROW_H + 8) // 2), f"{total_buy:,}",
              fill=(79, 70, 229), font=font_header, anchor="lm")
    draw.text((cols[6] + 4, y + (ROW_H + 8) // 2), f"{total_packs} 包",
              fill=(79, 70, 229), font=font_header, anchor="lm")

    y += ROW_H + 20
    draw.text((W // 2, y), f"每包 {pack_size} 颗 · 建议购买时多备 1-2 包以防损耗",
              fill=(150, 150, 150), font=font_body, anchor="mt")

    return img


# ===================================================================
# 商品展示图 —— 模拟拼豆成品实物
# ===================================================================

def _bead_circle(
    draw: ImageDraw.ImageDraw,
    cx: float, cy: float, r: float,
    base_rgb: tuple[int, int, int],
):
    """绘制单颗拼豆：实心圆 + 中孔 + 高光，模拟塑料质感。"""
    br, bg, bb = base_rgb

    h, s, v = colorsys.rgb_to_hsv(br / 255, bg / 255, bb / 255)
    dark_v = max(0, v * 0.70)
    dark = tuple(int(c * 255) for c in colorsys.hsv_to_rgb(h, min(1, s * 1.1), dark_v))

    draw.ellipse(
        [cx - r, cy - r, cx + r, cy + r],
        fill=base_rgb, outline=dark, width=1,
    )

    hole_r = r * 0.18
    hole_color = (
        max(0, br - 50),
        max(0, bg - 50),
        max(0, bb - 50),
    )
    draw.ellipse(
        [cx - hole_r, cy - hole_r, cx + hole_r, cy + hole_r],
        fill=hole_color,
    )

    hl_r = r * 0.22
    hl_cx = cx - r * 0.28
    hl_cy = cy - r * 0.28
    hl_color = (
        min(255, br + 100),
        min(255, bg + 100),
        min(255, bb + 100),
        120,
    )
    draw.ellipse(
        [hl_cx - hl_r, hl_cy - hl_r, hl_cx + hl_r, hl_cy + hl_r],
        fill=hl_color,
    )


def render_showcase(
    matrix: list[list[int]],
    colors: list[ColorInfo],
    grid_w: int,
    grid_h: int,
) -> Image.Image:
    """
    生成电商级商品展示图：圆形拼豆实物模拟 + 投影 + 木质底纹。

    每颗拼豆渲染为带高光和中孔的圆形，整体带柔和投影，
    背景模拟木桌质感，营造"成品实拍"既视感。
    """

    BEAD_D = 20
    BEAD_R = BEAD_D / 2
    GAP = 1
    CELL = BEAD_D + GAP

    piece_w = grid_w * CELL + GAP
    piece_h = grid_h * CELL + GAP

    MARGIN = 60
    SHADOW_OFFSET = 8
    SHADOW_BLUR = 12
    canvas_w = int(piece_w + MARGIN * 2 + SHADOW_OFFSET + SHADOW_BLUR)
    canvas_h = int(piece_h + MARGIN * 2 + SHADOW_OFFSET + SHADOW_BLUR)

    bg = Image.new("RGBA", (canvas_w, canvas_h), (0, 0, 0, 0))
    _draw_wood_bg(bg, canvas_w, canvas_h)

    shadow_layer = Image.new("RGBA", (canvas_w, canvas_h), (0, 0, 0, 0))
    sd = ImageDraw.Draw(shadow_layer)
    sx0 = MARGIN + SHADOW_OFFSET
    sy0 = MARGIN + SHADOW_OFFSET
    sd.rounded_rectangle(
        [sx0, sy0, sx0 + piece_w, sy0 + piece_h],
        radius=8, fill=(0, 0, 0, 70),
    )
    shadow_layer = shadow_layer.filter(ImageFilter.GaussianBlur(SHADOW_BLUR))
    bg = Image.alpha_composite(bg, shadow_layer)

    board = Image.new("RGBA", (canvas_w, canvas_h), (0, 0, 0, 0))
    bd = ImageDraw.Draw(board)
    bx0 = MARGIN
    by0 = MARGIN
    bd.rounded_rectangle(
        [bx0, by0, bx0 + piece_w, by0 + piece_h],
        radius=6, fill=(250, 250, 248, 255),
    )

    color_map: dict[int, tuple[int, int, int]] = {}
    for c in colors:
        color_map[c.index] = c.bead_rgb if c.bead_rgb != (0, 0, 0) or c.rgb == (0, 0, 0) else c.rgb

    for row_i, row in enumerate(matrix):
        for col_i, cidx in enumerate(row):
            ci = colors[cidx] if cidx < len(colors) else None
            if ci is None:
                continue
            rgb = color_map.get(ci.index, ci.rgb)
            if rgb[0] >= 240 and rgb[1] >= 240 and rgb[2] >= 240:
                continue

            cx = bx0 + GAP + col_i * CELL + BEAD_R
            cy = by0 + GAP + row_i * CELL + BEAD_R
            _bead_circle(bd, cx, cy, BEAD_R - 0.5, rgb)

    bg = Image.alpha_composite(bg, board)

    final = Image.new("RGB", (canvas_w, canvas_h), (255, 255, 255))
    final.paste(bg, mask=bg.split()[3])

    font = _load_font(11)
    fd = ImageDraw.Draw(final)
    fd.text(
        (canvas_w // 2, canvas_h - 16),
        f"拼豆成品效果 · {grid_w}×{grid_h} · 手工拼豆",
        fill=(170, 160, 150), font=font, anchor="mb",
    )

    return final


def _draw_wood_bg(img: Image.Image, w: int, h: int):
    """在 RGBA 图上绘制简约木纹底色。"""
    draw = ImageDraw.Draw(img)
    base_r, base_g, base_b = 235, 225, 210
    draw.rectangle([0, 0, w, h], fill=(base_r, base_g, base_b, 255))

    import random
    rng = random.Random(42)
    for y in range(0, h, 4):
        drift = rng.randint(-3, 3)
        stripe = (
            max(0, min(255, base_r + drift)),
            max(0, min(255, base_g + drift - 1)),
            max(0, min(255, base_b + drift - 2)),
            255,
        )
        draw.line([(0, y), (w, y)], fill=stripe, width=1)

    for _ in range(8):
        ky = rng.randint(0, h)
        shade = rng.randint(-8, -3)
        knot = (
            max(0, base_r + shade),
            max(0, base_g + shade),
            max(0, base_b + shade),
            40,
        )
        draw.line([(0, ky), (w, ky)], fill=knot, width=2)
