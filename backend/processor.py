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
from PIL import Image, ImageDraw, ImageFont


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
    """完整处理结果：网格数据 + 渲染图纸。"""
    grid_image: Image.Image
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

    策略：按目标宽高比裁出原图中最大的居中区域，再 LANCZOS 缩放。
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

    return img.resize((tw, th), Image.LANCZOS)


# ===================================================================
# Step 4 — K-means 颜色量化
# ===================================================================

def quantize_colors(
    img: Image.Image,
    n_colors: int,
) -> tuple[np.ndarray, np.ndarray]:
    """
    K-means 颜色量化。

    参数:
        img:      RGB 图片
        n_colors: 目标颜色数

    返回:
        labels:  (H*W,)      int32   每个像素的簇标签
        centers: (n_colors,3) uint8   聚类中心 RGB
    """
    from sklearn.cluster import KMeans

    pixels = np.asarray(img.convert("RGB"), dtype=np.float64).reshape(-1, 3)
    n_colors = min(n_colors, len(pixels))

    kmeans = KMeans(n_clusters=n_colors, n_init=10, max_iter=300, random_state=42)
    labels = kmeans.fit_predict(pixels)
    centers = np.clip(kmeans.cluster_centers_, 0, 255).astype(np.uint8)
    return labels, centers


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

    # Step 3: 居中裁剪 + 缩放
    img = center_crop_resize(img, target_w, target_h)

    # Step 4: 颜色量化
    labels, centers = quantize_colors(img, colors)

    # Step 5: 构建拼豆网格
    bead = build_bead_grid(labels, centers, target_w, target_h)

    # Step 5.5: 吸附到真实拼豆色号，合并重复色号
    from bead_palette import snap_to_bead_colors
    snapped_rgb, bead_codes, bead_names = snap_to_bead_colors(bead.palette)
    bead, mard_palette = _merge_duplicate_bead_colors(
        bead, snapped_rgb, bead_codes, bead_names,
    )

    # 组装输出（display_palette=加权平均色用于渲染，mard_palette=标准色用于材料清单）
    color_list = _build_color_info_list(
        bead.palette, bead.counts,
        [c[0] for c in bead.extra],
        [c[1] for c in bead.extra],
        mard_palette,
    )
    matrix = bead.grid.tolist()
    grid_image = render_grid(matrix, color_list, target_w, target_h, cell_size, show_numbers)

    return ProcessResult(
        grid_image=grid_image,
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


def _build_color_info_list(
    display_palette: np.ndarray,
    counts: np.ndarray,
    bead_codes: list[str] | None = None,
    bead_names: list[str] | None = None,
    mard_palette: np.ndarray | None = None,
) -> list[ColorInfo]:
    """numpy 调色板 + 计数 → ColorInfo 列表（编号从 1 开始）。"""
    n = len(display_palette)
    if bead_codes is None:
        bead_codes = [""] * n
    if bead_names is None:
        bead_names = [""] * n
    if mard_palette is None:
        mard_palette = display_palette

    return [
        ColorInfo(
            index=i + 1,
            rgb=(int(dp[0]), int(dp[1]), int(dp[2])),
            hex_code=f"#{dp[0]:02X}{dp[1]:02X}{dp[2]:02X}",
            count=int(cnt),
            bead_code=code,
            bead_name=name,
            bead_rgb=(int(mp[0]), int(mp[1]), int(mp[2])),
        )
        for i, (dp, mp, cnt, code, name) in enumerate(
            zip(display_palette, mard_palette, counts, bead_codes, bead_names)
        )
    ]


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
) -> Image.Image:
    """
    渲染拼豆网格图纸。

    默认纯色块模式（像素风），可选叠加编号。
    网格线：细灰线 + 每 10 格加粗，方便计数。
    """
    BOLD_EVERY = 10

    img_w = width * cell_size + 1
    img_h = height * cell_size + 1
    img = Image.new("RGB", (img_w, img_h), (255, 255, 255))
    draw = ImageDraw.Draw(img)

    # 填充色块
    for r in range(height):
        for c in range(width):
            rgb = colors[matrix[r][c]].rgb
            x0 = c * cell_size + 1
            y0 = r * cell_size + 1
            draw.rectangle([x0, y0, x0 + cell_size - 2, y0 + cell_size - 2], fill=rgb)

    # 网格线
    if cell_size >= 6:
        thin_color = (210, 210, 210)
        bold_color = (120, 120, 120)
        for c in range(width + 1):
            x = c * cell_size
            if c % BOLD_EVERY == 0:
                draw.line([(x, 0), (x, img_h)], fill=bold_color, width=1)
            else:
                draw.line([(x, 0), (x, img_h)], fill=thin_color, width=1)
        for r in range(height + 1):
            y = r * cell_size
            if r % BOLD_EVERY == 0:
                draw.line([(0, y), (img_w, y)], fill=bold_color, width=1)
            else:
                draw.line([(0, y), (img_w, y)], fill=thin_color, width=1)

    # 编号（仅在开启且格子够大时绘制）
    if show_numbers and cell_size >= 16:
        _draw_cell_numbers(draw, matrix, colors, width, height, cell_size)

    return img


def _draw_cell_numbers(
    draw: ImageDraw.ImageDraw,
    matrix: list[list[int]],
    colors: list[ColorInfo],
    width: int,
    height: int,
    cell_size: int,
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
            cx = c * cell_size + cell_size // 2
            cy = r * cell_size + cell_size // 2
            draw.text((cx, cy), str(info.index),
                      fill=text_color, font=font, anchor="mm")
