"""
自动抠图独立入口 —— 供 API 层直接调用（字节进、字节出）。

底层能力已整合到 processor.remove_bg()，本模块提供面向 HTTP 接口的
字节级封装，不依赖 processor 中的其他数据结构。
"""

from __future__ import annotations

import io

from PIL import Image


def remove_background(image_bytes: bytes, *, model: str = "u2net") -> bytes:
    """
    去除图片背景，返回透明背景 RGBA PNG 字节。

    仅在 /api/remove-bg 预览接口中使用。生成拼豆图的完整流程
    由 processor.process_image_to_beads() 内部调用 processor.remove_bg()。
    """
    from rembg import remove, new_session

    session = new_session(model)
    return remove(image_bytes, session=session)


def rgba_to_rgb(
    image_bytes: bytes,
    bg_color: tuple[int, int, int] = (255, 255, 255),
) -> bytes:
    """将 RGBA PNG 合成到纯色背景，返回 RGB PNG 字节。"""
    img = Image.open(io.BytesIO(image_bytes))
    if img.mode != "RGBA":
        buf = io.BytesIO()
        img.convert("RGB").save(buf, format="PNG")
        return buf.getvalue()

    background = Image.new("RGB", img.size, bg_color)
    background.paste(img, mask=img.split()[3])
    buf = io.BytesIO()
    background.save(buf, format="PNG")
    return buf.getvalue()
