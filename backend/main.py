"""拼豆图自动生成平台 - FastAPI 后端"""

import io
import logging
import traceback
import uuid
from pathlib import Path

from fastapi import FastAPI, File, Form, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles

from background_remover import remove_background
from processor import ProcessResult, process_image

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(title="拼豆图自动生成平台", version="2.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

FRONTEND_DIR = Path(__file__).resolve().parent.parent / "frontend"
TASKS: dict[str, ProcessResult] = {}

MAX_FILE_SIZE = 10 * 1024 * 1024


def _validate_upload(contents: bytes) -> JSONResponse | None:
    if len(contents) > MAX_FILE_SIZE:
        return JSONResponse(status_code=400, content={"error": "文件大小不能超过 10MB"})
    return None


@app.post("/api/remove-bg")
async def remove_bg_endpoint(file: UploadFile = File(...)):
    """单独抠图预览：返回透明背景 PNG。"""
    contents = await file.read()
    if err := _validate_upload(contents):
        return err

    try:
        result_bytes = remove_background(contents)
    except Exception as e:
        logger.error("抠图失败:\n%s", traceback.format_exc())
        return JSONResponse(status_code=500, content={"error": f"抠图失败：{e}"})

    return StreamingResponse(
        io.BytesIO(result_bytes),
        media_type="image/png",
        headers={"Content-Disposition": "inline; filename=removed_bg.png"},
    )


@app.post("/api/generate")
async def generate(
    file: UploadFile = File(...),
    grid_width: int = Form(default=32),
    grid_height: int = Form(default=0),
    n_colors: int = Form(default=8),
    cell_size: int = Form(default=20),
    remove_bg: int = Form(default=0),
    show_numbers: int = Form(default=0),
    flat_color: int = Form(default=0),
    cartoon_mode: str = Form(default="auto"),
    bg_color_r: int = Form(default=255),
    bg_color_g: int = Form(default=255),
    bg_color_b: int = Form(default=255),
):
    """
    上传图片 → 完整流水线 → 拼豆图。

    抠图、裁剪主体、居中缩放、颜色量化、网格生成全部由
    processor.process_image() 统一处理。
    """
    contents = await file.read()
    if err := _validate_upload(contents):
        return err

    gh = grid_height if grid_height > 0 else None
    bg = (bg_color_r, bg_color_g, bg_color_b)

    try:
        result = process_image(
            contents, grid_width, gh, n_colors, cell_size,
            do_remove_bg=bool(remove_bg),
            bg_color=bg,
            show_numbers=bool(show_numbers),
            flat_color=bool(flat_color),
            cartoon_mode=cartoon_mode,
        )
    except Exception as e:
        logger.error("生成失败:\n%s", traceback.format_exc())
        return JSONResponse(status_code=500, content={"error": f"处理失败：{e}"})

    task_id = uuid.uuid4().hex[:12]
    TASKS[task_id] = result

    def _is_background(c) -> bool:
        r, g, b = c.rgb
        return r >= 240 and g >= 240 and b >= 240

    PACK_SIZE = 50

    materials = []
    for c in result.colors:
        if _is_background(c):
            continue
        buy = ((c.count + PACK_SIZE - 1) // PACK_SIZE) * PACK_SIZE
        materials.append({
            "index": c.index,
            "rgb": list(c.rgb),
            "hex": c.hex_code,
            "count": c.count,
            "buy": buy,
            "packs": buy // PACK_SIZE,
            "bead_code": c.bead_code,
            "bead_name": c.bead_name,
            "bead_rgb": list(c.bead_rgb),
        })

    total_count = sum(m["count"] for m in materials)
    total_buy = sum(m["buy"] for m in materials)

    return {
        "task_id": task_id,
        "grid_size": {"width": result.width, "height": result.height},
        "colors": materials,
        "total_beads": total_count,
        "total_buy": total_buy,
        "total_packs": sum(m["packs"] for m in materials),
        "pack_size": PACK_SIZE,
        "pixel_matrix": result.pixel_matrix,
    }


def _serve_image(img, filename: str, inline: bool = False):
    """将 PIL Image 以 300dpi PNG 输出。"""
    buf = io.BytesIO()
    img.save(buf, format="PNG", dpi=(300, 300))
    buf.seek(0)
    disp = "inline" if inline else "attachment"
    return StreamingResponse(
        buf, media_type="image/png",
        headers={"Content-Disposition": f"{disp}; filename={filename}"},
    )


@app.get("/api/download/{task_id}")
async def download(task_id: str):
    """下载主拼豆图纸 PNG（300dpi）。"""
    result = TASKS.get(task_id)
    if not result:
        return JSONResponse(status_code=404, content={"error": "任务不存在或已过期"})
    return _serve_image(result.grid_image, f"pindou_{task_id}.png")


@app.get("/api/download-numbered/{task_id}")
async def download_numbered(task_id: str):
    """下载编号版图纸 PNG（300dpi）。"""
    result = TASKS.get(task_id)
    if not result:
        return JSONResponse(status_code=404, content={"error": "任务不存在或已过期"})
    return _serve_image(result.numbered_image, f"pindou_numbered_{task_id}.png")


@app.get("/api/download-legend/{task_id}")
async def download_legend(task_id: str):
    """下载材料清单 PNG（300dpi）。"""
    result = TASKS.get(task_id)
    if not result:
        return JSONResponse(status_code=404, content={"error": "任务不存在或已过期"})
    return _serve_image(result.legend_image, f"pindou_legend_{task_id}.png")


@app.get("/api/preview/{task_id}")
async def preview(task_id: str):
    """在线预览主拼豆图纸。"""
    result = TASKS.get(task_id)
    if not result:
        return JSONResponse(status_code=404, content={"error": "任务不存在或已过期"})
    return _serve_image(result.grid_image, "preview.png", inline=True)


@app.get("/api/preview-numbered/{task_id}")
async def preview_numbered(task_id: str):
    """在线预览编号版图纸。"""
    result = TASKS.get(task_id)
    if not result:
        return JSONResponse(status_code=404, content={"error": "任务不存在或已过期"})
    return _serve_image(result.numbered_image, "numbered.png", inline=True)


@app.get("/api/preview-legend/{task_id}")
async def preview_legend(task_id: str):
    """在线预览材料清单。"""
    result = TASKS.get(task_id)
    if not result:
        return JSONResponse(status_code=404, content={"error": "任务不存在或已过期"})
    return _serve_image(result.legend_image, "legend.png", inline=True)


@app.get("/api/download-showcase/{task_id}")
async def download_showcase(task_id: str):
    """下载商品展示图 PNG（300dpi）。"""
    result = TASKS.get(task_id)
    if not result:
        return JSONResponse(status_code=404, content={"error": "任务不存在或已过期"})
    return _serve_image(result.showcase_image, f"pindou_showcase_{task_id}.png")


@app.get("/api/preview-showcase/{task_id}")
async def preview_showcase(task_id: str):
    """在线预览商品展示图。"""
    result = TASKS.get(task_id)
    if not result:
        return JSONResponse(status_code=404, content={"error": "任务不存在或已过期"})
    return _serve_image(result.showcase_image, "showcase.png", inline=True)


app.mount("/", StaticFiles(directory=str(FRONTEND_DIR), html=True), name="frontend")

if __name__ == "__main__":
    import uvicorn

    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
