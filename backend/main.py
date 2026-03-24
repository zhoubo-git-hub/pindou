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
        )
    except Exception as e:
        logger.error("生成失败:\n%s", traceback.format_exc())
        return JSONResponse(status_code=500, content={"error": f"处理失败：{e}"})

    task_id = uuid.uuid4().hex[:12]
    TASKS[task_id] = result

    def _is_background(c) -> bool:
        r, g, b = c.rgb
        return r >= 240 and g >= 240 and b >= 240

    materials = [
        {
            "index": c.index,
            "rgb": list(c.rgb),
            "hex": c.hex_code,
            "count": c.count,
            "bead_code": c.bead_code,
            "bead_name": c.bead_name,
            "bead_rgb": list(c.bead_rgb),
        }
        for c in result.colors
        if not _is_background(c)
    ]

    return {
        "task_id": task_id,
        "grid_size": {"width": result.width, "height": result.height},
        "colors": materials,
        "total_beads": sum(m["count"] for m in materials),
        "pixel_matrix": result.pixel_matrix,
    }


@app.get("/api/download/{task_id}")
async def download(task_id: str):
    """下载拼豆图纸 PNG。"""
    result = TASKS.get(task_id)
    if not result:
        return JSONResponse(status_code=404, content={"error": "任务不存在或已过期"})

    buf = io.BytesIO()
    result.grid_image.save(buf, format="PNG")
    buf.seek(0)
    return StreamingResponse(
        buf,
        media_type="image/png",
        headers={"Content-Disposition": f"attachment; filename=pindou_{task_id}.png"},
    )


@app.get("/api/preview/{task_id}")
async def preview(task_id: str):
    """在线预览拼豆图纸。"""
    result = TASKS.get(task_id)
    if not result:
        return JSONResponse(status_code=404, content={"error": "任务不存在或已过期"})

    buf = io.BytesIO()
    result.grid_image.save(buf, format="PNG")
    buf.seek(0)
    return StreamingResponse(buf, media_type="image/png")


app.mount("/", StaticFiles(directory=str(FRONTEND_DIR), html=True), name="frontend")

if __name__ == "__main__":
    import uvicorn

    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
