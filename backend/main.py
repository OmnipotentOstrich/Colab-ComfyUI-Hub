from contextlib import asynccontextmanager
import os
from typing import AsyncGenerator

from fastapi import FastAPI
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles

from backend.api.qwen_routes import qwen_router
from backend.api.routes import api_router, public_router, ws_router
from backend.core.auth import auth_manager
from backend.core.comfy_gateway import comfy_gateway
from backend.core.config import HUB_PORT, IS_COLAB, QWEN_API_PORT, RUNTIME_STATE_DIR, STATIC_DIR, settings_manager
from backend.core.openai_gateway import (
    openai_router,
    start_isolated_openai_gateway_server,
    stop_isolated_openai_gateway_server,
)
from backend.core.qwen_manager import qwen_manager
from backend.core.storage import storage_manager
from backend.core.tunnel import tunnel_manager


@asynccontextmanager
async def lifespan(_: FastAPI) -> AsyncGenerator[None, None]:
    storage_manager.ensure_directories()
    storage_manager.write_extra_model_paths_yaml()
    async with comfy_gateway() as port:
        tunnel_manager.tunnels["comfy"].local_port = port
        try:
            tunnel_manager._persist_status()
            start_isolated_openai_gateway_server()
            if IS_COLAB or settings_manager.get_all().get("auto_start_tunnel", False):
                tunnel_manager.start_tunnel("hub")

            pin_display = auth_manager.current_pin if auth_manager.auth_enabled else "已禁用 (免密模式)"
            print("=" * 64)
            print("  Colab ComfyUI Hub 管理台已启动")
            print(f"  本地地址       : http://127.0.0.1:{HUB_PORT}")
            print(f"  Qwen OpenAI API: http://127.0.0.1:{QWEN_API_PORT}/v1")
            print(f"  访问口令       : {pin_display}")
            print("=" * 64)
            yield
        finally:
            hot_flag = RUNTIME_STATE_DIR / "hot_restart.flag"
            keep_engines = hot_flag.exists() or os.environ.get("HUB_KEEP_ENGINES") == "1"
            tunnel_manager.tunnels["comfy"].local_port = 0
            tunnel_manager.stop_all()
            stop_isolated_openai_gateway_server()
            if not keep_engines:
                qwen_manager.stop_all_services()


app = FastAPI(
    title="Colab ComfyUI Hub",
    version="1.0.0",
    lifespan=lifespan,
)

app.include_router(public_router)
app.include_router(api_router)
app.include_router(qwen_router)
app.include_router(openai_router)
app.include_router(ws_router)

STATIC_DIR.mkdir(parents=True, exist_ok=True)
assets_dir = STATIC_DIR / "assets"
if assets_dir.exists():
    app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="assets")


@app.get("/{full_path:path}", response_model=None)
async def serve_spa(full_path: str):
    if full_path.startswith(("api/", "v1/")):
        return HTMLResponse(status_code=404, content="API endpoint not found")

    if full_path:
        candidate = (STATIC_DIR / full_path).resolve()
        if str(candidate).startswith(str(STATIC_DIR.resolve())) and candidate.is_file():
            return FileResponse(candidate)

    index_file = STATIC_DIR / "index.html"
    if index_file.exists():
        return FileResponse(
            index_file,
            headers={"Cache-Control": "no-cache, no-store, must-revalidate"},
        )

    return HTMLResponse(
        content="<html><body style='background:#09090b;color:#f4f4f5;font-family:sans-serif;padding:2rem'>"
        "<h2>Colab ComfyUI Hub Backend Running</h2><p>Frontend static bundle not built yet.</p></body></html>"
    )


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("backend.main:app", host="0.0.0.0", port=HUB_PORT, reload=False)
