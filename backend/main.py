from contextlib import asynccontextmanager
from typing import AsyncGenerator

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles

from backend.api.routes import api_router, public_router, ws_router
from backend.core.auth import auth_manager
from backend.core.config import HUB_PORT, IS_COLAB, STATIC_DIR, settings_manager
from backend.core.storage import storage_manager
from backend.core.tunnel import tunnel_manager


@asynccontextmanager
async def lifespan(_: FastAPI) -> AsyncGenerator[None, None]:
    storage_manager.ensure_directories()
    storage_manager.write_extra_model_paths_yaml()
    tunnel_manager._persist_status()

    if IS_COLAB or settings_manager.get_all().get("auto_start_tunnel", False):
        tunnel_manager.start_tunnel("hub")

    pin_display = auth_manager.current_pin if auth_manager.auth_enabled else "已禁用 (免密模式)"
    print("=" * 64)
    print("  Colab ComfyUI Hub 管理台已启动")
    print(f"  本地地址 : http://127.0.0.1:{HUB_PORT}")
    print(f"  访问口令 : {pin_display}")
    print("=" * 64)
    yield
    tunnel_manager.stop_all()


app = FastAPI(
    title="Colab ComfyUI Hub",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(public_router)
app.include_router(api_router)
app.include_router(ws_router)

STATIC_DIR.mkdir(parents=True, exist_ok=True)
assets_dir = STATIC_DIR / "assets"
if assets_dir.exists():
    app.mount("/assets", StaticFiles(directory=str(assets_dir)), name="assets")


@app.get("/{full_path:path}", response_model=None)
async def serve_spa(full_path: str):
    if full_path.startswith("api/"):
        return HTMLResponse(status_code=404, content="API endpoint not found")

    if full_path:
        candidate = (STATIC_DIR / full_path).resolve()
        if str(candidate).startswith(str(STATIC_DIR.resolve())) and candidate.is_file():
            return FileResponse(candidate)

    index_file = STATIC_DIR / "index.html"
    if index_file.exists():
        return FileResponse(index_file)

    return HTMLResponse(
        content="<html><body style='background:#09090b;color:#f4f4f5;font-family:sans-serif;padding:2rem'>"
        "<h2>Colab ComfyUI Hub Backend Running</h2><p>Frontend static bundle not built yet.</p></body></html>"
    )


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("backend.main:app", host="0.0.0.0", port=HUB_PORT, reload=False)
