import asyncio
import os
import signal
import subprocess
import sys
import threading
import time
from typing import Any, Dict, List, Optional

import httpx
from fastapi import (
    APIRouter,
    Depends,
    File,
    Form,
    HTTPException,
    Query,
    Request,
    Response,
    UploadFile,
    WebSocket,
    WebSocketDisconnect,
)
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from starlette.background import BackgroundTask

from backend.core.auth import COOKIE_NAME, TOKEN_TTL_SECONDS, auth_manager
from backend.core.comfy_manager import comfy_manager
from backend.core.config import COMFY_HOST, COMFY_PORT, PROJECT_ROOT, RUNTIME_STATE_DIR, settings_manager
from backend.core.downloader import download_manager
from backend.core.gallery import gallery_manager
from backend.core.hardware import get_cached_telemetry
from backend.core.nodes_manager import nodes_manager
from backend.core.qwen_manager import qwen_manager
from backend.core.storage import storage_manager
from backend.core.tunnel import tunnel_manager
from backend.core.workflow_engine import studio_engine

public_router = APIRouter(prefix="/api")
api_router = APIRouter(prefix="/api", dependencies=[Depends(auth_manager.require_http_auth)])
ws_router = APIRouter(prefix="/api")


# ---------- Pydantic Schemas ----------
class LoginRequest(BaseModel):
    pin: str


class ChangePinRequest(BaseModel):
    new_pin: str = ""


class SettingsUpdateRequest(BaseModel):
    hf_token: Optional[str] = None
    civitai_token: Optional[str] = None
    comfy_extra_args: Optional[str] = None
    vram_mode: Optional[str] = None
    fp16_vae: Optional[bool] = None
    disable_mmap_on_gdrive: Optional[bool] = None
    enable_gdrive_models: Optional[bool] = None
    enable_gdrive_output: Optional[bool] = None
    enable_gdrive_nodes: Optional[bool] = None
    auto_start_tunnel: Optional[bool] = None
    auto_start_comfy_tunnel: Optional[bool] = None
    default_download_target: Optional[str] = None


class DeployRequest(BaseModel):
    install_manager: bool = True
    install_translation: bool = True


class ComfyStartRequest(BaseModel):
    open_tunnel: Optional[bool] = None


class TunnelActionRequest(BaseModel):
    name: str  # hub | comfy | qwen
    provider: str = "auto"  # auto | gradio | cloudflare | localhost_run
    force_restart: bool = False


class DownloadEnqueueRequest(BaseModel):
    url: str
    subdir: str = "checkpoints"
    filename: Optional[str] = None
    target_location: Optional[str] = None  # local | gdrive
    title: Optional[str] = None
    preset_id: Optional[str] = None


class CustomModelPresetRequest(BaseModel):
    name: str
    url: str
    subdir: str = "checkpoints"
    filename: Optional[str] = None
    size_gb: float = 0.0
    description: str = ""


class DeleteModelRequest(BaseModel):
    subdir: str
    filename: str
    location: str = "local"


class CopyModelRequest(BaseModel):
    subdir: str
    filename: str
    source_url: Optional[str] = None
    allow_gdrive_fallback: bool = False


class GitNodeInstallRequest(BaseModel):
    repo_url: str
    folder_name: Optional[str] = None


class BatchNodeInstallRequest(BaseModel):
    preset_ids: List[str]


class NodeFolderRequest(BaseModel):
    folder_name: Optional[str] = None


class WorkflowParseRequest(BaseModel):
    workflow: Dict[str, Any]


class SaveQuickAppRequest(BaseModel):
    name: str
    description: str = ""
    workflow: Dict[str, Any]
    custom_fields: List[Dict[str, Any]] = Field(default_factory=list)
    app_id: Optional[str] = None


class StudioExecuteRequest(BaseModel):
    app_id: Optional[str] = None
    workflow: Optional[Dict[str, Any]] = None
    overrides: Dict[str, Any] = Field(default_factory=dict)
    randomize_seed: bool = False


class GalleryBatchRequest(BaseModel):
    rel_paths: List[str] = Field(default_factory=list)


class CleanCacheRequest(BaseModel):
    include_input: bool = False


# ---------- Public Auth Endpoints ----------
@public_router.get("/auth/status")
def auth_status(request: Request) -> Dict[str, Any]:
    tok = auth_manager.extract_request_token(request)
    return {
        "auth_enabled": auth_manager.auth_enabled,
        "authenticated": (not auth_manager.auth_enabled) or auth_manager.verify_token(tok),
    }


@public_router.post("/auth/login")
def auth_login(body: LoginRequest, request: Request, response: Response) -> Dict[str, Any]:
    client_ip = request.client.host if request.client else "local"
    token = auth_manager.login(body.pin, scope="hub", client_ip=client_ip)
    response.set_cookie(
        key=COOKIE_NAME,
        value=token,
        max_age=TOKEN_TTL_SECONDS,
        httponly=True,
        samesite="lax",
    )
    return {"ok": True, "token": token, "auth_enabled": auth_manager.auth_enabled}


@public_router.post("/auth/logout")
def auth_logout(response: Response) -> Dict[str, Any]:
    response.delete_cookie(COOKIE_NAME)
    return {"ok": True}


# ---------- Protected System & Settings Endpoints ----------
@api_router.get("/overview")
def system_overview() -> Dict[str, Any]:
    return {
        "telemetry": get_cached_telemetry(),
        "comfy": comfy_manager.get_status(),
        "qwen": qwen_manager.get_status(),
        "tunnels": tunnel_manager.get_status(),
        "settings": settings_manager.get_public(),
        "downloads": download_manager.list_tasks(),
        "model_subdirs": storage_manager.list_available_model_subdirs(),
    }


@api_router.get("/settings")
def get_settings() -> Dict[str, Any]:
    return {
        "settings": settings_manager.get_public(),
        "auth_enabled": auth_manager.auth_enabled,
    }


@api_router.put("/settings")
def update_settings(body: SettingsUpdateRequest) -> Dict[str, Any]:
    if body.auto_start_comfy_tunnel and not auth_manager.auth_enabled:
        raise HTTPException(400, "请先启用访问口令，再设置画布公网访问")
    patch = {k: v for k, v in body.model_dump().items() if v is not None}
    updated = settings_manager.update(patch)
    storage_manager.write_extra_model_paths_yaml()
    return {"ok": True, "settings": updated}


@api_router.post("/auth/pin")
def change_pin(body: ChangePinRequest, response: Response) -> Dict[str, Any]:
    auth_manager.set_pin(body.new_pin)
    if not auth_manager.auth_enabled:
        tunnel_manager.stop_tunnel("comfy")
        settings_manager.update({"auto_start_comfy_tunnel": False})
        response.delete_cookie(COOKIE_NAME)
    tunnel_manager._persist_status()
    token = auth_manager.issue_token() if auth_manager.auth_enabled else ""
    if token:
        response.set_cookie(COOKIE_NAME, token, max_age=TOKEN_TTL_SECONDS, httponly=True, samesite="lax")
    return {"ok": True, "auth_enabled": auth_manager.auth_enabled, "token": token}


@api_router.post("/system/self-update")
def self_update_from_github() -> Dict[str, Any]:
    git_dir = PROJECT_ROOT / ".git"
    if not git_dir.exists():
        raise HTTPException(status_code=400, detail="当前管理台目录未绑定 Git 仓库，无法在线热拉取更新")

    def _git(*args: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            ["git", "-C", str(PROJECT_ROOT), *args],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=30,
            check=False,
        )

    old_head = _git("rev-parse", "--short", "HEAD").stdout.strip() or "unknown"
    branch = _git("rev-parse", "--abbrev-ref", "HEAD").stdout.strip() or "main"
    if branch == "HEAD":
        branch = "main"

    fetch_res = _git("fetch", "origin", branch)
    if fetch_res.returncode != 0:
        err_msg = (fetch_res.stderr or fetch_res.stdout or "git fetch 失败").strip()
        raise HTTPException(status_code=400, detail=f"连接 GitHub 拉取更新失败: {err_msg}")

    new_head = _git("rev-parse", "--short", "FETCH_HEAD").stdout.strip() or old_head
    if old_head == new_head:
        return {
            "ok": True,
            "updated": False,
            "restarting": False,
            "old_commit": old_head,
            "new_commit": new_head,
            "message": f"当前已是 GitHub 最新版本 ({new_head})",
        }

    diff_res = _git("diff", "--name-only", "HEAD", "FETCH_HEAD")
    changed_files = [ln.strip().replace("\\", "/") for ln in diff_res.stdout.splitlines() if ln.strip()]

    reset_res = _git("reset", "--hard", "FETCH_HEAD")
    if reset_res.returncode != 0:
        raise HTTPException(status_code=400, detail=f"应用代码更新失败: {reset_res.stderr.strip()}")

    if "requirements.txt" in changed_files:
        subprocess.run(
            [sys.executable, "-m", "pip", "install", "-q", "-r", str(PROJECT_ROOT / "requirements.txt")],
            timeout=90,
            check=False,
        )

    backend_py_changed = any(
        f.startswith("backend/") and not f.startswith("backend/static/") for f in changed_files
    )
    supervised = os.environ.get("HUB_SUPERVISED") == "1"

    if backend_py_changed and supervised:
        RUNTIME_STATE_DIR.mkdir(parents=True, exist_ok=True)
        (RUNTIME_STATE_DIR / "hot_restart.flag").write_text(new_head, encoding="utf-8")

        def _trigger_graceful_reload() -> None:
            try:
                os.kill(os.getpid(), signal.SIGTERM)
            except Exception:
                pass

        threading.Timer(0.7, _trigger_graceful_reload).start()
        return {
            "ok": True,
            "updated": True,
            "restarting": True,
            "old_commit": old_head,
            "new_commit": new_head,
            "message": f"已更新至 {new_head}，正在热重启管理台后端（ComfyUI 与 Qwen 模型保持运行不中断）...",
        }

    msg_suffix = (
        "（检测到后端代码变更，非 Colab 守护模式下请手动重启 Python 进程使后端生效）"
        if backend_py_changed
        else "，页面即将自动刷新加载新界面！"
    )
    return {
        "ok": True,
        "updated": True,
        "restarting": False,
        "old_commit": old_head,
        "new_commit": new_head,
        "message": f"已拉取更新 ({old_head} -> {new_head}){msg_suffix}",
    }


# ---------- ComfyUI Process & Tunnel Control ----------
@api_router.get("/comfy/status")
def get_comfy_status() -> Dict[str, Any]:
    return comfy_manager.get_status()


@api_router.get("/comfy/logs")
def get_comfy_logs(after_seq: int = 0, limit: int = 400) -> Dict[str, Any]:
    return {"logs": comfy_manager.get_recent_logs(after_seq=after_seq, limit=limit)}


@api_router.post("/comfy/logs/clear")
def clear_comfy_logs() -> Dict[str, Any]:
    comfy_manager.clear_logs()
    return {"ok": True}


@api_router.post("/comfy/deploy")
def deploy_comfy(body: DeployRequest) -> Dict[str, Any]:
    try:
        st = comfy_manager.install_or_update(
            install_manager=body.install_manager,
            install_Recommended_Translation=body.install_translation,
        )
        return {"ok": True, "comfy": st}
    except RuntimeError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@api_router.post("/comfy/start")
def start_comfy(body: ComfyStartRequest) -> Dict[str, Any]:
    try:
        return {"ok": True, "comfy": comfy_manager.start(open_tunnel=body.open_tunnel)}
    except (RuntimeError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@api_router.post("/comfy/stop")
def stop_comfy() -> Dict[str, Any]:
    return {"ok": True, "comfy": comfy_manager.stop()}


@api_router.post("/comfy/restart")
def restart_comfy() -> Dict[str, Any]:
    try:
        return {"ok": True, "comfy": comfy_manager.restart()}
    except (RuntimeError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@api_router.post("/tunnels/start")
def start_tunnel(body: TunnelActionRequest) -> Dict[str, Any]:
    try:
        return {
            "ok": True,
            "tunnel": tunnel_manager.start_tunnel(
                body.name, provider=body.provider, force_restart=body.force_restart
            ),
        }
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@api_router.post("/tunnels/stop")
def stop_tunnel(body: TunnelActionRequest) -> Dict[str, Any]:
    try:
        return {"ok": True, "tunnel": tunnel_manager.stop_tunnel(body.name)}
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


# ---------- Model Hub & aria2c Downloader ----------
@api_router.get("/models")
def get_models_catalog() -> Dict[str, Any]:
    return {
        "presets": download_manager.load_presets(),
        "installed": download_manager.list_installed_models(),
        "tasks": download_manager.list_tasks(),
        "subdirs": storage_manager.list_available_model_subdirs(),
    }


@api_router.post("/models/download")
def enqueue_model_download(body: DownloadEnqueueRequest) -> Dict[str, Any]:
    if not body.url.strip().startswith(("http://", "https://")):
        raise HTTPException(status_code=400, detail="请输入有效的 HTTP/HTTPS 模型下载链接")
    try:
        task = download_manager.enqueue(
            url=body.url,
            subdir=body.subdir,
            filename=body.filename,
            target_location=body.target_location,
            title=body.title,
            preset_id=body.preset_id,
        )
        return {"ok": True, "task": task}
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@api_router.post("/models/tasks/{task_id}/cancel")
def cancel_download_task(task_id: str) -> Dict[str, Any]:
    return {"ok": download_manager.cancel_task(task_id)}


@api_router.post("/models/tasks/clear")
def clear_download_tasks() -> Dict[str, Any]:
    return {"ok": True, "cleared": download_manager.clear_finished_tasks()}


@api_router.post("/models/presets")
def add_custom_model_preset(body: CustomModelPresetRequest) -> Dict[str, Any]:
    try:
        created = download_manager.add_custom_preset(body.model_dump())
        return {"ok": True, "preset": created}
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@api_router.delete("/models/presets/{preset_id}")
def remove_custom_model_preset(preset_id: str) -> Dict[str, Any]:
    return {"ok": download_manager.delete_custom_preset(preset_id)}


@api_router.post("/models/delete")
def delete_installed_model(body: DeleteModelRequest) -> Dict[str, Any]:
    try:
        deleted = download_manager.delete_installed_model(body.subdir, body.filename, body.location)
        return {"ok": deleted}
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@api_router.post("/models/copy-to-gdrive")
def copy_model_to_gdrive(body: CopyModelRequest) -> Dict[str, Any]:
    try:
        res = download_manager.copy_model_to_gdrive(body.subdir, body.filename)
        return {"ok": True, **res}
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@api_router.post("/models/cache-to-local")
def cache_model_to_local(body: CopyModelRequest) -> Dict[str, Any]:
    try:
        res = download_manager.cache_gdrive_model_to_local(
            body.subdir,
            body.filename,
            source_url=body.source_url,
            allow_gdrive_fallback=body.allow_gdrive_fallback,
        )
        return {"ok": True, **res}
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@api_router.post("/models/cache-all-to-local")
def cache_all_models_to_local() -> Dict[str, Any]:
    try:
        res = download_manager.cache_all_gdrive_models_to_local()
        return {"ok": True, **res}
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


# ---------- Custom Nodes Manager ----------
@api_router.get("/nodes")
def list_custom_nodes() -> Dict[str, Any]:
    return nodes_manager.list_nodes()


@api_router.post("/nodes/install")
def install_custom_node(body: GitNodeInstallRequest) -> Dict[str, Any]:
    try:
        return {"ok": True, **nodes_manager.install_from_git(body.repo_url, body.folder_name)}
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@api_router.post("/nodes/batch-install")
def batch_install_nodes(body: BatchNodeInstallRequest) -> Dict[str, Any]:
    return {"ok": True, **nodes_manager.batch_install_presets(body.preset_ids)}


@api_router.post("/nodes/update")
def update_custom_node(body: NodeFolderRequest) -> Dict[str, Any]:
    if not body.folder_name:
        raise HTTPException(status_code=400, detail="缺少插件目录名")
    try:
        return {"ok": True, **nodes_manager.update_node(body.folder_name)}
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@api_router.post("/nodes/repair")
def repair_node_deps(body: NodeFolderRequest) -> Dict[str, Any]:
    try:
        return {"ok": True, **nodes_manager.repair_dependencies(body.folder_name)}
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@api_router.post("/nodes/toggle")
def toggle_custom_node(body: NodeFolderRequest) -> Dict[str, Any]:
    if not body.folder_name:
        raise HTTPException(status_code=400, detail="缺少插件目录名")
    try:
        return {"ok": True, **nodes_manager.toggle_node(body.folder_name)}
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@api_router.post("/nodes/uninstall")
def uninstall_custom_node(body: NodeFolderRequest) -> Dict[str, Any]:
    if not body.folder_name:
        raise HTTPException(status_code=400, detail="缺少插件目录名")
    try:
        return {"ok": nodes_manager.uninstall_node(body.folder_name)}
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@api_router.post("/nodes/upload-zip")
async def upload_local_node_zip(
    file: UploadFile = File(...),
    folder_name: str = Form(""),
    overwrite: bool = Form(True),
    auto_install_deps: bool = Form(True),
) -> Dict[str, Any]:
    content = await file.read()
    try:
        res = nodes_manager.install_local_zip(
            zip_bytes=content,
            original_filename=file.filename or "custom_node.zip",
            custom_folder_name=folder_name.strip() or None,
            overwrite=overwrite,
            auto_install_deps=auto_install_deps,
        )
        return {"ok": True, **res}
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@api_router.post("/nodes/upload-folder")
async def upload_local_node_folder(
    files: List[UploadFile] = File(...),
    rel_paths_json: str = Form(...),
    folder_name: str = Form(""),
    overwrite: bool = Form(True),
    auto_install_deps: bool = Form(True),
) -> Dict[str, Any]:
    import json as _json

    try:
        rel_paths = _json.loads(rel_paths_json)
        if not isinstance(rel_paths, list) or len(rel_paths) != len(files):
            raise ValueError("文件夹相对路径清单与上传文件数量不一致")
        pairs: List[ tuple[str, bytes] ] = []
        for rp, uf in zip(rel_paths, files):
            pairs.append((str(rp), await uf.read()))
        res = nodes_manager.install_local_folder_files(
            files_with_relpaths=pairs,
            custom_folder_name=folder_name.strip() or None,
            overwrite=overwrite,
            auto_install_deps=auto_install_deps,
        )
        return {"ok": True, **res}
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@api_router.post("/nodes/gdrive-sync")
def sync_nodes_to_gdrive() -> Dict[str, Any]:
    res = nodes_manager.sync_all_to_gdrive()
    if not res.get("ok"):
        raise HTTPException(status_code=400, detail=res.get("reason", "云盘同步失败"))
    return res


@api_router.post("/nodes/gdrive-restore")
def restore_nodes_from_gdrive() -> Dict[str, Any]:
    try:
        return {"ok": True, **nodes_manager.restore_from_gdrive_async()}
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


# ---------- Quick Studio (Simplified Workflow UI) ----------
@api_router.get("/studio/apps")
def list_studio_apps() -> Dict[str, Any]:
    return {"apps": studio_engine.list_apps()}


@api_router.post("/studio/parse")
def parse_studio_workflow(body: WorkflowParseRequest) -> Dict[str, Any]:
    try:
        return {"ok": True, **studio_engine.parse_raw_json(body.workflow)}
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@api_router.post("/studio/apps")
def save_studio_app(body: SaveQuickAppRequest) -> Dict[str, Any]:
    try:
        saved = studio_engine.save_custom_app(
            name=body.name,
            description=body.description,
            workflow_data=body.workflow,
            custom_fields=body.custom_fields,
            app_id=body.app_id,
        )
        return {"ok": True, "app": saved}
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@api_router.delete("/studio/apps/{app_id}")
def delete_studio_app(app_id: str) -> Dict[str, Any]:
    return {"ok": studio_engine.delete_custom_app(app_id)}


@api_router.post("/studio/upload-image")
async def upload_studio_image(file: UploadFile = File(...)) -> Dict[str, Any]:
    content = await file.read()
    if not content:
        raise HTTPException(status_code=400, detail="上传的图片内容为空")
    res = studio_engine.upload_reference_image(file.filename or "upload.png", content)
    return {"ok": True, **res}


@api_router.post("/studio/execute")
def execute_studio_workflow(body: StudioExecuteRequest) -> Dict[str, Any]:
    try:
        job = studio_engine.execute_workflow(
            app_id=body.app_id,
            raw_workflow=body.workflow,
            overrides=body.overrides,
            randomize_seed=body.randomize_seed,
        )
        return {"ok": True, "job": job}
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@api_router.get("/studio/jobs/{prompt_id}")
def get_studio_job(prompt_id: str) -> Dict[str, Any]:
    job = studio_engine.get_job(prompt_id)
    if not job:
        raise HTTPException(status_code=404, detail="未找到对应的生图任务")
    return {"job": job}


@api_router.post("/studio/interrupt")
def interrupt_studio_generation() -> Dict[str, Any]:
    return {"ok": studio_engine.interrupt()}


@api_router.get("/studio/view")
def proxy_comfy_view(
    filename: str = Query(...),
    subfolder: str = Query(""),
    type: str = Query("output"),
) -> Response:
    """Serve generated output directly from storage (or proxy temp previews from local ComfyUI :8188)."""
    if type == "output":
        rel = f"{subfolder}/{filename}".strip("/") if subfolder else filename
        try:
            fp = gallery_manager.get_file_path(rel)
            return FileResponse(fp)
        except Exception:
            pass

    view_url = f"http://{COMFY_HOST}:{COMFY_PORT}/view"
    try:
        with httpx.Client(timeout=10.0, trust_env=False) as client:
            r = client.get(view_url, params={"filename": filename, "subfolder": subfolder, "type": type})
            if r.status_code == 200:
                return Response(content=r.content, media_type=r.headers.get("content-type", "image/png"))
    except Exception:
        pass
    raise HTTPException(status_code=404, detail="预览图不存在")


# ---------- Gallery & Storage Cleaner ----------
@api_router.get("/gallery")
def list_gallery(media_type: str = "all", page: int = 1, page_size: int = 48) -> Dict[str, Any]:
    return gallery_manager.list_items(media_type=media_type, page=page, page_size=page_size)


@api_router.get("/gallery/file")
def serve_gallery_file(path: str = Query(...)) -> FileResponse:
    try:
        fp = gallery_manager.get_file_path(path)
        return FileResponse(fp)
    except (ValueError, FileNotFoundError) as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@api_router.get("/gallery/metadata")
def get_gallery_metadata(path: str = Query(...)) -> Dict[str, Any]:
    try:
        return gallery_manager.extract_metadata(path)
    except (ValueError, FileNotFoundError) as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@api_router.post("/gallery/delete")
def delete_gallery_items(body: GalleryBatchRequest) -> Dict[str, Any]:
    return {"ok": True, "deleted": gallery_manager.delete_files(body.rel_paths)}


@api_router.post("/gallery/zip")
def download_gallery_zip(body: GalleryBatchRequest) -> FileResponse:
    tmp_path = gallery_manager.build_zip_tempfile(body.rel_paths or None)
    ts = time.strftime("%Y%m%d_%H%M%S")
    return FileResponse(
        path=tmp_path,
        media_type="application/zip",
        filename=f"ComfyUI_Outputs_{ts}.zip",
        background=BackgroundTask(lambda: tmp_path.unlink(missing_ok=True)),
    )


@api_router.get("/storage/breakdown")
def get_storage_breakdown() -> Dict[str, Any]:
    return storage_manager.get_storage_breakdown()


@api_router.post("/storage/clean")
def clean_storage_caches(body: CleanCacheRequest) -> Dict[str, Any]:
    res = storage_manager.clean_caches(include_input=body.include_input)
    return {"ok": True, **res, "breakdown": storage_manager.get_storage_breakdown()}


# ---------- Unified Real-Time WebSocket Stream ----------
@ws_router.websocket("/ws")
async def realtime_hub_ws(websocket: WebSocket) -> None:
    if not auth_manager.verify_websocket(websocket):
        await websocket.close(code=4401)
        return

    await websocket.accept()
    loop = asyncio.get_running_loop()
    out_queue: asyncio.Queue[Dict[str, Any]] = asyncio.Queue(maxsize=300)

    def _push_threadsafe(msg: Dict[str, Any]) -> None:
        def _put() -> None:
            if out_queue.full():
                try:
                    out_queue.get_nowait()
                except asyncio.QueueEmpty:
                    pass
            try:
                out_queue.put_nowait(msg)
            except asyncio.QueueFull:
                pass

        loop.call_soon_threadsafe(_put)

    unsub_logs = comfy_manager.subscribe_logs(lambda entry: _push_threadsafe({"type": "log", "entry": entry}))
    unsub_studio = studio_engine.subscribe_events(lambda ev: _push_threadsafe(ev))

    def _read_telemetry() -> Dict[str, Any]:
        return {
            "type": "tick",
            "telemetry": get_cached_telemetry(),
            "comfy": comfy_manager.get_status(),
            "qwen": qwen_manager.get_status(),
            "tunnels": tunnel_manager.get_status(),
            "downloads": download_manager.list_tasks(),
        }

    async def _periodic_telemetry() -> None:
        while True:
            # GPU probes and Drive operations must not stall the canvas proxy.
            await out_queue.put(await asyncio.to_thread(_read_telemetry))
            await asyncio.sleep(2.5)

    ticker_task = asyncio.create_task(_periodic_telemetry())

    async def _drain_incoming() -> None:
        try:
            while True:
                await websocket.receive_text()
        except Exception:
            pass

    recv_task = asyncio.create_task(_drain_incoming())

    try:
        while not recv_task.done():
            get_task = asyncio.create_task(out_queue.get())
            done, _ = await asyncio.wait({get_task, recv_task}, return_when=asyncio.FIRST_COMPLETED)
            if recv_task in done:
                get_task.cancel()
                break
            if get_task in done:
                msg = get_task.result()
                if not auth_manager.verify_websocket(websocket):
                    # Reconnect with a fresh cookie after PIN rotation.
                    await websocket.close(code=4403)
                    break
                await websocket.send_json(msg)
    except WebSocketDisconnect:
        pass
    except Exception:
        pass
    finally:
        ticker_task.cancel()
        recv_task.cancel()
        unsub_logs()
        unsub_studio()
