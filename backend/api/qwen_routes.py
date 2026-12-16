import json
import secrets
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from backend.core.auth import auth_manager
from backend.core.config import QWEN_API_PORT, settings_manager
from backend.core.qwen_manager import qwen_manager
from backend.core.tunnel import tunnel_manager

qwen_router = APIRouter(prefix="/api/qwen", dependencies=[Depends(auth_manager.require_http_auth)])


class StorageSwitchRequest(BaseModel):
    location: str  # local | gdrive


class PullModelRequest(BaseModel):
    tag: str


class ImportHFModelRequest(BaseModel):
    repo_or_path: str
    alias: Optional[str] = None
    adapter_repo_or_path: Optional[str] = None
    mode: str = "ollama_auto"  # ollama_auto | ollama_q8_0 | ollama_q4_K_M | transformers
    load_in_4bit: bool = False
    system_prompt: str = ""


class DeployModularGGUFRequest(BaseModel):
    shard_urls: List[str]
    alias: Optional[str] = None
    auto_complete_shards: bool = True
    lora_urls: List[str] = Field(default_factory=list)
    mmproj_url: Optional[str] = None
    ctx_size: int = 131072
    n_gpu_layers: int = 99
    flash_attn: bool = True
    kv_cache_type: str = "q8_0"
    extra_args: str = ""


class BuildLlamaServerRequest(BaseModel):
    force_rebuild: bool = False


class DeleteQwenModelRequest(BaseModel):
    name: str


class QwenChatStreamRequest(BaseModel):
    model: str
    messages: List[Dict[str, Any]]
    temperature: float = 0.7
    top_p: float = 0.9
    max_tokens: int = 2048
    num_ctx: int = 131072
    enable_thinking: Optional[bool] = None


class SaveChatSessionRequest(BaseModel):
    id: Optional[str] = None
    title: str = "新对话"
    model: str = ""
    system_prompt: str = ""
    messages: List[Dict[str, Any]] = Field(default_factory=list)


class ApiKeyConfigRequest(BaseModel):
    api_key: Optional[str] = None
    regenerate: bool = False
    require_key: Optional[bool] = None


@qwen_router.get("/overview")
def qwen_overview() -> Dict[str, Any]:
    pub_cfg = settings_manager.get_public()
    t_status = tunnel_manager.get_status()
    return {
        "state": qwen_manager.get_status(),
        "catalog": qwen_manager.load_presets_and_roles(),
        "tunnel": t_status["qwen"],
        "local_api_url": f"http://127.0.0.1:{QWEN_API_PORT}/v1",
        "api_key": pub_cfg.get("qwen_api_key", ""),
        "api_require_key": pub_cfg.get("qwen_api_require_key", True),
        "gdrive_mounted": pub_cfg.get("gdrive_mounted", False),
        "logs": qwen_manager.get_logs(limit=200),
    }


@qwen_router.post("/start")
def start_qwen_engine() -> Dict[str, Any]:
    try:
        return {"ok": True, "state": qwen_manager.install_and_start_ollama()}
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@qwen_router.post("/stop")
def stop_qwen_engine() -> Dict[str, Any]:
    return {"ok": True, "state": qwen_manager.stop_all_services()}


@qwen_router.post("/unload")
def unload_qwen_vram() -> Dict[str, Any]:
    res = qwen_manager.unload_vram()
    return {"ok": True, **res, "state": qwen_manager.get_status()}


@qwen_router.post("/storage")
def switch_qwen_storage(body: StorageSwitchRequest) -> Dict[str, Any]:
    return {"ok": True, "state": qwen_manager.switch_storage_location(body.location)}


@qwen_router.post("/pull")
def pull_qwen_preset(body: PullModelRequest) -> Dict[str, Any]:
    try:
        task = qwen_manager.pull_ollama_model(body.tag)
        return {"ok": True, "task": task}
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@qwen_router.post("/import-hf")
def import_custom_hf(body: ImportHFModelRequest) -> Dict[str, Any]:
    try:
        task = qwen_manager.import_custom_hf_model(
            repo_or_path=body.repo_or_path,
            alias=body.alias,
            adapter_repo_or_path=body.adapter_repo_or_path,
            mode=body.mode,
            load_in_4bit=body.load_in_4bit,
            system_prompt=body.system_prompt,
        )
        return {"ok": True, "task": task}
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@qwen_router.post("/deploy-modular-gguf")
def deploy_modular_gguf_route(body: DeployModularGGUFRequest) -> Dict[str, Any]:
    try:
        task = qwen_manager.deploy_modular_gguf(
            shard_urls=body.shard_urls,
            alias=body.alias,
            auto_complete_shards=body.auto_complete_shards,
            lora_urls=body.lora_urls,
            mmproj_url=body.mmproj_url,
            ctx_size=body.ctx_size,
            n_gpu_layers=body.n_gpu_layers,
            flash_attn=body.flash_attn,
            kv_cache_type=body.kv_cache_type,
            extra_args=body.extra_args,
        )
        return {"ok": True, "task": task}
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@qwen_router.post("/llama-server/build")
def build_llama_server_route(body: BuildLlamaServerRequest) -> Dict[str, Any]:
    try:
        return {"ok": True, "task": qwen_manager.build_llama_server_async(force_rebuild=body.force_rebuild)}
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@qwen_router.post("/tasks/{task_id}/cancel")
def cancel_qwen_task(task_id: str) -> Dict[str, Any]:
    return {"ok": qwen_manager.cancel_task(task_id)}


@qwen_router.post("/tasks/clear")
def clear_qwen_tasks() -> Dict[str, Any]:
    return {"ok": True, "cleared": qwen_manager.clear_finished_tasks()}


@qwen_router.post("/models/delete")
def delete_qwen_model(body: DeleteQwenModelRequest) -> Dict[str, Any]:
    try:
        deleted = qwen_manager.delete_model(body.name)
        return {"ok": deleted}
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@qwen_router.post("/api-key")
def configure_qwen_api_key(body: ApiKeyConfigRequest) -> Dict[str, Any]:
    patch: Dict[str, Any] = {}
    if body.regenerate:
        patch["qwen_api_key"] = f"sk-colab-{secrets.token_hex(12)}"
    elif body.api_key is not None and body.api_key.strip():
        patch["qwen_api_key"] = body.api_key.strip()
    if body.require_key is not None:
        patch["qwen_api_require_key"] = body.require_key
    updated = settings_manager.update(patch)
    return {
        "ok": True,
        "api_key": updated.get("qwen_api_key"),
        "api_require_key": updated.get("qwen_api_require_key", True),
    }


@qwen_router.post("/chat")
def stream_qwen_chat(body: QwenChatStreamRequest) -> StreamingResponse:
    def _ndjson_gen():
        try:
            for chunk in qwen_manager.stream_chat_chunks(
                model=body.model,
                messages=body.messages,
                temperature=body.temperature,
                top_p=body.top_p,
                max_tokens=body.max_tokens,
                num_ctx=body.num_ctx,
                enable_thinking=body.enable_thinking,
            ):
                yield json.dumps(chunk, ensure_ascii=False) + "\n"
            yield json.dumps({"done": True}) + "\n"
        except Exception as exc:
            yield json.dumps({"error": str(exc)}, ensure_ascii=False) + "\n"

    return StreamingResponse(_ndjson_gen(), media_type="application/x-ndjson")


@qwen_router.get("/sessions")
def list_chat_sessions() -> Dict[str, Any]:
    return {"sessions": qwen_manager.list_sessions()}


@qwen_router.get("/sessions/{session_id}")
def get_chat_session(session_id: str) -> Dict[str, Any]:
    try:
        return {"session": qwen_manager.get_session(session_id)}
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@qwen_router.post("/sessions")
def save_chat_session(body: SaveChatSessionRequest) -> Dict[str, Any]:
    saved = qwen_manager.save_session(body.model_dump())
    return {"ok": True, "session": saved}


@qwen_router.delete("/sessions/{session_id}")
def delete_chat_session(session_id: str) -> Dict[str, Any]:
    return {"ok": qwen_manager.delete_session(session_id)}
