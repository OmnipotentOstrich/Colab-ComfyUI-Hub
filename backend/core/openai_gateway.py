import base64
import hmac
import ipaddress
import json
import socket
import threading
import time
import urllib.parse
import uuid
from typing import Any, Dict, List, Optional

import httpx
import uvicorn
from fastapi import APIRouter, Depends, FastAPI, HTTPException, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel

from backend.core.config import QWEN_API_PORT, settings_manager
from backend.core.qwen_manager import qwen_manager


def verify_openai_api_key(request: Request) -> None:
    cfg = settings_manager.get_public()
    if not cfg.get("qwen_api_require_key", True):
        return
    expected = (cfg.get("qwen_api_key") or "").strip()
    if not expected:
        return
    auth_header = request.headers.get("Authorization", "")
    candidate = ""
    if auth_header.lower().startswith("bearer "):
        candidate = auth_header[7:].strip()
    elif request.headers.get("api-key"):
        candidate = request.headers["api-key"].strip()

    if not candidate or not hmac.compare_digest(expected, candidate):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail={"error": {"message": "Invalid API Key for Qwen OpenAI Gateway", "type": "invalid_request_error"}},
        )


openai_router = APIRouter(prefix="/v1", dependencies=[Depends(verify_openai_api_key)])


class OpenAIChatRequest(BaseModel):
    model: str
    messages: List[Dict[str, Any]]
    stream: bool = False
    temperature: float = 0.7
    top_p: float = 0.9
    max_tokens: Optional[int] = 2048


def _is_safe_public_image_url(url: str) -> bool:
    """Block SSRF against loopback, cloud metadata (169.254.169.254), and RFC1918 private IPs."""
    try:
        parsed = urllib.parse.urlsplit(url)
        if parsed.scheme not in ("http", "https") or not parsed.hostname:
            return False
        host = parsed.hostname
        for info in socket.getaddrinfo(host, None):
            ip_str = info[4][0]
            ip_obj = ipaddress.ip_address(ip_str)
            if (
                ip_obj.is_loopback
                or ip_obj.is_private
                or ip_obj.is_link_local
                or ip_obj.is_multicast
                or ip_obj.is_reserved
            ):
                return False
        return True
    except Exception:
        return False


def _normalize_openai_messages(raw_messages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Convert standard OpenAI text & multimodal image_url messages into internal Qwen chat messages."""
    normalized: List[Dict[str, Any]] = []
    for msg in raw_messages:
        role = str(msg.get("role", "user"))
        content = msg.get("content", "")
        if isinstance(content, str):
            normalized.append({"role": role, "content": content})
            continue

        if isinstance(content, list):
            texts: List[str] = []
            images_b64: List[str] = []
            for part in content:
                if not isinstance(part, dict):
                    continue
                ptype = part.get("type")
                if ptype == "text":
                    texts.append(str(part.get("text", "")))
                elif ptype == "image_url":
                    img_info = part.get("image_url")
                    url_val = img_info.get("url", "") if isinstance(img_info, dict) else str(img_info or "")
                    if url_val.startswith("data:"):
                        images_b64.append(url_val.split(",", 1)[-1])
                    elif url_val.startswith(("http://", "https://")) and _is_safe_public_image_url(url_val):
                        try:
                            with httpx.Client(timeout=15.0, follow_redirects=False) as client:
                                r = client.get(url_val)
                                if r.status_code == 200 and len(r.content) <= 20 * 1024 * 1024:
                                    images_b64.append(base64.b64encode(r.content).decode("ascii"))
                        except Exception:
                            pass
            entry: Dict[str, Any] = {"role": role, "content": "\n".join(texts)}
            if images_b64:
                entry["images"] = images_b64
            normalized.append(entry)
    return normalized


@openai_router.get("/models")
def list_openai_models() -> Dict[str, Any]:
    now = int(time.time())
    installed = qwen_manager.list_models().get("installed", [])
    return {
        "object": "list",
        "data": [
            {
                "id": m["name"],
                "object": "model",
                "created": now,
                "owned_by": f"colab-qwen-{m['engine']}",
            }
            for m in installed
        ],
    }


@openai_router.post("/chat/completions")
def create_chat_completion(body: OpenAIChatRequest):
    messages = _normalize_openai_messages(body.messages)
    cmpl_id = f"chatcmpl-{uuid.uuid4().hex[:16]}"
    created = int(time.time())
    max_toks = body.max_tokens or 2048

    if not body.stream:
        content_parts: List[str] = []
        thinking_parts: List[str] = []
        try:
            for chunk in qwen_manager.stream_chat_chunks(
                model=body.model,
                messages=messages,
                temperature=body.temperature,
                top_p=body.top_p,
                max_tokens=max_toks,
            ):
                if chunk.get("thinking"):
                    thinking_parts.append(chunk["thinking"])
                if chunk.get("content"):
                    content_parts.append(chunk["content"])
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        msg_out: Dict[str, Any] = {
            "role": "assistant",
            "content": "".join(content_parts),
        }
        if thinking_parts:
            msg_out["reasoning_content"] = "".join(thinking_parts)

        return {
            "id": cmpl_id,
            "object": "chat.completion",
            "created": created,
            "model": body.model,
            "choices": [
                {
                    "index": 0,
                    "message": msg_out,
                    "finish_reason": "stop",
                }
            ],
            "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
        }

    def _sse_generator():
        try:
            for chunk in qwen_manager.stream_chat_chunks(
                model=body.model,
                messages=messages,
                temperature=body.temperature,
                top_p=body.top_p,
                max_tokens=max_toks,
            ):
                delta: Dict[str, Any] = {}
                if chunk.get("thinking"):
                    delta["reasoning_content"] = chunk["thinking"]
                if chunk.get("content"):
                    delta["content"] = chunk["content"]
                if not delta:
                    continue
                frame = {
                    "id": cmpl_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": body.model,
                    "choices": [{"index": 0, "delta": delta, "finish_reason": None}],
                }
                yield f"data: {json.dumps(frame, ensure_ascii=False)}\n\n"

            done_frame = {
                "id": cmpl_id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": body.model,
                "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
            }
            yield f"data: {json.dumps(done_frame, ensure_ascii=False)}\n\n"
            yield "data: [DONE]\n\n"
        except Exception as exc:
            err_frame = {"error": {"message": str(exc), "type": "server_error"}}
            yield f"data: {json.dumps(err_frame, ensure_ascii=False)}\n\n"
            yield "data: [DONE]\n\n"

    return StreamingResponse(_sse_generator(), media_type="text/event-stream")


# Isolated Public App for Port 8001 (ONLY exposes /v1/* and /health, NEVER exposing Hub Admin UI or Gallery!)
qwen_public_gateway_app = FastAPI(title="Colab Qwen OpenAI API Gateway", version="1.0.0")
qwen_public_gateway_app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
qwen_public_gateway_app.include_router(openai_router)


@qwen_public_gateway_app.get("/")
@qwen_public_gateway_app.get("/health")
def gateway_health() -> Dict[str, Any]:
    return {
        "service": "Colab Qwen Independent OpenAI API Gateway",
        "status": "online",
        "endpoints": ["/v1/models", "/v1/chat/completions"],
    }


_gateway_server: Optional[uvicorn.Server] = None
_gateway_lock = threading.Lock()


def start_isolated_openai_gateway_server() -> None:
    global _gateway_server
    with _gateway_lock:
        if _gateway_server is not None:
            return
        cfg = uvicorn.Config(
            qwen_public_gateway_app,
            host="0.0.0.0",
            port=QWEN_API_PORT,
            log_level="error",
        )
        server = uvicorn.Server(cfg)
        server.install_signal_handlers = lambda: None  # type: ignore[method-assign]
        _gateway_server = server
        threading.Thread(target=server.run, daemon=True).start()


def stop_isolated_openai_gateway_server() -> None:
    global _gateway_server
    with _gateway_lock:
        if _gateway_server is not None:
            _gateway_server.should_exit = True
            _gateway_server = None
