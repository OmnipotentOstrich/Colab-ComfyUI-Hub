"""
Isolated HuggingFace Transformers + PEFT LoRA Subprocess Worker.
Runs independently of both FastAPI Hub and ComfyUI so fine-tuned Safetensors / LoRA / Qwen2.5-VL models
can be loaded natively in bfloat16/fp16 and 100% evicted from GPU VRAM simply by terminating this worker.
"""

import argparse
import base64
import io
import json
import threading
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from PIL import Image
from pydantic import BaseModel
import uvicorn

worker_app = FastAPI(title="Qwen Native Transformers Worker")

_STATE: Dict[str, Any] = {
    "loaded": False,
    "model_name": None,
    "model_path": None,
    "adapter_path": None,
    "is_vision": False,
    "model": None,
    "tokenizer": None,
    "processor": None,
}


class LoadRequest(BaseModel):
    model_name: str
    model_path: str
    adapter_path: Optional[str] = None
    load_in_4bit: bool = False


class ChatRequest(BaseModel):
    messages: List[Dict[str, Any]]
    temperature: float = 0.7
    top_p: float = 0.9
    max_tokens: int = 2048
    stream: bool = True


def _decode_base64_image(b64_str: str) -> Image.Image:
    raw = b64_str.split(",", 1)[-1] if "," in b64_str else b64_str
    return Image.open(io.BytesIO(base64.b64decode(raw))).convert("RGB")


@worker_app.get("/health")
def health() -> Dict[str, Any]:
    vram_mb = 0
    try:
        import torch

        if torch.cuda.is_available():
            vram_mb = round(torch.cuda.memory_allocated() / (1024 ** 2))
    except Exception:
        pass
    return {
        "ok": True,
        "loaded": _STATE["loaded"],
        "model_name": _STATE["model_name"],
        "model_path": _STATE["model_path"],
        "adapter_path": _STATE["adapter_path"],
        "is_vision": _STATE["is_vision"],
        "vram_mb": vram_mb,
    }


@worker_app.post("/load")
def load_model(req: LoadRequest) -> Dict[str, Any]:
    if (
        _STATE["loaded"]
        and _STATE["model_path"] == req.model_path
        and _STATE["adapter_path"] == req.adapter_path
    ):
        _STATE["model_name"] = req.model_name
        return health()

    import gc
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    # Release previous model if switching
    _STATE["model"] = None
    _STATE["tokenizer"] = None
    _STATE["processor"] = None
    _STATE["loaded"] = False
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    dtype = (
        torch.bfloat16
        if (torch.cuda.is_available() and torch.cuda.is_bf16_supported())
        else (torch.float16 if torch.cuda.is_available() else torch.float32)
    )
    device_map = "auto" if torch.cuda.is_available() else "cpu"

    quant_kwargs: Dict[str, Any] = {}
    if req.load_in_4bit and torch.cuda.is_available():
        try:
            from transformers import BitsAndBytesConfig

            quant_kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=dtype,
                bnb_4bit_quant_type="nf4",
            )
        except Exception:
            pass

    cfg = AutoConfig.from_pretrained(req.model_path, trust_remote_code=True)
    arch_str = " ".join(getattr(cfg, "architectures", []) or []).lower()
    is_vl = "vl" in arch_str or "vision" in arch_str

    if is_vl:
        from transformers import AutoModelForVision2Seq, AutoProcessor

        processor = AutoProcessor.from_pretrained(req.model_path, trust_remote_code=True)
        model = AutoModelForVision2Seq.from_pretrained(
            req.model_path,
            torch_dtype=dtype,
            device_map=device_map,
            trust_remote_code=True,
            **quant_kwargs,
        )
        _STATE["processor"] = processor
        _STATE["tokenizer"] = getattr(processor, "tokenizer", None)
    else:
        tokenizer = AutoTokenizer.from_pretrained(req.model_path, trust_remote_code=True)
        model = AutoModelForCausalLM.from_pretrained(
            req.model_path,
            torch_dtype=dtype,
            device_map=device_map,
            trust_remote_code=True,
            **quant_kwargs,
        )
        _STATE["tokenizer"] = tokenizer

    if req.adapter_path:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, req.adapter_path)

    model.eval()
    _STATE["model"] = model
    _STATE["model_name"] = req.model_name
    _STATE["model_path"] = req.model_path
    _STATE["adapter_path"] = req.adapter_path
    _STATE["is_vision"] = is_vl
    _STATE["loaded"] = True
    return health()


@worker_app.post("/chat")
def chat(req: ChatRequest):
    if not _STATE["loaded"] or _STATE["model"] is None:
        raise HTTPException(status_code=400, detail="Transformers 模型尚未加载")

    import torch
    from transformers import TextIteratorStreamer

    model = _STATE["model"]
    tokenizer = _STATE["tokenizer"]
    processor = _STATE["processor"]
    is_vl = _STATE["is_vision"]

    if is_vl and processor is not None:
        pil_images: List[Image.Image] = []
        formatted_msgs = []
        for m in req.messages:
            imgs = m.get("images") or []
            content_list: List[Dict[str, Any]] = []
            for b64 in imgs:
                pil_images.append(_decode_base64_image(b64))
                content_list.append({"type": "image"})
            content_list.append({"type": "text", "text": str(m.get("content", ""))})
            formatted_msgs.append({"role": m.get("role", "user"), "content": content_list})

        prompt_text = processor.apply_chat_template(
            formatted_msgs, tokenize=False, add_generation_prompt=True
        )
        model_inputs = processor(
            text=[prompt_text],
            images=pil_images if pil_images else None,
            padding=True,
            return_tensors="pt",
        ).to(model.device)
    else:
        plain_msgs = [
            {"role": m.get("role", "user"), "content": str(m.get("content", ""))}
            for m in req.messages
        ]
        prompt_text = tokenizer.apply_chat_template(
            plain_msgs, tokenize=False, add_generation_prompt=True
        )
        model_inputs = tokenizer([prompt_text], return_tensors="pt").to(model.device)

    streamer = TextIteratorStreamer(tokenizer, skip_prompt=True, skip_special_tokens=True)
    do_sample = req.temperature > 0.01
    gen_kwargs: Dict[str, Any] = {
        **model_inputs,
        "max_new_tokens": max(16, min(req.max_tokens, 8192)),
        "streamer": streamer,
        "do_sample": do_sample,
    }
    if do_sample:
        gen_kwargs["temperature"] = req.temperature
        gen_kwargs["top_p"] = req.top_p

    def _run_generate() -> None:
        with torch.inference_mode():
            model.generate(**gen_kwargs)

    thread = threading.Thread(target=_run_generate, daemon=True)
    thread.start()

    if not req.stream:
        full_text = "".join(list(streamer))
        return {"content": full_text}

    def _event_stream():
        for piece in streamer:
            if piece:
                yield json.dumps({"content": piece}, ensure_ascii=False) + "\n"

    return StreamingResponse(_event_stream(), media_type="application/x-ndjson")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--port", type=int, default=11435)
    args = parser.parse_args()
    uvicorn.run(worker_app, host="127.0.0.1", port=args.port, log_level="warning")
