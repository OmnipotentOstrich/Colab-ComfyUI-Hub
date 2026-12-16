import base64
import copy
import json
import random
import struct
import threading
import time
import urllib.parse
import uuid
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

import httpx
import websockets.sync.client as ws_sync

from backend.core.config import COMFY_HOST, COMFY_PORT, PRESETS_DIR
from backend.core.downloader import download_manager
from backend.core.storage import storage_manager

COMMON_SAMPLERS = [
    "euler",
    "euler_ancestral",
    "dpmpp_2m",
    "dpmpp_2m_sde",
    "dpmpp_3m_sde",
    "heun",
    "ddim",
    "uni_pc",
    "lcm",
]

COMMON_SCHEDULERS = [
    "normal",
    "karras",
    "exponential",
    "sgm_uniform",
    "simple",
    "ddim_uniform",
    "beta",
]


def _trace_conditioning_sources(workflow: Dict[str, Any]) -> Tuple[Set[str], Set[str]]:
    """Trace graph links backward from sampler positive/negative inputs to identify prompt roles."""
    pos_roots: Set[str] = set()
    neg_roots: Set[str] = set()

    def _walk_back(link_val: Any, target_set: Set[str], depth: int = 0) -> None:
        if depth > 8 or not isinstance(link_val, list) or len(link_val) < 1:
            return
        src_id = str(link_val[0])
        if src_id in target_set:
            return
        node = workflow.get(src_id)
        if not isinstance(node, dict):
            return
        target_set.add(src_id)
        inputs = node.get("inputs", {})
        if isinstance(inputs, dict):
            for k in ("conditioning", "conditioning_1", "conditioning_2", "positive"):
                if k in inputs:
                    _walk_back(inputs[k], target_set, depth + 1)

    for _, node in workflow.items():
        if not isinstance(node, dict):
            continue
        inputs = node.get("inputs", {})
        if not isinstance(inputs, dict):
            continue
        if "positive" in inputs:
            _walk_back(inputs["positive"], pos_roots)
        if "negative" in inputs:
            _walk_back(inputs["negative"], neg_roots)
        # BasicGuider in Flux split workflows connects conditioning -> guider
        if node.get("class_type") == "BasicGuider" and "conditioning" in inputs:
            _walk_back(inputs["conditioning"], pos_roots)

    return pos_roots, neg_roots


def validate_and_extract_api_workflow(raw_data: Dict[str, Any]) -> Dict[str, Any]:
    """Validate uploaded JSON and distinguish API-format workflow from UI canvas format."""
    if not isinstance(raw_data, dict):
        raise ValueError("工作流 JSON 格式无效，根节点必须是 JSON 对象")

    if "nodes" in raw_data and "links" in raw_data and isinstance(raw_data["nodes"], list):
        raise ValueError(
            "检测到这是普通画布格式的 workflow.json！请在原生 ComfyUI 右上角设置中开启「Dev Mode (开发模式)」，"
            "然后点击「Save (API Format) / 保存为 API 格式」导出后再上传。"
        )

    wf = raw_data.get("workflow") if ("_hub_meta" in raw_data and isinstance(raw_data.get("workflow"), dict)) else raw_data
    if not isinstance(wf, dict) or not wf:
        raise ValueError("未在 JSON 中找到有效的节点定义")

    valid_nodes = [
        k for k, v in wf.items() if isinstance(v, dict) and "class_type" in v and isinstance(v.get("inputs"), dict)
    ]
    if not valid_nodes:
        raise ValueError("JSON 中未检测到包含 class_type 与 inputs 的 ComfyUI API 节点")

    return wf


def parse_workflow_fields(workflow: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Automatically extract user-friendly form controls from any ComfyUI API-format workflow."""
    pos_nodes, neg_nodes = _trace_conditioning_sources(workflow)
    installed = download_manager.list_installed_models()
    models_by_subdir: Dict[str, List[str]] = {}
    for m in installed:
        sub = m["subdir"]
        fname = m["filename"]
        if fname not in models_by_subdir.setdefault(sub, []):
            models_by_subdir[sub].append(fname)

    fields: List[Dict[str, Any]] = []

    def _add_field(
        node_id: str,
        node_title: str,
        class_type: str,
        input_key: str,
        label: str,
        field_type: str,
        default_val: Any,
        group: str = "general",
        order: int = 50,
        exposed: bool = True,
        **extra: Any,
    ) -> None:
        # Skip linked inputs (arrays like ["4", 0])
        if isinstance(default_val, (list, dict)) or default_val is None:
            return
        fields.append(
            {
                "key": f"{node_id}.{input_key}",
                "node_id": str(node_id),
                "node_title": node_title,
                "class_type": class_type,
                "input_key": input_key,
                "label": label,
                "field_type": field_type,  # textarea | text | integer | float | seed | select | model_select | image | boolean
                "default": default_val,
                "group": group,  # prompt | media | model | canvas | sampler | custom
                "order": order,
                "exposed": exposed,
                **extra,
            }
        )

    for node_id, node in workflow.items():
        if not isinstance(node, dict):
            continue
        ctype = str(node.get("class_type", ""))
        inputs = node.get("inputs", {})
        if not isinstance(inputs, dict):
            continue
        meta = node.get("_meta") if isinstance(node.get("_meta"), dict) else {}
        title = str(meta.get("title") or ctype)

        # 1. Text / Prompt Encoders
        if ctype in ("CLIPTextEncode", "CLIPTextEncodeSDXL", "CLIPTextEncodeFlux", "PrimitiveStringMultiline"):
            for text_key in ("text", "text_g", "clip_l", "t5xxl", "value"):
                if text_key in inputs and isinstance(inputs[text_key], str):
                    if str(node_id) in pos_nodes:
                        lbl = "正向提示词 (Positive Prompt)" if text_key in ("text", "t5xxl", "value") else f"正向提示词 ({text_key})"
                        ord_num = 10
                    elif str(node_id) in neg_nodes:
                        lbl = "负向提示词 (Negative Prompt)"
                        ord_num = 15
                    else:
                        lbl = f"{title} ({text_key})"
                        ord_num = 18
                    _add_field(node_id, title, ctype, text_key, lbl, "textarea", inputs[text_key], group="prompt", order=ord_num)

        # 2. Image Loaders
        elif ctype in ("LoadImage", "LoadImageMask"):
            if "image" in inputs:
                _add_field(node_id, title, ctype, "image", f"{title} (上传参考图)", "image", inputs["image"], group="media", order=20)

        # 3. Model / LoRA / VAE Loaders
        elif ctype in ("CheckpointLoaderSimple", "ImageOnlyCheckpointLoader"):
            if "ckpt_name" in inputs:
                opts = list(models_by_subdir.get("checkpoints", []))
                cur = inputs["ckpt_name"]
                if isinstance(cur, str) and cur and cur not in opts:
                    opts.insert(0, cur)
                _add_field(
                    node_id,
                    title,
                    ctype,
                    "ckpt_name",
                    f"{title}",
                    "model_select",
                    cur,
                    group="model",
                    order=25,
                    model_subdir="checkpoints",
                    options=opts,
                )

        elif ctype in ("UNETLoader", "UnetLoaderGGUF"):
            if "unet_name" in inputs:
                opts = []
                for cand in [*models_by_subdir.get("diffusion_models", []), *models_by_subdir.get("unet", [])]:
                    if cand not in opts:
                        opts.append(cand)
                cur = inputs["unet_name"]
                if isinstance(cur, str) and cur and cur not in opts:
                    opts.insert(0, cur)
                _add_field(
                    node_id,
                    title,
                    ctype,
                    "unet_name",
                    f"{title} (diffusion_models / unet)",
                    "model_select",
                    cur,
                    group="model",
                    order=26,
                    model_subdir="diffusion_models",
                    options=opts,
                )

        elif ctype in ("CLIPLoader", "DualCLIPLoader", "TripleCLIPLoader", "CLIPLoaderGGUF", "DualCLIPLoaderGGUF"):
            clip_opts = []
            for cand in [*models_by_subdir.get("text_encoders", []), *models_by_subdir.get("clip", [])]:
                if cand not in clip_opts:
                    clip_opts.append(cand)
            for ck in ("clip_name", "clip_name1", "clip_name2", "clip_name3"):
                if ck in inputs:
                    cur = inputs[ck]
                    local_opts = list(clip_opts)
                    if isinstance(cur, str) and cur and cur not in local_opts:
                        local_opts.insert(0, cur)
                    _add_field(
                        node_id,
                        title,
                        ctype,
                        ck,
                        f"{title} ({ck})",
                        "model_select",
                        cur,
                        group="model",
                        order=27,
                        model_subdir="text_encoders",
                        options=local_opts,
                    )

        elif ctype in ("LoraLoader", "LoraLoaderModelOnly"):
            if "lora_name" in inputs:
                opts = list(models_by_subdir.get("loras", []))
                cur = inputs["lora_name"]
                if isinstance(cur, str) and cur and cur not in opts:
                    opts.insert(0, cur)
                _add_field(
                    node_id,
                    title,
                    ctype,
                    "lora_name",
                    f"{title} (LoRA 模型)",
                    "model_select",
                    cur,
                    group="model",
                    order=28,
                    model_subdir="loras",
                    options=opts,
                )
            if "strength_model" in inputs:
                _add_field(
                    node_id,
                    title,
                    ctype,
                    "strength_model",
                    f"{title} 权重",
                    "float",
                    inputs["strength_model"],
                    group="model",
                    order=29,
                    min=-2.0,
                    max=2.0,
                    step=0.05,
                )

        elif ctype == "VAELoader" and "vae_name" in inputs:
            opts = list(models_by_subdir.get("vae", []))
            cur = inputs["vae_name"]
            if isinstance(cur, str) and cur and cur not in opts:
                opts.insert(0, cur)
            _add_field(
                node_id,
                title,
                ctype,
                "vae_name",
                f"{title} (VAE)",
                "model_select",
                cur,
                group="model",
                order=30,
                model_subdir="vae",
                options=opts,
            )

        # 4. Latent Resolution / Batch Size
        elif ctype in ("EmptyLatentImage", "EmptySD3LatentImage", "EmptyHunyuanLatentVideo", "EmptyMochiLatentVideo"):
            if "width" in inputs:
                _add_field(node_id, title, ctype, "width", "画面宽度 (Width)", "integer", inputs["width"], group="canvas", order=35, min=256, max=2048, step=64)
            if "height" in inputs:
                _add_field(node_id, title, ctype, "height", "画面高度 (Height)", "integer", inputs["height"], group="canvas", order=36, min=256, max=2048, step=64)
            if "length" in inputs:
                _add_field(node_id, title, ctype, "length", "视频帧数 (Length)", "integer", inputs["length"], group="canvas", order=37, min=1, max=241, step=4)
            if "batch_size" in inputs:
                _add_field(node_id, title, ctype, "batch_size", "单批张数 (Batch Size)", "integer", inputs["batch_size"], group="canvas", order=38, min=1, max=8, step=1)

        # 5. Samplers / Schedulers / Guidance
        elif ctype in ("KSampler", "KSamplerAdvanced", "RandomNoise", "BasicScheduler", "FluxGuidance"):
            for seed_key in ("seed", "noise_seed"):
                if seed_key in inputs:
                    _add_field(node_id, title, ctype, seed_key, "随机种子 (Seed)", "seed", inputs[seed_key], group="sampler", order=40)
            if "steps" in inputs:
                _add_field(node_id, title, ctype, "steps", "采样步数 (Steps)", "integer", inputs["steps"], group="sampler", order=41, min=1, max=100, step=1)
            if "cfg" in inputs:
                _add_field(node_id, title, ctype, "cfg", "提示词引导系数 (CFG)", "float", inputs["cfg"], group="sampler", order=42, min=1.0, max=25.0, step=0.5)
            if "guidance" in inputs:
                _add_field(node_id, title, ctype, "guidance", "Flux 引导强度 (Guidance)", "float", inputs["guidance"], group="sampler", order=42, min=1.0, max=10.0, step=0.1)
            if "denoise" in inputs:
                _add_field(node_id, title, ctype, "denoise", "重绘幅度 (Denoise)", "float", inputs["denoise"], group="sampler", order=43, min=0.0, max=1.0, step=0.01)
            if "sampler_name" in inputs:
                cur_s = inputs["sampler_name"]
                s_opts = list(COMMON_SAMPLERS)
                if isinstance(cur_s, str) and cur_s not in s_opts:
                    s_opts.insert(0, cur_s)
                _add_field(node_id, title, ctype, "sampler_name", "采样器 (Sampler)", "select", cur_s, group="sampler", order=44, options=s_opts)
            if "scheduler" in inputs:
                cur_sch = inputs["scheduler"]
                sch_opts = list(COMMON_SCHEDULERS)
                if isinstance(cur_sch, str) and cur_sch not in sch_opts:
                    sch_opts.insert(0, cur_sch)
                _add_field(node_id, title, ctype, "scheduler", "调度器 (Scheduler)", "select", cur_sch, group="sampler", order=45, options=sch_opts)

    # 6. Universal fallback scan: discover primitive inputs on custom / unrecognized nodes (unexposed by default so user can opt-in!)
    seen_keys = {f["key"] for f in fields}
    for node_id, node in workflow.items():
        if not isinstance(node, dict):
            continue
        ctype = str(node.get("class_type", ""))
        inputs = node.get("inputs", {})
        if not isinstance(inputs, dict):
            continue
        meta = node.get("_meta") if isinstance(node.get("_meta"), dict) else {}
        title = str(meta.get("title") or ctype)
        for ik, iv in inputs.items():
            ckey = f"{node_id}.{ik}"
            if ckey in seen_keys or isinstance(iv, (list, dict)) or iv is None:
                continue
            if isinstance(iv, bool):
                ftype = "boolean"
            elif isinstance(iv, int):
                ftype = "seed" if ik in ("seed", "noise_seed") else "integer"
            elif isinstance(iv, float):
                ftype = "float"
            elif isinstance(iv, str):
                if ik == "image" and "image" in ctype.lower() and "load" in ctype.lower():
                    ftype = "image"
                elif len(iv) > 60 or "\n" in iv or any(w in ik.lower() for w in ("prompt", "text", "caption")):
                    ftype = "textarea"
                else:
                    ftype = "text"
            else:
                continue
            _add_field(
                node_id,
                title,
                ctype,
                ik,
                f"{title} · {ik}",
                ftype,
                iv,
                group="custom",
                order=85,
                exposed=False,
            )

    fields.sort(key=lambda f: (f["order"], f["node_id"], f["input_key"]))
    return fields


class QuickStudioEngine:
    """Manages Quick Studio workflow templates, custom API JSON apps, and local ComfyUI :8188 execution & progress."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._client_id: str = f"colab-hub-{uuid.uuid4().hex[:8]}"
        self._jobs: Dict[str, Dict[str, Any]] = {}
        self._subscribers: List[Callable[[Dict[str, Any]], None]] = []

    def subscribe_events(self, cb: Callable[[Dict[str, Any]], None]) -> Callable[[], None]:
        with self._lock:
            self._subscribers.append(cb)

        def _unsub() -> None:
            with self._lock:
                if cb in self._subscribers:
                    self._subscribers.remove(cb)

        return _unsub

    def _emit(self, payload: Dict[str, Any]) -> None:
        with self._lock:
            subs = list(self._subscribers)
        for cb in subs:
            try:
                cb(payload)
            except Exception:
                pass

    def list_apps(self) -> List[Dict[str, Any]]:
        apps: List[Dict[str, Any]] = []
        # 1. Built-in templates
        builtin_dir = PRESETS_DIR / "workflows"
        if builtin_dir.exists():
            for fp in sorted(builtin_dir.glob("*.json")):
                try:
                    raw = json.loads(fp.read_text(encoding="utf-8"))
                    meta = raw.get("_hub_meta", {})
                    wf = validate_and_extract_api_workflow(raw)
                    apps.append(
                        {
                            "id": meta.get("id") or fp.stem,
                            "name": meta.get("name") or fp.stem,
                            "description": meta.get("description") or "内置标准生图模板",
                            "builtin": True,
                            "fields": meta.get("custom_fields") or parse_workflow_fields(wf),
                            "node_count": len(wf),
                        }
                    )
                except Exception:
                    pass

        # 2. User-saved Quick Apps (persisted on Google Drive when mounted)
        user_dir = storage_manager.get_quick_apps_dir()
        if user_dir.exists():
            for fp in sorted(user_dir.glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True):
                try:
                    raw = json.loads(fp.read_text(encoding="utf-8"))
                    meta = raw.get("_hub_meta", {})
                    wf = validate_and_extract_api_workflow(raw)
                    parsed_fields = parse_workflow_fields(wf)
                    # Merge custom field labels/visibility if saved by user
                    saved_overrides = {f["key"]: f for f in meta.get("custom_fields", []) if isinstance(f, dict) and "key" in f}
                    if saved_overrides:
                        for pf in parsed_fields:
                            ov = saved_overrides.get(pf["key"])
                            if ov:
                                pf["label"] = ov.get("label", pf["label"])
                                pf["exposed"] = ov.get("exposed", True)
                                if "default" in ov:
                                    pf["default"] = ov["default"]
                    apps.append(
                        {
                            "id": meta.get("id") or fp.stem,
                            "name": meta.get("name") or fp.stem,
                            "description": meta.get("description") or "自定义导入的快捷工作流应用",
                            "builtin": False,
                            "fields": parsed_fields,
                            "node_count": len(wf),
                        }
                    )
                except Exception:
                    pass
        return apps

    def _load_app_workflow(self, app_id: str) -> Dict[str, Any]:
        for folder in [PRESETS_DIR / "workflows", storage_manager.get_quick_apps_dir()]:
            if not folder.exists():
                continue
            for fp in folder.glob("*.json"):
                try:
                    raw = json.loads(fp.read_text(encoding="utf-8"))
                    meta = raw.get("_hub_meta", {})
                    cid = meta.get("id") or fp.stem
                    if cid == app_id:
                        return validate_and_extract_api_workflow(raw)
                except Exception:
                    pass
        raise FileNotFoundError(f"未找到快捷工作流模板: {app_id}")

    def parse_raw_json(self, raw_json: Dict[str, Any]) -> Dict[str, Any]:
        wf = validate_and_extract_api_workflow(raw_json)
        fields = parse_workflow_fields(wf)
        return {
            "node_count": len(wf),
            "fields": fields,
            "workflow": wf,
        }

    def save_custom_app(
        self,
        name: str,
        description: str,
        workflow_data: Dict[str, Any],
        custom_fields: Optional[List[Dict[str, Any]]] = None,
        app_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        wf = validate_and_extract_api_workflow(workflow_data)
        cid = app_id or f"app_{uuid.uuid4().hex[:8]}"
        safe_id = "".join(ch for ch in cid if ch.isalnum() or ch in ("_", "-")) or f"app_{int(time.time())}"

        payload = {
            "_hub_meta": {
                "id": safe_id,
                "name": name.strip() or "未命名快捷应用",
                "description": description.strip() or "由 API JSON 创建的自定义生图面板",
                "builtin": False,
                "updated_at": time.time(),
                "custom_fields": custom_fields or [],
            },
            "workflow": wf,
        }
        target_file = storage_manager.get_quick_apps_dir() / f"{safe_id}.json"
        target_file.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        merged_fields = parse_workflow_fields(wf)
        saved_overrides = {f["key"]: f for f in (custom_fields or []) if isinstance(f, dict) and "key" in f}
        if saved_overrides:
            for pf in merged_fields:
                ov = saved_overrides.get(pf["key"])
                if ov:
                    pf["label"] = ov.get("label", pf["label"])
                    pf["exposed"] = ov.get("exposed", pf["exposed"])
                    if "default" in ov:
                        pf["default"] = ov["default"]
        return {
            "id": safe_id,
            "name": payload["_hub_meta"]["name"],
            "description": payload["_hub_meta"]["description"],
            "builtin": False,
            "fields": merged_fields,
            "node_count": len(wf),
        }

    def delete_custom_app(self, app_id: str) -> bool:
        safe_id = Path(app_id).name
        target = storage_manager.get_quick_apps_dir() / f"{safe_id}.json"
        if target.exists():
            target.unlink()
            return True
        return False

    def upload_reference_image(self, filename: str, content: bytes) -> Dict[str, Any]:
        safe_name = f"{int(time.time())}_{Path(filename).name}"
        # Always write to local ComfyUI input dir first so it exists even before/across ComfyUI restarts
        input_dir = storage_manager.get_input_dir()
        dest = input_dir / safe_name
        dest.write_bytes(content)

        # Also attempt ComfyUI /upload/image endpoint if ComfyUI is currently running
        comfy_url = f"http://{COMFY_HOST}:{COMFY_PORT}/upload/image"
        try:
            with httpx.Client(timeout=10.0, trust_env=False) as client:
                resp = client.post(
                    comfy_url,
                    files={"image": (safe_name, content, "application/octet-stream")},
                    data={"overwrite": "true"},
                )
                if resp.status_code == 200:
                    j = resp.json()
                    return {"name": j.get("name", safe_name), "subfolder": j.get("subfolder", "")}
        except Exception:
            pass
        return {"name": safe_name, "subfolder": ""}

    def execute_workflow(
        self,
        app_id: Optional[str] = None,
        raw_workflow: Optional[Dict[str, Any]] = None,
        overrides: Optional[Dict[str, Any]] = None,
        randomize_seed: bool = False,
    ) -> Dict[str, Any]:
        if raw_workflow:
            wf = copy.deepcopy(validate_and_extract_api_workflow(raw_workflow))
        elif app_id:
            wf = copy.deepcopy(self._load_app_workflow(app_id))
        else:
            raise ValueError("必须指定 app_id 或提供 workflow JSON")

        # Apply form overrides ("nodeId.inputKey": value)
        for compound_key, val in (overrides or {}).items():
            if "." not in compound_key:
                continue
            nid, ikey = compound_key.split(".", 1)
            if nid in wf and isinstance(wf[nid].get("inputs"), dict) and ikey in wf[nid]["inputs"]:
                orig = wf[nid]["inputs"][ikey]
                if isinstance(orig, bool):
                    wf[nid]["inputs"][ikey] = bool(val)
                elif isinstance(orig, int):
                    try:
                        wf[nid]["inputs"][ikey] = int(float(val))
                    except (ValueError, TypeError):
                        pass
                elif isinstance(orig, float):
                    try:
                        wf[nid]["inputs"][ikey] = float(val)
                    except (ValueError, TypeError):
                        pass
                else:
                    wf[nid]["inputs"][ikey] = val

        used_seeds: Dict[str, int] = {}
        if randomize_seed:
            for nid, node in wf.items():
                inputs = node.get("inputs", {})
                if isinstance(inputs, dict):
                    for sk in ("seed", "noise_seed"):
                        if sk in inputs and isinstance(inputs[sk], (int, float)):
                            new_seed = random.randint(1, 2**50)
                            inputs[sk] = new_seed
                            used_seeds[f"{nid}.{sk}"] = new_seed

        # Submit to local ComfyUI
        prompt_url = f"http://{COMFY_HOST}:{COMFY_PORT}/prompt"
        client_id = f"{self._client_id}-{uuid.uuid4().hex[:6]}"
        try:
            with httpx.Client(timeout=15.0, trust_env=False) as client:
                resp = client.post(prompt_url, json={"prompt": wf, "client_id": client_id})
        except httpx.RequestError as exc:
            raise RuntimeError(f"无法连接本地 ComfyUI 服务 (:{COMFY_PORT})，请先在控制台启动 ComfyUI！({exc})") from exc

        if resp.status_code != 200:
            detail = resp.text
            try:
                err_json = resp.json()
                detail = json.dumps(err_json, ensure_ascii=False)
            except Exception:
                pass
            raise RuntimeError(f"ComfyUI 拒绝执行该工作流 (可能是模型未下载或缺失插件节点): {detail}")

        res_data = resp.json()
        prompt_id = res_data["prompt_id"]
        job = {
            "prompt_id": prompt_id,
            "status": "queued",  # queued | running | completed | error
            "progress": 0.0,
            "step": 0,
            "max_steps": 0,
            "current_node": None,
            "current_node_title": "等待队列调度...",
            "used_seeds": used_seeds,
            "live_preview": None,
            "outputs": [],
            "error": None,
            "started_at": time.time(),
        }
        with self._lock:
            self._jobs[prompt_id] = job

        threading.Thread(
            target=self._track_job_execution,
            args=(prompt_id, client_id, wf),
            daemon=True,
        ).start()
        return job

    def _track_job_execution(self, prompt_id: str, client_id: str, wf: Dict[str, Any]) -> None:
        ws_url = f"ws://{COMFY_HOST}:{COMFY_PORT}/ws?clientId={urllib.parse.quote(client_id)}"
        job = self._jobs[prompt_id]
        try:
            with ws_sync.connect(ws_url, open_timeout=5, close_timeout=2) as ws:
                while True:
                    try:
                        msg = ws.recv(timeout=2.0)
                    except TimeoutError:
                        # Check history fallback in case prompt finished rapidly before/between messages
                        if self._collect_history_outputs(prompt_id, job):
                            break
                        continue

                    if isinstance(msg, bytes):
                        # Decode ComfyUI binary latent preview frame (Event 1 = PREVIEW_IMAGE, Event 4 = PREVIEW_IMAGE_WITH_METADATA)
                        now_ts = time.time()
                        if len(msg) > 8 and now_ts - float(job.get("_last_preview_ts") or 0) >= 0.25:
                            try:
                                ev_type = struct.unpack(">I", msg[:4])[0]
                                img_bytes: Optional[bytes] = None
                                mime = "image/jpeg"
                                if ev_type == 1:
                                    fmt_code = struct.unpack(">I", msg[4:8])[0]
                                    mime = "image/png" if fmt_code == 2 else "image/jpeg"
                                    img_bytes = msg[8:]
                                elif ev_type == 4:
                                    meta_len = struct.unpack(">I", msg[4:8])[0]
                                    if 8 + meta_len < len(msg):
                                        try:
                                            meta_obj = json.loads(msg[8 : 8 + meta_len].decode("utf-8", "ignore"))
                                            if isinstance(meta_obj, dict) and meta_obj.get("image_type"):
                                                mime = str(meta_obj["image_type"])
                                        except Exception:
                                            pass
                                        img_bytes = msg[8 + meta_len :]
                                if img_bytes:
                                    b64 = base64.b64encode(img_bytes).decode("ascii")
                                    job["_last_preview_ts"] = now_ts
                                    job["live_preview"] = f"data:{mime};base64,{b64}"
                                    emit_copy = {k: v for k, v in job.items() if not k.startswith("_")}
                                    self._emit({"type": "studio_job", "job": emit_copy})
                            except Exception:
                                pass
                        continue

                    data = json.loads(msg)
                    mtype = data.get("type")
                    mdata = data.get("data", {})

                    if mtype == "execution_start" and mdata.get("prompt_id") == prompt_id:
                        job["status"] = "running"
                        job["current_node_title"] = "开始执行工作流..."
                        self._emit({"type": "studio_job", "job": {k: v for k, v in job.items() if not k.startswith("_")}})

                    elif mtype == "executing" and mdata.get("prompt_id") == prompt_id:
                        nid = mdata.get("node")
                        if nid is None:
                            # Execution finished!
                            self._collect_history_outputs(prompt_id, job)
                            job["status"] = "completed"
                            job["progress"] = 100.0
                            job["live_preview"] = None
                            job["current_node_title"] = "生成完成"
                            self._emit({"type": "studio_job", "job": {k: v for k, v in job.items() if not k.startswith("_")}})
                            break
                        else:
                            job["status"] = "running"
                            job["current_node"] = str(nid)
                            node_obj = wf.get(str(nid), {})
                            ntitle = (node_obj.get("_meta") or {}).get("title") or node_obj.get("class_type") or f"Node {nid}"
                            job["current_node_title"] = f"正在执行: {ntitle}"
                            self._emit({"type": "studio_job", "job": {k: v for k, v in job.items() if not k.startswith("_")}})

                    elif mtype == "progress" and (not mdata.get("prompt_id") or mdata.get("prompt_id") == prompt_id):
                        val = int(mdata.get("value", 0))
                        mx = int(mdata.get("max", 1))
                        job["status"] = "running"
                        job["step"] = val
                        job["max_steps"] = mx
                        job["progress"] = round(val / mx * 100.0, 1) if mx > 0 else 0.0
                        self._emit({"type": "studio_job", "job": {k: v for k, v in job.items() if not k.startswith("_")}})

                    elif mtype == "execution_error" and mdata.get("prompt_id") == prompt_id:
                        job["status"] = "error"
                        job["live_preview"] = None
                        job["error"] = mdata.get("exception_message") or "节点执行异常"
                        job["current_node_title"] = "执行出错"
                        self._emit({"type": "studio_job", "job": {k: v for k, v in job.items() if not k.startswith("_")}})
                        break
        except Exception as exc:
            # Fallback history poll
            for _ in range(30):
                if self._collect_history_outputs(prompt_id, job):
                    job["status"] = "completed"
                    job["progress"] = 100.0
                    self._emit({"type": "studio_job", "job": dict(job)})
                    return
                time.sleep(1.5)
            job["status"] = "error"
            job["error"] = f"监听生图状态中断: {exc}"
            self._emit({"type": "studio_job", "job": dict(job)})

    def _collect_history_outputs(self, prompt_id: str, job: Dict[str, Any]) -> bool:
        hist_url = f"http://{COMFY_HOST}:{COMFY_PORT}/history/{prompt_id}"
        try:
            with httpx.Client(timeout=5.0, trust_env=False) as client:
                resp = client.get(hist_url)
                if resp.status_code != 200:
                    return False
                body = resp.json()
                if prompt_id not in body:
                    return False
                entry = body[prompt_id]
                status_info = entry.get("status", {})
                if status_info.get("status_str") == "error":
                    job["status"] = "error"
                    job["error"] = "ComfyUI 执行报错，请检查实时日志"
                    return True

                outputs_map = entry.get("outputs", {})
                collected: List[Dict[str, Any]] = []
                for _, node_out in outputs_map.items():
                    for media_key in ("images", "gifs", "videos"):
                        for item in node_out.get(media_key, []):
                            fname = item.get("filename")
                            sub = item.get("subfolder", "")
                            ftype = item.get("type", "output")
                            if fname:
                                rel = f"{sub}/{fname}".strip("/") if sub else fname
                                collected.append(
                                    {
                                        "filename": fname,
                                        "subfolder": sub,
                                        "rel_path": rel,
                                        "storage_type": ftype,
                                        "preview_url": f"/api/studio/view?filename={urllib.parse.quote(fname)}&subfolder={urllib.parse.quote(sub)}&type={urllib.parse.quote(ftype)}",
                                    }
                                )
                job["outputs"] = collected
                job["status"] = "completed"
                job["progress"] = 100.0
                return True
        except Exception:
            return False

    def get_job(self, prompt_id: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            j = self._jobs.get(prompt_id)
            return {k: v for k, v in j.items() if not k.startswith("_")} if j else None

    def interrupt(self) -> bool:
        try:
            with httpx.Client(timeout=5.0, trust_env=False) as client:
                resp = client.post(f"http://{COMFY_HOST}:{COMFY_PORT}/interrupt")
                return resp.status_code == 200
        except Exception:
            return False


studio_engine = QuickStudioEngine()
