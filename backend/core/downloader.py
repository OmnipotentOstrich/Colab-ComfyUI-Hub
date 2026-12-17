import json
import os
import re
import shutil
import subprocess
import threading
import time
import urllib.parse
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import httpx

from backend.core.config import COMFY_DIR, PRESETS_DIR, settings_manager
from backend.core.download_auth import download_headers, safe_for_aria2, trusted_origin
from backend.core.storage import sanitize_model_subdir, storage_manager

ARIA2_PROGRESS_RE = re.compile(
    r"\[#[0-9a-fA-F]+\s+([0-9.]+[A-Za-z]+)/([0-9.]+[A-Za-z]+)\((\d+)%\).*?DL:([0-9.]+[A-Za-z]+)(?:\s+ETA:([0-9A-Za-z]+))?\]"
)
CONTENT_DISPOSITION_FILENAME_RE = re.compile(r'filename\*?=(?:UTF-8\'\')?"?([^";\r\n]+)"?', re.IGNORECASE)
MODEL_EXTENSIONS = {".safetensors", ".ckpt", ".pt", ".pth", ".bin", ".gguf", ".onnx", ".sft"}


def parse_hf_repo_tree_url(url: str) -> Optional[Tuple[str, str, str]]:
    """
    Detect if a URL points to a whole HuggingFace model repository rather than a single file
    (e.g. https://huggingface.co/MiaoshouAI/Florence-2-base-PromptGen-v2.0 or .../tree/main).
    Returns (owner, repo, branch) or None.
    """
    parsed = urllib.parse.urlsplit(url.strip())
    if parsed.netloc.lower() not in ("huggingface.co", "www.huggingface.co", "hf-mirror.com"):
        return None
    parts = [p for p in parsed.path.strip("/").split("/") if p]
    if len(parts) == 2 and parts[0] not in ("datasets", "spaces", "docs", "settings"):
        return parts[0], parts[1], "main"
    if len(parts) == 4 and parts[2] == "tree":
        return parts[0], parts[1], parts[3]
    return None


def normalize_download_url(url: str) -> str:
    """Convert HuggingFace /blob/ webpage URLs to /resolve/ direct file URLs automatically."""
    cleaned = url.strip()
    if "huggingface.co/" in cleaned and "/blob/" in cleaned:
        cleaned = cleaned.replace("/blob/", "/resolve/", 1)
    return cleaned


class DownloadTask:
    def __init__(
        self,
        url: str,
        subdir: str,
        filename: Optional[str] = None,
        target_location: str = "local",
        title: Optional[str] = None,
        preset_id: Optional[str] = None,
    ) -> None:
        self.id: str = uuid.uuid4().hex[:10]
        self.url: str = normalize_download_url(url)
        self.subdir: str = sanitize_model_subdir(subdir or "checkpoints")
        self.filename: str = (filename or "").strip()
        self.target_location: str = "gdrive" if (target_location == "gdrive" and settings_manager.gdrive_available) else "local"
        self.title: str = title or self.filename or self.url.split("/")[-1].split("?")[0] or "模型下载任务"
        self.preset_id: Optional[str] = preset_id

        self.status: str = "queued"  # queued | downloading | completed | error | cancelled
        self.progress: float = 0.0
        self.downloaded_text: str = "0 B"
        self.total_text: str = "未知"
        self.speed_text: str = "0 B/s"
        self.eta_text: str = "--"
        self.engine: str = "aria2c" if shutil.which("aria2c") else "httpx"
        self.error: Optional[str] = None
        self.dest_path: Optional[str] = None
        self.created_at: float = time.time()
        self.finished_at: Optional[float] = None

        self._cancel_flag: bool = False
        self._process: Optional[subprocess.Popen] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id,
            "title": self.title,
            "url": self.url,
            "subdir": self.subdir,
            "filename": self.filename,
            "target_location": self.target_location,
            "preset_id": self.preset_id,
            "status": self.status,
            "progress": round(self.progress, 1),
            "downloaded_text": self.downloaded_text,
            "total_text": self.total_text,
            "speed_text": self.speed_text,
            "eta_text": self.eta_text,
            "engine": self.engine,
            "error": self.error,
            "dest_path": self.dest_path,
            "created_at": self.created_at,
            "finished_at": self.finished_at,
        }


class ModelDownloadManager:
    """aria2c 16-thread downloader (with httpx resume fallback), supporting HF & Civitai tokens and preset catalogs."""

    def __init__(self, max_concurrent: int = 2) -> None:
        self._lock = threading.RLock()
        self._tasks: Dict[str, DownloadTask] = {}
        self._task_order: List[str] = []
        self._semaphore = threading.Semaphore(max_concurrent)

    def _custom_presets_path(self) -> Path:
        if settings_manager.gdrive_available:
            cfg_dir = settings_manager.gdrive_hub_dir / "config"
            cfg_dir.mkdir(parents=True, exist_ok=True)
            return cfg_dir / "custom_models.json"
        return COMFY_DIR.parent / ".comfy_hub" / "custom_models.json"

    def _model_sources_path(self) -> Path:
        if settings_manager.gdrive_available:
            cfg_dir = settings_manager.gdrive_hub_dir / "config"
            cfg_dir.mkdir(parents=True, exist_ok=True)
            return cfg_dir / "model_sources.json"
        p = COMFY_DIR.parent / ".comfy_hub"
        p.mkdir(parents=True, exist_ok=True)
        return p / "model_sources.json"

    def _load_model_sources(self) -> Dict[str, str]:
        merged: Dict[str, str] = {}
        local_p = COMFY_DIR.parent / ".comfy_hub" / "model_sources.json"
        for cand in [local_p, self._model_sources_path()]:
            if cand.exists():
                try:
                    raw = json.loads(cand.read_text(encoding="utf-8"))
                    if isinstance(raw, dict):
                        for k, v in raw.items():
                            if isinstance(k, str) and isinstance(v, str) and v.startswith(("http://", "https://")):
                                merged[k] = v
                except Exception:
                    pass
        return merged

    def _record_model_source(self, subdir: str, filename: str, url: str) -> None:
        clean_url = normalize_download_url((url or "").strip())
        if not clean_url.startswith(("http://", "https://")):
            return
        clean_sub = sanitize_model_subdir(subdir)
        clean_fname = filename.replace("/ (完整模型目录)", "").strip("/")
        if not clean_fname:
            return
        with self._lock:
            sources = self._load_model_sources()
            sources[f"{clean_sub}/{clean_fname}"] = clean_url
            sources[Path(clean_fname).name] = clean_url
            payload = json.dumps(sources, ensure_ascii=False, indent=2)
            target = self._model_sources_path()
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(payload, encoding="utf-8")

    def resolve_huggingface_url(self, subdir: str, clean_fname: str, src_path: Path) -> Optional[str]:
        """
        Resolve direct HuggingFace download URL for a Google Drive model:
          1. Persistent model_sources.json (recorded on initial download or manual binding)
          2. Built-in presets/models.json & user custom_models.json
          3. HF repo directory config.json (_name_or_path)
          4. Automatic HuggingFace full-text & repo search verified by exact filename + exact byte size!
        """
        base_name = Path(clean_fname).name
        sources = self._load_model_sources()
        for key in (f"{subdir}/{clean_fname}", clean_fname, base_name):
            if key in sources:
                return sources[key]

        # 2. Check built-in & custom presets
        presets_cat = self.load_presets().get("models", [])
        for pm in presets_cat:
            pm_url = (pm.get("url") or "").strip()
            pm_fn = (pm.get("filename") or "").strip()
            if pm_url.startswith(("http://", "https://")) and (
                pm_fn == clean_fname or pm_fn == base_name or pm_url.split("?")[0].endswith(f"/{base_name}")
            ):
                resolved = normalize_download_url(pm_url)
                self._record_model_source(subdir, clean_fname, resolved)
                return resolved

        # 3. Directory-based HuggingFace repository model (contains config.json)
        if src_path.is_dir():
            cfg_json = src_path / "config.json"
            candidate_repos: List[str] = []
            if cfg_json.exists():
                try:
                    cdata = json.loads(cfg_json.read_text(encoding="utf-8", errors="ignore"))
                    nop = str(cdata.get("_name_or_path") or "").strip().strip("/")
                    if "/" in nop and len(nop.split("/")) == 2 and not nop.startswith("."):
                        candidate_repos.append(nop)
                except Exception:
                    pass
            if "__" in base_name:
                parts = base_name.split("__", 1)
                if len(parts) == 2 and all(parts):
                    candidate_repos.append(f"{parts[0]}/{parts[1]}")

            try:
                with httpx.Client(follow_redirects=True, timeout=10.0) as client:
                    if not candidate_repos:
                        sr = client.get(
                            "https://huggingface.co/api/models",
                            params={"search": base_name, "limit": "5"},
                            headers=download_headers("https://huggingface.co/api/models"),
                        )
                        if sr.status_code == 200:
                            for item in sr.json():
                                rid = str(item.get("id") or "")
                                if rid.split("/")[-1].lower() == base_name.lower():
                                    candidate_repos.append(rid)
                    for rid in candidate_repos:
                        tr_url = f"https://huggingface.co/api/models/{rid}/tree/main"
                        tr = client.get(tr_url, headers=download_headers(tr_url))
                        if tr.status_code == 200:
                            repo_url = f"https://huggingface.co/{rid}"
                            self._record_model_source(subdir, clean_fname, repo_url)
                            return repo_url
            except Exception:
                return None
            return None

        # 4. Single weight file: search HuggingFace & verify exact filename + exact byte size
        try:
            expected_size = src_path.stat().st_size
        except OSError:
            expected_size = 0

        preferred_orgs = {
            "comfy-org",
            "kijai",
            "city96",
            "black-forest-labs",
            "qwen",
            "wan-ai",
            "minimaxai",
            "lightricks",
            "nokeepai",
            "bartowski",
            "unsloth",
        }
        repo_candidates: List[str] = []

        def _add_repo(rid: str) -> None:
            if rid and "/" in rid and rid not in repo_candidates:
                repo_candidates.append(rid)

        try:
            with httpx.Client(follow_redirects=True, timeout=10.0) as client:
                ft_url = "https://huggingface.co/api/search/full-text"
                ft_resp = client.get(
                    ft_url,
                    params={"q": base_name, "type": "model", "limit": "10"},
                    headers=download_headers(ft_url),
                )
                if ft_resp.status_code == 200:
                    hits = ft_resp.json().get("hits") or []
                    hits_sorted = sorted(
                        hits,
                        key=lambda h: (
                            0 if str(h.get("repoOwner") or "").lower() in preferred_orgs else 1,
                            -int(h.get("likes") or 0),
                        ),
                    )
                    for h in hits_sorted:
                        _add_repo(str(h.get("name") or ""))

                ms_url = "https://huggingface.co/api/models"
                ms_resp = client.get(
                    ms_url,
                    params={"search": base_name, "limit": "6"},
                    headers=download_headers(ms_url),
                )
                if ms_resp.status_code == 200 and isinstance(ms_resp.json(), list):
                    for item in ms_resp.json():
                        _add_repo(str(item.get("id") or ""))

                # Fallback prefix search (e.g. "minimax_h3" from "minimax_h3_fl2va_pruned...")
                if len(repo_candidates) < 3:
                    stem_tokens = re.split(r"[-_.]", Path(base_name).stem)
                    if len(stem_tokens) >= 2:
                        prefix_q = "-".join(stem_tokens[:2])
                        ps_resp = client.get(
                            ms_url,
                            params={"search": prefix_q, "limit": "5"},
                            headers=download_headers(ms_url),
                        )
                        if ps_resp.status_code == 200 and isinstance(ps_resp.json(), list):
                            for item in ps_resp.json():
                                _add_repo(str(item.get("id") or ""))

                size_fallback_url: Optional[str] = None
                for rid in repo_candidates[:10]:
                    tree_url = f"https://huggingface.co/api/models/{rid}/tree/main?recursive=true"
                    tr = client.get(tree_url, headers=download_headers(tree_url))
                    if tr.status_code != 200 or not isinstance(tr.json(), list):
                        continue
                    for entry in tr.json():
                        if not isinstance(entry, dict) or entry.get("type") != "file":
                            continue
                        epath = str(entry.get("path") or "").lstrip("/")
                        if Path(epath).name != base_name:
                            continue
                        esize = int(entry.get("size") or (entry.get("lfs") or {}).get("size") or 0)
                        cand_url = f"https://huggingface.co/{rid}/resolve/main/{urllib.parse.quote(epath)}"
                        if expected_size > 0 and esize == expected_size:
                            self._record_model_source(subdir, clean_fname, cand_url)
                            return cand_url
                        if size_fallback_url is None and expected_size == 0:
                            size_fallback_url = cand_url

                if size_fallback_url:
                    self._record_model_source(subdir, clean_fname, size_fallback_url)
                    return size_fallback_url
        except Exception:
            return None
        return None

    def load_presets(self) -> Dict[str, Any]:
        base_path = PRESETS_DIR / "models.json"
        data: Dict[str, Any] = {"categories": [], "models": []}
        if base_path.exists():
            try:
                data = json.loads(base_path.read_text(encoding="utf-8"))
            except Exception:
                pass

        custom_path = self._custom_presets_path()
        custom_models: List[Dict[str, Any]] = []
        if custom_path.exists():
            try:
                raw = json.loads(custom_path.read_text(encoding="utf-8"))
                if isinstance(raw, list):
                    custom_models = raw
            except Exception:
                pass

        installed_map = {(m["subdir"], m["filename"]): m["location"] for m in self.list_installed_models()}
        all_models = []
        for item in [*custom_models, *data.get("models", [])]:
            entry = dict(item)
            loc = installed_map.get((entry.get("subdir"), entry.get("filename")))
            entry["installed"] = loc is not None
            entry["installed_location"] = loc
            all_models.append(entry)

        cats = list(data.get("categories", []))
        if custom_models and not any(c.get("id") == "custom" for c in cats):
            cats.insert(0, {"id": "custom", "name": "我的自定义收藏"})

        return {"categories": cats, "models": all_models}

    def add_custom_preset(self, item: Dict[str, Any]) -> Dict[str, Any]:
        custom_path = self._custom_presets_path()
        existing: List[Dict[str, Any]] = []
        if custom_path.exists():
            try:
                existing = json.loads(custom_path.read_text(encoding="utf-8"))
            except Exception:
                existing = []

        new_entry = {
            "id": f"custom-{uuid.uuid4().hex[:8]}",
            "name": item["name"].strip(),
            "category": item.get("category") or "custom",
            "subdir": sanitize_model_subdir(item.get("subdir") or "checkpoints"),
            "filename": (item.get("filename") or "").strip(),
            "url": normalize_download_url(item["url"]),
            "size_gb": float(item.get("size_gb") or 0),
            "vram_recommend": item.get("vram_recommend") or "自定义添加",
            "requires_auth": bool(item.get("requires_auth", False)),
            "source": "civitai" if "civitai.com" in item["url"] else "huggingface",
            "description": item.get("description") or "用户自定义保存的模型预设",
            "is_custom": True,
        }
        existing.insert(0, new_entry)
        custom_path.parent.mkdir(parents=True, exist_ok=True)
        custom_path.write_text(json.dumps(existing, ensure_ascii=False, indent=2), encoding="utf-8")
        return new_entry

    def delete_custom_preset(self, preset_id: str) -> bool:
        custom_path = self._custom_presets_path()
        if not custom_path.exists():
            return False
        try:
            existing = json.loads(custom_path.read_text(encoding="utf-8"))
            filtered = [x for x in existing if x.get("id") != preset_id]
            custom_path.write_text(json.dumps(filtered, ensure_ascii=False, indent=2), encoding="utf-8")
            return len(filtered) != len(existing)
        except Exception:
            return False

    def list_installed_models(self) -> List[Dict[str, Any]]:
        results: List[Dict[str, Any]] = []
        roots: List[Tuple[str, Path]] = [("local", COMFY_DIR / "models")]
        if settings_manager.gdrive_available:
            roots.append(("gdrive", settings_manager.gdrive_hub_dir / "models"))

        for location, base_dir in roots:
            if not base_dir.exists():
                continue
            for subdir_entry in sorted(base_dir.iterdir(), key=lambda p: p.name.lower()):
                if not subdir_entry.is_dir() or subdir_entry.name.startswith("."):
                    continue
                subdir = subdir_entry.name
                # Also recognize LLM/VLM folder-based HuggingFace repos containing config.json
                for child in sorted(subdir_entry.iterdir(), key=lambda p: p.name.lower()):
                    if location == "local" and child.is_symlink():
                        continue
                    if child.is_dir() and ((child / "config.json").exists() or (child / "model_index.json").exists()):
                        dir_bytes = storage_manager._dir_size_bytes(child)
                        results.append(
                            {
                                "subdir": subdir,
                                "filename": f"{child.name}/ (完整模型目录)",
                                "location": location,
                                "size_mb": round(dir_bytes / (1024 ** 2), 1),
                                "size_gb": round(dir_bytes / (1024 ** 3), 2),
                                "modified_at": child.stat().st_mtime,
                                "full_path": str(child),
                            }
                        )
                for fpath in sorted(subdir_entry.rglob("*")):
                    if location == "local" and (
                        fpath.is_symlink()
                        or any(p.is_symlink() for p in fpath.parents if p != subdir_entry and str(p).startswith(str(subdir_entry)))
                    ):
                        continue
                    if not fpath.is_file():
                        continue
                    # Skip individual weight files already summarized under a HF model directory
                    rel_parts = fpath.relative_to(subdir_entry).parts
                    if len(rel_parts) > 1 and (
                        (subdir_entry / rel_parts[0] / "config.json").exists()
                        or (subdir_entry / rel_parts[0] / "model_index.json").exists()
                    ):
                        continue
                    if fpath.suffix.lower() not in MODEL_EXTENSIONS:
                        continue
                    if Path(str(fpath) + ".aria2").exists():
                        continue
                    try:
                        stat = fpath.stat()
                        rel_name = str(fpath.relative_to(subdir_entry)).replace("\\", "/")
                        results.append(
                            {
                                "subdir": subdir,
                                "filename": rel_name,
                                "location": location,
                                "size_mb": round(stat.st_size / (1024 ** 2), 1),
                                "size_gb": round(stat.st_size / (1024 ** 3), 2),
                                "modified_at": stat.st_mtime,
                                "full_path": str(fpath),
                            }
                        )
                    except OSError:
                        pass
        return results

    def delete_installed_model(self, subdir: str, filename: str, location: str) -> bool:
        clean_sub = sanitize_model_subdir(subdir)
        clean_fname = filename.replace("/ (完整模型目录)", "").strip("/")
        base = (
            (settings_manager.gdrive_hub_dir / "models" / clean_sub)
            if (location == "gdrive" and settings_manager.gdrive_available)
            else (COMFY_DIR / "models" / clean_sub)
        ).resolve()
        target = base / clean_fname
        if not str(target.resolve()).startswith(str(base)) and not target.is_symlink():
            raise ValueError("非法的模型文件路径")
        if target.exists() or target.is_symlink():
            if target.is_symlink() or target.is_file():
                target.unlink()
            elif target.is_dir():
                shutil.rmtree(target, ignore_errors=True)
            # If deleted from gdrive, also clean up any local symlink pointing to it
            if location == "gdrive":
                local_link = COMFY_DIR / "models" / clean_sub / clean_fname
                if local_link.is_symlink():
                    local_link.unlink(missing_ok=True)
            elif location == "local" and settings_manager.gdrive_available:
                # Re-establish zero-copy symlink if the model still exists on Google Drive
                storage_manager.sync_gdrive_models_symlinks()
            return True
        return False

    @staticmethod
    def _format_bytes(num: float) -> str:
        if num >= 1024 ** 3:
            return f"{num / (1024 ** 3):.2f}GB"
        if num >= 1024 ** 2:
            return f"{num / (1024 ** 2):.1f}MB"
        if num >= 1024:
            return f"{num / 1024:.0f}KB"
        return f"{int(num)}B"

    def copy_model_to_gdrive(self, subdir: str, filename: str) -> Dict[str, Any]:
        """
        Asynchronously stream-copy a local model file (or HF repo directory) to Google Drive
        with pre-flight free-space check, live progress/speed/ETA in the task queue, and cancellation.
        """
        if not settings_manager.gdrive_available:
            raise RuntimeError("当前未挂载 Google Drive，无法转存至云盘")
        clean_sub = sanitize_model_subdir(subdir)
        clean_fname = filename.replace("/ (完整模型目录)", "").strip("/")
        src_base = (COMFY_DIR / "models" / clean_sub).resolve()
        src = (src_base / clean_fname).resolve()
        if not str(src).startswith(str(src_base)) or not src.exists():
            raise FileNotFoundError(f"源模型文件不存在: {clean_fname}")

        dst_base = (settings_manager.gdrive_hub_dir / "models" / clean_sub).resolve()
        dst_base.mkdir(parents=True, exist_ok=True)
        dst = (dst_base / clean_fname).resolve()
        if not str(dst).startswith(str(dst_base)):
            raise ValueError("非法的目标模型路径")

        # Return existing running task if user clicked twice
        with self._lock:
            for tid in self._task_order:
                t = self._tasks.get(tid)
                if (
                    t
                    and t.engine == "云盘转存"
                    and t.subdir == clean_sub
                    and t.filename == clean_fname
                    and t.status in ("queued", "downloading")
                ):
                    return {"subdir": clean_sub, "filename": clean_fname, "gdrive_path": str(dst), "task": t.to_dict()}

        # Calculate total bytes & verify Google Drive free space upfront
        if src.is_dir():
            file_pairs: List[Tuple[Path, Path]] = [
                (fp, dst / fp.relative_to(src)) for fp in sorted(src.rglob("*")) if fp.is_file()
            ]
        else:
            file_pairs = [(src, dst)]

        total_bytes = sum(fp.stat().st_size for fp, _ in file_pairs)
        needed_bytes = sum(
            fp.stat().st_size
            for fp, dp in file_pairs
            if not (dp.exists() and dp.is_file() and dp.stat().st_size == fp.stat().st_size)
        )
        free_bytes = shutil.disk_usage(dst_base).free
        safety_margin = 128 * 1024 * 1024
        if needed_bytes + safety_margin > free_bytes:
            raise RuntimeError(
                f"Google Drive 剩余空间不足：转存 {clean_fname} 需要 {needed_bytes / (1024 ** 3):.2f} GB，"
                f"当前云盘仅剩 {free_bytes / (1024 ** 3):.2f} GB。"
            )

        task = DownloadTask(
            url=f"local://{clean_sub}/{clean_fname}",
            subdir=clean_sub,
            filename=clean_fname,
            target_location="gdrive",
            title=f"☁️ 转存云盘: {clean_fname}",
        )
        task.engine = "云盘转存"
        task.dest_path = str(dst)
        task.total_text = self._format_bytes(total_bytes)
        task.status = "downloading"

        with self._lock:
            self._tasks[task.id] = task
            self._task_order.insert(0, task.id)

        def _copy_worker() -> None:
            copied = 0
            last_tick = time.time()
            bytes_since_tick = 0
            chunk_size = 4 * 1024 * 1024  # 4MB chunks for smooth FUSE Drive throughput
            current_part: Optional[Path] = None
            try:
                for s_file, d_file in file_pairs:
                    if task._cancel_flag:
                        task.status = "cancelled"
                        return
                    d_file.parent.mkdir(parents=True, exist_ok=True)
                    f_size = s_file.stat().st_size
                    if d_file.exists() and d_file.is_file() and d_file.stat().st_size == f_size:
                        copied += f_size
                        if total_bytes > 0:
                            task.progress = min(99.9, copied / total_bytes * 100.0)
                        task.downloaded_text = self._format_bytes(copied)
                        continue

                    part_path = d_file.with_name(d_file.name + ".part")
                    current_part = part_path
                    with s_file.open("rb") as rfp, part_path.open("wb") as wfp:
                        while True:
                            if task._cancel_flag:
                                break
                            buf = rfp.read(chunk_size)
                            if not buf:
                                break
                            wfp.write(buf)
                            copied += len(buf)
                            bytes_since_tick += len(buf)

                            now = time.time()
                            elapsed = now - last_tick
                            if elapsed >= 0.5:
                                spd = bytes_since_tick / elapsed
                                task.downloaded_text = self._format_bytes(copied)
                                task.speed_text = f"{self._format_bytes(spd)}/s"
                                if total_bytes > 0:
                                    task.progress = min(99.9, copied / total_bytes * 100.0)
                                    rem = max(0, total_bytes - copied)
                                    eta_s = int(rem / spd) if spd > 1 else 0
                                    task.eta_text = f"{eta_s}s" if eta_s < 60 else f"{eta_s // 60}m{eta_s % 60}s"
                                last_tick = now
                                bytes_since_tick = 0
                        if not task._cancel_flag:
                            wfp.flush()
                            try:
                                os.fsync(wfp.fileno())
                            except OSError:
                                pass

                    if task._cancel_flag:
                        part_path.unlink(missing_ok=True)
                        task.status = "cancelled"
                        return

                    part_path.replace(d_file)
                    current_part = None

                storage_manager.sync_gdrive_models_symlinks()
                task.downloaded_text = self._format_bytes(total_bytes)
                task.progress = 100.0
                task.status = "completed"
                task.speed_text = "已存入云盘"
                task.eta_text = "0s"
                task.finished_at = time.time()
            except Exception as exc:
                if current_part is not None:
                    current_part.unlink(missing_ok=True)
                task.status = "cancelled" if task._cancel_flag else "error"
                if not task._cancel_flag:
                    task.error = f"转存云盘失败: {exc}"
                task.finished_at = time.time()

        threading.Thread(target=_copy_worker, daemon=True).start()
        return {"subdir": clean_sub, "filename": clean_fname, "gdrive_path": str(dst), "task": task.to_dict()}

    def cache_gdrive_model_to_local(
        self,
        subdir: str,
        filename: str,
        source_url: Optional[str] = None,
        allow_gdrive_fallback: bool = False,
    ) -> Dict[str, Any]:
        """
        Pre-warm a Google Drive model onto Colab's local NVMe SSD (/content/ComfyUI/models/...)
        by downloading it directly from HuggingFace via 16-thread aria2c (~300-500 MB/s) instead of
        slow Google Drive FUSE reads, atomically replacing the local symlink on completion.
        """
        if not settings_manager.gdrive_available:
            raise RuntimeError("当前未挂载 Google Drive")
        clean_sub = sanitize_model_subdir(subdir)
        clean_fname = filename.replace("/ (完整模型目录)", "").strip("/")

        src_base = (settings_manager.gdrive_hub_dir / "models" / clean_sub).resolve()
        src = (src_base / clean_fname).resolve()
        if not str(src).startswith(str(src_base)) or not src.exists():
            raise FileNotFoundError(f"云盘源模型不存在: {clean_fname}")

        dst_base = (COMFY_DIR / "models" / clean_sub).resolve()
        dst_base.mkdir(parents=True, exist_ok=True)
        dst = dst_base / clean_fname

        with self._lock:
            for tid in self._task_order:
                t = self._tasks.get(tid)
                if (
                    t
                    and t.engine in ("HF极速预热", "高速盘预热")
                    and t.subdir == clean_sub
                    and t.filename == clean_fname
                    and t.status in ("queued", "downloading")
                ):
                    return {"subdir": clean_sub, "filename": clean_fname, "local_path": str(dst), "task": t.to_dict()}

        if src.is_dir():
            total_bytes = sum(fp.stat().st_size for fp in src.rglob("*") if fp.is_file())
        else:
            total_bytes = src.stat().st_size

        free_bytes = shutil.disk_usage(dst_base).free
        safety_margin = 512 * 1024 * 1024
        if total_bytes + safety_margin > free_bytes:
            raise RuntimeError(
                f"Colab 临时高速盘剩余空间不足：预热 {clean_fname} 需要 {total_bytes / (1024 ** 3):.2f} GB，"
                f"当前仅剩 {free_bytes / (1024 ** 3):.2f} GB。"
            )

        resolved_url: Optional[str] = None
        if source_url and source_url.strip():
            cleaned_explicit = normalize_download_url(source_url.strip())
            if not cleaned_explicit.startswith(("http://", "https://")):
                raise ValueError("请输入有效的 HuggingFace HTTP/HTTPS 下载链接")
            self._record_model_source(clean_sub, clean_fname, cleaned_explicit)
            resolved_url = cleaned_explicit
        else:
            resolved_url = self.resolve_huggingface_url(clean_sub, clean_fname, src)

        if not resolved_url and not allow_gdrive_fallback:
            raise LookupError(
                f"HF_URL_NOT_FOUND:未能在 HuggingFace 自动匹配到与 {clean_fname} 同名同体积的直链，请手动粘贴一次 HuggingFace 链接（将永久记忆）或选择从云盘回退拷贝"
            )

        if resolved_url:
            task = DownloadTask(
                url=resolved_url,
                subdir=clean_sub,
                filename=clean_fname,
                target_location="local",
                title=f"⚡ HF极速预热: {clean_fname}",
            )
            task.engine = "HF极速预热"
            task.dest_path = str(dst)
            task.total_text = self._format_bytes(total_bytes)
            task.status = "queued"

            with self._lock:
                self._tasks[task.id] = task
                self._task_order.insert(0, task.id)

            def _hf_prewarm_worker() -> None:
                staging_root = (COMFY_DIR / "models" / ".hf_prewarm_staging" / task.id).resolve()
                staging_root.mkdir(parents=True, exist_ok=True)
                with self._semaphore:
                    if task._cancel_flag:
                        shutil.rmtree(staging_root, ignore_errors=True)
                        task.status = "cancelled"
                        return
                    task.status = "downloading"
                    try:
                        hf_repo = parse_hf_repo_tree_url(resolved_url)
                        aria2_bin = shutil.which("aria2c")
                        if hf_repo:
                            owner, repo, branch = hf_repo
                            parsed = urllib.parse.urlsplit(resolved_url)
                            host = f"{parsed.scheme}://{parsed.netloc}"
                            stage_dir = staging_root / clean_fname
                            stage_dir.mkdir(parents=True, exist_ok=True)
                            tree_api = f"{host}/api/models/{owner}/{repo}/tree/{branch}?recursive=true"
                            with httpx.Client(follow_redirects=True, timeout=30.0) as client:
                                resp = client.get(tree_api, headers=download_headers(tree_api))
                                if resp.status_code != 200:
                                    raise RuntimeError(f"读取 HuggingFace 仓库失败 (HTTP {resp.status_code})")
                                entries = [
                                    e
                                    for e in resp.json()
                                    if isinstance(e, dict)
                                    and e.get("type") == "file"
                                    and not str(e.get("path", "")).startswith(".git")
                                ]
                            if not entries:
                                raise RuntimeError("HuggingFace 仓库中未找到可下载文件")
                            t_files = len(entries)
                            for idx, entry in enumerate(entries, start=1):
                                if task._cancel_flag:
                                    break
                                rpath = str(entry["path"]).lstrip("/")
                                f_url = f"{host}/{owner}/{repo}/resolve/{branch}/{urllib.parse.quote(rpath)}"
                                t_file = (stage_dir / rpath).resolve()
                                if not str(t_file).startswith(str(stage_dir.resolve())):
                                    continue
                                t_file.parent.mkdir(parents=True, exist_ok=True)
                                task.downloaded_text = f"文件 {idx}/{t_files}"
                                task.total_text = rpath
                                hdrs = download_headers(f_url)
                                if aria2_bin and safe_for_aria2(hdrs):
                                    self._download_with_aria2(aria2_bin, task, f_url, hdrs, t_file.parent, t_file.name)
                                else:
                                    self._download_with_httpx(task, f_url, hdrs, t_file)
                                task.progress = round(idx / t_files * 100.0, 1)

                            if task._cancel_flag:
                                shutil.rmtree(staging_root, ignore_errors=True)
                                task.status = "cancelled"
                                return

                            if dst.is_symlink():
                                dst.unlink()
                            elif dst.exists():
                                shutil.rmtree(dst, ignore_errors=True)
                            dst.parent.mkdir(parents=True, exist_ok=True)
                            shutil.move(str(stage_dir), str(dst))
                        else:
                            final_url, hdrs, _ = self._prepare_authenticated_download(
                                resolved_url, Path(clean_fname).name
                            )
                            stage_file = staging_root / Path(clean_fname).name
                            if aria2_bin and safe_for_aria2(hdrs):
                                self._download_with_aria2(
                                    aria2_bin, task, final_url, hdrs, staging_root, stage_file.name
                                )
                            else:
                                self._download_with_httpx(task, final_url, hdrs, stage_file)

                            if task._cancel_flag:
                                shutil.rmtree(staging_root, ignore_errors=True)
                                task.status = "cancelled"
                                return
                            if not stage_file.exists():
                                raise RuntimeError("HuggingFace 下载未生成目标文件")

                            dst.parent.mkdir(parents=True, exist_ok=True)
                            if dst.is_symlink():
                                dst.unlink()
                            stage_file.replace(dst)

                        shutil.rmtree(staging_root, ignore_errors=True)
                        task.progress = 100.0
                        task.status = "completed"
                        task.speed_text = "HF极速已就绪"
                        task.eta_text = "0s"
                        task.finished_at = time.time()
                    except Exception as exc:
                        shutil.rmtree(staging_root, ignore_errors=True)
                        task.status = "cancelled" if task._cancel_flag else "error"
                        if not task._cancel_flag:
                            task.error = f"HF 直拉预热失败: {exc}"
                        task.finished_at = time.time()

            threading.Thread(target=_hf_prewarm_worker, daemon=True).start()
            return {
                "subdir": clean_sub,
                "filename": clean_fname,
                "local_path": str(dst),
                "source": "huggingface",
                "resolved_url": resolved_url,
                "task": task.to_dict(),
            }

        # Optional fallback for private un-uploaded local models not hosted on HuggingFace
        if src.is_dir():
            file_pairs: List[Tuple[Path, Path]] = [
                (fp, dst / fp.relative_to(src)) for fp in sorted(src.rglob("*")) if fp.is_file()
            ]
        else:
            file_pairs = [(src, dst)]

        task = DownloadTask(
            url=f"gdrive://{clean_sub}/{clean_fname}",
            subdir=clean_sub,
            filename=clean_fname,
            target_location="local",
            title=f"⚡ 云盘回退预热: {clean_fname}",
        )
        task.engine = "高速盘预热"
        task.dest_path = str(dst)
        task.total_text = self._format_bytes(total_bytes)
        task.status = "downloading"

        with self._lock:
            self._tasks[task.id] = task
            self._task_order.insert(0, task.id)

        def _prewarm_worker() -> None:
            copied = 0
            last_tick = time.time()
            bytes_since_tick = 0
            chunk_size = 8 * 1024 * 1024
            current_part: Optional[Path] = None
            try:
                if dst.is_symlink() and src.is_dir():
                    dst.unlink()
                    dst.mkdir(parents=True, exist_ok=True)

                for s_file, d_file in file_pairs:
                    if task._cancel_flag:
                        task.status = "cancelled"
                        return
                    if not d_file.parent.is_symlink():
                        d_file.parent.mkdir(parents=True, exist_ok=True)
                    f_size = s_file.stat().st_size
                    if not d_file.is_symlink() and d_file.exists() and d_file.is_file() and d_file.stat().st_size == f_size:
                        copied += f_size
                        if total_bytes > 0:
                            task.progress = min(99.9, copied / total_bytes * 100.0)
                        task.downloaded_text = self._format_bytes(copied)
                        continue

                    part_path = d_file.parent / (d_file.name + ".localpart")
                    current_part = part_path
                    with s_file.open("rb") as rfp, part_path.open("wb") as wfp:
                        while True:
                            if task._cancel_flag:
                                break
                            buf = rfp.read(chunk_size)
                            if not buf:
                                break
                            wfp.write(buf)
                            copied += len(buf)
                            bytes_since_tick += len(buf)

                            now = time.time()
                            elapsed = now - last_tick
                            if elapsed >= 0.5:
                                spd = bytes_since_tick / elapsed
                                task.downloaded_text = self._format_bytes(copied)
                                task.speed_text = f"{self._format_bytes(spd)}/s"
                                if total_bytes > 0:
                                    task.progress = min(99.9, copied / total_bytes * 100.0)
                                    rem = max(0, total_bytes - copied)
                                    eta_s = int(rem / spd) if spd > 1 else 0
                                    task.eta_text = f"{eta_s}s" if eta_s < 60 else f"{eta_s // 60}m{eta_s % 60}s"
                                last_tick = now
                                bytes_since_tick = 0

                    if task._cancel_flag:
                        part_path.unlink(missing_ok=True)
                        task.status = "cancelled"
                        return

                    if d_file.is_symlink():
                        d_file.unlink()
                    part_path.replace(d_file)
                    current_part = None

                task.downloaded_text = self._format_bytes(total_bytes)
                task.progress = 100.0
                task.status = "completed"
                task.speed_text = "已缓存至高速盘"
                task.eta_text = "0s"
                task.finished_at = time.time()
            except Exception as exc:
                if current_part is not None:
                    current_part.unlink(missing_ok=True)
                task.status = "cancelled" if task._cancel_flag else "error"
                if not task._cancel_flag:
                    task.error = f"预热至本地高速盘失败: {exc}"
                task.finished_at = time.time()

        threading.Thread(target=_prewarm_worker, daemon=True).start()
        return {
            "subdir": clean_sub,
            "filename": clean_fname,
            "local_path": str(dst),
            "source": "gdrive_fallback",
            "resolved_url": None,
            "task": task.to_dict(),
        }

    def cache_all_gdrive_models_to_local(self) -> Dict[str, Any]:
        if not settings_manager.gdrive_available:
            raise RuntimeError("当前未挂载 Google Drive")
        items = self.list_installed_models()
        local_keys = {(m["subdir"], m["filename"]) for m in items if m["location"] == "local"}
        gdrive_only = [m for m in items if m["location"] == "gdrive" and (m["subdir"], m["filename"]) not in local_keys]
        queued: List[Dict[str, Any]] = []
        hf_count = 0
        fallback_count = 0
        for m in gdrive_only:
            res = self.cache_gdrive_model_to_local(
                m["subdir"], m["filename"], allow_gdrive_fallback=True
            )
            if res.get("source") == "huggingface":
                hf_count += 1
            else:
                fallback_count += 1
            queued.append(res["task"])
        return {
            "queued_count": len(queued),
            "hf_count": hf_count,
            "fallback_count": fallback_count,
            "tasks": queued,
        }

    def enqueue(
        self,
        url: str,
        subdir: str,
        filename: Optional[str] = None,
        target_location: Optional[str] = None,
        title: Optional[str] = None,
        preset_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        loc = target_location or settings_manager.get_all().get("default_download_target", "local")
        task = DownloadTask(
            url=url,
            subdir=subdir,
            filename=filename,
            target_location=loc,
            title=title,
            preset_id=preset_id,
        )
        with self._lock:
            self._tasks[task.id] = task
            self._task_order.insert(0, task.id)

        threading.Thread(target=self._execute_task, args=(task,), daemon=True).start()
        return task.to_dict()

    def list_tasks(self) -> List[Dict[str, Any]]:
        with self._lock:
            return [self._tasks[tid].to_dict() for tid in self._task_order if tid in self._tasks]

    def cancel_task(self, task_id: str) -> bool:
        with self._lock:
            task = self._tasks.get(task_id)
            if not task:
                return False
            task._cancel_flag = True
            if task.status in ("queued", "downloading"):
                task.status = "cancelled"
            proc = task._process
        if proc and proc.poll() is None:
            try:
                proc.terminate()
            except Exception:
                pass
        return True

    def clear_finished_tasks(self) -> int:
        with self._lock:
            removable = [
                tid
                for tid in self._task_order
                if self._tasks[tid].status in ("completed", "error", "cancelled")
            ]
            for tid in removable:
                self._task_order.remove(tid)
                self._tasks.pop(tid, None)
            return len(removable)

    def _prepare_authenticated_download(self, raw_url: str, explicit_filename: str) -> Tuple[str, Dict[str, str], str]:
        """Resolve auth tokens, pre-resolve Civitai CDN signed redirect & extract true filename."""
        cfg = settings_manager.get_all()
        civitai_token = (cfg.get("civitai_token") or "").strip()
        url = normalize_download_url(raw_url)
        headers = download_headers(url)
        resolved_filename = explicit_filename

        # Civitai: attach token query param and pre-resolve 307 redirect so aria2c won't send conflicting headers to S3/R2
        if trusted_origin(url, "civitai.com"):
            parsed = urllib.parse.urlsplit(url)
            q = dict(urllib.parse.parse_qsl(parsed.query))
            if civitai_token and "token" not in q:
                q["token"] = civitai_token
            authed_civitai_url = urllib.parse.urlunsplit(
                (parsed.scheme, parsed.netloc, parsed.path, urllib.parse.urlencode(q), parsed.fragment)
            )
            try:
                with httpx.Client(follow_redirects=False, timeout=15.0) as client:
                    resp = client.get(authed_civitai_url, headers=headers)
                    if resp.status_code in (301, 302, 303, 307, 308) and resp.headers.get("location"):
                        cdn_url = resp.headers["location"]
                        # Try extracting filename from CDN query string response-content-disposition
                        cdn_q = dict(urllib.parse.parse_qsl(urllib.parse.urlsplit(cdn_url).query))
                        rcd = cdn_q.get("response-content-disposition", "")
                        if not resolved_filename and rcd:
                            m = CONTENT_DISPOSITION_FILENAME_RE.search(urllib.parse.unquote(rcd))
                            if m:
                                resolved_filename = m.group(1).strip()
                        url = cdn_url
                    else:
                        url = authed_civitai_url
            except Exception:
                url = authed_civitai_url

        if not resolved_filename:
            path_tail = urllib.parse.unquote(urllib.parse.urlsplit(url).path.split("/")[-1]).strip()
            if path_tail and "." in path_tail:
                resolved_filename = path_tail
            else:
                resolved_filename = f"model_{int(time.time())}.safetensors"

        # Sanitize filename to prevent path traversal
        resolved_filename = Path(resolved_filename).name
        return url, headers, resolved_filename

    def _execute_task(self, task: DownloadTask) -> None:
        with self._semaphore:
            if task._cancel_flag:
                task.status = "cancelled"
                return

            task.status = "downloading"
            try:
                hf_repo = parse_hf_repo_tree_url(task.url)
                if hf_repo:
                    self._execute_hf_repo_download(task, hf_repo)
                else:
                    final_url, headers, resolved_name = self._prepare_authenticated_download(task.url, task.filename)
                    task.filename = resolved_name
                    if not task.title or task.title.startswith("http"):
                        task.title = resolved_name

                    dest_dir = storage_manager.get_model_target_dir(task.subdir, task.target_location)
                    dest_file = dest_dir / resolved_name
                    task.dest_path = str(dest_file)

                    aria2_bin = shutil.which("aria2c")
                    if aria2_bin and safe_for_aria2(headers):
                        task.engine = "aria2c"
                        self._download_with_aria2(aria2_bin, task, final_url, headers, dest_dir, resolved_name)
                    else:
                        task.engine = "httpx"
                        self._download_with_httpx(task, final_url, headers, dest_file)

                if task._cancel_flag:
                    task.status = "cancelled"
                    return

                task.progress = 100.0
                task.status = "completed"
                task.speed_text = "已完成"
                task.eta_text = "0s"
                task.finished_at = time.time()
                self._record_model_source(task.subdir, task.filename or Path(task.dest_path or "").name, task.url)
                if task.target_location == "gdrive":
                    storage_manager.sync_gdrive_models_symlinks()
            except Exception as exc:
                if task._cancel_flag:
                    task.status = "cancelled"
                else:
                    task.status = "error"
                    task.error = str(exc)
                    task.finished_at = time.time()

    def _execute_hf_repo_download(self, task: DownloadTask, hf_repo: Tuple[str, str, str]) -> None:
        """Download an entire HuggingFace Transformers/LLM/VLM repository folder into models/<subdir>/<repo_name>/."""
        owner, repo, branch = hf_repo
        parsed = urllib.parse.urlsplit(task.url)
        host = f"{parsed.scheme}://{parsed.netloc}"
        folder_name = Path(task.filename.strip() if task.filename else repo).name
        task.title = f"{owner}/{repo} (完整仓库 -> {task.subdir}/{folder_name})"
        base_dest = storage_manager.get_model_target_dir(task.subdir, task.target_location) / folder_name
        base_dest.mkdir(parents=True, exist_ok=True)
        task.dest_path = str(base_dest)

        tree_api = f"{host}/api/models/{owner}/{repo}/tree/{branch}?recursive=true"
        with httpx.Client(follow_redirects=True, timeout=30.0) as client:
            resp = client.get(tree_api, headers=download_headers(tree_api))
            if resp.status_code != 200:
                raise RuntimeError(f"读取 HuggingFace 仓库文件树失败 (HTTP {resp.status_code})")
            entries = [
                e
                for e in resp.json()
                if isinstance(e, dict)
                and e.get("type") == "file"
                and not str(e.get("path", "")).startswith(".git")
            ]

        if not entries:
            raise RuntimeError("该 HuggingFace 仓库下未找到可下载的模型文件")

        aria2_bin = shutil.which("aria2c")
        total_files = len(entries)
        for idx, entry in enumerate(entries, start=1):
            if task._cancel_flag:
                return
            rpath = str(entry["path"]).lstrip("/")
            file_url = f"{host}/{owner}/{repo}/resolve/{branch}/{urllib.parse.quote(rpath)}"
            target_file = (base_dest / rpath).resolve()
            if not str(target_file).startswith(str(base_dest.resolve())):
                continue
            target_file.parent.mkdir(parents=True, exist_ok=True)
            task.downloaded_text = f"文件 {idx}/{total_files}"
            task.total_text = rpath
            headers = download_headers(file_url)
            if aria2_bin and safe_for_aria2(headers):
                task.engine = "aria2c"
                self._download_with_aria2(aria2_bin, task, file_url, headers, target_file.parent, target_file.name)
            else:
                task.engine = "httpx"
                self._download_with_httpx(task, file_url, headers, target_file)
            task.progress = round(idx / total_files * 100.0, 1)

    def _download_with_aria2(
        self,
        aria2_bin: str,
        task: DownloadTask,
        url: str,
        headers: Dict[str, str],
        dest_dir: Path,
        filename: str,
    ) -> None:
        cmd = [
            aria2_bin,
            "--console-log-level=warn",
            "--summary-interval=1",
            "--download-result=hide",
            "-x",
            "16",
            "-s",
            "16",
            "-k",
            "1M",
            "--continue=true",
            "--auto-file-renaming=false",
            "--allow-overwrite=true",
            "-d",
            str(dest_dir),
            "-o",
            filename,
        ]
        for hk, hv in headers.items():
            cmd.append(f"--header={hk}: {hv}")
        cmd.append(url)

        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        task._process = proc
        assert proc.stdout is not None
        last_lines: List[str] = []
        for raw_line in proc.stdout:
            line = raw_line.strip()
            if not line:
                continue
            last_lines.append(line)
            if len(last_lines) > 8:
                last_lines.pop(0)
            match = ARIA2_PROGRESS_RE.search(line)
            if match:
                task.downloaded_text = match.group(1)
                task.total_text = match.group(2)
                task.progress = float(match.group(3))
                task.speed_text = f"{match.group(4)}/s"
                task.eta_text = match.group(5) or "--"

        rc = proc.wait()
        if task._cancel_flag:
            return
        if rc != 0:
            err_tail = " | ".join(last_lines[-2:]) if last_lines else f"aria2c exit code {rc}"
            raise RuntimeError(f"aria2c 下载失败: {err_tail}")

    def _download_with_httpx(
        self,
        task: DownloadTask,
        url: str,
        headers: Dict[str, str],
        dest_file: Path,
    ) -> None:
        part_file = Path(str(dest_file) + ".part")
        if part_file.is_symlink():
            raise ValueError("不允许写入软链接临时文件")
        existing_bytes = part_file.stat().st_size if part_file.exists() else 0
        req_headers = dict(headers)
        req_headers["Accept-Encoding"] = "identity"
        if existing_bytes > 0:
            req_headers["Range"] = f"bytes={existing_bytes}-"

        def _fmt_bytes(num: float) -> str:
            if num >= 1024 ** 3:
                return f"{num / (1024 ** 3):.2f}GB"
            if num >= 1024 ** 2:
                return f"{num / (1024 ** 2):.1f}MB"
            if num >= 1024:
                return f"{num / 1024:.0f}KB"
            return f"{int(num)}B"

        with httpx.Client(follow_redirects=True, timeout=60.0) as client:
            with client.stream("GET", url, headers=req_headers) as resp:
                if resp.status_code in (401, 403):
                    raise RuntimeError(f"鉴权被拒绝 (HTTP {resp.status_code})，请检查 HuggingFace 或 Civitai Token 配置")
                if resp.status_code not in (200, 206):
                    raise RuntimeError(f"下载请求失败 (HTTP {resp.status_code})")

                is_partial = resp.status_code == 206
                mode = "ab" if (is_partial and existing_bytes > 0) else "wb"
                if mode == "wb":
                    existing_bytes = 0

                content_len = int(resp.headers.get("content-length") or 0)
                total_bytes = (existing_bytes + content_len) if content_len > 0 else 0
                if is_partial:
                    match = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", resp.headers.get("content-range", ""))
                    if not match or int(match[1]) != existing_bytes or int(match[2]) + 1 != int(match[3]):
                        raise RuntimeError("续传范围不匹配，已保留临时文件")
                    total_bytes = int(match[3])
                task.total_text = _fmt_bytes(total_bytes) if total_bytes > 0 else "未知"

                downloaded = existing_bytes
                last_tick = time.time()
                bytes_since_tick = 0

                with part_file.open(mode) as fp:
                    for chunk in resp.iter_bytes(chunk_size=1024 * 256):
                        if task._cancel_flag:
                            return
                        fp.write(chunk)
                        downloaded += len(chunk)
                        bytes_since_tick += len(chunk)

                        now = time.time()
                        elapsed = now - last_tick
                        if elapsed >= 0.5:
                            speed = bytes_since_tick / elapsed
                            task.downloaded_text = _fmt_bytes(downloaded)
                            task.speed_text = f"{_fmt_bytes(speed)}/s"
                            if total_bytes > 0:
                                task.progress = min(99.9, downloaded / total_bytes * 100.0)
                                remain = max(0, total_bytes - downloaded)
                                eta_sec = int(remain / speed) if speed > 1 else 0
                                task.eta_text = f"{eta_sec}s" if eta_sec < 60 else f"{eta_sec // 60}m{eta_sec % 60}s"
                            last_tick = now
                            bytes_since_tick = 0

        if not task._cancel_flag:
            if (total_bytes and downloaded != total_bytes) or (not downloaded and dest_file.suffix.lower() in MODEL_EXTENSIONS):
                raise RuntimeError("下载文件长度异常，已保留原文件")
            part_file.replace(dest_file)


download_manager = ModelDownloadManager()
