import os
import re
import shutil
from pathlib import Path
from typing import Any, Dict, List, Optional

import yaml

from backend.core.config import COMFY_DIR, RUNTIME_STATE_DIR, WORKSPACE_ROOT, settings_manager

MODEL_SUBDIRS: List[str] = [
    "checkpoints",
    "diffusion_models",
    "unet",
    "loras",
    "vae",
    "text_encoders",
    "clip",
    "LLM",
    "controlnet",
    "clip_vision",
    "upscale_models",
    "latent_upscale_models",
    "style_models",
    "embeddings",
    "ipadapter",
    "animatediff_models",
    "audio_encoders",
    "sams",
    "ultralytics",
    "insightface",
    "pulid",
    "florence2",
    "hypernetworks",
    "photomaker",
    "gligen",
    "vae_approx",
]

_SAFE_SUBDIR_RE = re.compile(r"^[a-zA-Z0-9._-]+(?:/[a-zA-Z0-9._-]+)*$")


def sanitize_model_subdir(subdir: str) -> str:
    """Validate and normalize a relative subdirectory under ComfyUI/models (supports nested paths like ultralytics/bbox)."""
    cleaned = (subdir or "").strip().replace("\\", "/").strip("/")
    if cleaned.startswith("models/"):
        cleaned = cleaned[len("models/") :].strip("/")
    if not cleaned or ".." in cleaned.split("/") or not _SAFE_SUBDIR_RE.match(cleaned):
        raise ValueError(f"非法的模型子目录名称: {subdir}")
    return cleaned


class HybridStorageManager:
    """Manages Colab fast temporary disk + Google Drive selective persistence & zero-copy extra_model_paths.yaml."""

    def ensure_directories(self) -> Dict[str, str]:
        WORKSPACE_ROOT.mkdir(parents=True, exist_ok=True)
        RUNTIME_STATE_DIR.mkdir(parents=True, exist_ok=True)

        local_output = COMFY_DIR / "output"
        local_input = COMFY_DIR / "input"
        local_workflows = COMFY_DIR / "user" / "default" / "workflows"
        for d in [local_output, local_input, local_workflows]:
            d.mkdir(parents=True, exist_ok=True)
        for sub in MODEL_SUBDIRS:
            (COMFY_DIR / "models" / sub).mkdir(parents=True, exist_ok=True)

        result = {
            "comfy_dir": str(COMFY_DIR),
            "active_output_dir": str(self.get_output_dir()),
            "active_workflows_dir": str(self.get_workflows_dir()),
            "active_quick_apps_dir": str(self.get_quick_apps_dir()),
            "gdrive_mounted": str(settings_manager.gdrive_available),
        }

        if settings_manager.gdrive_available:
            hub_dir = settings_manager.gdrive_hub_dir
            for sub in ["output", "workflows", "quick_apps", "config"]:
                (hub_dir / sub).mkdir(parents=True, exist_ok=True)
            for msub in MODEL_SUBDIRS:
                (hub_dir / "models" / msub).mkdir(parents=True, exist_ok=True)

            # Sync / link native ComfyUI workflows folder on POSIX (Colab Linux)
            self._sync_workflows_link(local_workflows, hub_dir / "workflows")
            # Auto-symlink all Google Drive models into /content/ComfyUI/models/* so third-party nodes (like LLM/Florence2/InsightFace) that ignore extra_model_paths.yaml also find them!
            if settings_manager.get_all().get("enable_gdrive_models", True):
                self.sync_gdrive_models_symlinks()

        return result

    def sync_gdrive_models_symlinks(self) -> int:
        """
        Create zero-copy symlinks in COMFY_DIR/models/<subdir>/<entry> for every file/folder stored in
        Google Drive ComfyUI_Hub/models/<subdir>/<entry>. Ensures 100% compatibility with custom nodes
        (such as models/LLM, pulid, insightface, sams) that hardcode ComfyUI/models/<subdir> paths.
        """
        if os.name == "nt" or not settings_manager.gdrive_available:
            return 0
        if not settings_manager.get_all().get("enable_gdrive_models", True):
            return 0

        gdrive_models_root = settings_manager.gdrive_hub_dir / "models"
        if not gdrive_models_root.exists():
            return 0

        linked_count = 0
        local_models_root = COMFY_DIR / "models"
        local_models_root.mkdir(parents=True, exist_ok=True)

        for g_sub in gdrive_models_root.iterdir():
            if not g_sub.is_dir() or g_sub.name.startswith("."):
                continue
            l_sub = local_models_root / g_sub.name
            l_sub.mkdir(parents=True, exist_ok=True)

            # Clean broken symlinks inside local subdir
            for existing_local in l_sub.iterdir():
                if existing_local.is_symlink() and not existing_local.exists():
                    try:
                        existing_local.unlink()
                    except OSError:
                        pass

            for item in g_sub.iterdir():
                if item.name.startswith(".") or item.name.endswith(".aria2"):
                    continue
                dest_link = l_sub / item.name
                if dest_link.exists() or dest_link.is_symlink():
                    continue
                try:
                    os.symlink(str(item), str(dest_link), target_is_directory=item.is_dir())
                    linked_count += 1
                except OSError:
                    pass
        return linked_count

    def _sync_workflows_link(self, local_wf: Path, gdrive_wf: Path) -> None:
        """On Linux/Colab, bridge ComfyUI's native user/default/workflows folder directly into Google Drive."""
        if os.name == "nt":
            return
        try:
            if local_wf.is_symlink():
                return
            if local_wf.exists():
                for item in local_wf.iterdir():
                    dest = gdrive_wf / item.name
                    if not dest.exists() and item.is_file():
                        shutil.copy2(item, dest)
                shutil.rmtree(local_wf)
            local_wf.parent.mkdir(parents=True, exist_ok=True)
            os.symlink(str(gdrive_wf), str(local_wf), target_is_directory=True)
        except Exception:
            local_wf.mkdir(parents=True, exist_ok=True)

    def get_output_dir(self) -> Path:
        cfg = settings_manager.get_all()
        if settings_manager.gdrive_available and cfg.get("enable_gdrive_output", True):
            out = settings_manager.gdrive_hub_dir / "output"
            out.mkdir(parents=True, exist_ok=True)
            return out
        out = COMFY_DIR / "output"
        out.mkdir(parents=True, exist_ok=True)
        return out

    def get_input_dir(self) -> Path:
        inp = COMFY_DIR / "input"
        inp.mkdir(parents=True, exist_ok=True)
        return inp

    def get_workflows_dir(self) -> Path:
        if settings_manager.gdrive_available:
            wf = settings_manager.gdrive_hub_dir / "workflows"
            wf.mkdir(parents=True, exist_ok=True)
            return wf
        wf = COMFY_DIR / "user" / "default" / "workflows"
        wf.mkdir(parents=True, exist_ok=True)
        return wf

    def get_quick_apps_dir(self) -> Path:
        if settings_manager.gdrive_available:
            qa = settings_manager.gdrive_hub_dir / "quick_apps"
            qa.mkdir(parents=True, exist_ok=True)
            return qa
        qa = RUNTIME_STATE_DIR / "quick_apps"
        qa.mkdir(parents=True, exist_ok=True)
        return qa

    def list_available_model_subdirs(self) -> List[str]:
        """Return standard subdirs merged with any dynamic folders created by ComfyUI or custom nodes."""
        merged: List[str] = list(MODEL_SUBDIRS)
        seen_exact = set(merged)
        roots = [COMFY_DIR / "models"]
        if settings_manager.gdrive_available:
            roots.append(settings_manager.gdrive_hub_dir / "models")
        for r in roots:
            if not r.exists():
                continue
            try:
                for entry in sorted(r.iterdir(), key=lambda p: p.name.lower()):
                    if entry.is_dir() and not entry.name.startswith(".") and entry.name not in seen_exact:
                        merged.append(entry.name)
                        seen_exact.add(entry.name)
            except OSError:
                pass
        return merged

    def get_model_target_dir(self, subdir: str, target_location: str = "local") -> Path:
        clean_sub = sanitize_model_subdir(subdir)
        if target_location == "gdrive" and settings_manager.gdrive_available:
            dest = settings_manager.gdrive_hub_dir / "models" / clean_sub
        else:
            dest = COMFY_DIR / "models" / clean_sub
        dest.mkdir(parents=True, exist_ok=True)
        return dest

    def write_extra_model_paths_yaml(self) -> Optional[Path]:
        """Generate extra_model_paths.yaml so ComfyUI zero-copy loads Google Drive models alongside temp models."""
        cfg = settings_manager.get_all()
        yaml_path = RUNTIME_STATE_DIR / "extra_model_paths.yaml"
        if not (settings_manager.gdrive_available and cfg.get("enable_gdrive_models", True)):
            if yaml_path.exists():
                try:
                    yaml_path.unlink()
                except Exception:
                    pass
            return None

        gdrive_models_base = settings_manager.gdrive_hub_dir / "models"
        gdrive_models_base.mkdir(parents=True, exist_ok=True)
        for sub in MODEL_SUBDIRS:
            (gdrive_models_base / sub).mkdir(parents=True, exist_ok=True)

        mapping: Dict[str, Any] = {
            "colab_gdrive_hub": {
                "base_path": str(gdrive_models_base),
                "checkpoints": "checkpoints",
                "diffusion_models": "diffusion_models\nunet",
                "unet": "unet\ndiffusion_models",
                "loras": "loras",
                "vae": "vae",
                "text_encoders": "text_encoders\nclip",
                "clip": "clip\ntext_encoders",
                "LLM": "LLM",
                "controlnet": "controlnet",
                "clip_vision": "clip_vision",
                "upscale_models": "upscale_models",
                "latent_upscale_models": "latent_upscale_models",
                "style_models": "style_models",
                "embeddings": "embeddings",
                "ipadapter": "ipadapter",
                "animatediff_models": "animatediff_models",
                "audio_encoders": "audio_encoders",
                "sams": "sams",
                "ultralytics": "ultralytics",
                "insightface": "insightface",
                "pulid": "pulid",
            }
        }
        yaml_path.write_text(yaml.safe_dump(mapping, allow_unicode=True, sort_keys=False), encoding="utf-8")
        return yaml_path

    @staticmethod
    def _dir_size_bytes(path: Path) -> int:
        if not path.exists():
            return 0
        total = 0
        try:
            for root, _, files in os.walk(path):
                for fname in files:
                    fpath = Path(root) / fname
                    try:
                        if not fpath.is_symlink():
                            total += fpath.stat().st_size
                    except OSError:
                        pass
        except OSError:
            pass
        return total

    def get_storage_breakdown(self) -> Dict[str, Any]:
        local_models_bytes = self._dir_size_bytes(COMFY_DIR / "models")
        comfy_temp_bytes = self._dir_size_bytes(COMFY_DIR / "temp")
        comfy_input_bytes = self._dir_size_bytes(COMFY_DIR / "input")
        downloads_cache_bytes = self._dir_size_bytes(RUNTIME_STATE_DIR / "downloads_tmp")
        pip_cache_dir = Path.home() / ".cache" / "pip"
        pip_cache_bytes = self._dir_size_bytes(pip_cache_dir) if IS_COLAB_OR_POSIX() else 0
        output_bytes = self._dir_size_bytes(self.get_output_dir())
        gdrive_models_bytes = (
            self._dir_size_bytes(settings_manager.gdrive_hub_dir / "models")
            if settings_manager.gdrive_available
            else 0
        )

        def _mb(b: int) -> float:
            return round(b / (1024 ** 2), 1)

        def _gb(b: int) -> float:
            return round(b / (1024 ** 3), 2)

        cleanable_bytes = comfy_temp_bytes + downloads_cache_bytes + pip_cache_bytes

        return {
            "gdrive_mounted": settings_manager.gdrive_available,
            "gdrive_hub_dir": str(settings_manager.gdrive_hub_dir) if settings_manager.gdrive_available else None,
            "active_output_dir": str(self.get_output_dir()),
            "items": [
                {
                    "key": "local_models",
                    "label": "Colab 临时盘模型 (Models)",
                    "size_mb": _mb(local_models_bytes),
                    "size_gb": _gb(local_models_bytes),
                    "location": "local",
                    "cleanable": False,
                },
                {
                    "key": "outputs",
                    "label": "生成图库输出 (Output)",
                    "size_mb": _mb(output_bytes),
                    "size_gb": _gb(output_bytes),
                    "location": "gdrive" if (settings_manager.gdrive_available and settings_manager.get_all().get("enable_gdrive_output", True)) else "local",
                    "cleanable": False,
                },
                {
                    "key": "gdrive_models",
                    "label": "Google Drive 共享模型库",
                    "size_mb": _mb(gdrive_models_bytes),
                    "size_gb": _gb(gdrive_models_bytes),
                    "location": "gdrive",
                    "cleanable": False,
                },
                {
                    "key": "comfy_temp",
                    "label": "ComfyUI 预览与运行时临时文件 (temp)",
                    "size_mb": _mb(comfy_temp_bytes),
                    "size_gb": _gb(comfy_temp_bytes),
                    "location": "local",
                    "cleanable": True,
                },
                {
                    "key": "comfy_input",
                    "label": "上传参考图缓存 (input)",
                    "size_mb": _mb(comfy_input_bytes),
                    "size_gb": _gb(comfy_input_bytes),
                    "location": "local",
                    "cleanable": True,
                },
                {
                    "key": "system_cache",
                    "label": "下载碎片与 Pip 缓存",
                    "size_mb": _mb(downloads_cache_bytes + pip_cache_bytes),
                    "size_gb": _gb(downloads_cache_bytes + pip_cache_bytes),
                    "location": "local",
                    "cleanable": True,
                },
            ],
            "cleanable_mb": _mb(cleanable_bytes),
        }

    def clean_caches(self, include_input: bool = False) -> Dict[str, Any]:
        freed = 0
        targets = [COMFY_DIR / "temp", RUNTIME_STATE_DIR / "downloads_tmp"]
        if IS_COLAB_OR_POSIX():
            targets.append(Path.home() / ".cache" / "pip")
        if include_input:
            targets.append(COMFY_DIR / "input")

        for folder in targets:
            if folder.exists():
                freed += self._dir_size_bytes(folder)
                for child in folder.iterdir():
                    try:
                        if child.is_dir() and not child.is_symlink():
                            shutil.rmtree(child, ignore_errors=True)
                        else:
                            child.unlink(missing_ok=True)
                    except Exception:
                        pass

        # Also clean orphan .aria2 / partial files inside local model directories
        models_root = COMFY_DIR / "models"
        if models_root.exists():
            for aria_file in models_root.rglob("*.aria2"):
                try:
                    freed += aria_file.stat().st_size
                    aria_file.unlink(missing_ok=True)
                except Exception:
                    pass

        return {
            "freed_mb": round(freed / (1024 ** 2), 1),
            "freed_gb": round(freed / (1024 ** 3), 2),
        }


def IS_COLAB_OR_POSIX() -> bool:
    return os.name != "nt"


storage_manager = HybridStorageManager()
