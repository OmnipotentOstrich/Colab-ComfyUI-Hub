import json
import os
import secrets
import threading
from pathlib import Path
from typing import Any, Dict


def _detect_colab() -> bool:
    if os.environ.get("COLAB_RELEASE_TAG") or os.environ.get("COLAB_GPU") is not None:
        return True
    return Path("/content").exists() and os.name != "nt"


IS_COLAB: bool = _detect_colab()
PROJECT_ROOT: Path = Path(__file__).resolve().parents[2]
PRESETS_DIR: Path = PROJECT_ROOT / "presets"
STATIC_DIR: Path = PROJECT_ROOT / "backend" / "static"

# Workspace directory (/content on Colab, .hub_runtime locally)
_default_workspace = Path("/content") if IS_COLAB else (PROJECT_ROOT / ".hub_runtime")
WORKSPACE_ROOT: Path = Path(os.environ.get("HUB_WORKSPACE_DIR", str(_default_workspace))).resolve()
COMFY_DIR: Path = Path(os.environ.get("HUB_COMFY_DIR", str(WORKSPACE_ROOT / "ComfyUI"))).resolve()

# Google Drive paths
_default_gdrive_mount = Path("/content/drive/MyDrive") if IS_COLAB else (WORKSPACE_ROOT / "mock_gdrive")
GDRIVE_MOUNT_ROOT: Path = Path(os.environ.get("HUB_GDRIVE_MOUNT", str(_default_gdrive_mount))).resolve()
GDRIVE_FOLDER_NAME: str = os.environ.get("HUB_GDRIVE_FOLDER", "ComfyUI_Hub").strip() or "ComfyUI_Hub"

# Ports
HUB_PORT: int = int(os.environ.get("HUB_PORT", "8000"))
QWEN_API_PORT: int = int(os.environ.get("QWEN_API_PORT", "8001"))
COMFY_PORT: int = int(os.environ.get("COMFY_PORT", "8188"))
COMFY_HOST: str = os.environ.get("COMFY_HOST", "127.0.0.1")
OLLAMA_PORT: int = int(os.environ.get("OLLAMA_PORT", "11434"))
HF_WORKER_PORT: int = int(os.environ.get("HF_WORKER_PORT", "11435"))
LLAMA_SERVER_PORT: int = int(os.environ.get("LLAMA_SERVER_PORT", "11436"))

# Runtime status file (read by Colab .ipynb launcher to display URL & PIN)
RUNTIME_STATE_DIR: Path = WORKSPACE_ROOT / ".comfy_hub"
STATUS_FILE_PATH: Path = RUNTIME_STATE_DIR / "hub_status.json"

DEFAULT_SETTINGS: Dict[str, Any] = {
    "hf_token": "",
    "civitai_token": "",
    "comfy_extra_args": "",
    "vram_mode": "auto",  # auto | highvram | normalvram | lowvram | cpu
    "fp16_vae": True,
    "disable_mmap_on_gdrive": True,
    "enable_gdrive_models": True,
    "enable_gdrive_output": True,
    "enable_gdrive_nodes": True,
    "auto_start_tunnel": False,
    "auto_start_comfy_tunnel": False,
    "default_download_target": "local",  # local (Colab fast disk) | gdrive
    "qwen_storage_location": "local",  # local | gdrive
    "qwen_api_key": "",
    "qwen_api_require_key": True,
}


class SettingsManager:
    """Thread-safe persistent settings backed by Google Drive (when mounted) + local fallback."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        RUNTIME_STATE_DIR.mkdir(parents=True, exist_ok=True)
        self._local_path = RUNTIME_STATE_DIR / "settings.json"
        self._cache: Dict[str, Any] = dict(DEFAULT_SETTINGS)
        self.reload()

    @property
    def gdrive_available(self) -> bool:
        if os.environ.get("HUB_FORCE_GDRIVE") == "1":
            GDRIVE_MOUNT_ROOT.mkdir(parents=True, exist_ok=True)
            return True
        if IS_COLAB:
            # On Colab, /content/drive/MyDrive exists only when drive.mount('/content/drive') succeeded
            return GDRIVE_MOUNT_ROOT.exists() and Path("/content/drive").is_dir()
        return GDRIVE_MOUNT_ROOT.exists()

    @property
    def gdrive_hub_dir(self) -> Path:
        return GDRIVE_MOUNT_ROOT / GDRIVE_FOLDER_NAME

    def _active_settings_path(self) -> Path:
        if self.gdrive_available:
            cfg_dir = self.gdrive_hub_dir / "config"
            cfg_dir.mkdir(parents=True, exist_ok=True)
            return cfg_dir / "settings.json"
        return self._local_path

    def reload(self) -> Dict[str, Any]:
        with self._lock:
            merged = dict(DEFAULT_SETTINGS)
            # Load local first, then overlay Google Drive settings if available
            for candidate in [self._local_path, self._active_settings_path()]:
                if candidate.exists():
                    try:
                        data = json.loads(candidate.read_text(encoding="utf-8"))
                        if isinstance(data, dict):
                            merged.update(data)
                    except Exception:
                        pass
            self._cache = merged
            return dict(self._cache)

    def get_all(self) -> Dict[str, Any]:
        with self._lock:
            return dict(self._cache)

    def get_public(self) -> Dict[str, Any]:
        """Return settings safe for UI display (masking secret tokens)."""
        with self._lock:
            data = dict(self._cache)
            hf = data.pop("hf_token", "") or ""
            civ = data.pop("civitai_token", "") or ""
            data["has_hf_token"] = bool(hf)
            data["hf_token_preview"] = f"{hf[:4]}...{hf[-4:]}" if len(hf) > 8 else ("已配置" if hf else "")
            data["has_civitai_token"] = bool(civ)
            data["civitai_token_preview"] = f"{civ[:4]}...{civ[-4:]}" if len(civ) > 8 else ("已配置" if civ else "")
            if not self._cache.get("qwen_api_key"):
                self._cache["qwen_api_key"] = f"sk-colab-{secrets.token_hex(12)}"
            data["qwen_api_key"] = self._cache["qwen_api_key"]
            data["gdrive_mounted"] = self.gdrive_available
            data["gdrive_hub_path"] = str(self.gdrive_hub_dir) if self.gdrive_available else ""
            return data

    def update(self, patch: Dict[str, Any]) -> Dict[str, Any]:
        with self._lock:
            for k, v in patch.items():
                if k in DEFAULT_SETTINGS and v is not None:
                    if k in ("hf_token", "civitai_token") and isinstance(v, str):
                        v = v.strip()
                    self._cache[k] = v
            payload = json.dumps(self._cache, ensure_ascii=False, indent=2)
            self._local_path.write_text(payload, encoding="utf-8")
            active = self._active_settings_path()
            if active != self._local_path:
                try:
                    active.write_text(payload, encoding="utf-8")
                except Exception:
                    pass
            return self.get_public()


def resolve_initial_pin() -> str:
    raw = os.environ.get("HUB_ACCESS_PIN", "").strip()
    if raw.lower() in ("none", "off", "false", "disable", "disabled", "0"):
        return ""
    if raw:
        return raw
    # Generate a readable 8-char alphanumeric PIN (no ambiguous 0/O/1/I) and persist across hot-reloads
    if STATUS_FILE_PATH.exists():
        try:
            existing = json.loads(STATUS_FILE_PATH.read_text(encoding="utf-8")).get("access_pin")
            if existing:
                return str(existing)
        except Exception:
            pass
    alphabet = "23456789ABCDEFGHJKLMNPQRSTUVWXYZ"
    return "".join(secrets.choice(alphabet) for _ in range(8))


settings_manager = SettingsManager()
