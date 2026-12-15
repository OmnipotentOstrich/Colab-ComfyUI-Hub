import json
import os
import platform
import re
import shutil
import subprocess
import threading
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, Optional

from backend.core.auth import auth_manager
from backend.core.config import (
    COMFY_PORT,
    HUB_PORT,
    RUNTIME_STATE_DIR,
    STATUS_FILE_PATH,
)

TRYCLOUDFLARE_REGEX = re.compile(r"https://[a-zA-Z0-9-]+\.trycloudflare\.com")


class TunnelProcess:
    def __init__(self, name: str, local_port: int) -> None:
        self.name = name
        self.local_port = local_port
        self.process: Optional[subprocess.Popen] = None
        self.public_url: Optional[str] = None
        self.status: str = "stopped"  # stopped | starting | running | error
        self.error: Optional[str] = None
        self.started_at: Optional[float] = None
        self._lock = threading.RLock()

    def to_dict(self) -> Dict[str, Any]:
        with self._lock:
            alive = self.process is not None and self.process.poll() is None
            if self.status in ("starting", "running") and not alive and not self._has_external_override():
                self.status = "stopped"
                self.public_url = None
            return {
                "name": self.name,
                "local_port": self.local_port,
                "status": self.status,
                "public_url": self.public_url,
                "error": self.error,
                "started_at": self.started_at,
                "pid": self.process.pid if alive and self.process else None,
            }

    def _has_external_override(self) -> bool:
        return self.name == "hub" and bool(os.environ.get("HUB_EXTERNAL_URL"))


class DualTunnelManager:
    """Manages two independent cloudflared quick tunnels: one for Hub (:8000) and one for ComfyUI (:8188)."""

    def __init__(self) -> None:
        self.tunnels: Dict[str, TunnelProcess] = {
            "hub": TunnelProcess("hub", HUB_PORT),
            "comfy": TunnelProcess("comfy", COMFY_PORT),
        }
        ext_url = os.environ.get("HUB_EXTERNAL_URL", "").strip()
        if ext_url:
            self.tunnels["hub"].public_url = ext_url
            self.tunnels["hub"].status = "running"
            self.tunnels["hub"].started_at = time.time()

    def find_or_install_cloudflared(self) -> Optional[str]:
        existing = shutil.which("cloudflared")
        if existing:
            return existing

        bin_dir = RUNTIME_STATE_DIR / "bin"
        bin_dir.mkdir(parents=True, exist_ok=True)
        sys_name = platform.system().lower()
        machine = platform.machine().lower()

        if sys_name == "linux":
            arch = "arm64" if ("aarch64" in machine or "arm64" in machine) else "amd64"
            target = bin_dir / "cloudflared"
            if target.exists():
                return str(target)
            url = f"https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-{arch}"
            try:
                urllib.request.urlretrieve(url, str(target))
                target.chmod(0o755)
                return str(target)
            except Exception as exc:
                self.tunnels["hub"].error = f"自动下载 cloudflared 失败: {exc}"
                return None

        if sys_name == "windows":
            target = bin_dir / "cloudflared.exe"
            if target.exists():
                return str(target)
            return None

        return None

    def start_tunnel(self, name: str) -> Dict[str, Any]:
        if name not in self.tunnels:
            raise ValueError(f"Unknown tunnel: {name}")

        tunnel = self.tunnels[name]
        with tunnel._lock:
            if tunnel.process is not None and tunnel.process.poll() is None:
                return tunnel.to_dict()

            binary = self.find_or_install_cloudflared()
            if not binary:
                tunnel.status = "error"
                tunnel.error = (
                    "未检测到 cloudflared 可执行文件（Colab Linux 环境会自动下载；本地调试可直接通过 http://127.0.0.1 访问或安装 cloudflared）"
                )
                self._persist_status()
                return tunnel.to_dict()

            tunnel.status = "starting"
            tunnel.error = None
            tunnel.public_url = None
            tunnel.started_at = time.time()

            cmd = [
                binary,
                "tunnel",
                "--url",
                f"http://127.0.0.1:{tunnel.local_port}",
                "--no-autoupdate",
            ]
            try:
                proc = subprocess.Popen(
                    cmd,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    bufsize=1,
                )
                tunnel.process = proc
                threading.Thread(
                    target=self._watch_tunnel_output,
                    args=(tunnel, proc),
                    daemon=True,
                ).start()
            except Exception as exc:
                tunnel.status = "error"
                tunnel.error = str(exc)

            self._persist_status()
            return tunnel.to_dict()

    def _watch_tunnel_output(self, tunnel: TunnelProcess, proc: subprocess.Popen) -> None:
        assert proc.stdout is not None
        try:
            for line in proc.stdout:
                match = TRYCLOUDFLARE_REGEX.search(line)
                if match:
                    with tunnel._lock:
                        tunnel.public_url = match.group(0)
                        tunnel.status = "running"
                        tunnel.error = None
                    self._persist_status()
        except Exception:
            pass
        finally:
            rc = proc.poll()
            with tunnel._lock:
                if tunnel.process is proc:
                    if tunnel.status != "stopped":
                        tunnel.status = "stopped" if rc == 0 else "error"
                        if rc not in (0, None) and not tunnel.error:
                            tunnel.error = f"cloudflared 进程退出 (code={rc})"
                    tunnel.public_url = None
            self._persist_status()

    def stop_tunnel(self, name: str) -> Dict[str, Any]:
        if name not in self.tunnels:
            raise ValueError(f"Unknown tunnel: {name}")
        tunnel = self.tunnels[name]
        with tunnel._lock:
            tunnel.status = "stopped"
            tunnel.public_url = None
            tunnel.error = None
            if tunnel.process and tunnel.process.poll() is None:
                try:
                    tunnel.process.terminate()
                    tunnel.process.wait(timeout=3)
                except Exception:
                    try:
                        tunnel.process.kill()
                    except Exception:
                        pass
            tunnel.process = None
        self._persist_status()
        return tunnel.to_dict()

    def stop_all(self) -> None:
        for key in list(self.tunnels.keys()):
            self.stop_tunnel(key)

    def get_status(self) -> Dict[str, Any]:
        return {
            "hub": self.tunnels["hub"].to_dict(),
            "comfy": self.tunnels["comfy"].to_dict(),
            "local_hub_url": f"http://127.0.0.1:{HUB_PORT}",
            "local_comfy_url": f"http://127.0.0.1:{COMFY_PORT}",
        }

    def _persist_status(self) -> None:
        try:
            RUNTIME_STATE_DIR.mkdir(parents=True, exist_ok=True)
            payload = {
                "updated_at": time.time(),
                "hub_port": HUB_PORT,
                "comfy_port": COMFY_PORT,
                "access_pin": auth_manager.current_pin,
                "auth_enabled": auth_manager.auth_enabled,
                "tunnels": self.get_status(),
            }
            STATUS_FILE_PATH.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        except Exception:
            pass


tunnel_manager = DualTunnelManager()
