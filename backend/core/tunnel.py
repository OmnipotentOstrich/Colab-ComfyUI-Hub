import collections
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
from typing import Any, Deque, Dict, List, Optional

from backend.core.auth import auth_manager
from backend.core.config import (
    COMFY_PORT,
    HUB_PORT,
    QWEN_API_PORT,
    RUNTIME_STATE_DIR,
    STATUS_FILE_PATH,
)

PUBLIC_TUNNEL_URL_REGEX = re.compile(
    r"https://[a-zA-Z0-9-]+\.(?:trycloudflare\.com|lhr\.life|lhr\.rocks|lhrtunnel\.link)"
)


class TunnelProcess:
    def __init__(self, name: str, local_port: int, colab_proxy_env: str) -> None:
        self.name = name
        self.local_port = local_port
        self.colab_proxy_url: Optional[str] = os.environ.get(colab_proxy_env, "").strip() or None
        self.provider: str = "cloudflare"  # cloudflare | localhost_run | external
        self.process: Optional[subprocess.Popen] = None
        self.public_url: Optional[str] = None
        self.status: str = "stopped"  # stopped | starting | running | error
        self.error: Optional[str] = None
        self.started_at: Optional[float] = None
        self.recent_logs: Deque[str] = collections.deque(maxlen=25)
        self._generation: int = 0
        self._lock = threading.RLock()

    def to_dict(self) -> Dict[str, Any]:
        with self._lock:
            alive = self.process is not None and self.process.poll() is None
            if self.status in ("starting", "running") and not alive and not self._has_external_override():
                if not self.public_url:
                    self.status = "error" if self.error else "stopped"
                else:
                    self.status = "stopped"
                    self.public_url = None
            return {
                "name": self.name,
                "local_port": self.local_port,
                "provider": self.provider,
                "status": self.status,
                "public_url": self.public_url,
                "colab_proxy_url": self.colab_proxy_url,
                "error": self.error,
                "started_at": self.started_at,
                "pid": self.process.pid if alive and self.process else None,
                "recent_logs": list(self.recent_logs)[-6:],
            }

    def _has_external_override(self) -> bool:
        return self.name == "hub" and bool(os.environ.get("HUB_EXTERNAL_URL"))


class DualTunnelManager:
    """Manages two independent HTTPS tunnels (:8000 Hub & :8188 ComfyUI) with HTTP/2 IPv4 optimization & SSH fallback."""

    def __init__(self) -> None:
        self.tunnels: Dict[str, TunnelProcess] = {
            "hub": TunnelProcess("hub", HUB_PORT, "HUB_COLAB_PROXY_URL"),
            # Populated only after the authenticated loopback proxy is listening.
            "comfy": TunnelProcess("comfy", 0, "COMFY_COLAB_PROXY_URL"),
            "qwen": TunnelProcess("qwen", QWEN_API_PORT, "QWEN_COLAB_PROXY_URL"),
        }
        ext_url = os.environ.get("HUB_EXTERNAL_URL", "").strip()
        if ext_url:
            self.tunnels["hub"].provider = "external"
            self.tunnels["hub"].public_url = ext_url
            self.tunnels["hub"].status = "running"
            self.tunnels["hub"].started_at = time.time()

    def find_or_install_cloudflared(self) -> Optional[str]:
        for candidate in [shutil.which("cloudflared"), "/usr/local/bin/cloudflared"]:
            if candidate and Path(candidate).exists():
                return str(candidate)

        bin_dir = RUNTIME_STATE_DIR / "bin"
        bin_dir.mkdir(parents=True, exist_ok=True)
        sys_name = platform.system().lower()
        machine = platform.machine().lower()

        if sys_name == "linux":
            arch = "arm64" if ("aarch64" in machine or "arm64" in machine) else "amd64"
            target = bin_dir / "cloudflared"
            if target.exists() and target.stat().st_size > 1_000_000:
                target.chmod(0o755)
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

    def _terminate_proc(self, proc: Optional[subprocess.Popen]) -> None:
        if proc and proc.poll() is None:
            try:
                proc.terminate()
                proc.wait(timeout=2.5)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass

    def require_comfy_gateway(self) -> None:
        if not auth_manager.auth_enabled:
            raise ValueError("开启原生画布公网访问前，请先启用管理台访问口令")
        if self.tunnels["comfy"].local_port in (0, COMFY_PORT):
            raise ValueError("画布鉴权服务尚未就绪，无法开启公网隧道")

    def start_tunnel(self, name: str, provider: str = "auto") -> Dict[str, Any]:
        """
        provider: 'auto' (Cloudflare HTTP/2 IPv4 first, auto-fallback to localhost.run SSH after 14s or on 429 error)
                  | 'cloudflare'
                  | 'localhost_run'
        """
        if name not in self.tunnels:
            raise ValueError(f"Unknown tunnel: {name}")

        tunnel = self.tunnels[name]
        with tunnel._lock:
            if name == "comfy":
                self.require_comfy_gateway()
            if tunnel.process is not None and tunnel.process.poll() is None and tunnel.status in ("starting", "running"):
                if provider == "auto" or provider == tunnel.provider:
                    return tunnel.to_dict()
                self._terminate_proc(tunnel.process)

            tunnel._generation += 1
            gen = tunnel._generation
            tunnel.recent_logs.clear()
            tunnel.public_url = None
            tunnel.error = None
            tunnel.started_at = time.time()

            if provider in ("auto", "cloudflare"):
                cf_bin = self.find_or_install_cloudflared()
                if cf_bin:
                    self._spawn_cloudflare(tunnel, cf_bin, gen, allow_fallback=(provider == "auto"))
                    self._persist_status()
                    return tunnel.to_dict()
                elif provider == "cloudflare":
                    tunnel.status = "error"
                    tunnel.error = "未检测到 cloudflared 可执行文件"
                    self._persist_status()
                    return tunnel.to_dict()

            # Fallback or explicit localhost_run
            ssh_bin = shutil.which("ssh")
            if ssh_bin:
                self._spawn_localhost_run(tunnel, ssh_bin, gen)
            else:
                tunnel.status = "error"
                tunnel.error = "未检测到 cloudflared 或 ssh 客户端（本地调试请直接访问 http://127.0.0.1）"

            self._persist_status()
            return tunnel.to_dict()

    def _spawn_cloudflare(self, tunnel: TunnelProcess, binary: str, gen: int, allow_fallback: bool) -> None:
        tunnel.provider = "cloudflare"
        tunnel.status = "starting"
        # Force HTTP/2 over TCP and IPv4 to avoid Colab Docker UDP/QUIC drops & IPv6 blackholes!
        cmd: List[str] = [
            binary,
            "tunnel",
            "--url",
            f"http://127.0.0.1:{tunnel.local_port}",
            "--protocol",
            "http2",
            "--edge-ip-version",
            "4",
            "--no-autoupdate",
        ]
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
        )
        tunnel.process = proc
        threading.Thread(
            target=self._watch_tunnel_output,
            args=(tunnel, proc, gen, allow_fallback),
            daemon=True,
        ).start()
        if allow_fallback:
            threading.Thread(
                target=self._fallback_watchdog,
                args=(tunnel, proc, gen),
                daemon=True,
            ).start()

    def _spawn_localhost_run(self, tunnel: TunnelProcess, ssh_bin: str, gen: int) -> None:
        tunnel.provider = "localhost_run"
        tunnel.status = "starting"
        tunnel.error = None
        cmd: List[str] = [
            ssh_bin,
            "-T",
            "-n",
            "-o",
            "StrictHostKeyChecking=no",
            "-o",
            "UserKnownHostsFile=/dev/null",
            "-o",
            "BatchMode=yes",
            "-o",
            "ConnectTimeout=10",
            "-o",
            "ServerAliveInterval=30",
            "-R",
            f"80:127.0.0.1:{tunnel.local_port}",
            "nokey@localhost.run",
        ]
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
        )
        tunnel.process = proc
        threading.Thread(
            target=self._watch_tunnel_output,
            args=(tunnel, proc, gen, False),
            daemon=True,
        ).start()

    def _fallback_watchdog(self, tunnel: TunnelProcess, cf_proc: subprocess.Popen, gen: int) -> None:
        """If Cloudflare Quick Tunnel stalls >14s (e.g. edge timeout/rate-limit), auto-switch to localhost.run SSH."""
        time.sleep(14.0)
        ssh_bin = shutil.which("ssh")
        if not ssh_bin or os.name == "nt":
            return
        with tunnel._lock:
            if tunnel._generation != gen or tunnel.public_url or tunnel.status == "stopped":
                return
            tunnel.recent_logs.append("[auto-fallback] Cloudflare 隧道超过 14s 未分配域名，自动切换至 localhost.run SSH 穿透...")
            self._terminate_proc(cf_proc)
            self._spawn_localhost_run(tunnel, ssh_bin, gen)
        self._persist_status()

    def _watch_tunnel_output(
        self,
        tunnel: TunnelProcess,
        proc: subprocess.Popen,
        gen: int,
        allow_fallback: bool,
    ) -> None:
        assert proc.stdout is not None
        RUNTIME_STATE_DIR.mkdir(parents=True, exist_ok=True)
        log_path = RUNTIME_STATE_DIR / f"tunnel_{tunnel.name}.log"
        hit_rate_limit = False

        try:
            with log_path.open("a", encoding="utf-8", errors="replace") as lf:
                for raw_line in proc.stdout:
                    line = raw_line.strip()
                    if not line:
                        continue
                    lf.write(line + "\n")
                    lf.flush()

                    with tunnel._lock:
                        if tunnel._generation != gen:
                            return
                        tunnel.recent_logs.append(line)

                    if "429 Too Many Requests" in line or "unmarshal quick Tunnel" in line or "error code: 1015" in line:
                        hit_rate_limit = True

                    match = PUBLIC_TUNNEL_URL_REGEX.search(line)
                    if match:
                        url = match.group(0)
                        with tunnel._lock:
                            if tunnel._generation == gen:
                                tunnel.public_url = url
                                tunnel.status = "running"
                                tunnel.error = None
                        self._persist_status()
        except Exception as exc:
            with tunnel._lock:
                if tunnel._generation == gen:
                    tunnel.recent_logs.append(f"[watcher-error] {exc}")
        finally:
            rc = proc.poll()
            switched = False
            with tunnel._lock:
                if tunnel._generation == gen and tunnel.process is proc:
                    # If Cloudflare exited immediately due to 429 rate-limit on shared Colab IP, auto-fallback to SSH tunnel!
                    ssh_bin = shutil.which("ssh")
                    if allow_fallback and not tunnel.public_url and ssh_bin and os.name != "nt":
                        reason = "Cloudflare 共享 IP 触发限流 (429)" if hit_rate_limit else f"cloudflared 退出 (code={rc})"
                        tunnel.recent_logs.append(f"[auto-fallback] {reason}，正在自动切换至 localhost.run SSH 隧道...")
                        self._spawn_localhost_run(tunnel, ssh_bin, gen)
                        switched = True
                    else:
                        if tunnel.status != "stopped":
                            tunnel.status = "stopped" if rc == 0 else "error"
                            if hit_rate_limit:
                                tunnel.error = "Cloudflare 免费隧道在该 Colab 节点触发 429 限流，已可改用 Colab 原生代理或 SSH 备选隧道"
                            elif rc not in (0, None) and not tunnel.error:
                                last_hint = tunnel.recent_logs[-1] if tunnel.recent_logs else ""
                                tunnel.error = f"隧道进程退出 (code={rc}) {last_hint[:120]}"
                        tunnel.public_url = None
            if not switched:
                self._persist_status()
            else:
                self._persist_status()

    def stop_tunnel(self, name: str) -> Dict[str, Any]:
        if name not in self.tunnels:
            raise ValueError(f"Unknown tunnel: {name}")
        tunnel = self.tunnels[name]
        with tunnel._lock:
            tunnel._generation += 1
            tunnel.status = "stopped"
            tunnel.public_url = None
            tunnel.error = None
            self._terminate_proc(tunnel.process)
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
            "qwen": self.tunnels["qwen"].to_dict(),
            "local_hub_url": f"http://127.0.0.1:{HUB_PORT}",
            "local_comfy_url": f"http://127.0.0.1:{COMFY_PORT}",
            "local_qwen_api_url": f"http://127.0.0.1:{QWEN_API_PORT}/v1",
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
