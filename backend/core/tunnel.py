import collections
import hashlib
import json
import os
import platform
import re
import secrets
import shutil
import subprocess
import threading
import time
import urllib.request
from pathlib import Path
from typing import Any, Deque, Dict, List, Optional, Tuple

from backend.core.auth import auth_manager
from backend.core.config import (
    COMFY_PORT,
    HUB_PORT,
    QWEN_API_PORT,
    RUNTIME_STATE_DIR,
    STATUS_FILE_PATH,
)

GRADIO_API_SERVER = "https://api.gradio.app/v3/tunnel-request"
GRADIO_FRPC_VERSION = "0.3"
GRADIO_FRPC_CHECKSUMS: Dict[str, str] = {
    "frpc_windows_amd64.exe": "14bc0ea470be5d67d79a07412bd21de8a0a179c6ac1116d7764f68e942dc9ceb",
    "frpc_linux_amd64": "c791d1f047b41ff5885772fc4bf20b797c6059bbd82abb9e31de15e55d6a57c4",
    "frpc_linux_arm64": "823ced25104de6dc3c9f4798dbb43f20e681207279e6ab89c40e2176ccbf70cd",
    "frpc_darwin_amd64": "930f8face3365810ce16689da81b7d1941fda4466225a7bbcbced9a2916a6e15",
    "frpc_darwin_arm64": "dfac50c690aca459ed5158fad8bfbe99f9282baf4166cf7c410a6673fbc1f327",
}

PUBLIC_TUNNEL_URL_REGEX = re.compile(
    r"https://[a-zA-Z0-9.-]+\.(?:gradio\.live|trycloudflare\.com|lhr\.life|lhr\.rocks|lhrtunnel\.link)"
)


class TunnelProcess:
    def __init__(self, name: str, local_port: int, colab_proxy_env: str) -> None:
        self.name = name
        self.local_port = local_port
        self.colab_proxy_url: Optional[str] = os.environ.get(colab_proxy_env, "").strip() or None
        self.provider: str = "cloudflare"  # gradio | cloudflare | localhost_run | external
        self.process: Optional[subprocess.Popen] = None
        self.public_url: Optional[str] = None
        self.status: str = "stopped"  # stopped | starting | running | error
        self.error: Optional[str] = None
        self.started_at: Optional[float] = None
        self.recent_logs: Deque[str] = collections.deque(maxlen=25)
        self._generation: int = 0
        self._edge_registered: bool = False
        self._desired_running: bool = False
        self._preparing: bool = False
        self._preferred_provider: str = "auto"
        self._heal_attempts: int = 0
        self._lock = threading.RLock()

    def to_dict(self) -> Dict[str, Any]:
        with self._lock:
            proc_alive = self.process is not None and self.process.poll() is None
            alive = self._preparing or proc_alive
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
                "pid": self.process.pid if proc_alive and self.process else None,
                "recent_logs": list(self.recent_logs)[-6:],
            }

    def _has_external_override(self) -> bool:
        return self.name == "hub" and bool(os.environ.get("HUB_EXTERNAL_URL"))


class DualTunnelManager:
    """Manages independent HTTPS tunnels (:8000 Hub, :8188 ComfyUI gateway, :8001 Qwen API) across Gradio FRP, Cloudflare HTTP/2, and SSH."""

    def __init__(self) -> None:
        self._install_lock = threading.Lock()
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

    @staticmethod
    def _resolve_auto_provider() -> str:
        explicit = os.environ.get("HUB_TUNNEL_PROVIDER", "").strip().lower()
        if explicit in ("gradio", "cloudflare", "localhost_run"):
            return explicit
        if os.environ.get("HUB_SUPERVISED") == "1":
            return "gradio"
        return "cloudflare"

    @staticmethod
    def _verify_sha256(path: Path, expected_sha: Optional[str]) -> bool:
        if not path.exists() or path.stat().st_size < 1_000_000:
            return False
        if not expected_sha:
            return True
        digest = hashlib.sha256()
        with path.open("rb") as fh:
            for chunk in iter(lambda: fh.read(65536), b""):
                digest.update(chunk)
        return digest.hexdigest().lower() == expected_sha.lower()

    def find_or_install_frpc(self) -> Optional[str]:
        with self._install_lock:
            sys_name = platform.system().lower()
            raw_machine = platform.machine().lower()
            if "aarch64" in raw_machine or "arm64" in raw_machine:
                arch = "arm64"
            elif "x86_64" in raw_machine or "amd64" in raw_machine:
                arch = "amd64"
            else:
                arch = raw_machine

            ext = ".exe" if os.name == "nt" else ""
            remote_name = f"frpc_{sys_name}_{arch}{ext}"
            expected_sha = GRADIO_FRPC_CHECKSUMS.get(remote_name)

            bin_dir = RUNTIME_STATE_DIR / "bin"
            bin_dir.mkdir(parents=True, exist_ok=True)
            local_target = bin_dir / f"frpc_{sys_name}_{arch}_v{GRADIO_FRPC_VERSION}{ext}"
            candidates = [
                Path("/usr/local/bin/frpc_gradio"),
                local_target,
                Path.home()
                / ".cache"
                / "huggingface"
                / "gradio"
                / "frpc"
                / f"frpc_{sys_name}_{arch}_v{GRADIO_FRPC_VERSION}{ext}",
            ]
            for cand in candidates:
                try:
                    if self._verify_sha256(cand, expected_sha):
                        if os.name != "nt":
                            cand.chmod(0o755)
                        return str(cand)
                except Exception:
                    continue

            if not expected_sha:
                return None

            url = f"https://cdn-media.huggingface.co/frpc-gradio-{GRADIO_FRPC_VERSION}/{remote_name}"
            tmp_target = bin_dir / f"{local_target.name}.{os.getpid()}.{threading.get_ident()}.tmp"
            try:
                req = urllib.request.Request(
                    url, headers={"User-Agent": "gradio/5.0 ColabComfyHub/1.0"}
                )
                with urllib.request.urlopen(req, timeout=25) as resp, tmp_target.open("wb") as out:
                    shutil.copyfileobj(resp, out)
                if not self._verify_sha256(tmp_target, expected_sha):
                    tmp_target.unlink(missing_ok=True)
                    raise RuntimeError("frpc SHA256 校验未通过")
                if os.name != "nt":
                    tmp_target.chmod(0o755)
                tmp_target.replace(local_target)
                return str(local_target)
            except Exception as exc:
                tmp_target.unlink(missing_ok=True)
                self.tunnels["hub"].recent_logs.append(f"[frpc-install] 自动下载 frpc 失败: {exc}")
                return None

    def _fetch_gradio_tunnel_server(self, tunnel_name: str) -> Tuple[str, int, Optional[str]]:
        req = urllib.request.Request(
            GRADIO_API_SERVER,
            headers={"User-Agent": "gradio/5.0 ColabComfyHub/1.0"},
        )
        with urllib.request.urlopen(req, timeout=10) as resp:
            raw = json.loads(resp.read().decode("utf-8"))
        payload = raw[0] if isinstance(raw, list) and raw else raw
        remote_host = str(payload["host"]).strip()
        remote_port = int(payload["port"])
        root_ca = payload.get("root_ca")
        cert_file: Optional[str] = None
        if root_ca:
            RUNTIME_STATE_DIR.mkdir(parents=True, exist_ok=True)
            cert_path = RUNTIME_STATE_DIR / f"gradio_ca_{tunnel_name}.pem"
            cert_path.write_text(str(root_ca), encoding="utf-8")
            cert_file = str(cert_path)
        return remote_host, remote_port, cert_file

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

    def start_tunnel(self, name: str, provider: str = "auto", force_restart: bool = False) -> Dict[str, Any]:
        """
        provider: 'auto' (Colab defaults to China-accessible 'gradio' *.gradio.live with auto-fallback to Cloudflare -> SSH)
                  | 'gradio'
                  | 'cloudflare'
                  | 'localhost_run'
        """
        if name not in self.tunnels:
            raise ValueError(f"Unknown tunnel: {name}")

        tunnel = self.tunnels[name]
        with tunnel._lock:
            if name == "comfy":
                self.require_comfy_gateway()
            if (
                not force_restart
                and (tunnel._preparing or (tunnel.process is not None and tunnel.process.poll() is None))
                and tunnel.status in ("starting", "running")
            ):
                if provider == "auto" or provider == tunnel.provider:
                    return tunnel.to_dict()
            self._terminate_proc(tunnel.process)
            tunnel.process = None

            if provider in ("gradio", "cloudflare", "localhost_run"):
                tunnel._preferred_provider = provider
                effective_provider = provider
            elif force_restart and tunnel._preferred_provider in ("gradio", "cloudflare", "localhost_run"):
                effective_provider = tunnel._preferred_provider
            else:
                effective_provider = self._resolve_auto_provider()

            allow_fallback = provider == "auto"
            tunnel._generation += 1
            gen = tunnel._generation
            tunnel._desired_running = True
            tunnel._preparing = False
            tunnel._edge_registered = False
            tunnel.recent_logs.clear()
            tunnel.public_url = None
            tunnel.error = None
            tunnel.started_at = time.time()

            if effective_provider == "gradio":
                self._spawn_gradio(tunnel, gen, allow_fallback=allow_fallback)
                self._persist_status()
                return tunnel.to_dict()

            if effective_provider == "cloudflare":
                cf_bin = self.find_or_install_cloudflared()
                if cf_bin:
                    self._spawn_cloudflare(tunnel, cf_bin, gen, allow_fallback=allow_fallback)
                    self._persist_status()
                    return tunnel.to_dict()
                elif not allow_fallback:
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
                tunnel.error = "未检测到可用的穿透客户端（本地调试请直接访问 http://127.0.0.1）"

            self._persist_status()
            return tunnel.to_dict()

    def _spawn_gradio(self, tunnel: TunnelProcess, gen: int, allow_fallback: bool) -> None:
        tunnel.provider = "gradio"
        tunnel.status = "starting"
        tunnel._preparing = True

        def _gradio_worker() -> None:
            proc: Optional[subprocess.Popen] = None
            try:
                frpc_bin = self.find_or_install_frpc()
                if not frpc_bin:
                    raise RuntimeError("未能准备 Gradio frpc 客户端")
                remote_host, remote_port, cert_file = self._fetch_gradio_tunnel_server(tunnel.name)
                share_token = secrets.token_urlsafe(32)
                cmd: List[str] = [
                    frpc_bin,
                    "http",
                    "-n",
                    share_token,
                    "-l",
                    str(tunnel.local_port),
                    "-i",
                    "127.0.0.1",
                    "--uc",
                    "--sd",
                    "random",
                    "--ue",
                    "--server_addr",
                    f"{remote_host}:{remote_port}",
                    "--disable_log_color",
                ]
                if cert_file:
                    cmd.extend(["--tls_enable", "--tls_trusted_ca_file", cert_file])

                with tunnel._lock:
                    if tunnel._generation != gen or not tunnel._desired_running or tunnel.status == "stopped":
                        tunnel._preparing = False
                        return
                    proc = subprocess.Popen(
                        cmd,
                        stdout=subprocess.PIPE,
                        stderr=subprocess.STDOUT,
                        text=True,
                        encoding="utf-8",
                        errors="replace",
                        bufsize=1,
                        start_new_session=(os.name != "nt"),
                    )
                    tunnel.process = proc
                    tunnel._preparing = False
            except Exception as exc:
                with tunnel._lock:
                    if tunnel._generation != gen:
                        return
                    tunnel._preparing = False
                    tunnel.recent_logs.append(f"[gradio-error] {exc}")
                    if allow_fallback:
                        cf_bin = self.find_or_install_cloudflared()
                        if cf_bin:
                            tunnel.recent_logs.append(
                                f"[auto-fallback] Gradio 直通初始化失败 ({exc})，自动切换至 Cloudflare 隧道..."
                            )
                            self._spawn_cloudflare(tunnel, cf_bin, gen, allow_fallback=True)
                            self._persist_status()
                            return
                        ssh_bin = shutil.which("ssh")
                        if ssh_bin and os.name != "nt":
                            tunnel.recent_logs.append(
                                f"[auto-fallback] Gradio 直通初始化失败 ({exc})，自动切换至 SSH 隧道..."
                            )
                            self._spawn_localhost_run(tunnel, ssh_bin, gen)
                            self._persist_status()
                            return
                    tunnel.status = "error"
                    tunnel.error = f"Gradio 国内直通隧道启动失败: {exc}"
                self._persist_status()
                return

            if allow_fallback and proc is not None:
                threading.Thread(
                    target=self._gradio_fallback_watchdog,
                    args=(tunnel, proc, gen),
                    daemon=True,
                ).start()
            if proc is not None:
                self._watch_tunnel_output(tunnel, proc, gen, allow_fallback)

        threading.Thread(target=_gradio_worker, daemon=True).start()

    def _gradio_fallback_watchdog(self, tunnel: TunnelProcess, gradio_proc: subprocess.Popen, gen: int) -> None:
        """If Gradio FRP fails to yield a *.gradio.live URL within 18s, auto-fallback to Cloudflare / SSH."""
        time.sleep(18.0)
        if os.name == "nt":
            return
        with tunnel._lock:
            if (
                tunnel._generation != gen
                or tunnel.provider != "gradio"
                or tunnel.public_url
                or tunnel.status == "stopped"
            ):
                return
            tunnel.recent_logs.append("[auto-fallback] Gradio 隧道未在 18s 内就绪，自动切换至备选穿透线路...")
            self._terminate_proc(gradio_proc)
            cf_bin = self.find_or_install_cloudflared()
            if cf_bin:
                self._spawn_cloudflare(tunnel, cf_bin, gen, allow_fallback=True)
            else:
                ssh_bin = shutil.which("ssh")
                if ssh_bin:
                    self._spawn_localhost_run(tunnel, ssh_bin, gen)
        self._persist_status()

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
            "--grace-period",
            "5s",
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
            start_new_session=(os.name != "nt"),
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
            "ExitOnForwardFailure=yes",
            "-o",
            "ConnectTimeout=10",
            "-o",
            "ServerAliveInterval=20",
            "-o",
            "ServerAliveCountMax=3",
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
            start_new_session=(os.name != "nt"),
        )
        tunnel.process = proc
        threading.Thread(
            target=self._watch_tunnel_output,
            args=(tunnel, proc, gen, False),
            daemon=True,
        ).start()

    def _fallback_watchdog(self, tunnel: TunnelProcess, cf_proc: subprocess.Popen, gen: int) -> None:
        """If Cloudflare Quick Tunnel fails to obtain & register an active edge tunnel within 15s, auto-switch to SSH."""
        time.sleep(15.0)
        ssh_bin = shutil.which("ssh")
        if not ssh_bin or os.name == "nt":
            return
        with tunnel._lock:
            if (
                tunnel._generation != gen
                or (tunnel.public_url and tunnel._edge_registered)
                or tunnel.status == "stopped"
            ):
                return
            tunnel.recent_logs.append("[auto-fallback] Cloudflare 边缘连接未在 15s 内就绪，自动切换至 localhost.run SSH 穿透...")
            tunnel.public_url = None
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
        edge_dial_failed = False
        pending_cf_url: Optional[str] = None
        had_active_url = False

        def _publish_url(url_val: str) -> None:
            nonlocal had_active_url
            with tunnel._lock:
                if tunnel._generation == gen:
                    tunnel.public_url = url_val
                    tunnel.status = "running"
                    tunnel.error = None
                    tunnel._edge_registered = True
                    had_active_url = True
            self._persist_status()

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

                    low = line.lower()
                    if "429 too many requests" in low or "unmarshal quick tunnel" in low or "error code: 1015" in low:
                        hit_rate_limit = True
                    if (
                        "failed to dial to edge" in low
                        or "unable to establish connection" in low
                        or "login to server failed" in low
                        or ("dial tcp" in low and "i/o timeout" in low)
                    ):
                        edge_dial_failed = True

                    if "registered tunnel connection" in low or ("connection" in low and "registered" in low and "unregistered" not in low):
                        with tunnel._lock:
                            if tunnel._generation == gen:
                                tunnel._edge_registered = True
                        if pending_cf_url:
                            _publish_url(pending_cf_url)

                    match = PUBLIC_TUNNEL_URL_REGEX.search(line)
                    if match:
                        url = match.group(0)
                        if tunnel.provider != "cloudflare":
                            _publish_url(url)
                        else:
                            pending_cf_url = url
                            with tunnel._lock:
                                already_reg = tunnel._edge_registered
                            if already_reg:
                                _publish_url(url)
                            else:
                                # Also schedule a 3.5s grace check in case cloudflared log verbosity hides INF registration line
                                def _grace_publish(expected_url: str = url) -> None:
                                    if proc.poll() is None and not hit_rate_limit and not edge_dial_failed:
                                        with tunnel._lock:
                                            if tunnel._generation == gen and not tunnel.public_url:
                                                _publish_url(expected_url)

                                threading.Timer(3.5, _grace_publish).start()
        except Exception as exc:
            with tunnel._lock:
                if tunnel._generation == gen:
                    tunnel.recent_logs.append(f"[watcher-error] {exc}")
        finally:
            rc = proc.poll()
            switched = False
            should_auto_heal = False
            with tunnel._lock:
                if tunnel._generation == gen and tunnel.process is proc:
                    ssh_bin = shutil.which("ssh")
                    if allow_fallback and not had_active_url and os.name != "nt":
                        if tunnel.provider == "gradio":
                            cf_bin = self.find_or_install_cloudflared()
                            if cf_bin:
                                tunnel.recent_logs.append(
                                    f"[auto-fallback] Gradio 进程退出 (code={rc})，自动切换至 Cloudflare 隧道..."
                                )
                                self._spawn_cloudflare(tunnel, cf_bin, gen, allow_fallback=True)
                                switched = True
                            elif ssh_bin:
                                tunnel.recent_logs.append(
                                    f"[auto-fallback] Gradio 进程退出 (code={rc})，自动切换至 SSH 隧道..."
                                )
                                self._spawn_localhost_run(tunnel, ssh_bin, gen)
                                switched = True
                        elif ssh_bin:
                            reason = (
                                "Cloudflare 共享 IP 触发限流 (429)"
                                if hit_rate_limit
                                else f"cloudflared 退出 (code={rc})"
                            )
                            tunnel.recent_logs.append(
                                f"[auto-fallback] {reason}，正在自动切换至 localhost.run SSH 隧道..."
                            )
                            self._spawn_localhost_run(tunnel, ssh_bin, gen)
                            switched = True
                    if not switched:
                        if had_active_url and tunnel._desired_running and os.name != "nt":
                            uptime = time.time() - (tunnel.started_at or time.time())
                            if uptime > 45.0:
                                tunnel._heal_attempts = 0
                            if tunnel._heal_attempts < 6:
                                tunnel._heal_attempts += 1
                                tunnel.status = "starting"
                                tunnel.public_url = None
                                tunnel.error = "检测到公网隧道连接中断，正在自动重连并分配新域名..."
                                tunnel.recent_logs.append(
                                    f"[auto-heal] 隧道异常断开 (code={rc})，2s 后自动重连 (#{tunnel._heal_attempts})..."
                                )
                                should_auto_heal = True
                            else:
                                tunnel.status = "error"
                                tunnel.public_url = None
                                tunnel.error = f"公网隧道多次重连失败 (code={rc})，请点击「换新链接」或切换其他穿透线路"
                        else:
                            if tunnel.status != "stopped":
                                tunnel.status = "stopped" if rc == 0 else "error"
                                if hit_rate_limit:
                                    tunnel.error = "Cloudflare 免费隧道在该 Colab 节点触发 429 限流，建议点击「切国内直通 (Gradio)」或使用 Colab 原生直连"
                                elif rc not in (0, None) and not tunnel.error:
                                    last_hint = tunnel.recent_logs[-1] if tunnel.recent_logs else ""
                                    tunnel.error = f"隧道进程退出 (code={rc}) {last_hint[:120]}"
                            tunnel.public_url = None
            self._persist_status()
            if should_auto_heal:
                def _heal() -> None:
                    try:
                        with tunnel._lock:
                            if not tunnel._desired_running or tunnel._generation != gen:
                                return
                            heal_prov = tunnel._preferred_provider or "auto"
                        self.start_tunnel(tunnel.name, provider=heal_prov, force_restart=True)
                    except Exception:
                        pass

                threading.Timer(2.0, _heal).start()

    def stop_tunnel(self, name: str) -> Dict[str, Any]:
        if name not in self.tunnels:
            raise ValueError(f"Unknown tunnel: {name}")
        tunnel = self.tunnels[name]
        with tunnel._lock:
            tunnel._generation += 1
            tunnel._desired_running = False
            tunnel._preparing = False
            tunnel._edge_registered = False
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
