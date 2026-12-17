import collections
import os
import shlex
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any, Callable, Deque, Dict, List, Optional

import httpx
import psutil

from backend.core.auth import auth_manager
from backend.core.comfy_compat_node import ensure_comfy_compat_node
from backend.core.config import COMFY_DIR, COMFY_HOST, COMFY_PORT, settings_manager
from backend.core.hardware import recommend_comfy_flags
from backend.core.storage import storage_manager
from backend.core.tunnel import tunnel_manager

COMFY_REPO_URL = "https://github.com/comfyanonymous/ComfyUI.git"
COMFY_MANAGER_REPO_URL = "https://github.com/ltdrdata/ComfyUI-Manager.git"


class ComfyProcessManager:
    """Supervises ComfyUI installation, updates, process lifecycle, and real-time log streaming."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._process: Optional[subprocess.Popen] = None
        self._status: str = "stopped"  # stopped | installing | starting | running | error
        self._last_error: Optional[str] = None
        self._started_at: Optional[float] = None
        self._active_cmd: List[str] = []
        self._logs: Deque[Dict[str, Any]] = collections.deque(maxlen=1500)
        self._log_seq: int = 0
        self._subscribers: List[Callable[[Dict[str, Any]], None]] = []

    def append_log(self, line: str, source: str = "comfy", level: str = "info") -> None:
        text = line.rstrip("\r\n")
        if not text:
            return
        with self._lock:
            self._log_seq += 1
            entry = {
                "seq": self._log_seq,
                "ts": round(time.time(), 3),
                "source": source,
                "level": level,
                "text": text,
            }
            self._logs.append(entry)
            subs = list(self._subscribers)
        for cb in subs:
            try:
                cb(entry)
            except Exception:
                pass

    def subscribe_logs(self, callback: Callable[[Dict[str, Any]], None]) -> Callable[[], None]:
        with self._lock:
            self._subscribers.append(callback)

        def _unsubscribe() -> None:
            with self._lock:
                if callback in self._subscribers:
                    self._subscribers.remove(callback)

        return _unsubscribe

    def get_recent_logs(self, after_seq: int = 0, limit: int = 400) -> List[Dict[str, Any]]:
        with self._lock:
            items = [item for item in self._logs if item["seq"] > after_seq]
            return items[-limit:]

    def clear_logs(self) -> None:
        with self._lock:
            self._logs.clear()

    @property
    def is_installed(self) -> bool:
        return (COMFY_DIR / "main.py").exists()

    def _get_git_version(self) -> Optional[str]:
        if not (COMFY_DIR / ".git").exists():
            return None
        try:
            proc = subprocess.run(
                ["git", "-C", str(COMFY_DIR), "rev-parse", "--short", "HEAD"],
                capture_output=True,
                text=True,
                timeout=3,
                check=False,
            )
            if proc.returncode == 0:
                return proc.stdout.strip()
        except Exception:
            pass
        return None

    @staticmethod
    def _is_port_bound() -> bool:
        try:
            with socket.create_connection((COMFY_HOST, COMFY_PORT), timeout=0.15):
                return True
        except OSError:
            return False

    def is_port_ready(self) -> bool:
        if not self._is_port_bound():
            return False
        url = f"http://{COMFY_HOST}:{COMFY_PORT}/system_stats"
        try:
            with httpx.Client(timeout=1.2, trust_env=False) as client:
                resp = client.get(url)
                return resp.status_code == 200
        except Exception:
            return False

    def _kill_orphan_comfy_on_port(self) -> int:
        """Terminate any unmanaged/inherited ComfyUI process holding COMFY_PORT (e.g. kept alive across Hub hot-restart)."""
        killed_pids: List[int] = []
        my_pid = os.getpid()
        targets: List[psutil.Process] = []
        seen: set[int] = set()

        for proc in psutil.process_iter(["pid", "name", "cmdline"]):
            try:
                pid = proc.info["pid"]
                if pid == my_pid or pid in seen:
                    continue
                cmdline = " ".join(proc.info.get("cmdline") or [])
                if "main.py" in cmdline and (str(COMFY_PORT) in cmdline or "ComfyUI" in cmdline):
                    targets.append(proc)
                    seen.add(pid)
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                continue

        if not targets and self._is_port_bound():
            try:
                for conn in psutil.net_connections(kind="inet"):
                    if conn.laddr and conn.laddr.port == COMFY_PORT and conn.pid and conn.pid != my_pid and conn.pid not in seen:
                        try:
                            targets.append(psutil.Process(conn.pid))
                            seen.add(conn.pid)
                        except (psutil.NoSuchProcess, psutil.AccessDenied):
                            pass
            except Exception:
                pass

        for p in targets:
            try:
                p.terminate()
                killed_pids.append(p.pid)
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                pass

        if targets:
            _, alive = psutil.wait_procs(targets, timeout=5.0)
            for p in alive:
                try:
                    p.kill()
                except (psutil.NoSuchProcess, psutil.AccessDenied):
                    pass
        return len(killed_pids)

    def build_launch_args(self) -> List[str]:
        cfg = settings_manager.get_all()
        vram_mode = cfg.get("vram_mode", "auto")
        fp16_vae = bool(cfg.get("fp16_vae", True))

        flags: List[str] = [
            "--listen",
            COMFY_HOST,
            "--port",
            str(COMFY_PORT),
            "--enable-compress-response-body",
        ]

        # Hybrid Storage output directory & zero-copy extra_model_paths.yaml
        output_dir = storage_manager.get_output_dir()
        flags.extend(["--output-directory", str(output_dir)])

        extra_yaml = storage_manager.write_extra_model_paths_yaml()
        if extra_yaml and extra_yaml.exists():
            flags.extend(["--extra-model-paths-config", str(extra_yaml)])

        # Eliminate 30x-50x safetensors mmap 4KB random-read FUSE bottleneck on Google Drive when RAM >= 22GB
        if (
            cfg.get("disable_mmap_on_gdrive", True)
            and settings_manager.gdrive_available
            and cfg.get("enable_gdrive_models", True)
            and psutil.virtual_memory().total >= 22 * (1024 ** 3)
        ):
            flags.append("--disable-mmap")

        if vram_mode == "auto":
            rec = recommend_comfy_flags()
            flags.extend(rec["recommended_flags"])
        elif vram_mode in ("highvram", "normalvram", "lowvram", "novram", "cpu"):
            flags.append(f"--{vram_mode}")
            if fp16_vae and vram_mode != "cpu":
                flags.append("--fp16-vae")

        extra_raw = (cfg.get("comfy_extra_args") or "").strip()
        if extra_raw:
            try:
                for token in shlex.split(extra_raw):
                    if token not in flags:
                        flags.append(token)
            except ValueError:
                pass

        return flags

    def get_status(self) -> Dict[str, Any]:
        with self._lock:
            alive = self._process is not None and self._process.poll() is None
            if not alive:
                if self.is_port_ready():
                    self._status = "running"
                    self._last_error = None
                elif self._status in ("starting", "running"):
                    self._status = "stopped"

            return {
                "installed": self.is_installed,
                "comfy_dir": str(COMFY_DIR),
                "git_commit": self._get_git_version() if self.is_installed else None,
                "status": self._status,
                "pid": self._process.pid if (alive and self._process) else None,
                "started_at": self._started_at,
                "last_error": self._last_error,
                "active_args": self._active_cmd,
                "planned_args": self.build_launch_args(),
                "port": COMFY_PORT,
                "tunnel": tunnel_manager.get_status()["comfy"],
            }

    def _run_step_cmd(self, cmd: List[str], cwd: Optional[Path] = None, label: str = "deploy") -> int:
        self.append_log(f"$ {' '.join(cmd)}", source=label, level="cmd")
        env = os.environ.copy()
        env["PYTHONUNBUFFERED"] = "1"
        proc = subprocess.Popen(
            cmd,
            cwd=str(cwd) if cwd else None,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            env=env,
        )
        assert proc.stdout is not None
        for line in proc.stdout:
            self.append_log(line, source=label)
        return proc.wait()

    def install_or_update(self, install_manager: bool = True, install_Recommended_Translation: bool = False) -> Dict[str, Any]:
        with self._lock:
            if self._status in ("installing", "starting", "running"):
                if self._process is not None and self._process.poll() is None:
                    raise RuntimeError("ComfyUI 正在运行或部署中，请先停止当前进程再执行部署/更新")
                if self._status == "installing":
                    raise RuntimeError("部署任务已在后台执行中，请查看实时终端日志")
            self._status = "installing"
            self._last_error = None

        def _worker() -> None:
            try:
                storage_manager.ensure_directories()
                if not (COMFY_DIR / "main.py").exists():
                    self.append_log(f"开始部署 ComfyUI 至 {COMFY_DIR} ...", source="deploy")
                    # If COMFY_DIR already has empty model dirs created by ensure_directories, init git inside it
                    if (COMFY_DIR / ".git").exists():
                        rc = self._run_step_cmd(["git", "pull", "--ff-only"], cwd=COMFY_DIR)
                    elif COMFY_DIR.exists() and any(COMFY_DIR.iterdir()):
                        self._run_step_cmd(["git", "init"], cwd=COMFY_DIR)
                        self._run_step_cmd(["git", "remote", "add", "origin", COMFY_REPO_URL], cwd=COMFY_DIR)
                        branch_name = "master"
                        rc = self._run_step_cmd(["git", "fetch", "--depth", "1", "origin", "master"], cwd=COMFY_DIR)
                        if rc != 0:
                            branch_name = "main"
                            rc = self._run_step_cmd(["git", "fetch", "--depth", "1", "origin", "main"], cwd=COMFY_DIR)
                        rc = self._run_step_cmd(["git", "checkout", "-B", branch_name, "-f", "FETCH_HEAD"], cwd=COMFY_DIR)
                    else:
                        COMFY_DIR.parent.mkdir(parents=True, exist_ok=True)
                        rc = self._run_step_cmd(["git", "clone", "--depth", "1", COMFY_REPO_URL, str(COMFY_DIR)])
                    if rc != 0:
                        raise RuntimeError(f"克隆 ComfyUI 仓库失败 (exit={rc})")
                else:
                    self.append_log("检测到已安装 ComfyUI，正在拉取最新代码更新...", source="deploy")
                    head_ref = subprocess.run(
                        ["git", "-C", str(COMFY_DIR), "rev-parse", "--abbrev-ref", "HEAD"],
                        capture_output=True,
                        text=True,
                        check=False,
                    ).stdout.strip()
                    if head_ref in ("", "HEAD"):
                        rc = self._run_step_cmd(["git", "fetch", "--depth", "1", "origin", "master"], cwd=COMFY_DIR)
                        bname = "master"
                        if rc != 0:
                            rc = self._run_step_cmd(["git", "fetch", "--depth", "1", "origin", "main"], cwd=COMFY_DIR)
                            bname = "main"
                        if rc == 0:
                            self._run_step_cmd(["git", "checkout", "-B", bname, "-f", "FETCH_HEAD"], cwd=COMFY_DIR)
                    else:
                        self._run_step_cmd(["git", "pull", "--ff-only", "origin", head_ref], cwd=COMFY_DIR)

                req_file = COMFY_DIR / "requirements.txt"
                if req_file.exists():
                    self.append_log("正在校验并安装 ComfyUI Python 依赖...", source="deploy")
                    rc = self._run_step_cmd(
                        [sys.executable, "-m", "pip", "install", "-q", "-r", str(req_file)],
                        cwd=COMFY_DIR,
                    )
                    if rc != 0:
                        self.append_log("部分依赖安装返回非零状态，继续后续检查...", source="deploy", level="warn")

                if install_manager:
                    mgr_dir = COMFY_DIR / "custom_nodes" / "ComfyUI-Manager"
                    mgr_dir.parent.mkdir(parents=True, exist_ok=True)
                    if not mgr_dir.exists():
                        self.append_log("正在安装 ComfyUI-Manager 官方插件管家...", source="deploy")
                        self._run_step_cmd(["git", "clone", "--depth", "1", COMFY_MANAGER_REPO_URL, str(mgr_dir)])
                    mgr_req = mgr_dir / "requirements.txt"
                    if mgr_req.exists():
                        self._run_step_cmd([sys.executable, "-m", "pip", "install", "-q", "-r", str(mgr_req)])

                if install_Recommended_Translation:
                    trans_dir = COMFY_DIR / "custom_nodes" / "AIGODLIKE-ComfyUI-Translation"
                    if not trans_dir.exists():
                        self.append_log("正在安装简体中文汉化插件...", source="deploy")
                        self._run_step_cmd(
                            [
                                "git",
                                "clone",
                                "--depth",
                                "1",
                                "https://github.com/AIGODLIKE/AIGODLIKE-ComfyUI-Translation.git",
                                str(trans_dir),
                            ]
                        )

                storage_manager.ensure_directories()
                ensure_comfy_compat_node(COMFY_DIR)

                # Auto-restore user's saved Git & locally uploaded custom_nodes from Google Drive
                if settings_manager.gdrive_available and settings_manager.get_all().get("enable_gdrive_nodes", True):
                    try:
                        from backend.core.nodes_manager import nodes_manager

                        nodes_manager.restore_from_gdrive_sync()
                        nodes_manager.sync_all_to_gdrive()
                    except Exception as restore_exc:
                        self.append_log(f"云盘插件同步提示: {restore_exc}", source="deploy", level="warn")

                already_up = self.is_port_ready()
                if already_up:
                    self.append_log("ComfyUI 依赖校验完成（检测到现有 ComfyUI 服务仍在 :8188 正常运行，如需应用更新请点击「重启服务」）。", source="deploy")
                else:
                    self.append_log("ComfyUI 部署/更新完成！现在可以点击「启动 ComfyUI」。", source="deploy")
                with self._lock:
                    self._status = "running" if already_up else "stopped"
            except Exception as exc:
                self.append_log(f"部署出错: {exc}", source="deploy", level="error")
                with self._lock:
                    self._status = "error"
                    self._last_error = str(exc)

        threading.Thread(target=_worker, daemon=True).start()
        return self.get_status()

    def start(self, open_tunnel: Optional[bool] = None) -> Dict[str, Any]:
        with self._lock:
            if not self.is_installed:
                raise RuntimeError("尚未检测到 ComfyUI 主程序，请先执行「一键部署 ComfyUI」")
            should_tunnel = open_tunnel if open_tunnel is not None else (
                auth_manager.auth_enabled and settings_manager.get_all().get("auto_start_comfy_tunnel") is True
            )
            if should_tunnel:
                tunnel_manager.require_comfy_gateway()
            if self._process is not None and self._process.poll() is None:
                return self.get_status()

            if self.is_port_ready():
                self._status = "running"
                self._last_error = None
                self.append_log(
                    f"检测到 ComfyUI 已在 {COMFY_HOST}:{COMFY_PORT} 正常运行中，已直接接管现有进程（如需重新加载节点请点击「重启服务」）。",
                    source="system",
                )
                if should_tunnel:
                    tunnel_manager.start_tunnel("comfy")
                return self.get_status()

            if self._is_port_bound():
                self.append_log(f"检测到端口 {COMFY_PORT} 存在未响应残留进程，正在自动清理...", source="system", level="warn")
                self._kill_orphan_comfy_on_port()
                time.sleep(0.5)

            storage_manager.ensure_directories()
            ensure_comfy_compat_node(COMFY_DIR)
            args = self.build_launch_args()
            cmd = [sys.executable, "main.py", *args]
            self._active_cmd = args
            self._status = "starting"
            self._last_error = None
            self._started_at = time.time()

            self.append_log(f"正在启动 ComfyUI: {' '.join(cmd)}", source="system", level="cmd")
            env = os.environ.copy()
            env["PYTHONUNBUFFERED"] = "1"
            try:
                proc = subprocess.Popen(
                    cmd,
                    cwd=str(COMFY_DIR),
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    bufsize=1,
                    env=env,
                    start_new_session=(os.name != "nt"),
                )
                self._process = proc
            except Exception as exc:
                self._status = "error"
                self._last_error = str(exc)
                self.append_log(f"ComfyUI 启动失败: {exc}", source="system", level="error")
                return self.get_status()

            threading.Thread(target=self._stream_process_output, args=(proc,), daemon=True).start()
            threading.Thread(target=self._poll_readiness, args=(proc,), daemon=True).start()
            if should_tunnel:
                tunnel_manager.start_tunnel("comfy")
            return self.get_status()

    def _stream_process_output(self, proc: subprocess.Popen) -> None:
        assert proc.stdout is not None
        try:
            for line in proc.stdout:
                lvl = "error" if ("Traceback" in line or "Error:" in line or "RuntimeError" in line) else "info"
                self.append_log(line, source="comfy", level=lvl)
        except Exception:
            pass
        finally:
            rc = proc.wait()
            still_ready = self.is_port_ready()
            with self._lock:
                if self._process is proc:
                    if still_ready:
                        self._status = "running"
                        self._last_error = None
                    elif self._status != "stopped":
                        self._status = "stopped" if rc == 0 else "error"
                        if rc != 0:
                            self._last_error = f"ComfyUI 进程异常退出 (exit code {rc})"
                    self._process = None
            self.append_log(f"ComfyUI 进程已结束 (code={rc})", source="system")

    def _poll_readiness(self, proc: subprocess.Popen) -> None:
        for _ in range(180):
            if proc.poll() is not None:
                return
            if self.is_port_ready():
                with self._lock:
                    if self._process is proc:
                        self._status = "running"
                self.append_log(f"ComfyUI 已就绪 (127.0.0.1:{COMFY_PORT})", source="system")
                return
            time.sleep(1.0)

    def stop(self, stop_comfy_tunnel: bool = True) -> Dict[str, Any]:
        with self._lock:
            proc = self._process
            self._status = "stopped"
            self._process = None

        if proc and proc.poll() is None:
            self.append_log("正在停止 ComfyUI 服务...", source="system")
            try:
                proc.terminate()
                proc.wait(timeout=6)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass
        elif self._is_port_bound():
            self.append_log("正在关闭后台驻留的 ComfyUI 进程 (:8188)...", source="system")
            self._kill_orphan_comfy_on_port()

        if stop_comfy_tunnel:
            tunnel_manager.stop_tunnel("comfy")
        return self.get_status()

    def restart(self) -> Dict[str, Any]:
        self.stop(stop_comfy_tunnel=False)
        time.sleep(0.6)
        return self.start()


comfy_manager = ComfyProcessManager()
