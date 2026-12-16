import collections
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import threading
import time
import urllib.parse
import uuid
from pathlib import Path
from typing import Any, Deque, Dict, Generator, List, Optional

import httpx
import psutil

from backend.core.comfy_manager import comfy_manager
from backend.core.config import (
    HF_WORKER_PORT,
    LLAMA_SERVER_PORT,
    OLLAMA_PORT,
    PRESETS_DIR,
    RUNTIME_STATE_DIR,
    settings_manager,
)
from backend.core.download_auth import download_headers, safe_for_aria2
from backend.core.hardware import probe_gpu

ARIA2_PROGRESS_RE = re.compile(
    r"\[#[0-9a-fA-F]+\s+([0-9.]+[A-Za-z]+)/([0-9.]+[A-Za-z]+)\((\d+)%\).*?DL:([0-9.]+[A-Za-z]+)(?:\s+ETA:([0-9A-Za-z]+))?\]"
)
SHARD_FIRST_RE = re.compile(r"^(.*-)(0*1)(-of-(0*\d+)\.gguf)(\?.*)?$", re.IGNORECASE)


class _QwenTaskCancelled(Exception):
    pass


def _clean_alias_name(raw: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9._:-]+", "-", (raw or "").strip()).strip("-")
    if not cleaned:
        cleaned = f"custom-qwen-{int(time.time())}"
    if ":" not in cleaned:
        cleaned = f"{cleaned}:latest"
    return cleaned.lower()


class QwenDeploymentManager:
    """
    Independent Qwen LLM/VLM Deployment & Inference Manager.
    Supports:
      1. Ollama standalone server (zero Python conflicts, custom OLLAMA_MODELS on Temp Disk or Google Drive)
      2. Custom/Fine-tuned HuggingFace Repo Importer (private HF_TOKEN + aria2c -> GGUF/Safetensors + LoRA -> Ollama or Direct PyTorch Transformers worker)
      3. One-click VRAM eviction (keep_alive=0 + terminate HF worker)
      4. Persistent multi-session chat history (Google Drive synced)
    """

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._ollama_proc: Optional[subprocess.Popen] = None
        self._hf_worker_proc: Optional[subprocess.Popen] = None
        self._llama_proc: Optional[subprocess.Popen] = None
        self._active_llama_model: Optional[str] = None
        self._llama_building: bool = False
        self._status: str = "stopped"  # stopped | installing | starting | running | error
        self._last_error: Optional[str] = None
        self._active_storage_path: Optional[str] = None
        self._tasks: Dict[str, Dict[str, Any]] = {}
        self._cancelled_tasks: set[str] = set()
        self._task_procs: Dict[str, subprocess.Popen] = {}
        self._logs: Deque[Dict[str, Any]] = collections.deque(maxlen=600)
        self._log_seq: int = 0

    def _register_task(self, task: Dict[str, Any]) -> None:
        tid = task["id"]
        with self._lock:
            self._tasks[tid] = task
            self._cancelled_tasks.discard(tid)

    def _is_task_cancelled(self, task: Optional[Dict[str, Any]]) -> bool:
        if not task or not task.get("id"):
            return False
        return task["id"] in self._cancelled_tasks

    def _raise_if_cancelled(self, task: Optional[Dict[str, Any]]) -> None:
        if self._is_task_cancelled(task):
            raise _QwenTaskCancelled("任务已手动取消")

    def cancel_task(self, task_id: str) -> bool:
        with self._lock:
            task = self._tasks.get(task_id)
            if not task or task.get("status") != "running":
                return False
            self._cancelled_tasks.add(task_id)
            proc = self._task_procs.pop(task_id, None)
            task["status"] = "cancelled"
            task["detail"] = "正在中止下载并清理未完成临时文件..."
        if proc and proc.poll() is None:
            try:
                proc.terminate()
                proc.wait(timeout=3)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass
        return True

    def clear_finished_tasks(self) -> int:
        removed = 0
        with self._lock:
            for tid in list(self._tasks.keys()):
                if self._tasks[tid].get("status") in ("completed", "error", "cancelled"):
                    self._tasks.pop(tid, None)
                    self._cancelled_tasks.discard(tid)
                    self._task_procs.pop(tid, None)
                    removed += 1
        return removed

    @staticmethod
    def _ensure_disk_headroom(target_dir: Path, required_bytes: int, label: str = "模型") -> None:
        if required_bytes <= 0:
            return
        target_dir.mkdir(parents=True, exist_ok=True)
        free_bytes = shutil.disk_usage(target_dir).free
        safety_margin = 256 * 1024 * 1024  # keep at least 256MB breathing room
        if required_bytes + safety_margin > free_bytes:
            need_gb = required_bytes / (1024 ** 3)
            free_gb = free_bytes / (1024 ** 3)
            raise RuntimeError(
                f"目标存储空间不足：{label}预计需要 {need_gb:.2f} GB，当前目录 ({target_dir}) 仅剩 {free_gb:.2f} GB。"
                "请切换存储位置（Colab 临时盘 / Google Drive）或前往「空间清理」释放缓存。"
            )

    # ---------- Logging & Directories ----------
    def log(self, text: str, level: str = "info") -> None:
        line = (text or "").rstrip("\r\n")
        if not line:
            return
        with self._lock:
            self._log_seq += 1
            entry = {
                "seq": self._log_seq,
                "ts": round(time.time(), 3),
                "source": "qwen",
                "level": level,
                "text": line,
            }
            self._logs.append(entry)
        comfy_manager.append_log(f"[Qwen引擎] {line}", source="qwen", level=level)

    def get_logs(self, limit: int = 250) -> List[Dict[str, Any]]:
        with self._lock:
            return list(self._logs)[-limit:]

    def get_qwen_root_dir(self, location: Optional[str] = None) -> Path:
        loc = location or settings_manager.get_all().get("qwen_storage_location", "local")
        if loc == "gdrive" and settings_manager.gdrive_available:
            root = settings_manager.gdrive_hub_dir / "qwen_models"
        else:
            root = RUNTIME_STATE_DIR / "qwen_models"
        root.mkdir(parents=True, exist_ok=True)
        return root

    def get_ollama_models_dir(self) -> Path:
        d = self.get_qwen_root_dir() / "ollama"
        d.mkdir(parents=True, exist_ok=True)
        return d

    def get_hf_repos_dir(self) -> Path:
        d = self.get_qwen_root_dir() / "hf_repos"
        d.mkdir(parents=True, exist_ok=True)
        return d

    def get_chats_dir(self) -> Path:
        if settings_manager.gdrive_available:
            d = settings_manager.gdrive_hub_dir / "qwen_chats"
        else:
            d = RUNTIME_STATE_DIR / "qwen_chats"
        d.mkdir(parents=True, exist_ok=True)
        return d

    def _hf_registry_path(self) -> Path:
        return self.get_qwen_root_dir() / "registered_hf_models.json"

    def get_gguf_bundles_dir(self) -> Path:
        d = self.get_qwen_root_dir() / "gguf_bundles"
        d.mkdir(parents=True, exist_ok=True)
        return d

    def load_presets_and_roles(self) -> Dict[str, Any]:
        p = PRESETS_DIR / "qwen_models.json"
        if not p.exists():
            return {"presets": [], "roles": []}
        try:
            return json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            return {"presets": [], "roles": []}

    # ---------- Ollama Binary & Server Lifecycle ----------
    @staticmethod
    def find_ollama_binary() -> Optional[str]:
        for cand in [shutil.which("ollama"), "/usr/local/bin/ollama", "/usr/bin/ollama"]:
            if cand and Path(cand).exists():
                return str(cand)
        return None

    @staticmethod
    def _is_local_port_open(port: int, timeout: float = 0.15) -> bool:
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=timeout):
                return True
        except OSError:
            return False

    def is_ollama_ready(self) -> bool:
        if not self._is_local_port_open(OLLAMA_PORT):
            return False
        try:
            with httpx.Client(timeout=1.2, trust_env=False) as client:
                r = client.get(f"http://127.0.0.1:{OLLAMA_PORT}/api/version")
                return r.status_code == 200
        except Exception:
            return False

    def is_hf_worker_ready(self) -> Optional[Dict[str, Any]]:
        if not self._is_local_port_open(HF_WORKER_PORT):
            return None
        try:
            with httpx.Client(timeout=1.2, trust_env=False) as client:
                r = client.get(f"http://127.0.0.1:{HF_WORKER_PORT}/health")
                if r.status_code == 200:
                    return r.json()
        except Exception:
            pass
        return None

    def is_llama_server_ready(self) -> bool:
        if not self._is_local_port_open(LLAMA_SERVER_PORT):
            return False
        try:
            with httpx.Client(timeout=1.5, trust_env=False) as client:
                r = client.get(f"http://127.0.0.1:{LLAMA_SERVER_PORT}/health")
                return r.status_code == 200
        except Exception:
            return False

    # ---------- CUDA llama-server Binary Builder & Google Drive Cache ----------
    @staticmethod
    def _detect_cuda_arch() -> str:
        smi = shutil.which("nvidia-smi")
        if smi:
            try:
                proc = subprocess.run(
                    [smi, "--query-gpu=compute_cap", "--format=csv,noheader"],
                    capture_output=True,
                    text=True,
                    timeout=3,
                    check=False,
                )
                if proc.returncode == 0 and proc.stdout.strip():
                    cap = proc.stdout.strip().splitlines()[0].strip().replace(".", "")
                    if cap.isdigit():
                        return cap
            except Exception:
                pass
        return "native"

    def find_llama_server_binary(self) -> Optional[str]:
        exe_name = "llama-server.exe" if os.name == "nt" else "llama-server"
        local_bin = RUNTIME_STATE_DIR / "llama_cpp_bin" / exe_name
        if local_bin.exists():
            return str(local_bin)

        sys_bin = shutil.which("llama-server")
        if sys_bin:
            return sys_bin

        if settings_manager.gdrive_available and os.name != "nt":
            arch = self._detect_cuda_arch()
            cached = settings_manager.gdrive_hub_dir / "bin" / f"llama_cpp_sm{arch}" / exe_name
            if cached.exists() and cached.stat().st_size > 1_000_000:
                local_bin.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(cached, local_bin)
                local_bin.chmod(0o755)
                return str(local_bin)
        return None

    def ensure_llama_server_installed(self, force_rebuild: bool = False) -> str:
        if not force_rebuild:
            existing = self.find_llama_server_binary()
            if existing:
                return existing

        if os.name == "nt":
            raise RuntimeError(
                "本地 Windows 未检测到 llama-server.exe；在 Google Colab Linux 上系统将自动编译并缓存 CUDA 版 llama-server。"
            )

        with self._lock:
            if self._llama_building:
                raise RuntimeError("CUDA 版 llama-server 正在编译构建中，请查看下方实时日志")
            self._llama_building = True

        try:
            if not shutil.which("cmake") or not shutil.which("ninja"):
                self.log("正在安装 cmake 与 ninja-build 极速编译工具...")
                subprocess.run(["apt-get", "update", "-qq"], check=False)
                subprocess.run(["apt-get", "install", "-y", "-qq", "cmake", "ninja-build", "build-essential"], check=False)

            arch = self._detect_cuda_arch()
            has_nvcc = shutil.which("nvcc") is not None or Path("/usr/local/cuda/bin/nvcc").exists()
            env = os.environ.copy()
            if Path("/usr/local/cuda/bin").exists() and "/usr/local/cuda/bin" not in env.get("PATH", ""):
                env["PATH"] = f"/usr/local/cuda/bin:{env.get('PATH', '')}"

            src_dir = Path("/tmp/colab_hub_llama_cpp_src")
            if src_dir.exists():
                shutil.rmtree(src_dir, ignore_errors=True)

            self.log("正在拉取最新官方 ggml-org/llama.cpp 源码 (支持最新 Qwen4 / MoE / 多模态 GGUF 架构)...")
            rc = subprocess.run(
                ["git", "clone", "--depth", "1", "https://github.com/ggml-org/llama.cpp.git", str(src_dir)],
                check=False,
            ).returncode
            if rc != 0:
                raise RuntimeError("克隆 ggml-org/llama.cpp 仓库失败")

            cmake_cmd = [
                "cmake",
                "-B",
                str(src_dir / "build"),
                "-S",
                str(src_dir),
                "-G",
                "Ninja",
                "-DCMAKE_BUILD_TYPE=Release",
                "-DBUILD_SHARED_LIBS=OFF",
                "-DLLAMA_BUILD_TESTS=OFF",
                "-DLLAMA_BUILD_EXAMPLES=OFF",
                "-DLLAMA_CURL=OFF",
            ]
            if has_nvcc:
                cmake_cmd.extend(["-DGGML_CUDA=ON", f"-DCMAKE_CUDA_ARCHITECTURES={arch}"])
                self.log(f"已启用 CUDA GPU 硬件加速编译 (目标架构 sm_{arch}，单架构极速静态构建，约需 1.5~2.5 分钟)...")
            else:
                self.log("未检测到 nvcc，回退为 CPU 编译模式...", level="warn")

            self._run_logged_build(cmake_cmd, env=env)
            cores = str(os.cpu_count() or 4)
            build_cmd = [
                "cmake",
                "--build",
                str(src_dir / "build"),
                "--config",
                "Release",
                "--target",
                "llama-server",
                "-j",
                cores,
            ]
            self._run_logged_build(build_cmd, env=env)

            built_bin = src_dir / "build" / "bin" / "llama-server"
            if not built_bin.exists():
                raise RuntimeError("编译结束但未生成 build/bin/llama-server 可执行文件")

            dest_bin = RUNTIME_STATE_DIR / "llama_cpp_bin" / "llama-server"
            dest_bin.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(built_bin, dest_bin)
            dest_bin.chmod(0o755)

            if settings_manager.gdrive_available:
                gdrive_cache = settings_manager.gdrive_hub_dir / "bin" / f"llama_cpp_sm{arch}" / "llama-server"
                gdrive_cache.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(dest_bin, gdrive_cache)
                self.log(f"已将编译好的 CUDA llama-server 缓存至 Google Drive ({gdrive_cache})，今后开机 0 秒免编译直用！")

            shutil.rmtree(src_dir, ignore_errors=True)
            return str(dest_bin)
        finally:
            with self._lock:
                self._llama_building = False

    def _run_logged_build(self, cmd: List[str], env: Dict[str, str]) -> None:
        proc = subprocess.Popen(
            cmd,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
            env=env,
        )
        assert proc.stdout is not None
        last_lines: List[str] = []
        for line in proc.stdout:
            s = line.strip()
            if not s:
                continue
            last_lines.append(s)
            if len(last_lines) > 10:
                last_lines.pop(0)
            self.log(s)
        rc = proc.wait()
        if rc != 0:
            raise RuntimeError(f"编译命令失败 (code={rc}): {' | '.join(last_lines[-3:])}")

    def build_llama_server_async(self, force_rebuild: bool = False) -> Dict[str, Any]:
        task_id = uuid.uuid4().hex[:8]
        task = {
            "id": task_id,
            "title": "构建/升级 GPU CUDA 版 llama-server 引擎",
            "status": "running",
            "progress": 15.0,
            "detail": "正在检测 CUDA 架构并编译 llama-server...",
            "created_at": time.time(),
        }
        with self._lock:
            self._tasks[task_id] = task

        def _worker() -> None:
            try:
                bin_path = self.ensure_llama_server_installed(force_rebuild=force_rebuild)
                task["progress"] = 100.0
                task["status"] = "completed"
                task["detail"] = f"CUDA llama-server 已就绪: {bin_path}"
            except Exception as exc:
                task["status"] = "error"
                task["detail"] = str(exc)
                self.log(f"构建 llama-server 失败: {exc}", level="error")

        threading.Thread(target=_worker, daemon=True).start()
        return task

    def install_and_start_ollama(self) -> Dict[str, Any]:
        with self._lock:
            if self._status == "installing":
                raise RuntimeError("Ollama 正在安装中，请查看下方实时日志")
            if self.is_ollama_ready():
                self._status = "running"
                return self.get_status()
            self._status = "installing"
            self._last_error = None

        def _worker() -> None:
            try:
                binary = self.find_ollama_binary()
                if not binary:
                    if os.name == "nt":
                        raise RuntimeError(
                            "本地 Windows 未检测到 Ollama，请先安装 Ollama 客户端；在 Google Colab Linux 上点击此按钮将自动完成秒级安装。"
                        )
                    # On Colab Ubuntu: ensure zstd & pciutils exist before running official Ollama install.sh!
                    if not shutil.which("zstd") or not shutil.which("lspci"):
                        self.log("正在补齐 Linux 解压依赖 (zstd / pciutils)...")
                        subprocess.run(["apt-get", "update", "-qq"], check=False)
                        subprocess.run(["apt-get", "install", "-y", "-qq", "zstd", "pciutils"], check=False)

                    self.log("正在下载并安装独立 Ollama 推理引擎...")
                    proc = subprocess.Popen(
                        ["bash", "-c", "curl -fsSL https://ollama.com/install.sh | sh"],
                        stdout=subprocess.PIPE,
                        stderr=subprocess.STDOUT,
                        text=True,
                        encoding="utf-8",
                        errors="replace",
                        bufsize=1,
                    )
                    assert proc.stdout is not None
                    for line in proc.stdout:
                        self.log(line)
                    rc = proc.wait()
                    binary = self.find_ollama_binary()
                    if rc != 0 or not binary:
                        raise RuntimeError(f"Ollama 安装脚本返回异常 (code={rc})")
                    self.log("Ollama 引擎安装成功！")

                self._launch_ollama_daemon(binary)
            except Exception as exc:
                self.log(f"启动 Qwen/Ollama 引擎失败: {exc}", level="error")
                with self._lock:
                    self._status = "error"
                    self._last_error = str(exc)

        threading.Thread(target=_worker, daemon=True).start()
        return self.get_status()

    def _launch_ollama_daemon(self, binary: str) -> None:
        models_dir = str(self.get_ollama_models_dir())
        with self._lock:
            self._status = "starting"
            self._active_storage_path = models_dir

        env = os.environ.copy()
        env["OLLAMA_HOST"] = f"127.0.0.1:{OLLAMA_PORT}"
        env["OLLAMA_MODELS"] = models_dir
        env["OLLAMA_ORIGINS"] = "*"

        self.log(f"正在启动 Ollama 服务 (:11434)，模型存储库: {models_dir}")
        proc = subprocess.Popen(
            [binary, "serve"],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
            env=env,
            start_new_session=(os.name != "nt"),
        )
        with self._lock:
            self._ollama_proc = proc

        def _read_out() -> None:
            assert proc.stdout is not None
            try:
                for line in proc.stdout:
                    # Keep log clean from noisy GIN HTTP 200 polling lines
                    if "/api/ps" in line or "/api/tags" in line or "/api/version" in line:
                        continue
                    self.log(line)
            except Exception:
                pass
            finally:
                rc = proc.poll()
                with self._lock:
                    if self._ollama_proc is proc and self._status != "stopped":
                        self._status = "stopped" if rc == 0 else "error"
                        self._ollama_proc = None

        threading.Thread(target=_read_out, daemon=True).start()

        for _ in range(30):
            if self.is_ollama_ready():
                with self._lock:
                    self._status = "running"
                self.log("Ollama 推理服务已就绪！现在可以拉取 Qwen 预设或导入你的自定义 HuggingFace 模型。")
                return
            time.sleep(0.5)

        raise RuntimeError("Ollama 服务启动超时，请检查日志")

    @staticmethod
    def _find_external_procs(match_substrings: List[str], port: Optional[int] = None) -> List[psutil.Process]:
        my_pid = os.getpid()
        found: List[psutil.Process] = []
        seen: set[int] = set()
        for proc in psutil.process_iter(["pid", "name", "cmdline"]):
            try:
                pid = proc.info["pid"]
                if pid == my_pid or pid in seen:
                    continue
                name_str = (proc.info.get("name") or "").lower()
                cmd_list = proc.info.get("cmdline") or []
                cmd_str = " ".join(cmd_list)
                if any(sub.lower() in name_str or sub in cmd_str for sub in match_substrings):
                    found.append(proc)
                    seen.add(pid)
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                continue

        if not found and port is not None:
            try:
                for conn in psutil.net_connections(kind="inet"):
                    if conn.laddr and conn.laddr.port == port and conn.pid and conn.pid != my_pid and conn.pid not in seen:
                        try:
                            found.append(psutil.Process(conn.pid))
                            seen.add(conn.pid)
                        except (psutil.NoSuchProcess, psutil.AccessDenied):
                            pass
            except Exception:
                pass
        return found

    @classmethod
    def _kill_external_procs(cls, match_substrings: List[str], port: Optional[int] = None, timeout: float = 5.0) -> int:
        targets = cls._find_external_procs(match_substrings, port=port)
        for p in targets:
            try:
                p.terminate()
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                pass
        if targets:
            _, alive = psutil.wait_procs(targets, timeout=timeout)
            for p in alive:
                try:
                    p.kill()
                except (psutil.NoSuchProcess, psutil.AccessDenied):
                    pass
        return len(targets)

    def _detect_running_llama_entry_path(self) -> Optional[str]:
        """Recover active llama-server -m <path> across Hub hot-restarts."""
        for p in self._find_external_procs(["llama-server"], port=LLAMA_SERVER_PORT):
            try:
                cmdline = p.cmdline()
                for idx, tok in enumerate(cmdline):
                    if tok in ("-m", "--model") and idx + 1 < len(cmdline):
                        return cmdline[idx + 1]
            except (psutil.NoSuchProcess, psutil.AccessDenied):
                continue
        return None

    @staticmethod
    def _query_pids_vram_gb(pids: set[int]) -> Optional[float]:
        if not pids:
            return None
        smi = shutil.which("nvidia-smi")
        if not smi:
            return None
        try:
            res = subprocess.run(
                [smi, "--query-compute-apps=pid,used_gpu_memory", "--format=csv,noheader,nounits"],
                capture_output=True,
                text=True,
                timeout=2.5,
                check=False,
            )
            if res.returncode != 0:
                return None
            total_mb = 0.0
            for ln in res.stdout.strip().splitlines():
                parts = [x.strip() for x in ln.split(",")]
                if len(parts) >= 2 and parts[0].isdigit() and int(parts[0]) in pids:
                    try:
                        total_mb += float(parts[1])
                    except ValueError:
                        pass
            return round(total_mb / 1024.0, 2) if total_mb > 0 else None
        except Exception:
            return None

    def stop_all_services(self) -> Dict[str, Any]:
        self.unload_vram()
        with self._lock:
            proc = self._ollama_proc
            self._ollama_proc = None
            self._status = "stopped"
        if proc and proc.poll() is None:
            try:
                proc.terminate()
                proc.wait(timeout=4)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass
        if self._is_local_port_open(OLLAMA_PORT):
            self._kill_external_procs(["ollama"], port=OLLAMA_PORT, timeout=4.0)
        self.log("已停止独立 Qwen / Ollama 后台服务。")
        return self.get_status()

    def switch_storage_location(self, location: str) -> Dict[str, Any]:
        target = "gdrive" if (location == "gdrive" and settings_manager.gdrive_available) else "local"
        settings_manager.update({"qwen_storage_location": target})
        was_running = self.is_ollama_ready()
        if was_running:
            self.stop_all_services()
            time.sleep(0.5)
            self.install_and_start_ollama()
        return self.get_status()

    def unload_vram(self) -> Dict[str, Any]:
        """Evict all loaded Qwen models from GPU VRAM (both Ollama keep_alive=0 and PyTorch HF worker)."""
        freed_models: List[str] = []
        if self.is_ollama_ready():
            try:
                with httpx.Client(timeout=8.0, trust_env=False) as client:
                    ps_resp = client.get(f"http://127.0.0.1:{OLLAMA_PORT}/api/ps")
                    if ps_resp.status_code == 200:
                        for m in ps_resp.json().get("models", []):
                            mname = m.get("name")
                            if mname:
                                client.post(
                                    f"http://127.0.0.1:{OLLAMA_PORT}/api/generate",
                                    json={"model": mname, "keep_alive": 0},
                                )
                                freed_models.append(mname)
            except Exception:
                pass

        with self._lock:
            hf_proc = self._hf_worker_proc
            self._hf_worker_proc = None
            llama_proc = self._llama_proc
            self._llama_proc = None
            unloaded_llama_name = self._active_llama_model
            self._active_llama_model = None
        if hf_proc and hf_proc.poll() is None:
            try:
                hf_proc.terminate()
                hf_proc.wait(timeout=4)
            except Exception:
                try:
                    hf_proc.kill()
                except Exception:
                    pass
            freed_models.append("Transformers 原生进程")
        elif self._is_local_port_open(HF_WORKER_PORT):
            if self._kill_external_procs(["hf_worker.py"], port=HF_WORKER_PORT, timeout=4.0) > 0:
                freed_models.append("Transformers 驻留进程")

        if llama_proc and llama_proc.poll() is None:
            try:
                llama_proc.terminate()
                llama_proc.wait(timeout=5)
            except Exception:
                try:
                    llama_proc.kill()
                except Exception:
                    pass
            freed_models.append(unloaded_llama_name or "llama-server 进程")

        # Also clean up any inherited/orphaned llama-server process kept alive across Hub restarts
        if self._is_local_port_open(LLAMA_SERVER_PORT):
            if self._kill_external_procs(["llama-server"], port=LLAMA_SERVER_PORT, timeout=5.0) > 0:
                if (unloaded_llama_name or "llama-server 进程") not in freed_models:
                    freed_models.append(unloaded_llama_name or "llama-server 驻留进程")

        if freed_models:
            self.log(f"已从 GPU 显存卸载模型: {', '.join(freed_models)}")
        return {"unloaded": freed_models}

    # ---------- Status & Model Inventory ----------
    def _all_qwen_roots(self) -> List[Path]:
        """Return active Qwen root first, plus the other storage root (e.g. Google Drive) so saved models are always discovered on 2nd boot."""
        primary = self.get_qwen_root_dir()
        roots = [primary]
        if settings_manager.gdrive_available:
            gd_root = settings_manager.gdrive_hub_dir / "qwen_models"
            if gd_root.exists() and gd_root.resolve() != primary.resolve():
                roots.append(gd_root)
        local_root = RUNTIME_STATE_DIR / "qwen_models"
        if local_root.exists() and all(local_root.resolve() != r.resolve() for r in roots):
            roots.append(local_root)
        return roots

    def _load_registered_hf_models(self) -> List[Dict[str, Any]]:
        merged: List[Dict[str, Any]] = []
        seen = set()
        for root in self._all_qwen_roots():
            reg = root / "registered_hf_models.json"
            if not reg.exists():
                continue
            try:
                data = json.loads(reg.read_text(encoding="utf-8"))
                if isinstance(data, list):
                    for item in data:
                        name = item.get("name")
                        if name and name not in seen and Path(item.get("model_path", "")).exists():
                            merged.append(item)
                            seen.add(name)
            except Exception:
                pass
        return merged

    def _save_registered_hf_models(self, items: List[Dict[str, Any]]) -> None:
        self._hf_registry_path().write_text(
            json.dumps(items, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    @staticmethod
    def _read_bundles(root: Path) -> List[Dict[str, Any]]:
        reg = root / "registered_llamacpp_models.json"
        if not reg.exists():
            return []
        data = json.loads(reg.read_text(encoding="utf-8"))
        if not isinstance(data, list) or not all(
            isinstance(x, dict) and isinstance(x.get("name"), str) and x["name"]
            and isinstance(x.get("bundle_dir", ""), str) and isinstance(x.get("entry_shard_path", ""), str)
            for x in data
        ):
            raise ValueError(f"GGUF 模型清单格式异常，已停止写入: {reg}")
        return data

    def _load_registered_llamacpp_models(self) -> List[Dict[str, Any]]:
        merged: List[Dict[str, Any]] = []
        seen = set()
        for root in self._all_qwen_roots():
            try:
                data = self._read_bundles(root)
            except (OSError, ValueError):
                continue
            known = {Path(x["bundle_dir"]) for x in data if x.get("bundle_dir")}
            for item in data:
                name = item["name"]
                if name not in seen and Path(item.get("entry_shard_path") or "").is_file():
                    merged.append(item)
                    seen.add(name)

            # Also auto-discover any gguf_bundles/<alias>/*.gguf folders saved on Google Drive even if registry JSON was reset!
            bundles_dir = root / "gguf_bundles"
            if bundles_dir.exists():
                for bfolder in sorted(bundles_dir.iterdir()):
                    if bfolder in known or bfolder.is_symlink() or not bfolder.is_dir():
                        continue
                    auto_name = f"gguf:{bfolder.name}"
                    if auto_name in seen:
                        continue
                    ggufs = sorted(g for g in bfolder.glob("*.gguf") if g.is_file() and not g.is_symlink()
                                   and not Path(str(g) + ".aria2").exists())
                    if not ggufs:
                        continue
                    mmproj_candidates = [str(g) for g in ggufs if "mmproj" in g.name.lower()]
                    lora_candidates = [str(g) for g in ggufs if "lora" in g.name.lower() and str(g) not in mmproj_candidates]
                    shard_candidates = [str(g) for g in ggufs if str(g) not in mmproj_candidates and str(g) not in lora_candidates]
                    if not shard_candidates:
                        continue
                    entry_s = shard_candidates[0]
                    for sp in shard_candidates:
                        if re.search(r"-0*1-of-0*\d+\.gguf$", sp, re.IGNORECASE):
                            entry_s = sp
                            break
                    t_bytes = sum(g.stat().st_size for g in ggufs)
                    merged.append(
                        {
                            "name": auto_name,
                            "bundle_dir": str(bfolder),
                            "entry_shard_path": entry_s,
                            "shard_paths": shard_candidates,
                            "lora_paths": lora_candidates,
                            "mmproj_path": mmproj_candidates[0] if mmproj_candidates else None,
                            "ctx_size": 131072,
                            "n_gpu_layers": 99,
                            "flash_attn": True,
                            "kv_cache_type": "q8_0",
                            "extra_args": "",
                            "size_gb": round(t_bytes / (1024 ** 3), 2),
                        }
                    )
                    seen.add(auto_name)
        return merged

    @staticmethod
    def _save_bundles(root: Path, items: List[Dict[str, Any]]) -> None:
        temp = root / f".gguf-{uuid.uuid4().hex}.tmp"
        temp.write_text(json.dumps(items, ensure_ascii=False, indent=2), encoding="utf-8")
        temp.replace(root / "registered_llamacpp_models.json")

    @staticmethod
    def _bundle_id(name: str) -> str:
        # Stable across retries, independent of user input as a filesystem path.
        return "bundle-" + uuid.uuid5(uuid.NAMESPACE_URL, name).hex

    @staticmethod
    def _check_bundle(root: Path, folder: Path, name: str) -> None:
        parent = root / "gguf_bundles"
        alias = name.removeprefix("gguf:")
        # Old versions used the alias itself as the directory name.
        if (not alias.strip(". ") or folder.name not in (alias, QwenDeploymentManager._bundle_id(name))
                or folder.parent != parent or parent.is_symlink() or folder.is_symlink()
                or folder.resolve() != root.resolve() / "gguf_bundles" / folder.name
                or folder.resolve().parent != parent.resolve()):
            raise ValueError("模型目录不安全或不属于当前存储，已取消操作。请检查存储位置及旧版 GGUF 登记。")

    def list_models(self) -> Dict[str, Any]:
        ollama_ready = self.is_ollama_ready()
        loaded_vram_map: Dict[str, float] = {}
        installed_models: List[Dict[str, Any]] = []

        if ollama_ready:
            try:
                with httpx.Client(timeout=4.0, trust_env=False) as client:
                    ps_r = client.get(f"http://127.0.0.1:{OLLAMA_PORT}/api/ps")
                    if ps_r.status_code == 200:
                        for pm in ps_r.json().get("models", []):
                            vbytes = float(pm.get("size_vram") or pm.get("size") or 0)
                            loaded_vram_map[pm.get("name", "")] = round(vbytes / (1024 ** 3), 2)

                    tags_r = client.get(f"http://127.0.0.1:{OLLAMA_PORT}/api/tags")
                    if tags_r.status_code == 200:
                        for m in tags_r.json().get("models", []):
                            name = m.get("name", "")
                            size_gb = round(float(m.get("size") or 0) / (1024 ** 3), 2)
                            installed_models.append(
                                {
                                    "name": name,
                                    "engine": "ollama",
                                    "size_gb": size_gb,
                                    "loaded_in_vram": name in loaded_vram_map,
                                    "vram_gb": loaded_vram_map.get(name, 0.0),
                                    "vision": "vl" in name.lower() or "vision" in name.lower(),
                                    "modified_at": m.get("modified_at"),
                                }
                            )
            except Exception:
                pass

        # Direct Transformers fine-tuned HF models
        hf_health = self.is_hf_worker_ready()
        for item in self._load_registered_hf_models():
            mname = item["name"]
            is_loaded = bool(hf_health and hf_health.get("loaded") and hf_health.get("model_name") == mname)
            vram_gb = round((hf_health.get("vram_mb", 0) / 1024.0), 2) if is_loaded and hf_health else 0.0
            installed_models.append(
                {
                    "name": mname,
                    "engine": "transformers",
                    "size_gb": item.get("size_gb", 0.0),
                    "loaded_in_vram": is_loaded,
                    "vram_gb": vram_gb,
                    "vision": bool(item.get("vision", False)),
                    "model_path": item.get("model_path"),
                    "adapter_path": item.get("adapter_path"),
                }
            )

        # Direct llama.cpp (llama-server) multi-shard + LoRA + mmproj GGUF bundles
        llama_ready = self.is_llama_server_ready()
        llama_procs = self._find_external_procs(["llama-server"], port=LLAMA_SERVER_PORT) if llama_ready else []
        if llama_ready and not self._active_llama_model:
            running_entry = self._detect_running_llama_entry_path()
            if running_entry:
                norm_running = str(Path(running_entry).resolve()) if Path(running_entry).exists() else running_entry
                for cand in self._load_registered_llamacpp_models():
                    ep = cand.get("entry_shard_path") or ""
                    norm_ep = str(Path(ep).resolve()) if ep and Path(ep).exists() else ep
                    if norm_ep and norm_ep == norm_running:
                        self._active_llama_model = cand["name"]
                        break

        llama_vram_gb = 0.0
        if llama_ready:
            measured = self._query_pids_vram_gb({p.pid for p in llama_procs})
            llama_vram_gb = measured if measured is not None else float(probe_gpu().get("vram_used_gb") or 0.0)

        registered_ggufs = self._load_registered_llamacpp_models()
        matched_any_llama = False
        for item in registered_ggufs:
            mname = item["name"]
            is_loaded = bool(
                llama_ready
                and (
                    self._active_llama_model == mname
                    or (not self._active_llama_model and len(registered_ggufs) == 1)
                )
            )
            if is_loaded:
                matched_any_llama = True
            est_vram = llama_vram_gb if (is_loaded and llama_vram_gb > 0) else (float(item.get("size_gb") or 0.0) if is_loaded else 0.0)
            installed_models.append(
                {
                    "name": mname,
                    "engine": "llamacpp",
                    "size_gb": item.get("size_gb", 0.0),
                    "loaded_in_vram": is_loaded,
                    "vram_gb": round(est_vram, 2),
                    "vision": bool(item.get("mmproj_path")),
                    "ctx_size": item.get("ctx_size", 131072),
                    "shard_count": len(item.get("shard_paths", [])),
                    "lora_count": len(item.get("lora_paths", [])),
                    "has_mmproj": bool(item.get("mmproj_path")),
                }
            )

        total_loaded_vram = sum(m["vram_gb"] for m in installed_models if m["loaded_in_vram"])
        if llama_ready and not matched_any_llama and llama_vram_gb > 0:
            total_loaded_vram += llama_vram_gb

        return {
            "installed": installed_models,
            "loaded_vram_total_gb": round(total_loaded_vram, 2),
        }

    def get_status(self) -> Dict[str, Any]:
        ollama_ready = self.is_ollama_ready()
        with self._lock:
            if ollama_ready and self._status not in ("installing",):
                self._status = "running"
            elif not ollama_ready and self._status == "running":
                # might have been stopped externally
                if self._ollama_proc is None or self._ollama_proc.poll() is not None:
                    self._status = "stopped"
            tasks_list = list(self._tasks.values())

        models_info = self.list_models()
        cfg = settings_manager.get_all()
        return {
            "ollama_installed": self.find_ollama_binary() is not None,
            "ollama_ready": ollama_ready,
            "llama_server_installed": self.find_llama_server_binary() is not None,
            "llama_server_ready": self.is_llama_server_ready(),
            "llama_building": self._llama_building,
            "status": self._status,
            "last_error": self._last_error,
            "storage_location": cfg.get("qwen_storage_location", "local"),
            "storage_dir": str(self.get_qwen_root_dir()),
            "installed_models": models_info["installed"],
            "loaded_vram_total_gb": models_info["loaded_vram_total_gb"],
            "tasks": sorted(tasks_list, key=lambda t: t["created_at"], reverse=True)[:12],
        }

    # ---------- Pulling Ollama Tags & Importing Fine-Tuned HuggingFace Models ----------
    def pull_ollama_model(self, model_tag: str) -> Dict[str, Any]:
        clean_tag = model_tag.strip()
        if not clean_tag:
            raise ValueError("模型标识不能为空")

        # Normalize public HF GGUF URL to hf.co/<owner>/<repo> if user pasted URL into quick pull
        if clean_tag.startswith("https://huggingface.co/"):
            tail = clean_tag[len("https://huggingface.co/") :].strip("/")
            parts = tail.split("/")
            if len(parts) == 2:
                clean_tag = f"hf.co/{parts[0]}/{parts[1]}"

        task_id = uuid.uuid4().hex[:8]
        task = {
            "id": task_id,
            "title": f"拉取模型 {clean_tag}",
            "status": "running",  # running | completed | error | cancelled
            "progress": 0.0,
            "detail": "正在连接推理引擎...",
            "created_at": time.time(),
        }
        self._register_task(task)

        def _worker() -> None:
            try:
                self._raise_if_cancelled(task)
                if not self.is_ollama_ready():
                    binary = self.find_ollama_binary()
                    if not binary:
                        raise RuntimeError("请先点击「一键部署并启动 Ollama 引擎」")
                    self._launch_ollama_daemon(binary)

                self.log(f"开始拉取 Ollama 模型: {clean_tag}")
                with httpx.Client(timeout=None, trust_env=False) as client:
                    with client.stream(
                        "POST",
                        f"http://127.0.0.1:{OLLAMA_PORT}/api/pull",
                        json={"name": clean_tag, "stream": True},
                    ) as resp:
                        if resp.status_code != 200:
                            raise RuntimeError(f"Ollama pull 失败 (HTTP {resp.status_code}): {resp.read().decode('utf-8', 'replace')}")
                        checked_space = False
                        for line in resp.iter_lines():
                            self._raise_if_cancelled(task)
                            if not line:
                                continue
                            data = json.loads(line)
                            if data.get("error"):
                                raise RuntimeError(str(data["error"]))
                            status_txt = data.get("status", "")
                            total = float(data.get("total") or 0)
                            comp = float(data.get("completed") or 0)
                            if total > 0 and not checked_space:
                                self._ensure_disk_headroom(self.get_ollama_models_dir(), int(total - comp), label=clean_tag)
                                checked_space = True
                            if total > 0:
                                task["progress"] = round(comp / total * 100.0, 1)
                                task["detail"] = f"{status_txt} ({comp / (1024**3):.2f} / {total / (1024**3):.2f} GB)"
                            else:
                                task["detail"] = status_txt

                task["progress"] = 100.0
                task["status"] = "completed"
                task["detail"] = "拉取完成，可开始对话"
                self.log(f"模型 {clean_tag} 拉取就绪！")
            except _QwenTaskCancelled:
                task["status"] = "cancelled"
                task["detail"] = "已取消模型拉取任务"
                self.log(f"已手动取消拉取模型: {clean_tag}", level="warn")
            except Exception as exc:
                task["status"] = "error"
                task["detail"] = str(exc)
                self.log(f"拉取 {clean_tag} 失败: {exc}", level="error")

        threading.Thread(target=_worker, daemon=True).start()
        return task

    def _download_hf_source(self, source: str, task: Dict[str, Any], label: str = "主模型") -> Path:
        """
        Accepts:
          - Local / Google Drive existing directory or .gguf file path
          - Direct single .gguf URL (https://huggingface.co/.../resolve/main/xxx.gguf)
          - HuggingFace repo ID ('owner/repo' or 'https://huggingface.co/owner/repo') -> downloads all weight/config files via aria2c + HF_TOKEN
        """
        raw = source.strip()
        as_path = Path(raw)
        if as_path.exists():
            self.log(f"检测到已有本地/云盘路径 ({label}): {as_path}")
            return as_path.resolve()

        hf_repos_root = self.get_hf_repos_dir()
        aria2_bin = shutil.which("aria2c")

        # Case A: Direct single-file .gguf URL
        if raw.startswith(("http://", "https://")) and (".gguf" in raw.lower() or "/resolve/" in raw or "/blob/" in raw):
            file_url = raw.replace("/blob/", "/resolve/", 1)
            fname = Path(urllib.parse.unquote(urllib.parse.urlsplit(file_url).path.split("/")[-1])).name
            dest_dir = hf_repos_root / fname.replace(".gguf", "")
            dest_dir.mkdir(parents=True, exist_ok=True)
            dest_file = dest_dir / fname
            task["detail"] = f"正在下载单文件 {fname} ..."
            self._fetch_single_file(file_url, dest_file, aria2_bin, task=task)
            return dest_file

        # Case B: HuggingFace Repo ID ('owner/repo') or Repo URL ('https://huggingface.co/owner/repo')
        host = "https://huggingface.co"
        branch = "main"
        if raw.startswith(("http://", "https://")):
            parsed = urllib.parse.urlsplit(raw)
            host = f"{parsed.scheme}://{parsed.netloc}"
            parts = [p for p in parsed.path.strip("/").split("/") if p]
            if len(parts) < 2:
                raise ValueError(f"无法解析 HuggingFace 仓库地址: {raw}")
            owner, repo = parts[0], parts[1]
            if len(parts) >= 4 and parts[2] == "tree":
                branch = parts[3]
        else:
            cleaned_id = raw[len("hf.co/") :] if raw.startswith("hf.co/") else raw
            parts = [p for p in cleaned_id.strip("/").split("/") if p]
            if len(parts) != 2:
                raise ValueError("请输入合法的 HuggingFace 仓库 ID (如 username/my-qwen-model) 或有效本地/云盘路径")
            owner, repo = parts[0], parts[1]

        dest_repo_dir = hf_repos_root / f"{owner}__{repo}"
        dest_repo_dir.mkdir(parents=True, exist_ok=True)

        tree_url = f"{host}/api/models/{owner}/{repo}/tree/{branch}?recursive=true"
        self.log(f"正在读取 HuggingFace 仓库文件清单: {owner}/{repo} ({branch})...")
        with httpx.Client(follow_redirects=True, timeout=30.0) as client:
            resp = client.get(tree_url, headers=download_headers(tree_url))
            if resp.status_code in (401, 403):
                raise RuntimeError(
                    f"访问私有/受限仓库 {owner}/{repo} 被拒绝 (HTTP {resp.status_code})！请先在「模型下载中心 -> 配置鉴权 Token」填入你的 HuggingFace Token。"
                )
            if resp.status_code != 200:
                raise RuntimeError(f"获取仓库 {owner}/{repo} 失败 (HTTP {resp.status_code})")
            entries = [
                e
                for e in resp.json()
                if isinstance(e, dict)
                and e.get("type") == "file"
                and not str(e.get("path", "")).startswith(".git")
                and not str(e.get("path", "")).lower().endswith((".md", ".png", ".jpg", ".gif"))
            ]

        if not entries:
            raise RuntimeError(f"仓库 {owner}/{repo} 中未找到模型文件")

        remaining_bytes = 0
        for item in entries:
            rpath = str(item.get("path", "")).lstrip("/")
            df = (dest_repo_dir / rpath).resolve()
            fsize = int(item.get("size") or (item.get("lfs") or {}).get("size") or 0)
            if not df.exists() or Path(str(df) + ".aria2").exists():
                remaining_bytes += fsize
        self._ensure_disk_headroom(dest_repo_dir, remaining_bytes, label=f"{owner}/{repo}")

        total_files = len(entries)
        for idx, item in enumerate(entries, start=1):
            self._raise_if_cancelled(task)
            rpath = str(item["path"]).lstrip("/")
            f_url = f"{host}/{owner}/{repo}/resolve/{branch}/{urllib.parse.quote(rpath)}"
            dest_file = (dest_repo_dir / rpath).resolve()
            if not str(dest_file).startswith(str(dest_repo_dir.resolve())):
                continue
            dest_file.parent.mkdir(parents=True, exist_ok=True)
            task["progress"] = round((idx - 1) / total_files * 85.0, 1)
            task["detail"] = f"下载 {label} ({idx}/{total_files}): {rpath}"
            self._fetch_single_file(f_url, dest_file, aria2_bin, task=task)

        return dest_repo_dir

    def _fetch_single_file(
        self,
        url: str,
        dest_file: Path,
        aria2_bin: Optional[str],
        task: Optional[Dict[str, Any]] = None,
        step_prefix: str = "",
    ) -> None:
        self._raise_if_cancelled(task)
        headers = download_headers(url)
        tid = task["id"] if task and task.get("id") else None
        if aria2_bin and safe_for_aria2(headers):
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
                str(dest_file.parent),
                "-o",
                dest_file.name,
            ]
            for hk, hv in headers.items():
                cmd.append(f"--header={hk}: {hv}")
            cmd.append(url)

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
            if tid:
                with self._lock:
                    self._task_procs[tid] = proc
            try:
                assert proc.stdout is not None
                for raw_line in proc.stdout:
                    if self._is_task_cancelled(task):
                        proc.terminate()
                        break
                    line = raw_line.strip()
                    if not line:
                        continue
                    m = ARIA2_PROGRESS_RE.search(line)
                    if m and task is not None:
                        dl_done, dl_total, pct, spd, eta = m.group(1), m.group(2), m.group(3), m.group(4), m.group(5) or "--"
                        task["detail"] = f"{step_prefix}{dest_file.name}: {dl_done}/{dl_total} ({pct}%) · {spd}/s · ETA {eta}"
                rc = proc.wait()
            finally:
                if tid:
                    with self._lock:
                        self._task_procs.pop(tid, None)
            if self._is_task_cancelled(task):
                aria2_ctrl = Path(str(dest_file) + ".aria2")
                if aria2_ctrl.exists():
                    aria2_ctrl.unlink(missing_ok=True)
                    dest_file.unlink(missing_ok=True)
                raise _QwenTaskCancelled("任务已手动取消")
            if rc == 0 and dest_file.exists():
                return

        part_file = dest_file.with_name(dest_file.name + ".part")
        if part_file.is_symlink():
            raise ValueError("不允许写入软链接临时文件")
        headers["Accept-Encoding"] = "identity"
        try:
            with httpx.Client(follow_redirects=True, timeout=120.0) as client:
                with client.stream("GET", url, headers=headers) as resp:
                    if resp.status_code != 200:
                        raise RuntimeError(f"下载文件 {dest_file.name} 失败 (HTTP {resp.status_code})")
                    total = int(resp.headers.get("content-length") or 0)
                    if total > 0:
                        self._ensure_disk_headroom(dest_file.parent, total, label=dest_file.name)
                    done = 0
                    with part_file.open("wb") as fp:
                        for chunk in resp.iter_bytes(chunk_size=1024 * 512):
                            self._raise_if_cancelled(task)
                            fp.write(chunk)
                            done += len(chunk)
                            if task is not None and total > 0:
                                pct = int(done / total * 100)
                                task["detail"] = f"{step_prefix}{dest_file.name}: {done / (1024**3):.2f}/{total / (1024**3):.2f}GB ({pct}%)"
        except _QwenTaskCancelled:
            part_file.unlink(missing_ok=True)
            raise

        if (total and done != total) or (not done and dest_file.suffix.lower() == ".gguf"):
            raise RuntimeError(f"下载文件长度异常: {dest_file.name}")
        part_file.replace(dest_file)

    @staticmethod
    def expand_split_gguf_urls(raw_urls: List[str], auto_complete: bool = True) -> List[str]:
        """Normalize URLs and optionally expand '...-00001-of-0000N.gguf' into all N shard URLs."""
        cleaned: List[str] = []
        for u in raw_urls:
            s = u.strip()
            if not s:
                continue
            if "huggingface.co/" in s and "/blob/" in s:
                s = s.replace("/blob/", "/resolve/", 1)
            if s not in cleaned:
                cleaned.append(s)

        if auto_complete and len(cleaned) == 1 and cleaned[0].startswith(("http://", "https://")):
            m = SHARD_FIRST_RE.match(cleaned[0])
            if m:
                prefix, first_idx_str, mid_suffix, count_str, query = (
                    m.group(1),
                    m.group(2),
                    m.group(3),
                    m.group(4),
                    m.group(5) or "",
                )
                total_shards = int(count_str)
                width = len(first_idx_str)
                if 2 <= total_shards <= 32:
                    cleaned = [
                        f"{prefix}{str(i).zfill(width)}{mid_suffix}{query}"
                        for i in range(1, total_shards + 1)
                    ]
        return cleaned

    def deploy_modular_gguf(
        self,
        shard_urls: List[str],
        alias: Optional[str] = None,
        auto_complete_shards: bool = True,
        lora_urls: Optional[List[str]] = None,
        mmproj_url: Optional[str] = None,
        ctx_size: int = 131072,
        n_gpu_layers: int = 99,
        flash_attn: bool = True,
        kv_cache_type: str = "q8_0",
        extra_args: str = "",
    ) -> Dict[str, Any]:
        """
        Zero-copy multi-module GGUF deployment via CUDA llama-server:
          1. Main model shards (e.g. 00001-of-00002.gguf + 00002-of-00002.gguf)
          2. Optional Repair LoRA / adapter .gguf files (--lora)
          3. Optional Multimodal Vision projector mmproj .gguf (--mmproj)
          4. Default 128K context (131072) with Flash Attention & KV cache quantization
        """
        expanded_shards = self.expand_split_gguf_urls(shard_urls, auto_complete=auto_complete_shards)
        if not expanded_shards:
            raise ValueError("请至少提供一条主模型 GGUF 分片链接或本地/云盘路径")

        clean_loras = self.expand_split_gguf_urls(lora_urls or [], auto_complete=False)
        clean_mmproj_list = self.expand_split_gguf_urls([mmproj_url] if mmproj_url else [], auto_complete=False)
        clean_mmproj = clean_mmproj_list[0] if clean_mmproj_list else None

        first_name = Path(urllib.parse.unquote(urllib.parse.urlsplit(expanded_shards[0]).path.split("/")[-1])).name
        base_infer = re.sub(r"-0*\d+-of-0*\d+\.gguf$", "", first_name, flags=re.IGNORECASE).replace(".gguf", "")
        raw_alias = (alias or "").strip() or base_infer or f"qwen-gguf-{int(time.time())}"
        clean_alias = re.sub(r"[^\w.-]+", "-", raw_alias).strip("-").lower()
        if not clean_alias.strip("."):
            raise ValueError("模型别名需包含文字、数字或下划线")
        gguf_model_id = f"gguf:{clean_alias}"
        root = self.get_qwen_root_dir()
        bundle_dir = root / "gguf_bundles" / self._bundle_id(gguf_model_id)
        # Reuse a valid legacy deployment rather than downloading a second copy.
        previous = next((x for x in self._read_bundles(root) if x["name"] == gguf_model_id), None)
        if previous and previous.get("bundle_dir"):
            bundle_dir = Path(previous["bundle_dir"])
        self._check_bundle(root, bundle_dir, gguf_model_id)

        task_id = uuid.uuid4().hex[:8]
        total_items = len(expanded_shards) + len(clean_loras) + (1 if clean_mmproj else 0)
        task = {
            "id": task_id,
            "title": f"部署多模块分片模型 {gguf_model_id} (共 {total_items} 个组件 · {ctx_size // 1024}K 上下文)",
            "status": "running",
            "progress": 2.0,
            "detail": "正在检查磁盘空间、CUDA llama-server 引擎与下载队列...",
            "created_at": time.time(),
        }
        self._register_task(task)

        def _worker() -> None:
            try:
                self._raise_if_cancelled(task)
                self._check_bundle(root, bundle_dir, gguf_model_id)
                bundle_dir.mkdir(parents=True, exist_ok=True)

                # Pre-check combined remote shard Content-Length before downloading 60GB+ weights
                remote_urls = [
                    u
                    for u in [*expanded_shards, *clean_loras, *([clean_mmproj] if clean_mmproj else [])]
                    if u.startswith(("http://", "https://"))
                ]
                if remote_urls:
                    needed_total = 0
                    with httpx.Client(follow_redirects=True, timeout=8.0) as probe_client:
                        for r_url in remote_urls:
                            self._raise_if_cancelled(task)
                            fn = Path(urllib.parse.unquote(urllib.parse.urlsplit(r_url).path.split("/")[-1])).name
                            if not fn.lower().endswith(".gguf"):
                                fn = f"{fn}.gguf"
                            cand = bundle_dir / fn
                            if cand.exists() and cand.stat().st_size > 1024 * 1024 and not Path(str(cand) + ".aria2").exists():
                                continue
                            try:
                                hr = probe_client.head(r_url, headers=download_headers(r_url))
                                clen = int(hr.headers.get("content-length") or 0)
                                if clen > 0:
                                    needed_total += clen
                            except Exception:
                                pass
                    if needed_total > 0:
                        self._ensure_disk_headroom(bundle_dir, needed_total, label=gguf_model_id)

                # Step 1: Ensure CUDA llama-server binary exists (auto-builds & caches to Google Drive on Colab Linux)
                if os.name != "nt" and not self.find_llama_server_binary():
                    task["detail"] = "首次运行：正在极速编译并缓存 GPU CUDA 版 llama-server..."
                    self.ensure_llama_server_installed(force_rebuild=False)

                aria2_bin = shutil.which("aria2c")

                def _resolve_item(src: str, step_idx: int, role_label: str) -> Path:
                    p = Path(src)
                    if p.exists():
                        self.log(f"使用已有本地/云盘 {role_label}: {p}")
                        return p.resolve()
                    fname = Path(urllib.parse.unquote(urllib.parse.urlsplit(src).path.split("/")[-1])).name
                    if not fname.lower().endswith(".gguf"):
                        fname = f"{fname}.gguf"
                    dest = bundle_dir / fname
                    if dest.is_symlink() or dest.resolve().parent != bundle_dir.resolve():
                        raise ValueError("模型文件路径不安全，已取消下载")
                    if dest.exists() and dest.stat().st_size > 1024 * 1024 and not Path(str(dest) + ".aria2").exists():
                        self.log(f"检测到已完整下载的 {role_label}，跳过重复拉取: {dest.name}")
                        return dest.resolve()
                    prefix = f"[{step_idx}/{total_items} {role_label}] "
                    self.log(f"开始极速拉取 {role_label} ({step_idx}/{total_items}): {fname}")
                    self._fetch_single_file(src, dest, aria2_bin, task=task, step_prefix=prefix)
                    return dest.resolve()

                step_counter = 0
                shard_paths: List[str] = []
                for idx, s_url in enumerate(expanded_shards, start=1):
                    step_counter += 1
                    task["progress"] = round((step_counter - 1) / total_items * 92.0 + 3.0, 1)
                    sp = _resolve_item(s_url, step_counter, f"主模型分片#{idx}")
                    shard_paths.append(str(sp))

                lora_paths: List[str] = []
                for idx, l_url in enumerate(clean_loras, start=1):
                    step_counter += 1
                    task["progress"] = round((step_counter - 1) / total_items * 92.0 + 3.0, 1)
                    lp = _resolve_item(l_url, step_counter, f"Repair/LoRA#{idx}")
                    lora_paths.append(str(lp))

                mmproj_path: Optional[str] = None
                if clean_mmproj:
                    step_counter += 1
                    task["progress"] = round((step_counter - 1) / total_items * 92.0 + 3.0, 1)
                    mp = _resolve_item(clean_mmproj, step_counter, "视觉模块(mmproj)")
                    mmproj_path = str(mp)

                # Pick entry shard (-00001-of-...gguf if present, else first shard)
                entry_shard = shard_paths[0]
                for sp in shard_paths:
                    if re.search(r"-0*1-of-0*\d+\.gguf$", sp, re.IGNORECASE):
                        entry_shard = sp
                        break

                all_files = [*shard_paths, *lora_paths, *([mmproj_path] if mmproj_path else [])]
                total_bytes = sum(Path(fp).stat().st_size for fp in all_files if Path(fp).exists())

                entry = {
                    "name": gguf_model_id,
                    "bundle_dir": str(bundle_dir),
                    "entry_shard_path": entry_shard,
                    "shard_paths": shard_paths,
                    "lora_paths": lora_paths,
                    "mmproj_path": mmproj_path,
                    "ctx_size": max(2048, int(ctx_size or 131072)),
                    "n_gpu_layers": int(n_gpu_layers),
                    "flash_attn": bool(flash_attn),
                    "kv_cache_type": kv_cache_type or "q8_0",
                    "extra_args": (extra_args or "").strip(),
                    "size_gb": round(total_bytes / (1024 ** 3), 2),
                    "registered_at": time.time(),
                }
                with self._lock:
                    existing = [x for x in self._read_bundles(root) if x["name"] != gguf_model_id]
                    self._save_bundles(root, [entry, *existing])

                task["progress"] = 100.0
                task["status"] = "completed"
                task["detail"] = (
                    f"部署就绪 ({round(total_bytes / (1024 ** 3), 2)} GB · {len(shard_paths)} 分片"
                    f"{f' + {len(lora_paths)} LoRA' if lora_paths else ''}"
                    f"{' + 视觉mmproj' if mmproj_path else ''} · {ctx_size // 1024}K 上下文)！切到对话页即可零拷贝启动推理。"
                )
                self.log(f"多模块 GGUF 模型 {gguf_model_id} 已全部落盘就绪（原地零拷贝，无双倍空间占用）！")
            except _QwenTaskCancelled:
                task["status"] = "cancelled"
                task["detail"] = "已取消多模块分片下载并清理未完成临时文件"
                self.log(f"已手动取消部署多模块 GGUF: {gguf_model_id}", level="warn")
            except Exception as exc:
                task["status"] = "error"
                task["detail"] = str(exc)
                self.log(f"部署多模块 GGUF 失败: {exc}", level="error")

        threading.Thread(target=_worker, daemon=True).start()
        return task

    def import_custom_hf_model(
        self,
        repo_or_path: str,
        alias: Optional[str] = None,
        adapter_repo_or_path: Optional[str] = None,
        mode: str = "ollama_auto",  # ollama_auto | ollama_q8_0 | ollama_q4_K_M | transformers
        load_in_4bit: bool = False,
        system_prompt: str = "",
    ) -> Dict[str, Any]:
        raw_src = repo_or_path.strip()
        if not raw_src:
            raise ValueError("请输入 HuggingFace 仓库 ID/URL 或云盘模型路径")

        inferred_alias = alias.strip() if alias and alias.strip() else raw_src.rstrip("/").split("/")[-1].replace(".gguf", "")
        clean_alias = _clean_alias_name(inferred_alias)

        task_id = uuid.uuid4().hex[:8]
        task = {
            "id": task_id,
            "title": f"导入自定义模型 {clean_alias}",
            "status": "running",
            "progress": 2.0,
            "detail": "正在解析并准备拉取权重...",
            "created_at": time.time(),
        }
        self._register_task(task)

        def _worker() -> None:
            try:
                self._raise_if_cancelled(task)
                model_local_path = self._download_hf_source(raw_src, task, label="主模型")
                adapter_local_path: Optional[Path] = None
                if adapter_repo_or_path and adapter_repo_or_path.strip():
                    adapter_local_path = self._download_hf_source(
                        adapter_repo_or_path.strip(), task, label="LoRA 适配器"
                    )

                if mode == "transformers":
                    self._register_transformers_model(
                        clean_alias,
                        model_local_path,
                        adapter_local_path,
                        load_in_4bit=load_in_4bit,
                    )
                    task["progress"] = 100.0
                    task["status"] = "completed"
                    task["detail"] = f"已注册为 Transformers 原生直载模型 (hf:{clean_alias})"
                    self.log(f"自定义模型 hf:{clean_alias} 已就绪（将在对话时按需原生加载进显存）！")
                    return

                # Ollama import path (GGUF or Safetensors -> ollama create)
                binary = self.find_ollama_binary()
                if not binary:
                    raise RuntimeError("尚未安装 Ollama，请先点击顶部「一键安装并启动 Ollama」，或改选「Transformers 原生直载」模式")
                if not self.is_ollama_ready():
                    self._launch_ollama_daemon(binary)

                from_target = model_local_path
                if model_local_path.is_dir():
                    ggufs = sorted(model_local_path.glob("*.gguf"))
                    if ggufs:
                        from_target = ggufs[0]

                modelfile_lines = [f'FROM "{str(from_target)}"']
                if adapter_local_path:
                    modelfile_lines.append(f'ADAPTER "{str(adapter_local_path)}"')
                if system_prompt.strip():
                    escaped_sys = system_prompt.strip().replace('"""', '\\"\\"\\"')
                    modelfile_lines.append(f'SYSTEM """{escaped_sys}"""')

                mf_path = self.get_qwen_root_dir() / f"Modelfile.{clean_alias.replace(':', '_')}"
                mf_path.write_text("\n".join(modelfile_lines) + "\n", encoding="utf-8")

                cmd = [binary, "create", clean_alias, "-f", str(mf_path)]
                if mode == "ollama_q8_0" and from_target.is_dir():
                    cmd.extend(["--quantize", "q8_0"])
                elif mode == "ollama_q4_K_M" and from_target.is_dir():
                    cmd.extend(["--quantize", "q4_K_M"])

                task["progress"] = 90.0
                task["detail"] = f"正在执行 ollama create 构建模型 {clean_alias} ..."
                self.log(f"正在构建 Ollama 模型: {' '.join(cmd)}")

                env = os.environ.copy()
                env["OLLAMA_HOST"] = f"127.0.0.1:{OLLAMA_PORT}"
                proc = subprocess.Popen(
                    cmd,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    env=env,
                )
                assert proc.stdout is not None
                out_lines: List[str] = []
                for line in proc.stdout:
                    out_lines.append(line.strip())
                    self.log(line)
                rc = proc.wait()

                if rc != 0:
                    # Automatic fallback registration into Transformers native engine so downloaded weights still work immediately!
                    if model_local_path.is_dir() and (model_local_path / "config.json").exists():
                        self.log(
                            f"提示: Ollama 转换该微调权重返回非零状态，已自动为你注册为「Transformers 原生直载模型 (hf:{clean_alias})」！",
                            level="warn",
                        )
                        self._register_transformers_model(
                            clean_alias,
                            model_local_path,
                            adapter_local_path,
                            load_in_4bit=load_in_4bit,
                        )
                        task["progress"] = 100.0
                        task["status"] = "completed"
                        task["detail"] = f"Ollama 不支持该架构转换，已自动无缝注册为 hf:{clean_alias} 原生直载模式"
                        return
                    err_tail = " | ".join(out_lines[-3:])
                    raise RuntimeError(f"ollama create 失败: {err_tail}")

                task["progress"] = 100.0
                task["status"] = "completed"
                task["detail"] = f"模型 {clean_alias} 导入完成！"
                self.log(f"自定义 HuggingFace 模型 {clean_alias} 已成功导入 Ollama！")
            except _QwenTaskCancelled:
                task["status"] = "cancelled"
                task["detail"] = "已取消自定义模型导入任务"
                self.log(f"已手动取消导入自定义模型: {clean_alias}", level="warn")
            except Exception as exc:
                task["status"] = "error"
                task["detail"] = str(exc)
                self.log(f"导入自定义模型失败: {exc}", level="error")

        threading.Thread(target=_worker, daemon=True).start()
        return task

    def _register_transformers_model(
        self,
        clean_alias: str,
        model_dir: Path,
        adapter_dir: Optional[Path],
        load_in_4bit: bool = False,
    ) -> None:
        hf_name = clean_alias if clean_alias.startswith("hf:") else f"hf:{clean_alias}"
        existing = [x for x in self._load_registered_hf_models() if x.get("name") != hf_name]
        is_vl = False
        cfg_file = model_dir / "config.json"
        if cfg_file.exists():
            try:
                cfg_txt = cfg_file.read_text(encoding="utf-8", errors="ignore").lower()
                is_vl = "vl" in cfg_txt or "vision" in cfg_txt
            except Exception:
                pass

        total_bytes = sum(f.stat().st_size for f in model_dir.rglob("*") if f.is_file()) if model_dir.is_dir() else 0
        existing.insert(
            0,
            {
                "name": hf_name,
                "model_path": str(model_dir),
                "adapter_path": str(adapter_dir) if adapter_dir else None,
                "load_in_4bit": load_in_4bit,
                "vision": is_vl,
                "size_gb": round(total_bytes / (1024 ** 3), 2),
                "registered_at": time.time(),
            },
        )
        self._save_registered_hf_models(existing)

    @staticmethod
    def _bundle_files(entry: Dict[str, Any]) -> set[Path]:
        paths = [entry.get("entry_shard_path"), entry.get("mmproj_path"),
                 *entry.get("shard_paths", []), *entry.get("lora_paths", [])]
        return {Path(p).resolve() for p in paths if p}

    def _delete_bundle(self, name: str) -> bool:
        target = next((x for x in self._load_registered_llamacpp_models() if x["name"] == name), None)
        if target is None:
            return False
        root = self.get_qwen_root_dir()
        folder = Path(target.get("bundle_dir") or "")
        self._check_bundle(root, folder, name)
        owned = self._bundle_files(target)
        items = self._read_bundles(root)
        if target not in items:
            raise ValueError("该模型由目录扫描发现，缺少本地管理记录，已保留全部文件")
        for other_root in self._all_qwen_roots():
            for other in self._read_bundles(other_root):
                if other_root == root and other == target:
                    continue
                shared_folder = other.get("bundle_dir") and Path(other["bundle_dir"]).resolve() == folder.resolve()
                if shared_folder or any(p.is_relative_to(folder.resolve()) for p in self._bundle_files(other)):
                    raise ValueError("该目录仍被其他模型使用，已取消删除")

        # Only remove listed, directly owned files. Never recursively delete a
        # directory from a registry, or unlink an external zero-copy source.
        files = list(folder.iterdir()) if folder.exists() else []
        if any(p.is_symlink() or not p.is_file() or p.suffix.lower() != ".gguf"
               or p.resolve() not in owned for p in files):
            raise ValueError("目录含未登记的文件或链接，已取消删除")
        if self._active_llama_model == name:
            self.unload_vram()
        for path in files:
            path.unlink()
        if folder.exists():
            folder.rmdir()
        self._save_bundles(root, [x for x in items if x != target])
        return True

    def delete_model(self, name: str) -> bool:
        if name.startswith("gguf:"):
            with self._lock:
                return self._delete_bundle(name)

        if name.startswith("hf:"):
            items = self._load_registered_hf_models()
            filtered = [x for x in items if x.get("name") != name]
            self._save_registered_hf_models(filtered)
            return len(filtered) != len(items)

        if not self.is_ollama_ready():
            raise RuntimeError("Ollama 服务未运行，无法删除模型")
        with httpx.Client(timeout=10.0, trust_env=False) as client:
            r = client.request("DELETE", f"http://127.0.0.1:{OLLAMA_PORT}/api/delete", json={"name": name})
            return r.status_code == 200

    # ---------- Ensure Direct llama-server (Multi-Shard GGUF + LoRA + mmproj) ----------
    def _ensure_llama_server_loaded(self, gguf_model_name: str, requested_ctx: Optional[int] = None) -> Dict[str, Any]:
        reg_map = {x["name"]: x for x in self._load_registered_llamacpp_models()}
        entry = reg_map.get(gguf_model_name)
        if not entry:
            raise RuntimeError(f"未找到注册的多模块 GGUF 模型: {gguf_model_name}")

        if self._active_llama_model == gguf_model_name and self.is_llama_server_ready():
            return entry

        # Evict any resident Ollama/HF/previous llama-server model first so 60GB+ weights get clean GPU VRAM
        self.unload_vram()
        llama_bin = self.ensure_llama_server_installed(force_rebuild=False)

        ctx_val = int(requested_ctx or entry.get("ctx_size") or 131072)
        cmd: List[str] = [
            llama_bin,
            "-m",
            entry["entry_shard_path"],
            "--ctx-size",
            str(ctx_val),
            "--parallel",
            "1",
            "-ngl",
            str(entry.get("n_gpu_layers", 99)),
            "--jinja",
            "--host",
            "127.0.0.1",
            "--port",
            str(LLAMA_SERVER_PORT),
        ]
        if entry.get("flash_attn", True):
            cmd.extend(["--flash-attn", "on"])

        kv_t = (entry.get("kv_cache_type") or "q8_0").strip()
        if kv_t and kv_t != "f16":
            cmd.extend(["--cache-type-k", kv_t, "--cache-type-v", kv_t])

        for lp in entry.get("lora_paths", []):
            if lp and Path(lp).exists():
                cmd.extend(["--lora", lp])

        mmproj = entry.get("mmproj_path")
        if mmproj and Path(mmproj).exists():
            cmd.extend(["--mmproj", mmproj])

        extra = (entry.get("extra_args") or "").strip()
        if extra:
            import shlex

            try:
                cmd.extend(shlex.split(extra))
            except ValueError:
                pass

        self.log(f"正在启动 llama-server 加载 {gguf_model_name} (上下文 {ctx_val} tokens): {' '.join(cmd)}")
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
        with self._lock:
            self._llama_proc = proc
            self._active_llama_model = gguf_model_name

        def _watch_llama() -> None:
            assert proc.stdout is not None
            try:
                for line in proc.stdout:
                    if "/health" in line:
                        continue
                    self.log(line)
            except Exception:
                pass
            finally:
                with self._lock:
                    if self._llama_proc is proc:
                        self._llama_proc = None
                        self._active_llama_model = None

        threading.Thread(target=_watch_llama, daemon=True).start()

        # Wait up to 300s for large 60GB+ shards to map into GPU VRAM
        for _ in range(300):
            if proc.poll() is not None:
                raise RuntimeError(f"llama-server 启动异常退出 (code={proc.returncode})，请检查 Qwen 引擎日志（如显存余量或分片完整性）")
            if self.is_llama_server_ready():
                self.log(f"llama-server 模型 {gguf_model_name} 已完成 GPU 显存加载，开始推理！")
                return entry
            time.sleep(1.0)

        raise RuntimeError("llama-server 加载大模型超时 (300s)，请查看日志")

    # ---------- Ensure Direct HF Subprocess Worker ----------
    def _ensure_hf_worker_loaded(self, hf_model_name: str) -> None:
        reg_map = {x["name"]: x for x in self._load_registered_hf_models()}
        entry = reg_map.get(hf_model_name)
        if not entry:
            raise RuntimeError(f"未找到注册的 Transformers 模型: {hf_model_name}")

        health = self.is_hf_worker_ready()
        if not health:
            with self._lock:
                if self._hf_worker_proc is None or self._hf_worker_proc.poll() is not None:
                    self.log(f"正在拉起独立 Transformers 推理子进程 (:{HF_WORKER_PORT})...")
                    worker_script = Path(__file__).resolve().parent / "hf_worker.py"
                    self._hf_worker_proc = subprocess.Popen(
                        [sys.executable, str(worker_script), "--port", str(HF_WORKER_PORT)],
                        stdout=subprocess.PIPE,
                        stderr=subprocess.STDOUT,
                        text=True,
                        encoding="utf-8",
                        errors="replace",
                        start_new_session=(os.name != "nt"),
                    )
            for _ in range(30):
                if self.is_hf_worker_ready():
                    break
                time.sleep(0.5)

        self.log(f"正在将微调权重 {hf_model_name} 加载至 GPU 显存...")
        with httpx.Client(timeout=300.0, trust_env=False) as client:
            r = client.post(
                f"http://127.0.0.1:{HF_WORKER_PORT}/load",
                json={
                    "model_name": hf_model_name,
                    "model_path": entry["model_path"],
                    "adapter_path": entry.get("adapter_path"),
                    "load_in_4bit": bool(entry.get("load_in_4bit", False)),
                },
            )
            if r.status_code != 200:
                raise RuntimeError(f"加载 Transformers 权重失败: {r.text}")

    # ---------- Unified Streaming & Non-Streaming Chat ----------
    def stream_chat_chunks(
        self,
        model: str,
        messages: List[Dict[str, Any]],
        temperature: float = 0.7,
        top_p: float = 0.9,
        max_tokens: int = 2048,
        num_ctx: int = 131072,
        enable_thinking: Optional[bool] = None,
    ) -> Generator[Dict[str, str], None, None]:
        """
        Yields dicts like {'content': '...', 'thinking': '...'}.
        Supports both Ollama models and 'hf:<alias>' native Transformers fine-tuned models.
        """
        prepared_msgs: List[Dict[str, Any]] = []
        for idx, m in enumerate(messages):
            role = m.get("role", "user")
            content = str(m.get("content", ""))
            # Qwen3 /think or /no_think control tag on the latest user turn when explicitly toggled
            if (
                enable_thinking is not None
                and "qwen3" in model.lower()
                and role == "user"
                and idx == len(messages) - 1
                and "/think" not in content
                and "/no_think" not in content
            ):
                suffix = " /think" if enable_thinking else " /no_think"
                content = content + suffix

            msg_obj: Dict[str, Any] = {"role": role, "content": content}
            raw_imgs = m.get("images") or []
            if raw_imgs:
                cleaned_imgs = [img.split(",", 1)[-1] if "," in img else img for img in raw_imgs if img]
                if cleaned_imgs:
                    msg_obj["images"] = cleaned_imgs
            prepared_msgs.append(msg_obj)

        if model.startswith("gguf:"):
            self._ensure_llama_server_loaded(model, requested_ctx=num_ctx)
            oai_msgs: List[Dict[str, Any]] = []
            for m in prepared_msgs:
                imgs = m.get("images") or []
                if imgs:
                    parts: List[Dict[str, Any]] = [
                        {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}}
                        for b64 in imgs
                    ]
                    if m.get("content"):
                        parts.append({"type": "text", "text": str(m["content"])})
                    oai_msgs.append({"role": m["role"], "content": parts})
                else:
                    oai_msgs.append({"role": m["role"], "content": str(m.get("content", ""))})

            with httpx.Client(timeout=None, trust_env=False) as client:
                with client.stream(
                    "POST",
                    f"http://127.0.0.1:{LLAMA_SERVER_PORT}/v1/chat/completions",
                    json={
                        "model": model,
                        "messages": oai_msgs,
                        "temperature": temperature,
                        "top_p": top_p,
                        "max_tokens": max_tokens,
                        "stream": True,
                    },
                ) as resp:
                    if resp.status_code != 200:
                        err_body = resp.read().decode("utf-8", "replace")
                        raise RuntimeError(f"llama-server 推理失败 (HTTP {resp.status_code}): {err_body}")
                    for raw_line in resp.iter_lines():
                        line = raw_line.strip()
                        if not line or not line.startswith("data:"):
                            continue
                        data_str = line[5:].strip()
                        if data_str == "[DONE]":
                            break
                        frame = json.loads(data_str)
                        choices = frame.get("choices") or []
                        if not choices:
                            continue
                        delta = choices[0].get("delta") or {}
                        out_chunk: Dict[str, str] = {}
                        if delta.get("reasoning_content"):
                            out_chunk["thinking"] = delta["reasoning_content"]
                        if delta.get("content"):
                            out_chunk["content"] = delta["content"]
                        if out_chunk:
                            yield out_chunk
            return

        if model.startswith("hf:"):
            self._ensure_hf_worker_loaded(model)
            with httpx.Client(timeout=None, trust_env=False) as client:
                with client.stream(
                    "POST",
                    f"http://127.0.0.1:{HF_WORKER_PORT}/chat",
                    json={
                        "messages": prepared_msgs,
                        "temperature": temperature,
                        "top_p": top_p,
                        "max_tokens": max_tokens,
                        "stream": True,
                    },
                ) as resp:
                    if resp.status_code != 200:
                        err_body = resp.read().decode("utf-8", "replace")
                        raise RuntimeError(f"Transformers 推理报错: {err_body}")
                    for line in resp.iter_lines():
                        if line:
                            chunk = json.loads(line)
                            if chunk.get("content"):
                                yield {"content": chunk["content"]}
            return

        # Ollama chat API
        if not self.is_ollama_ready():
            raise RuntimeError("Ollama 推理服务尚未启动，请先点击「启动引擎」")

        ollama_payload: Dict[str, Any] = {
            "model": model,
            "messages": prepared_msgs,
            "stream": True,
            "options": {
                "temperature": temperature,
                "top_p": top_p,
                "num_predict": max_tokens,
                "num_ctx": num_ctx,
            },
        }

        with httpx.Client(timeout=None, trust_env=False) as client:
            with client.stream(
                "POST",
                f"http://127.0.0.1:{OLLAMA_PORT}/api/chat",
                json=ollama_payload,
            ) as resp:
                if resp.status_code != 200:
                    err_body = resp.read().decode("utf-8", "replace")
                    raise RuntimeError(f"Ollama 推理请求失败 (HTTP {resp.status_code}): {err_body}")
                for line in resp.iter_lines():
                    if not line:
                        continue
                    data = json.loads(line)
                    if data.get("error"):
                        raise RuntimeError(str(data["error"]))
                    msg_part = data.get("message") or {}
                    out: Dict[str, str] = {}
                    if msg_part.get("thinking"):
                        out["thinking"] = msg_part["thinking"]
                    if msg_part.get("content"):
                        out["content"] = msg_part["content"]
                    if out:
                        yield out

    # ---------- Persistent Cloud Chat History ----------
    def list_sessions(self) -> List[Dict[str, Any]]:
        cdir = self.get_chats_dir()
        sessions: List[Dict[str, Any]] = []
        for fp in sorted(cdir.glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True):
            try:
                raw = json.loads(fp.read_text(encoding="utf-8"))
                sessions.append(
                    {
                        "id": raw.get("id") or fp.stem,
                        "title": raw.get("title") or "新对话",
                        "model": raw.get("model") or "",
                        "updated_at": raw.get("updated_at") or fp.stat().st_mtime,
                        "message_count": len(raw.get("messages", [])),
                    }
                )
            except Exception:
                pass
        return sessions

    def get_session(self, session_id: str) -> Dict[str, Any]:
        safe_id = Path(session_id).name
        fp = self.get_chats_dir() / f"{safe_id}.json"
        if not fp.exists():
            raise FileNotFoundError("会话不存在")
        return json.loads(fp.read_text(encoding="utf-8"))

    def save_session(self, session_data: Dict[str, Any]) -> Dict[str, Any]:
        sid = session_data.get("id") or f"chat_{uuid.uuid4().hex[:10]}"
        safe_id = "".join(ch for ch in sid if ch.isalnum() or ch in ("_", "-"))
        msgs = session_data.get("messages", [])
        title = (session_data.get("title") or "").strip()
        if not title or title == "新对话":
            first_user = next((m.get("content", "") for m in msgs if m.get("role") == "user"), "")
            if first_user:
                title = str(first_user).strip()[:28]
        payload = {
            "id": safe_id,
            "title": title or "新对话",
            "model": session_data.get("model") or "",
            "system_prompt": session_data.get("system_prompt") or "",
            "messages": msgs,
            "updated_at": time.time(),
        }
        fp = self.get_chats_dir() / f"{safe_id}.json"
        fp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        return payload

    def delete_session(self, session_id: str) -> bool:
        safe_id = Path(session_id).name
        fp = self.get_chats_dir() / f"{safe_id}.json"
        if fp.exists():
            fp.unlink()
            return True
        return False


qwen_manager = QwenDeploymentManager()
