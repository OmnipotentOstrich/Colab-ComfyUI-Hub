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
from typing import Any, Deque, Dict, Generator, List, Optional, Tuple

import httpx

from backend.core.comfy_manager import comfy_manager
from backend.core.config import (
    HF_WORKER_PORT,
    OLLAMA_PORT,
    PRESETS_DIR,
    RUNTIME_STATE_DIR,
    settings_manager,
)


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
        self._status: str = "stopped"  # stopped | installing | starting | running | error
        self._last_error: Optional[str] = None
        self._active_storage_path: Optional[str] = None
        self._tasks: Dict[str, Dict[str, Any]] = {}
        self._logs: Deque[Dict[str, Any]] = collections.deque(maxlen=600)
        self._log_seq: int = 0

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

        if freed_models:
            self.log(f"已从 GPU 显存卸载模型: {', '.join(freed_models)}")
        return {"unloaded": freed_models}

    # ---------- Status & Model Inventory ----------
    def _load_registered_hf_models(self) -> List[Dict[str, Any]]:
        reg = self._hf_registry_path()
        if not reg.exists():
            return []
        try:
            data = json.loads(reg.read_text(encoding="utf-8"))
            return data if isinstance(data, list) else []
        except Exception:
            return []

    def _save_registered_hf_models(self, items: List[Dict[str, Any]]) -> None:
        self._hf_registry_path().write_text(
            json.dumps(items, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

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

        return {
            "installed": installed_models,
            "loaded_vram_total_gb": round(sum(m["vram_gb"] for m in installed_models if m["loaded_in_vram"]), 2),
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
            "status": "running",  # running | completed | error
            "progress": 0.0,
            "detail": "正在连接推理引擎...",
            "created_at": time.time(),
        }
        with self._lock:
            self._tasks[task_id] = task

        def _worker() -> None:
            try:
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
                        for line in resp.iter_lines():
                            if not line:
                                continue
                            data = json.loads(line)
                            if data.get("error"):
                                raise RuntimeError(str(data["error"]))
                            status_txt = data.get("status", "")
                            total = float(data.get("total") or 0)
                            comp = float(data.get("completed") or 0)
                            if total > 0:
                                task["progress"] = round(comp / total * 100.0, 1)
                                task["detail"] = f"{status_txt} ({comp / (1024**3):.2f} / {total / (1024**3):.2f} GB)"
                            else:
                                task["detail"] = status_txt

                task["progress"] = 100.0
                task["status"] = "completed"
                task["detail"] = "拉取完成，可开始对话"
                self.log(f"模型 {clean_tag} 拉取就绪！")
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

        cfg = settings_manager.get_all()
        hf_token = (cfg.get("hf_token") or "").strip()
        headers: Dict[str, str] = {"User-Agent": "Colab-ComfyUI-Hub/1.0"}
        if hf_token:
            headers["Authorization"] = f"Bearer {hf_token}"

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
            self._fetch_single_file(file_url, headers, dest_file, aria2_bin)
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
            resp = client.get(tree_url, headers=headers)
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

        total_files = len(entries)
        for idx, item in enumerate(entries, start=1):
            rpath = str(item["path"]).lstrip("/")
            f_url = f"{host}/{owner}/{repo}/resolve/{branch}/{urllib.parse.quote(rpath)}"
            dest_file = (dest_repo_dir / rpath).resolve()
            if not str(dest_file).startswith(str(dest_repo_dir.resolve())):
                continue
            dest_file.parent.mkdir(parents=True, exist_ok=True)
            task["progress"] = round((idx - 1) / total_files * 85.0, 1)
            task["detail"] = f"下载 {label} ({idx}/{total_files}): {rpath}"
            self._fetch_single_file(f_url, headers, dest_file, aria2_bin)

        return dest_repo_dir

    def _fetch_single_file(
        self,
        url: str,
        headers: Dict[str, str],
        dest_file: Path,
        aria2_bin: Optional[str],
    ) -> None:
        if aria2_bin:
            cmd = [
                aria2_bin,
                "--console-log-level=warn",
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
            rc = subprocess.run(cmd, check=False).returncode
            if rc == 0 and dest_file.exists():
                return

        with httpx.Client(follow_redirects=True, timeout=120.0) as client:
            with client.stream("GET", url, headers=headers) as resp:
                if resp.status_code >= 400:
                    raise RuntimeError(f"下载文件 {dest_file.name} 失败 (HTTP {resp.status_code})")
                with dest_file.open("wb") as fp:
                    for chunk in resp.iter_bytes(chunk_size=1024 * 256):
                        fp.write(chunk)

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
        with self._lock:
            self._tasks[task_id] = task

        def _worker() -> None:
            try:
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

    def delete_model(self, name: str) -> bool:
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
        num_ctx: int = 8192,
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
