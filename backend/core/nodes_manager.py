import io
import json
import os
import shutil
import stat
import subprocess
import sys
import threading
import time
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from backend.core.comfy_manager import comfy_manager
from backend.core.config import COMFY_DIR, PRESETS_DIR, settings_manager

IGNORED_ENTRIES = {"__pycache__", "example_node.py.example", "websocket_image_save.py", "colab_hub_compat"}
IGNORED_UPLOAD_PARTS = {"__pycache__", ".git", ".venv", "venv", "node_modules", "__MACOSX"}
SOURCE_META_FILE = ".colab_hub_source.json"


def _force_remove_readonly(func: Any, path: str, _: Any) -> None:
    try:
        os.chmod(path, stat.S_IWRITE)
        func(path)
    except Exception:
        pass


def _sanitize_node_folder_name(raw: str) -> str:
    cleaned = Path((raw or "").strip().replace("\\", "/").strip("/")).name
    if cleaned.lower().endswith(".zip"):
        cleaned = cleaned[:-4]
    cleaned = "".join(ch for ch in cleaned if ch.isalnum() or ch in ("_", "-", "."))
    if not cleaned or cleaned in (".", "..") or cleaned.startswith("."):
        raise ValueError(f"非法的自定义节点目录名: {raw}")
    return cleaned


class CustomNodesManager:
    """Manages ComfyUI Custom Nodes: Git install, local Folder/ZIP upload, pip repair, and Google Drive auto-restore."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._busy_nodes: Dict[str, str] = {}  # folder_name -> current action

    @property
    def nodes_root(self) -> Path:
        root = COMFY_DIR / "custom_nodes"
        root.mkdir(parents=True, exist_ok=True)
        return root

    @property
    def _gdrive_sync_enabled(self) -> bool:
        return settings_manager.gdrive_available and bool(
            settings_manager.get_all().get("enable_gdrive_nodes", True)
        )

    def _gdrive_manifest_path(self) -> Optional[Path]:
        if not settings_manager.gdrive_available:
            return None
        cfg_dir = settings_manager.gdrive_hub_dir / "config"
        cfg_dir.mkdir(parents=True, exist_ok=True)
        return cfg_dir / "saved_custom_nodes.json"

    def _gdrive_backup_dir(self) -> Optional[Path]:
        if not settings_manager.gdrive_available:
            return None
        bdir = settings_manager.gdrive_hub_dir / "custom_nodes_backup"
        bdir.mkdir(parents=True, exist_ok=True)
        return bdir

    def load_presets(self) -> List[Dict[str, Any]]:
        path = PRESETS_DIR / "custom_nodes.json"
        if not path.exists():
            return []
        try:
            return json.loads(path.read_text(encoding="utf-8")).get("nodes", [])
        except Exception:
            return []

    @staticmethod
    def _git_info(folder: Path) -> Dict[str, Optional[str]]:
        if not (folder / ".git").exists():
            return {"remote_url": None, "commit": None}
        remote_url = None
        commit = None
        try:
            r1 = subprocess.run(
                ["git", "-C", str(folder), "config", "--get", "remote.origin.url"],
                capture_output=True,
                text=True,
                timeout=3,
                check=False,
            )
            if r1.returncode == 0:
                remote_url = r1.stdout.strip()
            r2 = subprocess.run(
                ["git", "-C", str(folder), "rev-parse", "--short", "HEAD"],
                capture_output=True,
                text=True,
                timeout=3,
                check=False,
            )
            if r2.returncode == 0:
                commit = r2.stdout.strip()
        except Exception:
            pass
        return {"remote_url": remote_url, "commit": commit}

    @staticmethod
    def _read_local_source_meta(folder: Path) -> Optional[Dict[str, Any]]:
        meta_file = folder / SOURCE_META_FILE
        if meta_file.exists():
            try:
                return json.loads(meta_file.read_text(encoding="utf-8"))
            except Exception:
                return None
        return None

    def list_nodes(self) -> Dict[str, Any]:
        installed: List[Dict[str, Any]] = []
        installed_by_base: Dict[str, Dict[str, Any]] = {}

        if self.nodes_root.exists():
            for entry in sorted(self.nodes_root.iterdir(), key=lambda p: p.name.lower()):
                if entry.name in IGNORED_ENTRIES or entry.name.startswith("."):
                    continue
                if not entry.is_dir():
                    continue
                enabled = not entry.name.endswith(".disabled")
                base_name = entry.name[:-9] if not enabled else entry.name
                git_meta = self._git_info(entry)
                local_meta = self._read_local_source_meta(entry)
                source_type = (
                    "local"
                    if (local_meta and local_meta.get("source") == "local_upload")
                    else ("git" if git_meta["remote_url"] else "local")
                )
                has_req = (entry / "requirements.txt").exists() or (entry / "install.py").exists()
                bdir = self._gdrive_backup_dir()
                backed_up = bool(
                    bdir and (bdir / f"{base_name}.zip").exists()
                ) if source_type == "local" else bool(self._gdrive_sync_enabled and git_meta["remote_url"])

                info = {
                    "folder_name": entry.name,
                    "base_name": base_name,
                    "enabled": enabled,
                    "source_type": source_type,  # git | local
                    "backed_up": backed_up,
                    "remote_url": git_meta["remote_url"],
                    "commit": git_meta["commit"],
                    "has_requirements": has_req,
                    "busy_action": self._busy_nodes.get(base_name),
                }
                installed.append(info)
                installed_by_base[base_name.lower()] = info

        presets = []
        for p in self.load_presets():
            item = dict(p)
            folder_key = (p.get("folder_name") or p.get("id") or "").lower()
            inst = installed_by_base.get(folder_key)
            item["installed"] = inst is not None
            item["enabled"] = inst["enabled"] if inst else False
            item["busy_action"] = self._busy_nodes.get(p.get("folder_name") or "")
            presets.append(item)

        saved_summary = self.get_gdrive_saved_summary()

        return {
            "installed": installed,
            "presets": presets,
            "busy_nodes": dict(self._busy_nodes),
            "gdrive_sync": saved_summary,
        }

    # ---------- Google Drive Persistence & Auto-Restore ----------
    def get_gdrive_saved_summary(self) -> Dict[str, Any]:
        mpath = self._gdrive_manifest_path()
        bdir = self._gdrive_backup_dir()
        if not settings_manager.gdrive_available or not mpath:
            return {
                "available": False,
                "enabled": False,
                "git_count": 0,
                "local_zip_count": 0,
                "backup_dir": None,
            }
        git_count = 0
        if mpath.exists():
            try:
                data = json.loads(mpath.read_text(encoding="utf-8"))
                git_count = len(data.get("git_nodes", []))
            except Exception:
                pass
        local_zips = list(bdir.glob("*.zip")) if (bdir and bdir.exists()) else []
        return {
            "available": True,
            "enabled": bool(settings_manager.get_all().get("enable_gdrive_nodes", True)),
            "git_count": git_count,
            "local_zip_count": len(local_zips),
            "backup_dir": str(bdir) if bdir else None,
        }

    def _backup_node_folder_to_gdrive_zip(self, node_dir: Path, base_name: str) -> Optional[Path]:
        bdir = self._gdrive_backup_dir()
        if not bdir:
            return None
        zip_target = bdir / f"{base_name}.zip"
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
            for root, dirs, files in os.walk(node_dir):
                dirs[:] = [d for d in dirs if d not in IGNORED_UPLOAD_PARTS]
                for fname in files:
                    if fname.endswith((".pyc", ".pyo")):
                        continue
                    fpath = Path(root) / fname
                    rel = str(fpath.relative_to(node_dir)).replace("\\", "/")
                    zf.write(fpath, arcname=f"{base_name}/{rel}")
        zip_target.write_bytes(buf.getvalue())
        return zip_target

    def sync_all_to_gdrive(self) -> Dict[str, Any]:
        """Persist current installed Git nodes manifest & pack local custom nodes into Google Drive backup."""
        if not settings_manager.gdrive_available:
            return {"ok": False, "reason": "Google Drive 未挂载"}

        mpath = self._gdrive_manifest_path()
        assert mpath is not None

        git_nodes: List[Dict[str, Any]] = []
        local_nodes: List[Dict[str, Any]] = []

        if self.nodes_root.exists():
            for entry in sorted(self.nodes_root.iterdir(), key=lambda p: p.name.lower()):
                if entry.name in IGNORED_ENTRIES or entry.name.startswith(".") or not entry.is_dir():
                    continue
                enabled = not entry.name.endswith(".disabled")
                base_name = entry.name[:-9] if not enabled else entry.name
                git_meta = self._git_info(entry)
                if git_meta["remote_url"]:
                    git_nodes.append(
                        {
                            "base_name": base_name,
                            "repo_url": git_meta["remote_url"],
                            "enabled": enabled,
                        }
                    )
                else:
                    # Local / private custom node -> archive into custom_nodes_backup/<base_name>.zip
                    bdir = self._gdrive_backup_dir()
                    zip_file = bdir / f"{base_name}.zip" if bdir else None
                    if zip_file and not zip_file.exists():
                        self._backup_node_folder_to_gdrive_zip(entry, base_name)
                    local_nodes.append(
                        {
                            "base_name": base_name,
                            "backup_zip": f"{base_name}.zip",
                            "enabled": enabled,
                        }
                    )

        payload = {
            "updated_at": time.time(),
            "git_nodes": git_nodes,
            "local_nodes": local_nodes,
        }
        mpath.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        return {
            "ok": True,
            "git_count": len(git_nodes),
            "local_count": len(local_nodes),
        }

    def restore_from_gdrive_sync(self) -> Dict[str, Any]:
        """Synchronously restore saved Git nodes and local uploaded node ZIP backups from Google Drive."""
        if not settings_manager.gdrive_available:
            return {"restored_git": 0, "restored_local": 0}

        mpath = self._gdrive_manifest_path()
        bdir = self._gdrive_backup_dir()
        git_entries: List[Dict[str, Any]] = []
        disabled_map: Dict[str, bool] = {}

        if mpath and mpath.exists():
            try:
                manifest = json.loads(mpath.read_text(encoding="utf-8"))
                git_entries = manifest.get("git_nodes", [])
                for item in [*git_entries, *manifest.get("local_nodes", [])]:
                    if not item.get("enabled", True):
                        disabled_map[item["base_name"]] = True
            except Exception:
                pass

        restored_git = 0
        restored_local = 0

        # 1. Restore Git nodes
        for g in git_entries:
            bname = g.get("base_name")
            rurl = g.get("repo_url")
            if not bname or not rurl:
                continue
            active_dir = self.nodes_root / bname
            dis_dir = self.nodes_root / f"{bname}.disabled"
            if active_dir.exists() or dis_dir.exists():
                continue
            target = dis_dir if disabled_map.get(bname) else active_dir
            comfy_manager.append_log(f"[云盘插件恢复] 正在恢复 Git 节点 {bname}...", source="nodes")
            rc = self._run_logged(["git", "clone", "--depth", "1", rurl, str(target)])
            if rc == 0:
                restored_git += 1
                if not disabled_map.get(bname):
                    self._install_node_dependencies(target)

        # 2. Restore local custom node ZIP backups (including any .zip dropped directly into custom_nodes_backup/)
        if bdir and bdir.exists():
            for zpath in sorted(bdir.glob("*.zip")):
                bname = zpath.stem
                active_dir = self.nodes_root / bname
                dis_dir = self.nodes_root / f"{bname}.disabled"
                if active_dir.exists() or dis_dir.exists():
                    continue
                try:
                    comfy_manager.append_log(f"[云盘插件恢复] 正在恢复本地自定义节点 {bname}.zip ...", source="nodes")
                    extracted_dir = self._extract_zip_to_node_dir(
                        zpath.read_bytes(),
                        original_filename=zpath.name,
                        custom_folder_name=bname,
                        overwrite=True,
                    )
                    if disabled_map.get(bname):
                        extracted_dir.rename(dis_dir)
                    else:
                        self._install_node_dependencies(extracted_dir)
                    restored_local += 1
                except Exception as exc:
                    comfy_manager.append_log(
                        f"[云盘插件恢复] 解压 {zpath.name} 失败: {exc}",
                        source="nodes",
                        level="error",
                    )

        if restored_git or restored_local:
            comfy_manager.append_log(
                f"[云盘插件恢复] 已从 Google Drive 自动恢复 {restored_git} 个 Git 插件与 {restored_local} 个本地自定义节点！",
                source="nodes",
            )
        return {"restored_git": restored_git, "restored_local": restored_local}

    def restore_from_gdrive_async(self) -> Dict[str, Any]:
        if not settings_manager.gdrive_available:
            raise RuntimeError("当前未挂载 Google Drive，无法从云盘恢复插件")
        threading.Thread(target=self.restore_from_gdrive_sync, daemon=True).start()
        return {"status": "restoring"}

    # ---------- Local Custom Node Upload (ZIP & Direct Folder) ----------
    def _extract_zip_to_node_dir(
        self,
        zip_bytes: bytes,
        original_filename: str,
        custom_folder_name: Optional[str] = None,
        overwrite: bool = True,
    ) -> Path:
        if not zip_bytes:
            raise ValueError("上传的 ZIP 文件为空")
        try:
            zf = zipfile.ZipFile(io.BytesIO(zip_bytes))
        except zipfile.BadZipFile as exc:
            raise ValueError("无效的 ZIP 压缩包文件") from exc

        valid_members: List[zipfile.ZipInfo] = []
        top_prefixes = set()
        has_root_file = False

        for info in zf.infolist():
            norm = info.filename.replace("\\", "/").lstrip("/")
            if not norm or norm.endswith("/"):
                continue
            parts = norm.split("/")
            if any(p in ("..", ".") for p in parts):
                raise ValueError("ZIP 包包含非法的相对路径 (..)")
            if any(p in IGNORED_UPLOAD_PARTS for p in parts) or parts[-1] == ".DS_Store":
                continue
            valid_members.append(info)
            if len(parts) == 1:
                has_root_file = True
            else:
                top_prefixes.add(parts[0])

        if not valid_members:
            raise ValueError("ZIP 压缩包内未找到有效的插件代码文件")

        strip_prefix = ""
        inferred_name = Path(original_filename or "custom_node").stem
        if not has_root_file and len(top_prefixes) == 1:
            only_top = next(iter(top_prefixes))
            strip_prefix = f"{only_top}/"
            inferred_name = only_top

        safe_folder = _sanitize_node_folder_name(custom_folder_name or inferred_name)
        target_dir = (self.nodes_root / safe_folder).resolve()
        disabled_dir = (self.nodes_root / f"{safe_folder}.disabled").resolve()

        if (target_dir.exists() or disabled_dir.exists()) and not overwrite:
            raise RuntimeError(f"节点目录 {safe_folder} 已存在，若需更新请勾选「覆盖同名节点」")

        for existing_dir in (target_dir, disabled_dir):
            if existing_dir.exists():
                shutil.rmtree(existing_dir, onerror=_force_remove_readonly)

        target_dir.mkdir(parents=True, exist_ok=True)
        for info in valid_members:
            norm = info.filename.replace("\\", "/").lstrip("/")
            rel = norm[len(strip_prefix) :] if (strip_prefix and norm.startswith(strip_prefix)) else norm
            if not rel:
                continue
            dest_file = (target_dir / rel).resolve()
            if not str(dest_file).startswith(str(target_dir)):
                raise ValueError("检测到越界解压路径")
            dest_file.parent.mkdir(parents=True, exist_ok=True)
            dest_file.write_bytes(zf.read(info))

        (target_dir / SOURCE_META_FILE).write_text(
            json.dumps(
                {
                    "source": "local_upload",
                    "folder_name": safe_folder,
                    "uploaded_at": time.time(),
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        return target_dir

    def install_local_zip(
        self,
        zip_bytes: bytes,
        original_filename: str,
        custom_folder_name: Optional[str] = None,
        overwrite: bool = True,
        auto_install_deps: bool = True,
    ) -> Dict[str, Any]:
        target_dir = self._extract_zip_to_node_dir(
            zip_bytes=zip_bytes,
            original_filename=original_filename,
            custom_folder_name=custom_folder_name,
            overwrite=overwrite,
        )
        base_name = target_dir.name
        comfy_manager.append_log(f"[本地节点上传] 已解压安装本地节点至 custom_nodes/{base_name}", source="nodes")

        if self._gdrive_sync_enabled:
            self._backup_node_folder_to_gdrive_zip(target_dir, base_name)
            self.sync_all_to_gdrive()
            comfy_manager.append_log(
                f"[本地节点上传] 已同步备份 {base_name}.zip 至 Google Drive (下次开 Colab 自动恢复)",
                source="nodes",
            )

        if auto_install_deps:
            self._spawn_post_upload_deps(target_dir, base_name)

        return {"folder_name": base_name, "backed_up": self._gdrive_sync_enabled}

    def install_local_folder_files(
        self,
        files_with_relpaths: List[Tuple[str, bytes]],
        custom_folder_name: Optional[str] = None,
        overwrite: bool = True,
        auto_install_deps: bool = True,
    ) -> Dict[str, Any]:
        if not files_with_relpaths:
            raise ValueError("未接收到任何有效的文件夹文件")

        cleaned_items: List[Tuple[List[str], bytes]] = []
        top_names = set()
        has_single_part = False

        for rel_raw, data in files_with_relpaths:
            norm = (rel_raw or "").replace("\\", "/").lstrip("/")
            if not norm:
                continue
            parts = [p for p in norm.split("/") if p]
            if not parts or any(p in ("..", ".") for p in parts):
                raise ValueError(f"非法的相对文件路径: {rel_raw}")
            if any(p in IGNORED_UPLOAD_PARTS for p in parts) or parts[-1] in (".DS_Store", "Thumbs.db"):
                continue
            cleaned_items.append((parts, data))
            if len(parts) == 1:
                has_single_part = True
            else:
                top_names.add(parts[0])

        if not cleaned_items:
            raise ValueError("所选文件夹内没有有效的代码文件（已自动跳过 __pycache__ / .git）")

        strip_first = not has_single_part and len(top_names) == 1
        inferred_folder = next(iter(top_names)) if strip_first else "my_custom_node"
        safe_folder = _sanitize_node_folder_name(custom_folder_name or inferred_folder)

        target_dir = (self.nodes_root / safe_folder).resolve()
        disabled_dir = (self.nodes_root / f"{safe_folder}.disabled").resolve()

        if (target_dir.exists() or disabled_dir.exists()) and not overwrite:
            raise RuntimeError(f"节点目录 {safe_folder} 已存在，若需更新请勾选「覆盖同名节点」")

        for existing_dir in (target_dir, disabled_dir):
            if existing_dir.exists():
                shutil.rmtree(existing_dir, onerror=_force_remove_readonly)

        target_dir.mkdir(parents=True, exist_ok=True)
        written_count = 0
        for parts, content in cleaned_items:
            rel_parts = parts[1:] if strip_first else parts
            if not rel_parts:
                continue
            dest_file = (target_dir / "/".join(rel_parts)).resolve()
            if not str(dest_file).startswith(str(target_dir)):
                raise ValueError("检测到越界写入路径")
            dest_file.parent.mkdir(parents=True, exist_ok=True)
            dest_file.write_bytes(content)
            written_count += 1

        (target_dir / SOURCE_META_FILE).write_text(
            json.dumps(
                {
                    "source": "local_upload",
                    "folder_name": safe_folder,
                    "file_count": written_count,
                    "uploaded_at": time.time(),
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )

        comfy_manager.append_log(
            f"[本地节点上传] 已上传本地文件夹至 custom_nodes/{safe_folder} (共 {written_count} 个文件)",
            source="nodes",
        )

        if self._gdrive_sync_enabled:
            self._backup_node_folder_to_gdrive_zip(target_dir, safe_folder)
            self.sync_all_to_gdrive()
            comfy_manager.append_log(
                f"[本地节点上传] 已自动打包备份 {safe_folder}.zip 至 Google Drive",
                source="nodes",
            )

        if auto_install_deps:
            self._spawn_post_upload_deps(target_dir, safe_folder)

        return {
            "folder_name": safe_folder,
            "file_count": written_count,
            "backed_up": self._gdrive_sync_enabled,
        }

    def _spawn_post_upload_deps(self, target_dir: Path, base_name: str) -> None:
        has_deps = (target_dir / "requirements.txt").exists() or (target_dir / "install.py").exists()
        if not has_deps:
            comfy_manager.append_log(
                f"[本地节点上传] {base_name} 无额外 requirements.txt，重启 ComfyUI 即可直接使用！",
                source="nodes",
            )
            return

        with self._lock:
            self._busy_nodes[base_name] = "installing"

        def _worker() -> None:
            try:
                self._install_node_dependencies(target_dir)
                comfy_manager.append_log(
                    f"[本地节点上传] {base_name} 依赖安装完毕！请重启 ComfyUI 加载该自定义节点。",
                    source="nodes",
                )
            finally:
                with self._lock:
                    self._busy_nodes.pop(base_name, None)

        threading.Thread(target=_worker, daemon=True).start()

    # ---------- Git & Standard Management Operations ----------
    def _run_logged(self, cmd: List[str], cwd: Optional[Path] = None) -> int:
        comfy_manager.append_log(f"[插件管理] $ {' '.join(cmd)}", source="nodes", level="cmd")
        env = os.environ.copy()
        env["PYTHONUNBUFFERED"] = "1"
        proc = subprocess.Popen(
            cmd,
            cwd=str(cwd) if cwd else None,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
            env=env,
        )
        assert proc.stdout is not None
        for line in proc.stdout:
            comfy_manager.append_log(line, source="nodes")
        return proc.wait()

    def _install_node_dependencies(self, node_dir: Path) -> None:
        req_txt = node_dir / "requirements.txt"
        if req_txt.exists():
            comfy_manager.append_log(f"[插件管理] 正在安装 {node_dir.name} 的 requirements.txt 依赖...", source="nodes")
            self._run_logged([sys.executable, "-m", "pip", "install", "-q", "-r", str(req_txt)], cwd=node_dir)

        install_py = node_dir / "install.py"
        if install_py.exists():
            comfy_manager.append_log(f"[插件管理] 正在执行 {node_dir.name}/install.py 初始化脚本...", source="nodes")
            self._run_logged([sys.executable, str(install_py)], cwd=node_dir)

    def install_from_git(self, repo_url: str, folder_name: Optional[str] = None) -> Dict[str, Any]:
        clean_url = repo_url.strip()
        if not clean_url.startswith(("https://", "http://", "git@")):
            raise ValueError("请输入合法的 Git 仓库地址 (https://github.com/...)")

        derived_name = folder_name or clean_url.rstrip("/").split("/")[-1]
        if derived_name.endswith(".git"):
            derived_name = derived_name[:-4]
        derived_name = _sanitize_node_folder_name(derived_name)

        target_dir = self.nodes_root / derived_name
        disabled_dir = self.nodes_root / f"{derived_name}.disabled"
        if target_dir.exists() or disabled_dir.exists():
            raise RuntimeError(f"插件 {derived_name} 已存在，无需重复克隆")

        with self._lock:
            if derived_name in self._busy_nodes:
                raise RuntimeError(f"插件 {derived_name} 正在执行操作中")
            self._busy_nodes[derived_name] = "installing"

        def _worker() -> None:
            try:
                comfy_manager.append_log(f"[插件管理] 开始安装插件 {derived_name} ({clean_url})...", source="nodes")
                rc = self._run_logged(["git", "clone", "--depth", "1", clean_url, str(target_dir)])
                if rc != 0:
                    raise RuntimeError(f"git clone 失败 (code={rc})")
                self._install_node_dependencies(target_dir)
                if self._gdrive_sync_enabled:
                    self.sync_all_to_gdrive()
                comfy_manager.append_log(
                    f"[插件管理] 插件 {derived_name} 安装完成！若 ComfyUI 正在运行，请重启以加载新节点。",
                    source="nodes",
                )
            except Exception as exc:
                comfy_manager.append_log(f"[插件管理] 安装 {derived_name} 失败: {exc}", source="nodes", level="error")
            finally:
                with self._lock:
                    self._busy_nodes.pop(derived_name, None)

        threading.Thread(target=_worker, daemon=True).start()
        return {"folder_name": derived_name, "status": "installing"}

    def batch_install_presets(self, preset_ids: List[str]) -> Dict[str, Any]:
        preset_map = {p["id"]: p for p in self.load_presets()}
        queued: List[str] = []
        for pid in preset_ids:
            p = preset_map.get(pid)
            if not p:
                continue
            fname = p.get("folder_name") or p["id"]
            if (self.nodes_root / fname).exists() or (self.nodes_root / f"{fname}.disabled").exists():
                continue
            try:
                self.install_from_git(p["repo_url"], fname)
                queued.append(fname)
            except Exception:
                pass
        return {"queued": queued}

    def update_node(self, folder_name: str) -> Dict[str, Any]:
        node_dir = (self.nodes_root / Path(folder_name).name).resolve()
        if not node_dir.exists() or node_dir.parent != self.nodes_root.resolve():
            raise FileNotFoundError("插件目录不存在")

        base_name = folder_name[:-9] if folder_name.endswith(".disabled") else folder_name
        with self._lock:
            if base_name in self._busy_nodes:
                raise RuntimeError("该插件正在执行操作中")
            self._busy_nodes[base_name] = "updating"

        def _worker() -> None:
            try:
                if (node_dir / ".git").exists():
                    self._run_logged(["git", "-C", str(node_dir), "pull"])
                elif self._gdrive_sync_enabled:
                    self._backup_node_folder_to_gdrive_zip(node_dir, base_name)
                self._install_node_dependencies(node_dir)
                comfy_manager.append_log(f"[插件管理] 插件 {base_name} 更新及依赖校验完成！", source="nodes")
            except Exception as exc:
                comfy_manager.append_log(f"[插件管理] 更新 {base_name} 失败: {exc}", source="nodes", level="error")
            finally:
                with self._lock:
                    self._busy_nodes.pop(base_name, None)

        threading.Thread(target=_worker, daemon=True).start()
        return {"folder_name": folder_name, "status": "updating"}

    def repair_dependencies(self, folder_name: Optional[str] = None) -> Dict[str, Any]:
        """Repair Python dependencies for a single node or all enabled nodes."""
        targets: List[Path] = []
        if folder_name:
            node_dir = (self.nodes_root / Path(folder_name).name).resolve()
            if not node_dir.exists() or node_dir.parent != self.nodes_root.resolve():
                raise FileNotFoundError("插件目录不存在")
            targets.append(node_dir)
        else:
            for entry in sorted(self.nodes_root.iterdir()):
                if entry.is_dir() and not entry.name.startswith(".") and not entry.name.endswith(".disabled"):
                    if (entry / "requirements.txt").exists() or (entry / "install.py").exists():
                        targets.append(entry)

        def _worker() -> None:
            for t in targets:
                bname = t.name[:-9] if t.name.endswith(".disabled") else t.name
                with self._lock:
                    self._busy_nodes[bname] = "repairing"
                try:
                    self._install_node_dependencies(t)
                finally:
                    with self._lock:
                        self._busy_nodes.pop(bname, None)
            comfy_manager.append_log(f"[插件管理] 已完成 {len(targets)} 个插件的依赖修复检查。", source="nodes")

        threading.Thread(target=_worker, daemon=True).start()
        return {"count": len(targets), "status": "repairing"}

    def toggle_node(self, folder_name: str) -> Dict[str, Any]:
        safe_name = Path(folder_name).name
        current = (self.nodes_root / safe_name).resolve()
        if not current.exists() or current.parent != self.nodes_root.resolve():
            raise FileNotFoundError("插件目录不存在")

        if safe_name.endswith(".disabled"):
            new_name = safe_name[:-9]
            enabled = True
        else:
            new_name = f"{safe_name}.disabled"
            enabled = False

        dest = self.nodes_root / new_name
        current.rename(dest)
        if self._gdrive_sync_enabled:
            self.sync_all_to_gdrive()
        return {"folder_name": new_name, "enabled": enabled}

    def uninstall_node(self, folder_name: str) -> bool:
        safe_name = Path(folder_name).name
        target = (self.nodes_root / safe_name).resolve()
        if not target.exists() or target.parent != self.nodes_root.resolve():
            raise FileNotFoundError("插件目录不存在")
        base_name = safe_name[:-9] if safe_name.endswith(".disabled") else safe_name
        shutil.rmtree(target, onerror=_force_remove_readonly)

        # Remove backed-up ZIP from Google Drive if present so uninstalled nodes don't re-appear on next boot
        bdir = self._gdrive_backup_dir()
        if bdir and (bdir / f"{base_name}.zip").exists():
            try:
                (bdir / f"{base_name}.zip").unlink()
            except Exception:
                pass
        if self._gdrive_sync_enabled:
            self.sync_all_to_gdrive()

        comfy_manager.append_log(f"[插件管理] 已卸载插件 {safe_name}", source="nodes")
        return True


nodes_manager = CustomNodesManager()
