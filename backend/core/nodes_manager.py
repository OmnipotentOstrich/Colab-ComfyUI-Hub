import json
import os
import shutil
import stat
import subprocess
import sys
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional

from backend.core.comfy_manager import comfy_manager
from backend.core.config import COMFY_DIR, PRESETS_DIR

IGNORED_ENTRIES = {"__pycache__", "example_node.py.example", "websocket_image_save.py"}


def _force_remove_readonly(func: Any, path: str, _: Any) -> None:
    try:
        os.chmod(path, stat.S_IWRITE)
        func(path)
    except Exception:
        pass


class CustomNodesManager:
    """Manages ComfyUI Custom Nodes installation, batch recommendations, enable/disable, and pip dependency repair."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._busy_nodes: Dict[str, str] = {}  # folder_name -> current action

    @property
    def nodes_root(self) -> Path:
        root = COMFY_DIR / "custom_nodes"
        root.mkdir(parents=True, exist_ok=True)
        return root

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
                has_req = (entry / "requirements.txt").exists() or (entry / "install.py").exists()
                info = {
                    "folder_name": entry.name,
                    "base_name": base_name,
                    "enabled": enabled,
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

        return {
            "installed": installed,
            "presets": presets,
            "busy_nodes": dict(self._busy_nodes),
        }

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
        derived_name = Path(derived_name).name
        if not derived_name:
            raise ValueError("无法从 URL 推断插件目录名称")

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
        return {"folder_name": new_name, "enabled": enabled}

    def uninstall_node(self, folder_name: str) -> bool:
        safe_name = Path(folder_name).name
        target = (self.nodes_root / safe_name).resolve()
        if not target.exists() or target.parent != self.nodes_root.resolve():
            raise FileNotFoundError("插件目录不存在")
        shutil.rmtree(target, onerror=_force_remove_readonly)
        comfy_manager.append_log(f"[插件管理] 已卸载插件 {safe_name}", source="nodes")
        return True


nodes_manager = CustomNodesManager()
