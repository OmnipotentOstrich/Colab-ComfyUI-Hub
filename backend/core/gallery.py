import io
import json
import os
import tempfile
import urllib.parse
import zipfile
from pathlib import Path
from typing import Any, Dict, List, Optional

from PIL import Image

from backend.core.storage import storage_manager

IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".gif"}
VIDEO_EXTS = {".mp4", ".webm", ".mov"}
ALL_MEDIA_EXTS = IMAGE_EXTS | VIDEO_EXTS


class GalleryManager:
    """Scans ComfyUI outputs (local or Google Drive), extracts embedded PNG workflows/prompts, and builds ZIP bundles."""

    def _resolve_safe_path(self, rel_path: str) -> Path:
        root = storage_manager.get_output_dir().resolve()
        candidate = (root / rel_path.lstrip("/\\")).resolve()
        if not str(candidate).startswith(str(root)):
            raise ValueError("非法的媒体文件相对路径")
        return candidate

    def list_items(
        self,
        media_type: str = "all",
        page: int = 1,
        page_size: int = 48,
    ) -> Dict[str, Any]:
        root = storage_manager.get_output_dir().resolve()
        root.mkdir(parents=True, exist_ok=True)

        records: List[Dict[str, Any]] = []
        for fpath in root.rglob("*"):
            if not fpath.is_file():
                continue
            ext = fpath.suffix.lower()
            if ext not in ALL_MEDIA_EXTS:
                continue
            kind = "video" if ext in VIDEO_EXTS else "image"
            if media_type in ("image", "video") and kind != media_type:
                continue
            try:
                st = fpath.stat()
                rel = str(fpath.relative_to(root)).replace("\\", "/")
                records.append(
                    {
                        "rel_path": rel,
                        "filename": fpath.name,
                        "kind": kind,
                        "ext": ext.lstrip("."),
                        "size_kb": round(st.st_size / 1024.0, 1),
                        "size_mb": round(st.st_size / (1024.0 ** 2), 2),
                        "created_at": st.st_mtime,
                        "url": f"/api/gallery/file?path={urllib.parse.quote(rel)}",
                    }
                )
            except OSError:
                pass

        records.sort(key=lambda x: x["created_at"], reverse=True)
        total = len(records)
        start = max(0, (page - 1) * page_size)
        end = start + page_size
        return {
            "output_dir": str(root),
            "total": total,
            "page": page,
            "page_size": page_size,
            "items": records[start:end],
        }

    def get_file_path(self, rel_path: str) -> Path:
        target = self._resolve_safe_path(rel_path)
        if not target.exists() or not target.is_file():
            raise FileNotFoundError("请求的图库文件不存在")
        return target

    def extract_metadata(self, rel_path: str) -> Dict[str, Any]:
        target = self.get_file_path(rel_path)
        result: Dict[str, Any] = {
            "rel_path": rel_path,
            "filename": target.name,
            "width": None,
            "height": None,
            "prompt": None,
            "workflow": None,
            "summary": {},
        }
        if target.suffix.lower() not in IMAGE_EXTS:
            return result

        try:
            with Image.open(target) as img:
                result["width"], result["height"] = img.size
                info = img.info or {}
                if "prompt" in info:
                    try:
                        prompt_obj = json.loads(info["prompt"])
                        result["prompt"] = prompt_obj
                        result["summary"] = self._summarize_prompt_json(prompt_obj)
                    except Exception:
                        result["prompt"] = info["prompt"]
                if "workflow" in info:
                    try:
                        result["workflow"] = json.loads(info["workflow"])
                    except Exception:
                        pass
        except Exception:
            pass
        return result

    @staticmethod
    def _summarize_prompt_json(prompt_obj: Dict[str, Any]) -> Dict[str, Any]:
        summary: Dict[str, Any] = {"models": [], "prompts": [], "samplers": []}
        if not isinstance(prompt_obj, dict):
            return summary
        for _, node in prompt_obj.items():
            if not isinstance(node, dict):
                continue
            ctype = node.get("class_type", "")
            inputs = node.get("inputs", {})
            if not isinstance(inputs, dict):
                continue
            for mk in ("ckpt_name", "unet_name", "lora_name"):
                if mk in inputs and isinstance(inputs[mk], str):
                    summary["models"].append(inputs[mk])
            if ctype.startswith("CLIPTextEncode") and isinstance(inputs.get("text"), str) and inputs["text"].strip():
                summary["prompts"].append(inputs["text"].strip())
            if "seed" in inputs or "steps" in inputs:
                summary["samplers"].append(
                    {
                        "seed": inputs.get("seed") or inputs.get("noise_seed"),
                        "steps": inputs.get("steps"),
                        "cfg": inputs.get("cfg"),
                        "sampler": inputs.get("sampler_name"),
                        "scheduler": inputs.get("scheduler"),
                    }
                )
        return summary

    def delete_files(self, rel_paths: List[str]) -> int:
        deleted = 0
        for rp in rel_paths:
            try:
                target = self._resolve_safe_path(rp)
                if target.exists() and target.is_file():
                    target.unlink()
                    deleted += 1
            except Exception:
                pass
        return deleted

    def build_zip_tempfile(self, rel_paths: Optional[List[str]] = None) -> Path:
        """Write ZIP archive directly to a temporary disk file instead of buffering gigabytes in RAM."""
        root = storage_manager.get_output_dir().resolve()
        files_to_pack: List[Path] = []
        if rel_paths:
            for rp in rel_paths:
                try:
                    fp = self._resolve_safe_path(rp)
                    if fp.exists() and fp.is_file():
                        files_to_pack.append(fp)
                except Exception:
                    pass
        else:
            for fp in sorted(root.rglob("*")):
                if fp.is_file() and fp.suffix.lower() in ALL_MEDIA_EXTS:
                    files_to_pack.append(fp)

        fd, tmp_name = tempfile.mkstemp(prefix="comfy_outputs_", suffix=".zip")
        os.close(fd)
        tmp_path = Path(tmp_name)
        try:
            with zipfile.ZipFile(tmp_path, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
                for fp in files_to_pack:
                    arcname = str(fp.relative_to(root)).replace("\\", "/")
                    zf.write(fp, arcname=arcname)
            return tmp_path
        except Exception:
            tmp_path.unlink(missing_ok=True)
            raise

    def build_zip_bytes(self, rel_paths: Optional[List[str]] = None) -> io.BytesIO:
        tmp_path = self.build_zip_tempfile(rel_paths)
        try:
            return io.BytesIO(tmp_path.read_bytes())
        finally:
            tmp_path.unlink(missing_ok=True)


gallery_manager = GalleryManager()
