"""
Auto-installed lightweight compatibility extension for ComfyUI (`custom_nodes/colab_hub_compat`).
Fixes three remote/Colab proxy & iframe issues without modifying ComfyUI core git files:
  1. Reverse proxies (Google Colab `*.prod.colab.dev`, SSH tunnels, Nginx) decode `%2F` -> `/` in
     `/api/userdata/workflows%2Fmy_flow.json`, causing ComfyUI's single-segment `/userdata/{file}`
     route to return 404 when clicking/saving workflows in the sidebar.
  2. Google Colab's `*.prod.colab.dev` proxy inside an `<iframe>` sends `Sec-Fetch-Site: cross-site`,
     triggering 403 in ComfyUI 0.49+'s `origin_only_middleware`.
  3. Cross-origin iframes throw `SecurityError` on `window.showOpenFilePicker()` / `showSaveFilePicker()`,
     making "Workflow -> Open / Export" silently do nothing unless falling back to `<input type="file">`.
"""

from pathlib import Path

COMPAT_NODE_FOLDER = "colab_hub_compat"

COMPAT_INIT_PY = '''"""Colab ComfyUI Hub — Remote Proxy & Iframe Workflow Compatibility Bridge."""

import json
import mimetypes
import os
import shutil
import tempfile
from urllib import parse
from aiohttp import web

try:
    from server import PromptServer
    import folder_paths
except Exception:
    PromptServer = None
    folder_paths = None


def _file_info(path: str, relative_to: str) -> dict:
    return {
        "path": os.path.relpath(path, relative_to).replace(os.sep, "/"),
        "size": os.path.getsize(path),
        "modified": int(os.path.getmtime(path) * 1000),
        "created": int(os.path.getctime(path) * 1000),
    }


def _install_server_patches() -> None:
    if PromptServer is None or getattr(PromptServer, "instance", None) is None:
        return
    srv = PromptServer.instance
    if getattr(srv, "_colab_hub_compat_installed", False):
        return
    srv._colab_hub_compat_installed = True

    # 1. Allow Google Colab authenticated kernel proxy (*.colab.dev / *.googleusercontent.com)
    #    to work inside Hub iframe without touching localhost/127.0.0.1 CSRF protection.
    @web.middleware
    async def colab_proxy_iframe_middleware(request: web.Request, handler):
        host_only = (request.headers.get("Host") or "").split(":", 1)[0].lower()
        if (
            host_only.endswith((".colab.dev", ".googleusercontent.com"))
            and request.headers.get("Sec-Fetch-Site") == "cross-site"
        ):
            new_headers = request.headers.copy()
            new_headers["Sec-Fetch-Site"] = "same-origin"
            request = request.clone(headers=new_headers)
        return await handler(request)

    if hasattr(srv, "app") and hasattr(srv.app, "middlewares"):
        srv.app.middlewares.insert(0, colab_proxy_iframe_middleware)

    # 2. Catch multi-segment /userdata/<dir>/<rest> (and /api/userdata/<dir>/<rest>)
    #    produced when reverse proxies decode `%2F` into `/`.
    um = getattr(srv, "user_manager", None)
    routes = getattr(srv, "routes", None)
    if um is None or routes is None:
        return

    def _resolve(request: web.Request, rel_file: str, check_exists: bool = False):
        if not rel_file:
            return web.Response(status=400)
        path = um.get_request_user_filepath(request, rel_file)
        if not path:
            return web.Response(status=403)
        if check_exists and not os.path.exists(path):
            return web.Response(status=404)
        return path

    @routes.get("/userdata/{dir_part}/{rest_part:.+}")
    async def get_userdata_multiseg(request: web.Request):
        combined = f"{request.match_info['dir_part']}/{request.match_info['rest_part']}"
        path = _resolve(request, combined, check_exists=True)
        if not isinstance(path, str):
            return path
        if not os.path.isfile(path):
            return web.Response(status=404)
        ctype = mimetypes.guess_type(path)[0] or "application/octet-stream"
        if folder_paths is not None and hasattr(folder_paths, "is_dangerous_content_type"):
            if folder_paths.is_dangerous_content_type(ctype):
                ctype = "application/octet-stream"
        return web.FileResponse(
            path,
            headers={
                "Content-Type": ctype,
                "X-Content-Type-Options": "nosniff",
                "Content-Disposition": "attachment",
            },
        )

    @routes.post("/userdata/{dir_part}/{rest_part:.+}")
    async def post_userdata_multiseg(request: web.Request):
        combined = f"{request.match_info['dir_part']}/{request.match_info['rest_part']}"
        overwrite = request.query.get("overwrite", "true") != "false"
        full_info = request.query.get("full_info", "false").lower() == "true"

        if "/move/" in combined:
            src_rel, dst_rel = combined.split("/move/", 1)
            source = _resolve(request, src_rel, check_exists=True)
            if not isinstance(source, str):
                return source
            dest = _resolve(request, dst_rel, check_exists=False)
            if not isinstance(dest, str):
                return dest
            if not overwrite and os.path.exists(dest):
                return web.Response(status=409, text="File already exists")
            shutil.move(source, dest)
            user_root = um.get_request_user_filepath(request, None)
            resp = _file_info(dest, user_root) if full_info else os.path.relpath(dest, user_root).replace(os.sep, "/")
            return web.json_response(resp)

        path = _resolve(request, combined, check_exists=False)
        if not isinstance(path, str):
            return path
        if not overwrite and os.path.exists(path):
            return web.Response(status=409, text="File already exists")

        body = await request.read()
        dir_name = os.path.dirname(path)
        os.makedirs(dir_name, exist_ok=True)
        fd, tmp_path = tempfile.mkstemp(dir=dir_name)
        try:
            with os.fdopen(fd, "wb") as f:
                f.write(body)
            os.replace(tmp_path, path)
        except Exception:
            if os.path.exists(tmp_path):
                os.unlink(tmp_path)
            raise

        user_root = um.get_request_user_filepath(request, None)
        resp = _file_info(path, user_root) if full_info else os.path.relpath(path, user_root).replace(os.sep, "/")
        return web.json_response(resp)

    @routes.delete("/userdata/{dir_part}/{rest_part:.+}")
    async def delete_userdata_multiseg(request: web.Request):
        combined = f"{request.match_info['dir_part']}/{request.match_info['rest_part']}"
        path = _resolve(request, combined, check_exists=True)
        if not isinstance(path, str):
            return path
        if os.path.isfile(path):
            os.remove(path)
        return web.Response(status=204)


try:
    _install_server_patches()
except Exception:
    pass

WEB_DIRECTORY = "./js"
NODE_CLASS_MAPPINGS = {}
NODE_DISPLAY_NAME_MAPPINGS = {}
__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS", "WEB_DIRECTORY"]
'''

COMPAT_IFRAME_JS = '''// Fallback from File System Access API to <input type="file"> / <a download> when running inside a cross-origin iframe
(function () {
  if (window.self !== window.top) {
    for (const fn of ['showOpenFilePicker', 'showSaveFilePicker', 'showDirectoryPicker']) {
      if (fn in window) {
        try {
          Object.defineProperty(window, fn, {
            value: undefined,
            writable: true,
            configurable: true,
          });
        } catch (_) {}
      }
    }
  }
})();
'''


def ensure_comfy_compat_node(comfy_dir: Path) -> None:
    """Write or update the built-in `colab_hub_compat` extension when ComfyUI is installed."""
    if not (comfy_dir / "main.py").exists():
        return
    node_dir = comfy_dir / "custom_nodes" / COMPAT_NODE_FOLDER
    js_dir = node_dir / "js"
    try:
        js_dir.mkdir(parents=True, exist_ok=True)
        init_file = node_dir / "__init__.py"
        if not init_file.exists() or init_file.read_text(encoding="utf-8", errors="ignore") != COMPAT_INIT_PY:
            init_file.write_text(COMPAT_INIT_PY, encoding="utf-8")
        js_file = js_dir / "colab_iframe_fix.js"
        if not js_file.exists() or js_file.read_text(encoding="utf-8", errors="ignore") != COMPAT_IFRAME_JS:
            js_file.write_text(COMPAT_IFRAME_JS, encoding="utf-8")
    except OSError:
        pass
