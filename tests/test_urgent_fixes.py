"""Regression tests use temporary model data and local-only network endpoints."""

import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import httpx
from aiohttp import ClientSession, DummyCookieJar, WSServerHandshakeError, web
from aiohttp.test_utils import TestServer
from fastapi.testclient import TestClient

# Configuration singletons read their workspace when first imported.
with (
    tempfile.TemporaryDirectory() as sandbox,
    patch.dict(
        os.environ,
        {
            "HUB_WORKSPACE_DIR": sandbox,
            "HUB_COMFY_DIR": str(Path(sandbox) / "comfy"),
            "HUB_GDRIVE_MOUNT": str(Path(sandbox) / "drive"),
            "HUB_ACCESS_PIN": "123456",
        },
    ),
):
    from backend.core import qwen_manager as qwen
    from backend.core.auth import auth_manager
    from backend.core.comfy_gateway import COOKIE, LOGIN, comfy_gateway
    from backend.core.config import settings_manager
    from backend.core.download_auth import download_headers
    from backend.core.downloader import DownloadTask, ModelDownloadManager
    from backend.core.storage import HybridStorageManager
    from backend.core.tunnel import DualTunnelManager
    from backend import main


class TempCase(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)


class WorkflowTests(TempCase):
    def setUp(self):
        super().setUp()
        self.local = self.root / "workflows"
        self.drive = self.root / "drive"
        (self.local / "nested").mkdir(parents=True)
        self.drive.mkdir()
        (self.local / "nested" / "sub.json").write_bytes(b"nested")
        (self.local / "same.json").write_bytes(b"local")
        (self.drive / "same.json").write_bytes(b"cloud")
        self.manager = HybridStorageManager()

    def test_merge_keeps_conflicts_and_is_repeatable(self):
        with patch("backend.core.storage.os.symlink", side_effect=OSError("no link")):
            for _ in range(2):
                with self.assertRaises(OSError):
                    self.manager._sync_workflows_link(self.local, self.drive)
                self.assertEqual((self.local / "same.json").read_bytes(), b"local")
        self.assertEqual((self.drive / "nested" / "sub.json").read_bytes(), b"nested")
        self.assertEqual((self.drive / "same.json").read_bytes(), b"cloud")
        self.assertEqual([p.read_bytes() for p in self.drive.glob("*.local-*.json")], [b"local"])

    def test_copy_failure_leaves_source(self):
        with patch("backend.core.storage.shutil.copyfileobj", side_effect=OSError("disk full")):
            with self.assertRaises(OSError):
                self.manager._sync_workflows_link(self.local, self.drive)
        self.assertEqual((self.local / "nested" / "sub.json").read_bytes(), b"nested")
        self.assertEqual((self.drive / "same.json").read_bytes(), b"cloud")
        self.assertEqual(list(self.drive.rglob("*.json")), [self.drive / "same.json"])

    def test_failed_verification_does_not_switch_directories(self):
        with patch("backend.core.storage.filecmp.cmp", return_value=False):
            with self.assertRaises(OSError):
                self.manager._sync_workflows_link(self.local, self.drive)
        self.assertEqual((self.local / "same.json").read_bytes(), b"local")
        self.assertEqual((self.drive / "same.json").read_bytes(), b"cloud")

    def test_success_keeps_local_backup(self):
        with patch("backend.core.storage.os.symlink") as link:
            self.manager._sync_workflows_link(self.local, self.drive)
            link.assert_called_once_with(str(self.drive), str(self.local), target_is_directory=True)
        (backup,) = self.root.glob(".workflows-backup-*")
        self.assertEqual((backup / "same.json").read_bytes(), b"local")


class BundleTests(TempCase):
    def setUp(self):
        super().setUp()
        self.manager = qwen.QwenDeploymentManager()
        self.manager.get_qwen_root_dir = lambda: self.root
        self.manager._all_qwen_roots = lambda: [self.root]
        self.manager.find_llama_server_binary = lambda: "mock"
        self.bundles = self.manager.get_gguf_bundles_dir()
        self.external = self.root / "external.gguf"
        self.external.write_bytes(b"external")

    def test_chinese_aliases_and_external_sources(self):
        inline = SimpleNamespace(Thread=lambda target, **kw: SimpleNamespace(start=target))
        with patch.object(qwen, "threading", inline):
            for alias in ["测试模型", "模型二"]:
                result = self.manager.deploy_modular_gguf([str(self.external)], alias=alias)
                self.assertEqual(result["status"], "completed", result["detail"])
            for bad in ["..", ".", "!!!"]:
                with self.assertRaises(ValueError):
                    self.manager.deploy_modular_gguf([str(self.external)], alias=bad)
        records = self.manager._load_registered_llamacpp_models()
        self.assertEqual({x["name"] for x in records}, {"gguf:测试模型", "gguf:模型二"})
        self.assertEqual(len(set(x["bundle_dir"] for x in records)), 2)
        self.assertTrue(all(Path(x["bundle_dir"]).parent == self.bundles for x in records))
        self.assertTrue(self.manager.delete_model("gguf:测试模型"))
        self.assertEqual(self.external.read_bytes(), b"external")
        self.assertEqual(len(list(self.bundles.iterdir())), 1)
        self.assertEqual(self.manager._read_bundles(self.root)[0]["name"], "gguf:模型二")

    def test_unsafe_legacy_records_are_not_modified(self):
        for name, folder in [
            ("gguf:", self.bundles),
            ("gguf:.", self.bundles),
            ("gguf:other", self.root / "gguf_bundles_extra" / "other"),
            ("gguf:other", self.bundles / "nested" / "other"),
        ]:
            folder.mkdir(parents=True, exist_ok=True)
            shard = folder / "part.gguf"
            shard.write_bytes(b"shard")
            items = [{"name": name, "bundle_dir": str(folder), "entry_shard_path": str(shard)}]
            self.manager._save_bundles(self.root, items)
            with self.assertRaises(ValueError):
                self.manager.delete_model(name)
            self.assertEqual(self.manager._read_bundles(self.root), items)
            self.assertEqual(shard.read_bytes(), b"shard")

    def test_discovery_does_not_grant_ownership(self):
        folder = self.bundles / "manual"
        folder.mkdir()
        shard = folder / "main.gguf"
        shard.write_bytes(b"user-managed")
        with self.assertRaises(ValueError):
            self.manager.delete_model("gguf:manual")
        self.assertEqual(shard.read_bytes(), b"user-managed")

    def test_shared_reference_and_unknown_file_block_deletion(self):
        folder = self.bundles / "demo"
        folder.mkdir()
        shard = folder / "part.gguf"
        shard.write_bytes(b"data")
        item = {"name": "gguf:demo", "bundle_dir": str(folder), "entry_shard_path": str(shard)}
        other = dict(item, name="gguf:other", bundle_dir=str(self.bundles / "other"))
        self.manager._save_bundles(self.root, [item, other])
        with self.assertRaises(ValueError):
            self.manager.delete_model(item["name"])
        self.manager._save_bundles(self.root, [item])
        unknown = folder / "note.txt"
        unknown.touch()
        with self.assertRaises(ValueError):
            self.manager.delete_model(item["name"])
        self.assertTrue(shard.is_file())
        unknown.unlink()
        self.assertTrue(self.manager.delete_model(item["name"]))
        self.assertFalse(folder.exists())

    def test_directory_link_refused_before_any_file_operation(self):
        folder = self.bundles / "demo"
        with patch.object(Path, "is_symlink", lambda p: p == folder):
            with self.assertRaises(ValueError):
                self.manager._check_bundle(self.root, folder, "gguf:demo")


class DownloadTests(TempCase):
    def setUp(self):
        super().setUp()
        fake = patch.object(settings_manager, "get_all", return_value={"hf_token": "test-token"})
        fake.start()
        self.addCleanup(fake.stop)
        self.url = "https://huggingface.co/user/model/resolve/main/m.gguf"

    def test_credentials_only_for_provider(self):
        for url in [
            "https://hf-mirror.com/file",
            "http://huggingface.co/file",
            "https://example.invalid/huggingface.co/",
            "https://huggingface.co.example.invalid/",
            "https://huggingface.co:8443/file",
            "https://huggingface.co@example.invalid/file",
        ]:
            self.assertNotIn("Authorization", download_headers(url))
            self.assertNotIn(
                "Authorization", ModelDownloadManager()._prepare_authenticated_download(url, "m.gguf")[1]
            )
        self.assertEqual(download_headers(self.url)["Authorization"], "Bearer test-token")

    def test_cross_origin_redirect_and_aria2(self):
        calls = []

        def handler(request):
            calls.append(request.headers.get("authorization"))
            if len(calls) == 1:
                return httpx.Response(302, headers={"Location": "https://cdn.example.invalid/m.gguf"})
            return httpx.Response(200, content=b"weights")

        client = httpx.Client(transport=httpx.MockTransport(handler), follow_redirects=True)
        with patch.object(httpx, "Client", return_value=client), patch("subprocess.Popen") as popen:
            qwen.QwenDeploymentManager()._fetch_single_file(self.url, self.root / "m.gguf", "aria2c")
            popen.assert_not_called()
        self.assertEqual(calls, ["Bearer test-token", None])
        self.assertEqual((self.root / "m.gguf").read_bytes(), b"weights")

    def test_range_error_keeps_old_file(self):
        model = self.root / "m.gguf"
        part = self.root / "m.gguf.part"
        model.write_bytes(b"good")
        part.write_bytes(b"partial")
        manager = ModelDownloadManager()
        task = DownloadTask(self.url, "LLM")
        client = httpx.Client(transport=httpx.MockTransport(lambda req: httpx.Response(416)))
        with patch.object(httpx, "Client", return_value=client), self.assertRaises(RuntimeError):
            manager._download_with_httpx(task, self.url, download_headers(self.url), model)
        self.assertEqual(model.read_bytes(), b"good")
        self.assertEqual(part.read_bytes(), b"partial")

    def test_authenticated_model_hub_resume(self):
        part = self.root / "m.gguf.part"
        part.write_bytes(b"start")
        task = DownloadTask(self.url, "LLM")

        def handler(request):
            self.assertEqual(request.headers["Authorization"], "Bearer test-token")
            self.assertEqual(request.headers["Range"], "bytes=5-")
            return httpx.Response(206, headers={"Content-Range": "bytes 5-7/8"}, content=b"end")

        client = httpx.Client(transport=httpx.MockTransport(handler), follow_redirects=True)
        with (
            patch.object(httpx, "Client", return_value=client),
            patch("shutil.which", return_value="aria2c"),
            patch.object(HybridStorageManager, "get_model_target_dir", return_value=self.root),
            patch("subprocess.Popen") as popen,
        ):
            ModelDownloadManager()._execute_task(task)
            popen.assert_not_called()
        self.assertEqual(task.status, "completed", task.error)
        self.assertEqual((self.root / "m.gguf").read_bytes(), b"startend")


class HubTests(unittest.TestCase):
    def test_old_tunnel_setting_does_not_expose_comfy_and_pin_disable_stops_it(self):
        self.addCleanup(auth_manager.set_pin, auth_manager.current_pin)
        auth_manager.set_pin("123456")
        tunnel = main.tunnel_manager.tunnels["comfy"]
        with (
            patch.object(main.storage_manager, "ensure_directories"),
            patch.object(main.storage_manager, "write_extra_model_paths_yaml"),
            patch.object(main, "start_isolated_openai_gateway_server"),
            patch.object(main, "stop_isolated_openai_gateway_server"),
            patch.object(main.qwen_manager, "stop_all_services"),
            patch.object(main.tunnel_manager, "_persist_status"),
            patch.object(main.tunnel_manager, "start_tunnel") as start,
            patch.object(main.tunnel_manager, "stop_tunnel") as stop,
            patch.object(settings_manager, "get_all", return_value={"auto_start_tunnel": True}),
            patch.object(settings_manager, "update") as update,
            TestClient(main.app) as client,
        ):
            self.assertGreater(tunnel.local_port, 0)
            start.assert_called_once_with("hub")
            res = client.post("/api/auth/login", json={"pin": "123456"})
            self.assertEqual(res.status_code, 200)
            self.assertEqual(client.get("/api/settings").status_code, 200)
            auth = client.post("/api/auth/pin", json={"new_pin": ""})
            self.assertFalse(auth.json()["auth_enabled"])
            stop.assert_called_once_with("comfy")
            update.assert_called_once_with({"auto_start_comfy_tunnel": False})
        self.assertEqual(tunnel.local_port, 0)


class GatewayTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.addCleanup(auth_manager.set_pin, auth_manager.current_pin)
        auth_manager.set_pin("123456")
        self.calls = []

        async def handle(request):
            self.calls.append(request)
            if request.path == "/ws":
                ws = web.WebSocketResponse()
                await ws.prepare(request)
                async for msg in ws:
                    await ws.send_bytes(msg.data)
                return ws
            return web.Response(body=await request.read() or b"canvas")

        upstream = web.Application()
        upstream.router.add_route("*", "/{path:.*}", handle)
        server = await self.enterAsyncContext(TestServer(upstream))
        self.port = await self.enterAsyncContext(comfy_gateway(server.port))
        self.base = f"http://127.0.0.1:{self.port}"
        self.client = await self.enterAsyncContext(ClientSession(cookie_jar=DummyCookieJar()))
        self.headers = {"Origin": f"https://127.0.0.1:{self.port}"}

    async def login(self):
        response = await self.client.post(
            self.base + LOGIN, headers=self.headers, data={"pin": "123456"}, allow_redirects=False
        )
        self.assertEqual(response.status, 303)
        cookie = response.headers["Set-Cookie"]
        self.assertIn("HttpOnly", cookie)
        self.assertIn("Secure", cookie)
        self.headers["Cookie"] = cookie.split(";")[0]
        self.assertFalse(auth_manager.verify_token(self.headers["Cookie"].split("=", 1)[1]))

    async def test_public_http_and_websocket_require_separate_session(self):
        for path in ["/", "/api/system_stats", "/assets/index.js", "/ws"]:
            res = await self.client.get(self.base + path)
            self.assertEqual(res.status, 401)
        with self.assertRaisesRegex(WSServerHandshakeError, "401"):
            await self.client.ws_connect(self.base + "/ws")
        res = await self.client.post(self.base + LOGIN, headers=self.headers, data={"pin": "wrong"})
        self.assertEqual(res.status, 401)
        res = await self.client.get(self.base, headers={"Cookie": f"{COOKIE}={auth_manager.issue_token()}"})
        self.assertEqual(res.status, 401)
        self.assertEqual(self.calls, [])
        await self.login()
        res = await self.client.post(
            self.base + "/api/upload?q=demo",
            headers={**self.headers, "Sec-Fetch-Site": "cross-site"},
            data=b"x" * 8192,
        )
        self.assertEqual(await res.read(), b"x" * 8192)
        self.assertEqual(self.calls[-1].query_string, "q=demo")
        self.assertNotIn("Cookie", self.calls[-1].headers)
        self.assertNotIn("Sec-Fetch-Site", self.calls[-1].headers)

        # Proxy-decoded workflow path (/api/userdata/workflows/sub/demo.json) must re-encode %2F upstream
        wf_res = await self.client.get(
            self.base + "/api/userdata/workflows/sub/demo.json", headers=self.headers
        )
        self.assertEqual(wf_res.status, 200)
        self.assertEqual(self.calls[-1].raw_path, "/api/userdata/workflows%2Fsub%2Fdemo.json")

        import ast
        from backend.core.comfy_compat_node import COMPAT_INIT_PY
        ast.parse(COMPAT_INIT_PY)
        async with self.client.ws_connect(self.base + "/ws", headers=self.headers) as ws:
            await ws.send_bytes(b"preview")
            self.assertEqual(await ws.receive_bytes(timeout=3), b"preview")
        auth_manager.set_pin("new-pin")
        res = await self.client.get(self.base, headers=self.headers)
        self.assertEqual(res.status, 401)

    async def test_tunnel_refuses_raw_or_disabled_access(self):
        manager = DualTunnelManager()
        with self.assertRaises(ValueError):
            manager.start_tunnel("comfy")
        from backend.core.config import COMFY_PORT

        manager.tunnels["comfy"].local_port = COMFY_PORT
        with self.assertRaises(ValueError):
            manager.start_tunnel("comfy")
        manager.tunnels["comfy"].local_port = self.port
        with (
            patch.object(manager, "find_or_install_cloudflared", return_value="fake"),
            patch.object(manager, "_spawn_cloudflare") as spawn,
            patch.object(manager, "_persist_status"),
        ):
            manager.start_tunnel("comfy")
            self.assertEqual(spawn.call_args.args[0].local_port, self.port)
        await self.login()
        res = await self.client.post(
            self.base + "/prompt", headers={**self.headers, "Origin": "https://other.invalid"}
        )
        self.assertEqual(res.status, 403)
        auth_manager.set_pin("")
        with self.assertRaises(ValueError):
            manager.start_tunnel("comfy")
        res = await self.client.get(self.base, headers=self.headers)
        self.assertEqual(res.status, 403)
        self.assertEqual(self.calls, [])

    async def test_gradio_tunnel_provider_and_notebook_syntax(self):
        import ast
        import json as _json
        from backend.core.config import PROJECT_ROOT
        from backend.core.tunnel import PUBLIC_TUNNEL_URL_REGEX

        m = PUBLIC_TUNNEL_URL_REGEX.search("start proxy success: https://9f8e7d6c5b4a3210.gradio.live")
        self.assertIsNotNone(m)
        self.assertEqual(m.group(0), "https://9f8e7d6c5b4a3210.gradio.live")

        manager = DualTunnelManager()
        with (
            patch.object(manager, "_persist_status"),
            patch.object(manager, "find_or_install_frpc", return_value=None),
        ):
            info = manager.start_tunnel("hub", provider="gradio")
            self.assertEqual(info["provider"], "gradio")
            self.assertIn(info["status"], ("starting", "error"))
            manager.stop_tunnel("hub")

        nb = _json.loads((PROJECT_ROOT / "Colab_ComfyUI_Hub.ipynb").read_text(encoding="utf-8"))
        for cell in nb["cells"]:
            if cell.get("cell_type") == "code":
                ast.parse("".join(cell["source"]))
