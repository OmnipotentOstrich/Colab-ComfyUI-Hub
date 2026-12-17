"""PIN-protected loopback gateway for the dedicated public ComfyUI hostname."""

import asyncio
import urllib.parse
from contextlib import asynccontextmanager

from aiohttp import ClientError, ClientSession, ClientTimeout, DummyCookieJar, WSMsgType, web
from fastapi import HTTPException
from yarl import URL

from backend.core.auth import TOKEN_TTL_SECONDS, auth_manager
from backend.core.config import COMFY_PORT

COOKIE = "__Host-comfy_session"
LOGIN = "/__hub_login"
FORM = """<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>解锁 ComfyUI 画布</title>
<style>body{color:#eef2ff;background:#101421;font:16px system-ui;margin:12vh auto;
max-width:23rem;padding:1rem}form{display:grid;gap:1rem}input,button{font:inherit;
padding:.8rem;border:0;border-radius:.5rem}button{background:#6366f1;color:white}
small{color:#b4bed8;line-height:1.6}</style>
<h2>解锁 ComfyUI 画布</h2><p>{message}</p>
<form action="/__hub_login" method="post">
<input type="password" name="pin" placeholder="管理台访问口令 (PIN)" required autofocus>
<button>进入画布</button><small>画布使用独立会话。如果浏览器拦截了嵌入式 Cookie，请在新标签页打开。</small>
</form></html>"""

# Do not expose either side's session cookies, basic credentials or CORS policy.
EXCLUDED = {
    "host",
    "connection",
    "keep-alive",
    "upgrade",
    "transfer-encoding",
    "te",
    "trailer",
    "content-length",
    "cookie",
    "set-cookie",
    "authorization",
    "proxy-authenticate",
    "proxy-authorization",
    "origin",
    "referer",
    "forwarded",
    "x-hub-token",
}


def _headers(headers):
    return {
        key: value
        for key, value in headers.items()
        if key.lower() not in EXCLUDED
        and not key.lower().startswith(("sec-websocket-", "sec-fetch-", "access-control-", "x-forwarded-"))
    }


def _normalize_comfy_raw_path(raw_path: str) -> str:
    """Re-encode inner slashes in /api/userdata/<file> when an edge proxy decoded %2F into /."""
    for prefix in ("/api/userdata/", "/userdata/"):
        if raw_path.startswith(prefix):
            tail = raw_path[len(prefix) :]
            if "/" in tail:
                if "/move/" in tail:
                    src_part, dst_part = tail.split("/move/", 1)
                    enc_src = urllib.parse.quote(urllib.parse.unquote(src_part), safe="")
                    enc_dst = urllib.parse.quote(urllib.parse.unquote(dst_part), safe="")
                    return f"{prefix}{enc_src}/move/{enc_dst}"
                enc_tail = urllib.parse.quote(urllib.parse.unquote(tail), safe="")
                return f"{prefix}{enc_tail}"
    return raw_path


def _login_form(message: str, status: int = 401) -> web.Response:
    return web.Response(
        text=FORM.replace("{message}", message),
        status=status,
        content_type="text/html",
        headers={
            "Cache-Control": "no-store",
            "Content-Security-Policy": "default-src 'none'; style-src 'unsafe-inline'; form-action 'self'; base-uri 'none'",
        },
    )


async def _login(request: web.Request) -> web.Response:
    if request.content_type != "application/x-www-form-urlencoded":
        raise web.HTTPUnsupportedMediaType()
    form = await request.post()
    try:
        token = auth_manager.login(form.get("pin", ""), scope="comfy")
    except HTTPException as exc:
        return _login_form(exc.detail, exc.status_code)
    response = web.Response(status=303, headers={"Location": "/"})
    response.headers["Cache-Control"] = "no-store"
    # Partitioned allows an embedded canvas without sharing the Hub's own session.
    response.headers["Set-Cookie"] = (
        f"{COOKIE}={token}; Path=/; Max-Age={TOKEN_TTL_SECONDS}; Secure; HttpOnly; SameSite=None; Partitioned"
    )
    return response


async def _relay(source, destination, token: str) -> None:
    async for msg in source:
        if not auth_manager.verify_token(token, scope="comfy"):
            break
        if msg.type == WSMsgType.TEXT:
            await destination.send_str(msg.data)
        elif msg.type == WSMsgType.BINARY:
            await destination.send_bytes(msg.data)
        else:
            break


async def _proxy(request: web.Request, client: ClientSession, port: int) -> web.StreamResponse:
    if not auth_manager.auth_enabled:
        raise web.HTTPForbidden(text="画布公网访问已关闭")
    origin = request.headers.get("Origin")
    if origin and origin != f"https://{request.host}":
        raise web.HTTPForbidden()
    if request.method not in {"GET", "HEAD"} and not origin:
        raise web.HTTPForbidden()
    if request.path == LOGIN and request.method == "POST":
        return await _login(request)

    token = request.cookies.get(COOKIE, "")
    websocket = request.headers.get("Upgrade", "").lower() == "websocket"
    if not auth_manager.verify_token(token, scope="comfy"):
        if (
            not websocket
            and request.method == "GET"
            and (request.path == "/" or "text/html" in request.headers.get("Accept", ""))
        ):
            return _login_form("请输入 Colab 管理台的访问口令。")
        raise web.HTTPUnauthorized()

    # Build only a path/query against a fixed loopback authority.
    norm_raw_path = _normalize_comfy_raw_path(request.rel_url.raw_path)
    target = URL.build(
        scheme="http",
        host="127.0.0.1",
        port=port,
        encoded=True,
        path=norm_raw_path,
        query_string=request.rel_url.raw_query_string,
    )
    headers = _headers(request.headers)
    try:
        if websocket:
            async with client.ws_connect(target, headers=headers, max_msg_size=0, heartbeat=25.0) as upstream:
                downstream = web.WebSocketResponse(max_msg_size=0, heartbeat=25.0)
                await downstream.prepare(request)
                pumps = [
                    asyncio.create_task(_relay(a, b, token))
                    for a, b in ((upstream, downstream), (downstream, upstream))
                ]
                try:
                    await asyncio.wait(pumps, return_when=asyncio.FIRST_COMPLETED)
                finally:
                    for task in pumps:
                        task.cancel()
                    await asyncio.gather(*pumps, return_exceptions=True)
                    await downstream.close()
                return downstream

        body = request.content if request.can_read_body else None
        async with client.request(
            request.method, target, headers=headers, data=body, allow_redirects=False
        ) as result:
            response = web.StreamResponse(status=result.status, headers=_headers(result.headers))
            is_static_bundle = (
                request.method in ("GET", "HEAD")
                and result.status == 200
                and (
                    norm_raw_path.startswith(("/assets/", "/extensions/", "/scripts/", "/lib/"))
                    or norm_raw_path.lower().endswith((".js", ".mjs", ".css", ".woff2", ".woff", ".ttf", ".svg"))
                )
            )
            response.headers["Cache-Control"] = (
                "private, max-age=3600" if is_static_bundle else "private, no-store"
            )
            if result.content_length is not None:
                response.content_length = result.content_length
            await response.prepare(request)
            async for chunk in result.content.iter_chunked(256 * 1024):
                await response.write(chunk)
            return response
    except (ClientError, asyncio.TimeoutError) as exc:
        raise web.HTTPBadGateway(text="ComfyUI 尚未就绪，请稍后刷新") from exc


@asynccontextmanager
async def comfy_gateway(upstream_port: int = COMFY_PORT):
    timeout = ClientTimeout(total=None, sock_connect=5)
    async with ClientSession(timeout=timeout, cookie_jar=DummyCookieJar(), auto_decompress=False) as client:

        async def handler(request: web.Request) -> web.StreamResponse:
            return await _proxy(request, client, upstream_port)

        app = web.Application(client_max_size=4096, handler_args={"auto_decompress": False})
        app.router.add_route("*", "/{path:.*}", handler)
        runner = web.AppRunner(app, access_log=None, shutdown_timeout=2, handle_signals=False)
        await runner.setup()
        try:
            await web.TCPSite(runner, "127.0.0.1", 0).start()
            yield runner.addresses[0][1]
        finally:
            await runner.cleanup()
