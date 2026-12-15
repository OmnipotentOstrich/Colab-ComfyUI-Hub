import hashlib
import hmac
import secrets
import time
from typing import Optional

from fastapi import HTTPException, Request, WebSocket, status

from backend.core.config import resolve_initial_pin

COOKIE_NAME = "comfy_hub_session"
TOKEN_TTL_SECONDS = 86400 * 7  # 7 days


class AuthManager:
    def __init__(self) -> None:
        self._pin: str = resolve_initial_pin()
        self._secret: bytes = secrets.token_bytes(32)

    @property
    def auth_enabled(self) -> bool:
        return bool(self._pin)

    @property
    def current_pin(self) -> str:
        return self._pin

    def set_pin(self, new_pin: str) -> None:
        cleaned = (new_pin or "").strip()
        self._pin = cleaned
        # Rotate signing secret when PIN changes to invalidate old sessions
        self._secret = secrets.token_bytes(32)

    def verify_pin(self, candidate: str) -> bool:
        if not self.auth_enabled:
            return True
        return hmac.compare_digest(self._pin, (candidate or "").strip())

    def issue_token(self) -> str:
        ts = str(int(time.time()))
        nonce = secrets.token_hex(8)
        payload = f"{ts}.{nonce}"
        sig = hmac.new(self._secret, payload.encode("utf-8"), hashlib.sha256).hexdigest()
        return f"{payload}.{sig}"

    def verify_token(self, token: Optional[str]) -> bool:
        if not self.auth_enabled:
            return True
        if not token:
            return False
        parts = token.split(".")
        if len(parts) != 3:
            return False
        ts_str, nonce, sig = parts
        try:
            ts = int(ts_str)
        except ValueError:
            return False
        if time.time() - ts > TOKEN_TTL_SECONDS:
            return False
        payload = f"{ts_str}.{nonce}"
        expected = hmac.new(self._secret, payload.encode("utf-8"), hashlib.sha256).hexdigest()
        return hmac.compare_digest(expected, sig)

    def extract_request_token(self, request: Request) -> Optional[str]:
        auth_header = request.headers.get("Authorization", "")
        if auth_header.lower().startswith("bearer "):
            return auth_header[7:].strip()
        header_tok = request.headers.get("X-Hub-Token")
        if header_tok:
            return header_tok.strip()
        cookie_tok = request.cookies.get(COOKIE_NAME)
        if cookie_tok:
            return cookie_tok.strip()
        query_tok = request.query_params.get("token")
        if query_tok:
            return query_tok.strip()
        return None

    def require_http_auth(self, request: Request) -> None:
        if not self.auth_enabled:
            return
        token = self.extract_request_token(request)
        if not self.verify_token(token):
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="未授权访问，请输入正确的管理台访问口令 (PIN)",
            )

    def verify_websocket(self, websocket: WebSocket) -> bool:
        if not self.auth_enabled:
            return True
        token = (
            websocket.query_params.get("token")
            or websocket.cookies.get(COOKIE_NAME)
            or websocket.headers.get("X-Hub-Token")
        )
        return self.verify_token(token)


auth_manager = AuthManager()
