import hashlib
import hmac
import secrets
import threading
import time
from typing import Dict, List, Optional

from fastapi import HTTPException, Request, WebSocket, status

from backend.core.config import resolve_initial_pin

COOKIE_NAME = "comfy_hub_session"
TOKEN_TTL_SECONDS = 86400 * 7  # 7 days
MAX_FAILED_ATTEMPTS = 5
LOCKOUT_WINDOW_SECONDS = 60


class AuthManager:
    def __init__(self) -> None:
        self._pin: str = resolve_initial_pin()
        self._secret: bytes = secrets.token_bytes(32)
        self._lock = threading.Lock()
        self._failed_by_ip: Dict[str, List[float]] = {}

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
        with self._lock:
            self._failed_by_ip.clear()

    def check_rate_limit(self, client_ip: str) -> Optional[int]:
        """Return remaining lockout seconds if IP exceeded MAX_FAILED_ATTEMPTS within LOCKOUT_WINDOW_SECONDS."""
        now = time.time()
        with self._lock:
            attempts = [ts for ts in self._failed_by_ip.get(client_ip, []) if now - ts < LOCKOUT_WINDOW_SECONDS]
            self._failed_by_ip[client_ip] = attempts
            if len(attempts) >= MAX_FAILED_ATTEMPTS:
                oldest = attempts[0]
                return max(1, int(LOCKOUT_WINDOW_SECONDS - (now - oldest)))
        return None

    def record_login_result(self, client_ip: str, success: bool) -> None:
        now = time.time()
        with self._lock:
            if success:
                self._failed_by_ip.pop(client_ip, None)
            else:
                attempts = [ts for ts in self._failed_by_ip.get(client_ip, []) if now - ts < LOCKOUT_WINDOW_SECONDS]
                attempts.append(now)
                self._failed_by_ip[client_ip] = attempts

    def verify_pin(self, candidate: str) -> bool:
        if not self.auth_enabled:
            return True
        cand = (candidate or "").strip()
        if self._pin.isalnum():
            return hmac.compare_digest(self._pin.upper(), cand.upper())
        return hmac.compare_digest(self._pin, cand)

    def login(self, pin: str, scope: str = "hub", client_ip: Optional[str] = None) -> str:
        if scope != "hub" and not self.auth_enabled:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="画布公网访问已关闭，请先启用管理台访问口令 (PIN)",
            )
        if not self.auth_enabled:
            return ""
        if client_ip:
            wait_sec = self.check_rate_limit(client_ip)
            if wait_sec is not None:
                raise HTTPException(
                    status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                    detail=f"口令尝试次数过多，请等待 {wait_sec} 秒后再试",
                )
        if not self.verify_pin(pin):
            if client_ip:
                self.record_login_result(client_ip, False)
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="访问口令 (PIN) 错误，请核对 Colab 输出面板显示的口令",
            )
        if client_ip:
            self.record_login_result(client_ip, True)
        return self.issue_token(scope=scope)

    def issue_token(self, scope: str = "hub") -> str:
        ts = str(int(time.time()))
        nonce = secrets.token_hex(8)
        signed_payload = f"{scope}:{ts}.{nonce}"
        sig = hmac.new(self._secret, signed_payload.encode("utf-8"), hashlib.sha256).hexdigest()
        return f"{ts}.{nonce}.{sig}"

    def verify_token(self, token: Optional[str], scope: str = "hub") -> bool:
        if not self.auth_enabled:
            return scope == "hub"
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
        signed_payload = f"{scope}:{ts_str}.{nonce}"
        expected = hmac.new(self._secret, signed_payload.encode("utf-8"), hashlib.sha256).hexdigest()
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
        return None

    def require_http_auth(self, request: Request) -> None:
        if not self.auth_enabled:
            return
        token = self.extract_request_token(request)
        if not self.verify_token(token, scope="hub"):
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="未授权访问，请输入正确的管理台访问口令 (PIN)",
            )

    def verify_websocket(self, websocket: WebSocket) -> bool:
        if not self.auth_enabled:
            return True
        auth_header = websocket.headers.get("Authorization", "")
        bearer_tok = auth_header[7:].strip() if auth_header.lower().startswith("bearer ") else None
        token = (
            websocket.cookies.get(COOKIE_NAME)
            or websocket.headers.get("X-Hub-Token")
            or bearer_tok
        )
        return self.verify_token(token, scope="hub")


auth_manager = AuthManager()
