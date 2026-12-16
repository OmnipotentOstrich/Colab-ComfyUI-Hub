"""Keep provider credentials on their own HTTPS origins."""

from urllib.parse import urlsplit

from backend.core.config import settings_manager


def trusted_origin(url: str, provider: str) -> bool:
    parsed = urlsplit(url)
    return parsed.scheme == "https" and parsed.netloc.lower() in {
        provider,
        f"www.{provider}",
        f"{provider}:443",
        f"www.{provider}:443",
    }


def download_headers(url: str) -> dict[str, str]:
    headers = {"User-Agent": "Colab-ComfyUI-Hub/1.0"}
    if trusted_origin(url, "huggingface.co"):
        token = (settings_manager.get_all().get("hf_token") or "").strip()
        if token:
            headers["Authorization"] = f"Bearer {token}"
    return headers


def safe_for_aria2(headers: dict[str, str]) -> bool:
    # aria2 replays custom headers on redirects. HTTPX strips Authorization on
    # origin changes and keeps secrets out of the process command line.
    return not any(key.lower() == "authorization" for key in headers)
