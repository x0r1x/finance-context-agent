"""Ссылка на запасную форму загрузки и её подпись.

Токен: ``base64url(JSON {"c": клиент, "u": пользователь, "exp": unix-время})``, точка и hex
HMAC-SHA256 первой части с ``UPLOAD_LINK_SECRET``. Форма не требует ключа клиента: доступ
даёт токен.
"""

from __future__ import annotations

import base64
import binascii
import hashlib
import hmac
import json
import time
from dataclasses import dataclass
from urllib.parse import quote

from finance_context_agent.settings import Settings


@dataclass(frozen=True)
class UploadOwner:
    client: str
    user_id: str


def link_enabled(settings: Settings) -> bool:
    return bool(settings.agent_public_url.strip() and settings.upload_link_secret)


def _sign(settings: Settings, part: str) -> str:
    key = settings.upload_link_secret.encode()
    return hmac.new(key, part.encode(), hashlib.sha256).hexdigest()


def make_token(settings: Settings, client: str, user_id: str, *, now: float | None = None) -> str:
    moment = time.time() if now is None else now
    expires = int(moment) + settings.upload_link_ttl_minutes * 60
    payload = json.dumps({"c": client, "u": user_id, "exp": expires}, separators=(",", ":"))
    part = base64.urlsafe_b64encode(payload.encode()).decode().rstrip("=")
    return f"{part}.{_sign(settings, part)}"


def verify_token(settings: Settings, token: str, *, now: float | None = None) -> UploadOwner | None:
    """Владелец из токена или ``None``: подпись не сошлась, токен просрочен или повреждён."""
    part, dot, signature = token.partition(".")
    if not dot or not link_enabled(settings):
        return None
    if not hmac.compare_digest(signature.encode(), _sign(settings, part).encode()):
        return None
    try:
        padded = part + "=" * (-len(part) % 4)
        body = json.loads(base64.urlsafe_b64decode(padded.encode()))
    except (binascii.Error, ValueError):
        return None
    if not isinstance(body, dict):
        return None
    client, user_id, expires = body.get("c"), body.get("u"), body.get("exp")
    if not isinstance(client, str) or not isinstance(user_id, str):
        return None
    if isinstance(expires, bool) or not isinstance(expires, int):
        return None
    if expires < (time.time() if now is None else now):
        return None
    return UploadOwner(client, user_id)


def upload_url(settings: Settings, client: str, user_id: str) -> str:
    """Ссылка на форму для этого пользователя; пустая строка, если форма не настроена."""
    if not link_enabled(settings):
        return ""
    base = settings.agent_public_url.strip().rstrip("/")
    return f"{base}/upload?token={quote(make_token(settings, client, user_id), safe='')}"
