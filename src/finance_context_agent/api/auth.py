"""Кто спрашивает: клиент по ключу и пользователь по заголовку.

Зависимости FastAPI. Ошибки уходят в тот же формат ``{"error": код}``, что и остальные
ответы API: исключение ``ApiError`` превращается в ответ обработчиком из ``create_app``.
"""

from __future__ import annotations

import hmac
import logging
import re
from dataclasses import dataclass

from fastapi import Request
from fastapi.responses import JSONResponse

from finance_context_agent.settings import Settings

logger = logging.getLogger(__name__)

LOCAL = "local"
_USER_ID = re.compile(r"^[A-Za-z0-9_.@-]{1,255}$")


class ApiError(Exception):
    def __init__(self, status: int, code: str) -> None:
        super().__init__(code)
        self.status = status
        self.code = code


async def api_error_handler(_request: Request, exc: ApiError) -> JSONResponse:
    return JSONResponse({"error": exc.code}, status_code=exc.status)


@dataclass(frozen=True)
class Identity:
    client: str
    user_id: str


def _bearer(request: Request) -> str:
    scheme, _, token = request.headers.get("authorization", "").partition(" ")
    if scheme.lower() != "bearer":
        return ""
    return token.strip()


def _match_client(settings: Settings, token: str) -> str | None:
    """Клиент, чей ключ совпал. Сравнение с обоими ключами идёт без раннего выхода."""
    found: str | None = None
    for name, key in (
        ("openwebui", settings.client_key_openwebui),
        ("librechat", settings.client_key_librechat),
    ):
        if key and token and hmac.compare_digest(token.encode(), key.encode()):
            found = name
    return found


def require_client(request: Request) -> str:
    """Имя клиента или 401. Без ключей в настройках и без ``auth_disabled`` закрыто для всех."""
    settings: Settings = request.app.state.settings
    if settings.auth_disabled:
        return LOCAL
    token = _bearer(request)
    client = _match_client(settings, token)
    if client is None:
        # Ключ и его части в лог не пишем.
        logger.warning(
            "auth rejected status=401 reason=%s path=%s",
            "wrong_key" if token else "no_key",
            request.url.path,
        )
        raise ApiError(401, "unauthorized")
    return client


def require_identity(request: Request) -> Identity:
    """Клиент и пользователь. Сначала ключ (401), затем заголовок пользователя (400)."""
    settings: Settings = request.app.state.settings
    client = require_client(request)
    raw = (request.headers.get(settings.user_header) or "").strip()
    if not raw:
        if settings.auth_disabled:
            return Identity(client, LOCAL)
        logger.warning(
            "auth rejected status=400 reason=user_required client=%s path=%s",
            client,
            request.url.path,
        )
        raise ApiError(400, "user_required")
    if _USER_ID.fullmatch(raw) is None:
        # Сам id не пишем: только длину.
        logger.warning(
            "auth rejected status=400 reason=bad_user_id client=%s path=%s len=%d",
            client,
            request.url.path,
            len(raw),
        )
        raise ApiError(400, "bad_user_id")
    logger.info("auth ok client=%s user=%s path=%s", client, raw, request.url.path)
    return Identity(client, raw)
