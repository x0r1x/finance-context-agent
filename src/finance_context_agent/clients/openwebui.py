"""Клиент Open WebUI: владелец и содержимое файла, прикреплённого к сообщению.

Агент ходит под служебным ключом, а он видит и чужие файлы. Поэтому перед скачиванием
вызывающий сверяет ``user_id`` владельца файла с пользователем запроса.
"""

from __future__ import annotations

import logging
from typing import Any
from urllib.parse import quote

import httpx

from finance_context_agent.settings import field_default

logger = logging.getLogger(__name__)


class OpenWebUIError(Exception):
    def __init__(self, status: int, code: str = "openwebui_error") -> None:
        self.status = status
        self.code = code
        super().__init__(f"{status} {code}")


class OpenWebUIClient:
    def __init__(
        self,
        base_url: str,
        api_key: str,
        client: httpx.AsyncClient | None = None,
        *,
        timeout: float | None = None,
    ) -> None:
        self._base = base_url.rstrip("/")
        self._key = api_key
        seconds = field_default("parser_timeout_sec") if timeout is None else timeout
        self._client = client or httpx.AsyncClient(timeout=httpx.Timeout(float(seconds)))
        self._owns_client = client is None

    @property
    def configured(self) -> bool:
        """Адрес и ключ заданы. Без них файлы Open WebUI не скачиваются."""
        return bool(self._base and self._key)

    async def aclose(self) -> None:
        if self._owns_client:
            await self._client.aclose()

    async def file_owner(self, file_id: str) -> str:
        """``user_id`` владельца файла (``GET /api/v1/files/{id}``)."""
        response = await self._get(file_id, "")
        body: Any = response.json()
        owner = body.get("user_id") if isinstance(body, dict) else None
        return owner if isinstance(owner, str) else ""

    async def file_content(self, file_id: str) -> bytes:
        """Байты файла (``GET /api/v1/files/{id}/content``)."""
        return (await self._get(file_id, "/content")).content

    async def _get(self, file_id: str, suffix: str) -> httpx.Response:
        url = f"{self._base}/api/v1/files/{quote(file_id, safe='')}{suffix}"
        response = await self._client.get(url, headers={"Authorization": f"Bearer {self._key}"})
        what = "content" if suffix else "meta"
        if response.status_code >= 400:
            logger.warning(
                "openwebui file %s file_id=%s status=%s", what, file_id, response.status_code
            )
            raise OpenWebUIError(response.status_code)
        logger.info(
            "openwebui file %s file_id=%s status=%s size=%d",
            what,
            file_id,
            response.status_code,
            len(response.content),
        )
        return response
