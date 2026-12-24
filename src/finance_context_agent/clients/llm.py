"""OpenAI-compatible chat client. One completion, with optional tool calls."""

from __future__ import annotations

import asyncio
import json
import logging
import ssl
from typing import Any
from urllib.parse import urlsplit, urlunsplit

import httpx

from finance_context_agent.clients.gateway import GatewayAuth
from finance_context_agent.settings import field_default

logger = logging.getLogger(__name__)


# Паузы перед повтором, когда не удалось соединиться (в том числе не нашёлся адрес).
_CONNECT_PAUSES = (0.5, 1.5)


class ModelError(Exception):
    """The model endpoint did not answer."""

    def __init__(self, message: str, *, status: int | None = None, body: str = "") -> None:
        self.status = status
        self.body = body[:300]
        super().__init__(message)


async def post_model(
    client: httpx.AsyncClient, url: str, payload: dict[str, Any], gateway: GatewayAuth,
) -> httpx.Response:
    """Сохраняет тип сбоя для графа, не прикрепляя исходную ошибку с заголовками."""
    try:
        for pause in (*_CONNECT_PAUSES, None):
            try:
                return await client.post(
                    url, json=payload, headers=gateway.headers(), follow_redirects=False,
                )
            except httpx.ConnectError:
                # Соединения не было, запрос не ушёл: повтор ничего не задваивает.
                if pause is None:
                    raise
                logger.warning("model connect retry pause=%s", pause)
                await asyncio.sleep(pause)
    except httpx.HTTPError as exc:
        safe = gateway.redact(str(exc))
        # У HTTPStatusError обязательны request и response: оставляем общий признак HTTPX.
        error_type = type(exc) if isinstance(exc, httpx.RequestError) else httpx.HTTPError
        cause = error_type(safe)
    # Вне except исходная ошибка не попадает даже в __context__.
    raise ModelError(safe) from cause


def chat_completions_url(base_url: str) -> str:
    parts = urlsplit(base_url.strip())
    path = parts.path.rstrip("/")
    if path == "":
        path = "/v1"
    if not path.endswith("/chat/completions"):
        path = f"{path}/chat/completions"
    return urlunsplit((parts.scheme, parts.netloc, path, parts.query, parts.fragment))


class OpenAIChat:
    def __init__(
        self,
        base_url: str,
        api_key: str,
        model: str,
        timeout: float | None = None,
        client: httpx.AsyncClient | None = None,
        *,
        temperature: float | None = None,
        tls_context: ssl.SSLContext | None = None,
        quick_thinking: str = "",
    ) -> None:
        self._quick = quick_thinking.strip()
        self._url = chat_completions_url(base_url)
        self._model = model
        self._temperature = field_default("llm_temperature") if temperature is None else temperature
        self._gateway = GatewayAuth(api_key)
        seconds = field_default("llm_timeout_sec") if timeout is None else timeout
        if client is not None and tls_context is not None:
            raise ValueError("Configure TLS on the supplied HTTP client")
        self._client = client or httpx.AsyncClient(
            timeout=httpx.Timeout(float(seconds)),
            verify=tls_context if tls_context is not None else True,
        )
        self._owns_client = client is None

    @property
    def quick(self) -> bool:
        """Короткий вызов можно сделать без раздумий модели."""
        return bool(self._quick)

    async def aclose(self) -> None:
        if self._owns_client:
            await self._client.aclose()

    async def complete(
        self,
        *,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        quick: bool = False,
    ) -> dict[str, Any]:
        """One chat completion. ``tool_calls`` is empty when the model returned text."""
        payload: dict[str, Any] = {
            "model": self._model,
            "temperature": self._temperature,
            "messages": messages,
        }
        if tools:
            payload["tools"] = tools
        if quick and self._quick:
            payload["thinking"] = {"type": self._quick}
        response = await post_model(self._client, self._url, payload, self._gateway)
        if response.status_code == 400 and "thinking" in payload:
            del payload["thinking"]
            response = await post_model(self._client, self._url, payload, self._gateway)
            if response.is_success:  # причина была в поле: больше его не шлём
                self._quick = ""
            logger.warning(
                "llm quick_thinking=rejected status=400 retried=%d disabled=%s",
                response.status_code, not self._quick,
            )  # fmt: skip
        if not response.is_success:
            raise ModelError(
                str(response.status_code),
                status=response.status_code,
                body=self._gateway.response_body(response.text),
            )
        message = _message(response.json())
        logger.info("llm post %s %s", self._url, self._model)
        return {
            "content": _content_text(message.get("content")),
            "tool_calls": _tool_calls(message.get("tool_calls")),
        }


def _message(payload: Any) -> dict[str, Any]:
    if not isinstance(payload, dict):
        return {}
    choices = payload.get("choices") or []
    if not choices or not isinstance(choices[0], dict):
        return {}
    message = choices[0].get("message") or {}
    if not isinstance(message, dict):
        return {}
    return message


def _content_text(content: Any) -> str:
    if content is None:
        return ""
    if isinstance(content, list):
        return "".join(part.get("text", "") for part in content if isinstance(part, dict))
    return str(content)


def _tool_calls(raw: Any) -> list[dict[str, Any]]:
    if not isinstance(raw, list):
        return []
    calls: list[dict[str, Any]] = []
    for index, item in enumerate(raw):
        if not isinstance(item, dict):
            continue
        function = item.get("function") if isinstance(item.get("function"), dict) else {}
        name = str(function.get("name") or item.get("name") or "")
        arguments, raw_arguments, error = _arguments(function.get("arguments"))
        call_id = str(item.get("id") or f"call-{index}")
        calls.append(
            {
                "id": call_id,
                "name": name,
                "arguments": arguments,
                "raw": raw_arguments,
                "error": error,
            }
        )
    return calls


def _arguments(raw: Any) -> tuple[dict[str, Any] | None, str, str | None]:
    if isinstance(raw, dict):
        return raw, json.dumps(raw, ensure_ascii=False), None
    text = "" if raw is None else str(raw)
    if not text.strip():
        return {}, "", None
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        return None, text, "аргументы не json"
    if not isinstance(parsed, dict):
        return None, text, "аргументы не объект"
    return parsed, text, None
