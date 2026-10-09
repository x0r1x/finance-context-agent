"""Topic scores from qwen3-reranker chat completions. yes is 1, no is 0."""

from __future__ import annotations

import asyncio
import logging
from typing import Any

import httpx

from finance_context_agent.clients.llm import ModelError, chat_completions_url
from finance_context_agent.scope import TOPIC_INSTRUCTION
from finance_context_agent.settings import field_default

logger = logging.getLogger(__name__)

_JUDGE = (
    "Judge whether the Document meets the requirements based on the Query and the Instruct "
    'provided. Note that the answer can only be "yes" or "no".'
)


class TopicClient:
    def __init__(
        self,
        base_url: str,
        api_key: str,
        model: str,
        timeout: float | None = None,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self._url = chat_completions_url(base_url)
        self._model = model
        self._headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        seconds = field_default("llm_timeout_sec") if timeout is None else timeout
        self._client = client or httpx.AsyncClient(timeout=httpx.Timeout(float(seconds)))
        self._owns_client = client is None

    async def aclose(self) -> None:
        if self._owns_client:
            await self._client.aclose()

    async def score(self, query: str, documents: list[str]) -> list[float] | None:
        """One yes/no chat per document. ``None`` when a reply is not yes or no."""
        scored = await asyncio.gather(*(self._one(query, document) for document in documents))
        if any(item is None for item in scored):
            return None
        return [float(item) for item in scored if item is not None]

    async def _one(self, query: str, document: str) -> float | None:
        payload = {
            "model": self._model,
            "temperature": 0,
            "max_tokens": 8,
            "messages": [
                {"role": "system", "content": _JUDGE},
                {"role": "user", "content": _user(query, document)},
            ],
        }
        try:
            response = await self._client.post(self._url, json=payload, headers=self._headers)
        except httpx.HTTPError as exc:
            raise ModelError(str(exc)) from exc
        if response.status_code >= 400:
            raise ModelError(
                str(response.status_code),
                status=response.status_code,
                body=response.text[:300],
            )
        word, value = _yes_no(_content(response.json()))
        logger.info("topic post %s %s %s", self._url, self._model, word)
        return value


def _user(query: str, document: str) -> str:
    return f"<Instruct>: {TOPIC_INSTRUCTION}\n<Query>: {query}\n<Document>: {document}"


def _content(payload: Any) -> str:
    if not isinstance(payload, dict):
        return ""
    choices = payload.get("choices") or []
    if not choices or not isinstance(choices[0], dict):
        return ""
    message = choices[0].get("message") or {}
    if not isinstance(message, dict):
        return ""
    content = message.get("content")
    return "" if content is None else str(content)


def _yes_no(text: str) -> tuple[str, float | None]:
    parts = text.strip().casefold().split()
    if not parts:
        return "empty", None
    token = parts[0].strip(".,!?:;\"'")
    if token == "yes":
        return "yes", 1.0
    if token == "no":
        return "no", 0.0
    return "empty", None
