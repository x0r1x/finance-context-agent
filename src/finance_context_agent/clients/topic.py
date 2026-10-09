"""LM Studio rerank client. Two document scores, no topic policy."""

from __future__ import annotations

from typing import Any
from urllib.parse import urlsplit, urlunsplit

import httpx

from finance_context_agent.clients.llm import ModelError
from finance_context_agent.scope import TOPIC_INSTRUCTION
from finance_context_agent.settings import field_default


def rerank_url(base_url: str) -> str:
    parts = urlsplit(base_url.strip())
    path = parts.path.rstrip("/")
    if path == "":
        path = "/v1"
    if not path.endswith("/rerank"):
        path = f"{path}/rerank"
    return urlunsplit((parts.scheme, parts.netloc, path, parts.query, parts.fragment))


class TopicClient:
    def __init__(
        self,
        base_url: str,
        api_key: str,
        model: str,
        timeout: float | None = None,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self._url = rerank_url(base_url)
        self._model = model
        self._headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        seconds = field_default("llm_timeout_sec") if timeout is None else timeout
        self._client = client or httpx.AsyncClient(timeout=httpx.Timeout(float(seconds)))
        self._owns_client = client is None

    async def aclose(self) -> None:
        if self._owns_client:
            await self._client.aclose()

    async def score(self, query: str, documents: list[str]) -> list[float] | None:
        """One rerank call. ``None`` when the body has no score per document."""
        payload = {
            "model": self._model,
            "query": query,
            "documents": documents,
            "instruct": TOPIC_INSTRUCTION,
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
        return _scores(response.json(), len(documents))


def _scores(payload: Any, count: int) -> list[float] | None:
    if not isinstance(payload, dict) or count < 1:
        return None
    results = payload.get("results")
    if not isinstance(results, list) or len(results) < count:
        return None
    ordered: list[float | None] = [None] * count
    for position, item in enumerate(results):
        if not isinstance(item, dict):
            return None
        index = item.get("index", position)
        score = item.get("relevance_score")
        if isinstance(index, bool) or not isinstance(index, int):
            return None
        if index < 0 or index >= count or ordered[index] is not None:
            return None
        if isinstance(score, bool) or not isinstance(score, int | float):
            return None
        ordered[index] = float(score)
    if any(score is None for score in ordered):
        return None
    return [float(score) for score in ordered if score is not None]
