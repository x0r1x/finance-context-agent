import json

import httpx
import pytest

from finance_context_agent.clients.llm import ModelError
from finance_context_agent.clients.topic import TopicClient
from finance_context_agent.scope import IN_SCOPE, OUT_OF_SCOPE, TOPIC_INSTRUCTION


def _chat(content: str) -> dict:
    return {"choices": [{"message": {"content": content}}]}


@pytest.mark.asyncio
async def test_yes_and_no_become_scores(caplog: pytest.LogCaptureFixture) -> None:
    seen: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/v1/chat/completions"
        body = json.loads(request.content)
        seen.append(body)
        assert body["model"] == "qwen3-reranker-0.6b"
        assert body["temperature"] == 0
        user = body["messages"][1]["content"]
        assert TOPIC_INSTRUCTION in user
        word = "yes" if IN_SCOPE in user else "no"
        return httpx.Response(200, json=_chat(word))

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    topic = TopicClient("http://127.0.0.1:1234/v1", "secret", "qwen3-reranker-0.6b", client=client)
    with caplog.at_level("INFO", logger="finance_context_agent.clients.topic"):
        scores = await topic.score("Какой EBITDA?", [IN_SCOPE, OUT_OF_SCOPE])
    assert scores == [1.0, 0.0]
    assert len(seen) == 2
    assert "topic post" in caplog.text
    assert "yes" in caplog.text
    assert "no" in caplog.text
    await topic.aclose()


@pytest.mark.asyncio
async def test_a_reply_that_is_not_yes_or_no_has_no_score() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=_chat("maybe"))

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    topic = TopicClient("http://127.0.0.1:1234/v1", "", "qwen3-reranker-0.6b", client=client)
    assert await topic.score("привет", [IN_SCOPE, OUT_OF_SCOPE]) is None
    await topic.aclose()


@pytest.mark.asyncio
async def test_http_404_is_a_model_error() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(404, json={"error": "missing"})

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    topic = TopicClient("http://127.0.0.1:1234/v1", "", "qwen3-reranker-0.6b", client=client)
    with pytest.raises(ModelError) as caught:
        await topic.score("2+2", [IN_SCOPE, OUT_OF_SCOPE])
    assert caught.value.status == 404
    await topic.aclose()