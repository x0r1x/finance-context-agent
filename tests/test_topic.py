import json

import httpx
import pytest

from finance_context_agent.clients.llm import ModelError
from finance_context_agent.clients.topic import TopicClient, rerank_url
from finance_context_agent.scope import IN_SCOPE, OUT_OF_SCOPE, TOPIC_INSTRUCTION


def test_rerank_url_appends_the_missing_suffix() -> None:
    assert rerank_url("http://127.0.0.1:1234/v1") == "http://127.0.0.1:1234/v1/rerank"
    assert rerank_url("http://127.0.0.1:1234/v1/rerank") == "http://127.0.0.1:1234/v1/rerank"


@pytest.mark.asyncio
async def test_two_scores_keep_document_order() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        assert body["model"] == "qwen3-reranker-0.6b"
        assert body["instruct"] == TOPIC_INSTRUCTION
        assert body["documents"] == [IN_SCOPE, OUT_OF_SCOPE]
        assert request.headers["authorization"] == "Bearer secret"
        return httpx.Response(
            200,
            json={
                "results": [
                    {"index": 1, "relevance_score": 0.2},
                    {"index": 0, "relevance_score": 0.8},
                ]
            },
        )

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    topic = TopicClient("http://127.0.0.1:1234/v1", "secret", "qwen3-reranker-0.6b", client=client)
    scores = await topic.score("Какой EBITDA?", [IN_SCOPE, OUT_OF_SCOPE])
    assert scores == [0.8, 0.2]
    await topic.aclose()


@pytest.mark.asyncio
async def test_a_missing_score_is_empty() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"results": [{"index": 0, "relevance_score": 0.4}]})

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