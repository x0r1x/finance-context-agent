import json

import httpx
import pytest

from finance_context_agent.clients.llm import ModelError
from finance_context_agent.clients.topic import TopicClient
from finance_context_agent.scope import IN_SCOPE, ROW_INSTRUCTION, TOPIC_INSTRUCTION


def _chat(
    content: str,
    *,
    reasoning: str | None = None,
    finish: str | None = None,
) -> dict:
    message: dict[str, str] = {"content": content}
    if reasoning is not None:
        message["reasoning_content"] = reasoning
    choice: dict = {"message": message}
    if finish is not None:
        choice["finish_reason"] = finish
    return {"choices": [choice]}


def _client(handler) -> TopicClient:
    transport = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    return TopicClient("http://127.0.0.1:1234/v1", "", "qwen3-reranker-0.6b", client=transport)


@pytest.mark.asyncio
async def test_yes_and_no_become_scores(caplog: pytest.LogCaptureFixture) -> None:
    seen: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/v1/chat/completions"
        body = json.loads(request.content)
        seen.append(body)
        assert body["model"] == "qwen3-reranker-0.6b"
        assert body["temperature"] == 0
        assert body["max_tokens"] == 1
        assert body["chat_template_kwargs"] == {"enable_thinking": False}
        assert body["messages"][2] == {
            "role": "assistant",
            "content": "<think>\n\n</think>\n\n",
        }
        user = body["messages"][1]["content"]
        assert TOPIC_INSTRUCTION in user
        word = "yes" if IN_SCOPE in user else "no"
        return httpx.Response(200, json=_chat(word))

    topic = TopicClient(
        "http://127.0.0.1:1234/v1",
        "secret",
        "qwen3-reranker-0.6b",
        client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
    )
    with caplog.at_level("INFO", logger="finance_context_agent.clients.topic"):
        assert await topic.score("Какой EBITDA?", [IN_SCOPE]) == [1.0]
        assert await topic.score("Какой EBITDA?", ["weather"]) == [0.0]
    assert len(seen) == 2
    assert all(len(body["messages"]) == 3 for body in seen)
    assert "topic post" in caplog.text
    assert "yes 1" in caplog.text
    assert "no 0" in caplog.text
    await topic.aclose()


@pytest.mark.asyncio
async def test_a_list_of_documents_is_scored() -> None:
    seen: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        seen.append(body)
        assert body["max_tokens"] == 1
        user = body["messages"][1]["content"]
        word = "yes" if "<Document>: EBITDA" in user else "no"
        return httpx.Response(200, json=_chat(word))

    topic = _client(handler)
    scores = await topic.score("Какой EBITDA?", ["EBITDA", "Debt"])
    assert scores == [1.0, 0.0]
    assert len(seen) == 2
    await topic.aclose()


@pytest.mark.asyncio
async def test_an_instruction_override_replaces_the_gate_text() -> None:
    seen: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        seen.append(body["messages"][1]["content"])
        return httpx.Response(200, json=_chat("yes"))

    topic = _client(handler)
    assert await topic.score("Какой EBITDA?", ["Debt"], instruction=ROW_INSTRUCTION) == [1.0]
    assert ROW_INSTRUCTION in seen[0]
    assert TOPIC_INSTRUCTION not in seen[0]
    await topic.aclose()


@pytest.mark.asyncio
async def test_reasoning_content_yes_and_no_become_scores(caplog: pytest.LogCaptureFixture) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        user = body["messages"][1]["content"]
        word = "yes" if IN_SCOPE in user else "no"
        return httpx.Response(200, json=_chat("", reasoning=word))

    topic = _client(handler)
    with caplog.at_level("INFO", logger="finance_context_agent.clients.topic"):
        assert await topic.score("Какой EBITDA?", [IN_SCOPE]) == [1.0]
        assert await topic.score("Какой EBITDA?", ["weather"]) == [0.0]
    assert "yes 1" in caplog.text
    assert "no 0" in caplog.text
    await topic.aclose()


@pytest.mark.asyncio
async def test_a_closed_think_prefix_still_scores_yes() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=_chat("<think>\n\n</think>\n\nyes"))

    topic = _client(handler)
    assert await topic.score("Какой EBITDA?", [IN_SCOPE]) == [1.0]
    await topic.aclose()


@pytest.mark.asyncio
async def test_a_reply_that_is_not_yes_or_no_has_no_score(caplog: pytest.LogCaptureFixture) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=_chat("maybe"))

    topic = _client(handler)
    with caplog.at_level("INFO", logger="finance_context_agent.clients.topic"):
        assert await topic.score("привет", [IN_SCOPE]) is None
    assert "unscored" in caplog.text
    assert "maybe" in caplog.text
    assert "empty" not in caplog.text
    await topic.aclose()


@pytest.mark.asyncio
async def test_blank_content_and_reasoning_have_no_score(caplog: pytest.LogCaptureFixture) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=_chat("", reasoning="", finish="length"))

    topic = _client(handler)
    with caplog.at_level("INFO", logger="finance_context_agent.clients.topic"):
        assert await topic.score("привет", [IN_SCOPE]) is None
    assert "unscored" in caplog.text
    assert "empty" not in caplog.text
    await topic.aclose()


@pytest.mark.asyncio
async def test_http_404_is_a_model_error() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(404, json={"error": "missing"})

    topic = _client(handler)
    with pytest.raises(ModelError) as caught:
        await topic.score("2+2", [IN_SCOPE])
    assert caught.value.status == 404
    await topic.aclose()
