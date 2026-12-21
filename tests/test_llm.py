import json
import logging

import httpx
import pytest

from finance_context_agent.clients import llm
from finance_context_agent.clients.llm import ModelError, OpenAIChat, chat_completions_url


def test_chat_completions_url_appends_the_missing_suffix() -> None:
    assert chat_completions_url("http://localhost:1234") == (
        "http://localhost:1234/v1/chat/completions"
    )
    assert chat_completions_url("http://localhost:1234/v1") == (
        "http://localhost:1234/v1/chat/completions"
    )
    assert chat_completions_url("http://localhost:1234/v1/chat/completions") == (
        "http://localhost:1234/v1/chat/completions"
    )


def _chat(handler) -> OpenAIChat:
    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    return OpenAIChat("http://llm/v1", "key", "local", client=client)


@pytest.mark.asyncio
async def test_text_reply_has_no_tool_calls(caplog: pytest.LogCaptureFixture) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        assert body["tools"][0]["function"]["name"] == "list_books"
        assert body["temperature"] == 0
        return httpx.Response(
            200, json={"choices": [{"message": {"content": "Здравствуйте."}}]}
        )

    chat = _chat(handler)
    with caplog.at_level(logging.INFO, logger="finance_context_agent.clients.llm"):
        parsed = await chat.complete(
            messages=[{"role": "user", "content": "привет"}],
            tools=[{"type": "function", "function": {"name": "list_books"}}],
        )
    assert "llm post" in caplog.text
    assert "local" in caplog.text
    assert parsed == {"content": "Здравствуйте.", "tool_calls": []}
    await chat.aclose()


@pytest.mark.asyncio
async def test_one_tool_call_parses_arguments() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "content": None,
                            "tool_calls": [
                                {
                                    "id": "call-1",
                                    "type": "function",
                                    "function": {
                                        "name": "read_cells",
                                        "arguments": '{"row_keys":["row"],"periods":["Y1"]}',
                                    },
                                }
                            ],
                        }
                    }
                ]
            },
        )

    chat = _chat(handler)
    parsed = await chat.complete(messages=[], tools=[])
    assert parsed["content"] == ""
    assert parsed["tool_calls"] == [
        {
            "id": "call-1",
            "name": "read_cells",
            "arguments": {"row_keys": ["row"], "periods": ["Y1"]},
            "raw": '{"row_keys":["row"],"periods":["Y1"]}',
            "error": None,
        }
    ]
    await chat.aclose()


@pytest.mark.asyncio
async def test_two_tool_calls_keep_their_ids() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "tool_calls": [
                                {
                                    "id": "a",
                                    "function": {"name": "list_books", "arguments": "{}"},
                                },
                                {
                                    "id": "b",
                                    "function": {
                                        "name": "search_rows",
                                        "arguments": '{"query":"EBITDA"}',
                                    },
                                },
                            ]
                        }
                    }
                ]
            },
        )

    chat = _chat(handler)
    parsed = await chat.complete(messages=[])
    assert [call["id"] for call in parsed["tool_calls"]] == ["a", "b"]
    assert parsed["tool_calls"][1]["arguments"]["query"] == "EBITDA"
    await chat.aclose()


@pytest.mark.asyncio
async def test_broken_arguments_stay_on_the_call() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "message": {
                            "tool_calls": [
                                {"id": "bad", "function": {"name": "calculate", "arguments": "["}}
                            ]
                        }
                    }
                ]
            },
        )

    chat = _chat(handler)
    parsed = await chat.complete(messages=[])
    call = parsed["tool_calls"][0]
    assert call["arguments"] is None
    assert call["error"] == "аргументы не json"
    await chat.aclose()


@pytest.mark.asyncio
async def test_http_error_is_a_model_error() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, json={"error": "down"})

    chat = _chat(handler)
    with pytest.raises(ModelError) as caught:
        await chat.complete(messages=[])
    assert caught.value.status == 500
    await chat.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("error", "failures", "calls"),
    [
        (httpx.ConnectError, 2, 3),  # сеть моргнула: ответ всё же пришёл
        (httpx.ConnectError, 9, 3),  # сети нет: ошибка после всех попыток
        (httpx.ReadError, 9, 1),  # запрос уже ушёл: повторять нельзя
    ],
)
async def test_only_a_failed_connection_is_retried(
    error: type[httpx.TransportError], failures: int, calls: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(llm, "_CONNECT_PAUSES", (0, 0))
    seen = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal seen
        seen += 1
        if seen <= failures:
            raise error("no route", request=request)
        return httpx.Response(200, json={"choices": [{"message": {"content": "ок"}}]})

    chat = _chat(handler)
    if failures < calls:
        assert (await chat.complete(messages=[]))["content"] == "ок"
    else:
        with pytest.raises(ModelError):
            await chat.complete(messages=[])
    assert seen == calls
