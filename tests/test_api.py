import asyncio
import json
import logging
import re

import pytest
from httpx import ASGITransport, AsyncClient
from langgraph.checkpoint.memory import InMemorySaver

from finance_context_agent.app import create_app
from finance_context_agent.clients.lock import MemoryThreadLock
from finance_context_agent.clients.parser import ParserError
from finance_context_agent.graph import _TRANSLATE, build_graph
from finance_context_agent.session import derived_thread_id
from finance_context_agent.settings import Settings
from finance_context_agent.turn import run_config
from tests.fakes import FakeParser, ScriptedModel, catalog_row, observation, page, year_axes

THREAD = "thread-1"
JOB = "job-1"
_DERIVED = re.compile(r"^c[0-9a-f]{32}$")
# Вопрос, который гарантированно уходит в модель: приветствие обрабатывает сама модель,
# а вопросы с названием строки каталога («Какой DSCR?») агент отвечает по данным парсера
# и вопросы по существу сначала идут в перевод. Тесты, которым нужен вызов модели,
# берут этот вопрос и проверяют предусловие через _assert_reached_model.
MODEL_QUESTION = "Привет"


def _assert_reached_model(model: ScriptedModel, calls: int = 1) -> None:
    """Модель вызвана ровно calls раз, ни один вызов не перевод, очередь ответов израсходована."""
    assert len(model.seen) == calls, "число вызовов модели другое: изменилась маршрутизация вопроса"
    for call in model.seen:
        prompts = [message.get("content") for message in call["messages"]]
        assert _TRANSLATE not in prompts, "вызов модели оказался переводом, а не ответом"
    assert model.queue == [], "заготовленные ответы модели не израсходованы"


def _ready(parser: FakeParser, needle: str = "DSCR", key: str = "row-dscr") -> None:
    parser.axes = year_axes()
    parser.pages[(JOB, needle.casefold())] = page([catalog_row(key, needle)])
    parser.observations[(JOB, key)] = [observation(key, "2030", "1.25", "C10", label=needle)]


def _app(parser: FakeParser, model: ScriptedModel):
    graph = build_graph(parser, model, InMemorySaver(), Settings(_env_file=None))
    app = create_app(graph=graph, lock=MemoryThreadLock(), parser=parser, redis=None)
    return app, graph


def _payload(text: str, **extra) -> dict:
    body = {
        "model": "finance-context-agent",
        "messages": [{"role": "user", "content": text}],
        "thread_id": THREAD,
        "job_id": JOB,
    }
    body.update(extra)
    return body


@pytest.mark.asyncio
async def test_healthz_ignores_the_parser_and_readyz_checks_both() -> None:
    parser = FakeParser()
    parser.ready_ok = False
    app, _graph = _app(parser, ScriptedModel())
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://agent") as client:
        health = await client.get("/healthz")
        ready = await client.get("/readyz")
    assert health.status_code == 200
    assert health.json()["status"] == "ok"
    assert ready.status_code == 503
    assert ready.json()["status"] == "unavailable"


@pytest.mark.asyncio
async def test_stream_returns_the_model_sentence() -> None:
    parser = FakeParser()
    parser.jobs = [{"job_id": JOB, "source_filename": "model.xlsx"}]
    model = ScriptedModel().push_text("Готовые книги: model.xlsx.")
    app, _graph = _app(parser, model)
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://agent") as client:
        models = await client.get("/v1/models")
        streamed = await client.post(
            "/v1/chat/completions",
            json={
                "stream": True,
                "messages": [{"role": "user", "content": "Какие книги есть?"}],
                "thread_id": THREAD,
            },
        )
        assistant = await client.post(
            "/v1/chat/completions",
            json={
                "messages": [{"role": "assistant", "content": "нет"}],
                "thread_id": THREAD,
                "job_id": JOB,
            },
        )
    assert models.status_code == 200
    assert models.json()["data"][0]["id"] == "finance-context-agent"
    assert streamed.status_code == 200
    assert streamed.headers["content-type"].startswith("text/event-stream")
    frames = [
        json.loads(line.removeprefix("data: "))
        for line in streamed.text.splitlines()
        if line.startswith("data: ") and line != "data: [DONE]"
    ]
    assert streamed.text.rstrip().endswith("data: [DONE]")
    content = frames[0]["choices"][0]["delta"]["content"]
    assert "model.xlsx" in content
    assert "1. Обзор" not in content
    assert "\n" not in streamed.text.split("data: ")[1].split("\n", 1)[0]
    assert frames[1]["choices"][0]["finish_reason"] == "stop"
    assert assistant.status_code == 400
    assert assistant.json()["error"] == "last_message_not_user"


@pytest.mark.asyncio
async def test_missing_thread_id_is_minted() -> None:
    parser = FakeParser()
    _ready(parser)
    question = "Какой DSCR в 2030?"
    model = (
        ScriptedModel()
        .push_tools(
            [{"name": "read_cells", "arguments": {"row_keys": ["row-dscr"], "periods": ["2030"]}}]
        )
        .push_text("DSCR в 2030 равен 1.25.")
        .push_text("Здравствуйте.")
        .push_text("Здравствуйте.")
        .push_text("Здравствуйте.")
    )
    app, _graph = _app(parser, model)
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://agent") as client:
        response = await client.post(
            "/v1/chat/completions",
            json={"messages": [{"role": "user", "content": question}], "job_id": JOB},
        )
        again = await client.post(
            "/v1/chat/completions",
            json={"messages": [{"role": "user", "content": question}], "job_id": JOB},
        )
        other = await client.post(
            "/v1/chat/completions",
            json={
                "messages": [{"role": "user", "content": question}],
                "job_id": JOB,
                "user": "alice",
            },
        )
        hello = "привет"
        opened_hello = await client.post(
            "/v1/chat/completions",
            json={"messages": [{"role": "user", "content": hello}]},
        )
    body = response.json()
    assert response.status_code == 200
    assert _DERIVED.fullmatch(body["thread_id"])
    assert body["thread_id"] == derived_thread_id(question)
    assert again.status_code == 200
    assert other.json()["thread_id"] == derived_thread_id(question, "alice")
    assert other.json()["thread_id"] != body["thread_id"]
    assert body["object"] == "chat.completion"
    assert body["choices"][0]["finish_reason"] == "stop"
    assert body["satisfactory"] is True
    assert body["awaiting_user"] is False
    assert body["citations"][0]["cell"] == "C10"
    hello_body = opened_hello.json()
    hello_text = hello_body["choices"][0]["message"]["content"]
    assert opened_hello.status_code == 200
    assert hello_body["thread_id"] == derived_thread_id(hello)
    assert hello_body["awaiting_user"] is False
    assert "finance-context-agent" not in hello_text
    assert "1. Обзор" not in hello_text


@pytest.mark.asyncio
async def test_a_different_job_conflicts() -> None:
    parser = FakeParser()
    _ready(parser)
    model = ScriptedModel().push_text("Книга открыта.").push_text("Ещё раз.")
    app, graph = _app(parser, model)
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://agent") as client:
        chosen = await client.post("/v1/chat/completions", json=_payload("открой книгу"))
        mismatch = await client.post(
            "/v1/chat/completions", json=_payload("ещё вопрос", job_id="job-2")
        )
    assert chosen.status_code == 200
    assert mismatch.status_code == 409
    assert mismatch.json()["error"] == "job_mismatch"
    snap = await graph.aget_state(run_config(THREAD))
    assert snap.values["job_id"] == JOB


class GateModel(ScriptedModel):
    def __init__(self) -> None:
        super().__init__()
        self.entered = asyncio.Event()
        self.release = asyncio.Event()

    async def complete(self, *, messages, tools=None):
        self.entered.set()
        await self.release.wait()
        return await super().complete(messages=messages, tools=tools)


@pytest.mark.asyncio
async def test_thread_busy_while_the_lock_is_held() -> None:
    parser = FakeParser()
    _ready(parser)
    model = GateModel().push_text("Здравствуйте.")
    app, _graph = _app(parser, model)
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://agent") as client:
        first = asyncio.create_task(
            client.post("/v1/chat/completions", json=_payload(MODEL_QUESTION))
        )
        # Без блокировки второй запрос тоже ждал бы release: пределы и finally
        # превращают такую поломку в падение теста, а не в зависание прогона.
        try:
            await asyncio.wait_for(model.entered.wait(), timeout=5)
            second = await asyncio.wait_for(
                client.post("/v1/chat/completions", json=_payload("ещё")), timeout=5
            )
            assert second.status_code == 409
            assert second.json()["error"] == "thread_busy"
            model.release.set()
            finished = await asyncio.wait_for(first, timeout=5)
        finally:
            model.release.set()
            first.cancel()
            await asyncio.gather(first, return_exceptions=True)
    assert finished.status_code == 200
    _assert_reached_model(model)


@pytest.mark.asyncio
async def test_a_failed_model_call_is_continued() -> None:
    parser = FakeParser()
    _ready(parser)
    model = ScriptedModel().fail().push_text("Продолжаю.")
    app, graph = _app(parser, model)
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://agent") as client:
        failed = await client.post("/v1/chat/completions", json=_payload(MODEL_QUESTION))
        assert failed.status_code == 503
        assert failed.json()["error"] == "upstream_unavailable"
        continued = await client.post("/v1/chat/completions", json=_payload("другой вопрос"))
    assert continued.status_code == 200
    assert continued.json()["choices"][0]["message"]["content"] == "Продолжаю."
    snap = await graph.aget_state(run_config(THREAD))
    assert snap.values["question"] == MODEL_QUESTION
    _assert_reached_model(model, calls=2)


@pytest.mark.asyncio
async def test_model_error_is_logged_and_hidden(caplog: pytest.LogCaptureFixture) -> None:
    parser = FakeParser()
    _ready(parser)
    model = ScriptedModel().fail()
    app, _graph = _app(parser, model)
    with caplog.at_level(logging.WARNING, logger="finance_context_agent.api"):
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://agent") as client:
            failed = await client.post("/v1/chat/completions", json=_payload(MODEL_QUESTION))
    _assert_reached_model(model)
    assert failed.status_code == 503
    assert failed.json() == {"error": "upstream_unavailable"}
    assert "boom" in caplog.text
    assert "boom" not in failed.text


@pytest.mark.asyncio
async def test_parser_failure_is_a_tool_result() -> None:
    parser = FakeParser()
    parser.error = ParserError(502, "down")
    model = (
        ScriptedModel()
        .push_tools([{"name": "list_books", "arguments": {}}])
        .push_text("Парсер не ответил.")
    )
    app, _graph = _app(parser, model)
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://agent") as client:
        down = await client.post("/v1/chat/completions", json=_payload("Какие книги?"))
    assert down.status_code == 200
    assert down.json()["choices"][0]["message"]["content"] == "Парсер не ответил."

    parser = FakeParser()
    parser.error = ParserError(409, "report_not_ready")
    model = (
        ScriptedModel()
        .push_tools([{"name": "book_brief", "arguments": {}}])
        .push_text("Книга ещё собирается.")
    )
    app, _graph = _app(parser, model)
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://agent") as client:
        compiling = await client.post("/v1/chat/completions", json=_payload("Обзор"))
    body = compiling.json()
    assert compiling.status_code == 200
    assert body["satisfactory"] is False
    assert body["awaiting_user"] is False
    assert "собирается" in body["choices"][0]["message"]["content"]


@pytest.mark.asyncio
async def test_job_and_thread_headers_are_accepted() -> None:
    parser = FakeParser()
    _ready(parser)
    model = (
        ScriptedModel()
        .push_tools(
            [{"name": "read_cells", "arguments": {"row_keys": ["row-dscr"], "periods": ["2030"]}}]
        )
        .push_text("DSCR в 2030 равен 1.25.")
    )
    app, _graph = _app(parser, model)
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://agent") as client:
        response = await client.post(
            "/v1/chat/completions",
            headers={"X-Job-Id": JOB, "X-Thread-Id": THREAD},
            json={"messages": [{"role": "user", "content": "Какой DSCR в 2030?"}]},
        )
    assert response.status_code == 200
    assert response.json()["thread_id"] == THREAD
    assert response.json()["satisfactory"] is True


@pytest.mark.asyncio
async def test_an_empty_thread_keeps_the_request_history() -> None:
    model = ScriptedModel().push_text("Продолжаю по открытой книге.")
    app, _graph = _app(FakeParser(), model)
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://agent") as client:
        response = await client.post(
            "/v1/chat/completions",
            json={
                "thread_id": "fresh-history",
                "messages": [
                    {"role": "user", "content": "открой packt"},
                    {
                        "role": "assistant",
                        "content": "Книга packt-project-finance.xlsx открыта.",
                    },
                    {"role": "user", "content": "какие лейблы"},
                ],
            },
        )
    assert response.status_code == 200
    spoken = " ".join(message["content"] for message in model.seen[0]["messages"])
    assert "открой packt" in spoken
    assert "Книга packt-project-finance.xlsx открыта." in spoken
