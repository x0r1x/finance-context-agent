import asyncio
import json
import logging
import re
from typing import Any

import httpx
import pytest
from httpx import ASGITransport, AsyncClient
from langgraph.checkpoint.memory import InMemorySaver
from redis.exceptions import RedisError

from finance_context_agent.app import create_app
from finance_context_agent.clients.fas import FasClient
from finance_context_agent.clients.lock import MemoryThreadLock
from finance_context_agent.clients.parser import ParserError
from finance_context_agent.clients.registry import MemoryBookRegistry, owner_key
from finance_context_agent.graph import _TRANSLATE, build_graph
from finance_context_agent.request_id import RequestIdFilter, current_request_id
from finance_context_agent.session import derived_thread_id, dialog_key
from finance_context_agent.settings import Settings
from finance_context_agent.turn import run_config
from tests import test_metric_turn as metric_turn
from tests.fakes import FakeParser, ScriptedModel, catalog_row, observation, page, year_axes

THREAD = "thread-1"
JOB = "job-1"
_DERIVED = re.compile(r"^c[0-9a-f]{32}$")
# Вопрос, который гарантированно уходит в модель: приветствие обрабатывает сама модель,
# а вопросы с названием строки каталога («Какой DSCR?») агент отвечает по данным парсера
# и вопросы по существу сначала идут в перевод. Тесты, которым нужен вызов модели,
# берут этот вопрос и проверяют предусловие через _assert_reached_model.
MODEL_QUESTION = "Привет"
NO_BOOKS_REPLY = "У вас пока нет книг. Прикрепите файл Excel к сообщению."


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


def _app(
    parser: FakeParser,
    model: ScriptedModel,
    settings: Settings | None = None,
    registry: Any = None,
    openwebui: Any = None,
    *,
    ranker: Any = None,
):
    """Приложение для тестов. По умолчанию авторизация выключена: клиент и пользователь local.

    Без ``registry`` все готовые книги FakeParser записаны за владельцем local:local.
    """
    settings = settings or Settings(_env_file=None, auth_disabled=True)
    if registry is None:
        registry = MemoryBookRegistry(
            {owner_key("local", "local"): [job["job_id"] for job in parser.jobs]}
        )
    graph = build_graph(parser, model, InMemorySaver(), settings, registry=registry, ranker=ranker)
    app = create_app(
        settings,
        graph=graph,
        lock=MemoryThreadLock(),
        registry=registry,
        parser=parser,
        redis=None,
        openwebui=openwebui,
    )
    return app, graph


def _local_config(chat_id: str) -> dict:
    """Конфиг графа для диалога клиента local и пользователя local (режим auth_disabled)."""
    return run_config(dialog_key("local", "local", chat_id))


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
            },
            headers={"X-User-Id": "alice"},
        )
        hello = "привет"
        opened_hello = await client.post(
            "/v1/chat/completions",
            json={"messages": [{"role": "user", "content": hello}]},
        )
    body = response.json()
    assert response.status_code == 200
    assert _DERIVED.fullmatch(body["thread_id"])
    assert body["thread_id"] == derived_thread_id(question, "local", "local")
    assert again.status_code == 200
    assert other.json()["thread_id"] == derived_thread_id(question, "local", "alice")
    assert other.json()["thread_id"] != body["thread_id"]
    assert body["object"] == "chat.completion"
    assert body["choices"][0]["finish_reason"] == "stop"
    assert body["satisfactory"] is True
    assert body["awaiting_user"] is False
    assert body["citations"][0]["cell"] == "C10"
    hello_body = opened_hello.json()
    hello_text = hello_body["choices"][0]["message"]["content"]
    assert opened_hello.status_code == 200
    assert hello_body["thread_id"] == derived_thread_id(hello, "local", "local")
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
    snap = await graph.aget_state(_local_config(THREAD))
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
        continued = await client.post("/v1/chat/completions", json=_payload(MODEL_QUESTION))
    assert continued.status_code == 200
    assert continued.json()["choices"][0]["message"]["content"] == "Продолжаю."
    snap = await graph.aget_state(_local_config(THREAD))
    assert snap.values["question"] == MODEL_QUESTION
    _assert_reached_model(model, calls=2)


@pytest.mark.asyncio
async def test_another_question_after_a_failed_turn_gets_its_own_answer() -> None:
    parser = FakeParser()
    _ready(parser)
    model = ScriptedModel().fail().push_text("Ответ на новый вопрос.")
    app, graph = _app(parser, model)
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://agent") as client:
        failed = await client.post("/v1/chat/completions", json=_payload(MODEL_QUESTION))
        assert failed.status_code == 503
        fresh = await client.post("/v1/chat/completions", json=_payload("Здравствуйте"))
    assert fresh.status_code == 200
    assert fresh.json()["choices"][0]["message"]["content"] == "Ответ на новый вопрос."
    snap = await graph.aget_state(_local_config(THREAD))
    assert snap.values["question"] == "Здравствуйте"
    assert snap.next == ()
    last = model.seen[-1]["messages"][-1]
    assert (last["role"], last["content"]) == ("user", "Здравствуйте")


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


class _Lines(logging.Handler):
    """Строки лога в том виде, как их печатает ``configure_logging``: с полем rid."""

    def __init__(self) -> None:
        super().__init__(logging.INFO)
        self.lines: list[str] = []
        self.setFormatter(logging.Formatter("%(levelname)s rid=%(rid)s %(message)s"))
        self.addFilter(RequestIdFilter())

    def emit(self, record: logging.LogRecord) -> None:
        self.lines.append(self.format(record))


async def _greet(client: AsyncClient, headers: dict[str, str] | None = None, **extra):
    return await client.post(
        "/v1/chat/completions", json=_payload(MODEL_QUESTION, **extra), headers=headers or {}
    )


def _greeting_app() -> Any:
    parser = FakeParser()
    _ready(parser)
    return _app(parser, ScriptedModel().push_text("Здравствуйте.").push_text("Снова."))[0]


@pytest.mark.asyncio
async def test_the_request_id_from_the_client_comes_back_in_the_answer_and_the_stream() -> None:
    app = _greeting_app()
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://agent") as client:
        plain = await _greet(client, {"X-Request-Id": "req-1.a:b"})
        streamed = await _greet(client, {"X-Request-Id": "req-2"}, stream=True)
    assert plain.headers["x-request-id"] == "req-1.a:b"
    assert streamed.headers["x-request-id"] == "req-2"


@pytest.mark.asyncio
async def test_a_request_without_an_id_gets_a_generated_one() -> None:
    app = _greeting_app()
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://agent") as client:
        first = await _greet(client)
        second = await _greet(client)
    ids = [first.headers["x-request-id"], second.headers["x-request-id"]]
    assert all(re.fullmatch(r"[0-9a-f]{32}", item) for item in ids)
    assert ids[0] != ids[1]


@pytest.mark.asyncio
async def test_an_invalid_request_id_is_replaced_and_warned_about(
    caplog: pytest.LogCaptureFixture,
) -> None:
    app = _greeting_app()
    bad = "bad id with spaces"
    with caplog.at_level(logging.WARNING, logger="finance_context_agent"):
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://agent") as client:
            response = await _greet(client, {"X-Request-Id": bad})
    assert re.fullmatch(r"[0-9a-f]{32}", response.headers["x-request-id"])
    lines = [r.getMessage() for r in caplog.records]
    assert f"request id rejected len={len(bad)}" in lines
    assert not any(bad in line for line in lines)


@pytest.mark.asyncio
async def test_every_line_of_a_turn_carries_the_request_id_and_the_next_turn_has_its_own() -> None:
    app = _greeting_app()
    sink = _Lines()
    root = logging.getLogger("finance_context_agent")
    level = root.level
    root.addHandler(sink)
    root.setLevel(logging.INFO)
    try:
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://agent") as client:
            await _greet(client, {"X-Request-Id": "turn-a"})
            await _greet(client, {"X-Request-Id": "turn-b"})
    finally:
        root.removeHandler(sink)
        root.setLevel(level)
    assert any("turn input" in line for line in sink.lines)
    assert all(("rid=turn-a " in line) != ("rid=turn-b " in line) for line in sink.lines)
    # Строки идут по ходам: пока не началась вторая серия, вторая не встречается.
    ids = [line.split("rid=", 1)[1].split(" ", 1)[0] for line in sink.lines]
    assert ids == sorted(ids)
    assert {"turn-a", "turn-b"} <= set(ids)


@pytest.mark.asyncio
async def test_the_request_id_reaches_the_analysis_service() -> None:
    seen: list[httpx.Request] = []
    analysis = metric_turn._analysis([metric_turn._ratio("2015", 1.5)])
    catalog = {
        "indicators": {
            "dscr": {"id": "dscr", "definition": "Покрытие долга", "status": "active"},
            "icr": {"id": "icr", "definition": "Покрытие процентов", "status": "active"},
        }
    }

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        path = request.url.path
        if path == "/v1/capabilities":
            return httpx.Response(200, json={"metrics": ["dscr", "icr"]})
        if path == "/v1/metrics":
            return httpx.Response(200, json=catalog)
        return httpx.Response(200, json=analysis)

    fas = FasClient("http://fas", client=httpx.AsyncClient(transport=httpx.MockTransport(handler)))
    registry = MemoryBookRegistry({owner_key("local", "local"): [JOB]})
    settings = Settings(_env_file=None, auth_disabled=True)
    graph = build_graph(
        FakeParser(),
        ScriptedModel(),
        InMemorySaver(),
        settings,
        registry=registry,
        ranker=metric_turn._ranker(),
        fas=fas,
    )
    app = create_app(
        settings, graph=graph, lock=MemoryThreadLock(), registry=registry, parser=FakeParser()
    )
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://agent") as client:
        response = await client.post(
            "/v1/chat/completions",
            json=_payload("Какой DSCR?"),
            headers={"X-Request-Id": "trace-9"},
        )
    assert response.status_code == 200
    assert response.headers["x-request-id"] == "trace-9"
    assert {r.url.path for r in seen} >= {"/v1/capabilities", "/v1/metrics"}
    assert [r.headers.get("x-request-id") for r in seen] == ["trace-9"] * len(seen)


@pytest.mark.asyncio
async def test_every_kind_of_answer_has_the_request_id(caplog: pytest.LogCaptureFixture) -> None:
    parser = FakeParser()
    _ready(parser)
    settings = _auth_settings()
    app, _graph = _app(parser, ScriptedModel(), settings)

    @app.get("/boom")
    async def boom() -> None:
        raise RuntimeError("секретное тело ответа")

    sink = _Lines()
    root = logging.getLogger("finance_context_agent")
    level = root.level
    root.addHandler(sink)
    root.setLevel(logging.INFO)
    try:
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://agent") as client:
            denied = await client.post(
                "/v1/chat/completions", json=_payload("Привет"), headers={"X-Request-Id": "r-401"}
            )
            broken = await client.post(
                "/v1/chat/completions",
                content=b"{not json",
                headers={**_bearer(KEY_OWUI), "X-Request-Id": "r-422"},
            )
            crashed = await client.get("/boom", headers={"X-Request-Id": "r-500"})
    finally:
        root.removeHandler(sink)
        root.setLevel(level)
    assert (denied.status_code, denied.headers["x-request-id"]) == (401, "r-401")
    assert (broken.status_code, broken.headers["x-request-id"]) == (422, "r-422")
    assert (crashed.status_code, crashed.headers["x-request-id"]) == (500, "r-500")
    assert crashed.json() == {"error": "internal"}
    failed = [line for line in sink.lines if "request failed" in line]
    assert failed == ["ERROR rid=r-500 request failed rid=r-500 error=RuntimeError"]
    assert "секретное" not in " ".join(sink.lines)
    # После запроса id сброшен.
    assert current_request_id() is None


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


KEY_OWUI = "owui-secret"
KEY_LC = "lc-secret"


def _auth_settings(**extra) -> Settings:
    return Settings(
        _env_file=None,
        client_key_openwebui=KEY_OWUI,
        client_key_librechat=KEY_LC,
        **extra,
    )


def _bearer(key: str, user: str | None = "alice") -> dict[str, str]:
    headers = {"Authorization": f"Bearer {key}"}
    if user is not None:
        headers["X-User-Id"] = user
    return headers


def _chat(client: AsyncClient, headers: dict[str, str], **extra):
    return client.post(
        "/v1/chat/completions", json=_payload(MODEL_QUESTION, **extra), headers=headers
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "headers",
    [
        {"X-User-Id": "alice"},
        {"Authorization": "Bearer wrong", "X-User-Id": "alice"},
        {"Authorization": KEY_OWUI, "X-User-Id": "alice"},
        {"Authorization": "Bearer ", "X-User-Id": "alice"},
    ],
)
async def test_chat_without_a_valid_key_is_401(headers: dict[str, str]) -> None:
    app, _graph = _app(FakeParser(), ScriptedModel(), _auth_settings())
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://agent") as client:
        response = await _chat(client, headers)
    assert response.status_code == 401
    assert response.json() == {"error": "unauthorized"}


@pytest.mark.asyncio
async def test_no_configured_keys_closes_the_agent_for_everyone() -> None:
    app, _graph = _app(FakeParser(), ScriptedModel(), Settings(_env_file=None))
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://agent") as client:
        chat = await _chat(client, _bearer("", user="alice"))
        guess = await _chat(client, _bearer("x"))
        models = await client.get("/v1/models", headers={"Authorization": "Bearer "})
    assert chat.status_code == guess.status_code == models.status_code == 401


@pytest.mark.asyncio
async def test_models_need_a_key() -> None:
    app, _graph = _app(FakeParser(), ScriptedModel(), _auth_settings())
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://agent") as client:
        bare = await client.get("/v1/models")
        wrong = await client.get("/v1/models", headers={"Authorization": "Bearer nope"})
        ok = await client.get("/v1/models", headers={"Authorization": f"Bearer {KEY_LC}"})
    assert bare.status_code == 401
    assert bare.json() == {"error": "unauthorized"}
    assert wrong.status_code == 401
    assert ok.status_code == 200
    assert ok.json()["data"][0]["id"] == "finance-context-agent"


@pytest.mark.asyncio
async def test_health_probes_stay_open() -> None:
    parser = FakeParser()
    app, _graph = _app(parser, ScriptedModel(), _auth_settings())

    class _Redis:
        async def ping(self) -> bool:
            return True

    app.state.redis = _Redis()
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://agent") as client:
        health = await client.get("/healthz")
        ready = await client.get("/readyz")
    assert health.status_code == 200
    assert ready.status_code == 200


@pytest.mark.asyncio
async def test_user_header_is_required_and_checked() -> None:
    app, _graph = _app(FakeParser(), ScriptedModel(), _auth_settings())
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://agent") as client:
        missing = await _chat(client, _bearer(KEY_OWUI, user=None))
        blank = await _chat(client, _bearer(KEY_OWUI, user="  "))
        bad = await _chat(client, _bearer(KEY_OWUI, user="a b"))
        long = await _chat(client, _bearer(KEY_OWUI, user="u" * 256))
    assert missing.status_code == 400
    assert missing.json() == {"error": "user_required"}
    assert blank.json() == {"error": "user_required"}
    assert bad.status_code == 400
    assert bad.json() == {"error": "bad_user_id"}
    assert long.json() == {"error": "bad_user_id"}


@pytest.mark.asyncio
async def test_a_key_and_a_user_get_through_and_each_key_names_its_client() -> None:
    parser = FakeParser()
    _ready(parser)
    model = ScriptedModel().push_text("Здравствуйте.").push_text("Здравствуйте.")
    app, graph = _app(parser, model, _auth_settings())
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://agent") as client:
        owui = await _chat(client, _bearer(KEY_OWUI))
        librechat = await _chat(client, _bearer(KEY_LC))
    assert owui.status_code == librechat.status_code == 200
    # Клиенту отдаётся его собственный id чата, а не внутренний ключ.
    for client_name, response in (("openwebui", owui), ("librechat", librechat)):
        assert response.json()["thread_id"] == THREAD
        snap = await graph.aget_state(run_config(dialog_key(client_name, "alice", THREAD)))
        assert snap.values["question"] == MODEL_QUESTION


@pytest.mark.asyncio
async def test_auth_disabled_runs_without_headers() -> None:
    parser = FakeParser()
    _ready(parser)
    model = ScriptedModel().push_text("Здравствуйте.")
    app, _graph = _app(parser, model, Settings(_env_file=None, auth_disabled=True))
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://agent") as client:
        bare = await client.post("/v1/chat/completions", json=_payload(MODEL_QUESTION))
        bad = await _chat(client, {"X-User-Id": "a b"})
        models = await client.get("/v1/models")
    assert bare.status_code == 200
    assert bad.json() == {"error": "bad_user_id"}
    assert models.status_code == 200


@pytest.mark.asyncio
async def test_two_users_with_one_chat_id_do_not_share_a_dialog() -> None:
    parser = FakeParser()
    _ready(parser)
    model = GateModel().push_text("Здравствуйте.").push_text("Здравствуйте.")
    app, graph = _app(parser, model, _auth_settings())
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://agent") as client:
        first = asyncio.create_task(_chat(client, _bearer(KEY_OWUI, user="alice")))
        await asyncio.wait_for(model.entered.wait(), timeout=5)
        # Алиса держит блокировку: она сама получает thread_busy, а Боб с тем же id чата нет.
        same_user = await _chat(client, _bearer(KEY_OWUI, user="alice"))
        other_user = asyncio.create_task(_chat(client, _bearer(KEY_OWUI, user="bob")))
        await asyncio.sleep(0.05)
        model.release.set()
        alice = await first
        bob = await other_user
    assert same_user.status_code == 409
    assert alice.status_code == bob.status_code == 200
    for user in ("alice", "bob"):
        snap = await graph.aget_state(run_config(dialog_key("openwebui", user, THREAD)))
        assert snap.values["question"] == MODEL_QUESTION


def test_derived_id_depends_on_client_and_user() -> None:
    base = derived_thread_id("вопрос", "openwebui", "alice")
    assert _DERIVED.fullmatch(base)
    assert base == derived_thread_id("вопрос", "openwebui", "alice")
    assert base != derived_thread_id("вопрос", "librechat", "alice")
    assert base != derived_thread_id("вопрос", "openwebui", "bob")


def test_dialog_key_has_no_separator_collisions() -> None:
    assert dialog_key("a:b", "c", "d") != dialog_key("a", "b:c", "d")
    assert dialog_key("a", "b", "c:d") != dialog_key("a", "b:c", "d")
    assert dialog_key("a\0b", "c", "d") != dialog_key("a", "b\0c", "d")
    assert dialog_key("openwebui", "alice", "t") != dialog_key("librechat", "alice", "t")
    assert dialog_key("openwebui", "alice", "t") == dialog_key("openwebui", "alice", "t")


@pytest.mark.asyncio
async def test_thread_header_name_is_configurable() -> None:
    parser = FakeParser()
    _ready(parser)
    model = ScriptedModel().push_text("Здравствуйте.")
    settings = Settings(_env_file=None, auth_disabled=True, thread_header="X-Chat")
    app, _graph = _app(parser, model, settings)
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://agent") as client:
        response = await client.post(
            "/v1/chat/completions",
            headers={"X-Chat": "from-header", "X-Thread-Id": "ignored"},
            json={"messages": [{"role": "user", "content": MODEL_QUESTION}], "job_id": JOB},
        )
    assert response.json()["thread_id"] == "from-header"


@pytest.mark.asyncio
async def test_user_header_name_is_configurable() -> None:
    settings = _auth_settings(user_header="X-Forwarded-User")
    app, _graph = _app(FakeParser(), ScriptedModel(), settings)
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://agent") as client:
        response = await _chat(client, _bearer(KEY_OWUI, user="alice"))
    assert response.json() == {"error": "user_required"}


class _FailingRegistry:
    """Реестр, у которого Redis недоступен."""

    async def add(self, owner: str, job_id: str) -> None:
        raise RedisError("down")

    async def jobs(self, owner: str) -> list[str]:
        raise RedisError("down")


def _books_question(client: AsyncClient, headers: dict[str, str], **extra):
    body = {
        "model": "finance-context-agent",
        "messages": [{"role": "user", "content": "какие книги у меня есть?"}],
        "thread_id": THREAD,
    }
    body.update(extra)
    return client.post("/v1/chat/completions", json=body, headers=headers)


def _shelf_parser() -> FakeParser:
    parser = FakeParser()
    parser.jobs = [{"job_id": JOB, "source_filename": "model.xlsx"}]
    return parser


def _books_model(times: int) -> ScriptedModel:
    model = ScriptedModel()
    for _ in range(times):
        model.push_tools([{"name": "list_books", "arguments": {}}]).push_text("")
    return model


@pytest.mark.asyncio
async def test_a_job_id_puts_the_book_on_the_users_shelf_and_nobody_elses() -> None:
    registry = MemoryBookRegistry()
    model = ScriptedModel().push_text("Здравствуйте.")
    for _ in range(3):
        model.push_tools([{"name": "list_books", "arguments": {}}]).push_text("")
    app, _graph = _app(_shelf_parser(), model, _auth_settings(), registry)
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://agent") as client:
        # Алиса присылает job_id, затем спрашивает про свои книги в другом чате.
        sent = await _chat(client, _bearer(KEY_OWUI, user="alice"))
        mine = await _books_question(
            client, _bearer(KEY_OWUI, user="alice"), thread_id="another-chat"
        )
        other_user = await _books_question(client, _bearer(KEY_OWUI, user="bob"))
        other_client = await _books_question(client, _bearer(KEY_LC, user="alice"))
    assert sent.status_code == mine.status_code == 200
    assert await registry.jobs(owner_key("openwebui", "alice")) == [JOB]
    assert "model.xlsx" in mine.json()["choices"][0]["message"]["content"]
    for denied in (other_user, other_client):
        assert denied.status_code == 200
        assert denied.json()["choices"][0]["message"]["content"] == NO_BOOKS_REPLY


@pytest.mark.asyncio
async def test_open_book_does_not_open_a_foreign_book_by_its_exact_name() -> None:
    registry = MemoryBookRegistry({owner_key("openwebui", "alice"): [JOB]})
    model = (
        ScriptedModel()
        .push_tools([{"name": "open_book", "arguments": {"filename": "model.xlsx"}}])
        .push_text("Не вышло.")
    )
    app, graph = _app(_shelf_parser(), model, _auth_settings(), registry)
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://agent") as client:
        response = await _books_question(client, _bearer(KEY_OWUI, user="bob"))
    assert response.status_code == 200
    snap = await graph.aget_state(run_config(dialog_key("openwebui", "bob", THREAD)))
    assert not snap.values.get("job_id")
    assert await registry.jobs(owner_key("openwebui", "bob")) == []


@pytest.mark.asyncio
async def test_an_empty_shelf_says_so() -> None:
    app, _graph = _app(_shelf_parser(), _books_model(1), _auth_settings(), MemoryBookRegistry())
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://agent") as client:
        response = await _books_question(client, _bearer(KEY_OWUI, user="carol"))
    assert response.json()["choices"][0]["message"]["content"] == NO_BOOKS_REPLY


@pytest.mark.asyncio
async def test_a_failing_registry_is_upstream_unavailable() -> None:
    app, _graph = _app(_shelf_parser(), ScriptedModel(), _auth_settings(), _FailingRegistry())
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://agent") as client:
        response = await _chat(client, _bearer(KEY_OWUI, user="alice"))
    assert response.status_code == 503
    assert response.json() == {"error": "upstream_unavailable"}


@pytest.mark.asyncio
async def test_turn_deadline_cancels_the_graph_and_releases_the_thread(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    parser = FakeParser()
    _ready(parser)
    settings = Settings(_env_file=None, auth_disabled=True, lock_ttl_sec=1, op_wait_sec=0.2)
    app, graph = _app(parser, ScriptedModel().push_text("Ready."), settings)
    original = graph.ainvoke
    cancelled = asyncio.Event()

    async def stalled(*args, **kwargs):
        try:
            await asyncio.Event().wait()
        finally:
            cancelled.set()

    monkeypatch.setattr(graph, "ainvoke", stalled)
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://agent") as client:
        response = await asyncio.wait_for(
            client.post("/v1/chat/completions", json=_payload(MODEL_QUESTION)), 3
        )
        assert response.status_code == 503
        assert response.json()["error"] == "turn_timeout"
        assert response.headers["Retry-After"] == "1"
        assert cancelled.is_set()

        monkeypatch.setattr(graph, "ainvoke", original)
        retried = await client.post("/v1/chat/completions", json=_payload(MODEL_QUESTION))
        assert retried.status_code == 200



@pytest.mark.parametrize("user", ["alice.demo", "alice.demo@example.com"])
@pytest.mark.asyncio
async def test_gateway_user_id_preserves_dot_and_at(user: str) -> None:
    parser = FakeParser()
    _ready(parser)
    app, graph = _app(parser, ScriptedModel().push_text("OK."), _auth_settings())
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://agent") as client:
        response = await _chat(client, _bearer(KEY_OWUI, user=user))
    assert response.status_code == 200
    state = await graph.aget_state(run_config(dialog_key("openwebui", user, THREAD)))
    assert state.values["question"] == MODEL_QUESTION


@pytest.mark.asyncio
async def test_gateway_user_id_rejects_colon() -> None:
    app, _graph = _app(FakeParser(), ScriptedModel(), _auth_settings())
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://agent") as client:
        response = await _chat(client, _bearer(KEY_OWUI, user="alice:demo"))
    assert response.status_code == 400
    assert response.json() == {"error": "bad_user_id"}

