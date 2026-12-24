"""Фаза 7: pending_op, стадии, повтор, отмена и стрим."""

from __future__ import annotations

import asyncio
import json
import time

import httpx
import pytest
from httpx import ASGITransport, AsyncClient

from finance_context_agent.api.routes.chat import _relay
from finance_context_agent.clients.lock import MemoryThreadLock
from finance_context_agent.clients.parser import ParserError
from finance_context_agent.pending_op import (
    PENDING_KIND,
    decide_pending,
    elapsed_phrase,
    end_marker,
    expired,
    follow_sse,
    make_op,
    stage_phrase,
    still_working_text,
)
from finance_context_agent.routing import KIND_CRITERIA
from finance_context_agent.turn import new_turn_input
from tests.fakes import FakeParser
from tests.test_api import THREAD, _app
from tests.test_file_intake import _part, _reply, _send, _settings, _with_file
from tests.test_metric_turn import JOB, QUESTION, _analysis, _fas, _graph, _ranker, _ratio, _turn


def test_stage_table_and_unknown_stage_and_elapsed_minutes() -> None:
    assert stage_phrase("queued") == "в очереди на разбор"
    assert stage_phrase("parse") == stage_phrase("running") == "читаю файл"
    assert stage_phrase("layout") == "разбираю листы и таблицы"
    assert stage_phrase("relations") == stage_phrase("graph") == "связываю формулы"
    assert stage_phrase("build") == "собираю книгу"
    assert stage_phrase("compile") == stage_phrase("render") == "собираю книгу"
    assert stage_phrase("done") == "книга готова"
    assert stage_phrase("failed") == "разбор не удался"
    assert stage_phrase("mystery") is None
    started = 1_000.0
    assert elapsed_phrase(started, now=started) == "только что"
    assert "минуту" not in elapsed_phrase(started, now=started)
    assert elapsed_phrase(started, now=started + 125) == "прошло 2 мин"
    text = still_working_text("mystery", started, kind="book_build", now=started)
    assert text == "ещё считаю, только что"
    assert "через минуту" not in text
    assert "читаю файл" not in still_working_text("running", started, kind="analysis", now=started)
    assert expired(make_op("analysis", job_id="j", started_at=0), 86400, now=86400) is False
    assert expired(make_op("analysis", job_id="j", started_at=0), 86400, now=86401) is True


def test_new_turn_keeps_pending_op() -> None:
    payload = new_turn_input("вопрос")
    assert "pending_op" not in payload
    assert payload["pending_view"] == {}


def test_pending_criterion_is_absent_without_an_op() -> None:
    assert PENDING_KIND not in KIND_CRITERIA
    decision = decide_pending(
        {},
        {},
        "ну что",
        book_name="",
        job_id="",
        router_kind=None,
        router_on=True,
    )
    assert decision.stop is False
    assert decision.line == ""


@pytest.mark.asyncio
async def test_a_job_slower_than_op_wait_says_still_working_releases_the_lock_and_stores_pending_op(
    caplog: pytest.LogCaptureFixture,
) -> None:
    from tests.fakes import ScriptedModel
    from tests.test_file_intake import KEY_LC, _bearer, _state

    parser = FakeParser()
    parser.upload_ids = {"book.xlsx": "job-slow"}
    parser.upload_status = "queued"
    parser.status_script = ["running"]
    app, graph = _app(parser, ScriptedModel().push_text("Хорошо."), _settings())
    caplog.set_level("INFO", logger="finance_context_agent.graph")
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://agent") as client:
        response = await _send(
            client, _with_file("Какой DSCR?", _part("book.xlsx")), _bearer(KEY_LC)
        )
        again = await _send(client, "ещё", _bearer(KEY_LC))
    assert response.status_code == 200
    assert "ещё считаю" in _reply(response)
    assert "читаю файл" in _reply(response)
    assert "через минуту" not in _reply(response)
    assert again.status_code == 200
    values = await _state(graph, "librechat", "alice")
    op = values["pending_op"]
    assert op["kind"] == "book_build"
    assert op["job_id"] == "job-slow"
    assert op["op_id"] == ""
    assert op["for_question"]
    assert not values.get("job_id")
    assert "pending_op created" in caplog.text
    assert "for_question" not in caplog.text.split("pending_op created", 1)[-1].splitlines()[0]


@pytest.mark.asyncio
async def test_degraded_and_needs_input_bind_the_book() -> None:
    from tests.fakes import ScriptedModel
    from tests.test_file_intake import KEY_LC, _bearer, _parser, _state

    for final in ("degraded", "needs_input"):
        parser = _parser(**{"book.xlsx": "job-ready"})
        parser.upload_status = "queued"
        parser.status_script = ["running", final]
        app, graph = _app(parser, ScriptedModel().push_text("Готово."), _settings())
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://agent") as client:
            response = await _send(
                client, _with_file("Привет", _part("book.xlsx")), _bearer(KEY_LC)
            )
        assert response.status_code == 200
        values = await _state(graph, "librechat", "alice")
        assert values.get("job_id") == "job-ready"
        assert "Парсер не смог разобрать" not in _reply(response)
        codes = [item.get("code") for item in response.json()["warnings"]]
        assert final in codes


@pytest.mark.asyncio
async def test_a_ratios_202_past_op_wait_stores_analysis() -> None:
    fas = _fas(_analysis([_ratio("2015", 1.5)]))
    fas.hold_op = True
    graph = _graph(fas, _ranker())
    snap = await _turn(graph, QUESTION)
    text = snap.values["draft"] + "\n" + str(snap.values.get("unmet_note") or "")
    assert "ещё считаю" in text
    assert "через минуту" not in text
    assert snap.values["pending_op"]["kind"] == "analysis"
    assert snap.values["pending_op"]["op_id"] == "op-1"
    assert snap.values["pending_op"]["for_question"] == QUESTION
    assert len(fas.ratio_calls) == 1


@pytest.mark.asyncio
async def test_the_same_question_does_not_post_a_second_analysis() -> None:
    fas = _fas(_analysis([_ratio("2015", 1.5)]))
    fas.hold_op = True
    graph = _graph(fas, _ranker())
    await _turn(graph, QUESTION)
    response = await graph.ainvoke(
        new_turn_input(QUESTION, JOB),
        __import__("finance_context_agent.turn", fromlist=["run_config"]).run_config("t"),
        durability="sync",
    )
    assert len(fas.ratio_calls) == 1
    assert fas.operation_gets
    assert response["satisfactory"] is False
    assert "fas_pending:dscr" in response["gaps"]


@pytest.mark.asyncio
async def test_stream_emits_stage_chunks_then_done() -> None:
    """httpx ASGITransport отдаёт тело целиком, поэтому второй запрос шлём из ASGI send."""
    from tests.fakes import ScriptedModel
    from tests.test_file_intake import KEY_LC, _bearer

    parser = FakeParser()
    parser.upload_ids = {"book.xlsx": "job-slow"}
    parser.upload_status = "running"
    parser.status_script = ["layout", "running"]
    parser.gate = asyncio.Event()
    app, _graph = _app(parser, ScriptedModel().push_text("Хорошо."), _settings(op_wait_sec=2))
    body_json = json.dumps(
        {
            "stream": True,
            "model": "finance-context-agent",
            "messages": [
                {"role": "user", "content": _with_file("Какой DSCR?", _part("book.xlsx"))}
            ],
            "thread_id": THREAD,
        }
    ).encode()
    headers = _bearer(KEY_LC)
    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": "POST",
        "scheme": "http",
        "path": "/v1/chat/completions",
        "raw_path": b"/v1/chat/completions",
        "query_string": b"",
        "headers": [(key.lower().encode(), value.encode()) for key, value in headers.items()]
        + [(b"content-type", b"application/json")],
        "client": ("127.0.0.1", 123),
        "server": ("test", 80),
    }
    chunks: list[bytes] = []
    busy_status = 0
    done = asyncio.Event()
    received = False

    async def receive() -> dict:
        nonlocal received
        if received:
            await done.wait()
            return {"type": "http.disconnect"}
        received = True
        return {"type": "http.request", "body": body_json, "more_body": False}

    async def send(message: dict) -> None:
        nonlocal busy_status
        if message["type"] == "http.response.body" and not message.get("more_body", False):
            done.set()
        if message["type"] != "http.response.body":
            return
        if message.get("body"):
            chunks.append(message["body"])
        if busy_status == 0 and chunks:
            transport = ASGITransport(app=app)
            async with AsyncClient(transport=transport, base_url="http://agent") as client:
                busy = await client.post(
                    "/v1/chat/completions",
                    json={
                        "model": "finance-context-agent",
                        "messages": [{"role": "user", "content": "ещё"}],
                        "thread_id": THREAD,
                    },
                    headers=headers,
                )
            busy_status = busy.status_code
            parser.gate.set()

    await app(scope, receive, send)
    body = b"".join(chunks).decode()
    assert busy_status == 409
    frames = [
        json.loads(line.removeprefix("data: "))
        for line in body.splitlines()
        if line.startswith("data: ") and line != "data: [DONE]"
    ]
    deltas = [frame["choices"][0]["delta"] for frame in frames]
    progress = [d["reasoning_content"] for d in deltas if d.get("reasoning_content")]
    contents = [d["content"] for d in deltas if d.get("content")]
    # Ход работы - отдельным полем, текст ответа - одним кадром без повтора хода.
    assert len(progress) >= 1 and len(contents) == 1
    assert "разбираю листы" in "".join(progress + contents)
    assert body.rstrip().endswith("data: [DONE]")
    assert frames[-1]["choices"][0]["finish_reason"] == "stop"
    assert "через минуту" not in body
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://agent") as client:
        free = await client.post(
            "/v1/chat/completions",
            json={
                "model": "finance-context-agent",
                "messages": [{"role": "user", "content": "ещё"}],
                "thread_id": THREAD,
            },
            headers=headers,
        )
    assert free.status_code != 409


@pytest.mark.asyncio
async def test_a_dropped_stream_cancels_the_producer_before_the_lock_is_free() -> None:
    """Обрыв SSE отменяет ход. Второй запрос не входит, пока первый ещё пишет."""
    from tests.fakes import ScriptedModel
    from tests.test_file_intake import KEY_LC, _bearer, _state

    parser = FakeParser()
    parser.upload_ids = {"book.xlsx": "job-slow"}
    parser.upload_status = "running"
    parser.status_script = ["running"]
    inside = False
    cancelled = False
    real_get = parser.get_job

    async def blocked_get(job_id: str) -> dict:
        nonlocal inside, cancelled
        inside = True
        try:
            await asyncio.Event().wait()
            return await real_get(job_id)
        except asyncio.CancelledError:
            cancelled = True
            raise
        finally:
            inside = False

    parser.get_job = blocked_get  # type: ignore[method-assign]
    app, _graph = _app(parser, ScriptedModel(), _settings(op_wait_sec=30, lock_ttl_sec=60))
    body_json = json.dumps(
        {
            "stream": True,
            "model": "finance-context-agent",
            "messages": [
                {"role": "user", "content": _with_file("Какой DSCR?", _part("book.xlsx"))}
            ],
            "thread_id": THREAD,
        }
    ).encode()
    headers = _bearer(KEY_LC)
    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": "POST",
        "scheme": "http",
        "path": "/v1/chat/completions",
        "raw_path": b"/v1/chat/completions",
        "query_string": b"",
        "headers": [(key.lower().encode(), value.encode()) for key, value in headers.items()]
        + [(b"content-type", b"application/json")],
        "client": ("127.0.0.1", 123),
        "server": ("test", 80),
    }
    drop = asyncio.Event()
    received = False

    async def receive() -> dict:
        nonlocal received
        if received:
            await drop.wait()
            return {"type": "http.disconnect"}
        received = True
        return {"type": "http.request", "body": body_json, "more_body": False}

    async def send(_message: dict) -> None:
        return None

    async def watcher() -> None:
        while not inside:
            await asyncio.sleep(0.01)
        drop.set()

    await asyncio.wait_for(asyncio.gather(app(scope, receive, send), watcher()), 5)
    assert cancelled
    assert not inside
    stored = (await _state(_graph, "librechat", "alice"))["pending_op"]
    assert stored["job_id"] == "job-slow"
    assert stored["for_question"] == "Какой DSCR?"
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://agent") as client:
        free = await client.post(
            "/v1/chat/completions",
            json={
                "model": "finance-context-agent",
                "messages": [{"role": "user", "content": "ещё"}],
                "thread_id": THREAD,
            },
            headers=headers,
        )
    assert free.status_code != 409


@pytest.mark.asyncio
async def test_a_stream_stops_at_the_lock_deadline() -> None:
    """Поток не живёт дольше срока блокировки: после дедлайна чат снова свободен."""
    from tests.fakes import ScriptedModel
    from tests.test_file_intake import KEY_LC, _bearer

    parser = FakeParser()
    parser.upload_ids = {"book.xlsx": "job-slow"}
    parser.upload_status = "running"
    parser.status_script = ["running"]
    parser.gate = asyncio.Event()
    app, _graph = _app(
        parser, ScriptedModel(), _settings(op_wait_sec=0.2, lock_ttl_sec=1)
    )
    headers = _bearer(KEY_LC)
    started = time.monotonic()
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://agent") as client:
        response = await client.post(
            "/v1/chat/completions",
            json={
                "stream": True,
                "model": "finance-context-agent",
                "messages": [
                    {"role": "user", "content": _with_file("Какой DSCR?", _part("book.xlsx"))}
                ],
                "thread_id": THREAD,
            },
            headers=headers,
        )
    assert time.monotonic() - started < 2
    assert response.status_code == 200
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://agent") as client:
        free = await client.post(
            "/v1/chat/completions",
            json={
                "model": "finance-context-agent",
                "messages": [{"role": "user", "content": "ещё"}],
                "thread_id": THREAD,
            },
            headers=headers,
        )
    assert free.status_code != 409


@pytest.mark.asyncio
async def test_a_timeout_before_the_first_frame_stops_the_producer_before_unlock() -> None:
    """Дедлайн до первого кадра не отдаёт чат, пока ход ещё внутри create_job."""
    from tests.fakes import ScriptedModel
    from tests.test_file_intake import KEY_LC, _bearer

    parser = FakeParser()
    inside = False

    class WatchingLock(MemoryThreadLock):
        def __init__(self) -> None:
            super().__init__()
            self.released_while_inside = False

        async def release(self, thread_id: str, token: str) -> None:
            if inside:
                self.released_while_inside = True
            await super().release(thread_id, token)

    async def blocked_create(_filename: str, _data: bytes) -> dict:
        nonlocal inside
        inside = True
        try:
            await asyncio.Event().wait()
        finally:
            inside = False
        return {"job_id": "job-slow", "status": "running"}

    parser.create_job = blocked_create  # type: ignore[method-assign]
    app, _graph = _app(
        parser, ScriptedModel().push_text("Хорошо."), _settings(op_wait_sec=0.2, lock_ttl_sec=1)
    )
    watch = WatchingLock()
    app.state.lock = watch
    headers = _bearer(KEY_LC)
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://agent") as client:
        response = await client.post(
            "/v1/chat/completions",
            json={
                "stream": True,
                "model": "finance-context-agent",
                "messages": [
                    {"role": "user", "content": _with_file("Какой DSCR?", _part("book.xlsx"))}
                ],
                "thread_id": THREAD,
            },
            headers=headers,
        )
        follow = await client.post(
            "/v1/chat/completions",
            json={
                "model": "finance-context-agent",
                "messages": [{"role": "user", "content": "ещё"}],
                "thread_id": THREAD,
            },
            headers=headers,
        )
    assert response.status_code == 503
    assert response.json()["error"] == "turn_timeout"
    assert not watch.released_while_inside
    assert not inside
    assert follow.status_code != 409


@pytest.mark.asyncio
async def test_an_upstream_error_after_progress_is_an_sse_error() -> None:
    """Ошибка после первого кадра остаётся кадром ошибки, а не тихим [DONE]."""
    from tests.fakes import ScriptedModel
    from tests.test_file_intake import KEY_LC, _bearer

    parser = FakeParser()
    parser.upload_ids = {"book.xlsx": "job-slow"}
    parser.upload_status = "running"

    async def broken_get(_job_id: str) -> dict:
        # 5xx здесь переживается повтором: ошибкой кадра кончает отказ, который не пройдёт.
        raise ParserError(401, "unauthorized")

    parser.get_job = broken_get  # type: ignore[method-assign]
    app, _graph = _app(parser, ScriptedModel(), _settings())
    headers = _bearer(KEY_LC)
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://agent") as client:
        response = await client.post(
            "/v1/chat/completions",
            json={
                "stream": True,
                "model": "finance-context-agent",
                "messages": [
                    {"role": "user", "content": _with_file("Какой DSCR?", _part("book.xlsx"))}
                ],
                "thread_id": THREAD,
            },
            headers=headers,
        )
    body = response.text
    assert response.status_code == 200
    assert "читаю файл" in body
    assert '"error": "upstream_unavailable"' in body
    assert "[DONE]" not in body


@pytest.mark.asyncio
async def test_a_timeout_after_progress_is_an_sse_error(monkeypatch) -> None:
    """Таймаут после первого кадра не закрывает поток как успешный [DONE]."""
    from finance_context_agent.api.routes import chat
    from tests.fakes import ScriptedModel
    from tests.test_file_intake import KEY_LC, _bearer

    parser = FakeParser()
    parser.upload_ids = {"book.xlsx": "job-slow"}
    parser.upload_status = "running"
    parser.gate = asyncio.Event()
    async def blocked_checkpoint(*args, **kwargs):
        await asyncio.Event().wait()

    monkeypatch.setattr(chat, "_store_pending", blocked_checkpoint)
    app, _graph = _app(
        parser, ScriptedModel(), _settings(op_wait_sec=0.2, lock_ttl_sec=1)
    )
    headers = _bearer(KEY_LC)
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://agent") as client:
        response = await client.post(
            "/v1/chat/completions",
            json={
                "stream": True,
                "model": "finance-context-agent",
                "messages": [
                    {"role": "user", "content": _with_file("Какой DSCR?", _part("book.xlsx"))}
                ],
                "thread_id": THREAD,
            },
            headers=headers,
        )
    body = response.text
    assert response.status_code == 200
    assert "читаю файл" in body
    assert '"error": "turn_timeout"' in body
    assert "[DONE]" not in body


@pytest.mark.asyncio
async def test_binding_a_new_book_keeps_the_previous_analysis_retrievable() -> None:
    from tests.fakes import ScriptedModel
    from tests.test_file_intake import KEY_LC, _bearer, _parser, _state

    parser = _parser(**{"b.xlsx": "job-b"})
    app, graph = _app(parser, ScriptedModel(), _settings())
    from finance_context_agent.session import dialog_key
    from finance_context_agent.turn import run_config

    config = run_config(dialog_key("librechat", "alice", THREAD))
    await graph.aupdate_state(
        config,
        {
            "pending_op": make_op(
                "analysis",
                job_id="job-a",
                op_id="op-a",
                started_at=time.time(),
                for_question="Какой DSCR?",
            ),
            "job_id": "job-a",
            "book_name": "a.xlsx",
        },
        as_node="check",
    )
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://agent") as client:
        response = await _send(client, _with_file("", _part("b.xlsx")), _bearer(KEY_LC))
    assert response.status_code == 200
    values = await _state(graph, "librechat", "alice")
    assert values.get("job_id") == "job-b"
    assert values["pending_op"]["job_id"] == "job-a"
    assert values["pending_op"]["op_id"] == "op-a"


@pytest.mark.asyncio
async def test_rebinding_the_current_book_closes_its_build(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Пустой next и та же книга не оставляют book_build этой джобы."""
    from tests.fakes import ScriptedModel
    from tests.test_file_intake import KEY_LC, _bearer, _parser, _state

    parser = _parser(**{"b.xlsx": "job-b"})
    app, graph = _app(parser, ScriptedModel(), _settings())
    caplog.set_level("INFO", logger="finance_context_agent.graph")
    from finance_context_agent.session import dialog_key
    from finance_context_agent.turn import run_config

    config = run_config(dialog_key("librechat", "alice", THREAD))
    await graph.aupdate_state(
        config,
        {
            "pending_op": make_op("book_build", job_id="job-b", started_at=time.time()),
            "job_id": "job-b",
            "book_name": "b.xlsx",
        },
        as_node="check",
    )
    snapshot = await graph.aget_state(config)
    assert not tuple(getattr(snapshot, "next", ()) or ())
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://agent") as client:
        response = await _send(client, _with_file("", _part("b.xlsx")), _bearer(KEY_LC))
    assert response.status_code == 200
    values = await _state(graph, "librechat", "alice")
    assert values.get("job_id") == "job-b"
    assert not values.get("pending_op")
    assert "pending_op closed" in caplog.text
    assert "status=succeeded" in caplog.text


@pytest.mark.asyncio
async def test_sse_resumes_with_last_event_id_and_stops_at_the_deadline() -> None:
    calls: list[str] = []

    async def open_stream(last_id: str):
        calls.append(last_id)
        if not last_id:
            yield "id: 7"
            yield 'data: {"stage": "parse"}'
            raise httpx.ReadError("drop")
        yield "id: 8"
        yield "event: done"
        yield 'data: {"stage": "done"}'

    found = []
    async for item in follow_sse(open_stream, time.monotonic() + 1):
        found.append(item)
    assert calls == ["", "7"]
    assert found[0][0] == "7"
    assert found[-1][0] == "8"

    async def stuck(last_id: str):
        yield "id: 1"
        await asyncio.sleep(5)
        yield "data: late"

    started = time.monotonic()
    async for _item in follow_sse(stuck, started + 0.05):
        pass
    assert time.monotonic() - started < 1


def test_a_finished_load_is_not_reported_as_a_finished_calculation() -> None:
    decision = decide_pending(
        make_op("fas_load", job_id="job-1", op_id="op-1", started_at=1.0),
        {"status": "succeeded"},
        "",
        book_name="Книга",
        job_id="job-1",
        router_kind=None,
        router_on=False,
    )
    assert decision.clear is False
    assert "Расчёт готов" not in decision.line


@pytest.mark.asyncio
async def test_router_pending_fetches_a_ready_analysis_with_the_stored_key() -> None:
    from langgraph.checkpoint.memory import InMemorySaver

    from finance_context_agent.clients.registry import MemoryBookRegistry, owner_key
    from finance_context_agent.graph import build_graph
    from finance_context_agent.settings import Settings
    from finance_context_agent.turn import run_config
    from tests.fakes import FakeRanker, ScriptedModel

    fas = _fas(_analysis([_ratio("2015", 1.5)]))
    fas.op_status = "succeeded"
    ranker = FakeRanker().push("books", {"books": 0.95, "other": 0.01}).push_route(
        "pending",
        kind_probabilities={"pending": 0.9, "other": 0.05, "metric": 0.05},
        metric="dscr",
        loop=False,
    ).push_metric("dscr", {"dscr": 0.9, "icr": 0.05})
    parser = FakeParser()
    registry = MemoryBookRegistry({owner_key("local", "local"): [JOB]})
    graph = build_graph(
        parser,
        ScriptedModel(),
        InMemorySaver(),
        Settings(_env_file=None, router_enabled=True),
        registry=registry,
        ranker=ranker,
        fas=fas,
    )
    stored = make_op(
        "analysis",
        job_id=JOB,
        op_id="op-1",
        started_at=time.time(),
        idempotency_key="stored-key",
        for_question=QUESTION,
    )
    config = run_config("t")
    await graph.aupdate_state(
        config,
        {"pending_op": stored, "job_id": JOB, "book_name": "book"},
        as_node="check",
    )
    await graph.ainvoke(new_turn_input("ну что, посчитал?", JOB), config, durability="sync")
    state = await graph.aget_state(config)
    assert fas.ratio_calls
    assert fas.ratio_calls[-1]["key"] == "stored-key"
    draft = str(state.values.get("draft") or "")
    assert "1,5" in draft or "1.5" in draft
    assert state.values.get("pending_op") in ({}, None)


@pytest.mark.asyncio
async def test_a_ready_book_keeps_its_full_name() -> None:
    from finance_context_agent.turn import run_config

    title = "Модель готова v2.xlsx"
    parser = FakeParser()
    graph = _graph(None, None, parser=parser)
    config = run_config("t")
    stored = make_op("book_build", job_id=JOB, started_at=time.time())
    await graph.aupdate_state(
        config,
        {"pending_op": stored, "job_id": JOB, "book_name": title},
        as_node="check",
    )
    await graph.ainvoke(new_turn_input("", JOB), config, durability="sync")
    state = await graph.aget_state(config)
    assert state.values.get("book_name") == title


def test_router_off_does_not_deliver_a_ready_book_for_a_question() -> None:
    op = make_op("book_build", job_id="job", started_at=time.time())
    decision = decide_pending(
        op,
        {"status": "succeeded", "stage": "done", "body": {}},
        "Какой DSCR?",
        book_name="book.xlsx",
        job_id="job",
        router_kind=None,
        router_on=False,
    )
    assert decision.stop is False
    assert "спросите о ней" in decision.line
    assert decision.log_extra.get("reason") == "router_off"
    empty = decide_pending(
        op,
        {"status": "succeeded", "stage": "done", "body": {}},
        "  ",
        book_name="book.xlsx",
        job_id="job",
        router_kind=None,
        router_on=False,
    )
    assert empty.stop is True
    assert empty.clear is True
    assert "готова" in empty.line


@pytest.mark.asyncio
async def test_cancel_posts_once_after_confirm_and_refuse_leaves_the_op() -> None:
    fas = _fas(_analysis([_ratio("2015", 1.5)]))
    fas.hold_op = True
    graph = _graph(fas, _ranker(), parser=FakeParser())
    await _turn(graph, QUESTION)
    # Подтверждение — пауза pending_cancel. Вид pending её открывает; здесь проверяем POST.
    from finance_context_agent.pending_op import PENDING_CANCEL
    from finance_context_agent.turn import run_config

    config = run_config("t")
    await graph.aupdate_state(
        config,
        {
            "ask": {"kind": PENDING_CANCEL, "options": [{"n": 1}, {"n": 2}]},
            "user_question": "Отменить расчёт?",
        },
        as_node="model",
    )
    await graph.ainvoke(None, config, durability="sync")
    # interrupt ждёт ответ. Второй вызов с текстом «2» — отказ.
    from langgraph.types import Command

    await graph.ainvoke(Command(resume="2"), config, durability="sync")
    snap = await graph.aget_state(config)
    assert snap.values["pending_op"]["op_id"] == "op-1"
    assert fas.cancel_calls == []
    await graph.aupdate_state(
        config,
        {
            "ask": {"kind": PENDING_CANCEL, "options": [{"n": 1}, {"n": 2}]},
            "user_question": "Отменить расчёт?",
        },
        as_node="model",
    )
    await graph.ainvoke(Command(resume="1"), config, durability="sync")
    snap = await graph.aget_state(config)
    assert snap.values.get("pending_op") in ({}, None)
    assert fas.cancel_calls == ["op-1"]


@pytest.mark.parametrize(("lines", "final", "progress"), [
    (["в очереди", "в очереди", "читаю файл"], "Ответ.", "в очереди\nчитаю файл\n"),
    (["в очереди", "читаю файл", "в очереди"], "читаю файл. Книга a.", "в очереди\nчитаю файл\n"),
    (["читаю файл"], "читаю файл", "читаю файл\n"),
])
@pytest.mark.asyncio
async def test_progress_lines_do_not_stick_together_in_a_stream(
    lines: list[str], final: str, progress: str
) -> None:
    """Строки хода идут в ``reasoning_content`` без повторов, в тексте ответа только ответ."""
    async def turn() -> dict:
        return {"choices": [{"message": {"content": final}}]}

    queue: asyncio.Queue = asyncio.Queue()
    for item in [*lines[1:], end_marker()]:
        queue.put_nowait(item)
    frames = [frame async for frame in _relay(lines[0], queue, asyncio.create_task(turn()), {})]
    deltas = [
        json.loads(frame.removeprefix("data: "))["choices"][0]["delta"]
        for frame in frames
        if frame.strip() != "data: [DONE]"
    ]
    assert "".join(d.get("content", "") for d in deltas) == final
    assert "".join(d.get("reasoning_content", "") for d in deltas) == progress


@pytest.mark.parametrize(("delay", "fails", "shown", "status"), [
    (0.0, False, "Ответ.", 200),
    (0.3, False, "Ответ.", 200),
    (0.0, True, "", 503),
    (0.3, True, "", 200),
])
@pytest.mark.asyncio
async def test_a_silent_turn_says_it_is_thinking_after_a_pause(
    monkeypatch, delay: float, fails: bool, shown: str, status: int
) -> None:
    """Думает модель, строк хода нет: чат видит, что вопрос принят. Быстрый ход - без строки."""
    from finance_context_agent.api.routes import chat
    from finance_context_agent.clients.parser import ParserError
    from tests.fakes import ScriptedModel
    from tests.test_file_intake import KEY_LC, _bearer

    async def turn(*_args, **_kwargs) -> dict:
        await asyncio.sleep(delay)
        if fails:
            raise ParserError(502, "boom")
        return chat.message_completion("Ответ.", thread_id=THREAD)

    monkeypatch.setattr(chat, "_run_locked", turn)
    monkeypatch.setattr(chat, "_THINKING_AFTER_SEC", 0.1)
    app, _graph = _app(FakeParser(), ScriptedModel(), _settings())
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://agent") as client:
        response = await client.post(
            "/v1/chat/completions",
            json={
                "stream": True, "model": "finance-context-agent", "thread_id": THREAD,
                "messages": [{"role": "user", "content": "Какой DSCR?"}],
            },
            headers=_bearer(KEY_LC),
        )
    assert response.status_code == status
    if status != 200:
        assert response.json()["error"] == "upstream_unavailable"
        return
    frames = [json.loads(line[6:]) for line in response.text.splitlines()
              if line.startswith("data: ") and "[DONE]" not in line]
    texts = [f["choices"][0]["delta"].get("content", "") for f in frames if f.get("choices")]
    assert "".join(texts) == (chat._FAILURE_TEXTS["upstream_unavailable"] if fails else shown)
    thinking = [
        f["choices"][0]["delta"].get("reasoning_content", "") for f in frames if f.get("choices")
    ]
    assert ("Думаю над ответом…" in "".join(thinking)) is (delay > 0.1)
    assert ("[DONE]" in response.text) is not fails
    assert any(f.get("error") == "upstream_unavailable" for f in frames) is fails


@pytest.mark.parametrize(("age", "status"), [(1.0, "queued"), (900.0, "not_found")])
async def test_a_young_build_the_parser_does_not_see_yet_is_still_running(
    age: float, status: str
) -> None:
    from finance_context_agent.clients.parser import ParserError
    from finance_context_agent.pending_op import load_pending_view

    class Parser:
        async def get_job(self, job_id: str) -> dict:
            raise ParserError(404, "not_found")

    op = {"kind": "book_build", "job_id": "j", "started_at": 1000.0 - age}
    view = await load_pending_view(
        op, parser=Parser(), fas=None, user="u", ttl_sec=86400, now=1000.0
    )
    assert view["status"] == status
