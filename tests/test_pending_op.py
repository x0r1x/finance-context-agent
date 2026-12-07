"""Фаза 7: pending_op, стадии, повтор, отмена и стрим."""

from __future__ import annotations

import asyncio
import json
import time

import httpx
import pytest
from httpx import ASGITransport, AsyncClient

from finance_context_agent.pending_op import (
    PENDING_KIND,
    decide_pending,
    elapsed_phrase,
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
    await graph.ainvoke(
        new_turn_input(QUESTION, JOB),
        __import__("finance_context_agent.turn", fromlist=["run_config"]).run_config("t"),
        durability="sync",
    )
    assert len(fas.ratio_calls) == 1
    assert fas.operation_gets


@pytest.mark.asyncio
async def test_stream_emits_stage_chunks_then_done() -> None:
    """httpx ASGITransport отдаёт тело целиком, поэтому второй запрос шлём из ASGI send."""
    from tests.fakes import ScriptedModel
    from tests.test_file_intake import KEY_LC, _bearer

    parser = FakeParser()
    parser.upload_ids = {"book.xlsx": "job-slow"}
    parser.upload_status = "queued"
    parser.status_script = ["running"]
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
    contents = [
        frame["choices"][0]["delta"].get("content")
        for frame in frames
        if frame["choices"][0]["delta"].get("content")
    ]
    assert len(contents) >= 2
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
