import asyncio
import json
import socket
from types import SimpleNamespace

import httpx
import pytest
import uvicorn
from langgraph.types import Command

from finance_context_agent.api.auth import Identity
from finance_context_agent.api.routes import chat
from finance_context_agent.clients.fas import FasClient, FasError, FasOperationHeld
from finance_context_agent.clients.lock import MemoryThreadLock
from finance_context_agent.pending_op import (
    PENDING_CANCEL,
    PENDING_KIND,
    decide_pending,
    follow_sse,
    make_op,
    note_progress,
)
from finance_context_agent.session import message_completion
from finance_context_agent.settings import Settings
from finance_context_agent.turn import new_turn_input, run_config
from tests.fakes import FakeParser, ScriptedModel
from tests.test_api import THREAD, _app, _payload
from tests.test_metric_turn import BOOKS, QUESTION, _analysis, _fas, _graph, _ranker, _ratio, _turn


def _request():
    return SimpleNamespace(app=SimpleNamespace(state=SimpleNamespace(
        settings=SimpleNamespace(lock_ttl_sec=1),
        lock=MemoryThreadLock(),
    )))


async def _stream(monkeypatch, producer):
    seen = []
    done = asyncio.Event()

    async def wrapped(*args, **kwargs):
        seen.append(asyncio.current_task())
        try:
            return await producer()
        finally:
            done.set()

    monkeypatch.setattr(chat, "_run_locked", wrapped)
    request = _request()
    response = await chat._run(
        request, identity=Identity("local", "alice"), chat_id="thread",
        job_id=None, text="Проверка", derived=False, follow_up=False, stream=True,
    )
    return request.app.state.lock, response.body_iterator, seen[0], done


async def test_progress_does_not_remove_the_turn_deadline(monkeypatch):
    async def producer():
        note_progress("Считаю.")
        await asyncio.sleep(1.2)
        return message_completion("Готово.", thread_id="thread")

    _lock, body, task, _done = await _stream(monkeypatch, producer)
    try:
        assert "Считаю" in await anext(body)
        finished, _ = await asyncio.wait({task}, timeout=1.05)
        assert finished, "Работа продолжилась после дедлайна хода"
    finally:
        if not task.done():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
        await body.aclose()


async def test_disconnect_cannot_release_the_lock_while_producer_runs(monkeypatch):
    gate = asyncio.Event()
    cleaning_up = asyncio.Event()

    async def producer():
        note_progress("Считаю.")
        try:
            await asyncio.Event().wait()
        finally:
            cleaning_up.set()
            await gate.wait()

    lock, body, task, _done = await _stream(monkeypatch, producer)
    key = chat.dialog_key("local", "alice", "thread")
    try:
        await anext(body)
        close = asyncio.create_task(body.aclose())
        await asyncio.wait_for(cleaning_up.wait(), 1)
        assert not task.done()
        assert await lock.acquire(key) is None
        gate.set()
        await asyncio.wait_for(close, 1)
        assert task.cancelled()
        assert await lock.acquire(key) is not None
    finally:
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)


async def test_send_disconnect_stops_the_turn_before_releasing_its_lock(monkeypatch):
    async def producer():
        note_progress("Считаю.")
        await asyncio.Event().wait()

    lock, body, task, done = await _stream(monkeypatch, producer)
    response = chat._TurnStreamResponse(body, task)
    first_chunk = asyncio.Event()

    async def receive():
        await first_chunk.wait()
        return {"type": "http.disconnect"}

    async def send(message):
        if message.get("body"):
            first_chunk.set()
            await asyncio.Event().wait()

    try:
        scope = {"type": "http", "asgi": {"spec_version": "2.3"}}
        await asyncio.wait_for(response(scope, receive, send), 1)
        assert done.is_set()
        assert task.cancelled()
        assert await lock.acquire(chat.dialog_key("local", "alice", "thread")) is not None
    finally:
        if not task.done():
            task.cancel()
            await asyncio.gather(task, return_exceptions=True)
        await body.aclose()


async def test_dependency_failure_after_progress_gets_a_terminal_frame(monkeypatch):
    async def producer():
        note_progress("Считаю.")
        raise httpx.ReadTimeout("fake")

    _lock, body, _task, _done = await _stream(monkeypatch, producer)
    assert "Считаю" in await anext(body)
    tail = [part async for part in body]
    assert '"error": "upstream_unavailable"' in "".join(tail)
    assert not any("[DONE]" in part for part in tail)


async def test_eof_in_running_sse_reconnects_with_last_delivered_id():
    calls = []

    async def source(last):
        calls.append(last)
        if not last:
            yield "id: 42"
            yield 'data: {"status": "running"}'
        else:
            yield "id: 43"
            yield 'data: {"status": "succeeded"}'

    collected = []
    async for event_id, payload in follow_sse(source, __import__("time").monotonic() + 0.2):
        collected.append(event_id)
        if "succeeded" in payload:
            break
    assert calls == ["", "42"]
    assert collected == ["42", "43"]


async def test_timeout_during_first_poll_keeps_accepted_operation_id():
    async def handler(request):
        if request.method == "POST":
            return httpx.Response(202, json={"id": "op-test", "kind": "analysis"})
        raise httpx.ReadTimeout("poll")

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        fas = FasClient("http://fas", client=client, wait=0.1, op_wait=0.04)
        with pytest.raises(FasOperationHeld):
            await fas.ratios("u", "job", ["dscr"], key="key")


def test_ready_status_request_carries_calculated_result():
    view = {"status": "succeeded", "body": {"result": {"analysis_id": "analysis-1"}}}
    decision = decide_pending(
        make_op("analysis", job_id="job", op_id="op", started_at=1),
        view, "Покажи результат", book_name="book.xlsx", job_id="job",
        router_kind=PENDING_KIND, router_on=True,
    )
    assert not (decision.clear and decision.line == "Расчёт готов.")


async def test_cancel_that_loses_to_success_does_not_claim_cancelled(monkeypatch):
    fas = _fas(_analysis([_ratio("2015", 1.5)]))
    fas.hold_op = True
    graph = _graph(fas, _ranker())
    await _turn(graph, QUESTION)
    async def request_cancel(_actor, op_id):
        return {"id": op_id, "status": "succeeded", "result": {"analysis_id": "analysis-1"}}
    monkeypatch.setattr(fas, "cancel_operation", request_cancel)
    config = run_config("t")
    await graph.aupdate_state(
        config, {"ask": {"kind": PENDING_CANCEL}, "user_question": "Отменить?"}, as_node="model",
    )
    await graph.ainvoke(None, config, durability="sync")
    await graph.ainvoke(Command(resume="1"), config, durability="sync")
    snap = await graph.aget_state(config)
    assert "Расчёт отменён." not in snap.values["draft"]
    assert snap.values["pending_op"]["op_id"] == "op-1"


async def test_http_cancel_confirmation_resumes_a_graph_command():
    fas = _fas(_analysis([_ratio("2015", 1.5)]))
    fas.hold_op = True
    app, _ = _app(FakeParser(), ScriptedModel())
    graph = _graph(fas, _ranker())
    app.state.graph = graph
    config = run_config(chat.dialog_key("local", "local", THREAD))
    await graph.ainvoke(new_turn_input(QUESTION, "job-1"), config, durability="sync")
    await graph.aupdate_state(
        config, {"ask": {"kind": PENDING_CANCEL}, "user_question": "Отменить?"}, as_node="model",
    )
    await graph.ainvoke(None, config, durability="sync")
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://agent",
    ) as client:
        response = await client.post("/v1/chat/completions", json=_payload("1"))
    assert response.status_code == 200
    assert fas.cancel_calls == ["op-1"]


async def test_same_question_on_different_book_is_not_deduplicated():
    fas = _fas(_analysis([_ratio("2015", 1.5)]))
    fas.hold_op = True
    ranker = _ranker()
    graph = _graph(fas, ranker)
    await _turn(graph, QUESTION)
    ranker.push("books", BOOKS).push_metric("dscr", {"dscr": 0.9, "icr": 0.05}, kind="metric")
    await graph.ainvoke(new_turn_input(QUESTION, "job-B"), run_config("t"), durability="sync")
    assert [call["job_id"] for call in fas.ratio_calls][-1] == "job-B"


async def test_failed_pending_status_does_not_break_a_new_unrelated_question(monkeypatch):
    fas = _fas(_analysis([_ratio("2015", 1.5)]))
    fas.hold_op = True
    graph = _graph(fas, _ranker(), model=ScriptedModel().push_text("Мои книги."))
    await _turn(graph, QUESTION)

    async def unavailable(*_args):
        raise FasError(503, "dependency_unavailable", unavailable=True)

    monkeypatch.setattr(fas, "get_operation", unavailable)
    await graph.ainvoke(
        new_turn_input("Какие книги есть?", None), run_config("t"), durability="sync",
    )
    snap = await graph.aget_state(run_config("t"))
    assert snap.values["pending_op"]["op_id"] == "op-1"


async def test_http_sse_first_event_precedes_final_and_keeps_completion_id(monkeypatch):
    gate = asyncio.Event()

    async def controlled(*_args, **_kwargs):
        note_progress("Считаю.")
        await gate.wait()
        return message_completion("Готово.", thread_id="thread")

    monkeypatch.setattr(chat, "_run_locked", controlled)
    app, _graph = _app(FakeParser(), ScriptedModel(), Settings(_env_file=None, auth_disabled=True))
    listener = socket.socket(socket.AF_INET)
    listener.bind(("127.0.0.1", 0))
    listener.listen()
    port = listener.getsockname()[1]
    server = uvicorn.Server(uvicorn.Config(app, log_config=None, lifespan="off"))
    server_task = asyncio.create_task(server.serve(sockets=[listener]))
    try:
        async with asyncio.timeout(4):
            while not server.started:
                await asyncio.sleep(0.01)
            async with httpx.AsyncClient(base_url=f"http://127.0.0.1:{port}") as client:
                async with client.stream(
                    "POST", "/v1/chat/completions",
                    json={**_payload("Какой DSCR?"), "stream": True},
                ) as response:
                    assert response.status_code == 200
                    lines = response.aiter_lines()
                    first = await anext(lines)
                    assert not gate.is_set()
                    one = json.loads(first.removeprefix("data: "))
                    assert one["choices"][0]["delta"]["reasoning_content"].strip() == "Считаю."
                    gate.set()
                    tail = [line async for line in lines if line]
        assert tail[-1] == "data: [DONE]"
        assert one["id"] == json.loads(tail[0].removeprefix("data: "))["id"]
    finally:
        gate.set()
        server.should_exit = True
        await asyncio.wait_for(server_task, 3)
        listener.close()
