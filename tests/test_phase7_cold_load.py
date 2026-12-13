import asyncio

import httpx
import pytest

from finance_context_agent.clients.fas import FasClient, FasOperationHeld
from finance_context_agent.pending_op import bind_progress, unbind_progress


async def test_book_load_202_is_identified_before_analysis():
    seen = []

    async def handler(request):
        seen.append((request.method, request.url.path, request.headers.get("Idempotency-Key")))
        if request.method == "POST":
            if request.headers["Idempotency-Key"] != "key":
                return httpx.Response(200, json={"analysis_id": "finished"})
            return httpx.Response(202, json={"kind": "book.load", "id": "load-1"})
        return httpx.Response(200, json={"status": "succeeded", "result": {}})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        fas = FasClient("http://fas", client=client)
        assert await fas.ratios("u", "j", ["dscr"], key="key") == {"analysis_id": "finished"}
    assert [method for method, _, _ in seen] == ["POST", "GET", "POST"]
    assert seen[-1][2] and seen[-1][2] != "key"


async def test_second_book_load_continues_after_its_own_saved_response():
    keys = []

    async def handler(request):
        if request.method == "POST":
            key = request.headers["Idempotency-Key"]
            if key not in keys:
                keys.append(key)
            number = keys.index(key) + 1
            if number <= 2:
                return httpx.Response(202, json={"kind": "book.load", "id": f"load-{number}"})
            return httpx.Response(200, json={"analysis_id": "finished"})
        return httpx.Response(200, json={"status": "succeeded", "result": {}})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        fas = FasClient("http://fas", client=client)
        with pytest.raises(FasOperationHeld) as caught:
            await fas.ratios("u", "j", ["dscr"], key="key")
        held = caught.value
        assert held.operation_id == "load-2"
        assert held.request_key == keys[1]
        continuation = FasClient.ratios_after_load_key(held.request_key, held.operation_id)
        assert await fas.ratios("u", "j", ["dscr"], key=continuation) == {
            "analysis_id": "finished",
        }
    assert len(keys) == 3


@pytest.mark.parametrize("unavailable", [False, True])
async def test_interruption_starting_analysis_keeps_the_completed_book_load(unavailable):
    async def handler(request):
        if request.method == "GET":
            return httpx.Response(200, json={"status": "succeeded", "result": {}})
        if request.headers["Idempotency-Key"] == "key":
            return httpx.Response(202, json={"kind": "book.load", "id": "load-1"})
        if unavailable:
            return httpx.Response(503, json={"code": "upstream_unavailable"})
        raise httpx.ReadTimeout("analysis POST")

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        fas = FasClient("http://fas", client=client, wait=0.1, op_wait=0.04)
        with pytest.raises(FasOperationHeld) as caught:
            await fas.ratios("u", "j", ["dscr"], key="key")
    assert caught.value.operation_id == "load-1"
    assert caught.value.op_status == "succeeded"
    assert caught.value.request_key == "key"


async def test_fas_sse_resumes_and_forwards_real_stage_without_polling():
    seen = []

    async def handler(request):
        seen.append((request.url.path, request.headers.get("Last-Event-ID")))
        if request.method == "POST":
            return httpx.Response(202, json={"kind": "analysis", "id": "calc"})
        if request.url.path.endswith("/events"):
            if request.headers.get("Last-Event-ID") == "1":
                event = ('id: 2\nevent: done\ndata: {"status": "succeeded", '
                         '"result": {"analysis_id": "result"}}\n\n')
            else:
                event = ('id: 1\nevent: progress\ndata: {"type": "progress", '
                         '"stage": "project"}\n\n')
            return httpx.Response(200, text=event, headers={"Content-Type": "text/event-stream"})
        return httpx.Response(200, json={"analysis_id": "result"})

    queue = asyncio.Queue()
    token = bind_progress(queue)
    try:
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            fas = FasClient("http://fas", client=client, op_wait=1)
            assert await fas.ratios("u", "job", ["dscr"], key="key") == {"analysis_id": "result"}
    finally:
        unbind_progress(token)
    assert queue.get_nowait() == "Сервис анализа считает."
    assert seen == [
        ("/v1/books/job/analyses", None),
        ("/v1/operations/calc/events", None),
        ("/v1/operations/calc/events", "1"),
        ("/v1/books/job/analyses/result", None),
    ]


async def test_accepted_operation_logs_actual_wait_without_inventing_http_status(
    monkeypatch, caplog,
):
    from types import SimpleNamespace

    from finance_context_agent.clients import fas as fas_module

    now = 42.0
    monkeypatch.setattr(fas_module, "time", SimpleNamespace(monotonic=lambda: now, time=lambda: 1))

    async def events(user, path, deadline):
        nonlocal now
        yield {"status": "running"}
        now += 1.25

    async with httpx.AsyncClient() as client:
        fas = FasClient("http://fas", client=client, wait=240, op_wait=1)
        monkeypatch.setattr(fas, "_operation_events", events)
        with pytest.raises(FasOperationHeld):
            await fas._wait_operation("u", "op", 282.0)
    assert "waited_ms=1250 last=running" in caplog.text
    assert "last=504" not in caplog.text
