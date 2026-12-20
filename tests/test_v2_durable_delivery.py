"""Public HTTP boundary. Set FCA_V2_TEST_REDIS to run with independent Redis clients."""

import asyncio
import json
import os
from contextlib import asynccontextmanager
from uuid import uuid4

import httpx
import pytest
from langgraph.checkpoint.memory import MemorySaver
from langgraph.checkpoint.redis.aio import AsyncRedisSaver
from redis.asyncio import Redis

from finance_context_agent.api.routes import chat
from finance_context_agent.app import create_app
from finance_context_agent.clients.fas import FasClient
from finance_context_agent.clients.lock import MemoryThreadLock, RedisThreadLock
from finance_context_agent.clients.registry import MemoryBookRegistry, RedisBookRegistry
from finance_context_agent.session import dialog_key
from finance_context_agent.settings import Settings
from finance_context_agent.v2.graph import build_v2_graph
from tests.test_v2_audit_actions import JOB, saved
from tests.test_v2_engine import Gateway, Legacy, fn
from tests.test_v2_stage0_audit import QUESTION, finish

PATH = "/v1/chat/completions"


class Store:
    def __init__(self):
        self.thread = uuid4().hex
        self.memory = MemorySaver(), MemoryThreadLock(), MemoryBookRegistry()

    @asynccontextmanager
    async def open(self):
        url = os.getenv("FCA_V2_TEST_REDIS")
        if not url:
            yield self.memory
            return
        async with Redis.from_url(url, decode_responses=True) as redis:
            async with AsyncRedisSaver.from_conn_string(url) as saver:
                await saver.asetup()
                yield saver, RedisThreadLock(redis), RedisBookRegistry(redis)

    def request(self, client="a", *, stream=False, key="same-key", question=QUESTION):
        return httpx.Request(
            "POST",
            "http://test" + PATH,
            headers={
                "Authorization": f"Bearer {client}",
                "X-User-Id": self.thread,
                **({"Idempotency-Key": key} if key else {}),
            },
            json={
                "thread_id": self.thread,
                "messages": [{"role": "user", "content": question}],
                "job_id": JOB,
                "stream": stream,
            },
        )

    @asynccontextmanager
    async def app(self, handler, model, *, suspended=False):
        settings = Settings(
            _env_file=None,
            agent_engine="legacy" if suspended else "v2",
            v2_suspended=suspended,
            auth_disabled=False,
            client_key_openwebui="a",
            client_key_librechat="b",
            op_wait_sec=0.01,
        )
        async with self.open() as (saver, lock, registry):
            async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as wire:
                for client in ("openwebui", "librechat"):
                    await registry.add(f"{client}:{self.thread}", JOB)
                v2 = build_v2_graph(
                    None,
                    model,
                    saver,
                    settings,
                    registry=registry,
                    fas=FasClient("http://fas", client=wire),
                )
                app = create_app(
                    settings, graph=Legacy(), v2_graph=v2, registry=registry, lock=lock
                )
                async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app)) as http:
                    yield app, http


async def disconnect(app, request, ready, inspect):
    """Wait for one actual SSE frame and interrupt the in-flight network request."""
    first = asyncio.Event()
    sent = False

    async def send(event):
        if event.get("body"):
            assert b"data: " in event["body"]
            first.set()

    async def receive():
        nonlocal sent
        if not sent:
            sent = True
            return {"type": "http.request", "body": request.content}
        await first.wait()
        await ready.wait()
        return {"type": "http.disconnect"}

    scope = {
        "type": "http",
        "asgi": {"version": "3.0", "spec_version": "2.3"},
        "http_version": "1.1",
        "method": "POST",
        "scheme": "http",
        "path": PATH,
        "query_string": b"",
        "headers": [(k.lower(), v) for k, v in request.headers.raw],
    }
    async with asyncio.timeout(15):
        task = asyncio.create_task(app(scope, receive, send))
        task.add_done_callback(lambda _: first.set())
        try:
            await first.wait()
            if task.done():
                await task
                pytest.fail("Expected an in-flight SSE response")
            await inspect()
        finally:
            ready.set()
            await task


@pytest.mark.parametrize("after_acceptance", [False, True])
async def test_disconnect_does_not_reissue_analysis(monkeypatch, after_acceptance):
    store = Store()
    arrived, cancelled, disconnect_requested = asyncio.Event(), asyncio.Event(), asyncio.Event()
    posts = []
    monkeypatch.setattr(chat, "_THINKING_AFTER_SEC", 0.01)

    async def handler(request):
        owner = request.headers["X-User-Id"].split(":")[0]
        sending = request.method == "POST"
        if sending:
            posts.append((owner, request.headers["Idempotency-Key"]))
        if owner == "openwebui" and sending != after_acceptance and not arrived.is_set():
            arrived.set()
            try:
                await asyncio.Event().wait()
            finally:
                cancelled.set()
        if sending:
            return httpx.Response(202, json={"id": "op", "kind": "analysis"})
        if request.url.path.endswith("/operations/op"):
            return httpx.Response(
                200,
                json={
                    "id": "op",
                    "status": "succeeded",
                    "kind": "analysis",
                    "result": {"analysis_id": owner},
                },
            )
        assert request.url.path.endswith("/analyses/" + owner)
        return httpx.Response(200, json=saved(owner))

    plan = fn("run_analysis", {"type": "audit"}, "audit")
    model = Gateway([plan, plan, finish])
    async with store.app(handler, model) as (app, http):

        async def inspect():
            await arrived.wait()
            busy = await http.send(store.request())
            assert busy.status_code == 409 and busy.json()["error"] == "thread_busy"
            # Same user, thread, file, question and key. Only the client differs.
            other = await http.send(store.request("b"))
            assert other.status_code == 200 and other.json()["satisfactory"]
            assert len(posts) == 2 and posts[0][1] != posts[1][1]

        await disconnect(app, store.request(stream=True), disconnect_requested, inspect)
        assert cancelled.is_set()
        thread = dialog_key("openwebui", store.thread, store.thread)
        token = await app.state.lock.acquire(thread)
        assert token
        await app.state.lock.release(thread, token)
    # A new graph, a fresh Redis connection and a new dispatch id.
    follow = Gateway([finish] if after_acceptance else [])
    async with store.app(handler, follow) as (app, http):
        answer = await http.send(store.request())
        assert answer.status_code == 200
        body = answer.json()
        if after_acceptance:
            assert body["satisfactory"] and body["citations"]
            assert len(follow.history) == 1 and len(follow.history[0]) > 2
            assert (await http.send(store.request())).json() == body
        else:
            assert not body["satisfactory"] and not body["citations"]
            assert "v2:submission_outcome_unknown" in body["gaps"]
            assert not follow.history
        assert not app.state.graph.calls
    assert [owner for owner, _ in posts] == ["openwebui", "librechat"]


@pytest.mark.parametrize("kind", ["book.load", "analysis"])
async def test_suspended_can_read_existing_operation_but_never_submit_after_load(kind):
    store = Store()
    ready = False
    calls = []

    def handler(request):
        calls.append((request.method, request.url.path))
        if request.method == "POST":
            return httpx.Response(202, json={"id": "old", "kind": kind})
        if request.url.path.endswith("/operations/old"):
            return httpx.Response(
                200,
                json={
                    "id": "old",
                    "kind": kind,
                    "status": "succeeded" if ready else "running",
                    "result": {"analysis_id": "old-report"}
                    if kind == "analysis"
                    else {"build_key": "abc"},
                },
            )
        assert kind == "analysis" and request.url.path.endswith("/analyses/old-report")
        return httpx.Response(200, json=saved("old-report"))

    async with store.app(handler, Gateway([fn("run_analysis", {"type": "audit"}, "run")])) as (
        _,
        http,
    ):
        first = (await http.send(store.request())).json()
        assert "v2:operation_pending" in first["gaps"]
    ready = True
    async with store.app(handler, Gateway([]), suspended=True) as (app, http):
        reply = await http.send(store.request())
        assert reply.status_code == 200
        assert not app.state.graph.calls
        assert [verb for verb, _ in calls] == (
            ["POST", "GET", "GET"] if kind == "book.load" else ["POST", "GET", "GET", "GET"]
        )
        body = reply.json()
        if kind == "book.load":
            assert not body["satisfactory"] and "v2:new_operations_suspended" in body["gaps"]
        else:
            assert body["satisfactory"] and body["citations"]


@pytest.mark.parametrize(
    "event",
    [
        "empty",
        "other_profile",
        "operation_404",
        "report_503",
        "status",
        "upload",
        "queue_404",
        "queue_wrong_id",
    ],
)
async def test_original_request_tracks_its_report_across_turns_and_read_errors(event):
    store = Store()
    posts, gets = [], []
    ready = False
    queued = event.startswith("queue_")
    two_profiles = event == "other_profile" or queued

    def handler(request):
        if request.method == "POST":
            posts.append(request.headers["Idempotency-Key"])
            if len(posts) == 1:
                return httpx.Response(202, json={"id": "op-a", "kind": "analysis"})
            assert two_profiles and len(posts) == 2
            assert json.loads(request.content)["scope"] == {"sheets": ["Юг"]}
            return httpx.Response(200, json=saved("B"))
        gets.append(request.url.path)
        if gets[-1].endswith("/operations/op-a"):
            if len(gets) == 2 and event == "queue_wrong_id":
                return httpx.Response(
                    200,
                    json={"id": "wrong", "status": "succeeded", "result": {"analysis_id": "wrong"}},
                )
            if (not ready and event == "operation_404") or (
                len(gets) == 2 and event == "queue_404"
            ):
                return httpx.Response(404, json={"code": "not_found"})
            if not ready and event not in {"report_503", "status", "upload"}:
                return httpx.Response(200, json={"id": "op-a", "status": "running"})
            return httpx.Response(
                200,
                json={
                    "id": "op-a",
                    "status": "succeeded",
                    "kind": "analysis",
                    "result": {"analysis_id": "A"},
                },
            )
        assert gets[-1].endswith("/analyses/A")
        if not ready:
            return httpx.Response(503, json={"code": "not_available", "retryable": False})
        return httpx.Response(200, json=saved("A"))

    model = Gateway([fn("run_analysis", {"type": "audit"}, "run")])
    async with store.app(handler, model) as (_, http):
        first = (await http.send(store.request())).json()
        assert not first["satisfactory"] and len(posts) == 1
        ready = True
        if event == "empty":
            done = (await http.send(store.request(key=None, question=""))).json()
            assert done["satisfactory"]
        if event == "upload":
            upload = [
                {
                    "type": "file",
                    "file": {"filename": "Вторая.xlsx", "file_data": "data:;base64,YQ=="},
                }
            ]
            rejected = await http.send(store.request(key="upload", question=upload))
            assert rejected.status_code == 409
            assert rejected.json()["error"] == "finish_pending_analysis_before_upload"
        if event == "status":
            model.replies.extend([fn("analysis_status", {}, "status"), finish])
            checked = (await http.send(store.request(key="status"))).json()
            assert checked["satisfactory"]
            assert {c["analysis_id"] for c in checked["citations"]} == {"A"}
        if two_profiles:
            args = {"type": "audit", "scope": {"sheets": ["Юг"]}}
            model.replies.extend([fn("run_analysis", args, "run-b"), finish])
            done = (await http.send(store.request(key="other"))).json()
            if queued:
                assert "v2:operation_pending" in done["gaps"] and len(posts) == 1
            else:
                assert done["satisfactory"] and {c["analysis_id"] for c in done["citations"]} == {
                    "B"
                }
    async with store.app(handler, Gateway([])) as (_, http):
        if two_profiles:
            other = (await http.send(store.request(key="other"))).json()
            assert other["id"] == done["id"] and other["satisfactory"]
            assert {c["analysis_id"] for c in other["citations"]} == {"B"}
        response = await http.send(store.request())
        assert response.status_code == 200
        original = response.json()
        assert original["satisfactory"] and original["id"] == first["id"]
        assert {c["analysis_id"] for c in original["citations"]} == {"A"}
        before = list(gets)
        assert (await http.send(store.request())).json() == original and gets == before
    assert len(posts) == len(set(posts)) == (2 if two_profiles else 1)


@pytest.mark.parametrize("first_result", ["success", "rejected", "parked"])
async def test_load_binds_waiting_profile_even_if_first_report_never_arrives(first_result):
    store = Store()
    posts = []
    ready = False

    def handler(request):
        if request.method == "POST":
            posts.append(json.loads(request.content))
            if len(posts) == 1:
                return httpx.Response(202, json={"id": "load", "kind": "book.load"})
            assert posts[-1]["build_key"] == "abc" and posts[-1]["min_state_seq"] == 0
            if len(posts) == 2:
                if first_result == "rejected":
                    return httpx.Response(422, json={"code": "invalid_request"})
                if first_result == "parked":
                    return httpx.Response(202, json={"id": "a", "kind": "analysis"})
                return httpx.Response(200, json=saved("A"))
            assert len(posts) == 3 and posts[-1]["scope"] == {"sheets": ["Юг"]}
            return httpx.Response(200, json=saved("B"))
        if request.url.path.endswith("/operations/load"):
            return httpx.Response(
                200,
                json={
                    "id": "load",
                    "kind": "book.load",
                    "status": "succeeded" if ready else "running",
                    "result": {"build_key": "abc", "state_seq": 0, "derive_key": "123"}
                    if ready
                    else {},
                },
            )
        if request.url.path.endswith("/operations/a"):
            return httpx.Response(
                200, json={"id": "a", "status": "succeeded", "result": {"analysis_id": "A"}}
            )
        assert request.url.path.endswith("/analyses/A")
        return httpx.Response(503, json={"code": "not_available", "retryable": False})

    profile = {"type": "audit", "scope": {"sheets": ["Юг"]}}
    planner = Gateway(
        [
            fn("run_analysis", {"type": "audit"}, "a"),
            fn("run_analysis", profile, "b"),
            finish,
        ]
    )
    async with store.app(handler, planner) as (_, http):
        assert "v2:operation_pending" in (await http.send(store.request())).json()["gaps"]
        ready = True
        reply = (await http.send(store.request(key="b"))).json()
        assert reply["satisfactory"] and len(posts) == 3
        assert {(c["analysis_id"], c["snapshot"]) for c in reply["citations"]} == {("B", "abc")}
