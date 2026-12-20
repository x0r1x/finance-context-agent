"""Public v2 request receipts, before planner invocation."""

import json
from hashlib import sha256
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import pytest
from langgraph.checkpoint.memory import MemorySaver

from finance_context_agent.session import dialog_key
from finance_context_agent.turn import run_config
from finance_context_agent.v2 import replay
from tests.test_v2_engine import app_for, final_list, fn

LIST = [fn("list_books", {}, "books"), final_list]
QUESTION = "Какие книги?"
UPLOAD = [{"type": "file", "file": {"filename": "План.xlsx", "file_data": "data:;base64,YQ=="}}]


async def ask(app, key="k", content=QUESTION, *, thread="chat", headers=None, **options):
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://fca.test"
    ) as client:
        return await client.post(
            "/v1/chat/completions",
            headers=[
                *(headers or {}).items(),
                *(("Idempotency-Key", k) for k in ([key] if isinstance(key, str) else key)),
            ],
            json={
                "thread_id": thread,
                "messages": [{"role": "user", "content": content}],
                **options,
            },
        )


@pytest.mark.parametrize("original_key", [[], "k"])
async def test_unkeyed_repeat_of_a_clarification_rechecks_listed_books(original_key):
    prompt = "Открыть Финмодель.xlsx?"
    app, _, model = app_for(
        [fn("list_books", {}, "list"), fn("clarify", {"question": prompt}, "ask")]
    )
    first = await ask(app, original_key, "Открой бюджет", thread=None)
    assert first.json()["awaiting_user"] and prompt in first.text
    app.state.registry.jobs = AsyncMock(return_value=[])
    repeated = await ask(app, [], "Открой бюджет", thread=None)
    assert repeated.status_code == 403 and prompt not in repeated.text
    assert len(model.history) == 2


async def test_replay_after_restart_and_rollback_including_stream_and_acl():
    store = MemorySaver()
    app, _, _ = app_for(LIST, saver=store)
    original = (await ask(app)).json()
    assert original["satisfactory"]
    app, old, model = app_for([], mode="legacy", saver=store)
    stream = await ask(app, stream=True)
    assert stream.text.endswith("data: [DONE]\n\n")
    frame = json.loads(stream.text.splitlines()[0].removeprefix("data: "))
    assert frame["choices"][0]["delta"] == original["choices"][0]["message"]
    assert frame["id"] == original["id"]
    assert (await ask(app)).json() == original
    app.state.registry.jobs = AsyncMock(return_value=[])
    assert (await ask(app)).status_code == 403
    assert not old.calls and not model.history


async def test_keyed_clarification_is_a_receipt_before_and_after_resume():
    store = MemorySaver()
    app, _, _ = app_for([fn("clarify", {"question": "Какую книгу открыть?"}, "c")], saver=store)
    prompt = (await ask(app)).json()
    assert prompt["awaiting_user"]
    app, _, model = app_for(LIST, saver=store)
    assert (await ask(app)).json() == prompt
    assert (await ask(app, content="Другой запрос")).status_code == 409
    assert not model.history
    reply = (await ask(app, "reply", "Покажи список")).json()
    assert reply["satisfactory"]
    assert (await ask(app)).json() == prompt
    assert (await ask(app, "reply", "Покажи список")).json() == reply
    assert len(model.history) == 2


async def test_retry_uses_original_book_and_does_not_switch_back():
    app, _, model = app_for(LIST * 2)
    first = (await ask(app, job_id="a")).json()
    app.state.parser = SimpleNamespace(
        create_job=AsyncMock(return_value={"job_id": "b", "status": "succeeded"})
    )
    accepted = (await ask(app, "upload", UPLOAD)).json()
    assert "План.xlsx" in accepted["choices"][0]["message"]["content"]
    assert (await ask(app, "upload", UPLOAD)).json() == accepted
    other = [{"type": "file", "file": {**UPLOAD[0]["file"], "file_data": "data:;base64,Yg=="}}]
    assert (await ask(app, "upload", other)).status_code == 409
    app.state.parser.create_job.assert_awaited_once_with("План.xlsx", b"a")
    assert (await ask(app, job_id="a")).json() == first
    assert (await ask(app, job_id="b")).status_code == 409
    assert (await ask(app, "another", job_id="b")).status_code == 200
    app.state.registry.jobs = AsyncMock(return_value=["b"])
    assert (await ask(app, job_id="a")).status_code == 403
    assert len(model.history) == 4


async def test_new_key_or_no_key_allows_same_text_again_without_losing_first_answer():
    app, _, model = app_for(LIST * 4)
    first = (await ask(app)).json()
    for key in ("next", [], []):
        assert (await ask(app, key)).json()["id"] != first["id"]
    assert (await ask(app)).json() == first
    assert len(model.history) == 8


async def test_same_external_ids_are_scoped_by_principal_and_chat():
    app, _, model = app_for(LIST * 4)
    app.state.settings.auth_disabled = False
    app.state.settings.client_key_openwebui = "client1"
    app.state.settings.client_key_librechat = "client2"
    results = {}
    for client, user, thread in (
        ("client1", "u", "a"),
        ("client2", "u", "a"),
        ("client1", "v", "a"),
        ("client1", "u", "b"),
    ):
        headers = {"X-User-Id": user, "Authorization": f"Bearer {client}"}
        result = (await ask(app, thread=thread, headers=headers)).json()
        assert result["id"] not in results
        results[result["id"]] = result
        assert (await ask(app, thread=thread, headers=headers)).json() == result
    assert len(model.history) == 8


@pytest.mark.parametrize("key", ["", "  ", ["same", "same"], ["a", "b"]])
async def test_bad_key_is_not_silently_treated_as_a_new_turn(key):
    app, _, model = app_for([])
    assert (await ask(app, key)).status_code == 400
    assert not model.history


async def test_openwebui_file_owner_and_bytes_are_rechecked_before_replay():
    app, _, _ = app_for([])
    app.state.settings.auth_disabled = False
    app.state.settings.client_key_openwebui = "client1"
    app.state.openwebui = SimpleNamespace(
        configured=True,
        file_owned_by=AsyncMock(return_value=True),
        file_content=AsyncMock(return_value=b"original"),
    )
    app.state.parser = SimpleNamespace(
        create_job=AsyncMock(return_value={"job_id": "a", "status": "succeeded"})
    )
    request = {
        "content": '<attached_files><file id="f" name="Бюджет.xlsx"/></attached_files>',
        "headers": {"X-User-Id": "u", "Authorization": "Bearer client1"},
    }
    original = (await ask(app, **request)).json()
    assert "Бюджет.xlsx" in original["choices"][0]["message"]["content"]
    assert (await ask(app, **request)).json() == original
    app.state.openwebui.file_content.return_value = b"replaced"
    assert (await ask(app, **request)).status_code == 409
    app.state.openwebui.file_owned_by.return_value = False
    assert (await ask(app, **request)).status_code == 403
    assert app.state.openwebui.file_content.await_count == 3
    app.state.parser.create_job.assert_awaited_once_with("Бюджет.xlsx", b"original")


@pytest.mark.parametrize("stream", [False, True])
async def test_upload_during_clarification_survives_first_poll_error(stream):
    store = MemorySaver()
    app, _, _ = app_for(
        [fn("clarify", {"question": "Какую книгу открыть?"}, "ask")], saver=store
    )
    assert (await ask(app, "start")).json()["awaiting_user"]
    parser = SimpleNamespace(
        create_job=AsyncMock(return_value={"job_id": "a", "status": "queued"}),
        get_job=AsyncMock(side_effect=[httpx.ReadError("disconnected"), {"status": "succeeded"}]),
    )
    app.state.parser = parser
    error = await ask(app, content=UPLOAD, stream=stream)
    assert "error" in error.text
    app, _, model = app_for([], saver=store)
    app.state.parser = parser
    completed = (await ask(app, content=UPLOAD)).json()
    assert "План.xlsx загружена" in completed["choices"][0]["message"]["content"]
    assert (await ask(app, content=UPLOAD)).json() == completed
    parser.create_job.assert_awaited_once()
    assert parser.get_job.await_count == 2 and not model.history


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("status", ["succeeded", "queued"])
async def test_book_reattached_to_reply_preserves_clarification(status, stream):
    prompt = "Уточните, какой период взять?"
    app, _, model = app_for([fn("clarify", {"question": prompt}, "ask"), *LIST])
    assert (await ask(app, "start", "Покажи бюджет", job_id="a")).json()["awaiting_user"]
    app.state.parser = SimpleNamespace(
        create_job=AsyncMock(return_value={"job_id": "a", "status": status}),
        get_job=AsyncMock(return_value={"status": "succeeded"}),
    )
    reply = [*UPLOAD, {"type": "text", "text": "За 2026 год"}]
    assert (await ask(app, content=reply, stream=stream)).status_code == 200
    result = (await ask(app, content=reply)).json()
    assert not result["awaiting_user"] and "За 2026 год" in str(model.history[1])
    assert prompt in str(model.history[1])
    assert len(model.history) == 3
    assert (await ask(app, content=reply)).json() == result
    app.state.parser.create_job.assert_awaited_once()


@pytest.mark.parametrize("job,interleaved", [("a", False), ("b", False), ("a", True)])
async def test_queued_reply_after_restart_only_restores_its_original_prompt(job, interleaved):
    store = MemorySaver()
    prompt = "Уточните, какой период взять?"
    app, _, _ = app_for([fn("clarify", {"question": prompt}, "ask")], saver=store)
    assert (await ask(app, "start", "Покажи бюджет", job_id="a")).json()["awaiting_user"]
    parser = SimpleNamespace(
        create_job=AsyncMock(return_value={"job_id": job, "status": "queued"}),
        get_job=AsyncMock(side_effect=[httpx.ReadError("disconnect"), {"status": "succeeded"}]),
    )
    app.state.parser = parser
    reply = [*UPLOAD, {"type": "text", "text": "За 2026 год"}]
    assert (await ask(app, content=reply)).status_code == 503
    app, _, model = app_for(LIST * 2, saver=store)
    app.state.parser = parser
    await app.state.registry.add("local:local", job)
    if interleaved:
        assert (await ask(app, "another", "Покажи книги")).status_code == 200
    assert (await ask(app, content=reply)).status_code == 200
    context = json.loads(model.history[-2][1]["content"])
    assert context["question"] == "За 2026 год"
    assert (prompt in str(context)) == (job == "a" and not interleaved)
    parser.create_job.assert_awaited_once()


async def test_pending_upload_is_polled_after_restart_without_resubmission():
    store = MemorySaver()
    app, _, _ = app_for([], saver=store)
    app.state.settings.op_wait_sec = 0.001
    app.state.parser = SimpleNamespace(
        create_job=AsyncMock(return_value={"job_id": "a", "status": "queued"}),
        get_job=AsyncMock(return_value={"status": "running"}),
    )
    first = await ask(app, content=UPLOAD, stream=True)
    assert first.status_code == 200 and "[DONE]" in first.text
    app.state.parser.create_job.assert_awaited_once()
    app, _, _ = app_for([], saver=store)
    app.state.settings.v2_suspended = True
    app.state.parser = SimpleNamespace(get_job=AsyncMock(return_value={"status": "succeeded"}))
    completed = (await ask(app, content=UPLOAD)).json()
    assert "План.xlsx загружена" in completed["choices"][0]["message"]["content"]
    assert (await ask(app, content=UPLOAD)).json() == completed
    app.state.parser.get_job.assert_awaited_once_with("a")


async def test_suspended_intake_reads_accepted_prefix_and_resumes_only_the_suffix():
    store = MemorySaver()
    app, _, _ = app_for([], saver=store)
    files = [
        *UPLOAD,
        {"type": "file", "file": {"filename": "Б.xlsx", "file_data": "data:;base64,Yg=="}},
    ]
    app.state.parser = SimpleNamespace(
        create_job=AsyncMock(
            side_effect=[{"job_id": "a", "status": "running"}, httpx.ReadError("disconnect")]
        )
    )
    assert (await ask(app, content=files)).status_code == 503
    app, _, _ = app_for([], saver=store)
    app.state.settings.v2_suspended = True
    app.state.parser = SimpleNamespace(
        create_job=AsyncMock(return_value={"job_id": "b", "status": "succeeded"}),
        get_job=AsyncMock(return_value={"status": "succeeded"}),
    )
    for key in ("fresh", []):
        assert (await ask(app, key, UPLOAD)).status_code == 409
    assert (await ask(app, content=files[::-1])).status_code == 409
    paused = (await ask(app, content=files)).json()
    assert "v2:new_operations_suspended" in paused["gaps"]
    app.state.parser.create_job.assert_not_awaited()
    app.state.parser.get_job.assert_awaited_once_with("a")
    app.state.settings.v2_suspended = False
    completed = (await ask(app, content=files)).json()
    assert "План.xlsx, Б.xlsx" in completed["choices"][0]["message"]["content"]
    assert (await ask(app, content=files)).json() == completed
    app.state.parser.create_job.assert_awaited_once_with("Б.xlsx", b"b")


@pytest.mark.parametrize("key", ["k", []])
async def test_disconnected_turn_resumes_at_saved_node_not_the_first_model_call(key):
    store = MemorySaver()
    app, _, model = app_for(LIST, saver=store)

    async def fail_once(*, messages, tools):
        if len(messages) > 2:
            raise httpx.ReadError("lost connection")
        return LIST[0]

    model.complete = fail_once
    assert (await ask(app, key)).status_code == 503
    app, _, model = app_for([final_list], saver=store)
    assert (await ask(app, "new")).status_code == 409
    assert (await ask(app, content="А выручка?")).status_code == 409
    if key:
        assert (await ask(app, [])).status_code == 409
    jobs = app.state.registry.jobs
    app.state.registry.jobs = AsyncMock(return_value=[])
    assert (await ask(app, key)).status_code == 403
    assert not model.history
    app.state.registry.jobs = jobs
    result = (await ask(app, key)).json()
    assert result["satisfactory"]
    if key:
        assert (await ask(app, key)).json() == result
    assert len(model.history) == 1 and len(model.history[0]) > 2


async def test_older_checkpoint_digest_and_evictions_fail_closed(monkeypatch):
    monkeypatch.setattr(replay, "MAX_ANSWERS", 1)
    monkeypatch.setattr(replay, "MAX_KEYS", 3)
    app, _, model = app_for(LIST * 2)
    await app.state.v2_graph.aupdate_state(
        run_config("v2_" + dialog_key("local", "local", "chat")),
        {"engine": "v2", "schema_version": 2, "turn_id": sha256(b"old").hexdigest()},
        as_node="check",
    )
    assert (await ask(app, "old")).status_code == 409
    assert (await ask(app, "one")).status_code == 200
    second = (await ask(app, "two")).json()
    assert (await ask(app, "one")).json() == {"error": "idempotency_result_expired"}
    assert (await ask(app, "old")).status_code == 409
    assert (await ask(app, "three")).json() == {"error": "idempotency_history_full"}
    assert (await ask(app, "two")).json() == second
    assert len(model.history) == 4
