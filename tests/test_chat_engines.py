"""Закрепление движка на реальных контрольных точках двух путей HTTP."""

import json

import pytest
from httpx import ASGITransport, AsyncClient
from langgraph.checkpoint.memory import InMemorySaver
from pydantic import ValidationError
from redis.exceptions import RedisError

from finance_context_agent.app import create_app
from finance_context_agent.clients.lock import MemoryThreadLock
from finance_context_agent.clients.registry import MemoryBookRegistry
from finance_context_agent.graph import build_graph
from finance_context_agent.session import dialog_key
from finance_context_agent.settings import Settings
from finance_context_agent.turn import run_config
from tests import test_ask_user as menu
from tests.fakes import FakeParser, FakeRanker, ScriptedModel
from tests.test_api import JOB, KEY_LC, KEY_OWUI, MODEL_QUESTION, THREAD, _bearer, _ready
from tests.test_file_intake import _part

KEY = dialog_key("local", "local", THREAD)


def _app(engine, saver, *, auth=False, **options):
    settings = Settings(
        _env_file=None, auth_disabled=not auth, agent_engine=engine,
        client_key_librechat=KEY_LC, client_key_openwebui=KEY_OWUI, **options,
    )
    parser = FakeParser()
    _ready(parser)
    model = ScriptedModel().push_text("Здравствуйте.")
    registry = MemoryBookRegistry()
    graph = build_graph(parser, model, saver, settings, registry=registry)
    return create_app(
        settings, graph=graph, parser=parser, lock=MemoryThreadLock(), registry=registry,
    ), model


async def _send(app, content=MODEL_QUESTION, *, thread=THREAD, headers=None, **extra):
    body = {"messages": [{"role": "user", "content": content}], "thread_id": thread, **extra}
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        return await client.post("/v1/chat/completions", json=body, headers=headers)


def test_engine_is_an_explicit_server_setting(monkeypatch):
    monkeypatch.delenv("AGENT_ENGINE", raising=False)
    assert Settings(_env_file=None, analyst_direct=True).agent_engine == "legacy"
    monkeypatch.setenv("AGENT_ENGINE", "v2")
    assert Settings(_env_file=None).agent_engine == "v2"
    monkeypatch.setenv("AGENT_ENGINE", "unknown")
    with pytest.raises(ValidationError):
        Settings(_env_file=None)


async def test_only_new_chats_follow_the_default_across_restarts():
    saver = InMemorySaver()
    first, model = _app("legacy", saver)
    response = await _send(first, job_id=JOB, model="v2", agent_engine="v2")
    assert response.status_code == 200 and model.seen
    state = (await first.state.graph.aget_state(run_config(KEY))).values
    assert state["session_binding"] == {"engine": "legacy", "schema": "1"}

    second, model = _app("v2", saver)
    old = await _send(second, job_id=JOB)
    assert old.status_code == 200 and model.seen
    other = await _send(second, thread="other", job_id=JOB, agent_engine="legacy")
    assert other.json()["gaps"] == ["v2:analysis_unavailable"]
    assert other.json()["satisfactory"] is False
    assert other.json()["thread_id"] == "other"
    assert other.json()["citations"] == []
    key = dialog_key("local", "local", "other")
    assert not (await second.state.graph.aget_state(run_config(key))).values
    separate = (await second.state.v2_graph.aget_state(run_config("v2_" + key))).values
    assert separate["session_binding"] == {"engine": "v2", "schema": "1"}
    assert separate["job_id"] == JOB

    third, model = _app("legacy", saver)
    assert (await _send(third, thread="other")).json()["gaps"] == other.json()["gaps"]
    wrong = await _send(third, thread="other", job_id="different")
    assert wrong.status_code == 409 and wrong.json()["error"] == "job_mismatch"
    assert "different" not in await third.state.registry.jobs("local:local")
    assert not model.seen
    assert (await _send(third, thread="third", job_id=JOB)).status_code == 200
    assert model.seen


async def test_existing_unmarked_checkpoint_without_messages_stays_legacy():
    saver = InMemorySaver()
    app, model = _app("v2", saver)
    await app.state.graph.aupdate_state(run_config(KEY), {"job_id": JOB}, as_node="check")
    response = await _send(app)
    assert response.status_code == 200 and model.seen
    assert not (await app.state.v2_graph.aget_state(run_config("v2_" + KEY))).values


async def test_unmarked_paused_menu_resumes_once_under_the_new_default():
    saver = InMemorySaver()
    fas = menu._fas()
    key = dialog_key("librechat", "alice", THREAD)
    config = menu._config(thread=key)
    paused = await menu._ask(menu._graph(fas, menu._ranker(), saver=saver), config)
    assert paused.next == ("ask_user",) and "session_binding" not in paused.values
    registry = MemoryBookRegistry({"librechat:alice": [JOB]})
    graph = menu._graph(fas, FakeRanker(), saver=saver, registry=registry)
    app = create_app(
        Settings(_env_file=None, agent_engine="v2", client_key_librechat=KEY_LC),
        graph=graph, lock=MemoryThreadLock(), registry=registry, parser=FakeParser(),
    )
    result = await _send(app, "2", headers=_bearer(KEY_LC))
    assert result.status_code == 200 and "1.88" in result.text
    assert len(fas.decisions) == 1 and fas.decisions[0]["decisions"][0]["target"] == "bk2"
    assert not (await app.state.v2_graph.aget_state(run_config("v2_" + key))).values


@pytest.mark.parametrize("direct", [False, True])
async def test_stream_and_json_share_a_derived_session_without_running_legacy(direct):
    saver = InMemorySaver()
    app, model = _app("v2", saver, analyst_direct=direct)
    stream = await _send(app, "What is EBITDA?", thread=None, stream=True, job_id=JOB)
    assert stream.status_code == 200 and stream.text.rstrip().endswith("data: [DONE]")
    frames = [
        json.loads(line.removeprefix("data: ")) for line in stream.text.splitlines()
        if line.startswith("data: {")
    ]
    text = "".join(f["choices"][0]["delta"].get("content", "") for f in frames)
    assert "недоступен" in text and not model.seen
    restarted, model = _app("legacy", saver)
    plain = await _send(restarted, "What is EBITDA?", thread=None)
    assert plain.json()["choices"][0]["message"]["content"] == text
    assert not model.seen


async def test_auth_lock_and_owner_precede_assignment():
    app, model = _app("v2", InMemorySaver(), auth=True)
    assert (await _send(app)).status_code == 401
    key = dialog_key("librechat", "alice", THREAD)
    token = await app.state.lock.acquire(key)
    busy = await _send(app, headers=_bearer(KEY_LC))
    assert busy.status_code == 409 and busy.json()["error"] == "thread_busy"
    await app.state.lock.release(key, token)
    assert (await _send(app, "", headers=_bearer(KEY_LC))).status_code == 400
    assert not (await app.state.v2_graph.aget_state(run_config("v2_" + key))).values
    for client, user, book in [(KEY_LC, "alice", "a"), (KEY_OWUI, "alice", "b"),
                               (KEY_LC, "bob", "c")]:
        response = await _send(app, headers=_bearer(client, user), job_id=book)
        assert response.json()["gaps"] == ["v2:analysis_unavailable"]
    assert await app.state.registry.jobs("librechat:alice") == ["a"]
    assert await app.state.registry.jobs("openwebui:alice") == ["b"]
    assert await app.state.registry.jobs("librechat:bob") == ["c"]
    assert not model.seen


@pytest.mark.parametrize("bad", ["unknown", "schema", "unmarked", "both"])
async def test_incompatible_or_dual_ownership_blocks_intake_before_writing(bad):
    app, model = _app("legacy", InMemorySaver())
    config = run_config("v2_" + KEY)
    binding = {"engine": "v2", "schema": "1"}
    if bad == "unknown":
        binding["engine"] = "other"
    if bad == "schema":
        binding["schema"] = "2"
    values = {"job_id": JOB} if bad == "unmarked" else {"session_binding": binding}
    await app.state.v2_graph.aupdate_state(config, values, as_node="check")
    if bad == "both":
        await app.state.graph.aupdate_state(run_config(KEY), {"job_id": JOB}, as_node="check")
    before = await app.state.v2_graph.aget_state(config)
    response = await _send(app, [_part("new.xlsx")])
    assert response.status_code == 409 and response.json()["error"] == "incompatible_session"
    assert not app.state.parser.uploads and not model.seen
    assert (await app.state.v2_graph.aget_state(config)).config == before.config


async def test_file_only_turn_pins_before_intake_and_preserves_the_book():
    saver = InMemorySaver()
    app, model = _app("v2", saver)
    app.state.parser.upload_ids["model.xlsx"] = JOB
    result = await _send(app, [_part("model.xlsx")])
    assert result.status_code == 200 and "загружена" in result.text and not model.seen
    restarted, model = _app("legacy", saver)
    result = await _send(restarted, "Покажи выручку.")
    assert result.json()["gaps"] == ["v2:analysis_unavailable"] and not model.seen
    state = await restarted.state.v2_graph.aget_state(run_config("v2_" + KEY))
    assert state.values["job_id"] == JOB
    assert not (await restarted.state.graph.aget_state(run_config(KEY))).values


async def test_pending_upload_remains_with_v2_after_changing_the_default():
    saver = InMemorySaver()
    app, model = _app("v2", saver, op_wait_sec=0.02, intake_poll_sec=0.01)
    parser = app.state.parser
    parser.upload_ids["budget.xlsx"] = JOB
    parser.upload_status = "running"
    parser.status_script = ["running"]
    result = await _send(app, [_part("budget.xlsx")])
    assert result.status_code == 200 and not model.seen
    config = run_config("v2_" + KEY)
    pending = await app.state.v2_graph.aget_state(config)
    assert pending.values["pending_op"]["job_id"] == JOB
    restarted, model = _app("legacy", saver)
    result = await _send(restarted, "")
    assert result.status_code == 200 and "готова" in result.text
    state = await restarted.state.v2_graph.aget_state(config)
    assert not state.values["pending_op"] and state.values["job_id"] == JOB
    assert restarted.state.parser.status_calls == [JOB]
    assert not model.seen


async def test_v2_failure_never_falls_back_or_changes_owner(monkeypatch):
    saver = InMemorySaver()
    app, model = _app("v2", saver)

    async def failed(*args, **kwargs):
        raise RedisError("unavailable")

    monkeypatch.setattr(app.state.v2_graph, "ainvoke", failed)
    assert (await _send(app)).status_code == 503
    assert not model.seen
    restarted, model = _app("legacy", saver)
    assert (await _send(restarted)).json()["gaps"] == ["v2:analysis_unavailable"]
    assert not model.seen
