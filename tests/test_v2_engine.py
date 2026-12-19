"""Public boundary: no invented chat text, per-dialogue engine and book ACLs."""

import json
from types import SimpleNamespace

import httpx
from langgraph.checkpoint.memory import MemorySaver

from finance_context_agent.app import create_app
from finance_context_agent.clients.registry import MemoryBookRegistry
from finance_context_agent.settings import Settings
from finance_context_agent.v2.graph import build_v2_graph
from finance_context_agent.v2.runtime import ToolRegistry


class Lock:
    async def acquire(self, key):
        return "owner"

    async def release(self, key, token):
        pass


class Legacy:
    def __init__(self):
        self.states = {}
        self.calls = []

    async def aget_state(self, config):
        k = config["configurable"]["thread_id"]
        return SimpleNamespace(values=self.states.get(k, {}), next=())

    async def ainvoke(self, payload, config, **kwargs):
        self.calls.append(payload)
        self.states[config["configurable"]["thread_id"]] = {"draft": "legacy", "satisfactory": True}


class Gateway:
    def __init__(self, replies):
        self.replies = list(replies)
        self.history = []

    async def complete(self, *, messages, tools=None):
        if "Независимо проверь" in messages[0]["content"]:
            if tools is None:
                return {"content": '{"name":"verify_answer","arguments":{"decision":"supported"}}'}
            return fn("verify_answer", {"decision": "supported"}, "verdict")
        self.history.append(messages)
        item = self.replies.pop(0)
        if callable(item):
            item = item(messages)
        return item


def fn(name, args, callid):
    return {
        "tool_calls": [
            {"id": callid, "name": name, "arguments": args, "raw": json.dumps(args), "error": None}
        ]
    }


def final_list(messages):
    result = json.loads(messages[-1]["content"])
    question = json.loads(messages[1]["content"])["question"]
    return fn("finish", {"parts": [{"quote": question, "refs": result["fact_refs"]}]}, "last")


def app_for(replies, *, mode="v2", wire="native", saver=None):
    settings = Settings(agent_engine=mode, v2_tool_mode=wire, auth_disabled=True)
    registry = MemoryBookRegistry({"local:local": ["a"]})
    model = Gateway(replies)
    parser = SimpleNamespace()

    async def summary(job):
        return {"source_name": "Финмодель.xlsx"}, "v1"

    parser.get_summary = summary
    v2 = build_v2_graph(
        parser, model, saver or MemorySaver(), settings, registry=registry, tools=ToolRegistry()
    )
    legacy = Legacy()
    app = create_app(settings, graph=legacy, v2_graph=v2, registry=registry, lock=Lock())
    return app, legacy, model


async def chat(app, text="Какие книги?", *, thread="chat1", stream=False, job=None):
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://fca.test"
    ) as client:
        return await client.post(
            "/v1/chat/completions",
            json={
                "messages": [{"role": "user", "content": text}],
                "thread_id": thread,
                "stream": stream,
                **({"job_id": job} if job else {}),
            },
        )


async def test_native_call_ids_evidence_and_pinned_rollback():
    app, old, llm = app_for(
        [
            fn("list_books", {}, "service-choice"),
            final_list,
            fn("list_books", {}, "again"),
            final_list,
        ]
    )
    result = (await chat(app)).json()
    assert result["satisfactory"] and "Финмодель.xlsx" in result["choices"][0]["message"]["content"]
    assert llm.history[1][-1]["tool_call_id"] == "service-choice"
    app.state.settings.agent_engine = "legacy"
    assert (await chat(app)).json()["satisfactory"] and not old.calls
    assert (await chat(app, thread="new")).json()["choices"][0]["message"]["content"] == "legacy"
    app.state.settings.agent_engine = "v2"
    assert (await chat(app, thread="new")).json()["choices"][0]["message"]["content"] == "legacy"


async def test_bare_prose_is_not_an_answer_and_budget_is_bounded():
    app, old, model = app_for([{"content": "EBITDA 999999", "tool_calls": []}] * 8)
    result = (await chat(app)).json()
    assert not result["satisfactory"] and "999999" not in result["choices"][0]["message"]["content"]
    assert len(model.history) <= 3 and not old.calls


async def test_unregistered_book_denied_before_model_or_registry_write():
    app, _, llm = app_for([])
    result = await chat(app, job="no-grant")
    assert result.status_code == 403
    assert await app.state.registry.jobs("local:local") == ["a"]
    assert not llm.history


async def test_unknown_ref_is_repairable_not_rendered():
    bad = fn("finish", {"parts": [{"quote": "Какие книги?", "refs": ["imaginary"]}]}, "wrong")
    app, _, model = app_for([bad, fn("list_books", {}, "list"), final_list])
    out = (await chat(app)).json()
    assert out["satisfactory"] and len(model.history) == 3
    assert "imaginary" not in out["choices"][0]["message"]["content"]


async def test_strict_json_wire_and_unverified_sse():
    def json_finish(messages):
        result = json.loads(messages[-1]["content"])
        return {
            "content": json.dumps(
                {
                    "name": "finish",
                    "arguments": {
                        "parts": [{"quote": "Какие книги?", "refs": result["fact_refs"]}]
                    },
                }
            )
        }

    app, _, model = app_for(
        [{"content": '{"name":"list_books","arguments":{}}'}, json_finish], wire="json"
    )
    result = await chat(app, stream=True)
    assert result.status_code == 200 and "[DONE]" in result.text
    assert len(model.history) == 2


async def test_clarification_survives_new_graph_and_default_rollback():
    store = MemorySaver()
    app, _, _ = app_for(
        [fn("clarify", {"question": "Какую книгу открыть?"}, "clarify")], saver=store
    )
    first = (await chat(app)).json()
    assert first["awaiting_user"] and not first["satisfactory"]
    second_app, old, model = app_for(
        [fn("list_books", {}, "list"), final_list], mode="legacy", saver=store
    )
    second = (await chat(second_app, "Сначала покажи список")).json()
    assert second["satisfactory"] and not second["awaiting_user"] and not old.calls
    assert any("Сначала покажи список" in str(x) for x in model.history[0])


def test_wrong_period_or_incomplete_compound_is_rejected():
    import pytest

    from finance_context_agent.v2.protocol import render
    from finance_context_agent.v2.runtime import Finish
    from finance_context_agent.v2.verify import assert_explicit_period

    facts = {"fact1": {"text": "EBITDA", "citations": [{"period_id": "2015Q2", "value": "20"}]}}
    requested = Finish.model_validate({"parts": [{"quote": "EBITDA 2015Q3?", "refs": ["fact1"]}]})
    with pytest.raises(ValueError, match="explicit_quarter"):
        assert_explicit_period(requested, facts)
    with pytest.raises(ValueError, match="uncovered_question"):
        render(requested, "EBITDA 2015Q3? И за 2016?", facts)


async def test_semantic_check_can_veto_genuine_but_irrelevant_fact():
    app, _, model = app_for([fn("list_books", {}, "a"), final_list, final_list, final_list])
    orig = model.complete

    async def rejected(*, messages, tools=None):
        if "Независимо проверь" in messages[0]["content"]:
            return fn("verify_answer", {"decision": "wrong_operation"}, "check")
        if messages and "question_and_proof_do_not_match" in messages[-1]["content"]:
            first = next(
                json.loads(x["content"])
                for x in messages
                if x["role"] == "tool" and "fact_refs" in x["content"]
            )
            return fn(
                "finish",
                {"parts": [{"quote": "Какие книги?", "refs": first["fact_refs"]}]},
                "retry",
            )
        return await orig(messages=messages, tools=tools)

    model.complete = rejected
    result = (await chat(app)).json()
    assert not result["satisfactory"] and not result["citations"]


async def test_redis_checkpoint_restart_when_opted_in():
    import os
    from uuid import uuid4

    import pytest
    from langgraph.checkpoint.redis.aio import AsyncRedisSaver

    env = os.environ.get("FCA_V2_TEST_REDIS")
    if not env:
        pytest.skip("set FCA_V2_TEST_REDIS to disposable Redis with Search + JSON")
    thread = uuid4().hex
    async with AsyncRedisSaver.from_conn_string(env) as saver:
        await saver.asetup()
        first, _, _ = app_for(
            [fn("clarify", {"question": "Какую книгу открыть?"}, "q")], saver=saver
        )
        res = await chat(first, thread=thread)
        assert res.status_code == 200 and res.json()["awaiting_user"]
    async with AsyncRedisSaver.from_conn_string(env) as saver:
        await saver.asetup()
        second, old, _ = app_for(
            [fn("list_books", {}, "list"), final_list], mode="legacy", saver=saver
        )
        res = await chat(second, thread=thread, text="Покажи мои книги")
        assert res.status_code == 200 and res.json()["satisfactory"] and not old.calls


async def test_attachment_without_confirmed_permission_never_reads_storage():
    from unittest.mock import AsyncMock

    from finance_context_agent.api.auth import Identity
    from finance_context_agent.api.routes.chat import _bytes_of
    from finance_context_agent.intake import Attachment

    client = SimpleNamespace(
        configured=True,
        file_owned_by=AsyncMock(return_value=False),
        file_content=AsyncMock(return_value=b"x"),
    )
    req = SimpleNamespace(app=SimpleNamespace(state=SimpleNamespace(openwebui=client)))
    attachment = Attachment(filename="test.xlsx", file_id="synthetic-test")
    own = Identity("openwebui", "local-user")
    data, _ = await _bytes_of(req, attachment, owner=own)
    assert data is None and client.file_content.await_count == 0
    client.file_owned_by.return_value = True
    data, _ = await _bytes_of(req, attachment, owner=own)
    assert data == b"x" and client.file_content.await_count == 1
