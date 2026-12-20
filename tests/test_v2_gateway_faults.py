"""Fault injection at the HTTP boundary between the v2 engine and its gateway."""

import json

import httpx
import pytest
from langgraph.checkpoint.memory import MemorySaver

from finance_context_agent.app import create_app
from finance_context_agent.clients.llm import OpenAIChat
from finance_context_agent.clients.registry import MemoryBookRegistry
from finance_context_agent.settings import Settings
from finance_context_agent.v2.graph import build_v2_graph
from tests.test_v2_data import Parser, point
from tests.test_v2_engine import Legacy, Lock, chat
from tests.test_v2_gateway_probes import WIRES, response


def raw_find(wire, arguments, call_id):
    if wire == "native":
        fn = {"name": "find_rows", "arguments": arguments}
        message = {"tool_calls": [{"id": call_id, "type": "function", "function": fn}]}
    else:
        message = {"content": '{"name":"find_rows","arguments":' + arguments + "}"}
    return httpx.Response(200, json={"choices": [{"message": message}]})


async def run_fault(handler, wire):
    parser = Parser()
    parser.obs = [point()]
    discovery = []
    original = parser.list_rows

    async def list_rows(job):
        discovery.append(job)
        return await original(job)

    parser.list_rows = list_rows
    settings = Settings(_env_file=None, agent_engine="v2", v2_tool_mode=wire, auth_disabled=True)
    registry = MemoryBookRegistry({"local:local": ["b1"]})
    legacy = Legacy()
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        model = OpenAIChat("https://gateway.invalid", "", "synthetic", client=client)
        graph = build_v2_graph(parser, model, MemorySaver(), settings, registry=registry)
        app = create_app(settings, graph=legacy, v2_graph=graph, registry=registry, lock=Lock())
        reply = await chat(app, "Долг на листе Баланс за 2025Q3", job="b1")
    assert reply.status_code == 200 and not legacy.calls
    answer = reply.json()
    assert not answer["satisfactory"] and not answer["citations"]
    return answer["gaps"], len(discovery), parser.lookups


@pytest.mark.parametrize("wire", WIRES)
@pytest.mark.parametrize("fault", ["truncated", "unknown", "timeout"])
async def test_invalid_gateway_turn_never_returns_evidence(wire, fault):
    attempts = []

    def handler(request):
        attempts.append(request.url.path)
        uid = str(len(attempts))
        if fault == "timeout":
            raise httpx.ReadTimeout("synthetic timeout", request=request)
        if fault == "unknown":
            return response("not_a_tool", {}, wire, uid)
        return raw_find(wire, '{"query":"Долг","sheet":', uid)

    gaps, discoveries, reads = await run_fault(handler, wire)
    assert (discoveries, reads) == (0, 0)
    if fault == "timeout":
        assert len(attempts) == 1 and "v2:gateway_unavailable" in gaps
    else:
        assert 1 <= len(attempts) <= 3 and "v2:repair_limit" in gaps


@pytest.mark.parametrize("wire", WIRES)
async def test_duplicate_key_cannot_pick_another_sheet(wire):
    attempts = []

    def handler(request):
        attempts.append(request.url.path)
        if len(attempts) == 1:
            return raw_find(wire, '{"query":"Долг","sheet":"Долг","sheet":"Баланс"}', "first")
        raise httpx.ReadTimeout("stop after one proposal", request=request)

    gaps, discoveries, reads = await run_fault(handler, wire)
    assert len(attempts) == 2 and "v2:gateway_unavailable" in gaps
    assert (discoveries, reads) == (0, 0)


async def test_repeated_call_id_cannot_execute_a_second_action():
    attempts = []

    def handler(request):
        attempts.append(request.url.path)
        if len(attempts) == 1:
            return response("find_rows", {"query": "Долг", "sheet": "Баланс"}, "native", "same")
        if len(attempts) == 2:
            messages = json.loads(request.content)["messages"]
            assert messages[-1]["tool_call_id"] == "same"
            ref = json.loads(messages[-1]["content"])["data"]["rows"][0]["ref"]
            args = {"row_ref": ref, "periods": ["2025Q3"]}
            return response("read_series", args, "native", "same")
        raise httpx.ReadTimeout("stop after second proposal", request=request)

    gaps, discoveries, reads = await run_fault(handler, "native")
    assert len(attempts) == 3 and "v2:gateway_unavailable" in gaps
    assert discoveries >= 1 and reads == 0


@pytest.mark.parametrize("wire", WIRES)
async def test_two_action_names_cannot_dispatch_the_last_one(wire):
    def handler(request):
        action = '{"name":"list_books","name":"find_rows","arguments":{"query":"Долг"}}'
        if wire == "json":
            message = json.dumps({"content": action})
        else:
            message = '{"tool_calls":[{"type":"function","id":"a","function":' + action + "}]}"
        return httpx.Response(200, content='{"choices":[{"message":' + message + "}]}")

    gaps, discoveries, reads = await run_fault(handler, wire)
    assert "v2:repair_limit" in gaps
    assert (discoveries, reads) == (0, 0)


@pytest.mark.parametrize("failure", ["arguments", "truncated", "multiple", "same"])
@pytest.mark.parametrize(("new_id", "executes"), [("a", False), ("b", True)])
async def test_repair_after_rejected_response_must_use_fresh_id(failure, new_id, executes):
    attempts = []

    def handler(request):
        attempts.append(request.url.path)
        if len(attempts) == 1:
            if failure == "arguments":
                return raw_find("native", '{"query":', "a")
            raw = raw_find("native", '{"query":"Долг","sheet":"Баланс"}', "a").json()
            choice = raw["choices"][0]
            if failure == "truncated":
                choice["finish_reason"] = "length"
            else:
                calls = choice["message"]["tool_calls"]
                calls.insert(0, {**calls[0], "id": "a" if failure == "same" else "other"})
            return httpx.Response(200, json=raw)
        if len(attempts) == 2:
            return response("find_rows", {"query": "Долг", "sheet": "Баланс"}, "native", new_id)
        raise httpx.ReadTimeout("stop after repair", request=request)

    gaps, discoveries, reads = await run_fault(handler, "native")
    assert len(attempts) == 3 and "v2:gateway_unavailable" in gaps
    assert bool(discoveries) is executes and reads == 0
