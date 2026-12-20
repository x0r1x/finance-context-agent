"""Stage 0. Synthetic gateway contract checks. Live tests require explicit opt-in."""

import json
import os
import re

import httpx
import pytest
from langgraph.checkpoint.memory import MemorySaver

from finance_context_agent.app import create_app
from finance_context_agent.clients.gateway import model_tls_context
from finance_context_agent.clients.llm import OpenAIChat
from finance_context_agent.clients.registry import MemoryBookRegistry
from finance_context_agent.settings import Settings
from finance_context_agent.v2.graph import build_v2_graph
from finance_context_agent.v2.protocol import decode
from finance_context_agent.v2.runtime import ToolRegistry, canonical
from finance_context_agent.v2.tools.data import data_specs, execute_data
from tests.test_v2_data import Parser, point
from tests.test_v2_engine import Legacy, Lock, chat

WIRES = ("native", "json")
CASES = ("lookup", "repair", "clarify")


def response(name, arguments, wire, uid):
    """Emulate the gateway HTTP envelope before OpenAIChat normalizes it."""
    if wire == "json":
        message = {"content": canonical({"name": name, "arguments": arguments})}
    else:
        fn = {"name": name, "arguments": canonical(arguments)}
        message = {"tool_calls": [{"id": uid, "type": "function", "function": fn}]}
    return httpx.Response(200, json={"choices": [{"message": message}]})


def gateway(wire, case):
    def handler(request):
        payload = json.loads(request.content)
        assert ("tools" in payload) == (wire == "native")
        history = payload["messages"]
        user = json.loads(history[1]["content"])
        if "user_question" in user:
            return response("verify_answer", {"decision": "supported"}, wire, "judge")
        if len(history) == 2:
            args = {"query": "Долг"}
            if case != "clarify":
                args["sheet"] = "Баланс"
            return response("find_rows", args, wire, "search")
        result = json.loads(history[-1]["content"])
        if result["status"] == "ambiguous":
            return response(
                "clarify",
                {"question": "На листе Баланс или Финансирование?", "slot": "sheet"},
                wire,
                "ask",
            )
        if "rows" in result.get("data", {}):
            ref = result["data"]["rows"][0]["ref"]
            return response("read_series", {"row_ref": ref, "periods": ["2025Q3"]}, wire, "read")
        if result["status"] == "invalid":
            assert result["code"] == "arguments_do_not_match_schema"
            ref = json.loads(history[-3]["content"])["data"]["rows"][0]["ref"]
            args = {"row_ref": ref, "periods": ["2025Q3"]}
            return response("read_series", args, wire, "corrected")
        assert result["status"] == "ok"
        if case == "lookup" and "observations" in result["data"]:
            obs = result["data"]["observations"][0]["ref"]
            return response("inspect_formula", {"observation_ref": obs}, wire, "formula")
        refs = result["fact_refs"]
        if case == "lookup":
            refs = json.loads(history[-3]["content"])["fact_refs"] + refs
        part = {"quote": user["question"], "refs": refs}
        return response("finish", {"parts": [part]}, wire, "finish")

    return handler


def strict_json(raw):
    def unique(pairs):
        assert len(pairs) == len(dict(pairs)), "duplicate gateway field"
        return dict(pairs)

    def reject_constant(_):
        raise AssertionError("non-JSON numeric constant")

    return json.loads(raw, object_pairs_hook=unique, parse_constant=reject_constant)


class Probe:
    """Record actions. In the repair probe seed one malformed read before the next turn."""

    def __init__(self, model, wire, case):
        self.model, self.wire, self.case = model, wire, case
        self.actions = []
        self.ids = set()
        self.original_id = None
        self.last_id = None
        self.ref = None
        self.observation_ref = None
        self.choices = set()

    async def capture(self, reply):
        # A locally synthesized call-0 must not pass for an ID issued by the gateway.
        if not reply.is_success:
            return
        (choice,) = strict_json(await reply.aread())["choices"]
        assert choice.get("finish_reason") not in {"length", "content_filter"}
        message = choice["message"]
        if self.wire == "native":
            (call,) = message["tool_calls"]
            self.original_id = call.get("id")
            assert isinstance(self.original_id, str) and self.original_id.strip()
            assert isinstance(strict_json(call["function"]["arguments"]), dict)
        else:
            assert not message.get("tool_calls")
            body = strict_json(message["content"])
            assert set(body) == {"name", "arguments"} and isinstance(body["arguments"], dict)

    async def complete(self, *, messages, tools=None):
        if len(messages) > 2 and self.wire == "native" and messages[-1]["role"] == "tool":
            previous = messages[-2]["tool_calls"][0]["id"]
            assert messages[-1]["tool_call_id"] == previous == self.last_id
        if self.actions == ["find_rows"] and self.case == "repair":
            # Send the issued reference but deliberately omit the mandatory periods.
            args = {"row_ref": self.ref}
            if self.wire == "json":
                result = {"content": canonical({"name": "read_series", "arguments": args})}
            else:
                call = {"id": "injected", "name": "read_series", "arguments": args}
                result = {"tool_calls": [call]}
                self.original_id = call["id"]
        else:
            self.original_id = None
            result = await self.model.complete(messages=messages, tools=tools)
        call = decode(result, self.wire, len(self.actions) + 1)
        if self.wire == "native":
            assert call["id"] == self.original_id
        assert call["id"] not in self.ids
        self.ids.add(call["id"])
        self.last_id = call["id"]
        self.actions.append(call["name"])
        if call["name"] == "read_series":
            assert call["args"]["row_ref"] == self.ref
        if call["name"] == "inspect_formula":
            assert self.observation_ref and call["args"]["observation_ref"] == self.observation_ref
        if call["name"] == "clarify":
            assert call["args"]["slot"] == "sheet"
        return result

    def record(self, result):
        if self.case == "clarify":
            assert result["status"] == "ambiguous"
            rows = result["data"]["rows"]
            assert len(rows) == 2 and all(r["label"] == "Долг" for r in rows)
            self.choices = {r["sheet"] for r in rows}
            assert self.choices == {"Баланс", "Финансирование"}
            assert all(not r["selectable"] and r["axes"] for r in rows)
        if result["status"] == "ok" and "rows" in result["data"]:
            self.ref = result["data"]["rows"][0]["ref"]
        if result["status"] == "ok" and "observations" in result["data"]:
            self.observation_ref = result["data"]["observations"][0]["ref"]


async def exercise(model, wire, case):
    # Only synthetic book data and read-only tools. No external parser or FAS.
    class TwoSheets(Parser):
        async def get_summary(self, job):
            return {"sheets": [r["sheet"] for r in self.rows]}, self.etag

        async def get_axes(self, job):
            data, version = await super().get_axes(job)
            data["axes"].append({**data["axes"][0], "id": "debt", "sheet": self.rows[0]["sheet"]})
            return data, version

    parser = TwoSheets()
    # A mention of the row label must not count as a choice of sheet.
    parser.rows[0]["sheet"] = "Финансирование"
    parser.rows[0]["axis_ids"] = ["debt"]
    parser.obs = [point()]
    parser.obs[0]["formula"] = {
        "text": "=J3+10",
        "precedents_total": 1,
        "precedents": [{"cell": "Баланс!J3", "depth": 1}],
    }
    probe = Probe(model, wire, case)

    async def read(name, args, ctx):
        result = await execute_data(name, args, ctx)
        probe.record(result)
        return result

    tools = ToolRegistry()
    names = ("find_rows", "read_series", "inspect_formula")
    tools.register({k: data_specs()[k] for k in names}, read)
    settings = Settings(_env_file=None, agent_engine="v2", v2_tool_mode=wire, auth_disabled=True)
    registry = MemoryBookRegistry({"local:local": ["b1"]})
    graph = build_v2_graph(parser, probe, MemorySaver(), settings, registry=registry, tools=tools)
    old = Legacy()
    app = create_app(settings, graph=old, v2_graph=graph, registry=registry, lock=Lock())
    question = "Покажи строку «Долг» за 2025Q3"
    if case != "clarify":
        question += " на листе «Баланс»"
    if case == "lookup":
        question += " и формулу этой ячейки"
    hooks = model._client.event_hooks["response"]
    hooks.append(probe.capture)
    try:
        reply = await chat(app, question, job="b1")
    finally:
        hooks.remove(probe.capture)
    assert reply.status_code == 200 and not old.calls
    answer = reply.json()
    if case == "clarify":
        assert probe.actions == ["find_rows", "clarify"]
        assert answer["awaiting_user"] and not answer["satisfactory"] and not answer["citations"]
        question = answer["choices"][0]["message"]["content"].casefold()
        assert probe.choices and all(
            re.search(rf"\b{re.escape(sheet.casefold())}\b", question) for sheet in probe.choices
        )
        assert parser.lookups == 0
    else:
        assert probe.actions == (
            ["find_rows"]
            + ["read_series"] * (2 if case == "repair" else 1)
            + (["inspect_formula"] if case == "lookup" else [])
            + ["finish", "verify_answer"]
        )
        assert probe.ref and parser.lookups == (2 if case == "lookup" else 1)
        assert answer["satisfactory"] and not answer["gaps"]
        assert answer["citations"]
        for citation in answer["citations"]:
            assert (citation["sheet"], citation["cell"], citation["period_id"]) == (
                "Баланс",
                "J4",
                "2025Q3",
            )
            assert citation["value"] == "120" and citation["scale_factor"] == 1000
        assert "120" in answer["choices"][0]["message"]["content"]
        if case == "lookup":
            assert "=J3+10" in answer["choices"][0]["message"]["content"]


@pytest.mark.parametrize("wire", WIRES)
@pytest.mark.parametrize("case", CASES)
async def test_gateway_contract(wire, case):
    async with httpx.AsyncClient(transport=httpx.MockTransport(gateway(wire, case))) as client:
        await exercise(OpenAIChat("https://gateway.invalid", "", "test", client=client), wire, case)


@pytest.mark.skipif(os.getenv("FCA_V2_LIVE_GATEWAY") != "1", reason="opt-in synthetic LiteLLM")
@pytest.mark.parametrize("wire", WIRES)
@pytest.mark.parametrize("case", CASES)
async def test_live_gateway_contract(wire, case):
    if not os.getenv("LLM_BASE_URL") or not os.getenv("LLM_MODEL"):
        pytest.fail("Set LLM_BASE_URL and LLM_MODEL in the approved test environment")
    cfg = Settings(_env_file=None)
    model = OpenAIChat(
        cfg.llm_base_url,
        cfg.llm_api_key,
        cfg.llm_model,
        timeout=cfg.llm_timeout_sec,
        tls_context=model_tls_context(cfg.tls_cert_path),
        temperature=cfg.llm_temperature,
    )
    try:
        await exercise(model, wire, case)
    finally:
        await model.aclose()
