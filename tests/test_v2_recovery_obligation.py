"""Source and basis obligations survive model proposal errors and a willing verifier."""

import json

import pytest
from langgraph.checkpoint.memory import MemorySaver

from finance_context_agent.app import create_app
from finance_context_agent.clients.registry import MemoryBookRegistry
from finance_context_agent.settings import Settings
from finance_context_agent.v2.graph import build_v2_graph
from tests.test_v2_data import Parser, point
from tests.test_v2_engine import Legacy, Lock, chat, fn

FIRST = "На листе «Баланс» покажи «Сборы» отдельно за квартал 2025Q4."
FOLLOW = "А за предыдущий квартал?"
QUERY = "Покажи «Сборы» за 2025Q3."
OTHER = "И отдельно вложения за тот же квартал."
ASK = "На каком листе искать?"


def read(label="Сборы", period="2025Q3", basis="standalone_quarter"):
    return "read_table", {
        "rows": [{"label": label, "sheet": "Баланс", **({"basis": basis} if basis else {})}],
        "periods": [period],
    }


def make_app(wire, mode):
    p = Parser()
    p.rows = [
        dict(row_key=key, label=label, sheet="Баланс", label_path=["Отчет"], axis_ids=["fy"])
        for key, label in [("b", "Сборы"), ("a", "Вложения")]
    ]

    def item(period, cell, value, start, key="b", label="Сборы"):
        end = "2025-12-31" if period.endswith("4") else "2025-09-30"
        return point(period=period, cell=cell, value=value) | {
            "row_key": key,
            "label": label,
            "timeline": {"axis_id": "fy", "start_date": start, "end_date": end},
        }

    p.obs = [
        item("2025Q4", "P7", "140", "2025-10-01"),
        item("2025Q3", "M7", "110", "2025-07-01"),
        item("2025Q3", "N7", "310", "2025-01-01"),
        item("2025Q3", "M8", "890", "2025-07-01", "a", "Вложения"),
    ]
    actions = []

    class Planner:
        async def complete(self, *, messages, tools=None):
            body = json.loads(messages[1]["content"])
            if "user_question" in body:
                return self.call("verify_answer", {"decision": "supported"})
            q = body["question"]
            results = [
                json.loads(m["content"])
                for m in messages[2:]
                if m["role"] in {"tool", "user"} and m.get("content")
            ]
            hint = next((r for r in results if r.get("status") == "check_before_asking"), None)
            facts = [r["fact_refs"] for r in results if r.get("fact_refs")]
            if facts:
                if mode in ("late_wrong", "compound") and len(facts) == 1 and q != FIRST:
                    return self.call(*read("Вложения"))
                parts = [{"quote": q if mode != "compound" else QUERY, "refs": facts[-1]}]
                if mode == "compound":
                    parts[0]["refs"] = facts[0]
                    parts.append({"quote": OTHER, "refs": facts[1]})
                return self.call("finish", {"parts": parts})
            if q == FIRST:
                return self.call(*read(period="2025Q4"))
            if not hint:
                return self.call("clarify", {"question": ASK, "slot": "sheet"})
            if q == FOLLOW:
                return self.call(*read(basis="year_to_date" if mode == "wrong_basis" else None))
            if mode == "broken_wire":
                actions.append("broken")
                return {"content": "no action"}
            if mode == "broken_schema":
                return self.call("find_rows", {"query": "Сборы", "sheet": 42})
            if not any((r.get("data") or {}).get("rows") for r in results):
                return self.call("find_rows", {"query": "Сборы"})
            return self.call(*read("Вложения" if mode == "early_wrong" else "Сборы"))

        def call(self, name, args):
            actions.append(name)
            if wire == "native":
                return fn(name, args, "call")
            return {"content": json.dumps({"name": name, "arguments": args})}

    settings = Settings(agent_engine="v2", v2_tool_mode=wire, auth_disabled=True)
    registry = MemoryBookRegistry({"local:local": ["b1"]})
    graph = build_v2_graph(p, Planner(), MemorySaver(), settings, registry=registry)
    app = create_app(settings, graph=Legacy(), v2_graph=graph, registry=registry, lock=Lock())
    return app, actions


@pytest.mark.parametrize("wire", ["native", "json"])
@pytest.mark.parametrize(
    "mode", ["wrong_basis", "early_wrong", "late_wrong", "broken_schema", "broken_wire"]
)
async def test_unsafe_recovery_proposal_falls_back_once_without_answer(wire, mode):
    app, actions = make_app(wire, mode)
    if mode == "wrong_basis":
        previous = (await chat(app, FIRST, job="b1")).json()
        assert previous["satisfactory"] and [c["cell"] for c in previous["citations"]] == ["P7"]
    answer = (await chat(app, FOLLOW if mode == "wrong_basis" else QUERY, job="b1")).json()
    assert answer["awaiting_user"] and not answer["satisfactory"] and not answer["citations"]
    assert answer["choices"][0]["message"]["content"] == ASK
    if mode.startswith("broken_"):
        assert len(actions) == 2


@pytest.mark.parametrize("wire", ["native", "json"])
async def test_recovered_label_does_not_swallow_compound_obligation(wire):
    app, _ = make_app(wire, "compound")
    answer = (await chat(app, QUERY + " " + OTHER, job="b1")).json()
    assert answer["satisfactory"] and not answer["awaiting_user"]
    assert [(c["cell"], c["value"]) for c in answer["citations"]] == [("M7", "110"), ("M8", "890")]
