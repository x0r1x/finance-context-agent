"""Source and basis obligations survive model proposal errors and a willing verifier."""

import json
from uuid import uuid4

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
QUERY = "Покажи «Сборы» отдельно за квартал 2025Q3."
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
                return fn(name, args, uuid4().hex)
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


BASIS_Q1 = "Покажи «Сборы» за 2038Q1."
BASIS_Q2 = "Покажи «Сборы» за 2038Q2."
NEXT_Q2 = "А за следующий квартал?"
QUARTERLY = " отдельно за квартал"


def basis_app(wire, prior, model_basis, *, sole=False, missing_left=False, negated_compound=False):
    p = Parser()
    p.rows = [
        dict(row_key=key, label=name, sheet="Баланс", label_path=[], axis_ids=["fy"])
        for key, name in [("b", "Сборы"), ("c", "Гарантии")]
    ]

    def observation(period, cell, value, start, *, key="b", label="Сборы"):
        end = "2038-03-31" if period.endswith("1") else "2038-06-30"
        return point(period=period, cell=cell, value=value) | {
            "row_key": key,
            "label": label,
            "timeline": {"axis_id": "fy", "start_date": start, "end_date": end},
        }

    p.obs = [
        observation("2038Q1", "E3", "33", "2038-01-01"),
        observation("2038Q2", "F3", "120", "2038-04-01"),
        observation(
            "2038Q2",
            "F18",
            "18",
            "2038-01-01" if negated_compound else "2038-04-01",
            key="c",
            label="Гарантии",
        ),
    ]
    if not sole or model_basis == "year_to_date":
        p.obs.append(observation("2038Q2", "G3", "153", "2038-01-01"))
    if sole and model_basis == "year_to_date":
        p.obs = [obs for obs in p.obs if obs["source"]["cell"] != "F3"]
    if missing_left:
        p.obs[1].update(value=None, value_status="empty")

    class Planner:
        async def complete(self, *, messages, tools=None):
            req = json.loads(messages[1]["content"])
            if "user_question" in req:
                return self.call("verify_answer", {"decision": "supported"})
            q = req["question"]
            results = [
                json.loads(m["content"])
                for m in messages[2:]
                if m["role"] in {"tool", "user"} and m.get("content")
            ]
            if not results:
                if q == prior:
                    return self.call(*read(period="2038Q1", basis=model_basis))
                return self.call("clarify", {"question": ASK, "slot": "sheet"})
            facts = [r["fact_refs"] for r in results if r.get("fact_refs")]
            if facts:
                refs = facts[-1]
                if negated_compound and len(refs) == 1:
                    # The disallowed cumulative value is now rejected at read time.
                    # Keep the original two-fact adversarial path for regressions.
                    parts = [
                        {"quote": NEGATED_Q2, "missing": True},
                        {"quote": "И Гарантии за 2038Q2.", "refs": refs},
                    ]
                elif negated_compound:
                    parts = [
                        {"quote": NEGATED_Q2, "refs": refs[:1]},
                        {"quote": "И Гарантии за 2038Q2.", "refs": refs[1:]},
                    ]
                elif missing_left:
                    parts = [
                        {"quote": BASIS_Q2, "missing": True},
                        {"quote": "И Гарантии за 2038Q2.", "refs": refs},
                    ]
                else:
                    parts = [{"quote": q, "refs": refs}]
                return self.call("finish", {"parts": parts})
            if q == NEXT_Q2:
                return self.call(*read(period="2038Q2", basis=model_basis))
            if (missing_left or negated_compound) and any(
                (r.get("data") or {}).get("rows") for r in results
            ):
                return self.call(
                    "read_table",
                    {
                        "rows": [
                            {"sheet": "Баланс", "label": label} for label in ["Сборы", "Гарантии"]
                        ],
                        "periods": ["2038Q2"],
                    },
                )
            if any((r.get("data") or {}).get("rows") for r in results):
                return self.call(*read(period="2038Q2", basis=model_basis))
            return self.call("find_rows", {"query": "Сборы"})

        def call(self, name, args):
            if wire == "native":
                return fn(name, args, uuid4().hex)
            return {"content": json.dumps({"name": name, "arguments": args})}

    settings = Settings(agent_engine="v2", v2_tool_mode=wire, auth_disabled=True)
    registry = MemoryBookRegistry({"local:local": ["b1"]})
    graph = build_v2_graph(p, Planner(), MemorySaver(), settings, registry=registry)
    return create_app(settings, graph=Legacy(), v2_graph=graph, registry=registry, lock=Lock())


@pytest.mark.parametrize("wire", ["native", "json"])
@pytest.mark.parametrize("basis", ["year_to_date", "standalone_quarter"])
@pytest.mark.parametrize("follow", [True, False])
async def test_hidden_planner_basis_cannot_narrow_recovery(wire, basis, follow):
    app = basis_app(wire, BASIS_Q1, basis)
    if follow:
        prior = (await chat(app, BASIS_Q1, job="b1")).json()
        assert prior["satisfactory"] and [(c["cell"], c["value"]) for c in prior["citations"]] == [
            ("E3", "33")
        ]
    result = (await chat(app, NEXT_Q2 if follow else BASIS_Q2, job="b1")).json()
    assert result["awaiting_user"] and not result["satisfactory"] and not result["citations"]


@pytest.mark.parametrize("wire", ["native", "json"])
@pytest.mark.parametrize(
    "explicit,follow", [(True, True), (True, False), (False, True), (False, False)]
)
async def test_explicit_basis_or_unique_observation_removes_need_to_ask(wire, explicit, follow):
    prior = BASIS_Q1.rstrip(".") + QUARTERLY + "." if explicit else BASIS_Q1
    question = BASIS_Q2.rstrip(".") + QUARTERLY + "." if explicit else BASIS_Q2
    app = basis_app(wire, prior, "standalone_quarter", sole=not explicit)
    if follow:
        assert (await chat(app, prior, job="b1")).json()["satisfactory"]
    result = (await chat(app, NEXT_Q2 if follow else question, job="b1")).json()
    assert result["satisfactory"] and not result["awaiting_user"]
    assert [(c["cell"], c["value"]) for c in result["citations"]] == [("F3", "120")]


@pytest.mark.parametrize("wire", ["native", "json"])
async def test_missing_named_row_does_not_hide_distinct_proven_sibling(wire):
    app = basis_app(wire, BASIS_Q1, "standalone_quarter", sole=True, missing_left=True)
    question = BASIS_Q2 + " И Гарантии за 2038Q2."
    result = (await chat(app, question, job="b1")).json()
    assert not result["satisfactory"] and not result["awaiting_user"]
    assert [(c["cell"], c["value"]) for c in result["citations"]] == [("F18", "18")]
    assert "v2:part_unconfirmed" in result["gaps"]


@pytest.mark.parametrize(
    "text",
    [
        "Покажи строку «Сборы нарастающим итогом» за 2038Q2.",
        "Покажи «Сборы» и Гарантии нарастающим итогом.",
        "Покажи «Сборы». Гарантии нарастающим итогом.",
        "Покажи «Сборы» не нарастающим итогом.",
    ],
)
def test_literal_names_compounds_or_negation_are_not_explicit_inheritance(text):
    from finance_context_agent.v2.clarification import _requested_basis

    assert _requested_basis(text) == (None if text.startswith("Покажи строку") else "unsupported")


NEGATED_Q2 = BASIS_Q2.rstrip(".") + " не нарастающим итогом."


@pytest.mark.parametrize("wire", ["native", "json"])
@pytest.mark.parametrize("negated", [True, False])
async def test_negation_blocks_even_a_unique_cumulative_value(wire, negated):
    app = basis_app(wire, BASIS_Q1, "year_to_date", sole=True)
    answer = (await chat(app, NEGATED_Q2 if negated else BASIS_Q2, job="b1")).json()
    if negated:
        assert answer["awaiting_user"] and not answer["satisfactory"] and not answer["citations"]
    else:
        assert answer["satisfactory"] and not answer["awaiting_user"]
        assert [(c["cell"], c["value"]) for c in answer["citations"]] == [("G3", "153")]


@pytest.mark.parametrize("wire", ["native", "json"])
async def test_unsupported_basis_part_does_not_suppress_independent_sibling(wire):
    app = basis_app(wire, BASIS_Q1, "year_to_date", sole=True, negated_compound=True)
    question = NEGATED_Q2 + " И Гарантии за 2038Q2."
    answer = (await chat(app, question, job="b1")).json()
    assert not answer["satisfactory"] and not answer["awaiting_user"]
    assert [(c["cell"], c["value"]) for c in answer["citations"]] == [("F18", "18")]
    assert "v2:part_unconfirmed" in answer["gaps"]


@pytest.mark.parametrize("wire", ["native", "json"])
async def test_unsupported_basis_from_preceding_answer_cannot_be_inherited(wire):
    prior = BASIS_Q1.rstrip(".") + " не нарастающим итогом."
    app = basis_app(wire, prior, "year_to_date", sole=True)
    # The ordinary non-recovery route is unchanged; no extrapolation from its one Q1 cell.
    assert (await chat(app, prior, job="b1")).json()["satisfactory"]
    answer = (await chat(app, NEXT_Q2, job="b1")).json()
    assert answer["awaiting_user"] and not answer["satisfactory"] and not answer["citations"]
