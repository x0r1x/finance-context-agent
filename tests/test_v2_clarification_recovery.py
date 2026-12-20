"""Synthetic public chat controls: a cautious planner asks first, with real FCA data tools."""

import json
from uuid import uuid4

import pytest
from langgraph.checkpoint.memory import MemorySaver

from finance_context_agent.app import create_app
from finance_context_agent.clients.registry import MemoryBookRegistry
from finance_context_agent.settings import Settings
from finance_context_agent.v2.graph import build_v2_graph
from finance_context_agent.v2.runtime import configured_tools
from tests.test_v2_data import Parser, point
from tests.test_v2_engine import Legacy, Lock, chat, fn

SHOW = "Покажи «Авансы» за 2025Q3."
FIRST = "Покажи строку «Авансы» на листе Баланс за 2025Q3."
NEXT = "А за 2025Q4?"
ASK = "На каком листе смотреть?"
GAP = "Покажи свободный прогноз."


class Cautious:
    def __init__(self, wire, *, insist=False):
        self.wire = wire
        self.insist = insist
        self.attempts = []
        self.actions = []

    async def complete(self, *, messages, tools=None):
        data = json.loads(messages[1]["content"])
        if "user_question" in data:
            assert data["parts"][0]["evidence"]
            return self.action("verify_answer", {"decision": "supported"})
        question = data["question"]
        results = []
        for msg in messages[2:]:
            if msg.get("role") in {"tool", "user"}:
                value = json.loads(msg["content"])
                results.append(value)
        if question == FIRST and not results:
            return self.action(
                "read_table",
                {"rows": [{"sheet": "Баланс", "label": "Авансы"}], "periods": ["2025Q3"]},
            )
        if question == GAP:
            return self.action("finish", {"parts": [{"quote": GAP, "missing": True}]})
        found = next((r for r in results if r.get("fact_refs")), None)
        if found:
            return self.action(
                "finish", {"parts": [{"quote": question, "refs": found["fact_refs"]}]}
            )
        deferred = next((r for r in results if r.get("status") == "check_before_asking"), None)
        if deferred and len(results) == 1 and not self.insist:
            assert deferred["instruction"]
            if question == SHOW:
                return self.action("find_rows", {"query": "Авансы"})
            if question == NEXT:
                source = deferred["previous_cell"]
                assert source["cell"] == "J4"
                return self.action(
                    "read_table",
                    {
                        "rows": [{"sheet": source["sheet"], "label": source["label"]}],
                        "periods": ["2025Q4"],
                    },
                )
        lookup = next((r for r in results if "rows" in (r.get("data") or {})), None)
        if lookup and lookup["status"] == "ok":
            (r,) = lookup["data"]["rows"]
            assert r["selectable"]
            return self.action("read_series", {"row_ref": r["ref"], "periods": ["2025Q3"]})
        self.attempts.append((question, bool(deferred)))
        # These optional fields are substantive: a sheet lookup isn't a method/user preference.
        support = (
            any("slot" in t["function"]["parameters"].get("properties", {}) for t in tools)
            if tools
            else '"slot"' in messages[0]["content"]
        )
        return self.action("clarify", {"question": ASK, **({"slot": "sheet"} if support else {})})

    def action(self, name, args):
        self.actions.append(name)
        if self.wire == "json":
            return {"content": json.dumps({"name": name, "arguments": args})}
        return fn(name, args, uuid4().hex)


def make_app(wire="native", *, duplicate=False, insist=False, budget=8):
    p = Parser()
    p.rows = [dict(row_key="b", label="Авансы", sheet="Баланс", label_path=[], axis_ids=["fy"])]
    if duplicate:
        p.rows.append(
            dict(row_key="a", label="Авансы", sheet="Смета", label_path=[], axis_ids=["y"])
        )
    p.obs = [
        point(value="13", cell="J4")
        | {
            "label": "Авансы",
            "timeline": {"axis_id": "fy", "start_date": "2025-07-01", "end_date": "2025-09-30"},
        },
        point(period="2025Q4", value="27", cell="K4")
        | {
            "label": "Авансы",
            "timeline": {"axis_id": "fy", "start_date": "2025-10-01", "end_date": "2025-12-31"},
        },
    ]
    settings = Settings(
        agent_engine="v2", v2_tool_mode=wire, auth_disabled=True, v2_model_calls=budget
    )
    registry = MemoryBookRegistry({"local:local": ["b1"]})
    llm = Cautious(wire, insist=insist)
    graph = build_v2_graph(
        p, llm, MemorySaver(), settings, registry=registry, tools=configured_tools()
    )
    return create_app(settings, graph=Legacy(), v2_graph=graph, registry=registry, lock=Lock()), llm


@pytest.mark.parametrize("wire", ["native", "json"])
async def test_named_row_looked_up_before_interrupt(wire):
    app, llm = make_app(wire)
    answer = (await chat(app, SHOW, job="b1")).json()
    assert answer["satisfactory"] and not answer["awaiting_user"]
    assert [(c["cell"], c["value"]) for c in answer["citations"]] == [("J4", "13")]
    assert llm.attempts == [(SHOW, False)]


@pytest.mark.parametrize("wire", ["native", "json"])
async def test_period_only_followup_reuses_last_visible_subject_but_fresh_cell(wire):
    app, llm = make_app(wire)
    assert (await chat(app, FIRST, job="b1")).json()["satisfactory"]
    answer = (await chat(app, NEXT, job="b1")).json()
    assert answer["satisfactory"] and not answer["awaiting_user"]
    assert [(c["cell"], c["value"]) for c in answer["citations"]] == [("K4", "27")]
    assert llm.attempts == [(NEXT, False)]


async def test_real_choice_after_catalog_search_remains_one_question():
    app, llm = make_app(duplicate=True)
    answer = (await chat(app, SHOW, job="b1")).json()
    assert answer["awaiting_user"] and not answer["satisfactory"] and not answer["citations"]
    assert llm.attempts == [(SHOW, False)]
    # Lookup really ran: it found two records, and no guess was shown.
    assert llm.actions == ["clarify", "find_rows"]


@pytest.mark.parametrize("intervening", [True, False])
async def test_no_carry_after_gap_or_explicit_new_subject(intervening):
    app, llm = make_app()
    assert (await chat(app, FIRST, job="b1")).json()["satisfactory"]
    if intervening:
        assert not (await chat(app, GAP, job="b1")).json()["satisfactory"]
    question = NEXT if intervening else "А за 2025Q4 по прогнозу другой книги?"
    answer = (await chat(app, question, job="b1")).json()
    assert answer["awaiting_user"] and llm.attempts == [(question, False)]


async def test_short_budget_does_not_spend_last_slots_deflecting_clarify():
    app, llm = make_app(budget=3)
    answer = (await chat(app, SHOW, job="b1")).json()
    assert answer["awaiting_user"] and llm.attempts == [(SHOW, False)]


async def test_planner_still_uncertain_shows_original_question_without_retry():
    app, llm = make_app(insist=True)
    answer = (await chat(app, SHOW, job="b1")).json()
    assert answer["awaiting_user"] and not answer["citations"]
    assert llm.attempts == [(SHOW, False), (SHOW, True)]
    assert llm.actions == ["clarify", "clarify"]


def test_recovered_identity_is_not_proved_by_equal_value_or_neighboring_source():
    from finance_context_agent.v2.clarification import recovery_result_matches

    a = {
        "job_id": "j",
        "snapshot": "v1",
        "sheet": "T",
        "row_key": "a",
        "cell": "J4",
        "period_id": "2036Q4",
        "basis": "standalone_quarter",
        "scenario": "actual",
        "timeline": {"axis_id": "f"},
        "unit": {"currency": "RUB"},
    }
    hint = {"phase": "period_read", "previous_cell": a, "wanted_period": "2037Q1"}
    fresh = a | {
        "period_id": "2037Q1",
        "cell": "K4",
        "value": 0,
        "timeline": {
            "axis_id": "f",
            "start_date": "2037-01-01",
            "end_date": "2037-03-31",
        },
    }

    def result(**overrides):
        return {"status": "ok", "facts": [{"citations": [fresh | overrides]}]}

    assert recovery_result_matches(hint, result())
    for wrong in (
        {"job_id": "j2"},
        {"snapshot": "v2"},
        {"sheet": "T2"},
        {"row_key": "b"},
        {"period_id": "2036Q4"},
        {"scenario": "plan"},
        {"timeline": {"axis_id": "m"}},
        {"unit": {"currency": "JPY"}},
    ):
        assert not recovery_result_matches(hint, result(**wrong))
