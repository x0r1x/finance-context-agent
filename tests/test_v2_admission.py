"""One server admission per request, including direct compute and pre-lookup pauses."""

import json

import pytest
from langgraph.checkpoint.memory import MemorySaver

from finance_context_agent.v2.runtime import configured_tools
from finance_context_agent.v2.tools.data import execute_data
from tests.test_v2_engine import Gateway
from tests.test_v2_scope_dialogue import (
    LABEL,
    OPEN,
    YEARS,
    Annual,
    action,
    application,
    finish,
    focus,
    previous,
    send,
)
from tests.test_v2_task_scope import context


def state(saver):
    return next(saver.list(None)).checkpoint["channel_values"]


def proposal(operation="read", *, role="keep", quote="2023–2027", **extra):
    return {"operation": operation, "grounds": [{"role": role, "quote": quote}], **extra}


def table(**extra):
    return dict(rows=[{"sheet": "Баланс", "label": LABEL}], periods=YEARS, **extra)


@pytest.mark.parametrize("scoped", [True, False])
def test_proposals_only_on_scope_actions(scoped):
    tools = configured_tools(scoped=scoped)
    offered = {
        name for name, (schema, _) in tools.specs.items() if "interpretation" in schema.model_fields
    }
    expected = {"read_table", "read_series", "find_rows", "compute", "clarify"}
    assert offered == (expected if scoped else set())


@pytest.mark.parametrize("wire", ["native", "json"])
async def test_admitted_read_and_first_compute_survive_restart_and_replay(wire):
    parser, saver, seen = Annual(reverse=True), MemorySaver(), []
    done = finish(wire, seen)
    lookup = {"query": LABEL, "interpretation": proposal(), "task": [{"quote": OPEN}]}

    def read(messages):
        [row] = previous(messages)["data"]["rows"]
        return action(wire, "read_series", {"row_ref": row["ref"], "periods": YEARS}, "read")

    gw = Gateway([action(wire, "find_rows", lookup, "lookup"), read, done])
    app = application(parser, gw, saver, wire)
    first = await send(app, OPEN, "first")
    assert first["satisfactory"] and len(first["citations"]) == 5
    [accepted] = state(saver)["task"]["requirements"]
    assert accepted["grounds"][0]["quote"] == "2023–2027"
    q = "Исключи 2025 год. Где минимум?"

    def compute(messages):
        current = focus(messages)
        [saved] = current["scopes"]
        [period] = current["parameters"]
        scope = saved["scope_ref"]
        return action(
            wire,
            "compute",
            {
                "scope": scope,
                "select": [{"exclude": {"periods": period}}],
                "expr": {"min": saved["series_ref"]},
                "interpretation": proposal(
                    "min", role="exclude", quote="Исключи 2025 год", base_scope=scope
                ),
            },
            "calc",
        )

    gw = Gateway([compute, done])
    app = application(parser, gw, saver, wire)
    second = await send(app, q, "second")
    assert second["satisfactory"] and seen[-1]["data"]["value"] == "90000000"
    assert {c["period_id"] for c in second["citations"]} == set(YEARS) - {"2025"}
    [child] = state(saver)["task"]["requirements"]
    assert child["operations"] == ["min"] and child["revision"] != accepted["revision"]
    assert child["base_scope"] == seen[0]["data"]["refs"]["scope_ref"]
    assert child["conditions"][-1]["value"] == ["2025"]
    replay = await send(application(parser, Gateway([]), saver, wire), q, "second")
    assert replay["citations"] == second["citations"]
    assert state(saver)["task"]["requirements"] == [child]


@pytest.mark.parametrize("wire", ["native", "json"])
async def test_pause_before_lookup_keeps_the_analyst_request(wire):
    parser, saver = Annual(), MemorySaver()
    q = "Покажи EBITDA без субсидий за 2026. Сначала уточни лист."
    args = dict(slot="sheet", question="Какой лист?", interpretation=proposal(quote="2026"))
    steps = [action(wire, "clarify", args, "ask"), finish(wire, [])]
    app = application(parser, Gateway(steps), saver, wire)
    reply = await send(app, q, "q")
    assert not reply["satisfactory"] and not reply["citations"]
    paused = state(saver)["task"]
    assert paused["awaiting"] == "sheet" and paused["question"] == q
    [entry] = paused["requirements"]
    assert entry["grounds"][0]["quote"] == "2026"
    assert entry["part"] == 1


@pytest.mark.parametrize(
    "request_change",
    [
        {"part": 2},
        {"base_scope": "s_" + "1" * 24},
        {"grounds": []},
        {"grounds": [{"role": "exclude", "quote": "2023–2027"}]},
        {"grounds": [{"role": "keep", "quote": "2036"}]},
        {"operation": "max"},
        {"revision": "forged"},
    ],
)
async def test_invalid_or_ungrounded_direct_proposal_cannot_read(request_change):
    ctx = context(Annual(), OPEN)
    ctx.task = {"turn": "test", "question": OPEN, "job": ctx.job_id}
    prior = json.dumps(ctx.task)
    args = table(interpretation={**proposal(), **request_change})
    result = await execute_data("read_table", args, ctx, scoped=True)
    assert result["status"] in ("invalid", "ambiguous") and not result["facts"]
    assert json.dumps(ctx.task) == prior and not ctx.state


async def test_admission_is_idempotent_but_cannot_be_rewritten(monkeypatch):
    from finance_context_agent.v2 import admission

    ctx = context(Annual(), OPEN)
    ctx.turn_id = "r1"
    ctx.task = {"turn": ctx.turn_id, "job": "b1", "question": OPEN}
    args = table(interpretation=proposal())
    original = await execute_data("read_table", args, ctx, scoped=True)
    assert original["status"] == "ok"
    revision = ctx.task["requirements"][0]["revision"]
    ctx.state = original["state"]
    monkeypatch.setattr(admission, "interpret", lambda *_: pytest.fail("readmitted a task"))
    for repeat in [args, table()]:
        again = await execute_data("read_table", repeat, ctx, scoped=True)
        assert again["status"] == "ok"
    changed = table(interpretation=proposal(quote="за 2023–2027"))
    rejected = await execute_data("read_table", changed, ctx, scoped=True)
    assert rejected["code"] == "interpretation_changed_during_turn"
    assert ctx.task["requirements"][0]["revision"] == revision
    ctx.turn_id = "r2"
    assert (await execute_data("read_table", args, ctx, scoped=True))[
        "code"
    ] == "stale_interpretation"


@pytest.mark.parametrize("wire", ["native", "json"])
async def test_lost_condition_is_unsafe_even_if_the_llm_understands_it(wire):
    parser, saver, results = Annual(), MemorySaver(), []
    q = "Где минимум за 2023–2027? 2025 год исключи."
    goal = proposal("min")
    goal["grounds"].append({"role": "exclude", "quote": "2025 год исключи"})

    def compute(messages):
        [saved] = focus(messages)["scopes"]
        [window] = focus(messages)["parameters"]
        args = {
            "scope": saved["scope_ref"],
            "expr": {"min": saved["series_ref"]},
            "interpretation": goal,
            "select": [{"keep": {"periods": window}}],
        }
        return action(wire, "compute", args, "calc")

    done = finish(wire, results)
    steps = [action(wire, "read_table", table(), "read"), done, compute, done, done]
    app = application(parser, Gateway(steps), saver, wire)
    assert (await send(app, OPEN, "first"))["satisfactory"]
    result = await send(app, q, "second")
    assert not result["satisfactory"] and not result["citations"]
    assert results[-1]["missing"] == ["excluded_period_used"]
    [accepted] = state(saver)["task"]["requirements"]
    assert [step["action"] for step in accepted["conditions"]] == ["keep", "exclude"]
