"""Planner proposals on the public chat API. The independent verifier always says yes."""

import json

import pytest
from langgraph.checkpoint.memory import MemorySaver

from finance_context_agent.v2.admission import append_request
from finance_context_agent.v2.reply_proposal import Additional
from finance_context_agent.v2.tools.data_contract import Gap
from tests.test_v2_admission import state
from tests.test_v2_pending_reply import Locations, pause
from tests.test_v2_reply_proposal import ROWS, pending, resolve
from tests.test_v2_scope_dialogue import Gateway, action, application, finish, send


@pytest.fixture(params=["native", "json"])
def wire(request):
    return request.param


def proposal(wire, choice, **fields):
    def answer(messages):
        data = json.loads(messages[1]["content"])
        assert set(data) == {"question", "pending_subjects", "open_prompt"}
        opened = data["open_prompt"]
        assert set(opened) == {"id", "slot", "question", "options", "targets"}
        args = {"prompt_id": opened["id"], "choice": choice, **fields}
        return action(wire, "resolve_reply", args, "resolve")

    return answer


def table(wire, parser, *, extra=None, year="2043", call="read"):
    rows = [dict(sheet=parser.second, label=parser.title, part=1)]
    if extra:
        rows.append(dict(sheet=parser.second, label=extra, part=2))
    return action(wire, "read_table", {"rows": rows, "periods": [year]}, call)


def add_metric(parser, title):
    parser.rows.insert(0, dict(parser.rows[1], label=title, row_key="earnings", axis_ids=["eb"]))
    parser.obs.extend(
        [
            dict(
                o,
                label=title,
                value="87",
                row_key="earnings",
                source=dict(o["source"], cell=o["source"]["cell"][0] + "90"),
                timeline=dict(o["timeline"], axis_id="eb"),
            )
            for o in parser.obs
            if o["row_key"] == "west"
        ]
    )


@pytest.mark.parametrize(
    "answer,choice,period",
    [
        ("Второй, пожалуйста.", "Второй", None),
        ("Давай на листе «План 2031», пожалуйста.", "План 2031", None),
        ("Второй, но за 2044 год.", "Второй", "2044"),
    ],
)
async def test_confirm_before_read_and_replay_after_restart(wire, answer, choice, period):
    parser, saver = Locations(), MemorySaver()
    original = await pause(parser, saver, wire)
    parser.rows.reverse()
    model = Gateway(
        [
            proposal(wire, choice, period=period),
            table(wire, parser, year=period or "2043"),
            finish(wire, []),
        ]
    )
    result = await send(application(parser, model, saver, wire), answer, "reply")
    assert result["satisfactory"], result
    [cell] = result["citations"]
    assert (cell["sheet"], cell["cell"], cell["period_id"]) == (
        parser.second,
        "F18" if period else "K18",
        period or "2043",
    )
    saved = state(saver)
    assert saved["budget"] == 4
    before = original["task"]["requirements"][0]["revision"]
    assert saved["task"]["requirements"][0]["changes"][0]["parent"] == before
    assert json.loads(model.history[1][1]["content"])["accepted_reply"]["quote"] == choice
    again = await send(application(parser, Gateway([]), saver, wire), answer, "reply")
    assert again == result
    assert state(saver)["task"] == saved["task"]


@pytest.mark.parametrize(
    "title,request_label,template",
    [
        ("Валовая прибыль", "валовую прибыль", "И ещё покажи {} за тот же год."),
        ("EBITDA", "EBITDA", "Покажи ещё {} за 2043."),
    ],
)
async def test_two_independent_observations_on_one_confirmed_sheet(
    wire, title, request_label, template
):
    parser, saver = Locations(), MemorySaver()
    add_metric(parser, title)
    original = await pause(parser, saver, wire)
    extra = template.format(request_label)
    q = f"{parser.second}. {extra}"
    model = Gateway(
        [
            proposal(wire, parser.second, additional=dict(quote=extra, label=request_label)),
            table(wire, parser, extra=title),
            finish(wire, []),
        ]
    )
    result = await send(application(parser, model, saver, wire), q, "reply")
    assert result["satisfactory"], result
    assert [(c["cell"], c["value"]) for c in result["citations"]] == [("K18", "15"), ("K90", "87")]
    task = state(saver)["task"]
    assert task["reply"]["added"] == [2]
    assert [p["quote"] for p in task["parts"]] == [original["question"], extra]
    second = task["requirements"][1]
    assert second.get("shared_from") == (None if "2043" in extra else 1)
    assert q[second["origin"]["start"] : second["origin"]["end"]] == extra
    assert json.loads(model.history[1][1]["content"])["pending_subjects"] == task["parts"]


@pytest.mark.parametrize(
    "q,fields",
    [
        ("Не второй.", {}),
        ("Второй, пожалуйста.", {"prompt_id": "stale"}),
        ("Второй, пожалуйста.", {"other_tool": "read_table"}),
        ("Второй или первый?", {}),
        ("Второй, но за 2044 год.", {}),
        ("Второй. Ещё покажи EBITDA.", {}),
        (
            "Второй. Ещё покажи валовую прибыль.",
            {"additional": {"quote": "Ещё покажи валовую прибыль.", "label": "прибыль"}},
        ),
        (
            "Второй. Покажи прибыль и CAPEX.",
            {"additional": {"quote": "Покажи прибыль и CAPEX.", "label": "прибыль"}},
        ),
    ],
)
async def test_invalid_proposal_keeps_the_whole_request_open(wire, q, fields):
    parser, saver = Locations(), MemorySaver()
    original = await pause(parser, saver, wire)
    choice = "второй" if q.startswith("Не") else "Второй"
    model = Gateway([proposal(wire, choice, **fields)])
    result = await send(application(parser, model, saver, wire), q, "reply")
    assert result["awaiting_user"] and not result["citations"]
    assert not parser.lookups and len(model.history) == 1
    saved = state(saver)
    assert saved["budget"] == 1
    assert saved["task"]["requirements"] == original["task"]["requirements"]
    assert saved["task"]["open"]["id"] != original["task"]["open"]["id"]


async def test_publication_changes_while_model_is_resolving(wire):
    parser, saver = Locations(), MemorySaver()
    await pause(parser, saver, wire)

    def replace_catalog(messages):
        parser.catalog = "changed"
        return proposal(wire, "Второй")(messages)

    model = Gateway([replace_catalog])
    result = await send(application(parser, model, saver, wire), "Второй, пожалуйста.", "reply")
    assert not result["satisfactory"] and not result["citations"] and not parser.lookups
    assert not state(saver).get("task")


@pytest.mark.parametrize("period", ["2043Q2", "2043-03-31", "2042–2043"])
def test_mixed_annual_request_needs_one_confirmed_year(period):
    extra = Additional(quote="Ещё покажи прибыль за тот же год.", label="прибыль")
    start = pending(f"Второй. {extra.quote}", original=f"Покажи выручку за {period}.")
    task = resolve(start, "Второй", additional=extra)
    with pytest.raises(Gap):
        append_request(task, extra, ROWS)


async def test_a_missing_new_measure_cannot_be_satisfied_by_the_existing_row(wire):
    parser, saver = Locations(), MemorySaver()
    await pause(parser, saver, wire)
    extra = "Ещё покажи прибыль за тот же год."
    q = f"{parser.second}. {extra}"
    model = Gateway(
        [
            proposal(wire, parser.second, additional=dict(quote=extra, label="прибыль")),
            table(wire, parser, extra="Прибыль"),
            finish(wire, []),
            lambda messages: action(
                wire, "finish", {"parts": [{"quote": q, "missing": True}]}, "gap"
            ),
        ]
    )
    result = await send(application(parser, model, saver, wire), q, "reply")
    assert not result["satisfactory"] and result["gaps"]
    assert all(c["cell"] == "K18" for c in result["citations"])
    assert len(state(saver)["task"]["parts"]) == 2


@pytest.mark.parametrize(
    "extra,label",
    [
        ("Покажи только прибыль за 2043.", "прибыль"),
        ("Show only profit for 2043.", "profit"),
        ("Сравни прибыль за 2042.", "прибыль"),
        ("Compare profit for that year.", "profit"),
        ("Покажи прибыль за 2042 за тот же год.", "прибыль"),
    ],
)
async def test_a_choice_cannot_turn_a_replacement_or_conflict_into_an_addition(wire, extra, label):
    parser, saver = Locations(), MemorySaver()
    original = await pause(parser, saver, wire)
    model = Gateway([proposal(wire, "Второй", additional=dict(quote=extra, label=label))])
    result = await send(application(parser, model, saver, wire), f"Второй. {extra}", "reply")
    assert result["awaiting_user"] and not parser.lookups and not result["citations"]
    assert state(saver)["task"]["requirements"] == original["task"]["requirements"]


@pytest.mark.parametrize(
    "field,first,other",
    [
        ("scenario", "base", "stress"),
        ("report", "МСФО", "РСБУ"),
        ("perimeter", "group", "company"),
        ("phase", "forecast", "actual"),
    ],
)
async def test_added_row_requires_the_same_reporting_context(wire, field, first, other):
    parser, saver = Locations(), MemorySaver()
    add_metric(parser, "Прибыль")
    for obs in parser.obs:
        value = other if obs["row_key"] == "earnings" else first
        if field == "phase":
            obs["scenario"] = value
            obs["timeline"]["flags"] = {value: True}
        else:
            obs[field] = value
    parser.obs.reverse()
    await pause(parser, saver, wire)
    extra = "Ещё покажи прибыль за тот же год."
    q = f"Второй. {extra}"
    model = Gateway(
        [
            proposal(wire, "Второй", additional=dict(quote=extra, label="прибыль")),
            table(wire, parser, extra="Прибыль"),
            finish(wire, []),
            action(wire, "finish", {"parts": [{"quote": q, "missing": True}]}, "gap"),
        ]
    )
    result = await send(application(parser, model, saver, wire), q, "reply")
    assert not result["satisfactory"] and not result["citations"]
    assert json.loads(model.history[3][-1]["content"])["code"] == "different_source_after_reply"
