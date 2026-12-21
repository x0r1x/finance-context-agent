"""Independent checks on a fallible planner using the public dialogue graph."""

import pytest

from finance_context_agent.v2.tools.data_contract import Gap
from finance_context_agent.v2.tools.scope_request import all_years, named_subject
from finance_context_agent.v2.tools.scope_select import expected_steps, parameters
from tests.test_v2_scope_dialogue import (
    LABEL,
    OPEN,
    YEARS,
    Annual,
    Gateway,
    MemorySaver,
    action,
    application,
    finish,
    focus,
    read,
    reduce,
    send,
)


@pytest.mark.parametrize("wire", ["native", "json"])
@pytest.mark.parametrize(
    "question,required",
    [
        ("Первые два прогнозных года исключи. Где минимум?", "exclude"),
        ("Без учёта первых двух прогнозных лет какой минимум?", "exclude"),
        ("Покажи минимум, отбросив первые два прогнозных года.", "exclude"),
        ("Первые два года прогноза оставь. Какой минимум?", "keep"),
        ("What is the minimum over the first two forecast years?", "keep"),
        ("Remove the first two forecast years. What is the minimum?", "exclude"),
    ],
)
@pytest.mark.parametrize("proposal", ["keep", "exclude"])
async def test_ordinal_action_from_fragment(wire, question, required, proposal):
    parser, results = Annual(reverse=True), []
    done = finish(wire, results)

    def compute(messages):
        ctx = focus(messages)
        [ref] = ctx["scopes"]
        [key] = ctx["parameters"]
        rule = {"first": key, "from": "calendar", "by": "year", "where": {"phase": "forecast"}}
        assert expected_steps(question) == [{required: rule}]
        args = {
            "scope": ref["scope_ref"],
            "expr": {"min": ref["series_ref"]},
            "select": [{proposal: rule}],
        }
        return action(wire, "compute", args, "ordinal")

    gateway = Gateway([*read(wire), done, compute, done])
    app = application(parser, gateway, MemorySaver(), wire)
    assert (await send(app, OPEN, "open"))["satisfactory"]
    answer = await send(app, question, "test")
    assert answer["satisfactory"] == (proposal == required)
    if proposal == required:
        keys = YEARS[1:3] if required == "keep" else [YEARS[0], *YEARS[3:]]
        assert {c["cell"] for c in answer["citations"]} == {parser.cells[k] for k in keys}
        assert results[-1]["data"]["value"] == ("65000000" if required == "keep" else "90000000")
    else:
        assert not answer["citations"]


def test_no_implicit_action_for_a_bare_ordinal():
    q = "Пересмотри первые два прогнозных года. Где минимум?"
    [p] = parameters(q).values()
    assert p["action"] is None
    with pytest.raises(Gap, match="оставить или исключить"):
        expected_steps(q)


def test_replay_orders_calendar_and_phase_instructions():
    q = "Оставь прогноз и убери первый год. Где минимум?"
    [key] = parameters(q)
    assert expected_steps(q, origin="selection") == [
        {"keep": {"phase": "forecast"}},
        {"exclude": {"first": key, "by": "year", "from": "selection"}},
    ]


@pytest.mark.parametrize("wire", ["native", "json"])
@pytest.mark.parametrize(
    "q", ["Где минимум выручки за все годы?", "Minimum revenue over the entire horizon?"]
)
async def test_earlier_measure_cannot_answer_named_request_without_a_catalog_match(wire, q):
    assert all_years(q) and named_subject(q, "Выручка") and not named_subject(q, LABEL)
    done = finish(wire, [])
    gateway = Gateway([*read(wire), done, reduce(wire, "min"), done])
    app = application(Annual(), gateway, MemorySaver(), wire)
    assert (await send(app, OPEN, "start"))["satisfactory"]
    answer = await send(app, q, "switch")
    assert not answer["satisfactory"] and not answer["citations"]
