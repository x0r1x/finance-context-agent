"""Accepted dates and actions must survive tools, answer verification and replay."""

import sys

import pytest
from langgraph.checkpoint.memory import MemorySaver

from tests.test_v2_admission import state
from tests.test_v2_scope_dialogue import (
    LABEL,
    YEARS,
    Annual,
    Gateway,
    action,
    application,
    finish,
    focus,
    previous,
    send,
)
from tests.test_v2_scope_sources import WEST, Regions


def block_language_parsers(monkeypatch):
    """Patch imported aliases too, including the select and answer adapters."""
    moved = {
        "interpret",
        "selection_evidence",
        "check_selection_intent",
        "split_restrictions",
        "annual_values",
        "all_years",
        "horizon_phase",
        "year_horizon",
        "requested_year_count",
        "requests_matches",
        "operations",
        "requests_horizon",
        "requests_series",
        "operand_periods",
        "ordered_roles",
        "check_distinct_requests",
        "waived_keys",
        "parameters",
        "date_constraints",
        "display_precision",
        "money_request",
    }

    def repeated(*args, **kwargs):
        pytest.fail("repeated interpretation after admission")

    for name, module in tuple(sys.modules.items()):
        if name.startswith("finance_context_agent.v2.") and module is not None:
            for field in moved.intersection(vars(module)):
                if callable(getattr(module, field)):
                    monkeypatch.setattr(module, field, repeated)


@pytest.mark.parametrize("wire", ["native", "json"])
@pytest.mark.parametrize("binary", [False, True])
async def test_find_read_compute_finish_share_one_accepted_instruction(monkeypatch, wire, binary):
    parser, saver, results = Annual(reverse=True), MemorySaver(), []
    question = (
        "Вычисли разность выручки с 2023 по 2027 в млн рублей."
        if binary
        else "Найди минимум за все годы. Исключи только 2025 год."
    )
    if binary:
        question = question.replace("выручки", f"по строке «{LABEL}»")

    def read(messages):
        [row] = previous(messages)["data"]["rows"]
        assert state(saver)["task"]["requirements"][0]["revision"]
        block_language_parsers(monkeypatch)
        return action(
            wire,
            "read_series",
            {"row_ref": row["ref"], "periods": ["2027", "2023"] if binary else YEARS[::-1]},
            "read",
        )

    def compute(messages):
        response = previous(messages)
        refs = response["data"]["refs"]
        args = {"scope": refs["scope_ref"]}
        if binary:
            cells = response["data"]["coverage"]["bound"]
            args["expr"] = {"sub": [cells["2027"], cells["2023"]]}
        else:
            [key] = focus(messages)["parameters"]
            args["select"] = [{"exclude": {"periods": key}}]
            args["expr"] = {"min": refs["series_ref"]}
        return action(wire, "compute", args, "calc")

    steps = [
        action(wire, "find_rows", {"query": LABEL}, "find"),
        read,
        compute,
        finish(wire, results),
    ]
    answer = await send(application(parser, Gateway(steps), saver, wire), question, "q")
    assert answer["satisfactory"], answer
    assert results[-1]["data"]["value"] == ("10000000" if binary else "90000000")
    assert {c["period_id"] for c in answer["citations"]} == (
        {"2023", "2027"} if binary else set(YEARS) - {"2025"}
    )
    restored = await send(application(parser, Gateway([]), saver, wire), question, "q")
    assert restored["citations"] == answer["citations"]


@pytest.mark.parametrize("wire", ["native", "json"])
@pytest.mark.parametrize(
    "question",
    [
        "Дай весь ряд выручки с листа «Запад». Не используй 2042. Не показывай 2044.",
        'Show revenue for all years on sheet "Запад". Do not use 2042. Do not show 2044.',
    ],
)
async def test_read_only_permitted_inputs_and_hide_only_restricted_outputs(wire, question):
    requested, results = [], []

    class Observed(Regions):
        async def get_observations(self, job, **kwargs):
            requested.extend(kwargs["period_ids"])
            return await super().get_observations(job, **kwargs)

    args = dict(rows=[WEST], periods=["2041", "2043", "2044"])
    plan = [action(wire, "read_table", args, "read"), finish(wire, results)]
    app = application(Observed(), Gateway(plan), MemorySaver(), wire)
    answer = await send(app, question, "restrictions")
    assert set(requested) == {"2041", "2043", "2044"}
    assert answer["satisfactory"], (answer, results)
    assert {c["cell"] for c in answer["citations"]} == {"X18", "K18"}
