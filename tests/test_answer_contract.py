"""Покрытие пункта требует точного совпадения части, строки, вида и периода."""

import itertools

import pytest

from finance_context_agent.coverage import PlanItem, explained, filled, item_gaps
from tests.fakes import FakeRanker, ScriptedModel
from tests.test_input_values import JOB, _ask_inputs, _book
from tests.test_router import BOOKS, _ask, _graph


@pytest.mark.parametrize(
    "aspect,operation,parts,periods,resolution",
    list(itertools.product(
        ("value", "formula", "input_values"),
        ("", "share", "diff", "share_together"),
        (1, 2, 3), (1, 2, 3), ("filled", "explained", "unreported"),
    )),
)
def test_contract_matches_only_the_exact_item(aspect, operation, parts, periods, resolution):
    items = [
        PlanItem(f"part-{i}", f"row-{i}", aspect, p, operation)
        for i in range(parts)
        for p in ("2025", "2025Q1", "2026")[:periods]
    ]
    reports = [filled(item, "0", "Model!A1") for item in items[:-1]]
    last = items[-1]
    if resolution == "filled":
        reports.append(filled(last, "0", "Model!A1"))
    elif resolution == "explained":
        reports.append(explained(last, "row_empty"))
    else:
        reports.append(filled(PlanItem(last.part, "other", aspect, last.period, operation),
                              "1", "Other!A1"))
    assert bool(item_gaps(items, reports)) == (resolution == "unreported")


async def test_a_missing_requested_total_is_not_hidden_behind_working_inputs():
    parser = _book(2)
    parser.observations[JOB, "Model|20|forecast"][0].update(value=None, value_status="empty")
    state = await _ask_inputs(
        parser, "Покажи значение Final total за 2025, его формулу и значение каждой ячейки"
    )
    assert "=A1+A2" in state["draft"] and "Model!A1" in state["draft"]
    assert state["satisfactory"] is False
    assert any(g.endswith(":value:2025") for g in state["gaps"])


@pytest.mark.parametrize("formula", [True, False])
async def test_combined_view_keeps_the_total_even_without_the_formula(formula):
    parser = _book(2)
    if not formula:
        parser.observations[JOB, "Model|20|forecast"][0].pop("formula")
    ranker = (
        FakeRanker().push("books", BOOKS).push_route("row")
        .push("structure", {"structure": 0.95})
        .push("value_and_input_values", {"value_and_input_values": 0.95})
    )
    state = (await _ask(
        _graph(ranker, parser=parser, model=ScriptedModel()),
        "Final total за 2025: какой итог и сколько в каждой составляющей?",
    )).values
    assert "Итог Final total за 2025: 28" in state["draft"]
    assert state["satisfactory"] is formula
