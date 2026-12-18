"""Явное ограничение периода не добавляет весь календарный год."""

import pytest

from finance_context_agent.settings import Settings
from tests.fakes import FakeRanker, ScriptedModel
from tests.test_calendar_period import VALUES, _book
from tests.test_graph import _graph, _turn


@pytest.mark.parametrize("router", [False, True])
@pytest.mark.parametrize(("expression", "expected"), [
    ("за 2023 год, но только за 2023Q1 и 2023Q2", [1, 2]),
    ("за 2023 год, только за 2023Q2 и 2023Q3", [2, 3]),
    ("только за 2023Q1 и 2023Q2", [1, 2]),
])
async def test_quarter_focus_bounds_read_and_sum(router, expression, expected):
    quarters = [f"2023Q{q}" for q in range(1, 5)]
    parser = _book("Facts!r4", quarters)
    ranker = FakeRanker().push("books", {"books": 0.96, "other": 0.01})
    if router:
        ranker.push_route("row")
    ranker.push_answers({"verify": ("yes", {"yes": 0.96, "no": 0.03})})
    ranker.push("values", VALUES)
    graph = _graph(parser, ScriptedModel(), ranker, Settings(router_enabled=router))
    answer = (await _turn(graph, f"Покажи сумму чистой прибыли {expression}?")).values
    assert answer["satisfactory"] is True, (answer["draft"], answer["gaps"])
    assert {c["period_id"] for c in answer["citations"]} == {quarters[q - 1] for q in expected}
    # Число итога, не совпадение с одним из входов.
    assert str(sum(99 + q for q in expected)) in answer["draft"]



@pytest.mark.parametrize("question", [
    "Покажи оборот за 2023 год и 2023Q1 отдельно.",
    "Оборот за 2023 год, но только за 2024Q1 и 2024Q2.",
    "Оборот за 2023 год и только маржу за 2023Q1.",
    "Оборот за 2023 год на листе «только 2023Q2».",
])
def test_unrelated_or_conflicting_period_terms_are_not_dropped(question):
    from finance_context_agent.periods import narrow_period_focus

    assert narrow_period_focus(question) == question
