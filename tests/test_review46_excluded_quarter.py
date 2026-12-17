"""Исключённая доля года не возвращается как готовый полный итог."""

import pytest

from tests.test_router import _ask, _graph
from tests.test_year_rows_42 import YearBasis, _parsed


@pytest.mark.parametrize("router", [False, True])
@pytest.mark.parametrize("mode", ["flow", "cumulative"])
@pytest.mark.parametrize("restriction", [
    "кроме Q3", "без 3 кв.", "без 3 квартала", "не включая Q3", "только за Q1 и Q2",
    "только первые два квартала", "кроме июля",
])
async def test_quarter_exclusion_cannot_publish_full_year(router, mode, restriction):
    parser = _parsed(mode, reverse=False)
    ranker = YearBasis(mode)
    if router:
        ranker.push_route("row")
    state = (await _ask(
        _graph(ranker, parser=parser, router=router),
        f"Какая сумма поступлений за 2035 год {restriction} на листе «Склад»?",
    )).values
    assert "64 тыс. руб." not in state["draft"]
    assert state["satisfactory"] is False
    assert state["gaps"]
    assert not state["citations"]


@pytest.mark.parametrize("restriction", ["кроме 2035Q3", "за вычетом кв. 3", "не Q3"])
def test_period_exclusion_has_shared_formal_spans(restriction):
    from finance_context_agent.periods import excluded_phrases

    assert excluded_phrases(f"Поступления за 2035 год {restriction}?") == [restriction]


def test_numeral_near_nonperiod_condition_is_not_an_exclusion():
    from finance_context_agent.periods import excluded_phrases

    assert not excluded_phrases("Коэффициент без дофинансирования за 2035Q3?")


@pytest.mark.parametrize(("text", "named"), [
    ("за 2035 год по Q1 и Q2", True), ("за 2035 год, второе полугодие", True),
    ("за 2035 год без июля", True), ("за 2035 год", False), ("сумма 4 кварталов 2035", False),
    ("на 31 декабря 2035", False),
])
def test_a_part_of_the_year_is_not_the_whole_year(text, named):
    from finance_context_agent.periods import part_of_year_named

    assert part_of_year_named(text) is named
