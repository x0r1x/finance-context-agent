"""Минимум публикуется только по годам, оставленным в запросе."""

import pytest

from finance_context_agent.settings import Settings
from tests.fakes import ScriptedModel
from tests.test_coefficient_rows import Choices, _book
from tests.test_graph import _graph, _turn


@pytest.mark.parametrize("router", [False, True])
@pytest.mark.parametrize(("restriction", "years", "winner", "value"), [
    ("", ["2031", "2032", "2033"], "2031", "1"),
    ("без первого года", ["2032", "2033"], "2032", "2"),
    ("кроме 2032 года", ["2031", "2033"], "2031", "1"),
    ("без последнего года", ["2031", "2032"], "2031", "1"),
    ("без первого и последнего года", ["2032"], "2032", "2"),
    # Список исключений берётся целиком: хвост «и первого года» не теряется.
    ("кроме 2032 и первого года", ["2033"], "2033", "3"),
    ("кроме 2032 и 2033 года", ["2031"], "2031", "1"),
])
async def test_minimum_keeps_only_included_years(router, restriction, years, winner, value):
    parser = _book()
    for point in parser.observations["job-1", "План|4|annual"]:
        if point["period_id"] == "2031":
            point["value"] = "1"
    graph = _graph(parser, ScriptedModel(), Choices(), Settings(router_enabled=router))
    state = (await _turn(graph, f"Минимум PLX план за 2031–2033 {restriction}?")).values
    assert state["satisfactory"] and not state["gaps"], state["draft"]
    assert f": {value} раз (год: {winner})" in state["draft"]
    assert {citation["period_id"] for citation in state["citations"]} == set(years)
    assert {p for call in parser.observation_calls for p in call["period_ids"]} == set(years)


@pytest.mark.parametrize("router", [False, True])
@pytest.mark.parametrize("restriction", [
    "без четвёртого года", "кроме 2030 года", "без Q3",
    "без первых двух лет", "не считая последних двух лет", "не включая начальный год",
    "кроме 2032 и 2030 года", "кроме 2032 и начального года", "кроме 2032 и первого",
])
async def test_minimum_with_unresolved_exclusion_never_publishes_values(router, restriction):
    parser = _book()
    graph = _graph(parser, ScriptedModel(), Choices(), Settings(router_enabled=router))
    state = (await _turn(graph, f"Минимум PLX план за 2031–2033 {restriction}?")).values
    assert not state["satisfactory"] and not state["citations"]
    assert state["gaps"]


@pytest.mark.parametrize("router", [False, True])
@pytest.mark.parametrize("question", [
    "Минимум PLX план за 2031–2033 во втором квартале?",
    "Минимум PLX план за 2031–2033 только за второй квартал каждого года?",
    "В каком году был минимум PLX план за 2031–2033 в Q4?",
    "Минимум PLX план с 2031 по 2033 за первое полугодие?",
    "Минимум PLX план за 2031–2033 в июне?",
    "Минимум PLX план с 2031Q2 по 2033Q2?",
    "Какой PLX план за 2032 в третьем квартале?",
])
async def test_a_part_of_the_year_is_never_answered_with_whole_years(router, question):
    parser = _book()
    graph = _graph(parser, ScriptedModel(), Choices(), Settings(router_enabled=router))
    state = (await _turn(graph, question)).values
    assert not state["satisfactory"] and not state["citations"], state["draft"]
    assert state["gaps"]


@pytest.mark.parametrize("words", ["", " за 4 квартала каждого года"])
async def test_whole_years_are_still_answered(words):
    graph = _graph(_book(), ScriptedModel(), Choices(), Settings(router_enabled=False))
    state = (await _turn(graph, f"Минимум PLX план за 2031–2033{words}?")).values
    assert state["satisfactory"] and state["citations"], state["draft"]


def test_complete_exclusion_is_not_an_empty_success():
    from finance_context_agent.periods import allowed_annual_keys, annual_exclusion_scope

    _, selectors, wrong_grain = annual_exclusion_scope(
        "За 2031–2032, без первого и последнего года?"
    )
    assert not wrong_grain
    assert allowed_annual_keys(["2031", "2032"], selectors) is None