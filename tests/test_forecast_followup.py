from __future__ import annotations

from decimal import Decimal
from typing import Any

import pytest

from finance_context_agent.turn import new_turn_input, run_config
from tests.fakes import FakeParser, FakeRanker, ScriptedModel, catalog_row, observation
from tests.test_graph import _graph, _turn

_QUESTION = "Чистая прибыль за 2025?"
_FOLLOW = "Мне нужен прогноз и насколько он ниже бюджета в рублях."


def _scenario(
    *,
    forecast: str = "38",
    currency: str | None = "RUB",
    forecast_scale: str = "m",
    forecast_period: str = "2025",
    extra: bool = False,
) -> FakeParser:
    parser = FakeParser()
    parser.axes = [{"id": "forecast", "periods": [{"period_key": "2025"}]}]
    entries = [
        ("base", "Бюджет", "51", "B7", "RUB", "m", "2025"),
        ("next", "Прогноз", forecast, "C8", currency, forecast_scale, forecast_period),
    ]
    if extra:
        entries.append(("extra", "Прогноз", "49", "D9", "RUB", "m", "2025"))
    for key, sheet, value, cell, ccy, scale, period in entries:
        parser.rows.setdefault("job-1", []).append(
            catalog_row(key, "Чистая прибыль", sheet=sheet, kind="fact")
        )
        factor = {"k": 1_000, "m": 1_000_000}[scale]
        item = observation(
            key, period, value, cell, scale=scale, scale_factor=factor,
            normalized=str(Decimal(value) * factor), label="Чистая прибыль",
        )
        item["unit"].update({"currency": ccy, "kind": "money"})
        item["source"]["sheet"] = sheet
        parser.observations[("job-1", key)] = [item]
    return parser


# Верный план ролей от CLM: прогноз сравнивается с бюджетом как с базой.
_PLAN = {"Чистая прибыль|Прогноз": "compared", "Чистая прибыль|Бюджет": "base"}


async def test_compare_forecast_with_budget_from_two_grounded_cells() -> None:
    graph = _graph(_scenario(), ScriptedModel(), ranker=FakeRanker().push_plan(_PLAN))
    first = await _turn(graph, _QUESTION)
    assert "51" in first.values["draft"] and "38" in first.values["draft"]
    follow = await _turn(graph, _FOLLOW)
    assert follow.values["satisfactory"]
    assert "38 млн. руб." in follow.values["draft"]
    assert "ниже бюджета" in follow.values["draft"]
    assert "13 млн. руб." in follow.values["draft"]
    assert "2025" in follow.values["draft"]
    assert {item["cell"] for item in follow.values["citations"]} == {"B7", "C8"}


async def test_comparison_does_not_repeat_the_questions_incorrect_direction() -> None:
    graph = _graph(
        _scenario(forecast="62"), ScriptedModel(), ranker=FakeRanker().push_plan(_PLAN)
    )
    await _turn(graph, _QUESTION)
    result = await _turn(graph, _FOLLOW)
    assert "выше бюджета" in result.values["draft"]
    assert "11 млн. руб." in result.values["draft"]
    assert "ниже бюджета" not in result.values["draft"]


@pytest.mark.parametrize(
    "change",
    [{"currency": None}, {"currency": "USD"}, {"forecast_scale": "k"},
     {"forecast_period": "2026"}, {"extra": True}],
)
async def test_mismatched_or_ambiguous_evidence_is_never_reused(change: dict[str, Any]) -> None:
    graph = _graph(_scenario(**change), ScriptedModel().push_text("Обычный ответ."))
    await _turn(graph, _QUESTION)
    result = await _turn(graph, _FOLLOW)
    assert "13 млн. руб." not in result.values["draft"]


@pytest.mark.parametrize(
    "question",
    ["Мне нужен прогноз за 2026 и насколько он ниже бюджета в рублях.",
     "Мне нужен прогноз и насколько он ниже бюджета в процентах.",
     "Мне нужен прогноз и насколько он ниже бюджета в другой книге."],
)
async def test_a_change_of_year_currency_or_book_is_not_a_paired_followup(question: str) -> None:
    graph = _graph(_scenario(), ScriptedModel().push_text("Обычный ответ."))
    await _turn(graph, _QUESTION)
    result = await _turn(graph, question)
    assert "13 млн. руб." not in result.values["draft"]


async def test_do_not_reuse_the_pair_after_an_intervening_turn_or_a_book_change() -> None:
    model = ScriptedModel()
    for _ in range(6):
        model.push_text("Обычный ответ.")
    graph = _graph(_scenario(), model)
    await _turn(graph, _QUESTION, thread="intervening")
    await _turn(graph, "Привет!", thread="intervening")
    after = await _turn(graph, _FOLLOW, thread="intervening")
    assert "13 млн. руб." not in after.values["draft"]
    await _turn(graph, _QUESTION, thread="different")
    config = run_config("different")
    await graph.ainvoke(new_turn_input(_FOLLOW, "other-job"), config, durability="sync")
    assert "13 млн. руб." not in (await graph.aget_state(config)).values["draft"]
