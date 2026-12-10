"""Общая проверка: каждый спрошенный вид показа и период — в ответе или в gap.

Класс (docs/architecture.md §8, «Покрытие плана»): виды показа ``values``, ``formula``,
``value_and_formula``, ``value_and_cells``, ``input_values``, ``adjustments`` x 1-3 периода x
данные «есть / нет формулы / нет значения». Книги синтетические; вид называет CLM по плану.
"""

from __future__ import annotations

import logging

import pytest

from tests.fakes import FakeRanker, ScriptedModel, observation
from tests.test_input_values import JOB, _book
from tests.test_router import BOOKS, _ask, _graph

YEARS = ["2021", "2022", "2023"]
ASPECTS = ["values", "formula", "value_and_formula", "value_and_cells", "input_values",
           "adjustments"]
NEEDS_FORMULA = {"formula", "value_and_formula", "input_values"}
NEEDS_VALUE = {"values", "value_and_formula", "value_and_cells"}


def _ranker(aspect):
    ranker = FakeRanker().push("books", BOOKS).push_route("row")
    if aspect == "values":
        return ranker.push("values", {"values": 0.95})
    return ranker.push("structure", {"structure": 0.95}).push(aspect, {aspect: 0.95})


STYLES = {
    # стиль: (ключи оси, как период назван в вопросе)
    "list": (["2021", "2022", "2023"], lambda ks: " и ".join(ks)),
    "range": (["2021", "2022", "2023"], lambda ks: f"{ks[0]}-{ks[-1]}" if len(ks) > 1 else ks[0]),
    "quarters": (["2025Q1", "2025Q2", "2025Q3"], lambda ks: ", ".join(ks)),
    "relative": (["Y1", "Y2", "Y3"], lambda ks: ", ".join(ks)),
    "plain": (["P1", "P2", "P3"], lambda ks: ", ".join(ks)),
    "none": (["2021", "2022", "2023"], lambda ks: ""),
}


def _data(count, case, style):
    """Итог за ``count`` периодов; case: ``full`` / ``no_formula`` (у последнего) / ``no_value``."""
    pool, _ = STYLES[style]
    keys = pool[:count]
    parser = _book(2, embedded=True)
    root = "Model|20|forecast"
    template = parser.observations[(JOB, root)][0]
    items = []
    for index, key in enumerate(keys):
        last = index == count - 1
        empty = case == "no_value" and last
        item = observation(
            root, key, "" if empty else str(500 + index), "A20",
            status="empty" if empty else "ok", label="Final total",
        )
        if not (case == "no_formula" and last):
            item["formula"] = template["formula"]
        items.append(item)
    parser.observations[(JOB, root)] = items
    parser.axes = [{"id": "forecast", "periods": [{"period_key": k} for k in keys]}]
    return parser, keys


def _explained(year, gaps):
    # Пустая строка целиком или «аспекта нет» объясняют все периоды сразу.
    return any(year in str(gap) or str(gap).split(":")[0] in ("row_empty", "aspect_empty")
               for gap in gaps)


@pytest.mark.parametrize("style", list(STYLES))
@pytest.mark.parametrize("case", ["full", "no_formula", "no_value"])
@pytest.mark.parametrize("count", [1, 2, 3])
@pytest.mark.parametrize("aspect", ASPECTS)
async def test_every_asked_aspect_and_period_is_answered_or_named(
    aspect, count, case, style, caplog
):
    parser, years = _data(count, case, style)
    named = STYLES[style][1](years)
    question = f"Покажи Final total за {named}" if named else "Покажи Final total"
    with caplog.at_level(logging.WARNING, logger="finance_context_agent"):
        snap = await _ask(
            _graph(_ranker(aspect), parser=parser, model=ScriptedModel()), question
        )
    gaps, draft = snap.values["gaps"], snap.values["draft"]
    last = years[-1]
    broken = (case == "no_formula" and aspect in NEEDS_FORMULA) or (
        case == "no_value" and aspect in NEEDS_VALUE
    )
    if broken:
        assert _explained(last, gaps), (aspect, case, gaps, draft)
        assert snap.values["satisfactory"] is False
    elif aspect != "adjustments":
        # «Корректировок нет» у вида adjustments - его собственный gap, не пропуск.
        assert snap.values["satisfactory"] is True, (aspect, case, gaps, draft)
    if aspect not in ("adjustments", "formula"):
        # Таблица формул идёт без колонки периода: период в ней не показывают.
        for key in years:
            assert key in draft or _explained(key, gaps), (aspect, key, gaps, draft)


@pytest.mark.parametrize("style", ["list", "quarters", "relative", "none"])
async def test_adjustments_name_their_own_gap_when_there_are_none(style):
    """Вид adjustments вне общей проверки: «корректировок нет» - его собственный gap."""
    parser, years = _data(2, "full", style)
    named = STYLES[style][1](years)
    question = f"Покажи Final total за {named}" if named else "Покажи Final total"
    snap = await _ask(
        _graph(_ranker("adjustments"), parser=parser, model=ScriptedModel()), question
    )
    assert any(g.startswith("aspect_empty") for g in snap.values["gaps"]), snap.values["gaps"]
    assert snap.values["satisfactory"] is False
