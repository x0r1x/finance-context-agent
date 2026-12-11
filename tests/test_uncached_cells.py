"""Ячейка с формулой, чьё значение файл не сохранил: не «пусто» и не «не нашёл»."""

from __future__ import annotations

from typing import Any

import pytest

from tests.fakes import ScriptedModel, observation
from tests.test_graph import _graph, _ranker, _turn
from tests.test_operations import VALUES, _book, _obs, _row

SHEET = "Факт_2023"
STRUCTURE = {"values": 0.02, "structure": 0.95, "reading": 0.03}


def _uncached(text: str = "=C5/E5", *, fingerprint: bool = False, status: str = "empty") -> dict:
    item = observation("k", "2022", None, "G8", status=status)
    item["formula"] = (
        {"text": text, "class": "", "precedents": []} if fingerprint
        else {"text": text, "class": "F1", "precedents": [{"cell": "C5", "row_key": "p"}]}
    )
    return item


async def _cell_turn(item: dict, aspect: str, *, neighbour: bool = False) -> Any:
    rows = [_row("k", "Коэффициент запаса")]
    parser = _book(rows, {"k": [item]})
    if aspect == "values":
        ranker = _ranker(("values", VALUES))
    else:
        fine = {"formula": 0.04, "inputs": 0.03, "adjustments": 0.03, aspect: 0.90}
        ranker = _ranker(("structure", STRUCTURE), (aspect, fine))
    if neighbour:
        rows.append(_row("n", "Объём запаса"))
        parser.observations[("job-1", "n")] = _obs("n", [("2022", "12")])
    question = "Коэффициент запаса за 2022"
    if neighbour:
        question = "Коэффициент запаса и Объём запаса за 2022"
    return (await _turn(_graph(parser, ScriptedModel(), ranker), question)).values


@pytest.mark.parametrize("aspect", ["values", "adjustments", "value_and_formula"])
async def test_a_formula_without_a_saved_value_is_shown_as_such(aspect):
    values = await _cell_turn(_uncached(), aspect)
    assert "=C5/E5" in values["draft"]
    assert "сохранённого значения в файле нет" in values["draft"]
    # Подпись называет свой gap, период — полнота плана; лишних причин нет.
    assert "row_value_uncached:Коэффициент запаса" in values["gaps"]
    assert {gap.split(":")[0] for gap in values["gaps"]} <= {"row_value_uncached", "plan_unmet"}
    assert not values["satisfactory"]


async def test_an_uncached_row_beside_a_read_one_keeps_its_own_reason():
    values = await _cell_turn(_uncached(), "values", neighbour=True)
    assert "12" in values["draft"] and "=C5/E5" in values["draft"]
    assert "Нет значений в ячейках строк" not in values["draft"]
    assert "row_value_uncached:Коэффициент запаса" in values["gaps"]


@pytest.mark.parametrize(
    "item",
    [
        _uncached(fingerprint=True),
        _uncached(""),
        _uncached(status="not_applicable"),
    ],
)
async def test_an_empty_cell_stays_empty(item):
    values = await _cell_turn(item, "values")
    assert "row_empty" in values["gaps"]
    assert "сохранённого значения" not in values["draft"]


async def test_an_explicit_zero_is_a_value():
    item = _uncached(status="zero_explicit")
    values = await _cell_turn(item, "values")
    assert "сохранённого значения" not in values["draft"]
    assert "row_empty" not in values["gaps"]


async def test_one_period_for_a_change_keeps_the_rest_of_the_answer():
    # Подсказка кода не приносит чисел, которых нет в книге: сверка стирала весь ответ.
    ranker = _ranker(("values", VALUES))
    parser = _book([_row("k", "Коэффициент запаса")], {"k": [_uncached()]})
    snap = await _turn(
        _graph(parser, ScriptedModel(), ranker), "На сколько выросла Коэффициент запаса за 2022"
    )
    assert "=C5/E5" in snap.values["draft"]
    assert not any(gap.startswith("number:") for gap in snap.values["gaps"])
