"""Где вдоль строки меняется способ расчёта: по самим формулам, без имён показателей."""

from __future__ import annotations

import pytest

from finance_context_agent.citations import formula_regimes


def _row(cells: dict[str, str], label: str = "Строка") -> list[dict]:
    """``{адрес: формула}``; пустая формула - введённое число. Периоды - годы с 2015."""
    return [
        {
            "row_key": "S|5|y", "label": label, "period_id": str(2015 + number), "value": "1",
            "source": {"sheet": "S", "cell": cell},
            "formula": {"text": text or "=R[2]C[0]", "class": "same_period" if text else None,
                        "precedents": []},
        }
        for number, (cell, text) in enumerate(cells.items())
    ]


def _spans(text: str) -> list[str]:
    return [line.split(":")[0].removeprefix("- ") for line in text.splitlines()[1:]]


@pytest.mark.parametrize(("cells", "spans"), [
    # Два года числа, затем одна формула, затем другая.
    ({"X5": "", "Y5": "", "Z5": "Y5-1%", "AA5": "Z5-1%", "AB5": "AA5-0.5%", "AC5": "AB5-0.5%"},
     ["2015-2016", "2017-2018", "2019-2020"]),
    # Год из четырёх кварталов чужого листа; лишний плюс формулу не меняет.
    ({"V5": "V1+SUM('Д П'!F3:I3)", "W5": "W1++SUM('Д П'!J3:M3)+2000000",
      "X5": "X1+SUM('Д П'!N3:Q3)+2000000"}, ["2015", "2016-2017"]),
    # Прошлый период вместо текущего, закреплённый столбец, другая строка, другой диапазон.
    ({"C5": "C1", "D5": "C1"}, ["2015", "2016"]),
    ({"C5": "C1*$B$2", "D5": "D1*$C$2"}, ["2015", "2016"]),
    ({"C5": "C1", "D5": "D2"}, ["2015", "2016"]),
    ({"C5": "SUM(C1:C3)", "D5": "SUM(D1:D4)"}, ["2015", "2016"]),
    # Вернулась прежняя формула: участки идут по порядку.
    ({"C5": "C1", "D5": "", "E5": "E1"}, ["2015", "2016", "2017"]),
])
def test_the_places_where_the_formula_changes_are_named(cells, spans) -> None:
    text = formula_regimes(_row(cells))
    assert text.startswith("Способ расчёта «Строка» меняется по периодам:")
    assert _spans(text) == spans


def test_one_dragged_formula_is_said_in_one_line() -> None:
    text = formula_regimes(_row({"C5": "LOG10(C1)*$B$2", "D5": "LOG10(D1)*$B$2"}))
    assert text == "«Строка»: формула одна за весь ряд, сдвигаются только столбцы."


@pytest.mark.parametrize("cells", [{}, {"C5": "C1"}, {"C5": "", "D5": ""}])
def test_nothing_to_compare_says_nothing(cells) -> None:
    assert formula_regimes(_row(cells)) == ""


def test_empty_cells_do_not_make_a_period_of_their_own() -> None:
    rows = _row({"C5": "", "D5": "D1", "E5": "E1"})
    rows[0]["value"] = None
    assert formula_regimes(rows).endswith("сдвигаются только столбцы.")
