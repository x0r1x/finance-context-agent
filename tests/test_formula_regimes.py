"""Где вдоль строки меняется способ расчёта: по самим формулам, без имён показателей."""

from __future__ import annotations

import pytest

from finance_context_agent.citations import formula_regimes, ground_reply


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


def _input(cell: str, row: int, label: str, period: str, value: str, sheet: str = "S") -> dict:
    return {"cell": cell, "row_key": f"{sheet}|{row}|{sheet}!r1", "label": label,
            "period_id": period, "value": value, "depth": 1}


def _cell(cell: str, period: str, value: str, formula: str, inputs: list[dict]) -> dict:
    return {
        "row_key": "S|5|y", "label": "Отдача", "period_id": period, "value": value,
        "source": {"sheet": "S", "cell": cell},
        "formula": {"text": formula, "class": "same_period", "precedents": inputs},
    }


def test_each_way_is_told_by_row_names_and_by_what_the_typed_number_adds() -> None:
    """Подписи вместо адресов, отличие от прежнего способа и вклад вписанного числа."""
    quarters = [_input(c, 7, "- Аренда:", f"2016Q{n}", "5", "Д П") for n, c in enumerate("EFGH", 1)]
    for item, cell in zip(quarters, ("E7", "F7", "G7", "H7"), strict=True):
        item["cell"] = cell
    text = formula_regimes([
        _cell("C5", "2015", "2", "C1/C2",
              [_input("C1", 1, "Сбор", "2015", "20"), _input("C2", 2, "Вклад", "2015", "10")]),
        _cell("D5", "2016", "6", "(D1++100)/SUM('Д П'!E7:H7)",
              [_input("D1", 1, "Сбор", "2016", "20"), *quarters]),
        _cell("E5", "2017", "8", "(E1+100)/SUM('Д П'!I7:L7)",
              [_input("E1", 1, "Сбор", "2017", "60"),
               _input("I7", 7, "- Аренда:", "2017Q1", "20", "Д П")]),
    ])
    assert "Словами: «Сбор» / «Вклад»" in text
    assert "Словами (за 2016): («Сбор» + 100) / сумма «Аренда»" in text
    assert "Отличие от предыдущей: убрано «Вклад»; добавлено «Аренда», вписанное число 100" in text
    assert "Без вписанного 100 было бы: 2016 - 1 вместо 6; 2017 - 3 вместо 8" in text


@pytest.mark.parametrize(("formula", "value"), [
    ("C1+100", "999"),          # Пересчёт не сошёлся с книгой: входы прочитаны не все.
    ("C1*100", "2000"),         # Множитель - не слагаемое.
    ("ROUND(C1+100,0)", "120"),  # Чужая функция не считается.
])
def test_the_effect_of_a_typed_number_is_not_guessed(formula, value) -> None:
    text = formula_regimes([
        _cell("B5", "2014", "1", "B1", [_input("B1", 1, "Сбор", "2014", "1")]),
        _cell("C5", "2015", value, formula, [_input("C1", 1, "Сбор", "2015", "20")]),
    ])
    assert "вписанное число 100" in text
    assert "было бы" not in text


def test_words_keep_the_address_the_parser_did_not_name_and_the_other_period() -> None:
    one = formula_regimes([
        _cell("D5", "2016", "3", "C1-D9", [_input("C1", 1, "Сбор", "2015", "20")]),
        _cell("E5", "2017", "3", "D1-E9", [_input("D1", 1, "Сбор", "2016", "20")]),
    ])
    assert one.splitlines()[-1] == "Словами (за 2016): «Сбор» за 2015 - D9"


def test_a_range_over_rows_names_them_and_same_names_get_a_place() -> None:
    cells = [_input(f"D{n}", n, f"Статья {n}", "2016", "1") for n in range(1, 4)]
    text = formula_regimes([
        _cell("C5", "2015", "1", "C1", [_input("C1", 1, "Статья 1", "2015", "1")]),
        _cell("D5", "2016", "3", "SUM(D1:D3)", cells),
        _cell("E5", "2017", "2", "E1-X!E1", [
            _input("E1", 1, "Сбор", "2017", "3"), _input("E1", 1, "Сбор", "2017", "1", "X")]),
    ])
    assert "сумма «Статья 1», «Статья 2», «Статья 3»" in text
    assert "«Сбор» (S, строка 1) - «Сбор» (X, строка 1)" in text


def test_growth_base_is_not_a_typed_sum_and_a_namesake_on_another_sheet_is_placed() -> None:
    text = formula_regimes([
        _cell("C5", "2015", "20", "X!C9", [_input("C9", 9, "Отдача", "2015", "20", "X")]),
        _cell("D5", "2016", "22", "C5*(1+D1)", [
            _input("C5", 5, "Отдача", "2015", "20"), _input("D1", 1, "Рост", "2016", "0.1")]),
    ])
    assert "Словами: «Отдача» (X, строка 9)" in text
    assert "Словами: «Отдача» за 2015 × (1 + «Рост»)" in text
    assert "вписанн" not in text


@pytest.mark.parametrize(("shown", "cells"), [("C1/C2", ["C5"]), ("D1/D2", [])])
def test_a_shown_formula_is_cited_by_its_cell(shown, cells) -> None:
    item = _cell("C5", "2015", "7.5", "C1/C2", [])
    reply = ground_reply(
        question="Формула отдачи?", text=f"За 2015: {shown}", observations=[item],
        calculations=[], brief_values=[], enforce_numbers=False,
    )
    assert [citation["cell"] for citation in reply["citations"]] == cells
    assert reply["satisfactory"] is bool(cells)


def test_the_formula_is_also_told_in_numbers_a_share_in_percent() -> None:
    text = formula_regimes([
        _cell("C5", "2015", "0.185", "B5-1%", [_input("B5", 5, "Отдача", "2014",
                                                      "0.19500000000000001")]),
        _cell("D5", "2016", "0.175", "C5-1%", [_input("C5", 5, "Отдача", "2015", "0.185")]),
        _cell("E5", "2017", "0.5", "(E1-E2+E3)/E4", [
            _input("E1", 1, "Сбор", "2017", "30000"), _input("E2", 2, "Вклад", "2017", "-10000"),
            _input("E3", 3, "Взнос", "2017", "0"), _input("E4", 4, "Счёт", "2017", "80000")]),
    ])
    assert "Числами: 2015: B5 (19.5%) - 1% = 18.5%; 2016: C5 (18.5%) - 1% = 17.5%" in text
    assert "Числами: 2017: (30 000 - (-10 000) + 0) / 80 000 = 0.5" in text
    # Вход прочитан не тот: выкладку, которая не сходится с книгой, не показываем.
    wrong = _cell("D5", "2016", "9", "D1-1", [_input("D1", 1, "Сбор", "2016", "20")])
    assert "Числами" not in formula_regimes([wrong, wrong | {"period_id": "2017"}])
