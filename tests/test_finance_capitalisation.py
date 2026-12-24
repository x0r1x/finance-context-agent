"""Формула проверяемой ячейки складывает больше строк, чем наш список слагаемых."""

import copy
import re

import pytest

from finance_context_agent.finance import controls as c
from tests.test_finance_periods import make, run

COLS = "BCDE"
KEYS = ["2025", "2026", "2027", "2028"]


def loan(extra, end="{c}2+{c}3+{c}4-{c}5", more=(), typed_end=None):
    """extra: значения добавки по годам; end: формула остатка, строки 2..5 и дальше."""
    draw, repay, rows = [100, 100, 0, 0], [0, 0, 50, 50], [extra, *more]
    begin, finish, balance = [], [], 500
    for i, col in enumerate(COLS):
        begin.append((balance, f"={COLS[i - 1]}6" if i else "=500+0"))
        balance += draw[i] - repay[i] + sum(row[i] for row in rows)
        finish.append((balance, "=" + end.format(c=col)))
    if typed_end:
        pairs = zip(finish, typed_end, strict=True)
        finish = [(v + d, None) if d else (v, f) for (v, f), d in pairs]
    named = [
        ("Остаток долга на начало периода", begin),
        ("Выборка кредита", [(v, f"={v}+0") for v in draw]),
        ("Добавка к телу", [(v, f"={v}+0") for v in extra]),
        ("Погашение долга", [(v, f"={v}+0") for v in repay]),
        ("Остаток долга на конец периода", finish),
    ]
    for n, row in enumerate(more):
        named.append((f"Прочее начисление {n}", [(v, f"={v}+0") for v in row]))
    return make(KEYS, named)


def patch(built, row, col, formula):
    """Меняет формулу в книге: проверка берёт копию модели из built.cells."""
    built.cells["S"][row, col] = formula, built.cells["S"][row, col][1]


def i09(built):
    return run(built, "I09")


@pytest.mark.parametrize(
    "built",
    [
        loan([30, 30, 30, 30]),
        loan([0, 30, 0, 0]),
        loan([30, 30, 0, 0], end="{c}2+{c}3+{c}4-{c}5+{c}7", more=[[0, 5, 5, 0]]),
    ],
    ids=["all", "some_periods", "two_rows"],
)
def test_rows_the_end_formula_adds_are_part_of_the_rollforward(built):
    item = i09(built)
    # Сходится, но не «ок»: строка не из обычного состава долга.
    assert item["status"] == c.PARTIAL, item["detail"]
    assert "сходится только вместе со стро" in item["detail"], item["detail"]
    assert "с учётом строки «Добавка к телу»" in item["detail"], item["detail"]
    assert "ошибк" not in item["detail"].casefold(), item["detail"]


def test_addition_in_every_period_is_named_with_its_sum():
    """Уплаченные проценты, прибавленные к телу во все годы: формула их принимает,
    но человек должен увидеть строку и сумму."""
    item = i09(loan([30, 30, 30, 30]))
    assert item["status"] == c.PARTIAL, item["detail"]
    assert "«Добавка к телу» (стр. 4; за все периоды 120)" in item["detail"], item["detail"]
    assert "она должна увеличивать долг" in item["detail"], item["detail"]


def test_row_read_in_one_period_only_is_not_an_addition():
    """Чужая строка с числами во всех годах, подцепленная к остатку в одном."""
    built = loan([0, 0, 30, 0], end="{c}2+{c}3-{c}5")
    patch(built, 6, 4, "=D2+D3-D5+D4")
    for col in (2, 3, 5):
        built.cells["S"][4, col] = "=200+0", 200.0
    assert i09(built)["status"] == c.BROKEN


def idc_while_building():
    """Добавка стоит в формуле остатка только в годы стройки, дальше она ноль."""
    built = loan([30, 30, 0, 0])
    for col in (4, 5):
        letter = COLS[col - 2]
        patch(built, 6, col, f"={letter}2+{letter}3-{letter}5")
    return built


@pytest.mark.parametrize("blank", [(None, 0.0), (None, None)], ids=["zero", "empty"])
def test_row_dropped_from_the_formula_once_it_is_zero_is_still_an_addition(blank):
    built = idc_while_building()
    for col in (4, 5):
        built.cells["S"][4, col] = blank
    item = i09(built)
    assert item["status"] == c.PARTIAL, item["detail"]
    assert "«Добавка к телу» (стр. 4; за все периоды 60)" in item["detail"], item["detail"]


@pytest.mark.parametrize("unread", [("=1+1", None), None], ids=["no_cache", "not_loaded"])
def test_unread_value_outside_the_formula_is_not_zero(unread):
    built = idc_while_building()
    if unread:
        built.cells["S"][4, 5] = unread
    else:
        del built.cells["S"][4, 5]
    item = i09(built)
    assert item["status"] == c.BROKEN and "S!E4" in item["unknown"], item


def test_subtotal_between_the_end_and_its_parts_is_opened():
    built = loan([30, 30, 0, 0], end="{c}7-{c}5", more=[[0, 0, 0, 0]])
    for i, col in enumerate(COLS):
        patch(built, 7, i + 2, f"={col}2+{col}3+{col}4")
    item = i09(built)
    assert item["status"] not in (c.BROKEN, c.SIGNAL), item["detail"]
    assert "с учётом строки «Добавка к телу»" in item["detail"], item["detail"]


def test_part_already_inside_a_flow_is_a_double_count():
    built = loan([30, 30, 0, 0])
    for i, col in enumerate(COLS[:2]):
        patch(built, 3, i + 2, f"={col}4+{col}9")
    assert i09(built)["status"] == c.BROKEN


def test_addition_from_another_sheet_is_part_of_the_rollforward():
    built = loan([30, 30, 0, 0])
    sheet = built.model.by_name["S"]
    other = built.model.by_name["Other"] = copy.copy(sheet)
    other._map = {(9, i + 2): (None, v) for i, v in enumerate([30.0, 30.0, 0.0, 0.0])}
    for i, col in enumerate(COLS):
        formula = f"={col}2+{col}3-{col}5+Other!{col}9"
        sheet._map[6, i + 2] = formula, sheet._map[6, i + 2][1]
    # Второй лист есть только в этой модели: копия книги для проверки его бы потеряла.
    built.view = lambda: built
    item = i09(built)
    assert item["status"] not in (c.BROKEN, c.SIGNAL), item["detail"]
    assert "с учётом строки «строка 9» (лист «Other»" in item["detail"], item["detail"]


YEARS = [str(y) for y in range(2025, 2033)]
LETTERS = "BCDEFGHI"


def eight_years(extra, read, lost=None, repaid=50):
    """extra: добавка по годам; read: годы, где формула остатка её берёт;
    lost: год, в формуле которого пропало погашение."""
    draw, repay = [100, 100] + [0] * 6, [repaid] * 8
    begin, finish, balance = [], [], 500
    for i, col in enumerate(LETTERS):
        begin.append((balance, f"={LETTERS[i - 1]}6" if i else "=500+0"))
        balance += draw[i] + (extra[i] if i in read else 0) - (0 if i == lost else repay[i])
        formula = f"={col}2+{col}3" + (f"+{col}4" if i in read else "")
        finish.append((balance, formula + ("" if i == lost else f"-{col}5")))
    literal = [[(v, f"={v}+0") for v in row] for row in (draw, extra, repay)]
    names = ("Выборка кредита", "Добавка к телу", "Погашение долга")
    rows = [("Остаток долга на начало периода", begin), *zip(names, literal, strict=True)]
    return make(YEARS, [*rows, ("Остаток долга на конец периода", finish)])


def assert_broken_only_in(item, year):
    assert item["status"] == c.BROKEN, item["detail"]
    assert "1 из 8 периодов" in item["detail"], item["detail"]
    cells = re.findall(r"S!([B-I])6 [\d ]+ против движения", item["detail"])
    assert cells == [LETTERS[year]], item["detail"]


@pytest.mark.parametrize("year", [0, 4, 7], ids=["first", "middle", "last"])
def test_lost_repayment_is_reported_in_its_own_year(year):
    """Испорченная формула не становится составом графика вместо верных."""
    assert_broken_only_in(i09(eight_years([0] * 8, (), lost=year)), year)


@pytest.mark.parametrize("years", [2, 4, 6], ids=["short", "half", "long"])
def test_addition_during_construction_only_of_any_length(years):
    built = eight_years([30] * years + [0] * (8 - years), range(years))
    item = i09(built)
    assert item["status"] == c.PARTIAL, item["detail"]
    assert "«Добавка к телу»" in item["detail"], item["detail"]
    assert "против движения" not in item["detail"], item["detail"]


def test_row_with_numbers_read_in_one_of_eight_years_stays_broken():
    assert_broken_only_in(i09(eight_years([200] * 8, (4,))), 4)
