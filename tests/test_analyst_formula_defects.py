"""Дефекты по формулам книги: по тесту на класс. Только синтетика."""

import asyncio

from finance_context_agent.analyst import defects
from finance_context_agent.analyst.book import load_book
from finance_context_agent.analyst.tools import Toolbox
from tests.test_analyst_book import BookParser, row, year_axis
from tests.test_analyst_tools import TODAY

S = "Смета"
COLS = "CDEFG"


def parser(rows, links):
    return BookParser([year_axis(S, (2019, 2020, 2021, 2022, 2023))], rows, links)


def line(number, label, values, **extra):
    return row(S, number, label, [str(v) for v in values], **extra)


def formulas(number, texts):
    return [(f"{S}!{c}{number}", t, []) for c, t in zip(COLS, texts, strict=True) if t]


def found(book_parser):
    book = asyncio.run(load_book(book_parser, "j"))
    return book, defects.from_formulas(book)


def block(total_to=3, hints=None, last_links=(), rng_from=2, label="Вахта"):
    extra = {"hints": hints} if hints else {}
    rows = [
        line(2, "Уборка", [1] * 5),
        line(3, "Ремонт", [2] * 5),
        line(4, label, [4] * 5, **extra),
        line(5, "Всего затрат", [3] * 5),
    ]
    links = formulas(5, [f"SUM({c}{rng_from}:{c}{total_to})" for c in COLS])
    return parser(rows, links + list(last_links))


def test_total_missing_an_adjacent_row():
    book, got = found(block())
    assert (got[0].kind, got[0].cell, got[0].stands) == ("omitted", f"{S}!C5", 3)
    assert got[0].expected is None
    assert len(got) == 5 and "Вахта" in got[0].what
    issue = defects.issues(book, got)[0]
    assert "похоже на пропуск" in issue.text and "должно" not in issue.text
    assert all(right is None for _, right in issue.pairs)  # подсказки fix не будет
    # Не пропуск: полный итог, расчёт из отрезка, другая единица, строка над отрезком
    # (выручка, остаток на начало), справочная строка и строка, которую читает формула.
    assert found(block(total_to=4))[1] == []
    assert found(block(last_links=formulas(4, [f"{c}2/{c}3" for c in COLS])))[1] == []
    assert found(block(hints={"unit": "rate"}))[1] == []
    assert found(block(total_to=4, rng_from=3))[1] == []
    assert found(block(label="в т.ч. премии"))[1] == []
    assert found(block(last_links=[(f"{S}!H9", "C4*2", [f"{S}!C4"])]))[1] == []
    assert found(block(last_links=[(f"{S}!H4", "SUM(C4:G4)", [f"{S}!C4:G4"])]))[1]
    audit = asyncio.run(Toolbox(block(), "j", TODAY).run("audit", {}))
    assert "Вахта" in audit["cell_defects"][0]["text"]


def test_reference_frozen_from_some_period():
    rows = [line(2, "Индекс", [1, 2, 3, 4, 5]), line(3, "Расход", [10, 20, 30, 30, 30])]
    links = formulas(3, ["C2*10", "D2*10", "E2*10", "$E$2*10", "$E$2*10"])
    got = found(parser(rows, links))[1]
    assert [(d.kind, d.cell) for d in got] == [("frozen", f"{S}!F3"), ("frozen", f"{S}!G3")]
    assert found(parser(rows, formulas(3, ["$C$2*10"] * 5)))[1] == []
    forecast = formulas(3, ["C2", "D2", "E2", "$E$2*1.05", "$E$2*1.10"])
    assert found(parser(rows, forecast))[1] == []


def test_number_typed_instead_of_reference_mid_row():
    def rate(tail):
        value = {"addr": "B9", "role": "value", "header": "Значение", "cached_value": "0.175"}
        rows = [line(2, "Ставка", ["0.175"] * 3 + [tail] * 2, cells=[value])]
        return parser(rows, formulas(2, ["$B$9"] * 3 + [""] * 2))

    book, got = found(rate("0.145"))
    assert [(d.kind, d.cell, str(d.expected)) for d in got] == [
        ("pasted", f"{S}!F2", "0.175"), ("pasted", f"{S}!G2", "0.175")]
    issue = defects.issues(book, got)[0]
    assert "стоит 0.145, по ней было бы 0.175" in issue.text
    assert all(right is None for _, right in issue.pairs)
    assert found(rate("0"))[1] == [] and found(rate("0.175"))[1] == []
