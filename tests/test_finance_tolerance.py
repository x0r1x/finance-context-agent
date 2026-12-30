"""Расхождение в пределах допуска проверку не проваливает, но и не замалчивается."""

import asyncio
import datetime

import pytest

from finance_context_agent.finance import audit, evidence, roles
from finance_context_agent.finance import controls as c
from finance_context_agent.finance.book import read_book
from finance_context_agent.finance.common import unit_scale

from .test_finance_blocks import Parser

TH, MN = "thousand", "million"


def rows(*lines, sheet="Отчет"):
    return [(sheet, i, None, label, list(values)) for i, (label, values) in enumerate(lines, 2)]


class Units(Parser):
    """Масштаб строки - из hints, как у парсера."""

    def __init__(self, data, units, formulas=()):
        super().__init__(data, formulas)
        self.units = units

    async def get_context(self, job):
        context = await super().get_context(job)
        for row in context["blocks"][0]["rows"]:
            if scale := self.units.get(row["label"]):
                row["hints"] = dict(scale=scale, currency="RUB")
        return context


def check(code, data, formulas=(), units=None, **kwargs):
    audit._cache.clear()
    parser = Units(data, units or {}, formulas)
    got = asyncio.run(
        audit.check(
            parser=parser, llm=None, job_id="j", codes=[code],
            analysis_date=datetime.date(2026, 1, 1), **kwargs,
        )  # fmt: skip
    )
    return got["checks"][0]


def opened(data, units, formulas=()):
    """Книга и её строки по подписи."""
    audit._cache.clear()
    book = asyncio.run(read_book(Units(data, units, formulas), "j"))
    return book, {r["primary"]: r for r in book.idx.values()}


def match_of(rec, role="CASH_BOP"):
    return roles.RoleMatch(role, rec["primary"], 100, "HIGH", rec=rec)


def empty():
    return {side: {} for side in ("left", "right", "gap", "ratio")}


# --- подпись ряда соответствует числам -------------------------------------------------------
# Первая строка каждой сверки в млн, остальные в тыс.: числа приведены к тысячам.


def labelled(series):
    assert series["left"]
    for side in ("left", "right", "gap"):
        for key, point in series[side].items():
            assert unit_scale(point["unit"]) == point["scale"] == 1000, (side, key, point)


def series_identity():
    data = rows(
        ("Активы", [1.0] * 4),
        ("Итого обязательства", [600.0] * 4),
        ("Капитал", [400.0] * 4),
    )
    return check("I01", data, units={"Активы": MN, "Итого обязательства": TH, "Капитал": TH})


def series_totals():
    book, r = opened(rows(("А", [2.0] * 4), ("Б", [1000.0] * 4)), {"А": MN, "Б": TH})
    series = empty()
    evidence._totals(series, "итог", r["А"], [r["Б"]])
    return dict(series=series)


def series_cash():
    data = rows(
        ("Конец", [1.0, 1.1, 1.2, 1.3]),
        ("Начало", [900.0, 1000.0, 1100.0, 1200.0]),
    )
    book, r = opened(data, {"Конец": MN, "Начало": TH})
    r["Начало"]["time_semantics"] = "BOP"
    book.pool = {"CASH_BOP": [match_of(r["Начало"])]}
    series = empty()
    used = {"CASH_EOP": match_of(r["Конец"], "CASH_EOP")}
    evidence.cash(book, used, c.ControlResult("I03", "t", c.NO_DATA), series)
    return dict(series=series)


def series_working_capital():
    data = rows(
        ("Запасы", [0.5, 0.65, 0.87, 1.2]),
        ("Дебиторка", [700.0] * 4),
        ("Кредиторка", [200.0] * 4),
        ("Изменение", [0.0, 150.0, 220.0, 330.0]),
    )
    units = {"Запасы": MN, "Дебиторка": TH, "Кредиторка": TH, "Изменение": TH}
    book, r = opened(data, units)
    book.pool = {"NWC_CHANGE": []}
    names = dict(INVENTORY="Запасы", AR="Дебиторка", AP="Кредиторка", NWC_CHANGE="Изменение")
    series = empty()
    used = {role: match_of(r[name], role) for role, name in names.items()}
    evidence.working_capital(book, used, c.ControlResult("I08", "t", c.NO_DATA), series)
    return dict(series=series)


def series_formula():
    """Одна строка в тыс.: масштаб ряда - тыс., а не 1."""
    data = rows(("База", [500.0] * 4), ("Выручка", [1000.0] * 4))
    book, r = opened(data, {"Выручка": TH}, [(f"Отчет!{x}3", f"={x}2*2") for x in "BCDE"])
    series = empty()
    used = {"REVENUE": match_of(r["Выручка"], "REVENUE")}
    evidence.formula_check(book, used, c.ControlResult("I18", "t", c.NO_DATA), series)
    return dict(series=series)


def series_cumulative():
    data = rows(
        ("Амортизация накопленная", [1000.0, 2000.0, 3000.0, 4000.0]),
        ("Амортизация", [1.0, 2.0, 3.0, 4.0]),
    )
    book, r = opened(data, {"Амортизация накопленная": TH, "Амортизация": MN})
    # Ось записанной книги годовая, накопительный ряд делаем квартальным.
    kept = r["Амортизация накопленная"]
    kept["time_semantics"] = "CUMULATIVE"
    kept["vals"] = {f"{y} Q{q}": kept["vals"][y] for y in list(kept["vals"]) for q in range(1, 5)}
    kept["cells"] = {p: kept["cells"][p[:4]] for p in kept["vals"]}
    book.pool = {"DA": [match_of(r[x], "DA") for x in ("Амортизация накопленная", "Амортизация")]}
    series = empty()
    used = {"DA": book.pool["DA"][0]}
    evidence.cumulative(book, used, c.ControlResult("I07", "t", c.NO_DATA), series)
    return dict(series=series)


@pytest.mark.parametrize(
    "site",
    [series_cumulative, series_identity, series_totals,
     series_cash, series_working_capital, series_formula],
)  # fmt: skip
def test_series_label_matches_the_numbers(site):
    labelled(site()["series"])


def test_an_unknown_unit_is_not_guessed():
    """У одной строки единицы нет - числа не пересчитаны и подпись остаётся как была."""
    data = rows(
        ("Активы", [1000.0] * 4),
        ("Итого обязательства", [600.0] * 4),
        ("Капитал", [400.0] * 4),
    )
    series = check("I01", data, units={"Активы": MN})["series"]
    for side, unit, scale in (("left", "млн", 1e6), ("right", "", 1.0)):
        point = next(iter(series[side].values()))
        assert (unit in point["unit"], point["scale"]) == (True, scale), (side, point)
