"""Расхождение в пределах допуска проверку не проваливает, но и не замалчивается."""

import asyncio
import datetime
import itertools
import logging

import pytest

from finance_context_agent.analyst import defects, tools
from finance_context_agent.finance import audit, evidence, roles, typed_numbers
from finance_context_agent.finance import controls as c
from finance_context_agent.finance.book import read_book
from finance_context_agent.finance.common import unit_scale

from .test_analyst_loop import OK, Model, calls, plan, run, say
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


# --- оборотный капитал: основная строка и составляющие в одной шкале ---------------------------


def working_capital(units, shift=0.0):
    """Составляющие и основная строка: числа записаны в своих единицах (млн или тыс.)."""
    parts = dict(Запасы=[500.0, 650.0, 870.0, 1200.0], Дебиторка=[700.0] * 4,
                 Кредиторка=[200.0] * 4)  # fmt: skip
    stock = [a + 500.0 for a in parts["Запасы"]]
    parts["Изменение"] = [0.0, 150.0, 220.0, 330.0]
    parts["Оборотный капитал"] = [v + shift for v in stock]
    # Движение без названной единицы записано в тех же числах, что и составляющие.
    written = {"Изменение": units.get("Запасы"), **units}
    down = {name: 1000 if written.get(name) == MN else 1 for name in parts}
    data = rows(*((name, [v / down[name] for v in values]) for name, values in parts.items()))
    book, r = opened(data, units)
    book.pool = {"NWC_CHANGE": []}
    names = dict(INVENTORY="Запасы", AR="Дебиторка", AP="Кредиторка",
                 NWC_CHANGE="Изменение", NWC="Оборотный капитал")  # fmt: skip
    result = c.ControlResult("I08", "t", c.NO_DATA)
    used = {role: match_of(r[name], role) for role, name in names.items()}
    evidence.working_capital(book, used, result, empty())
    return result


PARTS = ("Запасы", "Дебиторка", "Кредиторка", "Изменение")


@pytest.mark.parametrize(
    "units",
    [
        {**dict.fromkeys(PARTS, MN), "Оборотный капитал": TH},
        {**dict.fromkeys(PARTS, TH), "Оборотный капитал": MN},
        {**dict.fromkeys(PARTS, MN), "Изменение": TH, "Оборотный капитал": MN},
        # Единица движения не прочитана: остатки не пересчитаны и лежат в млн.
        {**dict.fromkeys(PARTS[:3], MN), "Оборотный капитал": TH},
    ],
)
def test_the_main_row_is_compared_in_the_scale_of_its_parts(units):
    same = working_capital(units)
    assert same.status == c.OK and not same.gaps, same.gaps
    differs = working_capital(units, shift=50.0)
    assert "расходится с суммой" in " ".join(differs.gaps)


# --- расхождение в пределах допуска названо: сколько, где, какой допуск -----------------------

WORD = "Есть расхождение в пределах допуска"
QUARTERS = ["2024 Q1", "2024 Q2", "2024 Q3", "2024 Q4", "2024"]


def small(code, data, formulas=(), units=None, **kwargs):
    return check(code, data, formulas, units, **kwargs).get("small_gap", "")


def dscr(stated, flow=(200.0,) * 4, **kwargs):
    data = rows(("CFADS", flow), ("Обслуживание долга", [100.0] * 4), ("DSCR", stated))
    return check("I15", data, **kwargs)


def test_one_period_is_named_with_size_share_cell_and_tolerance():
    item = dscr([2.0, 2.0, 2.0006, 2.0])
    said = item["small_gap"]
    assert item["status"] != c.BROKEN and said.startswith(WORD), said
    assert "до 0,0006 (0,03%) в 1 из 4 периодов" in said, said
    assert "2022 (Отчет!D4), допуск 0,1%." in said and said in item["detail"]


def test_several_periods_count_and_take_the_largest():
    said = dscr([2.0002, 2.0, 2.0018, 2.0])["small_gap"]
    assert "0,0018" in said and "в 2 из 4 периодов" in said and "2022 (" in said, said


@pytest.mark.parametrize("stated", [[2.0] * 4, [2.0, 2.0 + 4e-16, 2.0, 2.0]])
def test_zero_and_double_noise_are_silent(stated):
    item = dscr(stated)
    assert item["small_gap"] == "" and WORD not in item["detail"]


@pytest.mark.parametrize(("shift", "broken"), [(0.0999, False), (0.11, True)])
def test_tolerance_boundary(shift, broken):
    item = dscr([100.0, 100.0 + shift, 100.0, 100.0], flow=[10000.0] * 4)
    assert (item["status"] == c.BROKEN) is broken and bool(item["small_gap"]) is not broken


def balance(assets, debts, capital):
    data = rows(
        ("Активы", [assets] * 4), ("Итого обязательства", [debts] * 4), ("Капитал", [capital] * 4)
    )
    return check("I01", data)


def test_one_ruble_of_a_trillion_is_a_gap():
    said = balance(1e12, 6e11, 4e11 + 1)["small_gap"]
    assert "до 1 " in said, said


def test_a_rest_of_billions_is_noise():
    item = balance(0.1, 1_000_000_000.1, -1_000_000_000.0)
    assert item["status"] != c.BROKEN and item["small_gap"] == ""


def test_a_small_gap_is_named_next_to_a_large_one():
    item = dscr([2.0006, 3.0, 2.0, 2.0])
    assert item["status"] == c.BROKEN, item["detail"]
    # Крупное остаётся первым и в мелкое не попадает: свой период, свой размер.
    assert item["small"] == ["до 0,0006 (0,03%) в 1 из 4 периодов, больше всего в 2020 "
                             "(Отчет!B4), допуск 0,1%"]  # fmt: skip
    assert "1 из 4 периодов в 2021" in item["detail"].split(WORD)[0], item["detail"]


def test_a_large_gap_alone_is_not_called_small():
    item = dscr([2.0, 3.0, 2.0, 2.0])
    assert item["status"] == c.BROKEN and item["small_gap"] == ""


def debt(start):
    """График долга: движение по формулам, остаток на начало 2022 вписан числом."""
    data = rows(
        ("Остаток долга на начало периода", [1000.0, 900.0, start, start - 100]),
        ("Погашение долга", [-100.0] * 4),
        ("Остаток долга на конец периода", [900.0, 800.0, start - 100, start - 200]),
    )
    formulas = [(f"Отчет!{x}4", f"={x}2+{x}3") for x in "BCDE"]
    return data, [*formulas, ("Отчет!C2", "=B4"), ("Отчет!E2", "=D4")]


@pytest.mark.parametrize(("start", "broken"), [(800.5, False), (801.0, True)])
def test_a_debt_carry_over_is_judged_once(start, broken):
    # Перенос сверяют и основная строка, и график: порог один, ответ один.
    item = check("I09", *debt(start))
    assert (item["status"] == c.BROKEN) is broken, item["detail"]
    assert ("разрыв" in item["detail"]) is broken and bool(item["small_gap"]) is not broken


def cash(*starts):
    """Остаток на начало расходится с концом прошлого периода на заданные величины."""
    return rows(
        ("Денежные средства на начало периода", [1000.0, *(1000.0 + x for x in starts)]),
        ("Денежные средства на конец периода", [1000.0] * 4),
    )


def test_a_point_within_tolerance_is_not_a_known_defect():
    item = check("I03", cash(0.5, 300.0, 0.0))
    assert item["status"] == c.BROKEN and "до 0,5 " in item["small_gap"], item["detail"]
    assert item["series"]["gap"], "ряд нужен: по нему помечаются ячейки"
    assert [d.cell for d in defects.from_checks([item])] == ["Отчет!D2"]


def test_cross_report_in_unlabelled_units_is_converted_the_right_way():
    data = rows(("Амортизация", [1000.5, 2000.0, 3000.0, 4000.0])) + rows(
        ("Амортизация", [1.0, 2.0, 3.0, 4.0]), sheet="ОДДС"
    )
    said = small("I07", data)
    assert "до 0,0005 " in said and "0,05%" in said, said


def typed(values, percent, asked=None):
    """Одна вписанная ячейка C3 среди формул «база * 2»."""
    data = rows(("База", [v / 2 for v in values[:1] * 4]), ("Маржа", values))
    formulas = [(f"Отчет!{x}3", f"={x}2*2") for x in "BDE"]
    hints = {"Маржа": "rate", "База": "rate"} if percent else {}
    audit._cache.clear()
    parser = Percent(data, hints, formulas)
    got = asyncio.run(
        audit.check(parser=parser, llm=None, job_id="j", codes=["I18"], period=asked,
                    analysis_date=datetime.date(2026, 1, 1))  # fmt: skip
    )
    return got["checks"][0].get("small_gap", "")


class Percent(Parser):
    def __init__(self, data, percent, formulas=()):
        super().__init__(data, formulas)
        self.percent = percent

    async def get_context(self, job):
        context = await super().get_context(job)
        for row in context["blocks"][0]["rows"]:
            if unit := self.percent.get(row["label"]):
                row["hints"] = dict(unit=unit)
        return context


def test_percent_cells_are_named_in_points():
    said = typed([1.2, 1.2006, 1.2, 1.2], percent=True)
    assert "до 0,06 п.п. (0,05%)" in said, said


def test_the_absolute_tolerance_of_percent_cells_is_in_points_too():
    said = typed([0.0001, 0.0001007, 0.0001, 0.0001], percent=True)
    assert "до 0,00007 п.п." in said and "допуск 0,0001 п.п." in said, said


def test_typed_numbers_name_only_the_asked_period():
    values = [2000.0, 2000.5, 2000.0, 2000.0]
    assert "(Отчет!C3)" in typed(values, percent=False, asked="2021")
    assert typed(values, percent=False, asked="2022") == ""


def test_a_transfer_names_both_cells():
    data = rows(
        ("Долг на начало периода", [1000.0, 900.5, 800.0, 700.0]),
        ("Выдача кредита", [0.0] * 4),
        ("Погашение долга", [100.0] * 4),
        ("Долг на конец периода", [900.0, 800.5, 700.0, 600.0]),
    )
    said = small("I09", data)
    assert "до 0,5 " in said and "2021 (Отчет!B5, Отчет!C2)" in said, said


def retained(units=None, divide=1):
    """Накопленная прибыль: изменение 100 = прибыль 1000 + переоценка -900,5 (допуск 1)."""
    data = rows(
        ("Нераспределенная прибыль", [(5000.0 + 100 * i) / divide for i in range(4)]),
        ("Чистая прибыль", [1000.0] * 4),
        ("Переоценка", [-900.5] * 4),
    )
    formulas = [(f"Отчет!{x}2", f"={p}2+{x}3+{x}4") for p, x in zip("BCD", "CDE", strict=True)]
    return data, formulas, units


def test_the_tolerance_the_check_applied_is_the_one_named():
    said = small("I02", *retained())
    assert "до 0,5 " in said and "0,000001" not in said, said
    assert "2021 (Отчет!B2, Отчет!C2)" in said, said


def test_a_year_total_takes_the_unit_of_its_row():
    data = rows(("Выручка", [10.0, 20.0, 30.0, 40.0, 100.05]))
    audit._cache.clear()
    parser = Units(data, {"Выручка": TH}, [("Отчет!F2", "SUM(B2:E2)")])
    parser.periods = QUARTERS
    got = asyncio.run(audit.check(parser=parser, llm=None, job_id="j", codes=["I16"]))
    said = got["checks"][0]["small_gap"]
    assert "до 0,05 тыс. руб. " in said and "из 1 сверок" in said and "Отчет!F2" in said, said


def rate(stated):
    data = rows(
        ("Проценты", [12.0, stated, 12.0, 12.0]),
        ("Долг на начало периода", [100.0] * 4),
        ("Долг на конец периода", [100.0] * 4),
        ("Ставка по кредиту, %", [0.12] * 4),
    )
    return check("I10", data)


def test_interest_rate_uses_its_own_tolerance():
    said = rate(12.4)["small_gap"]
    assert "п.п." in said and "допуск 0,5 п.п. или 20% ставки" in said, said
    assert rate(12.0)["small_gap"] == ""


def test_a_stated_rate_takes_the_nearest_of_the_expectations_that_pass():
    """Ближайшее ожидание не проходит допуск, следующее проходит: ставка по-прежнему
    подтверждена, и разница - до прошедшего."""
    book, _ = opened(rows(("Проценты", [100.0] * 4), ("Ставка", [0.1] * 4)), {})
    matches = []
    token = c.matched.set(matches)
    try:
        bases = (998.9996, 1001.0008, 996.9984)
        assert evidence._stated_rate(
            book.model, ["Отчет!B3"], set(), 100.0, bases, (1,), "2020", ["Отчет!B2"]
        )
    finally:
        c.matched.reset(token)
    assert "до 0,1 " in phrase(book, matches=matches)


def test_period_slice_and_log_without_numbers(caplog):
    caplog.set_level(logging.INFO, logger=audit.__name__)
    said = dscr([2.0002, 2.0, 2.0018, 2.0], period="2020")["small_gap"]
    assert "в 1 из 1 " in said and "0,0018" not in said, said
    lines = [r.getMessage() for r in caplog.records if "step=small_gap" in r.getMessage()]
    assert lines == ["finance check=I15 step=small_gap outcome=found periods=1"]


def test_a_failing_phrase_does_not_change_the_check(monkeypatch, caplog):
    plain = dscr([2.0] * 4)
    monkeypatch.setattr(audit, "_plain", lambda *a: 1 / 0)
    item = dscr([2.0, 2.0006, 2.0, 2.0])
    for key in ("status", "gaps", "detail"):
        assert item[key] == plain[key]
    assert item["small_gap"] == ""
    assert "check=I15 step=small_gap outcome=failed reason=ZeroDivisionError" in caplog.text


def test_text_report_does_not_hide_or_cut_the_phrase():
    said = f"{WORD}: до 1 руб. (0,01%)."
    item = dict(code="I01", title="Баланс", status=c.OK, detail="х" * 20000 + " " + said,
                small_gap=said, rows={}, reason=None)  # fmt: skip
    assert said in audit._render([item])


# --- одна функция отбора: свои допуски, единицы, метки --------------------------------------


def phrase(book, series=None, matches=(), code="I01"):
    item = dict(code=code, status=c.OK, detail="", series=series or empty(), matches=list(matches))
    audit._say_small(book, item)
    return item["small_gap"]


def test_an_address_without_a_sheet_is_refused_with_a_reason(caplog):
    book, _ = opened(rows(("CFADS", [1.0] * 4)), {})
    records = [("2023", 0.5, 1000.5, 1000.0, 1.0, [a], None, None) for a in ("Отчет", "C5")]
    assert phrase(book, matches=records) == ""
    assert "reason=address_without_sheet points=2" in caplog.text and "1000" not in caplog.text


def test_different_tolerances_are_different_phrases():
    book, _ = opened(rows(("А", [1.0] * 4), ("Б", [1.0] * 4)), {})
    records = [
        ("2020", 0.5, 1000.5, 1000.0, 1.0005, ["Отчет!B2"], None, None),
        ("2021", 0.4, 12.4, 12.0, 2.4, ["Отчет!C3"], None, "0,5 п.п. или 20% ставки"),
    ]
    said = phrase(book, matches=records)
    assert said.count(WORD) == 2 and "допуск 0,1%." in said and "20% ставки." in said, said


# --- каждая точка сверки: размер, единица и ячейка из строк самой сверки ---------------------

KINDS = ["тыс", "тыс и млн", "без единицы"]


def pair(kind, first="А", second="Б"):
    """(единицы, делитель чисел второй строки): первая в тыс., вторая - тыс., млн или никакая."""
    units = {first: TH}
    if kind != "без единицы":
        units[second] = MN if kind == "тыс и млн" else TH
    return units, 1000 if kind == "тыс и млн" else 1


def captured(book, drive):
    matches = []
    token = c.matched.set(matches)
    try:
        series = drive()
    finally:
        c.matched.reset(token)
    return phrase(book, series, matches)


def site_rollforward(kind):
    units, k = pair(kind)
    book, r = opened(rows(("А", [1000.5] * 4), ("Б", [1000 / k] * 4)), units)

    def drive():
        c.rollforward_check(r["Б"], r["А"], [], "долг")

    return book, drive


def site_other_rows(kind):
    units = {"Нераспределенная прибыль": MN if kind == "тыс и млн" else TH,
             "Чистая прибыль": TH, "Переоценка": TH}  # fmt: skip
    if kind == "без единицы":
        units = {}
    data, formulas, _ = retained(divide=1000 if kind == "тыс и млн" else 1)
    book, r = opened(data, units, formulas)

    def drive():
        c._retained_control(
            "I02", "t", r["Нераспределенная прибыль"], r["Чистая прибыль"], None,
            model=book.model, idx=book.idx,
        )  # fmt: skip

    return book, drive


def site_unlabelled(kind):
    units, _ = pair(kind, "Амортизация", "Depreciation")
    values = [1000.5, 2000.5, 3000.5, 4000.5]
    data = rows(("Амортизация", values), ("Depreciation", [(v - 0.5) / 1000 for v in values]))
    book, r = opened(data, units)
    anchor = ("Отчет!Амортизация", r["Амортизация"])
    other = ("Отчет!Depreciation", r["Depreciation"])

    def drive():
        c._cross_report_control("I07", "t", anchor, [other], "", "")

    return book, drive


def site_totals(kind):
    units, k = pair(kind)
    book, r = opened(rows(("А", [1000.5] * 4), ("Б", [1000 / k] * 4)), units)

    def drive():
        series = empty()
        evidence._totals(series, "итог", r["А"], [r["Б"]])

    return book, drive


def site_cash(kind):
    units, k = pair(kind, "Старое начало", "Начало")
    units["Конец"] = TH
    start = [900.0, 1000.0, 1100.0, 1200.0]
    data = rows(("Конец", [1000.0, 1100.0, 1200.0, 1300.0]), ("Начало", [v / k for v in start]),
                ("Старое начало", [v + 0.5 for v in start]))  # fmt: skip
    book, r = opened(data, units)
    r["Начало"]["time_semantics"] = "BOP"
    book.pool = {"CASH_BOP": [match_of(r["Начало"])]}
    used = {"CASH_EOP": match_of(r["Конец"], "CASH_EOP"),
            "CASH_BOP": match_of(r["Старое начало"])}  # fmt: skip

    def drive():
        evidence.cash(book, used, c.ControlResult("I03", "t", c.NO_DATA), empty())

    return book, drive


def site_working_capital(kind):
    units, k = pair(kind, "Оборотный капитал", "Запасы")
    for name in ("Дебиторка", "Кредиторка", "Изменение"):
        if "Запасы" in units:
            units[name] = units["Запасы"]
    inventory, receivable = [500.0, 650.0, 870.0, 1200.0], [700.0, 710.0, 790.0, 800.0]
    payable = [200.0, 260.0, 270.0, 330.0]
    stock = [a + b - d for a, b, d in zip(inventory, receivable, payable, strict=True)]
    flow = [0.0] + [q - p for p, q in itertools.pairwise(stock)]
    data = rows(
        ("Запасы", [v / k for v in inventory]), ("Дебиторка", [v / k for v in receivable]),
        ("Кредиторка", [v / k for v in payable]), ("Изменение", [v / k for v in flow]),
        ("Оборотный капитал", [v + 0.5 for v in stock]),
    )  # fmt: skip
    book, r = opened(data, units)
    book.pool = {"NWC_CHANGE": []}
    names = dict(INVENTORY="Запасы", AR="Дебиторка", AP="Кредиторка",
                 NWC_CHANGE="Изменение", NWC="Оборотный капитал")  # fmt: skip
    used = {role: match_of(r[name], role) for role, name in names.items()}

    def drive():
        evidence.working_capital(book, used, c.ControlResult("I08", "t", c.NO_DATA), empty())

    return book, drive


def site_identity(kind):
    units, k = pair(kind, "EBITDA", "EBITDA после корректировок")
    for name in ("EBIT", "Амортизация"):
        if "EBITDA после корректировок" in units:
            units[name] = units["EBITDA после корректировок"]
    adjusted, da = [1000.0, 1100.0, 1250.0, 1400.0], [100.0, 130.0, 120.0, 150.0]
    data = rows(
        ("EBIT", [(a - d) / k for a, d in zip(adjusted, da, strict=True)]),
        ("EBITDA", [1900.0, 1100.5, 1250.5, 1400.5]),
        ("EBITDA после корректировок", [v / k for v in adjusted]),
        ("Амортизация", [v / k for v in da]),
    )
    book, _ = opened(data, units)
    selected = audit._selected(book, {}, {})

    def drive():
        result = c.ControlResult("I06", "t", c.BROKEN, "")
        evidence.identity(book, selected, result, empty())

    return book, drive


def site_stated_rate(kind):
    units, k = pair(kind, "Налог на прибыль", "Ставка налога")
    if kind == "без единицы":
        units = {}
    data = rows(("Налог на прибыль", [200.1] * 4), ("Прибыль до налогообложения", [1000 / k] * 4),
                ("Ставка налога", [0.2] * 4))  # fmt: skip
    if kind != "без единицы":
        units["Прибыль до налогообложения"] = units["Ставка налога"]
        del units["Ставка налога"]
    book, _ = opened(data, units)

    def drive():
        evidence._stated_rate(
            book.model, ["Отчет!B4"], set(), 200.1, (1000.0,), (1,), "2020", ["Отчет!B2"]
        )

    return book, drive


def site_typed(kind):
    units = {} if kind == "без единицы" else {"А": TH, "База": TH}
    data = rows(("База", [1000.0] * 4), ("А", [2000.0, 2000.5, 2000.0, 2000.0]))
    formulas = [(f"Отчет!{x}3", f"={x}2*2") for x in "BDE"]
    book, _ = opened(data, units, formulas)

    def drive():
        typed_numbers.find(book)

    return book, drive


SITES = [site_rollforward, site_other_rows, site_totals, site_cash, site_working_capital,
         site_identity, site_unlabelled, site_stated_rate, site_typed]  # fmt: skip
# Неподписанные единицы: две разные названные единицы до этой ветки не доходят.
CASES = [(s, k) for s in SITES for k in KINDS if (s, k) != (site_unlabelled, "тыс и млн")]


@pytest.mark.parametrize(("site", "kind"), CASES)
def test_every_own_comparison_takes_unit_and_cell_from_its_rows(site, kind):
    text = captured(*site(kind))
    unit = "(в единицах книги)" if kind == "без единицы" else "тыс. руб."
    size = "0,1" if site is site_stated_rate else "0,5"
    # Числа пересчитаны в шкалу опоры: её единица известна и без единицы второй строки.
    if site is site_unlabelled:
        unit = "тыс. руб."
    # Составляющие все в млн - сверка идёт в их шкале.
    if (site, kind) == (site_working_capital, "тыс и млн"):
        unit, size = "млн руб.", "0,0005"
    assert f"до {size} {unit} " in text and "Отчет!" in text, text


@pytest.mark.parametrize("kind", KINDS)
def test_series_points_take_unit_from_their_rows(kind):
    units, k = pair(kind, "Активы", "Капитал")
    if "Капитал" in units:
        units["Итого обязательства"] = units["Капитал"]
    data = rows(
        ("Активы", [1000.0] * 4),
        ("Итого обязательства", [600.0 / k] * 4),
        ("Капитал", [v / k for v in (400.0, 400.5, 400.0, 400.0)]),
    )
    unit = "(в единицах книги)" if kind == "без единицы" else "тыс. руб."
    said = small("I01", data, units=units)
    assert f"до 0,5 {unit} " in said and "2021 (Отчет!C2)" in said, said


def test_two_currencies_of_one_scale_have_no_common_unit():
    recs = [dict(units="млн руб."), dict(units="млн USD")]
    assert c.unit_of(recs, 1e6) is None and c.unit_of(recs[:1], 1e6) == ("млн руб.", 1e6)


# --- вторая величина не меняется ------------------------------------------------------------


@pytest.mark.parametrize("scale", [1e-4, 1.0, 1e9])
def test_statuses_and_gaps_do_not_depend_on_the_phrase(monkeypatch, scale):
    data = rows(
        ("Активы", [1000 * scale, 1000 * scale, 1200 * scale, 1000 * scale]),
        ("Итого обязательства", [600 * scale] * 4),
        ("Капитал", [400 * scale, 400.5 * scale, 400 * scale, 400 * scale]),
        ("Долг на начало периода", [1000 * scale, 900.5 * scale, 800 * scale, 700 * scale]),
        ("Погашение долга", [100 * scale] * 4),
        ("Долг на конец периода", [900 * scale, 800.5 * scale, 700 * scale, 600 * scale]),
        ("Проценты", [120 * scale] * 4),
        ("Ставка по кредиту, %", [0.12] * 4),
    )
    kept = ("status", "gaps", "rows", "cells", "series", "reason", "failed", "edges")

    def run():
        audit._cache.clear()
        got = asyncio.run(
            audit.check(parser=Parser(data), llm=None, job_id="j",
                        analysis_date=datetime.date(2026, 1, 1))  # fmt: skip
        )
        return got["checks"]

    after = run()
    assert any(x["small_gap"] for x in after)
    monkeypatch.setattr(c, "match", lambda *a, **k: None)
    monkeypatch.setattr(audit, "_say_small", lambda book, item: item.pop("matches", None))
    for one, two in zip(run(), after, strict=True):
        assert {k: one[k] for k in kept} == {k: two[k] for k in kept}, one["code"]
        said = two["detail"].removesuffix(f" {two['small_gap']}")
        assert said.rstrip(".") == one["detail"].rstrip(".")
        assert two["detail"].endswith(two["small_gap"])


# --- строку в конце ответа пишет код, а не модель ---------------------------------------------

LINE = "Расхождения в пределах допуска: "
CFADS = rows(("CFADS", [200.0] * 4), ("Обслуживание долга", [100.0] * 4),
             ("DSCR", [2.0, 2.0, 2.0006, 2.0]))  # fmt: skip


@pytest.fixture(autouse=True)
def roles_without_model(monkeypatch):
    """Спорные роли проверки спрашивают у модели и забрали бы ход из сценария."""

    async def check(**kwargs):
        return await audit.check(**{**kwargs, "llm": None})

    monkeypatch.setattr(tools, "finance_check", check)


def answered(text, tool=("check", {"codes": ["I15"]}), need="reconcile", parser=None):
    audit._cache.clear()
    result = [(1, ["t1"])]
    model = Model(calls(plan(("сверь", need)), tool), calls(say(text, *result)), *[OK] * 3)
    reply = run(model, "сверь", parser=parser or Parser(CFADS))
    return reply.text, model


def test_the_line_is_added_when_the_model_is_silent():
    text, model = answered("Расхождений нет.")
    assert f"{LINE}" in text and "(I15) - до 0,0006 (0,03%) в 1 из 4 периодов" in text, text
    assert "2022 (Отчет!D4), допуск 0,1%." in text
    # Модели - только код проверки, без фразы и цифр расхождения.
    shown = model.sent(1)
    assert "small_gaps" in shown and "Есть расхождение" not in shown


def test_the_line_is_added_next_to_a_violation():
    data = rows(("CFADS", [200.0] * 4), ("Обслуживание долга", [100.0] * 4),
                ("DSCR", [2.0006, 3.0, 2.0, 2.0]))  # fmt: skip
    text, model = answered("Проверил.", parser=Parser(data))
    assert "НАРУШЕНО" in model.sent(1) and "small_gaps" in model.sent(1)
    line = text[text.index(LINE) :]
    said = "(I15, помимо нарушения) - до 0,0006 (0,03%) в 1 из 4 периодов"
    assert said in line and "2021" not in line, line


def test_a_violation_without_rows_is_still_mentioned_in_the_line(monkeypatch):
    faked(monkeypatch, [{**said("I05"), "status": c.BROKEN}])
    text, _ = answered("Проверил.")
    assert "(I05, помимо нарушения) - до 12 тыс. руб." in text, text


@pytest.mark.parametrize(
    ("first", "second", "line"),
    [
        (c.BROKEN, "ПРОВЕРЕНО", "(I05, помимо нарушения) - до 12 тыс. руб. (0,03%) в 2 из 9 "
         "периодов, больше всего в А!B1, допуск 0,1%; Проверка I05 (I05) - до 12"),
        ("ПРОВЕРЕНО", c.BROKEN, "(I05) - до 12 тыс. руб. (0,03%) в 2 из 9 "
         "периодов, больше всего в А!B1, допуск 0,1%; Проверка I05 (I05, помимо нарушения)"),
    ],
)  # fmt: skip
def test_the_violation_belongs_to_the_run_that_found_it(monkeypatch, first, second, line):
    """Та же проверка по другим строкам: пометка одного запуска к другому не переходит."""
    runs = [[{**said("I05", place=place), "status": status}]
            for status, place in ((first, "А!B1"), (second, "Б!B1"))]  # fmt: skip

    async def check(**kwargs):
        return {"checks": runs.pop(0)}

    monkeypatch.setattr(tools, "finance_check", check)
    asked = [("check", {"codes": ["I05"], "period": x}) for x in ("2020", "2021")]
    model = Model(calls(plan(("сверь", "reconcile")), *asked),
                  calls(say("Проверил.", (1, ["t1", "t2"]))), *[OK] * 3)  # fmt: skip
    audit._cache.clear()
    text = run(model, "сверь", parser=Parser(CFADS)).text
    assert line in text, text


def test_the_remembered_error_keeps_only_the_periods_that_failed():
    data = rows(("CFADS", [200.0] * 4), ("Обслуживание долга", [100.0] * 4),
                ("DSCR", [2.0006, 3.0, 2.0, 2.0]))  # fmt: skip
    audit._cache.clear()
    model = Model(calls(plan(("сверь", "reconcile")), ("check", {"codes": ["I15"]})),
                  calls(say("Проверил.", (1, ["t1"]))), *[OK] * 3)  # fmt: skip
    (error,) = run(model, "сверь", parser=Parser(data)).memory["errors"]
    assert [key.rsplit(" / ", 1)[-1] for key, _ in error["periods"]] == ["2021"]


def test_an_answer_without_checks_gets_no_line():
    text, _ = answered("Вот строки.", tool=("read_rows", {"rows": ["r0"]}), need="value")
    assert LINE not in text


def test_the_prompt_tells_not_to_call_it_exact():
    _, model = answered("Расхождений нет.")
    assert "small_gaps" in model.sent(0) and "сошлось точно" in model.sent(0)


def said(code, place="2024 (Баланс!F20)"):
    text = f"до 12 тыс. руб. (0,03%) в 2 из 9 периодов, больше всего в {place}, допуск 0,1%"
    return dict(code=code, title=f"Проверка {code}", status="ПРОВЕРЕНО", reason=None, rows={},
                cells=[], series={}, detail=f"Сошлось. Есть: {text}.",
                small_gap=f"Есть: {text}.", small=[text])  # fmt: skip


def faked(monkeypatch, items):
    async def check(**kwargs):
        return {"checks": items}

    monkeypatch.setattr(tools, "finance_check", check)


def test_every_check_is_named_however_many(monkeypatch):
    faked(monkeypatch, [said(f"I{i:02d}") for i in range(1, 10)])
    text, _ = answered("Всё сходится.", tool=("audit", {}), need="audit")
    line = text[text.index(LINE) :]
    assert all(f"(I{i:02d}) - до 12" in line for i in range(1, 10)) and "ещё" not in line, line


def test_the_line_is_not_cut_with_a_long_answer(monkeypatch):
    faked(monkeypatch, [said("I05")])
    text, _ = answered("Всё сходится, нарушений нет. " * 2000)
    assert text.index(LINE) > 0 and "(I05) - до 12 тыс. руб." in text


@pytest.mark.parametrize(
    "answer",
    [
        "По I05 расхождение 12.",
        "Проверка I05: расхождение до 12 тыс. руб.",
    ],
)
def test_the_line_is_written_whatever_the_model_said(monkeypatch, answer):
    faked(monkeypatch, [said("I05", place="Баланс!F20")])
    text, _ = answered(answer)
    assert f"{LINE}Проверка I05 (I05) - до 12 тыс. руб." in text, text


@pytest.mark.parametrize(("first", "second"), [("2020", "2022"), ("2022", "2020")])
def test_two_calls_of_one_check_keep_both_and_the_same_text_once(first, second):
    data = rows(("CFADS", [200.0] * 4), ("Обслуживание долга", [100.0] * 4),
                ("DSCR", [2.0002, 2.0, 2.0018, 2.0]))  # fmt: skip
    audit._cache.clear()
    asked = [("check", {"codes": ["I15"], "period": x}) for x in (first, second)]
    repeat = ("check", {"codes": ["I15", "I01"], "period": first})
    model = Model(calls(plan(("сверь", "reconcile")), *asked, repeat),
                  calls(say("Проверил.", (1, ["t1", "t2"]))), *[OK] * 3)  # fmt: skip
    line = run(model, "сверь", parser=Parser(data)).text
    assert line.count("2020 (Отчет!B4)") == 1 and line.count("2022 (Отчет!D4)") == 1, line


# --- размер, доля и проценты - одной и той же точки -------------------------------------------


def test_the_share_belongs_to_the_named_point():
    data = rows(
        ("Активы", [1000.0, 100000.0, 1000.0, 1000.0]),
        ("Итого обязательства", [600.0] * 4),
        ("Капитал", [400.9, 99402.0, 400.0, 400.0]),
    )
    said_ = small("I01", data)
    assert "до 2 " in said_ and "(0,002%)" in said_, said_


def percent_book():
    parser = Percent(rows(("Проценты", [10.0] * 4), ("Ставка", [0.1] * 4)), {"Ставка": "rate"})
    audit._cache.clear()
    return asyncio.run(read_book(parser, "j"))


@pytest.mark.parametrize(
    ("cells", "expected"),
    [(["Отчет!B2", "Отчет!B3"], "до 0,005 (в единицах книги) "),
     (["Отчет!B3", "Отчет!B2"], "до 0,5 п.п. ")],  # fmt: skip
)
def test_points_of_percent_depend_on_the_compared_number(cells, expected):
    """Первая ячейка - само сравненное число, остальные - операнды его расчёта."""
    record = ("2020", 0.005, 10.005, 10.0, 0.01, cells, None, None)
    assert expected in phrase(percent_book(), matches=[record])


def test_a_stated_rate_over_converted_amounts_keeps_their_scale():
    """I11: налог в млн приведён к тыс. чистой прибыли - и расхождение в тыс."""
    data = rows(
        ("Прибыль до налогообложения", [1000.0] * 4),
        ("Налог на прибыль", [-0.2, -0.2001, -0.2, -0.2]),
        ("Чистая прибыль", [800.0, 799.9, 800.0, 800.0]),
        ("Ставка налога", [0.2] * 4),
    )
    units = {"Прибыль до налогообложения": TH, "Налог на прибыль": MN, "Чистая прибыль": TH}
    said_ = small("I11", data, [(f"Отчет!{x}3", f"=-{x}2*{x}5/1000") for x in "BCDE"], units)
    assert "до 0,1 тыс. руб. " in said_, said_


@pytest.mark.parametrize(
    ("profit", "revaluation", "status"),
    [(108.0, -7.892, c.CALC), (37.0, 63.1, c.BROKEN)],
)
def test_the_boundary_of_the_retained_earnings_check_is_as_before(profit, revaluation, status):
    data = rows(
        ("Нераспределенная прибыль", [5000.0 + 100 * i for i in range(4)]),
        ("Чистая прибыль", [profit] * 4),
        ("Переоценка", [revaluation] * 4),
    )
    formulas = [(f"Отчет!{x}2", f"={p}2+{x}3+{x}4") for p, x in zip("BCD", "CDE", strict=True)]
    assert check("I02", data, formulas)["status"] == status


@pytest.mark.parametrize(("other", "k"), [(1000.0, 0.001), (0.001, 1000)])
def test_the_multiplier_of_an_unlabelled_row_is_the_real_one(other, k):
    values = [1.0, 2.0, 3.0, 4.0]
    book, r = opened(rows(("А", values), ("Б", [v * other for v in values])), {})
    got = c._unlabeled_scale(r["А"], r["Б"], list(r["А"]["vals"]), other)
    assert got == pytest.approx(k)


# --- слагаемые из формулы накопленной прибыли - в одной шкале с движением ---------------------


@pytest.mark.parametrize("millions", [(), ("Чистая прибыль",), ("Переоценка",),
                                      ("Чистая прибыль", "Переоценка")])  # fmt: skip
def test_extra_rows_of_the_formula_are_scaled_before_the_comparison(millions):
    """Изменение 100 тыс. = прибыль 1000 тыс. - переоценка 900 тыс.; часть строк записана в млн."""
    names = ("Нераспределенная прибыль", "Чистая прибыль", "Переоценка")
    values = ([5000.0 + 100 * i for i in range(4)], [1000.0] * 4, [-900.0] * 4)
    data = rows(*(
        (name, [v / (1000 if name in millions else 1) for v in line])
        for name, line in zip(names, values, strict=True)
    ))  # fmt: skip
    formulas = [(f"Отчет!{x}2", f"={p}2+{x}3+{x}4") for p, x in zip("BCD", "CDE", strict=True)]
    units = {name: MN if name in millions else TH for name in names}
    item = check("I02", data, formulas, units)
    assert item["status"] == c.CALC, item["detail"]
