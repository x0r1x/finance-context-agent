"""Что стоит за строкой: блок, двойная роль, номера периодов вместо сумм, мосты, база ставки."""

import datetime

import pytest

from finance_context_agent.finance import audit
from finance_context_agent.finance import controls as c

YEARS = ["2020", "2021", "2022", "2023"]
COLS = "BCDE"


class Parser:
    """rows: (лист, номер, заголовок блока или None, подпись, значения)."""

    def __init__(self, rows, formulas=(), periods=None):
        self.rows, self.formulas = rows, list(formulas)
        self.periods = periods or YEARS

    async def head_catalog_etag(self, job):
        return str(id(self))

    async def get_context(self, job):
        names = list(dict.fromkeys(r[0] for r in self.rows))
        periods = [dict(col=i + 2, period_key=p) for i, p in enumerate(self.periods)]
        axes = [dict(id=n, sheet=n, header_row=1, periods=periods) for n in names]
        blocks = [
            dict(
                sheet=name,
                rows=[
                    dict(
                        row_key=f"{name}|{number}|a",
                        sheet=name,
                        row=number,
                        label=label,
                        label_path=[title] if title else [],
                        series=[
                            dict(axis_id=name, values=values),
                        ],
                    )
                    for sheet, number, title, label, values in self.rows
                    if sheet == name
                ],
            )
            for name in names
        ]
        return dict(axes=axes, blocks=blocks)

    async def get_graph(self, job):
        return {"links": [dict(cell=cell, formula=f) for cell, f in self.formulas]}

    async def trace(self, job, address, **kwargs):
        return {"nodes": []}


async def all_roles(rows, formulas=()):
    await roles(rows, formulas)
    book = list(audit._cache.values())[-1]
    return {
        role: (ms[0].rec["sheet"], ms[0].rec["row"])
        for role, ms in book.candidates.items()
        if ms
    }


async def roles(rows, formulas=()):
    audit._cache.clear()
    result = await audit.check(
        parser=Parser(rows, formulas),
        llm=None,
        job_id="j",
        codes=["I09"],
        analysis_date=datetime.date(2026, 1, 1),
    )
    book = list(audit._cache.values())[-1]
    found = {
        role: (ms[0].rec["sheet"], ms[0].rec["row"])
        for role, ms in book.candidates.items()
        if ms and role.startswith("DEBT")
    }
    return found, result["checks"][0]


def block(sheet, first, title, values=(100, 75, 50, 25), repay="Погашение за период"):
    end = [v - 25 for v in values]
    return [
        (sheet, first, title, "Остаток на начало периода", list(values)),
        (sheet, first + 1, title, repay, [-25] * 4),
        (sheet, first + 2, title, "Остаток на конец периода", end),
    ]


def movement(sheet, first):
    return [(f"{sheet}!{x}{first + 2}", f"{x}{first}+{x}{first + 1}") for x in COLS]


ASSETS = "Основные средства"
LOAN = "Кредит банка"


async def test_fixed_assets_above_the_loan():
    found, _ = await roles([*block("S", 2, ASSETS, [900] * 4), *block("S", 10, LOAN)])
    assert found["DEBT_EOP"] == ("S", 12)
    assert found["DEBT_BOP"] == ("S", 10)


async def test_loan_above_the_fixed_assets():
    found, _ = await roles([*block("S", 2, LOAN), *block("S", 10, ASSETS, [900] * 4)])
    assert found["DEBT_EOP"] == ("S", 4)


async def test_untitled_block_is_confirmed_by_formulas():
    rows = [
        *block("S", 2, None, [900] * 4),
        *block("S", 10, None),
        ("S", 20, None, "Итого активы", [875] * 4),
        ("S", 21, None, "Итого обязательства", [75, 50, 25, 0]),
    ]
    links = [(f"S!{x}20", f"{x}4") for x in COLS] + [(f"S!{x}21", f"{x}12") for x in COLS]
    found, _ = await roles(rows, movement("S", 2) + movement("S", 10) + links)
    assert found["DEBT_EOP"] == ("S", 12)


async def test_only_fixed_assets_leaves_the_role_empty_with_a_reason():
    found, item = await roles(block("S", 2, ASSETS, [900] * 4))
    assert "DEBT_EOP" not in found
    assert "не о долге" in item["detail"] and ASSETS in item["detail"]


async def test_proven_total_replaces_the_rejected_row():
    total = ("T", 2, None, "Все займы и кредиты на конец периода", [150, 100, 50, 0])
    rows = [
        *block("S", 100, ASSETS, [900] * 4),
        *block("S", 10, "Кредит А", repay="Погашение кредита"),
        *block("S", 20, "Кредит Б", repay="Погашение кредита"),
        total,
    ]
    found, _ = await roles(rows, movement("S", 10) + movement("S", 20))
    assert found["DEBT_EOP"] == ("T", 2)


async def test_included_addition_does_not_name_the_row():
    addition = "CFADS (включая остаток денежных средств на начало периода)"
    rows = [
        ("S", 2, "Расчет CFADS", addition, [50] * 4),
        ("S", 3, "Расчет CFADS", "Денежные средства на начало периода", [10] * 4),
    ]
    assert (await all_roles(rows))["CASH_BOP"] == ("S", 3)
    assert "CASH_BOP" not in await all_roles(rows[:1])


async def test_single_amount_in_a_sources_table_is_not_a_series():
    title = "Затраты / источники финансирования"
    one = ("S", 2, title, "Оборотный капитал", [71, None, None, None])
    assert "NWC" not in await all_roles([one])
    series = ("S", 2, title, "Оборотный капитал", [71, 72, 73, 74])
    assert (await all_roles([series]))["NWC"] == ("S", 2)


async def check(rows, formulas=(), code="I01", cells=None, label_col=None):
    class Traced(Parser):
        async def get_context(self, job):
            context = await super().get_context(job)
            for block in context["blocks"]:
                block["label_col"] = label_col
            return context

        async def trace(self, job, address, **kwargs):
            sheet, cell = address.split("!")
            if cell not in (cells or {}):
                return {"nodes": []}
            node = dict(node_type="input", sheet=sheet, addr=cell, formula=None)
            return {"nodes": [{**node, "cached_value": cells[cell]}]}

    audit._cache.clear()
    result = await audit.check(
        parser=Traced(rows, formulas),
        llm=None,
        job_id="j",
        codes=[code],
        analysis_date=datetime.date(2026, 1, 1),
    )
    return result["checks"][0]


def line(number, label, values, sheet="S"):
    return (sheet, number, None, label, values)


def sums(row, template):
    return [(f"S!{x}{row}", template.format(x)) for x in COLS]


def balance(right):
    rows = [
        ("Баланс", number, title, label, values)
        for number, title, label, values in (
            (2, "Активы", "Касса и счета", [10, 20, 30, 40]),
            (3, "Активы", "Итого активы", [100, 110, 120, 130]),
            (4, "Капитал и долги", "Кредит банка", [60, 60, 60, 60]),
            (5, "Капитал и долги", "Накопленная прибыль", [40, 50, 60, 70]),
            (6, "Капитал и долги", "Итого капитал и долги", right),
        )
    ]
    return rows, [(f"Баланс!{x}6", f"{x}4+{x}5") for x in COLS]


async def test_one_total_of_the_right_side_is_compared_once():
    item = await check(*balance([100, 110, 120, 130]))
    assert item["status"] not in (c.BROKEN, c.NO_DATA)
    item = await check(*balance([100, 110, 125, 130]))
    assert item["status"] == c.BROKEN
    assert abs(item["series"]["gap"]["2022"]["value"]) == 5


def test_same_row_or_its_part_cannot_be_two_terms():
    total = dict(sheet="S", row=4, vals={}, cells={}, primary="Итого")
    for code, roles in (
        ("I01", ("ASSETS", "LIABILITIES", "EQUITY")),
        ("I05", ("GROSS_PROFIT", "REVENUE", "COGS")),
        ("I09", ("DEBT_EOP", "DEBT_DRAW", "DEBT_REPAY")),
        ("I15", ("DSCR", "CFADS", "DEBT_SERVICE")),
    ):
        records = {role: dict(total, row=9) for role in roles[:1]}
        records.update({role: total for role in roles[1:]})
        if code == "I01":
            records = dict.fromkeys(roles[:2], total)
        assert "две роли" in c.doubled(None, code, records)


def periods_in_money_row(values, formula="{0}3+{0}4", cells=None):
    rows = [
        line(2, "Всего налоги", [18, 22, 32, 42]),
        line(4, "Налог на имущество", [10, 11, 12, 13]),
        line(6, "Эффект проекта", [1, 2, 3, 4]),
    ]
    formulas = sums(2, formula) + sums(6, "{0}2*2")
    if values:
        rows.append(line(3, "Сбор за пользование", values))
    return rows, formulas


async def test_years_instead_of_amounts():
    years = [int(y) for y in YEARS]
    rows, formulas = periods_in_money_row(years)
    item = await check(rows, formulas, "I18")
    assert item["status"] == c.SIGNAL
    assert "стр. 3" in item["detail"] and "стр. 2" in item["detail"]


async def test_years_in_a_row_the_parser_took_for_a_header():
    rows, formulas = periods_in_money_row(None)
    cells = {f"{x}3": int(y) for x, y in zip(COLS, YEARS, strict=True)}
    cells["A3"] = "Сбор за пользование"
    item = await check(rows, formulas, "I18", cells=cells, label_col=1)
    assert item["status"] == c.SIGNAL
    assert "Сбор за пользование" in item["detail"]


async def test_period_counters_are_not_amounts():
    for values, formulas in (
        ([int(y) for y in YEARS], sums(6, "(1+0.1)^({0}3-2019)")),
        ([1, 2, 3, 4], sums(6, "{0}3-1")),
        ([2, 2, 2, 2], sums(2, "{0}3+{0}4")),
        ([2020, 2021, 900, 950], sums(2, "{0}3+{0}4")),
    ):
        rows = [line(3, "Год", values), line(2, "Итого", [1, 1, 1, 1]), line(6, "f", [1] * 4)]
        item = await check(rows, formulas, "I18")
        assert "вместо сумм" not in item["detail"], values


def bridge(ebit):
    rows = [
        line(2, "EBITDA", [50, 60, 70, 80]),
        line(3, "Гранты на деятельность", [4, 4, 4, 4]),
        line(4, "Прибыль после грантов", [54, 64, 74, 84]),
        line(5, "Амортизация", [-10, -10, -10, -10]),
        line(6, "EBIT", ebit),
    ]
    return rows, sums(4, "{0}2+{0}3") + sums(6, "{0}4+{0}5")


async def test_gap_explained_by_a_row_of_the_formula_is_not_a_signal():
    item = await check(*bridge([44, 54, 64, 74]), code="I06")
    assert item["status"] == c.CALC
    assert "Гранты на деятельность" in item["detail"]
    item = await check(*bridge([44, 54, 99, 74]), code="I06")
    assert item["status"] in (c.BROKEN, c.SIGNAL, c.PARTIAL)


async def test_retained_earnings_movement_named_by_the_formula():
    rows = [
        line(2, "Чистая прибыль", [30, 40, 50, 60]),
        line(3, "Отдано хозяевам", [0, -10, -20, -30]),
        line(4, "Накопленная прибыль", [30, 60, 90, 120]),
    ]
    formulas = [("S!B4", "B2+B3")] + [
        (f"S!{x}4", f"{p}4+{x}2+{x}3") for p, x in zip(COLS, COLS[1:], strict=False)
    ]
    item = await check(rows, formulas, "I02")
    assert item["status"] == c.CALC
    assert "Отдано хозяевам" in item["detail"]


def schedule(sheet_row, interest, debt="Остаток долга"):
    start, repay = [1000, 750, 500, 250], [-250] * 4
    end = [a + b for a, b in zip(start, repay, strict=True)]
    n = sheet_row
    rows = [
        line(n, f"{debt} на начало периода", start),
        line(n + 1, "Погашение долга", repay),
        line(n + 2, f"{debt} на конец периода", end),
        line(n + 3, "Проценты к уплате", interest),
    ]
    return rows, [(f"S!{x}{n + 2}", f"{x}{n}+{x}{n + 1}") for x in COLS]


async def test_the_base_that_keeps_the_rate_constant_is_named():
    for interest, base in (
        ([120, 90, 60, 30], "на остаток на начало"),
        ([105, 75, 45, 15], "на средний остаток"),
    ):
        item = await check(*schedule(2, interest), code="I10")
        assert "12.00% " + base in item["detail"], item["detail"]
        assert item["status"] == c.OK
    # Первый период на остаток на конец, остальные на средний.
    item = await check(*schedule(2, [90, 75, 45, 15]), code="I10")
    assert "в 2020 - на остаток на конец" in item["detail"], item["detail"]


async def test_the_base_is_named_without_a_schedule_too():
    item = await check(*schedule(2, [105, 75, 45, 15], debt="Долг"), code="I10")
    assert "12.00% на средний остаток" in item["detail"], item["detail"]


def growth(number, values, typed=(), sheet="S", start=None):
    """Строка «предыдущий период * 1.1»; в typed - столбцы с числом вместо формулы."""
    formulas = [
        (f"{sheet}!{x}{number}", f"{p}{number}*1.1")
        for p, x in zip(COLS, COLS[1:], strict=False)
        if x not in typed
    ]
    return line(number, f"Показатель {number}", values, sheet), formulas


async def test_typed_number_inside_any_formula_row():
    row, formulas = growth(2, [100, 110, 200, 220], ("D",))
    formulas.append(("S!B2", "A2*1.1"))
    total = line(3, "Сбор", [200, 220, 400, 440])
    item = await check([row, total], formulas + sums(3, "{0}2*2"), "I18")
    assert item["status"] == c.SIGNAL
    assert "S!D2" in item["detail"] and "стоит 200" in item["detail"]
    assert "было бы 121" in item["detail"] and "стр. 3" in item["detail"]


async def test_typed_facts_before_the_plan_are_not_errors():
    # Первые столбцы числами: слева от них формулы нет, это факт.
    row, formulas = growth(2, [100, 90, 99, 108.9], ("B", "C"))
    item = await check([row], formulas, "I18")
    assert "S!C2" not in item["detail"]
    # Чисел больше, чем формул, - это ввод, а не расчёт.
    row, formulas = growth(2, [100, 130, 150, 165], ("B", "C"))
    item = await check([row], formulas, "I18")
    assert item["status"] != c.SIGNAL


def loan(label_start, label_draw, label_repay, label_end, total="Итого капитал и долги"):
    start, draw, repay = [0, 100, 150, 130], [100, 50, 0, 0], [0, 0, -20, -30]
    end = [a + b + d for a, b, d in zip(start, draw, repay, strict=True)]
    rows = [
        ("Займ", 2, None, label_start, start),
        ("Займ", 3, None, label_draw, draw),
        ("Займ", 4, None, label_repay, repay),
        ("Займ", 5, None, label_end, end),
        ("Займ", 6, None, "Начислено", [5, 12.5, 14, 11.5]),
        ("Баланс", 2, "Капитал и долги", "Перед банком", end),
        ("Баланс", 3, "Капитал и долги", total, end),
        ("Займ", 9, None, "Ставка", [0.1] * 4),
    ]
    formulas = [(f"Займ!{x}5", f"SUM({x}2:{x}4)") for x in COLS]
    formulas += [
        (f"Займ!{x}2", f"{p}5") for p, x in zip(COLS, COLS[1:], strict=False)
    ]
    formulas += [(f"Займ!{x}6", f"({x}2+{x}5)/2*$B$9") for x in COLS]
    formulas += [(f"Баланс!{x}2", f"Займ!{x}5") for x in COLS]
    formulas += [(f"Баланс!{x}3", f"SUM({x}2:{x}2)") for x in COLS]
    return rows, formulas


async def test_schedule_is_found_by_its_structure():
    from finance_context_agent.finance import evidence

    for labels in (
        ("Долг на начало года", "Получено от банка", "Возвращено банку", "Долг на конец года"),
        ("Было у банка", "Взяли", "Отдали", "Стало у банка"),
    ):
        await check(*loan(*labels), code="I09")
        found, _, _ = evidence.schedules(list(audit._cache.values())[-1])
        assert [end["row"] for (_, end), _, _ in found] == [5], labels


async def test_cash_and_equity_rollforwards_are_not_debt():
    from finance_context_agent.finance import evidence

    rows, formulas = loan("Было", "Пришло", "Ушло", "Стало", total="Итого активы")
    await check(rows, formulas, "I09")
    assert not evidence.schedules(list(audit._cache.values())[-1])[0]
    # Без процентов на остаток безымянный перенос долгом не считается.
    rows, formulas = loan("Было", "Пришло", "Ушло", "Стало")
    formulas = [f for f in formulas if not f[1].endswith("$B$9")]
    await check(rows, formulas, "I09")
    assert not evidence.schedules(list(audit._cache.values())[-1])[0]


async def test_typed_step_in_an_assumption_row_is_not_an_error():
    # Значение держится копией или шагом, автор задаёт новый уровень числом.
    for values, formulas in (
        ([0.1, 0.1, 0.3, 0.3], [("B2", "A2"), ("D2", "C2")]),
        ([0.12, 0.11, 0.08, 0.07], [("B2", "A2-1%"), ("D2", "C2-1%")]),
    ):
        rows = [line(2, "Уровень", values), line(3, "Сбор", values)]
        links = [(f"S!{cell}", text) for cell, text in formulas]
        links += [(f"S!{c}3", f"{c}2") for c in "ABCD"]
        out = await check(rows, links, "I18")
        assert out["status"] != c.SIGNAL, out["detail"]


async def test_annual_total_column_does_not_hide_the_schedule():
    from finance_context_agent.finance import evidence

    rows, formulas = loan("Было", "Взяли", "Отдали", "Стало")
    # Последний столбец - годовой итог: остаток в нём скопирован из квартала.
    formulas = [(a, "C5" if a == "Займ!E5" else f) for a, f in formulas]
    await check(rows, formulas, "I09")
    found, skipped, _ = evidence.schedules(list(audit._cache.values())[-1])
    assert [end["row"] for (_, end), _, _ in found] == [5], skipped


async def test_schedule_with_interest_off_the_balance_is_debt_without_a_balance_sheet():
    from finance_context_agent.finance import evidence

    # Ни баланса, ни слова о долге: остаток умножают на ставку, и это проценты.
    rows, formulas = loan("Было", "Взяли", "Отдали", "Стало")
    rows = [r for r in rows if r[0] != "Баланс"]
    rows.append(("Займ", 1, None, "Поток", [1, 2, 3, 4]))
    rows.append(("ОПУ", 2, None, "Процентные расходы", [5, 12.5, 14, 11.5]))
    formulas = [f for f in formulas if not f[0].startswith("Баланс")]
    formulas += [(f"ОПУ!{x}2", f"-Займ!{x}6") for x in COLS]
    await check(rows, formulas, "I09")
    found, skipped, _ = evidence.schedules(list(audit._cache.values())[-1])
    assert [end["row"] for (_, end), _, _ in found] == [5], skipped
    # Строки доказанного графика не отклоняются из-за заголовка блока.
    book = list(audit._cache.values())[-1]
    assert not any("не принята" in text for text in book.rejected.values()), book.rejected


QUARTERS = ["2024 Q1", "2024 Q2", "2024 Q3", "2024 Q4", "2024"]


async def quarterly(rows, formulas, code):
    audit._cache.clear()
    parser = Parser(rows, formulas, QUARTERS)
    out = await audit.check(parser=parser, llm=None, job_id="q", codes=[code])
    return out["checks"][0]


async def test_year_total_is_checked_against_its_quarters():
    flow = [10, 20, 30, 40]
    short = line(2, "Расходы", [*flow, 60])
    full = line(3, "Выручка", [*flow, 100])
    # Остаток и средняя за год - не сумма кварталов, и это не ошибка.
    stock = line(4, "Номера", [120, 120, 120, 120, 120])
    mean = line(5, "Загрузка", [0.5, 0.6, 0.7, 0.6, 0.6])
    formulas = [("S!F2", "SUM(B2:D2)"), ("S!F3", "SUM(B3:E3)")]
    formulas += [("S!F4", "E4"), ("S!F5", "AVERAGE(B5:E5)")]
    item = await quarterly([short, full, stock, mean], formulas, "I16")
    assert item["status"] == c.BROKEN
    assert "S!F2" in item["detail"]
    assert not any(x in item["detail"] for x in ("S!F3", "S!F4", "S!F5"))
    item = await quarterly([full, stock, mean], formulas[1:], "I16")
    assert item["status"] in (c.OK, c.CALC), item["detail"]


async def test_year_totals_do_not_enter_the_series():
    row = line(2, "Выручка", [10, 20, 30, 40, 100])
    await quarterly([row], [("S!F2", "SUM(B2:E2)")], "F01")
    book = list(audit._cache.values())[-1]
    (rec,) = [r for r in book.idx.values() if r["row"] == 2]
    assert list(rec["vals"]) == QUARTERS[:4]
    assert list(rec["totals"]) == ["2024"]


def periods_of(years, grain=("Q1", "Q2", "Q3", "Q4")):
    return [f"{y} {g}" if g else str(y) for y in years for g in grain]


async def audit_of(rows, formulas, periods, code):
    audit._cache.clear()
    parser = Parser(rows, formulas, periods)
    out = await audit.check(parser=parser, llm=None, job_id="p", codes=[code])
    book = list(audit._cache.values())[-1]
    return out["checks"][0], book


async def test_months_quarters_and_years_on_one_axis_are_three_series():
    # Итог слева от своих периодов: год, квартал, три месяца.
    periods = ["2024", "2024 Q1", "2024-01", "2024-02", "2024-03", "2024 Q2",
               "2024-04", "2024-05", "2024-06", "2024 Q3", "2024-07", "2024-08",
               "2024-09", "2024 Q4", "2024-10", "2024-11", "2024-12"]
    values = [120, 30, 10, 10, 10, 30, 10, 10, 10, 30, 10, 10, 10, 30, 10, 10, 10]
    quarters = "CGKO"
    formulas = [("S!B2", "C2+G2+K2+O2")]
    formulas += [(f"S!{q}2", f"SUM({chr(ord(q) + 1)}2:{chr(ord(q) + 3)}2)") for q in quarters]
    item, book = await audit_of([line(2, "Выручка", values)], formulas, periods, "I16")
    (rec,) = [r for r in book.idx.values() if r["row"] == 2]
    assert len(rec["vals"]) == 12 and len(rec["totals"]) == 5
    assert item["status"] in (c.OK, c.CALC), item["detail"]


async def test_total_that_skips_a_period_in_one_year_only_is_broken():
    periods = periods_of([2024, 2025], ("Q1", "Q2", "Q3", "Q4", ""))
    values = [10, 20, 30, 40, 100, 10, 20, 30, 40, 60]
    rows = [line(2, "Расходы", values), line(3, "Свод", values)]
    formulas = [("S!F2", "SUM(B2:E2)"), ("S!K2", "SUM(G2:I2)")]
    formulas += [(f"S!{x}3", f"{x}2") for x in "BCDEFGHIJK"]
    item, _ = await audit_of(rows, formulas, periods, "I16")
    assert item["status"] == c.BROKEN
    for text in ("S!K2", "2025 Q4", "40", "Свод"):
        assert text in item["detail"], item["detail"]


async def test_years_without_parts_are_not_neighbours_of_quarters():
    periods = periods_of([2024], ("Q1", "Q2", "Q3", "Q4")) + ["2025", "2026"]
    item, book = await audit_of([line(2, "Выручка", [10, 11, 12, 13, 50, 55])], [], periods, "F01")
    (rec,) = [r for r in book.idx.values() if r["row"] == 2]
    assert list(rec["vals"]) == periods[:4] and set(rec["apart"]) == {"2025", "2026"}
    # Годы после кварталов - продолжение горизонта: смотрятся отдельным отрезком,
    # скачка «квартал -> год» в темпах нет.
    assert "2025–2026" in item["detail"] and item["status"] != c.SIGNAL, item["detail"]
    # Год с тремя кварталами в начале горизонта - не ошибка.
    periods = periods_of([2024], ("Q2", "Q3", "Q4", ""))
    item, _ = await audit_of(
        [line(2, "Выручка", [1, 2, 3, 6])], [("S!E2", "SUM(B2:D2)")], periods, "I16"
    )
    assert item["status"] not in (c.BROKEN, c.SIGNAL), item["detail"]


YEAR_LATER = [*periods_of([2024], ("Q1", "Q2", "Q3", "Q4")), "2025", "2026"]
YEAR_BEFORE = ["2022", "2023", *periods_of([2024], ("Q1", "Q2", "Q3", "Q4"))]


@pytest.mark.parametrize(("periods", "paid", "retained", "status", "said"), [
    (YEAR_LATER, [0] * 6, [10, 20, 30, 40, 90, 140], c.NOT_APPLICABLE, "проверять нечего"),
    (YEAR_LATER, [0] * 5 + [40], [10, 20, 30, 40, 90, 100], c.OK, "2026"),
    (YEAR_LATER, [0] * 5 + [40], [10, 20, 30, 40, 90, 140], c.BROKEN, "не уменьшили остаток"),
    (YEAR_LATER, [0] * 5 + [40], [10, 20, 30, 40, 90, 120], c.PARTIAL, "Не проверено"),
    # В основном ряду выплаты сошлись, дальше их нет: это не пробел проверки.
    (YEAR_LATER, [0, 5, 0, 0, 0, 0], [10, 15, 25, 35, 85, 135], c.OK, "проверять нечего"),
    (YEAR_BEFORE, [0, 40, 0, 0, 0, 0], [50, 60, 70, 80, 90, 100], c.CALC, "сверять не с чем: 2023"),
])
async def test_dividends_outside_the_main_series_are_not_called_absent(
    periods, paid, retained, status, said
):
    profit = [10 if "Q" in p else 50 for p in periods]
    rows = [line(2, "Чистая прибыль", profit), line(3, "Выплата дивидендов", paid),
            line(4, "Нераспределенная прибыль", retained)]
    item, _ = await audit_of(rows, [], periods, "I12")
    assert item["status"] == status and said in item["detail"], item["detail"]
    assert ("Не проверено" in item["detail"]) == (status == c.PARTIAL)


@pytest.mark.parametrize(("periods", "hole", "formula", "value", "status"), [
    # Год до кварталов: формула без значения - неизвестно, а не ноль.
    (YEAR_BEFORE, 1, True, None, c.PARTIAL),
    (YEAR_BEFORE, 1, False, None, c.NOT_APPLICABLE),
    (YEAR_BEFORE, 1, True, 0, c.NOT_APPLICABLE),
    # Тот же пробел в продолжении горизонта.
    (YEAR_LATER, 4, True, None, c.PARTIAL),
])
async def test_a_dividend_formula_without_a_value_apart_from_the_series_is_not_zero(
    periods, hole, formula, value, status
):
    paid = [0] * 6
    paid[hole] = value
    rows = [line(2, "Чистая прибыль", [10] * 6), line(3, "Выплата дивидендов", paid),
            line(4, "Нераспределенная прибыль", [10, 20, 30, 40, 50, 60])]
    links = [(f"S!{'BCDEFG'[hole]}3", "A1*0")] if formula else []
    item, _ = await audit_of(rows, links, periods, "I12")
    assert item["status"] == status, item["detail"]
    if hole == 1 and status == c.PARTIAL:
        assert "известны не за все периоды" in item["detail"], item["detail"]


@pytest.mark.parametrize(("periods", "total", "status", "said"), [
    # Итог года, в котором ряд видит не все кварталы: остальное может лежать в них.
    (["2024", "2024 Q4", "2025 Q1", "2025 Q2"], 40, c.CALC, "сверять не с чем: 2024"),
    (["2024", "2024 Q4", "2025 Q1", "2025 Q2"], None, c.PARTIAL, "известны не за все периоды"),
    (["2024", "2024 Q4", "2025 Q1", "2025 Q2"], 0, c.NOT_APPLICABLE, "только нули"),
    # Все кварталы известны и нулевые: непрочитанный итог ничего не добавляет.
    (["2024", *YEAR_LATER[:4]], None, c.NOT_APPLICABLE, "только нули"),
])
async def test_a_year_total_with_missing_quarters_can_hide_dividends(periods, total, status, said):
    n = len(periods)
    rows = [line(2, "Чистая прибыль", [10] * n),
            line(3, "Выплата дивидендов", [total] + [0] * (n - 1)),
            line(4, "Нераспределенная прибыль", [10 * (i + 1) for i in range(n)])]
    item, _ = await audit_of(rows, [("S!B3", "A1*0")], periods, "I12")
    assert item["status"] == status and said in item["detail"], item["detail"]


async def test_an_unknown_dividend_beside_the_series_is_read_again():
    class Traced(Parser):
        async def trace(self, job, address, **kwargs):
            asked.append(address)
            return {"nodes": []}

    asked = []
    rows = [line(2, "Чистая прибыль", [10] * 6),
            line(3, "Выплата дивидендов", [0, None, 0, 0, 0, 0]),
            line(4, "Нераспределенная прибыль", [10, 20, 30, 40, 50, 60])]
    audit._cache.clear()
    parser = Traced(rows, [("S!C3", "A1*0")], YEAR_BEFORE)
    out = await audit.check(parser=parser, llm=None, job_id="p", codes=["I12"])
    assert "S!C3" in asked and "S!C3" in out["checks"][0]["unknown"]


async def test_english_statement_labels_are_recognised():
    rows = [
        line(2, "Operating cash flow", [1, 2, 3, 4]),
        line(3, "Cash, beginning", [5, 6, 8, 11]),
        line(4, "Cash, end", [6, 8, 11, 15]),
        line(5, "Income tax 25%", [-1, -1, -1, -1]),
    ]
    found = await all_roles(rows, [("S!B4", "B3+B2")])
    assert found["CFO"] == ("S", 2) and found["TAX"] == ("S", 5)
    assert found["CASH_BOP"] == ("S", 3) and found["CASH_EOP"] == ("S", 4)


def formulas_of(row, template, columns=COLS):
    """template: {c} - столбец, {p} - предыдущий."""
    return [
        (f"S!{x}{row}", template.format(c=x, p=COLS[i - 1] if i else "A"))
        for i, x in enumerate(COLS)
        if x in columns
    ]


async def test_row_already_inside_a_term_is_double_counting_not_an_explanation():
    ebitda, da, revenue = [50, 60, 70, 80], [5, 5, 5, 5], [30, 31, 32, 33]
    ebit = [a - b - x for a, b, x in zip(ebitda, da, revenue, strict=True)]
    rows = [line(2, "EBITDA", ebitda), line(3, "Амортизация", da)]
    rows += [line(5, "Выручка", revenue), line(4, "EBIT", ebit)]
    item = await check(rows, formulas_of(4, "{c}2-{c}3-{c}5"), "I06")
    assert item["status"] == c.BROKEN, item["detail"]
    assert "не ошибка" not in item["detail"].lower()
    # Статья, которой в слагаемых нет, - состав, о котором надо спросить.
    rows[2] = line(5, "Субсидии", revenue)
    rows[3] = line(4, "EBIT", [a - b + x for a, b, x in zip(ebitda, da, revenue, strict=True)])
    item = await check(rows, formulas_of(4, "{c}2-{c}3+{c}5"), "I06")
    assert item["status"] == c.CALC and item["explained"]
    assert "проверьте, что так задумано" in item["detail"]
    assert "не ошибка" not in item["detail"].lower()


async def test_revenue_added_to_retained_earnings_is_double_counting():
    ni, revenue = [10, 11, 12, 13], [100, 110, 120, 130]
    retained = [100]
    for i in range(1, 4):
        retained.append(retained[-1] + ni[i] + revenue[i])
    rows = [line(2, "Выручка", revenue), line(3, "Чистая прибыль", ni)]
    rows.append(line(4, "Нераспределенная прибыль", retained))
    item = await check(rows, formulas_of(4, "{p}4+{c}3+{c}2", COLS[1:]), "I02")
    assert item["status"] == c.BROKEN, item["detail"]
    assert "не ошибка" not in item["detail"].lower()


async def test_a_factor_or_min_does_not_count_as_inclusion():
    rows = [line(2, "Выручка", [100, 110, 120, 130])]
    rows.append(line(3, "Себестоимость", [60, 66, 72, 78]))
    rows.append(line(4, "Валовая прибыль", [999] * 4))
    item = await check(rows, formulas_of(3, "{c}2*0.6"), "I05")
    assert item["status"] == c.BROKEN, item["detail"]
    rows = [line(2, "Долг на начало периода", [1000, 900, 800, 700])]
    rows += [line(3, "Выборка долга", [0] * 4), line(4, "Погашение долга", [100] * 4)]
    rows.append(line(5, "Долг на конец периода", [5000, 800, 700, 600]))
    item = await check(rows, formulas_of(4, "MIN({c}2,100)"), "I09")
    assert item["status"] == c.BROKEN, item["detail"]


async def test_period_label_row_is_read_to_the_end():
    years = [str(y) for y in range(2018, 2026)]
    cols = "BCDEFGHI"
    cells = {f"{x}2": None if i < 3 else 2018 + i for i, x in enumerate(cols)}

    class Holes(Parser):
        async def get_context(self, job):
            context = await super().get_context(job)
            # Строку налога разбор не отдал: в контексте её нет.
            for block in context["blocks"]:
                block["rows"] = [r for r in block["rows"] if r["row"] != 2]
            return context

        async def trace(self, job, address, **kwargs):
            sheet, cell = address.split("!")
            if cell not in cells:
                return {"nodes": []}
            node = dict(node_type="input", sheet=sheet, addr=cell, formula=None)
            return {"nodes": [{**node, "cached_value": cells[cell]}]}

    rows = [line(2, "Налог", [0] * 8), line(3, "Сбор", [1] * 8), line(4, "Всего", [1] * 8)]
    formulas = [(f"S!{x}4", f"{x}2+{x}3") for x in cols]
    audit._cache.clear()
    out = await audit.check(
        parser=Holes(rows, formulas, years), llm=None, job_id="h", codes=["I18"]
    )
    assert "S!E2" in out["checks"][0]["detail"], out["checks"][0]


async def test_interest_without_debt_is_named():
    rows = [line(2, "Долг на начало периода", [1000, 0, 0, 0])]
    rows.append(line(3, "Процентные расходы", [100] * 4))
    rows.append(line(4, "Ставка по кредиту, %", [10] * 4))
    item = await check(rows, (), "I10")
    assert item["status"] != c.OK and any("без долга" in x for x in item["gaps"]), item


async def test_error_text_in_an_accepted_row_is_a_gap():
    rows = [line(2, "DSCR", [1.5, "#REF!", "#DIV/0!", 1.6])]
    for code in ("F07", "F14"):
        item = await check(rows, (), code)
        assert any("S!C2" in x and "S!D2" in x for x in item["gaps"]), item
        assert item["status"] not in (c.OK, c.CALC)


async def test_failed_check_is_named_and_logged_with_place(monkeypatch, caplog):
    def boom(*args, **kwargs):
        raise KeyError("секретные данные книги")

    monkeypatch.setattr(c, "integrity_controls", boom)
    with caplog.at_level("WARNING"):
        item = await check([line(2, "Выручка", [1, 2, 3, 4])], (), "I05")
    assert item["reason"] == "check_failed" and item["failed"]
    assert "boom" in caplog.text and "секретные" not in caplog.text


async def test_reason_for_a_replaced_row_is_said_when_the_role_is_taken():
    rows = [
        ("S", 2, "Основные средства", "Остаток на начало периода", [1, 2, 3, 4]),
        ("S", 8, "Кредит банка", "Долг на начало периода", [5, 6, 7, 8]),
        ("S", 9, "Кредит банка", "Долг на конец периода", [6, 7, 8, 9]),
    ]
    item = await check(rows, (), "I09")
    assert "Основные средства" in item["detail"] or "не принята" not in item["detail"]


async def test_same_label_row_without_stored_values_is_reported():
    rows = [line(2, "Остаток денежных средств на конец периода", [5, 6, 7, 8])]
    rows.append(line(3, "Остаток денежных средств на конец периода", [None] * 4))
    item = await check(rows, formulas_of(3, "{c}9-1000"), "F08")
    assert "S!B3" in item["unknown"] and item["status"] not in (c.OK, c.CALC), item


async def test_absolute_references_do_not_break_the_row_shape():
    formulas = [(f"S!{x}2", f"{p}2*(1+$B$9)") for p, x in zip(COLS, COLS[1:], strict=False)]
    formulas = [f for f in formulas if f[0] != "S!D2"]
    rows = [line(2, "Уровень", [100, 130, 121, 133]), line(3, "Сбор", [100, 130, 121, 133])]
    rows.append(line(9, "Ставка", [0.1] * 4))
    links = list(dict(formulas).items()) + formulas_of(3, "{c}2*1")
    item = await check(rows, links, "I18")
    assert item["status"] == c.SIGNAL and "S!D2" in item["detail"], item["detail"]


async def test_single_sign_flip_in_a_typed_row():
    years = [str(y) for y in range(2018, 2026)]

    async def signs(values):
        rows = [line(2, "Вложения", values), line(3, "Итог", values)]
        formulas = [(f"S!{x}3", f"{x}2*1") for x in "BCDEFGHI"]
        item, _ = await audit_of(rows, formulas, years, "I18")
        return item

    item = await signs([-140, -1.5, -1.5, 1.5, -1.5, -1.5, -1.5, -1.5])
    assert item["status"] == c.SIGNAL, item["detail"]
    for text in ("S!E2", "знак отличается от остальных", "на 3", "стр. 3"):
        assert text in item["detail"], item["detail"]
    for values in (
        # Модуль другой: оборотный капитал и курсовые разницы меняют знак законно.
        [-140, -1.5, -1.5, 7, -1.5, -1.5, -1.5, -1.5],
        # Обратных знаков два.
        [-1.5, 1.5, -1.5, 1.5, -1.5, -1.5, -1.5, -1.5],
        # Ненулевых меньше шести.
        [-1.5, -1.5, 1.5, -1.5, -1.5, 0, 0, 0],
    ):
        item = await signs(values)
        assert item["status"] != c.SIGNAL, (values, item["detail"])
