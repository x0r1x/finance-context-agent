"""Проверки про весь долг берут строку, которая по формулам складывает все кредиты, или молчат."""

import datetime
import json

import pytest

from finance_context_agent.finance import audit, company_debt

from .test_finance_blocks import COLS, Parser

WHOLE = ["F06", "F07", "F09"]
DONE = ("РАССЧИТАНО", "ЕСТЬ СИГНАЛ")


def loan(name, first, repay, sheet="Долг"):
    """Кредит: начало, погашение, конец, проценты 10% на начало."""
    opening = [repay * (5 - i) for i in range(4)]
    title = f"Кредит {name}"
    rows = [
        (sheet, first, title, "Остаток кредита на начало", opening),
        (sheet, first + 1, title, "Погашение кредита", [repay] * 4),
        (sheet, first + 2, title, "Остаток кредита на конец", [v - repay for v in opening]),
        (sheet, first + 3, title, "Проценты по кредиту", [v / 10 for v in opening]),
    ]
    formulas = [(f"{sheet}!{x}{first + 2}", f"{x}{first}-{x}{first + 1}") for x in COLS]
    formulas += [(f"{sheet}!{x}{first + 3}", f"{x}{first}*0.1") for x in COLS]
    formulas += [
        (f"{sheet}!{x}{first}", f"{p}{first + 2}") for p, x in zip(COLS, COLS[1:], strict=False)
    ]
    return rows, formulas


def book(*parts):
    return [r for rows, _ in parts for r in rows], [f for _, formulas in parts for f in formulas]


def total(sheet, number, label, refs, rows, columns=None):
    """Строка-сумма строк rows; columns - формулы по столбцам, если состав различается."""
    by = {(r[0], r[1]): r[4] for r in rows}
    values = [sum(by[ref][i] for ref in refs) for i in range(4)]
    formulas = [
        (f"{sheet}!{x}{number}", "+".join(f"{s}!{x}{n}" for s, n in (columns or {}).get(x, refs)))
        for x in COLS
    ]
    return [(sheet, number, None, label, values)], formulas


EBITDA = ([("ОПУ", 2, None, "EBITDA", [100] * 4)], [])


class Titled(Parser):
    """Заголовки блоков - отдельными строками, как у парсера: одинаковые подписи
    кредитов получают раздел, и видна замена «тем же кредитом, что и остаток»."""

    async def get_context(self, job):
        context = await super().get_context(job)
        for block in context["blocks"]:
            first = {}
            for r in block["rows"]:
                for title in r["label_path"]:
                    first.setdefault(title, r["row"])
            block["rows"] += [
                dict(sheet=block["sheet"], row=n - 1, label=title, kind="abstract", series=[])
                for title, n in first.items()
            ]
        return context


async def run(lines, links, codes=WHOLE, llm=None, **kwargs):  # kwargs - аргументы audit.check
    audit._cache.clear()
    result = await audit.check(
        parser=Titled(lines, links),
        llm=llm,
        job_id="j",
        codes=codes,
        analysis_date=datetime.date(2026, 1, 1),
        **kwargs,
    )
    return {c["code"]: c for c in result["checks"]}


def row(item, role):
    found = item["rows"].get(role)
    return found and found["key"].split("!")[0] + "!" + str(found["row_key"].split("|")[1])


def three_loans(*more, interest=True, repayment=False, balance=False):
    loans = [loan("Альфа", 10, 10), loan("Бета", 20, 20), loan("Гамма", 30, 5)]
    rows, formulas = book(*loans, EBITDA, *more)
    for wanted, number, label, offset in (
        (interest, 3, "Процентные расходы", 3),
        (repayment, 4, "Погашение долга всего", 1),
        (balance, 5, "Долг всего на конец", 2),
    ):
        if wanted:
            refs = [("Долг", n + offset) for n in (10, 20, 30)]
            r, f = total("ОПУ", number, label, refs, rows)
            rows, formulas = rows + r, formulas + f
    return rows, formulas


async def test_interest_of_one_loan_does_not_replace_the_total():
    items = await run(*three_loans())
    assert row(items["F07"], "INTEREST") == "ОПУ!3"
    # 100 / (5 + 10 + 2.5)
    assert "минимум 5.71" in items["F07"]["detail"]


async def test_no_total_row_gives_no_number():
    items = await run(*three_loans(interest=False))
    for code, role in (("F06", "DEBT_EOP"), ("F07", "INTEREST"), ("F09", "DEBT_REPAY")):
        item = items[code]
        assert item["status"] == "НЕ ПРОВЕРЕНО - ЧАСТИЧНЫЕ ДАННЫЕ", code
        assert role not in item["rows"]
        assert "весь долг не доказан" in item["detail"] and "нет" in item["detail"]
        assert "горизонта" not in item["detail"] and "минимум" not in item["detail"]
        assert not any(c.startswith("Долг!") for p in item["series"].values() for c in _cells(p))
    assert "Альфа" in items["F06"]["detail"]


def _cells(points):
    return [cell for point in points.values() for cell in point["cells"]]


async def test_loan_equal_to_two_others_is_not_their_total():
    loans = [loan("Альфа", 10, 10), loan("Бета", 20, 20), loan("Гамма", 30, 30)]
    rows, formulas = book(*loans, EBITDA)
    items = await run(rows, formulas)
    assert all("DEBT" not in r and r != "INTEREST" for i in items.values() for r in i["rows"])


async def test_two_equal_loans():
    items = await run(*book(loan("Альфа", 10, 10), loan("Бета", 20, 10), EBITDA))
    assert items["F06"]["status"] not in DONE
    assert items["F09"]["status"] not in DONE


async def test_total_that_always_forgets_a_loan():
    rows, formulas = book(loan("Альфа", 10, 10), loan("Бета", 20, 20), loan("Гамма", 30, 5))
    r, f = total("ОПУ", 5, "Долг всего на конец", [("Долг", 12), ("Долг", 22)], rows)
    items = await run(rows + r, formulas + f, ["F06"])
    assert items["F06"]["status"] not in DONE
    assert "DEBT_EOP" not in items["F06"]["rows"]


async def test_total_that_forgets_a_loan_in_one_column():
    rows, formulas = book(loan("Альфа", 10, 10), loan("Бета", 20, 20))
    refs = [("Долг", 12), ("Долг", 22)]
    r, f = total("ОПУ", 5, "Долг всего на конец", refs, rows, {"D": refs[:1]})
    r[0][4][2] = rows[2][4][2]
    items = await run(rows + r, formulas + f, ["F06"])
    assert "DEBT_EOP" not in items["F06"]["rows"]
    assert "меньше" in items["F06"]["detail"]


async def test_total_through_subtotals_and_a_copy_on_another_sheet():
    rows, formulas = three_loans(interest=False)
    for sheet, number, label, refs in (
        ("Долг", 40, "Долг банков на конец", [("Долг", 12), ("Долг", 22)]),
        ("Долг", 41, "Долг всего на конец", [("Долг", 40), ("Долг", 32)]),
        ("Свод", 5, "Долг на конец", [("Долг", 41)]),
    ):
        r, f = total(sheet, number, label, refs, rows)
        rows, formulas = rows + r, formulas + f
    items = await run(rows, formulas, ["F06"])
    assert items["F06"]["status"] in DONE
    assert row(items["F06"], "DEBT_EOP") in ("Долг!41", "Свод!5")


async def test_copy_with_a_minus_is_the_same_money():
    rows, formulas = book(loan("Альфа", 10, 10), EBITDA)
    rows.append(("ДДС", 7, None, "Проценты по кредиту, отток", [-5, -4, -3, -2]))
    formulas += [(f"ДДС!{x}7", f"-Долг!{x}13") for x in COLS]
    items = await run(rows, formulas, ["F07"])
    assert "INTEREST" in items["F07"]["rows"]
    assert items["F07"]["status"] in DONE


async def test_one_loan_and_a_zero_row():
    rows, formulas = book(loan("Альфа", 10, 10), EBITDA)
    rows.append(("Долг", 20, None, "Остаток кредита Бета на конец", [0, 0, 0, 0]))
    items = await run(rows, formulas)
    assert all(items[code]["status"] in DONE for code in WHOLE)


async def test_row_named_by_a_person_is_kept():
    rows, formulas = three_loans()
    items = await run(rows, formulas, ["F07"], rows={"INTEREST": "Долг|23|a"})
    assert row(items["F07"], "INTEREST") == "Долг!23"


async def test_loan_check_stays_on_one_loan():
    items = await run(*three_loans(), ["I10"])
    used = items["I10"]["rows"]
    assert used["INTEREST"]["row_key"].startswith("Долг|")


class Picks:
    """Модель, выбирающая первую строку каждой спорной роли."""

    async def complete(self, messages):
        return {"content": json.dumps(dict.fromkeys(json.loads(messages[-1]["content"]), 1))}


async def test_a_row_chosen_by_the_model_is_not_the_whole_debt():
    items = await run(*three_loans(interest=False), llm=Picks())
    assert all("минимум" not in i["detail"] for i in items.values())
    used = {role for item in items.values() for role in item["rows"]}
    assert not {"DEBT_EOP", "INTEREST", "DEBT_REPAY"} & used


async def test_one_period_is_proven_on_its_own_values():
    items = await run(*three_loans(), period="2021")
    assert row(items["F07"], "INTEREST") == "ОПУ!3"


async def test_cash_stays_when_debt_is_not_proven():
    rows, formulas = three_loans(interest=False)
    rows.append(("ОПУ", 9, None, "Остаток денежных средств на конец", [50, -5, 40, 30]))
    items = await run(rows, formulas, ["F14", "F12"])
    assert items["F14"]["status"] == "ЕСТЬ СИГНАЛ"
    assert "денежных средств" in items["F14"]["detail"]
    assert "весь долг не доказан" in items["F14"]["detail"]
    assert "долг:" not in items["F12"]["detail"]


def paper(rate_sheet=True):
    """Остаток без слова о долге; ставка - на листе предпосылок."""
    title = "Старший транш А-1"
    rows = [
        ("Модель", 10, title, "Остаток на начало", [500, 400, 300, 200]),
        ("Модель", 11, title, "Выкуп за период", [100] * 4),
        ("Модель", 12, title, "Остаток на конец", [400, 300, 200, 100]),
        ("Модель", 13, title, "Начислено на остаток", [50, 40, 30, 20]),
        ("Вводные", 2, None, "Ставка транша", [0.1] * 4),
    ]
    formulas = [(f"Модель!{x}12", f"{x}10-{x}11") for x in COLS]
    formulas += [(f"Модель!{x}13", f"{x}10*Вводные!$B$2") for x in COLS]
    formulas += [(f"Модель!{x}10", f"{p}12") for p, x in zip(COLS, COLS[1:], strict=False)]
    return rows, formulas


async def debt_rows(rows, formulas):
    await run(rows, formulas, ["F06"])
    found = list(audit._cache.values())[-1].pool.get("DEBT_EOP") or []
    return {(m.rec["sheet"], m.rec["row"]) for m in found}


def with_interest(formula, values):
    rows, formulas = book(loan("Альфа", 20, 10, "Модель"), paper())
    rows.append(("ОПУ", 3, None, "Процентные расходы", values))
    formulas += [(f"ОПУ!{x}3", formula.format(x=x)) for x in COLS]
    return rows, formulas


async def test_balance_whose_accrual_is_in_interest_is_debt():
    rows = with_interest("Модель!{x}23+Модель!{x}13", [55, 44, 33, 22])
    assert ("Модель", 12) in await debt_rows(*rows)


async def test_balance_whose_accrual_is_taken_off_interest_is_not_debt():
    """Депозит и выданный заём приносят доход: он вычитается из процентов."""
    rows = with_interest("Модель!{x}23-Модель!{x}13", [-45, -36, -27, -18])
    assert ("Модель", 12) not in await debt_rows(*rows)


def typed(label, lines, offset, number):
    """Итог, вписанный числом: сумма строк offset кредитов, начинающихся в строках 10 и 20."""
    by = {(r[0], r[1]): r[4] for r in lines}
    values = [sum(by["Долг", n + offset][i] for n in (10, 20)) for i in range(4)]
    return ("ОПУ", number, None, label, values)


def two_loans(*offsets, repay=20):
    rows, formulas = book(loan("Альфа", 10, 10), loan("Бета", 20, repay), EBITDA)
    labels = {1: "Погашение долга всего", 2: "Долг всего на конец", 3: "Процентные расходы"}
    for offset in offsets:
        rows.append(typed(labels[offset], rows, offset, 2 + offset))
    return rows, formulas


async def test_typed_total_equal_to_the_schedules_gives_the_number():
    items = await run(*two_loans(1, 2, 3))
    for code, role, wanted in (
        ("F06", "DEBT_EOP", "ОПУ!4"),
        ("F07", "INTEREST", "ОПУ!5"),
        ("F09", "DEBT_REPAY", "ОПУ!3"),
    ):
        assert items[code]["status"] in DONE, items[code]["detail"]
        assert row(items[code], role) == wanted
        assert "равна сумме графиков (2)" in items[code]["detail"]


async def test_a_negative_balance_is_added_with_its_sign():
    item = (await run(*two_loans(2, repay=-5), ["F06"]))["F06"]
    assert item["status"] in DONE, item["detail"]
    assert row(item, "DEBT_EOP") == "ОПУ!4"


async def test_a_row_beside_a_proven_total_keeps_the_number():
    rows, formulas = two_loans(2)
    rows.append(("Долг", 40, None, "Невыбранный остаток кредитной линии на конец года", [500] * 4))
    item = (await run(rows, formulas, ["F06"]))["F06"]
    assert item["status"] == "НЕ ПРОВЕРЕНО - ЧАСТИЧНЫЕ ДАННЫЕ"
    assert row(item, "DEBT_EOP") == "ОПУ!4" and "горизонта" in item["detail"]
    assert "не входят" in item["detail"] and "Невыбранный" in item["detail"]


async def test_cash_flow_equal_to_the_repayment_is_not_the_total():
    rows, formulas = two_loans()
    rows.append(typed("Денежный поток на погашение долга", rows, 1, 3))
    item = (await run(rows, formulas, ["F09"]))["F09"]
    assert "DEBT_REPAY" not in item["rows"], item["detail"]


async def test_mandatory_amortization_is_a_repayment_by_its_sign():
    """Погашение узнаётся по минусу в формуле остатка, а не по слову."""
    rows, formulas = two_loans()
    rows = [(*r[:3], "Амортизация тела кредита", r[4]) if r[1] == 21 else r for r in rows]
    rows.append(typed("Погашение долга всего", rows, 1, 3))
    item = (await run(rows, formulas, ["F09"]))["F09"]
    assert row(item, "DEBT_REPAY") == "ОПУ!3", item["detail"]


async def test_a_schedule_outside_the_candidates_is_not_forgotten():
    rows, formulas = book(paper(), loan("Альфа", 20, 10, "Модель"), EBITDA)
    rows = [(*r[:3], "Долг по выпуску на конец", r[4]) if r[1] == 12 else r for r in rows]
    rows.append(("ОПУ", 3, None, "Процентные расходы", [5, 4, 3, 2]))
    formulas += [(f"ОПУ!{x}3", f"Модель!{x}23") for x in COLS]
    item = (await run(rows, formulas, ["F07"]))["F07"]
    assert "INTEREST" not in item["rows"], item["detail"]


async def test_coverage_ratio_of_the_book_does_not_vouch_for_the_balance():
    rows, formulas = three_loans(interest=False)
    rows.append(("ОПУ", 9, None, "DSCR", [2, 2, 2, 2]))
    item = (await run(rows, formulas, ["F14"]))["F14"]
    assert "DEBT_EOP" not in item["rows"]
    assert "долг / EBITDA" not in item["detail"]


async def test_typed_total_is_proven_for_one_requested_period():
    items = await run(*two_loans(3), ["F07"], period="2021")
    assert row(items["F07"], "INTEREST") == "ОПУ!5"


async def test_cumulative_total_is_compared_by_periods():
    rows, formulas = two_loans()
    interest = typed("Проценты к уплате накопленным итогом", rows, 3, 3)
    running = [sum(interest[4][: i + 1]) for i in range(4)]
    rows.append((*interest[:4], running))
    audit._cache.clear()
    result = await audit.check(
        parser=Titled(rows, formulas, [f"2020 Q{i}" for i in range(1, 5)]),
        llm=None,
        job_id="q",
        codes=["F07"],
        analysis_date=datetime.date(2026, 1, 1),
    )
    assert row(result["checks"][0], "INTEREST") == "ОПУ!3", result["checks"][0]["detail"]


async def test_reading_more_cells_keeps_the_links_between_rows():
    """Дочитанная ячейка перестраивает книгу: связи и копии живут в одном кэше."""
    rows, formulas = with_interest("Модель!{x}23+Модель!{x}13", [55, 44, 33, 22])

    class Traced(Titled):
        async def trace(self, job, address, **kwargs):
            node = dict(node_type="input", sheet="Модель", addr="B21", cached_value=11)
            return {"nodes": [node]}

    await run(rows, formulas, ["F07"])
    cached = list(audit._cache.values())[-1]
    assert await cached.complete(Traced(rows, formulas), "j", ["Модель!B21"], audit._accept)


@pytest.mark.parametrize(
    "period, values", [(None, [0] * 4), (None, [None] * 4), ("2023", [2, 2, 2, None])]
)
async def test_coverage_ratio_without_shown_points_does_not_skip_the_proof(period, values):
    rows, formulas = three_loans(interest=False)
    rows.append(("ОПУ", 9, None, "DSCR", values))
    item = (await run(rows, formulas, ["F07"], period=period))["F07"]
    assert "INTEREST" not in item["rows"], item["detail"]
    assert "весь долг не доказан" in item["detail"]


def relabeled(rows, formulas, number, label):
    """Строка с другой подписью и без формулы: по ней роль не узнать."""
    rows = [(*r[:3], label, r[4]) if r[1] == number else r for r in rows]
    return rows, [f for f in formulas if not f[0].endswith(str(number))]


async def test_a_loan_without_an_interest_line_is_named():
    loans = [loan("Альфа", 10, 10), loan("Бета", 20, 20), loan("Гамма", 30, 5)]
    rows, formulas = relabeled(*book(*loans, EBITDA), 33, "Плата банку за пользование")
    r, f = total("ОПУ", 3, "Процентные расходы", [("Долг", 13), ("Долг", 23)], rows)
    item = (await run(rows + r, formulas + f, ["F07"]))["F07"]
    assert row(item, "INTEREST") == "ОПУ!3"
    assert item["status"] == "НЕ ПРОВЕРЕНО - ЧАСТИЧНЫЕ ДАННЫЕ"
    assert "Гамма" in item["detail"] and "неясно" in item["detail"]


async def test_one_schedule_does_not_prove_a_total_beside_an_unexplained_loan():
    rows, formulas = book(loan("Альфа", 10, 10), loan("Бета", 20, 20), EBITDA)
    rows, formulas = relabeled(rows, formulas, 23, "Плата банку за пользование")
    r, f = total("ОПУ", 3, "Процентные расходы", [("Долг", 13)], rows)
    item = (await run(rows + r, formulas + f, ["F07"]))["F07"]
    assert "INTEREST" not in item["rows"], item["detail"]
    assert "один кредит" in item["detail"] and "Бета" in item["detail"]


async def test_a_loan_that_is_never_repaid_is_not_a_missing_repayment():
    rows, formulas = book(loan("Альфа", 10, 10), loan("Бета", 20, 20), EBITDA)
    title = "Кредит Гамма"
    rows += [
        ("Долг", 30, title, "Остаток кредита на начало", [50, 60, 70, 80]),
        ("Долг", 31, title, "Выборка кредита", [10] * 4),
        ("Долг", 32, title, "Остаток кредита на конец", [60, 70, 80, 90]),
    ]
    formulas += [(f"Долг!{x}32", f"{x}30+{x}31") for x in COLS]
    formulas += [(f"Долг!{x}30", f"{p}32") for p, x in zip(COLS, COLS[1:], strict=False)]
    r, f = total("ОПУ", 4, "Погашение долга всего", [("Долг", 11), ("Долг", 21)], rows)
    item = (await run(rows + r, formulas + f, ["F09"]))["F09"]
    assert item["status"] in DONE, item["detail"]


def with_a_flow(flow, label="Возврат тела"):
    """Третий кредит: движение входит в остаток с плюсом, знак несут сами числа."""
    rows, formulas = book(loan("Альфа", 10, 10), loan("Бета", 20, 20), EBITDA)
    title, opening = "Кредит Гамма", [80]
    for v in flow:
        opening.append(opening[-1] + v)
    rows += [
        ("Долг", 30, title, "Остаток кредита на начало", opening[:4]),
        ("Долг", 31, title, label, flow),
        ("Долг", 32, title, "Остаток кредита на конец", opening[1:]),
    ]
    formulas += [(f"Долг!{x}32", f"{x}30+{x}31") for x in COLS]
    formulas += [(f"Долг!{x}30", f"{p}32") for p, x in zip(COLS, COLS[1:], strict=False)]
    return rows, formulas


@pytest.mark.parametrize(("typed_in", "known"), [(40, True), (30, False)])
async def test_repayments_written_with_different_signs_are_added(typed_in, known):
    """У одного кредита погашение записано плюсом и вычитается, у другого - минусом."""
    rows, formulas = with_a_flow([-10] * 4, "Погашение кредита")
    rows.append(("ОПУ", 4, None, "Погашение долга всего", [typed_in] * 4))
    item = (await run(rows, formulas, ["F09"]))["F09"]
    assert (item["status"] in DONE) == known, item["detail"]
    assert ("DEBT_REPAY" in item["rows"]) == known


@pytest.mark.parametrize("label", ["Возврат тела", "Курсовая разница"])
async def test_a_row_that_reduces_the_balance_is_not_yet_a_repayment(label):
    """По числам возврат тела и курсовая разница одинаковы: итог с такой строкой не доказан."""
    rows, formulas = with_a_flow([-10] * 4, label)
    rows.append(("ОПУ", 4, None, "Погашение долга всего", [40] * 4))
    item = (await run(rows, formulas, ["F09"]))["F09"]
    assert item["status"] not in DONE and "DEBT_REPAY" not in item["rows"], item["detail"]


@pytest.mark.parametrize("flow", [[-10] * 4, [-10, 5, -10, -10]])
async def test_a_balance_reduced_by_an_unrecognised_row_is_named(flow):
    rows, formulas = with_a_flow(flow)
    r, f = total("ОПУ", 4, "Погашение долга всего", [("Долг", 11), ("Долг", 21)], rows)
    item = (await run(rows + r, formulas + f, ["F09"]))["F09"]
    assert "Гамма" in item["detail"] and "неясно" in item["detail"], item["detail"]


@pytest.mark.parametrize("kind", ["mirror", "negative"])
async def test_income_added_to_interest_with_a_plus_is_not_debt(kind):
    """Депозит: доход пришёл копией «=-X» или начисление само отрицательное."""
    rows, formulas = book(loan("Альфа", 20, 10, "Модель"), paper())
    if kind == "mirror":
        rows.append(("ОПУ", 7, None, "Доход по размещению", [-50, -40, -30, -20]))
        formulas += [(f"ОПУ!{x}7", f"-Модель!{x}13") for x in COLS]
        income = "ОПУ!{x}7"
    else:
        rows = [(*r[:4], [-v for v in r[4]]) if r[1] == 13 else r for r in rows]
        income = "Модель!{x}13"
    rows.append(("ОПУ", 3, None, "Процентные расходы", [-45, -36, -27, -18]))
    formulas += [(f"ОПУ!{x}3", f"Модель!{x}23+" + income.format(x=x)) for x in COLS]
    assert ("Модель", 12) not in await debt_rows(rows, formulas)


async def test_a_total_shorter_than_the_schedules_names_the_periods():
    rows, formulas = two_loans()
    short = typed("Долг всего на конец", rows, 2, 4)
    rows.append((*short[:4], [*short[4][:3], None]))
    item = (await run(rows, formulas, ["F06"]))["F06"]
    assert row(item, "DEBT_EOP") == "ОПУ!4"
    assert item["status"] == "НЕ ПРОВЕРЕНО - ЧАСТИЧНЫЕ ДАННЫЕ"
    assert "не заполнена" in item["detail"] and "2023" in item["detail"]


async def test_a_formula_total_with_a_hole_names_the_period():
    """Без графиков: пропуск итога виден по самим кредитам."""
    rows = [
        ("Долг", 12, "Кредит Альфа", "Остаток кредита на конец", [40, 30, 20, 10]),
        ("Долг", 22, "Кредит Бета", "Остаток кредита на конец", [80, 60, 40, 0]),
        *EBITDA[0],
    ]
    refs = [("Долг", 12), ("Долг", 22)]
    ((*head, values),), formulas = total("ОПУ", 5, "Долг всего на конец", refs, rows)
    values[2] = None
    formulas = [x for x in formulas if x[0] != "ОПУ!D5"]
    item = (await run([*rows, (*head, values)], formulas, ["F06"]))["F06"]
    assert row(item, "DEBT_EOP") == "ОПУ!5"
    assert item["status"] == "НЕ ПРОВЕРЕНО - ЧАСТИЧНЫЕ ДАННЫЕ"
    assert "не заполнена в периодах 2022" in item["detail"], item["detail"]


def test_periods_with_the_number_before_the_year_keep_their_order():
    """Шапка, которую разбор не узнал, остаётся как в книге: «9 мес. 2024»."""
    labels = ["2023", "3 мес. 2024", "9 мес. 2024", "3 мес. 2025", "2026 Q1"]
    assert sorted(labels[::-1], key=company_debt._order) == labels


@pytest.mark.parametrize("formula", ["= -ОПУ!{x}3", "=- ОПУ!{x}3", " =-ОПУ!{x}3 "])
async def test_spaces_in_a_formula_do_not_hide_the_link(formula):
    rows, formulas = three_loans()
    values = next(r[4] for r in rows if r[:2] == ("ОПУ", 3))
    rows.append(("ДДС", 7, None, "Проценты по кредиту, отток", [-v for v in values]))
    formulas += [(f"ДДС!{x}7", formula.format(x=x)) for x in COLS]
    item = (await run(rows, formulas, ["F07"]))["F07"]
    assert "складывает кредиты по формулам" in item["detail"], item["detail"]


def test_long_chains_of_subtotals_do_not_recurse():
    chain = {("s", i): {("s", i - 1)} for i in range(1, 3000)}
    assert ("s", 2999) in company_debt._closure(chain, {("s", 0)})
    ladder = {("s", i): {("s", i - 1), ("s", i - 2)} for i in range(2, 60)}
    assert ("s", 59) in company_debt._closure(ladder, {("s", 0), ("s", 1)})


async def test_a_model_choice_without_numbers_keeps_the_numbers():
    """Выбор модели, снятый доказательством, не заменяет посчитанное."""
    rows, formulas = three_loans()
    rows.append(("ОПУ", 9, None, "Процентные расходы по кредитам банка", [1, 1, 1, 1]))

    class Second:
        async def complete(self, messages):
            menu = json.loads(messages[-1]["content"])
            return {"content": json.dumps({role: len(rows) for role, rows in menu.items()})}

    plain = (await run(rows, formulas, ["F07"]))["F07"]
    asked = (await run(rows, formulas, ["F07"], llm=Second()))["F07"]
    assert asked["rows"] == plain["rows"], asked["detail"]


async def test_a_variant_without_numbers_does_not_replace_numbers(monkeypatch):
    calls = []

    def second_unproven(book, view, code, selected):
        calls.append(code)
        if selected["INTEREST"].key != "Долг|23|a":
            return selected, "оговорка", "", ()
        return {k: v for k, v in selected.items() if k != "INTEREST"}, "не доказан", "", ()

    async def chosen(*args):
        return {"INTEREST": "Долг|23|a"}

    monkeypatch.setattr(company_debt, "apply", second_unproven)
    monkeypatch.setattr(audit, "_choices", chosen)
    item = (await run(*three_loans(), ["F07"], llm=Picks()))["F07"]
    assert len(calls) > 1 and "INTEREST" in item["rows"], item["detail"]


async def test_the_only_loan_with_interest_outside_its_block_keeps_the_number():
    """Кредит один: строка процентов вне блока графика - его же, а не второй кредит."""
    rows, formulas = book(loan("Альфа", 10, 10), EBITDA)
    rows = [("Долг", 9, *r[2:]) if r[1] == 13 else r for r in rows]
    formulas = [(a.replace("13", "9"), b) if a.endswith("13") else (a, b) for a, b in formulas]
    item = (await run(rows, formulas, ["F07"]))["F07"]
    assert row(item, "INTEREST") == "Долг!9"
    assert item["status"] in DONE, item["detail"]


async def test_the_tail_of_the_horizon_is_not_counted_without_the_proof():
    """Коэффициент книги есть в основном ряду и пуст в хвосте: хвост сам делит на проценты."""
    periods = ["2020 Q1", "2020 Q2", "2020 Q3", "2020 Q4", "2021", "2022"]
    columns, rows, formulas = "BCDEFG", [], []
    for name, first, repay in (("Альфа", 10, 10), ("Бета", 20, 20)):
        opening = [repay * (8 - i) for i in range(6)]
        title = f"Кредит {name}"
        rows += [
            ("Долг", first, title, "Остаток кредита на начало", opening),
            ("Долг", first + 1, title, "Погашение кредита", [repay] * 6),
            ("Долг", first + 2, title, "Остаток кредита на конец", [v - repay for v in opening]),
            ("Долг", first + 3, title, "Проценты по кредиту", [v / 10 for v in opening]),
        ]
        formulas += [(f"Долг!{x}{first + 2}", f"{x}{first}-{x}{first + 1}") for x in columns]
        formulas += [(f"Долг!{x}{first + 3}", f"{x}{first}*0.1") for x in columns]
        formulas += [
            (f"Долг!{x}{first}", f"{p}{first + 2}")
            for p, x in zip(columns, columns[1:], strict=False)
        ]
    rows += [
        ("ОПУ", 2, None, "EBITDA", [100] * 4 + [2] * 2),
        ("ОПУ", 9, None, "DSCR", [2] * 4 + [None] * 2),
    ]
    audit._cache.clear()
    result = await audit.check(
        parser=Titled(rows, formulas, periods),
        llm=None,
        job_id="t",
        codes=["F07"],
        analysis_date=datetime.date(2026, 1, 1),
    )
    item = result["checks"][0]
    assert "ICR рассчитан" not in item["detail"], item["detail"]
    assert item["status"] == "НЕ ПРОВЕРЕНО - ЧАСТИЧНЫЕ ДАННЫЕ"
    assert "весь долг не доказан" in item["detail"]


async def test_a_foreign_row_is_not_taken_silently_for_the_only_loan():
    rows, formulas = book(loan("Альфа", 10, 10), EBITDA)
    rows, formulas = relabeled(rows, formulas, 13, "Плата банку за пользование")
    rows.append(("Долг", 40, "Облигации", "Проценты по облигациям", [1] * 4))
    item = (await run(rows, formulas, ["F07"]))["F07"]
    assert row(item, "INTEREST") == "Долг!40"
    assert item["status"] == "НЕ ПРОВЕРЕНО - ЧАСТИЧНЫЕ ДАННЫЕ"
    assert "не найдена" in item["detail"] and "Альфа" in item["detail"]


def consolidated(kind, *loans, sheet="Долг"):
    """Сводный блок над кредитами (начала в строках loans): выдача, погашение - суммы их строк."""
    rows, formulas = book(*(loan(f"К{n}", n, n) for n in (10, 20, 30)), EBITDA)
    by = {r[1]: r[4] for r in rows if r[0] == "Долг"}
    opening, repay, end = (
        [sum(by[n + offset][i] for n in loans) for i in range(4)] for offset in (0, 1, 2)
    )
    title = "Итого по всем линиям"
    rows += [
        (sheet, 50, title, "Остаток долга на начало", opening),
        (sheet, 51, title, "Погашение долга итого", repay),
        (sheet, 52, title, "Остаток долга на конец", end),
    ]
    ref = "" if sheet == "Долг" else "Долг!"
    for x in COLS:
        if kind == "range":
            flow = f"SUM({ref}{x}11,{ref}{x}21,{ref}{x}31)"
        elif kind == "mirror":
            copies = [(f"ДДС!{x}{n}", f"-Долг!{x}{n + 1}") for n in loans]
            formulas += copies
            flow = "+".join(f"ДДС!{x}{n}" for n in loans)
        else:
            flow = "+".join(f"{ref}{x}{n + 1}" for n in loans)
        formulas.append((f"{sheet}!{x}51", flow))
        sign = "+" if kind == "mirror" else "-"
        formulas.append((f"{sheet}!{x}52", f"{x}50{sign}{x}51"))
    formulas += [
        (f"{sheet}!{x}50", f"{p}52") for p, x in zip(COLS, COLS[1:], strict=False)
    ]
    if kind == "mirror":
        rows = [(*r[:4], [-v for v in r[4]]) if r[1] == 51 else r for r in rows]
        rows += [("ДДС", n, None, f"Отток {n}", [-v for v in by[n + 1]]) for n in loans]
    return rows, formulas


@pytest.mark.parametrize(
    "kind, sheet", [("plus", "Долг"), ("plus", "Свод"), ("range", "Свод"), ("mirror", "Долг")]
)
async def test_a_consolidated_schedule_is_not_one_more_loan(kind, sheet):
    rows, formulas = consolidated(kind, 10, 20, 30, sheet=sheet)
    item = (await run(rows, formulas, ["F06"]))["F06"]
    assert item["status"] in DONE, item["detail"]
    assert row(item, "DEBT_EOP") == f"{sheet}!52"


async def test_a_bank_subtotal_schedule_is_not_the_total():
    rows, formulas = consolidated("plus", 10, 20)
    item = (await run(rows, formulas, ["F06"]))["F06"]
    assert "DEBT_EOP" not in item["rows"], item["detail"]


async def test_empty_periods_outside_the_requested_one_are_not_named():
    rows, formulas = two_loans()
    short = typed("Долг всего на конец", rows, 2, 4)
    rows.append((*short[:4], [*short[4][:3], None]))
    item = (await run(rows, formulas, ["F06"], period="2021"))["F06"]
    assert "не заполнена" not in item["detail"], item["detail"]
    item = (await run(rows, formulas, ["F06"], period="2023"))["F06"]
    assert "DEBT_EOP" not in item["rows"] or "не заполнена" in item["detail"]


def drawn(name, first, repay, draws, links=None, interest="Проценты по кредиту"):
    """Кредит с выборкой: начало, выборка, погашение, конец, проценты. links - формулы
    строк по смещению: выборка (1) или погашение (2) ссылкой на другие кредиты."""
    opening, end, balance = [], [], repay * 4
    for draw in draws:
        opening.append(balance)
        balance += draw - repay
        end.append(balance)
    title = f"Кредит {name}"
    rows = [
        ("Долг", first, title, "Остаток кредита на начало", opening),
        ("Долг", first + 1, title, "Выборка кредита", list(draws)),
        ("Долг", first + 2, title, "Погашение кредита", [repay] * 4),
        ("Долг", first + 3, title, "Остаток кредита на конец", end),
        ("Долг", first + 4, title, interest, [v / 10 for v in opening]),
    ]
    formulas = [(f"Долг!{x}{first + 3}", f"{x}{first}+{x}{first + 1}-{x}{first + 2}") for x in COLS]
    formulas += [(f"Долг!{x}{first + 4}", f"{x}{first}*0.1") for x in COLS]
    formulas += [
        (f"Долг!{x}{first}", f"{p}{first + 3}") for p, x in zip(COLS, COLS[1:], strict=False)
    ]
    for offset, formula in (links or {}).items():
        formulas += [(f"Долг!{x}{first + offset}", formula.format(x=x)) for x in COLS]
    return rows, formulas


def cofinanced(interest="Плата банку за пользование"):
    """Выборка Гаммы - выборки Альфы и Беты вместе, остальное у неё своё."""
    return (
        drawn("Альфа", 10, 10, [5] * 4),
        drawn("Бета", 20, 20, [7] * 4),
        drawn("Гамма", 30, 9, [12] * 4, {1: "{x}11+{x}21"}, interest),
    )


WHOLE_ROWS = (("Проценты", 3, 4), ("Погашение долга всего", 4, 2), ("Долг всего на конец", 5, 3))


def with_totals(parts, firsts, typed_in=False):
    rows, formulas = book(*parts, EBITDA)
    for label, number, offset in WHOLE_ROWS:
        refs = [("Долг", n + offset) for n in firsts]
        r, f = total("ОПУ", number, label, refs, rows)
        rows, formulas = rows + r, formulas + ([] if typed_in else f)
    return rows, formulas


async def test_a_loan_with_a_linked_draw_is_not_a_consolidated_schedule():
    items = await run(*with_totals(cofinanced(), (10, 20)))
    assert "INTEREST" not in items["F07"]["rows"], items["F07"]["detail"]
    assert "DEBT_EOP" not in items["F06"]["rows"] and "DEBT_REPAY" not in items["F09"]["rows"]


async def test_a_typed_total_with_the_linked_loan_is_accepted():
    items = await run(*with_totals(cofinanced("Проценты по кредиту"), (10, 20, 30), True))
    for code in WHOLE:
        assert items[code]["status"] in DONE, items[code]["detail"]


def summary(first, over, parts, extra=0):
    """Сводный блок: выдача и погашение - суммы строк кредитов over; extra - своя строка."""
    rows, _ = book(*parts)
    by = {r[1]: r[4] for r in rows}
    draws, repay = ([sum(by[n + o][i] for n in over) for i in range(4)] for o in (1, 2))
    links = {o: "+".join(f"{{x}}{n + o}" for n in over) for o in (1, 2)}
    block, formulas = drawn("сводный", first, 0, [0] * 4, links, "Справочно")
    opening = [sum(by[n][i] for n in over) for i in range(4)]
    values = {
        0: opening,
        1: [d + extra for d in draws],
        2: repay,
        3: [o + d + extra - r for o, d, r in zip(opening, draws, repay, strict=True)],
    }
    block = [(*r[:4], values[r[1] - first]) for r in block[:4]]
    formulas = [f for f in formulas if not f[0].endswith(str(first + 4))]
    if extra:
        formulas = [(a, b + f"+{extra}" if a.endswith(str(first + 1)) else b) for a, b in formulas]
    return block, formulas


@pytest.mark.parametrize("levels", [1, 2])
async def test_a_summary_over_a_linked_loan_is_recognised_by_its_balance(levels):
    parts = cofinanced("Проценты по кредиту")
    if levels == 1:
        blocks = [summary(50, (10, 20, 30), parts)]
        top = 50
    else:
        sub = summary(50, (10, 20), parts)
        blocks = [sub, summary(60, (50, 30), (*parts, sub))]
        top = 60
    items = await run(*book(*parts, *blocks, EBITDA), ["F06"])
    assert items["F06"]["status"] in DONE, items["F06"]["detail"]
    assert row(items["F06"], "DEBT_EOP") == f"Долг!{top + 3}"


async def test_a_summary_with_its_own_row_inside_is_not_the_whole_debt():
    parts = cofinanced("Проценты по кредиту")
    block = summary(50, (10, 20, 30), parts, extra=4)
    items = await run(*book(*parts, block, EBITDA), ["F06", "F09"])
    assert items["F06"]["status"] not in DONE, items["F06"]["detail"]
    assert items["F09"]["status"] not in DONE, items["F09"]["detail"]


async def test_a_loan_repaid_as_much_as_two_others_stays_a_loan():
    parts = (
        drawn("Альфа", 10, 10, [5] * 4),
        drawn("Бета", 20, 20, [7] * 4),
        drawn("Гамма", 30, 30, [1] * 4, {2: "{x}12+{x}22"}, "Плата банку за пользование"),
    )
    items = await run(*with_totals(parts, (10, 20)))
    assert "INTEREST" not in items["F07"]["rows"], items["F07"]["detail"]
    assert "DEBT_REPAY" not in items["F09"]["rows"], items["F09"]["detail"]
