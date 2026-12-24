"""Статус не сильнее доказательства: по тесту на класс ошибки."""

import asyncio
import logging

import httpx
import pytest

from finance_context_agent.clients.parser import ParserError
from finance_context_agent.finance import audit, evidence
from finance_context_agent.finance import controls as c

COLS = "BCDE"


class Parser:
    """Один лист «S»: строки с 2-й, периоды 2020.. в столбцах B.."""

    def __init__(self, rows, formulas=(), trace=None):
        self.rows, self.formulas, self._trace = rows, list(formulas), trace

    async def head_catalog_etag(self, job):
        return str(id(self))

    async def get_context(self, job):
        rows = [
            dict(
                row_key=f"S|{i}|a",
                sheet="S",
                row=i,
                label=label,
                series=[dict(axis_id="a", values=values)],
            )
            for i, (label, values) in enumerate(self.rows, 2)
        ]
        periods = [dict(col=i + 2, period_key=str(2020 + i)) for i in range(4)]
        return dict(
            axes=[dict(id="a", sheet="S", header_row=1, periods=periods)],
            blocks=[dict(sheet="S", rows=rows)],
        )

    async def get_graph(self, job):
        return {"links": [dict(cell="S!" + a, formula=f) for a, f in self.formulas]}

    async def trace(self, job, address, **kwargs):
        if self._trace:
            return await self._trace(address)
        return {"nodes": []}


async def check(sheet, codes, formulas=(), trace=None, **kwargs):
    audit._cache.clear()
    parser = Parser(sheet, formulas, trace)
    result = await audit.check(parser=parser, llm=None, job_id="j", codes=codes, **kwargs)
    return {item["code"]: item for item in result["checks"]} | {"errors": result["errors"]}


def row(number, formula):
    return [(f"{x}{number}", formula.format(x=x)) for x in COLS]


TRANCHE = [
    ("Остаток кредита на начало", [100, 75, 50, 25]),
    ("Погашение кредита", [-25, -25, -25, -25]),
    ("Остаток кредита на конец", [75, 50, 25, 0]),
]
SUM = row(4, "{x}2+{x}3")


@pytest.mark.parametrize("formulas", [SUM, ()], ids=["formula", "typed"])
async def test_repaid_tranche_does_not_replace_debt_total(formulas):
    rows = [*TRANCHE, ("Долг на конец периода", [575, 550, 525, 500])]
    item = (await check(rows, ["I17"], formulas))["I17"]
    assert item["status"] == c.SIGNAL
    assert "500" in item["detail"].split(". ")[0]
    assert "Не проверено" in item["detail"]


@pytest.mark.parametrize(
    ("code", "rows", "formulas"),
    [
        ("I17", [("Долг на конец периода", [0, 0, None, None])], [("D2", "Z1*2"), ("E2", "Z1*3")]),
        (
            "I05",
            [
                ("Выручка", [10, 20, 30, None]),
                ("Себестоимость", [-4, -8, -12, -16]),
                ("Валовая прибыль", [6, 12, 18, None]),
            ],
            [("E2", "Z1"), ("E4", "E2+E3")],
        ),
    ],
)
async def test_formula_without_value_is_not_silently_dropped(code, rows, formulas):
    item = (await check(rows, [code], formulas))[code]
    assert (item["status"], item["reason"]) == (c.PARTIAL, "cell_unknown")
    assert item["unknown"]


async def test_proven_violation_survives_unknown_cell():
    rows = [
        ("Выручка", [10, 20, 30, None]),
        ("Себестоимость", [-4, -8, -12, -16]),
        ("Валовая прибыль", [99, 98, 97, None]),
    ]
    item = (await check(rows, ["I05"], [("E2", "Z1"), ("E4", "E2+E3")]))["I05"]
    assert item["status"] == c.BROKEN
    assert "Часть ячеек не получена" in item["detail"]
    assert item["detail"].startswith("«Валовая прибыль» не сходится с")
    assert item["series"]["gap"]


async def test_formula_is_not_evidence_against_itself():
    rows = [*TRANCHE, ("Проценты к уплате", [900, 900, 900, 900])]
    item = (await check(rows, ["I10"], SUM + row(5, "{x}2*0+900")))["I10"]
    assert item["status"] == c.CALC


async def test_interest_from_separate_rate_row_is_proven():
    rows = [
        *TRANCHE,
        ("Проценты к уплате", [8.75, 6.25, 3.75, 1.25]),
        ("Ставка кредита, %", [0.1, 0.1, 0.1, 0.1]),
    ]
    item = (await check(rows, ["I10"], SUM + row(5, "({x}2+{x}4)/2*{x}6")))["I10"]
    assert item["status"] == c.OK


async def test_direct_link_is_not_a_comparison():
    rows = [("Выручка", [1, 2, 3, 4]), ("Базовый сценарий", [1, 2, 3, 4])]
    item = (await check(rows, ["I13"], row(3, "{x}2")))["I13"]
    assert item["status"] == c.CALC


async def test_tranche_with_typed_number_is_named():
    rows = [
        *TRANCHE,
        ("Остаток кредита на начало", [50, 50, 50, 50]),
        ("Погашение кредита", [0, 0, 0, 0]),
        ("Остаток кредита на конец", [50, 999, 50, 50]),
    ]
    formulas = SUM + [(f"{x}7", f"{x}5+{x}6") for x in "BDE"]
    item = (await check(rows, ["I09"], formulas))["I09"]
    assert item["status"] == c.BROKEN
    assert "Графиков 2" in item["detail"] and "вписан числом" in item["detail"]


@pytest.mark.parametrize(
    "error", [ParserError(502, "x"), httpx.ReadTimeout("t")], ids=["502", "timeout"]
)
async def test_one_failed_trace_does_not_stop_audit(error, caplog):
    async def fail(address):
        raise error

    rows = [("Долг на конец периода", [2, 1, 0, None])]
    with caplog.at_level(logging.INFO):
        result = await check(rows, ["I17", "I05"], [("E2", "Z1")], trace=fail)
    assert result["I17"]["reason"] == "cell_unknown"
    assert result["I05"]["reason"] == "role_missing"
    assert "outcome=unknown_cell" in caplog.text


async def test_unknown_row_key_is_reported_not_replaced():
    result = await check(TRANCHE, ["I17"], SUM, rows={"DEBT_EOP": "S|999|a"})
    assert (result["I17"]["status"], result["I17"]["reason"]) == (c.NO_DATA, "role_missing")
    assert result["errors"] == [dict(reason="row_not_found", role="DEBT_EOP", row_key="S|999|a")]


async def test_cancelled_request_does_not_spoil_next_one():
    release = asyncio.Event()

    async def slow(address):
        await release.wait()
        node = dict(node_type="formula", sheet="S", addr="E2", cached_value=500, formula="Z1")
        return {"nodes": [node]}

    audit._cache.clear()
    parser = Parser([("Долг на конец периода", [0, 0, 0, None])], [("E2", "Z1")], slow)
    first = asyncio.create_task(audit.check(parser=parser, llm=None, job_id="j", codes="I17"))
    await asyncio.sleep(0.2)
    first.cancel()
    release.set()
    with pytest.raises(asyncio.CancelledError):
        await first
    second = await audit.check(parser=parser, llm=None, job_id="j", codes="I17")
    assert second["checks"][0]["status"] == c.SIGNAL
    assert not second["checks"][0]["unknown"]


@pytest.mark.parametrize("code", ["I11", "I12", "I17"])
async def test_numeric_checks_return_series(code):
    rows = [
        ("Налог на прибыль", [-2, -2, -2, -2]),
        ("Чистая прибыль", [8, 8, 8, 8]),
        ("Выплата дивидендов", [0, 0, 0, 0]),
        ("Нераспределенная прибыль", [8, 16, 24, 32]),
        ("Долг на конец периода", [3, 2, 1, 0]),
    ]
    item = (await check(rows, [code]))[code]
    assert item["series"]["left"]
    # У I17 без графиков вторая величина - ноль, ячейки у него нет.
    assert code == "I17" or item["series"]["right"]


async def test_violation_starts_with_amount_periods_and_cells():
    rows = [
        ("Выручка", [10, 20, 30, 40]),
        ("Себестоимость", [-4, -8, -12, -16]),
        ("Валовая прибыль", [11, 17, 23, 29]),
    ]
    detail = (await check(rows, ["I05"]))["I05"]["detail"]
    assert detail.startswith("«Валовая прибыль» не сходится с «Выручка» + «Себестоимость»")
    assert "разница (первое минус второе) 5" in detail
    assert "4 из 4 периодов с 2020 по 2023 (S!B4, S!B2, S!B3)" in detail


async def test_every_skip_in_schedules_is_logged(caplog):
    with caplog.at_level(logging.INFO):
        await check(TRANCHE, ["I09", "I01", "I03", "I08", "I13"], SUM)
    assert "step=schedules outcome=checked" in caplog.text
    assert "check=I13 step=scenarios" in caplog.text
    assert "Остаток кредита" not in caplog.text


LOAN_B = [
    ("Заем Б на начало", [500, 500, 500, 500]),
    ("Возврат займа Б", [0, 0, 0, 0]),
    ("Остаток займа Б на конец года", [500, 500, 500, 500]),
]
LINKS = [("C2", "B4"), ("D2", "C4"), ("E2", "D4")]


@pytest.mark.parametrize("code", ["I17", "I09"])
@pytest.mark.parametrize("second", ["Выкуп лизинга", "Возврат транша"])
async def test_unparsed_schedule_is_named(code, second):
    rows = [*TRANCHE, LOAN_B[0], (second, [0] * 4), LOAN_B[2]]
    item = (await check(rows, [code], SUM + row(7, "{x}5+{x}6")))[code]
    assert item["status"] not in (c.OK, c.CALC)
    assert "Остаток займа Б на конец года" in item["detail"]
    assert "Сумма по графикам совпадает" not in item["detail"]


async def test_zero_tax_with_profit_is_not_proven():
    rows = [
        ("Налог на прибыль", [-20, 0, 0, 0]),
        ("Чистая прибыль", [80, 500, -600, 0]),
        ("Ставка налога на прибыль, %", [0.2] * 4),
    ]
    item = (await check(rows, ["I11"], [("B2", "-B3/(1-B4)*B4")]))["I11"]
    assert item["status"] == c.PARTIAL
    assert "налог нулевой при прибыли: 2021" in item["detail"]
    assert "2022" not in item["detail"].split("налог нулевой при прибыли: ")[1]


RATE = ("Ставка кредита, %", [0.1, 0.1, 0.1, 0.1])


async def test_debt_without_interest_is_a_lost_period():
    rows = [*TRANCHE, ("Проценты к уплате", [8.75, 6.25, None, None]), RATE]
    formulas = SUM + [("B5", "(B2+B4)/2*B6"), ("C5", "(C2+C4)/2*C6")]
    item = (await check(rows, ["I10"], formulas))["I10"]
    assert item["status"] == c.PARTIAL
    assert "2 периодах" in item["detail"]


async def test_interest_without_debt_is_named():
    rows = [
        ("Остаток кредита на начало", [100, 75, 50, 0]),
        ("Погашение кредита", [-25, -25, -50, 0]),
        ("Остаток кредита на конец", [75, 50, 0, 0]),
        ("Проценты к уплате", [8.75, 6.25, 2.5, 900]),
        RATE,
    ]
    formulas = SUM + row(5, "({x}2+{x}4)/2*{x}6")[:3]
    item = (await check(rows, ["I10"], formulas))["I10"]
    assert item["status"] == c.PARTIAL
    assert "проценты без долга" in item["detail"] and "2023" in item["detail"]
    assert "900" in item["detail"]


@pytest.mark.parametrize(
    "rows",
    [
        [("Выручка", [10, 20, 35, None]), ("Себестоимость", [-4, -9, -12, -16])],
        [("Выручка", [10, 20, 35, 47]), ("Себестоимость", [-4, -9, -12, None])],
    ],
)
async def test_period_on_one_side_only_is_named(rows):
    rows = [*rows, ("Валовая прибыль", [6, 11, 23, 31])]
    item = (await check(rows, ["I05"]))["I05"]
    # Все строки на одной оси одной таблицы: оборвавшийся ряд - дыра, не край.
    assert item["status"] == c.PARTIAL
    assert "2023" in item["detail"]


async def test_hole_inside_range_lowers_status():
    rows = [("Итого активы", [100, 200, 300, 400])]
    rows += [("Итого капитал и обязательства", [100, None, 300, 400])]
    item = (await check(rows, ["I01"]))["I01"]
    assert item["status"] == c.PARTIAL
    assert "2021" in item["detail"]


async def test_fault_after_check_keeps_violation(monkeypatch):
    def boom(*args):
        raise ValueError("x")

    monkeypatch.setattr(audit.evidence, "headline", boom)
    monkeypatch.setattr(audit.evidence, "refine", boom)
    rows = [
        ("Выручка", [10, 20, 30, 40]),
        ("Себестоимость", [-4, -8, -12, -16]),
        ("Валовая прибыль", [99, 98, 97, 96]),
    ]
    item = (await check(rows, ["I05"]))["I05"]
    assert item["status"] == c.BROKEN
    assert "сбой" in item["detail"].lower() and not item["failed"]


@pytest.mark.parametrize(
    ("code", "rows", "formulas"),
    [
        (
            "I05",
            [
                ("Выручка", [10, 20, 35, 47]),
                ("Себестоимость", [-4, -9, -12, -16]),
                ("Валовая прибыль", [6, 11, 23, 31]),
            ],
            row(4, "{x}2+{x}3"),
        ),
        (
            "I15",
            [
                ("CFADS", [100, 120, 150, 170]),
                ("Обслуживание долга", [50, 40, 50, 85]),
                ("DSCR", [2, 3, 3, 2]),
            ],
            row(4, "{x}2/{x}3"),
        ),
        ("I09", TRANCHE, SUM + LINKS),
    ],
)
async def test_own_formula_holds_by_construction(code, rows, formulas):
    item = (await check(rows, [code], formulas))[code]
    assert item["status"] == c.CALC
    assert item["detail"].startswith("Сходится по построению:")
    assert "независимого подтверждения в книге нет" in item["detail"].split(". ")[0]


async def test_typed_period_is_a_real_comparison():
    rows = [
        ("Выручка", [10, 20, 35, 47]),
        ("Себестоимость", [-4, -9, -12, -16]),
        ("Валовая прибыль", [6, 11, 23, 31]),
    ]
    formulas = [(f"{x}4", f"{x}2+{x}3") for x in "BCD"]
    item = (await check(rows, ["I05"], formulas))["I05"]
    assert item["status"] == c.OK
    assert "1 периодах из 4" in item["detail"]
    rows[2] = ("Валовая прибыль", [6, 11, 23, 99])
    assert (await check(rows, ["I05"], formulas))["I05"]["status"] == c.BROKEN


async def test_constant_rate_inside_formula_is_not_proof():
    rows = [*TRANCHE, ("Проценты к уплате", [8.75, 6.25, 3.75, 1.25])]
    item = (await check(rows, ["I10"], SUM + row(5, "({x}2+{x}4)/2*0.1")))["I10"]
    assert item["status"] == c.CALC
    typed = (await check(rows, ["I10"], SUM))["I10"]
    assert typed["status"] == c.OK


@pytest.mark.parametrize(
    ("error", "reason"),
    [
        (httpx.ReadTimeout("t"), "parser_timeout"),
        (httpx.ConnectError("c"), "parser_unavailable"),
        (ParserError(503, "queue_unavailable"), "parser_unavailable"),
        (ParserError(429, "too_many_jobs"), "parser_busy"),
        (TimeoutError(), "check_timeout"),
    ],
)
async def test_book_read_failure_has_its_reason(error, reason):
    class Down(Parser):
        async def get_context(self, job):
            raise error

    audit._cache.clear()
    result = await audit.check(parser=Down([]), llm=None, job_id="j", codes=["I01"])
    assert result["checks"][0]["reason"] == reason
    assert result["errors"][0]["reason"] == reason


async def test_strange_trace_node_does_not_stop_audit():
    async def odd(address):
        return {"nodes": [{"sheet": "S", "addr": "A1:B2", "cached_value": "1"}, "x"]}

    rows = [("Долг на конец периода", [0, 0, None, None])]
    result = await check(rows, ["I17"], [("D2", "Z1*2"), ("E2", "Z1*3")], trace=odd)
    assert result["I17"]["reason"] == "cell_unknown"


@pytest.mark.parametrize(
    "labels",
    [
        ("Лизинг на начало", "Выкуп лизинга", "Остаток по лизингу на конец"),
        ("Заем Б на начало", "Возврат займа Б", "Остаток займа Б на конец года"),
    ],
)
async def test_rows_of_different_tables_are_not_a_violation(labels):
    values = ([500] * 4, [0] * 4, [500] * 4)
    rows = [*TRANCHE, *zip(labels, values, strict=True)]
    item = (await check(rows, ["I09"], SUM + row(7, "{x}5+{x}6")))["I09"]
    assert item["status"] == c.PARTIAL
    assert "из разных таблиц" in item["detail"]


async def test_formula_link_keeps_violation_between_ambiguous_rows():
    rows = [
        ("Выручка", [10, 20, 30, 40]),
        ("Себестоимость", [-4, -8, -12, -16]),
        ("Валовая прибыль", [99, 98, 97, 96]),
        ("Выручка", [500, 600, 700, 800]),
    ]
    formulas = [("B4", "B2+B3+93")]
    assert (await check(rows, ["I05"], formulas))["I05"]["status"] == c.BROKEN


class Sheets(Parser):
    """Каждая строка - (лист, подпись, значения); у листа своя ось."""

    async def get_context(self, job):
        names = list(dict.fromkeys(sheet for sheet, _, _ in self.rows))
        axes = [
            dict(
                id=name,
                sheet=name,
                header_row=1,
                periods=[dict(col=i + 2, period_key=str(2020 + i)) for i in range(4)],
            )
            for name in names
        ]
        blocks = [
            dict(
                sheet=name,
                rows=[
                    dict(
                        row_key=f"{name}|{i}|a",
                        sheet=name,
                        row=i,
                        label=label,
                        series=[dict(axis_id=name, values=values)],
                    )
                    for i, (sheet, label, values) in enumerate(self.rows, 2)
                    if sheet == name
                ],
            )
            for name in names
        ]
        return dict(axes=axes, blocks=blocks)


async def test_shorter_row_on_another_sheet_is_a_natural_edge():
    rows = [
        ("P", "Выручка", [10, 20, 30, 40]),
        ("P", "Себестоимость", [-4, -8, -12, -16]),
        ("R", "Валовая прибыль", [6, 12, None, None]),
    ]
    audit._cache.clear()
    result = await audit.check(parser=Sheets(rows), llm=None, job_id="j", codes=["I05"])
    item = result["checks"][0]
    assert item["status"] == c.OK
    assert item["detail"].endswith("Без сверки на краях ряда: 2022–2023, 2 периода.")


def with_block(total):
    return [
        *TRANCHE,
        ("Остаток объектов на начало", [5, 5, 5, 5]),
        ("Приобретение объектов", [0, 0, 0, 0]),
        ("Остаток объектов на конец", [5, 5, 5, 5]),
        (total, [5, 5, 5, 5]),
    ]


async def test_block_reaching_only_assets_is_not_debt(caplog):
    with caplog.at_level(logging.INFO):
        item = (await check(with_block("Итого активы"), ["I09"], SUM + row(8, "{x}7")))["I09"]
    assert "Остаток объектов на конец" not in item["detail"]
    assert "reason=feeds_assets" in caplog.text


@pytest.mark.parametrize(
    ("total", "formulas"),
    [("Итого обязательства", row(8, "{x}7")), ("Итого активы", [])],
    ids=["liabilities", "nowhere"],
)
async def test_block_not_proven_to_be_an_asset_is_named(total, formulas):
    item = (await check(with_block(total), ["I09"], SUM + formulas))["I09"]
    assert "Остаток объектов на конец" in item["detail"]
    assert item["status"] not in (c.OK, c.CALC)


def test_long_period_list_is_a_range_with_a_count():
    quarters = [f"{y} Q{q}" for y in range(2021, 2037) for q in range(1, 5)][:63]
    assert evidence.period_list(quarters) == "2021 Q1–2036 Q3, 63 периода"
    assert evidence.period_list(["2016"]) == "2016"
    assert evidence.period_list(["2015", "2017", "2019", "2021"]) == (
        "2015, 2017, 2019 и другие, 4 периода"
    )


def _credit(name, balance):
    start = [balance + 10 * x for x in (4, 3, 2, 1)]
    return [
        (f"{name}: остаток на начало", start),
        (f"{name}: погашение", [-10] * 4),
        (f"{name}: остаток на конец", [x - 10 for x in start]),
    ]


@pytest.mark.parametrize(
    ("balances", "net"), [((300, -70), "230"), ((300, 70), None), ((-300, -70), None)]
)
async def test_final_balances_of_both_signs_are_also_netted(balances, net):
    rows = [*_credit("Кредит А", balances[0]), *_credit("Кредит Б", balances[1])]
    formulas = [*row(4, "{x}2+{x}3"), *row(7, "{x}5+{x}6")]
    detail = (await check(rows, ["I17"], formulas))["I17"]["detail"]
    assert ("Вместе с учётом отрицательных: " + net if net else "") in detail
    assert ("Вместе с учётом" in detail) == bool(net)


async def test_copies_are_known_when_one_period_is_asked():
    block = [("Поставки", [1, 2, 3, 4]), ("Монтаж", [5, 6, 7, 8]),
             ("Прочие вложения", [2, 2, 2, 2]),
             ("Capex", [10, 20, 30, 40])]
    typed = [(label, [values[0], *(v + 7 for v in values[1:])]) for label, values in block]
    formulas = [(f"{x}5", f"{x}2+{x}3") for x in COLS]
    item = (await check([*block, *typed], ["I14"], formulas, period="2022"))["I14"]
    assert item["status"] != c.BROKEN and "вписанный вариант" in item["detail"]


@pytest.mark.parametrize("shift", [7, 0], ids=["differs", "equal"])
async def test_a_divergence_of_a_typed_variant_is_not_lost(shift):
    block = [("Поставки", [1, 2, 3, 4]), ("Монтаж", [5, 6, 7, 8]),
             ("Прочие вложения", [2, 2, 2, 2]), ("Capex", [10, 20, 30, 40])]
    typed = [(label, [values[0], *(v + shift for v in values[1:])]) for label, values in block]
    rows = [*block, *typed, ("Капитальные затраты всего", [10, 20, 30, 40])]
    formulas = [(f"{x}5", f"{x}2+{x}3") for x in COLS]
    item = (await check(rows, ["I14"], formulas))["I14"]
    assert "Капитальные затраты всего" in item["detail"]
    gaps = [g for g in item["gaps"] if "расходится в 3 из 4" in g]
    assert len(gaps) == bool(shift) and item["detail"].count("вписанный вариант") == 1
    assert (item["status"] == c.PARTIAL) == bool(shift)
