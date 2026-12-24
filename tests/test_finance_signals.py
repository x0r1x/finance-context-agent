"""Единицы в отношениях, одноимённые строки и покрытие меньше 1."""

import datetime

from finance_context_agent.finance import audit
from finance_context_agent.finance import controls as c

YEARS = ["2020", "2021", "2022", "2023"]
TODAY = datetime.date(2026, 1, 1)


class Parser:
    """rows: (лист, подпись, масштаб «млн»/«тыс»/None, значения)."""

    def __init__(self, rows):
        self.rows = rows

    async def head_catalog_etag(self, job):
        return str(id(self))

    async def get_context(self, job):
        names = list(dict.fromkeys(r[0] for r in self.rows))
        periods = [dict(col=i + 2, period_key=p) for i, p in enumerate(YEARS)]
        axes = [dict(id=n, sheet=n, header_row=1, periods=periods) for n in names]
        blocks = [
            dict(
                sheet=name,
                rows=[
                    dict(
                        row_key=f"{name}|{i}|a",
                        sheet=name,
                        row=i,
                        label=label,
                        hints=dict(scale=scale, currency="RUB") if scale else {},
                        series=[dict(axis_id=name, values=values)],
                    )
                    for i, (sheet, label, scale, values) in enumerate(self.rows, 2)
                    if sheet == name
                ],
            )
            for name in names
        ]
        return dict(axes=axes, blocks=blocks)

    async def get_graph(self, job):
        return {"links": []}

    async def trace(self, job, address, **kwargs):
        return {"nodes": []}


async def check(rows, code, **kwargs):
    audit._cache.clear()
    result = await audit.check(
        parser=Parser(rows), llm=None, job_id="j", codes=[code], analysis_date=TODAY, **kwargs
    )
    return result["checks"][0]


async def test_margin_is_not_computed_over_a_row_with_unknown_units():
    rows = [
        ("A", "Выручка", None, [100000, 110000, 120000, 130000]),
        ("B", "EBITDA", "млн", [20, 22, 24, 26]),
    ]
    item = await check(rows, "F02")
    assert "единицы указаны только у одной строки" in item["detail"]
    assert "0.0%" not in item["detail"]


async def test_margin_takes_the_pair_from_one_sheet():
    rows = [
        ("A", "Итого выручка", None, [100000, 110000, 120000, 130000]),
        ("B", "EBITDA", "млн", [20, 22, 24, 26]),
        ("C", "Выручка", None, [100000, 110000, 120000, 130000]),
        ("C", "EBITDA", None, [20000, 22000, 24000, 26000]),
    ]
    item = await check(rows, "F02")
    assert "маржа EBITDA: 2020: 20.0%" in item["detail"]
    assert "Взяты строки" in item["detail"] and "лист «C»" in item["detail"]


async def test_difference_over_unknown_units_is_not_a_violation():
    rows = [
        ("A", "Выручка", None, [100000, 110000, 120000, 130000]),
        ("A", "Себестоимость", None, [-40000, -44000, -48000, -52000]),
        ("B", "Валовая прибыль", "млн", [60, 66, 72, 78]),
    ]
    item = await check(rows, "I05")
    assert item["status"] != c.BROKEN


async def test_second_row_of_the_same_name_with_a_minus_is_a_signal():
    rows = [
        ("A", "Остаток денежных средств на конец периода", "тыс", [0, 0, 0, 0]),
        ("B", "Остаток денежных средств на конец периода", "тыс", [50, -20, -90, -100]),
    ]
    item = await check(rows, "F08")
    assert item["status"] == c.SIGNAL
    first = item["detail"].split(". ")[0]
    assert "лист «B»" in item["detail"] and "лист «A»" in item["detail"], first


async def test_exact_duplicate_is_not_listed():
    rows = [
        ("A", "Остаток денежных средств на конец периода", "тыс", [5, 6, 7, 8]),
        ("B", "Остаток денежных средств на конец периода", "тыс", [5, 6, 7, 8]),
    ]
    item = await check(rows, "F08")
    assert item["status"] == c.CALC and "лист «B»" not in item["detail"]


async def test_coverage_below_one_is_a_signal_by_meaning():
    rows = [("A", "DSCR", None, [0.9, 0.8, 1.6, 1.7])]
    for code in ("F07", "F14"):
        item = await check(rows, code)
        assert item["status"] == c.SIGNAL, code
        assert "граница 1 - смысл показателя, не норматив" in item["detail"], code
        assert "2020, 2021" in item["detail"].replace("2020–2021", "2020, 2021"), code


async def test_coverage_before_revenue_starts_and_zeros_are_not_a_signal():
    rows = [
        ("A", "Выручка", None, [0, 0, 100, 100]),
        ("A", "DSCR", None, [0.2, 0, 1.6, 1.7]),
    ]
    assert (await check(rows, "F07"))["status"] == c.CALC


async def test_single_filled_period_is_not_dynamics():
    rows = [("A", "Оборотный капитал", None, [71.5, None, None, None])]
    item = await check(rows, "F05")
    assert "заполнен один период" in item["detail"] and "минимум" not in item["detail"]
