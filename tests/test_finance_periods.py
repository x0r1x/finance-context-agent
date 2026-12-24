"""Оси со смешанными периодами: состав берётся из данных, а не из календаря."""

from datetime import date

from finance_context_agent.finance import audit, book, evidence
from finance_context_agent.finance import controls as c
from finance_context_agent.finance.sheet_axes import _col_letters as L


def make(keys, rows, texts=None, percent=()):
    """keys: period_key столбцов с B. rows: [(подпись, [(значение, формула)])] с 2-й."""
    periods = [
        {"col": i + 2, "text": t, "period_key": k}
        for i, (k, t) in enumerate(zip(keys, texts or keys, strict=True))
    ]
    context = {
        "axes": [{"id": "a", "sheet": "S", "header_row": 1, "periods": periods}],
        "workbook": {"sheets": ["S"]},
    }
    out, links = [], []
    for n, (label, cells) in enumerate(rows, 2):
        links += [{"cell": f"S!{L(i + 2)}{n}", "formula": f} for i, (_, f) in enumerate(cells) if f]
        row = {
            "row": n,
            "label": label,
            "kind": "data",
            "cells": [{"addr": f"A{n}", "cached_value": label}],
            "series": [{"axis_id": "a", "values": [v for v, _ in cells]}],
        }
        if label in percent:
            row["unit"] = "rate"
        out.append(row)
    context["blocks"] = [{"sheet": "S", "label_col": 1, "rows": out}]
    return book.Book(context, {"links": links}, date(2026, 12, 23))


def run(built, code):
    items, _ = audit._pass(built.view(), [code], {}, {}, None, set())
    return audit._output(items, built)["checks"][0]


def quarters(*years):
    return [f"{y} Q{q}" for y in years for q in (1, 2, 3, 4)]


def typed(*values):
    return [(v, None) for v in values]


def same(*values):
    return [(v, f"={v}+0") for v in values]


def test_years_after_quarters_are_looked_at():
    keys = quarters(2025, 2026) + [str(y) for y in range(2027, 2033)]
    debt = same(*[1000] * 8, 800, 600, 400, 200, 100, 0)
    cash = same(*[50] * 8, 10, -500, -700, 20, 30, 40)
    built = make(
        keys,
        [
            ("Остаток долга на конец периода", debt),
            ("Остаток денежных средств на конец периода", cash),
        ],
    )
    item = run(built, "F08")
    assert item["status"] == c.SIGNAL and "2029" in item["detail"], item
    item = run(built, "I17")
    assert item["status"] != c.SIGNAL and "2032" in item["detail"], item


def test_annual_model_with_quarters_checks_the_year_against_them():
    keys = quarters(2025) + [str(y) for y in range(2025, 2033)]
    values = typed(10, 10, 10, 10) + [(999, "=B2+C2+D2")] + [(100, "=1+99")] * 7
    item = run(make(keys, [("Выручка", values)]), "I16")
    assert item["status"] == c.BROKEN and "S!F2" in item["detail"], item
    assert "не включает 2025 Q4 (S!E2)" in item["detail"], item


def test_quarters_written_as_dates_are_quarters():
    keys = [*quarters(2025), "2025"]
    texts = [f"2025-{m:02d}-{d}T00:00:00" for m, d in ((3, 31), (6, 30), (9, 30), (12, 31))]
    values = typed(10, 10, 10, 10) + [(30, "=SUM(B2:D2)")]
    for labels in ([*texts, "2025"], keys):
        item = run(make(keys, [("Выручка", values)], texts=labels), "I16")
        assert item["status"] == c.BROKEN, (labels, item)
    item = run(make(texts, [("Выручка", values[:4])], texts=texts), "I18")
    assert not item["edges"]


def test_fiscal_year_is_what_its_formula_sums():
    keys, values, col = [], [], 2
    for year in (2023, 2024):
        months = [f"{year}-{m:02d}" for m in range(4, 13)]
        months += [f"{year + 1}-{m:02d}" for m in (1, 2, 3)]
        keys += [*months, str(year)]
        values += typed(*[10] * 12) + [(120, f"=SUM({L(col)}2:{L(col + 11)}2)")]
        col += 13
    item = run(make(keys, [("Выручка", values)]), "I16")
    assert item["status"] in (c.OK, c.CALC), item


def test_unverified_totals_are_named():
    keys = [*quarters(2025), "2025"]
    good = ("Выручка", typed(10, 10, 10, 10) + [(40, "=SUM(B2:E2)")])
    empty = ("Капитальные затраты", typed(10, None, 10, 10) + [(20, "=SUM(B3:D3)")])
    item = run(make(keys, [good, empty]), "I16")
    assert item["status"] == c.BROKEN and "S!F3" in item["detail"], item
    error = ("Капитальные затраты", typed(10, "#REF!", 10, 10) + [(20, "=SUM(B3:D3)")])
    item = run(make(keys, [good, error]), "I16")
    assert any("S!F3" in x for x in item["gaps"]), item
    first = ("Капитальные затраты", typed(10, 20, 30, 40) + [(10, "=B3")])
    item = run(make(keys, [good, first]), "I16")
    assert item["status"] == c.BROKEN and "S!F3" in item["detail"], item


def test_typed_rate_total_is_not_a_violation():
    keys = [*quarters(2025), "2025"]
    good = ("Выручка", typed(10, 10, 10, 10) + [(40, "=SUM(B2:E2)")])
    rate = ("Темп инфляции", typed(0.01, 0.01, 0.01, 0.01, 0.0406))
    item = run(make(keys, [good, rate], percent=("Темп инфляции",)), "I16")
    assert item["status"] not in (c.BROKEN, c.SIGNAL), item
    assert any("S!F3" in x for x in item["gaps"]), item


def test_zero_interest_on_a_debt_is_a_gap():
    keys = quarters(2025, 2026)
    interest = [(30, "=C3*C4")] + [(0, "=0*1")] * 7
    rows = [
        ("Проценты по кредиту уплаченные", interest),
        ("Остаток долга на начало периода", same(*[1000] * 8)),
        ("Процентная ставка по кредиту", typed(*[0.12] * 8)),
    ]
    item = run(make(keys, rows, percent=("Процентная ставка по кредиту",)), "I10")
    assert item["status"] != c.OK and any("нулевые" in x for x in item["gaps"]), item


def schedule(names, start=2, first=800):
    keys = quarters(2025, 2026)
    begin, repay, end, balance = [], [], [], first
    b, r, e = start, start + 1, start + 2
    for i in range(len(keys)):
        col = L(i + 2)
        begin.append((balance, f"={L(i + 1)}{e}" if i else f"={first}+0"))
        repay.append((100, "=50+50"))
        balance -= 100
        end.append((balance, f"={col}{b}-{col}{r}"))
    return keys, list(zip(names, (begin, repay, end), strict=True))


def test_cash_word_in_a_flow_does_not_hide_a_loan():
    keys, rows = schedule(("Opening balance", "Cash sweep", "Closing loan balance"))
    found, skipped, _ = evidence.schedules(make(keys, rows))
    assert [end["primary"] for (_, end), _, _ in found] == ["Closing loan balance"], skipped
    names = ("Остаток на начало периода", "Погашение из денежного потока")
    keys, rows = schedule((*names, "Остаток на конец периода"))
    found, skipped, _ = evidence.schedules(make(keys, rows))
    assert not found and skipped, skipped


def year_of(*rows):
    return run(make([*quarters(2025), "2025"], list(rows)), "I16")


def lagged(label, source, row):
    """Поток с отсрочкой: квартал берёт прошлый квартал строки source, год - Q4."""
    cells = [(5, None)] + [(10, f"={L(i + 1)}{source}") for i in range(1, 4)]
    return (label, [*cells, (10, f"=E{row}")])


def test_lagged_flow_is_not_a_balance():
    sales = ("Отгрузка", typed(10, 10, 10, 10) + [(40, "=SUM(B2:E2)")])
    receipts = lagged("Инкассация", 2, 3)
    costs = ("Расходы на персонал", typed(3, 3, 3, 3) + [(12, "=SUM(B4:E4)")])
    flows = [(v, f"={c}3-{c}4") for c, v in zip("BCDE", (2, 7, 7, 7), strict=True)]
    net = ("Итог квартала", [*flows, (23, "=SUM(B5:E5)")])
    item = year_of(sales, receipts, costs, net)
    assert item["status"] == c.BROKEN and "S!F3" in item["detail"], item
    # Ни подписи потока, ни суммы с потоками: не отличить - пропуск, а не «сошлось».
    item = year_of(sales, receipts)
    assert item["status"] == c.PARTIAL and any("S!F3" in x for x in item["gaps"]), item


def test_constant_flow_linked_to_one_quarter_is_not_a_total():
    rent = ("Аренда", typed(10, 10, 10, 10) + [(10, "=E2")])
    costs = ("Расходы на персонал", typed(3, 3, 3, 3) + [(12, "=SUM(B3:E3)")])
    net = ("Итого", [(13, f"={c}2+{c}3") for c in "BCDE"] + [(52, "=SUM(B4:E4)")])
    item = year_of(rent, costs, net)
    assert item["status"] == c.BROKEN and "S!F2" in item["detail"], item


def test_roll_forward_without_stock_words_stays_a_balance():
    begin = ("Фонд, открытие", [(5, "=0+5")] + [(5 + i, f"={L(i + 1)}4") for i in range(1, 4)])
    begin[1].append((5, "=B2"))
    add = ("Взнос", typed(1, 1, 1, 1) + [(4, "=SUM(B3:E3)")])
    end = ("Фонд, закрытие", [(6 + i, f"={L(i + 2)}2+{L(i + 2)}3") for i in range(4)])
    end[1].append((9, "=E4"))
    item = year_of(begin, add, end)
    assert item["status"] in (c.OK, c.CALC) and not item["gaps"], item


def test_typed_price_total_without_a_formula_is_not_a_violation():
    sales = ("Выручка", typed(10, 10, 10, 10) + [(40, "=SUM(B2:E2)")])
    for label in ("Средняя цена за номер, руб.", "ADR"):
        price = (label, typed(100, 110, 120, 130) + [(150, None)])
        item = year_of(sales, price)
        assert item["status"] == c.PARTIAL, (label, item)
        assert any("S!F3" in x for x in item["gaps"]), (label, item)
    wrong = ("Выручка от услуг", typed(10, 10, 10, 10) + [(15, None)])
    assert year_of(sales, wrong)["status"] == c.BROKEN
