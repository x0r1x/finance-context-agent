"""Выражения над рядами."""

from dataclasses import replace
from datetime import date
from decimal import Decimal

import pytest

from finance_context_agent.analyst.calc import calculate
from finance_context_agent.analyst.series import ToolError
from tests.test_analyst_periods import make, quarters, years

D = Decimal
TODAY = date(2026, 12, 23)


def run(expression, period=None, **series):
    return calculate(expression, series, period, today=TODAY)


def vals(result):
    return {p.key: p.value for p in result.series.points}


A = years(2020, 2023, [100, 200, 300, 400])
B = replace(years(2021, 2024, [50, 0, None, 100]), ref="r2")


def test_common_periods_zero_and_empty():
    got = run("a / b", a=A, b=B)
    assert vals(got) == {"2021": D(4), "2022": None, "2023": None}
    assert got.series.kind == "ratio" and got.series.currency is None
    assert all(p.cell == "" for p in got.series.points)
    assert any("2022" in n and "ноль" in n for n in got.notes)
    assert any("2023" in n and "пуст" in n for n in got.notes)
    assert got.inputs["b"]["ref"] == "r2" and got.inputs["a"]["cells"] == ["S!A2", "S!A3", "S!A4"]
    assert got.stats["count"] == 1


def test_scales_and_currency():
    k = replace(A, scale=D(1000))
    m = replace(A, scale=D(1000000))
    assert vals(run("a + b", a=k, b=m))["2020"] == D(100100)
    assert vals(run("a / b", a=m, b=k))["2020"] == D(1000)
    unknown = run("a - b", a=k, b=replace(A, scale=None))
    assert vals(unknown)["2020"] == 0 and any("масштаб" in n for n in unknown.notes)
    assert unknown.series.scale == D(1000)
    with pytest.raises(ToolError) as error:
        run("a + b", a=A, b=replace(A, currency="USD"))
    assert error.value.code == "currency_mismatch"


def test_result_units():
    rate = replace(A, kind="rate", currency=None, scale=None)
    price = replace(A, kind="price", unit_per="л")
    money = replace(A, scale=D(1000))
    got = run("a * r", a=money, r=rate).series
    assert (got.kind, got.currency, got.scale) == ("money", "RUB", D(1000))
    got = run("p * a", p=price, a=money)
    assert got.series.kind is None and got.series.scale is None and got.notes
    got = run("a + each(5)", a=money)
    assert vals(got)["2020"] == 105 and any("единицах" in n for n in got.notes)
    assert run("a * 2", a=money).series.kind == "money"


def test_prev_lag_change():
    assert vals(run("a - prev(a)", a=A)) == {"2020": None, "2021": 100, "2022": 100, "2023": 100}
    assert vals(run("lag(a, 2)", a=A))["2022"] == 100
    hole = make(["2020", "2022"], [1, 3])
    assert vals(run("prev(a)", a=hole))["2022"] is None
    got = run("a - prev(a)", {"keys": ["2021"]}, a=A)
    assert vals(got) == {"2021": 100} and got.inputs["a"]["cells"] == ["S!A1", "S!A2"]


def test_aggregates_follow_period_and_common_years():
    last2 = {"from": "end", "count": 2, "direction": "back", "unit": "year"}
    got = run("sum(a)", last2, a=A)
    assert [(p.key, p.value) for p in got.series.points] == [("*", D(700))]
    assert "2022-2023" in got.series.points[0].text and "потоков" in " ".join(got.notes)
    # a: 2020-2023, b: 2021-2024 - сумма и там и там только по общим годам
    got = run("sum(a) / sum(b)", a=A, b=B)
    assert vals(got)["*"] == D(18) and any("общи" in n for n in got.notes)
    assert vals(run("avg(a)", a=A))["*"] == 250
    assert vals(run("first(a) + last(a)", a=A))["*"] == 500
    assert vals(run('at(a, "2021") - at(a, "2020")', a=A))["*"] == 100
    assert vals(run("a / sum(a)", a=A))["2023"] == D("0.4")
    assert vals(run("cum(a)", last2, a=A)) == {"2022": 300, "2023": 700}
    assert vals(run("max(a)", a=A))["*"] == 400 and vals(run("min(a)", a=A))["*"] == 100


def test_period_without_totals_is_reported():
    got = run('at(a, "2021")', {"keys": ["2020"]}, a=A)
    assert vals(got)["*"] == 200 and any("не применён" in n for n in got.notes)


def test_scalar_result_can_be_used_again():
    total = run("sum(a)", a=A).series
    assert vals(run("a / t", a=A, t=total))["2020"] == D("0.1")


def test_elementwise_functions_and_conditions():
    assert vals(run("max(a, 250)", a=A))["2020"] == 250
    assert vals(run("min(a, b)", a=A, b=B))["2021"] == 50
    assert vals(run("abs(-a)", a=A))["2020"] == 100
    assert vals(run("round(a / 3, 2)", a=A))["2020"] == D("33.33")
    assert list(vals(run("a < 250", a=A)).values()) == [1, 1, 0, 0]
    assert list(vals(run("when(a < 250, a * 2, a)", a=A)).values()) == [200, 400, 300, 400]
    got = run("a", {"where": {"op": ">", "value": 150}}, a=A)
    assert list(vals(got)) == ["2021", "2022", "2023"]


def test_year_and_year_end():
    q = quarters(2020, 1, 11, [1, 2, 3, 4, 1, 1, None, 1, 5, 5, 5])
    got = run("year(q)", q=q)
    assert vals(got) == {"2020": 10, "2021": None} and got.series.grain == "year"
    assert any("2022" in n and "неполн" in n for n in got.notes)
    got = run("year_end(q)", q=q)
    assert vals(got) == {"2020": 4, "2021": 1, "2022": 5}
    assert any("2022" in n for n in got.notes)
    assert vals(run("year(q) - a", q=q, a=A))["2020"] == -90 + 0
    with pytest.raises(ToolError):
        run("year(r)", r=replace(q, kind="rate"))
    with pytest.raises(ToolError) as error:
        run("year(m)", m=make(["Q1", "Q2"], grain="model_quarter"))
    assert error.value.code == "no_calendar"


def test_grain_and_no_common_periods():
    with pytest.raises(ToolError) as error:
        run("a + q", a=A, q=quarters(2020, 1, 4))
    assert error.value.code == "grain_mismatch" and "year(" in error.value.message
    with pytest.raises(ToolError) as error:
        run("a + b", a=A, b=years(2030, 2031))
    assert error.value.code == "no_common_periods" and "2030" in error.value.message
    with pytest.raises(ToolError) as error:
        run("sum(a) / sum(b)", a=A, b=years(2030, 2031))
    assert error.value.code == "no_common_periods"


@pytest.mark.parametrize(
    "expression",
    ["a ** a", "a ** 51", "2 ** a",
     "a.real", "__import__('os')", "a[0]", "a + 'x'", "b + 1", "1 + 1", "a if a else a",
     "a and a", "1 < a < 3", "sum(a, a)", "lag(a, -1)", "lag(a, a)", "round(a, 99)", "at(a, 2021)",
     "eval(a)", "when(a, a, a)", "(a < 1) + 1", "a +", "", "a + " * 200 + "a",
     "-" * 100 + "a", "a % 2", "a // 2", "abs(x=a)", "True + a"],
)
def test_bad_expression(expression):
    with pytest.raises(ToolError) as error:
        run(expression, a=A)
    assert error.value.code == "bad_expression", error.value.message
    assert error.value.message


def test_overflow_and_unknown_at():
    huge = years(2020, 2021, ["1E+900", "1E+900"])
    with pytest.raises(ToolError) as error:
        run("a * a * a", a=huge)
    assert error.value.code == "overflow"
    with pytest.raises(ToolError) as error:
        run('at(a, "2050")', a=A)
    assert error.value.code == "unknown_period"


def test_all_empty_input():
    got = run("sum(a) + 1", a=years(2020, 2021, [None, None]))
    assert vals(got) == {"*": None} and got.notes


def test_year_and_lag_on_date_axis():
    dates = ["2019-03-31", "2019-07-02", "2019-10-02", "2020-01-01", "2020-04-02"]
    d = make(dates, [1, 2, 3, 4, 5], None)
    got = run("year(d)", d=d)
    assert vals(got) == {"2019": 10} and any("2020" in n for n in got.notes)
    assert vals(run("prev(d)", d=d))["2020-04-02"] == 4
    twice = make(["2019-03-30", "2019-03-31", "2019-06-30"], [1, 2, 3], None)
    assert list(vals(run("prev(d)", d=twice)).values()) == [None, 1, 2]


def test_grain_is_read_from_keys_when_unnamed():
    with pytest.raises(ToolError) as error:
        run("a + q", a=replace(A, grain=None), q=replace(quarters(2020, 1, 4), grain=None))
    assert error.value.code == "grain_mismatch"


def money(*values):
    values = [D(str(v)) for v in values]
    return replace(years(2020, 2019 + len(values), values), scale=D(1_000_000))


@pytest.mark.parametrize("expression", ["a ** 2", "a^2", "a ^ (1 + 1)"])
def test_power_both_spellings(expression):
    got = run(expression, a=money(2, 3))
    assert [p.value for p in got.series.points] == [4, 9]


def test_power_for_growth_and_cagr():
    grown = run("a * 1.1^2", a=money(100))
    assert grown.series.points[0].value == 121 and grown.series.scale == money(1).scale
    rate = run("(last(a) / first(a)) ^ (1/2) - 1", a=money(100, 110, 121))
    assert rate.series.points[0].value == pytest.approx(Decimal("0.1"))


def test_power_edges_are_not_numbers_or_crash():
    assert run("a ^ -1", a=money(0, 2)).series.points[0].value is None
    assert run("a ^ 0.5", a=money(-4, 4)).series.points[0].value is None
    with pytest.raises(ToolError) as error:
        run("a ^ 50 ^ 1", a=money("1e30"))
    assert error.value.code in ("overflow", "bad_expression")


def test_two_expressions_get_a_hint():
    with pytest.raises(ToolError) as error:
        run("a; a", a=money(1))
    assert "Одно выражение на вызов" in error.value.message


def test_lag_without_step_and_escaped_quotes():
    assert vals(run("lag(a)", a=A)) == vals(run("prev(a)", a=A))
    assert vals(run('at(a, \\"2021\\")', a=A)) == {"*": D(200)}


@pytest.mark.parametrize(
    ("expression", "example"),
    [
        ('sum(a, "2021", "2023")', 'period={"from": "2021", "to": "2023"}'),
        ('sum(at(a, "2021"), at(a, "2022"))', 'at(a, "2021") + at(a, "2022")'),
        ("max(a), min(a)", "сначала max(a), следующим вызовом min(a)"),
    ],
)
def test_refusal_shows_the_fixed_expression(expression, example):
    with pytest.raises(ToolError) as error:
        run(expression, a=A)
    assert example in error.value.message


def test_sparse_period_of_a_calculation_keeps_true_neighbours():
    row = money(5, -1, -2, 3, 4)
    got = run("a * 1", a=row, period={"keys": ["2020", "2023", "2024"]})
    assert got.stats["sign_changes"] == ["2021", "2023"] and "steps" not in got.stats
    assert got.series.partial
    again = run("a - prev(a)", a=got.series)
    assert again.series.partial and "biggest_fall" not in again.stats
    assert not run("a", a=row, period={"from": "2021", "to": "2023"}).series.partial


def test_rate_times_hundred_is_percent():
    rate = replace(A, kind="rate", currency=None, scale=None)
    for expression in ("(last(r) - first(r)) * 100", "100 * r", "round(r * 100, 1)"):
        assert run(expression, r=rate).series.kind == "percent", expression
    assert run("r * 12", r=rate).series.kind == "rate"


@pytest.mark.parametrize(
    ("expression", "value", "scale"),
    [("a / 1000000", D("0.0001"), 1_000_000), ("(a - a / 2) / 1000", D("0.05"), 1000),
     ("a / 4", D(25), 1)],
)  # fmt: skip
def test_dividing_money_by_a_power_of_thousand_is_a_unit_change(expression, value, scale):
    got = run(expression, a=replace(A, scale=D(1), kind="money"))
    assert vals(got)["2020"] == value and got.series.scale == D(scale)


def test_product_of_price_and_quantity_divided_by_a_million_keeps_the_new_unit():
    price = replace(A, scale=D(1), kind="price")
    count = replace(A, ref="r2", scale=None, kind="count")
    got = run("a * b / 1000000", a=price, b=count)
    assert got.series.scale in (None, D(1_000_000))


# --- разовая поправка и число в каждом периоде --------------------------------------------------

Q = quarters(2026, 1, 4, [10, 20, 1.5, 40])


def test_fix_replaces_one_period_and_says_so():
    result = run('fix(q, "2026Q3", -1.5)', q=Q)
    assert vals(result) == {"2026Q1": D(10), "2026Q2": D(20), "2026Q3": D("-1.5"),
                            "2026Q4": D(40)}  # fmt: skip
    assert any("2026Q3" in n and "1.5" in n and "-1.5" in n for n in result.notes)


@pytest.mark.parametrize(
    ("expression", "total"),
    [('sum(fix(q, "2026Q3", -1.5))', "68.5"), ('sum(fix(fix(q, "2026Q3", -1.5), "2026Q1", 0))',
                                                "58.5"),
     ('last(cum(fix(q, "2026Q3", -1.5)))', "68.5"), ('sum(fix(q, "2026Q3", -1.5) * 2)', "137"),
     ('sum(year(fix(q, "2026Q3", -1.5)))', "68.5")],
)  # fmt: skip
def test_fix_works_inside_aggregates_and_arithmetic(expression, total):
    assert vals(run(expression, q=Q)) == {"*": D(total)}


@pytest.mark.parametrize("expression", ['fix(q, "2030Q1", 1)', 'fix(sum(q), "2026Q1", 1)',
                                        'fix(q, "2026Q1", q)'])  # fmt: skip
def test_fix_refuses_with_a_reason(expression):
    with pytest.raises(ToolError) as error:
        run(expression, q=Q)
    assert "fix" in error.value.message or "Период" in error.value.message


@pytest.mark.parametrize(
    "expression",
    ["a - 3", "a + 3", "3 + a", "a + b - 3", "a + (b - 3)", "a - (-3)", "a - 3 * 2",
     "cum(a - 3)", "sum(a + b - 3)", "avg(a - 3)", "(a - 3) / b", "(a - 3) * 2",
     "cum(a + b - 3) + a", "max(a - 3, b)", "lag(a - 3)"],
)  # fmt: skip
def test_a_number_that_would_apply_to_every_period_is_refused(expression):
    with pytest.raises(ToolError) as error:
        run(expression, a=money(1, 2, 3, 4), b=money(5, 6, 7, 8))
    assert error.value.code == "number_per_period"
    assert "4" in error.value.message and "fix(" in error.value.message
    assert "each(" in error.value.message


@pytest.mark.parametrize(
    "expression",
    ["sum(a) - 3", "(sum(a) - 3) / sum(b)", 'at(a, "2021") - 3', "first(a) - 3", "a * 3",
     "a / 3", "a - each(3)", "a + each(-3)", "a / b - 1", "1 - a / b", "a - sum(b)",
     'a - at(a, "2020")', "a + 0", "a > 100", "when(a - 3 > 0, a, b)"],
)  # fmt: skip
def test_a_number_used_once_or_on_shares_is_fine(expression):
    run(expression, a=money(1, 2, 3, 4), b=money(5, 6, 7, 8))


@pytest.mark.parametrize("expression", ["a - 3", "sum(a - 3)"])
def test_a_number_over_one_period_is_fine(expression):
    run(expression, {"keys": ["2021"]}, a=money(1, 2, 3, 4))


def test_a_share_row_takes_a_number():
    share = replace(money(0.1, 0.2), kind="rate", scale=None)
    assert vals(run("1 + a", a=share)) == {"2020": D("1.1"), "2021": D("1.2")}


@pytest.mark.parametrize(("short", "key"), [("a@2021", "2021"), ("q@2026Q3", "2026Q3")])
def test_a_ref_with_a_period_is_at(short, key):
    name = short[0]
    series = {"a": money(1, 2, 3, 4), "q": Q}
    assert vals(run(short, **{name: series[name]})) == vals(
        run(f'at({name}, "{key}")', **{name: series[name]})
    )
