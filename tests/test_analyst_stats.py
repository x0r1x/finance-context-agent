"""Свойства ряда."""

from dataclasses import replace
from decimal import Decimal

import pytest

from finance_context_agent.analyst.series import ToolError
from finance_context_agent.analyst.stats import describe
from tests.test_analyst_periods import make, quarters, years

D = Decimal


def test_growth_row():
    got = describe(years(2020, 2023, [100, 110, None, 121]))
    assert (got["first"]["key"], got["last"]["value"]) == ("2020", D(121))
    assert got["last"]["cell"] == "S!A4"
    assert got["change"] == D(21) and got["change_pct"] == D("21.0000")
    assert abs(got["cagr_pct"] - D("6.5602")) < D("0.001")
    assert got["direction"] == "растёт" and got["turns"] == []
    assert got["sum"] == D(331) and "потоков" in got["sum_note"]
    assert got["median"] == D(110) and got["missing"] == ["2022"]
    assert [s["key"] for s in got["steps"]] == ["2021", "2023"]
    assert got["biggest_rise"] == {"keys": ["2023"], "change": D(11)}
    assert got["biggest_fall"] is None


def test_turns_signs_zeros_ties():
    got = describe(years(2015, 2021, [10, 30, 30, -5, 0, 30, -5]))
    assert got["direction"] == "меняется"
    assert got["turns"] == ["2017", "2018", "2020"]
    assert got["sign_changes"] == ["2018", "2020", "2021"]
    assert got["zeros"] == ["2019"]
    assert got["max"]["keys"] == ["2016", "2017", "2020"]
    assert got["min"]["keys"] == ["2018", "2021"]


@pytest.mark.parametrize("values,direction", [([5, 5, 5], "без изменений"), ([5, 5, 4], "падает")])
def test_direction(values, direction):
    assert describe(years(2020, 2022, values))["direction"] == direction


def test_no_percent_from_non_positive_base():
    got = describe(years(2020, 2021, [-10, 20]))
    assert "change_pct" not in got and "<= 0" in got["change_pct_reason"]
    assert "cagr_pct" not in got and got["cagr_reason"]
    assert got["steps"][0]["change_pct_reason"]


def test_quarters_are_brought_to_years():
    got = describe(quarters(2020, 1, 9, [100] * 8 + [121]))
    assert got["cagr_pct"] == D("10.0000")
    short = describe(quarters(2020, 1, 4, [1, 2, 3, 4]))
    assert "cagr_pct" not in short and "год" in short["cagr_reason"]


@pytest.mark.parametrize("kind", ["rate", "ratio"])
def test_rate_changes_are_points(kind):
    got = describe(replace(years(2020, 2021, ["0.10", "0.12"]), kind=kind))
    assert got["change"] == D("0.02") and "пункт" in got["change_unit"]
    assert "sum" not in got and "change_pct" not in got and "cagr_pct" not in got


def test_price_has_no_sum():
    assert "sum" not in describe(replace(years(2020, 2021, [1, 2]), kind="price"))


@pytest.mark.parametrize("values", [[], [None, None], [7], [0, 0]])
def test_edges_do_not_fall(values):
    got = describe(make([str(2000 + i) for i in range(len(values))], values))
    assert got["count"] == len([v for v in values if v is not None])
    assert got.get("reason")


def test_keys_subset_and_unknown():
    row = years(2015, 2020)
    assert describe(row, ["2017", "2016"])["first"]["key"] == "2016"
    with pytest.raises(ToolError):
        describe(row, ["2030"])


# --- разреженный выбор: выводы о соседях и краях - только по прочитанному -----------------------


def turning():
    """Растёт, уходит в минус в 2022Q1, дальше держится и выходит в ноль."""
    values = [5, 6, 7, 8, 9, -1, -2, -3, -4, -4, -4, -4, 3, 0, 0, 0]
    return quarters(2020, 4, len(values), values)


SPARSE = ["2020Q4", "2021Q1", "2021Q2", "2023Q4", "2024Q3"]


def test_sparse_selection_does_not_invent_neighbours():
    got = describe(turning(), SPARSE)
    assert got["sign_changes"] == ["2022Q1", "2023Q4"]
    assert got["biggest_fall"] == {"keys": ["2022Q1"], "change": D(-10)}
    assert got["direction"] == "меняется" and "steps" not in got
    assert "по всем периодам" in got["neighbors"]
    assert "только по выбранным" in got["scope"]
    whole = got["whole_row"]
    assert (whole["first"]["key"], whole["last"]["key"]) == ("2020Q4", "2024Q3")
    assert (whole["min"]["value"], whole["min"]["key"]) == (D(-4), "2022Q4")
    assert (whole["max"]["value"], whole["max"]["key"]) == (D(9), "2021Q4")
    assert whole["sign_changes"] == ["2022Q1", "2023Q4"]
    assert whole["flat"] == {"from": "2022Q4", "to": "2023Q3", "value": D(-4), "key": "2022Q4"}


def test_solid_slice_keeps_steps_and_shows_whole_row():
    got = describe(turning(), ["2021Q1", "2021Q2", "2021Q3"])
    assert [s["key"] for s in got["steps"]] == ["2021Q2", "2021Q3"]
    assert got["sign_changes"] == [] and "neighbors" not in got
    assert got["whole_row"]["sign_changes"] == ["2022Q1", "2023Q4"]


@pytest.mark.parametrize("keys", [["2021Q1"], ["2030Q1"]])
def test_one_or_missing_period_still_shows_whole_row(keys):
    row = quarters(2020, 4, 38, [1, 2] + [None] * 35 + [3])
    assert describe(row, keys)["whole_row"]["last"]["value"] == D(3)


@pytest.mark.parametrize(
    "row",
    [
        years(2018, 2021, [1, None, 3, 4]),
        years(2018, 2021, [0, 0, 0, 0]),
        years(2018, 2021, [7, 7, 7, 7]),
        replace(years(2018, 2021, [0.1, 0.2, 0.2, 0.1]), kind="rate"),
    ],
)
def test_whole_selection_has_no_whole_row(row):
    got = describe(row)
    assert "whole_row" not in got and "neighbors" not in got and "steps" in got
    assert describe(row, [p.key for p in row.points if p.value is not None]) .get("steps")


def test_gap_of_empty_periods_is_not_sparse():
    got = describe(years(2018, 2021, [1, None, 3, 4]), ["2018", "2020", "2021"])
    assert [s["key"] for s in got["steps"]] == ["2020", "2021"]


def test_partial_series_says_nothing_about_neighbours():
    row = replace(years(2018, 2021, [1, -1, 1, -1]), partial=True)
    got = describe(row)
    for name in ("steps", "turns", "sign_changes", "biggest_fall", "direction"):
        assert name not in got, name
    assert got["neighbors"]
