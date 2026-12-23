"""Периоды: закрытая структура от модели -> ключи ряда."""

from datetime import date
from decimal import Decimal

import pytest

from finance_context_agent.analyst.periods import resolve, shown
from finance_context_agent.analyst.series import Point, Series, ToolError

TODAY = date(2026, 12, 23)


def make(keys, values=None, grain="year"):
    values = list(range(1, len(keys) + 1)) if values is None else values
    points = tuple(
        Point(k, k, None if v is None else Decimal(str(v)), f"S!A{i + 1}")
        for i, (k, v) in enumerate(zip(keys, values, strict=True))
    )
    return Series("r1", "row", "S", (), grain, "money", "RUB", Decimal(1), None, points)


def years(a, b, values=None):
    return make([str(y) for y in range(a, b + 1)], values)


def quarters(a, qa, n, values=None):
    start = a * 4 + qa - 1
    keys = [f"{i // 4}Q{i % 4 + 1}" for i in range(start, start + n)]
    return make(keys, values, "quarter")


def months(n, year=2024, values=None):
    keys = [f"{year + i // 12}-{i % 12 + 1:02d}" for i in range(n)]
    return make(keys, values, "month")


Y = years(2015, 2026)
Q = quarters(2015, 4, 84)  # 2015Q4..2036Q3
M = months(30)  # 2024-01..2026-06
D = make(["2023-12-31", "2024-02-29", "2024-03-31", "2024-06-30"], grain=None)
MQ = make([f"Q{i}" for i in range(1, 17)], grain="model_quarter")
DEBT = years(2015, 2024, [0, 100, 300, 500, 400, 200, 0, 0, None, 0])


def y(a, b):
    return [str(i) for i in range(a, b + 1)]


def last(n, unit="year"):
    return {"from": "end", "count": n, "direction": "back", "unit": unit}


CASES = [
    ("whole", Y, None, y(2015, 2026)),
    ("keys", Y, {"keys": ["2021", "2019"]}, ["2019", "2021"]),
    ("keys_int_dup", Y, {"keys": [2019, "2019"]}, ["2019"]),
    ("last5", Y, last(5), y(2022, 2026)),
    ("first3", Y, {"from": "start", "count": 3, "unit": "year"}, y(2015, 2017)),
    ("first_and_last3", Y,
     {"parts": [{"from": "start", "count": 3, "unit": "year"}, last(3)]},
     y(2015, 2017) + y(2024, 2026)),
    ("overlap_parts", Y, {"parts": [last(3), last(5)]}, y(2022, 2026)),
    ("except_2020", Y, {"exclude": ["2020"]}, y(2015, 2019) + y(2021, 2026)),
    ("range_except", Y, {"parts": [{"from": 2019, "to": 2022}], "exclude": [2020]},
     ["2019", "2021", "2022"]),
    ("exclude_part", Y, {"exclude": [last(10)]}, y(2015, 2016)),
    ("next5_after_2020", Y,
     {"from": "2020", "count": 5, "direction": "forward", "unit": "year", "exclusive": True},
     y(2021, 2025)),
    ("from_2020_incl", Y, {"from": "2020", "count": 2, "direction": "forward", "unit": "year"},
     y(2020, 2021)),
    ("before_2020", Y,
     {"from": "2020", "count": 2, "direction": "back", "unit": "year", "exclusive": True},
     y(2018, 2019)),
    ("more_than_exists", Y, last(1000), y(2015, 2026)),
    ("only_from", Y, {"from": "2024"}, y(2024, 2026)),
    ("only_to", Y, {"to": "2016"}, y(2015, 2016)),
    ("year_ago", Y, {"from": "now", "shift": -1, "count": 1, "unit": "year"}, ["2025"]),
    ("now", Y, {"from": "now", "to": "now"}, ["2026"]),
    ("now_to_end_quarters", Q, {"from": "now", "count": 1, "unit": "quarter"}, ["2026Q4"]),
    ("same_quarter_year_ago", Q, {"from": "now", "shift": -4, "count": 1, "unit": "quarter"},
     ["2025Q4"]),
    ("shift_year_on_quarters", Q, {"from": "now", "shift": -1, "unit": "year", "to": "now"},
     ["2025Q4", "2026Q1", "2026Q2", "2026Q3", "2026Q4"]),
    ("last5_years_quarters", Q, last(5), [k for k in (p.key for p in Q.points) if k >= "2032"]),
    ("last4_quarters", Q, last(4, "quarter"), ["2035Q4", "2036Q1", "2036Q2", "2036Q3"]),
    ("first_year_partial", Q, {"from": "start", "count": 1, "unit": "year"}, ["2015Q4"]),
    ("year_key_on_quarters", Q, {"from": "2019", "to": "2019"},
     ["2019Q1", "2019Q2", "2019Q3", "2019Q4"]),
    ("all_q4", quarters(2020, 1, 12), {"part_of_year": "Q4"}, ["2020Q4", "2021Q4", "2022Q4"]),
    ("h1", quarters(2020, 1, 8), {"part_of_year": "H1"}, ["2020Q1", "2020Q2", "2021Q1", "2021Q2"]),
    ("last_two_q4", Q, {"from": "end", "count": 2, "direction": "back", "unit": "value",
                        "part_of_year": "Q4"}, ["2034Q4", "2035Q4"]),
    ("half_on_quarters", quarters(2024, 1, 8), last(1, "half"), ["2025Q3", "2025Q4"]),
    ("months_last_quarter", M, last(1, "quarter"), ["2026-04", "2026-05", "2026-06"]),
    ("month_part", M, {"part_of_year": 2}, ["2024-02", "2025-02", "2026-02"]),
    ("months_now_ended", M, {"from": "now", "to": "now"}, ["2026-06"]),
    ("leap_february", D, {"from": "2024-02-29", "to": "2024-03-31"},
     ["2024-02-29", "2024-03-31"]),
    ("dates_year", D, {"from": "2024", "to": "2024"}, ["2024-02-29", "2024-03-31", "2024-06-30"]),
    ("dates_now", D, {"from": "now", "to": "now"}, ["2024-06-30"]),
    ("model_quarters", MQ, last(2, "quarter"), ["Q15", "Q16"]),
    ("model_quarter_keys", MQ, {"from": "Q2", "to": "Q3"}, ["Q2", "Q3"]),
    ("single_point", years(2020, 2020), last(5), ["2020"]),
    ("all_none_keeps_periods", years(2020, 2022, [None] * 3), None, y(2020, 2022)),
    ("holes_filled_only", DEBT, {"filled_only": True}, y(2015, 2022) + ["2024"]),
    ("last_values", DEBT, last(2, "value"), ["2022", "2024"]),
    ("peak_to_end", DEBT, {"from": {"at": "max"}, "to": "end"}, y(2018, 2024)),
    ("peak_to_repaid", DEBT,
     {"from": {"at": "max"}, "to": {"at": "first_where", "op": "=", "value": 0}}, y(2018, 2021)),
    ("since_debt_zero", DEBT, {"from": {"at": "last_nonzero"}}, y(2020, 2024)),
    ("first_nonzero", DEBT, {"from": {"at": "first_nonzero"}, "count": 2, "direction": "forward",
                             "unit": "year"}, y(2016, 2017)),
    ("min_tie_first", DEBT, {"from": {"at": "min"}, "to": {"at": "min"}}, ["2015"]),
    ("where_below", DEBT, {"where": {"op": "<", "value": 200}}, ["2015", "2016", "2021", "2022",
                                                                  "2024"]),
    ("where_and_window", DEBT, {**last(4), "where": {"op": ">=", "value": "0"}}, ["2021", "2022",
                                                                                  "2024"]),
]


@pytest.mark.parametrize("name,series,period,expected", CASES, ids=[c[0] for c in CASES])
def test_resolve(name, series, period, expected):
    result = resolve(period, series, TODAY)
    assert list(result.keys) == expected
    assert result.read


def test_anchor_is_the_previous_answer_period():
    got = resolve({"from": "anchor", "count": 2, "direction": "back", "unit": "year",
                   "exclusive": True}, Y, TODAY, anchor=("2020", "2022"))
    assert got.keys == ("2018", "2019")
    assert resolve({"from": "anchor", "to": "anchor"}, Y, TODAY, anchor="2020").keys == ("2020",)


def test_notes():
    assert any("2036" in n and "позже" in n for n in resolve(last(5), Q, TODAY).notes)
    assert any("2036" in n and "неполн" in n for n in resolve(last(5), Q, TODAY).notes)
    assert any("1000" in n and "12" in n for n in resolve(last(1000), Y, TODAY).notes)
    assert resolve(last(5), Y, TODAY).read == "2022-2026, последние 5 лет ряда"
    ended = resolve({"from": "now", "to": "now"}, years(2018, 2020), TODAY)
    assert ended.keys == ("2020",) and ended.notes
    ahead = resolve({"from": "now", "to": "now"}, years(2030, 2032, [None, 1, 1]), TODAY)
    assert ahead.keys == ("2031",) and ahead.notes
    absent = resolve({"exclude": ["2050"]}, Y, TODAY)
    assert len(absent.keys) == 12 and any("2050" in n for n in absent.notes)


ERRORS = [
    ("zero", Y, last(0), "bad_period"),
    ("negative", Y, last(-3), "bad_period"),
    ("bool_count", Y, last(True), "bad_period"),
    ("string", Y, "last 5 years", "bad_period"),
    ("nested_list", Y, [["2019"]], "bad_period"),
    ("extra_field", Y, {**last(2), "step": 1}, "bad_period"),
    ("extra_top", Y, {"parts": [last(2)], "sort": "desc"}, "bad_period"),
    ("extra_in_where", Y, {"where": {"op": "<", "value": 1, "of": "x"}}, "bad_period"),
    ("empty_dict", Y, {}, "bad_period"),
    ("empty_parts", Y, {"parts": []}, "bad_period"),
    ("parts_and_fields", Y, {"parts": [last(2)], "count": 2}, "bad_period"),
    ("to_and_count", Y, {**last(2), "to": "end"}, "bad_period"),
    ("empty_unit", Y, {"from": "end", "count": 2, "unit": ""}, "bad_period"),
    ("no_direction", Y, {"from": "2020", "count": 2, "unit": "year"}, "bad_period"),
    ("bad_unit", Y, last(2, "decade"), "bad_period"),
    ("bad_op", Y, {"where": {"op": "~", "value": 1}}, "bad_period"),
    ("bad_value", Y, {"where": {"op": "<", "value": "NaN"}}, "bad_period"),
    ("bad_at", Y, {"from": {"at": "peak"}}, "bad_period"),
    ("unknown_key", Y, {"keys": ["2031"]}, "unknown_period"),
    ("unknown_from", Y, {"from": "весна"}, "unknown_period"),
    ("quarters_on_years", Y, last(2, "quarter"), "finer_than_axis"),
    ("q4_on_years", Y, {"part_of_year": "Q4"}, "finer_than_axis"),
    ("month_on_quarters", Q, {"part_of_year": 3}, "finer_than_axis"),
    ("model_now", MQ, {"from": "now"}, "no_calendar"),
    ("model_year", MQ, last(2), "no_calendar"),
    ("outside", Y, {"from": "2030", "to": "2031"}, "empty_period"),
    ("reversed", Y, {"from": "2022", "to": "2019"}, "empty_period"),
    ("nothing_matches", Y, {"where": {"op": ">", "value": 999}}, "empty_period"),
    ("no_values_at", years(2020, 2022, [None] * 3), {"from": {"at": "max"}}, "empty_period"),
    ("all_excluded", Y, {"exclude": [last(50)]}, "empty_period"),
    ("no_anchor", Y, {"from": "anchor"}, "no_anchor"),
    ("no_points", make([], []), None, "empty_period"),
]


@pytest.mark.parametrize("name,series,period,code", ERRORS, ids=[c[0] for c in ERRORS])
def test_errors(name, series, period, code):
    with pytest.raises(ToolError) as error:
        resolve(period, series, TODAY)
    assert error.value.code == code, error.value.message


def test_unknown_key_lists_nearest():
    with pytest.raises(ToolError) as error:
        resolve({"keys": ["2031"]}, Y, TODAY)
    assert "2026" in error.value.message


# конец квартала, «переехавший» на первые числа следующего месяца
DRIFT = make(
    ["2018-12-31", "2019-04-02", "2019-07-02", "2019-10-02", "2020-01-01", "2020-04-02"],
    grain=None,
)


def test_period_end_dates_that_spill_into_next_month():
    got = resolve({"from": "2019", "to": "2019"}, DRIFT, TODAY)
    assert got.keys == ("2019-04-02", "2019-07-02", "2019-10-02", "2020-01-01")
    last = resolve(last_(1, "quarter"), DRIFT, TODAY)
    assert last.keys == ("2020-04-02",) and not any("неполн" in n for n in last.notes)


def test_dates_of_period_starts_are_not_moved():
    starts = make(["2019-01-01", "2019-04-01", "2019-07-01", "2019-10-01"], grain=None)
    assert resolve({"from": "2019", "to": "2019"}, starts, TODAY).keys == tuple(
        p.key for p in starts.points
    )


def last_(n, unit):
    return {"from": "end", "count": n, "direction": "back", "unit": unit}


@pytest.mark.parametrize("bad", [["<"], {"a": 1}, 5, None])
def test_wrong_types_are_tool_errors(bad):
    for period in ({"where": {"op": bad, "value": 1}}, {"from": {"at": bad}},
                   {"keys": [bad]}, {"from": "end", "count": 2, "unit": bad or ""}):
        with pytest.raises(ToolError):
            resolve(period, Y, TODAY)


NO_UNIT = [
    ("year_axis", Y, {"from": "now", "count": 1}, ["2026"], "текущий период"),
    ("quarter_axis", Q, {"from": "end", "count": 2, "direction": "back"},
     ["2036Q2", "2036Q3"], "последние 2 квартала ряда"),
    ("month_shift", M, {"from": "end", "shift": -2, "count": 1}, ["2026-04"],
     "2 месяца назад от конца ряда"),
    ("model", MQ, {"from": "end", "count": 2, "direction": "back"}, ["Q15", "Q16"], "квартала"),
    ("dates", D, {"from": "end", "count": 2, "direction": "back"},
     ["2024-03-31", "2024-06-30"], "последние 2 точки ряда"),
    ("dates_shift", D, {"from": "end", "shift": -1, "count": 1}, ["2024-03-31"],
     "точку назад от конца ряда"),
]


@pytest.mark.parametrize(
    "name,series,period,keys,words", NO_UNIT, ids=[c[0] for c in NO_UNIT]
)
def test_no_unit_means_axis_step(name, series, period, keys, words):
    got = resolve(period, series, TODAY)
    assert list(got.keys) == keys
    assert words in got.read


# «Последние N» у ряда с прогнозом - от конца ряда, а вариант до сегодняшнего дня назван рядом.
OTHER_END = [
    ("years_of_quarters", Q, last(5), "2022Q1-2026Q4"),
    ("quarters", Q, last(4, "quarter"), "2026Q1-2026Q4"),
    ("values", Q, last(3, "value"), "2026Q2-2026Q4"),
    ("one", years(2020, 2030), last(1), "2026"),
    ("in_parts", years(2020, 2030), {"parts": [last(2)]}, "2025-2026"),
    ("no_unit", years(2020, 2030), {"count": 3, "direction": "back"}, "2024-2026"),
    ("dates", make(["2025-12-31", "2026-06-30", "2027-06-30", "2028-06-30"], grain=None),
     {"from": "end", "count": 2, "direction": "back"}, "2025-12-31 по 2026-06-30"),
    ("where", years(2020, 2030), {**last(3), "where": {"op": "!=", "value": 6}}, "2024, 2026"),
]


@pytest.mark.parametrize("name,series,period,keys", OTHER_END, ids=[c[0] for c in OTHER_END])
def test_last_n_past_today_names_the_other_reading(name, series, period, keys):
    got = resolve(period, series, TODAY)
    assert got.keys[-1] == series.points[-1].key
    note = next(n for n in got.notes if n.endswith(f"сегодняшнего дня, это {keys}"))
    assert f"{shown(got.keys, range(len(got.keys)))}: «последние»" in note


@pytest.mark.parametrize("series,period", [
    (Y, last(5)),
    (years(2010, 2020), last(5)),
    (years(2030, 2036), last(2)),
    (MQ, {"from": "end", "count": 2, "direction": "back"}),
    (Q, {"from": "now", "count": 5, "direction": "back", "unit": "year"}),
    (Q, {"from": "start", "count": 5, "unit": "year"}),
    (Q, {**last(2), "exclusive": True}),
    (Q, None),
    # «Последние N» здесь лишь кусок отбора: советовать строить ответ на нём нельзя.
    (years(2020, 2030), {"exclude": [last(2)]}),
    (years(2020, 2030), {"parts": [last(5)], "exclude": ["2030", "2029"]}),
    (years(2020, 2030), {"parts": [last(2), {"from": "start", "count": 2, "unit": "year"}]}),
])
def test_one_reading_needs_no_note(series, period):
    assert not [n for n in resolve(period, series, TODAY).notes if "дня, это" in n]


PHRASES = [
    (None, "весь ряд"),
    ({"from": "start", "to": "end"}, "весь ряд"),
    ({"from": "start"}, "весь ряд"),
    ({"to": "end"}, "весь ряд"),
    ({"from": "2018"}, "с 2018 до конца ряда"),
    ({"to": "2018"}, "с начала ряда по 2018"),
    ({"from": "2018", "to": "2020"}, "с 2018 по 2020"),
    ({"from": "2018", "to": "now"}, "с 2018 до текущего периода"),
    ({"from": "now", "to": "now"}, "текущий период"),
    ({"from": "end", "to": "end"}, "конец ряда"),
    ({"from": "start", "to": "start"}, "начало ряда"),
    ({"from": "2019", "to": "2019"}, "2019"),
    ({"from": "now", "shift": -1, "count": 1, "unit": "year"}, "год назад от текущего периода"),
    ({"from": "now", "shift": -3, "count": 1}, "3 года назад от текущего периода"),
    ({"from": "2018", "shift": 1, "count": 1}, "год вперёд от 2018"),
    ({"from": "now", "shift": 0, "count": 1}, "текущий период"),
    ({"from": "now", "shift": -1}, "с 2025 до конца ряда; начало - год назад от текущего периода"),
    ({"from": "now", "shift": -2, "to": "now"},
     "с 2024 до текущего периода; начало - 2 года назад от текущего периода"),
    ({"from": "now", "shift": -1, "count": 3, "direction": "back"},
     "3 года назад от 2025; точка отсчёта - год назад от текущего периода"),
    ({"from": "end", "count": 1}, "последний год ряда"),
    ({"from": "start", "count": 1}, "первый год ряда"),
    ({"from": "end", "count": 5, "direction": "back"}, "последние 5 лет ряда"),
    ({"from": "2020", "count": 1}, "2020"),
    ({"from": "2020", "count": 1, "direction": "forward", "exclusive": True},
     "год вперёд от 2020 (не включая)"),
    ({"from": "2020", "count": 5, "direction": "forward", "exclusive": True},
     "5 лет вперёд от 2020 (не включая)"),
    ({"exclude": ["2020", "end"]}, "весь ряд; кроме 2020, конца ряда"),
    ({"exclude": [{"from": "end", "count": 2, "direction": "back"}]},
     "весь ряд; без части: последние 2 года ряда"),
    ({"filled_only": False}, "весь ряд"),
]


@pytest.mark.parametrize("period,words", PHRASES)
def test_read_is_russian(period, words):
    assert resolve(period, Y, TODAY).read.split(", ", 1)[1].endswith(words)


def test_read_has_no_broken_cases():
    refs = [None, "start", "end", "now", "anchor", "2018", "2022", {"at": "max"}]
    periods = [case[2] for case in CASES]
    for start in refs:
        for end in refs:
            for shift in (None, -1, 2):
                periods.append({"from": start, "to": end, "shift": shift})
            for direction in ("back", "forward"):
                for count in (1, 3):
                    periods.append({"from": start, "count": count, "direction": direction,
                                    "shift": -1 if end else None})
    seen = 0
    for series in (Y, Q):
        for period in periods:
            try:
                read = resolve(period, series, TODAY, anchor="2020").read
            except ToolError:
                continue
            seen += 1
            for broken in ("по конца", "по начала", "сдвигом", "с с ", ", ;"):
                assert broken not in read, (period, read)
            assert not read.endswith(", "), period
    assert seen > 200


def test_read_for_year_block_on_quarters():
    got = resolve({"from": "now", "count": 1, "unit": "year"}, Q, TODAY)
    assert got.read.endswith("год, в который входит текущий период")
