"""Period evidence is independent of how the planner spells or orders a lookup."""

from types import SimpleNamespace

import pytest

from finance_context_agent.v2.clarification import (
    inspect_before_asking,
    last_direct_cell,
    recovery_finish_matches,
    recovery_result_matches,
)
from finance_context_agent.v2.tools.period_scope import (
    matches_period,
    requested_basis,
    verified_bases,
)

QUARTER = "standalone_quarter"
YTD = "year_to_date"
YEAR = "full_year"


@pytest.mark.parametrize(
    "fragment, expected",
    [
        ("Сколько продали за третий квартал, только не с начала года?", QUARTER),
        ("Сборы за III квартал, не нарастающим итогом.", QUARTER),
        ("Выручка на 30.09.2031 не нарастающим итогом", QUARTER),
        ("Show revenue for 2031Q3, not YTD", QUARTER),
        ("Revenue on 2031-09-30 not year-to-date", QUARTER),
        ("Выручка с начала года за 2031Q3", YTD),
        ("«Продажи» нарастающим итогом", YTD),
        ("Выручка за 2031Q3 (нарастающий итог)", YTD),
        ("Выручка за 2031Q3 нараст. итог", YTD),
        ("Поступления за 2031Q3 не накопленным итогом", QUARTER),
        ("Show YTD sales for 2031Q3", YTD),
        ("Продажи за весь год", YEAR),
        ("Full-year sales", YEAR),
        ("Покажи «Сборы нарастающим итогом» за 2031Q3.", None),
        ('Show "YTD sales" on 2031-09-30', None),
        ("Сборы за 2031Q3. Гарантии нарастающим итогом.", "unsupported"),
        ("«Сборы» за 2031Q3, «Гарантии» нарастающим итогом.", "unsupported"),
        ("Revenue for 2031Q3, costs YTD", "unsupported"),
        ("Revenue on 2031-09-30, YTD", YTD),
        ("Revenue for 2031Q3 and YTD expenses", "unsupported"),
        ("Выручка за год не нарастающим итогом", "unsupported"),
        ("Sales for Q3 not YTD or YTD", "unsupported"),
    ],
)
def test_requested_basis_is_local(fragment, expected):
    assert requested_basis(fragment) == expected


def point(key, start=None, end=None):
    return {
        "period_id": key,
        "timeline": {"axis_id": "dates", "start_date": start, "end_date": end},
    }


@pytest.mark.parametrize(
    "key, start, end, expected",
    [
        ("2031Q1", "2031-01-01", "2031-03-31", [QUARTER, YTD]),
        ("2031-09-30", "2031-07-01", "2031-09-30", [QUARTER]),
        ("2031-09-30", "2031-01-01", "2031-09-30", [YTD]),
        ("2031Q4", "2031-01-01", "2031-12-31", [YTD]),
        ("2031", "2031-01-01", "2031-12-31", [YEAR]),
        ("2031", "2031-10-01", "2031-12-31", []),
        ("2031Q2", "2031-07-01", "2031-09-30", []),
        ("2031Q3", "2031-08-01", "2031-09-30", []),
        ("2031-09-30", None, "2031-09-30", []),
        ("2031-09-30", "2031-07-01", "2031-09-29", []),
        ("value-f", "2031-01-01", "2031-12-31", []),
    ],
)
def test_verified_intervals(key, start, end, expected):
    assert verified_bases(point(key, start, end)) == expected


def test_alias_requires_the_dates_and_granularity_of_the_requested_key():
    axis = {"period_key": "2031Q3", "start_date": "2031-07-01", "end_date": "2031-09-30"}
    assert matches_period("2031-09-30", axis)
    assert matches_period("2031Q3", point("2031-09-30", "2031-01-01", "2031-09-30"))
    assert matches_period("2031", point("2031-12-31", "2031-01-01", "2031-12-31"))
    assert matches_period("2031q3", point("2031Q3"))
    assert not matches_period("2031Q3", point("2031-09-30"))
    assert not matches_period("2031Q3", point("2031-09-30", "2031-09-01", "2031-09-30"))
    assert not matches_period("2031", point("2031-12-31", "2031-10-01", "2031-12-31"))
    assert not matches_period("2031Q4", point("2031", "2031-01-01", "2031-12-31"))
    assert not matches_period("2031", point("value-f", "2031-01-01", "2031-12-31"))
    assert not matches_period("2031Q3", axis | {"end_date": "2032-09-30"})
    assert not matches_period("2031-09-31", point("2031-09-31"))


def previous():
    source = point("2031-12-31", "2031-10-01", "2031-12-31") | {
        "job_id": "j",
        "snapshot": "s",
        "sheet": "Отчёт",
        "label": "Продажи",
        "row_key": "sales",
        "cell": "F18",
        "scenario": "actual",
        "phase": "historical",
        "perimeter": "group",
        "report": "pnl",
    }
    return source


@pytest.mark.parametrize(
    "question, wanted",
    [
        ("А за следующий квартал?", "2032Q1"),
        ("А на 31.03.2032?", "2032-03-31"),
        ("And for 2032-03-31?", "2032-03-31"),
        ("А на 31.04.2032?", None),
        ("А за следующий год?", None),
        ("А за 2032-03-31 на другом листе?", None),
    ],
)
def test_follow_up_of_an_iso_period(question, wanted):
    ctx = SimpleNamespace(job_id="j", state={"fcb_etag": "s"}, question=question)
    state = {"last_direct_cell": previous() | {"basis": QUARTER}, "budget": 0}
    tools = SimpleNamespace(handlers={"read_table"})
    hint = inspect_before_asking(state, ctx, "sheet", 6, tools)
    assert (hint or {}).get("wanted_period") == wanted


def test_period_recovery_keeps_subject_and_checks_the_fresh_interval_twice():
    hint = {
        "phase": "period_read",
        "previous_cell": previous() | {"basis": None},
        "wanted_period": "2032Q2",
    }
    parts = SimpleNamespace(parts=[SimpleNamespace(refs=["f"])])
    fresh = previous() | point("2032-06-30", "2032-04-01", "2032-06-30") | {"cell": "D18"}
    for override in [
        {},
        {"phase": "forecast"},
        {"perimeter": "standalone"},
        {"report": "cash_flow"},
        {"scenario": "plan"},
        point("2032Q2", "2032-01-01", "2032-06-30"),
        point("2032Q2", "2032-07-01", "2032-09-30"),
    ]:
        fact = {"direct_read": True, "period_unique": True, "citations": [fresh | override]}
        out = {"status": "ok", "facts": [fact]}
        assert recovery_result_matches(hint, out) == (not override)
        assert recovery_finish_matches(hint, parts, {"f": fact}) == (not override)


def test_negative_constraint_survives_only_a_verified_previous_quarter():
    from finance_context_agent.v2.focus import source_scope

    def recover(source):
        fact = {
            "direct_read": True,
            "quote": "Продажи за 2031Q4 не нарастающим итогом",
            "sources": [source_scope(source)],
        }
        chat = {"satisfactory": True, "citations": [source]}
        mem = {"fcb_etag": "s", "focus": [{"job": "j", "etag": "s", "ordered": [fact]}]}
        return last_direct_cell(chat, mem, "j")

    assert recover(previous())["basis"] == QUARTER
    assert recover(previous() | point("2031-12-31", "2031-01-01", "2031-12-31")) is None
