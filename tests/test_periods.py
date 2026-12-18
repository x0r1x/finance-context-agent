import pytest

from finance_context_agent.periods import (
    periods_from_question,
    periods_named_in_question,
    resolve_periods,
)
from tests.axes import real_axes
from tests.fakes import year_axes

_PL = [{"id": "P&L!r2", "periods": [{"period_key": "Y1"}, {"period_key": "Y2"}]}]
_Y1_Y10 = [{"id": "forecast", "periods": [{"period_key": "Y1"}, {"period_key": "Y10"}]}]
_Y1_Y2 = [{"id": "forecast", "periods": [{"period_key": "Y1"}, {"period_key": "Y2"}]}]
_Y5_Y10 = [{"id": "forecast", "periods": [{"period_key": "Y5"}, {"period_key": "Y10"}]}]
_ONLY_Y1 = [{"id": "forecast", "periods": [{"period_key": "Y1"}]}]
_CALENDAR_KEY = [{"id": "forecast", "periods": [{"period_key": "2030"}]}]
_BARE = [{"period_key": "Y1"}, {"period_key": "Y5"}]
_TBA = [
    {
        "period_key": "Y1",
        "flags": {"repayment start date": False},
    },
    {
        "period_key": "Y5",
        "flags": {"repayment start date": True, "repayment": True},
    },
]
_PACKT = real_axes("packt")
_SIBLING = [{"id": "P&L!r2", "periods": _BARE}, {"id": "TBA!r2", "periods": _TBA}]


@pytest.mark.parametrize(
    ("wanted", "axes", "axis_ids", "keys", "error"),
    [
        pytest.param(
            [{"year": "2030"}], year_axes(), ["forecast"], ["2030"], None, id="calendar-2030"
        ),
        pytest.param(
            [{"anchor": "flag_first:operation"}], _PACKT, ["Ratios!r3"], ["Y5"], None,
            id="first-operational-anchor",
        ),
        pytest.param(
            [{"anchor": "flag_all:construction"}], _PACKT, ["Ratios!r3"],
            ["Y1", "Y2", "Y3", "Y4"], None, id="flag-all-is-the-flagged-periods",
        ),
        pytest.param(
            [{"phase_year": 1}], year_axes(), ["forecast"], [], "none", id="phase-field-is-gone"
        ),
        pytest.param(
            [{"flag": "repayment"}], year_axes(), ["forecast"], ["R1"], None, id="repayment-flag"
        ),
        pytest.param(
            ["год погашения"], year_axes(), ["forecast"], ["R1"], None, id="repayment-phrase"
        ),
        pytest.param(
            [{"period_key": "missing"}], year_axes(), ["forecast"], [], "none", id="missing-key"
        ),
        pytest.param([{"year": "2030"}], year_axes(), ["other"], [], "none", id="other-axis"),
        pytest.param([], year_axes(), ["forecast"], [], None, id="empty-request"),
        pytest.param(
            [{"year": "Y1", "flag": "relevant"}],
            _PL,
            ["P&L!r2"],
            ["Y1"],
            None,
            id="unknown-flag-keeps-year",
        ),
        pytest.param(
            [{"year": "Y1", "period_key": "", "flag": ""}],
            _PL,
            ["P&L!r2"],
            ["Y1"],
            None,
            id="blank-fields",
        ),
        pytest.param([{"flag": "relevant"}], _PL, ["P&L!r2"], [], "none", id="unknown-flag-only"),
        pytest.param(
            [{"period_key": ""}, {"period_key": "Y10"}],
            _Y5_Y10,
            ["forecast"],
            ["Y10"],
            None,
            id="blank-spec-keeps-next",
        ),
        pytest.param(
            [{"anchor": "flag_first:construction"}], _PACKT, ["Ratios!r3"], ["Y1"], None,
            id="construction-is-not-first-operation",
        ),
        pytest.param(
            [{"anchor": "flag_first:repayment start date"}],
            _SIBLING,
            ["P&L!r2"],
            ["Y5"],
            None,
            id="sibling-repayment",
        ),
        pytest.param(
            [{"year": "2030"}], _ONLY_Y1, ["forecast"], [], "none", id="calendar-not-on-axis"
        ),
        pytest.param([{"year": "2030"}], _CALENDAR_KEY, [], [], "none", id="empty-axis-ids"),
        pytest.param(
            [{"year": "2030"}, {"period_key": "Y1"}],
            year_axes(),
            ["forecast"],
            ["2030", "Y1"],
            None,
            id="two-periods-keep-order",
        ),
    ],
)
def test_resolve_periods(wanted, axes, axis_ids, keys, error) -> None:
    found, got = resolve_periods(wanted, axes, axis_ids)
    assert found == keys
    assert got == error


@pytest.mark.parametrize(
    ("read", "question", "axes", "expected"),
    [
        pytest.param(
            periods_named_in_question,
            "Какой EBITDA в Y1?",
            _Y1_Y10,
            [{"period_key": "Y1"}],
            id="named-y1",
        ),
        pytest.param(
            periods_named_in_question,
            "Сравни Y10 и Y1",
            _Y1_Y10,
            [{"period_key": "Y10"}, {"period_key": "Y1"}],
            id="y1-not-inside-y10",
        ),
        pytest.param(
            periods_named_in_question,
            "Какой DSCR в 2030?",
            _Y1_Y2,
            [],
            id="calendar-not-read-from-y-key",
        ),
        pytest.param(
            periods_from_question,
            "Сравни EBITDA в Y5 и в Y10.",
            _Y5_Y10,
            [{"period_key": "Y5"}, {"period_key": "Y10"}],
            id="question-y5-and-y10",
        ),
        pytest.param(
            periods_from_question,
            "Какой EBITDA в 2030?",
            _ONLY_Y1,
            [{"year": "2030"}],
            id="calendar-year-requested",
        ),
    ],
)
def test_periods_read_from_the_question(read, question, axes, expected) -> None:
    assert read(question, axes) == expected


@pytest.mark.parametrize(("question", "excluded", "conflict"), [
    # Точка конца предложения не продолжение числа: 2023 исключён.
    ("Минимум за 2020-2024, кроме 2021 и 2023.", ("2021", "2023"), False),
    ("Минимум за 2020-2024, кроме 2032 и первого года", ("2032", "первого"), False),
    # Хвост списка после «года» не разобран: исключение не применяется молча.
    ("Минимум за 2020-2024, кроме 2022 года и первого", ("2022",), True),
])
def test_an_annual_exclusion_list_is_taken_whole_or_not_at_all(question, excluded, conflict):
    from finance_context_agent.periods import annual_exclusion_scope

    _, selectors, unresolved = annual_exclusion_scope(question)
    assert selectors == excluded
    assert unresolved is conflict
