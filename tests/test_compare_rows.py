"""Шаг 9 фазы 6в: «Почему A меньше B» про две строки книги.

Трассы строк — настоящая halyard (``tests/test_why_direction.py``): A — «Cash available for sweep»,
B — «Repayment». Значения обеих строк, разница (``calculate``), общие входы и входы, которых нет у
другой строки, — по данным трассы; причин, которых в данных нет, ответ не выдумывает.
"""

from __future__ import annotations

import logging

import pytest

from tests.fakes import observation
from tests.test_router import _ask
from tests.test_why_direction import (
    JOB,
    ORIGIN,
    _cell,
    _graph,
    _parser,
    _small_trace,
    _why,
)

REPAYMENT = "Model|49|Model!r1"
CLOSING = "Model|38|Model!r1"
QUESTION = "Почему Cash available for sweep меньше Repayment?"


@pytest.fixture(autouse=True)
def _capture(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.INFO, logger="finance_context_agent")


def _book(a: str = "29.8", b: str = "45.5"):
    parser = _parser()
    parser.observations[(JOB, ORIGIN)] = [
        observation(ORIGIN, "2027", a, "D27", label="Cash available for sweep")
    ]
    parser.observations[(JOB, REPAYMENT)] = [
        observation(REPAYMENT, "2027", b, "D49", label="Repayment")
    ]
    document = _small_trace(
        [
            _cell("Model!D49", REPAYMENT, 0, "calculated"),
            _cell("Assumptions!C11", "Assumptions|11|Assumptions!r1", 1, "input"),
            _cell("Model!D38", CLOSING, 1, "calculated"),
        ],
        [
            {"source": "Model!D49", "target": "Assumptions!C11", "kind": "cross_sheet"},
            {"source": "Model!D49", "target": "Model!D38", "kind": "cross_sheet"},
        ],
    )
    document["origin"] = REPAYMENT
    parser.direction_traces[(JOB, REPAYMENT, "precedents")] = document
    return parser


async def test_two_rows_are_compared_by_value_difference_and_trace(
    caplog: pytest.LogCaptureFixture,
) -> None:
    snap = await _ask(_graph(_why(), _book()), QUESTION)
    text = snap.values["draft"]
    assert "| 2027 | 29.8 | 45.5 | 15.70 |" in text
    assert "«Cash available for sweep» меньше «Repayment» на 15.70 (2027)." in text
    # Данные трасс обеих строк: общий вход и вход только у одной.
    assert "Общие входы: Excess cash flow sweep." in text
    assert "Только у «Repayment»: Closing balance." in text
    # Настоящая трасса halyard глубины 2 не раскрыла часть узлов: ответ говорит об этом.
    assert "Обход входов «Cash available for sweep» неполный" in text
    assert "compare_rows:trace_partial" in snap.values["gaps"]
    assert not [gap for gap in snap.values["gaps"] if "premise" in gap or "no_" in gap]
    assert "compare rows periods=1 shared_inputs=1" in [r.getMessage() for r in caplog.records]


async def test_truncated_values_keep_the_comparison_with_a_warning() -> None:
    parser = _book()
    parser.force_truncated = True
    snap = await _ask(_graph(_why(), parser), QUESTION)
    assert "| 2027 | 29.8 | 45.5 | 15.70 |" in snap.values["draft"]
    assert "Показана только часть интервала." in snap.values["draft"]
    assert "compare_rows:truncated" in snap.values["gaps"]
    assert len(parser.observation_calls) == 2


async def test_a_conflict_on_either_side_excludes_only_that_period() -> None:
    parser = _book()
    parser.observations[JOB, REPAYMENT].append(observation(REPAYMENT, "2027", "99", "E49"))
    for key, value, cell in [(ORIGIN, "0", "F27"), (REPAYMENT, "12", "F49")]:
        parser.observations[JOB, key].extend([observation(key, "2028", value, cell)] * 2)
    snap = await _ask(_graph(_why(), parser), QUESTION)
    assert "| 2027 |" not in snap.values["draft"]
    assert snap.values["draft"].count("| 2028 | 0 | 12 | 12.00 |") == 1
    assert f"period_conflict:{REPAYMENT}:2027" in snap.values["gaps"]


@pytest.mark.parametrize(
    ("key", "cell", "period", "when"),
    [
        (REPAYMENT, "E49", "2027", "за 2027"),
        (ORIGIN, "E27", "2027Q4", "на конец 2027 года"),
    ],
)
async def test_requested_conflict_is_not_reported_as_absent(
    key: str, cell: str, period: str, when: str,
) -> None:
    parser = _book()
    parser.axes = [{"id": "forecast", "periods": [{"period_key": period}]}]
    for row in (ORIGIN, REPAYMENT):
        parser.observations[JOB, row][0]["period_id"] = period
    parser.observations[JOB, key].append(observation(key, period, "99", cell))
    snap = await _ask(_graph(_why(), parser), QUESTION[:-1] + f" {when}?")
    text = snap.values["draft"]
    assert f"за {period}: получены разные значения" in text
    assert f"period_conflict:{key}:{period}" in snap.values["gaps"]
    assert f"| {period} |" not in text
    assert "Нет значений обеих строк" not in text
    assert not any(gap.startswith("period_absent:") for gap in snap.values["gaps"])


async def test_requested_conflict_keeps_other_comparisons_and_real_absences() -> None:
    parser = _book()
    parser.observations[JOB, ORIGIN].append(observation(ORIGIN, "2027", "99", "E27"))
    for key, value, cell in [(ORIGIN, "0", "F27"), (REPAYMENT, "12", "F49")]:
        parser.observations[JOB, key].append(observation(key, "2028", value, cell))
    snap = await _ask(_graph(_why(), parser), QUESTION[:-1] + " за 2027, 2028 и 2029?")
    text = snap.values["draft"]
    assert "| 2028 | 0 | 12 | 12.00 |" in text
    assert "| 2027 |" not in text
    assert "Нет значений обеих строк за: 2029." in text
    assert f"period_conflict:{ORIGIN}:2027" in snap.values["gaps"]
    assert [gap for gap in snap.values["gaps"] if gap.startswith("period_absent:")] == [
        "period_absent:2029"
    ]


async def test_conflicts_outside_the_requested_comparison_are_not_reported() -> None:
    parser = _book()
    parser.observations[JOB, REPAYMENT].extend([
        observation(REPAYMENT, "2028", value, cell)
        for value, cell in [("70", "F49"), ("90", "G49")]
    ])
    snap = await _ask(_graph(_why(), parser), QUESTION[:-1] + " за 2027?")
    assert "| 2027 | 29.8 | 45.5 | 15.70 |" in snap.values["draft"]
    assert "2028" not in snap.values["draft"]
    assert not any(gap.startswith("period_conflict:") for gap in snap.values["gaps"])


async def test_the_premise_is_checked_against_the_values() -> None:
    snap = await _ask(_graph(_why(), _book("60", "45.5")), QUESTION)
    text = snap.values["draft"]
    assert "не меньше" in text
    assert "«Cash available for sweep» меньше «Repayment» на" not in text


async def test_a_row_without_values_is_named_not_compared() -> None:
    parser = _book()
    parser.observations[(JOB, REPAYMENT)] = []
    snap = await _ask(_graph(_why(), parser), QUESTION)
    assert "значений нет" in snap.values["draft"]
    assert "compare_rows:no_values" in snap.values["gaps"]
    assert snap.values["satisfactory"] is False


async def test_no_common_period_is_named_not_compared() -> None:
    parser = _book()
    parser.observations[(JOB, REPAYMENT)] = [
        observation(REPAYMENT, "2030", "45.5", "H49", label="Repayment")
    ]
    snap = await _ask(_graph(_why(), parser), QUESTION)
    assert "Общих периодов у этих строк нет" in snap.values["draft"]
    assert "compare_rows:no_common_period" in snap.values["gaps"]


async def test_a_plain_why_about_one_row_is_not_a_comparison() -> None:
    from tests.test_why_direction import _direction

    ranker = _why().push_answers(_direction("precedents", 0.9))
    snap = await _ask(_graph(ranker, _book()), "Почему Cash available for sweep такой маленький?")
    assert "| Период |" not in snap.values["draft"] or "Repayment" not in snap.values["draft"]
    assert "compare_rows" not in " ".join(snap.values["gaps"])
