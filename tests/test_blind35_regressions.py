import pytest

from finance_context_agent.parts import slot_values
from finance_context_agent.periods import question_with_periods
from tests.fakes import observation
from tests.test_compare_rows import JOB, ORIGIN, QUESTION, REPAYMENT, _book, _graph, _why
from tests.test_period_ask import PROJECT, Y40, _pick
from tests.test_period_ask import _ask as metric_ask
from tests.test_router import _ask


async def test_comparison_respects_an_explicit_period():
    parser = _book("30", "50")
    parser.observations[(JOB, ORIGIN)].append(
        observation(ORIGIN, "2028", "60", "E27", label="Cash available for sweep"),
    )
    parser.observations[(JOB, REPAYMENT)].append(
        observation(REPAYMENT, "2028", "40", "E49", label="Repayment"),
    )
    snap = await _ask(_graph(_why(), parser), QUESTION[:-1] + " в 2028?")
    assert "| 2028 | 60 | 40 |" in snap.values["draft"]
    assert "| 2027 |" not in snap.values["draft"]


async def test_comparison_does_not_replace_an_absent_period_with_a_different_one():
    snap = await _ask(_graph(_why(), _book()), QUESTION[:-1] + " в 2029?")
    assert "| 2027 |" not in snap.values["draft"]
    assert "period_absent:2029" in snap.values["gaps"]
    assert snap.values["satisfactory"] is False


@pytest.mark.parametrize(
    ("threshold", "first", "second"),
    [("200", 150, 250), ("2000", 1500, 2500), ("2 000", 1500, 2500)],
)
async def test_a_numeric_threshold_is_neither_a_period_nor_a_partial_number(
    threshold, first, second
):
    snap, _ = await metric_ask(
        {"2025": first, "2026": second},
        f"В какие годы DSCR ниже {threshold}?",
    )
    assert "2025 —" in snap.values["draft"], (snap.values["draft"], snap.values["gaps"])
    assert not any(str(g).startswith("period_absent") for g in snap.values["gaps"])


async def test_a_range_in_a_workbook_filename_is_not_validated_as_a_requested_range():
    snap, _ = await metric_ask({"2026": 2.0}, "Покажи DSCR из 2030-2026.xlsx")
    assert "period_range_invalid:2030-2026" not in snap.values["gaps"]
    assert "2026" in snap.values["draft"]


async def test_an_aggregate_preserves_the_truncated_range_gap():
    plain, _ = await metric_ask(
        Y40,
        "DSCR за первые 40 лет эксплуатации",
        axes=PROJECT,
        anchor=_pick(PROJECT, "flag_first:operation"),
    )
    average, _ = await metric_ask(
        Y40,
        "Средний DSCR за первые 40 лет эксплуатации",
        axes=PROJECT,
        anchor=_pick(PROJECT, "flag_first:operation"),
    )
    assert any(g.startswith("period_offset_truncated") for g in plain.values["gaps"])
    assert any(g.startswith("period_offset_truncated") for g in average.values["gaps"]), (
        average.values["draft"],
        average.values["gaps"],
        average.values["satisfactory"],
    )


async def test_numeric_threshold_keeps_an_independent_year():
    snap, _ = await metric_ask(
        {"2025": 1500, "2026": 2500},
        "DSCR ниже 2 000 в 2025 году?",
    )
    assert "2025 —" in snap.values["draft"]
    assert "| 2026 |" not in snap.values["draft"]
    assert not snap.values["gaps"]


async def test_an_explicit_descending_range_is_still_rejected():
    snap, _ = await metric_ask({"2026": 2.0}, "Покажи DSCR за 2030-2026")
    assert "period_range_invalid:2030-2026" in snap.values["gaps"]

def test_condition_threshold_is_not_rewritten_as_a_shared_period():
    question = "DSCR ниже 2000 за 2025"
    periods, _books, _unknown = slot_values(question, [], [], [])
    assert [period.text for period in periods] == ["2025"]
    rewritten = question_with_periods(question, ["2026"])
    assert "ниже 2000" in rewritten and "2026" in rewritten and "2025" not in rewritten
