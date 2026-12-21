"""Сквозные доказательства календаря и исключений в числовых ответах по строке."""
from __future__ import annotations

import pytest

from tests.test_bound_row_commands_api import _chat, _ranker, _series


@pytest.mark.parametrize("router", [False, True])
@pytest.mark.parametrize("question", [
    "В каком квартале 2031 года Чистая прибыль была максимальной?",
    "За какой период Чистая прибыль достигла минимума?",
])
async def test_quarter_axis_is_not_proof_of_quarterly_quantity(router, question):
    parser = _series([f"2031Q{n}" for n in range(1, 5)])
    body, answer = await _chat(parser, _ranker(router, "values"), router, question)
    assert not body["satisfactory"]
    assert "row_year_duration_unconfirmed" in body["gaps"]
    assert "максимум —" not in answer and "минимум —" not in answer
    assert not parser.observation_calls and not body["citations"]


@pytest.mark.parametrize("router", [False, True])
@pytest.mark.parametrize(("question", "expected"), [
    ("Чистая прибыль: покажи максимум за 2031–2034 без 2034-го.", ["2031", "2032", "2033"]),
    ("Чистая прибыль: минимум за 2031, 2032, 2033 и 2034, кроме 2031 и 2032 годов.",
     ["2033", "2034"]),
    ("Чистая прибыль за 2031, 2032 и 2034, исключая 2032 год.", ["2031", "2034"]),
    ("Чистая прибыль: покажи минимум за 2031–2034, кроме первого года.", ["2032", "2033", "2034"]),
    ("Чистая прибыль: максимум за 2031–2034, кроме 2031 и 2033–2034.", ["2032"]),
])
async def test_excluded_years_are_not_reads_or_results(router, question, expected):
    parser = _series(["2031", "2032", "2033", "2034"])
    body, answer = await _chat(parser, _ranker(router, "values"), router, question)
    assert body["satisfactory"] is True, body
    assert [key for call in parser.observation_calls for key in call["period_ids"]] == expected
    assert {citation["period_id"] for citation in body["citations"]} == set(expected)
    excluded = {"2031", "2032", "2033", "2034"} - set(expected)
    assert all(f"| {key} |" not in answer for key in excluded)


@pytest.mark.parametrize("router", [False, True])
async def test_an_excluded_missing_year_is_not_required_for_completion(router):
    parser = _series(["2031", "2033", "2034"])
    body, answer = await _chat(
        parser, _ranker(router, "values"), router,
        "Чистая прибыль: покажи минимум с 2031 по 2034, за исключением 2032-го.",
    )
    assert body["satisfactory"] is True, body
    assert "минимум — 100" in answer and "2032" not in answer
    assert [key for call in parser.observation_calls for key in call["period_ids"]] == [
        "2031", "2033", "2034",
    ]


@pytest.mark.parametrize("router", [False, True])
async def test_excluding_whole_window_does_not_read_another_year(router):
    parser = _series(["2031", "2032", "2033"])
    body, answer = await _chat(
        parser, _ranker(router, "values"), router,
        "Чистая прибыль: покажи минимум за 2032, кроме 2032.",
    )
    assert not body["satisfactory"]
    assert "period_exclusion_not_applied" in body["gaps"]
    assert "минимум —" not in answer and not body["citations"] and not parser.observation_calls


@pytest.mark.parametrize("router", [False, True])
@pytest.mark.parametrize("absent", ["axis", "observation"])
async def test_partial_window_has_no_proxy_table(router, absent):
    parser = _series(["2031", "2032", "2033"])
    parser.observations[("job-1", "np")].pop(1)
    if absent == "axis":
        parser.axes[0]["periods"].pop(1)
    body, answer = await _chat(
        parser, _ranker(router, "values"), router,
        "Чистая прибыль: максимум за 2031, 2032 и 2033, только за полный набор.",
    )
    assert not body["satisfactory"]
    assert "aggregate_window_incomplete" in body["gaps"]
    assert "максимум —" not in answer and "|" not in answer and not body["citations"]


@pytest.mark.parametrize("router", [False, True])
async def test_explicit_noncontinuous_year_list_is_not_expanded_or_dropped(router):
    parser = _series(["2031", "2032", "2033", "2034"])
    ranker = _ranker(router, "range_min")
    body, answer = await _chat(
        parser, ranker, router,
        "Чистая прибыль за 2031 и 2034: где самая маленькая по величине?",
    )
    assert any("range_min" in menu for menu in ranker.aspects)
    assert body["satisfactory"] is True and "минимум — 100" in answer
    read_periods = [key for call in parser.observation_calls for key in call["period_ids"]]
    assert read_periods == ["2031", "2034"]


@pytest.mark.parametrize("router", [False, True])
async def test_ordinary_quarterly_row_is_not_subject_to_extremum_guard(router):
    parser = _series([f"2031Q{n}" for n in range(1, 5)])
    body, answer = await _chat(
        parser, _ranker(router, "values"), router, "Покажи Чистая прибыль за 2031Q2.",
    )
    assert body["satisfactory"] is True and "| 2031Q2 | 101 |" in answer


@pytest.mark.parametrize("router", [False, True])
@pytest.mark.parametrize("exclusion", ["без 2031 по 2032", "кроме 2032 или 2033", "без 2032Q3"])
async def test_unresolved_exclusion_does_not_read_an_annual_series(router, exclusion):
    parser = _series(["2031", "2032", "2033", "2034"])
    body, answer = await _chat(
        parser, _ranker(router, "values"), router,
        f"Чистая прибыль: максимум за 2031–2034, {exclusion}.",
    )
    assert not body["satisfactory"]
    assert "period_exclusion_not_applied" in body["gaps"]
    assert "максимум —" not in answer and not body["citations"] and not parser.observation_calls

@pytest.mark.parametrize("router", [False, True])
async def test_quarter_extremum_is_not_answered_with_a_whole_year(router):
    parser = _series(["2030", "2031", "2032"])
    body, answer = await _chat(
        parser, _ranker(router, "values"), router,
        "В каком квартале 2031 года Чистая прибыль была максимальной?",
    )
    assert not body["satisfactory"]
    assert "row_year_duration_unconfirmed" in body["gaps"]
    assert "максимум —" not in answer and not parser.observation_calls and not body["citations"]

@pytest.mark.parametrize("router", [False, True])
async def test_an_axis_from_another_sheet_cannot_close_a_row_extremum(router):
    parser = _series(["2030", "2031", "2032"])
    parser.axes[0]["sheet"] = "Другой лист"
    body, answer = await _chat(
        parser, _ranker(router, "values"), router,
        "Минимум Чистая прибыль",
    )
    assert not body["satisfactory"]
    assert "row_year_duration_unconfirmed" in body["gaps"]
    assert "минимум —" not in answer and not parser.observation_calls and not body["citations"]
