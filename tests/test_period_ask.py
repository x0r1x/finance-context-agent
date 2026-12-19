"""Периоды словами, агрегаты и условия в ответе о показателе (фаза 6в, шаги 3–5).

Оси — настоящие ответы парсера (``tests/fixtures/axes``); фаз в них нет, точки строятся по флагам.
"""

from __future__ import annotations

import logging
from typing import Any

import pytest

from finance_context_agent.anchors import build_anchors
from tests import test_metric_turn as metric
from tests.axes import real_axes
from tests.fakes import FakeFas, FakeParser, FakeRanker
from tests.test_anchors import CALENDAR, MONTHLY, NUMBERED_MONTHS, PROJECT

DEFINITION = "Покрытие долга"
EXPLAIN = {"named": ("yes", {"yes": 0.9, "no": 0.1})}


def _cell(index: int) -> str:
    return f"Outputs!X{index}"


def _analysis(values: dict[str, Any]) -> dict[str, Any]:
    ratios: list[dict[str, Any]] = []
    citations: list[dict[str, Any]] = []
    for index, (period, value) in enumerate(values.items(), start=1):
        if isinstance(value, dict):
            ratios.append({"metric": "dscr", "axis_id": "forecast", "period_id": period, **value})
            continue
        ratios.append(metric._ratio(period, value, cell_ids=[_cell(index)]))
        citations.append(metric._citation(_cell(index), "10", period))
    return metric._analysis(ratios, citations=citations)


def _fas(values: dict[str, Any]) -> FakeFas:
    fas = FakeFas().add_metric("dscr", DEFINITION).add_metric("icr", "Покрытие процентов")
    fas.analyses["dscr"] = _analysis(values)
    return fas


def _parser(axes: list[dict[str, Any]] | None = None) -> FakeParser:
    parser = FakeParser()
    parser.axes = axes or []
    return parser


def _pick(axes: list[dict[str, Any]], anchor_id: str, p: float = 0.9) -> dict[str, Any]:
    ids = [a.id for a in build_anchors(axes)]
    key = f"a{ids.index(anchor_id) + 1}"
    return {"anchor": (key, {key: p, "none": 0.05})}


async def _ask(
    values: dict[str, Any],
    question: str,
    *,
    axes: list[dict[str, Any]] | None = None,
    anchor: dict[str, Any] | None = None,
):
    ranker = metric._ranker()
    if anchor is not None:
        ranker.push_answers(anchor)
    graph = metric._graph(_fas(values), ranker, parser=_parser(axes))
    return await metric._turn(graph, question), ranker


YEARS = {"2026": 1.5, "2027": 1.05, "2028": 1.31, "2029": 1.05, "2030": 2.0}
Y10 = {f"Y{n}": 1.0 + n / 10 for n in range(1, 11)}
Y40 = {f"Y{n}": 1.0 + n / 10 for n in range(1, 41)}


async def test_a_minimum_period_is_named_with_every_tie() -> None:
    snap, _ = await _ask(YEARS, "В каком году минимальный DSCR?")
    text = snap.values["draft"]
    assert "минимум — 1.05, период: 2027, 2029 (значения равны)" in text
    assert "Посчитано по периодам: 2026, 2027, 2028, 2029, 2030 (всего 5)." in text
    assert snap.values["satisfactory"] is True
    assert snap.values["gaps"] == []


async def test_an_average_and_a_sum_are_counted_by_code_and_checked() -> None:
    snap, _ = await _ask(YEARS, "Какой средний DSCR?")
    assert "среднее — 1.38" in snap.values["draft"]
    results = {c["result"] for c in snap.values["calculations"] if c.get("inputs")}
    assert "1.382" in results
    snap, _ = await _ask(YEARS, "Сумма DSCR за 2026-2028")
    assert "сумма — 3.86" in snap.values["draft"]
    assert "2029" not in snap.values["draft"].split("Посчитано")[1]


async def test_a_condition_names_the_periods_and_the_values() -> None:
    snap, _ = await _ask(YEARS, "В каких годах DSCR ниже 1,2?")
    text = snap.values["draft"]
    assert "ниже 1.2: 2027 — 1.05; 2029 — 1.05 (проверено 5; минимум 1.05, максимум 2.00)." in text
    snap, _ = await _ask(YEARS, "В каких годах DSCR ниже 1?")
    assert (
        "таких периодов нет (проверено 5: 2026, 2027, 2028, 2029, 2030; "
        "минимум 1.05, максимум 2.00)"
        in snap.values["draft"]
    )
    assert snap.values["satisfactory"] is True


@pytest.mark.parametrize("other", [1.50, 8.75])
async def test_a_repeated_metric_period_is_counted_once_or_refused(other, caplog) -> None:
    fas = _fas({"2026": 1.5, "2027": 2.0})
    rows = fas.analyses["dscr"]["result_data"]["ratios"]
    rows.append({**rows[0], "value_f": other, "axis_id": "annual"})
    graph = metric._graph(fas, metric._ranker(), parser=_parser())
    snap = await metric._turn(graph, "Какой средний DSCR?")
    text = snap.values["draft"]
    assert "| 2027 | 2.00 |" in text
    if other == 1.5:
        assert text.count("| 2026 |") == 1
        assert "среднее — 1.75" in text
        assert snap.values["gaps"] == []
    else:
        assert "разные значения" in text and "2026" in text
        assert "1.50" not in text and "8.75" not in text and "1.75" not in text
        assert "period_conflict:dscr:2026" in snap.values["gaps"]
        assert snap.values["satisfactory"] is False
        assert any(r.levelno == logging.WARNING and "period=2026" in r.message
                   for r in caplog.records)


async def test_a_period_without_a_value_is_named_apart_in_the_aggregate() -> None:
    values = {**YEARS, "2028": {"status": "input_absent", "cell_ids": []}}
    snap, _ = await _ask(values, "Какой минимальный DSCR?")
    text = snap.values["draft"]
    assert "Без значения: 2028 (нет входа)." in text
    assert any(g.startswith("aggregate_periods_missing") for g in snap.values["gaps"])


async def test_an_unconfirmed_value_is_not_counted_in_the_aggregate() -> None:
    values = dict(YEARS)
    analysis = _analysis(values)
    analysis["citations"] = [c for c in analysis["citations"] if c["period_id"] != "2027"]
    fas = FakeFas().add_metric("dscr", DEFINITION).add_metric("icr", "x")
    fas.analyses["dscr"] = analysis
    graph = metric._graph(fas, metric._ranker(), parser=_parser())
    snap = await metric._turn(graph, "Какой минимальный DSCR?")
    text = snap.values["draft"]
    assert "минимум — 1.05 (период: 2029; без 1 периода: 2027)." in text
    assert "2027 (не подтверждено)" in text


async def test_a_year_range_longer_than_the_cap_is_named_not_dropped() -> None:
    snap, _ = await _ask(YEARS, "DSCR за 1960-2030")
    text = snap.values["draft"]
    assert "не подходит" in text and "|" not in text
    assert snap.values["gaps"] == ["period_range_invalid:1960-2030"]
    snap, _ = await _ask(YEARS, "DSCR за 2030-2026")
    assert snap.values["gaps"] == ["period_range_invalid:2030-2026"]


async def test_range_years_outside_the_book_are_named() -> None:
    snap, _ = await _ask(YEARS, "DSCR за 2029-2031")
    text = snap.values["draft"]
    assert "| 2029 |" in text and "| 2030 |" in text
    assert "За 2031 не рассчитан" in text
    assert snap.values["gaps"] == ["period_absent:2031"]


# --- период словами: CLM выбирает из точек книги ---


async def test_a_phrase_is_resolved_by_the_clm_to_a_point_of_the_book() -> None:
    snap, ranker = await _ask(
        Y10, "Какой DSCR в год начала погашения?", axes=PROJECT,
        anchor=_pick(PROJECT, "flag_first:repayment start date"),
    )
    text = snap.values["draft"]
    assert "| Y5 |" in text and "| Y4 |" not in text and "| Y6 |" not in text
    sent = ranker.calls[-1]["questions"]["anchor"]
    assert any("repayment start date" in label for label in sent.values())
    assert snap.values["satisfactory"] is True


async def test_an_offset_from_the_chosen_point() -> None:
    snap, _ = await _ask(
        Y10, "DSCR во второй год эксплуатации", axes=PROJECT,
        anchor=_pick(PROJECT, "flag_first:operation"),
    )
    assert "| Y6 |" in snap.values["draft"] and "| Y5 |" not in snap.values["draft"]


async def test_a_span_phrase_with_an_aggregate() -> None:
    snap, _ = await _ask(
        Y40, "Средний DSCR за срок кредита", axes=PROJECT,
        anchor=_pick(PROJECT, "flag_all:active (repayment start date)"),
    )
    text = snap.values["draft"]
    assert "Посчитано по периодам: Y5–Y40 (всего 36)." in text
    assert "среднее — 3.25" in text


async def test_no_point_in_the_book_is_not_guessed() -> None:
    snap, _ = await _ask(
        {"2026": 1.0, "2031": 2.0}, "DSCR в год выхода", axes=CALENDAR,
        anchor={"anchor": ("none", {"none": 0.9, "a1": 0.05})},
    )
    text = snap.values["draft"]
    assert "В книге не нашёл, какой период назван" in text and "|" not in text
    assert snap.values["gaps"] == ["period_anchor_none:в год выхода"] or any(
        g.startswith("period_anchor_none") for g in snap.values["gaps"]
    )
    assert snap.values["satisfactory"] is False


async def test_an_ordinary_question_does_not_read_axes_or_ask_the_clm() -> None:
    parser = _parser(PROJECT)
    ranker = metric._ranker()
    graph = metric._graph(_fas(YEARS), ranker, parser=parser)
    await metric._turn(graph, "Какой DSCR?")
    assert all("anchor" not in call.get("questions", {}) for call in ranker.calls)


async def test_a_month_in_an_annual_model_is_refused_with_a_reason() -> None:
    snap, ranker = await _ask(Y10, "DSCR в октябре", axes=PROJECT)
    assert "месяцев в ней нет" in snap.values["draft"]
    assert snap.values["gaps"] == ["period_grain:month"]
    assert all("anchor" not in call.get("questions", {}) for call in ranker.calls)


async def test_a_calendar_month_in_a_numbered_model_is_asked() -> None:
    snap, _ = await _ask({"M1": 1.0}, "Остаток DSCR в декабре", axes=NUMBERED_MONTHS)
    assert "месяцы пронумерованы" in snap.values["draft"]
    assert snap.values["gaps"] == ["period_grain:calendar_month"]


async def test_a_month_that_repeats_in_two_years_asks_the_year() -> None:
    snap, _ = await _ask({"2026-10": 1.0, "2027-10": 2.0}, "DSCR в октябре", axes=MONTHLY)
    assert "какой год" in snap.values["draft"]


async def test_an_average_per_year_of_a_monthly_series_asks_the_year() -> None:
    snap, _ = await _ask(
        {"M1": 1.0, "M2": 2.0}, "Среднее значение DSCR за год", axes=NUMBERED_MONTHS
    )
    assert "за какой год" in snap.values["draft"]
    assert snap.values["gaps"] == ["period_year_missing"]


# --- условие без порога ---


@pytest.mark.parametrize(
    ("question", "gap"),
    [
        ("Нарушается ли ковенант по DSCR?", "condition_threshold_missing"),
        ("Где DSCR выше нормы?", "condition_threshold_book"),
        ("Нарушается ли ковенант по DSCR, если порог 5x?", "condition_direction"),
        ("DSCR ниже 5%", "condition_threshold_unit"),
    ],
)
async def test_a_condition_without_a_usable_threshold_is_asked(question: str, gap: str) -> None:
    snap, _ = await _ask(YEARS, question)
    assert snap.values["gaps"] == [gap]
    assert "|" not in snap.values["draft"]
    assert snap.values["satisfactory"] is False


async def test_ordinary_words_do_not_become_a_condition_or_an_aggregate() -> None:
    snap, _ = await _ask(YEARS, "Какой DSCR за 2026? Что больше: DSCR или ICR")
    assert "| 2026 |" in snap.values["draft"]
    assert "Посчитано" not in snap.values["draft"]


# --- логи ---


async def test_the_aggregate_and_the_anchor_leave_log_lines(caplog) -> None:
    caplog.set_level(logging.INFO, logger="finance_context_agent")
    await _ask(Y40, "Средний DSCR за срок кредита", axes=PROJECT,
               anchor=_pick(PROJECT, "flag_all:active (repayment start date)"))
    lines = [r.getMessage() for r in caplog.records]
    assert any(
        line.startswith("period anchor chosen=flag_all:active (repayment start date)")
        for line in lines
    )
    assert "aggregate done kind=avg periods=36 missing=0" in lines


# --- кэш выбора: общая фраза — один запрос ---


async def test_a_repeated_phrase_in_the_next_turn_does_not_ask_the_clm_again() -> None:
    ranker = metric._ranker()
    ranker.push_answers(_pick(PROJECT, "flag_first:repayment start date"))
    ranker.push("books", metric.BOOKS).push_metric("dscr", {"dscr": 0.9, "icr": 0.05})
    graph = metric._graph(_fas(Y10), ranker, parser=_parser(PROJECT))
    first = await metric._turn(graph, "DSCR в год начала погашения")
    second = await metric._turn(graph, "DSCR в год начала погашения")
    assert "| Y5 |" in first.values["draft"] and "| Y5 |" in second.values["draft"]
    assert sum("anchor" in c.get("questions", {}) for c in ranker.calls) == 1


# --- строка: тот же агрегат, условие и период словами ---


def _row_parser(axes: list[dict[str, Any]], values: dict[str, str]) -> FakeParser:
    from tests.fakes import catalog_row, observation

    parser = FakeParser()
    axis = next(axis for axis in axes if axis["id"] == "DCF!r4")
    row = catalog_row("capex", "Capital expenditure", kind="fact", sheet=axis["sheet"])
    row["axis_ids"] = [axis["id"]]
    row["disposition"] = None
    parser.rows["job-1"] = [row]
    parser.axes = axes
    items = [
        observation("capex", period, value, f"C{index}", label="Capital expenditure")
        for index, (period, value) in enumerate(values.items(), start=1)
    ]
    for item in items:
        item["source"]["sheet"] = axis["sheet"]
        item["timeline"] = {"axis_id": axis["id"]}
    parser.observations[("job-1", "capex")] = items
    return parser


async def _ask_row(question: str, axes, values, anchor=None):
    from tests.fakes import ScriptedModel
    from tests.test_graph import _graph, _turn

    ranker = FakeRanker().push("books", {"books": 0.9, "other": 0.05})
    ranker.push("values", {"values": 0.95, "structure": 0.03, "reading": 0.02})
    if anchor is not None:
        ranker.push_answers(anchor)
    graph = _graph(_row_parser(axes, values), ScriptedModel(), ranker)
    return await _turn(graph, question), ranker


ROW_AXES = real_axes("meridian")[:1]  # DCF!r4: годы 2025–2030
ROW_VALUES = {
    "2025": "10", "2026": "-100", "2027": "50", "2028": "-20", "2029": "70", "2030": "90"
}


async def test_a_row_sum_over_a_range_is_counted_and_checked() -> None:
    snap, _ = await _ask_row("Сумма Capital expenditure за 2026-2028", ROW_AXES, ROW_VALUES)
    text = snap.values["draft"]
    assert "Capital expenditure: сумма — -70.00." in text
    assert "Посчитано по периодам: 2026, 2027, 2028 (всего 3)." in text
    assert "2029" not in text.split("Посчитано")[1]
    assert snap.values["satisfactory"] is True


async def test_a_row_condition_names_the_negative_years() -> None:
    question = "В каких годах Capital expenditure отрицательный?"
    snap, _ = await _ask_row(question, ROW_AXES, ROW_VALUES)
    text = snap.values["draft"]
    assert (
        "ниже 0: 2026 — -100.00; 2028 — -20.00 (проверено 6; минимум -100.00, максимум 90.00)."
        in text
    )


async def test_a_row_minimum_for_all_the_time_has_no_period_words_and_no_clm_call() -> None:
    snap, ranker = await _ask_row("Минимум Capital expenditure", ROW_AXES, ROW_VALUES)
    assert "минимум — -100.00 (период: 2026)." in snap.values["draft"]
    assert all("anchor" not in c.get("questions", {}) for c in ranker.calls)


async def test_a_row_phrase_period_is_chosen_from_the_book_points() -> None:
    snap, _ = await _ask_row(
        "Сумма Capital expenditure за весь прогноз", ROW_AXES, ROW_VALUES,
        anchor=_pick(ROW_AXES, "axis_all"),
    )
    assert "сумма — 100.00." in snap.values["draft"]
    assert "(всего 6)" in snap.values["draft"]


# --- время: фразы периода в формуле худшего случая ---


def test_period_phrases_are_in_the_worst_case_and_the_ceilings_leave_room() -> None:
    from finance_context_agent.graph import books_limit, metrics_limit, rows_limit
    from finance_context_agent.settings import Settings

    settings = Settings(_env_file=None)
    # Без фраз формула прежняя (числа шага 2 не сдвинулись).
    assert settings.metric_list_worst(6, 2, 6) == 945
    assert settings.periods_worst(0, 5) == 0
    # Часть читает оси (PARSER_TIMEOUT_SEC) и выбирает CLM на каждую фразу (RANKER_TIMEOUT_SEC):
    # у частей на разных осях точки разные, кэш выбора их не склеивает — части × фразы.
    assert settings.periods_worst(2, 3) == 3 * (
        settings.parser_timeout_sec + 2 * settings.ranker_timeout_sec
    )
    for catalog in (10, 36):
        for phrases in (0, 1, 2, 3):
            for free in (1, 3):
                limit = metrics_limit(settings, catalog)(free, 0, 0, phrases)
                steps = 1 if catalog < 26 else 2
                assert settings.metric_list_worst(limit, steps, free, 0, 0, phrases) < (
                    settings.lock_ttl_sec
                )
            rows = rows_limit(settings, catalog)(0, phrases)
            assert rows >= 0
            assert books_limit(settings, catalog, phrases) >= 0
    # Фразы отнимают место у показателей, а не растягивают ход за блокировку.
    assert metrics_limit(settings, 36)(1, 0, 0, 2) < metrics_limit(settings, 36)(1, 0, 0, 0)
