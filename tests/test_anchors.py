"""Периоды словами: опорные точки из осей парсера, выбор CLM, смещение, гранулярность.

Оси — настоящие ответы парсера (``tests/fixtures/axes``: packt, rvi, Meridian, DebtLens, monthly).
Фаз парсер не отдаёт, точки строятся по флагам.
"""

from __future__ import annotations

import logging

import pytest

from finance_context_agent.anchors import (
    apply_offset,
    build_anchors,
    choose_anchor,
    grain_problem,
    has_period_words,
    parse_offset,
)
from finance_context_agent.clients.ranker import Margins
from finance_context_agent.periods import resolve_periods
from tests.axes import axis_of, real_axes
from tests.fakes import FakeRanker

MARGINS = Margins(pick_floor=0.55, pick_gap=0.15, menu_floor=0.25, menu_cap=8)


PROJECT = real_axes("packt")  # годы модели Y1..Y40, отметки строк-флагов на оси TBA!r2
PROJECT_IDS = ["Ratios!r3"]  # ось строк коэффициентов: отметки лежат на соседней оси TBA!r2
CALENDAR = real_axes("rvi")  # календарные годы 2024–2062 с датами и отметками
MONTHLY = real_axes("monthly")  # 60 месяцев 2025-01..2029-12 (в ключах, дат нет)
# В 685 реальных осях гранулярности model_month нет; ось такой же формы, как у model_year.
NUMBERED_MONTHS = [
    {"id": "M!r1", "grain": "model_month",
     "periods": [{"period_key": f"M{n}"} for n in range(1, 13)]}
]


def _ids(axes, axis_ids=()) -> dict[str, tuple[str, ...]]:
    return {a.id: a.keys for a in build_anchors(axes, axis_ids)}


def test_anchors_come_from_the_axis_flags_and_ends() -> None:
    anchors = _ids(PROJECT, PROJECT_IDS)
    assert anchors["axis_first"] == ("Y1",) and anchors["axis_last"] == ("Y40",)
    assert anchors["axis_all"] == ("Y1", "Y40")
    assert anchors["flag_first:repayment start date"] == ("Y5",)
    assert anchors["flag_first:operation"] == ("Y5",)
    assert anchors["flag_last:operation"] == ("Y40",)
    assert anchors["flag_first:end of construction"] == ("Y4",)
    assert len(anchors["flag_all:operation"]) == 36
    # фаз парсер отдельным полем не отдаёт: их роль играют флаги
    assert not any(key.startswith("phase_") for key in anchors)


def test_a_phase_field_is_not_a_source_of_points() -> None:
    axes = [{"id": "T", "grain": "year", "periods": [
        {"period_key": "2024", "phase": "construction"},
        {"period_key": "2025", "phase": "operation"}]}]
    assert not any(key.startswith("phase_") for key in _ids(axes))


def test_a_flag_that_is_never_on_gives_no_anchor() -> None:
    axes = [{"id": "a", "periods": [{"period_key": "Y1", "flags": {"x": False}}]}]
    assert not any(key.startswith("flag") for key in _ids(axes))


def test_anchors_of_other_books_axes_are_not_mixed_in() -> None:
    anchors = build_anchors([*PROJECT, *CALENDAR], axis_ids=["PF Model!r7"])
    assert "flag_first:construction end flag" in {a.id for a in anchors}
    assert not any("repayment start date" in a.id for a in anchors)


# --- Выбор CLM ---


@pytest.mark.asyncio
async def test_clm_picks_one_anchor_from_the_data_options() -> None:
    anchors = build_anchors(PROJECT, PROJECT_IDS)
    keys = {a.id: f"a{n}" for n, a in enumerate(anchors, start=1)}
    ranker = FakeRanker()
    ranker.push_answers({"anchor": (keys["flag_first:repayment start date"],
                                    {keys["flag_first:repayment start date"]: 0.9, "none": 0.05})})
    choice = await choose_anchor(ranker, "Debt service в год начала погашения", anchors, MARGINS)
    assert choice.status == "chosen" and choice.anchor.keys == ("Y5",)
    sent = ranker.calls[0]["questions"]["anchor"]
    assert "none" in sent and any("repayment start date" in text for text in sent.values())


@pytest.mark.asyncio
async def test_clm_none_is_not_a_guess() -> None:
    anchors = build_anchors(PROJECT, PROJECT_IDS)
    ranker = FakeRanker().push_answers({"anchor": ("none", {"none": 0.9, "a1": 0.05})})
    choice = await choose_anchor(ranker, "первый показатель", anchors, MARGINS)
    assert choice.status == "none" and choice.anchor is None


@pytest.mark.asyncio
async def test_clm_unsure_returns_the_nearest_options() -> None:
    anchors = build_anchors(PROJECT, PROJECT_IDS)
    ranker = FakeRanker().push_answers({"anchor": ("a1", {"a1": 0.4, "a2": 0.38, "none": 0.1})})
    choice = await choose_anchor(ranker, "год выхода", anchors, MARGINS)
    assert choice.status == "unsure" and [a.id for a in choice.options][:2] == [
        anchors[0].id, anchors[1].id
    ]


@pytest.mark.asyncio
async def test_clm_failure_is_named_with_a_warning(caplog) -> None:
    caplog.set_level(logging.WARNING, logger="finance_context_agent")
    ranker = FakeRanker().fail()
    choice = await choose_anchor(ranker, "год выхода", build_anchors(CALENDAR), MARGINS)
    assert choice.status == "failed"
    assert any("period anchor failed" in r.getMessage() for r in caplog.records)
    assert (await choose_anchor(None, "год выхода", build_anchors(CALENDAR), MARGINS)).status == (
        "unavailable"
    )


@pytest.mark.asyncio
async def test_no_anchors_in_the_book_asks_nothing_from_the_clm() -> None:
    ranker = FakeRanker()
    choice = await choose_anchor(ranker, "год выхода", [], MARGINS)
    assert choice.status == "none" and ranker.calls == []


# --- Слова-признаки периода: закрытый список, обычные фразы не срабатывают ---


@pytest.mark.parametrize(
    "question",
    [
        "EBITDA в последний год прогноза", "Сумма capex за весь прогноз",
        "NOI в последний год кредита", "Net debt / EBITDA в год выхода",
        "DSCR в первый год эксплуатации", "DSCR на конец стройки", "Покрытие эскроу в месяц РВЭ",
        "Минимум покрытия эскроу за всё время", "Сумма NOI за пять лет", "first operating year",
        "Средний DSCR за срок кредита",
    ],
)
def test_period_words_are_recognised(question: str) -> None:
    assert has_period_words(question)


@pytest.mark.parametrize(
    "question",
    [
        "DSCR за 2026", "Покажи DSCR", "Какая выручка по Solar", "Что такое ICR?", "DSCR и ICR",
        # названия показателей каталога, не периоды
        "Покажи DSCR, ещё покрытие срока проекта и покрытие процентов",
        "Коэффициент покрытия срока кредита",
    ],
)
def test_ordinary_questions_have_no_period_words(question: str) -> None:
    assert not has_period_words(question)


@pytest.mark.parametrize(
    "question", ["первый показатель", "последняя строка", "Покажи все метрики", "второй вопрос"]
)
def test_a_position_word_without_a_period_noun_is_not_a_period(question: str) -> None:
    assert not has_period_words(question)


# --- Смещение ---


@pytest.mark.parametrize(
    ("question", "expected"),
    [
        ("DSCR во второй год эксплуатации", (2, None, "")),
        ("последние три года прогноза", (None, 3, "last")),
        ("первые 5 лет", (None, 5, "first")),
        ("за пять лет", (None, 5, "")),
        ("в 3-й год погашения", (3, None, "")),
    ],
)
def test_offsets(question: str, expected: tuple) -> None:
    offset = parse_offset(question)
    assert (offset.ordinal, offset.count, offset.side) == expected


@pytest.mark.parametrize(
    "question", ["в первый год эксплуатации", "в последний год кредита", "DSCR за 2026", "DSCR"]
)
def test_the_first_and_last_word_is_the_anchor_not_an_offset(question: str) -> None:
    assert parse_offset(question) is None


def test_offsets_apply_to_the_chosen_point_by_axis_order() -> None:
    keys = [p["period_key"] for p in axis_of("packt", "TBA!r2")[0]["periods"]]
    anchors = {a.id: a for a in build_anchors(PROJECT, PROJECT_IDS)}
    start = anchors["flag_first:operation"]
    assert apply_offset(start, keys, parse_offset("во второй год эксплуатации")) == ["Y6"]
    assert apply_offset(start, keys, parse_offset("за пять лет")) == ["Y5", "Y6", "Y7", "Y8", "Y9"]
    last = anchors["axis_last"]
    assert apply_offset(last, keys, parse_offset("последние три года")) == ["Y38", "Y39", "Y40"]
    assert apply_offset(last, keys, parse_offset("в последний год")) == ["Y40"]
    assert apply_offset(anchors["axis_all"], keys, None) == keys
    assert apply_offset(anchors["flag_all:operation"], keys, None) == keys[4:]


def test_an_offset_past_the_axis_is_cut_and_named() -> None:
    axes = real_axes("debtlens")
    keys = ["Y1", "Y2", "Y3", "Y4", "Y5"]
    anchors = {a.id: a for a in build_anchors(axes)}
    assert apply_offset(anchors["axis_first"], keys, parse_offset("за 10 лет")) == keys
    assert apply_offset(anchors["axis_first"], keys, parse_offset("в десятый год")) == []


# --- Гранулярность ---


def test_a_month_in_an_annual_model_says_there_are_no_months() -> None:
    problem = grain_problem("Выручка в октябре", PROJECT, PROJECT_IDS)
    assert problem.gap == "period_grain:month" and "месяцев" in problem.text
    assert problem.ask is False


def test_a_calendar_month_in_a_numbered_model_is_asked() -> None:
    problem = grain_problem("Остаток эскроу в декабре", NUMBERED_MONTHS, ["M!r1"])
    assert problem.ask is True and "календар" in problem.text and "M1" in problem.text


def test_a_month_of_a_monthly_axis_needs_its_year_when_it_repeats() -> None:
    problem = grain_problem("Выручка в октябре", MONTHLY, ["Data!r1"])
    assert problem.ask is True and "2025" in problem.text and "2029" in problem.text
    assert grain_problem("Выручка в октябре 2026", MONTHLY, ["Data!r1"]) is None


def test_no_month_word_no_grain_problem() -> None:
    assert grain_problem("Выручка за 2026", PROJECT, PROJECT_IDS) is None
    assert grain_problem("Выручка в октябре", real_axes("meridian"), ["DCF!r4"]) is not None


def test_a_period_is_chosen_by_anchor_spec_in_the_axis_resolver() -> None:
    spec = {"anchor": "flag_first:repayment start date"}
    keys, error = resolve_periods([spec], PROJECT, PROJECT_IDS)
    assert (keys, error) == (["Y5"], None)
    keys, error = resolve_periods([{"anchor": "flag_first:missing"}], PROJECT, PROJECT_IDS)
    assert (keys, error) == ([], "none")
