"""Агрегаты и условия: слова вопроса и расчёт по ряду (docs/architecture.md §8)."""

from __future__ import annotations

import logging
from decimal import Decimal

import pytest

from finance_context_agent.aggregates import (
    OP_GE,
    OP_GT,
    OP_LE,
    OP_LT,
    SOURCE_BOOK,
    SOURCE_NONE,
    SOURCE_OP,
    SOURCE_QUESTION,
    aggregate_outcome,
    condition_outcome,
    condition_value,
    detect_aggregates,
    detect_condition,
    detect_conditions,
    strip_aggregate_words,
    with_aggregate,
    with_conditions,
)
from finance_context_agent.citations import ground_reply


def _round(full: str) -> str:
    return str(Decimal(full).quantize(Decimal("0.01")))


def _ground(text: str, calcs: list) -> dict:
    return ground_reply(
        question="q", text=text, observations=[], calculations=calcs, brief_values=[]
    )


YEARS: list[tuple[str, str | None]] = [
    ("2026", "1.50"), ("2027", "1.05"), ("2028", "1.31"), ("2029", "1.05"), ("2030", "2.00"),
]


# --- Слова агрегата ---


@pytest.mark.parametrize(
    ("question", "kinds"),
    [
        ("Минимальный DSCR за всё время", ["min"]),
        ("Средний DSCR за срок кредита", ["avg"]),
        ("Сумма capex за весь прогноз", ["sum"]),
        ("Максимум ICR", ["max"]),
        ("average DSCR", ["avg"]),
        ("В каком году у Halyard минимальный ICR?", ["argmin"]),
        ("Когда максимальный DSCR", ["argmax"]),
        ("минимальный DSCR и средний ICR", ["min", "avg"]),
        ("минимум и максимум DSCR", ["min", "max"]),
    ],
)
def test_aggregate_words_are_recognised(question: str, kinds: list[str]) -> None:
    assert detect_aggregates(question) == kinds


@pytest.mark.parametrize(
    "question",
    [
        "DSCR за 2026",
        "Total revenue за 2030",
        "Итого по строке выручка",
        "Покажи DSCR по годам",
        "Какой коэффициент минимального покрытия задан в допущениях",  # слово как часть подписи
    ][:4],
)
def test_ordinary_phrases_are_not_aggregates(question: str) -> None:
    assert detect_aggregates(question) == []


def test_a_part_gets_only_its_own_aggregate_word() -> None:
    text = with_aggregate("минимальный DSCR и средний ICR", ["avg"])
    assert detect_aggregates(text) == ["avg"]
    assert "минимальн" not in strip_aggregate_words("минимальный DSCR")


# --- Слова условия ---


def test_a_number_after_the_operator_is_the_threshold() -> None:
    cond = detect_condition("В каких годах DSCR ниже 1,2?")
    assert (cond.op, cond.threshold, cond.source) == (OP_LT, "1.2", SOURCE_QUESTION)
    cond = detect_condition("Когда долг/EBITDA выше 4")
    assert (cond.op, cond.threshold) == (OP_GT, "4")
    cond = detect_condition("NOI не меньше 5x")
    assert (cond.op, cond.threshold) == (OP_GE, "5")
    cond = detect_condition("DSCR не выше 1.5")
    assert cond.op == OP_LE


def test_negative_means_below_zero_by_the_operator_not_a_number() -> None:
    cond = detect_condition("В каких годах свободный денежный поток отрицательный?")
    assert (cond.op, cond.threshold, cond.source) == (OP_LT, "0", SOURCE_OP)


def test_a_threshold_from_the_book_is_named_by_its_phrase() -> None:
    cond = detect_condition("Когда DSCR ниже минимального DSCR из допущений?")
    assert (cond.op, cond.source) == (OP_LT, SOURCE_BOOK)
    assert "допущен" in cond.phrase
    cond = detect_condition("В каких месяцах покрытие эскроу меньше порога полного покрытия?")
    assert cond.source == SOURCE_BOOK and "порога" in cond.phrase


def test_no_threshold_at_all_is_asked_not_guessed() -> None:
    cond = detect_condition("Где просрочка выше нормы?")
    assert cond.source == SOURCE_BOOK  # «нормы»: строку ищут в книге, не нашли — спросят
    cond = detect_condition("Нарушается ли ковенант?")
    assert (cond.op, cond.threshold, cond.source) == ("", None, SOURCE_NONE)


def test_a_threshold_without_a_direction_is_asked() -> None:
    cond = detect_condition("Нарушается ли ковенант по net debt / EBITDA, если порог 5x?")
    assert cond.op == "" and cond.threshold == "5"


def test_a_percent_threshold_is_flagged() -> None:
    assert detect_condition("NPL share выше 5%").percent is True


@pytest.mark.parametrize(
    "question",
    [
        "Покажи вышеуказанный DSCR",
        "Что больше: DSCR или ICR?",
        "Где больше всего просрочки",
        "нижеследующая таблица DSCR",
        "DSCR за 2026",
        "выше по тексту указан DSCR",
    ],
)
def test_ordinary_phrases_are_not_conditions(question: str) -> None:
    assert detect_condition(question) is None


def test_the_condition_is_written_in_one_form_for_the_part() -> None:
    question = "DSCR меньше 1,2 по Solar"
    found = detect_conditions(question)
    assert [condition_value(c) for c in found] == ["ниже 1.2"]
    assert "ниже 1.2" in with_conditions(question, found, ["ниже 1.2"])


def test_each_operator_is_its_own_condition_with_its_own_threshold() -> None:
    question = "DSCR ниже 1,2 и ICR выше 3"
    found = detect_conditions(question)
    assert [(c.op, c.threshold) for c in found] == [(OP_LT, "1.2"), (OP_GT, "3")]
    part = with_conditions(question, found, ["выше 3"])
    assert [(c.op, c.threshold) for c in detect_conditions(part)] == [(OP_GT, "3")]
    assert "не ниже" not in part
    only = detect_conditions("DSCR не ниже 1,5")
    assert [(c.op, c.threshold) for c in only] == [(OP_GE, "1.5")]


# --- Агрегат: расчёт ---


def test_min_names_every_period_of_the_minimum() -> None:
    out = aggregate_outcome("DSCR", ["argmin"], YEARS, _round)
    assert "1.05" in out.text and "2027, 2029" in out.text and "значения равны" in out.text


def test_avg_and_sum_go_through_calculate_with_inputs() -> None:
    out = aggregate_outcome("Capex", ["sum"], YEARS, _round)
    calc = next(c for c in out.calculations if c.get("inputs"))
    assert calc["result"] == "6.91" and len(calc["inputs"]) == 5
    out = aggregate_outcome("DSCR", ["avg"], YEARS, _round)
    assert "1.38" in out.text  # 6.91 / 5 = 1.382


def test_a_missing_value_in_the_middle_is_named_not_counted() -> None:
    series = [("2026", "1.5"), ("2027", None), ("2028", "2.5")]
    out = aggregate_outcome("DSCR", ["avg"], series, _round, {"2027": " (нет входа)"})
    assert "2.00" in out.text and "2027 (нет входа)" in out.text
    assert "без 1 периода: 2027" in out.text
    assert any(g.startswith("aggregate_periods_missing") for g in out.gaps)


def test_an_empty_series_is_not_a_number_and_has_a_gap() -> None:
    out = aggregate_outcome("DSCR", ["min"], [], _round)
    assert out.gaps == ["aggregate_empty:min"]
    out = aggregate_outcome("DSCR", ["min"], [("2026", None)], _round)
    assert "2026" in out.text


def test_one_value_is_its_own_aggregate() -> None:
    out = aggregate_outcome("DSCR", ["avg", "min"], [("2026", "1.50")], _round)
    assert out.text.count("1.50") == 2


def test_all_equal_values_name_all_periods() -> None:
    series = [("A", "3"), ("B", "3"), ("C", "3")]
    out = aggregate_outcome("X", ["argmax"], series, _round)
    assert "A, B, C" in out.text


def test_a_very_long_series_is_refused_not_cut(caplog) -> None:
    caplog.set_level(logging.WARNING, logger="finance_context_agent")
    series = [(f"M{i}", "1") for i in range(250)]
    out = aggregate_outcome("X", ["sum"], series, _round)
    assert out.gaps[0] == "aggregate_not_computed:sum"
    assert any("too_long" in r.getMessage() for r in caplog.records)


def test_the_aggregate_text_passes_the_number_check() -> None:
    out = aggregate_outcome("DSCR", ["avg", "argmin"], YEARS, _round)
    calcs = [*out.calculations, {"ok": True, "result": "", "literals": out.literals}]
    checked = _ground(out.text, calcs)
    assert checked["draft"] == out.text


# --- Условие: расчёт ---


def test_condition_returns_hits_with_values_and_the_checked_range() -> None:
    out = condition_outcome("DSCR", OP_LT, "1.2", YEARS, _round)
    held, rest = out.text.split("\n\n")
    assert "2027 — 1.05" in held and "2029 — 1.05" in held and "2028" not in held
    assert rest == "Не ниже 1.2: 2026 — 1.50; 2028 — 1.31; 2030 — 2.00."
    at_limit = condition_outcome(
        "DSCR", OP_GT, "1", [("A", "1"), ("B", "2")], _round, words=("Хватает", "Не хватает")
    )
    assert "хватает" not in at_limit.text.casefold()
    none = condition_outcome("DSCR", OP_LT, "1", YEARS, _round)
    assert "таких периодов нет" in none.text and "2026, 2027, 2028, 2029, 2030" in none.text


@pytest.mark.parametrize(
    ("op", "hit"),
    [(OP_LT, False), (OP_LE, True), (OP_GT, False), (OP_GE, True)],
)
def test_a_value_equal_to_the_threshold_follows_the_operator(op: str, hit: bool) -> None:
    out = condition_outcome("X", op, "1.05", [("A", "1.05")], _round)
    assert ("A — 1.05" in out.text) is hit


def test_condition_periods_without_value_are_named_apart() -> None:
    series = [("2026", "1.0"), ("2027", None)]
    out = condition_outcome("DSCR", OP_LT, "1.2", series, _round, {"2027": " (нет входа)"})
    assert "Без значения: 2027 (нет входа)" in out.text
    assert out.gaps == ["condition_periods_missing:2027"]


@pytest.mark.parametrize("op", [OP_LT, OP_GE])
def test_zero_only_condition_keeps_missing_periods_separate(op: str) -> None:
    series = [("2026", "0"), ("2027", None), ("2028", "0.00"), ("2029", None)]
    out = condition_outcome(
        "DSCR", op, "1", series, _round, {"2027": " (нет входа)"},
        words=("Не хватает", "Хватает"),
    )
    assert "во всех периодах с данными ноль (2026, 2028), вывода нет" in out.text
    assert out.text.count("Без значения: 2027 (нет входа), 2029.") == 1
    assert out.gaps == ["condition_empty", "condition_periods_missing:2027,2029"]
    assert out.hits == [] and out.checked == 2 and not out.calculations
    assert out.literals == ["2026", "2028", "2027", "2029"]


@pytest.mark.parametrize("limits", [None, {"2026": "1"}])
def test_condition_keeps_missing_periods_even_without_numbers(limits) -> None:
    out = condition_outcome("X", OP_LT, "1", [("2026", None)], _round, limits=limits)
    assert "Без значения: 2026." in out.text
    assert out.gaps == ["condition_empty", "condition_periods_missing:2026"]


@pytest.mark.parametrize(("threshold", "limits", "gap"), [
    ("?", None, "condition_threshold_invalid"),
    ("", {}, "condition_threshold_axes"),
])
def test_threshold_error_keeps_missing_observations_separate(threshold, limits, gap) -> None:
    out = condition_outcome(
        "X", OP_LT, threshold, [("2026", "2"), ("2027", None)], _round, limits=limits,
    )
    assert "Без значения: 2027." in out.text and "2027" in out.literals
    assert out.gaps == [gap, "condition_periods_missing:2027"]


def test_condition_numbers_pass_the_number_check() -> None:
    out = condition_outcome("DSCR", OP_LT, "1.2", YEARS, _round)
    calcs = [*out.calculations, {"ok": True, "result": "", "literals": out.literals}]
    checked = _ground(out.text, calcs)
    assert checked["draft"] == out.text


def test_condition_on_an_empty_series_has_a_gap() -> None:
    out = condition_outcome("DSCR", OP_LT, "1.2", [], _round)
    assert out.gaps == ["condition_empty"]


def test_names_of_missing_periods_pass_the_number_check_too() -> None:
    series = [("2026", None), ("2027", None)]
    for out in (
        aggregate_outcome("DSCR", ["min"], series, _round, {"2026": " (нет входа)"}),
        condition_outcome("DSCR", OP_LT, "1.2", series, _round),
    ):
        calcs = [*out.calculations, {"ok": True, "result": "", "literals": out.literals}]
        assert _ground(out.text, calcs)["draft"] == out.text
