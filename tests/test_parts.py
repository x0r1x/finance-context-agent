"""Части вопроса: один кусок текста — один слот; привязка слотов (docs/architecture.md §8)."""

from __future__ import annotations

import pytest

from finance_context_agent.parts import slot_values
from finance_context_agent.periods import question_with_periods
from finance_context_agent.routing import (
    SLOT_BOOK,
    SLOT_PERIOD,
    MetricRest,
    SlotValue,
    Subject,
    bind_slot,
    period_values,
)
from finance_context_agent.select import book_key

BOOKS = ["2026 Plan.xlsx", "Q3 Review.xlsx", "Plan 2026.xlsx", "Cash Flow Model.xlsx", "Base.xlsx"]


def _texts(items: list[SlotValue]) -> list[str]:
    # Слот хранит настоящее имя; сравнивают через ``book_key``.
    return [book_key(item.text) for item in items]


@pytest.mark.parametrize(
    "question",
    [
        "DSCR и ICR в 2026 году",
        "DSCR в Q3 2027",
        "DSCR по годам",
        "DSCR по сценарию",
        "DSCR по EBIT",
    ],
)
def test_a_word_that_is_not_a_book_start_is_not_a_book(question: str) -> None:
    periods, books, _unknown = slot_values(question, BOOKS, [], [])
    assert _texts(books) == []


def test_the_year_in_a_book_name_is_the_book_not_the_period() -> None:
    periods, books, _ = slot_values("DSCR по Plan 2026", BOOKS, [], [])
    assert _texts(books) == ["plan 2026.xlsx"] and _texts(periods) == []
    periods, books, _ = slot_values("DSCR по Plan 2026.xlsx", BOOKS, [], [])
    assert _texts(books) == ["plan 2026.xlsx"] and _texts(periods) == []


def test_a_year_before_the_period_words_is_still_a_period() -> None:
    periods, books, _ = slot_values("DSCR и ICR в 2026 году", BOOKS, [], [])
    assert _texts(periods) == ["2026"]
    periods, _books, _ = slot_values("DSCR в Q3 2027", BOOKS, [], [])
    assert _texts(periods) == ["q3 2027"]  # квартал с годом — один период, а не год


def test_the_year_inside_a_row_label_is_not_a_period() -> None:
    question = "Revenue 2026 budget"
    periods, _books, _ = slot_values(question, BOOKS, [], [("revenue 2026 budget", 0, 19)])
    assert _texts(periods) == []


def test_a_book_start_under_a_row_or_metric_span_is_not_a_book() -> None:
    # «по Cash Flow» при строке «Cash Flow» и книге «Cash Flow Model.xlsx».
    question = "DSCR по Cash Flow"
    _p, books, _ = slot_values(question, BOOKS, [(0, 4)], [("cash flow", 8, 17)])
    assert _texts(books) == []


def test_a_word_after_a_plain_marker_is_not_a_book_unless_it_is_an_own_book() -> None:
    _p, _b, unknown = slot_values("DSCR по годам и по EBIT и по сценарию", BOOKS, [], [])
    assert _texts(unknown) == []


def test_question_with_periods_keeps_the_file_names() -> None:
    text = question_with_periods("DSCR за 2026 по Plan 2026.xlsx", ["2030"])
    assert "Plan 2026.xlsx" in text and text.endswith("за 2030")
    assert "2026 по" not in text


def _subjects(*items: tuple[str, int]) -> list[Subject]:
    return [Subject(key, "metric", start, start + len(key)) for key, start in items]


def _values(*items: tuple[str, int]) -> list[SlotValue]:
    return [SlotValue(text, start, start + len(text)) for text, start in items]


def test_values_before_their_parts_bind_forward() -> None:
    # «За 2026 — DSCR, за 2027 — ICR»: значение стоит перед своей частью.
    bound, lacking = bind_slot(
        SLOT_PERIOD, _subjects(("dscr", 10), ("icr", 28)), _values(("2026", 3), ("2027", 21))
    )
    assert lacking == []
    assert {k: v.values for k, v in bound.items()} == {"dscr": ("2026",), "icr": ("2027",)}


def test_a_mixed_form_is_asked() -> None:
    # Одно значение перед частью, другое после неё: чьё какое — не угадываем.
    bound, lacking = bind_slot(
        SLOT_PERIOD,
        _subjects(("dscr", 0), ("icr", 20)),
        _values(("2026", 8), ("2027", 14)),
    )
    assert lacking == ["icr"] and bound["dscr"].values == ("2026", "2027")


def test_a_book_is_not_shared_unless_it_stands_before_every_part() -> None:
    subjects = _subjects(("icr", 0), ("dscr", 10))
    # «ICR, а DSCR по Solar»: граница «а» отделяет ICR, он из открытой.
    bound, lacking = bind_slot(
        SLOT_BOOK, subjects, _values(("solar", 18)), breaks=[5], share_default=False
    )
    assert list(bound) == ["dscr"] and lacking == []
    # «DSCR по Solar за 2026 и ICR за 2030»: у ICR своей книги нет — открытая, не Solar.
    two = _subjects(("dscr", 0), ("icr", 25))
    bound, lacking = bind_slot(SLOT_BOOK, two, _values(("solar", 5)), share_default=False)
    assert list(bound) == ["dscr"] and lacking == []
    # «по Solar: DSCR, ICR» — значение до всех частей, общая.
    head = _subjects(("dscr", 10), ("icr", 16))
    bound, _ = bind_slot(SLOT_BOOK, head, _values(("solar", 3)), share_default=False)
    assert sorted(bound) == ["dscr", "icr"]


def test_a_garbage_slot_in_a_pause_is_ignored_with_a_warning(caplog) -> None:
    import logging

    caplog.set_level(logging.WARNING, logger="finance_context_agent")
    rest = MetricRest.from_ask({"metric_slots": {"dscr": {"period": "2026"}}})
    assert rest.slots == {"dscr": {"period": []}}
    assert any("slots malformed" in r.getMessage() for r in caplog.records)


# --- Второй круг ревью: одна нормализация имени книги, признак книги явный ---


def test_book_names_compare_through_one_normalisation() -> None:
    from finance_context_agent.parts import is_open_name
    from finance_context_agent.tools import book_name_matches

    assert is_open_name("Solar_Plan.xlsx", "Solar Plan.xlsx")
    assert is_open_name("solar plan.xlsx", "SOLAR_PLAN.xlsx")
    assert is_open_name("Solar_Plan", "Solar Plan.xlsx")
    assert book_name_matches("Solar_Plan.xlsx", "solar plan.xlsx")
    assert not book_name_matches("Plan.xlsx", "Solar Plan.xlsx")


def test_a_capitalized_word_without_a_book_sign_is_not_a_book() -> None:
    for question in ("DSCR в Казахстане", "DSCR по Выручке", "DSCR по stranger"):
        _p, books, unknown = slot_values(question, BOOKS, [(0, 4)], [])
        assert _texts(books) == [] and _texts(unknown) == []


def test_an_explicit_book_word_names_an_unknown_book() -> None:
    _p, books, unknown = slot_values("DSCR по книге Stranger", BOOKS, [(0, 4)], [])
    assert _texts(unknown) == ["stranger"] and _texts(books) == []
    _p, books, unknown = slot_values("DSCR в файле Stranger", BOOKS, [(0, 4)], [])
    assert _texts(unknown) == ["stranger"]
    _p, books, _u = slot_values("DSCR по Stranger.xlsx", BOOKS, [(0, 4)], [])
    assert _texts(books) == ["stranger.xlsx"]


def test_the_book_list_is_needed_only_with_a_book_sign() -> None:
    from finance_context_agent.parts import has_book_sign

    assert not has_book_sign("DSCR за 2026")
    assert not has_book_sign("DSCR в 2026 году")
    assert has_book_sign("DSCR по книге X")
    assert has_book_sign("DSCR в a.xlsx")
    assert has_book_sign("DSCR по Solar")


@pytest.mark.parametrize(
    "question",
    [
        "DSCR с 2026 по 2030",
        "сравни DSCR с ICR",
        "DSCR с учётом налогов",
        "DSCR со сценарием P90",
        "Total Revenue с начала проекта",
        "DSCR по модели",
    ],
)
def test_ordinary_phrases_make_no_false_book_slot(question: str) -> None:
    _p, books, unknown = slot_values(question, BOOKS, [(0, 4)], [])
    assert _texts(books) == [] and _texts(unknown) == []


# --- Агрегат и условие — слоты части (шаги 3 и 4) ---


def _bound(question: str, parts: list[tuple[str, str]]):
    """Слоты агрегата и условия частей вопроса: ``{часть: {слот: значения}}``."""
    from finance_context_agent.parts import ask_slot_values, bind_parts
    from finance_context_agent.routing import _words

    haystack = _words(question)
    hits = []
    for key, word in parts:
        start = haystack.index(word)
        hits.append((start, start + len(word), key))
    aggs, conds = ask_slot_values(question, [(s, e) for s, e, _ in hits])
    rest = bind_parts(
        MetricRest(more=[key for key, _ in parts[1:]]), question, parts[0][0],
        [key for key, _ in parts[1:]], [], hits, [], [], [], set(), menu_first=False,
        aggregates=aggs, conditions=conds,
    )
    return rest


def test_two_parts_with_different_aggregates_get_their_own() -> None:
    rest = _bound(
        "минимальный DSCR и средний ICR", [("dscr", "dscr"), ("icr", "icr")]
    )
    assert rest.slots["dscr"]["aggregate"] == ["min"]
    assert rest.slots["icr"]["aggregate"] == ["avg"]


def test_one_aggregate_for_all_parts_stays_in_the_question() -> None:
    rest = _bound("минимальные DSCR и ICR", [("dscr", "dscr"), ("icr", "icr")])
    assert "aggregate" not in str(rest.slots)


def test_conditions_are_bound_to_their_parts_and_written_into_the_part_question() -> None:
    from finance_context_agent.aggregates import detect_conditions
    from finance_context_agent.parts import part_question

    question = "DSCR ниже 1,2 и ICR выше 3"
    rest = _bound(question, [("dscr", "dscr"), ("icr", "icr")])
    assert rest.slots["dscr"]["condition"] == ["ниже 1.2"]
    assert rest.slots["icr"]["condition"] == ["выше 3"]
    own = part_question(rest, "icr", question)
    assert [(c.op, c.threshold) for c in detect_conditions(own)] == [("gt", "3")]


def test_the_part_question_has_only_its_own_aggregate_word() -> None:
    from finance_context_agent.aggregates import detect_aggregates
    from finance_context_agent.parts import part_question

    question = "минимальный DSCR и средний ICR"
    rest = _bound(question, [("dscr", "dscr"), ("icr", "icr")])
    assert detect_aggregates(part_question(rest, "dscr", question)) == ["min"]
    assert detect_aggregates(part_question(rest, "icr", question)) == ["avg"]


def test_an_aggregate_word_inside_a_row_label_is_not_a_slot() -> None:
    from finance_context_agent.parts import ask_slot_values

    question = "Average daily rate и DSCR"
    aggs, _conds = ask_slot_values(question, [(0, 18)])
    assert aggs == []


def test_a_pause_from_before_the_aggregate_slots_is_read_as_before() -> None:
    rest = MetricRest.from_ask({"metrics": ["icr"], "metric_slots": {"icr": {"period": ["2026"]}}})
    assert rest.slots == {"icr": {"period": ["2026"]}}
    rest = MetricRest.from_ask({"metric_slots": {"icr": {"aggregate": ["avg"]}}})
    assert rest.slots == {"icr": {"aggregate": ["avg"]}}
    assert MetricRest(slots=rest.slots).to_ask()["metric_slots"] == {"icr": {"aggregate": ["avg"]}}


def test_two_parts_with_periods_in_different_notations_each_keep_their_own() -> None:
    question = "маржа за Q3 2025 и выручка за 3кв. 2026"
    values = period_values(question)
    assert _texts(values) == ["q3 2025", "3кв. 2026"]
    subjects = _subjects(("маржа", question.index("маржа")), ("выручка", question.index("выручка")))
    slots, unbound = bind_slot(SLOT_PERIOD, subjects, values)
    assert unbound == []
    assert {key: slot.values for key, slot in slots.items()} == {
        "маржа": ("q3 2025",), "выручка": ("3кв. 2026",),
    }


def test_an_end_of_year_part_keeps_its_own_words_in_the_rebuilt_question() -> None:
    periods, _books, _ = slot_values("остаток на конец 2027 и ICR на 31.12.2028", BOOKS, [], [])
    assert _texts(periods) == ["на конец 2027", "на 31.12.2028"]
    assert question_with_periods("остаток на конец 2027", [periods[0].text]) == (
        "остаток на конец 2027"
    )
