"""Названный лист — обязательный источник показателя (docs/architecture.md §8, «Операция»).

Строгая подделка сервиса анализа: любой вызов `ratios` — ошибка теста. Книги синтетические.
Класс: «возьми показатель с листа X» не уходит в расчёт сервиса анализа, пока на листе X есть или
может быть готовая строка; нет её — ответ говорит это и называет gap.
"""

from __future__ import annotations

import logging

import pytest

from tests.fakes import FakeParser, FakeRanker, catalog_row, observation
from tests.test_metric_or_row import _router
from tests.test_router import JOB, _ask, _fas, _graph

VALUES = {"values": 0.95, "structure": 0.03, "reading": 0.02}


@pytest.fixture(autouse=True)
def _capture(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.INFO, logger="finance_context_agent")


def _book(*rows: tuple[str, str, str, str, list[str]]) -> FakeParser:
    """Книга: ``(ключ, подпись, лист, значение 2016, путь раздела)``; у строки одна ячейка."""
    parser = FakeParser()
    parser.axes = [{"id": "forecast", "periods": [{"period_key": "2016"}]}]
    parser.rows[JOB] = [
        catalog_row(key, label, sheet=sheet, concept=None, label_path=path)
        for key, label, sheet, _value, path in rows
    ]
    for number, (key, label, _sheet, value, _path) in enumerate(rows, start=5):
        parser.observations[(JOB, key)] = [
            observation(key, "2016", value, f"B{number}", label=label)
        ]
    return parser


def _meaning(label: str, p_yes: float) -> list[dict]:
    return [
        {"row": (label, {label: 0.9})},
        {"verify": ("yes" if p_yes >= 0.5 else "no", {"yes": p_yes, "no": 1 - p_yes})},
    ]


def _ranker(*answers: dict) -> FakeRanker:
    ranker = _router()
    for answer in answers:
        ranker.push_answers(answer)
    return ranker


SHEET = "Covenants_Summary"
OTHER = "Base_Case"
ASK = f"Покажи DSCR за 2016 на листе {SHEET}"


async def test_a_ready_row_with_the_metric_name_is_read_from_the_named_sheet_only():
    fas = _fas()
    parser = _book(
        ("a", "DSCR", OTHER, "9.99", []),
        ("b", "DSCR", SHEET, "1.25", []),
    )
    snap = await _ask(_graph(_router(), fas=fas, parser=parser), ASK)
    text = snap.values["draft"]
    assert fas.ratio_calls == []
    assert "1.25" in text and "9.99" not in text, text
    assert snap.next == ()


@pytest.mark.parametrize("count", [2, 3, 4])
async def test_a_row_with_another_label_on_the_named_sheet_is_found_by_meaning(count):
    fas = _fas()
    rows = [("a", "DSCR", OTHER, "9.99", [])]
    rows += [(f"r{i}", f"Покрытие долга {i}", SHEET, f"1.{i}5", []) for i in range(count)]
    ranker = _ranker(*_meaning("Покрытие долга 0", 0.9))
    ranker.push("values", VALUES)
    snap = await _ask(_graph(ranker, fas=fas, parser=_book(*rows)), ASK)
    text = snap.values["draft"]
    assert fas.ratio_calls == []
    assert "1.05" in text and "9.99" not in text, text


async def test_a_sheet_without_the_row_says_so_and_does_not_calculate_silently():
    fas = _fas()
    parser = _book(
        ("a", "DSCR", OTHER, "9.99", []),
        ("b", "Выручка", SHEET, "100", []),
        ("c", "Расходы", SHEET, "70", []),
    )
    ranker = _ranker(*_meaning("Выручка", 0.1))
    snap = await _ask(_graph(ranker, fas=fas, parser=parser), ASK)
    text = snap.values["draft"]
    assert fas.ratio_calls == []
    assert f"На листе «{SHEET}» готовой строки показателя" in text, text
    assert "посчитай" in text
    assert f"named_source_without_value:{SHEET}" in snap.values["gaps"]
    assert "9.99" not in text
    assert snap.values["satisfactory"] is False


async def test_a_sheet_that_the_book_does_not_have_is_named_and_nothing_is_calculated():
    fas = _fas()
    parser = _book(("a", "DSCR", OTHER, "9.99", []))
    snap = await _ask(
        _graph(_router(), fas=fas, parser=parser), "Покажи DSCR за 2016 на листе «Nowhere»"
    )
    assert fas.ratio_calls == []
    assert "Nowhere" in snap.values["draft"]
    assert "sheet_absent:Nowhere" in snap.values["gaps"]


async def test_two_rows_with_the_name_in_different_sections_of_the_sheet_are_both_shown():
    # Слова имени листа («Covenants» в «Covenants_Summary») не названия разделов: раздел не
    # выбирается молча, обе строки показаны каждая со своим разделом.
    fas = _fas()
    parser = _book(
        ("a", "DSCR", SHEET, "1.11", ["Covenants", "DSCR"]),
        ("b", "DSCR", SHEET, "2.22", ["Projections", "DSCR"]),
    )
    snap = await _ask(_graph(_router(), fas=fas, parser=parser), ASK)
    text = snap.values["draft"]
    assert fas.ratio_calls == []
    assert "1.11" in text and "2.22" in text, text
    assert "Covenants / DSCR" in text and "Projections / DSCR" in text


async def test_a_methodology_ask_still_goes_to_the_two_item_menu_with_a_named_sheet():
    parser = _book(("b", "DSCR", SHEET, "1.25", []))
    snap = await _ask(
        _graph(_router(), fas=_fas(), parser=parser), f"Посчитай DSCR за 2016 на листе {SHEET}"
    )
    assert snap.next == ("ask_user",)
    assert [item["kind"] for item in snap.values["ask"]["options"]] == ["metric", "row"]


async def test_a_metric_without_a_named_sheet_is_not_affected():
    fas = _fas()
    parser = _book(("a", "DSCR", OTHER, "9.99", []))
    snap = await _ask(_graph(_router(), fas=fas, parser=parser), "Покажи DSCR за 2016")
    assert "9.99" in snap.values["draft"]
    assert "named_source_without_value" not in " ".join(snap.values["gaps"])


@pytest.mark.parametrize(
    ("question", "gone"),
    [
        ("Покажи DSCR на листе Covenants_Summary", "covenants"),
        ("Покажи DSCR на листе covenants summary", "covenants"),
        ("Покажи DSCR за 2016, лист «Covenants_Summary», по компании", "summary"),
    ],
)
def test_the_words_of_a_named_sheet_are_not_left_for_the_row_search(question, gone):
    from finance_context_agent.sheets import without_named_sheets

    found = without_named_sheets(question, frozenset({SHEET}))
    assert gone not in found.casefold() and "DSCR" in found


@pytest.mark.parametrize(
    ("sheet", "label"),
    [
        ("Свод", "Свод комиссий"),
        ("Резерв_1", "Резерв 1 на конец года"),
        ("Капитал", "Капитал к выплате"),
    ],
)
@pytest.mark.parametrize("form", ["на листе «{sheet}»", "лист {sheet}", "на вкладке «{sheet}»"])
def test_a_label_that_starts_with_the_sheet_name_stays_whole(sheet, label, form):
    from finance_context_agent.sheets import without_named_sheets

    question = f"Покажи {label} {form.format(sheet=sheet)}"
    found = without_named_sheets(question, frozenset({sheet}))
    assert label in found and sheet.replace("_", " ") not in found.replace(label, "")
