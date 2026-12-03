"""Правила формы вопроса: имя книги в тексте и просьба показать список книг."""

from __future__ import annotations

import pytest

from finance_context_agent.periods import calendar_years_in_question, periods_from_question
from finance_context_agent.select import first_xlsx, is_book_list, without_file_names, xlsx_names


@pytest.mark.parametrize(
    "name", ["plan-2026.xlsx", "Q1-2026.xlsx", "2026-v2.xlsx", "(2026).xlsx", "plan_2026.xlsx"]
)
def test_a_year_in_a_file_name_is_not_a_period_of_the_question(name: str) -> None:
    question = f"DSCR из {name}"
    assert without_file_names(question).split() == ["DSCR", "из"]
    assert calendar_years_in_question(question) == []
    assert periods_from_question(question, []) == []
    assert calendar_years_in_question(f"{question} за 2027") == [{"year": "2027"}]


def test_every_book_name_is_found_in_the_order_of_the_text_without_repeats() -> None:
    question = "Сравни DSCR в b.xlsx, a.XLSM и b.xlsx, потом c.xls и B.XLSX"
    assert xlsx_names(question) == ["b.xlsx", "a.XLSM", "c.xls"]
    assert first_xlsx(question) == "b.xlsx"


def test_a_question_without_a_book_name_has_no_names() -> None:
    assert xlsx_names("Какой DSCR в 2030?") == []
    assert first_xlsx("Какой DSCR в 2030?") == ""


@pytest.mark.parametrize(
    ("question", "name"),
    [
        ("Какой DSCR в budget.xls?", "budget.xls"),
        ("саммари budget.xlsm", "budget.xlsm"),
        ("покажи budget.XLSX", "budget.XLSX"),
        ("открой budget.xlsx", "budget.xlsx"),
        ("Какой DSCR в 2030?", ""),
    ],
)
def test_a_book_name_is_found_whole_for_every_accepted_extension(question: str, name: str) -> None:
    # Короткое расширение не должно обрезать длинное: .xls внутри .xlsx.
    assert first_xlsx(question) == name


@pytest.mark.parametrize("name", ["a.xlsx", "a.xlsm", "a.xls"])
def test_a_question_naming_a_book_is_not_a_book_list(name: str) -> None:
    assert not is_book_list(f"какие книги, кроме {name}?")
    assert is_book_list("какие книги есть?")
