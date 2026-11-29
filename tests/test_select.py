"""Правила формы вопроса: имя книги в тексте и просьба показать список книг."""

from __future__ import annotations

import pytest

from finance_context_agent.select import first_xlsx, is_book_list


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
