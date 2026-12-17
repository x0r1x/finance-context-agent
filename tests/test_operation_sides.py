"""Изменение строки: стороны сравнения берутся из вопроса, а не из порядка дат."""

import pytest

from finance_context_agent.periods import period_pair_role, period_spans
from tests.fakes import observation
from tests.test_operations import _ask, _book, _row

LABEL = "Маржа по сегменту B"


@pytest.mark.parametrize(("text", "role"), [
    ("с 2024 по 2025", "listed"), ("2024 и 2025", "listed"), ("с 2024 к 2025", "base"),
    ("2024 к 2025", "compared"), ("в 2024 относительно 2025", "compared"),
    ("в 2024 относительно значения за 2025", "unclear"),
    ("в 2024 против уровня 2025", "unclear"), ("в 2024 выше, чем в 2025", "unclear"),
])
def test_an_unread_comparison_is_not_a_list(text, role):
    assert period_pair_role(text, period_spans(text)) == role


@pytest.mark.parametrize("words", [
    "в 2022 относительно значения за 2023", "в 2022 по сравнению с уровнем 2023",
])
async def test_an_unread_base_is_never_replaced_by_the_calendar(words):
    book = _book([_row("m", LABEL)], {"m": [
        observation("m", "2022", "100", "B5"), observation("m", "2023", "125", "C5"),
    ]})
    snap, _ = await _ask(book, f"На сколько процентов изменилась {LABEL} {words}?")
    assert "+25.00%" not in snap.values["draft"], snap.values["draft"]
    assert snap.values["gaps"] and not snap.values["satisfactory"]
