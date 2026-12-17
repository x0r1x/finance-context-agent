"""Изменение строки: стороны сравнения из вопроса и одна шкала на все периоды."""

import pytest

from finance_context_agent.periods import (
    annual_exclusion_scope,
    period_pair_role,
    period_spans,
)
from tests.fakes import observation
from tests.test_operations import _ask, _book, _row

LABEL = "Маржа по сегменту B"


def _mixed(first, second):
    """Ячейка без единицы рядом с ячейкой «тыс.»: парсер умножил на тысячу только вторую."""
    return _book([_row("m", LABEL)], {"m": [
        observation("m", "2022", "100", "B5", scale_factor=first,
                    scale="thousand" if first else "unit",
                    normalized="100000" if first else "100"),
        observation("m", "2023", "125", "C5", scale_factor=second,
                    scale="thousand" if second else "unit",
                    normalized="125000" if second else "125"),
    ]})


@pytest.mark.parametrize(("first", "second", "noted"), [
    (None, 1000, "2022"), (1000, None, "2023"), (1000, 1000, None), (None, None, None),
])
async def test_growth_uses_one_scale_and_names_the_assumed_unit(first, second, noted):
    snap, _ = await _ask(
        _mixed(first, second), f"На сколько процентов выросла {LABEL} с 2022 по 2023?",
    )
    text = snap.values["draft"]
    assert "+25.00%" in text, text
    assert (f"за {noted} единица в книге не указана" in text) if noted else (
        "единица в книге не указана" not in text
    )
    assert not snap.values["gaps"]


@pytest.mark.parametrize(("text", "role"), [
    ("с 2024 по 2025", "listed"), ("2024 и 2025", "listed"), ("с 2024 к 2025", "base"),
    ("2024 к 2025", "compared"), ("в 2024 относительно 2025", "compared"),
    ("в 2024 относительно значения за 2025", "unclear"),
    ("за 2024 и прибыль от продаж за 2025", "listed"),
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


@pytest.mark.parametrize(("words", "unread"), [
    ("без первых двух лет", True), ("не включая Q3", True), ("не считая неполного 2021", True),
    ("без НДС 2023", False), ("без налога 2022 года", False), ("без субсидий за 2021", False),
    ("без дофинансирования", False),
])
def test_only_an_excluded_period_is_an_unread_exclusion(words, unread):
    assert annual_exclusion_scope(f"Минимум по складу {words}", grouped_years=True)[2] is unread
