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


OTHER = "Выручка сегмента A"


@pytest.mark.parametrize(("question", "expected"), [
    # Вторая часть вопроса не отменяет сторон сравнения: ни своим периодом, ни второй строкой.
    (f"На сколько процентов изменилась {LABEL} в 2022 к 2023, и какая {OTHER} за 2023?", "-20.00%"),
    (f"На сколько процентов изменилась {LABEL} в 2022 к 2023, и какая {OTHER} за 2024?", "-20.00%"),
    (f"Какая {OTHER} за 2024 и на сколько процентов изменилась {LABEL} в 2022 к 2023?", "-20.00%"),
    (f"На сколько процентов изменились {LABEL} и {OTHER} в 2022 к 2023?", "-20.00%"),
    (f"На сколько процентов изменилась {LABEL} с 2022 по 2023, и какая {OTHER} за 2023",
     "+25.00%"),
    (f"На сколько процентов изменилась {LABEL} в 2022 относительно значения за 2023, "
     f"и какая {OTHER} за 2023?", ""),
    (f"На сколько процентов изменилась {LABEL} в 2022 против уровня 2023, "
     f"и какая {OTHER} за 2024?", ""),
    (f"На сколько процентов изменилась {LABEL} в 2022 к 2023 и в 2023 к 2022?", ""),
    # Стороны — по ключам периодов: дата конца года тоже сторона.
    (f"На сколько процентов изменилась {LABEL} на 31.12.2022 к 31.12.2023?", "-20.00%"),
    (f"На сколько процентов изменилась {LABEL} на 31.12.2023 к 31.12.2022?", "+25.00%"),
])
async def test_the_second_part_never_brings_the_calendar_back(question, expected):
    cells = {"m": ("100", "125", "150"), "o": ("400", "500", "600")}
    book = _book([_row("m", LABEL), _row("o", OTHER)], {key: [
        observation(key, str(2022 + at), value, f"{column}{5 if key == "m" else 9}")
        for at, (column, value) in enumerate(zip("BCD", values, strict=True))
    ] for key, values in cells.items()})
    snap, _ = await _ask(book, question)
    draft = snap.values["draft"]
    wrong = {"-20.00%", "+25.00%"} - {expected}
    assert not any(sign in draft for sign in wrong), draft
    assert expected in draft, draft
    if not expected:
        assert snap.values["gaps"] and not snap.values["satisfactory"]
