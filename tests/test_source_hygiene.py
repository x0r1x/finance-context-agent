"""Гигиена исходников: управляющие символы в коде (случайный `\b` вместо `\\b` в raw-строке)."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from finance_context_agent.parts import has_book_sign

ROOT = Path(__file__).resolve().parent.parent
_CONTROL = re.compile("[\x00-\x08\x0b\x0c\x0e-\x1f]")


def test_no_control_characters_in_sources() -> None:
    bad: list[str] = []
    for folder in ("src", "tests"):
        for path in sorted((ROOT / folder).rglob("*.py")):
            for number, line in enumerate(path.read_text(encoding="utf-8").split("\n"), 1):
                if _CONTROL.search(line):
                    bad.append(f"{path.relative_to(ROOT)}:{number}")
    assert not bad, f"управляющие символы в файлах: {bad}"


@pytest.mark.parametrize(
    "question", ["Выручка из Budget_2024.xlsx", "Прогноз 2025.xlsx сколько", "Budget_2024.xlsx"]
)
def test_a_bare_xlsx_name_is_a_book_sign(question: str) -> None:
    assert has_book_sign(question)
