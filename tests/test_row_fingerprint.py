"""Шаблон строки парсера (``class: null``, входов нет) не выдаём за формулу введённой ячейки."""

import pytest

from finance_context_agent.citations import formula_text_of
from finance_context_agent.graph import _adjustments_table
from finance_context_agent.tools import _public_observation


def _point(period: str, text: str, kind: str | None, inputs: list[dict] | None = None) -> dict:
    return {
        "sheet": "Вводные", "section": "", "label": "Доля брака", "period_id": period,
        "value": "0.2", "source": {"sheet": "Вводные", "cell": "F12"},
        "formula": {"text": text, "class": kind, "precedents": inputs or []},
    }


TYPED = _point("2015", "=R[0]C[-1]-0.5%", None)
LINKED = _point("2017", "Y561-0.5%", "rollforward", [{"cell": "Y561", "depth": 1}])
NO_LINKS = _point("2016", "21%+3%", "hardcoded")


@pytest.mark.parametrize(("item", "text"), [
    (TYPED, ""), (LINKED, "Y561-0.5%"), (NO_LINKS, "21%+3%"),
    ({"formula": {"text": "A1+B1"}}, "A1+B1"), ({"formula": None}, ""), ({}, ""),
])
def test_only_the_cell_own_formula_is_read(item: dict, text: str) -> None:
    assert formula_text_of(item) == text
    assert _public_observation(item)["formula"]["text"] == text


def test_a_typed_number_in_a_formula_row_is_named_as_a_number() -> None:
    table = _adjustments_table([TYPED, LINKED, {**LINKED, "period_id": "2018"}])
    assert "R[0]C[-1]" not in table
    assert "| 2015 |" in table
