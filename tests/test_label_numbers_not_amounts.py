"""Цифры в подписях, именах листов и заметках кода не подтверждают сумму (docs/architecture.md §5).

Класс: текст, который код вписал в ответ сам (заметка о слоте из прошлого хода, подпись строки,
имя листа), не разрешает число ответа с теми же цифрами; сам текст при этом не считается
чужим числом.
"""

from __future__ import annotations

import pytest

from finance_context_agent.coverage import TurnPlan
from finance_context_agent.parts import literals_calculation
from tests.test_path_result import _check, _tool

SLOTS = ["subject", "sheet", "period", "operation"]


@pytest.mark.parametrize("slot", ["subject", "sheet"])
@pytest.mark.parametrize("number", ["42", "7", "2031", "15"])
async def test_a_number_in_a_carried_slot_does_not_prove_an_unrelated_amount(slot, number):
    verdict = await _check(
        [_tool("read_cells", numbers="facts", reads_book=True)],
        plan=TurnPlan(carried={slot: [f"Участок {number}"]}).to_state(),
        draft=f"Выручка составляет {number}.",
    )
    assert f"number:{number}" in verdict["gaps"], verdict


@pytest.mark.parametrize("slot", ["subject", "sheet"])
async def test_the_carried_note_itself_is_not_a_stray_number(slot):
    verdict = await _check(
        [_tool("read_cells", numbers="facts", reads_book=True)],
        plan=TurnPlan(carried={slot: ["Участок 42"]}).to_state(),
        draft="Показатели не найдены.",
    )
    assert "Участок 42" in verdict["draft"], verdict
    assert not any(str(gap).startswith("number:") for gap in verdict["gaps"]), verdict


@pytest.mark.parametrize("slot,word", [("subject", "Сборы"), ("sheet", "Архив")])
async def test_an_answer_kept_outside_the_topic_keeps_the_note_of_the_context(slot, word):
    verdict = await _check(
        [_tool("search_rows")], outside=True,
        plan=TurnPlan(carried={slot: [word]}).to_state(),
        draft="Уточните, что именно показать.",
    )
    assert word in verdict["draft"], verdict


@pytest.mark.parametrize("label", ["Участок 42", "Факт_2023", "Сегмент 7", "Q3 2024"])
def test_digits_inside_a_literal_label_are_not_separate_allowed_numbers(label):
    literals = literals_calculation([label])["literals"]
    assert literals == [label]
