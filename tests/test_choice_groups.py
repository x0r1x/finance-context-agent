"""Финальный выбор из групп: sentinel не теряется, меньше двух вариантов в запрос не идёт.

Реальный адаптер T-Decision отвечает 422 на вопрос с одной опцией ещё до инференса. Тесты идут
через настоящий ``_choose_with_metrics`` и ``_row_options``; подделка роняет лишний вызов и
запрос с одной опцией.
"""

from __future__ import annotations

import logging
from typing import Any

import pytest

from finance_context_agent.clients.llm import ModelError
from finance_context_agent.clients.ranker import MAX_OPTIONS, Choice
from finance_context_agent.graph import _choose_with_metrics, _row_options
from finance_context_agent.routing import MORE_NONE, MORE_NONE_TEXT

NAMES = {"more": "какой ещё показатель"}
ALWAYS = {MORE_NONE: MORE_NONE_TEXT}


class StrictRanker:
    """Выбирает по правилу ``pick``; вопрос меньше чем с двумя вариантами — как 422 адаптера."""

    def __init__(self, pick: Any, *, calls_allowed: int | None = None) -> None:
        self.pick = pick
        self.calls: list[dict[str, list[str]]] = []
        self.calls_allowed = calls_allowed

    async def choose_many(
        self, state: str, questions: dict[str, tuple[str, dict[str, str]]]
    ) -> dict[str, Choice]:
        self.calls.append({name: list(criteria) for name, (_t, criteria) in questions.items()})
        assert self.calls_allowed is None or len(self.calls) <= self.calls_allowed, "лишний вызов"
        answers = {}
        for name, (_text, criteria) in questions.items():
            if len(criteria) < 2:
                raise ModelError("422", status=422, body="at least two options")
            key = self.pick(name, list(criteria))
            answers[name] = Choice(key, {k: (0.9 if k == key else 0.01) for k in criteria})
        return answers


def _criteria(count: int = 35) -> dict[str, str]:
    return {f"m{i:02d}": f"показатель {i}" for i in range(count)}


def _first_stage(name: str) -> bool:
    return name.rsplit("_", 1)[-1].isdigit()


@pytest.mark.asyncio
async def test_none_left_won_in_both_groups_goes_without_one_option_request() -> None:
    ranker = StrictRanker(lambda name, keys: MORE_NONE if MORE_NONE in keys else keys[0])
    answers = await _choose_with_metrics(
        ranker, "q", {}, _criteria(), NAMES, subject="more", always=ALWAYS
    )
    assert answers["more"].key == MORE_NONE
    # Один запрос с группами; финального с одной опцией нет (модель не зовём).
    assert len(ranker.calls) == 1


@pytest.mark.asyncio
async def test_two_different_winners_final_question_keeps_sentinel() -> None:
    def pick(name: str, keys: list[str]) -> str:
        if not _first_stage(name):
            return "m00"
        return "m00" if name.endswith("_1") else "m30"

    ranker = StrictRanker(pick)
    await _choose_with_metrics(ranker, "q", {}, _criteria(), NAMES, subject="more", always=ALWAYS)
    final = ranker.calls[1]["more"]
    assert set(final) == {"m00", "m30", MORE_NONE}


@pytest.mark.asyncio
async def test_none_left_lost_in_groups_is_still_in_final() -> None:
    def pick(name: str, keys: list[str]) -> str:
        if not _first_stage(name):
            return "m00"
        return "m00" if name.endswith("_1") else "m30"

    ranker = StrictRanker(pick)
    await _choose_with_metrics(ranker, "q", {}, _criteria(), NAMES, subject="more", always=ALWAYS)
    assert MORE_NONE in ranker.calls[1]["more"]


@pytest.mark.asyncio
async def test_one_valid_winner_and_sentinel_is_a_real_two_option_question() -> None:
    def pick(name: str, keys: list[str]) -> str:
        if _first_stage(name) and name.endswith("_2"):
            return MORE_NONE
        return "m00" if "m00" in keys else MORE_NONE

    ranker = StrictRanker(pick)
    await _choose_with_metrics(ranker, "q", {}, _criteria(), NAMES, subject="more", always=ALWAYS)
    assert set(ranker.calls[1]["more"]) == {"m00", MORE_NONE}


@pytest.mark.asyncio
async def test_one_item_last_group_without_sentinel_is_not_sent_alone() -> None:
    # 51 вариант без sentinel: части 25 + 25 + 1. Часть из одного — лидер без вызова модели.
    ranker = StrictRanker(lambda name, keys: keys[0])
    answers = await _choose_with_metrics(
        ranker, "q", {}, _criteria(51), {"metric": "какой"}, subject="metric"
    )
    assert all(len(c) >= 2 for call in ranker.calls for c in call.values())
    assert answers["metric"].key == "m00"


@pytest.mark.asyncio
async def test_row_options_through_groups_keep_two_options() -> None:
    catalog = [
        {"label": f"Строка номер {i}", "sheet": "Лист", "kind": "fact", "label_path": []}
        for i in range(40)
    ]
    options, _rows = _row_options(catalog)
    assert len(options) == 40 > MAX_OPTIONS
    ranker = StrictRanker(lambda name, keys: keys[0])
    answers = await _choose_with_metrics(
        ranker, "q", {}, options, {"row": "какая строка"}, subject="row"
    )
    assert answers["row"].key in options
    assert all(len(c) >= 2 for call in ranker.calls for c in call.values())


@pytest.mark.asyncio
async def test_final_options_count_is_logged(caplog: pytest.LogCaptureFixture) -> None:
    ranker = StrictRanker(lambda name, keys: MORE_NONE if MORE_NONE in keys else keys[0])
    with caplog.at_level(logging.INFO):
        await _choose_with_metrics(
            ranker, "q", {}, _criteria(), NAMES, subject="more", always=ALWAYS
        )
    text = caplog.text
    assert "choice final subject=more" in text and "options=1" in text
    assert "skip_model" in text


@pytest.mark.asyncio
async def test_single_option_without_groups_is_not_sent_to_the_model() -> None:
    ranker = StrictRanker(lambda name, keys: keys[0], calls_allowed=0)
    answers = await _choose_with_metrics(
        ranker, "q", {}, {"Occupancy": "Occupancy"}, {"row": "какая строка"}, subject="row"
    )
    assert answers["row"].key == "Occupancy"
    assert ranker.calls == []


@pytest.mark.asyncio
async def test_single_option_with_sentinel_without_groups_is_a_two_option_question() -> None:
    ranker = StrictRanker(lambda name, keys: keys[0])
    await _choose_with_metrics(
        ranker, "q", {}, {"dscr": "DSCR"}, NAMES, subject="more", always=ALWAYS
    )
    assert [len(c) for c in ranker.calls[0].values()] == [2]
