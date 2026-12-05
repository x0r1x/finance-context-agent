"""Шаг 7 фазы 6в: рейтинги. «Самый слабый период» — период экстремума (или вопрос о нём),
«самые большие статьи» — честное «рейтинга строк нет» с gap, без вызовов и без выдуманного списка.
"""

from __future__ import annotations

import logging

import pytest

from finance_context_agent.aggregates import (
    KIND_ARGMAX,
    KIND_ARGMIN,
    detect_aggregates,
    which_without_extremum,
)
from finance_context_agent.rankings import RANKING_ROWS_GAP, wants_rows_ranking
from tests.fakes import FakeRanker
from tests.test_router import _ask
from tests.test_why_direction import _graph, _parser


@pytest.fixture(autouse=True)
def _capture(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.INFO, logger="finance_context_agent")


@pytest.mark.parametrize(
    "question",
    [
        "Самые большие статьи расходов",
        "Какие самые крупные статьи расходов в 2028?",
        "Топ-5 статей расходов",
        "Top 3 cost lines",
        "Наибольшие строки расходов по книге",
        "Самые маленькие статьи доходов",
    ],
)
def test_a_ranking_of_rows_is_recognised(question: str) -> None:
    assert wants_rows_ranking(question)


@pytest.mark.parametrize(
    "question",
    [
        "Какой DSCR в 2028?",
        "В каком году DSCR минимальный?",
        "Что сильнее всего повлияло на Cash available for sweep?",
        "Покажи статьи расходов",
        "Топ менеджмент проекта",
    ],
)
def test_an_ordinary_question_is_not_a_ranking_of_rows(question: str) -> None:
    assert not wants_rows_ranking(question)


@pytest.mark.parametrize(
    ("question", "kind"),
    [
        ("Какой самый большой год по выручке?", KIND_ARGMAX),
        ("Какой самый высокий период по DSCR?", KIND_ARGMAX),
        ("Какой самый маленький квартал по выручке?", KIND_ARGMIN),
        ("Какой самый низкий год по DSCR?", KIND_ARGMIN),
    ],
)
def test_a_size_superlative_over_periods_is_the_period_of_the_extremum(
    question: str, kind: str
) -> None:
    assert detect_aggregates(question) == [kind]


@pytest.mark.parametrize(
    "question",
    ["Какой самый слабый период по DSCR?", "Какой год самый сильный по выручке?",
     "Какой самый лучший квартал по DSCR?", "Какой худший период по выручке?"],
)
def test_a_judgement_superlative_over_periods_asks_which_extremum(question: str) -> None:
    # «Слабый» для DSCR — минимум, для долга — максимум: направление не угадывается.
    assert detect_aggregates(question) == []
    assert which_without_extremum(question)


async def test_a_ranking_of_rows_is_named_unsupported_and_nobody_is_called(
    caplog: pytest.LogCaptureFixture,
) -> None:
    ranker = FakeRanker()
    parser = _parser()
    snap = await _ask(_graph(ranker, parser), "Какие самые большие статьи расходов в 2028?")
    assert RANKING_ROWS_GAP in snap.values["gaps"]
    assert snap.values["satisfactory"] is False
    assert "рейтинг" in snap.values["draft"].lower()
    assert ranker.calls == []
    assert parser.trace_calls == []
    assert any("ranking rows unsupported" in r.getMessage() for r in caplog.records)
