"""Сбой сервиса анализа на пути показателя: ответ с gap, а не исключение из хода (фаза 6б)."""

from __future__ import annotations

import logging

import pytest

from finance_context_agent.clients.fas import FasError
from tests.fakes import FakeRanker, ScriptedModel
from tests.test_metric_or_row import ASK_ROW, DSCR_ROW, _book, _router
from tests.test_router import _UNSURE, BOOKS, JOB, _ask, _fas, _graph, _reply


@pytest.fixture(autouse=True)
def _capture(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.INFO, logger="finance_context_agent")


def _broken_fas():
    fas = _fas()
    fas.job_errors[JOB] = FasError(502, "bad_operation")
    return fas


# Политика (§7): сбой сервиса анализа на первом показателе хода — не ответ, а 503
# ``upstream_unavailable`` (``_metric_reply`` поднимает ``FasError``). Тесты закрепляют, что путь
# после меню не отличается от остальных: выбор «показатель» не роняет ход иначе, чем новый вопрос.


async def test_the_router_metric_path_raises_the_service_failure() -> None:
    ranker = FakeRanker().push("books", BOOKS).push_route("metric", metric="dscr")
    graph = _graph(ranker, fas=_broken_fas(), parser=_book(DSCR_ROW))
    with pytest.raises(FasError):
        await _ask(graph, "Какой DSCR за 2016?")


async def test_the_metric_chosen_in_the_path_menu_raises_the_same_failure() -> None:
    ranker = _router(kind_probabilities=_UNSURE)
    graph = _graph(ranker, fas=_broken_fas(), parser=_book(DSCR_ROW))
    await _ask(graph, "Какой DSCR за 2016?")
    ranker.push_metric("dscr", {"dscr": 0.9, "icr": 0.05})
    with pytest.raises(FasError):
        await _reply(graph, "1")


async def test_the_metric_chosen_in_the_metric_or_row_menu_raises_the_same_failure() -> None:
    graph = _graph(_router(), fas=_broken_fas(), parser=_book(DSCR_ROW))
    await _ask(graph, ASK_ROW)
    with pytest.raises(FasError):
        await _reply(graph, "1")


async def test_the_rules_path_raises_the_same_failure() -> None:
    ranker = FakeRanker().push("books", BOOKS).push_metric("dscr", {"dscr": 0.9, "icr": 0.05})
    model = ScriptedModel().push_text("x").push_text("y")
    graph = _graph(ranker, model=model, fas=_broken_fas(), parser=_book(DSCR_ROW), router=False)
    with pytest.raises(FasError):
        await _ask(graph, "Какой DSCR за 2016?")
