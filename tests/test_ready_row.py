"""Готовая строка книги вместо расчёта каталога: подпись равна имени показателя (§8, «Операция»).

Строгая подделка сервиса анализа: любой вызов `ratios` — ошибка теста. Книги синтетические.
"""

from __future__ import annotations

import logging

import pytest

from finance_context_agent.routing import asks_methodology
from tests.fakes import catalog_row
from tests.test_metric_or_row import _book, _router
from tests.test_router import JOB, _ask, _fas, _graph


@pytest.fixture(autouse=True)
def _capture(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.INFO, logger="finance_context_agent")


EXACT = ("dscr_row", "DSCR", "1.25")


async def test_a_row_labelled_like_the_metric_is_read_and_the_service_is_not_called(caplog):
    fas = _fas()
    graph = _graph(_router(), fas=fas, parser=_book(EXACT))
    snap = await _ask(graph, "Покажи DSCR за 2016")
    assert fas.ratio_calls == []
    assert snap.next == () and "1.25" in snap.values["draft"]
    assert "router metric_or_row ready row=yes rows=1" in [r.getMessage() for r in caplog.records]


@pytest.mark.parametrize(
    "question",
    ["Посчитай DSCR за 2016", "Покажи DSCR по методике за 2016", "Рассчитай DSCR за 2016"],
)
async def test_a_methodology_ask_keeps_the_two_item_menu(question):
    graph = _graph(_router(), fas=_fas(), parser=_book(EXACT))
    snap = await _ask(graph, question)
    assert snap.next == ("ask_user",)
    assert [item["kind"] for item in snap.values["ask"]["options"]] == ["metric", "row"]


async def test_several_rows_with_the_label_keep_the_menu():
    parser = _book(EXACT)
    parser.rows[JOB].append(catalog_row("dscr_other", "DSCR", sheet="Scenarios", concept=None))
    graph = _graph(_router(), fas=_fas(), parser=parser)
    snap = await _ask(graph, "Покажи DSCR за 2016")
    assert snap.next == ("ask_user",)


async def test_a_label_that_only_contains_the_name_keeps_the_menu():
    graph = _graph(_router(), fas=_fas(), parser=_book(("d", "DSCR covenant minimum", "1.25")))
    snap = await _ask(graph, "Покажи DSCR covenant minimum за 2016")
    assert snap.next == ("ask_user",)


def test_methodology_words_are_a_closed_list():
    assert asks_methodology("Посчитай DSCR по методике")
    assert not asks_methodology("Покажи DSCR за 2016")
    assert not asks_methodology("Какой DSCR в Scenarios_Summary")
