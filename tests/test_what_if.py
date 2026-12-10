"""Шаг 11 фазы 6в: «что если» — честное «не поддержано» вместо подмены вопроса.

Пересчёта модели с подменёнными входами нет ни в сервисе анализа, ни в парсере. Гипотеза
отбрасывается из вопроса, спрошенное считается обычным путём, ответ говорит об этом строкой и
gap ``what_if_unsupported``. Без спрошенного или без входов — уточнение текстом.
"""

from __future__ import annotations

import logging

import pytest

from finance_context_agent.trace_words import WHAT_IF_GAP, WHAT_IF_NOTE
from finance_context_agent.turn import new_turn_input
from tests.fakes import FakeRanker
from tests.test_metric_turn import _analysis, _book, _fas, _graph, _ranker, _ratio, _turn
from tests.test_router import _UNSURE, BOOKS, _reply, _traffic_parser
from tests.test_router import _graph as _router_graph
from tests.test_router import _ranker as _routed

BOOKS_FAS = {"books": 0.95, "other": 0.01}
HYPOTHESIS = "Какой DSCR в 2015, если ставка будет 12%?"


@pytest.fixture(autouse=True)
def _capture(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.INFO, logger="finance_context_agent")


async def test_a_hypothesis_shows_the_current_value_and_says_it_was_not_recalculated(
    caplog: pytest.LogCaptureFixture,
) -> None:
    fas = _fas(_analysis([_ratio("2015", 1.88)]))
    snap = await _turn(_graph(fas, _ranker(), parser=_book()), HYPOTHESIS)
    text = snap.values["draft"]
    assert "1.88" in text
    assert WHAT_IF_NOTE in text
    assert WHAT_IF_GAP in snap.values["gaps"]
    assert snap.values["satisfactory"] is False
    # Дальше по ходу вопрос уже без гипотезы: так считает и пауза, и повторный вход в модель.
    assert snap.values["question"] == "Какой DSCR в 2015?"
    assert "what if outcome=unsupported kind=hypothesis rest=yes clauses=1" in [
        r.getMessage() for r in caplog.records
    ]


async def test_a_question_without_a_hypothesis_has_no_note() -> None:
    fas = _fas(_analysis([_ratio("2015", 1.88)]))
    snap = await _turn(_graph(fas, _ranker(), parser=_book()), "Какой DSCR в 2015?")
    assert WHAT_IF_NOTE not in snap.values["draft"]
    assert WHAT_IF_GAP not in snap.values["gaps"]


async def test_the_note_of_one_turn_does_not_reach_the_next() -> None:
    fas = _fas(_analysis([_ratio("2015", 1.88)]))
    ranker = _ranker()
    ranker.push("books", BOOKS_FAS).push_metric("dscr", {"dscr": 0.90, "icr": 0.05})
    graph = _graph(fas, ranker, parser=_book())
    await _turn(graph, HYPOTHESIS)
    snap = await _turn(graph, "Какой DSCR в 2015?")
    assert WHAT_IF_NOTE not in snap.values["draft"]
    assert snap.values["what_if"] is False


async def test_a_bare_what_if_asks_what_to_change_and_calls_nobody() -> None:
    ranker = FakeRanker()
    graph = _graph(_fas(), ranker, parser=_book())
    snap = await _turn(graph, "Что если?")
    text = snap.values["draft"]
    assert "Какие входы" in text
    assert "не поддержан" in text
    assert ranker.calls == []
    assert snap.values["satisfactory"] is True


async def test_a_scenario_without_inputs_asks_which_inputs_to_change() -> None:
    graph = _graph(_fas(), FakeRanker(), parser=_book())
    snap = await _turn(graph, "Сделай пессимистичный сценарий")
    assert "Какие входы" in snap.values["draft"]


async def test_a_hypothesis_without_a_subject_says_nothing_was_recalculated() -> None:
    graph = _graph(_fas(), FakeRanker(), parser=_book())
    snap = await _turn(graph, "Что если ставка 12%?")
    text = snap.values["draft"]
    assert text.startswith(WHAT_IF_NOTE.split(":")[0])
    assert "Назовите показатель или строку" in text
    assert WHAT_IF_GAP in snap.values["gaps"]
    assert snap.values["satisfactory"] is False


async def test_the_note_survives_a_menu_pause_and_the_chosen_path() -> None:
    ranker = _routed("metric", kind_probabilities=_UNSURE)
    graph = _router_graph(ranker, parser=_traffic_parser())
    await graph.ainvoke(
        new_turn_input("Покажи Traffic Evolution, если WACC будет 9%", "job-1"),
        {"configurable": {"thread_id": "t"}, "recursion_limit": 40},
        durability="sync",
    )
    snap = await _reply(graph, "2")
    text = snap.values["draft"]
    assert "1000" in text
    assert WHAT_IF_NOTE in text
    assert WHAT_IF_GAP in snap.values["gaps"]


async def test_the_note_survives_declining_the_menu() -> None:
    ranker = _routed("metric", kind_probabilities=_UNSURE)
    graph = _router_graph(ranker, parser=_traffic_parser())
    await graph.ainvoke(
        new_turn_input("Покажи Traffic Evolution, если WACC будет 9%", "job-1"),
        {"configurable": {"thread_id": "t"}, "recursion_limit": 40},
        durability="sync",
    )
    snap = await _reply(graph, "0")
    assert WHAT_IF_GAP in snap.values["gaps"]


async def test_a_new_question_after_the_menu_starts_clean() -> None:
    ranker = _routed("metric", kind_probabilities=_UNSURE)
    graph = _router_graph(ranker, parser=_traffic_parser())
    await graph.ainvoke(
        new_turn_input("Покажи Traffic Evolution, если WACC будет 9%", "job-1"),
        {"configurable": {"thread_id": "t"}, "recursion_limit": 40},
        durability="sync",
    )
    ranker.push("books", BOOKS).push_answers({"follow": ("no", {"no": 0.9})}).push_route("row")
    snap = await _reply(graph, "Покажи Traffic Evolution")
    assert snap.values.get("what_if") is False
    assert WHAT_IF_NOTE not in snap.values["draft"]


async def test_a_pause_without_the_what_if_field_is_read_as_no_hypothesis() -> None:
    # Чекпоинт старой версии: поля ``what_if`` нет вовсе.
    ranker = _routed("metric", kind_probabilities=_UNSURE)
    graph = _router_graph(ranker, parser=_traffic_parser())
    payload = new_turn_input("Покажи Traffic Evolution", "job-1")
    payload.pop("what_if")
    await graph.ainvoke(
        payload, {"configurable": {"thread_id": "t"}, "recursion_limit": 40}, durability="sync"
    )
    snap = await _reply(graph, "2")
    assert "1000" in snap.values["draft"]
    assert WHAT_IF_NOTE not in snap.values["draft"]


# --- ответ на «Что если?»: входы гипотезы и время жизни флага ------------------------------------


def _plain_graph(*texts: str):
    """Правила по словам без сервиса анализа и CLM: ход после «Что если?» идёт обычным путём."""
    from tests.fakes import ScriptedModel

    model = ScriptedModel()
    for text in texts:
        model.push_text(text)
    return _graph(None, None, model=model, parser=_book())


async def _say(graph, question: str, thread: str = "t"):
    from finance_context_agent.turn import run_config
    from tests.test_metric_turn import JOB

    await graph.ainvoke(new_turn_input(question, JOB), run_config(thread), durability="sync")
    return await graph.aget_state(run_config(thread))


async def test_the_answer_to_a_bare_what_if_is_named_as_not_recalculated(
    caplog: pytest.LogCaptureFixture,
) -> None:
    graph = _plain_graph("перевод", "Нет данных.", "Нет данных.")
    opened = await _say(graph, "Что если?")
    assert opened.values["what_if_open"] is True
    snap = await _say(graph, "ставка 12%")
    assert WHAT_IF_NOTE in snap.values["draft"]
    assert "Не пересчитано: входы из вашего ответа." in snap.values["draft"]
    assert WHAT_IF_GAP in snap.values["gaps"]
    assert snap.values["what_if_open"] is False
    assert "what if outcome=unsupported kind=answer rest=yes" in [
        r.getMessage() for r in caplog.records
    ]


async def test_a_message_without_inputs_after_a_bare_what_if_is_an_ordinary_question(
    caplog: pytest.LogCaptureFixture,
) -> None:
    graph = _plain_graph("перевод", "Нет данных.", "Нет данных.")
    await _say(graph, "Что если?")
    snap = await _say(graph, "Привет")
    assert WHAT_IF_NOTE not in snap.values["draft"]
    assert WHAT_IF_GAP not in snap.values["gaps"]
    assert snap.values["what_if_open"] is False
    assert "what if open dropped reason=not_inputs" in [r.getMessage() for r in caplog.records]


async def test_the_open_flag_lives_exactly_one_next_turn() -> None:
    graph = _plain_graph("перевод", "Нет данных.", "Нет данных.", "перевод", "Нет данных.")
    await _say(graph, "Что если?")
    await _say(graph, "Привет")
    # Третий ход: числа уже не входы гипотезы, флага нет.
    snap = await _say(graph, "ставка 12%")
    assert snap.values["what_if_open"] is False
    assert WHAT_IF_NOTE not in snap.values["draft"]
    assert WHAT_IF_GAP not in snap.values["gaps"]


async def test_the_open_flag_is_spent_by_a_turn_that_ends_in_a_menu_pause() -> None:
    ranker = _routed("metric", kind_probabilities=_UNSURE)
    graph = _router_graph(ranker, parser=_traffic_parser())
    config = {"configurable": {"thread_id": "t"}, "recursion_limit": 40}
    await graph.ainvoke(new_turn_input("Что если?", "job-1"), config, durability="sync")
    assert (await graph.aget_state(config)).values["what_if_open"] is True
    # Второй ход кончается меню пути: флаг потрачен уже на этом ходе, а не на ответе меню.
    await graph.ainvoke(
        new_turn_input("Покажи Traffic Evolution", "job-1"), config, durability="sync"
    )
    paused = await graph.aget_state(config)
    assert paused.values["ask"]
    assert paused.values["what_if_open"] is False
