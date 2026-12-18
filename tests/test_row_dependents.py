"""Путь «строка»: аспект dependents идёт через то же решение направления, что и «почему» (фаза 6б).

Трассы и подписи — из ``tests/test_why_direction.py`` (настоящая книга halyard, ``Model!D27``).
CLM выбирает аспект строки: грубый (``structure``), затем тонкий (``dependents``/``inputs``).
"""

from __future__ import annotations

import logging

import pytest

import finance_context_agent.graph as graph_module
from finance_context_agent.clients.parser import ParserError
from tests.fakes import FakeRanker, observation
from tests.test_router import BOOKS, _ask, _reply
from tests.test_why_direction import (
    AFTER_MANDATORY,
    FLOOR,
    JOB,
    ORIGIN,
    ROWS,
    _direction,
    _fact,
    _graph,
    _parser,
)

QUESTION = "Какие строки книги берут значение из строки Cash available for sweep?"
_STRUCTURE = {"values": 0.02, "structure": 0.95, "reading": 0.03}


@pytest.fixture(autouse=True)
def _capture(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.INFO, logger="finance_context_agent")


def _lines(caplog: pytest.LogCaptureFixture, level: int = 0) -> list[str]:
    return [r.getMessage() for r in caplog.records if r.levelno >= level]


def _aspect(fine: str) -> FakeRanker:
    """Роутер выбрал путь «строка», затем CLM выбирает аспект: структура, затем ``fine``."""
    probabilities = {"formula": 0.03, "inputs": 0.03, "adjustments": 0.03, "dependents": 0.03}
    probabilities[fine] = 0.90
    return _routed().push("structure", _STRUCTURE).push(fine, probabilities)


def _routed() -> FakeRanker:
    return FakeRanker().push("books", BOOKS).push_route("row")


FINE = {"formula": 0.03, "inputs": 0.03, "adjustments": 0.03, "dependents": 0.90}


async def _row(ranker: FakeRanker, parser, question: str = QUESTION):
    return await _ask(_graph(ranker, parser), question)


def _then_direction(ranker: FakeRanker, key: str, p: float = 0.9) -> FakeRanker:
    return ranker.push_answers(_direction(key, p))


async def test_dependents_with_the_direction_confirmed_walk_the_dependents(
    caplog: pytest.LogCaptureFixture,
) -> None:
    parser = _parser()
    parser.observations[(JOB, "Model|37|Model!r1")] = [
        observation("Model|37|Model!r1", "value-d", "5", "D37", label="Optional prepayment")
    ]
    ranker = _then_direction(_aspect("dependents"), "dependents")
    snap = await _row(ranker, parser)
    text = snap.values["draft"]
    assert "Прямые зависимости" in text
    assert "Optional prepayment" in text
    # Входы строки (D26) — не ответ на вопрос «кто её читает».
    assert AFTER_MANDATORY not in text
    assert parser.trace_calls == [
        {"job_id": JOB, "origin": ORIGIN, "direction": "dependents", "depth": 2}
    ]
    lines = _lines(caplog)
    assert "row aspect chosen=dependents" in lines
    assert "row aspect handoff=trace direction=dependents matched=1 facts=1" in lines
    assert "берут значение" not in "\n".join(lines)
    # Обход дошёл до списка строк: прошлый ход помнит строку.
    assert snap.values["prior_turns"][-1]["row"] == "Cash available for sweep"


async def test_dependents_with_the_inputs_direction_walk_the_precedents(
    caplog: pytest.LogCaptureFixture,
) -> None:
    # Замер: «из чего считается» CLM относит к dependents в 3 из 24. Направление решает
    # тот же вопрос, что у «почему»: precedents — трасса входов, не таблица ``inputs``.
    parser = _parser()
    ranker = _then_direction(_aspect("dependents"), "precedents")
    snap = await _row(ranker, parser)
    assert parser.trace_calls[0]["direction"] == "precedents"
    assert AFTER_MANDATORY in snap.values["draft"]
    assert "row aspect handoff=trace direction=precedents matched=1 facts=1" in _lines(caplog)


async def test_dependents_below_the_floor_ask_the_why_direction_menu(
    caplog: pytest.LogCaptureFixture,
) -> None:
    parser = _parser()
    ranker = _then_direction(_aspect("dependents"), "dependents", FLOOR - 0.01)
    snap = await _row(ranker, parser)
    assert snap.values["ask"]["kind"] == "why_direction"
    assert snap.values["ask"]["origin"] == ORIGIN
    assert parser.trace_calls == []
    assert "row aspect handoff=trace direction=menu matched=1 facts=1" in _lines(caplog)
    # Меню — не прочитанная строка.
    assert not snap.values.get("prior_turns")


async def test_the_inputs_aspect_goes_through_the_same_direction_decision(
    caplog: pytest.LogCaptureFixture,
) -> None:
    # Живой стенд d1: CLM выбрала ``inputs`` на вопрос о зависимых. Направление решает
    # ``why_direction``, а не аспект: за ``dependents`` — трасса зависимых.
    parser = _parser()
    snap = await _row(_then_direction(_aspect("inputs"), "dependents"), parser)
    assert "row aspect chosen=inputs" in _lines(caplog)
    assert parser.trace_calls[0]["direction"] == "dependents"
    assert "Optional prepayment" in snap.values["draft"]
    assert AFTER_MANDATORY not in snap.values["draft"]
    assert "row aspect handoff=trace direction=dependents matched=1 facts=1" in _lines(caplog)


async def test_the_inputs_aspect_with_the_inputs_direction_walks_the_precedents() -> None:
    parser = _parser()
    snap = await _row(_then_direction(_aspect("inputs"), "precedents"), parser)
    assert parser.trace_calls[0]["direction"] == "precedents"
    assert AFTER_MANDATORY in snap.values["draft"]


async def test_several_rows_with_the_label_ask_which_one_instead_of_taking_the_first(
    caplog: pytest.LogCaptureFixture,
) -> None:
    parser = _parser()
    parser.rows[JOB].append(
        _fact("Model|90|Model!r1", "Cash available for sweep", "Model", "Memo")
    )
    snap = await _row(_aspect("dependents"), parser)
    # Одна подпись у разных строк: различает их лист или раздел, выбирает человек по номеру.
    assert "1. лист Model, раздел Cash flow" in snap.values["user_question"]
    assert "2. лист Model, раздел Memo" in snap.values["user_question"]
    assert parser.trace_calls == []
    assert "row aspect handoff=clarification rows=2" in _lines(caplog)
    assert not snap.values.get("prior_turns")


async def test_the_place_menu_of_the_row_path_walks_the_chosen_row() -> None:
    parser = _parser()
    parser.rows[JOB].append(
        _fact("Model|90|Model!r1", "Cash available for sweep", "Model", "Memo")
    )
    parser.observations[(JOB, "Model|37|Model!r1")] = [
        observation("Model|37|Model!r1", "value-d", "5", "D37", label="Optional prepayment")
    ]
    # Путь «строка» меню помнит; вид ответа и направление после выбора решаются заново.
    ranker = _aspect("dependents").push("structure", _STRUCTURE).push("dependents", FINE)
    graph = _graph(_then_direction(ranker, "dependents"), parser)
    await _ask(graph, QUESTION)
    snap = await _reply(graph, "1")
    assert [call["origin"] for call in parser.trace_calls] == [ORIGIN]
    assert "Optional prepayment" in snap.values["draft"]
    assert snap.values["prior_turns"][-1]["row"] == "Cash available for sweep"


async def test_a_named_section_with_several_rows_asks_for_a_row_not_a_section() -> None:
    parser = _parser()
    parser.rows[JOB].append(
        {**_fact("Model|46|Model!r1", "Revolver", "Model", ""), "kind": "abstract"}
    )
    question = "Какие строки берут значение из раздела Revolver?"
    snap = await _row(_aspect("dependents"), parser, question)
    assert "Про какую показать?" in snap.values["user_question"]
    assert len({item["label"] for item in snap.values["ask"]["options"]}) >= 2
    assert parser.trace_calls == []


@pytest.mark.parametrize(
    ("change", "gap"),
    [
        ({"trace_error": ParserError(500, "internal")}, "trace:error:internal"),
        ({"trace_error": ParserError(409, "report_not_ready")}, "trace:not_ready"),
        ({"trace_error": ParserError(404, "not_found")}, "trace:not_found"),
    ],
)
async def test_a_failed_trace_ends_like_the_why_turn_and_forgets_the_row(
    change: dict, gap: str
) -> None:
    parser = _parser()
    for name, value in change.items():
        setattr(parser, name, value)
    snap = await _row(_then_direction(_aspect("dependents"), "dependents"), parser)
    assert gap in snap.values["gaps"]
    assert not snap.values.get("prior_turns")


async def test_an_empty_or_unreadable_trace_forgets_the_row() -> None:
    for document, gap in (
        ({"stopped": "empty", "nodes": [], "edges": []}, "trace:empty"),
        ({"nodes": "x"}, "schema"),
    ):
        parser = _parser(dependents=_dependents_document(document))
        snap = await _row(_then_direction(_aspect("dependents"), "dependents"), parser)
        assert gap in snap.values["gaps"]
        assert not snap.values.get("prior_turns")


def _dependents_document(change: dict) -> dict:
    return {"origin": ORIGIN, "direction": "dependents", "depth": 2, **change}


async def test_a_model_without_the_dependents_choice_does_not_walk_the_trace() -> None:
    # CLM выбрала «значения»: ни один обход не запускается.
    parser = _parser()
    ranker = _routed().push("values", {"values": 0.95, "structure": 0.03, "reading": 0.02})
    await _row(ranker, parser)
    assert parser.trace_calls == []


async def test_matched_rows_without_a_value_row_do_not_start_a_walk(
    caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Ветка защитная: каталог и ``select._value_row`` отдают тот же набор, что ``_influence_fact``.
    monkeypatch.setattr(graph_module, "_influence_fact", lambda row: False)
    parser = _parser()
    snap = await _row(_aspect("dependents"), parser)
    assert "row_empty" in snap.values["gaps"]
    assert "нет строки со значениями" in snap.values["draft"]
    assert parser.trace_calls == []
    assert "row aspect handoff=none reason=no_fact_row matched=1" in _lines(caplog, logging.WARNING)
    assert not snap.values.get("prior_turns")


async def test_the_row_after_the_menu_is_remembered_like_without_the_menu() -> None:
    parser = _parser()
    parser.observations[(JOB, "Model|37|Model!r1")] = [
        observation("Model|37|Model!r1", "value-d", "5", "D37", label="Optional prepayment")
    ]
    graph = _graph(_then_direction(_aspect("dependents"), "dependents", FLOOR - 0.01), parser)
    paused = await _ask(graph, QUESTION)
    assert paused.values["ask"]["kind"] == "why_direction"
    assert not paused.values.get("prior_turns")
    snap = await _reply(graph, "1")
    assert "row_label" not in snap.values
    assert snap.values["prior_turns"][-1]["row"] == "Cash available for sweep"
    assert snap.values["prior_turns"][-1]["kind"] == "row"


async def test_the_why_menu_without_the_row_path_still_remembers_nothing() -> None:
    from tests.test_why_direction import SWEEP, _why

    graph = _graph(_why().push_answers(_direction("dependents", FLOOR - 0.01)), _parser())
    await _ask(graph, SWEEP)
    snap = await _reply(graph, "1")
    assert not snap.values.get("prior_turns")


async def test_a_walk_where_every_row_read_failed_forgets_the_row() -> None:
    parser = _parser()
    for key in ROWS:
        parser.observation_errors[(JOB, key)] = ParserError(500, "internal")
    snap = await _row(_then_direction(_aspect("dependents"), "dependents"), parser)
    assert "прочитать не удалось" in snap.values["draft"]
    assert not snap.values.get("prior_turns")


async def test_a_walk_whose_rows_have_no_observations_forgets_the_row() -> None:
    # Чтения не упали, но таблиц нет (наблюдений у строк обхода нет): запоминать нечего.
    parser = _parser()
    snap = await _row(_then_direction(_aspect("dependents"), "dependents"), parser)
    assert "Optional prepayment" in snap.values["draft"]
    assert not snap.values.get("prior_turns")


async def test_a_walk_with_a_table_for_a_row_remembers_the_row() -> None:
    parser = _parser()
    parser.observations[(JOB, "Model|37|Model!r1")] = [
        observation("Model|37|Model!r1", "value-d", "5", "D37", label="Optional prepayment")
    ]
    snap = await _row(_then_direction(_aspect("dependents"), "dependents"), parser)
    assert snap.values["prior_turns"][-1]["row"] == "Cash available for sweep"
