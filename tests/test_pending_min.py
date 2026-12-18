"""Два дефекта ожидания и обратные стороны минимальной правки."""

from __future__ import annotations

import time
from types import SimpleNamespace

import pytest

from finance_context_agent import pending_op
from finance_context_agent.clients.fas import FasOperationHeld
from finance_context_agent.settings import Settings
from tests.fakes import ScriptedModel, catalog_row, observation
from tests.test_metric_turn import (
    BOOKS,
    JOB,
    NAMED_YES,
    QUESTION,
    _analysis,
    _fas,
    _graph,
    _ranker,
    _ratio,
    _row_book,
    _turn,
)


async def test_confirmed_waiting_metric_is_not_replaced_by_a_row():
    fas = _fas(_analysis([_ratio("2015", 1.5)]))
    fas.hold_op = True
    graph = _graph(fas, _ranker().push_answers(NAMED_YES), ScriptedModel(), _row_book())

    waiting = (await _turn(graph, "Какой EBITDA?")).values

    assert not waiting["citations"], "Строка не заменяет принятый расчёт"
    assert waiting["pending_op"]["op_id"] == fas.op_id
    assert waiting["gaps"] == ["fas_pending:dscr"]
    assert waiting["satisfactory"] is False
    assert len(fas.ratio_calls) == 1


async def test_waiting_without_a_row_is_incomplete_then_result_is_delivered():
    fas = _fas(_analysis([_ratio("2015", 1.5)]))
    fas.hold_op = True
    graph = _graph(fas, _ranker())

    first = (await _turn(graph, QUESTION)).values
    again = (await _turn(graph, QUESTION)).values
    poll = (await _turn(graph, "")).values
    fas.op_status = "succeeded"
    fas.op_body = {"analysis_id": "analysis-fixture"}
    final = (await _turn(graph, "")).values

    for reply in (first, again, poll):
        assert reply["satisfactory"] is False
        assert reply["gaps"] == ["fas_pending:dscr"]
        assert not reply["citations"]
        assert reply["pending_op"]["op_id"] == fas.op_id
    assert final["satisfactory"] is True
    assert not final["gaps"] and not final["pending_op"]
    assert final["citations"] and "1.50" in final["draft"]
    assert len(fas.ratio_calls) == 1


async def test_synchronous_analysis_remains_complete():
    fas = _fas(_analysis([_ratio("2015", 1.5)]))
    reply = (await _turn(_graph(fas, _ranker()), QUESTION)).values
    assert reply["satisfactory"] is True
    assert not reply["gaps"] and not reply.get("pending_op")
    assert reply["citations"] and "1.50" in reply["draft"]
    assert len(fas.ratio_calls) == 1


@pytest.mark.parametrize("past_ttl", [False, True])
async def test_independent_revenue_question_after_waiting_has_its_own_answer(monkeypatch, past_ttl):
    clock = time.time()
    monkeypatch.setattr(pending_op, "time", SimpleNamespace(time=lambda: clock))
    parser = _row_book()
    parser.rows[JOB].append(catalog_row("revenue", "Выручка"))
    parser.observations[(JOB, "revenue")] = [
        observation("revenue", "Y1", "245", "C4", label="Выручка"),
    ]
    fas = _fas()
    calls = []

    async def hold(user, job_id, metrics, *, key):
        calls.append((job_id, metrics))
        raise FasOperationHeld("accepted-load", clock, "running")

    monkeypatch.setattr(fas, "ratios", hold)
    ranker = _ranker().push_answers(NAMED_YES)
    choose = ranker.choose

    async def choose_row_topic(state, criteria, **kwargs):
        if "books" in criteria and fresh:
            ranker.push("books", BOOKS).push_metric(
                "dscr", {"dscr": 0.02, "icr": 0.01}, kind="other",
            )
        return await choose(state, criteria, **kwargs)

    monkeypatch.setattr(ranker, "choose", choose_row_topic)
    fresh = False
    graph = _graph(fas, ranker, ScriptedModel(), parser)
    first = (await _turn(graph, "Какой EBITDA?")).values
    if past_ttl:
        clock += Settings(_env_file=None).pending_op_ttl_sec + 1
    fresh = True
    final = (await _turn(graph, "Какая выручка?")).values
    assert "245" in final["draft"]
    if past_ttl:
        assert "устарел" not in final["draft"]
    assert any("C4" in str(cite) for cite in final["citations"])
    assert final["satisfactory"] is True
    assert not final["gaps"]
    assert calls == [(JOB, ["dscr"])]
    if past_ttl:
        assert not final.get("pending_op") and not fas.operation_gets
    else:
        assert final.get("pending_op") == first.get("pending_op")


@pytest.mark.parametrize("asked", ["", QUESTION])
async def test_expired_result_still_expires_on_its_own_repeat(monkeypatch, asked):
    clock = time.time()
    monkeypatch.setattr(pending_op, "time", SimpleNamespace(time=lambda: clock))
    fas = _fas(_analysis([_ratio("2015", 1.5)]))
    fas.hold_op = True
    graph = _graph(fas, _ranker())
    await _turn(graph, QUESTION)
    clock += Settings(_env_file=None).pending_op_ttl_sec + 1
    final = (await _turn(graph, asked)).values
    assert "Результат устарел." in final["draft"]
    assert final["gaps"] == ["fas_pending_expired:dscr"] and not final["satisfactory"]
    assert not final.get("pending_op") and not fas.operation_gets
    assert len(fas.ratio_calls) == 1
