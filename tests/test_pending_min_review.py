import json

import httpx
import pytest

from finance_context_agent.clients.fas import FasClient
from tests.fakes import ScriptedModel
from tests.test_fas import _problem
from tests.test_metric_turn import (
    BOOKS,
    JOB,
    NAMED_YES,
    _analysis,
    _fas,
    _graph,
    _ranker,
    _ratio,
    _row_book,
    _turn,
)


async def _shared_load():
    fas = _fas()
    load_id = "shared-load"
    completed = False
    posts = []
    calls_at_turn = []

    async def handler(request):
        if request.method == "GET":
            assert request.url.path == f"/v1/operations/{load_id}"
            return httpx.Response(200, json={"status": "succeeded" if completed else "running"})
        assert (request.method, request.url.path) == ("POST", f"/v1/books/{JOB}/analyses")
        posts.append((json.loads(request.content)["metrics"], request.headers["Idempotency-Key"]))
        if not completed:
            return httpx.Response(202, json={"kind": "book.load", "id": load_id})
        metric = posts[-1][0][0]
        return httpx.Response(200, json=_analysis([_ratio("2015", 1.5, metric=metric)]))

    ranker = (
        _ranker("icr", {"icr": 0.9, "dscr": 0.01})
        .push("books", BOOKS)
        .push_metric("dscr", {"dscr": 0.9, "icr": 0.01}, kind="metric")
        .push_answers(NAMED_YES)
    )
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        real = FasClient("http://fas", client=client, wait=0.6, op_wait=0)
        fas.ratios = real.ratios
        fas.get_operation = real.get_operation
        graph = _graph(fas, ranker, ScriptedModel().push_text("ICR"), _row_book())
        first = (await _turn(graph, "Какой ICR в 2015?")).values
        calls_at_turn.append(len(posts))
        second = (await _turn(graph, "Какой EBITDA?")).values
        calls_at_turn.append(len(posts))
        completed = True
        final = (await _turn(graph, "")).values
        calls_at_turn.append(len(posts))
    return first, second, final, posts, calls_at_turn


async def test_shared_load_keeps_the_first_metric(caplog):
    with caplog.at_level("INFO", logger="finance_context_agent.graph"):
        first, second, final, posts, calls_at_turn = await _shared_load()
    assert first["pending_op"]["metric"] == "icr"
    assert second["pending_op"] == first["pending_op"], "Новое ожидание вытеснило ICR"
    assert second["gaps"] == ["fas_retry_after_shared_load:dscr"]
    assert second["satisfactory"] is False and not second["citations"]
    assert "повторите" in second["draft"].lower() and "ещё считаю" not in second["draft"]
    assert "reason=shared_load_other_metric" in caplog.text
    assert "icr" in final["draft"].lower() and "1.50" in final["draft"] and final["citations"]
    assert final["satisfactory"] is True and not final["gaps"] and not final["pending_op"]
    assert calls_at_turn == [1, 2, 3]
    assert [metrics for metrics, _ in posts] == [["icr"], ["dscr"], ["icr"]]
    assert posts[-1][1] == FasClient.ratios_after_load_key(posts[0][1], "shared-load")


async def _busy_metric(code):
    fas = _fas()
    posts = []

    async def handler(request):
        assert (request.method, request.url.path) == ("POST", f"/v1/books/{JOB}/analyses")
        posts.append(json.loads(request.content)["metrics"])
        return _problem(429, code, retryable=True, retry_after=1)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        real = FasClient("http://fas", client=client, wait=0.6)
        fas.ratios = real.ratios
        graph = _graph(fas, _ranker().push_answers(NAMED_YES), ScriptedModel(), _row_book())
        reply = (await _turn(graph, "Какой EBITDA?")).values
    return reply, posts


@pytest.mark.parametrize("code", ["rate_limited", "book_busy"])
async def test_rejected_post_does_not_claim_to_load_a_book(code):
    reply, posts = await _busy_metric(code)
    assert "загружает книгу" not in reply["draft"]
    assert "Сервис анализа занят, повторите позже" in reply["draft"]
    assert reply["gaps"] == [f"fas_{code}:dscr"]
    assert reply["satisfactory"] is False
    assert not reply["citations"] and not reply.get("pending_op")
    assert posts == [["dscr"]]
