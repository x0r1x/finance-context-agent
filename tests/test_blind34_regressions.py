import asyncio

import pytest
from httpx import ASGITransport, AsyncClient
from redis.exceptions import ConnectionError

from finance_context_agent.settings import Settings
from tests.fakes import FakeParser, ScriptedModel
from tests.test_api import MODEL_QUESTION, _app, _payload, _ready
from tests.test_review34 import _ranker, _resume, _turn, _twins, rules_graph
from tests.test_router import _ask
from tests.test_why_direction import SWEEP, _direction, _graph, _parser, _why


def build():
    parser = FakeParser()
    _ready(parser)
    return _app(
        parser,
        ScriptedModel().push_text("Ready."),
        Settings(_env_file=None, auth_disabled=True, lock_ttl_sec=1, op_wait_sec=0.2),
    )


@pytest.mark.parametrize("phase", ["acquire", "release"])
async def test_unavailable_redis_on_lock_operation_is_reported_as_503(monkeypatch, phase):
    app, _ = build()

    async def unavailable(*_args):
        raise ConnectionError("replica unavailable")

    monkeypatch.setattr(app.state.lock, phase, unavailable)
    transport = ASGITransport(app=app, raise_app_exceptions=False)
    async with AsyncClient(transport=transport, base_url="http://agent") as client:
        response = await client.post("/v1/chat/completions", json=_payload(MODEL_QUESTION))
    assert response.status_code == 503


async def test_turn_deadline_also_bounds_lock_acquisition(monkeypatch):
    app, _ = build()
    started = asyncio.Event()

    async def stalled(*_args):
        started.set()
        await asyncio.Event().wait()

    monkeypatch.setattr(app.state.lock, "acquire", stalled)
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://agent") as client:
        task = asyncio.create_task(
            client.post("/v1/chat/completions", json=_payload(MODEL_QUESTION))
        )
        await asyncio.wait_for(started.wait(), 1)
        response = await asyncio.wait_for(task, 1.4)
    assert response.status_code == 503
    assert response.json()["error"] == "turn_timeout"


@pytest.mark.parametrize("removed", [False, True])
async def test_selected_location_must_remain_the_selected_location(removed):
    parser = _twins("twin_last")
    ranker = _ranker("Occupancy rate", 0.9)
    graph = rules_graph(parser, ScriptedModel(), ranker)
    paused = await _turn(graph, "загрузка отеля")
    assert paused.values["ask"]["options"][0]["label"] == "лист Annex"
    if removed:
        parser.rows["job-1"][:] = [row for row in parser.rows["job-1"] if row["sheet"] != "Annex"]
        # Место пропало: ни повторного поиска, ни чтения другого места.
        ranker._queue.clear()
    snap = await _resume(graph, "1")
    if removed:
        assert "100" not in snap.values["draft"]
        assert "row_place_missing" in snap.values["gaps"]
        assert snap.values["satisfactory"] is False
    else:
        assert "999" in snap.values["draft"]


@pytest.mark.parametrize("period", ["2026", "2099"])
async def test_a_period_specific_why_has_a_period_specific_result_or_limit(period):
    baseline_parser = _parser()
    baseline = await _ask(
        _graph(_why().push_answers(_direction("precedents", 0.9)), baseline_parser), SWEEP
    )
    scoped_parser = _parser()
    scoped = await _ask(
        _graph(_why().push_answers(_direction("precedents", 0.9)), scoped_parser),
        SWEEP[:-1] + f" за {period}?",
    )
    assert baseline_parser.trace_calls == scoped_parser.trace_calls
    assert "trace:period_unverified" not in baseline.values["gaps"]
    assert "trace:period_unverified" in scoped.values["gaps"]
    assert scoped.values["satisfactory"] is False
    assert "|" not in scoped.values["draft"]


async def test_turn_deadline_also_bounds_lock_release(monkeypatch):
    app, _ = build()

    async def stalled(*_args):
        await asyncio.Event().wait()

    monkeypatch.setattr(app.state.lock, "release", stalled)
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://agent") as client:
        response = await asyncio.wait_for(
            client.post("/v1/chat/completions", json=_payload(MODEL_QUESTION)), 1.5
        )
    assert response.status_code == 503
    assert response.json()["error"] == "turn_timeout"
