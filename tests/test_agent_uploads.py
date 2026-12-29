"""Only a single explicit upload may select a book before scenario creation."""

import pytest
from langgraph.checkpoint.memory import InMemorySaver

from finance_context_agent.agent.memory.history import Journal
from finance_context_agent.turn import run_config
from tests.agent_cases import A, Books, initial, memory, series
from tests.test_chat_engines import KEY, _app, _send
from tests.test_file_intake import _part


async def _saved(app):
    snapshot = await app.state.v2_graph.aget_state(run_config("v2_" + KEY))
    return snapshot.values.get("job_id"), Journal.read(snapshot.values["journal"])


@pytest.mark.parametrize("opened", [False, True])
@pytest.mark.parametrize("delayed", [False, True])
@pytest.mark.parametrize("final", ["succeeded", "failed"])
async def test_upload_job_and_scenario_survive_restart(opened, delayed, final):
    saver = InMemorySaver()
    app, _ = _app("v2", saver, op_wait_sec=0.02, intake_poll_sec=0.01)
    books = Books(series([19], sheet="Cash", first=2047))
    if opened:
        await initial(saver, books)
    else:
        assert (await _send(app, job_id=A.job_id)).status_code == 200
    _, before = await _saved(app)
    parser = app.state.parser
    parser.upload_ids["Второй.xlsx"] = "second"
    parser.upload_status = "running" if delayed else final
    parser.status_script = ["running"]
    response = await _send(app, [_part("Второй.xlsx")])
    assert response.status_code == 200
    if delayed:
        app, _ = _app("legacy", saver)
        app.state.parser.status_script = [final]
        response = await _send(app, "")
        assert response.status_code == 200
        assert app.state.parser.status_calls == ["second"]
    fresh, model = _app("legacy", saver)
    active, after = await _saved(fresh)
    assert active == ("second" if final == "succeeded" and not opened else A.job_id)
    assert after.turns[:len(before.turns)] == before.turns
    assert [t.job_id for t in after.turns[len(before.turns):]] == ["second"] * (1 + delayed)
    if opened:
        session = memory(fresh, books)
        assert (await session.history()).restore().current == before.restore().current
        if final == "succeeded":
            assert "новый чат" in response.text
            assert "intake:book_switch_blocked" in response.json()["gaps"]
        books.denied.add(A)
        with pytest.raises(PermissionError):
            await session.history()
    assert (await _send(fresh, job_id="second")).status_code == (
        200 if active == "second" else 409
    )
    assert not model.seen


@pytest.mark.parametrize("single", [False, True])
async def test_queue_does_not_promote_last_member_or_undo_a_later_choice(single):
    saver = InMemorySaver()
    app, _ = _app("v2", saver, op_wait_sec=0.02, intake_poll_sec=0.01)
    parser = app.state.parser
    parser.upload_ids.update({"one.xlsx": "a", "two.xlsx": "b", "latest.xlsx": "c"})
    parser.upload_status = "running"
    parser.status_script = ["running"]
    assert (await _send(app, [_part("one.xlsx"), _part("two.xlsx")])).status_code == 200
    if single:
        assert (await _send(app, [_part("latest.xlsx")])).status_code == 200
    for _ in range(2 + single):
        app, _ = _app("legacy", saver)
        assert (await _send(app, "")).status_code == 200
        active, journal = await _saved(app)
        assert journal.turns[-1].job_id == app.state.parser.status_calls[0]
        assert active == ("c" if single else None)
    assert (await _send(app, "")).status_code == 400


@pytest.mark.parametrize("prior", ["empty", "selected", "scenario"])
@pytest.mark.parametrize("poll_first", [False, True])
async def test_later_explicit_selection_survives_pending_upload(prior, poll_first):
    saver = InMemorySaver()
    app, _ = _app("v2", saver, op_wait_sec=0.02, intake_poll_sec=0.01)
    if prior == "scenario":
        await initial(saver, Books(series([17])))
    elif prior == "selected":
        assert (await _send(app, job_id=A.job_id)).status_code == 200
    parser = app.state.parser
    parser.upload_ids["Поток.xlsx"] = "cash-flow"
    parser.upload_status = "running"
    parser.status_script = ["running"]
    assert (await _send(app, [_part("Поток.xlsx")])).status_code == 200

    app, _ = _app("legacy", saver)
    if poll_first:
        app.state.parser.status_script = ["running"]
    response = await _send(app, "Which book is active?", job_id=A.job_id)
    assert response.status_code == 200
    assert (await _saved(app))[0] == A.job_id
    if poll_first:
        app, _ = _app("legacy", saver)
        response = await _send(app, "")
        assert response.status_code == 200
    assert "готова" in response.text
    fresh, _ = _app("legacy", saver)
    active, journal = await _saved(fresh)
    assert active == A.job_id
    assert journal.turns[-1].job_id == "cash-flow"
    if prior == "scenario":
        assert "новый чат" in response.text
        assert journal.restore().current.publication == A
    assert (await _send(fresh, "Покажи сводку", job_id=A.job_id)).status_code == 200
    assert (await _send(fresh, job_id="cash-flow")).status_code == 409


@pytest.mark.parametrize("stream", [False, True])
async def test_lease_lost_after_http_commit_blocks_reply(monkeypatch, stream):
    saver = InMemorySaver()
    app, _ = _app("v2", saver)
    lock = app.state.lock
    release = lock.release

    async def expired(thread, token):
        assert await release(thread, token)
        assert await lock.acquire(thread)
        return await release(thread, token)

    monkeypatch.setattr(lock, "release", expired)
    response = await _send(app, job_id=A.job_id, stream=stream)
    assert response.status_code == 409 and response.json()["error"] == "thread_busy"
    fresh, _ = _app("legacy", saver)
    active, history = await _saved(fresh)
    assert active == A.job_id and len(history.turns) == 1
    assert history.turns[-1].delivery == "unknown"


async def test_cancelled_upload_has_its_own_receipt_and_does_not_select_a_book():
    saver = InMemorySaver()
    app, _ = _app("v2", saver, op_wait_sec=0.02, intake_poll_sec=0.01)
    assert (await _send(app, job_id=A.job_id)).status_code == 200
    parser = app.state.parser
    parser.upload_ids["later.xlsx"] = "pending"
    parser.upload_status = "running"
    parser.status_script = ["running"]
    assert (await _send(app, [_part("later.xlsx")])).status_code == 200
    fresh, _ = _app("legacy", saver)
    fresh.state.parser.status_script = ["cancelled"]
    assert (await _send(fresh, "")).status_code == 200
    active, journal = await _saved(fresh)
    assert active == A.job_id and journal.turns[-1].job_id == "pending"
    assert journal.turns[-1].reply.gaps == ("intake:book_not_ready",)
    assert (await _send(fresh, "")).status_code == 400
