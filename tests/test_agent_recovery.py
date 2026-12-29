"""Fault injection at the boundary of the real LangGraph checkpoint."""

import asyncio
from decimal import Decimal

import pytest
from langgraph.checkpoint.memory import InMemorySaver

from finance_context_agent.agent.domain import Amend, Evidence, Open, Reply
from finance_context_agent.agent.memory.history import Journal
from finance_context_agent.agent.memory.scenario import Conflict
from tests.agent_cases import OWNER, A, B, Books, change, command, initial, memory, restart, series
from tests.test_chat_engines import KEY, _app, _send


@pytest.mark.parametrize("after_write", [False, True])
async def test_disconnect_before_or_after_commit_and_new_intent(monkeypatch, after_write):
    saver = InMemorySaver()
    books = Books(series([10]))
    session = await initial(saver, books)
    original = await session.history()
    s = original.restore()
    edit = Amend(changes=(change(s.current.facts[0], 3),))
    req = command(s, "one", edit, "Прибавь три.")
    reply = Reply(text="13", operation_ids=("calc-1",))
    write = books.graph.aupdate_state

    async def lost(*args, **kwargs):
        if after_write:
            await write(*args, **kwargs)
        raise ConnectionError("interrupted")

    monkeypatch.setattr(books.graph, "aupdate_state", lost)
    with pytest.raises(ConnectionError):
        await session.commit(req, reply, proposed=series([13]))
    session = restart(saver, books)
    journal = await session.history()
    if after_write:
        assert journal.turns[-1].delivery == "unknown"
        assert journal.restore().current.facts == series([13])
    else:
        assert journal == original
    result = await session.commit(req, reply, proposed=series([13]))
    assert result.reply == reply
    assert await session.commit(req, Reply(text="draft lost")) == result
    await session.acknowledge(req)
    await session.acknowledge(req)
    journal = await session.history()
    assert len(journal.turns) == len(original.turns) + 1
    assert journal.turns[-1].delivery == "confirmed"
    assert journal.restore().current.facts == series([13])
    with pytest.raises(Conflict, match="reused"):
        await session.commit(req.model_copy(update={"question": "Вычти три."}), reply)
    s = journal.restore()
    edit = Amend(changes=(change(s.current.facts[0], 3),))
    await session.commit(command(s, "two", edit, req.question), Reply(text="16"),
                         proposed=series([16]))
    assert (await session.commit(req, reply)).reply == reply
    assert (await session.history()).restore().current.facts == series([16])


async def test_two_writers_cannot_advance_the_same_parent():
    saver = InMemorySaver()
    books = Books(series([10]))
    await initial(saver, books)
    app, _ = _app("legacy", saver)
    a, b = memory(app, books), memory(app, books)
    s = (await a.history()).restore()
    edit = Amend(changes=(change(s.current.facts[0], 5),))
    requests = [command(s, key, edit) for key in ("left", "right")]
    results = await asyncio.gather(*(
        writer.commit(req, Reply(text="15"), proposed=series([15]))
        for writer, req in zip((a, b), requests, strict=True)
    ), return_exceptions=True)
    assert sum(isinstance(r, Conflict) for r in results) == 1
    loser = requests[next(i for i, r in enumerate(results) if isinstance(r, Conflict))]
    with pytest.raises(Conflict, match="stale"):
        await b.commit(loser, Reply(text="15"), proposed=series([15]))
    restored = (await restart(saver, books).history()).restore()
    assert restored.revision == s.revision + 1
    assert restored.current.parent == s.active
    assert restored.current.facts == series([15])


@pytest.mark.parametrize("scope", [
    {"client": "second"}, {"user_id": "bob"}, {"thread": "copy"}, {"job_id": "other"},
])
async def test_owner_is_checked_before_reading_a_checkpoint(scope):
    saver = InMemorySaver()
    books = Books(series([84]))
    await initial(saver, books)
    app, _ = _app("v2", saver)
    with pytest.raises(PermissionError):
        await memory(app, books, OWNER.model_copy(update=scope)).history()
    assert books.reads == [A]


async def test_cancel_confirm_and_late_completion_survive_restart():
    saver = InMemorySaver()
    old = series([84], row="fx", unit="USD")
    new = series([84], row="fx", unit="RUB/USD")
    books = Books(old)
    books.data[B] = new
    session = await initial(saver, books)
    original = (await session.history()).restore()
    refresh = Open(publication=B, branch="Revised")
    first = command(original, "cancel", refresh)
    assert await session.preview(first) == new
    session = restart(saver, books)
    assert (await session.history()).restore() == original
    assert await session.preview(first) == new
    assert books.reads == [A, B]
    books.denied.add(B)
    with pytest.raises(PermissionError):
        await session.commit(first, Reply(text="changed"), proposed=new)
    await session.cancel(first)
    books.denied.clear()
    with pytest.raises(Conflict, match="cancelled"):
        await session.commit(first, Reply(text="changed"), proposed=new)
    s = (await session.history()).restore()
    assert s.active == original.active and s.current.facts == old
    confirm = command(s, "confirm", refresh)
    late = command(s, "late", Amend(changes=(change(old[0], 7),)))
    with pytest.raises(Conflict, match="previewed"):
        await session.commit(confirm, Reply(text="new"), proposed=new)
    await session.preview(confirm)
    with pytest.raises(ValueError, match="preview"):
        await session.commit(confirm, Reply(text="new"), proposed=old)
    citation = Evidence(version=original.active, fact=old[0])
    with pytest.raises(ValueError, match="another publication"):
        await session.commit(confirm, Reply(text="84", evidence=(citation,)), proposed=new)
    result = await session.commit(confirm, Reply(text="new"), proposed=new)
    session = restart(saver, books)
    assert await session.commit(confirm, Reply(text="retry")) == result
    with pytest.raises(Conflict, match="stale"):
        await session.commit(late, Reply(text="91"), proposed=series([91]))
    final = (await session.history()).restore()
    assert final.current.parent == original.active and final.current.publication == B
    assert final.current.facts == new and final.version(original.active).facts == old
    assert len(final.versions) == 2


async def test_wrong_publication_and_lost_rights_block_replay_and_retrieval():
    saver = InMemorySaver()
    books = Books(series([84]))
    books.data[B] = series([17])
    session = await initial(saver, books)
    journal = await session.history()
    req = command(journal.restore(), "refresh", Open(publication=B, branch="new"))
    books.actual = A
    with pytest.raises(Conflict, match="publication changed"):
        await session.preview(req)
    session = restart(saver, books)
    assert (await session.history()).pending.request == req
    await session.cancel(req)
    books.denied.add(A)
    with pytest.raises(PermissionError):
        await session.history()
    old = journal.turns[-1]
    with pytest.raises(PermissionError):
        await session.commit(old.request, old.reply)
    del books.data[A]
    books.denied.clear()
    with pytest.raises(PermissionError):
        await restart(saver, books).history()
    assert books.reads == [A, B]


async def test_deadline_and_exact_decimal_after_serialization():
    saver = InMemorySaver()
    app, _ = _app("v2", saver)
    assert (await _send(app, job_id="book")).status_code == 200
    source = series(["10000000.0000199997", "10000000.0000199999"])
    ref = A.model_copy(update={"expires_at": 102})
    books = Books(source)
    books.data = {ref: source}
    session = memory(app, books)
    s = (await session.history()).restore()
    req = command(s, "time", Open(publication=ref, branch="Base"))
    await session.preview(req)
    reply = Reply(text="exact")
    await session.commit(req, reply, proposed=source)
    session = restart(saver, books)
    books.now = 101
    a, b = (await session.history()).restore().current.facts
    assert a.value < Decimal("10000000.0000199998") < b.value
    for books.now in (102, 103):
        with pytest.raises(PermissionError):
            await session.commit(req, reply)
        with pytest.raises(PermissionError):
            await session.history()
    assert books.reads == [ref]


@pytest.mark.parametrize("bad", ['{"format_version":2}', "{}", "{"])
async def test_older_agent_checkpoint_and_bad_journal(bad):
    from finance_context_agent.turn import run_config

    app, _ = _app("legacy", InMemorySaver())
    config = run_config("v2_" + KEY)
    graph = app.state.v2_graph
    await graph.aupdate_state(
        config, {"session_binding": {"engine": "v2", "schema": "1"}, "job_id": "book"},
        as_node="check",
    )
    session = memory(app, Books(series([42])))
    assert (await session.history()) == Journal()
    assert (await _send(app)).json()["gaps"] == ["v2:analysis_unavailable"]
    assert len((await session.history()).turns) == 1
    await graph.aupdate_state(config, {"journal": bad}, as_node="check")
    with pytest.raises(ValueError):
        await session.history()
    response = await _send(app)
    assert response.status_code == 409 and response.json()["error"] == "incompatible_session"
    assert (await graph.aget_state(config)).values["journal"] == bad


async def test_missing_or_conflicting_inputs_never_advance_the_parent():
    saver = InMemorySaver()
    books = Books(series([3, 4]))
    session = await initial(saver, books)
    original = await session.history()
    s = original.restore()
    ok = change(s.current.facts[0], -2)
    for edits in (
        (ok, ok), (ok.model_copy(update={"before": Decimal(5)}),),
        (ok.model_copy(update={"after": Decimal(8)}),),
    ):
        req = command(s, "no", Amend(changes=edits))
        with pytest.raises(ValueError):
            await session.commit(req, Reply(text="1"), proposed=series([1, 4]))
    assert await restart(saver, books).history() == original


async def test_recover_a_reserved_read_without_falling_forward(monkeypatch):
    saver = InMemorySaver()
    books = Books(series([7]))
    await initial(saver, books)
    app, _ = _app("legacy", saver)
    session = memory(app, books)
    books.data[B] = series([8])
    old = (await session.history()).restore()
    req = command(old, "new", Open(publication=B, branch="new"))
    with monkeypatch.context() as patch:
        async def fail(*args):
            raise ConnectionError("interrupted before first read")

        patch.setattr(books, "read", fail)
        with pytest.raises(ConnectionError):
            await session.preview(req)
    session = restart(saver, books)
    state = await session.history()
    assert state.pending.request == req and not state.pending.preview
    assert state.restore() == old
    assert (await _send(app)).status_code == 409
    assert await session.preview(req) == series([8])
    assert books.reads == [A, B]
