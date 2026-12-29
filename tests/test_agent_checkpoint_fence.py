"""The caller gets no answer on expiry, revocation, or lease loss during delivery."""

import pytest
from langgraph.checkpoint.memory import InMemorySaver

from finance_context_agent.agent.domain import Open, Reply
from finance_context_agent.agent.memory.scenario import Conflict
from tests.agent_cases import A, B, Books, command, initial, memory, restart, series
from tests.test_chat_engines import KEY, _app, _send
from tests.test_verify_claims import sample


@pytest.mark.parametrize("when", ["before", "after"])
@pytest.mark.parametrize("reason", ["expired", "revoked"])
async def test_permission_checked_after_reads_and_before_delivery(monkeypatch, when, reason):
    app, _ = _app("v2", InMemorySaver())
    assert (await _send(app, job_id=A.job_id)).status_code == 200
    ref = A.model_copy(update={"expires_at": 101})
    books = Books(series([42]))
    books.data[ref] = books.data[A]
    session = memory(app, books)
    start = (await session.history()).restore()
    root = command(start, "open", Open(publication=ref, branch="Base"))
    await session.preview(root)
    await session.commit(root, Reply(text="База"), proposed=books.data[ref])
    original = await session.history()
    request = command(original.restore(), "question")
    read = books.graph.aget_state

    async def revoke_on_read(*args, **kwargs):
        snapshot = await read(*args, **kwargs)
        if reason == "expired":
            books.now = ref.expires_at
        else:
            books.denied.add(ref)
        return snapshot

    with pytest.raises(PermissionError):
        async with session.analysis_turn() as turn:
            if when == "before":
                monkeypatch.setattr(books.graph, "aget_state", revoke_on_read)
            else:
                update = books.graph.aupdate_state

                async def after_publish(*args, **kwargs):
                    saved = await update(*args, **kwargs)
                    monkeypatch.setattr(books.graph, "aget_state", revoke_on_read)
                    return saved

                monkeypatch.setattr(books.graph, "aupdate_state", after_publish)
            await turn.commit(request, Reply(text="Уточните период"))
    with pytest.raises(PermissionError):
        await session.commit(request, Reply(text="Повтор"))
    monkeypatch.setattr(books.graph, "aget_state", read)
    books.now = 100
    books.denied.clear()
    journal = await session.history()
    if when == "before":
        assert journal == original
    else:
        assert journal.find(request).delivery == "unknown"
        assert len(journal.turns) == len(original.turns) + 1


async def test_lost_lease_blocks_even_a_replay(monkeypatch):
    session = await initial(InMemorySaver(), Books(series([3])))
    original = await session.history()
    lock = session._lock
    release = lock.release

    async def replace(thread, token):
        assert await release(thread, token)
        assert await lock.acquire(thread)
        return await release(thread, token)

    monkeypatch.setattr(lock, "release", replace)
    with pytest.raises(Conflict, match="lease"):
        await session.commit(original.turns[-1].request, Reply(text="Повтор"))
    assert await lock.acquire(KEY) is None


@pytest.mark.parametrize("partial", [False, True])
async def test_check_after_release_covers_new_and_replayed_verified_answers(monkeypatch, partial):
    saver = InMemorySaver()
    books, session, request, _, data = await sample(saver)
    if partial:
        data["drafts"] = data["drafts"][:1]
    before = await session.history()
    release = session._lock.release

    async def revoke(thread, token):
        books.denied.add(A)
        return await release(thread, token)

    monkeypatch.setattr(session._lock, "release", revoke)
    for _ in range(2):
        books.denied.clear()
        with pytest.raises(PermissionError):
            await session.commit_verified(request, **data)

    books.denied.clear()
    fresh = restart(saver, books)
    history = await fresh.history()
    saved = history.find(request)
    assert saved.delivery == "unknown" and bool(saved.reply.gaps) == partial
    assert history.turns == (*before.turns, saved)
    assert await fresh.commit_verified(request, **data) == saved
    assert await fresh.history() == history


@pytest.mark.parametrize("ref", [A, B])
async def test_final_history_check_includes_committed_and_pending_publications(monkeypatch, ref):
    books = Books(series([6]))
    books.data[B] = series([8])
    session = await initial(InMemorySaver(), books)
    before = await session.history()
    request = command(before.restore(), "new", Open(publication=B, branch="Other"))
    await session.preview(request)
    release = session._lock.release

    async def revoke(thread, token):
        books.denied.add(ref)
        return await release(thread, token)

    with monkeypatch.context() as patch:
        patch.setattr(session._lock, "release", revoke)
        with pytest.raises(PermissionError):
            await session.history()
        books.denied.clear()
        with pytest.raises(PermissionError):
            await session.preview(request)
    books.denied.clear()
    assert await session.preview(request) == books.data[B]
    assert books.reads == [A, B]
