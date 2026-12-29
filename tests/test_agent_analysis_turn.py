"""One dialogue lease spans the tools, the verification and the checkpoint write."""

import asyncio
from unittest.mock import AsyncMock

import pytest
from langgraph.checkpoint.memory import InMemorySaver

from finance_context_agent.agent.analysis import calculate_for_turn
from finance_context_agent.agent.domain import Open, Reply
from finance_context_agent.agent.memory.scenario import Conflict
from tests.agent_cases import OWNER, A, B, Books, command, initial, memory, restart, series
from tests.test_chat_engines import KEY, _app
from tests.test_verify_claims import sample


async def test_calculation_and_verified_commit_share_one_lease_and_one_write(monkeypatch):
    saver = InMemorySaver()
    books, session, request, view, data = await sample(saver)
    lock = session._lock
    acquire = AsyncMock(wraps=lock.acquire)
    release = AsyncMock(wraps=lock.release)
    write = AsyncMock(wraps=books.graph.aupdate_state)
    monkeypatch.setattr(lock, "acquire", acquire)
    monkeypatch.setattr(lock, "release", release)
    monkeypatch.setattr(books.graph, "aupdate_state", write)

    async with session.analysis_turn() as turn:
        before = await turn.history()
        assert turn.origin(request, view) == data["plan"].origin
        calc = await calculate_for_turn(
            turn, request, data["book"], version=view.number,
            expression="a / b", positions={"a": ("flow", "2031"), "b": ("service", "2031")},
            execution_id="recomputed", method_version="trial/1",
        )
        assert (calc,) == data["calculations"]
        data["calculations"] = (calc,)
        result = await turn.commit_verified(request, **data)
        assert result.verification.accepted == data["drafts"]
        assert await turn.commit_verified(request, **data) == result
        after = await turn.history()
        assert after.turns == (*before.turns, result)
        with pytest.raises(Conflict, match="another intent"):
            await turn.commit(command(after.restore(), "next"), Reply(text="Ещё вопрос"))
        release.assert_not_awaited()

    acquire.assert_awaited_once_with(KEY)
    release.assert_awaited_once()
    write.assert_awaited_once()
    assert (await restart(saver, books).history()) == after
    assert books.reads == [A]


async def test_concurrent_caller_and_copied_task_have_no_access_to_the_lease():
    saver = InMemorySaver()
    books = Books(series([14, 15]))
    await initial(saver, books)
    app, _ = _app("v2", saver)
    session, other = memory(app, books), memory(app, books)
    before = await session.history()
    request = command(before.restore(), "one")
    reply = Reply(text="Уточните период", gaps=("period",))

    async def concurrent(turn):
        with pytest.raises(Conflict, match="inactive"):
            await turn.commit(request, reply)
        with pytest.raises(Conflict, match="busy"):
            async with other.analysis_turn():
                pytest.fail("another analysis took over")
        with pytest.raises(Conflict, match="busy"):
            await other.commit(request, reply)

    async with session.analysis_turn() as turn:
        with pytest.raises(Conflict, match="busy"):
            await session.history()
        await asyncio.create_task(concurrent(turn))
        result = await turn.commit(request, reply)
        assert await turn.commit(request, Reply(text="Вторая попытка")) == result

    async with session.analysis_turn() as current:
        with pytest.raises(Conflict, match="inactive"):
            await turn.history()
        with pytest.raises(Conflict, match="inactive"):
            turn.origin(request, before.restore().current)
        with pytest.raises(Conflict, match="inactive"):
            await turn.commit(request, reply)
        with pytest.raises(Conflict, match="reused"):
            await current.commit(request.model_copy(update={"question": "Другая тема"}), reply)
        assert await current.commit(request, reply) == result
    assert (await other.history()).turns == (*before.turns, result)


@pytest.mark.parametrize("failure", ["error", "cancel", "budget"])
async def test_interruption_invalidates_turn_and_releases_lease(failure):
    session = await initial(InMemorySaver(), Books(series([2])))
    original = await session.history()
    entered = asyncio.Event()
    if failure == "budget":
        session._budget = 0.2

    async def run():
        async with session.analysis_turn() as turn:
            assert await turn.history() == original
            entered.set()
            if failure == "error":
                raise RuntimeError("model failed")
            await asyncio.Event().wait()

    async with asyncio.timeout(3):
        task = asyncio.create_task(run())
        if failure == "cancel":
            await entered.wait()
            task.cancel()
        error = {"cancel": asyncio.CancelledError, "budget": TimeoutError, "error": RuntimeError}
        with pytest.raises(error[failure]):
            await task
    assert entered.is_set()
    assert await session.history() == original


async def test_elapsed_budget_after_synchronous_work_blocks_the_write(monkeypatch):
    session = await initial(InMemorySaver(), Books(series([2])))
    original = await session.history()
    request = command(original.restore(), "slow")
    async with session.analysis_turn() as turn:
        assert await turn.history() == original
        loop = asyncio.get_running_loop()
        now = loop.time()
        with monkeypatch.context() as patch:
            patch.setattr(loop, "time", lambda: now + session._budget + 1)
            with pytest.raises(TimeoutError):
                await turn.commit(request, Reply(text="Опоздали"))
    assert await session.history() == original


async def test_model_suppressing_cancellation_cannot_write_a_reply():
    session = await initial(InMemorySaver(), Books(series([2])))
    original = await session.history()
    request = command(original.restore(), "cancelled")

    async def run():
        async with session.analysis_turn() as turn:
            asyncio.current_task().cancel()
            try:
                await asyncio.sleep(0)
            except asyncio.CancelledError:
                await turn.commit(request, Reply(text="Поздний ответ"))

    with pytest.raises(asyncio.CancelledError):
        await asyncio.create_task(run())
    assert await session.history() == original


@pytest.mark.parametrize("verified", [True, False])
async def test_revoked_history_blocks_tools_and_final_write(verified):
    books, session, request, _, data = await sample(InMemorySaver())
    # The caller cannot return earlier data by suppressing an inner refusal.
    with pytest.raises(PermissionError, match="publication unavailable"):
        async with session.analysis_turn() as turn:
            original = await turn.history()
            books.denied.add(A)
            with pytest.raises(PermissionError):
                await turn.history()
            with pytest.raises(PermissionError):
                if verified:
                    await turn.commit_verified(request, **data)
                else:
                    await turn.commit(request, Reply(text="Нет данных"))
    books.denied.clear()
    assert await session.history() == original


@pytest.mark.parametrize("changed", ["journal", "job", "engine"])
async def test_changed_checkpoint_is_not_overwritten(changed):
    books, session, request, _, data = await sample(InMemorySaver())
    async with session.analysis_turn() as turn:
        original = await turn.history()
        values = {
            "journal": {"journal": original.model_copy(
                update={"turns": original.turns[:-1]},
            ).model_dump_json()},
            "job": {"job_id": "replacement"},
            "engine": {"session_binding": {"engine": "legacy", "schema": "1"}},
        }[changed]
        await books.graph.aupdate_state(session._config, values, as_node="check")
        with pytest.raises(Conflict if changed == "journal" else PermissionError):
            await turn.commit_verified(request, **data)
    snapshot = await books.graph.aget_state(session._config)
    assert values.items() <= snapshot.values.items()


async def test_no_access_for_another_scope_or_an_unconfirmed_publication():
    saver = InMemorySaver()
    books = Books(series([80]))
    session = await initial(saver, books)
    app, _ = _app("legacy", saver)
    for field in ("client", "user_id", "thread", "job_id"):
        wrong = OWNER.model_copy(update={field: "other"})
        with pytest.raises(PermissionError):
            async with memory(app, books, wrong).analysis_turn():
                pytest.fail("wrong scope")
    books.data[B] = series([10])
    state = (await session.history()).restore()
    change = command(state, "other", Open(publication=B, branch="New"))
    await session.preview(change)
    with pytest.raises(Conflict, match="pending"):
        async with session.analysis_turn():
            pytest.fail("exposed a pending preview")
    await session.cancel(change)
    assert (await session.history()).restore().current == state.current


async def test_standalone_replay_keeps_its_receipt_and_never_returns_the_pending_preview():
    books, session, request, _, data = await sample(InMemorySaver())
    saved = await session.commit_verified(request, **data)
    state = (await session.history()).restore()
    books.data[B] = series([18])
    change = command(state, "refresh", Open(publication=B, branch="Refresh"))
    await session.preview(change)
    books.denied.add(B)
    assert await session.commit_verified(request, **data) == saved
    with pytest.raises(Conflict, match="pending"):
        async with session.analysis_turn():
            pytest.fail("exposed a pending preview")
    await session.cancel(change)
    assert (await session.history()).turns[-2] == saved


async def test_plain_reply_cannot_change_a_branch_or_bypass_verification():
    _, session, request, view, data = await sample(InMemorySaver())
    async with session.analysis_turn() as turn:
        before = await turn.history()
        with pytest.raises(Conflict, match="read-only"):
            await turn.commit(before.turns[-1].request, Reply(text="Open"))
        with pytest.raises(Conflict, match="scenario"):
            turn.origin(request, view.model_copy(update={"publication": B}))
        with pytest.raises(ValueError, match="requires verification"):
            await turn.commit(request, Reply(text="Точно", calculations=data["calculations"]))
    assert await session.history() == before


async def test_lost_receipt_replays_without_writing_again(monkeypatch):
    saver = InMemorySaver()
    books, session, request, _, data = await sample(saver)
    before = await session.history()
    write = books.graph.aupdate_state

    async def interrupted(*args, **kwargs):
        await write(*args, **kwargs)
        raise ConnectionError("receipt lost")

    monkeypatch.setattr(books.graph, "aupdate_state", interrupted)
    with pytest.raises(ConnectionError, match="receipt lost"):
        async with session.analysis_turn() as turn:
            await turn.commit_verified(request, **data)
    session = restart(saver, books)
    async with session.analysis_turn() as turn:
        found = (await turn.history()).find(request)
        assert found.delivery == "unknown"
        assert await turn.commit_verified(request, **data) == found
    assert (await session.history()).turns == (*before.turns, found)
