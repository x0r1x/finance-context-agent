"""Interleave two independent clients immediately before Redis publishes the journal."""

import asyncio
from contextlib import asynccontextmanager

import pytest
import redis.asyncio as redis
from langgraph.checkpoint.redis.aio import AsyncRedisSaver

from finance_context_agent.agent.domain import Amend, Open, Reply
from finance_context_agent.agent.loop import run_analysis
from finance_context_agent.agent.memory.scenario import Conflict
from finance_context_agent.agent.tools.book import Book, Row
from finance_context_agent.clients.lock import RedisThreadLock
from finance_context_agent.clients.registry import RedisBookRegistry, owner_key
from finance_context_agent.settings import Settings
from tests.agent_cases import A, B, Books, change, command, memory, series
from tests.test_agent_loop import script, value
from tests.test_chat_engines import KEY, _app, _send
from tests.test_file_intake import _part
from tests.test_redis_checkpoint import redis_url as redis_url

POINTS = series([9], row="debt", first=2039, col="L", number=16)
BOOK = Book(publication=A, rows=(
    Row(sheet="Прогноз", row_key="debt", label="Остаток долга", facts=POINTS),
))


@asynccontextmanager
async def worker(url, *, seed=False):
    ttl = Settings(_env_file=None).saver_ttl()
    async with (
        redis.from_url(url, decode_responses=True) as client,
        AsyncRedisSaver.from_conn_string(url, ttl=ttl) as store,
    ):
        await store.asetup()
        app, _ = _app("v2", store)
        app.state.lock = RedisThreadLock(client)
        books = Books(POINTS)
        books.data[B] = series([12], row="debt", first=2039, col="L", number=16)
        session = memory(app, books)
        if seed:
            assert (await _send(app, job_id=A.job_id)).status_code == 200
            state = (await session.history()).restore()
            root = command(state, "open", Open(publication=A, branch="Base"))
            await session.preview(root)
            await session.commit(root, Reply(text="База"), proposed=POINTS)
        yield session, store, client, books


def edit(state, key, delta):
    operation = change(POINTS[0], delta)
    return command(state, key, Amend(changes=(operation,))), (operation.apply(POINTS[0]),)


async def analyze(session, state):
    model = script(
        ("read_rows", {"row_keys": ["debt"]}),
        ("plan_claims", {"claims": [{"key": "v", "left": "s1"}]}),
        ("finish", {"drafts": [value("v", "s1", 9_000_000)]}),
    )
    return await run_analysis(session, command(state, "read"), BOOK, model)


@pytest.mark.parametrize("read", [True, False])
@pytest.mark.parametrize("expire", [True, False])
async def test_racing_commit(redis_url, monkeypatch, read, expire):
    async with (
        worker(redis_url, seed=True) as (first, store, _, _),
        worker(redis_url) as (second, _, client, _),
    ):
        before = await first.history()
        state = before.restore()
        late, seven = edit(state, "late", -2)
        newer, fourteen = edit(state, "newer", 5)
        execute = store._redis.eval
        publications = []

        async def interleave(*args):
            nonlocal winner
            if expire:
                # Expire only the first lease. The caller's local deadline is still live.
                assert await client.pexpire(RedisThreadLock.key(KEY), 0)
                winner = await second.commit(newer, Reply(text="14"), proposed=fourteen)
                assert (await second.history()).find(newer) == winner
            else:
                with pytest.raises(Conflict, match="busy"):
                    await second.commit(newer, Reply(text="14"), proposed=fourteen)
            result = await execute(*args)
            publications.append(result)
            return result

        monkeypatch.setattr(store._redis, "eval", interleave)
        winner = None
        operation = analyze(first, state) if read else first.commit(
            late, Reply(text="7"), proposed=seven,
        )
        if expire:
            with pytest.raises(Conflict, match="lease"):
                await operation
        else:
            winner = await operation
            assert bool(winner.verification) == read
        assert publications == [0 if expire else 1]
        assert winner is not None

    async with worker(redis_url) as (fresh, store, client, _):
        journal = await fresh.history()
        assert journal.turns == (*before.turns, winner)
        expected = fourteen if expire else POINTS if read else seven
        assert journal.restore().current.facts == expected
        if expire:
            assert await fresh.commit(newer, Reply(text="Повтор")) == winner
            with pytest.raises(Conflict, match="stale"):
                await fresh.commit(late, Reply(text="7"), proposed=seven)
        pointer = store._make_redis_checkpoint_latest_key("v2_" + KEY, "")
        assert await client.ttl(pointer) > 0
        assert await client.ttl(await client.get(pointer)) > 0


@pytest.mark.parametrize("interruption", ["parent", "owner", "cancel"])
async def test_independent_publication_guards(redis_url, monkeypatch, interruption):
    async with (
        worker(redis_url, seed=True) as (first, store, _, _),
        worker(redis_url) as (second, _, client, books),
    ):
        before = await first.history()
        edit_request, facts = edit(before.restore(), "attempt", -2)
        execute = store._redis.eval
        lock = RedisThreadLock.key(KEY)
        pointer = store._make_redis_checkpoint_latest_key("v2_" + KEY, "")
        original = expected = await client.get(pointer)

        async def interrupt(*args):
            nonlocal expected
            if interruption == "cancel":
                raise asyncio.CancelledError
            if interruption == "parent":
                # Replace the physical checkpoint while preserving the lease,
                # scenario, revision and even the entire journal byte-for-byte.
                await books.graph.aupdate_state(
                    second._config, {"draft": "newer status"}, as_node="check",
                )
                expected = await client.get(pointer)
                assert expected != original
            else:
                assert await client.set(lock, "other", xx=True, ex=90)
            return await execute(*args)

        monkeypatch.setattr(store._redis, "eval", interrupt)
        with pytest.raises(asyncio.CancelledError if interruption == "cancel" else Conflict):
            await first.commit(edit_request, Reply(text="7"), proposed=facts)
        assert await client.get(pointer) == expected
        if interruption == "owner":
            assert await client.get(lock) == "other"
            assert await second._lock.release(KEY, "other")
        else:
            assert not await client.exists(lock)
        assert await second.history() == before


async def test_cancel_and_confirm_once_after_lost_response(redis_url, monkeypatch):
    async with worker(redis_url, seed=True) as (session, store, _, books):
        start = (await session.history()).restore()
        refresh = Open(publication=B, branch="revised")
        drop = command(start, "cancel", refresh)
        await session.preview(drop)
        receipt = await session.cancel(drop)
        assert await session.cancel(drop) == receipt
        with pytest.raises(Conflict, match="cancelled"):
            await session.commit(drop, Reply(text="Позднее подтверждение"), proposed=books.data[B])
        old = (await session.history()).restore()
        assert old.current == start.current
        refresh_request = command(old, "refresh", refresh)
        proposed = await session.preview(refresh_request)
        execute = store._redis.eval

        async def drop_response(*args):
            assert await execute(*args)
            raise ConnectionError("delivery interrupted")

        monkeypatch.setattr(store._redis, "eval", drop_response)
        with pytest.raises(ConnectionError, match="delivery"):
            await session.commit(refresh_request, Reply(text="Обновлено"), proposed=proposed)

    async with worker(redis_url) as (fresh, _, _, books):
        books.denied.add(B)
        with pytest.raises(PermissionError):
            await fresh.commit(refresh_request, Reply(text="Повтор"))
        books.denied.clear()
        saved = await fresh.commit(refresh_request, Reply(text="Повтор"))
        assert saved.delivery == "unknown" and saved.reply.text == "Обновлено"
        assert await fresh.commit(refresh_request, Reply(text="Ещё раз")) == saved
        with pytest.raises(Conflict, match="reused"):
            different = refresh_request.model_copy(update={"question": "Иной запрос"})
            await fresh.commit(different, Reply(text="Повтор"))
        await fresh.acknowledge(refresh_request)
        await fresh.acknowledge(refresh_request)
        final = await fresh.history()
        assert final.find(refresh_request).delivery == "confirmed"
        state = final.restore()
        assert len(state.versions) == 2
        assert state.current.parent == start.active
        assert state.current.publication == B and state.current.facts == proposed


@pytest.mark.parametrize("kind", ["status", "stream", "upload", "pending", "complete"])
async def test_late_http_cannot_undo_acknowledged_edit(redis_url, monkeypatch, kind):
    async with (
        worker(redis_url, seed=True) as (first, store, _, _),
        worker(redis_url) as (second, _, client, _),
    ):
        app, model = _app("legacy", store, op_wait_sec=0.02, intake_poll_sec=0.01)
        app.state.lock = first._lock
        parser = app.state.parser
        parser.upload_ids["new.xlsx"] = "another-book"
        content = [_part("new.xlsx")] if kind in {"upload", "pending"} else "Статус?"
        if kind in {"pending", "complete"}:
            parser.upload_status = "running"
            parser.status_script = ["running"]
        if kind == "complete":
            assert (await _send(app, [_part("new.xlsx")])).status_code == 200
            parser.status_script = ["succeeded"]
            content = ""
        before = await first.history()
        req, facts = edit(before.restore(), "winner", 5)
        execute = store._redis.eval
        published = []

        async def race(*args):
            assert await client.pexpire(RedisThreadLock.key(KEY), 0)
            await second.commit(req, Reply(text="14"), proposed=facts)
            await second.acknowledge(req)
            assert (await second.history()).find(req).delivery == "confirmed"
            published.append(await execute(*args))
            return published[-1]

        monkeypatch.setattr(store._redis, "eval", race)
        response = await _send(app, content, stream=kind == "stream")
        assert response.status_code == 409 and response.json()["error"] == "thread_busy"
        assert published == [0] and not model.seen

    async with worker(redis_url) as (fresh, _, _, _):
        after = await fresh.history()
        assert after.turns[:-1] == before.turns
        assert after.restore().current.facts == facts
        assert after.find(req).delivery == "confirmed"
        assert await fresh.commit(req, Reply(text="Повтор")) == after.find(req)


async def test_late_edit_cannot_remove_http_reply(redis_url, monkeypatch):
    async with (
        worker(redis_url, seed=True) as (first, store, _, _),
        worker(redis_url) as (second, other, client, _),
    ):
        before = await first.history()
        req, facts = edit(before.restore(), "late", -2)
        app, _ = _app("v2", other)
        app.state.lock = second._lock
        execute = store._redis.eval

        async def race(*args):
            assert await client.pexpire(RedisThreadLock.key(KEY), 0)
            assert (await _send(app, "Upload status?")).status_code == 200
            return await execute(*args)

        monkeypatch.setattr(store._redis, "eval", race)
        with pytest.raises(Conflict, match="lease"):
            await first.commit(req, Reply(text="7"), proposed=facts)

    async with worker(redis_url) as (fresh, _, _, _):
        after = await fresh.history()
        assert after.turns[:-1] == before.turns
        assert after.turns[-1].request.question == "Upload status?"
        assert after.restore().current.facts == POINTS


async def test_late_initial_pin_cannot_reset_newly_bound_session(redis_url, monkeypatch):
    async with (
        worker(redis_url) as (first, store, _, _),
        worker(redis_url) as (second, other, client, _),
    ):
        late, _ = _app("v2", store)
        late.state.lock = first._lock
        current, _ = _app("v2", other)
        current.state.lock = second._lock
        execute = store._redis.eval

        async def race(*args):
            assert await client.pexpire(RedisThreadLock.key(KEY), 0)
            assert (await _send(current, "Start", job_id=A.job_id)).status_code == 200
            return await execute(*args)

        monkeypatch.setattr(store._redis, "eval", race)
        assert (await _send(late, "Late", job_id="other")).status_code == 409
    async with worker(redis_url) as (fresh, _, _, _):
        history = await fresh.history()
        assert [t.request.question for t in history.turns] == ["Start"]


async def test_revoke_at_release_blocks_delivery_and_retry_without_losing_receipt(
    redis_url, monkeypatch,
):
    async with worker(redis_url, seed=True) as (session, _, client, books):
        registry = RedisBookRegistry(client)
        owner = owner_key(session.scope.client, session.scope.user_id)
        release = session._lock.release
        permitted = books.allowed

        async def allowed(scope, ref):
            return await permitted(scope, ref) and ref.job_id in await registry.jobs(owner)

        async def revoke(thread, token):
            assert await client.zrem(registry._user_key(owner), A.job_id)
            return await release(thread, token)

        before = await session.history()
        monkeypatch.setattr(books, "allowed", allowed)
        monkeypatch.setattr(session._lock, "release", revoke)
        for step in ("fresh", "retry", "history"):
            await registry.add(owner, A.job_id)
            with pytest.raises(PermissionError):
                if step == "history":
                    await session.history()
                elif step == "fresh":
                    await analyze(session, before.restore())
                else:
                    await run_analysis(session, command(before.restore(), "read"), BOOK, script())

    async with worker(redis_url) as (fresh, _, client, fresh_books):
        registry = RedisBookRegistry(client)
        monkeypatch.setattr(fresh_books, "allowed", allowed)
        with pytest.raises(PermissionError):
            await fresh.history()
        await registry.add(owner, A.job_id)
        saved = await fresh.history()
        receipt = saved.turns[-1]
        assert receipt.verification and receipt.delivery == "unknown"
        assert saved.turns == (*before.turns, receipt)
        model = script()
        assert await run_analysis(fresh, receipt.request, BOOK, model) == receipt
        assert not model.seen
