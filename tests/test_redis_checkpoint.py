"""Pause across two graph objects on a real Redis 8. fakeredis does not apply."""

from __future__ import annotations

import shutil
import subprocess
import time

import pytest
import redis.asyncio as aioredis

from finance_context_agent.clients.lock import RedisThreadLock
from finance_context_agent.clients.registry import MemoryBookRegistry
from finance_context_agent.graph import build_graph
from finance_context_agent.settings import Settings
from finance_context_agent.turn import new_turn_input, run_config
from tests.fakes import FakeParser, ScriptedModel, observation

pytestmark = pytest.mark.asyncio


def _docker(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(args, check=False, capture_output=True, text=True, timeout=180)


@pytest.fixture
async def redis_url():
    if shutil.which("docker") is None:
        pytest.skip("docker is not installed")
    name = "fca-redis-test"
    _docker("docker", "rm", "-f", name)
    started = _docker(
        "docker",
        "run",
        "-d",
        "--name",
        name,
        "-p",
        "127.0.0.1:6399:6379",
        "redis:8",
        "redis-server",
        "--appendonly",
        "yes",
        "--appendfsync",
        "everysec",
        "--requirepass",
        "testpass",
        "--maxmemory",
        "64mb",
        "--maxmemory-policy",
        "noeviction",
    )
    if started.returncode != 0:
        pytest.skip(started.stderr.strip() or "redis:8 did not start")
    url = "redis://:testpass@127.0.0.1:6399/0"
    client = aioredis.from_url(url, decode_responses=True)
    deadline = time.monotonic() + 30
    try:
        while True:
            try:
                if await client.ping():
                    break
            except Exception:
                if time.monotonic() > deadline:
                    pytest.skip("redis did not answer ping")
                await _asleep()
            else:
                break
        yield url
    finally:
        await client.aclose()
        _docker("docker", "rm", "-f", name)


async def _asleep() -> None:
    import asyncio

    await asyncio.sleep(0.2)


async def test_live_redis_keeps_the_route_pause_across_a_restart(redis_url: str) -> None:
    from langgraph.checkpoint.redis.aio import AsyncRedisSaver
    from langgraph.types import Command

    from tests.fakes import FakeRanker, catalog_row

    parser = FakeParser()
    parser.rows["job-1"] = [catalog_row("traffic", "Traffic Evolution")]
    parser.axes = [{"id": "forecast", "periods": [{"period_key": "2015"}]}]
    parser.observations[("job-1", "traffic")] = [
        observation("traffic", "2015", "1000", "B5", label="Traffic Evolution")
    ]
    # Проверка темы, затем роутер: CLM не уверен между «показателем» и «строкой».
    ranker = FakeRanker().push("books", {"books": 0.95, "other": 0.01}).push_route(
        "metric",
        kind_probabilities={"metric": 0.40, "row": 0.35, "overview": 0.10, "other": 0.05},
    )
    settings = Settings(_env_file=None, router_enabled=True)
    config = run_config("thread-route")
    ttl = settings.saver_ttl()

    async with AsyncRedisSaver.from_conn_string(redis_url, ttl=ttl) as saver:
        await saver.asetup()
        graph = build_graph(
            parser, ScriptedModel(), saver, settings, registry=MemoryBookRegistry(), ranker=ranker
        )
        await graph.ainvoke(
            new_turn_input("Покажи Traffic Evolution", "job-1"), config, durability="sync"
        )
        paused = await graph.aget_state(config)
        assert paused.next == ("ask_user",)
        assert paused.values["ask"]["kind"] == "route_pick"

    # «Рестарт»: новый сохранитель и новый граф, ранкер без очереди.
    async with AsyncRedisSaver.from_conn_string(redis_url, ttl=ttl) as saver:
        await saver.asetup()
        graph = build_graph(
            parser,
            ScriptedModel(),
            saver,
            settings,
            registry=MemoryBookRegistry(),
            ranker=FakeRanker(),
        )
        resumed = await graph.aget_state(config)
        assert resumed.next == ("ask_user",)
        await graph.ainvoke(Command(resume="2"), config, durability="sync")
        done = await graph.aget_state(config)
    assert done.next == ()
    assert "1000" in done.values["draft"]
    assert done.values["ask"] == {}


async def test_live_redis_keeps_the_book_and_the_lock(redis_url: str) -> None:
    from langgraph.checkpoint.redis.aio import AsyncRedisSaver

    parser = FakeParser()
    parser.observations[("job-1", "row-obs")] = [
        observation("row-obs", "2030", "1.25", "C10", label="DSCR")
    ]
    model = (
        ScriptedModel()
        .push_tools(
            [{"name": "read_cells", "arguments": {"row_keys": ["row-obs"], "periods": ["2030"]}}]
        )
        .push_text("DSCR в 2030 равен 1.25.")
        .push_text("Та же книга.")
    )
    config = run_config("thread-redis")
    ttl = Settings(_env_file=None).saver_ttl()

    async with AsyncRedisSaver.from_conn_string(redis_url, ttl=ttl) as saver:
        await saver.asetup()
        graph = build_graph(
            parser, model, saver, Settings(_env_file=None), registry=MemoryBookRegistry()
        )
        await graph.ainvoke(
            new_turn_input("Какой DSCR в 2030?", "job-1"), config, durability="sync"
        )
        done = await graph.aget_state(config)
        assert done.next == ()
        assert done.values["citations"][0]["row_key"] == "row-obs"

    async with AsyncRedisSaver.from_conn_string(redis_url, ttl=ttl) as saver:
        await saver.asetup()
        graph = build_graph(
            parser, model, saver, Settings(_env_file=None), registry=MemoryBookRegistry()
        )
        await graph.ainvoke(
            new_turn_input("А это та же книга?", "job-1"),
            config,
            durability="sync",
        )
        followed = await graph.aget_state(config)
    assert followed.values["job_id"] == "job-1"
    assert "Та же книга." in followed.values["draft"]

    client = aioredis.from_url(redis_url, decode_responses=True)
    try:
        lock = RedisThreadLock(client)
        token = await lock.acquire("thread-redis")
        assert token
        assert await lock.acquire("thread-redis") is None
        await lock.release("thread-redis", "other-token")
        assert await lock.acquire("thread-redis") is None
        await lock.release("thread-redis", token)
        again = await lock.acquire("thread-redis")
        assert again
        await lock.release("thread-redis", again)
    finally:
        await client.aclose()


async def test_live_redis_pins_both_engines_across_restarts(redis_url: str) -> None:
    from langgraph.checkpoint.redis.aio import AsyncRedisSaver

    from tests.test_chat_engines import _app, _send

    ttl = Settings(_env_file=None).saver_ttl()
    async with AsyncRedisSaver.from_conn_string(redis_url, ttl=ttl) as saver:
        await saver.asetup()
        app, model = _app("legacy", saver)
        assert (await _send(app, thread="original", job_id="job-1")).status_code == 200
        assert model.seen
    async with AsyncRedisSaver.from_conn_string(redis_url, ttl=ttl) as saver:
        await saver.asetup()
        app, model = _app("v2", saver)
        app.state.lock = RedisThreadLock(saver._redis)
        assert (await _send(app, thread="original")).status_code == 200 and model.seen
        result = await _send(app, thread="new", job_id="job-1")
        assert result.json()["gaps"] == ["v2:analysis_unavailable"]
    async with AsyncRedisSaver.from_conn_string(redis_url, ttl=ttl) as saver:
        await saver.asetup()
        app, model = _app("legacy", saver)
        app.state.lock = RedisThreadLock(saver._redis)
        assert (await _send(app, thread="new")).json()["gaps"] == result.json()["gaps"]
        assert (await _send(app, thread="new", job_id="different")).status_code == 409
        assert not model.seen


async def test_live_redis_recovers_a_pinned_read_and_committed_delta(redis_url: str) -> None:
    from langgraph.checkpoint.redis.aio import AsyncRedisSaver

    from finance_context_agent.agent.domain import Amend, Open, Reply
    from tests.agent_cases import A, Books, change, command, memory, series
    from tests.test_chat_engines import _app, _send

    ttl = Settings(_env_file=None).saver_ttl()
    books = Books(series([-5, 2, -1]))
    async with aioredis.from_url(redis_url, decode_responses=True) as redis:
        async with AsyncRedisSaver.from_conn_string(redis_url, ttl=ttl) as saver:
            await saver.asetup()
            app, _ = _app("v2", saver)
            app.state.lock = RedisThreadLock(redis)
            assert (await _send(app, job_id="book")).status_code == 200
            session = memory(app, books)
            state = (await session.history()).restore()
            root = command(state, "root", Open(publication=A, branch="base"))
            await session.preview(root)

        async with AsyncRedisSaver.from_conn_string(redis_url, ttl=ttl) as saver:
            await saver.asetup()
            app, _ = _app("legacy", saver)
            app.state.lock = RedisThreadLock(redis)
            session = memory(app, books)
            await session.commit(root, Reply(text="База"), proposed=series([-5, 2, -1]))
            state = (await session.history()).restore()
            action = Amend(changes=(change(state.current.facts[1], -5),))
            edit = command(state, "edit", action)
            turn = await session.commit(edit, Reply(text="Изменено"), proposed=series([-5, -3, -1]))

        async with AsyncRedisSaver.from_conn_string(redis_url, ttl=ttl) as saver:
            await saver.asetup()
            app, _ = _app("legacy", saver)
            app.state.lock = RedisThreadLock(redis)
            session = memory(app, books)
            assert await session.commit(edit, Reply(text="retry")) == turn
            restored = (await session.history()).restore()
            assert restored.revision == state.revision + 1
            assert restored.current.point("EBITDA", "2028").value == -3
            assert books.reads == [A]
