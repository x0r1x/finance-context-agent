"""Реестр книг: в памяти и на настоящем Redis 8 (fakeredis транзакции и типы не проверит)."""

from __future__ import annotations

import asyncio
import logging

import pytest
import redis.asyncio as aioredis

from finance_context_agent.clients.registry import (
    DecisionAttempt,
    MemoryBookRegistry,
    RedisBookRegistry,
    decision_scope,
    owner_key,
)
from tests.test_redis_checkpoint import redis_url  # noqa: F401

pytestmark = pytest.mark.asyncio


async def test_owner_key_joins_client_and_user() -> None:
    assert owner_key("openwebui", "u1") == "openwebui:u1"


async def test_memory_registry_puts_the_latest_use_first() -> None:
    registry = MemoryBookRegistry()
    owner = owner_key("openwebui", "u1")
    await registry.add(owner, "a")
    await registry.add(owner, "b")
    assert await registry.jobs(owner) == ["b", "a"]
    await registry.add(owner, "a")
    assert await registry.jobs(owner) == ["a", "b"]


async def test_memory_registry_keeps_owners_apart() -> None:
    registry = MemoryBookRegistry()
    await registry.add(owner_key("openwebui", "u1"), "a")
    await registry.add(owner_key("librechat", "u1"), "b")
    assert await registry.jobs(owner_key("openwebui", "u1")) == ["a"]
    assert await registry.jobs(owner_key("librechat", "u1")) == ["b"]
    assert await registry.jobs(owner_key("openwebui", "u2")) == []


async def test_redis_registry_keys_types_and_no_ttl(redis_url: str) -> None:  # noqa: F811
    client = aioredis.from_url(redis_url, decode_responses=True)
    try:
        await client.flushdb()
        registry = RedisBookRegistry(client)
        owner = owner_key("openwebui", "u1")
        await registry.add(owner, "job-a")
        entry = "reg:entry:openwebui:u1:job-a"
        assert await client.type("reg:user:openwebui:u1") == "zset"
        assert await client.type(entry) == "hash"
        first = await client.hgetall(entry)
        assert set(first) == {"added_at", "last_used_at"}
        assert await client.ttl("reg:user:openwebui:u1") == -1
        assert await client.ttl(entry) == -1

        await asyncio.sleep(0.01)
        await registry.add(owner, "job-a")
        second = await client.hgetall(entry)
        assert second["added_at"] == first["added_at"]
        assert float(second["last_used_at"]) > float(first["last_used_at"])
        assert await client.ttl(entry) == -1
    finally:
        await client.aclose()


async def test_redis_registry_orders_and_separates_owners(redis_url: str) -> None:  # noqa: F811
    client = aioredis.from_url(redis_url, decode_responses=True)
    try:
        await client.flushdb()
        registry = RedisBookRegistry(client)
        owner = owner_key("openwebui", "u1")
        await registry.add(owner, "a")
        await asyncio.sleep(0.01)
        await registry.add(owner, "b")
        await asyncio.sleep(0.01)
        await registry.add(owner, "a")
        await registry.add(owner_key("librechat", "u1"), "c")
        assert await registry.jobs(owner) == ["a", "b"]
        assert await registry.jobs(owner_key("librechat", "u1")) == ["c"]
        assert await registry.jobs(owner_key("openwebui", "u2")) == []
    finally:
        await client.aclose()


async def test_memory_registry_first_owner_keeps_the_book() -> None:
    registry = MemoryBookRegistry()
    first = owner_key("openwebui", "u1")
    second = owner_key("openwebui", "u2")
    await registry.add(first, "a")
    await registry.add(second, "a")
    assert await registry.claim_owner("a", second) == first
    assert await registry.claim_owner("a", first) == first


async def test_memory_registry_claim_owner_takes_a_book_without_an_owner() -> None:
    registry = MemoryBookRegistry()
    owner = owner_key("openwebui", "u1")
    assert await registry.claim_owner("a", owner) == owner
    assert await registry.claim_owner("a", owner_key("openwebui", "u2")) == owner


async def test_memory_registry_initial_books_get_the_first_listed_owner() -> None:
    first = owner_key("librechat", "alice")
    second = owner_key("librechat", "bob")
    registry = MemoryBookRegistry({first: ["a"], second: ["a"]})
    assert await registry.claim_owner("a", second) == first


async def test_redis_registry_owner_is_the_first_one_and_has_no_ttl(redis_url: str) -> None:  # noqa: F811
    client = aioredis.from_url(redis_url, decode_responses=True)
    try:
        await client.flushdb()
        registry = RedisBookRegistry(client)
        first = owner_key("openwebui", "u1")
        second = owner_key("openwebui", "u2")
        await registry.add(first, "job-a")
        await registry.add(second, "job-a")
        assert await client.get("reg:job:job-a:owner") == first
        assert await client.ttl("reg:job:job-a:owner") == -1
        assert await registry.claim_owner("job-a", second) == first
        assert await client.get("reg:job:job-a:owner") == first
        # Книга без владельца (попала в реестр до этого правила): владельцем становится заявитель.
        assert await registry.claim_owner("job-b", second) == second
        assert await registry.claim_owner("job-b", first) == second
        assert await client.ttl("reg:job:job-b:owner") == -1
    finally:
        await client.aclose()


async def test_the_owner_log_names_the_owner_like_the_add_log(
    caplog: pytest.LogCaptureFixture,
) -> None:
    registry = MemoryBookRegistry()
    first = owner_key("openwebui", "alice")
    with caplog.at_level(logging.INFO, logger="finance_context_agent.clients.registry"):
        await registry.claim_owner("job-1", first)
        await registry.claim_owner("job-1", owner_key("openwebui", "bob"))
    lines = [r.getMessage() for r in caplog.records if r.getMessage().startswith("registry owner")]
    assert lines == [
        "registry owner job_id=job-1 claimed=true owner=openwebui:alice",
        "registry owner job_id=job-1 claimed=false owner=openwebui:bob",
    ]


class _VanishingRedis:
    """Клиент, у которого ключ владельца первые ``empty_reads`` чтений кажется снятым."""

    def __init__(self, empty_reads: int) -> None:
        self.empty_reads = empty_reads
        self.sets = 0
        self.value: str | None = None

    async def set(self, key: str, value: str, nx: bool = False) -> bool:
        self.sets += 1
        if self.empty_reads == 0 and self.value is None:
            self.value = value
            return True
        return False

    async def get(self, key: str) -> str | None:
        if self.empty_reads > 0:
            self.empty_reads -= 1
            return None
        return self.value


async def test_redis_claim_owner_retries_once_when_the_key_is_gone() -> None:
    client = _VanishingRedis(empty_reads=1)
    registry = RedisBookRegistry(client)  # type: ignore[arg-type]
    assert await registry.claim_owner("job-1", "o:1") == "o:1"
    assert client.sets == 2


async def test_redis_claim_owner_never_returns_none_as_a_string(
    caplog: pytest.LogCaptureFixture,
) -> None:
    client = _VanishingRedis(empty_reads=5)
    registry = RedisBookRegistry(client)  # type: ignore[arg-type]
    with caplog.at_level(logging.WARNING, logger="finance_context_agent.clients.registry"):
        with pytest.raises(RuntimeError):
            await registry.claim_owner("job-1", "o:1")
    assert "registry owner missing job_id=job-1" in [r.getMessage() for r in caplog.records]

async def test_decision_reservation_is_independent_of_lock_lifetime(redis_url: str) -> None:  # noqa: F811
    async with aioredis.from_url(redis_url, decode_responses=True) as client:
        before = RedisBookRegistry(client)
        owner = owner_key("local", "alice")
        scope = decision_scope(owner, "job-for-decision-test", "cash_flow")
        token = await before.lock_decision(scope, ttl=30)
        assert token is not None
        attempt = DecisionAttempt("same-key", {"target": "cash-flow-row"}, 1.0)
        try:
            assert await before.set_decision_attempt(scope, token, attempt)
            assert await before.lock_decision(scope, ttl=30) is None
            assert await client.ttl(f"reg:decision:{scope}:attempt") == -1
        finally:
            await before.unlock_decision(scope, token)

        after = RedisBookRegistry(client)
        renewed = await after.lock_decision(scope, ttl=30)
        assert renewed is not None and renewed != token
        try:
            assert await after.decision_attempt(scope) == attempt
            assert not await after.set_decision_attempt(scope, token, None)
            assert await after.decision_attempt(scope) == attempt
            foreign = decision_scope(
                owner_key("local", "bob"), "job-for-decision-test", "cash_flow"
            )
            assert await after.decision_attempt(foreign) is None
        finally:
            await after.set_decision_attempt(scope, renewed, None)
            await after.unlock_decision(scope, renewed)
