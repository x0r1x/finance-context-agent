"""Реестр книг: в памяти и на настоящем Redis 8 (fakeredis транзакции и типы не проверит)."""

from __future__ import annotations

import asyncio

import pytest
import redis.asyncio as aioredis

from finance_context_agent.clients.registry import (
    MemoryBookRegistry,
    RedisBookRegistry,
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
