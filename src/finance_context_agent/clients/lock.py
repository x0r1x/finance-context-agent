"""One in-flight run per thread. The lock is not a graph field."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from threading import Lock
from uuid import uuid4

import redis.asyncio as aioredis

from finance_context_agent.settings import field_default

_RELEASE = """
if redis.call("get", KEYS[1]) == ARGV[1] then
    return redis.call("del", KEYS[1])
end
return 0
"""


class MemoryThreadLock:
    """Single-process lock for tests. Production uses Redis."""

    # Different test applications can share one in-memory checkpoint store.
    _guard = Lock()

    def __init__(self) -> None:
        self._held: dict[str, str] = {}

    async def acquire(self, thread_id: str) -> str | None:
        with self._guard:
            if thread_id in self._held:
                return None
            token = uuid4().hex
            self._held[thread_id] = token
            return token

    @contextmanager
    def guarded(self, thread_id: str, token: str) -> Iterator[bool]:
        """Check ownership and run a synchronous in-memory publication under one guard."""
        with self._guard:
            yield self._held.get(thread_id) == token

    async def release(self, thread_id: str, token: str) -> bool:
        with self.guarded(thread_id, token) as held:
            if held:
                del self._held[thread_id]
            return held


class RedisThreadLock:
    def __init__(self, client: aioredis.Redis, *, ttl_seconds: int | None = None) -> None:
        self._redis = client
        self._ttl = int(field_default("lock_ttl_sec") if ttl_seconds is None else ttl_seconds)

    async def acquire(self, thread_id: str) -> str | None:
        token = uuid4().hex
        ok = await self._redis.set(self.key(thread_id), token, nx=True, ex=self._ttl)
        if not ok:
            return None
        return token

    async def release(self, thread_id: str, token: str) -> bool:
        return bool(await self._redis.eval(_RELEASE, 1, self.key(thread_id), token))

    @staticmethod
    def key(thread_id: str) -> str:
        return f"lock:{thread_id}"
