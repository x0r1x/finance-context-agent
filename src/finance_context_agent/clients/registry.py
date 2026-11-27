"""Реестр книг пользователя: какие job_id он присылал или открывал. Без TTL.

Ключи в Redis:
- ``reg:user:{owner}`` — ZSET, член ``job_id``, score — unix-время последнего использования;
- ``reg:entry:{owner}:{job_id}`` — HASH, поля ``added_at`` (один раз) и ``last_used_at``.
"""

from __future__ import annotations

import time

import redis.asyncio as aioredis


def owner_key(client: str, user_id: str) -> str:
    """Владелец книг. Двоеточий в частях нет: клиент из фиксированного набора, id по шаблону."""
    return f"{client}:{user_id}"


class MemoryBookRegistry:
    """Реестр в памяти процесса для тестов. В работе используется Redis."""

    def __init__(self, initial: dict[str, list[str]] | None = None) -> None:
        """``initial``: владелец -> его job_id, новые первыми (для тестов с готовым реестром)."""
        self._used: dict[str, dict[str, float]] = {}
        self._tick = 0.0
        for owner, job_ids in (initial or {}).items():
            for job_id in reversed(job_ids):
                self._record(owner, job_id)

    def _record(self, owner: str, job_id: str) -> None:
        # Монотонный счётчик вместо времени: два вызова подряд не получают одинаковый score.
        self._tick = max(self._tick + 1e-6, time.time())
        self._used.setdefault(owner, {})[job_id] = self._tick

    async def add(self, owner: str, job_id: str) -> None:
        self._record(owner, job_id)

    async def jobs(self, owner: str) -> list[str]:
        used = self._used.get(owner, {})
        return sorted(used, key=lambda job_id: used[job_id], reverse=True)


class RedisBookRegistry:
    def __init__(self, client: aioredis.Redis) -> None:
        self._redis = client

    async def add(self, owner: str, job_id: str) -> None:
        now = time.time()
        async with self._redis.pipeline(transaction=True) as pipe:
            pipe.zadd(self._user_key(owner), {job_id: now})
            pipe.hsetnx(self._entry_key(owner, job_id), "added_at", now)
            pipe.hset(self._entry_key(owner, job_id), "last_used_at", now)
            await pipe.execute()

    async def jobs(self, owner: str) -> list[str]:
        found = await self._redis.zrevrange(self._user_key(owner), 0, -1)
        return [str(item) for item in found]

    @staticmethod
    def _user_key(owner: str) -> str:
        return f"reg:user:{owner}"

    @staticmethod
    def _entry_key(owner: str, job_id: str) -> str:
        return f"reg:entry:{owner}:{job_id}"
