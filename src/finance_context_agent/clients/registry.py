"""Реестр книг пользователя: какие job_id он присылал или открывал. Без TTL.

Ключи в Redis:
- ``reg:user:{owner}`` — ZSET, член ``job_id``, score — unix-время последнего использования;
- ``reg:entry:{owner}:{job_id}`` — HASH, поля ``added_at`` (один раз) и ``last_used_at``;
- ``reg:job:{job_id}:owner`` — строка, владелец решений по книге: первый, кто её записал
  (``SET NX``, без TTL). Решения в сервис анализа шлёт только он.
"""

from __future__ import annotations

import logging
import time

import redis.asyncio as aioredis

logger = logging.getLogger(__name__)


def _log_owner(job_id: str, owner: str, claimed: bool) -> None:
    # Как в соседних строках файла (``registry add owner=…``): owner пишем целиком.
    logger.info("registry owner job_id=%s claimed=%s owner=%s", job_id, str(claimed).lower(), owner)


def owner_key(client: str, user_id: str) -> str:
    """Владелец книг. Двоеточий в частях нет: клиент из фиксированного набора, id по шаблону."""
    return f"{client}:{user_id}"


class MemoryBookRegistry:
    """Реестр в памяти процесса для тестов. В работе используется Redis."""

    def __init__(self, initial: dict[str, list[str]] | None = None) -> None:
        """``initial``: владелец -> его job_id, новые первыми (для тестов с готовым реестром)."""
        self._used: dict[str, dict[str, float]] = {}
        self._owners: dict[str, str] = {}
        self._tick = 0.0
        for owner, job_ids in (initial or {}).items():
            for job_id in reversed(job_ids):
                self._record(owner, job_id)
                self._owners.setdefault(job_id, owner)

    def _record(self, owner: str, job_id: str) -> None:
        # Монотонный счётчик вместо времени: два вызова подряд не получают одинаковый score.
        self._tick = max(self._tick + 1e-6, time.time())
        self._used.setdefault(owner, {})[job_id] = self._tick

    async def add(self, owner: str, job_id: str) -> None:
        new = job_id not in self._used.get(owner, {})
        self._record(owner, job_id)
        logger.info("registry add owner=%s job_id=%s new=%s", owner, job_id, str(new).lower())
        _log_owner(job_id, owner, claimed=job_id not in self._owners)
        self._owners.setdefault(job_id, owner)

    async def claim_owner(self, job_id: str, owner: str) -> str:
        """Записывает владельца решений, если его ещё нет, и возвращает того, кто им стал."""
        claimed = job_id not in self._owners
        current = self._owners.setdefault(job_id, owner)
        _log_owner(job_id, owner, claimed)
        return current

    async def jobs(self, owner: str) -> list[str]:
        used = self._used.get(owner, {})
        logger.info("registry jobs owner=%s count=%d", owner, len(used))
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
            pipe.set(self._owner_key(job_id), owner, nx=True)
            results = await pipe.execute()
        # HSETNX отвечает 1, если запись о книге создана впервые.
        new = bool(results[1]) if len(results) > 1 else None
        logger.info(
            "registry add owner=%s job_id=%s%s",
            owner,
            job_id,
            "" if new is None else f" new={str(new).lower()}",
        )
        # SET NX отвечает True, если владельца у книги ещё не было.
        _log_owner(job_id, owner, claimed=bool(results[3]) if len(results) > 3 else False)

    async def claim_owner(self, job_id: str, owner: str) -> str:
        """Записывает владельца решений, если его ещё нет, и возвращает того, кто им стал."""
        key = self._owner_key(job_id)
        claimed = bool(await self._redis.set(key, owner, nx=True))
        current = await self._redis.get(key)
        if current is None:
            # Ключ могли снять между SET и GET: один повтор, а не строка «None».
            claimed = bool(await self._redis.set(key, owner, nx=True))
            current = await self._redis.get(key)
        if current is None:
            logger.warning("registry owner missing job_id=%s", job_id)
            raise RuntimeError("не удалось прочитать владельца книги")
        _log_owner(job_id, owner, claimed)
        return str(current)

    async def jobs(self, owner: str) -> list[str]:
        found = await self._redis.zrevrange(self._user_key(owner), 0, -1)
        logger.info("registry jobs owner=%s count=%d", owner, len(found))
        return [str(item) for item in found]

    @staticmethod
    def _user_key(owner: str) -> str:
        return f"reg:user:{owner}"

    @staticmethod
    def _owner_key(job_id: str) -> str:
        return f"reg:job:{job_id}:owner"

    @staticmethod
    def _entry_key(owner: str, job_id: str) -> str:
        return f"reg:entry:{owner}:{job_id}"
