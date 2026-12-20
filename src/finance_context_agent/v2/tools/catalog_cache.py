"""One private, ephemeral catalogue per authorized graph invocation."""

from __future__ import annotations

import asyncio
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field

from finance_context_agent.clients.parser import ParserClient


@dataclass
class _Turn:
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    rows: dict[tuple, list[dict]] = field(default_factory=dict)
    active: bool = True


_current: ContextVar[_Turn | None] = ContextVar("v2_catalog", default=None)


@contextmanager
def catalog_turn() -> Iterator[None]:
    """Never put a full workbook catalogue in graph state, config or a checkpoint."""
    turn = _Turn()
    token = _current.set(turn)
    try:
        yield
    finally:
        turn.active = False
        turn.rows.clear()
        _current.reset(token)


async def turn_rows(ctx, identity) -> list[dict]:
    """Call only after checking ownership, publication and previous state identity."""
    parser = ctx.parser

    async def load():
        if isinstance(parser, ParserClient):
            return await parser.list_rows(ctx.job_id, expected_etag=identity[-1])
        return await parser.list_rows(ctx.job_id)

    turn = _current.get()
    if turn is None or not turn.active or not getattr(ctx, "turn_id", None):
        return await load()
    key = (id(parser), ctx.turn_id, *identity)
    async with turn.lock:
        if key not in turn.rows:
            rows = await load()
            if turn.active:
                turn.rows[key] = rows
            return rows
        return turn.rows[key]
