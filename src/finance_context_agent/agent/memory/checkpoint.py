"""Internal scenario API. The caller supplies trusted identity and a publication reader.

No HTTP field or model-generated text can mutate a scenario in this phase.
"""

from __future__ import annotations

import asyncio
import time
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from typing import Any, Protocol

from finance_context_agent.agent.domain import Fact, Name, Open, Publication, Record, Reply, Request
from finance_context_agent.agent.memory.history import Journal, Pending, Turn
from finance_context_agent.agent.memory.scenario import Conflict
from finance_context_agent.session import dialog_key
from finance_context_agent.settings import Settings
from finance_context_agent.turn import run_config, turn_budget


class Scope(Record):
    client: Name
    user_id: Name
    thread: Name
    job_id: Name


class Reader(Protocol):
    async def allowed(self, scope: Scope, ref: Publication) -> bool: ...

    async def read(
        self, scope: Scope, ref: Publication,
    ) -> tuple[Publication, tuple[Fact, ...]]: ...


class ScenarioMemory:
    """Use the agent checkpoint and the same per-dialogue lock as the chat endpoint.

    Each public method takes its own lease. Never call it inside another turn's lock.
    A preview reserves the exact source before fetching any values.
    """

    def __init__(
        self, scope: Scope, *, graph: Any, lock: Any, settings: Settings, reader: Reader,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self.scope = scope
        self._key = dialog_key(scope.client, scope.user_id, scope.thread)
        self._config = run_config(
            "v2_" + self._key, settings, client=scope.client, user_id=scope.user_id,
        )
        self._graph = graph
        self._lock = lock
        self._budget = turn_budget(settings)
        self._reader = reader
        self._clock = clock

    async def _authorize(self, ref: Publication) -> None:
        if (
            ref.job_id != self.scope.job_id
            or (ref.expires_at is not None and self._clock() >= ref.expires_at)
            or not await self._reader.allowed(self.scope, ref)
        ):
            raise PermissionError("publication unavailable")

    async def _read(self) -> Journal:
        snapshot = await self._graph.aget_state(self._config)
        if (
            snapshot.values.get("session_binding") != {"engine": "v2", "schema": "1"}
            or snapshot.values.get("job_id") != self.scope.job_id
        ):
            raise PermissionError("inactive session or book")
        journal = Journal.read(snapshot.values.get("journal"))
        journal.restore()
        return journal

    @asynccontextmanager
    async def _locked(self) -> AsyncIterator[Journal]:
        async with asyncio.timeout(self._budget):
            token = await self._lock.acquire(self._key)
            if token is None:
                raise Conflict("thread busy")
            try:
                journal = await self._read()
                # A full history can expose earlier inputs as well as the active one.
                sources = {
                    t.request.action.publication for t in journal.turns
                    if isinstance(t.request.action, Open) and t.status == "committed"
                }
                for ref in sources:
                    await self._authorize(ref)
                yield journal
            finally:
                await self._lock.release(self._key, token)

    async def _save(self, journal: Journal) -> None:
        encoded = journal.model_dump_json()
        restored = Journal.read(encoded)
        if restored != journal or restored.restore() != journal.restore():
            raise ValueError("lossy checkpoint")
        await self._graph.aupdate_state(self._config, {"journal": encoded}, as_node="check")
        if await self._read() != restored:
            raise Conflict("checkpoint changed during write")

    async def history(self) -> Journal:
        async with self._locked() as journal:
            if journal.pending:
                action = journal.pending.request.action
                if not isinstance(action, Open):
                    raise Conflict("invalid reservation")
                await self._authorize(action.publication)
            return journal

    async def preview(self, request: Request) -> tuple[Fact, ...]:
        """Persist a pin first. If retrieval fails, only that pin can be resumed."""
        action = request.action
        if not isinstance(action, Open):
            raise ValueError("expected publication")
        ref = action.publication
        async with self._locked() as journal:
            await self._authorize(ref)
            if existing := journal.find(request):
                if existing.status == "cancelled":
                    raise Conflict("cancelled intent")
                return existing.root
            state = journal.restore()
            state.check_parent(request)
            if any(v.branch == action.branch for v in state.versions.values()):
                raise Conflict("branch already exists")
            if journal.pending:
                if journal.pending.request != request:
                    raise Conflict("another publication pending")
                if journal.pending.preview:
                    return journal.pending.preview
            else:
                await self._save(Journal(turns=journal.turns, pending=Pending(request=request)))
            actual, points = await self._reader.read(self.scope, ref)
            if actual != ref:
                raise Conflict("publication changed")
            await self._authorize(ref)
            state.advance(request, Reply(text=""), points)
            pending = Pending(request=request, preview=points)
            await self._save(Journal(turns=journal.turns, pending=pending))
            return pending.preview

    async def cancel(self, request: Request) -> Turn:
        """Dropping a proposed book must still work if the new publication disappeared."""
        async with self._locked() as journal:
            if previous := journal.find(request):
                if previous.status == "cancelled":
                    return previous
                raise Conflict("already committed")
            if not journal.pending or journal.pending.request != request:
                raise Conflict("unknown reservation")
            turn = Turn(
                request=request, job_id=self.scope.job_id, reply=Reply(text=""),
                status="cancelled",
            )
            await self._save(journal.append(turn))
            return turn

    async def commit(
        self, request: Request, reply: Reply, *, proposed: tuple[Fact, ...] | None = None,
    ) -> Turn:
        """Commit or replay a checked turn. Open commits explicitly confirm its preview."""
        async with self._locked() as journal:
            if previous := journal.find(request):
                if previous.status == "cancelled":
                    raise Conflict("cancelled intent")
                return previous
            root: tuple[Fact, ...] = ()
            if isinstance(request.action, Open):
                pending = journal.pending
                if not pending or pending.request != request or not pending.preview:
                    raise Conflict("publication not previewed")
                await self._authorize(request.action.publication)
                root = pending.preview
                if proposed != root:
                    raise ValueError("confirmed inputs differ from preview")
            turn = Turn(request=request, job_id=self.scope.job_id, reply=reply, root=root)
            await self._save(journal.append(turn, proposed))
            return turn

    async def acknowledge(self, request: Request) -> None:
        """Only an explicit delivery acknowledgement changes the delivery status."""
        async with self._locked() as journal:
            previous = journal.find(request)
            if not previous:
                raise Conflict("unknown intent")
            if previous.delivery != "confirmed":
                turns = tuple(
                    t.model_copy(update={"delivery": "confirmed"}) if t is previous else t
                    for t in journal.turns
                )
                await self._save(Journal(turns=turns, pending=journal.pending))
