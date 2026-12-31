"""Internal scenario API. The caller supplies trusted identity and a publication reader.

No HTTP field or model-generated text can mutate a scenario in this phase.
"""

from __future__ import annotations

import asyncio
import time
from collections import Counter
from collections.abc import AsyncIterator, Callable, Mapping
from contextlib import asynccontextmanager
from typing import Any, Protocol

from langgraph.checkpoint.base import get_checkpoint_id

from finance_context_agent.agent.adapters.positions import PinnedBook, PositionBooks, Recovery
from finance_context_agent.agent.domain import (
    Calculation,
    Fact,
    Name,
    Open,
    Origin,
    Publication,
    Record,
    Reply,
    Request,
)
from finance_context_agent.agent.memory.history import Journal, Pending, Turn
from finance_context_agent.agent.memory.publication import JournalWrite
from finance_context_agent.agent.memory.scenario import Conflict, State, Version
from finance_context_agent.agent.positions.reading import Assignment
from finance_context_agent.agent.tools.book import Book
from finance_context_agent.agent.verify.claims import (
    Draft,
    Execution,
    Plan,
    Report,
    Source,
    verify_claims,
)
from finance_context_agent.agent.verify.evidence import Citation
from finance_context_agent.agent.verify.rendering import render
from finance_context_agent.session import dialog_key
from finance_context_agent.settings import Settings
from finance_context_agent.turn import run_config, turn_budget

FALLBACK = {
    "ambiguous": "Уточните, какой из вариантов в книге использовать.",
    "insufficient_data": "Для подтверждения ответа недостаточно данных.",
    "unsupported": "Для такого вывода нужны дополнительные инструменты или условия.",
    "no_progress": "Не удалось подтвердить вывод. Повторная проверка не дала новых сведений.",
}


def _is_fallback(reply: Reply) -> bool:
    return any(reply == Reply(text=text, gaps=(code,)) for code, text in FALLBACK.items())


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

    For multi-step analysis use the handle yielded by analysis_turn throughout.
    Standalone operations still take their own lease.
    A preview reserves the exact source before fetching any values.
    """

    def __init__(
        self, scope: Scope, *, graph: Any, lock: Any, settings: Settings, reader: Reader,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self._scope = scope
        self._key = dialog_key(scope.client, scope.user_id, scope.thread)
        self._config = run_config(
            "v2_" + self._key, settings, client=scope.client, user_id=scope.user_id,
        )
        self._graph = graph
        self._lock = lock
        self._budget = turn_budget(settings)
        self._reader = reader
        self._clock = clock
        self._active_turn: AnalysisTurn | None = None

    @property
    def scope(self) -> Scope:
        return self._scope

    def origin(self, request: Request, version: Version) -> Origin:
        return Origin(
            dialog_id=self._key, request_key=request.key, publication=version.publication,
            version=version.number,
        )

    def _positions(self, ref: Publication) -> PositionBooks | None:
        if ref.schema_version != "positions-1":
            return None
        if not isinstance(self._reader, PositionBooks):
            raise PermissionError("pinned position verifier required")
        return self._reader

    def _opening(
        self, request: Request, state: State, journal: Journal,
        saved: Assignment | None = None,
    ) -> PinnedBook | None:
        action = request.action
        if not isinstance(action, Open) or action.publication.schema_version != "positions-1":
            return None
        positions = self._positions(action.publication)
        assert positions is not None
        return positions.opening(request, state, journal, saved)

    def _check_dialog(self, journal: Journal) -> None:
        pinned = False
        state = journal.restore()
        for turn in journal.turns:
            action = turn.request.action
            if (isinstance(action, Open) and turn.status == "committed"
                    and (item := self._opening(turn.request, state, journal, turn.opening_pin))):
                pinned = True
                # Loading order is not presentation order. Never rewrite the
                # original root or the references displayed in later turns.
                if Counter(turn.root) != Counter(item.facts):
                    raise Conflict("pinned root facts changed")
                item.gate.check_points(turn.root_positions)
                item.gate.check_history(journal)
            elif getattr(turn, "root_positions", ()):
                raise Conflict("unexpected positional root")
            if pinned and turn.status == "committed" and not turn.verification:
                # A pre-open intake message is allowed. Once a positional book is
                # active, restoring arbitrary text would bypass the write guard.
                safe = turn.reply == Reply(text="") if action else _is_fallback(turn.reply)
                if not safe:
                    raise Conflict("unverified position history")
            if turn.verification and turn.verification.plan.origin.dialog_id != self._key:
                raise PermissionError("wrong verification owner")
            if any(c.origin and c.origin.dialog_id != self._key for c in turn.reply.calculations):
                raise PermissionError("wrong calculation owner")

    async def _check_access(self, ref: Publication) -> None:
        def expired() -> bool:
            return ref.expires_at is not None and self._clock() >= ref.expires_at

        self._positions(ref)
        if ref.job_id != self.scope.job_id or expired():
            raise PermissionError("publication unavailable")
        if await self._reader.allowed(self.scope, ref) is not True or expired():
            raise PermissionError("publication unavailable")

    async def _authorize(self, ref: Publication) -> None:
        await self._check_access(ref)
        turn = self._active_turn
        if turn is None:
            raise Conflict("inactive turn")
        turn._check()
        turn._sources.add(ref)

    async def _read(self) -> tuple[Journal, str]:
        snapshot = await self._graph.aget_state(self._config)
        if (
            snapshot.values.get("session_binding") != {"engine": "v2", "schema": "1"}
            or snapshot.values.get("job_id") != self.scope.job_id
        ):
            raise PermissionError("inactive session or book")
        journal = Journal.read(snapshot.values.get("journal"))
        self._check_dialog(journal)
        checkpoint_id = get_checkpoint_id(snapshot.config)
        if not checkpoint_id:
            raise Conflict("missing checkpoint version")
        return journal, checkpoint_id

    async def _authorize_history(self, journal: Journal) -> None:
        # A full history can expose earlier inputs as well as the active one.
        sources = {
            t.request.action.publication for t in journal.turns
            if isinstance(t.request.action, Open) and t.status == "committed"
        }
        for ref in sources:
            await self._authorize(ref)

    @asynccontextmanager
    async def _leased_turn(self) -> AsyncIterator[AnalysisTurn]:
        deadline = asyncio.get_running_loop().time() + self._budget
        async with asyncio.timeout_at(deadline):
            token = await self._lock.acquire(self._key)
            if token is None:
                raise Conflict("thread busy")
            try:
                journal, checkpoint_id = await self._read()
                turn = AnalysisTurn(self, journal, deadline, token, checkpoint_id)
                self._active_turn = turn
                try:
                    await self._authorize_history(journal)
                    turn._check()
                    yield turn
                finally:
                    if self._active_turn is turn:
                        self._active_turn = None
            finally:
                released = await self._lock.release(self._key, token)
            # Even a replay without a write must not escape on a lost lease.
            if not released:
                raise Conflict("lost lease")
            # Release can itself block. Check the exact publications this turn
            # touched, even if another turn has since acquired the same thread.
            for ref in turn._sources:
                await self._check_access(ref)
            if turn._recovery:
                await turn._recovery.recheck()
            turn._check_deadline()

    @asynccontextmanager
    async def _locked(self) -> AsyncIterator[Journal]:
        async with self._leased_turn() as turn:
            yield turn._journal

    @asynccontextmanager
    async def analysis_turn(self) -> AsyncIterator[AnalysisTurn]:
        """Hold one dialogue lease from the first read through one analytical reply."""
        async with self._leased_turn() as turn:
            if turn._journal.pending:
                raise Conflict("publication change pending")
            yield turn

    async def _save(self, journal: Journal) -> None:
        self._check_dialog(journal)
        encoded = journal.model_dump_json()
        restored = Journal.read(encoded)
        if restored != journal or restored.restore() != journal.restore():
            raise ValueError("lossy checkpoint")
        # Serialization and replay above are synchronous and can consume the budget.
        if self._active_turn is None:
            raise Conflict("inactive turn")
        turn = self._active_turn
        turn._check()
        writer = JournalWrite(
            self._graph.checkpointer, self._lock, self._key, turn._token,
            turn._checkpoint_id, turn._recheck,
        )
        result = await self._graph.aupdate_state(
            writer.config(self._config), {"journal": encoded}, as_node="check",
        )
        current, checkpoint_id = await self._read()
        if checkpoint_id != get_checkpoint_id(result) or current != restored:
            raise Conflict("checkpoint changed during write")
        turn._checkpoint_id = checkpoint_id
        turn._journal = restored
        await turn._recheck()

    async def history(self) -> Journal:
        """Resume the journal, reconciling confirmed replacements before the next intent."""
        async with self._leased_turn() as turn:
            journal = turn._journal
            if journal.pending:
                pending = journal.pending
                action = pending.request.action
                if not isinstance(action, Open):
                    raise Conflict("invalid reservation")
                await self._authorize(action.publication)
                self._opening(pending.request, journal.restore(), journal, pending.opening_pin)
            elif isinstance(self._reader, PositionBooks):
                state = journal.restore()
                if state.active and (recovery := await self._reader.recovery(journal)):
                    # The registry persisted each explicit replacement before its first
                    # GET. Publish only cancellations, never values or a new active root.
                    for request, pin in recovery.cancellations(state):
                        journal = journal.append(Turn(
                            request=request, job_id=self.scope.job_id, reply=Reply(text=""),
                            status="cancelled", opening_pin=pin,
                        ))
                    self._reader.check_recovery(recovery, journal)
                    turn._recovery = recovery
                    await self._save(journal)
            return journal

    async def preview(self, request: Request) -> tuple[Fact, ...]:
        """Persist a pin first. If retrieval fails, only that pin can be resumed."""
        action = request.action
        if not isinstance(action, Open):
            raise ValueError("expected publication")
        ref = action.publication
        self._positions(ref)
        async with self._locked() as journal:
            await self._authorize(ref)
            if existing := journal.find(request):
                if existing.status == "cancelled":
                    raise Conflict("cancelled intent")
                return existing.root
            state = journal.restore()
            state.check_parent(request)
            if journal.pending and journal.pending.request != request:
                raise Conflict("another publication pending")
            item = self._opening(
                request, state, journal, journal.pending.opening_pin if journal.pending else None,
            )
            pin = item.gate.reader.assignment if item else None
            if item:
                await item.gate.reader.authorize_open()
            if any(v.branch == action.branch for v in state.versions.values()):
                raise Conflict("branch already exists")
            if journal.pending:
                if journal.pending.preview:
                    if item:
                        item.gate.check_points(journal.pending.root_positions)
                        if Counter(item.facts) != Counter(journal.pending.preview):
                            raise Conflict("pinned preview changed")
                    return journal.pending.preview
            else:
                reservation = Pending(request=request, opening_pin=pin)
                await self._save(Journal(turns=journal.turns, pending=reservation))
            actual, points = await self._reader.read(self.scope, ref)
            if actual != ref:
                raise Conflict("publication changed")
            await self._authorize(ref)
            state.advance(request, Reply(text=""), points)
            extra = {"root_positions": item.gate.checkpoints()} if item else {}
            pending = Pending(request=request, preview=points, opening_pin=pin, **extra)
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
                status="cancelled", opening_pin=journal.pending.opening_pin,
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
                if previous.verification and self._positions(
                    previous.verification.plan.origin.publication,
                ):
                    raise Conflict("replay through analytical verification")
                return previous
            if isinstance(self._reader, PositionBooks) and (
                request.action is None or reply != Reply(text="")
            ):
                raise Conflict("position analysis requires verification")
            root: tuple[Fact, ...] = ()
            extra = {}
            if isinstance(request.action, Open):
                pending = journal.pending
                if not pending or pending.request != request or not pending.preview:
                    raise Conflict("publication not previewed")
                await self._authorize(request.action.publication)
                root = pending.preview
                if item := self._opening(
                    request, journal.restore(), journal, pending.opening_pin,
                ):
                    await item.gate.reader.authorize_open()
                    item.gate.check_points(pending.root_positions)
                    extra["root_positions"] = pending.root_positions
                    extra["opening_pin"] = item.gate.reader.assignment
                if proposed != root:
                    raise ValueError("confirmed inputs differ from preview")
            turn = Turn(request=request, job_id=self.scope.job_id, reply=reply, root=root, **extra)
            await self._save(journal.append(turn, proposed))
            return turn

    async def commit_verified(
        self, request: Request, *, plan: Plan, book: Book, citations: Mapping[str, Citation],
        calculations: tuple[Calculation, ...], drafts: tuple[Draft, ...],
    ) -> Turn:
        """Check and persist an analytical turn under the same lease, rechecking pinned inputs."""
        # A previous receipt may still be replayed while a new book is pending.
        async with self._leased_turn() as turn:
            return await turn.commit_verified(
                request, plan=plan, book=book, citations=citations,
                calculations=calculations, drafts=drafts,
            )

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


class AnalysisTurn:
    """Task-bound access to one read-only intent inside ScenarioMemory.analysis_turn()."""

    def __init__(
        self, memory: ScenarioMemory, journal: Journal, deadline: float,
        token: str, checkpoint_id: str,
    ) -> None:
        self._memory = memory
        self._journal = journal
        self._deadline = deadline
        self._token = token
        self._checkpoint_id = checkpoint_id
        self._sources: set[Publication] = set()
        self._recovery: Recovery | None = None
        self._owner = asyncio.current_task()
        self._request: Request | None = None

    def _check(self) -> None:
        if self._memory._active_turn is not self or self._owner is not asyncio.current_task():
            raise Conflict("inactive analysis turn")
        self._check_deadline()

    def _check_deadline(self) -> None:
        if self._owner is not None and self._owner.cancelling():
            raise asyncio.CancelledError
        # A synchronous calculation may have run past the deadline without yielding.
        if asyncio.get_running_loop().time() >= self._deadline:
            raise TimeoutError("analysis turn expired")
        now = self._memory._clock()
        if any(ref.expires_at is not None and now >= ref.expires_at for ref in self._sources):
            raise PermissionError("publication unavailable")

    async def _recheck(self) -> None:
        self._check()
        for ref in self._sources:
            await self._memory._authorize(ref)
        if self._recovery:
            await self._recovery.recheck()
        self._check()

    async def history(self) -> Journal:
        self._check()
        await self._memory._authorize_history(self._journal)
        self._check()
        return self._journal

    def origin(self, request: Request, version: Version) -> Origin:
        self._check_request(request)
        state = self._journal.restore()
        state.check_parent(request)
        if version != state.version(state.viewed):
            raise Conflict("wrong scenario or publication")
        self._request = request
        return self._memory.origin(request, version)

    def _check_request(self, request: Request) -> None:
        self._check()
        if request.action is not None:
            raise Conflict("expected read-only turn")
        if self._request is not None and request != self._request:
            raise Conflict("another intent in analysis turn")

    def check_catalogue(self, book: Book) -> None:
        """Before the first model call, check labels and scope as well as the pin."""
        self._check()
        if book.publication and (positions := self._memory._positions(book.publication)):
            positions.require(book.publication, book=book)

    def _catalogue(self) -> PinnedBook | None:
        self._check()
        if not isinstance(self._memory._reader, PositionBooks):
            return None
        state = self._journal.restore()
        ref = state.version(state.viewed).publication
        return self._memory._reader.require(ref)

    def check_calculation(
        self, execution: Execution, sources: Mapping[str, Source], calculation: Calculation,
    ) -> None:
        """Reject an inadmissible calculation before allocating a result handle."""
        if item := self._catalogue():
            item.gate.check_calculation(execution, sources, calculation, journal=self._journal)

    def preview(self, report: Report) -> Report:
        if item := self._catalogue():
            return item.gate.preview(report, self._journal)
        return report

    async def check_replay(self, previous: Turn, book: Book) -> None:
        self._check()
        if previous.verification:
            ref = previous.verification.plan.origin.publication
            if positions := self._memory._positions(ref):
                positions.require(ref, book=book)
                await positions.verify(previous.verification, self._journal, replay=True)
                await self._recheck()

    async def _finish(self, turn: Turn) -> Turn:
        previous = self._journal.find(turn.request)
        updated = self._journal if previous else self._journal.append(turn)
        await self.history()
        if await self._memory._read() != (self._journal, self._checkpoint_id):
            raise Conflict("checkpoint changed during analysis")
        self._check()
        self._request = turn.request
        if previous:
            await self._recheck()
            return previous
        await self._memory._save(updated)
        self._check()
        return turn

    async def commit(self, request: Request, reply: Reply) -> Turn:
        """Persist only a server-supplied gap or clarification without financial records."""
        self._check_request(request)
        if reply != Reply(text=reply.text, gaps=reply.gaps):
            raise ValueError("financial reply requires verification")
        if isinstance(self._memory._reader, PositionBooks) and not _is_fallback(reply):
            raise ValueError("only server fallback allowed without position proof")
        if previous := self._journal.find(request):
            if previous.verification and self._memory._positions(
                previous.verification.plan.origin.publication,
            ):
                raise Conflict("replay through analytical verification")
        return await self._finish(Turn(
            request=request, job_id=self._memory.scope.job_id, reply=reply,
        ))

    async def commit_verified(
        self, request: Request, *, plan: Plan, book: Book, citations: Mapping[str, Citation],
        calculations: tuple[Calculation, ...], drafts: tuple[Draft, ...],
    ) -> Turn:
        self._check_request(request)
        if previous := self._journal.find(request):
            if not previous.verification or previous.verification.plan != plan:
                raise Conflict("verification plan changed")
            await self.check_replay(previous, book)
            return await self._finish(previous)
        if self._journal.pending:
            raise Conflict("expected read-only turn")
        state = self._journal.restore()
        state.check_parent(request)
        selected = state.version(state.viewed)
        if self._memory.origin(request, selected) != plan.origin:
            raise Conflict("wrong verification origin")
        self.check_catalogue(book)
        report = verify_claims(
            plan, book=book, version=selected, citations=citations,
            calculations=calculations, drafts=drafts,
        )
        if positions := self._memory._positions(selected.publication):
            report = await positions.verify(report, self._journal, replay=False)
            await self._recheck()
        return await self._finish(Turn(
            request=request, job_id=self._memory.scope.job_id,
            verification=report, reply=render(report, request=request),
        ))
