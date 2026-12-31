"""Internal bridge between pinned FCB traversals, the catalogue and the journal."""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol, Self

from finance_context_agent.agent.domain import Calculation, Fact, Open, Publication, Request
from finance_context_agent.agent.positions.reading import Assignment, Reading, Reference
from finance_context_agent.agent.positions.schema import Position, RowQuery
from finance_context_agent.agent.positions.transport import PinnedPositions
from finance_context_agent.agent.tools.book import Book, Row

if TYPE_CHECKING:
    from finance_context_agent.agent.memory.checkpoint import Scope
    from finance_context_agent.agent.memory.history import Journal
    from finance_context_agent.agent.memory.scenario import State
    from finance_context_agent.agent.verify.claims import Execution, Report, Source


class PositionVerifier(Protocol):
    """The server binds the measure dictionary and operation policy, never the model."""

    reader: PinnedPositions
    readings: tuple[Reading, ...]

    def project(self, reading: Reading, ref: Reference) -> tuple[Fact, str]: ...

    def checkpoints(self) -> tuple[Position, ...]: ...

    def check_points(self, points: tuple[Position, ...]) -> None: ...

    def check_history(self, journal: Journal) -> None: ...

    def check_opening(
        self, request: Request, state: State, journal: Journal,
        pins: Mapping[Publication, Assignment],
    ) -> None: ...

    def check_calculation(
        self, execution: Execution, sources: Mapping[str, Source], calculation: Calculation,
        *, journal: Journal,
    ) -> None: ...

    def preview(self, report: Report, journal: Journal) -> Report: ...

    async def verify(
        self, report: Report, *, journal: Journal, book: Book, replay: bool = False,
        pins: Mapping[Publication, Assignment] | None = None,
    ) -> Report: ...


def _publication(pin: Assignment, *, cancelled: bool = False) -> Publication:
    route = pin.route
    if not pin.producer_version and not cancelled:
        raise ValueError("unbound producer")
    # A domain without the full identity must reject this rather than drop fields.
    return Publication.model_validate({
        "publisher": route.publisher, "session": route.session, "book_id": route.book_id,
        "publication_id": pin.publication_id, "job_id": route.job_id,
        "schema_version": pin.schema_version, "file_id": route.source_sha256,
        "expires_at": route.expires_at, "producer_version": pin.producer_version,
    })


def _catalogue(gate: PositionVerifier) -> Book:
    pin = gate.reader.assignment
    rows: list[Row] = []
    filters = set()
    # Row evidence says nothing about rows outside the supplied selection.
    gaps = ["row selection only"]
    for reading in gate.readings:
        query = reading.selection
        if reading.assignment != pin or not isinstance(query, RowQuery):
            raise ValueError("expected pinned row selections")
        if query.row_key in filters:
            raise ValueError("use one traversal per row, then filter the periods")
        filters.add(query.row_key)
        issues = list(reading.coverage.exclusions)
        if query.period_id is not None:
            issues.append("period selection only")
        grouped: dict[str, list[Fact]] = {}
        labels: dict[str, str] = {}
        for point in reading.positions:
            try:
                ref = reading.reference(point.position_id)
                fact, label = gate.project(reading, ref)
            except ValueError:
                # Keep the actual reading for raw citation, never assume a multiplier.
                issues.append(f"unavailable position {point.sheet}!{point.cell}")
                continue
            pos = fact.source
            if ((pos.sheet, pos.cell, pos.row_key) != (point.sheet, point.cell, query.row_key)
                    or pos.model_dump().get("reference") != ref.model_dump()):
                raise ValueError("mismatched projected position")
            if labels.setdefault(pos.sheet, label) != label:
                raise ValueError("inconsistent source labels")
            grouped.setdefault(pos.sheet, []).append(fact)
        if not grouped:
            issues.append(f"no confirmed facts for {query.row_key}")
        gaps.extend(issues)
        for sheet, facts in grouped.items():
            rows.append(Row(
                row_key=query.row_key, sheet=sheet, label=labels[sheet],
                facts=tuple(facts), gaps=tuple(issues),
            ))
    if not rows:
        raise ValueError("no usable analytical positions")
    return Book(publication=_publication(pin), rows=tuple(rows), gaps=tuple(gaps))


@dataclass(frozen=True)
class PinnedBook:
    gate: PositionVerifier
    book: Book

    @property
    def facts(self) -> tuple[Fact, ...]:
        return tuple(fact for row in self.book.rows for fact in row.facts)

    @classmethod
    async def load(
        cls, reader: PinnedPositions, rows: Mapping[RowQuery, frozenset[tuple[str, int]]], *,
        make_gate: Callable[[PinnedPositions, tuple[Reading, ...]], PositionVerifier],
    ) -> Self:
        """Materialize an allowlisted slice after HEAD was durably pinned by the registry."""
        readings = []
        for query, slots in tuple(rows.items()):
            readings.append(await reader.read(
                query, expected_slots=slots,
            ))
        gate = make_gate(reader, tuple(readings))
        if gate.reader is not reader or gate.readings != tuple(readings):
            raise ValueError("verification inputs changed")
        book = _catalogue(gate)
        await reader.authorize()
        return cls(gate, book)


@dataclass(frozen=True)
class Recovery:
    """Explicit refreshes that displaced an edition before any scenario preview."""

    reader: PinnedPositions
    cursor: Assignment
    receipts: tuple[tuple[Assignment, str], ...]

    async def recheck(self) -> None:
        if await self.reader.superseded(self.cursor) != self.receipts:
            raise PermissionError("changed refresh confirmations")

    def cancellations(self, state: State) -> Iterator[tuple[Request, Assignment]]:
        # These are server receipts. Never invent a user question, a preview or a producer.
        for revision, (pin, key) in enumerate(self.receipts, state.revision):
            yield Request(
                key=f"superseded:{key}", expected_revision=revision, parent=state.active,
                question="", action=Open(
                    publication=_publication(pin, cancelled=True), branch=pin.route.branch,
                ),
            ), pin


class PositionBooks:
    """One dialogue. Supply every retained publication explicitly on restart."""

    def __init__(self, *items: PinnedBook) -> None:
        self._items: dict[Publication, PinnedBook] = {}
        for item in items:
            ref = item.book.publication
            if ref is None or ref in self._items or item.book != _catalogue(item.gate):
                raise ValueError("unbound or ambiguous publication")
            self._items[ref] = item

    def require(
        self, ref: Publication, *, book: Book | None = None, branch: str | None = None,
    ) -> PinnedBook:
        item = self._items.get(ref)
        if (item is None or book is not None and book != item.book
                or branch is not None and branch != item.gate.reader.assignment.route.branch):
            raise PermissionError("unavailable pinned catalogue")
        return item

    def _pins(self) -> dict[Publication, Assignment]:
        return {ref: item.gate.reader.assignment for ref, item in self._items.items()}

    async def recovery(self, journal: Journal) -> Recovery | None:
        """A known pending preview always needs its own explicit decision."""
        if journal.pending:
            return None
        last = next((t for t in reversed(journal.turns)
                     if isinstance(t.request.action, Open)), None)
        if not last:
            return None
        cursor = last.opening_pin or self._pins().get(last.request.action.publication)
        if cursor is None:
            return None  # No inferred revision for an older receipt.
        targets = [
            item.gate.reader for item in self._items.values()
            if not item.gate.reader.historical and item.gate.reader.assignment.route == cursor.route
            and item.gate.reader.assignment.revision > cursor.revision + 1
        ]
        if not targets:
            return None
        # Revision order only selects the candidate. Its live head, original parent
        # and every intervening receipt must be established by the registry.
        reader = max(targets, key=lambda r: r.assignment.revision)
        return Recovery(reader, cursor, await reader.superseded(cursor))

    def check_recovery(self, recovery: Recovery, journal: Journal) -> None:
        """Apply the normal provenance gate to the entire proposed sequence."""
        state = journal.restore()
        pin = recovery.reader.assignment
        probe = Request(
            key="check-recovery", expected_revision=state.revision, parent=state.active,
            question="", action=Open(publication=_publication(pin), branch=pin.route.branch),
        )
        self.opening(probe, state, journal, pin)

    def opening(
        self, request: Request, state: State, journal: Journal,
        saved: Assignment | None = None,
    ) -> PinnedBook:
        """Use the same provenance check for reservation, commit, recovery and replay."""
        action = request.action
        if not isinstance(action, Open):
            raise ValueError("expected publication")
        item = self.require(action.publication)
        if saved is not None and saved != item.gate.reader.assignment:
            raise PermissionError("publication assignment changed")
        try:
            item.gate.check_opening(request, state, journal, self._pins())
        except ValueError as exc:
            raise PermissionError("unavailable pinned catalogue") from exc
        return item

    async def allowed(self, scope: Scope, ref: Publication) -> bool:
        item = self.require(ref)
        reader = item.gate.reader
        route = reader.assignment.route
        if (scope.client, scope.user_id, scope.thread, scope.job_id) != (
            route.client, route.user_id, route.thread, route.job_id,
        ) or _publication(reader.assignment) != ref:
            return False
        await reader.authorize()
        return True

    async def read(
        self, scope: Scope, ref: Publication,
    ) -> tuple[Publication, tuple[Fact, ...]]:
        if not await self.allowed(scope, ref):
            raise PermissionError("publication unavailable")
        return ref, self.require(ref).facts

    async def verify(self, report: Report, journal: Journal, *, replay: bool) -> Report:
        item = self.require(report.plan.origin.publication)
        checked = await item.gate.verify(
            report, journal=journal, book=item.book, replay=replay, pins=self._pins(),
        )
        if getattr(checked, "position_proof", None) is None:
            raise ValueError("missing position proof")
        expected = report if replay else item.gate.preview(report, journal)
        if (checked.model_dump(exclude={"position_proof"})
                != expected.model_dump(exclude={"position_proof"})
                or replay and checked != report):
            raise ValueError("missing or altered position proof")
        return checked
