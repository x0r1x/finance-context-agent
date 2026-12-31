"""Internal bridge between pinned FCB traversals, the catalogue and the journal."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Protocol, Self

from finance_context_agent.agent.domain import Calculation, Fact, Publication
from finance_context_agent.agent.positions.reading import Assignment, Reading, Reference
from finance_context_agent.agent.positions.schema import Position, RowQuery
from finance_context_agent.agent.positions.transport import PinnedPositions
from finance_context_agent.agent.tools.book import Book, MissingPoint, Row

if TYPE_CHECKING:
    from finance_context_agent.agent.memory.checkpoint import Scope
    from finance_context_agent.agent.memory.history import Journal
    from finance_context_agent.agent.verify.claims import Execution, Report, Source


class PositionVerifier(Protocol):
    """The server binds the measure dictionary and operation policy, never the model."""

    reader: PinnedPositions
    readings: tuple[Reading, ...]

    def project(self, reading: Reading, ref: Reference) -> tuple[Fact, str]: ...

    def checkpoints(self) -> tuple[Position, ...]: ...

    def check_points(self, points: tuple[Position, ...]) -> None: ...

    def check_history(self, journal: Journal) -> None: ...

    def check_calculation(
        self, execution: Execution, sources: Mapping[str, Source], calculation: Calculation,
        *, journal: Journal,
    ) -> None: ...

    def preview(self, report: Report, journal: Journal) -> Report: ...

    async def verify(
        self, report: Report, *, journal: Journal, book: Book, replay: bool = False,
    ) -> Report: ...


def _publication(pin: Assignment) -> Publication:
    route = pin.route
    if not pin.producer_version:
        raise ValueError("unbound producer")
    # A domain without the full identity must reject this rather than drop fields.
    return Publication.model_validate({
        "publisher": route.publisher, "session": route.session, "book_id": route.book_id,
        "publication_id": pin.publication_id, "job_id": route.job_id,
        "schema_version": pin.schema_version, "file_id": route.source_sha256,
        "expires_at": route.expires_at, "producer_version": pin.producer_version,
    })


def _excluded(point: Position, row_key: str) -> MissingPoint:
    reason = "позиция не подтверждена"
    period = None
    try:
        binding = point.selected()
    except ValueError:
        pass
    else:
        period = binding.period_id.value
        measure = binding.measure
        if point.source.type == "blank":
            reason = "пустая ячейка"
        elif point.source.cache != "cached":
            reason = "числовое значение недоступно"
        elif measure.numerator.value is None:
            reason = "единица измерения не подтверждена"
        elif measure.storage_multiplier.value is None:
            reason = "масштаб хранения не подтверждён"
        elif measure.base.value is None:
            reason = "значение в базовых единицах не подтверждено"
    return MissingPoint(
        row_key=row_key, sheet=point.sheet, cell=point.cell, period=period, reason=reason,
    )


def _catalogue(gate: PositionVerifier) -> Book:
    pin = gate.reader.assignment
    rows: list[Row] = []
    filters = set()
    # Row evidence says nothing about rows outside the supplied selection.
    gaps = ["row selection only"]
    missing = []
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
                gap = _excluded(point, query.row_key)
                missing.append(gap)
                issues.append(f"unavailable position {point.sheet}!{point.cell}: {gap.reason}")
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
    return Book(
        publication=_publication(pin), rows=tuple(rows), gaps=tuple(gaps), missing=tuple(missing),
    )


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

    def opening(
        self, ref: Publication, branch: str, parent: Publication | None,
    ) -> PinnedBook:
        """A confirmed successor may open a new scenario on the same registry route."""
        item = self.require(ref)
        pin = item.gate.reader.assignment
        if pin.route.branch == branch:
            return item
        if parent is not None and ref != parent:
            previous = self.require(parent).gate.reader.assignment
            if (pin.route == previous.route
                    and pin.endpoint_sha256 == previous.endpoint_sha256
                    and pin.revision == previous.revision + 1):
                return item
        raise PermissionError("unavailable pinned catalogue")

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
        checked = await item.gate.verify(report, journal=journal, book=item.book, replay=replay)
        if getattr(checked, "position_proof", None) is None:
            raise ValueError("missing position proof")
        expected = report if replay else item.gate.preview(report, journal)
        if (checked.model_dump(exclude={"position_proof"})
                != expected.model_dump(exclude={"position_proof"})
                or replay and checked != report):
            raise ValueError("missing or altered position proof")
        return checked
