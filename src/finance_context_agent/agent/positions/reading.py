"""A checked, complete traversal of one filter. Index coverage may still be partial."""

from __future__ import annotations

import hashlib
import re
from collections.abc import Mapping
from decimal import MAX_EMAX, MIN_EMIN, Context, Decimal, Inexact, InvalidOperation, Overflow
from functools import cached_property
from types import MappingProxyType
from typing import Literal, Self

from pydantic import StrictBool, model_validator

from finance_context_agent.agent.domain import Name, Record

from .schema import (
    Binding,
    Coverage,
    Decision,
    Digest,
    Evidence,
    Id,
    Index,
    Position,
    PositionQuery,
    Publication,
    Query,
    RowQuery,
    Unit,
    coordinates,
)

type Dictionaries = Mapping[str, frozenset[tuple[str, str]]]
type PublicationKey = tuple[Name, Name, Name, Digest, Name]


class Route(Record):
    """Trusted registry entry, with the earliest exclusive UTC deadline in seconds."""

    client: Name
    user_id: Name
    thread: Name
    branch: Name
    publisher: Name
    session: Name
    book_id: Name
    job_id: Digest
    source_sha256: Digest
    expires_at: Index
    sheet_order: tuple[Name, ...] = ()
    # Legacy routes supplied either the complete order or no catalogue at all.
    sheets_complete: StrictBool | None = None

    @property
    def complete_catalogue(self) -> bool:
        return bool(self.sheet_order) if self.sheets_complete is None else self.sheets_complete

    def check_sheet(self, sheet: str, local: str) -> None:
        if sheet not in self.sheet_order:
            if self.complete_catalogue:
                raise ValueError("sheet absent from complete catalogue")
            if sheet != local:
                raise ValueError("external sheet not established")


class Assignment(Record):
    route: Route
    endpoint_sha256: Digest
    publication_id: Name
    revision: Index
    schema_version: Literal["positions-1"]
    producer_version: Name | None  # Unbound only between HEAD and the first verified traversal.

    @property
    def key(self) -> PublicationKey:
        route = self.route
        return route.publisher, route.session, route.book_id, route.job_id, self.publication_id


class Reference(Record):
    publication: PublicationKey
    position_id: Id
    binding_id: Id | None  # None is a physical cell only.


def _check_support(item: Evidence, route: Route, local: str) -> None:
    route.check_sheet(item.sheet, local)
    if item.kind in {"label", "period"} and not (item.text or "").strip():
        raise ValueError("empty header evidence")


def _check_evidence(point: Position, route: Route) -> None:
    evidence = {e.id: e for e in point.evidence}
    if len(evidence) != len(point.evidence):
        raise ValueError("duplicate evidence")
    for item in point.evidence:
        row, col = coordinates(item.cell)
        if item.range is not None:
            first, _, last = item.range.partition(":")
            end_row, end_col = coordinates(last)
            if first != item.cell or row > end_row or col > end_col:
                raise ValueError("invalid evidence anchor")

    def check(decision: Decision) -> None:
        if not evidence.keys() >= set(decision.refs):
            raise ValueError("dangling evidence")
        if decision.state == "conflict":
            witnesses = {evidence[key].model_dump_json(exclude={"id"}) for key in decision.refs}
            if len(witnesses) < 2:
                raise ValueError("duplicate conflict witnesses")

    check(point.primary)
    bindings = {b.binding_id: b for b in point.bindings}
    if len(bindings) != len(point.bindings):
        raise ValueError("duplicate binding")
    if point.primary.value is not None:
        primary = bindings.get(point.primary.value)
        if primary is None or primary.owner_id.value is None:
            raise ValueError("unresolved primary owner")
    for binding in point.bindings:
        if not evidence.keys() >= set(binding.header_refs):
            raise ValueError("dangling header")
        for record in (binding, binding.measure):
            for _, field in record:
                if isinstance(field, Decision):
                    check(field)
        for tag, kind in ((binding.row_key, "label"), (binding.period_id, "period")):
            if tag.state != "confirmed":
                continue
            headers = [
                evidence[key] for key in tag.refs
                if key in binding.header_refs and evidence[key].kind == kind
            ]
            if not headers:
                raise ValueError("missing header evidence")
            for header in headers:
                _check_support(header, route, point.sheet)


def matches(query: RowQuery, row: Decision[str], period: Decision[str]) -> bool | None:
    """None is a possible match. A known mismatch in either key rules it out."""
    if row.state == "not_applicable" or row.value not in (None, query.row_key):
        return False
    if query.period_id is not None:
        if period.state == "not_applicable" or period.value not in (None, query.period_id):
            return False
        if period.value is None:
            return None
    return True if row.value is not None else None


def _check_matches(point: Position, query: Query, complete: bool) -> None:
    if isinstance(query, PositionQuery):
        if point.position_id != query.position_id:
            raise ValueError("unexpected position")
        matched = {b.binding_id for b in point.bindings}
    else:
        matched = set()
        for b in point.bindings:
            match = matches(query, b.row_key, b.period_id)
            if match is None and complete:
                raise ValueError("uncertain binding in complete selection")
            if match:
                matched.add(b.binding_id)
        if not matched:
            raise ValueError("outside row selection")
    if matched != set(point.matched):
        raise ValueError("wrong matching bindings")


def _check_fact(point: Position, binding: Binding, route: Route) -> None:
    """A physical reference remains available when the chosen interpretation is contradicted."""
    evidence = {e.id: e for e in point.evidence}
    refs = set(point.primary.refs)
    for _, field in binding:
        if isinstance(field, Decision) and field.state == "confirmed":
            refs.update(field.refs)
    for key in refs:
        _check_support(evidence[key], route, point.sheet)

    # A literal has one raw lexeme. A formula or a formatted display may have different text.
    if point.source.origin == "literal":
        for key in binding.measure.base.refs:
            item = evidence[key]
            if item.kind != "cell":
                continue
            if (item.sheet, item.cell) != (point.sheet, point.cell):
                raise ValueError("wrong source cell for the base")
            if item.text is not None and item.text != point.source.raw:
                raise ValueError("source evidence contradicts raw value")


class Reading(Record):
    schema_version: Literal["positions-1"]
    assignment: Assignment
    publication: Publication
    selection: Query
    coverage: Coverage
    members_sha256: Digest
    positions: tuple[Position, ...]

    @model_validator(mode="after")
    def consistent(self) -> Self:
        route = self.assignment.route
        pub = self.publication
        if (pub.publication_id, pub.job_id, pub.source_sha256, pub.producer_version) != (
            self.assignment.publication_id, route.job_id, route.source_sha256,
            self.assignment.producer_version,
        ):
            raise ValueError("wrong publication")
        scope = "position" if isinstance(self.selection, PositionQuery) else "row"
        if self.coverage.scope != scope:
            raise ValueError("wrong coverage scope")
        order = {name: i for i, name in enumerate(route.sheet_order)}
        if len(order) != len(route.sheet_order):
            raise ValueError("duplicate sheet in catalogue")
        if not route.complete_catalogue and len({p.sheet for p in self.positions}) == 1:
            order[self.positions[0].sheet] = 0
        seen = set()
        previous = None
        digest = hashlib.sha256()
        for point in self.positions:
            if point.sheet not in order:
                raise ValueError("unknown sheet order")
            address = (order[point.sheet], *coordinates(point.cell))
            if (previous is not None and address <= previous) or point.position_id in seen:
                raise ValueError("duplicate or unordered position")
            previous = address
            seen.add(point.position_id)
            _check_evidence(point, route)
            _check_matches(point, self.selection, self.coverage.state == "complete")
            if point.source.origin == "unread" and self.coverage.state == "complete":
                raise ValueError("unread slot in complete selection")
            member = f"{point.position_id}:{','.join(sorted(point.matched))}\n"
            digest.update(member.encode("ascii"))
        if digest.hexdigest() != self.members_sha256:
            raise ValueError("selection digest mismatch")
        return self

    def check_slots(self, expected: frozenset[tuple[str, int]]) -> None:
        """Additional slots known from an independently pinned axis, never inferred from gaps."""
        actual = {
            (b.axis_id.value, b.slot.value)
            for p in self.positions for b in p.bindings if b.binding_id in p.matched
        }
        if self.coverage.state == "complete" and not expected <= actual:
            raise ValueError("missing expected slot")

    @cached_property
    def _by_id(self) -> Mapping[str, Position]:
        return MappingProxyType({p.position_id: p for p in self.positions})

    def point(self, position_id: str) -> Position:
        try:
            return self._by_id[position_id]
        except KeyError:
            raise ValueError("position unavailable") from None

    def reference(self, position_id: str, *, physical: bool = False) -> Reference:
        point = self.point(position_id)
        binding = None if physical else point.selected()
        if binding is not None:
            _check_fact(point, binding, self.assignment.route)
        return Reference(
            publication=self.assignment.key,
            position_id=position_id,
            binding_id=binding.binding_id if binding is not None else None,
        )

    def resolve(self, ref: Reference) -> Position:
        if ref != self.reference(ref.position_id, physical=ref.binding_id is None):
            raise ValueError("wrong publication or binding")
        return self.point(ref.position_id)

    def display_divisor(self, ref: Reference) -> Decimal:
        point = self.resolve(ref)
        divisor = point.selected().measure.display_divisor
        if (
            ref.binding_id is None or divisor.value is None or Decimal(divisor.value) <= 0
            or any(not _format_covers(e, point) for e in point.evidence if e.id in divisor.refs)
        ):
            raise ValueError("unproved display divisor")
        return Decimal(divisor.value)

    def base(self, ref: Reference, dictionaries: Dictionaries) -> Decimal:
        """Validate a single local numeric input. No inference of financial compatibility."""
        point = self.resolve(ref)
        if ref.binding_id is None or point.source.type != "number":
            raise ValueError("not a numeric fact")
        if point.source.origin == "formula":
            raise ValueError("formula value path not checked")
        binding = point.selected()
        dictionary = dictionaries.get(self.publication.producer_version)
        if dictionary is None:
            raise ValueError("unsupported producer dictionary")
        _check_units(binding, dictionary)
        measure = binding.measure
        _check_measure_evidence(point, binding, self.assignment.route)
        multiplier = measure.storage_multiplier.value
        if multiplier is None or Decimal(multiplier) <= 0 or measure.base.value is None:
            raise ValueError("unproved base or multiplier")
        base = Decimal(measure.base.value)
        # Two profile operands of at most 128 digits. Never inherit caller exponent limits.
        ctx = Context(
            prec=256, Emin=MIN_EMIN, Emax=MAX_EMAX, traps=[InvalidOperation, Inexact, Overflow],
        )
        if ctx.multiply(Decimal(point.source.raw), Decimal(multiplier)) != base:
            raise ValueError("incorrect base")
        return base


def _format_covers(item: Evidence, point: Position) -> bool:
    if item.kind != "format" or item.sheet != point.sheet:
        return False
    if item.text is not None and not item.text.strip():
        return False
    if not item.range:
        return item.cell == point.cell
    start_row, start_col = coordinates(item.cell)
    end_row, end_col = coordinates(item.range.partition(":")[2])
    row, col = coordinates(point.cell)
    return start_row <= row <= end_row and start_col <= col <= end_col


def _check_measure_evidence(point: Position, binding: Binding, route: Route) -> None:
    """Check the known literal profile without interpreting unit text or guessing a scale."""
    evidence = {e.id: e for e in point.evidence}
    measure = binding.measure
    has_unit = False
    for field in (measure.kind, measure.numerator, measure.denominator, measure.storage_multiplier):
        for key in field.refs:
            item = evidence[key]
            route.check_sheet(item.sheet, point.sheet)
            if item.kind == "unit" and (item.text or "").strip():
                has_unit = True
            elif item.kind != "rule":
                raise ValueError("invalid measure evidence")
    if not has_unit:
        raise ValueError("no explicit unit evidence")
    has_cell = False
    for key in measure.base.refs:
        item = evidence[key]
        route.check_sheet(item.sheet, point.sheet)
        if item.kind == "cell":
            has_cell = True
    if not has_cell:
        raise ValueError("no source cell for the base")


def _check_units(binding: Binding, dictionary: frozenset[tuple[str, str]]) -> None:
    def supported(unit: Unit) -> bool:
        if unit.family == "currency" and not re.fullmatch("[A-Z]{3}", unit.code):
            return False
        if unit.family == "one" and unit.code != "1":
            return False
        return (unit.family, unit.code) in dictionary

    measure = binding.measure
    kind, num, den = measure.kind.value, measure.numerator.value, measure.denominator.value
    if num is None or not supported(num) or (den is not None and not supported(den)):
        raise ValueError("unknown unit code or family")
    simple = {"money": "currency", "quantity": "physical", "count": "count", "fraction": "one"}
    if kind in simple:
        valid = (
            num.family == simple[kind] and measure.denominator.state == "not_applicable"
            and bool(measure.denominator.refs)
        )
    elif kind == "price":
        valid = num.family == "currency" and den is not None and den.family in {"physical", "count"}
    elif kind == "fx":
        valid = (
            num.family == "currency" and den is not None and den.family == "currency" and den != num
        )
    else:
        valid = kind == "ratio" and den is not None
    if not valid:
        raise ValueError("incompatible measure and units")
