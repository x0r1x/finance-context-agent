"""A checked, complete traversal of one filter. Index coverage may still be partial."""

from __future__ import annotations

import hashlib
import re
from collections.abc import Mapping
from decimal import Decimal, localcontext
from functools import cached_property
from types import MappingProxyType
from typing import Literal, Self

from pydantic import model_validator

from finance_context_agent.agent.domain import Name, Record

from .schema import (
    Binding,
    Coverage,
    Decision,
    Digest,
    Id,
    Index,
    Position,
    PositionQuery,
    Publication,
    Query,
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


class Assignment(Record):
    route: Route
    publication_id: Name
    revision: Index

    @property
    def key(self) -> PublicationKey:
        route = self.route
        return route.publisher, route.session, route.book_id, route.job_id, self.publication_id


class Reference(Record):
    publication: PublicationKey
    position_id: Id
    binding_id: Id | None  # None is a physical cell only.


def _check_evidence(point: Position) -> None:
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
            if tag.value is not None and not any(
                key in binding.header_refs and evidence[key].kind == kind
                and evidence[key].text is not None for key in tag.refs
            ):
                raise ValueError("missing header evidence")


def _check_matches(point: Position, query: Query) -> None:
    if isinstance(query, PositionQuery):
        if point.position_id != query.position_id:
            raise ValueError("unexpected position")
        matched = {b.binding_id for b in point.bindings}
    else:
        matched = {
            b.binding_id for b in point.bindings
            if b.row_key.value == query.row_key
            and (query.period_id is None or b.period_id.value == query.period_id)
        }
        if not matched:
            raise ValueError("outside row selection")
    if matched != set(point.matched):
        raise ValueError("wrong matching bindings")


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
        if (pub.publication_id, pub.job_id, pub.source_sha256) != (
            self.assignment.publication_id, route.job_id, route.source_sha256,
        ):
            raise ValueError("wrong publication")
        scope = "position" if isinstance(self.selection, PositionQuery) else "row"
        if self.coverage.scope != scope:
            raise ValueError("wrong coverage scope")
        order = {name: i for i, name in enumerate(route.sheet_order)}
        if not order and self.positions:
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
            _check_evidence(point)
            _check_matches(point, self.selection)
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
        return Reference(
            publication=self.assignment.key,
            position_id=position_id,
            binding_id=None if physical else point.selected().binding_id,
        )

    def resolve(self, ref: Reference) -> Position:
        if ref != self.reference(ref.position_id, physical=ref.binding_id is None):
            raise ValueError("wrong publication or binding")
        return self.point(ref.position_id)

    def display_divisor(self, ref: Reference) -> Decimal:
        point = self.resolve(ref)
        value = point.selected().measure.display_divisor.value
        if ref.binding_id is None or value is None or Decimal(value) <= 0:
            raise ValueError("unproved display divisor")
        return Decimal(value)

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
        if not any(
            e.kind == "cell" and e.id in measure.base.refs
            and (e.sheet, e.cell) == (point.sheet, point.cell)
            for e in point.evidence
        ):
            raise ValueError("no source cell for the base")
        multiplier = measure.storage_multiplier.value
        if multiplier is None or Decimal(multiplier) <= 0 or measure.base.value is None:
            raise ValueError("unproved base or multiplier")
        base = Decimal(measure.base.value)
        with localcontext() as ctx:
            ctx.prec = 256  # two profile operands of at most 128 digits each
            if Decimal(point.source.raw) * Decimal(multiplier) != base:
                raise ValueError("incorrect base")
        return base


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
