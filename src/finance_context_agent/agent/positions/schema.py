"""Immutable positions-1 records. Preserve decimal lexemes, evidence and alternatives."""

from __future__ import annotations

import json
import re
from datetime import date
from typing import Annotated, Literal, Self

from pydantic import AfterValidator, Field, StrictBool, model_validator

from finance_context_agent.agent.domain import Name, Record

Id = Annotated[str, Field(pattern=r"^[A-Za-z0-9_-]{1,128}$")]
Digest = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]
Index = Annotated[int, Field(strict=True, ge=0)]
Limit = Annotated[int, Field(strict=True, ge=1, le=48)]


def _unique(items: tuple[str, ...]) -> tuple[str, ...]:
    if len(set(items)) != len(items):
        raise ValueError("duplicate reference")
    return items


Refs = Annotated[tuple[Id, ...], AfterValidator(_unique)]


def _decimal(value: str) -> str:
    match = re.fullmatch(r"-?(?:0|[1-9][0-9]*)(?:\.[0-9]+)?(?:[Ee]([+-]?[0-9]+))?", value)
    if not match or len(value) > 128 or abs(int(match[1] or 0)) > 1000:
        raise ValueError("outside decimal profile")
    return value


Amount = Annotated[str, AfterValidator(_decimal)]


def coordinates(cell: str) -> tuple[int, int]:
    parts = re.fullmatch(r"([A-Z]{1,3})([1-9][0-9]{0,6})", cell)
    if not parts:
        raise ValueError("expected canonical A1 address")
    col = 0
    for letter in parts[1]:
        col = col * 26 + ord(letter) - 64
    row = int(parts[2])
    if row > 1048576 or col > 16384:
        raise ValueError("address outside worksheet")
    return row, col


class RowQuery(Record):
    row_key: Name
    period_id: Name | None


class PositionQuery(Record):
    position_id: Id


type Query = RowQuery | PositionQuery


class Publication(Record):
    publication_id: Name
    job_id: Digest
    source_sha256: Digest
    producer_version: Name


class Coverage(Record):
    scope: Literal["row", "position"]
    state: Literal["complete", "partial", "unknown"]
    exclusions: Annotated[tuple[Name, ...], AfterValidator(_unique)]

    @model_validator(mode="after")
    def reasons(self) -> Self:
        if (self.state == "complete") == bool(self.exclusions):
            raise ValueError("inconsistent coverage exclusions")
        return self


class Page(Record):
    offset: Index
    limit: Limit
    total: Index
    next_offset: Index | None
    members_sha256: Digest


class Hidden(Record):
    sheet: StrictBool
    row: StrictBool
    column: StrictBool


class Source(Record):
    origin: Literal["literal", "formula", "none", "unread"]
    type: Literal["number", "text", "date", "boolean", "error", "dash", "blank", "unknown"]
    raw: str | None
    formula: Name | None
    cache: Literal["cached", "missing", "empty", "error", "not_applicable", "unread"]
    reason: Name | None

    @model_validator(mode="after")
    def consistent(self) -> Self:
        if (self.origin == "formula") != (self.formula is not None):
            raise ValueError("formula origin mismatch")
        match self.origin, self.cache:
            case "literal" | "formula", "cached":
                ok = self.raw is not None and self.type not in {"blank", "error"}
                if self.type == "number" and ok:
                    _decimal(self.raw)
                if self.type == "unknown":
                    ok = ok and bool(self.reason)
                if self.origin == "formula" and self.raw == "":
                    ok = False
            case ("formula", "missing") | ("unread", "unread"):
                ok = self.type == "unknown" and self.raw is None and bool(self.reason)
            case "formula", "empty":
                ok = self.type == "text" and self.raw == ""
            case "none", "empty":
                ok = self.type == "blank" and self.raw is None
            case "literal" | "formula", "error":
                ok = self.type == "error" and bool(self.raw)
            case "literal", "not_applicable":
                ok = self.type in {"text", "dash"} and bool(self.raw) and bool(self.reason)
            case _:
                ok = False
        if not ok:
            raise ValueError("inconsistent source value or cache")
        return self


class Evidence(Record):
    id: Id
    kind: Literal["cell", "label", "period", "unit", "format", "formula", "rule", "context"]
    sheet: Name
    cell: Name
    range: Name | None
    text: str | None
    rule: Name


class Decision[T](Record):
    state: Literal["confirmed", "unknown", "conflict", "not_applicable"]
    value: T | None
    refs: Refs
    reason: Name | None

    @model_validator(mode="after")
    def consistent(self) -> Self:
        if self.state == "confirmed":
            if self.value is None or not self.refs:
                raise ValueError("unsubstantiated confirmation")
        elif self.value is not None or not self.reason:
            raise ValueError("unexplained or assigned uncertainty")
        if self.state == "conflict" and len(self.refs) < 2:
            raise ValueError("insufficient evidence for conflict")
        return self


class TimeSpan(Record):
    kind: Literal["instant", "interval"]
    start: Name
    end: Name
    frequency: Name
    calendar: Name
    days: Index

    @model_validator(mode="after")
    def duration(self) -> Self:
        start, end = date.fromisoformat(self.start), date.fromisoformat(self.end)
        if (self.start, self.end) != (start.isoformat(), end.isoformat()):
            raise ValueError("expected ISO calendar dates")
        if self.days != (end - start).days or (self.kind == "instant") != (self.days == 0):
            raise ValueError("inconsistent period duration")
        return self


class Unit(Record):
    family: Literal["currency", "physical", "one", "count"]
    code: Name


type Kind = Literal["money", "quantity", "price", "fx", "fraction", "ratio", "count", "other"]


class Measure(Record):
    kind: Decision[Kind]
    numerator: Decision[Unit]
    denominator: Decision[Unit]
    storage_multiplier: Decision[Amount]
    display_divisor: Decision[Amount]
    base: Decision[Amount]


class Binding(Record):
    binding_id: Id
    owner_id: Decision[Name]
    series_id: Decision[Name]
    row_key: Decision[Name]
    axis_id: Decision[Name]
    slot: Decision[Index]
    period_id: Decision[Name]
    time: Decision[TimeSpan]
    role: Decision[Literal["actual", "plan", "forecast", "other"]]
    scenario: Decision[Name]
    perimeter: Decision[Name]
    basis: Decision[Literal["stock", "flow", "average", "rate", "other"]]
    concept: Decision[Name]
    header_refs: Refs
    measure: Measure


class Position(Record):
    position_id: Id
    sheet: Name
    cell: Name
    hidden: Hidden
    source: Source
    evidence: Annotated[tuple[Evidence, ...], Field(min_length=1)]
    primary: Decision[Id]
    bindings: tuple[Binding, ...]
    matched: Refs

    def identity(self) -> str:
        """Only the set of matching alternatives is selector-dependent."""
        return self.model_dump_json(exclude={"matched"})

    def selected(self) -> Binding:
        if self.primary.value not in self.matched:
            raise ValueError("no confirmed primary in this selection")
        return next(b for b in self.bindings if b.binding_id == self.primary.value)


class Response(Record):
    schema_version: Literal["positions-1"]
    publication: Publication
    selection: Query
    coverage: Coverage
    page: Page
    positions: Annotated[tuple[Position, ...], Field(max_length=48)]


def _object(pairs: list[tuple[str, object]]) -> dict:
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("duplicate JSON key")
    return obj


def parse[T: Record](model: type[T], body: bytes) -> T:
    try:
        return model.model_validate(json.loads(body.decode("utf-8"), object_pairs_hook=_object))
    except (ValueError, RecursionError) as exc:
        raise ValueError(f"invalid {model.__name__} structure") from exc
