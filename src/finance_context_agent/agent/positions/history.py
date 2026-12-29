"""Persisted source links and display order for one answer, independent of scenario arithmetic."""

from __future__ import annotations

from typing import Literal, Self

from pydantic import model_validator

from finance_context_agent.agent.domain import Name, Record

from .reading import Reading, Reference
from .schema import Amount, Index, Position, PositionQuery, Unit, parse
from .transport import PinnedPositions, PublicationUnavailable


class ClarificationRequired(ValueError):
    """The caller needs an explicit set, criterion or display."""


class Predicate(Record):
    operator: Literal["lt", "le", "eq", "ge", "gt"]
    threshold: Amount
    unit: Unit
    denominator: Unit | None
    space: Literal["base", "raw"]
    policy_version: Name


class Selection(Record):
    request_id: Name
    question: Name
    version: Index
    scenario_id: Name
    mode: Literal["explicit", "predicate"]
    predicate: Predicate | None
    # Full traversal including hidden and unselected positions. The verifier owns evaluation.
    scope: Reading
    ordered: tuple[Reference, ...]

    @model_validator(mode="after")
    def consistent(self) -> Self:
        if (self.mode == "predicate") != (self.predicate is not None):
            raise ValueError("missing or invented predicate")
        if len(self.ordered) != len(set(self.ordered)):
            raise ValueError("duplicate selection")
        for ref in self.ordered:
            self.scope.resolve(ref)
        return self

    def for_reselection(self) -> tuple[Predicate, Reading]:
        """Return the original condition and full source scope, never just the prior winners."""
        if self.predicate is None:
            raise ClarificationRequired("please supply the selection condition")
        return self.predicate, self.scope


class Display(Record):
    """Rows and columns are stable keys, independent of repeated period labels."""

    response_id: Name
    scenario_id: Name
    selection: Selection
    hidden: tuple[Reference, ...]
    rows: tuple[Name, ...]
    columns: tuple[Name, ...]
    # Actual row-major order at delivery, not a sort of the selection or workbook.
    shown: tuple[Reference, ...]

    @model_validator(mode="after")
    def consistent(self) -> Self:
        size = len(self.rows) * len(self.columns)
        if not size or size != len(self.shown):
            raise ValueError("incomplete display")
        for seq in self.rows, self.columns, self.hidden, self.shown:
            if len(set(seq)) != len(seq):
                raise ValueError("duplicate display key")
        if set(self.shown) & set(self.hidden):
            raise ValueError("hidden item shown")
        if not set(self.shown + self.hidden) <= set(self.selection.ordered):
            raise ValueError("display outside selection")
        return self

    def at(self, ordinal: int, *, row: str | None = None) -> Reference:
        if row is None and len(self.rows) == 1:
            row = self.rows[0]
        valid = type(ordinal) is int and 1 <= ordinal <= len(self.columns)
        if row not in self.rows or not valid:
            raise ClarificationRequired("which displayed row and column?")
        return self.shown[self.rows.index(row) * len(self.columns) + ordinal - 1]


async def restore(
    reader: PinnedPositions, saved: bytes | None, *, response_id: str, ordinal: int,
    row: str | None = None,
) -> tuple[Display, Position]:
    """Recheck one source from a trusted delivered answer. Replay edits separately before output."""
    await reader.authorize()
    if saved is None:
        raise ClarificationRequired("no saved display order")
    display = parse(Display, saved)
    if response_id != display.response_id:
        raise ClarificationRequired("which displayed answer?")
    original = display.selection.scope
    if original.assignment != reader.assignment:
        raise PublicationUnavailable("different assignment")
    ref = display.at(ordinal, row=row)
    fresh = await reader.read(PositionQuery(position_id=ref.position_id))
    if original.publication != fresh.publication or not fresh.positions:
        raise PublicationUnavailable("saved position unavailable")
    point = fresh.resolve(ref)
    if point.identity() != original.resolve(ref).identity():
        raise PublicationUnavailable("saved evidence changed")
    await reader.authorize()
    return display, point
