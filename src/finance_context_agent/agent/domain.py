"""Immutable inputs and results. A temporary tool ordinal is never a cell identity."""

from __future__ import annotations

from decimal import Decimal, Inexact, localcontext
from typing import Annotated, Literal

from pydantic import BaseModel, BeforeValidator, ConfigDict, Field, model_validator

Name = Annotated[str, Field(min_length=1, pattern=r"\S")]


def _exact(value: object) -> object:
    if isinstance(value, (float, bool)):
        raise ValueError("pass an exact decimal")
    return value


Number = Annotated[Decimal, BeforeValidator(_exact)]


class Record(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)


class Publication(Record):
    publisher: Name
    publication_id: Name
    file_id: Name
    job_id: Name
    schema_version: Name
    expires_at: int | None = None


class Position(Record):
    sheet: Name
    cell: Name
    row_key: Name
    period: Name
    unit: Name
    scale: Number = Field(gt=0)
    axis: str = ""
    owner: str = ""
    basis: str = ""

    @model_validator(mode="after")
    def stable_key(self) -> Position:
        if self.row_key.startswith("r") and self.row_key[1:].isdigit():
            raise ValueError("temporary row reference")
        return self


class Fact(Record):
    source: Position
    value: Number


class Change(Record):
    source: Position
    operation: Literal["set", "add"]
    amount: Number
    before: Number
    after: Number

    def apply(self, fact: Fact) -> Fact:
        if (fact.source, fact.value) != (self.source, self.before):
            raise ValueError("wrong change operand")
        with localcontext() as ctx:
            ctx.traps[Inexact] = True
            ctx.prec = max(ctx.prec, len(self.after.as_tuple().digits))
            value = self.amount if self.operation == "set" else self.before + self.amount
        if value != self.after:
            raise ValueError("wrong change result")
        return Fact(source=self.source, value=value)


class Open(Record):
    kind: Literal["open"] = "open"
    publication: Publication
    branch: Name


class Amend(Record):
    kind: Literal["amend"] = "amend"
    changes: tuple[Change, ...] = Field(min_length=1)
    new_branch: Name | None = None


class Fork(Record):
    """Start a named branch from existing series, preserving all their periods."""

    kind: Literal["fork"] = "fork"
    branch: Name
    rows: tuple[Name, ...] = Field(min_length=1)


class Navigate(Record):
    kind: Literal["navigate"] = "navigate"
    target: int = Field(gt=0)
    switch: bool


Action = Annotated[Open | Amend | Fork | Navigate, Field(discriminator="kind")]


class Requirement(Record):
    """Optional structural contract supplied by the caller, never by finish."""

    key: Name
    kind: Literal["source", "calculation", "difference", "comparison"]
    periods: tuple[Name, ...] = ()
    # Alternatives are complete inputs for a calculation, or ordered
    # (left, right) row identities for a binary statement. For a single row
    # across two periods, the ordered periods determine the roles.
    source_sets: tuple[tuple[Name, ...], ...] = ()
    comparator: Literal["lt", "le", "eq", "ge", "gt"] | None = None


class Request(Record):
    key: Name
    question: str
    expected_revision: int = Field(ge=0)
    parent: int | None
    action: Action | None = None
    requirements: tuple[Requirement, ...] = ()
    excluded_rows: tuple[Name, ...] = ()
    unresolved_conditions: tuple[Name, ...] = ()


class Predicate(Record):
    """The caller chooses whether to run the predicate again or reuse its original IDs."""

    row_key: Name
    unit: Name
    scale: Number = Field(gt=0)
    comparison: Literal["lt", "le", "eq", "ge", "gt"]
    threshold: Number


class Selection(Record):
    version: int
    periods: tuple[Name, ...]
    predicate: Predicate | None = None


class Display(Record):
    selection: Selection
    shown: tuple[Name, ...]
    last_row: Name


class Evidence(Record):
    version: int
    fact: Fact


class Origin(Record):
    """Bound by the server to one authenticated turn and one scenario."""

    dialog_id: Name
    request_key: Name
    publication: Publication
    version: int = Field(gt=0, strict=True)


class Calculation(Record):
    execution_id: Name
    method_version: Name
    evaluator_version: Name
    expression: Name
    operands: tuple[Evidence, ...] = Field(min_length=1)
    result: Number
    unit: Name
    # Offline calculations and pre-verification journals have no server-issued origin.
    origin: Origin | None = None


class Reply(Record):
    text: str
    gaps: tuple[str, ...] = ()
    display: Display | None = None
    evidence: tuple[Evidence, ...] = ()
    calculations: tuple[Calculation, ...] = ()
    operation_ids: tuple[Name, ...] = ()
