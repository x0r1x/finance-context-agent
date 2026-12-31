"""Immutable inputs and results. A temporary tool ordinal is never a cell identity."""

from __future__ import annotations

from collections.abc import Iterable
from decimal import Decimal, Inexact, InvalidOperation, localcontext
from typing import TYPE_CHECKING, Annotated, Literal

from pydantic import BaseModel, BeforeValidator, ConfigDict, Field, StrictBool, model_validator

if TYPE_CHECKING:
    from finance_context_agent.agent.memory.scenario import Version

Name = Annotated[str, Field(min_length=1, pattern=r"\S")]


def _exact(value: object) -> object:
    if isinstance(value, (float, bool)):
        raise ValueError("pass an exact decimal")
    return value


Number = Annotated[Decimal, BeforeValidator(_exact)]


class Record(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)


type JobID = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]
type PublicationKey = tuple[Name, Name, Name, JobID, Name]
type PositionID = Annotated[str, Field(pattern=r"^[A-Za-z0-9_-]{1,128}$")]


class FactReference(Record, from_attributes=True):
    """A financial fact requires a binding even when the physical cell is known."""

    publication: PublicationKey
    position_id: PositionID
    binding_id: PositionID


type FactKey = FactReference | tuple[str, str]


class Publication(Record):
    publisher: Name
    publication_id: Name
    file_id: Name
    job_id: Name
    schema_version: Name
    expires_at: int | None = None
    session: Name | None = None
    book_id: Name | None = None
    producer_version: Name | None = None

    @property
    def key(self) -> PublicationKey | None:
        if self.schema_version != "positions-1":
            return None
        if self.session is None or self.book_id is None:
            raise ValueError("incomplete publication scope")
        return self.publisher, self.session, self.book_id, self.job_id, self.publication_id


class Hidden(Record):
    sheet: StrictBool
    row: StrictBool
    column: StrictBool


class TimeSpan(Record):
    kind: Literal["instant", "interval"]
    start: Name
    end: Name
    frequency: Name
    calendar: Name
    days: int = Field(ge=0, strict=True)


type DecisionState = Literal["confirmed", "unknown", "conflict", "not_applicable"]


class Context(Record):
    """Distinguish confirmed values from uncertainty and absent (older) metadata."""

    axis: str = ""
    owner: str = ""
    basis: str = ""
    series_id: Name | None = None
    slot: int | None = Field(default=None, ge=0, strict=True)
    hidden: Hidden | None = None
    role: Literal["actual", "plan", "forecast", "other"] | None = None
    role_state: DecisionState | None = None
    scenario: Name | None = None
    scenario_state: DecisionState | None = None
    time: TimeSpan | None = None
    time_state: DecisionState | None = None
    concept: Name | None = None
    perimeter: Name | None = None

    @model_validator(mode="after")
    def consistent_decisions(self) -> Context:
        for state, value in ((self.role_state, self.role), (self.scenario_state, self.scenario),
                             (self.time_state, self.time)):
            if (state == "confirmed") != (value is not None):
                raise ValueError("inconsistent position context")
        return self


class Position(Context):
    sheet: Name
    cell: Name
    row_key: Name
    period: Name
    unit: Name
    scale: Number = Field(gt=0)
    # The publisher's lexeme stays with the source when a scenario edits the number.
    raw_literal: Name | None = None
    reference: FactReference | None = None

    @property
    def comparison_key(self) -> tuple | None:
        states = (self.role_state, self.scenario_state, self.time_state)
        if self.role == "other" or any(s not in (None, "confirmed") for s in states):
            return None
        return (self.unit, self.scale, self.axis, self.basis, self.role, self.scenario,
                self.time, self.concept, self.perimeter)

    @property
    def key(self) -> FactKey:
        """Only pre-positions controlled books identify a fact by its two filter fields."""
        return self.reference or (self.row_key, self.period)

    @model_validator(mode="after")
    def stable_key(self) -> Position:
        if not self.reference and self.row_key.startswith("r") and self.row_key[1:].isdigit():
            raise ValueError("temporary row reference")
        return self


class Fact(Record):
    source: Position
    value: Number

    @model_validator(mode="before")
    @classmethod
    def preserve_literal(cls, data):
        # Controlled readers can supply a numeric lexeme without a PublishedPosition.
        # Decimal alone cannot distinguish e.g. 2e1 and 2E+1.
        if isinstance(data, dict) and isinstance(data.get("value"), str):
            source = data.get("source")
            if isinstance(source, Position) and source.reference and source.raw_literal is None:
                return {**data, "source": source.model_copy(update={"raw_literal": data["value"]})}
            if isinstance(source, dict) and source.get("reference") and "raw_literal" not in source:
                return {**data, "source": {**source, "raw_literal": data["value"]}}
        return data


def fact_index(
    publication: Publication, facts: Iterable[Fact], *, original: bool = True,
) -> dict[FactKey, Fact]:
    """A published cell has one address and one raw value across all its bindings."""
    index: dict[FactKey, Fact] = {}
    addresses = {}
    identifiers = {}
    raw = {}
    scope = publication.key
    for fact in facts:
        pos = fact.source
        ref = pos.reference
        if (ref.publication if ref else None) != scope:
            raise ValueError("missing or foreign publication reference")
        if pos.key in index:
            raise ValueError("duplicate point")
        if ref:
            address = pos.sheet, pos.cell
            physical = address, pos.hidden
            if (addresses.setdefault(ref.position_id, physical) != physical
                    or identifiers.setdefault(address, ref.position_id) != ref.position_id):
                raise ValueError("conflicting physical position")
            if original:
                value = fact.value.as_tuple()
                record = value, pos.raw_literal or str(fact.value)
                if raw.setdefault(ref.position_id, record) != record:
                    raise ValueError("conflicting physical raw value")
                if pos.raw_literal is not None:
                    try:
                        if Decimal(pos.raw_literal).as_tuple() != value:
                            raise ValueError("changed physical raw value")
                    except InvalidOperation as exc:
                        raise ValueError("invalid physical raw value") from exc
        index[pos.key] = fact
    return index


class Change(Record):
    """The operation is in the stored (raw) unit and preserves the exact source."""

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
    references: tuple[FactReference, ...] = ()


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
    references: tuple[FactReference, ...] = ()
    role: Name | None = Field(default=None, exclude_if=lambda role: role is None)
    # Present on inferred selections, absent on caller-supplied lists.
    source_quote: Name | None = Field(default=None, exclude_if=lambda q: q is None)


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
    # An explicit domain is distinct from matching the entire row in the snapshot.
    references: tuple[FactReference, ...] = ()


class Ranking(Record):
    """Server observation before the tool limit. Completeness is local to this filter."""

    version: int = Field(gt=0, strict=True)
    row_keys: tuple[Name, ...] = Field(min_length=1)
    period: Name
    descending: StrictBool
    limit: int = Field(gt=0, strict=True)
    ties: Literal["stable"] = "stable"
    explicit: StrictBool
    scope: tuple[FactReference, ...] = Field(min_length=1)
    addresses: tuple[tuple[Name, Name], ...] = Field(min_length=1)
    ordered: tuple[FactReference, ...] = Field(min_length=1)
    split_tie: StrictBool = False
    gaps: tuple[Name, ...]
    complete: StrictBool
    # Claim keys explicitly bound to this result before verification. Older
    # proofs hash the ranking without this field, including on replay.
    bound_claims: tuple[Name, ...] | None = Field(default=None, exclude_if=lambda x: x is None)
    # A requested position also read directly need not be an output of the
    # comparison. Keep that distinction in the scope proof, not the draft.
    direct_claims: tuple[Name, ...] = Field(default=(), exclude_if=lambda x: not x)
    # Earlier receipts did not distinguish inferred from caller-supplied references.
    direct_quotes: tuple[tuple[Name, Name | None], ...] = Field(
        default=(), exclude_if=lambda x: not x,
    )

    @model_validator(mode="after")
    def members(self) -> Ranking:
        if (len(set(self.row_keys)) != len(self.row_keys)
                or len({ref.position_id for ref in self.scope}) != len(self.scope)
                or len(set(self.addresses)) != len(self.scope)
                or len(self.addresses) != len(self.scope)
                or len(self.ordered) != len(self.scope) or set(self.ordered) != set(self.scope)
                or self.complete == bool(self.gaps)):
            raise ValueError("inconsistent ranking scope")
        return self

    def check(self, version: Version) -> None:
        if version.number != self.version or version.rerank(self) != self:
            raise ValueError("wrong ranking result")

    def selection(self) -> Selection:
        selected = self.ordered[:self.limit]
        return Selection(
            version=self.version, periods=(self.period,) * len(selected),
            references=selected, scope=self.scope, ranking=self,
        )


class Selection(Record):
    version: int
    periods: tuple[Name, ...]
    predicate: Predicate | None = None
    references: tuple[FactReference, ...] = ()
    # The original domain, including hidden points and non-matches, for re-evaluation.
    scope: tuple[FactReference, ...] = ()
    ranking: Ranking | None = None


class DisplayedRanking(Record):
    """One checked comparison and the answer lines it supports."""

    ranking: Ranking
    lines: tuple[Annotated[int, Field(gt=0, strict=True)], ...] = Field(min_length=1)


class Display(Record):
    selection: Selection
    shown: tuple[Name, ...]
    last_row: Name
    shown_references: tuple[FactReference, ...] = ()
    hidden_references: tuple[FactReference, ...] = ()
    # Separate scopes are never combined into a fictitious single search.
    comparisons: tuple[DisplayedRanking, ...] = Field(default=(), exclude_if=lambda x: not x)

    def ranking_for(self, ordinal: int) -> Selection:
        """Resolve a displayed result for re-evaluation, never guess between searches."""
        if type(ordinal) is not int or not 1 <= ordinal <= len(self.shown_references):
            raise ValueError("no such displayed result")
        if self.selection.ranking:
            return self.selection
        ranks = [c.ranking for c in self.comparisons if ordinal in c.lines]
        if len(ranks) != 1:
            raise ValueError("missing or ambiguous ranking, specify the comparison")
        return ranks[0].selection()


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
