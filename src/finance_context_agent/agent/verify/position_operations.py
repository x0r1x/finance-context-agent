"""Local, exact operations over independent positions-1 reads.

The request and policy come from the caller's authorized plan and scenario log.
They must be independent of the proposed answer. A result proves arithmetic,
never a banking methodology or completeness outside its stated selection.
"""

import hashlib
from datetime import date
from decimal import Decimal, Inexact
from typing import Literal

from pydantic import Field

from finance_context_agent.agent.domain import Name, Number, Record
from finance_context_agent.agent.verify.comparisons import satisfies
from finance_context_agent.agent.verify.positions import (
    Citation,
    Dictionaries,
    Dimension,
    Reference,
    Release,
    Snapshot,
    decimal_value,
    exact_context,
    inspect_position,
    verify_position,
)

type Operation = Literal[
    "value", "sum", "difference", "actual_minus_plan", "ratio", "maximum", "filter",
]


class Component(Record):
    """Independently established additive decomposition within the release."""

    ref: Reference
    leaves: frozenset[Name] = Field(min_length=1)


class Policy(Record):
    version: Name
    producer_version: Name
    supported: frozenset[tuple[Operation, Dimension]]
    calendars: frozenset[tuple[Name, Name]]
    concepts: frozenset[Name]
    perimeters: frozenset[Name]
    additive: tuple[Component, ...] = ()


class RowScope(Record):
    """From the reader after page continuity checks. Only this filter is covered."""

    release: Release
    row_key: Name
    period_id: Name | None
    state: Literal["complete", "partial", "unknown"]
    exclusions: tuple[Name, ...]
    total: int = Field(strict=True, ge=0)
    members_sha256: Name

    def require_complete(self, snapshots: tuple[Snapshot, ...]) -> None:
        if self.state != "complete" or self.exclusions or self.total != len(snapshots):
            raise ValueError("incomplete_scope")
        digest = hashlib.sha256()
        for item in snapshots:
            if item.ref.release != self.release:
                raise ValueError("scope_release")
            record = f"{item.ref.position_id}:{','.join(sorted(item.matched))}\n"
            digest.update(record.encode("ascii"))
        if self.members_sha256 != digest.hexdigest():
            raise ValueError("scope_members")


class Threshold(Record):
    operator: Literal["lt", "le", "eq", "ge", "gt"]
    threshold: str
    space: Literal["raw", "base"]
    dimension: Dimension

    def matches(self, operand: "Operand") -> bool:
        comparison = {"lt": "<", "le": "<=", "eq": "=", "ge": ">=", "gt": ">"}
        limit = decimal_value(self.threshold)
        if self.space == "raw":
            limit = exact_context().multiply(limit, operand.source.multiplier)
        return satisfies(operand.base, comparison[self.operator], limit)


class Edit(Record):
    """One target of an accepted T0 request in the authorized scenario log.

    A key groups changes by one author. Each (key, ref) may occur once in the
    entire log, even if a retry changes the operation, amount or parent.
    """

    key: Name
    author: Name
    ref: Reference
    dimension: Dimension
    space: Literal["raw", "base"]
    operation: Literal["add", "set"]
    before: str
    amount: str
    after: str


class Request(Record):
    execution_id: Name
    scenario_version: Name
    method_version: Name
    evaluator_version: Name
    policy_version: Name
    operation: Operation
    refs: tuple[Reference, ...] = Field(min_length=1)
    edits: tuple[Edit, ...] = ()
    # Explicitly shown references stay in presentation order. They cannot
    # support a claim about a whole row, let alone the entire workbook.
    scope: RowScope | Literal["shown"] | None = None
    threshold: Threshold | None = None
    across_periods: bool = Field(default=False, strict=True)


class Operand(Record):
    source: Citation
    base: Number


class Result(Record):
    request: Request
    operands: tuple[Operand, ...]
    value: Number | None
    dimension: Dimension
    selected: tuple[Reference, ...] = ()


def _replay_edits(request: Request, sources: tuple[Citation, ...]) -> tuple[Operand, ...]:
    original = {source.ref: source for source in sources}
    values = {ref: source.base for ref, source in original.items()}
    authors: dict[str, str] = {}
    applied: set[tuple[str, Reference]] = set()
    exact = exact_context()
    for edit in request.edits:
        if edit.ref not in original or edit.dimension != original[edit.ref].dimension:
            raise ValueError("edit_binding")
        source = original[edit.ref]
        before, amount, after = map(decimal_value, (edit.before, edit.amount, edit.after))
        expected = amount if edit.operation == "set" else exact.add(before, amount)
        if expected != after:
            raise ValueError("edit_result")
        if edit.space == "raw":
            before = exact.multiply(before, source.multiplier)
            after = exact.multiply(after, source.multiplier)
        if before != values[edit.ref]:
            raise ValueError("edit_parent")
        event = edit.key, edit.ref
        if event in applied or authors.setdefault(edit.key, edit.author) != edit.author:
            raise ValueError("edit_key_conflict")
        applied.add(event)
        values[edit.ref] = after
    return tuple(Operand(source=s, base=values[s.ref]) for s in sources)


def _check_time(source: Citation, policy: Policy) -> None:
    time = source.time
    if not time or (time.calendar, time.frequency) not in policy.calendars:
        raise ValueError("unsupported_calendar")
    start, end = date.fromisoformat(time.start), date.fromisoformat(time.end)
    days = (end - start).days
    if (
        (start.isoformat(), end.isoformat()) != (time.start, time.end)
        or days != time.days
        or (time.kind == "instant" and days != 0)
        or (time.kind == "interval" and days <= 0)
    ):
        raise ValueError("time_bounds")


def _compatible(request: Request, sources: tuple[Citation, ...], policy: Policy) -> None:
    first = sources[0]
    if any(s.dimension != first.dimension for s in sources):
        raise ValueError("incompatible_units")
    if (request.operation, first.dimension) not in policy.supported:
        raise ValueError("unsupported_operation")
    if request.operation == "value":
        # Reporting one edited point by its source label needs no calendar
        # interpretation and makes no comparison with any other period.
        if len(sources) != 1 or request.across_periods:
            raise ValueError("single_point_required")
        return
    _context(sources, policy, request.operation, request.across_periods)
    if request.operation == "actual_minus_plan":
        if tuple(s.role for s in sources) != ("actual", "plan"):
            raise ValueError("variance_direction")
    if request.operation == "sum":
        _disjoint(sources, policy)


def check_ranking(sources: tuple[Citation, ...], policy: Policy) -> None:
    """Validate a local sort of observed values, never a claim about a global maximum."""
    if any(s.dimension != sources[0].dimension for s in sources):
        raise ValueError("incompatible_units")
    _context(sources, policy, "maximum", False)


def _context(
    sources: tuple[Citation, ...], policy: Policy, operation: Operation, across_periods: bool,
) -> None:
    first = sources[0]
    for source in sources:
        _check_time(source, policy)
        if (
            source.concept not in policy.concepts or source.perimeter not in policy.perimeters
            or source.role not in {"actual", "plan", "forecast"} or not source.scenario
            or source.basis not in {"stock", "flow", "average", "rate"}
        ):
            raise ValueError("unproven_context")
        if (
            source.scenario != first.scenario or source.basis != first.basis
            or source.perimeter != first.perimeter
            or (operation != "ratio" and source.concept != first.concept)
            or (operation != "actual_minus_plan" and source.role != first.role)
        ):
            raise ValueError("incompatible_context")
        if across_periods:
            # A per-slot threshold compares each observation to the supplied
            # limit, including a valid leap year. Ranking compares observations
            # with each other, so equal duration remains necessary there.
            if (
                operation not in {"maximum", "filter"}
                or first.time.kind != source.time.kind
                or first.time.calendar != source.time.calendar
                or first.time.frequency != source.time.frequency
                or (operation == "maximum" and first.time.days != source.time.days)
            ):
                raise ValueError("incompatible_periods")
        elif source.time != first.time:
            raise ValueError("incompatible_periods")


def _disjoint(sources: tuple[Citation, ...], policy: Policy) -> None:
    parts = {item.ref: item.leaves for item in policy.additive}
    if len(parts) != len(policy.additive):
        raise ValueError("ambiguous_decomposition")
    seen = set()
    for source in sources:
        leaves = parts.get(source.ref)
        if not leaves or not seen.isdisjoint(leaves):
            raise ValueError("missing_or_overlapping_components")
        seen.update(leaves)


def _selection(
    request: Request, saved: tuple[Snapshot, ...], operands: tuple[Operand, ...]
) -> Result:
    scope = request.scope
    if isinstance(scope, RowScope):
        scope.require_complete(saved)
        for operand in operands:
            if operand.source.row_key != scope.row_key or (
                scope.period_id is not None and operand.source.period_id != scope.period_id
            ):
                raise ValueError("scope_filter")
    elif scope != "shown":
        raise ValueError("missing_scope")

    dimension = operands[0].source.dimension
    if request.operation == "maximum":
        if request.threshold:
            raise ValueError("unexpected_threshold")
        value = max(o.base for o in operands)
        # Include every tie in the caller's order. Never truncate to a display limit.
        selected = tuple(o.source.ref for o in operands if o.base == value)
    else:
        threshold = request.threshold
        if threshold is None or threshold.dimension != dimension:
            raise ValueError("threshold_dimension")
        selected = tuple(o.source.ref for o in operands if threshold.matches(o))
        value = None
    return Result(
        request=request, operands=operands, dimension=dimension, value=value, selected=selected,
    )


def evaluate(
    request: Request, *, saved: tuple[Snapshot, ...], resolved: tuple[Snapshot, ...],
    policy: Policy, dictionaries: Dictionaries,
) -> Result:
    """Check applicability and replay the caller's ordered operands, without external I/O."""
    if len(resolved) != len(saved):
        raise ValueError("operand_order_or_source")
    sources = tuple(
        verify_position(old, new, dictionaries=dictionaries)
        for old, new in zip(saved, resolved, strict=True)
    )
    return _evaluate(request, saved, sources, policy)


def preview(
    request: Request, *, saved: tuple[Snapshot, ...], policy: Policy, dictionaries: Dictionaries,
) -> Result:
    """Check the same policy before returning a provisional tool value, without a receipt."""
    sources = tuple(inspect_position(s, dictionaries=dictionaries) for s in saved)
    return _evaluate(request, saved, sources, policy)


def _evaluate(
    request: Request, saved: tuple[Snapshot, ...], sources: tuple[Citation, ...], policy: Policy,
) -> Result:
    release = request.refs[0].release
    if (
        request.policy_version != policy.version
        or policy.producer_version != release.producer_version
        or request.method_version != "position-arithmetic/1"
        or request.evaluator_version != "position-exact/1"
    ):
        raise ValueError("operation_version")
    if tuple(s.ref for s in saved) != request.refs:
        raise ValueError("operand_order_or_source")
    if any(ref.release != release for ref in request.refs):
        raise ValueError("mixed_publications")
    if (
        len({ref.position_id for ref in request.refs}) != len(sources)
        or len({(s.sheet, s.cell) for s in sources}) != len(sources)
    ):
        raise ValueError("repeated_position")
    _compatible(request, sources, policy)
    operands = _replay_edits(request, sources)
    if request.operation in {"maximum", "filter"}:
        return _selection(request, saved, operands)
    if request.scope is not None or request.threshold is not None:
        raise ValueError("unexpected_selection")

    exact = exact_context(len(operands))
    dimension = sources[0].dimension
    if request.operation == "value":
        value = operands[0].base
    elif request.operation == "sum":
        value = Decimal(0)
        for item in operands:
            value = exact.add(value, item.base)
    else:
        if len(operands) != 2:
            raise ValueError("operand_count")
        left, right = operands
        if request.operation == "ratio":
            if right.base.is_zero():
                raise ValueError("zero_denominator")
            try:
                value = exact.divide(left.base, right.base)
            except Inexact as exc:
                raise ValueError("inexact_ratio") from exc
            dimension = Dimension(kind="ratio", numerator=("one", "1"), denominator=("one", "1"))
        elif request.operation in {"difference", "actual_minus_plan"}:
            value = exact.subtract(left.base, right.base)
        else:
            raise ValueError("unsupported_operation")
    return Result(request=request, operands=operands, dimension=dimension, value=value)


def verify_result(
    proposed: Result, *, expected: Request, saved: tuple[Snapshot, ...],
    resolved: tuple[Snapshot, ...], policy: Policy, dictionaries: Dictionaries,
) -> Result:
    """Never take operand roles, order, scenario, method, scope or versions from the draft."""
    if proposed.request != expected:
        raise ValueError("request_mismatch")
    actual = evaluate(
        expected, saved=saved, resolved=resolved, policy=policy, dictionaries=dictionaries,
    )
    if proposed != actual:
        raise ValueError("result_or_citation_mismatch")
    return actual
