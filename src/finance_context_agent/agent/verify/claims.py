"""Compare draft statements with an independently supplied plan and tool records."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Literal, Self

from pydantic import Field, StrictBool, model_validator

from finance_context_agent.agent.domain import (
    Calculation,
    Name,
    Number,
    Origin,
    Position,
    Record,
)
from finance_context_agent.agent.memory.scenario import Version
from finance_context_agent.agent.tools.book import Book
from finance_context_agent.agent.verify.arithmetic import base_value, verify_calculation
from finance_context_agent.agent.verify.comparisons import compare, satisfies
from finance_context_agent.agent.verify.evidence import Citation, _point, verify_citation
from finance_context_agent.agent.verify.position_proof import PositionProof, Ranking


class Source(Record):
    key: Name
    position: Position
    label: str


class Binding(Record):
    name: Name
    source: Name


class Execution(Record):
    """A tool invocation, captured before seeing the result or the draft."""

    execution_id: Name
    expression: Name
    method_version: Name
    evaluator_version: Name
    inputs: tuple[Binding, ...] = Field(min_length=1)
    operation: Literal["actual_minus_plan"] | None = Field(
        default=None, exclude_if=lambda x: x is None,
    )


class Statement(Record):
    key: Name
    left: Name
    operation: Literal["value", "difference", "<", "<=", "=", ">=", ">"] = "value"
    right: Name | None = None


class Claim(Statement):
    """Server-side requirements. A missing condition applies only to this statement."""

    gaps: tuple[Name, ...] = ()
    require_full_scope: bool = False
    cross_period: bool = False


class Draft(Statement):
    """The model may propose a result, but cannot supply its own verification rules."""

    value: Number | None = None
    unit: Name | None = None
    direction: Literal["higher", "lower", "equal"] | None = None
    holds: StrictBool | None = None


type RevisionReason = Literal["wrong_reference", "wrong_method", "missing_claim"]


class Revision(Record):
    reason: RevisionReason
    claims: tuple[Claim, ...]
    sources: tuple[Source, ...]
    executions: tuple[Execution, ...]


class Plan(Record):
    origin: Origin
    sources: tuple[Source, ...]
    executions: tuple[Execution, ...] = ()
    claims: tuple[Claim, ...] = Field(min_length=1)
    revisions: tuple[Revision, ...] = ()
    rankings: tuple[Ranking, ...] = Field(default=(), exclude_if=lambda items: not items)
    render_version: Literal[1, 2] = 1
    stopped: Literal["ambiguous", "unsupported", "insufficient_data", "no_progress"] | None = None

    @model_validator(mode="after")
    def unique_keys(self) -> Self:
        if self.rankings and (
            self.origin.publication.schema_version != "positions-1"
            or Ranking is Record
            or any(
                not {s.position.reference for s in self.sources}.intersection(
                    ranking.selection().references,
                ) for ranking in self.rankings
            )
        ):
            raise ValueError("unbound ranking")
        refs = [s.key for s in self.sources] + [e.execution_id for e in self.executions]
        if len(set(refs)) != len(refs) or len({c.key for c in self.claims}) != len(self.claims):
            raise ValueError("ambiguous reference")
        for run in self.executions:
            if len({b.name for b in run.inputs}) != len(run.inputs):
                raise ValueError("ambiguous operand")
        return self


class Decision(Record):
    key: Name
    checked: Draft | None = None
    binding: tuple[str, ...] = ()
    value: tuple[str, ...] = ()
    coverage: tuple[str, ...] = ()


class Link(Record):
    key: Name
    citation: Citation


class Report(Record):
    plan: Plan
    decisions: tuple[Decision, ...]
    links: tuple[Link, ...]
    calculations: tuple[Calculation, ...]
    position_proof: PositionProof | None = Field(default=None, exclude_if=lambda p: p is None)

    @property
    def accepted(self) -> tuple[Draft, ...]:
        return tuple(d.checked for d in self.decisions if d.checked is not None)

    def validate_saved(self, version: Version) -> None:
        """Recheck saved results against the original snapshot, without reopening a workbook."""
        keys = tuple(d.key for d in self.decisions)
        expected = tuple(c.key for c in self.plan.claims)
        if keys[:len(expected)] != expected or len(set(keys)) != len(keys):
            raise ValueError("inconsistent decision list")
        for d in self.decisions:
            blocked = bool(d.binding or d.value or d.coverage)
            if blocked == (d.checked is not None) or (d.checked and d.checked.key != d.key):
                raise ValueError("inconsistent decision")
        restored = _check(
            self.plan, version=version, book=None,
            citations={link.key: link.citation for link in self.links},
            calculations=self.calculations, drafts=self.accepted,
        )
        if (restored.accepted, restored.links, restored.calculations) != (
            self.accepted, self.links, self.calculations,
        ):
            raise ValueError("saved verification mismatch")
        if self.plan.origin.publication.schema_version == "positions-1":
            if self.position_proof is None:
                raise ValueError("missing position proof")
            self.position_proof.validate_report(self, version)
        elif self.position_proof is not None:
            raise ValueError("unexpected position proof")


class _Measure(Record):
    value: Number
    unit: Name
    periods: frozenset[str]
    sources: tuple[str, ...]


def _amount(citation: Citation, key: str) -> _Measure:
    fact = citation.evidence.fact
    source = fact.source
    # Use the original decimal, never the display string or a normalized cache.
    return _Measure(
        value=base_value(fact, publication=citation.publication),
        unit=source.unit, periods={source.period}, sources=(key,),
    )


def _scope_gaps(book: Book, version: Version) -> tuple[str, ...]:
    """A partial row or a branch omitting rows cannot establish catalogue-wide coverage."""
    gaps = list(book.gaps)
    if version.publication.schema_version == "positions-1":
        gaps.append("a row or position filter does not prove full catalogue coverage")
    selected = {fact.source for fact in version.facts}
    catalogued = set()
    for row in book.rows:
        gaps.extend(row.gaps)
        if not row.periods or len(row.facts) != len(row.periods):
            gaps.append(f"unconfirmed periods for {row.row_key}")
        catalogued.update(f.source for f in row.facts)
    if not catalogued or selected != catalogued:
        gaps.append("incomplete catalogue or scenario")
    return tuple(dict.fromkeys(gaps))


def _derive(claim: Claim, left: _Measure, right: _Measure | None) -> Draft:
    statement = dict(key=claim.key, left=claim.left, operation=claim.operation, right=claim.right)
    if claim.operation == "value":
        if right is not None:
            raise ValueError("unexpected second operand")
        return Draft(**statement, value=left.value, unit=left.unit)
    if right is None:
        raise ValueError("missing comparison basis")
    if left.unit != right.unit:
        raise ValueError("incompatible units")
    if left.periods != right.periods and not claim.cross_period:
        raise ValueError("incompatible periods")
    if claim.operation == "difference":
        delta = compare(left.value, right.value)
        direction = "higher" if delta > 0 else "lower" if delta < 0 else "equal"
        return Draft(**statement, value=delta, unit=left.unit, direction=direction)
    return Draft(**statement, holds=satisfies(left.value, claim.operation, right.value))


def _index(items, field):
    values = {}
    for item in items:
        key = getattr(item, field)
        values[key] = None if key in values else item
    return values


def verify_claims(
    plan: Plan, *, version: Version, book: Book, citations: Mapping[str, Citation],
    calculations: tuple[Calculation, ...], drafts: tuple[Draft, ...],
) -> Report:
    """Return only independently derived values. Failed claims retain diagnostics only."""
    if book.publication != plan.origin.publication:
        raise ValueError("wrong publication")
    return _check(plan, version=version, book=book, citations=dict(citations),
                  calculations=calculations, drafts=drafts)


def _check(
    plan: Plan, *, version: Version, book: Book | None, citations: Mapping[str, Citation],
    calculations: tuple[Calculation, ...], drafts: tuple[Draft, ...],
) -> Report:
    if version.publication != plan.origin.publication or version.number != plan.origin.version:
        raise ValueError("wrong publication or scenario")
    measures: dict[str, _Measure] = {}
    failures: dict[str, str] = {}
    records = _index(calculations, "execution_id")
    for source in plan.sources:
        key = source.key
        if key not in citations:
            failures[key] = "missing citation"
            continue
        citation = citations[key]
        try:
            if book is not None:
                verify_citation(citation, book=book, version=version, expected=source.position)
            else:
                position = source.position
                item = citation.evidence
                if (citation.publication != plan.origin.publication
                        or item.version != version.number
                        or item.fact.source != position
                        or _point(version.facts, position, "scenario") != item.fact):
                    raise ValueError("wrong saved position")
            if source.label != citation.label:
                raise ValueError("wrong source label")
            measures[key] = _amount(citation, key)
        except ValueError as exc:
            failures[key] = str(exc)
    source_keys = set(measures)
    for run in plan.executions:
        key = run.execution_id
        calc = records.get(key)
        if calc is None:
            failures[key] = "missing or duplicate execution"
            continue
        if (calc.origin, calc.expression, calc.method_version, calc.evaluator_version) != (
            plan.origin, run.expression, run.method_version, run.evaluator_version,
        ):
            failures[key] = "execution details changed"
            continue
        ids = tuple(b.source for b in run.inputs)
        if any(i not in source_keys for i in ids):
            failures[key] = "missing or invalid input"
            continue
        bindings = {b.name: citations[b.source].evidence for b in run.inputs}
        periods = {name: e.fact.source.period for name, e in bindings.items()}
        try:
            verify_calculation(calc, bindings, expected_periods=periods)
        except ValueError as exc:
            failures[key] = str(exc)
            continue
        measures[key] = _Measure(value=calc.result, unit=calc.unit,
                                 periods=set(periods.values()), sources=ids)

    submitted = _index(drafts, "key")
    scope_gaps = ()
    if book is not None and any(c.require_full_scope for c in plan.claims):
        scope_gaps = _scope_gaps(book, version)
    decisions = []
    used = set()
    for claim in plan.claims:
        draft = submitted.get(claim.key)
        refs = (claim.left,) if claim.right is None else (claim.left, claim.right)
        coverage = list(claim.gaps)
        if claim.require_full_scope:
            coverage.extend(scope_gaps)
        binding = []
        value = []
        if draft is None:
            coverage.append("missing or duplicate statement")
        elif (draft.left, draft.operation, draft.right) != (
            claim.left, claim.operation, claim.right,
        ):
            binding.append("unexpected reference or operation")
        for ref in refs:
            if ref not in measures:
                error = failures.get(ref, "missing reference")
                target = value if error in {"result_value", "result_unit"} else binding
                target.append(f"{ref}: {error}")
        checked = None
        if not binding and not value:
            try:
                right = measures[claim.right] if claim.right else None
                derived = _derive(claim, measures[claim.left], right)
                if draft is not None and draft != derived:
                    value.append("incorrect value, sign, unit or comparison")
                elif not coverage:
                    checked = derived
                    used.update(refs)
                    for ref in refs:
                        used.update(measures[ref].sources)
            except ValueError as exc:
                binding.append(str(exc))
        decisions.append(Decision(key=claim.key, checked=checked, binding=tuple(binding),
                                  value=tuple(value), coverage=tuple(dict.fromkeys(coverage))))
    for key in sorted(submitted.keys() - {c.key for c in plan.claims}):
        decisions.append(Decision(key=key, binding=("unrequested statement",)))
    return Report(
        plan=plan, decisions=tuple(decisions),
        links=tuple(Link(key=s.key, citation=citations[s.key])
                    for s in plan.sources if s.key in used),
        calculations=tuple(records[e.execution_id] for e in plan.executions
                           if e.execution_id in used),
    )
