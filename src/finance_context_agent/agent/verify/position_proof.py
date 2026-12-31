"""Offline replay of a positional receipt. Only accepted links are retained."""

from __future__ import annotations

import ast
import hashlib
from decimal import Decimal
from typing import TYPE_CHECKING, Literal

from pydantic import TypeAdapter, field_serializer

from finance_context_agent.agent import domain
from finance_context_agent.agent.domain import Fact, Name, Number, Origin, Position, Record
from finance_context_agent.agent.positions.reading import (
    Assignment,
    Reading,
    Reference,
    _check_evidence,
    _check_matches,
)
from finance_context_agent.agent.positions.schema import (
    Coverage,
    Digest,
    Id,
    Query,
    RowQuery,
)
from finance_context_agent.agent.positions.schema import Position as PublishedPosition
from finance_context_agent.agent.verify import position_operations as ops
from finance_context_agent.agent.verify.arithmetic import base_value
from finance_context_agent.agent.verify.comparisons import satisfies
from finance_context_agent.agent.verify.positions import (
    Dictionaries,
    Dimension,
    Release,
    Snapshot,
    Unit,
    verify_position,
)
from finance_context_agent.session import dialog_key

if TYPE_CHECKING:
    from finance_context_agent.agent.memory.scenario import Version
    from finance_context_agent.agent.verify.claims import Execution, Report

# Older domain profiles cannot supply a ranking or a full cross-service reference.
Ranking = getattr(domain, "Ranking", Record)


def _project(point: PublishedPosition, ref: Reference) -> tuple[Fact, str]:
    """Use the most specific original row label. The receipt retains the full path."""
    binding = point.selected()
    measure = binding.measure
    if ref.binding_id != binding.binding_id or any(
        tag.value is None for tag in (
            binding.owner_id, binding.series_id, binding.axis_id, binding.slot,
            binding.row_key, binding.period_id, measure.numerator, measure.storage_multiplier,
        )
    ):
        raise ValueError("unconfirmed position or binding")
    witnesses = {w.id: w for w in point.evidence}
    labels = [
        witnesses[k].text for k in binding.header_refs
        if k in binding.row_key.refs and witnesses[k].kind == "label"
    ]
    if not labels or not labels[-1]:
        raise ValueError("missing original label")
    unit = measure.numerator.value.code
    if denominator := measure.denominator.value:
        unit += "/" + denominator.code
    # Before the domain migration the complete key is available in the proof
    # only. With the migrated domain the same key is required on every fact.
    context = dict(
        reference=ref.model_dump(), role=binding.role.value, role_state=binding.role.state,
        scenario=binding.scenario.value, scenario_state=binding.scenario.state,
        hidden=point.hidden.model_dump(), concept=binding.concept.value,
        perimeter=binding.perimeter.value, series_id=binding.series_id.value,
        slot=binding.slot.value, raw_literal=point.source.raw,
        time=binding.time.value.model_dump() if binding.time.value else None,
        time_state=binding.time.state,
    )
    source = Position(
        sheet=point.sheet, cell=point.cell, row_key=binding.row_key.value,
        period=binding.period_id.value, owner=binding.owner_id.value, axis=binding.axis_id.value,
        unit=unit, scale=measure.storage_multiplier.value, basis=binding.basis.value or "",
        **{k: v for k, v in context.items() if k in Position.model_fields},
    )
    return Fact(source=source, value=point.source.raw), labels[-1]


def project(reading: Reading, ref: Reference, *, dictionaries: Dictionaries) -> tuple[Fact, str]:
    """Produce a candidate in raw space. Publication still needs an independent ID read."""
    reading.base(ref, dictionaries)
    return _project(reading.resolve(ref), ref)


def capture(pin: Assignment, point: PublishedPosition, binding_id: str | None) -> Snapshot:
    release = Release(
        key=pin.key, source_sha256=pin.route.source_sha256, producer_version=pin.producer_version,
        sheet_order=pin.route.sheet_order, sheets_complete=pin.route.sheets_complete,
    )
    return Snapshot.capture(release, point.model_dump(mode="json"), binding_id)


def check_origin(pin: Assignment, origin: Origin) -> None:
    route = pin.route
    if origin.dialog_id != dialog_key(route.client, route.user_id, route.thread):
        raise ValueError("wrong position proof origin")
    check_publication(pin, origin.publication)


def check_publication(pin: Assignment, pub: domain.Publication) -> None:
    route = pin.route
    if (
        (pub.publisher, pub.job_id, pub.publication_id, pub.schema_version)
        != (route.publisher, route.job_id, pin.publication_id, pin.schema_version)
        or (pub.file_id, pub.expires_at) != (route.source_sha256, route.expires_at)
        or getattr(pub, "session", route.session) != route.session
        or getattr(pub, "book_id", route.book_id) != route.book_id
        or getattr(pub, "producer_version", pin.producer_version) != pin.producer_version
    ):
        raise ValueError("wrong position proof origin")


class Input(Record):
    key: Name
    selection: Query
    coverage: Coverage
    point: PublishedPosition
    resolved: Snapshot  # Captured from a separate, pinned position_id traversal.

    def saved(self, pin: Assignment) -> Snapshot:
        scope = "row" if isinstance(self.selection, RowQuery) else "position"
        if self.coverage.scope != scope:
            raise ValueError("wrong position filter")
        _check_evidence(self.point, pin.route)
        _check_matches(self.point, self.selection, self.coverage.state == "complete")
        return capture(pin, self.point, self.point.selected().binding_id)


def _member(point: PublishedPosition) -> tuple[Id, tuple[tuple[Id, str | None], ...]]:
    """Retain the periods of alternatives too. Equal amounts do not resolve ambiguity."""
    return point.position_id, tuple(sorted(
        (b.binding_id, b.period_id.value) for b in point.bindings if b.binding_id in point.matched
    ))


class Traversal(Record):
    """One original query, before narrowing a statement to its cited positions."""

    selection: Query
    coverage: Coverage
    members_sha256: Digest
    members: tuple[tuple[Id, tuple[tuple[Id, str | None], ...]], ...]

    @classmethod
    def from_reading(cls, reading: Reading) -> Traversal:
        return cls(
            selection=reading.selection, coverage=reading.coverage,
            members_sha256=reading.members_sha256, members=tuple(map(_member, reading.positions)),
        )

    def validate_members(self) -> None:
        digest = hashlib.sha256()
        seen = set()
        for key, bindings in self.members:
            ids = tuple(b for b, _ in bindings)
            if key in seen or ids != tuple(sorted(set(ids))):
                raise ValueError("invalid position traversal")
            seen.add(key)
            digest.update(f"{key}:{','.join(ids)}\n".encode("ascii"))
        if digest.hexdigest() != self.members_sha256:
            raise ValueError("position traversal changed")

    def unambiguous(self, period: str | None) -> bool:
        if not isinstance(self.selection, RowQuery) or self.coverage.state != "complete":
            return False
        if period is None and self.selection.period_id is not None:
            return False  # A period slice cannot establish uniqueness across a row.
        return sum(
            1 for _, bindings in self.members for _, value in bindings
            if period is None or value in (None, period)
        ) == 1


_SCOPE = TypeAdapter(tuple[tuple[Traversal, ...], tuple[Ranking, ...]])


def scope_digest(
    traversals: tuple[Traversal, ...], rankings: tuple[Ranking, ...],
) -> str:
    # The publisher's member digest omits the predicate and exclusions. Bind
    # those separately to the original operation, before any answer is saved.
    return hashlib.sha256(_SCOPE.dump_json((traversals, rankings))).hexdigest()


def accepted_rankings(report: Report) -> tuple[Ranking, ...]:
    """A rejected calculation need not drag its ranking into an unrelated answer."""
    if not report.plan.rankings:
        return ()
    refs = {link.citation.evidence.fact.source.reference for link in report.links}
    return tuple(
        r for r in report.plan.rankings if refs.intersection(r.selection().references)
    )


class Check(Record):
    target: Literal["source", "calculation", "statement", "candidate"]
    key: Name
    operation: ops.Operation
    inputs: tuple[Name, ...]
    value: Number
    dimension: Dimension


def _expression(execution: Execution) -> tuple[ops.Operation, tuple[str, ...]]:
    """Map just the forms with an independent positions-1 compatibility check."""
    if (execution.method_version, execution.evaluator_version) != (
        "local-expression/1", "agent-calc/1",
    ):
        raise ValueError("unsupported expression profile")
    bindings = {b.name: b.source for b in execution.inputs}
    try:
        root = ast.parse(execution.expression.strip(), mode="eval").body
    except (SyntaxError, RecursionError) as exc:
        raise ValueError("unsupported position expression") from exc
    if execution.operation is not None and not (
        isinstance(root, ast.BinOp) and isinstance(root.op, ast.Sub)
    ):
        raise ValueError("variance requires ordered subtraction")

    def terms(node: ast.expr) -> tuple[str, ...]:
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
            return terms(node.left) + terms(node.right)
        if isinstance(node, ast.Name) and node.id in bindings:
            return (bindings[node.id],)
        raise ValueError("unsupported position expression")

    if isinstance(root, ast.BinOp) and isinstance(root.op, ast.Sub | ast.Div):
        if not isinstance(root.left, ast.Name) or not isinstance(root.right, ast.Name):
            raise ValueError("unsupported compound operation")
        operation = "ratio" if isinstance(root.op, ast.Div) else execution.operation or "difference"
        return operation, terms(root.left) + terms(root.right)
    inputs = terms(root)
    return ("value" if len(inputs) == 1 else "sum"), inputs


class PositionProof(Record):
    """Evidence bound to the original turn. It never grants access to replay."""

    origin: Origin
    assignment: Assignment
    policy: ops.Policy
    dictionary: frozenset[Unit]
    inputs: tuple[Input, ...]
    rank_inputs: tuple[Input, ...]
    traversals: tuple[Traversal, ...]
    scope_sha256: Digest
    edits: tuple[ops.Edit, ...]
    # Preserve actual statement order and roles, even for equal operands.
    statements: tuple[tuple[Name, Name, Name, Name | None], ...]
    method_version: Literal["position-arithmetic/1"] = "position-arithmetic/1"
    evaluator_version: Literal["position-exact/1"] = "position-exact/1"
    checks: tuple[Check, ...] = ()

    @field_serializer("policy")
    def _policy_data(self, policy: ops.Policy) -> dict:
        # Flatten the set of (operation, Dimension) pairs as arrays. A native
        # set cannot contain dictionaries when dumping the enclosing journal.
        return policy.model_dump(mode="json")

    def validate_report(self, report: Report, version: Version) -> None:
        if self.derive(report) != self.checks:
            raise ValueError("saved position checks changed")
        if report.plan.rankings:
            self._rankings(report, version)

    def _rankings(self, report: Report, version: Version) -> None:
        """The actual search includes the observations beyond the model's limit."""
        by_position = {f.source.reference: f for f in version.facts}
        checks = {c.key: c for c in self.checks if c.target in {"source", "candidate"}}
        items = {}
        for item in (*self.inputs, *self.rank_inputs):
            point = item.point
            original, _ = _project(point, Reference(
                publication=self.assignment.key, position_id=point.position_id,
                binding_id=point.primary.value,
            ))
            items[original.source.reference] = item, original.source
        used = set()
        for ranking in accepted_rankings(report):
            ranking.check(version)
            citations = []
            for ref in ranking.scope:
                if ref not in items or ref not in by_position:
                    raise ValueError("missing original ranking observation")
                item, source = items[ref]
                fact = by_position[ref]
                if fact.source != source or base_value(
                    fact, publication=self.origin.publication,
                ) != checks[item.key].value:
                    raise ValueError("ranking observation changed")
                if ranking.complete and not ranking.explicit and item.coverage.state != "complete":
                    raise ValueError("unproven ranking scope")
                citations.append(verify_position(
                    item.saved(self.assignment), item.resolved,
                    dictionaries={self.assignment.producer_version: self.dictionary},
                ))
                used.add(item.key)
            ops.check_ranking(tuple(citations), self.policy)
        if any(i.key not in used for i in self.rank_inputs):
            raise ValueError("unrelated ranking observation")

    def derive(self, report: Report) -> tuple[Check, ...]:
        pin = self.assignment
        route = pin.route
        check_origin(pin, self.origin)
        if (
            report.plan.origin != self.origin
            or self.policy.producer_version != pin.producer_version
        ):
            raise ValueError("wrong position proof origin")
        if self.statements != tuple((d.key, d.left, d.operation, d.right) for d in report.accepted):
            raise ValueError("position statements changed")
        if tuple(i.key for i in self.inputs) != tuple(link.key for link in report.links):
            raise ValueError("position links changed")
        if self.scope_sha256 != scope_digest(self.traversals, report.plan.rankings):
            raise ValueError("original scope changed")
        items = (*self.inputs, *self.rank_inputs)
        if self.rank_inputs and not report.plan.rankings:
            raise ValueError("missing ranking operation")
        scopes = {s.selection: s for s in self.traversals}
        if len(scopes) != len(self.traversals) or scopes.keys() != {i.selection for i in items}:
            raise ValueError("wrong original traversal")
        for scope in self.traversals:
            scope.validate_members()
        for item in items:
            scope = scopes[item.selection]
            if item.coverage != scope.coverage or _member(item.point) not in scope.members:
                raise ValueError("wrong position traversal")
        old = {i.key: i.saved(pin) for i in items}
        fresh = {i.key: i.resolved for i in items}
        targets = {s.ref for s in old.values()}
        if len(targets) != len(items) or any(
            edit.ref not in targets or edit.author != route.user_id or edit.space != "raw"
            for edit in self.edits
        ):
            raise ValueError("ambiguous input or unexpected edit")
        checks = []

        def check(
            target: str, key: str, operation: ops.Operation, keys: tuple[str, ...],
        ) -> Decimal:
            if any(k not in old for k in keys):
                raise ValueError("unsupported compound operation")
            saved = tuple(old[k] for k in keys)
            refs = tuple(s.ref for s in saved)
            request = ops.Request(
                execution_id=key, scenario_version=str(self.origin.version),
                method_version=self.method_version, evaluator_version=self.evaluator_version,
                policy_version=self.policy.version, operation=operation, refs=refs,
                edits=tuple(e for e in self.edits if e.ref in refs),
            )
            result = ops.evaluate(
                request, saved=saved, resolved=tuple(fresh[k] for k in keys),
                policy=self.policy, dictionaries={pin.producer_version: self.dictionary},
            )
            checks.append(Check(
                target=target, key=key, operation=operation, inputs=keys,
                value=result.value, dimension=result.dimension,
            ))
            return result.value

        for link, item in zip(report.links, self.inputs, strict=True):
            value = check("source", link.key, "value", (link.key,))
            point = item.point
            original, label = _project(point, Reference(
                publication=pin.key, position_id=point.position_id, binding_id=point.primary.value,
            ))
            fact = link.citation.evidence.fact
            if (
                fact.source != original.source or link.citation.label != label
                or base_value(fact, publication=self.origin.publication) != value
            ):
                raise ValueError("position, citation or scenario value mismatch")

        for item in self.rank_inputs:
            check("candidate", item.key, "value", (item.key,))

        executions = {e.execution_id: e for e in report.plan.executions}
        for calc in report.calculations:
            operation, inputs = _expression(executions[calc.execution_id])
            value = check("calculation", calc.execution_id, operation, inputs)
            if value != calc.result:
                raise ValueError("position calculation mismatch")

        claims = {c.key: c for c in report.plan.claims}
        for draft in report.accepted:
            if claims[draft.key].require_full_scope:
                raise ValueError("unproven catalogue scope")
            if draft.right is not None:
                delta = check("statement", draft.key, "difference", (draft.left, draft.right))
                if draft.operation == "difference":
                    if draft.value != delta:
                        raise ValueError("position difference mismatch")
                elif draft.holds != satisfies(delta, draft.operation, Decimal(0)):
                    raise ValueError("position comparison mismatch")
        return tuple(checks)
