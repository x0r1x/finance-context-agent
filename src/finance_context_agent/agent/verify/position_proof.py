"""Offline replay of a positional receipt. Only accepted links are retained."""

from __future__ import annotations

import ast
from decimal import Decimal
from typing import TYPE_CHECKING, Literal

from pydantic import field_serializer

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
)
from finance_context_agent.session import dialog_key

if TYPE_CHECKING:
    from finance_context_agent.agent.verify.claims import Execution, Report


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
    extra = {"reference": ref.model_dump()} if "reference" in Position.model_fields else {}
    source = Position(
        sheet=point.sheet, cell=point.cell, row_key=binding.row_key.value,
        period=binding.period_id.value, owner=binding.owner_id.value, axis=binding.axis_id.value,
        unit=unit, scale=measure.storage_multiplier.value, basis=binding.basis.value or "", **extra,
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
    pub = origin.publication
    if (
        origin.dialog_id != dialog_key(route.client, route.user_id, route.thread)
        or (pub.publisher, pub.job_id, pub.publication_id, pub.schema_version)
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


class Check(Record):
    target: Literal["source", "calculation", "statement"]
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
    root = ast.parse(execution.expression.strip(), mode="eval").body

    def terms(node: ast.expr) -> tuple[str, ...]:
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
            return terms(node.left) + terms(node.right)
        if isinstance(node, ast.Name) and node.id in bindings:
            return (bindings[node.id],)
        raise ValueError("unsupported position expression")

    if isinstance(root, ast.BinOp) and isinstance(root.op, ast.Sub | ast.Div):
        if not isinstance(root.left, ast.Name) or not isinstance(root.right, ast.Name):
            raise ValueError("unsupported compound operation")
        operation = "ratio" if isinstance(root.op, ast.Div) else "difference"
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

    def validate_report(self, report: Report) -> None:
        if self.derive(report) != self.checks:
            raise ValueError("saved position checks changed")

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
        old = {i.key: i.saved(pin) for i in self.inputs}
        fresh = {i.key: i.resolved for i in self.inputs}
        targets = {s.ref for s in old.values()}
        if len(targets) != len(self.inputs) or any(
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
