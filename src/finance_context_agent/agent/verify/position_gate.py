"""Engine-facing adapter between pinned reads and the offline verifier.

The engine calls this boundary after checking claims, before publishing a turn
and again before replay. A stored receipt never substitutes for a new ID read.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from decimal import Decimal
from types import MappingProxyType
from typing import TYPE_CHECKING

from finance_context_agent.agent.domain import (
    Amend,
    Calculation,
    Fact,
    Open,
    Position,
    Publication,
    Request,
)
from finance_context_agent.agent.positions.reading import Assignment, Reading, Reference
from finance_context_agent.agent.positions.schema import Position as PublishedPosition
from finance_context_agent.agent.positions.schema import PositionQuery
from finance_context_agent.agent.tools.book import Book
from finance_context_agent.agent.verify import position_operations as ops
from finance_context_agent.agent.verify.arithmetic import base_value
from finance_context_agent.agent.verify.claims import Decision, Execution, Report, Source
from finance_context_agent.agent.verify.evidence import _point, verify_citation
from finance_context_agent.agent.verify.position_operations import Edit, Policy
from finance_context_agent.agent.verify.position_proof import (
    Input,
    PositionProof,
    Traversal,
    _expression,
    accepted_rankings,
    capture,
    check_origin,
    check_publication,
    project,
    scope_digest,
)
from finance_context_agent.agent.verify.positions import (
    Citation,
    Dictionaries,
    RawCitation,
    Snapshot,
    inspect_position,
    verify_position,
    verify_raw,
)

if TYPE_CHECKING:
    from finance_context_agent.agent.memory.history import Journal, Turn
    from finance_context_agent.agent.memory.scenario import State, Version
    from finance_context_agent.agent.positions.transport import PinnedPositions


def _lineage(journal: Journal, state: State, version: Version):
    """Follow parent links, stopping at the original open, not at a later fork."""
    path = []
    while True:
        turn = journal.turns[version.number - 1]
        if isinstance(turn.request.action, Open):
            return turn, reversed(path)
        path.append(turn)
        version = state.version(version.parent)


def _edits(
    path: Iterable[Turn], sources: Mapping[Position, Citation], author: str,
) -> tuple[Edit, ...]:
    edits = []
    for turn in path:
        request = turn.request
        if not isinstance(request.action, Amend):
            continue
        for change in request.action.changes:
            if citation := sources.get(change.source):
                edits.append(Edit(
                    key=request.key, author=author, ref=citation.ref,
                    dimension=citation.dimension, space="raw", operation=change.operation,
                    before=str(change.before), amount=str(change.amount), after=str(change.after),
                ))
    return tuple(edits)


def _points(items: Iterable[PublishedPosition]) -> dict[str, PublishedPosition]:
    by_id = {}
    cells = {}
    for point in items:
        old = by_id.setdefault(point.position_id, point)
        if old is not point and old.identity() != point.identity():
            raise ValueError("saved position evidence changed")
        cell = point.sheet, point.cell
        if cells.setdefault(cell, point.position_id) != point.position_id:
            raise ValueError("physical position changed")
    return by_id


def _partial(report: Report, errors: dict[str, str]) -> Report:
    """Keep the original obligations, and only links for independently accepted claims."""
    if not errors:
        return report
    decisions = tuple(
        Decision(key=d.key, binding=(errors[d.key],)) if d.key in errors else d
        for d in report.decisions
    )
    used = {
        ref for d in decisions if d.checked
        for ref in (d.checked.left, d.checked.right) if ref is not None
    }
    calculations = tuple(c for c in report.calculations if c.execution_id in used)
    used.update(
        b.source for run in report.plan.executions if run.execution_id in used for b in run.inputs
    )
    return report.model_copy(update={
        "decisions": decisions, "calculations": calculations,
        "links": tuple(link for link in report.links if link.key in used),
    })


@dataclass(frozen=True)
class PositionGate:
    reader: PinnedPositions
    readings: tuple[Reading, ...]
    dictionaries: Dictionaries = field(kw_only=True)
    policy: Policy = field(kw_only=True)

    def __post_init__(self) -> None:
        if any(r.assignment != self.reader.assignment for r in self.readings):
            raise ValueError("reading outside pinned assignment")
        object.__setattr__(self, "dictionaries", MappingProxyType(dict(self.dictionaries)))

    def checkpoints(self) -> tuple[PublishedPosition, ...]:
        """Physical observations at Open. Query order is not display order."""
        return tuple(_points(p for r in self.readings for p in r.positions).values())

    def check_points(self, points: tuple[PublishedPosition, ...]) -> None:
        prior = _points(points)
        current = self.checkpoints()
        if len(prior) != len(points) or set(prior) != {p.position_id for p in current}:
            raise ValueError("pinned position set changed")
        _points((*points, *current))

    def check_history(self, journal: Journal) -> None:
        """Compare before sending a fresh reading to a model, including after restart."""
        pin = self.reader.assignment
        current = self.checkpoints()
        scopes = {r.selection: Traversal.from_reading(r) for r in self.readings}
        prior = []
        for turn in journal.turns:
            if not turn.verification:
                continue
            proof = turn.verification.position_proof
            if proof and proof.assignment.key == pin.key:
                if proof.assignment.producer_version != pin.producer_version:
                    raise ValueError("position producer changed")
                for scope in proof.traversals:
                    if scope.selection in scopes and scopes[scope.selection] != scope:
                        raise ValueError("saved traversal changed")
                prior.extend(item.point for item in (*proof.inputs, *proof.rank_inputs))
        _points((*prior, *current))

    def _preview(
        self, key: str, operation: ops.Operation, sources: tuple[Position, ...],
        version: int, journal: Journal | None,
    ) -> ops.Result:
        pin = self.reader.assignment
        saved = []
        citations = {}
        for source in sources:
            _, point = self._find(source)
            snapshot = capture(pin, point, point.selected().binding_id)
            saved.append(snapshot)
            citations[source] = inspect_position(snapshot, dictionaries=self.dictionaries)
            if ("value", citations[source].dimension) not in self.policy.supported:
                raise ValueError("unsupported_operation")
        edits = ()
        if journal is not None:
            state = journal.restore()
            _, path = _lineage(journal, state, state.version(version))
            edits = _edits(path, citations, pin.route.user_id)
        request = ops.Request(
            execution_id=key, scenario_version=str(version), method_version="position-arithmetic/1",
            evaluator_version="position-exact/1", policy_version=self.policy.version,
            operation=operation, refs=tuple(s.ref for s in saved), edits=edits,
        )
        return ops.preview(
            request, saved=tuple(saved), policy=self.policy, dictionaries=self.dictionaries,
        )

    def check_calculation(
        self, execution: Execution, sources: Mapping[str, Source], calculation: Calculation,
        *, journal: Journal | None = None,
    ) -> None:
        """Reject unavailable methodologies and inexact arithmetic before showing a tool result."""
        operation, keys = _expression(execution)
        if (
            (execution.execution_id, execution.expression, execution.method_version,
             execution.evaluator_version) != (
                calculation.execution_id, calculation.expression, calculation.method_version,
                calculation.evaluator_version,
            )
            or any(k not in sources for k in keys)
        ):
            raise ValueError("position execution mismatch")
        operands = tuple(sources[k].position for k in keys)
        if operands != tuple(e.fact.source for e in calculation.operands):
            raise ValueError("operand_order_or_source")
        version = calculation.operands[0].version
        if calculation.origin is None:
            raise ValueError("missing calculation origin")
        check_origin(self.reader.assignment, calculation.origin)
        if calculation.origin.version != version or any(
            e.version != version for e in calculation.operands
        ):
            raise ValueError("wrong scenario version")
        result = self._preview(execution.execution_id, operation, operands, version, journal)
        unit = "ratio" if operation == "ratio" else operands[0].unit
        if result.value != calculation.result or unit != calculation.unit or any(
            base_value(e.fact, publication=calculation.origin.publication) != operand.base
            for e, operand in zip(calculation.operands, result.operands, strict=True)
        ):
            raise ValueError("position calculation mismatch")

    def preview(self, report: Report, journal: Journal) -> Report:
        """Give operation-level feedback while there is still time to correct a draft."""
        check_origin(self.reader.assignment, report.plan.origin)
        sources = {s.key: s for s in report.plan.sources}
        runs = {e.execution_id: e for e in report.plan.executions}
        failures = {}
        if report.plan.rankings:
            version = journal.restore().version(report.plan.origin.version)
            by_ref = {f.source.reference: f.source for f in version.facts}
            for ranking in accepted_rankings(report):
                ranking.check(version)
                citations = []
                for ref in ranking.scope:
                    reading, point = self._find(by_ref[ref])
                    if ranking.complete and not ranking.explicit:
                        if reading.coverage.state != "complete":
                            raise ValueError("unproven ranking scope")
                    saved = capture(reading.assignment, point, ref.binding_id)
                    citations.append(inspect_position(saved, dictionaries=self.dictionaries))
                try:
                    ops.check_ranking(tuple(citations), self.policy)
                except ValueError as exc:
                    selected = ranking.selection().references
                    for key, source in sources.items():
                        if source.position.reference in selected:
                            failures[key] = str(exc)
        for calc in report.calculations:
            run = runs[calc.execution_id]
            reasons = (failures[b.source] for b in run.inputs if b.source in failures)
            if error := next(reasons, None):
                failures[calc.execution_id] = error
                continue
            try:
                self.check_calculation(run, sources, calc, journal=journal)
            except ValueError as exc:
                failures[calc.execution_id] = str(exc)
        errors = {}
        for draft in report.accepted:
            if draft.left in failures or draft.right in failures:
                errors[draft.key] = failures.get(draft.left) or failures[draft.right]
            elif draft.right is not None:
                try:
                    if draft.left not in sources or draft.right not in sources:
                        raise ValueError("unsupported compound operation")
                    self._preview(
                        draft.key, "difference",
                        (sources[draft.left].position, sources[draft.right].position),
                        report.plan.origin.version, journal,
                    )
                except ValueError as exc:
                    errors[draft.key] = str(exc)
        return _partial(report, errors)

    def project(self, reading: Reading, ref: Reference) -> tuple[Fact, str]:
        if reading.assignment != self.reader.assignment:
            raise ValueError("reading outside pinned assignment")
        if reading.publication.producer_version != self.policy.producer_version:
            raise ValueError("unsupported producer")
        return project(reading, ref, dictionaries=self.dictionaries)

    async def _resolve(self, point: PublishedPosition, *, physical: bool = False) -> Snapshot:
        query = PositionQuery(position_id=point.position_id)
        fresh = await self.reader.read(query, expected_position=point)
        if fresh.assignment != self.reader.assignment or fresh.selection != query:
            raise ValueError("wrong ID read")
        ref = fresh.reference(point.position_id, physical=physical)
        return capture(fresh.assignment, fresh.resolve(ref), ref.binding_id)

    async def raw(self, reading: Reading, ref: Reference) -> RawCitation:
        """Quote a literal in raw space, even if its owner or measure is unproven."""
        await self.reader.authorize()
        if reading.assignment != self.reader.assignment or ref.binding_id is not None:
            raise ValueError("expected a physical reference in this assignment")
        point = reading.resolve(ref)
        saved = capture(reading.assignment, point, None)
        result = verify_raw(saved, await self._resolve(point, physical=True))
        await self.reader.authorize()
        return result

    def _find(self, source: Position) -> tuple[Reading, PublishedPosition]:
        # Do not use (row, period) or the amount, even for pre-migration models.
        expected = getattr(source, "reference", None)
        for reading in self.readings:
            for point in reading.positions:
                if expected and point.position_id != expected.position_id:
                    continue
                if (point.sheet, point.cell) != (source.sheet, source.cell):
                    continue
                if point.primary.value not in point.matched:
                    continue
                ref = reading.reference(point.position_id)
                if self.project(reading, ref)[0].source != source:
                    raise ValueError("wrong projected position")
                return reading, point
        raise ValueError("missing original position selection")

    def check_opening(
        self, request: Request, state: State, journal: Journal,
        pins: Mapping[Publication, Assignment],
    ) -> None:
        """Check the registry lineage independently of names chosen for scenarios.

        A refresh is final in the registry. A declined preview advances its cursor
        without changing the scenario. Only actual cancellations can bridge a gap.
        Never use decisions made after the opening under verification.
        """
        pin = self.reader.assignment
        action = request.action
        if (not isinstance(action, Open) or request.expected_revision > len(journal.turns)
                or pins.get(action.publication, pin) != pin):
            raise ValueError("missing publication intent")
        check_publication(pin, action.publication)
        if request.parent is None:
            if action.branch != pin.route.branch:
                raise ValueError("wrong original branch")
            return

        parent = state.version(request.parent)
        root, _ = _lineage(journal, state, parent)

        def recorded(turn: Turn) -> Assignment:
            opened = turn.request.action
            if not isinstance(opened, Open):
                raise ValueError("missing registry intent")
            # Older checkpoints require a fresh reader for the exact publication.
            loaded = pins.get(opened.publication)
            saved = getattr(turn, "opening_pin", None)
            prior = saved or loaded
            if (prior is None or loaded is not None and loaded != prior
                    or prior.route != pin.route or prior.endpoint_sha256 != pin.endpoint_sha256):
                raise ValueError("wrong registry parent")
            check_publication(prior, opened.publication)
            return prior

        start = recorded(root)
        if start.publication_id == pin.publication_id or pin.revision <= start.revision:
            raise ValueError("not a successor")
        cursor = start
        for turn in journal.turns[root.request.expected_revision + 1:request.expected_revision]:
            prior = turn.request
            if not isinstance(prior.action, Open):
                continue
            if turn.status != "cancelled":
                raise ValueError("superseded registry parent")
            if (prior.parent is None
                    or state.version(prior.parent).publication != parent.publication):
                raise ValueError("wrong cancellation parent")
            declined = recorded(turn)
            if declined == cursor and cursor != start:
                continue  # A new intent may decline the same still-active pin.
            if declined.revision != cursor.revision + 1:
                raise ValueError("out-of-order cancelled publication")
            cursor = declined
        if pin != cursor and pin.revision != cursor.revision + 1:
            raise ValueError("unconfirmed registry gap")

    async def verify(
        self, report: Report, *, journal: Journal, book: Book, replay: bool = False,
        pins: Mapping[Publication, Assignment] | None = None,
    ) -> Report:
        await self.reader.authorize()
        pin = self.reader.assignment
        origin = report.plan.origin
        check_origin(pin, origin)
        state = journal.restore()
        version = state.version(origin.version)
        previous = report.position_proof
        if replay:
            if previous is None or not any(t.verification == report for t in journal.turns):
                raise ValueError("no matching verified turn")
        elif previous is not None or state.viewed != version.number:
            raise ValueError("wrong proposal or scenario")
        if (
            version.publication != origin.publication or book.publication != version.publication
            or origin.publication.schema_version != "positions-1"
        ):
            raise ValueError("wrong book or publication")
        root, path = _lineage(journal, state, version)
        if getattr(root, "opening_pin", None) not in (None, pin):
            raise ValueError("wrong recorded assignment")
        self.check_opening(root.request, state, journal, pins or {})
        dictionary = self.dictionaries.get(pin.producer_version)
        if dictionary is None or pin.producer_version != self.policy.producer_version:
            raise ValueError("unsupported producer or operation policy")
        if previous and (
            previous.assignment != pin or previous.policy != self.policy
            or previous.dictionary != dictionary
        ):
            raise ValueError("saved assignment or policy changed")

        self.check_history(journal)
        if historic := getattr(root, "root_positions", ()):
            if replay and not self.readings:
                _points((*historic, *(i.point for i in (*previous.inputs, *previous.rank_inputs))))
            else:
                self.check_points(historic)
        if not previous:
            proposed = self.preview(report, journal)
            if report.accepted and not proposed.accepted:
                failed = next(d for d in proposed.decisions if d.key == report.accepted[0].key)
                raise ValueError(failed.binding[0])
            report = proposed

        inputs = []
        catalogue = tuple(f for row in book.rows for f in row.facts)
        sources = {}
        selected = {}
        for link in report.links:
            source = link.citation.evidence.fact.source
            verify_citation(link.citation, book=book, version=version, expected=source)
            selected[link.key] = source
        if report.plan.rankings:
            by_ref = {f.source.reference: f.source for f in version.facts}
            seen = {p.reference for p in selected.values()}
            for ranking in accepted_rankings(report):
                ranking.check(version)
                for ref in ranking.scope:
                    if ref not in seen:
                        key = f"candidate:{len(selected)}"
                        if key in selected or ref not in by_ref:
                            raise ValueError("invalid ranking reference")
                        selected[key] = by_ref[ref]
                        seen.add(ref)
        traversals = {}
        prior = (*previous.inputs, *previous.rank_inputs) if previous else ()
        if previous and tuple(i.key for i in prior) != tuple(selected):
            raise ValueError("changed candidate order")
        for index, (key, source) in enumerate(selected.items()):
            if previous is not None:
                item = prior[index]
                point = item.point
                selection, coverage = item.selection, item.coverage
            else:
                reading, point = self._find(source)
                selection, coverage = reading.selection, reading.coverage
                if selection not in traversals:
                    traversals[selection] = Traversal.from_reading(reading)
            fresh = await self._resolve(point)
            item = Input(
                key=key, selection=selection, coverage=coverage, point=point, resolved=fresh,
            )
            citation = verify_position(item.saved(pin), fresh, dictionaries=self.dictionaries)
            original = _point(root.root, source, "root")
            published = _point(catalogue, source, "catalogue")
            if original != published or original.value != Decimal(citation.raw):
                raise ValueError("published raw value changed")
            sources[source] = citation
            inputs.append(item)

        scope = previous.traversals if previous else tuple(traversals.values())
        count = len(report.links)
        proof = PositionProof(
            origin=origin, assignment=pin, policy=self.policy, dictionary=dictionary,
            inputs=tuple(inputs[:count]), rank_inputs=tuple(inputs[count:]),
            edits=_edits(path, sources, pin.route.user_id), traversals=scope,
            scope_sha256=scope_digest(scope, report.plan.rankings),
            statements=tuple((d.key, d.left, d.operation, d.right) for d in report.accepted),
        )
        proof = proof.model_copy(update={"checks": proof.derive(report)})
        if previous is not None:
            if (previous.edits, previous.checks) != (proof.edits, proof.checks):
                raise ValueError("saved edits or operation checks changed")
        else:
            report = report.model_copy(update={"position_proof": proof})
        report.validate_saved(version)
        await self.reader.authorize()
        return report
