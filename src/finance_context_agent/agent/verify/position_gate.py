"""Engine-facing adapter between pinned reads and the offline verifier.

The engine calls this boundary after checking claims, before publishing a turn
and again before replay. A stored receipt never substitutes for a new ID read.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from decimal import Decimal
from types import MappingProxyType
from typing import TYPE_CHECKING

from finance_context_agent.agent.domain import Amend, Fact, Open, Position
from finance_context_agent.agent.positions.reading import Reading, Reference
from finance_context_agent.agent.positions.schema import Position as PublishedPosition
from finance_context_agent.agent.positions.schema import PositionQuery
from finance_context_agent.agent.tools.book import Book
from finance_context_agent.agent.verify.claims import Report
from finance_context_agent.agent.verify.evidence import _point, verify_citation
from finance_context_agent.agent.verify.position_operations import Edit, Policy
from finance_context_agent.agent.verify.position_proof import (
    Input,
    PositionProof,
    capture,
    check_origin,
    project,
)
from finance_context_agent.agent.verify.positions import (
    Dictionaries,
    RawCitation,
    Snapshot,
    verify_position,
    verify_raw,
)

if TYPE_CHECKING:
    from finance_context_agent.agent.memory.history import Journal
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

    async def verify(
        self, report: Report, *, journal: Journal, book: Book, replay: bool = False,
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
        if root.request.action.branch != pin.route.branch:
            raise ValueError("wrong original branch")
        dictionary = self.dictionaries.get(pin.producer_version)
        if dictionary is None or pin.producer_version != self.policy.producer_version:
            raise ValueError("unsupported producer or operation policy")
        if previous and (
            previous.assignment != pin or previous.policy != self.policy
            or previous.dictionary != dictionary
        ):
            raise ValueError("saved assignment or policy changed")

        inputs = []
        catalogue = tuple(f for row in book.rows for f in row.facts)
        sources = {}
        for index, link in enumerate(report.links):
            source = link.citation.evidence.fact.source
            verify_citation(link.citation, book=book, version=version, expected=source)
            if previous is not None:
                item = previous.inputs[index]
                point = item.point
                selection, coverage = item.selection, item.coverage
            else:
                reading, point = self._find(source)
                selection, coverage = reading.selection, reading.coverage
            fresh = await self._resolve(point)
            item = Input(
                key=link.key, selection=selection, coverage=coverage, point=point, resolved=fresh,
            )
            citation = verify_position(item.saved(pin), fresh, dictionaries=self.dictionaries)
            original = _point(root.root, source, "root")
            published = _point(catalogue, source, "catalogue")
            if original != published or original.value != Decimal(citation.raw):
                raise ValueError("published raw value changed")
            sources[source] = citation
            inputs.append(item)

        edits = []
        for turn in path:
            request = turn.request
            if not isinstance(request.action, Amend):
                continue
            for change in request.action.changes:
                if citation := sources.get(change.source):
                    edits.append(Edit(
                        key=request.key, author=pin.route.user_id, ref=citation.ref,
                        dimension=citation.dimension, space="raw", operation=change.operation,
                        before=str(change.before), amount=str(change.amount),
                        after=str(change.after),
                    ))
        proof = PositionProof(
            origin=origin, assignment=pin, policy=self.policy, dictionary=dictionary,
            inputs=tuple(inputs), edits=tuple(edits),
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
