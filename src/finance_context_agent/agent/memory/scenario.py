"""Fold an ordered ledger into snapshots. Only roots and edits go to storage."""

from __future__ import annotations

import operator
from dataclasses import dataclass, field

from finance_context_agent.agent.domain import (
    Amend,
    Display,
    Evidence,
    Fact,
    Fork,
    Name,
    Navigate,
    Open,
    Predicate,
    Publication,
    Record,
    Reply,
    Request,
    Selection,
)
from finance_context_agent.agent.verify.arithmetic import operand_names, verify_calculation


class Conflict(Exception):
    """Stale parent, reused intent or concurrent update."""


class Version(Record):
    number: int
    parent: int | None
    branch: Name
    first: int
    publication: Publication
    facts: tuple[Fact, ...]

    def point(self, row_key: str, period: str) -> Fact:
        for fact in self.facts:
            if (fact.source.row_key, fact.source.period) == (row_key, period):
                return fact
        raise ValueError("point outside snapshot")

    def select(self, rule: Predicate) -> Selection:
        compare = {"lt": operator.lt, "le": operator.le, "eq": operator.eq,
                   "ge": operator.ge, "gt": operator.gt}[rule.comparison]
        row = [f for f in self.facts if f.source.row_key == rule.row_key]
        if not row or any(
            (f.source.unit, f.source.scale) != (rule.unit, rule.scale) for f in row
        ):
            raise ValueError("incompatible selection")
        return Selection(
            version=self.number, predicate=rule,
            periods=tuple(f.source.period for f in row if compare(f.value, rule.threshold)),
        )


@dataclass
class State:
    """Transient projection. Version IDs are turn numbers, not checkpoint IDs."""

    versions: dict[int, Version] = field(default_factory=dict)
    revision: int = 0
    active: int | None = None
    viewed: int | None = None
    display: Display | None = None
    displayed_at: int | None = None

    def version(self, number: int | None) -> Version:
        if number is None or number not in self.versions:
            raise ValueError("unknown scenario version")
        return self.versions[number]

    @property
    def current(self) -> Version:
        return self.version(self.active)

    def check_parent(self, request: Request) -> None:
        if (request.expected_revision, request.parent) != (self.revision, self.active):
            raise Conflict("stale turn or parent")

    def shown_point(self, ordinal: int) -> Fact:
        """One-based reference into the actual presentation, independent of sheet order."""
        if not self.display or not 1 <= ordinal <= len(self.display.shown):
            raise ValueError("no such displayed period")
        period = self.display.shown[ordinal - 1]
        return self.version(self.displayed_at).point(self.display.last_row, period)

    def _create(self, branch: str, publication: Publication, facts: tuple[Fact, ...],
                *, new_branch: bool) -> None:
        if new_branch and any(v.branch == branch for v in self.versions.values()):
            raise Conflict("branch already exists")
        if not facts or len({(f.source.row_key, f.source.period) for f in facts}) != len(facts):
            raise ValueError("empty or ambiguous snapshot")
        version = Version(
            number=self.revision, parent=self.active, branch=branch,
            first=self.revision if new_branch else self.current.first,
            publication=publication, facts=facts,
        )
        self.versions[version.number] = version
        self.active = self.viewed = version.number

    def _amend(self, edit: Amend) -> None:
        parent = self.current
        changes = {c.source: c for c in edit.changes}
        if len(changes) != len(edit.changes):
            raise ValueError("duplicate change")
        facts = tuple(
            changes.pop(f.source).apply(f) if f.source in changes else f for f in parent.facts
        )
        if changes:
            raise ValueError("unknown change operand")
        self._create(edit.new_branch or parent.branch, parent.publication, facts,
                     new_branch=edit.new_branch is not None)

    def _display(self, view: Display) -> None:
        selected = view.selection
        origin = self.version(selected.version)
        target = self.version(self.viewed)
        if origin.publication != target.publication:
            raise ValueError("selection from another publication")
        if not any(f.source.row_key == view.last_row for f in target.facts):
            raise ValueError("unknown displayed row")
        if selected.predicate and origin.select(selected.predicate) != selected:
            raise ValueError("wrong selection")
        for periods in (selected.periods, view.shown):
            if len(periods) != len(set(periods)):
                raise ValueError("duplicate periods")
        if not set(view.shown).issubset(selected.periods):
            raise ValueError("display outside selection")
        for period in selected.periods:
            origin.point(view.last_row, period)
            target.point(view.last_row, period)
        self.display = view
        self.displayed_at = target.number

    def _evidence(self, item: Evidence) -> None:
        source = item.fact.source
        version = self.version(item.version)
        if version.publication != self.version(self.viewed).publication:
            raise ValueError("evidence from another publication")
        if version.point(source.row_key, source.period) != item.fact:
            raise ValueError("wrong source or value")

    def advance(self, request: Request, reply: Reply, root: tuple[Fact, ...]) -> None:
        self.check_parent(request)
        self.revision += 1
        action = request.action
        if isinstance(action, Open):
            self._create(action.branch, action.publication, root, new_branch=True)
            self.display = self.displayed_at = None
        elif root:
            raise ValueError("only opening a publication provides root facts")
        elif isinstance(action, Amend):
            self._amend(action)
        elif isinstance(action, Fork):
            rows = set(action.rows)
            parent = self.current
            facts = tuple(f for f in parent.facts if f.source.row_key in rows)
            if len(rows) != len(action.rows) or {f.source.row_key for f in facts} != rows:
                raise ValueError("unknown or duplicate branch row")
            self._create(action.branch, parent.publication, facts, new_branch=True)
        elif isinstance(action, Navigate):
            target = self.version(action.target)
            self.viewed = target.number
            if action.switch:
                self.active = target.number
            if self.display and self.version(self.displayed_at).publication != target.publication:
                self.display = self.displayed_at = None
        if reply.display is not None:
            self._display(reply.display)
        elif action is None and (reply.evidence or reply.calculations):
            # A composite answer has no unique period order. Do not reuse an older table.
            self.display = self.displayed_at = None
        for item in reply.evidence:
            self._evidence(item)
        for calculation in reply.calculations:
            for operand in calculation.operands:
                self._evidence(operand)
            if calculation.evaluator_version == "calc/1" and calculation.origin is None:
                # Historical pre-tool entries used display units. They cannot certify a claim.
                continue
            selected = self.version(self.viewed)
            origin = calculation.origin
            if origin is not None and (
                origin.version != selected.number or origin.request_key != request.key
                or origin.publication != selected.publication
            ):
                raise ValueError("wrong calculation origin")
            if any(o.version != selected.number for o in calculation.operands):
                raise ValueError("wrong calculation scenario")
            # This only proves arithmetic. A claim also needs the original named bindings.
            names = operand_names(calculation.expression)
            inputs = dict(zip(names, calculation.operands, strict=True))
            verify_calculation(
                calculation, inputs,
                expected_periods={n: e.fact.source.period for n, e in inputs.items()},
            )
