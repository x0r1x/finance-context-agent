"""Fold an ordered ledger into snapshots. Only roots and edits go to storage."""

from __future__ import annotations

import operator
from dataclasses import dataclass, field

from pydantic import model_validator

from finance_context_agent.agent.domain import (
    Amend,
    Display,
    Evidence,
    Fact,
    FactReference,
    Fork,
    Name,
    Navigate,
    Open,
    Predicate,
    Publication,
    Ranking,
    Record,
    Reply,
    Request,
    Selection,
    fact_index,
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

    @model_validator(mode="after")
    def check_points(self) -> Version:
        fact_index(self.publication, self.facts, original=self.parent is None)
        return self

    def resolve(self, reference: FactReference) -> Fact:
        if (not isinstance(reference, FactReference)
                or reference.publication != self.publication.key):
            raise ValueError("wrong publication reference")
        matches = [f for f in self.facts if f.source.reference == reference]
        if len(matches) != 1:
            raise ValueError("missing or ambiguous point in snapshot")
        return matches[0]

    def point(
        self, row_key: str, period: str, reference: FactReference | None = None,
    ) -> Fact:
        candidates = (self.resolve(reference),) if reference is not None else self.facts
        matches = [
            f for f in candidates if (f.source.row_key, f.source.period) == (row_key, period)
        ]
        if len(matches) > 1:
            raise ValueError("ambiguous point, supply an explicit reference")
        if not matches:
            raise ValueError("point outside snapshot")
        return matches[0]

    def _ordered(self, references: tuple[FactReference, ...]) -> tuple[Fact, ...]:
        if len(references) != len(set(references)):
            raise ValueError("duplicate selection reference")
        index = fact_index(self.publication, self.facts, original=False)
        if any(ref not in index for ref in references):
            raise ValueError("selection outside snapshot")
        return tuple(index[ref] for ref in references)

    def explicit(self, references: tuple[FactReference, ...]) -> Selection:
        """An explicit list carries no inferred predicate."""
        if not references or self.publication.key is None:
            raise ValueError("expected bound positions")
        return Selection(
            version=self.number, references=references,
            periods=tuple(f.source.period for f in self._ordered(references)),
        )

    def reuse(self, selection: Selection) -> tuple[Fact, ...]:
        """Keep original membership and order, using the values of this version."""
        if self.publication.key is None or (not selection.references and not selection.scope):
            raise ValueError("missing position references")
        if any(ref.publication != self.publication.key for ref in selection.scope):
            raise ValueError("wrong selection publication")
        if selection.ranking and selection.ranking.selection() != selection:
            raise ValueError("wrong ranking selection")
        facts = self._ordered(selection.references)
        if tuple(f.source.period for f in facts) != selection.periods:
            raise ValueError("wrong selection periods")
        return facts

    def reselect(self, selection: Selection) -> Selection:
        if selection.ranking:
            if selection.ranking.selection() != selection:
                raise ValueError("wrong ranking selection")
            return self.rerank(selection.ranking).selection()
        if not selection.predicate:
            raise ValueError("explicit list, supply a selection condition")
        current = self.select(selection.predicate)
        if current.scope != selection.scope:
            raise ValueError("selection scope changed")
        return current

    def rerank(self, ranking: Ranking) -> Ranking:
        """Re-evaluate the original domain, including candidates outside the tool limit."""
        facts = self._ordered(ranking.scope)
        positions = [f.source for f in facts]
        keys = tuple(p.row_key for p in positions)
        if (set(keys) != set(ranking.row_keys) or any(p.period != ranking.period for p in positions)
                or tuple((p.sheet, p.cell) for p in positions) != ranking.addresses
                or not ranking.explicit and keys != ranking.row_keys):
            raise ValueError("wrong ranking filter")
        if ranking.complete or not ranking.explicit:
            members = {
                f.source.reference for f in self.facts
                if f.source.row_key in ranking.row_keys and f.source.period == ranking.period
            }
            if members != set(ranking.scope):
                raise ValueError("ranking scope changed")
        measures = {p.comparison_key for p in positions}
        if len(measures) != 1 or None in measures:
            raise ValueError("incompatible ranking candidates")
        ordered = sorted(facts, key=lambda f: f.value, reverse=ranking.descending)
        limit = ranking.limit
        return ranking.model_copy(update={
            "version": self.number,
            "ordered": tuple(f.source.reference for f in ordered),
            "split_tie": limit < len(ordered) and ordered[limit - 1].value == ordered[limit].value,
        })

    def select(self, rule: Predicate) -> Selection:
        compare = {"lt": operator.lt, "le": operator.le, "eq": operator.eq,
                   "ge": operator.ge, "gt": operator.gt}[rule.comparison]
        row = self._ordered(rule.references) if rule.references else tuple(
            f for f in self.facts if f.source.row_key == rule.row_key
        )
        if not rule.references and len({f.source.sheet for f in row}) > 1:
            raise ValueError("ambiguous row, supply explicit references")
        expected = rule.row_key, rule.unit, rule.scale
        if not row or any(
            (f.source.row_key, f.source.unit, f.source.scale) != expected
            for f in row
        ):
            raise ValueError("incompatible selection")
        selected = tuple(f.source for f in row if compare(f.value, rule.threshold))
        return Selection(
            version=self.number, predicate=rule,
            periods=tuple(p.period for p in selected),
            references=tuple(p.reference for p in selected if p.reference),
            scope=tuple(f.source.reference for f in row if f.source.reference),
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
        if (not self.display or type(ordinal) is not int
                or not 1 <= ordinal <= len(self.display.shown)):
            raise ValueError("no such displayed period")
        version = self.version(self.displayed_at)
        if version.publication.key is not None:
            if not self.display.shown_references:
                raise ValueError("unknown display order")
            return version.resolve(self.display.shown_references[ordinal - 1])
        period = self.display.shown[ordinal - 1]
        return version.point(self.display.last_row, period)

    def _create(self, branch: str, publication: Publication, facts: tuple[Fact, ...],
                *, new_branch: bool) -> None:
        if new_branch and any(v.branch == branch for v in self.versions.values()):
            raise Conflict("branch already exists")
        if not facts:
            raise ValueError("empty snapshot")
        version = Version(
            number=self.revision, parent=self.active, branch=branch,
            first=self.revision if new_branch else self.current.first,
            publication=publication, facts=facts,
        )
        self.versions[version.number] = version
        self.active = self.viewed = version.number

    def _amend(self, edit: Amend) -> None:
        parent = self.current
        changes = {c.source.key: c for c in edit.changes}
        if len(changes) != len(edit.changes):
            raise ValueError("duplicate change")
        facts = tuple(
            changes.pop(f.source.key).apply(f) if f.source.key in changes else f
            for f in parent.facts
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
        if (selected.predicate or selected.ranking) and origin.reselect(selected) != selected:
            raise ValueError("wrong selection")
        if target.publication.key is not None:
            if not selected.predicate and not selected.ranking and selected.scope:
                raise ValueError("unexpected predicate scope")
            original = origin.reuse(selected)
            current = target.reuse(selected)
            if tuple(f.source for f in current) != tuple(f.source for f in original):
                raise ValueError("changed selection source")
            displayed = view.shown_references
            if view.comparisons:
                if selected.predicate or selected.ranking or view.hidden_references:
                    raise ValueError("inconsistent display of separate comparisons")
                for result in view.comparisons:
                    result.ranking.check(origin)
                    allowed = set(result.ranking.selection().references)
                    if (any(not 1 <= i <= len(displayed) for i in result.lines)
                            or not {displayed[i - 1] for i in result.lines} <= allowed):
                        raise ValueError("display outside ranking")
                if len(displayed) != len(set(displayed)):
                    # One exact quote may also be a ranked result. It has no
                    # filter to run again, even alongside a winning line.
                    ranked = {i for result in view.comparisons for i in result.lines}
                    pairs = {(ref, view.ranking_for(i) if i in ranked else None)
                             for i, ref in enumerate(displayed, 1)}
                    if len(pairs) != len(displayed):
                        raise ValueError("repeated ranking result")
                    displayed = tuple(dict.fromkeys(displayed))
            displayed += view.hidden_references
            if (len(displayed) != len(set(displayed))
                    or not set(displayed).issubset(selected.references)):
                raise ValueError("display outside selection")
            positions = {f.source.reference: f.source for f in current}
            shown = [positions[ref] for ref in view.shown_references]
            if (not shown or tuple(p.period for p in shown) != view.shown
                    or shown[-1].row_key != view.last_row):
                raise ValueError("unknown display order or labels")
        else:
            if (selected.references or selected.scope
                    or view.shown_references or view.hidden_references or view.comparisons):
                raise ValueError("unbound display references")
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
        if version.point(source.row_key, source.period, source.reference) != item.fact:
            raise ValueError("wrong source or value")

    def advance(self, request: Request, reply: Reply, root: tuple[Fact, ...]) -> None:
        self.check_parent(request)
        self.revision += 1
        action = request.action
        if isinstance(action, Open):
            # A new publication may be opened from an existing parent.
            if self.active is not None:
                fact_index(action.publication, root)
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
            groups = {(f.source.sheet, f.source.row_key) for f in facts}
            if action.references:
                requested = parent._ordered(action.references)
                members = {(f.source.sheet, f.source.row_key) for f in requested}
                facts = tuple(f for f in facts if (f.source.sheet, f.source.row_key) in members)
                if set(facts) != set(requested):
                    raise ValueError("incomplete branch rows")
            elif len(groups) > len(rows):
                raise ValueError("ambiguous branch rows, supply explicit references")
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
