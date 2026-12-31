"""Per-turn references for observations and calculations on an authorized snapshot."""

from __future__ import annotations

from typing import Any

from finance_context_agent.agent.analysis import calculate_for_turn
from finance_context_agent.agent.domain import Calculation, Evidence, Position, Request
from finance_context_agent.agent.memory.checkpoint import AnalysisTurn
from finance_context_agent.agent.memory.scenario import State, Version
from finance_context_agent.agent.tools.book import Book, Reading
from finance_context_agent.agent.tools.calculate import EVALUATOR_VERSION
from finance_context_agent.agent.verify import question
from finance_context_agent.agent.verify.arithmetic import base_value
from finance_context_agent.agent.verify.claims import (
    Binding,
    Claim,
    Draft,
    Execution,
    Plan,
    Report,
    Revision,
    RevisionReason,
    Source,
    verify_claims,
)
from finance_context_agent.agent.verify.evidence import Citation, cite
from finance_context_agent.agent.verify.obligations import check_plan, prepare_selection

# This identifies a user-turn expression, never an approved bank methodology.
_LOCAL_METHOD = "local-expression/1"


class Investigation:
    def __init__(
        self, turn: AnalysisTurn, request: Request, book: Book, version: Version,
        *, state: State | None = None,
    ):
        self.state = state
        self.turn = turn
        self.original = request
        self.request = request
        self.book = book
        self.version = version
        self._positions: dict[Position, str] = {}
        self.sources: dict[str, Source] = {}
        self.citations: dict[str, Citation] = {}
        self.executions: dict[str, Execution] = {}
        self.calculations: dict[str, Calculation] = {}
        self.plan: Plan | None = None
        self._rejected_proposal = False
        self.disputed = False
        self._accepted: dict[str, Draft] = {}
        self.submission: tuple[Draft, ...] = ()
        self._partial: tuple[Request, Plan, dict[str, str]] | None = None
        self._scope: dict[str, tuple[bool, bool]] = {}

    def reselect(self, request: Request) -> None:
        """Keep evidence handles from this turn but never reuse approval of another plan."""
        if self.plan:
            self._scope.update({
                c.key: (c.require_full_scope, c.cross_period) for c in self.plan.claims
            })
            if not self.disputed and self.accepted:
                self._partial = self.request, self.plan, {d.key: d.key for d in self.accepted}
        # Ordinals can move when an omitted result is inserted. Match by
        # obligation (including exact references, role and periods) instead.
        moved = question.retained_keys(
            self.request, request, tuple(self.sources.values()), self.book,
        )
        self._scope = {moved.get(k, k): scope for k, scope in self._scope.items()}
        if self._partial:
            previous, plan, keys = self._partial
            if request.excluded_rows != previous.excluded_rows:
                self._partial = None
            else:
                self._partial = previous, plan, {
                    moved[k]: keys[k] for k in self._accepted if k in moved
                }
        self._accepted = {
            moved[k]: d.model_copy(update={"key": moved[k]})
            for k, d in self._accepted.items() if self._partial and k in moved
        }
        self.request = request
        self.plan = None
        self._rejected_proposal = False
        self.disputed = False
        self.submission = ()

    def retain_partial(self) -> None:
        """If no new plan arrived, recheck undisputed drafts against their original plan."""
        if self._partial and self.plan is None and self.accepted:
            self.request, self.plan, keys = self._partial
            self.submission = tuple(
                d.model_copy(update={"key": keys[d.key]}) for d in self.accepted
            )
            self._accepted = {d.key: d for d in self.submission}

    def _register(self, item: Evidence) -> dict[str, Any]:
        pos = item.fact.source
        amount = base_value(item.fact)
        if pos not in self._positions:
            citation = cite(self.book, self.version, item)
            key = f"s{len(self.sources) + 1}"
            self.sources[key] = Source(key=key, position=pos, label=citation.label)
            self.citations[key] = citation
            self._positions[pos] = key
        key = self._positions[pos]
        return {
            "id": key, "label": self.sources[key].label, "position": pos.model_dump(mode="json"),
            "stored_value": str(item.fact.value), "value": str(amount), "unit": pos.unit,
        }

    def observe(self, reading: Reading) -> dict[str, Any]:
        points = []
        gaps = list(reading.gaps)
        for item in reading.evidence:
            try:
                points.append(self._register(item))
            except ValueError as exc:
                gaps.append(str(exc))
        return {"observations": points, "gaps": gaps}

    async def calculate(
        self, expression: str, bindings: dict[str, str], expected_periods: dict[str, str] | None,
    ) -> dict[str, Any]:
        if not bindings or any(ref not in self.sources for ref in bindings.values()):
            raise ValueError("bind each name to an observation from read_rows or rank_rows")
        inputs = tuple(Binding(name=k, source=v) for k, v in sorted(bindings.items()))
        positions = {b.name: self.sources[b.source].position for b in inputs}
        periods = {name: pos.period for name, pos in positions.items()}
        if len(set(periods.values())) > 1 and not expected_periods:
            raise ValueError("explicit periods required")
        if expected_periods is not None and periods != expected_periods:
            raise ValueError("unexpected operand period")
        expression = expression.strip()
        for record in self.executions.values():
            if (record.expression, record.inputs) == (expression, inputs):
                calc = self.calculations[record.execution_id]
                break
        else:
            invocation = Execution(
                execution_id=f"c{len(self.executions) + 1}", expression=expression,
                method_version=_LOCAL_METHOD, evaluator_version=EVALUATOR_VERSION, inputs=inputs,
            )
            calc = await calculate_for_turn(
                self.turn, self.original, self.book, version=self.version.number,
                expression=invocation.expression, execution_id=invocation.execution_id,
                method_version=invocation.method_version, expected_periods=expected_periods,
                positions={name: (pos.row_key, pos.period) for name, pos in positions.items()},
            )
            self.executions[invocation.execution_id] = invocation
            self.calculations[invocation.execution_id] = calc
        return {
            "id": calc.execution_id, "value": str(calc.result), "unit": calc.unit,
            "inputs": sorted(bindings.values()),
        }

    def bind(
        self, claims: tuple[Claim, ...], *, revision: int | None = None,
        reason: RevisionReason | None = None,
    ) -> None:
        """Keep the request fixed. Revisions replace a proposal, never a committed report."""
        old = self.plan
        for c in claims:
            if (c.key in self._scope
                    and self._scope[c.key] != (c.require_full_scope, c.cross_period)):
                raise ValueError("retain the original coverage and period conditions")
        if old and revision is None and old.claims == claims:
            if self.disputed:
                raise ValueError("unresolved change of plan; revise_claims or stop")
            return
        if old:
            # A rejected alternate hypothesis cannot invalidate the first
            # checked plan before a single draft exists. Once any draft has
            # been submitted the normal withdrawal rules always apply.
            if self.original == self.request or self.submission:
                self.disputed = True
            if revision is None or reason is None:
                raise ValueError("commitment already recorded; use revise_claims with all keys")
            if revision != len(old.revisions) + 1:
                raise ValueError("stale revision")
            revised = {c.key: c for c in claims}
            for c in old.claims:
                new = revised.get(c.key)
                if (not new or new.operation != c.operation or new.gaps != c.gaps
                        or new.require_full_scope != c.require_full_scope
                        or new.cross_period != c.cross_period):
                    raise ValueError("retain every obligation and its operation and scope")
            if any(
                {c.key: c for c in rev.claims} == revised
                for rev in (*old.revisions, old)
            ):
                raise ValueError("repeated plan")
        elif revision is not None and not (self._rejected_proposal and revision == 1):
            raise ValueError("call plan_claims first")
        refs = {s for c in claims for s in (c.left, c.right) if s is not None}
        if refs - self.sources.keys() - self.executions.keys():
            raise ValueError("unknown reference for this turn")
        if any((c.operation == "value") != (c.right is None) for c in claims):
            raise ValueError("a comparison or difference needs two references, a value one")
        previous = ()
        if old and reason:
            previous = (*old.revisions, Revision(
                reason=reason, claims=old.claims, sources=old.sources, executions=old.executions,
            ))
        runs = tuple(e for k, e in self.executions.items() if k in refs)
        refs.update(b.source for e in runs for b in e.inputs)
        proposal = Plan(
            origin=self.turn.origin(self.original, self.version), claims=claims,
            sources=tuple(s for k, s in self.sources.items() if k in refs), executions=runs,
            revisions=previous, render_version=2,
        )
        # A rejected initial hypothesis is never publishable. The next
        # proposal can still be sent as a correction of that first attempt.
        self._rejected_proposal = old is None
        if self.state is not None:
            proposal = prepare_selection(self.request, proposal, self.state, self.book)
        check_plan(self.request, proposal)
        self._rejected_proposal = False
        self.plan = proposal
        self.disputed = False
        retained = self.accepted if self._partial else ()
        self._partial = None
        self._accepted.clear()
        self.submission = ()
        if retained:
            # A moved draft is only a candidate. Recheck references, scope,
            # calculation and proof against this plan before carrying it on.
            self.check(retained)

    def withdraw(self, arguments: object) -> None:
        """An invalid batch cannot validate new data or revive a disputed value."""
        if not self._accepted:
            return
        drafts = arguments.get("drafts") if isinstance(arguments, dict) else None
        if not isinstance(drafts, (list, tuple)):
            self._accepted.clear()
        else:
            for item in drafts:
                key = item.get("key") if isinstance(item, dict) else None
                if isinstance(key, str) and key in self._accepted:
                    try:
                        if Draft.model_validate(item) == self._accepted[key]:
                            continue
                    except ValueError:
                        pass
                    del self._accepted[key]
        self.submission = self.accepted

    def check(self, drafts: tuple[Draft, ...]) -> Report:
        if self.plan is None:
            raise ValueError("call plan_claims before finish")
        if self.disputed:
            raise ValueError("unresolved change of plan; revise_claims or stop")
        if not self.request.requirements:
            # A provisional source may be corrected, but may not be displayed.
            check_plan(self.request, self.plan, final=True)
        allowed = {c.key for c in self.plan.claims}
        if any(d.key not in allowed for d in drafts):
            raise ValueError("unrequested statement")
        # A correction may contain only the disputed part. Recheck the resulting
        # whole answer now so a complete repair never needs another model call.
        keys = {d.key for d in drafts}
        drafts += tuple(d for d in self.accepted if d.key not in keys)
        report = verify_claims(
            self.plan, book=self.book, version=self.version, citations=self.citations,
            calculations=tuple(self.calculations.values()), drafts=drafts,
        )
        # Omitted keys were carried forward above. Explicitly disputed keys must
        # lose their previous acceptance, even if the next action is a stop.
        self._accepted = {item.key: item for item in report.accepted}
        self.submission = drafts
        return report

    @property
    def accepted(self) -> tuple[Draft, ...]:
        return tuple(self._accepted.values())
