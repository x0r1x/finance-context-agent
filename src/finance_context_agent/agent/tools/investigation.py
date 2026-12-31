"""Per-turn references for observations and calculations on an authorized snapshot."""

from __future__ import annotations

from typing import Any, Literal

from finance_context_agent.agent.analysis import calculate_for_turn
from finance_context_agent.agent.domain import Calculation, Evidence, FactKey, Ranking, Request
from finance_context_agent.agent.memory.checkpoint import AnalysisTurn
from finance_context_agent.agent.memory.scenario import Version
from finance_context_agent.agent.tools.book import Book, Reading
from finance_context_agent.agent.tools.calculate import EVALUATOR_VERSION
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
from finance_context_agent.agent.verify.obligations import check_plan
from finance_context_agent.agent.verify.selection import direct_request, named_in_request

# This identifies a user-turn expression, never an approved bank methodology.
_LOCAL_METHOD = "local-expression/1"


class Investigation:
    def __init__(self, turn: AnalysisTurn, request: Request, book: Book, version: Version):
        self.turn = turn
        self.request = request
        self.book = book
        self.version = version
        self._positions: dict[FactKey, str] = {}
        self.sources: dict[str, Source] = {}
        self.citations: dict[str, Citation] = {}
        self.executions: dict[str, Execution] = {}
        self.calculations: dict[str, Calculation] = {}
        self._refusals: dict[str, str] = {}
        self._rankings: list[Ranking] = []
        self._direct_reads: set[str] = set()
        self._bound_rankings: dict[str, int] = {}
        self.plan: Plan | None = None
        self._rejected_proposal = False
        self.disputed = False
        self._accepted: dict[str, Draft] = {}
        self.submission: tuple[Draft, ...] = ()

    def _register(self, item: Evidence) -> dict[str, Any]:
        pos = item.fact.source
        amount = base_value(item.fact)
        if pos.key not in self._positions:
            citation = cite(self.book, self.version, item)
            key = f"s{len(self.sources) + 1}"
            self.sources[key] = Source(key=key, position=pos, label=citation.label)
            self.citations[key] = citation
            self._positions[pos.key] = key
        key = self._positions[pos.key]
        if self.citations[key].evidence != item:
            raise ValueError("observation changed for an existing reference")
        visible = pos.model_dump(
            mode="json", exclude={"reference": {"publication"}}, exclude_none=True,
        )
        return {
            "id": key, "label": self.sources[key].label, "position": visible,
            "stored_value": str(item.fact.value), "value": str(amount), "unit": pos.unit,
        }

    def observe(self, reading: Reading) -> dict[str, Any]:
        points = []
        gaps = list(reading.gaps)
        if reading.ranking:
            reading.ranking.check(self.version)
            if tuple(item.fact.source.reference for item in reading.evidence) != (
                reading.ranking.selection().references
            ):
                raise ValueError("ranking result does not match reading")
            self._rankings.append(reading.ranking)
        for item in reading.evidence:
            try:
                point = self._register(item)
                points.append(point)
                if not reading.ranking:
                    self._direct_reads.add(point["id"])
            except ValueError as exc:
                gaps.append(str(exc))
        answer = {"observations": points, "gaps": gaps}
        if ranking := reading.ranking:
            answer["ranking"] = {
                "id": len(self._rankings),
                "candidates": len(ranking.scope), "complete_for_filter": ranking.complete,
                "ties": ranking.ties, "limited": ranking.limit < len(ranking.scope),
                "split_tie": ranking.split_tie,
            }
        return answer

    async def calculate(
        self, expression: str, bindings: dict[str, str], expected_periods: dict[str, str] | None,
        operation: Literal["actual_minus_plan"] | None = None,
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
            if (record.expression, record.inputs, getattr(record, "operation", None)) == (
                expression, inputs, operation
            ):
                if record.execution_id in self._refusals:
                    raise ValueError(self._refusals[record.execution_id])
                calc = self.calculations[record.execution_id]
                break
        else:
            check = getattr(self.turn, "check_calculation", None)
            if operation and ("operation" not in Execution.model_fields or not check
                              or not self.version.publication.key):
                raise ValueError("unsupported calculation method")
            invocation = Execution(
                execution_id=f"c{len(self.executions) + 1}", expression=expression,
                method_version=_LOCAL_METHOD, evaluator_version=EVALUATOR_VERSION, inputs=inputs,
                **({"operation": operation} if operation else {}),
            )
            calc = await calculate_for_turn(
                self.turn, self.request, self.book, version=self.version.number,
                expression=invocation.expression, execution_id=invocation.execution_id,
                method_version=invocation.method_version, expected_periods=expected_periods,
                positions={name: pos.key for name, pos in positions.items()},
            )
            self.executions[invocation.execution_id] = invocation
            if check:
                try:
                    check(invocation, self.sources, calc)
                except ValueError as exc:
                    # Keep a failed handle (never its amount) for a mixed plan. Its
                    # absent calculation blocks just the dependent statements.
                    reason = f"{invocation.execution_id}: {exc}"
                    self._refusals[invocation.execution_id] = reason
                    raise ValueError(reason) from exc
            self.calculations[invocation.execution_id] = calc
        return {
            "id": calc.execution_id, "value": str(calc.result), "unit": calc.unit,
            "inputs": sorted(bindings.values()),
        }

    def bind(
        self, claims: tuple[Claim, ...], *, revision: int | None = None,
        reason: RevisionReason | None = None, ranking_ids: dict[str, int] | None = None,
    ) -> None:
        """Keep the request fixed. Revisions replace a proposal, never a committed report."""
        old = self.plan
        ranking_ids = ranking_ids or {}
        if (old and revision is None and old.claims == claims
                and self._bound_rankings == ranking_ids):
            if self.disputed:
                raise ValueError("unresolved change of plan; revise_claims or stop")
            return
        if old:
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
                        or new.cross_period != c.cross_period
                        or self._bound_rankings.get(c.key) != ranking_ids.get(c.key)):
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
        points = {s.position.reference for k, s in self.sources.items() if k in refs}
        # An s-handle identifies a fact, not which comparison returned it.
        # Bind the chosen result to the claim, retaining all overlapping
        # searches for the verifier, including observations beyond the limit.
        linked: dict[int, list[str]] = {}
        exact = {item.key: item for item in self.request.requirements
                 if item.kind == "source" and item.references}
        ranked = {claim.left for claim in claims if claim.key in ranking_ids}
        direct = {}
        if ranking_ids.keys() - {c.key for c in claims}:
            raise ValueError("ranking without a claim")
        for claim in claims:
            source = self.sources.get(claim.left)
            item = exact.get(claim.key)
            if claim.key not in ranking_ids:
                # Reading a winning value again cannot hide a comparison.
                # There must also be an independent, exact request for it.
                if (source and item and claim.operation == "value"
                        and claim.left in self._direct_reads
                        and item.references == (source.position.reference,)
                        and direct_request(self.request, item, source, self.book,
                                           separately_ranked=claim.left in ranked)):
                    direct[claim.key] = source.position.reference
                continue
            index = ranking_ids[claim.key]
            if type(index) is not int or not 1 <= index <= len(self._rankings):
                raise ValueError("unknown ranking for this turn")
            selected = self._rankings[index - 1].selection()
            if (claim.operation != "value" or not source
                    or source.position.reference not in selected.references):
                raise ValueError("expected a result returned by this ranking")
            if (item and item.references == (source.position.reference,)
                    and named_in_request(self.request.question, source,
                                         quote=item.source_quote or self.request.question,
                                         book=self.book)):
                raise ValueError("ranking contradicts a direct request")
            linked.setdefault(index, []).append(claim.key)
        rankings = []
        for index, rank in enumerate(self._rankings, 1):
            returned = set(rank.selection().references)
            if points.intersection(returned):
                requested = tuple(k for k, ref in direct.items() if ref in returned)
                rankings.append(rank.model_copy(update={
                    "bound_claims": tuple(linked.get(index, ())),
                    "direct_claims": requested,
                    "direct_quotes": tuple((k, exact[k].source_quote) for k in requested),
                }))
        if rankings and "rankings" not in Plan.model_fields:
            raise ValueError("ranking verification unavailable")
        proposal = Plan(
            origin=self.turn.origin(self.request, self.version), claims=claims,
            sources=tuple(s for k, s in self.sources.items() if k in refs), executions=runs,
            revisions=previous, render_version=2,
            **({"rankings": rankings} if rankings else {}),
        )
        # A rejected initial hypothesis is never publishable. The next
        # proposal can still be sent as a correction of that first attempt.
        self._rejected_proposal = old is None
        check_plan(self.request, proposal)
        self._rejected_proposal = False
        self.plan = proposal
        self._bound_rankings = dict(ranking_ids)
        self.disputed = False
        self._accepted.clear()
        self.submission = ()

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
        if preview := getattr(self.turn, "preview", None):
            report = preview(report)
        # Omitted keys were carried forward above. Explicitly disputed keys must
        # lose their previous acceptance, even if the next action is a stop.
        self._accepted = {item.key: item for item in report.accepted}
        self.submission = drafts
        return report

    @property
    def accepted(self) -> tuple[Draft, ...]:
        return tuple(self._accepted.values())
