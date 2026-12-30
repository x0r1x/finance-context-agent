"""Apply the caller's contract to the proposed evidence, without interpreting prose."""

from typing import Literal

from finance_context_agent.agent.domain import Request
from finance_context_agent.agent.verify.arithmetic import operand_names
from finance_context_agent.agent.verify.claims import Plan, Report

type Coverage = Literal["unassessed", "unresolved", "partial", "contract_met"]


def check_plan(request: Request, plan: Plan) -> None:
    """Check the same obligations before adopting, publishing or reusing a plan."""
    required = {item.key: item for item in request.requirements}
    if request.requirements and (
        len(required) != len(request.requirements)
        or required.keys() != {c.key for c in plan.claims}
    ):
        raise ValueError("cover every requested key exactly once")
    if not required and not request.excluded_rows:
        return
    sources = {s.key: s.position for s in plan.sources}
    runs = {e.execution_id: e for e in plan.executions}
    for claim in plan.claims:
        inputs = set()
        for ref in (claim.left, claim.right):
            if ref is None:
                continue
            if ref in runs:
                inputs.update(b.source for b in runs[ref].inputs)
            else:
                inputs.add(ref)
        if not inputs or not inputs <= sources.keys():
            raise ValueError("unresolved source for requested key")
        rows = {sources[key].row_key for key in inputs}
        if rows.intersection(request.excluded_rows):
            raise ValueError("excluded source in requested result")
        if not required:
            continue
        item = required[claim.key]
        if claim.operation == "value":
            kind = "source" if claim.left in sources else "calculation"
        else:
            kind = "difference" if claim.operation == "difference" else "comparison"
        periods = {sources[key].period for key in inputs}
        if item.kind != kind or (item.periods and periods != set(item.periods)):
            raise ValueError("wrong type of result or periods for requested key")
        if (role := getattr(item, "role", None)) is not None:
            source = sources.get(claim.left)
            if (
                kind != "source" or getattr(source, "role_state", None) != "confirmed"
                or getattr(source, "role", None) != role
            ):
                raise ValueError("unconfirmed or wrong source role for requested key")
        if item.comparator is not None:
            symbol = {"lt": "<", "le": "<=", "eq": "=", "ge": ">=", "gt": ">"}
            if claim.operation != symbol[item.comparator]:
                raise ValueError("wrong comparison for requested key")
        if expected := getattr(item, "references", ()):
            # Input bindings are stored alphabetically. The expression defines
            # roles and order, including for two identical amounts in one year.
            ordered_inputs = []
            for ref in (claim.left, claim.right):
                if ref is None:
                    continue
                if ref in runs:
                    execution = runs[ref]
                    named = {b.name: b.source for b in execution.inputs}
                    names = operand_names(execution.expression)
                    if set(names) != named.keys():
                        raise ValueError("unresolved expression inputs")
                    ordered_inputs.extend(named[n] for n in names)
                else:
                    ordered_inputs.append(ref)
            if tuple(sources[k].reference for k in ordered_inputs) != expected:
                raise ValueError("wrong position references for requested key")
        if not item.source_sets:
            continue
        if claim.right is None:
            if not any(rows == set(option) for option in item.source_sets):
                raise ValueError("wrong source set for requested key")
            continue
        # A union of the operands cannot prove a direction. An expression
        # on either side requires a richer role contract than two row IDs.
        if claim.left not in sources or claim.right not in sources:
            raise ValueError("explicit operand roles required")
        left, right = sources[claim.left], sources[claim.right]
        ordered = (left.row_key, right.row_key)
        if left.row_key == right.row_key and len(periods) > 1 and not item.periods:
            raise ValueError("ordered periods required for the same source")
        single = (left.row_key,) if left.row_key == right.row_key else None
        if ordered not in item.source_sets and single not in item.source_sets:
            raise ValueError("wrong operand roles for requested key")
        if len(item.periods) > 1 and item.periods != (left.period, right.period):
            raise ValueError("wrong operand periods for requested key")


def _resolved_filters(request: Request, report: Report) -> bool:
    """A row filter establishes an exact choice only with one proven candidate."""
    if report.plan.origin.publication.schema_version != "positions-1":
        return True
    proof = report.position_proof
    obligations = {r.key: r for r in request.requirements}
    runs = {e.execution_id: e for e in report.plan.executions}
    for draft in report.accepted:
        item = obligations.get(draft.key)
        if item is None or getattr(item, "references", ()):
            continue
        # Neither a unique row nor its year specifies whether an observed
        # actual, budget or forecast is the requested interpretation.
        if item.kind == "source" and getattr(item, "role", None) is None:
            return False
        if not proof:
            return False
        for ref in (draft.left, draft.right):
            if ref is None:
                continue
            keys = (b.source for b in runs[ref].inputs) if ref in runs else (ref,)
            for key in keys:
                source = next((i for i in proof.inputs if i.key == key), None)
                if not source:
                    return False
                period = source.point.selected().period_id.value if item.periods else None
                if not any(
                    s.selection == source.selection and s.unambiguous(period)
                    for s in proof.traversals
                ):
                    return False
    return True


def coverage(request: Request, report: Report | None) -> Coverage:
    """Only explicit obligations are testable. Never equate this with understanding prose."""
    if report is None:
        return "unassessed"
    check_plan(request, report.plan)
    if request.unresolved_conditions or not _resolved_filters(request, report) or any(
        not (r.source_sets or getattr(r, "references", ())) for r in request.requirements
    ):
        return "unresolved"
    if report.plan.stopped or any(d.checked is None for d in report.decisions):
        return "partial"
    return "contract_met" if request.requirements else "unassessed"
