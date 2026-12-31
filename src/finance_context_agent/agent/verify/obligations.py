"""Apply the caller's contract and the question's explicit constraints to the evidence."""

from collections import Counter
from typing import Literal

from finance_context_agent.agent.domain import Reply, Request, Requirement
from finance_context_agent.agent.memory.scenario import State
from finance_context_agent.agent.tools.book import Book
from finance_context_agent.agent.verify.arithmetic import operand_names
from finance_context_agent.agent.verify.claims import (
    Execution,
    Plan,
    Report,
    SelectionCheck,
    Source,
)
from finance_context_agent.agent.verify.question import (
    LocatorMismatch,
    check_inputs,
    check_selection,
    direct_positions,
    displayed,
    literal_scope,
    missing_quotes,
    separate_scopes,
)

type Coverage = Literal["unassessed", "unresolved", "partial", "contract_met"]


class QuestionMismatch(ValueError):
    """A structurally sound plan failed the newer check against the user's words."""


def slice_gap(
    request: Request, *, book: Book | None = None, state: State | None = None,
) -> Reply | None:
    """Render a bounded locator, never a model message or an assertion about the whole book.

    Without the original snapshot only the shape of the receipt can be checked.
    Issuing or replaying it also requires the version and its authorized catalogue.
    """
    scope = literal_scope(request.question)
    if "unknown" in scope.units:
        return None
    if (request.action is not None or not (scope.years or scope.cells)
            or len(scope.years) > 1 or len(scope.cells) > 1):
        return None
    if book is not None or state is not None:
        if book is None or state is None:
            return None
        version = state.version(state.viewed)
        if book.publication != version.publication:
            return None
        active = {fact.source for fact in version.facts}
        for row in book.rows:
            for fact in row.facts:
                if fact.source not in active:
                    continue
                try:
                    scope.check(fact.source)
                except ValueError:
                    continue
                return None
    cell = f" для ячейки {scope.cells[0][1]}" if scope.cells else ""
    year = f" за {scope.years[0]} год" if scope.years else ""
    unit = f" в {scope.units[0]}" if len(scope.units) == 1 else ""
    return Reply(
        text=f"В просмотренном срезе нет подтверждения{cell}{year}{unit}.",
        gaps=("unconfirmed_in_slice",),
    )


def _operand_keys(run: Execution) -> tuple[str, ...]:
    """Tools serialize bindings by name. The expression defines operand roles."""
    bindings = {b.name: b.source for b in run.inputs}
    names = operand_names(run.expression)
    if set(names) != bindings.keys() or len(bindings) != len(run.inputs):
        raise ValueError("unresolved expression inputs")
    return tuple(bindings[name] for name in names)


def _proposals(plan: Plan) -> tuple[tuple[str, tuple[Source, ...]], ...]:
    """Resolve the actual tool inputs, including both sides of a binary statement."""
    records = {s.key: s for s in plan.sources}
    runs = {e.execution_id: e for e in plan.executions}
    proposals = []
    for claim in plan.claims:
        keys = []
        for ref in (claim.left, claim.right):
            if ref in runs:
                keys.extend(_operand_keys(runs[ref]))
            elif ref is not None:
                keys.append(ref)
        if not keys or not set(keys) <= records.keys():
            raise ValueError("unresolved inputs")
        if claim.operation == "value":
            kind = "source" if claim.left in records else "calculation"
        else:
            kind = "difference" if claim.operation == "difference" else "comparison"
        proposals.append((kind, tuple(records[k] for k in keys)))
    return tuple(proposals)


def _blocked(request: Request, plan: Plan) -> tuple[str, ...]:
    proposals = _proposals(plan)
    scopes = separate_scopes(request.question, tuple(kind for kind, _ in proposals))
    if not scopes:
        return ()
    blocked = []
    for claim, (_, inputs), scope in zip(plan.claims, proposals, scopes, strict=True):
        try:
            check_inputs(scope, inputs, 0, 1)
        except LocatorMismatch:
            blocked.append(claim.key)
    return tuple(blocked)


def _check_free(request: Request, plan: Plan) -> None:
    """A free proposal does not establish coverage, but may not contradict a locator."""
    proposals = _proposals(plan)
    kinds = tuple(kind for kind, _ in proposals)
    runs = {e.execution_id: e for e in plan.executions}
    for index, (claim, (kind, inputs)) in enumerate(zip(plan.claims, proposals, strict=True)):
        if plan.selection_check and claim.key in plan.selection_check.blocked:
            continue
        comparator = {"<": "lt", "<=": "le", "=": "eq", ">=": "ge", ">": "gt"}.get(claim.operation)
        check_selection(
            request.question, kinds, Requirement(key=claim.key, kind=kind, comparator=comparator),
            inputs, index=index, bound=True, catalogue=plan.sources,
            execution=runs.get(claim.left), free=kind != "source",
        )


def check_display(
    request: Request, plan: Plan, state: State, *, replay: bool = False,
) -> None:
    """Use the state immediately before this receipt, never today's last display."""
    if not plan.selection_check and not replay:
        return
    try:
        prior = displayed(request.question, state)
        if plan.selection_check and plan.selection_check.prior != prior:
            raise ValueError("changed display evidence")
        if prior is not None and (
            direct_positions(plan) != (prior,) or len(plan.claims) != 1
        ):
            raise ValueError("wrong displayed position")
        if not plan.selection_check:
            _check_free(request, plan)
            scope = literal_scope(request.question)
            points = direct_positions(plan)
            if points and scope.incomplete(points) and not plan.stopped:
                raise ValueError("incomplete prior selection")
    except ValueError as exc:
        raise QuestionMismatch(str(exc)) from exc


def prepare_selection(request: Request, plan: Plan, state: State, book: Book) -> Plan:
    """Capture relevant exclusions from this exact, authorized catalogue."""
    points = direct_positions(plan)
    scope = literal_scope(request.question)
    missing = ()
    if points and scope.incomplete(points):
        rows = {p.row_key for p in points}
        # A bare cell can cross row boundaries only if it identifies one
        # location in this catalogue. A usable point can also collide with it.
        cells = Counter(m.cell.upper() for m in book.missing)
        active = {fact.source for fact in state.version(state.viewed).facts}
        cells.update(fact.source.cell.upper() for row in book.rows for fact in row.facts
                     if fact.source in active)
        missing = tuple(
            m for m in book.missing if (
                (not scope.years or m.period is None or m.period in scope.years)
                and (m.row_key in rows if not scope.cells else any(
                    m.cell.upper() == cell and (
                        m.sheet.casefold() == sheet if sheet else cells[cell] == 1
                    )
                    for sheet, cell in scope.cells
                ))
            )
        )
    snapshot = SelectionCheck(
        prior=displayed(request.question, state), missing=missing, blocked=_blocked(request, plan),
    )
    if plan.selection_check is not None and plan.selection_check != snapshot:
        raise QuestionMismatch("selection evidence changed")
    checked = plan.model_copy(update={"selection_check": snapshot})
    check_display(request, checked, state)
    return checked


def check_plan(request: Request, plan: Plan, *, final: bool = False) -> None:
    """Check the same obligations before adopting, publishing or reusing a plan."""
    required = {item.key: item for item in request.requirements}
    if request.requirements and (
        len(required) != len(request.requirements)
        or required.keys() != {c.key for c in plan.claims}
    ):
        raise ValueError("cover every requested key exactly once")
    if plan.selection_check and plan.selection_check.blocked != _blocked(request, plan):
        raise QuestionMismatch("changed operand selection")
    if final and not required and plan.selection_check:
        _check_free(request, plan)
    if not required and not request.excluded_rows:
        return
    records = {s.key: s for s in plan.sources}
    kinds = tuple(item.kind for item in request.requirements)
    mismatch = None
    sources = {s.key: s.position for s in plan.sources}
    runs = {e.execution_id: e for e in plan.executions}
    for index, claim in enumerate(plan.claims):
        inputs = []
        for ref in (claim.left, claim.right):
            if ref is None:
                continue
            if ref in runs:
                inputs.extend(_operand_keys(runs[ref]))
            else:
                inputs.append(ref)
        if not inputs or not set(inputs) <= sources.keys():
            raise ValueError("unresolved source for requested key")
        rows = {sources[key].row_key for key in inputs}
        if rows.intersection(request.excluded_rows):
            raise ValueError("excluded source in requested result")
        if not required:
            continue
        item = required[claim.key]
        try:
            check_selection(
                request.question, kinds, item, tuple(records[k] for k in inputs),
                index=index, execution=runs.get(claim.left), bound=True,
                catalogue=plan.sources, literals=plan.selection_check is not None,
            )
        except LocatorMismatch as exc:
            if not plan.selection_check or claim.key not in plan.selection_check.blocked:
                mismatch = exc
        except ValueError as exc:
            # Finish checking every original obligation first. A changed source,
            # type, period or reference is never a recoverable legacy mismatch.
            mismatch = exc
        if claim.operation == "value":
            kind = "source" if claim.left in sources else "calculation"
        else:
            kind = "difference" if claim.operation == "difference" else "comparison"
        periods = {sources[key].period for key in inputs}
        if item.kind != kind or (item.periods and periods != set(item.periods)):
            raise ValueError("wrong type of result or periods for requested key")
        if item.comparator is not None:
            symbol = {"lt": "<", "le": "<=", "eq": "=", "ge": ">=", "gt": ">"}
            if claim.operation != symbol[item.comparator]:
                raise ValueError("wrong comparison for requested key")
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
    if mismatch is not None:
        raise QuestionMismatch(str(mismatch)) from mismatch
    if final and required and not plan.stopped and missing_quotes(request.question, plan):
        raise QuestionMismatch("an independent part of the question is missing")


def coverage(request: Request, report: Report | None) -> Coverage:
    """Only explicit obligations are testable. Never equate this with understanding prose."""
    if report is None:
        return "unassessed"
    check_plan(request, report.plan, final=True)
    if request.unresolved_conditions or any(not r.source_sets for r in request.requirements):
        return "unresolved"
    if report.plan.stopped or any(d.checked is None for d in report.decisions):
        return "partial"
    return "contract_met" if request.requirements else "unassessed"
