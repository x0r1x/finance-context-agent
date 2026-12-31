"""Render only checked data. Free-form financial commentary is outside this contract."""

import ast
from collections import Counter
from decimal import Decimal

from finance_context_agent.agent.domain import (
    Display,
    DisplayedRanking,
    Reply,
    Request,
    Selection,
)
from finance_context_agent.agent.verify.arithmetic import base_value
from finance_context_agent.agent.verify.claims import Draft, Report
from finance_context_agent.agent.verify.obligations import coverage
from finance_context_agent.agent.verify.selection import direct_request, named_in_request

_DIRECTION = {"higher": "выше", "lower": "ниже", "equal": "равны"}
_ROLE = {"actual": "факт", "plan": "план", "forecast": "прогноз", "other": "прочее"}


def _number(value: Decimal, unit: str, *, signed: bool) -> str:
    text = format(value, "f") if value else "0"
    if "." in text:
        text = text.rstrip("0").rstrip(".")
    if signed and value > 0:
        text = "+" + text
    return text.replace(".", ",") + " " + unit


def _line(item: Draft, labels: dict[str, str], amounts: dict[str, str]) -> str:
    left = labels[item.left]
    if item.value is not None and item.unit:
        amount = _number(item.value, item.unit, signed=item.operation == "difference")
        if item.operation == "value":
            return f"{left} = {amount}"
        if item.direction and item.right:
            return f"{left} − {labels[item.right]} = {amount} ({_DIRECTION[item.direction]})"
    if item.holds is not None and item.right:
        verdict = "да" if item.holds else "нет"
        right = labels[item.right]
        return (
            f"{left} [{amounts[item.left]}] {item.operation} "
            f"{right} [{amounts[item.right]}] — {verdict}"
        )
    raise ValueError("incomplete checked result")


def _expression(expression: str, labels: dict[str, str]) -> str:
    """Use checked references, never display an untrusted variable name."""
    def show(node: ast.expr) -> str:
        if isinstance(node, ast.Name):
            return labels[node.id]
        if isinstance(node, ast.Constant):
            return str(ast.get_source_segment(expression, node))
        if isinstance(node, ast.UnaryOp):
            return ("−" if isinstance(node.op, ast.USub) else "+") + show(node.operand)
        if isinstance(node, ast.BinOp):
            op = {ast.Add: "+", ast.Sub: "−", ast.Mult: "×", ast.Div: "/"}[type(node.op)]
            return f"({show(node.left)} {op} {show(node.right)})"
        raise ValueError("invalid saved formula")

    return show(ast.parse(expression.strip(), mode="eval").body)


def _comparisons(report: Report, request: Request | None) -> tuple[DisplayedRanking, ...]:
    """Keep each verified scope separate even when the same fact won several searches."""
    ranks = tuple(dict.fromkeys(getattr(report.plan, "rankings", ())))
    if not ranks:
        return ()
    sources = {s.key: s.position.reference for s in report.plan.sources}
    inputs_by_key = {s.key: s for s in report.plan.sources}
    required = {r.key: r for r in request.requirements} if request else {}
    claims = {c.key: c for c in report.plan.claims}
    chosen = {}
    direct = set()
    possible = {}
    for index, rank in enumerate(ranks):
        returned = rank.selection().references
        for key in rank.bound_claims or ():
            claim = claims.get(key)
            if (key in chosen or not claim or claim.operation != "value"
                    or sources.get(claim.left) not in returned):
                raise ValueError("invalid ranking binding")
            chosen[key] = index
        if rank.direct_quotes and tuple(k for k, _ in rank.direct_quotes) != rank.direct_claims:
            raise ValueError("inconsistent direct source quotes")
        for key in rank.direct_claims:
            claim = claims.get(key)
            if (rank.bound_claims is None or not claim or claim.operation != "value"
                    or sources.get(claim.left) not in returned):
                raise ValueError("invalid direct source binding")
            direct.add(key)
        for ref in returned:
            possible.setdefault(ref, []).append(index)
    inputs = {run.execution_id: tuple(b.source for b in run.inputs)
              for run in report.plan.executions}
    lines: dict[int, list[int]] = {}
    for ordinal, item in enumerate(report.accepted, 1):
        if item.key in direct:
            matching = [ranks[i] for i in possible[sources[item.left]]]
            if item.key in chosen or any(item.key not in r.direct_claims for r in matching):
                raise ValueError("inconsistent direct source binding")
            if request is None:
                continue
            target = required.get(item.key)
            if not target or target.references != (sources[item.left],):
                raise ValueError("missing direct source requirement")
            source = inputs_by_key[item.left]
            if any(r.direct_quotes for r in matching):
                if (any((item.key, target.source_quote) not in r.direct_quotes for r in matching)
                        or not direct_request(request, target, source, None,
                                              context=report.plan.sources,
                                              separately_ranked=any(
                                                  claims[k].left == item.left for k in chosen
                                              ))):
                    raise ValueError("direct source no longer matches the request")
                continue
            # A historical target alone could have come from the interpreter.
            # Keep all eligible scopes when the original request is inconclusive.
            if named_in_request(request.question, source, quote=request.question,
                                context=report.plan.sources):
                continue
        if item.key in chosen:
            lines.setdefault(chosen[item.key], []).append(ordinal)
            continue
        # Older plans have only fact handles. Never use the last request or
        # the amount to break an ambiguity, including inside a calculation.
        for index in dict.fromkeys(
            index for key in (item.left, item.right) if key
            for operand in inputs.get(key, (key,))
            for index in possible.get(sources.get(operand), ())
        ):
            lines.setdefault(index, []).append(ordinal)
    return tuple(DisplayedRanking(ranking=ranks[i], lines=ids) for i, ids in lines.items())


def _describe(result: DisplayedRanking, lines: list[str], *, common: bool) -> None:
    ranking = result.ranking
    if not common:
        places = ", ".join(map(str, result.lines))
        noun = "строки" if len(result.lines) == 1 else "строк"
        lines.append(f"Выборка для {noun} ответа {places}.")
    if not common or ranking.bound_claims is not None:
        direction = "убыванию" if ranking.descending else "возрастанию"
        lines.append(f"Сортировка по {direction}. Лимит выдачи — {ranking.limit}.")
    addresses = ", ".join(f"{sheet}!{cell}" for sheet, cell in ranking.addresses)
    lines.append(f"Сравнивались только {addresses}.")
    if ranking.split_tie:
        lines.append("При равенстве показаны первые позиции в порядке отбора.")
    if not ranking.complete:
        lines.append("Охват неполный.")


def _presentation(
    report: Report, lines: list[str], *, request: Request | None, historical: bool,
) -> tuple[Display | None, bool]:
    sources = {link.key: link.citation.evidence.fact.source for link in report.links}
    points = [sources[c.left] for c in report.accepted
              if c.operation == "value" and c.left in sources]
    shown = tuple(p.period for p in points)
    refs = tuple(p.reference for p in points if p.reference)
    direct = len(refs) == len(report.accepted)
    if historical:
        # Before ranking IDs only a single common match was disclosed.
        ranks = [r for r in getattr(report.plan, "rankings", ())
                 if set(refs).issubset(r.selection().references)]
        comparisons = ()
        if direct and len(set(refs)) == len(refs) and len(ranks) == 1:
            comparisons = (DisplayedRanking(ranking=ranks[0], lines=range(1, len(refs) + 1)),)
    else:
        comparisons = _comparisons(report, request)
    common = direct and len(comparisons) == 1 and len(comparisons[0].lines) == len(refs)
    covered = Counter(i for result in comparisons for i in result.lines)
    ambiguous = any(count > 1 for count in covered.values())
    for result in comparisons:
        _describe(result, lines, common=common)
    if ambiguous:
        lines.append("Уточните, какую из выборок применить заново.")
    display = None
    # The same fact can be shown once per distinct comparison. The list
    # of facts remains unique. Keep the actual line order separately.
    members = dict(zip(refs, shown, strict=True)) if direct else {}
    unranked = [ref for i, ref in enumerate(refs, 1) if i not in covered]
    if direct and (len(members) == len(refs) or (
        not ambiguous and len(set(unranked)) == len(unranked)
        and all(len({refs[i - 1] for i in r.lines}) == len(r.lines) for r in comparisons)
    )):
        selection = comparisons[0].ranking.selection() if common else Selection(
            version=report.plan.origin.version, periods=tuple(members.values()),
            references=tuple(members),
        )
        display = Display(
            selection=selection,
            shown=shown, shown_references=refs, last_row=points[-1].row_key,
            comparisons=() if common else comparisons,
        )
    elif (not refs and len(points) == len(report.accepted)
            and len({p.row_key for p in points}) == 1 and len(set(shown)) == len(shown)):
        display = Display(
            selection=Selection(version=report.plan.origin.version, periods=shown),
            shown=shown, last_row=points[0].row_key,
        )
    return display, ambiguous


def upgrade_ranked_reply(report: Report, request: Request, reply: Reply) -> Reply:
    """Only an exact original receipt can acquire the missing scope warning."""
    ranks = getattr(report.plan, "rankings", ())
    if any(r.direct_claims and not r.direct_quotes for r in ranks):
        return render(report, request=request) if reply == render(report) else reply
    if not ranks or any(r.bound_claims is not None for r in ranks):
        return reply
    if reply != _render(report, request, historical=True):
        return reply
    return render(report, request=request)


def render(report: Report, *, request: Request | None = None) -> Reply:
    # A proof alone must reproduce the exact pre-binding receipt, including its
    # former display. Only apply today's warnings after checking the request.
    ranks = getattr(report.plan, "rankings", ())
    original = request is None and bool(ranks) and all(r.bound_claims is None for r in ranks)
    return _render(report, request, historical=original)


def _render(report: Report, request: Request | None, *, historical: bool) -> Reply:
    labels = {}
    amounts = {}
    for link in report.links:
        fact = link.citation.evidence.fact
        pos = fact.source
        labels[link.key] = f"{link.citation.label} ({pos.sheet}!{pos.cell}, {pos.period})"
        context = []
        if pos.role_state:
            context.append(_ROLE.get(pos.role, "роль не подтверждена"))
        if pos.scenario:
            context.append(pos.scenario)
        if context:
            labels[link.key] += f" [{', '.join(context)}]"
        amounts[link.key] = _number(base_value(fact), pos.unit, signed=False)
    for calculation in report.calculations:
        key = calculation.execution_id
        labels[key] = key
        if report.plan.render_version == 2:
            execution = next(e for e in report.plan.executions if e.execution_id == key)
            refs = {b.name: labels[b.source] for b in execution.inputs}
            labels[key] = _expression(execution.expression, refs)
        amounts[key] = _number(calculation.result, calculation.unit, signed=False)
    lines = [_line(item, labels, amounts) for item in report.accepted]
    if lines:
        lines.insert(0, f"Версия сценария {report.plan.origin.version}")
    current = report.plan.render_version == 2
    display = None
    ambiguous = False
    if current and report.accepted:
        display, ambiguous = _presentation(report, lines, request=request, historical=historical)
    gaps = tuple(
        f"{i if current else d.key}: {reason}" for i, d in enumerate(report.decisions, 1)
        for reason in (*d.binding, *d.value, *d.coverage)
    )
    if ambiguous:
        gaps += ("ambiguous_ranking",)
    if report.plan.stopped:
        gaps += (report.plan.stopped,)
        lines.append("Частичный ответ. Не все условия подтверждены.")
    if request is not None and coverage(request, report) == "unresolved":
        gaps += ("unconfirmed_request",)
        # Addresses let the caller confirm the candidates without presenting
        # an unbound amount, or making it the next turn's default selection.
        lines = ["Уточните выбор источников. Соответствие вопросу не подтверждено."]
        for link in report.links:
            pos = link.citation.evidence.fact.source
            lines.append(f"{pos.sheet}!{pos.cell} ({pos.period})")
        display = None
    return Reply(
        text="\n".join(lines), gaps=gaps, display=display,
        evidence=tuple(link.citation.evidence for link in report.links),
        calculations=report.calculations,
        operation_ids=tuple(c.execution_id for c in report.calculations),
    )
