"""Render only checked data. Free-form financial commentary is outside this contract."""

import ast
from decimal import Decimal

from finance_context_agent.agent.domain import Display, Reply, Request, Selection
from finance_context_agent.agent.verify.arithmetic import base_value
from finance_context_agent.agent.verify.claims import Draft, Report
from finance_context_agent.agent.verify.obligations import coverage
from finance_context_agent.agent.verify.question import direct_positions, literal_scope

_DIRECTION = {"higher": "выше", "lower": "ниже", "equal": "равны"}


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


def render(report: Report, *, request: Request | None = None) -> Reply:
    labels = {}
    amounts = {}
    for link in report.links:
        fact = link.citation.evidence.fact
        pos = fact.source
        labels[link.key] = f"{link.citation.label} ({pos.sheet}!{pos.cell}, {pos.period})"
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
    if current and report.accepted:
        sources = {link.key: link.citation.evidence.fact.source for link in report.links}
        points = [sources[c.left] for c in report.accepted
                  if c.operation == "value" and c.left in sources]
        shown = tuple(p.period for p in points)
        if (len(points) == len(report.accepted) and len({p.row_key for p in points}) == 1
                and len(set(shown)) == len(shown)):
            display = Display(
                selection=Selection(version=report.plan.origin.version, periods=shown),
                shown=shown, last_row=points[0].row_key,
            )
    gaps = tuple(
        f"{i if current else d.key}: {reason}" for i, d in enumerate(report.decisions, 1)
        for reason in (*d.binding, *d.value, *d.coverage)
    )
    if report.plan.stopped:
        gaps += (report.plan.stopped,)
        lines.append("Частичный ответ. Не все условия подтверждены.")
        if report.plan.selection_check:
            if report.plan.selection_check.blocked:
                lines.append("Для части результатов не подтверждён выбор исходных данных.")
            for issue in report.plan.selection_check.missing:
                limitation = f"{issue.sheet}!{issue.cell} — {issue.reason}."
                gaps += (limitation,)
                lines.append(limitation)
            if request and not report.plan.selection_check.missing:
                count = literal_scope(request.question).count
                points = direct_positions(report.plan)
                if count and points and len(set(points)) < count:
                    lines.append("Показана одна из двух запрошенных позиций. "
                                 "Вторую не удалось подтвердить в этом ответе.")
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
