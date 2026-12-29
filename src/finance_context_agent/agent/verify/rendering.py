"""Render only checked data. Free-form financial commentary is outside this contract."""

from decimal import Decimal

from finance_context_agent.agent.domain import Reply
from finance_context_agent.agent.verify.arithmetic import base_value
from finance_context_agent.agent.verify.claims import Draft, Report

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


def render(report: Report) -> Reply:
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
        amounts[key] = _number(calculation.result, calculation.unit, signed=False)
    lines = [_line(item, labels, amounts) for item in report.accepted]
    if lines:
        lines.insert(0, f"Версия сценария {report.plan.origin.version}")
    return Reply(
        text="\n".join(lines),
        gaps=tuple(
            f"{d.key}: {reason}" for d in report.decisions
            for reason in (*d.binding, *d.value, *d.coverage)
        ),
        evidence=tuple(link.citation.evidence for link in report.links),
        calculations=report.calculations,
        operation_ids=tuple(c.execution_id for c in report.calculations),
    )
