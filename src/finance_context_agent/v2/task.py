"""Turn-scoped, checkpointable obligations. Proposals never establish source metadata."""

from __future__ import annotations

import re

from .tools.data_contract import Gap, Subject, norm
from .tools.period_scope import matches_period


def initial_task(state, job: str) -> dict:
    prior = state.get("task") or {}
    previous = state.get("preceding_prompt") or {}
    # An independently phrased request can start a new subject during a pause.
    # A bare period, sheet or other slot answer must retain the old obligations.
    new_request = re.match(
        r"^(?:покажи|найди|рассчитай|проверь|show|find|calculate|check)\s+",
        norm(state["question"]),
    )
    if (
        previous
        and not new_request
        and prior.get("job") == job
        and prior.get("question") == previous.get("question")
        and prior.get("awaiting")
    ):
        # A short response can supply missing dimensions. Never copy prior values or refs.
        return {
            "job": job,
            "question": state["question"],
            "parent": prior["turn"],
            "turn": state["turn_id"],
            "parts": prior.get("parts") or [{"quote": prior["question"]}],
            "reads": [],
        }
    return {"turn": state["turn_id"], "job": job, "question": state["question"], "reads": []}


def accept_task(task: dict, proposed: list[Subject] | None, question: str) -> dict:
    if not proposed:
        return task
    if task.get("reads") and not task.get("parts"):
        raise Gap("task_already_started")
    parts = [p.model_dump(exclude_none=True, exclude_defaults=True) for p in proposed]
    if "".join(p.quote for p in proposed).strip() != question.strip():
        # Quotes may omit blanks at a part boundary, never words or punctuation.
        if " ".join(" ".join(p.quote for p in proposed).split()) != " ".join(question.split()):
            raise Gap("task_quotes_do_not_cover_question")
    if task.get("parts") and parts != task["parts"]:
        if not task.get("parent") or task.get("reads") or len(task["parts"]) != len(parts):
            raise Gap("task_changed_during_turn")
        for old, part in zip(task["parts"], parts, strict=True):
            for field, value in old.items():
                if field != "quote" and part.get(field, value) != value:
                    raise Gap("clarification_changed_existing_constraint")
                part[field] = value
        return {**task, "parts": parts}
    return {**task, "parts": parts, "parent": None}


def subject_for(task, args, row, question) -> tuple[int, dict]:
    parts = task.get("parts") or [{"quote": question}]
    if args.part is None and len(parts) > 1:
        raise Gap("Для строки нужен номер части поручения")
    index = args.part or 1
    if index > len(parts):
        raise Gap("Часть поручения не найдена")
    part = dict(parts[index - 1])
    for key in ("sheet", "label"):
        if part.get(key) and norm(part[key]) != norm(row.get(key)):
            raise Gap("Источник не соответствует предмету поручения")
    if task.get("parent") and task.get("parts"):
        part["quote"] = part["quote"].rstrip(".!? ") + " " + question
    # Explicitly scoped period bans still apply if a planner omits those fields.
    return index, with_restrictions(part)


def with_restrictions(part: dict) -> dict:
    part = dict(part)
    for field, pattern in (
        ("forbidden_inputs", r"\b(?:не используй\w*|не включай\w* в расчет|do not use)\s+"),
        ("excluded_outputs", r"\b(?:не выводи\w*|не показывай\w*|do not show)\s+"),
    ):
        extra = re.findall(pattern + r"(\d{4}(?:[qк][1-4]|-\d\d-\d\d)?)\b", norm(part["quote"]))
        if extra:
            part[field] = list(dict.fromkeys([*part.get(field, []), *extra]))
    return part


def restricted(periods: list, source: dict) -> bool:
    return any(matches_period(p, source) for p in periods)


def check_answer(task, parts, facts) -> None:
    """A direct result cannot be reassigned to a different question fragment."""
    goals = task.get("parts") or []
    if not goals:
        return
    for item in parts.parts:
        for ref in item.refs:
            fact = facts[ref]
            if not fact.get("direct_read"):
                continue
            n = fact.get("part")
            if not n or n > len(goals):
                raise ValueError("unscoped_read")
            goal = goals[n - 1]
            if len(goals) > 1 and norm(item.quote) != norm(goal["quote"]):
                raise ValueError("wrong_task_part")
            if any(restricted(goal.get("excluded_outputs", []), c) for c in fact["citations"]):
                raise ValueError("excluded_output")


def after_read(task: dict, out: dict) -> dict:
    reads = list(task.get("reads", []))
    data = out.get("data") or {}
    for group in data.get("rows", [data]):
        if coverage := group.get("coverage"):
            reads.append(coverage)
    return {**task, "reads": reads}
