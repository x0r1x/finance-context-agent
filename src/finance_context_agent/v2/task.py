"""Turn-scoped, checkpointable obligations. Proposals never establish source metadata."""

from __future__ import annotations

from .tools.data_contract import Gap, Subject, norm
from .tools.period_scope import matches_period, split_restrictions
from .tools.question_scope import guard_observation, names_sheet
from .tools.selection import check_subject, matches_dimensions


def initial_task(state, job: str) -> dict:
    prior = state.get("task") or {}
    previous = state.get("preceding_prompt") or {}
    if (
        previous
        and prior.get("job") == job
        and prior.get("question") == previous.get("question")
        and prior.get("awaiting")
    ):
        # A short response can supply missing dimensions. Never copy prior values or refs.
        return {
            "job": job,
            "question": state["question"],
            "parent": prior["turn"],
            "slot": prior["awaiting"],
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
        answer = f"на листе «{task['sheet_answer']}»" if task.get("sheet_answer") else question
        part["quote"] = part["quote"].rstrip(".!? ") + " " + answer
    # Explicitly scoped period bans still apply if a planner omits those fields.
    return index, with_restrictions(part)


def with_restrictions(part: dict) -> dict:
    part = dict(part)
    _, limits = split_restrictions(part["quote"])
    for field, extra in limits.items():
        part[field] = list(dict.fromkeys([*part.get(field, []), *extra]))
    return part


def restricted(periods: list, source: dict) -> bool:
    return any(matches_period(p, source) for p in periods)


def _subjects(task, question, source):
    parts = task.get("parts") or [{"quote": question}]
    for part in parts:
        if any(part.get(k) and norm(part[k]) != norm(source.get(k)) for k in ("sheet", "label")):
            continue
        if task.get("parent"):
            reply = question
            if task.get("slot") == "sheet":
                # An old witness already has a published sheet. A bare response
                # must match it literally before reusing that witness.
                sheet = source.get("sheet")
                if sheet and norm(question).strip(' .!?«»"“”') == norm(sheet):
                    reply = f"на листе «{sheet}»"
                elif not sheet or not names_sheet(question, sheet):
                    continue
            part = {**part, "quote": part["quote"].rstrip(".!? ") + " " + reply}
        yield with_restrictions(part)


def _prohibited(task, question, source, field):
    parts = list(_subjects(task, question, source))
    if not parts:
        # An unmatched subject cannot clear a ban on an old or derived reference.
        parts = [with_restrictions({"quote": question}), *(task.get("parts") or [])]
    return any(restricted(p.get(field, []), source) for p in parts)


def _matches_input(source, part, catalog, sheets):
    # Reuse the same longest-title and literal-label checks as a new read.
    # A mismatch rules out this part only, not an independent second part.
    try:
        check_subject(part, source, catalog, sheets=sheets)
    except Gap:
        return False
    return (
        matches_dimensions(source, part)
        and (not part.get("periods") or restricted(part["periods"], source))
        and guard_observation(part["quote"], source)
    )


def check_inputs(task, question, refs, store, catalog, sheets, comparator):
    """Old refs and derived values retain their original sources across turns."""
    for ref in refs:
        item = store["obs"].get(ref)
        if item:
            for source in item.get("lineage") or [item["citation"]]:
                if _prohibited(task, question, source, "forbidden_inputs"):
                    raise Gap("Источник запрещён для текущего расчёта")
                # A cell comparator has two different subjects. The operator checks
                # the exact left and right phrases, including the threshold address.
                if comparator and not task.get("parts"):
                    continue
                if not any(
                    _matches_input(source, part, catalog, sheets)
                    for part in _subjects(task, question, source)
                ):
                    raise Gap("Источник вне текущего поручения")


def check_answer(task, parts, facts) -> None:
    """A direct result cannot be reassigned to a different question fragment."""
    goals = task.get("parts") or []
    for item in parts.parts:
        for ref in item.refs:
            fact = facts[ref]
            if not fact.get("direct_read"):
                for source in fact.get("citations", []):
                    if _prohibited(task, task.get("question", ""), source, "forbidden_inputs"):
                        raise ValueError("forbidden_input")
                    if _prohibited(task, task.get("question", ""), source, "excluded_outputs"):
                        raise ValueError("excluded_output")
                continue
            if not goals:
                continue
            n = fact.get("part")
            if not n or n > len(goals):
                raise ValueError("unscoped_read")
            goal = goals[n - 1]
            if len(goals) > 1:
                if task.get("parent") and norm(item.quote) == norm(task["question"]):
                    seen = {facts[r].get("part") for r in item.refs}
                    if not item.missing and not all(i in seen for i in range(1, len(goals) + 1)):
                        raise ValueError("missing_resumed_part")
                elif norm(item.quote) != norm(goal["quote"]):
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
