"""Accept immutable, turn-local requirements before a scoped action can use them."""

import re
from typing import Literal

from pydantic import Field

from .clarification_reply import standalone_title
from .continuation import check_continuation, confirmed_result
from .interpretation import (
    Interpretation,
    _exchanges_inputs,
    check_partition,
    interpret,
    names_published_measure,
    partition_operations,
    window_request,
)
from .part_revision import PeriodEdit, needs_part_edit, revise_period
from .task import accept_task
from .tools.data_contract import Args, Gap, Read, ReadTable, ScopedCompute, Subject, make_ref, norm
from .tools.period_scope import _INPUT_BAN, _YEAR_KEY, matches_period, unresolved_input
from .tools.question_scope import without_titles
from .tools.scope_request import SAME_WINDOW, _canonical
from .tools.scope_select import _ROW_TITLE
from .tools.selection import grounded_label


def unsafe_inputs(requirements):
    """An old checkpoint may contain operation evidence but no input decision."""
    for req in requirements:
        if req.get("blocked_input"):
            return True
        if "blocked_input" not in req:
            text = _ROW_TITLE.sub(" ", without_titles(req.get("quote", "")))
            if _INPUT_BAN.search(text):
                return True
    return False


def input_blocked(question, task=None):
    """Check the whole turn even before an action has supplied parts or a plan."""
    if task and not task.get("open") and task.get("question") == question:
        if accepted := task.get("requirements"):
            return unsafe_inputs(accepted)
    if not _INPUT_BAN.search(norm(question)):
        return False
    return unresolved_input(_ROW_TITLE.sub(" ", without_titles(question)))


class SwapEdit(Args):
    change: Literal["swap"]
    result_ref: str = Field(pattern=r"^calc_[a-f0-9]{24}$")
    revision: str = Field(pattern=r"^req_[a-f0-9]{24}$")
    quote: str = Field(min_length=1, max_length=256)
    occurrence: int = Field(default=1, ge=1, le=2048)


class Interpreted(Args):
    interpretation: Interpretation | None = None
    edit: SwapEdit | PeriodEdit | None = None


def _check_base(ctx, ref):
    # Existence somewhere in storage does not make a handle an approved starting point.
    mem = ctx.state
    data = mem.get("data_v2", {})
    identity = [ctx.client, ctx.user_id, ctx.thread_id, ctx.job_id, mem.get("fcb_etag")]
    active = [*mem.get("scope_focus", []), mem.get("pending_selection") or {}]
    if (
        not identity[-1]
        or data.get("identity", [])[:5] != identity
        or ref not in data.get("scopes", {})
        or not any(ref in (item.get("scope_ref"), item.get("parent_ref")) for item in active)
    ):
        raise Gap("unconfirmed_base_scope")


def _share_point(requirements):
    """One positive date may qualify co-ordinated rows of a single table."""
    if any(r["operations"] or r["horizon"] or r["unresolved"] for r in requirements):
        return
    dated = [r for r in requirements if r["date_count"] or r["conditions"]]
    if len(dated) != 1 or len(dated[0]["conditions"]) != 1:
        return
    [source] = dated
    [point] = source["conditions"]
    if not (
        point.get("implicit")
        and point["action"] == "keep"
        and point.get("unit") == "periods"
        and len(point["value"]) == 1
    ):
        return
    for req in requirements:
        if req is not source:
            # An independently qualified window cannot inherit a sibling's
            # date merely because this version has no executable selector.
            if req["mentions_window"]:
                req["unresolved"] = ["selection"]
                continue
            req.update(
                shared_from=source["part"],
                conditions=source["conditions"],
                params=source["params"],
                explicit=source["explicit"],
                date_count=source["date_count"],
            )


def append_request(task, extra, rows):
    """Add one independently provable observation to a confirmed single-source reply."""
    if len(task["changed"]) != 1 or len(task["parts"]) >= 8:
        raise Gap("ambiguous_extra_scope")
    [target] = task["changed"]
    previous = task["requirements"][target - 1]
    subject = task["parts"][target - 1]
    sheet = subject.get("sheet")
    if not sheet or any(
        subject.get(k) for k in ("phase", "scenario", "report", "perimeter", "basis", "interval")
    ):
        raise Gap("ambiguous_extra_scope")

    # A proposed label must account for the complete subject, including modifiers.
    # Only a single date or an explicit reference to the parent point may be shared.
    entry = interpret(extra.quote, None)
    text = re.sub(r"^(?:и |and )?(?:еще |также |also )?", "", norm(extra.quote))
    request, same = re.subn(
        r"\s+(?:(?:за |в )?тот же (?:год|период)|for (?:that|the same) (?:year|period))[.!?]*$",
        "",
        text,
    )
    if same and entry["conditions"]:
        raise Gap("ambiguous_extra_scope")
    title = standalone_title(request, additional=True)
    label = _canonical(norm(extra.label))
    if not title or _canonical(title) != label or re.search(r"\b(?:и|and)\b", norm(extra.label)):
        raise Gap("unconfirmed_extra_subject")
    for req in (previous, entry):
        if any(
            req.get(key)
            for key in (
                "operations",
                "unresolved",
                "blocked_input",
                "forbidden_inputs",
                "excluded_outputs",
                "horizon",
                "phase",
                "basis",
                "clarified",
                "swap",
                "open_criteria",
            )
        ):
            raise Gap("ambiguous_extra_scope")
    if not entry["conditions"]:
        if entry["mentions_window"] and not same:
            raise Gap("ambiguous_extra_scope")
        # "The same year" now points to this task's part, never an unrelated
        # calendar left in the previous turn's focus.
        entry.pop("link", None)
        entry.update(
            shared_from=target,
            **{k: previous[k] for k in ("conditions", "params", "explicit", "date_count")},
        )
    if len(entry["conditions"]) != 1:
        raise Gap("ambiguous_extra_scope")
    [point] = entry["conditions"]
    if not (
        point.get("implicit")
        and point["action"] == "keep"
        and point.get("unit") == "periods"
        and len(point["value"]) == 1
        and _YEAR_KEY.fullmatch(point["value"][0])
    ):
        raise Gap("ambiguous_extra_scope")
    titles = {
        r["label"] for r in rows if r["sheet"] == sheet and _canonical(norm(r["label"])) == label
    }
    if len(titles) > 1:
        raise Gap("ambiguous_extra_subject")
    number = len(task["parts"]) + 1
    part = Subject(
        quote=extra.quote,
        label=next(iter(titles), extra.label),
        sheet=sheet,
        periods=point["value"],
    )
    start = task["question"].index(extra.quote)
    entry.update(
        part=number,
        source_from=target,
        quote=extra.quote,
        sheet=sheet,
        label=part.label,
        origin={"turn": task["turn"], "start": start, "end": start + len(extra.quote)},
    )
    entry["revision"] = make_ref("req", task["job"], task["turn"], [task["parent"], entry])
    return {
        **task,
        "parts": [*task["parts"], part.model_dump(exclude_none=True, exclude_defaults=True)],
        "requirements": [*task["requirements"], entry],
        "changed": [target, number],
        "reply": {**task["reply"], "added": [number]},
    }


def _swap(ctx, task, entry, edit):
    prior = confirmed_result(ctx.state)
    scope = prior["scope_ref"]
    _check_base(ctx, scope)
    if prior["operation"] != "sub" or entry.get("base_scope", scope) != scope:
        raise Gap("Нужна подтверждённая разность и её исходная выборка", "ambiguous")
    raw = entry["quote"]
    quote, start, end = raw, 0, len(raw)
    if edit:
        quote = edit.quote
        hits = enumerate(re.finditer(re.escape(quote), raw), 1)
        hit = next((m for i, m in hits if i == edit.occurrence), None)
        if (
            not hit
            or not _exchanges_inputs(norm(quote))
            or edit.revision != prior["revision"]
            or edit.result_ref != prior["result_ref"]
        ):
            raise Gap("Не подтверждено основание обмена ролями")
        start, end = hit.span()
    entry.update(
        base_scope=scope,
        operands=[i["period_id"] for i in reversed(prior["inputs"])],
        operand_refs=[i["ref"] for i in reversed(prior["inputs"])],
        edit={
            "change": "swap",
            "turn": task.get("turn"),
            "quote": quote,
            "start": start,
            "end": end,
            "occurrence": edit.occurrence if edit else 1,
            "result_ref": prior["result_ref"],
            "revision": prior["revision"],
        },
    )


def _prior_window(ctx, text, proposal):
    memory = getattr(ctx, "state", {})
    active = memory.get("scope_focus", [])
    if not active or memory.get("pending_selection"):
        return None
    carry = window_request(text)
    if not carry and not SAME_WINDOW.search(without_titles(text)):
        return None
    if len(active) != 1:
        raise Gap("Уточните исходную выборку", "ambiguous")
    [source] = active
    scope = source["scope_ref"]
    _check_base(ctx, scope)
    if proposal and proposal.base_scope and proposal.base_scope != scope:
        raise Gap("wrong_interpretation_scope")
    data = memory["data_v2"]
    saved = data["scopes"][scope]
    coverage = data["series"][saved["series_ref"]]["coverage"]
    basis = {"scope_ref": scope, "rules": saved.get("parameters", [])}
    for key in ("forbidden_inputs", "excluded_outputs"):
        basis[key] = [*coverage.get(key, []), *source.get("limits", {}).get(key, [])]
    if carry and (source.get("results") or source.get("result_ref")):
        proof = confirmed_result(memory)
        basis.update({k: proof[k] for k in ("result_ref", "revision", "operation")})
    return basis


def admit(ctx, action):
    """An action may propose a part. Only the server can issue its requirements."""
    question = getattr(ctx, "question", "")
    edit = getattr(action, "edit", None)
    if isinstance(edit, PeriodEdit):
        return revise_period(ctx, action, edit)
    if getattr(ctx, "task", {}).get("unmatched_subject") and isinstance(
        action, (Read, ReadTable, ScopedCompute)
    ):
        raise Gap("Уточните полную подпись нового показателя", "missing")
    if isinstance(action, Interpreted) and needs_part_edit(ctx):
        raise Gap("Укажите изменяемую часть и её версию в edit", "ambiguous")
    task = accept_task(
        getattr(ctx, "task", {}), getattr(action, "task", None), question, scoped=True
    )
    proposal = getattr(action, "interpretation", None)
    swap = edit if isinstance(edit, SwapEdit) else None
    parts = task.get("parts") or [{"quote": question}]
    if proposal:
        if proposal.part > len(parts):
            raise Gap("unknown_interpretation_part")
        if isinstance(action, Read) and proposal.part != (action.part or 1):
            raise Gap("wrong_interpretation_part")
        if isinstance(action, ReadTable) and not any(
            (r.part or 1) == proposal.part for r in action.rows
        ):
            raise Gap("wrong_interpretation_part")
        if proposal.base_scope:
            _check_base(ctx, proposal.base_scope)
    saved = task.get("requirements", [])
    if (
        task.get("job", ctx.job_id) != ctx.job_id
        or task.get("question", question) != question
        or task.get("turn")
        and task["turn"] != getattr(ctx, "turn_id", task["turn"])
    ):
        raise Gap("stale_interpretation")
    if not saved and not task.get("parent"):
        words = " ".join(p["quote"] for p in parts)
        if " ".join(words.split()) != " ".join(question.split()) and (
            "".join(p["quote"] for p in parts).strip() != question.strip()
        ):
            raise Gap("task_quotes_do_not_cover_question")
    if saved and len(saved) != len(parts):
        if any(r.get("proposal") for r in saved):
            raise Gap("interpretation_changed_during_turn")
        # A lookup without a task may still be followed by a grounded split before reading.
        saved = []
    requirements = []
    whole = None
    if not saved and len(parts) > 1 and not task.get("parent"):
        whole, projected = partition_operations(question, parts)
    for number, part in enumerate(parts, 1):
        proposed = proposal if proposal and proposal.part == number else None
        text = part["quote"]
        proposal_ref = (
            make_ref("proposal", ctx.job_id, text, proposed.model_dump(exclude_none=True))
            if proposed
            else None
        )
        if saved:
            entry = saved[number - 1]
            if entry["quote"] != text or (proposal_ref and proposal_ref != entry.get("proposal")):
                raise Gap("interpretation_changed_during_turn")
            if "operation_evidence" not in entry:
                # Checkpoints predating operation binding may lack goals. Only upgrade
                # if every existing constraint is still provable from its source.
                restored = interpret(text, proposed)
                for key, value in restored.items():
                    if key in entry and key != "grounds" and entry[key] != value:
                        raise Gap("unverified_saved_task", "ambiguous")
                entry = {**restored, **entry}
        else:
            prior = None
            if len(parts) == 1 and not task.get("parent") and not task.get("reply"):
                prior = _prior_window(ctx, text, proposed)
            spec = interpret(
                text,
                proposed,
                prior=prior,
                slot=getattr(action, "slot", None),
                mentions=projected[number - 1] if whole else None,
            )
            entry = {**spec, "part": number, "quote": text}
            if prior:
                for key in ("forbidden_inputs", "excluded_outputs"):
                    entry[key] = list(dict.fromkeys([*prior[key], *entry[key]]))
                entry["edit"] = {
                    "change": spec["window_change"],
                    "turn": task.get("turn"),
                    "quote": text,
                    "start": 0,
                    "end": len(text),
                    **{k: prior[k] for k in ("scope_ref", "result_ref", "revision") if k in prior},
                }
            if proposed:
                entry["proposal"] = proposal_ref
                entry["operation"] = proposed.operation
                if proposed.base_scope and not prior:
                    entry["base_scope"] = proposed.base_scope
        requirements.append(entry)
    if not saved:
        if whole:
            check_partition(question, requirements, whole=whole)
            _share_point(requirements)
        if any(r.get("swap") for r in requirements):
            if len(parts) != 1 or task.get("parent") or task.get("reply"):
                raise Gap("Уточните исходную разность", "ambiguous")
            _swap(ctx, task, requirements[0], swap)
        for entry in requirements:
            entry["revision"] = make_ref(
                "req", ctx.job_id, task.get("turn", ""), [task.get("parent"), entry]
            )
    if swap:
        accepted = requirements[0].get("edit", {})
        if (
            not requirements[0].get("swap")
            or swap.occurrence != accepted.get("occurrence")
            or any(accepted.get(k) != getattr(swap, k) for k in ("result_ref", "revision", "quote"))
        ):
            raise Gap("Не подтверждено основание обмена ролями")
    if proposal and proposal.base_scope:
        req = requirements[proposal.part - 1]
        # For a new measure, base_scope identifies the origin of the window.
        # Its own fresh read and calculation must be checked separately.
        if not req.get("window_change"):
            if isinstance(action, ScopedCompute) and proposal.base_scope != action.scope:
                raise Gap("wrong_interpretation_scope")
            check_continuation(
                ctx.state,
                proposal.base_scope,
                question,
                turn=task.get("turn"),
                requirement=req,
            )
    return {**task, "scoped": True, "requirements": requirements}


def check_compute(task, model: ScopedCompute, part, operation):
    """A missing interpretation must not silently grant an unrelated calculation."""
    requirements = task.get("requirements")
    if not requirements:
        return
    req = requirements[part - 1]
    proposal = getattr(model, "interpretation", None)
    if proposal and proposal.part != part:
        raise Gap("wrong_interpretation_part")
    if req.get("base_scope") and req["base_scope"] != model.scope:
        raise Gap("wrong_interpretation_scope")
    if "selection" in req["unresolved"]:
        raise Gap("unresolved_selection", "ambiguous")
    if operation not in req["operations"]:
        raise Gap("unverified_operation")


def check_evidence(req, sources):
    """Do not promote a new exclusion to a proven one until the inputs respect it."""
    if "selection" in req["unresolved"]:
        raise Gap("unresolved_selection", "ambiguous")
    if req.get("titles") and any(norm(c.get("label")) not in req["titles"] for c in sources):
        raise Gap("Не подтверждено указанное название строки", "ambiguous")
    for subject in req.get("level_subjects", []):
        if any(not grounded_label(subject, label) for label in {c.get("label") for c in sources}):
            raise Gap("Уточните полную подпись сравниваемого показателя", "ambiguous")
    for condition in req["conditions"]:
        if condition["action"] == "exclude" and condition.get("unit") == "periods":
            if any(matches_period(k, c) for k in condition["value"] for c in sources):
                raise Gap("excluded_period_used")


def check_completion(task, parts, facts):
    """An unresolved goal remains a gap even if every offered fact is correct."""
    requirements = task.get("requirements", [])
    if not requirements:
        return
    if task.get("reply") and len(parts.parts) != len(requirements):
        raise Gap("missing_resumed_part")
    incomplete = any(item.missing for item in parts.parts)
    for req in requirements:
        number = req["part"]
        partial = parts.parts[number - 1].missing if task.get("reply") else incomplete
        proofs = [
            facts[ref]
            for item in parts.parts
            for ref in item.refs
            if number in (facts[ref].get("parts") or [facts[ref].get("part")])
        ]
        if proofs:
            check_evidence(req, [c for f in proofs for c in f.get("citations", [])])
        supplied = {f["operation"] for f in proofs if f.get("requirement")}
        if supplied - set(req["operations"]):
            raise Gap("unverified_operation")
        if req.get("open_criteria") and proofs and not supplied:
            raise Gap("unresolved_requirement", "ambiguous")
        if not partial:
            labels = {norm(c.get("label")) for f in proofs for c in f.get("citations", [])}
            if set(req.get("titles", ())) - labels:
                raise Gap("Не подтверждены все указанные названия строк", "ambiguous")
            if req["unresolved"]:
                raise Gap("unresolved_requirement")
            if req.get("measure_pending") and (
                not proofs
                or not all(
                    f.get("direct_read")
                    and f.get("citations")
                    and all(
                        names_published_measure(req["quote"], c["label"]) for c in f["citations"]
                    )
                    for f in proofs
                )
            ):
                raise Gap("unproven_measure")
            if (req.get("proposal") or task.get("parent")) and not proofs:
                raise Gap("unverified_part")
            if set(req["operations"]) - supplied:
                raise Gap("unverified_operation")
