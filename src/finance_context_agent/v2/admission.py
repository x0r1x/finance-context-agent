"""Accept immutable, turn-local requirements before a scoped action can use them."""

from .interpretation import Interpretation, interpret
from .task import accept_task
from .tools.data_contract import Args, Gap, Read, ReadTable, ScopedCompute, make_ref
from .tools.period_scope import matches_period


class Interpreted(Args):
    interpretation: Interpretation | None = None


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


def admit(ctx, action):
    """An action may propose a part. Only the server can issue its requirements."""
    question = getattr(ctx, "question", "")
    task = accept_task(
        getattr(ctx, "task", {}), getattr(action, "task", None), question, scoped=True
    )
    proposal = getattr(action, "interpretation", None)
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
    if saved and (
        task.get("job", ctx.job_id) != ctx.job_id
        or task.get("question", question) != question
        or task.get("turn")
        and task["turn"] != getattr(ctx, "turn_id", task["turn"])
    ):
        raise Gap("stale_interpretation")
    if saved and len(saved) != len(parts):
        if any(r.get("proposal") for r in saved):
            raise Gap("interpretation_changed_during_turn")
        # A lookup without a task may still be followed by a grounded split before reading.
        saved = []
    requirements = []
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
        else:
            spec = interpret(text, proposed)
            entry = {**spec, "part": number, "quote": text}
            if proposed:
                entry["proposal"] = proposal_ref
                entry["operation"] = proposed.operation
                if proposed.base_scope:
                    entry["base_scope"] = proposed.base_scope
            entry["revision"] = make_ref(
                "req", ctx.job_id, task.get("turn", ""), [task.get("parent"), entry]
            )
        requirements.append(entry)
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
    constrained = req["operations"] or req["unresolved"] or req.get("proposal")
    if constrained and operation not in req["operations"]:
        raise Gap("unverified_operation")


def check_evidence(req, sources):
    """Do not promote a new exclusion to a proven one until the inputs respect it."""
    if "selection" in req["unresolved"]:
        raise Gap("unresolved_selection", "ambiguous")
    for condition in req["conditions"]:
        if condition["action"] == "exclude" and condition.get("unit") == "periods":
            if any(matches_period(k, c) for k in condition["value"] for c in sources):
                raise Gap("excluded_period_used")


def check_completion(task, parts, facts):
    """An unresolved goal remains a gap even if every offered fact is correct."""
    requirements = task.get("requirements", [])
    if not requirements:
        return
    partial = any(item.missing for item in parts.parts)
    for req in requirements:
        number = req["part"]
        proofs = [
            facts[ref]
            for item in parts.parts
            for ref in item.refs
            if number in (facts[ref].get("parts") or [facts[ref].get("part")])
        ]
        if proofs:
            check_evidence(req, [c for f in proofs for c in f.get("citations", [])])
        if not partial:
            if req["unresolved"]:
                raise Gap("unresolved_requirement")
            if req.get("proposal") and not proofs:
                raise Gap("unverified_part")
            if set(req["operations"]) - {f.get("operation") for f in proofs}:
                raise Gap("unverified_operation")
