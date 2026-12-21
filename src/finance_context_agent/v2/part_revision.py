"""Carry independent evidence across a scoped clarification or a single part correction."""

from typing import Literal

from pydantic import Field

from .tools.coverage import same_source, source_ref
from .tools.data_contract import Args, Find, Gap, Read, ReadTable, make_ref, norm
from .tools.scope_request import NEGATION, named_subject


class PeriodEdit(Args):
    change: Literal["period"]
    part: int = Field(ge=1, le=8)
    revision: str = Field(min_length=1, max_length=80)
    quote: str = Field(min_length=1, max_length=128)


def _number(fact):
    indices = fact.get("parts") or [fact.get("part")]
    return indices[0] if len(indices) == 1 else None


def _verified(fact, requirements, data):
    """A stored number alone cannot identify a part or a publication."""
    n = _number(fact)
    req = requirements.get(n)
    if not req or not fact.get("scoped") or fact.get("partial") or fact.get("missing_keys"):
        return False
    binding = fact if fact.get("direct_read") else fact.get("requirement", {})
    if not req.get("revision") or binding.get("revision") != req["revision"]:
        return False
    refs = fact.get("refs") or {}
    if refs.get("scope_ref") and refs["scope_ref"] not in data.get("scopes", {}):
        return False
    sources = fact.get("citations") or []
    return bool(sources) and all(
        data.get("obs", {}).get(source_ref(c), {}).get("citation") == c for c in sources
    )


def remember_parts(memory, task, selected):
    """Keep only the current confirmed answer. Never pin an abandoned read."""
    memory.pop("answered_parts", None)
    parts = task.get("parts") or []
    reqs = task.get("requirements") or []
    if len(parts) < 2 or len(parts) != len(reqs):
        return
    data = memory.get("data_v2", {})
    by_id = {req["part"]: req for req in reqs}
    own = [f for f in selected if _verified(f, by_id, data)]
    if not data.get("identity") or {_number(f) for f in own} != set(by_id):
        return
    record = {
        "turn": task["turn"],
        "identity": data["identity"],
        "parts": parts,
        "requirements": reqs,
        "proofs": own,
    }
    memory["answered_parts"] = {
        "record": record,
        "id": make_ref("answer", task["job"], task["turn"], record),
    }


def _previous(ctx):
    state = ctx.state
    saved = state.get("answered_parts", {})
    record = saved.get("record")
    if not record:
        return None
    identity = state.get("data_v2", {}).get("identity")
    if (
        not identity
        or identity != record.get("identity")
        or identity[:5]
        != [ctx.client, ctx.user_id, ctx.thread_id, ctx.job_id, state.get("fcb_etag")]
        or make_ref("answer", ctx.job_id, record["turn"], record) != saved.get("id")
    ):
        return None
    return record


def available_parts(ctx):
    record = _previous(ctx)
    if not record:
        return []
    return [
        {"part": r["part"], "revision": r["revision"], "quote": r["quote"]}
        for r in record["requirements"]
    ]


def _single_source(proofs, number):
    sources = [c for f in proofs if _number(f) == number for c in f["citations"]]
    if not sources or not all(same_source(sources[0], c) for c in sources):
        raise Gap("Уточните изменяемый ряд", "ambiguous")
    return sources[0]


def revise_period(ctx, action, edit):
    """The planner points at a version. Only one named, unambiguous point may move."""
    from .clarification_reply import change_period
    from .interpretation import interpret

    prior = _previous(ctx)
    if (
        not prior
        or not isinstance(action, (Find, Read, ReadTable))
        or action.task
        or action.interpretation
        or any(ctx.task.get(k) for k in ("parent", "reads", "requirements", "parts"))
        or edit.part > len(prior["parts"])
        or not getattr(ctx, "turn_id", None)
        or ctx.turn_id == prior["turn"]
    ):
        raise Gap("unconfirmed_part_edit")
    req = prior["requirements"][edit.part - 1]
    if req["revision"] != edit.revision or req["part"] != edit.part:
        raise Gap("stale_part_edit")
    text = ctx.question
    labels = {
        _number(f)
        for f in prior["proofs"]
        if any(named_subject(text, c["label"]) for c in f["citations"])
    }
    if labels != {edit.part} or not edit.quote.strip() or text.count(edit.quote) != 1:
        raise Gap("Уточните показатель и его новый период", "ambiguous")
    anchor = _single_source(prior["proofs"], edit.part)
    current = interpret(text, None)
    conditions = current["conditions"]
    if (
        NEGATION.search(norm(text))
        or current["unresolved"]
        or current["operations"]
        or current["forbidden_inputs"]
        or current["excluded_outputs"]
        or current["year_count"]
        or current["horizon"]
        or current["phase"]
        or current["money"]
        or current["basis"]
        or current["precision"] is not None
        or len(conditions) != 1
        or conditions[0]["action"] != "keep"
        or conditions[0].get("unit") != "periods"
        or len(conditions[0]["value"]) != 1
        or conditions[0]["quote"] not in norm(edit.quote)
        or req["operations"]
        or req["horizon"]
        or len(req["conditions"]) != 1
        or req["conditions"][0]["action"] != "keep"
        or req["conditions"][0].get("unit") != "periods"
        or len(req["conditions"][0]["value"]) != 1
    ):
        raise Gap("Уточните изменение периода одной части", "ambiguous")
    task = {
        "turn": ctx.turn_id,
        "job": ctx.job_id,
        "question": text,
        "scoped": True,
        "parent": prior["turn"],
        "slot": "period",
        "parts": prior["parts"],
        "requirements": prior["requirements"],
        "reads": [],
    }
    updated = change_period(task, edit.part, edit.quote, ctx.turn_id)
    updated["period_edit"] = {
        "part": edit.part,
        "revision": edit.revision,
        "anchor": anchor,
        "quote": edit.quote,
        "start": text.index(edit.quote),
    }
    return updated


def retained_facts(task, memory, records):
    """Give unchanged proofs new turn-local IDs. They still pass all finish checks."""
    changed = set(task.get("changed", []))
    if not changed or not task.get("parent"):
        return {}
    keep = {
        r["part"]: r
        for r in task.get("requirements", [])
        if r["part"] not in changed and r.get("shared_from") not in changed
    }
    data = memory.get("data_v2", {})
    return {
        make_ref("fact", task["job"], task["turn"], [task["parent"], index, fact]): {
            **fact,
            "retained_from": task["parent"],
        }
        for index, fact in enumerate(records)
        if _verified(fact, keep, data)
    }


def fact_hints(facts):
    return [{"ref": key, "part": _number(f), "text": f["text"][:640]} for key, f in facts.items()]
