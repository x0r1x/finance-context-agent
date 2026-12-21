"""Pin the engine using separate graph checkpoints while holding the shared dialogue lock."""

from __future__ import annotations

from typing import Any
from uuid import uuid4

from langgraph.types import Command

from finance_context_agent.session import ensure_same_job, interrupts_of, next_nodes


async def select(app: Any, config: dict) -> tuple[str, Any, dict]:
    legacy = app.graph
    v2 = getattr(app, "v2_graph", None)
    if v2 is None:
        if app.settings.agent_engine != "legacy":
            raise RuntimeError("v2 graph not configured")
        return "legacy", legacy, config
    vc = {
        **config,
        "configurable": {
            **config["configurable"],
            "thread_id": "v2_" + config["configurable"]["thread_id"],
        },
        "recursion_limit": 4 * max(app.settings.v2_research_calls, app.settings.v2_model_calls)
        + 16,
    }
    old = await v2.aget_state(vc)
    marker = (old.values or {}).get("engine")
    if marker not in ("legacy", "v2", None):
        raise RuntimeError("unsupported engine checkpoint")
    if marker is None:
        pre = await legacy.aget_state(config)
        marker = "legacy" if pre.values or next_nodes(pre) else app.settings.agent_engine
        pinned = {"engine": marker, "schema_version": 2}
        if marker == "v2":
            pinned["compute_mode"] = app.settings.v2_compute_mode
        await v2.aupdate_state(vc, pinned, as_node="check")
    elif marker == "v2" and (old.values or {}).get("compute_mode", "refs") not in ("refs", "scope"):
        raise RuntimeError("unsupported v2 compute checkpoint")
    return (marker, v2, vc) if marker == "v2" else (marker, legacy, config)


def preceding_prompt(values: dict) -> dict:
    prompt_id = (values.get("task") or {}).get("open", {}).get("id")
    return {
        **({"prompt_id": prompt_id} if prompt_id else {}),
        "earlier_exchange": {
            k: v
            for k, v in values.get("preceding_prompt", {}).items()
            if k in ("question", "clarifying_question")
        },
        "question": values["question"],
        "clarifying_question": values["user_question"],
    }


def cancel_prompt(memory: dict, options: list[str]) -> dict:
    """Retire speculative workbook handles. Keep confirmed scopes and unrelated FAS receipts."""
    memory = dict(memory)
    for key in ("pending_selection", "requested_window", "handles"):
        memory.pop(key, None)
    # Only used to reject orphan replies. Never include this in a model prompt.
    memory["cancelled_options"] = options
    if not (data := memory.get("data_v2")):
        return memory

    # A paused multi-part request may already have read a series. Dropping only
    # its fact IDs leaves the backing observations and calculation scopes usable.
    active = memory.get("scope_focus", [])
    proofs = memory.get("answered_parts", {}).get("record", {}).get("proofs", [])
    keep = [*active, *(r for a in active for r in a.get("results", []))]
    keep.extend(p.get("refs", {}) for p in proofs)
    scopes = {}
    for refs in keep:
        ref = refs.get("scope_ref")
        while ref and ref not in scopes and (scope := data.get("scopes", {}).get(ref)):
            scopes[ref] = scope
            ref = scope.get("parent_ref")
    series = {item["series_ref"] for item in scopes.values()}
    results = {item.get("result_ref") for item in keep}
    observations = {
        point.get("ref")
        for ref in series
        for point in data.get("series", {}).get(ref, {}).get("calendar", {}).values()
    }
    memory["data_v2"] = {
        "identity": data["identity"],
        "rows": {},
        "obs": {k: v for k, v in data.get("obs", {}).items() if k in observations},
        "scopes": scopes,
        "series": {k: v for k, v in data.get("series", {}).items() if k in series},
        "results": {k: v for k, v in data.get("results", {}).items() if k in results},
    }
    return memory


def build_input(
    snapshot: Any, text: str, job_id: str | None, replay: dict
) -> dict | Command | None:
    ensure_same_job(snapshot, job_id)
    turn_id = replay.get("active") or uuid4().hex
    if interrupts_of(snapshot) or "ask_user" in next_nodes(snapshot):
        return Command(resume={"text": text, "turn_id": turn_id, "replay": replay})
    if next_nodes(snapshot):
        return None
    result = {
        "question": text,
        "turn_id": turn_id,
        "replay": replay,
        "clarification": "",
        "preceding_prompt": {},
        "warnings": [],
    }
    if job_id:
        result["job_id"] = job_id
        # Saving a file receipt closes the graph interrupt before we can
        # resume it. A later independent turn invalidates the old question.
        record = replay.get("records", {}).get(turn_id, {})
        reply_to = record.pop("reply_to", None)
        if reply_to and reply_to == snapshot.values.get("turn_id"):
            result["preceding_prompt"] = preceding_prompt(snapshot.values)
    return result
