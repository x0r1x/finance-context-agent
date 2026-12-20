"""Dialogue context from the selected, verified output, not the retrieval candidate set."""

from finance_context_agent.v2.runtime import canonical


def source_scope(c):
    keys = (
        "job_id",
        "snapshot",
        "analysis_id",
        "source_type",
        "sheet",
        "cell",
        "row_key",
        "label",
        "label_path",
        "period_id",
        "scenario",
        "phase",
        "report",
        "perimeter",
        "unit",
        "scale_factor",
        "scale",
        "axis_id",
        "currency",
        "timeline",
    )
    return {k: c[k] for k in keys if k in c}


def previous_focus(memory, job):
    return [
        t
        for t in memory.get("focus", [])
        if "ordered" in t and t.get("job") == job and t.get("etag") == memory.get("fcb_etag")
    ]


def remember(memory, job, question, parts, facts):
    prior = previous_focus(memory, job)
    if not any(p.refs for p in parts.parts):
        return prior
    order, seen = [], set()
    for part in parts.parts:
        for r in part.refs:
            if r in seen:
                continue
            seen.add(r)
            fact = facts[r]
            order.append(
                {
                    "quote": part.quote,
                    "text": fact["text"][:640],
                    "analysis_id": fact.get("analysis_id"),
                    "direct_read": bool(fact.get("direct_read")),
                    "period_unique": fact.get("period_unique") is True,
                    "partial": bool(part.missing or fact.get("partial")),
                    "sources": [source_scope(c) for c in fact.get("citations", [])],
                }
            )
    entry = {
        "job": job,
        "etag": memory.get("fcb_etag"),
        "question": question[:1400],
        "ordered": order,
    }
    # Never turn a truncated/oversized set into a different ordinal ordering.
    if len(order) > 24 or len(canonical(entry)) > 10000:
        entry["ordered"] = []
        entry["omitted"] = True
    return [*prior[-3:], entry]
