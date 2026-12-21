"""Dialogue context from the selected, verified output, not the retrieval candidate set."""

from finance_context_agent.v2.continuation import check_continuation as check_continuation
from finance_context_agent.v2.continuation import confirmed_refs, requirement_for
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


def main_series(memory, selected):
    """A one-cell detail or a formula lookup leaves the confirmed series intact."""
    previous = memory.get("main_series", [])
    current = {}
    for fact in selected:
        if fact.get("supporting_result"):
            continue
        if coverage := fact.get("coverage"):
            scope = current.setdefault(canonical(coverage), {**coverage, "points": []})
            for c in fact.get("citations", []):
                # Only selected witnesses. The same point may be requested by
                # another calendar alias or with fewer redundant qualifiers.
                point = {
                    k: c[k]
                    for k in ("period_id", "cell", "phase", "scenario", "report", "perimeter")
                    if k in c
                }
                point["axis_id"] = (c.get("timeline") or {}).get("axis_id")
                if point not in scope["points"]:
                    scope["points"].append(point)
    scopes = list(current.values())
    if not scopes:
        return previous
    if len(scopes) == 1 and len(scopes[0]["expected"]) == 1:
        point = scopes[0]
        if any(
            old["row_key"] == point["row_key"]
            and old["snapshot"] == point["snapshot"]
            and point["points"]
            and all(p in old.get("points", []) for p in point["points"])
            for old in previous
        ):
            return previous
    return scopes[:8]


def pin_scopes(memory, selected, question, *, task=None):
    """Return new confirmed handles only for an actual change of the main selection."""
    data = memory.get("data_v2", {})
    scopes = data.get("scopes", {})
    previous = memory.get("scope_focus", [])
    current = {}
    for fact in selected:
        if fact.get("supporting_result"):
            continue
        refs = fact.get("refs") or {}
        key = refs.get("scope_ref")
        if key not in scopes or fact.get("partial"):
            continue
        pinned = current.get(key)
        if not pinned:
            pinned = dict(confirmed_refs(memory, refs, question, task=task, fact=fact))
        if (
            not refs.get("result_ref")
            and not pinned.get("parent_ref")
            and not fact.get("display_periods")
            and len(scopes[key]["selected"]) == 1
            and any(
                len(scopes[prior["scope_ref"]]["selected"]) > 1
                and data["series"][prior["series_ref"]]["coverage"]["row_key"]
                == data["series"][refs["series_ref"]]["coverage"]["row_key"]
                for prior in previous
                if prior["scope_ref"] in scopes
            )
        ):
            # A one-cell drill-down must not change the subject of the next reduction.
            continue
        current[key] = pinned
        numbers = fact.get("parts") or [fact.get("part")]
        if len(numbers) == 1 and (req := requirement_for(task, numbers[0])):
            limits = {k: req[k] for k in ("forbidden_inputs", "excluded_outputs") if req.get(k)}
            if limits:
                pinned["limits"] = limits
        # A table, its supporting cells and multiple results can share one
        # scope. Preserve all verified results independently of display order.
        if refs.get("result_ref") and (revision := fact.get("requirement", {}).get("revision")):
            proof = {
                "result_ref": refs["result_ref"],
                "scope_ref": key,
                "revision": revision,
                "operation": fact["operation"],
                "part": fact["parts"][0],
            }
            if fact["operation"] == "sub":
                proof["inputs"] = [
                    {k: i[k] for k in ("role", "ref", "period_id")} for i in fact["inputs"]
                ]
            results = pinned.setdefault("results", [])
            if proof not in results:
                results.append(proof)
    return list(current.values())[:8]


def saved_scopes(memory):
    """Only scopes selected for display survive as continuations, newest first."""
    data = memory.get("data_v2", {})
    available = data.get("scopes", {})
    result = []
    for refs in memory.get("scope_focus", []):
        key = refs["scope_ref"]
        if key not in available:
            continue
        coverage = data["series"][refs["series_ref"]]["coverage"]
        result.append(
            {
                **refs,
                "sheet": coverage["sheet"],
                "label": coverage["label"],
                "selected": available[key]["selected"],
            }
        )
    return result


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
                    **({"refs": fact["refs"]} if fact.get("refs") else {}),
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
