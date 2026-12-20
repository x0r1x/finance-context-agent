"""Dialogue context from the selected, verified output, not the retrieval candidate set."""

import re

from finance_context_agent.v2.runtime import canonical
from finance_context_agent.v2.tools.data_contract import Gap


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


def pin_scopes(memory, selected):
    """Keep confirmed handles separately from the short display history."""
    data = memory.get("data_v2", {})
    scopes = data.get("scopes", {})
    previous = memory.get("scope_focus", [])
    current = {}
    for fact in selected:
        refs = fact.get("refs") or {}
        key = refs.get("scope_ref")
        if key not in scopes or fact.get("partial"):
            continue
        if not refs.get("result_ref") and len(scopes[key]["selected"]) == 1 and previous:
            # A one-cell drill-down must not change the subject of the next reduction.
            continue
        current.setdefault(key, refs)
    return list(current.values())[:8] or previous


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


_RESTORE = re.compile(
    r"\b(?:отмен\w*|сним\w*|убер\w*)\s+(?:последн\w*\s+)?(?:отбор\w*|фильтр\w*|исключени\w*)"
    r"|\b(?:верн\w*|восстанов\w*)\s+(?:все\s+|исходн\w*\s+|прежн\w*\s+)?"
    r"(?:год\w*|период\w*|выборк\w*|как было)"
    r"|\b(?:undo|restore|remove the (?:filter|exclusion))\b"
)


def check_continuation(memory, proposed, question):
    """A parent is a reversible edit, never a second default for the same series."""
    active = saved_scopes(memory)
    if not active:
        return
    scopes = memory["data_v2"]["scopes"]
    requested = scopes.get(proposed)
    if not requested:
        return  # The resolver will reject it.
    text = " ".join(question.casefold().replace("ё", "е").split())
    restore = _RESTORE.search(text)
    if restore and re.search(r"\b(?:не|not|don't)\s+$", text[: restore.start()]):
        raise Gap("Уточните, нужно ли отменить отбор", "ambiguous")
    matching = [r for r in active if r["series_ref"] == requested["series_ref"]]
    if restore:
        if not any(r.get("parent_ref") == proposed for r in matching):
            raise Gap("Для отмены нужен родитель подтверждённой выборки", "ambiguous")
    elif matching and not any(r["scope_ref"] == proposed for r in matching):
        raise Gap("Подтвердите смену сохранённой выборки", "ambiguous")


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
