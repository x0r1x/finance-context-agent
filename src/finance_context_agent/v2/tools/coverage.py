"""Check the inputs of one result, independently of other facts in the answer."""

from .data_contract import make_ref, norm
from .period_scope import matches_period
from .question_scope import waived_keys
from .selection import matches_dimensions


def source_ref(source):
    return make_ref("obs", source["job_id"], source["snapshot"], source)


def _same_series(scope, source):
    dims = scope.get("dimensions", {})
    return (
        all(scope.get(k) == source.get(k) for k in ("snapshot", "row_key", "sheet"))
        and (not dims.get("axis_id") or dims["axis_id"] == source["timeline"].get("axis_id"))
        and (
            not dims.get("currency")
            or norm(dims["currency"]) == norm((source.get("unit") or {}).get("currency"))
        )
        and matches_dimensions(source, dims)
    )


def missing_keys(scope, sources, excluded=()):
    """A read binding is stronger than just another citation for the same year."""
    matching = {source_ref(c): c for c in sources if _same_series(scope, c)}
    if not matching:
        return []
    missing = []
    for key in scope.get("required", scope["expected"]):
        ref = scope.get("bound", {}).get(key)
        if ref:
            if ref not in matching and ref not in excluded:
                missing.append(key)
        elif not any(matches_period(key, c) for c in matching.values()):
            missing.append(key)
    return missing


def obligations(task, parts, operands, sources):
    """A narrower retry cannot erase an earlier read of the same subject."""
    reads = [*task.get("prior_reads", []), *task.get("reads", [])]
    for operand in operands:
        if coverage := operand.get("coverage"):
            if coverage not in reads and (
                operand.get("turn") == task.get("turn")
                or coverage.get("unavailable")
                and not task.get("parts")
            ):
                reads.append(coverage)
    scopes = [
        r for r in reads if r.get("part") in parts and any(_same_series(r, c) for c in sources)
    ]
    # A saved operand may be used without a new read. The current task still
    # specifies the required calendar, including after a clarification.
    for i in parts:
        goals = task.get("parts", [])
        if i > len(goals) or not goals[i - 1].get("periods"):
            continue
        goal = goals[i - 1]
        for c in sources:
            if any(goal.get(k) and norm(goal[k]) != norm(c[k]) for k in ("sheet", "label")):
                continue
            if any(r["part"] == i and _same_series(r, c) for r in scopes):
                continue
            exempt = waived_keys(goal["quote"])
            scopes.append(
                {
                    "part": i,
                    **{key: c[key] for key in ("sheet", "snapshot", "row_key")},
                    "dimensions": {"axis_id": c["timeline"].get("axis_id")},
                    "expected": [p for p in goal["periods"] if p.upper() not in exempt],
                }
            )
    return scopes


def assess(task, operands, sources, reduction, store):
    subjects = [set(o.get("parts", [1])) for o in operands]
    parts = sorted(set.intersection(*subjects) or set.union(*subjects))
    refs = sorted(map(source_ref, sources))
    # Existing selectors return original refs, not a new dataset handle. Only
    # the exact server-selected set (in any order) can inherit exclusions.
    selections = store.get("selections", [])
    excluded = next(
        (
            s["excluded"]
            for s in reversed(selections)
            if s["turn"] == task.get("turn") and s["parts"] == parts and s["selected"] == refs
        ),
        [],
    )
    missing = [key for operand in operands for key in operand.get("missing_keys", [])]
    for scope in obligations(task, parts, operands, sources):
        keys = missing_keys(scope, sources, excluded)
        # A single transformation or a pair can be a legitimate intermediate
        # on a longer series. A reduction needs the full series at this step.
        if not reduction:
            keys = [key for key in keys if key in scope.get("unavailable", [])]
        missing.extend(keys)
    return {
        "parts": parts,
        "missing_keys": list(dict.fromkeys(missing)),
        "reduction": reduction,
        "excluded": excluded,
    }


def record_selection(task, store, evidence, operands, chosen):
    selected, excluded = [], list(evidence["excluded"])
    for i, operand in enumerate(operands):
        destination = selected if i in chosen else excluded
        destination.extend(map(source_ref, operand.get("lineage") or [operand["citation"]]))
    store["selections"] = [
        *store.get("selections", [])[-15:],
        {
            "turn": task.get("turn"),
            "parts": evidence["parts"],
            "selected": sorted(selected),
            "excluded": sorted(set(excluded)),
        },
    ]
