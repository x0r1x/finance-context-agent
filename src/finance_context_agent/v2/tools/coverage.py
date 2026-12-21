"""Check the inputs of one result, independently of other facts in the answer."""

from .data_contract import Gap, make_ref, norm, phase_and_scenario
from .period_scope import matches_period
from .question_scope import waived_keys
from .selection import matches_dimensions, matches_subject


def source_ref(source):
    return make_ref("obs", source["job_id"], source["snapshot"], source)


def unbound_exclusion(scope, key):
    """A proven calendar exclusion can precede the publication of a cell value."""
    return make_ref(
        "excluded",
        scope["row_key"],
        scope["snapshot"],
        {"sheet": scope["sheet"], "dimensions": scope.get("dimensions"), "period": key},
    )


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
        elif not any(matches_period(key, c) for c in matching.values()) and (
            not excluded or unbound_exclusion(scope, key) not in excluded
        ):
            missing.append(key)
    return missing


def _complete_bindings(scope, scopes):
    """A split read can bind a key, but cannot supply it to a calculation."""
    if not scope.get("unavailable"):
        return scope
    identity = ("part", "snapshot", "sheet", "row_key", "dimensions")
    peers = [r for r in scopes if all(r.get(k) == scope.get(k) for k in identity)]
    bound = dict(scope.get("bound", {}))
    for key in scope["unavailable"]:
        refs = {r["bound"][key] for r in peers if key in r.get("bound", {})}
        if len(refs) == 1:
            bound[key] = refs.pop()
    return {
        **scope,
        "bound": bound,
        "unavailable": [k for k in scope["unavailable"] if k not in bound],
    }


def same_source(a, b):
    """Actual and forecast may share a timeline, different scenarios may not."""
    return (
        all(
            a.get(k) == b.get(k)
            for k in (
                "job_id",
                "snapshot",
                "sheet",
                "row_key",
                "label",
                "label_path",
                "report",
                "perimeter",
                "unit",
                "scale_factor",
            )
        )
        and a["timeline"].get("axis_id") == b["timeline"].get("axis_id")
        and phase_and_scenario(a)[1] == phase_and_scenario(b)[1]
    )


def complete_page(task, store, coverage, observed, window, requested):
    """Only supplement unread keys of this window with certified same-turn points."""
    if not coverage["dimensions"].get("axis_id"):
        return coverage
    # A certified blank can be the only member of the final page, even when
    # excluded. A failed lookup or a missing cache cannot witness a source.
    if not coverage["bound"] and not (
        task.get("requirements")
        and observed
        and set(observed) == set(requested)
        and all(o.get("value_status") == "empty" for o in observed.values())
    ):
        return coverage
    peers = [
        r
        for r in task.get("reads", [])
        if all(r.get(k) == coverage[k] for k in ("forbidden_inputs", "excluded_outputs"))
    ]
    # A failed attempt on this page must stay a gap. Only supplement keys
    # outside the actual request, including years in a stated interval.
    unread = [p for p in window if p not in coverage["bound"] and p not in requested]
    merged = _complete_bindings({**coverage, "unavailable": unread}, peers)
    additions = merged["bound"].keys() - coverage["bound"].keys()
    if not additions:
        return coverage
    current = []
    saved = {}
    for key, ref in merged["bound"].items():
        item = store["obs"].get(ref)
        if not item or item.get("turn") != task.get("turn") or not item.get("usable"):
            return coverage
        c = item["citation"]
        if key not in additions:
            current.append(c)
            continue
        if source_ref(c) != ref or not _same_series(coverage, c) or not matches_period(key, c):
            return coverage
        if any(matches_period(p, c) for p in requested):
            return coverage
        saved[key] = {**c, "source": {"sheet": c["sheet"], "cell": c["cell"]}}
    sources = [*current, *saved.values()]
    if not current:
        # The catalogue path is fixed by the row within this publication.
        # Use only metadata of the blank observation, never its value.
        for obs in observed.values():
            sources.append(
                {
                    "job_id": store["identity"][3],
                    "snapshot": coverage["snapshot"],
                    "label_path": sources[0].get("label_path"),
                    **obs,
                    "sheet": (obs.get("source") or {}).get("sheet"),
                }
            )
    if any(not same_source(sources[0], c) for c in sources):
        raise Gap("Несовместимые источники или единицы страниц ряда", "ambiguous")
    observed.update(saved)
    return {
        **coverage,
        "bound": merged["bound"],
        "unavailable": [p for p in coverage["unavailable"] if p not in additions],
    }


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
            if not matches_subject(goal, c, scoped=task.get("scoped")):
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
    return [_complete_bindings(scope, scopes) for scope in scopes]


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
    raw = [store["obs"].get(ref, {}) for ref in [*refs, *excluded]]
    scopes = obligations(task, parts, [*operands, *raw], sources)
    # Reassess pointwise intermediates against the current bindings. A prior
    # reduction already used a fixed set of inputs and retains its own gaps.
    missing = [
        key
        for operand in operands
        for key in operand.get("missing_keys", [])
        if operand.get("reduction", True)
        or not any(
            key in scope.get("bound", {})
            and any(_same_series(scope, c) for c in operand.get("lineage", []))
            for scope in scopes
        )
    ]
    for scope in scopes:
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
