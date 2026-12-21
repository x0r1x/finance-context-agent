"""Versioned reference store for one snapshot. Nulls are calendar members, never zeros."""

import re
from copy import deepcopy

from .coverage import complete_page
from .data_contract import Gap, make_ref, norm, phase_and_scenario
from .period_scope import matches_period
from .scope_request import all_years, horizon_phase, year_horizon
from .scope_select import (
    annual_key,
    condition_parameters,
    expected_steps,
    filtered,
    parameters,
    requested_year_count,
    select,
)

OPERAND_ROLES = {"sub": ["minuend", "subtrahend"], "pct_change": ["current", "base"]}


def needs_calendar(requirement, *, independent=False):
    """Only a confirmed earlier window can replace the axis as an implicit origin."""
    if not requirement:
        return False
    conditions = requirement["conditions"]
    return bool(
        requirement.get("all_years", requirement.get("horizon"))
        or requirement.get("year_count")
        or any(p["action"] == "exclude" or p.get("unit") != "periods" for p in conditions)
        or independent
        and (
            requirement.get("undated_annual_series")
            or not conditions
            and set(requirement["operations"]) & {"min", "max"}
        )
    )


def store_record(st, bucket, ref, record):
    records = st.setdefault(bucket, {})
    if ref not in records and len(records) >= (32 if bucket == "series" else 64):
        raise Gap(f"Достигнут лимит {bucket}. Начните новый диалог", "unavailable")
    records.setdefault(ref, deepcopy(record))


def _point(metadata, obs, key, reasons):
    phase, scenario = phase_and_scenario(obs)
    header_phase, header_scenario = phase_and_scenario({"timeline": metadata})
    timeline = obs.get("timeline") or {}
    return {
        "start_date": timeline.get("start_date") or metadata.get("start_date"),
        "end_date": timeline.get("end_date") or metadata.get("end_date"),
        "phase": phase or header_phase,
        "scenario": scenario or header_scenario,
        "cell": (obs.get("source") or {}).get("cell"),
        "status": obs.get("value_status"),
        "reason": next((s for s in reasons if s.startswith(f"{key}:")), "Нет наблюдения"),
    }


def _window(expected, question, entries, observed, requirement=None):
    """A narrower request must not lose years in a stated annual interval."""
    annual = {}
    for key in [*entries, *expected]:
        meta = {**entries.get(key, {}), **(observed.get(key, {}).get("timeline") or {})}
        year = annual_key(key, meta)
        if year:
            annual[year] = key
        elif key in expected:
            return expected
    if not annual:
        return expected
    required = set(expected)
    params = requirement["conditions"] if requirement else parameters(question).values()
    for p in params:
        if p["action"] != "keep":
            continue
        if p.get("unit") == "periods" and all(re.fullmatch(r"\d{4}", k) for k in p["value"]):
            required.update(annual.get(year, year) for year in p["value"])
        if p.get("unit") == "year" and not p["phase"]:
            start = (
                int(max(annual)) - p["value"] + 1 if p["position"] == "last" else int(min(annual))
            )
            for year in range(start, start + p["value"]):
                required.add(annual.get(str(year), str(year)))
    return sorted(required)


def _limits(question, requirement):
    if requirement is not None:
        return requirement.get("phase"), requirement.get("year_horizon"), requirement["year_count"]
    return horizon_phase(question), year_horizon(question), requested_year_count(question)


def horizon_keys(published, calendar, question, *, requirement=None):
    phase, annual, count = _limits(question, requirement)
    keys = filtered(published, calendar, phase)
    if annual and any(not annual_key(k, calendar[k]) for k in keys):
        raise Gap("Не подтверждена годовая частота выбранного ряда", "ambiguous")
    if count:
        years = {annual_key(k, calendar[k]) for k in keys}
        if (
            len(keys) != count
            or len(years) != count
            or None in years
            or int(max(years)) - int(min(years)) + 1 != count
        ):
            raise Gap("Уточните границы ряда. Не подтверждено запрошенное число лет", "ambiguous")
    return keys


def check_horizon_axis(row, axes, selected, question, *, requirement=None):
    """An observation identifies one axis, not the extent of the row's calendar."""
    wanted = set(row.get("axis_ids") or ())
    available = [
        a
        for a in axes
        if a.get("id") in wanted and (not a.get("sheet") or norm(a["sheet"]) == norm(row["sheet"]))
    ]
    if (
        selected not in wanted
        or len(available) != len(wanted)
        or {a["id"] for a in available} != wanted
    ):
        raise Gap("Не подтверждён полный календарь выбранного ряда", "ambiguous")
    phase, annual, count = _limits(question, requirement)
    opposite = {"actual": "forecast", "forecast": "actual"}.get(phase)
    for axis in available:
        other_grain = (annual or count) and axis.get("grain") in ("month", "day", "quarter")
        if axis["id"] == selected:
            if other_grain:
                raise Gap("Не подтверждена годовая частота выбранного ряда", "ambiguous")
            continue
        periods = axis.get("periods")
        if other_grain or (
            opposite
            and periods
            and all(phase_and_scenario({**p, "timeline": p})[0] == opposite for p in periods)
        ):
            continue
        raise Gap("У строки несколько возможных календарей. Уточните область", "ambiguous")


def published_window(expected, row_axes, observed, question=None, *, requirement=None):
    # A requested alias can already stand for a published ISO period. Count
    # the header once, keeping the requested key as its handle in this scope.
    axes = {(o.get("timeline") or {}).get("axis_id") for o in observed.values()}
    matching = [a for a in row_axes if a["id"] and axes == {a["id"]}]
    if len(matching) != 1:
        return []
    entries = matching[0].get("periods", ())
    headers = {p["period_key"]: p for p in entries}
    if not headers or len(headers) != len(entries):
        return []
    keys = {}
    for key in expected:
        actual = observed.get(key, {}).get("period_id")
        if not actual:
            aliases = [k for k, h in headers.items() if matches_period(key, h)]
            if len(aliases) != 1:
                return []
            actual = aliases[0]
        if actual not in headers or actual in keys:
            return []
        keys[actual] = key
    published = [keys.get(h, h) for h in headers]
    if question is None and requirement is None:
        return published
    points = {
        k: _point(h, observed.get(k, {}), k, ())
        for k, h in zip(published, headers.values(), strict=True)
    }
    return horizon_keys(published, points, question, requirement=requirement)


def _physical_page(axis, headers, coverage, observed, requested, missing):
    """Use the same published key on all pages, including a retry of a blank."""
    aliases = {}
    for year in set(coverage["expected"]) | observed.keys() | set(requested or ()):
        if not re.fullmatch(r"\d{4}", year) or year in headers:
            continue
        candidates = [k for k, h in headers.items() if matches_period(year, h)]
        source = observed.get(year)
        if not candidates and (not source or source.get("period_id") == year):
            continue
        if (
            len(candidates) != 1
            or not re.fullmatch(r"\d{4}-\d{2}-\d{2}", candidates[0])
            or axis.get("grain") in ("quarter", "month", "day")
            or source
            and (source.get("period_id") != candidates[0] or not matches_period(year, source))
        ):
            raise Gap("Не подтверждён годовой ключ календаря", "ambiguous")
        aliases[year] = candidates[0]
    if not aliases:
        return coverage, observed, requested, missing

    def physical(keys):
        result = [aliases.get(k, k) for k in keys]
        if len(set(result)) != len(set(keys)):
            raise Gap("Повторный ключ календаря", "ambiguous")
        return result

    def rekey(mapping):
        return dict(zip(physical(mapping), mapping.values(), strict=True))

    coverage = {
        **coverage,
        **{k: physical(coverage[k]) for k in ("expected", "required", "unavailable")},
        "bound": rekey(coverage["bound"]),
    }
    reasons = []
    for reason in missing:
        key, sep, message = reason.partition(":")
        reasons.append(aliases.get(key, key) + sep + message)
    return coverage, rekey(observed), physical(requested) if requested else requested, reasons


def _page_history(st, task, coverage, req, axis, published, signature):
    """Only reads of this part, publication and calendar may supply earlier points."""
    reads, missing = [], set()
    for series in st.get("series", {}).values():
        binding = series.get("binding", {})
        peer = series["coverage"]
        if (
            series["identity"] != st["identity"]
            or series["axis_id"] != axis
            or binding.get("revision") != req["revision"]
            or peer not in task["reads"]
            or any(
                peer.get(k) != coverage.get(k) for k in ("part", "row_key", "sheet", "dimensions")
            )
        ):
            continue
        if set(series["published"]) != set(published) or binding.get("axis_signature") != signature:
            raise Gap("Изменился календарь страниц ряда", "ambiguous")
        reads.append(peer)
        missing.update(binding["missing"])
    return reads, missing


def selection_requirement(req):
    """Endpoints name operands. They need not define the range of a separate display."""
    if not set(req["operations"]) & OPERAND_ROLES.keys():
        return req
    return {
        **req,
        "conditions": [
            p
            for p in req["conditions"]
            if not p.get("implicit")
            or req.get("series")
            and not req.get("all_years")
            and len(p["value"]) > 1
        ],
    }


def bind_calendar(series, requirement, *, full_axis):
    """Apply the accepted rules to headers before consulting availability or values."""
    req = selection_requirement(requirement)
    calendar = series["calendar"]
    base = series["published"] if full_axis else series["window"]
    keys = sorted(base, key=lambda k: calendar[k]["end_date"] or k)
    if full_axis:
        if not keys:
            raise Gap("Не подтверждён полный календарь выбранного ряда", "ambiguous")
        horizon_keys(keys, calendar, "", requirement=req)
    steps = expected_steps("", origin="selection", requirement=req)
    selected, removed, params = select(
        {"selected": keys, "excluded": {}}, calendar, steps, "", requirement=req
    )
    return {
        "revision": req["revision"],
        "conditions": req["conditions"],
        "forbidden_inputs": req.get("forbidden_inputs", []),
        "full_axis": full_axis,
        "required": selected,
        "excluded": removed,
        "steps": steps,
        "parameters": params,
    }


def _bind_page(record, req, full_axis, requested, earlier_missing):
    try:
        binding = bind_calendar(record, req, full_axis=full_axis)
    except Gap as error:
        # The page can still be explored or completed. Unknown phases and
        # unresolved ordinals authorize neither display nor reduction.
        binding = {
            "revision": req["revision"],
            "full_axis": full_axis,
            "error": [error.reason, error.status],
            "required": record["window"],
        }
    calendar, coverage = record["calendar"], record["coverage"]
    required = binding["required"]
    unavailable = [k for k in required if not calendar[k].get("ref")]
    attempted = set(requested if requested is not None else coverage["expected"])
    attempted.update(earlier_missing)
    binding["missing"] = [k for k in unavailable if k in attempted]
    binding["unread"] = [k for k in unavailable if k not in attempted]
    record["coverage"] = {
        **coverage,
        "required": required,
        "unavailable": unavailable,
    }
    return binding


def save_scope(
    st,
    job,
    snap,
    coverage,
    row_axes,
    observed,
    question,
    task,
    missing=(),
    *,
    requested=None,
    independent=False,
):
    axes = {(o.get("timeline") or {}).get("axis_id") for o in observed.values()}
    if len(axes) != 1 or None in axes:
        return {}
    axis = axes.pop()
    matching = [a for a in row_axes if a["id"] == axis]
    entries = [p for a in matching for p in a.get("periods", ())]
    if len(entries) > 256:
        raise Gap("Календарь длиннее 256 ключей", "partial")
    headers = {p["period_key"]: p for p in entries}
    if len(headers) != len(entries):
        return {}
    reqs = task.get("requirements")
    req = reqs[coverage["part"] - 1] if reqs else None
    signature = None
    if req and len(matching) == 1:
        signature = make_ref(
            "axis", job, snap, {"grain": matching[0].get("grain"), "headers": headers}
        )
        coverage, observed, requested, missing = _physical_page(
            matching[0], headers, coverage, observed, requested, missing
        )
    expected = list(dict.fromkeys(coverage["expected"]))
    if task.get("parts"):
        fragment = task["parts"][coverage["part"] - 1]["quote"]
    else:
        fragment = question
    published = published_window(expected, row_axes, observed)
    full_axis = needs_calendar(req, independent=independent) if req else all_years(fragment)
    if full_axis:
        if not published:
            return {}
        window = published_window(expected, row_axes, observed, fragment, requirement=req)
    else:
        window = _window(expected, fragment, headers, observed, req)
    # FCB may publish a strictly annual axis without dates. This is a
    # chronological order, never evidence for a particular start or end date.
    ordinal = (
        len(matching) == 1
        and matching[0].get("grain") == "year"
        and bool(headers)
        and all(re.fullmatch(r"[0-9]{4}", k) for k in headers)
        and set(expected) <= headers.keys()
        and all(o.get("period_id") in headers for o in observed.values())
        and all(
            not t.get("start_date") and not t.get("end_date")
            for t in [*entries, *[o.get("timeline") or {} for o in observed.values()]]
        )
    )
    if len(window) > 32:
        raise Gap("Область ответа длиннее 32 ключей", "partial")
    if req and not coverage["bound"]:
        # An observed blank still has an axis. Keep any declared dimensions
        # so a page with no usable numbers cannot erase them.
        dimensions = dict(coverage["dimensions"])
        dimensions.setdefault("axis_id", axis)
        scenarios = {phase_and_scenario(o)[1] for o in observed.values()}
        if len(scenarios) == 1 and None not in scenarios:
            dimensions.setdefault("scenario", scenarios.pop())
        coverage = {**coverage, "dimensions": dimensions}
    earlier_missing = set()
    if requested and task.get("reads"):
        observed = dict(observed)
        if req:
            reads, earlier_missing = _page_history(
                st, task, coverage, req, axis, published, signature
            )
            task = {**task, "reads": reads}
        coverage = complete_page(task, st, coverage, observed, window, requested)
    calendar = {}
    for key in window:
        options = [o for o in observed.values() if matches_period(key, o)]
        if len(options) > 1:
            return {}
        obs = options[0] if options else {}
        actual = obs.get("period_id", key)
        if not obs and actual not in headers:
            candidates = [k for k, h in headers.items() if matches_period(key, h)]
            if len(candidates) > 1:
                return {}
            if candidates:
                actual = candidates[0]
        header = headers.pop(actual, {})
        point = _point(header, obs, key, missing)
        point["ref"] = coverage["bound"].get(key)
        if point["ref"]:
            point["reason"] = None
        calendar[key] = point
    # Calendar-only groups may affect ordinal counting but cannot contribute values.
    for key, entry in headers.items():
        if key in calendar:
            return {}
        calendar[key] = _point(entry, {}, key, ())
    if ordinal:
        for entry in entries:
            key = entry["period_key"]
            if calendar[key]["phase"] in {"actual", "forecast"}:
                calendar[key]["ordinal_year"] = int(key)
    window.sort(key=lambda k: calendar[k]["end_date"] or k)
    record = {
        "coverage": coverage,
        "calendar": calendar,
        "axis_id": axis,
        "published": published,
        "window": window,
        "identity": st["identity"],
        "quote": fragment,
    }
    # Keep the handle of the underlying page, including its original coverage.
    # Applying the task's obligations must not re-key an unchanged data source.
    ref = make_ref("r", job, snap, record)
    if req:
        record["binding"] = _bind_page(record, req, full_axis, requested, earlier_missing)
        record["binding"]["axis_signature"] = signature
    root = {"parent_ref": None, "series_ref": ref, "selected": window, "excluded": {}, "select": []}
    scope_ref = make_ref("s", job, snap, root)
    store_record(st, "series", ref, record)
    if req and st["series"][ref].get("binding") != record["binding"]:
        # The same read may be issued in a new turn. Replace only this page's
        # current binding. Existing facts and earlier scopes keep their proofs.
        st["series"][ref] = deepcopy(record)
    store_record(st, "scopes", scope_ref, root)
    return {
        "refs": {"scope_ref": scope_ref, "series_ref": ref, "parent_ref": None},
        "parameters": condition_parameters(req["conditions"]) if req else parameters(question),
    }


def confirmed_window(memory, scope_ref):
    """A new handle may represent the same verified sources, never just the same years."""
    pending = memory.get("pending_selection")
    active = [pending] if pending else memory.get("scope_focus", [])
    data = memory.get("data_v2", {})

    def witnesses(ref):
        scope = data.get("scopes", {}).get(ref)
        if not scope:
            return set()
        calendar = data["series"][scope["series_ref"]]["calendar"]
        points = {calendar[k].get("ref") for k in scope["selected"]}
        return points if None not in points else set()

    points = witnesses(scope_ref)
    return bool(points and any(witnesses(r.get("scope_ref")) == points for r in active))


def check_saved_selection(st, ref):
    """Recheck each positional edit against its source, including older checkpoints."""
    scope = st["scopes"][ref]
    while parent_ref := scope.get("parent_ref"):
        parent = st["scopes"][parent_ref]
        series = st["series"][scope["series_ref"]]
        if parent["series_ref"] != scope["series_ref"]:
            raise Gap("Изменился исходный ряд отбора", "unavailable")
        if binding := scope.get("binding"):
            replay = select(
                parent,
                series["calendar"],
                scope["select"],
                "",
                requirement=binding,
                binary=binding.get("binary", False),
            )
            if replay != (scope["selected"], scope["excluded"], scope["parameters"]):
                raise Gap("Уточните периоды сохранённого отбора", "ambiguous")
            ref, scope = parent_ref, parent
            continue
        # An older edit might have retained only explicit years. Check the
        # question that created it even when its recorded steps lack a count.
        # Distinct requests can share the same execution and handle. A valid
        # earlier creation cannot vouch for a later edit that lost a qualifier.
        fragments = {
            r["fragment"]
            for r in st.get("results", {}).values()
            if r.get("scope_ref") == ref and r["proposal"]["scope"] == parent_ref
        }
        if scope.get("instruction"):
            fragments.add(scope["instruction"])
        for fragment in sorted(fragments or {series["quote"]}):
            steps = [*scope["select"], *expected_steps(fragment)]
            if not any("from" in rule for step in steps for rule in step.values()):
                continue
            keys, removed, params = select(parent, series["calendar"], scope["select"], fragment)
            if (keys, removed, params) != (
                scope["selected"],
                scope["excluded"],
                scope["parameters"],
            ):
                raise Gap("Уточните периоды сохранённого отбора", "ambiguous")
        ref, scope = parent_ref, parent
    if scope["selected"] != st["series"][scope["series_ref"]]["window"] or scope["excluded"]:
        raise Gap("Изменена исходная область отбора", "unavailable")


def calendar_selection(series, fragment, *, requirement=None):
    """Start at the published axis. Subsequent rules count inside the preceding selection."""
    steps = expected_steps(fragment, origin="selection", requirement=requirement)
    if not steps:
        return [], None
    if not series or not series.get("published"):
        raise Gap("Не подтверждён полный календарь отбора", "ambiguous")
    origin = {"selected": series["published"], "excluded": {}}
    keys, _, _ = select(origin, series["calendar"], steps, fragment, requirement=requirement)
    return steps, keys


def display_selection(st, saved, fragment, *, requirement=None):
    """Prove the direct display independently of the page used for exploration."""
    refs = saved.get("refs", {})
    try:
        series = st["series"][refs["series_ref"]] if refs else None
        if requirement:
            if not series:
                return refs, [] if requirement["conditions"] or needs_calendar(
                    requirement
                ) else None
            requirement = selection_requirement(requirement)
            binding = series["binding"]
            if binding.get("error") or binding["revision"] != requirement["revision"]:
                return refs, []
            steps, keys = binding["steps"], binding["required"]
            if (
                len(keys) == 1
                and keys == series["window"]
                and len(steps) == 1
                and requirement["conditions"][0].get("implicit")
            ):
                # A single named point is a drill-down, not a replacement
                # of the last confirmed selection. Its coverage is exact.
                return refs, None
        else:
            steps, keys = calendar_selection(series, fragment)
        if not steps and not (requirement and requirement.get("forbidden_inputs")):
            return refs, None
        calendar = series["calendar"]
        parent = st["scopes"][refs["scope_ref"]]
        if set(keys) < set(parent["selected"]):
            # A confirmed subset must also be the continuation after a broad
            # read. Preserve its parent for undo, as for an explicit compute.
            chosen, removed, params = select(
                parent, calendar, steps, fragment, requirement=requirement
            )
            if set(chosen) != set(keys):
                return refs, []
            scope = {
                "series_ref": refs["series_ref"],
                "parent_ref": refs["scope_ref"],
                "selected": chosen,
                "excluded": removed,
                "parameters": params,
                "select": steps,
            }
            ref = make_ref("s", *st["identity"][3:5], scope)
            if requirement:
                scope["binding"] = binding
            store_record(st, "scopes", ref, scope)
            refs = {**refs, "scope_ref": ref, "parent_ref": scope["parent_ref"]}
        return refs, keys
    except Gap:
        # A binary operation may still prove its two inputs on this read.
        return refs, []
