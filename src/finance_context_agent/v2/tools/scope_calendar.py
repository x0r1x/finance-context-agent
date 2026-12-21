"""Versioned reference store for one snapshot. Nulls are calendar members, never zeros."""

import re
from copy import deepcopy

from .coverage import complete_page
from .data_contract import Gap, make_ref, norm, phase_and_scenario
from .period_scope import matches_period
from .scope_request import all_years, horizon_phase, year_horizon
from .scope_select import (
    annual_key,
    expected_steps,
    filtered,
    parameters,
    requested_year_count,
    select,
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


def _window(expected, question, entries, observed):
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
    for p in parameters(question).values():
        if p["action"] != "keep":
            continue
        if p["unit"] == "periods" and all(re.fullmatch(r"\d{4}", k) for k in p["value"]):
            required.update(annual.get(year, year) for year in p["value"])
        if p["unit"] == "year" and not p["phase"]:
            start = (
                int(max(annual)) - p["value"] + 1 if p["position"] == "last" else int(min(annual))
            )
            for year in range(start, start + p["value"]):
                required.add(annual.get(str(year), str(year)))
    return sorted(required)


def horizon_keys(published, calendar, question):
    keys = filtered(published, calendar, horizon_phase(question))
    if year_horizon(question) and any(not annual_key(k, calendar[k]) for k in keys):
        raise Gap("Не подтверждена годовая частота выбранного ряда", "ambiguous")
    if count := requested_year_count(question):
        years = {annual_key(k, calendar[k]) for k in keys}
        if (
            len(keys) != count
            or len(years) != count
            or None in years
            or int(max(years)) - int(min(years)) + 1 != count
        ):
            raise Gap("Уточните границы ряда. Не подтверждено запрошенное число лет", "ambiguous")
    return keys


def check_horizon_axis(row, axes, selected, question):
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
    annual = year_horizon(question) or requested_year_count(question)
    opposite = {"actual": "forecast", "forecast": "actual"}.get(horizon_phase(question))
    for axis in available:
        other_grain = annual and axis.get("grain") in ("month", "day", "quarter")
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


def published_window(expected, row_axes, observed, question=None):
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
    if question is None:
        return published
    points = {
        k: _point(h, observed.get(k, {}), k, ())
        for k, h in zip(published, headers.values(), strict=True)
    }
    return horizon_keys(published, points, question)


def save_scope(
    st, job, snap, coverage, row_axes, observed, question, task, missing=(), *, requested=None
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
    expected = list(dict.fromkeys(coverage["expected"]))
    if task.get("parts"):
        fragment = task["parts"][coverage["part"] - 1]["quote"]
    else:
        fragment = question
    published = published_window(expected, row_axes, observed)
    if all_years(fragment):
        if not published:
            return {}
        window = published_window(expected, row_axes, observed, fragment)
    else:
        window = _window(expected, fragment, headers, observed)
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
    if requested and task.get("reads"):
        observed = dict(observed)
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
    ref = make_ref("r", job, snap, record)
    root = {"parent_ref": None, "series_ref": ref, "selected": window, "excluded": {}, "select": []}
    scope_ref = make_ref("s", job, snap, root)
    store_record(st, "series", ref, record)
    store_record(st, "scopes", scope_ref, root)
    return {
        "refs": {"scope_ref": scope_ref, "series_ref": ref, "parent_ref": None},
        "parameters": parameters(question),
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


def calendar_selection(series, fragment):
    """Start at the published axis. Subsequent rules count inside the preceding selection."""
    steps = expected_steps(fragment, origin="selection")
    if not steps:
        return [], None
    if not series or not series.get("published"):
        raise Gap("Не подтверждён полный календарь отбора", "ambiguous")
    origin = {"selected": series["published"], "excluded": {}}
    keys, _, _ = select(origin, series["calendar"], steps, fragment)
    return steps, keys


def display_selection(st, saved, fragment):
    """Prove the direct display independently of the page used for exploration."""
    refs = saved.get("refs", {})
    try:
        series = st["series"][refs["series_ref"]] if refs else None
        steps, keys = calendar_selection(series, fragment)
        if not steps:
            return refs, None
        calendar = series["calendar"]
        parent = st["scopes"][refs["scope_ref"]]
        if set(keys) < set(parent["selected"]):
            # A confirmed subset must also be the continuation after a broad
            # read. Preserve its parent for undo, as for an explicit compute.
            chosen, removed, params = select(parent, calendar, steps, fragment)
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
            store_record(st, "scopes", ref, scope)
            refs = {**refs, "scope_ref": ref, "parent_ref": scope["parent_ref"]}
        return refs, keys
    except Gap:
        # A binary operation may still prove its two inputs on this read.
        return refs, []
