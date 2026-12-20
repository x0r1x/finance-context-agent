"""Versioned reference store for one snapshot. Nulls are calendar members, never zeros."""

import re
from copy import deepcopy

from .data_contract import Gap, make_ref, phase_and_scenario
from .period_scope import matches_period
from .scope_select import parameters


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


def _window(expected, question, entries):
    """A narrower request must not lose years in a stated annual interval."""
    if not all(re.fullmatch(r"\d{4}", key) for key in expected):
        return expected
    required = set(expected)
    for lo, hi in re.findall(r"\b(\d{4})\s*(?:[–—-]|по|to|through)\s*(\d{4})\b", question):
        if 0 <= int(hi) - int(lo) < 32 and any(lo <= k <= hi for k in expected):
            required.update(str(i) for i in range(int(lo), int(hi) + 1))
    for p in parameters(question).values():
        if p["action"] == "keep" and p["unit"] == "year" and not p["phase"]:
            annual = [k for k in entries if re.fullmatch(r"\d{4}", k)] or expected
            start = (
                int(max(annual)) - p["value"] + 1 if p["position"] == "last" else int(min(annual))
            )
            required.update(str(start + i) for i in range(p["value"]))
    return sorted(required)


def save_scope(st, job, snap, coverage, row_axes, observed, question, task, missing=()):
    axes = {(o.get("timeline") or {}).get("axis_id") for o in observed.values()}
    if len(axes) != 1 or None in axes:
        return {}
    axis = axes.pop()
    entries = [p for a in row_axes if a["id"] == axis for p in a.get("periods", ())]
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
    window = _window(expected, fragment, headers)
    if len(window) > 32:
        raise Gap("Область ответа длиннее 32 ключей", "partial")
    calendar = {}
    for key in window:
        options = [o for o in observed.values() if matches_period(key, o)]
        if len(options) > 1:
            return {}
        obs = options[0] if options else {}
        actual = obs.get("period_id", key)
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
    window.sort(key=lambda k: calendar[k]["end_date"] or k)
    record = {
        "coverage": coverage,
        "calendar": calendar,
        "axis_id": axis,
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
