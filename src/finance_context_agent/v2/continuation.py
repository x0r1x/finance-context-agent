"""Reconcile a follow-up with the last displayed scope and one unfinished request."""

import re

from .tools.coverage import source_ref
from .tools.data_contract import Gap, make_ref, norm
from .tools.question_scope import names_sheet, without_titles
from .tools.scope_calendar import store_record
from .tools.scope_request import all_years, check_measure, named_subject, operations
from .tools.scope_select import expected_steps, select, selection_subject
from .tools.selection import check_subject

_RESTORE = re.compile(
    r"\b(?:отмен\w*|сним\w*|убер\w*)\s+(?:последн\w*\s+)?(?:отбор\w*|фильтр\w*|исключени\w*)"
    r"|\b(?:верн\w*|восстанов\w*)\s+(?:все\s+|исходн\w*\s+|прежн\w*\s+)?"
    r"(?:год\w*|период\w*|выборк\w*|как было)"
    r"|\b(?:undo|restore|(?:remove|cancel|clear) (?:the )?(?:filter|selection|exclusion))\b"
)
_SAME = re.compile(
    r"\b(?:(?:т[еоау]|тех|том|тем|тот|той|эт\w*)\s+же|оставш\w*|"
    r"(?:эт\w*|прежн\w*|выбранн\w*)\s+(?:год\w*|лет|период\w*|окн\w*|выборк\w*)|"
    r"(?:same|those|these|remaining|selected)\s+(?:\w+\s+)?"
    r"(?:years?|periods?|window|selection|range|months?|quarters?))\b"
)
_DATE = re.compile(r"\b\d{4}\b")


def _restore(text):
    match = _RESTORE.search(text)
    if match and re.search(r"\b(?:не|not|don't)\s+$", text[: match.start()]):
        raise Gap("Уточните, нужно ли отменить отбор", "ambiguous")
    return bool(match)


def _basis(memory, ref):
    data = memory.get("data_v2", {})
    scope = data.get("scopes", {}).get(ref)
    series = scope and data.get("series", {}).get(scope["series_ref"])
    if (
        not series
        or series["identity"] != data.get("identity")
        or series["identity"][3:5] != [memory.get("active_job"), memory.get("fcb_etag")]
    ):
        raise Gap("Нет подтверждённой выборки в текущей публикации", "unavailable")
    return series["coverage"]


def _project(data, ref, question):
    """Apply the original instruction once. Never guess between different origins."""
    base = data["scopes"][ref]
    calendar = data["series"][base["series_ref"]]["calendar"]
    steps = expected_steps(question)
    if not steps:
        return base
    try:
        chosen, removed, params = select(base, calendar, steps, question)
    except Gap:
        # A repeated request can already be satisfied by the parent's selection.
        select(base, calendar, [], question)
        return base
    other = expected_steps(question, origin="selection")
    if other != steps and select(base, calendar, other, question)[0] != chosen:
        raise Gap("Уточните начало отсчёта — весь календарь или выбранные годы", "ambiguous")
    return {
        "series_ref": base["series_ref"],
        "parent_ref": ref,
        "selected": chosen,
        "excluded": removed,
        "parameters": params,
        "select": steps,
    }


def _save(memory, scope):
    """Persist a reversible selection; this does not create a calculation or evidence."""
    data = memory["data_v2"]
    ref = make_ref("s", *data["identity"][3:5], scope)
    if ref not in data["scopes"]:
        data = {**data, "scopes": dict(data["scopes"])}
        store_record(data, "scopes", ref, scope)
        memory["data_v2"] = data
    return {
        "scope_ref": ref,
        "series_ref": scope["series_ref"],
        "parent_ref": scope["parent_ref"],
    }


def interrupted(memory, question):
    """Never replace a pending change with the text of an unsuccessful follow-up."""
    prior = memory.get("pending_selection")
    text = without_titles(question)
    active = memory.get("scope_focus", [])
    data = memory.get("data_v2", {})
    try:
        if _restore(text):
            return {k: v for k, v in memory.items() if k != "pending_selection"}
    except Gap:
        return memory
    if prior and prior["question"] == question or not _expected_change(text):
        return memory
    pending = {"question": question[:2048]}
    updated = {**memory, "pending_selection": pending}
    try:
        if len(active) == 1:
            original = _basis(memory, active[0]["scope_ref"])
            check_measure(question, original["label"])
            check_subject(
                {"quote": selection_subject(question)}, original, list(data["rows"].values())
            )
        if prior and not prior.get("scope_ref"):
            pending["source_question"] = prior.get("source_question", prior["question"])
            return updated
        if len(active) != 1 or len(question) > 2048 or all_years(question):
            return updated
        base = prior or active[0]
        _basis(memory, base["scope_ref"])
        scope = _project(data, base["scope_ref"], question)
        pending.update(_save(updated, scope), selected=scope["selected"])
    except Gap:
        pass  # No unique interpretation. Only the request survives.
    return updated


def _expected_change(text):
    try:
        return bool(expected_steps(text) or all_years(text))
    except Gap:
        return True


def _points(data, scope):
    series = data["series"][scope["series_ref"]]
    if series["identity"] != data["identity"]:
        raise Gap("Выборка другой публикации или сессии", "unavailable")
    points = {}
    for key in scope["selected"]:
        entry = series["calendar"][key]
        ref = entry["ref"]
        item = data["obs"].get(ref)
        if not item or not item.get("usable"):
            raise Gap("Не подтверждён источник за период " + key, "missing")
        source = item["citation"]
        begin, end = entry["start_date"], entry["end_date"]
        period = (source["period_id"], begin, end, None if begin and end else series["axis_id"])
        points[ref] = (
            period,
            entry["phase"],
            entry["scenario"],
            norm(source.get("report")),
            norm(source.get("perimeter")),
        )
    if len(points) != len(scope["selected"]) or len(set(points.values())) != len(points):
        raise Gap("Неоднозначные периоды выборки", "ambiguous")
    return points


def _target(memory, proposed, question, *, final, turn=None):
    """Return the selection a dependent answer must use, independent of read handles."""
    text = without_titles(question)
    same = _SAME.search(text)
    restore = _restore(text)
    active = memory.get("scope_focus", [])
    pending = memory.get("pending_selection")
    if not active and not pending and not same:
        return None
    data = memory["data_v2"]
    row = data["series"][proposed["series_ref"]]["coverage"]
    named = named_subject(question, row["label"])
    standalone = named and not same and not restore
    if standalone and (_DATE.search(text) or all_years(text)):
        return None
    if pending and not restore:
        if not pending.get("scope_ref"):
            if standalone:
                return None
            raise Gap("Уточните показатель и годы незавершённого отбора", "ambiguous")
        active = [pending]
    if len(active) != 1:
        if standalone:
            return None
        raise Gap("Уточните исходный ряд и годы отбора", "ambiguous")
    base = active[0]["scope_ref"]
    original = _basis(memory, base)
    switched = (row["row_key"], row["sheet"]) != (original["row_key"], original["sheet"])
    if switched and not (
        named or names_sheet(question, row["sheet"]) and row["label"] == original["label"]
    ):
        raise Gap("Подтвердите смену показателя или листа", "ambiguous")
    if (
        switched
        and turn
        and any(data["obs"][ref].get("turn") != turn for ref in _points(data, proposed))
    ):
        raise Gap("Заново прочитайте периоды нового показателя", "ambiguous")
    if switched and not same and not restore:
        if not _DATE.search(text) and not expected_steps(text):
            series = data["series"][proposed["series_ref"]]
            if set(proposed["selected"]) != set(series.get("published", [])):
                raise Gap(
                    "Для нового показателя уточните период или прочитайте весь ряд", "ambiguous"
                )
        return None
    if restore:
        if not pending:
            base = active[0].get("parent_ref")
            if not base:
                raise Gap("Для отмены нужен родитель подтверждённой выборки", "ambiguous")
        _basis(memory, base)
        target = data["scopes"][base]
    else:
        # A new window or a point question is not a reduction on the old window.
        endpoints = len(_DATE.findall(text)) == 2 and operations(text) & {"sub", "pct_change"}
        if not same and (
            all_years(text) or endpoints or _DATE.search(text) and not expected_steps(text)
        ):
            return None
        target = _project(data, base, question)
    actual = _points(data, proposed)
    wanted = _points(data, target)
    matches = set(actual.values()) == set(wanted.values()) if switched else actual == wanted
    if not matches:
        # Before compute an explicitly requested change still needs its input.
        if not final and not restore and actual == _points(data, data["scopes"][base]):
            return None
        raise Gap(
            "Нужны периоды сохранённого отбора: " + ", ".join(target["selected"]), "ambiguous"
        )
    return proposed if switched else target


def check_continuation(memory, proposed, question):
    scope = memory.get("data_v2", {}).get("scopes", {}).get(proposed)
    if scope:
        _target(memory, scope, question, final=False)


def check_display(memory, question, parts, facts, turn):
    """Only displayed inputs can satisfy a selection. Extra navigation remains unrestricted."""
    data = memory.get("data_v2", {})
    for part in parts.parts:
        direct = {}
        for ref in part.refs:
            fact = facts[ref]
            key = fact.get("refs", {}).get("scope_ref")
            if not key:
                if fact.get("coverage") and (
                    memory.get("pending_selection") or _SAME.search(without_titles(question))
                ):
                    raise Gap("Не удалось подтвердить календарь отбора", "ambiguous")
                continue
            scope = data["scopes"][key]
            if not _target(memory, scope, question, final=True, turn=turn):
                continue
            points = set(_points(data, scope))
            used = {source_ref(c) for c in fact["citations"]}
            if fact.get("direct_read"):
                direct.setdefault(key, set()).update(used)
            elif fact.get("operation") not in {"sub", "pct_change"} and used != points:
                raise Gap("В расчёте использованы другие периоды", "ambiguous")
        for key, used in direct.items():
            if used != set(_points(data, data["scopes"][key])):
                raise Gap("Показаны не все выбранные периоды", "ambiguous")


def confirmed_refs(memory, refs, question):
    """An equivalent read must not erase the reversible parent of an earlier filter."""
    scope = memory["data_v2"]["scopes"][refs["scope_ref"]]
    target = _target(memory, scope, question, final=True)
    return _save(memory, target) if target and target != scope else refs
