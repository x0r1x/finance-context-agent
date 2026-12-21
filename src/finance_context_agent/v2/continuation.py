"""Reconcile a follow-up with the last displayed scope and one unfinished request."""

import re

from .tools.coverage import source_ref
from .tools.data_contract import Gap, make_ref, norm
from .tools.question_scope import _MODIFIER, names_sheet, without_titles
from .tools.scope_calendar import store_record
from .tools.scope_request import all_years, check_measure, named_subject, operations
from .tools.scope_select import annual_key, expected_steps, parameters, select, selection_subject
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
_PREVIOUS = re.compile(
    r"\b(?:годом раньше|на год раньше|предыдущ\w* год\w*|(?:a|one) year earlier|previous year)\b"
)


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
    except Gap as original:
        # A repeated request can already be satisfied by the parent's selection.
        try:
            select(base, calendar, [], question)
        except Gap:
            raise original from None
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
    if prior and prior["question"] == question:
        return memory
    try:
        steps = expected_steps(question)
        if not steps:
            return memory
        # A date interval in a separate query is not an attempted filter edit.
        params = parameters(question)
        if len(steps) == 1 and (key := steps[0].get("keep", {}).get("periods")):
            if params[key].get("implicit"):
                if (
                    active
                    or prior
                    or len(question) > 2048
                    or operations(question) & {"sub", "pct_change"}
                ):
                    return memory
                window = {"question": question, "periods": params[key]["value"]}
                return {**memory, "requested_window": window}
    except Gap:
        pass  # Preserve an ambiguous selection verbatim for clarification.
    pending = {"question": question[:2048]}
    updated = {**memory, "pending_selection": pending}
    try:
        if len(active) == 1:
            original = _basis(memory, active[0]["scope_ref"])
            check_measure(question, original["label"])
            check_subject(
                {"quote": selection_subject(question)}, original, list(data["rows"].values())
            )
        window = memory.get("requested_window")
        if window or prior and not prior.get("scope_ref"):
            source = window or prior
            pending["source_question"] = source.get("source_question", source["question"])
            return updated
        if len(active) != 1 or len(question) > 2048 or all_years(question):
            return updated
        base = prior or active[0]
        _basis(memory, base["scope_ref"])
        scope = _project(data, base["scope_ref"], question)
        pending.update(_save(updated, scope), selected=scope["selected"])
    except Gap as error:
        pending["reason"] = error.reason
    return updated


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
        # Without dates only a verified annual calendar can bridge different axes.
        comparable = begin and end or entry.get("ordinal_year") is not None
        period = (source["period_id"], begin, end, None if comparable else series["axis_id"])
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


def _full_series(series, proposed):
    if set(proposed["selected"]) != set(series.get("published", [])):
        raise Gap("Уточните период или прочитайте весь ряд нового показателя", "ambiguous")
    return proposed


def _variant(text, previous, label):
    """Bind an elliptical inclusion/exclusion to the base of the earlier measure."""
    clauses = list(_MODIFIER.finditer(selection_subject(text)))
    if not clauses or _DATE.search(text):
        return False
    if len(clauses) != 1:
        raise Gap("Уточните состав показателя", "ambiguous")
    [request] = clauses
    current = norm(label)
    marker = _MODIFIER.search(current)
    if not marker or bool(marker["exclude"]) != bool(request["exclude"]):
        raise Gap("Уточните, какой вариант показателя нужен", "ambiguous")
    base = current[: marker.start()].strip()
    component = current[marker.end() :].strip()
    clause = request.string[request.end() :].strip(" .?!")
    tail = _SAME.search(clause)
    if tail:
        clause = re.sub(
            r"\s+(?:за|на|для|по|for|on|in|over)(?: the)?$", "", clause[: tail.start()].strip()
        )

    # The request may be in English while the workbook labels are in Russian.
    def term(value):
        return re.sub(r"\b(?:субсиди(?:й|ями|и)|subsid(?:y|ies))\b", "subsidy", value)

    previous = norm(previous)
    before = _MODIFIER.search(previous)
    if (
        not base
        or not before
        or not re.search(r"(?<!\w)" + re.escape(base) + "$", previous[: before.start()].strip())
        or not component
        or term(component) != term(clause)
    ):
        raise Gap("Не подтверждено условие для выбранного показателя", "ambiguous")
    return True


def _previous_year(data, base, proposed):
    def year(scope):
        series = data["series"][scope["series_ref"]]
        if len(scope["selected"]) == 1:
            key = scope["selected"][0]
            return annual_key(key, series["calendar"][key])
        return None

    before, now = year(base), year(proposed)
    if not before or not now or int(now) != int(before) - 1:
        raise Gap("Нужен год, предшествующий показанному", "ambiguous")
    old, new = (
        next(iter(_points(data, base).values())),
        next(iter(_points(data, proposed).values())),
    )
    if old[2:] != new[2:]:
        raise Gap("Уточните сценарий, отчёт и периметр", "ambiguous")
    return proposed


def _target(memory, proposed, question, *, final, turn=None):
    """Return the selection a dependent answer must use, independent of read handles."""
    text = without_titles(question)
    same = _SAME.search(text)
    restore = _restore(text)
    active = memory.get("scope_focus", [])
    pending = memory.get("pending_selection")
    window = memory.get("requested_window")
    if not active and not pending and not same and not window:
        return None
    data = memory["data_v2"]
    series = data["series"][proposed["series_ref"]]
    row = series["coverage"]
    named = named_subject(question, row["label"])
    standalone = named and not same and not restore
    if standalone and (_DATE.search(text) or all_years(text)):
        return None
    if pending and not restore:
        if not pending.get("scope_ref"):
            source = pending.get("source_question", pending["question"])
            repeated = named_subject(source, row["label"]) or any(
                _basis(memory, r["scope_ref"])["row_key"] == row["row_key"] for r in active
            )
            if standalone and not repeated:
                return _full_series(series, proposed)
            raise Gap("Уточните показатель и годы незавершённого отбора", "ambiguous")
        active = [pending]
    if window and not active:
        # No observation is inherited here. Reuse only explicit user constraints.
        prior = window["question"]
        related = same and _variant(text, prior, row["label"]) or named_subject(prior, row["label"])
        if not related and standalone:
            return _full_series(series, proposed)
        if not related or set(proposed["selected"]) != set(window["periods"]):
            raise Gap("Уточните исходный показатель и указанные годы", "ambiguous")
        return proposed
    if len(active) != 1:
        if standalone:
            return None
        raise Gap("Уточните исходный ряд и годы отбора", "ambiguous")
    base = active[0]["scope_ref"]
    original = _basis(memory, base)
    switched = (row["row_key"], row["sheet"]) != (original["row_key"], original["sheet"])
    sheet_change = names_sheet(question, row["sheet"]) and row["label"] == original["label"]
    variant = same and _variant(text, original["label"], row["label"])
    if switched and not (named or sheet_change or variant):
        raise Gap("Подтвердите смену показателя или листа", "ambiguous")
    if (
        switched
        and turn
        and any(data["obs"][ref].get("turn") != turn for ref in _points(data, proposed))
    ):
        raise Gap("Заново прочитайте периоды нового показателя", "ambiguous")
    if switched and not sheet_change and not same and not restore:
        if not _DATE.search(text) and not expected_steps(text):
            return _full_series(series, proposed)
        return None
    if restore:
        if not pending:
            base = active[0].get("parent_ref")
            if not base and all_years(text):
                return _full_series(series, proposed)
            if not base:
                raise Gap("Для отмены нужен родитель подтверждённой выборки", "ambiguous")
        _basis(memory, base)
        target = data["scopes"][base]
    else:
        # A new window or a point question is not a reduction on the old window.
        if _PREVIOUS.search(text):
            return _previous_year(data, data["scopes"][base], proposed)
        endpoints = len(_DATE.findall(text)) == 2 and operations(text) & {"sub", "pct_change"}
        if not same and (all_years(text) or endpoints):
            return None
        if not same and _DATE.search(text):
            steps = expected_steps(text)
            if not steps or len(steps) == 1 and "periods" in steps[0].get("keep", {}):
                # A named replacement window may include previously excluded years.
                # The compute contract checks its explicit list or range independently.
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


def reconcile_reads(memory, question, task):
    """A wide exploratory page cannot undo verified exclusions on a subsequent exact read."""
    reads = task.get("reads", [])
    goals = task.get("parts") or []
    if (
        len(reads) < 2
        or len(goals) > 1
        or task.get("parent")
        or any(p.get("periods") for p in goals)
        or _DATE.search(question)
        or all_years(question)
        or _RESTORE.search(norm(question))
    ):
        return task
    pending = memory.get("pending_selection")
    active = [pending] if pending else memory.get("scope_focus", [])
    if len(active) != 1:
        return task
    data = memory.get("data_v2", {})
    scope = data.get("scopes", {}).get(active[0].get("scope_ref"))
    if not scope or not scope["excluded"]:
        return task
    calendar = data["series"][scope["series_ref"]]["calendar"]
    last = reads[-1]
    bound = set(last.get("bound", {}).values())
    if (
        not bound
        or last.get("unavailable")
        or bound != {calendar[k]["ref"] for k in scope["selected"]}
    ):
        return task
    # Only waive an earlier obligation with the same bound observation, never an
    # unread key, another subject or a period supplied by the user's task.
    excluded = {calendar[k]["ref"] for k in scope["excluded"]} - {None}
    updated = []
    for read in reads:
        required = [
            key
            for key in read.get("required", read.get("expected", []))
            if read.get("bound", {}).get(key) not in excluded
        ]
        updated.append({**read, "required": required})
    return {**task, "reads": updated}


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
