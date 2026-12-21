"""Reconcile a follow-up with the last displayed scope and one unfinished request."""

import re

from .tools.coverage import source_ref
from .tools.data_contract import Gap, make_ref, norm
from .tools.question_scope import _MODIFIER, display_precision, names_sheet, without_titles
from .tools.scope_calendar import (
    OPERAND_ROLES,
    check_saved_selection,
    selection_requirement,
    store_record,
)
from .tools.scope_request import (
    RESTORE_POINT,
    RESTORE_WINDOW,
    SAME_REFERENCE,
    SAME_WINDOW,
    all_years,
    check_measure,
    independent_point,
    linked_dimension,
    named_subject,
    operations,
)
from .tools.scope_select import annual_key, expected_steps, parameters, select, selection_subject
from .tools.selection import check_subject

_DATE = re.compile(r"\b\d{4}\b")
_PREVIOUS = re.compile(
    r"\b(?:годом раньше|на год раньше|предыдущ\w* год\w*|(?:a|one) year earlier|previous year)\b"
)


def _restore(text):
    requested = False
    for clause in re.split(r"[.!?;]", text):
        if not (change := RESTORE_WINDOW.search(clause)):
            continue
        # Negation may govern the verb through a modal, or follow it in Russian.
        if re.search(r"\b(?:не|not|don['’]t|never)\b", clause) or re.search(
            r"\b(?:без|without)\s+$", clause[: change.start()]
        ):
            raise Gap("Уточните, нужно ли отменить отбор", "ambiguous")
        requested = True
    return requested


def requirement_for(task, part=None):
    """Do not implicitly choose the first of several independent instructions."""
    entries = (task or {}).get("requirements", [])
    if not entries or part is None and len(entries) != 1:
        return None
    index = part or 1
    if not 1 <= index <= len(entries):
        raise Gap("unknown_interpretation_part")
    return entries[index - 1]


def _fact_requirement(task, fact):
    parts = (fact or {}).get("parts") or [(fact or {}).get("part")]
    return requirement_for(task, parts[0] if len(parts) == 1 else None)


def _basis(memory, ref, *, restore=False):
    data = memory.get("data_v2", {})
    scope = data.get("scopes", {}).get(ref)
    series = scope and data.get("series", {}).get(scope["series_ref"])
    if (
        not series
        or series["identity"] != data.get("identity")
        or series["identity"][3:5] != [memory.get("active_job"), memory.get("fcb_etag")]
    ):
        raise Gap("Нет подтверждённой выборки в текущей публикации", "unavailable")
    if not restore:
        check_saved_selection(data, ref)
        # An older planner could have skipped an entire edit on a root
        # or on a previously narrowed window. Check its latest use too.
        for entry in memory.get("scope_focus", []):
            if entry["scope_ref"] != ref:
                continue
            result = data.get("results", {}).get(entry.get("result_ref"), {})
            if (result or series).get("binding"):
                # The stored binding was checked against the calendar above.
                continue
            if scope["parent_ref"] and result.get("proposal", {}).get("scope") != ref:
                continue  # Creation was checked against the parent above.
            fragment = result.get("fragment", series["quote"])
            steps = expected_steps(fragment)
            if any("from" in rule for step in steps for rule in step.values()):
                select(scope, series["calendar"], [], fragment)
    return series["coverage"]


def confirmed_result(memory):
    """Read the last accepted calculation only through its displayed, versioned proof."""
    active = memory.get("scope_focus", [])
    if len(active) != 1 or memory.get("pending_selection") or memory.get("requested_window"):
        raise Gap("Уточните исходную выборку", "ambiguous")
    proofs = active[0].get("results", [])
    if len(proofs) != 1:
        raise Gap("Уточните исходный расчёт", "ambiguous")
    [proof] = proofs
    data = memory.get("data_v2", {})
    ref, result = proof.get("scope_ref"), proof.get("result_ref")
    record = data.get("results", {}).get(result, {})
    operation = proof.get("operation")
    if (
        not proof.get("revision")
        or not operation
        or proof["revision"] != record.get("binding", {}).get("revision")
        or record.get("snapshot") != memory.get("fcb_etag")
        or record.get("status") != "ok"
        or record.get("result", {}).get("operation") != operation
        or record.get("scope_ref") != ref
        or ref not in data.get("scopes", {})
    ):
        raise Gap("Нет подтверждённой версии расчёта", "unavailable")
    _basis(memory, ref)
    if active[0]["scope_ref"] != ref:
        # An equivalent projected scope can retain the reversible parent.
        # It may not change any of the selected observation handles.
        saved = data["scopes"].get(active[0]["scope_ref"])
        if not saved or _points(data, saved) != _points(data, data["scopes"][ref]):
            raise Gap("Изменились источники подтверждённого результата", "unavailable")
    if operation == "sub":
        inputs = proof.get("inputs", [])
        refs = [i.get("ref") for i in inputs]
        scope = data["scopes"][ref]
        series = data["series"][scope["series_ref"]]
        if (
            [i.get("role") for i in inputs] != OPERAND_ROLES[operation]
            or len(set(refs)) != 2
            or record.get("proposal", {}).get("expr", {}).get("sub") != refs
            or inputs
            != [
                {k: i.get(k) for k in ("role", "ref", "period_id")}
                for i in record.get("inputs", [])
            ]
        ):
            raise Gap("Не подтверждены обе роли разности", "ambiguous")
        for item in inputs:
            key, source = item["period_id"], item["ref"]
            obs = data["obs"].get(source)
            if (
                key not in scope["selected"]
                or series["calendar"][key].get("ref") != source
                or series["coverage"]["bound"].get(key) != source
                or not obs
                or not obs.get("usable")
                or source_ref(obs["citation"]) != source
            ):
                raise Gap("Не подтверждён источник разности", "unavailable")
    return proof


def _project(data, ref, question, requirement=None):
    """Apply the original instruction once. Never guess between different origins."""
    base = data["scopes"][ref]
    calendar = data["series"][base["series_ref"]]["calendar"]
    plans = [expected_steps(question, requirement=requirement)]
    if not plans[0]:
        return base
    other = expected_steps(question, origin="selection", requirement=requirement)
    if other != plans[0]:
        plans.append(other)
    candidates, errors = [], []
    for plan in plans:
        try:
            candidates.append(
                (plan, *select(base, calendar, plan, question, requirement=requirement))
            )
        except Gap as error:
            errors.append(error)
    if not candidates:
        # A repeated request can already be satisfied by the parent's selection.
        try:
            select(base, calendar, [], question, requirement=requirement)
        except Gap:
            raise errors[0] from None
        return base
    steps, chosen, removed, params = candidates[0]
    if any(error.status == "partial" for error in errors) or any(
        keys != chosen for _, keys, _, _ in candidates[1:]
    ):
        raise Gap("Уточните начало отсчёта — весь календарь или выбранные годы", "ambiguous")
    return {
        "series_ref": base["series_ref"],
        "parent_ref": ref,
        "selected": chosen,
        "excluded": removed,
        "parameters": params,
        "select": steps,
    }


def _save(memory, scope, question, requirement=None):
    """Persist a reversible selection; this does not create a calculation or evidence."""
    data = memory["data_v2"]
    # Both computed and projected scopes receive their binding after the
    # handle is issued. Reuse that handle and its original selection proof.
    key = {k: v for k, v in scope.items() if k != "binding"}
    ref = make_ref("s", *data["identity"][3:5], key)
    if ref not in data["scopes"]:
        # A projected edit may have no calculation record of its own.
        scope = {**scope, "instruction": question}
        ref = make_ref("s", *data["identity"][3:5], scope)
        if requirement is not None:
            scope["binding"] = {"conditions": requirement["conditions"]}
        data = {**data, "scopes": dict(data["scopes"])}
        store_record(data, "scopes", ref, scope)
        memory["data_v2"] = data
    return {
        "scope_ref": ref,
        "series_ref": scope["series_ref"],
        "parent_ref": scope["parent_ref"],
    }


def _ambiguous_reentry(memory, text, requirement, *, label=None):
    """An excluded year mentioned on its own need not be the whole new window."""
    active = memory.get("scope_focus", [])
    if len(active) != 1 or not requirement:
        return False
    conditions = requirement["conditions"]
    if len(conditions) != 1 or not conditions[0].get("implicit"):
        return False
    point = conditions[0]
    if point["action"] != "keep" or point["unit"] != "periods" or len(point["value"]) != 1:
        return False
    data = memory["data_v2"]
    scope = data["scopes"].get(active[0]["scope_ref"])
    if not scope or scope["series_ref"] not in data["series"]:
        return True
    calendar = data["series"][scope["series_ref"]]["calendar"]
    [year] = point["value"]
    if not any(annual_key(k, calendar[k]) == year for k in scope.get("excluded", [])):
        return False
    label = label or data["series"][scope["series_ref"]]["coverage"]["label"]
    return not independent_point(text, label, year)


def interrupted(memory, question, *, task=None):
    """Never replace a pending change with the text of an unsuccessful follow-up."""
    prior = memory.get("pending_selection")
    text = without_titles(question)
    active = memory.get("scope_focus", [])
    data = memory.get("data_v2", {})
    req = requirement_for(task)
    if (
        active
        and RESTORE_POINT.search(text)
        and _DATE.search(text)
        or _ambiguous_reentry(memory, text, req)
    ):
        # Never reinterpret an unsuccessful undo as a new singleton selection.
        if prior:
            return memory
        return {
            **memory,
            "pending_selection": {
                "question": question[:2048],
                "reason": "Возврат года не подтверждён. Укажите весь набор периодов.",
            },
        }
    try:
        if _restore(text):
            return {k: v for k, v in memory.items() if k != "pending_selection"}
    except Gap:
        return memory
    if prior and prior["question"] == question:
        return memory
    if not req and (task or {}).get("requirements"):
        # A single saved window cannot represent unrelated parts.
        return memory
    if req:
        # Operand dates survive a clarification as operands, never as two
        # successive edits of the last confirmed selection.
        req = selection_requirement(req)
    all_requested = req["all_years"] if req else all_years(question)
    replacement = all_requested and bool(active)
    try:
        steps = expected_steps(question, requirement=req)
        if not steps and not replacement:
            return memory
        # A comparison's endpoints never replace the window of the next reduction.
        params = req["params"] if req else parameters(question)
        if len(steps) == 1 and (key := steps[0].get("keep", {}).get("periods")):
            if params[key].get("implicit"):
                ops = set(req["operations"]) if req else operations(question)
                if len(question) > 2048 or ops & {"sub", "pct_change"}:
                    return memory
                if not active:
                    if prior:
                        return memory
                    window = {"question": question, "periods": params[key]["value"]}
                    return {**memory, "requested_window": window}
                replacement = True
    except Gap:
        pass  # Preserve an ambiguous selection verbatim for clarification.
    pending = {"question": question[:2048]}
    updated = {**memory, "pending_selection": pending}
    try:
        if len(active) == 1:
            original = _basis(memory, active[0]["scope_ref"])
            check_measure(question, original["label"])
            check_subject(
                {"quote": req["subject"] if req else selection_subject(question)},
                original,
                list(data["rows"].values()),
            )
        window = memory.get("requested_window")
        if window or prior and not prior.get("scope_ref"):
            source = window or prior
            pending["source_question"] = source.get("source_question", source["question"])
            return updated
        if len(active) != 1 or len(question) > 2048:
            return updated
        base = (prior or active[0])["scope_ref"]
        _basis(memory, base)
        if replacement:
            # The new window can include points outside the last successful filter.
            # Follow only the recorded lineage on this publication.
            while parent := data["scopes"][base].get("parent_ref"):
                _basis(memory, parent)
                base = parent
            root = data["scopes"][base]
            if all_requested:
                _full_series(data["series"][root["series_ref"]], root)
        scope = _project(data, base, question, req)
        pending.update(_save(updated, scope, question, req), selected=scope["selected"])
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
        # The same published year may use a year or its ISO closing date.
        # Retain both boundaries so a quarter ending in December cannot match.
        period_id = annual_key(source["period_id"], entry) or source["period_id"]
        period = (period_id, begin, end, None if comparable else series["axis_id"])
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


def inherited_window_source(memory, question, requirement=None):
    """Only one confirmed, still valid scope can supply a continuation's source."""
    active = memory.get("scope_focus", [])
    if len(active) != 1 or memory.get("pending_selection") or memory.get("requested_window"):
        return None
    ref = active[0]["scope_ref"]
    text = without_titles(question)
    try:
        if _restore(text):
            if not (requirement["all_years"] if requirement else all_years(question)):
                return None
        elif not (SAME_WINDOW.search(text) or requirement and requirement.get("window_change")) or (
            requirement["date_count"] if requirement else _DATE.search(text)
        ):
            return None
        row = _basis(memory, ref)
        data = memory["data_v2"]
        return row if _points(data, data["scopes"][ref]) else None
    except Gap:
        return None


def _full_series(series, proposed):
    if set(proposed["selected"]) != set(series.get("published", [])):
        raise Gap("Уточните период или прочитайте весь ряд нового показателя", "ambiguous")
    return proposed


_RESULT_HEAD = re.compile(
    r"\b(?:год(?:а|ы|ах|ов)?|лет|период\w*|пик(?:и|ов)?|years?|periods?|peaks?)\s+$"
)
_EXTREME_VALUE = re.compile(
    r"(?:(?:одинаков|равн)\w* )?(?:максимальн|минимальн|наибольш|наименьш)\w* "
    r"(?:суммой|значением|результатом)|"
    r"(?:the )?(?:(?:same|equal|tied) )?(?:maximum|minimum|highest|lowest) (?:value|amount|result)"
)


def _modifier_body(marker):
    clause = marker.string[marker.end() :].strip(" .?!")
    if tail := SAME_REFERENCE.search(clause):
        clause = re.sub(
            r"\s+(?:за|на|для|по|for|on|in|over|under)(?: the)?$",
            "",
            clause[: tail.start()].strip(),
        )
    return clause


def _result_modifier(marker, label):
    """A preposition can govern a calculation or describe its winning periods."""
    before = marker.string[: marker.start()]
    after = marker.string[marker.end() :].strip(" .?!")
    if tail := SAME_WINDOW.search(after):
        if tail.end() != len(after):
            return False
        after = _modifier_body(marker)
    if marker[0].strip() == "со" and after in {"знаком", "знаком плюс"}:
        return True
    if marker[0].strip() == "с" and re.search(r"\bчто\s+$", before):
        # Only skip the preposition governing the operation itself. A later
        # qualifier still applies to the row, e.g. «с минимумом цены без НДС».
        op = re.fullmatch(r"(?:минимумом|максимумом)(?: (.+))?", after)
        if not op:
            return False
        subject = op[1]
        return not subject or named_subject(subject, label) and named_subject(label, subject)
    return bool(
        marker[0].strip() in {"с", "со", "with"}
        and _RESULT_HEAD.search(before)
        and _EXTREME_VALUE.fullmatch(after)
    )


def _variant(text, previous, label, *, from_question=False):
    """Bind an elliptical inclusion/exclusion to the base of the earlier measure."""
    _, text = display_precision(text)
    clauses = [
        m
        for m in _MODIFIER.finditer(selection_subject(text))
        if not _DATE.match(m.string, m.end()) and not _result_modifier(m, label)
    ]
    if not clauses:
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
    clause = _modifier_body(request)

    # The request may be in English while the workbook labels are in Russian.
    def term(value):
        return re.sub(r"\b(?:субсиди(?:й|ями|и)|subsid(?:y|ies))\b", "subsidy", value)

    previous = norm(previous)
    if from_question:
        # With no published source yet, require an entire title after an
        # optional display instruction. Extra words may be part of the title.
        previous = re.sub(r"^(?:покажи(?:те)?|выведи(?:те)?|show|display)\s+", "", previous)
    before = _MODIFIER.search(previous)
    if (
        not base
        or not before
        or previous[: before.start()].strip() != base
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


def _source_dimensions(data, scope, *, before_selection=False):
    """Non-temporal dimensions survive both a different row and a new date range."""
    if before_selection:
        # A calendar may still include keys removed by an accepted phase filter.
        # Only usable observations can be operands. The final check is strict.
        calendar = data["series"][scope["series_ref"]]["calendar"]
        visible = [
            k for k in scope["selected"] if data["obs"].get(calendar[k]["ref"], {}).get("usable")
        ]
        scope = {**scope, "selected": visible}
    dimensions = set()
    for ref, (_, _, scenario, report, perimeter) in _points(data, scope).items():
        unit = data["obs"][ref]["citation"].get("unit") or {}
        dimensions.add((scenario, report, perimeter, norm(unit.get("currency"))))
    return dimensions


def _target(memory, proposed, question, *, final, turn=None, requirement=None):
    """Return the selection a dependent answer must use, independent of read handles."""
    # Short replies fill a field of the original request. Their surface text
    # cannot identify the requested measure or establish a different window.
    if requirement and requirement.get("changes"):
        question = requirement["quote"]
    text = without_titles(question)
    change = (requirement or {}).get("window_change")
    link = requirement.get("link") if requirement else linked_dimension(text)
    linked_source = link == "source"
    same = link == "calendar" or change in {"points", "rule"}
    year = (requirement or {}).get("restore_year")
    restore = bool(year) or _restore(text)
    active = memory.get("scope_focus", [])
    pending = memory.get("pending_selection")
    window = memory.get("requested_window")
    if year and (pending or window or len(active) != 1):
        raise Gap("Уточните, в какую выборку вернуть год", "ambiguous")
    if linked_source and not active and not (pending or {}).get("scope_ref"):
        raise Gap("Уточните, с каким источником сравнить новые периоды", "ambiguous")
    if not active and not pending and not same and not window:
        return None
    dates = requirement["date_count"] if requirement else len(_DATE.findall(text))
    all_requested = requirement["all_years"] if requirement else all_years(text)
    data = memory["data_v2"]
    series = data["series"][proposed["series_ref"]]
    row = series["coverage"]
    if _ambiguous_reentry(memory, text, requirement, label=row["label"]):
        raise Gap("Вернуть год в выборку или считать только за этот год?", "ambiguous")
    named = named_subject(question, row["label"])
    standalone = named and not (same or linked_source or restore or change)
    if standalone and (dates or all_requested):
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
        related = (
            same
            and _variant(text, prior, row["label"], from_question=True)
            or named_subject(prior, row["label"])
        )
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
    if change and requirement["edit"]["scope_ref"] != base:
        raise Gap("Изменилась исходная выборка", "unavailable")
    original = _basis(memory, base, restore=restore)
    if requirement and requirement.get("swap"):
        # A difference may have been calculated on two known endpoints of
        # a wider, incomplete calendar. Preserve exactly those two sources.
        if proposed != data["scopes"].get(requirement["base_scope"]):
            raise Gap("Для обмена нужна выборка исходной разности", "ambiguous")
        return None
    switched = (row["row_key"], row["sheet"]) != (original["row_key"], original["sheet"])
    explicit_sheet = names_sheet(question, row["sheet"])
    if (
        row["sheet"] != original["sheet"]
        and not explicit_sheet
        and (linked_source or change or inherited_window_source(memory, question, requirement))
    ):
        raise Gap("Подтвердите смену листа для нового показателя", "ambiguous")
    if not standalone and proposed != data["scopes"][base]:
        previous = _source_dimensions(data, data["scopes"][base])
        current = _source_dimensions(data, proposed, before_selection=not final)
        if len(previous) != 1 or current != previous:
            raise Gap("Уточните сценарий, отчёт, периметр и валюту нового ряда", "ambiguous")
    sheet_change = explicit_sheet and row["label"] == original["label"]
    # Even an elliptical «А максимум?» can carry a component qualifier.
    # Dates and filters have their own handling in the selection contract.
    implicit = (
        not switched
        and not restore
        and not dates
        and _MODIFIER.search(text)
        and not (requirement["params"] if requirement else parameters(text))
        and (set(requirement["operations"]) if requirement else operations(text)) & {"min", "max"}
    )
    variant = (
        (same or linked_source or implicit)
        and _MODIFIER.search(text)
        and _variant(text, original["label"], row["label"])
    )
    if change and requirement.get("named_measure") and not (named or variant):
        raise Gap("Подтвердите строку нового показателя", "ambiguous")
    if switched and not (named or sheet_change or variant):
        raise Gap("Подтвердите смену показателя или листа", "ambiguous")
    if year and (switched or all_requested or change):
        raise Gap("Вернуть год можно только в исходную выборку", "ambiguous")
    if switched and change == "rule":
        binding = series.get("binding", {})
        if (
            not binding.get("full_axis")
            or binding.get("revision") != requirement["revision"]
            or binding.get("error")
            or final
            and proposed["selected"] != binding["required"]
        ):
            raise Gap("Повторите отбор по календарю нового ряда", "ambiguous")
        fresh = _points(data, {**proposed, "selected": binding["required"]})
        prior = _points(data, data["scopes"][base])
        if {p[2:] for p in prior.values()} != {p[2:] for p in fresh.values()}:
            raise Gap("Уточните сценарий, отчёт и периметр нового ряда", "ambiguous")
        if turn and any(data["obs"][ref].get("turn") != turn for ref in fresh):
            raise Gap("Заново прочитайте периоды нового показателя", "ambiguous")
        return proposed
    if (
        switched
        and turn
        and any(data["obs"][ref].get("turn") != turn for ref in _points(data, proposed))
    ):
        raise Gap("Заново прочитайте периоды нового показателя", "ambiguous")
    if not restore and _PREVIOUS.search(text):
        return _previous_year(data, data["scopes"][base], proposed)
    if switched and not sheet_change and not same and not restore:
        if dates or all_requested or expected_steps(text, requirement=requirement):
            return None
        prior = data["scopes"][base]
        narrowed = prior["excluded"] or (
            set(prior["selected"]) < set(data["series"][prior["series_ref"]]["published"])
        )
        if not (requirement and requirement["operations"] and narrowed and not pending):
            return _full_series(series, proposed)
        if row["sheet"] != original["sheet"] and not explicit_sheet:
            raise Gap("Подтвердите смену листа для нового показателя", "ambiguous")
    if restore:
        if all_requested:
            # Restoring the entire horizon is stronger than undoing one edit.
            return _full_series(series, proposed)
        if not pending:
            base = active[0].get("parent_ref")
            if not base:
                raise Gap("Для отмены нужен родитель подтверждённой выборки", "ambiguous")
        _basis(memory, base)
        target = data["scopes"][base]
        if year:
            current = data["scopes"][active[0]["scope_ref"]]
            delta = set(target["selected"]) - set(current["selected"])
            calendar = data["series"][target["series_ref"]]["calendar"]
            if (
                current["series_ref"] != target["series_ref"]
                or current.get("parent_ref") != base
                or not set(current["selected"]) < set(target["selected"])
                or len(delta) != 1
                or any(annual_key(k, calendar[k]) != year for k in delta)
            ):
                raise Gap("Год не совпадает с последним исключением", "ambiguous")
    else:
        # A new window or a point question is not a reduction on the old window.
        endpoints = dates == 2 and (
            set(requirement["operations"]) if requirement else operations(text)
        ) & {"sub", "pct_change"}
        if not same and (all_requested or endpoints):
            return None
        if not same and dates:
            steps = expected_steps(text, requirement=requirement)
            if not steps or len(steps) == 1 and "periods" in steps[0].get("keep", {}):
                # A named replacement window may include previously excluded years.
                # The compute contract checks its explicit list or range independently.
                return None
        target = _project(data, base, question, requirement)
        if not final and not switched and target.get("parent_ref") == base:
            # The read may have already omitted a phase the current edit removes.
            # Compare retained inputs here and the exact executed scope at finish.
            removed = set(data["scopes"][base]["selected"]) - set(target["selected"])
            proposed = {
                **proposed,
                "selected": [k for k in proposed["selected"] if k not in removed],
            }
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


def check_continuation(memory, proposed, question, *, turn=None, requirement=None):
    scope = memory.get("data_v2", {}).get("scopes", {}).get(proposed)
    if scope:
        _target(memory, scope, question, final=False, turn=turn, requirement=requirement)


def _transferred_points(memory, question, task):
    """Locate one fresh read of the new row over exactly the confirmed periods."""
    req = requirement_for(task)
    source = inherited_window_source(memory, question, req)
    if not source:
        return set(), set()
    data, reads = memory["data_v2"], task["reads"]
    matches = set()
    for ref, series in data["series"].items():
        read = series["coverage"]
        if (
            read not in reads
            or read.get("unavailable")
            or (read["row_key"], read["sheet"]) == (source["row_key"], source["sheet"])
            or not named_subject(question, read["label"])
        ):
            continue
        proposed = {"series_ref": ref, "selected": series["window"]}
        try:
            if _target(memory, proposed, question, final=True, turn=task["turn"], requirement=req):
                matches.add(frozenset(_points(data, proposed)))
        except Gap:
            continue
    if len(matches) != 1:
        return set(), set()
    selected = matches.pop()
    # A wider page counts as exploration only if it includes every exact
    # observation. Unknown periods and other sources remain obligations.
    excluded = set()
    for read in reads:
        page = set(read.get("bound", {}).values())
        if selected < page:
            excluded.update(page - selected)
    return selected, excluded


def reconcile_reads(memory, question, task):
    """An extra page cannot undo verified exclusions, regardless of read order."""
    reads = task.get("reads", [])
    goals = task.get("parts") or []
    req = requirement_for(task)
    if (
        len(reads) < 2
        or len(goals) > 1
        or task.get("parent")
        or any(p.get("periods") for p in goals)
        or (req["date_count"] if req else _DATE.search(question))
        or (req["all_years"] if req else all_years(question))
        or RESTORE_WINDOW.search(norm(question))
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
    selected = {calendar[k]["ref"] for k in scope["selected"]}
    # Only waive an obligation with the same bound observation, never an
    # unread key, another subject or a period supplied by the user's task.
    excluded = {calendar[k]["ref"] for k in scope["excluded"]} - {None}
    if not selected or None in selected:
        return task
    if not any(
        not read.get("unavailable") and set(read.get("bound", {}).values()) == selected
        for read in reads
    ):
        selected, excluded = _transferred_points(memory, question, task)
        if not selected or not excluded:
            return task
    updated, operands = [], {}
    for read in reads:
        required = [
            key
            for key in read.get("required", read.get("expected", []))
            if read.get("bound", {}).get(key) not in excluded
        ]
        coverage = {**read, "required": required}
        updated.append(coverage)
        if coverage != read:
            # A later page updates the operand's read coverage too. Keep it in
            # sync with the task, without touching the stored source citation.
            for ref in selected:
                item = data["obs"].get(ref, {})
                if item.get("turn") == task["turn"] and item.get("coverage") == read:
                    operands[ref] = {**item, "coverage": coverage}
    if operands:
        memory["data_v2"] = {**data, "obs": {**data["obs"], **operands}}
    return {**task, "reads": updated}


def check_display(memory, question, parts, facts, turn, *, task=None):
    """Only displayed inputs can satisfy a selection. Extra navigation remains unrestricted."""
    data = memory.get("data_v2", {})
    for part in parts.parts:
        direct = {}
        for ref in part.refs:
            fact = facts[ref]
            # A proof reissued for an unchanged sibling already has a bound
            # window. The latest correction addresses a different series.
            if task and fact.get("retained_from") and fact["retained_from"] == task.get("parent"):
                continue
            if fact.get("supporting_result") in part.refs:
                continue
            key = fact.get("refs", {}).get("scope_ref")
            req = _fact_requirement(task, fact)
            if not key:
                if fact.get("coverage") and (
                    memory.get("pending_selection")
                    or (req.get("link") if req else linked_dimension(without_titles(question)))
                    or (req or {}).get("window_change")
                    or (req or {}).get("restore_year")
                ):
                    raise Gap("Не удалось подтвердить календарь отбора", "ambiguous")
                continue
            scope = data["scopes"][key]
            if not _target(memory, scope, question, final=True, turn=turn, requirement=req):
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


def confirmed_refs(memory, refs, question, *, task=None, fact=None):
    """An equivalent read must not erase the reversible parent of an earlier filter."""
    if task and fact and fact.get("retained_from") and fact["retained_from"] == task.get("parent"):
        return refs
    scope = memory["data_v2"]["scopes"][refs["scope_ref"]]
    req = _fact_requirement(task, fact)
    target = _target(memory, scope, question, final=True, requirement=req)
    return _save(memory, target, question, req) if target and target != scope else refs
