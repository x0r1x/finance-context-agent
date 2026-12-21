"""Execute a bounded expression on a saved read. No lookup by label, value or address."""

from decimal import Context, localcontext

from ..admission import check_compute, check_evidence
from ..continuation import check_continuation
from ..task import check_inputs
from .arithmetic import extreme, relative_change, subtract
from .compute import _kind
from .coverage import missing_keys, obligations, source_ref, unbound_exclusion
from .data_contract import Gap, ScopedCompute, make_ref, norm, reply, show, source_label
from .period_scope import matches_period
from .question_scope import format_money
from .scope_calendar import (
    OPERAND_ROLES,
    bind_calendar,
    calendar_selection,
    check_horizon_axis,
    check_saved_selection,
    horizon_keys,
    needs_calendar,
    store_record,
)
from .scope_calendar import save_scope as save_scope
from .scope_request import (
    all_years,
    annual_values,
    check_measure,
    horizon_phase,
    operations,
    ordered_roles,
    requests_matches,
)
from .scope_select import (
    annual_key,
    condition_parameters,
    interval,
    parameters,
    requested_year_count,
    select,
    selection_subject,
)
from .selection import matches_subject

_PRECISION = 320
_LABEL = {"min": "Минимум", "max": "Максимум", "sub": "Разность", "pct_change": "Изменение"}


def _resolve(st, ref, job, snap):
    parent = st.get("scopes", {}).get(ref)
    if not parent:
        raise Gap("Неизвестная ссылка на выборку")
    series = st.get("series", {}).get(parent["series_ref"])
    if not series:
        raise Gap("Сохранённый ряд недоступен", "unavailable")
    if series["identity"] != st["identity"] or st["identity"][3:5] != [job, snap]:
        raise Gap("Выборка другой публикации или сессии", "unavailable")
    for key in series["window"]:
        point_ref = series["calendar"][key]["ref"]
        if point_ref:
            item = st["obs"].get(point_ref)
            if not item or not item.get("usable") or source_ref(item["citation"]) != point_ref:
                raise Gap("Исходное наблюдение недоступно", "unavailable")
            c = item["citation"]
            if (
                c.get("job_id") != job
                or c.get("snapshot") != snap
                or (c["timeline"].get("axis_id") != series["axis_id"])
                or not matches_period(key, c)
                or any(c.get(k) != series["coverage"][k] for k in ("row_key", "sheet"))
                or series["coverage"]["bound"].get(key) != point_ref
            ):
                raise Gap("Источник не принадлежит области", "unavailable")
    return parent, series


def _align(citations, calendar, keys):
    for field in ("report", "perimeter", "row_key", "sheet"):
        if len({norm(c.get(field)) for c in citations}) > 1:
            raise Gap("Несовместимые источники, отчёты или периметры")
    scenarios = {calendar[k]["scenario"] for k in keys}
    phases = [calendar[k]["phase"] for k in keys]
    if len(scenarios) > 1 or "conflicting" in scenarios or "conflicting" in phases:
        raise Gap("Несовместимые сценарии")
    if len(set(phases)) > 1 and (None in phases or phases != sorted(phases)):
        raise Gap("Не подтверждена последовательность факта и прогноза")
    if all(calendar[k].get("ordinal_year") is not None for k in keys):
        return
    spans = [interval(calendar[k]) for k in keys]
    if len(keys) > 1:
        if len({end.month - start.month for start, end in spans}) != 1:
            raise Gap("У точек разные частоты")
        if any(a[1] >= b[0] for a, b in zip(spans[:-1], spans[1:], strict=True)):
            raise Gap("Не доказаны непересекающиеся интервалы ряда")


def _evaluate(op, values, dimension, question, citations, requirement=None):
    if op in {"min", "max"}:
        result, hits = extreme(values, op)
    else:
        result = subtract(*values)
        hits = []
        if op == "pct_change":
            if values[1] <= 0:
                why = "Нулевая база" if not values[1] else "Отрицательная база"
                raise Gap(
                    f"{why}. Разность {show(result)} {dimension[1]}. Уточните метод", "missing"
                )
            result = relative_change(*values)
            shown = show(result * 100)
            if len(shown) > 32:
                shown = "≈" + format(result * 100, ".12g")
            return show(result), "fraction", f"{shown}%", hits
    display = None
    if dimension[0] == "money":
        factors = {c["scale_factor"] for c in citations}
        factor = factors.pop() if len(factors) == 1 else 1
        options = {"requirement": requirement} if requirement and "money" in requirement else {}
        display = format_money(question, result, dimension, source_factor=factor, **options)
    if display is False:
        raise Gap("Не подтверждены единицы вывода")
    return show(result), dimension[1], display or f"{show(result)} {dimension[1]}", hits


def _task_fragment(task, question, series, op):
    goals = task.get("parts") or []
    reqs = task.get("requirements")
    if len(goals) < 2:
        if reqs:
            return 1, reqs[0]["quote"]
        if goals and task.get("parent"):
            question = goals[0]["quote"] + " " + question
        return 1, question
    coverage = series["coverage"]
    candidates = {
        i: goal["quote"]
        for i, goal in enumerate(goals, 1)
        if matches_subject(goal, coverage, scoped=True)
    }
    requested = {
        i
        for i, g in enumerate(goals, 1)
        if op in (reqs[i - 1]["operations"] if reqs else operations(g["quote"]))
    }
    if reqs or requested or operations(question):
        candidates = {i: q for i, q in candidates.items() if i in requested}
    # A part number from an earlier turn is not evidence for this assignment.
    origin = coverage["part"]
    if coverage in task.get("reads", []) and candidates.get(origin) == series["quote"]:
        return origin, series["quote"]
    if len(candidates) != 1:
        raise Gap("Нужно однозначно подтвердить часть поручения", "ambiguous")
    return candidates.popitem()


def _operands(req, citations, refs):
    expected = req["operands"]
    if len(expected) != 2:
        raise Gap("Уточните периоды и порядок входов", "ambiguous")
    if req.get("swap") and refs != req.get("operand_refs"):
        raise Gap("Порядок источников не соответствует обмену ролями")
    if not all(matches_period(k, c) for k, c in zip(expected, citations, strict=True)):
        raise Gap("Порядок входов не соответствует указанным периодам")
    return expected


def calculate_scoped(
    model: ScopedCompute,
    st,
    job,
    snap,
    question="",
    task=None,
    catalog=(),
    sheets=(),
    *,
    initial=False,
    axes=None,
    memory=None,
):
    """Evaluate within a given scope. On an initial read the page has no authority of its own."""
    task = task or {}
    proposal = model.model_dump(
        by_alias=True, exclude_none=True, exclude={"interpretation", "edit"}
    )
    [(op, arg)] = proposal["expr"].items()
    parent, series = _resolve(st, model.scope, job, snap)
    check_saved_selection(st, model.scope)
    calendar = series["calendar"]
    part, fragment = _task_fragment(task, question, series, op)
    reqs = task.get("requirements")
    req = reqs[part - 1] if reqs else None
    if memory is not None and (
        not model.interpretation
        or not model.interpretation.base_scope
        or req
        and (req.get("window_change") or req.get("restore_year"))
    ):
        # Only the uniquely matched task part can define a continuation.
        check_continuation(memory, model.scope, question, turn=task["turn"], requirement=req)
    check_compute(task, model, part, op)
    requested = req["operations"] if req else operations(fragment)
    if requested and op not in requested:
        raise Gap("Операция не соответствует вопросу")
    binary = op in OPERAND_ROLES
    if req:
        current = series.get("binding")
        # A fresh read on the same confirmed years can switch row, hence
        # its observation handles need not coincide with the old ones.
        if not current or current["revision"] != req["revision"]:
            current = None
        elif current.get("error"):
            raise Gap(*current["error"])
        full_axis = not binary and (
            req.get("all_years", req["horizon"])
            or req["year_count"] is not None
            or initial
            and (current["full_axis"] if current else needs_calendar(req, independent=True))
        )
    else:
        full_axis = not binary and (
            all_years(fragment) or requested_year_count(fragment) is not None
        )
    if full_axis and not series.get("published"):
        raise Gap("Не подтверждён полный календарь выбранного ряда", "ambiguous")
    if full_axis and axes is not None:
        # A saved series may have been read for a narrower, earlier request.
        rows = [
            r
            for r in catalog
            if all(r.get(k) == series["coverage"][k] for k in ("row_key", "sheet"))
        ]
        if len(rows) != 1:
            raise Gap("Не подтверждена строка выбранного ряда", "ambiguous")
        check_horizon_axis(rows[0], axes, series["axis_id"], fragment, requirement=req)
    target = (
        horizon_keys(series["published"], calendar, fragment, requirement=req) if full_axis else []
    )
    steps = proposal["select"]
    if req and req.get("window_change") == "rule" and not steps and current:
        # A shortened repeat has no new unit to parameterize. Use the ordered
        # selection bound to this row's published calendar during the read.
        steps = current["steps"]
    phase = req.get("phase") if req else horizon_phase(fragment)
    if full_axis and phase and not steps and set(parent["selected"]) > set(target):
        steps = [{"keep": {"phase": phase}}]
    chosen, removed, params = select(
        parent, calendar, steps, fragment, binary=binary, requirement=req
    )
    if not binary and (initial or full_axis):
        if req:
            binding = current or bind_calendar(series, req, full_axis=full_axis)
            expected, required_keys = binding["steps"], binding["required"]
        else:
            expected, required_keys = calendar_selection(series, fragment)
        if required_keys is not None:
            if set(chosen) - set(required_keys):
                raise Gap(
                    "Отбор не совпадает с календарём ряда. Проверьте начало отсчёта", "ambiguous"
                )
            if (
                initial
                and set(required_keys) - set(chosen)
                and any("from" in rule for step in expected for rule in step.values())
            ):
                raise Gap("Для позиционного отбора прочитайте все выбранные периоды", "partial")
            full_axis, target = True, required_keys
    scope = parent
    scope_ref = model.scope
    changed = steps or removed != parent["excluded"]
    if changed:
        scope = {
            "series_ref": parent["series_ref"],
            "parent_ref": model.scope,
            "selected": chosen,
            "excluded": removed,
            "select": steps,
            "parameters": params,
        }
        scope_ref = make_ref("s", job, snap, scope)
    known = {calendar[k]["ref"]: k for k in chosen if calendar[k]["ref"]}
    if op in {"min", "max"}:
        if arg != parent["series_ref"]:
            raise Gap("Ряд не принадлежит выбранной области")
        refs = list(known)
        roles = ["candidate"] * len(refs)
    else:
        if len(set(arg)) != 2 or not set(arg) <= known.keys():
            raise Gap("Нужны две разные точки выбранного ряда")
        refs, roles = arg, OPERAND_ROLES[op]
    if not refs:
        raise Gap("Нет чисел среди выбранных периодов", "missing")
    check_inputs(task, question, refs, st, catalog, sheets, False, scoped=True)
    operands = [st["obs"][r] for r in refs]
    citations = [o["citation"] for o in operands]
    if req:
        check_evidence(req, citations)
    subject = req.get("subject", fragment) if req else selection_subject(fragment)
    check_measure(subject, citations[0]["label"], catalog)
    annual = req.get("annual_values") if req else annual_values(fragment)
    if annual and any(not annual_key(known[r], calendar[known[r]]) for r in refs):
        raise Gap("Не подтверждена годовая частота выбранного ряда", "ambiguous")
    pair = []
    if binary:
        pair = _operands(req, citations, refs) if req else ordered_roles(fragment, op, citations)
    _align(citations, calendar, [k for k in chosen if calendar[k]["ref"] in refs])
    parts = [part]
    if any(part not in o["parts"] for o in operands):
        raise Gap("У входов нет общей части поручения")
    excluded = [calendar[k]["ref"] or unbound_exclusion(series["coverage"], k) for k in removed]
    unknown = {k: calendar[k]["reason"] for k in chosen if not calendar[k]["ref"]}
    unused = []
    if full_axis:
        # A narrower page can omit part of the verified result even when
        # the proposed operation and the relative order are both correct.
        for k in target:
            if k not in chosen:
                unknown.setdefault(k, "Период за пределами исходной выборки")
    if pair:
        # A binary expression consumes exactly its two named cells. Other
        # members of the saved series are neither unknown nor operands.
        unused = [k for k in chosen if k not in {known[r] for r in refs}]
        unknown = {}
        excluded.extend(
            calendar[k]["ref"] or unbound_exclusion(series["coverage"], k) for k in unused
        )
    else:
        # An earlier read remains evidence. A legacy task's text fallback
        # cannot reinterpret the calendar of an accepted part.
        reads = {**task, "parts": []} if req else task
        for required in obligations(reads, parts, operands, citations):
            for key in missing_keys(required, citations, excluded):
                unknown.setdefault(key, "Нет входа для обязательного периода")
    with localcontext(Context(prec=_PRECISION)):
        pairs = [_kind(c) for c in citations]
        dimension = pairs[0][0]
        if any(d != dimension for d, _ in pairs):
            raise Gap("Несовместимые единицы или валюты")
        amount, unit, display, hits = _evaluate(
            op, [v for _, v in pairs], dimension, fragment, citations, req
        )
    inputs = [
        {
            "role": role,
            "ref": r,
            "period_id": known[r],
            "cell": c["cell"],
            "sheet": c["sheet"],
            "status": c["value_status"],
        }
        for role, r, c in zip(roles, refs, citations, strict=True)
    ]
    used = [known[r] for r in refs]
    coverage = {"used": used, "excluded": removed, "unknown": unknown}
    requirement = {
        "quote": fragment,
        "operation": sorted(requested),
        "axis_id": series["axis_id"],
        "periods": pair or chosen,
        "basis": "ordered_pair" if pair else "published_axis" if full_axis else "selection",
    }
    if full_axis:
        requirement["periods"] = target
    if unused:
        coverage["unused"] = unused
    extrema = [used[i] for i in hits]
    result = {
        "operation": op,
        "value": amount,
        "unit": unit,
        "coverage": coverage,
        "periods": extrema,
    }
    status = "partial" if unknown else "ok"
    record = {
        "version": 1,
        "scope_ref": scope_ref,
        "snapshot": snap,
        "proposal": proposal,
        "precision": _PRECISION,
        "rounding": "ROUND_HALF_EVEN",
        "result": result,
        "inputs": inputs,
        "requirement": requirement,
        "status": status,
        "question": question,
        "fragment": fragment,
    }
    result_ref = make_ref("calc", job, snap, record)
    if req:
        requirement = {**requirement, "revision": req["revision"]}
        record["binding"] = {
            "revision": req["revision"],
            "conditions": req["conditions"],
            "forbidden_inputs": req.get("forbidden_inputs", []),
            "binary": binary,
        }
        # Repeated calculations can have the same public id on different
        # revisions. A later, unverified attempt cannot overwrite a displayed one.
        previous = st.get("results", {}).get(result_ref)
        if previous and previous.get("binding") != record["binding"]:
            result_ref = make_ref("calc", job, snap, record)
        if changed:
            scope["binding"] = record["binding"]
    refs_out = {
        "scope_ref": scope_ref,
        "series_ref": parent["series_ref"],
        "parent_ref": scope["parent_ref"],
        "result_ref": result_ref,
    }
    hints = condition_parameters(req["conditions"]) if req else parameters(question)
    data = {**result, "refs": refs_out, "parameters": hints, "inputs": inputs}
    label = source_label(citations[0])
    prefix = f" среди {len(used)} известных из {len(used) + len(unknown)}" if unknown else ""
    where = ", ".join(f"{used[i]} ({inputs[i]['sheet']}!{inputs[i]['cell']})" for i in hits)
    if not hits:
        where = f"{used[0]} − {used[1]}" if op == "sub" else f"{used[1]} → {used[0]}"
    text = f"{_LABEL[op]}{prefix} — {label}: {display}. {where}. Проверены: {', '.join(used)}."
    if removed:
        text += f" Исключены: {', '.join(removed)}."
    if unknown:
        text += f" Нет подтверждения: {', '.join(unknown)}."
    fact = {
        "text": text,
        "operation": op,
        "requirement": requirement,
        "refs": refs_out,
        "parts": parts,
        "citations": citations,
        "reduction": True,
        "input_count": len(inputs),
        "extrema_refs": [refs[i] for i in hits],
        "excluded": excluded,
        # Only period exclusions checked against the user's selection can waive
        # an endpoint of a named window. Unused binary operands never qualify.
        "selection_exclusions": list(removed) if op in {"min", "max"} and params else [],
        "missing_keys": list(unknown),
        "inputs": inputs,
    }
    # One extremum can also enumerate its ties. Keep the two obligations
    # distinct, and require the very same inputs to satisfy both subjects.
    goals = task.get("parts") or []
    if (
        hits
        and part < len(goals)
        and (reqs[part].get("matches") if reqs else requests_matches(goals[part]["quote"]))
        and all(part + 1 in o["parts"] for o in operands)
        and set(goals[part].get("periods", [])) <= set(used)
    ):
        fact["matches_part"] = part + 1
    store_record(st, "scopes", scope_ref, scope)
    store_record(st, "results", result_ref, record)
    return reply(status, data, facts=[fact], missing=[f"{k}: {v}" for k, v in unknown.items()])
