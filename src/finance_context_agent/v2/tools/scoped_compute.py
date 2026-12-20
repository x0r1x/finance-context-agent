"""Execute a bounded expression on a saved read. No lookup by label, value or address."""

from decimal import Context, localcontext

from ..task import check_inputs
from .arithmetic import extreme, relative_change, subtract
from .compute import _kind
from .coverage import missing_keys, obligations, source_ref
from .data_contract import Gap, ScopedCompute, make_ref, norm, reply, show, source_label
from .question_scope import format_money
from .scope_calendar import save_scope as save_scope
from .scope_calendar import store_record
from .scope_select import parameters, select

_PRECISION = 320
_LABEL = {"min": "Минимум", "max": "Максимум", "sub": "Разность", "pct_change": "Изменение"}
_ROLES = {"sub": ["minuend", "subtrahend"], "pct_change": ["current", "base"]}


def _resolve(st, ref, job, snap):
    parent = st.get("scopes", {}).get(ref)
    if not parent:
        raise Gap("Неизвестная ссылка на выборку")
    series = st["series"][parent["series_ref"]]
    if series["identity"] != st["identity"] or st["identity"][3:5] != [job, snap]:
        raise Gap("Выборка другой публикации или сессии", "unavailable")
    for key in series["window"]:
        point_ref = series["calendar"][key]["ref"]
        if point_ref:
            item = st["obs"].get(point_ref)
            if not item or not item.get("usable") or source_ref(item["citation"]) != point_ref:
                raise Gap("Исходное наблюдение недоступно", "unavailable")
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
    if len(keys) > 1:
        ends = [calendar[k]["end_date"] for k in keys]
        starts = [calendar[k]["start_date"] for k in keys]
        if (
            not all(ends + starts)
            or any(a > b for a, b in zip(starts, ends, strict=True))
            or any(e >= s for e, s in zip(ends[:-1], starts[1:], strict=True))
        ):
            raise Gap("Не доказаны непересекающиеся интервалы ряда")


def _evaluate(op, values, dimension, question):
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
            return show(result), "fraction", f"{show(result * 100)}%", hits
    display = format_money(question, result, dimension) if dimension[0] == "money" else None
    if display is False:
        raise Gap("Не подтверждены единицы вывода")
    return show(result), dimension[1], display or f"{show(result)} {dimension[1]}", hits


def calculate_scoped(
    model: ScopedCompute, st, job, snap, question="", task=None, catalog=(), sheets=()
):
    task = task or {}
    proposal = model.model_dump(by_alias=True, exclude_none=True)
    [(op, arg)] = proposal["expr"].items()
    parent, series = _resolve(st, model.scope, job, snap)
    calendar = series["calendar"]
    chosen, removed, params = select(parent, calendar, proposal["select"], question)
    scope = parent
    scope_ref = model.scope
    if proposal["select"]:
        scope = {
            "series_ref": parent["series_ref"],
            "parent_ref": model.scope,
            "selected": chosen,
            "excluded": removed,
            "select": proposal["select"],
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
        refs, roles = arg, _ROLES[op]
    if not refs:
        raise Gap("Нет чисел среди выбранных периодов", "missing")
    check_inputs(task, question, refs, st, catalog, sheets, False)
    operands = [st["obs"][r] for r in refs]
    citations = [o["citation"] for o in operands]
    _align(citations, calendar, [k for k in chosen if calendar[k]["ref"] in refs])
    parts = sorted(set.intersection(*(set(o["parts"]) for o in operands)))
    if not parts:
        raise Gap("У входов нет общей части поручения")
    excluded = [calendar[k]["ref"] for k in removed if calendar[k]["ref"]]
    unknown = {k: calendar[k]["reason"] for k in chosen if not calendar[k]["ref"]}
    for required in obligations(task, parts, operands, citations):
        for key in missing_keys(required, citations, excluded):
            if key not in removed:
                unknown.setdefault(key, "Нет входа для обязательного периода")
    with localcontext(Context(prec=_PRECISION)):
        pairs = [_kind(c) for c in citations]
        dimension = pairs[0][0]
        if any(d != dimension for d, _ in pairs):
            raise Gap("Несовместимые единицы или валюты")
        amount, unit, display, hits = _evaluate(op, [v for _, v in pairs], dimension, question)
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
        "status": status,
        "question": question,
    }
    result_ref = make_ref("calc", job, snap, record)
    refs_out = {
        "scope_ref": scope_ref,
        "series_ref": parent["series_ref"],
        "parent_ref": scope["parent_ref"],
        "result_ref": result_ref,
    }
    data = {**result, "refs": refs_out, "parameters": parameters(question), "inputs": inputs}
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
        "refs": refs_out,
        "parts": parts,
        "citations": citations,
        "reduction": True,
        "input_count": len(inputs),
        "excluded": excluded,
        "missing_keys": list(unknown),
        "inputs": inputs,
    }
    store_record(st, "scopes", scope_ref, scope)
    store_record(st, "results", result_ref, record)
    return reply(status, data, facts=[fact], missing=[f"{k}: {v}" for k, v in unknown.items()])
