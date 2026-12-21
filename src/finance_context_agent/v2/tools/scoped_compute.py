"""Execute a bounded expression on a saved read. No lookup by label, value or address."""

import re
from decimal import Context, localcontext

from ..task import check_inputs
from .arithmetic import extreme, relative_change, subtract
from .compute import _kind
from .coverage import missing_keys, obligations, source_ref, unbound_exclusion
from .data_contract import Gap, ScopedCompute, make_ref, norm, reply, show, source_label
from .question_scope import format_money, without_titles
from .scope_calendar import save_scope as save_scope
from .scope_calendar import store_record
from .scope_request import check_measure
from .scope_select import interval, parameters, select

_PRECISION = 320
_LABEL = {"min": "Минимум", "max": "Максимум", "sub": "Разность", "pct_change": "Изменение"}
_ROLES = {"sub": ["minuend", "subtrahend"], "pct_change": ["current", "base"]}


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


def _check_roles(question, op, periods):
    """When the user states the order, equal amounts cannot excuse a swap."""
    text = without_titles(question)
    key = r"\b(\d{4}(?:q[1-4]|-\d\d-\d\d)?)\b(?:\s+(?:год[ауе]?|г\.|year)\b)?"
    forward = rf"\b(?:с|от|from)\s+{key}\s+(?:по|к|до|to|through)\s+{key}"
    expected = [[b, a] for a, b in re.findall(forward, text)]
    # 'From A to B' and 'B relative to A' give the same ordered pair.
    remaining = re.sub(forward, " ", text)
    expected.extend([b, a] for a, b in re.findall(rf"{key}\s*→\s*{key}", remaining))
    expected.extend(
        [a, b]
        for a, b in re.findall(
            rf"{key}\s+(?:к|относительно|relative to|compared (?:to|with))\s+{key}", remaining
        )
    )
    if op == "sub":
        expected.extend([a, b] for a, b in re.findall(rf"{key}\s*(?:−|минус|minus)\s*{key}", text))
    named = set(re.findall(key, text))
    if (expected and list(map(norm, periods)) not in expected) or (
        len(named) == 2 and set(map(norm, periods)) != named
    ):
        raise Gap("Порядок входов не соответствует указанным периодам")
    return bool(expected) or len(named) == 2


def _evaluate(op, values, dimension, question, citations):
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
    display = format_money(question, result, dimension) if dimension[0] == "money" else None
    if display is False:
        raise Gap("Не подтверждены единицы вывода")
    if not display and dimension[0] == "money":
        factors = {c["scale_factor"] for c in citations}
        if len(factors) == 1:
            factor = factors.pop()
            scale = {1000: "тыс.", 1000000: "млн", 1000000000: "млрд"}.get(factor)
            if scale:
                display = f"{show(result / factor)} {scale} {dimension[1]}"
    return show(result), dimension[1], display or f"{show(result)} {dimension[1]}", hits


def calculate_scoped(
    model: ScopedCompute, st, job, snap, question="", task=None, catalog=(), sheets=()
):
    task = task or {}
    proposal = model.model_dump(by_alias=True, exclude_none=True)
    [(op, arg)] = proposal["expr"].items()
    parent, series = _resolve(st, model.scope, job, snap)
    calendar = series["calendar"]
    fragment = question
    goals = task.get("parts") or []
    if len(goals) > 1:
        candidates = [
            g
            for g in goals
            if all(
                not g.get(k) or norm(g[k]) == norm(series["coverage"].get(k))
                for k in ("label", "sheet")
            )
        ]
        if len(candidates) != 1:
            raise Gap("Нужно однозначно подтвердить часть поручения", "ambiguous")
        fragment = candidates[0]["quote"]
    chosen, removed, params = select(
        parent, calendar, proposal["select"], fragment, binary=op in _ROLES
    )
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
        explicit_pair = _check_roles(fragment, op, [known[r] for r in refs])
    if not refs:
        raise Gap("Нет чисел среди выбранных периодов", "missing")
    check_inputs(task, question, refs, st, catalog, sheets, False, scoped=True)
    operands = [st["obs"][r] for r in refs]
    citations = [o["citation"] for o in operands]
    check_measure(fragment, citations[0]["label"])
    _align(citations, calendar, [k for k in chosen if calendar[k]["ref"] in refs])
    parts = sorted(set.intersection(*(set(o["parts"]) for o in operands)))
    if not parts:
        raise Gap("У входов нет общей части поручения")
    excluded = [calendar[k]["ref"] or unbound_exclusion(series["coverage"], k) for k in removed]
    unknown = {k: calendar[k]["reason"] for k in chosen if not calendar[k]["ref"]}
    unused = []
    if op in _ROLES and explicit_pair:
        # A binary expression consumes exactly its two named cells. Other
        # members of the saved series are neither unknown nor operands.
        unused = [k for k in chosen if k not in {known[r] for r in refs}]
        unknown = {}
        excluded.extend(
            calendar[k]["ref"] or unbound_exclusion(series["coverage"], k) for k in unused
        )
    for required in obligations(task, parts, operands, citations):
        for key in missing_keys(required, citations, excluded):
            unknown.setdefault(key, "Нет входа для обязательного периода")
    with localcontext(Context(prec=_PRECISION)):
        pairs = [_kind(c) for c in citations]
        dimension = pairs[0][0]
        if any(d != dimension for d, _ in pairs):
            raise Gap("Несовместимые единицы или валюты")
        amount, unit, display, hits = _evaluate(
            op, [v for _, v in pairs], dimension, fragment, citations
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
        "status": status,
        "question": question,
        "fragment": fragment,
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
        # Only period exclusions checked against the user's selection can waive
        # an endpoint of a named window. Unused binary operands never qualify.
        "selection_exclusions": list(removed) if op in {"min", "max"} and params else [],
        "missing_keys": list(unknown),
        "inputs": inputs,
    }
    store_record(st, "scopes", scope_ref, scope)
    store_record(st, "results", result_ref, record)
    return reply(status, data, facts=[fact], missing=[f"{k}: {v}" for k, v in unknown.items()])
