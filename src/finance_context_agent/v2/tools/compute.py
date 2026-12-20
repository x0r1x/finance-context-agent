"""Decimal operations over previously issued evidence. Never executes model-supplied code."""

from __future__ import annotations

from decimal import Decimal, localcontext
from operator import eq, ge, gt, le, lt
from statistics import median

from .coverage import assess, record_selection
from .data_contract import Compute, Gap, dec, make_ref, norm, portion, reply, show, source_label
from .period_scope import source_interval
from .question_scope import (
    check_exclusions,
    format_money,
    scoped_text,
    threshold_from_text,
    validate_comparator,
    validate_ref_comparator,
)
from .selection import local_question
from .sum_scope import check_sum

_SCALES = {"unit": 1, "k": 1000, "m": 1000000, "bn": 1000000000}
_BINARY = {"difference", "ratio", "change_pct", "percentage_points", "share_pct"}
_SELECT = {"filter", "exclude_periods", "minimum", "maximum"}
_LABEL = {
    "sum": "Сумма",
    "median": "Медиана",
    "difference": "Разность (первое минус второе)",
    "ratio": "Отношение (первое / второе)",
    "absolute": "Модуль",
    "share_pct": "Доля первого во втором",
    "change_pct": "Изменение от первого ко второму",
    "percentage_points": "Изменение от первого ко второму",
}


def _kind(c):
    unit = c["unit"] or {}
    kind, currency = norm(unit.get("kind")), str(unit.get("currency") or "").strip().upper()
    raw = str(c["value"]).strip()
    if currency and kind and kind not in {"money", "currency", "денежный"}:
        raise Gap("Противоречивые тип величины и валюта")
    if kind in {"money", "currency", "денежный"} or currency:
        if (
            not currency
            or c.get("scale_factor") not in {1, 1000, 1000000, 1000000000}
            or unit.get("scale") not in _SCALES
            or _SCALES[unit["scale"]] != c["scale_factor"]
        ):
            raise Gap("Не подтверждены валюта и масштаб")
        return ("money", currency), dec(raw) * c["scale_factor"]
    if kind in {"%", "percent", "rate", "процент"}:
        # Bare 0.7 in a rate row is not proof of 0.7% versus 70%.
        if not raw.endswith("%"):
            raise Gap("Не доказано, что ставка записана в процентах, а не долях")
        return ("percent", "%"), dec(raw)
    if kind in {"ratio", "multiple", "коэффициент", "x", "count", "units", "quantity"}:
        if unit.get("scale") not in {None, "unit"} or c.get("scale_factor") not in {None, 1}:
            raise Gap("Не подтверждён масштаб входа")
        return (kind, kind), dec(raw)
    raise Gap("Не доказана совместимость единиц входа")


def _periods(citations, operation):
    return {
        source_interval(c) if operation == "sum" else portion(c["period_id"], c["timeline"])
        for c in citations
    }


def _align(citations: list[dict], operation: str):
    scopes = {x.get("scenario") for x in citations}
    historical_series = (
        operation in {"exclude_periods", "minimum", "maximum"}
        and scopes == {"actual", "forecast"}
        and all(c.get("phase") == c["scenario"] for c in citations)
        and len({c["row_key"] for c in citations}) == 1
        and all(
            c["timeline"].get("start_date") and c["timeline"].get("end_date") for c in citations
        )
        and max(c["timeline"]["end_date"] for c in citations if c["phase"] == "actual")
        < min(c["timeline"]["start_date"] for c in citations if c["phase"] == "forecast")
    )
    phases = {c.get("phase") for c in citations}
    if "conflicting" in scopes or (not historical_series and (len(scopes) > 1 or len(phases) > 1)):
        raise Gap("Разные или противоречивые сценарии")
    for key in ("report", "perimeter"):
        if len({c.get(key) for c in citations}) > 1:
            raise Gap("Разные отчёты или периметры")
    rows = {c["row_key"] for c in citations}
    periods = _periods(citations, operation)
    if len(rows) > 1:
        if len(periods) != 1:
            raise Gap("Периоды разных строк не совпадают")
        if len({c["timeline"].get("axis_id") for c in citations}) > 1 and (
            not citations[0]["timeline"].get("start_date")
            or not citations[0]["timeline"].get("end_date")
        ):
            raise Gap("Разные временные оси без подтверждённых общих дат")
    elif len({c["timeline"].get("axis_id") for c in citations}) > 1:
        raise Gap("Показатели с разных осей не склеиваются")


def _ratio(a, b):
    if not b:
        raise Gap("Нулевой знаменатель", "missing")
    return a / b


def calculate(
    args: Compute,
    store: dict,
    book: str,
    snap: str,
    question: str = "",
    task: dict | None = None,
    catalog=(),
) -> dict:
    task = task or {}
    refs = args.refs
    if len(set(refs)) != len(refs):
        raise Gap("Повтор одного операнда требует отдельного подтверждения")
    operands = []
    for ref in refs:
        if ref not in store["obs"]:
            raise Gap("Неизвестная ссылка на значение")
        operands.append(store["obs"][ref])
    op = args.operation
    if op in _BINARY and len(refs) != 2 or op == "absolute" and len(refs) != 1:
        raise Gap("Не совпадает число операндов")
    if (
        args.excluded_periods
        and op != "exclude_periods"
        or (args.comparison or args.threshold_ref or args.threshold_quote)
        and op != "filter"
    ):
        raise Gap("Лишнее условие для выбранной операции")
    if any(not x.get("usable", False) for x in operands):
        raise Gap("Есть неподтверждённые операнды")
    citations = [o["citation"] for o in operands]
    sources = []
    seen = set()
    # Older checkpoints kept only unique citations. Their multiplicity is unknown.
    reused = any("lineage" in o and o.get("reused_source") is not False for o in operands)
    for operand in operands:
        for c in operand.get("lineage") or [operand["citation"]]:
            key = (c["job_id"], c["snapshot"], c["sheet"], c["cell"], c["period_id"])
            if key in seen:
                reused = True
            else:
                sources.append(c)
                seen.add(key)
    if len(sources) > 64:
        raise Gap("Слишком много входов для проверяемого расчёта")
    if op in _SELECT | {"median"}:
        if len({portion(c["period_id"], c["timeline"]) for c in citations}) != len(citations):
            raise Gap("Периоды выборки должны быть уникальны")
        if len({c["row_key"] for c in citations}) != 1:
            raise Gap("Выборка по периодам должна относиться к одной строке")
    if op == "sum":
        check_sum(operands, sources)
    # Calculated row keys describe expressions, not the underlying series.
    _align(sources if op == "sum" else citations, op)
    reduction = op in _SELECT | {"sum", "median"} or any(o.get("reduction") for o in operands)
    evidence = assess(task, operands, sources, reduction, store)
    if task.get("parts") and len(evidence["parts"]) == 1:
        fragment = task["parts"][evidence["parts"][0] - 1]["quote"]
        question = fragment + " " + question if task.get("parent") else fragment
    elif (
        not task.get("parts")
        and len({c["row_key"] for c in sources}) == 1
        and not args.threshold_ref
    ):
        question = local_question(question, sources[0], catalog)
    if not args.threshold_ref and len({c["sheet"] for c in sources}) == 1:
        question = scoped_text(question, {"sheet": sources[0]["sheet"]}) or ""

    def result_with_evidence(data, text, proof):
        missing = evidence["missing_keys"]
        return reply(
            "partial" if missing else "ok",
            data,
            facts=[{"text": text, "citations": proof, "input_count": len(sources), **evidence}],
            missing=[f"{key}: нет подтверждённого входа расчёта" for key in missing],
        )

    with localcontext() as context:
        context.prec = 96
        pairs = [
            (tuple(o["dimension"]), dec(o["amount"])) if "dimension" in o else _kind(o["citation"])
            for o in operands
        ]
        dimension = pairs[0][0]
        if any(d != dimension for d, _ in pairs):
            raise Gap("Валюты, единицы или размерности не совпадают")
        values = [v for _, v in pairs]
        if op in _SELECT:
            if op in {"minimum", "maximum"}:
                target = (min if op == "minimum" else max)(values)
                chosen = [i for i, v in enumerate(values) if v == target]
            elif op == "exclude_periods":
                exclusions = {norm(p) for p in args.excluded_periods}
                if not exclusions or exclusions - {norm(c["period_id"]) for c in citations}:
                    raise Gap("Исключаемый период отсутствует в переданной выборке")
                # Resolve ordinal exclusions on the parent calendar. The first
                # surviving point must not become another "first year".
                prior = evidence["excluded"]
                if any(ref not in store["obs"] for ref in prior):
                    raise Gap("Исходная выборка исключения не подтверждена")
                original = citations + [store["obs"][ref]["citation"] for ref in prior]
                check_exclusions(question, original, exclusions)
                chosen = [
                    i for i, c in enumerate(citations) if norm(c["period_id"]) not in exclusions
                ]
            else:
                if not args.comparison or bool(args.threshold_ref) == bool(args.threshold_quote):
                    raise Gap("Нужен один подтверждённый порог")
                if args.threshold_quote:
                    validate_comparator(
                        question, args.threshold_quote, args.comparison, citations[0].get("label")
                    )
                    threshold = threshold_from_text(args.threshold_quote, question, dimension)
                    threshold_c = {"source_type": "user_threshold", "quote": args.threshold_quote}
                elif args.threshold_ref in store["obs"]:
                    limit_operand = store["obs"][args.threshold_ref]
                    if "lineage" in limit_operand:
                        raise Gap("Для порога нужна исходная ячейка или цитата пользователя")
                    threshold_c = limit_operand["citation"]
                    validate_ref_comparator(question, args.comparison, limit_operand, operands)
                    tdim, threshold = _kind(threshold_c)
                    if tdim != dimension or any(
                        threshold_c.get(k) != citations[0].get(k)
                        for k in ("scenario", "phase", "perimeter", "report")
                    ):
                        raise Gap("Порог задан в другой единице или другом сценарии")
                else:
                    raise Gap("Нет источника порога")
                compare = {"lt": lt, "le": le, "eq": eq, "gt": gt, "ge": ge}[args.comparison]
                chosen = [i for i, v in enumerate(values) if compare(v, threshold)]
            selected = [
                {"ref": refs[i], "period_id": citations[i]["period_id"], "value": show(values[i])}
                for i in chosen
            ]
            # Always state the actual universe; never claim a workbook-wide minimum on a subset.
            scope = ", ".join(c["period_id"] for c in citations)
            hits = "; ".join(f"{q['period_id']}: {q['value']} {dimension[1]}" for q in selected)
            text = f"Операция {op} среди выбранных периодов ({scope}): {hits or 'нет совпадений'}."
            if op == "filter":
                text += f" Порог: {args.comparison} {show(threshold)} {dimension[1]}."
            proof = list(sources) + ([threshold_c] if op == "filter" else [])
            if op in {"filter", "exclude_periods"}:
                record_selection(task, store, evidence, operands, chosen)
            return result_with_evidence({"selected": selected, "scope": scope}, text, proof)
        if op == "median":
            result = median(values)
        elif op == "sum":
            if dimension[0] not in {"money", "count", "quantity", "units"}:
                raise Gap("Единица измерения не допускает суммирования")
            result = sum(values, Decimal(0))
        elif op == "absolute":
            result = abs(values[0])
        elif op == "difference":
            result = values[0] - values[1]
        elif op == "change_pct":
            result = _ratio(values[1] - values[0], values[0]) * 100
        elif op == "percentage_points":
            if dimension != ("percent", "%"):
                raise Gap("Для п.п. нужны две подтверждённые ставки в процентах")
            result = values[1] - values[0]
        else:
            result = _ratio(values[0], values[1]) * (100 if op == "share_pct" else 1)
    unit = {"percentage_points": "п.п.", "change_pct": "%", "share_pct": "%", "ratio": "×"}.get(
        op, dimension[1]
    )
    amount = show(result)
    data = {"operation": op, "refs": refs, "unit": unit, "value": amount}
    data["ref"] = make_ref("calc", book, snap, data)
    output_kind = {
        "ratio": ("ratio", "ratio"),
        "share_pct": ("percent", "%"),
        "change_pct": ("percent", "%"),
        "percentage_points": ("pp", "п.п."),
    }.get(op, dimension)
    shared = len(_periods(citations, op)) == 1
    same_series = len({(c["row_key"], c["timeline"].get("axis_id")) for c in citations}) == 1
    pair = (
        same_series
        and len(citations) == 2
        and op in {"difference", "change_pct", "ratio", "percentage_points", "share_pct"}
    )
    series = make_ref(
        "series",
        book,
        snap,
        {
            "operation": op,
            "rows": [c["row_key"] for c in citations],
            "scenes": [c.get("scenario") for c in citations],
            "axes": [c["timeline"].get("axis_id") for c in citations],
            "dimension": output_kind,
        },
    )
    period = citations[0]["period_id"] if shared else data["ref"]
    timeline = citations[0]["timeline"] if shared else {"axis_id": data["ref"]}
    if pair and not shared:
        # Both dates (in operand order), never a fabricated standalone reporting period.
        period = " → ".join(c["period_id"] for c in citations)
        timeline = {
            "axis_id": series,
            "operand_periods": [list(portion(c["period_id"], c["timeline"])) for c in citations],
        }
    display = format_money(question, result, output_kind) if output_kind[0] == "money" else None
    if display is False:
        raise Gap("Не подтверждены единицы вывода: пересчёт между валютами не выполняется")
    witness = {
        "job_id": book,
        "snapshot": snap,
        "row_key": series if shared or pair else data["ref"],
        "period_id": period,
        "timeline": timeline,
        "scenario": citations[0]["scenario"],
        **{k: citations[0][k] for k in ("phase", "perimeter", "report") if citations[0].get(k)},
    }
    if data["ref"] not in store["obs"] and len(store["obs"]) >= 256:
        del store["obs"][next(iter(store["obs"]))]
    store["obs"][data["ref"]] = {
        "citation": witness,
        "usable": True,
        "lineage": sources,
        "reused_source": reused,
        "dimension": output_kind,
        "amount": amount,
        **evidence,
    }
    inputs = "; ".join(
        f"{c['sheet']}!{c['cell']} ({source_label(c)}, {c['period_id']})" for c in sources
    )

    return result_with_evidence(
        data,
        f"{_LABEL[op]}: {display or (amount + chr(32) + unit)}. Входы: {inputs}.",
        sources,
    )
