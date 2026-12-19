"""Strictly direct graph edges. Ranges and unresolved endpoints stay explicitly partial."""

from __future__ import annotations

import re

from .data_contract import Gap, dec, reply

_ADDR = re.compile(r"\$?[A-Z]{1,3}\$?[1-9]\d{0,6}", re.ASCII)


async def inspect_links(parser, job, direction, c):
    origin = f"{c['sheet']}!{c['cell']}"
    doc = await parser.trace(job, origin, direction=direction, depth=1)
    if (doc.get("origin"), doc.get("direction"), doc.get("depth")) != (origin, direction, 1):
        raise Gap("FCB вернул граф для другой точки или направления", "unavailable")
    nodes = doc.get("nodes")
    edges = doc.get("edges")
    if not isinstance(nodes, list) or not isinstance(edges, list):
        raise Gap("Некорректный формат графа", "unavailable")
    by_id = {}
    for n in nodes:
        if (
            not isinstance(n, dict)
            or not isinstance(n.get("node_id"), str)
            or n["node_id"] in by_id
        ):
            raise Gap("Неоднозначный узел графа", "unavailable")
        by_id[n["node_id"]] = n
    if origin not in by_id or by_id[origin].get("depth") != 0:
        raise Gap("Граф не подтвердил исходную ячейку", "missing")
    gaps = []
    if doc.get("stopped") not in {None, "depth", "leaf", "complete", "input"}:
        gaps.append("Граф остановлен до доказательства полноты")
    found = []
    for edge in edges:
        if not isinstance(edge, dict):
            raise Gap("Некорректное ребро графа", "unavailable")
        src, tgt = edge.get("source"), edge.get("target")
        here, nxt = (src, tgt) if direction == "precedents" else (tgt, src)
        if here != origin:
            continue
        n = by_id.get(nxt)
        if not n or n.get("depth") != 1:
            gaps.append("Диапазон или неразрешённая ссылка")
            continue
        sheet, addr = n.get("sheet"), n.get("addr") or ""
        if "!" in addr:
            before, _, addr = addr.rpartition("!")
            if before != sheet:
                raise Gap("Лист узла не совпал с адресом", "unavailable")
        if not sheet or not _ADDR.fullmatch(addr) or nxt != f"{sheet}!{addr}":
            gaps.append("Не подтверждён точный адрес узла")
            continue
        if len(found) >= 24:
            gaps.append("Показаны не все прямые связи")
            break
        if nxt not in found:
            found.append(nxt)
    if not found:
        gaps.append("Подтверждённых прямых связей не получено; это не доказательство их отсутствия")
    action = "читает" if direction == "precedents" else "используется в"
    text = f"{origin} {action}: {', '.join(found) or 'нет подтверждённых адресов'}."
    text += " Это связь по формуле, не результат сценарного пересчёта."
    evidence = [
        c,
        *[
            {
                "job_id": job,
                "snapshot": c["snapshot"],
                "sheet": r.rpartition("!")[0],
                "cell": r.rpartition("!")[2],
                "source_type": "FCB/graph/trace",
                "direction": direction,
                "origin": origin,
            }
            for r in found
        ],
    ]
    return reply(
        "partial" if gaps else "ok",
        {"origin": origin, "direction": direction, "addresses": found},
        facts=[{"text": text, "citations": evidence}],
        missing=list(dict.fromkeys(gaps)),
    )


async def inspect_cell_kind(parser, job, c):
    origin = f"{c['sheet']}!{c['cell']}"
    doc = await parser.trace(job, origin, direction="precedents", depth=1)
    if (doc.get("origin"), doc.get("direction"), doc.get("depth")) != (origin, "precedents", 1):
        raise Gap("Граф не подтвердил запрошенную ячейку", "unavailable")
    nodes = doc.get("nodes")
    roots = (
        [n for n in nodes if isinstance(n, dict) and n.get("depth") == 0]
        if isinstance(nodes, list)
        else []
    )
    if len(roots) != 1:
        raise Gap("Нет однозначного исходного узла", "missing")
    n = roots[0]
    if (n.get("node_id"), n.get("depth"), n.get("sheet")) != (origin, 0, c["sheet"]) or (
        n.get("addr") not in (c["cell"], origin)
        or any(n.get(k) is not None and n[k] != c[k] for k in ("row_key", "period_id"))
    ):
        raise Gap("Область узла графа отличается от области наблюдения", "unavailable")
    if n.get("cached_value") is None or dec(n["cached_value"]) != dec(c["value"]):
        raise Gap("Нет совпадающего числового значения узла и наблюдения", "missing")
    formula = n.get("formula")
    if n.get("node_type") == "calculated" and isinstance(formula, str) and formula.strip():
        kind, desc = "formula", "формула с сохранённым значением"
    elif n.get("node_type") == "input" and formula in (None, ""):
        kind, desc = "literal", "числовая константа"
    else:
        raise Gap("Граф не доказывает тип ячейки", "missing")
    data = {"cell_kind": kind, "origin": origin, "value": c["value"]}
    if kind == "formula" and len(formula) <= 1000:
        data["formula"] = formula
    evidence = {**c, "source_type": "FCB/graph/trace", **data}
    return reply(
        "ok",
        data,
        facts=[{"text": f"{origin}: {desc}, значение {c['value']}.", "citations": [evidence]}],
    )
