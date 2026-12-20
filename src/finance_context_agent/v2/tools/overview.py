"""Bounded discovery from summary-2, catalog-2 and observation-2. No value evidence."""

import json
from itertools import groupby, islice, zip_longest

from .data_contract import norm, reply


def _sample(items, limit):
    # Round robin: a sheet with many headings must not crowd out every other sheet.
    groups = {}
    for item in items:
        groups.setdefault(item["sheet"], []).append(item)
    return islice((x for batch in zip_longest(*groups.values()) for x in batch if x), limit)


def _flags(period):
    return tuple(sorted(k for k, v in (period.get("flags") or {}).items() if v is True))


def _axis(axis, label):
    # Preserve published order, including reverse axes and conflicting flags. Endpoints
    # describe the sequence, never an inferred continuous calendar or a row's coverage.
    spans, notes = [], []
    periods = axis.get("periods") or []
    for flags, group in groupby(periods, _flags):
        points = list(group)
        first, last = points[0], points[-1]
        span = {
            "flags": list(flags),
            "count": len(points),
            "first": first["period_key"],
            "last": last["period_key"],
            "first_dates": [first.get("start_date"), first.get("end_date")],
            "last_dates": [last.get("start_date"), last.get("end_date")],
        }
        spans.append(span)
        keys = span["first"]
        if len(points) > 1:
            keys += f" … {span['last']} ({len(points)})"
        notes.append(f"{keys} [{', '.join(flags) or 'нет активных флагов'}]")
        if len(spans) == 6:
            break
    truncated = sum(s["count"] for s in spans) < len(periods)
    item = {
        "sheet": axis["sheet"],
        "axis_id": axis["id"],
        "example": label,
        "grain": axis.get("grain"),
        "total_periods": len(periods),
        "spans": spans,
        "truncated": truncated,
    }
    text = (
        f"Лист «{axis['sheet']}», ось {axis['id']} ({axis.get('grain') or 'шаг неизвестен'}). "
        f"Ключи по порядку и флаги оси{', выборка' if truncated else ''} — "
        + ", ".join(notes)
        + "."
    )
    return item, text


def describe(job, snap, sheet, summary, axes, linked, sections, witnesses, limit):
    sheets = list(dict.fromkeys(s for s, _ in sections))
    names = summary.get("sheets")
    known = (
        isinstance(names, list)
        and bool(names)
        and all(isinstance(s, str) and 0 < len(s) <= 31 for s in names)
        and len(set(names)) == len(names)
    )
    selected = [s for s in names if not sheet or norm(sheet) == norm(s)] if known else []
    if not selected and not sections:
        return reply("missing", missing=["Нет доступных листов или строк в выбранной области"])
    local = [a for a in axes if (a.get("sheet"), a.get("id")) in linked and a.get("periods")]
    missing, facts = [], []
    data = {
        "file_sheets": selected[:40] if known else None,
        "file_sheet_count": len(names) if known else None,
        "sheets": sheets[:40],
        "catalog_sheet_count": len(sheets),
        "sections": [],
        "total_sections": len(sections),
        "axes": [],
        "total_axes": len(local),
        "observation_sample": [],
        "scope": (
            "file_sheets — summary FCB, sheets и разделы — подписанные строки каталога FCB. "
            "Оси и подсказки строк не доказывают наличие значений и непрерывность шкалы. "
            "observation_sample — до одного наблюдения FCB на лист, без проверки всего ряда. "
            "Фаза и сценарий требуют явной разметки, отчёт и периметр не подтверждены. "
            "Раскрыть лист через book_overview(sheet), пример через find_rows(query, sheet)."
        ),
    }

    def fact(text, source, **fields):
        citation = {"job_id": job, "snapshot": snap, "source_type": "FCB/" + source, **fields}
        facts.append({"text": text, "citations": [citation]})

    if known and set(sheets) - set(selected):
        missing.append("Списки листов в каталоге и метаданных файла расходятся")
        known = False
        data["file_sheets"] = data["file_sheet_count"] = None
    if known:
        prefix = "Выбранные листы" if sheet else f"В книге листов — {len(names)}"
        shown = ", ".join(selected[:12])
        fact(
            f"{prefix}. {shown}{' и другие' if len(selected) > 12 else ''}.",
            "summary",
            sheets=selected[:12],
        )
    else:
        missing.append("Состав файла неизвестен, охват определяется по каталогу FCB")
    if len(selected) > 40 or len(sheets) > 40:
        missing.append("Показана часть листов")
    fact(
        ("" if known else "Состав всего файла не подтверждён. ")
        + f"В каталоге FCB в выбранной области листов с подписанными строками — {len(sheets)}, "
        f"разделов с учётом строк без заголовка — {len(sections)}. "
        "Обзор проверяет наблюдения выборочно и не включает аудит.",
        "catalog",
        sheet=sheet,
    )
    # Leave room for sheet names, refs and graph.result_fields metadata (20k chars).
    remaining = 11500
    # Reserve space for headings even when observations and axes have verbose labels.
    reserve = {"observation_sample": 6500, "axes": 3000, "sections": 0}

    def include(bucket, item, text, source="catalog", **fields):
        nonlocal remaining
        cost = len(json.dumps([item, text], ensure_ascii=False)) + 120
        if cost <= remaining - reserve[bucket] and len(text) <= 640:
            remaining -= cost
            data[bucket].append(item)
            fact(text, source, sheet=item["sheet"], **fields)

    for w in witnesses:
        text = (
            f"Пример наблюдения «{w['sheet']}»!{w['cell']} — {w['label']}, ключ {w['period_id']}"
            + (f", статус {w['value_status']}" if w["value_status"] else "")
            + (f", метка сценария {w['scenario']}" if w["scenario"] else "")
            + "."
        )
        include(
            "observation_sample",
            w,
            text,
            "observations",
            **{k: v for k, v in w.items() if k not in ("sheet", "truncated")},
        )
    if len(data["observation_sample"]) < len(sheets):
        missing.append("Наблюдения подтверждены не на всех листах каталога")
    for axis in _sample(local, 10):
        item, text = _axis(axis, linked[axis["sheet"], axis["id"]])
        include("axes", item, text, axis_id=axis["id"])
    if len(data["axes"]) < len(local) or any(a["truncated"] for a in data["axes"]):
        missing.append("Показана часть осей или их флагов")
    if set(sheets) - {a["sheet"] for a in local} or len(local) < len(linked):
        missing.append("Не на всех листах с разметкой подтверждена шкала периодов")
    for sec in _sample(sections.values(), limit):
        hints = [
            {"label": label, "unit": u, "currency": c, "scale": s}
            for (u, c, s), label in islice(sec["hints"].items(), 4)
        ]
        if len(hints) < len(sec["hints"]):
            missing.append("Показана часть подсказок единиц")
        heading = " / ".join(sec["path"]) or "без указанного раздела"
        text = (
            f"Лист «{sec['sheet']}», {heading}. Подписанных строк — {sec['count']}, "
            f"например {', '.join(sec['examples'])}."
        )
        for hint in hints:
            units = " ".join(hint[k] for k in ("unit", "currency", "scale") if hint[k])
            text += f" Подсказка для «{hint['label']}» — {units}."
        include("sections", {**sec, "hints": hints}, text, label_path=sec["path"])
    if len(data["sections"]) < len(sections):
        missing.append("Показана часть разделов")
    return reply(
        "partial" if missing else "ok", data, facts=facts, missing=list(dict.fromkeys(missing))
    )
