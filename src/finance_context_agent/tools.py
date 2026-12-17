"""Book tools. The model sees slices, never the workbook."""

from __future__ import annotations

import logging
import re
import time
from decimal import Decimal
from typing import Any

from finance_context_agent.anchors import (
    AnchorChooser,
    anchor_keys,
    build_anchors,
    has_period_words,
)
from finance_context_agent.calculate import calculate
from finance_context_agent.catalog import compact_row
from finance_context_agent.citations import direct_precedents, formula_text_of
from finance_context_agent.clients.parser import ParserError
from finance_context_agent.periods import periods_from_question, resolve_periods
from finance_context_agent.select import book_key
from finance_context_agent.settings import Settings
from finance_context_agent.text_numbers import display_cached, fold_decimal

logger = logging.getLogger(__name__)

_WORD = re.compile(r"[0-9A-Za-zА-Яа-яЁё]+")
_LIVE = frozenset({"mapped", "abstained"})
_QUALITY_CAP = 24
# Джоба парсера в работе — то же правило, что у самого парсера (routes/jobs.py, queued/running).
_BUILDING = frozenset({"queued", "running"})


def tool_schemas() -> list[dict[str, Any]]:
    return [
        _schema(
            "list_books",
            "Готовые книги: job_id и имя файла. "
            "Вызывай, когда спрашивают книги, файлы, эксели или документы.",
            {},
            [],
        ),
        _schema(
            "open_book",
            "Открыть книгу по имени файла. Два совпадения не выбирают книгу.",
            {"filename": {"type": "string"}},
            ["filename"],
        ),
        _schema(
            "search_rows",
            "Найти строки по подписи. Значений ячеек в ответе нет.",
            {
                "query": {"type": "string"},
                "sheet": {"type": "string"},
                "section": {"type": "string"},
            },
            ["query"],
        ),
        _schema(
            "read_cells",
            "Кэш выбранных row_key и периодов, формула и прямые входы.",
            {
                "row_keys": {"type": "array", "items": {"type": "string"}},
                "periods": {"type": "array", "items": {"type": "string"}},
            },
            ["row_keys"],
        ),
        _schema(
            "book_brief",
            "Саммари открытой книги: разделы и сырые итоги first, last, minimum, maximum, n.",
            {},
            [],
        ),
        _schema(
            "data_quality",
            "Дыры кэша, явный ноль, обрезка, масштаб, строки-проверки, исключения, предупреждения.",
            {},
            [],
        ),
        _schema(
            "calculate",
            "Посчитать выражение. Имена — ячейки, уже прочитанные в этом ходе.",
            {
                "expression": {"type": "string"},
                "bindings": {"type": "object"},
            },
            ["expression", "bindings"],
        ),
    ]


def _schema(
    name: str, description: str, properties: dict[str, Any], required: list[str]
) -> dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": properties,
                "required": required,
            },
        },
    }


async def run_tool(
    name: str,
    arguments: dict[str, Any] | None,
    *,
    parser: Any,
    registry: Any,
    owner: str,
    job_id: str,
    evidence: list[dict[str, Any]],
    settings: Settings,
    anchor_chooser: AnchorChooser | None = None,
) -> dict[str, Any]:
    """Run one tool. A parser failure is a result, not the end of the turn.

    ``anchor_chooser``: выбор CLM опорной точки для периода словами в ``read_cells``
    (``anchors.choose_anchor``); без него фраза периода честно остаётся неразобранной.
    """
    started = time.monotonic()
    try:
        outcome = await _dispatch(
            name,
            arguments or {},
            parser=parser,
            registry=registry,
            owner=owner,
            job_id=job_id,
            evidence=evidence,
            settings=settings,
            anchor_chooser=anchor_chooser,
        )
        result = outcome.get("result")
        # Сбой — само наличие ключа error: пустой код (503 {"error": ""}) тоже сбой.
        failed = isinstance(result, dict) and ("error" in result or result.get("ok") is False)
        verdict = "error" if failed else "ok"
    except ParserError as exc:
        logger.warning(
            "tool parser failure name=%s status=%s code=%s", name, exc.status, exc.code or "-"
        )
        outcome = {"result": _parser_failure(exc)}
        verdict = "parser_failure"
    # Без аргументов: в них бывает текст запроса пользователя (search_rows.query).
    logger.info(
        "tool run name=%s outcome=%s ms=%d", name, verdict, int((time.monotonic() - started) * 1000)
    )
    return outcome


async def _dispatch(
    name: str,
    args: dict[str, Any],
    *,
    parser: Any,
    registry: Any,
    owner: str,
    job_id: str,
    evidence: list[dict[str, Any]],
    settings: Settings,
    anchor_chooser: AnchorChooser | None = None,
) -> dict[str, Any]:
    if name == "list_books":
        return {"result": {"books": await _books(parser, registry, owner)}}
    if name == "open_book":
        return await _open(parser, registry, owner, str(args.get("filename") or ""))
    if name == "search_rows":
        if not job_id:
            return {"result": {"error": "книга не открыта"}}
        return {
            "result": await _search(
                parser,
                job_id,
                str(args.get("query") or ""),
                str(args.get("sheet") or ""),
                str(args.get("section") or ""),
                settings.catalog_search_limit,
            )
        }
    if name == "read_cells":
        if not job_id:
            return {"result": {"error": "книга не открыта"}}
        keys = [str(item) for item in (args.get("row_keys") or []) if str(item).strip()]
        periods = [str(item) for item in (args.get("periods") or []) if str(item).strip()]
        found = await _read(parser, job_id, keys, periods, settings, anchor_chooser)
        return {"result": found, "observations": list(found.get("observations") or [])}
    if name == "book_brief":
        if not job_id:
            return {"result": {"error": "книга не открыта"}}
        brief = _brief(await parser.get_context(job_id))
        return {"result": brief, "brief_values": _brief_numbers(brief)}
    if name == "data_quality":
        if not job_id:
            return {"result": {"error": "книга не открыта"}}
        return {"result": _quality(await parser.get_context(job_id))}
    if name == "calculate":
        done = _calculate(str(args.get("expression") or ""), args.get("bindings"), evidence)
        patch: dict[str, Any] = {"result": done}
        if done.get("ok"):
            patch["calculation"] = done
        else:
            logger.warning("tool calculate failed reason=%s", done.get("reason"))
        return patch
    return {"result": {"error": "неизвестный инструмент"}}


def _parser_failure(exc: ParserError) -> dict[str, Any]:
    if exc.status == 409 and exc.code == "report_not_ready":
        return {"error": "report_not_ready", "text": "Книга ещё собирается."}
    if exc.status == 404:
        return {"error": "not_found", "text": "Книга не найдена."}
    return {"error": exc.code, "status": exc.status}


async def _own_jobs(
    parser: Any, registry: Any, owner: str, event: str = "listed"
) -> list[dict[str, Any]]:
    """Готовые джобы парсера из реестра владельца, последняя использованная первой."""
    order = {job_id: place for place, job_id in enumerate(await registry.jobs(owner))}
    ready = await parser.list_jobs(status="succeeded")
    own = [job for job in ready if isinstance(job, dict) and str(job.get("job_id")) in order]
    logger.info("books %s owner=%s ready=%d own=%d", event, owner, len(ready), len(own))
    return sorted(own, key=lambda job: order[str(job.get("job_id"))])


async def _books(parser: Any, registry: Any, owner: str) -> list[dict[str, str]]:
    jobs = await _own_jobs(parser, registry, owner)
    books: list[dict[str, str]] = []
    for job in jobs:
        if not isinstance(job, dict):
            continue
        books.append(
            {
                "job_id": str(job.get("job_id") or ""),
                "source_filename": str(job.get("source_filename") or ""),
            }
        )
    return books


async def own_ready_books(parser: Any, registry: Any, owner: str) -> list[dict[str, Any]]:
    """Готовые книги владельца: список читается один раз и передаётся в ``find_own_book``."""
    return await _own_jobs(parser, registry, owner, "searched")


async def find_own_book(
    parser: Any,
    registry: Any,
    owner: str,
    filename: str,
    *,
    ready: list[dict[str, Any]] | None = None,
    strict: bool = False,
) -> dict[str, Any]:
    """Свои книги по имени файла без побочных эффектов: реестр и парсер только читаются.

    ``hits``: готовые книги владельца с таким именем. ``building``: готовых нет, но есть
    своя книга с этим именем в работе. Одно правило поиска для ``open_book`` и сравнения книг.
    ``ready``: уже прочитанный ``own_ready_books``; без него список читается здесь.
    ``strict``: имя названо в вопросе (книга части): совпадение по ``book_name_matches``, а не
    подстрока.
    """
    jobs = ready if ready is not None else await own_ready_books(parser, registry, owner)
    hits = _match_jobs(filename, jobs, strict=strict)
    building = not hits and await _building_match(parser, registry, owner, filename, strict=strict)
    return {"hits": hits, "building": building}


async def _open(parser: Any, registry: Any, owner: str, filename: str) -> dict[str, Any]:
    found = await find_own_book(parser, registry, owner, filename)
    hits = found["hits"]
    if found["building"]:
        # Своя книга с таким именем есть, но ещё собирается: то же, что 409 от парсера.
        logger.info("book open owner=%s outcome=building matches=0", owner)
        return {"result": {"error": "report_not_ready", "text": "Книга ещё собирается."}}
    if len(hits) != 1:
        logger.info(
            "book open owner=%s outcome=%s matches=%d",
            owner,
            "several" if hits else "not_found",
            len(hits),
        )
        return {"result": {"matches": [item["source_filename"] for item in hits]}}
    return await open_job(parser, registry, owner, hits[0])


async def open_job(parser: Any, registry: Any, owner: str, job: dict[str, Any]) -> dict[str, Any]:
    """Открывает одну уже выбранную готовую книгу владельца."""
    job_id = str(job["job_id"])
    logger.info("book open owner=%s outcome=opened matches=1 job_id=%s", owner, job_id)
    summary, _etag = await parser.get_summary(job_id)
    catalog, _book = await parser.get_axes(job_id)
    await registry.add(owner, job_id)
    return {
        "result": {
            "job_id": job_id,
            "source_filename": job["source_filename"],
            "sheets": list(summary.get("sheets") or []),
            "periods": _periods(catalog.get("axes") or []),
        },
        "job_id": job_id,
    }


async def _building_match(
    parser: Any, registry: Any, owner: str, filename: str, *, strict: bool = False
) -> bool:
    """Есть ли среди джоб владельца в работе (queued, running) одна с таким именем."""
    own = set(await registry.jobs(owner))
    building = [
        job
        for job in await parser.list_jobs()
        if isinstance(job, dict)
        and str(job.get("job_id")) in own
        and job.get("status") in _BUILDING
    ]
    found = _match_jobs(filename, building, strict=strict)
    logger.info(
        "book building match owner=%s found=%s count=%d",
        owner,
        str(bool(found)).lower(),
        len(found),
    )
    return bool(found)


def book_name_matches(value: str, name: str) -> bool:
    """Значение из вопроса называет книгу: полное имя, имя без ``.xlsx`` или начало имени по словам.

    Подстрока в середине имени не называет («Plan.xlsx» — не «Solar Plan.xlsx»). Одно правило для
    открытой книги и книг частей вопроса.
    """
    value, name = book_key(value), book_key(name)
    if not value or not name:
        return False
    stem = name.removesuffix(".xlsx")
    return value in (name, stem) or (not value.endswith(".xlsx") and stem.startswith(value + " "))


def _match_jobs(
    filename: str, jobs: list[dict[str, Any]], *, strict: bool = False
) -> list[dict[str, str]]:
    needle = filename.strip().casefold()
    hits: list[dict[str, str]] = []
    for job in jobs:
        if not isinstance(job, dict):
            continue
        name = str(job.get("source_filename") or "").strip()
        folded = name.casefold()
        if not needle or not folded:
            continue
        if strict:
            if book_name_matches(filename, name):
                hits.append({"job_id": str(job.get("job_id") or ""), "source_filename": name})
        elif needle == folded or needle in folded or folded in needle:
            hits.append({"job_id": str(job.get("job_id") or ""), "source_filename": name})
    # Точное имя важнее совпадения по части: «План.xls» целиком лежит внутри «План.xlsx».
    exact = [hit for hit in hits if book_key(hit["source_filename"]) == book_key(filename)]
    return exact or hits


def _periods(axes: list[dict[str, Any]]) -> list[dict[str, Any]]:
    found: list[dict[str, Any]] = []
    for axis in axes:
        if not isinstance(axis, dict):
            continue
        for period in axis.get("periods") or []:
            if not isinstance(period, dict):
                continue
            found.append(
                {
                    "period_key": period.get("period_key") or "",
                    "start_date": period.get("start_date") or "",
                }
            )
    return found


async def _search(
    parser: Any,
    job_id: str,
    query: str,
    sheet: str,
    section: str,
    limit: int,
) -> dict[str, Any]:
    page = await parser.search_rows(job_id, query, limit=limit)
    rows = _public_rows(page.get("rows") if isinstance(page, dict) else None)
    if not rows:
        loaded = await parser.list_rows(job_id)
        rows = _words_in_labels(query, loaded)
    rows = _narrow(rows, sheet, section)[:limit]
    if not rows:
        return {"rows": [], "note": "не нашёл"}
    return {"rows": rows}


def _public_rows(rows: Any) -> list[dict[str, Any]]:
    public: list[dict[str, Any]] = []
    if not isinstance(rows, list):
        return public
    for row in rows:
        if not isinstance(row, dict):
            continue
        compact = compact_row(row)
        compact.pop("concept_id", None)
        public.append(
            {
                "row_key": compact.get("row_key"),
                "label": compact.get("label"),
                "sheet": compact.get("sheet"),
                "section": _section(compact.get("label_path")),
            }
        )
    return public


def _section(path: Any) -> str:
    if not isinstance(path, list) or not path:
        return ""
    return str(path[-1] or "")


def _words_in_labels(query: str, rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    words = [word.casefold() for word in _WORD.findall(query) if len(word) >= 3]
    if not words:
        return []
    found: list[dict[str, Any]] = []
    for row in rows:
        if not isinstance(row, dict):
            continue
        label = str(row.get("label") or "").casefold()
        if any(_bounded(label, word) for word in words):
            found.extend(_public_rows([row]))
    return found


def _bounded(haystack: str, needle: str) -> bool:
    if not needle:
        return False
    start = 0
    while True:
        found = haystack.find(needle, start)
        if found < 0:
            return False
        end = found + len(needle)
        before = found == 0 or not haystack[found - 1].isalnum()
        after = end == len(haystack) or not haystack[end].isalnum()
        if before and after:
            return True
        start = found + 1


def _narrow(rows: list[dict[str, Any]], sheet: str, section: str) -> list[dict[str, Any]]:
    sheet_fold = sheet.strip().casefold()
    section_fold = section.strip().casefold()
    kept: list[dict[str, Any]] = []
    for row in rows:
        if sheet_fold and sheet_fold not in str(row.get("sheet") or "").casefold():
            continue
        if section_fold and section_fold not in str(row.get("section") or "").casefold():
            continue
        kept.append(row)
    return kept


# Фраз периода на один вызов ``read_cells``: время худшего случая — ``Settings.read_phrases_worst``.
READ_PHRASES_LIMIT = 2


async def _read(
    parser: Any,
    job_id: str,
    row_keys: list[str],
    periods: list[str],
    settings: Settings,
    anchor_chooser: AnchorChooser | None = None,
) -> dict[str, Any]:
    # An empty id list must not call the parser: omitting period_id returns every year.
    period_ids: list[str] = []
    unresolved: list[str] = []
    if periods:
        catalog, _etag = await parser.get_axes(job_id)
        axes = list(catalog.get("axes") or [])
        period_ids, unresolved = _period_ids(periods, axes)
        for position, phrase in enumerate(list(unresolved)):
            if position >= READ_PHRASES_LIMIT:
                # Выбор CLM на каждую фразу — время хода: сверх потолка фраза остаётся неразобранной
                # и попадает в ``unresolved_periods`` (модель увидит и скажет).
                logger.warning(
                    "tool period phrase skipped reason=ceiling count=%d limit=%d",
                    len(unresolved), READ_PHRASES_LIMIT,
                )
                break
            keys = await _phrase_keys(phrase, axes, anchor_chooser)
            if keys:
                unresolved.remove(phrase)
                period_ids.extend(keys)
    if not period_ids:
        missed: dict[str, Any] = {"observations": []}
        if unresolved:
            missed["unresolved_periods"] = unresolved
        return missed
    cap = settings.observation_cap
    per_call = max(1, cap // max(len(row_keys), 1))
    observations: list[dict[str, Any]] = []
    truncated = False
    for row_key in row_keys:
        if len(observations) >= cap:
            break
        document = await parser.get_observations(
            job_id,
            row_key=row_key,
            period_ids=period_ids,
            precedent_depth=1,
            limit=per_call,
        )
        if document.get("truncated"):
            truncated = True
        for item in document.get("observations") or []:
            if not isinstance(item, dict):
                continue
            observations.append(_public_observation(item))
            if len(observations) >= cap:
                break
    body: dict[str, Any] = {"observations": observations[:cap]}
    if truncated:
        body["truncated"] = True
    if unresolved:
        body["unresolved_periods"] = unresolved
    return body


async def _phrase_keys(
    phrase: str, axes: list[dict[str, Any]], chooser: AnchorChooser | None
) -> list[str]:
    """Периоды фразы («первый операционный год») по выбору CLM из точек книги; пусто — нет."""
    if chooser is None or not has_period_words(phrase):
        reason = "no_chooser" if chooser is None else "no_words"
        logger.info("tool period phrase skipped reason=%s", reason)
        return []
    anchors = build_anchors(axes)
    choice = await chooser(phrase, anchors)
    if choice.anchor is None:
        logger.info("tool period phrase unresolved status=%s", choice.status)
        return []
    return anchor_keys(choice.anchor, axes)


def _period_ids(periods: list[str], axes: list[dict[str, Any]]) -> tuple[list[str], list[str]]:
    if not periods:
        return [], []
    known = {
        str(period.get("period_key") or "")
        for axis in axes
        if isinstance(axis, dict)
        for period in (axis.get("periods") or [])
        if isinstance(period, dict) and period.get("period_key")
    }
    axis_ids = [str(axis.get("id")) for axis in axes if isinstance(axis, dict) and axis.get("id")]
    chosen: list[str] = []
    missed: list[str] = []
    for text in periods:
        folded = text.casefold()
        exact = next((key for key in known if key.casefold() == folded), "")
        if exact:
            chosen.append(exact)
            continue
        requested = periods_from_question(text, axes)
        resolved, error = resolve_periods(requested, axes, axis_ids)
        if resolved and not error:
            chosen.extend(resolved)
            continue
        # A named token is that period id. An unresolved phrase is not every year.
        if any(char.isspace() for char in text):
            missed.append(text)
            continue
        chosen.append(text)
    return chosen, missed


def _public_observation(item: dict[str, Any]) -> dict[str, Any]:
    period = str(item.get("period_id") or "")
    if period.casefold() == "value":
        item = {**item, "period_id": ""}
    formula = item.get("formula") if isinstance(item.get("formula"), dict) else {}
    cleaned = _without_concept(item)
    if isinstance(cleaned, dict):
        cleaned["formula"] = {
            "text": formula_text_of(item),
            "precedents": direct_precedents(list(formula.get("precedents") or [])),
        }
        cleaned.pop("concept_id", None)
    return cleaned if isinstance(cleaned, dict) else {}


def _without_concept(value: Any) -> Any:
    if isinstance(value, dict):
        return {key: _without_concept(item) for key, item in value.items() if key != "concept_id"}
    if isinstance(value, list):
        return [_without_concept(item) for item in value]
    return value


def _brief(document: dict[str, Any]) -> dict[str, Any]:
    meta = document.get("meta") if isinstance(document.get("meta"), dict) else {}
    sections: list[dict[str, Any]] = []
    current: dict[str, Any] | None = None
    for block in document.get("blocks") or []:
        if not isinstance(block, dict):
            continue
        for row in block.get("rows") or []:
            if not isinstance(row, dict) or row.get("hidden") is True:
                continue
            if row.get("disposition") == "excluded" or row.get("article_role") == "check":
                continue
            if row.get("kind") == "abstract" or row.get("disposition") == "header":
                label = str(row.get("label") or "").strip()
                if label:
                    current = {"heading": label, "rows": []}
                    sections.append(current)
                continue
            rendered = _live_row(row)
            if rendered is None:
                continue
            if current is None:
                current = {"heading": "", "rows": []}
                sections.append(current)
            current["rows"].append(rendered)
    return {"filename": str(meta.get("source_filename") or ""), "sections": sections}


def _live_row(row: dict[str, Any]) -> dict[str, Any] | None:
    disposition = row.get("disposition")
    published = disposition is None and row.get("kind") == "fact"
    if disposition not in _LIVE and not published:
        return None
    label = str(row.get("label") or "").strip()
    if not label or label.casefold() == "none":
        return None
    summary = row.get("numeric_summary") if isinstance(row.get("numeric_summary"), dict) else {}
    hints = row.get("hints") if isinstance(row.get("hints"), dict) else {}
    unit = _unit(row)
    figures = _summary_figures(summary) or _scalar_figures(row) or {}
    return {
        "label": label,
        "first": figures.get("first"),
        "last": figures.get("last"),
        "minimum": figures.get("minimum"),
        "maximum": figures.get("maximum"),
        "n": figures.get("n"),
        "constant": figures.get("constant"),
        "scale": str(hints.get("scale") or ""),
        "unit": unit,
    }


def _summary_figures(summary: dict[str, Any]) -> dict[str, Any] | None:
    if any(summary.get(key) is not None for key in ("first", "last", "minimum", "maximum")):
        return summary
    return None


def _scalar_figures(row: dict[str, Any]) -> dict[str, Any] | None:
    """Point values left of the period ruler. Empty when the row has none."""
    percent = "%" in _unit(row)
    numbers: list[tuple[Decimal, str]] = []
    for cell in row.get("cells") or []:
        if not isinstance(cell, dict) or cell.get("role") != "value":
            continue
        folded = fold_decimal(cell.get("cached_value"))
        shown = display_cached(cell.get("cached_value"), percent=percent)
        if folded is None or shown is None:
            continue
        numbers.append((Decimal(folded), shown))
    if not numbers:
        return None
    return {
        "first": numbers[0][1],
        "last": numbers[-1][1],
        "minimum": min(numbers)[1],
        "maximum": max(numbers)[1],
        "n": len(numbers),
        "constant": len({value for value, _shown in numbers}) <= 1,
    }


def _unit(row: dict[str, Any]) -> str:
    for cell in row.get("cells") or []:
        if isinstance(cell, dict) and cell.get("role") == "unit":
            return str(cell.get("cached_value") or "")
    return ""


def _brief_numbers(brief: dict[str, Any]) -> list[str]:
    values: list[str] = []
    for section in brief.get("sections") or []:
        if not isinstance(section, dict):
            continue
        for row in section.get("rows") or []:
            if not isinstance(row, dict):
                continue
            for key in ("first", "last", "minimum", "maximum", "n"):
                if fold_decimal(row.get(key)) is not None:
                    values.append(str(row.get(key)))
    return values


def _quality(document: dict[str, Any]) -> dict[str, Any]:
    workbook = document.get("workbook") if isinstance(document.get("workbook"), dict) else {}
    excluded: list[str] = []
    checks: list[str] = []
    scales: list[dict[str, str]] = []
    for block in document.get("blocks") or []:
        if not isinstance(block, dict):
            continue
        for row in block.get("rows") or []:
            if not isinstance(row, dict):
                continue
            label = str(row.get("label") or "").strip()
            if not label:
                continue
            if row.get("disposition") == "excluded" and len(excluded) < _QUALITY_CAP:
                excluded.append(label)
            if row.get("article_role") == "check" and len(checks) < _QUALITY_CAP:
                checks.append(label)
            hints = row.get("hints") if isinstance(row.get("hints"), dict) else {}
            scale = str(hints.get("scale") or "")
            if scale and len(scales) < _QUALITY_CAP:
                scales.append({"label": label, "scale": scale})
    warnings = document.get("warnings") if isinstance(document.get("warnings"), list) else []
    return {
        "formula_count": workbook.get("formula_count"),
        "missing_cached_values": workbook.get("missing_cached_values"),
        "warnings": [str(item) for item in warnings[:_QUALITY_CAP]],
        "mapping_stats": document.get("mapping_stats")
        if isinstance(document.get("mapping_stats"), dict)
        else {},
        "excluded": excluded,
        "checks": checks,
        "scales": scales,
    }


def _calculate(expression: str, bindings: Any, evidence: list[dict[str, Any]]) -> dict[str, Any]:
    if not isinstance(bindings, dict):
        return {"ok": False, "reason": "входы не объект"}
    resolved: dict[str, dict[str, Any]] = {}
    for name, spec in bindings.items():
        if not isinstance(spec, dict):
            return {"ok": False, "reason": "вход не ячейка"}
        found = _find_cell(
            evidence,
            str(spec.get("row_key") or ""),
            str(spec.get("period_id") or ""),
        )
        if found is None:
            return {"ok": False, "reason": "нет входной ячейки"}
        resolved[str(name)] = found
    return calculate(expression, resolved)


def _find_cell(
    evidence: list[dict[str, Any]], row_key: str, period_id: str
) -> dict[str, Any] | None:
    for item in evidence:
        if item.get("row_key") != row_key:
            continue
        if str(item.get("period_id") or "") != period_id:
            continue
        return item
    return None
