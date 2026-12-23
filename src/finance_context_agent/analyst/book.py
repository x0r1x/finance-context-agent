"""Книга для инструментов аналитика: строки-ряды и граф формул из двух документов парсера.

Источник - ``context.json`` (строки, оси, значения кэша) и ``graph.json`` (формулы и ссылки).
Сырой JSON после сборки не держим. Кэш: (job_id, etag), не больше ``CACHE_BOOKS`` книг на
клиента парсера, один разбор на книгу. Права на job_id проверяет вызывающий до вызова.
"""

from __future__ import annotations

import asyncio
import logging
import re
import time
import weakref
from collections import OrderedDict
from dataclasses import dataclass, field, replace
from decimal import Decimal, InvalidOperation
from typing import Any

import httpx

from finance_context_agent.analyst.series import Point, Series, ToolError
from finance_context_agent.clients.parser import ParserError
from finance_context_agent.finance.book import series_length, span

logger = logging.getLogger(__name__)

CACHE_BOOKS = 4
_REF = re.compile(r"r([0-9]{1,6})")
_CORNER = re.compile(r"\$?([A-Z]{0,3})\$?([0-9]*)")
_DYNAMIC = re.compile(r"\b(?:OFFSET|INDIRECT)\(", re.IGNORECASE)
_LIMIT_COL, _LIMIT_ROW = 16384, 1048576
_STATUS = {"zero_explicit": "zero", "cached": "cached"}
_GRAINS = {1: "month", 3: "quarter", 6: "half", 12: "year"}
# Ячейки строки вне периодов, которые отдаём как данные. unit - единица, index - номер строки.
_SINGLE_ROLES = ("value", "note", "unknown")
SCALAR = "*"  # ключ единственной точки у числа без оси
# Числа колонки итога, которых нет в context.json: потолок числа, параллельность и секунды.
_TOTALS_LIMIT, _TOTALS_PARALLEL, _TOTALS_SECONDS = 40, 2, 10.0


def col_name(col: int) -> str:
    name = ""
    while col:
        col, rest = divmod(col - 1, 26)
        name = chr(65 + rest) + name
    return name


def col_number(name: str) -> int:
    number = 0
    for char in name:
        number = number * 26 + ord(char) - 64
    return number


def split_cell(text: str, sheet: str = "") -> tuple[str, str]:
    """«'Лист 1'!$F$5» -> («Лист 1», «F5»). Без листа берётся ``sheet``."""
    head, mark, tail = text.rpartition("!")
    if not mark:
        head = sheet
    elif len(head) > 1 and head[0] == head[-1] == "'":
        head = head[1:-1].replace("''", "'")
    return head, tail.replace("$", "")


def parse_rect(ref: str, sheet: str = "") -> tuple[str, int, int, int, int] | None:
    """Ссылка на ячейку, диапазон, целый столбец или строку. Внешняя книга и имя - ``None``."""
    sheet, address = split_cell(ref, sheet)
    if "[" in sheet:
        return None
    first, mark, last = address.partition(":")
    corners = [_CORNER.fullmatch(part) for part in (first, last if mark else first)]
    if not all(corner and any(corner.groups()) for corner in corners):
        return None
    cols = [col_number(c[1]) if c[1] else None for c in corners]
    rows = [int(c[2]) if c[2] else None for c in corners]
    if not mark and (cols[0] is None or rows[0] is None):
        return None
    c1, c2 = cols[0] or 1, cols[1] or _LIMIT_COL
    r1, r2 = rows[0] or 1, rows[1] or _LIMIT_ROW
    return sheet, min(c1, c2), min(r1, r2), max(c1, c2), max(r1, r2)


@dataclass(frozen=True)
class RowMeta:
    row_key: str
    row: int
    row_kind: str  # fact | abstract | helper | flag
    hidden: bool
    check_row: bool
    # По точкам ряда: cached | zero | empty | formula_blank | error | text | not_applicable.
    statuses: tuple[str, ...]
    # Значения строки не прочитаны (не совпала ось периодов): это не пусто.
    unread: bool = False


@dataclass
class Book:
    rows: list[Series] = field(default_factory=list)
    meta: dict[str, RowMeta] = field(default_factory=dict)
    sheets: list[str] = field(default_factory=list)
    # Есть формулы с OFFSET/INDIRECT: ссылки графа по ним неполны, «что зависит» - тоже.
    dynamic: bool = False
    # Ряд - периоды одной длины. Кварталы и годы одной строки - разные ряды: ref -> остальные,
    # apart - не основные, finer - те, у кого есть ряд с периодом длиннее.
    siblings: dict[str, tuple[str, ...]] = field(default_factory=dict)
    apart: set[str] = field(default_factory=set)
    finer: set[str] = field(default_factory=set)
    words: Any = field(default=None, repr=False)  # индекс слов для поиска, строит tools
    defects: Any = field(default=None, repr=False)  # (задача, начало): известные ошибки ячеек
    # Листы книги, у которых в контексте нет ни одной строки: что на них - неизвестно.
    unread_sheets: list[str] = field(default_factory=list)
    # Ячейки строк без других значений: дочитываются один раз при открытии книги.
    pending: list[str] = field(default_factory=list)
    _values: dict[str, Decimal | None] = field(default_factory=dict)
    _cell_row: dict[str, str] = field(default_factory=dict)
    _formulas: dict[str, str] = field(default_factory=dict)
    _refs: dict[str, tuple[str, ...]] = field(default_factory=dict)
    _used: dict[str, list[str]] = field(default_factory=dict)
    _ranges: dict[str, dict[tuple[int, int, int, int], list[str]]] = field(default_factory=dict)

    def row(self, ref: str) -> Series:
        match = _REF.fullmatch(ref) if isinstance(ref, str) else None
        if not match or int(match[1]) >= len(self.rows):
            raise ToolError(
                "unknown_ref",
                f"Строки с таким ref нет: в книге r0..r{len(self.rows) - 1}. "
                "Найдите строку через find_rows.",
            )
        return self.rows[int(match[1])]

    def single(self, cell: str) -> Point | None:
        """Значение вне периодов по адресу."""
        ref = self._cell_row.get(cell)
        found = self.row(ref).singles if ref else ()
        return next((s for s in found if s.cell == cell), None)

    def value(self, cell: str) -> Decimal | None:
        return self._values.get(cell)

    def knows(self, cell: str) -> bool:
        """Значение ячейки прочитано из строк книги (в том числе пустое)."""
        return cell in self._values

    def row_of(self, cell: str) -> str | None:
        return self._cell_row.get(cell)

    def formula(self, cell: str) -> str | None:
        return self._formulas.get(cell)

    def refs(self, cell: str) -> tuple[str, ...]:
        return self._refs.get(cell, ())

    def used_by(self, cell: str) -> list[str]:
        found = list(self._used.get(cell, ()))
        rect = parse_rect(cell)
        if rect:
            sheet, col, row = rect[0], rect[1], rect[2]
            for (c1, r1, c2, r2), users in self._ranges.get(sheet, {}).items():
                if c1 <= col <= c2 and r1 <= row <= r2:
                    found.extend(users)
        return list(dict.fromkeys(found))


def _number(text: Any) -> Decimal | None:
    try:
        value = Decimal(str(text).strip())
    except InvalidOperation:
        return None
    return value if value.is_finite() else None


def _point_value(raw: Any, status: str, formula: str | None) -> tuple[Decimal | None, str]:
    if status == "not_applicable":
        return None, "not_applicable"
    if raw is None or str(raw) == "":
        return None, "formula_blank" if formula else "empty"
    value = _number(raw)
    if value is None:
        return None, "error" if str(raw).startswith("#") else "text"
    return value, _STATUS.get(status, "zero" if value == 0 else "cached")


def constant(series: Series, single: Point) -> Series:
    """Одно значение вне периодов как число для расчёта."""
    point = replace(single, key=SCALAR, text=single.key)
    return replace(series, points=(point,), singles=(), grain=None)


def _singles(book: Book, row: dict[str, Any], sheet: str, taken: set[str]) -> tuple[Point, ...]:
    found = []
    for cell in row.get("cells") or []:
        address = f"{sheet}!{cell['addr']}"
        if cell.get("role") not in _SINGLE_ROLES or address in taken:
            continue
        formula = book._formulas.get(address)
        raw = cell.get("cached_value")
        value, _ = _point_value(raw, "", formula)
        header = str(cell.get("header") or "").strip() or str(cell["addr"]).rstrip("0123456789")
        text = "" if raw is None else str(raw)
        found.append(Point(header, text, value, address, formula, cell["role"]))
    return tuple(found)


def _totals(
    book: Book, row: dict[str, Any], sheet: str, label_col: int, cells: list[str], taken: set[str]
) -> tuple[Point, ...]:
    """Формулы строки вне периодов и вне ``cells`` контекста: значение есть, но парсер его
    не отдал. Левее колонки подписи - формулы самих названий, это не значения."""
    taken = taken | {f"{sheet}!{c['addr']}" for c in row.get("cells") or []}
    found = []
    for cell in cells:
        name, address = split_cell(cell)
        column = address.rstrip("0123456789")
        if (
            name == sheet
            and cell not in taken
            and address[len(column) :] == str(row["row"])
            and col_number(column) > label_col
        ):
            found.append(Point(column, "", None, cell, book._formulas[cell], "unread"))
    return tuple(found)


def _headers(periods: list[dict[str, Any]]) -> list[tuple[str, str]]:
    """Ключи строки без оси - заголовки колонок; повтор различаем буквой колонки."""
    found, seen = [], set()
    for period in periods:
        text = str(period.get("text") or "").strip()
        key = text or str(period.get("period_key") or period.get("col"))
        if key in seen:
            key = f"{key} ({col_name(int(period.get('col') or 0))})"
        seen.add(key)
        found.append((key, text or key))
    return found


def _by_length(points: list[Point]) -> list[tuple[int | None, list[int]]]:
    """Номера точек по длине периода, основной ряд первым. Без распознанной длины - в нём же."""
    spans = [span(p.key) for p in points]
    main = series_length(spans)
    groups: dict[int | None, list[int]] = {main: []}
    for i, found in enumerate(spans):
        groups.setdefault(found[1] if found else main, []).append(i)
    return list(groups.items())


def _split(book: Book, later: list[tuple[int, list]]) -> None:
    """Периоды другой длины - отдельными рядами в конце книги: ref основных не меняются."""
    for index, groups in later:
        series, meta = book.rows[index], book.meta[f"r{index}"]
        family = [(series.ref, groups[0][0])]
        for length, picked in groups[1:]:
            points = tuple(series.points[i] for i in picked)
            if not any(p.value is not None or p.formula for p in points):
                continue
            ref = f"r{len(book.rows)}"
            apart = replace(series, ref=ref, grain=_GRAINS.get(length), points=points, singles=())
            book.rows.append(apart)
            book.meta[ref] = replace(meta, statuses=tuple(meta.statuses[i] for i in picked))
            for point in points:
                if point.cell in book._cell_row:
                    book._cell_row[point.cell] = ref
            book.apart.add(ref)
            family.append((ref, length))
        main = groups[0][1]
        book.rows[index] = replace(
            series,
            grain=_GRAINS.get(groups[0][0], series.grain),
            points=tuple(series.points[i] for i in main),
        )
        book.meta[series.ref] = replace(meta, statuses=tuple(meta.statuses[i] for i in main))
        for ref, length in family:
            book.siblings[ref] = tuple(other for other, _ in family if other != ref)
            if any(longer > length for _, longer in family):
                book.finer.add(ref)


def _build(context: dict[str, Any], graph: dict[str, Any]) -> Book:
    book = Book()
    formula_rows: dict[str, list[str]] = {}
    for link in graph["links"]:
        cell = link["cell"]
        sheet, _ = split_cell(cell)
        if link.get("formula"):
            book._formulas[cell] = "=" + str(link["formula"]).lstrip("=")
            book.dynamic = book.dynamic or bool(_DYNAMIC.search(book._formulas[cell]))
            if link.get("row_key"):
                formula_rows.setdefault(str(link["row_key"]), []).append(cell)
        refs = tuple(link.get("refs") or ())
        book._refs[cell] = refs
        for ref in refs:
            rect = parse_rect(ref, sheet)
            if rect is None:
                continue
            name, c1, r1, c2, r2 = rect
            if c1 == c2 and r1 == r2:
                book._used.setdefault(f"{name}!{col_name(c1)}{r1}", []).append(cell)
            else:
                book._ranges.setdefault(name, {}).setdefault((c1, r1, c2, r2), []).append(cell)

    axes = {axis["id"]: axis for axis in context["axes"]}
    lost = uneven = 0
    later: list[tuple[int, list]] = []
    role_cells: dict[str, Decimal | None] = {}
    alone: list[tuple[str, tuple[Point, ...]]] = []
    for block in context["blocks"]:
        for row in block["rows"]:
            sheet = row.get("sheet") or block["sheet"]
            line = int(row["row"])
            for cell in row.get("cells") or []:
                role_cells[f"{sheet}!{cell['addr']}"] = _number(cell.get("cached_value"))
            series = (row.get("series") or [{}])[0]
            axis_id = series.get("axis_id")
            axis = axes.get(axis_id)
            if axis is not None:
                periods = axis["periods"]
                keys = [
                    (str(p.get("period_key") or p.get("text")), str(p.get("text") or ""))
                    for p in periods
                ]
            else:
                periods = block.get("periods") or [] if block.get("block_id") == axis_id else []
                keys = _headers(periods)
            values = series.get("values") or []
            statuses = series.get("value_statuses") or []
            unread = bool(axis_id) and len(values) != len(periods)
            if unread:
                lost += not periods
                uneven += bool(periods)
            ref = f"r{len(book.rows)}"
            points, kept = [], []
            for i, (period, (key, text)) in enumerate(zip(periods, keys, strict=True)):
                status = statuses[i] if i < len(statuses) else "empty"
                if axis is None and status == "not_applicable":
                    continue
                if not period.get("col"):
                    continue
                if row.get("value_col") and period.get("row"):
                    address = f"{col_name(int(row['value_col']))}{int(period['row'])}"
                else:
                    address = f"{col_name(int(period['col']))}{line}"
                cell = f"{sheet}!{address}"
                formula = book._formulas.get(cell)
                raw = values[i] if i < len(values) else None
                value, status = _point_value(raw, status, formula)
                missing = unread and i >= len(values)
                if missing:
                    status = "unread"
                points.append(Point(key, text or key, value, cell, formula))
                kept.append(status)
            blank = ("empty", "formula_blank", "not_applicable")
            taken = {p.cell for p, s in zip(points, kept, strict=True) if s not in blank}
            singles = _singles(book, row, sheet, taken)
            singles += _totals(
                book,
                row,
                sheet,
                int(block.get("label_col") or 0),
                formula_rows.get(str(row.get("row_key") or ""), []),
                {p.cell for p in points},
            )
            # Только значения вне периодов: пустые точки оси - не пропуски и не нули.
            if (
                any(s.role == "unread" or (s.role == "value" and s.text) for s in singles)
                and not unread
                and all(
                    s in ("empty", "not_applicable")
                    for p, s in zip(points, kept, strict=True)
                    if p.cell not in {single.cell for single in singles}
                )
            ):
                points, kept = [], []
            if not points and not row.get("hidden"):
                book.pending += [s.cell for s in singles if s.role == "unread"]
            for point, status in zip(points, kept, strict=True):
                if status not in ("not_applicable", "unread"):
                    book._values[point.cell] = point.value
                    book._cell_row.setdefault(point.cell, ref)
            if singles:
                alone.append((ref, singles))
            groups = _by_length(points)
            if len(groups) > 1:
                later.append((len(book.rows), groups))
            hints = row.get("hints") or {}
            label = str(row.get("label") or "").strip()
            path = [str(p).strip() for p in row.get("label_path") or []]
            if parent := str(row.get("parent_label") or "").strip():
                path += [] if parent in path else [parent]
            factor = row.get("scale_factor")
            unit_text = next(
                (
                    str(c.get("cached_value") or "").strip()[:40]
                    for c in row.get("cells") or []
                    if c.get("role") == "unit"
                ),
                "",
            )
            book.rows.append(
                Series(
                    ref=ref,
                    label=label,
                    sheet=sheet,
                    path=tuple(p for p in path if p and p != label),
                    grain=axis.get("grain") if axis else None,
                    kind=row.get("unit") or hints.get("unit"),
                    currency=hints.get("currency"),
                    scale=Decimal(str(factor)) if factor is not None else None,
                    unit_per=hints.get("unit_per"),
                    points=tuple(points),
                    singles=singles,
                    unit_text=unit_text,
                )
            )
            book.meta[ref] = RowMeta(
                row_key=str(row.get("row_key") or ""),
                row=line,
                row_kind=str(row.get("kind") or "fact"),
                hidden=bool(row.get("hidden")),
                check_row=bool(row.get("check_row")),
                statuses=tuple(kept),
                unread=unread,
            )
    _split(book, later)
    # После точек всех рядов: ячейка, которая у другой строки период, остаётся за ней.
    for ref, singles in alone:
        for single in singles:
            # Непрочитанная ячейка «неизвестна»: trace и read_rows дочитают её по адресу.
            if single.role != "unread":
                book._values[single.cell] = single.value
            book._cell_row.setdefault(single.cell, ref)
    for cell, value in role_cells.items():
        book._values.setdefault(cell, value)
    book.sheets = list(dict.fromkeys(series.sheet for series in book.rows))
    declared = (context.get("workbook") or {}).get("sheets") or []
    book.unread_sheets = [str(s) for s in declared if s not in book.sheets]
    logger.info(
        "analyst book single_values=%d rows_with_single=%d sheets_without_rows=%d",
        sum(len(found) for _, found in alone),
        len(alone),
        len(book.unread_sheets),
    )
    if lost or uneven:
        logger.warning(
            "analyst book degraded=axis rows_without_periods=%d rows_uneven=%d", lost, uneven
        )
    return book


async def read_cells(
    parser: Any, job_id: str, cells: list[str], limit: int, parallel: int, seconds: float
) -> dict[str, tuple[Decimal | None, str | None, str]]:
    """Значения ячеек по адресу через trace парсера: (значение, формула, текст). Чего парсер
    не отдал (сбой, потолок числа или времени), того в ответе нет."""
    if len(cells) > limit:
        logger.info("analyst outside skipped reason=limit cells=%d", len(cells) - limit)
    gate = asyncio.Semaphore(parallel)
    found: dict[str, tuple[Decimal | None, str | None, str]] = {}

    async def read(cell: str) -> None:
        async with gate:
            if cell in found:  # уже пришла соседом другой ячейки
                return
            try:
                body = await parser.trace(
                    job_id, cell, direction="precedents", depth=1, keep=False
                )
                for node in body["nodes"]:
                    raw = node.get("cached_value")
                    if node.get("node_type") in (None, "unknown", "unresolved") or raw is None:
                        continue
                    formula = node.get("formula")
                    found[f"{node.get('sheet')}!{node.get('addr')}"] = (
                        _number(raw),
                        "=" + str(formula).lstrip("=") if formula else None,
                        str(raw)[:80],
                    )
            except Exception as exc:  # одна ячейка не роняет ни книгу, ни трассу
                logger.warning(
                    "analyst outside outcome=failed reason=%s status=%s",
                    type(exc).__name__,
                    getattr(exc, "status", "-"),
                )

    try:
        async with asyncio.timeout(seconds):
            await asyncio.gather(*(read(cell) for cell in cells[:limit]))
    except TimeoutError:
        logger.warning("analyst outside outcome=failed reason=timeout")
    return found


def resolved(point: Point, got: tuple[Decimal | None, str | None, str] | None) -> Point:
    """Непрочитанное значение с тем, что отдал парсер."""
    if got is None or point.role != "unread":
        return point
    value, _, text = got
    role = "value" if value is not None or text.startswith("#") else "note"
    return replace(point, value=value, text=text, role=role)


async def _read_totals(parser: Any, job_id: str, book: Book) -> None:
    started = time.monotonic()
    got = await read_cells(
        parser, job_id, book.pending, _TOTALS_LIMIT, _TOTALS_PARALLEL, _TOTALS_SECONDS
    )
    read = 0
    for cell in book.pending:
        if cell not in got:
            continue
        index = int(book._cell_row[cell][1:])
        series = book.rows[index]
        singles = tuple(resolved(s, got[cell]) if s.cell == cell else s for s in series.singles)
        book.rows[index] = replace(series, singles=singles)
        book._values[cell] = got[cell][0]
        read += 1
    logger.log(
        logging.INFO if read == len(book.pending) else logging.WARNING,
        "analyst book totals read=%d unread=%d ms=%d",
        read,
        len(book.pending) - read,
        int((time.monotonic() - started) * 1000),
    )


_FAILURES = {
    404: ("book_not_found", "Парсер не нашёл эту книгу. Проверьте список книг."),
    409: ("book_not_ready", "Книга ещё собирается в парсере. Повторите позже."),
    504: ("parser_timeout", "Парсер не ответил вовремя. Повторите запрос."),
}


def _failure(exc: Exception) -> ToolError:
    if isinstance(exc, ParserError):
        code, message = _FAILURES.get(
            exc.status, ("parser_error", "Парсер вернул ошибку. Книга не прочитана.")
        )
    elif isinstance(exc, httpx.TimeoutException):
        code, message = _FAILURES[504]
    elif isinstance(exc, httpx.HTTPError):
        code, message = "parser_unavailable", "Нет связи с парсером. Повторите позже."
    else:
        code, message = "bad_book", "Ответ парсера не разобран. Книга не прочитана."
    logger.warning("analyst book load=failed reason=%s error=%s", code, type(exc).__name__)
    return ToolError(code, message)


@dataclass
class _Cache:
    books: OrderedDict[tuple[str, str], Book] = field(default_factory=OrderedDict)
    loading: dict[tuple[str, str], asyncio.Task[Book]] = field(default_factory=dict)


_CACHES: weakref.WeakKeyDictionary[Any, _Cache] = weakref.WeakKeyDictionary()


async def _fetch(parser: Any, job_id: str, key: tuple[str, str], cache: _Cache) -> Book:
    started = time.monotonic()
    try:
        context, graph = await asyncio.gather(parser.get_context(job_id), parser.get_graph(job_id))
        book = await asyncio.to_thread(_build, context, graph)
        if book.pending:
            await _read_totals(parser, job_id, book)
    except Exception as exc:  # наружу только ToolError, причина в логе
        raise _failure(exc) from exc
    finally:
        cache.loading.pop(key, None)
    cache.books[key] = book
    while len(cache.books) > CACHE_BOOKS:
        cache.books.popitem(last=False)
        logger.info("analyst book cache=evict reason=limit")
    logger.info(
        "analyst book load=ok ms=%d rows=%d",
        int((time.monotonic() - started) * 1000),
        len(book.rows),
    )
    return book


def _retrieve(task: asyncio.Task[Book]) -> None:
    # Все ждущие могли быть отменены: забираем исключение, причина уже в логе.
    if not task.cancelled():
        task.exception()


async def load_book(parser: Any, job_id: str) -> Book:
    try:
        etag = await parser.head_catalog_etag(job_id)
    except Exception as exc:
        raise _failure(exc) from exc
    cache = _CACHES.setdefault(parser, _Cache())
    key = (job_id, etag)
    if key in cache.books:
        cache.books.move_to_end(key)
        logger.info("analyst book cache=hit")
        return cache.books[key]
    task = cache.loading.get(key)
    if task is None or task.get_loop() is not asyncio.get_running_loop():
        logger.info("analyst book cache=miss")
        task = asyncio.create_task(_fetch(parser, job_id, key, cache))
        task.add_done_callback(_retrieve)
        cache.loading[key] = task
    else:
        logger.info("analyst book cache=wait reason=loading")
    # shield: отмена одного хода не отменяет разбор, которого ждёт другой человек.
    return await asyncio.shield(task)
