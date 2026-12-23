"""Доказанные дефекты ячеек книги: считаются один раз на книгу и помечают зависящие строки.

Источник - финпроверки: вписанные числа, номера периодов вместо сумм и знаки (поиски I18),
итог не из всех периодов (I16), разрыв переноса (I03), ставка (I10). Виды не смешиваются: у
каждого свои слова и своё «что должно быть». Пометка идёт по графу формул: строка
помечается, только если дефектная ячейка - она сама или вход её формул.
"""

from __future__ import annotations

import asyncio
import logging
import re
import time
from dataclasses import dataclass
from datetime import date
from decimal import Decimal
from typing import Any

from finance_context_agent.analyst.book import Book, split_cell
from finance_context_agent.finance import audit, period_labels, typed_numbers

logger = logging.getLogger(__name__)

WAIT = 0.7  # с начала расчёта; не успел - этот результат без пометок, следующий с ними
CODES = ("I03", "I10", "I16", "I18")
_BROKEN = "НАРУШЕНО"
_DEPENDENTS = 20_000
_ROUNDS = 3  # дочитываний ячеек, которых не было в первом ответе парсера
# Вид -> (что не так, как назвать верное значение). Порядок - кто главнее на одной ячейке.
_WORDS = {
    "total": ("итог года собран не из всех периодов", "по всем периодам было бы"),
    "rate": ("проценты не соответствуют заявленной ставке", "по ставке было бы"),
    "carry": ("остаток на начало не равен остатку на конец прошлого периода", "должно быть"),
    "labels": ("вместо суммы стоит номер периода", ""),
    "typed": ("число вписано вместо формулы", "по формуле было бы"),
    "sign": ("знак отличается от остальных значений строки", "с обычным знаком было бы"),
}
_ORDER = tuple(_WORDS)


@dataclass(frozen=True)
class Defect:
    cell: str
    kind: str
    stands: Decimal | None
    expected: Decimal | None
    label: str = ""  # подпись строки, когда её нет среди рядов книги


@dataclass(frozen=True)
class Issue:
    id: str
    ref: str
    text: str
    affected: frozenset[str]  # дефектные ячейки и всё, что считается из них
    pairs: tuple[tuple[Decimal | None, Decimal | None], ...] = ()  # (что стоит, что ожидалось)


def _address(cell: str) -> str:
    sheet, name = split_cell(cell)
    return f"{sheet}!{name}"


def _amount(value: Any) -> Decimal | None:
    return None if value is None else Decimal(str(value))


def from_hits(labels: list, typed: list, flips: list) -> list[Defect]:
    """Находки поисков: ячейка, что стоит и что ожидалось."""
    found = [
        Defect(_address(cell), "labels", _amount(hit["values"][period]), None, hit["label"])
        for hit in labels
        for period, cell in hit["cells"].items()
    ]
    # Совпавшее с расчётом число - не дефект: оно ничего не искажает.
    found += [
        Defect(
            _address(h["cell"]), "typed", _amount(h["value"]), _amount(h["expected"]), h["label"]
        )
        for h in typed
        if h["expected"] is None or h["gap"]
    ]
    found += [
        Defect(_address(h["cell"]), "sign", _amount(h["value"]), -_amount(h["value"]), h["label"])
        for h in flips
    ]
    return found


def from_checks(checks: list[dict[str, Any]]) -> list[Defect]:
    """Нарушенные сверки: где расхождение не ноль, какая ячейка неверна."""
    kinds = {"I16": "total", "I10": "rate", "I03": "carry"}
    found = []
    for check in checks:
        kind = kinds.get(check["code"])
        if not kind or check["status"] != _BROKEN:
            continue
        series = check.get("series") or {}
        for key, point in (series.get("gap") or {}).items():
            value, cells = point.get("value"), point.get("cells") or []
            if not cells or value is None or abs(value) < 1e-6:
                continue
            left = (series.get("left") or {}).get(key, {}).get("value")
            right = (series.get("right") or {}).get(key, {}).get("value")
            if kind == "carry":
                if len(cells) != 2 or split_cell(cells[0])[0] != split_cell(cells[1])[0]:
                    continue  # разные листы - спор о выборе строк, а не дефект ячейки
                cell, stands, expected = cells[1], right, left
            else:
                cell, stands, expected = cells[0], left, right
            found.append(Defect(_address(cell), kind, _amount(stands), _amount(expected)))
    return found


async def collect(parser: Any, job_id: str, today: date) -> list[Defect]:
    checks = (
        await audit.check(
            parser=parser, llm=None, job_id=job_id, codes=list(CODES), rows=None, period=None,
            analysis_date=today,
        )  # fmt: skip
    )["checks"]
    # shortcut: поискам нужна книга finance целиком; берём её из кэша проверок (закрытое имя).
    book = await audit._book(parser, job_id, today)

    def search() -> list[Defect]:
        view = book.view()
        labels = period_labels.find(view)
        skip = {(hit["sheet"], hit["row"]) for hit in labels}
        typed = typed_numbers.find(view, skip=skip)
        return from_hits(labels, typed, typed_numbers.sign_flips(view, skip=skip))

    async with book.lock:
        found = await asyncio.to_thread(search)
        for _ in range(_ROUNDS):
            if not book.missing:
                break
            await book.complete(parser, job_id, set(book.missing), audit._accept)
            book.missing.clear()
            found = await asyncio.to_thread(search)
    return [*from_checks(checks), *found]


def _closure(book: Book, cells: list[str]) -> frozenset[str]:
    seen, queue = set(cells), list(cells)
    while queue and len(seen) < _DEPENDENTS:
        for user in book.used_by(queue.pop()):
            if user not in seen:
                seen.add(user)
                queue.append(user)
    if queue:
        logger.warning("analyst defects closure=cut reason=limit")
    return frozenset(seen)


def _plain(value: Decimal) -> str:
    return f"{value.quantize(Decimal('0.01')).normalize():f}"


def issues(book: Book, found: list[Defect]) -> list[Issue]:
    """Одна пометка на строку и вид дефекта; на одной ячейке - один, самый точный вид."""
    cells: dict[str, Defect] = {}
    for defect in sorted(found, key=lambda d: _ORDER.index(d.kind)):
        cells.setdefault(defect.cell, defect)
    groups: dict[tuple[str, str, str], list[Defect]] = {}
    for defect in cells.values():
        sheet, name = split_cell(defect.cell)
        groups.setdefault((sheet, re.sub(r"[A-Z]+", "", name), defect.kind), []).append(defect)
    # Период ячейки вне рядов - по столбцу того же листа.
    columns: dict[tuple[str, str], str] = {}
    for series in book.rows:
        for point in series.points:
            sheet, name = split_cell(point.cell)
            columns.setdefault((sheet, name.rstrip("0123456789")), point.key)
    result = []
    for (sheet, line, kind), items in groups.items():
        ref = book.row_of(items[0].cell) or ""
        label = book.row(ref).label if ref else items[0].label or f"стр. {line}"
        wrong, right = _WORDS[kind]
        parts = []
        for d in items[:3]:
            column = split_cell(d.cell)[1].rstrip("0123456789")
            part = f"{columns.get((sheet, column), d.cell)} ({d.cell}): стоит "
            part += _plain(d.stands) if d.stands is not None else "не число"
            if right and d.expected is not None:
                part += f", {right} {_plain(d.expected)}"
            parts.append(part)
        more = f"; ещё {len(items) - 3}" if len(items) > 3 else ""
        tail = ""
        if kind == "labels":
            tail = ". Верной суммы в книге нет"
        elif any(d.expected is None for d in items):
            tail = ". Что должно быть, код не посчитал"
        text = f"«{label[:60]}», лист {sheet}: {wrong} - {'; '.join(parts)}{more}{tail}."
        affected = _closure(book, [d.cell for d in items])
        pairs = tuple((d.stands, d.expected) for d in items)
        result.append(Issue(f"K{len(result) + 1}", ref, text, affected, pairs))
    return result


async def _compute(parser: Any, job_id: str, today: date, book: Book) -> list[Issue] | None:
    """``None`` - расчёт не удался: это не «ошибок нет», следующий ход считает заново."""
    started = time.monotonic()
    try:
        found = issues(book, await collect(parser, job_id, today))
    except Exception as exc:  # пометки - добавка: без них ответ как раньше
        logger.warning("analyst defects failed reason=%s", type(exc).__name__)
        return None
    logger.info(
        "analyst defects done issues=%d ms=%d", len(found), int((time.monotonic() - started) * 1000)
    )
    return found


def start(
    parser: Any, job_id: str, today: date, book: Book, *, since: float = 0.0
) -> None:
    """Расчёт в фоне первого чтения; результат живёт вместе с книгой в её кэше."""
    held = book.defects
    if held and (held[0].done() or held[0].get_loop() is asyncio.get_running_loop()):
        failed = held[0].done() and not held[0].cancelled() and held[0].result() is None
        if not held[0].cancelled() and not (failed and held[1] < since):
            return
    book.defects = (asyncio.create_task(_compute(parser, job_id, today, book)), time.monotonic())


async def known(book: Book) -> list[Issue]:
    if not book.defects:
        return []
    task, started = book.defects
    if not task.done():
        await asyncio.wait({task}, timeout=max(0.0, started + WAIT - time.monotonic()))
    if not task.done() or task.cancelled():
        logger.info("analyst defects skipped reason=not_ready")
        return []
    if (found := task.result()) is None:
        logger.info("analyst defects skipped reason=failed")
    return found or []


def mark(payload: dict[str, Any], book: Book, found: list[Issue]) -> dict[str, Any]:
    """Пометить ряды результата, чьи показанные периоды стоят на дефектной ячейке."""
    used: dict[str, Issue] = {}

    def keys_of(node: dict[str, Any]) -> set[str]:
        keys = set()
        for name in ("points", "values", "first", "last"):
            value = node.get(name)
            if not isinstance(value, list) or name in ("first", "last"):
                continue
            keys.update(str(x[0]) for x in value if isinstance(x, list) and x)
        if isinstance(node.get("period"), str):
            keys.add(node["period"])
        return keys

    def walk(node: Any, keys: set[str]) -> None:
        if isinstance(node, list):
            for item in node:
                walk(item, keys)
        if not isinstance(node, dict):
            return
        keys = keys_of(node) or keys
        ref = node.get("ref")
        if isinstance(ref, str) and re.fullmatch(r"r\d+", ref) and int(ref[1:]) < len(book.rows):
            points = book.row(ref).points
            hits = [
                issue
                for issue in found
                if any(p.cell in issue.affected and (not keys or p.key in keys) for p in points)
            ]
            if hits:
                node["known_issues"] = [issue.id for issue in hits[:3]]
                used.update({issue.id: issue for issue in hits[:3]})
        for value in list(node.values()):
            walk(value, keys)

    walk(payload, set())
    if used:
        payload["known_issues"] = [
            {"id": issue.id, "row": issue.ref, "text": issue.text[:300]}
            for issue in list(used.values())[:4]
        ]
    return payload
