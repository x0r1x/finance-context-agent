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
from functools import cache
from typing import Any

from finance_context_agent.analyst import formula as formulas
from finance_context_agent.analyst.book import Book, col_name, col_number, parse_rect, split_cell
from finance_context_agent.analyst.series import Series
from finance_context_agent.finance import audit, controls, period_labels, typed_numbers
from finance_context_agent.finance.book import span

logger = logging.getLogger(__name__)

WAIT = 0.7  # с начала расчёта; не успел - этот результат без пометок, следующий с ними
CODES = ("I03", "I10", "I15", "I16", "I18")
_BROKEN = "НАРУШЕНО"
OTHERWISE = "ПОСЧИТАН ИНАЧЕ"
_DEPENDENTS = 20_000
_ROUNDS = 3  # дочитываний ячеек, которых не было в первом ответе парсера
# Вид -> (что не так, как назвать верное значение). Порядок - кто главнее на одной ячейке.
_WORDS = {
    "total": ("итог года собран не из всех периодов", "по всем периодам было бы"),
    "omitted": ("похоже на пропуск: соседняя строка не входит в итог и никуда дальше не идёт", ""),
    "rate": ("проценты не соответствуют заявленной ставке", "по ставке было бы"),
    "carry": ("остаток на начало не равен остатку на конец прошлого периода", "должно быть"),
    "labels": ("вместо суммы стоит номер периода", ""),
    "typed": ("число вписано вместо формулы", "по формуле было бы"),
    # Это может быть решением автора (ставка другой фазы): называем, но ошибкой не объявляем.
    "pasted": ("вписано число вместо ссылки на вводную", "по ней было бы"),
    "frozen": ("с этого периода формула берёт одну и ту же ячейку, раньше ссылка сдвигалась", ""),
    "sign": ("знак отличается от остальных значений строки", "с обычным знаком было бы"),
    "ratio": (
        "показатель не сходится с расчётом по строкам того же листа",
        "по этим строкам было бы",
    ),
    "method": (
        "книга считает этот показатель по своей формуле, она отличается от CFADS / обслуживание "
        "долга; другое ли это определение или промах - по книге не решено",
        "по простому определению было бы",
    ),
}
_ORDER = tuple(_WORDS)


@dataclass(frozen=True)
class Defect:
    cell: str
    kind: str
    stands: Decimal | None
    expected: Decimal | None
    label: str = ""  # подпись строки, когда её нет среди рядов книги
    what: str = ""  # чем именно дефект: пропущенная строка, закреплённая ссылка


@dataclass(frozen=True)
class Issue:
    id: str
    ref: str
    text: str
    affected: frozenset[str]  # дефектные ячейки и всё, что считается из них
    pairs: tuple[tuple[Decimal | None, Decimal | None], ...] = ()  # (что стоит, что ожидалось)
    cells: tuple[str, ...] = ()  # сами дефектные ячейки, в порядке ``pairs``
    error: bool = True  # ``False`` - другой способ расчёта, а не ошибка книги


def _address(cell: str) -> str:
    sheet, name = split_cell(cell)
    return f"{sheet}!{name}"


def _amount(value: Any) -> Decimal | None:
    return None if value is None else Decimal(str(value))


# Весь итог - сумма отрезка своего столбца.
_COLUMN_SUM = re.compile(r"=SUM\(\$?([A-Z]+)\$?(\d+):\$?\1\$?(\d+)\)", re.IGNORECASE)
_FIXED = re.compile(r"\$[A-Z]+\$\d+$")
# shortcut: справочная строка («в т.ч.») узнаётся по подписи; нужен признак от парсера.
_REFERENCE_ROW = re.compile(r"(?i)\bв\s*т\.\s*ч|в том числе|\bиз них\b|справоч|\bof which\b")


def _single_refs(formula: str, cell: str) -> list[tuple[str, int, int, str]]:
    """Ссылки формулы на одну ячейку по порядку: лист, столбец, строка, как написана."""
    sheet, _ = split_cell(cell)
    found = []
    for term in formulas.parse(formula)[0]:
        rect = parse_rect(term.ref, sheet)
        if rect and (rect[1], rect[2]) == (rect[3], rect[4]):
            found.append((rect[0], rect[1], rect[2], term.ref))
    return found


def _frozen(series: Series) -> list[Defect]:
    """Ссылка сдвигалась по периодам, а с какого-то стала закреплённой на одной ячейке."""
    points = [p for p in series.points if p.formula and p.cell]
    # Разбор формул дорог: берём только ряды, где знаков «$» с какого-то периода стало больше.
    marks = [p.formula.count("$") for p in points]
    if not any(b > a for a, b in zip(marks[1:], marks[2:], strict=False)):
        return []

    @cache
    def refs(k: int) -> list[tuple[str, int, int, str]]:
        return _single_refs(points[k].formula, points[k].cell)

    cols = [parse_rect(p.cell)[1] for p in points]
    found: dict[str, Defect] = {}
    for i in range(2, len(points) - 1):
        if marks[i] <= marks[i - 1]:
            continue
        if not len(refs(i - 2)) == len(refs(i - 1)) == len(refs(i)) == len(refs(i + 1)):
            continue
        # Прогноз от последнего факта («=$E$2*1.05») меняет не только ссылку: это не дефект.
        kept = formulas.skeleton(points[i - 1].formula)
        if formulas.skeleton(points[i].formula) != kept:
            continue
        for j, (sheet, col, line, text) in enumerate(refs(i)):
            a, b, after = refs(i - 2)[j], refs(i - 1)[j], refs(i + 1)[j]
            shifted = (
                (a[0], a[2]) == (b[0], b[2]) == (sheet, line)
                and a[1] - cols[i - 2] == b[1] - cols[i - 1]
                and not any(x[3].rpartition("!")[2].startswith("$") for x in (a, b))
            )
            if not shifted or not text.rpartition("!")[2].startswith("$"):
                continue
            if after[:3] != (sheet, col, line):
                continue
            offset = b[1] - cols[i - 1]
            for k in range(i, len(points)):
                if len(refs(k)) <= j or refs(k)[j][:3] != (sheet, col, line):
                    break
                if formulas.skeleton(points[k].formula) != kept:
                    break
                if col != cols[k] + offset:  # где сдвиг дал бы ту же ячейку, ошибки нет
                    found.setdefault(
                        points[k].cell,
                        Defect(
                            points[k].cell, "frozen", points[k].value, None,
                            what=f"{sheet}!{col_name(col)}{line}",
                        ),
                    )  # fmt: skip
    return list(found.values())


def _pasted(book: Book, series: Series) -> list[Defect]:
    """Ряд ссылался на одну и ту же вводную, а с середины в нём стоят другие числа."""
    found: list[Defect] = []
    run, source = 0, None
    # Без чисел после формул с «$» искать нечего.
    if not any(p.value and not p.formula for p in series.points) or not any(
        p.formula and "$" in p.formula for p in series.points
    ):
        return found
    for point in series.points:
        if point.formula:
            refs = _single_refs(point.formula, point.cell)
            plain = (
                len(refs) == 1
                and _FIXED.search(refs[0][3])
                and point.formula.replace(" ", "") == "=" + refs[0][3].replace(" ", "")
            )
            cell = f"{refs[0][0]}!{col_name(refs[0][1])}{refs[0][2]}" if plain else None
            run = run + 1 if cell and cell == source else int(bool(cell))
            source = cell
        elif run >= 2 and point.value:
            expected = book.value(source)
            if expected is not None and expected != point.value:
                found.append(Defect(point.cell, "pasted", point.value, expected))
    return found


def _omitted(book: Book) -> list[Defect]:
    """``=SUM(отрезок столбца)`` не берёт строку того же блока и той же единицы между
    отрезком и итогом, которую не читает ни одна другая формула книги. Строка над отрезком
    (выручка, остаток на начало) - не слагаемое."""
    hits: dict[tuple[str, int], list[tuple[str, Decimal, str]]] = {}
    for cell, text in book._formulas.items():
        match = _COLUMN_SUM.fullmatch(text.replace(" ", ""))
        sheet, name = split_cell(cell)
        column = name.rstrip("0123456789")
        ref = book.row_of(cell)
        if not match or ref is None or match[1].upper() != column:
            continue
        line, first, last = int(name[len(column) :]), int(match[2]), int(match[3])
        total, stands = book.row(ref), book.value(cell)
        if stands is None or not first < last < line:
            continue
        inside = {f"{sheet}!{column}{n}" for n in (*range(first, last + 1), line)}
        missed: list[str] = []
        for other in range(last + 1, line):
            address = f"{sheet}!{column}{other}"
            item = book.row_of(address)
            value = book.value(address)
            if item is None or not value:
                continue
            series = book.row(item)
            same = (series.kind, series.scale, series.path, series.unit_text) == (
                total.kind, total.scale, total.path, total.unit_text,
            )  # fmt: skip
            own = book.formula(address) or ""
            linked = (
                _COLUMN_SUM.fullmatch(own.replace(" ", ""))
                or any(f"{r[0]}!{col_name(r[1])}{r[2]}" in inside for r in
                       _single_refs(own, address))
                # Забытую статью не читает никто, кроме итога по её же строке.
                or any(
                    (rect := parse_rect(user)) and (rect[0], rect[2]) != (sheet, other)
                    for point in series.points
                    if point.cell
                    for user in book.used_by(point.cell)
                )
                or _REFERENCE_ROW.search(series.label)
            )  # fmt: skip
            if same and not linked and not book.meta[item].hidden:
                missed.append(f"«{series.label[:60]}» (строка {other})")
        if missed:
            hits.setdefault((sheet, line), []).append((cell, stands, ", ".join(missed[:3])))
    # Один столбец - случайность соседства; дефект итога виден в ряду.
    return [
        Defect(cell, "omitted", stands, None, what=what)
        for items in hits.values() if len(items) > 1
        for cell, stands, what in sorted(items, key=lambda x: parse_rect(x[0])[1])
    ]  # fmt: skip


def from_formulas(book: Book) -> list[Defect]:
    """Дефекты, видные по самим формулам книги: без подписей и без пакета finance."""
    found = _omitted(book)
    for series in book.rows:
        found += _frozen(series) + _pasted(book, series)
    logger.info("analyst defects formulas=%d", len(found))
    return found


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


def _apart(left: Any, right: Any) -> bool:
    """Расхождение больше допуска сверки и не объясняется округлением записанного числа."""
    places = Decimal(str(left)).as_tuple().exponent
    half = Decimal(5).scaleb(min(places, 0) - 1)
    gap = abs(left - right)
    return gap > controls.tolerance(left, right) and Decimal(str(gap)) > half


def _period(key: Any) -> str:
    """Период из ключа «по чему сверяли / период»."""
    return str(key).rsplit(" / ", 1)[-1]


def _compared(series: dict[str, Any], signs: set[bool] | None = None) -> dict[str, Any]:
    """Сверенные периоды по ряду gap: наибольшее расхождение сверх допуска, ``None`` - сошлось.
    Ключ «по чему сверяли / период»: несколько сверок одного периода - один период."""
    left, right = series.get("left") or {}, series.get("right") or {}
    found: dict[str, Any] = {}
    for key in {**left, **(series.get("gap") or {})}:
        value = ((series.get("gap") or {}).get(key) or {}).get("value")
        a, b = (left.get(key) or {}).get("value"), (right.get(key) or {}).get("value")
        if a is not None and b is not None:  # равенство человека отдаёт Decimal и строки
            a, b = float(a), float(b)
            value, bad = a - b, _apart(a, b)
        elif value is None:
            continue
        else:
            bad = abs(value) > 1e-6
        if bad and signs is not None:
            signs.add(value > 0)
        name = _period(key)
        worst = found.setdefault(name, None)
        if bad and (worst is None or abs(value) > abs(worst)):
            found[name] = value
    return found


# Закреплённый столбец одиночной ячейки своего листа в записи ``formulas.shape``. Начало
# диапазона (``$B8:C8``) - накопление, ячейка чужого листа - другая ось: это не промах.
_PINNED = re.compile(r"(?<![!:\w])R(?:\[-?\d+\]|\d+)C([A-Z]{1,3})(?![:\w])")


def _one_rule(book: Book | None, series: dict[str, Any], periods: set[str]) -> bool:
    """Ячейки этих периодов посчитаны одной формулой, сдвинутой по столбцу. Ссылка, закреплённая
    на столбце одного из сверенных периодов, - ошибка протягивания, а не правило."""
    shapes, columns = set(), set()
    for key, point in (series.get("left") or {}).items():
        cell = _address(point["cells"][0]) if point.get("cells") else ""
        if cell:
            columns.add(col_number(split_cell(cell)[1].rstrip("0123456789")))
        if _period(key) in periods:
            text = _formula(book, cell) if book and cell else ""
            shapes.add(formulas.shape(text, cell) if text else None)
    if len(shapes) != 1 or None in shapes:
        reason = "formula_unread" if None in shapes else "formulas_differ"
    elif columns & {col_number(c) for c in _PINNED.findall(next(iter(shapes)))}:
        reason = "pinned_to_period"
    else:
        return True
    logger.info("analyst defects kind=ratio reason=%s off=%d", reason, len(periods))
    return False


def _ratio_kind(series: dict[str, Any], book: Book | None) -> str:
    """Другой способ расчёта - правило всей строки: сверено не меньше трёх периодов, расходится
    большинство, и это все сверенные или ячейки с одной формулой. Иначе порча ячеек."""
    compared = _compared(series)
    off = {name for name, value in compared.items() if value is not None}
    whole = len(off) == len(compared) or (
        len(off) * 2 > len(compared) and _one_rule(book, series, off)
    )
    if len(compared) < 3 or not whole:
        return "ratio"
    logger.info(
        "analyst defects kind=method reason=row_rule off=%d of=%d", len(off), len(compared)
    )
    return "method"


def _short(value: Any) -> str:
    """Расхождение для фразы: крупное - целым числом."""
    value = abs(_amount(value))
    return f"{value:.0f}" if value >= 1000 else _plain(value)


def _mismatch(series: dict[str, Any]) -> str:
    """Где и насколько не сходится. «Подряд» - только если между ними нет сошедшихся."""
    signs: set[bool] = set()
    compared = _compared(series, signs)
    bad = {name: value for name, value in compared.items() if value is not None}
    if not bad:
        return ""
    said = f"расхождений {len(bad)} из {len(compared)} сверенных"
    spans = {name: span(name) for name in compared}
    # Ключи не периоды (ячейки) или периоды разной длины - отрезков не называем.
    if all(spans.values()) and len({s[1] for s in spans.values()}) == 1:
        runs: list[list[str]] = [[]]
        after = None  # первый месяц за предыдущим периодом: пропущенный период рвёт отрезок
        for name in sorted(compared, key=lambda n: spans[n][0]):
            start, length = spans[name]
            if runs[-1] and (name not in bad or start != after):
                runs.append([])
            if name in bad:
                runs[-1].append(name)
            after = start + length
        listed = [r[0] if len(r) == 1 else f"{r[0]}..{r[-1]}" for r in runs if r]
        if len(bad) == 1:
            said += f": {listed[0]}"
        elif len(listed) == 1:
            said += f", все подряд: {listed[0]}"
        else:
            more = f"; ещё {len(listed) - 3}" if len(listed) > 3 else ""
            said += f", отрезков {len(listed)} (между ними сходится или не сверено): "
            said += "; ".join(listed[:3]) + more
    if len(bad) > 1 and len(signs) == 1 and len({_short(value) for value in bad.values()}) == 1:
        return f"{said}; каждый раз {_short(next(iter(bad.values())))}"
    worst = max(bad, key=lambda n: abs(bad[n]))
    return f"{said}; максимум {_short(bad[worst])} ({worst})"


def _method_note(book: Book, series: dict[str, Any]) -> str:
    """Что сказать вместо «нарушено»: формула книги и вписанные в неё числа по адресам."""
    cells = dict.fromkeys(
        _address(point["cells"][0])
        for point in (series.get("left") or {}).values()
        if point.get("cells")
    )
    written = {cell: text for cell in cells if (text := _formula(book, cell))}
    numbers: dict[str, list[str]] = {}
    for cell, text in written.items():
        if own := [n for n in formulas.parse(text)[1] if n not in ("0", "1", "100")]:
            numbers.setdefault(", ".join(own), []).append(cell)
    note = _WORDS["method"][0]
    if written:
        # Показываем формулу с вписанным числом, если такая есть.
        cell = next(iter(numbers.values()))[0] if numbers else next(iter(written))
        note += f". Формула {cell}: {written[cell][:60]}"
    if numbers:
        said = [
            f"{n} ({found[0]}{''.join(', ' + split_cell(c)[1] for c in found[1:4])})"
            for n, found in list(numbers.items())[:3]
        ]
        note += f". Вписанные числа: {'; '.join(said)}"
    return note + ". Число книги остаётся ответом, простое определение - справочно."


def judged(book: Book, checks: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Решение по нарушенным сверкам - одно для пометок строк и для отчёта check и audit."""
    result = []
    for check in checks:
        series = check.get("series") or {}
        if check["status"] == _BROKEN:
            check = {**check, "mismatch": _mismatch(series)}
            if check["code"] == "I15" and _ratio_kind(series, book) == "method":
                check |= {"status": OTHERWISE, "detail": _method_note(book, series)}
        result.append(check)
    return result


def from_checks(checks: list[dict[str, Any]], book: Book | None = None) -> list[Defect]:
    """Нарушенные сверки: где расхождение не ноль, какая ячейка неверна."""
    kinds = {"I16": "total", "I10": "rate", "I03": "carry", "I15": "ratio"}
    found = []
    for check in checks:
        kind = kinds.get(check["code"])
        if not kind or check["status"] != _BROKEN:
            continue
        series = check.get("series") or {}
        if kind == "ratio":
            kind = _ratio_kind(series, book)
        for key, point in (series.get("gap") or {}).items():
            value, cells = point.get("value"), point.get("cells") or []
            if not cells or value is None or abs(value) < 1e-6 or point.get("within"):
                continue
            left = (series.get("left") or {}).get(key, {}).get("value")
            right = (series.get("right") or {}).get(key, {}).get("value")
            if kind in ("ratio", "method"):
                # Разрыв отдан за все периоды: дефект - только сверх допуска сверки и когда
                # все строки расчёта на листе самого показателя.
                if left is None or right is None:
                    continue
                if not _apart(left, right):
                    continue
                if len({split_cell(c)[0] for c in cells}) != 1:
                    logger.info("analyst defects skipped kind=ratio reason=other_sheet")
                    continue
            if kind == "carry":
                if len(cells) != 2 or split_cell(cells[0])[0] != split_cell(cells[1])[0]:
                    continue  # разные листы - спор о выборе строк, а не дефект ячейки
                cell, stands, expected = cells[1], right, left
            else:
                cell, stands, expected = cells[0], left, right
            found.append(Defect(_address(cell), kind, _amount(stands), _amount(expected)))
    return found


async def collect(parser: Any, job_id: str, today: date, cells: Book) -> list[Defect]:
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
    return [*from_checks(checks, cells), *found]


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
    # Долям двух знаков мало: ставка 0,145 не должна печататься как 0,14.
    step = Decimal("0.0001") if abs(value) < 1 else Decimal("0.01")
    return f"{value.quantize(step).normalize():f}"


def _formula(book: Book, cell: str) -> str:
    return next(
        (p.formula or "" for s in book.rows for p in s.points
         if p.cell and _address(p.cell) == cell), "",
    )  # fmt: skip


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
        if what := items[0].what:
            wrong = f"{wrong} ({what})"
        tail = ""
        if kind == "labels":
            tail = ". Верной суммы в книге нет"
        elif kind == "method" and (formula := _formula(book, items[0].cell)):
            tail = f". Формула книги: {formula}"
        elif right and any(d.expected is None for d in items):
            tail = ". Что должно быть, код не посчитал"
        text = f"«{label[:60]}», лист {sheet}: {wrong} - {'; '.join(parts)}{more}{tail}."
        affected = _closure(book, [d.cell for d in items])
        # Не ошибка: заменять значения нечем и взгляду называть её обязательной не надо.
        # Число, которое могло быть решением автора, подсказкой fix(...) не заменяем.
        pairs = (
            ()
            if kind == "method"
            else tuple((d.stands, None if kind == "pasted" else d.expected) for d in items)
        )
        own = tuple(d.cell for d in items)
        result.append(Issue(
            f"K{len(result) + 1}", ref, text, affected, pairs, own, kind != "method"
        ))  # fmt: skip
    return result


async def _compute(parser: Any, job_id: str, today: date, book: Book) -> list[Issue] | None:
    """``None`` - расчёт не удался: это не «ошибок нет», следующий ход считает заново."""
    started = time.monotonic()
    try:
        collected = await collect(parser, job_id, today, book)
        # Разбор формул - в потоке: цикл событий остальных людей не ждёт.
        own = await asyncio.to_thread(from_formulas, book)
        found = issues(book, [*own, *collected])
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
            series = book.row(ref)
            hits = [
                issue
                for issue in found
                if any(
                    p.cell in issue.affected and (not keys or p.key in keys) for p in series.points
                )
                or any(s.cell in issue.affected for s in series.singles)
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
