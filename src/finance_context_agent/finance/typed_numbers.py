"""Число, вписанное внутрь расчётной строки. Ищется во всех строках с осью: в
соседних столбцах формула одной формы, а в одном-двух стоит число."""

import functools
import logging
import re

from . import controls as c
from .book import series_length
from .common import _col_idx, _in_period, probe
from .evidence import _ERRORS, _carries, arithmetic
from .sheet_axes import _col_letters

log = logging.getLogger(__name__)

# Столько подряд чисел ещё может быть вставкой; длиннее - это уже ввод.
MAX_RUN = 2
# Доля формул одной формы, при которой крайний столбец строки тоже расчётный.
NEARLY_ALL = 0.8
# Меньше ненулевых значений - о привычном знаке строки судить не по чему.
MIN_SIGNED = 6
# Ссылка в форме формулы: относительный столбец и строка.
_AT = re.compile(r"\[(-?\d+)\]\$?(\d+)")
_RELATIVE = re.compile(r"(?<![A-Za-z_])(?<!\$)([A-Z]{1,3})(?=\$?\d)")


@functools.lru_cache(maxsize=100_000)
def _shape(formula, col):
    """Формула в относительной записи: растянутая по строке даёт одну форму."""
    # Абсолютный столбец ($B$9) при растягивании не сдвигается.
    return _RELATIVE.sub(lambda m: f"[{(_col_idx(m[1]) or 0) - col}]", formula.lstrip("="))


def _own(shape, row):
    """Формула опирается только на прежнее значение своей же строки."""
    refs = _AT.findall(shape)
    outside = "!" in shape or re.search(r"\$[A-Z]", shape)
    return bool(refs) and not outside and all(int(r) == row for _, r in refs)


def _moved(formula, offset):
    return _RELATIVE.sub(lambda m: _col_letters((_col_idx(m[1]) or 0) + offset), formula)


def _expected(model, sheet, formula, source, col):
    try:
        with probe(model):
            return arithmetic(model, sheet, _moved(formula, col - source), [])
    except _ERRORS:
        return None


def _runs(columns, typed):
    run = []
    for i, col in enumerate(columns):
        if col in typed:
            run.append(i)
        elif run:
            yield run
            run = []
    if run:
        yield run


def _row_hits(columns, cells, row):
    """Столбцы строки, где вместо расчёта вписано число: [(столбец, образец)]."""
    shapes, typed = {}, set()
    for col in columns:
        formula, value = cells.get((row, col), (None, None))
        if formula:
            shapes[col] = _shape(formula, col)
        elif isinstance(value, (int, float)) and not isinstance(value, bool):
            typed.add(col)
    # Числа до первой формулы - факт или начальное значение, они не в счёт. Дальше
    # чисел не меньше формул - строка вводится руками.
    if not typed or sum(col > min(shapes, default=0) for col in typed) >= len(shapes):
        return []
    values = list(shapes.values())
    common = max(set(values), key=values.count)
    since = sum(col >= min(shapes) for col in [*shapes, *typed])
    mostly = values.count(common) >= NEARLY_ALL * since
    found = []
    for run in _runs(columns, typed):
        # До первой формулы - начальное значение или факт: не ошибка.
        if len(run) > MAX_RUN or run[0] == 0:
            continue
        source = columns[run[0] - 1]
        left = shapes.get(source)
        after = run[-1] + 1
        right = shapes.get(columns[after]) if after < len(columns) else None
        if not left or (left != right and not (mostly and left == common)):
            continue
        if _own(left, row):
            # Копия предыдущего значения - допущение держится, число задаёт новый
            # уровень. Шаг от него ошибка, только если вся строка считается так.
            steady = values.count(left) >= NEARLY_ALL * len(values)
            if _AT.fullmatch(left.strip()) or left != common or not steady:
                continue
        found += [(columns[i], source) for i in run]
    return found


def _segments(book, sheet, columns):
    """Отрезки столбцов листа с периодами одной длины: основной ряд и периоды
    другой длины вне его (продолжение горизонта). Итоги не входят."""
    spans = {col: book.spans.get((sheet, col)) for col in columns}
    main = series_length(spans.values())
    base = [s for s in spans.values() if s and s[1] == main]
    groups = {main: sorted(col for col, s in spans.items() if not s or s[1] == main)}
    for col, found in sorted(spans.items()):
        if not found or found[1] == main:
            continue
        start, length = found
        if not any(at < start + length and start < at + size for at, size in base):
            groups.setdefault(length, []).append(col)
    return [group for group in groups.values() if group]


def _readers(book, sheet, row):
    readers = _carries(book)[2]
    return sorted(readers.get((sheet, row), set()) - {(sheet, row)})


def sign_flips(book, skip=()):
    """Строка, введённая числами, где ровно одно значение с обратным знаком и по
    модулю равно соседнему: похоже на опечатку в знаке."""
    records = {(r["sheet"], r["row"]): r["primary"] for r in book.idx.values()}
    found = []
    for sheet, columns in book.axis_cols.items():
        cells = book.cells.get(sheet, {})
        for run, row in (
            (group, row)
            for group in _segments(book, sheet, columns)
            for row in sorted({r for r, _ in cells})
        ):
            if (sheet, row) in skip or row in book.header_rows.get(sheet, ()):
                continue
            stored = [(col, *cells.get((row, col), (None, None))) for col in run]
            if any(formula for _, formula, _ in stored):
                continue
            values = [
                (col, value)
                for col, _, value in stored
                if isinstance(value, (int, float)) and not isinstance(value, bool) and value
            ]
            if len(values) < MIN_SIGNED:
                continue
            for positive in (True, False):
                odd = [i for i, (_, v) in enumerate(values) if (v > 0) == positive]
                if len(odd) != 1:
                    continue
                i = odd[0]
                col, value = values[i]
                near = [v for _, v in values[max(i - 1, 0) : i + 2]]
                near.remove(value)
                if not any(abs(abs(value) - abs(v)) <= c.tolerance(value, v) for v in near):
                    continue
                found.append(
                    dict(
                        sheet=sheet,
                        row=row,
                        cell=f"{sheet}!{_col_letters(col)}{row}",
                        value=value,
                        label=records.get((sheet, row), ""),
                        direct=_readers(book, sheet, row),
                    )
                )
    found.sort(key=lambda h: (-len(h["direct"]), -abs(h["value"]), h["cell"]))
    log.info("finance check=I18 step=sign_flips outcome=done cells=%d", len(found))
    return found


def describe_flip(hit):
    label = f" «{' '.join(hit['label'].split())[:60]}»" if hit["label"] else ""
    text = (
        f"{hit['cell']}{label} = {c._fmt(hit['value'])}: знак отличается от остальных, "
        "похоже на опечатку"
    )
    if hit["direct"]:
        rows = ", ".join(f"{sheet} стр. {row}" for sheet, row in hit["direct"][:3])
        more = len(hit["direct"]) - 3
        rows += f" и ещё {more}" if more > 0 else ""
        text += f"; зависимые итоги сдвигаются на {c._fmt(2 * abs(hit['value']))}: {rows}"
    return text


def find(book, skip=()):
    """Все вписанные числа, по убыванию влияния. skip: строки (лист, номер),
    разобранные другой проверкой."""
    into, _, readers, _ = _carries(book)
    records = {(r["sheet"], r["row"]): r["primary"] for r in book.idx.values()}
    found = []
    for sheet, columns in book.axis_cols.items():
        cells = book.cells.get(sheet, {})
        # Столбец годового итога рядом с кварталами - другая формула, не соседняя.
        for run, row in (
            (group, row)
            for group in _segments(book, sheet, columns)
            for row in sorted({r for r, _ in cells})
        ):
            if (sheet, row) in skip or row in book.header_rows.get(sheet, ()):
                continue
            for col, source in _row_hits(run, cells, row):
                value = cells[row, col][1]
                expected = _expected(book.model, sheet, cells[row, source][0], source, col)
                allowed = 0 if expected is None else c.tolerance(expected, value)
                if expected is not None and abs(expected - value) <= allowed:
                    period = book.axis_cols[sheet][col][2]
                    asked = getattr(book, "period", None)
                    if not asked or _in_period(period, asked):
                        c.match(period, value, expected, allowed,
                                [f"{sheet}!{_col_letters(col)}{row}"])
                    expected = value
                seen, queue = set(), [(sheet, row)]
                while queue and len(seen) < 200:
                    for nxt in readers.get(queue.pop(0), ()):
                        if nxt not in seen and nxt != (sheet, row):
                            seen.add(nxt)
                            queue.append(nxt)
                gap = (
                    abs(value - expected) / max(abs(expected), abs(value), 1e-9)
                    if expected is not None
                    else 0.0
                )
                direct = sorted(readers.get((sheet, row), set()) - {(sheet, row)})
                found.append(
                    dict(
                        sheet=sheet,
                        row=row,
                        cell=f"{sheet}!{_col_letters(col)}{row}",
                        value=value,
                        expected=expected,
                        label=records.get((sheet, row), ""),
                        direct=direct,
                        reach=len(seen),
                        gap=gap,
                    )
                )
    # Сначала то, что расходится с расчётом и от чего зависит больше строк.
    found.sort(key=lambda h: (h["value"] == 0, h["gap"] == 0, -h["reach"], -h["gap"], h["cell"]))
    log.info("finance check=I18 step=typed_numbers outcome=done cells=%d", len(found))
    return found


def describe(hit):
    label = f" «{' '.join(hit['label'].split())[:60]}»" if hit["label"] else ""
    text = f"{hit['cell']}{label} стоит {c._fmt(hit['value'])}"
    if hit["expected"] is not None and hit["gap"]:
        text += f", по формуле соседей было бы {c._fmt(hit['expected'])}"
    elif hit["expected"] is not None:
        text += " (совпадает с расчётом)"
    if hit["direct"]:
        rows = ", ".join(f"{sheet} стр. {row}" for sheet, row in hit["direct"][:3])
        more = len(hit["direct"]) - 3
        text += f"; читают: {rows}" + (f" и ещё {more}" if more > 0 else "")
    return text
