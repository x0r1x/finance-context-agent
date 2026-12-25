"""В строке показателя стоят подписи периодов вместо сумм: «Налог на прибыль» =
2018, 2019, 2020 и входит в итог налогов. Правило по данным, не по подписи."""

import logging
import re

from .book import is_money
from .common import signed_refs
from .controls import NOISE
from .sheet_axes import _col_letters

log = logging.getLogger(__name__)

# Столько подряд идущих значений, равных подписи своего столбца.
MIN_RUN = 3
# Строка с такими единицами и есть счётчик периодов.
_TIME_UNITS = re.compile(r"год|лет|мес|кварт|дн|№|шт|year|month|day", re.I)


def _number(value):
    return value if isinstance(value, (int, float)) and not isinstance(value, bool) else None


def _sums(book):
    """Кто складывает какую строку: {(лист, строка): {столбец: [(строка-итог, знак)]}}.
    Берутся только суммы и разности ячеек того же столбца: «год - 1» или степень
    по номеру периода слагаемым строку не делают."""
    users, addends = {}, {}
    for sheet, cells in book.cells.items():
        for (row, col), (formula, _) in cells.items():
            terms = signed_refs(formula, sheet) if formula else None
            if not terms:
                continue
            total = len(terms) > 1
            for coef, s, r, cc in terms:
                if cc != col or (s, r) == (sheet, row):
                    continue
                users.setdefault((s, r), {}).setdefault(col, []).append(((sheet, row), coef))
                if total:
                    addends.setdefault((s, r), set()).add(col)
    return users, addends


def _run(columns, cells, row):
    """Самый длинный отрезок столбцов, где в строке константой стоит подпись столбца."""
    best = []
    for kind in (0, 1):  # год столбца, затем номер периода
        run = []
        for col, labels in sorted(columns.items()):
            formula, value = cells.get((row, col), (None, None))
            if not formula and labels[kind] is not None and _number(value) == labels[kind]:
                run.append(col)
                if len(run) > len(best):
                    best = list(run)
            else:
                run = []
    return best


def _effects(users, start, col):
    """Итоги ниже по цепочке и коэффициент, с которым в них вошла строка."""
    found, queue = {}, [(start, 1, 0)]
    while queue:
        at, coef, depth = queue.pop(0)
        for target, sign in users.get(at, {}).get(col, ()):
            if depth < 8 and target != start and len(found) < 50:
                found[target] = found.get(target, 0) + coef * sign
                queue.append((target, coef * sign, depth + 1))
    return found


def find(book):
    """Строки с подписями периодов вместо сумм. Значения строк, которых парсер не
    отдал (принял за шапку), называются в book.missing и дочитываются."""
    users, addends = _sums(book)
    records = {(r["sheet"], r["row"]): r for r in book.idx.values()}
    rows = set(addends) | set(records)
    found = []
    for sheet, row in sorted(rows):
        columns = book.axis_cols.get(sheet)
        cells = book.cells.get(sheet, {})
        rec = records.get((sheet, row))
        units = str((rec or {}).get("units") or "")
        if not columns or row in book.header_rows.get(sheet, ()) or _TIME_UNITS.search(units):
            continue
        added = sorted(addends.get((sheet, row), set()) & set(columns))
        money = bool(rec and is_money(rec))
        if len(added) < MIN_RUN and not money:
            continue
        unread = [col for col in added if (row, col) not in cells]
        run = _run(columns, cells, row)
        label_col = book.label_cols.get(sheet)
        if unread:
            # Номера периодов могут начинаться с середины ряда: читается вся строка.
            # Не получили - ячейки остаются в missing, и проверка неполная.
            book.missing.update(f"{sheet}!{_col_letters(col)}{row}" for col in unread)
            if not rec and label_col and (row, label_col) not in cells:
                book.missing.add(f"{sheet}!{_col_letters(label_col)}{row}")
        if len(run) < MIN_RUN or not money and len(set(added) & set(run)) < MIN_RUN:
            continue
        label = rec["primary"] if rec else cells.get((row, label_col), (None, None))[1]
        effects = {}
        for target, coef in _effects(users, (sheet, row), run[0]).items():
            if abs(coef) > NOISE:
                effects[target] = coef * cells[row, run[0]][1]
        found.append(
            dict(
                sheet=sheet,
                row=row,
                label=" ".join(str(label or "").split()),
                cells={columns[col][2]: f"{sheet}!{_col_letters(col)}{row}" for col in run},
                values={columns[col][2]: cells[row, col][1] for col in run},
                effects=effects,
                column=columns[run[0]][2],
            )
        )
    log.info("finance check=I18 step=period_labels outcome=done rows=%d", len(found))
    return found


def describe(hit):
    cells = list(hit["cells"].values())
    label = f"«{hit['label']}» " if hit["label"] else ""
    text = (
        f"В строке {label}(лист «{hit['sheet']}», стр. {hit['row']}) вместо сумм стоят "
        f"подписи периодов: {len(cells)} ячеек {cells[0]}…{cells[-1]}."
    )
    if hit["effects"]:
        parts = [
            f"{sheet} стр. {row} ({value:+g})"
            for (sheet, row), value in list(hit["effects"].items())[:6]
        ]
        more = len(hit["effects"]) - len(parts)
        text += (
            " Настоящая сумма неизвестна: в итоги вместо неё вошли подписи периодов "
            f"(в {hit['column']}, со знаком вхождения): "
            + ", ".join(parts)
            + (f" и ещё {more}" if more > 0 else "")
            + "."
        )
    return text
