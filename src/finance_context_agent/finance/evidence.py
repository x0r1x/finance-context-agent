"""Проверки по прямым входам формул и согласованным рядам."""

import ast
import itertools
import logging
import math
import operator
import re
import time
from collections import Counter
from dataclasses import replace

from . import controls as c
from .book import _coords
from .common import _col_idx, probe, signed_refs, unit_scale, zero_input
from .roles import RoleMatch
from .sheet_axes import _col_letters

log = logging.getLogger(__name__)
MAX_SETS = 512
SECONDS = 0.35
_REF = re.compile(r"(?:(?:'([^']+)'|([\w.]+))!)?([A-Z]{1,3}\d+)(?::([A-Z]{1,3}\d+))?")
_OP = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
}


# Сила доказательства. Нарушение и сигнал не исчезают никогда.
_STRENGTH = {
    c.NO_DATA: 0,
    c.PARTIAL: 1,
    c.NOT_APPLICABLE: 2,
    c.CALC: 3,
    c.OK: 4,
    c.SIGNAL: 5,
    c.BROKEN: 6,
}
# Ссылка на одну ячейку, возможно со знаком и постоянным масштабом: копия, а не
# второе независимое значение.
_COPY = re.compile(
    r"=?\+?-?((?:'[^']+'!|[\w.]+!)?[A-Z]{1,3}\d+)(?:[*/]\d+(?:\.\d+)?)?"
)
# shortcut: графики долга и строки процентов узнаются по словам подписи.
_OPEN = re.compile("начал|opening|begin", re.I)
_CLOSE = re.compile(r"остаток.*кон|closing|end.*balance", re.I)
_ACCRUED = re.compile(r"начисленн.*процент|accrued interest", re.I)
_DEBT = re.compile("кредит|займ|долг|loan|debt", re.I)
_REPAY = re.compile("погаш|repay", re.I)
_CASH = re.compile("денеж|cash", re.I)
_INTEREST = re.compile(r"процент.*уплат|interest expense|^начисление$", re.I)
# shortcut: слова заголовков; нераспознанная строка даёт «частично», а не выбор.
# Роль базового сценария по заголовкам самой строки (раздел и подпись).
_SCENARIO_ROLES = (
    ("DSCR", re.compile(r"dscr|покрыти\w* (?:обслуживани\w+ )?долга", re.I)),
    ("EBITDA", re.compile("ebitda|ебитда", re.I)),
    ("DEBT_EOP", re.compile(r"\bdebt\b|долг|задолженн|кредит", re.I)),
)
_BASE_ROW = re.compile(
    "базов(?:ый|ое значение|ый сценарий)|base(?: case)?", re.I
)
_PERIODS_PER_YEAR = {"quarter": 4, "month": 12, "halfyear": 2}
_ERRORS = (ValueError, SyntaxError, RecursionError, ArithmeticError)


def _log(code, step, outcome, reason="-"):
    log.info("finance check=%s step=%s outcome=%s reason=%s", code, step, outcome, reason)


def merge(result, status, text="", rows=(), gaps=()):
    """Новый факт добавляется к прежнему. Статус меняется только на более сильный,
    пропуски копятся и опускают «ПРОВЕРЕНО» в конце (audit._run)."""
    stronger = _STRENGTH[status] >= _STRENGTH[result.status]
    if stronger:
        result.status = status
    if text:
        parts = [text, result.detail] if stronger else [result.detail, text]
        result.detail = " || ".join(x for x in parts if x)
    result.rows.extend(k for k in dict.fromkeys(rows) if k not in result.rows)
    result.gaps.extend(g for g in gaps if g not in result.gaps)


def source_cell(model, address, depth=8):
    """Куда в итоге ведёт цепочка прямых ссылок из ячейки."""
    for _ in range(depth):
        name, cell = address.rsplit("!", 1)
        sheet = model.by_name.get(name)
        formula = sheet.formula(*_coords(cell)) if sheet else None
        link = _COPY.fullmatch(formula.replace("$", "")) if formula else None
        if not link:
            break
        target = link[1]
        address = target.replace("'", "") if "!" in target else f"{name}!{target}"
    return address


def _split(address):
    sheet, cell = address.rsplit("!", 1)
    return sheet, *_coords(cell)


def _refs(sheet, formula):
    """Адреса, на которые ссылается формула; диапазоны раскрыты."""
    found = []
    for m in _REF.finditer(formula.replace("$", "")):
        name = m[1] or m[2] or sheet
        (row, col), (last, right) = _coords(m[3]), _coords(m[4] or m[3])
        if (last - row + 1) * (right - col + 1) > 200:
            return []
        found += [
            f"{name}!{_col_letters(j)}{i}"
            for i in range(row, last + 1)
            for j in range(col, right + 1)
        ]
    return found


def _derived(model, address, targets, depth=6):
    """(считается ли ячейка только из targets, задействована ли хоть одна).
    Пустая ячейка ничего не вносит, любое постороннее число - вход со стороны."""
    address = source_cell(model, address)
    if address in targets:
        return True, True
    name, row, col = _split(address)
    sheet = model.by_name.get(name)
    if not sheet:
        return False, False
    formula = sheet.formula(row, col)
    if not formula:
        return getattr(sheet, "_map", {}).get((row, col), (None, None))[1] is None, False
    refs = _refs(name, formula) if depth else []
    hit = False
    for ref in refs:
        whole, used = _derived(model, ref, targets, depth - 1)
        if not whole:
            return False, False
        hit = hit or used
    return hit, hit


def constructed(model, series):
    """{точка: какая сторона посчитана формулой из ячеек другой} - такие точки
    сходятся по построению и ничего не подтверждают."""
    built = {}
    for key in series["gap"]:
        sides = {s: series[s][key]["cells"] for s in ("left", "right")}
        for side, other in (("left", "right"), ("right", "left")):
            targets = {source_cell(model, a) for a in sides[other]}
            for cell in sides[side]:
                own = {source_cell(model, a) for a in sides[side] if a != cell}
                whole, _ = _derived(model, cell, targets | own)
                # Хоть одна ссылка должна вести на другую сторону.
                if whole and (
                    source_cell(model, cell) in targets
                    or _reaches(model, source_cell(model, cell), targets)
                ):
                    built.setdefault(key, side)
    return built


def _reaches(model, address, targets, depth=6):
    name, row, col = _split(address)
    sheet = model.by_name.get(name)
    formula = sheet.formula(row, col) if sheet and depth else None
    return any(
        ref in targets or source_cell(model, ref) in targets
        or _reaches(model, source_cell(model, ref), targets, depth - 1)
        for ref in _refs(name, formula or "")
    )


def by_construction(book, result, series):
    """Если все сверенные точки сходятся по построению, это расчёт, а не проверка."""
    points = series["gap"]
    if not points:
        return
    built = constructed(book.model, series)
    periods = {k.rsplit(" / ", 1)[-1] for k in points}
    if len(built) == len(points) and not result.independent:
        by_row = {(r["sheet"], r["row"]): k for k, r in book.idx.items()}

        key, side = next(iter(built.items()))
        other = "right" if side == "left" else "left"
        computed = series[side][key]["cells"]
        row_of = {_split(a)[:2] for a in computed}
        # Основания - все строки той же сверки по всем периодам.
        source = [
            a
            for k, s in built.items()
            if s == side and {_split(x)[:2] for x in series[side][k]["cells"]} == row_of
            for a in series[other][k]["cells"]
        ]
        across = {_split(a)[0] for a in computed} != {_split(a)[0] for a in source}

        def names(cells):
            rows = dict.fromkeys(_split(a)[:2] for a in cells)
            found = [
                (f"«{_name(by_row[x])}»" if x in by_row else f"строка {x[1]}")
                + (f" (лист «{x[0]}»)" if across or x not in by_row else "")
                for x in rows
            ]
            return ", ".join(found[:3]) + (" и другие" if len(found) > 3 else "")

        others = {_split(a)[:2] for k, s in built.items() for a in series[s][k]["cells"]} - row_of
        lead = (
            f"Сходится по построению: {names(computed)} считается формулой из "
            f"{names(source)} во всех {len(periods)} периодах"
            + (f"; так же посчитано ещё строк: {len(others)}" if others else "")
            + "; независимого подтверждения в книге нет."
        )
        _log(result.code, "construction", "calc", f"points={len(points)}")
        result.status = c.CALC
        result.detail = f"{lead} {result.detail}"
    elif built and result.status == c.OK:
        typed = {
            k.rsplit(" / ", 1)[-1]
            for k in points
            if k not in built
            and any(
                not book.model.by_name[n].formula(i, j)
                for n, i, j in map(_split, series["left"][k]["cells"])
            )
        }
        if typed:
            result.detail += (
                f" В {len(typed)} периодах из {len(periods)} вместо формулы стоит число: "
                "там сверка настоящая."
            )


def _reaches_row(members, start, goal, depth=4):
    seen, front = {start}, {start}
    for _ in range(depth):
        front = set().union(*(members.get(x, set()) for x in front)) - seen
        if goal in front:
            return True
        seen |= front
    return False


def _precedents(book):
    cached = book.graphs.get("precedents")
    if cached is None:
        model, cached = book.model, {}
        for sh in model.sheets:
            for row, _, formula, _ in sh.cells:
                if formula:
                    cached.setdefault((sh.name, row), set()).update(
                        _split(a)[:2] for a in _refs(sh.name, formula)
                    )
        book.graphs["precedents"] = cached
    return cached


def _same_table(book, records, a, b):
    """Один блок, одна ось и один раздел, и внутри него нет второй такой строки."""
    x, y = records.get(a), records.get(b)
    if not x or not y:
        return False

    def place(r):
        return r["sheet"], r["table_id"], r["block"], tuple(r.get("labels", ())[:-1])

    if place(x) != place(y):
        return False
    block = [r for r in records.values() if place(r) == place(x)]
    for row in (x, y):
        if sum(r["primary"] == row["primary"] for r in block) > 1:
            return False
        for found in book.candidates.values():
            mine = {(m.rec["sheet"], m.rec["row"]) for m in found}
            if (row["sheet"], row["row"]) in mine and sum(
                (r["sheet"], r["row"]) in mine and _distinct(r, row) for r in block
            ):
                return False
    return True


def _distinct(a, b):
    return a["row"] != b["row"] and c._vals(a) != c._vals(b)


def _unambiguous(book, row):
    """У роли этой строки нет другого кандидата с другими значениями."""
    roles = [
        found
        for found in book.candidates.values()
        if any((m.rec["sheet"], m.rec["row"]) == row for m in found)
    ]
    return bool(roles) and all(
        len({tuple(sorted(c._vals(m.rec).items())) for m in found}) == 1 for found in roles
    )


def _linked(book, records, rows):
    """Все строки сравнения связаны: формулой, общей таблицей или роль однозначна."""
    if all(_unambiguous(book, r) for r in rows):
        return True
    members = _precedents(book)
    done, front = set(), [next(iter(rows))]
    while front:
        a = front.pop()
        done.add(a)
        front += [
            b
            for b in rows - done - set(front)
            if _reaches_row(members, a, b)
            or _reaches_row(members, b, a)
            or _same_table(book, records, a, b)
        ]
    return done == rows


def disputed(book, series, proven=()):
    """Расхождения между строками, связь которых не доказана: (ключи точек, строки)."""
    records = {(r["sheet"], r["row"]): r for r in book.idx.values()}
    groups = {}
    for key in series["gap"]:
        rows = tuple(
            frozenset(_split(a)[:2] for a in series[side][key]["cells"])
            for side in ("left", "right")
        )
        groups.setdefault(rows, []).append(key)
    broken, unlinked = 0, {}
    for (left, right), keys in groups.items():
        values = [(series["left"][k]["value"], series["right"][k]["value"]) for k in keys]
        same = [abs(abs(a) - abs(b)) <= c.tolerance(a, b) for a, b in values]
        if all(same):
            continue
        broken += 1
        # Совпадение в большинстве периодов само доказывает, что это одна величина.
        agreed = {
            round(abs(a), 6)
            for ok, (a, _) in zip(same, values, strict=True)
            if ok and abs(a) > c.NOISE
        }
        if len(agreed) >= 3 or agreed and sum(same) * 2 > len(same) and sum(same) >= 2:
            continue
        rows = set(left | right)
        scale = any(
            c._unit_gap(records.get(a), records.get(b)) for a in left for b in right
        )
        if scale or (
            not any(rows <= known for known in proven) and not _linked(book, records, rows)
        ):
            unlinked[left, right] = keys
    names = {
        f"«{_name(k)}»": None
        for pair in unlinked
        for row in sorted(pair[0] | pair[1])
        for k, r in book.idx.items()
        if (r["sheet"], r["row"]) == row
    }
    keys = {k for group in unlinked.values() for k in group}
    return keys, list(names), bool(unlinked) and len(unlinked) == broken


def _closing(rec):
    return rec["time_semantics"] in ("EOP", "BALANCE") or bool(_CLOSE.search(rec["primary"]))


def period_list(periods):
    """Соседние периоды сворачиваются в диапазон: «2021 Q1–2036 Q3, 63 периода»."""
    runs = []
    for p in periods:
        if runs and c._next_period(runs[-1][-1]) == p:
            runs[-1].append(p)
        else:
            runs.append([p])
    text = ", ".join(x[0] if len(x) == 1 else f"{x[0]}–{x[-1]}" for x in runs[:3])
    if len(runs) > 3:
        text += " и другие"
    n = len(periods)
    if n == 1:
        return text
    word = "период" if n % 10 == 1 and n % 100 != 11 else (
        "периода" if n % 10 in (2, 3, 4) and n % 100 not in (12, 13, 14) else "периодов"
    )
    return f"{text}, {n} {word}"


def coverage(book, series):
    """Периоды, где значение есть не у всех сверяемых строк и сверки нет:
    (внутри сверенного диапазона, на его краях)."""
    by_row = {(r["sheet"], r["row"]): r for r in book.idx.values()}
    comparisons = {}
    for key in series["gap"] or series["ratio"]:
        if series["gap"]:
            left, right = series["left"][key]["cells"], series["right"][key]["cells"]
        else:
            left, right = series["ratio"][key]["cells"], []
        left = frozenset(_split(a)[:2] for a in left)
        right = {_split(a)[:2] for a in right}
        groups = comparisons.setdefault(left if series["gap"] else frozenset(), [])
        # Слагаемые с пустыми клетками - та же сверка; разные строки - разные.
        joined = [g for g in groups if g[0] & right or not series["gap"]]
        rows = right.union(*(g[0] for g in joined))
        periods = {key.rsplit(" / ", 1)[-1]}.union(*(g[1] for g in joined))
        groups[:] = [g for g in groups if g not in joined] + [(rows, periods)]
    holes, edges = set(), set()
    for left, groups in comparisons.items():
        for right, compared in groups:
            freq = c.label_freq(compared)
            have = []
            for row in left | right:
                rec = by_row.get(row)
                if not rec:
                    continue
                vals = c._vals(rec)
                if c.label_freq(vals) != freq:
                    folded = c._fold_rec(rec)
                    vals = c._vals(folded) if folded else {}
                    if c.label_freq(vals) != freq:
                        continue
                have.append((rec, set(vals)))
            if len(have) < 2:
                continue
            low, high = min(compared), max(compared)
            for p in set().union(*(v for _, v in have)) - compared:
                there = [r for r, v in have if p in v]
                lacking = [r for r, v in have if p not in v]
                if not lacking:
                    continue
                # Обрыв ряда на общей оси таблицы - дыра. Разные оси - свой горизонт.
                # Входящий остаток перед первым движением дырой не является.
                axes = {(r["sheet"], r["table_id"]) for r in there}
                seed = p < low and all(map(_closing, there)) and any(
                    r["time_semantics"] == "BOP" or _OPEN.search(r["primary"]) for r in lacking
                )
                # Если хоть одной стороны нет по природе (свой горизонт), сверять
                # было нечего и без обрыва соседней строки.
                torn = all((r["sheet"], r["table_id"]) in axes for r in lacking)
                (holes if low < p < high or torn and not seed else edges).add(p)
    return sorted(holes), sorted(edges - holes)


def arithmetic(model, sheet, formula, refs, depth=0):
    """Только арифметика, ссылки и SUM. Не исполняем текст книги."""
    if depth > 3 or len(formula) > 2048:
        raise ValueError
    body = formula.lstrip("=").replace("$", "")
    wrapper = re.fullmatch(r'IFERROR\((.+)[,;]\s*("[^"]*"|0)\)', body, re.I)
    if wrapper:
        body = wrapper[1]

    def substitute(match):
        name = match[1] or match[2] or sheet
        sh = model.by_name.get(name)
        if not sh:
            raise ValueError
        r, col = _coords(match[3])
        end, last = _coords(match[4] or match[3])
        if match[4] and not body[: match.start()].upper().endswith("SUM("):
            raise ValueError
        if not 0 < (end - r + 1) * (last - col + 1) <= 512 or last < col:
            raise ValueError
        values = []
        for i in range(r, end + 1):
            for j in range(col, last + 1):
                if len(refs) > 512:
                    raise ValueError
                addr = f"{name}!{_col_letters(j)}{i}"
                value = sh._map.get((i, j), (None, None))[1]
                if value is None and (nested := sh.formula(i, j)):
                    try:
                        value = arithmetic(model, name, nested, refs, depth + 1)
                    except (ValueError, SyntaxError, RecursionError, ArithmeticError):
                        sh.val(i, j)
                        raise
                elif value is None and (i, j) in sh._map:
                    # Известная пустая ячейка: в Excel это ноль.
                    if match[4]:
                        continue
                    value = 0.0
                elif isinstance(value, (int, float)):
                    refs.append(addr)
                else:
                    sh.val(i, j)
                    raise ValueError
                values.append(value)
        return f"({sum(values)})"

    expr = re.sub(r"(?i)SUM\(", "(", _REF.sub(substitute, body))
    if not re.fullmatch(r"[\d.eE()+*/ \-]+", expr):
        raise ValueError

    def visit(node):
        if isinstance(node, ast.Constant) and type(node.value) in (float, int):
            return float(node.value)
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            return visit(node.operand) * (-1 if isinstance(node.op, ast.USub) else 1)
        if isinstance(node, ast.BinOp) and type(node.op) in _OP:
            return _OP[type(node.op)](visit(node.left), visit(node.right))
        raise ValueError

    try:
        value = visit(ast.parse(expr, mode="eval").body)
    except ZeroDivisionError:
        if wrapper and wrapper[2] == "0":
            return 0.0
        raise
    if not math.isfinite(value):
        raise ValueError
    return value


def compare(series, key, left, right, lhs, rhs, unit="", scale=1, recs=()):
    """recs - строки, из которых взяты числа: доказанная по ним подпись главнее unit и scale."""
    if recs and (named := c.unit_of(recs, scale)):
        unit, scale = named
    for side, value, cells in (
        ("left", left, lhs),
        ("right", right, rhs),
        ("gap", left - right, lhs + rhs),
    ):
        series[side][key] = dict(
            value=value,
            cells=list(dict.fromkeys(cells)),
            unit=unit,
            scale=scale,
            source_scale=scale,
        )
    return abs(left - right) > c.tolerance(left, right)


def _revenue_breakdown(book, key, rec, result, series):
    """Итог, который в части периодов равен =SUM(строк), а в остальных считается
    иначе: сверяем с теми же строками там, где это два независимых расчёта."""
    sh = book.model.by_name[rec["sheet"]]
    ranges, other = set(), []
    for p, (row, col) in rec["cells"].items():
        formula = (sh.formula(row, col) or "").replace("$", "")
        letter = _col_letters(col)
        pure = re.fullmatch(rf"=SUM\({letter}(\d+):{letter}(\d+)\)", formula, re.I)
        if pure:
            ranges.add((int(pure[1]), int(pure[2])))
        elif formula and p in c._vals(rec):
            other.append(p)
    if len(ranges) != 1 or not other:
        _log(result.code, "breakdown", "skipped", "no_single_range")
        return
    first, last = ranges.pop()
    bad, unknown, dependent, count = [], [], [], 0
    for p in other:
        _, col = rec["cells"][p]
        total, cells = 0.0, []
        for row in range(first, last + 1):
            formula, value = sh._map.get((row, col), (None, None))
            if formula and any(
                _coords(m[3])[0] == rec["row"] and (m[1] or m[2] or sh.name) == sh.name
                for m in _REF.finditer(formula.replace("$", ""))
            ):
                dependent.append(p)
                break
            if formula and value is None:
                sh.val(row, col)
                unknown.append(p)
                break
            if isinstance(value, (int, float)):
                total += value
                cells.append(f"{sh.name}!{_col_letters(col)}{row}")
        else:
            if not cells:
                unknown.append(p)
                continue
            count += 1
            value = rec["vals"][p][0]
            if compare(
                series,
                p,
                value,
                total,
                [c._addr(rec, p)],
                cells,
                rec["units"],
                c._scale_of(rec),
            ):
                bad.append(p)
    gaps = []
    if unknown or dependent:
        gaps.append(f"разбивка не сверена за {len(unknown) + len(dependent)} периодов")
    _log(result.code, "breakdown", "compared", f"periods={count} differ={len(bad)}")
    if not count:
        result.gaps.extend(gaps)
        return
    text = (
        f"Итог сверен с суммой строк {first}–{last} листа «{sh.name}» за {count} периодов, "
        "где он считается другой формулой: "
        + (f"расходится в {len(bad)}." if bad else "совпадает.")
        + " Полнота диапазона этим не доказана."
    )
    merge(result, c.SIGNAL if bad else c.PARTIAL, text, [key], gaps)


def formula_check(book, used, result, series):
    role = "DSCR" if result.code == "I15" else "REVENUE"
    if role not in used:
        _log(result.code, "formula", "skipped", "role_missing")
        return
    rec = used[role].rec
    sh = book.model.by_name[rec["sheet"]]
    values = c._vals(rec)
    formulas = {p: sh.formula(*rec["cells"][p]) for p in values}
    if not any(formulas.values()):
        if values and role == "REVENUE" and not rec.get("unknown"):
            merge(
                result,
                c.NOT_APPLICABLE,
                f"{c._addr(rec, next(iter(values)))} и остальные "
                f"периоды введены числами. Входов суммы нет.",
            )
        _log(result.code, "formula", "skipped", "no_formulas")
        return
    if role == "REVENUE":
        if result.status == c.PARTIAL:
            # Сумма одной из ветвей IF не доказывает, что выбрана именно она.
            conditional = [p for p, f in formulas.items() if f and re.match(r"=IF\(", f, re.I)]
            if conditional:
                result.detail += f" Условные формулы ({len(conditional)}) начинаются с "
                result.detail += c._addr(rec, conditional[0])
                result.detail += ". Проверьте переключатель сценария."
        if result.status in (c.PARTIAL, c.NO_DATA):
            status = result.status
            _revenue_breakdown(book, used[role].key, rec, result, series)
            if series["gap"] or status != c.NO_DATA:
                return
    bad, skipped, points, inputs = [], [], {}, set()
    for p, formula in formulas.items():
        refs = []
        if not formula or (role == "DSCR" and "/" not in formula):
            # Нулевая заглушка до начала выплат - не пропуск.
            if abs(values[p]) > c.NOISE:
                skipped.append(p)
            continue
        try:
            value = arithmetic(book.model, sh.name, formula, refs)
        except _ERRORS:
            skipped.append(p)
            continue
        if not refs:
            continue
        inputs.update((a.rsplit("!", 1)[0], _coords(a.rsplit("!", 1)[1])[0]) for a in refs)
        points[p] = (value, refs)
    if not points:
        _log(result.code, "formula", "skipped", f"unreadable periods={len(skipped)}")
        if skipped:
            result.gaps.append(f"формула не разобрана за {len(skipped)} периодов")
        return
    # Прежние сверки не выбрасываются, а получают свой префикс.
    for side in series.values():
        prior = list(side.items())
        side.clear()
        side.update(("По ролям / " + p, point) for p, point in prior)
    for p, (value, refs) in points.items():
        if compare(
            series,
            p,
            values[p],
            value,
            [c._addr(rec, p)],
            refs,
            "x" if role == "DSCR" else rec["units"],
            1 if role == "DSCR" else c._scale_of(rec),
        ):
            bad.append(f"{p} {values[p]:.6g} против {value:.6g}")
    if role == "DSCR":
        series["ratio"].update({p: series["right"][p] for p in points})
    parts = [(k, r) for k, r in book.idx.items() if (r["sheet"], r["row"]) in inputs]
    text = f"Пересчёт по формуле за {len(points)} пер. " + (
        ", ".join(bad[:3]) or "Значения совпали: это проверяет кэш, а не выбор составляющих."
    )
    if skipped:
        text += " Без расчёта за " + ", ".join(skipped[:5]) + "."
    if role == "DSCR":
        names = [r["primary"].lower() for _, r in parts]
        simple = all(len(refs) <= 3 for _, refs in points.values())
        if (
            simple
            and any("cfads" in s for s in names)
            and any("процент" in s or "interest" in s for s in names)
            and any(re.search("тела долга|погаш|principal", s) for s in names)
        ):
            text += " Состав — CFADS, проценты и основной долг."
        else:
            text += " Состав требует сверки с CFADS и обслуживанием долга."
    _log(result.code, "formula", "compared", f"periods={len(points)} skipped={len(skipped)}")
    merge(
        result,
        c.BROKEN if bad else c.CALC,
        text,
        [used[role].key] + [k for k, _ in parts],
        [f"формула не разобрана за {len(skipped)} периодов"] if skipped else [],
    )


def informative(v):
    return len(v) >= 3 and max(v) - min(v) > c.NOISE and sum(abs(x) > c.NOISE for x in v) >= 3


def independent(a, b):
    if not informative(a) or not informative(b):
        return False
    i = max(range(len(a)), key=lambda i: abs(a[i] - a[0]))
    slope = (b[i] - b[0]) / (a[i] - a[0])
    return any(abs(y - b[0] - slope * (x - a[0])) > c.NOISE for x, y in zip(a, b, strict=True))


def identity(book, used, result, series):
    ratio = result.code == "I15"
    codes = ("DSCR", "CFADS", "DEBT_SERVICE") if ratio else c.CONTROL_ROLES[result.code]
    if result.explained or result.status == c.OK and all(
        m.confidence != "LOW" for m in used.values()
    ):
        _log(result.code, "identity", "skipped", "roles_confirmed")
        return
    canon = dict(used)
    disputed = any(m.confidence == "LOW" for m in used.values())
    start = time.monotonic()
    hits = {}
    nearest = None
    options = []
    for role in codes:
        if role in used and (
            used[role].source == "override" or role == codes[0] and used[role].confidence != "LOW"
        ):
            options.append([used[role]])
        else:
            options.append(book.pool[role][:6])

    def combinations():
        for target in options[0]:
            local = []
            for role, first in zip(codes[1:], options[1:], strict=True):
                pool = book.pool[role]
                same = [
                    m
                    for m in pool
                    if m.rec["sheet"] == target.rec["sheet"]
                    and m.rec["block"] == target.rec["block"]
                ]
                if role in used and used[role].source == "override":
                    local.append(first)
                else:
                    local.append(list({m.key: m for m in first + same[:6]}.values()))
            yield from itertools.product([target], *local)

    for count, matches in enumerate(combinations()):
        if count >= MAX_SETS or time.monotonic() - start > SECONDS:
            _log(result.code, "identity", "stopped", "search_budget")
            if disputed:
                result.gaps.append("перебор строк не закончен, спорная роль не подтверждена")
            return
        if len({m.key for m in matches}) != 3:
            continue
        recs = [m.rec for m in matches]
        if c.doubled(book.model, result.code, dict(zip(codes, recs, strict=True))):
            continue
        money = recs[1:] if ratio else recs
        if c._currency_conflict(*money) or any(
            r["percent"] or r["time_semantics"] == "RATE" for r in money
        ):
            continue
        aligned, ps, _ = c._align(*recs)
        if len(ps) < 3:
            continue
        values = (
            [c._vals(aligned[0]), *c._scaled_vals(*aligned[1:])]
            if ratio
            else c._scaled_vals(*aligned)
        )
        x, a, b = ([v[p] for p in ps] for v in values)
        if not informative(x) or not independent(a, b):
            continue
        for sign in (1,) if ratio else (-1, 1):
            if ratio:
                if any(abs(w) <= c.EPS for w in b):
                    continue
                y = [v / abs(w) for v, w in zip(a, b, strict=True)]
            else:
                if sum(sign * w > c.NOISE for w in b) > len(b) * c.SIGN_SHARE:
                    continue
                y = [v + sign * w for v, w in zip(a, b, strict=True)]
            gap = max(abs(u - v) for u, v in zip(x, y, strict=True))
            if nearest is None or gap < nearest:
                nearest = gap
            if any(abs(u - v) > c.tolerance(u, v) for u, v in zip(x, y, strict=True)):
                continue
            signature = (
                tuple(ps),
                tuple(x),
                tuple(a),
                tuple(abs(w) if ratio else sign * w for w in b),
            )
            rank = (
                len({(r["sheet"], r["block"]) for r in recs}),
                len({r["sheet"] for r in recs}),
                -sum(
                    (r["sheet"], r["row"]) in c._precedent_rows(book.model, recs[0], 1)
                    for r in recs[1:]
                ),
            )
            if signature not in hits or rank < hits[signature][0]:
                hits[signature] = rank, matches, aligned, ps, x, y, sign
    if len(hits) != 1:
        _log(result.code, "identity", "unproven", f"solutions={len(hits)}")
        if disputed:
            result.gaps.append("недостаточно доказательств для спорной роли")
        if len(hits) > 1:
            result.detail += " Несколько разных наборов сходятся, выбор неоднозначен."
        elif nearest is not None:
            merge(result, c.PARTIAL, f"Ближайший набор, максимальная разница {nearest:.6g}.")
        return
    _, matches, recs, ps, x, y, sign = next(iter(hits.values()))
    first = [c._addr(r, ps[0]) for r in recs]
    note = (
        f"Строки подобраны по равенству {first[0]} "
        f"= {first[1]} {'+' if sign == 1 else '-'} {first[2]} за {len(ps)} пер."
    )
    if ratio:
        note = f"Строки подобраны по равенству {first[0]} = {first[1]} / |{first[2]}| ({len(ps)})"
    twins = [
        c._addr(m.rec, ps[0])
        for m in book.pool[codes[1]][:6]
        if m.rec["sheet"] == recs[0]["sheet"]
        and all(m.rec["vals"].get(p, (None,))[0] == recs[1]["vals"][p][0] for p in ps)
    ]
    if len(twins) > 1:
        note += " Равнозначные строки " + ", ".join(twins) + "."
    # Отдельная форма может ссылаться на эту же строку с явным делителем.
    # Не сопоставляем рубли, тысячи и миллионы как числа одного масштаба.
    proven_copy = None
    if not ratio and codes[1] in used and result.status != c.BROKEN:
        source = used[codes[1]].rec
        sh = book.model.by_name[source["sheet"]]
        converted = []
        for p in ps:
            if p not in source["cells"] or p not in recs[1]["cells"]:
                break
            formula = (sh.formula(*source["cells"][p]) or "").replace("$", "").replace("'", "")
            addr = c._addr(recs[1], p)
            divisor = re.fullmatch("=" + re.escape(addr) + r"/(1000|1000000|1000000000)", formula)
            if not divisor or source["vals"][p][0] is None:
                break
            if not math.isclose(source["vals"][p][0] * int(divisor[1]), recs[1]["vals"][p][0]):
                break
            converted.append(divisor[1])
        if len(converted) == len(ps) and len(set(converted)) == 1:
            proven_copy = codes[1]
            note += f" Исходная строка {c._addr(source, ps[0])} делит показатель на {converted[0]}."
            # Прежняя сверка смешала разные масштабы и не является доказательством.
            for side in series.values():
                side.clear()
            result.status, result.detail = c.NO_DATA, ""
    disagree = []
    for role, m in zip(codes, matches, strict=True):
        old = canon.get(role)
        if not old or old.key == m.key or old.confidence == "LOW" or role == proven_copy:
            continue
        aligned, common, _ = c._align(old.rec, m.rec)
        if not common:
            continue
        a, b = c._scaled_vals(*aligned)
        allowed = {p: c.tolerance(a[p], b[p]) for p in common}
        for p in common:
            c.match(p, abs(a[p]), abs(b[p]), allowed[p],
                    c.cells_of(aligned[0], p) + c.cells_of(aligned[1], p),
                    c._common_scale(*aligned))
        if any(abs(abs(a[p]) - abs(b[p])) > allowed[p] for p in common):
            disagree.append(
                f"основная строка «{_name(old.key)}» ({c._addr(old.rec, common[0])}) расходится "
                f"с подобранной «{_name(m.key)}» ({c._addr(m.rec, common[0])})"
            )
    rows = [m.key for m in matches] + [m.key for m in canon.values()]
    bad = result.status == c.BROKEN or any(
        abs(pt["value"]) > c.NOISE for pt in series["gap"].values()
    )
    prefix = "Подбор / " if series["gap"] else ""
    for p, u, v in zip(ps, x, y, strict=True):
        refs = [r.get("origins", {}).get(p) or [c._addr(r, p)] for r in recs]
        compare(
            series,
            prefix + p,
            u,
            v,
            refs[0],
            refs[1] + refs[2],
            unit="x" if ratio else recs[0]["units"],
            scale=1 if ratio else c._common_scale(*recs) or c._scale_of(recs[0]),
            recs=() if ratio else recs,
        )
        if ratio:
            series["ratio"][prefix + p] = series["right"][prefix + p]
    _log(result.code, "identity", "matched", f"original_broken={bad} disagree={len(disagree)}")
    if bad:
        original = ", ".join(
            c._addr(m.rec, ps[0]) for m in canon.values() if ps[0] in m.rec["vals"]
        )
        merge(result, c.SIGNAL, f"{note} Исходные строки {original}.", rows, disagree)
        return
    for role, m in zip(codes, matches, strict=True):
        used[role] = replace(m, source="identity", confidence="HIGH")
    log.info("finance check=%s step=identity outcome=role_raised reason=equality", result.code)
    merge(result, c.OK, note, rows, disagree)


def _name(key):
    return key.split("!", 1)[-1]


def _amount_at(model, rec, p):
    """Значение периода: пустая ячейка без формулы - ноль, формула без значения - None."""
    if p not in rec["cells"]:
        return None
    value = rec["vals"].get(p, (None,))[0]
    if value is not None:
        return value
    row, col = rec["cells"][p]
    sh = model.by_name[rec["sheet"]]
    stored = sh._map.get((row, col))
    if stored and stored[0]:
        sh.val(row, col)
        return None
    return 0.0


def _periods(model, rec):
    sh = model.by_name[rec["sheet"]]
    values = c._vals(rec)
    return [p for p, pos in rec["cells"].items() if p in values or sh.formula(*pos)]


def _carried(model, sheet, part, end):
    """Строка берёт остаток end из предыдущего столбца - это остаток на начало."""
    sh = model.by_name[sheet]
    seen = []
    for row, col in part["cells"].values():
        if formula := sh.formula(row, col):
            link = signed_refs(formula, sheet) or []
            seen.append(
                len(link) == 1
                and link[0][:3] == (1, sheet, end["row"])
                and link[0][3] < col
            )
    return bool(seen) and 2 * sum(seen) > len(seen)


def _rated(book, sheet, rows):
    """Строки листа, считающиеся из этих остатков умножением на ставку."""
    sh = book.model.by_name[sheet]
    if ("products", sheet) not in book.graphs:
        book.graphs["products", sheet] = [
            (
                row,
                col,
                formula,
                [
                    (m[1] or m[2] or sheet, *_coords(m[3]))
                    for m in _REF.finditer(formula.replace("$", ""))
                ],
            )
            for row, col, formula, _ in sh.cells
            if formula and "*" in formula
        ]
    found = []
    for row, col, formula, cells in book.graphs["products", sheet]:
        if row in rows:
            continue
        if not any(name == sheet and r in rows and at == col for name, r, at in cells):
            continue
        # Ставка обычно лежит на листе предпосылок: значение читается с её листа.
        others = [
            book.model.by_name[name]._map.get((r, at), (None, 0))[1]
            for name, r, at in cells
            if (name != sheet or r not in rows) and name in book.model.by_name
        ]
        if any(isinstance(x, (int, float)) and 0 < x <= 1 for x in others) or re.search(
            r"\*\s*0?\.\d|\d%", formula
        ):
            found.append(row)
    return found


def _parts(book, end, by_row):
    """Составляющие остатка по его же формуле: ((ключ, строка), ...) или причина."""
    name = end["sheet"]
    sh = book.model.by_name[name]
    reason = "остаток введён числами, формулы нет"
    # Самая полная формула первой: к концу ряда добавку (капитализацию стройки)
    # из формулы убирают. Неполной считается та, где убранная строка пуста.
    written = {p: sh.formula(*at) for p, at in end["cells"].items()}
    reads = {p: {(t[1], t[2]) for t in signed_refs(f, name) or ()} for p, f in written.items() if f}
    # То, что читает большинство формул, - обязательный состав: одна испорченная
    # формула не должна объявить лишними все верные.
    common = {x for v in reads.values() for x in v}
    common = {x for x in common if 2 * sum(x in v for v in reads.values()) > len(reads)}

    def stray(p):
        """Формула читает строку, числа которой в другом периоде в остаток не вошли."""
        return any(
            sh._map.get((row, end["cells"][q][1]), (None, None))[1]
            for q in reads
            for sheet, row in reads[p] - reads[q]
            if sheet == name
        )

    def rank(p):
        return not common <= reads[p], stray(p), -len(reads[p])

    for p in sorted(reversed(list(reads)), key=rank):
        formula = written[p]
        reason = "формула остатка не разобрана"
        if not re.fullmatch(r"=?(?:SUM\()?[A-Z0-9$()+: -]+", formula) or "!" in formula:
            continue
        terms = signed_refs(formula, name)
        column = end["cells"][p][1]
        # Итог года копирует остаток квартала: состав виден по формуле периода.
        if terms is None or len(terms) < 2 or any(t[1] != name or t[3] != column for t in terms):
            continue
        parts = [by_row.get((name, t[2])) for t in terms]
        if not all(parts):
            return None, "формула остатка берёт ячейки вне строк книги"
        # Знак движения берётся из формулы самого остатка.
        parts = [(k, dict(r, sign=t[0])) for (k, r), t in zip(parts, terms, strict=True)]
        carried = [x for x in parts if _carried(book.model, name, x[1], end)]
        if carried:
            parts.sort(key=lambda x: x is not carried[0])
        else:
            labels = " ".join(r["primary"] for _, r in parts)
            if not _REPAY.search(labels) or not _DEBT.search(labels + " " + end["primary"]):
                return None, "в формуле остатка нет погашения долга"
            if not _OPEN.search(parts[0][1]["primary"]):
                return None, "первое слагаемое не похоже на остаток на начало"
        if c._currency_conflict(end, *(r for _, r in parts)):
            return None, "в графике разные валюты"
        return parts, ""
    return None, reason


_COLUMN = re.compile(r"(?<![A-Za-z])\$?([A-Z]{1,3})(?=\$?\d)")


def _terms(formula):
    """Ссылки формулы со знаком, с которым они входят; None - не сложение."""
    body = formula.replace("$", "").lstrip("=")
    bare = re.sub(r"(?i)\b(?:IF|SUM|ABS)\(", "(", _REF.sub("0", body))
    if re.search(r"[*/^&]|[A-Za-zА-Яа-я_]\w*\(", bare):
        return None
    found, signs, sign = [], [1], 1
    for m in re.finditer(_REF.pattern + r"|[()+\-,;=<>]", body):
        token = m[0]
        if token == "(":
            signs.append(signs[-1] * sign)
            sign = 1
        elif token == ")":
            signs = signs[:-1] or [1]
        elif token == "-":
            sign = -sign
        elif token in "+,;=<>":
            sign = 1
        else:
            found.append((m, signs[-1] * sign))
            sign = 1
    return found


# Что обязана называть подпись или блок, чтобы строка годилась для роли.
_SUBJECTS = {
    "DEBT": re.compile(
        r"долг|кредит(?!ор)|за[йе]м|займ|облигац|обязательств|лизинг|осз|"
        r"debt|loan|borrow|bond|facility",
        re.I,
    ),
    "CASH": re.compile(r"денежн|денег|касс|cash|ден\. ?средств", re.I),
}


# Таблица «затраты / источники»: одна сумма на весь проект, а не ряд по периодам.
_SOURCES = re.compile(
    r"источники.{0,20}финансир|затраты\W+источники|структура финансирования|"
    r"sources\W+(?:and\W+)?uses",
    re.I,
)


def _one_off(rec):
    return len(c._vals(rec)) == 1 and any(_SOURCES.search(t) for t in rec.get("path") or ())


def _block_rows(book, rec):
    """Строки того же блока с теми же заголовками."""
    place = rec["sheet"], rec.get("block"), rec.get("path")
    return sorted(
        (
            r
            for r in book.idx.values()
            if (r["sheet"], r.get("block"), r.get("path")) == place
        ),
        key=lambda r: r["row"],
    )


def _accrual(book, sheet, rows):
    """(строки начислений на эти остатки, входит ли хоть одна в проценты книги). Считается
    только вход слагаемым: вычтенное из процентов - доход по депозиту или выданному займу."""
    rated = _rated(book, sheet, rows)
    into, members, _, mirrors = _carries(book)
    recs = {(r["sheet"], r["row"]): r for r in book.idx.values()}

    def one_way(total):
        # Слагаемые разных знаков: что здесь расход, а что доход, по числам не различить.
        sums = (sum(c._vals(recs[n]).values()) for n in members[total] if n in recs)
        if len({x > 0 for x in sums if x}) < 2:
            return True
        _log("-", "schedules", "rejected", "mixed_sign_accrual")
        return False

    reached = {(sheet, r) for r in rated}
    for _ in range(2):
        reached |= {t for node in reached for t in into.get(node, ()) if one_way(t)} | {
            copy for copy, of in mirrors.items() if of & reached
        }
    named = [(m.rec["sheet"], m.rec["row"]) for m in book.candidates.get("INTEREST") or []]
    goal = set(named[:1])
    # Взятая строка бывает процентами одного кредита: годится и строка процентов над ней.
    goal |= {t for node in goal for t in into.get(node, ()) if t in named}
    return rated, bool(reached & goal)


def _confirmed(book, family, rec, debts):
    """(годится ли строка, название её блока). Общая подпись («Остаток на конец
    периода») роль не называет: это делает блок - формулами или заголовком."""
    subject = _SUBJECTS[family]
    titles = [t for t in rec.get("path") or () if t.casefold() != rec["primary"].casefold()]
    title = " ".join((titles[-1] if titles else rec["sheet"]).split())
    if subject.search(rec["primary"]):
        return True, title
    if family == "DEBT":
        rows = _block_rows(book, rec)
        end = next(
            (r for r in rows if r["row"] >= rec["row"] and _CLOSE.search(r["primary"])), rec
        )
        block = {(rec["sheet"], r["row"]) for r in rows if r["row"] <= end["row"]}
        # Тот же ход по формулам, что отличает долговой блок от неденежного.
        destination = _destination(book, end, block, debts - block)
        if destination:
            return destination == "debt", title
        # На остаток начисляют ставку и начисление идёт в проценты книги - это долг.
        if _accrual(book, rec["sheet"], {r for _, r in block})[1]:
            _log("-", "roles", "accepted", "accrual_in_interest")
            return True, title
    return any(subject.search(t) for t in titles or [rec["sheet"]]), title


def _proven_total(book, ends):
    """Строка долга, равная сумме остатков графиков во всех общих периодах."""
    total = {}
    for end in ends:
        for p, v in c._vals(end).items():
            total[p] = total.get(p, 0) + v
    found = []
    for key, rec in book.idx.items():
        if not _SUBJECTS["DEBT"].search(rec["primary"]) or rec["time_semantics"] not in (
            "EOP",
            "BALANCE",
        ):
            continue
        if any((rec["sheet"], rec["row"]) == (e["sheet"], e["row"]) for e in ends):
            continue
        values = c._vals(rec)
        common = [p for p in values if p in total]
        scale = c._scale_of(rec) if len({unit_scale(e.get("units")) for e in ends}) > 1 else 1
        if (
            len({round(total[p], 2) for p in common if abs(total[p]) > c.NOISE}) >= 2
            and len(common) == len(total)
            and all(
                abs(abs(values[p]) * scale - abs(total[p])) <= c.tolerance(total[p], values[p])
                for p in common
            )
        ):
            found.append((rec["time_semantics"] != "EOP", not rec["units"], key, rec))
    return min(found, key=lambda x: x[:3])[2:] if found else None


def confirm_blocks(book):
    """Убирает из кандидатов долга и денег строки, чей блок о другом."""
    book.rejected = {}
    found, _, _ = schedules(book)
    ends = [end for (_, end), _, _ in found]
    debts = {(e["sheet"], e["row"]) for e in ends}
    verdicts = {}

    members = set()

    def verdict(family, rec):
        key = family, rec["sheet"], rec["row"]
        if key not in verdicts:
            verdicts[key] = _confirmed(book, family, rec, debts)
        if family == "DEBT" and (rec["sheet"], rec["row"]) in members:
            return True, verdicts[key][1]
        return verdicts[key]

    proven = book.graphs["proven"]
    ends = [e for e in ends if (e["sheet"], e["row"]) in proven or verdict("DEBT", e)[0]]
    debts = {(e["sheet"], e["row"]) for e in ends}
    members |= {
        (r["sheet"], r["row"])
        for (_, end), parts, _ in found
        if (end["sheet"], end["row"]) in debts
        for r in [end, *(p for _, p in parts)]
    }
    verdicts.clear()
    for role, matches in list(book.candidates.items()):
        kept = [m for m in matches if not _one_off(m.rec)]
        if len(kept) < len(matches):
            book.candidates[role] = kept
            book.pool[role] = [m for m in book.pool.get(role, []) if not _one_off(m.rec)]
            if not kept or kept[0].key != matches[0].key:
                first = matches[0].rec
                book.rejected[role] = (
                    f"Строка «{first['primary']}» ({first['sheet']}, стр. {first['row']}) не "
                    "принята: это разовая сумма из таблицы источников финансирования, а не ряд."
                )
                _log(role, "roles", "rejected", "one_off_sources")
    for role in ("DEBT_EOP", "DEBT_BOP", "DEBT_DRAW", "DEBT_REPAY", "CASH_EOP", "CASH_BOP"):
        family = role.split("_")[0]
        matches = book.candidates.get(role) or []
        if role in book.pool:
            book.pool[role] = [m for m in book.pool[role] if verdict(family, m.rec)[0]]
        kept = [m for m in matches if verdict(family, m.rec)[0]]
        if len(kept) == len(matches):
            continue
        book.candidates[role] = kept
        if not matches or (kept and kept[0].key == matches[0].key):
            continue
        # Выбранная по умолчанию строка отклонена: молча не берём следующую,
        # если это один транш из нескольких.
        first = matches[0]
        _, title = verdict(family, first.rec)
        total = _proven_total(book, ends) if role == "DEBT_EOP" and len(ends) > 1 else None
        word = "долге" if family == "DEBT" else "деньгах"
        refused = (
            f"Строка «{first.rec['primary']}» ({first.rec['sheet']}, стр. "
            f"{first.rec['row']}) не принята: блок «{title[:80]}» не о {word}."
        )
        if total:
            key, rec = total
            book.candidates[role] = [
                RoleMatch(role, key, first.score, "MEDIUM", ["сумма графиков долга"], rec)
            ] + [replace(m, confidence="LOW") for m in kept if m.key != key]
            book.pool[role] = list(book.candidates[role])
            book.rejected[role] = f"{refused} Взята строка «{rec['primary']}»."
            _log(role, "roles", "replaced", "block_not_confirmed")
            continue
        if len(ends) > 1 and kept and (kept[0].rec["sheet"], kept[0].rec["row"]) in debts:
            book.candidates[role] = []
            book.pool[role] = []
        if book.candidates[role]:
            taken = book.candidates[role][0].rec
            where = f"{taken['sheet']}, стр. {taken['row']}"
            refused += f" Взята строка «{taken['primary']}» ({where})."
        book.rejected[role] = refused
        _log(role, "roles", "rejected", "block_not_confirmed")
    # Роли изменились - разбор графиков, который на них смотрел, повторяется.
    book.graphs.pop("schedules", None)


def _carries(book):
    """Куда переносится значение строки: {строка: {строки, где она слагаемое}},
    обратные связи и строки, читающие её любой формулой."""
    if "carries" in book.graphs:
        return book.graphs["carries"]
    model, into, members, readers, mirrors = book.model, {}, {}, {}, {}
    seen = set()
    for sh in model.sheets:
        for row, col, formula, _ in sh.cells:
            if not formula:
                continue
            here = (sh.name, row)
            # Растянутая по периодам формула даёт одни и те же связи строк.
            shape = here, _COLUMN.sub(lambda m, col=col: str((_col_idx(m[1]) or 0) - col), formula)
            if shape in seen:
                continue
            seen.add(shape)
            # Диапазоны не разворачиваем по ячейкам: нужны только строки.
            for m in _REF.finditer(formula.replace("$", "")):
                name = m[1] or m[2] or sh.name
                (first, left), (last, right) = _coords(m[3]), _coords(m[4] or m[3])
                if (last - first + 1) * (right - left + 1) > 200:
                    continue
                if name != sh.name or left <= col <= right:
                    for i in range(first, last + 1):
                        readers.setdefault((name, i), set()).add(here)
            # «=-Debt!C5» - та же сумма с обратным знаком (отток в ДДС), а не вычитание.
            body = formula.replace("$", "").lstrip("=")
            link = _REF.fullmatch(body[1:]) if body.startswith("-") else None
            if link and not link[4]:
                name, (at, column) = link[1] or link[2] or sh.name, _coords(link[3])
                if name != sh.name or column == col:
                    mirrors.setdefault(here, set()).add((name, at))
            for m, sign in _terms(formula) or ():
                name = m[1] or m[2] or sh.name
                (first, left), (last, right) = _coords(m[3]), _coords(m[4] or m[3])
                # На своём листе перенос - только внутри того же периода.
                carried = name != sh.name or (left, right) == (col, col)
                if sign < 0 or last - first > 200 or not carried:
                    continue
                for i in range(first, last + 1):
                    into.setdefault((name, i), set()).add(here)
                    members.setdefault(here, set()).add((name, i))
    book.graphs["carries"] = into, members, readers, mirrors
    return into, members, readers, mirrors


def _feeds(book, start, goal, depth=4):
    """Значение строки по ссылкам (и со знаком минус) доходит до одной из строк goal."""
    readers = _carries(book)[2]
    rows = {start}
    for _ in range(depth):
        rows |= {nxt for node in rows for nxt in readers.get(node, ())}
        if rows & goal:
            return True
    return bool(rows & goal)


def _destination(book, end, block, debts):
    """«debt», «assets» или None - куда по формулам уходит остаток блока."""
    into, members, readers, _ = _carries(book)
    start = (end["sheet"], end["row"])

    def rows(role, limit=1):
        found = book.candidates.get(role) or []
        return {(m.rec["sheet"], m.rec["row"]) for m in found[:limit]}

    liabilities = rows("LIABILITIES", None)
    # Итогом долга считается только строка, чья подпись сама называет долг.
    named = {
        (m.rec["sheet"], m.rec["row"])
        for m in (book.candidates.get("DEBT_EOP") or [])[:1]
        if _SUBJECTS["DEBT"].search(m.rec["primary"])
    }
    targets = (liabilities | named | debts) - block
    seen, queue = {start}, [(start, 0)]
    assets = False
    interest = rows("INTEREST")
    if readers.get(start, set()) & interest:
        return "debt"
    while queue:
        node, depth = queue.pop(0)
        # Сложение вместе с разобранным графиком долга - тоже долг.
        if node != start and (node in targets or members.get(node, set()) & debts):
            return "debt"
        assets = assets or node in rows("ASSETS", None)
        if depth < 8:
            for nxt in into.get(node, set()) - seen - block:
                seen.add(nxt)
                queue.append((nxt, depth + 1))
    return "assets" if assets else None


def schedules(book):
    """Графики долга и отдельно те, что похожи на график, но не разобраны."""
    if "schedules" not in book.graphs:
        book.graphs["schedules"] = _schedules(book)
    return book.graphs["schedules"]


def _schedules(book):
    by_row = {(r["sheet"], r["row"]): (k, r) for k, r in book.idx.items()}
    found, skipped, unparsed, structural = [], [], [], []
    for key, end in book.idx.items():
        if _ACCRUED.search(end["primary"]):
            continue
        named = _CLOSE.search(end["primary"])
        parts, reason = _parts(book, end, by_row)
        if parts and _carried(book.model, end["sheet"], parts[0][1], end):
            # Начало следующего периода = конец прошлого: это график, как бы он
            # ни назывался. Долг он или деньги - решается ниже.
            labelled = bool(
                named
                and _OPEN.search(parts[0][1]["primary"])
                and _REPAY.search(" ".join(r["primary"] for _, r in parts))
                and _DEBT.search(" ".join(r["primary"] for _, r in parts) + end["primary"])
            )
            structural.append(((key, end), parts, by_row, labelled))
            continue
        if parts:
            found.append(((key, end), parts, by_row))
            continue
        if not named:
            continue
        # Любой неразобранный блок «начало ... конец», кроме денег, называется:
        # по словам подписи нельзя доказать, что это не долг.
        above = [
            (row, r)
            for (sheet, row), (_, r) in by_row.items()
            if sheet == end["sheet"] and row < end["row"] and r["block"] == end["block"]
        ]
        closed = max((row for row, r in above if _CLOSE.search(r["primary"])), default=0)
        opening = [r for row, r in above if row > closed and _OPEN.search(r["primary"])]
        if not opening or any(_CASH.search(r["primary"]) for r in (end, *opening)):
            continue
        first = min(r["row"] for r in opening)
        block = {(end["sheet"], i) for i in range(first, end["row"] + 1)}
        unparsed.append((key, end, block, reason))
    debts = {(end["sheet"], end["row"]) for (_, end), _, _ in found}
    debts |= {
        (end["sheet"], end["row"])
        for (_, end), _, _, labelled in structural
        if labelled or _SUBJECTS["DEBT"].search(end["primary"])
    }
    profit = {
        (m.rec["sheet"], m.rec["row"]) for m in (book.candidates.get("NET_INCOME") or [])[:1]
    }
    proven = book.graphs["proven"] = set()
    for item in structural:
        (_, end), parts, _, labelled = item
        name = end["sheet"]
        labels = " ".join(r["primary"] for _, r in parts) + " " + end["primary"]
        block = {(name, end["row"]), *((name, r["row"]) for _, r in parts)}
        carries = _carries(book)[1]
        earned = any(carries.get((name, r["row"]), set()) & profit for _, r in parts)
        if labelled:
            found.append(item[:3])
            continue
        # Слово долга в самом остатке и связь по формулам важнее слов в потоках.
        said = (name, end["row"]) in debts or _destination(book, end, block, debts) == "debt"
        if _CASH.search(end["primary"]):
            _log("-", "schedules", "excluded", "cash_balance")
            continue
        if not said and (_CASH.search(labels) or earned):
            reason = "в движении деньги или прибыль, а связи с долгом по формулам нет"
            skipped.append((item[0][0], reason))
            _log("-", "schedules", "excluded", "cash_or_profit_flow")
            continue
        if (name, end["row"]) not in debts:
            # Без слова о долге: на остаток начисляют ставку, и либо начисление идёт
            # в проценты книги, либо сам остаток уходит в долг.
            rated, paid = _accrual(book, name, {r for _, r in block})
            if not paid and (not rated or _destination(book, end, block, debts) != "debt"):
                _log("-", "schedules", "excluded", "no_debt_link")
                # Со ставкой это может быть кредит; без неё - не график долга.
                if rated:
                    skipped.append((item[0][0], "связи с долгом по формулам нет"))
                _log("-", "schedules", "excluded", "not_debt")
                continue
        elif _destination(book, end, block, debts - block) == "assets":
            _log("-", "schedules", "excluded", "feeds_assets")
            continue
        # Долг доказан формулами или подписью самого остатка: заголовок блока не нужен.
        proven.add((name, end["row"]))
        found.append(item[:3])
    found.sort(key=lambda x: (x[0][1]["sheet"], x[0][1]["row"]))
    debts = {(end["sheet"], end["row"]) for (_, end), _, _ in found}
    assets = set()
    for key, end, block, reason in unparsed:
        if _destination(book, end, block, debts) == "assets":
            _log("-", "schedules", "excluded", "feeds_assets")
            assets.add((end["sheet"], end["row"]))
            continue
        skipped.append((key, reason))
    return found, skipped, assets


def _interest_row(end, parts, by_row, book=None):
    """Строка процентов в границах блока: от остатка на начало до следующего графика."""
    name = end["sheet"]
    opening = parts[0][1]["row"]
    following = min(
        (
            row
            for (sheet, row), (_, r) in by_row.items()
            if sheet == name
            and row > end["row"]
            and _OPEN.search(r["primary"])
            and not _ACCRUED.search(r["primary"])
        ),
        default=math.inf,
    )
    taken = {end["row"], *(r["row"] for _, r in parts)}
    inside = [
        (row, pair)
        for (sheet, row), pair in by_row.items()
        if sheet == name and opening < row < following and row not in taken
    ]
    rows = [(row, pair) for row, pair in inside if _INTEREST.search(pair[1]["primary"])]
    if not rows and book is not None:
        # Подпись другая - проценты узнаются по расчёту: остаток умножен на ставку.
        rated = set(_rated(book, name, taken))
        rows = [(row, pair) for row, pair in inside if row in rated]
    after = sorted(x for x in rows if x[0] > end["row"]) or sorted(rows)
    return after[0][1] if after else None


def _periodic(rec):
    """Накопительный итог с начала года -> значения за период. Период, у которого
    нет предыдущего внутри года, выпадает: вычесть нечего."""
    if rec.get("time_semantics") != "CUMULATIVE":
        return rec
    vals = {}
    for p, cell in rec["vals"].items():
        label = re.fullmatch(r"(\d{4}) ([QMH])(\d+)", p)
        if not label:
            # Годовая подпись уже итог за период.
            vals[p] = cell
            continue
        year, kind, n = label[1], label[2], int(label[3])
        before = rec["vals"].get(f"{year} {kind}{n - 1}", (None,))[0] if n > 1 else 0.0
        if cell[0] is not None and before is not None:
            vals[p] = (cell[0] - before, *cell[1:])
    return dict(rec, vals=vals)


def _stated_rate(model, refs, own, amount, bases, divisors, label, cells, base=None):
    """Ставка из отдельной строки, на которую ссылается сама формула:
    сумма = база * ставка - сверка с независимым входом, а не формулы с собой."""
    for ref in refs:
        sheet, cell = ref.rsplit("!", 1)
        row, col = _coords(cell)
        if (sheet, row) in own or sheet not in model.by_name:
            continue
        value = model.by_name[sheet]._map.get((row, col), (None, None))[1]
        if isinstance(value, (int, float)) and abs(value) <= 1:
            fits = [
                x
                for x in (abs(taken * value) / d for taken in bases if taken for d in divisors)
                if math.isclose(abs(amount), x, rel_tol=1e-3, abs_tol=1e-6)
            ]
            if fits:
                near = min(fits, key=lambda x: abs(abs(amount) - x))
                # Тот же допуск, что у isclose. cells и base - строки и шкала суммы.
                allowed = max(1e-3 * max(abs(amount), near), 1e-6)
                c.match(label, abs(amount), near, allowed, cells, base)
                return True
    return False


_BASES = (
    ("на средний остаток", lambda start, finish: (start + finish) / 2),
    ("на остаток на начало", lambda start, finish: start),
    ("на остаток на конец", lambda start, finish: finish),
)


def _rate_base(samples, k):
    """Под какую базу ставка графика постоянна. samples: (период, проценты,
    остаток на начало, на конец). Возвращает (ставка, основная база, {период: (база,
    ставка)}, периоды вне ставки); ставка None - ни под какую базу не постоянна."""
    rates = {
        p: {name: abs(amount / of(start, finish)) * k for name, of in _BASES if of(start, finish)}
        for p, amount, start, finish in samples
    }
    level, count, main = None, 0, _BASES[0][0]
    for value in (v for by in rates.values() for v in by.values()):
        if not 0 < value <= c.MAX_PLAUSIBLE_RATE:
            continue
        near = 1e-3 * value
        fits = {p: [n for n, v in by.items() if abs(v - value) <= near] for p, by in rates.items()}
        hits = Counter(n for names in fits.values() for n in names)
        found = sum(bool(names) for names in fits.values())
        best = max(hits, key=hits.get)
        if (found, hits[best]) > (count, hits[main] if level else 0):
            level, count, main = value, found, best
    paid = sum(amount != 0 for _, amount, _, _ in samples)
    if count < 2 or 3 * count < 2 * paid:
        level, main = None, _BASES[0][0]
    chosen, off, lone = {}, [], []
    amounts = {p: amount for p, amount, _, _ in samples}
    for p, by in rates.items():
        same = [n for n, v in by.items() if level and abs(v - level) <= 1e-3 * level]
        name = main if main in same or not same else same[0]
        if name in by:
            chosen[p] = name, by[name]
        # Нулевые проценты при долге - льгота, а не чужая ставка.
        if not amounts[p]:
            continue
        if not by or level and not same and main not in by:
            lone.append(p)
        elif level and not same:
            off.append(p)
    return level, main, chosen, off, lone


def tax_proof(book, result, series):
    """Ставка в пределах 0-100% - ещё не сверка. «ПРОВЕРЕНО» только когда налог
    каждого периода равен прибыли до налога на ставку из отдельной строки."""
    proven, total = 0, 0
    for p in series["gap"]:
        left, right = series["left"][p], series["right"][p]
        if not left["value"]:
            continue
        total += 1
        if len(left["cells"]) != 1:
            continue
        name, cell = source_cell(book.model, left["cells"][0]).rsplit("!", 1)
        row, col = _coords(cell)
        formula = (book.model.by_name[name].formula(row, col) or "").replace("$", "")
        refs = [
            f"{(m[1] or m[2] or name)}!{m[3]}" for m in _REF.finditer(formula) if not m[4]
        ]
        proven += _stated_rate(
            book.model, refs, {(name, row)}, left["value"], (right["value"],), (1,),
            p, series["gap"][p]["cells"], left["scale"],
        )
    _log(result.code, "tax_rate", "checked", f"proven={proven} periods={total}")
    if total and proven == total:
        result.detail += " Налог каждого периода равен прибыли до налога на ставку из модели."
        return
    result.status = c.CALC
    result.detail += (
        f" Ставка расчётная: отдельной ставкой подтверждено {proven} из {total} периодов."
    )


def _totals(series, label, total, recs, absolute=False):
    """Сумма графиков против основной строки по общим периодам: (текст, пропуск)."""
    cumulative = total.get("time_semantics") == "CUMULATIVE"
    recs = [_periodic(total), *recs]
    if c._currency_conflict(*recs):
        return "", f"сумма графиков не сверена с «{label}»: разные валюты"
    aligned, common, _ = c._align(*recs)
    if not common:
        return "", f"сумма графиков не сверена с «{label}»: нет общих периодов"
    values = c._scaled_vals(*aligned)
    scale = c._common_scale(*aligned) or c._scale_of(total)
    differ = {}
    for p in common:
        whole = values[0][p]
        parts = sum(v.get(p, 0.0) for v in values[1:])
        if absolute:
            whole, parts = abs(whole), abs(parts)
        allowed = c.tolerance(whole, parts)
        have = [r for r, v in zip(aligned, values, strict=True) if p in v]
        cells = [x for r in have for x in c.cells_of(r, p)]
        c.match(p, whole, parts, allowed, cells, c._common_scale(*aligned))
        if abs(whole - parts) > allowed:
            differ[p] = whole - parts
    if not differ:
        return (
            f"Сумма по графикам совпадает со строкой «{label}» за {len(common)} периодов.",
            "",
        )
    for p, delta in differ.items():
        if absolute or cumulative:
            continue
        cells = [aligned[0].get("origins", {}).get(p) or [c._addr(aligned[0], p)]]
        for r, v in zip(aligned[1:], values[1:], strict=True):
            if p in v:
                cells.append(r.get("origins", {}).get(p) or [c._addr(r, p)])
        compare(
            series,
            "Сумма графиков / " + p,
            values[0][p],
            values[0][p] - delta,
            cells[0],
            [x for group in cells[1:] for x in group],
            total["units"],
            scale,
            aligned,
        )
    p = max(differ, key=lambda p: abs(differ[p]))
    gap = (
        f"сумма графиков расходится со строкой «{label}» в {len(differ)} периодах из "
        f"{len(common)}, сильнее всего на {differ[p]:,.2f} в {p}: возможно, есть долг "
        f"(проценты) вне графиков"
    )
    return "", gap


def _independent_total(model, total, ends):
    """Хотя бы в одном периоде итог долга не считается из остатков самих графиков."""
    for p in total["vals"]:
        cells = {c._addr(e, p) for e in ends if p in e["cells"]}
        if cells and total["vals"][p][0] is not None:
            if not _derived(model, c._addr(total, p), cells)[1]:
                return True
    return False


def _drop_repeats(series, local):
    """Сошедшуюся точку основной строки, чьи ячейки уже сверены по графикам, не
    повторяем. Расхождения и ячейки вне графиков остаются."""
    covered = {x for side in local.values() for p in side.values() for x in p["cells"]}
    for key in list(series["left"]):
        left, right = series["left"][key], series["right"].get(key)
        cells = set(left["cells"]) | set(right["cells"] if right else ())
        gap = series["gap"].get(key)
        if cells <= covered and (not gap or abs(gap["value"]) <= c.NOISE):
            for side in series.values():
                side.pop(key, None)


def debt(book, used, result, series):
    code = result.code
    if any(m.source == "override" for m in used.values()):
        _log(code, "schedules", "skipped", "override")
        return
    found, skipped, not_debt = schedules(book)
    gaps = [f"график «{_name(k)}» не разобран: {why}" for k, why in skipped]
    bad, rows, notes, open_debt = [], [], [], []
    count, proven, active = 0, 0, 0
    lost = {"periods": 0, "formulas": 0, "base": 0, "typed": 0, "unread": 0, "interest": 0}
    stray, broken_rate = [], []
    local = {side: {} for side in series}
    interest_recs = []
    for (key, end), parts, by_row in found:
        name = end["sheet"]
        model = book.model
        sh = model.by_name[name]
        bop = parts[0][1]
        periods = _periods(model, end)
        scale = c._scale_of(end)
        extra = []

        def state(p, end=end, parts=parts, model=model):
            """Конец периода, его расчёт по движению и ячейки расчёта."""
            values = [_amount_at(model, r, p) for _, r in parts]
            value = _amount_at(model, end, p)
            if value is None or any(v is None for v in values):
                return None
            expected = values[0] + sum(
                -abs(v) if _REPAY.search(r["primary"]) else r.get("sign", 1) * v
                for v, (_, r) in zip(values[1:], parts[1:], strict=True)
            )
            cells = [c._addr(r, p) for _, r in parts if r["vals"].get(p, (None,))[0] is not None]
            return value, expected, cells or [c._addr(parts[0][1], p)]

        if code == "I10":
            pair = _interest_row(end, parts, by_row, book)
            if not pair:
                gaps.append(f"у графика «{_name(key)}» нет строки процентов")
                continue
            ik, ir = pair
            extra.append(ik)
            interest_recs.append(ir)
            own = {(name, end["row"]), (name, ir["row"])} | {(name, r["row"]) for _, r in parts}
            k = _PERIODS_PER_YEAR.get(c.label_freq(periods), 1)
            samples, confirmed, unpaid = [], [], []
            computed = False
            stored = set(_periods(model, ir))
            for p in periods:
                if p not in stored:
                    # Пустые проценты при остатке долга - потерянный период. Кроме
                    # входящего остатка перед первым движением.
                    seed = p == periods[0] and all(
                        r["vals"].get(p, (None,))[0] is None for _, r in parts
                    )
                    if not seed and (_amount_at(model, bop, p) or _amount_at(model, end, p)):
                        lost["interest"] += 1
                    continue
                amount = _amount_at(model, ir, p)
                start = _amount_at(model, bop, p)
                finish = _amount_at(model, end, p)
                if amount is None or start is None or finish is None:
                    lost["periods"] += 1
                    continue
                addr = c._addr(ir, p)
                formula = sh.formula(*ir["cells"][p])
                # Долга не было весь период, а проценты есть. Начало не ноль при
                # нулевом конце - обычный последний период.
                if not start and not finish and abs(amount) > c.NOISE:
                    stray.append(f"{p}: {amount:g} ({addr})")
                computed = computed or bool(formula and amount)
                refs = []
                if formula:
                    try:
                        calc = arithmetic(model, name, formula, refs)
                    except _ERRORS:
                        lost["formulas"] += 1
                        continue
                    if (amount or calc) and not {c._addr(bop, p), c._addr(end, p)} & set(refs):
                        lost["base"] += 1
                        continue
                    if compare(
                        local,
                        addr + " / " + p,
                        amount,
                        calc,
                        [addr],
                        refs or [addr],
                        ir["units"],
                        c._scale_of(ir),
                    ):
                        bad.append(f"{addr} {amount:g} против {calc:g}")
                base = (start + finish) / 2
                if start and not amount and not zero_input(model, name, ir["cells"][p]):
                    unpaid.append(f"{p} ({addr})")
                if not base:
                    if amount:
                        confirmed.append(False)
                        samples.append((p, amount, start, finish))
                    continue
                samples.append((p, amount, start, finish))
                confirmed.append(
                    _stated_rate(model, refs, own, amount, (base, start, finish), (k, 1),
                                 p, [addr])
                )
            level, main, chosen, off, lone = _rate_base(samples, k)
            if unpaid:
                gaps.append(
                    f"проценты нулевые при долге в {len(unpaid)} периодах: "
                    + ", ".join(unpaid[:3])
                )
            if lone:
                gaps.append(
                    f"проценты без долга (база нулевая) в {len(lone)} периодах: "
                    + ", ".join(f"{p} ({c._addr(ir, p)})" for p in lone[:3])
                )
            broken_rate += [f"{c._addr(ir, p)} ({p})" for p in off]
            for p, (_, rate) in chosen.items():
                local["ratio"][c._addr(ir, p) + " / " + p] = dict(
                    value=rate,
                    cells=[c._addr(ir, p), c._addr(bop, p), c._addr(end, p)],
                    unit="x",
                    scale=1,
                )
            rates = [rate for _, rate in chosen.values()]
            if confirmed:
                active += 1
                # Постоянство ставки говорит что-то только о числах, введённых
                # независимо: вписанная в формулу константа проверяет саму себя.
                steady = not computed and level is not None and not off
                if all(confirmed) or steady:
                    proven += 1
            if level:
                other = [(p, base) for p, (base, _) in chosen.items() if base != main]
                text = f"{c._addr(ir, periods[0])} {level:.2%} {main}"
                for p, base in other[:3]:
                    if p not in off:
                        text += f", в {p} - {base}"
                if off:
                    text += ", не сходится ни с одной базой: " + ", ".join(off[:3])
                notes.append(text)
            elif rates:
                notes.append(
                    f"{c._addr(ir, periods[0])} {min(rates):.2%}–{max(rates):.2%} {main} "
                    "(ни с одной базой не постоянна)"
                )
            else:
                notes.append(f"{c._addr(ir, periods[0])} нулевая база")
        elif code == "I09":
            checked = []
            for p in periods:
                current = state(p)
                if current is None:
                    lost["periods"] += 1
                    continue
                value, expected, cells = current
                addr = c._addr(end, p)
                formula = sh.formula(*end["cells"][p])
                empty = all(r["vals"].get(p, (None,))[0] is None for _, r in parts)
                if empty and (p == periods[0] or not formula and not value):
                    # Пустой столбец блока или входящий остаток перед первым движением:
                    # движения нет, входящий остаток проверяется переносом.
                    if value:
                        checked.append(p)
                    continue
                if formula:
                    # Пересчёт проверяет только свежесть кэша; сверка - движение.
                    try:
                        with probe(model):
                            calc = arithmetic(model, name, formula, [])
                    except _ERRORS:
                        lost["unread"] += 1
                    else:
                        if abs(value - calc) > c.tolerance(value, calc):
                            bad.append(f"{addr} {value:g} против формулы {calc:g}")
                else:
                    lost["typed"] += 1
                checked.append(p)
                if compare(
                    local,
                    addr + " / " + p,
                    value,
                    expected,
                    [addr],
                    cells,
                    end["units"],
                    scale,
                ):
                    bad.append(f"{addr} {value:g} против движения {expected:g}")
            for prev, p in c._pairs(checked):
                before, after = _amount_at(model, end, prev), _amount_at(model, bop, p)
                # Тот же допуск, что у переноса основной строки: одна пара - один ответ.
                allowed = c.tolerance(before, after)
                c.match(p, before, after, allowed, [c._addr(end, prev), c._addr(bop, p)], scale)
                if abs(before - after) > allowed:
                    bad.append(f"разрыв {c._addr(end, prev)} → {c._addr(bop, p)}")
            if not checked:
                gaps.append(f"график «{_name(key)}»: ни один период не сверен")
                continue
            notes.append(c._addr(end, checked[0]))
        else:
            if not periods:
                gaps.append(f"график «{_name(key)}»: нет периодов")
                continue
            p = periods[-1]
            value = _amount_at(model, end, p)
            if value is None:
                gaps.append(f"график «{_name(key)}»: последний остаток не получен")
                continue
            addr = c._addr(end, p)
            current = state(p)
            point = dict(
                value=value, cells=[addr], scale=scale, source_scale=scale, unit=end["units"]
            )
            if current is None:
                local["left"][addr + " / " + p] = point
            else:
                compare(
                    local,
                    addr + " / " + p,
                    value,
                    current[1],
                    [addr],
                    current[2],
                    end["units"],
                    scale,
                )
            if abs(value) > c.NOISE:
                bad.append(f"{addr} = {value:,.2f}")
                open_debt.append((value, addr, p, end))
        count += 1
        rows.extend([key, *(k for k, _ in parts), *extra])
    _log(
        code,
        "schedules",
        "checked",
        f"checked={count} skipped={len(skipped)} lost_periods={lost['periods']} "
        f"lost_formulas={lost['formulas']} lost_base={lost['base']} unread={lost['unread']}",
    )
    if not count and not gaps:
        return
    for field, text in (
        ("periods", "не получены значения за {} периодов графиков"),
        ("formulas", "формула не разобрана в {} периодах графиков"),
        ("base", "проценты не опираются на остаток в {} периодах"),
        ("interest", "остаток долга есть, а проценты пустые в {} периодах"),
    ):
        if lost[field]:
            gaps.append(text.format(lost[field]))
    if stray:
        gaps.append(f"проценты без долга в {len(stray)} периодах: " + ", ".join(stray[:3]))
    if not count:
        merge(result, c.PARTIAL, f"Графиков долга не разобрано: {len(skipped)}.", gaps=gaps)
        return

    # Графики траншей дополняют итог по долгу, а не заменяют его.
    total_note = ""
    ends = [end for (_, end), _, _ in found]
    if code == "I10" and "INTEREST" in used and interest_recs:
        match = used["INTEREST"]
        total_note, gap = _totals(
            local, _name(match.key), match.rec, interest_recs, absolute=True
        )
        gaps += [gap] if gap else []
    elif code != "I10" and "DEBT_EOP" in used:
        match = used["DEBT_EOP"]
        own = any(
            (e["sheet"], e["row"]) == (match.rec["sheet"], match.rec["row"]) for e in ends
        )
        total = match.total_rec
        if total is None and not match.tranches and not own:
            total = match.rec
        # Единственный график нельзя сверить с самим собой.
        if total and [(e["sheet"], e["row"]) for e in ends] == [(total["sheet"], total["row"])]:
            total = None
        if total and (total["sheet"], total["row"]) in not_debt:
            _log(code, "schedules", "total_rejected", "feeds_assets")
            total = None
        if total is None:
            total_note = "Итоговой строки долга не найдено: сумма графиков с ней не сверена."
        else:
            label = _name(match.total_key or match.key)
            total_note, gap = _totals(local, label, total, ends)
            gaps += [gap] if gap else []
            if total_note and _independent_total(book.model, total, ends):
                result.independent = True

    result.proven = result.proven or bool(bad)
    _drop_repeats(series, local)
    for side, points in local.items():
        series[side].update(points)
    # Графики ответили на то, чего не хватило основной строке: прежняя оговорка
    # («ставка не считалась», «укажите итог долга») им противоречит.
    answered = active if code == "I10" else code == "I17" and total_note
    if answered and result.status in (c.PARTIAL, c.NO_DATA):
        _log(code, "schedules", "replaced", "caveat_answered")
        result.detail = ""
    lead = ""
    if code == "I10":
        status = c.BROKEN if bad else (c.OK if active and proven == active else c.CALC)
        if broken_rate and not bad:
            status = c.SIGNAL
        text = "Годовая ставка; база начисления подобрана по постоянству ставки. " + (
            f"Ставка подтверждена у {proven} из {active} графиков с процентами."
            if active
            else "Процентов в графиках нет, ставку проверять не на чем."
        )
    elif code == "I17":
        status = c.SIGNAL if bad else c.OK
        text = "Последние остатки графиков проверены отдельно."
        # Отрицательный остаток не гасит чужой долг: называется отдельно.
        lead = " ".join(
            f"{title}: {c._amount(sum(x[0] for x in group), group[0][3])} на {group[0][2]} "
            f"по {len(group)} из {count} графиков ({', '.join(x[1] for x in group[:3])})."
            for title, group in (
                ("Долг не погашен к концу горизонта", [x for x in open_debt if x[0] > 0]),
                ("Остаток долга отрицательный", [x for x in open_debt if x[0] < 0]),
            )
            if group
        )
        # Две суммы разных знаков без итога модель пересказывает наполовину.
        if len({x[0] > 0 for x in open_debt}) == 2:
            if len({x[3].get("units") for x in open_debt}) > 1:
                _log(code, "net_total", "skipped", "units_differ")
            elif len({x[2] for x in open_debt}) > 1:
                _log(code, "net_total", "skipped", "periods_differ")
            else:
                lead += (
                    " Вместе с учётом отрицательных: "
                    f"{c._amount(sum(x[0] for x in open_debt), open_debt[0][3])} "
                    f"на {open_debt[0][2]} по графикам с остатком ({len(open_debt)} из {count})."
                )
    else:
        status = c.BROKEN if bad else c.OK
        text = "Перенос и движение остатков по графикам."
    if lost["typed"]:
        text += f" Остаток вписан числом в {lost['typed']} периодах, сверен с движением."
    text += f" Графиков {count}, не разобрано {len(skipped)}. " + "; ".join((bad or notes)[:10])
    if total_note:
        text += " " + total_note
    if code == "I10" and broken_rate:
        lead = (
            "Ставка, постоянная в остальных периодах, не выдержана: "
            + ", ".join(broken_rate[:4])
            + (f" и ещё {len(broken_rate) - 4}" if len(broken_rate) > 4 else "")
            + "."
        )
    merge(result, status, text, rows, gaps)
    result.lead = lead or result.lead


def balance(book, used, result, series):
    if "ASSETS" not in used or result.status != c.NO_DATA:
        _log(result.code, "balance", "skipped", "settled_or_no_role")
        return
    asset = used["ASSETS"].rec
    for k, r in book.idx.items():
        if r["sheet"] != asset["sheet"] or not re.search(
            r"итого.*капитал.*обязательств|total.*liabilities.*equity", r["primary"], re.I
        ):
            continue
        ps = c._common_periods(asset, r)
        if not ps or c._currency_conflict(asset, r):
            _log(result.code, "balance", "rejected", "periods_or_currency")
            continue
        x, y = c._scaled_vals(asset, r)
        gaps = [
            p
            for p in ps
            if compare(
                series,
                p,
                x[p],
                y[p],
                [c._addr(asset, p)],
                [c._addr(r, p)],
                asset["units"],
                c._common_scale(asset, r) or 1,
                [asset, r],
            )
        ]
        _log(result.code, "balance", "compared", f"periods={len(ps)}")
        merge(
            result,
            c.BROKEN if gaps else c.OK,
            f"Итоги активов и обязательств с капиталом за {len(ps)} периодов. "
            + ", ".join(gaps[:3]),
            [used["ASSETS"].key, k],
        )
        return
    _log(result.code, "balance", "skipped", "no_total_row")


def cash(book, used, result, series):
    if result.status not in (c.NO_DATA, c.PARTIAL) or "CASH_EOP" not in used:
        _log(result.code, "cash", "skipped", "settled_or_no_role")
        return
    end = used["CASH_EOP"].rec
    for m in book.pool["CASH_BOP"][:6]:
        bop = m.rec
        if bop["time_semantics"] != "BOP" or c._currency_conflict(end, bop):
            continue
        x, y = c._scaled_vals(end, bop)
        pairs = [(p, c._next_period(p)) for p in x if c._next_period(p) in y]
        if not informative([x[p] for p, q in pairs]) or any(
            abs(x[p] - y[q]) > c.NOISE for p, q in pairs
        ):
            continue
        gaps = []
        old = used.get("CASH_BOP")
        if old and old.key != m.key and old.confidence != "LOW":
            a, b = c._scaled_vals(old.rec, bop)
            allowed = {p: c.tolerance(a[p], b[p]) for p in a.keys() & b.keys()}
            for p in allowed:
                c.match(p, a[p], b[p], allowed[p], c.cells_of(old.rec, p) + c.cells_of(bop, p),
                        c._common_scale(old.rec, bop))
            if any(abs(a[p] - b[p]) > allowed[p] for p in allowed):
                gaps.append(
                    f"основная строка начала «{_name(old.key)}» расходится с подобранной "
                    f"«{_name(m.key)}»"
                )
        rows = [m.key, used["CASH_EOP"].key] + ([old.key] if old else [])
        used["CASH_BOP"] = replace(m, confidence="HIGH", source="identity")
        for p, q in pairs:
            compare(
                series,
                "Перенос / " + q,
                x[p],
                y[q],
                [c._addr(end, p)],
                [c._addr(bop, q)],
                end["units"],
                c._common_scale(end, bop) or 1,
                [end, bop],
            )
        text = (
            f"Строки подобраны по равенству переноса "
            f"{c._addr(end, pairs[0][0])} → {c._addr(bop, pairs[0][1])}, совпало {len(pairs)} пар."
        )
        status = c.PARTIAL
        lines = [
            k
            for k, r in book.idx.items()
            if r["sheet"] == bop["sheet"]
            and re.fullmatch(
                "денежные средства|cash and cash equivalents", r["primary"].strip(), re.I
            )
        ]
        for k in lines:
            r = book.idx[k]
            if c._currency_conflict(end, r):
                continue
            ps = c._common_periods(r, end)
            if not ps:
                continue
            a, b = c._scaled_vals(r, end)
            differ = [
                p
                for p in ps
                if compare(
                    series,
                    p,
                    a[p],
                    b[p],
                    [c._addr(r, p)],
                    [c._addr(end, p)],
                    r["units"],
                    c._common_scale(r, end) or 1,
                    [r, end],
                )
            ]
            rows.append(k)
            # Перенос остатка доказан, строка денег на этом листе одна - сверяется
            # та самая величина.
            if len(lines) == 1:
                result.linked.append({(x["sheet"], x["row"]) for x in (r, end)})
            status = c.BROKEN if differ else c.OK
            if differ:
                p = differ[0]
                text += (
                    f" Баланс {c._addr(r, p)} {a[p]:.2f}, конец "
                    f"{c._addr(end, p)} {b[p]:.2f}, разница {a[p] - b[p]:.2f}. "
                    f"Расхождений {len(differ)}."
                )
            break
        _log(result.code, "cash", "matched", f"pairs={len(pairs)}")
        merge(result, status, text, rows, gaps)
        return
    _log(result.code, "cash", "skipped", "no_carry_over_row")


def working_capital(book, used, result, series):
    codes = ["INVENTORY", "AR", "AP", "NWC_CHANGE"]
    if result.status not in (c.NO_DATA, c.PARTIAL) or not all(k in used for k in codes):
        _log(result.code, "working_capital", "skipped", "settled_or_no_roles")
        return
    recs = [used[k].rec for k in codes]
    if c._currency_conflict(*recs):
        _log(result.code, "working_capital", "skipped", "currency")
        return
    a, b, d, flow = c._scaled_vals(*recs)
    pairs = c._pairs(c._common_periods(*recs))
    stock = {p: a[p] + b[p] - d[p] for pair in pairs for p in pair}
    if len(pairs) < 3 or not informative(list(stock.values())):
        _log(result.code, "working_capital", "skipped", "not_informative")
        return
    sign = min((1, -1), key=lambda s: sum(abs(stock[q] - stock[p] - s * flow[q]) for p, q in pairs))
    differ = []
    for p, q in pairs:
        rhs = [c._addr(r, t) for r in recs[:3] for t in (p, q)]
        if compare(
            series,
            q,
            flow[q],
            sign * (stock[q] - stock[p]),
            [c._addr(recs[-1], q)],
            rhs,
            recs[-1]["units"],
            c._common_scale(*recs) or 1,
            recs,
        ):
            differ.append(q)
    text = (
        f"Изменение запасов и дебиторки за вычетом "
        f"кредиторки, знак {sign:+}, {len(pairs)} переходов. "
    ) + ", ".join(differ)
    gaps = [f"движение не сходится в {len(differ)} переходах"] if differ else []
    canon = used.get("NWC")
    if canon and canon.confidence != "LOW" and not c._currency_conflict(canon.rec, recs[0]):
        # Приводим к шкале stock, а не к самой мелкой из строки и составляющих: иначе тыс.
        # сверялись с млн. Без единицы хотя бы у одной из них - числа как есть.
        base = c._common_scale(*recs) or c._scale_of(recs[0])
        known = c._common_scale(canon.rec, *recs[:3]) is not None
        values = c._vals_scaled(canon.rec, base if known else None)
        common = values.keys() & stock.keys()
        allowed = {p: c.tolerance(values[p], stock[p]) for p in common}
        for p in common:
            cells = [x for r in (canon.rec, *recs[:3]) for x in c.cells_of(r, p)]
            c.match(p, values[p], stock[p], allowed[p], cells, base if known else None)
        if any(abs(values[p] - stock[p]) > allowed[p] for p in common):
            gaps.append(f"основная строка «{_name(canon.key)}» расходится с суммой составляющих")
    for m in book.pool["NWC_CHANGE"]:
        alt = m.rec
        if alt is recs[-1] or c._currency_conflict(alt, recs[-1]):
            continue
        periods = c._common_periods(alt, recs[-1])
        if len(periods) < 3:
            continue
        x, y = c._scaled_vals(alt, recs[-1])
        if all(abs(x[p] - y[p]) <= c.NOISE for p in periods):
            text += f" Повтор {c._addr(alt, periods[0])} совпадает за {len(periods)} пер."
            used["NWC_CHANGE_COPY"] = m
            break
    _log(result.code, "working_capital", "compared", f"pairs={len(pairs)} differ={len(differ)}")
    merge(
        result,
        c.PARTIAL if differ else c.OK,
        text,
        [m.key for m in used.values()],
        gaps,
    )


def _scenario_role(book, key, rec):
    """Основная роль базовой строки: по её заголовкам, иначе по совпадению ряда."""
    heading = " ".join(rec.get("labels") or (rec["primary"],))
    roles = [role for role, words in _SCENARIO_ROLES if words.search(heading)]
    if "DSCR" in roles:
        roles = [r for r in roles if r != "DEBT_EOP"]
    if not roles:
        roles = [
            role
            for role, _ in _SCENARIO_ROLES
            if any(_same(rec, m.rec) for m in book.pool[role][:6])
        ]
    return roles[0] if len(roles) == 1 else None


def _same(base, rec):
    if rec["sheet"] == base["sheet"] or c._currency_conflict(base, rec):
        return False
    ps = c._common_periods(base, rec)
    if len(ps) < 3:
        return False
    x, y = c._scaled_vals(base, rec)
    return informative([x[p] for p in ps]) and all(
        math.isclose(x[p], y[p], abs_tol=c.NOISE, rel_tol=1e-10) for p in ps
    )


def _mismatches(base, rec):
    a, b = c._scaled_vals(base, rec)
    ps = c._common_periods(base, rec)
    return ps, a, b, [p for p in ps if abs(a[p] - b[p]) > c.tolerance(a[p], b[p])]


def scenarios(book, used, result, series):
    notes, bad, rows, gaps = [], [], [], []
    linked, groups = 0, {}
    for key, base in book.idx.items():
        if not _BASE_ROW.fullmatch(base["primary"].strip()):
            continue
        name = base["sheet"]
        sh = book.model.by_name[name]
        formulas = {p: sh.formula(*base["cells"][p]) for p in c._vals(base)}
        links = 0
        for p, formula in formulas.items():
            if not formula or not _REF.fullmatch(formula.lstrip("=").replace("$", "")):
                continue
            try:
                refs = []
                calc = arithmetic(book.model, name, formula, refs)
            except _ERRORS:
                continue
            addr = c._addr(base, p)
            links += 1
            if compare(
                series,
                addr + " / " + p,
                base["vals"][p][0],
                calc,
                [addr],
                refs or [addr],
                base["units"],
                c._scale_of(base),
            ):
                bad.append(addr)
        if links:
            linked += 1
            rows.append(key)
            if links < len(formulas):
                gaps.append(f"«{_name(key)}»: сверены не все периоды")
            continue
        role = _scenario_role(book, key, base)
        if role:
            groups.setdefault(role, []).append((key, base))
        elif formulas:
            gaps.append(f"не распознано, к какой основной строке относится «{_name(key)}»")
    for role, bases in groups.items():
        title = c.ROLE_BY_CODE[role].title if role in c.ROLE_BY_CODE else role
        canon = used.get(role)
        first = bases[0][1]
        same = [m for m in book.pool[role][:6] if _same(first, m.rec)]
        match = canon
        if not match or match.confidence == "LOW" and same:
            match = same[0] if same else match
        if not match or c._currency_conflict(first, match.rec):
            gaps.append(f"базовый сценарий ({title}): основная строка не найдена")
            continue
        # Из нескольких базовых рядов одной роли сверяется самый близкий к основной
        # строке, повторы называются, другие варианты остаются несверенными.
        key, base = min(bases, key=lambda b: len(_mismatches(b[1], match.rec)[3]))
        for other_key, other in bases:
            if other_key == key:
                continue
            if c._vals(other) == c._vals(base):
                notes.append(f"«{_name(other_key)}» повторяет тот же ряд")
                rows.append(other_key)
            else:
                gaps.append(f"«{_name(other_key)}» - другой вариант базового ряда, не сверялся")
        ps, a, b, differ = _mismatches(base, match.rec)
        if not ps:
            gaps.append(f"базовый сценарий ({title}): нет общих периодов")
            continue
        rows.extend([key, match.key])
        for p in ps:
            compare(
                series,
                role + " / " + p,
                a[p],
                b[p],
                [c._addr(base, p)],
                [c._addr(match.rec, p)],
                match.rec["units"],
                c._common_scale(base, match.rec) or 1,
                [base, match.rec],
            )
        also = next((m for m in same if m.key != match.key), None)
        if differ:
            p = differ[0]
            bad.append(
                f"{c._addr(base, p)} {a[p]:.7g} против {c._addr(match.rec, p)} {b[p]:.7g}, "
                f"расхождений {len(differ)}"
                + (
                    f" (при этом совпадает с «{_name(also.key)}», {c._addr(also.rec, ps[0])})"
                    if also
                    else ""
                )
            )
            if also:
                rows.append(also.key)
        else:
            notes.append(f"{title}: совпало с {c._addr(match.rec, ps[0])}")
    _log(result.code, "scenarios", "checked", f"linked={linked} roles={len(groups)}")
    if not series["left"]:
        result.gaps.extend(gaps)
        return
    merge(
        result,
        c.SIGNAL if bad else c.OK,
        f"Базовый сценарий, сверено {len(series['left'])} точек. " + "; ".join(bad + notes),
        rows,
        gaps,
    )


def leverage(book, result, series):
    """Формулы книги сверяются отдельно от нормализованного показателя F06."""
    names = {(r["sheet"], r["row"]): r["primary"].lower() for r in book.idx.values()}
    bad = []
    count = 0
    uncertain = 0
    unread = 0
    rows = []
    for key, r in book.idx.items():
        label = r["primary"].lower()
        if not re.search(r"(?:debt|долг).*?/\s*ebitda", label):
            continue
        if c.label_freq(r["vals"]) != "year":
            continue
        sh = book.model.by_name[r["sheet"]]
        for p, v in c._vals(r).items():
            f = sh.formula(*r["cells"][p])
            if not f or "/" not in f:
                continue
            refs = []
            try:
                calc = arithmetic(book.model, sh.name, f, refs)
            except _ERRORS:
                unread += 1
                continue
            if len(refs) != 2:
                unread += 1
                continue
            labels = [
                names.get((addr.rsplit("!", 1)[0], _coords(addr.rsplit("!", 1)[1])[0]), "")
                for addr in refs
            ]
            if not re.search("долг|debt|задолжен", labels[0]) or "ebitda" not in labels[1]:
                uncertain += 1
            addr = c._addr(r, p)
            if compare(series, addr + " / " + p, v, calc, [addr], refs, "x"):
                bad.append(addr)
            rows.append(key)
            count += 1
    _log(result.code, "leverage", "checked", f"formulas={count} unread={unread}")
    if unread:
        result.gaps.append(f"формула долг/EBITDA не разобрана в {unread} периодах")
    if not count:
        return
    text = f"Сверено годовых формул долг/EBITDA — {count}."
    if uncertain:
        text += f" Требуют уточнения состава — {uncertain}."
    if bad:
        text += " Расхождения в " + ", ".join(bad[:4])
    merge(result, c.SIGNAL if bad else c.CALC, text, rows)


def _number(value):
    if abs(value) < 10 and abs(value - round(value)) > 1e-9:
        return f"{value:.4g}".replace(".", ",")
    text = f"{value:,.2f}".replace(",", " ").replace(".", ",")
    return text.removesuffix(",00")


def headline(book, result, series, skip=frozenset()):
    """Первая фраза для «НАРУШЕНО» и «СИГНАЛ»: что с чем не сходится, на сколько,
    за какие периоды и где. Строится по сверенным рядам."""
    by_row = {(r["sheet"], r["row"]): k for k, r in book.idx.items()}

    def rows_of(cells):
        found = []
        for address in cells:
            sheet, cell = address.rsplit("!", 1)
            found.append((sheet, _coords(cell)[0]))
        return tuple(dict.fromkeys(found))

    groups = {}
    totals = {}
    for key, gap in series["gap"].items():
        if key in skip:
            continue
        left, right = series["left"][key], series["right"][key]
        group = rows_of(left["cells"]), rows_of(right["cells"])
        period = key.rsplit(" / ", 1)[-1]
        totals.setdefault(group, set()).add(period)
        if abs(gap["value"]) > c.tolerance(left["value"], right["value"]):
            groups.setdefault(group, {}).setdefault(period, (period, gap, left, right))
    if not groups:
        return ""
    group, found = max(groups.items(), key=lambda g: len(g[1]))
    points = sorted(found.values(), key=lambda x: x[0])

    # Стороны с разных листов называются вместе с листом: подписи часто повторяются.
    across = {row[0] for row in group[0]} != {row[0] for row in group[1]}

    def title(rows, joiner=" + "):
        names = [
            (f"«{_name(by_row[row])}»" if row in by_row else f"«строка {row[1]}»")
            + (f" (лист «{row[0]}»)" if across or row not in by_row else "")
            for row in rows
        ]
        return joiner.join(names[:3]) + (" и другие" if len(names) > 3 else "")

    deltas = [g["value"] for _, g, _, _ in points]
    low, high = min(deltas), max(deltas)
    unit = points[0][1].get("unit") or ""
    scale = points[0][1].get("scale") or 1
    if not unit:
        unit = "" if scale == 1 else f"(x{scale:g})"
    same = math.isclose(low, high, rel_tol=1e-6, abs_tol=1e-6)
    size = (
        f"{_number(low)} {unit}".strip() + " - одинакова во всех этих периодах"
        if same and len(points) > 1
        else f"{_number(low)} {unit}".strip()
        if same
        else f"от {_number(low)} до {_number(high)} {unit}".strip()
    )
    first, last = points[0][0], points[-1][0]
    span = f"с {first} по {last}" if first != last else f"в {first}"
    cells = list(dict.fromkeys(points[0][2]["cells"][:2] + points[0][3]["cells"][:2]))[:3]
    # Коэффициент из двух строк - их частное, а не сумма.
    joiner = " / " if unit == "x" and len(group[1]) == 2 else " + "
    text = (
        f"{title(group[0])} не сходится с {title(group[1], joiner)}: разница (первое минус второе) "
        f"{size}; {len(points)} из {len(totals[group])} периодов {span} ({', '.join(cells)})."
    )
    if len(groups) > 1:
        text += f" Расхождения есть и с другими строками: {len(groups) - 1}."
    # Строка-проверка самой книги на тех же листах показывает, что она это видит.
    sheets = {sheet for row in group[0] + group[1] for sheet, _ in [row]}
    for sheet, row in sorted(book.check_rows):
        key = by_row.get((sheet, row))
        if sheet not in sheets or not key:
            continue
        rec = book.idx[key]
        values = c._vals(rec)
        seen = [p for p, _, _, _ in points if abs(values.get(p, 0.0)) > c.NOISE]
        if seen:
            text += (
                f" Строка-проверка самой книги «{_name(key)}» ({c._addr(rec, seen[0])}) "
                f"показывает {_number(values[seen[0]])} и не равна нулю в {len(seen)} из этих "
                "периодов."
            )
            break
    return text


def cumulative(book, used, result, series):
    """I07: накопленная амортизация на конец года против годового ряда."""
    skip = None
    if result.status not in (c.PARTIAL, c.NO_DATA) or "DA" not in used:
        skip = "settled_or_no_role"
    elif used["DA"].rec["time_semantics"] != "CUMULATIVE":
        skip = "not_cumulative"
    elif not (folded := c._fold_rec(used["DA"].rec)):
        skip = "cannot_fold"
    if skip:
        _log(result.code, "cumulative", "skipped", skip)
        return
    anchor = used["DA"].rec
    for m in book.pool["DA"][1:6]:
        if c.label_freq(c._vals(m.rec)) != "year" or c._currency_conflict(anchor, m.rec):
            continue
        ps = c._common_periods(folded, m.rec)
        if len(ps) < 3:
            continue
        x, y = c._scaled_vals(folded, m.rec)
        gaps = [
            p
            for p in ps
            if compare(
                series, p, x[p], y[p], folded["origins"][p], [c._addr(m.rec, p)],
                scale=c._common_scale(folded, m.rec) or 1, recs=[folded, m.rec],
            )
        ]
        _log(result.code, "cumulative", "compared", f"periods={len(ps)}")
        merge(
            result,
            c.BROKEN if gaps else c.OK,
            f"Накопленная амортизация на конец года и годовой ряд за {len(ps)} лет. "
            + ", ".join(gaps),
            [m.key],
        )
        return
    _log(result.code, "cumulative", "skipped", "no_annual_row")


def refine(book, selected, used, result, series):
    code = result.code
    if any(m.source == "override" for m in used.values()) and code not in ("I04", "I05", "I06"):
        _log(code, "refine", "skipped", "override")
        return
    if code == "I11" and result.status == c.OK:
        tax_proof(book, result, series)
    elif code == "F06":
        leverage(book, result, series)
    elif code in ("I04", "I15"):
        formula_check(book, used, result, series)
        if code == "I15" and "DSCR" in used:
            target = used["DSCR"].rec
            sh = book.model.by_name[target["sheet"]]
            if not any(sh.formula(*pos) for pos in target["cells"].values()):
                identity(book, used, result, series)
    elif code in ("I05", "I06"):
        identity(book, used, result, series)
    elif code in ("I09", "I10", "I17"):
        debt(book, used, result, series)
    elif code == "F10" and result.status == c.PARTIAL and "INTEREST_RATE" not in used:
        profile = c.ControlResult("I10", "", c.NO_DATA)
        debt(book, {}, profile, series)
        if series["ratio"]:
            fx = "INTEREST" in used and any(
                re.search(r"курс|exchange rate|\bfx\b", k, re.I) for k in book.idx
            )
            merge(result, c.CALC if fx else result.status, profile.detail, profile.rows)
    elif code == "I03":
        cash(book, used, result, series)
    elif code == "I01":
        balance(book, used, result, series)
    elif code == "I07":
        cumulative(book, used, result, series)
    elif code == "I08":
        working_capital(book, used, result, series)
    elif code == "I13":
        scenarios(book, selected, result, series)
