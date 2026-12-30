"""Проверки про весь долг не принимают один кредит за весь долг.

Строка принимается, если складывает кредиты формулами или равна сумме всех графиков
(итоги в книгах часто вписаны числом). Выбор модели доказательством не является."""

import logging
import re
from collections import defaultdict
from dataclasses import replace

from . import controls as c
from . import evidence, roles
from .common import _in_period, _where

log = logging.getLogger(__name__)

# Проверки, где роль означает весь долг. I09 и I10 берут строки одного кредита.
CHECKS = {
    "F06": "DEBT_EOP", "F12": "DEBT_EOP", "F14": "DEBT_EOP",
    "F07": "INTEREST", "F10": "INTEREST", "F09": "DEBT_REPAY",
}
RATIOS = ("DSCR", "ICR", "LLCR", "PLCR")
WHAT = {"DEBT_EOP": "остаток долга", "INTEREST": "проценты", "DEBT_REPAY": "погашение долга"}
CASH_ROLES = ("CFO", "FCF", "CASH_EOP", "CASH_BOP")
# Наборы графиков для объяснения строк перебираются только на книгах не крупнее этой.
MAX_SUBSETS = 10


def _values(rec):
    """Значения основного ряда и продолжения горизонта: отрезок решения не меняет."""
    apart = rec.get("apart") or {}
    tail = {p: apart[p][1][0] for p in rec.get("tail") or () if apart[p][1]}
    return {p: v for p, v in {**c._vals(rec), **tail}.items() if isinstance(v, (int, float))}


def _flows(rec):
    """Значения за период: накопительную строку сравнивать с суммой нельзя."""
    cumulative = rec.get("time_semantics") == "CUMULATIVE"
    return _values(dict(evidence._periodic(rec), tail=()) if cumulative else rec)


def _toward(rec):
    """Поток с тем знаком, с каким он входит в остаток: в одной книге погашение одного
    кредита бывает записано плюсом, другого - минусом."""
    return {p: rec.get("sign", 1) * v for p, v in _flows(rec).items()}


def _add(recs, base, values=_flows, size=float):
    """Ряд суммы строк в общем масштабе; без единиц числа берутся как есть."""
    total = {}
    for rec in recs:
        k = c._scale_of(rec) / base if base and c.unit_scale(rec.get("units")) > 0 else 1
        for p, v in values(rec).items():
            total[p] = total.get(p, 0) + size(v) * k
    return total


def _node(rec):
    return rec["sheet"], rec["row"]


def _live(rec):
    # Ячейка без значения - не ноль: такая строка остаётся в составе долга.
    return bool(rec.get("unknown") or any(_values(rec).values()))


def _name(rec):
    """Подпись с блоком: у разных кредитов подписи строк часто одинаковы."""
    label = rec["primary"]
    blocks = [t for t in rec.get("path") or () if t.casefold() != label.casefold()]
    block = f", блок «{blocks[-1][:60]}»" if blocks else ""
    return f"«{label}» (лист «{rec['sheet']}», стр. {rec['row']}{block})"


def _names(recs):
    more = f", ещё {len(recs) - 3}" if len(recs) > 3 else ""
    return ", ".join(map(_name, recs[:3])) + more


def _rows(book, role):
    """Строки роли, которые могут нести долг: {(лист, строка): кандидат} в порядке pool."""
    found = {}
    for m in book.pool.get(role) or ():
        rec = m.rec
        if roles.SENSITIVITY_SIGNAL in m.signals or rec.get("percent") or rec.get("units") == "%":
            continue
        # Остаток на начало - тот же долг периодом раньше, а не ещё один кредит.
        if role == "DEBT_EOP" and rec.get("time_semantics") == "BOP":
            continue
        if _live(rec):
            found.setdefault(_node(rec), m)
    return found


def _consolidated(found, members):
    """Номера сводных графиков. Формулы только предлагают состав: начало или поток
    складывается из таких же строк других (вклад в остаток отличает погашение от выдачи).
    Сводный - лишь тот, чей остаток равен сумме остатков двух и более графиков состава:
    кредит с выдачей «=А+Б» остаётся кредитом."""
    kinds, own = defaultdict(set), []
    for i, ((_, end), parts, _) in enumerate(found):
        rows = [(_node(parts[0][1]), "open")]
        for _, r in parts[1:]:
            flow = r.get("sign", 1) * sum(_values(r).values())
            if flow:
                rows.append((_node(r), "up" if flow > 0 else "down"))
        own.append(rows)
        for node, kind in [*rows, (_node(end), "open")]:
            kinds[node].add((i, kind))
    hits = [
        {
            j
            for node, kind in rows
            for n in _reach(members, [node])
            for j, k in kinds.get(n, ())
            if k == kind and j != i
        }
        for i, rows in enumerate(own)
    ]
    result = set()
    # От меньшего состава: сводный из подытогов считается без них, не удваивая.
    for i in sorted(range(len(found)), key=lambda i: len(hits[i])):
        parts = hits[i] - result
        if len(parts) < 2:
            continue
        end, ends = found[i][0][1], [found[j][0][1] for j in parts]
        base = c._common_scale(end, *ends)
        same = _equals(_add([end], base), _add(ends, base))
        log.info(
            "finance check=- step=whole_debt outcome=%s reason=%s row=%d parts=%d",
            "skipped" if same else "kept",
            "consolidated" if same else "balance_differs",
            end["row"],
            len(parts),
        )
        if same:
            result.add(i)
    return result


def _graphs(book, role):
    """(строки роли по графикам, остатки без строки роли, неразобранные, кредитов с остатком)."""
    found, skipped, _ = evidence.schedules(book)
    drop = _consolidated(found, _members(book))
    found = [x for i, x in enumerate(found) if i not in drop]
    loans, lineless, debts = [], [], 0
    for (_, end), parts, by_row in found:
        debts += _live(end)
        missing = False
        if role == "DEBT_EOP":
            recs = [end]
        elif role == "INTEREST":
            pair = evidence._interest_row(end, parts, by_row, book)
            recs, missing = [pair[1]] if pair else [], not pair
        else:
            # Погашение уменьшает остаток по формуле или названо им («-» в самих числах).
            # Одного минуса в числах мало: так же выглядит курсовая разница.
            recs = [
                r
                for _, r in parts[1:]
                if r.get("sign", 1) < 0 or evidence._REPAY.search(r["primary"])
            ]
        recs = [r for r in recs if _live(r)]
        if role == "DEBT_REPAY" and not recs:
            # Гасить нечем - не пропуск; остаток уменьшает неузнанная строка - пропуск.
            missing = any(
                r.get("sign", 1) * v < 0 for _, r in parts[1:] for v in _values(r).values()
            )
        if recs:
            loans.append(recs)
        if missing and _live(end):
            log.info(
                "finance check=- step=whole_debt outcome=unclear reason=no_role_line "
                "role=%s row=%d",
                role,
                end["row"],
            )
            lineless.append((end, {_node(end), *(_node(r) for _, r in parts)}))
    unread = [book.idx[key] for key, _ in skipped if _live(book.idx[key])]
    return loans, lineless, unread, debts


def _sums(loans):
    """Ряды сумм наборов графиков (последний - всех) и их общий масштаб."""
    base = c._common_scale(*(r for recs in loans for r in recs)) if loans else None
    sums = [{}]
    for recs in loans:
        one = _add(recs, base, _toward)
        added = [{p: s.get(p, 0) + one.get(p, 0) for p in {**s, **one}} for s in sums]
        # На крупной книге нужна только сумма всех, а не каждого набора.
        sums = sums + added if len(loans) <= MAX_SUBSETS else added
    return sums, base


def _order(period):
    # Год первым и там, где он в подписи второй: «9 мес. 2024».
    return sorted(map(int, re.findall(r"\d+", period)), key=lambda x: x < 1000)


def _equals(own, total):
    """Ряд строки равен ряду сумм во всех общих периодах (по модулю)."""
    if any(
        abs(abs(own[p]) - abs(total[p])) > max(c.tolerance(own[p], total[p]), c.NOISE)
        for p in own.keys() & total.keys()
    ):
        return False
    live = {p for p, v in total.items() if abs(v) > c.NOISE}
    if len(live & own.keys()) < max(2, min(3, len(live))):
        return False
    # Пропуск суммы внутри ряда строки - дыра в итоге; на краях - другой горизонт.
    first, last = min(map(_order, own)), max(map(_order, own))
    return not any(first < _order(p) < last for p in live - own.keys())


def _members(book):
    """{строка: строки, из которых она складывается}, вместе с копиями через «=-X»."""
    _, members, _, mirrors = evidence._carries(book)
    members = dict(members)
    for node, of in mirrors.items():
        members[node] = members.get(node, set()) | of
    return members


def _reach(edges, start):
    """Всё, до чего по edges доходят из start. Без рекурсии: цепочки подытогов длинные."""
    seen, queue = set(), list(start)
    while queue:
        for node in edges.get(queue.pop(), ()):
            if node not in seen:
                seen.add(node)
                queue.append(node)
    return seen


def _above(members):
    """{слагаемое: строки, где оно слагаемое}; ссылка на саму себя не считается."""
    above = defaultdict(list)
    for node, parts in members.items():
        for part in parts - {node}:
            above[part].append(node)
    return above


def _closure(members, have, above=None):
    """have и все строки, целиком складывающиеся из входящих."""
    above = _above(members) if above is None else above
    # Счётчики заводятся только для задетых строк: кандидатов на крупной книге тысячи.
    left, done, queue = {}, set(have), list(have)
    while queue:
        for node in above.get(queue.pop(), ()):
            left[node] = left[node] - 1 if node in left else len(members[node] - {node}) - 1
            if not left[node] and node not in done:
                done.add(node)
                queue.append(node)
    return done


def _short(total, parts):
    """Почему строка, складывающая всё формулами, всё же не весь долг; "" - весь."""
    if c._currency_conflict(total, *parts):
        return "currency"
    base = c._common_scale(total, *parts)
    paid, own = _add(parts, base, _values, abs), _add([total], base, _values, abs)
    low = any(v + c.tolerance(paid.get(p, 0)) < paid.get(p, 0) for p, v in own.items())
    return "total_below_parts" if low else ""


def _decide(book, role):
    """Решение о всём долге по полной книге: от запрошенного периода оно не зависит."""
    rows = _rows(book, role)
    loans, lineless, unread, debts = _graphs(book, role)
    lines = {_node(r): r for recs in loans for r in recs}
    need = {**{node: m.rec for node, m in rows.items()}, **lines}
    if not need:
        return dict(empty=True)
    unknown = {cell for rec in need.values() for cell in (rec.get("unknown") or {}).values()}
    cands = dict(rows)
    top = (book.candidates.get(role) or [None])[0]
    if top and top.total_rec:
        extra = replace(top, key=top.total_key, rec=top.total_rec)
        cands.setdefault(_node(extra.rec), extra)
    # Уже выбранная строка проверяется первой: без причины роль не меняется.
    if top and _node(top.rec) in cands:
        cands = {_node(top.rec): cands[_node(top.rec)], **cands}
    members = _members(book)
    # Строка графика, читающая строку другого кредита, - деньги этого кредита, а не
    # их сумма: иначе погашение «=А+Б» сойдёт за итог.
    group = {_node(r): i for i, recs in enumerate(loans) for r in recs}
    for n, i in group.items():
        if any(group.get(x, i) != i for x in _reach(members, [n])):
            log.info(
                "finance check=- step=whole_debt outcome=kept reason=own_flow role=%s row=%d",
                role,
                n[1],
            )
            members.pop(n, None)
    above = _above(members)
    sums, base = _sums(loans)
    # Отдельные кредиты: строки без других строк долга внутри; копии - один раз.
    over = _reach(above, need)
    leaves = {frozenset(members.get(n, ())) or n: n for n in need if n not in over}.values()

    total, how, why = None, "by_formulas", "no_total_row"
    rejected, partial = defaultdict(list), set()
    for node, m in cands.items():
        reason = "not_covering"
        # Набор замкнут вниз: строка из непокрывающего набора сама всего не покроет.
        if node not in partial:
            covered = _closure(members, _reach(members, [node]) | {node}, above)
            if need.keys() <= covered:
                reason = _short(m.rec, [need[n] for n in leaves])
            else:
                partial |= covered
        if not reason:
            total = m
            break
        rejected[reason].append(node[1])
        why = why if reason == "not_covering" else reason
    if total is None and loans:
        how = "by_schedules"
        flows = {_node(book.candidates[r][0].rec) for r in CASH_ROLES if book.candidates.get(r)}
        for node, m in cands.items():
            # Кредит, равный сумме двух других, итогом не становится.
            if debts > 1 and node in lines:
                reason = "part_of_sum"
            # Поток денег бывает случайно равен погашению; «cash interest» - проценты.
            elif node in flows or role != "INTEREST" and evidence._CASH.search(m.rec["primary"]):
                reason = "cash_flow"
            elif c._currency_conflict(m.rec, *lines.values()):
                reason = "currency"
            elif not _equals(_add([m.rec], base), sums[-1]):
                reason = "not_equal"
            else:
                total = m
                break
            rejected[reason].append(node[1])
    for reason, numbers in rejected.items():
        log.info(
            "finance check=- step=whole_debt outcome=rejected reason=%s role=%s count=%d rows=%s",
            reason,
            role,
            len(numbers),
            numbers[:10],
        )
    if total is None:
        found = [m.rec for m in rows.values()] or list(lines.values())
        found += [end for end, _ in lineless] + unread
        return dict(total=None, why=why, found=found, unknown=unknown)

    at = _node(total.rec)
    seed = _closure(members, {*lines, at} | _reach(members, [at]), above)
    subsets = sums[1:] if len(loans) <= MAX_SUBSETS else []
    apart = []
    for node, m in rows.items():
        if node not in seed:
            own = _add([m.rec], base)
            if not any(_equals(own, x) for x in subsets):
                apart.append(m.rec)
    unclear = [end for end, _ in lineless] + unread
    apart += [rec for rec in unclear if role == "INTEREST" or _node(rec) not in seed]
    # Кредит один, и других строк роли нет: взятая строка - его, если читает его график.
    lone = None
    if debts == 1 and not loans and lineless and apart == [lineless[0][0]]:
        end, block = lineless[0]
        readers = evidence._carries(book)[2]
        linked = any(at in readers.get(n, ()) for n in block)
        lone, apart = None if linked else end, []
        log.info(
            "finance check=- step=whole_debt outcome=lone_loan reason=%s role=%s row=%d",
            "linked" if linked else "not_linked",
            role,
            end["row"],
        )
    # Из скольких кредитов сложена взятая строка: по одному неясное рядом не отбросить.
    count = len(loans) if how == "by_schedules" else len({group.get(n, n) for n in leaves})
    if apart and count < 2:
        return dict(total=None, why="one_loan", found=[total.rec, *apart], unknown=unknown)
    # Периоды кредитов, которых у итога нет: по графикам и по слагаемым итога-суммы.
    # Сырой ряд: первый квартал накопительной строки выпадает только из вычитания;
    # чужая частота периодов не сравнивается.
    own = _values(total.rec).keys() | (total.rec.get("unknown") or {}).keys()
    series = [sums[-1], *(_values(need[n]) for n in leaves if how == "by_formulas")]
    live = [{p for p, v in one.items() if abs(v) > c.NOISE} for one in series]
    periods = sorted({p for one in live if one & own for p in one - own}, key=_order)
    done = dict(total=total, how=how, count=len(loans), unknown=unknown)
    return dict(done, apart=apart, periods=periods, lone=lone)


def apply(book, view, code, selected):
    """(строки проверки, что не доказано, фраза о замене, непрочитанные ячейки)."""
    try:
        return _apply(book, view, code, selected)
    except Exception as exc:
        # Сбой доказательства не роняет остальные проверки и не пропускает число.
        log.warning(
            "finance check=%s step=whole_debt outcome=failed reason=%s where=%s",
            code,
            type(exc).__name__,
            _where(exc),
        )
        rest = {k: v for k, v in selected.items() if k != CHECKS.get(code)}
        return rest, f"полнота долга не проверена: сбой {type(exc).__name__}", "", ()


def _apply(book, view, code, selected):
    role = CHECKS.get(code)
    if role is None:
        return selected, "", "", ()

    def done(outcome, reason="-", result=selected, gap="", note="", unknown=()):
        log.info("finance check=%s step=whole_debt outcome=%s reason=%s", code, outcome, reason)
        return result, gap, note, unknown

    match = selected.get(role)
    if match is None:
        return done("skipped", "row_not_found")
    if match.source == "override":
        return done("skipped", "override")
    # shortcut: чистый долг одного кредита пройдёт за весь; проверять, когда F06/F12/F14
    # будут доказывать и строку NET_DEBT.
    if role == "DEBT_EOP" and "NET_DEBT" in selected:
        return done("skipped", "net_debt")
    # F14 берёт из книги долг / EBITDA по остатку, поэтому коэффициенты его не снимают.
    if code == "F07" and any(c._shown(selected[r].rec) for r in RATIOS if r in selected):
        return done("skipped", "book_ratios")
    if ("whole", role) not in book.graphs:
        book.graphs["whole", role] = _decide(book, role)
    found = book.graphs["whole", role]
    if found.get("empty"):
        return done("skipped", "no_nonzero_row")
    total, unknown = found["total"], found["unknown"]
    if total is None:
        why = {
            "no_total_row": "строки, складывающей их все или равной сумме графиков, нет",
            "currency": "они в разных валютах",
            "total_below_parts": "итоговая строка в части периодов меньше их суммы",
            "one_loan": "первая из них повторяет только один кредит, остальные не объяснены",
        }[found["why"]]
        return done(
            "unproven",
            found["why"],
            {k: v for k, v in selected.items() if k != role},
            gap=f"весь долг не доказан ({WHAT[role]}): найдены {_names(found['found'])}; {why}",
            unknown=unknown,
        )
    how = (
        "складывает кредиты по формулам"
        if found["how"] == "by_formulas"
        else f"равна сумме графиков ({found['count']})"
    )
    note = ""
    gaps = []
    changed = _node(total.rec) != _node(match.rec)
    if changed:
        note = f"Взята строка {_name(total.rec)}, а не {_name(match.rec)}: она {how}."
        match = replace(total, rec=view.idx[total.key], confidence="MEDIUM", source="formula")
    apart, periods, lone = found["apart"], found["periods"], found["lone"]
    # Решение - по всей книге, а говорим о пустых периодах только внутри спрошенного.
    if period := getattr(view, "period", None):
        periods = [p for p in periods if _in_period(p, period)]
    if apart:
        gaps.append(f"в неё не входят (или неясно) строки {_names(apart)}")
    if periods:
        more = f" и ещё {len(periods) - 6}" if len(periods) > 6 else ""
        gaps.append(f"она не заполнена в периодах {', '.join(periods[:6])}{more}")
    gap = ""
    if lone:
        gap = (
            f"весь долг не доказан ({WHAT[role]}): по графику кредита {_name(lone)} своя "
            f"строка не найдена, взята {_name(total.rec)}"
        )
    elif gaps:
        gap = (
            f"весь долг не доказан ({WHAT[role]}): взята строка {_name(total.rec)}, она {how}; "
            + "; ".join(gaps)
        )
    # Другого решения о траншах у этой строки не остаётся.
    match = replace(match, tranches=0, total_key=None, total_rec=None)
    return done(
        "partial" if gap else "replaced" if changed else "proven",
        f"{found['how']} unexplained={len(apart)} empty_periods={len(periods)}",
        {**selected, role: match},
        gap,
        note,
        unknown,
    )
