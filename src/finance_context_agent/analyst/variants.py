"""Варианты одного показателя: та же основа подписи и уточнение к ней, тот же лист.

Основной выбирается всегда одинаково: человек назвал уточнение - этот вариант, иначе строка без
уточнения. Нет ни того, ни другого - строки считаются частями, а не вариантами.
"""

from __future__ import annotations

import re
from decimal import Decimal

from finance_context_agent.analyst import proof
from finance_context_agent.analyst.book import Book
from finance_context_agent.analyst.series import Series

_BRACKETS = re.compile(r"\(([^()]*)\)")
_RATIO_LIMIT = 100  # значения меньше по модулю и не деньги - коэффициент или доля


def tokens(text: str) -> frozenset[str]:
    """Слова подписи или фразы, обрезанные до основы: короткие («без», «с») тоже значат."""
    return frozenset(word[:5] for word in re.findall(r"[^\W_]+", proof.fold(text)))


def parts(label: str) -> tuple[str, frozenset[str]]:
    """``(основа, слова уточнения)``. Уточнение - скобки; у сокращения заглавными («DSCR …») -
    и всё, что стоит после него."""
    words = _BRACKETS.sub(" ", label).split()
    tail: list[str] = []
    if len(words) > 1 and len(words[0]) >= 3 and words[0].isupper():
        words, tail = words[:1], words[1:]
    head = proof.fold(" ".join(words)).strip(" :,.-")
    return head, tokens(" ".join([*tail, *_BRACKETS.findall(label)]))


def _values(series: Series) -> dict[str, Decimal]:
    return {p.key: p.value for p in series.points if p.value is not None}


def _measured(series: Series) -> dict[str, Decimal]:
    """У коэффициента ноль - период без самой величины (долга ещё нет), а не худшее значение."""
    values = _values(series)
    return {k: v for k, v in values.items() if v} if _ratio(series) else values


def _ratio(series: Series) -> bool:
    return series.kind != "money" and all(abs(v) < _RATIO_LIMIT for v in _values(series).values())


def constant(series: Series) -> bool:
    """Порог, норматив, пустой ряд: одно значение во всех периодах - не вариант показателя."""
    # shortcut: узнаётся по значениям; показатель, не менявшийся ни разу, тоже выпадет.
    values = list(_values(series).values())
    return len(values) > 1 and len(set(values)) == 1


def term_of(book: Book, part: Series, whole: Series) -> bool:
    """``part`` - слагаемое ``whole``: формула ``whole`` ссылается на ячейку ``part``."""
    cells = {p.cell for p in whole.points if p.cell}
    return any(user in cells for p in part.points if p.cell for user in book.used_by(p.cell))


def family(book: Book, series: Series) -> list[Series]:
    """Другие варианты строки: с другими числами, той же природы, с того же листа."""
    head = parts(series.label)[0]
    own = (series.ref, *book.siblings.get(series.ref, ()))
    if len(head) < 3 or series.ref not in book.meta or constant(series):
        return []
    seen, found = {tuple(_values(series).items())}, []
    for other in book.rows:
        if other.ref in own or other.ref in book.apart or other.sheet != series.sheet:
            continue
        values = tuple(_values(other).items())
        if not values or values in seen or parts(other.label)[0] != head or constant(other):
            continue
        if other.grain != series.grain or _ratio(other) != _ratio(series):
            continue
        # Уточнённая строка внутри основной - её слагаемое («поправки»), а не вариант.
        qualified, plain = (other, series) if parts(other.label)[1] else (series, other)
        if not parts(plain.label)[1] and term_of(book, qualified, plain):
            continue
        seen.add(values)
        found.append(other)
    return found


def main_of(rows: list[Series], question: str) -> Series | None:
    said = tokens(question)
    named = [s for s in rows if (q := parts(s.label)[1]) and q <= said]
    if named:
        return max(named, key=lambda s: len(parts(s.label)[1]))
    return next((s for s in rows if not parts(s.label)[1]), None)


def worst(series: Series, keys: list[str]) -> tuple[str, Decimal]:
    values = _measured(series)
    key = min((k for k in keys if k in values), key=values.__getitem__)
    return key, values[key]


def differs(a: Series, b: Series) -> bool:
    """Другой вывод на общих периодах: другой знак где-то, а у коэффициента ещё другой худший
    период или другая сторона единицы."""
    left, right = _measured(a), _measured(b)
    keys = [k for k in left if k in right]
    if not keys:
        return False
    if any((left[k] < 0) != (right[k] < 0) for k in keys):
        return True
    if not _ratio(a):
        return False
    return worst(a, keys)[0] != worst(b, keys)[0] or any(
        (left[k] < 1) != (right[k] < 1) for k in keys
    )
