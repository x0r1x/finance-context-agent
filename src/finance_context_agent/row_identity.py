"""Проверка равенства из строк книги: «Долг на начало + Займы - Погашение = Долг».

Равенство пишет человек подписями книги, код читает в нём только формальное: знаки, «=» и
«на начало» (значение прошлого периода). Какие строки связаны по смыслу, код не угадывает.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Iterable
from dataclasses import dataclass, field, replace
from decimal import Decimal
from typing import Any

from finance_context_agent.routing import bounded_spans
from finance_context_agent.select import markdown_table
from finance_context_agent.text_numbers import fold_decimal

logger = logging.getLogger(__name__)

_TERM = r"\x00(\d+)\x00(?:\s*\(?на\s+(начало|конец)(?:\s+(?:года|периода|квартала|месяца))?\)?)?"
_SIGN = r"(?:\+|[-−–—]|(?<!\w)плюс(?!\w)|(?<!\w)минус(?!\w))"
_SIDE = rf"{_TERM}(?:\s*{_SIGN}\s*{_TERM})*"
_CHAIN = re.compile(rf"{_SIDE}\s*=\s*{_SIDE}")
_SIGNED_TERM = re.compile(rf"(?P<sign>{_SIGN})?\s*{_TERM}")
# Знак вплотную к равенству снаружи: рядом стоит слагаемое, которого код не узнал.
_LOOSE = re.compile(rf"{_SIGN}\s*$"), re.compile(rf"^\s*(?:{_SIGN}|=)")
_NEAR = re.compile(rf"\x00\s*(?:{_SIGN}|=)|(?:{_SIGN}|=)\s*\x00")
_TOLERANCE = Decimal("0.000001")


@dataclass(frozen=True)
class Term:
    label: str
    sign: int = 1
    opening: bool = False
    left: bool = True


@dataclass
class Verdict:
    text: str = ""
    broken: list[str] = field(default_factory=list)
    checked: int = 0


def parse_identity(question: str, labels: Iterable[str]) -> list[Term] | None:
    """Слагаемые равенства; пусто - равенства нет; ``None`` - есть, но прочитано не целиком."""
    text = " ".join(question.casefold().split())
    if "=" not in text:
        return []
    known: list[str] = []
    for label in sorted({str(item).strip() for item in labels}, key=len, reverse=True):
        for start, end in reversed(bounded_spans(text, " ".join(label.casefold().split()))):
            if "\x00" in text[start:end]:
                continue
            text = f"{text[:start]}\x00{len(known)}\x00{text[end:]}"
            known.append(label)
    found = _CHAIN.search(text)
    if found is None or _LOOSE[0].search(text[:found.start()]) or (
        _LOOSE[1].search(text[found.end():])
    ):
        if _NEAR.search(text) and re.search(_SIGN, text) and len(known) > 1:
            logger.info("row identity unread labels=%d", len(known))
            return None
        return []
    terms = []
    for side, part in enumerate(found[0].split("=")):
        for match in _SIGNED_TERM.finditer(part):
            minus = (match["sign"] or "+") not in ("+", "плюс")
            terms.append(Term(
                known[int(match[2])], -1 if minus else 1, match[3] == "начало", not side,
            ))
    return terms


def _number(value: Decimal) -> str:
    if value and abs(value) < Decimal("0.01"):
        return f"{value:.2g}" if abs(value) >= Decimal("0.0001") else f"{value:f}"
    return f"{value:,.2f}".replace(",", " ").removesuffix(".00")


def _named(term: Term) -> str:
    return f"{term.label} на начало" if term.opening else term.label


def check_identity(
    terms: list[Term], values: list[dict[str, Decimal]], formulas: list[dict[str, str]],
    periods: list[str], *, unit: str = "", sheet: str = "",
) -> Verdict:
    """Равенство по каждому периоду: вывод первым, таблица после него.

    ``values`` и ``formulas`` - по слагаемым, в том же порядке. У «на начало» - прошлый период.
    """
    notes = []
    read: list[Term] = []
    for term, series in zip(terms, values, strict=True):
        numbers = [number for number in series.values() if number]
        # «- Погашение», а в книге погашение уже с минусом: вычитаем величину, а не знак.
        if term.sign < 0 and numbers and max(numbers) < 0:
            term = replace(term, sign=1)
            notes.append(f"«{term.label}» в книге записано со знаком минус, знак учтён.")
        read.append(term)
    out = _verdict(terms, read, values, formulas, periods, unit, sheet, notes)
    if notes and out.broken:
        # Отрицательным бывает и сам показатель: буквальное чтение сошлось целиком - оно и верно.
        literal = _verdict(terms, terms, values, formulas, periods, unit, sheet, [])
        out = out if literal.broken else literal
    return out


def _verdict(
    terms: list[Term], read: list[Term], values: list[dict[str, Decimal]],
    formulas: list[dict[str, str]], periods: list[str], unit: str, sheet: str, notes: list[str],
) -> Verdict:
    rows, good, bad, skipped = [], [], [], []
    for at, period in enumerate(periods):
        used = periods[at - 1] if at else ""
        points = [
            series.get(used if term.opening else period)
            for term, series in zip(read, values, strict=True)
        ]
        if any(point is None for point in points):
            # Шкала листа длиннее строк: период, где нет ни одного значения, не пропуск.
            if any(period in series for series in values):
                skipped.append(period)
            continue
        sides = [
            sum((term.sign * point for term, point in zip(read, points, strict=True)
                 if term.left is left), Decimal(0))
            for left in (True, False)
        ]
        gap = sides[0] - sides[1]
        size = max(abs(point) for point in points)
        (bad if abs(gap) > size * _TOLERANCE else good).append((period, *sides, gap))
        rows.append({
            "Период": period,
            **{
                f"{'+' if term.sign > 0 else '-'} {_named(term)}" if term.left
                else f"= {_named(term)}": _number(point)
                for term, point in zip(read, points, strict=True)
            },
            "Расхождение": _number(gap) if abs(gap) > size * _TOLERANCE else "0",
        })
    out = Verdict(broken=[item[0] for item in bad], checked=len(rows))
    if not rows:
        out.text = "Проверить равенство нечем: нет периода, где есть значения всех его строк."
        return out
    lines = []
    gaps = {_number(gap) for *_sides, gap in bad}
    if len(bad) > 1 and len(gaps) == 1:
        # Одно и то же число каждый период - скорее всего пропущенное слагаемое.
        lines.append(
            f"**Не сходится: {', '.join(item[0] for item in bad)}.** Расхождение везде одно и то "
            f"же: {gaps.pop()}. Возможно, в равенстве не хватает слагаемого."
        )
        bad = []
    for period, left, right, gap in bad:
        lines.append(
            f"**Не сходится: {period}.** Слева {_number(left)}, справа {_number(right)}, "
            f"расхождение {_number(gap)}."
        )
        same = _same_formula(read, formulas, period)
        if same:
            lines.append(
                f"В {period} у строк {same[0]} одна и та же формула `{same[1]}`: "
                "проверьте, не скопирована ли она по ошибке."
            )
    if good:
        lines.append(f"**Сходится: {', '.join(item[0] for item in good)}.**")
    if skipped:
        lines.append(f"Не проверено, нет всех значений: {', '.join(skipped)}.")
    left = " ".join(
        f"{'+' if term.sign > 0 else '-'} {_named(term)}" for term in terms if term.left
    ).removeprefix("+ ")
    right = " ".join(
        f"{'+' if term.sign > 0 else '-'} {_named(term)}" for term in terms if not term.left
    ).removeprefix("+ ")
    where = f" на листе {sheet}" if sheet else ""
    lines += [
        f"Проверено{where}: {left} = {right}." + (f" Единицы: {unit}" if unit else ""),
        *dict.fromkeys(notes),
    ]
    out.text = "\n\n".join([*lines, markdown_table(rows, order=list(rows[0])) or ""]).strip()
    return out


def _same_formula(
    terms: list[Term], formulas: list[dict[str, str]], period: str,
) -> tuple[str, str] | None:
    """Две разные строки равенства с одной формулой в этом периоде: подписи и формула."""
    seen: dict[str, str] = {}
    for term, series in zip(terms, formulas, strict=True):
        formula = "".join(str(series.get(period) or "").split())
        if not formula or term.opening:
            continue
        if formula in seen and seen[formula] != term.label:
            return f"«{seen[formula]}» и «{term.label}»", str(series[period])
        seen[formula] = term.label
    return None


def number_of(item: dict[str, Any], scaled: bool) -> Decimal | None:
    """Значение наблюдения: в шкале строки, если она у всех известна, иначе как в ячейке."""
    text = fold_decimal(item.get("value"))
    if text is None or item.get("value_status") in ("empty", "not_applicable", "error"):
        return None
    return Decimal(text) * (Decimal(str(item["scale_factor"])) if scaled else 1)
