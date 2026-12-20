"""Distinguish components of one period from a flow across periods."""

from __future__ import annotations

import calendar
import re
from datetime import date

from .data_contract import Gap, norm, source_label
from .period_scope import (
    YTD_PATTERN,
    canonical_dates,
    date_constraints,
    source_interval,
    verified_bases,
)

# observation-2 does not publish a stock/flow type. Only recognise whole
# flow names. A currency, column span or word in a request is
# insufficient (e.g. "Revenue per unit", "Остаток выручки на начало").
_FLOW = re.compile(
    r"(?:(?:чист|валов|операционн|инвестиционн|финансов)(?:ая|ые|ый) )?"
    r"(?:выручка|продажи|поступления|сборы|выплаты|платежи|доходы|расходы|прибыль|"
    r"денежный поток)(?: от (?:реализации|продажи?)(?: товаров| услуг| продукции)?)?|"
    r"(?:(?:net|gross|operating|investing|financing|free) )?"
    r"(?:(?:sales )?revenue|sales|receipts|payments|expenses|income|profit|cash[ -]?flow)|"
    r"ebitda|capex"
)
_STOCK = re.compile(
    r"\b(?:остат(?:ок|к\w*)|сальдо|долг|задолженность|запасы|активы|пассивы|"
    r"денежные средства|дебиторка|кредиторка|кредиты|займы|облигации|balances?|"
    r"as of|outstanding|debt|loans?|bonds?|assets|liabilities|inventory|receivables|"
    r"payables|cash(?![ -]?flow))\b"
)
_OPEN = re.compile(
    r"\b(?:на начало|начальн\w*|входящ\w*|opening|beginning|at (?:the )?start|brought forward)\b"
)
_CLOSE = re.compile(
    r"\b(?:на конец|конечн\w*|исходящ\w*|closing|ending|at (?:the )?end|carried forward)\b"
)
_NONADDITIVE = re.compile(
    r"\b(?:маржа|доля|ставка|коэффициент|цена|средн\w*|margin|ratio|rate|price|average|per)\b|%"
)
_CUMULATIVE = rf"(?:{YTD_PATTERN}|нарастающ\w*|накопл\w*|накопительн\w*|cumulativ\w*)"
_BASIS = {
    "standalone_quarter": re.compile(
        rf"\b(?:(?:не|not) {_CUMULATIVE}|за (?:квартал|кв)|квартальн\w*|quarterly)\b"
    ),
    "year_to_date": re.compile(rf"\b{_CUMULATIVE}\b"),
    "full_year": re.compile(r"\b(?:за год|годов\w*|annual|full[ -]year)\b"),
}
_TOTAL = re.compile(r"\b(?:итого|всего|total|subtotal)\b")
_MONTHS = re.compile(
    r"\b(?:(?:за|for) )?(?:(\d{1,3})[ -]?(?:[мm]|мес(?:яц\w*)?|months?)|"
    r"(?:([а-яa-z]+)[ -])?(?:мес(?:яц\w*)?|months?))\b"
)
_COUNTS = {
    word: n
    for words in (
        "один два три четыре пять шесть семь восемь девять десять одиннадцать двенадцать",
        "one two three four five six seven eight nine ten eleven twelve",
    )
    for n, word in enumerate(words.split(), 1)
}


def _interval(citation):
    try:
        start, end = map(date.fromisoformat, source_interval(citation))
    except (TypeError, ValueError):
        raise Gap("Нет подтверждённых границ интервала для суммы", "missing") from None
    if start > end:
        raise Gap("Неверные границы интервала для суммы")
    return start, end


def _article(c, path, span):
    """Remove only calendar qualifiers independently confirmed by the source."""
    label = norm(c["label"])
    for basis, pattern in _BASIS.items():
        if pattern.search(path):
            if basis not in verified_bases(c):
                raise Gap("Базис в подписи не согласуется с датами интервала")
            label, path = pattern.sub(" ", label), pattern.sub(" ", path)
    start, end = span
    for digits, word in _MONTHS.findall(path):
        count = int(digits) if digits else _COUNTS.get(word)
        if (
            start.day != 1
            or end.day != calendar.monthrange(end.year, end.month)[1]
            or count != 12 * (end.year - start.year) + end.month - start.month + 1
        ):
            raise Gap("Срок в подписи не подтверждён границами интервала", "missing")
    return tuple(norm(_MONTHS.sub(" ", s)).strip(" .,-()/") for s in (label, canonical_dates(path)))


def _role(c, label, path):
    """A column interval can also be shared by opening and closing balances."""
    if _NONADDITIVE.search(path):
        raise Gap("Не подтверждена аддитивность показателя")
    spans, dates = date_constraints(path)
    start, end = source_interval(c)
    if spans and spans != {(start, end)}:
        raise Gap("Интервал в подписи расходится с датами источника")
    if len(dates) > 1 or dates - {start, end}:
        raise Gap("Дата в подписи не подтверждена границами периода")
    if not dates and re.search(r"\b(?:as of|as at|на (?=\d))\b", path):
        raise Gap("Не подтверждена дата остатка", "missing")
    opening = _OPEN.search(path) or (start != end and start in dates)
    closing = _CLOSE.search(path) or end in dates
    if opening and closing:
        raise Gap("Противоречивые даты остатка")
    if opening or closing:
        return "opening" if opening else "closing"
    if _STOCK.search(label):
        return "stock"
    if _FLOW.fullmatch(label) and not _STOCK.search(path):
        return "flow"
    return "component"


def check_sum(operands, sources):
    """Check every occurrence even if citation deduplication hid repeated inputs."""
    cells, rows, labels = set(), set(), set()
    intervals = []
    roles = set()
    for item in operands:
        span = _interval(item["citation"])
        intervals.append(span)
        if "lineage" in item and (item.get("reused_source") is not False or not item["lineage"]):
            raise Gap("Не подтверждён однократный учёт источников производной величины")
        for c in item.get("lineage", [item["citation"]]):
            if _interval(c) != span:
                raise Gap("Не подтверждён интервал производной величины", "missing")
            cell = (norm(c["sheet"]), c["cell"].replace("$", ""))
            if cell in cells:
                raise Gap("Повторное включение исходной ячейки в сумму")
            cells.add(cell)
            path = norm(source_label(c))
            label, article = _article(c, path, span)
            if (c["row_key"], span) in rows or (article, span) in labels:
                raise Gap("Нельзя складывать перекрывающиеся периоды одной статьи")
            rows.add((c["row_key"], span))
            labels.add((article, span))
            roles.add(_role(c, label, path))
    if len(set(intervals)) == 1:
        if roles & {"opening", "closing", "stock"} and len(roles) > 1:
            raise Gap("Нельзя складывать остатки на разные даты или остаток и движение")
        if len(sources) > 1 and any(_TOTAL.search(norm(c["label"])) for c in sources):
            raise Gap("Не подтверждён состав итоговой статьи", "missing")
        return
    ordered = sorted(intervals)
    for left, right in zip(ordered, ordered[1:], strict=False):
        if right[0] <= left[1]:
            raise Gap(
                f"Нельзя складывать перекрывающиеся периоды "
                f"{left[0]}–{left[1]} и {right[0]}–{right[1]}"
            )
    if roles != {"flow"}:
        raise Gap("Для суммы по периодам нужен подтверждённый поток", "missing")
