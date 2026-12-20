"""Distinguish components of one period from a flow across periods."""

from __future__ import annotations

import re
from datetime import date

from .data_contract import Gap, by_period, norm, source_label
from .period_scope import source_interval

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
_OPEN = re.compile(r"\b(?:на начало|начальн\w*|opening|beginning|at (?:the )?start)\b")
_CLOSE = re.compile(r"\b(?:на конец|конечн\w*|closing|ending|at (?:the )?end)\b")
_NONADDITIVE = re.compile(
    r"\b(?:маржа|доля|ставка|коэффициент|цена|средн\w*|margin|ratio|rate|price|average|per)\b|%"
)
_BASIS = {
    "year_to_date": re.compile(
        r"\b(?:накопительн\w*|нарастающим итогом|с начала года|ytd|year[ -]to[ -]date)\b"
    ),
    "standalone_quarter": re.compile(r"\b(?:за (?:квартал|кв)|квартальн\w*|quarterly)\b"),
    "full_year": re.compile(r"\b(?:за год|годов\w*|annual|full[ -]year)\b"),
}
_TOTAL = re.compile(r"\b(?:итого|всего|total|subtotal)\b")


def _interval(citation):
    try:
        start, end = map(date.fromisoformat, source_interval(citation))
    except (TypeError, ValueError):
        raise Gap("Нет подтверждённых границ интервала для суммы", "missing") from None
    if start > end:
        raise Gap("Неверные границы интервала для суммы")
    return start, end


def _role(c):
    """A column interval can also be shared by opening and closing balances."""
    label, path = norm(c["label"]), norm(source_label(c))
    if _NONADDITIVE.search(path):
        raise Gap("Не подтверждена аддитивность показателя")
    for basis, pattern in _BASIS.items():
        if pattern.search(path):
            if not by_period(c["timeline"], basis):
                raise Gap("Базис в подписи не согласуется с датами интервала")
            label = norm(pattern.sub(" ", label)).strip(" .,-()")
    opening, closing = _OPEN.search(path), _CLOSE.search(path)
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
            label = norm(source_label(c))
            if (c["row_key"], span) in rows or (label, span) in labels:
                raise Gap("Нельзя складывать перекрывающиеся периоды одной статьи")
            rows.add((c["row_key"], span))
            labels.add((label, span))
            roles.add(_role(c))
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
