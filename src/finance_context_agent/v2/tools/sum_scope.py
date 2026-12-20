"""Distinguish components of one period from a flow across periods."""

from __future__ import annotations

import calendar
import re
from datetime import date

from .data_contract import Gap, by_period, norm, source_label
from .period_scope import source_interval

# observation-2 does not publish a stock/flow type. Only recognise whole,
# unqualified flow names. A currency, column span or word in a request is
# insufficient (e.g. "Revenue per unit", "Остаток выручки на начало").
_FLOW = re.compile(
    r"(?:выручка|поступления)(?: от (?:реализации|продаж))?|продажи|сборы|выплаты|"
    r"платежи|доходы|расходы|(?:(?:чистая|валовая|операционная) )?прибыль|"
    r"(?:чистый |операционный |инвестиционный |финансовый )?денежный поток|"
    r"(?:sales )?revenue|sales|receipts|payments|expenses|ebitda|capex|"
    r"(?:(?:net|gross|operating) )?(?:income|profit)|"
    r"(?:(?:net|operating|investing|financing|free) )?cash[ -]?flow"
)
_STOCK = re.compile(
    r"\b(?:остат(?:ок|к\w*)|сальдо|долг|задолженность|запасы|активы|пассивы|"
    r"денежные средства|дебиторка|кредиторка|на (?:начало|конец)|balances?|opening|"
    r"closing|as of|debt|assets|liabilities|inventory|receivables|payables|cash(?![ -]?flow))\b"
)
_NONADDITIVE = re.compile(
    r"\b(?:маржа|доля|ставка|коэффициент|цена|средн\w*|margin|ratio|rate|price|average|per)\b|%"
)
_CUMULATIVE = re.compile(r"\b(?:накоп\w*|нарастающ\w*|с начала года|ytd|year[ -]to[ -]date)\b")
_TOTAL = re.compile(r"\b(?:итого|всего|total|subtotal)\b")


def _interval(citation):
    try:
        start, end = map(date.fromisoformat, source_interval(citation))
    except (TypeError, ValueError):
        raise Gap("Нет подтверждённых границ интервала для суммы", "missing") from None
    if start > end:
        raise Gap("Неверные границы интервала для суммы")
    return start, end


def _standalone(source):
    timeline = source["timeline"]
    start, end = _interval(source)
    month = (
        start.day == 1
        and (start.year, start.month) == (end.year, end.month)
        and end.day == calendar.monthrange(end.year, end.month)[1]
    )
    return month or by_period(timeline, "standalone_quarter") or by_period(timeline, "full_year")


def check_sum(operands, sources):
    """Check every occurrence even if citation deduplication hid repeated inputs."""
    cells, rows, labels = set(), set(), set()
    intervals = []
    stocks = set()
    for item in operands:
        span = _interval(item["citation"])
        intervals.append(span)
        if item.get("reused_source") or item.get("lineage") == []:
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
            if _NONADDITIVE.search(label):
                raise Gap("Не подтверждена аддитивность показателя")
            stocks.add(bool(_STOCK.search(label)))
    if len(set(intervals)) == 1:
        if len(stocks) > 1:
            raise Gap("Нельзя складывать остаток и движение без подтверждения их ролей")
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
    if True in stocks or any(not _FLOW.fullmatch(norm(c["label"])) for c in sources):
        raise Gap("Для суммы по периодам нужен подтверждённый поток", "missing")
    if any(_CUMULATIVE.search(norm(source_label(c))) or not _standalone(c) for c in sources):
        raise Gap("Нужны отдельные периоды без накопления", "missing")
