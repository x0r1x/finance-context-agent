"""Свойства ряда по непустым точкам. Считает только код, значения - в единицах книги."""

from __future__ import annotations

import logging
import re
from collections.abc import Sequence
from decimal import Decimal, InvalidOperation, localcontext
from statistics import median
from typing import Any

from finance_context_agent.analyst.periods import calendar
from finance_context_agent.analyst.series import Point, Series, ToolError

logger = logging.getLogger(__name__)

_SUM_NOTE = "сумма осмысленна только для потоков, не для остатков на дату"
_BASE = "база <= 0, процент не считается"
_PARTIAL = "у ряда есть только часть периодов: о соседних периодах по нему судить нельзя"
_SCOPE = "min, max, avg, median, sum - только по выбранным периодам; по всему ряду - whole_row"


def tidy(value: Decimal, places: int = 10) -> Decimal:
    """Хвост деления не нужен: не больше places знаков после запятой."""
    if value.as_tuple().exponent >= -places:
        return value
    try:
        return value.quantize(Decimal(1).scaleb(-places))
    except InvalidOperation:  # число длиннее точности контекста - отдаём как есть
        return value


def _point(point: Point) -> dict[str, Any]:
    return {"key": point.key, "value": point.value, "cell": point.cell}


def _percent(change: Decimal, base: Decimal, target: dict[str, Any]) -> None:
    if base > 0:
        target["change_pct"] = tidy(change / base * 100, 4)
    else:
        target["change_pct_reason"] = _BASE


def _cagr(series: Series, first: int, last: int, out: dict[str, Any]) -> None:
    cal = calendar(series)
    start, end = series.points[first].value, series.points[last].value
    months = cal.spans[last][1] - cal.spans[first][1]
    if cal.kind == "index":
        out["cagr_reason"] = "у ряда нет календаря, темп за год не считается"
    elif months < 12:
        out["cagr_reason"] = "между концами меньше года"
    elif start <= 0 or end <= 0:
        out["cagr_reason"] = "на одном из концов значение <= 0"
    else:
        power = Decimal(12) / Decimal(months)
        out["cagr_pct"] = tidy(((end / start) ** power - 1) * 100, 4)


def describe(series: Series, keys: Sequence[str] | None = None) -> dict[str, Any]:
    """Начало, конец, изменение, темп, крайние значения, направление и переломы."""
    wanted = None if keys is None else set(keys)
    if wanted is not None and (unknown := wanted - {p.key for p in series.points}):
        raise ToolError("unknown_period", f"В ряду нет периодов {', '.join(sorted(unknown))[:80]}.")
    picked = [i for i, p in enumerate(series.points) if wanted is None or p.key in wanted]
    filled = [i for i in picked if series.points[i].value is not None]
    out: dict[str, Any] = {
        "count": len(filled),
        "missing": [series.points[i].key for i in picked if series.points[i].value is None],
    }
    everything = [p for p in series.points if p.value is not None]
    if everything and len(filled) < len(everything):
        out["whole_row"] = _whole(everything, series.partial)
    if not filled:
        logger.info("analyst stats empty periods=%d", len(picked))
        out["reason"] = "в выбранных периодах нет значений"
        return out
    with localcontext() as context:
        context.prec = 34
        _fill(series, filled, out)
    if "whole_row" in out:
        out["scope"] = _SCOPE
    return out


def _sign_changes(points: Sequence[Point]) -> list[str]:
    flips, last = [], 0
    for point in points:
        sign = (point.value > 0) - (point.value < 0)
        if sign and last and sign != last:
            flips.append(point.key)
        last = sign or last
    return flips


def _whole(points: Sequence[Point], partial: bool) -> dict[str, Any]:
    """Весь ряд коротко: чтобы по части периодов не делали выводов обо всех."""
    out: dict[str, Any] = {"first": _point(points[0]), "last": _point(points[-1])}
    for name, pick in (("min", min), ("max", max)):
        out[name] = _point(pick(points, key=lambda p: p.value))
    if partial:
        return out
    out["sign_changes"] = _sign_changes(points)
    best, start = (0, 0), 0
    for i in range(1, len(points) + 1):
        if i == len(points) or points[i].value != points[start].value:
            if i - 1 - start > best[1] - best[0]:
                best = (start, i - 1)
            start = i
    if best[1] > best[0]:
        first, last = points[best[0]], points[best[1]]
        out["flat"] = {"from": first.key, "to": last.key, "value": first.value, "key": first.key}
    return out


def _neighbours(series: Series, filled: list[int]) -> tuple[list[Point], bool]:
    """Отрезок от первой до последней выбранной точки целиком и пропущено ли в нём что-то."""
    shape = {re.sub(r"\d", "9", series.points[i].key) for i in filled}
    span = [
        p
        for p in series.points[filled[0] : filled[-1] + 1]
        if p.value is not None and re.sub(r"\d", "9", p.key) in shape
    ]
    return span, len(span) > len(filled)


def _fill(series: Series, filled: list[int], out: dict[str, Any]) -> None:
    points = [series.points[i] for i in filled]
    values = [p.value for p in points]
    points_only = series.kind in ("rate", "ratio")
    out["first"], out["last"] = _point(points[0]), _point(points[-1])
    for name, pick in (("min", min), ("max", max)):
        best = pick(values)
        found = [p for p in points if p.value == best]
        out[name] = {
            "value": best, "keys": [p.key for p in found], "cells": [p.cell for p in found],
        }
    out["avg"] = tidy(sum(values, Decimal(0)) / len(values))
    out["median"] = tidy(median(values))
    if series.kind not in ("rate", "ratio", "price"):
        out["sum"] = sum(values, Decimal(0))
        out["sum_note"] = _SUM_NOTE
    out["zeros"] = [p.key for p in points if p.value == 0]
    if len(out["zeros"]) == len(points):
        out["reason"] = "все значения нулевые"
    if len(points) < 2:
        out["reason"] = "один период со значением: изменения и направления нет"
        return

    change = values[-1] - values[0]
    out["change"] = change
    if points_only:
        out["change_unit"] = "пункты: разность значений ряда"
        out["change_pct_reason"] = out["cagr_reason"] = "для ставки и коэффициента - в пунктах"
    else:
        _percent(change, values[0], out)
        _cagr(series, filled[0], filled[-1], out)

    if series.partial:
        out["neighbors"] = _PARTIAL
        return
    # О соседних периодах говорим только по сплошному отрезку, не по выбранным точкам.
    span, sparse = _neighbours(series, filled)
    steps = []
    for before, after in zip(span, span[1:], strict=False):
        step = {"key": after.key, "prev_key": before.key, "change": after.value - before.value}
        if not points_only:
            _percent(step["change"], before.value, step)
        steps.append(step)
    if sparse:
        out["neighbors"] = (
            f"направление, переломы и крупнейшие шаги - по всем периодам ряда от {span[0].key} "
            f"до {span[-1].key}, а не только по выбранным"
        )
    else:
        out["steps"] = steps

    changes = [step["change"] for step in steps]
    up, down = any(c > 0 for c in changes), any(c < 0 for c in changes)
    out["direction"] = (
        "меняется" if up and down else "растёт" if up else "падает" if down else "без изменений"
    )
    turns, trend = [], 0
    for step in steps:
        sign = (step["change"] > 0) - (step["change"] < 0)
        if sign and trend and sign != trend:
            turns.append(step["prev_key"])
        trend = sign or trend
    out["turns"] = turns
    for name, pick, sign in (("biggest_rise", max, 1), ("biggest_fall", min, -1)):
        best = pick(changes)
        out[name] = (
            {"keys": [s["key"] for s in steps if s["change"] == best], "change": best}
            if best * sign > 0 else None
        )
    out["sign_changes"] = _sign_changes(span)
