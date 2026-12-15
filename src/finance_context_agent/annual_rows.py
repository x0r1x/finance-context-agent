"""Проверка базы годового итога по паре отдельных и накопленных кварталов."""

from __future__ import annotations

import calendar
import re
from datetime import date
from decimal import Decimal, localcontext
from typing import Any

from finance_context_agent.citations import formula_body, formula_text_of
from finance_context_agent.text_numbers import fold_decimal, observation_unit_text


def covers_quarters(axis: dict[str, Any], keys: tuple[str, ...]) -> bool:
    """Не присваиваем модельной или противоречивой дате календарный интервал."""
    if axis.get("grain") != "quarter":
        return False
    for key in keys:
        periods = [p for p in axis.get("periods") or [] if p.get("period_key") == key]
        if len(periods) != 1:
            return False
        start = 1 + (int(key[-1]) - 1) * 3
        year = int(key[:4])
        first = date(year, start, 1)
        last = date(year, start + 2, calendar.monthrange(year, start + 2)[1])
        period = periods[0]
        if (period.get("start_date") not in (None, first.isoformat())
                or period.get("end_date") not in (None, last.isoformat())):
            return False
    return True


def annual_dates_compatible(year: str, data: dict[str, Any]) -> bool:
    """Дата не должна противоречить годовому зерну; финансовый год может быть не календарным."""
    try:
        start, end = (
            date.fromisoformat(data[field]) if data.get(field) else None
            for field in ("start_date", "end_date")
        )
    except (TypeError, ValueError):
        return False
    if start is not None and end is not None:
        return (end - start).days in {364, 365} and int(year) in {start.year, end.year}
    return all(abs(day.year - int(year)) <= 1 for day in (start, end) if day is not None)


# Узкая формула сброса: ни ссылки на другие листы, ни имена, ни функции во входах.
_REFER = (r"(?:\$?[A-Z]{1,3}\$?[1-9]\d{0,6}|"
          r"R(?:\[-?\d{1,7}\]|[1-9]\d{0,6})?C(?:\[-?\d{1,5}\]|[1-9]\d{0,4})?)")
_RESET = re.compile(
    rf'IF\((?P<flag>{_REFER})=(?:"1"|1)[,;](?P<one>{_REFER})[,;]'
    rf'(?P<current>{_REFER})-(?P<previous>{_REFER})\)', re.IGNORECASE,
)
_A1_TOKEN = re.compile(r"\$?([A-Z]{1,3})\$?([1-9]\d{0,6})", re.IGNORECASE)
_RC_TOKEN = re.compile(r"R(\[-?\d+\]|\d+)?C(\[-?\d+\]|\d+)?", re.IGNORECASE)


def _a1(text: str) -> tuple[int, int] | None:
    match = _A1_TOKEN.fullmatch(text)
    if not match:
        return None
    col = 0
    for letter in match[1].upper():
        col = col * 26 + ord(letter) - ord("A") + 1
    row = int(match[2])
    return (row, col) if col <= 16384 and row <= 1048576 else None


def _reference(text: str, origin: tuple[int, int]) -> tuple[int, int] | None:
    match = _RC_TOKEN.fullmatch(text)
    if match is None:
        return _a1(text)
    values = tuple(
        coord if spec is None else coord + int(spec[1:-1]) if spec.startswith("[") else int(spec)
        for coord, spec in zip(origin, match.groups(), strict=True)
    )
    row, col = values
    return (row, col) if 1 <= row <= 1048576 and 1 <= col <= 16384 else None


def year_quarter_keys(year: str) -> tuple[str, ...]:
    return tuple(f"{year}Q{q}" for q in range(1, 5))


def _proof_values(points: list[dict[str, Any]]) -> list[Decimal] | None:
    values = []
    for point in points:
        token = fold_decimal(point.get("value"))
        if point.get("value_status") not in {"cached", "zero_explicit"} or token is None:
            return None
        if not re.fullmatch(r"-?\d{1,32}(?:\.\d{1,32})?", token):
            return None
        values.append(Decimal(token))
    return values


def prove_quarter_pair(
    year: str, quarters: list[dict[str, Any]], cumulative: list[dict[str, Any]],
) -> bool:
    """Доказать разложение на оси. Не определяет, является ли показатель потоком."""
    if (
        not re.fullmatch(r"(?:19|20)\d\d", year) or len(quarters) not in {4, 5}
        or len(cumulative) != 5
    ):
        return False
    keys = year_quarter_keys(year)
    with_boundary = (f"{int(year)-1}Q4", *keys)
    from_points = {point.get("period_id"): point for point in quarters}
    earlier = {point.get("period_id"): point for point in cumulative}
    if (set(from_points) not in (set(keys), set(with_boundary))
            or set(earlier) != set(with_boundary)):
        return False
    if len(from_points) != len(quarters) or len(earlier) != len(cumulative):
        return False
    left = [from_points[key] for key in keys]
    right = [earlier[key] for key in with_boundary]
    respective = [left, right]
    if any(len({p.get("row_key") for p in series}) != 1 for series in respective):
        return False
    all_points = left + right
    unit, scale = all_points[0].get("unit"), all_points[0].get("scale_factor")
    sheet = (all_points[0].get("source") or {}).get("sheet")
    axis = (all_points[0].get("timeline") or {}).get("axis_id")
    if (
        not sheet or not axis or left[0].get("row_key") == right[0].get("row_key")
        or not isinstance(unit, dict) or unit.get("kind") not in {"money", "count"}
        or scale not in {1, 1000, 1000000, 1000000000}
        or not observation_unit_text(all_points[0], require_currency=True)
        or any(
            p.get("unit") != unit or p.get("scale_factor") != scale
            or (p.get("source") or {}).get("sheet") != sheet
            or (p.get("timeline") or {}).get("axis_id") != axis
            for p in all_points
        )
    ):
        return False
    lv, rv = _proof_values(left), _proof_values(right)
    if lv is None or rv is None or rv[0] == 0:
        return False  # Иначе кэш не отличает ветку сброса от вычитания.
    with localcontext() as ctx:
        ctx.prec = 70
        if lv != [rv[1], *(rv[i] - rv[i-1] for i in range(2, 5))]:
            return False
    control = set()
    for i, point in enumerate(left, 1):
        output = _a1((point.get("source") or {}).get("cell") or "")
        cur = _a1((right[i].get("source") or {}).get("cell") or "")
        prev = _a1((right[i-1].get("source") or {}).get("cell") or "")
        formula = formula_body(formula_text_of(point))
        if (
            output is None or cur is None or prev is None or output[0] == cur[0]
            or output[1] != cur[1] or prev != (cur[0], cur[1] - 1)
            or len(formula) > 256 or not (guard := _RESET.fullmatch(re.sub(r"\s+", "", formula)))
        ):
            return False
        flag = _reference(guard["flag"], output)
        if (
            flag is None or flag[1] != output[1] or flag[0] in {output[0], cur[0]}
            or _reference(guard["one"], output) != cur
            or _reference(guard["current"], output) != cur
            or _reference(guard["previous"], output) != prev
        ):
            return False
        control.add((flag[0], output[0]))
    return len(control) == 1
