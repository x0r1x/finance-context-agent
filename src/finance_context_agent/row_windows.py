"""Длительность ряда и полнота входов для одного календарного окна."""

from __future__ import annotations

import calendar
import re
from dataclasses import dataclass
from datetime import date
from decimal import Decimal, localcontext
from typing import Any

from finance_context_agent.calculate import calculate
from finance_context_agent.periods import quarter_window
from finance_context_agent.text_numbers import fold_decimal, observation_unit_text


@dataclass(frozen=True)
class RowWindow:
    kind: str
    keys: tuple[str, ...]


def row_window(text: str) -> RowWindow | None:
    window = quarter_window(text)
    return RowWindow(*window) if window else None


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


def window_points(
    keys: tuple[str, ...], items: list[dict[str, Any]], axis: str, row: str, sheet: str,
) -> list[dict[str, Any]]:
    """Ровно одно наблюдение на точку, не из соседней строки, оси или места."""
    points = []
    addresses = set()
    for key in keys:
        found = [item for item in items if item.get("period_id") == key]
        if len(found) != 1:
            return []
        point = found[0]
        source = point.get("source") or {}
        coordinates = source.get("cell")
        if (
            point.get("row_key") != row or (point.get("timeline") or {}).get("axis_id") != axis
            or source.get("sheet") != sheet or not coordinates or coordinates in addresses
        ):
            return []
        addresses.add(coordinates)
        points.append(point)
    return points if len(points) == len(items) else []


def complete_sum(
    keys: tuple[str, ...], items: list[dict[str, Any]], axis: str, row: str, sheet: str,
) -> dict[str, Any] | None:
    """Только после подтверждения аддитивности; пустота не является нулём."""
    points = window_points(keys, items, axis, row, sheet)
    if len(points) != 2:
        return None
    unit, scale = points[0].get("unit"), points[0].get("scale_factor")
    if (
        not isinstance(unit, dict) or unit.get("kind") not in {"money", "count"}
        or scale not in {1, 1000, 1000000, 1000000000}
        or not observation_unit_text(points[0], require_currency=True)
        or any(
            x.get("unit") != unit or x.get("scale_factor") != scale
            or x.get("value_status") not in {"cached", "zero_explicit"}
            or fold_decimal(x.get("value")) is None
            for x in points
        )
    ):
        return None
    done = calculate("left+right", dict(zip(("left", "right"), points, strict=True)))
    return done if done.get("ok") else None

# Узкая формула сброса: ни ссылки на другие листы, ни имена, ни функции во входах.
_REFER = (r"(?:\$?[A-Z]{1,3}\$?[1-9]\d{0,6}|"
          r"R(?:\[-?\d{1,7}\]|[1-9]\d{0,6})?C(?:\[-?\d{1,5}\]|[1-9]\d{0,4})?)")
_RESET = re.compile(
    rf'=IF\((?P<flag>{_REFER})=(?:"1"|1)[,;](?P<one>{_REFER})[,;]'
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
        formula = (point.get("formula") or {}).get("text") or ""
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


_LINEAR_PAIR = re.compile(rf"=(?P<left>{_REFER})(?P<op>[+-])(?P<right>{_REFER})", re.I)


def row_formula_terms(
    item: dict[str, Any], row: dict[str, Any], catalog: list[dict[str, Any]],
) -> list[dict[str, str]]:
    """Подписываем указанные формулой входы на том же листе и оси; не вычисляем их."""
    source = item.get("source") or {}
    origin = _a1(str(source.get("cell") or ""))
    formula = str((item.get("formula") or {}).get("text") or "")
    axis = (item.get("timeline") or {}).get("axis_id")
    sheet = str(row.get("sheet") or "")
    if origin is None or not sheet or "|" in sheet or not axis or len(formula) > 160:
        return []
    match = _LINEAR_PAIR.fullmatch(re.sub(r"\s+", "", formula))
    if not match:
        return []
    terms: list[dict[str, str]] = []
    for key in ("left", "right"):
        coord = _reference(match[key], origin)
        if coord is None or coord == origin or coord[1] != origin[1]:
            return []
        parts = [
            str(r["label"])[:100] for r in catalog if r.get("label")
            and r.get("sheet") == sheet and r.get("hidden") is not True
            and axis in (r.get("axis_ids") or ())
            and str(r.get("row_key") or "").rsplit("|", 2)[:2] == [sheet, str(coord[0])]
        ]
        if len(parts) != 1:
            return []
        terms.append({"sign": "+" if key == "left" else match["op"], "label": parts[0]})
    return terms
