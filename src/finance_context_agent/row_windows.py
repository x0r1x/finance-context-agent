"""Длительность ряда и полнота входов для одного календарного окна."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from finance_context_agent.annual_rows import (
    _REFER,
    _a1,
    _reference,
)
from finance_context_agent.annual_rows import (
    covers_quarters as covers_quarters,
)
from finance_context_agent.annual_rows import (
    prove_quarter_pair as prove_quarter_pair,
)
from finance_context_agent.calculate import calculate
from finance_context_agent.citations import formula_body, formula_text_of
from finance_context_agent.periods import quarter_window
from finance_context_agent.text_numbers import fold_decimal, observation_unit_text


@dataclass(frozen=True)
class RowWindow:
    kind: str
    keys: tuple[str, ...]


def row_window(text: str) -> RowWindow | None:
    window = quarter_window(text)
    return RowWindow(*window) if window else None


def window_label(label: str) -> str:
    """Оформительский маркер списка перед подписью не образует другой показатель."""
    return re.sub(r"^\s*[-–—•]\s+", "", label).strip()


def unique_quarter_place(
    rows: list[dict[str, Any]], axes: list[dict[str, Any]], keys: tuple[str, ...],
) -> dict[str, Any] | None:
    """Единственное полное место, если остальные доказуемо вне запрошенных кварталов."""
    if len(keys) != 4 or len(set(keys)) != 4:
        return None
    available = []
    for row in rows:
        ids = row.get("axis_ids") or ()
        own = [a for a in axes if a.get("id") in ids]
        if (
            len(ids) != 1 or len(own) != 1 or not own[0].get("periods")
            or own[0].get("sheet") not in (None, "", row.get("sheet"))
        ):
            return None
        axis = own[0]
        if covers_quarters(axis, keys):
            available.append(row)
        elif any(point.get("period_key") in keys for point in axis["periods"]):
            # Частичная/противоречивая ось остаётся альтернативой, не отбрасываем.
            return None
    return available[0] if len(available) == 1 else None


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

_LINEAR_PAIR = re.compile(rf"(?P<left>{_REFER})(?P<op>[+-])(?P<right>{_REFER})", re.I)


def row_formula_terms(
    item: dict[str, Any], row: dict[str, Any], catalog: list[dict[str, Any]],
) -> list[dict[str, str]]:
    """Подписываем указанные формулой входы на том же листе и оси; не вычисляем их."""
    source = item.get("source") or {}
    origin = _a1(str(source.get("cell") or ""))
    formula = formula_body(formula_text_of(item))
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
