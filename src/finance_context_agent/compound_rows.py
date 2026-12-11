"""План чтения нескольких строк с явно указанными периодами и листами."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Literal

from finance_context_agent.clients.llm import ModelError
from finance_context_agent.clients.ranker import Margins, decide_margin
from finance_context_agent.parts import blank_spans
from finance_context_agent.periods import PERIOD_TOKEN, period_spans
from finance_context_agent.routing import (
    SLOT_PERIOD,
    SlotValue,
    Subject,
    _words,
    bind_slot,
    label_spans,
    without_nested_labels,
)
from finance_context_agent.sheets import quoted_sheet_spans

logger = logging.getLogger(__name__)
# Одно решение CLM, не больше трёх раздельных чтений внутри бюджета хода.
ROW_PARTS_MAX = 3


@dataclass(frozen=True)
class BoundRowPart:
    ident: str
    row: dict[str, Any]
    periods: tuple[str, ...]


@dataclass(frozen=True)
class RowPartsResolution:
    status: Literal["accepted", "ambiguous", "failed"]
    parts: tuple[BoundRowPart, ...] = ()


def prepare_row_parts(
    question: str, catalog: list[dict[str, Any]],
) -> tuple[BoundRowPart, ...] | None:
    """Собирает предложение из формальных отрезков, не решает смысл."""
    text = _words(question)
    sheet_hits = [SlotValue(name.strip(), a, b) for name, a, b in quoted_sheet_spans(text)]
    sheets = {_words(str(r["sheet"])) for r in catalog if r.get("sheet")}
    if any(item.text not in sheets for item in sheet_hits):
        logger.info("row parts skipped reason=unknown_sheet")
        return None
    sheet_positions = [(s.start, s.end) for s in sheet_hits]
    labels = {
        str(row.get("label") or "") for row in catalog
        if row.get("row_key") and row.get("axis_ids") and row.get("label")
    }
    hits, _ = without_nested_labels([
        (label, a, b) for label in sorted(labels)
        for a, b in label_spans(question, label)
        if not any(a < right and left < b for left, right in sheet_positions)
    ])
    ordered = sorted(hits, key=lambda x: (x[1], x[2]))
    if not 2 <= len(ordered) <= ROW_PARTS_MAX or any(
        current[2] > later[1] for current, later in zip(ordered, ordered[1:], strict=False)
    ):
        logger.info("row parts skipped reason=occurrence_bounds count=%d", len(ordered))
        return None
    subjects = [
        Subject(f"row{i}", "row", start, end)
        for i, (_, start, end) in enumerate(ordered, 1)
    ]
    period_text = blank_spans(text, [*sheet_positions, *((a, b) for _, a, b in ordered)])
    spans = period_spans(period_text)
    if not spans or any(not PERIOD_TOKEN.fullmatch(value) for value, _, _ in spans):
        logger.info("row parts skipped reason=period_not_formal")
        return None
    periods = [SlotValue(value.upper().replace("-Q", "Q"), a, b) for value, a, b in spans]
    period_slots, period_missing = bind_slot(SLOT_PERIOD, subjects, periods)
    sheet_slots, sheet_missing = bind_slot("sheet", subjects, sheet_hits)
    if period_missing or sheet_missing:
        logger.info("row parts skipped reason=scope_ambiguous")
        return None
    parts: list[BoundRowPart] = []
    for subject, (label, _, _) in zip(subjects, ordered, strict=True):
        scoped = sheet_slots.get(subject.id)
        named = set(scoped.values) if scoped else set()
        matches = [
            row for row in catalog if str(row.get("label") or "") == label
            and row.get("row_key") and row.get("axis_ids")
            and (not named or _words(str(row.get("sheet") or "")) in named)
        ]
        if len(matches) != 1:
            logger.info("row parts skipped reason=place_ambiguous matches=%d", len(matches))
            return None
        periods_for_part = period_slots[subject.id].values
        parts.append(BoundRowPart(subject.id, matches[0], periods_for_part))
    logger.info("row parts proposed count=%d", len(parts))
    return tuple(parts)


async def resolve_row_parts(
    ranker: Any, question: str, parts: tuple[BoundRowPart, ...], margins: Margins,
) -> RowPartsResolution:
    """Подтверждает ровно предложенный план или не читает ни одного его числа."""
    description = "; ".join(
        f"{part.row['label']}, лист «{part.row['sheet']}», периоды {', '.join(part.periods)}"
        for part in parts
    )
    choices = {
        "parts": f"Нужны только независимые значения строк в точности по плану: {description}",
        "none": (
            "План неверный или неполный: другой лист/строка/период, нужна операция, "
            "формула, другая книга или другой ответ."
        ),
    }
    try:
        replies = await ranker.choose_many(question, {"parts": (
            "Полностью ли план описывает запрос? Не подтверждай частичное совпадение.", choices,
        )})
        decision = decide_margin(
            dict(replies["parts"].probabilities), set(choices), menu_open=False, margins=margins,
        )
    except (ModelError, TimeoutError, KeyError) as exc:
        logger.warning("row parts choice failed reason=model_error type=%s", type(exc).__name__)
        return RowPartsResolution("failed")
    if decision.get("act") == "take" and decision.get("key") == "parts":
        logger.info("row parts choice accepted count=%d", len(parts))
        return RowPartsResolution("accepted", parts)
    logger.info("row parts choice declined reason=not_confirmed")
    return RowPartsResolution("ambiguous")
