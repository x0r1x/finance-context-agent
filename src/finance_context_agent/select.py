"""Question shape, row fusion, and a grounded book summary."""

from __future__ import annotations

import re
from typing import Any

_SUMMARY_WORDS = ("саммари", "обзор", "пересказ")
_XLSX = re.compile(r"\S+\.xlsx\b", re.IGNORECASE)
_GREETINGS = (
    "привет",
    "здравствуйте",
    "здравствуй",
    "добрый день",
    "добрый вечер",
    "доброе утро",
    "спасибо",
    "hello",
    "hi",
)
_LIST_WORDS = ("книг", "файл", "эксел", "документ")
_LIST_ASKS = ("какие", "список", "покажи", "перечисл", "есть")
_ROW_HINTS = (
    "какой",
    "какая",
    "какое",
    "какие",
    "сколько",
    "посчита",
    "рассчита",
    "вычисл",
    "значен",
    "ячейк",
    "строк",
    "подпис",
    "лейбл",
    "показател",
    "метрик",
    "формул",
    "отношен",
)
_SUMMARY_KEYS = ("first", "last", "minimum", "maximum", "n")
_RRF_K = 60
RERANK_CAP = 8


def is_summary(question: str) -> bool:
    folded = question.casefold()
    return any(word in folded for word in _SUMMARY_WORDS)


def first_xlsx(question: str) -> str:
    found = _XLSX.search(question)
    return found.group(0) if found else ""


def is_greeting(question: str) -> bool:
    folded = " ".join(question.casefold().split())
    if is_summary(question) or len(folded) > 40:
        return False
    head = folded.strip("!.,?… ")
    if head in _GREETINGS:
        return True
    return any(head.startswith(f"{word} ") for word in _GREETINGS)


def is_book_list(question: str) -> bool:
    folded = question.casefold()
    if ".xlsx" in folded:
        return False
    if not any(word in folded for word in _LIST_WORDS):
        return False
    return any(word in folded for word in _LIST_ASKS)


def is_row_question(question: str) -> bool:
    if is_summary(question) or is_greeting(question) or is_book_list(question):
        return False
    folded = question.casefold()
    return any(hint in folded for hint in _ROW_HINTS)


def fuse_rows(
    lexical: list[dict[str, Any]],
    embedded: list[dict[str, Any]],
    *,
    limit: int = RERANK_CAP,
) -> list[dict[str, Any]]:
    """Reciprocal-rank fusion. Rank 0 is the best hit in that list."""
    scores: dict[str, float] = {}
    rows: dict[str, dict[str, Any]] = {}
    _accumulate(lexical, scores, rows)
    _accumulate(embedded, scores, rows)
    ordered = sorted(scores, key=lambda key: scores[key], reverse=True)
    return [rows[key] for key in ordered[:limit]]


def by_score(
    rows: list[dict[str, Any]], scores: list[float]
) -> tuple[list[dict[str, Any]], list[float]]:
    order = sorted(range(len(rows)), key=lambda index: scores[index], reverse=True)
    return [rows[index] for index in order], [scores[index] for index in order]


def topic_leader(scores: list[float] | None, margin: float) -> bool:
    """True when the first score leads the next by ``margin``. One score leads zero."""
    if not scores:
        return False
    second = scores[1] if len(scores) > 1 else 0.0
    return scores[0] - second >= margin


_LEAD_KEYS = ("label", "source_filename")


def markdown_table(records: list[dict[str, Any]]) -> str | None:
    """A GFM table when the records are tabular. ``None`` leaves the reply a sentence."""
    rows = [row for row in records if isinstance(row, dict) and row]
    columns = _columns(rows)
    if not rows or not columns:
        return None
    if len(rows) < 2 and len(columns) < 2:
        return None
    header = "| " + " | ".join(_cell(name) for name in columns) + " |"
    rule = "| " + " | ".join("---" for _ in columns) + " |"
    body = [
        "| " + " | ".join(_cell(row.get(name)) for name in columns) + " |" for row in rows
    ]
    return "\n".join([header, rule, *body])


def _columns(rows: list[dict[str, Any]]) -> list[str]:
    seen: list[str] = []
    for row in rows:
        for key in row:
            name = str(key)
            if name not in seen:
                seen.append(name)
    lead = [key for key in _LEAD_KEYS if key in seen]
    return lead + [key for key in seen if key not in lead]


def _cell(raw: Any) -> str:
    if raw is None:
        return ""
    text = str(raw).strip().replace("\r\n", " ").replace("\n", " ").replace("\r", " ")
    return text.replace("\\", "\\\\").replace("|", "\\|")


def summary_text(brief: dict[str, Any]) -> str:
    """Section headings and a table when the rows are tabular. No derived figures."""
    blocks: list[str] = []
    saw_row = False
    for section in brief.get("sections") or []:
        if not isinstance(section, dict):
            continue
        rows = [row for row in (section.get("rows") or []) if isinstance(row, dict)]
        if rows:
            saw_row = True
        block = _section_block(str(section.get("heading") or ""), rows)
        if block:
            blocks.append(block)
    if not saw_row:
        return "В срезе нет строк."
    return "\n\n".join(blocks)


def _section_block(heading: str, rows: list[dict[str, Any]]) -> str:
    parts: list[str] = []
    title = " ".join(heading.split())
    if title:
        parts.append(f"## {title}")
    table = markdown_table(rows)
    if table:
        if parts:
            parts.append("")
        parts.append(table)
    else:
        parts.extend(_summary_line(row) for row in rows if _summary_line(row))
    return "\n".join(parts)


def _summary_line(row: dict[str, Any]) -> str:
    label = str(row.get("label") or "").strip()
    bits = [
        f"{key} {row.get(key)}"
        for key in _SUMMARY_KEYS
        if row.get(key) is not None and str(row.get(key)).strip() != ""
    ]
    if label and bits:
        return f"{label}: {', '.join(bits)}"
    return label


def which_row(labels: list[str]) -> str:
    names = [label.strip() for label in labels if label.strip()]
    if not names:
        return "Какая строка нужна?"
    if len(names) == 1:
        return f"Уточните строку: {names[0]}."
    return "Какая строка: " + ", ".join(names) + "?"


def row_labels(rows: list[dict[str, Any]]) -> list[str]:
    labels: list[str] = []
    seen: set[str] = set()
    for row in rows:
        label = str(row.get("label") or "").strip()
        if not label or label in seen:
            continue
        seen.add(label)
        labels.append(label)
    return labels


def _accumulate(
    found: list[dict[str, Any]],
    scores: dict[str, float],
    rows: dict[str, dict[str, Any]],
) -> None:
    for rank, row in enumerate(found):
        key = str(row.get("row_key") or "").strip()
        if not key:
            continue
        rows.setdefault(key, row)
        scores[key] = scores.get(key, 0.0) + 1.0 / (_RRF_K + rank + 1)
