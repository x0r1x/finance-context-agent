"""Question shape and a grounded book summary."""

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
_SUMMARY_KEYS = ("first", "last", "minimum", "maximum", "n")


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


_LIVE = frozenset({"mapped", "abstained"})
_QUESTION_MARK = "?!."


def labels_named(question: str, rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Catalog rows whose full label is written in the question. No phrase list."""
    folded = " ".join(question.casefold().split())
    body = _question_body(question)
    hits: list[tuple[dict[str, Any], str]] = []
    for row in rows:
        if not isinstance(row, dict):
            continue
        label = " ".join(str(row.get("label") or "").casefold().split())
        if not label:
            continue
        if len(label) < 3:
            if body == label:
                hits.append((row, label))
            continue
        if _bounded_phrase(folded, label):
            hits.append((row, label))
    return _prefer_live(_without_shorter(hits))


def _question_body(question: str) -> str:
    text = " ".join(question.casefold().split())
    if text.endswith("…"):
        text = text[:-1].strip()
    elif text and text[-1] in _QUESTION_MARK:
        text = text[:-1].strip()
    return text


def _bounded_phrase(haystack: str, needle: str) -> bool:
    if not needle:
        return False
    start = 0
    while True:
        found = haystack.find(needle, start)
        if found < 0:
            return False
        end = found + len(needle)
        before = found == 0 or not haystack[found - 1].isalnum()
        after = end == len(haystack) or not haystack[end].isalnum()
        if before and after:
            return True
        start = found + 1


def _without_shorter(
    hits: list[tuple[dict[str, Any], str]],
) -> list[tuple[dict[str, Any], str]]:
    kept: list[tuple[dict[str, Any], str]] = []
    for row, label in hits:
        covered = any(
            len(other) > len(label) and _bounded_phrase(other, label) for _row, other in hits
        )
        if not covered:
            kept.append((row, label))
    return kept


def _prefer_live(hits: list[tuple[dict[str, Any], str]]) -> list[dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = {}
    for row, label in hits:
        grouped.setdefault(label, []).append(row)
    chosen: list[dict[str, Any]] = []
    for group in grouped.values():
        live = [row for row in group if row.get("disposition") in _LIVE]
        chosen.extend(live or group)
    return chosen


def children_of(heading: str, rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Live rows directly under a section heading. The heading itself is not a child."""
    target = " ".join(heading.casefold().split())
    if not target:
        return []
    found: list[dict[str, Any]] = []
    for row in rows:
        if not isinstance(row, dict) or row.get("hidden") is True:
            continue
        if row.get("disposition") == "excluded" or row.get("article_role") == "check":
            continue
        if _is_heading(row) or row.get("disposition") not in _LIVE:
            continue
        path = row.get("label_path") or []
        if not isinstance(path, list) or not path:
            continue
        last = " ".join(str(path[-1] or "").casefold().split())
        if last == target:
            found.append(row)
    return found


def _is_heading(row: dict[str, Any]) -> bool:
    return row.get("kind") == "abstract" or row.get("disposition") == "header"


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
