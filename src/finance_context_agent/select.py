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
_PARENS = re.compile(r"\([^()]*\)")


def labels_named(question: str, rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Live rows named in the question, plus live rows under a named heading."""
    kept = _without_shorter(
        [
            *_core_hits(question, rows, value_only=True),
            *_core_hits(question, rows, value_only=False),
        ]
    )
    named = {id(row) for row, _core in kept if _value_row(row)}
    headings = {core for row, core in kept if _is_heading(row)}
    chosen: list[dict[str, Any]] = []
    seen: set[str] = set()
    for row in rows:
        if not isinstance(row, dict) or row.get("hidden") is True or not _value_row(row):
            continue
        key = str(row.get("row_key") or "")
        if key in seen:
            continue
        if id(row) in named or _path_has_core(row, headings):
            seen.add(key)
            chosen.append(row)
    return chosen


def heading_named(question: str, rows: list[dict[str, Any]]) -> bool:
    """True when a section heading's core is written in the question."""
    return bool(_core_hits(question, rows, value_only=False))


def _core_hits(
    question: str, rows: list[dict[str, Any]], *, value_only: bool
) -> list[tuple[dict[str, Any], str]]:
    folded = " ".join(question.casefold().split())
    body = _question_body(question)
    hits: list[tuple[dict[str, Any], str]] = []
    for row in rows:
        if not isinstance(row, dict) or row.get("hidden") is True:
            continue
        if value_only and not _value_row(row):
            continue
        if not value_only and not _is_heading(row):
            continue
        core = _label_core(str(row.get("label") or ""))
        if not core:
            continue
        if len(core) < 3:
            if body == core:
                hits.append((row, core))
            continue
        if _bounded_phrase(folded, core):
            hits.append((row, core))
    return hits


def _value_row(row: dict[str, Any]) -> bool:
    if row.get("disposition") == "excluded" or row.get("article_role") == "check":
        return False
    if _is_heading(row) or row.get("disposition") not in _LIVE:
        return False
    return True


def _label_core(label: str) -> str:
    text = " ".join(label.casefold().split())
    previous = ""
    while previous != text:
        previous = text
        text = " ".join(_PARENS.sub(" ", text).split())
    return text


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


def _path_has_core(row: dict[str, Any], cores: set[str]) -> bool:
    path = row.get("label_path") or []
    if not isinstance(path, list) or not cores:
        return False
    return any(_label_core(str(item or "")) in cores for item in path)


def _is_heading(row: dict[str, Any]) -> bool:
    return row.get("kind") == "abstract" or row.get("disposition") == "header"


_LEAD_KEYS = ("label", "source_filename")


def markdown_table(
    records: list[dict[str, Any]], *, order: list[str] | None = None
) -> str | None:
    """A GFM table when the records are tabular. ``None`` leaves the reply a sentence."""
    rows = [row for row in records if isinstance(row, dict) and row]
    columns = [name for name in order if name] if order is not None else _columns(rows)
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
