"""Topic gate. One reranker score of the in-scope passage; word lists do not."""

from __future__ import annotations

from typing import Any

from finance_context_agent.clients.llm import ModelError

SCOPE_REPLY = (
    "Я разбираю только готовые книги: открыть файл, саммари, подписи строк, "
    "значение ячейки и расчёт по кэшу. Напишите книгу или что в ней посмотреть."
)

TOPIC_INSTRUCTION = (
    "Yes if the message is about opening a file, listing files, a summary, "
    "a row label, a cell, a cache calculation, a follow-up, or a short greeting. "
    "No for arithmetic, weather, and unrelated chat."
)

ROW_INSTRUCTION = (
    "Yes if this row label of a finished finance workbook answers the question. "
    "No if it is a different row."
)

IN_SCOPE = (
    "A finished finance workbook: opening a file, listing files, a summary, "
    "a row label, a cell, a cache calculation, a follow-up, or a short greeting."
)

_BOOK_ASKS = (
    "какую книгу",
    "к какой книге",
    "какой книге",
    "какая книга",
    "к каким данным",
    "какие данные",
)


def topic_query(question: str, book_name: str, prior: str) -> str:
    book = f"Открыта книга {book_name}." if book_name else "Книга не открыта."
    previous = f" Прошлый ответ: {prior.strip()}" if prior.strip() else ""
    return f"{question.strip()}\n{book}{previous}"


def score_is_outside(score: float, margin: float) -> bool:
    """Yes is 1 and stays inside. No is 0. The cut is ``(1 - margin) / 2``."""
    return score <= (1.0 - margin) / 2.0


async def outside(
    topic: Any,
    question: str,
    book_name: str,
    prior: str,
    *,
    margin: float,
) -> bool:
    """True when the single score is at or below the cut. A failure stays inside."""
    if topic is None:
        return False
    try:
        scores = await topic.score(topic_query(question, book_name, prior), [IN_SCOPE])
    except ModelError:
        return False
    if not scores:
        return False
    return score_is_outside(float(scores[0]), margin)


_PROMISES = (
    "сделаю",
    "открываю",
    "могу просмотреть",
    "вызову",
    "вызываю",
    "могу показать",
    "сейчас посмотрю",
    "воспользуюсь инструментом",
)


def needs_tool_reminder(text: str, *, book_name: str) -> bool:
    """True when the model promised work or asked for a book that is already open."""
    folded = text.casefold().strip()
    if any(phrase in folded for phrase in _PROMISES):
        return True
    return bool(book_name) and any(phrase in folded for phrase in _BOOK_ASKS)
