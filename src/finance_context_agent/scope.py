"""Topic gate. The reranker scores two passages; word lists do not."""

from __future__ import annotations

from typing import Any

from finance_context_agent.clients.llm import ModelError

SCOPE_REPLY = (
    "Я разбираю только готовые книги: открыть файл, саммари, подписи строк, "
    "значение ячейки и расчёт по кэшу. Напишите книгу или что в ней посмотреть."
)

TOPIC_INSTRUCTION = (
    "Decide whether the user message, together with the open-book state, "
    "is about a finished finance workbook: opening a file, a summary, row labels, "
    "a cell value, a cache calculation, or a follow-up to that work."
)

IN_SCOPE = (
    "The user is working with a finished finance workbook: open a file, "
    "summarize it, list row labels, read a cell, calculate from the cache, "
    "or continue that work."
)

OUT_OF_SCOPE = (
    "The user is not talking about a finished finance workbook: arithmetic, "
    "weather, general chat, or any other subject."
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


async def outside(
    topic: Any,
    question: str,
    book_name: str,
    prior: str,
    *,
    margin: float,
) -> bool:
    """True only when the out-of-scope passage leads by ``margin``. A failure stays inside."""
    if topic is None:
        return False
    try:
        scores = await topic.score(
            topic_query(question, book_name, prior),
            [IN_SCOPE, OUT_OF_SCOPE],
        )
    except ModelError:
        return False
    if not scores or len(scores) < 2:
        return False
    return (scores[1] - scores[0]) >= margin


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
