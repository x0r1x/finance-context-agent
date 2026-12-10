"""Topic gate. CLM chooses books or other; word lists do not."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from finance_context_agent.clients.llm import ModelError
from finance_context_agent.clients.ranker import Margins, decide_margin

SCOPE_REPLY = (
    "Я разбираю только готовые книги: открыть файл, саммари, подписи строк, "
    "значение ячейки и расчёт по кэшу. Напишите книгу или что в ней посмотреть."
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


_BOOKS = (
    "Открыть файл, список файлов, саммари, подпись строки, ячейка, "
    "расчёт по данным книги (разность, отношение, сравнение), "
    "продолжение этой работы или короткое приветствие."
)
_OTHER = "Арифметика вне книги (например, сколько будет 2+2), погода и посторонний разговор."


async def outside(
    ranker: Any, question: str, book_name: str, prior: str, *, margins: Margins,
    on_error: Callable[[ModelError], None] | None = None,
) -> bool:
    """True only when CLM takes ``other``. A miss or a failure stays inside."""
    if ranker is None:
        return False
    criteria = {"books": _BOOKS, "other": _OTHER}
    try:
        choice = await ranker.choose(topic_query(question, book_name, prior), criteria)
    except ModelError as exc:
        if on_error is not None:
            on_error(exc)
        return False
    decision = decide_margin(
        choice.probabilities, set(criteria), menu_open=False, margins=margins
    )
    return decision.get("act") == "take" and decision.get("key") == "other"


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
