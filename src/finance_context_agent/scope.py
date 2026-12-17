"""Граница области: CLM выбирает задачу с книгой, этикет или запрос вне темы."""

from __future__ import annotations

import logging
from collections.abc import Callable
from enum import StrEnum
from typing import Any

from finance_context_agent.clients.llm import ModelError
from finance_context_agent.clients.ranker import Margins, decide_margin

logger = logging.getLogger(__name__)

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


# Тема видна по началу ответа, а таблица на тысячи строк не помещается в запрос к CLM.
PRIOR_CHARS = 8_000


def topic_query(question: str, book_name: str, prior: str) -> str:
    prior = prior.strip()
    if len(prior) > PRIOR_CHARS:
        logger.info("topic scope prior cut chars=%d limit=%d", len(prior), PRIOR_CHARS)
        prior = prior[:PRIOR_CHARS]
    book = f"Открыта книга {book_name}." if book_name else "Книга не открыта."
    previous = f" Прошлый ответ: {prior}" if prior else ""
    return f"{question.strip()}\n{book}{previous}"


SCOPE_SOCIAL_REPLY = (
    "Здравствуйте! Я работаю с готовыми книгами: могу показать строки, значения и формулы "
    "или выполнить расчёт по данным книги."
)
SCOPE_CLARIFY = (
    "Не понял, что нужно сделать с книгой. Уточните, какие данные показать или сравнить."
)


class ScopeChoice(StrEnum):
    BOOKS = "books"
    SOCIAL = "social"
    OTHER = "other"
    UNDECIDED = "undecided"


_SCOPE_CRITERIA = {
    ScopeChoice.BOOKS.value: (
        "Работа с готовой книгой: открытие, список книг, обзор фактического содержания, "
        "чтение, расчёт, сравнение или объяснение показателей и периодов по данным книги, "
        "в том числе с сокращёнными названиями; продолжение работы с этими данными."
    ),
    ScopeChoice.SOCIAL.value: (
        "Только короткий этикет: приветствие, благодарность, прощание или справка о возможностях "
        "этого помощника. Нет отдельного действия, которое нужно выполнить."
    ),
    ScopeChoice.OTHER.value: (
        "Действие вне работы с готовой книгой: придумать новое содержание, вести посторонний "
        "разговор, ответить о внешнем мире или считать вне книги. Ссылка на книгу не делает такое "
        "действие анализом её данных."
    ),
}


async def classify_scope(
    ranker: Any, question: str, book_name: str, prior: str, *, margins: Margins,
    on_error: Callable[[ModelError], None] | None = None,
) -> ScopeChoice:
    """Решение одного вызова CLM; отсутствие уверенного выбора не определяет область."""
    if ranker is None:
        return ScopeChoice.UNDECIDED
    try:
        choice = await ranker.choose(topic_query(question, book_name, prior), _SCOPE_CRITERIA)
    except ModelError as exc:
        if on_error is not None:
            on_error(exc)
        return ScopeChoice.UNDECIDED
    decision = decide_margin(
        choice.probabilities, set(_SCOPE_CRITERIA), menu_open=False, margins=margins
    )
    if decision.get("act") != "take":
        return ScopeChoice.UNDECIDED
    key = decision.get("key")
    if key not in _SCOPE_CRITERIA:
        logger.warning("topic scope choice ignored reason=unknown_key")
        return ScopeChoice.UNDECIDED
    return ScopeChoice(key)



_SCOPE_BOOK_REVIEW = {
    "read_book": (
        "Выполнить работу с существующими данными открытой книги: прочитать, вычислить, "
        "сравнить или объяснить её показатели, либо продолжить подтверждённый разбор. "
        "Предмет может быть записан сокращённо; точный вариант или период можно уточнить потом."
    ),
    "outside_book": (
        "Для действия не нужны данные книги: внешний факт, расчёт над самостоятельными "
        "числами или создание нового материала. Упоминание табличной подписи или периода "
        "не превращает такое действие в работу с данными книги."
    ),
    "unclear": "По вопросу и сведениям книги нельзя уверенно определить, нужны ли её данные.",
}


async def review_book_scope(
    ranker: Any, question: str, book_name: str, facts: list[str], *, margins: Margins
) -> ScopeChoice:
    """Разрешаем конфликт области, не выбирая операцию, предмет или период ответа."""
    query = topic_query(question, book_name or "без названия", "")
    choice = await ranker.choose(
        f"{query}\nСведения об открытой книге: {'; '.join(facts)}.",
        _SCOPE_BOOK_REVIEW,
    )
    decision = decide_margin(
        choice.probabilities, set(_SCOPE_BOOK_REVIEW), menu_open=False, margins=margins
    )
    if decision.get("act") == "take":
        if decision.get("key") == "read_book":
            return ScopeChoice.BOOKS
        if decision.get("key") == "outside_book":
            return ScopeChoice.OTHER
    return ScopeChoice.UNDECIDED

async def outside(
    ranker: Any, question: str, book_name: str, prior: str, *, margins: Margins,
    on_error: Callable[[ModelError], None] | None = None,
) -> bool:
    """Без уверенного выбора вне темы проверка не объявляет отказ."""
    decision = await classify_scope(
        ranker, question, book_name, prior, margins=margins, on_error=on_error,
    )
    return decision is ScopeChoice.OTHER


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
