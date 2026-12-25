"""Договор между графом и ответом аналитика: что отдаёт старый путь и что возвращает ответ.

Модуль не зависит от остальных модулей ``analyst``: граф импортирует только его.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from dataclasses import dataclass


@dataclass(frozen=True)
class Previous:
    """Что показала старая логика в этом ходе."""

    draft: str  # её текст, может быть пустым
    outcome: str  # answer | menu | gaps | loop | timeout | outside | direct
    options: tuple[str, ...] = ()  # варианты меню словами: подсказка модели, человеку не показываем
    evidence: tuple[dict, ...] = ()  # наблюдения парсера, которые прочитал старый путь
    calculations: tuple[dict, ...] = ()
    gaps: tuple[str, ...] = ()
    # Что человек явно выбрал в меню: {"kind","label","job_id"} и, где есть, "row", "sheet",
    # "section", "row_keys", "metric". Ответ обязан быть про это (``graph.chosen_entry``).
    chosen: tuple[dict, ...] = ()


@dataclass(frozen=True)
class Reply:
    text: str
    citations: tuple[dict, ...]  # форма как у citations.ground_reply
    gaps: tuple[str, ...]
    satisfactory: bool
    steps: tuple[dict, ...]  # {"kind": "analyst", ...} без текста вопроса и ответа
    # Живёт до следующего хода: {"rows": [{"ref","label","sheet"}], "period": [ключи],
    # "results": [...]}, до 8 КБ.
    memory: dict


# answer(question=str, exchanges=[{"user","assistant"}] до 3, memory=dict, previous=Previous,
#        job_id=str, book_name=str, today=date, deadline=float по loop.time(),
#        progress=Callable[[str], None]) -> Reply | None; None = не смог, вернуть старое
Answer = Callable[..., Awaitable["Reply | None"]]


class ModelUnavailable(Exception):
    """Модель так и не ответила: не «нечего сказать», а сбой - старый результат надо пометить."""

