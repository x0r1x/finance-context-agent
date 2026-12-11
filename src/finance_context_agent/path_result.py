"""Контракт результата пути (docs/architecture.md §6).

Путь отдаёт ``check`` готовый результат, и ``check`` не знает, какой путь отработал: решает только
по полям результата. Какие числа принёс шаг, шаг объявляет сам полем ``numbers``; читал ли он
книгу, полем ``reads_book``. Новый путь ставит эти поля у своих шагов, а ``check`` не меняется.
"""

from __future__ import annotations

import logging
from typing import Any, Literal, TypedDict

logger = logging.getLogger(__name__)

# Числа текста должны совпасть с фактами хода: сверка строгая.
NUMBERS_FACTS: Literal["facts"] = "facts"
# Текст с числами собрал код из данных: сверка не строгая, «голое число» не считается.
NUMBERS_RENDERED: Literal["rendered"] = "rendered"

# Инструменты, чьи шаги читают книгу: их числа не заменяются на SCOPE_REPLY.
READS_BOOK_TOOLS = frozenset({"read_cells", "book_brief", "calculate"})
# Происхождение чисел у шагов инструментов.
TOOL_NUMBERS: dict[str, Literal["facts", "rendered"]] = {
    "read_cells": NUMBERS_FACTS,
    "calculate": NUMBERS_FACTS,
    "book_brief": NUMBERS_FACTS,
    "list_books": NUMBERS_RENDERED,
}
# Инструменты, у которых шаг не объявляет числа (сверка для них не строгая, как и было).
# Каждый инструмент из tool_schemas() стоит ровно в одном из двух мест: тест не пропустит новый.
# data_quality отдаёт счётчики (formula_count, missing_cached_values, mapping_stats), но не
# кладёт их в evidence и brief_values, поэтому «строго» для него сейчас означало бы отказ.
NO_NUMBERS_TOOLS = frozenset({"open_book", "search_rows", "data_quality"})


class ResolvedReadScope(TypedDict):
    row_key: str
    periods: list[str]


class PathStep(TypedDict, total=False):
    kind: str
    name: str
    numbers: Literal["facts", "rendered"]
    reads_book: bool
    # Обзор: текст собрал код, а не модель (вместе с ``numbers: "rendered"``).
    rendered: bool
    # Путь отобрал названные в вопросе периоды, а не показал весь ряд (``coverage``).
    asked_period: bool
    resolved_scope: ResolvedReadScope
    # Шаг метрики и сравнения.
    metric: str
    periods: list[str]
    base: str
    other: str
    delta: Any
    base_job: str
    base_build: Any
    others: list[dict[str, Any]]
    # Шаг хода по трассе строки: ``trace_precedents`` (входы) или ``trace_dependents`` (зависимые).
    direction: str
    # Операция над найденными значениями (``operations``): виды через запятую, только посчитанные.
    operation: str
    # Предмет шага (ключ показателя или подпись строки) и операнды расчёта: по ним ``coverage``
    # относит результат к части плана, а не к любому шагу хода.
    part: str
    operands: list[str]
    # Предметы прошлого хода, над значениями которого посчитана операция (``prior_context``).
    subjects: list[dict[str, Any]]
    dependent_depth: int
    stopped: Any
    origin: str
    rows: list[dict[str, Any]]
    # Вердикт ``check``.
    satisfactory: bool
    gaps: list[str]


class PathResult(TypedDict, total=False):
    """Поля, которые пути возвращают в состояние хода (§6)."""

    messages: list[dict[str, Any]]
    turn_messages: list[dict[str, Any]]
    pending_tools: list[dict[str, Any]]
    draft: str
    appendix: str
    evidence: list[dict[str, Any]]
    calculations: list[dict[str, Any]]
    plan_items: list[dict[str, Any]]
    plan_required: list[dict[str, Any]]
    brief_values: list[str]
    citations: list[dict[str, Any]]
    steps: list[PathStep]
    assumptions: list[dict[str, Any]]
    warnings: list[dict[str, Any]]
    gaps: list[str]
    job_id: str
    book_name: str
    nudge_now: bool
    outside: bool
    summary_nudged: bool
    # Пауза и отложенный ответ метрики.
    user_question: str
    ask: dict[str, Any]
    asked_questions: list[str]
    deferred_kind: str
    deferred_error: Any
    # Ответ ``_open_named`` (книга не открыта).
    reply: str
    # Подпись первой найденной строки: явный признак пути строки для прошлого хода. Его забирает
    # ``model_node``, в состояние он не попадает.
    row_label: str


def tool_step(name: str, **extra: Any) -> PathStep:
    """Шаг инструмента: признаки чисел и чтения книги по имени ставятся здесь, один раз."""
    step: PathStep = {"kind": "tool", "name": name}
    numbers = TOOL_NUMBERS.get(name)
    if numbers:
        step["numbers"] = numbers
    if name in READS_BOOK_TOOLS:
        step["reads_book"] = True
    step.update(extra)  # type: ignore[typeddict-item]
    return step


def metric_step(metric: str, periods: list[str], *, asked_period: bool = False) -> PathStep:
    """Шаг метрики: числа таблицы факты, только если периоды показаны."""
    step: PathStep = {"kind": "metric", "metric": metric, "part": metric, "periods": periods}
    if periods:
        step["numbers"] = NUMBERS_FACTS
    if asked_period:
        step["asked_period"] = True
    return step


def _declared(step: dict[str, Any]) -> dict[str, Any]:
    """Шаг с признаками. Шаг старого формата (из чекпоинта до этого поля) достраивается.

    Достройка идёт по тем же правилам, что ``tool_step`` и ``metric_step``: второй копии нет.
    Убрать, когда истечёт TTL чекпоинтов после деплоя (``CHECKPOINT_TTL_MINUTES``).
    """
    if "numbers" in step or "reads_book" in step:
        return step
    kind = step.get("kind")
    if kind == "tool":
        derived: dict[str, Any] = dict(tool_step(str(step.get("name") or "")))
        if step.get("rendered") and "numbers" in derived:
            derived["numbers"] = NUMBERS_RENDERED
    elif kind == "metric":
        derived = dict(metric_step(str(step.get("metric") or ""), list(step.get("periods") or [])))
    else:
        return step
    if "numbers" not in derived and "reads_book" not in derived:
        return step
    logger.warning("check legacy step kind=%s name=%s", kind, step.get("name") or "-")
    return {**step, **{key: derived[key] for key in ("numbers", "reads_book") if key in derived}}


def numbers_mode(steps: list[Any]) -> tuple[bool, bool, bool]:
    """(есть факты, есть собранный кодом текст, книгу читали) по полям шагов."""
    declared = [_declared(step) for step in steps]
    facts = any(step.get("numbers") == NUMBERS_FACTS for step in declared)
    rendered = any(step.get("numbers") == NUMBERS_RENDERED for step in declared)
    reads_book = any(step.get("reads_book") for step in declared)
    return facts, rendered, reads_book
