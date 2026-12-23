"""Fields a new user turn overwrites. Book passport, axes and citations stay."""

from __future__ import annotations

from contextvars import ContextVar
from typing import Any

from finance_context_agent.settings import Settings, field_default

# Срок хода по ``loop.time()``: чат ставит его в начале запроса, по нему живёт аналитик.
TURN_DEADLINE: ContextVar[float | None] = ContextVar("turn_deadline", default=None)
# Столько секунд до конца блокировки чата остаётся на запасной ответ и запись чекпоинта.
_TURN_MARGIN_SEC = 30.0


def turn_budget(settings: Settings) -> float:
    """Сколько секунд от начала хода есть у ответа; короче дедлайна ``chat.py``."""
    return settings.lock_ttl_sec - min(_TURN_MARGIN_SEC, settings.lock_ttl_sec / 5)


def new_turn_input(question: str, job_id: str | None = None) -> dict[str, Any]:
    """Start a turn. Dialog messages and the open book stay; this turn's proof does not."""
    payload: dict[str, Any] = {
        "question": question,
        "turn_messages": [],
        "pending_tools": [],
        "evidence": [],
        "calculations": [],
        "plan_items": [],
        "plan_required": [],
        "shown_labels": [],
        "brief_values": [],
        "coefficient_attempt": {},
        "coefficient_support": [],
        "coefficient_retry_context": {},
        "steps": [],
        "draft": "",
        "appendix": "",
        "unmet_note": "",
        "unmet_carry": [],
        "citations": [],
        "gaps": [],
        "warnings": [],
        # Снимок статуса pending_op на этот ход. Сама операция живёт дольше хода.
        "pending_view": {},
        "assumptions": [],
        "satisfactory": False,
        "nudged": False,
        "nudge_now": False,
        "summary_nudged": False,
        "outside": False,
        "ask": {},
        "user_question": "",
        "asked_questions": [],
        "metric_declined": False,
        # Гипотеза «если ставка 12%» вырезана из вопроса этого хода (``AgentState.what_if``).
        "what_if": False,
        "what_if_clauses": [],
        # Слоты, взятые из прошлого хода (``TurnPlan.carried``): едут через паузу, пока план
        # хода не построен заново (``graph._turn_plan``).
        "carried_slots": {},
        # Подписи предметов вопроса для слов-операторов: ``None`` — в этом ходе ещё не искали.
        "operator_labels": None,
        "operator_metrics": [],
        # План хода (``coverage.TurnPlan``): ``None`` — в этом ходе его ещё не строили.
        "plan": None,
        # Выбор пути из меню роутера действует один ход (ask_user ставит его после этого вызова).
        "route": {},
        # Вариант, выбранный в меню ``choice``: действует один ход (``graph._picked``).
        "picked": {},
        # Прошлый ход, одобренный в этом ходе (``AgentState.turn_prior``): новый ход без него.
        "turn_prior": "",
        "_continuation_periods": [],
        # Ход аналитика (``graph.analyst_node``). ``analyst_memory`` здесь нет: она живёт между
        # ходами и очищается только при смене книги.
        "analyst_question": "",
        "chosen": [],
        "analyst_tried": False,
        "analyst_answered": False,
        "service": False,
        "old_timed_out": False,
        "old_spent": 0.0,
        "pending_notice": "",
        "pending_running": "",
        "other_book": False,
        "direct": "",
        "direct_notice": "",
    }
    if job_id:
        payload["job_id"] = job_id
    return payload


def run_config(
    thread_id: str,
    settings: Settings | None = None,
    *,
    client: str | None = None,
    user_id: str | None = None,
) -> dict[str, Any]:
    """Конфиг запуска графа. ``thread_id`` здесь внутренний ключ диалога (см. ``dialog_key``).

    Клиент и пользователь идут в ``configurable``, а не в состояние графа.
    """
    limit = settings.recursion_limit if settings is not None else field_default("recursion_limit")
    configurable: dict[str, Any] = {"thread_id": thread_id}
    if client is not None:
        configurable["client"] = client
    if user_id is not None:
        configurable["user_id"] = user_id
    return {"configurable": configurable, "recursion_limit": limit}
