"""Состояние нового чата и приём книги. Финансовый цикл пока не подключён."""

from __future__ import annotations

from typing import Any, TypedDict

from langgraph.graph import END, START, StateGraph

from finance_context_agent.agent.memory.history import record_reply
from finance_context_agent.pending_op import BOOK_READY, advance_pending, decide_pending, sole_build


class SessionState(TypedDict, total=False):
    session_binding: dict[str, str]
    journal: str
    job_id: str
    book_name: str
    pending_op: dict[str, Any]
    pending_view: dict[str, Any]
    question: str
    draft: str
    gaps: list[str]
    satisfactory: bool
    warnings: list[dict[str, Any]]


def _answer(state: SessionState) -> SessionState:
    lines = []
    gaps = []
    update: SessionState = {}
    op = state.get("pending_op")
    if op:
        view = state["pending_view"]
        # Статус загруженного файла можно выдать без классификации вопроса моделью.
        status = decide_pending(
            op, view, "", book_name=state.get("book_name", ""), job_id=state.get("job_id", ""),
            router_kind=None, router_on=False,
        )
        if status.clear:
            update["pending_op"] = advance_pending(op)
        if not state.get("job_id") and sole_build(op, view) == "ready":
            update.update(job_id=op["job_id"], book_name=op.get("book_name", ""))
        lines.append(status.line or "Пока не удалось определить статус загрузки книги.")
        if status.warnings:
            update["warnings"] = [*state["warnings"], *status.warnings]
        if view.get("status") not in BOOK_READY:
            gaps.append("intake:book_not_ready")
    if state["question"].strip():
        lines.append("В этом чате доступна загрузка книг. Финансовый анализ v2 пока недоступен.")
        gaps.append("v2:analysis_unavailable")
    draft = "\n".join(lines)
    update.update(draft=draft, satisfactory=not gaps, gaps=gaps)
    update["journal"] = record_reply(
        state.get("journal"), question=state["question"],
        job_id=update.get("job_id", state.get("job_id")), text=draft, gaps=gaps,
    )
    return update


def build_graph(checkpointer: Any):
    builder = StateGraph(SessionState)
    builder.add_node("check", _answer)
    builder.add_edge(START, "check")
    builder.add_edge("check", END)
    return builder.compile(checkpointer=checkpointer)
