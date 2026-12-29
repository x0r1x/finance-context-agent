"""Состояние нового чата и приём книги. Финансовый цикл пока не подключён."""

from __future__ import annotations

import asyncio
from typing import Any, TypedDict

from langgraph._internal._constants import CONFIG_KEY_CHECKPOINTER
from langgraph.checkpoint.base import get_checkpoint_id
from langgraph.graph import END, START, StateGraph

from finance_context_agent.agent.memory.history import Journal, record_reply
from finance_context_agent.agent.memory.publication import JournalWrite
from finance_context_agent.agent.memory.scenario import Conflict
from finance_context_agent.pending_op import (
    BOOK_READY,
    advance_pending,
    decide_pending,
    merge_pending,
    sole_build,
)
from finance_context_agent.turn import TURN_DEADLINE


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


def intake_config(
    graph: Any, config: dict[str, Any], snapshot: Any, lock: Any, key: str, token: str,
) -> dict[str, Any]:
    """Fence pinning, early upload receipts and the final response with one lease."""
    async def check() -> None:
        if (task := asyncio.current_task()) and task.cancelling():
            raise asyncio.CancelledError
        deadline = TURN_DEADLINE.get()
        if deadline is not None and asyncio.get_running_loop().time() >= deadline:
            raise Conflict("intake deadline exceeded")

    writer = JournalWrite(
        graph.checkpointer, lock, key, token, get_checkpoint_id(snapshot.config), check,
        channels=SessionState.__optional_keys__,
    )
    return writer.config(config)


async def answer_status(graph: Any, config: dict[str, Any], payload: SessionState) -> None:
    # The graph computes a single service reply. Intermediate input checkpoints
    # and pending node writes must never reach the shared journal.
    snapshot = await graph.aget_state(config)
    state = {**snapshot.values, **payload}
    selected = payload.get("job_id")
    op = state.get("pending_op")
    if selected and op and op.get("kind") == "book_build" and op["job_id"] != selected:
        # A later explicit choice supersedes the upload, even if its status
        # is still running. Keep the pending job for polling and its receipt.
        state["pending_op"] = {**op, "activate": False}
    local = {**config, "configurable": {**config["configurable"], CONFIG_KEY_CHECKPOINTER: None}}
    result = await graph.ainvoke(state, local)
    if not result or result.get("journal") == snapshot.values.get("journal"):
        raise Conflict("missing intake receipt")
    await graph.aupdate_state(config, result, as_node="check")


def upload_queue(builds: dict, previous: dict, *, single: bool) -> dict:
    """Only the latest explicit single-file upload can select the active book."""
    queue = merge_pending(builds, previous)
    if not queue:
        return {}
    queue["activate"] = bool(builds and single)
    if queue.get("queue"):
        queue["queue"] = [dict(item, activate=False) for item in queue["queue"]]
    return queue


def ready_book(state: SessionState, job_id: str, name: str) -> SessionState:
    """A service message cannot move an existing financial scenario to another job."""
    if (
        state.get("job_id") != job_id
        and Journal.read(state.get("journal")).restore().active is not None
    ):
        return {}
    return {"job_id": job_id, "book_name": name}


NEW_CHAT = "В этом чате остаётся прежняя книга. Для новой книги начните новый чат."
SWITCH_BLOCKED = "intake:book_switch_blocked"


def _answer(state: SessionState) -> SessionState:
    lines = []
    gaps = []
    update: SessionState = {}
    op = state.get("pending_op")
    receipt_job = state.get("job_id")
    if op:
        view = state["pending_view"]
        # Статус загруженного файла можно выдать без классификации вопроса моделью.
        status = decide_pending(
            op, view, "", book_name=state.get("book_name", ""), job_id=state.get("job_id", ""),
            router_kind=None, router_on=False,
        )
        lines.append(status.line or "Пока не удалось определить статус загрузки книги.")
        if status.clear:
            update["pending_op"] = upload_queue({}, advance_pending(op), single=False)
        if op.get("kind") == "book_build":
            receipt_job = op["job_id"]
            # Old checkpoints only identify a candidate in a bookless, single upload.
            activate = op.get("activate")
            if activate is None:
                activate = not state.get("job_id") and sole_build(op, view) == "ready"
            if view.get("status") in BOOK_READY:
                binding = ready_book(state, op["job_id"], op.get("book_name", ""))
                if not binding:
                    lines.append(NEW_CHAT)
                    gaps.append(SWITCH_BLOCKED)
                elif activate:
                    update.update(binding)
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
        job_id=receipt_job, text=draft, gaps=gaps,
    )
    return update


def build_graph(checkpointer: Any):
    builder = StateGraph(SessionState)
    builder.add_node("check", _answer)
    builder.add_edge(START, "check")
    builder.add_edge("check", END)
    return builder.compile(checkpointer=checkpointer)
