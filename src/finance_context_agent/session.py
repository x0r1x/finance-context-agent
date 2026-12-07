"""Choose the next graph input from a checkpoint snapshot."""

from __future__ import annotations

import json
import time
from hashlib import sha256
from types import SimpleNamespace
from typing import Any
from uuid import uuid4

from langgraph.types import Command

from finance_context_agent.citations import satisfactory_of
from finance_context_agent.turn import new_turn_input

AGENT_MODEL = "finance-context-agent"


class JobMismatchError(Exception):
    """The thread is already bound to a different workbook."""


def interrupts_of(snapshot: Any) -> list[Any]:
    raw = getattr(snapshot, "interrupts", None)
    if raw:
        return list(raw)
    found: list[Any] = []
    for task in getattr(snapshot, "tasks", ()) or ():
        found.extend(list(getattr(task, "interrupts", ()) or ()))
    return found


def next_nodes(snapshot: Any) -> tuple[str, ...]:
    return tuple(getattr(snapshot, "next", ()) or ())


def derived_thread_id(first_user_text: str, client: str, user_id: str) -> str:
    """Стабильный id чата для клиента, который присылает всю переписку заново."""
    material = json.dumps([client, user_id, first_user_text.strip()], ensure_ascii=False)
    return "c" + sha256(material.encode()).hexdigest()[:32]


def dialog_key(client: str, user_id: str, chat_id: str) -> str:
    """Внутренний ключ диалога: клиент, пользователь и id чата.

    Части сериализуются как JSON-список, поэтому ``a:b`` + ``c`` и ``a`` + ``b:c`` дают
    разные ключи. Ключ нужен блокировке и чекпоинтам; клиенту отдаётся только id чата.
    """
    material = json.dumps([client, user_id, chat_id], ensure_ascii=False)
    return "d" + sha256(material.encode()).hexdigest()


def ensure_same_job(snapshot: Any, job_id: str | None) -> None:
    values = getattr(snapshot, "values", None) or {}
    existing = values.get("job_id")
    if existing and job_id and existing != job_id:
        raise JobMismatchError(existing)


def abandoned_turn(snapshot: Any, text: str) -> bool:
    """Ход упал на середине, а пользователь прислал другой текст.

    Тот же текст, что в ``question``, клиент повторил запрос: ход продолжается. Пауза
    (interrupt, ``ask_user``) не считается оборванным ходом. Закрывает такой ход вызывающий:
    ``decide_input`` только читает снимок.
    """
    nodes = next_nodes(snapshot)
    if not nodes or "ask_user" in nodes or interrupts_of(snapshot):
        return False
    values = getattr(snapshot, "values", None) or {}
    return text.strip() != str(values.get("question") or "").strip()


def decide_input(
    snapshot: Any,
    text: str,
    job_id: str | None,
    history: list[dict[str, str]] | None = None,
) -> Any:
    """Resume a pause, continue a crashed run, or start a turn.

    A pause on ``ask_user`` resumes with the reply even when the interrupt
    list is empty. Any other pending node is continued with ``None``, unless the text is
    not the turn's own question (``abandoned_turn``): then a new turn starts.
    An empty checkpoint takes the client's earlier replies. A stored journal stays.
    """
    ensure_same_job(snapshot, job_id)
    nodes = next_nodes(snapshot)
    if interrupts_of(snapshot) or "ask_user" in nodes:
        return Command(resume=text)
    if nodes and not abandoned_turn(snapshot, text):
        return None
    payload = new_turn_input(text, job_id)
    values = getattr(snapshot, "values", None) or {}
    if history and not values.get("messages"):
        payload["messages"] = list(history)
    return payload


def input_kind(payload: Any) -> str:
    """Что решил ``decide_input``: для лога (текст пользователя не нужен)."""
    if isinstance(payload, Command):
        return "resume_pause"
    if payload is None:
        return "continue_unfinished"
    return "new_turn_with_history" if payload.get("messages") else "new_turn"


def public_citations(citations: list[dict[str, Any]]) -> list[dict[str, Any]]:
    public: list[dict[str, Any]] = []
    for item in citations:
        row: dict[str, Any] = {
            "row_key": item.get("row_key"),
            "period_id": item.get("period_id"),
            "cell": item.get("cell"),
        }
        if item.get("value") not in (None, ""):
            row["value"] = item.get("value")
        status = item.get("value_status")
        if status:
            row["value_status"] = status
        public.append(row)
    return public


def render_completion(snapshot: Any, *, thread_id: str) -> dict[str, Any]:
    values = getattr(snapshot, "values", None) or {}
    awaiting = bool(interrupts_of(snapshot))
    content = values.get("user_question") if awaiting else (values.get("draft") or "")
    return {
        "id": f"chatcmpl-{uuid4().hex}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": AGENT_MODEL,
        "thread_id": thread_id,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": content or ""},
                "finish_reason": "stop",
            }
        ],
        "awaiting_user": awaiting,
        "satisfactory": False if awaiting else bool(values.get("satisfactory")),
        "gaps": list(values.get("gaps") or []),
        "warnings": list(values.get("warnings") or []),
        "assumptions": list(values.get("assumptions") or []),
        "citations": public_citations(list(values.get("citations") or [])),
        "steps": list(values.get("steps") or []),
    }


def message_completion(
    text: str, *, thread_id: str, gaps: list[str] | None = None
) -> dict[str, Any]:
    """Ответ без запуска графа (приём файла): та же форма, что у ``render_completion``.

    ``satisfactory`` выводится из ``gaps`` так же, как в узле ``check``: false всегда с причиной.
    """
    reasons = list(gaps or [])
    values = {"draft": text, "gaps": reasons, "satisfactory": satisfactory_of(reasons)}
    return render_completion(SimpleNamespace(values=values), thread_id=thread_id)
