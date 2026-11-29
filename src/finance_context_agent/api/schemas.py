"""Public chat body. Unknown fields are ignored."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict

from finance_context_agent.intake import strip_attached_files, text_of


class ChatMessage(BaseModel):
    model_config = ConfigDict(extra="ignore")

    role: str
    content: Any = ""


class ChatRequest(BaseModel):
    model_config = ConfigDict(extra="ignore")

    model: str | None = None
    messages: list[ChatMessage] = []
    stream: bool = False
    user: str | None = None
    job_id: str | None = None
    thread_id: str | None = None


def first_user_text(messages: list[ChatMessage]) -> str:
    """Текст первого сообщения пользователя, даже если он пустой (сообщение только с файлом).

    Из него вычисляется id чата: пустое сообщение не пропускаем, иначе id сменится, когда в
    той же истории появится вопрос.
    """
    for message in messages:
        if message.role == "user":
            return _content_text(message.content).strip()
    return ""


def history_has_assistant(messages: list[ChatMessage]) -> bool:
    return any(message.role == "assistant" for message in messages)


def prior_dialogue(messages: list[ChatMessage]) -> list[dict[str, str]]:
    """User and assistant turns before the message that starts this request."""
    prior: list[dict[str, str]] = []
    for message in messages[:-1]:
        if message.role not in {"user", "assistant"}:
            continue
        text = _content_text(message.content).strip()
        if not text:
            continue
        prior.append({"role": message.role, "content": text})
    return prior


def last_user_text(messages: list[ChatMessage]) -> str:
    if not messages:
        raise ValueError("messages_required")
    last = messages[-1]
    if last.role != "user":
        raise ValueError("last_message_not_user")
    text = _content_text(last.content).strip()
    if not text:
        raise ValueError("user_message_required")
    return text


def _content_text(content: Any) -> str:
    """Текст сообщения без тега вложений: он не должен попадать в вопрос и в историю."""
    return strip_attached_files(text_of(content))
