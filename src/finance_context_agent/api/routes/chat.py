"""One chat turn. The lock is taken before the graph runs."""

from __future__ import annotations

import asyncio
import json
import logging
import re
import time
from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Annotated, Any

import httpx
from fastapi import APIRouter, Depends, Request
from fastapi.responses import JSONResponse, StreamingResponse
from langgraph.errors import GraphInterrupt, GraphRecursionError
from redis.exceptions import RedisError

from finance_context_agent.api.auth import LOCAL, Identity, require_identity
from finance_context_agent.api.schemas import (
    ChatRequest,
    first_user_text,
    history_has_assistant,
    last_user_text,
    prior_dialogue,
)
from finance_context_agent.clients.llm import ModelError
from finance_context_agent.clients.openwebui import OpenWebUIError
from finance_context_agent.clients.parser import ParserError
from finance_context_agent.clients.registry import owner_key
from finance_context_agent.intake import Attachment, attachments_from
from finance_context_agent.session import (
    JobMismatchError,
    decide_input,
    derived_thread_id,
    dialog_key,
    ensure_same_job,
    interrupts_of,
    message_completion,
    next_nodes,
    render_completion,
)
from finance_context_agent.turn import run_config
from finance_context_agent.upload_link import upload_url

router = APIRouter()
logger = logging.getLogger("finance_context_agent.api")

_THREAD_ID = re.compile(r"^[A-Za-z0-9_-]{1,255}$")
_JOB_ID = re.compile(r"^[A-Za-z0-9._-]{1,128}$")
# Статусы джобы парсера, после которых она не меняется.
_FINAL_STATUSES = {"succeeded", "degraded", "failed"}


def error(status: int, code: str) -> JSONResponse:
    return JSONResponse({"error": code}, status_code=status)


@router.post("/v1/chat/completions", response_model=None)
async def chat_completions(
    request: Request,
    body: ChatRequest,
    identity: Annotated[Identity, Depends(require_identity)],
) -> JSONResponse | StreamingResponse:
    try:
        text = last_user_text(body.messages)
    except ValueError as exc:
        # Сообщение только с Excel-файлом без текста допустимо. Проверка ролей уже пройдена.
        if str(exc) != "user_message_required" or not _usable(
            attachments_from(body.messages[-1].content), identity, request
        ):
            return error(400, str(exc))
        text = ""
    job_id = _optional_id(body.job_id or request.headers.get("x-job-id"), _JOB_ID, "bad_job_id")
    if isinstance(job_id, JSONResponse):
        return job_id
    explicit = _optional_id(
        body.thread_id or request.headers.get(request.app.state.settings.thread_header),
        _THREAD_ID,
        "bad_thread_id",
    )
    if isinstance(explicit, JSONResponse):
        return explicit
    # Файлы берём только из последнего сообщения: ``last_user_text`` выше его уже проверил.
    attachments = _usable(attachments_from(body.messages[-1].content), identity, request)
    derived = explicit is None
    chat_id = explicit or derived_thread_id(
        first_user_text(body.messages), identity.client, identity.user_id
    )
    return await _run(
        request,
        identity=identity,
        chat_id=chat_id,
        job_id=job_id,
        text=text,
        derived=derived,
        follow_up=history_has_assistant(body.messages),
        stream=body.stream,
        history=prior_dialogue(body.messages),
        attachments=attachments,
    )


async def _run(
    request: Request,
    *,
    identity: Identity,
    chat_id: str,
    job_id: str | None,
    text: str,
    derived: bool,
    follow_up: bool,
    stream: bool,
    history: list[dict[str, str]] | None = None,
    attachments: list[Attachment] | None = None,
) -> JSONResponse | StreamingResponse:
    # Блокировка и чекпоинты живут под внутренним ключом; клиент видит только свой id чата.
    thread_key = dialog_key(identity.client, identity.user_id, chat_id)
    lock = request.app.state.lock
    token = await lock.acquire(thread_key)
    if token is None:
        return error(409, "thread_busy")
    config = run_config(
        thread_key,
        request.app.state.settings,
        client=identity.client,
        user_id=identity.user_id,
    )
    graph = request.app.state.graph
    completion: dict[str, Any] | None = None
    try:
        if attachments:
            taken = await _take_files(request, identity, attachments)
            if taken.job_id:
                await _bind_book(graph, config, taken.job_id, taken.book_name)
                job_id = taken.job_id
            if taken.reply is None and not text.strip():
                # Вопроса нет: граф не запускаем, спрашиваем, что узнать о книге.
                taken.reply = (
                    f"Книга {taken.book_name} загружена, но вопроса в сообщении нет. "
                    "Напишите, что хотите узнать."
                )
            if taken.reply is not None:
                completion = message_completion(taken.reply, thread_id=chat_id)
                return _event_stream(completion) if stream else JSONResponse(completion)
        if job_id:
            # Книга пользователя попадает в реестр, как только он прислал её job_id.
            await request.app.state.registry.add(
                owner_key(identity.client, identity.user_id), job_id
            )
        snapshot = await graph.aget_state(config)
        stored_question = str((getattr(snapshot, "values", None) or {}).get("question") or "")
        repeat_pause = (
            derived
            and not follow_up
            and bool(interrupts_of(snapshot))
            and text.strip() == stored_question.strip()
        )
        try:
            if repeat_pause:
                ensure_same_job(snapshot, job_id)
            else:
                payload = decide_input(snapshot, text, job_id, history)
                try:
                    await graph.ainvoke(payload, config, durability="sync")
                except GraphInterrupt:
                    pass
                snapshot = await graph.aget_state(config)
        except JobMismatchError:
            return error(409, "job_mismatch")
        completion = render_completion(snapshot, thread_id=chat_id)
    except (
        ModelError,
        ParserError,
        OpenWebUIError,
        httpx.HTTPError,
        RedisError,
        GraphRecursionError,
    ) as exc:
        logger.warning("upstream failed", exc_info=exc)
        return error(503, "upstream_unavailable")
    finally:
        await lock.release(thread_key, token)
    assert completion is not None
    if stream:
        return _event_stream(completion)
    return JSONResponse(completion)


@dataclass
class _Taken:
    """Итог приёма файлов. ``reply`` — ответ без запуска графа, ``job_id`` — книга для чата."""

    reply: str | None = None
    job_id: str | None = None
    book_name: str = ""


def _usable(
    attachments: list[Attachment], identity: Identity, request: Request
) -> list[Attachment]:
    """Вложения, которые разрешено брать. Ссылки Open WebUI разбираем только у его клиента."""
    from_openwebui = identity.client == "openwebui" or (
        identity.client == LOCAL and request.app.state.settings.auth_disabled
    )
    return [item for item in attachments if item.file_id is None or from_openwebui]


async def _take_files(
    request: Request, identity: Identity, attachments: list[Attachment]
) -> _Taken:
    """Загрузить файлы в парсер и записать в реестр владельца.

    Один файл: чат переходит на эту книгу, ход идёт дальше после ожидания готовности.
    Несколько файлов: чат не переключается, пользователь выбирает книгу сам.
    """
    if not attachments:
        return _Taken()
    state = request.app.state
    link = upload_url(state.settings, identity.client, identity.user_id)
    owner = owner_key(identity.client, identity.user_id)
    accepted: list[tuple[str, str, object]] = []
    problems: list[str] = []
    for item in attachments:
        data, problem = await _bytes_of(request, identity, item, link)
        job: dict[str, Any] = {}
        if data is not None:
            try:
                job = await state.parser.create_job(item.filename, data)
            except ParserError as exc:
                if exc.status >= 500:
                    raise
                problem = f"Парсер не принял файл {item.filename}: {exc.code}."
        if not job:
            problems.append(problem)
            continue
        await state.registry.add(owner, str(job["job_id"]))
        accepted.append((item.filename, str(job["job_id"]), job.get("status")))
    if len(attachments) > 1:
        names = ", ".join(name for name, _job, _status in accepted)
        listed = [f"Загрузил книги: {names}. Какую открыть?"] if accepted else []
        return _Taken(reply="\n".join([*listed, *problems]))
    if not accepted:
        return _Taken(reply=problems[0])
    name, job_id, status = accepted[0]
    final = await _wait_for_job(state.parser, state.settings, job_id, status)
    if final == "succeeded":
        return _Taken(job_id=job_id, book_name=name)
    if final in _FINAL_STATUSES:
        return _Taken(reply=f"Парсер не смог разобрать {name}.")
    return _Taken(
        reply=f"Книга {name} собирается. Спросите о ней через минуту.",
        job_id=job_id,
        book_name=name,
    )


async def _bytes_of(
    request: Request, identity: Identity, item: Attachment, link: str
) -> tuple[bytes | None, str]:
    """Байты файла или текст для пользователя. Сбои самого Open WebUI (5xx, сеть) всплывают."""
    hint = f" Загрузите файл по ссылке: {link}" if link else ""
    if item.problem:
        return None, item.problem + hint
    if item.data is not None:
        return item.data, ""
    openwebui = request.app.state.openwebui
    if openwebui is None or not openwebui.configured:
        return None, (
            f"Не могу получить файл {item.filename} из Open WebUI: приём файлов не настроен."
            + hint
        )
    # Один текст на «нет файла», «нет доступа» и «чужой файл»: по ответу не угадать чужой id.
    unavailable = (
        f"Не могу получить файл {item.filename}: он не найден или принадлежит другому "
        "пользователю." + hint
    )
    file_id = item.file_id or ""
    try:
        # Служебный ключ видит и чужие файлы, поэтому владельца сверяем до скачивания.
        if await openwebui.file_owner(file_id) != identity.user_id:
            return None, unavailable
        return await openwebui.file_content(file_id), ""
    except OpenWebUIError as exc:
        if exc.status in (403, 404):
            return None, unavailable
        raise


async def _wait_for_job(parser: Any, settings: Any, job_id: str, status: object) -> str | None:
    """Статус джобы к концу ожидания ``INTAKE_WAIT_SEC``; не конечный, если не успела."""
    deadline = time.monotonic() + settings.intake_wait_sec
    while status not in _FINAL_STATUSES and time.monotonic() < deadline:
        await asyncio.sleep(settings.intake_poll_sec)
        status = (await parser.get_job(job_id)).get("status")
    return status if isinstance(status, str) else None


async def _bind_book(graph: Any, config: dict[str, Any], job_id: str, book_name: str) -> None:
    """Привязать книгу к чату без запуска графа. Чат на паузе или с упавшим ходом не трогаем."""
    snapshot = await graph.aget_state(config)
    values = getattr(snapshot, "values", None) or {}
    if next_nodes(snapshot) or values.get("job_id") == job_id:
        return
    await graph.aupdate_state(config, {"job_id": job_id, "book_name": book_name}, as_node="check")


def _event_stream(completion: dict[str, Any]) -> StreamingResponse:
    message = completion["choices"][0]["message"]["content"]
    base = {
        "id": completion["id"],
        "object": "chat.completion.chunk",
        "created": completion["created"],
        "model": completion["model"],
    }

    async def chunks() -> AsyncIterator[str]:
        yield _frame(base, {"role": "assistant", "content": message}, None)
        yield _frame(base, {}, "stop")
        yield "data: [DONE]\n\n"

    return StreamingResponse(
        chunks(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache"},
    )


def _frame(base: dict[str, Any], delta: dict[str, Any], finish: str | None) -> str:
    payload = {**base, "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}
    return f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"


def _optional_id(
    value: str | None, pattern: re.Pattern[str], code: str
) -> str | None | JSONResponse:
    text = (value or "").strip()
    if not text:
        return None
    if pattern.fullmatch(text) is None:
        return error(400, code)
    return text
