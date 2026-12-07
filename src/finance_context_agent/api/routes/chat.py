"""One chat turn. The lock is taken before the graph runs."""

from __future__ import annotations

import asyncio
import json
import logging
import re
import time
from collections.abc import AsyncIterator
from dataclasses import dataclass, field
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
from finance_context_agent.citations import gap_kinds
from finance_context_agent.clients.fas import FasError
from finance_context_agent.clients.llm import ModelError
from finance_context_agent.clients.openwebui import OpenWebUIError
from finance_context_agent.clients.parser import ParserError
from finance_context_agent.clients.registry import owner_key
from finance_context_agent.intake import Attachment, attachments_from, text_of
from finance_context_agent.session import (
    JobMismatchError,
    abandoned_turn,
    decide_input,
    derived_thread_id,
    dialog_key,
    ensure_same_job,
    input_kind,
    interrupts_of,
    message_completion,
    next_nodes,
    render_completion,
)
from finance_context_agent.turn import run_config

router = APIRouter()
logger = logging.getLogger("finance_context_agent.api")

_TURN_LOCK_GRACE_SEC = 5.0
_THREAD_ID = re.compile(r"^[A-Za-z0-9_-]{1,255}$")
_JOB_ID = re.compile(r"^[A-Za-z0-9._-]{1,128}$")
# Статусы джобы парсера, после которых она не меняется.
_FINAL_STATUSES = {"succeeded", "degraded", "failed"}
# Причины ответа приёма файла без графа (docs/architecture.md §6): без имени файла и текста ошибки.
INTAKE_PARSE_FAILED = "intake:parse_failed"
INTAKE_REFUSED = "intake:refused"
INTAKE_BUILDING = "intake:building"
# Ответ приёма без графа при вопросе пользователя: вопрос не отвечен, что бы ни случилось с файлами.
INTAKE_QUESTION_PENDING = "intake:question_pending"


def _building_text(name: str) -> str:
    """Ответ про книгу, которая не успела собраться; срок не обещаем меньше реального."""
    return f"Книга {name} собирается. Большие книги собираются до 40 минут — спросите о ней позже."


def error(status: int, code: str) -> JSONResponse:
    return JSONResponse({"error": code}, status_code=status)


def _turn_timeout() -> JSONResponse:
    logger.warning("chat turn deadline exceeded")
    response = error(503, "turn_timeout")
    response.headers["Retry-After"] = "1"
    return response


@router.post("/v1/chat/completions", response_model=None)
async def chat_completions(
    request: Request,
    body: ChatRequest,
    identity: Annotated[Identity, Depends(require_identity)],
) -> JSONResponse | StreamingResponse:
    # Файлы берём только из последнего сообщения и разбираем один раз (разбор пишет в лог).
    attachments: list[Attachment] = []
    try:
        text = last_user_text(body.messages)
    except ValueError as exc:
        # Сообщение только с Excel-файлом без текста допустимо. Проверка ролей уже пройдена.
        if str(exc) == "user_message_required":
            attachments = _usable(attachments_from(body.messages[-1].content), identity, request)
        if not attachments:
            return error(400, str(exc))
        text = ""
    else:
        attachments = _usable(attachments_from(body.messages[-1].content), identity, request)
    _log_question(identity, text, text_of(body.messages[-1].content))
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
    settings = request.app.state.settings
    loop = asyncio.get_running_loop()
    # Запас на снятие блокировки оставляем внутри общего срока, включая захват.
    grace = min(_TURN_LOCK_GRACE_SEC, settings.lock_ttl_sec / 10)
    lease_deadline = loop.time() + settings.lock_ttl_sec
    deadline = lease_deadline - grace
    lock = request.app.state.lock
    budget = asyncio.timeout_at(deadline)
    cleanup = asyncio.timeout_at(lease_deadline)
    token: str | None = None
    try:
        try:
            async with budget:
                token = await lock.acquire(thread_key)
                if token is None:
                    return error(409, "thread_busy")
                if loop.time() >= deadline:
                    return _turn_timeout()
                return await _run_locked(
                    request, identity=identity, chat_id=chat_id, thread_key=thread_key,
                    job_id=job_id, text=text, derived=derived, follow_up=follow_up,
                    stream=stream, history=history, attachments=attachments,
                )
        finally:
            # Если SET успел на сервере, но клиент не получил токен, ключ снимется по TTL.
            if token is not None:
                async with cleanup:
                    await lock.release(thread_key, token)
    except TimeoutError:
        if not (budget.expired() or cleanup.expired()):
            raise
        return _turn_timeout()
    except (
        ModelError,
        ParserError,
        FasError,
        OpenWebUIError,
        httpx.HTTPError,
        RedisError,
        GraphRecursionError,
    ) as exc:
        logger.warning("upstream failed", exc_info=exc)
        return error(503, "upstream_unavailable")


async def _run_locked(
    request: Request,
    *,
    identity: Identity,
    chat_id: str,
    thread_key: str,
    job_id: str | None,
    text: str,
    derived: bool,
    follow_up: bool,
    stream: bool,
    history: list[dict[str, str]] | None,
    attachments: list[Attachment] | None,
) -> JSONResponse | StreamingResponse:
    settings = request.app.state.settings
    config = run_config(
        thread_key,
        settings,
        client=identity.client,
        user_id=identity.user_id,
    )
    graph = request.app.state.graph
    completion: dict[str, Any] | None = None
    if attachments:
        taken = await _take_files(request, identity, attachments)
        if taken.ready and taken.job_id:
            await _bind_book(graph, config, taken.job_id, taken.book_name)
            job_id = taken.job_id
        if taken.reply is None and not text.strip():
            # Вопроса нет: граф не запускаем, спрашиваем, что узнать о книге.
            taken.reply = f"Книга {taken.book_name} загружена. Что хотите узнать?"
            taken.kind = "loaded"
        if taken.reply is not None:
            if text.strip():
                # Граф не запускался: вопрос остался без ответа на любом исходе приёма.
                taken.gaps = [*taken.gaps, INTAKE_QUESTION_PENDING]
            logger.info(
                "intake reply without graph kind=%s job_id=%s gaps=%d gap_kinds=%s",
                taken.kind,
                taken.job_id,
                len(taken.gaps),
                gap_kinds(taken.gaps),
            )
            completion = message_completion(
                taken.reply, thread_id=chat_id, gaps=taken.gaps
            )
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
            if abandoned_turn(snapshot, text):
                # Оборванный ход закрываем, как при привязке книги.
                # У check одно ребро в END.
                await graph.aupdate_state(
                    config, {"ask": {}, "user_question": ""}, as_node="check"
                )
                logger.info("turn abandoned: new question replaces the unfinished one")
            payload = decide_input(snapshot, text, job_id, history)
            logger.info("turn input kind=%s", input_kind(payload))
            try:
                await graph.ainvoke(payload, config, durability="sync")
            except GraphInterrupt:
                pass
            snapshot = await graph.aget_state(config)
    except JobMismatchError:
        return error(409, "job_mismatch")
    completion = render_completion(snapshot, thread_id=chat_id)
    if stream:
        return _event_stream(completion)
    return JSONResponse(completion)


# Сколько символов вопроса показывать в логе: хватает, чтобы узнать шаблон клиента.
_PREVIEW_CHARS = 60


def _log_question(identity: Identity, text: str, raw: str) -> None:
    """Размер вопроса и следы обёртки клиента, без полного текста.

    Начало вопроса (``preview``) пишем только при блоке ``<context>``: по нему узнаётся шаблон
    клиента. Обычный вопрос пользователя в лог не попадает, ``preview`` пустой.

    Open WebUI по умолчанию ставит перед вопросом RAG-шаблон и текст файла в
    ``<context><source …>`` (``RAG_SYSTEM_CONTEXT=False``). По этой строке на месте видно,
    пришёл ли такой блок в вопрос.
    """
    logger.info(
        "chat question client=%s user=%s chars=%d context_block=%s sources=%d "
        "attached_files=%s preview=%r",
        identity.client,
        identity.user_id,
        len(text),
        "<context>" in raw,
        raw.count("<source"),
        "<attached_files>" in raw,
        text[:_PREVIEW_CHARS] if "<context>" in raw else "",
    )


@dataclass
class _Taken:
    """Итог приёма файлов. ``reply`` — ответ без запуска графа, ``job_id`` — принятая книга.

    К чату привязываем только готовую книгу (``ready``). У неготовой ``job_id`` нужен для лога,
    а в реестре владельца она уже записана.
    """

    reply: str | None = None
    job_id: str | None = None
    book_name: str = ""
    ready: bool = False
    # Вид ответа без графа для логов: loaded, building, failed, several, problem.
    kind: str = ""
    # Причины, по которым приём не дал книгу: по одной на каждый неготовый или отказанный файл.
    gaps: list[str] = field(default_factory=list)


def _usable(
    attachments: list[Attachment], identity: Identity, request: Request
) -> list[Attachment]:
    """Вложения, которые разрешено брать. Ссылки Open WebUI разбираем только у его клиента."""
    from_openwebui = identity.client == "openwebui" or (
        identity.client == LOCAL and request.app.state.settings.auth_disabled
    )
    usable: list[Attachment] = []
    for item in attachments:
        if item.file_id is not None and not from_openwebui:
            logger.info(
                "intake attachment skipped reason=openwebui_tag_from_other_client "
                "client=%s name=%r file_id=%s",
                identity.client,
                item.filename,
                item.file_id,
            )
            continue
        usable.append(item)
    return usable


async def _take_files(
    request: Request, identity: Identity, attachments: list[Attachment]
) -> _Taken:
    """Загрузить файлы в парсер и записать в реестр владельца.

    Один файл: чат переходит на эту книгу, ход идёт дальше после ожидания готовности.
    Несколько файлов: чат не переключается, пользователь выбирает книгу сам. Все принятые джобы
    ждём параллельно, до ``INTAKE_WAIT_SEC`` на всех. В ответе готовые книги перечислены вместе
    (одна готовая — своей фразой), затем по строке на каждую неготовую («собирается») и на
    каждую, которую парсер не разобрал, затем отказы приёма. Все принятые джобы остаются в реестре.
    """
    if not attachments:
        return _Taken()
    state = request.app.state
    owner = owner_key(identity.client, identity.user_id)
    logger.info(
        "intake attachments found client=%s user=%s count=%d",
        identity.client,
        identity.user_id,
        len(attachments),
    )
    accepted: list[tuple[str, str, object]] = []
    problems: list[str] = []
    # Текст отказа у каждого свой, а в gaps причина без имени файла и без текста ошибки.
    gaps: list[str] = []
    for item in attachments:
        if item.data is not None:
            logger.info(
                "intake attachment name=%r source=inline size=%d", item.filename, len(item.data)
            )
        elif item.file_id is not None:
            logger.info(
                "intake attachment name=%r source=openwebui file_id=%s",
                item.filename,
                item.file_id,
            )
        else:
            logger.warning(
                "intake attachment unreadable name=%r problem=%r", item.filename, item.problem
            )
        data, problem = await _bytes_of(request, identity, item)
        job: dict[str, Any] = {}
        if data is not None:
            try:
                job = await state.parser.create_job(item.filename, data)
            except ParserError as exc:
                logger.warning(
                    "intake create_job refused name=%r status=%s code=%s",
                    item.filename,
                    exc.status,
                    exc.code or "-",
                )
                if exc.status >= 500:
                    raise
                problem = f"Парсер не принял файл {item.filename}: {exc.code or exc.status}."
        if not job:
            problems.append(problem)
            gaps.append(INTAKE_REFUSED)
            continue
        await state.registry.add(owner, str(job["job_id"]))
        accepted.append((item.filename, str(job["job_id"]), job.get("status")))
    if len(attachments) > 1:
        # Ждём все джобы параллельно: общее ожидание не больше INTAKE_WAIT_SEC, а не N раз по нему.
        finals = await asyncio.gather(
            *(
                _wait_for_job(state.parser, state.settings, job_id, status)
                for _name, job_id, status in accepted
            )
        )
        outcomes = [
            (name, final) for (name, _job, _status), final in zip(accepted, finals, strict=True)
        ]
        ready = [name for name, final in outcomes if final == "succeeded"]
        lines: list[str] = []
        if len(ready) > 1:
            lines.append(f"Загрузил книги: {', '.join(ready)}. Какую открыть?")
        elif ready:
            lines.append(f"Загрузил книгу {ready[0]}. Чтобы открыть её, напишите её имя.")
        for name, final in outcomes:
            if final == "succeeded":
                continue
            if final in _FINAL_STATUSES:
                lines.append(f"Парсер не смог разобрать {name}.")
                gaps.append(INTAKE_PARSE_FAILED)
            else:
                lines.append(_building_text(name))
                gaps.append(INTAKE_BUILDING)
        kind = "several" if accepted else "problem"
        return _Taken(reply="\n".join([*lines, *problems]), kind=kind, gaps=gaps)
    if not accepted:
        return _Taken(reply=problems[0], kind="problem", gaps=gaps)
    name, job_id, status = accepted[0]
    final = await _wait_for_job(state.parser, state.settings, job_id, status)
    if final == "succeeded":
        return _Taken(job_id=job_id, book_name=name, ready=True)
    if final in _FINAL_STATUSES:
        return _Taken(
            reply=f"Парсер не смог разобрать {name}.", kind="failed", gaps=[INTAKE_PARSE_FAILED]
        )
    return _Taken(
        reply=_building_text(name),
        job_id=job_id,
        book_name=name,
        kind="building",
        gaps=[INTAKE_BUILDING],
    )


async def _bytes_of(
    request: Request, identity: Identity, item: Attachment
) -> tuple[bytes | None, str]:
    """Байты файла или текст для пользователя. Сбои самого Open WebUI (5xx, сеть) всплывают."""
    if item.problem:
        return None, item.problem
    if item.data is not None:
        return item.data, ""
    openwebui = request.app.state.openwebui
    if openwebui is None or not openwebui.configured:
        logger.warning("intake openwebui not configured file_id=%s", item.file_id)
        return None, (
            f"Не могу получить файл {item.filename} из Open WebUI: приём файлов не настроен."
        )
    # Один текст на «нет файла», «нет доступа» и «чужой файл»: по ответу не угадать чужой id.
    unavailable = (
        f"Не могу получить файл {item.filename}: он не найден или принадлежит другому "
        "пользователю."
    )
    file_id = item.file_id or ""
    try:
        # Служебный ключ видит и чужие файлы, поэтому владельца сверяем до скачивания.
        owner = await openwebui.file_owner(file_id)
        if owner != identity.user_id:
            logger.warning(
                "intake openwebui owner mismatch file_id=%s owner=%s user=%s",
                file_id,
                owner,
                identity.user_id,
            )
            return None, unavailable
        logger.info(
            "intake openwebui owner match file_id=%s owner=%s user=%s",
            file_id,
            owner,
            identity.user_id,
        )
        return await openwebui.file_content(file_id), ""
    except OpenWebUIError as exc:
        if exc.status in (403, 404):
            return None, unavailable
        raise


async def _wait_for_job(parser: Any, settings: Any, job_id: str, status: object) -> str | None:
    """Статус джобы к концу ожидания ``INTAKE_WAIT_SEC``; не конечный, если не успела."""
    started = time.monotonic()
    deadline = started + settings.intake_wait_sec
    polls = 0
    while status not in _FINAL_STATUSES and time.monotonic() < deadline:
        await asyncio.sleep(settings.intake_poll_sec)
        status = (await parser.get_job(job_id)).get("status")
        polls += 1
    logger.info(
        "intake wait job_id=%s polls=%d status=%s seconds=%.1f",
        job_id,
        polls,
        status,
        time.monotonic() - started,
    )
    return status if isinstance(status, str) else None


async def _bind_book(graph: Any, config: dict[str, Any], job_id: str, book_name: str) -> None:
    """Привязать книгу к чату без запуска графа и отбросить прерванный ход.

    ``as_node="check"`` закрывает ход: у ``check`` единственное ребро в END, поэтому в снимке
    не остаётся ``next`` и сообщение идёт как новый ход на новой книге.
    """
    snapshot = await graph.aget_state(config)
    values = getattr(snapshot, "values", None) or {}
    pending = next_nodes(snapshot)
    old = values.get("job_id")
    if not pending and old == job_id:
        logger.info("intake bind skipped job_id=%s reason=already_bound", job_id)
        return
    await graph.aupdate_state(config, {"job_id": job_id, "book_name": book_name}, as_node="check")
    logger.info(
        "intake bind job_id %s -> %s dropped_pending=%s", old or "-", job_id, list(pending)
    )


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
