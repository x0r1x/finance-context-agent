"""One chat turn. The lock is taken before the graph runs."""

from __future__ import annotations

import asyncio
import json
import logging
import re
import time
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import aclosing, nullcontext, suppress
from dataclasses import dataclass, field, replace
from hashlib import sha256
from typing import Annotated, Any
from uuid import uuid4

import httpx
from anyio import CancelScope
from fastapi import APIRouter, Depends, Request
from fastapi.responses import JSONResponse, StreamingResponse
from langgraph.errors import GraphInterrupt, GraphRecursionError
from redis.exceptions import RedisError
from starlette.types import Receive, Scope, Send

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
from finance_context_agent.pending_op import (
    BOOK_READY,
    bind_progress,
    building_line,
    end_marker,
    log_pending,
    make_op,
    merge_pending,
    note_progress,
    parser_warning,
    progress_queue,
    remove_book_build,
    saved_book_build,
    still_working_text,
    unbind_progress,
)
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
from finance_context_agent.v2 import replay
from finance_context_agent.v2.pending import has_unfinished_analysis
from finance_context_agent.v2.session import build_input as v2_input
from finance_context_agent.v2.session import select as select_engine
from finance_context_agent.v2.tools.catalog_cache import catalog_turn

router = APIRouter()
logger = logging.getLogger("finance_context_agent.api")

_TURN_LOCK_GRACE_SEC = 5.0
# Своих строк хода у модели нет: после этой паузы говорим, что вопрос принят.
_THINKING_AFTER_SEC = 3.0
_THINKING = "Думаю над ответом…"
_UPSTREAM_ERRORS = (
    ModelError, ParserError, FasError, OpenWebUIError, httpx.HTTPError, RedisError,
    GraphRecursionError,
)
_THREAD_ID = re.compile(r"^[A-Za-z0-9_-]{1,255}$")
_JOB_ID = re.compile(r"^[A-Za-z0-9._-]{1,128}$")
# Статусы джобы парсера, после которых она не меняется.
_FINAL_STATUSES = {"succeeded", "degraded", "failed", "needs_input"}
_BOOK_FAILED = {"failed"}
# Причины ответа приёма файла без графа (docs/architecture.md §6): без имени файла и текста ошибки.
INTAKE_PARSE_FAILED = "intake:parse_failed"
INTAKE_REFUSED = "intake:refused"
INTAKE_BUILDING = "intake:building"
# Ответ приёма без графа при вопросе пользователя: вопрос не отвечен, что бы ни случилось с файлами.
INTAKE_QUESTION_PENDING = "intake:question_pending"


def _building_text(name: str, stage: str = "queued", started_at: float | None = None) -> str:
    """Ответ про книгу, которая не успела собраться за ``OP_WAIT_SEC``."""
    moment = time.time() if started_at is None else started_at
    return building_line(name, stage or "queued", moment)


def error(status: int, code: str) -> JSONResponse:
    return JSONResponse({"error": code}, status_code=status)


def _turn_timeout() -> JSONResponse:
    logger.warning("chat turn deadline exceeded")
    response = error(503, "turn_timeout")
    response.headers["Retry-After"] = "1"
    return response


@dataclass(frozen=True)
class _StreamError:
    """Ошибка хода, который уже отдаёт SSE. Код тот же, что у JSON ``{"error": ...}``."""

    code: str
    status: int = 503


@router.post("/v1/chat/completions", response_model=None)
async def chat_completions(
    request: Request,
    body: ChatRequest,
    identity: Annotated[Identity, Depends(require_identity)],
) -> JSONResponse | StreamingResponse:
    # Файлы берём только из последнего сообщения и разбираем один раз (разбор пишет в лог).
    attachments: list[Attachment] = []
    empty_pending = False
    try:
        text = last_user_text(body.messages)
    except ValueError as exc:
        # Сообщение только с Excel-файлом без текста допустимо. Проверка ролей уже пройдена.
        # Пустой текст без файла — только если в чате уже есть pending_op (забрать результат).
        if str(exc) == "user_message_required":
            attachments = _usable(attachments_from(body.messages[-1].content), identity, request)
            if not attachments:
                empty_pending = True
                text = ""
        if not attachments and not empty_pending:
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


async def _stop_stream_turn(task: asyncio.Task[Any]) -> None:
    if not task.done() and not task.cancelling():
        logger.info("stream disconnected, cancelling turn")
        task.cancel()
    # Starlette отменяет отправку потока; дождаться очистки нужно вне этой отмены.
    with CancelScope(shield=True), suppress(asyncio.CancelledError):
        await asyncio.shield(task)


class _TurnStreamResponse(StreamingResponse):
    def __init__(self, content: AsyncIterator[str], task: asyncio.Task[Any]) -> None:
        super().__init__(
            content,
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache"},
        )
        self.turn_task = task

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        try:
            await super().__call__(scope, receive, send)
        finally:
            # При обрыве во время send генератор может остаться на yield.
            await _stop_stream_turn(self.turn_task)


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
    handed = False
    try:
        try:
            async with budget:
                token = await lock.acquire(thread_key)
                if token is None:
                    return error(409, "thread_busy")
                if loop.time() >= deadline:
                    return _turn_timeout()
                if not stream:
                    return await _run_locked(
                        request, identity=identity, chat_id=chat_id, thread_key=thread_key,
                        deadline=deadline,
                        job_id=job_id, text=text, derived=derived, follow_up=follow_up,
                        stream=stream, history=history, attachments=attachments,
                    )
                queue: asyncio.Queue = asyncio.Queue()
                base = _chunk_base(message_completion("", thread_id=chat_id))
                task = asyncio.create_task(
                    _produce(
                        queue, request, deadline=deadline, lease_deadline=lease_deadline,
                        lock=lock, token=token, identity=identity, chat_id=chat_id,
                        thread_key=thread_key,
                        job_id=job_id, text=text, derived=derived, follow_up=follow_up,
                        stream=stream, history=history, attachments=attachments,
                    )
                )
                # После запуска задаче принадлежат и дедлайн, и блокировка, даже без HTTP-клиента.
                handed = True
                # До паузы ошибка ещё уходит своим HTTP-кодом, а быстрый ответ - без лишней строки.
                try:
                    async with asyncio.timeout(_THINKING_AFTER_SEC):
                        first = await queue.get()
                except TimeoutError:
                    logger.info("stream thinking shown after_sec=%s", _THINKING_AFTER_SEC)
                    first = _THINKING
            if first is end_marker():
                result = await task
                if isinstance(result, dict):
                    return _event_stream(result)
                return _error_response(result)
            return _TurnStreamResponse(_relay(first, queue, task, base), task)
        finally:
            # Если SET успел на сервере, но клиент не получил токен, ключ снимется по TTL.
            if token is not None and not handed:
                async with cleanup:
                    await lock.release(thread_key, token)
    except TimeoutError:
        if not (budget.expired() or cleanup.expired()):
            raise
        return _turn_timeout()
    except _UPSTREAM_ERRORS as exc:
        logger.warning("upstream failed", exc_info=exc)
        return error(503, "upstream_unavailable")


async def _produce(
    queue: asyncio.Queue, request: Request, *, deadline: float, lease_deadline: float,
    lock: Any, token: str, thread_key: str, **kwargs: Any,
) -> Any:
    progress = bind_progress(queue)
    try:
        budget = asyncio.timeout_at(deadline)
        try:
            async with budget:
                result = await _run_locked(
                    request, thread_key=thread_key, deadline=deadline, **kwargs,
                )
        except TimeoutError as exc:
            if budget.expired():
                logger.warning("chat turn deadline exceeded")
                result = _StreamError("turn_timeout")
            else:
                logger.warning("stream upstream timed out", exc_info=exc)
                result = _StreamError("upstream_unavailable")
        except _UPSTREAM_ERRORS as exc:
            logger.warning("stream upstream failed", exc_info=exc)
            result = _StreamError("upstream_unavailable")
        except Exception:
            logger.exception("stream producer failed")
            result = _StreamError("internal_error", 500)
        return _as_producer_result(result)
    finally:
        try:
            async with asyncio.timeout_at(lease_deadline):
                await lock.release(thread_key, token)
        except (TimeoutError, RedisError) as exc:
            logger.warning("stream lock release failed error=%s", type(exc).__name__)
        finally:
            unbind_progress(progress)
            queue.put_nowait(end_marker())


def _as_producer_result(result: Any) -> Any:
    """JSON-ошибка хода становится тем же кодом, что уйдёт в кадр SSE."""
    if isinstance(result, JSONResponse) and result.status_code >= 400:
        return _StreamError(_error_code(result), result.status_code)
    return result


def _error_code(response: JSONResponse) -> str:
    try:
        payload = json.loads(bytes(response.body))
    except (TypeError, json.JSONDecodeError):
        return "upstream_unavailable"
    code = payload.get("error") if isinstance(payload, dict) else None
    if isinstance(code, str) and code:
        return code
    return "upstream_unavailable"


def _error_response(result: Any) -> JSONResponse:
    """Ответ до первого кадра: таймаут с ``Retry-After``, остальное — JSON с тем же кодом."""
    if isinstance(result, _StreamError):
        if result.code == "turn_timeout":
            return _turn_timeout()
        return error(result.status, result.code)
    if isinstance(result, JSONResponse):
        return result
    return error(503, "upstream_unavailable")


async def _relay(
    first: str,
    queue: asyncio.Queue,
    task: asyncio.Task[Any],
    base: dict[str, Any],
) -> AsyncIterator[str]:
    """Передаёт прогресс. Ход сам освобождает блокировку после остановки."""
    sent = [first]
    try:
        yield _frame(base, {"role": "assistant", "content": first}, None)
        while True:
            item = await queue.get()
            if item is end_marker():
                break
            line = str(item)
            if line == sent[-1]:
                continue
            sent.append(line)
            yield _frame(base, {"content": f"\n\n{line}"}, None)
        result = await task
        if not isinstance(result, dict):
            code = result.code if isinstance(result, _StreamError) else "upstream_unavailable"
            yield f"data: {json.dumps({'error': code}, ensure_ascii=False)}\n\n"
            return
        message = result["choices"][0]["message"]["content"]
        # Продолжение последней строки хода дописываем к ней, остальное - с нового абзаца.
        gap = "" if message.startswith(sent[-1]) else "\n\n"
        for earlier in reversed(sent):
            if earlier and message.startswith(earlier):
                message = message[len(earlier):]
                break
        if message:
            yield _frame(base, {"content": gap + message}, None)
        yield _frame(base, {}, "stop")
        yield "data: [DONE]\n\n"
    finally:
        await _stop_stream_turn(task)


def _respond(
    completion: dict[str, Any], stream: bool
) -> JSONResponse | StreamingResponse | dict[str, Any]:
    """Пока ход пишет прогресс в очередь, наружу уходит словарь: кадры соберёт ``_relay``."""
    if progress_queue() is not None:
        return completion
    if stream:
        return _event_stream(completion)
    return JSONResponse(completion)


async def _store_pending(
    graph: Any,
    config: dict[str, Any],
    op: dict[str, Any],
    previous: dict[str, Any],
    text: str,
) -> None:
    stored = dict(op)
    if text.strip() and not stored.get("for_question"):
        stored["for_question"] = text
    same = (
        previous
        and previous.get("kind") == stored.get("kind")
        and previous.get("job_id") == stored.get("job_id")
        and previous.get("op_id", "") == stored.get("op_id", "")
    )
    if same:
        log_pending("checked", stored, status="running")
    else:
        log_pending("created", stored)
    await graph.aupdate_state(
        config, {"pending_op": merge_pending(stored, previous)}, as_node="check",
    )


async def _pending_view(request: Request, identity: Identity, op: dict[str, Any]) -> dict[str, Any]:
    from finance_context_agent.pending_op import load_pending_view

    fas = getattr(request.app.state, "fas", None)
    # Клиент анализа живёт в графе. Пустой снимок: узел сам спросит статус один раз.
    if op.get("kind") != "book_build" and fas is None:
        return {}
    return await load_pending_view(
        op,
        parser=request.app.state.parser,
        fas=fas,
        user=owner_key(identity.client, identity.user_id),
        ttl_sec=request.app.state.settings.pending_op_ttl_sec,
    )


def _chunk_base(completion: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": completion["id"],
        "object": "chat.completion.chunk",
        "created": completion["created"],
        "model": completion["model"],
    }


async def _run_locked(
    request: Request,
    *,
    identity: Identity,
    chat_id: str,
    thread_key: str,
    deadline: float,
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
    engine, graph, config = await select_engine(request.app.state, config)
    is_v2 = engine == "v2"
    receipt = replay.Replay({})
    if is_v2:
        config["configurable"]["v2_deadline"] = deadline - min(1.0, settings.lock_ttl_sec / 20)
        config["configurable"]["v2_dispatch_id"] = uuid4().hex
        keys = request.headers.getlist("idempotency-key")
        snapshot = await graph.aget_state(config)
        try:
            receipt = replay.begin(
                snapshot, chat_id, keys,
                replay.fingerprint((await request.json())["messages"], job_id) if keys else "",
                job_id,
            )
        except replay.ReplayError as exc:
            return error(exc.status, exc.code)
        if attachments and settings.v2_suspended and not receipt.repeated:
            return error(409, "new_operations_suspended")
        if jobs := receipt.required_jobs(snapshot):
            owner = owner_key(identity.client, identity.user_id)
            if not jobs.issubset(await request.app.state.registry.jobs(owner)):
                return error(403, "book_not_available")
        if receipt.key and attachments:
            attachments = list(attachments)
            hashes = []
            for i, item in enumerate(attachments):
                if item.file_id:
                    data, _ = await _bytes_of(request, item, owner=identity)
                    if data is None:
                        return error(403, "book_not_available")
                    hashes.append(sha256(data).hexdigest())
                    attachments[i] = replace(item, data=data)
            if hashes != receipt.record.setdefault("files", hashes):
                return error(409, "idempotency_conflict")
        if receipt.answer:
            return _respond(receipt.answer, stream)
        if receipt.poll or receipt.continuing:
            # The accepted turn has already consumed its attachments. Continue
            # at the saved node, or poll only the bound analysis without planning.
            attachments = []
            job_id = None
            text = "" if receipt.poll else (snapshot.values.get("question") or "")
    completion: dict[str, Any] | None = None
    existing_op: dict[str, Any] = {}
    taken: _Taken | None = None
    if attachments or (text.strip() == "" and not (receipt.continuing or receipt.poll)):
        peeked = await graph.aget_state(config)
        existing_op = dict((getattr(peeked, "values", None) or {}).get("pending_op") or {})
        values = getattr(peeked, "values", None) or {}
        has_pending_analysis = is_v2 and (
            (values.get("memory") or {}).get("fas_v2", {}).get("pending")
        )
        if is_v2 and attachments and has_unfinished_analysis(values.get("memory") or {}):
            return error(409, "finish_pending_analysis_before_upload")
        if not attachments and not existing_op and not has_pending_analysis:
            return error(400, "user_message_required")
    if attachments:
        async def save_uploads(accepted: list, problems: list) -> None:
            # The parser has returned stable job IDs. Keep these across an SSE
            # disconnect, even if it arrives before we can finish polling.
            receipt.state.pop("active", None)
            receipt.record["jobs"] = [job for _, job, _ in accepted]
            receipt.record["uploads"] = [accepted, problems]
            # A check-node write consumes the interrupt. Link the response
            # to the exact turn before persisting the job, even for a rebuild.
            if (
                len(attachments) == 1
                and len(accepted) == 1
                and accepted[0][1] == values.get("job_id")
                and text.strip()
                and interrupts_of(peeked)
            ):
                receipt.record["reply_to"] = values.get("turn_id")
                receipt.record["jobs"] = sorted(receipt.required_jobs(peeked))
            await graph.aupdate_state(config, {"replay": receipt.state}, as_node="check")

        async def remember_builds(builds: dict[str, Any]) -> None:
            nonlocal existing_op
            existing_op = merge_pending(builds, existing_op)
            await graph.aupdate_state(config, {"pending_op": existing_op}, as_node="check")

        taken = await _take_files(
            request, identity, attachments, existing_op,
            remember=remember_builds if stream else None, question=text,
            require_owner=is_v2,
            restore=receipt.uploads,
            save=save_uploads if receipt.key else None,
        )
        if taken.ready and taken.job_id:
            await _bind_book(graph, config, taken.job_id, taken.book_name)
            job_id = taken.job_id
            if receipt.key:
                receipt.record.pop("uploads", None)
                receipt.state["active"] = receipt.key
        if taken.reply is None and not text.strip():
            # Вопроса нет: граф не запускаем, спрашиваем, что узнать о книге.
            note = ""
            if taken.warnings:
                warning = taken.warnings[0]
                note = f" Предупреждение парсера: {warning.get('message') or warning.get('code')}."
            taken.reply = f"Книга {taken.book_name} загружена. Что хотите узнать?{note}"
            taken.kind = "loaded"
        for settled_job in taken.settled_builds:
            if build := saved_book_build(existing_op, settled_job):
                log_pending("closed", build, reason="intake_finished")
                existing_op = remove_book_build(existing_op, settled_job)
        if taken.pending_op:
            await _store_pending(graph, config, taken.pending_op, existing_op, text)
        elif taken.settled_builds:
            await graph.aupdate_state(config, {"pending_op": existing_op}, as_node="check")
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
            if taken.warnings:
                completion["warnings"] = list(taken.warnings)
            incomplete = taken.pending_op or "v2:new_operations_suspended" in taken.gaps
            if receipt.key and not incomplete:
                receipt.intake_response(completion)
            if receipt.state:
                await graph.aupdate_state(config, {"replay": receipt.state}, as_node="check")
            return _respond(completion, stream)
    if job_id and is_v2:
        owner = owner_key(identity.client, identity.user_id)
        if job_id not in await request.app.state.registry.jobs(owner):
            return error(403, "book_not_available")
    elif job_id:
        # Книга пользователя попадает в реестр, как только он прислал её job_id.
        await request.app.state.registry.add(
            owner_key(identity.client, identity.user_id), job_id
        )
    snapshot = await graph.aget_state(config)
    stored_question = str((getattr(snapshot, "values", None) or {}).get("question") or "")
    repeat_pause = (
        derived
        and not receipt.key
        and not follow_up
        and bool(interrupts_of(snapshot))
        and text.strip() == stored_question.strip()
    )
    try:
        if repeat_pause:
            ensure_same_job(snapshot, job_id)
        else:
            if is_v2 and abandoned_turn(snapshot, text):
                # Do not forget an accepted action. Reconcile its checkpoint first.
                return error(409, "unfinished_turn_retry_previous_question")
            if abandoned_turn(snapshot, text):
                # Оборванный ход закрываем, как при привязке книги.
                # У check одно ребро в END.
                await graph.aupdate_state(
                    config, {"ask": {}, "user_question": ""}, as_node="check"
                )
                logger.info("turn abandoned: new question replaces the unfinished one")
            if receipt.continuing:
                payload = None
            elif is_v2:
                payload = v2_input(snapshot, text, job_id, receipt.state)
            else:
                payload = decide_input(snapshot, text, job_id, history)
            if taken is not None and taken.warnings and isinstance(payload, dict):
                payload["warnings"] = [
                    *list(payload.get("warnings") or []),
                    *taken.warnings,
                ]
            op = dict((getattr(snapshot, "values", None) or {}).get("pending_op") or {})
            if op and isinstance(payload, dict):
                payload["pending_view"] = await _pending_view(request, identity, op)
            logger.info("turn input kind=%s", input_kind(payload))
            with catalog_turn() if is_v2 else nullcontext(), suppress(GraphInterrupt):
                if stream and progress_queue() is not None:
                    async for _chunk in graph.astream(
                        payload, config, stream_mode="custom", durability="sync"
                    ):
                        pass
                else:
                    await graph.ainvoke(payload, config, durability="sync")
            snapshot = await graph.aget_state(config)
    except JobMismatchError:
        return error(409, "job_mismatch")
    completion = (
        replay.completion(snapshot, chat_id)
        if is_v2 else render_completion(snapshot, thread_id=chat_id)
    )
    return _respond(completion, stream)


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
    pending_op: dict[str, Any] = field(default_factory=dict)
    warnings: list[dict[str, Any]] = field(default_factory=list)
    settled_builds: list[str] = field(default_factory=list)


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
    request: Request,
    identity: Identity,
    attachments: list[Attachment],
    pending: dict[str, Any] | None = None,
    *,
    remember: Callable[[dict[str, Any]], Awaitable[None]] | None = None,
    question: str = "",
    require_owner: bool = False,
    restore: list | None = None,
    save: Callable[[list, list], Awaitable[None]] | None = None,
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
    if restore:
        accepted, problems = restore
        gaps = [INTAKE_REFUSED] * len(problems)
    # Accepted and rejected items together form a durable prefix of the
    # fingerprinted attachment list. Only the suffix can still require POST.
    for item in attachments[len(accepted) + len(problems):]:
        if require_owner and state.settings.v2_suspended:
            problems = [*problems, "Загрузка остальных файлов приостановлена."]
            gaps.append("v2:new_operations_suspended")
            break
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
        data, problem = await _bytes_of(request, item, owner=identity if require_owner else None)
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
        else:
            await state.registry.add(owner, str(job["job_id"]))
            accepted.append((item.filename, str(job["job_id"]), job.get("status")))
        if save:
            await save(accepted, problems)
    saved = pending
    if remember is not None:
        # После первого кадра клиент может уйти: к этому моменту работа уже записана.
        started = time.time()
        builds: dict[str, Any] = {}
        for name, job_id, status in accepted:
            if status in _FINAL_STATUSES or _same_build(pending, job_id):
                continue
            op = _book_op(job_id, name, started, pending)
            if question.strip():
                op["for_question"] = question
            builds = merge_pending(builds, op)
            log_pending("created", op)
        if builds:
            await remember(builds)
            saved = merge_pending(builds, pending or {})
    if len(attachments) > 1:
        # Ждём все джобы параллельно: общее ожидание не больше INTAKE_WAIT_SEC, а не N раз по нему.
        finals = await asyncio.gather(
            *(
                _wait_for_job(
                    state.parser,
                    state.settings,
                    job_id,
                    status,
                    once=_same_build(pending, job_id),
                )
                for _name, job_id, status in accepted
            )
        )
        outcomes = [
            (name, job_id, final)
            for (name, job_id, _status), final in zip(accepted, finals, strict=True)
        ]
        ready = [name for name, _job, final in outcomes if final[0] == "succeeded"]
        lines: list[str] = []
        if len(ready) > 1:
            lines.append(f"Загрузил книги: {', '.join(ready)}. Какую открыть?")
        elif ready:
            lines.append(f"Загрузил книгу {ready[0]}. Чтобы открыть её, напишите её имя.")
        held: dict[str, Any] = {}
        warnings: list[dict[str, Any]] = []
        for name, job_id, final in outcomes:
            status, stage, started_at = final
            if status == "succeeded":
                continue
            if status in BOOK_READY:
                lines.append(f"Загрузил книгу {name}. Чтобы открыть её, напишите её имя.")
                warning = parser_warning(status or "", {"status": status})
                if warning is not None:
                    warnings.append(warning)
                continue
            if status in _BOOK_FAILED:
                lines.append(f"Парсер не смог разобрать {name}.")
                gaps.append(INTAKE_PARSE_FAILED)
            else:
                lines.append(_building_text(name, stage, started_at))
                gaps.append(INTAKE_BUILDING)
                held = merge_pending(held, _book_op(job_id, name, started_at, saved))
        kind = "several" if accepted else "problem"
        return _Taken(
            reply="\n".join([*lines, *problems]),
            kind=kind,
            gaps=gaps,
            pending_op=held,
            warnings=warnings,
            settled_builds=[
                job_id for _, job_id, final in outcomes if final[0] in _FINAL_STATUSES
            ],
        )
    if not accepted:
        return _Taken(reply=problems[0], kind="problem", gaps=gaps)
    name, job_id, status = accepted[0]
    final, stage, started_at = await _wait_for_job(
        state.parser,
        state.settings,
        job_id,
        status,
        once=_same_build(pending, job_id),
    )
    if final in BOOK_READY:
        warning = None if final == "succeeded" else parser_warning(final or "", {"status": final})
        return _Taken(
            job_id=job_id,
            book_name=name,
            ready=True,
            warnings=[warning] if warning else [],
        )
    if final in _BOOK_FAILED:
        return _Taken(
            reply=f"Парсер не смог разобрать {name}.", kind="failed", gaps=[INTAKE_PARSE_FAILED],
            settled_builds=[job_id],
        )
    return _Taken(
        reply=_building_text(name, stage, started_at),
        job_id=job_id,
        book_name=name,
        kind="building",
        gaps=[INTAKE_BUILDING],
        pending_op=_book_op(job_id, name, started_at, saved),
    )


async def _bytes_of(
    request: Request, item: Attachment, *, owner: Identity | None = None,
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
    try:
        if owner is not None:
            if owner.client != "openwebui" or not await openwebui.file_owned_by(
                item.file_id or "", owner.user_id,
            ):
                return None, "Нет подтверждённого доступа к файлу Open WebUI."
        # Legacy uses the existing service-key download contract.
        return await openwebui.file_content(item.file_id or ""), ""
    except OpenWebUIError as exc:
        if exc.status in (403, 404):
            return None, f"Не могу получить файл {item.filename}: он не найден или недоступен."
        raise


def _same_build(pending: dict[str, Any] | None, job_id: str) -> bool:
    """Та же сборка уже в чате: один GET, без второго ``OP_WAIT_SEC``."""
    return saved_book_build(pending or {}, job_id) is not None


def _book_op(
    job_id: str, name: str, started_at: float, pending: dict[str, Any] | None,
) -> dict[str, Any]:
    if saved := saved_book_build(pending or {}, job_id):
        return saved
    return {**make_op("book_build", job_id=job_id, started_at=started_at), "book_name": name}


def _event_progress(payload: str) -> tuple[str, str] | None:
    """Стадия из data SSE, если это JSON со ``status`` или ``stage``. Иначе события нет."""
    try:
        body = json.loads(payload)
    except json.JSONDecodeError:
        return None
    if not isinstance(body, dict):
        return None
    status = body.get("status")
    stage = body.get("stage") or status
    if not isinstance(status, str) and not isinstance(stage, str):
        return None
    return (status if isinstance(status, str) else "", str(stage or ""))


async def _read_job_events(
    parser: Any,
    job_id: str,
    *,
    deadline: float,
    status: object,
    stage: str,
    started_at: float,
    once: bool,
) -> tuple[object, str]:
    """SSE джобы, если клиент его умеет. Нет метода или это не поток — остаётся опрос."""
    watch = getattr(parser, "iter_job_events", None)
    if watch is None or once or status in _FINAL_STATUSES:
        return status, stage
    try:
        async with aclosing(watch(job_id, deadline=deadline)) as events:
            async for _event_id, payload in events:
                parsed = _event_progress(payload)
                if parsed is None:
                    continue
                status, stage = parsed
                if status in _FINAL_STATUSES:
                    return status, stage
                note_progress(still_working_text(stage or "queued", started_at, kind="book_build"))
    except (OSError, httpx.HTTPError, TimeoutError):
        logger.warning("parser events failed job_id=%s", job_id)
    return status, stage


async def _wait_for_job(
    parser: Any,
    settings: Any,
    job_id: str,
    status: object,
    *,
    once: bool = False,
) -> tuple[str | None, str, float]:
    """Статус джобы к концу ``OP_WAIT_SEC``. ``once`` — только один GET, без нового ожидания."""
    started_at = time.time()
    started = time.monotonic()
    deadline = started + settings.op_wait_sec
    stage = str(status or "")
    polls = 0
    shown = stage
    if status not in _FINAL_STATUSES:
        note_progress(still_working_text(stage or "queued", started_at, kind="book_build"))
    status, stage = await _read_job_events(
        parser,
        job_id,
        deadline=deadline,
        status=status,
        stage=stage,
        started_at=started_at,
        once=once,
    )
    try:
        async with asyncio.timeout(max(deadline - time.monotonic(), 0)):
            while status not in _FINAL_STATUSES and time.monotonic() < deadline:
                body = await parser.get_job(job_id)
                status = body.get("status") if isinstance(body, dict) else status
                stage = str((body.get("stage") if isinstance(body, dict) else "") or status or "")
                if stage != shown and status not in _FINAL_STATUSES:
                    note_progress(
                        still_working_text(stage or "queued", started_at, kind="book_build")
                    )
                    shown = stage
                polls += 1
                if once or status in _FINAL_STATUSES:
                    break
                await asyncio.sleep(settings.intake_poll_sec)
    except TimeoutError:
        logger.info("intake poll deadline job_id=%s", job_id)
    logger.info(
        "intake wait job_id=%s polls=%d status=%s seconds=%.1f",
        job_id,
        polls,
        status,
        time.monotonic() - started,
    )
    return (status if isinstance(status, str) else None), stage, started_at


async def _bind_book(graph: Any, config: dict[str, Any], job_id: str, book_name: str) -> None:
    """Привязать книгу к чату без запуска графа и отбросить прерванный ход.

    ``as_node="check"`` закрывает ход: у ``check`` единственное ребро в END, поэтому в снимке
    не остаётся ``next`` и сообщение идёт как новый ход на новой книге.
    """
    snapshot = await graph.aget_state(config)
    values = getattr(snapshot, "values", None) or {}
    pending = next_nodes(snapshot)
    old = values.get("job_id")
    old_op = values.get("pending_op") or {}
    remaining = remove_book_build(old_op, job_id)
    # Клиент может прикладывать ту же книгу к каждому сообщению: вопрос агента ждёт ответа.
    if set(pending) <= {"ask_user"} and old == job_id and remaining == old_op:
        logger.info("intake bind skipped job_id=%s reason=already_bound", job_id)
        return
    await graph.aupdate_state(
        config, {"job_id": job_id, "book_name": book_name, "pending_op": remaining},
        as_node="check",
    )
    if build := saved_book_build(old_op, job_id):
        log_pending("closed", build, status="succeeded")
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
