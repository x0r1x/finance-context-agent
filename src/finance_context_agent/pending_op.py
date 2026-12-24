"""Незаконченная операция чата (docs/architecture.md §4).

Одна таблица стадий и один текст «ещё считаю»: их зовут и ответ хода, и строка
на следующем сообщении, и кадры стрима. Своих статусов нет, кроме ``expired``.
"""

from __future__ import annotations

import asyncio
import logging
import time
from contextlib import aclosing
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Any

import httpx

logger = logging.getLogger("finance_context_agent.graph")

# Стадии парсера (§4). Чужую строку не подменяем чужим текстом из таблицы.
_STAGE_TEXT = {
    "queued": "в очереди на разбор",
    "running": "читаю файл",
    "parse": "читаю файл",
    "layout": "разбираю листы и таблицы",
    "relations": "связываю формулы",
    "graph": "связываю формулы",
    "build": "собираю книгу",
    "compile": "собираю книгу",
    "render": "собираю книгу",
    "done": "книга готова",
    "failed": "разбор не удался",
}
# Готовая книга парсера — не только succeeded (§4).
BOOK_READY = frozenset({"succeeded", "degraded", "needs_input"})
_RUNNING = frozenset({"queued", "running"})
# Вид роутера: текст для CLM записан в §8, в прогоне router_eval его не было.
PENDING_KIND = "pending"
PENDING_TEXT = "вопрос про незаконченную операцию: статус, результат или отмена"
# Подтверждение отмены — пауза рядом с route_pick, не поле route и не вид роутера.
PENDING_CANCEL = "pending_cancel"
_STATUS_READ_SEC = 5.0

_progress: ContextVar[asyncio.Queue | None] = ContextVar("fca_pending_progress", default=None)
_END = object()


def bind_progress(queue: asyncio.Queue) -> Any:
    return _progress.set(queue)


def unbind_progress(token: Any) -> None:
    _progress.reset(token)


def progress_queue() -> asyncio.Queue | None:
    return _progress.get()


def note_progress(text: str) -> None:
    """Кадр стрима. Вне стрима ``get_stream_writer`` падает — это норма, кадр не нужен."""
    if not text:
        return
    queue = _progress.get()
    if queue is not None:
        queue.put_nowait(text)
    try:
        from langgraph.config import get_stream_writer

        get_stream_writer()(text)
    except Exception:
        return


def end_marker() -> object:
    return _END


def stage_phrase(stage: str) -> str | None:
    """Текст стадии парсера или ``None``, если стадии нет в таблице §4."""
    return _STAGE_TEXT.get(stage)


def elapsed_phrase(started_at: float, now: float | None = None) -> str:
    """Целые минуты от ``started_at``. Ноль — «только что», без «через минуту»."""
    minutes = int(((now if now is not None else time.time()) - started_at) // 60)
    if minutes <= 0:
        return "только что"
    return f"прошло {minutes} мин"


def still_working_text(
    stage: str,
    started_at: float,
    *,
    kind: str,
    now: float | None = None,
) -> str:
    """Строка «ещё считаю». У анализа своей таблицы стадий нет: статус как есть."""
    when = elapsed_phrase(started_at, now)
    if kind != "book_build":
        status = stage or "running"
        return f"ещё считаю: {status}, {when}"
    phrase = stage_phrase(stage)
    if phrase is None:
        # Сырое значение — в лог. Человеку нейтральная строка, без чужого текста таблицы.
        logger.info("pending_op stage=%s", stage or "-")
        return f"ещё считаю, {when}"
    return f"ещё считаю: {phrase}, {when}"


def building_line(name: str, stage: str, started_at: float, now: float | None = None) -> str:
    """Ответ приёма, когда книга не успела собраться за ``OP_WAIT_SEC``."""
    line = still_working_text(stage or "queued", started_at, kind="book_build", now=now)
    return f"{line}. Книга {name}."


# Столько после приёма файла 404 значит «парсер задачу ещё не видит», а не «книги нет».
_UNSEEN_BUILD_SEC = 120.0


def expired(op: dict[str, Any], ttl_sec: float, now: float | None = None) -> bool:
    """Строго старше срока. Ровно ``PENDING_OP_TTL_SEC`` ещё не истёк."""
    started = float(op.get("started_at") or 0)
    return (now if now is not None else time.time()) - started > ttl_sec


def log_pending(verb: str, op: dict[str, Any], **extra: object) -> None:
    """``pending_op created|checked|closed|expired``. Вопрос и ключ не пишем."""
    started = float(op.get("started_at") or time.time())
    age = max(0, int(time.time() - started))
    op_id = str(op.get("op_id") or "") or "-"
    tail = "".join(f" {key}={value}" for key, value in extra.items())
    logger.info(
        "pending_op %s kind=%s job=%s op=%s age_s=%s%s",
        verb,
        op.get("kind") or "-",
        op.get("job_id") or "-",
        op_id,
        age,
        tail,
    )


def make_op(
    kind: str,
    *,
    job_id: str,
    op_id: str = "",
    started_at: float,
    idempotency_key: str = "",
    for_question: str = "",
) -> dict[str, Any]:
    return {
        "kind": kind,
        "job_id": job_id,
        "op_id": op_id,
        "started_at": started_at,
        "idempotency_key": idempotency_key,
        "for_question": for_question,
    }


def _pending_items(op: dict[str, Any]) -> list[dict[str, Any]]:
    if not op:
        return []
    head = {key: value for key, value in op.items() if key != "queue"}
    return [head, *(item for item in op.get("queue") or [] if isinstance(item, dict))]


def _pending_head(items: list[dict[str, Any]]) -> dict[str, Any]:
    if not items:
        return {}
    return {**items[0], **({"queue": items[1:]} if len(items) > 1 else {})}


def merge_pending(primary: dict[str, Any], previous: dict[str, Any]) -> dict[str, Any]:
    """Сохраняет обе операции, оставляя новую первой для следующего запроса."""
    unique = {}
    for item in [*_pending_items(primary), *_pending_items(previous)]:
        key = (item.get("kind"), item.get("job_id"), item.get("op_id"))
        unique.setdefault(key, item)
    return _pending_head(list(unique.values()))


def advance_pending(op: dict[str, Any]) -> dict[str, Any]:
    return _pending_head(_pending_items(op)[1:])


def remove_book_build(op: dict[str, Any], job_id: str) -> dict[str, Any]:
    return _pending_head([
        item for item in _pending_items(op)
        if not (item.get("kind") == "book_build" and item.get("job_id") == job_id)
    ])


def saved_book_build(op: dict[str, Any], job_id: str) -> dict[str, Any] | None:
    return next(
        (item for item in _pending_items(op)
         if item.get("kind") == "book_build" and item.get("job_id") == job_id),
        None,
    )


def sole_build(op: dict[str, Any], view: dict[str, Any]) -> str:
    """Единственная сборка чата без книги: ``ready``, ``running`` или пусто (не про неё)."""
    builds = [i for i in _pending_items(op) if i.get("kind") == "book_build"]
    if len(builds) != 1 or op.get("kind") != "book_build":
        return ""
    status = str(view.get("status") or "")
    if _ready("book_build", status):
        return "ready"
    return "running" if status in _RUNNING or status == "unavailable" else ""


def parser_warning(status: str, body: dict[str, Any] | None) -> dict[str, Any] | None:
    """Предупреждение парсера. ``metric`` не выдумываем; ``message`` — только если он уже в теле."""
    if status not in {"degraded", "needs_input"}:
        return None
    item: dict[str, Any] = {"source": "parser", "code": status}
    message = body.get("message") if isinstance(body, dict) else None
    if isinstance(message, str) and message.strip():
        item["message"] = message.strip()
    return item


def book_label(op: dict[str, Any], view: dict[str, Any], book_name: str, job_id: str) -> str:
    """Имя для текста берётся только из данных книги операции."""
    if book_name and job_id and job_id == str(op.get("job_id") or ""):
        return book_name
    body = view.get("body") if isinstance(view.get("body"), dict) else {}
    filename = str(body.get("source_filename") or "").strip()
    return filename or str(op.get("book_name") or "") or "книга"


def wants_cancel(text: str) -> bool:
    """Затвор внутри вида ``pending``: «отмени», «отмена», «отменить».

    Это не список фраз вместо роутера. Вид ``pending`` выбирает CLM; без этого вида
    основа «отмен» ход не отменяет.
    """
    return "отмен" in text.casefold()


@dataclass
class PendingDecision:
    """Что сделать с живой операцией на этом ходе.

    ``stop``: ход отвечает этой строкой и дальше вопрос не считает.
    ``line`` при ``stop=False``: дописать к обычному ответу (``unmet_note``).
    ``clear``: стереть ``pending_op``.
    """

    stop: bool = False
    line: str = ""
    clear: bool = False
    cancel: str = ""  # ask | unsupported | ""
    warnings: list[dict[str, Any]] = field(default_factory=list)
    deliver_analysis: bool = False
    expired_fas: bool = False
    log_verb: str = ""
    log_extra: dict[str, object] = field(default_factory=dict)


def decide_pending(
    op: dict[str, Any],
    view: dict[str, Any],
    question: str,
    *,
    book_name: str,
    job_id: str,
    router_kind: str | None,
    router_on: bool,
) -> PendingDecision:
    """Ветки §3–§4 после одного GET. ``router_kind is None`` — роутер ещё не ответил.

    До ответа роутера решаются только срок, терминальные статусы и пустое сообщение.
    Вопрос про операцию (вид ``pending``) разбирается вторым вызовом.
    """
    if not op:
        return PendingDecision()
    status = str(view.get("status") or "")
    kind = str(op.get("kind") or "")
    name = book_label(op, view, book_name, job_id)
    asked = question.strip()
    ready = _ready(kind, status)
    running = status in _RUNNING

    if status == "expired":
        original = str(op.get("for_question") or "").strip()
        independent = (
            kind in {"analysis", "fas_load"}
            and bool(asked and original and asked != original)
            and router_kind != PENDING_KIND
        )
        return PendingDecision(
            stop=not independent,
            line="Результат устарел.",
            clear=True,
            log_verb="expired",
            expired_fas=not independent and kind in {"analysis", "fas_load"},
        )
    if status == "not_found":
        line = "Книга не найдена." if kind == "book_build" else "Операция не найдена."
        return PendingDecision(stop=not asked, line=line, clear=True, log_verb="closed")
    if status == "failed":
        line = _failed_line(kind, view)
        return PendingDecision(
            stop=not asked, line=line, clear=True, log_verb="closed", log_extra={"status": status}
        )
    if status == "cancelled":
        return PendingDecision(
            stop=not asked,
            line="Расчёт отменён.",
            clear=True,
            log_verb="closed",
            log_extra={"status": status},
        )
    if status == "unavailable":
        return PendingDecision(
            stop=not asked or router_kind == PENDING_KIND,
            line="Не удалось проверить статус операции. Она сохранена, спросите позже.",
            log_verb="checked",
            log_extra={"status": status},
        )
    if router_kind is None:
        # Роутер ещё впереди. Пустое сообщение — «вопроса нет».
        if not asked and ready:
            return _deliver(kind, name, view, status)
        if not asked and running:
            return _still(kind, op, view, stop=True)
        if asked and not router_on and ready:
            # Вид pending не распознаётся: вопрос идёт как вопрос, операцию не отдаём.
            return PendingDecision(
                line=_ready_line(kind, name),
                log_verb="checked",
                log_extra={"reason": "router_off", "status": status},
            )
        if asked and not router_on and running:
            return _still(
                kind, op, view, stop=False, extra={"reason": "router_off", "status": status}
            )
        return PendingDecision(log_verb="checked", log_extra={"status": status or "-"})
    if router_kind == PENDING_KIND:
        if wants_cancel(asked):
            if kind == "book_build":
                return PendingDecision(
                    stop=True,
                    line="Сборку книги отменить нельзя.",
                    log_verb="checked",
                    log_extra={"cancel": "unsupported", "status": status or "-"},
                )
            return PendingDecision(
                cancel="ask", log_verb="checked", log_extra={"status": status or "-"}
            )
        if ready:
            return _deliver(kind, name, view, status)
        if running:
            return _still(kind, op, view, stop=True)
        if status:
            return _still(kind, op, view, stop=True)
    if ready:
        return PendingDecision(
            line=_ready_line(kind, name),
            log_verb="checked",
            log_extra={"status": status},
        )
    if running:
        return _still(kind, op, view, stop=False, extra={"status": status})
    return PendingDecision(log_verb="checked", log_extra={"status": status or "-"})


def _ready(kind: str, status: str) -> bool:
    if kind == "book_build":
        return status in BOOK_READY
    return status == "succeeded"


def _ready_line(kind: str, name: str) -> str:
    if kind == "analysis":
        return "Расчёт готов. Можно запросить его результат."
    return f"Книга {name} готова, спросите о ней."


def _failed_line(kind: str, view: dict[str, Any]) -> str:
    body = view.get("body") if isinstance(view.get("body"), dict) else {}
    message = str(body.get("message") or "").strip()
    base = "Разбор не удался." if kind == "book_build" else "Расчёт не удался."
    return f"{base} {message}".strip() if message else base


def _deliver(kind: str, name: str, view: dict[str, Any], status: str) -> PendingDecision:
    if kind in {"analysis", "fas_load"}:
        return PendingDecision(stop=True, deliver_analysis=True)
    warnings: list[dict[str, Any]] = []
    if kind == "book_build":
        line = f"Книга {name} готова."
        body = view.get("body") if isinstance(view.get("body"), dict) else None
        warning = parser_warning(status, body)
        if warning is not None:
            warnings.append(warning)
            line = f"{line} Предупреждение парсера: {warning.get('message') or warning['code']}."
    else:
        line = "Операция завершилась."
    return PendingDecision(
        stop=True,
        line=line,
        clear=True,
        warnings=warnings,
        log_verb="closed",
        log_extra={"status": status},
    )


def _still(
    kind: str,
    op: dict[str, Any],
    view: dict[str, Any],
    *,
    stop: bool,
    extra: dict[str, object] | None = None,
) -> PendingDecision:
    stage = str(view.get("stage") or view.get("status") or "")
    line = still_working_text(stage, float(op.get("started_at") or time.time()), kind=kind)
    logged = {"status": view.get("status") or "-"}
    if kind == "book_build" and stage and stage_phrase(stage) is None:
        logged["stage"] = stage
    if extra:
        logged.update(extra)
    return PendingDecision(stop=stop, line=line, log_verb="checked", log_extra=logged)


async def load_pending_view(
    op: dict[str, Any],
    *,
    parser: Any,
    fas: Any,
    user: str,
    ttl_sec: float,
    now: float | None = None,
) -> dict[str, Any]:
    """Один GET без ожидания. Истёкший срок сервис не спрашивает."""
    if expired(op, ttl_sec, now):
        return {"status": "expired"}
    from finance_context_agent.clients.fas import FasError
    from finance_context_agent.clients.parser import ParserError

    kind = str(op.get("kind") or "")
    try:
        async with asyncio.timeout(_STATUS_READ_SEC):
            if kind == "book_build":
                body = await parser.get_job(str(op.get("job_id") or ""))
            elif fas is None or not op.get("op_id"):
                return {"status": "unknown"}
            else:
                body = await fas.get_operation(user, str(op["op_id"]))
        if not isinstance(body, dict):
            return {"status": "unknown"}
        status = str(body.get("status") or "")
        return {"status": status, "stage": str(body.get("stage") or status), "body": body}
    except (FasError, ParserError, httpx.HTTPError, TimeoutError) as exc:
        status = getattr(exc, "status", None)
        if status == 404:
            age = (now if now is not None else time.time()) - float(op.get("started_at") or 0)
            if kind == "book_build" and age < _UNSEEN_BUILD_SEC:
                logger.info("pending status assumed=queued kind=%s reason=not_seen_yet", kind)
                return {"status": "queued", "stage": "queued"}
            return {"status": "not_found"}
        logger.warning("pending status unavailable kind=%s error=%s", kind, type(exc).__name__)
        return {"status": "unavailable"}


def fas_waiting_subject(op: dict[str, Any], view: dict[str, Any]) -> str | None:
    if op.get("kind") in {"analysis", "fas_load"} and view.get("status") in _RUNNING:
        return str(op.get("metric") or op["kind"])
    return None


def same_running_analysis(
    op: dict[str, Any], view: dict[str, Any], question: str, job_id: str,
) -> bool:
    """Тот же вопрос, пока анализ ещё идёт: новый POST не нужен."""
    return (
        op.get("kind") in {"analysis", "fas_load"}
        and bool(op.get("idempotency_key"))
        and op.get("job_id") == job_id
        and str(op.get("for_question") or "").strip() == question.strip()
        and str(view.get("status") or "") in _RUNNING
    )


async def follow_sse(open_stream: Any, deadline: float, last_id: str = "") -> Any:
    """Читает SSE до ``deadline`` и после обрыва повторяет с последним id.

    ``open_stream(last_id)`` — асинхронный итератор строк. Три обрыва подряд без
    новой строки заканчивают чтение: иначе оборванный сокет крутился бы до срока.
    """
    failures = 0
    while time.monotonic() < deadline:
        cursor = last_id
        event = ""
        seen_data = False
        try:
            async with aclosing(open_stream(last_id)) as agen:
                while True:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        return
                    try:
                        line = await asyncio.wait_for(anext(agen), remaining)
                    except StopAsyncIteration:
                        if not seen_data and not last_id:
                            return  # Ручка не отдала событий, дальше обычный опрос.
                        break
                    text = str(line)
                    if text.startswith("id:"):
                        cursor = text.split(":", 1)[1].strip()
                    elif text.startswith("event:"):
                        event = text.split(":", 1)[1].strip()
                    elif text.startswith("data:"):
                        seen_data = True
                        if cursor != last_id:
                            last_id, failures = cursor, 0
                        yield last_id, text.split(":", 1)[1].strip()
                        if event == "done":
                            return
                        event = ""
        except TimeoutError:
            return
        except (httpx.TransportError, ConnectionError):
            logger.info("pending event stream disconnected")
        failures += 1
        if failures >= 3:
            return
        logger.info("pending event stream reconnect attempt=%d", failures)
        await asyncio.sleep(0)


def is_event_stream(content_type: str) -> bool:
    return "text/event-stream" in content_type.lower()
