"""Клиент сервиса анализа (finance-analysis-service): метрики, вопросы, решения.

Сервис отвечает problem+json. Книгу, которую он ещё не загрузил, он грузит сам и пока
отвечает 504 ``deadline_exceeded`` с ``retryable``. Клиент ждёт и повторяет запрос
в пределах общего срока вызова; срок вышел — ``FasPending``.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import time
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import aclosing
from contextvars import ContextVar
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Protocol
from urllib.parse import quote

import httpx

from finance_context_agent.clients.gateway import GatewayAuth
from finance_context_agent.request_id import HEADER as REQUEST_ID_HEADER
from finance_context_agent.request_id import current_request_id
from finance_context_agent.settings import field_default

logger = logging.getLogger(__name__)

CLIENT_ID = "finance-context-agent"
_MIN_RETRY_SEC = 0.5
_MAX_RETRY_SEC = 5.0
_OPERATION_WAIT_MS = 5000
_DONE = ("succeeded", "failed", "cancelled")
# Запас срока на чтение журнала решений: отправка и ожидание загрузки останавливаются раньше.
_JOURNAL_RESERVE_SEC = 5.0
_JOURNAL_PAGE_SIZE = 1000
# Общий срок на каталог метрик: один запрос или все карточки запасного пути вместе.
_CATALOG_WAIT_SEC = 15.0
# Карточек метрик в полёте разом в запасном пути каталога.
_CARDS_IN_FLIGHT = 8


class SendGuard(Protocol):
    """Кто ставит срок на ход: знает, когда ``POST`` нельзя отменять."""

    def sending(self) -> None: ...  # запрос уходит: отменить его сейчас - потерять ответ
    def accepted(self) -> None: ...  # мог быть принят: не отменять и дальше
    def refused(self) -> None: ...  # доказанно ничего не записано: срок снова действует
    def finished(self) -> None: ...  # расчёт дошёл до конца и результат у нас
    def unfinished(self) -> None: ...  # вызов кончился без результата: принятое терять нельзя


@dataclass
class Patience:
    """Сколько старый путь ждёт сервис, когда за ним отвечает аналитик."""

    busy: float  # секунд пережидать 429 на запуске расчёта, считая с первого отказа узла
    op: float  # секунд ждать принятую операцию; саму запись это не отменяет
    since: float | None = None


SEND_GUARD: ContextVar[SendGuard | None] = ContextVar("fas_send_guard", default=None)
PATIENCE: ContextVar[Patience | None] = ContextVar("fas_patience", default=None)
# Столько помним, что операция пользователя не дошла до конца: её очередь в сервисе стоит.
_STUCK_SECONDS = 300.0
# Помеченную очередь всё равно проверяем одним коротким опросом: иначе успех увидеть нечем.
_STUCK_PROBE_SEC = 1.0
# Одна страница замечаний, максимальная у сервиса: ход «почему» читает только её.
FINDINGS_PAGE_SIZE = 1000


class FasError(Exception):
    """Ошибка сервиса анализа. ``unavailable``: 5xx или сеть, а не отказ по запросу.

    ``maybe_sent``: хотя бы одна попытка запроса могла дойти до сервиса (таймаут, обрыв,
    503/504, ``request_in_progress``). Пока он стоит, «не ушло» и «занят» не доказаны.
    """

    maybe_sent: bool = False

    def __init__(self, status: int, code: str, *, unavailable: bool = False) -> None:
        self.status = status
        self.code = code
        self.unavailable = unavailable
        super().__init__(f"{status} {code}")


class FasPending(FasError):
    """Срок вызова вышел, а сервис ещё грузит книгу или считает."""


class FasOperationHeld(FasPending):
    """Операция принята (202), но за ``OP_WAIT_SEC`` не дошла до конца.

    ``op_id`` нужен, чтобы ход записал ``pending_op``. Пока ``op_wait`` у клиента не задан,
    этот класс не поднимается: срок по-прежнему кончается ``FasPending``.
    """

    def __init__(
        self, operation_id: str, started_at: float, status: str = "running", *,
        book_load: bool = False, request_key: str = "",
    ) -> None:
        super().__init__(504, "operation_running")
        self.operation_id = operation_id
        self.started_at = started_at
        self.op_status = status
        self.book_load = book_load
        self.request_key = request_key


class _UnpublishedRecordedDecision(FasError):
    """Типизированный ответ POST ``decision_apply_failed``: запись есть, публикация не удалась.

    ``seq`` — ``recorded_state_seq`` новой записи (``None``, если все решения были дублями);
    ``results`` — строки дублей с исходным ``question_id``, как отдаёт сервис.
    """

    def __init__(
        self, *, seq: int | None, publication_status: Any, results: Any
    ) -> None:
        super().__init__(503, "decision_apply_failed", unavailable=True)
        self.seq = seq
        self.publication_status = publication_status
        self.results = results


@dataclass(frozen=True)
class DecisionOutcome:
    """Чем кончилась отправка решения (architecture.md §7, §9).

    ``status``: ``accepted``, ``rejected``, ``not_loaded``, ``busy``, ``not_written``
    ``recorded_pending``, ``apply_failed`` или ``unknown``.
    ``code``: причина (``errors[].code``, код problem+json, ``unexpected_needs_confirm``…).
    ``results``: ``results[]`` сервиса, если был ответ 200.
    """

    status: str
    code: str | None = None
    results: tuple[dict[str, Any], ...] = ()
    # Загрузка не дождалась OP_WAIT: ход помнит операцию, не выдумывая полей pending_op.
    operation_id: str = ""
    started_at: float = 0.0
    # Пакет записан частично: по каждому решению ``recorded`` (журнал подтвердил) или ``unknown``.
    states: tuple[str, ...] = ()


def _first_error_code(item: dict[str, Any]) -> str:
    errors = item.get("errors")
    if isinstance(errors, list):
        for error in errors:
            if isinstance(error, dict) and isinstance(error.get("code"), str) and error["code"]:
                return error["code"]
    return "rejected"


def _active_definition(entry: Any, *, strict: bool) -> tuple[str, str]:
    """``(определение, причина отбраковки)``: причина ``inactive`` / ``no_definition`` или пусто.

    ``strict``: статус обязан быть ``active`` (каталог). Карточка без поля статуса проходит.
    """
    if not isinstance(entry, dict):
        return "", "no_definition"
    status = entry.get("status")
    if status != "active" and (strict or status is not None):
        return "", "inactive"
    definition = str(entry.get("definition") or "").strip()
    return (definition, "") if definition else ("", "no_definition")


def _catalog_definitions(body: Any) -> tuple[dict[str, str], dict[str, int]]:
    """Активные метрики ``{id: определение}`` из ``GET /v1/metrics`` и счётчики отброшенных."""
    indicators = body.get("indicators") if isinstance(body, dict) else None
    if not isinstance(indicators, dict):
        raise FasError(502, "bad_catalog")
    found: dict[str, str] = {}
    dropped = {"inactive": 0, "no_definition": 0}
    for metric_id, entry in indicators.items():
        definition, reason = _active_definition(entry, strict=True)
        if reason:
            dropped[reason] += 1
        elif isinstance(metric_id, str):
            found[metric_id] = definition
    return found, dropped


def _is_decision(event: Any, decision: dict[str, Any]) -> bool:
    """Запись журнала — это то же решение: вид, цель, значение и (если есть) вопрос."""
    if not isinstance(event, dict):
        return False
    if (
        event.get("type") != decision.get("kind")
        or event.get("target") != decision.get("target")
        or event.get("value") != decision.get("value")
    ):
        return False
    question_id = decision.get("question_id")
    return question_id is None or event.get("question_id") == question_id


class FasConnectFailed(FasError):
    """Соединения не вышло: запрос с ключом до сервиса не дошёл, решение не записано."""

    def __init__(self, maybe_sent: bool = False) -> None:
        super().__init__(503, "connect_failed", unavailable=True)
        self.maybe_sent = maybe_sent


class FasTransportError(FasError):
    """Обрыв после отправки (чтение, запись, протокол): запрос мог дойти до сервиса."""

    def __init__(self) -> None:
        super().__init__(503, "transport_error", unavailable=True)


def _problem_code(response: httpx.Response) -> tuple[str, bool, float | None]:
    """``code``, ``retryable`` и ``retry_after`` из тела ошибки (или заголовка Retry-After)."""
    try:
        body = response.json()
    except ValueError:
        body = None
    header = response.headers.get("retry-after", "")
    fallback = float(header) if header.replace(".", "", 1).isdigit() else None
    if not isinstance(body, dict):
        return f"http_{response.status_code}", False, fallback
    code = body.get("code")
    retry_after = body.get("retry_after")
    return (
        code if isinstance(code, str) and code else f"http_{response.status_code}",
        body.get("retryable") is True,
        float(retry_after)
        if isinstance(retry_after, int | float) and not isinstance(retry_after, bool)
        else fallback,
    )


def _record_seq(source: Any) -> int | None:
    """Положительное целое ``recorded_state_seq`` из ``payload`` или самого объекта."""
    if not isinstance(source, dict):
        return None
    payload = source.get("payload")
    for holder in (source, payload):
        seq = holder.get("recorded_state_seq") if isinstance(holder, dict) else None
        if type(seq) is int and seq > 0:
            return seq
    return None


def _duplicate_rows(decisions: list[dict[str, Any]], results: Any) -> dict[int, int]:
    """Строки дублей FAS #170 (``results`` без нового seq): индекс решения -> ``record_seq``.

    Берём только структурно верные строки: целый индекс в пакете без повтора, ``duplicate``
    строго ``True``, положительный ``record_seq``. ``question_id`` в строке — ИСХОДНОЙ записи
    (сервис отдаёт его, а не наш), поэтому равенства не требуем: совпадение решения
    проверяет журнал по ``record_seq`` (``_same_decision``).
    """
    if not isinstance(results, list):
        return {}
    rows: dict[int, int] = {}
    repeated: set[int] = set()
    for item in results:
        if not isinstance(item, dict):
            continue
        index = item.get("index")
        seq = item.get("record_seq")
        if (
            type(index) is not int
            or not 0 <= index < len(decisions)
            or item.get("duplicate") is not True
            or type(seq) is not int
            or seq <= 0
        ):
            continue
        if index in rows:
            repeated.add(index)
        rows[index] = seq
    return {index: seq for index, seq in rows.items() if index not in repeated}


def _same_decision(event: Any, decision: dict[str, Any]) -> bool:
    """Старая запись журнала — то же решение по смыслу, как его находит сервис (FAS #170).

    ``request_id`` сервиса — ``user:index:target:type:value`` (``application/service.py:1875``),
    а ``journal.py:108–111`` ищет дубль по ``(target, type, value)``. ``question_id`` и
    ``evidence`` в ключ не входят, поэтому здесь их не сравниваем (``_evidence_differs``).
    """
    if not isinstance(event, dict):
        return False
    return (
        event.get("type") == decision.get("kind")
        and event.get("target") == decision.get("target")
        and event.get("value") == decision.get("value")
    )


def _evidence_differs(event: Any, decision: dict[str, Any]) -> bool:
    """Наше evidence отличается от записанного: сервис вернёт старую запись, новое не сохранит."""
    evidence = decision.get("evidence")
    return (
        evidence is not None and isinstance(event, dict) and event.get("evidence") != evidence
    )


# Коды терминальной ошибки операции решения, которые сервис выдаёт строго ДО записи в журнал
# (FAS #170 92a29a0, application/service.py): ``not_found`` — книга не загружена
# (``_write_decisions``, :1661), ``precondition_failed`` — If-Match не совпал (:1665),
# ``invalid_argument`` — ``decisions`` не список (``_apply_decisions``, :1760). Остальное,
# включая ``dependency_unavailable`` (его ставит и reaper без heartbeat при живой задаче
# записи, adapters/queue/tasks.py:549-554), ``interrupted`` и неизвестные коды, «не записано»
# не доказывает.
_BEFORE_WRITE_CODES = frozenset({"not_found", "precondition_failed", "invalid_argument"})


def _state_in(items: list[Any], decision: dict[str, Any], after_seq: int) -> str:
    older = False
    for item in items:
        seq = item.get("seq") if isinstance(item, dict) else None
        if not isinstance(seq, int) or not _is_decision(item, decision):
            continue
        if seq > after_seq:
            return "new"
        older = True
    return "older" if older else "none"


def _error_code(operation: dict[str, Any]) -> str | None:
    error = operation.get("error")
    code = error.get("code") if isinstance(error, dict) else None
    return code if isinstance(code, str) and code else None


def _recorded_decision_problem(response: httpx.Response) -> _UnpublishedRecordedDecision | None:
    media_type = response.headers.get("content-type", "").partition(";")[0].strip().lower()
    if media_type != "application/problem+json":
        return None
    try:
        body = response.json()
    except ValueError:
        return None
    if (
        not isinstance(body, dict)
        or body.get("type") != "urn:fas:problem:decision_apply_failed"
        or body.get("status") != 503
        or body.get("retryable") is not False
    ):
        return None
    seq = _record_seq(body)
    results = body.get("results")
    if seq is None and not isinstance(results, list):
        return None
    return _UnpublishedRecordedDecision(
        seq=seq, publication_status=body.get("publication_status"), results=results
    )


def _publication_outcome(publication_status: Any) -> str:
    """Исход подтверждённой записи, одна функция на прямой 503 и операцию (§7).

    ``failed`` — пересчёт упал, ``apply_failed``. ``unconfirmed`` и отсутствие поля —
    публикация неизвестна, ``recorded_pending``. Сервис всегда кладёт поле в
    ``decision_apply_failed`` (``_confirm_decisions_publication``, FAS #170).
    """
    return "apply_failed" if publication_status == "failed" else "recorded_pending"


class _Marks:
    """Признаки операции ``POST /decisions``: из 202, каждого опроса и каждого события потока.

    Одна функция на все три источника, а увиденный признак не пропадает (architecture.md §7).
    """

    def __init__(self, job_id: str, decisions: list[dict[str, Any]]) -> None:
        self.job_id = job_id
        self.decisions = decisions
        self.decision = False
        self.load = False
        self.recorded = False
        self.dup_rows: dict[int, int] = {}
        self.dup_publication: Any = None
        self.operation_id = "-"
        self._conflict_logged = False

    def feed(self, operation: Any) -> None:
        if not isinstance(operation, dict):
            return
        error = operation.get("error")
        result = operation.get("result")
        if isinstance(operation.get("id"), str) and operation["id"]:
            self.operation_id = operation["id"]
        seq = _record_seq(operation) or _record_seq(error)
        named = (
            operation.get("kind") == "book.decisions"
            or seq is not None
            or (isinstance(result, dict) and "results" in result)
            or (isinstance(error, dict) and "results" in error)
        )
        if named and not self.decision:
            self.decision = True
            logger.info("fas operation kind from poll job_id=%s kind=decision", self.job_id)
        if operation.get("kind") == "book.load":
            self.load = True
        if self.load and self.decision and not self._conflict_logged:
            # Исход как у решения: второй POST задвоил бы принятую операцию.
            self._conflict_logged = True
            logger.warning(
                "fas operation kind conflict job_id=%s operation_id=%s",
                self.job_id,
                self.operation_id,
            )
        # Последний seq пакета не подтверждает, что записаны все его решения.
        self.recorded = self.recorded or (len(self.decisions) == 1 and seq is not None)
        # И ``result``, и ``error``: ранний опрос мог принести дубль, а последний — нет.
        self._remember_duplicates(result)
        self._remember_duplicates(error)

    def _remember_duplicates(self, source: Any) -> None:
        """Строки дублей и публикация. Пустое поле не стирает уже увиденный ``failed``."""
        if not isinstance(source, dict):
            return
        rows = _duplicate_rows(self.decisions, source.get("results"))
        if rows:
            self.dup_rows.update(rows)
        if "publication_status" not in source:
            return
        incoming = source.get("publication_status")
        empty = not isinstance(incoming, str) or not incoming.strip()
        if self.dup_publication == "failed" and empty:
            return
        self.dup_publication = incoming


class FasClient:
    def __init__(
        self,
        base_url: str,
        client: httpx.AsyncClient | None = None,
        *,
        timeout: float | None = None,
        api_key: str = "",
        wait: float | None = None,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
        op_wait: float | None = None,
    ) -> None:
        self._base = base_url.rstrip("/")
        self._gateway = GatewayAuth(api_key)
        seconds = field_default("fas_timeout_sec") if timeout is None else timeout
        self._client = client or httpx.AsyncClient(timeout=httpx.Timeout(float(seconds)))
        self._owns_client = client is None
        self._wait = float(field_default("fas_wait_sec") if wait is None else wait)
        # None: ждать операцию до дедлайна POST, как раньше. Число: часы OP_WAIT с момента 202.
        self._op_wait = None if op_wait is None else float(op_wait)
        self._sleep = sleep
        self._stuck: dict[str, float] = {}  # пользователь -> до какого времени не ждём
        self._metric_ids: list[str] | None = None
        self._catalog: dict[str, str] | None = None
        self._metrics: dict[str, dict[str, Any]] = {}
        self._rule_titles: dict[str, str] | None = None

    async def aclose(self) -> None:
        if self._owns_client:
            await self._client.aclose()

    @property
    def cached_metric_count(self) -> int | None:
        """Размер каталога, только когда capabilities и определения уже закэшированы."""
        if self._metric_ids is None or self._catalog is None:
            return None
        return sum(metric in self._catalog for metric in self._metric_ids)

    async def metric_ids(self, user: str) -> list[str]:
        """Id метрик из ``/v1/capabilities``. Каталог не меняется за жизнь процесса."""
        if self._metric_ids is None:
            body = await self._call("GET", "/v1/capabilities", user)
            items = body.get("metrics") if isinstance(body, dict) else None
            if not isinstance(items, list):
                raise FasError(502, "bad_capabilities")
            self._metric_ids = [item for item in items if isinstance(item, str) and item]
        return list(self._metric_ids)

    async def metric_registry(self, user: str) -> tuple[list[str], dict[str, str]]:
        """Capabilities and definitions together cost at most one FAS_WAIT_SEC."""
        try:
            async with asyncio.timeout(self._wait):
                ids = await self.metric_ids(user)
                catalog = await self.metric_catalog(user)
                return ids, catalog
        except TimeoutError:
            logger.warning("fas metric registry timeout")
            raise FasPending(504, "timeout") from None

    async def metric_catalog(self, user: str) -> dict[str, str]:
        """Определения активных метрик (id → текст) одним ``GET /v1/metrics``.

        Каталог не меняется за жизнь процесса. Ответила ошибка (в том числе 503 на старых
        сборках сервиса) — запасной путь: карточки по одной, но параллельно и под одним
        общим сроком ``min(FAS_WAIT_SEC, 15 с)`` на всё. Недошедшая карточка пропускается;
        неполный каталог не запоминаем, чтобы пропущенные получили новую попытку. Пустой из-за
        недошедших запросов — ``FasError(503, "catalog_unavailable")``; пустой по существу
        (все метрики неактивны или без определения) — ``{}``.
        """
        if self._catalog is not None:
            return dict(self._catalog)
        started = time.monotonic()
        # Один срок на всё: запрос каталога, capabilities и карточки запасного пути.
        deadline = started + min(self._wait, _CATALOG_WAIT_SEC)
        complete = True
        missing = total = 0
        try:
            # Основной запрос: одна попытка и не больше трети срока. Старые сборки сервиса
            # отвечают 503 на каждый запрос, повторы съели бы время карточек запасного пути.
            body = await asyncio.wait_for(
                self._call("GET", "/v1/metrics", user, retry=False),
                (deadline - started) / 3,
            )
            catalog, dropped = _catalog_definitions(body)
            source = "catalog"
        except (FasError, TimeoutError) as exc:
            code = exc.code if isinstance(exc, FasError) else "timeout"
            logger.warning("fas metric catalog fallback code=%s", code or "-")
            catalog, dropped, missing, total = await self._catalog_from_cards(user, deadline)
            complete = missing == 0
            source = "cards"
        if not complete:
            logger.warning("fas metric catalog partial missing=%d total=%d", missing, total)
        if not catalog and missing:
            # Пусто, потому что запросы не дошли: это сбой сервиса, а не «показателей нет».
            logger.warning("fas metric catalog failed missing=%d total=%d", missing, total)
            raise FasError(503, "catalog_unavailable", unavailable=True)
        if not catalog:
            # Пустой каталог не запоминаем: сервис мог отдать его по сбою, а не по существу.
            logger.warning(
                "fas metric catalog empty source=%s dropped_inactive=%d dropped_no_definition=%d",
                source,
                dropped["inactive"],
                dropped["no_definition"],
            )
        elif complete:
            self._catalog = dict(catalog)
        logger.info(
            "fas metric catalog metrics=%d source=%s complete=%s "
            "dropped_inactive=%d dropped_no_definition=%d ms=%d",
            len(catalog),
            source,
            str(complete).lower(),
            dropped["inactive"],
            dropped["no_definition"],
            int((time.monotonic() - started) * 1000),
        )
        return dict(catalog)

    async def _catalog_from_cards(
        self, user: str, deadline: float
    ) -> tuple[dict[str, str], dict[str, int], int, int]:
        """Определения из карточек: параллельно, не больше ``_CARDS_IN_FLIGHT`` разом.

        Возвращает определения, счётчики отброшенных, число не дошедших карточек и общее число.
        """
        try:
            ids = await asyncio.wait_for(self.metric_ids(user), max(deadline - time.monotonic(), 0))
        except TimeoutError:
            logger.warning("fas metric catalog capabilities timeout")
            raise FasPending(504, "timeout") from None
        gate = asyncio.Semaphore(_CARDS_IN_FLIGHT)

        async def card(metric_id: str) -> dict[str, Any]:
            async with gate:
                return await self.metric(user, metric_id)

        # Срок общий: очередь у семафора тоже в него входит.
        left = max(deadline - time.monotonic(), 0)
        results = await asyncio.gather(
            *(asyncio.wait_for(card(metric_id), left) for metric_id in ids),
            return_exceptions=True,
        )
        catalog: dict[str, str] = {}
        dropped = {"inactive": 0, "no_definition": 0}
        missing = 0
        for metric_id, result in zip(ids, results, strict=True):
            if isinstance(result, FasError | TimeoutError):
                missing += 1
                timed_out = not isinstance(result, FasError)
                status = 504 if timed_out else result.status
                code = "timeout" if timed_out else result.code
                logger.warning(
                    "fas metric card skipped metric=%s status=%s code=%s",
                    metric_id,
                    status,
                    code or "-",
                )
            elif isinstance(result, BaseException):
                raise result
            else:
                definition, reason = _active_definition(result, strict=False)
                if reason:
                    dropped[reason] += 1
                    logger.warning(
                        "fas metric card skipped metric=%s reason=%s", metric_id, reason
                    )
                else:
                    catalog[metric_id] = definition
        return catalog, dropped, missing, len(ids)

    async def metric(self, user: str, metric_id: str) -> dict[str, Any]:
        """Описание одной метрики: ``definition``, ``inputs``, ``input_concepts``…"""
        if metric_id not in self._metrics:
            body = await self._call("GET", f"/v1/metrics/{quote(metric_id, safe='')}", user)
            if not isinstance(body, dict):
                raise FasError(502, "bad_metric")
            self._metrics[metric_id] = body
        return self._metrics[metric_id]

    @staticmethod
    def ratios_after_load_key(request_key: str, operation_id: str) -> str:
        return hashlib.sha256(f"{request_key}:after-load:{operation_id}".encode()).hexdigest()

    async def ratios(
        self, user: str, job_id: str, metrics: list[str], *, key: str
    ) -> dict[str, Any]:
        guard = SEND_GUARD.get()
        try:
            found = await self._ratios(user, job_id, metrics, key=key)
        except BaseException:
            if guard is not None:
                guard.unfinished()
            raise
        if guard is not None:
            guard.finished()
        return found

    async def _ratios(
        self, user: str, job_id: str, metrics: list[str], *, key: str
    ) -> dict[str, Any]:
        """Анализ ``ratios`` по книге. 202 с операцией ждём до результата.

        ``key`` — ключ идемпотентности действия: его задаёт вызывающий, один на действие
        человека, чтобы повтор после 504 не запускал второй расчёт.
        """
        deadline = time.monotonic() + self._wait
        path = f"/v1/books/{quote(job_id, safe='')}/analyses"
        payload = {"type": "ratios", "metrics": metrics}
        request_key = key
        completed_load: FasOperationHeld | None = None
        for attempt in range(2):
            try:
                response = await self._send(
                    "POST", path, user, deadline, json_body=payload, key=request_key,
                )
            except FasError as exc:
                if completed_load is None or not (isinstance(exc, FasPending) or exc.unavailable):
                    raise
                logger.warning(
                    "fas ratios start pending after book load operation=%s status=%s code=%s",
                    completed_load.operation_id, exc.status, exc.code or "-",
                )
                raise completed_load from exc
            body = self._json(response)
            if response.status_code != 202:
                return body
            operation_id = self._operation_id(response)
            if not isinstance(body, dict) or body.get("kind") != "book.load":
                analysis_id = await self._operation(user, operation_id, deadline)
                try:
                    return await self.get_analysis(user, job_id, analysis_id, deadline=deadline)
                except FasError as exc:
                    if self._op_wait is None or not (
                        isinstance(exc, FasPending) or exc.unavailable
                    ):
                        raise
                    logger.info(
                        "fas ready result held id=%s reason=result_unavailable", operation_id,
                    )
                    raise FasOperationHeld(operation_id, time.time(), "succeeded") from exc
            logger.info("fas ratios waiting for book load operation=%s", operation_id)
            if attempt:
                logger.warning("fas ratios book load still pending operation=%s", operation_id)
                raise FasOperationHeld(
                    operation_id, time.time(), book_load=True, request_key=request_key,
                )
            try:
                await self._wait_operation(user, operation_id, deadline)
            except FasOperationHeld as exc:
                exc.book_load = True
                exc.request_key = request_key
                raise
            completed_load = FasOperationHeld(
                operation_id, time.time(), "succeeded", book_load=True, request_key=request_key,
            )
            request_key = self.ratios_after_load_key(request_key, operation_id)
        raise AssertionError("unreachable")

    async def get_analysis(
        self, user: str, job_id: str, analysis_id: str, *, deadline: float | None = None,
    ) -> dict[str, Any]:
        until = deadline if deadline is not None else time.monotonic() + self._wait
        path = f"/v1/books/{quote(job_id, safe='')}/analyses/{quote(analysis_id, safe='')}"
        try:
            async with asyncio.timeout(max(until - time.monotonic(), 0)):
                body = await self._json_call("GET", path, user, until)
        except TimeoutError as exc:
            logger.warning("fas analysis read timeout")
            raise FasPending(504, "timeout") from exc
        if not isinstance(body, dict):
            raise FasError(502, "bad_analysis")
        return body

    async def get_operation(self, user: str, operation_id: str) -> dict[str, Any]:
        """Один GET статуса без ожидания ``wait_ms``: ход не держит блокировку."""
        body = await self._call(
            "GET", f"/v1/operations/{quote(operation_id, safe='')}", user, retry=False,
        )
        if not isinstance(body, dict):
            raise FasError(502, "bad_operation")
        return body

    async def cancel_operation(self, user: str, operation_id: str) -> dict[str, Any]:
        """``POST /v1/operations/{op_id}:cancel``. Ключ идемпотентности не выдумываем."""
        deadline = time.monotonic() + self._wait
        response = await self._send(
            "POST",
            f"/v1/operations/{quote(operation_id, safe='')}:cancel",
            user,
            deadline,
            json_body={},
        )
        body = self._json(response)
        return body if isinstance(body, dict) else {}

    async def questions(self, user: str, job_id: str) -> list[dict[str, Any]]:
        body = await self._call("GET", f"/v1/books/{quote(job_id, safe='')}/questions", user)
        items = body.get("questions") if isinstance(body, dict) else None
        if not isinstance(items, list):
            raise FasError(502, "bad_questions")
        return [item for item in items if isinstance(item, dict)]

    async def metric_trace(
        self, user: str, job_id: str, metric: str, *, variant: str | None = None
    ) -> dict[str, Any]:
        """След показателя по книге: шаги по входам (``concept``, ``cell_ids``, ``binding_key``)."""
        path = f"/v1/books/{quote(job_id, safe='')}/metrics/{quote(metric, safe='')}/trace"
        body = await self._call(
            "GET",
            path,
            user,
            params={"variant": variant} if variant else None,
            pending_on_202=True,
        )
        if not isinstance(body, dict) or not isinstance(body.get("steps"), list):
            raise FasError(502, "bad_trace")
        return body

    async def findings(self, user: str, job_id: str) -> dict[str, Any]:
        """Первая страница замечаний сервиса по книге (до 1000). 404 ``no_audit`` — аудита нет."""
        body = await self._call(
            "GET",
            f"/v1/books/{quote(job_id, safe='')}/findings",
            user,
            params={"page_size": str(FINDINGS_PAGE_SIZE)},
            pending_on_202=True,
        )
        if not isinstance(body, dict) or not isinstance(body.get("items"), list):
            raise FasError(502, "bad_findings")
        return body

    async def rule_titles(self, user: str) -> dict[str, str]:
        """Названия правил (код → ``title``) из ``/v1/capabilities``; кэш на процесс."""
        if self._rule_titles is None:
            body = await self._call("GET", "/v1/capabilities", user)
            rules = body.get("rules") if isinstance(body, dict) else None
            if not isinstance(rules, list):
                raise FasError(502, "bad_capabilities")
            titles = {
                rule["code"]: rule["title"]
                for rule in rules
                if isinstance(rule, dict)
                and isinstance(rule.get("code"), str)
                and isinstance(rule.get("title"), str)
                and rule["code"]
                and rule["title"]
            }
            if not titles:
                # Пустой словарь не запоминаем: сервис мог отдать его по сбою, а не по существу.
                logger.warning("fas rule_titles empty rules=%d", len(rules))
                return {}
            self._rule_titles = titles
        return dict(self._rule_titles)

    async def submit_decisions(
        self,
        user: str,
        job_id: str,
        decisions: list[dict[str, Any]],
        *,
        key: str,
        retain_snapshot: Callable[[int | None], Awaitable[None]] | None = None,
    ) -> DecisionOutcome:
        """Решения по книге: исход отправки, а не тело ответа. Решения общие на всю книгу.

        Один срок ``FAS_WAIT_SEC`` на всё: снимок журнала, отправку, ожидание загрузки книги
        и чтение журнала. Повторы идут с тем же ключом. Прочие ошибки (400, 404, 409
        ``binding_conflict``…) пробрасываются как ``FasError``.
        """
        deadline = time.monotonic() + self._wait
        reserve = min(_JOURNAL_RESERVE_SEC, self._wait / 4)
        snapshot = await self._journal_snapshot(user, job_id, deadline)
        if retain_snapshot is not None:
            await retain_snapshot(snapshot)
        return await self._decide(
            user, job_id, decisions, key, deadline, reserve, snapshot, after_load=False
        )

    async def review_expired_decision(
        self, user: str, job_id: str, decision: dict[str, Any], *,
        started_at: float, after_seq: int | None,
    ) -> bool:
        """Сверка истёкшего ключа только чтением; старая или чужая запись не доказательство."""
        items = await self._journal_items(user, job_id, time.monotonic() + self._wait)
        for event in items:
            if not _is_decision(event, decision):
                continue
            actor = event.get("actor")
            if not isinstance(actor, dict):
                continue
            if (actor.get("user_id"), actor.get("client_id")) != (user, CLIENT_ID):
                continue
            if decision.get("question_id") and event.get("question_id") != decision["question_id"]:
                continue
            if after_seq is not None:
                seq = event.get("seq")
                if type(seq) is not int:
                    raise FasError(502, "bad_journal")
                if seq > after_seq:
                    return True
                continue
            # У старого резерва нет seq: журнал FAS хранит UTC с точностью до секунды.
            raw = event.get("at_utc")
            try:
                at = datetime.fromisoformat(raw) if isinstance(raw, str) else None
            except ValueError as exc:
                raise FasError(502, "bad_journal") from exc
            if at is None or at.utcoffset() is None:
                raise FasError(502, "bad_journal")
            if at.timestamp() >= int(started_at):
                return True
        return False

    async def decision_recorded(
        self,
        user: str,
        job_id: str,
        decision: dict[str, Any],
        *,
        after_seq: int = 0,
        deadline: float | None = None,
    ) -> bool:
        """Есть ли в журнале книги запись нашего решения новее ``after_seq``.

        Старая такая же запись (``seq`` не больше снимка) не считается: её сделали до отправки.
        Журнал не прочитался — ``FasError``.
        """
        state = await self._record_state(
            user, job_id, decision, after_seq=after_seq, deadline=deadline
        )
        return state == "new"

    async def _record_state(
        self,
        user: str,
        job_id: str,
        decision: dict[str, Any],
        *,
        after_seq: int,
        deadline: float | None,
    ) -> str:
        """``new``: запись новее снимка; ``older``: есть только старая такая же; ``none``: нет."""
        limit = deadline if deadline is not None else time.monotonic() + self._wait
        return _state_in(await self._journal_items(user, job_id, limit), decision, after_seq)

    async def _journal_items(self, user: str, job_id: str, limit: float) -> list[Any]:
        """Весь журнал книги: страницы по ``next_page_token`` до конца."""
        path = f"/v1/books/{quote(job_id, safe='')}/decisions"
        token: str | None = None
        seen: set[str] = set()
        events: list[Any] = []
        while True:
            params = {"page_size": str(_JOURNAL_PAGE_SIZE)}
            if token:
                params["page_token"] = token
            body = await self._json_call("GET", path, user, limit, params=params)
            items = body.get("items") if isinstance(body, dict) else None
            if not isinstance(items, list):
                raise FasError(502, "bad_journal")
            events.extend(items)
            following = body.get("next_page_token")
            if not isinstance(following, str) or not following:
                return events
            if following in seen:
                # Сервис вернул уже виденный токен: без этой защиты цикл не кончится.
                logger.warning("fas journal page loop job_id=%s", job_id)
                raise FasError(502, "bad_journal")
            seen.add(following)
            token = following

    async def _journal_snapshot(self, user: str, job_id: str, deadline: float) -> int | None:
        """``seq`` последней записи журнала до отправки (пустой журнал — 0).

        Не прочитался — ``None``: тогда исход неизвестного ответа проверить нечем.
        """
        try:
            events = await self._journal_items(user, job_id, deadline)
        except FasError as exc:
            logger.warning(
                "fas decision journal snapshot failed job_id=%s status=%s code=%s",
                job_id,
                exc.status,
                exc.code or "-",
            )
            return None
        seqs = [
            item["seq"]
            for item in events
            if isinstance(item, dict) and isinstance(item.get("seq"), int)
        ]
        return max(seqs, default=0)

    async def _decide(
        self,
        user: str,
        job_id: str,
        decisions: list[dict[str, Any]],
        key: str,
        deadline: float,
        reserve: float,
        snapshot: int | None,
        *,
        after_load: bool,
    ) -> DecisionOutcome:
        path = f"/v1/books/{quote(job_id, safe='')}/decisions"
        try:
            response = await self._send(
                "POST",
                path,
                user,
                deadline,
                json_body={"decisions": decisions},
                key=key,
                reserve=reserve,
            )
        except FasPending as exc:
            if exc.status == 429 and not exc.maybe_sent:
                # Сервис отказал до записи, и ни одна попытка до него не дошла: решения нет.
                return self._outcome(job_id, "busy", exc.code)
            # 504, таймаут, request_in_progress, 429 после попытки, которая могла дойти.
            return await self._check_journal(
                user, job_id, decisions, deadline, snapshot, exc.code, absent_proven=False
            )
        except FasConnectFailed as exc:
            if not exc.maybe_sent:
                # Соединения не было с первой попытки: запрос не дошёл, журнал не нужен.
                return self._outcome(job_id, "not_written", exc.code)
            return await self._check_journal(
                user, job_id, decisions, deadline, snapshot, exc.code, absent_proven=False
            )
        except FasError as exc:
            if isinstance(exc, _UnpublishedRecordedDecision):
                return await self._after_unpublished(
                    user, job_id, decisions, deadline, snapshot, exc
                )
            if exc.unavailable:
                # 5xx и обрыв после отправки: исход знает только журнал.
                return await self._check_journal(
                    user, job_id, decisions, deadline, snapshot, exc.code, absent_proven=False
                )
            if exc.status in (409, 412) and len(decisions) > 1:
                return await self._after_batch_conflict(
                    user, job_id, decisions, deadline, snapshot, exc, {}
                )
            raise
        if response.status_code == 202:
            return await self._after_started(
                user,
                job_id,
                decisions,
                key,
                deadline,
                reserve,
                snapshot,
                response,
                after_load=after_load,
            )
        try:
            parsed = self._parse_results(job_id, decisions, self._json(response))
        except FasError as exc:
            if exc.status != 502:
                raise
            # 200 пришёл, но results нечитаем: записано ли решение, знает только журнал.
            return await self._check_journal(
                user, job_id, decisions, deadline, snapshot, exc.code, absent_proven=False
            )
        return await self._mark_evidence(user, job_id, decisions, deadline, parsed)

    async def _after_unpublished(
        self,
        user: str,
        job_id: str,
        decisions: list[dict[str, Any]],
        deadline: float,
        snapshot: int | None,
        problem: _UnpublishedRecordedDecision,
    ) -> DecisionOutcome:
        """Прямой 503 ``decision_apply_failed``: запись подтверждает seq или полный набор дублей."""
        rows = _duplicate_rows(decisions, problem.results)
        if problem.seq is None:
            # Сервис говорит о записи, но новой нет: решает сверка дублей с журналом.
            return await self._by_duplicates(
                user, job_id, decisions, deadline, snapshot, rows, problem.publication_status,
                problem.code, "direct",
            )
        status = _publication_outcome(problem.publication_status)
        if len(decisions) != 1:
            # Последний seq доказывает хотя бы одну запись, а не весь пакет: остальные —
            # новые записи журнала или подтверждённые дубли.
            checked = await self._check_journal(
                user, job_id, decisions, deadline, snapshot, problem.code, duplicates=rows
            )
            if checked.status == "unknown":
                return checked
            if checked.status != "accepted":
                return self._outcome(job_id, "unknown", "recorded_partial", states=checked.states)
            code = (
                "duplicate_evidence_differs"
                if "duplicate_evidence_differs" in checked.states
                else problem.code
            )
            return self._outcome(job_id, status, code, states=checked.states)
        return self._outcome(job_id, status, problem.code)

    async def _by_duplicates(
        self,
        user: str,
        job_id: str,
        decisions: list[dict[str, Any]],
        deadline: float,
        snapshot: int | None,
        rows: dict[int, int],
        publication_status: Any,
        reason: str,
        path: str,
    ) -> DecisionOutcome:
        """Сервис говорит о записи, но нового seq нет: подтверждают только дубли и журнал.

        Каждый дубль сверяется со старой записью по ``record_seq``; весь пакет записан, если
        так подтверждены все его решения (дубль или новая запись журнала). Иначе ``unknown``.
        """
        checked = await self._check_journal(
            user, job_id, decisions, deadline, snapshot, "unproven_duplicates",
            absent_proven=False, duplicates=rows,
        )
        if checked.status == "accepted":
            differs = "duplicate_evidence_differs" in checked.states
            if len(rows) == len(decisions):
                return self._duplicate_outcome(
                    job_id,
                    path,
                    publication_status,
                    "duplicate_evidence_differs" if differs else "duplicate_recorded",
                    checked.states,
                )
            return self._outcome(
                job_id,
                _publication_outcome(publication_status),
                "duplicate_evidence_differs" if differs else reason,
                states=checked.states,
            )
        logger.warning(
            "fas decision duplicates unproven job_id=%s path=%s rows=%d", job_id, path, len(rows)
        )
        return self._outcome(job_id, "unknown", checked.code, states=checked.states)

    def _duplicate_outcome(
        self,
        job_id: str,
        path: str,
        publication_status: Any,
        code: str,
        states: tuple[str, ...],
    ) -> DecisionOutcome:
        """Все решения уже были записаны раньше: новой записи и публикации не объявляем.

        ``publication_status=failed`` — пересчёт этой отправки упал (``apply_failed``).
        """
        status = _publication_outcome(publication_status)
        logger.warning(
            "fas decision duplicate of earlier record job_id=%s path=%s publication_status=%s",
            job_id,
            path,
            publication_status if isinstance(publication_status, str) else "-",
        )
        return self._outcome(job_id, status, code, states=states)

    async def _after_started(
        self,
        user: str,
        job_id: str,
        decisions: list[dict[str, Any]],
        key: str,
        deadline: float,
        reserve: float,
        snapshot: int | None,
        response: httpx.Response,
        *,
        after_load: bool,
    ) -> DecisionOutcome:
        """202: сервис начал операцию. Какую, говорит ``kind``, а если его нет, то опрос.

        Операция решения (``book.decisions``) уже приняла запрос: её итог ждём, второй POST
        не шлём. Операция загрузки (``book.load``): решение не записано, ждём загрузку и шлём
        заново. Запись решения доказывает только явный признак (``_Marks``). Безымянную
        успешную операцию, как и ответ старой версии без ``kind``, решает журнал.
        """
        marks = _Marks(job_id, decisions)
        try:
            marks.feed(self._json(response))
        except FasError as exc:
            logger.warning("fas decision 202 body unreadable job_id=%s code=%s", job_id, exc.code)
        try:
            operation_id = self._operation_id(response)
        except FasError as exc:
            # Операцию не опознать: загрузка это или решение, неизвестно. «Не загружено» не
            # объявляем, исход покажет журнал.
            logger.warning("fas decision 202 without operation job_id=%s code=%s", job_id, exc.code)
            if marks.recorded:
                return self._outcome(job_id, "recorded_pending", exc.code)
            if marks.dup_rows:
                return await self._by_duplicates(
                    user, job_id, decisions, deadline, snapshot, marks.dup_rows,
                    marks.dup_publication, exc.code, "operation",
                )
            # Операции нет вовсе: журнал пуст — всё ещё не доказательство.
            checked = await self._check_journal(
                user, job_id, decisions, deadline, snapshot, exc.code, absent_proven=False
            )
            status = "recorded_pending" if checked.status == "accepted" else checked.status
            return self._outcome(job_id, status, checked.code, states=checked.states)
        try:
            operation = await self._wait_operation(
                user,
                operation_id,
                deadline,
                reserve,
                return_terminal=True,
                observe=marks.feed,
            )
            if marks.decision and operation["status"] == "succeeded":
                outcome = self._parse_results(job_id, decisions, operation.get("result"))
                outcome = await self._mark_evidence(user, job_id, decisions, deadline, outcome)
                if marks.recorded and outcome.status != "accepted":
                    # Запись уже подтверждена, а результат её отрицает: подтверждение не
                    # отменяем и пересчёт успешным не объявляем.
                    logger.warning(
                        "fas decision result contradicts record job_id=%s result=%s",
                        job_id,
                        outcome.status,
                    )
                    return self._outcome(job_id, "recorded_pending", "result_contradicts_record")
                return outcome
        except FasError as exc:
            if isinstance(exc, FasOperationHeld) and not marks.decision:
                return await self._held_load(
                    user, job_id, decisions, deadline, snapshot, exc, named_load=marks.load
                )
            if marks.load and not marks.decision:
                # Названа загрузка: решение точно не записано.
                logger.warning(
                    "fas decision operation failed job_id=%s code=%s kind=load recorded=false",
                    job_id,
                    exc.code,
                )
                return self._outcome(job_id, "not_loaded", exc.code)
            kind = "decision" if marks.decision else "unnamed"
            if marks.recorded:
                logger.warning(
                    "fas decision operation failed job_id=%s code=%s kind=%s recorded=true",
                    job_id,
                    exc.code,
                    kind,
                )
                return self._outcome(job_id, "recorded_pending", exc.code)
            if marks.dup_rows:
                return await self._by_duplicates(
                    user, job_id, decisions, deadline, snapshot, marks.dup_rows,
                    marks.dup_publication, exc.code, "operation",
                )
            # Опрос не дошёл до конца: операция жива или неизвестна, «не записано» не доказано.
            checked = await self._check_journal(
                user, job_id, decisions, deadline, snapshot, exc.code, absent_proven=False
            )
            logger.warning(
                "fas decision operation failed job_id=%s code=%s kind=%s recorded=%s",
                job_id,
                exc.code,
                kind,
                str(checked.status == "accepted").lower(),
            )
            if checked.status == "accepted":
                # Причина сбоя операции важнее кода проверки журнала (он идёт в лог).
                return self._outcome(
                    job_id, "recorded_pending", exc.code, states=checked.states
                )
            return self._outcome(job_id, "unknown", checked.code, states=checked.states)

        if not marks.decision:
            return await self._after_unnamed_or_load(
                user, job_id, decisions, key, deadline, reserve, snapshot, operation, marks,
                after_load,
            )
        return await self._after_failed_decision(
            user, job_id, decisions, deadline, snapshot, operation, marks
        )

    async def _after_unnamed_or_load(
        self,
        user: str,
        job_id: str,
        decisions: list[dict[str, Any]],
        key: str,
        deadline: float,
        reserve: float,
        snapshot: int | None,
        operation: dict[str, Any],
        marks: _Marks,
        after_load: bool,
    ) -> DecisionOutcome:
        """Операция без признаков решения закончилась: названная загрузка или безымянная."""
        if not marks.load and operation["status"] != "succeeded":
            # Операция не названа и не кончилась успехом: запись знает только журнал.
            logger.warning(
                "fas operation unnamed ended job_id=%s operation_id=%s status=%s",
                job_id,
                marks.operation_id,
                operation["status"],
            )
            checked = await self._check_journal(
                user,
                job_id,
                decisions,
                deadline,
                snapshot,
                f"operation_{operation['status']}",
                absent_proven=_error_code(operation) in _BEFORE_WRITE_CODES,
            )
            status = "recorded_pending" if checked.status == "accepted" else checked.status
            return self._outcome(job_id, status, checked.code, states=checked.states)
        if not marks.load:
            # Безымянная успешная операция: загрузкой её делает только журнал.
            checked = await self._check_journal(
                user, job_id, decisions, deadline, snapshot, "operation_unnamed"
            )
            logger.warning(
                "fas operation unnamed succeeded job_id=%s operation_id=%s journal=%s",
                job_id,
                marks.operation_id,
                checked.status,
            )
            if checked.status == "accepted":
                return self._outcome(
                    job_id, "recorded_pending", checked.code, states=checked.states
                )
            if checked.status != "not_written":
                return self._outcome(job_id, checked.status, checked.code, states=checked.states)
        return await self._after_load_operation(
            user, job_id, decisions, key, deadline, reserve, snapshot, operation, after_load
        )

    async def _held_load(
        self,
        user: str,
        job_id: str,
        decisions: list[dict[str, Any]],
        deadline: float,
        snapshot: int | None,
        held: FasOperationHeld,
        *,
        named_load: bool,
    ) -> DecisionOutcome:
        """Холодная загрузка не уложилась в ``OP_WAIT``: ход запомнит операцию и возобновит её.

        Безымянная удержанная операция загрузкой не считается: журнал подтвердит запись
        (``recorded_pending``), а иначе исход ``unknown``, без POST и без ``operation_id``
        (ход возобновляет только названную загрузку).
        """
        if not named_load:
            # Операция ещё идёт и не названа: она могла быть и решением. Журнал может
            # подтвердить запись, но пустым «не записано» не доказывает.
            checked = await self._check_journal(
                user, job_id, decisions, deadline, snapshot, held.code, absent_proven=False
            )
            status = "recorded_pending" if checked.status == "accepted" else checked.status
            logger.warning(
                "fas decision held unnamed job_id=%s operation_id=%s journal=%s",
                job_id,
                held.operation_id,
                checked.status,
            )
            return self._outcome(job_id, status, checked.code, states=checked.states)
        logger.info(
            "fas decision load held job_id=%s operation=%s named=%s",
            job_id,
            held.operation_id,
            str(named_load).lower(),
        )
        return DecisionOutcome(
            status="not_loaded",
            code=held.code,
            operation_id=held.operation_id,
            started_at=held.started_at,
        )

    async def _after_load_operation(
        self,
        user: str,
        job_id: str,
        decisions: list[dict[str, Any]],
        key: str,
        deadline: float,
        reserve: float,
        snapshot: int | None,
        operation: dict[str, Any],
        after_load: bool,
    ) -> DecisionOutcome:
        """Операция загрузки закончилась: книга загружена, решение не записано."""
        status = operation["status"]
        if status != "succeeded":
            logger.warning("fas operation ended job_id=%s status=%s", job_id, status)
            return self._outcome(job_id, "not_loaded", f"operation_{status}")
        if after_load:
            return self._outcome(job_id, "not_loaded", "load_not_finished")
        # Ключ запоминает 202, поэтому прежний ключ решение не выполнит (§7). Новый ключ —
        # хеш, чтобы в логе (первые 8 символов) две отправки различались.
        after_key = hashlib.sha256(f"{key}:after-load".encode()).hexdigest()
        return await self._decide(
            user, job_id, decisions, after_key, deadline, reserve, snapshot, after_load=True
        )

    async def _after_failed_decision(
        self,
        user: str,
        job_id: str,
        decisions: list[dict[str, Any]],
        deadline: float,
        snapshot: int | None,
        operation: dict[str, Any],
        marks: _Marks,
    ) -> DecisionOutcome:
        """Операция решения закончилась не ``succeeded``: запись знают признаки или журнал.

        Исход публикации один на прямой 503 и операцию (``_publication_outcome``):
        ``failed`` — ``apply_failed``, ``unconfirmed`` и нет поля — ``recorded_pending``.

        Пустой журнал доказывает «не записано» (``absent_proven``) только при коде из
        ``_BEFORE_WRITE_CODES``: сервис выдаёт его до записи. Терминальный статус сам этого не
        доказывает: reaper без heartbeat ставит ``dependency_unavailable`` при живой задаче
        записи (FAS #170, ``adapters/queue/tasks.py:549-554``). Остальное — ``unknown``.
        """
        error = operation.get("error")
        code = error.get("code") if isinstance(error, dict) else None
        reason = code if isinstance(code, str) and code else f"operation_{operation['status']}"
        publication = error.get("publication_status") if isinstance(error, dict) else None
        failed = _publication_outcome(publication)
        if operation["status"] == "cancelled":
            logger.warning(
                "fas decision operation cancelled job_id=%s operation_id=%s recorded=%s",
                job_id,
                marks.operation_id,
                str(marks.recorded).lower(),
            )
        if marks.recorded:
            return self._outcome(job_id, failed, reason)
        if marks.dup_rows:
            return await self._by_duplicates(
                user, job_id, decisions, deadline, snapshot, marks.dup_rows,
                marks.dup_publication, reason, "operation",
            )
        if isinstance(error, dict) and error.get("status") in (409, 412):
            logger.warning(
                "fas decision operation refused job_id=%s operation_id=%s status=%s code=%s",
                job_id,
                marks.operation_id,
                error["status"],
                reason,
            )
            if len(decisions) > 1:
                return await self._after_batch_conflict(
                    user, job_id, decisions, deadline, snapshot,
                    FasError(error["status"], reason), marks.dup_rows,
                )
            raise FasError(error["status"], reason)
        # Кончилась операция (терминальный статус), но сервис, говоря о публикации, сам
        # говорит о записи: пустой журнал её тогда не отрицает.
        checked = await self._check_journal(
            user, job_id, decisions, deadline, snapshot, reason,
            absent_proven=code in _BEFORE_WRITE_CODES,
        )
        if checked.status == "accepted":
            return self._outcome(job_id, failed, reason, states=checked.states)
        if checked.status == "not_written":
            return checked
        return self._outcome(job_id, checked.status, checked.code, states=checked.states)

    async def _after_batch_conflict(
        self,
        user: str,
        job_id: str,
        decisions: list[dict[str, Any]],
        deadline: float,
        snapshot: int | None,
        conflict: FasError,
        rows: dict[int, int],
    ) -> DecisionOutcome:
        """409/412 при пакете: сервис пишет его построчно без отката, часть могла записаться.

        Журнал пуст — отказ чистый, ошибка поднимается как раньше. Иначе исход по решениям
        (``states``) с кодом конфликта; журнал не читается — ``unknown``, без POST.
        """
        checked = await self._check_journal(
            user, job_id, decisions, deadline, snapshot, conflict.code, duplicates=rows
        )
        if checked.status == "not_written":
            raise conflict
        logger.warning(
            "fas decision batch conflict job_id=%s status=%s code=%s journal=%s",
            job_id,
            conflict.status,
            conflict.code,
            checked.status,
        )
        return self._outcome(job_id, "unknown", conflict.code, states=checked.states)

    async def _check_journal(
        self,
        user: str,
        job_id: str,
        decisions: list[dict[str, Any]],
        deadline: float,
        snapshot: int | None,
        reason: str,
        *,
        absent_proven: bool = True,
        duplicates: dict[int, int] | None = None,
    ) -> DecisionOutcome:
        """Исход неизвестен: смотрим журнал книги, а не гадаем.

        Записью считаем только новую (``seq`` больше снимка до отправки). Нет снимка — совпавшую
        запись не называем ни новой, ни старой, исход ``unknown``. Пустой журнал даёт
        ``not_written``
        (и значит допускает повтор) только при ``absent_proven``: операция кончилась кодом,
        который сервис выдаёт до записи, или ответа об операции нет вовсе. Живая,
        недоопрошенная, удержанная операция или неопределённый терминальный код ещё могут
        значить запись, и журнал мог отстать: тогда ``unknown``, без POST.

        ``duplicates`` — строки дублей сервиса (индекс -> ``record_seq`` исходной записи): такое
        решение подтверждено (``duplicate``), если запись с этим ``seq`` в журнале совпадает с
        ним по смыслу. Остальные решения пакета — по обычной сверке со снимком.
        """
        if snapshot is None and not duplicates:
            logger.warning("fas decision journal no snapshot job_id=%s reason=%s", job_id, reason)
            return self._outcome(job_id, "unknown", "no_snapshot")
        try:
            items = await self._journal_items(user, job_id, deadline)
        except FasError as exc:
            logger.warning(
                "fas decision journal unreadable job_id=%s status=%s code=%s",
                job_id,
                exc.status,
                exc.code or "-",
            )
            # 404 журнала (книга выгружена, журнал недоступен) записи не отрицает.
            return self._outcome(job_id, "unknown", exc.code)
        by_seq = {
            item["seq"]: item
            for item in items
            if isinstance(item, dict) and isinstance(item.get("seq"), int)
        }
        states: list[str] = []
        for index, decision in enumerate(decisions):
            seq = (duplicates or {}).get(index)
            if seq is not None and _same_decision(by_seq.get(seq), decision):
                if _evidence_differs(by_seq.get(seq), decision):
                    logger.warning(
                        "fas decision duplicate evidence differs job_id=%s index=%d record_seq=%d",
                        job_id,
                        index,
                        seq,
                    )
                    states.append("duplicate_evidence_differs")
                else:
                    states.append("duplicate")
                continue
            if seq is not None:
                logger.warning(
                    "fas decision duplicate not in journal job_id=%s index=%d record_seq=%d",
                    job_id,
                    index,
                    seq,
                )
            if snapshot is None:
                # С seq новой записи не с чем сравнить: это не «старая» и не «новая».
                matched = any(
                    isinstance(item, dict)
                    and isinstance(item.get("seq"), int)
                    and _is_decision(item, decision)
                    for item in items
                )
                states.append("unaged" if matched else "none")
            else:
                states.append(_state_in(items, decision, snapshot))
        names = {
            "none": "unknown",
            "new": "recorded",
            "older": "older_unconfirmed",
            "unaged": "unknown",
        }
        per_decision = tuple(names.get(state, state) for state in states)
        recorded = {"new", "duplicate", "duplicate_evidence_differs"}
        if len(decisions) > 1 and "none" in states and set(states) != {"none"}:
            # Часть пакета в журнале есть, части нет: «не записано» было бы неправдой, а
            # повтор всего пакета задвоил бы записанное. Исход по каждому решению.
            # Старая такая же запись без строки дубля от сервера исходом пакета не считается.
            logger.warning(
                "fas decision journal partial job_id=%s recorded=%d of=%d",
                job_id,
                len(per_decision) - per_decision.count("unknown"),
                len(decisions),
            )
            return self._outcome(job_id, "unknown", "recorded_partial", states=per_decision)
        if set(states) <= recorded:
            # Дубль старой записи и свежая запись соседа вместе — записано целиком.
            logger.info("fas decision journal checked job_id=%s found=true", job_id)
            confirmed = tuple(state for state in states if state.startswith("duplicate"))
            if confirmed:
                logger.info(
                    "fas decision journal duplicates job_id=%s confirmed=%d",
                    job_id,
                    len(confirmed),
                )
            return self._outcome(job_id, "accepted", reason, states=per_decision)
        if "unaged" in states:
            # Без снимка совпавшую запись не называем старой: возраст неизвестен.
            logger.warning("fas decision journal age unknown job_id=%s reason=%s", job_id, reason)
            code = "recorded_partial" if len(decisions) > 1 else reason
            return self._outcome(job_id, "unknown", code, states=per_decision)
        if "none" not in states:
            # Повтор того же решения сервис считает дублем и новой записи не пишет:
            # старая такая же запись без строки дубля не доказывает «не записано».
            logger.info("fas decision journal checked job_id=%s found=older", job_id)
            return self._outcome(job_id, "unknown", "older_record", states=per_decision)
        logger.info("fas decision journal checked job_id=%s found=false", job_id)
        if not absent_proven:
            logger.warning("fas decision absence not proven job_id=%s reason=%s", job_id, reason)
            return self._outcome(job_id, "unknown", reason)
        logger.warning("fas decision not written job_id=%s reason=%s", job_id, reason)
        return self._outcome(job_id, "not_written", reason)

    async def _mark_evidence(
        self,
        user: str,
        job_id: str,
        decisions: list[dict[str, Any]],
        deadline: float,
        outcome: DecisionOutcome,
    ) -> DecisionOutcome:
        """Успех со строкой дубля: отличается ли наше ``evidence`` от записанного (§7).

        Журнал читаем только если в ответе есть ``duplicate=true`` для решения с ``evidence``:
        без чтения журнала evidence не сравнить. Журнал не прочитался — исход не меняем
        (WARNING ``fas decision evidence unchecked``).
        """
        if outcome.status != "accepted":
            return outcome
        rows = {
            index: seq
            for index, seq in _duplicate_rows(decisions, list(outcome.results)).items()
            if decisions[index].get("evidence") is not None
        }
        if not rows:
            return outcome
        try:
            items = await self._journal_items(user, job_id, deadline)
        except FasError as exc:
            logger.warning(
                "fas decision evidence unchecked job_id=%s status=%s code=%s",
                job_id,
                exc.status,
                exc.code or "-",
            )
            return outcome
        by_seq = {
            item["seq"]: item
            for item in items
            if isinstance(item, dict) and isinstance(item.get("seq"), int)
        }
        states = ["recorded"] * len(decisions)
        differs = False
        for index, seq in rows.items():
            event = by_seq.get(seq)
            if not _same_decision(event, decisions[index]):
                continue
            if _evidence_differs(event, decisions[index]):
                logger.warning(
                    "fas decision duplicate evidence differs job_id=%s index=%d record_seq=%d",
                    job_id,
                    index,
                    seq,
                )
                states[index] = "duplicate_evidence_differs"
                differs = True
            else:
                states[index] = "duplicate"
        if not differs:
            return outcome
        return self._outcome(
            job_id,
            "accepted",
            "duplicate_evidence_differs",
            list(outcome.results),
            states=tuple(states),
        )

    def _parse_results(
        self, job_id: str, decisions: list[dict[str, Any]], body: Any
    ) -> DecisionOutcome:
        results = body.get("results") if isinstance(body, dict) else None
        if (
            not isinstance(results, list)
            or len(results) != len(decisions)
            or not all(isinstance(item, dict) for item in results)
        ):
            # Пустой или неполный results записью не считаем.
            logger.warning(
                "fas decision bad results job_id=%s sent=%d got=%s",
                job_id,
                len(decisions),
                len(results) if isinstance(results, list) else "-",
            )
            raise FasError(502, "bad_decisions")
        indexes = [item.get("index") for item in results]
        if sorted(i for i in indexes if type(i) is int) != list(range(len(decisions))) or any(
            type(i) is not int for i in indexes
        ):
            # Каждое решение должно получить свою строку по индексу: дубли и пропуски
            # записью не считаем.
            logger.warning(
                "fas decision results indexes mismatch job_id=%s expected=%d got=%s",
                job_id,
                len(decisions),
                indexes,
            )
            raise FasError(502, "bad_decisions")
        for item in results:
            status = item.get("status")
            if status == "accepted":
                continue
            if status == "rejected":
                return self._outcome(job_id, "rejected", _first_error_code(item), results)
            if status == "needs_confirm":
                # Фаза 4 шлёт только concept.set и concept.absent: подтверждения сервис не просит.
                logger.warning("fas decision unexpected needs_confirm job_id=%s", job_id)
                return self._outcome(job_id, "rejected", "unexpected_needs_confirm", results)
            logger.warning(
                "fas decision unknown status job_id=%s status=%s", job_id, str(status)[:40]
            )
            raise FasError(502, "bad_decisions")
        return self._outcome(job_id, "accepted", None, results)

    @staticmethod
    def _outcome(
        job_id: str,
        status: str,
        code: str | None,
        results: list[dict[str, Any]] | None = None,
        *,
        states: tuple[str, ...] = (),
    ) -> DecisionOutcome:
        logger.log(
            logging.INFO if status == "accepted" else logging.WARNING,
            "fas decision outcome job_id=%s status=%s code=%s",
            job_id,
            status,
            code or "-",
        )
        return DecisionOutcome(
            status=status, code=code, results=tuple(results or ()), states=states
        )

    @staticmethod
    def _operation_id(response: httpx.Response) -> str:
        """Id операции из тела 202 или из ``Location``."""
        body = FasClient._json(response)
        operation_id = body.get("id") if isinstance(body, dict) else None
        if not isinstance(operation_id, str) or not operation_id:
            operation_id = response.headers.get("location", "").rstrip("/").rsplit("/", 1)[-1]
        if not operation_id:
            raise FasError(502, "bad_operation")
        return operation_id

    async def _operation(self, user: str, operation_id: str, deadline: float) -> str:
        """Ждёт операцию анализа и отдаёт ``analysis_id`` из её результата."""
        body = await self._wait_operation(user, operation_id, deadline)
        result = body.get("result")
        analysis_id = result.get("analysis_id") if isinstance(result, dict) else None
        if not isinstance(analysis_id, str) or not analysis_id:
            raise FasError(502, "bad_operation")
        return analysis_id

    async def _operation_events(
        self, user: str, path: str, deadline: float,
    ) -> AsyncIterator[dict[str, Any]]:
        from finance_context_agent.pending_op import follow_sse, is_event_stream, note_progress

        async def open_stream(last_id: str) -> AsyncIterator[str]:
            headers = {
                **self._gateway.headers(),
                "Accept": "text/event-stream", "X-User-Id": user, "X-Client-Id": CLIENT_ID,
            }
            if rid := current_request_id():
                headers[REQUEST_ID_HEADER] = rid
            if last_id:
                headers["Last-Event-ID"] = last_id
            url = f"{self._base}{path}/events"
            async with self._client.stream(
                "GET", url, headers=headers, follow_redirects=False,
            ) as res:
                if not res.is_success or not is_event_stream(res.headers.get("content-type", "")):
                    logger.warning(
                        "fas events unavailable path=%s status=%s", path, res.status_code
                    )
                    return
                async for line in res.aiter_lines():
                    yield line

        notified = False
        async with aclosing(follow_sse(open_stream, deadline)) as stream:
            async for _cursor, payload in stream:
                try:
                    body = json.loads(payload)
                except json.JSONDecodeError:
                    logger.warning("fas event skipped path=%s reason=malformed", path)
                    continue
                if not isinstance(body, dict):
                    logger.warning("fas event skipped path=%s reason=shape_invalid", path)
                    continue
                running = (
                    body.get("status") in {"queued", "running"} or body.get("type") == "progress"
                )
                if running and not notified:
                    note_progress("Сервис анализа считает.")
                    notified = True
                yield body

    def _note_stuck(self, user: str, operation_id: str, started: float) -> None:
        """Операция не дошла до конца за своё ожидание: следующие ходы её не ждут."""
        # Уже помеченного не продлеваем: иначе проверить очередь будет некогда.
        if PATIENCE.get() is None or self._stuck.get(user, 0) > started:
            return
        self._stuck[user] = time.monotonic() + _STUCK_SECONDS
        logger.warning(
            "fas operation unfinished id=%s fas_queue=stuck next=nowait", operation_id
        )

    async def _wait_operation(
        self,
        user: str,
        operation_id: str,
        deadline: float,
        reserve: float = 0.0,
        *,
        return_terminal: bool = False,
        observe: Callable[[dict[str, Any]], None] | None = None,
    ) -> dict[str, Any]:
        """Ждёт, пока операция станет ``succeeded``, и отдаёт её тело как есть.

        ``reserve`` — запас срока для журнала; ``observe`` получает каждый успешный опрос.
        """
        path = f"/v1/operations/{quote(operation_id, safe='')}"
        last = "operation_running"
        started = time.monotonic()
        started_at = 0.0
        op_deadline = deadline
        patience = PATIENCE.get() if self._op_wait is not None else None
        moving = False  # сервис сам сказал, что операция ещё не кончилась
        if self._op_wait is not None:
            # Часы уже принятой операции стартуют здесь, а не от начала POST.
            started_at = time.time()
            op_deadline = min(deadline, started + self._op_wait)
            if patience is not None:
                wait = patience.op
                if self._stuck.get(user, 0) > started:
                    logger.info("fas operation probed once id=%s fas_queue=stuck", operation_id)
                    wait = min(wait, _STUCK_PROBE_SEC)
                op_deadline = min(op_deadline, started + wait)
            updates = self._operation_events(user, path, op_deadline - reserve)
            async with aclosing(updates) as events:
                async for event in events:
                    # progress-событие решения несёт payload.recorded_state_seq: как и опрос.
                    if observe is not None:
                        observe(event)
                    status = event.get("status")
                    if status == "succeeded":
                        self._stuck.pop(user, None)
                        return event
                    if status in _DONE:
                        # История содержит и исход предыдущей попытки после повторной постановки.
                        logger.warning(
                            "fas operation events terminal not succeeded id=%s status=%s: poll",
                            operation_id,
                            status,
                        )
                        break
                    if isinstance(status, str) and status:
                        last = status
                        moving = True
                else:
                    logger.warning(
                        "fas operation events ended without result id=%s last=%s: poll",
                        operation_id,
                        last,
                    )
        polled = False
        while True:
            remaining = op_deadline - reserve - time.monotonic()
            # Под коротким ожиданием просим ответить чуть раньше своего срока, чтобы успеть.
            margin = 0.2 if patience is not None else 0.0
            # В последнем зазоре сервис ждать уже не попросишь: повторные опросы были бы залпом.
            if remaining <= 0 or (polled and remaining <= margin):
                self._log_pending("GET", path, started, last)
                if self._op_wait is not None:
                    if moving:
                        self._note_stuck(user, operation_id, started)
                    raise FasOperationHeld(operation_id, started_at, last)
                raise FasPending(504, last)
            polled = True
            wait_ms = min(_OPERATION_WAIT_MS, int(max(remaining - margin, 0) * 1000))
            call_deadline = op_deadline if self._op_wait is not None else deadline
            try:
                if self._op_wait is None:
                    body = await self._json_call(
                        "GET", path, user, call_deadline, params={"wait_ms": str(wait_ms)},
                        reserve=reserve,
                    )
                else:
                    async with asyncio.timeout(remaining):
                        body = await self._json_call(
                            "GET", path, user, call_deadline, params={"wait_ms": str(wait_ms)},
                            reserve=reserve,
                        )
            except (TimeoutError, FasError) as exc:
                temporary = (
                    isinstance(exc, (TimeoutError, FasPending))
                    or isinstance(exc, FasError) and exc.unavailable
                )
                if self._op_wait is None or not temporary:
                    raise
                self._log_pending("GET", path, started, last)
                logger.warning(
                    "fas accepted operation held id=%s reason=poll_unavailable cause=%s",
                    operation_id,
                    exc.code if isinstance(exc, FasError) else "timeout",
                )
                if moving and isinstance(exc, TimeoutError):  # сбой опроса очередь не метит
                    self._note_stuck(user, operation_id, started)
                raise FasOperationHeld(operation_id, started_at, last) from exc
            if not isinstance(body, dict):
                raise FasError(502, "bad_operation")
            if observe is not None:
                observe(body)
            status = body.get("status")
            # Без op_wait код ожидания остаётся operation_running, как до фазы 7.
            # С op_wait в pending_op попадает живой статус опроса.
            if self._op_wait is not None and isinstance(status, str) and status:
                last = status
            moving = isinstance(status, str) and status not in _DONE
            if status == "succeeded":
                self._stuck.pop(user, None)
                return body
            if status in _DONE:
                if return_terminal:
                    return body
                logger.warning("fas operation ended id=%s status=%s", operation_id, status)
                raise FasError(502, f"operation_{status}")

    async def _call(
        self,
        method: str,
        path: str,
        user: str,
        *,
        retry: bool = True,
        params: dict[str, str] | None = None,
        pending_on_202: bool = False,
    ) -> Any:
        """GET без тела и без ключа. POST с ключом идут через ``_send``: ключ задаёт вызывающий.

        ``pending_on_202``: 202 значит «книгу ещё грузят», а тело — операция, не ответ.
        """
        deadline = time.monotonic() + self._wait
        response = await self._send(method, path, user, deadline, retry=retry, params=params)
        if pending_on_202 and response.status_code == 202:
            logger.warning("fas pending method=%s path=%s last=202:load_not_finished", method, path)
            raise FasPending(202, "load_not_finished")
        return self._json(response)

    async def _json_call(
        self,
        method: str,
        path: str,
        user: str,
        deadline: float,
        *,
        params: dict[str, str] | None = None,
        reserve: float = 0.0,
    ) -> dict[str, Any]:
        response = await self._send(method, path, user, deadline, params=params, reserve=reserve)
        return self._json(response)

    @staticmethod
    def _json(response: httpx.Response) -> Any:
        try:
            return response.json()
        except ValueError:
            raise FasError(502, "bad_json") from None

    async def _send(
        self,
        method: str,
        path: str,
        user: str,
        deadline: float,
        *,
        params: dict[str, str] | None = None,
        json_body: Any = None,
        key: str | None = None,
        reserve: float = 0.0,
        retry: bool = True,
    ) -> httpx.Response:
        """Один запрос с повторами до ``deadline - reserve``. ``reserve`` — запас на журнал.

        ``retry=False``: одна попытка. Срок для повторов считается уже вышедшим, поэтому
        любой ответ «подождите» (429, 503, 504) и таймаут чтения сразу становятся ошибкой.
        """
        request_started = time.monotonic()
        limit = deadline - reserve if retry else request_started
        idem = None if key is None else key[:8]
        headers = {**self._gateway.headers(), "X-User-Id": user, "X-Client-Id": CLIENT_ID}
        rid = current_request_id()
        if rid is not None:
            headers[REQUEST_ID_HEADER] = rid
        if key is not None:
            headers["Idempotency-Key"] = key
        content = None
        if json_body is not None:
            content = json.dumps(json_body, separators=(",", ":"), ensure_ascii=False).encode()
            headers["Content-Type"] = "application/json"
        attempt = 0
        maybe_sent = False
        # Все ``POST`` сервиса пишут: расчёт, решение, отмена.
        guard = SEND_GUARD.get() if method == "POST" else None

        def unwritten() -> None:
            if guard is not None and not maybe_sent:
                guard.refused()

        def written() -> None:
            if guard is not None:
                guard.accepted()

        while True:
            attempt += 1
            started = time.monotonic()
            if guard is not None:
                guard.sending()
            try:
                response = await self._client.request(
                    method, f"{self._base}{path}", headers=headers, params=params, content=content,
                    follow_redirects=False,
                )
            except httpx.TimeoutException as exc:
                # Сервис держит запрос, пока грузит книгу: таймаут — «ещё занят», а не «недоступен».
                self._log(method, path, "timeout", started, attempt, idem=idem)
                if key is not None and isinstance(exc, httpx.ConnectTimeout):
                    logger.warning(
                        "fas connect failed method=%s path=%s reason=timeout", method, path
                    )
                    unwritten()
                    raise FasConnectFailed(maybe_sent) from None
                # Таймаут чтения или записи: запрос мог дойти.
                maybe_sent = True
                written()
                if time.monotonic() >= limit:
                    self._log_pending(method, path, request_started, "timeout")
                    raise FasPending(504, "timeout") from None
                continue
            except httpx.HTTPError as exc:
                self._log(method, path, "error", started, attempt, idem=idem)
                logger.warning(
                    "fas unavailable method=%s path=%s reason=%s",
                    method,
                    path,
                    type(exc).__name__,
                )
                if isinstance(exc, httpx.ConnectError):
                    unwritten()
                else:
                    written()
                if key is not None:
                    # Запрос с ключом: ConnectError — не дошёл, остальное — мог дойти.
                    if isinstance(exc, httpx.ConnectError):
                        raise FasConnectFailed(maybe_sent) from None
                    raise FasTransportError() from None
                raise FasError(503, "unavailable", unavailable=True) from None
            if response.is_success:
                written()
                if path.endswith("/analyses") and (held := PATIENCE.get()) is not None:
                    held.since = None  # сервис принял: следующий отказ пережидаем заново
                self._log(method, path, response.status_code, started, attempt, idem=idem)
                return response
            code, retryable, retry_after = _problem_code(response)
            safe_code = self._gateway.redact(code)
            if response.status_code in (503, 504) or (
                response.status_code == 409 and code == "request_in_progress"
            ):
                maybe_sent = True
                written()
            elif response.status_code >= 500:  # 500, 502: записано ли, неизвестно
                written()
            else:
                unwritten()
            waiting = response.status_code == 429 or (
                retryable
                and (
                    response.status_code in (503, 504)
                    or (response.status_code == 409 and code == "request_in_progress")
                )
            )
            delay = min(max(retry_after or 0.0, _MIN_RETRY_SEC), _MAX_RETRY_SEC)
            self._log(
                method,
                path,
                response.status_code,
                started,
                attempt,
                retry_in=delay if waiting else None,
                idem=idem,
            )
            if waiting:
                busy = PATIENCE.get()
                given_up = False
                if (
                    busy is not None and response.status_code == 429 and not maybe_sent
                    and method == "POST" and path.endswith("/analyses")
                ):  # fmt: skip
                    now = time.monotonic()
                    busy.since = now if busy.since is None else busy.since
                    given_up = now + delay - busy.since > busy.busy
                    if given_up:
                        logger.warning(
                            "fas busy gave up path=%s attempts=%d seconds=%.1f",
                            path, attempt, busy.busy,
                        )  # fmt: skip
                if given_up or time.monotonic() + delay > limit:
                    last = f"{response.status_code}:{safe_code}"
                    self._log_pending(method, path, request_started, last)
                    if response.status_code == 503:
                        raise FasError(503, safe_code, unavailable=True)
                    pending = FasPending(response.status_code, safe_code)
                    pending.maybe_sent = maybe_sent
                    raise pending
                await self._sleep(delay)
                continue
            unavailable = response.status_code >= 500
            logger.warning(
                "fas %s method=%s path=%s status=%s code=%s",
                "unavailable" if unavailable else "refused",
                method,
                path,
                response.status_code,
                safe_code,
            )
            if (
                method == "POST"
                and path.endswith("/decisions")
                and response.status_code == 503
                and code == "decision_apply_failed"
            ):
                problem = _recorded_decision_problem(response)
                if problem is not None:
                    raise problem
            raise FasError(response.status_code, safe_code, unavailable=unavailable)

    def _log_pending(self, method: str, path: str, started: float, last: str) -> None:
        """Итог ожидания: срок вызова вышел, а сервис ещё занят."""
        waited = time.monotonic() - started
        logger.warning(
            "fas pending method=%s path=%s waited_ms=%d last=%s",
            method,
            path,
            max(int(waited * 1000), 0),
            last,
        )

    @staticmethod
    def _log(
        method: str,
        path: str,
        status: object,
        started: float,
        attempt: int,
        *,
        retry_in: float | None = None,
        idem: str | None = None,
    ) -> None:
        logger.info(
            "fas call method=%s path=%s status=%s ms=%d attempt=%d%s%s",
            method,
            path,
            status,
            int((time.monotonic() - started) * 1000),
            attempt,
            "" if retry_in is None else f" retry_in={retry_in}",
            "" if idem is None else f" idem={idem}",
        )
