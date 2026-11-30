"""Клиент сервиса анализа (finance-analysis-service): метрики, вопросы, решения.

Сервис отвечает problem+json. Книгу, которую он ещё не загрузил, он грузит сам и пока
отвечает 504 ``deadline_exceeded`` с ``retryable``. Клиент ждёт и повторяет запрос
в пределах общего срока вызова; срок вышел — ``FasPending``.
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
import uuid
from collections.abc import Awaitable, Callable
from typing import Any
from urllib.parse import quote

import httpx

from finance_context_agent.settings import field_default

logger = logging.getLogger(__name__)

CLIENT_ID = "finance-context-agent"
_MIN_RETRY_SEC = 0.5
_MAX_RETRY_SEC = 5.0
_OPERATION_WAIT_MS = 5000
_DONE = ("succeeded", "failed", "cancelled")


class FasError(Exception):
    """Ошибка сервиса анализа. ``unavailable``: 5xx или сеть, а не отказ по запросу."""

    def __init__(self, status: int, code: str, *, unavailable: bool = False) -> None:
        self.status = status
        self.code = code
        self.unavailable = unavailable
        super().__init__(f"{status} {code}")


class FasPending(FasError):
    """Срок вызова вышел, а сервис ещё грузит книгу или считает."""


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


class FasClient:
    def __init__(
        self,
        base_url: str,
        client: httpx.AsyncClient | None = None,
        *,
        timeout: float | None = None,
        wait: float | None = None,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ) -> None:
        self._base = base_url.rstrip("/")
        seconds = field_default("fas_timeout_sec") if timeout is None else timeout
        self._client = client or httpx.AsyncClient(timeout=httpx.Timeout(float(seconds)))
        self._owns_client = client is None
        self._wait = float(field_default("fas_wait_sec") if wait is None else wait)
        self._sleep = sleep
        self._metric_ids: list[str] | None = None
        self._metrics: dict[str, dict[str, Any]] = {}

    async def aclose(self) -> None:
        if self._owns_client:
            await self._client.aclose()

    async def metric_ids(self, user: str) -> list[str]:
        """Id метрик из ``/v1/capabilities``. Каталог не меняется за жизнь процесса."""
        if self._metric_ids is None:
            body = await self._call("GET", "/v1/capabilities", user)
            items = body.get("metrics") if isinstance(body, dict) else None
            if not isinstance(items, list):
                raise FasError(502, "bad_capabilities")
            self._metric_ids = [item for item in items if isinstance(item, str) and item]
        return list(self._metric_ids)

    async def metric(self, user: str, metric_id: str) -> dict[str, Any]:
        """Описание одной метрики: ``definition``, ``inputs``, ``input_concepts``…"""
        if metric_id not in self._metrics:
            body = await self._call("GET", f"/v1/metrics/{quote(metric_id, safe='')}", user)
            if not isinstance(body, dict):
                raise FasError(502, "bad_metric")
            self._metrics[metric_id] = body
        return self._metrics[metric_id]

    async def ratios(self, user: str, job_id: str, metrics: list[str]) -> dict[str, Any]:
        """Анализ ``ratios`` по книге. 202 с операцией ждём до результата."""
        deadline = time.monotonic() + self._wait
        key = uuid.uuid4().hex
        path = f"/v1/books/{quote(job_id, safe='')}/analyses"
        response = await self._send(
            "POST",
            path,
            user,
            deadline,
            json_body={"type": "ratios", "metrics": metrics},
            key=key,
        )
        body = self._json(response)
        if response.status_code != 202:
            return body
        operation_id = body.get("id")
        if not isinstance(operation_id, str) or not operation_id:
            raise FasError(502, "bad_operation")
        analysis_id = await self._operation(user, operation_id, deadline)
        return await self._json_call("GET", f"{path}/{quote(analysis_id, safe='')}", user, deadline)

    async def questions(self, user: str, job_id: str) -> list[dict[str, Any]]:
        body = await self._call("GET", f"/v1/books/{quote(job_id, safe='')}/questions", user)
        items = body.get("questions") if isinstance(body, dict) else None
        if not isinstance(items, list):
            raise FasError(502, "bad_questions")
        return [item for item in items if isinstance(item, dict)]

    async def submit_decisions(
        self, user: str, job_id: str, decisions: list[dict[str, Any]]
    ) -> dict[str, Any]:
        """Решения по книге. Они действуют на всю книгу, а не на одного пользователя.

        Без повторов: 504 приходит, когда решение уже записано и сервис пересчитывает книгу,
        а повтор с тем же ключом до конца пересчёта получает только 409 ``request_in_progress``
        (проверено вживую). Такой ответ — сразу ``FasPending``.
        """
        return await self._call(
            "POST",
            f"/v1/books/{quote(job_id, safe='')}/decisions",
            user,
            json_body={"decisions": decisions},
            retry=False,
        )

    async def _operation(self, user: str, operation_id: str, deadline: float) -> str:
        path = f"/v1/operations/{quote(operation_id, safe='')}"
        last = "operation_running"
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                self._log_pending("GET", path, deadline, f"504:{last}")
                raise FasPending(504, last)
            wait_ms = min(_OPERATION_WAIT_MS, int(remaining * 1000))
            body = await self._json_call(
                "GET", path, user, deadline, params={"wait_ms": str(wait_ms)}
            )
            status = body.get("status")
            if status == "succeeded":
                result = body.get("result")
                analysis_id = result.get("analysis_id") if isinstance(result, dict) else None
                if not isinstance(analysis_id, str) or not analysis_id:
                    raise FasError(502, "bad_operation")
                return analysis_id
            if status in _DONE:
                logger.warning("fas operation ended id=%s status=%s", operation_id, status)
                raise FasError(502, f"operation_{status}")

    async def _call(
        self,
        method: str,
        path: str,
        user: str,
        *,
        json_body: Any = None,
        retry: bool = True,
    ) -> Any:
        deadline = time.monotonic() + self._wait
        key = uuid.uuid4().hex if method == "POST" else None
        response = await self._send(
            method, path, user, deadline, json_body=json_body, key=key, retry=retry
        )
        return self._json(response)

    async def _json_call(
        self,
        method: str,
        path: str,
        user: str,
        deadline: float,
        *,
        params: dict[str, str] | None = None,
    ) -> dict[str, Any]:
        response = await self._send(method, path, user, deadline, params=params)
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
        retry: bool = True,
    ) -> httpx.Response:
        headers = {"X-User-Id": user, "X-Client-Id": CLIENT_ID}
        if key is not None:
            headers["Idempotency-Key"] = key
        content = None
        if json_body is not None:
            content = json.dumps(json_body, separators=(",", ":"), ensure_ascii=False).encode()
            headers["Content-Type"] = "application/json"
        attempt = 0
        while True:
            attempt += 1
            started = time.monotonic()
            try:
                response = await self._client.request(
                    method, f"{self._base}{path}", headers=headers, params=params, content=content
                )
            except httpx.TimeoutException as exc:
                # Сервис держит запрос, пока грузит книгу: таймаут — «ещё занят», а не «недоступен».
                self._log(method, path, "timeout", started, attempt)
                if not retry or time.monotonic() >= deadline:
                    self._log_pending(method, path, deadline, "504:timeout")
                    raise FasPending(504, "timeout") from exc
                continue
            except httpx.HTTPError as exc:
                self._log(method, path, "error", started, attempt)
                logger.warning(
                    "fas unavailable method=%s path=%s reason=%s",
                    method,
                    path,
                    type(exc).__name__,
                )
                raise FasError(503, "unavailable", unavailable=True) from exc
            if response.status_code < 400:
                self._log(method, path, response.status_code, started, attempt)
                return response
            code, retryable, retry_after = _problem_code(response)
            # 429: сервис отказал до записи, поэтому повтор безопасен и для /decisions.
            limited = response.status_code == 429
            waiting = limited or (
                retryable
                and (
                    response.status_code == 504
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
                retry_in=delay if waiting and (retry or limited) else None,
            )
            if waiting:
                if not (retry or limited) or time.monotonic() + delay > deadline:
                    self._log_pending(method, path, deadline, f"{response.status_code}:{code}")
                    raise FasPending(response.status_code, code)
                await self._sleep(delay)
                continue
            unavailable = response.status_code >= 500
            logger.warning(
                "fas %s method=%s path=%s status=%s code=%s",
                "unavailable" if unavailable else "refused",
                method,
                path,
                response.status_code,
                code,
            )
            raise FasError(response.status_code, code, unavailable=unavailable)

    def _log_pending(self, method: str, path: str, deadline: float, last: str) -> None:
        """Итог ожидания: срок вызова вышел, а сервис ещё занят."""
        waited = time.monotonic() - (deadline - self._wait)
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
    ) -> None:
        logger.info(
            "fas call method=%s path=%s status=%s ms=%d attempt=%d%s",
            method,
            path,
            status,
            int((time.monotonic() - started) * 1000),
            attempt,
            "" if retry_in is None else f" retry_in={retry_in}",
        )
