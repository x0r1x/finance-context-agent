"""HTTP client for finance-context-builder slice routes.

ETag is a property of the workbook files, not of the query string. A cached
body may be reused only for the same URL that produced it.
"""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import AsyncIterator
from contextlib import aclosing
from typing import Any
from urllib.parse import urlencode

import httpx

from finance_context_agent.catalog import compact_row
from finance_context_agent.clients.gateway import GatewayAuth
from finance_context_agent.settings import field_default

logger = logging.getLogger(__name__)

_CATALOG_PAGE = 1000
# Направления трассы парсера: из чего считается строка и что читает её.
TRACE_DIRECTIONS = ("precedents", "dependents")
_CATALOG_PAGES = 50


class ParserError(Exception):
    def __init__(self, status: int, code: str) -> None:
        self.status = status
        self.code = code
        super().__init__(f"{status} {code}")


# На каждую трассу парсер поднимает в память граф книги целиком: восемь сразу по большой
# книге упёрлись в его потолок памяти, и он минутами не отвечал никому.
_TRACES_IN_FLIGHT = 2


class ParserClient:
    def __init__(
        self,
        base_url: str,
        client: httpx.AsyncClient | None = None,
        *,
        timeout: float | None = None,
        api_key: str = "",
    ) -> None:
        self._base = base_url.rstrip("/")
        self._gateway = GatewayAuth(api_key)
        seconds = field_default("parser_timeout_sec") if timeout is None else timeout
        self._timeout = float(seconds)
        self._client = client or httpx.AsyncClient(timeout=httpx.Timeout(self._timeout))
        self._owns_client = client is None
        self._bodies: dict[str, tuple[Any, str]] = {}
        self._trace_gate = asyncio.Semaphore(_TRACES_IN_FLIGHT)

    async def aclose(self) -> None:
        if self._owns_client:
            await self._client.aclose()

    async def _request(
        self, method: str, url: str, *, headers: dict[str, str] | None = None, **kwargs: Any,
    ) -> httpx.Response:
        try:
            return await self._client.request(
                method,
                url,
                headers={**(headers or {}), **self._gateway.headers()},
                follow_redirects=False,
                **kwargs,
            )
        except httpx.TransportError as exc:
            # Тип сетевого сбоя нужен вызывающим, текст исходит от HTTP-клиента/прокси.
            raise type(exc)(self._gateway.redact(str(exc))) from None

    async def ready(self) -> bool:
        response = await self._request("GET", f"{self._base}/readyz")
        return response.status_code == 200

    async def list_jobs(
        self,
        *,
        status: str | None = None,
        q: str | None = None,
    ) -> list[dict[str, Any]]:
        params: list[tuple[str, str]] = []
        if status:
            params.append(("status", status))
        if q:
            params.append(("q", q))
        body, _etag = await self._get("/v1/context-jobs", params)
        if not isinstance(body, list):
            raise ParserError(502, "bad_jobs")
        return body

    async def create_job(self, filename: str, data: bytes) -> dict[str, Any]:
        """Загрузить книгу: ``POST /v1/context-jobs``. Повтор того же файла даёт тот же job_id."""
        response = await self._request(
            "POST", f"{self._base}/v1/context-jobs", files={"file": (filename, data)}
        )
        try:
            self._raise_for_status(response)
        except ParserError as exc:
            logger.warning(
                "parser create_job name=%r size=%d status=%s code=%s",
                filename,
                len(data),
                exc.status,
                exc.code or "-",
            )
            raise
        body = response.json()
        if not isinstance(body, dict) or not isinstance(body.get("job_id"), str):
            raise ParserError(502, "bad_job")
        logger.info(
            "parser create_job name=%r size=%d status=%s job_id=%s job_status=%s",
            filename,
            len(data),
            response.status_code,
            body["job_id"],
            body.get("status"),
        )
        return body

    async def get_job(self, job_id: str) -> dict[str, Any]:
        """Статус одной джобы. Не кешируется: статус меняется."""
        started = time.monotonic()
        path = f"/v1/context-jobs/{job_id}"
        response = await self._request("GET", f"{self._base}{path}")
        try:
            self._raise_for_status(response)
        except ParserError as exc:
            logger.info(
                "parser call method=GET path=%s status=%s ms=%d attempt=1",
                path,
                exc.status,
                int((time.monotonic() - started) * 1000),
            )
            raise
        body = response.json()
        logger.info(
            "parser call method=GET path=%s status=%s ms=%d attempt=1",
            path,
            response.status_code,
            int((time.monotonic() - started) * 1000),
        )
        if not isinstance(body, dict):
            raise ParserError(502, "bad_job")
        return body

    async def iter_job_events(
        self, job_id: str, *, deadline: float, last_event_id: str = ""
    ) -> AsyncIterator[tuple[str, str]]:
        """SSE джобы, если парсер его отдаёт. Иначе вызывающий опрашивает ``get_job``.

        Обрыв возобновляется с ``Last-Event-ID``. Чтение не длиннее ``deadline``.
        """
        from finance_context_agent.pending_op import follow_sse, is_event_stream

        async def open_stream(last_id: str) -> AsyncIterator[str]:
            headers = self._gateway.headers()
            if last_id:
                headers["Last-Event-ID"] = last_id
            url = f"{self._base}/v1/context-jobs/{job_id}/events"
            async with self._client.stream(
                "GET", url, headers=headers, follow_redirects=False,
            ) as response:
                if not response.is_success or not is_event_stream(
                    response.headers.get("content-type", ""),
                ):
                    return
                async for line in response.aiter_lines():
                    yield line

        async with aclosing(follow_sse(open_stream, deadline, last_event_id)) as events:
            async for item in events:
                yield item

    async def get_summary(self, job_id: str) -> tuple[dict[str, Any], str]:
        body, etag = await self._get(f"/v1/context-jobs/{job_id}/summary", [])
        return body, etag

    async def get_context(self, job_id: str) -> dict[str, Any]:
        """Whole context document. Too large to keep in the slice cache."""
        return await self._document(job_id, "context")

    async def get_graph(self, job_id: str) -> dict[str, Any]:
        return await self._document(job_id, "graph")

    async def _document(self, job_id: str, kind: str) -> dict[str, Any]:
        url = f"{self._base}/v1/context-jobs/{job_id}/{kind}.json"
        response = await self._request("GET", url)
        self._raise_for_status(response)
        body = await asyncio.to_thread(response.json)
        if not isinstance(body, dict):
            raise ParserError(502, f"bad_{kind}")
        return body

    async def head_catalog_etag(self, job_id: str) -> str:
        url = self._full(f"/v1/context-jobs/{job_id}/catalog", [("limit", "1")])
        response = await self._request("HEAD", url)
        self._raise_for_status(response)
        etag = response.headers.get("etag") or ""
        return etag

    async def get_axes(self, job_id: str) -> tuple[dict[str, Any], str]:
        """Axes and total. The single returned row is not a search result."""
        body, etag = await self._get(
            f"/v1/context-jobs/{job_id}/catalog",
            [("limit", "1")],
        )
        return body, etag

    async def search_rows(self, job_id: str, q: str, *, limit: int = 8) -> dict[str, Any]:
        body, _etag = await self._get(
            f"/v1/context-jobs/{job_id}/catalog",
            [("q", q), ("limit", str(limit))],
        )
        return body

    async def list_rows(self, job_id: str) -> list[dict[str, Any]]:
        """Every labeled catalog row, under one timeout for all pages."""
        try:
            async with asyncio.timeout(self._timeout):
                return await self._list_rows(job_id)
        except (TimeoutError, httpx.TimeoutException):
            raise ParserError(504, "catalog_timeout") from None

    async def _list_rows(self, job_id: str) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        offset = 0
        expected_total: int | None = None
        for _page in range(_CATALOG_PAGES):
            body, _etag = await self._get(
                f"/v1/context-jobs/{job_id}/catalog",
                [("limit", str(_CATALOG_PAGE)), ("offset", str(offset))],
            )
            if not isinstance(body, dict):
                raise ParserError(502, "bad_catalog")
            page = body.get("rows")
            if not isinstance(page, list):
                raise ParserError(502, "bad_catalog")
            for row in page:
                if not isinstance(row, dict):
                    continue
                label = str(row.get("label") or "").strip()
                if not label:
                    continue
                compact = compact_row(row)
                compact.pop("concept_id", None)
                rows.append(compact)
            total = body.get("total")
            offset += len(page)
            if isinstance(total, int) and not isinstance(total, bool):
                if expected_total is not None and total != expected_total:
                    raise ParserError(502, "bad_catalog")
                expected_total = total
            if expected_total is not None:
                if offset == expected_total:
                    return rows
                if not page or offset > expected_total:
                    raise ParserError(502, "bad_catalog")
            elif len(page) < _CATALOG_PAGE:
                return rows
        raise ParserError(502, "bad_catalog")

    async def get_observations(
        self,
        job_id: str,
        *,
        row_key: str,
        period_ids: list[str] | None = None,
        precedent_depth: int = 0,
        limit: int = 24,
    ) -> dict[str, Any]:
        params: list[tuple[str, str]] = [
            ("row_key", row_key),
            ("precedent_depth", str(precedent_depth)),
            ("limit", str(limit)),
        ]
        for period_id in period_ids or []:
            params.append(("period_id", period_id))
        body, _etag = await self._get(f"/v1/context-jobs/{job_id}/observations", params)
        return body

    async def trace(
        self, job_id: str, origin: str, *, direction: str, depth: int = 2, keep: bool = True
    ) -> dict[str, Any]:
        """Трасса графа: ``precedents`` — из чего считается строка, ``dependents`` — что её читает.

        Контракт: ``finance_context/graph/trace.py`` парсера. Другое направление парсер молча
        заменил бы на ``precedents``, поэтому проверяем его здесь, а не по ответу.
        """
        if direction not in TRACE_DIRECTIONS:
            raise ValueError(f"unknown trace direction: {direction}")
        path = f"/v1/context-jobs/{job_id}/graph/trace"
        params = [("from", origin), ("direction", direction), ("depth", str(depth))]
        async with self._trace_gate:
            if keep:
                body, _etag = await self._get(path, params)
                return body
            # Дочитывание тысяч ячеек: тело не кладём в кэш, он растёт без предела.
            response = await self._request("GET", self._full(path, params))
            self._raise_for_status(response)
            return response.json()

    def remembers(self, path: str, params: list[tuple[str, str]]) -> bool:
        return self._full(path, params) in self._bodies

    async def _get(self, path: str, params: list[tuple[str, str]]) -> tuple[Any, str]:
        url = self._full(path, params)
        # A concurrent 200 can replace this URL while we await our own 304.
        cached = self._bodies.get(url)
        etag = cached[1] if cached else ""
        headers = {"If-None-Match": etag} if etag else {}
        response = await self._request("GET", url, headers=headers)
        if response.status_code == 304:
            if (
                cached is None
                or not etag
                or response.request.headers.get("if-none-match") != etag
                or response.headers.get("etag", etag) != etag
            ):
                raise ParserError(502, "bad_not_modified")
            return cached
        self._raise_for_status(response)
        result = response.json(), response.headers.get("etag") or ""
        self._bodies[url] = result
        return result

    def _full(self, path: str, params: list[tuple[str, str]]) -> str:
        query = urlencode(params)
        if not query:
            return f"{self._base}{path}"
        return f"{self._base}{path}?{query}"

    def _raise_for_status(self, response: httpx.Response) -> None:
        if response.is_success:
            return
        code = "parser_error"
        try:
            payload = response.json()
        except ValueError:
            payload = None
        if isinstance(payload, dict) and isinstance(payload.get("error"), str):
            code = self._gateway.redact(payload["error"])
        raise ParserError(response.status_code, code)
