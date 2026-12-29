"""One async reader per access scope, assignment and trusted FCB route."""

from __future__ import annotations

import hashlib
import re
import time
from collections import OrderedDict
from collections.abc import Callable
from contextlib import AbstractAsyncContextManager
from dataclasses import dataclass
from typing import Protocol, Self

import httpx
from pydantic import TypeAdapter

from .reading import Assignment, Reading, Route
from .schema import Coverage, Limit, PositionQuery, Query, Response, parse

_HEADER = "FCB-Publication"
_LIMIT = TypeAdapter(Limit)


class Registry(Protocol):
    """The store owns reservation/fencing and must check live rights and dependency TTLs."""

    def reserve(self, route: Route, parent: int) -> AbstractAsyncContextManager[None]: ...

    async def commit(self, assignment: Assignment, parent: int) -> bool: ...

    async def allowed(self, route: Route, assignment: Assignment | None) -> bool: ...


class PublicationUnavailable(RuntimeError):
    """Abort the dependent read. Never reopen implicitly."""


def _publication(response: httpx.Response) -> str:
    values = response.headers.get_list(_HEADER)
    if len(values) != 1 or "," in values[0] or not re.fullmatch(r"[!-~]+", values[0]):
        raise PublicationUnavailable("missing or ambiguous publication")
    return values[0]


def _etag(response: httpx.Response) -> str | None:
    values = response.headers.get_list("etag")
    if len(values) == 1 and re.fullmatch(r'(?:W/)?"[!#-~]*"', values[0]):
        return values[0]
    return None


def _status(response: httpx.Response) -> None:
    if response.status_code in {401, 403}:
        raise PermissionError("book unavailable")
    if response.status_code not in {200, 304}:
        raise PublicationUnavailable(f"FCB read failed ({response.status_code})")


async def _check(
    registry: Registry, route: Route, pin: Assignment | None, now: Callable[[], float],
) -> None:
    if now() >= route.expires_at or not await registry.allowed(route, pin):
        raise PermissionError("book unavailable")
    if now() >= route.expires_at:
        raise PermissionError("book expired")


@dataclass(frozen=True)
class _Entry:
    etag: str
    page: Response


@dataclass
class _Traversal:
    # At most one unconditional retry, across all pages.
    retried: bool = False


class PinnedPositions:
    """No global cache. A restored reader has an empty cache and never acquires another P."""

    def __init__(
        self, http: httpx.AsyncClient, registry: Registry, assignment: Assignment,
        *, now: Callable[[], float] = time.time,
    ) -> None:
        self._http = http
        self._base_url = http.base_url
        self._registry = registry
        self._pin = assignment
        self._now = now
        self._cache: OrderedDict[bytes, _Entry] = OrderedDict()
        self._producer: str | None = None
        self._selections: dict[Query, tuple[str, Coverage]] = {}
        self._seen: dict[str, bytes] = {}
        self._addresses: dict[tuple[str, str], str] = {}

    @classmethod
    async def open(
        cls, http: httpx.AsyncClient, registry: Registry, route: Route, *, parent: int,
        now: Callable[[], float] = time.time,
    ) -> Self:
        """New opening only. Reservation cleanup and compare-and-set belong to the store."""
        await _check(registry, route, None, now)
        async with registry.reserve(route, parent):
            await _check(registry, route, None, now)
            request = http.build_request("HEAD", f"/v1/context-jobs/{route.job_id}/catalog")
            request.headers.pop("If-None-Match", None)
            request.headers.pop(_HEADER, None)
            response = await http.send(request, follow_redirects=False)
            _status(response)
            if response.status_code != 200:
                raise PublicationUnavailable("unconditional HEAD required")
            pin = Assignment(
                route=route, publication_id=_publication(response), revision=parent + 1,
            )
            await _check(registry, route, None, now)
            if not await registry.commit(pin, parent):
                raise PublicationUnavailable("assignment lost")
        await _check(registry, route, pin, now)
        return cls(http, registry, pin, now=now)

    @property
    def assignment(self) -> Assignment:
        return self._pin

    async def authorize(self) -> None:
        await _check(self._registry, self._pin.route, self._pin, self._now)
        if self._http.base_url != self._base_url:
            raise PublicationUnavailable("trusted route changed")

    async def _page(
        self, query: Query, offset: int, limit: int, traversal: _Traversal,
        updates: dict[bytes, tuple[_Entry | None, _Entry | None]],
    ) -> Response:
        pin = self._pin
        params = {
            "schema_version": "positions-1", **query.model_dump(exclude_none=True),
            "offset": offset, "limit": limit,
        }
        path = f"/v1/context-jobs/{pin.route.job_id}/positions"
        retry = False
        while True:
            await self.authorize()
            request = self._http.build_request(
                "GET", path, params=params, headers={_HEADER: pin.publication_id},
            )
            if request.url.params != httpx.QueryParams(params):
                raise ValueError("unexpected default query parameters")
            request.headers.pop("If-None-Match", None)
            # URL includes profile, selector and window. Scope and P are fixed per reader.
            key = hashlib.sha256(repr((request.url, request.headers.raw)).encode()).digest()
            snapshot = self._cache.get(key)
            if snapshot is not None and not retry:
                request.headers["If-None-Match"] = snapshot.etag
            response = await self._http.send(request, follow_redirects=False)
            _status(response)
            if _publication(response) != pin.publication_id:
                raise PublicationUnavailable("publication changed")
            await self.authorize()
            etag = _etag(response)
            if response.status_code == 200:
                page = parse(Response, response.content)
                updates[key] = snapshot, _Entry(etag, page) if etag else None
                return page
            if not retry and snapshot is not None and etag == snapshot.etag:
                # Never look up the body again here. A concurrent 200 may have replaced it.
                return snapshot.page
            if traversal.retried:
                raise PublicationUnavailable("unusable conditional response")
            retry = traversal.retried = True

    async def read(
        self, query: Query, *, limit: int = 48,
        expected_slots: frozenset[tuple[str, int]] = frozenset(),
    ) -> Reading:
        limit = _LIMIT.validate_python(limit)
        updates = {}
        traversal = _Traversal()
        positions = []
        first = None
        while True:
            offset = len(positions)
            doc = await self._page(query, offset, limit, traversal, updates)
            window = doc.page
            pub = doc.publication
            if (
                pub.publication_id != self._pin.publication_id
                or pub.job_id != self._pin.route.job_id
                or pub.source_sha256 != self._pin.route.source_sha256
            ):
                raise PublicationUnavailable("inconsistent publication")
            if doc.selection != query or (window.offset, window.limit) != (offset, limit):
                raise ValueError("unexpected filter or window")
            if isinstance(query, PositionQuery) and window.total > 1:
                raise ValueError("ambiguous position")
            if first is None:
                first = doc
            if (
                pub != first.publication or doc.coverage != first.coverage
                or window.total != first.page.total
                or window.members_sha256 != first.page.members_sha256
            ):
                raise ValueError("inconsistent pages")
            if len(doc.positions) != min(limit, window.total - offset):
                raise ValueError("incomplete page")
            positions.extend(doc.positions)
            next_offset = len(positions) if len(positions) < window.total else None
            if window.next_offset != next_offset:
                raise ValueError("unexpected continuation")
            if next_offset is None:
                break
        reading = Reading(
            schema_version=first.schema_version, assignment=self._pin, publication=pub,
            coverage=first.coverage, selection=query, positions=tuple(positions),
            members_sha256=first.page.members_sha256,
        )
        reading.check_slots(expected_slots)
        await self.authorize()
        # No awaits between validating the prior observations and committing a successful read.
        self._remember(reading)
        for key, (before, after) in updates.items():
            if self._cache.get(key) is not before:
                continue
            self._cache.pop(key, None)
            if after is not None:
                self._cache[key] = after
            if len(self._cache) > 64:
                self._cache.popitem(last=False)
        return reading

    def _remember(self, reading: Reading) -> None:
        if self._producer is not None and self._producer != reading.publication.producer_version:
            raise PublicationUnavailable("producer changed")
        selection = reading.selection
        members = reading.members_sha256, reading.coverage
        if self._selections.get(selection, members) != members:
            raise PublicationUnavailable("selection changed")
        if isinstance(selection, PositionQuery) and not reading.positions:
            if selection.position_id in self._seen:
                raise PublicationUnavailable("saved position unavailable")
        digests = {}
        addresses = {}
        for point in reading.positions:
            address, key = (point.sheet, point.cell), point.position_id
            digest = hashlib.sha256(point.identity().encode()).digest()
            if self._addresses.get(address, key) != key or self._seen.get(key, digest) != digest:
                raise PublicationUnavailable("position changed")
            digests[key] = digest
            addresses[address] = key
        self._producer = reading.publication.producer_version
        self._selections[selection] = members
        self._seen.update(digests)
        self._addresses.update(addresses)
