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

from .reading import Assignment, Reading, Route, matches
from .schema import Coverage, Decision, Limit, Position, PositionQuery, Query, Response, parse

_HEADER = "FCB-Publication"
_LIMIT = TypeAdapter(Limit)


class Registry(Protocol):
    """The store owns reservation/fencing and must check live rights and dependency TTLs."""

    def reserve(self, route: Route, parent: int) -> AbstractAsyncContextManager[None]: ...

    async def commit(self, assignment: Assignment, parent: int) -> bool: ...

    async def bind_producer(self, expected: Assignment, bound: Assignment) -> bool:
        """Atomically fill the first producer on the live assignment, or match that exact result."""
        ...

    async def allowed(self, route: Route, assignment: Assignment | None) -> bool: ...


class PublicationUnavailable(RuntimeError):
    """Abort the dependent read. Never reopen implicitly."""


def _endpoint(http: httpx.AsyncClient) -> str:
    return hashlib.sha256(str(http.base_url).encode()).hexdigest()


def _check_route(http: httpx.AsyncClient, expected: str) -> None:
    if _endpoint(http) != expected:
        raise PublicationUnavailable("trusted route changed")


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


@dataclass(frozen=True)
class _Observation:
    digest: bytes
    # Only the filter keys are needed after the cached page is evicted.
    keys: tuple[tuple[Decision[str], Decision[str]], ...]

    @classmethod
    def capture(cls, point: Position) -> Self:
        return cls(
            hashlib.sha256(point.identity().encode()).digest(),
            tuple((b.row_key, b.period_id) for b in point.bindings),
        )


def _check_excluded(
    query: Query, known: dict[str, _Observation], included: set[str],
) -> None:
    """A complete selection can omit only proven non-matches."""
    if isinstance(query, PositionQuery):
        if query.position_id in known and query.position_id not in included:
            raise PublicationUnavailable("saved position unavailable")
        return
    for key, point in known.items():
        if key not in included and any(matches(query, *pair) is not False for pair in point.keys):
            raise PublicationUnavailable("inconsistent complete selection")


class PinnedPositions:
    """No global cache. A restored reader has an empty cache and never acquires another P."""

    def __init__(
        self, http: httpx.AsyncClient, registry: Registry, assignment: Assignment,
        *, now: Callable[[], float] = time.time,
    ) -> None:
        self._http = http
        self._registry = registry
        self._pin = assignment
        self._now = now
        self._cache: OrderedDict[bytes, _Entry] = OrderedDict()
        self._selections: dict[Query, tuple[str, Coverage]] = {}
        self._seen: dict[str, _Observation] = {}
        self._addresses: dict[tuple[str, str], str] = {}

    @classmethod
    async def open(
        cls, http: httpx.AsyncClient, registry: Registry, route: Route, *, parent: int,
        now: Callable[[], float] = time.time,
    ) -> Self:
        """New opening only. Reservation cleanup and compare-and-set belong to the store."""
        endpoint = _endpoint(http)
        await _check(registry, route, None, now)
        async with registry.reserve(route, parent):
            await _check(registry, route, None, now)
            _check_route(http, endpoint)
            request = http.build_request("HEAD", f"/v1/context-jobs/{route.job_id}/catalog")
            request.headers.pop("If-None-Match", None)
            request.headers.pop(_HEADER, None)
            response = await http.send(request, follow_redirects=False)
            _status(response)
            if response.status_code != 200:
                raise PublicationUnavailable("unconditional HEAD required")
            pin = Assignment(
                route=route, publication_id=_publication(response), revision=parent + 1,
                endpoint_sha256=endpoint, schema_version="positions-1", producer_version=None,
            )
            await _check(registry, route, None, now)
            _check_route(http, endpoint)
            if not await registry.commit(pin, parent):
                raise PublicationUnavailable("assignment lost")
        await _check(registry, route, pin, now)
        _check_route(http, endpoint)
        return cls(http, registry, pin, now=now)

    @property
    def assignment(self) -> Assignment:
        return self._pin

    @property
    def historical(self) -> bool:
        return getattr(self._registry, "historical", False)

    async def authorize(self) -> None:
        await _check(self._registry, self._pin.route, self._pin, self._now)
        _check_route(self._http, self._pin.endpoint_sha256)

    async def authorize_open(self) -> None:
        """Historical receipts allow rereading, never activation as a new root."""
        if self.historical:
            raise PublicationUnavailable("historical publication cannot be activated")
        await self.authorize()

    async def superseded(self, parent: Assignment) -> tuple[tuple[Assignment, str], ...]:
        """Only the active registry may attest intermediate, explicitly replaced pins."""
        await self.authorize_open()
        pin = self.assignment
        recover = getattr(self._registry, "superseded", None)
        if (recover is None or parent.route != pin.route
                or parent.endpoint_sha256 != pin.endpoint_sha256
                or pin.revision <= parent.revision + 1):
            raise PublicationUnavailable("no confirmed refresh chain")
        receipts = await recover(parent, pin)
        if (len(receipts) != pin.revision - parent.revision - 1
                or len({key for _, key in receipts}) != len(receipts)):
            raise PublicationUnavailable("incomplete refresh chain")
        for index, (item, key) in enumerate(receipts, parent.revision + 1):
            if (item.revision != index or item.route != pin.route
                    or item.endpoint_sha256 != pin.endpoint_sha256
                    or not re.fullmatch(r"[a-f0-9]{64}", key)):
                raise PublicationUnavailable("invalid refresh receipt")
        await self.authorize_open()
        return receipts

    async def _page(
        self, query: Query, offset: int, limit: int, traversal: _Traversal,
        updates: dict[bytes, tuple[_Entry | None, _Entry | None]],
    ) -> Response:
        pin = self._pin
        params = {
            "schema_version": pin.schema_version, **query.model_dump(exclude_none=True),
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
        expected_position: Position | None = None,
    ) -> Reading:
        """When recovering a display, compare the saved position before publishing any state."""
        if expected_position is not None and (
            not isinstance(query, PositionQuery)
            or expected_position.position_id != query.position_id
        ):
            raise ValueError("wrong recovery target")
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
        if self._pin.producer_version not in (None, pub.producer_version):
            raise PublicationUnavailable("producer changed")
        bound = self._pin.model_copy(update={"producer_version": pub.producer_version})
        reading = Reading(
            schema_version=first.schema_version, assignment=bound, publication=pub,
            coverage=first.coverage, selection=query, positions=tuple(positions),
            members_sha256=first.page.members_sha256,
        )
        reading.check_slots(expected_slots)
        if expected_position is not None:
            if not reading.positions:
                raise PublicationUnavailable("saved position unavailable")
            if reading.positions[0].identity() != expected_position.identity():
                raise PublicationUnavailable("saved evidence changed")
        await self._bind(bound)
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

    async def _bind(self, bound: Assignment) -> None:
        if self._pin.producer_version is None:
            await self.authorize()
            # A concurrent traversal may already have filled the producer during authorization.
            if self._pin.producer_version is None:
                if not await self._registry.bind_producer(self._pin, bound):
                    raise PublicationUnavailable("assignment or producer changed")
                self._pin = bound
        if self._pin != bound:
            raise PublicationUnavailable("producer changed")

    def _remember(self, reading: Reading) -> None:
        selection = reading.selection
        members = reading.members_sha256, reading.coverage
        if self._selections.get(selection, members) != members:
            raise PublicationUnavailable("selection changed")
        if reading.coverage.state == "complete":
            _check_excluded(selection, self._seen, {p.position_id for p in reading.positions})
        unseen = {}
        addresses = {}
        for point in reading.positions:
            address, key = (point.sheet, point.cell), point.position_id
            observed = _Observation.capture(point)
            if (
                self._addresses.get(address, key) != key
                or self._seen.get(key, observed) != observed
            ):
                raise PublicationUnavailable("position changed")
            if key not in self._seen:
                unseen[key] = observed
            addresses[address] = key
        # Conversely, a newly discovered point was absent from every earlier traversal.
        if unseen:
            for previous, (_, coverage) in self._selections.items():
                if coverage.state == "complete":
                    _check_excluded(previous, unseen, set())
        self._selections[selection] = members
        self._seen.update(unseen)
        self._addresses.update(addresses)
