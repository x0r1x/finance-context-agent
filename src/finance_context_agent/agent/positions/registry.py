"""Redis publication assignments for the positions reader. No implicit opening on a cache miss."""

from __future__ import annotations

import asyncio
import hashlib
import json
import secrets
import time
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import asynccontextmanager
from contextvars import ContextVar
from dataclasses import dataclass

import httpx
from pydantic import StrictBool, ValidationError
from redis.asyncio import Redis

from finance_context_agent.agent.domain import Name, Record

from .reading import Assignment, Route
from .schema import Digest, Index
from .transport import PinnedPositions, PublicationUnavailable, _check_route


class Grant(Record):
    """Live authority for this scope and, if supplied, this exact publication.

    The source must resolve the authenticated principal and route independently, returning
    None on revocation or missing dependencies. expires_at is the earliest exclusive UTC
    limit of the rights and required objects (including any result about to be replayed).
    Only an explicitly new branch may initialize. A missing Redis key is never that signal.
    """

    route: Route
    endpoint_sha256: Digest
    expires_at: Index
    can_initialize: StrictBool = False
    producer_version: Name | None = None


type Source = Callable[[Route, Assignment | None], Awaitable[Grant | None]]


class _Confirmation(Record):
    """The exact predecessor supplied to refresh, before any GET of the new edition."""

    request: Digest
    link: Digest

    @classmethod
    def create(cls, parent: Assignment, publication_id: str, request: str) -> _Confirmation:
        data = json.dumps((parent.model_dump_json(), publication_id, request)).encode()
        return cls(request=request, link=hashlib.sha256(data).hexdigest())


class _Stored(Record):
    pin: Assignment
    expires_at: Index
    # The HEAD contract does not itself identify a producer. Keep the trusted constraint
    # even when a later grant does not repeat it, until a valid traversal fills the pin.
    expected_producer: Name | None
    confirmation: _Confirmation | None = None

    def encoded(self) -> str:
        # Preserve the exact CAS bytes of records written before confirmations existed.
        return self.model_dump_json(exclude={"confirmation"} if self.confirmation is None else None)

    def deadline(self, grant: Grant) -> int:
        return min(self.expires_at, self.pin.route.expires_at, grant.expires_at)

    def accepts(self, grant: Grant, bind: Assignment | None = None) -> bool:
        return self.expected_producer is None or (
            grant.producer_version in (None, self.expected_producer)
            and (bind or self.pin).producer_version in (None, self.expected_producer)
        )


@dataclass(frozen=True)
class _Change:
    parent: Assignment
    publication_id: str
    receipt: str


@dataclass(frozen=True)
class _Lease:
    owner: asyncio.Task
    route: Route
    parent: int
    token: str


def _prefix(route: Route) -> str:
    # Repointing the publisher/session, job or endpoint must not create a fresh slot.
    scope = route.client, route.user_id, route.thread, route.branch, route.book_id
    digest = hashlib.sha256(json.dumps(scope).encode()).hexdigest()
    return f"fca:positions:{{{digest}}}:"


def _text(raw: str | bytes | None) -> str | None:
    return raw.decode() if isinstance(raw, bytes) else raw


# A non-expiring revision fence and hashed request identities survive expiry of the
# sensitive records. Each record has its own absolute expiry, never refreshed on reads.
_RELEASE = """
if redis.call('GET', KEYS[1]) == ARGV[1] then return redis.call('DEL', KEYS[1]) end
return 0
"""

_PUBLISH = """
local head = redis.call('HGET', KEYS[1], 'revision')
local now = tonumber(redis.call('TIME')[1])
if redis.call('GET', KEYS[2]) ~= ARGV[1]
    or (head or '0') ~= ARGV[2]
    or redis.call('EXISTS', KEYS[3]) ~= 0
    or now >= tonumber(ARGV[4])
    then return 0 end
if head then
    if redis.call('GET', KEYS[4]) ~= ARGV[6]
        or now >= tonumber(ARGV[8])
        or redis.call('HEXISTS', KEYS[1], ARGV[7]) ~= 0 then return 0 end
elseif redis.call('EXISTS', KEYS[1]) ~= 0 then return 0 end
redis.call('SET', KEYS[3], ARGV[5], 'EXAT', ARGV[4])
redis.call('HSET', KEYS[1], 'revision', ARGV[3])
if head then redis.call('HSET', KEYS[1], ARGV[7], ARGV[3]) end
return 1
"""

# Check the same bytes that were authenticated. A concurrent refresh or expiration between
# looking up the grant and returning a record invalidates the operation.
_MATCH = """
local head = redis.call('HGET', KEYS[1], 'revision')
local historical = ARGV[5] == 'archive' and tonumber(head) and tonumber(head) > tonumber(ARGV[1])
if (head ~= ARGV[1] and not historical)
    or tonumber(redis.call('TIME')[1]) >= tonumber(ARGV[2]) then return 0 end
local stored = redis.call('GET', KEYS[2])
if stored ~= ARGV[3] then return 0 end
if ARGV[4] ~= '' then redis.call('SET', KEYS[2], ARGV[4], 'KEEPTTL') end
return 1
"""


class RedisRegistry:
    """Use one registry for an authenticated request context. Redis is shared across workers.

    Use PinnedPositions.open(..., parent=0) only for initial assignment, load for restart
    and refresh only after confirmation. Re-authorize before revealing a saved result.
    No HSET or SET from another writer is part of this protocol.
    """

    def __init__(self, redis: Redis, source: Source, *, lease_ms: int = 30_000) -> None:
        if type(lease_ms) is not int or lease_ms <= 0:
            raise ValueError("invalid reservation lifetime")
        self._redis = redis
        self._source = source
        self._lease_ms = lease_ms
        self._lease: ContextVar[_Lease | None] = ContextVar("positions_lease", default=None)
        self._change: _Change | None = None
        self._archive: Assignment | None = None

    @property
    def historical(self) -> bool:
        """This reader is for a prior result, never for starting an active scenario."""
        return self._archive is not None

    async def _grant(self, route: Route, pin: Assignment | None) -> Grant | None:
        if pin is not None and pin.route != route:
            return None
        grant = await self._source(route, pin)
        if grant is None or grant.route != route:
            return None
        if time.time() >= min(route.expires_at, grant.expires_at):
            return None
        if pin is not None and (
            grant.endpoint_sha256 != pin.endpoint_sha256 or (
                pin.producer_version is not None
                and grant.producer_version not in (None, pin.producer_version)
            )
        ):
            return None
        return grant

    async def _read(self, route: Route, revision: int) -> _Stored:
        if type(revision) is not int or revision < 1:
            raise PublicationUnavailable("invalid assignment revision")
        raw = await self._redis.get(_prefix(route) + str(revision))
        if raw is None:
            raise PublicationUnavailable("assignment unavailable")
        try:
            stored = _Stored.model_validate_json(raw, strict=True)
        except ValidationError:
            raise PublicationUnavailable("invalid assignment") from None
        if time.time() >= stored.expires_at:
            raise PublicationUnavailable("assignment expired")
        if stored.pin.route != route or stored.pin.revision != revision:
            raise PublicationUnavailable("assignment mismatch")
        return stored

    async def _match(
        self, stored: _Stored, grant: Grant, *, bind: Assignment | None = None,
    ) -> bool:
        pin = stored.pin
        if self._archive is not None and self._archive != pin:
            return False
        prefix = _prefix(pin.route)
        if not stored.accepts(grant, bind):
            return False
        update = stored.model_copy(update={"pin": bind}) if bind is not None else None
        deadline = stored.deadline(grant)
        matched = await self._redis.eval(
            _MATCH, 2, prefix + "head", prefix + str(pin.revision),
            pin.revision, deadline, stored.encoded(),
            update.encoded() if update else "", "archive" if self.historical else "active",
        )
        # Redis evaluated the request before the reply crossed the network.
        return bool(matched) and time.time() < deadline

    async def _valid_until(self, route: Route, assignment: Assignment) -> int | None:
        if self.historical and assignment != self._archive:
            return None
        try:
            stored = await self._read(route, assignment.revision)
        except PublicationUnavailable:
            return None
        if stored.pin != assignment:
            return None
        grant = await self._grant(route, assignment)
        if grant is None or not await self._match(stored, grant):
            return None
        return stored.deadline(grant)

    async def allowed(self, route: Route, assignment: Assignment | None) -> bool:
        if assignment is None:
            return not self.historical and await self._grant(route, None) is not None
        return await self._valid_until(route, assignment) is not None

    async def load(self, route: Route, *, revision: int) -> Assignment:
        """Resume the exact active revision or fail. There is no HEAD on this path."""
        if self.historical:
            raise PermissionError("historical reader")
        stored = await self._read(route, revision)
        grant = await self._grant(route, stored.pin)
        if grant is None or not await self._match(stored, grant):
            raise PermissionError("assignment unavailable")
        return stored.pin

    @asynccontextmanager
    async def reserve(self, route: Route, parent: int) -> AsyncIterator[None]:
        change = self._change
        task = asyncio.current_task()
        if (
            task is None or self.historical or self._lease.get() is not None
            or type(parent) is not int or parent != (change.parent.revision if change else 0)
        ):
            raise PublicationUnavailable("explicit transition required")
        grant = await self._grant(route, None)
        if grant is None or (not change and not grant.can_initialize):
            raise PermissionError("opening unavailable")
        prefix = _prefix(route)
        key = prefix + "lease"
        lease = _Lease(task, route, parent, secrets.token_hex(24))
        if not await self._redis.set(key, lease.token, nx=True, px=self._lease_ms):
            raise PublicationUnavailable("assignment reserved")
        token = self._lease.set(lease)
        try:
            head = _text(await self._redis.hget(prefix + "head", "revision"))
            if head != (str(parent) if parent else None) or await self._redis.exists(
                prefix + str(parent + 1)
            ):
                raise PublicationUnavailable("stale parent")
            if change and await self.load(route, revision=parent) != change.parent:
                raise PublicationUnavailable("parent changed")
            yield
        finally:
            self._lease.reset(token)
            await self._redis.eval(_RELEASE, 1, key, lease.token)

    async def commit(self, assignment: Assignment, parent: int) -> bool:
        lease = self._lease.get()
        route = assignment.route
        if (
            lease is None or lease.owner is not asyncio.current_task() or lease.route != route
            or type(parent) is not int or lease.parent != parent
            or assignment.revision != parent + 1 or assignment.producer_version is not None
        ):
            return False
        change = self._change
        previous = ""
        previous_deadline = route.expires_at
        if change is not None:
            if assignment.publication_id != change.publication_id:
                return False
            prior = await self._read(route, parent)
            if prior.pin != change.parent:
                return False
            previous_grant = await self._grant(route, prior.pin)
            if previous_grant is None:
                return False
            previous = prior.encoded()
            previous_deadline = min(previous_grant.expires_at, prior.expires_at)
        grant = await self._grant(route, assignment)
        if grant is None or (not change and not grant.can_initialize):
            return False
        stored = _Stored(
            pin=assignment, expected_producer=grant.producer_version,
            expires_at=min(grant.expires_at, route.expires_at),
            confirmation=_Confirmation.create(
                change.parent, change.publication_id, change.receipt,
            ) if change else None,
        )
        prefix = _prefix(route)
        return bool(await self._redis.eval(
            _PUBLISH, 4, prefix + "head", prefix + "lease", prefix + str(assignment.revision),
            prefix + str(parent), lease.token, parent, assignment.revision,
            stored.expires_at, stored.encoded(), previous,
            change.receipt if change else "", previous_deadline,
        ))

    async def bind_producer(self, expected: Assignment, bound: Assignment) -> bool:
        if (
            self.historical or expected.producer_version is not None
            or bound.producer_version is None
            or bound.model_copy(update={"producer_version": None}) != expected
        ):
            return False
        stored = await self._read(expected.route, expected.revision)
        if stored.pin not in (expected, bound):
            return False
        grant = await self._grant(bound.route, bound)
        if grant is None:
            return False
        if await self._match(stored, grant, bind=bound):
            return True
        # A simultaneous first traversal is benign only for the exact same bound version.
        return await self.allowed(bound.route, bound)

    def _for_history(self, expected: Assignment) -> RedisRegistry:
        archive = RedisRegistry(self._redis, self._source)
        archive._archive = expected
        return archive

    async def history(self, http: httpx.AsyncClient, expected: Assignment) -> PinnedPositions:
        """Read a known historical pin without restoring it as the active assignment."""
        if expected.producer_version is None:
            raise PublicationUnavailable("no verified traversal")
        reader = PinnedPositions(http, self._for_history(expected), expected)
        await reader.authorize()
        return reader

    async def superseded(
        self, parent: Assignment, current: Assignment,
    ) -> tuple[tuple[Assignment, str], ...]:
        """Prove each intermediate pin was explicitly replaced, without opening any of them.

        Each confirmed refresh contains its exact parent, including the actual producer
        binding (possibly absent). The journal still owns the decision on a pending preview.
        """
        if (self.historical or current.route != parent.route
                or current.revision <= parent.revision + 1):
            raise PublicationUnavailable("invalid recovery range")
        route = parent.route
        prefix = _prefix(route)
        records = {}
        receipts = {}
        declined = []
        deadline = route.expires_at
        cursor = parent
        for revision in range(parent.revision, current.revision + 1):
            stored = await self._read(route, revision)
            pin = stored.pin
            if (pin.endpoint_sha256 != parent.endpoint_sha256
                    or revision == parent.revision and pin != parent
                    or revision == current.revision and pin != current):
                raise PublicationUnavailable("recovery assignment mismatch")
            grant = await self._grant(route, pin)
            if grant is None or not stored.accepts(grant):
                raise PermissionError("recovery unavailable")
            deadline = min(deadline, stored.deadline(grant))
            records[prefix + str(revision)] = stored.encoded()
            if revision == parent.revision:
                continue
            proof = stored.confirmation
            if (not proof or proof.request in receipts
                    or pin.publication_id == cursor.publication_id
                    or proof != _Confirmation.create(cursor, pin.publication_id, proof.request)):
                raise PublicationUnavailable("missing or conflicting refresh confirmation")
            receipts[proof.request] = str(revision)
            if cursor != parent:
                declined.append((cursor, proof.link))
            cursor = pin

        # A concurrent refresh, expiry or missing receipt invalidates the whole chain.
        async with self._redis.pipeline(transaction=True) as pipe:
            pipe.mget(list(records))
            pipe.hmget(prefix + "head", "revision", *receipts)
            pipe.time()
            raw, markers, now = await pipe.execute()
        if (list(map(_text, raw)) != list(records.values())
                or list(map(_text, markers)) != [str(current.revision), *receipts.values()]
                or max(now[0], time.time()) >= deadline):
            raise PublicationUnavailable("stale or incomplete refresh chain")
        return tuple(declined)

    async def refresh(
        self, http: httpx.AsyncClient, parent: Assignment, *, publication_id: str, request_id: str,
    ) -> PinnedPositions:
        """Confirm a change or replay its exact child, read-only if already superseded."""
        if self.historical:
            raise PermissionError("historical reader")
        if (
            not request_id.strip() or not publication_id.strip()
            or parent.publication_id == publication_id
        ):
            raise ValueError("missing or unchanged transition")
        route = parent.route
        receipt = hashlib.sha256(request_id.encode()).hexdigest()
        # A confirmed replacement may have been requested before the first successful
        # traversal. Validate that exact unbound parent as well, without reading from it.
        parent_end = await self._for_history(parent)._valid_until(route, parent)
        if parent_end is None:
            raise PermissionError("assignment unavailable")
        _check_route(http, parent.endpoint_sha256)
        # Read both revision numbers together. A current replay must still be able to
        # bind the producer, but an older receipt must never reopen that revision.
        replay, head = await self._redis.hmget(_prefix(route) + "head", receipt, "revision")
        if replay is not None:
            if _text(replay) != str(parent.revision + 1):
                raise PublicationUnavailable("conflicting request")
            record = await self._read(route, parent.revision + 1)
            child = record.pin
            if record.confirmation and record.confirmation != _Confirmation.create(
                parent, publication_id, receipt,
            ):
                raise PublicationUnavailable("conflicting request")
            scope = self if replay == head else self._for_history(child)
            reader = PinnedPositions(http, scope, child)
            await reader.authorize()
            if child.publication_id != publication_id:
                raise PublicationUnavailable("conflicting request")
        else:
            scoped = RedisRegistry(self._redis, self._source, lease_ms=self._lease_ms)
            scoped._change = _Change(parent, publication_id, receipt)
            reader = await PinnedPositions.open(http, scoped, route, parent=parent.revision)
        if time.time() >= parent_end:
            raise PermissionError("assignment expired")
        return reader
