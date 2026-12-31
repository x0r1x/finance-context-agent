"""Independent Redis clients, a changing authority, and a controlled FCB endpoint."""

import asyncio
import hashlib
import time
from contextlib import asynccontextmanager
from types import SimpleNamespace

import httpx
import pytest
import redis.asyncio as redis

from finance_context_agent.agent.positions import registry as registry_module
from finance_context_agent.agent.positions.history import Display, Selection, restore
from finance_context_agent.agent.positions.registry import Grant, RedisRegistry, _prefix
from finance_context_agent.agent.positions.schema import PositionQuery
from finance_context_agent.agent.positions.transport import PinnedPositions, PublicationUnavailable
from tests.positions_cases import QUERY, ROUTE, document, position
from tests.test_redis_checkpoint import redis_url as redis_url

URL = "https://example.invalid/trusted/"
ENDPOINT = hashlib.sha256(URL.encode()).hexdigest()
P1, P2 = "edition-one", "edition-two"


class Authority:
    def __init__(self, **scope):
        self.route = ROUTE.model_copy(update={"expires_at": int(time.time()) + 600, **scope})
        self.grant = Grant(
            route=self.route, endpoint_sha256=ENDPOINT, expires_at=self.route.expires_at - 30,
            can_initialize=True,
        )
        self.revoked = False
        self.denied = set()

    async def __call__(self, route, pin):
        if self.revoked or (pin and pin.publication_id in self.denied):
            return None
        return self.grant


class Publisher:
    def __init__(self):
        self.current = P1
        self.producer = "test-v2"
        self.calls = []
        self.hook = None

    async def __call__(self, request):
        observed = self.current
        self.calls.append(request)
        if self.hook:
            await self.hook(request)
        if request.method == "HEAD":
            assert "FCB-Publication" not in request.headers
            return httpx.Response(200, headers={"FCB-Publication": observed})
        assert request.method == "GET"
        publication = request.headers["FCB-Publication"]
        headers = {"FCB-Publication": publication, "ETag": '"same"'}
        if "If-None-Match" in request.headers:
            return httpx.Response(304, headers=headers)
        points = [position(), position(1, "EUR")]
        query = QUERY
        if "position_id" in request.url.params:
            query = PositionQuery(position_id=request.url.params["position_id"])
            points = [p for p in points if p["position_id"] == query.position_id]
        params = request.url.params
        doc = document(points, query, offset=int(params["offset"]), limit=int(params["limit"]))
        doc["publication"].update(publication_id=publication, producer_version=self.producer)
        return httpx.Response(200, headers=headers, json=doc)


@asynccontextmanager
async def worker(url, publisher, authority, *, decode=True):
    async with (
        redis.from_url(url, decode_responses=decode) as connection,
        httpx.AsyncClient(base_url=URL, transport=httpx.MockTransport(publisher)) as http,
    ):
        yield http, RedisRegistry(connection, authority), connection


async def initial(http, registry, source):
    return await PinnedPositions.open(http, registry, source.route, parent=0)


async def test_cold_resume_and_actual_display_order_without_another_head(redis_url):
    source, publisher = Authority(), Publisher()
    route = source.route
    async with worker(redis_url, publisher, source) as (http, registry, connection):
        async def before_get(request):
            if request.method == "GET":
                pin = await registry.load(route, revision=1)
                assert pin.publication_id == P1 and pin.producer_version is None

        publisher.hook = before_get
        reader = await initial(http, registry, source)
        deadline = await connection.expiretime(_prefix(route) + "1")
        assert deadline == source.grant.expires_at
        reading = await reader.read(QUERY, limit=1)
        assert await connection.expiretime(_prefix(route) + "1") == deadline
        refs = tuple(reading.reference(p.position_id) for p in reading.positions)
        display = Display(
            response_id="answer", scenario_id="view", rows=("payments",), columns=("a", "b"),
            shown=refs[::-1], hidden=(), selection=Selection(
                request_id="question", question="Покажи выплаты", version=1, scenario_id="case",
                mode="explicit", predicate=None, scope=reading, ordered=refs,
            ),
        )
        saved = display.model_dump_json().encode()
    publisher.hook = None
    publisher.current = P2
    source.grant = source.grant.model_copy(update={"can_initialize": False})
    async with worker(redis_url, publisher, source, decode=False) as (http, registry, _):
        pin = await registry.load(route, revision=1)
        assert pin == reading.assignment and pin.producer_version == "test-v2"
        reader = PinnedPositions(http, registry, pin)
        restored, point = await restore(reader, saved, response_id="answer", ordinal=2)
        assert restored == display and point == reading.positions[0]
        assert publisher.calls[-1].headers["FCB-Publication"] == P1
        assert "If-None-Match" not in publisher.calls[-1].headers
        assert [r.method for r in publisher.calls] == ["HEAD", "GET", "GET", "GET"]


async def test_missing_assignment_and_changed_route_never_create_a_new_opening(redis_url):
    source, publisher = Authority(), Publisher()
    route = source.route
    async with worker(redis_url, publisher, source) as (http, registry, connection):
        reader = await initial(http, registry, source)
        await reader.read(QUERY)
        publisher.current = P2
        pin = reader.assignment
        for field, other in (
            ("client", "x"), ("user_id", "x"), ("thread", "other"), ("branch", "other"),
            ("publisher", "other"), ("session", "other"), ("book_id", "other"),
            ("source_sha256", "c" * 64), ("job_id", "c" * 64), ("sheet_order", ("other",)),
        ):
            wrong = route.model_copy(update={field: other})
            with pytest.raises(PublicationUnavailable):
                await registry.load(wrong, revision=1)
            assert not await registry.allowed(wrong, pin.model_copy(update={"route": wrong}))
        for field, other in (
            ("revision", 2), ("publication_id", P2), ("producer_version", "other"),
            ("endpoint_sha256", "e" * 64),
        ):
            assert not await registry.allowed(route, pin.model_copy(update={field: other}))
        for revision in (0, 2, True):
            with pytest.raises(PublicationUnavailable):
                await registry.load(route, revision=revision)
        with pytest.raises(PublicationUnavailable):
            await PinnedPositions.open(http, registry, route, parent=1)
        await connection.delete(_prefix(route) + "1")
        with pytest.raises(PublicationUnavailable):
            await registry.load(route, revision=1)
        with pytest.raises(PermissionError):
            await reader.read(QUERY)
        with pytest.raises(PublicationUnavailable):
            await initial(http, registry, source)
        source.grant = source.grant.model_copy(update={"can_initialize": False})
        await connection.delete(_prefix(route) + "head")
        with pytest.raises(PermissionError):
            await initial(http, registry, source)
        assert [r.method for r in publisher.calls] == ["HEAD", "GET"]


async def test_endpoint_and_publisher_are_taken_from_live_authority(redis_url):
    source, publisher = Authority(), Publisher()
    async with worker(redis_url, publisher, source) as (http, registry, connection):
        grant = source.grant
        source.grant = grant.model_copy(update={"endpoint_sha256": "d" * 64})
        with pytest.raises(PublicationUnavailable):
            await initial(http, registry, source)
        assert not await connection.exists(_prefix(source.route) + "head")
        source.grant = grant
        reader = await initial(http, registry, source)
        await reader.read(QUERY)
        for update in [
            {"endpoint_sha256": "d" * 64},
            {"route": source.route.model_copy(update={"publisher": "other"})},
            {"route": source.route.model_copy(update={"session": "changed"})},
        ]:
            source.grant = grant.model_copy(update=update)
            with pytest.raises(PermissionError):
                await reader.read(QUERY)
            with pytest.raises(PermissionError):
                await registry.load(source.route, revision=1)
        source.grant = grant
        http.base_url = "https://example.invalid/other/"
        with pytest.raises(PublicationUnavailable):
            await reader.read(QUERY)
        assert [r.method for r in publisher.calls] == ["HEAD", "HEAD", "GET"]


async def test_isolated_owners_and_revocation_on_cached_304_and_delivery(redis_url):
    publisher = Publisher()
    sources = [Authority(), Authority(user_id="other"), Authority(client="other")]
    readers = []
    async with (
        worker(redis_url, publisher, sources[0]) as first,
        worker(redis_url, publisher, sources[1]) as second,
        worker(redis_url, publisher, sources[2]) as third,
    ):
        for (http, registry, _), source in zip((first, second, third), sources, strict=True):
            reader = await initial(http, registry, source)
            await reader.read(QUERY)
            readers.append(reader)

        async def revoke_on_response(request):
            assert "If-None-Match" in request.headers
            sources[0].revoked = True

        publisher.hook = revoke_on_response
        with pytest.raises(PermissionError):
            await readers[0].read(QUERY)
        publisher.hook = None
        for reader in readers[1:]:
            assert (await reader.read(QUERY)).assignment == reader.assignment
        with pytest.raises(PermissionError):
            await readers[0].authorize()
        with pytest.raises(PermissionError):
            await first[1].history(first[0], readers[0].assignment)
        sources[1].denied.add(P1)
        with pytest.raises(PermissionError):
            await readers[1].authorize()
        await readers[2].authorize()


async def test_exclusive_deadline_stops_a_warm_reader_at_the_boundary(redis_url, monkeypatch):
    source, publisher = Authority(), Publisher()
    async with worker(redis_url, publisher, source) as (http, registry, connection):
        reader = await initial(http, registry, source)
        await reader.read(QUERY)
        deadline = source.grant.expires_at
        clock = SimpleNamespace(time=lambda: now)
        monkeypatch.setattr(registry_module, "time", clock)
        for dependency in (deadline - 10, deadline + 100):
            source.grant = source.grant.model_copy(update={"expires_at": dependency})
            boundary = min(deadline, dependency)
            for offset in (-1, 0, 1):
                now = boundary + offset
                if offset < 0:
                    await reader.authorize()
                else:
                    with pytest.raises(PermissionError):
                        await reader.authorize()
                    with pytest.raises(PermissionError):
                        await reader.read(QUERY)
        now = int(time.time())
        assert await connection.expiretime(_prefix(source.route) + "1") == deadline
        await connection.pexpire(_prefix(source.route) + "1", 0)
        with pytest.raises(PermissionError):
            await reader.authorize()
        assert len(publisher.calls) == 2


@pytest.mark.parametrize("grant_delta", [-10, 10], ids=["live-grant", "stored-assignment"])
@pytest.mark.parametrize("delay_at", [1, 3], ids=["before-get", "before-delivery"])
async def test_redis_reply_arrives_at_exclusive_deadline(
    redis_url, monkeypatch, grant_delta, delay_at,
):
    source, publisher = Authority(thread="Срок назначения"), Publisher()
    async with worker(redis_url, publisher, source) as (http, registry, connection):
        reader = await initial(http, registry, source)
        first = await reader.read(QUERY)
        stored = source.grant.expires_at
        source.grant = source.grant.model_copy(update={"expires_at": stored + grant_delta})
        deadline = min(stored, source.grant.expires_at)
        now = deadline - 1
        monkeypatch.setattr(registry_module, "time", SimpleNamespace(time=lambda: now))
        assert await reader.read(QUERY) == first
        assert "If-None-Match" in publisher.calls[-1].headers
        calls = len(publisher.calls)
        execute = connection.eval
        checks = 0

        async def delayed(*args):
            nonlocal checks, now
            result = await execute(*args)
            if args[0] == registry_module._MATCH:
                checks += 1
                if checks == delay_at:
                    assert result == 1
                    now = deadline
            return result

        monkeypatch.setattr(connection, "eval", delayed)
        with pytest.raises(PermissionError):
            await reader.read(QUERY)
        assert checks == delay_at and now < source.route.expires_at
        expected_gets = 0 if delay_at == 1 else 1
        assert len(publisher.calls) - calls == expected_gets
        with pytest.raises(PermissionError):
            await reader.authorize()


async def test_concurrent_open_and_expired_owner_cannot_release_the_successor(redis_url):
    source, publisher = Authority(), Publisher()
    route = source.route
    waiting, resume = asyncio.Event(), asyncio.Event()

    async def first_head(request):
        waiting.set()
        await resume.wait()

    async with (
        worker(redis_url, publisher, source) as (http, first, _),
        worker(redis_url, publisher, source) as (other, second, connection),
    ):
        publisher.hook = first_head
        late = asyncio.create_task(initial(http, first, source))
        await asyncio.wait_for(waiting.wait(), 5)
        with pytest.raises(PublicationUnavailable, match="reserved"):
            await initial(other, second, source)
        lease = _prefix(route) + "lease"
        assert 0 < await connection.pttl(lease) <= 30_000
        assert await connection.pexpire(lease, 0)

        async def second_head(request):
            winning_token = await connection.get(lease)
            resume.set()
            with pytest.raises(PublicationUnavailable, match="lost"):
                await late
            assert winning_token and await connection.get(lease) == winning_token

        publisher.current = P2
        publisher.hook = second_head
        winner = await initial(other, second, source)
        assert winner.assignment.publication_id == P2
        assert await first.load(route, revision=1) == winner.assignment
        assert not await connection.exists(lease)
        assert [r.method for r in publisher.calls] == ["HEAD", "HEAD"]


async def test_commit_must_own_the_lease_even_on_the_same_registry(redis_url):
    source, publisher = Authority(), Publisher()
    async with worker(redis_url, publisher, source) as (http, registry, _):
        pin = (await initial(http, registry, source)).assignment
        route = source.route.model_copy(update={"branch": "other"})
        source.grant = source.grant.model_copy(update={"route": route})
        other = pin.model_copy(update={"route": route})
        assert not await registry.commit(other, 0)
        async with registry.reserve(route, 0):
            assert not await asyncio.create_task(registry.commit(other, 0))
            assert not await registry.commit(pin, 0)
            assert not await registry.commit(other, 1)
            assert not await registry.commit(other.model_copy(update={"revision": 2}), 0)
            assert await registry.commit(other, 0)
            assert not await registry.commit(other, 0)


async def test_first_successful_producer_is_immutable_across_clients(redis_url):
    source, publisher = Authority(), Publisher()
    async with (
        worker(redis_url, publisher, source) as (http, first, _),
        worker(redis_url, publisher, source) as (other, second, _),
    ):
        reader = await initial(http, first, source)
        pin = reader.assignment
        expected = pin.model_copy(update={"producer_version": publisher.producer})
        wrong = expected.model_copy(update={"producer_version": "different"})
        assert not await first.bind_producer(pin, expected.model_copy(update={"revision": 2}))
        assert not await first.bind_producer(pin, pin)
        assert await asyncio.gather(
            first.bind_producer(pin, expected), second.bind_producer(pin, expected)
        ) == [True, True]
        assert not await first.bind_producer(pin, wrong)
        restored = await second.load(source.route, revision=1)
        assert restored == expected
        publisher.producer = "different"
        with pytest.raises(PublicationUnavailable, match="producer"):
            await PinnedPositions(other, second, restored).read(QUERY)
        assert await first.load(source.route, revision=1) == expected


async def test_trusted_producer_constraint_survives_restart_before_first_get(redis_url):
    source, publisher = Authority(), Publisher()
    original = source.grant
    source.grant = original.model_copy(update={"producer_version": "v-before-get"})
    async with worker(redis_url, publisher, source) as (http, registry, _):
        await initial(http, registry, source)
    source.grant = original
    async with worker(redis_url, publisher, source) as (http, registry, _):
        pin = await registry.load(source.route, revision=1)
        reader = PinnedPositions(http, registry, pin)
        with pytest.raises(PublicationUnavailable, match="producer"):
            await reader.read(QUERY)
        publisher.producer = "v-before-get"
        await reader.read(QUERY)
        assert reader.assignment.producer_version == "v-before-get"


async def test_revocation_before_delivery_and_lost_commit_response(redis_url, monkeypatch):
    source, publisher = Authority(), Publisher()
    async with worker(redis_url, publisher, source) as (http, registry, connection):
        reader = await initial(http, registry, source)
        execute = connection.eval

        async def revoke_after_bind(*args):
            result = await execute(*args)
            if args[0] == registry_module._MATCH and args[-2]:
                assert result == 1
                source.revoked = True
            return result

        monkeypatch.setattr(connection, "eval", revoke_after_bind)
        with pytest.raises(PermissionError):
            await reader.read(QUERY)
        assert source.revoked
        source.revoked = False
        parent = await registry.load(source.route, revision=1)
        assert parent.producer_version == "test-v2"

        async def lose_response(*args):
            result = await execute(*args)
            if args[0] == registry_module._PUBLISH:
                assert result == 1
                raise TimeoutError("delivery lost after commit")
            return result

        publisher.current = P2
        monkeypatch.setattr(connection, "eval", lose_response)
        with pytest.raises(TimeoutError):
            await registry.refresh(http, parent, publication_id=P2, request_id="switch")
    async with worker(redis_url, publisher, source) as (http, registry, _):
        replay = await registry.refresh(http, parent, publication_id=P2, request_id="switch")
        assert replay.assignment.revision == 2 and replay.assignment.publication_id == P2
        assert [r.method for r in publisher.calls] == ["HEAD", "GET", "HEAD"]


async def test_confirmed_change_before_first_good_traversal(redis_url):
    source, publisher = Authority(), Publisher()
    async with worker(redis_url, publisher, source) as (http, registry, _):
        reader = await initial(http, registry, source)
        unbound = reader.assignment
        publisher.current = P2
        with pytest.raises(PublicationUnavailable):
            await registry.history(http, unbound)
        child = await registry.refresh(http, unbound, publication_id=P2, request_id="change")
        assert (await child.read(QUERY)).assignment.publication_id == P2
        assert not await registry.bind_producer(
            unbound, unbound.model_copy(update={"producer_version": "late"}),
        )
        assert await registry.load(source.route, revision=2) == child.assignment


@pytest.mark.parametrize("traversed", [False, True])
async def test_superseded_requires_each_exact_refresh_even_before_first_get(redis_url, traversed):
    source, publisher = Authority(branch="Долг"), Publisher()
    async with worker(redis_url, publisher, source) as (http, registry, _):
        parent = (await (await initial(http, registry, source)).read(QUERY)).assignment
        chain = [parent]
        for edition in ("second", "third", "fourth"):
            publisher.current = edition
            reader = await registry.refresh(
                http, chain[-1], publication_id=edition, request_id=f"choose-{edition}",
            )
            if traversed or edition == "fourth":
                await reader.read(QUERY)
            chain.append(reader.assignment)
    _, second, third, current = chain
    calls = len(publisher.calls)
    async with worker(redis_url, publisher, source, decode=False) as (http, registry, db):
        assert await registry.load(source.route, revision=4) == current
        recovered = await registry.superseded(parent, current)
        assert [pin for pin, _ in recovered] == [second, third]
        assert len({key for _, key in recovered}) == 2
        assert await registry.superseded(parent, current) == recovered
        assert await registry.superseded(second, current) == recovered[1:]
        assert len(publisher.calls) == calls
        for pin in chain:
            source.denied = {pin.publication_id}
            with pytest.raises(PermissionError):
                await registry.superseded(parent, current)
        source.denied.clear()
        for bad in (
            parent.model_copy(update={"publication_id": "other"}),
            parent.model_copy(update={"route": parent.route.model_copy(update={"user_id": "u2"})}),
            parent.model_copy(update={"producer_version": None}),
        ):
            with pytest.raises(PublicationUnavailable):
                await registry.superseded(bad, current)
        with pytest.raises(PublicationUnavailable):
            await registry.superseded(parent, third)  # superseded target
        archive = await registry.history(http, parent)
        with pytest.raises(PublicationUnavailable):
            await archive._registry.superseded(parent, current)

        prefix = _prefix(source.route)
        marker = hashlib.sha256(b"choose-third").hexdigest()
        assert await db.hdel(prefix + "head", marker)
        with pytest.raises(PublicationUnavailable, match="incomplete"):
            await registry.superseded(parent, current)
        await db.hset(prefix + "head", marker, "3")
        before = await db.get(prefix + "2")
        stored = registry_module._Stored.model_validate_json(before)
        other = registry_module._Stored.model_validate_json(await db.get(prefix + "3"))
        for update in (
            {"confirmation": other.confirmation}, {"confirmation": None},
            {"pin": second.model_copy(update={"producer_version": "wrong"})},
        ):
            await db.set(prefix + "2", stored.model_copy(update=update).encoded(), keepttl=True)
            with pytest.raises(PublicationUnavailable):
                await registry.superseded(parent, current)
        await db.set(prefix + "2", before, keepttl=True)
        assert await registry.superseded(parent, current) == recovered
        await db.delete(prefix + "2")
        with pytest.raises(PublicationUnavailable):
            await registry.superseded(parent, current)


async def test_refresh_requires_exact_confirmation_and_keeps_history_separate(redis_url):
    source, publisher = Authority(), Publisher()
    route = source.route
    async with worker(redis_url, publisher, source) as (http, registry, _):
        previous = await initial(http, registry, source)
        parent = (await previous.read(QUERY)).assignment
        publisher.current = P2
        with pytest.raises(PublicationUnavailable):
            await registry.refresh(http, parent, publication_id="another", request_id="refresh")
        assert await registry.load(route, revision=1) == parent
        current = await registry.refresh(http, parent, publication_id=P2, request_id="refresh")
        assert current.assignment.revision == 2 and current.assignment.publication_id == P2
        await current.read(QUERY)
        with pytest.raises(PermissionError):
            await previous.read(QUERY)
        with pytest.raises(PermissionError):
            await registry.load(route, revision=1)
        with pytest.raises(PublicationUnavailable, match="stale parent"):
            await registry.refresh(http, parent, publication_id=P2, request_id="stale")
        with pytest.raises(PublicationUnavailable):
            await registry.refresh(http, parent, publication_id="other", request_id="refresh")
        calls = len(publisher.calls)

    async with worker(redis_url, publisher, source) as (http, registry, _):
        replay = await registry.refresh(http, parent, publication_id=P2, request_id="refresh")
        assert replay.assignment == current.assignment
        assert len(publisher.calls) == calls
        history = await registry.history(http, parent)
        assert history._registry.historical
        assert (await history.read(QUERY)).assignment == parent
        source.denied.add(P1)
        with pytest.raises(PermissionError):
            await history.authorize()
        assert await registry.load(route, revision=2) == current.assignment


@pytest.mark.parametrize("traversed", [True, False])
async def test_old_confirmation_replays_only_its_child_after_a_later_change(redis_url, traversed):
    source, publisher = Authority(branch="Payments"), Publisher()
    async with worker(redis_url, publisher, source) as (http, registry, _):
        reader = await initial(http, registry, source)
        parent = (await reader.read(QUERY)).assignment
        publisher.current = P2
        await registry.refresh(http, parent, publication_id=P2, request_id="R2")
        active = await registry.refresh(http, parent, publication_id=P2, request_id="R2")
        if traversed:
            await active.read(QUERY)
        child = active.assignment
        publisher.current = "edition-three"
        latest = await registry.refresh(
            http, child, publication_id=publisher.current, request_id="R3",
        )
        current = (await latest.read(QUERY)).assignment
        with pytest.raises(PermissionError):
            await active.authorize()

    async with worker(redis_url, publisher, source, decode=False) as (http, registry, connection):
        prefix = _prefix(source.route)
        head = await connection.hgetall(prefix + "head")
        deadline = await connection.expiretime(prefix + "2")
        calls = len(publisher.calls)
        replay = await registry.refresh(http, parent, publication_id=P2, request_id="R2")
        assert replay.assignment == child and replay._registry.historical
        with pytest.raises(PermissionError, match="historical reader"):
            await replay._registry.load(source.route, revision=2)
        with pytest.raises(PermissionError, match="historical reader"):
            await replay._registry.refresh(http, current, publication_id=P2, request_id="back")
        with pytest.raises(PermissionError):
            await registry.load(source.route, revision=2)
        with pytest.raises(PublicationUnavailable, match="conflicting request"):
            await registry.refresh(http, parent, publication_id="other", request_id="R2")
        with pytest.raises(PublicationUnavailable, match="conflicting request"):
            await registry.refresh(http, child, publication_id=publisher.current, request_id="R2")
        with pytest.raises(PublicationUnavailable, match="stale parent"):
            await registry.refresh(http, parent, publication_id=P2, request_id="new")
        for target in (P1, P2):
            source.denied = {target}
            with pytest.raises(PermissionError):
                await registry.refresh(http, parent, publication_id=P2, request_id="R2")
        source.denied.clear()
        again = await registry.refresh(
            http, child, publication_id=publisher.current, request_id="R3",
        )
        assert again.assignment == current and not again._registry.historical
        assert len(publisher.calls) == calls
        if traversed:
            assert (await replay.read(QUERY)).assignment == child
            assert publisher.calls[-1].headers["FCB-Publication"] == P2
        else:
            with pytest.raises(PublicationUnavailable, match="no verified traversal"):
                await registry.history(http, child)
        assert await registry.load(source.route, revision=3) == current
        assert await connection.hgetall(prefix + "head") == head
        assert await connection.expiretime(prefix + "2") == deadline
        # The receipt marker outlives the actual record. It cannot replace a missing pin.
        assert await connection.pexpire(prefix + "2", 0)
        calls = len(publisher.calls)
        with pytest.raises(PublicationUnavailable, match="assignment unavailable"):
            await registry.refresh(http, parent, publication_id=P2, request_id="R2")
        assert await registry.load(source.route, revision=3) == current
        assert len(publisher.calls) == calls


async def test_confirmation_expires_with_parent_during_child_check(redis_url, monkeypatch):
    source, publisher = Authority(), Publisher()
    async with worker(redis_url, publisher, source) as (http, registry, connection):
        reader = await initial(http, registry, source)
        parent = (await reader.read(QUERY)).assignment
        deadline = source.grant.expires_at
        source.grant = source.grant.model_copy(update={"expires_at": deadline + 10})
        publisher.current = P2
        child = await registry.refresh(http, parent, publication_id=P2, request_id="switch")
        now = deadline - 1
        monkeypatch.setattr(registry_module, "time", SimpleNamespace(time=lambda: now))
        execute = connection.eval

        async def delayed(*args):
            nonlocal now
            result = await execute(*args)
            if args[0] == registry_module._MATCH and args[4] == child.assignment.revision:
                now = deadline
            return result

        monkeypatch.setattr(connection, "eval", delayed)
        with pytest.raises(PermissionError):
            await registry.refresh(http, parent, publication_id=P2, request_id="switch")
        assert now == deadline
        await child.authorize()
        assert [r.method for r in publisher.calls] == ["HEAD", "GET", "HEAD"]


async def test_cancel_and_delayed_refresh_cannot_replace_a_confirmed_assignment(redis_url):
    source, publisher = Authority(), Publisher()
    async with (
        worker(redis_url, publisher, source) as (http, registry, _),
        worker(redis_url, publisher, source) as (other, second, connection),
    ):
        reader = await initial(http, registry, source)
        parent = (await reader.read(QUERY)).assignment
        publisher.current = P2
        waiting, resume = asyncio.Event(), asyncio.Event()

        async def delayed(request):
            waiting.set()
            await resume.wait()

        publisher.hook = delayed
        for cancel in (True, False):
            waiting.clear()
            task = asyncio.create_task(
                registry.refresh(http, parent, publication_id=P2, request_id="delayed")
            )
            await asyncio.wait_for(waiting.wait(), 5)
            if cancel:
                task.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await task
                assert await registry.load(source.route, revision=1) == parent
            else:
                assert await connection.pexpire(_prefix(source.route) + "lease", 0)
                publisher.hook = None
                publisher.current = "edition-three"
                winner = await second.refresh(
                    other, parent, publication_id=publisher.current, request_id="winner",
                )
                resume.set()
                with pytest.raises(PublicationUnavailable):
                    await task
                assert await registry.load(source.route, revision=2) == winner.assignment
                assert winner.assignment.publication_id == "edition-three"
