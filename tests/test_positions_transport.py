"""Controlled HTTP, including an actual overlapping 304 and 200 on one reader."""

import asyncio

import httpx
import pytest

from finance_context_agent.agent.positions.reading import Assignment
from finance_context_agent.agent.positions.schema import PositionQuery, RowQuery, parse
from finance_context_agent.agent.positions.transport import PinnedPositions, PublicationUnavailable
from tests.positions_cases import PIN, QUERY, ROUTE, Store, absent, document, opened, position


@pytest.mark.parametrize("stage", ["head", "commit"])
async def test_change_of_publisher_during_open_never_sends_data_request(stage):
    waiting, release = asyncio.Event(), asyncio.Event()
    sent = []

    async def wait_for_switch(phase):
        if stage == phase:
            waiting.set()
            await release.wait()

    class DelayedStore(Store):
        async def commit(self, assignment, parent):
            await wait_for_switch("commit")
            return await super().commit(assignment, parent)

    async def handle(request):
        sent.append((request.method, request.url.path))
        await wait_for_switch("head")
        return httpx.Response(200, headers=PIN)

    store = DelayedStore()
    async with httpx.AsyncClient(
        base_url="https://example.invalid/one/", transport=httpx.MockTransport(handle),
    ) as client:
        task = asyncio.create_task(
            PinnedPositions.open(client, store, ROUTE, parent=0, now=lambda: 100)
        )
        await asyncio.wait_for(waiting.wait(), timeout=3)
        client.base_url = "https://example.invalid/two/"
        release.set()
        with pytest.raises(PublicationUnavailable, match="route"):
            await task
        if stage == "head":
            assert store.pin is None
        else:
            resumed = PinnedPositions(client, store, store.pin, now=lambda: 100)
            with pytest.raises(PublicationUnavailable, match="route"):
                await resumed.read(QUERY)
        assert sent == [("HEAD", f"/one/v1/context-jobs/{ROUTE.job_id}/catalog")]


async def test_producer_bound_only_on_success_and_rechecked_on_new_question_after_restart():
    store = Store()
    doc = document([position()])

    async def serve(request):
        assert request.method == "GET" and "If-None-Match" not in request.headers
        return httpx.Response(200, headers={**PIN, "etag": '"v1"'}, json=doc)

    async with opened(serve, store) as reader:
        doc["publication"]["producer_version"] = "rejected"
        with pytest.raises(ValueError, match="slot"):
            await reader.read(QUERY, expected_slots=frozenset({("axis", 2)}))
        assert store.pin.producer_version is None
        doc["publication"]["producer_version"] = "test-v2"
        first = await reader.read(QUERY)
        assert store.pin == reader.assignment == first.assignment
        persisted = store.pin.model_dump_json().encode()

    pin = parse(Assignment, persisted)
    assert (pin.schema_version, pin.producer_version) == ("positions-1", "test-v2")
    async with httpx.AsyncClient(
        base_url="https://example.invalid", transport=httpx.MockTransport(serve),
    ) as client:
        resumed = PinnedPositions(client, store, pin, now=lambda: 150)
        direct = PositionQuery(position_id="id-1")
        doc = document([position(1)], direct)
        doc["publication"]["producer_version"] = "different"
        with pytest.raises(PublicationUnavailable, match="producer"):
            await resumed.read(direct)
        doc["publication"]["producer_version"] = "test-v2"
        assert (await resumed.read(direct)).assignment == pin


async def test_concurrent_first_reads_bind_only_the_winning_producer():
    waiting, release = asyncio.Event(), asyncio.Event()

    class Registry(Store):
        async def bind_producer(self, expected, bound):
            if bound.producer_version == "late":
                waiting.set()
                await release.wait()
            return await super().bind_producer(expected, bound)

    store = Registry()
    calls = []

    async def handle(request):
        calls.append(request.headers.get("If-None-Match"))
        doc = document([position()])
        if len(calls) == 1:
            doc["publication"]["producer_version"] = "late"
        tag = '"lost"' if len(calls) == 1 else '"ok"'
        return httpx.Response(200, headers={**PIN, "etag": tag}, json=doc)

    async with opened(handle, store) as reader:
        delayed = asyncio.create_task(reader.read(QUERY))
        await asyncio.wait_for(waiting.wait(), timeout=3)
        winner = await reader.read(QUERY)
        release.set()
        with pytest.raises(PublicationUnavailable, match="producer"):
            await delayed
        assert winner.assignment == store.pin == reader.assignment
        assert winner.assignment.producer_version == "test-v2"
        assert await reader.read(QUERY) == winner
        assert calls == [None, None, '"ok"']


@pytest.mark.parametrize("limit", [1, 48])
async def test_complete_walk_then_direct_read(limit):
    points = [position(i) for i in range(49)]
    offsets = []
    direct = PositionQuery(position_id="id-48")

    async def handle(request):
        params = request.url.params
        if "row_key" in params:
            offset = int(params["offset"])
            assert params["row_key"] == QUERY.row_key and params["period_id"] == QUERY.period_id
            assert int(params["limit"]) == limit
            offsets.append(offset)
            doc = document(points, offset=offset, limit=limit)
        else:
            assert params["position_id"] == "id-48" and "period_id" not in params
            doc = document(points[-1:], direct)
        return httpx.Response(200, headers=PIN, json=doc)

    async with opened(handle) as reader:
        page = await reader.read(QUERY, limit=limit)
        last = await reader.read(direct)
        assert page.point("id-48") == last.positions[0]
        assert offsets == list(range(0, 49, limit))
        assert page.positions[1].hidden.row


@pytest.mark.parametrize("fault", [
    "offset", "limit", "total", "next_offset", "hash", "repeat", "substitute", "coverage",
    "missing", "producer", "filter", "publication", "source", "job", "switch", "409", "cut",
])
async def test_page_fault_aborts_all_staged_pages(fault):
    points = [position(), position(1)]
    calls = []

    async def handle(request):
        offset = int(request.url.params["offset"])
        calls.append(offset)
        assert "if-none-match" not in request.headers
        doc = document(points, offset=offset, limit=1)
        if fault == "hash":
            doc["page"]["members_sha256"] = "3" * 64
        if calls == [0, 1]:
            if fault in {"offset", "limit", "total", "next_offset"}:
                doc["page"][fault] = 3
            elif fault == "repeat":
                doc["positions"] = points[:1]
            elif fault == "substitute":
                doc["positions"] = [position(2)]
            elif fault == "coverage":
                doc["coverage"].update(state="partial", exclusions=["block"])
            elif fault == "missing":
                doc["positions"] = []
            elif fault == "producer":
                doc["publication"]["producer_version"] = "new"
            elif fault == "filter":
                doc["selection"]["period_id"] = "2032"
            elif fault == "publication":
                doc["publication"]["publication_id"] = "other"
            elif fault == "source":
                doc["publication"]["source_sha256"] = "4" * 64
            elif fault == "job":
                doc["publication"]["job_id"] = "4" * 64
            elif fault == "switch":
                return httpx.Response(200, headers={"FCB-Publication": "two"}, json=doc)
            elif fault == "409":
                return httpx.Response(409)
            elif fault == "cut":
                raise httpx.ReadError("interrupted")
        return httpx.Response(200, headers={**PIN, "etag": '"a"'}, json=doc)

    async with opened(handle) as reader:
        with pytest.raises((ValueError, PublicationUnavailable, httpx.ReadError)):
            await reader.read(QUERY, limit=1)
        assert calls == [0, 1]
        fault = None
        assert len((await reader.read(QUERY, limit=1)).positions) == 2


async def test_late_304_keeps_its_own_snapshot_and_never_rolls_back_cache():
    waiting, release = asyncio.Event(), asyncio.Event()
    tags = []
    doc = document([position()])

    async def handle(request):
        tags.append(request.headers.get("If-None-Match"))
        if len(tags) == 2:
            waiting.set()
            await release.wait()
            return httpx.Response(304, headers={**PIN, "etag": '"a"'})
        if len(tags) == 4:
            return httpx.Response(304, headers={**PIN, "etag": '"b"'})
        tag = '"a"' if len(tags) == 1 else '"b"'
        return httpx.Response(200, headers={**PIN, "etag": tag}, json=doc)

    async with opened(handle) as reader:
        original = await reader.read(QUERY)
        delayed = asyncio.create_task(reader.read(QUERY))
        await asyncio.wait_for(waiting.wait(), timeout=3)
        current = await reader.read(QUERY)
        release.set()
        assert (await delayed).positions[0] is original.positions[0]
        assert (await reader.read(QUERY)).positions[0] is current.positions[0]
        assert tags == [None, '"a"', '"a"', '"b"']


async def test_cache_partitions_and_removal_of_old_validator():
    tags = []

    async def handle(request):
        params = request.url.params
        tags.append(request.headers.get("If-None-Match"))
        query = RowQuery(row_key=params["row_key"], period_id=params.get("period_id"))
        doc = document([position()], query, limit=int(params["limit"]))
        headers = PIN if len(tags) == 4 else {**PIN, "etag": '"c"'}
        return httpx.Response(200, headers=headers, json=doc)

    async with opened(handle) as reader:
        await reader.read(QUERY)
        await reader.read(QUERY, limit=1)
        await reader.read(RowQuery(row_key=QUERY.row_key, period_id=None))
        await reader.read(QUERY)
        await reader.read(QUERY)
    async with opened(handle, route=ROUTE.model_copy(update={"user_id": "other"})) as reader:
        await reader.read(QUERY)
    assert tags == [None, None, None, '"c"', None, None]


async def test_single_recovery_budget_across_all_pages():
    tags = []
    points = [position(), position(1)]

    async def handle(request):
        tags.append(request.headers.get("If-None-Match"))
        if len(tags) in {3, 5}:
            return httpx.Response(304, headers={**PIN, "etag": '"wrong"'})
        doc = document(points, offset=int(request.url.params["offset"]), limit=1)
        return httpx.Response(200, headers={**PIN, "etag": '"ok"'}, json=doc)

    async with opened(handle) as reader:
        await reader.read(QUERY, limit=1)
        with pytest.raises(PublicationUnavailable, match="conditional"):
            await reader.read(QUERY, limit=1)
        assert tags == [None, None, '"ok"', None, '"ok"']


@pytest.mark.parametrize("status", [401, 403, 404, 409, 503, 304])
async def test_no_implicit_reopen_or_fallback(status):
    calls = []

    async def handle(request):
        calls.append(request)
        return httpx.Response(status)  # 304 without P is not recoverable.

    async with opened(handle) as reader:
        with pytest.raises(PermissionError if status in {401, 403} else PublicationUnavailable):
            await reader.read(QUERY)
        assert len(calls) == 1


@pytest.mark.parametrize("headers", [
    {}, {"FCB-Publication": ""}, {"FCB-Publication": "A,B"}, [("FCB-Publication", "a")] * 2,
])
async def test_missing_or_ambiguous_head(headers):
    store = Store()

    async def handle(request):
        assert request.method == "HEAD"
        return httpx.Response(200, headers=headers)

    async with httpx.AsyncClient(
        base_url="https://example.invalid", transport=httpx.MockTransport(handle),
    ) as client:
        with pytest.raises(PublicationUnavailable):
            await PinnedPositions.open(client, store, ROUTE, parent=0, now=lambda: 1)
        assert store.pin is None and not store.reserved


@pytest.mark.parametrize("fault", ["revoked", "expires_at", "expired", "changed"])
async def test_access_at_completion_and_after_cache_warmup(fault):
    store = Store()
    calls = []

    async def handle(request):
        calls.append(request)
        if len(calls) == 1:
            return httpx.Response(200, headers={**PIN, "etag": '"a"'}, json=document([position()]))
        if fault == "revoked":
            store.revoked = True
        elif fault == "changed":
            store.pin = store.pin.model_copy(update={"publication_id": "other"})
        else:
            store.clock = 200 if fault == "expires_at" else 201
        return httpx.Response(304, headers={**PIN, "etag": '"a"'})

    async with opened(handle, store) as reader:
        store.clock = 199
        await reader.read(QUERY)
        for _ in range(2):
            with pytest.raises(PermissionError):
                await reader.read(QUERY)
        assert len(calls) == 2


async def test_invalid_304_can_recover_once_without_a_validator():
    calls = []

    async def handle(request):
        calls.append(request.headers.get("if-none-match"))
        if len(calls) == 2:
            return httpx.Response(304, headers=PIN)
        return httpx.Response(200, headers={**PIN, "etag": '"a"'}, json=document([position()]))

    async with opened(handle) as reader:
        await reader.read(QUERY)
        assert (await reader.read(QUERY)).positions[0].cell == "D9"
        assert calls == [None, '"a"', None]


async def test_lost_reservation_never_receives_data():
    store = Store()

    async def handle(request):
        assert request.method == "HEAD" and store.reserved
        return httpx.Response(200, headers=PIN)

    async with httpx.AsyncClient(
        base_url="https://example.invalid", transport=httpx.MockTransport(handle),
    ) as client:
        with pytest.raises(PublicationUnavailable, match="assignment lost"):
            await PinnedPositions.open(client, store, ROUTE, parent=1, now=lambda: 1)
        assert store.pin is None and not store.reserved


@pytest.mark.parametrize("fault", ["switch", "coverage", "gone"])
async def test_same_publication_must_keep_membership_across_page_sizes(fault):
    async def handle(request):
        limit = int(request.url.params["limit"])
        if "position_id" in request.url.params:
            doc = document([], PositionQuery(position_id="id-0"))
        else:
            item = position(2) if limit == 1 and fault == "switch" else position()
            doc = document([item], limit=limit)
            if limit == 1 and fault == "coverage":
                doc["coverage"].update(state="unknown", exclusions=["missing block"])
        return httpx.Response(200, headers=PIN, json=doc)

    async with opened(handle) as reader:
        await reader.read(QUERY)
        with pytest.raises(PublicationUnavailable):
            if fault == "gone":
                await reader.read(PositionQuery(position_id="id-0"))
            else:
                await reader.read(QUERY, limit=1)


@pytest.mark.parametrize("reverse", [True, False])
@pytest.mark.parametrize(("case", "conflict"), [
    ("omitted_period", True), ("omitted_row", True), ("negative_id", True),
    ("partial_row", False), ("partial_id", False), ("partial_found", True),
    ("unknown_period", True), ("unknown_row", True), ("different_period", False),
    ("different_row", False), ("alternate", True), ("consistent", False),
])
async def test_complete_selection_consistent_with_other_filters_in_both_orders(
    case, conflict, reverse,
):
    a, b = position(), position(1)
    binding = b["bindings"][0]
    row = RowQuery(row_key=QUERY.row_key, period_id=None)
    direct = PositionQuery(position_id=b["position_id"])
    if case == "unknown_period":
        binding["period_id"] = absent()
    if case == "unknown_row":
        binding["row_key"] = absent()
    if case == "different_period":
        binding["period_id"]["value"] = "2036"
    if case == "different_row":
        binding["row_key"]["value"] = "other"
    if case == "alternate":
        b["bindings"].append({**binding, "binding_id": "second"})
        b["matched"].append("second")
        binding["row_key"] = {**binding["row_key"], "value": "another"}
    if case in {"negative_id", "partial_id"}:
        first, second = document([a, b], row), document([], direct)
    elif case in {"omitted_period", "partial_row", "consistent"}:
        first = document([a, b], row)
        second = document([a, b] if case == "consistent" else [a])
    else:
        first, second = document([b], direct), document([])
    if case in {"partial_row", "partial_id", "partial_found"}:
        incomplete = first if case == "partial_found" else second
        incomplete["coverage"].update(state="partial", exclusions=["hidden block"])
    docs = [first, second]
    if reverse:
        docs.reverse()

    async def handle(request):
        return httpx.Response(200, headers=PIN, json=docs.pop(0))

    selectors = [
        direct if "position_id" in doc["selection"] else RowQuery(**doc["selection"])
        for doc in docs
    ]
    async with opened(handle) as reader:
        await reader.read(selectors[0])
        if conflict:
            with pytest.raises(PublicationUnavailable):
                await reader.read(selectors[1])
        else:
            await reader.read(selectors[1])
