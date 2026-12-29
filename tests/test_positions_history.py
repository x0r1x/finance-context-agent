"""Resolution starts from the actual display, including its order and hidden subset."""

import asyncio
from copy import deepcopy

import httpx
import pytest

from finance_context_agent.agent.positions.history import (
    ClarificationRequired,
    Display,
    Predicate,
    Selection,
    restore,
)
from finance_context_agent.agent.positions.reading import Assignment
from finance_context_agent.agent.positions.schema import PositionQuery, Unit, parse
from finance_context_agent.agent.positions.transport import PinnedPositions, PublicationUnavailable
from tests.positions_cases import PIN, QUERY, Store, document, opened, position


async def save(tmp_path, points, *, order=(2, 0), predicate=None, physical=False):
    async def handle(request):
        return httpx.Response(200, headers=PIN, json=document(points))

    async with opened(handle) as reader:
        reading = await reader.read(QUERY)
        refs = tuple(reading.reference(p.position_id, physical=physical) for p in reading.positions)
        selected = Selection(
            request_id="choose", question="Каковы суммы с НДС?", version=1, scenario_id="root",
            mode="predicate" if predicate else "explicit", predicate=predicate,
            scope=reading, ordered=refs,
        )
        display = Display(
            response_id="result", scenario_id="view", selection=selected, hidden=(refs[1],),
            rows=("payments",), columns=tuple(f"col-{i}" for i in order),
            shown=tuple(refs[i] for i in order),
        )
        (tmp_path / "assignment").write_text(reader.assignment.model_dump_json())
        (tmp_path / "display").write_text(display.model_dump_json(), encoding="utf-8")


def assignment(tmp_path):
    return parse(Assignment, (tmp_path / "assignment").read_bytes())


@pytest.mark.parametrize(("order", "expected"), [((0, 2), "D11"), ((2, 0), "D9")])
@pytest.mark.parametrize("physical", [True, False])
async def test_display_and_direct_position_survive_cold_reload(tmp_path, order, expected, physical):
    points = [position(), position(1), position(2, "EUR")]
    for p in points:
        other = deepcopy(p["bindings"][0])
        other["binding_id"] = "alternate"
        other["period_id"]["value"] = "other"
        p["bindings"].append(other)
    await save(tmp_path, points, order=order, physical=physical)
    store = Store()
    store.pin = assignment(tmp_path)

    async def handle(request):
        assert request.method == "GET" and "if-none-match" not in request.headers
        assert request.headers["FCB-Publication"] == store.pin.publication_id
        item = points[order[1]]
        assert request.url.params["position_id"] == item["position_id"]
        item["matched"].append("alternate")
        query = PositionQuery(position_id=item["position_id"])
        return httpx.Response(200, headers=PIN, json=document([item], query))

    async with httpx.AsyncClient(
        base_url="https://example.invalid", transport=httpx.MockTransport(handle),
    ) as client:
        reader = PinnedPositions(client, store, store.pin, now=lambda: 150)
        saved = (tmp_path / "display").read_bytes()
        display, direct = await restore(reader, saved, response_id="result", ordinal=2)
        assert (display.at(2).binding_id is None) == physical
        assert direct.cell == expected and len(direct.matched) == 2
        assert display.selection.scope.resolve(display.at(2)).matched == (f"bind_{order[1]}",)
        assert display.hidden[0].position_id == "id-1"
        assert [ref.position_id for ref in display.selection.ordered] == ["id-0", "id-1", "id-2"]
        assert display.scenario_id == "view" and display.selection.scenario_id == "root"
        with pytest.raises(ClarificationRequired):
            display.selection.for_reselection()
        for payload, response, ordinal in ((None, "result", 2), (saved, "wrong", 2),
                                           (saved, "result", 3)):
            with pytest.raises(ClarificationRequired):
                await restore(reader, payload, response_id=response, ordinal=ordinal)
        store.revoked = True
        with pytest.raises(PermissionError):
            await restore(reader, saved, response_id="result", ordinal=1)


@pytest.mark.parametrize("fault", ["amount", "unit", "header", "owner", "issuer", "gone", "time"])
async def test_no_rebinding_after_restart(tmp_path, fault):
    points = [position(), position(1), position(2, "EUR")]
    await save(tmp_path, points)
    store = Store()
    store.pin = assignment(tmp_path)
    if fault == "issuer":
        other = store.pin.route.model_copy(update={"publisher": "other"})
        store.pin = store.pin.model_copy(update={"route": other})
    calls = []

    async def handle(request):
        calls.append(request)
        assert request.method == "GET" and request.url.params["position_id"] == "id-0"
        p = points[0]
        if fault == "amount":
            p = position(raw="8.5")
        if fault == "unit":
            p["evidence"][3]["cell"] = "C11"
        if fault == "header":
            p["evidence"][2]["text"] = "2032"
        if fault == "owner":
            p["bindings"][0]["owner_id"]["value"] = "other"
        query = PositionQuery(position_id="id-0")
        doc = document([] if fault == "gone" else [p], query)
        return httpx.Response(200, headers=PIN, json=doc)

    async with httpx.AsyncClient(
        base_url="https://example.invalid", transport=httpx.MockTransport(handle),
    ) as client:
        now = 200 if fault == "time" else 1
        reader = PinnedPositions(client, store, store.pin, now=lambda: now)
        saved = (tmp_path / "display").read_bytes()
        with pytest.raises(PermissionError if fault == "time" else PublicationUnavailable):
            await restore(reader, saved, response_id="result", ordinal=2)
        assert len(calls) == (0 if fault in {"time", "issuer"} else 1)


@pytest.mark.parametrize("order", ["cold", "warm", "concurrent"])
@pytest.mark.parametrize("fault", ["unit", "missing", "evidence", "producer"])
async def test_failed_restore_never_publishes_its_body_or_validator(tmp_path, order, fault):
    points = [position(), position(1), position(2, "EUR")]
    await save(tmp_path, points, order=(0, 2))
    store = Store()
    store.pin = assignment(tmp_path)
    saved = (tmp_path / "display").read_bytes()
    direct = PositionQuery(position_id="id-2")
    tags = []
    waiting, release = asyncio.Event(), asyncio.Event()

    async def handle(request):
        assert request.url.params["position_id"] == direct.position_id
        tags.append(request.headers.get("If-None-Match"))
        doc = document(points[-1:], direct)
        if len(tags) == (2 if order == "warm" else 1):
            if order == "concurrent":
                waiting.set()
                await release.wait()
            if fault == "producer":
                doc["publication"]["producer_version"] = "other"
            elif fault == "missing":
                doc = document([], direct)
            elif fault == "unit":
                doc = document([position(2, "USD")], direct)
            else:
                doc = deepcopy(doc)
                doc["positions"][0]["evidence"][3]["cell"] = "C19"
            return httpx.Response(200, headers={**PIN, "etag": '"rejected"'}, json=doc)
        if tags[-1]:
            return httpx.Response(304, headers={**PIN, "etag": tags[-1]})
        return httpx.Response(200, headers={**PIN, "etag": '"valid"'}, json=doc)

    async with httpx.AsyncClient(
        base_url="https://example.invalid", transport=httpx.MockTransport(handle),
    ) as client:
        reader = PinnedPositions(client, store, store.pin, now=lambda: 150)
        if order == "warm":
            await reader.read(direct)
        attempt = asyncio.create_task(restore(reader, saved, response_id="result", ordinal=2))
        if order == "concurrent":
            await asyncio.wait_for(waiting.wait(), timeout=3)
            await reader.read(direct)
            release.set()
        with pytest.raises(PublicationUnavailable):
            await attempt
        current = await reader.read(direct)
        assert current.point("id-2").selected().measure.numerator.value.code == "EUR"
        _, restored = await restore(reader, saved, response_id="result", ordinal=2)
        assert restored == current.point("id-2")
        assert tags[-2:] == [None if order == "cold" else '"valid"', '"valid"']
        assert '"rejected"' not in tags


@pytest.mark.parametrize("threshold", ["9", "10"])
async def test_distinct_predicates_can_produce_the_same_selection(tmp_path, threshold):
    criterion = Predicate(
        operator="lt", threshold=threshold, unit=Unit(family="currency", code="USD"),
        denominator=None, space="base", policy_version="policy-1",
    )
    points = [position(), position(1), position(2)]
    await save(tmp_path, points, order=(2,), predicate=criterion)
    display = parse(Display, (tmp_path / "display").read_bytes())
    predicate, scope = display.selection.for_reselection()
    assert predicate.threshold == threshold
    assert len(scope.positions) == len(display.selection.ordered) == 3
    assert display.shown == (display.selection.ordered[2],)
    assert len(display.hidden) == 1
    with pytest.raises(ClarificationRequired):
        display.at(2)
    with pytest.raises(ValueError, match="invented"):
        Selection.model_validate({**display.selection.model_dump(), "mode": "explicit"})
    with pytest.raises(ValueError, match="hidden"):
        Display.model_validate({**display.model_dump(), "hidden": display.shown})
