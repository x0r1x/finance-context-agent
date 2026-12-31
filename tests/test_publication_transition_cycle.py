"""One decision per intent, including lost deliveries and a declined registry revision."""

import hashlib
from functools import partial
from types import SimpleNamespace

import httpx
import pytest
from langgraph.checkpoint.memory import InMemorySaver

from finance_context_agent.agent import domain
from finance_context_agent.agent.adapters.positions import PinnedBook, PositionBooks
from finance_context_agent.agent.domain import Open, Publication, Reply
from finance_context_agent.agent.loop import run_analysis
from finance_context_agent.agent.memory.checkpoint import ScenarioMemory
from finance_context_agent.agent.memory.scenario import Conflict
from finance_context_agent.agent.positions.reading import Assignment
from finance_context_agent.agent.positions.schema import PositionQuery
from finance_context_agent.agent.positions.transport import PinnedPositions, PublicationUnavailable
from finance_context_agent.agent.verify.position_operations import Policy
from finance_context_agent.agent.verify.positions import Dimension
from tests.agent_cases import OWNER, command
from tests.positions_cases import QUERY, ROUTE, UNITS, Store, document, position
from tests.test_agent_loop import script
from tests.test_chat_engines import _app, _send
from tests.test_redis_checkpoint import redis_url as redis_url

SCOPE = OWNER.model_copy(update={"job_id": ROUTE.job_id})
ROUTING = ROUTE.model_copy(update={**SCOPE.model_dump(), "sheet_order": ("Реестр",)})


def assignment(n):
    return Assignment(
        route=ROUTING, publication_id=f"release-{n}", revision=n, producer_version="test-v2",
        schema_version="positions-1",
        endpoint_sha256=hashlib.sha256(b"https://example.invalid/").hexdigest(),
    )


def restart(store, books):
    app, _ = _app("v2", store)
    return ScenarioMemory(
        SCOPE, graph=app.state.v2_graph, lock=app.state.lock, settings=app.state.settings,
        reader=books, clock=lambda: 100,
    )


async def seed():
    store = InMemorySaver()
    app, _ = _app("v2", store)
    assert (await _send(app, job_id=SCOPE.job_id)).status_code == 200
    return store


async def test_only_the_live_reader_may_return_a_complete_chain_of_replacements():
    first, second, third, current = map(assignment, range(1, 5))
    store = Store()
    store.pin = current
    async with httpx.AsyncClient(base_url="https://example.invalid/") as http:
        reader = PinnedPositions(http, store, current, now=lambda: 100)
        with pytest.raises(PublicationUnavailable):
            await reader.superseded(first)
        chain = ((second, "a" * 64), (third, "b" * 64))

        async def recover(parent, target):
            assert (parent, target) == (first, current)
            return receipts

        store.superseded = recover
        receipts = chain
        assert await reader.superseded(first) == chain
        foreign = third.model_copy(update={"route": ROUTING.model_copy(update={"thread": "x"})})
        for invalid in (
            chain[:1], chain[::-1], (chain[0], (third, chain[0][1])),
            (chain[0], (foreign, chain[1][1])), (chain[0], (third, "")),
        ):
            receipts = invalid
            with pytest.raises(PublicationUnavailable):
                await reader.superseded(first)
        receipts = chain
        store.revoked = True
        with pytest.raises(PermissionError):
            await reader.superseded(first)
        store.revoked, store.historical = False, True
        with pytest.raises(PublicationUnavailable):
            await reader.superseded(first)


@pytest.mark.parametrize("before_get", [False, True])
async def test_recover_replaced_pin_before_preview_once_even_if_delivery_fails(
    redis_url, monkeypatch, before_get,
):
    registry = pytest.importorskip("tests.test_position_registry")
    gate = pytest.importorskip("finance_context_agent.agent.verify.position_gate")
    if not hasattr(domain, "FactReference"):
        pytest.skip("requires position consumers")
    authority = registry.Authority(**ROUTING.model_dump(exclude={"expires_at"}))
    publisher = registry.Publisher()
    store = await seed()
    factory = partial(gate.PositionGate, dictionaries=UNITS, policy=Policy(
        version="v", producer_version="test-v2", concepts=[], perimeters=[], calendars=[],
        supported=[("value", Dimension(kind="money", numerator=("currency", "USD")))],
    ))

    async def serve(request):
        if (before_get and request.method == "GET"
                and request.headers["FCB-Publication"] == registry.P2):
            return httpx.Response(503)
        return await publisher(request)

    async def load(reader):
        return await PinnedBook.load(
            reader, {QUERY: frozenset({("axis", 0), ("axis", 1)})}, make_gate=factory,
        )

    async with registry.worker(redis_url, serve, authority) as (http, reg, _):
        old = await load(await registry.initial(http, reg, authority))
        first = old.gate.reader.assignment
        m = restart(store, PositionBooks(old))
        start = command((await m.history()).restore(), "first", Open(
            publication=old.book.publication, branch=first.route.branch,
        ))
        await m.commit(start, Reply(text=""), proposed=await m.preview(start))
        original = await m.history()
        publisher.current = registry.P2
        middle = await reg.refresh(http, first, publication_id=registry.P2, request_id="middle")
        if before_get:
            with pytest.raises(PublicationUnavailable, match="503"):
                await load(middle)
        else:
            await load(middle)  # Crash before the first preview, even after a valid GET.
        second = middle.assignment
        assert (second.producer_version is None) == before_get

    async with registry.worker(redis_url, serve, authority) as (http, reg, _):
        assert await reg.load(authority.route, revision=2) == second
        publisher.current = "third"
        latest = await load(await reg.refresh(
            http, second, publication_id="third", request_id="latest",
        ))
        first_history = await load(await reg.history(http, first))
        items = [latest, first_history]
        if not before_get:
            archived = await load(await reg.history(http, second))
            items.append(archived)
            late = command(original.restore(), "late", Open(
                publication=archived.book.publication, branch="Too late",
            ))
            with pytest.raises(PublicationUnavailable, match="historical"):
                await restart(store, PositionBooks(*items)).preview(late)

        m = restart(store, PositionBooks(*items))
        save = m._save

        async def revoke(journal):
            authority.denied.add(registry.P2)
            await save(journal)

        monkeypatch.setattr(m, "_save", revoke)
        with pytest.raises(PermissionError):
            await m.history()
        assert await restart(store, PositionBooks(first_history)).history() == original
        authority.denied.clear()

        async def lose(journal):
            await save(journal)
            raise ConnectionError("lost cancellation receipt")

        monkeypatch.setattr(m, "_save", lose)
        with pytest.raises(ConnectionError, match="lost cancellation"):
            await m.history()
        session = restart(store, PositionBooks(*reversed(items)))
        recovered = await session.history()
        assert recovered == await session.history()
        assert recovered.turns[:-1] == original.turns and not recovered.pending
        receipt = recovered.turns[-1]
        assert receipt.opening_pin == second and receipt.status == "cancelled"
        assert not receipt.root and not receipt.request.question
        assert await session.cancel(receipt.request) == receipt
        assert recovered.restore().current == original.restore().current
        update = command(recovered.restore(), "accept", Open(
            publication=latest.book.publication, branch="Актуальная оценка",
        ))
        proposal = await session.preview(update)
        result = await session.commit(update, Reply(text=""), proposed=proposal)
        assert result == await session.commit(update, Reply(text=""), proposed=proposal)
        saved = await restart(store, PositionBooks(first_history, latest)).history()
        assert saved.restore().current.publication == latest.book.publication
        assert saved.turns == (*original.turns, receipt, result)


async def test_interrupted_read_preserves_exact_reservation_and_cancel_needs_no_new_read():
    pin = assignment(1)
    publication = Publication(
        publisher=ROUTING.publisher, publication_id=pin.publication_id,
        file_id=ROUTING.source_sha256, job_id=ROUTING.job_id,
        schema_version=pin.schema_version, expires_at=ROUTING.expires_at,
    )

    class Interrupted(PositionBooks):
        async def allowed(self, scope, ref):
            return scope == SCOPE and ref == publication

        def opening(self, request, state, journal, saved=None):
            assert saved in (None, pin)
            return SimpleNamespace(gate=SimpleNamespace(reader=self))

        assignment = pin

        async def authorize_open(self):
            pass

        async def read(self, scope, ref):
            raise TimeoutError("interrupted")

    store = await seed()
    memory = restart(store, Interrupted())
    intent = command((await memory.history()).restore(), "start", Open(
        publication=publication, branch=ROUTING.branch,
    ))
    with pytest.raises(TimeoutError):
        await memory.preview(intent)
    pending = (await restart(store, Interrupted()).history()).pending
    assert pending.request == intent and pending.opening_pin == pin and not pending.preview
    result = await restart(store, PositionBooks()).cancel(intent)
    assert result.opening_pin == pin and result.status == "cancelled" and not result.root
    assert await restart(store, PositionBooks()).cancel(intent) == result
    with pytest.raises(Conflict, match="cancelled"):
        await restart(store, PositionBooks()).commit(intent, Reply(text=""))


@pytest.mark.parametrize("decline", [False, True])
async def test_registry_receipt_and_scenario_parent_survive_a_lost_reply(monkeypatch, decline):
    gate = pytest.importorskip("finance_context_agent.agent.verify.position_gate")
    if not hasattr(domain, "FactReference"):
        pytest.skip("requires position consumers")
    store = await seed()
    values = {"release-1": "8", "release-2": "11", "release-3": "19"}
    factory = partial(
        gate.PositionGate, dictionaries=UNITS, policy=Policy(
            version="v", producer_version="test-v2", concepts=[], perimeters=[], calendars=[],
            supported=[("value", Dimension(kind="money", numerator=("currency", "USD")))],
        ),
    )

    async def send(request):
        release = request.headers["FCB-Publication"]
        key = request.url.params.get("position_id")
        query = PositionQuery(position_id=key) if key else QUERY
        body = document([position(raw=values[release])], query)
        body["publication"]["publication_id"] = release
        return httpx.Response(200, headers={"FCB-Publication": release}, json=body)

    async with httpx.AsyncClient(
        base_url="https://example.invalid/", transport=httpx.MockTransport(send),
    ) as http:
        async def load(revision):
            registry = Store()
            registry.pin = assignment(revision)
            reader = PinnedPositions(http, registry, registry.pin, now=lambda: 100)
            return await PinnedBook.load(
                reader, {QUERY: frozenset({("axis", 0)})}, make_gate=factory,
            )

        retained = []
        for n, name in enumerate((ROUTING.branch, "Перенос", "Next"), 1):
            item = await load(n)
            books = PositionBooks(*retained, item)
            memory = restart(store, books)
            old = (await memory.history()).restore()
            intent = command(old, name, Open(publication=item.book.publication, branch=name))
            proposal = await memory.preview(intent)
            assert (await memory.history()).pending.opening_pin == assignment(n)
            cancelled = n == 2 and decline

            async def decide(session, cancelled=cancelled, intent=intent, proposal=proposal):
                if cancelled:
                    return await session.cancel(intent)
                return await session.commit(intent, Reply(text=""), proposed=proposal)

            write = memory._save

            async def disconnect(journal, write=write):
                await write(journal)
                raise ConnectionError("lost receipt")

            monkeypatch.setattr(memory, "_save", disconnect)
            with pytest.raises(ConnectionError):
                await decide(memory)
            receipt = await decide(restart(store, books))
            assert receipt == await decide(restart(store, books))
            assert receipt.opening_pin == assignment(n)
            if cancelled:
                assert receipt.status == "cancelled" and not receipt.root
                assert (await memory.history()).restore().current == old.current
                continue  # Discard the declined catalogue entirely, including on restart.
            retained.append(await load(n))
            session = restart(store, PositionBooks(*reversed(retained)))
            state = (await session.history()).restore()
            assert state.current.parent == old.active
            request = command(state, f"read-{n}", question="Покажи оплату за 2031 год")
            claim = {"key": "payment", "left": "s1"}
            amount = values[item.book.publication.publication_id]
            model = script(
                ("read_rows", {"row_keys": [QUERY.row_key]}),
                ("plan_claims", {"claims": [claim]}),
                ("finish", {"drafts": [dict(**claim, value=amount, unit="USD")]}),
            )
            answer = await run_analysis(session, request, item.book, model)
            assert answer.verification and f"{amount} USD" in answer.reply.text
            assert await run_analysis(
                restart(store, PositionBooks(*retained)), request, item.book, script(),
            ) == answer
