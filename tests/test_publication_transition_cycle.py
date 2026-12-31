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
from finance_context_agent.agent.positions.transport import PinnedPositions
from finance_context_agent.agent.verify.position_operations import Policy
from finance_context_agent.agent.verify.positions import Dimension
from tests.agent_cases import OWNER, command
from tests.positions_cases import QUERY, ROUTE, UNITS, Store, document, position
from tests.test_agent_loop import script
from tests.test_chat_engines import _app, _send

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
