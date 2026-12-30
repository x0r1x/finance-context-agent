"""Joint contract for the three sibling components on a synthetic publication."""

from functools import partial

import httpx
import pytest
from langgraph.checkpoint.memory import InMemorySaver

from finance_context_agent.agent import domain
from finance_context_agent.agent.adapters.positions import PinnedBook, PositionBooks
from finance_context_agent.agent.domain import Open, Reply
from finance_context_agent.agent.loop import run_analysis
from finance_context_agent.agent.memory.checkpoint import ScenarioMemory
from finance_context_agent.agent.memory.history import Turn
from finance_context_agent.agent.memory.scenario import Conflict
from finance_context_agent.agent.positions.schema import PositionQuery
from finance_context_agent.agent.verify.position_operations import Policy
from finance_context_agent.agent.verify.positions import Dimension
from tests.agent_cases import OWNER, command
from tests.positions_cases import PIN, QUERY, ROUTE, UNITS, document, opened, position
from tests.test_agent_loop import script
from tests.test_chat_engines import _app, _send


async def test_joint_catalogue_commit_and_replay():
    # On a standalone branch the missing sibling is reported explicitly.
    gate = pytest.importorskip("finance_context_agent.agent.verify.position_gate")
    if not hasattr(domain, "FactReference"):
        pytest.skip("requires position consumers")
    scope = OWNER.model_copy(update={"job_id": ROUTE.job_id})
    route = ROUTE.model_copy(update={**scope.model_dump(), "sheet_order": ("Реестр",)})
    points = [position(0, "EUR"), position(1, "USD")]
    calls = []

    async def dispatch(request):
        key = request.url.params.get("position_id")
        calls.append(key)
        if key is None:
            data = document(points)
        else:
            data = document([p for p in points if p["position_id"] == key],
                            PositionQuery(position_id=key))
        return httpx.Response(200, headers=PIN, json=data)

    policy = Policy(
        version="policy", producer_version="test-v2", concepts=[], perimeters=[], calendars=[],
        supported=[("value", Dimension(kind="money", numerator=("currency", code)))
                   for code in ("USD", "EUR")],
    )
    saver = InMemorySaver()
    async with opened(dispatch, route=route) as reader:
        item = await PinnedBook.load(
            reader, {QUERY: frozenset({("axis", 0), ("axis", 1)})},
            make_gate=partial(gate.PositionGate, dictionaries=UNITS, policy=policy),
        )

        def session(app):
            return ScenarioMemory(
                scope, graph=app.state.v2_graph, lock=app.state.lock, settings=app.state.settings,
                reader=PositionBooks(item), clock=lambda: 100,
            )

        app, _ = _app("v2", saver)
        assert (await _send(app, job_id=scope.job_id)).status_code == 200
        memory = session(app)
        action = Open(publication=item.book.publication, branch=route.branch)
        op = command((await memory.history()).restore(), "start", action)
        assert await memory.preview(op) == item.facts
        await memory.commit(op, Reply(text=""), proposed=item.facts)
        req = command((await memory.history()).restore(), "query", question="Обе оплаты за 2031")
        previous = await memory.history()
        unproven = Turn(request=req, job_id=scope.job_id, reply=Reply(text="EUR 17"))
        with pytest.raises(Conflict, match="unverified position history"):
            memory._check_dialog(previous.append(unproven))
        with pytest.raises(Conflict, match="requires verification"):
            await memory.commit(req, Reply(text="EUR 17"))
        async with memory.analysis_turn() as turn:
            with pytest.raises(ValueError, match="server fallback"):
                await turn.commit(req, Reply(text="EUR 17", gaps=("unsupported",)))
        claims = [{"key": "first", "left": "s2"}, {"key": "second", "left": "s1"}]
        model = script(
            ("read_rows", {"row_keys": [QUERY.row_key]}),
            ("plan_claims", {"claims": claims}),
            ("finish", {"drafts": [dict(**c, value="8.50", unit=u) for c, u in
                                   zip(claims, ("USD", "EUR"), strict=True)]}),
        )
        saved = await run_analysis(memory, req, item.book, model)
        assert saved.verification.position_proof
        previous = await memory.history()
        assert (await _send(app, "Статус обработки", job_id=scope.job_id)).status_code == 409
        assert await memory.history() == previous
        assert calls[0] is None and sorted(calls[1:]) == ["id-0", "id-1"]
        restarted = session(_app("v2", saver)[0])
        assert (await restarted.history()).restore().shown_point(2) == item.facts[0]
        calls.clear()
        assert await run_analysis(restarted, req, item.book, script()) == saved
        assert sorted(calls) == ["id-0", "id-1"]
