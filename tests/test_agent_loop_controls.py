"""End-to-end controls at the boundary between model proposals and saved turns."""

from decimal import Decimal

import pytest
from langgraph.checkpoint.memory import InMemorySaver

from finance_context_agent.agent.loop import run_analysis
from finance_context_agent.agent.memory.scenario import Conflict
from finance_context_agent.agent.tools.book import Book, Row
from tests.agent_cases import A, Books, command, initial, restart, series
from tests.fakes import ScriptedModel

# The two balances are equal. Only the second one belongs to the requested year.
BALANCES = series(
    ("14.99999999", "14.99999999"), row="cash", sheet="Резервы",
    unit="KZT", first=2038, col="M", number=41,
)
FLOOR = series(
    ("15",), row="floor", sheet="Резервы", unit="KZT", first=2039, col="N", number=77,
)
BOOK = Book(publication=A, rows=(
    Row(row_key="floor", sheet="Резервы", label="Минимальный остаток", facts=FLOOR),
    Row(row_key="cash", sheet="Резервы", label="Остаток на счёте", facts=BALANCES),
))


@pytest.fixture
async def opened():
    saver = InMemorySaver()
    reader = Books(FLOOR + BALANCES)
    memory = await initial(saver, reader)
    return memory, reader, saver


def _script(*steps):
    model = ScriptedModel()
    for index, (tool, args) in enumerate(steps):
        model.push_tools([{"id": f"step-{index}", "name": tool, "arguments": args}])
    return model


async def test_corrected_shortfall_is_saved_once_with_the_original_operands(opened):
    memory, _, _ = opened
    before = await memory.history()
    request = command(before.restore(), "delta", question="Остаток минус минимум за 2039 год?")
    claim = {"key": "delta", "left": "c1", "operation": "value"}
    model = _script(
        ("find_rows", {"query": "остаток"}),
        ("read_rows", {"row_keys": ["cash", "floor"], "periods": ["2039"]}),
        ("calculate", {"expression": "x - y", "bindings": {"y": "s2", "x": "s1"}}),
        ("plan_claims", {"claims": [claim]}),
        ("finish", {"drafts": [dict(claim, value="0.01", unit="KZT")]}),
        ("finish", {"drafts": [dict(claim, value="-0.01", unit="KZT")]}),
    )

    turn = await run_analysis(memory, request, BOOK, model)

    assert not model.queue
    assert (await memory.history()).turns == (*before.turns, turn)
    assert not turn.reply.gaps
    assert "-0,01 KZT" in turn.reply.text
    checked, = turn.verification.accepted
    calculation, = turn.reply.calculations
    assert checked.value == calculation.result == Decimal("-0.01")
    assert calculation.origin.request_key == request.key
    assert tuple(item.fact for item in calculation.operands) == (BALANCES[1], FLOOR[0])


@pytest.mark.parametrize("submitted", ["s1", "s2"], ids=["correct-year", "same-value-wrong-year"])
async def test_repeated_read_cannot_reassign_the_year_of_a_planned_claim(opened, submitted):
    memory, _, _ = opened
    request = command(
        (await memory.history()).restore(), "both",
        question="Покажи остаток на счёте и обязательный минимум за 2039 год.",
    )
    cash = {"key": "balance", "left": "s1", "operation": "value"}
    floor = {"key": "required", "left": "s3", "operation": "value"}
    finish = ("finish", {"drafts": [
        dict(cash, left=submitted, value="14999999.99", unit="KZT"),
        dict(floor, value="15000000", unit="KZT"),
    ]})
    attempts = (finish,) if submitted == "s1" else (finish, finish)
    model = _script(
        ("read_rows", {"row_keys": ["cash"], "periods": ["2039", "2038"]}),
        ("read_rows", {"row_keys": ["cash", "floor"], "periods": ["2039"]}),
        ("plan_claims", {"claims": [cash, floor]}),
        *attempts,
    )

    turn = await run_analysis(memory, request, BOOK, model)

    assert (await memory.history()).find(request) == turn
    balance, minimum = turn.verification.decisions
    assert minimum.checked.value == Decimal("15000000")
    assert "Резервы!N77, 2039" in turn.reply.text
    assert "M41" not in turn.reply.text
    facts = {item.fact for item in turn.reply.evidence}
    if submitted == "s1":
        assert balance.checked.value == Decimal("14999999.99")
        assert "Остаток на счёте (Резервы!N41, 2039)" in turn.reply.text
        assert facts == {BALANCES[1], FLOOR[0]}
        assert not turn.reply.gaps
    else:
        assert balance.checked is None and balance.binding
        assert turn.reply.gaps
        assert "14999999" not in turn.reply.text
        assert facts == {FLOOR[0]}


async def test_replay_after_restart_checks_access_and_intent_before_contacting_model(opened):
    memory, reader, saver = opened
    request = command(
        (await memory.history()).restore(), "cash", question="Cash balance in 2039?",
    )
    claim = {"key": "cash", "left": "s1", "operation": "value"}
    model = _script(
        ("read_rows", {"row_keys": ["cash"], "periods": ["2039"]}),
        ("plan_claims", {"claims": [claim]}),
        ("finish", {"drafts": [dict(claim, value="14999999.99", unit="KZT")]}),
    )
    original = await run_analysis(memory, request, BOOK, model)
    assert tuple(item.fact for item in original.reply.evidence) == (BALANCES[1],)
    saved = await memory.history()

    restored = restart(saver, reader)
    unused = ScriptedModel()
    reader.denied.add(A)
    fresh = command(saved.restore(), "new", question="Cash balance in 2038?")
    with pytest.raises(PermissionError):
        await run_analysis(restored, fresh, BOOK, unused)
    with pytest.raises(PermissionError):
        await run_analysis(restored, request, BOOK, unused)
    reader.denied.clear()
    changed = request.model_copy(update={"question": "Cash balance in 2038?"})
    with pytest.raises(Conflict):
        await run_analysis(restored, changed, BOOK, unused)
    assert await run_analysis(restored, request, BOOK, unused) == original
    assert not unused.seen
    assert await restored.history() == saved
