"""Read-only analysis through the real journal, calculator and verification boundary."""

import asyncio
import json
from decimal import Decimal

import httpx
import pytest
from langgraph.checkpoint.memory import InMemorySaver

from finance_context_agent.agent.domain import Amend, Reply
from finance_context_agent.agent.loop import Trace, run_analysis
from finance_context_agent.agent.memory.scenario import Conflict
from finance_context_agent.agent.tools.book import Book, Row
from finance_context_agent.clients.llm import ModelError, OpenAIChat
from tests.agent_cases import A, B, Books, change, command, initial, series
from tests.fakes import ScriptedModel


def script(*steps):
    model = ScriptedModel()
    for index, (name, args) in enumerate(steps):
        model.push_tools([{"id": f"op-{index}", "name": name, "arguments": args}])
    return model


def value(key, left, amount):
    return {"key": key, "left": left, "value": str(amount), "unit": "RUB"}


@pytest.fixture
async def opened():
    flow = series([149, 147], row="flows", col="C", number=11)
    debt = series([96, 105], row="payments", col="C", number=24)
    reader = Books(flow + debt)
    session = await initial(InMemorySaver(), reader)
    book = Book(publication=A, rows=(
        Row(sheet="Прогноз", row_key="flows", label="Чистый поток (без НДС)", facts=flow),
        Row(sheet="Прогноз", row_key="payments", label="Debt service", facts=debt),
    ))
    history = await session.history()
    req = command(history.restore(), "q", question="Посчитай запас на 2028 год при норме 1,3.")
    return session, reader, book, req


async def test_wire_format_end_to_end_no_provider_or_hidden_answer(opened):
    session, _, book, req = opened
    before = await session.history()
    payloads = []
    tools = [
        ("book_overview", {}),
        ("find_rows", {"limit": 1}),
        ("find_rows", {"limit": 1, "offset": 1}),
        ("read_rows", {"row_keys": ["flows", "payments"], "periods": ["2028"]}),
        ("calculate", {"expression": "a - 1.3*b", "bindings": {"a": "s1", "b": "s2"}}),
        ("plan_claims", {"claims": [{"key": "headroom", "left": "c1"}]}),
        ("finish", {"drafts": [value("headroom", "c1", "-10500000")]}),
        ("finish", {"drafts": [value("headroom", "c1", "10500000")]}),
    ]

    def respond(request):
        payload = json.loads(request.content)
        assert not {"max_tokens", "max_completion_tokens", "thinking"}.intersection(payload)
        assert {name for name, _ in tools} <= {t["function"]["name"] for t in payload["tools"]}
        i = len(payloads)
        last = payload["messages"][-1]
        if i:
            assert last["role"] == "tool" and last["tool_call_id"] == f"wire-{i - 1}"
            output = json.loads(last["content"])
            assert "error" not in output
            if i == 2:
                assert output["next_offset"] == 1 and "facts" not in output["rows"][0]
            if i == 4:
                first, second = output["observations"]
                assert first["position"]["cell"] == "D11" and first["value"] == "147000000"
                assert second["id"] == "s2" and second["position"]["cell"] == "D24"
            if i == 7:
                assert output["problems"][0]["value"]
        else:
            assert last == {"role": "user", "content": req.question}
            assert "10500000" not in str(payload) and "D11" not in str(payload)
        name, args = tools[i]
        payloads.append(payload)
        message = {"content": "Непроверенный текст 999999", "tool_calls": [{
            "id": f"wire-{i}", "type": "function",
            "function": {"name": name, "arguments": json.dumps(args)},
        }]}
        return httpx.Response(200, json={"choices": [{"message": message}]})

    trace = Trace()
    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
        model = OpenAIChat("https://example.invalid", "test", "script", client=client)
        turn = await run_analysis(session, req, book, model, trace=trace)
    assert trace.outcome == "verified" and trace.model_calls == len(tools) == len(trace.events)
    assert turn.reply.calculations[0].result == Decimal("10500000")
    assert "10500000 RUB" in turn.reply.text
    assert "999999" not in turn.model_dump_json()
    assert (await session.history()).turns == (*before.turns, turn)

    later = command((await session.history()).restore(), "follow", question="А за предыдущий год?")
    model = script(
        ("read_rows", {"row_keys": ["flows", "payments"], "periods": ["2027"]}),
        ("calculate", {"expression": "a - 1.3*b", "bindings": {"a": "s1", "b": "s2"}}),
        ("plan_claims", {"claims": [{"key": "headroom", "left": "c1"}]}),
        ("finish", {"drafts": [value("headroom", "c1", 24200000)]}),
    )
    prior = await run_analysis(session, later, book, model)
    previous = json.loads(model.seen[0]["messages"][-2]["content"])
    method, = previous["previous_calculations"]
    assert method["expression"] == "a - 1.3*b"
    assert method["inputs"]["a"]["cell"] == "D11"
    assert prior.reply.calculations[0].result == Decimal("24200000")
    assert [e.fact.source.cell for e in prior.reply.evidence] == ["C11", "C24"]


async def test_progress_can_exceed_old_search_and_correction_limits():
    facts = series(range(1, 19), row="revenue", first=2001, col="B", number=12)
    memory = await initial(InMemorySaver(), Books(facts))
    before = await memory.history()
    req = command(before.restore(), "query", question="Покажи ряд за все годы.")
    book = Book(publication=A, rows=(
        Row(sheet="Прогноз", row_key="revenue", label="Продажи", facts=facts),
    ))
    steps = [
        ("read_rows", {"row_keys": ["revenue"], "periods": [fact.source.period]})
        for fact in facts
    ]
    claims = [{"left": f"s{i}", "key": f"p{i}"} for i in range(1, 19)]
    steps.append(("plan_claims", {"claims": claims}))
    for fixed in range(1, 19):
        steps.append(("finish", {"drafts": [
            value(f"p{i}", f"s{i}", i * 1_000_000 if i <= fixed else 0) for i in range(1, 19)
        ]}))
    trace = Trace()
    result = await run_analysis(memory, req, book, script(*steps), trace=trace)
    assert trace.model_calls == 37 and trace.outcome == "verified"
    assert len(result.verification.accepted) == 18
    assert not result.reply.gaps and (await memory.history()).turns == (*before.turns, result)


async def test_technical_failures_and_cancellation_do_not_create_half_turns(opened):
    memory, _, book, req = opened
    original = await memory.history()
    with pytest.raises(ModelError):
        await run_analysis(memory, req, book, script(("book_overview", {})).fail())
    entered = asyncio.Event()

    class Hanging:
        async def complete(self, **kwargs):
            entered.set()
            await asyncio.Future()

    task = asyncio.create_task(run_analysis(memory, req, book, Hanging()))
    await asyncio.wait_for(entered.wait(), timeout=5)
    try:
        with pytest.raises(Conflict):
            await run_analysis(memory, req, book, ScriptedModel())
    finally:
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    assert await memory.history() == original
    retry = script(("stop", {"reason": "insufficient_data"}))
    result = await run_analysis(memory, req, book, retry)
    assert result.reply.gaps == ("insufficient_data",)
    assert not result.reply.evidence and not result.verification


async def test_stop_repeating_empty_text_tool_errors_or_same_snapshot(opened):
    memory, _, book, req = opened
    for i, model in enumerate((
        ScriptedModel().push_text("Ложный итог 888").push_text("Итог 777"),
        script(("calculate", {"expression": "x", "bindings": {"x": "s66"}}),
               ("calculate", {"expression": "x", "bindings": {"x": "s55"}})),
        script(("read_rows", {"row_keys": ["flows"]}), ("read_rows", {"row_keys": ["flows"]})),
    )):
        new = command((await memory.history()).restore(), str(i), question=req.question)
        turn = await run_analysis(memory, new, book, model)
        assert turn.reply.gaps == ("no_progress",) and not turn.reply.evidence
        assert "888" not in turn.reply.text and "777" not in turn.reply.text
        assert len(model.seen) == 2


async def test_current_version_is_selected_and_previous_conversation_is_real(opened):
    memory, _, book, _ = opened
    state = (await memory.history()).restore()
    base = state.current.facts
    delta = change(base[0], -4)
    amend = Amend(changes=(delta,), new_branch="Stress")
    edit = command(state, "amend", amend, question="Снизь первый год на четыре миллиона")
    expected = (delta.apply(base[0]), *base[1:])
    await memory.commit(edit, Reply(text="Изменение сохранено"), proposed=expected)
    follow = command((await memory.history()).restore(), "again", question="Сколько в первом?")
    model = script(
        ("read_rows", {"row_keys": ["flows"], "periods": ["2027"]}),
        ("plan_claims", {"claims": [{"key": "adjusted", "left": "s1"}]}),
        ("finish", {"drafts": [value("adjusted", "s1", 145000000)]}),
    )
    turn = await run_analysis(memory, follow, book, model)
    assert turn.reply.evidence[0].fact == expected[0]
    assert turn.verification.plan.origin.version == follow.parent != state.active
    history = json.dumps(model.seen[0]["messages"], ensure_ascii=False)
    assert edit.question in history and "Изменение сохранено" in history and "Stress" in history
    assert "publication_id" not in history and "dialog_id" not in history


async def test_unbound_catalogue_other_publisher_or_revocation_never_reach_the_model(opened):
    memory, reader, book, req = opened
    model = ScriptedModel()
    for bad in (
        Book(publication=None, rows=(), gaps=("preview",)),
        book.model_copy(update={"publication": B}),
    ):
        with pytest.raises(Conflict):
            await run_analysis(memory, req, bad, model)
    reader.denied.add(A)
    with pytest.raises(PermissionError):
        await run_analysis(memory, req, book, model)
    assert not model.seen


async def test_revocation_between_read_and_transmission_does_not_expose_results(opened):
    memory, reader, book, req = opened
    before = await memory.history()

    class Revoke(ScriptedModel):
        async def complete(self, **kwargs):
            reader.denied.add(A)
            return await super().complete(**kwargs)

    model = Revoke().push_tools([{"name": "read_rows", "arguments": {"row_keys": ["flows"]}}])
    with pytest.raises(PermissionError):
        await run_analysis(memory, req, book, model)
    assert len(model.seen) == 1
    reader.denied.clear()
    assert await memory.history() == before


async def test_repeated_forecast_still_needs_explicit_periods_and_valid_sources(opened):
    memory, _, book, req = opened
    a = {"key": "delta", "left": "c1"}
    calc = {"expression": "y - x", "bindings": {"x": "s1", "y": "s2"}}
    model = script(
        ("read_rows", {"row_keys": ["flows"]}),
        ("calculate", calc),
        ("calculate", dict(calc, expected_periods={"x": "2027", "y": "2028"})),
        ("plan_claims", {"claims": [a]}),
        ("finish", {"drafts": [value("delta", "c1", -2_000_000)]}),
    )
    turn = await run_analysis(memory, req, book, model)
    assert "explicit periods" in model.seen[2]["messages"][-1]["content"]
    assert turn.verification.accepted[0].value == -2_000_000
    assert [e.fact.source.period for e in turn.reply.evidence] == ["2027", "2028"]


async def test_incomplete_book_can_support_a_cell_but_not_a_global_claim(opened):
    memory, _, book, req = opened
    partial = book.model_copy(update={"gaps": ("incomplete page",)})
    one = {"key": "point", "left": "s1"}
    all_rows = {"key": "all", "left": "s1", "require_full_scope": True}
    model = script(
        ("rank_rows", {"row_keys": ["payments", "flows"], "period": "2028"}),
        ("plan_claims", {"claims": [one, all_rows]}),
        ("finish", {"drafts": [value("point", "s1", 147000000), value("all", "s1", 147000000)]}),
        ("stop", {"reason": "insufficient_data"}),
    )
    result = await run_analysis(memory, req, partial, model)
    assert len(result.reply.evidence) == 1
    assert result.verification.decisions[1].coverage == ("incomplete page",)
    assert [claim.key for claim in result.verification.accepted] == ["point"]


async def test_only_the_disputed_part_needs_resubmitting(opened):
    memory, _, book, req = opened
    claims = [{"key": "a", "left": "s1"}, {"key": "b", "left": "s2"}]
    model = script(
        ("read_rows", {"row_keys": ["flows", "payments"], "periods": ["2028"]}),
        ("plan_claims", {"claims": claims}),
        ("finish", {"drafts": [value("a", "s1", 147000000), value("b", "s2", 0)]}),
        ("finish", {"drafts": [value("b", "s2", 105000000)]}),
    )
    saved = await run_analysis(memory, req, book, model)
    assert [d.key for d in saved.verification.accepted] == ["a", "b"]
    assert not saved.reply.gaps and len(model.seen) == 4


async def test_another_call_id_or_renamed_variables_do_not_make_a_new_fact(opened):
    memory, _, book, req = opened
    model = script(
        ("read_rows", {"row_keys": ["flows"], "periods": ["2027"]}),
        ("calculate", {"expression": "a * 2", "bindings": {"a": "s1"}}),
        ("calculate", {"expression": "2*z", "bindings": {"z": "s1"}}),
    )
    result = await run_analysis(memory, req, book, model)
    assert result.reply.gaps == ("no_progress",)
    assert not result.reply.calculations


async def test_cannot_replace_the_commitment_after_the_first_plan(opened):
    memory, _, book, req = opened
    claim = {"left": "s1", "key": "cash"}
    other = {"left": "s2", "key": "cash"}
    model = script(
        ("read_rows", {"row_keys": ["flows"]}),
        ("plan_claims", {"claims": [claim]}),
        ("plan_claims", {"claims": [other]}),
        ("finish", {"drafts": [value("cash", "s2", 147000000)]}),
        ("finish", {"drafts": [value("cash", "s1", 149000000)]}),
    )
    turn = await run_analysis(memory, req, book, model)
    assert "commitment already recorded" in model.seen[3]["messages"][-1]["content"]
    assert json.loads(model.seen[4]["messages"][-1]["content"])["problems"][0]["binding"]
    assert [f.fact.source.cell for f in turn.reply.evidence] == ["C11"]
    assert turn.verification.accepted[0].value == 149000000


async def test_distinct_unsuccessful_searches_are_useful_but_cosmetic_retries_stop(opened):
    memory, _, book, req = opened
    model = script(
        ("find_rows", {"query": "cash flow"}),
        ("find_rows", {"query": "денежные поступления"}),
        ("find_rows", {"query": "поток"}),
        ("read_rows", {"row_keys": ["flows"], "periods": ["2028"]}),
        ("plan_claims", {"claims": [{"key": "found", "left": "s1"}]}),
        ("finish", {"drafts": [value("found", "s1", 147000000)]}),
    )
    turn = await run_analysis(memory, req, book, model)
    assert turn.reply.evidence and turn.reply.evidence[0].fact.source.cell == "D11"
    other = command((await memory.history()).restore(), "second")
    repeated = script(
        ("find_rows", {"query": "расчёты по займам"}),
        ("find_rows", {"query": " Расчеты   по-займам "}),
    )
    assert (await run_analysis(memory, other, book, repeated)).reply.gaps == ("no_progress",)
