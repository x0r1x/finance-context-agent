"""One user turn may investigate and correct a proposal, never replace the question."""

import json

import pytest
from langgraph.checkpoint.memory import InMemorySaver

from finance_context_agent.agent.loop import Trace, run_analysis, run_question
from finance_context_agent.agent.memory.scenario import Conflict
from finance_context_agent.agent.tools.book import Book, Row
from tests.agent_cases import A, Books, command, initial, restart, series
from tests.test_agent_literal_selection import rent as rent
from tests.test_agent_loop import script
from tests.test_agent_question import bind, finish, plan
from tests.test_agent_question import case as case


def pair(req, *ids):
    return bind(req, 1, targets=[
        dict(quote=req.question, kind="source", inputs=[i]) for i in ids
    ])


READ = ("read_rows", {"row_keys": ["sales", "rebates"]})
STOP = ("stop", {"reason": "insufficient_data"})
BOTH = [
    ("plan_claims", {"claims": [dict(key="target_1", left="s1"),
                                dict(key="target_2", left="s2")]}),
    ("finish", {"drafts": [
        dict(key="target_1", left="s1", value="83000000", unit="RUB"),
        dict(key="target_2", left="s2", value="11000000", unit="RUB"),
    ]}),
]


@pytest.mark.parametrize("text", ["Покажи B33 за 2043 год", "Report B33 in 2043"])
@pytest.mark.parametrize("first", [1, 2])
async def test_rejected_hypothesis_can_be_investigated_and_replaced(case, text, first):
    memory, book, req, saver, reader = case
    req = req.model_copy(update={"question": text})
    before = await memory.history()
    selector = script(bind(req, first))
    steps = [("read_rows", {"row_keys": ["sales"]}), bind(req, 2)] if first == 1 else []
    key = "s2" if first == 1 else "s1"
    agent = script(*steps, ("read_rows", {"row_keys": ["rebates"]}), plan(key), finish(key, 11))
    saved = await run_question(memory, req, book, agent, interpreter=selector)
    assert saved.request_coverage == "contract_met"
    assert "11000000 RUB" in saved.reply.text and "83000000" not in saved.reply.text
    assert saved.request.requirements[0].source_sets == (("rebates",),)
    assert not agent.queue
    if first == 1:
        message = agent.seen[0]["messages"][-1]
        assert message["role"] == "tool" and message["tool_call_id"] == "op-0"
        reason = json.loads(message["content"])
        assert "cell" in reason["error"] and "bind_question" in reason["retry"]
        assert not any(s in message["content"] for s in ("B33", "rebates", "11000000"))
    assert (await memory.history()).turns == (*before.turns, saved)
    assert await run_question(restart(saver, reader), req, book, script()) == saved


async def test_extend_partial_after_finish(case):
    memory, book, req, saver, reader = case
    req = req.model_copy(update={"question": "Show both B17 and B33."})
    agent = script(
        bind(req, 1), ("read_rows", {"row_keys": ["sales"]}), plan("s1"), finish("s1", 83),
        ("read_rows", {"row_keys": ["rebates"]}), pair(req, 1, 2), *BOTH,
    )
    saved = await run_question(memory, req, book, agent)
    assert saved.request_coverage == "contract_met"
    assert [e.fact.source.cell for e in saved.reply.evidence] == ["B17", "B33"]
    assert "incomplete" in json.loads(agent.seen[4]["messages"][-1]["content"])["error"]
    cold = restart(saver, reader)
    assert await run_question(cold, req, book, script()) == saved


async def test_follow_actual_display_after_reselection(rent):
    memory, book, saver, reader = rent
    req = command((await memory.history()).restore(), "both", question="Show both amounts.")
    read = ("read_rows", {"row_keys": ["lease"]})
    claims = [dict(key="target_1", left="s2"), dict(key="target_2", left="s1")]
    drafts = [dict(**c, value="6000000", unit="CAD") for c in claims]
    saved = await run_question(memory, req, book, script(
        bind(req, 2), read, pair(req, 2, 1), ("plan_claims", {"claims": claims}),
        ("finish", {"drafts": drafts}),
    ))
    assert saved.reply.display.shown == ("2059", "2058")
    cold = restart(saver, reader)
    follow = command((await cold.history()).restore(), "again", question="Откуда вторая?")
    result = await run_question(cold, follow, book, script(
        bind(follow, 2), bind(follow, 1), read, plan("s1"),
        ("finish", {"drafts": [dict(drafts[0], left="s1")]}),
    ))
    assert result.request_coverage == "contract_met"
    assert "S29" in result.reply.text and "T29" not in result.reply.text


@pytest.mark.parametrize("text", ["Продажи до скидок − Скидки", "Sales minus rebates"])
async def test_replace_incorrect_operation_and_recheck_both_operands(case, text):
    memory, book, req, saver, reader = case
    req = req.model_copy(update={"question": text})
    claim = dict(key="target_1", left="s1", right="s2", operation="difference")
    expression = dict(quote=text, kind="calculation", inputs=[1, 2])
    correct = dict(expression, kind="difference")
    model = script(
        bind(req, 1, targets=[expression]), READ,
        ("calculate", dict(expression="x+y", bindings=dict(x="s1", y="s2"))),
        plan("c1"), bind(req, 1, targets=[correct]),
        ("plan_claims", {"claims": [claim]}),
        ("finish", {"drafts": [dict(**claim, value="94000000", unit="RUB", direction="higher")]}),
        ("finish", {"drafts": [dict(**claim, value="72000000", unit="RUB", direction="higher")]}),
    )
    saved = await run_question(memory, req, book, model)
    assert "wrong calculation" in model.seen[4]["messages"][-1]["content"]
    assert "incorrect value" in model.seen[7]["messages"][-1]["content"]
    assert saved.request_coverage == "contract_met"
    assert "72000000 RUB" in saved.reply.text and "94000000" not in saved.reply.text
    assert not saved.reply.calculations
    assert await run_question(restart(saver, reader), req, book, script()) == saved


async def test_reselection_cannot_replace_question_parent_exclusions_or_user_order(case):
    memory, book, req, saver, reader = case
    req = req.model_copy(update={"question": "Покажи обе суммы B17 и B33."})
    agent = script(
        bind(req, 1, targets=pair(req, 1, 2)[1]["targets"], excluded=["s"]), READ,
        bind(req, 2), pair(req, 2, 1), bind(req, 3),
        bind(req, 1, question="Show only B17"), *BOTH,
    )
    saved = await run_question(memory, req, book, agent)
    errors = [json.loads(call["messages"][-1]["content"])["error"] for call in agent.seen[3:7]]
    assert all(word in err for word, err in zip(
        ("drop", "cell", "excluded", "unresolved"), errors, strict=True,
    ))
    assert saved.request.excluded_rows == ("s",)
    assert saved.request_coverage == "contract_met"
    cold = restart(saver, reader)
    for updates in ({"parent": 99}, {"question": "Show B17"}):
        with pytest.raises(Conflict):
            await run_question(cold, req.model_copy(update=updates), book, script())
    assert await run_question(cold, req, book, script()) == saved


async def test_stop_while_extending_a_partial_keeps_only_the_checked_prefix(case):
    memory, book, req, saver, reader = case
    req = req.model_copy(update={"question": "Show both B17 and B33."})
    agent = script(bind(req, 1), READ, plan("s1"), finish("s1", 83), pair(req, 1, 2), STOP)
    saved = await run_question(memory, req, book, agent)
    assert saved.request_coverage == "partial"
    assert saved.reply.gaps and "B17" in saved.reply.text and "11000000" not in saved.reply.text
    assert await run_question(restart(saver, reader), req, book, script()) == saved


async def test_invalid_replacement_cannot_weaken_scope_or_resurrect_a_disputed_value(case):
    memory, book, req, _, _ = case
    req = req.model_copy(update={"question": "Show both B17 and B33."})
    first = dict(key="target_1", left="s1", require_full_scope=True)
    agent = script(
        bind(req, 1), READ, ("plan_claims", {"claims": [first]}),
        finish("s1", 83), pair(req, 1, 2), BOTH[0], finish("s1", 999), STOP,
    )
    saved = await run_question(memory, req, book, agent)
    assert "retain the original coverage" in agent.seen[6]["messages"][-1]["content"]
    assert not saved.reply.evidence and not saved.verification


async def test_repeated_rejection_stops_without_ever_showing_the_wrong_source(case):
    memory, book, req, _, _ = case
    req = req.model_copy(update={"question": "Покажи B33."})
    trace = Trace()
    agent = script(bind(req, 1), bind(req, 1), bind(req, 1))
    saved = await run_question(memory, req, book, agent, trace=trace)
    assert trace.outcome == "no_progress" and not saved.verification
    assert not saved.reply.evidence and not agent.queue


@pytest.mark.parametrize("text", ["Скидки за 2043 год", "Show rebates in 2043"])
async def test_late_objection_cannot_replace_an_explicitly_named_source(case, text):
    memory, book, req, _, _ = case
    req = req.model_copy(update={"question": text})
    model = script(
        bind(req, 2), READ, plan("s2"), bind(req, 1), finish("s2", 11), STOP,
    )
    saved = await run_question(memory, req, book, model)
    assert saved.request_coverage == "contract_met"
    assert "11000000 RUB" in saved.reply.text and "83000000" not in saved.reply.text
    assert "error" in json.loads(model.seen[4]["messages"][-1]["content"])


async def test_raw_protocol_has_no_rebinding_tool(case):
    memory, book, req, _, _ = case
    agent = script(bind(req, 1), STOP)
    saved = await run_analysis(memory, req, book, agent)
    assert "unknown tool" in agent.seen[1]["messages"][-1]["content"]
    assert "bind_question" not in {t["function"]["name"] for t in agent.seen[0]["tools"]}
    assert not saved.request.requirements and not saved.verification


async def test_seal_requires_the_original_unbound_request_after_origin_check(case):
    memory, _, req, _, _ = case
    async with memory.analysis_turn() as turn:
        state = (await turn.history()).restore()
        turn.origin(req, state.current)
        for fields in ({"key": "other"}, {"question": "Other"}, {"parent": 77}):
            with pytest.raises(Conflict):
                turn._seal_question(req, req.model_copy(update=fields))
        guarded = req.model_copy(update={"excluded_rows": ("sales",)})
        turn._seal_question(req, guarded)
        with pytest.raises(Conflict):
            turn._seal_question(guarded, req)


@pytest.mark.parametrize("text, expected", [
    ("Сложи плату за кран и плату за насос за 2040 год.", True),
    ("Add crane and pump for 2040.", True),
    ("Add crane and truck for 2040.", False),
    ("Сложи плату за кран и плату за насос. Покажи плату за кран.", False),
    ("Add crane and pump and quote crane.", False),
    ("Add crane and pump and truck.", False),
])
async def test_named_sum_does_not_consume_independent_questions(text, expected):
    rows = tuple(
        Row(row_key=key, sheet="Прогноз", label=label,
            facts=series([n], first=2040, number=i, row=key))
        for i, (key, label, n) in enumerate((
            ("crane", "Плата за кран", 39), ("pump", "Плата за насос", 14),
            ("truck", "Плата за машину", 14),
        ), 8)
    )
    book = Book(publication=A, rows=rows)
    saver = InMemorySaver()
    reader = Books(tuple(r.facts[0] for r in rows))
    memory = await initial(saver, reader)
    req = command((await memory.history()).restore(), "add", question=text)
    model = script(
        bind(req, 1, targets=[dict(quote=text, kind="calculation", inputs=[1, 2])]),
        ("read_rows", dict(row_keys=["crane", "pump"])),
        ("calculate", dict(expression="z + a", bindings={"z": "s1", "a": "s2"})),
        plan("c1"), finish("c1", 53), STOP,
    )
    saved = await run_question(memory, req, book, model)
    assert (saved.request_coverage == "contract_met") == expected
    if expected:
        assert "53000000 RUB" in saved.reply.text and len(model.queue) == 1
    if "truck for" in text:
        assert not saved.reply.evidence and not saved.reply.calculations
    assert await run_question(restart(saver, reader), req, book, script()) == saved
