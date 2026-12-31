"""Exercise the raw tool protocol and question binding independently of a provider."""

import json

import pytest
from langgraph.checkpoint.memory import InMemorySaver

from finance_context_agent.agent.adapters.tool_schema import provider_tools
from finance_context_agent.agent.domain import Requirement
from finance_context_agent.agent.loop import Trace, run_analysis, run_question
from finance_context_agent.agent.memory.scenario import Conflict
from finance_context_agent.agent.tools.book import Book, Row
from finance_context_agent.agent.tools.operations import parse
from tests.agent_cases import A, Books, command, initial, restart, series
from tests.test_agent_loop import script, value


@pytest.fixture
async def case():
    rows = []
    for key, sheet, label, amount, number in (
        ("sales", "Группа", "Продажи до скидок", 83, 17),
        ("rebates", "Группа", "Скидки", 11, 33),
        ("s", "Г", "Отдельный счёт", 83, 1),
    ):
        points = series([amount], row=key, first=2043, sheet=sheet, number=number)
        rows.append(Row(sheet=sheet, row_key=key, label=label, facts=points))
    saver = InMemorySaver()
    reader = Books(tuple(f for row in rows for f in row.facts))
    memory = await initial(saver, reader)
    book = Book(publication=A, rows=rows)
    q = command((await memory.history()).restore(), "offer", question="Какие скидки за 2043?")
    return memory, book, q, saver, reader


def bind(q, index, **changes):
    proposal = {"question": q.question, "targets": [
        {"quote": q.question, "kind": "source", "inputs": [index]},
    ]}
    return ("bind_question", {**proposal, **changes})


def plan(left):
    return ("plan_claims", {"claims": [{"key": "target_1", "left": left}]})


def finish(left, number):
    return ("finish", {"drafts": [value("target_1", left, number * 1000000)]})


async def test_interpret_once_before_wrong_choice_then_correct_and_replay(case):
    memory, book, req, saver, reader = case
    trace = Trace()
    model = script(
        bind(req, 2),
        ("read_rows", {"row_keys": ["sales"]}), plan("s1"), finish("s1", 83),
        ("read_rows", {"row_keys": ["rebates"]}), plan("s2"), finish("s2", 11),
    )
    answer = await run_question(memory, req, book, model, trace=trace)
    assert trace.intent_calls == 1 and trace.model_calls == 7 and not model.queue
    assert trace.request_coverage == "contract_met"
    assert "83000000" not in answer.reply.text and "11000000" in answer.reply.text
    assert "wrong source" in model.seen[3]["messages"][-1]["content"]
    assert answer.request.requirements[0].source_sets == (("rebates",),)
    assert "83000000" not in str(model.seen[0]["messages"])
    cold = restart(saver, reader)
    assert await run_question(cold, req, book, script()) == answer
    with pytest.raises(Conflict):
        await run_question(cold, req.model_copy(update={"question": "Что с выручкой?"}),
                           book, script())


@pytest.mark.parametrize("bad, retry", [
    ({"question": "А другой год?"}, False), ({"unresolved": ["basis"]}, False),
    ({"excluded": ["rebates"]}, True),
    ({"targets": [{"quote": "скидки", "kind": "source", "inputs": [2]}]}, True),
    ({"targets": [{"quote": "Sales", "kind": "source", "inputs": [2]}]}, True),
    ({"targets": [{"quote": "Какие скидки за 2043?", "kind": "source", "inputs": [True]}]}, False),
])
async def test_unsupported_or_truncated_question_is_not_an_answer(case, bad, retry):
    memory, book, req, _, _ = case
    model = script(bind(req, 2, **bad))
    if retry:
        model.push_tools([{"name": "stop", "arguments": {"reason": "ambiguous"}}])
    turn = await run_question(memory, req, book, model)
    assert not turn.verification and turn.reply.gaps == ("ambiguous",)
    assert not turn.reply.evidence and not model.queue
    assert await run_question(memory, req, book, script()) == turn


async def test_two_obligations_cannot_disappear_after_reading_just_one(case):
    memory, book, req, _, _ = case
    q = req.model_copy(update={"question": "Sales before rebates, and rebates in 2043?"})
    model = script(
        bind(q, 1, targets=[
            {"quote": "Sales before rebates", "kind": "source", "inputs": [1]},
            {"quote": "and rebates in 2043?", "kind": "source", "inputs": [2]},
        ]),
        ("read_rows", {"row_keys": ["sales"]}), plan("s1"), finish("s1", 83),
        ("stop", {"reason": "insufficient_data"}),
    )
    answer = await run_question(memory, q, book, model)
    assert "cover every requested key" in model.seen[3]["messages"][-1]["content"]
    assert not answer.reply.evidence and not answer.verification


async def test_free_receipt_is_not_a_checked_replay_and_contract_cannot_be_replaced(case):
    memory, book, req, _, _ = case
    existing = req.model_copy(update={"requirements": (
        Requirement(key="only", kind="source", source_sets=(("rebates",),)),
    )})
    with pytest.raises(Conflict):
        await run_question(memory, existing, book, script())
    await run_analysis(memory, req, book, script(
        ("read_rows", {"row_keys": ["sales"]}), plan("s1"), finish("s1", 83),
    ))
    with pytest.raises(Conflict):
        await run_question(memory, req, book, script())


def test_name_schema_and_local_validation_are_separate():
    tools = {t["function"]["name"]: t["function"]["parameters"] for t in provider_tools()}
    assert r'"pattern": "\\S"' not in json.dumps(tools)
    bindings = tools["calculate"]["properties"]["bindings"]
    assert "patternProperties" not in bindings
    assert bindings["additionalProperties"]["type"] == "string"
    with pytest.raises(ValueError):
        parse("find_rows", {"sheet": " \t "})
    assert parse("find_rows", {"sheet": "Я"}).sheet == "Я"
    assert parse("read_rows", {"row_keys": ["x"]}).row_keys == ("x",)


async def test_recovery_exposes_valid_options_without_guessing_or_overriding(case):
    memory, book, req, _, _ = case
    model = script(
        bind(req, 2), ("find_rows", {"sheet": "Г"}), ("find_rows", {"sheet": "Гр"}),
        ("read_rows", {"row_keys": ["r"], "periods": ["2"]}),
        ("read_rows", {"row_keys": ["rebates"], "periods": ["2043"]}),
        ("calculate", {"expression": "x", "bindings": {"x": "s"}}),
        plan("s1"), finish("s1", 11),
    )
    answer = await run_question(memory, req, book, model)
    outputs = [json.loads(call["messages"][-1]["content"]) for call in model.seen[2:]]
    assert [row["row_key"] for row in outputs[0]["rows"]] == ["s"]
    assert not outputs[1]["rows"] and "Группа" in outputs[1]["available_sheets"]
    assert not outputs[2]["observations"]
    assert any(x["row_key"] == "rebates" for x in outputs[2]["examples"])
    assert outputs[4]["available_observations"] == ["s1"]
    assert answer.reply.evidence[0].fact.source.cell == "B33"


async def test_question_keeps_order_and_operation_under_false_pressure(case):
    memory, book, req, _, _ = case
    q = req.model_copy(update={"question": "Sales minus rebates in 2043. Is that 94 million?"})
    one = {"key": "target_1", "operation": "difference", "left": "s1", "right": "s2"}
    model = script(
        bind(q, 1, targets=[{"quote": q.question, "kind": "difference", "inputs": [1, 2]}]),
        ("read_rows", {"row_keys": ["sales", "rebates"]}),
        ("calculate", {"expression": "a+b", "bindings": {"a": "s1", "b": "s2"}}),
        plan("c1"),
        ("plan_claims", {"claims": [dict(one, left="s2", right="s1")]}),
        ("plan_claims", {"claims": [one]}),
        ("finish", {"drafts": [dict(one, value="72000000", unit="RUB", direction="higher")]}),
    )
    saved = await run_question(memory, q, book, model)
    assert saved.request_coverage == "contract_met"
    assert "72000000" in saved.reply.text and "94000000" not in saved.reply.text
    assert len(saved.reply.evidence) == 2 and not saved.reply.calculations


async def test_legal_single_character_quote_and_backslash_names():
    rows = []
    for i, sheet in enumerate(('Я', 'West "A"', 'X'), 1):
        key = "x" if i == 1 else f'row-{i}\\fee'
        points = series([34 + i], row=key, first=2050, sheet=sheet, number=i)
        rows.append(Row(sheet=sheet, row_key=key, label="Fee", facts=points))
    memory = await initial(InMemorySaver(), Books(tuple(f for r in rows for f in r.facts)))
    req = command((await memory.history()).restore(), "fees", question="Quote West fees")
    book = Book(publication=A, rows=rows)
    model = script(
        bind(req, 2), ("find_rows", {"sheet": 'West "A"'}),
        ("read_rows", {"row_keys": [rows[1].row_key]}), plan("s1"), finish("s1", 36),
    )
    saved = await run_question(memory, req, book, model)
    assert saved.reply.evidence[0].fact.source.sheet == 'West "A"'
    assert saved.reply.evidence[0].fact.source.row_key == rows[1].row_key
