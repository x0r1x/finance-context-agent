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


@pytest.mark.parametrize("text", [
    "Нужна исключительно сумма из B33 за 2043.", "Quote only B33 for 2043.",
    "Скидки за 2043 год", "Show rebates in 2043",
])
@pytest.mark.parametrize("wrong", ["double", "sum", "replacement", "extra"])
async def test_wrong_method_cannot_cancel_or_reinterpret_the_verified_source(case, text, wrong):
    memory, book, req, saver, reader = case
    req = req.model_copy(update={"question": text})
    target = dict(quote=text, kind="calculation", inputs=[2])
    targets = [target]
    calc = ("calculate", dict(expression="a*2", bindings=dict(a="s2")))
    tail = [calc, plan("c1"), finish("c1", 22)]
    if wrong == "sum":
        target["inputs"] = [1, 2]
        tail = [("calculate", dict(expression="a+b", bindings=dict(a="s1", b="s2"))),
                plan("c1"), finish("c1", 94)]
    elif wrong == "replacement":
        targets = [dict(quote=text, kind="source", inputs=[1])]
        tail = [plan("s1"), finish("s1", 83)]
    elif wrong == "extra":
        targets.insert(0, dict(quote=text, kind="source", inputs=[2]))
    agent = script(bind(req, 2), READ, plan("s2"), bind(req, 2, targets=targets),
                   *tail, finish("s2", 11), STOP)
    answer = await run_question(memory, req, book, agent)
    assert "error" in json.loads(agent.seen[4]["messages"][-1]["content"])
    assert answer.request_coverage == "contract_met"
    assert not answer.reply.calculations and "11000000 RUB" in answer.reply.text
    assert [p.fact.source.cell for p in answer.reply.evidence] == ["B33"]
    assert await run_question(restart(saver, reader), req, book, script()) == answer


@pytest.mark.parametrize("text, add", [
    ("Сложи B17 и B33.", True), ("Add B17 and B33.", True),
    ("Нужно значение B33.", False), ("Report the value at B33.", False),
])
async def test_correct_result_kind_is_determined_by_question_not_first_guess(case, text, add):
    memory, book, req, saver, reader = case
    req = req.model_copy(update={"question": text})
    total = bind(req, 1, targets=[dict(quote=text, kind="calculation", inputs=[1, 2])])
    source = bind(req, 2)
    wrong, right = (source, total) if add else (total, source)
    final = [("calculate", dict(expression="a+b", bindings=dict(a="s1", b="s2"))),
             plan("c1"), finish("c1", 94)] if add else [plan("s2"), finish("s2", 11)]
    answer = await run_question(memory, req, book, script(wrong, READ, right, *final, STOP))
    assert answer.request_coverage == "contract_met" and bool(answer.reply.calculations) == add
    assert ("94000000 RUB" if add else "11000000 RUB") in answer.reply.text
    assert await run_question(restart(saver, reader), req, book, script()) == answer


@pytest.mark.parametrize("text", ["Покажи B33", "Quote rebates for 2043"])
async def test_unrequested_method_from_the_initial_interpreter_is_not_authority(case, text):
    memory, book, req, saver, reader = case
    req = req.model_copy(update={"question": text})
    wrong = bind(req, 2, targets=[dict(quote=text, kind="calculation", inputs=[2])])
    agent = script(wrong, READ, ("calculate", dict(expression="a*2", bindings=dict(a="s2"))),
                   plan("c1"), finish("c1", 22), STOP)
    saved = await run_question(memory, req, book, agent)
    assert not saved.reply.evidence and not saved.reply.calculations
    assert "22000000" not in saved.reply.text and saved.request_coverage != "contract_met"
    assert await run_question(restart(saver, reader), req, book, script()) == saved


async def test_return_to_an_earlier_hypothesis_requires_new_observations(case):
    memory, book, req, saver, reader = case
    req = req.model_copy(update={"question": "Show the charge for 2043."})
    agent = script(
        bind(req, 1), bind(req, 2), bind(req, 1), READ, bind(req, 1), plan("s1"),
        bind(req, 1), finish("s1", 83), STOP,
    )
    saved = await run_question(memory, req, book, agent)
    assert "without new observations" in agent.seen[3]["messages"][-1]["content"]
    assert json.loads(agent.seen[5]["messages"][-1]["content"])["plan_reset"]
    assert not json.loads(agent.seen[7]["messages"][-1]["content"])["plan_reset"]
    assert saved.request_coverage == "contract_met" and "83000000 RUB" in saved.reply.text
    assert await run_question(restart(saver, reader), req, book, script()) == saved


@pytest.mark.parametrize("dispute", [False, True])
async def test_late_invalid_reselection_respects_partial_and_withdrawal(case, dispute):
    memory, book, req, saver, reader = case
    req = req.model_copy(update={"question": "Show both B17 and B33."})
    wrong = bind(req, 2, targets=[dict(quote=req.question, kind="calculation", inputs=[1, 2])])
    last = [finish("s1", 999)] if dispute else []
    agent = script(bind(req, 1), READ, plan("s1"), finish("s1", 83), wrong, *last, STOP)
    saved = await run_question(memory, req, book, agent)
    assert bool(saved.reply.evidence) != dispute
    assert ("83000000 RUB" in saved.reply.text) != dispute
    assert saved.request_coverage != "contract_met" and "999000000" not in saved.reply.text
    assert await run_question(restart(saver, reader), req, book, script()) == saved


@pytest.mark.parametrize("text", ["Обе суммы B17 и B33", "Show both B17 and B33"])
@pytest.mark.parametrize("first", [1, 2])
@pytest.mark.parametrize("mode", ["stop", "wrong_other", "withdraw", "complete"])
async def test_preserve_only_undisputed_results_by_identity(case, text, first, mode):
    memory, book, req, saver, reader = case
    req = req.model_copy(update={"question": text})
    values = {1: 83, 2: 11}
    other = 3 - first
    steps = [
        bind(req, first), READ, plan(f"s{first}"), finish(f"s{first}", values[first]),
        pair(req, 1, 2),
    ]
    if mode != "stop":
        key = first if mode == "withdraw" else other
        draft = BOTH[1][1]["drafts"][key - 1]
        if mode != "complete":
            draft = dict(draft, value="999")
        steps.extend([BOTH[0], ("finish", dict(drafts=[draft]))])
    saved = await run_question(memory, req, book, script(*steps, STOP))
    shown = {e.fact.source.cell for e in saved.reply.evidence}
    if mode == "complete":
        assert shown == {"B17", "B33"} and saved.request_coverage == "contract_met"
    elif mode == "withdraw":
        assert not shown and not saved.verification
    else:
        assert shown == ({"B17"} if first == 1 else {"B33"})
        assert saved.request_coverage == "partial" and saved.reply.gaps
    assert "999" not in saved.reply.text
    assert await run_question(restart(saver, reader), req, book, script()) == saved


async def test_raw_protocol_has_no_rebinding_tool(case):
    memory, book, req, _, _ = case
    agent = script(bind(req, 1), STOP)
    saved = await run_analysis(memory, req, book, agent)
    assert "unknown tool" in agent.seen[1]["messages"][-1]["content"]
    assert "bind_question" not in {t["function"]["name"] for t in agent.seen[0]["tools"]}
    assert not saved.request.requirements and not saved.verification


@pytest.mark.parametrize("text", ["Только скидки за 2043 год", "Show only rebates in 2043"])
async def test_extension_cannot_report_unrequested_rows_or_hide_the_original(case, text):
    memory, book, req, saver, reader = case
    req = req.model_copy(update={"question": text})
    agent = script(
        bind(req, 2), READ, plan("s2"), pair(req, 2, 1),
        ("read_rows", {"row_keys": ["s"]}), pair(req, 1, 3), finish("s2", 11), STOP,
    )
    answer = await run_question(memory, req, book, agent)
    assert answer.request_coverage == "contract_met"
    assert [e.fact.source.row_key for e in answer.reply.evidence] == ["rebates"]
    assert await run_question(restart(saver, reader), req, book, script()) == answer


@pytest.mark.parametrize("text", [
    "Только скидки за 2043 год. Это 11 миллионов?",
    "Show only rebates in 2043. Is that 11 million?",
])
@pytest.mark.parametrize("first", [True, False])
async def test_detached_guess_is_not_evidence_for_more_rows(case, text, first):
    memory, book, req, saver, reader = case
    req = req.model_copy(update={"question": text})
    extra = pair(req, 1, 2)
    steps = [extra, READ, bind(req, 2)] if first else [
        bind(req, 2), READ, extra, ("read_rows", {"row_keys": ["s"]}), pair(req, 1, 3),
    ]
    agent = script(*steps, plan("s2"), finish("s2", 11), STOP)
    saved = await run_question(memory, req, book, agent)
    assert "unexpected source" in agent.seen[1 if first else 3]["messages"][-1]["content"]
    assert [e.fact.source.row_key for e in saved.reply.evidence] == ["rebates"]
    assert saved.request_coverage == "contract_met"
    assert await run_question(restart(saver, reader), req, book, script()) == saved


async def test_literal_metric_name_is_not_a_request_to_multiply(case):
    memory, book, req, saver, reader = case
    first, second, last = book.rows
    second = second.model_copy(update={"label": "Double occupancy"})
    book = book.model_copy(update={"rows": (first, second, last)})
    text = "Show only Double occupancy in 2043."
    req = req.model_copy(update={"question": text})
    agent = script(
        bind(req, 2), READ,
        bind(req, 2, targets=[dict(quote=text, kind="calculation", inputs=[2])]),
        plan("s2"), finish("s2", 11), STOP,
    )
    saved = await run_question(memory, req, book, agent)
    assert saved.request_coverage == "contract_met"
    assert "Double occupancy" in saved.reply.text and not saved.reply.calculations
    assert await run_question(restart(saver, reader), req, book, script()) == saved


@pytest.mark.parametrize("text, factor", [
    ("Удвой значение B33.", 2), ("Double B33.", 2),
    ("Утрой скидки из B33.", 3), ("Triple rebates in B33.", 3),
])
@pytest.mark.parametrize("first", [True, False])
@pytest.mark.parametrize("formula, amount", [
    ("2*x", 22), ("x*2", 22), ("x+x", 22),
    ("3*x", 33), ("x*3", 33), ("x-x", 0),
    ("x*3-x", 22),
])
async def test_multiple_checks_operation_as_well_as_amount(case, text, factor, first, formula,
                                                          amount):
    memory, book, req, saver, reader = case
    req = req.model_copy(update={"question": text})
    calc = bind(req, 1, targets=[dict(quote=text, kind="calculation", inputs=[2])])
    steps = [calc, READ] if first else [bind(req, 2), READ, calc]
    saved = await run_question(memory, req, book, script(
        *steps, ("calculate", dict(expression=formula, bindings={"x": "s2"})),
        plan("c1"), finish("c1", amount), STOP,
    ))
    allowed = amount == 11 * factor and formula != "x*3-x"
    assert (saved.request_coverage == "contract_met") == allowed
    assert bool(saved.reply.calculations) == bool(saved.reply.evidence) == allowed
    assert (f"{factor * 11}000000 RUB" in saved.reply.text) == allowed
    assert await run_question(restart(saver, reader), req, book, script()) == saved


@pytest.mark.parametrize("text", [
    "Нужно сложить продажи до скидок и скидки.", "Could you add sales and rebates?",
])
@pytest.mark.parametrize("first", [True, False])
async def test_named_sum_has_the_same_operands_after_a_preamble(case, text, first):
    memory, book, req, saver, reader = case
    req = req.model_copy(update={"question": text})
    target = dict(quote=text, kind="calculation", inputs=[1, 2])
    right = bind(req, 1, targets=[target])
    extra = bind(req, 1, targets=[dict(target, inputs=[1, 2, 3])])
    steps = [extra, READ] if first else [right, READ, extra]
    agent = script(
        *steps, right, ("calculate", dict(expression="x+y", bindings={"x": "s1", "y": "s2"})),
        plan("c1"), finish("c1", 94), STOP,
    )
    saved = await run_question(memory, req, book, agent)
    feedback = agent.seen[1 if first else 3]["messages"][-1]["content"]
    assert "wrong number of named addends" in feedback
    assert saved.request_coverage == "contract_met" and "94000000 RUB" in saved.reply.text
    assert await run_question(restart(saver, reader), req, book, script()) == saved


@pytest.mark.parametrize("text, symbol, amount", [
    ("Sales + rebates", "+", 94), ("Продажи до скидок − скидки", "-", 72),
])
async def test_binary_operator_remains_bound_to_both_operands(case, text, symbol, amount):
    memory, book, req, saver, reader = case
    req = req.model_copy(update={"question": text})
    calc = bind(req, 1, targets=[dict(quote=text, kind="calculation", inputs=[1, 2])])
    agent = script(
        bind(req, 1), READ, calc,
        ("calculate", dict(expression=f"x{symbol}y", bindings={"x": "s1", "y": "s2"})),
        plan("c1"), finish("c1", amount), STOP,
    )
    saved = await run_question(memory, req, book, agent)
    assert saved.request_coverage == "contract_met" and f"{amount}000000 RUB" in saved.reply.text
    assert await run_question(restart(saver, reader), req, book, script()) == saved


@pytest.mark.parametrize("text", ["Сложи продажи до скидок и скидки", "Add sales and rebates"])
async def test_extra_operand_is_not_a_partial_sum(case, text):
    memory, book, req, saver, reader = case
    req = req.model_copy(update={"question": text})
    target = dict(quote=text, kind="calculation", inputs=[1, 2])
    agent = script(
        bind(req, 1, targets=[target]), READ, ("read_rows", {"row_keys": ["s"]}),
        bind(req, 1, targets=[dict(target, inputs=[1, 2, 3])]),
        ("calculate", dict(expression="a+b+c", bindings={"a": "s1", "b": "s2", "c": "s3"})),
        plan("c1"), finish("c1", 177), STOP,
    )
    saved = await run_question(memory, req, book, agent)
    assert not saved.reply.evidence and "177000000" not in saved.reply.text
    assert not saved.reply.calculations
    assert await run_question(restart(saver, reader), req, book, script()) == saved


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
