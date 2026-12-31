"""A prior mismatched answer is retained for audit but must not disable the dialogue."""

import json

import pytest

from finance_context_agent.agent.loop import run_question
from finance_context_agent.agent.memory.history import Journal
from finance_context_agent.agent.verify.rendering import render
from tests.agent_cases import command, restart
from tests.test_agent_loop import script, value
from tests.test_agent_question import bind
from tests.test_agent_question import case as case


async def pair(case):
    memory, book, req, _, _ = case
    request = req.model_copy(update={"question": "Продажи, Скидки"})
    model = script(
        bind(request, 1, targets=[
            dict(quote=label, kind="source", inputs=[n])
            for n, label in enumerate(("Продажи", "Скидки"), 1)
        ]),
        ("read_rows", dict(row_keys=["sales", "rebates"])),
        ("plan_claims", dict(claims=[
            dict(key="target_1", left="s1"), dict(key="target_2", left="s2"),
        ])),
        ("finish", dict(drafts=[
            value("target_1", "s1", 83000000), value("target_2", "s2", 11000000),
        ])),
    )
    answer = await run_question(memory, request, book, model)
    assert answer.request_coverage == "contract_met"
    return (await memory.history()).model_dump(mode="json")


async def test_original_evidence_survives_without_repeating_the_wrong_answer(case):
    memory, book, req, saver, reader = case
    original = await pair(case)
    old = original["turns"][-1]
    del old["question_check"]
    assert Journal.read(json.dumps(original)).turns[-1].request_coverage == "contract_met"
    question = req.model_copy(update={"question": "Продажи − Скидки"})
    old["request"]["question"] = question.question
    raw = json.dumps(original)
    await memory._graph.aupdate_state(memory._config, {"journal": raw}, as_node="check")
    recovered = restart(saver, reader)
    turn = await run_question(recovered, question, book, script())
    assert turn.request_coverage == "unresolved"
    assert turn.reply.gaps == ("unconfirmed_request",)
    assert not turn.verification and not turn.reply.evidence and not turn.reply.display
    assert "83000000" not in turn.reply.text and "11000000" not in turn.reply.text
    journal = await recovered.history()
    state = journal.restore()
    assert state.display is None
    assert Journal.read(journal.model_dump_json()) == journal
    stored = journal.turns[-1]
    assert render(stored.verification).model_dump(mode="json") == old["reply"]
    assert (await recovered._graph.aget_state(recovered._config)).values["journal"] == raw
    again = command(state, "recalculate", question=question.question)
    claim = dict(key="target_1", operation="difference", left="s1", right="s2")
    model = script(
        bind(again, 1, targets=[dict(quote=again.question, kind="difference", inputs=[1, 2])]),
        ("read_rows", dict(row_keys=["sales", "rebates"])),
        ("plan_claims", dict(claims=[claim])),
        ("finish", dict(drafts=[dict(claim, value="72000000", unit="RUB", direction="higher")])),
    )
    correct = await run_question(recovered, again, book, model)
    assert correct.request_coverage == "contract_met" and "72000000" in correct.reply.text
    assert "83000000" not in json.dumps(model.seen[0]["messages"])
    cold = restart(saver, reader)
    assert await run_question(cold, question, book, script()) == turn
    assert await run_question(cold, again, book, script()) == correct


@pytest.mark.parametrize("damage", ["current", "changed_reply", "changed_source", "false_status"])
async def test_withdrawal_does_not_repair_corrupted_or_new_receipts(case, damage):
    data = await pair(case)
    saved = data["turns"][-1]
    if damage == "false_status":
        saved["question_check"] = "withdrawn"
    else:
        saved["request"]["question"] = "Продажи − Скидки"
        if damage != "current":
            del saved["question_check"]
        if damage == "changed_reply":
            saved["reply"]["text"] += "!"
        if damage == "changed_source":
            saved["request"]["requirements"][1]["source_sets"] = [["sales"]]
    with pytest.raises(ValueError):
        Journal.read(json.dumps(data)).restore()
