"""A prior mismatched answer is retained for audit but must not disable the dialogue."""

import json

import pytest

from finance_context_agent.agent.loop import run_question
from finance_context_agent.agent.memory.history import Journal
from finance_context_agent.agent.memory.scenario import Conflict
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


def v1(data, *, marked):
    """Both old writers saved all turns using the same schema."""
    data["format_version"] = 1
    del data["legacy_turns"]
    for turn in data["turns"]:
        if marked:
            turn["question_check"] = "current"
        else:
            del turn["question_check"]
    return data


async def test_original_evidence_survives_without_repeating_the_wrong_answer(case):
    memory, book, req, saver, reader = case
    original = v1(await pair(case), marked=False)
    old = original["turns"][-1]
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
            v1(data, marked=False)
        if damage == "changed_reply":
            saved["reply"]["text"] += "!"
        if damage == "changed_source":
            saved["request"]["requirements"][1]["source_sets"] = [["sales"]]
    with pytest.raises(ValueError):
        Journal.read(json.dumps(data)).restore()


async def test_a_v1_omission_retires_once_and_new_turns_cannot_publish_the_prior_status(case):
    memory, book, _, saver, reader = case
    old = v1(await pair(case), marked=True)
    prior = old["turns"][-1]
    prior["request"]["question"] += ". Отдельно укажи расходы."
    raw = json.dumps(old)
    original = Journal.model_validate_json(raw)
    await memory._graph.aupdate_state(memory._config, {"journal": raw}, as_node="check")
    fresh = restart(saver, reader)
    journal = await fresh.history()
    assert journal.format_version == 2 and journal.legacy_turns == len(original.turns)
    assert journal.turns[:-1] == original.turns[:-1]
    last = journal.turns[-1]
    assert last.request_coverage == "unresolved" and not last.for_replay().verification
    assert last.verification == original.turns[-1].verification
    assert not journal.restore().display
    with pytest.raises(Conflict):
        journal.append(original.turns[-1])
    req = command(journal.restore(), "fresh", question="Покажи скидки")
    model = script(
        bind(req, 2), ("read_rows", dict(row_keys=["rebates"])),
        ("plan_claims", dict(claims=[dict(key="target_1", left="s1")])),
        ("finish", dict(drafts=[value("target_1", "s1", 11000000)])),
    )
    answer = await run_question(fresh, req, book, model)
    assert answer.question_check == "checked_v2" and answer.request_coverage == "contract_met"
    cold = restart(saver, reader)
    assert await run_question(cold, req, book, script()) == answer
    saved = await cold.history()
    assert saved.turns[:-1] == journal.turns and saved.legacy_turns == journal.legacy_turns
    assert Journal.read(saved.model_dump_json()).restore() == saved.restore()


@pytest.mark.parametrize("damage", [
    "v1", "mixed", "missing", "old_mark", "prefix", "unversioned", "downgrade",
])
async def test_a_marker_alone_cannot_turn_a_new_request_into_a_migratable_one(case, damage):
    data = await pair(case)
    last = data["turns"][-1]
    if damage == "v1":
        data["format_version"] = 1
    elif damage == "mixed":
        v1(data, marked=False)
        last["question_check"] = "current"
    elif damage == "missing":
        del last["question_check"]
    elif damage == "old_mark":
        last["question_check"] = "current"
    elif damage == "prefix":
        data["legacy_turns"] = len(data["turns"])
    elif damage == "unversioned":
        del data["legacy_turns"]
    elif damage == "downgrade":
        data["format_version"] = 1
        del data["legacy_turns"]
    with pytest.raises(ValueError):
        Journal.read(json.dumps(data)).restore()
