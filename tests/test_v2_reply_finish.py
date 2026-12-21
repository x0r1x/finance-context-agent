"""The choice fills a field. Only evidence for each accepted goal closes it."""

import json

import pytest
from langgraph.checkpoint.memory import MemorySaver

from finance_context_agent.v2.admission import check_completion
from finance_context_agent.v2.protocol import adapt_reply_finish, render
from finance_context_agent.v2.runtime import Finish
from finance_context_agent.v2.task import check_answer
from finance_context_agent.v2.verify import assert_explicit_period, check_meaning
from tests.test_v2_admission import state
from tests.test_v2_intent_safety import report_gap
from tests.test_v2_part_revisions import start
from tests.test_v2_pending_reply import Locations, pause
from tests.test_v2_scope_dialogue import Gateway, action, application, previous, send

pytestmark = pytest.mark.parametrize("wire", ["native", "json"])


@pytest.mark.parametrize("form", ["question", "echo", "stop", "missing", "wrong_echo"])
async def test_answer_to_choice_uses_the_original_goal_after_restart(wire, form):
    english = wire == "json"
    parser, saver = Locations(english), MemorySaver()
    original = (await pause(parser, saver, wire, english=english))["task"]["question"]
    parser.rows.reverse()
    choice = "The second one." if english else "Второй."
    table = {"rows": [{"sheet": parser.second, "label": parser.title}], "periods": ["2043"]}

    def answer(messages):
        refs = previous(messages)["fact_refs"]
        parts = [dict(quote=original, refs=refs)]
        if form in {"echo", "wrong_echo"}:
            parts.append(dict(quote=choice, refs=refs if form == "echo" else ["other"]))
        elif form == "stop":
            parts = [dict(quote=choice[:-1], refs=refs)]
        elif form == "missing":
            parts = [dict(quote=choice, missing=True)]
        return action(wire, "finish", dict(parts=parts), "finish")

    model = Gateway([action(wire, "read_table", table, "read"), answer, report_gap(wire, choice)])
    app = application(parser, model, saver, wire)
    result = await send(app, choice, "answer")
    if form in {"missing", "wrong_echo"}:
        assert not result["satisfactory"] and not result["citations"]
        assert original in result["choices"][0]["message"]["content"]
        if form == "wrong_echo":
            assert previous(model.history[-1])["code"] == "invalid_reply_echo"
    else:
        assert result["satisfactory"] and len(model.history) == 2
        [citation] = result["citations"]
        assert (citation["sheet"], citation["period_id"], citation["cell"], citation["value"]) == (
            parser.second,
            "2043",
            "K18",
            "15",
        )
    repeated = await send(app, choice, "answer")
    assert repeated["citations"] == result["citations"]
    assert repeated["gaps"] == result["gaps"]


async def mixed(wire):
    # Reuse two independently admitted reads and their real calendar bindings.
    _, saver, refs, _ = await start(wire)
    saved = state(saver)
    task = saved["task"]
    first, second = [p["quote"] for p in task["parts"]]
    choice = "Second." if wire == "json" else "Второй."
    task.update(
        parent="pause",
        question=choice + " " + second,
        reply=dict(id="choice", quote=choice, targets=[{"part": 1}], added=[2], turn=task["turn"]),
    )
    return task, saved["facts"], refs, first, second


def checked(task, facts, *items):
    parts = adapt_reply_finish(task, Finish(parts=list(items)), facts)
    assert adapt_reply_finish(task, parts, facts) == parts
    render(parts, task["question"], facts, task=task)
    result = check_answer(task, parts, facts)
    assert_explicit_period(parts, result, task=task)
    check_completion(task, parts, result)
    return parts


async def test_current_quote_groups_by_version_and_a_veto_preserves_the_other_goal(wire):
    task, facts, refs, first, second = await mixed(wire)
    question = task["question"]
    parts = checked(task, facts, dict(quote=question, refs=refs[::-1]))
    assert [p.refs for p in parts.parts] == [[refs[0]], [refs[1]]]
    assert render(parts, question, facts, task=task)["satisfactory"]
    assert parts == checked(
        task, facts, dict(quote=first, refs=refs[:1]), dict(quote=second, refs=refs[1:])
    )
    assert parts == checked(
        task,
        facts,
        dict(quote=first, refs=refs[:1]),
        dict(quote=task["reply"]["quote"], refs=refs[:1]),
        dict(quote=second, refs=refs[1:]),
    )

    class Judge:
        async def complete(self, *, messages, tools):
            payload = json.loads(messages[-1]["content"])
            assert [p["question_fragment"] for p in payload["parts"]] == [first, second]
            verdict = dict(decision="missing_part", supported_parts=[0])
            return action(wire, "verify_answer", verdict, "judge")

    supported = await check_meaning(Judge(), wire, question, "", parts, facts, 1)
    assert supported == checked(
        task,
        facts,
        dict(quote=task["reply"]["quote"], refs=refs[:1]),
        dict(quote=second, missing=True),
    )
    assert supported == checked(task, facts, dict(quote=question, refs=refs[:1], missing=True))
    final = render(supported, question, facts, task=task)
    assert not final["satisfactory"] and final["gaps"] == ["v2:part_unconfirmed"]
    assert second in final["draft"] and first not in final["draft"]
    assert final["citations"] == facts[refs[0]]["citations"]


async def test_an_unrelated_or_stale_proof_cannot_cover_a_gap(wire):
    task, facts, refs, first, second = await mixed(wire)
    question = task["question"]
    with pytest.raises(ValueError, match="wrong_task_part"):
        checked(task, facts, dict(quote=first, refs=refs), dict(quote=second, missing=True))
    with pytest.raises(ValueError, match="missing_resumed_part"):
        checked(task, facts, dict(quote=question, refs=[refs[0], refs[0]]))
    with pytest.raises(ValueError, match="unverified_read"):
        stale = {**facts, refs[1]: {**facts[refs[1]], "revision": "previous"}}
        checked(task, stale, dict(quote=question, refs=refs))
    with pytest.raises(ValueError, match="wrong_task_part"):
        inventory = {**facts, "listing": dict(part=1, text="Rows")}
        checked(task, inventory, dict(quote=question, refs=[*refs, "listing"]))
    with pytest.raises(ValueError, match="uncovered_question"):
        checked(task, facts, dict(quote=task["reply"]["quote"], refs=refs))
    with pytest.raises(ValueError, match="invalid_reply_echo"):
        checked(
            task,
            facts,
            dict(quote=first, refs=refs[:1]),
            dict(quote=task["reply"]["quote"], refs=refs[1:]),
            dict(quote=second, refs=refs[1:]),
        )
    legacy = Finish(parts=[dict(quote=first, refs=refs)])
    assert adapt_reply_finish({}, legacy, facts) is legacy
    with pytest.raises(ValueError, match="uncovered_question"):
        render(legacy, question, facts)
    task["requirements"][0]["operations"] = ["min", "max"]
    with pytest.raises(ValueError, match="unverified_operation"):
        checked(task, facts, dict(quote=first, refs=refs[:1]), dict(quote=second, missing=True))
