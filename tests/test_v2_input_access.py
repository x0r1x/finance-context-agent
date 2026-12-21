"""Guard every route to FCB, even when the proposed action carries no task."""

from unittest.mock import AsyncMock

import pytest
from langgraph.checkpoint.memory import MemorySaver

from finance_context_agent.v2.interpretation import interpret
from finance_context_agent.v2.session import preceding_prompt
from finance_context_agent.v2.task import initial_task
from finance_context_agent.v2.tools.data import execute_data
from tests.test_v2_admission import state
from tests.test_v2_pending_reply import Locations, pause
from tests.test_v2_scope_dialogue import (
    LABEL,
    OPEN,
    YEARS,
    Annual,
    Gateway,
    action,
    application,
    finish,
    read,
    send,
)
from tests.test_v2_scoped_clarification import question
from tests.test_v2_task_scope import context


@pytest.mark.parametrize(
    "ban",
    [
        "Не используй 2032 и 2036.",
        "Не используй прогноз.",
        "Не читай прогноз.",
        "Не учитывай прогнозные данные.",
        "Не бери прогноз.",
        "Не используй 2034, а также 2035.",
        "Не используй 2034 или 2035.",
        "Не используй 2034 и следующие годы.",
        "Не читайте 2034–2036 годы.",
        "Do not read forecast years.",
        "Don't use 2034 or 2035.",
    ],
)
@pytest.mark.parametrize("wire", ["native", "json"])
async def test_unclear_input_takes_priority_over_method_and_overview(ban, wire):
    parser, saver = Annual(reverse=wire == "json"), MemorySaver()
    parser.get_summary = AsyncMock(side_effect=AssertionError("read before clarification"))
    q = f"В каком году выручка была меньше всего за 2032–2036 годы? {ban}"
    model = Gateway([action(wire, "book_overview", {}, "overview")])
    result = await send(application(parser, model, saver, wire), q, "blocked")
    prompt = question(result)
    assert "запрещено читать" in prompt and "минимум" not in prompt
    assert not model.history and not parser.lookups
    [req] = state(saver)["task"]["requirements"]
    assert req["blocked_input"] and req["quote"] == q
    parser.get_summary.assert_not_called()


@pytest.mark.parametrize("reverse", [False, True])
async def test_even_an_issued_reference_needs_permission_before_access(reverse):
    parser = Annual(reverse=reverse)
    ctx = context(parser, OPEN)
    found = await execute_data("find_rows", {"query": LABEL}, ctx, scoped=True)
    ctx.state = found["state"]
    row = {"row_ref": found["data"]["rows"][0]["ref"], "periods": YEARS}
    issued = await execute_data("read_series", row, ctx, scoped=True)
    ctx.state = issued["state"]
    obs = issued["data"]["observations"][0]
    refs = issued["data"]["refs"]
    parser.get_summary = AsyncMock(side_effect=AssertionError("no publication access"))
    parser.lookups = 0
    for ban in ("Не читай 2023 и 2027.", "Do not read forecast years."):
        ctx.question = f"Покажи {LABEL} по группе. {ban}"
        for name, args in (
            ("book_overview", {}),
            ("find_rows", {"query": LABEL}),
            ("read_series", row),
            ("read_table", {"rows": [{"sheet": "Баланс", "label": LABEL}], "periods": YEARS}),
            ("inspect_formula", {"observation_ref": obs["ref"]}),
            ("inspect_cell_kind", {"observation_ref": obs["ref"]}),
            ("compute", {"scope": refs["scope_ref"], "expr": {"min": refs["series_ref"]}}),
        ):
            result = await execute_data(name, args, ctx, scoped=True)
            assert result["status"] == "ambiguous", name
            assert not result["facts"] and not result["data"] and "state" not in result
    assert not parser.lookups
    parser.get_summary.assert_not_called()


@pytest.mark.parametrize("reverse", [False, True])
async def test_overview_skips_unfiltered_probe_only_for_input_ban(reverse):
    parser = Annual(reverse=reverse)
    first = parser.obs[0]["period_id"]
    ctx = context(parser, f"Какие листы есть в книге? Не читай {first}.")
    overview = await execute_data("book_overview", {}, ctx, scoped=True)
    assert overview["data"]["sections"] and not overview["data"]["observation_sample"]
    assert not parser.lookups
    ctx.question = "Какие листы есть в книге?"
    overview = await execute_data("book_overview", {}, ctx, scoped=True)
    [sample] = overview["data"]["observation_sample"]
    assert sample["cell"] == parser.cells[first] and parser.lookups == 1


@pytest.mark.parametrize("restriction", ["Не читай прогноз.", "Do not read 2034."])
async def test_old_operation_evidence_does_not_authorize_discovery(restriction):
    parser = Annual()
    parser.get_summary = AsyncMock(side_effect=AssertionError("old unverified input policy"))
    ctx = context(parser, "Какие листы есть в книге? " + restriction)
    old = {"quote": ctx.question, "operation_evidence": [], "forbidden_inputs": []}
    ctx.task = {"question": ctx.question, "requirements": [old]}
    result = await execute_data("book_overview", {}, ctx, scoped=True)
    assert result["status"] == "ambiguous" and not result["facts"]
    parser.get_summary.assert_not_called()


@pytest.mark.parametrize("wire", ["native", "json"])
async def test_new_ban_precedes_reopening_sources_and_requires_a_fresh_request(wire):
    parser, saver = Locations(), MemorySaver()
    await pause(parser, saver, wire)
    before = parser.get_summary
    parser.get_summary = AsyncMock(side_effect=AssertionError("resumed a forbidden lookup"))
    app = application(parser, Gateway([]), saver, wire)
    prompt = question(await send(app, "Второй. Не читай прогноз.", "ban"))
    assert "запрещено читать" in prompt
    assert question(await send(app, "2042", "year")) == prompt
    parser.get_summary.assert_not_called()
    parser.get_summary = before
    args = {"rows": [{"sheet": parser.second, "label": parser.title}], "periods": ["2043"]}
    model = Gateway([action(wire, "read_table", args, "read"), finish(wire, [])])
    q = f"Покажи выручку на листе «{parser.second}» за 2043 год. Не читай 2042."
    answer = await send(application(parser, model, saver, wire), q, "restated")
    assert answer["satisfactory"] and [c["cell"] for c in answer["citations"]] == ["K18"]


async def test_a_new_topic_does_not_inherit_a_blocked_request():
    parser, saver = Annual(), MemorySaver()
    app = application(parser, Gateway([]), saver, "native")
    question(await send(app, "Выручка? Не используй прогноз.", "ban"))
    model = Gateway([*read("native"), finish("native", [])])
    answer = await send(application(parser, model, saver, "native"), OPEN, "new")
    assert answer["satisfactory"] and {c["cell"] for c in answer["citations"]} == set(
        parser.cells.values()
    )


async def test_suspension_still_precedes_an_input_pause():
    app = application(Annual(), Gateway([]), MemorySaver(), "native")
    app.state.settings.v2_suspended = True
    answer = await send(app, "Выручка? Не читай прогноз.", "suspended")
    assert not answer["awaiting_user"] and not answer["satisfactory"]
    assert "v2:engine_suspended" in answer["gaps"]


async def test_another_client_cannot_restart_a_paused_request():
    parser, saver = Annual(), MemorySaver()
    app = application(parser, Gateway([]), saver, "native")
    question(await send(app, "Выручка? Не читай прогноз.", "ban"))
    paused = state(saver)
    current = dict(
        paused, question=OPEN, turn_id="fresh", preceding_prompt=preceding_prompt(paused)
    )
    ctx = context(parser, OPEN)
    ctx.task = initial_task(current, "b1")
    ctx.client, ctx.user_id, ctx.thread_id, ctx.job_id = ctx.task["open"]["identity"][:4]
    ctx.registry.jobs = AsyncMock(return_value=["b1"])
    ctx.client = "other"
    parser.get_summary = AsyncMock(side_effect=AssertionError("wrong client"))
    denied = await execute_data("book_overview", {}, ctx, scoped=True)
    assert denied["status"] == "unavailable" and "stale_clarification" in denied["missing"]
    parser.get_summary.assert_not_called()


def test_titles_exclusions_hidden_outputs_and_forbidden_inputs_are_distinct():
    for title in ("строка «Не читай прогноз»", 'on sheet "Do not read forecast years"'):
        assert not interpret(title, None).get("blocked_input")
    req = interpret("Минимум без 2031. Не читай 2032. Не показывай 2033.", None)
    assert not req.get("blocked_input")
    assert req["forbidden_inputs"] == ["2032"] and req["excluded_outputs"] == ["2033"]
    [rule] = req["conditions"]
    assert rule["action"] == "exclude" and rule["value"] == ["2031"]
