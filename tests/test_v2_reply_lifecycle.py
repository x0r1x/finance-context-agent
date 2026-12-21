"""An open prompt may be cancelled or repaired, never used as an execution capability."""

import json

import pytest
from langgraph.checkpoint.memory import MemorySaver

from finance_context_agent.turn import run_config
from finance_context_agent.v2 import replay
from finance_context_agent.v2.session import build_input
from tests.test_v2_admission import state
from tests.test_v2_part_revisions import two_rows
from tests.test_v2_pending_reply import Locations, pause
from tests.test_v2_reply_dialogue import add_metric, proposal, table
from tests.test_v2_scope_dialogue import Gateway, action, application, finish, send
from tests.test_v2_scoped_clarification import ask as ask_slot


@pytest.fixture(params=["native", "json"])
def wire(request):
    return request.param


@pytest.mark.parametrize("cancel", [False, True])
async def test_resume_after_preparation_never_proposes_the_reply_again(wire, cancel):
    parser, saver = Locations(), MemorySaver()
    paused = await pause(parser, saver, wire)
    client, user, thread, job = paused["task"]["open"]["identity"][:4]
    cfg = run_config(thread, client=client, user_id=user)
    text = "Отмени запрос." if cancel else "Второй, пожалуйста."
    model = Gateway(
        [proposal(wire, "", cancel=text)]
        if cancel
        else [proposal(wire, parser.second), repair(wire)]
    )
    graph = application(parser, model, saver, wire).state.v2_graph
    snapshot = await graph.aget_state(cfg)
    digest = replay.fingerprint([{"role": "user", "content": text}], job)
    receipt = replay.begin(snapshot, "series", ["reply"], digest, job)
    command = build_input(snapshot, text, job, receipt.state)
    await graph.ainvoke(command, cfg, interrupt_after=["prepare"], durability="sync")
    prepared = await graph.aget_state(cfg)
    assert prepared.next == (("check",) if cancel else ("agent",))
    assert prepared.values["budget"] == len(model.history) == (1 if cancel else 2)
    resumed = Gateway([] if cancel else [table(wire, parser), finish(wire, [])])
    app = application(parser, resumed, saver, wire)
    result = await send(app, text, "reply")
    assert not result["awaiting_user"] and result["satisfactory"] != cancel
    assert await send(app, text, "reply") == result
    if cancel:
        assert not result["citations"] and not parser.lookups and not state(saver)["task"]
        assert (await send(app, "Второй.", "late"))["awaiting_user"]
        assert not resumed.history
    else:
        assert result["citations"][0]["cell"] == "K18"
        assert state(saver)["budget"] == 5


@pytest.mark.parametrize(
    "cancel,ordinal",
    [
        ("Отмени запрос, больше не нужно.", "Второй."),
        ("Забудь этот вопрос.", "Первый."),
        ("Cancel this request.", "The second one."),
    ],
)
async def test_cancel_survives_restart_replay_and_stale_choices(wire, cancel, ordinal):
    english = cancel.startswith("Cancel")
    parser, saver = Locations(english), MemorySaver()
    paused = await pause(parser, saver, wire, english=english)
    old_refs = paused["task"]["choice_refs"]
    model = Gateway([proposal(wire, "", cancel=cancel)])
    result = await send(application(parser, model, saver, wire), cancel, "cancel")
    assert not result["awaiting_user"] and not result["satisfactory"] and not result["citations"]
    assert "отменён" in result["choices"][0]["message"]["content"]
    assert len(model.history) == 1
    saved = state(saver)
    assert saved["budget"] == 1 and saved["gaps"] == ["v2:request_cancelled"]
    assert not any(saved[k] for k in ("task", "preceding_prompt", "user_question", "call", "facts"))
    assert not any(ref in json.dumps(saved["memory"]) for ref in old_refs)
    assert not saved["memory"].get("pending_selection")

    # The planner can still remember a row and the verifier accepts everything.
    old_read = {"row_ref": old_refs[-1], "periods": ["2043"]}
    model = Gateway([action(wire, "read_series", old_read, "old"), finish(wire, [])])
    app = application(parser, model, saver, wire, "refs")
    assert await send(app, cancel, "cancel") == result
    assert (await send(app, paused["question"], "pause"))["awaiting_user"]
    for index, text in enumerate(
        [
            ordinal,
            parser.second,
            f"«{parser.first}»",
            "2",
            "По второму.",
            "Последний вариант.",
            "Покажи последний вариант.",
            "Покажи за 2043 год.",
            "Второго.",
            f"Берём «{parser.first}».",
            f"По строке «{parser.second}».",
            "Берём второй вариант.",
            "Второй, но за 2043 год.",
        ]
    ):
        response = await send(app, text, f"orphan-{index}")
        assert response["awaiting_user"] and not response["citations"]
        assert "Что проверить" in response["choices"][0]["message"]["content"]
        assert not state(saver)["task"]
        assert await send(app, cancel, "cancel") == result
    assert not parser.lookups and not model.history

    fresh = f"Покажи {parser.title} на листе «{parser.second}» за 2043."
    result = await send(app, fresh, "fresh")
    assert not result["satisfactory"] and not result["citations"] and not parser.lookups
    prompt = json.loads(model.history[0][1]["content"])
    assert not prompt["preceding_clarification_exchange"]
    assert not prompt["pending_subjects"] and not prompt["confirmed_focus"]["issued_references"]
    assert not any(ref in str(prompt) for ref in old_refs)
    model = Gateway([table(wire, parser), finish(wire, [])])
    answer = await send(application(parser, model, saver, wire), fresh, "fresh-read")
    assert answer["satisfactory"] and answer["citations"][0]["cell"] == "K18"


async def test_cancel_retires_observations_even_after_an_unanswered_period_prompt(wire):
    parser, labels = await two_rows()
    saver = MemorySaver()
    quotes = ["Покажи выручку за 2025 год.", "Покажи прибыль. Уточни год для прибыли."]
    args = {
        "rows": [dict(part=1, sheet="Баланс", label=labels[0])],
        "periods": ["2025"],
        "task": [dict(quote=q, label=label) for q, label in zip(quotes, labels, strict=True)],
    }
    read = action(wire, "read_table", args, "read")
    ask = action(wire, "clarify", dict(slot="period", question="?"), "ask")
    cancel = "Отмени запрос."
    model = Gateway([read, ask, proposal(wire, "", cancel=cancel)])
    app = application(parser, model, saver, wire)
    assert (await send(app, " ".join(quotes), "pause"))["awaiting_user"]
    paused = state(saver)
    assert paused["facts"] and paused["memory"]["data_v2"]["scopes"]
    response = await send(app, cancel, "cancel")
    assert not response["awaiting_user"] and not response["citations"]
    saved = state(saver)
    assert not saved["facts"] and not saved["task"]
    assert all(not saved["memory"]["data_v2"][k] for k in ("obs", "scopes", "series", "rows"))
    assert (await send(app, "За 2026 год.", "late"))["awaiting_user"]
    assert len(model.history) == 3


@pytest.mark.parametrize("text", ["Не второй.", "Не отменяй запрос.", "Отмени или первый?"])
async def test_unproven_cancel_keeps_original_request(wire, text):
    parser, saver = Locations(), MemorySaver()
    original = await pause(parser, saver, wire)
    model = Gateway([proposal(wire, "", cancel=text), table(wire, parser), finish(wire, [])])
    app = application(parser, model, saver, wire)
    response = await send(app, text, "no")
    assert response["awaiting_user"] and not response["citations"] and not parser.lookups
    assert len(model.history) == 1
    assert state(saver)["task"]["requirements"] == original["task"]["requirements"]
    assert (await send(app, "Второй.", "choice"))["satisfactory"]


@pytest.mark.parametrize("failure", ["stale", "catalog", "revoked"])
async def test_cancellation_requires_the_same_prompt_publication_and_grant(wire, failure):
    parser, saver = Locations(), MemorySaver()
    await pause(parser, saver, wire)
    text = "Отмени запрос."

    def cancel(messages):
        if failure == "revoked":
            app.state.registry._used.clear()
        if failure == "catalog":
            parser.catalog = "changed"
        fields = {"prompt_id": "expired"} if failure == "stale" else {}
        return proposal(wire, "", cancel=text, **fields)(messages)

    model = Gateway([cancel])
    app = application(parser, model, saver, wire)
    result = await send(app, text, "cancel")
    assert not result["satisfactory"] and not result["citations"] and not parser.lookups
    assert "cancelled_options" not in state(saver)["memory"]
    assert result["awaiting_user"] == (failure == "stale")
    assert "v2:request_cancelled" not in result["gaps"]


async def test_a_conflicting_label_is_not_a_repairable_quote_error(wire):
    parser, saver = Locations(), MemorySaver()
    add_metric(parser, "Валовая прибыль")
    original = await pause(parser, saver, wire)
    extra = "И покажи валовую прибыль за тот же год."
    first = proposal(wire, parser.second, additional=dict(quote=extra, label="Прибыль"))
    model = Gateway([first])
    result = await send(application(parser, model, saver, wire), f"Второй. {extra}", "reply")
    assert result["awaiting_user"] and not parser.lookups and len(model.history) == 1
    assert state(saver)["task"]["requirements"] == original["task"]["requirements"]


async def test_native_repair_cannot_reuse_the_rejected_call_id():
    parser, saver = Locations(), MemorySaver()
    await pause(parser, saver, "native")
    model = Gateway([proposal("native", parser.second), repair("native", call_id="resolve")])
    app = application(parser, model, saver, "native")
    result = await send(app, "Второй, пожалуйста.", "retry")
    assert result["awaiting_user"] and state(saver)["budget"] == 2 and not parser.lookups


def repair(wire, *, choice="Второй", call_id="repair", **changes):
    def answer(messages):
        assert "choice_quote_required" in messages[0]["content"]
        prompt = json.loads(messages[1]["content"])["open_prompt"]
        args = dict(prompt_id=prompt["id"], choice=choice, option_index=2, **changes)
        return action(wire, "resolve_reply", args, call_id)

    return answer


@pytest.mark.parametrize("change", ["period", "replacement", "additional", "copied_subject"])
async def test_one_addressed_repair_shares_the_budget_and_preserves_the_requested_change(
    wire, change
):
    parser, saver = Locations(), MemorySaver()
    label = "Валовая прибыль"
    add_metric(parser, label)
    paused = await pause(parser, saver, wire)
    parser.rows.reverse()
    text, fields = "Второй, пожалуйста.", {}
    if change == "period":
        text, fields = "Второй, но за 2044 год.", {"period": "2044"}
        read = table(wire, parser, year="2044")
        expected = {"F18"}
    elif change == "replacement":
        extra = "Вместо выручки покажи валовую прибыль."
        fields = {"replacement": dict(quote=extra, label=label)}
        text = f"Второй. {extra}"
        args = dict(rows=[dict(sheet=parser.second, label=label)], periods=["2043"])
        read = action(wire, "read_table", args, "read")
        expected = {"K90"}
    elif change == "additional":
        extra = "И покажи валовую прибыль за тот же год."
        text = f"Второй. {extra}"
        fields = {"additional": dict(quote=extra, label=label)}
        read = table(wire, parser, extra=label)
        expected = {"K18", "K90"}
    else:
        read = table(wire, parser)
        expected = {"K18"}
    first = fields
    if change == "copied_subject":
        first = {"additional": dict(quote=paused["question"], label=parser.title)}

    def done(messages):
        assert json.loads(messages[-1]["content"])["stage"] == "finalize_with_available_evidence"
        return finish(wire, [])(messages[:-1])

    model = Gateway([proposal(wire, parser.second, **first), repair(wire, **fields), read, done])
    app = application(parser, model, saver, wire)
    app.state.settings.v2_model_calls = 5
    result = await send(app, text, "repair")
    assert result["satisfactory"], (result["gaps"], result["choices"])
    assert {c["cell"] for c in result["citations"]} == expected
    assert {c["sheet"] for c in result["citations"]} == {parser.second}
    saved = state(saver)
    assert saved["task"]["reply"]["quote"] == "Второй"
    assert saved["budget"] == 5 and saved["repairs"] == 1
    assert len(set(saved["call_ids"])) == len(saved["call_ids"])
    assert model.history[0][1] == model.history[1][1]
    assert await send(app, text, "repair") == result
    assert len(model.history) == 4


@pytest.mark.parametrize(
    "failure",
    ["budget", "timeout", "stale", "exhausted", "lost_goal", "revoked", "catalog", "snapshot"],
)
async def test_failed_repair_never_executes_part_of_the_request(wire, failure):
    parser, saver = Locations(), MemorySaver()
    add_metric(parser, "Валовая прибыль")
    original = await pause(parser, saver, wire)
    extra = "И покажи валовую прибыль за тот же год."
    fields = {"additional": dict(quote=extra, label="Валовая прибыль")}

    def second(messages):
        if failure == "timeout":
            raise TimeoutError
        if failure == "catalog":
            parser.catalog = "another_catalog"
        if failure == "snapshot":
            parser.etag = "another_snapshot"
        if failure == "revoked":
            app.state.registry._used.clear()
        if failure == "stale":
            return action(
                wire, "resolve_reply", dict(prompt_id="expired", choice="Второй"), "repair"
            )
        if failure == "exhausted":
            return repair(wire, choice=parser.second, **fields)(messages)
        return repair(wire, **({} if failure == "lost_goal" else fields))(messages)

    model = Gateway([proposal(wire, parser.second, **fields), second])
    app = application(parser, model, saver, wire)
    if failure == "budget":
        app.state.settings.v2_model_calls = 4
    result = await send(app, f"Второй. {extra}", "repair")
    saved = state(saver)
    assert not result["satisfactory"] and not result["citations"] and not parser.lookups
    assert saved["budget"] == len(model.history) == (1 if failure == "budget" else 2)
    if failure in {"revoked", "snapshot", "catalog"}:
        assert not saved["task"] and not result["awaiting_user"]
        assert "v2:stale_clarification" in result["gaps"]
    else:
        assert result["awaiting_user"]
        assert saved["task"]["requirements"] == original["task"]["requirements"]
        assert saved["task"]["open"]["id"] != original["task"]["open"]["id"]


@pytest.mark.parametrize(
    "slot,late",
    [
        ("phase", "Прогноз."),
        ("scenario", "Базовый сценарий."),
        ("perimeter", "По группе."),
        ("report", "МСФО."),
        ("basis", "За год."),
    ],
)
async def test_cancel_source_prompt_blocks_late_qualification_after_restart(wire, slot, late):
    parser, saver = Locations(distinct=True), MemorySaver()
    cancel = "Отмени запрос."
    gateway = Gateway([ask_slot(wire, slot, "?"), proposal(wire, "", cancel=cancel)])
    app = application(parser, gateway, saver, wire)
    question = "Покажи выручку за 2043."
    assert (await send(app, question, "old"))["awaiting_user"]
    assert state(saver)["task"]["open"]["slot"] == slot
    reply = await send(app, cancel, "cancel")
    assert not reply["awaiting_user"] and not reply["citations"]
    assert "v2:request_cancelled" in reply["gaps"] and not state(saver)["task"]
    resumed = Gateway([table(wire, parser), finish(wire, [])])
    after = await send(application(parser, resumed, saver, wire), late, "after")
    assert after["awaiting_user"] and not after["citations"]
    assert not parser.lookups and not resumed.history


def test_new_request_after_cancel_may_name_a_sheet_with_a_number():
    from finance_context_agent.v2.clarification import orphaned_choice

    assert not orphaned_choice(
        "Покажи выручку за 2043 год на листе «Филиал 2».", ["Группа", "Магазин"]
    )


def test_post_cancel_check_preserves_a_new_subject_after_the_date():
    from finance_context_agent.v2.clarification import orphaned_choice

    prompt = "За 2043 год покажи запасы готовой продукции."
    assert not orphaned_choice(prompt, ["Запасы сырья", "Запасы готовой продукции"])
