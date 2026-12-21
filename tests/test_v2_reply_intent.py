"""The model may point to one change. A copied menu item never grants a read."""

import pytest
from langgraph.checkpoint.memory import MemorySaver
from pydantic import ValidationError

from finance_context_agent.v2.clarification_reply import apply_reply
from finance_context_agent.v2.reply_proposal import (
    ChoiceQuoteRequired,
    ReplyProposal,
    confirmed_cancel,
)
from finance_context_agent.v2.reply_resolution import propose_reply
from finance_context_agent.v2.tools.data_contract import Gap
from tests.test_v2_pending_reply import Locations, pause
from tests.test_v2_reply_dialogue import proposal, table
from tests.test_v2_reply_proposal import IDENTITY, OPTIONS, ROWS, pending, resolve
from tests.test_v2_scope_dialogue import Gateway, action, application, finish, send


@pytest.mark.parametrize("wire", ["json", "native"])
@pytest.mark.parametrize(
    "answer,choice,year,cell",
    [
        ("Берём второй вариант.", "второй", None, "K18"),
        ("По второму.", "второму", None, "K18"),
        ("Второй. Год замени на 2044.", "Второй", "2044", "F18"),
        ("Second. Change the year to 2044.", "Second", "2044", "F18"),
    ],
)
async def test_bound_menu_index_and_full_change_reach_the_expected_cell(
    wire, answer, choice, year, cell
):
    parser, saver = Locations(), MemorySaver()
    await pause(parser, saver, wire)
    parser.rows.reverse()
    model = Gateway(
        [
            proposal(wire, choice, option_index=2, period=year),
            table(wire, parser, year=year or "2043"),
            finish(wire, []),
        ]
    )
    result = await send(application(parser, model, saver, wire), answer, "change")
    assert result["satisfactory"]
    [fact] = result["citations"]
    assert (fact["sheet"], fact["period_id"], fact["cell"]) == (parser.second, year or "2043", cell)


@pytest.mark.parametrize("reverse", [False, True])
def test_index_is_checked_against_the_presented_menu_even_when_the_title_is_literal(reverse):
    options = OPTIONS[::-1] if reverse else OPTIONS
    for choice in ("Первый", options[0]):
        task = pending(f"{choice}, пожалуйста.", options=options)
        reply = resolve(task, choice, option_index=1, rows=ROWS[::-1])["reply"]
        assert reply["value"] == options[0] and reply["quote"] == choice
        for index in (2, 3):
            with pytest.raises(Gap, match="unconfirmed_choice"):
                resolve(task, choice, option_index=index)
    with pytest.raises(Gap):
        resolve(pending("Город, пожалуйста.", options=[]), "Город", option_index=1)


@pytest.mark.parametrize("wire", ["json", "native"])
async def test_one_format_repair_is_a_fresh_call_for_the_same_live_question(wire):
    task = pending("По второму. Период измени на 2045.")
    args = dict(prompt_id=task["open"]["id"], option_index=2, period="2045")
    model = Gateway(
        [
            action(wire, "resolve_reply", dict(args, choice=OPTIONS[1]), "copied"),
            action(wire, "resolve_reply", dict(args, choice="второму"), "repaired"),
        ]
    )
    first, copied = await propose_reply(model, wire, task)
    with pytest.raises(ChoiceQuoteRequired) as failure:
        resolve(task, copied.choice, option_index=copied.option_index, period=copied.period)
    assert failure.value.proposal.choice == "второму"
    assert failure.value.candidate["reply"]["value"] == OPTIONS[1]
    second, repaired = await propose_reply(model, wire, task, error=failure.value.reason)
    assert first != second and model.history[0][1] == model.history[1][1]
    assert failure.value.reason in model.history[1][0]["content"]
    candidate = resolve(task, repaired.choice, option_index=repaired.option_index, period="2045")
    assert candidate["parts"][0]["periods"] == ["2045"]
    assert candidate["reply"]["quote"] == "второму" and candidate["reply"]["value"] == OPTIONS[1]


def test_copied_original_request_is_never_applied_as_an_extra_goal():
    task = pending("Берем первый.")
    copied = dict(quote=task["parts"][0]["quote"], label="Выручка")
    with pytest.raises(ChoiceQuoteRequired) as error:
        resolve(task, OPTIONS[0], additional=copied)
    assert error.value.proposal.additional is None
    with pytest.raises(Gap):
        resolve(task, "первый", additional=copied)


@pytest.mark.parametrize(
    "text,fields",
    [
        ("Первый. Нет, второй.", {}),
        ("Второй или первый?", {}),
        ("Не второй.", {}),
        ("Первый, пожалуйста.", {"option_index": 2}),
        ("Второй, пожалуйста.", {"option_index": 1}),
        ("Лист «Север 2».", {}),
        ("Второй. Возьми 2044 и 2045.", {"period": "2044"}),
        ("Второй. Год замени на 2044–2046.", {"period": "2044"}),
        ("Второй. Покажи выручку с 2044 по 2048 без 2046.", {"period": "2044"}),
        ("Second. Change the year to 2044, excluding 2043.", {"period": "2044"}),
        ("Второй, за 2044. Ещё покажи прибыль.", {"period": "2044"}),
    ],
)
def test_conflicting_choices_and_incomplete_edits_are_not_quoting_errors(text, fields):
    with pytest.raises(Gap) as exc:
        resolve(pending(text), OPTIONS[1], **fields)
    assert exc.value.reason != "choice_quote_required"
    with pytest.raises(Gap):
        resolve(pending(text), text.split()[0].strip(",."), **fields)


@pytest.mark.parametrize(
    "edit",
    [
        "Вместо выручки покажи прибыль.",
        "Нужна прибыль, выручку не надо.",
        "только речь о прибыли.",
        "Замени выручку на прибыль.",
        "Replace revenue with profit.",
    ],
)
def test_complete_replacement_span_cannot_be_repackaged_as_an_addition(edit):
    task = pending(f"Второй, {edit}")
    extra = dict(quote=edit, label="profit" if "profit" in edit else "Прибыль")
    reply = resolve(task, "Второй", replacement=extra)["reply"]
    assert reply["value"] == OPTIONS[1]
    with pytest.raises(Gap):
        resolve(task, "Второй", additional=extra)
    with pytest.raises(Gap):
        resolve(pending(f"Второй. {edit} За исключением 2043."), "Второй", replacement=extra)


@pytest.mark.parametrize("fragment", ["плюс прибыль", "прибыль"])
def test_explicit_addition_marker_can_be_inside_or_outside_the_quote(fragment):
    task = pending("По первому, плюс прибыль.")
    extra = dict(quote=fragment, label="Прибыль")
    assert resolve(task, "первому", additional=extra)["reply"]["value"] == OPTIONS[0]


@pytest.mark.parametrize(
    "text",
    [
        "Отмени запрос, больше не нужно.",
        "Забудь этот вопрос.",
        "Отмените расчёт, пожалуйста!",
        "Please cancel this request.",
    ],
)
def test_only_the_entire_cancellation_of_the_current_request_is_actionable(text):
    task = pending(text)
    cancel = ReplyProposal(prompt_id=task["open"]["id"], choice="", cancel=text)
    assert confirmed_cancel(task, cancel, rows=ROWS)
    for value in (None, text.split()[0], "Отмени"):
        assert not confirmed_cancel(task, cancel.model_copy(update={"cancel": value}))
    assert not confirmed_cancel(task, cancel.model_copy(update={"prompt_id": "other"}))


@pytest.mark.parametrize(
    "text",
    [
        "Не второй.",
        "Не отменяй запрос.",
        "Отмени запрос?",
        "Может, отмени запрос.",
        "Отмени запрос. Покажи EBITDA.",
        "Отмени только второй.",
        "Don't cancel the request.",
        "Show «Cancel».",
        "«Отмени запрос»",
    ],
)
def test_negation_uncertainty_and_other_actions_do_not_cancel(text):
    task = pending(text)
    cancel = ReplyProposal(prompt_id=task["open"]["id"], choice="", cancel=text)
    assert not confirmed_cancel(task, cancel)


@pytest.mark.parametrize(
    "slot,field,title", [("sheet", "sheet", "Отмени запрос"), ("row", "label", "Cancel")]
)
@pytest.mark.parametrize("shown", [False, True])
def test_ambiguous_title_neither_cancels_nor_selects_without_quotation(slot, field, title, shown):
    rows = [{field: title}]
    task = pending(title + ".", slot=slot, options=[title] if shown else [])
    cancel = ReplyProposal(prompt_id=task["open"]["id"], choice="", cancel=task["question"])
    assert not confirmed_cancel(task, cancel, rows=rows)
    assert apply_reply(task, IDENTITY, rows).get("open")
    quoted = pending(f"«{title}».", slot=slot, options=[title])
    assert apply_reply(quoted, IDENTITY, rows)["reply"]["value"] == title


@pytest.mark.parametrize(
    "changes",
    [
        dict(option_index=True),
        dict(option_index=0),
        dict(option_index="1"),
        dict(cancel="Cancel", choice="Second"),
        dict(cancel="Cancel", choice="", option_index=2),
        dict(cancel="Cancel", choice="", period="2043"),
        dict(replacement=dict(quote="Show profit", label="Profit"), period="2043"),
    ],
)
def test_reply_proposal_has_one_strict_change(changes):
    with pytest.raises(ValidationError):
        ReplyProposal.model_validate(dict({"prompt_id": "live", "choice": "Первый"}, **changes))
