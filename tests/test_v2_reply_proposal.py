"""The planner points to the answer. Only the saved pause can bind it."""

from copy import deepcopy

import pytest
from pydantic import ValidationError

from finance_context_agent.v2.clarification_reply import apply_reply, open_prompt
from finance_context_agent.v2.interpretation import interpret
from finance_context_agent.v2.reply_proposal import ReplyProposal, confirm_reply
from finance_context_agent.v2.tools.data_contract import Gap, make_ref

IDENTITY = ["client", "user", "thread", "book", "snapshot", "catalog"]
OPTIONS = ["Город", "План 2031"]
ROWS = [
    {"sheet": "План 2031", "label": "Revenue"},
    {"sheet": "Город", "label": "Выручка"},
    {"sheet": "Север 2", "label": "Revenue"},
]


def pending(answer, *, slot="sheet", options=OPTIONS, original="Покажи выручку за 2043 год."):
    req = dict(interpret(original, None), part=1, revision="r1", quote=original)
    task = {
        "job": "book",
        "turn": "asked",
        "requirements": [req],
        "parts": [{"quote": original}],
        "reads": [{"part": 1}],
    }
    ident = IDENTITY if options else [*IDENTITY[:4], None, None]
    task = open_prompt(task, ident, slot, "Уточните выбор", list(options))
    return dict(task, parent="asked", turn="reply", slot=slot, question=answer)


def resolve(task, choice, *, rows=ROWS, **changes):
    proposal = ReplyProposal(prompt_id=task["open"]["id"], choice=choice, **changes)
    original = deepcopy(task)
    try:
        return confirm_reply(task, IDENTITY, rows, proposal)
    finally:
        assert task == original


@pytest.mark.parametrize(
    "answer,choice",
    [
        ("Второй, пожалуйста.", "Второй"),
        ("Пожалуйста, второй лист.", "второй"),
        ("The second one, please.", "The second one"),
        ("Please use the second sheet.", "the second sheet"),
        ("Давай на листе «План 2031», пожалуйста.", "План 2031"),
        ("Давай на листе «План 2031», пожалуйста.", "на листе «План 2031»"),
        ("Давай на листе «План 2031», пожалуйста.", "«План 2031»"),
    ],
)
def test_choice_uses_presentation_order_and_original_offsets(answer, choice):
    task = pending(answer)
    result = resolve(task, choice)
    assert result["question"] == answer
    assert result["reply_identity"] == IDENTITY
    assert result["reply"]["value"] == "План 2031"
    assert result["changed"] == [1] and not result["reads"] and "open" not in result
    [req] = result["requirements"]
    assert req["sheet"] == "План 2031" and req["explicit"]["years"] == ["2043"]
    [change] = req["changes"]
    for item in [result["reply"], change]:
        assert answer[item["start"] : item["end"]] == item["quote"] == choice
    assert req["revision"] == make_ref("req", "book", "reply", dict(req, revision="r1"))


def test_without_list_only_unique_full_title_can_resolve_the_choice():
    task = pending("Давай на листе «Север 2», пожалуйста.", options=[])
    assert resolve(task, "Север 2")["reply"]["value"] == "Север 2"
    with pytest.raises(Gap):
        resolve(task, "Север 2", rows=[*ROWS, dict(sheet="СЕВЕР 2", label="Выручка")])
    with pytest.raises(Gap):
        resolve(pending("Второй, пожалуйста.", options=[]), "Второй")
    with pytest.raises(Gap):
        resolve(pending("Второй, пожалуйста."), "Второй", rows=ROWS[1:])


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize(
    "slot,titles,answer",
    [
        ("sheet", ["Лист 2", "Лист 3"], "Лист 2, пожалуйста."),
        ("sheet", ["Sheet 2", "Sheet 3"], "Please use Sheet 2."),
        ("row", ["Row 2", "Row 3"], "Please use Row 2."),
        ("row", ["Строку 2", "Строку 3"], "Строку 2, пожалуйста."),
    ],
)
def test_a_number_inside_a_catalogue_title_is_not_an_ordinal(slot, titles, answer, reverse):
    rows = [{"sheet" if slot == "sheet" else "label": title} for title in titles]
    if reverse:
        rows.reverse()
    task = pending(answer, slot=slot, options=titles)
    with pytest.raises(Gap):
        resolve(task, "2", rows=rows)
    assert resolve(task, titles[0], rows=rows)["reply"]["value"] == titles[0]
    direct = pending(titles[0], slot=slot, options=titles)
    assert apply_reply(direct, IDENTITY, rows)["reply"]["value"] == titles[0]


@pytest.mark.parametrize("title", ["Второй", "Second", "2"])
def test_an_ordinal_and_a_literal_title_must_agree_unless_quoted(title):
    titles = [title, "Другой лист"]
    rows = [{"sheet": t} for t in titles]
    direct = pending(title, options=titles)
    assert apply_reply(direct, IDENTITY, rows).get("open")
    with pytest.raises(Gap):
        resolve(pending(f"{title}, пожалуйста.", options=titles), title, rows=rows)
    task = pending(f"«{title}», пожалуйста.", options=titles)
    for quote in (title, f"«{title}»"):
        reply = resolve(task, quote, rows=rows)["reply"]
        assert reply["value"] == title
        assert task["question"][reply["start"] : reply["end"]] == quote
    same = pending(f"{title}, пожалуйста.", options=titles[::-1])
    assert resolve(same, title, rows=rows)["reply"]["value"] == title


def test_a_sheet_marker_can_be_part_of_the_title():
    titles = ["Лист Город", "Город"]
    rows = [{"sheet": t} for t in titles]
    with pytest.raises(Gap):
        resolve(pending("Лист Город, пожалуйста.", options=titles), "Город", rows=rows)
    for answer, title in [
        ("«Лист Город», пожалуйста.", titles[0]),
        ("Лист «Город», пожалуйста.", titles[1]),
        ("Город, пожалуйста.", titles[1]),
    ]:
        task = pending(answer, options=titles)
        assert resolve(task, title, rows=rows)["reply"]["value"] == title
    ordinary = pending("Please use the second sheet.", options=["Sheet 2", "Sheet 3"])
    rows = [{"sheet": "Sheet 3"}, {"sheet": "Sheet 2"}]
    assert resolve(ordinary, "second", rows=rows)["reply"]["value"] == "Sheet 3"


@pytest.mark.parametrize(
    "slot,answer,choice",
    [
        ("sheet", "Покажи прибыль на листе «Город».", "Город"),
        ("sheet", "На листе «Город» покажи прибыль.", "Город"),
        ("period", "Покажи прибыль за 2044.", "2044"),
        ("period", "За 2044 год покажи прибыль.", "2044"),
    ],
)
def test_a_dimension_of_the_new_request_does_not_answer_the_old_one(slot, answer, choice):
    task = pending(answer, slot=slot, options=[], original="Покажи EBITDA.")
    request = "Покажи прибыль" if answer.startswith("Покажи") else "покажи прибыль."
    with pytest.raises(Gap):
        resolve(task, choice, additional=dict(quote=request, label="Прибыль"))


def test_period_and_choice_cannot_be_extracted_from_one_title():
    titles = ["Лист 2", "Лист 3"]
    rows = [{"sheet": t} for t in titles]
    task = pending("Лист 2, но уже за 2044 год.", options=titles)
    with pytest.raises(Gap):
        resolve(task, "2", period="2044", rows=rows)
    result = resolve(task, "Лист 2", period="2044", rows=rows)
    assert result["parts"][0]["sheet"] == "Лист 2"
    assert result["parts"][0]["periods"] == ["2044"]
    with pytest.raises(Gap):
        resolve(pending("План 2031, пожалуйста."), "План", period="2031")


def test_row_and_period_slots_reuse_their_own_checks():
    row = pending("Вторую, пожалуйста.", slot="row", options=["Выручка", "Revenue"])
    assert resolve(row, "Вторую")["requirements"][0]["label"] == "Revenue"
    date = pending("За 2044 год, пожалуйста.", slot="period", options=[], original="Покажи EBITDA.")
    assert resolve(date, "2044")["parts"][0]["periods"] == ["2044"]
    with pytest.raises(Gap):
        resolve(pending("Второй лист", slot="row", options=["Выручка", "Revenue"]), "Второй")


@pytest.mark.parametrize(
    "answer,choice,extra,label",
    [
        (
            "План 2031. Ещё покажи прибыль за тот же год.",
            "План 2031",
            "Ещё покажи прибыль за тот же год.",
            "Прибыль",
        ),
        (
            "Север 2. И ещё покажи валовую прибыль за тот же год.",
            "Север 2",
            "покажи валовую прибыль за тот же год",
            "Валовая прибыль",
        ),
        (
            "Второй. Ещё покажи Gross profit за 2043.",
            "Второй",
            "Ещё покажи Gross profit за 2043.",
            "Gross profit",
        ),
        ("2. Ещё покажи EBITDA за 2043.", "2", "Ещё покажи EBITDA за 2043.", "EBITDA"),
        (
            "Покажи ещё EBITDA за 2043. Выбираю второй лист.",
            "второй",
            "Покажи ещё EBITDA за 2043.",
            "EBITDA",
        ),
        (
            "Second. Also show Gross profit for that year.",
            "Second",
            "Also show Gross profit for that year.",
            "Gross profit",
        ),
    ],
)
def test_two_disjoint_fragments_in_either_order(answer, choice, extra, label):
    task = pending(answer)
    result = resolve(task, choice, additional=dict(quote=extra, label=label))
    # The next admission stage checks the label and appends the extra requirement.
    assert len(result["requirements"]) == 1 and result["question"] == answer
    reply = result["reply"]
    assert answer[reply["start"] : reply["end"]] == choice
    assert reply["value"] == ("Север 2" if choice == "Север 2" else "План 2031")


@pytest.mark.parametrize("period", ["2044", "за 2044 год"])
def test_change_binds_year_to_same_target_and_keeps_both_revisions(period):
    answer = "Пожалуйста, План 2031, но уже за 2044 год."
    task = pending(answer)
    result = resolve(task, "План 2031", period=period)
    [req] = result["requirements"]
    assert req["sheet"] == "План 2031" and req["explicit"]["years"] == ["2044"]
    assert result["parts"][0]["periods"] == ["2044"]
    sheet, date = req["changes"]
    assert sheet["parent"] == "r1" and date["parent"] not in ("r1", req["revision"])
    for change, quote in [(sheet, "План 2031"), (date, period)]:
        assert answer[change["start"] : change["end"]] == change["quote"] == quote


def test_a_correction_only_invalidates_the_target_and_its_dependants():
    task = pending("Второй, но уже за 2044 год.")
    for n, name in enumerate(["Gross profit", "EBITDA"], 2):
        quote = f"Покажи {name} на листе «Город» за 2043."
        req = dict(interpret(quote, None), part=n, revision=f"r{n}", quote=quote, sheet="Город")
        if n == 2:
            req["shared_from"] = 1
        task["requirements"].append(req)
        task["parts"].append(dict(quote=quote, sheet="Город", periods=["2043"]))
        task["reads"].append({"part": n})
    task = open_prompt(dict(task, turn="asked"), IDENTITY, "sheet", "Уточните лист", OPTIONS)
    task["turn"] = "reply"
    updated = resolve(task, "Второй", period="2044")
    assert updated["changed"] == [1, 2] and updated["reads"] == [{"part": 3}]
    assert updated["parts"][1]["periods"] == ["2044"]
    assert updated["requirements"][1]["sheet"] == "Город"
    assert updated["requirements"][2] == task["requirements"][2]
    assert updated["parts"][2] == task["parts"][2]


@pytest.mark.parametrize(
    "original",
    [
        "Покажи Revenue за 2043, не читай 2044.",
        "Покажи Revenue за 2043, не показывай 2044.",
        "Покажи Revenue за 2043Q2.",
        "Покажи Revenue за 2041–2043.",
        "Покажи Revenue за последние три года.",
    ],
)
def test_annual_correction_cannot_discard_an_existing_constraint(original):
    with pytest.raises(Gap):
        resolve(pending("Второй, но за 2044.", original=original), "Второй", period="2044")


@pytest.mark.parametrize(
    "answer,choice",
    [
        ("Не второй.", "второй"),
        ("Never the second.", "the second"),
        ("Второй или первый?", "Второй"),
        ("Второй. Хотя нет, первый", "Второй"),
        ("Второй. Хотя нет, первый", "первый"),
        ("Второй, пожалуйста.", "Первый"),
        ("второй или второй.", "второй"),
        ("Двадцать второй.", "второй"),
        ("Второй, пожалуйста.", ""),
        ("Третий, пожалуйста.", "Третий"),
        ("План 2031, но уже за 2044 год.", "План 2031"),
        ("Север 2, пожалуйста.", "2"),
        ("Второй. Покажи ещё прибыль.", "Второй"),
        ("Второй. Не читай 2043.", "Второй"),
        ("Второй. Показать только прогноз.", "Второй"),
        ("Второй. Выручка +5%.", "Второй"),
    ],
)
def test_cannot_cherry_pick_a_choice(answer, choice):
    with pytest.raises(Gap):
        resolve(pending(answer), choice)


@pytest.mark.parametrize(
    "extra",
    [
        "Хотя нет, первый. Покажи прибыль.",
        "Лучше Город. Покажи прибыль.",
        "Или первый. Покажи прибыль.",
        "Покажи прибыль, но не на этом листе.",
        "Покажи ещё прибыль за 2043–2045.",
        "Покажи ещё прибыль за 2043 со страницы 2.",
        "Покажи ещё прибыль вместо выручки.",
    ],
)
def test_extra_cannot_hide_a_rejected_choice_or_numbers(extra):
    with pytest.raises(Gap):
        resolve(
            pending(f"Второй. {extra}"), "Второй", additional=dict(quote=extra, label="прибыль")
        )


def test_extra_cannot_overlap_the_choice_or_leave_a_tail():
    answer = "Второй. Ещё покажи прибыль, не читай 2043."
    for fragment in (answer, "Ещё покажи прибыль", "Покажи прибыль"):
        with pytest.raises(Gap):
            resolve(pending(answer), "Второй", additional=dict(quote=fragment, label="прибыль"))
    with pytest.raises(Gap):
        resolve(
            pending("Покажи ещё Север 2"),
            "2",
            additional=dict(quote="Покажи ещё Север", label="Север"),
        )


@pytest.mark.parametrize("change", ["id", "options", "revision", "parent", *range(6)])
def test_replay_or_stale_choice_is_rejected(change):
    task = pending("Второй, пожалуйста.")
    ident = list(IDENTITY)
    proposal = ReplyProposal(prompt_id=task["open"]["id"], choice="Второй")
    accepted = confirm_reply(task, ident, ROWS, proposal)
    with pytest.raises(Gap):
        confirm_reply(accepted, ident, ROWS, proposal)
    if change == "id":
        proposal.prompt_id = "expired"
    elif change == "revision":
        task["requirements"][0]["revision"] = "changed"
    elif change == "options":
        task["open"]["options"].reverse()
    elif change == "parent":
        task["parent"] = "other"
    else:
        ident[change] = "other"
    with pytest.raises(Gap, match="stale_clarification"):
        confirm_reply(task, ident, ROWS, proposal)


def test_proposal_forbids_two_changes_or_server_owned_fields():
    add = dict(quote="Покажи EBITDA.", label="EBITDA")
    for extra in (dict(additional=add, period="2044"), dict(slot="sheet"), dict(part=2)):
        with pytest.raises(ValidationError):
            ReplyProposal(prompt_id="pause", choice="Второй", **extra)
    with pytest.raises(ValidationError):
        ReplyProposal(prompt_id="pause", choice=2)
