"""A sheet choice cannot be committed independently of the observation edit."""

from copy import deepcopy

import pytest
from langgraph.checkpoint.memory import MemorySaver

from finance_context_agent.v2.admission import append_request, replace_request
from finance_context_agent.v2.reply_proposal import Additional
from finance_context_agent.v2.task import subject_for
from finance_context_agent.v2.tools.data_contract import Gap, TableRow
from tests.test_v2_admission import state
from tests.test_v2_pending_reply import Locations, pause
from tests.test_v2_reply_dialogue import add_metric, proposal, table
from tests.test_v2_reply_proposal import pending, resolve
from tests.test_v2_scope_dialogue import Gateway, application, finish, send

ORIGINAL = "Какова выручка за 2028? Сначала уточни лист."
ROWS = [
    dict(sheet=sheet, label=label)
    for sheet in ("Город", "План 2031")
    for label in ("Выручка", "Валовая прибыль", "Прибыль", "Денежные средства", "Займы")
]


@pytest.mark.parametrize("wire", ["native", "json"])
@pytest.mark.parametrize(
    "phrase, label",
    [
        ("И покажи валовую прибыль за тот же год.", "Валовая прибыль"),
        ("И валовую прибыль покажи за тот же год.", "Валовая прибыль"),
        ("И страховые взносы за тот же год покажи.", "Страховые взносы"),
        ("Плюс валовая прибыль.", "Валовая прибыль"),
        ("Also show the gross profit for that year.", "Gross profit"),
    ],
)
async def test_complete_added_title_in_either_order(wire, phrase, label):
    parser, saver = Locations(), MemorySaver()
    add_metric(parser, label)
    await pause(parser, saver, wire)
    parser.rows.reverse()
    parser.obs.reverse()
    model = Gateway(
        [
            proposal(wire, "Второй", additional=dict(quote=phrase, label=label)),
            table(wire, parser, extra=label),
            finish(wire, []),
        ]
    )
    result = await send(application(parser, model, saver, wire), f"Второй. {phrase}", "reply")
    assert result["satisfactory"], result
    assert [(c["sheet"], c["period_id"], c["cell"], c["value"]) for c in result["citations"]] == [
        (parser.second, "2043", "K18", "15"),
        (parser.second, "2043", "K90", "87"),
    ]
    first, second = state(saver)["task"]["requirements"]
    assert first["revision"] != second["revision"]
    assert second["source_from"] == second["shared_from"] == 1


def edit(quote, label, *, original=ORIGINAL, rows=ROWS, replace=True):
    extra = Additional(quote=quote, label=label)
    initial = pending(f"Первый. {quote}", original=original)
    change = {"replacement" if replace else "additional": extra}
    chosen = resolve(initial, "Первый", rows=rows, **change)
    chosen["presented_refs"] = ["old"]
    before = deepcopy(chosen)
    try:
        update = replace_request if replace else append_request
        return update(chosen, extra, rows), chosen
    finally:
        assert before == chosen


@pytest.mark.parametrize(
    "quote, label",
    [
        ("Вместо выручки покажи валовую прибыль.", "Валовая прибыль"),
        ("Вместо выручки валовую прибыль покажи.", "Валовая прибыль"),
        ("Нужна валовая прибыль, выручку не надо.", "Валовая прибыль"),
        ("Замени выручку на денежные средства.", "Денежные средства"),
        ("Покажи валовую прибыль вместо выручки.", "Валовая прибыль"),
    ],
)
def test_revision_keeps_choice_and_period_without_resurrecting_the_old_row(quote, label):
    task, chosen = edit(quote, label, rows=ROWS[::-1])
    assert not task["reads"] and not task.get("presented_refs")
    assert task["reply_identity"] == chosen["reply_identity"]
    [req] = task["requirements"]
    [part] = task["parts"]
    [choice, replacement] = req["changes"]
    prior = chosen["requirements"][0]
    assert choice["parent"] == "r1" and replacement["parent"] == prior["revision"]
    assert req["revision"] not in {"r1", prior["revision"]}
    assert replacement["quote"] == quote
    start, end = req["origin"]["start"], req["origin"]["end"]
    assert task["question"][start:end] == part["quote"] == req["quote"]
    assert "выруч" not in req["subject"] and "revenue" not in req["subject"]
    assert req["conditions"] == prior["conditions"]
    assert part["periods"] == ["2028"] and part["label"] == req["label"] == label
    for name in (label, "Выручка", "Займы"):
        row = dict(sheet="Город", label=name)
        args = TableRow(**row)
        if name == label:
            assert subject_for(task, args, row, task["question"], ROWS, scoped=True)[0] == 1
        else:
            with pytest.raises(Gap):
                subject_for(task, args, row, task["question"], ROWS, scoped=True)


@pytest.mark.parametrize(
    "replace, quote, label",
    [
        (False, "И валовую прибыль покажи за тот же год.", "Прибыль"),
        (False, "И прибыль покажи до налогов.", "Прибыль"),
        (False, "И денежные средства покажи.", "Займы"),
        (False, "And gross profit show for that year.", "Profit"),
        (True, "Вместо выручки покажи валовую прибыль.", "Прибыль"),
        (True, "Вместо выручки покажи денежные средства.", "Займы"),
        (True, "Вместо выручки покажи прибыль по группе.", "Прибыль"),
        (True, "Замени займы на прибыль.", "Прибыль"),
        (True, "И покажи прибыль.", "Прибыль"),
        (True, "Замени выручку на прибыль за 2030.", "Прибыль"),
        (True, "Замени выручку на прибыль и займы.", "Прибыль"),
    ],
)
def test_partial_title_and_contradictions_do_not_commit(replace, quote, label):
    with pytest.raises(Gap):
        edit(quote, label, replace=replace)


@pytest.mark.parametrize(
    "original",
    [
        "Покажи выручку за 2028, не читай 2029.",
        "Покажи выручку за 2028, не показывай 2029.",
        "Покажи выручку за 2028–2030.",
        "Покажи выручку по РСБУ за 2028.",
        "Покажи выручку за 2028. Только стрессовый сценарий.",
        "Покажи выручку за 2028Q1.",
    ],
)
def test_replacement_does_not_drop_constraints(original):
    with pytest.raises(Gap):
        edit("Замени выручку на прибыль.", "Прибыль", original=original)


def test_replacement_must_identify_one_row_on_the_chosen_sheet():
    for rows in (ROWS + [ROWS[1]], [row for row in ROWS if row != ROWS[1]]):
        with pytest.raises(Gap):
            edit("Вместо выручки покажи валовую прибыль.", "Валовая прибыль", rows=rows)


@pytest.mark.parametrize(
    "original",
    [
        'Show "Revenue" for 2036. First clarify the sheet.',
        "Clarify the sheet. Show revenue for 2036.",
        "Show revenue for 2036.",
    ],
)
def test_replacement_retains_the_original_english_title_and_calendar(original):
    rows = [
        dict(sheet=sheet, label=title)
        for title in ("Revenue", "Gross profit")
        for sheet in ("Город", "План 2031")
    ]
    task, _ = edit(
        "Replace revenue with gross profit.", "gross profit", rows=rows, original=original
    )
    assert task["parts"][0]["label"] == "Gross profit"
    assert task["parts"][0]["periods"] == ["2036"]


def test_origin_points_to_the_positive_occurrence_when_titles_overlap():
    task, _ = edit(
        "Замени валовую прибыль на прибыль.", "Прибыль", original="Покажи валовую прибыль за 2043."
    )
    [req] = task["requirements"]
    assert req["origin"]["start"] == task["question"].rindex("прибыль")


@pytest.mark.parametrize("qualifier", ["по МСФО", "по группе", "в стрессовом сценарии"])
def test_repeating_the_old_qualifier_cannot_discard_it(qualifier):
    old = "выручку " + qualifier
    rows = ROWS + [dict(sheet="Город", label=old), dict(sheet="План 2031", label=old)]
    with pytest.raises(Gap):
        edit(f"Замени {old} на прибыль.", "Прибыль", original=f"Покажи {old} за 2028.", rows=rows)
