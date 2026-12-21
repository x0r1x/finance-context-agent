"""Open questions are tied to the actual prompt, its publication and the affected parts."""

import json
from copy import deepcopy
from unittest.mock import AsyncMock

import pytest
from langgraph.checkpoint.memory import MemorySaver

from finance_context_agent.v2 import admission
from finance_context_agent.v2.clarification_reply import change_period
from finance_context_agent.v2.session import preceding_prompt
from finance_context_agent.v2.task import initial_task
from finance_context_agent.v2.tools.data import execute_data
from tests.test_v2_admission import state
from tests.test_v2_intent_safety import assert_incomplete, report_gap
from tests.test_v2_scope_dialogue import Gateway, action, application, finish, previous, send
from tests.test_v2_scope_sources import YEARS, Regions
from tests.test_v2_scoped_clarification import ask, question
from tests.test_v2_task_scope import context


@pytest.fixture(params=["native", "json"])
def wire(request):
    return request.param


@pytest.fixture(params=[False, True], ids=["ru", "en"])
def english(request):
    return request.param


class Locations(Regions):
    catalog = "c1"

    def __init__(self, english=False, *, distinct=False):
        super().__init__()
        self.title = "Revenue" if english else "Выручка"
        self.first = "City" if english else "Город"
        self.second = "Plan 2031" if english else "План 2031"
        for item in [*self.rows, *self.obs]:
            west = item["row_key"] == "west"
            item.get("source", item)["sheet"] = self.second if west else self.first
            item["label"] = "EBITDA" if west and distinct else self.title

    async def get_axes(self, job):
        axes, _ = await super().get_axes(job)
        return axes, self.catalog


async def pause(parser, saver, wire, *, english=False, deferred=False):
    q = 'Show "Revenue" for 2043.' if english else "Покажи «Выручка» за 2043 год."
    search = action(wire, "find_rows", {"query": parser.title}, "find")
    prompt = ask(wire, "sheet", "Untrusted? 999")
    model = Gateway([prompt, search] if deferred else [search, prompt])
    output = await send(application(parser, model, saver, wire), q, "pause")
    result = state(saver)
    task = result["task"]
    opened = task["open"]
    assert opened["question"] == question(output)
    assert opened["options"] == [parser.first, parser.second]
    assert opened["identity"] == result["memory"]["data_v2"]["identity"]
    assert opened["identity"][4:] == [parser.etag, parser.catalog]
    assert opened["targets"] == [{"part": 1, "revision": task["requirements"][0]["revision"]}]
    assert "999" not in opened["question"] and len(model.history) == 2
    return result


@pytest.mark.parametrize("deferred", [False, True])
async def test_presented_order_survives_reordering_restart_and_replay(
    wire, english, deferred, monkeypatch
):
    parser, saver = Locations(english), MemorySaver()
    result = await pause(parser, saver, wire, english=english, deferred=deferred)
    task = result["task"]
    parser.rows.reverse()
    rows = result["memory"]["data_v2"]["rows"]
    [chosen] = [ref for ref in task["choice_refs"] if rows[ref]["sheet"] == parser.second]
    assert not rows[chosen]["selectable"]
    args = {"row_ref": chosen, "periods": ["2043"]}
    # Reusing a selected candidate is still a fresh read. No second interpretation.
    monkeypatch.setattr(admission, "interpret", lambda *_: pytest.fail("reinterpreted the task"))
    model = Gateway([action(wire, "read_series", args, "read"), finish(wire, [])])
    app = application(parser, model, saver, wire, "refs")
    text = "The second one." if english else "Второй."
    reply = await send(app, text, "choose")
    assert reply["satisfactory"], reply
    [cell] = reply["citations"]
    assert (cell["sheet"], cell["period_id"], cell["cell"], cell["value"]) == (
        parser.second,
        "2043",
        "K18",
        "15",
    )
    updated = state(saver)["task"]
    assert "open" not in updated and updated["changed"] == [1]
    assert updated["reply"]["id"] == task["open"]["id"]
    assert updated["reply"]["value"] == parser.second
    assert updated["requirements"][0]["quote"] == task["question"]
    assert updated["requirements"][0]["revision"] != task["requirements"][0]["revision"]
    assert (await send(app, text, "choose"))["citations"] == reply["citations"]
    assert updated == state(saver)["task"]


async def test_no_list_then_explicit_name_is_checked_before_a_repeat(wire, english):
    parser, saver = Locations(english), MemorySaver()
    q = "Show revenue for 2043." if english else "Покажи выручку за 2043 год."
    prompt = ask(wire, "sheet", "?")
    ordinal = "Second" if english else "Второй"

    def without_options(messages):
        prompt_id = json.loads(messages[1]["content"])["open_prompt"]["id"]
        args = {"prompt_id": prompt_id, "choice": ordinal}
        return action(wire, "resolve_reply", args, "resolve")

    first = application(parser, Gateway([prompt, without_options]), saver, wire)
    question(await send(first, q, "prompt"))
    assert state(saver)["task"]["open"]["options"] == []
    assert state(saver)["task"]["open"]["identity"][-2:] == [None, None]
    question(await send(first, ordinal, "ordinal"))
    assert not parser.lookups
    table = {"rows": [{"sheet": parser.second, "label": parser.title}], "periods": ["2043"]}
    model = Gateway([prompt, action(wire, "read_table", table, "read"), finish(wire, [])])
    second = application(parser, model, saver, wire)
    reply = await send(second, parser.second, "name")
    assert reply["satisfactory"] and reply["citations"][0]["cell"] == "K18"
    assert previous(model.history[1])["code"] == "clarification_already_answered"
    assert json.loads(model.history[0][1]["content"])["accepted_reply"]["value"] == parser.second


@pytest.mark.parametrize(
    "change",
    [
        "client",
        "user_id",
        "thread_id",
        "job_id",
        "revoked",
        "options",
        "revision",
        "publication",
        "catalog",
        "mid_lookup",
        "none",
    ],
)
async def test_adapter_checks_the_receipt_and_both_versions_before_reading(change):
    parser, saver = Locations(), MemorySaver()
    paused = await pause(parser, saver, "native")
    current = {
        **paused,
        "turn_id": "resumed",
        "question": "Второй",
        "preceding_prompt": preceding_prompt(paused),
    }
    ctx = context(parser, current["question"])
    ctx.turn_id = current["turn_id"]
    ctx.task = initial_task(current, "b1")
    ctx.client, ctx.user_id, ctx.thread_id, ctx.job_id = ctx.task["open"]["identity"][:4]
    ctx.state = paused["memory"]
    ctx.registry.jobs = AsyncMock(return_value=[] if change == "revoked" else ["b1", "b2"])
    if change in {"client", "user_id", "thread_id", "job_id"}:
        setattr(ctx, change, "b2")
    if change == "publication":
        parser.etag = "s2"
    if change == "catalog":
        parser.catalog = "c2"
    if change == "options":
        ctx.task["open"]["options"].reverse()
    if change == "revision":
        ctx.task["requirements"][0]["revision"] = "altered"
    if change == "mid_lookup":

        async def replace(job):
            parser.catalog = "c2"
            return parser.rows

        parser.list_rows = replace
    before = deepcopy(ctx.task)
    args = {"rows": [{"sheet": parser.second, "label": parser.title}], "periods": ["2043"]}
    result = await execute_data("read_table", args, ctx, scoped=True)
    if change == "none":
        assert result["status"] == "ok" and result["facts"][0]["citations"][0]["cell"] == "K18"
    else:
        assert result["status"] == "unavailable" and not result["facts"]
        assert ctx.task == before and not parser.lookups


@pytest.mark.parametrize("wrong", [False, True])
async def test_period_breaks_only_the_second_parts_inherited_date(wire, english, wrong):
    parser, saver = Locations(english, distinct=True), MemorySaver()
    quotes = (
        ["Show revenue for 2041.", "Also display EBITDA."]
        if english
        else ["Покажи выручку за 2041 год.", "И покажи EBITDA."]
    )
    task = [{"quote": quotes[0], "label": parser.title}, {"quote": quotes[1], "label": "EBITDA"}]
    prompt = action(wire, "clarify", {"slot": "period", "task": task, "question": "?"}, "ask")
    first = application(parser, Gateway([prompt]), saver, wire)
    question(await send(first, " ".join(quotes), "prompt"))
    before = state(saver)["task"]
    assert before["requirements"][1]["shared_from"] == 1
    assert [t["part"] for t in before["open"]["targets"]] == [2]
    text = "For 2043." if english else "За 2043 год."
    args = {
        "rows": [
            {"part": 1, "sheet": parser.first, "label": parser.title},
            {"part": 2, "sheet": parser.second, "label": "EBITDA"},
        ],
        "periods": ["2041"] if wrong else ["2043", "2041"],
    }
    read = action(wire, "read_table", args, "read")
    second = application(
        parser, Gateway([read, finish(wire, []), report_gap(wire, text)]), saver, wire
    )
    reply = await send(second, text, "period")
    after = state(saver)["task"]
    assert after["changed"] == [2]
    assert after["requirements"][0] == before["requirements"][0]
    changed = after["requirements"][1]
    assert "shared_from" not in changed
    assert changed["revision"] != before["requirements"][1]["revision"]
    assert changed["explicit"]["years"] == ["2043"]
    assert changed["conditions"][0]["value"] == ["2043"]
    assert changed["changes"][0]["quote"] == text
    if wrong:
        assert_incomplete(reply)
        assert not any(c["label"] == "EBITDA" for c in reply["citations"])
    else:
        assert reply["satisfactory"], reply
        assert {(c["period_id"], c["cell"]) for c in reply["citations"]} == {
            ("2041", "B18"),
            ("2043", "K18"),
        }
    modified = change_period({**before, "question": text}, 1, text, "change-common")
    assert modified["changed"] == [1, 2]
    assert all(r["explicit"]["years"] == ["2043"] for r in modified["requirements"])


@pytest.mark.parametrize("missing_maximum", [False, True])
async def test_a_shared_sheet_fills_both_goals_but_one_extremum_cannot(
    wire, english, missing_maximum
):
    parser, saver = Locations(english), MemorySaver()
    quotes = (
        ["Find the minimum revenue for all years.", "And the maximum revenue for all years."]
        if english
        else ["Найди минимум выручки за все годы.", "И максимум выручки за все годы."]
    )
    task = [{"quote": q, "label": parser.title} for q in quotes]
    prompt = action(wire, "clarify", {"slot": "sheet", "task": task, "question": "?"}, "ask")
    first = application(parser, Gateway([prompt]), saver, wire)
    question(await send(first, " ".join(quotes), "prompt"))
    selected = parser.first
    table = {"rows": [{"sheet": selected, "label": parser.title, "part": 1}], "periods": YEARS}
    refs, facts = {}, []

    def calculate(op):
        def call(messages):
            result = previous(messages)
            if not refs:
                refs.update(result["data"]["rows"][0]["refs"])
            else:
                facts.extend(result["fact_refs"])
            args = {"scope": refs["scope_ref"], "expr": {op: refs["series_ref"]}}
            return action(wire, "compute", args, op)

        return call

    def done(messages):
        facts.extend(previous(messages)["fact_refs"])
        part = {"quote": selected, "refs": facts}
        return action(wire, "finish", {"parts": [part]}, "answer")

    steps = [action(wire, "read_table", table, "read"), calculate("min")]
    if not missing_maximum:
        steps.append(calculate("max"))
    model = Gateway([*steps, done, report_gap(wire, selected)])
    reply = await send(application(parser, model, saver, wire), selected, "choice")
    assert state(saver)["task"]["changed"] == [1, 2]
    if missing_maximum:
        assert_incomplete(reply)
    else:
        assert reply["satisfactory"], reply
        assert {c["sheet"] for c in reply["citations"]} == {selected}
        assert {c["cell"] for c in reply["citations"]} == {"B18", "C18", "D18", "E18"}


@pytest.mark.parametrize("year", ["2041", "2043"])
async def test_phase_reply_cannot_be_dropped_while_restoring_the_original_question(
    english, wire, year
):
    parser, saver = Locations(english, distinct=True), MemorySaver()
    q = f"Show revenue for {year}." if english else f"Покажи выручку за {year}."
    answer = "Forecast." if english else "Прогноз."
    table = {"rows": [{"sheet": parser.first, "label": parser.title}], "periods": [year]}
    model = Gateway(
        [
            ask(wire, "phase", "?"),
            action(wire, "read_table", table, "read"),
            finish(wire, []),
            report_gap(wire, answer),
        ]
    )
    app = application(parser, model, saver, wire)
    question(await send(app, q, "phase"))
    result = await send(app, answer, "forecast")
    if year == "2041":
        assert_incomplete(result)
        assert not result["citations"]
    else:
        assert result["satisfactory"] and result["citations"][0]["phase"] == "forecast"


@pytest.mark.parametrize("wrong", ["duplicate", "negation", "extra_date", "changed_task"])
async def test_a_choice_does_not_authorize_extra_changes_or_the_first_duplicate(
    wire, english, wrong
):
    parser, saver = Locations(english), MemorySaver()
    if wrong == "duplicate":
        parser.rows.append({**parser.rows[1], "row_key": "duplicate"})
    result = await pause(parser, saver, wire, english=english)
    answer = parser.second
    row = {"sheet": answer, "label": parser.title}
    args = {"rows": [row], "periods": ["2043"]}
    if wrong == "negation":
        answer = "Not the second one." if english else "Не второй."
    if wrong == "extra_date":
        answer += " for 2042" if english else " за 2042"
    if wrong == "changed_task":
        args["task"] = [{"quote": result["question"], **row, "periods": ["2042"]}]
    model = Gateway(
        [action(wire, "read_table", args, "read"), finish(wire, []), report_gap(wire, answer)]
    )
    output = await send(application(parser, model, saver, wire), answer, "choice")
    assert_incomplete(output)
    assert not output["citations"] and not parser.lookups


@pytest.mark.parametrize("slot", ["sheet", "period", "phase"])
async def test_a_new_independently_named_measure_can_start_a_different_request(wire, english, slot):
    parser, saver = Locations(english, distinct=True), MemorySaver()
    q = "Show revenue." if english else "Покажи выручку."
    prompt = ask(wire, slot, "?")
    first = application(parser, Gateway([prompt]), saver, wire)
    question(await send(first, q, "prompt"))
    answer = "Show EBITDA for 2043." if english else "Покажи EBITDA за 2043."
    args = {"rows": [{"sheet": parser.second, "label": "EBITDA"}], "periods": ["2043"]}
    model = Gateway([action(wire, "read_table", args, "read"), finish(wire, [])])
    result = await send(application(parser, model, saver, wire), answer, "independent")
    assert result["satisfactory"] and result["citations"][0]["cell"] == "K18"
    assert not state(saver)["task"].get("parent")
    assert json.loads(model.history[0][1]["content"])["pending_subjects"] == []


async def test_ordinal_row_reply_binds_the_exact_label_not_the_catalog_rank(wire, english):
    parser, saver = Locations(english), MemorySaver()
    labels = (
        ["EBITDA excluding grants", "EBITDA including grants"]
        if english
        else ["EBITDA без субсидий", "EBITDA с субсидиями"]
    )
    for item in [*parser.rows, *parser.obs]:
        item["label"] = labels[item["row_key"] == "west"]
        item.get("source", item)["sheet"] = parser.first
    q = "Show EBITDA for 2043." if english else "Покажи EBITDA за 2043 год."
    find = action(wire, "find_rows", {"query": "EBITDA"}, "find")
    model = Gateway([find, ask(wire, "row", "?")])
    first = application(parser, model, saver, wire)
    question(await send(first, q, "subject"))
    assert state(saver)["task"]["open"]["options"] == labels
    parser.rows.reverse()
    answer = "Second row." if english else "Вторую строку."
    args = {"rows": [{"sheet": parser.first, "label": labels[1]}], "periods": ["2043"]}
    model = Gateway([action(wire, "read_table", args, "read"), finish(wire, [])])
    result = await send(application(parser, model, saver, wire), answer, "choice")
    assert result["satisfactory"], (result, previous(model.history[-1]))
    assert result["citations"][0]["label"] == labels[1]
    assert result["citations"][0]["cell"] == "K18"


async def test_retry_only_counts_options_offered_again(wire, english):
    parser, saver = Locations(english), MemorySaver()
    result = await pause(parser, saver, wire, english=english)
    parser.rows.reverse()
    prompt = "Neither one yet." if english else "Пока не знаю."
    payload = {"prompt_id": result["task"]["open"]["id"], "choice": ""}
    model = Gateway([action(wire, "resolve_reply", payload, "resolve")])
    reply = await send(application(parser, model, saver, wire), prompt, "retry")
    assert len(model.history) == 1 and not parser.lookups
    assert question(reply) == result["task"]["open"]["question"]
    reopened = state(saver)["task"]["open"]
    assert reopened["id"] != result["task"]["open"]["id"]
    assert reopened["options"] == [parser.first, parser.second]
    table = {"rows": [{"sheet": parser.second, "label": parser.title}], "periods": ["2043"]}
    model = Gateway([action(wire, "read_table", table, "read"), finish(wire, [])])
    order = "The second one." if english else "Второй"
    answer = await send(application(parser, model, saver, wire), order, "choice")
    assert answer["satisfactory"] and answer["citations"][0]["sheet"] == parser.second


@pytest.mark.parametrize(
    "slot,ru,en,expected",
    [
        ("report", "МСФО.", "IFRS.", True),
        ("report", "Не МСФО, а РСБУ.", "Not IFRS.", False),
        ("report", "Второй.", "Second.", False),
        ("scenario", "Базовый сценарий.", "Base scenario.", True),
        ("scenario", "Пессимистичный.", "Downside.", False),
        ("phase", "Факт либо прогноз.", "Actual or forecast.", False),
        ("phase", "Прогноз. Не используй 2043 год.", "Forecast. Never use 2043.", False),
        ("perimeter", "По группе.", "For the group.", True),
        ("perimeter", "По филиалу.", "For the branch.", False),
        ("basis", "Не YTD.", "Not YTD.", False),
    ],
)
async def test_answer_must_resolve_the_requested_dimension(wire, english, slot, ru, en, expected):
    parser, saver = Locations(english, distinct=True), MemorySaver()
    for x in parser.obs:
        x.update(report="IFRS" if english else "МСФО", scenario="base", perimeter="group")
    q = "Show revenue for 2043." if english else "Покажи выручку за 2043."
    reply = en if english else ru
    args = {"rows": [{"sheet": parser.first, "label": parser.title}], "periods": ["2043"]}
    model = Gateway(
        [
            ask(wire, slot, "?"),
            action(wire, "read_table", args, "read"),
            finish(wire, []),
            report_gap(wire, reply),
        ]
    )
    app = application(parser, model, saver, wire)
    question(await send(app, q, "dimension"))
    result = await send(app, reply, "choose")
    assert result["satisfactory"] == expected, result
    if expected:
        assert result["citations"][0]["cell"] == "D18"
    else:
        assert not result["citations"]


@pytest.mark.parametrize("slot", ["phase", "period"])
async def test_earlier_answer_is_not_the_subject_of_a_new_clarification(wire, english, slot):
    parser, saver = Locations(english, distinct=True), MemorySaver()

    def read(sheet, label, year):
        args = dict(rows=[dict(sheet=sheet, label=label)], periods=[year])
        return action(wire, "read_table", args, "read")

    prior = "Show EBITDA for 2041." if english else "Покажи EBITDA за 2041."
    model = Gateway([read(parser.second, "EBITDA", "2041"), finish(wire, [])])
    result = await send(application(parser, model, saver, wire), prior, "before")
    assert result["satisfactory"]
    q = "Show revenue." if english else "Покажи выручку."
    answer = "2043"
    if slot == "phase":
        q = "Show revenue for 2043." if english else "Покажи выручку за 2043."
        answer = "Forecast." if english else "Прогноз."
    gateway = Gateway(
        [ask(wire, slot, "?"), read(parser.first, parser.title, "2043"), finish(wire, [])]
    )
    app = application(parser, gateway, saver, wire)
    question(await send(app, q, "fresh"))
    result = await send(app, answer, "after")
    assert result["satisfactory"] and result["citations"][0]["cell"] == "D18"


@pytest.mark.parametrize("naming", ["ordinal", "sheet", "new", "reverse"])
async def test_a_second_request_in_a_choice_cannot_cancel_the_open_one(wire, english, naming):
    parser, saver = Locations(english), MemorySaver()
    extra = {**parser.rows[1], "label": "EBITDA", "row_key": "earnings", "axis_ids": ["eb"]}
    parser.rows.insert(0, extra)
    parser.obs.extend(
        [
            dict(
                o,
                label="EBITDA",
                value="87",
                row_key="earnings",
                source=dict(o["source"], cell=o["source"]["cell"][0] + "90"),
                timeline=dict(o["timeline"], axis_id="eb"),
            )
            for o in parser.obs
            if o["row_key"] == "west"
        ]
    )
    await pause(parser, saver, wire, english=english)
    prefix = {
        "reverse": ("Покажи ещё", "Show"),
        "ordinal": ("Второй. Ещё покажи", "Second. Also show"),
        "sheet": (f"{parser.second}. Покажи ещё", f"{parser.second}. Also show"),
        "new": ("Начни новый запрос. Покажи", "Start a new request. Show"),
    }[naming][english]
    text = prefix + (" EBITDA for 2043." if english else " EBITDA за 2043.")
    if naming == "reverse":
        text += " Use the second option." if english else " Выбираю второй лист."
    table = dict(rows=[dict(sheet=parser.second, label="EBITDA")], periods=["2043"])
    model = Gateway([action(wire, "read_table", table, "read"), finish(wire, [])])
    result = await send(application(parser, model, saver, wire), text, "choice")
    if naming == "new":
        assert result["satisfactory"] and result["citations"][0]["cell"] == "K90"
    else:
        question(result)
        assert state(saver)["task"]["open"]["options"] == [parser.first, parser.second]
        assert len(model.history) == 1 and not parser.lookups
        assert json.loads(model.history[0][1]["content"])["open_prompt"]["slot"] == "sheet"


async def test_unknown_new_measure_has_no_permission_to_read_an_old_choice(wire, english):
    parser, saver = Locations(english), MemorySaver()
    await pause(parser, saver, wire, english=english)
    text = "What is total debt?" if english else "Каков общий долг?"
    args = dict(rows=[dict(sheet=parser.second, label=parser.title)], periods=["2043"])
    model = Gateway([action(wire, "read_table", args, "read"), report_gap(wire, text)])
    result = await send(application(parser, model, saver, wire), text, "absent")
    assert not result["satisfactory"] and not result["citations"]
    assert not parser.lookups
    assert json.loads(model.history[0][1]["content"])["pending_subjects"] == []
    assert previous(model.history[1])["status"] == "missing"
