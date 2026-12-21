"""Selection changes over the public route, even when the meaning judge always approves."""

import pytest
from langgraph.checkpoint.memory import MemorySaver

from tests.test_v2_scope_dialogue import (
    HIGH,
    LABEL,
    LOW,
    OPEN,
    UNDO,
    YEARS,
    Annual,
    Gateway,
    action,
    application,
    finish,
    focus,
    previous,
    read,
    reduce,
    send,
)

AFTER = [YEARS[0], *YEARS[3:]]


def reread(wire, periods, label=LABEL, op="max"):
    def compute(messages):
        refs = previous(messages)["data"]["rows"][0].get("refs")
        if not refs:
            return finish(wire, [])(messages)
        args = {"scope": refs["scope_ref"], "expr": {op: refs["series_ref"]}}
        return action(wire, "compute", args, "calc")

    args = {"rows": [{"sheet": "Баланс", "label": label}], "periods": periods}
    return [action(wire, "read_table", args, "again"), compute]


@pytest.mark.parametrize("wire", ["native", "json"])
@pytest.mark.parametrize("periods", [YEARS, AFTER[:2], AFTER])
@pytest.mark.parametrize("failed", [True, False])
async def test_same_points_after_new_handle_or_failed_selector(wire, periods, failed):
    parser, saver, results = Annual(last=140, reverse=True), MemorySaver(), []
    done = finish(wire, results)
    # The maximum on all years happens to agree. An omitted year changes it.
    model = Gateway(
        [*read(wire), done, *([] if failed else [reduce(wire, "min", exclude=True)]), done]
    )
    app = application(parser, model, saver, wire)
    assert (await send(app, OPEN, "open"))["satisfactory"]
    low = await send(app, LOW, "filter")
    assert low["satisfactory"] != failed

    model = Gateway([*reread(wire, periods), done])
    app = application(parser, model, saver, wire, "refs")
    replay = await send(app, LOW, "filter")
    assert replay["citations"] == low["citations"] and not model.history
    answer = await send(app, HIGH, "new")
    if periods != AFTER:
        assert not answer["satisfactory"] and not answer["citations"]
        return
    assert answer["satisfactory"], (answer, results[-1])
    assert {c["cell"] for c in answer["citations"]} == {parser.cells[p] for p in AFTER}
    assert results[-1]["data"]["value"] == "140000000"
    # An equivalent fresh read cannot erase how the selection can be reversed.
    model.replies.extend([reduce(wire, "min", parent=True), done])
    restored = await send(app, UNDO, "undo")
    assert restored["satisfactory"] and len(restored["citations"]) == 5


@pytest.mark.parametrize("wire", ["native", "json"])
@pytest.mark.parametrize(
    "change,follow,op,expected",
    [
        ("Оставь прогноз. Где минимум?", "А максимум?", "max", YEARS[1:]),
        (LOW, "А какие годы разделили минимум? Покажи их оба.", "min", AFTER),
        ("Exclude the first two forecast years. Minimum?", "And the maximum?", "max", AFTER),
    ],
)
async def test_invalid_turn_keeps_selection_request_until_recovered(
    wire, change, follow, op, expected
):
    results, parser = [], Annual(last=90)
    done = finish(wire, results)
    model = Gateway([*read(wire), done])
    app = application(parser, model, MemorySaver(), wire)
    assert (await send(app, OPEN, "open"))["satisfactory"]
    model.replies.extend([action(wire, "compute", {}, f"invalid{i}") for i in range(3)])
    assert not (await send(app, change, "failed"))["satisfactory"]
    model.replies.extend([reduce(wire, op), done])
    refused = await send(app, follow, "wrong")
    assert not refused["satisfactory"] and not refused["citations"]
    assert change in refused["choices"][0]["message"]["content"]

    def recover(messages):
        pending = focus(messages)["pending_selection"]
        assert pending["question"] == change and pending["selected"] == expected
        args = {"scope": pending["scope_ref"], "expr": {op: pending["series_ref"]}}
        return action(wire, "compute", args, "recover")

    model.replies.extend([recover, done])
    good = await send(app, follow, "correct")
    assert good["satisfactory"], (good, results[-1])
    assert {c["cell"] for c in good["citations"]} == {parser.cells[p] for p in expected}


@pytest.mark.parametrize("wire", ["native", "json"])
async def test_unfinished_selection_before_any_confirmation(wire):
    done = finish(wire, [])
    model = Gateway([done, done, *reread(wire, YEARS), done])
    app = application(Annual(), model, MemorySaver(), wire)
    assert not (await send(app, OPEN, "open"))["satisfactory"]
    assert not (await send(app, LOW, "failed"))["satisfactory"]
    refused = await send(app, HIGH, "wrong")
    assert not refused["satisfactory"] and not refused["citations"]
    assert LOW in refused["choices"][0]["message"]["content"]
    model.replies.extend([*reread(wire, YEARS), done])
    new = await send(app, f"Где максимум {LABEL} за 2023–2027 годы?", "independent")
    assert new["satisfactory"] and len(new["citations"]) == 5


@pytest.mark.parametrize("wire", ["native", "json"])
async def test_cancel_failed_filter(wire):
    done = finish(wire, [])
    model = Gateway([*read(wire), done, done, reduce(wire, "min"), done])
    app = application(Annual(), model, MemorySaver(), wire)
    assert (await send(app, OPEN, "open"))["satisfactory"]
    assert not (await send(app, LOW, "failed"))["satisfactory"]
    restored = await send(app, UNDO, "cancel")
    assert restored["satisfactory"] and len(restored["citations"]) == 5


class TwoMeasures(Annual):
    def __init__(self, **changes):
        super().__init__(reverse=True)
        self.rows.append({**self.rows[0], "label": "Выручка", "row_key": "r"})
        self.revenue = [
            {
                **o,
                "row_key": "r",
                "label": "Выручка",
                "source": {**o["source"], "cell": o["source"]["cell"].replace("27", "15")},
                "value": str(500 + i),
                **changes,
            }
            for i, o in enumerate(self.obs)
        ]

    async def get_observations(self, job, **kwargs):
        if kwargs["row_key"] == "r":
            return {"observations": self.revenue, "truncated": False}
        return await super().get_observations(job, **kwargs)


@pytest.mark.parametrize("wire", ["native", "json"])
@pytest.mark.parametrize(
    "q,periods,changes,accepted",
    [
        ("А минимум выручки за эти же оставшиеся годы?", AFTER, {}, True),
        ("Minimum revenue for the same years?", AFTER, {}, True),
        ("Minimum revenue for the same years?", YEARS, {}, False),
        ("А минимум выручки за те же годы?", AFTER, {"scenario": "stress"}, False),
        ("Minimum revenue for the same years?", AFTER, {"report": "Subsidiary"}, False),
        ("А минимум выручки за те же годы?", AFTER, {"perimeter": "Group"}, False),
        ("А минимум выручки?", YEARS, {}, True),
        ("А минимум выручки?", AFTER, {}, False),
        ("А минимум?", AFTER, {}, False),
    ],
)
async def test_subject_change_after_unfinished_edit(wire, q, periods, changes, accepted):
    parser, results = TwoMeasures(**changes), []
    done = finish(wire, results)
    model = Gateway([*read(wire), done, done, *reread(wire, periods, "Выручка", "min"), done])
    app = application(parser, model, MemorySaver(), wire)
    assert (await send(app, OPEN, "open"))["satisfactory"]
    assert not (await send(app, LOW, "failed"))["satisfactory"]
    result = await send(app, q, "switch")
    assert result["satisfactory"] == accepted, (result, results[-1])
    if accepted:
        assert {c["period_id"] for c in result["citations"]} == set(periods)
        assert {c["label"] for c in result["citations"]} == {"Выручка"}
    else:
        assert not result["citations"]


@pytest.mark.parametrize("wire", ["native", "json"])
async def test_failure_on_another_subject_does_not_filter_previous_row(wire):
    done = finish(wire, [])
    model = Gateway([*read(wire), done, done, *reread(wire, AFTER), done])
    app = application(TwoMeasures(), model, MemorySaver(), wire)
    assert (await send(app, OPEN, "open"))["satisfactory"]
    failed = "Теперь минимум выручки без первых двух прогнозных лет"
    assert not (await send(app, failed, "switch"))["satisfactory"]
    wrong = await send(app, HIGH, "dependent")
    assert not wrong["satisfactory"] and not wrong["citations"]
    assert failed in wrong["choices"][0]["message"]["content"]


@pytest.mark.parametrize("wire", ["native", "json"])
@pytest.mark.parametrize("change", ["book", "publication"])
async def test_new_book_or_publication_does_not_inherit_pending_selection(wire, change):
    parser = Annual()
    done = finish(wire, [])

    def switch(messages):
        book = previous(messages)["data"][int(change == "book")]
        return action(wire, "open_book", {"book_ref": book["book_ref"]}, "open")

    model = Gateway([*read(wire), done, done, action(wire, "list_books", {}, "list"), switch, done])
    app = application(parser, model, MemorySaver(), wire)
    assert (await send(app, OPEN, "open"))["satisfactory"]
    assert not (await send(app, LOW, "failed"))["satisfactory"]
    if change == "publication":
        parser.etag = "B"
    assert (await send(app, "Switch book", "switch"))["satisfactory"]
    model.replies.extend([*reread(wire, AFTER), done])
    new = await send(app, HIGH, "dependent", job="b2" if change == "book" else "b1")
    assert not new["satisfactory"] and not new["citations"]
    assert not focus(model.history[-1]).get("pending_selection")


@pytest.mark.parametrize("wire", ["native", "json"])
@pytest.mark.parametrize(
    "q", ["А максимум EBITDA без субсидий на оставшихся годах?", "А максимум EBITDA без субсидий?"]
)
async def test_restating_subject_does_not_undo_selection(wire, q):
    done = finish(wire, [])
    model = Gateway(
        [*read(wire), done, reduce(wire, "min", exclude=True), done, *reread(wire, YEARS), done]
    )
    app = application(Annual(), model, MemorySaver(), wire)
    assert (await send(app, OPEN, "open"))["satisfactory"]
    assert (await send(app, LOW, "filtered"))["satisfactory"]
    wrong = await send(app, q, "dependent")
    assert not wrong["satisfactory"] and not wrong["citations"]


@pytest.mark.parametrize("wire", ["native", "json"])
@pytest.mark.parametrize("detail", [False, True])
async def test_navigation_and_point_detail_do_not_clear_an_unfinished_change(wire, detail):
    done = finish(wire, [])
    model = Gateway([*read(wire), done, done])
    app = application(Annual(), model, MemorySaver(), wire)
    assert (await send(app, OPEN, "open"))["satisfactory"]
    assert not (await send(app, LOW, "failed"))["satisfactory"]
    if detail:
        model.replies.extend([reread(wire, YEARS[:1])[0], done])
        question = "А сколько за 2023?"
    else:
        model.replies.extend([action(wire, "book_overview", {}, "overview"), done])
        question = "Расскажи о книге."
    assert (await send(app, question, "other"))["satisfactory"]
    model.replies.extend([reduce(wire, "max"), done])
    wrong = await send(app, HIGH, "wrong")
    assert not wrong["satisfactory"] and not wrong["citations"]
    assert focus(model.history[-1])["pending_selection"]["question"] == LOW
    model.replies.extend([*reread(wire, AFTER), done])
    assert (await send(app, HIGH, "right"))["satisfactory"]


@pytest.mark.parametrize("wire", ["native", "json"])
async def test_named_subject_is_not_an_arbitrary_new_window_before_first_success(wire):
    done = finish(wire, [])
    model = Gateway([done, done, *reread(wire, YEARS[:2]), done])
    app = application(TwoMeasures(), model, MemorySaver(), wire)
    await send(app, OPEN, "open")
    await send(app, LOW, "failed")
    wrong = await send(app, f"А максимум {LABEL}?", "wrong")
    assert not wrong["satisfactory"] and not wrong["citations"]
    model.replies.extend([*reread(wire, YEARS, "Выручка"), done])
    assert (await send(app, "Maximum revenue?", "new"))["satisfactory"]


@pytest.mark.parametrize("wire", ["native", "json"])
async def test_no_filter_in_independent_comparison_and_no_silent_phase_default(wire):
    parser, results = Annual(), []
    for obs in parser.obs:
        obs["scenario"] = "base"
    done = finish(wire, results)
    model = Gateway([*read(wire), done, done, reduce(wire, "min", exclude=True), done])
    app = application(parser, model, MemorySaver(), wire)
    assert (await send(app, OPEN, "open"))["satisfactory"]
    comparison = "На сколько изменилась выручка с 2023 года по 2027 год в деньгах?"
    answer = await send(app, comparison, "comparison")
    assert "отбор" not in answer["choices"][0]["message"]["content"]
    failed = await send(app, LOW, "failed")
    assert "фаза" in failed["choices"][0]["message"]["content"]
    model.replies.extend([reduce(wire, "max"), done])
    refused = await send(app, "А максимум EBITDA без субсидий?", "wrong")
    assert not refused["satisfactory"] and not refused["citations"]


@pytest.mark.parametrize("wire", ["native", "json"])
async def test_named_window_can_replace_old_exclusions_and_full_horizon_can_be_reread(wire):
    done = finish(wire, [])
    model = Gateway([*read(wire), done, reduce(wire, "min", exclude=True), done])
    app = application(TwoMeasures(), model, MemorySaver(), wire)
    await send(app, OPEN, "open")
    assert (await send(app, LOW, "select"))["satisfactory"]
    model.replies.extend([*reread(wire, YEARS[1:3]), done])
    question = "And the maximum for 2024–2025?"
    replaced = await send(app, question, "replace")
    assert replaced["satisfactory"]
    assert {c["period_id"] for c in replaced["citations"]} == set(YEARS[1:3])
    model.replies.extend([*reread(wire, YEARS[1:3], "Выручка", "min"), done])
    assert (await send(app, "А минимум выручки за те же годы?", "switch"))["satisfactory"]
    model.replies.extend([*reread(wire, YEARS, "Выручка"), done])
    full = await send(app, "Верни все годы. Где максимум выручки?", "full")
    assert full["satisfactory"] and len(full["citations"]) == 5


@pytest.mark.parametrize("wire", ["native", "json"])
@pytest.mark.parametrize("window", [AFTER, AFTER[:2], YEARS])
async def test_extra_page_before_reduction(wire, window):
    done = finish(wire, [])
    model = Gateway([*read(wire), done, reduce(wire, "min", exclude=True), done])
    app = application(Annual(), model, MemorySaver(), wire)
    await send(app, OPEN, "open")
    await send(app, LOW, "select")
    args = {"rows": [{"sheet": "Баланс", "label": LABEL}], "periods": YEARS[::-1]}
    model.replies.extend([action(wire, "read_table", args, "wide"), *reread(wire, window), done])
    result = await send(app, HIGH, "again")
    assert result["satisfactory"] == (window == AFTER), result
    if window == AFTER:
        assert {c["period_id"] for c in result["citations"]} == set(AFTER)
    else:
        assert not result["citations"]


@pytest.mark.parametrize("wire", ["native", "json"])
@pytest.mark.parametrize("question", ["А годом раньше?", "And a year earlier?"])
async def test_year_shift_changes_the_single_point(wire, question):
    done = finish(wire, [])
    model = Gateway([reread(wire, YEARS[2:3], "Выручка")[0], done])
    app = application(TwoMeasures(), model, MemorySaver(), wire)
    assert (await send(app, "Какая выручка в 2025?", "start"))["satisfactory"]
    model.replies.extend([reread(wire, YEARS[2:3], "Выручка")[0], done, done, done])
    wrong = await send(app, question, "wrong")
    assert not wrong["satisfactory"] and not wrong["citations"]
    model.replies[:] = [reread(wire, YEARS[1:2], "Выручка")[0], done]
    prior = await send(app, question, "prior")
    assert prior["satisfactory"] and prior["citations"][0]["period_id"] == "2024"


@pytest.mark.parametrize("wire", ["native", "json"])
@pytest.mark.parametrize("opening", [True, False])
@pytest.mark.parametrize(
    "q", ["Теперь то же, но с субсидиями.", "Now the same years, but with subsidies."]
)
async def test_changed_qualifier_keeps_the_requested_window(wire, opening, q):
    other = "EBITDA с субсидиями"
    parser = TwoMeasures(label=other)
    parser.rows[1]["label"] = other
    done = finish(wire, [])
    model = Gateway([*([reread(wire, YEARS)[0]] if opening else []), done])
    app = application(parser, model, MemorySaver(), wire)
    assert (await send(app, OPEN, "open"))["satisfactory"] == opening
    model.replies.extend([reread(wire, YEARS)[0], done, done, done])
    wrong = await send(app, q, "wrong")
    assert not wrong["satisfactory"] and not wrong["citations"]
    model.replies[:] = [reread(wire, YEARS, other)[0], done]
    right = await send(app, q, "right")
    assert right["satisfactory"] and {c["label"] for c in right["citations"]} == {other}


class Regional(TwoMeasures):
    def __init__(self, grain):
        super().__init__()
        self.grain = grain
        for row, sheet, axis, cells in zip(
            self.rows, ("Север", "Юг"), ("n", "s"), (self.obs, self.revenue), strict=True
        ):
            row.update(sheet=sheet, axis_ids=[axis], label="Выручка")
            for obs in cells:
                obs["source"]["sheet"] = sheet
                obs.update(timeline={"axis_id": axis}, label=row["label"])

    async def get_summary(self, job):
        return {"sheets": ["Север", "Юг"]}, self.etag

    async def get_axes(self, job):
        result, version = await super().get_axes(job)
        periods = result["axes"][0]["periods"]
        result["axes"] = [
            {
                "id": row["axis_ids"][0],
                "sheet": row["sheet"],
                "grain": self.grain,
                "periods": periods,
            }
            for row in self.rows
        ]
        return result, version


@pytest.mark.parametrize(
    "q,proposed,accepted",
    [
        ("Теперь то же, но с НДС.", "Цена с НДС", True),
        ("Теперь то же, но с НДС.", "Цена без НДС", False),
        ("Теперь то же, но с НДС.", "Цена с акцизом", False),
        ("Теперь то же, но с НДС и акцизом.", "Цена с НДС", False),
        ("Теперь то же, но с НДС.", "Цена с НДС и акцизом", False),
    ],
)
async def test_only_the_requested_component_can_change(q, proposed, accepted):
    wire = "native"
    parser = TwoMeasures(label=proposed)
    original = "Цена без НДС"
    parser.rows[0]["label"] = original
    parser.rows[1]["label"] = proposed
    for obs in parser.obs:
        obs["label"] = original
    if proposed == original:
        parser.rows.pop()
    done = finish(wire, [])
    model = Gateway(
        [reread(wire, YEARS, original)[0], done, reread(wire, YEARS, proposed)[0], done, done, done]
    )
    app = application(parser, model, MemorySaver(), wire)
    assert (await send(app, "Цена без НДС за 2023–2027 годы.", "open"))["satisfactory"]
    result = await send(app, q, "change")
    assert result["satisfactory"] == accepted
    if accepted:
        assert {c["label"] for c in result["citations"]} == {proposed}
    else:
        assert not result["citations"]


@pytest.mark.parametrize("wire", ["native", "json"])
@pytest.mark.parametrize("q", ["А на листе «Юг»?", "Теперь на листе «Юг» за тот же период."])
@pytest.mark.parametrize(
    "grain,years", [("year", YEARS[2:3]), ("year", YEARS), ("unknown", YEARS[2:3])]
)
async def test_cross_sheet_single_period_requires_a_comparable_axis(wire, q, grain, years):
    def table(sheet, keys):
        args = {"rows": [{"sheet": sheet, "label": "Выручка"}], "periods": keys}
        return action(wire, "read_table", args, "tab")

    done = finish(wire, [])
    model = Gateway([table("Север", YEARS[2:3]), done, table("Юг", years), done, done, done])
    app = application(Regional(grain), model, MemorySaver(), wire)
    assert (await send(app, "Выручка за 2025 на листе «Север»?", "open"))["satisfactory"]
    answer = await send(app, q, "switch")
    assert answer["satisfactory"] == (grain == "year" and years == YEARS[2:3])
    if answer["satisfactory"]:
        assert [(c["sheet"], c["period_id"]) for c in answer["citations"]] == [("Юг", "2025")]
