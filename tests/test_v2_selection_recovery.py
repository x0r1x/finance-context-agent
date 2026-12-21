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
