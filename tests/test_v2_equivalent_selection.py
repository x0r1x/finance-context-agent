"""Switch between the confirmed selection and its calculation over the same observations."""

import pytest
from langgraph.checkpoint.memory import MemorySaver

from tests.test_v2_scope_dialogue import (
    Gateway,
    action,
    application,
    finish,
    focus,
    previous,
    reduce,
    send,
)
from tests.test_v2_scope_measure_window import EN, KEPT, RU, YEARS, Window, compute, narrow, read


async def keep_first(parser, wire):
    def keep(messages):
        current = focus(messages)
        [ref] = current["scopes"]
        [count] = current["parameters"]
        rule = {"first": count, "from": "selection", "by": "year", "where": {"phase": "forecast"}}
        args = {
            "scope": ref["scope_ref"],
            "select": [{"keep": rule}],
            "expr": {"min": ref["series_ref"]},
        }
        return action(wire, "compute", args, "keep")

    done = finish(wire, [])
    gateway = Gateway([*read(wire, parser, parser.profit, YEARS, RU[0]), done, keep, done])
    app = application(parser, gateway, MemorySaver(), wire)
    assert (await send(app, RU[0], "open"))["satisfactory"]
    low = await send(app, "Оставь два первых года прогноза. Где минимум?", "filter")
    assert low["satisfactory"] and {c["period_id"] for c in low["citations"]} == {"2032", "2033"}
    return app, gateway


@pytest.mark.parametrize("use_result", [True, False], ids=["calculation", "focus"])
@pytest.mark.parametrize(
    "case,wire", [("recover", "native"), ("window", "native"), ("window", "json")]
)
async def test_switch_operation_preserves_selection_and_parent(case, wire, use_result):
    questions = RU if wire == "native" else EN
    parser = Window(questions == EN)
    if case == "recover":
        app, gateway = await keep_first(parser, wire)
        question, selected = "А где максимум?", YEARS[2:4]
    else:
        app, gateway = await narrow(parser, wire, questions)
        question, selected = questions[2], KEPT

    def maximum(messages):
        [saved] = focus(messages)["scopes"]
        [proof] = saved["results"]
        assert saved["scope_ref"] != proof["scope_ref"]
        ref = proof if use_result else saved
        args = {"scope": ref["scope_ref"], "expr": {"max": saved["series_ref"]}}
        return action(wire, "compute", args, "max")

    results = []
    done = finish(wire, results)
    gateway.replies.extend([maximum, done])
    high = await send(app, question, "high")
    assert high["satisfactory"] and results[-1]["data"]["coverage"]["used"] == selected
    [before] = focus(gateway.history[-1])["scopes"]

    if case == "recover":
        gateway.replies.extend([reduce(wire, "min", parent=True), done])
        question = "Сними ограничение по годам. Какой минимум за весь ряд?"
        label, years, hit, value = parser.profit, YEARS, "2031", "6"
    else:
        gateway.replies.extend(
            [*read(wire, parser, parser.sales, KEPT), compute(wire, "min"), done]
        )
        question = questions[3]
        label, years, hit, value = parser.sales, KEPT, "2035", "210"
    low = await send(app, question, "low")
    assert low["satisfactory"], results[-1].get("missing")
    assert {c["period_id"] for c in low["citations"]} == set(years)
    assert {c["label"] for c in low["citations"]} == {label}
    [winner] = [c for c in low["citations"] if c["period_id"] == hit]
    assert winner["value"] == value and results[-1]["data"]["periods"] == [hit]
    assert f"{parser.sheet}!{winner['cell']}" in low["choices"][0]["message"]["content"]
    [after] = focus(gateway.history[-1])["scopes"]
    for key in ("scope_ref", "series_ref", "parent_ref", "selected"):
        assert after[key] == before[key]
    assert after["results"][0]["result_ref"] == results[0]["data"]["refs"]["result_ref"]
    if case == "window":
        gateway.replies.extend(
            [*read(wire, parser, parser.sales, YEARS), compute(wire, "min"), done]
        )
        full = await send(app, questions[4], "full")
        assert full["satisfactory"] and {c["period_id"] for c in full["citations"]} == set(YEARS)
        assert results[-1]["data"]["value"] == "195000"
        assert results[-1]["data"]["periods"] == ["2033"]


@pytest.mark.parametrize(
    "change,reason",
    [
        ("row", "смену показателя"),
        ("axis", "периоды сохранённого отбора"),
        ("publication", "Публикация книги изменилась"),
        ("years", "периоды сохранённого отбора"),
    ],
)
async def test_unrelated_source_cannot_supply_the_maximum(change, reason):
    parser, wire = Window(), "native"
    # Matching values and years on another row do not establish the same selection.
    profit = {o["period_id"]: o["value"] for o in parser.obs if o["label"] == parser.profit}
    for obs in parser.obs:
        obs["value"] = profit[obs["period_id"]]
    app, gateway = await narrow(parser, wire, RU)
    results = []
    if change == "publication":
        prior = previous(gateway.history[-1])["data"]["refs"]
        parser.etag = "new-publication"
        args = {"scope": prior["scope_ref"], "expr": {"max": prior["series_ref"]}}
        gateway.replies.append(action(wire, "compute", args, "stale"))
    else:
        if change == "axis":
            parser.rows[0]["axis_ids"] = ["alternative"]
            for obs in parser.obs:
                if obs["label"] == parser.profit:
                    obs["timeline"]["axis_id"] = "alternative"
        label = parser.sales if change == "row" else parser.profit
        years = YEARS[:2] + YEARS[3:5] if change == "years" else KEPT
        gateway.replies.extend([*read(wire, parser, label, years), compute(wire, "max")])
    gateway.replies.append(finish(wire, results))
    answer = await send(app, RU[2], "maximum")
    assert not answer["satisfactory"] and not answer["citations"]
    assert reason in results[-1]["missing"][0]
