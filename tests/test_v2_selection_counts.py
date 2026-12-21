"""An approving planner cannot vouch for a missing count or an old shortened quote."""

import pytest

from finance_context_agent.v2.continuation import check_continuation
from finance_context_agent.v2.tools import scope_select
from finance_context_agent.v2.tools.data_contract import Gap
from finance_context_agent.v2.tools.scope_calendar import check_saved_selection
from finance_context_agent.v2.tools.scope_select import (
    check_selection_coverage,
    expected_steps,
    parameters,
    select,
)
from tests.test_v2_scope_dialogue import (
    OPEN,
    YEARS,
    Annual,
    Gateway,
    MemorySaver,
    action,
    application,
    finish,
    focus,
    read,
    reduce,
    send,
)
from tests.test_v2_scope_request import evaluate
from tests.test_v2_scoped_compute import run, snapshot


@pytest.mark.parametrize(
    "q,expected",
    [
        ("Два первых прогнозных года оставь", YEARS[1:3]),
        ("Покажи только 2 последних года прогноза", YEARS[-2:]),
        ("Без учёта трёх первых прогнозных лет", YEARS[::4]),
        ("Take the two last forecast years", YEARS[-2:]),
        ("Exclude the two first forecast years", [YEARS[0], *YEARS[3:]]),
        ("Оставь первые два периода", YEARS[:2]),
        ("Только за последние 2 г.", YEARS[-2:]),
        ("Оставь два первых года прогноза, кроме 2024", YEARS[2:3]),
        ("Без двух первых прогнозных лет внутри окна 2025–2027", YEARS[-1:]),
        ("Оставь два последних года всей модели", YEARS[-2:]),
    ],
)
def test_original_request_drives_selection_even_without_hints(q, expected, monkeypatch):
    st, root, *_ = snapshot(reverse=True)
    steps = expected_steps(q)
    monkeypatch.setattr(scope_select, "parameters", lambda _: {})
    with pytest.raises(Gap):
        run(st, root, q, [])
    assert run(st, root, q, steps)["data"]["coverage"]["used"] == expected


@pytest.mark.parametrize(
    "q",
    [
        "Оставь первые несколько лет",
        "Только два или три первых прогнозных года оставь",
        "Оставь первые 2,5 года",
        "Оставь два первых три года",
        "Оставь первые два года или три",
        "Оставь первые два года (или три)",
        "Оставь первые 2 года, либо 3. Минимум?",
        "Оставь первые два года прогноза или факта. Минимум?",
        "Оставь первые два года по факту. Минимум?",
        "Только два первых. Минимум?",
        "Keep the first two",
        "Оставь первые два прогнозных года, а также последний",
        "Оставь вторую половину прогнозных лет",
        "Два первых года не исключай",
        "Не исключай два первых года",
        "Do not remove the two first forecast years",
        "Keep the first 2 or 3 years",
        "Keep the first forecast 2 years",
        "Keep the last years",
        "Keep the first thirteen months",
        "Оставь последние 33 года",
    ],
)
def test_unknown_or_contradictory_counts_never_fall_back_to_whole_series(q):
    st, root, *_ = snapshot()
    assert not parameters(q)
    with pytest.raises(Gap):
        run(st, root, q)
    assert not st.get("results") and len(st["scopes"]) == 1


def test_subject_and_part_boundaries():
    q = "На листе «Первые три года» два последних года оставь."
    [param] = parameters(q).values()
    assert param["value"] == 2 and param["quote"] == "два последних года"
    assert not expected_steps("Покажи показатель «Первые два года» за все годы")
    check_selection_coverage(q, ["На листе «Первые три года»", "два последних года оставь."])
    for split in [["Два", "первых года оставь"], ["Исключи", "два первых года"]]:
        with pytest.raises(Gap):
            check_selection_coverage(" ".join(split), split)


def test_cannot_separate_a_phase_filter_from_the_ordinal_it_governs():
    parts = ["Оставь только прогноз,", "покажи выручку за первые два года."]
    with pytest.raises(Gap):
        check_selection_coverage(" ".join(parts), parts)


def test_calendar_membership_uses_groups_and_phase_before_exclusions():
    points = {
        f"{year}Q{q}": {
            "phase": "forecast" if year > 2034 else "actual",
            "start_date": f"{year}-{q * 3 - 2:02}-01",
            "end_date": f"{year}-{end}",
        }
        for year in range(2034, 2038)
        for q, end in enumerate(("03-31", "06-30", "09-30", "12-31"), 1)
    }
    parent = {"selected": list(points), "excluded": {}}
    q = "Keep the two first forecast years"
    selected, _, _ = select(parent, dict(reversed(list(points.items()))), expected_steps(q), q)
    assert selected == list(points)[4:12]
    q = "Keep the two first periods"
    with pytest.raises(Gap):
        select(parent, points, expected_steps(q), q)
    # Calendar exclusions intersect the parent. Do not remove another year
    # to compensate for a group absent from the current selection.
    q = "Exclude the first two forecast years of the entire model"
    subset = {**parent, "selected": list(points)[8:]}
    assert select(subset, points, expected_steps(q), q)[0] == list(points)[12:]


def test_saved_edit_must_match_the_original_question_and_points():
    st, root, *_ = snapshot()
    q = "Оставь первый прогнозный год"
    saved = run(st, root, q, expected_steps(q))["data"]["refs"]
    ref = saved["scope_ref"]
    check_saved_selection(st, ref)
    result = st["results"][saved["result_ref"]]
    result["fragment"] = "Оставь два первых прогнозных года"
    with pytest.raises(Gap):
        check_saved_selection(st, ref)
    result["fragment"] = q
    st["scopes"][ref]["selected"] = YEARS[-1:]
    with pytest.raises(Gap):
        check_saved_selection(st, ref)


@pytest.mark.parametrize("window", [False, True])
def test_old_unfiltered_result_cannot_become_a_confirmed_window(window):
    st, root, *_ = snapshot()
    st["series"][root["series_ref"]]["coverage"]["label"] = "EBITDA без субсидий"
    if window:
        q = "Убери 2023. Где минимум?"
        root = run(st, root, q, expected_steps(q))["data"]["refs"]
    refs = run(st, root, "Минимум")["data"]["refs"]
    st["results"][refs["result_ref"]]["fragment"] = "Минимум за первые шесть лет?"
    memory = {"active_job": "book", "fcb_etag": "version", "data_v2": st, "scope_focus": [refs]}
    with pytest.raises(Gap):
        check_continuation(memory, refs["scope_ref"], "А максимум?")


@pytest.mark.parametrize("previous", [True, False])
def test_old_edit_with_one_valid_exclusion_can_have_lost_another_condition(previous):
    st, root, *_ = snapshot()
    q = "Исключи 2027. Минимум?"
    refs = run(st, root, q, expected_steps(q))["data"]["refs"]
    result = st["results"][refs["result_ref"]]
    if previous:
        st["results"]["same_scope"] = result = result.copy()
    result["fragment"] = "Оставь первые два периода, исключи 2027."
    with pytest.raises(Gap):
        check_saved_selection(st, refs["scope_ref"])


@pytest.mark.parametrize("wire", ["native", "json"])
@pytest.mark.parametrize(
    "q",
    [
        "Только два первых прогнозных года оставь. Минимум?",
        "Keep the two first forecast years. Minimum?",
    ],
)
async def test_equal_minimum_does_not_hide_a_different_maximum(wire, q):
    parser, saver, results = Annual(reverse=True), MemorySaver(), []
    for obs in parser.obs:
        if obs["period_id"] == YEARS[1]:
            obs["value"] = "37"
    done = finish(wire, results)

    def proposal(messages):
        refs = focus(messages)["scopes"][0]
        args = {
            "scope": refs["scope_ref"],
            "select": expected_steps(q),
            "expr": {"min": refs["series_ref"]},
        }
        return action(wire, "compute", args, "min")

    model = Gateway([*read(wire), done, proposal, done])
    app = application(parser, model, saver, wire)
    assert (await send(app, OPEN, "read"))["satisfactory"]
    low = await send(app, q, "min")
    assert low["satisfactory"] and results[-1]["data"]["value"] == "37000000"
    app = application(parser, Gateway([reduce(wire, "max"), done]), saver, wire)
    high = await send(app, "А максимум?", "max")
    assert high["satisfactory"] and results[-1]["data"]["value"] == "65000000"
    for answer in (low, high):
        assert {c["cell"] for c in answer["citations"]} == {parser.cells[y] for y in YEARS[1:3]}


@pytest.mark.parametrize("wire", ["native", "json"])
@pytest.mark.parametrize("q", ["Оставь первые шесть лет", "Keep the first two or three years"])
async def test_failed_selection_does_not_authorize_old_scope(wire, q):
    done = finish(wire, [])
    model = Gateway([*read(wire), done, reduce(wire, "min"), done, reduce(wire, "max"), done])
    app = application(Annual(), model, MemorySaver(), wire)
    assert (await send(app, OPEN, "read"))["satisfactory"]
    for i, question in enumerate([q, "А максимум?"]):
        answer = await send(app, question, f"failed{i}")
        assert not answer["satisfactory"] and not answer["citations"]
    model.replies.extend([reduce(wire, "max"), done])
    assert (await send(app, "Отмени отбор. Максимум?", "cancel"))["satisfactory"]


@pytest.mark.parametrize("wire", ["native", "json"])
async def test_incomplete_read_does_not_shift_the_first_two(wire):
    q = "Покажи выручку за два первых прогнозных года"
    for keys in [YEARS[1:2], YEARS[2:4], YEARS[1:3]]:
        answer, _, _ = await evaluate(wire, q, None, keys)
        assert answer["satisfactory"] == (keys == YEARS[1:3])
