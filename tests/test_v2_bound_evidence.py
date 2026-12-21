"""A permissive judge cannot change the calendar or turn evidence into another result."""

from copy import deepcopy

import pytest

from finance_context_agent.v2 import task, verify
from finance_context_agent.v2.admission import check_completion
from finance_context_agent.v2.protocol import render
from finance_context_agent.v2.runtime import Finish
from finance_context_agent.v2.tools.data import execute_data
from tests.test_v2_scope_dialogue import (
    Gateway,
    MemorySaver,
    action,
    application,
    finish,
    focus,
    send,
)
from tests.test_v2_scope_measure_window import EN, RU, YEARS, Window, read
from tests.test_v2_task_scope import context


@pytest.mark.parametrize("wire", ["native", "json"])
@pytest.mark.parametrize(
    "question,drop",
    [
        ("Исключи 2031 год. Какой минимум?", True),
        ("Исключи только 2031 год. Какой минимум?", True),
        ("Exclude only 2031. What is the minimum?", True),
        ("Максимум не нужен, найди минимум за все годы", False),
        ("Maximum is not needed, find the minimum across all years.", False),
    ],
)
async def test_saved_profit_series_reaches_the_answer(wire, question, drop):
    english = question.isascii()
    parser = Window(english)
    start = (EN if english else RU)[0]
    results = []
    done = finish(wire, results)

    def compute(messages):
        current = focus(messages)
        [saved] = current["scopes"]
        args = {"scope": saved["scope_ref"], "expr": {"min": saved["series_ref"]}}
        if drop:
            [period] = current["parameters"]
            args["select"] = [{"exclude": {"periods": period}}]
        return action(wire, "compute", args, "calc")

    gateway = Gateway([*read(wire, parser, parser.profit, YEARS, start), done, compute, done])
    app = application(parser, gateway, MemorySaver(), wire)
    assert (await send(app, start, "start"))["satisfactory"]
    answer = await send(app, question, "next")
    assert answer["satisfactory"], results[-1]
    value, year = ("7", "2032") if drop else ("6", "2031")
    cell = ("D47" if drop else "C47") if english else ("P17" if drop else "Q17")
    expected = set(YEARS) - ({"2031"} if drop else set())
    result = results[-1]["data"]
    assert result["periods"] == [year] and result["value"] == value + "000"
    assert {i["period_id"] for i in result["inputs"]} == expected
    assert {c["period_id"] for c in answer["citations"]} == expected
    text = answer["choices"][0]["message"]["content"]
    assert f"{year} ({parser.sheet}!{cell})" in text and f"{value} тыс. RUB" in text


async def _page(question, *, english=False, years=YEARS, label=None):
    parser = Window(english)
    if label:
        for row in [*parser.rows, *parser.obs]:
            if row["label"] == parser.profit:
                row["label"] = label
        parser.profit = label
    ctx = context(parser, question)
    ctx.turn_id = "turn"
    ctx.task = dict(turn=ctx.turn_id, job=ctx.job_id, question=question, reads=[])
    row = dict(sheet=parser.sheet, label=parser.profit)
    args = dict(rows=[row], periods=years, task=[dict(quote=question, **row)])
    result = await execute_data("read_table", args, ctx, scoped=True)
    assert result["facts"], result["missing"]
    ctx.task = task.after_read(ctx.task, result)
    ctx.state = result["state"]
    [page] = result["data"]["rows"]
    facts = {f["citations"][0]["period_id"]: {**f, "direct_read": True} for f in result["facts"]}
    return ctx, page, facts


async def _calculate(ctx, page, op, *, exclude=False):
    refs = page["refs"]
    inputs = refs["series_ref"]
    if op in ("sub", "pct_change"):
        inputs = [page["coverage"]["bound"][key] for key in ("2035", "2030")]
    args = dict(scope=refs["scope_ref"], expr={op: inputs})
    if exclude:
        [key] = ctx.task["requirements"][0]["params"]
        args["select"] = [{"exclude": {"periods": key}}]
    result = await execute_data("compute", args, ctx, scoped=True)
    assert result["facts"], result["missing"]
    return result["facts"][0]


def _present(ctx, facts, missing=False):
    parts = Finish(parts=[dict(quote=ctx.question, refs=list(facts), missing=missing)])
    checked = task.check_answer(ctx.task, parts, facts)
    verify.assert_explicit_period(parts, checked, task=ctx.task)
    check_completion(ctx.task, parts, checked)
    return render(parts, ctx.question, checked)


@pytest.mark.parametrize("english", [True, False])
async def test_all_extremum_matches_and_each_candidate_are_bound(english, monkeypatch):
    q = "Maximum for all years?" if english else "Где максимум за все годы?"
    ctx, page, _ = await _page(q, english=english)

    def unexpected(*args, **kwargs):
        pytest.fail("a bound part was reinterpreted")

    for name in (
        "operations",
        "requests_series",
        "requests_matches",
        "check_distinct_requests",
        "requested_year_count",
        "selection_source",
        "selection_subject",
        "split_restrictions",
        "calendar_obligation",
        "ordered_roles",
    ):
        monkeypatch.setattr(task, name, unexpected)
    for name in ("waived_keys", "date_constraints", "without_excluded_keys"):
        monkeypatch.setattr(verify, name, unexpected)
    proof = await _calculate(ctx, page, "max")
    assert len(proof["extrema_refs"]) == 2
    body = _present(ctx, {"calc": proof})
    assert body["satisfactory"]
    for year, cell in (
        ("2030", "B47" if english else "R17"),
        ("2034", "F47" if english else "N17"),
    ):
        assert f"{year} ({ctx.parser.sheet}!{cell})" in body["draft"]
    for change in (
        lambda f: f["extrema_refs"].pop(),
        lambda f: f["inputs"][1].update(role="base"),
        lambda f: f["citations"][1].update(scenario="stress"),
        lambda f: f["requirement"].update(revision="stale"),
        lambda f: f.update(operation="min"),
    ):
        altered = deepcopy(proof)
        change(altered)
        with pytest.raises(ValueError):
            _present(ctx, {"calc": altered})
    # Even a non-winning year with no effect on the number is mandatory.
    short = deepcopy(proof)
    short["inputs"].pop()
    short["citations"].pop()
    short["input_count"] -= 1
    with pytest.raises(ValueError, match="unverified_calculation_scope"):
        _present(ctx, {"calc": short})


@pytest.mark.parametrize(
    "question,op",
    [
        ("Вычти из операционной прибыли за 2035 операционную прибыль за 2030.", "sub"),
        ("Percentage change of operating profit from 2030 to 2035.", "pct_change"),
    ],
)
async def test_operand_roles_and_order_are_checked_again_on_display(question, op):
    ctx, page, _ = await _page(question, english=question.isascii())
    proof = await _calculate(ctx, page, op)
    assert _present(ctx, {"calc": proof})["satisfactory"]
    for change in ("roles", "periods", "all"):
        altered = deepcopy(proof)
        if change == "roles":
            altered["inputs"][0]["role"] = altered["inputs"][1]["role"]
        else:
            altered["requirement"]["periods"].reverse()
            if change == "all":
                altered["citations"].reverse()
                altered["inputs"].reverse()
        with pytest.raises(ValueError, match="unverified_operand_order"):
            _present(ctx, {"calc": altered})


async def test_required_missing_point_remains_visible_after_an_exclusion():
    q = "Исключи только 2031 год. Какой минимум?"
    ctx, page, _ = await _page(q, years=YEARS[1:])
    proof = await _calculate(ctx, page, "min", exclude=True)
    body = _present(ctx, {"calc": proof})
    assert not body["satisfactory"] and "v2:missing_period:2030" in body["gaps"]
    assert {c["period_id"] for c in body["citations"]} == set(YEARS[2:])
    assert "7 тыс. RUB" in body["draft"] and "2032 (Порт!P17)" in body["draft"]


async def test_direct_display_binds_the_cell_and_the_selected_subset():
    ctx, _, facts = await _page("Исключи только 2031 год. Покажи ряд за остальные годы.")
    kept = {k: f for k, f in facts.items() if k != "2031"}
    assert _present(ctx, kept)["satisfactory"]
    assert not _present(ctx, {k: f for k, f in kept.items() if k != "2032"})["satisfactory"]
    with pytest.raises(ValueError, match="unverified_display_scope"):
        _present(ctx, {"2032": {**kept["2032"], "display_periods": ["2032"]}})
    if "2031" in facts:
        with pytest.raises(ValueError):
            _present(ctx, facts)
    for change in (dict(cell="K18"), dict(perimeter="group"), dict(value="100")):
        altered = deepcopy(kept)
        altered["2032"]["citations"][0].update(change)
        with pytest.raises(ValueError, match="unverified_read_source"):
            _present(ctx, altered)


async def test_a_bound_ordinal_can_remove_the_first_endpoint_of_a_display():
    ctx, _, facts = await _page("Покажи ряд за 2030–2035. Убери первые два года.")
    kept = {k: f for k, f in facts.items() if k in YEARS[2:]}
    assert set(kept) == set(YEARS[2:])
    assert _present(ctx, kept)["satisfactory"]
    with pytest.raises(ValueError, match="explicit_year_not_supported"):
        _present(ctx, {**kept, "2032": {**kept["2032"], "selection_exclusions": []}})


async def test_a_proven_result_is_useful_only_with_an_explicit_gap_for_the_other_goal():
    ctx, page, _ = await _page("Где минимум и максимум за все годы?")
    low, high = [await _calculate(ctx, page, op) for op in ("min", "max")]
    assert _present(ctx, dict(low=low, high=high))["satisfactory"]
    with pytest.raises(ValueError, match="unverified_operation"):
        _present(ctx, dict(low=low))
    partial = _present(ctx, dict(low=low), missing=True)
    assert partial["citations"] and not partial["satisfactory"]
    assert "v2:part_unconfirmed" in partial["gaps"] and "6 тыс. RUB" in partial["draft"]


@pytest.mark.parametrize(
    "intro,goal,label",
    [
        (
            "Исследуй ряд операционных расходов.",
            "Мне нужны годы и суммы обоих экстремумов.",
            "Операционные расходы",
        ),
        ("Покажи ряд операционной прибыли.", "Найди минимум и максимум.", None),
        ("Show the operating profit series.", "Find both extrema.", None),
    ],
)
async def test_one_accepted_part_can_have_separate_display_and_result_fragments(intro, goal, label):
    ctx, page, points = await _page(f"{intro} {goal}", english=intro.isascii(), label=label)
    facts = dict(points)
    for op in ("min", "max"):
        facts[op] = await _calculate(ctx, page, op)

    def finish_split(first, second):
        parts = Finish(parts=[dict(quote=intro, refs=first), dict(quote=goal, refs=second)])
        checked = task.check_answer(ctx.task, parts, facts)
        verify.assert_explicit_period(parts, checked, task=ctx.task)
        check_completion(ctx.task, parts, checked)
        return render(parts, ctx.question, checked)

    answer = finish_split(list(points), ["min", "max"])
    assert answer["satisfactory"]
    assert "6 тыс. RUB" in answer["draft"] and "16 тыс. RUB" in answer["draft"]
    for lone in ("min", "max"):
        with pytest.raises(ValueError, match="unverified_operation"):
            finish_split(list(points), [lone])
    if label is None:  # An explicit display needs independent evidence of every point.
        with pytest.raises(ValueError, match="requested_series_not_displayed"):
            finish_split(["min"], ["max"])
        with pytest.raises(ValueError, match="requested_series_missing_inputs"):
            finish_split(list(points)[1:], ["min", "max"])
