"""The analyst's requirements survive discovery of the row's actual calendar."""

from unittest.mock import AsyncMock

import pytest
from langgraph.checkpoint.memory import MemorySaver

from finance_context_agent.v2.task import accept_task
from finance_context_agent.v2.tools.data import execute_data
from finance_context_agent.v2.tools.data_contract import Gap, Subject
from tests.test_v2_engine import Gateway
from tests.test_v2_scope_dialogue import action, application, finish, previous, send
from tests.test_v2_scope_sources import EAST, WEST, YEARS, Regions
from tests.test_v2_task_scope import context


@pytest.mark.parametrize("wire", ["native", "json"])
@pytest.mark.parametrize("tool", ["read_series", "read_table"])
@pytest.mark.parametrize("repeat", [True, False])
@pytest.mark.parametrize(
    "question,description",
    [
        ("Дай весь годовой ряд выручки с листа «Запад».", "годовой ряд"),
        ('Show revenue for all years on sheet "Запад".', "all years"),
    ],
)
async def test_lookup_description_is_not_a_calendar_key(wire, tool, repeat, question, description):
    subject = dict(quote=question, **WEST)
    lookup = dict(query=WEST["label"], task=[dict(subject, periods=[description])])
    results = []

    def read(messages):
        [row] = [r for r in previous(messages)["data"]["rows"] if r["selectable"]]
        [axis] = row["axes"]
        args = dict(periods=axis["periods"])
        if tool == "read_series":
            args.update(row_ref=row["ref"], part=1)
        else:
            args.update(rows=[dict(WEST, part=1)])
        if repeat:
            args.update(task=[dict(subject, periods=YEARS)])
        return action(wire, tool, args, "read")

    find = action(wire, "find_rows", lookup, "find")
    app = application(Regions(), Gateway([find, read, finish(wire, results)]), MemorySaver(), wire)
    answer = await send(app, question, "full")
    assert answer["satisfactory"], results
    assert {(c["period_id"], c["cell"], c["value"]) for c in answer["citations"]} == {
        ("2041", "X18", "34"),
        ("2042", "L18", "31"),
        ("2043", "K18", "15"),
        ("2044", "F18", "28"),
    }


@pytest.mark.parametrize("keys", [YEARS[:2], YEARS])
async def test_a_repeated_task_cannot_define_the_extent_of_a_reduction(keys):
    question = "Найди минимум выручки за все годы на листе «Запад»."
    subject = dict(quote=question, **WEST)
    find = dict(query=WEST["label"], task=[dict(subject, periods=["все годы"])])
    read = dict(rows=[WEST], periods=keys, task=[dict(subject, periods=keys)])
    results = []

    def compute(messages):
        [row] = previous(messages)["data"]["rows"]
        assert set(row["coverage"]["required"]) == set(YEARS)
        refs = row["refs"]
        args = dict(scope=refs["scope_ref"], expr={"min": refs["series_ref"]})
        return action("native", "compute", args, "calc")

    model = Gateway(
        [
            action("native", "find_rows", find, "find"),
            action("native", "read_table", read, "read"),
            compute,
            finish("native", results),
        ]
    )
    answer = await send(application(Regions(), model, MemorySaver(), "native"), question, "min")
    assert answer["satisfactory"] == (keys == YEARS)
    proof = results[0]["data"]
    assert set(proof["coverage"]["unknown"]) == set(YEARS) - set(keys)
    if keys == YEARS:
        assert proof["periods"] == ["2043"]


@pytest.mark.parametrize(
    "change",
    [
        {"label": "Чистая прибыль"},
        {"sheet": EAST["sheet"]},
        {"phase": "actual"},
        {"scenario": "stress"},
        {"report": "IFRS"},
        {"perimeter": "group"},
        {"forbidden_inputs": []},
        {"excluded_outputs": []},
    ],
)
def test_period_refinement_does_not_replace_another_dimension(change):
    q = 'Show revenue for all forecast years on sheet "Запад". Do not use 2042. Do not show 2044.'
    subject = dict(
        quote=q,
        **WEST,
        phase="forecast",
        scenario="base",
        forbidden_inputs=["2042"],
        excluded_outputs=["2044"],
    )
    initial = Subject(**subject, periods=["all forecast years"])
    task = accept_task({}, [initial], q, scoped=True)
    repeated = Subject(**subject, periods=YEARS[1:])
    assert accept_task(task, [repeated], q, scoped=True) == task
    with pytest.raises(Gap, match="task_changed_during_turn"):
        accept_task(task, [repeated.model_copy(update=change)], q, scoped=True)


def test_concrete_calendar_and_legacy_task_remain_fixed():
    q = "Дай весь годовой ряд выручки за 2041–2044 годы с листа «Запад»."
    initial = Subject(quote=q, periods=YEARS, **WEST)
    task = accept_task({}, [initial], q, scoped=True)
    assert task["parts"][0]["periods"] == YEARS
    with pytest.raises(Gap, match="task_changed_during_turn"):
        accept_task(task, [initial.model_copy(update={"periods": YEARS[1:]})], q, scoped=True)

    q = "Дай весь годовой ряд выручки с листа «Запад»."
    old = Subject(quote=q, periods=["годовой ряд"], **WEST)
    task = accept_task({}, [old], q)
    assert task["parts"][0]["periods"] == ["годовой ряд"]
    with pytest.raises(Gap, match="task_changed_during_turn"):
        accept_task(task, [Subject(quote=q, periods=YEARS, **WEST)], q)


@pytest.mark.parametrize("count", [0, 2])
async def test_missing_or_duplicate_calendar_cannot_prove_a_whole_series(count):
    q = 'Show the full series of revenue on sheet "Запад".'
    parser = Regions()
    axes, tag = await parser.get_axes("b1")
    [west] = [a for a in axes["axes"] if a["sheet"] == WEST["sheet"]]
    parser.get_axes = AsyncMock(return_value=({"axes": [west] * count}, tag))
    ctx = context(parser, q)
    part = Subject(quote=q, periods=["all years"], **WEST)
    ctx.task = accept_task({}, [part], q, scoped=True)
    args = dict(rows=[dict(WEST, part=1)], periods=YEARS[:2])
    result = await execute_data("read_table", args, ctx, scoped=True)
    assert not result["facts"]
    assert "не подтверждён полный календарь" in result["missing"][0].lower()


async def test_saved_parts_keep_their_own_periods_and_sources_without_a_new_task():
    a = "Дай весь годовой ряд выручки с листа «Запад»."
    b = "Покажи выручку с листа «Восток» за 2042."
    ctx = context(Regions(), a + " " + b)
    west = dict(quote=a, periods=["по годам"], **WEST)
    east = dict(quote=b, periods=["2042"], **EAST)
    ctx.task = dict(parts=[west, east], question=ctx.question, reads=[])
    for left, right in ((2, 1), (1, 2)):
        args = dict(rows=[dict(EAST, part=left), dict(WEST, part=right)], periods=YEARS)
        result = await execute_data("read_table", args, ctx, scoped=True)
        if left == 1:
            assert not result["facts"]
        else:
            east_row, west_row = result["data"]["rows"]
            assert [o["cell"] for o in east_row["observations"]] == ["C18"]
            assert {o["cell"] for o in west_row["observations"]} == {"X18", "L18", "K18", "F18"}
    assert west["periods"] == ["по годам"]


async def test_old_lookup_hint_does_not_override_input_and_output_bans():
    q = "Дай весь ряд выручки с листа «Запад». Не используй 2042. Не показывай 2044."
    ctx = context(Regions(), q)
    saved = dict(quote=q, periods=["весь ряд"], **WEST)
    ctx.task = dict(parts=[saved], question=q, reads=[])
    args = dict(rows=[dict(WEST, part=1)], periods=YEARS)
    result = await execute_data("read_table", args, ctx, scoped=True)
    assert result["status"] == "ambiguous"
    assert not result["facts"] and not ctx.parser.lookups
