"""The analyst's requirements survive discovery of the row's actual calendar."""

from unittest.mock import AsyncMock

import pytest
from langgraph.checkpoint.memory import MemorySaver

from finance_context_agent.v2.task import accept_task
from finance_context_agent.v2.tools.data import execute_data
from finance_context_agent.v2.tools.data_contract import Gap, Subject
from finance_context_agent.v2.tools.scope_select import check_selection_intent
from tests.test_v2_engine import Gateway
from tests.test_v2_scope_dialogue import action, application, finish, focus, previous, send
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


@pytest.mark.parametrize("descriptor", ["год", "year", "annual", "по годам"])
def test_only_unbound_descriptor_reads_are_obsolete(descriptor):
    q = "Дай весь годовой ряд выручки с листа «Запад»."
    goal = dict(quote=q, periods=[descriptor], **WEST)
    read = dict(
        part=1, expected=[descriptor], required=[descriptor], unavailable=[descriptor], bound={}
    )
    keep = [
        dict(read, part=2),
        dict(read, required=YEARS),
        dict(read, bound={descriptor: "obs"}),
        dict(read, expected=YEARS, required=YEARS, unavailable=YEARS),
    ]
    saved = dict(parts=[goal], reads=[read, *keep], parent=None)
    restored = accept_task(saved, None, q, scoped=True)
    assert restored["reads"] == keep
    assert "periods" not in restored["parts"][0]
    assert (
        accept_task(restored, [Subject(quote=q, periods=YEARS, **WEST)], q, scoped=True) == restored
    )
    assert saved["reads"] == [read, *keep]


@pytest.mark.parametrize(
    "keys", [YEARS[:2], ["годовой ряд", "2041"], ["каждый год после запуска"], ["March"]]
)
def test_existing_keys_are_never_page_hints(keys):
    q = "Покажи весь годовой ряд выручки."
    part = Subject(quote=q, periods=keys)
    old = dict(parts=[dict(quote=q, periods=keys)])
    assert accept_task(old, None, q, scoped=True) == old
    assert accept_task({}, [part], q, scoped=True)["parts"] == old["parts"]
    with pytest.raises(Gap, match="task_changed_during_turn"):
        accept_task(old, [Subject(quote=q, periods=YEARS)], q, scoped=True)


@pytest.mark.parametrize(
    "q",
    [
        "Покажи полный годовой ряд выручки с листа «Запад».",
        'Show the complete annual series of revenue on sheet "Запад".',
        "Покажи годовой ряд выручки с листа «Запад».",
        'Show the annual series of revenue on sheet "Запад".',
    ],
)
async def test_open_series_requires_the_axis_but_a_dated_series_uses_its_own_window(q):
    for years in [YEARS[:2], YEARS]:
        args = dict(rows=[WEST], periods=years)
        out = await execute_data("read_table", args, context(Regions(), q), scoped=True)
        assert (out["status"] == "ok") == (years == YEARS)
    q = q.rstrip(".") + " 2042–2043."
    args = dict(rows=[WEST], periods=YEARS[1:3])
    out = await execute_data("read_table", args, context(Regions(), q), scoped=True)
    assert out["status"] == "ok"
    assert [f["citations"][0]["cell"] for f in out["facts"]] == ["L18", "K18"]


@pytest.mark.parametrize("wire", ["native", "json"])
@pytest.mark.parametrize("source", ["saved", "pair", "full"])
@pytest.mark.parametrize(
    "q",
    [
        "А минимум годового ряда по текущей выборке?",
        "What is the minimum of the annual series within the current selection?",
        "А минимум полного годового ряда по текущей выборке?",
        "What is the minimum of the complete annual series within the current selection?",
    ],
)
async def test_annual_frequency_cannot_reset_a_confirmed_window(wire, source, q):
    parser = Regions()
    parser.rows = [r for r in parser.rows if r["sheet"] == WEST["sheet"]]
    first = "Покажи выручку на листе «Запад» за 2041–2042 годы."
    pair = YEARS[:2]
    args = dict(rows=[WEST], periods=pair, task=[dict(quote=first, periods=pair, **WEST)])
    results = []
    done = finish(wire, results)
    plan = [action(wire, "read_table", args, "first"), done]
    if source != "saved":
        args = dict(rows=[WEST], periods=pair if source == "pair" else YEARS)
        plan.append(action(wire, "read_table", args, "again"))

    def calculate(messages):
        if source == "saved":
            refs = focus(messages)["scopes"][0]
        else:
            refs = previous(messages)["data"]["rows"][0]["refs"]
        expr = dict(scope=refs["scope_ref"], expr={"min": refs["series_ref"]})
        return action(wire, "compute", expr, "min")

    app = application(parser, Gateway([*plan, calculate, done, done]), MemorySaver(), wire)
    assert (await send(app, first, "window"))["satisfactory"]
    answer = await send(app, q, "minimum")
    assert answer["satisfactory"] == (source != "full")
    if answer["satisfactory"]:
        assert results[-1]["data"]["periods"] == ["2042"]
        assert {c["cell"] for c in answer["citations"]} == {"X18", "L18"}
    else:
        assert not answer["citations"]


@pytest.mark.parametrize("keys", [YEARS[:2], YEARS])
@pytest.mark.parametrize(
    "wire,q,whole",
    [
        ("native", "Покажи весь годовой ряд в рамках текущего отбора.", False),
        ("native", "Покажи полный годовой ряд в рамках той же выборки.", False),
        ("json", "Show the complete annual series within the current selection.", False),
        ("native", "Покажи полный годовой ряд.", True),
        ("json", "Clear the current filter and show the complete annual series.", True),
    ],
)
async def test_display_covers_the_whole_requested_set(wire, q, whole, keys):
    parser = Regions()
    parser.rows = [r for r in parser.rows if r["sheet"] == WEST["sheet"]]
    plan = []
    for name, periods in [("first", YEARS[:2]), ("next", keys)]:
        args = dict(rows=[WEST], periods=periods)
        plan.extend([action(wire, "read_table", args, name), finish(wire, [])])
    app = application(
        parser, Gateway([*plan, finish(wire, []), finish(wire, [])]), MemorySaver(), wire
    )
    first = "Дай выручку на листе «Запад» за 2041–2042."
    assert (await send(app, first, "start"))["satisfactory"]
    answer = await send(app, q, "show")
    assert answer["satisfactory"] == (whole == (keys == YEARS))
    if answer["satisfactory"]:
        assert {c["period_id"] for c in answer["citations"]} == set(keys)


@pytest.mark.parametrize(
    "q",
    [
        "Покажи весь годовой ряд выручки с листа «Запад» за 5 лет.",
        "Покажи весь годовой ряд выручки с листа «Запад» за 5 календарных лет.",
        "Выручка на листе «Запад» за все годы. Годовых значений должно быть три.",
        "Нужен весь ряд выручки с листа «Запад» за 5-летний период.",
        "Минимум выручки за весь период из пяти финансовых лет на листе «Запад»?",
        'Show the full annual series of revenue for five fiscal years on sheet "Запад".',
        'Show revenue for all years on sheet "Запад". I need fifteen annual values.',
        'Show the complete annual series of revenue for five years on sheet "Запад".',
        "Выручка с листа «Запад» за все годы с 01.01.42 по 31.12.44.",
        'Show revenue for all years from FY42 to FY44 on sheet "Запад".',
        "Покажи выручку с листа «Запад» на 30.06 каждого года.",
        'Show March revenue for every year on sheet "Запад".',
        'Show Q2 revenue for all years in the current selection on sheet "Запад".',
    ],
)
@pytest.mark.parametrize("hint", [[], ["годовой ряд"]])
async def test_annual_axis_cannot_prove_an_unresolved_window(q, hint):
    args = dict(rows=[WEST], periods=YEARS)
    ctx = context(Regions(), q)
    ctx.task = accept_task({}, [Subject(quote=q, periods=hint, **WEST)], q, scoped=True)
    out = await execute_data("read_table", args, ctx, scoped=True)
    assert out["status"] == "ambiguous" and not out["facts"]


def test_bound_numbers_are_not_additional_horizon_lengths():
    check_selection_intent("Покажи весь ряд показателя «Стадия 3» с листа «План 5» за 2041–2044.")
    check_selection_intent('Show the full series of VAT 7.5% on sheet "Five".')
    check_selection_intent("Покажи весь ряд выручки без первых двух прогнозных лет.")


@pytest.mark.parametrize(
    "q",
    [
        "Покажи декларацию по НДС 20% и выручку с листа «Запад» за все годы.",
        'May I see the annual series of revenue on sheet "Запад"?',
    ],
)
async def test_non_calendar_words_and_percentage_labels_do_not_block_reads(q):
    args = dict(rows=[WEST], periods=YEARS)
    out = await execute_data("read_table", args, context(Regions(), q), scoped=True)
    assert out["status"] == "ok"


@pytest.mark.parametrize("declared", [True, False])
@pytest.mark.parametrize(
    "q",
    [
        "Найди минимум выручки с листа «Запад» за II квартал каждого года.",
        'Find the minimum Q2 revenue for every year on sheet "Запад".',
    ],
)
async def test_repeated_quarter_cannot_be_replaced_by_all_points_in_each_year(q, declared):
    parser = Regions(grain="quarter")
    keys = ["2041Q1", "2041Q2", "2042Q1", "2042Q2"]
    for obs in parser.obs:
        key = keys[YEARS.index(obs["period_id"])]
        start, end = ("01-01", "03-31") if key.endswith("1") else ("04-01", "06-30")
        obs["period_id"] = key
        obs["timeline"].update(start_date=key[:4] + "-" + start, end_date=key[:4] + "-" + end)
    ctx = context(parser, q)
    subject = Subject(quote=q, periods=keys[1::2] if declared else [], **WEST)
    ctx.task = accept_task({}, [subject], q, scoped=True)
    if declared:
        assert ctx.task["parts"][0]["periods"] == keys[1::2]
    args = dict(rows=[dict(WEST, part=1)], periods=keys)
    result = await execute_data("read_table", args, ctx, scoped=True)
    assert not result["facts"] and not result["data"]["rows"][0].get("refs")


async def test_an_unread_axis_can_extend_an_annual_horizon_even_for_a_saved_series():
    parser = Regions()
    axes, tag = await parser.get_axes("b1")
    [west] = [axis for axis in axes["axes"] if axis["sheet"] == WEST["sheet"]]
    forecasts = dict(west, id="other", periods=west["periods"][:-1])
    west["periods"] = west["periods"][-1:]
    axes["axes"].insert(0, forecasts)
    parser.rows[1]["axis_ids"].append("other")
    parser.get_axes = AsyncMock(return_value=(axes, tag))
    args = dict(rows=[WEST], periods=YEARS[:1])
    ctx = context(parser, "Дай выручку за все годы на листе «Запад».")
    out = await execute_data("read_table", args, ctx, scoped=True)
    assert not out["facts"]
    ctx.question = "Дай выручку за все фактические годы на листе «Запад»."
    out = await execute_data("read_table", args, ctx, scoped=True)
    [row] = out["data"]["rows"]
    assert out["status"] == "ok" and row["coverage"]["required"] == YEARS[:1]
    ctx.state = out["state"]
    ctx.question = "Минимум выручки за все годы на листе «Запад»?"
    refs = row["refs"]
    calc = dict(scope=refs["scope_ref"], expr={"min": refs["series_ref"]})
    result = await execute_data("compute", calc, ctx, scoped=True)
    assert not result["facts"] and "календарей" in result["missing"][0]
