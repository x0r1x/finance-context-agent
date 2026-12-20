"""One answerable fact must not prove the calendar of a different calculation."""

import json

import pytest
from langgraph.checkpoint.memory import MemorySaver

from tests.test_v2_data import Parser, tool
from tests.test_v2_stage0_scope import cells, observation
from tests.test_v2_task_scope import action, application, chat, context

YEARS = ["2031", "2032", "2033", "2034"]
ROW = {"sheet": "План", "label": "Выручка"}


def book(omit=None, row=ROW, *, mixed=False):
    parser = Parser()
    parser.rows = [dict(row, row_key="b", axis_ids=["fy"])]
    for y, col, value in zip(YEARS, "ZWNM", [7, 11, 13, 15], strict=True):
        if y == omit:
            continue
        phase = "forecast" if mixed and y != YEARS[0] else "actual"
        source = observation(row["label"], f"{col}38", y, value, f"{y}-01-01", f"{y}-12-31", phase)
        source["source"]["sheet"] = row["sheet"]
        parser.obs.insert(0, source)
    return parser


def finish(wire, question, refs):
    return action(wire, "finish", {"parts": [dict(quote=question, refs=refs)]}, "end")


@pytest.mark.parametrize("wire", ["native", "json"])
@pytest.mark.parametrize("omit", [None, "2031", "2034"])
@pytest.mark.parametrize(
    "sheet,question",
    [
        ("В базе", "На листе «В базе» минимум выручки за исключением первых двух лет прогноза."),
        (
            "Stress 2018",
            'Lowest sales on the "Stress 2018" worksheet excluding the first 2 forecast years.',
        ),
    ],
)
async def test_selected_calendar_survives_exclusion_without_losing_actual(
    wire, omit, sheet, question
):
    row = dict(ROW, sheet=sheet)
    parser = book(omit, row, mixed=True)
    req = dict(rows=[row], periods=YEARS[::-1], task=[dict(quote=question, periods=YEARS, **row)])
    status = "partial" if omit else "ok"

    def exclude(messages):
        table = json.loads(messages[-1]["content"])
        refs = [o["ref"] for o in cells(table)]
        return action(
            wire,
            "compute",
            dict(operation="exclude_periods", refs=refs, excluded_periods=YEARS[1:3]),
            "filter",
        )

    def reduce(messages):
        result = json.loads(messages[-1]["content"])
        assert result["status"] == status
        refs = [r["ref"] for r in reversed(result["data"]["selected"])]
        return action(wire, "compute", dict(operation="minimum", refs=refs), "min")

    def done(messages):
        result = json.loads(messages[-1]["content"])
        assert result["status"] == status
        return finish(wire, question, result["fact_refs"])

    app = application(
        parser, [action(wire, "read_table", req, "read"), exclude, reduce, done], wire
    )
    answer = (await chat(app, question, job="b1")).json()
    assert answer["satisfactory"] == (omit is None)
    assert [c["cell"] for c in answer["citations"]] == [
        cell for key, cell in [("2031", "Z38"), ("2034", "M38")] if key != omit
    ]
    if omit:
        assert answer["gaps"] == ["v2:partial_source", "v2:missing_period:" + omit]
        assert omit in answer["choices"][0]["message"]["content"]


@pytest.mark.parametrize("operation", ["minimum", "maximum", "sum", "median"])
@pytest.mark.parametrize("omit", [None, "2032"])
async def test_one_lost_operand_cannot_be_completed_by_a_separate_citation(operation, omit):
    question = f"{operation} за годы модели."
    req = dict(rows=[ROW], periods=YEARS, task=[dict(quote=question, periods=YEARS)])
    extras = []

    def batch(messages):
        table = json.loads(messages[-1]["content"])
        refs = [o["ref"] for o in cells(table) if o["period_id"] != "2032"]
        if not omit:
            extras.append(table["fact_refs"][1])
        steps = [dict(operation="absolute", refs=[r]) for r in refs]
        steps.append(dict(operation=operation, refs=["@3", "@2", "@1"]))
        return action("native", "compute_batch", {"calculations": steps}, "batch")

    def done(messages):
        result = json.loads(messages[-1]["content"])
        assert result["data"]["steps"][-1]["status"] == "partial"
        return finish("native", question, result["fact_refs"][-1:] + extras)

    app = application(
        book(omit), [action("native", "read_table", req, "read"), batch, done], "native"
    )
    answer = (await chat(app, question, job="b1")).json()
    assert not answer["satisfactory"] and "v2:missing_period:2032" in answer["gaps"]
    assert {c["period_id"] for c in answer["citations"]} == set(YEARS) - {omit}


@pytest.mark.parametrize("wire", ["native", "json"])
@pytest.mark.parametrize("omit", ["2032", None])
async def test_resumed_series_and_derived_result_keep_the_promised_keys(wire, omit):
    parser = book(omit)
    saver = MemorySaver()
    question = "Модуль медианы выручки за годы модели."
    task = [dict(quote=question, label=ROW["label"], periods=YEARS)]
    ask = action(wire, "clarify", dict(task=task, slot="sheet", question="Какой лист?"), "ask")
    lookup = action(wire, "find_rows", dict(query=ROW["label"]), "find")
    first = application(parser, [lookup, ask], wire, saver)
    assert (await chat(first, question, job="b1")).json()["awaiting_user"]

    def read(messages):
        found = json.loads(messages[-1]["content"])["data"]["rows"][0]
        return action(wire, "read_series", dict(row_ref=found["ref"], periods=YEARS), "series")

    def median(messages):
        data = json.loads(messages[-1]["content"])["data"]
        refs = [o["ref"] for o in data["observations"]]
        return action(wire, "compute", dict(operation="median", refs=refs), "median")

    def absolute(messages):
        ref = json.loads(messages[-1]["content"])["data"]["ref"]
        return action(wire, "compute", dict(operation="absolute", refs=[ref]), "abs")

    def done(messages):
        result = json.loads(messages[-1]["content"])
        return finish(wire, "План", result["fact_refs"])

    resumed = application(parser, [lookup, read, median, absolute, done], wire, saver)
    answer = (await chat(resumed, "План", job="b1")).json()
    assert answer["satisfactory"] == (omit is None)
    assert [c["period_id"] for c in answer["citations"]] == [y for y in YEARS if y != omit]


@pytest.mark.parametrize("reverse", [True, False])
async def test_independent_result_survives_a_missing_period_in_a_different_series(reverse):
    parser = book("2033")
    other = dict(label="Денежные средства", sheet="Прогноз")
    parser.rows.append(dict(other, row_key="cash", axis_ids=["other"]))
    cash = observation(other["label"], "R8", "2033", 23, "2033-01-01", "2033-12-31")
    cash["source"]["sheet"] = other["sheet"]
    cash["timeline"]["axis_id"] = "other"
    parser.obs.append(dict(cash, row_key="cash"))
    first = "Минимум выручки на листе «План» за 2031–2034 в млн руб."
    second = "Модуль денег на листе «Прогноз» за 2033 в тыс. руб."
    task = [dict(quote=first, periods=YEARS, **ROW), dict(quote=second, periods=["2033"], **other)]
    rows = [dict(ROW, part=1), dict(other, part=2)]
    req = dict(rows=rows[::-1] if reverse else rows, periods=YEARS, task=task)

    def batch(messages):
        table = json.loads(messages[-1]["content"])
        refs = {r["label"]: [o["ref"] for o in r["observations"]] for r in table["data"]["rows"]}
        steps = [
            dict(operation="minimum", refs=refs[ROW["label"]]),
            dict(operation="absolute", refs=refs[other["label"]]),
        ]
        return action("native", "compute_batch", dict(calculations=steps), "batch")

    def done(messages):
        result = json.loads(messages[-1]["content"])
        assert [step["status"] for step in result["data"]["steps"]] == ["partial", "ok"]
        parts = [
            dict(quote=p["quote"], refs=[ref])
            for p, ref in zip(task, result["fact_refs"], strict=True)
        ]
        return action("native", "finish", dict(parts=parts), "done")

    app = application(parser, [action("native", "read_table", req, "read"), batch, done], "native")
    answer = (await chat(app, first + " " + second, job="b1")).json()
    assert not answer["satisfactory"] and "v2:missing_period:2033" in answer["gaps"]
    assert [c["cell"] for c in answer["citations"]] == ["Z38", "W38", "M38", "R8"]
    assert "23 тыс. RUB" in answer["choices"][0]["message"]["content"]


@pytest.mark.parametrize(
    "phrase,exclude,ok",
    [
        ("", "2031", False),
        ("кроме 2032", "2031", False),
        ("кроме 2032", "2032", True),
        ("without the first forecast year", "2031", False),
        ("without the first forecast year", "2032", True),
    ],
)
async def test_selector_cannot_authorize_its_own_exclusion(phrase, exclude, ok):
    ctx = context(book(mixed=True), f"Минимум за весь период {phrase}.")
    table = await tool(ctx, "read_table", rows=[ROW], periods=YEARS)
    refs = [o["ref"] for o in cells(table)]
    filtered = await tool(
        ctx, "compute", operation="exclude_periods", refs=refs, excluded_periods=[exclude]
    )
    assert (filtered["status"] == "ok") == ok
    retained = [o["ref"] for o in cells(table) if o["period_id"] != exclude]
    result = await tool(ctx, "compute", operation="minimum", refs=retained)
    assert result["status"] == ("ok" if ok else "partial")


@pytest.mark.parametrize("restriction", ["Не используй", "Не выводи", "Do not use", "Do not show"])
async def test_a_genuinely_excluded_unavailable_key_does_not_block_a_result(restriction):
    ctx = context(book("2032"), f"Минимум по ряду. {restriction} 2032.")
    raw = await tool(ctx, "read_table", rows=[ROW], periods=YEARS)
    assert len(cells(raw)) == 3
    result = await tool(ctx, "compute", operation="minimum", refs=[o["ref"] for o in cells(raw)])
    assert result["status"] == "ok" and not result["missing"]


@pytest.mark.parametrize("direct", [False, True])
@pytest.mark.parametrize("retry", [False, True])
async def test_finish_cannot_hide_a_key_by_rereading_only_the_surviving_years(direct, retry):
    q = "Покажи выручку." if direct else "Минимум выручки."
    read = action("native", "read_table", dict(rows=[ROW], periods=YEARS), "all")
    actions = [read]
    if retry:
        actions.append(action("native", "read_table", dict(rows=[ROW], periods=YEARS[1:]), "retry"))

    def respond(messages):
        table = json.loads(messages[-1]["content"])
        if direct:
            return finish("native", q, table["fact_refs"][-3:])
        refs = [o["ref"] for o in cells(table)[-3:]]
        return action("native", "compute", dict(operation="minimum", refs=refs), "min")

    def done(messages):
        result = json.loads(messages[-1]["content"])
        return finish("native", q, result["fact_refs"])

    app = application(book("2031" if retry else None), [*actions, respond, done], "native")
    result = (await chat(app, q, job="b1")).json()
    assert not result["satisfactory"] and "v2:missing_period:2031" in result["gaps"]
    assert [c["cell"] for c in result["citations"]] == ["W38", "N38", "M38"]


@pytest.mark.parametrize("field", ["excluded_outputs", "forbidden_inputs"])
async def test_proposal_alone_cannot_waive_a_missing_key(field):
    q = "Дай минимум по всему периоду."
    ctx = context(book("2032"), q)
    goal = dict(quote=q, periods=YEARS, **{field: ["2032"]})
    raw = await tool(ctx, "read_table", rows=[ROW], periods=YEARS, task=[goal])
    result = await tool(ctx, "compute", operation="minimum", refs=[o["ref"] for o in cells(raw)])
    assert result["status"] == "partial" and "2032" in result["missing"][0]


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("omit", [None, "2032"])
@pytest.mark.parametrize("exclude", [False, True])
async def test_split_reads_supply_exact_inputs_for_transforms_and_exclusions(
    reverse, omit, exclude
):
    q = "Minimum without the first year." if exclude else "Минимум модулей выручки."
    ctx = context(book(omit), q)
    years = YEARS[::-1] if reverse else YEARS
    refs = []
    for periods in (years[:2], years[2:]):
        raw = await tool(
            ctx,
            "read_table",
            rows=[ROW],
            periods=periods,
            task=[dict(quote=q, periods=YEARS, **ROW)],
        )
        points = [c["ref"] for c in cells(raw)]
        if exclude:
            refs.extend(points)
        else:
            # Compute one half before even reading the other half.
            batch = await tool(
                ctx,
                "compute_batch",
                calculations=[dict(operation="absolute", refs=[r]) for r in points],
            )
            refs.extend(step["ref"] for step in batch["data"]["steps"])
    if exclude:
        selection = await tool(
            ctx, "compute", operation="exclude_periods", refs=refs, excluded_periods=YEARS[:1]
        )
        refs = [p["ref"] for p in selection["data"]["selected"]]
    result = await tool(ctx, "compute", operation="minimum", refs=refs[::-1])
    assert result["status"] == ("partial" if omit else "ok")
    assert result["facts"][0]["missing_keys"] == ([omit] if omit else [])
    assert {c["period_id"] for c in result["facts"][0]["citations"]} == set(
        YEARS[int(exclude) :]
    ) - {omit}


@pytest.mark.parametrize("wire", ["native", "json"])
@pytest.mark.parametrize("case", ["complete", "missing", "dropped", "failed_sum"])
async def test_finish_rechecks_periods_of_earlier_pointwise_batches(wire, case):
    q = (
        "Покажи модули выручки по всем годам."
        if wire == "native"
        else "Show absolute revenue by year."
    )
    years = YEARS if wire == "native" else YEARS[::-1]
    key = years[2]
    first = dict(rows=[ROW], periods=years[:2], task=[dict(quote=q, periods=YEARS, **ROW)])
    refs = []

    def calculate(messages):
        points = cells(json.loads(messages[-1]["content"]))
        steps = [dict(operation="absolute", refs=[p["ref"]]) for p in points]
        if case == "failed_sum" and not refs:
            steps.append(dict(operation="sum", refs=["@1", points[0]["ref"]]))
        return action(wire, "compute_batch", dict(calculations=steps), f"batch{len(refs)}")

    def read_more(messages):
        batch = json.loads(messages[-1]["content"])
        assert batch["status"] == "partial"
        refs.extend(batch["fact_refs"])
        return action(wire, "read_table", dict(rows=[ROW], periods=years[2:]), "second")

    def done(messages):
        tail = json.loads(messages[-1]["content"])["fact_refs"]
        return finish(wire, q, refs + (tail[1:] if case == "dropped" else tail))

    steps = [action(wire, "read_table", first, "first"), calculate, read_more, calculate, done]
    parser = book(key if case == "missing" else None)
    result = (await chat(application(parser, steps, wire), q, job="b1")).json()
    assert result["satisfactory"] == (case == "complete")
    gaps = [] if case == "complete" else ["v2:partial_source"]
    expected = set(YEARS)
    if case in {"missing", "dropped"}:
        gaps.append(f"v2:missing_period:{key}")
        expected.remove(key)
    assert result["gaps"] == gaps
    assert {c["period_id"] for c in result["citations"]} == expected


@pytest.mark.parametrize("axis,scenario", [("fy", "base"), ("other", "base"), ("fy", "stress")])
async def test_recovered_key_needs_the_same_axis_and_scenario(axis, scenario):
    parser = book()
    parser.rows[0]["axis_ids"].append("other")
    parser.obs[0]["timeline"]["axis_id"] = axis
    for obs in parser.obs:
        obs["scenario"] = "base"
    parser.obs[0]["scenario"] = scenario
    q = "Покажи выручку."
    first = action(
        "native",
        "read_table",
        dict(rows=[ROW], periods=YEARS[:-1], task=[dict(quote=q, periods=YEARS)]),
        "first",
    )
    last = action("native", "read_table", dict(rows=[ROW], periods=YEARS[-1:]), "last")

    def done(messages):
        refs = [
            ref
            for m in messages
            if m["role"] == "tool"
            for ref in json.loads(m["content"])["fact_refs"]
        ]
        return finish("native", q, refs)

    app = application(parser, [first, last, done], "native")
    answer = (await chat(app, q, job="b1")).json()
    assert answer["satisfactory"] == (axis == "fy" and scenario == "base")
    assert {c["cell"] for c in answer["citations"]} == {"Z38", "W38", "N38", "M38"}


@pytest.mark.parametrize("title", ["Не используй 2031", "Do not show 2031", "в млн USD"])
async def test_literal_sheet_title_does_not_set_calendar_or_display(title):
    row = dict(ROW, sheet=title)
    q = f"Дай минимум на листе «{title}»."
    ctx = context(book(row=row), q)
    raw = await tool(ctx, "read_table", rows=[row], periods=YEARS)
    assert len(cells(raw)) == 4 and len(raw["facts"]) == 4
    result = await tool(ctx, "compute", operation="minimum", refs=[o["ref"] for o in cells(raw)])
    assert result["status"] == "ok"
    assert result["data"]["selected"][0]["period_id"] == "2031"


@pytest.mark.parametrize("omit", [None, "2033"])
async def test_rehydrated_aggregate_keeps_its_own_gap_even_after_another_operation(omit):
    ctx = context(book(omit), "Медиана выручки.")
    raw = await tool(ctx, "read_table", rows=[ROW], periods=YEARS)
    subtotal = await tool(ctx, "compute", operation="median", refs=[o["ref"] for o in cells(raw)])
    ctx.state = json.loads(json.dumps(ctx.state))
    ctx.question = "Теперь возьми модуль."
    result = await tool(
        ctx,
        "compute_batch",
        calculations=[
            dict(operation="absolute", refs=[subtotal["data"]["ref"]]),
            dict(operation="absolute", refs=["@1"]),
        ],
    )
    assert [step["status"] for step in result["data"]["steps"]] == ["partial" if omit else "ok"] * 2
    assert all(f["partial"] == bool(omit) for f in result["facts"])


@pytest.mark.parametrize("omit", [None, "2033"])
async def test_filter_proves_only_the_original_inputs_and_the_exact_selected_subset(omit):
    ctx = context(book(omit), "Минимум выручки по годам, когда выручка выше 10 тыс. рублей.")
    raw = await tool(ctx, "read_table", rows=[ROW], periods=YEARS)
    selected = await tool(
        ctx,
        "compute",
        operation="filter",
        comparison="gt",
        threshold_quote="10 тыс. рублей",
        refs=[o["ref"] for o in cells(raw)],
    )
    refs = [o["ref"] for o in selected["data"]["selected"]]
    result = await tool(ctx, "compute", operation="minimum", refs=refs[::-1])
    assert result["status"] == ("partial" if omit else "ok")
    assert result["facts"][0]["missing_keys"] == ([omit] if omit else [])
    narrower = await tool(ctx, "compute", operation="minimum", refs=refs[1:])
    assert narrower["status"] == "partial"


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("omit", [None, "2031"])
async def test_later_read_extends_calendar_but_not_a_previous_aggregate(reverse, omit):
    wire = "json" if reverse else "native"
    q = "Lowest revenue." if reverse else "Минимум выручки."
    prior = []

    def read(years, name):
        periods = years[::-1] if reverse else years
        return action(wire, "read_table", dict(rows=[ROW], periods=periods), name)

    def minimum(messages):
        refs = [o["ref"] for o in cells(json.loads(messages[-1]["content"]))]
        return action(wire, "compute", dict(operation="minimum", refs=refs), "min")

    def widen(messages):
        result = json.loads(messages[-1]["content"])
        assert result["status"] == "ok"
        prior.extend(result["fact_refs"])
        return read(YEARS, "wider")

    def done(messages):
        result = json.loads(messages[-1]["content"])
        assert result["status"] == ("partial" if omit else "ok")
        return finish(wire, q, prior)

    app = application(book(omit), [read(YEARS[1:], "read"), minimum, widen, done], wire)
    result = (await chat(app, q, job="b1")).json()
    assert not result["satisfactory"] and "v2:missing_period:2031" in result["gaps"]
    assert {c["period_id"] for c in result["citations"]} == set(YEARS[1:])


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("mixed", [False, True])
async def test_an_ordinal_is_not_reapplied_to_the_first_surviving_year(reverse, mixed):
    q = "Минимум без первого прогнозного года." if mixed else "Minimum without the first year."
    ctx = context(book(mixed=mixed), q)
    raw = await tool(ctx, "read_table", rows=[ROW], periods=YEARS[::-1] if reverse else YEARS)
    rows = cells(raw)
    first, next_year = YEARS[int(mixed) : int(mixed) + 2]

    def exclude(items, year):
        return dict(
            operation="exclude_periods", refs=[o["ref"] for o in items], excluded_periods=[year]
        )

    selected = await tool(ctx, "compute", **exclude(rows, first))
    assert selected["status"] == "ok"
    remaining = selected["data"]["selected"][::-1]
    result = await tool(
        ctx,
        "compute_batch",
        calculations=[
            exclude(remaining, next_year),
            dict(
                operation="minimum",
                refs=[o["ref"] for o in remaining if o["period_id"] != next_year],
            ),
            dict(operation="minimum", refs=[o["ref"] for o in remaining]),
        ],
    )
    steps = result["data"]["steps"]
    assert [s["status"] for s in steps] == ["invalid", "partial", "ok"]
    assert steps[-1]["selected"][0]["period_id"] == ("2031" if mixed else "2032")


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("count", [1, 2])
async def test_only_the_named_series_can_use_a_local_exclusion_without_task(reverse, count):
    q = "Выручка за все годы. EBITDA без первого года."
    parser = book()
    other = dict(ROW, label="EBITDA")
    parser.rows.append(dict(other, row_key="e", axis_ids=["fy"]))
    for o in book(row=other).obs:
        o["source"]["cell"] = o["source"]["cell"].replace("38", "19")
        parser.obs.append(dict(o, row_key="e"))
    ctx = context(parser, q)
    requested = [other, ROW] if reverse else [ROW, other]
    raw = await tool(ctx, "read_table", rows=requested[:count], periods=YEARS)
    steps = [
        dict(
            operation="exclude_periods",
            refs=[o["ref"] for o in row["observations"]],
            excluded_periods=YEARS[:1],
        )
        for row in raw["data"]["rows"]
    ]
    result = await tool(ctx, "compute_batch", calculations=steps)
    expected = ["ok", "invalid"] if reverse else ["invalid", "ok"]
    assert [s["status"] for s in result["data"]["steps"]] == expected[:count]


@pytest.mark.parametrize("sheet", ["Свод в млн USD", "Sales in million USD"])
@pytest.mark.parametrize("quoted", [True, False])
async def test_compute_uses_the_complete_published_sheet_name(sheet, quoted):
    title = f'"{sheet}"' if quoted else sheet
    row = dict(ROW, sheet=sheet)
    ctx = context(book(row=row), f"Absolute value on sheet {title}.")
    raw = await tool(ctx, "read_table", rows=[row], periods=YEARS[:1])
    result = await tool(ctx, "compute", operation="absolute", refs=[cells(raw)[0]["ref"]])
    assert result["status"] == "ok" and result["data"]["unit"] == "RUB"


def test_pointwise_does_not_borrow_an_old_or_untyped_fact():
    from finance_context_agent.v2.runtime import Finish
    from finance_context_agent.v2.task import check_answer

    q = "Дай модули по годам."
    source = dict(job_id="b", snapshot="e", sheet="FY", row_key="r", label="Выручка", timeline={})
    first = dict(source, cell="K4", period_id="2031")
    other = dict(source, cell="M4", period_id="2032")
    facts = {
        "calculated": dict(parts=[1], citations=[first], reduction=False),
        "older": dict(parts=[1], citations=[other]),
        "read": dict(parts=[1], part=1, citations=[other], direct_read=True),
    }
    parts = Finish(parts=[dict(quote=q, refs=list(facts))])
    task = dict(parts=[dict(quote=q, periods=["2031", "2032"])])
    checked = check_answer(task, parts, facts)
    assert checked["calculated"]["missing_keys"] == ["2032"]
