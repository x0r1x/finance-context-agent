"""End-to-end task boundaries with an overly permissive verifier and mixed FCB metadata."""

import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from langgraph.checkpoint.memory import MemorySaver

from finance_context_agent.app import create_app
from finance_context_agent.clients.registry import MemoryBookRegistry
from finance_context_agent.settings import Settings
from finance_context_agent.v2.graph import build_v2_graph
from tests.test_v2_data import Parser, Registry, point, tool
from tests.test_v2_engine import Gateway, Legacy, Lock, chat, fn

ROW = {"sheet": "Свод", "label": "Выручка"}
Q = "2025Q3"
ISO = "2025-09-30"


def item(cell, value, start="2025-07-01", axis="q", phase="forecast", **fields):
    return point(ISO, cell, str(value)) | {
        "label": ROW["label"],
        "source": {"sheet": ROW["sheet"], "cell": cell},
        "timeline": {"axis_id": axis, "start_date": start, "end_date": ISO, "flags": {phase: True}},
        "scenario": "stress",
        **fields,
    }


def parser_for(obs):
    p = Parser()
    p.rows = [dict(**ROW, row_key="b", axis_ids=["q", "ytd"])]
    p.obs = obs
    axes = [
        {
            "id": name,
            "sheet": ROW["sheet"],
            "periods": [{"period_key": ISO, "start_date": start, "end_date": ISO}],
        }
        for name, start in (("q", "2025-07-01"), ("ytd", "2025-01-01"))
    ]
    p.get_axes = AsyncMock(return_value=({"axes": axes}, "catalog"))
    return p


def context(parser, question):
    return SimpleNamespace(
        parser=parser,
        registry=Registry(),
        client="local",
        user_id="1",
        thread_id="dialogue",
        job_id="b1",
        state={},
        question=question,
    )


def application(parser, replies, wire, saver=None):
    settings = Settings(agent_engine="v2", auth_disabled=True, v2_tool_mode=wire)
    registry = MemoryBookRegistry({"local:local": ["b1"]})
    graph = build_v2_graph(
        parser, Gateway(replies), saver or MemorySaver(), settings, registry=registry
    )
    return create_app(settings, graph=Legacy(), v2_graph=graph, registry=registry, lock=Lock())


def action(wire, name, args, call):
    if wire == "native":
        return fn(name, args, call)
    return {"content": json.dumps({"name": name, "arguments": args})}


@pytest.mark.parametrize("reverse", [True, False])
@pytest.mark.parametrize("wire", ["native", "json"])
async def test_two_intervals_of_one_row_are_bound_to_their_own_parts(wire, reverse):
    parser = parser_for([item("W81", 310, "2025-01-01", "ytd"), item("L15", 110)])
    clauses = ["Выручка за 2025Q3 не нарастающим итогом.", "Выручка за 2025Q3 нарастающим итогом."]
    task = [dict(quote=q, label="Выручка", periods=[Q]) for q in clauses]
    order = [2, 1] if reverse else [1, 2]
    args = {"task": task, "periods": [Q], "rows": [dict(**ROW, part=n) for n in order]}

    def finish(messages):
        result = json.loads(messages[-1]["content"])
        assert result["status"] == "ok"
        refs = dict(zip(order, result["fact_refs"], strict=True))
        parts = [dict(quote=q, refs=[refs[k]]) for k, q in enumerate(clauses, 1)]
        return action(wire, "finish", {"parts": parts}, "finish")

    app = application(parser, [action(wire, "read_table", args, "table"), finish], wire)
    result = (await chat(app, " ".join(clauses), job="b1")).json()
    assert result["satisfactory"]
    assert [(c["cell"], c["period_id"], c["value"]) for c in result["citations"]] == [
        ("L15", ISO, "110"),
        ("W81", ISO, "310"),
    ]


@pytest.mark.parametrize("wire", ["native", "json"])
@pytest.mark.parametrize("wrong", ["phase", "scenario", "report", "perimeter", None])
async def test_restart_after_perimeter_question_keeps_previous_constraints(wire, wrong):
    q = "Покажи прогноз выручки в стрессовом сценарии за 2025Q3."
    task = [
        dict(
            quote=q,
            label="Выручка",
            phase="forecast",
            scenario="stress",
            report="IFRS",
            periods=[Q],
        )
    ]
    prompt = action(
        wire, "clarify", {"task": task, "question": "Какой периметр?", "slot": "perimeter"}, "ask"
    )
    saver = MemorySaver()
    source = item("M28", 108, perimeter="plant", report="IFRS")
    if wrong == "phase":
        source["timeline"]["flags"] = {"actual": True}
    elif wrong:
        source.pop(wrong)
    parser = parser_for([source])
    first = application(parser, [prompt], wire, saver)
    assert (await chat(first, q, job="b1")).json()["awaiting_user"]
    reply = "По заводу."
    proposal = action(
        wire, "read_table", {"rows": [dict(**ROW, perimeter="plant")], "periods": [Q]}, "data"
    )

    def finish(messages):
        refs = json.loads(messages[-1]["content"])["fact_refs"]
        part = dict(quote=reply, refs=refs, missing=not refs)
        return action(wire, "finish", {"parts": [part]}, "ok")

    resumed = application(parser, [proposal, finish], wire, saver)
    result = (await chat(resumed, reply, job="b1")).json()
    assert result["satisfactory"] == (wrong is None)
    assert [c["cell"] for c in result["citations"]] == ([] if wrong else ["M28"])


@pytest.mark.parametrize("mode", ["read_series", "read_table"])
async def test_input_ban_excludes_fetch_but_output_exclusion_keeps_evidence(mode):
    question = "Покажи выручку за годы модели."
    parser = parser_for([])
    ctx = context(parser, question)
    years = ["2022", "2023", "2024", "2025"]
    parser.get_axes.return_value = (
        {
            "axes": [
                {"id": "q", "sheet": ROW["sheet"], "periods": [{"period_key": y} for y in years]}
            ]
        },
        "catalog",
    )
    task = [
        dict(quote=question, periods=years, forbidden_inputs=["2023"], excluded_outputs=["2024"])
    ]
    points = [
        item(cell, i, period_id=y, timeline={"axis_id": "q"})
        for i, (cell, y) in enumerate(zip(["F7", "G7", "H7"], years, strict=False), 1)
    ]
    parser.get_observations = AsyncMock(return_value={"observations": points})
    if mode == "read_series":
        found = await tool(ctx, "find_rows", query=ROW["label"])
        args = {"row_ref": found["data"]["rows"][0]["ref"]}
    else:
        args = {"rows": [ROW]}
    response = await tool(ctx, mode, periods=years, task=task, **args)
    assert "2023" not in parser.get_observations.await_args.kwargs["period_ids"]
    assert response["status"] == "partial"
    data = response["data"]
    group = data["rows"][0] if mode == "read_table" else data
    assert [o["cell"] for o in group["observations"]] == ["F7", "H7"]
    assert [f["citations"][0]["cell"] for f in response["facts"]] == ["F7"]
    assert group["coverage"]["expected"] == years
    assert group["coverage"]["unavailable"] == ["2025"]


@pytest.mark.parametrize("kind", ["report", "perimeter", "phase", "scenario"])
async def test_row_metadata_does_not_come_from_the_sheet_or_the_proposal(kind):
    parser = parser_for([item("U39", 230, timeline={"axis_id": "q"}, scenario=None)])
    ctx = context(parser, "Покажи выручку.")
    value = "actual" if kind == "phase" else "Свод"
    result = await tool(
        ctx, "read_table", rows=[ROW], periods=[ISO], task=[{"quote": ctx.question, kind: value}]
    )
    assert result["status"] == "missing" and not result["facts"]
    assert not ctx.state["data_v2"]["obs"]


@pytest.mark.parametrize("date_text", ["30.09.2025", "2025-09-30", "III квартал 2025"])
async def test_bad_planner_cannot_move_an_explicit_date(date_text):
    question = f"Покажи выручку на {date_text} отдельно за квартал."
    parser = parser_for([item("F8", 190)])
    parser.obs[0].update(
        period_id="2025Q4",
        timeline={"axis_id": "q", "start_date": "2025-10-01", "end_date": "2025-12-31"},
    )
    parser.get_axes.return_value[0]["axes"][0]["periods"] = [{"period_key": "2025Q4"}]
    result = await tool(
        context(parser, question),
        "read_table",
        rows=[ROW],
        periods=["2025Q4"],
        task=[dict(quote=question, periods=["2025Q4"])],
    )
    assert result["status"] == "missing" and not result["facts"]


@pytest.mark.parametrize("conflict", ["key", "dates", "phase", None])
async def test_advertised_axis_is_checked_against_observation(conflict):
    question = "Show revenue for 2025Q3."
    parser = parser_for([item("G81", 90)])
    period = parser.get_axes.return_value[0]["axes"][0]["periods"][0]
    if conflict == "key":
        period["period_key"] = "2025Q4"
    if conflict == "dates":
        period["start_date"] = "2025-01-01"
    if conflict == "phase":
        period["flags"] = {"actual": True}
    result = await tool(context(parser, question), "read_table", rows=[ROW], periods=[ISO])
    assert bool(result["facts"]) == (not conflict)


@pytest.mark.parametrize("wire", ["native", "json"])
@pytest.mark.parametrize("heading", ["План 2", "План-Север", "План группы"])
async def test_longer_sheet_title_cannot_be_shortened(wire, heading):
    question = f"Выручка на листе {heading} за 2025Q3."
    parser = parser_for([item("D8", 140)])
    parser.obs[0]["source"]["sheet"] = "План"
    parser.rows = [
        dict(parser.rows[0], sheet="План"),
        dict(parser.rows[0], sheet=heading, row_key="x"),
    ]
    args = {"rows": [dict(ROW, sheet="План")], "periods": [ISO], "task": [{"quote": question}]}
    finish = action(wire, "finish", {"parts": [dict(quote=question, missing=True)]}, "done")
    app = application(parser, [action(wire, "read_table", args, "read"), finish], wire)
    result = (await chat(app, question, job="b1")).json()
    assert not result["satisfactory"] and not result["citations"] and not parser.lookups


async def test_empty_row_keeps_the_required_keys_without_creating_values():
    parser = parser_for([])
    result = await tool(
        context(parser, "Выручка"),
        "read_table",
        rows=[dict(ROW, sheet="Другой")],
        periods=[Q],
        task=[dict(quote="Выручка", periods=[Q, "2025Q4"])],
    )
    assert not result["facts"]
    coverage = result["data"]["rows"][0]["coverage"]
    assert coverage["unavailable"] == coverage["expected"] == [Q, "2025Q4"]


async def test_explicit_interval_and_rechecking_a_past_input_via_lineage():
    question = "Покажи выручку."
    parser = parser_for([item("F8", 120), item("Q19", 310, "2025-01-01", "ytd")])
    ctx = context(parser, question)
    interval = {"start_date": "2025-07-01", "end_date": ISO}
    result = await tool(
        ctx, "read_table", rows=[ROW], periods=[Q], task=[dict(quote=question, interval=interval)]
    )
    assert result["status"] == "ok"
    observations = result["data"]["rows"][0]["observations"]
    assert [o["cell"] for o in observations] == ["F8"]
    ref = observations[0]["ref"]
    absolute = await tool(ctx, "compute", operation="absolute", refs=[ref])
    derived = absolute["data"]["ref"]
    ctx.question = "Не используй 2025Q3 как вход."
    for key in (ref, derived):
        denied = await tool(ctx, "compute", operation="absolute", refs=[key])
        assert denied["status"] == "invalid" and not denied["facts"]
    bad = await tool(
        ctx,
        "read_table",
        rows=[dict(ROW, interval=dict(interval, end_date="2024-01-01"))],
        periods=[Q],
    )
    assert bad["status"] == "invalid"


@pytest.mark.parametrize("reverse", [True, False])
async def test_a_common_scenario_does_not_override_a_phase_conflict(reverse):
    parser = parser_for([item("F8", 120), item("P10", 102, phase="actual")])
    parser.rows.append(dict(parser.rows[0], label="Расходы", row_key="expenses"))
    parser.obs[1].update(label="Расходы", row_key="expenses")
    ctx = context(parser, "Сравни показатели.")
    rows = [ROW, dict(ROW, label="Расходы")]
    result = await tool(ctx, "read_table", rows=rows, periods=[Q])
    refs = [r["observations"][0]["ref"] for r in result["data"]["rows"]]
    result = await tool(ctx, "compute", operation="ratio", refs=refs[::-1] if reverse else refs)
    assert result["status"] == "invalid" and not result["facts"]


@pytest.mark.parametrize("wire", ["native", "json"])
@pytest.mark.parametrize(
    "question",
    [
        "Выручка с 01.07.2025 по 30.09.2025.",
        "Show revenue from 2025-07-01 to 2025-09-30.",
    ],
)
@pytest.mark.parametrize("wrong", [True, False])
async def test_two_boundaries_require_one_witness_at_read_and_finish(wire, question, wrong):
    parser = parser_for([item("M37", 170), item("T37", 520, "2025-01-01", "ytd")])
    interval = {"start_date": "2025-01-01" if wrong else "2025-07-01", "end_date": ISO}
    args = dict(rows=[ROW], periods=[Q], task=[dict(quote=question, interval=interval)])

    def finish(messages):
        result = json.loads(messages[-1]["content"])
        assert bool(result["fact_refs"]) == (not wrong)
        part = dict(quote=question, refs=result["fact_refs"], missing=wrong)
        return action(wire, "finish", {"parts": [part]}, "done")

    app = application(parser, [action(wire, "read_table", args, "read"), finish], wire)
    result = (await chat(app, question, job="b1")).json()
    assert result["satisfactory"] == (not wrong)
    assert [c["cell"] for c in result["citations"]] == ([] if wrong else ["M37"])


@pytest.mark.parametrize("structured", [False, True])
@pytest.mark.parametrize(
    "hints", [{"axis_id": "ytd"}, {"interval": {"start_date": "2025-01-01", "end_date": ISO}}]
)
async def test_action_hint_does_not_break_a_tie_between_ytd_and_quarter(hints, structured):
    question = "Выручка за 2025Q3."
    parser = parser_for([item("M37", 170), item("T37", 520, "2025-01-01", "ytd")])
    task = [dict(quote=question, periods=[Q])] if structured else None
    r = await tool(
        context(parser, question), "read_table", rows=[dict(ROW, **hints)], periods=[Q], task=task
    )
    assert r["status"] == "ambiguous" and not r["facts"]


@pytest.mark.parametrize("blank", [True, False])
async def test_sheet_selection_needs_a_sheet_reference_and_all_published_names(blank):
    title = "План" if blank else "Выручка"
    q = "Выручка на листе План 2 за 2025Q3." if blank else "Выручка за 2025Q3."
    parser = parser_for([item("E11", 180)])
    parser.get_summary = AsyncMock(return_value=({"sheets": [title, "План 2"]}, "summary-A"))
    parser.rows[0]["sheet"] = parser.obs[0]["source"]["sheet"] = title
    if not blank:
        parser.rows.append(dict(parser.rows[0], sheet="План 2", row_key="other"))
    result = await tool(
        context(parser, q),
        "read_table",
        rows=[dict(ROW, sheet=title)],
        periods=[ISO],
        task=[dict(quote=q)],
    )
    assert not parser.lookups and not result["facts"]


@pytest.mark.parametrize("bad", ["phase", "sheet", "label", "clarification", None])
async def test_reuse_previous_derived_witness_under_current_subject(bad):
    ctx = context(parser_for([item("B9", 92)]), "Покажи выручку.")
    read = await tool(ctx, "read_table", rows=[ROW], periods=[Q])
    ref = read["data"]["rows"][0]["observations"][0]["ref"]
    calc = await tool(ctx, "compute", operation="absolute", refs=[ref])
    task = dict(quote="Модуль выручки.", label=ROW["label"])
    if bad and bad != "clarification":
        task[bad] = "actual" if bad == "phase" else "Другой"
    ctx.task = {"parts": [task]}
    ctx.question = task["quote"]
    if bad == "clarification":
        ctx.task["parent"] = "prior"
        ctx.question = "Не используй 2025Q3."
    for key in (ref, calc["data"]["ref"]):
        result = await tool(
            ctx, "compute_batch", calculations=[dict(operation="absolute", refs=[key])]
        )
        assert bool(result["facts"]) == (bad is None)


def test_separate_as_of_dates_and_literal_titles_are_not_a_range():
    from finance_context_agent.v2.runtime import Finish
    from finance_context_agent.v2.verify import assert_explicit_period

    question = "«План 2024-01-01» на листе «2022Q3» на 01.07.2025 и 30.09.2025."
    request = Finish(parts=[dict(quote=question, refs=["f"])])
    sources = [
        dict(sheet="2022Q3", label="План 2024-01-01", period_id=p, value="20")
        for p in ["2025-07-01", ISO]
    ]
    assert_explicit_period(request, {"f": {"citations": sources}})
    with pytest.raises(ValueError, match="explicit_date_not_supported"):
        assert_explicit_period(request, {"f": {"citations": sources[1:]}})


@pytest.mark.parametrize(
    "answer,ok",
    [
        ("Свод", True),
        ("План", False),
        ("На листе Свод 2.", False),
        ("На листе Свод-Север.", False),
        ("На листе Свод.", True),
    ],
)
@pytest.mark.parametrize("derived", [False, True])
async def test_old_witness_must_match_bare_reply_to_sheet_clarification(answer, ok, derived):
    ctx = context(parser_for([item("B9", 92)]), "Выручка за 2025Q3.")
    ctx.parser.rows.append(dict(ctx.parser.rows[0], sheet="Свод-Север", row_key="s"))
    ctx.parser.get_summary = AsyncMock(
        return_value=({"sheets": ["Свод", "Свод 2", "Свод-Север"]}, "summary-A")
    )
    ctx.task = {"turn": "one"}
    read = await tool(ctx, "read_table", rows=[ROW], periods=[Q])
    ref = read["data"]["rows"][0]["observations"][0]["ref"]
    if derived:
        ref = (await tool(ctx, "compute", operation="absolute", refs=[ref]))["data"]["ref"]
    ctx.task = {
        "turn": "three",
        "parent": "two",
        "slot": "sheet",
        "parts": [dict(quote="Модуль выручки за 2025Q3.", label=ROW["label"])],
    }
    ctx.question = answer
    result = await tool(ctx, "compute", operation="absolute", refs=[ref])
    assert bool(result["facts"]) == ok


@pytest.mark.parametrize(
    "question,ok",
    [
        ("Модуль выручки. Не используй 2025Q4.", True),
        ("Модуль выручки. Не используй 2025Q3.", False),
        ("Модуль фактической выручки.", False),
        ("Модуль выручки на листе «Кредит».", False),
        ("Модуль строки «Расходы».", False),
    ],
)
async def test_first_action_rechecks_old_reference_without_a_proposed_task(question, ok):
    parser = parser_for([item("D44", 115)])
    parser.rows.append(dict(parser.rows[0], label="Расходы", row_key="other"))
    ctx = context(parser, "Покажи выручку.")
    ctx.task = {"turn": "one"}
    r = await tool(ctx, "read_table", rows=[ROW], periods=[Q])
    ref = r["data"]["rows"][0]["observations"][0]["ref"]
    ctx.task = {"turn": "two"}
    ctx.question = question
    result = await tool(ctx, "compute", operation="absolute", refs=[ref])
    assert bool(result["facts"]) == ok


@pytest.mark.parametrize("key", ["2024Q4", "2024-12-31"])
@pytest.mark.parametrize("restriction", ["Не выводи", "Не используй"])
def test_only_excluded_key_loses_its_year_requirement(key, restriction):
    from finance_context_agent.v2.runtime import Finish
    from finance_context_agent.v2.verify import assert_explicit_period

    q = f"Покажи выручку за {key} и 2025Q1. {restriction} {key}."
    records = {"f": {"citations": [dict(period_id="2025Q1", value="92")]}}
    assert_explicit_period(Finish(parts=[dict(quote=q, refs=["f"])]), records)
    with pytest.raises(ValueError, match="explicit_year_not_supported"):
        assert_explicit_period(
            Finish(parts=[dict(quote=q + " И за 2024 год.", refs=["f"])]), records
        )
