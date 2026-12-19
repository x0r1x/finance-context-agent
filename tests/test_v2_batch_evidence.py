"""Model-independent evidence tool controls, using only the public parser protocol.

The fixture names, sections, periods, values and formula controls are synthetic.
"""

from decimal import Decimal
from types import SimpleNamespace

import pytest

from finance_context_agent.v2.tools.data_contract import Gap
from finance_context_agent.v2.tools.question_scope import guard_observation, threshold_from_text
from tests.test_v2_data import Parser, Registry, point, tool

ROW = {"sheet": "Баланс", "label": "Долг"}
PERIODS = ["2021", "2022", "2023"]


@pytest.fixture(name="ctx")
def evidence_context():
    return SimpleNamespace(
        parser=Parser(),
        registry=Registry(),
        client="local",
        user_id="1",
        thread_id="evidence-suite",
        job_id="b1",
        state={},
    )


async def table(c, rows, periods):
    return await tool(c, "read_table", rows=rows, periods=periods)


def pts():
    return [
        point(period=p, cell=cell, value=v)
        | {"timeline": {"axis_id": "fy", "start_date": p + "-01-01", "end_date": p + "-12-31"}}
        for p, cell, v in zip(PERIODS, ["D5", "E5", "F5"], ["11", "24", "40"], strict=True)
    ]


@pytest.mark.asyncio
async def test_exact_scope_and_partial_batch(ctx):
    ctx.parser.rows[1]["label_path"] = ["Первый"]
    other = {**ctx.parser.rows[1], "row_key": "c", "label_path": ["Второй"]}
    ctx.parser.rows.append(other)
    ctx.parser.obs = pts() + [point(period="2021", value="9999", cell="D17") | {"row_key": "c"}]
    neutral = await table(ctx, [ROW], ["2021"])
    assert neutral["status"] == "ambiguous" and not neutral["facts"]
    result = await table(ctx, [ROW | {"section": "Первый"}, ROW | {"section": "Иной"}], PERIODS)
    assert result["status"] == "partial"
    assert [c["cell"] for f in result["facts"] for c in f["citations"]] == ["D5", "E5", "F5"]
    assert not (await table(ctx, [ROW | {"section": "Первы"}], PERIODS))["facts"]
    assert not (await table(ctx, [ROW | {"sheet": "Иной"}], PERIODS))["facts"]
    assert not (await table(ctx, [ROW] * 5, ["2021", "2022", "2023", "2024", "2025"]))["facts"]
    assert not (await table(ctx, [ROW], ["2021", "2021"]))["facts"]
    ctx.parser.mutate = True
    assert not (await table(ctx, [ROW | {"section": "Первый"}], ["2021"]))["facts"]


@pytest.mark.asyncio
async def test_chained_typed_intervals_and_median(ctx):
    ctx.parser.obs = pts()
    data = await table(ctx, [ROW], PERIODS)
    a, b, c = [obs["ref"] for obs in data["data"]["rows"][0]["observations"]]
    steps = [
        {"operation": "difference", "refs": [b, a]},
        {"operation": "difference", "refs": [c, b]},
        {"operation": "maximum", "refs": ["@1", "@2"]},
        {"operation": "median", "refs": ["@2", "@1"]},
        {"operation": "absolute", "refs": ["@12"]},
    ]
    result = await tool(ctx, "compute_batch", calculations=steps)
    assert result["status"] == "partial"
    steps = result["data"]["steps"]
    assert [x.get("value") for x in steps] == ["13000", "16000", None, "14500", None]
    assert steps[2]["selected"] == [
        {"ref": steps[1]["ref"], "period_id": "2023 → 2022", "value": "16000"}
    ]
    assert {c["cell"] for c in result["facts"][2]["citations"]} == {"D5", "E5", "F5"}
    assert not (
        await tool(ctx, "compute_batch", calculations=[{"operation": "ratio", "refs": [a, "@1"]}])
    )["facts"]


@pytest.mark.asyncio
async def test_mixed_units_scenario_unsafe_even_in_batch(ctx):
    ctx.parser.obs = pts()
    ctx.parser.obs[1]["unit"]["currency"] = "EUR"
    ctx.parser.obs[2]["scenario"] = "plan"
    result = await table(ctx, [ROW], PERIODS)
    a, b, c = [obs["ref"] for obs in result["data"]["rows"][0]["observations"]]
    out = await tool(
        ctx,
        "compute_batch",
        calculations=[
            {"operation": "difference", "refs": [a, b]},
            {"operation": "ratio", "refs": [a, c]},
            {"operation": "absolute", "refs": ["@1"]},
        ],
    )
    assert not out["facts"] and all(s["status"] == "invalid" for s in out["data"]["steps"])
    ctx.parser.obs[0]["scale_factor"] = None
    result = await table(ctx, [ROW], ["2021"])
    bad = result["data"]["rows"][0]["observations"][0]["ref"]
    assert not (await tool(ctx, "compute", operation="absolute", refs=[bad]))["facts"]


@pytest.mark.asyncio
async def test_requested_scaled_output_is_not_fx(ctx):
    ctx.parser.obs = pts()
    ctx.question = "Покажи результат в миллионах рублей со знаком до трех знаков"
    r = await table(ctx, [ROW], PERIODS[:2])
    refs = [o["ref"] for o in r["data"]["rows"][0]["observations"]]
    result = await tool(ctx, "compute", operation="difference", refs=refs[::-1])
    assert result["data"]["value"] == "13000" and "+0,013 млн RUB" in result["facts"][0]["text"]
    ctx.question = "Выведи в миллионах USD"
    assert not (await tool(ctx, "compute", operation="difference", refs=refs[::-1]))["facts"]


@pytest.mark.asyncio
async def test_formula_zero_literal_zero_and_missing_cache_are_distinct(ctx):
    ctx.parser.obs = [
        point(value="0", status="zero_explicit"),
        point(period="2025Q4", cell="K4", value=None, status="empty"),
    ]
    r = await table(ctx, [ROW], ["2025Q3", "2025Q4"])
    rr = r["data"]["rows"][0]
    assert rr["unavailable"][0]["value_status"] == "empty"
    assert len(rr["observations"]) == 1
    ref = rr["observations"][0]["ref"]
    node = {
        "node_id": "Баланс!J4",
        "depth": 0,
        "addr": "J4",
        "sheet": "Баланс",
        "row_key": "b",
        "period_id": "2025Q3",
        "node_type": "input",
        "cached_value": "0",
        "formula": None,
    }
    nodes = [node]

    async def trace(job, origin, *, direction, depth):
        assert (job, origin, direction, depth) == ("b1", "Баланс!J4", "precedents", 1)
        return dict(origin=origin, direction=direction, depth=depth, nodes=nodes, edges=[])

    ctx.parser.trace = trace

    async def assert_kind():
        return await tool(ctx, "inspect_cell_kind", observation_ref=ref)

    assert (await assert_kind())["data"]["cell_kind"] == "literal"
    nodes[:] = [
        node | {"node_type": "calculated", "formula": "=D8-D8"},
        {"node_id": "Баланс!D8", "depth": 1},
    ]
    out = await assert_kind()
    assert out["data"]["cell_kind"] == "formula" and out["data"]["formula"] == "=D8-D8"
    for corrupt in [
        {"cached_value": None},
        {"cached_value": "1"},
        {"period_id": "2025Q4"},
        {"addr": "D9"},
        {"node_type": "calculated", "formula": None},
        {"row_key": "c"},
    ]:
        nodes[:] = [node | corrupt]
        assert not (await assert_kind())["facts"]


def test_scoped_threshold_delimiters_and_ellipsis():
    d = ("money", "RUB")
    assert threshold_from_text(
        "1,25 млн руб.", "выше 1,25 млн руб., и покажи источник", d
    ) == Decimal(1250000)
    assert threshold_from_text("2 млрд", "сумма от 2 млрд до 3 млрд рублей.", d) == Decimal(
        2000000000
    )
    for quote, text in [
        ("25 млн руб.", "1,25 млн руб."),
        ("2 млрд", "больше 2 млрд USD"),
        ("2 млн", "больше 2 млн; баланс на 7 млн рублей"),
        ("2 млн руб.", "больше 12 млн руб."),
    ]:
        with pytest.raises(Gap):
            threshold_from_text(quote, text, d)


def test_actual_row_wording_vs_explicit_scenario():
    c = {"period_id": "2025", "timeline": {}, "scenario": None}
    assert guard_observation("Проверь фактическую строку в книге", c)
    for q in ["Дай фактические значения", "Только факт, не прогноз"]:
        assert not guard_observation(q, c)
        assert not guard_observation(q, c | {"scenario": "forecast"})
        assert guard_observation(q, c | {"scenario": "actual"})
    assert not guard_observation("Не прогноз", c)
