from types import SimpleNamespace

import pytest

from finance_context_agent.v2.tools.data import execute_data


class Parser:
    etag = "summary-A"
    mutate = False
    truncated = False

    def __init__(self):
        self.lookups = 0
        self.rows = [
            dict(row_key="a", label="Долг", sheet="Долг", label_path=["Кредиты"], axis_ids=["fy"]),
            dict(row_key="b", label="Долг", sheet="Баланс", label_path=[], axis_ids=["fy"]),
        ]
        self.obs = []

    async def get_summary(self, job):
        return ({"sheets": ["Долг", "Баланс"]}, self.etag)

    async def list_rows(self, job):
        return self.rows

    async def get_axes(self, job):
        # Individual fixtures use this parser for different years. Publish the
        # keys of the configured series instead of an unrelated fixed calendar.
        keys = sorted({o["period_id"] for o in self.obs}) or ["2025Q3", "2025Q4"]
        return (
            {
                "axes": [
                    {
                        "id": "fy",
                        "sheet": "Баланс",
                        "periods": [{"period_key": k} for k in keys],
                    }
                ]
            },
            "cat-A",
        )

    async def get_observations(self, job, **kwargs):
        self.lookups += 1
        assert 1 <= kwargs["limit"] <= 48
        if self.mutate:
            self.etag = "summary-B"
        return {"observations": self.obs, "truncated": self.truncated}


class Registry:
    async def jobs(self, owner):
        return ["b1"] if owner == "local:1" else []


@pytest.fixture
def ctx():
    return SimpleNamespace(
        parser=Parser(),
        registry=Registry(),
        client="local",
        user_id="1",
        thread_id="conversation",
        job_id="b1",
        state={},
    )


def point(
    period="2025Q3",
    cell="J4",
    value="120",
    status="cached",
    currency="RUB",
    scale="k",
    factor=1000,
    **changes,
):
    return dict(
        row_key="b",
        label="Долг",
        period_id=period,
        value=value,
        value_status=status,
        scale_factor=factor,
        unit={"kind": "money", "currency": currency, "scale": scale},
        source={"sheet": "Баланс", "cell": cell},
        timeline={"axis_id": "fy"},
        scenario="actual",
        formula={},
        **changes,
    )


async def tool(ctx, name, **args):
    result = await execute_data(name, args, ctx)
    if result.get("state") is not None:
        ctx.state = result["state"]
    return result


async def find(ctx):
    res = await tool(ctx, "find_rows", query="Долг", sheet="Баланс")
    assert res["status"] == "ok"
    return res["data"]["rows"][0]["ref"]


async def read(ctx, row_ref, **kw):
    return await tool(ctx, "read_series", row_ref=row_ref, **kw)


@pytest.mark.asyncio
async def test_same_label_requires_disambiguation_and_scope_filters_before_limit(ctx):
    res = await tool(ctx, "find_rows", query="Долг", limit=1)
    assert res["status"] == "ambiguous"
    row = await find(ctx)
    ctx.parser.obs = [point()]
    result = await read(ctx, row, periods=["2025Q3"], scenario="actual")
    assert result["status"] == "ok"
    c = result["facts"][0]["citations"][0]
    assert (c["job_id"], c["snapshot"], c["sheet"], c["cell"], c["period_id"]) == (
        "b1",
        "summary-A",
        "Баланс",
        "J4",
        "2025Q3",
    )


@pytest.mark.asyncio
async def test_wrong_sheet_period_axis_scenario_stale_and_denied_return_no_values(ctx):
    row = await find(ctx)
    for wrong in [
        point(period="2025Q4"),
        point() | {"source": {"sheet": "Долг", "cell": "J4"}},
        point() | {"timeline": {"axis_id": "wrong"}},
        point() | {"scenario": "plan"},
    ]:
        ctx.parser.obs = [wrong]
        res = await read(ctx, row, periods=["2025Q3"], scenario="actual")
        assert res["status"] != "ok" and not res["facts"]
    ctx.parser.obs = [point()]
    ctx.parser.mutate = True
    res = await read(ctx, row, periods=["2025Q3"])
    assert res["status"] == "unavailable" and not res["facts"]
    calls = ctx.parser.lookups
    ctx.user_id = "2"
    assert not (await read(ctx, row, periods=["2025Q3"]))["facts"]
    assert ctx.parser.lookups == calls


@pytest.mark.asyncio
async def test_overview_keeps_sections_with_their_own_sheets(ctx):
    res = await tool(ctx, "book_overview")
    assert "Кредиты" not in str([x for x in res["data"]["sections"] if x["sheet"] == "Баланс"])
    assert not any(c.get("value") for f in res["facts"] for c in f["citations"])


@pytest.mark.asyncio
async def test_empty_and_explicit_zero_and_evidence_from_other_book(ctx):
    row = await find(ctx)
    ctx.parser.obs = [
        point(value="0", status="zero_explicit"),
        point(period="2025Q4", cell="K4", value=None, status="empty"),
    ]
    res = await read(ctx, row, periods=["2025Q3", "2025Q4"])
    assert res["status"] == "partial"
    assert len(res["data"]["observations"]) == 1
    obs = res["data"]["observations"][0]["ref"]
    abs_ = await tool(ctx, "compute", operation="absolute", refs=[obs])
    assert abs_["data"]["value"] == "0"
    ctx.job_id = "different"
    assert not (await tool(ctx, "compute", operation="absolute", refs=[obs]))["facts"]


@pytest.mark.asyncio
async def test_incompatible_money_and_unknown_scale_do_not_enter_arithmetic(ctx):
    row = await find(ctx)
    ctx.parser.obs = [point(), point(period="2025Q4", cell="K4", currency="USD")]
    res = await read(ctx, row, periods=["2025Q3", "2025Q4"])
    refs = [q["ref"] for q in res["data"]["observations"]]
    assert len(refs) == 2
    assert not (await tool(ctx, "compute", operation="change_pct", refs=refs))["facts"]
    ctx.parser.obs = [point(scale=None, factor=None)]
    res = await read(ctx, row, periods=["2025Q3"])
    ref = res["data"]["observations"][0]["ref"]
    assert not (await tool(ctx, "compute", operation="absolute", refs=[ref]))["facts"]


@pytest.mark.asyncio
async def test_scales_order_and_zero_denominator(ctx):
    row = await find(ctx)
    ctx.parser.obs = [
        point(value="1500"),
        point(period="2025Q4", cell="K4", value="3", scale="m", factor=1_000_000),
    ]
    res = await read(ctx, row, periods=["2025Q3", "2025Q4"])
    refs = [q["ref"] for q in res["data"]["observations"]]
    assert (await tool(ctx, "compute", operation="change_pct", refs=refs))["data"]["value"] == "100"
    rev = await tool(ctx, "compute", operation="change_pct", refs=refs[::-1])
    assert rev["data"]["value"] == "-50"
    assert {q["cell"] for q in rev["facts"][0]["citations"]} == {"J4", "K4"}
    ctx.parser.obs = [point(value="0", status="zero_explicit")]
    res = await read(ctx, row, periods=["2025Q3"])
    zero = res["data"]["observations"][0]["ref"]
    assert not (await tool(ctx, "compute", operation="ratio", refs=[refs[1], zero]))["facts"]


@pytest.mark.asyncio
async def test_truncated_or_duplicate_cannot_certify_unique_value(ctx):
    row = await find(ctx)
    ctx.parser.obs = [point(), point(cell="J5", value="130")]
    res = await read(ctx, row, periods=["2025Q3"])
    assert res["status"] == "ambiguous" and not res["facts"]
    ctx.parser.obs = [point()]
    ctx.parser.truncated = True
    res = await read(ctx, row, periods=["2025Q3"])
    assert res["status"] != "ok" and not res["facts"]


@pytest.mark.asyncio
async def test_mismatched_accumulation_is_not_a_quarter(ctx):
    row = await find(ctx)
    ctx.parser.obs = [
        point()
        | {"timeline": {"axis_id": "fy", "start_date": "2025-01-01", "end_date": "2025-09-30"}}
    ]
    assert (await read(ctx, row, periods=["2025Q3"], basis="standalone_quarter"))["facts"] == []
    assert (await read(ctx, row, periods=["2025Q3"], basis="year_to_date"))["status"] == "ok"


@pytest.mark.asyncio
async def test_explicit_q3_and_fact_cannot_be_silently_ignored(ctx):
    ctx.question = "Покажи фактический долг за 2025Q3."
    row = await find(ctx)
    ctx.parser.obs = [point(period="2025Q4", cell="K4")]
    assert not (await read(ctx, row, periods=["2025Q4"]))["facts"]
    ctx.parser.obs = [point() | {"scenario": "forecast"}]
    assert not (await read(ctx, row, periods=["2025Q3"]))["facts"]


@pytest.mark.asyncio
async def test_literal_threshold_is_verbatim_from_question_with_compared_units(ctx):
    row = await find(ctx)
    ctx.parser.obs = [
        point(value="1500"),
        point(period="2025Q4", cell="K4", value="3", scale="m", factor=1_000_000),
    ]
    ctx.question = "В каких кварталах долг строго выше 2 млн руб.?"
    res = await read(ctx, row, periods=["2025Q3", "2025Q4"])
    refs = [q["ref"] for q in res["data"]["observations"]]
    good = await tool(
        ctx, "compute", operation="filter", refs=refs, threshold_quote="2 млн руб.", comparison="gt"
    )
    assert [x["period_id"] for x in good["data"]["selected"]] == ["2025Q4"]
    wrong = await tool(
        ctx, "compute", operation="filter", refs=refs, threshold_quote="1 млн руб.", comparison="gt"
    )
    assert not wrong["facts"]
    ctx.question = "В каких кварталах долг выше 2 млн USD?"
    wrong_unit = await tool(
        ctx, "compute", operation="filter", refs=refs, threshold_quote="2 млн USD", comparison="gt"
    )
    assert not wrong_unit["facts"]


@pytest.mark.asyncio
async def test_compare_composed_expression_preserves_lineage(ctx):
    row = await find(ctx)
    ctx.parser.obs = [point(value="3"), point(period="2025Q4", cell="K4", value="6")]
    refs_ = (await read(ctx, row, periods=["2025Q3", "2025Q4"]))["data"]["observations"]
    a, b = [x["ref"] for x in refs_]
    ratio = await tool(ctx, "compute", operation="ratio", refs=[b, a])
    abs_ = await tool(ctx, "compute", operation="absolute", refs=[ratio["data"]["ref"]])
    assert abs_["data"]["value"] == "2"
    assert {c["cell"] for c in abs_["facts"][0]["citations"]} == {"J4", "K4"}


@pytest.mark.asyncio
async def test_formula_is_direct_reference_not_executed_branch(ctx):
    row = await find(ctx)
    p = point() | {
        "formula": {
            "text": "=IF(A1,B1,C1)",
            "precedents_total": 3,
            "precedents": [{"cell": "Баланс!A1", "depth": 1}],
        }
    }
    ctx.parser.obs = [p]
    ref = (await read(ctx, row, periods=["2025Q3"]))["data"]["observations"][0]["ref"]
    f = await tool(ctx, "inspect_formula", observation_ref=ref)
    assert f["status"] == "partial"
    assert f["data"]["addresses"] == ["Баланс!A1"]
    assert "не устанавливает" in f["facts"][0]["text"]


@pytest.mark.asyncio
async def test_trace_direction_is_not_interchangeable(ctx):
    async def trace(job, origin, *, direction, depth):
        assert (origin, direction, depth) == ("Баланс!J4", "dependents", 1)
        return {
            "origin": origin,
            "direction": direction,
            "depth": 1,
            "nodes": [
                {"node_id": origin, "depth": 0},
                {"node_id": "Итоги!G4", "sheet": "Итоги", "addr": "G4", "depth": 1},
                {"node_id": "Баланс!F4", "sheet": "Баланс", "addr": "F4", "depth": 1},
            ],
            "edges": [
                {"source": "Итоги!G4", "target": origin},
                {"source": origin, "target": "Баланс!F4"},
            ],
        }

    ctx.parser.trace = trace
    row = await find(ctx)
    ctx.parser.obs = [point()]
    obs = (await read(ctx, row, periods=["2025Q3"]))["data"]["observations"][0]["ref"]
    r = await tool(ctx, "inspect_formula", observation_ref=obs, view="dependents")
    assert r["data"]["addresses"] == ["Итоги!G4"]
    assert r["facts"][0]["citations"][1]["sheet"] == "Итоги"


@pytest.mark.asyncio
async def test_ambiguous_lookup_does_not_inherit_previous_sheet_permission(ctx):
    await find(ctx)
    r = await tool(ctx, "find_rows", query="Долг")
    candidate = next(x for x in r["data"]["rows"] if x["sheet"] == "Баланс")
    assert not candidate["selectable"]
    ctx.parser.obs = [point()]
    attempt = await read(ctx, candidate["ref"], periods=["2025Q3"])
    assert not attempt["facts"]


@pytest.mark.asyncio
async def test_shorter_numeric_fragment_is_not_an_exact_tranche(ctx):
    ctx.parser.rows = [ctx.parser.rows[1] | {"label": "Транш 2412"}]
    r = await tool(ctx, "find_rows", query="Транш 241")
    assert not r["data"]["rows"] or not r["data"]["rows"][0]["selectable"]


@pytest.mark.asyncio
async def test_wrong_units_not_rendered_when_user_requested_conversion(ctx):
    row = await find(ctx)
    ctx.question = "Покажи долг в млн рублей"
    ctx.parser.obs = [point(currency="USD")]
    assert not (await read(ctx, row, periods=["2025Q3"]))["facts"]
    ctx.parser.obs = [point(value="1200")]
    r = await read(ctx, row, periods=["2025Q3"])
    assert r["status"] == "ok" and "1.2 млн RUB" in r["facts"][0]["text"]


@pytest.mark.asyncio
async def test_no_overlapped_accumulations_or_conflicting_units(ctx):
    row = await find(ctx)
    ctx.parser.obs = [
        point()
        | {"timeline": {"axis_id": "fy", "start_date": "2025-01-01", "end_date": "2025-09-30"}},
        point(period="2025Q4", cell="K4")
        | {"timeline": {"axis_id": "fy", "start_date": "2025-01-01", "end_date": "2025-12-31"}},
    ]
    out = await read(ctx, row, periods=["2025Q3", "2025Q4"])
    refs = [r["ref"] for r in out["data"]["observations"]]
    assert not (await tool(ctx, "compute", operation="sum", refs=refs))["facts"]
    ctx.parser.obs = [point() | {"unit": {"kind": "rate", "currency": "RUB", "scale": "k"}}]
    out = await read(ctx, row, periods=["2025Q3"])
    ref = out["data"]["observations"][0]["ref"]
    assert not (await tool(ctx, "compute", operation="absolute", refs=[ref]))["facts"]


@pytest.mark.asyncio
async def test_explicit_strict_threshold_cannot_be_inverted(ctx):
    row = await find(ctx)
    ctx.parser.obs = [point()]
    ctx.question = "В каких кварталах долг выше 100 тыс. руб.?"
    out = await read(ctx, row, periods=["2025Q3"])
    ref = out["data"]["observations"][0]["ref"]
    for cmp in ("lt", "ge"):
        assert not (
            await tool(
                ctx,
                "compute",
                operation="filter",
                refs=[ref],
                threshold_quote="100 тыс. руб.",
                comparison=cmp,
            )
        )["facts"]


@pytest.mark.asyncio
async def test_formula_does_not_silently_assign_unqualified_input_to_same_sheet(ctx):
    row = await find(ctx)
    ctx.parser.obs = [
        point()
        | {
            "formula": {
                "text": "=Другой!A1",
                "precedents_total": 1,
                "precedents": [{"cell": "A1", "depth": 1}],
            }
        }
    ]
    obs = (await read(ctx, row, periods=["2025Q3"]))["data"]["observations"][0]["ref"]
    f = await tool(ctx, "inspect_formula", observation_ref=obs)
    assert (
        f["status"] == "partial" and "Лист входной ячейки не подтверждён" in f["facts"][0]["text"]
    )
