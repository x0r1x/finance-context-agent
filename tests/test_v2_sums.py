"""Sums over actual issued references, including derived and batch inputs."""

import pytest

from tests.test_v2_batch_evidence import evidence_context as evidence_context
from tests.test_v2_data import tool
from tests.test_v2_stage0_scope import END, QUARTER, YTD, cells, observation


def flow(
    label="Поступления",
    cell="E20",
    period="2025Q2",
    value=140,
    start="2025-04-01",
    end="2025-06-30",
    row="b",
):
    return observation(label, cell, period, value, start, end) | {"row_key": row}


def next_quarter(label="Поступления", cell="F20"):
    return flow(label, cell, "2025Q3", 110, "2025-07-01", END)


async def refs(ctx, *items):
    parser = ctx.parser
    parser.rows = list(
        {
            o["row_key"]: dict(
                sheet="Баланс",
                row_key=o["row_key"],
                label=o["label"],
                label_path=[o["label"]],
                axis_ids=["fy"],
            )
            for o in items
        }.values()
    )
    parser.obs = list(items)
    result = []
    for o in items:
        row = dict(sheet="Баланс", label=o["label"])
        if any(
            v is not o and v["row_key"] == o["row_key"] and v["period_id"] == o["period_id"]
            for v in items
        ):
            row["basis"] = YTD if o["timeline"]["start_date"].endswith("01-01") else QUARTER
        read = await tool(ctx, "read_table", rows=[row], periods=[o["period_id"]])
        assert read["status"] == "ok", read["missing"]
        (entry,) = cells(read)
        assert entry["cell"] == o["source"]["cell"]
        result.append(entry["ref"])
    return result


def step(op, *args):
    return dict(operation=op, refs=list(args))


@pytest.mark.parametrize("label", ["Сборы", "Revenue", "Чистый денежный поток", "Cash flow"])
@pytest.mark.parametrize("reverse", [False, True])
async def test_adjacent_flow_with_derived_input(ctx, label, reverse):
    a, b = await refs(ctx, flow(label, "Z44"), next_quarter(label, "G44"))
    args = [b, "@1"] if reverse else ["@1", b]
    batch = await tool(ctx, "compute_batch", calculations=[step("absolute", a), step("sum", *args)])
    assert batch["status"] == "ok"
    assert batch["data"]["steps"][1]["value"] == "250000"
    assert [c["cell"] for c in batch["facts"][1]["citations"]] == (
        ["G44", "Z44"] if reverse else ["Z44", "G44"]
    )


@pytest.mark.parametrize(
    "label",
    [
        "Долг",
        "Дебиторка по продажам",
        "Остаток выручки на начало",
        "Cash flow balance at end",
        "Остаток денежных средств",
        "Изменение остатка",
        "EBITDA margin",
        "Revenue per unit",
        "Показатель",
        "Cash and cash equivalents",
        "Total assets",
    ],
)
async def test_full_dates_do_not_make_a_series_additive(ctx, label):
    a, b = await refs(ctx, flow(label), next_quarter(label))
    for x, y in ((a, b), (b, a)):
        out = await tool(ctx, "compute", **step("sum", x, y))
        assert not out["facts"] and out["missing"] and "ref" not in out["data"]
    batch = await tool(
        ctx,
        "compute_batch",
        calculations=[
            step("absolute", b),
            step("absolute", a),
            step("sum", "@1", "@2"),
        ],
    )
    assert batch["status"] == "partial" and len(batch["facts"]) == 2
    assert "value" not in batch["data"]["steps"][2]


@pytest.mark.parametrize("same_end_key", [False, True])
@pytest.mark.parametrize("reverse", [False, True])
async def test_cumulative_and_quarter_stay_overlapping_after_derivation(ctx, same_end_key, reverse):
    q, y = await refs(
        ctx,
        next_quarter(),
        flow("Поступления", "J20", "2025Q3" if same_end_key else END, 310, "2025-01-01", END),
    )
    if reverse:
        q, y = y, q
    batch = await tool(
        ctx,
        "compute_batch",
        calculations=[
            step("absolute", q),
            step("absolute", y),
            step("sum", "@1", "@2"),
            step("sum", "@3", q),
        ],
    )
    assert batch["status"] == "partial" and len(batch["facts"]) == 2
    first, second, *failed = batch["data"]["steps"]
    assert all("ref" not in item and "value" not in item for item in failed)
    for pair in ((first["ref"], second["ref"]), (first["ref"], y), (q, y)):
        out = await tool(ctx, "compute", **step("sum", *pair))
        assert not out["facts"] and "перекрывающиеся" in out["missing"][0]


@pytest.mark.parametrize(
    "label,other",
    [
        ("Аренда", "Логистика"),
        ("Wages", "Materials"),
        ("Кредиты", "Облигации"),
    ],
)
async def test_distinct_components_once_even_inside_subtotal(ctx, label, other):
    a, b, c = await refs(
        ctx, flow(label), flow(other, "J9", row="other"), flow("Прочие статьи", "M3", row="extra")
    )
    subtotal = await tool(ctx, "compute", **step("sum", b, a))
    assert subtotal["data"]["value"] == "280000"
    ref = subtotal["data"]["ref"]
    batch = await tool(
        ctx,
        "compute_batch",
        calculations=[
            step("absolute", a),
            step("sum", "@1", a),
            step("sum", ref, "@1"),
            step("sum", b, ref),
            step("sum", c, ref),
        ],
    )
    assert batch["status"] == "partial"
    assert [s.get("value") for s in batch["data"]["steps"]] == [
        "140000",
        None,
        None,
        None,
        "420000",
    ]
    assert [c["cell"] for c in batch["facts"][-1]["citations"]] == ["M3", "J9", "E20"]


@pytest.mark.parametrize(
    "second",
    [
        flow("Платежи", "$E$20", row="copy"),
        next_quarter(cell="$E$20"),
        flow("Поступления", "A20", "2025-06-30"),
        flow("Остаток на конец квартала", "E21", row="stock"),
        flow("Cash and cash equivalents", "E21", row="stock"),
        flow("Итого поступления", "E21", row="aggregate"),
        flow("Платежи", "E21", row="other", start=None),
        flow("Поступления", "W20", "FY", start="invalid", end="invalid"),
        flow("Поступления", "W20", "FY", start="2025-12-31", end="2025-07-01"),
    ],
)
async def test_aliases_different_roles_and_missing_dates_do_not_prove_a_sum(ctx, second):
    a, b = await refs(ctx, flow(), second)
    out = await tool(ctx, "compute", **step("sum", a, b))
    assert out["missing"] and not out["facts"]


async def test_period_aliases_preserve_the_same_confirmed_component_interval(ctx):
    a, b, c = await refs(
        ctx,
        flow("Аренда"),
        flow("Доставка", "F4", "2025-06-30", row="d"),
        flow("Охрана", "F8", row="g"),
    )
    for first, second in ((a, b), (b, a)):
        result = await tool(
            ctx, "compute_batch", calculations=[step("sum", first, second), step("sum", "@1", c)]
        )
        assert result["status"] == "ok"
        assert [s["value"] for s in result["data"]["steps"]] == ["280000", "420000"]


async def test_deduplication_cannot_hide_repetition_inside_a_derived_value(ctx):
    a, b, c = await refs(
        ctx, flow("Rent"), flow("Shipping", "F4", row="d"), flow("Maintenance", "F8", row="g")
    )
    result = await tool(
        ctx,
        "compute_batch",
        calculations=[
            step("difference", b, a),
            step("difference", a, "@1"),
            step("absolute", "@2"),
            step("sum", "@3", c),
        ],
    )
    assert [s["status"] for s in result["data"]["steps"]] == ["ok", "ok", "ok", "invalid"]
    assert len(result["facts"]) == 3


@pytest.mark.parametrize("label", ["Выручка от реализации", "Operating profit"])
async def test_only_whole_flows_can_cross_a_year_boundary(ctx, label):
    previous = flow(label, "H20", "2024Q4", 160, "2024-10-01", "2024-12-31")
    first = flow(label, "R20", "2025Q1", 90, "2025-01-01", "2025-03-31")
    ytd = flow(label, "G20", "2025Q2", 130, "2025-01-01", "2025-06-30")
    a, b, c = await refs(ctx, previous, first, ytd)
    assert (await tool(ctx, "compute", **step("sum", a, b)))["data"]["value"] == "250000"
    assert not (await tool(ctx, "compute", **step("sum", a, c)))["facts"]


@pytest.mark.parametrize(
    "conflict",
    [
        {"scenario": "forecast"},
        {"report": "IFRS"},
        {"perimeter": "group"},
        {"unit": {"kind": "money", "currency": "EUR", "scale": "k"}},
    ],
)
async def test_component_alignment_is_still_required(ctx, conflict):
    a, b = await refs(ctx, flow("Rent"), flow("Wages", "E22", row="w") | conflict)
    assert not (await tool(ctx, "compute", **step("sum", a, b)))["facts"]


@pytest.mark.parametrize("operation", ["difference", "sum", "median"])
async def test_lost_interval_is_a_gap_even_through_another_result(ctx, operation):
    a, b = await refs(ctx, flow(), next_quarter())
    batch = await tool(
        ctx,
        "compute_batch",
        calculations=[
            step(operation, a, b),
            step("absolute", "@1"),
            step("sum", "@2"),
            step("sum", "@2", a),
        ],
    )
    assert batch["status"] == "partial"
    assert [s["status"] for s in batch["data"]["steps"]] == ["ok", "ok", "missing", "missing"]
    assert len(batch["facts"]) == 2


@pytest.mark.parametrize(
    "label,question",
    [
        ("Выручка", "Выручка за 2025Q3 не нарастающим итогом."),
        ("Revenue", "Show Revenue for 2025Q3 not YTD."),
    ],
)
async def test_negated_ytd_applies_when_reusing_computed_inputs(ctx, label, question):
    q, y = await refs(
        ctx, next_quarter(label), flow(label, "J20", "2025Q3", 310, "2025-01-01", END)
    )
    prev = await tool(ctx, "compute", **step("absolute", y))
    ctx.question = question
    for ref in (y, prev["data"]["ref"]):
        assert not (await tool(ctx, "compute", **step("sum", ref)))["facts"]
        assert not (await tool(ctx, "compute_batch", calculations=[step("sum", ref)]))["facts"]
    assert (await tool(ctx, "compute", **step("sum", q)))["data"]["value"] == "110000"
