"""Sums over actual issued references, including derived and batch inputs."""

import pytest

from tests.test_v2_batch_evidence import evidence_context as evidence_context
from tests.test_v2_data import tool
from tests.test_v2_stage0_scope import END, QUARTER, YTD, ask, cells, observation, read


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
                label_path=[*o.get("sections", []), o["label"]],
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


@pytest.mark.parametrize(
    "label",
    [
        "Сборы",
        "Revenue",
        "Чистый денежный поток",
        "Cash flow",
        "Операционные расходы",
        "Operating expenses",
        "Выручка от продажи товаров",
        "Net sales",
    ],
)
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


@pytest.mark.parametrize("wire", ["native", "json"])
async def test_intermediate_answers_cannot_complete_a_failed_sum(wire):
    def batch(table):
        a, b = (item["ref"] for item in cells(table))
        return "compute_batch", {
            "calculations": [
                step("absolute", a),
                step("absolute", b),
                step("absolute", "@2"),
                step("sum", "@3", "@1"),
            ]
        }

    response, (_, result) = await ask(
        wire,
        "Сложи поступления без двойного учёта.",
        [next_quarter(), flow("Поступления", "J20", "2025Q3", 310, "2025-01-01", END)],
        read("Поступления", ["2025Q3"], YTD, QUARTER),
        batch,
    )
    assert result["status"] == "partial" and len(result["fact_refs"]) == 3
    assert not response["satisfactory"] and "v2:partial_source" in response["gaps"]
    assert "420000" not in response["choices"][0]["message"]["content"]


async def test_failed_sum_leaves_unrelated_batch_results_complete(ctx):
    first, second, other = await refs(
        ctx, flow(), next_quarter(), flow("Платежи", "J20", row="payments")
    )
    result = await tool(
        ctx,
        "compute_batch",
        calculations=[
            step("absolute", first),
            step("absolute", other),
            step("absolute", "@1"),
            step("sum", first, "@3"),
            step("sum", first, second),
        ],
    )
    assert [f["partial"] for f in result["facts"]] == [True, False, True, False]
    assert [s.get("value") for s in result["data"]["steps"]] == [
        "140000",
        "140000",
        "140000",
        None,
        "250000",
    ]


@pytest.mark.parametrize(
    "label,other,extra",
    [
        ("Аренда", "Логистика", "Охрана"),
        ("Wages", "Materials", "Rent"),
        ("Кредиты", "Облигации", "Займы"),
        ("Остаток кредита на конец", "Остаток на конец по займам", "Остаток на конец по лизингу"),
        ("Closing cash balance", "Closing securities balance", "Closing loan balance"),
    ],
)
async def test_distinct_components_once_even_inside_subtotal(ctx, label, other, extra):
    a, b, c = await refs(
        ctx, flow(label), flow(other, "J9", row="other"), flow(extra, "M3", row="extra")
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
    "left,right,sections",
    [
        ("Кредиты", "Выручка", ("", "")),
        ("Loans outstanding", "Revenue", ("", "")),
        ("Остаток денежных средств на начало", "Остаток денег на конец", ("", "")),
        ("Opening balance", "Closing balance", ("", "")),
        ("Остаток на конец", "Выручка", ("Остатки и обороты", "Остатки и обороты")),
        ("Выручка за квартал", "Выручка нарастающим итогом", ("", "")),
        ("Quarterly Revenue", "Revenue YTD", ("", "")),
        ("Выручка", "Продажи", ("За квартал", "Нарастающим итогом")),
        ("Revenue", "Sales", ("Quarterly", "YTD")),
        ("Выручка за квартал", "Выручка (нарастающий итог)", ("", "")),
        ("Поступления", "Продажи", ("За квартал", "Накопленным итогом")),
        ("Quarterly Revenue", "Cumulative revenue", ("", "")),
        ("Входящее сальдо", "Исходящее сальдо", ("", "")),
        ("Balance brought forward", "Balance carried forward", ("", "")),
        ("Остаток на 01.04.2025", "Остаток на 30.06.2025", ("", "")),
        ("Balance as of 2025-04-01", "Balance as of 2025-06-30", ("", "")),
        ("Займы на 30.06.2025", "Займы на 2025-06-30", ("", "")),
        ("Debt as of 2025-06-30", "Debt as of 30.06.2025", ("", "")),
        ("Облигации на 31.06.2025", "Займы на 31.06.2025", ("", "")),
        ("Поступления за квартал", "Поступления за 9 месяцев", ("", "")),
        ("Quarterly receipts", "Receipts for nine months", ("", "")),
        ("Выручка", "Поступления", ("За квартал", "9 мес.")),
        ("Revenue", "Sales", ("Quarterly", "9M")),
    ],
)
async def test_shared_column_does_not_cancel_conflicting_roles(ctx, left, right, sections):
    a, b = await refs(
        ctx,
        flow(left) | {"sections": [sections[0]]},
        flow(right, "Q2", row="other") | {"sections": [sections[1]]},
    )
    for first, second in ((a, b), (b, a)):
        out = await tool(ctx, "compute", **step("sum", first, second))
        assert not out["facts"] and out["missing"]


@pytest.mark.parametrize(
    "section",
    [
        "Нарастающий итог",
        "нараст. итог",
        "Накопление",
        "Cumulative",
        "9 months",
    ],
)
async def test_adjacent_dates_do_not_override_conflicting_section(ctx, section):
    first, second = await refs(
        ctx, flow() | {"sections": [section]}, next_quarter() | {"sections": [section]}
    )
    result = await tool(
        ctx,
        "compute_batch",
        calculations=[
            step("absolute", second),
            step("sum", "@1", first),
        ],
    )
    assert result["status"] == "partial" and "value" not in result["data"]["steps"][1]


@pytest.mark.parametrize(
    "left,right",
    [
        ("Остаток по кредитам на 30.06.2025", "Остаток по облигациям на 2025-06-30"),
        ("Closing cash balance", "Securities balance as of 2025-06-30"),
        ("Поставки за 3 мес.", "Охрана за три месяца"),
        ("Freight for three months", "Insurance 3M"),
    ],
)
async def test_independent_articles_on_the_same_confirmed_date_or_term(ctx, left, right):
    a, b = await refs(ctx, flow(left), flow(right, "X12", row="other"))
    out = await tool(ctx, "compute", **step("sum", b, a))
    assert out["data"]["value"] == "280000"
    assert [c["label"] for c in out["facts"][0]["citations"]] == [right, left]


@pytest.mark.parametrize(
    "label,alternate",
    [
        ("Выручка за квартал", "Выручка нарастающим итогом"),
        ("Quarterly revenue", "Revenue YTD"),
    ],
)
async def test_identical_quarter_and_ytd_are_not_independent_in_q1(ctx, label, alternate):
    first = flow(label, "G41", "2025Q1", 110, "2025-01-01", "2025-03-31")
    second = flow(alternate, "D18", "2025Q1", 110, "2025-01-01", "2025-03-31", row="other")
    a, b = await refs(ctx, first, second)
    assert not (await tool(ctx, "compute", **step("sum", a, b)))["facts"]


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
    ref = result["data"]["steps"][2]["ref"]
    ctx.state["data_v2"]["obs"][ref].pop("reused_source")  # retained pre-2b evidence
    replay = await tool(
        ctx,
        "compute_batch",
        calculations=[
            step("sum", ref, c),
            step("absolute", ref),
            step("sum", "@2", c),
        ],
    )
    assert [s["status"] for s in replay["data"]["steps"]] == ["invalid", "ok", "invalid"]


@pytest.mark.parametrize("label", ["Выручка от реализации", "Operating profit"])
async def test_flows_can_cross_a_year_boundary(ctx, label):
    previous = flow(label, "H20", "2024Q4", 160, "2024-10-01", "2024-12-31")
    first = flow(label, "R20", "2025Q1", 90, "2025-01-01", "2025-03-31")
    a, b = await refs(ctx, previous, first)
    assert (await tool(ctx, "compute", **step("sum", a, b)))["data"]["value"] == "250000"


@pytest.mark.parametrize("label", ["Продажи", "Sales"])
async def test_year_total_from_disjoint_ytd_and_quarters(ctx, label):
    first_half = flow(label, "G20", "2025Q2", 240, "2025-01-01", "2025-06-30")
    third = flow(label, "M20", "2025Q3", 150, "2025-07-01", END)
    ytd = flow(label, "D20", "2025Q3", 390, "2025-01-01", END)
    last = flow(label, "S20", "2025Q4", 210, "2025-10-01", "2025-12-31")
    a, b, c, d = await refs(ctx, first_half, third, ytd, last)
    for args in ((a, b, d), (d, c)):
        out = await tool(ctx, "compute", **step("sum", *args))
        assert out["data"]["value"] == "600000"
    assert not (await tool(ctx, "compute", **step("sum", b, c, d)))["facts"]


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
