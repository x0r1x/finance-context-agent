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
    parser = Parser()
    # This baseline fixture needs one visible debt row; ambiguity tests add peers.
    parser.rows = [parser.rows[1]]
    return SimpleNamespace(
        parser=parser,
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
    ctx.parser.rows[0]["label_path"] = ["Первый"]
    other = {**ctx.parser.rows[0], "row_key": "c", "label_path": ["Второй"]}
    ctx.parser.rows.append(other)
    ctx.parser.obs = pts() + [point(period="2021", value="9999", cell="D17") | {"row_key": "c"}]
    neutral = await table(ctx, [ROW], ["2021"])
    assert neutral["status"] == "ambiguous" and not neutral["facts"]
    result = await table(ctx, [ROW | {"section": "Первый"}, ROW | {"section": "Иной"}], PERIODS)
    assert result["status"] == "partial"
    assert result["missing"] and all(f.get("partial") is False for f in result["facts"])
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
    assert result["missing"] and all(f.get("partial") is False for f in result["facts"])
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


@pytest.mark.asyncio
@pytest.mark.parametrize("path", ["compute", "compute_batch"])
@pytest.mark.parametrize(
    ("words", "expected", "periods"),
    [
        ("не больше", "le", ["2021", "2022"]),
        ("не меньше", "ge", ["2022", "2023"]),
        ("не был выше", "le", ["2021", "2022"]),
        ("больше", "gt", ["2023"]),
        ("меньше", "lt", ["2021"]),
        ("не меньше и не больше", None, []),
        ("не вовсе больше", None, []),
        ("!=", None, []),
        ("не равен", None, []),
        ("at most", "le", ["2021", "2022"]),
        ("≤", "le", ["2021", "2022"]),
    ],
)
async def test_operator_is_grounded_without_reversing_negation(ctx, path, words, expected, periods):
    ctx.parser.obs = pts()
    ctx.question = f"В какие годы долг {words} 24 тыс. рублей?"
    data = await table(ctx, [ROW], PERIODS)
    refs = [obs["ref"] for obs in data["data"]["rows"][0]["observations"]]
    for op in ("le", "ge", "lt", "gt", "eq"):
        step = {
            "operation": "filter",
            "comparison": op,
            "refs": refs,
            "threshold_quote": "24 тыс. рублей",
        }
        out = await tool(
            ctx, path, **({"calculations": [step]} if path == "compute_batch" else step)
        )
        if op == expected:
            result = out["data"]["steps"][0] if path == "compute_batch" else out["data"]
            assert [s["period_id"] for s in result["selected"]] == periods
        else:
            assert out["status"] != "ok" and not out["facts"]


@pytest.mark.asyncio
async def test_named_equality_boundary_and_lender_confusion(ctx):
    ctx.parser.obs = pts()
    data = await table(ctx, [ROW], PERIODS)
    refs = [obs["ref"] for obs in data["data"]["rows"][0]["observations"]]

    async def check(q, quote, op):
        ctx.question = q
        return await tool(
            ctx, "compute", operation="filter", comparison=op, refs=refs, threshold_quote=quote
        )

    q = "«Долг» не больше 24 тыс. рублей, а «Чистый долг» больше 11 тыс. рублей."
    assert (await check(q, "24 тыс. рублей", "le"))["status"] == "ok"
    assert not (await check(q, "11 тыс. рублей", "gt"))["facts"]
    # Even with no comma the earlier subject cannot authorize the second comparison.
    assert not (await check(q.replace(", а", " и"), "11 тыс. рублей", "gt"))["facts"]
    # Repeated threshold with different inclusive direction is ambiguous.
    assert not (await check(q.replace("11 тыс.", "24 тыс."), "24 тыс. рублей", "le"))["facts"]
    ctx.question = q
    # Substitution of a real cell with the same amount must not bypass the user's comparator.
    assert not (
        await tool(
            ctx, "compute", operation="filter", comparison="gt", refs=refs, threshold_ref=refs[1]
        )
    )["facts"]


@pytest.mark.asyncio
async def test_explicit_cell_as_threshold_remains_scoped(ctx):
    ctx.parser.obs = pts()
    refs = [o["ref"] for o in (await table(ctx, [ROW], PERIODS))["data"]["rows"][0]["observations"]]
    ctx.question = "Где долг не больше Баланс!E5?"
    for op in ("gt", "le"):
        r = await tool(
            ctx, "compute", refs=refs, operation="filter", comparison=op, threshold_ref=refs[1]
        )
        assert bool(r["facts"]) == (op == "le")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("phrase", "quote", "op", "indices"),
    [
        ("не больше 24 тыс. рублей, перечисли годы", "24 тыс. рублей", "le", [0, 1]),
        ("не более 24 000 руб.", "24 000 руб.", "le", [0, 1]),
        ("меньше 24 тыс. рублей", "24 тыс. рублей", "lt", [0]),
        ("не меньше 24 тыс. рублей", "24 тыс. рублей", "ge", [1, 2, 3]),
        ("больше 24 тыс. рублей", "24 тыс. рублей", "gt", [2, 3]),
        ("не больше 24,001 тыс. ₽, укажи источник", "24,001 тыс. ₽", "le", [0, 1, 2]),
    ],
)
async def test_registered_batch_filter_boundary_and_exact_sources(ctx, phrase, quote, op, indices):
    years = ["2018", "2019", "2020", "2021"]
    values = ["23999", "24000", "24001", "40000"]
    cells = ["G12", "H12", "I12", "J12"]

    async def get_axes(job):
        return {
            "axes": [{"id": "fy", "sheet": "Баланс", "periods": [{"period_key": y} for y in years]}]
        }, "cat-A"

    ctx.parser.get_axes = get_axes
    ctx.parser.obs = [
        point(period=y, value=v, cell=c, scale="unit", factor=1)
        for y, v, c in zip(years, values, cells, strict=True)
    ]
    ctx.question = f"В какие годы долг был {phrase}?"
    read = await table(ctx, [ROW], years)
    refs = [o["ref"] for o in read["data"]["rows"][0]["observations"]]

    def step(comparison):
        return {
            "operation": "filter",
            "refs": refs,
            "comparison": comparison,
            "threshold_quote": quote,
        }

    wrong = {"le": "lt", "ge": "gt", "gt": "ge", "lt": "le"}[op]
    out = await tool(ctx, "compute_batch", calculations=[step(op), step(wrong)])
    assert out["status"] == "partial" and len(out["facts"]) == 1 and len(out["missing"]) == 1
    good, rejected = out["data"]["steps"]
    assert rejected["status"] == "invalid" and "selected" not in rejected
    assert good["selected"] == [
        {"period_id": years[i], "value": values[i], "ref": refs[i]} for i in indices
    ]
    proof = out["facts"][0]
    assert proof["partial"] is False
    assert [
        (c["sheet"], c["cell"], c["value"], c["period_id"])
        for c in proof["citations"]
        if c.get("cell")
    ] == [
        ("Баланс", cell, value, year)
        for cell, value, year in zip(cells, values, years, strict=True)
    ]
    assert proof["citations"][-1] == {"source_type": "user_threshold", "quote": quote}


@pytest.mark.asyncio
@pytest.mark.parametrize("batch", [False, True])
async def test_cell_threshold_cannot_borrow_neighbor_year_or_row(ctx, batch):
    ctx.parser.obs = pts()
    data = await table(ctx, [ROW], PERIODS)
    refs = [o["ref"] for o in data["data"]["rows"][0]["observations"]]

    async def ask(question, ref, op):
        ctx.question = question
        step = {"operation": "filter", "comparison": op, "refs": refs, "threshold_ref": ref}
        return await tool(
            ctx,
            "compute_batch" if batch else "compute",
            **({"calculations": [step]} if batch else step),
        )

    assert not (await ask("Где долг не больше Долг за 2023?", refs[0], "le"))["facts"]
    assert not (await ask("Где долг не больше Баланс!D5 за 2023?", refs[0], "le"))["facts"]
    assert not (await ask("Где чистый долг не больше Баланс!D5?", refs[0], "le"))["facts"]
    assert not (await ask("Где долг не больше Баланс!F5?", refs[0], "le"))["facts"]
    assert (await ask("Где долг не больше Баланс!F5 за 2023?", refs[2], "le"))["status"] == "ok"
    assert (await ask("Долг<=Баланс!E5?", refs[1], "le"))["status"] == "ok"
    assert not (await ask("Долг!=Баланс!E5?", refs[1], "eq"))["facts"]


@pytest.mark.asyncio
@pytest.mark.parametrize("duplicate_sheet", [False, True])
async def test_named_limit_must_prove_right_row_year_and_sheet_with_equal_values(
    ctx, duplicate_sheet
):
    ctx.parser.rows.append(
        {
            "row_key": "limit",
            "sheet": "Баланс",
            "label": "Лимит",
            "label_path": [],
            "axis_ids": ["fy"],
        }
    )
    ctx.parser.obs = pts() + [
        point(period=p, cell=col + "8", value="24")
        | {"row_key": "limit", "label": "Лимит", "source": {"cell": col + "8", "sheet": "Баланс"}}
        for p, col in zip(PERIODS, ["D", "E", "F"], strict=True)
    ]
    if duplicate_sheet:
        ctx.parser.rows.append(
            {
                "row_key": "another_limit",
                "sheet": "Ограничения",
                "label": "Лимит",
                "label_path": [],
                "axis_ids": ["fy"],
            }
        )
    data = await table(ctx, [ROW, {"sheet": "Баланс", "label": "Лимит"}], PERIODS)
    operands, limits = [[o["ref"] for o in r["observations"]] for r in data["data"]["rows"]]

    async def check(q, threshold_ref):
        ctx.question = q
        result = await tool(
            ctx,
            "compute_batch",
            calculations=[
                {
                    "operation": "filter",
                    "comparison": "le",
                    "refs": operands,
                    "threshold_ref": threshold_ref,
                }
            ],
        )
        if result["facts"]:
            assert result["facts"][0]["citations"][-1]["cell"] == "F8"
            assert result["facts"][0]["citations"][-1]["period_id"] == "2023"
        return result["status"]

    q = "В какие годы «Долг» не больше «Лимит» за 2023 год?"
    assert (await check(q, limits[2]) == "ok") == (not duplicate_sheet)
    assert await check(q, limits[0]) != "ok"
    scoped = "В какие годы «Долг» не больше строки «Лимит» на листе «Баланс» за 2023 год?"
    assert await check(scoped, limits[2]) == "ok"
    assert await check(scoped, limits[0]) != "ok"
    assert await check(scoped.replace("«Баланс»", "«Ограничения»"), limits[2]) != "ok"
    assert await check(scoped.replace("«Долг»", "«Чистый долг»"), limits[2]) != "ok"
    assert await check(scoped.replace("2023 год", "последние 12 месяцев"), limits[2]) != "ok"
    assert await check("Укажи «Лимит» за 2023; где долг не больше значения?", limits[2]) != "ok"
    assert (
        await check(
            "Где долг не больше 24 тыс. рублей; где чистый долг не больше Баланс!F8?", limits[2]
        )
        != "ok"
    )
    assert (
        await check(
            "Где чистый долг не больше 24 тыс. рублей; где долг не больше Баланс!F8?", limits[2]
        )
        == "ok"
    )


@pytest.mark.asyncio
async def test_same_period_multiple_scenarios_cannot_authorize_unqualified_named_limit(ctx):
    ctx.parser.rows.append(
        {"row_key": "l", "sheet": "Баланс", "label": "Предел", "label_path": [], "axis_ids": ["fy"]}
    )
    ctx.parser.obs = pts() + [
        point(period="2023", cell=k, value="24")
        | {"row_key": "l", "label": "Предел", "scenario": sc}
        for k, sc in (("F20", "actual"), ("F21", "plan"))
    ]
    data = await table(
        ctx, [ROW, {"sheet": "Баланс", "label": "Предел", "scenario": "actual"}], ["2023"]
    )
    base, limit = [r["observations"][0]["ref"] for r in data["data"]["rows"]]
    ctx.question = "Где долг не больше Предел за 2023?"
    args = {"refs": [base], "operation": "filter", "comparison": "le", "threshold_ref": limit}
    assert not (await tool(ctx, "compute", **args))["facts"]
    ctx.question = "Где долг не больше Баланс!F20?"
    assert (await tool(ctx, "compute", **args))["facts"]


@pytest.mark.asyncio
@pytest.mark.parametrize("batch", [False, True])
async def test_left_sheet_is_not_inferred_from_right_cell_even_if_amounts_match(ctx, batch):
    ctx.parser.rows += [
        {
            "row_key": "o",
            "label": "Долг",
            "sheet": "Инвест",
            "label_path": ["Проекты"],
            "axis_ids": ["fy"],
        },
        {
            "row_key": "limit",
            "label": "Лимит",
            "sheet": "Баланс",
            "label_path": [],
            "axis_ids": ["fy"],
        },
    ]
    ctx.parser.obs = [
        point(period=y, cell=cell, value=v)
        | {"row_key": row, "label": label, "source": {"sheet": sheet, "cell": cell}}
        for row, label, sheet, y, cell, v in [
            ("b", "Долг", "Баланс", "2022", "E6", "18"),
            ("b", "Долг", "Баланс", "2023", "F6", "18"),
            ("o", "Долг", "Инвест", "2022", "E9", "18"),
            ("o", "Долг", "Инвест", "2023", "F9", "27"),
            ("limit", "Лимит", "Баланс", "2023", "F12", "24"),
        ]
    ]
    data = await table(
        ctx, [ROW, ROW | {"sheet": "Инвест"}, ROW | {"label": "Лимит"}], ["2022", "2023"]
    )
    left, same_label, limits = [[o["ref"] for o in r["observations"]] for r in data["data"]["rows"]]

    async def compare(q, refs):
        ctx.question = q
        step = {"operation": "filter", "comparison": "le", "refs": refs, "threshold_ref": limits[0]}
        r = await tool(
            ctx,
            "compute_batch" if batch else "compute",
            **({"calculations": [step]} if batch else step),
        )
        return (r["data"]["steps"][0] if batch else r["data"]), r

    q = "В какие годы «Долг» не больше Баланс!F12?"
    for refs in (left, same_label, left[:1], same_label[:1]):
        step, result = await compare(q, refs)
        assert result["status"] != "ok" and not result["facts"] and "selected" not in step
        assert "Уточните лист или ячейку" in result["missing"][0]
        assert (step if batch else result)["status"] == "ambiguous"
    # A mention of the sheet in a different clause isn't evidence for this one.
    _, result = await compare("Покажи лист «Баланс»; " + q, left)
    assert not result["facts"]

    qualified = q.replace("«Долг»", "«Долг» на листе «Баланс»")
    step, result = await compare(qualified, left)
    assert result["status"] == "ok"
    assert step["selected"] == [
        {"value": "18000", "period_id": y, "ref": ref}
        for y, ref in zip(["2022", "2023"], left, strict=True)
    ]
    assert [(c["sheet"], c["cell"], c["period_id"]) for c in result["facts"][0]["citations"]] == [
        ("Баланс", "E6", "2022"),
        ("Баланс", "F6", "2023"),
        ("Баланс", "F12", "2023"),
    ]
    assert not (await compare(qualified, same_label))[1]["facts"]
    # A qualified named left period can't be substituted by an adjacent year.
    bound = "«Долг» за 2023 год на листе «Баланс» не больше «Лимит» за 2023 год?"
    assert (await compare(bound, left[1:]))[1]["status"] == "ok"
    assert not (await compare(bound, left[:1]))[1]["facts"]
    assert not (await compare(bound, left))[1]["facts"]
    cp = "Баланс!F6 за 2023 год <= 'Баланс'!F12?"
    assert (await compare(cp, left[1:]))[1]["status"] == "ok"
    for refs in (left, left[:1], same_label[1:]):
        assert not (await compare(cp, refs))[1]["facts"]


@pytest.mark.asyncio
async def test_narrowed_or_truncated_read_is_not_proof_for_an_ambiguous_left_locus(ctx):
    ctx.parser.rows[0]["label_path"] = ["Факт"]
    ctx.parser.rows += [
        {
            "row_key": "another",
            "label": "Долг",
            "sheet": "Баланс",
            "label_path": ["Прогноз"],
            "axis_ids": ["fy"],
        },
        {
            "row_key": "limit",
            "label": "Лимит",
            "sheet": "Баланс",
            "label_path": [],
            "axis_ids": ["fy"],
        },
    ]
    ctx.parser.obs = pts() + [
        point(period="2023", cell="F8", value="49")
        | {"row_key": "limit", "label": "Лимит", "scenario": "plan"},
        point(period="2023", cell="F9", value="23") | {"scenario": "plan"},
    ]
    narrowed = [ROW | {"section": "Факт"}, ROW | {"label": "Лимит"}]
    ctx.parser.truncated = True
    r = await table(ctx, narrowed, ["2023"])
    assert not r["facts"] and len(r["missing"]) == 2
    ctx.parser.truncated = False
    narrowed[0]["scenario"] = "plan"
    r = await table(ctx, narrowed, ["2023"])
    a, b = [row["observations"][0]["ref"] for row in r["data"]["rows"]]
    args = {"operation": "filter", "comparison": "le", "refs": [a], "threshold_ref": b}
    ctx.question = "«Долг» на листе «Баланс» не больше Баланс!F8?"
    refused = await tool(ctx, "compute", **args)
    assert refused["status"] == "ambiguous" and refused["facts"] == []
    ctx.question = "Баланс!F9 <= Баланс!F8?"
    assert (await tool(ctx, "compute", **args))["status"] == "ok"
