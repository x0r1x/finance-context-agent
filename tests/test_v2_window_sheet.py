"""A confirmed dependent window constrains, but does not replace, source selection."""

import pytest
from langgraph.checkpoint.memory import MemorySaver

from finance_context_agent.v2.tools.data import execute_data
from tests.test_v2_scope_dialogue import Gateway, action, application, finish, previous, send
from tests.test_v2_scope_sources import EAST, WEST, YEARS, Regions
from tests.test_v2_task_scope import context

OPEN = "Покажи выручку за 2042–2043 годы на листе «Запад»."
NEXT = "Покажи валовую прибыль за те же годы."
LABEL = "Валовая прибыль"
WINDOW = YEARS[1:3]


class Reports(Regions):
    def __init__(self, label=LABEL):
        super().__init__()
        for row in list(self.rows):
            key = row["row_key"] + "-gross"
            self.rows.insert(0, dict(row, label=label, row_key=key, axis_ids=[key]))
            for point in [p for p in self.obs if p["row_key"] == row["row_key"]]:
                source = dict(point["source"], cell=point["source"]["cell"][:-2] + "29")
                self.obs.append(
                    dict(
                        point,
                        row_key=key,
                        label=label,
                        value=str(int(point["value"]) - 5),
                        source=source,
                        timeline=dict(point["timeline"], axis_id=key),
                    )
                )


def table(q, row):
    return dict(rows=[row], periods=WINDOW, task=[dict(quote=q, **row)])


@pytest.mark.parametrize(
    "q, label, sheet, cells",
    [
        (NEXT, LABEL, "Запад", {"L29": "26", "K29": "10"}),
        (
            "Show gross profit for the same years.",
            "Gross profit",
            "Запад",
            {"L29": "26", "K29": "10"},
        ),
        (
            "Покажи валовую прибыль за те же годы с листа «Восток».",
            LABEL,
            "Восток",
            {"C29": "11", "D29": "17"},
        ),
    ],
)
@pytest.mark.parametrize("wire", ["native", "json"])
async def test_dependent_lookup_with_competing_report(wire, q, label, sheet, cells):
    lookup = dict(query=label, task=[dict(label=label, quote=q)])

    def read(messages):
        [selected] = [r for r in previous(messages)["data"]["rows"] if r["selectable"]]
        assert selected["sheet"] == sheet
        return action(wire, "read_series", dict(row_ref=selected["ref"], periods=WINDOW), "read")

    results = []
    model = Gateway(
        [
            action(wire, "read_table", table(OPEN, WEST), "first"),
            finish(wire, results),
            action(wire, "find_rows", lookup, "lookup"),
            read,
            finish(wire, results),
        ]
    )
    app = application(Reports(label), model, MemorySaver(), wire)
    assert (await send(app, OPEN, "open"))["satisfactory"]
    answer = await send(app, q, "next")
    assert answer["satisfactory"], results
    assert {c["sheet"] for c in answer["citations"]} == {sheet}
    assert {c["cell"]: c["value"] for c in answer["citations"]} == cells


@pytest.mark.parametrize(
    "q,rows",
    [
        ("Покажи выручку на листах «Восток» и «Запад» за те же годы.", [EAST, WEST]),
        ('Show revenue on sheets "Восток" and "Запад" for the same years.', [WEST, EAST]),
    ],
)
async def test_explicit_pair_supersedes_single_inherited_sheet(q, rows):
    wire = "native"
    done = finish(wire, [])
    both = dict(rows=rows, periods=WINDOW, task=[dict(quote=q, label="Выручка")])
    actions = [
        action(wire, "read_table", table(OPEN, WEST), "first"),
        done,
        action(wire, "read_table", both, "pair"),
        done,
        done,
    ]
    app = application(Regions(), Gateway(actions), MemorySaver(), wire)
    assert (await send(app, OPEN, "open"))["satisfactory"]
    answer = await send(app, q, "pair")
    assert answer["satisfactory"], answer
    assert {c["cell"] for c in answer["citations"]} == {"C18", "D18", "L18", "K18"}


async def confirmed(q):
    ctx = context(Reports(), OPEN)
    ctx.task = dict(turn="first", question=OPEN)
    result = await execute_data("read_table", table(OPEN, WEST), ctx, scoped=True)
    refs = result["facts"][0]["refs"]
    ctx.state = dict(result["state"], active_job=ctx.job_id, scope_focus=[refs])
    ctx.question = q
    ctx.task = dict(turn="next", question=q)
    return ctx


@pytest.mark.parametrize(
    "q, sheet, change, valid",
    [
        (NEXT, "Запад", None, True),
        ("Валовая прибыль за те же годы на том же листе.", "Запад", None, True),
        ("Валовая прибыль за те же годы на этой же вкладке.", "Запад", None, True),
        ("Валовая прибыль за те же годы не на том же листе.", "Запад", None, False),
        (NEXT, "Восток", None, False),
        (NEXT, "Запад", "pending", False),
        (NEXT, "Запад", "two", False),
        (NEXT, "Запад", "duplicate", False),
        ("Покажи валовую прибыль за те же годы на другом листе.", "Запад", None, False),
        ("Покажи валовую прибыль за те же годы на соседней вкладке.", "Запад", None, False),
        ("Show gross profit for the same years on a different worksheet.", "Запад", None, False),
        ("Валовая прибыль за 2042–2043 годы.", "Запад", None, False),
        ("Валовая прибыль за те же годы, не с листа «Запад».", "Запад", None, False),
        ("Валовая прибыль за те же годы с листа «Восток».", "Восток", None, True),
    ],
)
async def test_table_hint_is_not_a_user_choice(q, sheet, change, valid):
    ctx = await confirmed(q)
    if change == "two":
        ctx.state["scope_focus"] *= 2
    if change == "pending":
        ctx.state["pending_selection"] = {"question": "Оставь два года."}
    if change == "duplicate":
        row = next(r for r in ctx.parser.rows if r["sheet"] == sheet and r["label"] == LABEL)
        ctx.parser.rows.append(dict(row, row_key="another"))
    row = dict(sheet=sheet, label=LABEL)
    result = await execute_data("read_table", table(q, row), ctx, scoped=True)
    assert bool(result["facts"]) is valid, result["missing"]


async def test_row_handle_from_another_report_cannot_redirect_read():
    ctx = await confirmed(NEXT)
    ctx.question = "Валовая прибыль с листа «Восток»."
    ctx.task = dict(turn="other", question=ctx.question)
    found = await execute_data(
        "find_rows", dict(query=LABEL, sheet=EAST["sheet"]), ctx, scoped=True
    )
    [row] = found["data"]["rows"]
    assert row["selectable"]
    ctx.state = found["state"]
    ctx.question = NEXT
    ctx.task = dict(turn="next", question=NEXT)
    args = dict(row_ref=row["ref"], periods=WINDOW)
    rejected = await execute_data("read_series", args, ctx, scoped=True)
    assert not rejected["facts"]


@pytest.mark.parametrize(
    "q",
    [
        "А минимум за те же годы на другом листе?",
        "А минимум на другой вкладке?",
        "Minimum for the same years on a different worksheet?",
        "Show the minimum for the same years, but not on this sheet.",
    ],
)
async def test_relative_sheet_cannot_reuse_a_saved_handle_or_compute(q):
    ctx = await confirmed(q)
    [refs] = ctx.state["scope_focus"]
    [row_ref] = ctx.state["data_v2"]["rows"]
    for tool, args in [
        ("read_series", dict(row_ref=row_ref, periods=WINDOW)),
        ("compute", dict(scope=refs["scope_ref"], expr={"min": refs["series_ref"]})),
    ]:
        result = await execute_data(tool, args, ctx, scoped=True)
        assert result["status"] == "ambiguous" and not result["facts"]


@pytest.mark.parametrize("wire", ["json", "native"])
@pytest.mark.parametrize("mixed", [False, True])
async def test_independent_rows_of_one_table_keep_their_own_source(wire, mixed):
    parser = Reports()
    labels = {"west": "Остаток на начало", "west-gross": "Остаток на конец"}
    parser.rows = [r for r in parser.rows if r["row_key"] in labels]
    parser.obs = [o for o in parser.obs if o["row_key"] in labels]
    for row in parser.rows + parser.obs:
        row["label"] = labels[row["row_key"]]
    if mixed:
        for point in parser.obs:
            if point["row_key"] == "west" and point["period_id"] == "2043":
                point["perimeter"] = "group"
    q = "Покажи Остаток на начало, Остаток на конец за 2042 и 2043."
    rows = [dict(sheet="Запад", label=title) for title in labels.values()]
    lookup = action(wire, "read_table", dict(rows=rows, periods=WINDOW), "table")
    done = finish(wire, [])
    app = application(parser, Gateway([lookup, done, done, done]), MemorySaver(), wire)
    answer = await send(app, q, "read")
    assert answer["satisfactory"] is not mixed, answer
    if not mixed:
        assert {c["cell"] for c in answer["citations"]} == {"K18", "L18", "K29", "L29"}
