"""Source identity, yearly keys and ordinal requests through the scope API."""

import pytest
from langgraph.checkpoint.memory import MemorySaver

from finance_context_agent.v2.tools.data import execute_data
from finance_context_agent.v2.tools.period_scope import verified_bases
from finance_context_agent.v2.tools.scope_select import expected_steps
from finance_context_agent.v2.tools.selection import normalized_subject
from tests.test_v2_data import Parser, point
from tests.test_v2_engine import Gateway
from tests.test_v2_scope_dialogue import application, finish, previous, send
from tests.test_v2_task_scope import action, context

YEARS = ["2041", "2042", "2043", "2044"]
EAST = {"sheet": "Восток", "label": "Выручка"}
WEST = {"sheet": "Запад", "label": "Выручка"}


class Regions(Parser):
    """Two opposing layouts and one shared amount in the last year."""

    def __init__(self, grain="year"):
        super().__init__()
        self.grain = grain
        self.rows = []
        for row, key, cols, amounts in (
            (EAST, "east", "BCDE", [12, 16, 22, 28]),
            (WEST, "west", "XLKF", [34, 31, 15, 28]),
        ):
            self.rows.append(dict(row, row_key=key, axis_ids=[key]))
            for year, col, amount in zip(YEARS, cols, amounts, strict=True):
                phase = "actual" if year == YEARS[0] else "forecast"
                self.obs.append(
                    point(year, value=str(amount))
                    | {
                        "row_key": key,
                        "source": {"sheet": row["sheet"], "cell": col + "18"},
                        "label": row["label"],
                        "scenario": phase,
                        "timeline": {"axis_id": key, "flags": {phase: True}},
                    }
                )

    async def get_summary(self, job):
        return {"sheets": [r["sheet"] for r in self.rows]}, self.etag

    async def get_axes(self, job):
        axes = []
        for row in self.rows:
            key = row["axis_ids"][0]
            periods = [
                {"period_key": o["period_id"], **o["timeline"]}
                for o in self.obs
                if o["row_key"] == key
            ]
            if key == "west":
                periods.reverse()
            axes.append(dict(id=key, sheet=row["sheet"], grain=self.grain, periods=periods))
        return {"axes": axes}, "catalog"


@pytest.mark.parametrize("wire", ["native", "json"])
@pytest.mark.parametrize(
    "q",
    [
        "Дай весь годовой ряд выручки с листа «Запад».",
        "Show the entire annual series of revenue from the “Запад” worksheet.",
    ],
)
async def test_published_years_do_not_require_or_imply_full_year_intervals(wire, q):
    parser = Regions()
    task = [dict(quote=q, basis="full_year", **WEST)]
    lookup = action(wire, "find_rows", dict(query="Выручка", task=task), "find")
    results = []

    def read(messages):
        found = previous(messages)
        [row] = [r for r in found["data"]["rows"] if r["selectable"]]
        assert row["sheet"] == WEST["sheet"]
        args = dict(row_ref=row["ref"], periods=YEARS[::-1], basis="full_year", task=task)
        return action(wire, "read_series", args, "read")

    app = application(parser, Gateway([lookup, read, finish(wire, results)]), MemorySaver(), wire)
    answer = await send(app, q, "annual")
    assert answer["satisfactory"], results
    assert {c["cell"]: c["value"] for c in answer["citations"]} == {
        "X18": "34",
        "L18": "31",
        "K18": "15",
        "F18": "28",
    }
    assert "basis" not in results[0]["data"]["coverage"]["dimensions"]
    assert not any(verified_bases(c) for c in results[0]["data"]["observations"])


@pytest.mark.parametrize(
    "q,grain",
    [
        ("Дай выручку с листа «Запад» за полный 2041 год.", "year"),
        ("Годовая выручка на листе «Запад» за полный календарный 2041 год.", "year"),
        ("Годовая выручка на листе «Запад» за 2041 год целиком.", "year"),
        ("Годовая выручка на листе «Запад» за полный 2041 г.", "year"),
        ("Годовая выручка на листе «Запад» за 2041 г. целиком.", "year"),
        ('Annual revenue on sheet "Запад" for the entire 2041 calendar year.', "year"),
        ('Annual revenue from sheet "Запад" for the full 2041 year.', "year"),
        ('Full-year revenue from sheet "Запад" in 2041.', "year"),
        ("Годовая выручка с листа «Запад» за 2041.", "quarter"),
        ("Годовая выручка с листа «Запад» за 2041.", "unknown"),
    ],
)
async def test_hint_cannot_establish_missing_dates_or_axis(q, grain):
    ctx = context(Regions(grain), q)
    args = dict(rows=[WEST], periods=YEARS[:1], task=[dict(quote=q, basis="full_year")])
    result = await execute_data("read_table", args, ctx, scoped=True)
    assert not result["facts"]


@pytest.mark.parametrize("duplicate", [False, True])
async def test_sheet_and_local_duplicates_have_different_causes(duplicate):
    parser = Regions()
    q = "Покажи выручку за 2041 год."
    if duplicate:
        q += " С листа «Запад»."
        parser.rows.append(dict(parser.rows[1], row_key="duplicate"))
    ctx = context(parser, q)
    ctx.task = dict(turn="one", question=q)
    for tool, args in (
        ("find_rows", dict(query="Выручка", sheet="Запад")),
        ("read_table", dict(rows=[WEST], periods=YEARS[:1])),
    ):
        result = await execute_data(tool, args, ctx, scoped=True)
        assert result["status"] == "ambiguous" and not parser.lookups
        reason = result["missing"][0].lower()
        assert ("несколько строк" in reason) == duplicate
        if not duplicate:
            assert "на разных листах" in reason


@pytest.mark.parametrize(
    "q",
    [
        "Выручка не с листа «Запад».",
        'Revenue, not from the "Запад" sheet.',
        "Выручка с листа «Восток».",
        "Выручка с листа «Запад-2».",
        "Выручка с листа «Запад» или с листа «Восток»?",
        "Выручка с листа «Запад» или «Восток»?",
        "Выручка с листа «Запад» и «Восток».",
        "Выручка с листа «Запад» не нужна.",
        "Выручка за 2041. Лист «Запад» не используй.",
        'Revenue from the "Запад" sheet or "Восток"?',
        'Show 2041 revenue. Do not take figures from the "Запад" tab.',
        'Show 2041 revenue. Do not use values from the "Запад" tab.',
        "Выручка за 2041. Данные с листа «Запад» в расчёт не бери.",
        "Выручка за 2041. Исключи данные с листа «Запад».",
        'Show 2041 revenue. Exclude data from the "Запад" tab.',
    ],
)
async def test_sheet_hints_cannot_choose_a_competitor_or_negated_source(q):
    ctx = context(Regions(), q)
    ctx.task = dict(turn="one", question=q)
    args = dict(rows=[WEST], periods=YEARS[:1], task=[dict(quote=q, **WEST)])
    result = await execute_data("read_table", args, ctx, scoped=True)
    assert not result["facts"] and not ctx.parser.lookups


@pytest.mark.parametrize("wire", ["native", "json"])
async def test_whole_year_abbreviation_with_verified_dates(wire):
    parser = Regions()
    for obs in parser.obs:
        year = obs["period_id"]
        obs["timeline"].update(start_date=f"{year}-01-01", end_date=f"{year}-12-31")
    q = "Покажи годовую выручку на листе «Запад» за 2043 г. целиком."
    args = dict(rows=[WEST], periods=["2043"], task=[dict(quote=q, **WEST, basis="full_year")])
    model = Gateway([action(wire, "read_table", args, "read"), finish(wire, [])])
    answer = await send(application(parser, model, MemorySaver(), wire), q, "whole")
    assert answer["satisfactory"]
    assert [(c["cell"], c["value"]) for c in answer["citations"]] == [("K18", "15")]


async def test_lookup_keeps_independently_bound_sheet_and_period_per_part():
    first = "Выручка с листа «Запад» за 2042."
    second = "Выручка с листа «Восток» за 2043."
    ctx = context(Regions(), first + " " + second)
    task = [dict(quote=first, **WEST), dict(quote=second, **EAST)]
    for row, index, year, cell in [(EAST, 2, "2043", "D18"), (WEST, 1, "2042", "L18")]:
        args = dict(query=row["label"], sheet=row["sheet"], task=task)
        found = await execute_data("find_rows", args, ctx, scoped=True)
        ctx.state = found["state"]
        ref = found["data"]["rows"][0]["ref"]
        read = dict(periods=[year], row_ref=ref, part=index, task=task)
        result = await execute_data("read_series", read, ctx, scoped=True)
        assert [o["cell"] for o in result["data"]["observations"]] == [cell]
        read["part"] = 3 - index
        rejected = await execute_data("read_series", read, ctx, scoped=True)
        assert not rejected["facts"]


@pytest.mark.parametrize("wire", ["native", "json"])
@pytest.mark.parametrize("reply", ["Запад", "С листа «Запад».", 'From the "Запад" tab.'])
async def test_answer_to_sheet_question_keeps_original_request(wire, reply):
    question = "Дай выручку за 2043. Сначала уточни лист."
    ask = action(wire, "clarify", dict(question="Какой лист?", slot="sheet"), "ask")
    args = dict(rows=[WEST], periods=["2043"], task=[dict(quote=question, **WEST)])
    table = action(wire, "read_table", args, "read")
    model = Gateway([ask, table, finish(wire, [])])
    app = application(Regions(), model, MemorySaver(), wire)
    assert (await send(app, question, "ask"))["awaiting_user"]
    answer = await send(app, reply, "choice")
    assert answer["satisfactory"]
    assert [(c["cell"], c["value"]) for c in answer["citations"]] == [("K18", "15")]


@pytest.mark.parametrize("wire", ["native", "json"])
@pytest.mark.parametrize(
    "q",
    [
        "Сравни выручку за 2044 на листах «Восток» и «Запад», дай оба числа.",
        'Show revenue for 2044 on sheets "Запад" and "Восток".',
    ],
)
async def test_two_explicit_sources_with_equal_numbers_need_two_witnesses(wire, q):
    for rows in ([WEST, EAST], [WEST]):
        args = dict(rows=rows, periods=["2044"], task=[dict(quote=q, **WEST)])
        read = action(wire, "read_table", args, "read")
        done = finish(wire, [])
        app = application(Regions(), Gateway([read, done, done, done]), MemorySaver(), wire)
        answer = await send(app, q, "both")
        assert answer["satisfactory"] == (len(rows) == 2)
        if answer["satisfactory"]:
            assert {(c["sheet"], c["cell"]) for c in answer["citations"]} == {
                ("Запад", "F18"),
                ("Восток", "E18"),
            }


@pytest.mark.parametrize("wire", ["native", "json"])
@pytest.mark.parametrize("profile", ["refs", "scope"])
@pytest.mark.parametrize("split", [False, True])
async def test_single_sheet_cannot_cover_a_pair_by_splitting_finish(wire, profile, split):
    quotes = ["Покажи выручку за 2043 на листах «Запад»", "и «Восток»."]
    q = " ".join(quotes)
    read = action(wire, "read_table", dict(rows=[WEST], periods=["2043"]), "read")

    def attempt(messages):
        refs = previous(messages).get("fact_refs", [])
        items = [dict(quote=s, refs=refs, missing=not refs) for s in (quotes if split else [q])]
        return action(wire, "finish", dict(parts=items), "split")

    done = finish(wire, [])
    app = application(Regions(), Gateway([read, attempt, done, done]), MemorySaver(), wire, profile)
    assert not (await send(app, q, "only-one"))["satisfactory"]


@pytest.mark.parametrize("wire", ["native", "json"])
@pytest.mark.parametrize("relative_action", [True, False])
@pytest.mark.parametrize(
    "q,declared,expected",
    [
        (
            "Найди минимум выручки с листа «Запад» за первые два прогнозных года.",
            ["первый прогнозный год", "второй прогнозный год"],
            YEARS[1:3],
        ),
        (
            'Minimum revenue on sheet "Запад" for the last three years?',
            ["last three years"],
            YEARS[1:],
        ),
    ],
)
async def test_ordinal_is_resolved_against_published_keys(
    wire, q, declared, expected, relative_action
):
    task = [dict(quote=q, periods=declared, phase="forecast", **WEST)]
    args = dict(task=task, rows=[WEST], periods=declared if relative_action else YEARS[::-1])
    table = action(wire, "read_table", args, "read")
    results = []

    def compute(messages):
        [row] = previous(messages)["data"]["rows"]
        refs = row["refs"]
        calc = dict(
            scope=refs["scope_ref"], expr={"min": refs["series_ref"]}, select=expected_steps(q)
        )
        return action(wire, "compute", calc, "calc")

    model = Gateway([table, compute, finish(wire, results)])
    answer = await send(application(Regions(), model, MemorySaver(), wire), q, "ordinal")
    assert answer["satisfactory"], results
    assert results[0]["data"]["coverage"]["used"] == expected
    assert results[0]["data"]["periods"] == ["2043"]


def test_normalization_preserves_basis_and_concrete_period_constraints():
    quote = "За первые два года покажи годовую выручку только за полный календарный год."
    part = dict(quote=quote, basis="full_year", periods=["первый год", "2044"], phase="forecast")
    assert normalized_subject(part) == part


@pytest.mark.parametrize("wire", ["native", "json"])
async def test_whole_annual_series_cannot_be_replaced_by_a_page(wire):
    q = "Нужен весь годовой ряд выручки с листа «Запад»."
    args = dict(rows=[WEST], periods=YEARS[1:], task=[dict(quote=q, **WEST)])
    read = action(wire, "read_table", args, "read")
    results = []
    done = finish(wire, results)
    app = application(Regions(), Gateway([read, done, done]), MemorySaver(), wire)
    answer = await send(app, q, "part")
    assert not answer["satisfactory"]
    assert results[0]["data"]["rows"][0]["coverage"]["unavailable"] == ["2041"]
