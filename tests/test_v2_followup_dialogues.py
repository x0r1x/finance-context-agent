"""Follow-ups over ASGI. The gateway supports even a deliberately wrong answer."""

import pytest
from langgraph.checkpoint.memory import MemorySaver

from tests.test_v2_intent_safety import assert_incomplete, report_gap
from tests.test_v2_scope_dialogue import (
    Gateway,
    action,
    application,
    finish,
    focus,
    previous,
    send,
)
from tests.test_v2_scope_measure_window import EN, KEPT, RU, YEARS, Window, compute, narrow, read
from tests.test_v2_scope_sources import Regions
from tests.test_v2_scoped_clarification import ask, question

pytestmark = [
    pytest.mark.parametrize("wire", ["native", "json"]),
    pytest.mark.parametrize("language", [0, 1], ids=["ru", "en"]),
]
REVENUE = ("Выручка", "Revenue")
SECOND = ("Второй.", "The second one.")


class Branches(Regions):
    """Same annual value in two layouts. The order of sheet names differs by book."""

    catalog = "catalog"

    def __init__(self, language, *, other=None, title=None):
        super().__init__()
        names = ["Восток", "Запад"] if not language else ["Yard", "City"]
        if title:
            names[1] = title
        for item in [*self.rows, *self.obs]:
            west = item["row_key"] == "west"
            item.get("source", item)["sheet"] = names[west]
            item["label"] = other if west and other else REVENUE[language]

    async def get_axes(self, job):
        calendar, _ = await super().get_axes(job)
        return calendar, self.catalog


def table(wire, row, periods, part=None):
    source = {"label": row["label"], "sheet": row["sheet"]}
    if part:
        source["part"] = part
    return action(wire, "read_table", {"rows": [source], "periods": periods}, f"read{part}")


def cited(answer):
    return {
        (c["sheet"], c["label"], c["period_id"], c["cell"], c["value"]) for c in answer["citations"]
    }


async def turn(book, saver, wire, text, key, *steps):
    # Build a new graph each time. Only the checkpoint connects the messages.
    model = Gateway([*steps, report_gap(wire, text)])
    return await send(application(book, model, saver, wire), text, key)


@pytest.mark.parametrize("attempt", ["second", "first", "summary_changed", "catalog_changed"])
async def test_ordinal_refers_to_the_presented_list_after_restart(wire, language, attempt):
    book, saver = Branches(language), MemorySaver()
    q = ("Покажи строку «Выручка» за 2044 год.", 'Show row "Revenue" for 2044.')[language]
    lookup = action(wire, "find_rows", {"query": REVENUE[language]}, "lookup")
    prompt = ask(wire, "sheet", "Какой лист?")
    # Exercise the ordinary search and the server's deferred lookup.
    plan = [lookup, prompt] if wire == "native" else [prompt, lookup]
    shown = question(await turn(book, saver, wire, q, "ask", *plan))
    first, second = sorted(book.rows, key=lambda row: shown.index(row["sheet"]))
    book.rows[:] = [second, first]
    if attempt == "summary_changed":
        book.etag = "replacement"
    if attempt == "catalog_changed":
        book.catalog = "another-catalog"
    target = first if attempt == "first" else second
    result = await turn(
        book,
        saver,
        wire,
        SECOND[language],
        "choose",
        table(wire, target, ["2044"]),
        finish(wire, []),
    )
    if attempt != "second":
        assert_incomplete(result)
        assert not result["citations"]
        return
    assert result["satisfactory"], result
    cell = "F18" if second["row_key"] == "west" else "E18"
    assert cited(result) == {(second["sheet"], REVENUE[language], "2044", cell, "28")}


@pytest.mark.parametrize("reply", ["ordinal", "name", "name_then_repeated_question"])
async def test_no_list_allows_a_catalog_name_but_not_a_rank(wire, language, reply):
    sheet = ("Север 2", "North 2")[language]
    book, saver = Branches(language, title=sheet), MemorySaver()
    q = ("Покажи выручку за 2043. Сначала уточни лист.", "Show revenue for 2043. Ask which sheet.")[
        language
    ]
    prompt = ask(wire, "sheet", "Какой лист?")
    shown = question(await turn(book, saver, wire, q, "ask", prompt))
    assert all(r["sheet"] not in shown for r in book.rows)
    request = SECOND[language] if reply == "ordinal" else sheet
    steps = [prompt] if reply == "name_then_repeated_question" else []
    steps += [table(wire, book.rows[1], ["2043"]), finish(wire, [])]
    result = await turn(book, saver, wire, request, "reply", *steps)
    if reply == "ordinal":
        assert_incomplete(result)
        assert not result["citations"]
    else:
        assert result["satisfactory"], result
        assert cited(result) == {(sheet, REVENUE[language], "2043", "K18", "15")}


def combine(wire, reply, refs):
    """An optimistic planner submits every returned fact, even if a part was dropped."""

    def done(messages):
        refs.extend(previous(messages).get("fact_refs", []))
        part = dict(quote=reply, refs=refs, missing=not refs)
        return action(wire, "finish", {"parts": [part]}, "done")

    return done


@pytest.mark.parametrize("attempt", ["both", "minimum_only", "omit_year", "missing", "wrong_sheet"])
async def test_sheet_reply_retains_the_interval_and_both_extrema(wire, language, attempt):
    sheet = ("Город", "Plan 2031")[language]
    book, saver = Branches(language, title=sheet), MemorySaver()
    q = (
        "Какой минимум и максимум у строки «Выручка» за 2042–2044 годы?",
        'Find the minimum and maximum of "Revenue" for 2042–2044.',
    )[language]
    lookup = action(wire, "find_rows", {"query": REVENUE[language]}, "lookup")
    assert sheet in question(
        await turn(book, saver, wire, q, "ask", lookup, ask(wire, "sheet", "?"))
    )
    if attempt == "missing":
        for obs in book.obs:
            if obs["source"]["cell"] == "F18":
                obs.update(value=None, value_status="empty")
    # 2044 is neither extremum. Losing it leaves both visible amounts plausible.
    periods = ["2042", "2043"] if attempt == "omit_year" else ["2044", "2042", "2043"]
    row = book.rows[0] if attempt == "wrong_sheet" else book.rows[1]
    refs, results = {}, []
    done = combine(wire, sheet, results)

    def reduce(operation):
        def calculate(messages):
            out = previous(messages)
            if operation == "min":
                rows = (out.get("data") or {}).get("rows", [])
                if not rows or not rows[0].get("refs"):
                    return done(messages)
                refs.update(rows[0]["refs"])
            else:
                results.extend(out.get("fact_refs", []))
            args = {"scope": refs["scope_ref"], "expr": {operation: refs["series_ref"]}}
            return action(wire, "compute", args, operation)

        return calculate

    plan = [table(wire, row, periods), reduce("min")]
    if attempt != "minimum_only":
        plan.append(reduce("max"))
    result = await turn(book, saver, wire, sheet, "reply", *plan, done)
    if attempt != "both":
        assert_incomplete(result)
        assert all(c["sheet"] == sheet for c in result["citations"])
        return
    assert result["satisfactory"], result
    assert cited(result) == {
        (sheet, REVENUE[language], "2042", "L18", "31"),
        (sheet, REVENUE[language], "2043", "K18", "15"),
        (sheet, REVENUE[language], "2044", "F18", "28"),
    }
    text = result["choices"][0]["message"]["content"]
    assert f"2043 ({sheet}!K18)" in text and f"2042 ({sheet}!L18)" in text


@pytest.mark.parametrize(
    "attempt", ["both", "reuse_first_date", "change_first_date", "wrong_row", "lose_first"]
)
async def test_period_reply_only_fills_the_undated_part(wire, language, attempt):
    book, saver = Branches(language, other="EBITDA"), MemorySaver()
    first = ("Покажи выручку за 2041 год.", "Show revenue for 2041.")[language]
    second = (
        "Покажи EBITDA. Уточни год для EBITDA.",
        "Show EBITDA too. Ask me which year to use for EBITDA.",
    )[language]
    task = [
        dict(quote=first, label=REVENUE[language], periods=["2041"]),
        dict(quote=second, label="EBITDA"),
    ]
    prompt = action(wire, "clarify", dict(slot="period", question="Какой год?", task=task), "ask")
    question(await turn(book, saver, wire, f"{first} {second}", "ask", prompt))
    reply = ("За 2043 год.", "For 2043.")[language]
    refs = []

    def read_first(messages):
        refs.extend(previous(messages).get("fact_refs", []))
        date = "2043" if attempt == "change_first_date" else "2041"
        source = book.rows[1] if attempt == "wrong_row" else book.rows[0]
        return table(wire, source, [date], part=1)

    date = "2041" if attempt == "reuse_first_date" else "2043"
    steps = [table(wire, book.rows[1], [date], part=2)]
    if attempt != "lose_first":
        steps.append(read_first)
    result = await turn(book, saver, wire, reply, "period", *steps, combine(wire, reply, refs))
    expected = {
        (book.rows[0]["sheet"], REVENUE[language], "2041", "B18", "12"),
        (book.rows[1]["sheet"], "EBITDA", "2043", "K18", "15"),
    }
    if attempt == "both":
        assert result["satisfactory"], result
        assert cited(result) == expected
    else:
        assert_incomplete(result)
        assert cited(result) <= expected


def assert_difference(answer, calculation, book, pair, amount):
    assert answer["satisfactory"] and not answer["gaps"], answer
    data = calculation["data"]
    assert (data["operation"], data["value"], data["unit"]) == ("sub", str(amount * 1000), "RUB")
    assert [(i["role"], i["period_id"], i["cell"]) for i in data["inputs"]] == [
        ("minuend", pair[0][0], pair[0][1]),
        ("subtrahend", pair[1][0], pair[1][1]),
    ]
    assert cited(answer) == {(book.sheet, book.sales, *item) for item in pair}
    text = answer["choices"][0]["message"]["content"].replace("−", "-")
    assert f"{amount} тыс. RUB" in text
    assert f"{pair[0][0]} - {pair[1][0]}" in text


@pytest.mark.parametrize(
    "attempt", ["swap", "explicit", "endpoints", "old_order", "equal_value", "negated", "stale"]
)
async def test_swap_uses_the_last_confirmed_operands_once(wire, language, attempt):
    book, saver = Window(english=language), MemorySaver()
    offset = 9 if wire == "json" else 0
    years = [str(int(y) + offset) for y in YEARS]
    early, late = years[0], years[-1]
    q = (
        f"Вычти из выручки за {early} выручку за {late}.",
        f"Subtract revenue in {late} from revenue in {early}.",
    )[language]
    pair = [
        (early, ("R24", "B11")[language], "240"),
        (late, ("M24", "G11")[language], "210"),
    ]
    # A different cell with the same amount must not prove the swap.
    for obs in book.obs:
        year = str(int(obs["period_id"]) + offset)
        obs["period_id"] = year
        obs["timeline"].update(start_date=year + "-01-01", end_date=year + "-12-31")
        if obs["label"] == book.sales and year == years[1]:
            obs["value"] = "210"
    bound, results = {}, []
    row = {"sheet": book.sheet, "label": book.sales}

    def original(messages):
        [source] = previous(messages)["data"]["rows"]
        bound.update(source["coverage"]["bound"])
        args = {
            "scope": source["refs"]["scope_ref"],
            "expr": {"sub": [bound[early], bound[late]]},
        }
        return action(wire, "compute", args, "sub")

    page = [late, early] if attempt == "endpoints" else years[::-1]
    first = await turn(
        book, saver, wire, q, "first", table(wire, row, page), original, finish(wire, results)
    )
    assert_difference(first, results[-1], book, pair, 30)
    reply = (
        "Поменяй местами вычитаемое и уменьшаемое.",
        "Swap the minuend and the subtrahend.",
    )[language]
    if attempt == "negated":
        reply = (
            "Не меняй местами уменьшаемое и вычитаемое.",
            "Do not swap the minuend and the subtrahend.",
        )[language]
    if attempt == "stale":
        book.etag = "replacement"
    left, right = late, early
    if attempt == "old_order":
        left, right = right, left
    if attempt == "equal_value":
        left = years[1]
    scope = results[-1]["data"]["refs"]["scope_ref"]
    expr = {"sub": [bound[left], bound[right]]}
    args = {"scope": scope, "expr": expr} if wire == "native" else {"expr": expr, "scope": scope}

    def swap(messages):
        if attempt == "explicit":
            [saved] = focus(messages)["scopes"]
            proofs = saved.get("results", [])
            if not proofs:
                return report_gap(wire, reply)
            [proof] = proofs
            args["edit"] = dict(
                change="swap",
                result_ref=proof["result_ref"],
                revision=proof["revision"],
                quote=reply,
            )
        return action(wire, "compute", args, "swap")

    answer = await turn(book, saver, wire, reply, "change", swap, finish(wire, results))
    if attempt not in {"swap", "explicit", "endpoints"}:
        assert_incomplete(answer)
        assert not answer["citations"]
        return
    assert_difference(answer, results[-1], book, pair[::-1], -30)
    model = Gateway([])
    replay = await send(application(book, model, saver, wire), reply, "change")
    assert replay["satisfactory"] and not model.history
    assert replay["citations"] == answer["citations"]
    assert replay["choices"] == answer["choices"]


@pytest.mark.parametrize("selection", ["same_years", "same_rule", "short_rule", "unspecified"])
async def test_changing_the_row_does_not_silently_reset_the_window(wire, language, selection):
    book = Window(english=language)
    # The new row has an extra forecast year and a lower value in an excluded year.
    sales = {o["period_id"]: o for o in book.obs if o["label"] == book.sales}
    sales["2032"]["value"] = "1"
    last = sales["2035"]
    cell = ("L24", "H11")[language]
    book.obs.append(
        dict(
            last,
            period_id="2036",
            value="3",
            timeline=dict(last["timeline"], start_date="2036-01-01", end_date="2036-12-31"),
            source=dict(last["source"], cell=cell),
        )
    )
    app, model = await narrow(book, wire, (RU, EN)[language])
    q = {
        "same_years": ("А минимум выручки за те же годы?", "Minimum revenue for the same years?"),
        "same_rule": (
            "А минимум выручки? Так же убери первые два прогнозных года.",
            "Minimum revenue? Again, exclude the first two forecast years.",
        ),
        "short_rule": (
            "А минимум выручки? Так же убери первые два.",
            "Minimum revenue? Again, exclude the first two.",
        ),
        "unspecified": ("А минимум выручки?", "Minimum revenue?"),
    }[selection][language]
    page = KEPT if selection == "same_years" else [*YEARS, "2036"]
    results = []

    def calculate(messages):
        if not (previous(messages).get("data") or {}).get("refs"):
            return report_gap(wire, q)
        return compute(wire, "min", exclude=selection == "same_rule")(messages)

    model.replies.extend(
        [
            *read(wire, book, book.sales, page),
            calculate,
            finish(wire, results),
            report_gap(wire, q),
        ]
    )
    answer = await send(app, q, "sales")
    if selection == "unspecified" and not answer["satisfactory"]:
        assert_incomplete(answer)
        return
    assert answer["satisfactory"], answer
    data = results[-1]["data"]
    years = {c["period_id"] for c in answer["citations"]}
    assert all(c["label"] == book.sales and c["sheet"] == book.sheet for c in answer["citations"])
    if selection == "same_years" or selection == "unspecified" and years == set(KEPT):
        assert years == {"2030", "2031", "2034", "2035"}
        assert (data["periods"], data["value"]) == (["2035"], "210000")
    else:
        assert years == {"2030", "2031", "2034", "2035", "2036"}
        assert (data["periods"], data["value"]) == (["2036"], "3000")
        assert (book.sheet, book.sales, "2036", cell, "3") in cited(answer)
