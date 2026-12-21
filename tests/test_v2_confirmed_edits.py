"""A continuation can edit a verified result without granting a new choice of inputs."""

from copy import deepcopy

import pytest

from finance_context_agent.clients.registry import MemoryBookRegistry
from finance_context_agent.v2 import task
from finance_context_agent.v2.continuation import check_display
from finance_context_agent.v2.runtime import Finish
from finance_context_agent.v2.tools.coverage import source_ref
from finance_context_agent.v2.tools.data import execute_data
from tests.test_v2_admission import state
from tests.test_v2_scope_dialogue import (
    Gateway,
    MemorySaver,
    action,
    application,
    finish,
    focus,
    previous,
    send,
)
from tests.test_v2_scope_measure_window import EN, KEPT, RU, YEARS, Window, compute, read
from tests.test_v2_task_scope import context

SWAP = "Теперь поменяй местами вычитаемое и уменьшаемое."


async def difference(parser, wire, *, full=False, attach=True):
    before = (
        'Subtract revenue for 2035 from revenue for 2030 on sheet "East".'
        if parser.sheet == "East"
        else "Лист «Порт». Из выручки 2030 года вычти показатель 2035 года."
    )
    saver, results = MemorySaver(), []
    years = YEARS if full else YEARS[::5]

    def calculate(messages):
        page = previous(messages)
        results.append(page)
        refs = page["data"]["refs"]
        bound = page["data"]["coverage"]["bound"]
        args = {"scope": refs["scope_ref"], "expr": {"sub": [bound[k] for k in YEARS[::5]]}}
        return action(wire, "compute", args, "difference")

    def complete(messages):
        result = previous(messages)
        results.append(result)
        witnesses = results[0]["fact_refs"] if attach else []
        proof = {"quote": before, "refs": [*witnesses, *result["fact_refs"]]}
        return action(wire, "finish", {"parts": [proof]}, "end")

    steps = [*read(wire, parser, parser.sales, years[::-1], before), calculate, complete]
    app = application(parser, Gateway(steps), saver, wire)
    first = await send(app, before, "before")
    assert first["satisfactory"], (first, results)
    assert results[-1]["data"]["value"] == "30000"
    return saver, results[-1]["data"]


def reverse(wire, data, **extra):
    args = {
        "expr": {"sub": [i["ref"] for i in data["inputs"][::-1]]},
        "scope": data["refs"]["scope_ref"],
        **extra,
    }
    return action(wire, "compute", args, "reverse")


@pytest.mark.parametrize("wire", ["native", "json"])
@pytest.mark.parametrize(
    "question,full",
    [
        (SWAP, False),
        ("Переставь местами уменьшаемое и вычитаемое.", True),
        ("Swap the subtrahend and the minuend.", False),
        ("Reverse the order of the operands.", True),
    ],
)
async def test_swap_uses_ordered_result_not_first_shown_fact_or_calendar(wire, question, full):
    parser, results = Window(english=question.isascii()), []
    saver, before = await difference(parser, wire, full=full, attach=not full)
    model = Gateway([reverse(wire, before), finish(wire, results)])
    answer = await send(application(parser, model, saver, wire), question, "swap")
    assert answer["satisfactory"], (answer, results)
    after = results[-1]["data"]
    assert after["value"] == "-30000"
    assert [i["role"] for i in after["inputs"]] == ["minuend", "subtrahend"]
    assert [i["ref"] for i in after["inputs"]] == [i["ref"] for i in before["inputs"][::-1]]
    expected = ["G11", "B11"] if question.isascii() else ["M24", "R24"]
    assert [c["cell"] for c in answer["citations"]] == expected
    [req] = state(saver)["task"]["requirements"]
    assert req["operands"] == ["2035", "2030"]
    assert req["edit"]["result_ref"] == before["refs"]["result_ref"]
    replay = await send(application(parser, Gateway([]), saver, wire), question, "swap")
    assert replay["citations"] == answer["citations"]
    assert state(saver)["task"]["requirements"] == [req]

    # The next independent edit must use this new orientation.
    model = Gateway([reverse(wire, after), finish(wire, results)])
    answer = await send(application(parser, model, saver, wire), question, "again")
    assert answer["satisfactory"] and results[-1]["data"]["value"] == "30000"
    # The exact same inputs and wording recur on the third change, on
    # another revision. A fourth change must consume this newer revision.
    for turn, amount in [("third", "-30000"), ("fourth", "30000")]:
        model = Gateway([reverse(wire, results[-1]["data"]), finish(wire, results)])
        answer = await send(application(parser, model, saver, wire), question, turn)
        assert answer["satisfactory"] and results[-1]["data"]["value"] == amount


def _edit(proof, quote):
    return {
        "change": "swap",
        "result_ref": proof["result_ref"],
        "revision": proof["revision"],
        "quote": quote,
    }


@pytest.mark.parametrize("wire", ["native", "json"])
async def test_optional_edit_and_wrong_order_then_repair(wire):
    parser, results = Window(), []
    saver, before = await difference(parser, wire)

    def wrong(messages):
        [saved] = focus(messages)["scopes"]
        [result] = saved["results"]
        assert result["result_ref"] == before["refs"]["result_ref"]
        swap = _edit(result, SWAP[7:-1])
        args = {
            "scope": result["scope_ref"],
            "expr": {"sub": [i["ref"] for i in result["inputs"]]},
            "edit": swap,
            "interpretation": {
                "operation": "sub",
                "base_scope": result["scope_ref"],
                "grounds": [{"role": "operation", "quote": swap["quote"]}],
            },
        }
        return action(wire, "compute", args, "wrong")

    def repair(messages):
        assert previous(messages)["status"] == "invalid"
        assert not previous(messages)["fact_refs"]
        return reverse(wire, before)

    gateway = Gateway([wrong, repair, finish(wire, results)])
    answer = await send(application(parser, gateway, saver, wire), SWAP, "swap")
    assert answer["satisfactory"] and results[-1]["data"]["value"] == "-30000"
    [entry] = state(saver)["task"]["requirements"]
    assert entry["edit"]["start"] == 7 and entry["edit"]["end"] == len(SWAP) - 1


@pytest.mark.parametrize("wire", ["native", "json"])
async def test_swap_declined_without_approved_action_or_exact_sources(wire):
    parser = Window()
    saver, before = await difference(parser, wire)
    memory = state(saver)["memory"]
    proof = memory["scope_focus"][0]["results"][0]
    args = {
        "scope": before["refs"]["scope_ref"],
        "expr": {"sub": [i["ref"] for i in before["inputs"][::-1]]},
    }

    async def attempt(question=SWAP, *, change=None, **extra):
        ctx = context(parser, question)
        ctx.state = deepcopy(memory)
        ctx.client, ctx.user_id, ctx.thread_id = memory["data_v2"]["identity"][:3]
        ctx.registry = MemoryBookRegistry({"local:local": ["b1"]})
        ctx.turn_id = "repeat"
        ctx.task = {"turn": ctx.turn_id, "job": ctx.job_id, "question": question, "reads": []}
        if change:
            change(ctx.state["scope_focus"][0], ctx.state["data_v2"])
        out = await execute_data("compute", {**args, **extra}, ctx, scoped=True)
        return out, ctx

    valid, ctx = await attempt()
    assert valid["status"] == "ok" and valid["data"]["value"] == "-30000", valid
    [req] = ctx.task["requirements"]
    [fact] = valid["facts"]
    task._check_calculation(req, fact)
    # A real new handle with the same value, row and period is still not
    # the input of the accepted difference.
    replaced = deepcopy(fact)
    replaced["citations"][0]["cell"] = "ZZ88"
    replaced["inputs"][0].update(cell="ZZ88", ref=source_ref(replaced["citations"][0]))
    with pytest.raises(ValueError, match="unverified_operand_order"):
        task._check_calculation(req, replaced)

    for question in (
        "Не меняй местами уменьшаемое и вычитаемое.",
        "Менять местами вычитаемое и уменьшаемое не нужно.",
        "Do not swap the minuend and subtrahend.",
        "The minuend and the subtrahend.",
        "Укажи уменьшаемое и вычитаемое.",
        "Поменяй местами листы. Вычитаемое и уменьшаемое оставь как есть.",
    ):
        out, _ = await attempt(question)
        assert not out["facts"], (question, out)
    for fields in [
        {"quote": "вычитаемое"},
        {"occurrence": 2},
        {"revision": "req_" + "0" * 24},
        {"result_ref": "calc_" + "0" * 24},
    ]:
        out, _ = await attempt(edit={**_edit(proof, SWAP), **fields})
        assert not out["facts"]
    for change in [
        lambda p, d: p.pop("results"),
        lambda p, d: p["results"].append({**proof, "part": 2}),
        lambda p, d: p["results"][0]["inputs"].reverse(),
        lambda p, d: p["results"][0].update(revision="old"),
        lambda p, d: d["results"][proof["result_ref"]]["inputs"].reverse(),
        lambda p, d: d["obs"][args["expr"]["sub"][0]]["citation"].update(cell="Y11"),
        lambda p, d: d["identity"].__setitem__(-1, "stale"),
    ]:
        out, _ = await attempt(change=change)
        assert not out["facts"], out


class LongerForecast(Window):
    def __init__(self, english):
        super().__init__(english)
        for row in [*self.rows, *self.obs]:
            if row["label"] == self.sales:
                row["label"] = "EBITDA"
        self.sales = "EBITDA"
        last = next(o for o in self.obs if o["label"] == self.sales and o["period_id"] == "2035")
        self.obs.append(
            {
                **last,
                "period_id": "2036",
                "value": "100",
                "source": {**last["source"], "cell": "H11" if english else "L24"},
                "timeline": {
                    **last["timeline"],
                    "start_date": "2036-01-01",
                    "end_date": "2036-12-31",
                },
            }
        )


async def narrowed(wire, english):
    parser, saver = LongerForecast(english), MemorySaver()
    opening, instruction = (EN if english else RU)[:2]
    done = finish(wire, [])
    gw = Gateway(
        [
            *read(wire, parser, parser.profit, YEARS[::-1], opening),
            done,
            compute(wire, "min", saved=True, exclude=True),
            done,
        ]
    )
    app = application(parser, gw, saver, wire)
    assert (await send(app, opening, "start"))["satisfactory"]
    low = await send(app, instruction, "narrow")
    assert low["satisfactory"] and {c["period_id"] for c in low["citations"]} == set(KEPT)
    return parser, saver


@pytest.mark.parametrize("wire", ["native", "json"])
@pytest.mark.parametrize(
    "question,repeat",
    [
        ("А теперь по EBITDA", False),
        ("Now for EBITDA", False),
        ("А теперь по EBITDA за те же годы?", False),
        ("Minimum EBITDA for the same years?", False),
        ("А теперь по EBITDA. Так же убери первые два.", True),
        ("Now for EBITDA, as before exclude the first two.", True),
        ("По EBITDA так же убери первые два прогнозных года. Где минимум?", True),
        ("For EBITDA, exclude the first two forecast years as before. Minimum?", True),
    ],
)
async def test_transferring_points_and_repeating_a_rule_use_different_calendars(
    wire, question, repeat
):
    parser, saver = await narrowed(wire, question.isascii())
    results = []
    done = finish(wire, results)
    years = YEARS + ["2036"] if repeat else KEPT
    steps = [*read(wire, parser, parser.sales, years[::-1]), compute(wire, "min"), done]
    app = application(parser, Gateway(steps), saver, wire)
    answer = await send(app, question, "switch")
    assert answer["satisfactory"], (answer, results[-1])
    assert {c["label"] for c in answer["citations"]} == {"EBITDA"}
    assert {c["period_id"] for c in answer["citations"]} == set(KEPT + (["2036"] if repeat else []))
    assert results[-1]["data"]["value"] == ("100000" if repeat else "210000")


@pytest.mark.parametrize("wire", ["native", "json"])
@pytest.mark.parametrize(
    "question,years,amount",
    [
        ("А теперь по EBITDA за все годы.", YEARS + ["2036"], "100000"),
        ("Now for EBITDA for 2030–2031.", YEARS[:2], "240000"),
        ("А теперь по EBITDA.", KEPT, "210000"),
        ("Minimum EBITDA for the same years?", KEPT, "210000"),
    ],
)
async def test_proposed_base_is_not_the_new_subject(wire, question, years, amount):
    parser, saver = await narrowed(wire, question.isascii())
    results = []
    _, read_row = read(wire, parser, parser.sales, years)

    def find(messages):
        [prior] = focus(messages)["scopes"]
        goal = {"operation": "min", "base_scope": prior["scope_ref"], "grounds": []}
        if "2030" in question:
            goal["grounds"].append({"role": "keep", "quote": "2030–2031"})
        if "все годы" in question:
            goal["grounds"].append({"role": "keep", "quote": "все годы"})
        args = {"query": parser.sales, "sheet": parser.sheet, "interpretation": goal}
        return action(wire, "find_rows", args, "find")

    steps = [find, read_row, compute(wire, "min"), finish(wire, results)]
    answer = await send(application(parser, Gateway(steps), saver, wire), question, "switch")
    assert answer["satisfactory"], (answer, results)
    assert {c["period_id"] for c in answer["citations"]} == set(years)
    assert results[-1]["data"]["value"] == amount


@pytest.mark.parametrize("wire", ["native", "json"])
@pytest.mark.parametrize("question", ["А теперь по дивидендам.", "Now for dividends."])
async def test_unknown_new_measure_cannot_be_silently_replaced_by_the_old_row(wire, question):
    parser, saver = await narrowed(wire, question.isascii())
    steps = [compute(wire, "min", saved=True), finish(wire, [])]
    answer = await send(application(parser, Gateway(steps), saver, wire), question, "other")
    assert not answer["satisfactory"] and not answer["citations"]


@pytest.mark.parametrize(
    "wire,question",
    [
        ("native", "Максимум не нужен, найди минимум за те же годы."),
        ("json", "Maximum is not needed, find the minimum for the same years."),
    ],
)
async def test_rejecting_an_operation_does_not_negate_the_confirmed_window(wire, question):
    parser, saver = await narrowed(wire, question.isascii())
    results = []
    steps = [compute(wire, "min", saved=True), finish(wire, results)]
    answer = await send(application(parser, Gateway(steps), saver, wire), question, "minimum")
    assert answer["satisfactory"], (answer, results)
    assert {c["period_id"] for c in answer["citations"]} == set(KEPT)
    assert results[-1]["data"]["value"] == "6000"


@pytest.mark.parametrize(
    "wire,question",
    [
        ("native", "Не ищи минимум за те же годы."),
        ("json", "Do not find the minimum for the same years."),
    ],
)
async def test_negated_operation_cannot_inherit_previous_minimum(wire, question):
    parser, saver = await narrowed(wire, question.isascii())
    steps = [compute(wire, "min", saved=True), finish(wire, [])]
    answer = await send(application(parser, Gateway(steps), saver, wire), question, "negated")
    assert not answer["satisfactory"] and not answer["citations"]


def test_new_subject_requires_proof_of_the_inherited_calendar():
    question = "А теперь по EBITDA."
    parts = Finish(parts=[dict(quote=question, refs=["read"])])
    facts = {"read": {"part": 1, "coverage": {"required": KEPT}}}
    assignment = {"requirements": [{"part": 1, "window_change": "points"}]}
    with pytest.raises(ValueError, match="календарь"):
        check_display({}, question, parts, facts, "new", task=assignment)


@pytest.mark.parametrize(
    "wire,opening,question",
    [
        (
            "native",
            "Покажи операционную прибыль за все годы. Не используй 2032.",
            "А теперь по EBITDA.",
        ),
        (
            "json",
            "Show operating profit for all years. Do not use 2032.",
            "Show EBITDA for the same years.",
        ),
    ],
)
async def test_new_measure_does_not_grant_access_to_a_prohibited_point(wire, opening, question):
    calls = []

    class Observed(LongerForecast):
        async def get_observations(self, job, **kwargs):
            calls.append(kwargs["period_ids"])
            return await super().get_observations(job, **kwargs)

    parser, saver = Observed(opening.isascii()), MemorySaver()
    years = [key for key in YEARS if key != "2032"]
    first = [*read(wire, parser, parser.profit, years), finish(wire, [])]
    app = application(parser, Gateway(first), saver, wire)
    answer = await send(app, opening, "start")
    assert answer["satisfactory"], answer
    search, forbidden_read = read(wire, parser, parser.sales, YEARS)
    row = {}

    def attempt(messages):
        row.update(previous(messages)["data"]["rows"][0])
        return forbidden_read(messages)

    def repair(messages):
        assert not previous(messages)["facts"]
        args = {"row_ref": row["ref"], "periods": years}
        return action(wire, "read_series", args, "safe")

    steps = [search, attempt, repair, finish(wire, [])]
    answer = await send(application(parser, Gateway(steps), saver, wire), question, "next")
    assert answer["satisfactory"] and {c["period_id"] for c in answer["citations"]} == set(years)
    assert calls == [years, years]


@pytest.mark.parametrize("wire", ["native", "json"])
@pytest.mark.parametrize(
    "change",
    [
        "years",
        "sheet",
        "report",
        "currency",
        "perimeter",
        "same_report",
        "same_currency",
        "same_years",
        "implicit_years",
        "implicit_currency",
        "implicit_report",
        "linked_years",
        "linked_report",
        "linked_currency",
        "money_years",
        "money_report",
        "money_currency",
    ],
)
async def test_changing_periods_does_not_release_the_source(wire, change):
    english = wire == "json"
    parser, saver = LongerForecast(english), MemorySaver()
    modifier = change.partition("_")[0]
    implicit = modifier == "implicit"
    if modifier in {"linked", "money"}:
        change = "same_" + change.partition("_")[2]
    same = change.startswith("same_") or implicit
    change = change.removeprefix("same_").removeprefix("implicit_")
    label = parser.profit if same else "EBITDA"
    for item in parser.rows + parser.obs:
        if item["label"] == "EBITDA" and change == "sheet":
            item.get("source", item)["sheet"] = "Elsewhere"
    for obs in parser.obs:
        obs["report"] = "IFRS" if english else "МСФО"
        obs["perimeter"] = "group"
        if obs["label"] == label and obs["period_id"] in YEARS[-2:]:
            if change == "report":
                obs["report"] = "РСБУ"
            if change == "currency":
                obs["unit"] = dict(obs["unit"], currency="USD")
            if change == "perimeter":
                obs["perimeter"] = "branch"
    parser.rows.reverse()
    parser.obs.reverse()
    start = (
        'Minimum operating profit for 2030–2031 on sheet "East" under IFRS in RUB?'
        if english
        else "Минимум операционной прибыли по МСФО за 2030–2031 годы на листе «Порт» в рублях?"
    )
    model = Gateway(
        [*read(wire, parser, parser.profit, YEARS[:2]), compute(wire, "min"), finish(wire, [])]
    )
    first = await send(application(parser, model, saver, wire), start, "open")
    assert first["satisfactory"], first
    target = next(r for r in parser.rows if r["label"] == label)
    row = {"label": label, "sheet": target["sheet"]}
    q = "Now for EBITDA for 2034–2035." if english else "А теперь по EBITDA за 2034–2035 годы."

    if same:
        q = q.replace("EBITDA", "operating profit" if english else "операционной прибыли")
    if modifier == "linked":
        q = (
            "And the minimum operating profit for 2034–2035 under the same report?"
            if english
            else "А минимум операционной прибыли за 2034–2035 годы по тому же отчёту?"
        )
    if modifier == "money":
        q = (
            "Minimum operating profit for 2034–2035 in the same currency?"
            if english
            else "Минимум операционной прибыли за 2034–2035 годы в той же валюте?"
        )
    if implicit:
        q = (
            "And the minimum for 2034–2035 under the same report?"
            if english
            else "А минимум за 2034–2035 годы по тому же отчёту?"
        )

    def reduce(messages):
        body = previous(messages).get("data", {}).get("rows", [])
        if not body or not body[0].get("refs"):
            return finish(wire, [])(messages)
        refs = body[0]["refs"]
        return action(
            wire,
            "compute",
            {"scope": refs["scope_ref"], "expr": {"min": refs["series_ref"]}},
            "min",
        )

    step = action(wire, "read_table", dict(rows=[row], periods=YEARS[-2:]), "table")
    client = Gateway([step, reduce] + [finish(wire, [])] * 5)
    answer = await send(application(parser, client, saver, wire), q, "change")
    assert answer["satisfactory"] == (change == "years"), answer
    if change == "years":
        assert {c["period_id"] for c in answer["citations"]} == {"2034", "2035"}
        assert ("11" if same else "210") in answer["choices"][0]["message"]["content"]


@pytest.mark.parametrize("wire", ["native", "json"])
@pytest.mark.parametrize("prior", [False, True])
@pytest.mark.parametrize("label", ["Same-store sales", "Same‑store sales"])
async def test_hyphenated_book_label_does_not_inherit_a_calendar(wire, prior, label):
    parser, saver = Window(), MemorySaver()
    for item in parser.rows + parser.obs:
        if item["label"] == parser.sales:
            item["label"] = label
    parser.rows.reverse()
    if prior:
        steps = [*read(wire, parser, parser.profit, YEARS[:2]), finish(wire, [])]
        first = await send(
            application(parser, Gateway(steps), saver, wire),
            "Покажи операционную прибыль за 2030–2031 годы.",
            "prior",
        )
        assert first["satisfactory"]
    title = f"«{label}»" if wire == "json" else label
    steps = [*read(wire, parser, label, YEARS[-2:]), finish(wire, [])]
    answer = await send(
        application(parser, Gateway(steps), saver, wire),
        f"Покажи {title} за 2034–2035 годы.",
        "current",
    )
    assert answer["satisfactory"], answer
    assert {(c["label"], c["period_id"]) for c in answer["citations"]} == {
        (label, year) for year in YEARS[-2:]
    }


@pytest.mark.parametrize("wire", ["native", "json"])
@pytest.mark.parametrize(
    "english,russian",
    [
        ("Now the same, but {}", "Теперь то же, но {}"),
        ("Now the same but {}", "Теперь то же но {}"),
        ("Same {}", "То же {}"),
        ("Under the same report, but {}", "По тому же отчёту, но {}"),
    ],
)
@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("keep_old", [False, True])
async def test_retaining_the_source_does_not_cancel_a_component_change(
    wire, english, russian, reverse, keep_old
):
    from tests.test_v2_scope_dialogue import YEARS as periods
    from tests.test_v2_selection_recovery import TwoMeasures, reread

    en = wire == "json"
    old, new = (
        ("Wholesale price without VAT", "Wholesale price with VAT")
        if en
        else ("Оптовая цена без НДС", "Оптовая цена с НДС")
    )
    if reverse:
        old, new = new, old
    parser, saver = TwoMeasures(label=new), MemorySaver()
    parser.rows[0]["label"], parser.rows[1]["label"] = old, new
    for rows, label in ((parser.obs, old), (parser.revenue, new)):
        for cell in rows:
            cell.update(label=label, report="IFRS" if en else "МСФО")
    if en:
        parser.rows.reverse()
    q = f"Show {old} for 2023–2027." if en else f"Покажи {old} за 2023–2027 годы."
    component = (
        ("without VAT" if reverse else "with VAT") if en else ("без НДС" if reverse else "с НДС")
    )
    other = (english if en else russian).format(component) + "."
    proposed = old if keep_old else new
    done = finish(wire, [])
    gw = Gateway(
        [reread(wire, periods, old)[0], done, reread(wire, periods, proposed)[0]] + [done] * 5
    )
    app = application(parser, gw, saver, wire)
    assert (await send(app, q, "first"))["satisfactory"]
    result = await send(app, other, "second")
    assert result["satisfactory"] != keep_old
    assert {c["label"] for c in result["citations"]} == (set() if keep_old else {new})


@pytest.mark.parametrize("wire", ["native", "json"])
@pytest.mark.parametrize("omit_needed", [False, True])
async def test_same_report_checks_only_the_eligible_forecast_points(wire, omit_needed):
    from tests.test_v2_scope_dialogue import OPEN, Annual
    from tests.test_v2_scope_dialogue import YEARS as periods
    from tests.test_v2_scope_dialogue import read as read_all
    from tests.test_v2_selection_recovery import reread

    parser = Annual(reverse=wire == "json")
    for cell in parser.obs:
        cell["report"] = "IFRS"
    q = (
        "Under the same report keep forecast and exclude the first year. Where is the minimum?"
        if wire == "json"
        else "По тому же отчёту оставь прогноз и убери первый год. Где минимум?"
    )

    def propose(messages):
        rows = (previous(messages).get("data") or {}).get("rows", [])
        if not rows or not rows[0].get("refs"):
            return finish(wire, [])(messages)
        refs = rows[0]["refs"]
        [count] = focus(messages)["parameters"]
        steps = [
            {"keep": {"phase": "forecast"}},
            {"exclude": {"first": count, "from": "selection", "by": "year"}},
        ]
        return action(
            wire,
            "compute",
            dict(scope=refs["scope_ref"], expr=dict(min=refs["series_ref"]), select=steps),
            "min",
        )

    keys = periods[:2] + periods[3:] if omit_needed else periods
    done = finish(wire, [])
    gw = Gateway([*read_all(wire), done, reread(wire, keys)[0], propose] + [done] * 5)
    app = application(parser, gw, MemorySaver(), wire)
    assert (await send(app, OPEN, "open"))["satisfactory"]
    result = await send(app, q, "change")
    assert result["satisfactory"] != omit_needed
    assert {c["period_id"] for c in result["citations"]} == (
        set() if omit_needed else set(periods[2:])
    )
