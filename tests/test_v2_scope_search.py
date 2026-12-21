"""A search hint is not proof of the source or of the extent of a series."""

import pytest
from langgraph.checkpoint.memory import MemorySaver

from tests.test_v2_engine import Gateway
from tests.test_v2_scope_dialogue import action, application, finish, focus, previous, send
from tests.test_v2_scope_sources import WEST, YEARS, Regions


@pytest.mark.parametrize("wire", ["native", "json"])
@pytest.mark.parametrize("repeat", [True, False])
@pytest.mark.parametrize(
    "question,alias",
    [
        ("Покажи продажи за 2043 год с листа «Запад».", "Продажи"),
        ('Show sales in 2043 from the "Запад" worksheet.', "Sales"),
    ],
)
async def test_refine_to_published_label(wire, question, alias, repeat):
    goal = dict(quote=question, label=alias, periods=["2043"])
    first = dict(task=[goal], query=alias)
    second = dict(query=alias, alternatives=["Выручка"])
    if repeat:
        second["task"] = [dict(goal, label="Выручка")]
    results = []

    def read(messages):
        lookup = previous(messages)
        assert lookup["status"] == "ok", lookup
        [row] = [r for r in lookup["data"]["rows"] if r["selectable"]]
        args = dict(part=1, row_ref=row["ref"], periods=["2043"])
        return action(wire, "read_series", args, "read")

    parser = Regions()
    if wire == "json":
        parser.rows.reverse()
        parser.obs.reverse()
    plan = [
        action(wire, "find_rows", first, "find"),
        action(wire, "find_rows", second, "refine"),
        read,
        finish(wire, results),
    ]
    answer = await send(application(parser, Gateway(plan), MemorySaver(), wire), question, "find")
    assert answer["satisfactory"], results
    [c] = answer["citations"]
    assert (c["sheet"], c["cell"], c["value"], c["period_id"], c["label"]) == (
        "Запад",
        "K18",
        "15",
        "2043",
        "Выручка",
    )


@pytest.mark.parametrize("wire", ["native", "json"])
@pytest.mark.parametrize("gap", [False, True])
@pytest.mark.parametrize("window", ["все годы", "2041–2044"])
async def test_reduction_over_two_pages_of_one_source(wire, gap, window):
    q = f"Найди минимум выручки за {window} на листе «Запад»."
    parser = Regions()
    if gap:
        parser.obs[6]["value_status"] = "empty"
        parser.obs[6]["value"] = None
    pages = [YEARS[::2], YEARS[1::2]]
    if wire == "json":
        pages.reverse()
    task = [dict(quote=q, **WEST)]
    plan = [
        action(wire, "read_table", dict(rows=[WEST], periods=keys, task=task), f"read{i}")
        for i, keys in enumerate(pages)
    ]
    results = []

    def compute(messages):
        [row] = previous(messages)["data"]["rows"]
        refs = row["refs"]
        request = dict(scope=refs["scope_ref"], expr={"min": refs["series_ref"]})
        return action(wire, "compute", request, "reduce")

    plan.extend([compute, finish(wire, results)])
    answer = await send(application(parser, Gateway(plan), MemorySaver(), wire), q, "min")
    assert answer["satisfactory"] == (not gap), results
    proof = results[0]["data"]
    assert set(proof["coverage"]["unknown"]) == ({"2043"} if gap else set())
    if not gap:
        assert proof["periods"] == ["2043"] and proof["value"] == "15000"
        assert {c["cell"] for c in answer["citations"]} == {"F18", "K18", "L18", "X18"}


@pytest.mark.parametrize("wire", ["native", "json"])
async def test_pages_form_one_confirmed_selection_for_followup(wire):
    q = 'Show sales for all years on sheet "Запад".'
    task = [dict(quote=q, label="Sales")]
    plan = [
        action(wire, "read_table", dict(rows=[WEST], periods=keys, task=task), f"read{i}")
        for i, keys in enumerate([YEARS[:2], YEARS[2:]])
    ]
    current = []

    def show_both(messages):
        refs = previous(messages[:-2])["fact_refs"] + previous(messages)["fact_refs"]
        return action(wire, "finish", {"parts": [dict(quote=q, refs=refs)]}, "both")

    def compute(messages):
        current.extend(focus(messages)["scopes"])
        refs = current[0]
        args = dict(scope=refs["scope_ref"], expr={"min": refs["series_ref"]})
        return action(wire, "compute", args, "calc")

    plan.extend([show_both, compute, finish(wire, [])])
    app = application(Regions(), Gateway(plan), MemorySaver(), wire)
    answer = await send(app, q, "pages")
    assert answer["satisfactory"]
    follow = await send(app, "Which year had the lowest sales on that selection?", "follow")
    assert len(current) == 1 and set(current[0]["selected"]) == set(YEARS), current
    assert follow["satisfactory"] and {c["cell"] for c in follow["citations"]} == {
        "F18",
        "K18",
        "L18",
        "X18",
    }


@pytest.mark.parametrize("wire", ["native", "json"])
@pytest.mark.parametrize("computed", [True, False])
async def test_rejected_hint_cannot_supply_a_fact_or_computation(wire, computed):
    q = "Сравни тарифы за 2041–2044 годы." + (" Где минимум?" if computed else "")
    parser = Regions()
    for obj in [*parser.rows, *parser.obs]:
        obj["label"] = "Тарифы" if obj["row_key"] == "west" else "Себестоимость"
    history = []

    def candidate(i):
        row = parser.rows[i]
        goal = dict(quote=q, label=row["label"], periods=YEARS)
        args = dict(task=[goal], rows=[dict(sheet=row["sheet"], label=row["label"])], periods=YEARS)
        return action(wire, "read_table", args, f"read{i}")

    def calculate(i):
        def compute(messages):
            [row] = previous(messages)["data"]["rows"]
            refs = row["refs"]
            args = dict(scope=refs["scope_ref"], expr={"min": refs["series_ref"]})
            return action(wire, "compute", args, f"calc{i}")

        return compute

    def retry(messages):
        history.append(previous(messages))
        return candidate(1)

    def stale(messages):
        history.append(previous(messages))
        return action(
            wire, "finish", {"parts": [dict(quote=q, refs=history[0]["fact_refs"])]}, "stale"
        )

    def correct(messages):
        history.append(previous(messages))
        return action(
            wire, "finish", {"parts": [dict(quote=q, refs=history[1]["fact_refs"])]}, "ok"
        )

    plan = [candidate(0)]
    if computed:
        plan.append(calculate(0))
    plan.append(retry)
    if computed:
        plan.append(calculate(1))
    plan.extend([stale, correct])
    answer = await send(application(parser, Gateway(plan), MemorySaver(), wire), q, "switch")
    assert history[0]["fact_refs"] and history[1]["fact_refs"]
    assert history[2]["code"] == "source_no_longer_matches_task"
    assert answer["satisfactory"] and {c["sheet"] for c in answer["citations"]} == {"Запад"}


@pytest.mark.parametrize(
    "question,alias",
    [
        ("Покажи продажи без субсидий", "Продажи"),
        ("Покажи выручку без субсидий", "Выручка"),
        ("Show sales excluding subsidies", "Sales"),
        ("Покажи продажи в разделе «Розница»", "Продажи"),
        ('Show sales in section "Retail"', "Sales"),
        ("Покажи продажи по группе", "Продажи"),
        ("Show actual sales", "Sales"),
        ("Покажи продажи в стрессовом сценарии", "Продажи"),
        ("Show sales in USD", "Sales"),
    ],
)
async def test_alias_cannot_drop_an_explicit_condition(question, alias):
    q = question + " — 2043, лист «Запад»."
    parser = Regions()
    parser.rows[1]["label_path"] = ["Опт"]
    args = dict(rows=[WEST], periods=["2043"], task=[dict(quote=q, label=alias)])
    plan = [action("native", "read_table", args, "read"), finish("native", [])]
    answer = await send(application(parser, Gateway(plan), MemorySaver(), "native"), q, "read")
    assert not answer["satisfactory"] and not answer["citations"]


@pytest.mark.parametrize("rival", ["Продажи", "Revenue"])
@pytest.mark.parametrize("reverse", [True, False])
async def test_alias_cannot_hide_a_competing_title(rival, reverse):
    q = "Покажи продажи за 2043 на листе «Запад»."
    parser = Regions()
    parser.rows.append(dict(parser.rows[1], row_key="competitor", label=rival))
    if reverse:
        parser.rows.reverse()
    request = dict(rows=[WEST], periods=["2043"], task=[dict(quote=q, label="Продажи")])
    plan = [action("json", "read_table", request, "read"), finish("json", [])]
    answer = await send(application(parser, Gateway(plan), MemorySaver(), "json"), q, "aliases")
    assert not answer["satisfactory"] and not answer["citations"] and not parser.lookups


@pytest.mark.parametrize(
    "change",
    [
        {"scenario": "stress"},
        {"report": "IFRS"},
        {"perimeter": "branch"},
        {"unit": {"kind": "money", "currency": "EUR", "scale": "k"}},
        {"unit": {"kind": "money", "currency": "RUB", "scale": "m"}, "scale_factor": 1000000},
    ],
)
async def test_incompatible_pages_cannot_be_pooled(change):
    q = "Покажи продажи за все годы на листе «Запад»."
    parser = Regions()
    for obs in parser.obs:
        if obs["period_id"] in YEARS[2:]:
            obs.update(change)
    plan = [
        action("native", "read_table", dict(rows=[WEST], periods=keys), f"read{i}")
        for i, keys in enumerate([YEARS[:2], YEARS[2:]])
    ]

    def show_both(messages):
        refs = previous(messages[:-2])["fact_refs"] + previous(messages)["fact_refs"]
        return action("native", "finish", {"parts": [dict(quote=q, refs=refs)]}, "both")

    plan.extend([show_both, finish("native", [])])
    answer = await send(application(parser, Gateway(plan), MemorySaver(), "native"), q, "pages")
    assert not answer["satisfactory"]


async def test_alias_keeps_refs_strict():
    q = "Покажи продажи за 2043 на листе «Запад»."
    request = dict(rows=[WEST], periods=["2043"], task=[dict(quote=q, label="Продажи")])
    plan = [action("native", "read_table", request, "read"), finish("native", [])]
    app = application(Regions(), Gateway(plan), MemorySaver(), "native", "refs")
    answer = await send(app, q, "legacy")
    assert not answer["satisfactory"] and not answer["citations"]


@pytest.mark.parametrize("mode", ["alias", "published", "omitted", "correction"])
@pytest.mark.parametrize(
    "query,allowed",
    [
        ("Покажи продажи за 2043 год", True),
        ("Сколько составили продажи за 2043 год", True),
        ("Каковы продажи за 2043 год", True),
        ("Покажи розничные продажи за 2043 год", False),
        ("Покажи продажи в розницу за 2043 год", False),
        ("Покажи продажи за 2043 год в розницу", False),
        ("Покажи продажи за 2043 год без субсидий", False),
        ("Покажи продажи на экспорт за 2043 год", False),
        ("Покажи рентабельность продаж за 2043 год", False),
        ("Найди минимум себестоимости продаж за все годы", False),
        ("Show sales in 2043", True),
        ("What were sales in 2043", True),
        ("How much revenue did we earn in 2043", True),
        ("Show retail sales in 2043", False),
        ("Show sales in 2043 excluding taxes", False),
        ("Minimum cost of sales for all years", False),
        ("Show return on sales in 2043", False),
    ],
)
async def test_alias_requires_the_whole_analyst_measure(mode, query, allowed):
    english = query.isascii()
    wire = "json" if english else "native"
    q = query + (' from sheet "Запад".' if english else " на листе «Запад».")
    alias = "Sales" if english else "Продажи"
    parser = Regions()
    parser.rows[1]["label_path"] = ["Опт"]
    if english:
        parser.rows.reverse()
        parser.obs.reverse()
    minimum = query.startswith(("Найди", "Minimum"))
    lookup = dict(query=alias)
    args = dict(rows=[WEST], periods=YEARS if minimum else ["2043"])
    if mode == "correction":
        lookup.update(query="Тарифы", task=[dict(quote=q, label="Тарифы")])
        args["task"] = [dict(quote=q, label="Выручка")]
    elif mode != "omitted":
        lookup["task"] = [dict(quote=q, label=alias if mode == "alias" else "Выручка")]
    done = finish(wire, [])

    def calculate(messages):
        read = previous(messages)
        if not minimum or not read.get("fact_refs"):
            return done(messages)
        refs = read["data"]["rows"][0]["refs"]
        calc = dict(scope=refs["scope_ref"], expr={"min": refs["series_ref"]})
        return action(wire, "compute", calc, "min")

    plan = [
        action(wire, "find_rows", lookup, "find"),
        action(wire, "read_table", args, "read"),
        calculate,
        done,
        done,
    ]
    answer = await send(application(parser, Gateway(plan), MemorySaver(), wire), q, "measure")
    assert answer["satisfactory"] == allowed, answer
    if allowed:
        [c] = answer["citations"]
        assert (c["label"], c["cell"], c["value"]) == ("Выручка", "K18", "15")
    else:
        assert not answer["citations"] and not parser.lookups


@pytest.mark.parametrize(
    "label,ask,allowed",
    [
        ("Операционная прибыль", "операционную прибыль", True),
        ("Операционная прибыль", "долю операционной прибыли", False),
        ("Розничные продажи", "себестоимость розничных продаж", False),
        ("Себестоимость розничных продаж", "себестоимость розничных продаж", True),
        ("Net revenue", "net revenue growth", False),
        ("Чистый долг", "net debt", True),
        ("Net debt", "чистый долг", True),
        ("Чистый долг", "debt", False),
        ("Debt", "чистый долг", False),
        ("Чистый долг", "net debt to EBITDA", False),
        ("Retail sales", "cost of retail sales", False),
        ("Retail sales", "retail sales", True),
        ("Cost of retail sales", "cost of retail sales", True),
    ],
)
async def test_replacement_must_match_the_whole_compound_title(label, ask, allowed):
    parser = Regions()
    for entry in parser.rows + parser.obs:
        entry["label"] = label if entry["row_key"] == "west" else "Тарифы"
    q = f"Show {ask} in 2043." if ask.isascii() else f"Покажи {ask} за 2043 год."
    lookup = dict(query="Тарифы", task=[dict(quote=q, label="Тарифы")])
    row = dict(sheet=WEST["sheet"], label=label)
    args = dict(rows=[row], periods=["2043"], task=[dict(quote=q, label=label)])
    done = finish("native", [])
    plan = [
        action("native", "find_rows", lookup, "find"),
        action("native", "read_table", args, "read"),
        done,
        done,
    ]
    answer = await send(application(parser, Gateway(plan), MemorySaver(), "native"), q, "measure")
    assert answer["satisfactory"] is allowed, answer
    assert [c["label"] for c in answer["citations"]] == ([label] if allowed else [])


@pytest.mark.parametrize("label", ["Чистый долг", "Net debt"])
@pytest.mark.parametrize(
    "q",
    [
        "На сколько процентов изменился «Чистый долг к капиталу» в 2043 году к 2041 году?",
        "На сколько процентов изменился чистый долг к активам в 2043 по сравнению с 2041 годом?",
        'Find the percentage change of "Net debt relative to equity" in 2043 relative to 2041.',
        "На сколько процентов изменился «Чистый долг / Капитал» в 2043 году к 2041 году?",
        "Find the percentage change of net debt to equity in 2043 relative to 2041.",
    ],
)
async def test_comparison_base_cannot_erase_ratio_denominator(q, label):
    parser, wire = Regions(), "native"
    for row in parser.rows + parser.obs:
        row["label"] = label if row["row_key"] == "west" else "Долг"
    args = dict(rows=[dict(sheet=WEST["sheet"], label=label)], periods=["2043", "2041"])
    done = finish(wire, [])
    steps = [action(wire, "read_table", args, "read"), done, done]
    app = application(parser, Gateway(steps), MemorySaver(), wire)
    reply = await send(app, q, "ratio")
    assert not reply["satisfactory"] and not parser.lookups


@pytest.mark.parametrize("wire", ["native", "json"])
@pytest.mark.parametrize("full", [False, True])
async def test_endpoint_measure_is_checked_even_outside_the_alias_dictionary(wire, full):
    parser = Regions()
    label = "Loans / Assets" if full else "Loans"
    for row in parser.rows + parser.obs:
        row["label"] = label if row["row_key"] == "west" else "Other"
    if full:
        for obs in parser.obs:
            if obs["row_key"] == "west":
                obs.update(unit={"kind": "ratio", "scale": "unit"}, scale_factor=1)
    q = "What is the percentage change of Loans / Assets in 2043 relative to 2041?"
    args = dict(rows=[dict(sheet=WEST["sheet"], label=label)], periods=["2043", "2041"])
    done = finish(wire, [])

    def change(messages):
        result = previous(messages)
        if not result.get("fact_refs"):
            return done(messages)
        [row] = result["data"]["rows"]
        inputs = [row["coverage"]["bound"][k] for k in args["periods"]]
        calc = dict(scope=row["refs"]["scope_ref"], expr={"pct_change": inputs})
        return action(wire, "compute", calc, "change")

    steps = [action(wire, "read_table", args, "read"), change, done, done, done]
    app = application(parser, Gateway(steps), MemorySaver(), wire)
    reply = await send(app, q, "source")
    assert bool(parser.lookups) is full
    assert reply["satisfactory"] is full
    assert {c["cell"] for c in reply["citations"]} == ({"K18", "X18"} if full else set())


@pytest.mark.parametrize("wire", ["native", "json"])
@pytest.mark.parametrize(
    "question,allowed",
    [
        ("Как изменился показатель с 2041 по 2044 год в процентах?", True),
        ("А на сколько процентов она изменилась в 2044 году к 2041 году?", True),
        ("And the percentage change from 2041 to 2044?", True),
        ("By what percent did revenue increase from 2041 to 2044?", True),
        ("By what percent did revenue grow from 2041 to 2044?", True),
        ("How did revenue change from 2041 to 2044 in percent?", True),
        ("By what percent did revenue to equity increase from 2041 to 2044?", False),
        ("На сколько процентов выросла выручка в 2044 году к 2041 году?", True),
        ("На сколько процентов выросла выручка / активы в 2044 к 2041?", False),
        ("And the percentage change of reserves from 2041 to 2044?", False),
    ],
)
async def test_bound_endpoint_inputs_only_fill_an_omitted_subject(wire, question, allowed):
    parser, results = Regions(), []
    args = dict(rows=[WEST], periods=YEARS)
    done = finish(wire, results)

    def change(messages):
        [row] = results[0]["data"]["rows"]
        [saved] = focus(messages)["scopes"]
        inputs = [row["coverage"]["bound"][k] for k in ("2044", "2041")]
        calc = dict(scope=saved["scope_ref"], expr={"pct_change": inputs})
        return action(wire, "compute", calc, "change")

    steps = [action(wire, "read_table", args, "read"), done, change, done, done, done]
    app = application(parser, Gateway(steps), MemorySaver(), wire)
    opening = "Покажи выручку за 2041–2044 годы с листа «Запад»."
    assert (await send(app, opening, "series"))["satisfactory"]
    reply = await send(app, question, "change")
    assert reply["satisfactory"] is allowed, results[-1]
    assert {c["cell"] for c in reply["citations"]} == ({"F18", "X18"} if allowed else set())


@pytest.mark.parametrize("measure", ["выручку нетто", "выручку от экспорта"])
async def test_correction_cannot_reduce_full_title_to_a_shared_word(measure):
    q = f"Покажи {measure} за 2043 год на листе «Запад»."
    lookup = dict(query="Тарифы", task=[dict(quote=q, label="Тарифы")])
    args = dict(rows=[WEST], periods=["2043"], task=[dict(quote=q, label="Выручка")])
    results = []
    plan = [
        action("native", "find_rows", lookup, "find"),
        action("native", "read_table", args, "read"),
        finish("native", results),
    ]
    answer = await send(
        application(Regions(), Gateway(plan), MemorySaver(), "native"), q, "correct"
    )
    assert not answer["satisfactory"] and not answer["citations"]
    assert results[0]["code"] == "task_changed_during_turn"


@pytest.mark.parametrize("wire", ["native", "json"])
@pytest.mark.parametrize("bans", [False, True])
async def test_new_lookup_after_unconfirmed_read_preserves_bans_and_section(wire, bans):
    q = "Продажи в разделе «Опт» на листе «Запад» за 2041–2044."
    if bans:
        q += " Не используй 2042. Не показывай 2044."
    parser = Regions()
    parser.rows[1]["label_path"] = ["Опт"]
    goal = dict(quote=q, label="Продажи", periods=YEARS)
    if bans:
        goal.update(forbidden_inputs=["2042"], excluded_outputs=["2044"])
    first = dict(rows=[dict(WEST, currency="USD")], periods=YEARS, task=[goal])
    second = dict(query="Выручка", section="Опт", task=[dict(goal, label="Выручка")])
    results = []

    def read(messages):
        results.append(previous(messages[:-2]))
        [row] = [r for r in previous(messages)["data"]["rows"] if r["selectable"]]
        return action(wire, "read_series", dict(part=1, row_ref=row["ref"], periods=YEARS), "read")

    plan = [
        action(wire, "read_table", first, "wrong"),
        action(wire, "find_rows", second, "refine"),
        read,
        finish(wire, results),
        finish(wire, []),
    ]
    answer = await send(application(parser, Gateway(plan), MemorySaver(), wire), q, "retry")
    assert not results[0]["fact_refs"]
    if bans:
        assert not answer["satisfactory"] and not answer["citations"]
        assert not parser.lookups
    else:
        assert answer["satisfactory"]
        assert {c["period_id"] for c in answer["citations"]} == set(YEARS)
