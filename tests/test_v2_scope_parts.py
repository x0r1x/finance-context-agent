"""An answer can reuse a proof of an extremum, not a fragment of its input series."""

import pytest

from finance_context_agent.v2.runtime import Finish
from finance_context_agent.v2.task import accept_task, check_answer
from finance_context_agent.v2.tools.data_contract import Gap, Subject
from finance_context_agent.v2.tools.scope_request import (
    all_years,
    requests_matches,
    requests_series,
)
from finance_context_agent.v2.tools.scope_select import expected_steps
from tests.test_v2_scope_dialogue import (
    LABEL,
    LOW,
    OPEN,
    YEARS,
    Annual,
    Gateway,
    MemorySaver,
    action,
    application,
    finish,
    previous,
    read,
    reduce,
    send,
)
from tests.test_v2_scoped_compute import run, snapshot


@pytest.mark.parametrize("wire", ["native", "json"])
@pytest.mark.parametrize(
    "question,shown,ok",
    [
        ("Когда максимум EBITDA без субсидий за 2023–2027 годы?", "2024", True),
        ("Highest EBITDA across all years?", "2024", True),
        ("Highest EBITDA across all years?", "all", True),
        ("Highest EBITDA across all years?", "2023", False),
        ("Покажи весь ряд EBITDA и найди максимум.", "2024", False),
        ("Show the entire EBITDA series and the maximum.", "2024", False),
        ("Покажи значения EBITDA за каждый год и найди максимум.", "2024", False),
        ("Покажи значения EBITDA за 2023–2027 годы и найди максимум.", "2024", False),
        ("Show EBITDA for 2023–2027 and give the maximum.", "2024", False),
        ("Show EBITDA for each year and give the maximum.", "2024", False),
        ("Найди максимум EBITDA без субсидий. Перечисли значения за все годы.", "2024", False),
        (
            "Максимум EBITDA за все фактические годы. Максимум EBITDA за все прогнозные годы.",
            "2024",
            False,
        ),
    ],
)
async def test_only_a_winning_point_supports_the_calculation(wire, question, shown, ok):
    parser = Annual(reverse=wire == "json")
    result = []
    args = {"rows": [{"label": LABEL, "sheet": "Баланс"}], "periods": YEARS}

    def calculate(messages):
        table = previous(messages)
        [row] = table["data"]["rows"]
        if shown == "all":
            result.extend(table["fact_refs"])
        else:
            result.append(table["fact_refs"][YEARS.index(shown)])
        refs = row["refs"]
        args = {"scope": refs["scope_ref"], "expr": {"max": refs["series_ref"]}}
        return action(wire, "compute", args, "calc")

    def done(messages):
        refs = previous(messages)["fact_refs"]
        item = {"quote": question, "refs": [*result, *refs]}
        return action(wire, "finish", {"parts": [item]}, "done")

    gap = action(wire, "finish", {"parts": [{"quote": question, "missing": True}]}, "gap")
    model = Gateway([action(wire, "read_table", args, "read"), calculate, done, gap])
    answer = await send(application(parser, model, MemorySaver(), wire), question, "turn")
    assert answer["satisfactory"] is ok
    if ok:
        assert not answer["gaps"]
        assert {c["cell"] for c in answer["citations"]} == set(parser.cells.values())
        for year in YEARS if shown == "all" else [shown]:
            assert parser.cells[year] in answer["choices"][0]["message"]["content"]


@pytest.mark.parametrize("wire", ["native", "json"])
async def test_one_extremum_cannot_answer_two_phase_specific_questions(wire):
    quotes = ["Максимум EBITDA за все фактические годы.", "Максимум EBITDA за все прогнозные годы."]
    args = {"rows": [{"label": LABEL, "sheet": "Баланс"}], "periods": YEARS}

    def calc(messages):
        refs = previous(messages)["data"]["rows"][0]["refs"]
        call = {"scope": refs["scope_ref"], "expr": {"max": refs["series_ref"]}}
        return action(wire, "compute", call, "calc")

    def reuse(messages):
        refs = previous(messages).get("fact_refs", [])
        items = [dict(quote=s, refs=refs, missing=not refs) for s in quotes]
        return action(wire, "finish", dict(parts=items), "split")

    done = finish(wire, [])
    model = Gateway([action(wire, "read_table", args, "read"), calc, reuse, done, done])
    app = application(Annual(first=65), model, MemorySaver(), wire)
    assert not (await send(app, " ".join(quotes), "two"))["satisfactory"]


@pytest.mark.parametrize("wire", ["native", "json"])
async def test_one_reduction_cannot_prove_the_same_operation_on_two_measures(wire):
    q = "Найди максимум EBITDA без субсидий. Найди максимум выручки."
    args = {"rows": [{"label": LABEL, "sheet": "Баланс"}], "periods": YEARS}
    results = []
    done = finish(wire, results)

    def attempt(messages):
        rows = (previous(messages).get("data") or {}).get("rows", [])
        if not rows or not rows[0].get("refs"):
            return done(messages)
        refs = rows[0]["refs"]
        calc = {"scope": refs["scope_ref"], "expr": {"max": refs["series_ref"]}}
        return action(wire, "compute", calc, "calc")

    gateway = Gateway([action(wire, "read_table", args, "read"), attempt, done, done, done])
    app = application(Annual(), gateway, MemorySaver(), wire)
    assert not (await send(app, q, "both"))["satisfactory"]


@pytest.mark.parametrize("wire", ["native", "json"])
@pytest.mark.parametrize(
    "first,second",
    [
        ("Найди минимум EBITDA за всю модель.", "Если сумма повторяется, перечисли все годы."),
        ("Find the lowest EBITDA over all years.", "If tied, list all years."),
    ],
)
async def test_ties_are_the_complete_result_of_one_calculation(wire, first, second):
    parser = Annual(first=65, reverse=wire == "json")
    task = [{"quote": q, "label": LABEL} for q in (first, second)]
    row = {"label": LABEL, "sheet": "Баланс", "part": 1}
    args = {"task": task, "rows": [row], "periods": YEARS}

    def calculate(messages):
        refs = previous(messages)["data"]["rows"][0]["refs"]
        args = {"scope": refs["scope_ref"], "expr": {"min": refs["series_ref"]}}
        return action(wire, "compute", args, "calc")

    def done(messages):
        out = previous(messages)
        assert out["status"] == "ok", out
        assert out["data"]["periods"] == ["2023", "2025"]
        parts = [{"quote": q, "refs": out["fact_refs"]} for q in (first, second)]
        return action(wire, "finish", {"parts": parts}, "done")

    model = Gateway([action(wire, "read_table", args, "read"), calculate, done])
    answer = await send(
        application(parser, model, MemorySaver(), wire), first + " " + second, "turn"
    )
    assert answer["satisfactory"]
    text = answer["choices"][0]["message"]["content"]
    for year in ("2023", "2025"):
        assert f"{year} (Баланс!{parser.cells[year]})" in text


@pytest.mark.parametrize("wire", ["native", "json"])
async def test_repeat_ties_on_saved_selection_then_restore_the_full_axis(wire):
    parser, results = Annual(first=90, reverse=True), []
    done = finish(wire, results)
    model = Gateway(
        [
            *read(wire),
            done,
            reduce(wire, "min", exclude=True),
            done,
            reduce(wire, "min"),
            done,
            reduce(wire, "max", parent=True),
            done,
        ]
    )
    app = application(parser, model, MemorySaver(), wire)
    assert (await send(app, OPEN, "open"))["satisfactory"]
    assert (await send(app, LOW, "minimum"))["satisfactory"]
    repeated = await send(app, "Какие годы разделили минимум? Покажи их оба.", "repeat")
    assert repeated["satisfactory"]
    assert results[-1]["data"]["periods"] == ["2023", "2026"]
    assert {c["period_id"] for c in repeated["citations"]} == {"2023", "2026", "2027"}
    restored = await send(app, "Верни все годы и найди максимум.", "restore")
    assert restored["satisfactory"]
    assert {c["period_id"] for c in restored["citations"]} == set(YEARS)
    assert results[-1]["data"]["value"] == "120000000"


def test_selection_is_not_permission_to_hide_outputs():
    q = "Минимум EBITDA без субсидий за 2023–2027 без первых двух прогнозных лет?"
    task = {"turn": "calc"}
    proposal = Subject(quote=q, periods=YEARS, excluded_outputs=YEARS[-2:])
    with pytest.raises(Gap, match="excluded_outputs"):
        accept_task(task, [proposal], q, scoped=True)
    task = accept_task(task, [Subject(quote=q, periods=YEARS)], q, scoped=True)
    st, refs, _, coverage = snapshot(quote=q)
    task["reads"] = [coverage]
    out = run(st, refs, q, expected_steps(q, origin="selection"), task=task)
    assert out["status"] == "ok"
    assert out["data"]["coverage"]["used"] == ["2023", "2026", "2027"]
    for field, clause in [
        ("excluded_outputs", "Не показывай 2032."),
        ("forbidden_inputs", "Do not use 2032."),
    ]:
        part = Subject(quote=clause, **{field: ["2032"]})
        assert accept_task({}, [part], clause, scoped=True)["parts"][0][field] == ["2032"]


def test_two_requests_on_the_same_measure_are_not_one_result():
    first = "Проверь, росла ли EBITDA."
    second = "Выведи ряд и назови годы снижения."
    st, refs, bound, coverage = snapshot(quote=first)
    coverage["label"] = LABEL
    st["series"][refs["series_ref"]]["coverage"] = coverage
    parts = [{"quote": q, "label": LABEL, "periods": YEARS} for q in (first, second)]
    question = first + " " + second
    task = {"turn": "calc", "reads": [coverage], "parts": parts, "question": question}
    calc = run(st, refs, question, expr={"sub": [bound["2025"], bound["2024"]]}, task=task)
    [proof] = calc["facts"]
    assert proof["parts"] == [1] and proof["missing_keys"]
    items = Finish(parts=[{"quote": q, "refs": ["calc"]} for q in (first, second)])
    with pytest.raises(ValueError, match="requested_series_not_displayed"):
        check_answer(task, items, {"calc": proof})


def test_listing_ties_does_not_reset_a_selection_or_cancel_a_table():
    tail = "If the value repeats, list all years."
    assert requests_matches(tail)
    assert not all_years("Keep forecast. Minimum? " + tail)
    assert not requests_series("Minimum? " + tail)
    assert requests_series("Show the series. Minimum? " + tail)
    assert not requests_matches("Если сумма повторится, перечисли все годы из отчёта МСФО.")


def test_ties_and_extremum_must_refer_to_the_same_calculation():
    first, tail = "Минимум EBITDA?", "При совпадении укажи все годы."
    parts = [{"quote": first}, {"quote": tail}]
    task = {"turn": "calc", "parts": parts, "question": first + " " + tail}
    st, refs, _, _ = snapshot(quote=first)
    fact = run(st, refs, task["question"], task=task)["facts"][0]
    assert fact["matches_part"] == 2
    finish = Finish(parts=[{"quote": first, "refs": ["a"]}, {"quote": tail, "refs": ["b"]}])
    with pytest.raises(ValueError, match="wrong_task_part"):
        check_answer(task, finish, {"a": fact, "b": fact})
