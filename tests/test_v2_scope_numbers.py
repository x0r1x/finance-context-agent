"""The planner may propose page keys, never a shorter duration or a different precision."""

import pytest
from langgraph.checkpoint.memory import MemorySaver

from tests.test_v2_engine import Gateway
from tests.test_v2_scope_dialogue import (
    LABEL,
    LOW,
    OPEN,
    YEARS,
    Annual,
    action,
    application,
    finish,
    previous,
    read,
    reduce,
    send,
)


async def _answer(
    parser, question, *, periods=YEARS, wire="native", compute=False, profile="scope"
):
    row = dict(label=LABEL, sheet="Баланс")
    task = [dict(quote=question, **row)]
    lookup = action(wire, "find_rows", dict(query=LABEL, task=task), "find")
    read = action(wire, "read_table", dict(rows=[dict(part=1, **row)], periods=periods), "read")
    results = []
    done = finish(wire, results)

    def minimum(messages):
        rows = (previous(messages).get("data") or {}).get("rows", [])
        if not rows or not rows[0].get("refs"):
            return done(messages)
        refs = rows[0]["refs"]
        args = dict(scope=refs["scope_ref"], expr={"min": refs["series_ref"]})
        return action(wire, "compute", args, "min")

    steps = [lookup, read, *([minimum] if compute else []), done, done, done]
    app = application(parser, Gateway(steps), MemorySaver(), wire, profile=profile)
    return await send(app, question, "numbers"), results


@pytest.mark.parametrize(
    "wire,question",
    [
        ("native", f"Покажи весь годовой ряд {LABEL} в млн рублей, округли до 2 знаков."),
        ("json", f"Покажи {LABEL} за пять лет, округли до двух знаков."),
        ("native", f"Show the full annual series of {LABEL} for 5 years to two decimal places."),
        ("json", f"Show {LABEL} for five years in million RUB, round to 2 decimals."),
    ],
)
async def test_duration_and_precision_apply_independently(wire, question):
    parser = Annual(first="65.004", reverse=True)
    answer, _ = await _answer(parser, question, periods=YEARS[::-1], wire=wire)
    assert answer["satisfactory"], answer
    text = answer["choices"][0]["message"]["content"]
    assert text.count(",00 млн RUB") == 5
    assert {c["period_id"]: c["cell"] for c in answer["citations"]} == parser.cells
    assert {c["value"] for c in answer["citations"]} == {"65.004", "120", "65", "90", "110"}


@pytest.mark.parametrize(
    "question",
    [
        f"Найди минимум {LABEL} за пять лет, округли до двух знаков.",
        f"Find the minimum {LABEL} over five years, round to 2 decimal places.",
    ],
)
async def test_compute_compares_exact_amounts_before_rounding(question):
    parser = Annual(first="65.004", reverse=True)
    answer, results = await _answer(parser, question, compute=True)
    assert answer["satisfactory"], answer
    assert results[-1]["data"]["periods"] == [YEARS[2]]
    assert results[-1]["data"]["value"] == "65000000"
    assert "65,00 млн RUB" in answer["choices"][0]["message"]["content"]
    assert {c["period_id"]: c["cell"] for c in answer["citations"]} == parser.cells


@pytest.mark.parametrize("compute", [True, False])
@pytest.mark.parametrize("case", ["short", "long", "hole", "partial"])
async def test_count_requires_the_complete_contiguous_published_years(case, compute):
    parser = Annual(reverse=True)
    if case == "short":
        parser.obs.pop()
    if case == "hole":
        parser.obs[0].update(period_id="2028")
        parser.obs[0]["timeline"].update(start_date="2028-01-01", end_date="2028-12-31")
    duration = "три года" if case == "long" else "пять лет"
    op = "Найди минимум" if compute else "Покажи весь годовой ряд"
    q = f"{op} {LABEL} за {duration}, округли до двух знаков."
    keys = [o["period_id"] for o in parser.obs]
    answer, _ = await _answer(
        parser, q, periods=keys[:3] if case in {"long", "partial"} else keys, compute=compute
    )
    assert not answer["satisfactory"]


@pytest.mark.parametrize(
    "instructions",
    [
        "за пять лет, округли до двух знаков или до трёх знаков",
        "за пять лет, не округляй до 2 знаков",
        "за пять лет или за три года, округли до 2 знаков",
        "за пять лет, с 2025 по 2027, округли до 2 знаков",
        "за последние шесть лет, округли до пяти знаков",
        "for five years, round to two decimals or to three decimal places",
        "for six years, round to five decimals",
    ],
)
async def test_conflicting_or_unsatisfied_constraints_do_not_confirm(instructions):
    q = f"Покажи весь годовой ряд {LABEL} {instructions}."
    answer, _ = await _answer(Annual(), q)
    assert not answer["satisfactory"]


@pytest.mark.parametrize("parent", [False, True])
async def test_duration_does_not_authorize_undo_or_a_shorter_saved_selection(parent):
    wire = "native"
    done = finish(wire, [])
    plan = [
        *read(wire),
        done,
        reduce(wire, "min", exclude=True),
        done,
        reduce(wire, "max", parent=parent),
        done,
        done,
    ]
    app = application(Annual(reverse=True), Gateway(plan), MemorySaver(), wire)
    assert (await send(app, OPEN, "open"))["satisfactory"]
    assert (await send(app, LOW, "filter"))["satisfactory"]
    q = "А максимум за пять лет, округли до двух знаков?"
    assert not (await send(app, q, "followup"))["satisfactory"]


@pytest.mark.parametrize(
    "q",
    ["На тех же годах максимум с двумя знаками?", "Maximum for the same years with two decimals?"],
)
async def test_precision_is_not_a_component_of_a_saved_measure(q):
    wire = "native"
    done = finish(wire, [])
    plan = [
        *read(wire),
        done,
        reduce(wire, "min", exclude=True),
        done,
        reduce(wire, "max"),
        done,
        done,
    ]
    app = application(Annual(reverse=True), Gateway(plan), MemorySaver(), wire)
    assert (await send(app, OPEN, "open"))["satisfactory"]
    assert (await send(app, LOW, "filter"))["satisfactory"]
    reply = await send(app, q, "formatted")
    assert reply["satisfactory"], reply
    assert "110,00 млн RUB" in reply["choices"][0]["message"]["content"]
    assert {c["period_id"] for c in reply["citations"]} == {"2023", "2026", "2027"}


@pytest.mark.parametrize(
    "q",
    [
        f"Покажи {LABEL} за пять лет, округли до двух знаков.",
        f"Show {LABEL} for five years.",
        f"Покажи {LABEL} за пять лет и найди минимум, округли до двух знаков.",
        f"Show {LABEL} for five years and find the minimum.",
    ],
)
async def test_minimum_cannot_replace_a_duration_read(q):
    result, _ = await _answer(Annual(reverse=True), q, compute=True)
    assert not result["satisfactory"]


async def test_refs_preserves_its_previous_display_without_an_explicit_money_target():
    q = f"Покажи {LABEL} за 2023–2027 годы, округли до двух знаков."
    answer, _ = await _answer(Annual(first="65.004"), q, profile="refs")
    assert answer["satisfactory"], answer
    assert "65.004 млн RUB" in answer["choices"][0]["message"]["content"]


@pytest.mark.parametrize(
    "question,compute",
    [
        (
            f"Покажи весь годовой ряд {LABEL} за пять лет, кроме первого, округли до двух знаков.",
            False,
        ),
        (
            f"Найди минимум {LABEL} за пять лет, исключи первый из расчёта "
            "и округли до двух знаков.",
            True,
        ),
        (f"Найди минимум {LABEL} за пять лет. Первый не учитывай. Округли до двух знаков.", True),
        (f"Show {LABEL} for five years except the last, round to two decimals.", False),
        (
            f"Find the minimum {LABEL} over five years, excluding the first, "
            "round to two decimals.",
            True,
        ),
        (
            f"Покажи весь годовой ряд {LABEL} за пять лет без второго, округли до двух знаков.",
            False,
        ),
    ],
)
async def test_implicit_period_edits_cannot_return_the_whole_duration(question, compute):
    answer, _ = await _answer(Annual(first="44.526", reverse=True), question, compute=compute)
    assert not answer["satisfactory"]


@pytest.mark.parametrize("compute", [False, True])
@pytest.mark.parametrize(
    "target,expected",
    [
        ("в тыс.", "44526,00 тыс. RUB"),
        ("in thousands of RUB", "44526,00 тыс. RUB"),
        ("in millions of rubles", "44,53 млн RUB"),
        ("in millions of USD", None),
        ("в тысячах долларов", None),
        ("in thousands of CHF", None),
        ("в тыс. юаней", None),
        ("in GBP", None),
        ("в тыс. или в млн", None),
    ],
)
async def test_duration_preserves_currency_and_scale(target, expected, compute):
    if target.startswith("in "):
        command = "Find the minimum" if compute else "Show the full annual series of"
        q = f"{command} {LABEL} for five years {target}, round to two decimals."
    else:
        command = "Найди минимум" if compute else "Покажи весь годовой ряд"
        q = f"{command} {LABEL} за пять лет {target}, округли до двух знаков."
    parser = Annual(first="44.526", reverse=compute)
    answer, _ = await _answer(parser, q, compute=compute)
    if expected is None:
        assert not answer["satisfactory"]
    else:
        assert answer["satisfactory"], answer
        assert expected in answer["choices"][0]["message"]["content"]
        assert {c["cell"]: c["value"] for c in answer["citations"]}[
            parser.cells[YEARS[0]]
        ] == "44.526"


@pytest.mark.parametrize(
    "duration",
    [
        "за тринадцать лет",
        "за 6-летний период",
        "за шесть предыдущих годов",
        "for thirteen years",
        "for a six-year period",
    ],
)
async def test_unresolved_durations_do_not_default_to_the_available_amounts(duration):
    q = f"Найди минимум {LABEL} {duration}, округли до двух знаков."
    answer, _ = await _answer(Annual(), q, compute=True)
    assert not answer["satisfactory"]
