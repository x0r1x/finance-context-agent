"""An annual exclusion must survive reading, calculation and an approving verifier."""

import pytest

from tests.test_v2_admission import proposal, table
from tests.test_v2_intent_safety import assert_incomplete, assert_minimum, report_gap
from tests.test_v2_scope_dialogue import (
    LABEL,
    OPEN,
    YEARS,
    Annual,
    Gateway,
    MemorySaver,
    action,
    application,
    finish,
    focus,
    previous,
    read,
    send,
)

pytestmark = [
    pytest.mark.parametrize("wire", ["native", "json"]),
    pytest.mark.parametrize("language", [0, 1], ids=["ru", "en"]),
]
DROP = ("Исключи 2025 год", "Exclude 2025")
ONLY = ("Исключи только 2025 год", "Exclude only 2025")
KEEP = ("Оставь только 2025 год", "Keep only 2025")
REST = ["2023", "2024", "2026", "2027"]


def check_minimum(answer, result, parser, years, winner):
    assert_minimum(answer, result, parser, years, winner)
    data = result["data"]
    assert data["operation"] == "min"
    assert not data["coverage"]["unknown"]
    for citation in answer["citations"]:
        assert (citation["row_key"], citation["timeline"]["axis_id"]) == ("b", "fy")
        assert citation["scenario"] == ("actual" if citation["period_id"] == "2023" else "forecast")
        assert citation["unit"] == {"kind": "money", "currency": "RUB", "scale": "m"}
    assert sorted((i["period_id"], i["sheet"], i["cell"], i["role"]) for i in data["inputs"]) == [
        (year, "Баланс", parser.cells[year], "candidate") for year in years
    ]


async def test_saved_range_and_later_exclusion_are_both_addressable(wire, language):
    parser, results, model = Annual(reverse=wire == "json"), [], Gateway([])
    app = application(parser, model, MemorySaver(), wire)
    done = finish(wire, results)
    model.replies.extend([action(wire, "read_table", table(), "show"), done])
    first = await send(app, OPEN, "open")
    assert first["satisfactory"]
    span = "2023–2027"
    drop = ("2025 год исключи", "Leave out 2025")[language]
    question = (f"Какой минимум за {span}? {drop}.", f"Minimum for {span}. {drop}.")[language]

    def compute(messages):
        current = focus(messages)
        [refs] = current["scopes"]
        params = current["parameters"]
        assert sorted((p["action"], p["value"]) for p in params.values()) == [
            ("exclude", ["2025"]),
            ("keep", YEARS),
        ]
        handles = {p["action"]: key for key, p in params.items()}
        args = {
            "scope": refs["scope_ref"],
            "expr": {"min": refs["series_ref"]},
            "select": [{role: {"periods": handles[role]}} for role in ("keep", "exclude")],
            "interpretation": {
                "operation": "min",
                "base_scope": refs["scope_ref"],
                "grounds": [
                    {"role": "keep", "quote": span},
                    {"role": "exclude", "quote": drop},
                ],
            },
        }
        return action(wire, "compute", args, "calc")

    model.replies.extend([compute, done])
    answer = await send(app, question, "reduce")
    check_minimum(answer, results[-1], parser, REST, "2026")


async def selection(wire, language, clause, *, saved=False, empty=None, step="exclude", pages=None):
    parser, results = Annual(reverse=wire == "json"), []
    if empty:
        point = next(o for o in parser.obs if o["period_id"] == empty)
        point.update(value_status="empty", value=None)
    model = Gateway([])
    app = application(parser, model, MemorySaver(), wire)
    done = finish(wire, results)
    quote = clause[language]
    intent = proposal("min", role="keep" if clause == KEEP else "exclude", quote=quote)
    if saved:
        show = (f"Покажи {LABEL} за все годы.", f'Show "{LABEL}" for all years.')[language]
        model.replies.extend([action(wire, "read_table", table(), "show"), done])
        first = await send(app, show, "open")
        assert first["satisfactory"] == (empty is None), first
        if empty:
            assert f"v2:missing_period:{empty}" in first["gaps"]
        question = quote + (". Где минимум?", ". Where is the minimum?")[language]
    else:
        measure = (f"Найди минимум по строке «{LABEL}»", f'Find the minimum of "{LABEL}"')[language]
        if pages:
            measure += (" за все годы", " for all years")[language]
        question = f"{measure}. {quote}."
        for index, keys in enumerate(pages or [YEARS]):
            args = table() | {"periods": keys}
            if not pages:
                args["interpretation"] = intent
            model.replies.append(action(wire, "read_table", args, f"page{index}"))

    def compute(messages):
        current = focus(messages)
        if saved:
            if empty:
                # A partial read has a usable series reference but is not a confirmed base.
                refs = current["previous"][-1]["ordered"][0]["refs"]
            else:
                [refs] = current["scopes"]
                intent["base_scope"] = refs["scope_ref"]
        else:
            rows = (previous(messages).get("data") or {}).get("rows", [])
            if not rows or not rows[0].get("refs"):
                return done(messages)
            refs = rows[0]["refs"]
        args = {"scope": refs["scope_ref"], "expr": {"min": refs["series_ref"]}}
        if saved:
            args["interpretation"] = intent
        if step:
            [key] = [k for k, p in current["parameters"].items() if p["value"] == ["2025"]]
            args["select"] = [{step: {"periods": key}}]
        return action(wire, "compute", args, "calc")

    model.replies.extend([compute, done, report_gap(wire, question)])
    answer = await send(app, question, "minimum")
    return answer, results[-1], parser


@pytest.mark.parametrize("clause", [DROP, ONLY], ids=["exclude", "exclude-only"])
@pytest.mark.parametrize("saved", [True, False], ids=["saved", "first"])
@pytest.mark.parametrize("empty", [None, "2025"], ids=["populated", "empty"])
async def test_excluded_year_does_not_have_to_be_an_input(wire, language, clause, saved, empty):
    answer, result, parser = await selection(wire, language, clause, saved=saved, empty=empty)
    check_minimum(answer, result, parser, REST, "2026")
    assert set(result["data"]["coverage"]["excluded"]) == {"2025"}


@pytest.mark.parametrize("clause", [DROP, ONLY], ids=["exclude", "exclude-only"])
@pytest.mark.parametrize("gap", ["complete", "unread", "empty"])
async def test_exclusion_does_not_waive_another_page_input(wire, language, clause, gap):
    keys = YEARS[:-1] if gap == "unread" else YEARS
    pages = [keys[::2], keys[1::2]]
    if wire == "json":
        pages.reverse()
    empty = "2027" if gap == "empty" else None
    answer, result, parser = await selection(wire, language, clause, pages=pages, empty=empty)
    if gap != "complete":
        assert_incomplete(answer)
        assert "v2:missing_period:2027" in answer["gaps"]
        assert set(result["data"]["coverage"]["unknown"]) == {"2027"}
        assert "2025" not in {c["period_id"] for c in answer["citations"]}
    else:
        check_minimum(answer, result, parser, REST, "2026")


@pytest.mark.parametrize(
    "clause,step",
    [(KEEP, "keep"), (ONLY, "keep"), (ONLY, None)],
    ids=["keep", "inverted", "omitted"],
)
@pytest.mark.parametrize("saved", [True, False], ids=["saved", "first"])
async def test_keep_and_exclude_are_not_interchangeable(wire, language, clause, step, saved):
    answer, result, parser = await selection(wire, language, clause, step=step, saved=saved)
    if clause == KEEP:
        check_minimum(answer, result, parser, ["2025"], "2025")
    elif answer["satisfactory"]:
        # It is safe to apply the actual request, never to endorse the substitution.
        check_minimum(answer, result, parser, REST, "2026")
    else:
        assert_incomplete(answer)
        assert "2025" not in {c["period_id"] for c in answer["citations"]}


@pytest.mark.parametrize("operation", ["min", "max"])
@pytest.mark.parametrize("explicit", [False, True], ids=["legacy", "proposal"])
async def test_unwanted_maximum_does_not_block_the_minimum(wire, language, operation, explicit):
    question = (
        "Максимум не нужен, найди минимум за все годы.",
        "The maximum is not needed, find the minimum for all years.",
    )[language]
    parser, results = Annual(reverse=wire == "json"), []
    done = finish(wire, results)

    def compute(messages):
        [ref] = focus(messages)["scopes"]
        args = {"scope": ref["scope_ref"], "expr": {operation: ref["series_ref"]}}
        if explicit:
            args["interpretation"] = proposal(operation, quote=("все годы", "all years")[language])
        return action(wire, "compute", args, "calc")

    model = Gateway([*read(wire), done, compute, done, report_gap(wire, question)])
    app = application(parser, model, MemorySaver(), wire)
    assert (await send(app, OPEN, "open"))["satisfactory"]
    answer = await send(app, question, "minimum")
    if operation == "min":
        check_minimum(answer, results[-1], parser, YEARS, "2025")
    else:
        assert_incomplete(answer)
        assert not answer["citations"]


@pytest.mark.parametrize("pages", [[REST, ["2025"]], [["2025"], REST]])
async def test_certified_excluded_blank_can_be_the_whole_last_page(wire, language, pages):
    answer, result, parser = await selection(wire, language, ONLY, empty="2025", pages=pages)
    check_minimum(answer, result, parser, REST, "2026")
