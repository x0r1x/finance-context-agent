"""A legacy scope call and a supported verdict cannot override the user's request."""

import pytest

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
VALUES = dict(zip(YEARS, ["100", "120", "65", "90", "110"], strict=True))


def assert_minimum(answer, calculation, parser, years, winner):
    text = answer["choices"][0]["message"]["content"]
    assert answer["satisfactory"] and not answer["gaps"], text
    assert calculation["status"] == "ok"
    data = calculation["data"]
    assert data["periods"] == [winner]
    assert data["value"] == str(int(VALUES[winner]) * 1_000_000)
    assert set(data["coverage"]["used"]) == set(years)
    assert f"{VALUES[winner]} млн RUB" in text
    assert f"{winner} (Баланс!{parser.cells[winner]})" in text
    assert {
        (c["sheet"], c["cell"], c["label"], c["period_id"], c["value"]) for c in answer["citations"]
    } == {("Баланс", parser.cells[y], LABEL, y, VALUES[y]) for y in years}


def assert_incomplete(answer):
    text = answer["choices"][0]["message"]["content"]
    assert not answer["satisfactory"], text
    assert text.strip() and (answer["awaiting_user"] or answer["gaps"])
    failures = {"repair_limit", "model_budget", "gateway_unavailable", "verification_unavailable"}
    assert not {f"v2:{code}" for code in failures}.intersection(answer["gaps"])


def report_gap(wire, question):
    # If the server rejects the proposed finish, the planner can admit the gap.
    return action(wire, "finish", {"parts": [{"quote": question, "missing": True}]}, "gap")


WINDOW = ("Какой минимум за 2023–2027?", "Find the minimum for 2023–2027.")
DROP = ("Исключи 2025 год. Какой минимум?", "Exclude 2025. What is the minimum?")


@pytest.mark.parametrize(
    "questions,selection,winner",
    [
        pytest.param(WINDOW, ("keep", YEARS), "2025", id="window"),
        pytest.param(
            (WINDOW[0] + " 2025 год исключи.", WINDOW[1] + " Leave out 2025."),
            ("keep", YEARS),
            None,
            id="omitted-exclusion",
        ),
        pytest.param(DROP, ("exclude", ["2025"]), "2026", id="exclude"),
        pytest.param(DROP, ("keep", ["2025"]), None, id="inverted-exclusion"),
        pytest.param(
            ("Где минимум за все годы?", "What is the minimum for all years?"),
            None,
            "2025",
            id="minimum",
        ),
        pytest.param(
            ("Какое среднее за все годы?", "What is the average for all years?"),
            None,
            None,
            id="average",
        ),
        pytest.param(
            ("Чему равна сумма за все годы?", "Find the sum over all years."),
            None,
            None,
            id="sum",
        ),
        pytest.param(
            ("Найди сумму и минимум за все годы.", "Give the sum and minimum for all years."),
            None,
            None,
            id="minimum-and-sum",
        ),
        pytest.param(
            ("Покажи значение.", "Show the figure."),
            None,
            None,
            id="no-reduction-authorized",
        ),
        pytest.param(
            (
                "Где минимум и каково среднее за все годы?",
                "What are the minimum and the average for all years?",
            ),
            None,
            None,
            id="minimum-and-average",
        ),
    ],
)
async def test_minimum_on_saved_series(wire, language, questions, selection, winner):
    parser, results = Annual(reverse=wire == "json"), []
    done = finish(wire, results)
    question = questions[language]

    def minimum(messages):
        current = focus(messages)
        [refs] = current["scopes"]
        args = {"scope": refs["scope_ref"], "expr": {"min": refs["series_ref"]}}
        if selection:
            # Deliberately send only the specified step even if more are available.
            operation, years = selection
            [key] = [k for k, p in current["parameters"].items() if p["value"] == years]
            args["select"] = [{operation: {"periods": key}}]
        return action(wire, "compute", args, "minimum")

    model = Gateway([*read(wire), done, minimum, done, report_gap(wire, question)])
    app = application(parser, model, MemorySaver(), wire)
    assert (await send(app, OPEN, "open"))["satisfactory"]
    answer = await send(app, question, "calc")
    if winner:
        used = YEARS if winner == "2025" else [y for y in YEARS if y != "2025"]
        assert_minimum(answer, results[-1], parser, used, winner)
    else:
        assert_incomplete(answer)
        if selection:
            assert "2025" not in {c["period_id"] for c in answer["citations"]}


@pytest.mark.parametrize("exclude", [False, True], ids=["requested", "excluded"])
async def test_single_input_on_first_read(wire, language, exclude):
    parser, results = Annual(reverse=wire == "json"), []
    done = finish(wire, results)
    question = (
        f"На листе «Баланс» найди минимум по строке «{LABEL}»"
        + (". 2025 год пропусти." if exclude else " за 2025 год."),
        f'On sheet "Баланс" find the minimum of "{LABEL}"'
        + (". Leave 2025 out." if exclude else " for 2025."),
    )[language]

    def minimum(messages):
        rows = (previous(messages).get("data") or {}).get("rows", [])
        if not rows or not rows[0].get("refs"):
            return done(messages)
        refs = rows[0]["refs"]
        args = {"scope": refs["scope_ref"], "expr": {"min": refs["series_ref"]}}
        return action(wire, "compute", args, "minimum")

    args = {"rows": [{"sheet": "Баланс", "label": LABEL}], "periods": ["2025"]}
    table = action(wire, "read_table", args, "read")
    model = Gateway([table, minimum, done, report_gap(wire, question)])
    answer = await send(application(parser, model, MemorySaver(), wire), question, "first")
    if exclude:
        assert_incomplete(answer)
        assert not answer["citations"]
    else:
        assert_minimum(answer, results[-1], parser, ["2025"], "2025")
