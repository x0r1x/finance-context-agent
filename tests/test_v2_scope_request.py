"""Independent checks on a fallible planner using the public dialogue graph."""

import pytest

from finance_context_agent.v2.tools.data_contract import Gap
from finance_context_agent.v2.tools.scope_request import all_years, named_subject, operations
from finance_context_agent.v2.tools.scope_select import expected_steps, parameters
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
    reduce,
    send,
)


@pytest.mark.parametrize("wire", ["native", "json"])
@pytest.mark.parametrize(
    "question,required",
    [
        ("Первые два прогнозных года исключи. Где минимум?", "exclude"),
        ("Без учёта первых двух прогнозных лет какой минимум?", "exclude"),
        ("Покажи минимум, отбросив первые два прогнозных года.", "exclude"),
        ("Первые два года прогноза оставь. Какой минимум?", "keep"),
        ("What is the minimum over the first two forecast years?", "keep"),
        ("Remove the first two forecast years. What is the minimum?", "exclude"),
        ("Убери только первые два прогнозных года. Какой минимум?", "exclude"),
        ("Exclude only the first two years of the forecast. Minimum?", "exclude"),
        ("Убери данные за первые два прогнозных года. Где минимум?", "exclude"),
        ("Без данных за первые два года прогноза найди минимум.", "exclude"),
        ("Exclude data for the first two forecast years. Minimum?", "exclude"),
        ("Оставь значения за первые два прогнозных года. Где минимум?", "keep"),
        ("Покажи минимум EBITDA без субсидий за первые два прогнозных года.", "keep"),
    ],
)
@pytest.mark.parametrize("proposal", ["keep", "exclude"])
async def test_ordinal_action_from_fragment(wire, question, required, proposal):
    parser, results = Annual(reverse=True), []
    done = finish(wire, results)

    def compute(messages):
        ctx = focus(messages)
        [ref] = ctx["scopes"]
        [key] = ctx["parameters"]
        rule = {"first": key, "from": "calendar", "by": "year", "where": {"phase": "forecast"}}
        assert expected_steps(question) == [{required: rule}]
        args = {
            "scope": ref["scope_ref"],
            "expr": {"min": ref["series_ref"]},
            "select": [{proposal: rule}],
        }
        return action(wire, "compute", args, "ordinal")

    gateway = Gateway([*read(wire), done, compute, done])
    app = application(parser, gateway, MemorySaver(), wire)
    assert (await send(app, OPEN, "open"))["satisfactory"]
    answer = await send(app, question, "test")
    assert answer["satisfactory"] == (proposal == required)
    if proposal == required:
        keys = YEARS[1:3] if required == "keep" else [YEARS[0], *YEARS[3:]]
        assert {c["cell"] for c in answer["citations"]} == {parser.cells[k] for k in keys}
        assert results[-1]["data"]["value"] == ("65000000" if required == "keep" else "90000000")
    else:
        assert not answer["citations"]


def test_no_implicit_action_for_a_bare_ordinal():
    q = "Пересмотри первые два прогнозных года. Где минимум?"
    [p] = parameters(q).values()
    assert p["action"] is None
    with pytest.raises(Gap, match="оставить или исключить"):
        expected_steps(q)


def test_subject_and_operation_boundaries():
    assert named_subject("Максимум чистой прибыли?", "Чистая прибыль")
    assert not named_subject("Минимум выручки", "Доля выручки")
    assert not named_subject("Где минимум на листе «Выручка»?", "Выручка")
    assert operations("На листе «Максимум» найди наименьшую ставку в %.") == {"min"}
    assert operations("Покажи не минимум выручки, а максимум.") == {"max"}


def test_replay_orders_calendar_and_phase_instructions():
    q = "Оставь прогноз и убери первый год. Где минимум?"
    [key] = parameters(q)
    assert expected_steps(q, origin="selection") == [
        {"keep": {"phase": "forecast"}},
        {"exclude": {"first": key, "by": "year", "from": "selection"}},
    ]


@pytest.mark.parametrize("wire", ["native", "json"])
@pytest.mark.parametrize(
    "q", ["Где минимум выручки за все годы?", "Minimum revenue over the entire horizon?"]
)
async def test_earlier_measure_cannot_answer_named_request_without_a_catalog_match(wire, q):
    assert all_years(q) and named_subject(q, "Выручка") and not named_subject(q, LABEL)
    done = finish(wire, [])
    gateway = Gateway([*read(wire), done, reduce(wire, "min"), done])
    app = application(Annual(), gateway, MemorySaver(), wire)
    assert (await send(app, OPEN, "start"))["satisfactory"]
    answer = await send(app, q, "switch")
    assert not answer["satisfactory"] and not answer["citations"]


async def evaluate(
    wire,
    q,
    operation,
    periods,
    *,
    declared=None,
    order=None,
    attach=False,
    parser=None,
    label="Выручка",
    shown=None,
    selection=None,
):
    parser = parser or Annual(900, 940, reverse=wire == "json")
    for obj in [*parser.rows, *parser.obs]:
        if obj["label"] == LABEL:
            obj["label"] = label
    args = {"rows": [{"sheet": "Баланс", "label": label}], "periods": periods}
    if declared:
        args["task"] = [{"quote": q, "label": label, "periods": declared}]
    history, supporting = [], []

    def compute(messages):
        result = previous(messages)
        history.append(result)
        [row] = result["data"]["rows"]
        refs = row["refs"]
        if order:
            inputs = [row["coverage"]["bound"][p] for p in order]
            supporting.extend(
                ref
                for ref, obs in zip(result["fact_refs"], row["observations"], strict=True)
                if obs["ref"] in inputs
            )
        else:
            inputs = refs["series_ref"]
        proposal = {"scope": refs["scope_ref"], "expr": {operation: inputs}}
        if selection:
            proposal["select"] = selection
        return action(wire, "compute", proposal, "calculate")

    def complete(messages):
        result = previous(messages)
        history.append(result)
        refs = result.get("fact_refs", [])
        if shown and refs:
            [row] = result["data"]["rows"]
            refs = [
                ref
                for ref, obs in zip(refs, row["observations"], strict=True)
                if obs["period_id"] in shown
            ]
        if attach and refs:
            companions = history[0]["fact_refs"] if attach == "all" else supporting
            refs = [*companions, *refs]
        parts = [{"quote": q, "refs": refs, "missing": not refs}]
        return action(wire, "finish", {"parts": parts}, "final")

    plan = [action(wire, "read_table", args, "read")]
    if operation:
        plan.append(compute)
    plan.append(complete)
    # Permit a repair after a rejected finish (e.g. a table with no calculation).
    plan.append(action(wire, "finish", {"parts": [{"quote": q, "missing": True}]}, "gap"))
    app = application(parser, Gateway(plan), MemorySaver(), wire)
    result = await send(app, q, "turn")
    return result, history, parser


@pytest.mark.parametrize("wire", ["native", "json"])
@pytest.mark.parametrize("declared", [False, True])
@pytest.mark.parametrize(
    "question", ["Где минимум выручки за все годы?", "Minimum revenue across all years?"]
)
async def test_whole_calendar_is_not_the_page_or_planner_declaration(wire, declared, question):
    for keys in [YEARS[:2], YEARS]:
        answer, history, parser = await evaluate(
            wire, question, "min", keys, declared=keys if declared else None
        )
        assert set(history[0]["data"]["rows"][0]["coverage"]["required"]) == set(YEARS)
        assert answer["satisfactory"] == (keys == YEARS)
        if keys == YEARS:
            assert history[-1]["data"]["value"] == "65000000"
            assert history[-1]["data"]["periods"] == ["2025"]
            assert parser.cells["2025"] in answer["choices"][0]["message"]["content"]
        else:
            assert set(history[-1]["data"]["coverage"]["unknown"]) == set(YEARS[2:])
            assert "2025" in answer["choices"][0]["message"]["content"]


@pytest.mark.parametrize("wire", ["native", "json"])
async def test_series_and_extremum_need_all_years_and_the_requested_operation(wire):
    q = "Покажи ряд выручки за весь горизонт."
    assert not (await evaluate(wire, q, None, YEARS[::4]))[0]["satisfactory"]
    q = "В каком году была максимальная выручка за все годы?"
    for op in [None, "min", "max"]:
        answer, history, _ = await evaluate(wire, q, op, YEARS)
        assert answer["satisfactory"] == (op == "max")
        if op == "max":
            assert history[-1]["data"]["value"] == "940000000"
    missing = Annual(900, 940)
    missing.obs[2].update(value=None, value_status="empty")
    answer, history, _ = await evaluate(wire, q, "max", YEARS, parser=missing)
    assert not answer["satisfactory"]
    assert "2025" in history[-1]["data"]["coverage"]["unknown"]


@pytest.mark.parametrize("wire", ["native", "json"])
@pytest.mark.parametrize(
    "q,order,expected",
    [
        ("Вычти из выручки 2023 года выручку 2027 года.", YEARS[::4], "-40000000"),
        ("Из выручки 2027 года вычти выручку за 2023.", YEARS[::-4], "40000000"),
        ("Вычти выручку за 2027 из выручки за 2023.", YEARS[::4], "-40000000"),
        ("Subtract 2023 revenue from 2027 revenue.", YEARS[::-4], "40000000"),
        ("Revenue for 2023 minus revenue for 2027", YEARS[::4], "-40000000"),
        ("Вычти из выручки от продаж 2023 выручку от продаж 2027.", YEARS[::4], "-40000000"),
        ("Разность выручки за 2027 и 2023 годы", YEARS[::-4], "40000000"),
    ],
)
async def test_subtraction_binds_the_minuend(wire, q, order, expected):
    for pair in [order, order[::-1]]:
        answer, history, parser = await evaluate(
            wire, q, "sub", YEARS[::4], declared=YEARS, order=pair, attach=True
        )
        assert answer["satisfactory"] == (pair == order)
        if pair == order:
            data = history[-1]["data"]
            assert data["value"] == expected
            assert [i["role"] for i in data["inputs"]] == ["minuend", "subtrahend"]
            assert [i["cell"] for i in data["inputs"]] == [parser.cells[p] for p in order]
            assert {c["period_id"] for c in answer["citations"]} == set(order)
        else:
            assert not answer["citations"]


@pytest.mark.parametrize("wire", ["native", "json"])
@pytest.mark.parametrize(
    "question",
    [
        "Посчитай изменение чистого долга в процентах с 2023 по 2027 год.",
        "Find the percentage change of net debt in 2027 relative to 2023.",
    ],
)
async def test_endpoint_attachments_do_not_turn_change_into_a_table(wire, question):
    for order, op in [
        (YEARS[::-4], "pct_change"),
        (YEARS[::4], "pct_change"),
        (YEARS[::-4], "sub"),
    ]:
        parser = Annual(80, 100, reverse=wire == "json")
        parser.obs[2].update(value=None, value_status="empty")
        answer, history, _ = await evaluate(
            wire,
            question,
            op,
            YEARS,
            declared=YEARS,
            order=order,
            attach=True,
            label="Чистый долг",
            parser=parser,
        )
        assert answer["satisfactory"] == (order == YEARS[::-4] and op == "pct_change")
        if answer["satisfactory"]:
            assert history[-1]["data"]["value"] == "0.25"
            assert [i["role"] for i in history[-1]["data"]["inputs"]] == ["current", "base"]
            assert {c["cell"] for c in answer["citations"]} == {parser.cells[k] for k in order}
            assert "25%" in answer["choices"][0]["message"]["content"]


@pytest.mark.parametrize("wire", ["native", "json"])
async def test_keep_phase_with_same_named_row_in_catalog(wire):
    parser, results = Annual(reverse=True), []
    parser.rows.insert(0, dict(row_key="phase", label="Прогноз", sheet="Баланс", axis_ids=["fy"]))
    done = finish(wire, results)

    def compute(messages):
        [ref] = focus(messages)["scopes"]
        args = {
            "scope": ref["scope_ref"],
            "expr": {"min": ref["series_ref"]},
            "select": [{"keep": {"phase": "forecast"}}],
        }
        return action(wire, "compute", args, "forecast")

    gateway = Gateway([*read(wire), done, compute, done])
    app = application(parser, gateway, MemorySaver(), wire)
    assert (await send(app, OPEN, "open"))["satisfactory"]
    answer = await send(app, "Оставь прогноз. Где минимум?", "forecast")
    assert answer["satisfactory"]
    assert results[-1]["data"]["coverage"]["used"] == YEARS[1:]
    assert all(c["label"] == LABEL for c in answer["citations"])


@pytest.mark.parametrize("wire", ["native", "json"])
async def test_approved_alias_and_equal_values_cannot_prove_direction(wire):
    q = "На сколько процентов изменилась выручка с НДС в 2027 году к 2023 году?"
    for pair in (YEARS[::4], YEARS[::-4]):
        answer, _, _ = await evaluate(
            wire,
            q,
            "pct_change",
            YEARS,
            order=pair,
            parser=Annual(80, 80),
            label="Продажи с НДС",
        )
        assert answer["satisfactory"] == (pair == YEARS[::-4])
    q = "Найди минимум выручки за все годы."
    for label in ["Продажи", "Revenue"]:
        answer, _, _ = await evaluate(wire, q, "min", YEARS, label=label)
        assert answer["satisfactory"]
        assert all(c["label"] == label for c in answer["citations"])


@pytest.mark.parametrize("wire", ["native", "json"])
@pytest.mark.parametrize(
    "q",
    [
        "Покажи выручку за первые два прогнозных года.",
        "Show revenue for the first two forecast years.",
    ],
)
async def test_direct_selection_checked_on_displayed_cells(wire, q):
    for shown in [YEARS, YEARS[1:3], YEARS[1:2], YEARS[2:4]]:
        answer, _, parser = await evaluate(wire, q, None, YEARS, declared=YEARS, shown=shown)
        assert answer["satisfactory"] == (shown == YEARS[1:3])
        if answer["satisfactory"]:
            assert {c["cell"] for c in answer["citations"]} == {parser.cells[y] for y in shown}
    assert (await evaluate(wire, q, None, YEARS[1:3]))[0]["satisfactory"]


@pytest.mark.parametrize("wire", ["native", "json"])
@pytest.mark.parametrize(
    "q",
    [
        "Покажи ряд выручки с 2023 по 2027 и изменение в процентах.",
        "Show the revenue series from 2023 to 2027 and the percentage change.",
    ],
)
async def test_pair_cannot_replace_a_requested_series(wire, q):
    for keys, attach in [(YEARS, False), (YEARS[::4], True), (YEARS, "all")]:
        answer, _, _ = await evaluate(wire, q, "pct_change", keys, order=YEARS[::-4], attach=attach)
        assert answer["satisfactory"] == (attach == "all")
        if answer["satisfactory"]:
            assert {c["period_id"] for c in answer["citations"]} == set(YEARS)


@pytest.mark.parametrize("wire", ["native", "json"])
@pytest.mark.parametrize(
    "q,needs_series",
    [
        ("Найди минимум выручки за весь ряд", False),
        ("Minimum revenue across the entire series?", False),
        ("Show the minimum across the entire series.", False),
        ("Покажи весь ряд выручки и найди минимум", True),
        ("Show the entire series and the minimum.", True),
    ],
)
async def test_series_as_scope_or_independent_display(wire, q, needs_series):
    answer, _, _ = await evaluate(wire, q, "min", YEARS)
    assert answer["satisfactory"] != needs_series
    if needs_series:
        answer, _, _ = await evaluate(wire, q, "min", YEARS, attach="all")
        assert answer["satisfactory"]


@pytest.mark.parametrize("wire", ["native", "json"])
@pytest.mark.parametrize(
    "q,correct,other",
    [
        ("Покажи ряд чистой прибыли за все годы.", "Чистая прибыль", "Валовая прибыль"),
        ("Покажи ряд чистой прибыли за все годы.", "Чистая прибыль", "Прибыль"),
        ("Покажи ряд выручки за все годы.", "Выручка", "Доля выручки"),
        ("Show net profit across all years.", "Net profit", "Gross profit"),
    ],
)
async def test_inflected_title_compared_against_catalog(wire, q, correct, other):
    for label, competitor in [(correct, other), (other, correct)]:
        parser = Annual(reverse=True)
        parser.rows.insert(0, dict(parser.rows[0], row_key="other", label=competitor))
        answer, _, _ = await evaluate(
            wire, q, None, YEARS, parser=parser, label=label, declared=YEARS
        )
        assert answer["satisfactory"] == (label == correct)


@pytest.mark.parametrize("wire", ["native", "json"])
@pytest.mark.parametrize(
    "q",
    [
        "Минимум годовой выручки за все прогнозные годы?",
        "Minimum annual revenue across all forecast years?",
    ],
)
async def test_whole_phase_is_bound_to_headers(wire, q):
    for keys in [YEARS[3:], YEARS[1:], YEARS]:
        answer, results, _ = await evaluate(wire, q, "min", keys, declared=keys)
        assert answer["satisfactory"] == (keys != YEARS[3:])
        if answer["satisfactory"]:
            assert results[-1]["data"]["coverage"]["used"] == YEARS[1:]
            assert results[-1]["data"]["value"] == "65000000"
        else:
            assert set(results[-1]["data"]["coverage"]["unknown"]) == set(YEARS[1:3])


@pytest.mark.parametrize("wire", ["native", "json"])
async def test_quarterly_observations_cannot_prove_annual_measure(wire):
    parser = Annual()
    for obs in parser.obs:
        year = obs["period_id"]
        obs["period_id"] = year + "Q1"
        obs["timeline"]["end_date"] = year + "-03-31"
    q = "Покажи ряд годовой выручки за все годы."
    keys = [o["period_id"] for o in parser.obs]
    answer, _, _ = await evaluate(wire, q, None, keys, parser=parser)
    assert not answer["satisfactory"] and not answer["citations"]


@pytest.mark.parametrize("wire", ["native", "json"])
async def test_overview_does_not_prove_a_minimum(wire):
    q = "Где минимум выручки за все годы?"
    gateway = Gateway(
        [
            action(wire, "book_overview", {}, "overview"),
            finish(wire, []),
            action(wire, "finish", {"parts": [{"quote": q, "missing": True}]}, "gap"),
        ]
    )
    answer = await send(application(Annual(), gateway, MemorySaver(), wire), q, "minimum")
    assert not answer["satisfactory"] and not answer["citations"]


@pytest.mark.parametrize("wire", ["native", "json"])
@pytest.mark.parametrize(
    "q,origin,correct,wrong",
    [
        ("Минимум выручки за первые два прогнозных года?", "selection", YEARS[1:3], YEARS[3:]),
        ("Minimum revenue for the last two forecast years?", "selection", YEARS[3:], YEARS[1:3]),
        (
            "Убери первые два прогнозных года. Где минимум?",
            "calendar",
            [YEARS[0], *YEARS[3:]],
            YEARS[1:],
        ),
        ("Keep forecast. Minimum revenue?", "selection", YEARS[1:], YEARS[3:]),
    ],
)
async def test_unconfirmed_page_does_not_set_the_counting_origin(wire, q, origin, correct, wrong):
    steps = expected_steps(q, origin=origin)
    for page in [wrong, correct, YEARS]:
        answer, _, parser = await evaluate(
            wire,
            q,
            "min",
            page,
            declared=page,
            parser=Annual(first=75, reverse=wire == "json"),
            selection=steps,
        )
        assert answer["satisfactory"] == (page != wrong)
        if answer["satisfactory"]:
            assert {c["cell"] for c in answer["citations"]} == {parser.cells[y] for y in correct}


@pytest.mark.parametrize("wire", ["native", "json"])
async def test_explicitly_confirmed_window_is_a_counting_origin(wire):
    parser, done = Annual(reverse=True), finish(wire, [])
    args = {"rows": [{"sheet": "Баланс", "label": LABEL}], "periods": YEARS[2:]}
    question = "Убери первые два прогнозных года внутри окна. Где минимум?"

    def compute(messages):
        [ref] = focus(messages)["scopes"]
        proposal = {
            "scope": ref["scope_ref"],
            "expr": {"min": ref["series_ref"]},
            "select": expected_steps(question),
        }
        return action(wire, "compute", proposal, "calculate")

    gateway = Gateway([action(wire, "read_table", args, "window"), done, compute, done])
    app = application(parser, gateway, MemorySaver(), wire)
    first = await send(app, f"Покажи {LABEL} за 2025–2027 годы.", "open")
    assert first["satisfactory"]
    answer = await send(app, question, "calc")
    assert answer["satisfactory"]
    assert [c["cell"] for c in answer["citations"]] == [parser.cells[YEARS[-1]]]


@pytest.mark.parametrize("wire", ["native", "json"])
async def test_explicit_display_of_measure_for_all_years(wire):
    prompt = "Покажи выручку за все годы."
    assert (await evaluate(wire, prompt, None, YEARS))[0]["satisfactory"]
    assert not (await evaluate(wire, prompt, "min", YEARS))[0]["satisfactory"]
    q = "Show revenue for all years and subtract 2023 revenue from 2027 revenue."
    for page, attach in [(YEARS[::4], False), (YEARS[::4], True), (YEARS, "all")]:
        answer, _, _ = await evaluate(wire, q, "sub", page, order=YEARS[::-4], attach=attach)
        assert answer["satisfactory"] == (page == YEARS)


@pytest.mark.parametrize("wire", ["native", "json"])
@pytest.mark.parametrize(
    "label", ["Себестоимость", "Доля выручки", "Операционный денежный поток", "Продажи"]
)
async def test_previous_unrelated_row_cannot_fill_an_absent_measure(wire, label):
    parser, done = Annual(), finish(wire, [])
    for item in [*parser.rows, *parser.obs]:
        item["label"] = label
    args = {"rows": [{"sheet": "Баланс", "label": label}], "periods": YEARS}
    gateway = Gateway([action(wire, "read_table", args, "read"), done, reduce(wire, "min"), done])
    app = application(parser, gateway, MemorySaver(), wire)
    assert (await send(app, f"Покажи {label} за 2023–2027.", "open"))["satisfactory"]
    answer = await send(app, "Minimum revenue for the same years?", "change")
    assert answer["satisfactory"] == (label == "Продажи")
