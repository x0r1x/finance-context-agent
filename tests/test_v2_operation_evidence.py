"""The approving judge cannot replace a missing or ungrounded calculation."""

from unittest.mock import AsyncMock

import pytest

from finance_context_agent.v2.admission import admit, check_evidence
from finance_context_agent.v2.interpretation import interpret
from finance_context_agent.v2.tools import scope_request
from finance_context_agent.v2.tools.data import ScopedFind, execute_data
from finance_context_agent.v2.tools.data_contract import Gap
from tests.test_v2_admission import state
from tests.test_v2_intent_safety import assert_incomplete, report_gap
from tests.test_v2_interpretation import proposal
from tests.test_v2_pending_reply import Locations
from tests.test_v2_scope_dialogue import (
    YEARS,
    Annual,
    Gateway,
    MemorySaver,
    action,
    application,
    finish,
    previous,
    send,
)
from tests.test_v2_task_scope import context


@pytest.fixture(params=["native", "json"])
def wire(request):
    return request.param


WINDOW = "2023–2027"


@pytest.mark.parametrize(
    "phrase",
    [
        "была ниже всех затрат",
        "была больше всего долга",
        "была ниже плана",
        "меньше всего выросла",
        "просела меньше всего",
        "отклонилась от плана больше всего",
        "выросла меньше всего",
        "была на нижней отметке",
    ],
)
def test_no_threshold_other_operand_or_change_can_authorize_a_level(phrase):
    q = f"В каком году выручка {phrase} за {WINDOW}?"
    for plan in (None, proposal("read", ("keep", WINDOW))):
        req = interpret(q, plan)
        assert not req["operations"]
        assert "operation" in req["unresolved"]


@pytest.mark.parametrize(
    "phrase", ["была не меньше 50 млн", "была выше остальных на 5%", "была меньше всего на 10%"]
)
def test_unknown_threshold_is_neither_a_calculation_nor_an_unconditional_display(phrase):
    q = f"В каком году выручка {phrase} за {WINDOW}?"
    req = interpret(q, None)
    assert not req["operations"] and "operation" in req["unresolved"]
    with pytest.raises(Gap, match="условия отбора"):
        interpret(q, proposal("read", ("keep", WINDOW)))


@pytest.mark.parametrize(
    "question,goals",
    [
        ("Выручка за 2023–2027 была самой низкой в каком году?", ["min"]),
        ("Revenue за 2023–2027 годы была меньше всего в каком году?", ["min"]),
        ("Максимум выручки в каком году был?", ["max"]),
        ("За 2023–2027 годы найди минимум показателя. В каком году он достигнут?", ["min"]),
        (
            "Какой минимум денежных средств на конец периода за 2026–2028 годы? В каком году?",
            ["min"],
        ),
        ("Какой минимум DSCR за 2026–2028 годы и когда?", ["min"]),
        (
            "В каком году выручка была меньше всего за 2023–2027 годы, а где больше всего?",
            ["max", "min"],
        ),
    ],
)
def test_period_question_can_precede_or_follow_its_calculation(question, goals):
    req = interpret(question, None)
    assert req["operations"] == goals and not req["unresolved"]


def test_a_place_in_the_book_does_not_imply_a_period_selection():
    assert interpret("Где была выручка на нижней отметке?", None)["open_criteria"]
    assert interpret("Где выручка была на нижней отметке за 2023–2027 годы?", None)["open_criteria"]
    assert interpret("Где Revenue просела меньше всего за 2023–2027 годы?", None)["open_criteria"]
    assert not interpret("Где в книге указана выручка?", None)["unresolved"]


@pytest.mark.parametrize(
    "question",
    [
        "Какова выручка за 2024 и в каком году была на нижней отметке?",
        "Покажи выручку за 2024. Когда она была на нижней отметке?",
        "Show revenue for 2024. When did it bottom out?",
        "За какой год выручка была на нижней отметке?",
        "Назови год, в котором выручка была на нижней отметке за 2023–2027.",
        "В каком году Revenue была самой низкой и на верхней отметке за 2023–2027?",
        "В каком году выручка была самой низкой, а на верхней отметке за 2023–2027?",
        "Найди минимум выручки за 2023–2027. А в каком году она была на верхней отметке?",
        "Найди минимум выручки за 2023–2027. В каком году она была на верхней отметке?",
    ],
)
def test_single_point_cannot_discharge_an_independent_question(question):
    req = interpret(question, None)
    assert req["open_criteria"] and "operation" in req["unresolved"]


@pytest.mark.parametrize(
    "subject,base",
    [
        ("Рост выручки", "Выручка"),
        ("Снижение выручки", "Выручка"),
        ("Отклонение выручки от плана", "Выручка"),
        ("Прирост Revenue", "Revenue"),
        ("Revenue deviation", "Revenue"),
    ],
)
def test_comparison_orders_the_whole_published_measure(subject, base):
    q = f"В каком году {subject} был меньше всего за {WINDOW}?"
    for plan in (None, proposal("min", ("operation", "меньше всего"), ("keep", WINDOW))):
        req = interpret(q, plan)
        assert req["operations"] == ["min"]
        with pytest.raises(Gap, match="полную подпись"):
            check_evidence(req, [{"label": base}])
        check_evidence(req, [{"label": subject}])
    explicit = interpret(f"Когда строка «{subject}» была больше всего за {WINDOW}?", None)
    assert explicit["operations"] == ["max"]
    check_evidence(explicit, [{"label": subject}])
    with pytest.raises(Gap):
        check_evidence(explicit, [{"label": base}])


def test_follow_up_can_order_a_bound_measure_without_renaming_it():
    req = interpret("Когда значение было меньше всего?", None)
    assert req["operations"] == ["min"] and not req["level_subjects"]
    check_evidence(req, [{"label": "Revenue"}])


def test_a_part_cannot_detach_the_modifier_of_the_compared_measure():
    quotes = ["Рост", "выручки был меньше всего за 2023–2027."]
    ctx = context(Annual(), " ".join(quotes))
    with pytest.raises(Gap, match="одной части"):
        admit(ctx, ScopedFind(query="Выручка", task=[dict(quote=q) for q in quotes]))


@pytest.mark.parametrize(
    "name,base",
    [("Снижение выручки", "Выручка"), ("Отклонение Revenue от плана", "Revenue")],
)
def test_a_pronoun_does_not_discard_the_named_subject(name, base):
    q = f"{name} за {WINDOW}. В каком году оно было больше всего?"
    req = interpret(q, None)
    assert req["operations"] == ["max"]
    with pytest.raises(Gap, match="полную подпись"):
        check_evidence(req, [{"label": base}])
    check_evidence(req, [{"label": name}])


@pytest.mark.parametrize(
    "question,rule",
    [
        (
            "Найди максимум прибыли за 2023–2027 и минимум только за 2025–2027.",
            ("keep", "только за 2025–2027"),
        ),
        (
            "За 2023–2027 найди максимум прибыли и минимум только за 2025–2027.",
            ("keep", "только за 2025–2027"),
        ),
        ("Найди минимум выручки за 2023–2027 и максимум без 2025.", ("exclude", "без 2025")),
    ],
)
def test_different_windows_need_separate_proofs(question, rule):
    plan = proposal(
        "max", ("operation", "максимум"), ("operation", "минимум"), ("keep", WINDOW), rule
    )
    with pytest.raises(Gap, match="отдельные части"):
        interpret(question, plan)
    req = interpret(question, None)
    assert "selection" in req["unresolved"]
    with pytest.raises(Gap, match="unresolved_selection"):
        check_evidence(req, [{"label": "Выручка"}])


@pytest.mark.parametrize(
    "q, first, second",
    [
        ("Найди максимум выручки. Для минимума используй 2024–2026.", "максимум", "минимума"),
        ("Минимум EBITDA, а максимум рассчитай за 2024–2026.", "Минимум", "максимум"),
        ("Найди минимум EBITDA за 2024–2026. Отдельно максимум.", "минимум", "максимум"),
        ("Find maximum revenue. Use 2024–2026 for the minimum.", "maximum", "minimum"),
    ],
)
def test_a_local_range_cannot_silently_restrict_another_goal(q, first, second):
    quotes = [("operation", first), ("operation", second), ("keep", "2024–2026")]
    quotes.sort(key=lambda item: q.index(item[1]))
    with pytest.raises(Gap, match="отдельные части"):
        interpret(
            q, proposal("max" if first.casefold().startswith(("макс", "max")) else "min", *quotes)
        )
    req = interpret(q, None)
    assert "selection" in req["unresolved"]
    with pytest.raises(Gap, match="unresolved_selection"):
        check_evidence(req, [{"label": "EBITDA"}])


@pytest.mark.parametrize(
    "q",
    [
        "Найди минимум и максимум выручки за 2024–2026.",
        "Когда выручка была меньше всего, а когда больше всего за 2024–2026?",
        "В каком году выручка была самой высокой за 2024–2026, а в каком самой низкой?",
    ],
)
def test_coordinated_extrema_can_share_one_implicit_calendar(q):
    req = interpret(q, None)
    assert req["operations"] == ["max", "min"] and not req["unresolved"]
    assert [c["value"] for c in req["conditions"]] == [["2024", "2025", "2026"]]


@pytest.mark.parametrize(
    "q",
    [
        "Найди минимум и максимум прибыли за 2023–2027 без 2025.",
        "За 2023–2027 найди максимум и минимум прибыли без 2025.",
    ],
)
def test_two_reductions_can_share_a_range_and_an_exclusion(q):
    req = interpret(q, None)
    assert req["operations"] == ["max", "min"] and not req["unresolved"]
    assert [c["action"] for c in req["conditions"]] == ["keep", "exclude"]


@pytest.mark.parametrize(
    "q",
    [
        "За 2023–2027 найди минимум выручки. Для максимума исключи 2025.",
        "Найди минимум выручки. Для максимума исключи 2025.",
        "За 2023–2027 найди минимум выручки и максимум выручки без 2025.",
        "За 2023–2027 найди максимум выручки. Минимум рассчитай без 2025.",
    ],
)
def test_an_exclusion_local_to_one_reduction_cannot_be_inherited_by_another(q):
    req = interpret(q, None)
    assert "selection" in req["unresolved"]


@pytest.mark.parametrize(
    "q,goals",
    [
        ("Процентное изменение выручки с 2024 по 2025, разница прибыли.", ["pct_change", "sub"]),
        ("Процентное изменение выручки и разница прибыли с 2024 по 2025.", ["pct_change", "sub"]),
        (
            "На сколько рублей выросла выручка с 2024 по 2025 и минимум прибыли за все годы?",
            ["min", "sub"],
        ),
        ("Разница выручки за 2024 и 2025 в процентах.", ["pct_change"]),
        (
            "Как изменилась прибыль в рублях с 2024 по 2025 и покажи выручку за 2024 и 2025.",
            ["sub"],
        ),
        ("Percentage difference in Revenue from 2024 to 2025.", ["pct_change"]),
    ],
)
def test_an_action_boundary_is_independent_of_repeated_dates(q, goals):
    assert interpret(q, None)["operations"] == goals


@pytest.mark.parametrize(
    "second,expected",
    [
        ("как изменилась прибыль в рублях с 2024 по 2025", ["sub"]),
        ("покажи прибыль за 2024 и 2025", []),
    ],
)
def test_a_horizon_reduction_does_not_change_a_second_parts_action(second, expected):
    first = "Найди минимум выручки за все годы"
    for a, b in [(first, second), (second, first)]:
        quotes = [a, "и " + b]
        ctx = context(Annual(), " ".join(quotes))
        reqs = admit(ctx, ScopedFind(query="выручка", task=[dict(quote=q) for q in quotes]))[
            "requirements"
        ]
        assert [r["operations"] for r in reqs] == (
            [["min"], expected] if a == first else [expected, ["min"]]
        )


@pytest.mark.parametrize(
    "first,second,goal",
    [
        (
            "На сколько тысяч рублей выросла выручка с 2023 по 2027?",
            "Где минимум прибыли за 2023–2027 годы?",
            "min",
        ),
        (
            "На сколько тыс. рублей выросла выручка с 2023 по 2027?",
            "Где максимум прибыли за 2023–2027 годы?",
            "max",
        ),
        (
            "Разница выручки с 2023 по 2027.",
            "Темп роста долга в процентах с 2020 по 2023.",
            "pct_change",
        ),
        (
            "By how many dollars did revenue grow from 2023 to 2027?",
            "Find the highest profit over all years.",
            "max",
        ),
    ],
)
def test_explicit_goal_cannot_suppress_a_difference_in_another_part(first, second, goal):
    for parts in ([first, second], [second, first]):
        ctx = context(Annual(), " ".join(parts))
        query = ScopedFind(query="Revenue", task=[dict(quote=q) for q in parts])
        reqs = admit(ctx, query)["requirements"]
        a, b = (reqs[parts.index(q)] for q in (first, second))
        assert a["operations"] == ["sub"] and a["operands"] == ["2027", "2023"]
        assert b["operations"] == [goal]
        assert not a["unresolved"] and not b["unresolved"]


@pytest.mark.parametrize(
    "first,second,link,other",
    [
        (
            "Процентное изменение выручки с 2024 по 2025",
            "Разница прибыли с 2024 по 2025",
            "и",
            "pct_change",
        ),
        (
            "Percentage change of Revenue from 2024 to 2025",
            "Difference in Profit from 2024 to 2025",
            "and",
            "pct_change",
        ),
        (
            "Где выручка была меньше всего за 2024–2025",
            "Как изменилась прибыль в рублях с 2024 по 2025",
            "и",
            "min",
        ),
    ],
)
def test_independent_dated_clauses_preserve_both_calculations(first, second, link, other):
    for a, b in [(first, second), (second, first)]:
        for parts in [[a + ",", b], [a, f"{link} {b}"], [a + ".", b]]:
            ctx = context(Annual(), " ".join(parts))
            task = [dict(quote=q) for q in parts]
            reqs = admit(ctx, ScopedFind(query="Revenue", task=task))["requirements"]
            expected = [other, "sub"] if a == first else ["sub", other]
            assert [r["operations"] for r in reqs] == [[op] for op in expected]
            assert not any(r["unresolved"] for r in reqs)
            assert reqs[expected.index("sub")]["operands"] == ["2025", "2024"]
            if other == "min":
                req = reqs[expected.index("min")]
                assert req["level_subjects"] == ["выручка"]
                check_evidence(req, [{"label": "Выручка"}])


@pytest.mark.parametrize(
    "text",
    [
        "Покажи годовой ряд выручки за все годы.",
        "Какова выручка за 2025, когда открылся филиал?",
        "На каком листе выручка за 2025 год?",
        'Show the full series for row "Minimum revenue".',
        "Show EBITDA. Ask me which year to use.",
    ],
)
def test_display_or_open_source_is_not_a_request_to_select_a_winner(text):
    req = interpret(text, None)
    assert not req["operations"] and not req["unresolved"]


def test_one_operation_pass_for_all_grounds_and_parts(monkeypatch):
    first = "В каком году выручка была меньше всего за 2023–2027?"
    second = "И в каком году прибыль была выше всех за 2030–2034?"
    ctx = context(Annual(), first + " " + second)
    calls = []
    spans = scope_request.operation_spans

    def collect(text):
        calls.append(text)
        return spans(text)

    monkeypatch.setattr(scope_request, "operation_spans", collect)
    plan = proposal("min", ("operation", first), ("keep", WINDOW))
    args = ScopedFind(
        query="выручка", task=[{"quote": first}, {"quote": second}], interpretation=plan
    )
    low, high = admit(ctx, args)["requirements"]
    assert (low["operations"], high["operations"]) == (["min"], ["max"])
    assert len(calls) == 1
    assert high["operation_evidence"][0]["start"] == second.index("выше")
    assert low["conditions"][0]["value"] == YEARS
    with pytest.raises(Gap):
        interpret(first, proposal("min", ("operation", "меньше"), ("keep", WINDOW)))
    with pytest.raises(Gap):
        interpret(first, proposal("min", ("operation", first)))


def test_each_occurrence_remains_bound_to_its_own_polarity_and_selection():
    q = "На листе «Максимум» нужен не максимум, а минимум."
    plan = proposal("min", ("operation", "максимум"))
    with pytest.raises(Gap):
        interpret(q, plan)
    req = interpret(q, proposal("min", ("operation", "минимум")))
    assert req["operations"] == ["min"]
    assert [(m["operation"], bool(m["negation"])) for m in req["operation_evidence"]] == [
        ("max", True),
        ("min", False),
    ]
    assert not interpret("Минимум за 2023–2024 и минимум за 2026–2027.", None)["distinct"]
    for split in [("Не", "минимум, а максимум."), ("Выручка была меньше", "всего?")]:
        ctx = context(Annual(), " ".join(split))
        with pytest.raises(Gap):
            admit(ctx, ScopedFind(query="выручка", task=[{"quote": q} for q in split]))


@pytest.mark.parametrize("tool", ["find_rows", "read_table", "compute"])
@pytest.mark.parametrize("ban", ["Не используй 2025 и 2026.", "Do not use forecast years."])
async def test_unknown_input_ban_precedes_any_lookup(tool, ban):
    parser = Annual()
    parser.get_axes = AsyncMock(side_effect=AssertionError("premature access"))
    ctx = context(parser, "Где минимум выручки? " + ban)
    args = {
        "find_rows": {"query": "выручка"},
        "read_table": {"rows": [{"label": "выручка", "sheet": "Баланс"}], "periods": YEARS},
        "compute": {"scope": "s_" + "1" * 24, "expr": {"min": "r_" + "1" * 24}},
    }
    out = await execute_data(tool, args[tool], ctx, scoped=True)
    assert out["status"] == "ambiguous" and not out["facts"]
    parser.get_axes.assert_not_called()


async def exercise(
    wire, phrase, proposed, calculations, *, grounds=(), missing=False, lookup=False
):
    parser = Annual(reverse=wire == "json")
    label = "Revenue" if wire == "json" else "Выручка"
    for row in parser.rows + parser.obs:
        row["label"] = label
    prefix = f"В каком году {label} на листе «Баланс» была {phrase}"
    q = f"{prefix} за {WINDOW} годы?"
    args = {"task": [{"quote": q, "label": label, "sheet": "Баланс", "periods": YEARS}]}
    if proposed:
        quotes = [("operation", prefix if g == "long" else g) for g in grounds]
        args["interpretation"] = proposal(proposed, *quotes, ("keep", WINDOW)).model_dump(
            exclude_none=True
        )
    refs, proofs = {}, []

    def read(messages):
        [row] = previous(messages)["data"]["rows"]
        return action(
            wire, "read_series", {"row_ref": row["ref"], "periods": YEARS[::-1]}, "series"
        )

    def calculate(op):
        def compute(messages):
            out = previous(messages)
            if not refs:
                data = out["data"]
                refs.update(data["refs"] if lookup else data["rows"][0]["refs"])
            else:
                proofs.extend(out["fact_refs"])
            args = {"scope": refs["scope_ref"], "expr": {op: refs["series_ref"]}}
            return action(wire, "compute", args, op)

        return compute

    def close(messages):
        proofs.extend(previous(messages).get("fact_refs", []))
        parts = [{"quote": q, "refs": proofs, "missing": missing or not proofs}]
        return action(wire, "finish", {"parts": parts}, "finish")

    if lookup:
        steps = [action(wire, "find_rows", dict(query=label, **args), "find"), read]
    else:
        table = dict(rows=[{"sheet": "Баланс", "label": label}], periods=YEARS[::-1], **args)
        steps = [action(wire, "read_table", table, "read")]
    saver = MemorySaver()
    model = Gateway([*steps, *map(calculate, calculations), close, report_gap(wire, q)])
    reply = await send(application(parser, model, saver, wire), q, "q")
    return reply, state(saver)["task"], parser


@pytest.mark.parametrize(
    "phrase,op,year,value",
    [
        ("меньше всего", "min", "2025", "65"),
        ("больше всего", "max", "2024", "120"),
        ("не самой высокой, а самой низкой", "min", "2025", "65"),
    ],
)
@pytest.mark.parametrize("grounds", [(), ("long",)])
async def test_lookup_and_calculation_use_the_same_direction(
    wire, phrase, op, year, value, grounds
):
    reply, task, parser = await exercise(wire, phrase, op, [op], grounds=grounds, lookup=True)
    assert reply["satisfactory"], reply
    [req] = task["requirements"]
    assert req["operations"] == [op] and not req["unresolved"]
    assert len(reply["citations"]) == 5
    assert {(c["period_id"], c["cell"]) for c in reply["citations"]} == set(parser.cells.items())
    text = reply["choices"][0]["message"]["content"]
    assert f"{value} млн RUB" in text and f"{year} (Баланс!{parser.cells[year]})" in text


@pytest.mark.parametrize("proposed", ["max", "read", None])
async def test_no_approval_for_the_opposite_or_a_whole_series(wire, proposed):
    reply, _, _ = await exercise(wire, "меньше всего", proposed, [])
    assert_incomplete(reply)
    assert not reply["citations"]


@pytest.mark.parametrize(
    "goals,missing", [(["min", "max"], False), (["max"], False), (["min"], True)]
)
@pytest.mark.parametrize("low,link", [("самой низкой", ", а в каком"), ("меньше всего", " и")])
async def test_both_extrema_are_required_even_if_the_proposal_only_starts_one(
    wire, goals, missing, low, link
):
    phrase = f"{low}{link} больше всего"
    grounds = (low, "больше всего") if len(goals) == 2 else (phrase,)
    reply, task, parser = await exercise(
        wire, phrase, goals[0], goals, grounds=grounds, missing=missing
    )
    assert task["requirements"][0]["operations"] == ["max", "min"]
    assert reply["satisfactory"] == (len(goals) == 2)
    if missing or reply["satisfactory"]:
        text = reply["choices"][0]["message"]["content"]
        assert f"2025 (Баланс!{parser.cells['2025']})" in text and "65 млн RUB" in text
        if not missing:
            assert f"2024 (Баланс!{parser.cells['2024']})" in text and "120 млн RUB" in text
    else:
        assert not reply["citations"]


@pytest.mark.parametrize("proposed", ["min", "read", None, "partial"])
async def test_unknown_period_criterion_remains_a_hypothesis(wire, proposed):
    phrase = "на нижней отметке"
    if proposed == "partial":
        phrase, proposed = "самой низкой, а в каком на верхней отметке", "min"
    goals = ["min"] if proposed == "min" else []
    reply, task, _ = await exercise(
        wire, phrase, proposed, goals, grounds=(phrase,) if goals else ()
    )
    assert reply["awaiting_user"] and not reply["satisfactory"] and not reply["citations"]
    [req] = task["requirements"]
    assert req.get("operation") == proposed
    assert req["operations"] == (["min"] if "самой" in phrase else [])
    assert req["unresolved"] == ["operation"] and req["conditions"][0]["value"] == YEARS
    assert "выбрать период" in task["open"]["question"]
    assert task["open"]["targets"] == [{"part": 1, "revision": req["revision"]}]


async def test_sheet_pause_preserves_read_with_nested_period(wire):
    parser, saver = Locations(), MemorySaver()
    q = "Какова выручка за 2043? Сначала уточни лист."
    plan = proposal(
        "read",
        ("operation", "Какова выручка за 2043"),
        ("keep", "2043"),
        ("open", "Сначала уточни лист"),
    )
    args = dict(
        slot="sheet", question="Какой лист?", interpretation=plan.model_dump(exclude_none=True)
    )
    table = dict(rows=[{"sheet": parser.second, "label": parser.title}], periods=["2043"])
    model = Gateway(
        [
            action(wire, "clarify", args, "ask"),
            action(wire, "read_table", table, "read"),
            finish(wire, []),
        ]
    )
    app = application(parser, model, saver, wire)
    assert (await send(app, q, "ask"))["awaiting_user"]
    assert not state(saver)["task"]["requirements"][0]["unresolved"]
    answer = await send(app, parser.second, "chosen")
    assert answer["satisfactory"]
    [cell] = answer["citations"]
    assert (cell["sheet"], cell["period_id"], cell["cell"], cell["value"]) == (
        parser.second,
        "2043",
        "K18",
        "15",
    )
