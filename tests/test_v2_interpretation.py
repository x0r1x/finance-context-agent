"""Scope instructions must account for the whole question before touching the book."""

import pytest
from pydantic import ValidationError

from finance_context_agent.v2.interpretation import Interpretation, check_partition, interpret
from finance_context_agent.v2.tools.data_contract import Gap
from finance_context_agent.v2.tools.question_scope import format_money
from finance_context_agent.v2.tools.scope_request import check_distinct_requests
from finance_context_agent.v2.tools.scope_select import parameters


@pytest.mark.parametrize(
    "question",
    [
        "Покажи выручку за 2031 год.",
        "Покажи ряд «План 2031 год исключи» за 2032 год.",
        "Не используй 2031 год. Не показывай 2032 год.",
        "Show revenue for 2030. Do not use 2031.",
    ],
)
def test_hints_do_not_turn_dates_titles_or_bans_into_series_selection(question):
    assert parameters(question) == {}


def proposal(operation, *grounds):
    return Interpretation.model_validate(
        {"operation": operation, "grounds": [dict(role=r, quote=q) for r, q in grounds]}
    )


@pytest.mark.parametrize(
    ("question", "window", "drop", "year"),
    [
        ("Какой минимум за 2030–2035? 2031 год исключи.", "2030–2035", "2031 год исключи", "2031"),
        ("Find the minimum for 2027–2032. Leave out 2032.", "2027–2032", "Leave out 2032", "2032"),
        ("Найди минимум за 2025–2030, 2028 год исключи.", "2025–2030", "2028 год исключи", "2028"),
    ],
)
def test_range_cannot_absorb_a_later_exclusion(question, window, drop, year):
    # Offering both handles cannot stand in for acceptance of the later edit.
    hints = parameters(question)
    assert [p["action"] for p in hints.values()] == ["keep", "exclude"]
    assert interpret(question, None)["unresolved"] == ["selection"]
    keep = ("keep", window)
    exclude = ("exclude", drop)
    result = interpret(question, proposal("min", keep, exclude))
    assert result["operations"] == ["min"]
    assert result["unresolved"] == []
    assert [p["action"] for p in result["conditions"]] == ["keep", "exclude"]
    assert result["params"] == hints
    assert year in result["conditions"][0]["value"]
    assert result["conditions"][1]["value"] == [year]
    for wrong in [(keep,), (exclude,), (keep, ("keep", drop)), (exclude, keep)]:
        with pytest.raises(Gap):
            interpret(question, proposal("min", *wrong))


@pytest.mark.parametrize(
    ("question", "drop", "year", "lost"),
    [
        (
            "На листе «План 2025» найди минимум. 2025 год пропусти.",
            "2025 год пропусти",
            "2025",
            True,
        ),
        ('On sheet "Plan 2026" find the minimum. Leave 2029 out.', "Leave 2029 out", "2029", True),
        ("Исключи только 2032 год. Какой минимум?", "Исключи только 2032 год", "2032", False),
        ("Exclude only 2023. Minimum?", "Exclude only 2023", "2023", False),
    ],
)
def test_one_date_needs_its_direction(question, drop, year, lost):
    result = interpret(question, proposal("min", ("exclude", drop)))
    assert result["unresolved"] == []
    assert [(p["action"], p["value"]) for p in result["conditions"]] == [("exclude", [year])]
    old = interpret(question, None)
    assert bool(old["unresolved"]) is lost
    assert old["conditions"] == result["conditions"]
    for wrong in [(), (("keep", drop),), (("exclude", year),), (("keep", year),)]:
        with pytest.raises(Gap):
            interpret(question, proposal("min", *wrong))


@pytest.mark.parametrize(
    ("question", "op", "role", "quote"),
    [
        ("Покажи EBITDA без субсидий за 2023–2027 годы.", "read", "keep", "2023–2027"),
        ("Покажи выручку за 2036 год.", "read", "keep", "2036"),
        ("Исключи 2025 год. Где минимум?", "min", "exclude", "Исключи 2025 год"),
        ("Исключи 2025 год. Где минимум?", "min", "exclude", "Исключи 2025"),
    ],
)
def test_trailing_year_unit_does_not_change_the_period(question, op, role, quote):
    result = interpret(question, proposal(op, (role, quote)))
    assert not result["unresolved"]
    assert [p["action"] for p in result["conditions"]] == [role]


@pytest.mark.parametrize(
    ("question", "horizon", "unknown", "ops"),
    [
        ("Какое среднее за все годы?", "все годы", "среднее", []),
        ("What is the average for all years?", "all years", "average", []),
        ("Где минимум и каково среднее за все годы?", "все годы", "среднее", ["min"]),
        ("Minimum and mean over all years?", "all years", "mean", ["min"]),
    ],
)
def test_unsupported_operation_remains_open(question, horizon, unknown, ops):
    for plan in [None, proposal("open", ("open", unknown), ("keep", horizon))]:
        result = interpret(question, plan)
        assert result["unresolved"] == ["operation"]
        assert result["operations"] == ops
        assert result["horizon"]
    for op in ["min", "read"]:
        with pytest.raises(Gap):
            interpret(question, proposal(op, ("keep", horizon)))


@pytest.mark.parametrize(
    ("question", "count", "precision"),
    [
        ("Найди минимум за пять лет, округли до двух знаков.", "за пять лет", "до двух знаков"),
        ("Minimum over five years to 2 decimal places.", "over five years", "to 2 decimal places"),
    ],
)
def test_duration_and_display_precision_cannot_trade_roles(question, count, precision):
    for plan in [None, proposal("min", ("keep", count), ("precision", precision))]:
        result = interpret(question, plan)
        assert result["year_count"] == 5 and result["precision"] == 2
        assert not result["unresolved"]
    for wrong in [(("keep", count),), (("precision", count), ("keep", precision))]:
        with pytest.raises(Gap):
            interpret(question, proposal("min", *wrong))


def test_positional_condition_needs_count_phase_origin_and_verb():
    condition = "Первые два прогнозных года внутри окна исключи"
    question = condition + ". Где максимум?"
    result = interpret(question, proposal("max", ("exclude", condition)))
    [p] = result["conditions"]
    assert (p["value"], p["phase"], p["origin"]) == (2, "forecast", "selection")
    for quote in ["Первые два прогнозных года", "два прогнозных года внутри окна исключи"]:
        with pytest.raises(Gap):
            interpret(question, proposal("max", ("exclude", quote)))


def test_period_bans_are_separate_from_exclusion_and_display():
    question = "Покажи весь ряд. Не используй 2045. Не показывай 2046."
    steps = [("keep", "весь ряд"), ("forbid", "Не используй 2045"), ("hide", "Не показывай 2046")]
    result = interpret(question, proposal("read", *steps))
    assert result["operations"] == [] and result["unresolved"] == []
    assert result["forbidden_inputs"] == ["2045"]
    assert result["excluded_outputs"] == ["2046"]
    assert not result["conditions"]
    for wrong in [steps[:-1], [steps[0], ("exclude", steps[1][1]), steps[2]]]:
        with pytest.raises(Gap):
            interpret(question, proposal("read", *wrong))


@pytest.mark.parametrize(
    ("ban", "first", "second", "role"),
    [
        ("Не используй 2026 и 2027", "Не используй 2026", "2027", "forbid"),
        ("Do not show 2033–2036", "Do not show 2033", "2036", "hide"),
    ],
)
def test_unbound_end_of_a_ban_cannot_turn_into_a_required_year(ban, first, second, role):
    question = "Minimum? " + ban
    assert interpret(question, None)["unresolved"] == ["selection"]
    with pytest.raises(Gap):
        interpret(question, proposal("min", (role, first), ("keep", second)))


def test_quotes_have_original_offsets_and_occurrences_not_normalized_substrings():
    question = "На листе «План 2031»	  покажи выручку за 2031."
    plan = proposal("read", ("keep", "2031"))
    with pytest.raises(Gap):
        interpret(question, plan)
    plan.grounds[0].occurrence = 2
    [ground] = interpret(question, plan)["grounds"]
    assert ground["start"] == question.rindex("2031")
    assert question[ground["start"] : ground["end"]] == "2031"
    plan.grounds[0].occurrence = 3
    with pytest.raises(Gap):
        interpret(question, plan)
    for clipped in ["а 2031", "за 203", "ЗА 2031", "  "]:
        with pytest.raises(Gap):
            interpret(question, proposal("read", ("keep", clipped)))


@pytest.mark.parametrize(
    ("question", "quoted"),
    [
        ("Не исключи 2024. Минимум?", "исключи 2024"),
        ("Do not exclude 2027. Minimum?", "exclude 2027"),
        ("2028 год не пропусти. Где минимум?", "2028 год не пропусти"),
        ("Don't leave 2030 out. Minimum?", "leave 2030 out"),
    ],
)
def test_negation_outside_or_inside_the_quote_is_not_a_positive_filter(question, quoted):
    for role in ("exclude", "keep"):
        with pytest.raises(Gap):
            interpret(question, proposal("min", (role, quoted)))


@pytest.mark.parametrize(
    "q",
    [
        "Минимум за 2023–2027, за вычетом 2025 года?",
        "Minimum over 2023–2027, apart from 2025?",
        "Maximum for 2047–2051, save for 2051?",
    ],
)
def test_range_cannot_explain_another_implicit_mention_of_the_same_period(q):
    assert interpret(q, None)["unresolved"] == ["selection"]
    with pytest.raises(Gap):
        interpret(q, proposal("max" if q.startswith("Maximum") else "min", ("keep", q)))


def test_operation_needs_positive_support():
    question = "Нужен не минимум, а максимум."
    assert interpret(question, proposal("max", ("operation", "максимум")))["operations"] == ["max"]
    for plan in [proposal("min"), proposal("read"), proposal("max", ("operation", "минимум"))]:
        with pytest.raises(Gap):
            interpret(question, plan)
    with pytest.raises(Gap):
        interpret("Покажи выручку", proposal("min"))
    assert interpret("Покажи выручку", None)["operations"] == []


@pytest.mark.parametrize(
    "q, fragment",
    [
        ("Не оставляй только факт. Где минимум?", "оставляй только факт"),
        ("Do not exclude forecast. Minimum?", "exclude forecast"),
        ("Исключи 2024–2026 и 2023. Где минимум?", "Исключи 2024–2026 и 2023"),
        ("Exclude 2024–2026 and 2023. Minimum?", "Exclude 2024–2026 and 2023"),
        ("Найди минимум без учёта данных за 2025 год.", "2025"),
        ("Minimum without the year 2025.", "2025"),
        ("Исключи 2024-й и 2025-й. Где минимум?", "Исключи 2024"),
        ("Исключи 2024 г. и 2025 г. Где минимум?", "Исключи 2024"),
        ("Exclude 2024 FY and 2025 FY. Minimum?", "Exclude 2024"),
    ],
)
def test_unresolved_selection_is_not_a_positive_period(q, fragment):
    assert "selection" in interpret(q, None)["unresolved"]
    for role in ("keep", "exclude"):
        with pytest.raises(Gap):
            interpret(q, proposal("min", (role, fragment)))


@pytest.mark.parametrize(
    "text",
    [
        "На сколько тысяч рублей выросла выручка с 2023 по 2027?",
        "By how many dollars did revenue grow from 2023 to 2027?",
    ],
)
def test_explicit_monetary_unit_binds_the_difference(text):
    intent = interpret(text, None)
    assert intent["operations"] == ["sub"]
    assert intent["operands"] == ["2027", "2023"]


@pytest.mark.parametrize(
    "text",
    [
        "Did revenue exceed a million dollars from 2023 to 2027?",
        "Did revenue grow by more than 50 million dollars from 2023 to 2027?",
        "Выросла ли выручка более чем на 50 млн рублей с 2023 по 2027?",
        "Выросла ли выручка больше чем на миллион рублей с 2023 по 2027?",
    ],
)
def test_currency_does_not_turn_a_threshold_into_a_difference(text):
    assert not interpret(text, None)["operations"]
    with pytest.raises(Gap):
        interpret(text, proposal("sub", ("keep", "2023 to 2027")))


@pytest.mark.parametrize(
    "text",
    [
        "Разность за 2027 и 2023 больше 50 млн рублей?",
        "Разность за 2027 и 2023 больше миллиона рублей?",
        "Разность за 2027 и 2023 составила 50 млн рублей?",
    ],
)
def test_omitting_proposal_cannot_discard_a_threshold_from_a_difference(text):
    assert interpret(text, None)["unresolved"]
    with pytest.raises(Gap):
        interpret(text, proposal("sub", ("keep", "2027 и 2023")))


@pytest.mark.parametrize(
    "text",
    [
        "Не вычисляй изменение выручки в рублях с 2023 по 2027.",
        "Do not calculate the change in revenue in rubles from 2023 to 2027.",
        "Не считай, на сколько рублей выросла выручка с 2023 по 2027.",
        "Не вычисляй разность выручки в рублях с 2023 по 2027.",
        "Do not calculate the difference in revenue in rubles from 2023 to 2027.",
        "Не вычисляй процентное изменение выручки с 2023 по 2027.",
        "Do not calculate percentage change in revenue from 2023 to 2027.",
        "Не вычисляй минимум за все годы.",
        "Do not calculate the maximum for all years.",
        "Минимум за все годы не считай.",
        "The maximum is not needed.",
    ],
)
def test_negation_governs_explicit_and_implicit_operations(text):
    assert interpret(text, None)["operations"] == []
    with pytest.raises(Gap):
        interpret(text, proposal("sub"))


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Найди минимум за все годы. Не округляй результат.", "min"),
        ("Find the maximum, not the minimum for all years.", "max"),
        ("Не вычисляй минимум. Найди максимум за все годы.", "max"),
        ("Calculate the change in revenue in rubles from 2023 to 2027. Do not round.", "sub"),
        ("Вычисли изменение выручки в рублях с 2023 по 2027, не округляй.", "sub"),
        ("Минимум за все годы не округляй.", "min"),
        ("Максимум не нужен, найди минимум за все годы.", "min"),
        ("The maximum is not needed, find the minimum for all years.", "min"),
        ("Нужен минимум, максимум не считай.", "min"),
    ],
)
def test_negation_is_local_to_the_instruction(text, expected):
    intent = interpret(text, None)
    assert intent["operations"] == [expected]
    assert not intent["unresolved"]
    check_distinct_requests(text)


def test_change_uses_the_same_display_unit_as_the_accepted_request():
    from decimal import Decimal

    q = "На сколько тысяч рублей выросла выручка с 2023 по 2027?"
    value = Decimal("40000000")
    assert format_money(q, value, ("money", "RUB"), source_factor=1000000) == "40000 тыс. RUB"
    for q in ("На сколько долларов выросла выручка?", "By how many dollars did revenue grow?"):
        assert format_money(q, value, ("money", "RUB"), source_factor=1000000) is False


@pytest.mark.parametrize(
    ("clause", "first"),
    [
        ("Исключи 2024 год и 2025 год", "Исключи 2024 год"),
        ("Exclude 2024 year and 2025 year", "Exclude 2024 year"),
        ("Исключи 2024 год, 2025 год", "Исключи 2024 год"),
    ],
)
def test_repeated_unit_does_not_detach_the_last_item_from_an_exclusion(clause, first):
    q = clause + ". Minimum?"
    for plan in (None, proposal("min", ("exclude", clause))):
        spec = interpret(q, plan)
        assert [(c["action"], c["value"]) for c in spec["conditions"]] == [
            ("exclude", ["2024", "2025"])
        ]
    with pytest.raises(Gap):
        interpret(q, proposal("min", ("exclude", first), ("keep", "2025")))


def test_binary_operands_retain_direction_independent_of_calendar_order():
    question = "Subtract 2031 from 2028."
    plan = proposal("sub", ("keep", "2031"), ("keep", "2028"))
    assert interpret(question, plan)["operands"] == ["2028", "2031"]
    with pytest.raises(Gap):
        interpret(question, proposal("sub", ("keep", "2028"), ("keep", "2031")))


def partition(*quotes):
    parts = [{"quote": q, **interpret(q, None)} for q in quotes]
    check_partition(" ".join(quotes), parts)


@pytest.mark.parametrize(
    ("first", "second"),
    [
        ("Исключи", "2025 год. Где минимум?"),
        ("Исключи 2025 год.", "Где минимум?"),
        ("Find the minimum. Leave", "2029 out."),
        ("Покажи за 2030 –", "2034."),
        ("Не используй", "2027. Дай максимум."),
        ("Do not", "show 2045."),
        ("Нужен не", "минимум, а максимум."),
        ("Не", "оставляй только факт. Где минимум?"),
        ("Do not", "keep only actual. Minimum?"),
        ("Subtract 2027", "from 2024."),
        ("Покажи выручку за пять", "лет."),
        ("Round to two", "decimal places."),
    ],
)
def test_partition_cannot_detach_a_condition(first, second):
    with pytest.raises(Gap):
        partition(first, second)


@pytest.mark.parametrize(
    ("first", "second"),
    [
        ("Максимум за все фактические годы.", "Минимум за все прогнозные годы."),
        ("Покажи выручку за 2027.", "Покажи прибыль за 2027."),
        ("Минимум без 2028.", "Максимум за 2028."),
        ("Найди минимум за 2023–2027.", "Найди максимум за 2023–2027."),
        ("Find the minimum for 2023–2027.", "Find the maximum for 2023–2027."),
        ("Find the lowest EBITDA over all years.", "If tied, list all years."),
    ],
)
def test_partition_preserves_independent_parts(first, second):
    partition(first, second)


@pytest.mark.parametrize(
    "override",
    [
        {"part": 9},
        {"part": True},
        {"operation": "mean"},
        {"grounds": [{"role": "keep", "quote": "x" * 257}]},
        {"grounds": [{"role": "keep", "quote": "x", "occurrence": 0}]},
        {"grounds": [{"role": "keep", "quote": "x"}] * 33},
        {"grounds": [{"role": "keep", "quote": "x", "value": ["2045"]}]},
        {"base_scope": "s_0"},
        {"selected": ["2045"]},
        {"version": 1},
    ],
)
def test_no_server_owned_fields_or_coercions(override):
    with pytest.raises(ValidationError):
        Interpretation.model_validate({"operation": "read", "grounds": [], **override})
