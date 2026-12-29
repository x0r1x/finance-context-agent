from collections import UserDict
from decimal import ROUND_UP, Decimal, Inexact, localcontext

import pytest

from finance_context_agent.agent.domain import Calculation, Evidence, Fact, Position
from finance_context_agent.agent.verify.arithmetic import operand_names, verify_calculation
from finance_context_agent.agent.verify.comparisons import compare, satisfies


def point(value, cell="G5", *, unit="RUB", scale=1, period="2036", version=2):
    source = Position(
        row_key="forecast|" + cell[1:], sheet="Прогноз", cell=cell,
        unit=unit, scale=scale, period=period,
    )
    return Evidence(version=version, fact=Fact(source=source, value=value))


def saved(expression, operands, result, unit="RUB"):
    return Calculation(
        expression=expression, operands=operands, result=result, unit=unit,
        evaluator_version="agent-calc/1", execution_id="execution", method_version="example/1",
    )


def test_recompute_from_original_facts_in_expression_order_and_scale_once():
    gross = point("2.5", scale=1000)
    debt = point(500, "G8")
    rate = point(10, "G9", unit="ratio", scale=".01")
    inputs = {"rate": rate, "debt": debt, "выручка": gross}
    expression = "-(-(выручка - debt) * (+1 - rate)) / выручка"
    assert operand_names(expression) == ("выручка", "debt", "rate")
    calc = saved(expression, (gross, debt, rate), ".72", "ratio")
    verify_calculation(calc, inputs)
    for change, code in [
        ({"evaluator_version": "calc/1"}, "evaluator_version"),
        ({"operands": (debt, gross, rate)}, "operand_order_or_source"),
        ({"expression": expression.replace("debt", "other")}, "operand_names"),
        ({"unit": "RUB"}, "result_unit"),
        ({"result": Decimal("720")}, "result_value"),
    ]:
        with pytest.raises(ValueError, match=code):
            verify_calculation(calc.model_copy(update=change), inputs)
    with pytest.raises(ValueError, match="operand_names"):
        verify_calculation(calc, {**inputs, "extra": rate})


def test_replay_uses_the_same_evidence_that_passed_the_binding_check():
    class Changing(UserDict):
        def __getitem__(self, name):
            first = self.data[name]
            self.data[name] = point(38)
            return first

    original = point(37)
    with pytest.raises(ValueError, match="result_value"):
        verify_calculation(saved("x", (original,), 38), Changing(x=original))


def test_equal_numbers_need_the_right_year_and_binding():
    old, new = point(73, "F5", period="2035"), point(73)
    calc = saved("new - old", (new, old), 0)
    periods = {"old": "2035", "new": "2036"}
    inputs = {"old": old, "new": new}
    verify_calculation(calc, inputs, expected_periods=periods)
    with pytest.raises(ValueError, match="explicit_periods_required"):
        verify_calculation(calc, inputs)
    with pytest.raises(ValueError, match="operand_period"):
        verify_calculation(calc, inputs, expected_periods={"old": "2036", "new": "2035"})
    with pytest.raises(ValueError, match="operand_order_or_source"):
        verify_calculation(calc, {"old": new, "new": new}, expected_periods=periods)


@pytest.mark.parametrize(("last", "even"), [("1", "0"), ("3", "2")])
def test_round_only_division_at_digit_80_independent_of_ambient_context(last, even):
    x = point("2" + "0" * 78 + last)
    result = Decimal("1" + "0" * 78 + even)
    with localcontext() as ctx:
        ctx.prec = 3
        ctx.rounding = ROUND_UP
        ctx.traps[Inexact] = True
        verify_calculation(saved("x / 2", (x,), result), {"x": x})
        y = point("1e24")
        verify_calculation(saved("y * 1.000000000000000000000001 - y", (y,), 1), {"y": y})
        assert ctx.prec == 3 and ctx.rounding == ROUND_UP and ctx.traps[Inexact]


@pytest.mark.parametrize(("expression", "other", "code"), [
    ("a - b", point(1, "G6", version=3), "scenario_version"),
    ("a - b", point(1, "G6", unit="USD"), "incompatible_units"),
    ("a * b", point(1, "G6"), "incompatible_units"),
    ("a / b", point(1, "G6", unit="RUB/t"), "incompatible_units"),
    ("a / (b - b)", point(1, "G6"), "division_by_zero"),
    ("a + b", point("1e-80", "G6"), "decimal_range_or_precision"),
    ("a + b", point("1e1000", "G6"), "decimal_range_or_precision"),
])
def test_cannot_certify_invalid_operations(expression, other, code):
    a = point(1)
    with pytest.raises(ValueError, match=code):
        verify_calculation(saved(expression, (a, other), 1), {"a": a, "b": other})


@pytest.mark.parametrize("text", [
    "2.0", "x.real", "f(x)", "x ** 2", "x // 2", "x + True", "x # - y", "x +",
    "+" * 41 + "x", "x" * 501, "x * 1e1000",
])
def test_name_recovery_obeys_the_same_bounded_grammar(text):
    with pytest.raises(ValueError):
        operand_names(text)


def test_direction_and_threshold_use_exact_decimals():
    left, right = Decimal("4.90"), Decimal(".66")
    with localcontext() as ctx:
        ctx.prec = 1
        assert compare(left, right) == Decimal("4.24")
        assert compare(right, left) == Decimal("-4.24")
        assert compare(Decimal("1e999"), Decimal("1e-999")) == Decimal("9" * 1998 + "e-999")
    assert [satisfies(left, op, left) for op in ("<", "<=", "=", ">=", ">")] == [
        False, True, True, True, False,
    ]
    assert satisfies(right, "<", left) and satisfies(left, ">", right)
    with pytest.raises(ValueError, match="comparison_operator"):
        satisfies(left, "!=", right)
    for invalid in (Decimal("NaN"), Decimal("Infinity"), 4.90):
        with pytest.raises(ValueError, match="comparison_value"):
            compare(invalid, right)
        with pytest.raises(ValueError, match="comparison_value"):
            satisfies(left, "=", invalid)
