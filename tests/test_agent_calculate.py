from decimal import ROUND_DOWN, Decimal, localcontext

import pytest

from finance_context_agent.agent.domain import Calculation, Evidence, Fact, Position
from finance_context_agent.agent.tools.calculate import calculate


def operand(value, cell, *, unit="RUB", scale=1, period="2028", version=2):
    source = Position(
        sheet="Прогноз", cell=cell, row_key=f"forecast|{cell[1:]}", period=period,
        unit=unit, scale=scale, axis="year", owner="plant", basis="budget",
    )
    return Evidence(version=version, fact=Fact(source=source, value=value))


def run(expression, bindings, **kwargs):
    return calculate(
        expression, bindings, execution_id="local-8", method_version="test/1", **kwargs,
    )


def test_headroom_keeps_original_inputs_and_returns_base_units():
    cfads = operand(147, "F9", scale=1_000_000)
    service = operand(105, "F10", scale=1_000_000)
    result = calculate(
        "cfads - 1.3 * service", {"service": service, "cfads": cfads},
        execution_id="local-3", method_version="headroom/1",
    )
    assert Calculation.model_validate_json(result.model_dump_json()) == Calculation(
        execution_id="local-3", method_version="headroom/1", evaluator_version="agent-calc/1",
        expression="cfads - 1.3 * service", operands=(cfads, service),
        result="10500000", unit="RUB",
    )


def test_replay_follows_first_occurrence_even_with_repeated_names_and_mixed_scales():
    debt = operand("2.1", "H7", scale=1000)
    cash = operand("840", "H5")
    result = run("(z - a) / z", {"a": cash, "z": debt})
    assert (result.result, result.unit) == (Decimal("0.6"), "ratio")
    saved = Calculation.model_validate_json(result.model_dump_json())
    assert saved.operands == (debt, cash)
    assert run(saved.expression, dict(zip(("z", "a"), saved.operands, strict=True))) == result


def test_dimensionless_operand_uses_its_own_scale():
    inputs = {"amount": operand(12, "D4"), "rate": operand(15, "D9", unit="ratio", scale="0.01")}
    result = run("amount * (1 + rate)", inputs)
    assert (result.result, result.unit) == (Decimal("13.80"), "RUB")


def test_a_bound_input_must_not_disappear_from_the_saved_calculation():
    a = operand(73, "F5")
    b = operand(73, "F6")
    with pytest.raises(ValueError, match="unused operand"):
        run("debt - debt", {"debt": a, "cash": b})


def test_literal_and_sources_keep_digits_independent_of_the_callers_decimal_context():
    inputs = {"x": operand("999999999999999991700", "G3"), "y": operand("1e21", "G4")}
    with localcontext() as ctx:
        ctx.prec = 3
        ctx.rounding = ROUND_DOWN
        result = run("x - 0.99999999999999999999993 * y", inputs)
        third = run("-(-x / +3)", {"x": operand(2, "G3")})
        assert ctx.prec == 3 and ctx.rounding == ROUND_DOWN
    assert result.result == Decimal("-8299.93")
    assert third.result == Decimal("0." + "6" * 79 + "7")
    assert third.unit == "RUB"


def test_explicit_cross_period_comparison_rejects_equal_value_in_the_wrong_year():
    now = operand(73, "G38", period="2036", unit="USD")
    then = operand(73, "F38", period="2035", unit="USD")
    periods = {"now": "2036", "then": "2035"}
    inputs = {"now": now, "then": then}
    with pytest.raises(ValueError, match="explicit periods"):
        run("now - then", inputs)
    result = run("now - then", inputs, expected_periods=periods)
    assert result.result == 0 and result.operands == (now, then)
    with pytest.raises(ValueError, match="operand period"):
        run("now - then", {"now": then, "then": then}, expected_periods=periods)


@pytest.mark.parametrize(("expression", "other", "reason"), [
    ("x + y", operand(1, "J6", unit="USD"), "units"),
    ("x / y", operand(1, "J6", unit="RUB/t"), "units"),
    ("x * y", operand(1, "J6"), "units"),
    ("x - 1.25", operand(1, "J6"), "units"),
    ("x / (y - y)", operand(1, "J6"), "division by zero"),
    ("x / y", operand("0.0", "J6"), "division by zero"),
    ("x - y", operand(1, "J6", version=3), "versions"),
    ("x + y", operand("1e-80", "J6"), "precision"),
    ("x * 1e1000", operand(1, "J6"), "range"),
])
def test_refuses_unsupported_or_inexact_operations(expression, other, reason):
    with pytest.raises(ValueError, match=reason):
        run(expression, {"x": operand(1, "J5"), "y": other})


@pytest.mark.parametrize("expression", [
    "1.1 + 2", "x + missing", "x ** 2", "x // 1", "x.real", "f(x)", "x[0]", "x * True",
    "x # + y", "x +", "+" * 45 + "x", "x" * 501,
])
def test_only_bounded_arithmetic_with_a_source(expression):
    with pytest.raises(ValueError):
        run(expression, {"x": operand(10, "A1")})
