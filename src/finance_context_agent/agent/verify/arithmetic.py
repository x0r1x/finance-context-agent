"""Independent replay of agent-calc/1 against named, externally resolved facts."""

import ast
import re
from collections.abc import Mapping
from decimal import (
    ROUND_HALF_EVEN,
    Clamped,
    Context,
    Decimal,
    DecimalException,
    DivisionByZero,
    Inexact,
    InvalidOperation,
    Overflow,
    Subnormal,
)

from finance_context_agent.agent.domain import Calculation, Evidence, Fact, Publication

type _Token = str | Decimal | ast.operator | ast.unaryop
type _Quantity = tuple[Decimal, str]


def _context() -> Context:
    return Context(
        prec=80, rounding=ROUND_HALF_EVEN, Emin=-999, Emax=999,
        traps=[Clamped, DivisionByZero, Inexact, InvalidOperation, Overflow, Subnormal],
    )


def _parse(expression: str) -> tuple[tuple[str, ...], list[_Token]]:
    """Compile only bounded arithmetic to postfix order, without executing Python."""
    if not isinstance(expression, str) or len(expression) > 500:
        raise ValueError("expression")
    text = expression.strip()
    if not re.fullmatch(r"[\w.()+*/ \t-]+", text):
        raise ValueError("expression")
    program: list[_Token] = []
    exact = _context()

    def emit(node: ast.expr, depth: int) -> None:
        if depth > 40:
            raise ValueError("expression_depth")
        match node:
            case ast.BinOp(left, ast.Add() | ast.Sub() | ast.Mult() | ast.Div() as op, right):
                emit(left, depth + 1)
                emit(right, depth + 1)
                program.append(op)
            case ast.UnaryOp(ast.UAdd() | ast.USub() as sign, operand):
                emit(operand, depth + 1)
                program.append(sign)
            case ast.Name(name) if ast.get_source_segment(text, node) == name:
                program.append(name)
            case ast.Constant(value) if type(value) in (int, float):
                # Preserve the digits from the source even for literals parsed as floats.
                literal = ast.get_source_segment(text, node)
                program.append(exact.create_decimal(literal.replace("_", "")))
            case _:
                raise ValueError("expression")

    try:
        emit(ast.parse(text, mode="eval").body, 0)
    except (SyntaxError, RecursionError) as exc:
        raise ValueError("expression") from exc
    except DecimalException as exc:
        raise ValueError("decimal_range_or_precision") from exc
    names = tuple(dict.fromkeys(t for t in program if isinstance(t, str)))
    if not names:
        raise ValueError("operand_names")
    return names, program


def operand_names(expression: str) -> tuple[str, ...]:
    """Recover the first-use order recorded by agent-calc/1."""
    return _parse(expression)[0]


def _calculation_base(fact: Fact) -> Decimal:
    """Keep the original agent-calc/1 limits for every operand, including positions."""
    exact = _context()
    try:
        return exact.multiply(exact.plus(fact.value), exact.plus(fact.source.scale))
    except DecimalException as exc:
        raise ValueError("decimal_range_or_precision") from exc


def base_value(fact: Fact, *, publication: Publication | None = None) -> Decimal:
    """Quote a direct observation in its source profile, independent of agent-calc/1."""
    positional = (
        publication.schema_version == "positions-1" if publication is not None
        else getattr(fact.source, "reference", None) is not None
    )
    if not positional:
        return _calculation_base(fact)
    # The reader checked both lexemes. Each has at most 128 characters and
    # an explicit exponent of at most +/-1000. Bound even an edited product.
    extent = 2 * (1000 + 128)
    exact = Context(
        prec=2 * 128, Emin=-extent, Emax=extent,
        traps=[Clamped, Inexact, InvalidOperation, Overflow, Subnormal],
    )
    try:
        return exact.multiply(fact.value, fact.source.scale)
    except DecimalException as exc:
        raise ValueError("decimal_range_or_precision") from exc


def _replay(program: list[_Token], inputs: Mapping[str, Evidence]) -> _Quantity:
    exact = _context()
    division = exact.copy()
    division.traps[Inexact] = False
    values: dict[str, _Quantity] = {}
    for name, item in inputs.items():
        fact = item.fact
        values[name] = _calculation_base(fact), fact.source.unit

    stack: list[_Quantity] = []
    for token in program:
        if isinstance(token, str):
            stack.append(values[token])
        elif isinstance(token, Decimal):
            stack.append((token, "ratio"))
        elif isinstance(token, ast.unaryop):
            value, unit = stack.pop()
            stack.append((exact.minus(value) if isinstance(token, ast.USub) else value, unit))
        else:
            b, right = stack.pop()
            a, left = stack.pop()
            if isinstance(token, ast.Add | ast.Sub) and left == right:
                operation = exact.add if isinstance(token, ast.Add) else exact.subtract
                stack.append((operation(a, b), left))
            elif isinstance(token, ast.Mult) and "ratio" in (left, right):
                stack.append((exact.multiply(a, b), right if left == "ratio" else left))
            elif isinstance(token, ast.Div) and (left == right or right == "ratio"):
                if b.is_zero():
                    raise ValueError("division_by_zero")
                stack.append((division.divide(a, b), "ratio" if left == right else left))
            else:
                raise ValueError("incompatible_units")
    return stack.pop()


def verify_calculation(
    calc: Calculation,
    bindings: Mapping[str, Evidence],
    *,
    expected_periods: Mapping[str, str] | None = None,
) -> None:
    """Check arithmetic only. The caller binds names to the authorized snapshot."""
    if calc.evaluator_version != "agent-calc/1":
        raise ValueError("evaluator_version")
    names, program = _parse(calc.expression)
    if not isinstance(bindings, Mapping) or len(bindings) != len(names):
        raise ValueError("operand_names")
    # Resolve once. A live Mapping can return a different fact on a second lookup.
    inputs = dict(bindings)
    if set(names) != inputs.keys():
        raise ValueError("operand_names")
    operands = tuple(inputs[name] for name in names)
    if not all(isinstance(item, Evidence) for item in operands) or operands != calc.operands:
        raise ValueError("operand_order_or_source")
    if len({item.version for item in operands}) != 1:
        raise ValueError("scenario_version")
    periods = {name: item.fact.source.period for name, item in inputs.items()}
    if expected_periods is None:
        if len(set(periods.values())) != 1:
            raise ValueError("explicit_periods_required")
    elif periods != expected_periods:
        raise ValueError("operand_period")

    try:
        value, unit = _replay(program, inputs)
    except DecimalException as exc:
        raise ValueError("decimal_range_or_precision") from exc
    if unit != calc.unit:
        raise ValueError("result_unit")
    if not isinstance(calc.result, Decimal) or not calc.result.is_finite() or value != calc.result:
        raise ValueError("result_value")
