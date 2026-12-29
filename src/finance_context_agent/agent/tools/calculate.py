"""Local arithmetic on facts already selected from a scenario snapshot."""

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
    localcontext,
)

from finance_context_agent.agent.domain import Calculation, Evidence

EVALUATOR_VERSION = "agent-calc/1"
_CONTEXT = Context(
    prec=80, rounding=ROUND_HALF_EVEN, Emin=-999, Emax=999,
    traps=[Clamped, DivisionByZero, Inexact, InvalidOperation, Overflow, Subnormal],
)
_RATIO = "ratio"
_Quantity = tuple[Decimal, str]


def _combine(op: ast.operator, left: _Quantity, right: _Quantity) -> _Quantity:
    a, u = left
    b, v = right
    if isinstance(op, ast.Add | ast.Sub) and u == v:
        return (a + b if isinstance(op, ast.Add) else a - b), u
    if isinstance(op, ast.Mult) and _RATIO in (u, v):
        return a * b, v if u == _RATIO else u
    if isinstance(op, ast.Div) and (u == v or v == _RATIO):
        if not b:
            raise ValueError("division by zero")
        with localcontext() as ctx:
            ctx.traps[Inexact] = False
            return a / b, _RATIO if u == v else u
    raise ValueError("incompatible units")


def calculate(
    expression: str,
    bindings: Mapping[str, Evidence],
    *,
    execution_id: str,
    method_version: str,
    expected_periods: Mapping[str, str] | None = None,
) -> Calculation:
    """Return a base-unit result with each original operand in first-use order.

    Position.unit is the confirmed base unit, with "ratio" for dimensionless
    inputs. Only division may round (80 significant digits, half even).
    Cross-period operations require an explicit period per name. The caller
    resolves the snapshot and verifies publication access.
    """
    if not isinstance(expression, str) or not 0 < len(expression) <= 500:
        raise ValueError("invalid expression length")
    expression = expression.strip()
    if not re.fullmatch(r"[\w.()+*/ \t-]+", expression):
        raise ValueError("invalid expression")
    try:
        tree = ast.parse(expression, mode="eval")
    except (SyntaxError, ValueError, RecursionError) as exc:
        raise ValueError("invalid expression") from exc

    operands: dict[str, Evidence] = {}
    values: dict[str, _Quantity] = {}

    def visit(node: ast.expr, depth: int = 0) -> _Quantity:
        if depth > 40:
            raise ValueError("expression too deep")
        if isinstance(node, ast.BinOp) and isinstance(
            node.op, ast.Add | ast.Sub | ast.Mult | ast.Div
        ):
            return _combine(node.op, visit(node.left, depth + 1), visit(node.right, depth + 1))
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.UAdd | ast.USub):
            value, unit = visit(node.operand, depth + 1)
            return (-value if isinstance(node.op, ast.USub) else value), unit
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            # The parser may have rounded node.value. Read the literal's original digits.
            return +Decimal(ast.get_source_segment(expression, node)), _RATIO
        if isinstance(node, ast.Name) and ast.get_source_segment(expression, node) == node.id:
            name = node.id
            if name not in values:
                item = bindings.get(name)
                if not isinstance(item, Evidence):
                    raise ValueError("missing evidence")
                source = item.fact.source
                operands[name] = item
                values[name] = (+item.fact.value * +source.scale, source.unit)
            return values[name]
        raise ValueError("unsupported expression")

    try:
        with localcontext(_CONTEXT):
            result, unit = visit(tree.body)
    except DecimalException as exc:
        raise ValueError("decimal range or precision exceeded") from exc
    if not operands:
        raise ValueError("missing evidence")
    if operands.keys() != bindings.keys():
        raise ValueError("unused operand")
    if len({item.version for item in operands.values()}) != 1:
        raise ValueError("mixed scenario versions")
    positions = [item.fact.source.reference for item in operands.values()]
    if len({ref.publication if ref else None for ref in positions}) != 1:
        raise ValueError("mixed publication references")
    bindings_by_cell = {}
    for ref in positions:
        if ref and bindings_by_cell.setdefault(ref.position_id, ref.binding_id) != ref.binding_id:
            raise ValueError("alternative bindings of the same cell")
    periods = {name: item.fact.source.period for name, item in operands.items()}
    if expected_periods is None:
        if len(set(periods.values())) != 1:
            raise ValueError("explicit periods required")
    elif periods != expected_periods:
        raise ValueError("unexpected operand period")
    return Calculation(
        execution_id=execution_id, method_version=method_version,
        evaluator_version=EVALUATOR_VERSION, expression=expression,
        operands=tuple(operands.values()), result=result, unit=unit,
    )
