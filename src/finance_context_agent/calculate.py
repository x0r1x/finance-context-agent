"""Decimal arithmetic over named cache cells. The model does not supply values."""

from __future__ import annotations

import ast
from decimal import Decimal, DivisionByZero, InvalidOperation
from typing import Any

from finance_context_agent.text_numbers import fold_decimal

_EMPTY = frozenset({"empty", "not_applicable"})
_OPS = {
    ast.Add: lambda left, right: left + right,
    ast.Sub: lambda left, right: left - right,
    ast.Mult: lambda left, right: left * right,
    ast.Div: lambda left, right: left / right,
}


def calculate(expression: str, bindings: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Evaluate ``expression``. Every name is a cache cell in ``bindings``."""
    try:
        tree = ast.parse(expression.strip(), mode="eval")
    except SyntaxError:
        return {"ok": False, "reason": "выражение не разбирается"}
    names: set[str] = set()
    literals: list[int] = []
    try:
        value = _eval(tree.body, bindings, names, literals)
    except CalculateError as exc:
        return {"ok": False, "reason": exc.reason}
    except (DivisionByZero, InvalidOperation, ZeroDivisionError):
        return {"ok": False, "reason": "деление на ноль"}
    if not names:
        return {"ok": False, "reason": "в выражении нет ячейки"}
    inputs = [_input(name, bindings[name]) for name in sorted(names)]
    return {
        "ok": True,
        "result": format(value.normalize(), "f"),
        "inputs": inputs,
        "literals": literals,
    }


class CalculateError(Exception):
    def __init__(self, reason: str) -> None:
        self.reason = reason
        super().__init__(reason)


def _eval(
    node: ast.AST,
    bindings: dict[str, dict[str, Any]],
    names: set[str],
    literals: list[int],
) -> Decimal:
    if isinstance(node, ast.BinOp):
        op = _OPS.get(type(node.op))
        if op is None:
            raise CalculateError("операция не разрешена")
        right = _eval(node.right, bindings, names, literals)
        if isinstance(node.op, ast.Div) and right == 0:
            raise CalculateError("деление на ноль")
        return op(_eval(node.left, bindings, names, literals), right)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.UAdd | ast.USub):
        value = _eval(node.operand, bindings, names, literals)
        if isinstance(node.op, ast.USub):
            return -value
        return value
    if isinstance(node, ast.Name):
        if node.id not in bindings:
            raise CalculateError("неизвестное имя")
        names.add(node.id)
        return _cell(bindings[node.id])
    if isinstance(node, ast.Constant) and type(node.value) is int:
        literals.append(node.value)
        return Decimal(node.value)
    raise CalculateError("выражение не разбирается")


def _cell(cell: dict[str, Any]) -> Decimal:
    status = str(cell.get("value_status") or "")
    if status in _EMPTY:
        raise CalculateError("пустой вход")
    if status == "zero_explicit":
        return Decimal(0)
    folded = fold_decimal(cell.get("value"))
    if folded is None:
        raise CalculateError("пустой вход")
    return Decimal(folded)


def _input(name: str, cell: dict[str, Any]) -> dict[str, Any]:
    shown = "0" if str(cell.get("value_status") or "") == "zero_explicit" else cell.get("value")
    return {
        "name": name,
        "row_key": cell.get("row_key"),
        "period_id": cell.get("period_id") or "",
        "value": shown,
        "value_status": cell.get("value_status") or "",
    }
