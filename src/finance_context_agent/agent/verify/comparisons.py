"""Signed differences and threshold predicates over comparable base-unit values."""

from decimal import Context, Decimal, DecimalException, Inexact, InvalidOperation, Overflow
from operator import eq, ge, gt, le, lt

_PREDICATES = {"<": lt, "<=": le, "=": eq, ">=": ge, ">": gt}


def _check(left: Decimal, right: Decimal) -> None:
    if not all(isinstance(x, Decimal) and x.is_finite() for x in (left, right)):
        raise ValueError("comparison_value")


def compare(left: Decimal, right: Decimal) -> Decimal:
    """Return left minus right exactly, including the direction of the difference."""
    _check(left, right)
    # Cover the full agent-calc/1 exponent span, 80 digits and a possible carry.
    exact = Context(prec=2 * 999 + 80 + 1, traps=[Inexact, InvalidOperation, Overflow])
    try:
        return exact.subtract(left, right)
    except DecimalException as exc:
        raise ValueError("comparison_value") from exc


def satisfies(left: Decimal, operator: str, right: Decimal) -> bool:
    _check(left, right)
    if not isinstance(operator, str) or operator not in _PREDICATES:
        raise ValueError("comparison_operator")
    return _PREDICATES[operator](left, right)
