"""Decimal kernel. Inputs have already been checked and converted to common units."""

from decimal import Decimal


def extreme(values: list[Decimal], operation: str) -> tuple[Decimal, list[int]]:
    if operation not in {"min", "max"}:
        raise ValueError("unsupported_extremum")
    target = (min if operation == "min" else max)(values)
    return target, [i for i, v in enumerate(values) if v == target]


def subtract(left: Decimal, right: Decimal) -> Decimal:
    return left - right


def relative_change(current: Decimal, base: Decimal) -> Decimal:
    """Return a fraction. A non-positive base needs a separate decision."""
    if base <= 0:
        raise ValueError("non_positive_base")
    return subtract(current, base) / base
