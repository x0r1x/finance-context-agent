"""Оговорки неполных пар: пары называют свои операнды, потолок рядов не режет молча.

Класс: пара, у которой нет значения или периоды обрезаны, не прячется за удавшимися соседями.
План ролей задан явно (RolePlan), порядок слов вопроса не используется.
"""

from __future__ import annotations

import pytest

from finance_context_agent.aggregates import CALC_CAP
from finance_context_agent.operations import OP_SHARE, RolePlan, operation_outcome

PARTS = ["Пошлина", "Сборы", "Аренда", "Взносы"]
WHOLE = "Поступления"


def _plan(names):
    return RolePlan({**{n: "compared" for n in names if n != WHOLE}, WHOLE: "base"}, (), False)


@pytest.mark.parametrize("missing", [("Пошлина", "Сборы"), ("Аренда", "Взносы"), ("Сборы",)])
def test_a_failed_pair_names_its_own_operands_even_if_a_neighbor_succeeded(missing):
    names = [*PARTS, WHOLE]
    series = {n: [("2022", None if n in missing else "80")] for n in names}
    out = operation_outcome([OP_SHARE], names, series, {}, str, roles=_plan(names))
    assert len(out.calc_steps) == len(PARTS) - len(missing), out
    for name in missing:
        assert name in out.text, out.text
    assert len(set(out.gaps)) >= len(missing), out.gaps


@pytest.mark.parametrize("extra", [1, 3])
def test_a_pair_does_not_silently_drop_periods_beyond_its_calculation_cap(extra):
    names = ["Комиссия", WHOLE]
    series = {
        n: [(str(1800 + i), v) for i in range(CALC_CAP + extra)]
        for n, v in zip(names, ["20", "80"], strict=True)
    }
    out = operation_outcome([OP_SHARE], names, series, {}, str, roles=_plan(names))
    assert out.gaps or f"| {series[names[0]][-1][0]} |" in out.text
