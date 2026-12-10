"""Скрипт замера ролей: с верным планом CLM он считает всё верным и не ошибается в разметке."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

from finance_context_agent.clients.ranker import Margins
from tests.fakes import FakeRanker

ROOT = Path(__file__).resolve().parents[1]
_SPEC = importlib.util.spec_from_file_location("roles_eval", ROOT / "scripts" / "roles_eval.py")
assert _SPEC and _SPEC.loader
roles_eval = importlib.util.module_from_spec(_SPEC)
sys.modules["roles_eval"] = roles_eval
_SPEC.loader.exec_module(roles_eval)

MARGINS = Margins(pick_floor=0.55, pick_gap=0.15, menu_floor=0.25, menu_cap=8)
CASES = [c for c in roles_eval.cases() if c.supported]


def _reference_roles(case):
    """Эталонный план по разметке случая: база — последняя названная после связки."""
    compared = {a for a, _b in case.expected}
    base = {b for _a, b in case.expected}
    roles = {}
    for name in case.names:
        if name in base:
            roles[name] = "base"
        elif any(name in part.split(" + ") for part in compared):
            roles[name] = "compared"
    return roles


@pytest.mark.parametrize("case", [c for c in CASES if not c.ambiguous])
async def test_a_reference_plan_is_scored_correct(case):
    ranker = FakeRanker().push_plan(
        _reference_roles(case), together="together" if case.together else "separate"
    )
    got = await roles_eval.run_case(ranker, MARGINS, case)
    expected_grouping = None if case.together is None else True
    assert got == {"outcome": "correct", "grouping": expected_grouping, "polarity": True}, (
        case.question
    )


@pytest.mark.parametrize("case", [c for c in CASES if c.ambiguous])
async def test_an_unsure_plan_on_an_ambiguous_case_is_an_honest_clarification(case):
    ranker = FakeRanker().push_plan({}, top=0.4)
    got = await roles_eval.run_case(ranker, MARGINS, case)
    assert got["outcome"] == "clarify"


@pytest.mark.parametrize("case", [c for c in CASES if not c.ambiguous][:6])
async def test_an_unsure_plan_on_a_clear_case_is_a_needless_refusal_not_honesty(case):
    ranker = FakeRanker().push_plan({}, top=0.4)
    got = await roles_eval.run_case(ranker, MARGINS, case)
    assert got["outcome"] == "needless_refusal"


def test_multi_base_cases_are_marked_unsupported_not_failed():
    assert any(not c.supported for c in roles_eval.cases())
    assert all(c.bases > 1 for c in roles_eval.cases() if not c.supported)


async def _shares(plan_for):
    results = []
    for case in [c for c in roles_eval.cases() if c.supported]:
        ranker = FakeRanker()
        plan_for(ranker, case)
        results.append((case, await roles_eval.run_case(ranker, MARGINS, case)))
    return roles_eval.intent_counts(results)


async def test_a_model_that_always_refuses_gets_no_credit_for_grouping_or_polarity():
    got = await _shares(lambda r, c: r.push_plan({}, top=0.4))
    assert got["grouping_ok"] == 0 and got["polarity_ok"] == 0
    assert got["grouping_total"] > 0 and got["polarity_total"] > 0


async def test_a_perfect_plan_gets_the_maximum_on_both_intents():
    got = await _shares(
        lambda r, c: r.push_plan(
            _reference_roles(c), together="together" if c.together else "separate"
        )
        if not c.ambiguous else r.push_plan({}, top=0.4)
    )
    assert got["grouping_ok"] == got["grouping_total"] > 0
    assert got["polarity_ok"] == got["polarity_total"] > 0
