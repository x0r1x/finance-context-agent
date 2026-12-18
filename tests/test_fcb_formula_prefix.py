"""Две формы записи FCB дают одинаковое локальное доказательство."""

from copy import deepcopy

import pytest

from finance_context_agent.citations import additive_formula, formula_text_of
from finance_context_agent.coefficient_rows import ratio_refs
from finance_context_agent.graph import OP_DIFF, _direct_row_origin, _same_binary_formula
from finance_context_agent.row_windows import prove_quarter_pair, row_formula_terms
from finance_context_agent.tools import _public_observation
from tests.test_quarter_pair import cells


@pytest.mark.parametrize("prefix", ["", "="])
def test_ratio_and_reset_are_independent_of_fcb_prefix(prefix):
    ratio = {
        "source": {"sheet": "Plan", "cell": "M20"},
        "formula": {"text": prefix + 'IFERROR(M15/-(M17+M18),"н/д")'},
    }
    assert ratio_refs(ratio) == (True, ((15, 13), (17, 13), (18, 13)))
    discrete, accumulated = cells()
    for item in discrete:
        item["formula"]["text"] = prefix + item["formula"]["text"].removeprefix("=")
    assert prove_quarter_pair("2035", discrete, accumulated)


@pytest.mark.parametrize("prefix", ["", "="])
def test_linear_binary_direct_and_additive_preserve_grammar(prefix):
    row = {"sheet": "План"}
    source = {"sheet": "План", "cell": "F12"}
    timeline = {"axis_id": "annual"}
    catalog = [
        {"sheet": "План", "row_key": f"План|{n}|annual", "axis_ids": ["annual"], "label": label}
        for n, label in ((7, "Приход"), (8, "Расход"))
    ]
    text = prefix + "F7 - F8"
    out = {"source": source, "timeline": timeline, "formula": {"text": text}}
    assert row_formula_terms(out, row, catalog) == [
        {"sign": "+", "label": "Приход"}, {"sign": "-", "label": "Расход"},
    ]
    operands = [{"source": {"sheet": "План", "cell": addr}} for addr in ["F7", "F8"]]
    assert _same_binary_formula(text, OP_DIFF, "План", operands)
    assert not _same_binary_formula(text, OP_DIFF, "План", operands[::-1])
    direct = {"source": source, "formula": {"text": prefix + "'План 2'!$F$7"}}
    assert _direct_row_origin(direct) == (("план", "F12"), ("план 2", "F7"))
    assert additive_formula(prefix + "SUM(F7,F8)")
    assert not additive_formula(prefix + "SUM(F7 F8)")


@pytest.mark.parametrize("text", [
    "==M15/-(M17+M18)", "= =M15/-(M17+M18)", 'IFERROR(M15/-(M17+M17),"н/д")',
    "Other!M15/-(M17+M18)", "M20/-(M17+M18)", "M15/(M17-M18)", None, {"text": "M15"},
])
def test_invalid_or_unproved_ratio_does_not_reduce_to_a_valid_one(text):
    item = {"source": {"cell": "M20"}, "formula": {"text": text}}
    assert ratio_refs(item) is None


@pytest.mark.parametrize("text", ["=", "==F7", "= =F7", "SUM(F7:F8)", "[Book]Sheet!F7"])
def test_invalid_direct_link_is_not_treated_as_stored_fact(text):
    item = {"source": {"sheet": "План", "cell": "F12"}, "formula": {"text": text}}
    assert _direct_row_origin(item) is None


@pytest.mark.parametrize("text", ["=F7-F8", " F7-F8  "])
def test_public_observation_retains_raw_formula_and_does_not_mutate_input(text):
    item = {"source": {"sheet": "План", "cell": "F12"}, "formula": {"text": text}}
    before = deepcopy(item)
    assert formula_text_of(item) == text
    assert _public_observation(item)["formula"]["text"] == text
    assert item == before

@pytest.mark.parametrize("broken", ["==", "= =", ""])
def test_malformed_reset_never_becomes_a_proved_pair(broken):
    discrete, accumulated = cells()
    fragment = discrete[2]["formula"]["text"].removeprefix("=")
    discrete[2]["formula"]["text"] = broken + fragment if broken else "="
    assert not prove_quarter_pair("2035", discrete, accumulated)


def test_absent_formula_is_still_a_stored_fact_but_malformed_payload_is_not():
    item = {"source": {"sheet": "План", "cell": "F12"}}
    assert _direct_row_origin(item) == (("план", "F12"), ("план", "F12"))
    assert _direct_row_origin({**item, "formula": {"text": False}}) is None
