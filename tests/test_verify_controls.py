"""Independent controls for financial claims, with hand-computed expected results."""

from decimal import ROUND_DOWN, Decimal, Inexact, localcontext

import pytest

from finance_context_agent.agent.domain import Calculation, Evidence, Fact, Position, Publication
from finance_context_agent.agent.memory.scenario import Version
from finance_context_agent.agent.tools.book import Book, Row
from finance_context_agent.agent.verify.arithmetic import verify_calculation
from finance_context_agent.agent.verify.comparisons import compare, satisfies
from finance_context_agent.agent.verify.evidence import Citation, cite, verify_citation


def _point(
    row: str, cell: str, value: str, *, period: str = "2036", scale: int = 1,
    unit: str = "EUR", version: int = 4,
) -> Evidence:
    source = Position(
        sheet="Расчёты", cell=cell, row_key=row, period=period, unit=unit, scale=Decimal(scale),
        axis="annual", owner="plant", basis="budget",
    )
    return Evidence(version=version, fact=Fact(source=source, value=Decimal(value)))


def _calc(
    expression: str, *operands: Evidence, result: str, unit: str = "EUR",
) -> Calculation:
    return Calculation(
        execution_id="run-17", method_version="local/1", evaluator_version="agent-calc/1",
        expression=expression, operands=operands, result=Decimal(result), unit=unit,
    )


def test_signed_cash_flow_converts_each_input_once_and_keeps_expression_order():
    payment = _point("payment", "J8", "1.205", scale=1000)
    refund = _point("refund", "J19", "42.75")
    bindings = {"refund": refund, "платёж": payment}
    # 1,205 EUR paid at an 80% share, plus a full refund of 42.75 EUR.
    calc = _calc("-платёж * (1 - 0.2) + refund", payment, refund, result="-921.25")
    verify_calculation(calc, bindings)
    for change in (
        {"result": Decimal("921.25")},
        {"unit": "ratio"},
        {"operands": (refund, payment)},
        {"evaluator_version": "agent-calc/2"},
    ):
        with pytest.raises(ValueError):
            verify_calculation(calc.model_copy(update=change), bindings)


@pytest.mark.parametrize("mismatch", [{"unit": "USD"}, {"version": 3}])
def test_matching_total_cannot_justify_mixing_currencies_or_scenarios(mismatch):
    rent = _point("rent", "J11", "150")
    service = _point("service", "J12", "30", **mismatch)
    calc = _calc("rent + service", rent, service, result="180")
    with pytest.raises(ValueError):
        verify_calculation(calc, {"rent": rent, "service": service})


def test_flat_year_over_year_growth_still_requires_the_right_year_for_each_role():
    current = _point("sales", "J6", "880")
    prior = _point("sales", "I6", "880", period="2035")
    calc = _calc("end / start - 1", current, prior, result="0", unit="ratio")
    periods = {"start": "2035", "end": "2036"}
    bindings = {"start": prior, "end": current}
    verify_calculation(calc, bindings, expected_periods=periods)
    with pytest.raises(ValueError):
        verify_calculation(calc, bindings)
    with pytest.raises(ValueError):
        verify_calculation(calc, bindings, expected_periods={"start": "2036", "end": "2035"})
    substitute = _point("sales-net", "I7", "880", period="2035")
    with pytest.raises(ValueError):
        verify_calculation(calc, {"start": substitute, "end": current}, expected_periods=periods)


@pytest.mark.parametrize("last,even", [("1", "0"), ("3", "2")])
def test_tie_at_the_precision_boundary_rounds_to_even(last, even):
    # The 81st significant digit of the quotient is exactly 5 in both cases.
    cash = _point("cash", "J22", "3." + "0" * 78 + last)
    prefix = "1.5" + "0" * 77
    calc = _calc("cash / 2", cash, result=prefix + even)
    wrong = calc.model_copy(update={"result": Decimal(prefix + "1")})
    with localcontext() as ctx:
        ctx.prec = 6
        ctx.rounding = ROUND_DOWN
        ctx.traps[Inexact] = True
        verify_calculation(calc, {"cash": cash})
        with pytest.raises(ValueError):
            verify_calculation(wrong, {"cash": cash})


def test_threshold_and_direction_use_unrounded_figures():
    floor = Decimal("1.00")
    actual = Decimal("0." + "9" * 88)
    with localcontext() as ctx:
        ctx.prec = 4
        assert compare(actual, floor) == Decimal("-1e-88")
        assert compare(floor, actual) == Decimal("1e-88")
        assert compare(actual, Decimal("0")) == actual
        assert satisfies(actual, "<", floor)
        assert not satisfies(actual, ">=", floor)
        assert satisfies(floor, "=", Decimal("1"))
        assert not satisfies(floor, ">", Decimal("1"))


def test_citation_keeps_original_label_and_source_but_uses_the_amended_amount():
    ref = Publication(
        publisher="north", publication_id="p1", file_id="f1", job_id="j1", schema_version="1",
    )
    original = _point("leases", "J27", "329", version=1)
    edited = _point("leases", "J27", "311")
    prior = _point("leases", "I27", "311", period="2035")
    row = Row(
        row_key="leases", sheet="Расчёты", label="Платёж по аренде (без НДС)",
        facts=(prior.fact, original.fact),
    )
    book = Book(publication=ref, rows=(row,))
    version = Version(
        number=4, parent=1, branch="revised", first=4, publication=ref,
        facts=(prior.fact, edited.fact),
    )
    expected = edited.fact.source
    citation = cite(book, version, edited)
    assert citation == Citation(publication=ref, evidence=edited, label=row.label)
    verify_citation(citation, book=book, version=version, expected=expected)

    other = ref.model_copy(update={"publisher": "south"})
    for wrong in (
        Citation(publication=other, evidence=edited, label=row.label),
        Citation(publication=ref, evidence=edited, label="Платеж по аренде (без НДС)"),
        cite(book, version, prior),
    ):
        with pytest.raises(ValueError):
            verify_citation(wrong, book=book, version=version, expected=expected)
    with pytest.raises(ValueError):
        cite(book, version, Evidence(version=4, fact=original.fact))
    with pytest.raises(ValueError):
        cite(book, version, edited.model_copy(update={"version": 1}))
    # The scope of this assertion is one known cell. A catalogue-wide statement
    # on the same partial book must fail separately in the claim verifier.
    partial = book.model_copy(update={"gaps": ("partial catalogue",)})
    assert cite(partial, version, edited) == citation
