import pytest

from finance_context_agent.prior_context import continue_question, periods_of


@pytest.mark.parametrize("reference", ["за тот же год", "в том же году", "за тот же период"])
def test_same_period_borrows_a_confirmed_annual_period(reference):
    result = continue_question(
        {"question": "Покажи запасы за 2028", "periods": ["2028"]},
        f"А расходы {reference}?",
        labels=["расходы"],
        subject_named=True,
    )
    assert not result.clarify
    assert periods_of(result.question, ["расходы"]) == ["2028"]


@pytest.mark.parametrize("periods", [[], ["2028", "2029"]])
def test_same_year_without_one_previous_year_asks_for_clarification(periods):
    result = continue_question(
        {"question": "Покажи запасы", "periods": periods},
        "А расходы за тот же год?",
        labels=["расходы"],
        subject_named=True,
    )
    assert result.gaps == ["period_form_unrecognized"]
