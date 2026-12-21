"""Количества у доказываемого набора наблюдений: не смешиваем размерность и шкалу."""

from __future__ import annotations

import re
from decimal import Decimal

import pytest

from finance_context_agent.row_quantities import prepare_row_quantities
from tests.fakes import observation


def _item(period, raw, cell, *, scale="m", factor=1_000_000, kind="money", currency="RUB"):
    obs = observation("row", period, raw, cell, scale=scale, scale_factor=factor)
    obs["unit"].update(kind=kind, currency=currency)
    obs["source"]["sheet"] = "Inputs"
    obs["timeline"] = {"axis_id": "periods"}
    return obs


def _money():
    return [
        _item("2021", "1.25", "B4"),
        _item("2022", "2.75", "C4"),
    ]


@pytest.mark.parametrize(("caption", "number"), [
    ("2 млн руб.", "2"),
    ("2\u202f000 тыс. ₽", "2000"),
    ("2000000 RUB", "2000000"),
])
def test_threshold_and_values_have_the_same_scale(caption, number):
    got = prepare_row_quantities(
        _money(), ["2021", "2022"], f"Где продажи выше {caption}?", threshold=number,
    )
    assert got.gap is None
    assert got.unit == "млн. руб."
    assert got.series == [("2021", "1.25"), ("2022", "2.75")]
    assert got.threshold == "2"


@pytest.mark.parametrize(("caption", "unit", "values"), [
    ("в млрд руб.", "млрд. руб.", ["0.00125", "0.00275"]),
    ("в тыс. ₽", "тыс. руб.", ["1250", "2750"]),
    ("в рублях", "руб.", ["1250000", "2750000"]),
])
def test_canonical_amount_converts_exactly_once(caption, unit, values):
    got = prepare_row_quantities(
        _money(), ["2021", "2022"], f"Максимальный оборот {caption}?", threshold=None,
    )
    assert got.gap is None
    assert got.unit == unit
    assert [amount for _, amount in got.series] == values


def test_a_threshold_and_output_scale_are_not_the_same_constraint():
    got = prepare_row_quantities(
        _money(), ["2021", "2022"], "Где продажи выше 2000 тыс. ₽? Ответ в млн руб.",
        threshold="2000",
    )
    assert got.gap is None
    assert got.threshold == "2"
    assert got.unit == "млн. руб."


def test_threshold_in_other_currency_and_compound_unit_not_matched_as_plain_currency():
    for caption in ("2 млн USD", "2 млн руб./кг", "2%"):
        got = prepare_row_quantities(
            _money(), ["2021", "2022"], f"Где продажи выше {caption}?", threshold="2",
        )
        assert got.gap
        assert got.series == []


def test_output_in_other_currency_is_not_relabelled():
    got = prepare_row_quantities(_money(), ["2021", "2022"], "Минимум в EUR?", threshold=None)
    assert got.gap and got.series == []


def test_mixed_compatible_scales_and_conflicting_currency():
    points = [_item("2021", "1500", "B4", scale="k", factor=1000), _money()[1]]
    got = prepare_row_quantities(points, ["2021", "2022"], "Максимум в млн руб.", threshold=None)
    assert got.gap is None
    assert got.series == [("2021", "1.5"), ("2022", "2.75")]
    points[1]["unit"]["currency"] = "EUR"
    got = prepare_row_quantities(points, ["2021", "2022"], "Максимум", threshold=None)
    assert got.gap and got.series == []


@pytest.mark.parametrize("mutate", [
    lambda obs: obs["unit"].update(scale="unknown"),
    lambda obs: obs.update(scale_factor=1000),
    lambda obs: obs.update(value="NaN"),
    lambda obs: obs.update(value="1e+99999"),
])
def test_unproven_amount_not_published(mutate):
    points = _money()
    mutate(points[1])
    got = prepare_row_quantities(points, ["2021", "2022"], "Максимум", threshold=None)
    assert got.gap and got.series == []


def test_undimensioned_plain_values_keep_zero_missing_and_window_order():
    points = [
        _item(key, value, cell, scale=None, factor=None, kind=None, currency=None)
        for key, value, cell in [
            ("2021", "-0.2", "B4"), ("2022", "0", "C4"), ("2028", "500", "Z4"),
        ]
    ]
    got = prepare_row_quantities(
        points, ["2022", "2023", "2021"], "Что не ниже 0?", threshold="0",
    )
    assert got.gap is None
    assert got.series == [("2022", "0"), ("2023", None), ("2021", "-0.2")]
    assert got.threshold == "0" and not got.unit


def test_two_different_cells_for_same_period_no_default_pick():
    points = [*_money(), _item("2021", "1.25", "G4")]
    got = prepare_row_quantities(points, ["2021", "2022"], "Максимум", threshold=None)
    assert got.gap and got.series == []


def test_identical_delivery_can_repeat_but_the_same_cell_cannot_prove_two_periods():
    a, b = _money()
    duplicate = prepare_row_quantities([a, a, b], ["2021", "2022"], "Максимум", threshold=None)
    assert duplicate.gap is None
    b["source"]["cell"] = a["source"]["cell"]
    invalid = prepare_row_quantities([a, b], ["2021", "2022"], "Максимум", threshold=None)
    assert invalid.gap and invalid.series == []


def test_rate_basis_is_known_from_observation_not_value_magnitude():
    points = [
        _item("2021", "0.15", "B4", scale=None, factor=None, kind="rate", currency=None),
        _item("2022", "130%", "C4", scale=None, factor=None, kind="rate", currency=None),
    ]
    got = prepare_row_quantities(
        points, ["2021", "2022"], "Где выше 25%? Покажи в %.", threshold="25",
    )
    assert got.gap is None
    assert got.unit == "%" and got.threshold == "25"
    assert got.series == [("2021", "15"), ("2022", "130")]
    refusal = prepare_row_quantities(points, ["2021", "2022"], "Где выше 0.25?", threshold="0.25")
    assert refusal.gap and refusal.series == []


def test_requested_scale_does_not_assign_unknown_currency_and_scale():
    points = [_item("2021", "17", "B4", kind=None, currency=None, scale=None, factor=None)]
    wrong = prepare_row_quantities(points, ["2021"], "Максимум в CAD", threshold=None)
    assert wrong.gap and wrong.series == []
    good = prepare_row_quantities(points, ["2021"], "Максимум", threshold=None)
    assert good.series == [("2021", "17")] and good.unit == ""


def test_display_limit_has_a_typed_gap():
    points = [_item("2021", "1e150", "B4")]
    got = prepare_row_quantities(points, ["2021"], "Максимум", threshold=None)
    assert got.gap and got.series == []


def test_raw_cache_and_proven_scale_are_not_replaced_by_rounded_normalized_value():
    points = _money()
    points[0]["normalized_value"] = "0"
    got = prepare_row_quantities(points, ["2021", "2022"], "Максимум", threshold=None)
    assert got.gap is None
    assert got.series == [("2021", "1.25"), ("2022", "2.75")]


@pytest.mark.parametrize("currency", ["RUB", "EUR", "USD"])
def test_a_currency_tag_on_a_rate_does_not_make_it_an_amount(currency):
    points = [_item("2021", "0.12", "B4", scale=None, factor=None, kind="rate", currency=currency)]
    rate = prepare_row_quantities(points, ["2021"], "Где выше 10%?", threshold="10")
    assert rate.gap is None
    assert rate.series == [("2021", "12")] and rate.unit == "%" and rate.threshold == "10"
    money = prepare_row_quantities(points, ["2021"], f"Где выше 10 {currency}?", threshold="10")
    assert money.gap and not money.series


def test_a_currency_tag_on_a_price_is_not_the_full_requested_unit():
    points = [_item("2021", "70", "B4", scale="unit", factor=1, kind="price", currency="USD")]
    amount = prepare_row_quantities(points, ["2021"], "Максимум в USD", threshold=None)
    assert amount.gap and not amount.series


@pytest.mark.parametrize("what", ["row", "sheet", "axis"])
def test_series_can_only_use_one_confirmed_source(what):
    points = _money()
    if what == "row":
        points[1]["row_key"] = "other"
    elif what == "sheet":
        points[1]["source"]["sheet"] = "Other"
    else:
        points[1]["timeline"]["axis_id"] = "other"
    got = prepare_row_quantities(points, ["2021", "2022"], "Максимум", threshold=None)
    assert got.gap and not got.series


@pytest.mark.parametrize("currency", ["EUR", "USD"])
def test_exact_currency_is_kept_with_no_implicit_fx_conversion(currency):
    points = [_item("2021", "17.5", "B4", scale="unit", factor=1, currency=currency)]
    got = prepare_row_quantities(points, ["2021"], f"Максимум в {currency}", threshold=None)
    assert got.gap is None
    assert got.series == [("2021", "17.5")] and got.unit == currency


def test_currency_format_without_a_multiplier_is_not_proof_of_base_units():
    points = [
        _item("2021", "300", "B4", scale=None, factor=None),
        _item("2022", "800", "C4", scale=None, factor=None),
    ]
    criteria = prepare_row_quantities(
        points, ["2021", "2022"], "Где выше 500 RUB?", threshold="500",
    )
    assert criteria.gap and not criteria.series
    unlabelled = prepare_row_quantities(points, ["2021", "2022"], "Максимум", threshold=None)
    assert unlabelled.series == [("2021", "300"), ("2022", "800")]
    assert not unlabelled.unit
    points[1]["unit"]["scale"] = "unit"
    partly = prepare_row_quantities(points, ["2021", "2022"], "Максимум", threshold=None)
    assert partly.gap and not partly.series


@pytest.mark.parametrize("requested", ["млрд долл. США", "млн UZS", "тыс. условных единиц"])
def test_a_known_scale_does_not_close_an_unparsed_output_unit(requested):
    got = prepare_row_quantities(
        _money(), ["2021", "2022"], f"Максимум. Ответ в {requested}.", threshold=None,
    )
    assert got.gap and not got.series


@pytest.mark.parametrize("requested", ["USD за баррель", "USD per tonne", "USD на кг"])
def test_a_currency_prefix_does_not_close_a_compound_output_unit(requested):
    points = [_item("2021", "17.5", "B4", scale="unit", factor=1, currency="USD")]
    got = prepare_row_quantities(
        points, ["2021"], f"Максимум в {requested}.", threshold=None,
    )
    assert got.gap and not got.series


def test_a_confirmed_unit_can_be_followed_by_a_formal_calendar_argument():
    for text in (
        "Максимум в млн руб. на 2022",
        "Где выше 2 млн руб. с 2021 по 2022?",
        "В какие годы выше 2 млн руб. за 2021–2022?",
    ):
        got = prepare_row_quantities(
            _money(), ["2021", "2022"], text, threshold="2" if "выше" in text else None,
        )
        assert got.gap is None
        assert got.unit == "млн. руб."


def test_threshold_does_not_lose_unconfirmed_unit_tail():
    points = [_item("2021", "17.5", "B4", scale="unit", factor=1, currency="USD")]
    got = prepare_row_quantities(points, ["2021"], "Где выше 10 USD за баррель?", threshold="10")
    assert got.gap and not got.series


@pytest.mark.parametrize("requested", ["UZS", "BTC"])
def test_a_bare_code_cannot_silently_leave_the_old_currency(requested):
    got = prepare_row_quantities(
        _money(), ["2021", "2022"], f"Максимум. Ответ в {requested}.", threshold=None,
    )
    assert got.gap and not got.series


def test_confirmed_observed_sheet_references_are_not_currency_requests():
    points = _money()
    for point in points:
        point["source"]["sheet"] = "PNL"
    for text in ("Максимум на листе PNL?", "В листе PNL покажи максимум.", "Максимум в «PNL»."):
        got = prepare_row_quantities(points, ["2021", "2022"], text, threshold=None)
        assert not got.gap and got.unit == "млн. руб."


def test_lowercase_three_letter_word_is_not_a_currency_request():
    got = prepare_row_quantities(_money(), ["2021", "2022"], "Максимум в том году?", threshold=None)
    assert not got.gap and got.unit == "млн. руб."


@pytest.mark.parametrize("token", ["ICR", "NPV", "XYZ", "icr"])
@pytest.mark.parametrize("question", ["Где DSCR ниже 1.2 {}?", "Где DSCR в {} ниже 1.2?"])
@pytest.mark.parametrize("folded", [False, True])
def test_three_letter_labels_do_not_set_ratio_units(token, question, folded):
    points = [_item("2021", "1.1", "B4", scale=None, factor=None, kind="ratio", currency=None)]
    raw = question.format(token)
    got = prepare_row_quantities(
        points, ["2021"], raw.casefold() if folded else raw, threshold="1.2",
        raw_question=raw if folded else None,
    )
    assert got.gap is None and got.series == [("2021", "1.1")]
    assert got.threshold == "1.2" and not got.unit


@pytest.mark.parametrize("code", ["CAD", "chf", "GBP", "RUR"])
def test_known_currency_still_conflicts_with_ratio(code):
    points = [_item("2021", "1.1", "B4", scale=None, factor=None, kind="ratio", currency=None)]
    got = prepare_row_quantities(points, ["2021"], f"Где ниже 1.2 {code}?", threshold="1.2")
    assert got.gap == "condition_threshold_unit" and not got.series


def test_label_after_separator_does_not_extend_a_unit():
    got = prepare_row_quantities(
        _money(), ["2021"], "Максимум в млн руб., ICR за 2021?", threshold=None,
    )
    assert got.gap is None and got.unit == "млн. руб."


@pytest.mark.parametrize("caption", ["XYZ/кг", "abc ÷ кг", "XYZ per tonne"])
def test_unknown_compound_unit_is_rejected_for_threshold_and_output(caption):
    limit = prepare_row_quantities(_money(), ["2021"], f"Где ниже 2 {caption}?", threshold="2")
    assert limit.gap == "condition_threshold_unit" and not limit.series
    output = prepare_row_quantities(_money(), ["2021"], f"Максимум в {caption}?", threshold=None)
    assert output.gap == "aggregate_not_computed:unit" and not output.series


def test_case_is_restored_only_for_a_visible_formal_slot_not_a_masked_label():
    from finance_context_agent.parts import operator_text

    question = "Строка Straße EUR: максимум за 2021 в UZS."
    masked = operator_text(question, ["Straße EUR"], confirmed_labels=["Straße EUR"])
    assert "uzs" in masked and "eur" not in masked
    got = prepare_row_quantities(
        _money(), ["2021", "2022"], masked, threshold=None, raw_question=question,
    )
    assert got.gap and not got.series

    subject = "Максимум в PNL за 2021?"
    masked = operator_text(subject, ["PNL"], confirmed_labels=["PNL"])
    got = prepare_row_quantities(
        _money(), ["2021", "2022"], masked, threshold=None, raw_question=subject,
    )
    assert got.gap is None and got.unit == "млн. руб."


def test_an_exact_currency_passes_only_if_proved_by_the_source():
    points = [_item("2021", "1700", "B4", scale="unit", factor=1, currency="UZS")]
    got = prepare_row_quantities(
        points, ["2021"], "максимум в uzs", threshold=None, raw_question="Максимум в UZS",
    )
    assert got.gap is None and got.unit == "UZS"


@pytest.mark.parametrize("router", [False, True])
@pytest.mark.parametrize(("ending", "unit", "result"), [
    ("в млрд руб. и назови год", "млрд. руб.", "1.02"),
    ("в млн руб. на листе Итоги", "млн. руб.", "1020.00"),
    ('в тыс. ₽ in sheet «Итоги»', "тыс. руб.", "1020000.00"),
    ("в млн руб. и укажи период", "млн. руб.", "1020.00"),
])
async def test_unit_can_end_before_a_separate_question_argument(router, ending, unit, result):
    from tests.test_bound_row_commands_api import _chat, _ranker, _series

    parser = _series(["2022", "2023", "2024"])
    for item in parser.observations[("job-1", "np")]:
        item["unit"] = {"kind": "money", "scale": "m", "currency": "RUB"}
        item["scale_factor"] = 1_000_000
        item["normalized_value"] = str(int(item["value"]) * 10_000_000)
        item["value"] = str(int(item["value"]) * 10)
        item["source"]["sheet"] = "Итоги"
        item["timeline"] = {"axis_id": "Ledger!r4"}
    body, answer = await _chat(
        parser, _ranker(router, "range_max"), router,
        f"Чистая прибыль: покажи максимум за 2022–2024 {ending}.",
    )
    assert body["satisfactory"] is True, body
    matched = re.search(r"максимум — ([\d.]+), период: (\d{4})", answer)
    assert matched and Decimal(matched.group(1)) == Decimal(result)
    assert matched.group(2) == "2024" and f"Единицы значений ряда: {unit}" in answer
    assert {c["cell"].split("!")[-1] for c in body["citations"]} == {"A0", "A1", "A2"}


@pytest.mark.parametrize("ending", [
    "в USD за баррель", "в USD и за баррель", "в USD и EUR",
    "в USD и в EUR", "в USD и миллионах долларов", "в UZS",
    "в UZS за тонну", "в XYZ/кг", "в тыс. USD, на кубометр", "в USD, per tonne",
    "в USD, и за литр", "в USD, EUR", "в USD, XYZ/кг", "в XYZ, на кг",
])
def test_coordinated_currencies_and_compound_dimensions_are_not_split_silently(ending):
    points = [_item("2021", "1700", "B4", scale="unit", factor=1, currency="USD")]
    got = prepare_row_quantities(points, ["2021"], f"Максимум {ending}?", threshold=None)
    assert got.gap and not got.series


def test_a_sheet_boundary_requires_the_confirmed_source_not_an_arbitrary_suffix():
    got = prepare_row_quantities(
        _money(), ["2021", "2022"], "Максимум в млн руб. на листе Отчёт", threshold=None,
    )
    assert got.gap and not got.series


def test_unit_can_be_followed_by_same_sheet_and_period_despite_a_masked_label():
    from finance_context_agent.parts import operator_text

    question = "MAX строки NPV в млн руб. на листе Inputs за 2022"
    masked = operator_text(question, ["NPV"], confirmed_labels=["NPV"])
    got = prepare_row_quantities(
        _money(), ["2022"], masked, threshold=None, raw_question=question,
    )
    assert got.gap is None
    assert got.series == [("2022", "2.75")] and got.unit == "млн. руб."


def test_threshold_unit_can_end_before_a_confirmed_source_argument():
    quote = "Где продажи выше 2 млн руб. на листе Inputs за 2022?"
    got = prepare_row_quantities(_money(), ["2021", "2022"], quote, threshold="2")
    assert got.gap is None and got.threshold == "2"


def test_another_output_constraint_is_not_removed_after_the_first():
    points = _money()
    duplicate = prepare_row_quantities(
        points, ["2021", "2022"], "Максимум в млн руб. и в млн ₽?", threshold=None,
    )
    assert duplicate.gap is None and duplicate.unit == "млн. руб."
    conflicting = prepare_row_quantities(
        points, ["2021", "2022"], "Максимум в млн руб. и в тыс. ₽?", threshold=None,
    )
    assert conflicting.gap and not conflicting.series


def test_confirmed_sheet_does_not_close_a_following_unit_denominator():
    points = [_item("2021", "1700", "B4", scale="unit", factor=1, currency="USD")]
    given = prepare_row_quantities(
        points, ["2021"], "Максимум в USD на листе Inputs за баррель", threshold=None,
    )
    assert given.gap and not given.series


@pytest.mark.parametrize("text", [
    "Максимум в млн руб., за 2022",
    "Максимум в млн руб., на листе Inputs",
    "Максимум в млн руб., и назови год.",
])
def test_comma_does_not_hide_an_independent_proved_argument(text):
    got = prepare_row_quantities(_money(), ["2021", "2022"], text, threshold=None)
    assert got.gap is None and got.unit == "млн. руб."
