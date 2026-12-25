"""Варианты одного показателя и подтверждение замечаний взгляда кодом."""

import json
import logging

import pytest

from finance_context_agent.analyst import variants
from tests.test_analyst_book import BookParser, row, year_axis
from tests.test_analyst_loop import OK, SHEET, YEARS, Model, calls, content, plan, run, say

RATIO = {"unit": "ratio"}
BASE, WITHOUT, WITH = "PQR", "PQR (без кредитов)", "PQR включая запас"


def indicator(*rows, other_sheet=None):
    found = [row(SHEET, i + 2, label, values, hints=RATIO)
             for i, (label, values) in enumerate(rows)]
    axes = [year_axis(SHEET, YEARS)]
    if other_sheet:
        found.append(row("Лист2", 2, *other_sheet))
        axes.append(year_axis("Лист2", YEARS, axis_id="b"))
        found[-1] = row("Лист2", 2, *other_sheet, axis_id="b", hints=RATIO)
    return BookParser(axes, found)


DIFFERENT = [(BASE, ["1.5", "1.2", "1.8"]), (WITHOUT, ["1.6", "1.9", "0.9"])]
SAME = [(BASE, ["1.5", "1.2", "1.8"]), (WITHOUT, ["1.6", "1.1", "1.7"])]
THREE = [*DIFFERENT, (WITH, ["2.0", "2.1", "1.4"])]
READ = ("read_rows", {"rows": ["r0"]})


def answered(text, question, parser):
    answer = calls(say(text, (1, ["t1"])))
    model = Model(calls(plan((question, "value")), READ), answer, answer, OK, OK, OK)
    reply = run(model, question, parser=parser)
    sent = [model.sent(i) for i in range(1, len(model.seen))]
    remark = next((s.split("Есть варианты")[1] for s in sent if "Есть варианты" in s), "")
    return reply, remark


@pytest.mark.parametrize(
    ("rows", "question", "text", "asked"),
    [
        (DIFFERENT, "худший год PQR", "PQR хуже всего в 2020: 1,2.", WITHOUT),
        (THREE, "худший год PQR", "PQR хуже всего в 2020: 1,2.", WITHOUT),
        (SAME, "худший год PQR", "PQR хуже всего в 2020: 1,2.", ""),
        (DIFFERENT[:1], "худший год PQR", "PQR хуже всего в 2020: 1,2.", ""),
        (DIFFERENT, "худший год PQR",
         "PQR хуже всего в 2020: 1,2. PQR без кредитов ниже 1 в 2021: 0,9.", ""),
        (DIFFERENT, "а PQR без кредитов?", "PQR без кредитов хуже всего в 2021: 0,9.", BASE),
        (DIFFERENT, "худший год PQR", "PQR без кредитов хуже всего в 2021: 0,9.", BASE),
    ],
)  # fmt: skip
def test_another_variant_with_another_conclusion_is_named(rows, question, text, asked):
    reply, remark = answered(text, question, indicator(*rows))
    assert (f"«{asked}»" in remark) if asked else not remark, remark
    assert reply.text.startswith("PQR")  # замечание ничего не вырезает


def test_the_same_label_on_another_sheet_is_not_a_variant():
    parser = indicator(DIFFERENT[0], other_sheet=(WITHOUT, ["1.6", "1.9", "0.9"]))
    assert not answered("PQR хуже всего в 2020: 1,2.", "худший год PQR", parser)[1]


@pytest.mark.parametrize(
    "rows",
    [[(BASE, ["1.5", "1.2", "1.8"]), (WITHOUT, [None, None, None])],
     # без строки без уточнения основного нет: это части, а не варианты
     [("Долг (банк)", ["5", "7", "9"]), ("Долг (фонд)", ["9", "7", "5"])]],
)  # fmt: skip
def test_no_main_or_an_empty_variant_asks_nothing(rows):
    text = "PQR хуже всего в 2020: 1,2." if rows[0][0] == BASE else "Долг (банк) растёт."
    assert not answered(text, "что там", indicator(*rows))[1]


def test_zero_years_without_the_measure_do_not_hide_the_difference():
    # Годы без долга дают ноль у обоих вариантов: это не «худший год».
    parser = indicator((BASE, ["0", "1.2", "1.8"]), (WITHOUT, ["0", "1.9", "1.1"]))
    assert f"«{WITHOUT}»" in answered("PQR хуже всего в 2020: 1,2.", "худший год PQR", parser)[1]


@pytest.mark.parametrize(
    ("label", "same"),
    [("PQR (без кредитов)", True), ("PQR включая запас", True), ("PQRX", False),
     ("Выручка от продаж", False)],
)  # fmt: skip
def test_a_family_is_one_head_and_a_qualifier(label, same):
    head = variants.parts("Выручка" if label.startswith("Выручка") else "PQR")[0]
    assert (variants.parts(label)[0] == head) is same


def test_the_remark_is_logged_without_the_answer(caplog):
    with caplog.at_level(logging.INFO):
        answered("PQR хуже всего в 2020: 1,2.", "худший год PQR", indicator(*DIFFERENT))
    assert "analyst variants" in caplog.text and "хуже всего" not in caplog.text


# --- замечания взгляда ------------------------------------------------------------------------

ANSWER = "Долг гасится полностью. Денег в 2021 не хватает."


def reviewed(found, text="PQR в 2021 - 1,8. " + ANSWER, rows=DIFFERENT[:1]):
    answer = calls(say(text, (1, ["t1"])))
    look = content(json.dumps(found, ensure_ascii=False))
    model = Model(calls(plan(("что там", "value")), READ), answer, look, answer, OK)
    reply = run(model, "что там", parser=indicator(*rows))
    return reply, len(model.seen) > 3


@pytest.mark.parametrize(
    ("found", "redo"),
    [
        ("первая фраза и вывод расходятся", False),
        ({"first": "Долг гасится полностью.", "second": "Денег в 2021 не хватает."}, True),
        ({"first": "Долг гасится полностью.", "second": "Денег хватает всегда."}, False),
        ({"first": "Долг гасится полностью.", "second": "Долг гасится полностью."}, False),
        ({"first": "Долг гасится полностью."}, False),
    ],
)  # fmt: skip
def test_a_contradiction_needs_two_quotes_from_the_answer(found, redo):
    assert reviewed({"contradiction": found})[1] is redo


@pytest.mark.parametrize(
    ("claim", "redo"),
    [("Итоги сходятся с кварталами.", True), ("Коэффициент совпадает с расчётом.", True),
     ("PQR - это деньги, делённые на платежи.", False)],
)  # fmt: skip
def test_only_a_claim_of_verification_is_unbacked(claim, redo):
    assert reviewed({"unbacked": [{"claim": claim}]}, f"PQR в 2021 - 1,8. {claim}")[1] is redo


@pytest.mark.parametrize(
    ("claim", "redo"),
    [("Ошибка в процентах искажает прибыль.", True),
     ("Разрыв объясняется переносом денег, прибыль ни при чём.", False)],
)  # fmt: skip
def test_an_influence_claim_names_both_rows(claim, redo):
    rows = [("Проценты", ["1", "2", "3"]), ("Прибыль", ["4", "5", "6"])]
    link = {"claim": claim, "from": "Проценты", "to": "Прибыль"}
    assert reviewed({"unbacked": [link]}, f"Проценты в 2021 - 3. {claim}", rows)[1] is redo


@pytest.mark.parametrize(
    ("phrase", "redo"),
    [("Строки процентов по кредиту в книге нет.", True),
     ("Данных о загрузке номеров нет.", True),
     ("Сопоставимых продаж по точкам в книге нет.", False),
     ("Ставка дисконта и срок жизни здания не заданы.", False),
     ("Пометок прогноза и факта в книге нет.", False)],
)  # fmt: skip
def test_an_absence_remark_needs_a_row_about_most_of_the_phrase(phrase, redo):
    rows = [("Начислено процентов", ["1", "2", "3"]), ("Occupancy / загрузка", ["4", "5", "6"]),
            ("Выручка от продаж", ["7", "8", "9"]), ("Ставка налога", ["1", "1", "1"]),
            ("Выручка прогноз", ["7", "8", "9"])]  # fmt: skip
    found = {"unsupported_absence": phrase}
    assert reviewed(found, f"Проценты в 2021 - 3. {phrase}", rows)[1] is redo


@pytest.mark.parametrize(
    ("sentence", "redo"),
    [("PQR в 2020 - 1,8.", True), ("Запас равен 1,8.", False), ("PQR в 2021 - 1,8.", False)],
)  # fmt: skip
def test_a_judged_number_redoes_only_when_its_place_disagrees(sentence, redo, monkeypatch):
    from finance_context_agent.analyst import loop

    place = [{"row": "PQR", "period": "2021", "value": "1.8"}]
    doubts = [{"number": "1,8", "found": place}]
    monkeypatch.setattr(loop._Turn, "doubts", lambda self, text: doubts)
    assert reviewed({"wrong_numbers": ["1,8"]}, sentence)[1] is redo


@pytest.mark.parametrize(
    "other",
    [("PQR (порог)", ["1.2", "1.2", "1.2"]), ("PQR covenant", ["1.3", "1.3", "1.3"]),
     ("PQR (с грантом)", ["0", "0", "0"])],
)  # fmt: skip
def test_a_constant_row_is_not_a_variant(other):
    assert not answered("PQR хуже всего в 2020: 1,2.", "худший год PQR",
                        indicator(DIFFERENT[0], other))[1]  # fmt: skip


@pytest.mark.parametrize(("term", "variant"), [(True, False), (False, True)])
def test_a_term_of_the_main_row_is_not_its_variant(term, variant):
    rows = [row(SHEET, 2, "PQR", ["150", "120", "180"]),
            row(SHEET, 3, "PQR поправки", ["-10", "20", "30"])]  # fmt: skip
    links = [(f"{SHEET}!{c}2", f"{c}3+1", [f"{SHEET}!{c}3"]) for c in "CDE"] if term else []
    parser = BookParser([year_axis(SHEET, YEARS)], rows, links)
    assert bool(answered("PQR в 2020 - 120.", "что с PQR", parser)[1]) is variant
