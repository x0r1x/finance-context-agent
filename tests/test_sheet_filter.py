"""Лист, сценарий и «факт/план» отбирают строки до поиска и до меню мест (синтетические книги)."""

from __future__ import annotations

import pytest

from finance_context_agent.sheets import only_sheets, sheet_filter
from tests.fakes import FakeParser, ScriptedModel, catalog_row, observation
from tests.test_graph import _graph, _ranker, _turn

VALUES = {"values": 0.95, "structure": 0.03, "reading": 0.02}
CATALOG = [
    catalog_row("a", "Выручка", sheet="План_2024"),
    catalog_row("b", "Выручка", sheet="Факт_2024"),
    catalog_row("c", "Выручка", sheet="Прогноз_B"),
    catalog_row("d", "Резерв", sheet="Баланс"),
]


@pytest.mark.parametrize(
    ("question", "sheets"),
    [
        ("Какая выручка по факту?", {"Факт_2024"}),
        ("Нужен факт, не план", {"Факт_2024"}),
        ("Выручка, но не план", {"Факт_2024", "Прогноз_B", "Баланс"}),
        ("Выручка на листе Прогноз_B", {"Прогноз_B"}),
        ("Выручка в Факт_2024", {"Факт_2024"}),
        ("Какая выручка по бюджету?", set()),  # листа с бюджетом нет: фильтра нет
        ("Какая выручка?", set()),
        ("Резерв на листе Баланс", {"Баланс"}),
    ],
)
def test_the_filter_comes_from_the_sheets_of_the_catalog(question, sheets):
    assert set(sheet_filter(question, CATALOG).sheets) == sheets


def test_a_named_sheet_the_catalog_lacks_is_missing_not_ignored():
    found = sheet_filter("Выручка на листе «Сценарий C»", CATALOG)
    assert found.missing == ("Сценарий C",) and not found.sheets


def test_a_plain_word_equal_to_no_sheet_does_not_filter():
    assert not sheet_filter("Какая выручка по плану продаж и по факту оплаты в 2024", [
        catalog_row("x", "Выручка", sheet="Модель")]).sheets
    assert only_sheets(CATALOG, sheet_filter("Выручка", CATALOG)) is CATALOG


def _book(rows):
    parser = FakeParser()
    parser.axes = [{"id": "A!r1", "grain": "year", "periods": [{"period_key": "2024"}]}]
    parser.rows["job-1"] = [
        catalog_row(key, label, sheet=sheet, axis=["A!r1"], concept=None)
        for key, label, sheet in rows
    ]
    for number, (key, label, _sheet) in enumerate(rows, start=5):
        parser.observations[("job-1", key)] = [
            observation(key, "2024", str(number * 10), f"B{number}", label=label)
        ]
    return parser


async def _ask(parser, question, *, aspect=True):
    ranker = _ranker(("values", VALUES)) if aspect else _ranker()
    return await _turn(_graph(parser, ScriptedModel(), ranker), question)


DUP = [("p", "Чистая прибыль", "План_2024"), ("f", "Чистая прибыль", "Факт_2024")]


async def test_a_duplicate_label_is_resolved_by_the_named_scenario_without_a_places_menu():
    snap = await _ask(_book(DUP), "Какая чистая прибыль за 2024 по факту?")
    assert snap.next == ()
    text = snap.values["draft"]
    assert "Факт_2024" in text and "План_2024" not in text and "| 2024 | 60" in text
    assert not snap.values["gaps"]


async def test_not_plan_keeps_the_other_sheet():
    snap = await _ask(_book(DUP), "Какая чистая прибыль за 2024, нужен факт, не план?")
    assert "План_2024" not in snap.values["draft"] and "Факт_2024" in snap.values["draft"]


async def test_a_failed_meaning_search_on_the_sheet_is_not_an_absence():
    parser = _book([("p", "Чистая прибыль", "План_2024"), ("f", "Выручка", "Факт_2024")])
    snap = await _turn(
        _graph(parser, ScriptedModel().push_text(""), _ranker()),
        "Какая чистая прибыль за 2024 по факту?",
    )
    assert not any(g.startswith("row_sheet_miss") for g in snap.values["gaps"])
    assert "есть на" not in snap.values["draft"]
    assert snap.values["satisfactory"] is False


async def test_a_named_absent_sheet_has_its_own_gap():
    snap = await _ask(
        _book(DUP), "Какая чистая прибыль на листе «Сценарий C»?", aspect=False
    )
    assert snap.values["gaps"] == ["sheet_absent:Сценарий C"]
    assert "Листа «Сценарий C» в книге нет" in snap.values["draft"]


async def test_without_a_scenario_word_both_sheets_stay_and_are_named():
    snap = await _ask(_book(DUP), "Какая чистая прибыль за 2024?")
    text = snap.values["draft"]
    assert "План_2024" in text and "Факт_2024" in text


def test_a_sheet_name_that_is_also_a_row_label_needs_the_word_sheet():
    rows = [catalog_row("r", "Ratios", sheet="Model"), catalog_row("d", "DSCR", sheet="Ratios")]
    assert not sheet_filter("выведи Ratios", rows).sheets
    assert set(sheet_filter("выведи лист Ratios", rows).sheets) == {"Ratios"}


# --- правки по проверке на тихие сбои ---


@pytest.mark.parametrize(
    ("question", "word"),
    [
        ("Какая выручка по плану?", "плану"),
        ("Нужна выручка, не факт", "факт"),
    ],
)
def test_a_scenario_word_without_a_sheet_is_named_not_dropped(question, word):
    rows = [catalog_row("r", "Выручка", sheet="Факт")]
    if "не факт" in question:
        pass
    elif True:
        rows = [catalog_row("r", "Выручка", sheet="Модель")]
    found = sheet_filter(question, rows)
    assert not found.sheets and found.absent == [word]


def test_a_scenario_word_inside_a_row_label_is_the_label_not_a_sheet():
    rows = [catalog_row("r", "План продаж", sheet="Модель"),
            catalog_row("s", "Выручка", sheet="План_2024")]
    assert not sheet_filter("Покажи план продаж", rows).sheets
    assert not sheet_filter("Покажи план продаж", rows).absent
    assert set(sheet_filter("Покажи план продаж по плану", rows).sheets) == {"План_2024"}


async def test_an_absent_scenario_sheet_is_said_in_the_answer_and_the_gap(caplog):
    parser = _book([("f", "Чистая прибыль", "Факт_2024")])
    snap = await _ask(parser, "Какая чистая прибыль за 2024 по плану?")
    assert "Листа плана в книге нет" in snap.values["draft"]
    assert any(g.startswith("scenario_sheet_absent:") for g in snap.values["gaps"])
    assert any(r.levelno >= 30 and "scenario sheet absent" in r.getMessage()
               for r in caplog.records)
    assert "| 2024 |" in snap.values["draft"]


async def test_a_row_name_with_a_scenario_word_does_not_lie_with_row_sheet_miss():
    parser = _book([("p", "План продаж", "Модель")])
    snap = await _ask(parser, "Покажи План продаж за 2024")
    assert not any(g.startswith(("row_sheet_miss", "scenario_sheet_absent"))
                   for g in snap.values["gaps"])


async def test_a_sheet_without_candidates_for_the_search_does_say_the_row_is_not_there():
    # На листе нет строк, которые можно предложить CLM: поиска не было, сбоя нет - отсутствие
    # доказано пустым выбором, и «есть на» называется.
    parser = _book([("p", "Чистая прибыль", "План_2024"), ("f", "12", "Факт_2024")])
    snap = await _turn(
        _graph(parser, ScriptedModel().push_text(""), _ranker()),
        "Какая чистая прибыль за 2024 по факту?",
    )
    assert any(g.startswith("row_sheet_miss") for g in snap.values["gaps"]), snap.values["gaps"]


@pytest.mark.parametrize(
    ("question", "expected_sheet", "expected_value"),
    [
        ("Снова Лазурь бюджет 2022 минимум: оборот фонда за 2024", "Данные", 50),
        ("Лазурь бюджет 2022 минимум: оборот фонда за 2024, по бюджету", "Бюджет", 60),
        ("Лазурь бюджет 2022 минимум: оборот фонда за 2024 на листе «Бюджет»", "Бюджет", 60),
        (
            "Лазурь бюджет 2022 минимум: оборот фонда за 2024 "
            "на листе «Лазурь бюджет 2022 минимум»",
            "Лазурь бюджет 2022 минимум",
            60,
        ),
    ],
)
async def test_resolved_workbook_title_does_not_consume_a_separate_sheet_or_period(
    question, expected_sheet, expected_value,
):
    from finance_context_agent.turn import new_turn_input, run_config

    rows = [("a", "Оборот фонда", "Данные")]
    if expected_sheet != "Данные":
        rows.append(("b", "Оборот фонда", expected_sheet))
    graph = _graph(_book(rows), ScriptedModel(), _ranker(("values", VALUES)))
    config = run_config("title-ownership")
    state = new_turn_input(question, "job-1")
    state["book_name"] = "Лазурь-бюджет 2022_минимум.xlsx"
    await graph.ainvoke(state, config, durability="sync")
    snap = await graph.aget_state(config)
    assert "| 2024 |" in snap.values["draft"]
    assert f"| {expected_value} |" in snap.values["draft"]
    assert expected_sheet in snap.values["draft"]
    assert not any(step.get("name") == "calculate" for step in snap.values["steps"])
    assert snap.values["satisfactory"] is True
