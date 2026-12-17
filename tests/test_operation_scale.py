"""Изменение строки считается в одной шкале на все периоды."""

import pytest

from finance_context_agent.clients.parser import ParserError
from finance_context_agent.operations import range_ends
from tests import test_metric_turn as metric
from tests.fakes import observation
from tests.test_compare_periods import _graph as _compare_graph
from tests.test_compare_periods import _then_compare
from tests.test_operations import _ask, _book, _row

LABEL = "Маржа по сегменту B"


def _mixed(first, second):
    """Ячейка без единицы рядом с ячейкой «тыс.»: парсер умножил на тысячу только вторую."""
    return _book([_row("m", LABEL)], {"m": [
        observation("m", "2022", "100", "B5", scale_factor=first,
                    scale="thousand" if first else "unit",
                    normalized="100000" if first else "100"),
        observation("m", "2023", "125", "C5", scale_factor=second,
                    scale="thousand" if second else "unit",
                    normalized="125000" if second else "125"),
    ]})


@pytest.mark.parametrize(("first", "second", "noted"), [
    (None, 1000, "2022"), (1000, None, "2023"), (1000, 1000, None), (None, None, None),
])
async def test_growth_uses_one_scale_and_names_the_assumed_unit(first, second, noted):
    snap, _ = await _ask(
        _mixed(first, second), f"На сколько процентов выросла {LABEL} с 2022 по 2023?",
    )
    text = snap.values["draft"]
    assert "+25.00%" in text, text
    assert (f"за {noted} единица в книге не указана" in text) if noted else (
        "единица в книге не указана" not in text
    )
    assert not snap.values["gaps"]


def _cells(*cells):
    """Ячейки ряда: значение, множитель шкалы (нет - единицы в книге не нашли), валюта."""
    items = []
    for at, (value, factor, currency) in enumerate(cells):
        item = observation(
            "m", str(2022 + at), value, f"{'BCD'[at]}5", scale_factor=factor,
            scale={None: "", 1: "unit", 1000: "k", 1000000: "m"}[factor],
            normalized=str(int(value) * (factor or 1)),
        )
        item["unit"]["currency"] = currency
        items.append(item)
    return _book([_row("m", LABEL)], {"m": items})


@pytest.mark.parametrize("question", [
    "На сколько процентов выросла {} с 2022 по 2023?", "Во сколько раз выросла {} с 2022 по 2023?",
    "Какая максимальная {} за 2022-2023?",
])
@pytest.mark.parametrize(("first", "second", "why"), [
    (("100000", None, None), ("125", 1000, "RUB"), "единица в книге не указана"),
    (("125", 1000, "RUB"), ("100000", None, None), "единица в книге не указана"),
    (("125", None, None), ("100000", 1, "RUB"), "единица в книге не указана"),
    (("100", 1000, "RUB"), ("150", 1000, "USD"), "в разных валютах (RUB, USD)"),
])
async def test_periods_in_unproven_units_are_never_compared(question, first, second, why):
    snap, _ = await _ask(_cells(first, second), question.format(LABEL))
    draft = snap.values["draft"]
    assert why in draft, draft
    assert "%" not in draft and " раз." not in draft and "максимум" not in draft.casefold(), draft
    assert f"row_units_unproven:{LABEL}" in snap.values["gaps"]
    assert not snap.values["satisfactory"]


@pytest.mark.parametrize(("first", "second", "shown"), [
    (("100", 1000, "RUB"), ("1", 1000000, "RUB"), "+900.00%"),
    (("100", 1000, None), ("125", 1000, "RUB"), "+25.00%"),
    (("0", None, None), ("125", 1000, "RUB"), "база (2022) равна нулю"),
])
async def test_proven_units_are_still_compared(first, second, shown):
    snap, _ = await _ask(
        _cells(first, second), f"На сколько процентов выросла {LABEL} с 2022 по 2023?",
    )
    assert shown in snap.values["draft"], snap.values["draft"]
    assert not any(gap.startswith("row_units") for gap in snap.values["gaps"])


METRIC_QUESTIONS = [
    "На сколько процентов вырос dscr с 2022 по 2023?", "Максимальный dscr за 2022 и 2023?",
    "Сравни dscr за 2022 и 2023",
]


async def _metric(question, first, second, *, failed=False, seen=2):
    """Показатель сервиса из одной строки: число сервиса - приведённое значение её ячейки."""
    cells = _cells(first, second)
    items = cells.observations["job-1", "m"]
    parser = metric._book()
    parser.observations["job-1", "m"] = items[:seen]
    if failed:
        parser.observation_errors["job-1", "m"] = ParserError(500, "read_failed")
    fas = metric._fas(metric._analysis(
        [metric._ratio(item["period_id"], float(item["normalized_value"]),
                       cell_ids=[f"Outputs!{item['source']['cell']}"]) for item in items],
        citations=[metric._citation(f"Outputs!{item['source']['cell']}", item["value"],
                                    item["period_id"])
                   | {"row_key": "m", "normalized_value": item["normalized_value"]}
                   for item in items],
    ))
    graph = (
        _compare_graph(_then_compare(), fas, parser=parser) if question.startswith("Сравни")
        else metric._graph(fas, metric._ranker(), parser=parser)
    )
    snap = await metric._turn(graph, question)
    return snap.values


@pytest.mark.parametrize("question", METRIC_QUESTIONS)
@pytest.mark.parametrize(("first", "second", "why"), [
    (("16664156", None, None), ("20269154", 1000, "RUB"), "единица в книге не указана"),
    (("100000", None, None), ("125", 1000, "RUB"), "единица в книге не указана"),
    (("100", 1000, "RUB"), ("150", 1000, "USD"), "в разных валютах"),
])
async def test_a_metric_over_unproven_units_is_shown_but_not_compared(question, first, second, why):
    values = await _metric(question, first, second)
    draft = values["draft"]
    assert why in draft and "Периоды между собой не сравниваю" in draft, draft
    assert "%" not in draft and "максимум" not in draft.casefold(), draft
    assert "metric_units_unproven:dscr" in values["gaps"] and not values["satisfactory"]


async def test_a_metric_whose_cells_were_not_read_is_not_compared():
    cells = ("100", 1000, "RUB"), ("150", 1000, "RUB")
    values = await _metric(METRIC_QUESTIONS[0], *cells, failed=True)
    assert "единицы ячеек прочитать не удалось" in values["draft"] and "%" not in values["draft"]


async def test_a_metric_in_one_unit_is_compared():
    values = await _metric(METRIC_QUESTIONS[0], ("100", 1000, "RUB"), ("150", 1000, "RUB"))
    assert "+50.00%" in values["draft"] and not values["gaps"], values["draft"]


async def test_a_share_is_not_computed_from_a_row_in_unproven_units():
    book = _cells(("100000", None, None), ("125", 1000, "RUB"))
    book.rows["job-1"].append(_row("t", "Итого по компании"))
    book.observations["job-1", "t"] = [
        observation("t", str(year), "500", f"{cell}9", scale_factor=1000, scale="k",
                    normalized="500000") for year, cell in ((2022, "B"), (2023, "C"))
    ]
    snap, _ = await _ask(book, f"Какая доля {LABEL} от Итого по компании за 2022 и 2023?")
    assert "%" not in snap.values["draft"], snap.values["draft"]
    assert f"row_units_unproven:{LABEL}" in snap.values["gaps"]


@pytest.mark.parametrize("question", [
    "Во сколько раз {} меньше Итого по компании за 2022 и 2023?",
    "На сколько Итого по компании больше {} за 2022 и 2023?",
])
async def test_an_operation_of_two_rows_is_not_done_on_the_one_left(question):
    # Строка выпала по единицам: операция двух строк не считается по оставшейся одной.
    book = _cells(("100000", None, None), ("125", 1000, "RUB"))
    book.rows["job-1"].append(_row("t", "Итого по компании"))
    book.observations["job-1", "t"] = [
        observation("t", str(year), value, f"{cell}9", scale_factor=1000, scale="k",
                    normalized=f"{value}000") for year, cell, value in ((2022, "B", "500"),
                                                                          (2023, "C", "600"))
    ]
    snap, _ = await _ask(book, question.format(LABEL))
    draft = snap.values["draft"]
    assert " раз" not in draft and "+100" not in draft and "%" not in draft, draft
    assert "Действие над строками не посчитано" in draft, draft
    assert f"row_units_unproven:{LABEL}" in snap.values["gaps"]
    assert not snap.values["satisfactory"]


@pytest.mark.parametrize(("first", "why"), [
    (("16664156", None, None), "шкала его ячеек разная по периодам"),
    (("100", 1000, "RUB"), "единицы части его ячеек в книге не прочитаны"),
])
async def test_a_metric_with_unread_cells_is_not_compared(first, why):
    # Ячейка периода не прочитана: единицу не доказать ни шкалой цитаты, ни валютой - отказ.
    values = await _metric(METRIC_QUESTIONS[0], first, ("150", 1000, "RUB"), seen=1)
    assert why in values["draft"] and "%" not in values["draft"], values["draft"]
    assert "metric_units_unproven:dscr" in values["gaps"] and not values["satisfactory"]


@pytest.mark.parametrize("words", ["по каждой строке", "по каждому показателю"])
async def test_each_row_is_not_each_year(words):
    # «Каждая строка» - не «каждый год»: два названных года остаются концами изменения.
    snap, _ = await _ask(
        _cells(("100", 1000, "RUB"), ("125", 1000, "RUB")),
        f"На сколько процентов выросла {LABEL} в 2022 и 2023 {words}?",
    )
    assert "+25.00%" in snap.values["draft"], snap.values["draft"]
    assert not any(gap.startswith("operation_periods") for gap in snap.values["gaps"])


@pytest.mark.parametrize("words", ["по каждому кварталу", "за каждый из периодов", "каждый год"])
def test_each_period_step_is_still_a_step(words):
    series = [("2022", "100"), ("2023", "125")]
    assert range_ends(f"Как выросла маржа в 2022 и 2023 {words}?", ["change_percent"], series) == []
