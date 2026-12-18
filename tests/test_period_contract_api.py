"""Парные проверки направления, области и типа числового интервала."""

import pytest

from tests import test_metric_turn as metric
from tests.fakes import FakeRanker
from tests.review_api import completion
from tests.test_calendar_period import VALUES, _book


@pytest.mark.parametrize("router", [False, True])
@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize(("expression", "delta"), [
    ("в 2025 году к 2024 году", "+1.50"),
    ("в 2024 г. к 2025 г.", "-1.50"),
    ("2025 к 2024", "+1.50"),
    ("с 2024 по 2025", "+1.50"),
    ("с 2024 года к 2025 году", "+1.50"),
    ("от 2025 к 2024", "-1.50"),
    ("к 2025 году с 2024 года", "+1.50"),
    ("с 2025 на 2024", "-1.50"),
    ("в 2024 относительно 2025", "-1.50"),
    ("в 2024 году по сравнению с 2025 годом", "-1.50"),
    ("в 2024 году в сравнении со 2025", "-1.50"),
    ("2024 в сопоставлении с 2025", "-1.50"),
    ("по поводу 2025 и 2024", "+1.50"),
    ("в 2024 году по отношению к 2025 году", "-1.50"),
    ("между 2025 и 2024", "+1.50"),
    ("2025 против 2024", "+1.50"),
    ("2024 против 2025", "-1.50"),
    ("в 2024 к 2025, и покажи значение за 2025", "-1.50"),
])
async def test_delta_year_qualifier_obeys_requested_direction(router, reverse, expression, delta):
    ratios = []
    citations = []
    for year, column, margin in [("2024", "O", 5151), ("2025", "P", 5301)]:
        cells = [f"Outputs!{column}{r}" for r in (73, 70)]
        ratios.append(metric._ratio(year, margin / 10000, metric="gross_margin", cell_ids=cells))
        citations.extend([
            metric._citation(cells[0], str(margin), year),
            metric._citation(cells[1], "10000", year),
        ])
    if reverse:
        ratios.reverse()
    fas = metric._fas().add_metric("gross_margin", unit="ratio")
    fas.analyses["gross_margin"] = metric._analysis(ratios, citations=citations)
    ranker = FakeRanker().push("books", metric.BOOKS)
    if router:
        ranker.push_route("metric", metric="gross_margin")
    else:
        ranker.push_metric("gross_margin", {"gross_margin": .95, "dscr": .02, "icr": .01})
    question = f"На сколько процентных пунктов изменился gross_margin {expression}?"
    reply, text = await completion(metric._book(), ranker, router, question, fas)
    assert reply["satisfactory"] and not reply["gaps"], text
    assert f"{delta} п.п." in text
    first, second = ("2024", "2025") if delta.startswith("+") else ("2025", "2024")
    assert (f"с {first} по {second}" in text or f"от {first} к {second}" in text)
    assert {c["cell"] for c in reply["citations"]} == {"O73", "O70", "P73", "P70"}


def _row(grain, keys):
    parser = _book("Итоги!r4", keys)
    parser.axes = [{"id": "Итоги!r4", "grain": grain, "periods": [{"period_key": p} for p in keys]}]
    for col, value in zip("BCDEFG", parser.observations["job-1", "np"], strict=False):
        value["source"].update(sheet="Итоги", cell=f"{col}20")
    return parser


def _ranker(router):
    ranker = FakeRanker().push("books", metric.BOOKS)
    if router:
        ranker.push_route("row")
    return ranker


@pytest.mark.parametrize("router", [False, True])
@pytest.mark.parametrize("link", [": только", " (только", " – только", ", но только"])
async def test_quarter_focus_has_no_extra_summands(router, link):
    parser = _row("quarter", [f"2025Q{q}" for q in range(1, 5)])
    ranker = _ranker(router).push_answers({"verify": ("yes", {"yes": .96, "no": .03})})
    suffix = ")" if "(" in link else ""
    question = f"Покажи сумму чистой прибыли за 2025 год{link} за 2025Q1 и 2025Q2{suffix}?"
    reply, text = await completion(parser, ranker.push("values", VALUES), router, question)
    assert reply["satisfactory"] and not reply["gaps"], text
    assert "201" in text and "406" not in text
    assert {c["cell"] for c in reply["citations"]} == {"B20", "C20"}
    assert {k for c in parser.observation_calls for k in c["period_ids"]} == {"2025Q1", "2025Q2"}


@pytest.mark.parametrize("router", [False, True])
@pytest.mark.parametrize("context", ["в строках с 20 по 21", "в столбцах с 21 по 22",
                                     "в 20-й строке", "в разделах с 20 по 21", "на страницах 20–21",
                                     "в ячейках 20-21", "по группам с 20 по 21"])
async def test_coordinate_range_is_not_a_calendar_interval(router, context):
    parser = _row("year", [str(y) for y in range(2020, 2026)])
    reply, text = await completion(
        parser, _ranker(router).push("values", VALUES), router,
        f"Чистая прибыль {context} за 2025 год?",
    )
    assert reply["satisfactory"] and not reply["gaps"], text
    assert [c["cell"] for c in reply["citations"]] == ["G20"]
    assert {k for c in parser.observation_calls for k in c["period_ids"]} == {"2025"}
    assert "105" in text


@pytest.mark.parametrize(("context", "expected"), [
    ("в строках с 20 по 21 за 2025", "в строках с 20 по 21 за 2025"),
    ("в столбцах с 21 по 23", "в столбцах с 21 по 23"),
    ("с 21 по 23 строки", "с 21 по 23 строки"),
    ("по листам с 20 по 22", "по листам с 20 по 22"),
    ("Поток с 20 по 21", "Поток с 2020 по 2021"),
    ("Сумма по строкам за 2020–21", "Сумма по строкам за 2020–2021"),
    ("По строкам с 20 по 21 год", "По строкам с 2020 по 2021 год"),
    ("в ячейках 20–21 за 2025", "в ячейках 20–21 за 2025"),
    ("в разделе 20–21.xlsx с 20 по 21 за 2025", "в разделе 20–21.xlsx с 20 по 21 за 2025"),
    ("с 20 по 21 г. и за 2025", "с 2020 по 2021 г. и за 2025"),
    ("с 20 по 21 по книге архив-2024.xlsx", "с 2020 по 2021 по книге архив-2024.xlsx"),
])
def test_numeric_interval_owner(context, expected):
    from finance_context_agent.periods import bind_short_years

    assert bind_short_years(context, [{"periods": [{"period_key": "2025"}]}]) == expected


@pytest.mark.parametrize(("pair", "role"), [
    ("2025-м году к 2024-му", "compared"),
    ("2025 г. к 2024 г.", "compared"),
    ("2025 году и 2024 году", "listed"),
    ("2025 году к плану 2024 года", "unclear"),
    ("с 2025 к 2024 году", "base"),
    ("от 2025 года к 2024 году", "base"),
    ("с 2025 на 2024", "base"),
    ("к 2024 с 2025 года", "compared"),
    ("2025 относительно 2024", "compared"),
    ("2024 против 2025", "compared"),
])
def test_pair_direction_requires_a_formal_calendar_bridge(pair, role):
    from finance_context_agent.periods import period_pair_role, period_spans

    assert period_pair_role(pair, period_spans(pair)) == role


@pytest.mark.parametrize("router", [False, True])
@pytest.mark.parametrize(("expression", "direction", "delta"), [
    ("с 2025 года к 2024 году", "с 2025 по 2024", "-1.00"),
    ("2025 относительно 2024", "с 2024 по 2025", "+1.00"),
    ("между 2025 и 2024", "с 2024 по 2025", "+1.00"),
])
async def test_row_delta_has_the_same_calendar_direction(router, expression, direction, delta):
    parser = _row("year", ["2024", "2025"])
    parser.observations["job-1", "np"].reverse()
    ranker = _ranker(router).push("values", VALUES)
    question = f"На сколько изменилась чистая прибыль {expression}?"
    reply, text = await completion(parser, ranker, router, question)
    assert reply["satisfactory"] and not reply["gaps"], text
    assert f"{direction} изменение {delta}" in text
    assert {c["cell"] for c in reply["citations"]} == {"B20", "C20"}


@pytest.mark.parametrize(("keys", "ordered"), [
    (["2025Q1", "2024Q3"], ["2024Q3", "2025Q1"]),
    (["2025-11", "2025-02"], ["2025-02", "2025-11"]),
    (["2025Q1", "2025H1"], []),
    (["2025-Q1", "2025Q1"], []),
    (["M20", "M3"], []),
])
def test_calendar_fallback_requires_real_order(keys, ordered):
    from finance_context_agent.periods import period_pair_order

    assert period_pair_order("listed", keys) == ordered
