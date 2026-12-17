"""Показатель есть и в сервисе анализа, и готовой строкой книги: книжное число не теряется."""

from __future__ import annotations

import pytest

from tests.fakes import FakeParser, catalog_row, observation
from tests.test_bound_row_commands_api import _chat, _ranker, _series
from tests.test_metric_turn import JOB, _analysis, _fas, _graph, _ratio, _turn
from tests.test_metric_turn import _ranker as _metric_ranker


def _book(*rows: tuple[str, str]) -> FakeParser:
    """Строки ``(ключ, подпись)`` с годами 2014–2017; 2014 пустой, как начало общей шкалы листа."""
    parser = FakeParser()
    years = ("2014", "2015", "2016", "2017")
    parser.axes = [{"id": "Model!r1", "sheet": "Model", "grain": "year",
                    "periods": [{"period_key": year} for year in years]}]
    parser.rows[JOB] = [
        {**catalog_row(key, label, concept=None), "axis_ids": ["Model!r1"]} for key, label in rows
    ]
    for number, (key, label) in enumerate(rows, 3):
        parser.observations[(JOB, key)] = [
            observation(key, "2014", "", f"B{number}", status="empty", label=label),
            *(observation(key, year, value, f"{column}{number}", label=label)
              for year, value, column in zip(years[1:], ("0.7", "0.4", "1.3"), "CDE", strict=True)),
        ]
    return parser


async def _answer(parser: FakeParser, question: str, fas=None):
    fas = fas or _fas(_analysis([_ratio("2015", 1.88)]))
    return (await _turn(_graph(fas, _metric_ranker(), parser=parser), question)).values


async def test_the_book_value_stands_next_to_the_service_value() -> None:
    values = await _answer(_book(("cover", "Покрытие (DSCR)")), "Какой DSCR в 2015?")
    draft = values["draft"]
    assert "1.88" in draft and "0.7" in draft
    assert "В книге есть своя строка «Покрытие (DSCR)» (лист Model)" in draft
    assert values["satisfactory"] is True, values["gaps"]
    assert {"C3", "U14"} <= {item["cell"] for item in values["citations"]}


@pytest.mark.parametrize("rows", [
    [("traffic", "Traffic Evolution")],
    # Две строки с тем же названием: какую сравнивать, человек не сказал.
    [("one", "Покрытие (DSCR)"), ("two", "Покрытие (DSCR)")],
    # Строка уже показана входом расчёта.
    [("row-U14", "Покрытие (DSCR)")],
])
async def test_the_service_answer_stays_alone_without_one_own_row(rows) -> None:
    draft = (await _answer(_book(*rows), "Какой DSCR в 2015?"))["draft"]
    assert "1.88" in draft
    assert "В книге есть своя строка" not in draft


async def test_the_only_named_row_answers_when_the_service_cannot() -> None:
    """Сервис не посчитал, строка названа прямо: её условие и минимум считаются по книге."""
    analysis = _analysis([{"metric": "dscr", "period_id": None, "status": "input_absent"}])
    values = await _answer(
        _book(("cover", "Покрытие (DSCR)"), ("other", "Выручка")),
        "В какие годы DSCR ниже 1 и какой минимум?", fas=_fas(analysis),
    )
    draft = values["draft"]
    assert "2015" in draft and "2016" in draft and "минимум — 0.4" in draft, draft
    assert values["satisfactory"] is True, values["gaps"]


async def test_a_metric_guessed_by_the_model_does_not_pick_the_row() -> None:
    """Модель решила, что спрошен DSCR; человек назвал другую строку, её и читаем."""
    analysis = _analysis([{"metric": "dscr", "period_id": None, "status": "input_absent"}])
    draft = (await _answer(
        _book(("cover", "Покрытие (DSCR)"), ("rent", "Рентабельность склада")),
        "Какая рентабельность склада в 2015?", fas=_fas(analysis),
    ))["draft"]
    assert "Рентабельность склада" in draft and "DSCR" not in draft, draft


@pytest.mark.parametrize(("empty", "found"), [
    (("2031",), True), (("2034",), True), (("2031", "2034"), True), (("2032",), False),
])
async def test_empty_edges_of_the_axis_are_not_gaps_of_the_row(empty, found) -> None:
    parser = _series(["2031", "2032", "2033", "2034"])
    for item in parser.observations[("job-1", "np")]:
        if item["period_id"] in empty:
            item.update(value=None, normalized_value=None, value_status="empty")
    body, answer = await _chat(
        parser, _ranker(False, "values"), False, "Чистая прибыль: какой минимум?",
    )
    assert body["satisfactory"] is found, (answer, body["gaps"])
    assert ("минимум —" in answer) is found

