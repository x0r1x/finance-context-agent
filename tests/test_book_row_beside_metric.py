"""Показатель есть и в сервисе анализа, и готовой строкой книги: книжное число не теряется."""

from __future__ import annotations

import pytest

from tests.fakes import FakeParser, catalog_row, observation
from tests.test_bound_row_commands_api import _chat, _ranker, _series
from tests.test_metric_turn import JOB, _analysis, _citation, _fas, _graph, _ratio, _turn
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


def _years(**ratios: float):
    """Показатель сервиса по годам; у каждого года свои ячейки, значения подтверждены."""
    found, cited = [], []
    for (year, value), column in zip(ratios.items(), "UVW", strict=False):
        cell = f"Outputs!{column}14"
        found.append(_ratio(year.strip("y"), value, cell_ids=[cell]))
        cited.append(_citation(cell, "1", year.strip("y")))
    return _fas(_analysis(found, citations=cited))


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


async def test_both_conclusions_come_before_any_table() -> None:
    """Сначала вывод по книге и по сервису, потом таблицы: итог не ищут между ними."""
    fas = _years(y2015=1.88, y2016=0.9, y2017=1.5)
    values = await _answer(
        _book(("cover", "Покрытие (DSCR)")), "В какие годы DSCR меньше 1?", fas=fas,
    )
    draft = values["draft"]
    lead = draft[:draft.index("|")]
    assert lead.startswith("**По строке книги «Покрытие (DSCR)»** (лист Model).")
    assert "2015 — 0.70; 2016 — 0.40" in lead and "Не ниже 1: 2017 — 1.30." in lead
    assert "2016 — 0.90" in lead and "Не ниже 1: 2015 — 1.88; 2017 — 1.50." in lead
    assert draft.count("2016 — 0.40") == draft.count("2016 — 0.90") == 1
    assert values["satisfactory"] is True, values["gaps"]


@pytest.mark.parametrize(("question", "verdict", "lead"), [
    ("Хватает ли денег на платежи? Где DSCR меньше 1?", "enough", "**Не хватает:** 2016 — 0.90"),
    ("Хватает ли денег на платежи? Где DSCR больше 1?", "enough", "**Хватает:** 2015 — 1.88"),
    ("Где DSCR меньше 1?", "other", "dscr ниже 1: 2016 — 0.90"),
    # Порог не 1: «хватает» не скажем, даже если о нём спросили.
    ("Хватает ли денег на платежи? Где DSCR меньше 2?", "enough", "dscr ниже 2: 2015 — 1.88"),
])
async def test_enough_is_said_only_when_it_is_asked_and_the_limit_is_one(
    question, verdict, lead,
) -> None:
    ranker = _metric_ranker()
    ranker.enough = verdict
    fas = _years(y2015=1.88, y2016=0.9)
    values = (await _turn(
        _graph(fas, ranker, parser=_book(("x", "Выручка"))), question
    )).values
    assert values["draft"].startswith(lead), values["draft"][:200]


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



@pytest.mark.parametrize(("kind", "values", "lead"), [
    ("cover", {"y2015": 1.88, "y2016": 0.9}, "**Не хватает:** 2016 — 0.90"),
    ("cover", {"y2015": 1.88, "y2016": 1}, "**Хватает во всех периодах.**"),
    # Ноль не называем нехваткой: платежей в этом году могло ещё не быть.
    ("cover", {"y2015": 0, "y2016": 1.2}, "**Хватает там, где есть значения.**"),
    ("cover", {"y2015": 0, "y2016": 0.5}, "**Не хватает:** 2016 — 0.50"),
    ("sign", {"y2015": 5, "y2016": -2}, "**В минусе:** 2016 — -2.00"),
    ("norm", {"y2015": 5, "y2016": 2}, "Много это или мало, по самой книге не решить"),
])
async def test_a_limit_nobody_named_comes_from_the_meaning_and_is_disclosed(
    kind, values, lead,
) -> None:
    ranker = _metric_ranker()
    ranker.own_limit = kind
    state = (await _turn(
        _graph(_years(**values), ranker, parser=_book(("x", "Выручка"))), "Как дела с DSCR?",
    )).values
    draft = state["draft"]
    assert draft.startswith(lead), draft[:300]
    assert draft.index("апишите" if kind != "norm" else "Назовите свой") < draft.index("|")
    assert ("Ноль, вывода нет:** 2015" in draft) is (values["y2015"] == 0)
    assert state["satisfactory"] is True, state["gaps"]


async def test_a_new_limit_alone_repeats_the_question_with_it() -> None:
    ranker = _metric_ranker()
    ranker.own_limit = "cover"
    graph = _graph(_years(y2015=1.88, y2016=0.9), ranker, parser=_book(("x", "Выручка")))
    first = (await _turn(graph, "Хватает ли денег на платежи, какой DSCR?")).values
    assert first["last_limit"]["threshold"] == "1"
    # Второй ход спрашивает то же самое: тема, вид вопроса, показатель.
    same = _metric_ranker()
    ranker._queue, same._queue = same._queue, []
    again = (await _turn(graph, "порог 2")).values
    assert "**Не хватает:** 2015 — 1.88; 2016 — 0.90 (dscr ниже 2" in again["draft"], again["draft"]


@pytest.mark.parametrize(("kind", "values", "asked", "lead"), [
    # Число при «хватает ли» без слов «ниже» и «выше» - порог человека, а не умолчание.
    ("cover", {"y2015": 1.1, "y2016": 2}, "Как дела с DSCR, нужен запас 1,2?",
     "**Не хватает:** 2015 — 1.10"),
    ("norm", {"y2015": 5, "y2016": 2}, "Как дела с DSCR, норма 3?", "dscr выше 3: 2015 — 5.00"),
    # Ноль прибыли - граница, а не «ещё нет платежей».
    ("sign", {"y2015": 0, "y2016": -2}, "Как дела с DSCR?", "**В минусе:** 2016 — -2.00"),
])
async def test_a_number_in_the_question_is_the_limit(kind, values, asked, lead) -> None:
    ranker = _metric_ranker()
    ranker.own_limit = kind
    draft = (await _turn(
        _graph(_years(**values), ranker, parser=_book(("x", "Выручка"))), asked,
    )).values["draft"]
    assert draft.startswith(lead), draft[:300]
    assert ("не назвали" in draft) is (kind == "sign")
    assert "Ноль, вывода нет" not in draft


async def test_only_zeros_give_no_conclusion_and_the_new_limit_keeps_words_and_years() -> None:
    ranker = _metric_ranker()
    ranker.own_limit = "cover"
    graph = _graph(_years(y2015=0, y2016=0), ranker, parser=_book(("x", "Выручка")))
    state = (await _turn(graph, "Хватает ли денег, какой DSCR?")).values
    assert "во всех периодах ноль" in state["draft"] and "condition_empty" in state["gaps"]
    assert "Хватает" not in state["draft"]

    ranker = _metric_ranker()
    ranker.own_limit = "cover"
    graph = _graph(_years(y2015=0, y2016=1.5), ranker, parser=_book(("x", "Выручка")))
    await _turn(graph, "Хватает ли денег с 2015 по 2016, какой DSCR?")
    same = _metric_ranker()
    ranker._queue, same._queue = same._queue, []
    again = (await _turn(graph, "порог 2")).values
    assert "с 2015 по 2016" in again["last_limit"]["question"]
    assert again["draft"].startswith("**Не хватает:** 2016 — 1.50"), again["draft"][:300]
    assert "Ноль, вывода нет:** 2015" in again["draft"]
