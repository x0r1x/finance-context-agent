"""Числа ответа о метрике: сверка, названные периоды, цитата того же периода, битое тело."""

from __future__ import annotations

import logging
from typing import Any

import pytest

from finance_context_agent import graph as graph_module
from finance_context_agent.turn import new_turn_input
from tests import test_metric_turn as metric
from tests.fakes import FakeFas, FakeRanker, ScriptedModel

# Ответ CLM «показатель назван»: вопрос не называет его дословно (docs §8).
NAMED_YES = {"named": ("yes", {"yes": 0.9, "no": 0.1})}

DEFINITION = "Покрытие долга за 12 месяцев: CFADS к платежам, по дням/365, как в IAS 7"
REFUSAL = "Подтверждённого числа в срезе нет."


def _cell(index: int) -> str:
    return f"Outputs!X{index}"


def _data(values: dict[str, Any], **extra: Any) -> dict[str, Any]:
    """Строка и одна цитата того же периода на каждый период."""
    ratios: list[dict[str, Any]] = []
    citations: list[dict[str, Any]] = []
    for index, (period, value) in enumerate(values.items(), start=1):
        if isinstance(value, dict):
            ratios.append({"metric": "dscr", "period_id": period, **value})
            continue
        ratios.append(metric._ratio(period, value, cell_ids=[_cell(index)]))
        citations.append(metric._citation(_cell(index), "10", period))
    return metric._analysis(ratios, citations=citations, **extra)


def _fas(analysis: dict[str, Any], definition: str = DEFINITION) -> FakeFas:
    fas = FakeFas().add_metric("dscr", definition).add_metric("icr", "Коэффициент покрытия")
    fas.analyses["dscr"] = analysis
    return fas


async def _answer(analysis: dict[str, Any], question: str = "Какой DSCR?", **kw: Any):
    fas = _fas(analysis, **kw)
    return await metric._turn(metric._graph(fas, metric._ranker()), question)


def _results(snap: Any) -> set[str]:
    """Значения, которые код объявил посчитанными (записи без числа — названия периодов)."""
    return {item["result"] for item in snap.values["calculations"] if item["result"]}


def _lines(caplog: pytest.LogCaptureFixture, level: int = logging.INFO) -> list[str]:
    return [r.getMessage() for r in caplog.records if r.levelno >= level]


# --- B1: сверка чисел, определение вне сверки ---


async def test_the_definition_goes_last_and_its_numbers_are_not_checked() -> None:
    snap = await _answer(_data({"2015": 1.8829626812}))
    text = snap.values["draft"]
    assert text.startswith("dscr\n\n| Период | Значение | Ячейки входов |")
    assert "| 2015 | 1.88 | Outputs!X1 = 10 |" in text
    assert text.endswith(f"dscr — {DEFINITION}")
    assert snap.values["satisfactory"] is True
    assert snap.values["gaps"] == []
    assert "365" not in str(snap.values["citations"])
    assert not any(str(gap).startswith("number:") for gap in snap.values["gaps"])


async def test_a_stray_number_in_the_table_replaces_the_answer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    original = graph_module._metric_table

    def forged(*args: Any, **kwargs: Any):
        text, *rest = original(*args, **kwargs)
        return (text.replace("| 1.88 |", "| 999.5 |"), *rest)

    monkeypatch.setattr(graph_module, "_metric_table", forged)
    snap = await _answer(_data({"2015": 1.8829626812}))
    assert snap.values["draft"] == REFUSAL
    assert "number:999.5" in snap.values["gaps"]
    assert snap.values["satisfactory"] is False
    assert "IAS" not in snap.values["draft"]


async def test_the_appendix_does_not_live_into_the_next_turn() -> None:
    probs = {"dscr": 0.90, "icr": 0.05}
    ranker = (
        FakeRanker()
        .push("books", metric.BOOKS)
        .push_metric("dscr", probs)
        .push("books", metric.BOOKS)
        .push_metric("dscr", probs, kind="other")
    )
    graph = metric._graph(_fas(_data({"2015": 1.5})), ranker, ScriptedModel().push_text("Привет."))
    first = await metric._turn(graph, "Какой DSCR?")
    assert first.values["draft"].endswith(DEFINITION)
    assert new_turn_input("Привет", metric.JOB)["appendix"] == ""
    second = await metric._turn(graph, "Привет")
    assert second.values["draft"] == "Привет."


# --- B2: названный период, которого нет ---


async def test_a_year_that_is_not_there_is_not_replaced_by_the_others() -> None:
    snap = await _answer(_data({"2016": 2.0, "2017": 2.5}), "Какой DSCR в 2015?")
    text = snap.values["draft"]
    assert text.startswith("dscr за 2015 не рассчитан.")
    assert "Есть значения за: 2016, 2017." in text
    assert "|" not in text
    assert snap.values["gaps"] == ["period_absent:2015"]
    assert snap.values["satisfactory"] is False
    assert snap.values["calculations"] == []


async def test_a_year_with_an_absent_input_says_why() -> None:
    data = _data({"2015": {"status": "input_absent", "cell_ids": []}, "2016": 2.0})
    snap = await _answer(data, "Какой DSCR в 2015?")
    text = snap.values["draft"]
    assert "dscr за 2015 не рассчитан (нет входа)." in text
    assert "Есть значения за: 2016." in text
    assert snap.values["gaps"] == ["period_absent:2015"]
    assert snap.values["satisfactory"] is False


async def test_a_reason_of_the_row_is_the_reason_of_the_absence() -> None:
    row = {"status": "not_computed", "reason": "grain_unknown"}
    snap = await _answer(_data({"2015": row, "2016": 2.0}), "Какой DSCR в 2015?")
    assert "dscr за 2015 не рассчитан (grain_unknown)." in snap.values["draft"]


async def test_a_quarter_named_by_its_id_is_shown_alone() -> None:
    snap = await _answer(_data({"2016Q1": 1.5, "2016Q2": 1.6}), "Какой DSCR за 2016Q1?")
    text = snap.values["draft"]
    assert "| 2016Q1 | 1.50 |" in text
    assert "2016Q2" not in text
    assert snap.values["gaps"] == []
    assert snap.values["satisfactory"] is True


async def test_a_quarter_that_is_not_there_is_not_replaced() -> None:
    snap = await _answer(_data({"2016Q1": 1.5, "2016Q2": 1.6}), "Какой DSCR за 2016Q3?")
    text = snap.values["draft"]
    assert text.startswith("dscr за 2016Q3 не рассчитан.")
    assert "Есть значения за: 2016Q1, 2016Q2." in text
    assert "|" not in text
    assert snap.values["gaps"] == ["period_absent:2016Q3"]


async def test_a_year_names_all_its_quarters() -> None:
    snap = await _answer(_data({"2016Q1": 1.5, "2016Q2": 1.6, "2017Q1": 1.7}), "DSCR в 2016?")
    text = snap.values["draft"]
    assert "| 2016Q1 |" in text
    assert "| 2016Q2 |" in text
    assert "2017Q1" not in text
    assert snap.values["gaps"] == []


@pytest.mark.parametrize(
    "question",
    ["Какой DSCR 2015-2017?", "Какой DSCR 2015–2017?", "Какой DSCR с 2015 по 2017?"],
)
async def test_a_range_shows_what_is_there_and_names_what_is_not(question: str) -> None:
    snap = await _answer(_data({"2016": 2.0, "2017": 2.5, "2018": 3.0}), question)
    text = snap.values["draft"]
    assert "| 2016 | 2.00 |" in text
    assert "| 2017 | 2.50 |" in text
    assert "2018" not in text
    assert "За 2015 не рассчитан." in text
    assert snap.values["gaps"] == ["period_absent:2015"]
    assert snap.values["satisfactory"] is False


async def test_a_question_without_a_period_shows_all() -> None:
    snap = await _answer(_data({"2015": 1.5, "2016": 2.0}), "Какой DSCR?")
    assert "| 2015 | 1.50 |" in snap.values["draft"]
    assert "| 2016 | 2.00 |" in snap.values["draft"]
    assert snap.values["gaps"] == []


async def test_an_absent_period_is_logged_without_the_question(
    caplog: pytest.LogCaptureFixture,
) -> None:
    with caplog.at_level(logging.INFO, logger="finance_context_agent.graph"):
        await _answer(_data({"2016": 2.0}), "СЕКРЕТНЫЙВОПРОС про DSCR в 2015")
    lines = _lines(caplog)
    assert "metric periods absent metric=dscr absent=1 shown=0" in lines
    assert not any("СЕКРЕТНЫЙВОПРОС" in line for line in lines)


# --- B3: цитата того же периода для каждой ячейки ---


async def test_a_citation_of_another_period_does_not_confirm_the_row(
    caplog: pytest.LogCaptureFixture,
) -> None:
    analysis = metric._analysis(
        [metric._ratio("2015", 1.8829626812)],
        citations=[metric._citation("Outputs!U14", "120.5", "2016")],
    )
    with caplog.at_level(logging.WARNING, logger="finance_context_agent.graph"):
        snap = await _answer(analysis)
    text = snap.values["draft"]
    assert "| 2015 | не подтверждено |" in text
    assert "1.88" not in text
    assert "Outputs!U22 — нет цитаты" in text
    assert "Outputs!U14 — цитата за 2016" in text
    assert snap.values["gaps"] == ["unconfirmed:dscr:2015"]
    assert snap.values["satisfactory"] is False
    assert _results(snap) == set()
    assert (
        "metric row unconfirmed metric=dscr period=2015 missing=1 foreign=1" in _lines(caplog)
    )


async def test_a_confirmed_row_beside_an_unconfirmed_one_keeps_its_value() -> None:
    analysis = _data({"2015": 1.5, "2016": 2.0})
    analysis["citations"] = analysis["citations"][:1]
    snap = await _answer(analysis)
    text = snap.values["draft"]
    assert "| 2015 | 1.50 |" in text
    assert "| 2016 | не подтверждено |" in text
    assert "2.00" not in text
    assert _results(snap) == {"1.50", "1.5"}
    assert snap.values["gaps"] == ["unconfirmed:dscr:2016"]


async def test_a_ltm_window_confirms_cells_of_its_quarters(
    caplog: pytest.LogCaptureFixture,
) -> None:
    window = ["2015Q2", "2015Q3", "2015Q4", "2016Q1"]
    row = metric._ratio(
        "2016Q1", 1.5, window=window, cell_ids=[_cell(index) for index in range(1, 5)]
    )
    citations = [
        metric._citation(_cell(index), "10", quarter) for index, quarter in enumerate(window, 1)
    ]
    with caplog.at_level(logging.INFO, logger="finance_context_agent.graph"):
        snap = await _answer(metric._analysis([row], citations=citations))
    assert "| 2016Q1 | 1.50 |" in snap.values["draft"]
    assert snap.values["gaps"] == []
    assert snap.values["satisfactory"] is True
    assert not any(line.startswith("metric row unconfirmed") for line in _lines(caplog))


async def test_a_cell_outside_the_window_does_not_confirm_the_row() -> None:
    window = ["2015Q2", "2015Q3", "2015Q4", "2016Q1"]
    row = metric._ratio("2016Q1", 1.5, window=window, cell_ids=[_cell(1), _cell(2)])
    citations = [
        metric._citation(_cell(1), "10", "2015Q2"),
        metric._citation(_cell(2), "10", "2014Q4"),
    ]
    snap = await _answer(metric._analysis([row], citations=citations))
    assert "| 2016Q1 | не подтверждено |" in snap.values["draft"]
    assert snap.values["gaps"] == ["unconfirmed:dscr:2016Q1"]


@pytest.mark.parametrize("window", [None, [], "2015Q2", {"a": 1}])
async def test_a_broken_window_means_the_period_of_the_row(window: Any) -> None:
    row = metric._ratio("2015", 1.5, window=window, cell_ids=[_cell(1)])
    analysis = metric._analysis([row], citations=[metric._citation(_cell(1), "10", "2015")])
    snap = await _answer(analysis)
    assert "| 2015 | 1.50 |" in snap.values["draft"]
    other = metric._analysis([row], citations=[metric._citation(_cell(1), "10", "2014")])
    snap = await _answer(other)
    assert "| 2015 | не подтверждено |" in snap.values["draft"]


@pytest.mark.parametrize("cells", [[], None, "absent"])
async def test_a_computed_row_without_cells_is_not_confirmed(
    cells: Any, caplog: pytest.LogCaptureFixture
) -> None:
    row = metric._ratio("2015", 1.5)
    if cells == "absent":
        del row["cell_ids"]
    else:
        row["cell_ids"] = cells
    with caplog.at_level(logging.WARNING, logger="finance_context_agent.graph"):
        snap = await _answer(metric._analysis([row], citations=[]))
    assert "| 2015 | не подтверждено |" in snap.values["draft"]
    assert "1.50" not in snap.values["draft"]
    assert _results(snap) == set()
    assert snap.values["gaps"] == ["unconfirmed:dscr:2015"]
    assert snap.values["satisfactory"] is False
    assert (
        "metric row unconfirmed metric=dscr period=2015 missing=0 foreign=0 reason=no_cells"
        in _lines(caplog)
    )


async def test_a_citation_without_a_period_does_not_confirm_the_row(
    caplog: pytest.LogCaptureFixture,
) -> None:
    citation = metric._citation("Outputs!U14", "120.5", "2015")
    del citation["period_id"]
    analysis = metric._analysis(
        [metric._ratio("2015", 1.5, cell_ids=["Outputs!U14"])], citations=[citation]
    )
    with caplog.at_level(logging.WARNING, logger="finance_context_agent.graph"):
        snap = await _answer(analysis)
    assert "| 2015 | не подтверждено |" in snap.values["draft"]
    assert snap.values["gaps"] == ["unconfirmed:dscr:2015"]
    assert snap.values["satisfactory"] is False
    lines = _lines(caplog, logging.WARNING)
    assert "metric citation without period cell=Outputs!U14" in lines
    assert "metric row unconfirmed metric=dscr period=2015 missing=0 foreign=1" in lines


async def test_a_cell_of_another_axis_may_have_another_period(
    caplog: pytest.LogCaptureFixture,
) -> None:
    citation = metric._citation("Outputs!U14", "120.5", "2014")
    citation["axis_id"] = "actual"
    analysis = metric._analysis(
        [metric._ratio("2015", 1.5, cell_ids=["Outputs!U14"])], citations=[citation]
    )
    with caplog.at_level(logging.INFO, logger="finance_context_agent.graph"):
        snap = await _answer(analysis)
    assert "| 2015 | 1.50 | Outputs!U14 = 120.5 |" in snap.values["draft"]
    assert snap.values["gaps"] == []
    assert snap.values["satisfactory"] is True
    assert (
        "metric citation other axis cell=Outputs!U14 axis=actual row_axis=forecast"
        in _lines(caplog)
    )


@pytest.mark.parametrize("row_axis", ["forecast", None])
async def test_a_cell_of_the_same_axis_must_keep_the_period(row_axis: str | None) -> None:
    row = metric._ratio("2015", 1.5, cell_ids=["Outputs!U14"])
    if row_axis is None:
        del row["axis_id"]
    analysis = metric._analysis(
        [row], citations=[metric._citation("Outputs!U14", "120.5", "2014")]
    )
    snap = await _answer(analysis)
    assert "| 2015 | не подтверждено |" in snap.values["draft"]
    assert snap.values["gaps"] == ["unconfirmed:dscr:2015"]


# --- B5: битое тело ответа ---

BAD = "Сервис анализа вернул ответ не по формату, посчитать dscr не удалось."


def _body(**changes: Any) -> dict[str, Any]:
    body: dict[str, Any] = {
        "analysis_id": "a1",
        "result_data": {"ratios": [metric._ratio("2015", 1.5)]},
        "citations": [],
        "needs_input": [],
    }
    body.update(changes)
    return body


def _bodies() -> list[tuple[str, dict[str, Any]]]:
    good = metric._ratio("2015", 1.5)
    no_period = {key: value for key, value in good.items() if key != "period_id"}
    return [
        ("result_data", {"analysis_id": "a1", "citations": [], "needs_input": []}),
        ("result_data", _body(result_data=["x"])),
        ("ratios", _body(result_data={"ratios": {"a": 1}})),
        ("ratios", _body(result_data={})),
        ("row", _body(result_data={"ratios": [good, 5]})),
        ("period_id", _body(result_data={"ratios": [no_period]})),
        ("metric", _body(result_data={"ratios": [{**good, "metric": "icr"}]})),
    ]


@pytest.mark.parametrize(("field", "body"), _bodies())
async def test_a_body_off_the_contract_is_a_failure_not_a_gap(
    field: str, body: dict[str, Any], caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level(logging.INFO, logger="finance_context_agent.graph"):
        snap = await _answer(body, "СЕКРЕТНЫЙВОПРОС про DSCR")
    assert snap.values["draft"] == BAD
    assert snap.values["gaps"] == ["fas_bad_response"]
    assert snap.values["satisfactory"] is False
    lines = _lines(caplog)
    assert f"metric bad response metric=dscr field={field}" in lines
    assert "metric reply deferred kind=bad_response" in lines
    assert not any("СЕКРЕТНЫЙВОПРОС" in line for line in lines)


async def test_an_honest_empty_calculation_is_a_gap_not_a_failure() -> None:
    snap = await _answer(_body(result_data={"ratios": []}))
    assert snap.values["draft"] == "Сервис анализа не посчитал dscr по этой книге."
    assert snap.values["gaps"] == ["not_computed:dscr"]
    assert snap.values["satisfactory"] is False


async def test_a_bad_body_gives_way_to_a_row_that_exists(caplog: pytest.LogCaptureFixture) -> None:
    fas = _fas(_body(result_data=["x"]))
    with caplog.at_level(logging.INFO, logger="finance_context_agent.graph"):
        snap = await metric._turn(
            metric._graph(
                fas, metric._ranker().push_answers(NAMED_YES), ScriptedModel(), metric._row_book()
            ),
            "Какой EBITDA?",
        )
    assert "10" in snap.values["draft"]
    assert "формату" not in snap.values["draft"]
    assert "metric reply deferred kind=bad_response" in _lines(caplog)


async def test_a_bad_body_is_shown_when_there_is_no_row(caplog: pytest.LogCaptureFixture) -> None:
    fas = _fas(_body(result_data=["x"]))
    model = ScriptedModel().push_text("перевод")
    with caplog.at_level(logging.INFO, logger="finance_context_agent.graph"):
        snap = await metric._turn(
            metric._graph(fas, metric._ranker(), model, metric._book()), metric.QUESTION
        )
    assert snap.values["draft"] == BAD
    assert snap.values["gaps"] == ["fas_bad_response"]
    assert "metric reply shown reason=row_not_found" in _lines(caplog)
