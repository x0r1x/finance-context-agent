"""Путь «строка»: пустой аспект не выбрасывает прочитанное, отказы несут причину в gaps."""

from __future__ import annotations

import logging
from typing import Any

import pytest

from tests.fakes import FakeParser, FakeRanker, ScriptedModel, catalog_row, observation
from tests.test_graph import _graph, _turn
from tests.test_metric_turn import (
    _NOT_COMPUTED,
    _analysis,
    _book,
    _fas,
    _ratio,
)
from tests.test_metric_turn import (
    QUESTION as METRIC_QUESTION,
)
from tests.test_metric_turn import (
    _graph as _metric_graph,
)
from tests.test_metric_turn import (
    _ranker as _metric_ranker,
)

BOOKS = {"books": 0.9, "other": 0.05}

_STRUCTURE = {"values": 0.02, "structure": 0.95, "reading": 0.03}
_PERIODS = [{"id": "forecast", "periods": [{"period_key": "Y1"}, {"period_key": "Y2"}]}]
# Отпечаток «формулы нет»: пустой класс без входов (так парсер описывает введённое число).
_NO_FORMULA = {"precedents": [], "class": ""}


@pytest.fixture(autouse=True)
def _capture(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.INFO, logger="finance_context_agent")


def _infos(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [r.getMessage() for r in caplog.records if r.levelno == logging.INFO]


def _ranker(aspect: str) -> FakeRanker:
    """Книга выбрана, затем аспект: ``values`` или одна из трёх ветвей «структуры»."""
    ranker = FakeRanker().push("books", BOOKS)
    if aspect == "values":
        return ranker.push("values", {"values": 0.95, "structure": 0.03, "reading": 0.02})
    fine = {"formula": 0.05, "inputs": 0.05, "adjustments": 0.05}
    fine[aspect] = 0.90
    return ranker.push("structure", _STRUCTURE).push(aspect, fine)


def _fact(
    key: str, label: str, axis: list[str] | None = None, has_formula: bool | None = None
) -> dict[str, Any]:
    row = catalog_row(key, label, kind="fact")
    if has_formula is not None:
        row["has_formula"] = has_formula
    row["axis_ids"] = list(axis or [])
    row["disposition"] = None
    return row


def _context(key: str, label: str, value: str) -> dict[str, Any]:
    row = {
        "row_key": key,
        "label": label,
        "sheet": "Model",
        "cells": [{"role": "value", "cached_value": value}],
    }
    return {"blocks": [{"rows": [row]}]}


def _series(key: str, label: str, formula: str, values: tuple[str, str]) -> list[dict[str, Any]]:
    """Два периода строки; ``formula`` пустая — у ячеек нет формулы."""
    items = []
    for period, value, cell in zip(("Y1", "Y2"), values, ("B2", "C2"), strict=True):
        item = observation(key, period, value, cell, label=label)
        if formula:
            item["formula"] = {"text": formula, "precedents": [], "class": "same"}
        else:
            item["formula"] = dict(_NO_FORMULA)
        items.append(item)
    return items


async def _ask(parser: FakeParser, question: str, aspect: str):
    return await _turn(_graph(parser, ScriptedModel(), _ranker(aspect)), question)


def _gaps(snap) -> list[str]:
    return list(snap.values.get("gaps") or [])


# --- аспект пуст, значения прочитаны ------------------------------------------------------------


async def test_a_series_without_a_formula_shows_the_values() -> None:
    parser = FakeParser()
    parser.rows["job-1"] = [_fact("rev", "Revenue base", ["forecast"], has_formula=False)]
    parser.axes = _PERIODS
    parser.observations[("job-1", "rev")] = _series("rev", "Revenue base", "", ("100", "110"))
    snap = await _ask(parser, "формула Revenue base", "formula")
    text = snap.values["draft"]
    assert text.startswith("У строки нет формулы — это введённое значение.")
    assert "100" in text
    assert "110" in text
    assert _gaps(snap) == ["aspect_empty:formula"]


async def test_one_formula_in_every_period_has_no_adjustments() -> None:
    parser = FakeParser()
    parser.rows["job-1"] = [_fact("opx", "Opex growth", ["forecast"], has_formula=True)]
    parser.axes = _PERIODS
    parser.observations[("job-1", "opx")] = _series("opx", "Opex growth", "=B1*C1", ("5", "6"))
    snap = await _ask(parser, "корректировки Opex growth", "adjustments")
    text = snap.values["draft"]
    assert text.startswith("Корректировок в строке нет: формула одна во всех периодах.")
    assert "| 5 |" in text
    assert "| 6 |" in text
    assert _gaps(snap) == ["aspect_empty:adjustments"]


# --- причина пустоты определяется по данным, а не по аспекту -----------------------------------

NO_FORMULA = "У строки нет формулы — это введённое значение."
SINGLE = "Корректировок в строке нет: формула одна во всех периодах."
UNKNOWN = "Показать спрошенное по данным книги не получилось — вот значения строки."


@pytest.mark.parametrize("aspect", ["formula", "adjustments"])
async def test_no_formula_gets_its_text_for_every_aspect(aspect: str) -> None:
    parser = FakeParser()
    parser.rows["job-1"] = [_fact("lot", "Parking lots count", ["forecast"], has_formula=False)]
    parser.axes = _PERIODS
    parser.observations[("job-1", "lot")] = _series(
        "lot", "Parking lots count", "", ("310", "320")
    )
    snap = await _ask(parser, "структура Parking lots count", aspect)
    text = snap.values["draft"]
    assert text.startswith(NO_FORMULA)
    assert "| 310 |" in text
    assert _gaps(snap) == [f"aspect_empty:{aspect}"]


async def test_adjustments_of_rows_without_a_formula_are_an_empty_aspect() -> None:
    # Раньше таблица корректировок давала строки с пустой формулой, а значения терялись.
    parser = FakeParser()
    parser.rows["job-1"] = [_fact("hc", "Headcount plan", ["forecast"], has_formula=False)]
    parser.axes = _PERIODS
    parser.observations[("job-1", "hc")] = _series("hc", "Headcount plan", "", ("55", "60"))
    snap = await _ask(parser, "корректировки Headcount plan", "adjustments")
    text = snap.values["draft"]
    assert text.startswith(NO_FORMULA)
    assert "| 55 |" in text
    assert "| period_id | formula |" not in text
    assert _gaps(snap) == ["aspect_empty:adjustments"]


async def test_a_formula_without_adjustments_keeps_the_single_formula_text() -> None:
    parser = FakeParser()
    parser.rows["job-1"] = [_fact("tx", "Tax base", ["forecast"], has_formula=True)]
    parser.axes = _PERIODS
    parser.observations[("job-1", "tx")] = _series("tx", "Tax base", "=B1*C1", ("8", "9"))
    snap = await _ask(parser, "корректировки Tax base", "adjustments")
    assert snap.values["draft"].startswith(SINGLE)
    assert _gaps(snap) == ["aspect_empty:adjustments"]


async def test_adjustments_on_one_row_and_no_formula_on_another_show_the_table() -> None:
    parser = FakeParser()
    parser.rows["job-1"] = [
        _fact("ga", "Grant alpha", ["forecast"], has_formula=True),
        _fact("gb", "Grant beta", ["forecast"], has_formula=False),
    ]
    parser.axes = _PERIODS
    items = _series("ga", "Grant alpha", "=B1*C1", ("1", "2"))
    items[1]["formula"]["text"] = "=7"
    parser.observations[("job-1", "ga")] = items
    parser.observations[("job-1", "gb")] = _series("gb", "Grant beta", "", ("3", "4"))
    snap = await _ask(parser, "корректировки Grant alpha и Grant beta", "adjustments")
    text = snap.values["draft"]
    assert "=7" in text
    assert "введённое значение" not in text
    # Таблица без цитат: неудовлетворительно с названной причиной (#31).
    assert _gaps(snap) == ["citation:none"]


async def test_an_unknown_cause_does_not_claim_a_typed_value() -> None:
    # Ни наблюдений, ни признака has_formula в каталоге: про формулу ничего не известно.
    parser = FakeParser()
    parser.rows["job-1"] = [_fact("zz", "Zone depth")]
    parser.context = _context("zz", "Zone depth", "17")
    snap = await _ask(parser, "формула Zone depth", "formula")
    text = snap.values["draft"]
    assert "17" in text
    assert "введённое значение" not in text
    assert _gaps(snap) == ["aspect_empty:formula", "citation:none"]


# --- таблица аспекта есть хотя бы для одной строки ----------------------------------------------


async def test_a_formula_on_one_of_two_rows_keeps_the_formula_table() -> None:
    parser = FakeParser()
    parser.rows["job-1"] = [
        _fact("ia", "Interest alpha", ["forecast"]),
        _fact("ib", "Interest beta", ["forecast"]),
    ]
    parser.axes = _PERIODS
    parser.observations[("job-1", "ia")] = _series("ia", "Interest alpha", "=B1*C1", ("1", "2"))
    parser.observations[("job-1", "ib")] = _series("ib", "Interest beta", "", ("3", "4"))
    snap = await _ask(parser, "формула Interest alpha и Interest beta", "formula")
    text = snap.values["draft"]
    assert "=B1*C1" in text
    assert "У строки нет" not in text
    assert "введённое значение" not in text
    # Формула одной строки не закрывает другую: строка без формулы названа (круг 6, зонд 20).
    assert "Формулы нет у строк: Interest beta" in text
    assert _gaps(snap) == ["row_formula_missing:Interest beta"]


# --- аспект пуст и значений нет ----------------------------------------------------------------


async def test_an_empty_aspect_and_no_values_is_not_found(
    caplog: pytest.LogCaptureFixture,
) -> None:
    parser = FakeParser()
    parser.rows["job-1"] = [_fact("sub", "Sublease income")]
    parser.context = None
    snap = await _ask(parser, "формула Sublease income", "formula")
    assert snap.values["draft"] == "не нашёл"
    assert _gaps(snap) == ["row_empty"]
    assert "row read not_found aspect=formula raw=0" in _infos(caplog)
    assert not any(line.startswith("row read aspect_empty") for line in _infos(caplog))


async def test_values_with_nothing_read_is_not_found() -> None:
    parser = FakeParser()
    parser.rows["job-1"] = [_fact("cap", "Capex reserve")]
    parser.context = _context("other", "Other", "1")
    snap = await _ask(parser, "покажи Capex reserve", "values")
    assert snap.values["draft"] == "не нашёл"
    assert _gaps(snap) == ["row_empty"]


# --- строку не сопоставили ---------------------------------------------------------------------


async def test_an_unmatched_row_names_its_reason_in_the_gaps() -> None:
    parser = FakeParser()
    parser.rows["job-1"] = [_fact("cap", "Capex reserve")]
    model = ScriptedModel().push_text("something else")
    ranker = FakeRanker().push("books", BOOKS)
    snap = await _turn(_graph(parser, model, ranker), "абракадабра")
    assert snap.values["draft"].startswith("Не понял, какую строку")
    assert _gaps(snap) == ["row_not_found"]


async def test_a_metric_menu_that_replaces_an_unmatched_row_carries_no_row_gap() -> None:
    fas = _fas(_analysis([_ratio("2015", 1.5)])).add_metric(
        "adscr", "Среднегодовой DSCR. Подробности после точки"
    )
    ranker = _metric_ranker("dscr", {"dscr": 0.40, "icr": 0.30, "adscr": 0.26})
    model = ScriptedModel().push_text("перевод")
    snap = await _turn_metric(_metric_graph(fas, ranker, model, _book()))
    assert snap.next == ("ask_user",)
    assert "row_not_found" not in _gaps(snap)


async def test_a_metric_reply_that_replaces_an_unmatched_row_carries_no_row_gap() -> None:
    fas = _fas(_analysis([_NOT_COMPUTED]))
    model = ScriptedModel().push_text("перевод")
    snap = await _turn_metric(_metric_graph(fas, _metric_ranker(), model, _book()))
    assert snap.values["draft"] == "dscr не посчитан: grain_unknown."
    assert "row_not_found" not in _gaps(snap)


async def _turn_metric(graph):
    from finance_context_agent.turn import new_turn_input, run_config

    await graph.ainvoke(
        new_turn_input(METRIC_QUESTION, "job-1"), run_config("t"), durability="sync"
    )
    return await graph.aget_state(run_config("t"))



@pytest.mark.parametrize(
    ("aspect", "reason"),
    [("adjustments", "unknown"), ("formula", "unknown")],
)
def test_a_present_formula_names_only_what_fits_the_asked_aspect(aspect: str, reason: str) -> None:
    # Формула у строки есть (по признаку каталога): про корректировки говорим только на вопрос
    # о корректировках и только если периоды сравнивали (по одному признаку каталога — нет).
    from finance_context_agent.graph import _empty_reason

    assert _empty_reason(aspect, [], [{"has_formula": True}]) == reason


_PERIODS3 = [
    {"id": "forecast", "periods": [{"period_key": k} for k in ("Y1", "Y2", "Y3")]}
]


def _row_with_formulas(key: str, label: str, formulas: list[str]) -> list[dict[str, Any]]:
    """По периоду на формулу; пустая формула — введённое число."""
    items = []
    for number, (period, text) in enumerate(zip(("Y1", "Y2", "Y3"), formulas, strict=False)):
        item = observation(key, period, str(10 + number), f"B{number + 2}", label=label)
        item["formula"] = (
            {"text": text, "precedents": [], "class": "same"} if text else dict(_NO_FORMULA)
        )
        items.append(item)
    return items


async def test_a_typed_number_inside_a_formula_series_stays_an_adjustment() -> None:
    parser = FakeParser()
    parser.rows["job-1"] = [_fact("mg", "Margin ramp", ["forecast"], has_formula=True)]
    parser.axes = _PERIODS3
    parser.observations[("job-1", "mg")] = _row_with_formulas(
        "mg", "Margin ramp", ["=B1*C1", "=B1*C1", ""]
    )
    snap = await _ask(parser, "корректировки Margin ramp", "adjustments")
    text = snap.values["draft"]
    assert "| Y3 | число вместо формулы |" in text
    assert "У строки нет" not in text
    assert SINGLE not in text
    assert _gaps(snap) == []


async def test_adjustments_empty_for_two_rows_for_different_reasons_is_unknown() -> None:
    parser = FakeParser()
    parser.rows["job-1"] = [
        _fact("ca", "Cost alpha", ["forecast"], has_formula=True),
        _fact("cb", "Cost beta", ["forecast"], has_formula=False),
    ]
    parser.axes = _PERIODS
    parser.observations[("job-1", "ca")] = _series("ca", "Cost alpha", "=B1*C1", ("1", "2"))
    parser.observations[("job-1", "cb")] = _series("cb", "Cost beta", "", ("3", "4"))
    snap = await _ask(parser, "корректировки Cost alpha и Cost beta", "adjustments")
    text = snap.values["draft"]
    assert text.startswith(UNKNOWN)
    assert "| 3 |" in text
    assert _gaps(snap) == ["aspect_empty:adjustments"]


async def test_a_single_period_does_not_prove_the_formula_is_the_same() -> None:
    parser = FakeParser()
    parser.rows["job-1"] = [_fact("sp", "Spread bps", ["forecast"], has_formula=True)]
    parser.axes = _PERIODS
    parser.observations[("job-1", "sp")] = _row_with_formulas("sp", "Spread bps", ["=B1*C1"])
    snap = await _ask(parser, "корректировки Spread bps", "adjustments")
    text = snap.values["draft"]
    assert text.startswith(UNKNOWN)
    assert SINGLE not in text
    assert _gaps(snap) == ["aspect_empty:adjustments"]


async def test_a_cut_interval_does_not_prove_the_formula_is_the_same() -> None:
    parser = FakeParser()
    parser.rows["job-1"] = [_fact("lv", "Leverage cap", ["forecast"], has_formula=True)]
    parser.axes = _PERIODS
    parser.observations[("job-1", "lv")] = _series("lv", "Leverage cap", "=B1*C1", ("4", "5"))
    parser.force_truncated = True
    snap = await _ask(parser, "корректировки Leverage cap", "adjustments")
    text = snap.values["draft"]
    assert text.startswith(UNKNOWN)
    assert SINGLE not in text
    assert _gaps(snap) == ["aspect_empty:adjustments"]


def test_adjustments_reason_reads_the_formula_the_same_way_as_its_table() -> None:
    # Одна формула без входов (класс ``same_period``) в двух периодах: таблица корректировок
    # видит формулу (``_formula_of``), и причина не скажет «формулы нет — введённое значение».
    from finance_context_agent.graph import _adjustments_table, _empty_reason

    raw = [
        {
            "row_key": "Model|7|Model!r7",
            "sheet": "Model",
            "label": "Reserve floor",
            "period_id": period,
            "value": 0,
            "value_status": "zero_explicit",
            "formula": {"text": "B7", "class": "same_period", "precedents": []},
        }
        for period in ("Y1", "Y2")
    ]
    assert _adjustments_table(raw) == "не нашёл"
    assert _empty_reason("adjustments", raw, [{"row_key": "Model|7|Model!r7"}]) == "single_formula"


def _obs(formula: str, period: str = "Y1") -> dict:
    return {
        "row_key": "Calc|3|Calc!r3",
        "sheet": "Calc",
        "label": "Fee schedule",
        "period_id": period,
        "value": 5,
        "formula": {"text": formula, "precedents": []} if formula else {},
    }


def test_a_cut_read_does_not_prove_there_is_no_formula() -> None:
    # Прочитана только часть интервала: в непрочитанных периодах формула может быть.
    from finance_context_agent.graph import _empty_reason

    rows = [{"row_key": "Calc|3|Calc!r3"}]
    assert _empty_reason("formula", [_obs("")], rows, partial=True) == "unknown"
    assert _empty_reason("formula", [_obs("")], rows, partial=False) == "no_formula"


def test_observations_without_a_formula_against_a_catalog_formula_are_unknown() -> None:
    # Каталог говорит «формула есть», а у прочитанных ячеек её нет — данные спорят, не утверждаем.
    from finance_context_agent.graph import _empty_reason

    rows = [{"row_key": "Calc|3|Calc!r3", "has_formula": True}]
    assert _empty_reason("formula", [_obs("")], rows) == "unknown"


def test_an_unknown_reason_does_not_say_the_asked_part_is_absent() -> None:
    from finance_context_agent.graph import _ASPECT_EMPTY

    assert "нет" not in _ASPECT_EMPTY["unknown"].split("—")[0]
