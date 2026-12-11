"""Пустая строка среди показанных не гасится чужой таблицей, и пустой аспект не стирает причины.

Классы, а не примеры ревью: «нет значений» решает идентичность прочитанной строки (``row_key``), а
не вхождение её подписи в текст таблицы скаляров другой строки; ответ запасным путём (значения
вместо таблицы формулы) сохраняет причины, собранные по пути.
"""

from __future__ import annotations

import logging

import pytest

from tests.fakes import FakeParser, observation
from tests.test_operations import _ask, _book, _row
from tests.test_row_aspect_empty import _NO_FORMULA, _PERIODS, _fact, _series
from tests.test_row_aspect_empty import _ask as _aspect_ask

# Подпись пустой строки входит в текст таблицы скаляров другой строки: в её лист, раздел или
# подпись.
HIDING = ["sheet", "label", "both"]


def _rows(blank_label: str, hide: str, *, reverse: bool):
    blank = _row("blank", blank_label)
    carrier_label = "Тариф" if hide == "sheet" else f"Тариф {blank_label}"
    carrier_sheet = f"{blank_label} проекта" if hide in ("sheet", "both") else "Факт_2023"
    rows = [blank, _row("point", carrier_label, sheet=carrier_sheet), _row("value", "Сборы")]
    return list(reversed(rows)) if reverse else rows, carrier_label


@pytest.mark.parametrize("hide", HIDING)
@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("blank_label", ["Резерв", "Сбор", "Тариф"])
async def test_a_scalar_table_of_another_row_never_hides_a_blank_row(hide, reverse, blank_label):
    rows, carrier = _rows(blank_label, hide, reverse=reverse)
    parser = _book(
        rows,
        {
            "blank": [observation("blank", "2022", "", "B5", status="empty")],
            "point": [observation("point", "2022", "", "B6", status="empty")],
            "value": [observation("value", "2022", "290", "B7")],
        },
    )
    parser.context = {
        "blocks": [{"rows": [{"row_key": "point", "label": carrier, "cells": [
            {"role": "value", "cached_value": "919"},
        ]}]}],
    }
    snap, _ = await _ask(parser, f"Покажи {blank_label}, {carrier} и Сборы за 2022")
    draft, gaps = snap.values["draft"], snap.values["gaps"]
    assert "290" in draft and "919" in draft
    assert any(g.startswith("row_empty:") and blank_label in g for g in gaps), (draft, gaps)
    assert snap.values["satisfactory"] is False


@pytest.mark.parametrize("blanks", [1, 2, 3])
async def test_a_blank_row_whose_own_scalar_is_shown_is_not_reported_empty(blanks, caplog):
    labels = [f"Параметр {i}" for i in range(blanks)]
    rows = [_row(f"b{i}", label) for i, label in enumerate(labels)] + [_row("value", "Сборы")]
    values = {f"b{i}": [observation(f"b{i}", "2022", "", f"B{5 + i}", status="empty")]
              for i in range(blanks)}
    values["value"] = [observation("value", "2022", "290", "B9")]
    parser = _book(rows, values)
    parser.context = {"blocks": [{"rows": [
        {"row_key": f"b{i}", "label": label, "cells": [{"role": "value", "cached_value": "7"}]}
        for i, label in enumerate(labels)
    ]}]}
    with caplog.at_level(logging.INFO, logger="finance_context_agent"):
        snap, _ = await _ask(parser, f"Покажи {', '.join(labels)} и Сборы за 2022")
    assert not any(g.startswith("row_empty") for g in snap.values["gaps"]), snap.values["gaps"]
    assert any("row read blank skipped reason=in_scalar" in r.getMessage() for r in caplog.records)


@pytest.mark.parametrize("aspect", ["formula"])
async def test_an_aspect_fallback_keeps_the_gap_of_a_blank_row(aspect):
    parser = FakeParser()
    parser.axes = _PERIODS
    parser.rows["job-1"] = [
        _fact("a", "Сборы", ["forecast"], has_formula=False),
        _fact("b", "Взносы", ["forecast"], has_formula=False),
    ]
    parser.observations[("job-1", "a")] = _series("a", "Сборы", "", ("25", "30"))
    blank = observation("b", "Y1", "", "B3", label="Взносы", status="empty")
    blank["formula"] = dict(_NO_FORMULA)
    parser.observations[("job-1", "b")] = [blank]
    snap = await _aspect_ask(parser, "Покажи формулу Сборы и Взносы за Y1", aspect)
    assert f"aspect_empty:{aspect}" in snap.values["gaps"]
    assert "row_empty:Взносы" in snap.values["gaps"], (snap.values["draft"], snap.values["gaps"])
    assert snap.values["satisfactory"] is False


def test_a_sheet_name_without_tokens_is_logged(caplog):
    from finance_context_agent.sheets import without_named_sheets

    with caplog.at_level(logging.INFO, logger="finance_context_agent"):
        assert without_named_sheets("Покажи сборы", frozenset({"___"})) == "Покажи сборы"
    assert any("sheet name without tokens length=3" in r.getMessage() for r in caplog.records)
