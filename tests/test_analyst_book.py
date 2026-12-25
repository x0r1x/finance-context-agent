"""Чтение книги инструментами аналитика. Только синтетика."""

import asyncio
import logging
from decimal import Decimal

import httpx
import pytest

from finance_context_agent.analyst.book import load_book
from finance_context_agent.analyst.series import ToolError
from finance_context_agent.clients.parser import ParserError

QUOTED = "Долг и проценты'25"


def year_axis(sheet, years=(2018, 2019, 2020), col=3, axis_id=None, grain="year", hidden=()):
    periods = []
    for i, year in enumerate(years):
        period = {"col": col + i, "period_key": str(year), "text": str(year)}
        if i in hidden:
            period["hidden"] = True
        periods.append(period)
    return {"id": axis_id or f"{sheet}!r1", "sheet": sheet, "grain": grain, "periods": periods}


def row(sheet, number, label, values, statuses=None, axis_id=None, **extra):
    axis_id = axis_id or f"{sheet}!r1"
    statuses = statuses or ["empty" if v is None else "cached" for v in values]
    hints = extra.pop("hints", {"unit": "money", "currency": "RUB", "scale": "m"})
    data = {
        "row_key": f"{sheet}|{number}|{axis_id}",
        "sheet": sheet,
        "row": number,
        "label": label,
        "label_path": [],
        "kind": "fact",
        "hidden": False,
        "check_row": False,
        "unit": hints.get("unit"),
        "scale_factor": {"m": 1_000_000, "k": 1000}.get(hints.get("scale")),
        "hints": hints,
        "cells": [],
        "series": [{"axis_id": axis_id, "values": values, "value_statuses": statuses}],
    }
    data.update(extra)
    return data


class BookParser:
    def __init__(self, axes, rows, links=(), blocks=None, etag='"v1"', delay=0.0):
        self.context = {"axes": axes, "blocks": blocks or [{"block_id": "b", "rows": rows}]}
        self.graph = {"links": [{"cell": c, "formula": f, "refs": r} for c, f, r in links]}
        self.etag, self.delay = etag, delay
        self.calls = 0
        self.error = None

    async def head_catalog_etag(self, job_id):
        if self.error:
            raise self.error
        return self.etag

    async def get_context(self, job_id):
        self.calls += 1
        await asyncio.sleep(self.delay)
        return self.context

    async def get_graph(self, job_id):
        return self.graph


def simple():
    rows = [
        row("ОПиУ", 2, "Выручка", ["100", "0", None], ["cached", "zero_explicit", "empty"]),
        row("ОПиУ", 3, "Себестоимость", ["-40", "#DIV/0!", None]),
        row("ОПиУ", 4, "Прибыль", ["60", None, None], ["cached", "empty", "not_applicable"]),
    ]
    links = [
        ("ОПиУ!C4", "C2+C3", ["ОПиУ!C2", "ОПиУ!C3"]),
        ("ОПиУ!D4", "D2+D3", ["ОПиУ!D2", "ОПиУ!D3"]),
    ]
    return BookParser([year_axis("ОПиУ")], rows, links)


def load(parser, job="j"):
    return asyncio.run(load_book(parser, job))


def test_rows_get_stable_refs_points_and_addresses():
    parser = simple()
    book = load(parser)
    assert [s.ref for s in book.rows] == ["r0", "r1", "r2"]
    revenue = book.row("r0")
    assert [p.cell for p in revenue.points] == ["ОПиУ!C2", "ОПиУ!D2", "ОПиУ!E2"]
    assert [p.value for p in revenue.points] == [Decimal("100"), Decimal("0"), None]
    assert (revenue.grain, revenue.kind, revenue.currency) == ("year", "money", "RUB")
    assert revenue.scale == Decimal(1_000_000)
    assert [s.ref for s in load(simple()).rows] == ["r0", "r1", "r2"]


def test_statuses_tell_zero_empty_blank_formula_error_and_not_applicable_apart():
    book = load(simple())
    assert book.meta["r0"].statuses == ("cached", "zero", "empty")
    assert book.meta["r1"].statuses == ("cached", "error", "empty")
    assert book.meta["r2"].statuses == ("cached", "formula_blank", "not_applicable")


def test_formula_refs_used_by_row_of():
    book = load(simple())
    assert book.formula("ОПиУ!C4") == "=C2+C3"
    assert book.row("r2").points[0].formula == "=C2+C3"
    assert book.refs("ОПиУ!C4") == ("ОПиУ!C2", "ОПиУ!C3")
    assert book.used_by("ОПиУ!C2") == ["ОПиУ!C4"]
    assert book.row_of("ОПиУ!D3") == "r1"
    assert book.row_of("ОПиУ!Z99") is None
    assert book.value("ОПиУ!C3") == Decimal("-40")


def test_used_by_through_long_range_and_quoted_sheet():
    rows = [row(QUOTED, n, f"Транш {n}", ["1"], axis_id="a") for n in range(2, 302)]
    links = [("Итог!C1", "SUM(x)", [f"'{QUOTED.replace(chr(39), chr(39) * 2)}'!C2:C301"])]
    book = load(BookParser([year_axis(QUOTED, (2020,), axis_id="a")], rows, links))
    assert book.used_by(f"{QUOTED}!C150") == ["Итог!C1"]
    assert book.used_by(f"{QUOTED}!C302") == []


def test_row_without_axis_takes_column_headers_as_keys():
    block = {
        "block_id": "П!c3",
        "periods": [
            {"col": 6, "period_key": "c6", "text": "Для проекта"},
            {"col": 7, "period_key": "c7", "text": "Для акционеров"},
            {"col": 8, "period_key": "c8", "text": "Для акционеров"},
            {"col": 9, "period_key": "c9", "text": ""},
        ],
        "rows": [row("П", 30, "NPV", ["5", "7", "8", "9"], axis_id="П!c3", hints={})],
    }
    book = load(BookParser([], [], blocks=[block]))
    series = book.row("r0")
    assert [p.key for p in series.points] == [
        "Для проекта",
        "Для акционеров",
        "Для акционеров (H)",
        "c9",
    ]
    assert series.grain is None and series.scale is None
    assert series.points[1].cell == "П!G30"


def test_transposed_row_reads_the_value_column():
    axis = year_axis("T", (2020, 2021), axis_id="a")
    for period, line in zip(axis["periods"], (5, 6), strict=True):
        period["row"] = line
    book = load(BookParser([axis], [row("T", 4, "x", ["1", "2"], axis_id="a", value_col=8)]))
    assert [p.cell for p in book.row("r0").points] == ["T!H5", "T!H6"]


def test_hidden_periods_stay_and_unknown_ref_is_tool_error():
    book = load(BookParser([year_axis("S", hidden=(0,))], [row("S", 2, "a", ["1", "2", "3"])]))
    assert len(book.row("r0").points) == 3
    for ref in ("r99999", "r-1", "x1", "", "r١"):
        with pytest.raises(ToolError) as error:
            book.row(ref)
        assert error.value.code == "unknown_ref"


def test_2500_rows_load():
    rows = [row("S", n, f"Статья {n}", ["1", "2", "3"]) for n in range(2, 2502)]
    assert len(load(BookParser([year_axis("S")], rows)).rows) == 2500


@pytest.mark.parametrize(
    ("status", "code"),
    [
        (404, "book_not_found"),
        (409, "book_not_ready"),
        (504, "parser_timeout"),
        (500, "parser_error"),
    ],
)
def test_parser_refusal_is_tool_error_and_not_cached(status, code):
    parser = simple()
    parser.error = ParserError(status, "x")
    with pytest.raises(ToolError) as error:
        load(parser)
    assert error.value.code == code and error.value.message
    parser.error = None
    assert load(parser).rows


@pytest.mark.parametrize(
    ("exc", "code"),
    [
        (httpx.ReadTimeout("t"), "parser_timeout"),
        (httpx.ConnectError("c"), "parser_unavailable"),
        (ValueError("not json"), "bad_book"),
    ],
)
def test_transport_and_shape_failures(exc, code, caplog):
    parser = simple()
    parser.error = exc
    caplog.set_level(logging.WARNING)
    with pytest.raises(ToolError) as error:
        load(parser)
    assert error.value.code == code
    assert f"reason={code}" in caplog.text


def test_cache_by_etag_at_most_four_books():
    parser = simple()

    async def run():
        first = await load_book(parser, "j")
        assert await load_book(parser, "j") is first
        parser.etag = '"v2"'
        assert await load_book(parser, "j") is not first
        for n in range(4):
            await load_book(parser, f"other{n}")
        before = parser.calls
        await load_book(parser, "j")
        assert parser.calls == before + 1

    asyncio.run(run())


def test_two_people_share_one_parse_and_cancel_does_not_break_the_other():
    parser = simple()
    parser.delay = 0.05

    async def run():
        first = asyncio.create_task(load_book(parser, "j"))
        second = asyncio.create_task(load_book(parser, "j"))
        await asyncio.sleep(0.01)
        first.cancel()
        book = await second
        assert book.rows and parser.calls == 1
        with pytest.raises(asyncio.CancelledError):
            await first

    asyncio.run(run())


def test_failed_shared_load_reaches_both_and_next_call_retries():
    parser = simple()
    parser.delay = 0.02
    broken = parser.context
    parser.context = {"axes": None, "blocks": "мусор"}

    async def run():
        results = await asyncio.gather(
            load_book(parser, "j"), load_book(parser, "j"), return_exceptions=True
        )
        assert [r.code for r in results] == ["bad_book", "bad_book"]
        parser.context = broken
        assert (await load_book(parser, "j")).rows

    asyncio.run(run())
