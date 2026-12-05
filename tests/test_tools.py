import logging

import pytest

from finance_context_agent.clients.parser import ParserError
from finance_context_agent.clients.registry import MemoryBookRegistry, owner_key
from finance_context_agent.settings import Settings
from finance_context_agent.tools import find_own_book, run_tool
from tests.axes import real_axes
from tests.fakes import FakeParser, catalog_row, observation, page, year_axes

OWNER = owner_key("local", "local")


@pytest.mark.asyncio
async def test_search_falls_back_to_words_in_loaded_labels() -> None:
    parser = FakeParser()
    parser.rows["job-1"] = [catalog_row("row-dscr", "Average DSCR")]
    found = await run_tool(
        "search_rows",
        {"query": "DSCR"},
        parser=parser,
        registry=MemoryBookRegistry(),
        owner=OWNER,
        job_id="job-1",
        evidence=[],
        settings=Settings(_env_file=None),
    )
    rows = found["result"]["rows"]
    assert rows[0]["row_key"] == "row-dscr"
    assert "value" not in rows[0]
    assert "такой строки нет" not in str(found["result"]).casefold()


@pytest.mark.asyncio
async def test_empty_search_says_it_did_not_find_a_row() -> None:
    parser = FakeParser()
    found = await run_tool(
        "search_rows",
        {"query": "неттакой"},
        parser=parser,
        registry=MemoryBookRegistry(),
        owner=OWNER,
        job_id="job-1",
        evidence=[],
        settings=Settings(_env_file=None),
    )
    assert found["result"] == {"rows": [], "note": "не нашёл"}


@pytest.mark.asyncio
async def test_open_book_returns_both_names() -> None:
    parser = FakeParser()
    parser.jobs = [
        {"job_id": "a", "source_filename": "packt-project-finance.xlsx"},
        {"job_id": "b", "source_filename": "rvi-project-finance.xlsx"},
    ]
    found = await run_tool(
        "open_book",
        {"filename": "project-finance"},
        parser=parser,
        registry=MemoryBookRegistry({OWNER: ["a", "b"]}),
        owner=OWNER,
        job_id="",
        evidence=[],
        settings=Settings(_env_file=None),
    )
    assert found["result"]["matches"] == [
        "packt-project-finance.xlsx",
        "rvi-project-finance.xlsx",
    ]
    assert "job_id" not in found


@pytest.mark.asyncio
async def test_read_cells_resolves_the_first_operating_year() -> None:
    from finance_context_agent.anchors import build_anchors, choose_anchor
    from finance_context_agent.clients.ranker import Margins
    from tests.fakes import FakeRanker

    parser = FakeParser()
    parser.axes = real_axes("packt")
    parser.pages[("job-1", "ebitda")] = page([catalog_row("row", "EBITDA")])
    parser.observations[("job-1", "row")] = [
        observation("row", "Y5", "0", "C1", status="zero_explicit", label="EBITDA")
    ]
    anchors = build_anchors(parser.axes)
    key = f"a{[a.id for a in anchors].index('flag_first:operation') + 1}"
    ranker = FakeRanker().push_answers({"anchor": (key, {key: 0.9, "none": 0.05})})
    margins = Margins(pick_floor=0.55, pick_gap=0.15, menu_floor=0.25, menu_cap=8)

    async def chooser(phrase, options):
        return await choose_anchor(ranker, phrase, options, margins)

    found = await run_tool(
        "read_cells",
        {"row_keys": ["row"], "periods": ["первый операционный год"]},
        parser=parser,
        registry=MemoryBookRegistry(),
        owner=OWNER,
        job_id="job-1",
        evidence=[],
        settings=Settings(_env_file=None),
        anchor_chooser=chooser,
    )
    rows = found["observations"]
    assert rows[0]["period_id"] == "Y5"
    assert rows[0]["value_status"] == "zero_explicit"


@pytest.mark.asyncio
async def test_empty_periods_do_not_read_every_year() -> None:
    parser = FakeParser()
    parser.axes = [
        {"id": "forecast", "periods": [{"period_key": "Y1"}, {"period_key": "Y2"}]}
    ]
    parser.observations[("job-1", "row")] = [
        observation("row", "Y1", "10", "C1"),
        observation("row", "Y2", "12", "C2"),
        observation("row", "value", "99", "C0"),
    ]
    settings = Settings(_env_file=None)
    empty = await run_tool(
        "read_cells",
        {"row_keys": ["row"], "periods": []},
        parser=parser,
        registry=MemoryBookRegistry(),
        owner=OWNER,
        job_id="job-1",
        evidence=[],
        settings=settings,
    )
    assert empty["observations"] == []
    assert parser.observation_calls == []
    named = await run_tool(
        "read_cells",
        {"row_keys": ["row"], "periods": ["Y2"]},
        parser=parser,
        registry=MemoryBookRegistry(),
        owner=OWNER,
        job_id="job-1",
        evidence=[],
        settings=settings,
    )
    assert [row["period_id"] for row in named["observations"]] == ["Y2"]
    assert parser.observation_calls[-1]["period_ids"] == ["Y2"]
    bare = FakeParser()
    bare.observations[("job-1", "row")] = [
        observation("row", "Y5", "10", "C5"),
        observation("row", "Y10", "20", "C10"),
    ]
    one = await run_tool(
        "read_cells",
        {"row_keys": ["row"], "periods": ["Y5"]},
        parser=bare,
        registry=MemoryBookRegistry(),
        owner=OWNER,
        job_id="job-1",
        evidence=[],
        settings=settings,
    )
    assert [row["period_id"] for row in one["observations"]] == ["Y5"]
    assert bare.observation_calls[-1]["period_ids"] == ["Y5"]
    phrase = await run_tool(
        "read_cells",
        {"row_keys": ["row"], "periods": ["первый операционный год"]},
        parser=parser,
        registry=MemoryBookRegistry(),
        owner=OWNER,
        job_id="job-1",
        evidence=[],
        settings=settings,
    )
    assert phrase["result"]["observations"] == []
    assert phrase["result"]["unresolved_periods"] == ["первый операционный год"]
    assert len(parser.observation_calls) == 1


@pytest.mark.asyncio
async def test_calculate_refuses_a_cell_that_was_not_read() -> None:
    found = await run_tool(
        "calculate",
        {"expression": "a/b", "bindings": {"a": {"row_key": "a", "period_id": "Y1"}}},
        parser=FakeParser(),
        registry=MemoryBookRegistry(),
        owner=OWNER,
        job_id="job-1",
        evidence=[],
        settings=Settings(_env_file=None),
    )
    assert found["result"]["ok"] is False
    assert "calculation" not in found


@pytest.mark.asyncio
async def test_book_brief_keeps_raw_endpoints() -> None:
    parser = FakeParser()
    parser.context = {
        "meta": {"source_filename": "book.xlsx"},
        "graph": {"artifact": "graph.json"},
        "blocks": [
            {
                "rows": [
                    {"label": "Uses", "kind": "abstract", "disposition": "header"},
                    {
                        "label": "Debt",
                        "kind": "fact",
                        "disposition": "mapped",
                        "concept_id": "secret",
                        "numeric_summary": {"first": "2", "last": "2", "n": 1},
                    },
                    {
                        "label": "Spare",
                        "kind": "helper",
                        "disposition": "excluded",
                        "numeric_summary": {"first": "99", "last": "99"},
                    },
                ]
            }
        ],
    }
    found = await run_tool(
        "book_brief",
        {},
        parser=parser,
        registry=MemoryBookRegistry(),
        owner=OWNER,
        job_id="job-1",
        evidence=[],
        settings=Settings(_env_file=None),
    )
    text = str(found["result"])
    assert "graph.json" not in text
    assert "secret" not in text
    assert "Spare" not in text
    assert found["result"]["sections"][0]["rows"][0]["first"] == "2"
    assert "2" in found["brief_values"]


@pytest.mark.asyncio
async def test_book_brief_keeps_a_fact_without_a_mapped_disposition() -> None:
    parser = FakeParser()
    parser.context = {
        "blocks": [
            {
                "rows": [
                    {"label": "CAPEX", "kind": "abstract", "disposition": None},
                    {
                        "label": "EBITDA",
                        "kind": "fact",
                        "disposition": None,
                        "numeric_summary": {"first": "10", "last": "12", "n": 2},
                    },
                    {
                        "label": "Helper",
                        "kind": "helper",
                        "disposition": None,
                        "numeric_summary": {"first": "99", "last": "99"},
                    },
                    {
                        "label": "Spare",
                        "kind": "fact",
                        "disposition": "excluded",
                        "numeric_summary": {"first": "7", "last": "7"},
                    },
                ]
            }
        ]
    }
    found = await run_tool(
        "book_brief",
        {},
        parser=parser,
        registry=MemoryBookRegistry(),
        owner=OWNER,
        job_id="job-1",
        evidence=[],
        settings=Settings(_env_file=None),
    )
    text = str(found["result"])
    assert "EBITDA" in text
    assert "10" in text
    assert "Helper" not in text
    assert "99" not in text
    assert "Spare" not in text
    assert found["result"]["sections"][0]["heading"] == "CAPEX"
    assert found["result"]["sections"][0]["rows"][0]["first"] == "10"
    assert "10" in found["brief_values"]


@pytest.mark.asyncio
async def test_book_brief_shows_a_percent_stored_beside_the_periods() -> None:
    parser = FakeParser()
    parser.context = {
        "blocks": [
            {
                "rows": [
                    {
                        "label": "Project IRR",
                        "kind": "fact",
                        "disposition": None,
                        "cells": [
                            {"role": "unit", "cached_value": "%"},
                            {"role": "value", "cached_value": "0.17974705561048743"},
                        ],
                    },
                    {
                        "label": "Duration",
                        "kind": "fact",
                        "disposition": None,
                        "cells": [
                            {"role": "unit", "cached_value": "years"},
                            {"role": "value", "cached_value": "4"},
                        ],
                    },
                ]
            }
        ]
    }
    found = await run_tool(
        "book_brief",
        {},
        parser=parser,
        registry=MemoryBookRegistry(),
        owner=OWNER,
        job_id="job-1",
        evidence=[],
        settings=Settings(_env_file=None),
    )
    irr = found["result"]["sections"][0]["rows"][0]
    duration = found["result"]["sections"][0]["rows"][1]
    assert irr["first"] == irr["last"] == irr["minimum"] == irr["maximum"] == "17.97%"
    assert irr["n"] == 1
    assert irr["constant"] is True
    assert irr["unit"] == "%"
    assert duration["first"] == "4"
    assert "%" not in duration["first"]
    assert "17.97%" in found["brief_values"]


@pytest.mark.asyncio
async def test_book_brief_ignores_a_summary_that_has_no_endpoint() -> None:
    parser = FakeParser()
    parser.context = {
        "blocks": [
            {
                "rows": [
                    {
                        "label": "Project IRR",
                        "kind": "fact",
                        "disposition": None,
                        "numeric_summary": {"n": 5, "first": None, "last": None},
                        "cells": [
                            {"role": "unit", "cached_value": "%"},
                            {"role": "value", "cached_value": "0.17974705561048743"},
                        ],
                    }
                ]
            }
        ]
    }
    found = await run_tool(
        "book_brief",
        {},
        parser=parser,
        registry=MemoryBookRegistry(),
        owner=OWNER,
        job_id="job-1",
        evidence=[],
        settings=Settings(_env_file=None),
    )
    irr = found["result"]["sections"][0]["rows"][0]
    assert irr["first"] == irr["last"] == irr["minimum"] == irr["maximum"] == "17.97%"
    assert irr["n"] == 1
    assert "17.97%" in found["brief_values"]


@pytest.mark.asyncio
async def test_data_quality_names_the_exclusion_and_the_warning() -> None:
    parser = FakeParser()
    parser.context = {
        "warnings": ["cache gap"],
        "workbook": {"formula_count": 10, "missing_cached_values": 2},
        "mapping_stats": {"mapped": 1},
        "blocks": [
            {
                "rows": [
                    {"label": "Spare", "disposition": "excluded"},
                    {"label": "Check row", "article_role": "check", "disposition": "mapped"},
                ]
            }
        ],
    }
    found = await run_tool(
        "data_quality",
        {},
        parser=parser,
        registry=MemoryBookRegistry(),
        owner=OWNER,
        job_id="job-1",
        evidence=[],
        settings=Settings(_env_file=None),
    )
    assert found["result"]["warnings"] == ["cache gap"]
    assert found["result"]["excluded"] == ["Spare"]
    assert found["result"]["checks"] == ["Check row"]


def _shelf() -> FakeParser:
    """Парсер с тремя джобами: две готовые, одна ещё собирается."""
    parser = FakeParser()
    parser.jobs = [
        {"job_id": "a", "source_filename": "alpha.xlsx"},
        {"job_id": "b", "source_filename": "beta.xlsx"},
        {"job_id": "c", "source_filename": "gamma.xlsx"},
    ]
    return parser


@pytest.mark.asyncio
async def test_list_books_shows_only_own_books_in_registry_order() -> None:
    parser = _shelf()
    registry = MemoryBookRegistry({OWNER: ["c", "a"], "openwebui:u2": ["b"]})
    found = await run_tool(
        "list_books",
        {},
        parser=parser,
        registry=registry,
        owner=OWNER,
        job_id="",
        evidence=[],
        settings=Settings(_env_file=None),
    )
    assert [item["job_id"] for item in found["result"]["books"]] == ["c", "a"]


@pytest.mark.asyncio
async def test_list_books_skips_registered_jobs_the_parser_has_not_finished() -> None:
    parser = _shelf()
    parser.jobs = [job for job in parser.jobs if job["job_id"] != "b"]
    registry = MemoryBookRegistry({OWNER: ["b", "a"]})
    found = await run_tool(
        "list_books",
        {},
        parser=parser,
        registry=registry,
        owner=OWNER,
        job_id="",
        evidence=[],
        settings=Settings(_env_file=None),
    )
    assert [item["job_id"] for item in found["result"]["books"]] == ["a"]
    assert parser.list_calls == [{"status": "succeeded", "q": None}]


@pytest.mark.asyncio
async def test_open_book_ignores_another_owners_book() -> None:
    parser = _shelf()
    registry = MemoryBookRegistry({"openwebui:u2": ["b"]})
    found = await run_tool(
        "open_book",
        {"filename": "beta.xlsx"},
        parser=parser,
        registry=registry,
        owner=OWNER,
        job_id="",
        evidence=[],
        settings=Settings(_env_file=None),
    )
    assert found["result"] == {"matches": []}
    assert "job_id" not in found


@pytest.mark.asyncio
async def test_open_book_lifts_the_book_in_the_registry() -> None:
    parser = _shelf()
    parser.summary = {"sheets": []}
    parser.axes = year_axes()
    registry = MemoryBookRegistry({OWNER: ["b", "a"]})
    found = await run_tool(
        "open_book",
        {"filename": "alpha.xlsx"},
        parser=parser,
        registry=registry,
        owner=OWNER,
        job_id="",
        evidence=[],
        settings=Settings(_env_file=None),
    )
    assert found["job_id"] == "a"
    assert await registry.jobs(OWNER) == ["a", "b"]


def _building_shelf() -> FakeParser:
    parser = FakeParser()
    parser.jobs = [
        {"job_id": "a", "source_filename": "alpha.xlsx"},
        {"job_id": "r", "source_filename": "run.xlsx", "status": "running"},
        {"job_id": "q", "source_filename": "queue.xlsx", "status": "queued"},
        {"job_id": "f", "source_filename": "broken.xlsx", "status": "failed"},
        {"job_id": "d1", "source_filename": "same.xlsx", "status": "running"},
        {"job_id": "d2", "source_filename": "same.xlsx"},
    ]
    return parser


async def _open_named(parser: FakeParser, registry: MemoryBookRegistry, filename: str) -> dict:
    return await run_tool(
        "open_book",
        {"filename": filename},
        parser=parser,
        registry=registry,
        owner=OWNER,
        job_id="",
        evidence=[],
        settings=Settings(_env_file=None),
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("name", ["run.xlsx", "queue.xlsx"])
async def test_open_book_of_an_own_book_that_is_still_building_is_not_ready(name: str) -> None:
    registry = MemoryBookRegistry({OWNER: ["a", "r", "q"]})
    found = await _open_named(_building_shelf(), registry, name)
    assert found == {"result": {"error": "report_not_ready", "text": "Книга ещё собирается."}}


@pytest.mark.asyncio
async def test_open_book_of_another_owners_building_book_is_not_found() -> None:
    registry = MemoryBookRegistry({OWNER: ["a"], "openwebui:u2": ["r"]})
    found = await _open_named(_building_shelf(), registry, "run.xlsx")
    assert found["result"] == {"matches": []}


@pytest.mark.asyncio
async def test_open_book_of_a_failed_book_is_not_found() -> None:
    registry = MemoryBookRegistry({OWNER: ["f"]})
    found = await _open_named(_building_shelf(), registry, "broken.xlsx")
    assert found["result"] == {"matches": []}


@pytest.mark.asyncio
@pytest.mark.parametrize("status", [None, "needs_input"])
async def test_open_book_of_a_book_with_another_status_is_not_called_building(status) -> None:
    # «В работе» — только queued и running, как у самого парсера; иное не выдаём за сборку.
    parser = FakeParser()
    parser.jobs = [{"job_id": "x", "source_filename": "odd.xlsx", "status": status}]
    registry = MemoryBookRegistry({OWNER: ["x"]})
    found = await _open_named(parser, registry, "odd.xlsx")
    assert found["result"] == {"matches": []}


@pytest.mark.asyncio
async def test_open_book_prefers_the_ready_book_over_a_building_one_of_the_same_name() -> None:
    parser = _building_shelf()
    parser.summary = {"sheets": []}
    parser.axes = year_axes()
    registry = MemoryBookRegistry({OWNER: ["d1", "d2"]})
    found = await _open_named(parser, registry, "same.xlsx")
    assert found["job_id"] == "d2"


@pytest.mark.asyncio
async def test_find_own_book_has_no_side_effects() -> None:
    registry = MemoryBookRegistry({OWNER: ["a", "r"]})
    found = await find_own_book(_building_shelf(), registry, OWNER, "alpha.xlsx")
    assert found["hits"] == [{"job_id": "a", "source_filename": "alpha.xlsx"}]
    assert await registry.jobs(OWNER) == ["a", "r"]


@pytest.mark.asyncio
async def test_a_parser_failure_with_an_empty_code_is_an_error_outcome(
    caplog: pytest.LogCaptureFixture,
) -> None:
    # 503 {"error": ""}: признак сбоя — статус, а не непустой код.
    parser = FakeParser()
    parser.error = ParserError(503, "")
    with caplog.at_level(logging.WARNING):
        outcome = await run_tool(
            "book_brief",
            {},
            parser=parser,
            registry=MemoryBookRegistry(),
            owner=OWNER,
            job_id="job-1",
            evidence=[],
            settings=Settings(),
        )
    assert outcome["result"] == {"error": "", "status": 503}
    assert "status=503 code=-" in caplog.text
