"""Current FCB responses are previews. No synthetic pin and no implicit unit."""

from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from finance_context_agent.agent.adapters.fcb import CurrentWorkbook
from finance_context_agent.agent.memory.checkpoint import Scope
from finance_context_agent.agent.tools.range import Cell, Slice, read_range
from finance_context_agent.clients.registry import MemoryBookRegistry

SCOPE = Scope(client="client", user_id="owner", thread="abc", job_id="demo")
KEY = "ДДС|7|years"


def preview():
    raw = {
        "schema_version": "catalog-2", "offset": 0, "total": 2, "limit": 1,
        "axes": [{"id": "years", "sheet": "ДДС", "periods": [{"period_key": "2028"}]}],
        "rows": [{"row_key": KEY, "sheet": "ДДС", "label": "Остаток ДС",
                  "label_path": ["Касса, млн руб."], "axis_ids": ["years"]}],
    }
    cell = {
        "source": {"sheet": "ДДС", "cell": "C7"}, "row_key": KEY, "label": "Остаток ДС",
        "period_id": "2028", "value": "51", "value_status": "cached",
        "scale_factor": None, "normalized_value": "51000000",
        "unit": {"kind": None, "currency": None, "scale": None}, "formula": {"text": None},
        "timeline": {"axis_id": "years"},
    }
    client = SimpleNamespace(
        search_rows=AsyncMock(return_value=raw),
        get_observations=AsyncMock(return_value={
            "schema_version": "observation-2", "truncated": False, "observations": [cell],
        }),
        trace=AsyncMock(return_value={
            "origin": "ДДС!C7", "direction": "precedents", "depth": 2, "stopped": "complete",
            "nodes": [{"node_id": "ДДС!C7", "sheet": "ДДС", "addr": "C7", "depth": 0}],
            "edges": [{"source": "ДДС!C7", "target": "block", "members_shown": 2,
                       "members_total": 3}],
        }),
    )
    registry = MemoryBookRegistry({"client:owner": ["demo"]})
    return CurrentWorkbook(client, registry, SCOPE), client, cell


async def test_read_single_response_never_upgrades_a_hint_or_a_job_to_proof():
    current, client, _ = preview()
    book = await current.catalog(limit=1)
    assert book.publication is None and set(book.gaps) >= {
        "unbound publication", "catalog truncated",
    }
    row, = book.rows
    assert row.path == ("Касса, млн руб.",) and row.periods == ("2028",)
    assert not row.facts
    page = await current.observations(row, periods=("2028",))
    item, = page.cells
    assert item.value == "51" and item.scale_factor is None and item.currency is None
    assert "unbound publication" in page.gaps and "measure unresolved" in page.gaps
    grid = read_range(page, "B6:D7")
    assert [c.address for c in grid.cells] == ["B6", "C6", "D6", "B7", "C7", "D7"]
    assert grid.cells[4] == item and grid.cells[0].status == "unknown"
    assert "unobserved cells" in grid.gaps
    client.trace.assert_not_awaited()
    assert client.search_rows.await_count == client.get_observations.await_count == 1


async def test_optional_timeline_and_missing_cache_are_not_reconstructed():
    current, client, raw = preview()
    row, = (await current.catalog(limit=1)).rows
    del raw["timeline"]
    raw["value"] = None
    raw["formula"]["text"] = "=SUM(B2:B9)"
    raw["value_status"] = "empty"
    client.get_observations.return_value["truncated"] = True
    page = await current.observations(row)
    cell, = page.cells
    assert cell.period_id == "2028" and cell.value is None and cell.axis_id is None
    assert {"observations truncated", "missing timeline", "missing formula cache"} <= set(page.gaps)


async def test_trace_preserves_partial_edges_even_when_server_reports_complete():
    current, client, _ = preview()
    graph = await current.trace("ДДС!C7")
    assert graph.edges[0].members_total == 3 and graph.nodes[0].addr == "C7"
    assert set(graph.gaps) >= {"unbound publication", "range members omitted"}
    client.trace.return_value["origin"] = "ДДС!B7"
    with pytest.raises(ValueError):
        await current.trace("ДДС!C7")


async def test_empty_graph_never_proves_an_input_or_an_empty_physical_cell():
    current, client, _ = preview()
    client.trace.return_value.update(nodes=[], edges=[])
    graph = await current.trace("ДДС!C7")
    assert {"missing trace root", "no reported dependencies"} <= set(graph.gaps)
    client.trace.return_value.update(stopped="depth")
    assert "trace stopped: depth" in (await current.trace("ДДС!C7")).gaps


def test_address_boundary_and_duplicate_positions():
    cell = Cell(address="AA9", status="cached", value="0")
    page = Slice(sheet="Sales", cells=(cell,), gaps=())
    view = read_range(page, "Z9:AB9")
    assert [c.address for c in view.cells] == ["Z9", "AA9", "AB9"]
    assert view.cells[1].value == "0" and view.cells[2].status == "unknown"
    with pytest.raises(ValueError, match="ambiguous"):
        read_range(page.model_copy(update={"cells": (cell, cell)}), "AA9")


async def test_revocation_before_and_during_read():
    _, client, _ = preview()
    registry = SimpleNamespace(jobs=AsyncMock(side_effect=[[], ["demo"], []]))
    current = CurrentWorkbook(client, registry, SCOPE)
    with pytest.raises(PermissionError):
        await current.catalog(limit=1)
    client.search_rows.assert_not_awaited()
    with pytest.raises(PermissionError):
        await current.catalog(limit=1)
    assert client.search_rows.await_count == 1


@pytest.mark.parametrize(("field", "wrong"), [
    ("row_key", "other"), ("label", "Не остаток ДС"), ("period_id", "2029"),
    ("source", {"sheet": "Other", "cell": "C7"}),
])
async def test_wrong_identity_even_when_number_matches(field, wrong):
    current, _, raw = preview()
    row, = (await current.catalog(limit=1)).rows
    raw[field] = wrong
    with pytest.raises(ValueError):
        await current.observations(row, periods=("2028",))


def test_rectangle_covers_thirty_positions_without_filling_holes():
    page = Slice(sheet="Cash", cells=(
        Cell(address="B3", status="text", value="Revenue"),
        Cell(address="B4", status="empty"),
        Cell(address="C5", status="zero_explicit", value="0"),
        Cell(address="D6", status="empty", formula="=1+1"),
        Cell(address="E7", status="error", value="#REF!"),
        Cell(address="F8", status="not_applicable", value="-"),
    ), gaps=("partial",))
    grid = read_range(page, "b3:f8")
    assert len(grid.cells) == 30
    assert [grid.cells[i].status for i in (0, 5, 11, 17, 23, 29)] == [
        "text", "empty", "zero_explicit", "empty", "error", "not_applicable",
    ]
    assert grid.cells[17].formula == "=1+1" and grid.cells[17].value is None
    assert sum(c.status == "unknown" for c in grid.cells) == 24
    assert "partial" in grid.gaps
    assert read_range(page, "C5").cells[0].value == "0"


@pytest.mark.parametrize("area", ["A0", "XFE1", "F8:B3", "A1:XFD1048576", "A1:1", "A3!B8"])
def test_invalid_or_excessive_area_is_rejected_before_allocation(area):
    with pytest.raises(ValueError):
        read_range(Slice(sheet="Cash", cells=(), gaps=("partial",)), area)
