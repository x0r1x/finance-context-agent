"""Границы выбора строки и коэффициента."""
import pytest
from langgraph.checkpoint.memory import InMemorySaver

from finance_context_agent.clients.ranker import ModelError
from finance_context_agent.clients.registry import MemoryBookRegistry, owner_key
from finance_context_agent.graph import build_graph
from finance_context_agent.settings import Settings
from tests.fakes import FakeFas, FakeParser, ScriptedModel, catalog_row
from tests.test_agreeing_row_sources import QUERY, _setup
from tests.test_coefficient_rows import Choices, _book
from tests.test_graph import _graph, _turn
from tests.test_row_windows import WindowChoices


@pytest.mark.parametrize("router", [False, True])
@pytest.mark.parametrize("reverse", [False, True])
async def test_unique_year_axis_does_not_replace_another_scenario(router, reverse):
    parser, _, graph = _setup("agree", router, reverse)
    for row in parser.rows["job-1"]:
        row["label_path"] = ["Факт" if row["row_key"] == "a" else "Прогноз"]
    next(a for a in parser.axes if a["sheet"] == "Ledger")["periods"] = [
        {"period_key": "2021"},
    ]
    state = (await _turn(graph, QUERY)).values
    assert state["ask"]["kind"] == "row_place"
    assert not state["satisfactory"] and not state["citations"]


@pytest.mark.parametrize("mode", ["truncated", "complete"])
async def test_catalog_probe_only_rules_out_variants_on_exhausted_page(caplog, mode):
    parser = _book()
    rows = parser.rows["job-1"]
    parser.pages["job-1", "plx"] = {"rows": [rows[0]], "total": 12 if mode == "truncated" else 1}
    fas = FakeFas()
    with caplog.at_level("INFO"):
        answer = (await _turn(build_graph(parser, ScriptedModel(), InMemorySaver(),
                                         Settings(router_enabled=False), ranker=Choices(), fas=fas,
                                         registry=MemoryBookRegistry({
                                             owner_key("local", "local"): ["job-1"],
                                         })),
                              "PLX резерв за 2031?")).values
    if mode == "truncated":
        assert "coefficient probe skipped reason=no_variant_family" not in caplog.text
        assert answer["satisfactory"] and answer["citations"]
        assert any(call.get("q") == "plx" for call in parser.catalog_calls)
    else:
        assert "coefficient probe skipped reason=no_variant_family" in caplog.text


class BrokenWindow(WindowChoices):
    async def choose_many(self, state, questions):
        if "window_source" in questions:
            raise ModelError("503", status=503)
        return await super().choose_many(state, questions)


async def test_window_unavailable_is_explained_once():
    parser = FakeParser()
    parser.axes = [
        {"id": axis, "sheet": "Груз", "grain": "quarter",
         "periods": [{"period_key": key} for key in ("2028Q1", "2028Q2")]}
        for axis in ("periods", "cumulative")
    ]
    parser.rows["job-1"] = [
        catalog_row("one", "Отгрузки", sheet="Груз", axis=["periods"], kind="fact"),
        catalog_row("two", "Отгрузки", sheet="Груз", axis=["cumulative"], kind="fact"),
    ]
    graph = _graph(
        parser, ScriptedModel(), BrokenWindow("broken"), Settings(router_enabled=False),
    )
    state = (await _turn(graph, "Отгрузки за первое полугодие 2028?")).values
    assert "clm_unavailable:row_window" in state["gaps"]
    assert state["draft"].casefold().count("сервис выбора") == 1
    assert not state["satisfactory"] and not state["citations"]
