"""Book selection in the planner context is a hint, never an access grant or a snapshot."""

from unittest.mock import AsyncMock

import pytest
from langgraph.checkpoint.memory import MemorySaver

from finance_context_agent.v2.prompts import SYSTEM
from tests.test_v2_engine import Gateway
from tests.test_v2_scope_dialogue import (
    HIGH,
    OPEN,
    Annual,
    application,
    finish,
    focus,
    previous,
    read,
    reduce,
    send,
)
from tests.test_v2_task_scope import action


@pytest.mark.parametrize("wire", ["native", "json"])
async def test_selected_book_on_first_turn_and_saved_series_on_followup(wire):
    parser = Annual(reverse=True)
    parser.get_summary = AsyncMock(wraps=parser.get_summary)
    done = finish(wire, [])
    find, series = read(wire)

    def start(messages):
        assert focus(messages)["open_book"]
        assert "Книга уже выбрана" in focus(messages)["instructions"]
        assert "пропусти list_books и open_book" in messages[0]["content"]
        assert "Начни с доступной книги или list_books" not in messages[0]["content"]
        parser.get_summary.assert_not_awaited()
        return find

    model = Gateway([start, series, done, reduce(wire, "max"), done])
    app = application(parser, model, MemorySaver(), wire)
    app.state.registry.jobs = AsyncMock(return_value=["b1"])
    first = await send(app, OPEN, "first")
    assert first["satisfactory"] and len(first["citations"]) == 5
    again = await send(app, HIGH, "next", job=None)
    assert again["satisfactory"] and focus(model.history[3])["scopes"]
    assert {(c["job_id"], c["snapshot"]) for c in again["citations"]} == {("b1", parser.etag)}
    assert any(
        (c["cell"], c["period_id"], c["value"]) == ("Y27", "2024", "120")
        for c in again["citations"]
    )


@pytest.mark.parametrize("wire", ["native", "json"])
async def test_explicit_switch_marks_current_book_and_keeps_overview(wire):
    class Named(Annual):
        async def get_summary(self, job):
            summary, tag = await super().get_summary(job)
            return {**summary, "source_name": {"b1": "West.xlsx", "b2": "Восток.xlsx"}[job]}, tag

    def switch(messages):
        books = previous(messages)["data"]
        assert [b["name"] for b in books if b.get("selected")] == ["Восток.xlsx"]
        [other] = [b for b in books if b["name"] == "West.xlsx"]
        return action(wire, "open_book", {"book_ref": other["book_ref"]}, "switch")

    done = finish(wire, [])
    model = Gateway([*read(wire), done, action(wire, "list_books", {}, "list"), switch, done])
    app = application(Named(), model, MemorySaver(), wire)
    assert (await send(app, OPEN, "first", job="b2"))["satisfactory"]
    change = await send(app, "Open West.xlsx", "switch", job=None)
    assert change["satisfactory"] and "West.xlsx" in change["choices"][0]["message"]["content"]
    model.replies.extend([action(wire, "book_overview", {}, "overview"), done])
    overview = await send(app, "Какие листы в книге?", "overview", job=None)
    assert overview["satisfactory"] and {c["job_id"] for c in overview["citations"]} == {"b1"}
    assert not focus(model.history[-1])["scopes"]


@pytest.mark.parametrize("wire", ["native", "json"])
@pytest.mark.parametrize("profile,job", [("refs", "b1"), ("scope", None)])
async def test_default_profile_and_unselected_book_keep_discovery(wire, profile, job):
    results = []
    model = Gateway([action(wire, "list_books", {}, "list"), finish(wire, results)])
    app = application(Annual(), model, MemorySaver(), wire, profile)
    app.state.registry.jobs = AsyncMock(return_value=["b1"])
    assert (await send(app, "Какие книги доступны?", "list", job=job))["satisfactory"]
    assert model.history[0][0]["content"].startswith(SYSTEM)
    assert focus(model.history[0])["open_book"] == bool(job)
    assert set(results[0]["data"][0]) == {"name", "book_ref"}


@pytest.mark.parametrize("wire", ["native", "json"])
@pytest.mark.parametrize("change", ["permission", "publication"])
async def test_book_selected_at_planning_does_not_bypass_rechecks(wire, change):
    parser = Annual()

    def inspect(messages):
        assert focus(messages)["open_book"]
        if change == "permission":
            app.state.registry.jobs = AsyncMock(return_value=[])
        else:
            parser.mutate = True
        return action(wire, "book_overview", {}, "overview")

    results = []
    model = Gateway([inspect, finish(wire, results)])
    app = application(parser, model, MemorySaver(), wire)
    result = await send(app, "Покажи структуру книги", "overview")
    assert not result["satisfactory"] and not result["citations"]
    if change == "permission":
        assert "v2:book_not_available" in result["gaps"] and not parser.lookups
    else:
        assert results[0]["status"] == "unavailable" and not results[0]["fact_refs"]
