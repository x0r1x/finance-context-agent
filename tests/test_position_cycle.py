"""The checkpoint boundary is tested independently of the production FCB policy."""

from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx
import pytest
from langgraph.checkpoint.memory import InMemorySaver

from finance_context_agent.agent.adapters.analyst import visible
from finance_context_agent.agent.adapters.positions import PinnedBook, PositionBooks
from finance_context_agent.agent.domain import Open, Reply
from finance_context_agent.agent.loop import _Progress, run_analysis
from finance_context_agent.agent.memory.scenario import Conflict
from finance_context_agent.agent.tools.book import Book, Row
from tests.agent_cases import A, Books, command, initial, memory, restart, series
from tests.fakes import ScriptedModel
from tests.positions_cases import PIN, QUERY, document, opened, position
from tests.test_agent_loop import script, value
from tests.test_chat_engines import _app, _send


def test_redact_routing_in_nested_selections_changes_and_bindings():
    private = {"publication": ["p", "session", "b", "job", "v"],
               "position_id": "source-id", "binding_id": "binding"}
    expected = {"position_id": "source-id", "binding_id": "binding"}
    for key in ("shown_references", "hidden_references", "references", "scope"):
        assert visible({key: [private]}) == {key: [expected]}
    assert visible({"input": {"reference": private}}) == {"input": {"reference": expected}}
    assert visible({"publication": "variable"}) == {"publication": "variable"}
    assert private["publication"][1] == "session"


async def test_positions_cannot_fall_back_to_the_legacy_reader():
    books = Books(series([55]))
    memory = await initial(InMemorySaver(), books)
    ref = A.model_copy(update={"schema_version": "positions-1"})
    books.data[ref] = books.data[A]
    state = (await memory.history()).restore()
    request = command(state, "poison", Open(publication=ref, branch="another"))
    with pytest.raises(PermissionError, match="verifier"):
        await memory.preview(request)
    assert books.reads == [A]
    assert (await memory.history()).pending is None


async def test_pinned_catalogue_rejects_missing_measure_and_swapped_inputs():
    async def handler(request):
        return httpx.Response(200, headers=PIN, json=document([position()]))

    def unknown(*args):
        raise ValueError("unknown measure")

    async with opened(handler) as reader:
        def factory(source, readings):
            return SimpleNamespace(reader=source, readings=readings, project=unknown)

        rows = {QUERY: frozenset({("axis", 0)})}
        with pytest.raises(ValueError, match="no usable"):
            await PinnedBook.load(reader, rows, make_gate=factory)
        with pytest.raises(ValueError, match="inputs changed"):
            await PinnedBook.load(reader, rows, make_gate=lambda s, r: factory(s, ()))
        with pytest.raises(ValueError, match="missing expected slot"):
            await PinnedBook.load(reader, {QUERY: frozenset({("axis", 1)})}, make_gate=factory)


class Check:
    """Instrument the final verification boundary on the existing synthetic journal."""

    def __init__(self, book):
        self.book = book
        self.calls = []
        self.fail = True

    def require(self, ref, *, branch=None, book=None):
        assert ref == self.book.publication
        if book is not None and self.book != book:
            raise PermissionError("catalogue changed")
        return SimpleNamespace(facts=self.book.rows[0].facts)

    async def verify(self, report, journal, *, replay):
        self.calls.append(replay)
        if self.fail:
            raise ValueError("different position")
        return report


async def test_verify_before_commit_and_both_replay_paths(monkeypatch):
    facts = series([73], row="net", first=2034)
    books = Books(facts)
    saver = InMemorySaver()
    app, _ = _app("v2", saver)
    assert (await _send(app, job_id=A.job_id)).status_code == 200
    session = memory(app, books)
    state = (await session.history()).restore()
    start = command(state, "open", Open(publication=A, branch="base"))
    await session.preview(start)
    await session.commit(start, Reply(text=""), proposed=facts)
    book = Book(publication=A, rows=(Row(
        row_key="net", sheet="Прогноз", label="Выручка без НДС", facts=facts,
    ),))
    check = Check(book)
    original = await session.history()
    req = command(original.restore(), "request", question="Выручка без НДС за 2034?")
    monkeypatch.setattr(session, "_positions", lambda ref: check)
    altered = book.model_copy(update={
        "rows": (book.rows[0].model_copy(update={"label": "Budget"}),),
    })
    unused = ScriptedModel()
    with pytest.raises(PermissionError, match="catalogue"):
        await run_analysis(session, req, altered, unused)
    assert not unused.seen
    steps = (
        ("read_rows", {"row_keys": ["net"], "periods": ["2034"]}),
        ("plan_claims", {"claims": [{"key": "answer", "left": "s1"}]}),
        ("finish", {"drafts": [value("answer", "s1", 73000000)]}),
    )
    with pytest.raises(ValueError, match="different position"):
        await run_analysis(session, req, book, script(*steps))
    assert await session.history() == original
    check.fail = False
    saved = await run_analysis(session, req, book, script(*steps))
    again = restart(saver, books)
    monkeypatch.setattr(again, "_positions", lambda ref: check)
    assert await run_analysis(again, req, book, unused) == saved
    check.fail = True
    with pytest.raises(ValueError, match="different position"):
        await run_analysis(again, req, book, unused)
    with pytest.raises(ValueError, match="different position"):
        await again.commit_verified(
            req, plan=saved.verification.plan, book=book, citations={}, drafts=(), calculations=(),
        )
    with pytest.raises(Conflict, match="analytical verification"):
        await again.commit(req, Reply(text=""))
    async with again.analysis_turn() as turn:
        with pytest.raises(Conflict, match="analytical verification"):
            await turn.commit(req, Reply(text=""))
    assert check.calls == [False, False, True, True, True]
    assert not unused.seen
    assert (await again.history()).turns == (*original.turns, saved)


async def test_gate_cannot_simply_echo_the_unproven_report(monkeypatch):
    books = PositionBooks()
    report = SimpleNamespace(plan=SimpleNamespace(origin=SimpleNamespace(publication=A)))
    item = SimpleNamespace(gate=SimpleNamespace(verify=AsyncMock(return_value=report)), book=None)
    monkeypatch.setattr(books, "require", lambda ref: item)
    with pytest.raises(ValueError, match="position proof"):
        await books.verify(report, None, replay=False)


def test_same_name_on_another_sheet_and_new_bindings_are_progress():
    progress = _Progress()

    def page(sheet, *bindings):
        points = [{"position_id": "p1", "binding_id": key} for key in bindings]
        row = {"sheet": sheet, "row_key": "sales", "positions": points}
        return [{"rows": [row], "terms": ["sales"], "sheet": None}]

    assert not progress.stalled(page("План", "one"))
    assert not progress.stalled(page("Sales", "one"))
    assert not progress.stalled(page("Sales", "one", "two"))
    assert progress.stalled(page("Sales", "two", "one"))
