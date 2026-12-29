"""Controlled publication reader for the internal agent contract, not a live FCB selector."""

from decimal import Decimal

from finance_context_agent.agent.domain import (
    Change,
    Fact,
    Open,
    Position,
    Publication,
    Reply,
    Request,
)
from finance_context_agent.agent.memory.checkpoint import ScenarioMemory, Scope
from finance_context_agent.agent.memory.history import Journal
from finance_context_agent.session import dialog_key
from finance_context_agent.turn import run_config
from tests.test_api import THREAD
from tests.test_chat_engines import _app, _send

OWNER = Scope(client="local", user_id="local", thread=THREAD, job_id="book")
A = Publication(
    publisher="one", publication_id="1", file_id="file", job_id="book", schema_version="1",
)
B = A.model_copy(update={"publisher": "two"})


def series(
    values, *, row="EBITDA", sheet="Прогноз", unit="RUB",
    first=2027, col="B", number=8,
):
    return tuple(
        Fact(
            source=Position(
                sheet=sheet, cell=f"{chr(ord(col) + offset)}{number}",
                row_key=row, period=str(first + offset), unit=unit, scale=1_000_000,
                axis="year", basis="forecast", owner=f"{sheet}|table",
            ),
            value=value,
        )
        for offset, value in enumerate(values)
    )


def change(fact, amount, *, operation="add"):
    after = Decimal(amount) if operation == "set" else fact.value + Decimal(amount)
    return Change(
        source=fact.source, before=fact.value, amount=amount, operation=operation, after=after,
    )


def command(state, key, action=None, question="Вопрос"):
    return Request(
        key=key, parent=state.active, expected_revision=state.revision,
        question=question, action=action,
    )


class Books:
    def __init__(self, facts):
        self.data = {A: facts}
        self.reads = []
        self.denied = set()
        self.actual = None
        self.now = 100
        self.graph = None

    async def allowed(self, scope, ref):
        return scope == OWNER and ref in self.data and ref not in self.denied

    async def read(self, scope, ref):
        key = dialog_key(scope.client, scope.user_id, scope.thread)
        snapshot = await self.graph.aget_state(run_config("v2_" + key))
        pending = Journal.read(snapshot.values["journal"]).pending
        assert pending.request.action.publication == ref
        self.reads.append(ref)
        return self.actual or ref, self.data[ref]


def memory(app, books, scope=OWNER):
    state = app.state
    books.graph = state.v2_graph
    return ScenarioMemory(
        scope, graph=state.v2_graph, lock=state.lock, settings=state.settings, reader=books,
        clock=lambda: books.now,
    )


async def initial(saver, books):
    app, _ = _app("v2", saver)
    assert (await _send(app, job_id=OWNER.job_id)).status_code == 200
    session = memory(app, books)
    req = command((await session.history()).restore(), "open", Open(publication=A, branch="Base"))
    facts = await session.preview(req)
    await session.commit(req, Reply(text="База"), proposed=facts)
    return session


def restart(saver, books):
    app, _ = _app("legacy", saver)
    return memory(app, books)
