from decimal import Decimal

import pytest
from langgraph.checkpoint.memory import InMemorySaver

from finance_context_agent.agent.analysis import calculate_for_turn
from finance_context_agent.agent.domain import Amend, Open, Reply
from finance_context_agent.agent.memory.checkpoint import ScenarioMemory
from finance_context_agent.agent.memory.scenario import Conflict
from finance_context_agent.agent.reading import Page, PagedReader
from finance_context_agent.agent.tools.book import Book, Row, find_rows, rank_rows, read_rows
from tests.agent_cases import OWNER, A, B, change, command, series
from tests.test_agent_reading import Source
from tests.test_chat_engines import _app, _send


def restore(saver, source):
    app, _ = _app("legacy", saver)
    return ScenarioMemory(
        OWNER, graph=app.state.v2_graph, lock=app.state.lock, settings=app.state.settings,
        reader=PagedReader(source),
    )


async def test_find_compute_commit_and_recover_exact_operands_on_the_selected_branch():
    saver = InMemorySaver()
    app, _ = _app("v2", saver)
    assert (await _send(app, job_id=OWNER.job_id)).status_code == 200
    cash = series([147, 147], first=2027, row="cash", col="E", number=9)
    debt = series([99, 105], first=2027, row="service", col="E", number=10)
    source = Source(
        Page(scope=OWNER, publication=A, offset=0, total=4, facts=cash),
        Page(scope=OWNER, publication=A, offset=2, total=4, facts=debt),
    )
    session = restore(saver, source)
    start = (await session.history()).restore()
    opening = command(start, "book", Open(publication=A, branch="Base"))
    points = await session.preview(opening)
    await session.commit(opening, Reply(text="Base"), proposed=points)
    book = Book(publication=A, rows=(
        Row(sheet="Прогноз", label="Доступный поток", row_key="cash", facts=cash),
        Row(sheet="Прогноз", label="Debt service", row_key="service", facts=debt),
    ))
    state = (await session.history()).restore()
    old_version = state.active
    branch = Amend(changes=(change(cash[0], 2),), new_branch="Уточнение")
    await session.commit(command(state, "edit", branch), Reply(text="Готово"),
                         proposed=series([149, 147], row="cash", col="E", number=9) + debt)
    state = (await session.history()).restore()
    first, = find_rows(book, "поток").rows
    second, = find_rows(book, "debt service").rows
    keys = (first.row_key, second.row_key)
    assert read_rows(book, state.current, keys, ("2027",)).evidence[0].fact.value == 149
    assert rank_rows(book, state.current, keys, "2028").evidence[0].fact == cash[1]
    request = command(state, "headroom", question="Какой запас в 2028 году?")
    inputs = dict(
        expression="flow - 1.3 * debt",
        positions={"flow": (keys[0], "2028"), "debt": (keys[1], "2028")},
        execution_id="execution-1", method_version="coverage/2",
    )
    # The same two numbers also exist on the parent. That cannot authorize the parent.
    with pytest.raises(Conflict):
        await calculate_for_turn(session, request, book, version=old_version, **inputs)
    with pytest.raises(Conflict):
        await calculate_for_turn(session, request, book.model_copy(update={"publication": B}),
                                 version=state.active, **inputs)
    with pytest.raises(ValueError, match="unconfirmed"):
        await calculate_for_turn(session, request, Book(publication=A, rows=book.rows[:1]),
                                 version=state.active, **inputs)
    calc = await calculate_for_turn(session, request, book, version=state.active, **inputs)
    assert (calc.result, calc.unit) == (Decimal("10500000"), "RUB")
    assert [item.fact.source.cell for item in calc.operands] == ["F9", "F10"]
    assert {item.version for item in calc.operands} == {state.active}
    reply = Reply(text="Запас 10,5 млн руб.", calculations=(calc,))
    source.denied = True
    with pytest.raises(PermissionError):
        await session.commit(request, reply)
    source.denied = False
    saved = await session.commit(request, reply)
    reader = Source()
    restored = restore(saver, reader)
    assert (await restored.history()).find(request) == saved
    assert await restored.commit(request, reply) == saved
    with pytest.raises(Conflict):
        await calculate_for_turn(restored, request, book, version=state.active, **inputs)
    assert not reader.reads
