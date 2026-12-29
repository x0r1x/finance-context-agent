from decimal import Decimal

import pytest
from langgraph.checkpoint.memory import InMemorySaver

from finance_context_agent.agent.domain import (
    Amend,
    Calculation,
    Display,
    Evidence,
    Fact,
    Fork,
    Navigate,
    Predicate,
    Reply,
    Selection,
)
from finance_context_agent.agent.memory.scenario import Conflict
from tests.agent_cases import A, Books, change, command, initial, restart, series


async def test_hidden_edits_survive_mask_and_reselection_after_restart():
    saver = InMemorySaver()
    books = Books(series([-5, 2, -1]))
    session = await initial(saver, books)
    root = (await session.history()).restore()
    first, middle, _ = root.current.facts
    rule = Predicate(
        row_key="EBITDA", unit="RUB", scale=1_000_000, comparison="lt", threshold=0,
    )
    losses = root.current.select(rule)
    assert losses.periods == ("2027", "2029")
    show = Display(selection=losses, shown=losses.periods, last_row="EBITDA")
    await session.commit(
        command(root, "losses", question="Покажи убыточные годы."),
        Reply(text="2027, 2029", display=show),
    )
    state = (await session.history()).restore()
    edit = command(
        state, "adjust", Amend(changes=(change(first, 6), change(middle, -5))),
        "К 2027 прибавь 6, из 2028 вычти 5. Покажи те же годы.",
    )
    reply = Reply(text="1, −1", display=show)
    with pytest.raises(ValueError, match="snapshot"):
        await session.commit(edit, reply, proposed=series([1, 2, -1]))
    assert (await session.history()).restore() == state
    await session.commit(edit, reply, proposed=series([1, -3, -1]))

    restored = await restart(saver, books).history()
    state = restored.restore()
    assert state.display == show
    assert state.current.point("EBITDA", "2028").value == -3
    assert [state.shown_point(i).value for i in (1, 2)] == [1, -1]
    assert state.current.select(state.display.selection.predicate).periods == ("2028", "2029")
    assert state.version(state.current.parent).point("EBITDA", "2028").value == 2
    assert books.reads == [A]
    assert restored.turns[-1].request == edit and restored.turns[-1].reply == reply
    # Changing a scenario without showing another table must not rewrite the last display.
    session = restart(saver, books)
    amendment = Amend(changes=(change(state.current.facts[2], 8),))
    await session.commit(command(state, "silent", amendment), Reply(text="Готово"),
                         proposed=series([1, -3, 7]))
    latest = (await session.history()).restore()
    assert latest.shown_point(2).value == -1
    assert latest.current.point("EBITDA", "2029").value == 7


@pytest.mark.parametrize(("operation", "expected"), [("add", 66), ("set", 6)])
async def test_branch_origin_is_after_initial_change_not_the_book(operation, expected):
    saver = InMemorySaver()
    books = Books(series([74, 70, 68]))
    session = await initial(saver, books)
    s = (await session.history()).restore()
    base = s.active
    branch = Amend(new_branch="Завод", changes=tuple(change(f, -14) for f in s.current.facts))
    await session.commit(command(s, "branch", branch), Reply(text="60"),
                         proposed=series([60, 56, 54]))
    s = (await session.history()).restore()
    edit = Amend(changes=(change(s.current.facts[0], 6, operation=operation),))
    await session.commit(command(s, "six", edit), Reply(text=str(expected)),
                         proposed=series([expected, 56, 54]))
    session = restart(saver, books)
    s = (await session.history()).restore()
    assert s.current.facts == series([expected, 56, 54])
    back = Navigate(target=s.current.first, switch=True)
    await session.commit(command(s, "back", back), Reply(text="Вернулись к началу ветки"))
    s = (await session.history()).restore()
    assert s.current.facts == series([60, 56, 54])
    assert s.current.parent == base
    assert s.version(base).facts == series([74, 70, 68])
    assert books.reads == [A]


@pytest.mark.parametrize("switch", [False, True])
async def test_view_and_switch_use_different_parents_even_if_first_value_matches(switch):
    saver = InMemorySaver()
    budget = series([50, 60, 70], row="Budget|8", sheet="Budget")
    downside = series([50, 40, 30], row="Downside|8", sheet="Downside")
    books = Books(budget + downside)
    session = await initial(saver, books)
    base = (await session.history()).restore()
    branches = {}
    for name in ("Downside", "Budget"):
        s = (await session.history()).restore()
        if s.active != base.active:
            action = Navigate(target=base.active, switch=True)
            await session.commit(command(s, "base", action), Reply(text="Base"))
            s = (await session.history()).restore()
        fork = Fork(branch=name, rows=(name + "|8",))
        await session.commit(command(s, name, fork), Reply(text=name))
        branches[name] = (await session.history()).restore().active
    s = (await session.history()).restore()
    nav = Navigate(target=branches["Downside"], switch=switch)
    await session.commit(command(s, "look", nav), Reply(text="Downside"))
    session = restart(saver, books)
    s = (await session.history()).restore()
    name = "Downside" if switch else "Budget"
    assert s.viewed == branches["Downside"] and s.active == branches[name]
    proposed = series([55, 45, 35] if switch else [55, 65, 75], row=name + "|8", sheet=name)
    wrong = Amend(changes=tuple(change(f, 5) for f in (budget if switch else downside)))
    with pytest.raises(ValueError, match="operand"):
        await session.commit(command(s, "wrong", wrong), Reply(text="55"), proposed=proposed)
    right = Amend(changes=tuple(change(f, 5) for f in s.current.facts))
    await session.commit(command(s, "right", right), Reply(text="55"), proposed=proposed)
    v = (await session.history()).restore().current
    assert v.parent == branches[name]
    assert v.facts[1].source.sheet == name and v.facts[1].source.cell == "C8"
    assert v.facts[1].value == (45 if switch else 65)


async def test_second_displayed_period_not_second_in_book_and_preserve_operands():
    saver = InMemorySaver()
    cf = series([85, 92, 147], row="cfads", first=2026, col="D", number=9)
    ds = series([70, 100, 105], row="service", first=2026, col="D", number=10)
    books = Books(cf + ds)
    session = await initial(saver, books)
    s = (await session.history()).restore()
    selection = Selection(version=s.active, periods=("2027", "2028"))
    view = Display(selection=selection, shown=selection.periods, last_row="cfads")
    await session.commit(command(s, "focus"), Reply(text="2027 и 2028", display=view))
    session = restart(saver, books)
    s = (await session.history()).restore()
    selected = s.shown_point(2)
    assert selected.source.period == "2028" and selected.source.cell == "F9"
    debt = s.current.point("service", selected.source.period)
    reserve = selected.value - Decimal("1.3") * debt.value
    assert reserve == Decimal("10.5")
    calc = Calculation(
        execution_id="local-1", method_version="headroom/1", evaluator_version="calc/1",
        expression="cfads - 1.3 * service", result=reserve, unit="млн руб.",
        operands=tuple(Evidence(version=s.active, fact=f) for f in (selected, debt)),
    )
    request = command(s, "reserve", question="Какой запас во втором году?")
    await session.commit(request, Reply(text="+10,5 млн руб.", calculations=(calc,)))
    restored = await restart(saver, books).history()
    assert restored.turns[-1].reply.calculations == (calc,)
    assert books.reads == [A]


async def test_same_amount_wrong_operand_or_address_is_rejected():
    facts = series([73, 73], row="exports", sheet="Exports", first=2035, col="F", number=38,
                   unit="USD")
    session = await initial(InMemorySaver(), Books(facts))
    s = (await session.history()).restore()
    changed = facts[1].source.model_copy(update={"cell": "F38"})
    evidence = Evidence(version=s.active, fact=Fact(source=changed, value=73))
    with pytest.raises(ValueError, match="source"):
        await session.commit(command(s, "bad"), Reply(text="73", evidence=(evidence,)))
    with pytest.raises(Conflict, match="parent"):
        await session.commit(command(s, "stale").model_copy(update={"parent": 12}),
                             Reply(text="73"))
    valid = Evidence(version=s.active, fact=facts[1])
    await session.commit(command(s, "ok"), Reply(text="73", evidence=(valid,)))
    assert (await session.history()).turns[-1].reply.evidence[0].fact.source.cell == "G38"
