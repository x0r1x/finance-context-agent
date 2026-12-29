"""Replay serialized T0 history independently of the HTTP publication boundary."""

import pytest
from langgraph.checkpoint.memory import InMemorySaver

from finance_context_agent.agent.analysis import calculate_for_turn
from finance_context_agent.agent.domain import (
    Amend,
    Display,
    Evidence,
    Fork,
    Origin,
    Predicate,
    Reply,
)
from finance_context_agent.agent.memory.history import Journal, Turn
from finance_context_agent.agent.tools.book import Book
from finance_context_agent.agent.verify.claims import (
    Claim,
    Decision,
    Draft,
    Link,
    Plan,
    Report,
    Source,
)
from finance_context_agent.agent.verify.evidence import Citation
from finance_context_agent.agent.verify.rendering import render
from tests.agent_cases import Books, change, command, initial, series
from tests.test_position_consumers import PUB, H, K, Snapshot, opened, point, row


def append(journal, request, reply, proposed=None):
    turn = Turn(request=request, job_id=PUB.job_id, reply=reply)
    updated = journal.append(turn, proposed=proposed)
    return Journal.read(updated.model_dump_json())


def checked(points, version):
    """The verifier's link order is fixed. Only the rendered lines change order."""
    label = "Оплата поставок"
    origin = Origin(dialog_id="dialog", request_key="show", publication=PUB, version=version)
    sources = tuple(Source(key=f.source.cell, position=f.source, label=label) for f in (H, K))
    claims = tuple(Claim(key=f.source.cell, left=f.source.cell) for f in points)
    decisions = tuple(
        Decision(key=c.key, checked=Draft(
            key=c.key, left=c.left, unit=f.source.unit, value=f.value,
        ))
        for c, f in zip(claims, points, strict=True)
    )
    links = tuple(Link(
        key=f.source.cell, citation=Citation(
            label=label, publication=PUB, evidence=Evidence(version=version, fact=f),
        ),
    ) for f in (H, K))
    return Report(
        plan=Plan(origin=origin, sources=sources, claims=claims, render_version=2),
        links=links, calculations=(), decisions=decisions,
    )


@pytest.mark.parametrize("ordered", [(H, K), (K, H)])
async def test_shown_ordinal_after_restart_uses_render_order_not_sheet_or_links(ordered):
    journal = await opened(H, K)
    state = journal.restore()
    reply = render(checked(ordered, state.active))
    assert [line.split("!")[1][:2] for line in reply.text.splitlines()[1:]] == [
        f.source.cell for f in ordered
    ]
    assert reply.display.shown == ("2040", "2040")
    assert reply.display.shown_references == tuple(f.source.reference for f in ordered)
    req = command(state, "show", question="Покажи оплату поставок за 2040 год.")
    journal = append(journal, req, reply)
    assert journal.find(req).reply == reply
    state = journal.restore()
    assert state.shown_point(2) == ordered[1]
    with pytest.raises(ValueError):
        state.shown_point(True)
    bad = reply.display.model_copy(update={"shown_references": ()})
    with pytest.raises(ValueError, match="display order"):
        append(journal, command(state, "lost"), Reply(text="?", display=bad))
    edit = command(state, "change", Amend(changes=(change(K, 1),)))
    edited = (H, K.model_copy(update={"value": K.value + 1}))
    journal = append(journal, edit, Reply(text="Готово"), proposed=edited)
    revised = journal.restore()
    # The previous answer remains linked to its original version.
    assert revised.shown_point(2) == ordered[1]
    assert revised.current.resolve(K.source.reference).value == 22
    assert revised.current.resolve(H.source.reference) == H
    assert revised.version(state.active).resolve(K.source.reference) == K
    query = command(revised, "twice")
    calc = await calculate_for_turn(
        Snapshot(journal), query, Book(publication=PUB, rows=(row(H, K),)), version=revised.active,
        expression="x*2", positions={"x": K.source.reference},
        execution_id="double", method_version="controlled/1",
    )
    assert (calc.operands[0].fact, calc.result, calc.unit) == (edited[1], 44, "EUR")
    journal = append(journal, query, Reply(text="44 EUR", calculations=(calc,)))
    assert journal.find(query).reply.calculations == (calc,)
    assert journal.restore().display is None


@pytest.mark.parametrize("threshold,expected", [
    (0, ("2028", "2029")), (2, ("2027", "2028", "2029")),
])
async def test_repeat_predicate_over_all_slots_but_reuse_original_members(threshold, expected):
    original = tuple(
        point(cell, "RUB", sheet="Прогноз", row="EBITDA", period=year, number=value,
              scale=1_000_000)
        for cell, year, value in (("B8", "2027", -5), ("C8", "2028", 2), ("D8", "2029", -1))
    )
    journal = await opened(*original)
    state = journal.restore()
    rule = Predicate(
        row_key="EBITDA", unit="RUB", scale=1_000_000, comparison="lt", threshold=threshold,
    )
    selected = state.current.select(rule)
    assert selected.periods == ("2027", "2029")
    assert selected.scope == tuple(f.source.reference for f in original)
    explicit = state.current.explicit(selected.references)
    assert not explicit.predicate
    show = Display(
        selection=selected, shown=selected.periods[::-1], last_row="EBITDA",
        shown_references=selected.references[::-1],
    )
    journal = append(journal, command(state, "losses"), Reply(text="2029, 2027", display=show))
    state = journal.restore()
    edits = change(original[0], 6), change(original[1], -5)
    edit = command(state, "adjust", Amend(changes=edits))
    updated = tuple(
        f.model_copy(update={"value": f.value + amount})
        for f, amount in zip(original, (6, -5, 0), strict=True)
    )
    journal = append(journal, edit, Reply(text="−1, +1", display=show), proposed=updated)
    state = journal.restore()
    assert state.current.point("EBITDA", "2028") == updated[1]
    assert state.shown_point(2) == updated[0]
    selection = state.display.selection
    assert state.current.reuse(selection) == state.current.reuse(explicit) == updated[::2]
    assert state.current.reselect(selection).periods == expected
    with pytest.raises(ValueError, match="scope"):
        state.current.reselect(selection.model_copy(update={"scope": selection.references}))
    with pytest.raises(ValueError, match="condition"):
        state.current.reselect(explicit)
    partial = Display(
        selection=explicit, shown=("2029",), last_row="EBITDA",
        shown_references=explicit.references[1:], hidden_references=explicit.references[:1],
    )
    journal = append(journal, command(state, "one"), Reply(text="2029", display=partial))
    last = journal.restore()
    assert last.shown_point(1) == updated[2]
    with pytest.raises(ValueError, match="displayed"):
        last.shown_point(2)
    assert last.current.reuse(last.display.selection) == updated[::2]


async def test_branch_disambiguates_sheets_and_keeps_all_slots():
    other = point("L32", "EUR", sheet="Budget", binding="b")
    journal = await opened(H, K, other)
    state = journal.restore()
    fork = Fork(branch="Actual", rows=("supplies",))
    for bad in (fork, fork.model_copy(update={"references": (H.source.reference,)})):
        with pytest.raises(ValueError, match="branch"):
            append(journal, command(state, "bad", bad), Reply(text="?"))
    chosen = fork.model_copy(update={"references": (H.source.reference, K.source.reference)})
    snapshot = append(journal, command(state, "choose", chosen), Reply(text="Actual")).restore()
    assert snapshot.current.facts == (H, K)
    assert snapshot.version(snapshot.current.parent).facts == (H, K, other)


async def test_reused_id_with_changed_binding_and_substituted_evidence_are_rejected():
    journal = await opened(H, K)
    state = journal.restore()
    item = Evidence(version=state.active, fact=K)
    req = command(state, "record")
    journal = append(journal, req, Reply(text="21 EUR", evidence=(item,)))
    raw = journal.model_dump(mode="json")
    source = raw["turns"][-1]["reply"]["evidence"][0]["fact"]["source"]
    source["reference"]["binding_id"] = "another"
    with pytest.raises(ValueError, match="snapshot"):
        Journal.model_validate(raw).restore()
    source["reference"] = H.source.reference.model_dump(mode="json")
    with pytest.raises(ValueError, match="source"):
        Journal.model_validate(raw).restore()


async def test_pre_positions_journal_uses_its_original_keys_without_an_implicit_upgrade():
    points = series([7, 11])
    memory = await initial(InMemorySaver(), Books(points))
    history = await memory.history()
    payload = history.model_dump(mode="json")
    opening = payload["turns"][-1]
    for key in ("book_id", "session", "producer_version"):
        del opening["request"]["action"]["publication"][key]
    for fact in opening["root"]:
        del fact["source"]["reference"]
    restored = Journal.model_validate(payload)
    assert restored == history
    assert restored.restore().current.point("EBITDA", "2028") == points[1]
