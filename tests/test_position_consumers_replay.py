"""Controlled position inputs at the boundary between discovery, display and replay."""

from decimal import Decimal

import pytest

from finance_context_agent.agent.domain import (
    Amend,
    Display,
    Fact,
    Hidden,
    Position,
    Predicate,
    Reply,
    Requirement,
)
from finance_context_agent.agent.loop import _Progress
from finance_context_agent.agent.memory.history import Journal, Turn
from finance_context_agent.agent.reading import InvalidPage
from finance_context_agent.agent.tools.book import Book, rank_rows
from finance_context_agent.agent.tools.investigation import Investigation
from finance_context_agent.agent.tools.operations import execute, parse
from finance_context_agent.agent.tools.progress import observation
from finance_context_agent.agent.verify.claims import Draft, Plan
from finance_context_agent.agent.verify.rendering import render
from tests.agent_cases import change, command
from tests.test_position_consumers import PUB, Snapshot, opened, point, row, snapshot


@pytest.mark.parametrize("first,second", [
    ("18", "19"), ("0", "-0"), ("13.0", "13.00"), ("2e1", "2E+1"),
])
async def test_original_physical_value_is_one_record_across_bindings(first, second):
    a = point("AF12", "RUB", number=first, binding="observed")
    b = point("AF12", "RUB", number=second, binding="alternative")
    with pytest.raises(InvalidPage, match="physical"):
        await opened(a, b)
    with pytest.raises(ValueError, match="physical"):
        Book(publication=PUB, rows=(row(a, b),))
    with pytest.raises(ValueError, match="physical"):
        snapshot(a, b)
    initial = await opened(a)
    with pytest.raises(ValueError, match="physical"):
        initial.model_copy(update={"turns": (
            initial.turns[0].model_copy(update={"root": (a, b)}),
        )}).restore()


async def test_two_bindings_share_original_but_an_edit_still_targets_one_reference():
    a, b = (point("C12", "USD", number="1.2e1", binding=k) for k in ("one", "two"))
    journal = await opened(a, b)
    assert snapshot(a, b).facts == (a, b)
    different = b.source.model_copy(update={"hidden": Hidden(sheet=False, row=True, column=False)})
    with pytest.raises(ValueError, match="physical"):
        snapshot(a, b.model_copy(update={"source": different}))
    correction = change(a, 3)
    req = command(journal.restore(), "adjust", Amend(changes=(correction,)))
    updated = journal.append(Turn(request=req, job_id=PUB.job_id, reply=Reply(text="OK")),
                             proposed=(correction.apply(a), b))
    state = Journal.read(updated.model_dump_json()).restore()
    left, right = state.current.facts
    assert (left.value, right.value) == (15, 12)
    assert left.source.raw_literal == right.source.raw_literal == "1.2e1"
    assert state.version(1).facts == (a, b)
    predicate = Predicate(row_key="supplies", unit="USD", scale=1, comparison="gt", threshold=20)
    empty = state.current.select(predicate)
    assert empty.scope and not empty.references
    assert state.current.reuse(empty) == ()
    other = PUB.model_copy(update={"publisher": "another"})
    with pytest.raises(ValueError, match="publication"):
        state.current.model_copy(update={"publication": other}).reuse(empty)


def selection_args(*facts):
    return {
        "row_keys": list(dict.fromkeys(f.source.row_key for f in facts)),
        "references": [f.source.reference.model_dump(exclude={"publication"}) for f in facts],
    }


async def investigation(*facts, rows=None, context=Snapshot):
    journal = await opened(*facts)
    state = journal.restore()
    book = Book(publication=PUB, rows=rows or tuple(row(f) for f in facts))
    req = command(state, "show", question="Покажи данные по филиалам за 2040 год.")
    return Investigation(context(journal), req, book, state.current)


async def test_progress_distinguishes_new_gaps_and_explicit_order_but_not_repeated_noise():
    a = point("G13", "RUB", row="east")
    b = point("F19", "RUB", row="west")
    partial = row(a).model_copy(update={"periods": ("2040", "2041", "2041")})
    run = await investigation(a, b, rows=(partial, row(b)))
    progress = _Progress()

    async def read(**args):
        request = parse("read_rows", args)
        result = await execute(run, request)
        key = observation(run, request, result)
        return progress.stalled([{"observation": key}]), result, key

    assert not (await read(row_keys=["east"], periods=["2040"]))[0]
    stalled, result, key = await read(row_keys=["east"])
    assert not stalled and result["gaps"] == ["unconfirmed point east/2041"]
    assert len(key[1]) == 3
    assert (await read(row_keys=["east"]))[0]
    assert (await read(row_keys=["east", "invented"]))[0]
    assert not (await read(**selection_args(a, b)))[0]
    stalled, result, _ = await read(**selection_args(b, a))
    assert not stalled
    assert [s["position"]["cell"] for s in result["observations"]] == ["F19", "G13"]
    reverse = selection_args(b, a)
    reverse["row_keys"].reverse()
    assert (await read(**dict(reversed(reverse.items()))))[0]
    reverse["references"].append({"position_id": "missing", "binding_id": "fake"})
    assert (await read(**reverse))[0]


@pytest.mark.parametrize("role,hidden", [("actual", False), ("plan", True), (None, True)])
async def test_discovery_and_reads_preserve_role_visibility_and_uncertainty(role, hidden):
    f = point("E19", "USD", row="rent")
    source = Position.model_validate({
        **f.source.model_dump(), "role": role, "role_state": "confirmed" if role else "unknown",
        "scenario": "main", "scenario_state": "confirmed", "series_id": "fees", "slot": 2,
        "hidden": Hidden(sheet=False, row=hidden, column=True), "time_state": "conflict",
    })
    run = await investigation(f.model_copy(update={"source": source}))
    result = await execute(run, parse("find_rows", {"query": "оплата"}))
    entry, = result["rows"][0]["positions"]
    result = await execute(run, parse("read_rows", selection_args(f)))
    item, = result["observations"]
    for data in (entry, item["position"]):
        assert data["hidden"] == {"sheet": False, "row": hidden, "column": True}
        assert data.get("role") == role
        assert data["role_state"] == ("confirmed" if role else "unknown")
        assert data["time_state"] == "conflict"
        assert data["scenario"] == "main" and data["slot"] == 2
    await execute(run, parse("plan_claims", {"claims": [{"key": "rent", "left": "s1"}]}))
    report = run.check((Draft(key="rent", left="s1", value="21", unit="USD"),))
    answer = render(report)
    label = {"actual": "факт", "plan": "план", None: "роль не подтверждена"}[role]
    assert label in answer.text and "E19" in answer.text
    assert answer.display.shown_references == (source.reference,)
    assert answer.display.hidden_references == ()


def test_structured_requirement_preserves_role_and_old_request_shape():
    old = {"kind": "source", "key": "rent"}
    current = Requirement(**old, role="actual")
    assert Requirement.model_validate_json(current.model_dump_json()).role == "actual"
    assert "role" not in Requirement(**old).model_dump()
    with pytest.raises(ValueError):
        Requirement(**old, role=" ")


def test_legacy_json_can_resolve_one_proven_cell_without_new_context_fields():
    saved = Fact.model_validate_json("""{
      "value":"21",
      "source":{"sheet":"Sales","cell":"Y9","row_key":"rent","period":"2040",
                "axis":"FY","owner":"owner","basis":"flow","unit":"USD","scale":"1"}
    }""")
    original = point("Y9", "USD", sheet="Sales", row="rent")
    source = original.source.model_copy(update={"role_state": "confirmed", "role": "actual"})
    complete = Book(publication=PUB, rows=(row(original.model_copy(update={"source": source})),))
    assert complete.resolve_legacy(saved, publication=PUB) == source.reference
    assert saved.source.reference is None
    for fields in ({"cell": "Z9"}, {"owner": ""}, {"role_state": "confirmed", "role": "plan"},
                   {"raw_literal": "2.1e1"}, {"reference": original.source.reference}):
        changed = saved.model_copy(update={"source": saved.source.model_copy(update=fields)})
        with pytest.raises(ValueError):
            complete.resolve_legacy(changed, publication=PUB)
    for candidate in (saved.model_copy(update={"value": Decimal("21.0")}), original):
        with pytest.raises(ValueError):
            complete.resolve_legacy(candidate, publication=PUB)
    with pytest.raises(ValueError):
        complete.model_copy(update={"gaps": ("missing page",)}).resolve_legacy(
            saved, publication=PUB,
        )


@pytest.mark.parametrize("role,state", [("plan", "confirmed"), (None, "unknown")])
def test_rank_rejects_unresolved_or_incompatible_context(role, state):
    a, b = point("J10", "EUR", row="a"), point("J14", "EUR", row="b")
    a = a.model_copy(update={"source": a.source.model_copy(update={
        "role": "actual", "role_state": "confirmed",
    })})
    b = b.model_copy(update={"source": b.source.model_copy(update={
        "role": role, "role_state": state,
    })})
    book = Book(publication=PUB, rows=(row(a), row(b)))
    result = rank_rows(book, snapshot(a, b), ("a", "b"), "2040")
    assert result.gaps and not result.evidence and not result.ranking


async def test_rank_replay_keeps_full_scope_outside_limit_and_separate_presentation():
    a, b, c = facts = (
        point("B11", "RUB", row="east", number="10"),
        point("F16", "RUB", row="west", number="12"),
        point("K16", "RUB", row="north", number="12"),
    )
    run = await investigation(*facts)
    version = run.version
    # Explicit order breaks ties. The original snapshot has a different order.
    refs = tuple(f.source.reference for f in (c, b, a))
    keys = tuple(f.source.row_key for f in facts)
    result = rank_rows(run.book, version, keys, "2040", limit=1, references=refs)
    rank = result.ranking
    assert rank.complete and rank.explicit and rank.scope == rank.ordered == refs
    assert rank.split_tie
    assert [e.fact for e in result.evidence] == [c]
    rank.check(version)
    for bad in ({"ordered": refs[::-1]}, {"version": 99}, {"period": "2041"},
                {"addresses": rank.addresses[::-1]}, {"split_tie": False}):
        with pytest.raises(ValueError, match="ranking"):
            rank.model_copy(update=bad).check(version)
    wider = rank_rows(run.book, version, keys, "2040", limit=3, references=refs)
    subset = rank_rows(run.book, version, keys[1:], "2040", limit=1, references=refs[:2])
    partial = rank_rows(run.book.model_copy(update={"gaps": ("missing row",)}),
                        version, keys, "2040", limit=1)
    assert partial.ranking.gaps and not partial.ranking.complete
    assert len({r.ranking for r in (result, wider, subset, partial)}) == 4
    selection = rank.selection()
    display = Display(selection=selection, shown=("2040",), last_row="north",
                      shown_references=selection.references)
    journal = (await run.turn.history()).append(Turn(
        request=run.request, job_id=PUB.job_id, reply=Reply(text="North", display=display),
    ))
    edit = change(a, 4)
    req = command(journal.restore(), "new", Amend(changes=(edit,)))
    updated = journal.append(Turn(request=req, job_id=PUB.job_id, reply=Reply(text="OK")),
                             proposed=(edit.apply(a), b, c))
    state = Journal.read(updated.model_dump_json()).restore()
    assert state.shown_point(1) == c
    assert state.current.reuse(state.display.selection) == (c,)
    assert state.current.reselect(state.display.selection).references == (a.source.reference,)
    assert state.current.reselect(subset.ranking.selection()).references == (c.source.reference,)
    with pytest.raises(ValueError, match="ranking"):
        state.current.reselect(selection.model_copy(update={"scope": refs[:2]}))


async def test_tool_cannot_publish_rank_as_direct_value_without_a_scope_aware_plan():
    a = point("G5", "USD", number="27", row="a")
    b = point("H6", "USD", number="11", row="b")
    run = await investigation(a, b)
    args = {**selection_args(a, b), "period": "2040", "limit": 1}
    observed = await execute(run, parse("rank_rows", args))
    assert observed["ranking"]["candidates"] == 2
    plan = parse("plan_claims", {"claims": [{"key": "leader", "left": "s1"}]})
    if "rankings" not in Plan.model_fields:
        with pytest.raises(ValueError, match="ranking verification unavailable"):
            await execute(run, plan)
        return
    await execute(run, plan)
    checked = run.check((Draft(key="leader", left="s1", value="27", unit="USD"),))
    display = render(checked).display
    assert display.selection.scope == (a.source.reference, b.source.reference)
    assert display.shown_references == (a.source.reference,)


async def test_invalid_execution_keeps_handle_for_partial_response_but_never_leaks_value():
    class Reviewer(Snapshot):
        def check_calculation(self, execution, sources, calculation):
            assert execution.inputs[0].source in sources
            if execution.expression == "x*2":
                raise ValueError("unsupported operation")

        def preview(self, report):
            self.checked = report.accepted
            return report

    a = point("C4", "USD", row="fees", number="8")
    b = point("G4", "USD", row="insurance", number="19")
    run = await investigation(a, b, context=Reviewer)
    await execute(run, parse("read_rows", selection_args(a, b)))
    for _ in range(2):
        with pytest.raises(ValueError, match="^c1: unsupported operation$"):
            await execute(run, parse("calculate", {"expression": "x*2", "bindings": {"x": "s2"}}))
    assert not run.calculations
    valid = await execute(run, parse("calculate", {"expression": "x", "bindings": {"x": "s2"}}))
    assert valid["id"] == "c2"
    await execute(run, parse("plan_claims", {"claims": [
        {"key": "fees", "left": "s1"}, {"key": "cost", "left": "c1"},
    ]}))
    report = run.check((Draft(key="fees", left="s1", value=Decimal(8), unit="USD"),
                        Draft(key="cost", left="c1", value=Decimal(38), unit="USD")))
    fee, = run.turn.checked
    assert fee.key == "fees" and report.decisions[1].binding
    assert "38" not in render(report).text
