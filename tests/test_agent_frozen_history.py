"""Cutover uses a detached, immutable copy. Viewing and repeating have distinct effects."""

import asyncio
import json

import pytest
from langgraph.checkpoint.memory import InMemorySaver

from finance_context_agent.agent.domain import Amend, Navigate, Open, Reply
from finance_context_agent.agent.loop import run_analysis, run_question
from finance_context_agent.agent.memory.checkpoint import FrozenHistory, HistorySeal
from finance_context_agent.agent.memory.history import Journal
from finance_context_agent.agent.memory.scenario import Conflict
from finance_context_agent.agent.tools.book import Book, Row
from tests.agent_cases import A, B, Books, change, command, initial, restart, series
from tests.test_agent_loop import script, value
from tests.test_agent_question import bind, finish, plan
from tests.test_agent_question import case as case


async def test_replay_question_preserves_the_exact_binding_and_question(case):
    memory, book, request, saver, reader = case
    saved = await run_question(memory, request, book, script(
        bind(request, 2), ("read_rows", {"row_keys": ["rebates"]}), plan("s1"), finish("s1", 11),
    ))
    assert saved.request.requirements
    seal, raw = await memory.freeze()
    archive = FrozenHistory(
        restart(saver, reader), seal, checkpoint_id=seal.checkpoint_id, raw=raw,
    )
    assert await archive.replay_question(request, book) == saved
    with pytest.raises(Conflict):
        await archive.replay_question(request.model_copy(update={"question": "Other?"}), book)
    with pytest.raises(Conflict):
        await archive.replay_question(saved.request, book)


@pytest.fixture
async def listed():
    saver = InMemorySaver()
    facts = series([16, 29], row="cash", first=2047, col="J")
    reader = Books(facts)
    session = await initial(saver, reader)
    book = Book(publication=A, rows=(
        Row(sheet="Прогноз", row_key="cash", label="Денежные средства", facts=facts),
    ))
    state = (await session.history()).restore()
    req = command(state, "list", question="Покажи оба остатка, сначала 2048 год.")
    answer = await run_analysis(session, req, book, script(
        ("read_rows", {"row_keys": ["cash"]}),
        ("plan_claims", {"claims": [dict(key="later", left="s2"), dict(key="first", left="s1")]}),
        ("finish", {"drafts": [value("later", "s2", 29000000), value("first", "s1", 16000000)]}),
    ))
    assert answer.reply.display.shown == ("2048", "2047")
    return session, book, answer, saver, reader


async def test_read_v1_then_confirm_v2_and_rollback_without_touching_either_writer(listed):
    session, book, answer, saver, reader = listed
    old = (await session.history()).model_dump(mode="json")
    old["format_version"] = 1
    del old["legacy_turns"]
    for turn in old["turns"]:
        del turn["question_check"]
    raw = json.dumps(old)
    await session._graph.aupdate_state(session._config, {"journal": raw}, as_node="check")
    prior = await session.history()
    assert prior.legacy_turns == len(prior.turns)
    assert (await session._graph.aget_state(session._config)).values["journal"] == raw
    req = command(prior.restore(), "first", question="Show cash for 2047.")
    new = await run_analysis(session, req, book, script(
        ("read_rows", {"row_keys": ["cash"]}),
        ("plan_claims", {"claims": [dict(key="cash", left="s1")]}),
        ("finish", {"drafts": [value("cash", "s1", 16000000)]}),
    ))
    await session.acknowledge(req)
    seal, copy = await session.freeze()
    assert json.loads(copy)["format_version"] == 2
    assert json.loads(raw) == old
    cold = restart(saver, reader)
    archive = FrozenHistory(
        cold, HistorySeal.model_validate_json(seal.model_dump_json()),
        checkpoint_id=seal.checkpoint_id, raw=copy,
    )
    assert not hasattr(archive, "commit") and not hasattr(archive, "acknowledge")
    assert (await archive.replay(answer.request, book)).reply == answer.reply
    with pytest.raises(Conflict):
        await archive.replay_question(answer.request, book)
    for _ in range(2):
        saved = await archive.replay(req, book)
        assert saved.delivery == "confirmed" and saved.reply == new.reply
        assert saved.request_coverage == new.request_coverage
    assert (await archive.history()).turns == (*prior.turns, saved)
    assert (await archive.history()).restore().display.shown == ("2047",)
    assert await cold.freeze() == (seal, copy)
    with pytest.raises(Conflict):
        await archive.replay(req.model_copy(update={"parent": 99}), book)
    with pytest.raises(Conflict):
        await archive.replay(command(prior.restore(), "unknown"), book)
    with pytest.raises(Conflict):
        await archive.replay(req, book.model_copy(update={"publication": B}))
    reader.denied.add(A)
    with pytest.raises(PermissionError):
        await archive.replay(req, book)
    with pytest.raises(PermissionError):
        await archive.history()
    reader.denied.clear()
    assert await cold.freeze() == (seal, copy)


async def test_wrong_owner_lost_copy_stale_and_replaced_snapshot_are_not_fallbacks(listed):
    session, _, answer, saver, reader = listed
    old, stale = await session.freeze()
    await session.acknowledge(answer.request)
    seal, raw = await session.freeze()
    assert old.checkpoint_id != seal.checkpoint_id and old.sha256 != seal.sha256
    cold = restart(saver, reader)
    for key, copy in (
        (old.checkpoint_id, raw), (seal.checkpoint_id, stale),
        (seal.checkpoint_id, None), (seal.checkpoint_id, raw + " "),
    ):
        with pytest.raises(Conflict):
            FrozenHistory(cold, seal, checkpoint_id=key, raw=copy)
    for part in ("client", "thread", "user_id", "job_id"):
        other = seal.scope.model_copy(update={part: "another"})
        with pytest.raises(PermissionError):
            FrozenHistory(cold, seal.model_copy(update={"scope": other}),
                          checkpoint_id=seal.checkpoint_id, raw=raw)
    reader.data[B] = reader.data[A]
    pending = command((await cold.history()).restore(), "open2", Open(publication=B, branch="B"))
    await cold.preview(pending)
    with pytest.raises(Conflict, match="pending"):
        await cold.freeze()
    await cold.cancel(pending)
    assert (await cold.history()).restore().current.publication == A


async def test_expiry_after_freeze_and_revocation_on_replay():
    saver = InMemorySaver()
    reader = Books(series([1]))
    session = await initial(saver, reader)
    expiring = B.model_copy(update={"expires_at": reader.now + 1})
    reader.data[expiring] = reader.data[A]
    req = command((await session.history()).restore(), "limited",
                  Open(publication=expiring, branch="Limited"))
    await session.commit(req, Reply(text=""), proposed=await session.preview(req))
    seal, raw = await session.freeze()
    snapshot = FrozenHistory(
        restart(saver, reader), seal, checkpoint_id=seal.checkpoint_id, raw=raw,
    )
    assert (await snapshot.history()).restore().current.publication == expiring
    reader.denied.add(A)
    with pytest.raises(PermissionError):
        await snapshot.history()
    reader.denied.clear()
    reader.now += 1
    with pytest.raises(PermissionError):
        await snapshot.history()


async def test_redisplay_only_on_explicit_request_never_switches_or_repeats_an_edit(listed):
    session, book, answer, saver, reader = listed
    state = (await session.history()).restore()
    before, later = state.current.facts
    edit = change(before, 11)
    amend = command(state, "amend", Amend(changes=(edit,)))
    await session.commit(amend, Reply(text=""), proposed=(edit.apply(before), later))
    active = (await session.history()).restore()
    one = command(active, "one", question="Show cash for 2047 only.")
    await run_analysis(session, one, book, script(
        ("read_rows", {"row_keys": ["cash"]}),
        ("plan_claims", {"claims": [dict(key="cash", left="s1")]}),
        ("finish", {"drafts": [value("cash", "s1", 27000000)]}),
    ))
    current = (await session.history()).restore()
    back = command(current, "back", Navigate(target=state.active, switch=False))
    await session.commit(back, Reply(text=""))
    previously = await session.history()
    assert await run_analysis(session, answer.request, book, script()) == answer
    assert await session.history() == previously
    with pytest.raises(ValueError):
        previously.restore().shown_point(2)
    show = command(previously.restore(), "explicit", back.action, question="Show the prior list.")
    for invalid in (
        show.model_copy(update={"parent": state.active}),
        show.model_copy(update={"action": Navigate(target=state.active, switch=True)}),
        show.model_copy(update={"action": Navigate(target=active.active, switch=False)}),
    ):
        with pytest.raises(Conflict):
            await session.redisplay(invalid, source_key="list", book=book)
    reader.denied.add(A)
    with pytest.raises(PermissionError):
        await session.redisplay(show, source_key="list", book=book)
    reader.denied.clear()
    assert await session.history() == previously
    assert await session.redisplay(show, source_key="list", book=book) == answer
    cold = restart(saver, reader)
    restored = (await cold.history()).restore()
    assert restored.active == active.active
    assert restored.viewed == restored.displayed_at == state.active
    assert restored.shown_point(2) == before and restored.shown_point(1) == later
    assert restored.current.facts[0] == edit.apply(before)
    with pytest.raises(Conflict):
        await cold.redisplay(show, source_key="one", book=book)
    with pytest.raises(Conflict):
        await cold.commit(show, Reply(text=""))
    follow = command(restored, "second", question="Откуда второе значение?")
    result = await run_analysis(cold, follow, book, script(
        ("read_rows", {"row_keys": ["cash"]}),
        ("plan_claims", {"claims": [dict(key="second", left="s1")]}),
        ("finish", {"drafts": [value("second", "s1", 16000000)]}),
    ))
    assert result.reply.evidence[0].fact == before
    assert await cold.redisplay(show, source_key="list", book=book) == answer
    assert (await cold.history()).restore().display.shown == ("2047",)
    altered = (await cold.history()).model_dump(mode="json")
    altered["turns"][-2]["redisplay_of"] = "one"
    with pytest.raises(Conflict):
        Journal.read(json.dumps(altered)).restore()


async def test_only_one_writer_advances_the_live_parent(listed):
    session, book, answer, saver, reader = listed
    state = (await session.history()).restore()
    show = command(state, "show", Navigate(target=state.active, switch=False))
    awaitable = session.redisplay(show, source_key=answer.request.key, book=book)
    move = command(state, "view", show.action)
    other = restart(saver, reader)
    other._lock = session._lock
    results = await asyncio.gather(
        awaitable, other.commit(move, Reply(text="")), return_exceptions=True,
    )
    assert sum(isinstance(r, Conflict) for r in results) == 1
    assert (await session.history()).restore().revision == state.revision + 1
