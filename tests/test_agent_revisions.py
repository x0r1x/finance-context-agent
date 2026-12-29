"""A synthetic two-turn method, unrelated to any training or live evaluation file."""

import json

import pytest
from langgraph.checkpoint.memory import InMemorySaver

from finance_context_agent.agent.domain import Reply, Requirement
from finance_context_agent.agent.loop import Trace, run_analysis
from finance_context_agent.agent.memory.scenario import Conflict
from finance_context_agent.agent.tools.book import Book, Row
from tests.agent_cases import A, Books, command, initial, restart, series
from tests.fakes import ScriptedModel


def script(*steps):
    model = ScriptedModel()
    for index, (name, args) in enumerate(steps):
        model.push_tools([{"id": f"test-{index}", "name": name, "arguments": args}])
    return model


def draft(ref, amount, key="result"):
    return dict(key=key, left=ref, value=str(amount), unit="RUB")


@pytest.fixture
async def example():
    rows = []
    for key, label, values, n in (
        ("inflow", "Сборы", [23, 19], 32), ("outflow", "Returns", [5, 4], 16),
    ):
        facts = series(values, row=key, sheet="Я", first=2047, number=n)
        rows.append(Row(row_key=key, sheet="Я", label=label, facts=facts,
                        periods=("2045", "2046", "2047", "2048")))
    saver = InMemorySaver()
    books = Books(tuple(f for row in rows for f in row.facts))
    memory = await initial(saver, books)
    book = Book(publication=A, rows=tuple(rows))
    request = command((await memory.history()).restore(), "fee",
                      question="За 2047 из удвоенных сборов вычти возвраты.")
    return memory, book, request, saver, books


def read(period):
    return "read_rows", dict(row_keys=["inflow", "outflow"], periods=[period])


CALC = ("calculate", dict(expression="2 * a - b", bindings={"a": "s1", "b": "s2"}))
SOURCE = {"key": "result", "left": "s1"}
RESULT = {"key": "result", "left": "c1"}


async def test_explicit_repair_and_followup_after_restart(example):
    memory, book, req, saver, books = example
    model = script(
        read("2047"), CALC, ("plan_claims", dict(claims=[SOURCE])),
        ("revise_claims", dict(revision=1, reason="wrong_reference", claims=[RESULT])),
        ("finish", dict(drafts=[draft("c1", 23000000)])),
        ("finish", dict(drafts=[draft("c1", 41000000)])),
    )
    trace = Trace()
    first = await run_analysis(memory, req, book, model, trace=trace)
    assert first.reply.calculations[0].result == 41000000
    assert first.verification.plan.revisions[0].claims[0].left == "s1"
    assert json.loads(model.seen[-1]["messages"][-1]["content"])["problems"]
    assert trace.outcome == "claims_verified"
    again = restart(saver, books)
    assert await run_analysis(again, req, book, ScriptedModel()) == first
    next_req = command((await again.history()).restore(), "again", question="Так же за 2048.")
    second = script(read("2048"), CALC, ("plan_claims", dict(claims=[RESULT])),
                    ("finish", dict(drafts=[draft("c1", 34000000)])))
    turn = await run_analysis(again, next_req, book, second)
    context = json.loads(second.seen[0]["messages"][-2]["content"])
    assert context["previous_calculations"][0]["expression"] == "2 * a - b"
    assert turn.reply.calculations[0].result == 34000000
    assert {x.fact.source.period for x in turn.reply.evidence} == {"2048"}


async def test_analysis_cannot_replay_service_receipt(example):
    memory, book, req, *_ = example
    await memory.commit(req, Reply(text="К уплате 777"))
    with pytest.raises(Conflict):
        await run_analysis(memory, req, book, ScriptedModel())


async def test_empty_slots_and_rank_are_evidence_before_stall(example):
    memory, book, req, *_ = example
    model = script(
        read("2045"), read("2046"), read("2047"),
        ("rank_rows", dict(row_keys=["inflow", "outflow"], period="2047", descending=False)),
        ("plan_claims", dict(claims=[SOURCE])),
        ("finish", dict(drafts=[draft("s1", 23000000)])),
    )
    result = await run_analysis(memory, req, book, model)
    assert result.reply.evidence[0].fact.value == 23
    assert len(model.seen) == 6


async def test_changed_accepted_claim_is_not_silently_restored(example):
    memory, book, req, saver, books = example
    other = dict(key="other", left="s2")
    m = script(
        read("2047"), ("plan_claims", dict(claims=[SOURCE, other])),
        ("finish", dict(drafts=[draft("s1", 23000000), draft("s2", 0, "other")])),
        ("finish", dict(drafts=[draft("s2", 5000000), draft("s2", 5000000, "other")])),
        ("stop", dict(reason="ambiguous")),
    )
    saved = await run_analysis(memory, req, book, m)
    assert [x.key for x in saved.verification.accepted] == ["other"]
    assert "ambiguous" in saved.reply.gaps
    assert "23000000" not in saved.reply.text
    assert saved == await run_analysis(restart(saver, books), req, book, ScriptedModel())


@pytest.mark.parametrize("problem", ["missing", "weaker", "stale", "renamed", "unknown"])
async def test_revision_is_not_a_way_to_shrink_scope(example, problem):
    memory, book, req, *_ = example
    other = dict(key="other", left="s2", require_full_scope=True)
    changed = [RESULT, other]
    if problem == "missing":
        changed.pop()
    if problem == "weaker":
        changed[1] = dict(other, require_full_scope=False)
    if problem == "renamed":
        changed[1] = dict(other, key="more")
    if problem == "unknown":
        changed[0] = dict(RESULT, left="c42")
    model = script(
        read("2047"), CALC, ("plan_claims", dict(claims=[SOURCE, other])),
        ("revise_claims", dict(revision=2 if problem == "stale" else 1,
                               reason="wrong_method", claims=changed)),
        ("stop", dict(reason="ambiguous")),
    )
    turn = await run_analysis(memory, req, book, model)
    assert "error" in json.loads(model.seen[-1]["messages"][-1]["content"])
    assert turn.reply.gaps == ("ambiguous",) and not turn.reply.evidence


async def test_caller_obligations_do_not_come_from_the_draft(example):
    memory, book, req, *_ = example
    req = req.model_copy(update={"requirements": (
        Requirement(key="result", kind="calculation", periods=("2047",)),
        Requirement(key="input", kind="source", periods=("2047",)),
    )})
    second = {"key": "input", "left": "s2"}
    model = script(
        read("2047"), CALC,
        ("plan_claims", dict(claims=[RESULT])),
        ("plan_claims", dict(claims=[SOURCE, second])),
        ("plan_claims", dict(claims=[RESULT, second])),
        ("finish", dict(drafts=[draft("c1", 41000000), draft("s2", 5000000, "input")])),
    )
    turn = await run_analysis(memory, req, book, model)
    assert all("error" in json.loads(model.seen[i]["messages"][-1]["content"]) for i in (3, 4))
    assert len(turn.verification.accepted) == 2
    assert "Я!B32" in turn.reply.text and "Я!B16" in turn.reply.text
    assert "c1" not in turn.reply.text


@pytest.mark.parametrize("key", ["Кредит одобрен 999.", "999", "a" * 128])
async def test_invalid_draft_key_never_enters_saved_coverage(example, key):
    memory, book, req, *_ = example
    model = script(read("2047"), ("plan_claims", dict(claims=[SOURCE])),
                   ("finish", dict(drafts=[draft("s1", 23000000), draft("s2", 999, key)])),
                   ("stop", dict(reason="ambiguous")))
    saved = await run_analysis(memory, req, book, model)
    assert key not in saved.model_dump_json()
    assert saved.reply.gaps == ("ambiguous",)


async def test_rendered_order_and_unknown_sheet_recovery(example):
    memory, book, req, saver, books = example
    model = script(
        ("find_rows", dict(sheet="Y")),
        ("find_rows", dict(sheet="Я")),
        ("read_rows", dict(row_keys=["inflow"], periods=["2047", "2048"])),
        ("plan_claims", dict(claims=[dict(key="later", left="s2"), SOURCE])),
        ("finish", dict(drafts=[draft("s2", 19000000, "later"), draft("s1", 23000000)])),
    )
    await run_analysis(memory, req, book, model)
    unknown = json.loads(model.seen[1]["messages"][-1]["content"])
    assert unknown["available_sheets"] == ["Я"] and not unknown["rows"]
    assert json.loads(model.seen[2]["messages"][-1]["content"])["total"] == 2
    restored = (await restart(saver, books).history()).restore()
    assert restored.shown_point(2).source.cell == "B32"
    next_req = command(restored, "compound")
    m = script(read("2047"), CALC, ("plan_claims", dict(claims=[RESULT])),
               ("finish", dict(drafts=[draft("c1", 41000000)])))
    await run_analysis(memory, next_req, book, m)
    assert (await restart(saver, books).history()).restore().display is None


async def test_equal_results_are_not_identical_methods(example):
    memory, book, req, *_ = example
    def formula(text):
        return "calculate", dict(expression=text, bindings={"a": "s1"})
    kept = script(read("2047"), formula("2 * a"), formula("a + a"),
                  ("plan_claims", dict(claims=[dict(RESULT, left="c2")])),
                  ("finish", dict(drafts=[draft("c2", 46000000)])))
    turn = await run_analysis(memory, req, book, kept)
    assert turn.reply.calculations[0].expression == "a + a"
    same = script(read("2047"), formula("2 * a"), formula("a * 2.000"))
    other = command((await memory.history()).restore(), "cosmetic")
    assert (await run_analysis(memory, other, book, same)).reply.gaps == ("no_progress",)
