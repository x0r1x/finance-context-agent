"""A synthetic two-turn method, unrelated to any training or live evaluation file."""

import json

import pytest
from langgraph.checkpoint.memory import InMemorySaver

from finance_context_agent.agent.domain import Evidence, Reply, Requirement
from finance_context_agent.agent.loop import Trace, run_analysis
from finance_context_agent.agent.memory.history import Journal
from finance_context_agent.agent.memory.scenario import Conflict
from finance_context_agent.agent.tools.book import Book, Row
from finance_context_agent.agent.verify.claims import Claim, Draft, Plan, Source
from finance_context_agent.agent.verify.evidence import cite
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
    req = req.model_copy(update={"question": "Покажи сборы за 2048 и 2047 в этом порядке."})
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


async def test_free_proposal_cannot_show_a_different_year_as_the_answer(example):
    memory, book, req, saver, books = example
    model = script(
        ("read_rows", dict(row_keys=["inflow"], periods=["2047", "2048"])),
        ("plan_claims", dict(claims=[dict(key="later", left="s2"), SOURCE])),
        ("finish", dict(drafts=[draft("s2", 19000000, "later"), draft("s1", 23000000)])),
        ("stop", dict(reason="insufficient_data")),
    )
    result = await run_analysis(memory, req, book, model)
    assert not result.reply.evidence and "19000000" not in result.reply.text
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


@pytest.mark.parametrize("explicit", ["free", "unbound", "unresolved", "bound"])
async def test_facts_do_not_establish_request_coverage(example, explicit):
    memory, book, req, saver, books = example
    target = Requirement(key="result", kind="source", periods=("2047",),
                         source_sets=() if explicit == "unbound" else (("inflow",),))
    req = req.model_copy(update={
        "question": "Только сборы, возвраты не включай.",
        "requirements": () if explicit == "free" else (target,),
        "unresolved_conditions": ("method",) if explicit == "unresolved" else (),
    })
    ref, amount = ("s2", 5000000) if explicit == "unbound" else ("s1", 23000000)
    model = script(read("2047"), ("plan_claims", dict(claims=[dict(SOURCE, left=ref)])),
                   ("finish", dict(drafts=[draft(ref, amount)])))
    trace = Trace()
    t = await run_analysis(memory, req, book, model, trace=trace)
    assert trace.outcome == "claims_verified"
    expected = {"bound": "contract_met", "free": "unassessed"}.get(explicit, "unresolved")
    assert t.request_coverage == trace.request_coverage == expected
    if expected == "unresolved":
        assert t.reply.gaps == ("unconfirmed_request",) and t.reply.display is None
        assert str(amount) not in t.reply.text and "Уточните" in t.reply.text
    else:
        assert str(amount) in t.reply.text and not t.reply.gaps
    replay = Trace()
    assert await run_analysis(restart(saver, books), req, book, ScriptedModel(), trace=replay) == t
    assert replay.request_coverage == expected


@pytest.mark.parametrize("constraint", ["positive", "negative", "operand"])
async def test_forbidden_or_wrong_metric_never_reaches_the_answer(example, constraint):
    memory, book, req, saver, books = example
    allowed = (("inflow",),) if constraint == "positive" else (("outflow",), ("inflow",))
    target = Requirement(key="result", kind="source", periods=("2047",),
                         source_sets=allowed)
    req = req.model_copy(update={
        "question": "Show only receipts for 2047. Exclude returns.",
        "requirements": (target,),
        "excluded_rows": () if constraint == "positive" else ("outflow",),
    })
    bad = RESULT if constraint == "operand" else dict(SOURCE, left="s2")
    model = script(
        read("2047"), CALC, ("plan_claims", dict(claims=[bad])),
        ("plan_claims", dict(claims=[SOURCE])),
        ("finish", dict(drafts=[draft("s1", 23000000)])),
    )
    saved = await run_analysis(memory, req, book, model)
    error = json.loads(model.seen[3]["messages"][-1]["content"])["error"]
    assert ("wrong source" if constraint == "positive" else "excluded source") in error
    assert "23000000" in saved.reply.text and "Returns" not in saved.reply.text
    assert saved.request_coverage == "contract_met"
    changed = req.model_copy(update={"excluded_rows": ("inflow",)})
    with pytest.raises(Conflict):
        await run_analysis(restart(saver, books), changed, book, ScriptedModel())


@pytest.mark.parametrize("extra", [
    {"key": "extra"}, {"key": "bad key"}, {"unit": ["RUB"]},
])
async def test_rebind_swapped_inputs_and_do_not_restore_disputed_value(example, extra):
    memory, book, req, saver, books = example
    other = dict(key="second", left="s2")
    fixed = [other, SOURCE]
    model = script(
        read("2047"),
        ("plan_claims", dict(claims=[dict(SOURCE, left="s2"), dict(other, left="s1")])),
        ("revise_claims", dict(revision=1, reason="wrong_reference", claims=fixed)),
        ("finish", dict(drafts=[draft("s1", 23000000), draft("s2", 0, "second")])),
        ("finish", dict(drafts=[draft("s2", 5000000), dict(draft("s1", 1, "extra"), **extra)])),
        ("finish", dict(drafts=[draft("s2", 5000000, "second")])),
        ("stop", dict(reason="ambiguous")),
    )
    saved = await run_analysis(memory, req, book, model)
    assert [d.key for d in saved.verification.accepted] == ["second"]
    assert saved.request_coverage == "partial"
    assert "23000000" not in saved.reply.text and "5000000" in saved.reply.text
    assert await run_analysis(restart(saver, books), req, book, ScriptedModel()) == saved


async def test_contract_at_direct_commit_and_restore(example):
    memory, book, req, _, _ = example
    source = Requirement(key="result", kind="source", periods=("2047",),
                         source_sets=(("inflow",),))
    valid = req.model_copy(update={"requirements": (source,)})
    state = (await memory.history()).restore().current
    point = state.point("inflow", "2047")
    link = cite(book, state, Evidence(version=state.number, fact=point))
    plan = Plan(origin=memory.origin(valid, state), render_version=2, claims=[Claim(**SOURCE)],
                sources=[Source(key="s1", position=point.source, label=link.label)])
    supplied = dict(plan=plan, book=book, citations={"s1": link},
                    calculations=(), drafts=(Draft(**draft("s1", 23000000)),))
    for changes in [
        {"periods": ("2048",)}, {"kind": "calculation"}, {"source_sets": (("outflow",),)},
        {"key": "unrelated"},
    ]:
        bad = valid.model_copy(update={"requirements": (source.model_copy(update=changes),)})
        with pytest.raises(ValueError):
            await memory.commit_verified(bad, **supplied)
    missing = source.model_copy(update={"key": "second"})
    incomplete = valid.model_copy(update={"requirements": (source, missing)})
    with pytest.raises(ValueError, match="every requested key"):
        await memory.commit_verified(incomplete, **supplied)
    kept = await memory.commit_verified(valid, **supplied)
    assert kept.request_coverage == "contract_met"
    journal = (await memory.history()).model_dump(mode="json")
    request = journal["turns"][-1]["request"]
    request["requirements"][0]["periods"] = ["2048"]
    with pytest.raises(ValueError, match="periods"):
        Journal.read(json.dumps(journal)).restore()
    request["requirements"][0]["periods"] = ["2047"]
    del request["excluded_rows"], request["unresolved_conditions"]
    del request["requirements"][0]["source_sets"]
    with pytest.raises(ValueError):
        Journal.read(json.dumps(journal)).restore()
    journal["format_version"] = 1
    del journal["legacy_turns"]
    for turn in journal["turns"]:
        del turn["question_check"]
    old = Journal.read(json.dumps(journal))
    old.restore()
    assert old.turns[-1].request_coverage == "unresolved"
    assert "23000000" not in old.turns[-1].reply.text
    assert Journal.read(old.model_dump_json()) == old


async def test_permitted_alternative_inputs_keep_the_calculation(example):
    memory, book, req, saver, books = example
    target = Requirement(
        key="result", kind="calculation", periods=("2047",),
        source_sets=(("settled",), ("outflow", "inflow")),
    )
    req = req.model_copy(update={"requirements": (target,)})
    model = script(
        read("2047"), CALC, ("plan_claims", dict(claims=[RESULT])),
        ("finish", dict(drafts=[draft("c1", 41000000)])),
    )
    saved = await run_analysis(memory, req, book, model)
    assert saved.request_coverage == "contract_met"
    assert "41000000" in saved.reply.text and not saved.reply.gaps
    assert saved == await run_analysis(restart(saver, books), req, book, ScriptedModel())


async def test_reordering_alone_is_not_a_revision(example):
    memory, book, req, *_ = example
    other = dict(key="second", left="s2")
    model = script(
        read("2047"), ("plan_claims", dict(claims=[SOURCE, other])),
        ("revise_claims", dict(revision=1, reason="wrong_reference", claims=[other, SOURCE])),
        ("stop", dict(reason="ambiguous")),
    )
    saved = await run_analysis(memory, req, book, model)
    assert "repeated plan" in model.seen[-1]["messages"][-1]["content"]
    assert saved.verification is None and not saved.reply.evidence


@pytest.mark.parametrize("periods", [("2047",), ("2048", "2047")])
async def test_subtraction_roles_survive_reordering_of_sources(example, periods):
    memory, book, req, saver, books = example
    same_row = len(periods) == 2
    required = Requirement(
        key="delta", kind="difference", periods=periods,
        source_sets=(("inflow",),) if same_row else (("inflow", "outflow"),),
    )
    question = "Сборы 2048 минус сборы 2047" if same_row else "Receipts minus returns"
    req = req.model_copy(update={"requirements": (required,), "question": question})
    rows = ["inflow"] if same_row else ["outflow", "inflow"]
    initial = dict(key="delta", left="s1", right="s2", operation="difference")
    corrected = dict(initial, left="s2", right="s1")
    value = "-4000000" if same_row else "18000000"
    model = script(
        ("read_rows", dict(row_keys=rows, periods=sorted(periods))),
        ("plan_claims", dict(claims=[dict(initial, cross_period=same_row)])),
        ("revise_claims", dict(revision=1, reason="wrong_reference",
                               claims=[dict(corrected, cross_period=same_row)])),
        ("finish", dict(drafts=[dict(corrected, value=value, unit="RUB",
                                     direction="lower" if same_row else "higher")])),
    )
    first = await run_analysis(memory, req, book, model)
    assert "wrong operand" in model.seen[2]["messages"][-1]["content"]
    assert first.request_coverage == "contract_met"
    assert value in first.reply.text
    assert await run_analysis(restart(saver, books), req, book, ScriptedModel()) == first
