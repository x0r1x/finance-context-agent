"""A shared fact handle is not a choice between two ranking operations."""

import pytest

from finance_context_agent.agent.domain import Amend, Ranking, Reply, Requirement
from finance_context_agent.agent.memory.history import Journal, Turn
from finance_context_agent.agent.tools import investigation
from finance_context_agent.agent.tools.operations import execute, parse, schemas
from finance_context_agent.agent.verify.claims import Draft, Plan
from finance_context_agent.agent.verify.rendering import render, upgrade_ranked_reply
from finance_context_agent.agent.verify.selection import named_in_request
from tests.agent_cases import change, command
from tests.test_position_consumers import PUB, point, row
from tests.test_position_consumers_replay import investigation as start
from tests.test_position_consumers_replay import selection_args


@pytest.fixture
def ranked_plan(monkeypatch):
    # The consumers branch also runs before the proof adapter is installed.
    # Supply just its plan field for these display tests. Never fake a proof.
    if "rankings" not in Plan.model_fields:
        class RankedPlan(Plan):
            rankings: tuple[Ranking, ...] = ()

        monkeypatch.setattr(investigation, "Plan", RankedPlan)


async def searches(*, partial=True, gap_row=1):
    facts = tuple(
        point(cell, "EUR", sheet="Leases", period="2053", row=key, number=value)
        for cell, key, value in (("R12", "alpha", "5"), ("R25", "beta", "6"),
                                 ("R41", "gamma", "14"))
    )
    rows = [row(f, label=f"Rent {f.source.row_key}") for f in facts]
    if partial:
        rows[gap_row] = rows[gap_row].model_copy(update={"gaps": ("incomplete schedule",)})
    run = await start(*facts, rows=tuple(rows))
    run.request = command((await run.turn.history()).restore(), "rent",
                          question="Где арендные платежи за 2053 год выше? Укажи выборку.")
    for i, keys in enumerate((["beta", "gamma"], ["alpha", "gamma", "beta"]), 1):
        result = await execute(run, parse("rank_rows", {
            "period": "2053", "row_keys": keys, "limit": 1,
        }))
        assert result["ranking"]["id"] == i
        missing = partial and facts[gap_row].source.row_key in keys
        assert result["ranking"]["complete_for_filter"] is not missing
        assert [p["id"] for p in result["observations"]] == ["s1"]
    return run


async def answer(run, *ids):
    claims = [dict(key=f"rent{i}", left="s1") for i in range(len(ids))]
    drafts = tuple(Draft(**c, value="14", unit="EUR") for c in claims)
    for claim, index in zip(claims, ids, strict=True):
        if index is not None:
            claim["ranking_id"] = index
    await execute(run, parse("plan_claims", {"claims": claims}))
    report = run.check(drafts)
    assert len(report.plan.rankings) == 2
    return render(report)


async def after_edit(run, reply):
    # Exercise T0 independently of the HTTP verifier.
    journal = (await run.turn.history()).append(
        Turn(request=run.request, job_id=PUB.job_id, reply=reply),
    )
    a, b, c = run.version.facts
    edit = change(a, 15)
    req = command(journal.restore(), "increase", Amend(changes=(edit,)))
    journal = journal.append(Turn(request=req, job_id=PUB.job_id, reply=Reply(text="OK")),
                             proposed=(edit.apply(a), b, c))
    restored = Journal.read(journal.model_dump_json())
    assert restored.find(run.request).reply == reply
    return restored.restore()


@pytest.mark.usefixtures("ranked_plan")
@pytest.mark.parametrize("index", [1, 2, None])
@pytest.mark.parametrize("partial", [True, False])
async def test_overlapping_searches_keep_the_chosen_domain_or_ask_which_to_rerun(index, partial):
    run = await searches(partial=partial)
    a, b, c = run.version.facts
    reply = await answer(run, index)
    assert ("Охват неполный" in reply.text) == partial
    assert ("Leases!R12" in reply.text) == (index != 1)
    state = await after_edit(run, reply)
    view = state.display
    assert state.shown_point(1) == c
    assert state.current.reuse(view.selection) == (c,)
    if index:
        assert not reply.gaps and not view.comparisons
        selected = view.ranking_for(1)
        assert selected == view.selection
        assert selected.scope == tuple(
            f.source.reference for f in ((b, c) if index == 1 else (a, c, b))
        )
        assert selected.ranking.complete is not partial
        winner = c if index == 1 else a
        assert state.current.reselect(selected).references == (winner.source.reference,)
    else:
        assert reply.gaps == ("ambiguous_ranking",) and "Уточните" in reply.text
        assert [len(s.ranking.scope) for s in view.comparisons] == [2, 3]
        assert all(s.lines == (1,) and s.ranking.complete != partial for s in view.comparisons)
        with pytest.raises(ValueError, match="ambiguous"):
            view.ranking_for(1)
        with pytest.raises(ValueError, match="condition"):
            state.current.reselect(view.selection)


@pytest.mark.usefixtures("ranked_plan")
@pytest.mark.parametrize("index", [1, 2, None])
async def test_only_the_wider_search_has_a_gap(index):
    run = await searches(gap_row=0)
    reply = await answer(run, index)
    assert reply.text.count("Охват неполный") == (0 if index == 1 else 1)
    if index is None:
        assert [r.ranking.complete for r in reply.display.comparisons] == [True, False]
    else:
        assert reply.display.ranking_for(1).ranking.complete == (index == 1)


@pytest.mark.usefixtures("ranked_plan")
async def test_both_results_are_linked_in_answer_order_even_for_one_shared_fact():
    run = await searches()
    a, _, c = run.version.facts
    reply = await answer(run, 2, 1)
    assert reply.text.count("Охват неполный") == 2
    assert not reply.gaps
    state = await after_edit(run, reply)
    assert state.shown_point(1) == state.shown_point(2) == c
    for line, winner in ((1, a), (2, c)):
        original = state.display.ranking_for(line)
        assert state.current.reuse(original) == (c,)
        assert state.current.reselect(original).references == (winner.source.reference,)
    with pytest.raises(ValueError):
        state.display.ranking_for(3)
    with pytest.raises(ValueError, match="scope"):
        await execute(run, parse("revise_claims", {
            "revision": 1, "reason": "wrong_reference", "claims": [
                dict(key="rent0", left="s1", ranking_id=1),
                dict(key="rent1", left="s1", ranking_id=2),
            ],
        }))


@pytest.mark.usefixtures("ranked_plan")
async def test_direct_value_keeps_its_own_place_beside_a_ranked_result_after_restart():
    run = await searches()
    a, _, c = run.version.facts
    await execute(run, parse("read_rows", {"row_keys": ["alpha"]}))
    await execute(run, parse("plan_claims", {"claims": [
        dict(key="input", left="s2"), dict(key="ranked", left="s1", ranking_id=1),
    ]}))
    report = run.check((Draft(key="ranked", left="s1", value="14", unit="EUR"),
                        Draft(key="input", left="s2", value="5", unit="EUR")))
    reply = render(report)
    assert "Охват неполный" in reply.text
    state = await after_edit(run, reply)
    assert state.shown_point(1) == a and state.shown_point(2) == c
    with pytest.raises(ValueError, match="missing"):
        state.display.ranking_for(1)
    assert state.display.ranking_for(2).ranking.row_keys == ("beta", "gamma")
    first, second = report.plan.rankings
    wrong = first.model_copy(update={"bound_claims": ("input",)})
    plan = report.plan.model_copy(update={"rankings": (wrong, second)})
    with pytest.raises(ValueError, match="ranking binding"):
        render(report.model_copy(update={"plan": plan}))


@pytest.mark.usefixtures("ranked_plan")
async def test_same_amount_or_candidate_outside_the_limit_cannot_supply_a_different_scope():
    a, b, c = facts = tuple(
        point(cell, "USD", sheet="Costs", period="2039", row=key, number=value)
        for cell, key, value in (("Q91", "net", "8"), ("Q60", "gross", "8"),
                                 ("Q24", "other", "4"))
    )
    rows = tuple(row(f, label=f.source.row_key) for f in facts)
    run = await start(*facts, rows=rows)
    run.request = command((await run.turn.history()).restore(), "lowest",
                          question="Show the lowest fee by group for 2039.")
    for order in ((a, b), (b, a), (b, c)):
        await execute(run, parse("rank_rows", {
            "row_keys": [f.source.row_key for f in order], "period": "2039",
            "descending": False, "limit": 1,
        }))
    for invalid in (2, 3, 4):
        with pytest.raises(ValueError, match="ranking"):
            await answer(run, invalid)
    claims = [dict(key="lowest", left="s1", ranking_id=1)]
    await execute(run, parse("plan_claims", {"claims": claims}))
    reply = render(run.check((Draft(key="lowest", left="s1", value="8", unit="USD"),)))
    assert reply.display.ranking_for(1).references == (a.source.reference,)
    assert "равенстве" in reply.text and "возрастанию" in reply.text
    assert "Q24" not in reply.text


def test_ranking_id_is_an_optional_plan_argument_not_a_draft_override():
    tools = {t["function"]["name"]: t["function"]["parameters"] for t in schemas()}
    for name in ("plan_claims", "revise_claims"):
        intent = tools[name]["$defs"]["Intent"]
        assert "ranking_id" in intent["properties"] and "ranking_id" not in intent["required"]
        for wrong in (0, -1, True, "1"):
            with pytest.raises(ValueError, match="ranking_id"):
                parse(name, dict(claims=[dict(key="fee", left="s1", ranking_id=wrong)]))
    with pytest.raises(ValueError, match="ranking_id"):
        parse("finish", dict(drafts=[dict(key="fee", left="s1", ranking_id=1)]))


@pytest.mark.usefixtures("ranked_plan")
@pytest.mark.parametrize("count", [1, 2])
@pytest.mark.parametrize("read_first", [False, True])
async def test_exact_list_does_not_acquire_an_exploratory_filter(count, read_first):
    facts = tuple(point(cell, "GBP", period="2057", row=key, number=v) for cell, key, v in (
        ("AC31", "yard", "8"), ("AC19", "depot", "11"), ("AC53", "port", "19"),
    ))
    run = await start(*facts)
    winner = facts[-1]
    run.request = run.request.model_copy(update={
        "question": "Покажи платёж по порту." if read_first else "Quote the port fee.",
        "requirements": (Requirement(key="port", kind="source",
                                     references=(winner.source.reference,)),),
    })
    direct = parse("read_rows", selection_args(winner))
    if read_first:
        await execute(run, direct)
    for rows in [["port", "yard"], ["yard", "depot", "port"]][:count]:
        await execute(run, parse("rank_rows", {"row_keys": rows, "period": "2057", "limit": 1}))
    if not read_first:
        await execute(run, direct)
    await execute(run, parse("plan_claims", {"claims": [dict(key="port", left="s1")]}))
    report = run.check((Draft(key="port", left="s1", value="19", unit="GBP"),))
    assert len(report.plan.rankings) == count
    reply = render(report)
    if count == 2:
        first, second = report.plan.rankings
        missing = first.model_copy(update={"direct_claims": ()})
        changed = report.plan.model_copy(update={"rankings": (missing, second)})
        with pytest.raises(ValueError, match="direct source"):
            render(report.model_copy(update={"plan": changed}))
    state = await after_edit(run, reply)
    assert state.shown_point(1) == winner
    assert state.current.reuse(state.display.selection) == (winner,)
    assert not reply.gaps and not state.display.comparisons
    assert "Сравнивались" not in reply.text
    with pytest.raises(ValueError, match="condition"):
        state.current.reselect(state.display.selection)
    with pytest.raises(ValueError, match="missing"):
        state.display.ranking_for(1)


@pytest.mark.usefixtures("ranked_plan")
@pytest.mark.parametrize("bound", [True, False])
async def test_a_reference_or_a_read_alone_cannot_suppress_a_scope_warning(bound):
    run = await searches()
    winner = run.version.facts[-1]
    if bound:
        target = Requirement(key="rent0", kind="source", references=(winner.source.reference,))
        run.request = run.request.model_copy(update={"requirements": (target,)})
    else:
        await execute(run, parse("read_rows", selection_args(winner)))
    reply = await answer(run, None)
    assert reply.gaps == ("ambiguous_ranking",)
    assert len(reply.display.comparisons) == 2


@pytest.mark.usefixtures("ranked_plan")
@pytest.mark.parametrize("question, quote, direct", [
    ("Укажи затраты по gamma.", "gamma", True),
    ("Quote only the fee for gamma.", "Quote only the fee for gamma.", True),
    ("Где затраты ниже?", None, False),
    ("Show the largest fee.", None, False),
    ("Сравни gamma и beta.", "gamma", False),
    ("Which is higher, gamma or beta?", "gamma", False),
    ("Укажи аренду за 2053 год.", "аренду", False),
])
async def test_re_reading_a_winner_does_not_establish_a_direct_request(question, quote, direct):
    run = await searches()
    winner = run.version.facts[-1]
    req = Requirement(key="rent0", kind="source", references=(winner.source.reference,),
                      source_quote=quote)
    run.request = run.request.model_copy(update={"requirements": (req,), "question": question})
    await execute(run, parse("read_rows", selection_args(winner)))
    reply = await answer(run, None)
    state = await after_edit(run, reply)
    assert state.shown_point(1) == winner
    assert reply.gaps == (() if direct else ("ambiguous_ranking",))
    assert len(state.display.comparisons) == (0 if direct else 2)
    assert reply.text.count("Охват неполный") == (0 if direct else 2)


async def test_a_name_inside_a_prohibition_cannot_identify_a_requested_list():
    run = await searches()
    source = run.sources["s1"]
    for text in ("Quote the fee. Do not quote gamma.", "Укажи платёж. Не показывай gamma."):
        assert not named_in_request(text, source, quote="gamma", book=run.book)
    assert named_in_request("Quote gamma.", source, quote="gamma", book=run.book)


@pytest.mark.usefixtures("ranked_plan")
@pytest.mark.parametrize("lang", ["ru", "en"])
@pytest.mark.parametrize("exclude_first", [False, True])
@pytest.mark.parametrize("two", [False, True])
async def test_a_direct_list_keeps_its_order_across_an_exclusion_and_an_edit(
    lang, exclude_first, two,
):
    run = await searches()
    _, second, winner = run.version.facts
    members = (winner, second) if two else (winner,)
    positive, negative = {
        "ru": ("Укажи только gamma", "alpha не выводи"),
        "en": ("Quote only gamma", "do not quote alpha"),
    }[lang]
    if two:
        positive += ", beta"
    clauses = (negative, positive) if exclude_first else (positive, negative)
    question = ", ".join(clauses)
    requirements = tuple(Requirement(
        key=p.source.row_key, kind="source", references=(p.source.reference,),
        source_sets=((p.source.row_key,),), source_quote=question,
    ) for p in members)
    run.request = run.request.model_copy(update={
        "question": question, "requirements": requirements, "excluded_rows": ("alpha",),
    })
    for fact in members:
        await execute(run, parse("read_rows", selection_args(fact)))
    claims = [dict(key=f.source.row_key, left=f"s{i}") for i, f in enumerate(members, 1)]
    await execute(run, parse("plan_claims", {"claims": claims}))
    report = run.check(tuple(Draft(**c, value=str(f.value), unit="EUR")
                             for c, f in zip(claims, members, strict=True)))
    reply = render(report, request=run.request)
    assert not reply.gaps and "R12" not in reply.text
    state = await after_edit(run, reply)
    assert not state.display.comparisons
    assert state.current.reuse(state.display.selection) == members
    assert tuple(state.shown_point(i + 1) for i in range(len(members))) == members
    with pytest.raises(ValueError, match="condition"):
        state.current.reselect(state.display.selection)


@pytest.mark.parametrize("text", [
    "Which is higher, gamma or beta, without alpha?",
    "Что выше, gamma или beta, без alpha?",
    "Не выводи alpha, beta, gamma.",
    "Do not quote alpha, beta, gamma.",
    "Не выводи alpha, Rent beta и gamma.",
    "Do not quote alpha, Rent beta and gamma.",
])
async def test_a_comma_cannot_turn_a_candidate_or_a_prohibition_into_a_request(text):
    run = await searches()
    assert not named_in_request(text, run.sources["s1"], quote="gamma", book=run.book)


@pytest.mark.parametrize("text", [
    "Не выводи alpha, покажи Rent beta и gamma.",
    "Do not quote alpha, show Rent beta and gamma.",
])
async def test_positive_action_after_an_excluded_item_can_govern_more_than_one_name(text):
    run = await searches()
    assert named_in_request(text, run.sources["s1"], quote="gamma", book=run.book)


@pytest.mark.usefixtures("ranked_plan")
@pytest.mark.parametrize("direct", [False, True])
async def test_upgrade_requires_original_receipt_and_independent_support_for_a_direct_list(direct):
    run = await searches()
    winner = run.version.facts[-1]
    req = Requirement(key="rent0", kind="source", references=(winner.source.reference,),
                      source_sets=(("gamma",),))
    text = "Укажи gamma." if direct else "Где затраты выше?"
    run.request = run.request.model_copy(update={"requirements": (req,), "question": text})
    await execute(run, parse("read_rows", selection_args(winner)))
    await execute(run, parse("plan_claims", {"claims": [dict(key="rent0", left="s1")]}))
    report = run.check((Draft(key="rent0", left="s1", value="14", unit="EUR"),))
    ranks = tuple(r.model_copy(update={"direct_claims": ("rent0",), "direct_quotes": ()})
                  for r in report.plan.rankings)
    legacy = report.model_copy(update={"plan": report.plan.model_copy(update={"rankings": ranks})})
    original = render(legacy)
    assert not original.gaps and not original.display.comparisons
    damaged = original.model_copy(update={"text": original.text + "!"})
    assert upgrade_ranked_reply(legacy, run.request, damaged) == damaged
    restored = upgrade_ranked_reply(legacy, run.request, original)
    assert restored == render(legacy, request=run.request)
    assert restored.gaps == (() if direct else ("ambiguous_ranking",))
    assert len(restored.display.comparisons) == (0 if direct else 2)


@pytest.mark.usefixtures("ranked_plan")
async def test_a_direct_reference_requires_its_original_quote_and_no_added_ranking():
    run = await searches()
    winner = run.version.facts[-1]
    req = Requirement(key="rent0", kind="source", references=(winner.source.reference,),
                      source_sets=(("gamma",),), source_quote="gamma")
    run.request = run.request.model_copy(update={"requirements": (req,),
                                                 "question": "Quote the fee for gamma."})
    await execute(run, parse("read_rows", selection_args(winner)))
    with pytest.raises(ValueError, match="direct request"):
        await answer(run, 2)
    reply = await answer(run, None)
    report = run.check((Draft(key="rent0", left="s1", value="14", unit="EUR"),))
    assert render(report, request=run.request) == reply
    for update in ({"question": "Compare gamma to beta."},
                   {"requirements": (req.model_copy(update={"source_quote": None}),)}):
        with pytest.raises(ValueError, match="direct source"):
            render(report, request=run.request.model_copy(update=update))


@pytest.mark.usefixtures("ranked_plan")
async def test_a_group_caption_is_not_a_unique_requested_point():
    facts = tuple(point(cell, "EUR", period="2053", row=key, number=value)
                  for cell, key, value in (("J4", "air", "5"), ("J12", "land", "9"),
                                           ("J21", "sea", "12")))
    run = await start(*facts, rows=tuple(row(f, label="Доставка") for f in facts))
    req = Requirement(key="rent0", kind="source", references=(facts[-1].source.reference,),
                      source_quote="Доставка")
    run.request = run.request.model_copy(update={"question": "Доставка за 2053 год.",
                                                 "requirements": (req,)})
    await execute(run, parse("read_rows", selection_args(facts[-1])))
    for keys in [["air", "sea"], ["land", "sea"]]:
        await execute(run, parse("rank_rows", {"row_keys": keys, "period": "2053", "limit": 1}))
    await execute(run, parse("plan_claims", {"claims": [dict(key="rent0", left="s1")]}))
    report = run.check((Draft(key="rent0", left="s1", value="12", unit="EUR"),))
    assert render(report).gaps == ("ambiguous_ranking",)


@pytest.mark.usefixtures("ranked_plan")
async def test_explicit_source_and_selected_rank_can_show_the_same_position_twice():
    run = await searches()
    first, _, winner = run.version.facts
    run.request = run.request.model_copy(update={"requirements": tuple(
        Requirement(key=k, kind="source", references=(winner.source.reference,))
        for k in ("direct", "ranked")
    )})
    await execute(run, parse("read_rows", selection_args(winner)))
    await execute(run, parse("plan_claims", {"claims": [
        dict(key="direct", left="s1"), dict(key="ranked", left="s1", ranking_id=2),
    ]}))
    report = run.check(tuple(Draft(key=k, left="s1", value="14", unit="EUR")
                             for k in ("ranked", "direct")))
    reply = render(report)
    assert reply.text.count("Охват неполный") == 1 and not reply.gaps
    state = await after_edit(run, reply)
    assert state.shown_point(1) == state.shown_point(2) == winner
    with pytest.raises(ValueError, match="missing"):
        state.display.ranking_for(1)
    result = state.current.reselect(state.display.ranking_for(2))
    assert result.references == (first.source.reference,)


@pytest.mark.usefixtures("ranked_plan")
async def test_pre_binding_proof_reproduces_original_before_adding_new_warnings():
    run = await searches()
    await execute(run, parse("plan_claims", {"claims": [dict(key="old", left="s1")]}))
    report = run.check((Draft(key="old", left="s1", value="14", unit="EUR"),))
    ranks = tuple(r.model_copy(update={"bound_claims": None}) for r in report.plan.rankings)
    legacy = report.model_copy(update={"plan": report.plan.model_copy(update={"rankings": ranks})})
    original = render(legacy)
    assert not original.gaps and not original.display.comparisons
    assert "Сравнивались" not in original.text
    restored = render(legacy, request=run.request)
    assert restored.gaps == ("ambiguous_ranking",)
    assert restored.text.count("Охват неполный") == 2
