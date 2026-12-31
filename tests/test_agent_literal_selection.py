"""Literal scope is independent of the analyst, the interpreter and loading order."""

import json

import pytest
from langgraph.checkpoint.memory import InMemorySaver

from finance_context_agent.agent.adapters.analyst import conversation, selection_context
from finance_context_agent.agent.loop import run_analysis, run_question
from finance_context_agent.agent.memory.scenario import Conflict
from finance_context_agent.agent.tools.book import Book, MissingPoint, Row
from finance_context_agent.agent.verify.claims import Source
from finance_context_agent.agent.verify.locators import Locators, ordinal
from finance_context_agent.agent.verify.question import LocatorMismatch, check_inputs
from tests.agent_cases import A, Books, command, initial, restart, series
from tests.test_agent_loop import script


@pytest.fixture
async def rent():
    # Equal amounts. Use a different sheet, coordinates and year from the other cases.
    points = series([6, 6], first=2058, row="lease", sheet="North", number=29, col="S", unit="CAD")
    saver = InMemorySaver()
    reader = Books(points)
    memory = await initial(saver, reader)
    row = Row(sheet="North", row_key="lease", label="Аренда", facts=points)
    return memory, Book(publication=A, rows=[row]), saver, reader


async def ask(memory, book, question, ids, *, bind=True, key="test"):
    req = command((await memory.history()).restore(), key, question=question)
    claims = [dict(key=f"target_{i}", left=f"s{item}") for i, item in enumerate(ids, 1)]
    targets = [dict(quote=question, kind="source", inputs=[index]) for index in ids]
    steps = [("bind_question", dict(question=question, targets=targets))] if bind else []
    drafts = [dict(**claim, value="6000000", unit="CAD") for claim in claims]
    model = script(
        *steps, ("read_rows", dict(row_keys=["lease"])), ("plan_claims", dict(claims=claims)),
        ("finish", dict(drafts=drafts)), ("stop", dict(reason="insufficient_data")),
    )
    run = run_question if bind else run_analysis
    return req, await run(memory, req, book, model)


@pytest.mark.parametrize("bind", [False, True])
@pytest.mark.parametrize("question, accepted", [
    ("Покажи аренду за 2058 в CAD из S29", True),
    ("Show lease from North!$S$29 in CAD for 2058", True),
    ("Show lease from South!S29 in CAD for 2058", False),
    ("Покажи аренду за 2058 в CAD из T29", False),
    ("Show lease in GBP for 2058", False),
    ("Покажи аренду S29 за 2058 в рублях.", False),
    ("Покажи аренду S29 за 2058 в долларах США.", False),
    ("Show lease S29 in Thai baht", False),
    ("Show lease S29 in ZMW", False),
    ("Show lease S29 in XYZ", False),
    ("Show lease S29 in $", False),
    ("Переведи аренду из CAD в RUB.", False),
    ("Convert the amount from CAD to USD.", False),
    ("Try lease from $S$29 in CAD.", True),
    ("Покажи аренду в CAD за 2059", False),
    ("Аренда, без T29", True),
    ("Аренда, без S29", False),
    ("Show lease, exclude CAD", False),
    ("Show lease, exclude EUR", True),
    ("Аренда без НДС за 2058 год", True),
    ("Аренда без НДС за 2059 год", False),
    ("Show lease without discounts for 2058", True),
    ("Show lease without discounts for 2059", False),
    ("Show lease without S29 in CAD", False),
])
async def test_facts_cannot_replace_explicit_conditions(rent, bind, question, accepted):
    memory, book, saver, reader = rent
    req, turn = await ask(memory, book, question, [1], bind=bind)
    assert bool(turn.reply.evidence) is accepted
    assert ("6000000 CAD" in turn.reply.text) is accepted
    assert (turn.request_coverage == "contract_met") == (accepted and bind)
    again = restart(saver, reader)
    run = run_question if bind else run_analysis
    assert await run(again, req, book, script()) == turn


@pytest.mark.parametrize("order", [(1, 2), (2, 1)])
@pytest.mark.parametrize("reference", [1, 2])
@pytest.mark.parametrize("follow", [
    "Укажите адрес и валюту второй показанной суммы.", "Where is the second one?",
    "Откуда вторая сумма?", "Which cell is the second charge from?",
])
async def test_next_question_uses_the_display_when_values_are_equal(rent, order, reference, follow):
    memory, book, saver, reader = rent
    _, turn = await ask(memory, book, "Show both payments.", order)
    assert turn.request_coverage == "contract_met"
    again = restart(saver, reader)
    req, turn = await ask(again, book, follow, [reference], key="next")
    if order[1] == reference:
        assert turn.request_coverage == "contract_met"
        assert book.rows[0].facts[reference - 1].source.cell in turn.reply.text
        assert turn.verification.plan.selection_check.prior == turn.reply.evidence[0].fact.source
    else:
        assert not turn.reply.evidence and "6000000" not in turn.reply.text
    assert await run_question(restart(saver, reader), req, book, script()) == turn


@pytest.mark.parametrize("question", [
    "Покажи обе суммы, сначала 2059 год.", "Show both amounts, 2059 first.",
    "Show both amounts, first 2059.", "Покажи обе суммы, начни с T29.",
])
@pytest.mark.parametrize("order", [(2, 1), (1, 2)])
async def test_first_locator_constrains_only_the_first_result(rent, question, order):
    memory, book, saver, reader = rent
    req, turn = await ask(memory, book, question, order)
    if order[0] == 2:
        assert turn.request_coverage == "contract_met"
        assert turn.reply.display.shown == ("2059", "2058")
    else:
        assert not turn.reply.evidence and turn.request_coverage != "contract_met"
    assert await run_question(restart(saver, reader), req, book, script()) == turn


@pytest.mark.parametrize("question", [
    "Покажи обе суммы за 2059 год, сначала в CAD.", "Show both for 2059, CAD first.",
])
def test_an_ordered_currency_does_not_release_a_common_year(question):
    scope = Locators.read(question)
    point = series([1], first=2059, unit="CAD")[0].source
    scope.check(point, 0, 2)
    scope.check(point.model_copy(update={"unit": "USD"}), 1, 2)
    with pytest.raises(ValueError, match="year"):
        scope.check(point.model_copy(update={"period": "2058"}), 1, 2)


@pytest.mark.parametrize("question", ["Покажи второй квартал", "Show the second quarter"])
def test_calendar_ordinal_does_not_select_a_previous_position(question):
    assert ordinal(question, presentation=True) is None


@pytest.mark.parametrize("missing", [True, False])
async def test_missing_member_does_not_hide_the_other_or_affect_a_direct_request(rent, missing):
    memory, book, saver, reader = rent
    if missing:
        gap = MissingPoint(
            sheet="North", row_key="lease", period="2059", cell="T29",
            reason="масштаб хранения не подтверждён",
        )
        row = book.rows[0].model_copy(update={"facts": book.rows[0].facts[:1]})
        book = book.model_copy(update={"rows": (row,), "missing": (gap,)})
    req, turn = await ask(memory, book, "Покажи обе суммы.", [1])
    assert turn.request_coverage == "partial"
    assert "S29" in turn.reply.text and "6000000 CAD" in turn.reply.text
    assert ("T29 — масштаб хранения не подтверждён" in turn.reply.text) is missing
    again = restart(saver, reader)
    assert await run_question(again, req, book, script()) == turn
    _, one = await ask(again, book, "Покажи только S29.", [1], key="direct")
    assert one.request_coverage == "contract_met" and "T29" not in one.reply.text


@pytest.mark.parametrize("question", [
    "Покажи первый транш за первый квартал.", "Try the first quarter Q1",
    "Норма 1,3 и коэффициент 2,5", "Баланс за 12 месяцев", "Show debt at a rate of 2%",
    "Try all EBITDA, IRR, VAT and FCF", "Покажи НДС в EBITDA", "VAT in FCF",
])
def test_non_selectors_are_not_cells_counts_or_display_references(question):
    assert ordinal(question) is None
    scope = Locators.read(question)
    assert not scope.cells and not scope.units and scope.count is None


@pytest.mark.parametrize("text,code", [
    ("в рублях", "RUB"), ("в руб.", "RUB"), ("in rubles", "RUB"), ("в ₽", "RUB"),
    ("в долларах США", "USD"), ("in US dollars", "USD"), ("в евро", "EUR"),
    ("in THB", "THB"), ("в ZMW", "ZMW"), ("in TRY", "TRY"),
])
def test_currency_names_require_the_corresponding_unit(text, code):
    scope = Locators.read(text)
    assert scope.units == (code,)
    point = series([1], first=2059, unit=code)[0].source
    scope.check(point)
    with pytest.raises(ValueError, match="unit"):
        scope.check(point.model_copy(update={"unit": "NZD"}))


@pytest.mark.parametrize("text", ["in $", "в долларах", "in dollars", "in XYZ"])
def test_ambiguous_or_unknown_currency_is_not_usd(text):
    with pytest.raises(ValueError, match="unit"):
        Locators.read(text).check(series([1], first=2059, unit="USD")[0].source)


async def test_archive_keeps_the_question_but_cannot_seed_a_wrong_display(rent):
    memory, book, _, _ = rent
    await ask(memory, book, "Show both payments.", [2, 1], key="before")
    await ask(memory, book, "Show T29.", [2], key="after")
    journal = await memory.history()
    last = journal.turns[-1]
    question = "Where is the second?"
    old = last.model_copy(update={
        "request": last.request.model_copy(update={"question": question}),
        "verification": last.verification.model_copy(update={
            "plan": last.verification.plan.model_copy(update={"selection_check": None}),
        }),
    })
    archived = journal.model_copy(update={"turns": (*journal.turns[:-1], old)})
    raw = archived.model_dump_json()
    state, disputed = selection_context(archived)
    assert state.display is None and disputed == {"after"}
    messages = conversation(archived, state.current, "Continue.")
    assert messages[-3]["content"] == question
    prior = json.loads(messages[-4]["content"])
    assert "T29" in prior["text"] and prior["display"]["shown"] == ["2059", "2058"]
    answer = json.loads(messages[-2]["content"])
    assert answer["request_coverage"] == "unresolved"
    assert "6000000" not in answer["text"] and "display" not in answer
    assert archived.model_dump_json() == raw


@pytest.mark.parametrize("question, locator", [
    ("Сколько за 2062 год?", "за 2062 год"),
    ("Show the payment from Y87.", "для ячейки Y87"),
])
async def test_slice_limit_is_specific_replayable_and_preserves_display(rent, question, locator):
    memory, book, saver, reader = rent
    await ask(memory, book, "Show both amounts.", [2, 1], key="show")
    req, turn = await ask(memory, book, question, [2], key="missing")
    assert turn.reply.text == f"В просмотренном срезе нет подтверждения {locator}."
    assert not turn.reply.evidence and turn.reply.display is None
    again = restart(saver, reader)
    assert await run_question(again, req, book, script()) == turn
    assert (await again.history()).restore().shown_point(2).source.cell == "S29"
    _, following = await ask(again, book, "Where is the second?", [1], key="next")
    assert following.request_coverage == "contract_met" and "S29" in following.reply.text
    another = book.publication.model_copy(update={"publisher": "next"})
    with pytest.raises(Conflict):
        await run_question(again, req, book.model_copy(update={"publication": another}), script())


async def compute(rent, text, index, *, bind, mixed=False):
    memory, book, saver, reader = rent
    req = command((await memory.history()).restore(), "calc", question=text)
    targets = [dict(quote=text, kind="calculation", inputs=[index])]
    claims = [dict(key="target_1", left="c1")]
    drafts = [dict(**claims[0], value="12000000", unit="CAD")]
    if mixed:
        targets.append(dict(quote=text, kind="source", inputs=[2]))
        claims.append(dict(key="target_2", left="s2"))
        drafts.append(dict(**claims[1], value="6000000", unit="CAD"))
    steps = [("bind_question", dict(question=text, targets=targets))] if bind else []
    model = script(
        *steps, ("read_rows", dict(row_keys=["lease"])),
        ("calculate", dict(expression="x * 2", bindings={"x": f"s{index}"})),
        ("plan_claims", dict(claims=claims)), ("finish", dict(drafts=drafts)),
        ("stop", dict(reason="insufficient_data")),
    )
    runner = run_question if bind else run_analysis
    turn = await runner(memory, req, book, model)
    assert await runner(restart(saver, reader), req, book, script()) == turn
    return turn


@pytest.mark.parametrize("bind", [False, True])
@pytest.mark.parametrize("text,index,allowed", [
    ("Удвой аренду за 2058 год.", 1, True),
    ("Удвой аренду за 2058 год.", 2, False),
    ("Double the amount in T29.", 1, False),
    ("Double the amount in T29.", 2, True),
    ("Удвой сумму в GBP.", 1, False),
    ("Удвой сумму в рублях.", 1, False),
    ("Double the amount in THB.", 1, False),
    ("Double the amount in CAD.", 1, True),
])
async def test_literal_constraints_govern_calculation_inputs(rent, bind, text, index, allowed):
    turn = await compute(rent, text, index, bind=bind)
    assert bool(turn.reply.evidence) is allowed
    assert ("12000000 CAD" in turn.reply.text) is allowed
    assert (turn.request_coverage == "contract_met") == (bind and allowed)


@pytest.mark.parametrize("bind", [False, True])
async def test_wrong_operand_cannot_suppress_an_independent_quote(rent, bind):
    turn = await compute(rent, "Удвой сумму из S29. Покажи T29.", 2, bind=bind, mixed=True)
    assert turn.request_coverage == "partial"
    assert "12000000" not in turn.reply.text and not turn.reply.calculations
    assert "T29" in turn.reply.text and "6000000 CAD" in turn.reply.text
    assert "не подтверждён выбор исходных данных" in turn.reply.text


async def test_correct_operation_and_separate_quote_are_both_displayed(rent):
    turn = await compute(rent, "Удвой сумму из S29. Покажи T29.", 1, bind=True, mixed=True)
    assert turn.request_coverage == "contract_met"
    assert "12000000 CAD" in turn.reply.text and "6000000 CAD" in turn.reply.text
    assert len(turn.reply.evidence) == 2


@pytest.mark.parametrize("bind", [False, True])
@pytest.mark.parametrize("verb,allowed", [("Add", False), ("Сложи", False), ("Show", True)])
async def test_two_direct_claims_cannot_discharge_a_sum(rent, bind, verb, allowed):
    memory, book, saver, reader = rent
    question = "Сложи S29 и T29." if verb == "Сложи" else f"{verb} S29 and T29."
    req, turn = await ask(memory, book, question, [1, 2], bind=bind)
    assert bool(turn.reply.evidence) is allowed
    assert (turn.request_coverage == "contract_met") == (bind and allowed)
    runner = run_question if bind else run_analysis
    assert await runner(restart(saver, reader), req, book, script()) == turn


@pytest.mark.parametrize("bind", [False, True])
@pytest.mark.parametrize("question,index,allowed", [
    ("Сложи обе суммы за 2058 год.", 2, True),
    ("Сложи обе суммы за 2058 год.", 3, False),
    ("Sum both amounts for 2058 only.", 2, True),
    ("Sum both amounts for 2058 only.", 3, False),
    ("Add S29 for 2058 and T31 for 2059.", 3, True),
    ("Add S29 for 2058 and T31 for 2059.", 2, False),
    ("Сложи только S29 и S31.", 2, True),
    ("Сложи только S29 и S31.", 1, False),
    ("Нужна сумма S29 и S31.", 1, False),
    ("Add S29 and S31 for 2058.", 1, False),
    ("Add S29 and S31 for 2058.", 0, False),
    ("Add S29 and S31. Show S44.", 2, True),
    ("Сложи только S29 и S31.", 4, False),
    ("Sum both amounts for 2058 only.", 4, False),
    ("Аренда + Топливо, обе за 2058 год.", 3, False),
    ("Only for 2058, rent + fuel.", 3, False),
    ("Rent 2058 + fuel 2059.", 3, True),
    ("Топливо за 2058 + Аренда за 2059.", 3, False),
    ("Сложи Топливо за 2058 и Аренду за 2059.", 3, False),
])
async def test_all_operands_must_respect_the_shared_period(bind, question, index, allowed):
    first = series([8], row="rent", first=2058, number=29, col="S", unit="CAD")
    other = series([4, 7], row="fuel", first=2058, number=31, col="S", unit="CAD")
    saver = InMemorySaver()
    extra = series([5], row="tax", first=2058, number=44, col="S", unit="CAD")
    reader = Books(first + other + extra)
    memory = await initial(saver, reader)
    book = Book(publication=A, rows=[
        Row(sheet="Прогноз", row_key="rent", label="Аренда", facts=first),
        Row(sheet="Прогноз", row_key="fuel", label="Топливо", facts=other),
        Row(sheet="Прогноз", row_key="tax", label="Налог", facts=extra),
    ])
    req = command((await memory.history()).restore(), "sum", question=question)
    claim = dict(key="target_1", left="c1")
    ids = [1, 2, 4] if index == 4 else [1, index] if index > 1 else [1]
    target = dict(quote=question, kind="calculation", inputs=ids)
    targets = [target]
    total = ("16000000", "8000000", "12000000", "15000000", "17000000")[index]
    claims = [claim]
    drafts = [dict(**claim, value=total, unit="CAD")]
    if "Show S44" in question:
        targets.append(dict(quote=question, kind="source", inputs=[4]))
        claims.append(dict(key="target_2", left="s4"))
        drafts.append(dict(**claims[-1], value="5000000", unit="CAD"))
    steps = [("bind_question", dict(question=question, targets=targets))] if bind else []
    # First-use order differs from lexicographic order of variable names.
    calc = dict(expression="y+x", bindings={"x": f"s{index}", "y": "s1"},
                expected_periods={"y": "2058", "x": "2059" if index == 3 else "2058"})
    if index == 4:
        calc = dict(expression="y+x+z", bindings={"y": "s1", "x": "s2", "z": "s4"})
    if index < 2:
        calc = dict(expression="y" if index else "y+y", bindings={"y": "s1"})
    model = script(
        *steps, ("read_rows", dict(row_keys=["rent", "fuel", "tax"])),
        ("calculate", calc),
        ("plan_claims", dict(claims=claims)),
        ("finish", dict(drafts=drafts)),
        ("stop", dict(reason="insufficient_data")),
    )
    runner = run_question if bind else run_analysis
    turn = await runner(memory, req, book, model)
    assert bool(turn.reply.evidence) is allowed
    assert (f"{total} CAD" in turn.reply.text) is allowed
    assert ("5000000 CAD" in turn.reply.text and "S44" in turn.reply.text) == (len(claims) == 2)
    assert (turn.request_coverage == "contract_met") == (bind and allowed)
    assert await runner(restart(saver, reader), req, book, script()) == turn


def test_period_comparison_allows_only_an_appropriate_prior_and_shared_unit():
    past, current = [
        Source(key=f"s{i}", position=f.source, label="Lease")
        for i, f in enumerate(series([4, 7], row="rent", first=2058, unit="CAD"), 1)
    ]
    scope = Locators.read("Growth in CAD for 2059")
    check_inputs(scope, (current, past), 0, 1)
    for updates in ({"row_key": "tax"}, {"unit": "GBP"}, {"period": "2057"}):
        wrong = past.model_copy(update={"position": past.position.model_copy(update=updates)})
        with pytest.raises(LocatorMismatch):
            check_inputs(scope, (current, wrong), 0, 1)
    for scope in (Locators.read("Рост только за 2059"), Locators.read("Total in CAD for 2059")):
        with pytest.raises(LocatorMismatch):
            check_inputs(scope, (current, past), 0, 1)
    other = past.model_copy(update={"position": past.position.model_copy(update={"unit": "GBP"})})
    with pytest.raises(LocatorMismatch):
        check_inputs(Locators.read("Both in CAD"), (current, other), 0, 1)
    check_inputs(Locators.read("One ratio from these inputs"), (current, past), 0, 1)


@pytest.mark.parametrize("collision", ["none", "missing", "active"])
@pytest.mark.parametrize("qualified", [False, True])
async def test_located_gap_can_cross_rows_only_when_unambiguous(rent, collision, qualified):
    memory, book, saver, reader = rent
    cell = "T29" if collision == "active" else "X12"
    gap = MissingPoint(
        sheet="West", row_key="fee", cell=cell, period="2058",
        reason="масштаб хранения не подтверждён",
    )
    missing = (gap,)
    if collision == "missing":
        missing += (gap.model_copy(update={"sheet": "North"}),)
    book = book.model_copy(update={"missing": missing})
    where = f"West!{cell}" if qualified else cell
    req, answer = await ask(memory, book, f"Покажи обе суммы из S29 и {where}.", [1])
    assert answer.request_coverage == "partial"
    assert "S29" in answer.reply.text and "6000000 CAD" in answer.reply.text
    expected = qualified or collision == "none"
    assert (f"West!{cell}" in answer.reply.text) == expected
    assert answer.verification.plan.selection_check.missing == ((gap,) if expected else ())
    assert await run_question(restart(saver, reader), req, book, script()) == answer
