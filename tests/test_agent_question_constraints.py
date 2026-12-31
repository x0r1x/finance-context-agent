"""A grounded source is insufficient if the question's operator or role was dropped."""

import json

import pytest
from langgraph.checkpoint.memory import InMemorySaver

from finance_context_agent.agent.domain import Evidence, Position, Requirement
from finance_context_agent.agent.loop import run_question
from finance_context_agent.agent.memory.history import Journal
from finance_context_agent.agent.tools.book import Book, Row
from finance_context_agent.agent.verify.claims import Claim, Draft, Plan, Source
from finance_context_agent.agent.verify.evidence import cite
from finance_context_agent.agent.verify.obligations import check_plan
from tests.agent_cases import A, Books, command, initial, restart, series
from tests.test_agent_loop import script, value
from tests.test_agent_question import bind


@pytest.fixture
async def charges():
    rows = []
    for key, label, amount, number in (
        ("insurance", "Страховые взносы", 7, 43),
        ("lease", "Аренда", 19, 12),
    ):
        facts = series([amount], row=key, sheet="Северо-Запад", first=2051, number=number)
        rows.append(Row(row_key=key, sheet="Северо-Запад", label=label, facts=facts))
    reader = Books(tuple(f for row in rows for f in row.facts))
    saver = InMemorySaver()
    memory = await initial(saver, reader)
    request = command((await memory.history()).restore(), "payments")
    return memory, request, Book(publication=A, rows=rows), restart(saver, reader)


@pytest.mark.parametrize("left, right", [("Аренда", "Страховые взносы"), ("Lease", "Insurance")])
@pytest.mark.parametrize("sign", ["−", "-", "+", ">"])
async def test_two_source_quotes_cannot_erase_an_operator(charges, left, right, sign):
    memory, request, book, cold = charges
    question = request.model_copy(update={"question": f"{left} {sign} {right}"})
    model = script(bind(question, 2, targets=[
        dict(quote=left, kind="source", inputs=[2]),
        dict(quote=right, kind="source", inputs=[1]),
    ]), ("stop", {"reason": "ambiguous"}))
    withheld = await run_question(memory, question, book, model)
    assert withheld.reply.gaps == ("ambiguous",)
    assert not withheld.verification and not withheld.reply.evidence
    assert await run_question(cold, question, book, script()) == withheld


@pytest.mark.parametrize("text, proposal", [
    ("Lease - Insurance", dict(kind="source", inputs=[2])),
    ("Аренда − Страховые взносы", dict(kind="difference", inputs=[1, 2])),
    ("Lease+Insurance", dict(kind="difference", inputs=[2, 1])),
    ("Аренда > Страховые взносы", dict(kind="comparison", comparator="lt", inputs=[2, 1])),
    ("Lease>Insurance", dict(kind="comparison", comparator="gt", inputs=[1, 2])),
    ("Lease − Insurance + Lease", dict(kind="difference", inputs=[2, 1])),
    ("Actual lease only, exclude the plan", dict(kind="source", inputs=[2])),
])
async def test_full_quote_does_not_prove_the_operation_or_an_unknown_role(charges, text, proposal):
    memory, request, book, cold = charges
    question = request.model_copy(update={"question": text})
    model = script(bind(question, 2, targets=[dict(quote=text, **proposal)]),
                   ("stop", {"reason": "ambiguous"}))
    answer = await run_question(memory, question, book, model)
    assert answer.reply.gaps == ("ambiguous",) and not answer.verification
    assert await run_question(cold, question, book, script()) == answer


READ = ("read_rows", dict(row_keys=["lease", "insurance"]))


@pytest.mark.parametrize("quote, expression", [
    ("Отдельно страховые взносы.", "Аренда − Страховые взносы"),
    ("Quote insurance.", "Lease - Insurance"),
])
async def test_one_requested_quote_and_one_operation_survive_replay(charges, quote, expression):
    memory, request, book, cold = charges
    question = request.model_copy(update={"question": f"{quote} {expression}"})
    claim = dict(key="target_2", left="s1", right="s2", operation="difference")
    model = script(
        bind(question, 2, targets=[
            dict(quote=quote, kind="source", inputs=[1]),
            dict(quote=expression, kind="difference", inputs=[2, 1]),
        ]),
        READ, ("plan_claims", dict(claims=[dict(key="target_1", left="s2"), claim])),
        ("finish", dict(drafts=[
            value("target_1", "s2", 7000000),
            dict(claim, value="12000000", unit="RUB", direction="higher"),
        ])),
    )
    result = await run_question(memory, question, book, model)
    assert result.request_coverage == "contract_met"
    assert "7000000 RUB" in result.reply.text and "12000000 RUB" in result.reply.text
    assert await run_question(cold, question, book, script()) == result
    raw = (await cold.history()).model_dump(mode="json")
    raw["turns"][-1]["request"]["question"] = quote + " Insurance - Lease"
    with pytest.raises(ValueError, match="operand order"):
        Journal.read(json.dumps(raw)).restore()


@pytest.mark.parametrize("text, source, operands", [
    ("Lease - Insurance", 1, [2, 1]),
    ("Quote insurance. Lease - Insurance", 2, [2, 1]),
    ("Отдельно членские взносы. Аренда − Страховые взносы", 1, [2, 1]),
    ("Quote insurance. Lease - Insurance", 1, [1, 2]),
    ("Quote insurance. Lease + Insurance", 1, [2, 1]),
])
async def test_separate_quote_cannot_mask_a_bad_selection(charges, text, source, operands):
    memory, request, book, _ = charges
    question = request.model_copy(update={"question": text})
    model = script(bind(question, 2, targets=[
        dict(quote=text, kind="source", inputs=[source]),
        dict(quote=text, kind="difference", inputs=operands),
    ]), ("stop", {"reason": "ambiguous"}))
    result = await run_question(memory, question, book, model)
    assert not result.verification and result.reply.gaps == ("ambiguous",)


@pytest.mark.parametrize("text, operation", [
    ("Аренда − Страховые взносы", "difference"),
    ("Lease - Insurance", "difference"),
    ("Lease>Insurance", ">"),
    ("Аренда > Страховые взносы", ">"),
])
async def test_correct_order_uses_the_question_not_catalogue_order(charges, text, operation):
    memory, request, book, cold = charges
    question = request.model_copy(update={"question": text})
    predicate = operation == ">"
    target = dict(kind="comparison", comparator="gt") if predicate else dict(kind="difference")
    claim = dict(key="target_1", left="s1", right="s2", operation=operation)
    result = (dict(holds=True) if predicate
              else dict(value="12000000", unit="RUB", direction="higher"))
    model = script(
        bind(question, 2, targets=[dict(quote=text, inputs=[2, 1], **target)]),
        READ, ("plan_claims", dict(claims=[claim])),
        ("finish", dict(drafts=[dict(claim, **result)])),
    )
    saved = await run_question(memory, question, book, model)
    assert saved.request_coverage == "contract_met"
    assert ("да" if predicate else "12000000 RUB") in saved.reply.text
    assert saved.reply.text.index("B12, 2051") < saved.reply.text.index("B43, 2051")
    assert await run_question(cold, question, book, script()) == saved


@pytest.mark.parametrize("incorrect", ["z-a", "a+z", "(z+a)*1", "z+a+a"])
async def test_calculation_method_and_order_are_checked_at_commit_and_restore(charges, incorrect):
    memory, request, book, cold = charges
    text = "Lease + Insurance" if incorrect == "a+z" else "Аренда + Страховые взносы"
    question = request.model_copy(update={"question": text})
    target = dict(quote=text, kind="calculation", inputs=[2, 1])
    bindings = dict(z="s1", a="s2")
    model = script(
        bind(question, 2, targets=[target]), READ,
        ("calculate", dict(expression=incorrect, bindings=bindings)),
        ("plan_claims", dict(claims=[dict(key="target_1", left="c1")])),
        ("calculate", dict(expression="z + a", bindings=bindings)),
        ("plan_claims", dict(claims=[dict(key="target_1", left="c2")])),
        ("finish", dict(drafts=[value("target_1", "c2", 26000000)])),
    )
    saved = await run_question(memory, question, book, model)
    assert "error" in json.loads(model.seen[4]["messages"][-1]["content"])
    assert saved.request_coverage == "contract_met"
    assert "26000000 RUB" in saved.reply.text
    assert [c.expression for c in saved.reply.calculations] == ["z + a"]
    assert await run_question(cold, question, book, script()) == saved
    raw = (await cold.history()).model_dump(mode="json")
    raw["turns"][-1]["request"]["question"] = text.replace("+", "−")
    with pytest.raises(ValueError, match="wrong calculation"):
        Journal.read(json.dumps(raw)).restore()


async def test_direct_commit_cannot_accept_the_two_sources_in_place_of_a_difference(charges):
    memory, request, book, cold = charges
    before = await memory.history()
    state = before.restore().current
    items, claims, sources, drafts = [], [], [], []
    citations = {}
    for index, row in enumerate(reversed(book.rows), 1):
        key, ref = f"item_{index}", f"s{index}"
        fact, = row.facts
        items.append(Requirement(key=key, kind="source", source_sets=((row.row_key,),)))
        sources.append(Source(key=ref, position=fact.source, label=row.label))
        citations[ref] = cite(book, state, Evidence(version=state.number, fact=fact))
        claims.append(Claim(key=key, left=ref))
        drafts.append(Draft(**value(key, ref, int(fact.value * fact.source.scale))))
    plan = Plan(origin=memory.origin(request, state), sources=sources, claims=claims)
    supplied = dict(
        plan=plan, citations=citations, book=book, drafts=tuple(drafts), calculations=(),
    )
    bad = request.model_copy(update={"question": "Lease - Insurance", "requirements": tuple(items)})
    with pytest.raises(ValueError, match="operator"):
        await memory.commit_verified(bad, **supplied)
    assert await memory.history() == before
    good = bad.model_copy(update={"question": "Lease and Insurance"})
    saved = await memory.commit_verified(good, **supplied)
    assert saved.request_coverage == "contract_met"
    assert await cold.commit_verified(good, **supplied) == saved


@pytest.mark.parametrize("text", [
    "Аренда на листе Северо-Запад?", "Lease at 2051-12-31", "Аренда на 31-12-2051",
])
async def test_hyphenated_sheet_name_or_date_is_not_a_difference(charges, text):
    memory, request, book, cold = charges
    question = request.model_copy(update={"question": text})
    model = script(
        bind(question, 2), READ,
        ("plan_claims", dict(claims=[dict(key="target_1", left="s1")])),
        ("finish", dict(drafts=[value("target_1", "s1", 19000000)])),
    )
    answer = await run_question(memory, question, book, model)
    assert answer.request_coverage == "contract_met"
    assert await run_question(cold, question, book, script()) == answer


class _Published(Position):
    """Supply the next reader's confirmed role on the legacy controlled fixture too."""

    role_state: str = "confirmed"
    role: str


def _source(row, role):
    data = row.facts[0].source.model_dump(exclude={"role", "role_state"})
    return Source(key=row.row_key, label=row.label, position=_Published(role=role, **data))


@pytest.mark.parametrize("both, delta", [
    ("Покажи факт и план", "Факт минус план"),
    ("Show actual and plan", "Actual minus plan"),
])
async def test_two_named_roles_and_their_difference_are_distinct_obligations(charges, both, delta):
    memory, request, book, _ = charges
    origin = memory.origin(request, (await memory.history()).restore().current)
    rows = tuple(r.model_copy(update={"label": "Expense"}) for r in book.rows)
    a, b = _source(rows[0], "actual"), _source(rows[1], "plan")
    for question, wrong_question, claims, items in [
        (both, delta, [Claim(key=s.key, left=s.key) for s in (a, b)],
         [Requirement(key=s.key, kind="source", source_sets=((s.key,),)) for s in (a, b)]),
        (delta, both, [Claim(key="net", left=a.key, right=b.key, operation="difference")],
         [Requirement(key="net", kind="difference", source_sets=((a.key, b.key),))]),
    ]:
        req = request.model_copy(update={"question": question, "requirements": tuple(items)})
        plan = Plan(origin=origin, sources=[b, a], claims=claims)
        check_plan(req, plan)
        with pytest.raises(ValueError):
            check_plan(req.model_copy(update={"question": wrong_question}), plan)
        swapped = (_source(rows[0], "plan"), _source(rows[1], "actual"))
        with pytest.raises(ValueError, match="role"):
            check_plan(req, plan.model_copy(update={"sources": swapped}))


@pytest.mark.parametrize("text, expected, forbidden", [
    ("Фактическая аренда, план не включай", "actual", "plan"),
    ("Аренда, план не   включайте", "actual", "plan"),
    ("Аренда без плана", "actual", "plan"),
    ("Actual lease, do not include the budget", "actual", "plan"),
    ("Planned insurance, exclude actuals", "plan", "actual"),
    ("Покажи плановые взносы, без факта", "plan", "actual"),
])
async def test_confirmed_role_is_checked_even_when_not_repeated_in_the_contract(
    charges, text, expected, forbidden,
):
    memory, request, book, _ = charges
    row = book.rows[0 if expected == "plan" else 1]
    item = Requirement(key="claim", kind="source", source_sets=((row.row_key,),))
    request = request.model_copy(update={"question": text, "requirements": (item,)})
    origin = memory.origin(request, (await memory.history()).restore().current)

    def plan(role):
        source = _source(row, role)
        return Plan(origin=origin, claims=[Claim(key=item.key, left=source.key)], sources=[source])

    check_plan(request, plan(expected))
    with pytest.raises(ValueError, match="role"):
        check_plan(request, plan(forbidden))
