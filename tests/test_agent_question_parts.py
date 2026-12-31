"""A single proposal must not hide an independent request or invert a prohibition."""

import json

import pytest
from langgraph.checkpoint.memory import InMemorySaver

from finance_context_agent.agent.domain import Requirement
from finance_context_agent.agent.loop import run_question
from finance_context_agent.agent.memory.history import Journal
from finance_context_agent.agent.tools.book import Book, Row
from finance_context_agent.agent.verify.claims import Claim, Plan
from finance_context_agent.agent.verify.obligations import check_plan
from tests.agent_cases import A, Books, command, initial, restart, series
from tests.test_agent_loop import script, value
from tests.test_agent_question import bind
from tests.test_agent_question_constraints import _source
from tests.test_agent_question_constraints import charges as charges


@pytest.mark.parametrize("text, expected, prohibited", [
    ("Покажите аренду. План не показывайте.", "actual", "plan"),
    ("Плановую аренду не выводи, укажи факт.", "actual", "plan"),
    ("Покажите прогноз. Факт не публикуйте.", "forecast", "actual"),
    ("Покажи факт и не используй бюджет.", "actual", "plan"),
    ("Show lease charges. Do not show the plan.", "actual", "plan"),
    ("Quote forecast rent, but don't report the actuals.", "forecast", "actual"),
    ("Do not list the forecast. Give actuals.", "actual", "forecast"),
    ("Покажи аренду. Нужен план.", "plan", "actual"),
    ("Show lease charges. Give the budget.", "plan", "actual"),
])
async def test_prohibition_scope_is_independent_of_action_word(charges, text, expected, prohibited):
    memory, req, book, _ = charges
    origin = memory.origin(req, (await memory.history()).restore().current)
    row = book.rows[1]
    item = Requirement(key="quote", kind="source", source_sets=((row.row_key,),))
    request = req.model_copy(update={"question": text, "requirements": (item,)})

    def plan(role):
        source = _source(row, role)
        return Plan(origin=origin, sources=[source], claims=[Claim(key=item.key, left=source.key)])

    check_plan(request, plan(expected))
    with pytest.raises(ValueError, match="role"):
        check_plan(request, plan(prohibited))


@pytest.mark.parametrize("text, expected", [
    ("Укажи факт «Аренда» и факт «Страховые взносы». Без прогноза.", 2),
    ("Quote actual lease and actual insurance. No forecast.", 2),
    ("Покажи «Аренда». Не выводи прогноз и «Страховые взносы».", 1),
    ("Quote lease. Exclude insurance and forecast.", 1),
])
@pytest.mark.parametrize("count", [1, 2])
async def test_role_constraints_do_not_replace_names_in_a_list(charges, text, expected, count):
    memory, req, book, _ = charges
    origin = memory.origin(req, (await memory.history()).restore().current)
    sources = [_source(row, "actual") for row in book.rows[::-1][:count]]
    targets = tuple(Requirement(key=s.key, kind="source", source_sets=((s.key,),))
                    for s in sources)
    request = req.model_copy(update={"question": text, "requirements": targets})
    plan = Plan(origin=origin, sources=sources, claims=[Claim(key=s.key, left=s.key)
                                                      for s in sources])
    if count == expected:
        check_plan(request, plan, final=True)
    else:
        with pytest.raises(ValueError):
            check_plan(request, plan, final=True)


@pytest.mark.parametrize("text", [
    "Аренда, страховые взносы. Сохрани эту последовательность.",
    "Lease and insurance. Keep the same order.",
])
@pytest.mark.parametrize("reverse", [False, True])
async def test_an_order_instruction_is_checked_against_the_list(charges, text, reverse):
    memory, req, book, _ = charges
    origin = memory.origin(req, (await memory.history()).restore().current)
    sources = [_source(row, "actual") for row in book.rows]
    targets = tuple(Requirement(key=s.key, kind="source", source_sets=((s.key,),))
                    for s in sources)
    request = req.model_copy(update={"question": text, "requirements": targets})
    order = sources if reverse else sources[::-1]
    plan = Plan(origin=origin, sources=sources,
                claims=[Claim(key=s.key, left=s.key) for s in order])
    if reverse:
        with pytest.raises(ValueError):
            check_plan(request, plan, final=True)
    else:
        check_plan(request, plan, final=True)


@pytest.mark.parametrize("text", [
    "Вычисли lease - insurance и отдельно укажи «Аренда».",
    "Calculate lease - insurance and quote lease separately.",
])
@pytest.mark.parametrize("variables", [("lease", "insurance"), ("a", "b")])
@pytest.mark.parametrize("include_quote", [False, True])
async def test_literal_formula_does_not_hide_a_trailing_quote(
    charges, text, variables, include_quote,
):
    memory, req, book, cold = charges
    request = req.model_copy(update={"question": text})
    targets = [dict(quote=text, kind="calculation", inputs=[2, 1])]
    claims = [dict(key="target_1", left="c1")]
    drafts = [value("target_1", "c1", 12000000)]
    if include_quote:
        targets.append(dict(quote=text, kind="source", inputs=[2]))
        claims.append(dict(key="target_2", left="s1"))
        drafts.append(value("target_2", "s1", 19000000))
    model = script(
        bind(request, 2, targets=targets), ("read_rows", dict(row_keys=["lease", "insurance"])),
        ("calculate", dict(expression=" - ".join(variables),
                           bindings={variables[0]: "s1", variables[1]: "s2"})),
        ("plan_claims", dict(claims=claims)), ("finish", dict(drafts=drafts)),
        ("stop", {"reason": "insufficient_data"}),
    )
    answer = await run_question(memory, request, book, model)
    assert answer.request_coverage == ("contract_met" if include_quote else "partial")
    assert "12000000 RUB" in answer.reply.text
    assert await run_question(cold, request, book, script()) == answer


@pytest.mark.parametrize("question", [
    "Не показывай аренду.", "Do not quote lease.", "Аренда не нужна.",
    "Не показывай фактическую аренду.", "Do not display budgeted rent.",
])
async def test_a_negative_request_cannot_authorize_the_named_quote(charges, question):
    memory, req, book, cold = charges
    req = req.model_copy(update={"question": question})
    model = script(bind(req, 2), ("stop", dict(reason="unsupported")))
    answer = await run_question(memory, req, book, model)
    assert answer.reply.gaps == ("ambiguous",) and not answer.reply.evidence
    assert await run_question(cold, req, book, script()) == answer


@pytest.mark.parametrize("positive", [False, True])
@pytest.mark.parametrize("english", [False, True])
@pytest.mark.parametrize("suffix", ["", " 15"])
async def test_a_ban_continues_across_row_names_until_a_new_instruction(
    charges, positive, english, suffix,
):
    memory, req, book, cold = charges
    prefix, action, names = (
        (f"Do not report tax{suffix}, ", "quote ", "insurance and lease.")
        if english else (f"Не выводи налог{suffix}, ", "укажи ", "«Страховые взносы» и «Аренда».")
    )
    question = prefix + (action if positive else "") + names
    request = req.model_copy(update={"question": question})
    targets = [dict(quote=question, kind="source", inputs=[i]) for i in (1, 2)]
    model = script(
        bind(request, 1, targets=targets), ("read_rows", dict(row_keys=["insurance", "lease"])),
        ("plan_claims", dict(claims=[dict(key=f"target_{i}", left=f"s{i}") for i in (1, 2)])),
        ("finish", dict(drafts=[value("target_1", "s1", 7000000),
                                value("target_2", "s2", 19000000)])),
    )
    result = await run_question(memory, request, book, model)
    assert (result.request_coverage == "contract_met") == positive
    assert ("7000000 RUB" in result.reply.text) == positive
    assert ("19000000 RUB" in result.reply.text) == positive
    assert bool(result.reply.evidence) == positive
    assert await run_question(cold, request, book, script()) == result


@pytest.mark.parametrize("question", [
    "Нужны страховые взносы и аренда", "Quote insurance and lease",
    "Insurance. Lease.", "Страховые взносы; Аренда",
])
@pytest.mark.parametrize("both", [False, True])
async def test_one_named_value_is_not_a_list(charges, question, both):
    memory, req, book, cold = charges
    req = req.model_copy(update={"question": question})
    requested = (1, 2) if both else (1,)
    targets = [dict(quote=question, kind="source", inputs=[i]) for i in requested]
    claims = [dict(key=f"target_{i}", left=f"s{i}") for i in requested]
    drafts = [value(f"target_{i}", f"s{i}", 7000000 if i == 1 else 19000000) for i in requested]
    model = script(
        bind(req, 1, targets=targets), ("read_rows", dict(row_keys=["insurance", "lease"])),
        ("plan_claims", dict(claims=claims)), ("finish", dict(drafts=drafts)),
        ("stop", {"reason": "insufficient_data"}),
    )
    answer = await run_question(memory, req, book, model)
    assert answer.request_coverage == ("contract_met" if both else "partial")
    assert "7000000 RUB" in answer.reply.text
    assert await run_question(cold, req, book, script()) == answer


@pytest.mark.parametrize("question", [
    "Нужна только аренда. Одна строка, без пересчёта.",
    "Quote only lease. One line, without further calculations.",
])
async def test_a_format_restriction_is_not_an_omitted_financial_quote(charges, question):
    memory, req, book, cold = charges
    req = req.model_copy(update={"question": question})
    model = script(
        bind(req, 2), ("read_rows", dict(row_keys=["lease"])),
        ("plan_claims", dict(claims=[dict(key="target_1", left="s1")])),
        ("finish", dict(drafts=[value("target_1", "s1", 19000000)])),
    )
    answer = await run_question(memory, req, book, model)
    assert answer.request_coverage == "contract_met" and not answer.reply.gaps
    assert "B12, 2051" in answer.reply.text
    assert await run_question(cold, req, book, script()) == answer


@pytest.mark.parametrize("question", [
    "Show deposit and lease, do not include service.",
    "Нужны взнос и аренда, сервис не выводи.",
    "Without service, show deposit and lease.",
    "Нужны взнос, аренда, без сервиса.",
])
@pytest.mark.parametrize("chosen, status", [
    ((1,), "partial"), ((1, 2), "contract_met"), ((1, 3), "unassessed"),
])
async def test_an_exclusion_cannot_swallow_a_second_request(question, chosen, status):
    labels = ["Взнос", "Аренда", "Сервис"]
    keys = ["deposit", "lease", "service"]
    rows = tuple(
        Row(sheet="Options", row_key=k, label=label,
            facts=series([7], row=k, sheet="Options", number=address, first=2062))
        for k, label, address in zip(keys, labels, [14, 8, 31], strict=True)
    )
    book = Book(publication=A, rows=rows)
    saver = InMemorySaver()
    reader = Books(tuple(f for row in rows for f in row.facts))
    memory = await initial(saver, reader)
    req = command((await memory.history()).restore(), "quote", question=question)
    targets = [dict(quote=question, kind="source", inputs=[i]) for i in chosen]
    claims = [dict(key=f"target_{j}", left=f"s{i}") for j, i in enumerate(chosen, 1)]
    drafts = [value(c["key"], c["left"], 7000000) for c in claims]
    model = script(
        bind(req, 1, targets=targets), ("read_rows", dict(row_keys=keys)),
        ("plan_claims", dict(claims=claims)), ("finish", dict(drafts=drafts)),
        ("stop", dict(reason="unsupported")),
    )
    answer = await run_question(memory, req, book, model)
    assert answer.request_coverage == status
    assert ("B8, 2062" in answer.reply.text) == (status == "contract_met")
    assert ("B14, 2062" in answer.reply.text) == (status != "unassessed")
    assert "B31, 2062" not in answer.reply.text
    assert await run_question(restart(saver, reader), req, book, script()) == answer


@pytest.mark.parametrize("english", [False, True])
@pytest.mark.parametrize("count", [0, 1, 2])
async def test_each_separate_quote_must_be_answered_even_with_one_full_quote(english, count):
    labels = ["Tax", "Credit", "Fares", "Fuel"] if english else [
        "Налог", "Кредит", "Тарифы", "Топливо",
    ]
    keys = ["tax", "credit", "fares", "fuel"]
    rows = tuple(
        Row(sheet="Terminal", row_key=key, label=label,
            facts=series([number], row=key, sheet="Terminal", number=address, first=2063))
        for key, label, number, address in zip(keys, labels, [5, 5, 29, 18], [8, 37, 17, 6],
                                               strict=True)
    )
    book = Book(publication=A, rows=rows)
    saver = InMemorySaver()
    reader = Books(tuple(f for row in rows for f in row.facts))
    memory = await initial(saver, reader)
    text = ("Fares - Fuel. Show Tax. Quote Credit." if english
            else "Укажи Налог. Отдельно Кредит. Тарифы − Топливо")
    req = command((await memory.history()).restore(), "terminal", question=text)
    targets = [dict(quote=text, kind="difference", inputs=[3, 4])]
    claims = [dict(key="target_1", operation="difference", left="s3", right="s4")]
    drafts = [dict(**claims[0], value="11000000", unit="RUB", direction="higher")]
    for i in range(count):
        targets.append(dict(quote=text, kind="source", inputs=[i + 1]))
        claims.append(dict(key=f"target_{i + 2}", left=f"s{i + 1}"))
        drafts.append(value(claims[-1]["key"], claims[-1]["left"], 5000000))
    model = script(
        bind(req, 1, targets=targets), ("read_rows", dict(row_keys=keys)),
        ("plan_claims", dict(claims=claims)), ("finish", dict(drafts=drafts)),
        ("stop", {"reason": "insufficient_data"}),
    )
    answer = await run_question(memory, req, book, model)
    assert answer.request_coverage == ("contract_met" if count == 2 else "partial")
    assert ("Частичный ответ" in answer.reply.text) == (count != 2)
    assert "11000000 RUB" in answer.reply.text
    assert "B17, 2063" in answer.reply.text and "B6, 2063" in answer.reply.text
    assert ("B8, 2063" in answer.reply.text) == (count > 0)
    assert ("B37, 2063" in answer.reply.text) == (count > 1)
    cold = restart(saver, reader)
    assert await run_question(cold, req, book, script()) == answer
    if count < 2:
        data = (await cold.history()).model_dump(mode="json")
        data["turns"][-1]["verification"]["plan"]["stopped"] = None
        with pytest.raises(ValueError):
            Journal.read(json.dumps(data)).restore()
