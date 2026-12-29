"""End-to-end statements with checks independent of the submitted financial draft."""

from decimal import Decimal

import pytest
from langgraph.checkpoint.memory import InMemorySaver

from finance_context_agent.agent.analysis import calculate_for_turn
from finance_context_agent.agent.domain import Amend, Evidence, Fact, Position, Reply
from finance_context_agent.agent.memory.history import Journal
from finance_context_agent.agent.memory.scenario import Conflict
from finance_context_agent.agent.tools.book import Book, Row
from finance_context_agent.agent.verify.claims import (
    Binding,
    Claim,
    Draft,
    Execution,
    Plan,
    Source,
    verify_claims,
)
from finance_context_agent.agent.verify.evidence import cite
from finance_context_agent.agent.verify.rendering import render
from tests.agent_cases import A, B, Books, change, command, initial, restart


def books():
    def point(row, cell, value, unit="ratio", scale=1):
        pos = Position(
            sheet="Проект", cell=cell, row_key=row, period="2031", axis="year",
            basis="план", owner="Группа", unit=unit, scale=scale,
        )
        return Fact(source=pos, value=value)

    facts = (
        point("reported", "D8", "4.90"),
        point("flow", "D14", 66, "RUB", 1000),
        point("service", "D15", 100000, "RUB"),
        point("limit", "D18", "1.20"),
    )
    labels = ("DSCR по модели", "Поток", "Debt service", "Порог для сравнения")
    book = Book(publication=A, rows=tuple(
        Row(row_key=f.source.row_key, sheet=f.source.sheet, label=label, facts=(f,))
        for f, label in zip(facts, labels, strict=True)
    ))
    return Books(facts), book


async def sample(saver):
    reader, book = books()
    session = await initial(saver, reader)
    state = (await session.history()).restore()
    view = state.current
    request = command(state, "audit", question="Сверь коэффициент и величину отклонения.")
    calc = await calculate_for_turn(
        session, request, book, version=view.number,
        expression="a / b", positions={"a": ("flow", "2031"), "b": ("service", "2031")},
        execution_id="recomputed", method_version="trial/1",
    )
    plan = Plan(
        origin=session.origin(request, view),
        sources=tuple(Source(key=r.row_key, position=r.facts[0].source, label=r.label)
                      for r in book.rows),
        executions=(Execution(
            execution_id="recomputed", expression="a / b", method_version="trial/1",
            evaluator_version="agent-calc/1",
            inputs=(Binding(name="a", source="flow"), Binding(name="b", source="service")),
        ),),
        claims=(
            Claim(key="source", left="reported"),
            Claim(key="value", left="recomputed"),
            Claim(key="gap", left="reported", operation="difference", right="recomputed"),
            Claim(key="comparison", left="recomputed", operation="<", right="limit"),
        ),
    )
    citations = {
        f.source.row_key: cite(book, view, Evidence(version=view.number, fact=f))
        for f in view.facts
    }
    drafts = (
        Draft(key="source", left="reported", value="4.9", unit="ratio"),
        Draft(key="value", left="recomputed", value="0.66", unit="ratio"),
        Draft(key="gap", left="reported", operation="difference", right="recomputed",
              value="4.24", unit="ratio", direction="higher"),
        Draft(key="comparison", left="recomputed", operation="<", right="limit", holds=True),
    )
    kwargs = dict(plan=plan, book=book, citations=citations, calculations=(calc,), drafts=drafts)
    return reader, session, request, view, kwargs


async def test_commit_recover_and_reject_tampering_even_if_the_operand_numbers_are_intact():
    saver = InMemorySaver()
    _, session, request, view, data = await sample(saver)
    turn = await session.commit_verified(request, **data)
    assert turn.verification.accepted == data["drafts"]
    assert turn.reply.operation_ids == ("recomputed",)
    assert "+4,24 ratio (выше)" in turn.reply.text
    assert "[0,66 ratio] < Порог для сравнения" in turn.reply.text
    assert "[1,2 ratio] — да" in turn.reply.text
    assert "Проект!D8, 2031" in turn.reply.text and "0,66 ratio" in turn.reply.text
    assert "нарушен" not in turn.reply.text
    assert turn.reply.evidence[1].fact.source.scale == 1000
    original = await session.history()

    reader, _ = books()
    reopened = restart(saver, reader)
    assert (await reopened.history()).find(request) == turn
    data.update(drafts=(), calculations=(), citations={})
    assert await reopened.commit_verified(request, **data) == turn
    assert not reader.reads
    with pytest.raises(Conflict):
        changed = data["plan"].model_copy(update={"claims": data["plan"].claims[:1]})
        await reopened.commit_verified(request, **(data | {"plan": changed}))
    reader.denied.add(A)
    with pytest.raises(PermissionError):
        await reopened.commit_verified(request, **data)
    assert original.restore().current == view
    for field, value in (("text", "0,66 млн"), ("calculations", []), ("evidence", [])):
        payload = original.model_dump(mode="json")
        payload["turns"][-1]["reply"][field] = value
        with pytest.raises(ValueError, match="verified reply"):
            Journal.model_validate(payload).restore()


@pytest.mark.parametrize("field,wrong", [
    ("result", Decimal("-0.66")), ("method_version", "other/1"), ("unit", "RUB"),
    ("execution_id", "another"), ("evaluator_version", "old/1"), ("expression", "a / b + 0"),
    ("origin", None),
])
async def test_unsupported_execution_blocks_only_dependent_statements(field, wrong):
    _, _, _, view, data = await sample(InMemorySaver())
    calc, = data["calculations"]
    data["calculations"] = (calc.model_copy(update={field: wrong}),)
    report = verify_claims(version=view, **data)
    assert report.accepted == data["drafts"][:1]
    assert not report.calculations and len(report.links) == 1
    assert report.decisions[1].value if field in {"unit", "result"} else report.decisions[1].binding
    assert "4,9 ratio" in render(report).text and "0,66" not in render(report).text
    report.validate_saved(view)


async def test_coverage_of_one_position_is_not_coverage_of_the_whole_catalogue():
    _, session, request, _, data = await sample(InMemorySaver())
    data["book"] = data["book"].model_copy(update={"gaps": ("partial catalogue",)})
    plan = data["plan"]
    whole = Claim(key="whole", left="reported", require_full_scope=True)
    data["plan"] = plan.model_copy(update={"claims": (*plan.claims, whole)})
    data["drafts"] += (Draft(key="whole", left="reported", value="4.90", unit="ratio"),)
    report = (await session.commit_verified(request, **data)).verification
    assert len(report.accepted) == 4 and report.decisions[-1].coverage == ("partial catalogue",)


async def test_missing_condition_does_not_certify_a_covenant_or_discard_a_valid_difference():
    _, session, request, _, data = await sample(InMemorySaver())
    plan = data["plan"]
    rule = plan.claims[-1].model_copy(update={"gaps": ("нет договорного условия",)})
    data["plan"] = plan.model_copy(update={"claims": (*plan.claims[:3], rule)})
    data["drafts"] += (Draft(key="unrequested", left="reported", value="1", unit="RUB"),)
    result = await session.commit_verified(request, **data)
    assert result.verification.accepted == data["drafts"][:3]
    assert result.verification.decisions[3].coverage == ("нет договорного условия",)
    assert result.verification.decisions[4].binding and "D18" not in result.reply.text
    assert "+4,24" in result.reply.text
    assert [c.fact.source.cell for c in result.reply.evidence] == ["D8", "D14", "D15"]


async def test_direction_label_and_threshold_are_checked_before_rendering():
    _, _, _, view, data = await sample(InMemorySaver())
    a, b, delta, threshold = data["drafts"]
    data["drafts"] = (
        a, b, delta.model_copy(update={"direction": "lower"}),
        threshold.model_copy(update={"holds": False}),
    )
    report = verify_claims(version=view, **data)
    assert report.accepted == (a, b)
    assert report.decisions[2].value and report.decisions[3].value
    data["drafts"] = (a, a, delta.model_copy(update={"left": "recomputed", "right": "reported"}))
    report = verify_claims(version=view, **data)
    assert not report.accepted and not report.links and not report.calculations
    assert report.decisions[2].binding
    assert all(report.decisions[i].coverage for i in (0, 1, 3))


async def test_other_publication_same_operands_and_stale_request():
    _, session, request, view, data = await sample(InMemorySaver())
    calc, = data["calculations"]
    for key, value in (("dialog_id", "other"), ("request_key", "old"),
                       ("publication", B), ("version", 17)):
        other = calc.origin.model_copy(update={key: value})
        data["calculations"] = (calc.model_copy(update={"origin": other}),)
        assert len(verify_claims(version=view, **data).accepted) == 1
    with pytest.raises(Conflict):
        await session.commit_verified(request.model_copy(update={"key": "other"}), **data)
    with pytest.raises(ValueError):
        await session.commit_verified(
            request, **(data | {"book": data["book"].model_copy(update={"publication": B})}),
        )
    assert not (await session.history()).find(request)


async def test_raw_arithmetic_cannot_be_falsified_on_commit():
    _, session, request, _, data = await sample(InMemorySaver())
    calc, = data["calculations"]
    before = await session.history()
    wrong = calc.model_copy(update={"result": Decimal(98)})
    with pytest.raises(ValueError, match="result_value"):
        await session.commit(request, Reply(text="98", calculations=(wrong,)))
    assert await session.history() == before


async def test_an_alternative_expression_with_its_own_record_is_permitted():
    _, session, request, view, data = await sample(InMemorySaver())
    plan = data["plan"]
    run = plan.executions[0].model_copy(update={"expression": "(a * 2) / (b * 2)"})
    calc = await calculate_for_turn(
        session, request, data["book"], version=view.number,
        expression=run.expression, positions={"a": ("flow", "2031"), "b": ("service", "2031")},
        execution_id=run.execution_id, method_version=run.method_version,
    )
    data["plan"] = plan.model_copy(update={"executions": (run,)})
    assert verify_claims(version=view, **data).accepted == data["drafts"][:1]
    data["calculations"] = (calc,)
    assert (await session.commit_verified(request, **data)).verification.accepted == data["drafts"]


async def test_unchanged_numbers_in_a_parent_are_not_evidence_for_the_new_branch():
    _, session, _, parent, data = await sample(InMemorySaver())
    edit = Amend(changes=(change(parent.point("limit", "2031"), "0.1"),), new_branch="Stress")
    request = command((await session.history()).restore(), "edit", edit)
    revised = parent.facts[-1].model_copy(update={"value": Decimal("1.30")})
    proposed = (*parent.facts[:-1], revised)
    await session.commit(request, Reply(text="Порог изменён"), proposed=proposed)
    state = (await session.history()).restore()
    audit = command(state, "audit-new")
    origin = session.origin(audit, state.current)
    data["plan"] = data["plan"].model_copy(update={"origin": origin})
    calc, = data["calculations"]
    wrong = calc.model_copy(update={"origin": origin})
    with pytest.raises(ValueError, match="calculation scenario"):
        await session.commit(audit, Reply(text="0,66", calculations=(wrong,)))
    data["calculations"] = (wrong,)
    assert not verify_claims(version=state.current, **data).accepted
    data["citations"] = {
        f.source.row_key: cite(
            data["book"], state.current, Evidence(version=origin.version, fact=f),
        )
        for f in state.current.facts
    }
    report = (await session.commit_verified(audit, **data)).verification
    assert report.accepted == data["drafts"][:1]
    assert report.decisions[1].binding


async def test_silent_missing_period_blocks_only_the_full_scope_claim():
    _, _, _, view, data = await sample(InMemorySaver())
    plan = data["plan"]
    whole = plan.claims[0].model_copy(update={"require_full_scope": True})
    data["plan"] = plan.model_copy(update={"claims": (whole, *plan.claims[1:])})
    assert verify_claims(version=view, **data).accepted == data["drafts"]
    book = data["book"]
    row = book.rows[-1].model_copy(update={"periods": ("2031", "2032")})
    data["book"] = book.model_copy(update={"rows": (*book.rows[:-1], row)})
    report = verify_claims(version=view, **data)
    assert report.accepted == data["drafts"][1:]
    assert report.decisions[0].coverage == ("unconfirmed periods for limit",)


async def test_publication_may_expire_during_authorization():
    reader, session, *_ = await sample(InMemorySaver())
    ref = A.model_copy(update={"expires_at": reader.now + 1})

    async def allowed(scope, publication):
        reader.now += 1
        return True

    reader.allowed = allowed
    with pytest.raises(PermissionError):
        await session._authorize(ref)
