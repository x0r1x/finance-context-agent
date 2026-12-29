"""Exercise the approval boundary with real selector changes and a cold reader."""

import json
from contextlib import asynccontextmanager
from copy import deepcopy
from dataclasses import replace
from decimal import Decimal, localcontext

import httpx
import pytest

from finance_context_agent.agent.domain import (
    Amend,
    Calculation,
    Change,
    Evidence,
    Open,
    Origin,
    Publication,
    Reply,
    Request,
)
from finance_context_agent.agent.memory.history import Journal, Turn
from finance_context_agent.agent.positions.schema import PositionQuery, RowQuery
from finance_context_agent.agent.positions.transport import PinnedPositions, PublicationUnavailable
from finance_context_agent.agent.tools.book import Book, Row
from finance_context_agent.agent.tools.calculate import calculate
from finance_context_agent.agent.verify.arithmetic import base_value, verify_calculation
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
from finance_context_agent.agent.verify.position_gate import PositionGate
from finance_context_agent.agent.verify.position_operations import Component, Policy
from finance_context_agent.agent.verify.position_proof import capture
from finance_context_agent.agent.verify.positions import Dimension, verify_position
from finance_context_agent.agent.verify.rendering import render
from finance_context_agent.session import dialog_key
from tests.positions_cases import PIN, ROUTE, UNITS, Store, confirmed, document, opened, position


def point(index, cell, raw, code="USD", *, row="payments", year="2040", scale="1"):
    item = position(index, code, raw)
    sheet = "Поступления" if row == "payments" else "Operations"
    item.update(sheet=sheet, cell=cell)
    value, label, period, unit, fmt = item["evidence"]
    for proof in item["evidence"]:
        proof.update(sheet=sheet)
    value.update(cell=cell)
    fmt.update(cell=cell)
    label.update(cell="F8", text="Оплата поставок" if row == "payments" else f"  Net {row}  ")
    period.update(cell=cell[0] + "7", text=year)
    unit.update(cell="J5" if index else "E5")
    binding = item["bindings"][0]
    binding.update(
        row_key=confirmed(row, "label"), period_id=confirmed(year, "year"),
        role=confirmed("actual", "label"), concept=confirmed("cost", "label"),
        perimeter=confirmed("group", "label"), scenario=confirmed("neutral", "label"),
        basis=confirmed("flow", "label"),
        time=confirmed(dict(
            kind="interval", start=year + "-01-01", end=f"{int(year) + 1}-01-01",
            frequency="annual", calendar="gregorian", days=366,
        ), "year"),
    )
    binding["measure"].update(
        storage_multiplier=confirmed(scale, "unit"),
        base=confirmed(str(Decimal(raw) * Decimal(scale)), "source", "unit"),
    )
    return item


def payments():
    return [point(0, "H8", "21"), point(1, "K8", "21", "EUR")]


class Service:
    def __init__(self, points):
        self.store = Store()
        self.points = points
        self.calls = []
        self.status = 200
        self.partial = False
        self.revoke = False

    async def answer(self, request):
        params = request.url.params
        if "position_id" in params:
            query = PositionQuery(position_id=params["position_id"])
            self.calls.append(query.position_id)
            if self.status != 200:
                return httpx.Response(self.status, headers={**PIN, "etag": '"one"'})
            points = [p for p in self.points if p["position_id"] == query.position_id]
            if self.revoke:
                self.store.revoked = True
        else:
            query = RowQuery(row_key=params["row_key"], period_id=None)
            points = [p for p in self.points if row_name(p) == query.row_key]
        points = deepcopy(points)
        if isinstance(query, PositionQuery):
            for p in points:
                p["matched"] = [b["binding_id"] for b in p["bindings"]]
        body = document(points, query)
        if self.partial and isinstance(query, RowQuery):
            body["coverage"].update(state="partial", exclusions=["other block"])
        return httpx.Response(200, json=body, headers={**PIN, "etag": '"one"'})


def row_name(item):
    return item["bindings"][0]["row_key"]["value"]


@asynccontextmanager
async def scenario(points, *, partial=False):
    service = Service(points)
    service.partial = partial
    async with opened(service.answer, service.store) as reader:
        rows = dict.fromkeys(row_name(p) for p in points)
        readings = []
        for row in rows:
            readings.append(await reader.read(RowQuery(row_key=row, period_id=None)))
        policy = Policy(
            version="policy/1", producer_version="test-v2",
            supported={
                (op, Dimension(kind="money", numerator=("currency", code)))
                for op in ("value", "sum", "difference", "ratio") for code in ("USD", "EUR")
            },
            calendars={("gregorian", "annual")}, concepts={"cost"}, perimeters={"group"},
        )
        gate = PositionGate(reader, tuple(readings), policy=policy, dictionaries=UNITS)
        yield service, gate


def catalogue(gate, *ids):
    pin = gate.reader.assignment
    route = pin.route
    optional = dict(session=route.session, book_id=route.book_id, producer_version="test-v2")
    pub = Publication(
        publisher=route.publisher, file_id=route.source_sha256, job_id=route.job_id,
        publication_id=pin.publication_id, schema_version="positions-1",
        expires_at=route.expires_at,
        **{k: v for k, v in optional.items() if k in Publication.model_fields},
    )
    rows = []
    for reading in gate.readings:
        facts = []
        for p in reading.positions:
            if p.position_id in ids:
                fact, label = gate.project(reading, reading.reference(p.position_id))
                facts.append(fact)
        if facts:
            rows.append(Row(
                sheet=facts[0].source.sheet, row_key=facts[0].source.row_key,
                facts=tuple(facts), label=label,
            ))
    book = Book(publication=pub, rows=tuple(rows))
    request = Request(
        key="open", expected_revision=0, parent=None, question="Open",
        action=Open(publication=pub, branch=route.branch),
    )
    turn = Turn(
        request=request, job_id=pub.job_id, root=tuple(f for row in rows for f in row.facts),
        reply=Reply(text="opened"),
    )
    return book, Journal().append(turn)


def proposal(book, journal, *, expression=None, full=False):
    state = journal.restore()
    version = state.current
    request = Request(
        key="analysis", expected_revision=state.revision, parent=version.number,
        question="Покажи оплату поставок" if not expression else "Check costs",
    )
    origin = Origin(
        publication=version.publication, version=version.number, request_key=request.key,
        dialog_id=dialog_key(ROUTE.client, ROUTE.user_id, ROUTE.thread),
    )
    citations = {
        f"s{i}": cite(book, version, Evidence(version=version.number, fact=f))
        for i, f in enumerate(version.facts)
    }
    sources = tuple(
        Source(key=k, position=c.evidence.fact.source, label=c.label)
        for k, c in citations.items()
    )
    executions = calculations = ()
    if expression:
        calc = calculate(
            expression, {"z": citations["s0"].evidence, "a": citations["s1"].evidence},
            execution_id="calc", method_version="local-expression/1",
        ).model_copy(update={"origin": origin})
        executions = (Execution(
            execution_id="calc", expression=expression, method_version=calc.method_version,
            evaluator_version=calc.evaluator_version,
            inputs=(Binding(name="a", source="s1"), Binding(name="z", source="s0")),
        ),)
        calculations = (calc,)
        key, amount, unit = "calc", calc.result, calc.unit
    else:
        first = version.facts[0]
        key, amount, unit = "s0", first.value * first.source.scale, first.source.unit
    plan = Plan(
        origin=origin, sources=sources, executions=executions, render_version=2,
        claims=(Claim(key="result", left=key, require_full_scope=full),),
    )
    report = verify_claims(
        plan, version=version, book=book, citations=citations, calculations=calculations,
        drafts=(Draft(key="result", left=key, value=amount, unit=unit),),
    )
    return request, report


def save(journal, request, report):
    turn = Turn(
        request=request, job_id=ROUTE.job_id, verification=report,
        reply=render(report, request=request),
    )
    return Journal.read(journal.append(turn).model_dump_json())


@pytest.mark.parametrize("index,cell,unit", [(0, "H8", "USD"), (1, "K8", "EUR")])
async def test_recover_original_proof_and_recheck_pinned_id_on_cold_reader(index, cell, unit):
    points = payments()
    # An alternative does not match the source row but appears in the ID read.
    other = deepcopy(points[index]["bindings"][0])
    other.update(binding_id="alt", row_key=confirmed("other", "label"))
    points[index]["bindings"].append(other)
    async with scenario(points, partial=True) as (service, gate):
        key = f"id-{index}"
        book, journal = catalogue(gate, key)
        request, report = proposal(book, journal)
        with pytest.raises(ValueError, match="missing position proof"):
            save(journal, request, report)
        assert not proposal(book, journal, full=True)[1].accepted
        checked = await gate.verify(report, journal=journal, book=book)
        assert service.calls == [key]
        receipt = checked.position_proof.inputs[0]
        assert receipt.coverage.state == "partial"
        assert set(receipt.resolved.matched) == {*receipt.point.matched, "alt"}
        old = save(journal, request, checked)
        assert Journal.model_validate(old.model_dump()) == old
        saved = old.turns[-1]
        assert f"Оплата поставок (Поступления!{cell}, 2040)" in saved.reply.text
        assert f"21 {unit}" in saved.reply.text

        async with httpx.AsyncClient(
            base_url="https://example.invalid", transport=httpx.MockTransport(service.answer),
        ) as http:
            reader = PinnedPositions(http, service.store, service.store.pin, now=lambda: 100)
            cold = replace(gate, reader=reader, readings=())
            replay = await cold.verify(saved.verification, journal=old, book=book, replay=True)
            assert replay == checked and service.calls == [key, key]
            service.status = 304
            assert await cold.verify(replay, journal=old, book=book, replay=True) == checked
            service.status = 409
            with pytest.raises(PublicationUnavailable):
                await cold.verify(replay, journal=old, book=book, replay=True)


@pytest.mark.parametrize("field", ["witness", "raw", "binding", "address", "removed"])
async def test_changed_evidence_in_same_release_aborts_the_turn(field):
    async with scenario(payments()) as (service, gate):
        book, journal = catalogue(gate, "id-1")
        _, report = proposal(book, journal)
        item = service.points[1]
        if field == "witness":
            item["evidence"][3]["cell"] = "K5"
        elif field == "raw":
            item["source"]["raw"] = item["evidence"][0]["text"] = "21.0"
        elif field == "binding":
            item["bindings"][0]["binding_id"] = item["primary"]["value"] = "replace"
        elif field == "address":
            item["cell"] = "L8"
        else:
            service.points.pop()
        with pytest.raises(PublicationUnavailable, match="saved"):
            await gate.verify(report, journal=journal, book=book)


@pytest.mark.parametrize("error", ["scale", "dictionary", "sheet"])
async def test_unsupported_measure_retains_only_the_raw_quote(error):
    points = payments()
    measure = points[0]["bindings"][0]["measure"]
    if error == "scale":
        measure["storage_multiplier"]["value"] = "1000"
    elif error == "sheet":
        points[0]["evidence"][3]["sheet"] = "Absent"
    else:
        measure["numerator"]["value"]["code"] = "AAA"
    async with scenario(points) as (service, gate):
        reading, = gate.readings
        with pytest.raises(ValueError):
            gate.project(reading, reading.reference("id-0"))
        raw = await gate.raw(reading, reading.reference("id-0", physical=True))
        assert (raw.raw, raw.cell, raw.scope) == ("21", "H8", "raw_only")
        book, journal = catalogue(gate, "id-1")
        _, report = proposal(book, journal)
        assert (await gate.verify(report, journal=journal, book=book)).accepted
        assert service.calls == ["id-0", "id-1"]


async def test_denial_expiry_or_wrong_owner_at_the_gate_cannot_disclose_a_cached_reply():
    async with scenario(payments()) as (service, gate):
        book, journal = catalogue(gate, "id-0")
        request, report = proposal(book, journal)
        owner = report.plan.origin.model_copy(update={"dialog_id": "another"})
        plan = report.plan.model_copy(update={"origin": owner})
        with pytest.raises(ValueError, match="origin"):
            await gate.verify(report.model_copy(update={"plan": plan}), journal=journal, book=book)
        assert not service.calls
        checked = await gate.verify(report, journal=journal, book=book)
        saved = save(journal, request, checked)
        service.store.clock = ROUTE.expires_at
        with pytest.raises(PermissionError):
            await gate.verify(checked, journal=saved, book=book, replay=True)
        assert service.calls == ["id-0"]
        service.store.clock -= 1
        service.revoke = True
        with pytest.raises(PermissionError):
            await gate.verify(checked, journal=saved, book=book, replay=True)


async def test_offline_mutation_is_detected_even_when_amounts_match():
    async with scenario(payments()) as (_, gate):
        book, journal = catalogue(gate, "id-1")
        request, report = proposal(book, journal)
        checked = await gate.verify(report, journal=journal, book=book)
        saved = save(journal, request, checked)
        for field in ("binding", "evidence", "amount", "owner"):
            data = json.loads(saved.model_dump_json())
            proof = data["turns"][-1]["verification"]["position_proof"]
            if field == "binding":
                proof["inputs"][0]["resolved"]["ref"]["binding_id"] = "bind_0"
            elif field == "evidence":
                proof["inputs"][0]["point"]["evidence"][3]["cell"] = "E5"
            elif field == "amount":
                proof["checks"][0]["value"] = "21000"
            else:
                proof["assignment"]["route"]["user_id"] = "other"
            with pytest.raises(ValueError):
                Journal.read(json.dumps(data)).restore()


def amend(journal, key, amount):
    state = journal.restore()
    view = state.current
    first, *others = view.facts
    change = Change(
        source=first.source, operation="add", amount=amount,
        before=first.value, after=first.value + amount,
    )
    request = Request(
        key=key, question="Adjust", expected_revision=state.revision, parent=view.number,
        action=Amend(changes=(change,)),
    )
    turn = Turn(request=request, job_id=ROUTE.job_id, reply=Reply(text="changed"))
    return journal.append(turn, (change.apply(first), *others))


async def test_edited_ratio_preserves_roles_scale_once_and_original_version_on_retry():
    points = [
        point(0, "B19", "1800", row="sales", year="2044", scale="1000"),
        point(1, "Q38", "900000", row="service", year="2044"),
    ]
    points[0]["evidence"][-1]["cell"] = "C19"
    async with scenario(points) as (_, gate):
        book, root = catalogue(gate, "id-0", "id-1")
        journal = amend(root, "increase", 45)
        request, report = proposal(book, journal, expression="z / a")
        with localcontext() as ctx:
            ctx.prec = 2
            checked = await gate.verify(report, journal=journal, book=book)
        proof = checked.position_proof
        assert proof.checks[-1].inputs == ("s0", "s1")
        assert proof.checks[-1].value == Decimal("2.05")
        assert proof.edits[0].key == "increase" and proof.edits[0].space == "raw"
        assert checked.links[0].citation.label == "  Net sales  "
        saved, resolved = proof.inputs[0].saved(proof.assignment), proof.inputs[0].resolved
        literal = verify_position(saved, resolved, dictionaries=UNITS)
        assert literal.base == 1800000 and literal.display_divisor is None
        current = amend(save(journal, request, checked), "later", 100)
        result = await gate.verify(checked, journal=current, book=book, replay=True)
        assert result.calculations[0].result == Decimal("2.05")
        assert len(result.position_proof.edits) == 1


async def test_sum_needs_independent_disjointness_even_if_labels_and_numbers_agree():
    points = [
        point(0, "G32", "17", row="left", year="2044", scale="1000"),
        point(1, "H43", "17", row="right", year="2044"),
    ]
    async with scenario(points) as (_, gate):
        book, journal = catalogue(gate, "id-0", "id-1")
        _, report = proposal(book, journal, expression="z + a")
        assert report.accepted[0].value == 17017
        with pytest.raises(ValueError, match="overlapping"):
            await gate.verify(report, journal=journal, book=book)
        components = tuple(
            Component(
                ref=capture(r.assignment, p, p.primary.value).ref,
                leaves={r.selection.row_key},
            )
            for r in gate.readings for p in r.positions
        )
        policy = gate.policy.model_copy(update={"additive": components})
        allowed = replace(gate, policy=policy)
        checked = await allowed.verify(report, journal=journal, book=book)
        assert checked.position_proof.checks[-1].value == 17017


@pytest.mark.parametrize("expression,reason", [
    ("z / a", "inexact_ratio"), ("z + a * 1", "unsupported position expression"),
])
async def test_decline_rounded_or_unsupported_result_even_if_agent_calc_accepts(expression, reason):
    points = [point(0, "G32", "1", row="left"), point(1, "H43", "3", row="right")]
    async with scenario(points) as (_, gate):
        book, journal = catalogue(gate, "id-0", "id-1")
        _, report = proposal(book, journal, expression=expression)
        assert report.accepted
        with pytest.raises(ValueError, match=reason):
            await gate.verify(report, journal=journal, book=book)


async def test_identical_year_and_raw_amount_do_not_authorize_adding_usd_and_eur():
    async with scenario(payments()) as (_, gate):
        reading, = gate.readings
        by_cell = {}
        for item in reading.positions:
            fact, _ = gate.project(reading, reading.reference(item.position_id))
            by_cell[item.cell] = Evidence(version=1, fact=fact)
        assert by_cell["H8"].fact.value == by_cell["K8"].fact.value == 21
        with pytest.raises(ValueError, match="incompatible units"):
            calculate(
                "x + y", {"x": by_cell["H8"], "y": by_cell["K8"]},
                execution_id="sum", method_version="local-expression/1",
            )


async def test_interpretation_and_policy_are_required_for_a_binary_claim():
    for role in ("actual", "plan"):
        points = [point(0, "G32", "17", row="first"), point(1, "H43", "17", row="second")]
        points[1]["bindings"][0]["role"] = confirmed(role, "year")
        async with scenario(points) as (_, gate):
            book, journal = catalogue(gate, "id-0", "id-1")
            _, report = proposal(book, journal)
            version = journal.restore().current
            citations = {
                f"s{i}": cite(book, version, Evidence(version=1, fact=f))
                for i, f in enumerate(version.facts)
            }
            claim = Claim(key="equal", left="s1", operation="=", right="s0")
            draft = Draft(key=claim.key, left="s1", operation="=", right="s0", holds=True)
            report = verify_claims(
                report.plan.model_copy(update={"claims": (claim,)}), version=version,
                book=book, citations=citations, calculations=(), drafts=(draft,),
            )
            assert report.accepted
            if role == "plan":
                with pytest.raises(ValueError, match="incompatible_context"):
                    await gate.verify(report, book=book, journal=journal)
                continue
            checked = await gate.verify(report, book=book, journal=journal)
            assert checked.position_proof.checks[-1].inputs == ("s1", "s0")
            reverse = dict(left="s0", right="s1")
            swapped = checked.model_copy(update={
                "plan": report.plan.model_copy(update={
                    "claims": (claim.model_copy(update=reverse),),
                }),
                "decisions": (report.decisions[0].model_copy(update={
                    "checked": draft.model_copy(update=reverse),
                }),),
            })
            with pytest.raises(ValueError, match="statements changed"):
                swapped.validate_saved(version)


async def test_unknown_dictionary_and_changed_policy_cannot_recertify_an_old_answer():
    async with scenario(payments()) as (service, gate):
        book, journal = catalogue(gate, "id-0")
        request, report = proposal(book, journal)
        checked = await gate.verify(report, journal=journal, book=book)
        saved = save(journal, request, checked)
        changed = gate.policy.model_copy(update={"version": "new"})
        for bad in (replace(gate, dictionaries={}), replace(gate, policy=changed)):
            with pytest.raises(ValueError, match="policy"):
                await bad.verify(checked, journal=saved, book=book, replay=True)
        assert service.calls == ["id-0"]


@pytest.mark.parametrize("raw", ["1" * 128, "1e1000", "1e-1000"])
async def test_literal_profile_is_wider_than_legacy_and_calculator_operands(raw):
    with localcontext() as ctx:
        ctx.prec = 256
        item = point(0, "R15", raw, row="net")
        async with scenario([item]) as (_, gate):
            book, journal = catalogue(gate, "id-0")
            _, report = proposal(book, journal)
            ctx.prec = 2
            checked = await gate.verify(report, book=book, journal=journal)
            assert checked.accepted[0].value == Decimal(raw)
            assert checked.position_proof.inputs[0].point.source.raw == raw
            evidence = checked.links[0].citation.evidence
            old = book.publication.model_copy(update={"schema_version": "legacy"})
            with pytest.raises(ValueError, match="decimal_range_or_precision"):
                base_value(evidence.fact, publication=old)
            claimed = Calculation(
                expression="x", operands=(evidence,), result=raw, unit="USD",
                execution_id="x", method_version="local-expression/1",
                evaluator_version="agent-calc/1",
            )
            with pytest.raises(ValueError, match="decimal_range_or_precision"):
                verify_calculation(claimed, {"x": evidence})
