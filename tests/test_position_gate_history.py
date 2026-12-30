"""Independent receipts, renewed reads, and local failures of position operations."""

import json
from copy import deepcopy
from dataclasses import replace

import httpx
import pytest

from finance_context_agent.agent.domain import Evidence, Requirement
from finance_context_agent.agent.memory.history import Journal
from finance_context_agent.agent.positions.schema import PositionQuery, RowQuery
from finance_context_agent.agent.positions.transport import PinnedPositions
from finance_context_agent.agent.verify.claims import Claim, Draft, verify_claims
from finance_context_agent.agent.verify.evidence import cite
from finance_context_agent.agent.verify.obligations import check_plan, coverage
from finance_context_agent.agent.verify.positions import Dimension
from tests.positions_cases import confirmed
from tests.test_position_gate import amend, catalogue, payments, point, proposal, save, scenario


@pytest.mark.parametrize("change", ["anchor", "label", "raw", "role", "slot", "hidden"])
async def test_changed_publication_under_a_new_request_after_an_edit(change):
    original = point(0, "M35", "36.50", row="fees", year="2048")
    async with scenario([original]) as (service, gate):
        book, journal = catalogue(gate, "id-0")
        request, draft = proposal(book, journal)
        checked = await gate.verify(draft, journal=journal, book=book)
        saved = amend(save(journal, request, checked), "change", 4)
        _, next_report = proposal(book, saved)
        origin = next_report.plan.origin.model_copy(update={"request_key": "next"})
        next_report = next_report.model_copy(update={
            "plan": next_report.plan.model_copy(update={"origin": origin}),
        })
        control = await gate.verify(next_report, journal=saved, book=book)
        assert control.accepted[0].value == checked.accepted[0].value + 4
        if change == "anchor":
            original["evidence"][3]["cell"] = "N11"
        elif change == "raw":
            original["source"]["raw"] = original["evidence"][0]["text"] = "36.5"
        elif change == "slot":
            original["bindings"][0]["slot"]["value"] = 12
        elif change == "hidden":
            original["hidden"]["column"] = not original["hidden"]["column"]
        elif change == "label":
            original["evidence"][1]["text"] = "Лизинг"
        else:
            original["bindings"][0]["role"]["value"] = "forecast"
        async with httpx.AsyncClient(
            base_url="https://example.invalid", transport=httpx.MockTransport(service.answer),
        ) as http:
            reader = PinnedPositions(http, service.store, service.store.pin, now=lambda: 100)
            fresh = await reader.read(RowQuery(row_key="fees", period_id=None))
            replacement = replace(gate, reader=reader, readings=(fresh,))
            with pytest.raises(ValueError, match="changed"):
                replacement.check_history(saved)
            with pytest.raises(ValueError, match="changed"):
                replacement.check_points(gate.checkpoints())
            with pytest.raises(ValueError, match="changed"):
                await replacement.verify(next_report, journal=saved, book=book)


async def test_compare_the_root_by_physical_identity_excluding_matched():
    points = payments()
    other = deepcopy(points[1]["bindings"][0])
    other.update(binding_id="alternative", row_key=confirmed("other", "label"))
    points[1]["bindings"].append(other)
    async with scenario(points) as (_, gate):
        original = gate.checkpoints()
        direct = await gate.reader.read(PositionQuery(position_id="id-1"))
        assert original[1].matched != direct.positions[0].matched
        gate.check_points((*direct.positions, original[0]))
        with pytest.raises(ValueError, match="position set"):
            gate.check_points(original[1:])


@pytest.mark.parametrize("duplicate,partial,unique", [
    (False, False, True), (False, True, False),
    (True, False, False), (True, True, False),
])
async def test_filter_needs_one_proven_match_even_with_equal_values(duplicate, partial, unique):
    points = payments()
    points[1] = point(1, "K8", "21", year="2040" if duplicate else "2044")
    async with scenario(points, partial=partial) as (_, gate):
        book, journal = catalogue(gate, "id-0")
        request, proposal_ = proposal(book, journal)
        requirement = Requirement(
            key="result", kind="source", source_sets=(("payments",),), periods=("2040",),
        )
        request = request.model_copy(update={"requirements": (requirement,)})
        checked = await gate.verify(proposal_, journal=journal, book=book)
        scope, = checked.position_proof.traversals
        assert scope.unambiguous("2040") == unique
        assert not scope.unambiguous(None)
        assert coverage(request, checked) == "unresolved"
        saved = save(journal, request, checked)
        assert saved.turns[-1].request_coverage == "unresolved"
        assert await gate.verify(checked, journal=saved, book=book, replay=True) == checked
        # The historical profile has no role-specific observations or traversals.
        old = checked.plan.origin.publication.model_copy(update={"schema_version": "legacy"})
        origin = checked.plan.origin.model_copy(update={"publication": old})
        legacy = checked.model_copy(update={
            "position_proof": None, "plan": checked.plan.model_copy(update={"origin": origin}),
        })
        assert coverage(request, legacy) == "contract_met"


@pytest.mark.parametrize("change", ["complete", "filter", "order", "exclusion", "period"])
async def test_original_selection_is_bound_to_the_receipt(change):
    async with scenario(payments(), partial=True) as (_, gate):
        book, journal = catalogue(gate, "id-1")
        request, draft = proposal(book, journal)
        checked = await gate.verify(draft, journal=journal, book=book)
        raw = json.loads(save(journal, request, checked).model_dump_json())
        proof = raw["turns"][-1]["verification"]["position_proof"]
        item, = proof["inputs"]
        traversal, = proof["traversals"]
        if change == "complete":
            item["coverage"].update(state="complete", exclusions=[])
        elif change == "filter":
            item.update(selection={"position_id": "id-1"})
            item["coverage"].update(scope="position", state="complete", exclusions=[])
        elif change == "order":
            traversal["members"].reverse()
        elif change == "period":
            traversal["members"][0][1][0][1] = "2048"
        else:
            item["coverage"]["exclusions"] = traversal["coverage"]["exclusions"] = ["other"]
        with pytest.raises(ValueError):
            Journal.read(json.dumps(raw)).restore()


@pytest.mark.parametrize("expression,reason", [
    ("z / a", "inexact_ratio"), ("z + a", "overlapping"),
    ("z * 2 + a", "unsupported"), ("z - a", None),
])
async def test_processing_the_other_claim_after_a_local_policy_failure(expression, reason):
    points = [
        point(0, "M21", "10", row="sales"), point(1, "M26", "3", row="cost"),
        point(2, "M37", "8", row="fee"),
    ]
    async with scenario(points) as (_, gate):
        book, journal = catalogue(gate, "id-0", "id-1", "id-2")
        request, report = proposal(book, journal, expression=expression)
        version = journal.restore().current
        citations = {
            f"s{i}": cite(book, version, Evidence(version=version.number, fact=f))
            for i, f in enumerate(version.facts)
        }
        fee = Claim(key="commission", left="s2")
        plan = report.plan.model_copy(update={"claims": (*report.plan.claims, fee)})
        mixed = verify_claims(
            plan, version=version, book=book, citations=citations, calculations=report.calculations,
            drafts=(*report.accepted, Draft(key="commission", left="s2", unit="USD", value=8)),
        )
        assert len(mixed.accepted) == 2
        preview = gate.preview(mixed, journal)
        verified = await gate.verify(mixed, journal=journal, book=book)
        assert verified.model_copy(update={"position_proof": None}) == preview
        if reason:
            assert [d.key for d in verified.accepted] == ["commission"]
            assert reason in verified.decisions[0].binding[0]
            assert not verified.calculations
            assert [i.key for i in verified.position_proof.inputs] == ["s2"]
        else:
            assert verified.accepted == mixed.accepted
        stored = save(journal, request, verified)
        assert await gate.verify(verified, journal=stored, book=book, replay=True) == verified


async def test_variance_requires_explicit_policy_order_and_operation():
    points = [point(0, "K20", "31", row="service"), point(1, "K26", "19", row="budget")]
    points[1]["bindings"][0]["role"] = confirmed("plan", "year")
    async with scenario(points) as (_, gate):
        book, journal = catalogue(gate, "id-0", "id-1")
        request, report = proposal(book, journal, expression="z - a")
        variance = ("actual_minus_plan", Dimension(kind="money", numerator=("currency", "USD")))
        policy = gate.policy.model_copy(update={"supported": gate.policy.supported | {variance}})
        enabled = replace(gate, policy=policy)
        assert not enabled.preview(report, journal).accepted

        def explicit(proposed):
            run, = proposed.plan.executions
            run = run.model_copy(update={"operation": "actual_minus_plan"})
            plan = proposed.plan.model_copy(update={"executions": (run,)})
            return proposed.model_copy(update={"plan": plan})

        report = explicit(report)
        assert not gate.preview(report, journal).accepted
        assert enabled.preview(report, journal).accepted
        verified = await enabled.verify(report, journal=journal, book=book)
        assert verified.position_proof.checks[-1].operation == "actual_minus_plan"
        assert verified.accepted[0].value == 12
        saved = save(journal, request, verified)
        assert await enabled.verify(verified, journal=saved, book=book, replay=True) == verified
        for expression in ("a - z", "z + a", "z / a"):
            _, wrong = proposal(book, journal, expression=expression)
            assert not enabled.preview(explicit(wrong), journal).accepted


@pytest.mark.parametrize("role,state", [
    ("actual", "confirmed"), ("plan", "confirmed"), (None, "unknown"), (None, "conflict"),
])
async def test_explicit_role_constraint_is_stronger_than_a_unique_row_filter(role, state):
    async with scenario([point(0, "Q10", "19", row="lease")]) as (_, gate):
        book, journal = catalogue(gate, "id-0")
        request, report = proposal(book, journal)
        # Simulate the extended caller contract even on the older domain profile.
        item = Requirement(
            key="result", kind="source", source_sets=(("lease",),), periods=("2040",),
        ).model_copy(update={"role": "actual"})
        request = request.model_copy(update={"requirements": (item,)})
        source, = report.plan.sources
        pos = source.position.model_copy(update={"role": role, "role_state": state})
        plan = report.plan.model_copy(update={
            "sources": (source.model_copy(update={"position": pos}),),
        })
        if role == "actual":
            check_plan(request, plan)
        else:
            with pytest.raises(ValueError, match="role"):
                check_plan(request, plan)


@pytest.mark.parametrize("role", ["actual", "plan", "forecast", "other", None])
async def test_a_filter_alone_cannot_establish_the_requested_role(role):
    item = point(0, "J55", "14", row="deliveries")
    item["bindings"][0]["role"] = confirmed(role, "label") if role else dict(
        state="unknown", value=None, refs=[], reason="missing header",
    )
    async with scenario([item]) as (_, gate):
        book, journal = catalogue(gate, "id-0")
        request, report = proposal(book, journal)
        required = Requirement(
            key="result", kind="source", source_sets=(("deliveries",),), periods=("2040",),
        )
        request = request.model_copy(update={"requirements": (required,)})
        checked = await gate.verify(report, journal=journal, book=book)
        assert coverage(request, checked) == "unresolved"
        retained = save(journal, request, checked)
        assert "14 USD" not in retained.turns[-1].reply.text


async def test_comparison_refusal_preserves_a_shared_source_and_its_receipt():
    points = [point(0, "D11", "12", row="north"), point(1, "F11", "12", row="south")]
    points[1]["bindings"][0]["role"] = confirmed("plan", "year")
    async with scenario(points) as (_, gate):
        book, journal = catalogue(gate, "id-0", "id-1")
        version = journal.restore().current
        req, original = proposal(book, journal)
        compare = Claim(key="test", left="s0", operation="=", right="s1")
        plan = original.plan.model_copy(update={"claims": (*original.plan.claims, compare)})
        mixed = verify_claims(
            plan, book=book, version=version, calculations=(),
            citations={
                f"s{i}": cite(book, version, Evidence(version=version.number, fact=f))
                for i, f in enumerate(version.facts)
            },
            drafts=(*original.accepted, Draft(
                key="test", left="s0", operation="=", right="s1", holds=True,
            )),
        )
        assert len(mixed.accepted) == 2
        checked = await gate.verify(mixed, book=book, journal=journal)
        assert checked.accepted == original.accepted
        assert checked.links == original.links
        assert checked.decisions[1].binding == ("incompatible_context",)
        saved = save(journal, req, checked)
        assert checked == await gate.verify(checked, journal=saved, book=book, replay=True)
