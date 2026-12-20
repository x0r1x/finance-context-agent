"""FAS receipts survive rehydration. Only the dispatching invocation may start a write."""

import asyncio
import hashlib
import json
from types import SimpleNamespace

import httpx
import pytest

from finance_context_agent.clients.fas import FasClient, FasError
from finance_context_agent.v2.pending import Action, submission_error
from finance_context_agent.v2.tools.analysis import (
    arm_submission,
    execute_analysis,
    resume_analysis,
    resume_parked,
)
from tests.test_v2_audit_actions import JOB, ctx, restored, resume_saved, saved

AUDIT = {"type": "audit"}


@pytest.mark.parametrize("identifier", ["", " ", "\t", "\u00a0", "\u2002"])
async def test_blank_operation_identifier_does_not_authorize_polling(identifier):
    calls = []

    def handle(req):
        calls.append(req.method)
        return httpx.Response(202, json={"kind": "analysis", "id": identifier})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as wire:
        fas = FasClient("http://fas", client=wire)
        first = await execute_analysis("run_analysis", AUDIT, ctx(fas))
        out = await resume_saved(restored(ctx(fas), first))
        again = await resume_saved(restored(ctx(fas), out))
        assert again["state"]["fas_v2"]["pending"]["phase"] == "reconcile"
        assert calls == ["POST"]


@pytest.mark.parametrize("kind", ["audit", "full", "ratios"])
async def test_finishing_another_profile_keeps_its_page_separate_from_active_answer(kind):
    report = saved("A")
    report["summary"]["code"] = f"{kind}_completed"
    report["result_data"]["ratios"] = [
        {
            "metric": "icr",
            "period_id": "2025",
            "value": "3.6",
            "status": "computed",
            "cell_ids": ["S!B1"],
        }
    ]

    def handle(req):
        if req.url.path.endswith("/capabilities"):
            return httpx.Response(200, json={"metrics": ["icr"]})
        assert req.method == "POST"
        return httpx.Response(
            200, json=saved("B") if "scope" in json.loads(req.content) else report
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as wire:
        fas = FasClient("http://fas", client=wire)
        args = {"type": kind}
        if kind == "ratios":
            args["metrics"] = ["icr"]
        a = await execute_analysis("run_analysis", args, ctx(fas))
        b = await execute_analysis(
            "run_analysis", {**AUDIT, "scope": {"sheets": ["Юг"]}}, restored(ctx(fas), a)
        )
        next_action = await resume_saved(restored(ctx(fas), b))
        assert next_action["status"] == "pending" and not next_action["facts"]
        assert "settled" not in next_action["data"]
        settled = next_action["settled"]
        assert set(settled) == {"facts", "data", "status", "missing"}
        assert settled["status"] == "ok" and settled["data"]["analysis_id"] == "A"
        assert {f["analysis_id"] for f in settled["facts"]} == {"A"}
        assert any(c["cell"] == "B1" for f in settled["facts"] for c in f["citations"])
        if kind == "full":
            assert settled["data"]["metrics"] == ["icr"]
        done = await resume_saved(restored(ctx(fas), next_action))
        assert {f["analysis_id"] for f in done["facts"]} == {"B"}


@pytest.mark.parametrize("initial_failure", ["not_published", "conflicting_citations"])
async def test_resume_parked_retries_exact_get_without_modifying_other_intent(initial_failure):
    posts, gets = [], []

    def handle(req):
        if req.method == "POST":
            posts.append(req.method)
            if len(posts) == 1:
                return httpx.Response(
                    202, content=b" ", headers={"Operation-Location": "/v1/operations/op-A"}
                )
            return httpx.Response(200, json=saved("B"))
        if req.url.path == "/v1/operations/op-A":
            return httpx.Response(
                200,
                json={
                    "kind": "analysis",
                    "id": "op-A",
                    "status": "succeeded",
                    "result": {"analysis_id": "A"},
                },
            )
        assert req.url.path == f"/v1/books/{JOB}/analyses/A"
        gets.append(req.method)
        report = saved("A")
        if len(gets) == 1 and initial_failure == "conflicting_citations":
            report["citations"].append({**report["citations"][0], "value": "different"})
        elif len(gets) < 3:
            return httpx.Response(503, json={"code": "not_published"})
        return httpx.Response(200, json=report)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as wire:
        fas = FasClient("http://fas", client=wire)
        a = await execute_analysis("run_analysis", AUDIT, ctx(fas))
        key = a["state"]["fas_v2"]["origin_key"]
        for _ in range(2):
            a = await resume_saved(restored(ctx(fas), a))
        b = await execute_analysis(
            "run_analysis", {**AUDIT, "scope": {"sheets": ["План"]}}, restored(ctx(fas), a)
        )
        pending = await resume_saved(restored(ctx(fas), b))
        assert pending["status"] == "pending" and "settled" not in pending
        m = pending["state"]["fas_v2"]
        assert key in m["parked"] and m["pending"]["phase"] == "submit"
        assert not m["views"] and not m["reports"]
        done = await resume_saved(restored(ctx(fas), pending))
        assert done["data"]["analysis_id"] == "B"
        other = restored(ctx(fas), done)
        other.thread_id = "elsewhere"
        assert (await resume_parked(other, key))["status"] == "unavailable"
        assert (await resume_parked(restored(ctx(fas), done), "other"))["status"] == "unavailable"
        assert len(gets) == 1
        retry = await resume_parked(restored(ctx(fas), done), key)
        assert retry["status"] == "unavailable" and key in retry["state"]["fas_v2"]["parked"]
        c = restored(ctx(fas), retry)
        c.settings = SimpleNamespace(v2_suspended=True)
        ready = await resume_parked(c, key)
        assert ready["status"] == "ok" and ready["data"]["analysis_id"] == "A"
        assert ready["facts"][1]["citations"][0]["cell_id"] == "S!B1"
        memory = ready["state"]["fas_v2"]
        assert not memory["parked"] and memory["last_report"] == done["data"]["report_ref"]
        assert gets == ["GET"] * 3 and posts == ["POST"] * 2


@pytest.mark.parametrize(
    "event",
    ["read_timeout", "write_error", "missing_id", "bad_json", 409, 429, 503, 504],
)
async def test_uncertain_write_never_reposts_or_advances_queue(event):
    posts = []

    def handle(req):
        assert req.method == "POST"
        posts.append(req)
        if event == "read_timeout":
            raise httpx.ReadTimeout("lost reply", request=req)
        if event == "write_error":
            raise httpx.WriteError("lost connection", request=req)
        if event == "missing_id":
            return httpx.Response(202, json={"kind": "analysis"})
        if event == "bad_json":
            return httpx.Response(200, content=b"{")
        code = "request_in_progress" if event == 409 else "dependency_unavailable"
        return httpx.Response(event, json={"code": code, "retryable": event != 409})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as wire:
        fas = FasClient("http://fas", client=wire)
        first = await execute_analysis("run_analysis", AUDIT, ctx(fas))
        intent = first["data"]["intent_ref"]
        other = {**AUDIT, "scope": {"sheets": ["План"]}}
        queued = await execute_analysis("run_analysis", other, restored(ctx(fas), first))
        out = await resume_saved(restored(ctx(fas), queued))
        for age in (1, 301, 86_401):
            m = out["state"]["fas_v2"]
            a = m["pending"]
            assert a["phase"] == "reconcile" and a["blocked_reason"]
            assert a["action_id"] == m["origin_key"] == posts[0].headers["idempotency-key"]
            assert a["body"] == json.loads(posts[0].content)
            assert a["fingerprint"] == hashlib.sha256(posts[0].content).hexdigest()
            assert len(m["queue"]) == 1 and not m["reports"]
            a["created"] -= age
            check = await execute_analysis(
                "analysis_status", {"intent_ref": intent}, restored(ctx(fas), out)
            )
            assert check["status"] == "pending" and check["data"]["intent_ref"] == intent
            out = await resume_saved(restored(ctx(fas), check))
            assert out["status"] == "unavailable" and not out["facts"]
        assert len(posts) == 1


async def test_legacy_or_missing_checkpoint_cannot_authorize_submission():
    def handle(req):
        pytest.fail("POST without a current dispatch checkpoint")

    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as wire:
        fas = FasClient("http://fas", client=wire)
        out = await execute_analysis("run_analysis", AUDIT, ctx(fas))
        unarmed = await resume_analysis(restored(ctx(fas), out), invocation_id="new")
        assert unarmed["missing"] == ["submission_checkpoint_required"]
        old = out["state"]["fas_v2"]["pending"]
        for field in ("action_id", "send_token", "fingerprint", "retried", "load_receipts"):
            del old[field]
        after = await resume_saved(restored(ctx(fas), out))
        assert after["missing"] == ["submission_outcome_unknown"]
        assert after["state"]["fas_v2"]["pending"]["phase"] == "reconcile"


async def test_cancelled_post_before_receipt_is_not_replayed_on_restart():
    calls = []

    def handle(req):
        calls.append(req.method)
        raise asyncio.CancelledError

    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as wire:
        fas = FasClient("http://fas", client=wire)
        prepared = await execute_analysis("run_analysis", AUDIT, ctx(fas))
        checkpoint = {"state": arm_submission(restored(ctx(fas), prepared), "first")}
        with pytest.raises(asyncio.CancelledError):
            await resume_analysis(restored(ctx(fas), checkpoint), invocation_id="first")
        after = await resume_saved(restored(ctx(fas), checkpoint))
        assert after["missing"] == ["submission_outcome_unknown"] and not after["facts"]
        assert calls == ["POST"]


@pytest.mark.parametrize("status,code", [(409, "builder_unstable"), (422, "invalid_request")])
async def test_rejection_is_final_for_same_action_and_frees_next_profile(status, code):
    bodies = []

    def handle(req):
        bodies.append(json.loads(req.content))
        if len(bodies) == 1:
            return httpx.Response(status, json={"code": code, "retryable": False})
        return httpx.Response(200, json=saved("B", ()))

    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as wire:
        fas = FasClient("http://fas", client=wire)
        a = await execute_analysis("run_analysis", AUDIT, ctx(fas))
        b = await execute_analysis("run_analysis", {**AUDIT, "rules": []}, restored(ctx(fas), a))
        assert a["data"]["intent_ref"] != b["data"]["intent_ref"]
        promoted = await resume_saved(restored(ctx(fas), b))
        assert promoted["missing"] == ["next_analysis_prepared"]
        done = await resume_saved(restored(ctx(fas), promoted))
        assert done["data"]["analysis_id"] == "B" and done["data"]["checks_passed"] is None
        replay = await execute_analysis(
            "run_analysis", {**AUDIT, "rules": None, "scope": None}, restored(ctx(fas), done)
        )
        assert replay["data"]["replay"] and replay["missing"] == [f"submission_rejected_{status}"]
        assert bodies == [{**AUDIT, "async": True}, {**AUDIT, "rules": [], "async": True}]


async def test_profile_recovery_precedes_catalog_and_version_refresh():
    calls = []

    def handle(req):
        calls.append(req.url.path)
        return httpx.Response(200, json={"metrics": ["icr"]})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as wire:
        fas = FasClient("http://fas", client=wire)
        c = ctx(fas)
        c.state["fcb_etag"] = "old"
        first = await execute_analysis("run_analysis", {"type": "full"}, c)
        c = restored(ctx(fas), first)
        c.state["fcb_etag"] = "new"
        c.state["fas_v2"]["pinned_request_snapshot"] = {"build_key": "different"}
        again = await execute_analysis(
            "run_analysis",
            {"type": "full", "scope": {"sheets": None}, "metrics": None, "selection": None},
            c,
        )
        assert first["data"]["intent_ref"] == again["data"]["intent_ref"]
        pending = again["state"]["fas_v2"]["pending"]
        assert pending["accepted_snapshot"] == {"summary_etag": "old"}
        assert pending["body"] == {"type": "full", "async": True, "metrics": ["icr"]}
        assert calls == ["/v1/capabilities"]


async def test_failed_operation_remains_identifiable_after_a_distinct_profile_succeeds():
    posts = []

    def handle(req):
        if req.method == "POST":
            posts.append(req.headers["Idempotency-Key"])
            if len(posts) == 1:
                return httpx.Response(202, json={"id": "A", "kind": "analysis"})
            return httpx.Response(200, json=saved("B"))
        assert req.url.path == "/v1/operations/A"
        return httpx.Response(
            200, json={"id": "A", "status": "failed", "error": {"code": "builder_unstable"}}
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as wire:
        fas = FasClient("http://fas", client=wire)
        a = await execute_analysis("run_analysis", AUDIT, ctx(fas))
        intent = a["data"]["intent_ref"]
        accepted = await resume_saved(restored(ctx(fas), a))
        b = await execute_analysis(
            "run_analysis",
            {**AUDIT, "scope": {"sheets": ["South"]}},
            restored(ctx(fas), accepted),
        )
        next_action = await resume_saved(restored(ctx(fas), b))
        done = await resume_saved(restored(ctx(fas), next_action))
        assert done["data"]["analysis_id"] == "B"
        old = await execute_analysis(
            "analysis_status", {"intent_ref": intent}, restored(ctx(fas), done)
        )
        assert old["missing"] == ["builder_unstable"] and not old["facts"]
        assert len(set(posts)) == len(posts) == 2


@pytest.mark.parametrize("kind", ["analysis", "book.load"])
async def test_suspended_can_poll_confirmed_ids_after_disconnect_but_never_start_work(kind):
    calls = []
    result = (
        {"analysis_id": "A"}
        if kind == "analysis"
        else {"build_key": "abc", "state_seq": 0, "derive_key": "123"}
    )

    def handle(req):
        calls.append((req.method, req.url.path))
        if req.method == "POST":
            return httpx.Response(202, json={"id": "op1", "kind": kind})
        if len(calls) == 2:
            raise httpx.ReadError("disconnected", request=req)
        if req.url.path == "/v1/operations/op1":
            return httpx.Response(
                200, json={"id": "op1", "kind": kind, "status": "succeeded", "result": result}
            )
        return httpx.Response(200, json=saved())

    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as wire:
        fas = FasClient("http://fas", client=wire)
        first = await execute_analysis("run_analysis", AUDIT, ctx(fas))
        accepted = await resume_saved(restored(ctx(fas), first))
        broken = await resume_saved(restored(ctx(fas), accepted))
        assert broken["state"]["fas_v2"]["pending"]["op"] == "op1"
        c = restored(ctx(fas), broken)
        c.settings = SimpleNamespace(v2_suspended=True)
        denied = await execute_analysis("run_analysis", {**AUDIT, "rules": []}, c)
        assert denied["missing"] == ["new_operations_suspended"]
        completed = await resume_saved(c)
        out = await resume_saved(restored(c, completed))
        if kind == "analysis":
            assert out["status"] == "ok" and out["data"]["analysis_id"] == "A"
            assert calls[-1] == ("GET", f"/v1/books/{JOB}/analyses/A")
        else:
            assert out["missing"] == ["new_operations_suspended"]
            pending = out["state"]["fas_v2"]["pending"]
            assert pending["phase"] == "submit" and pending["accepted_snapshot"] == result
            assert pending["load_receipts"][0]["op"] == "op1"
            assert pending["load_receipts"][0]["key"] == pending["action_id"] != pending["key"]
            assert pending["body"] == {
                **AUDIT,
                "async": True,
                "build_key": "abc",
                "min_state_seq": 0,
            }
        assert calls[:3] == [
            ("POST", f"/v1/books/{JOB}/analyses"),
            ("GET", "/v1/operations/op1"),
            ("GET", "/v1/operations/op1"),
        ]
        assert len(calls) == (4 if kind == "analysis" else 3)


def test_maybe_sent_overrides_final_http_code():
    action = Action(key="k", owner="o", thread="t", job=JOB, body={}, created=0)
    exc = FasError(409, "builder_unstable")
    exc.maybe_sent = True
    assert submission_error(action, exc)[0] == "pending"
    assert action.phase == "reconcile"
