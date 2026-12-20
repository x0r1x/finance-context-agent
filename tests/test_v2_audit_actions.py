"""Public tool action, actual FasClient transport and a rehydrated graph context."""

import json
from types import SimpleNamespace
from uuid import uuid4

import httpx
import pytest

from finance_context_agent.clients.fas import FasClient
from finance_context_agent.clients.registry import MemoryBookRegistry
from finance_context_agent.v2.tools.analysis import (
    arm_submission,
    execute_analysis,
    pin_rendered_findings,
    resume_analysis,
)

JOB = "ab" * 32


def ctx(fas):
    return SimpleNamespace(
        client="c",
        user_id="ig",
        thread_id="t",
        job_id=JOB,
        turn_id="turn-1",
        action_key="key-1",
        state={},
        fas=fas,
        registry=MemoryBookRegistry({"c:ig": [JOB]}),
    )


def restored(context, outcome):
    context.state = json.loads(json.dumps(outcome["state"]))
    return context


async def resume_saved(context):
    """Simulate the graph's write barrier and a single subsequent network step."""
    invocation_id = uuid4().hex
    context.state = json.loads(json.dumps(arm_submission(context, invocation_id)))
    return await resume_analysis(context, invocation_id=invocation_id)


def saved(aid="A", fingers=("cash", "net")):
    return {
        "status": "succeeded",
        "analysis_id": aid,
        "summary": {"code": "audit_completed"},
        "build_key": "abc",
        "versions": {"state_seq": 0, "derive_key": "123"},
        "result_data": {
            "findings": [
                {
                    "code": "cfo_bridge_unchecked" if f == "net" else "rollforward_break",
                    "fingerprint": f,
                    "locations": [{"cell_id": f"S!B{i}", "period_id": "2025"}],
                }
                for i, f in enumerate(fingers, 1)
            ]
        },
        "citations": [
            {
                "cell_id": f"S!B{i}",
                "sheet": "S",
                "cell": f"B{i}",
                "value": str(i),
                "period_id": "2025",
            }
            for i in (1, 2)
        ],
    }


@pytest.mark.asyncio
async def test_restart_polls_same_operation_and_reopens_second_shown_finding():
    paths = []

    def handler(request):
        paths.append((request.method, request.url.path))
        assert request.headers["X-User-Id"] == "c:ig"
        if request.method == "POST":
            assert request.headers["Idempotency-Key"]
            return httpx.Response(202, json={"id": "OP", "kind": "analysis"})
        if request.url.path.endswith("/OP"):
            return httpx.Response(
                200, json={"id": "OP", "status": "succeeded", "result": {"analysis_id": "A"}}
            )
        if request.url.path.endswith("/A"):
            return httpx.Response(200, json=saved())
        raise AssertionError(paths[-1])

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        fas = FasClient("http://fas", client=client)
        context = ctx(fas)
        out = await execute_analysis("run_analysis", {"type": "audit"}, context)
        assert out["status"] == "pending" and not paths
        for _ in range(3):
            context = restored(ctx(fas), out)
            out = await resume_saved(context)
        assert out["status"] == "ok", out
        assert len([p for p in paths if p[0] == "POST"]) == 1
        view = out["data"]["view_ref"]
        context = restored(ctx(fas), out)
        second = await execute_analysis("get_finding", {"view_ref": view, "number": 2}, context)
        assert second["data"]["fingerprint"] == "net"
        assert second["data"]["assessment"] == "unchecked"
        assert second["facts"][0]["citations"][0]["cell"] == "B2"
        assert not any(p.endswith("/findings") for _, p in paths)


async def drive(ctx0, args, steps=8):
    out = await execute_analysis("run_analysis", args, ctx0)
    for _ in range(steps):
        if out["status"] != "pending":
            break
        out = await resume_saved(restored(ctx0, out))
    if "state" in out:
        restored(ctx0, out)
    return out


@pytest.mark.asyncio
async def test_old_list_survives_new_report_same_build_and_filtered_order():
    responses = iter([saved(), saved("B", ("south", "north"))])
    reports = {}

    def handler(req):
        if req.method == "POST":
            b = next(responses)
            reports[b["analysis_id"]] = b
        else:
            b = reports[req.url.path.rsplit("/", 1)[-1]]
        return httpx.Response(200, json=b)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        c = ctx(FasClient("http://fas", client=client))
        first = await drive(c, {"type": "audit"})
        one = await execute_analysis(
            "query_audit",
            {"report_ref": first["data"]["report_ref"], "code": "cfo_bridge_unchecked"},
            c,
        )
        restored(c, one)
        c.action_key = "next"
        second = await drive(c, {"type": "audit"})
        assert first["data"]["view_ref"] != second["data"]["view_ref"]
        f = await execute_analysis(
            "get_finding", {"number": 1, "view_ref": one["data"]["view_ref"]}, c
        )
        assert f["data"]["analysis_id"] == "A" and f["data"]["fingerprint"] == "net"
        c.state = pin_rendered_findings(c.state, second["facts"])
        latest = await execute_analysis("get_finding", {"number": 2}, c)
        assert latest["data"]["analysis_id"] == "B" and latest["data"]["fingerprint"] == "north"
        c.user_id = "other"
        assert (
            await execute_analysis(
                "get_finding", {"number": 1, "view_ref": one["data"]["view_ref"]}, c
            )
        )["status"] == "unavailable"


@pytest.mark.asyncio
@pytest.mark.parametrize("failure", ["connect", "rate_limited", "too_many_inflight"])
async def test_retry_after_admission_refusal_reuses_identical_action(failure):
    keys = []

    def handler(req):
        assert req.method == "POST"
        keys.append(req.headers["idempotency-key"])
        if len(keys) == 1:
            if failure == "connect":
                raise httpx.ConnectError("no connection", request=req)
            return httpx.Response(429, json={"code": failure})
        return httpx.Response(200, json=saved())

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        c = ctx(FasClient("http://fas", client=client))
        o = await execute_analysis("run_analysis", {"type": "audit"}, c)
        o = await resume_saved(restored(c, o))
        assert o["status"] == "pending" and not o["facts"]
        o = await resume_saved(restored(c, o))
        assert o["status"] == "ok" and len(keys) == 2 and len(set(keys)) == 1
        again = await execute_analysis("run_analysis", {"type": "audit"}, restored(c, o))
        assert again["data"]["replay"] and len(keys) == 2


@pytest.mark.asyncio
async def test_load_uses_distinct_followup_key_only_after_explicit_kind_and_success():
    posts = []

    def handler(req):
        if req.method == "POST":
            posts.append(req.headers["idempotency-key"])
            if len(posts) == 1:
                return httpx.Response(
                    202, headers={"Operation-Location": "/v1/operations/L"}, json={}
                )
            return httpx.Response(200, json=saved())
        assert req.url.path == "/v1/operations/L"
        return httpx.Response(
            200,
            json={
                "kind": "book.load",
                "id": "L",
                "status": "succeeded",
                "result": {"build_key": "abc"},
            },
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        c = ctx(FasClient("http://fas", client=client))
        out = await drive(c, {"type": "audit"})
        assert out["status"] == "ok" and posts[1] == FasClient.ratios_after_load_key(posts[0], "L")


@pytest.mark.asyncio
@pytest.mark.parametrize("status", ["cancelled", "failed", "expired"])
async def test_failed_operation_is_not_report_or_success(status):
    def handler(req):
        return (
            httpx.Response(202, json={"id": "OP"})
            if req.method == "POST"
            else httpx.Response(200, json={"id": "OP", "status": status})
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        out = await drive(ctx(FasClient("http://fas", client=client)), {"type": "audit"})
        assert out["status"] == "unavailable" and out["missing"] == [f"operation_{status}"]
        assert not out["facts"] and not out["state"]["fas_v2"].get("pending")


@pytest.mark.asyncio
async def test_conflicting_snapshot_does_not_expose_finding():
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(lambda r: httpx.Response(200, json=saved()))
    ) as client:
        c = ctx(FasClient("http://fas", client=client))
        c.state["fcb_etag"] = '"requested"'
        out = await drive(c, {"type": "audit"})
        assert out["status"] == "unavailable" and not out["facts"]
        assert "requested_snapshot_mismatch" in out["missing"]


@pytest.mark.asyncio
async def test_empty_audit_does_not_claim_passed_rules_and_requires_authorized_report():
    calls = []

    def handler(req):
        calls.append((req.method, req.url.path))
        return httpx.Response(200, json=saved(fingers=()))

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        c = ctx(FasClient("http://fas", client=client))
        assert (await execute_analysis("query_audit", {"report_ref": "other"}, c))[
            "status"
        ] == "missing"
        assert not calls
        out = await drive(c, {"type": "audit"})
        assert out["data"]["found"] == 0 and out["data"]["checks_passed"] is None
        assert "не подтверждает прохождение" in out["facts"][0]["text"]
        assert (await execute_analysis("get_finding", {"number": 2}, c))["status"] == "missing"


@pytest.mark.asyncio
@pytest.mark.parametrize("code", ["cash_rollforward_break", "cash_rollforward_unchecked"])
@pytest.mark.parametrize("status", [None, "passed", "break", "not_checked", "insufficient_data"])
async def test_rule_coverage_survives_reopening_without_warnings(code, status):
    incomplete = status in ("not_checked", "insufficient_data")
    finding = (
        code.endswith("_break") and status == "break" or code.endswith("_unchecked") and incomplete
    )
    body = saved(fingers=("cash",) if finding else ())
    result = body["result_data"]
    if finding:
        result["findings"][0]["code"] = code
    if status:
        common = dict(code=code, axis_id="Cash!r4", row_key="Cash|8", period_id="2025")
        result["rule_coverage"] = [
            dict(common, check="continuity", status="passed", reason=None),
            dict(
                common,
                check="residual",
                status=status,
                reason={
                    "break": "residual",
                    "not_checked": "missing_inflow",
                    "insufficient_data": "missing_basis",
                }.get(status),
            ),
            dict(common, code="unrelated", check="residual", status="not_checked"),
        ]

    def handler(req):
        if req.url.path == "/v1/capabilities":
            return httpx.Response(200, json={"rules": [{"code": code, "title": "Движение денег"}]})
        return httpx.Response(200, json=body)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        c = ctx(FasClient("http://fas", client=client))
        first = await drive(c, {"type": "audit", "rules": [code]})
        view = {"report_ref": first["data"]["report_ref"]}
        for page in (first, await execute_analysis("query_audit", dict(view, code=code), c)):
            assert page["data"]["checks_passed"] is None
            assert page["data"]["found"] == int(finding)
            assert page["status"] == ("partial" if incomplete else "ok")
            assert page["missing"] == (["rule_coverage_incomplete"] if incomplete else [])
            assert ("недостаточно данных" in page["facts"][0]["text"]) == incomplete
            if finding:
                assert page["data"]["items"][0]["fingerprint"] == "cash"
                assert page["facts"][1]["citations"][0]["cell"] == "B1"
        other = await execute_analysis("query_audit", dict(view, code="another_check"), c)
        assert other["status"] == "ok" and not other["missing"]


@pytest.mark.asyncio
async def test_missing_old_report_never_falls_back_to_latest_findings():
    calls = []

    def handler(req):
        calls.append(req.url.path)
        return (
            httpx.Response(200, json=saved())
            if req.method == "POST"
            else httpx.Response(404, json={"code": "not_found"})
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        c = ctx(FasClient("http://fas", client=client))
        out = await drive(c, {"type": "audit"})
        assert out["status"] == "ok"
        missing = await execute_analysis(
            "get_finding", {"number": 2, "view_ref": out["data"]["view_ref"]}, c
        )
        assert missing["status"] in {"unavailable", "missing"} and not missing["facts"]
        assert calls[-1].endswith("/analyses/A") and not any(p.endswith("/findings") for p in calls)


@pytest.mark.asyncio
async def test_full_expands_metric_ids_and_rejects_empty_or_unsupported_profile():
    posts = []
    b = saved()
    b["summary"]["code"] = "full_completed"

    def handler(req):
        if req.method == "GET":
            assert req.url.path == "/v1/capabilities"
            return httpx.Response(
                200, json={"metrics": ["dscr", "icr"], "rules": [{"code": "rule", "title": "A"}]}
            )
        posts.append(json.loads(req.content))
        return httpx.Response(200, json=b)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        c = ctx(FasClient("http://fas", client=client))
        for opts in (
            {"metrics": []},
            {"metrics": ["nonexistent"]},
            {"rules": ["unknown"]},
        ):
            assert (await execute_analysis("run_analysis", {"type": "full", **opts}, c))[
                "status"
            ] == "invalid"
        assert not posts
        out = await drive(c, {"type": "full"})
        assert posts == [{"type": "full", "metrics": ["dscr", "icr"], "async": True}]
        assert out["data"]["metrics"] == posts[0]["metrics"]


@pytest.mark.asyncio
async def test_ratios_require_exact_period_published_value_and_linked_citations():
    report = saved(fingers=())
    report["summary"]["code"] = "ratios_completed"
    report["result_data"]["ratios"] = [
        {
            "metric": "icr",
            "period_id": "2025Q1",
            "variant": "ebit",
            "axis_id": "fin",
            "status": "computed",
            "value": "1.7",
            "cell_ids": ["S!B1"],
        },
        {
            "metric": "icr",
            "period_id": "2025Q2",
            "variant": "ebit",
            "axis_id": "fin",
            "status": "computed",
            "value": "7.9",
            "cell_ids": ["S!B400"],
        },
        {
            "metric": "icr",
            "period_id": "2025Q2",
            "variant": "standard",
            "axis_id": "fin",
            "status": "not_computed",
            "value": "999",
            "cell_ids": ["S!B2"],
        },
    ]

    def handler(req):
        if req.url.path == "/v1/capabilities":
            return httpx.Response(200, json={"metrics": ["icr"]})
        return httpx.Response(200, json=report)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        c = ctx(FasClient("http://fas", client=client))
        out = await drive(c, {"type": "ratios", "metrics": ["icr"]})
        assert out["status"] == "partial" and len(out["facts"]) == 3
        r = await execute_analysis(
            "explain_result", {"metric": "icr", "period": "2025Q1", "variant": "ebit"}, c
        )
        assert r["status"] == "ok" and len(r["facts"]) == 1
        assert "1.7" in r["facts"][0]["text"] and r["facts"][0]["citations"][0]["cell"] == "B1"
        q = await execute_analysis("explain_result", {"metric": "icr", "period": "2025Q2"}, c)
        assert q["status"] == "partial" and not any(x in str(q["facts"]) for x in ["999", "7.9"])


@pytest.mark.asyncio
async def test_trace_uses_saved_execution_and_never_implies_unpublished_branch_is_complete():
    calls = []

    def handler(req):
        calls.append(req.url.path)
        if req.url.path.endswith("/traces"):
            return httpx.Response(
                200,
                json={
                    "analysis_id": "A",
                    "items": [
                        {"execution_id": "x:0", "metric": "icr", "branch_trace": "incomplete"}
                    ],
                },
            )
        if req.url.path.endswith("/traces/x:0"):
            return httpx.Response(
                200,
                json={
                    "analysis_id": "A",
                    "execution_id": "x:0",
                    "branch_trace": "incomplete",
                    "trace": {"actual_inputs": ["cfads"], "evidence_complete": False},
                },
            )
        return httpx.Response(200, json=saved())

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        c = ctx(FasClient("http://fas", client=client))
        await drive(c, {"type": "audit"})
        t = await execute_analysis("explain_result", {"traces": True, "metric": "icr"}, c)
        k = t["data"]["items"][0]["execution_ref"]
        invalid = await execute_analysis("explain_result", {"execution_ref": "wrong"}, c)
        assert invalid["status"] == "missing" and not any(p.endswith("/wrong") for p in calls)
        actual = await execute_analysis("explain_result", {"execution_ref": k}, c)
        assert actual["status"] == "partial" and actual["missing"] == ["trace_incomplete"]
        assert calls[-1].endswith("/analyses/A/traces/x:0")


@pytest.mark.asyncio
async def test_visible_ordinal_is_rendered_order_not_unseen_tool_page():
    def handler(req):
        return httpx.Response(200, json=saved())

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        c = ctx(FasClient("http://fas", client=client))
        z = await drive(c, {"type": "audit"})
        # Only the second item then first were actually displayed, in that order.
        assert (await execute_analysis("get_finding", {"number": 1}, c))["status"] == "missing"
        c.state = pin_rendered_findings(c.state, [z["facts"][2], z["facts"][1]])
        first = await execute_analysis("get_finding", {"number": 1}, c)
        second = await execute_analysis("get_finding", {"number": 2}, c)
        assert first["data"]["fingerprint"] == "net" and second["data"]["fingerprint"] == "cash"
        unseen = await execute_analysis("query_audit", {"code": "cfo_bridge_unchecked"}, c)
        c.state = pin_rendered_findings(unseen["state"], [])
        after = await execute_analysis("get_finding", {"number": 2}, c)
        assert after["data"]["fingerprint"] == "cash"


@pytest.mark.asyncio
async def test_selection_checks_actual_not_merely_declared_inputs():
    b = saved()
    b["summary"]["code"] = "ratios_completed"
    b["result_data"]["ratios"] = [
        {
            "metric": "icr",
            "period_id": "2025",
            "axis_id": "rows",
            "status": "computed",
            "value": "3.9",
            "inputs": ["ebit", "finance"],
            "cell_ids": ["S!B1"],
        },
        {
            "metric": "icr",
            "period_id": "2026",
            "axis_id": "rows",
            "status": "computed",
            "value": "8.4",
            "actual_inputs": ["ebit", "finance"],
            "cell_ids": ["S!B2"],
        },
    ]
    writes = []

    def handler(req):
        if req.url.path == "/v1/capabilities":
            return httpx.Response(200, json={"metrics": ["icr"]})
        if req.method == "POST":
            writes.append(json.loads(req.content))
        return httpx.Response(200, json=b)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        c = ctx(FasClient("http://fas", client=client))
        o = await drive(
            c,
            {
                "type": "ratios",
                "metrics": ["icr"],
                "selection": {
                    "period": "2025",
                    "axis_id": "rows",
                    "required_inputs": ["ebit", "finance"],
                },
            },
        )
        assert o["data"]["found"] == 1 and o["status"] == "partial"
        assert "3.9" not in str(o["facts"]) and "8.4" not in str(o["facts"])
        assert "requested_composition_not_proven" in str(o["missing"])
        assert "selection" not in writes[0]


@pytest.mark.asyncio
async def test_reconciliation_blocks_new_write_on_uncertain_response():
    posts = []

    def handler(req):
        posts.append(req.method)
        return httpx.Response(200, json={"analysis_id": "bad/no/analysis"})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        c = ctx(FasClient("http://fas", client=client))
        z = await drive(c, {"type": "audit"})
        assert z["status"] == "unavailable"
        for _ in range(2):
            z = await resume_saved(restored(c, z))
        assert posts == ["POST"]
        assert z["state"]["fas_v2"]["pending"]["phase"] == "reconcile"


@pytest.mark.asyncio
async def test_expired_dispatch_permission_does_not_generate_fresh_id_or_new_post():
    calls = []

    def handler(req):
        calls.append(req.method)
        return httpx.Response(200, json=saved())

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        c = ctx(FasClient("http://fas", client=client))
        o = await execute_analysis("run_analysis", {"type": "audit"}, c)
        c = restored(c, o)
        c.state = arm_submission(c, "before-restart")
        c.state["fas_v2"]["pending"]["created"] -= 400
        result = await resume_saved(c)
        assert result["status"] == "unavailable" and calls == []
