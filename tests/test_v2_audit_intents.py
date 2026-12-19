"""Independent typed audit intents on a primed vs still-loading book."""

import json

import httpx
import pytest

from finance_context_agent.clients.fas import FasClient
from finance_context_agent.v2.tools.analysis import (
    execute_analysis,
    pending_profiles,
    resume_analysis,
)
from tests.test_v2_audit_actions import ctx, restored, saved


@pytest.mark.parametrize("cold", [True, False])
async def test_two_audit_intents_get_their_own_profile_result_and_submit_key(cold):
    posts, load_gets = [], []
    payloads = {"A": saved("A", ("alpha", "beta")), "B": saved("B", ("scoped",))}

    def handler(req):
        path = req.url.path
        if path.endswith("/capabilities"):
            return httpx.Response(
                200, json={"metrics": [], "rules": [{"code": "scoped", "title": "Control B"}]}
            )
        if req.method == "POST":
            body = json.loads(req.content)
            posts.append((body, req.headers["idempotency-key"]))
            if cold and len(posts) == 1:
                return httpx.Response(202, json={"id": "L", "kind": "book.load"})
            return httpx.Response(200, json=payloads["B" if body.get("rules") else "A"])
        if path.endswith("/L"):
            load_gets.append(1)
            return httpx.Response(
                200,
                json={
                    "kind": "book.load",
                    "id": "L",
                    "status": "running" if len(load_gets) == 1 else "succeeded",
                    "result": {"build_key": "abc"},
                },
            )
        return httpx.Response(200, json=payloads[path.rsplit("/", 1)[-1]])

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as wire:
        c = ctx(FasClient("http://fas", client=wire))

        async def save(name, args):
            o = await execute_analysis(name, args, c)
            if "state" in o:
                restored(c, o)
            return o

        async def step():
            o = await resume_analysis(c)
            restored(c, o)
            return o

        common = {"type": "audit"}
        scoped = {**common, "rules": ["scoped"], "scope": {"sheets": ["Selected tab"]}}
        await save("run_analysis", common)
        a = await step()
        if cold:
            assert a["status"] == "pending"
            assert (await step())["missing"] == ["operation_running"]
        else:
            assert a["data"]["analysis_id"] == "A"
        c.turn_id = c.action_key = "another-real-request"
        prep = await save("run_analysis", scoped)
        assert prep["status"] == "pending"
        assert (await save("run_analysis", scoped))["status"] == "pending"
        opts = pending_profiles(c.state["fas_v2"])
        if cold:
            assert len(opts) == 2
            assert (await save("analysis_status", {}))["status"] == "ambiguous"
            assert (await save("analysis_status", {"intent_ref": "invented"}))[
                "status"
            ] == "missing"
            c.state["fas_v2"]["queue"][0]["action"]["created"] = 1
        assert (await save("analysis_status", {"intent_ref": opts[-1]["intent_ref"]}))[
            "status"
        ] == "pending"
        for _ in range(10):
            result = await step()
            if result["status"] != "pending":
                break
            assert not result["facts"], "Different pending audit must not masquerade as requested B"
        assert result["data"]["analysis_id"] == "B" and result["status"] == "ok"
        assert (await save("run_analysis", scoped))["data"]["replay"]
        completed = await save("analysis_status", {"intent_ref": opts[-1]["intent_ref"]})
        assert completed["data"]["analysis_id"] == "B"
        assert completed["data"]["profile"].get("rules") == ["scoped"]
        reports = c.state["fas_v2"]["reports"]
        by_id = {r["id"]: rr for rr, r in reports.items()}
        assert set(by_id) == {"A", "B"}
        first = await save("query_audit", {"report_ref": by_id["A"]})
        assert (await save("get_finding", {"view_ref": first["data"]["view_ref"], "number": 2}))[
            "data"
        ]["fingerprint"] == "beta"
        assert len(posts) == (3 if cold else 2)
        assert len({k for _, k in posts}) == len(posts)
        assert [p.get("rules") for p, _ in posts] == (
            [None, None, ["scoped"]] if cold else [None, ["scoped"]]
        )
        assert posts[-1][0]["build_key"] == "abc" and posts[-1][0]["min_state_seq"] == 0
        assert posts[-1][0]["scope"] == {"sheets": ["Selected tab"]}
        if cold:
            assert len(load_gets) == 2 and posts[1][1] == FasClient.ratios_after_load_key(
                posts[0][1], "L"
            )
