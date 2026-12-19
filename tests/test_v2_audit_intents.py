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


async def test_public_new_question_not_swallowed_by_pending_book_load():
    """Actual HTTP messages and checkpoints; the two generated POST bodies are distinct."""
    from types import SimpleNamespace

    from langgraph.checkpoint.memory import MemorySaver

    from finance_context_agent.app import create_app
    from finance_context_agent.clients.registry import MemoryBookRegistry
    from finance_context_agent.settings import Settings
    from finance_context_agent.v2.graph import build_v2_graph
    from finance_context_agent.v2.runtime import configured_tools
    from tests.test_v2_audit_actions import JOB
    from tests.test_v2_engine import Legacy, Lock, chat, fn

    q1, q2 = "Сделай общий аудит.", "Отдельно проверь только движение долга на листе Юг."
    scoped = {"type": "audit", "rules": ["debt"], "scope": {"sheets": ["Юг"]}}
    ready = False
    posts, verdicts = [], []

    def handler(req):
        if req.url.path.endswith("/capabilities"):
            return httpx.Response(
                200, json={"metrics": [], "rules": [{"code": "debt", "title": "Движение долга"}]}
            )
        if req.method == "POST":
            body = json.loads(req.content)
            posts.append(body)
            if len(posts) == 1:
                return httpx.Response(202, json={"id": "L", "kind": "book.load"})
            return httpx.Response(200, json=saved("B" if body.get("rules") else "A"))
        assert req.url.path.endswith("/L")
        return httpx.Response(
            200,
            json={
                "id": "L",
                "kind": "book.load",
                "status": "succeeded" if ready else "running",
                "result": {"build_key": "abc"} if ready else {},
            },
        )

    class Planner:
        async def complete(self, *, messages, tools=None):
            data = json.loads(messages[1]["content"])
            if tools[0]["function"]["name"] == "verify_answer":
                ids = {f["analysis_id"] for p in data["parts"] for f in p["evidence"]}
                ok = data["user_question"] == q2 and ids == {"B"}
                verdicts.append((ids, ok))
                return fn(
                    "verify_answer", {"decision": "supported" if ok else "different_scope"}, "j"
                )
            q = data["question"]
            assert q in (q1, q2)
            result = [
                json.loads(m["content"])["operation_result"]
                for m in messages
                if m.get("role") == "user" and "operation_result" in m.get("content", "")
            ]
            if not result:
                if q == q2:
                    assert data["confirmed_focus"]["pending_analyses"][0]["profile"] == {
                        "type": "audit"
                    }
                return fn("run_analysis", scoped if q == q2 else {"type": "audit"}, "run")
            assert result[-1]["data"]["analysis_id"] == "B"
            return fn("finish", {"parts": [{"quote": q, "refs": result[-1]["fact_refs"]}]}, "done")

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as wire:
        settings = Settings(
            agent_engine="v2", v2_tool_mode="native", auth_disabled=True, op_wait_sec=0.01
        )
        reg = MemoryBookRegistry({"local:local": [JOB]})
        graph = build_v2_graph(
            SimpleNamespace(),
            Planner(),
            MemorySaver(),
            settings,
            registry=reg,
            fas=FasClient("http://fas", client=wire),
            tools=configured_tools(),
        )
        app = create_app(settings, graph=Legacy(), v2_graph=graph, registry=reg, lock=Lock())
        first = (await chat(app, q1, job=JOB)).json()
        assert not first["satisfactory"] and not first["citations"] and len(posts) == 1
        ready = True
        second = (await chat(app, q2, job=JOB)).json()
        assert second["satisfactory"] and verdicts == [({"B"}, True)]
        assert [p.get("rules") for p in posts] == [None, None, ["debt"]]
        assert posts[-1]["scope"] == {"sheets": ["Юг"]}


@pytest.mark.parametrize("queue_first", [True, False])
async def test_missing_saved_report_is_retryable_by_id_and_does_not_starve_other_intent(
    queue_first,
):
    visible = False
    posts, gets = [], []

    def handler(req):
        path = req.url.path
        if path.endswith("/capabilities"):
            return httpx.Response(
                200, json={"metrics": [], "rules": [{"code": "scope", "title": "A scoped rule"}]}
            )
        if req.method == "POST":
            b = json.loads(req.content)
            posts.append((b, req.headers["idempotency-key"]))
            return (
                httpx.Response(200, json=saved("B"))
                if b.get("rules")
                else httpx.Response(202, json={"id": "Aop", "kind": "analysis"})
            )
        gets.append(path)
        if path.endswith("/Aop"):
            return httpx.Response(
                200,
                json={
                    "id": "Aop",
                    "kind": "analysis",
                    "status": "succeeded",
                    "result": {"analysis_id": "A"},
                },
            )
        assert path.endswith("/A")
        return (
            httpx.Response(200, json=saved("A"))
            if visible
            else httpx.Response(404, json={"code": "not_found"})
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as wire:
        fas = FasClient("http://fas", client=wire)
        c = ctx(fas)
        a = await execute_analysis("run_analysis", {"type": "audit"}, c)
        ar = a["data"]["intent_ref"]

        # Each step recreates the context from serialized JSON, just like a process restart.
        async def advance(out):
            return await resume_analysis(restored(ctx(fas), out))

        async def op(out, name, args, key):
            c = restored(ctx(fas), out)
            c.turn_id = c.action_key = key
            return await execute_analysis(name, args, c)

        a = await advance(a)
        a = await advance(a)
        assert a["state"]["fas_v2"]["pending"]["phase"] == "result"
        if not queue_first:
            a = await advance(a)
            assert a["missing"] == ["analysis_report_unavailable"] and not a["facts"]
        b = await op(a, "run_analysis", {"type": "audit", "rules": ["scope"]}, "different-intent")
        br = b["data"]["intent_ref"]
        assert ar != br
        b = await op(b, "analysis_status", {"intent_ref": br}, "status-only")
        for _ in range(4):
            b = await advance(b)
            if b["status"] != "pending":
                break
            assert not b["facts"]
        assert b["status"] == "ok" and b["data"]["analysis_id"] == "B"
        assert len(gets) == 2 and gets[-1].endswith("/analyses/A")
        assert len(posts) == 2 and posts[0][1] != posts[1][1] and posts[1][0]["rules"] == ["scope"]
        # A still has a stable intent and ID, but not a confirmed report or invented finding.
        a = await op(b, "analysis_status", {"intent_ref": ar}, "retry-a-by-read")
        assert a["status"] == "unavailable" and a["data"]["analysis_id"] == "A" and not a["facts"]
        assert len(posts) == 2
        # Retried original A POST delivery is a read, not a new POST. Another user cannot read it.
        x = await op(a, "run_analysis", {"type": "audit"}, "key-1")
        assert x["status"] == "unavailable" and len(posts) == 2
        other = restored(ctx(fas), a)
        other.user_id = "other"
        before = len(gets)
        assert (await execute_analysis("analysis_status", {"intent_ref": ar}, other))[
            "status"
        ] == "unavailable"
        assert len(gets) == before
        visible = True
        a = await op(a, "analysis_status", {"intent_ref": ar}, "retry-a-by-read")
        assert a["status"] == "ok" and a["data"]["analysis_id"] == "A" and len(posts) == 2
        m = a["state"]["fas_v2"]
        assert not m["parked"] and m["reports"][m["last_report"]]["id"] == "B"


@pytest.mark.parametrize("kind", ["unknown_submit", "missing_load"])
async def test_unconfirmed_post_or_missing_load_is_not_a_parked_result(kind):
    posts = []

    def handler(req):
        if req.method == "POST":
            posts.append(json.loads(req.content))
            return (
                httpx.Response(200, json={})
                if kind == "unknown_submit"
                else httpx.Response(202, json={"id": "L", "kind": "book.load"})
            )
        assert req.url.path.endswith("/L")
        return httpx.Response(404, json={"code": "not_found"})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as wire:
        c = ctx(FasClient("http://fas", client=wire))
        a = await execute_analysis("run_analysis", {"type": "audit"}, c)
        a = await resume_analysis(restored(c, a))
        c = restored(c, a)
        c.action_key = "B"
        b = await execute_analysis(
            "run_analysis", {"type": "audit", "scope": {"sheets": ["Other"]}}, c
        )
        for _ in range(3):
            b = await resume_analysis(restored(c, b))
        mem = b["state"]["fas_v2"]
        assert len(posts) == 1 and not mem.get("parked") and not mem["reports"]
        assert len(mem["queue"]) == 1 and not b["facts"]
