"""Cycle 7 P1.4–5. Count actual FCA submissions at the FasClient transport boundary."""

import json

import httpx
import pytest
from langgraph.checkpoint.memory import MemorySaver

from finance_context_agent.app import create_app
from finance_context_agent.clients.fas import FasClient
from finance_context_agent.clients.registry import MemoryBookRegistry
from finance_context_agent.settings import Settings
from finance_context_agent.v2.graph import build_v2_graph
from finance_context_agent.v2.tools.analysis import execute_analysis, resume_analysis
from tests.test_v2_audit_actions import JOB, ctx, restored, saved
from tests.test_v2_engine import Gateway, Legacy, Lock, fn

QUESTION = "Сделай аудит и покажи список замечаний."
AUDIT = {"type": "audit"}
BODY = {**AUDIT, "async": True}


class DuplicateSubmission(AssertionError):
    """Redelivery issued two POSTs with distinct keys."""


class MissingReplay(AssertionError):
    """A repeated action issued one POST but lost its completed answer."""


class LostIntent(AssertionError):
    """A nonterminal response was interpreted as a final rejection."""


def finish(messages):
    result = json.loads(messages[-1]["content"])
    refs = result.get("operation_result", result)["fact_refs"]
    return fn("finish", {"parts": [{"quote": QUESTION, "refs": refs, "missing": not refs}]}, "f")


def audit_app(fas, planner, saver):
    settings = Settings(
        agent_engine="v2", v2_tool_mode="native", auth_disabled=True, op_wait_sec=0.01
    )
    registry = MemoryBookRegistry({"local:local": [JOB]})
    graph = build_v2_graph(None, planner, saver, settings, registry=registry, fas=fas)
    return create_app(settings, graph=Legacy(), v2_graph=graph, registry=registry, lock=Lock())


async def deliver(app, key):
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://fca.test"
    ) as client:
        response = await client.post(
            "/v1/chat/completions",
            headers={"Idempotency-Key": key},
            json={
                "thread_id": "audit",
                "job_id": JOB,
                "messages": [{"role": "user", "content": QUESTION}],
            },
        )
    assert response.status_code == 200
    return response.json()


async def repeat_audit(rebuild, *, second_key="one", explicit_null=False, pending=False):
    posts, reports = [], []
    ready = not pending

    def handler(req):
        assert req.headers["X-User-Id"] == "local:local"
        if req.method == "POST":
            assert req.url.path == f"/v1/books/{JOB}/analyses"
            posts.append((req.headers["Idempotency-Key"], json.loads(req.content)))
            return httpx.Response(202, json={"id": f"op{len(posts)}", "kind": "analysis"})
        assert req.method == "GET"
        ident = req.url.path.rsplit("/", 1)[-1]
        if "/operations/" in req.url.path:
            assert ident == f"op{len(posts)}"
            if not ready:
                return httpx.Response(
                    200, json={"id": ident, "status": "running", "kind": "analysis"}
                )
            return httpx.Response(
                200,
                json={
                    "id": ident,
                    "status": "succeeded",
                    "kind": "analysis",
                    "result": {"analysis_id": f"N{len(posts)}"},
                },
            )
        assert req.url.path == f"/v1/books/{JOB}/analyses/N{len(posts)}"
        reports.append(ident)
        return httpx.Response(200, json=saved(ident))

    starts = []

    def propose(messages):
        if len(messages) > 2:
            return finish(messages)
        args = {**AUDIT, "scope": None} if starts and explicit_null else AUDIT
        starts.append(args)
        return fn("run_analysis", args, "a")

    planner = Gateway([propose] * 4)
    saver = MemorySaver()
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as wire:
        app = audit_app(FasClient("http://fas", client=wire), planner, saver)
        first = await deliver(app, "one")
        if pending:
            assert not first["satisfactory"] and not reports
            assert "v2:operation_pending" in first["gaps"]
            ready = True
        else:
            assert first["satisfactory"] and reports == ["N1"]
        assert len(posts) == 1 and posts[0][0] and posts[0][1] == BODY
        if rebuild:
            # Recreate graph and HTTP app against the same checkpoint store.
            app = audit_app(FasClient("http://fas", client=wire), planner, saver)
        replay = await deliver(app, second_key)
    assert starts[0] == AUDIT
    if len(posts) == 2:
        assert len(starts) == 2 and reports == ["N1", "N2"] and replay["satisfactory"]
        assert posts[1][0] and posts[1][0] != posts[0][0]
        assert posts[1][1] == {**BODY, "build_key": "abc", "min_state_seq": 0}
    else:
        assert len(posts) == 1 and set(reports) == {"N1"}
    return first, replay, starts, len(posts)


@pytest.mark.parametrize("rebuild", [False, True])
@pytest.mark.parametrize("pending", [False, True])
@pytest.mark.xfail(strict=True, raises=DuplicateSubmission, reason="P1.4: null changes issuer")
async def test_client_key_owns_one_audit_even_if_planner_adds_null_scope(rebuild, pending):
    first, replay, starts, count = await repeat_audit(rebuild, explicit_null=True, pending=pending)
    if count == 2:
        assert starts[1] == {**AUDIT, "scope": None}
        raise DuplicateSubmission("Same client request submitted N1 and N2 with distinct keys")
    assert count == 1 and starts == [AUDIT] and replay["satisfactory"]
    if not pending:
        assert replay["citations"] == first["citations"]
        assert replay["choices"][0]["message"] == first["choices"][0]["message"]


@pytest.mark.parametrize("rebuild", [False, True])
@pytest.mark.parametrize("second_key,count", [("one", 1), ("two", 2)])
async def test_identical_arguments_only_submit_again_for_a_new_client_key(
    rebuild, second_key, count
):
    _, _, _, submitted = await repeat_audit(rebuild, second_key=second_key)
    assert submitted == count


@pytest.mark.xfail(strict=True, raises=MissingReplay, reason="P1.4: no saved answer replay")
async def test_identical_arguments_replay_saved_answer_without_replanning():
    first, replay, starts, count = await repeat_audit(rebuild=True)
    assert count == 1
    if starts == [AUDIT, AUDIT] and not replay["satisfactory"]:
        assert not replay["citations"] and "v2:part_unconfirmed" in replay["gaps"]
        raise MissingReplay("Second plan returned no findings for a completed audit")
    assert starts == [AUDIT] and replay["satisfactory"]
    assert replay["citations"] == first["citations"]
    assert replay["choices"][0]["message"] == first["choices"][0]["message"]


@pytest.mark.parametrize(
    "status,code",
    [
        pytest.param(
            409,
            "request_in_progress",
            marks=pytest.mark.xfail(
                strict=True, raises=LostIntent, reason="P1.5: request_in_progress loses intent"
            ),
        ),
        (409, "builder_unstable"),
        (422, "invalid_request"),
        (504, "timeout"),
    ],
)
async def test_analysis_status_after_restore_distinguishes_rejection_and_pending(status, code):
    posts = []

    def handler(req):
        assert req.method == "POST" and req.url.path == f"/v1/books/{JOB}/analyses"
        assert req.headers["X-User-Id"] == "c:ig"
        posts.append((req.headers["Idempotency-Key"], json.loads(req.content)))
        retryable = code in {"request_in_progress", "timeout"}
        return httpx.Response(status, json={"code": code, "retryable": retryable})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as wire:
        fas = FasClient("http://fas", client=wire)
        prepared = await execute_analysis("run_analysis", AUDIT, ctx(fas))
        assert prepared["status"] == "pending" and not posts
        intent = prepared["data"]["intent_ref"]
        key = prepared["state"]["fas_v2"]["pending"]["key"]
        outcome = await resume_analysis(restored(ctx(fas), prepared))
        after = restored(ctx(fas), outcome)
        check = await execute_analysis("analysis_status", {"intent_ref": intent}, after)
    assert key and posts == [(key, BODY)]
    assert not outcome["facts"] and not check["facts"]
    pending = after.state["fas_v2"].get("pending")
    if code in {"builder_unstable", "invalid_request"} or (status == 409 and not pending):
        assert not pending and outcome["status"] == "unavailable"
        assert outcome["missing"] == [f"submission_rejected_{status}"]
        assert check["status"] == "missing" and check["missing"] == ["unknown_pending_intent"]
        if code == "request_in_progress":
            raise LostIntent("request_in_progress became submission_rejected_409, intent lost")
        return
    assert pending["key"] == key and pending["body"] == BODY
    assert outcome["status"] == "pending" and "submission_rejected_409" not in outcome["missing"]
    assert check["status"] == "pending" and check["data"]["intent_ref"] == intent
    if status == 504:
        assert outcome["status"] == "pending" and outcome["missing"] == ["temporarily_unavailable"]
