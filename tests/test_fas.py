"""Клиент сервиса анализа: актор, повторы, операции, ошибки, кеш."""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import time
from pathlib import Path
from typing import Any

import httpx
import pytest

from finance_context_agent.clients.fas import DecisionOutcome, FasClient, FasError, FasPending
from finance_context_agent.settings import Settings


def _problem(
    status: int, code: str, *, retryable: bool = False, retry_after: int | None = None
) -> httpx.Response:
    body: dict[str, Any] = {
        "type": "about:blank",
        "title": code,
        "status": status,
        "detail": code,
        "code": code,
        "retryable": retryable,
        "retry_after": retry_after,
    }
    return httpx.Response(status, json=body)


class _Script:
    """Очередь ответов на каждый путь; запросы записываются."""

    def __init__(self) -> None:
        self.calls: list[httpx.Request] = []
        self.queues: dict[tuple[str, str], list[Any]] = {}

    def push(self, method: str, path: str, *responses: Any) -> _Script:
        self.queues.setdefault((method, path), []).extend(responses)
        return self

    def handler(self, request: httpx.Request) -> httpx.Response:
        self.calls.append(request)
        queue = self.queues.get((request.method, request.url.path))
        if not queue:
            return httpx.Response(500, json={"code": "unexpected", "path": request.url.path})
        # Последний ответ в очереди повторяется.
        item = queue.pop(0) if len(queue) > 1 else queue[0]
        if isinstance(item, Exception):
            raise item
        return item


def _client(script: _Script, *, wait: float = 25.0) -> tuple[FasClient, list[float]]:
    sleeps: list[float] = []

    async def fake_sleep(seconds: float) -> None:
        sleeps.append(seconds)

    http = httpx.AsyncClient(transport=httpx.MockTransport(script.handler))
    return FasClient("http://fas", client=http, wait=wait, sleep=fake_sleep), sleeps


_ANALYSIS = {"analysis_id": "a1", "result_data": {"ratios": []}, "citations": []}
_ANALYSES = "/v1/books/job-1/analyses"
_QUESTIONS = "/v1/books/job-1/questions"


async def test_actor_headers_and_idempotency_key_on_post() -> None:
    script = _Script().push("POST", _ANALYSES, httpx.Response(200, json=_ANALYSIS))
    fas, _ = _client(script)
    body = await fas.ratios("librechat:alice", "job-1", ["dscr"], key="k-actor")
    assert body["analysis_id"] == "a1"
    request = script.calls[0]
    assert request.headers["x-user-id"] == "librechat:alice"
    assert request.headers["x-client-id"] == "finance-context-agent"
    assert request.headers["idempotency-key"]
    assert request.content == b'{"type":"ratios","metrics":["dscr"]}'


async def test_get_has_actor_but_no_idempotency_key() -> None:
    script = _Script().push(
        "GET", _QUESTIONS, httpx.Response(200, json={"questions": [{"question_id": "q"}]})
    )
    fas, _ = _client(script)
    assert await fas.questions("u", "job-1") == [{"question_id": "q"}]
    request = script.calls[0]
    assert request.headers["x-user-id"] == "u"
    assert "idempotency-key" not in request.headers


async def test_retries_504_with_the_same_key_and_waits_retry_after() -> None:
    script = _Script().push(
        "POST",
        _ANALYSES,
        _problem(504, "deadline_exceeded", retryable=True, retry_after=1),
        httpx.Response(200, json=_ANALYSIS),
    )
    fas, sleeps = _client(script)
    await fas.ratios("u", "job-1", ["dscr"], key="k-1")
    assert len(script.calls) == 2
    assert script.calls[0].headers["idempotency-key"] == script.calls[1].headers["idempotency-key"]
    assert sleeps == [1.0]


async def test_retries_409_request_in_progress() -> None:
    script = _Script().push(
        "POST",
        _ANALYSES,
        _problem(409, "request_in_progress", retryable=True, retry_after=None),
        httpx.Response(200, json=_ANALYSIS),
    )
    fas, sleeps = _client(script)
    await fas.ratios("u", "job-1", ["dscr"], key="k-1")
    assert script.calls[0].headers["idempotency-key"] == script.calls[1].headers["idempotency-key"]
    # retry_after нет: ждём нижнюю границу
    assert sleeps == [0.5]


_DECISIONS = "/v1/books/job-1/decisions"
_FAILED_ERR = {"code": "decision_apply_failed", "publication_status": "failed"}


async def test_wait_is_clamped_to_five_seconds() -> None:
    script = _Script().push(
        "GET",
        _QUESTIONS,
        _problem(504, "deadline_exceeded", retryable=True, retry_after=60),
        httpx.Response(200, json={"questions": []}),
    )
    fas, sleeps = _client(script)
    await fas.questions("u", "job-1")
    assert sleeps == [5.0]


async def test_the_key_comes_from_the_caller_and_is_not_made_up() -> None:
    script = _Script().push("POST", _ANALYSES, httpx.Response(200, json=_ANALYSIS))
    fas, _ = _client(script)
    await fas.ratios("u", "job-1", ["dscr"], key="action-a")
    await fas.ratios("u", "job-1", ["dscr"], key="action-b")
    keys = [call.headers["idempotency-key"] for call in script.calls]
    assert keys == ["action-a", "action-b"]


async def test_deadline_gives_pending_with_the_last_code() -> None:
    script = _Script().push(
        "GET",
        _QUESTIONS,
        _problem(504, "deadline_exceeded", retryable=True, retry_after=1),
    )
    fas, _ = _client(script, wait=0.6)
    with pytest.raises(FasPending) as info:
        await fas.questions("u", "job-1")
    assert info.value.code == "deadline_exceeded"
    assert isinstance(info.value, FasError)


async def test_504_that_is_not_retryable_is_an_error() -> None:
    script = _Script().push("GET", _QUESTIONS, _problem(504, "gateway"))
    fas, _ = _client(script)
    with pytest.raises(FasError) as info:
        await fas.questions("u", "job-1")
    assert (info.value.status, info.value.code) == (504, "gateway")
    assert not isinstance(info.value, FasPending)


async def test_accepted_analysis_waits_for_the_operation() -> None:
    script = (
        _Script()
        .push(
            "POST",
            _ANALYSES,
            httpx.Response(
                202,
                json={"id": "op1", "status": "running"},
                headers={"Location": "/v1/operations/op1", "Retry-After": "1"},
            ),
        )
        .push(
            "GET",
            "/v1/operations/op1",
            httpx.Response(200, json={"id": "op1", "status": "running"}),
            httpx.Response(
                200,
                json={
                    "id": "op1",
                    "status": "succeeded",
                    "result": {"analysis_id": "a7", "resource": "x"},
                },
            ),
        )
        .push(
            "GET",
            f"{_ANALYSES}/a7",
            httpx.Response(200, json={**_ANALYSIS, "analysis_id": "a7"}),
        )
    )
    fas, _ = _client(script)
    body = await fas.ratios("u", "job-1", ["dscr"], key="k-1")
    assert body["analysis_id"] == "a7"
    operation_calls = [c for c in script.calls if c.url.path == "/v1/operations/op1"]
    assert len(operation_calls) == 2
    assert "wait_ms=" in str(operation_calls[0].url)
    assert operation_calls[0].headers["x-user-id"] == "u"


@pytest.mark.parametrize("final", ["failed", "cancelled"])
async def test_failed_operation_is_an_error(final: str) -> None:
    script = (
        _Script()
        .push("POST", _ANALYSES, httpx.Response(202, json={"id": "op1", "status": "running"}))
        .push("GET", "/v1/operations/op1", httpx.Response(200, json={"status": final}))
    )
    fas, _ = _client(script)
    with pytest.raises(FasError) as info:
        await fas.ratios("u", "job-1", ["dscr"], key="k-1")
    assert info.value.code == f"operation_{final}"


async def test_operation_that_never_finishes_is_pending() -> None:
    script = (
        _Script()
        .push("POST", _ANALYSES, httpx.Response(202, json={"id": "op1", "status": "running"}))
        .push("GET", "/v1/operations/op1", httpx.Response(200, json={"status": "running"}))
    )
    fas, _ = _client(script, wait=0.0)
    with pytest.raises(FasPending):
        await fas.ratios("u", "job-1", ["dscr"], key="k-1")


async def test_4xx_is_an_error_with_the_code() -> None:
    script = _Script().push("POST", _ANALYSES, _problem(409, "unsupported_builder_shape"))
    fas, _ = _client(script)
    with pytest.raises(FasError) as info:
        await fas.ratios("u", "job-1", ["dscr"], key="k-1")
    assert (info.value.status, info.value.code) == (409, "unsupported_builder_shape")
    assert not info.value.unavailable
    assert len(script.calls) == 1


async def test_error_without_a_problem_body_has_a_generic_code() -> None:
    script = _Script().push("GET", _QUESTIONS, httpx.Response(404, text="nope"))
    fas, _ = _client(script)
    with pytest.raises(FasError) as info:
        await fas.questions("u", "job-1")
    assert (info.value.status, info.value.code) == (404, "http_404")


async def test_5xx_means_unavailable() -> None:
    script = _Script().push("GET", _QUESTIONS, _problem(503, "down"))
    fas, _ = _client(script)
    with pytest.raises(FasError) as info:
        await fas.questions("u", "job-1")
    assert info.value.unavailable
    assert info.value.status == 503


async def test_timeout_is_retried_with_the_same_key() -> None:
    script = _Script().push(
        "POST",
        _ANALYSES,
        httpx.ReadTimeout("slow"),
        httpx.Response(200, json=_ANALYSIS),
    )
    fas, _ = _client(script)
    body = await fas.ratios("u", "job-1", ["dscr"], key="k-1")
    assert body["analysis_id"] == "a1"
    assert len(script.calls) == 2
    assert script.calls[0].headers["idempotency-key"] == script.calls[1].headers["idempotency-key"]


async def test_timeout_until_the_deadline_is_pending() -> None:
    script = _Script().push("GET", _QUESTIONS, httpx.ReadTimeout("slow"))
    fas, _ = _client(script, wait=0.0)
    with pytest.raises(FasPending) as info:
        await fas.questions("u", "job-1")
    assert (info.value.status, info.value.code) == (504, "timeout")
    assert not info.value.unavailable


async def test_network_error_means_unavailable() -> None:
    script = _Script().push("GET", _QUESTIONS, httpx.ConnectError("boom"))
    fas, _ = _client(script)
    with pytest.raises(FasError) as info:
        await fas.questions("u", "job-1")
    assert info.value.unavailable


async def test_metric_ids_and_metric_are_cached() -> None:
    script = (
        _Script()
        .push("GET", "/v1/capabilities", httpx.Response(200, json={"metrics": ["dscr", "icr"]}))
        .push(
            "GET",
            "/v1/metrics/dscr",
            httpx.Response(200, json={"id": "dscr", "definition": "d"}),
        )
    )
    fas, _ = _client(script)
    assert await fas.metric_ids("u") == ["dscr", "icr"]
    assert await fas.metric_ids("other") == ["dscr", "icr"]
    assert (await fas.metric("u", "dscr"))["definition"] == "d"
    assert (await fas.metric("u", "dscr"))["definition"] == "d"
    assert [c.url.path for c in script.calls] == ["/v1/capabilities", "/v1/metrics/dscr"]


async def test_log_has_no_body(caplog: pytest.LogCaptureFixture) -> None:
    script = _Script().push(
        "GET", _QUESTIONS, httpx.Response(200, json={"questions": [{"secret": 42}]})
    )
    fas, _ = _client(script)
    with caplog.at_level(logging.INFO, logger="finance_context_agent.clients.fas"):
        await fas.questions("u", "job-1")
    line = next(r.getMessage() for r in caplog.records if r.getMessage().startswith("fas call"))
    assert "method=GET" in line
    assert f"path={_QUESTIONS}" in line
    assert "status=200" in line
    assert "attempt=1" in line
    assert "secret" not in line


def test_settings_defaults_switch_the_service_off() -> None:
    settings = Settings(_env_file=None)
    assert settings.fas_base_url == ""
    assert settings.fas_timeout_sec == 30
    assert settings.fas_wait_sec == 60


async def test_429_is_retried_by_the_body_retry_after() -> None:
    script = _Script().push(
        "GET",
        "/v1/metrics/dscr",
        _problem(429, "rate_limited", retryable=True, retry_after=2),
        httpx.Response(200, json={"id": "dscr", "definition": "d"}),
    )
    fas, sleeps = _client(script)
    assert (await fas.metric("u", "dscr"))["definition"] == "d"
    assert sleeps == [2.0]


async def test_429_falls_back_to_the_retry_after_header() -> None:
    limited = httpx.Response(
        429,
        json={"code": "too_many_inflight", "retryable": True},
        headers={"Retry-After": "3"},
    )
    script = _Script().push(
        "GET", "/v1/metrics/dscr", limited, httpx.Response(200, json={"definition": "d"})
    )
    fas, sleeps = _client(script)
    await fas.metric("u", "dscr")
    assert sleeps == [3.0]


async def test_429_until_the_deadline_is_pending() -> None:
    script = _Script().push(
        "GET", "/v1/metrics/dscr", _problem(429, "rate_limited", retryable=True, retry_after=1)
    )
    fas, _ = _client(script, wait=0.6)
    with pytest.raises(FasPending) as info:
        await fas.metric("u", "dscr")
    assert (info.value.status, info.value.code) == (429, "rate_limited")


async def test_429_on_decisions_is_retried_with_the_same_key() -> None:
    script = _Script().push(
        "POST",
        _DECISIONS,
        _problem(429, "book_busy", retryable=True, retry_after=1),
        _ok(_accepted()),
    )
    fas, sleeps = _client(script)
    outcome = await fas.submit_decisions("u", "job-1", [_DECISION], key="k-1")
    assert outcome.status == "accepted"
    posts = _posts(script)
    assert len(posts) == 2
    assert posts[0].headers["idempotency-key"] == posts[1].headers["idempotency-key"]
    assert sleeps == [1.0]


async def test_the_wait_is_logged(caplog: pytest.LogCaptureFixture) -> None:
    script = _Script().push(
        "GET",
        "/v1/metrics/dscr",
        _problem(429, "rate_limited", retryable=True, retry_after=2),
        httpx.Response(200, json={"definition": "d"}),
    )
    fas, _ = _client(script)
    with caplog.at_level(logging.INFO, logger="finance_context_agent.clients.fas"):
        await fas.metric("u", "dscr")
    lines = [r.getMessage() for r in caplog.records]
    assert any("status=429" in line and "retry_in=2.0" in line for line in lines)
    assert not any("retry_in" in line for line in lines if "status=200" in line)


_DECISION = {
    "kind": "concept.set",
    "target": "bk2",
    "value": "cfads",
    "question_id": "q1",
}


def _accepted(index: int = 0) -> dict[str, Any]:
    return {"index": index, "status": "accepted", "duplicate": False, "errors": []}


def _ok(*results: dict[str, Any]) -> httpx.Response:
    return httpx.Response(200, json={"results": list(results), "records": []})


def _journal(*events: dict[str, Any], token: str | None = None) -> httpx.Response:
    return httpx.Response(200, json={"items": list(events), "next_page_token": token})


def _posts(script: _Script) -> list[httpx.Request]:
    return [call for call in script.calls if call.method == "POST"]


def _gets(script: _Script) -> list[httpx.Request]:
    return [call for call in script.calls if call.method == "GET"]


def _after_load_key(key: str) -> str:
    return hashlib.sha256(f"{key}:after-load".encode()).hexdigest()


_EVENT = {"seq": 3, "type": "concept.set", "target": "bk2", "value": "cfads", "question_id": "q1"}


async def test_a_decision_the_service_accepted() -> None:
    script = _Script().push("POST", _DECISIONS, _ok(_accepted()))
    fas, _ = _client(script)
    outcome = await fas.submit_decisions("u", "job-1", [_DECISION], key="k-1")
    assert isinstance(outcome, DecisionOutcome)
    assert (outcome.status, outcome.code) == ("accepted", None)
    assert outcome.results[0]["status"] == "accepted"
    assert _posts(script)[0].content == (
        b'{"decisions":[{"kind":"concept.set","target":"bk2","value":"cfads","question_id":"q1"}]}'
    )


async def test_a_rejected_decision_keeps_the_first_error_code() -> None:
    rejected = {
        "index": 0,
        "status": "rejected",
        "errors": [{"code": "supersede_required"}, {"code": "other"}],
    }
    script = _Script().push("POST", _DECISIONS, _ok(rejected))
    fas, _ = _client(script)
    outcome = await fas.submit_decisions("u", "job-1", [_DECISION], key="k-1")
    assert (outcome.status, outcome.code) == ("rejected", "supersede_required")


async def test_needs_confirm_is_a_rejection_and_a_warning(
    caplog: pytest.LogCaptureFixture,
) -> None:
    item = {"index": 0, "status": "needs_confirm", "errors": [], "warnings": [{"code": "x"}]}
    script = _Script().push("POST", _DECISIONS, _ok(item))
    fas, _ = _client(script)
    with caplog.at_level(logging.WARNING, logger="finance_context_agent.clients.fas"):
        outcome = await fas.submit_decisions("u", "job-1", [_DECISION], key="k-1")
    assert (outcome.status, outcome.code) == ("rejected", "unexpected_needs_confirm")
    assert any("unexpected needs_confirm" in r.getMessage() for r in caplog.records)


@pytest.mark.parametrize(
    "body",
    [
        {"results": []},
        {"results": "x"},
        {},
        {"results": [{"index": 0, "status": "maybe"}]},
        {"results": [_accepted(), _accepted(1)]},
    ],
    ids=["empty", "not_a_list", "no_results", "unknown_status", "count_differs"],
)
async def test_a_body_that_is_not_a_record_goes_to_the_journal(body: dict[str, Any]) -> None:
    # 200 пришёл, но results нечитаем: записано ли решение, знает только журнал.
    script = (
        _Script()
        .push("POST", _DECISIONS, httpx.Response(200, json=body))
        .push("GET", _DECISIONS, _journal(), _journal(_EVENT))
    )
    fas, _ = _client(script)
    outcome = await fas.submit_decisions("u", "job-1", [_DECISION], key="k-1")
    assert (outcome.status, outcome.code) == ("accepted", "bad_decisions")
    assert [call.method for call in script.calls] == ["GET", "POST", "GET"]


async def test_a_body_that_is_not_a_record_and_an_empty_journal_is_unknown() -> None:
    script = (
        _Script().push("POST", _DECISIONS, _ok()).push("GET", _DECISIONS, _journal(), _journal())
    )
    fas, _ = _client(script)
    outcome = await fas.submit_decisions("u", "job-1", [_DECISION], key="k-1")
    assert outcome.status == "unknown"


async def test_a_body_that_is_not_json_goes_to_the_journal() -> None:
    script = (
        _Script()
        .push("POST", _DECISIONS, httpx.Response(200, text="<html>"))
        .push("GET", _DECISIONS, _journal(), _journal(_EVENT))
    )
    fas, _ = _client(script)
    outcome = await fas.submit_decisions("u", "job-1", [_DECISION], key="k-1")
    assert (outcome.status, outcome.code) == ("accepted", "bad_json")


_LOAD_202 = httpx.Response(
    202,
    json={"id": "op9", "status": "running"},
    headers={"Location": "/v1/operations/op9"},
)


async def test_202_waits_for_the_load_and_sends_the_decision_again_with_a_new_key() -> None:
    script = (
        _Script()
        .push("POST", _DECISIONS, _LOAD_202, _ok(_accepted()))
        .push(
            "GET",
            "/v1/operations/op9",
            httpx.Response(200, json={"id": "op9", "status": "running"}),
            httpx.Response(
                200, json={"id": "op9", "kind": "book.load", "status": "succeeded", "result": {}}
            ),
        )
    )
    fas, _ = _client(script)
    outcome = await fas.submit_decisions("u", "job-1", [_DECISION], key="k-1")
    assert outcome.status == "accepted"
    posts = _posts(script)
    assert [call.headers["idempotency-key"] for call in posts] == [
        "k-1",
        _after_load_key("k-1"),
    ]
    # Операции загрузки не нужен analysis_id: пустой result — не ошибка.


@pytest.mark.parametrize("after_load", [False, True])
async def test_202_decision_operation_is_polled_without_reposting(after_load: bool) -> None:
    script = _Script().push("GET", _DECISIONS, _journal())
    if after_load:
        script.push("POST", _DECISIONS, _LOAD_202)
        script.push("GET", "/v1/operations/op9", httpx.Response(200, json={"status": "succeeded"}))
    script.push(
        "POST",
        _DECISIONS,
        httpx.Response(
            202,
            json={
                "id": "op-decision",
                "kind": "book.decisions",
                "status": "running",
            },
        ),
    )
    script.push(
        "GET",
        "/v1/operations/op-decision",
        httpx.Response(200, json={"status": "succeeded", "result": {"results": [_accepted()]}}),
    )
    fas, _ = _client(script)
    outcome = await fas.submit_decisions("u", "job-1", [_DECISION], key="k-1")
    assert (outcome.status, outcome.code) == ("accepted", None)
    expected_keys = ["k-1", _after_load_key("k-1")] if after_load else ["k-1"]
    assert [call.headers["idempotency-key"] for call in _posts(script)] == expected_keys


async def test_a_failed_application_reports_that_the_decision_was_recorded() -> None:
    script = (
        _Script()
        .push("GET", _DECISIONS, _journal())
        .push(
            "POST",
            _DECISIONS,
            httpx.Response(
                202,
                json={
                    "id": "op-decision",
                    "kind": "book.decisions",
                },
            ),
        )
        .push(
            "GET",
            "/v1/operations/op-decision",
            httpx.Response(
                200,
                json={
                    "status": "failed",
                    "payload": {"stage": "decisions.apply", "recorded_state_seq": 1},
                    "error": _FAILED_ERR,
                },
            ),
        )
    )
    fas, _ = _client(script)
    outcome = await fas.submit_decisions("u", "job-1", [_DECISION], key="k-1")
    assert (outcome.status, outcome.code) == ("apply_failed", "decision_apply_failed")
    assert len(_posts(script)) == 1


@pytest.mark.parametrize("snapshot", [None, 0])
@pytest.mark.parametrize(
    ("publication_status", "expected"),
    [("failed", "apply_failed"), ("unconfirmed", "recorded_pending"), (None, "recorded_pending")],
)
async def test_an_untracked_decision_problem_is_direct_proof_for_a_single_choice(
    snapshot: int | None, publication_status: str | None, expected: str
) -> None:
    body = {
        "type": "urn:fas:problem:decision_apply_failed",
        "code": "decision_apply_failed",
        "status": 503,
        "retryable": False,
        "recorded_state_seq": 1,
    }
    if publication_status is not None:
        body["publication_status"] = publication_status
    script = (
        _Script()
        .push(
            "GET",
            _DECISIONS,
            _problem(500, "journal_down") if snapshot is None else _journal(),
            _problem(500, "journal_down"),
        )
        .push(
            "POST",
            _DECISIONS,
            httpx.Response(503, json=body, headers={"content-type": "application/problem+json"}),
        )
    )
    fas, sleeps = _client(script)
    outcome = await fas.submit_decisions("u", "job-1", [_DECISION], key="k-1")
    assert (outcome.status, outcome.code) == (expected, "decision_apply_failed")
    assert [(call.method, call.url.path) for call in script.calls] == [
        ("GET", _DECISIONS),
        ("POST", _DECISIONS),
    ]
    assert not sleeps


@pytest.mark.parametrize(
    ("status", "patch", "count"),
    [
        (503, {"recorded_state_seq": True}, 1),
        (503, {"recorded_state_seq": "1"}, 1),
        (503, {"recorded_state_seq": 0}, 1),
        (503, {"recorded_state_seq": None}, 1),
        (503, {"code": "dependency_unavailable"}, 1),
        (503, {"type": "about:blank"}, 1),
        (503, {"status": 504}, 1),
        (503, {}, 2),
        (500, {}, 1),
    ],
)
async def test_an_untracked_decision_without_singleton_proof_still_checks_the_journal(
    status: int, patch: dict[str, Any], count: int
) -> None:
    body = {
        "type": "urn:fas:problem:decision_apply_failed",
        "code": "decision_apply_failed",
        "status": 503,
        "retryable": False,
        "recorded_state_seq": 1,
        "publication_status": "failed",
        **patch,
    }
    script = (
        _Script()
        .push("GET", _DECISIONS, _journal(), _problem(500, "journal_down"))
        .push(
            "POST",
            _DECISIONS,
            httpx.Response(status, json=body, headers={"content-type": "application/problem+json"}),
        )
    )
    fas, _ = _client(script)
    outcome = await fas.submit_decisions("u", "job-1", [_DECISION] * count, key="k-1")
    assert (outcome.status, outcome.code) == ("unknown", "journal_down")
    assert [call.method for call in script.calls] == ["GET", "POST", "GET"]


@pytest.mark.parametrize("all_recorded", [True, False])
async def test_untracked_batch_only_reports_failed_application_after_proving_every_record(
    all_recorded: bool,
) -> None:
    second = {**_DECISION, "target": "other"}
    events = [_EVENT]
    if all_recorded:
        events.append({**_EVENT, "target": "other", "seq": 4})
    script = (
        _Script()
        .push("GET", _DECISIONS, _journal(), _journal(*events))
        .push(
            "POST",
            _DECISIONS,
            httpx.Response(
                503,
                json={
                    "type": "urn:fas:problem:decision_apply_failed",
                    "code": "decision_apply_failed",
                    "status": 503,
                    "retryable": False,
                    "recorded_state_seq": events[-1]["seq"],
                    "publication_status": "failed",
                },
                headers={"content-type": "application/problem+json"},
            ),
        )
    )
    fas, _ = _client(script)
    outcome = await fas.submit_decisions("u", "job-1", [_DECISION, second], key="k-1")
    assert outcome.status == ("apply_failed" if all_recorded else "unknown")
    assert outcome.code == ("decision_apply_failed" if all_recorded else "recorded_partial")
    assert len(_posts(script)) == 1


@pytest.mark.parametrize("recorded", [False, True])
async def test_an_interrupted_decision_poll_checks_the_journal(recorded: bool) -> None:
    script = (
        _Script()
        .push(
            "POST",
            _DECISIONS,
            httpx.Response(
                202,
                json={
                    "id": "op-decision",
                    "kind": "book.decisions",
                },
            ),
        )
        .push("GET", "/v1/operations/op-decision", _problem(500, "poll_failed"))
        .push("GET", _DECISIONS, _journal(), _journal(_EVENT) if recorded else _journal())
    )
    fas, _ = _client(script)
    outcome = await fas.submit_decisions("u", "job-1", [_DECISION], key="k-1")
    assert outcome.status == ("recorded_pending" if recorded else "unknown")
    assert len(_posts(script)) == 1


@pytest.mark.parametrize(
    ("payload", "count", "status", "code"),
    [
        (
            {"stage": "decisions.apply", "recorded_state_seq": 1},
            1,
            "recorded_pending",
            "poll_failed",
        ),
        (None, 1, "unknown", "no_snapshot"),
        ({"recorded_state_seq": True}, 1, "unknown", "no_snapshot"),
        ({"recorded_state_seq": 0}, 1, "unknown", "no_snapshot"),
        ({"recorded_state_seq": -1}, 1, "unknown", "no_snapshot"),
        ({"recorded_state_seq": "1"}, 1, "unknown", "no_snapshot"),
        ({"recorded_state_seq": 1}, 2, "unknown", "no_snapshot"),
    ],
)
async def test_an_initial_record_survives_unavailable_operation_and_journal(
    payload: dict[str, Any] | None, count: int, status: str, code: str
) -> None:
    body: dict[str, Any] = {"id": "op-decision", "kind": "book.decisions"}
    if payload is not None:
        body["payload"] = payload
    operation = "/v1/operations/op-decision"
    script = (
        _Script()
        .push("GET", _DECISIONS, _problem(500, "snapshot_failed"))
        .push("POST", _DECISIONS, httpx.Response(202, json=body))
        .push("GET", operation, _problem(500, "poll_failed"))
    )
    fas, _ = _client(script)
    decisions = [_DECISION, {**_DECISION, "target": "bk3"}][:count]
    outcome = await fas.submit_decisions("u", "job-1", decisions, key="k-1")
    assert (outcome.status, outcome.code) == (status, code)
    assert [(call.method, call.url.path) for call in script.calls] == [
        ("GET", _DECISIONS),
        ("POST", _DECISIONS),
        ("GET", operation),
    ]


@pytest.mark.parametrize("after_load", [False, True])
@pytest.mark.parametrize(
    ("seq", "count", "end", "status", "code"),
    [
        (1, 1, "error", "recorded_pending", "poll_failed"),
        (1, 1, "deadline", "recorded_pending", "operation_running"),
        (1, 1, "failed", "apply_failed", "decision_apply_failed"),
        (1, 1, "bad_result", "recorded_pending", "bad_decisions"),
        (1, 1, "bad_poll", "recorded_pending", "bad_operation"),
        (1, 1, "succeeded", "accepted", None),
        (0, 1, "error", "unknown", "no_snapshot"),
        ("1", 1, "error", "unknown", "no_snapshot"),
        (True, 1, "error", "unknown", "no_snapshot"),
        (1, 2, "error", "unknown", "no_snapshot"),
    ],
)
async def test_record_from_running_decision_operation_is_retained(
    after_load: bool,
    seq: int | str,
    count: int,
    end: str,
    status: str,
    code: str | None,
) -> None:
    op = "/v1/operations/op-decision"
    script = _Script().push("GET", _DECISIONS, _problem(500, "snapshot_failed"))
    if after_load:
        script.push("POST", _DECISIONS, _LOAD_202)
        script.push(
            "GET",
            "/v1/operations/op9",
            httpx.Response(200, json={"kind": "book.load", "status": "succeeded"}),
        )
    script.push(
        "POST",
        _DECISIONS,
        httpx.Response(202, json={"id": "op-decision", "kind": "book.decisions"}),
    )
    running = {"status": "running", "payload": {"stage": "decisions.apply"}}
    script.push(
        "GET",
        op,
        httpx.Response(
            200, json={**running, "payload": {**running["payload"], "recorded_state_seq": seq}}
        ),
        httpx.Response(200, json=running),
    )
    responses = {
        "error": _problem(500, "poll_failed"),
        "deadline": _problem(504, "operation_running"),
        "failed": httpx.Response(200, json={"status": "failed", "error": _FAILED_ERR}),
        "bad_result": httpx.Response(200, json={"status": "succeeded", "result": {}}),
        "bad_poll": httpx.Response(200, json=[]),
        "succeeded": httpx.Response(
            200, json={"status": "succeeded", "result": {"results": [_accepted()]}}
        ),
    }
    script.push("GET", op, responses[end])
    fas, _ = _client(script)
    decisions = [_DECISION, {**_DECISION, "target": "bk3"}][:count]
    outcome = await fas.submit_decisions("u", "job-1", decisions, key="k-1")
    assert (outcome.status, outcome.code) == (status, code)
    expected_keys = ["k-1", _after_load_key("k-1")] if after_load else ["k-1"]
    assert [call.headers["idempotency-key"] for call in _posts(script)] == expected_keys


async def test_the_poll_budget_can_expire_after_the_record_is_observed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from types import SimpleNamespace

    from finance_context_agent.clients import fas as fas_module

    now = 100.0
    monkeypatch.setattr(fas_module, "time", SimpleNamespace(monotonic=lambda: now))
    operation = "/v1/operations/op-decision"

    async def respond(request: httpx.Request) -> httpx.Response:
        nonlocal now
        requests.append((request.method, request.url.path))
        if request.method == "POST":
            return httpx.Response(202, json={"id": "op-decision", "kind": "book.decisions"})
        if request.url.path == _DECISIONS:
            return _problem(500, "snapshot_failed")
        assert request.url.path == operation
        assert 0 < int(request.url.params["wait_ms"]) <= 1500
        now += 1.6
        return httpx.Response(200, json={
            "status": "running",
            "payload": {"stage": "decisions.apply", "recorded_state_seq": 1},
        })

    requests: list[tuple[str, str]] = []
    async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
        fas = FasClient("http://fas", client=client, wait=2.0)
        outcome = await fas.submit_decisions("u", "job-1", [_DECISION], key="k-1")
    assert (outcome.status, outcome.code) == ("recorded_pending", "operation_running")
    assert requests == [("GET", _DECISIONS), ("POST", _DECISIONS), ("GET", operation)]


@pytest.mark.parametrize(
    ("status", "code"), [(409, "binding_conflict"), (412, "precondition_failed")]
)
async def test_a_terminal_refusal_before_write_retains_its_error(status: int, code: str) -> None:
    script = (
        _Script()
        .push("GET", _DECISIONS, _journal())
        .push(
            "POST", _DECISIONS,
            httpx.Response(202, json={"id": "op-decision", "kind": "book.decisions"}),
        )
        .push(
            "GET", "/v1/operations/op-decision",
            httpx.Response(200, json={
                "status": "failed",
                "payload": {"stage": "decisions.write"},
                "error": {"status": status, "code": code},
            }),
        )
    )
    fas, _ = _client(script)
    with pytest.raises(FasError) as exc:
        await fas.submit_decisions("u", "job-1", [_DECISION], key="k-1")
    assert (exc.value.status, exc.value.code) == (status, code)
    assert len(_posts(script)) == 1


async def test_a_terminal_failure_does_not_discard_the_initial_record() -> None:
    operation = "/v1/operations/op-decision"
    script = (
        _Script()
        .push("GET", _DECISIONS, _problem(500, "snapshot_failed"))
        .push(
            "POST",
            _DECISIONS,
            httpx.Response(
                202,
                json={
                    "id": "op-decision",
                    "kind": "book.decisions",
                    "payload": {"stage": "decisions.apply", "recorded_state_seq": 1},
                },
            ),
        )
        .push(
            "GET",
            operation,
            httpx.Response(200, json={"status": "failed", "error": _FAILED_ERR}),
        )
    )
    fas, _ = _client(script)
    outcome = await fas.submit_decisions("u", "job-1", [_DECISION], key="k-1")
    assert (outcome.status, outcome.code) == ("apply_failed", "decision_apply_failed")
    assert len(_posts(script)) == 1


async def test_202_that_never_finishes_loading_is_not_loaded() -> None:
    script = (
        _Script()
        .push("POST", _DECISIONS, _LOAD_202)
        .push(
            "GET",
            "/v1/operations/op9",
            httpx.Response(200, json={"kind": "book.load", "status": "running"}),
        )
    )
    fas, _ = _client(script, wait=0.3)
    outcome = await fas.submit_decisions("u", "job-1", [_DECISION], key="k-1")
    assert outcome.status == "not_loaded"
    assert len([call for call in script.calls if call.method == "POST"]) == 1


async def test_a_failed_load_is_not_loaded_and_the_decision_is_not_sent_again() -> None:
    script = (
        _Script()
        .push("POST", _DECISIONS, _LOAD_202)
        .push(
            "GET",
            "/v1/operations/op9",
            httpx.Response(200, json={"kind": "book.load", "status": "failed"}),
        )
    )
    fas, _ = _client(script)
    outcome = await fas.submit_decisions("u", "job-1", [_DECISION], key="k-1")
    assert (outcome.status, outcome.code) == ("not_loaded", "operation_failed")
    assert len([call for call in script.calls if call.method == "POST"]) == 1


async def test_a_broken_poll_of_an_unnamed_operation_is_unknown_without_a_journal() -> None:
    script = (
        _Script()
        .push("POST", _DECISIONS, _LOAD_202)
        .push("GET", "/v1/operations/op9", _problem(500, "boom"))
    )
    fas, _ = _client(script)
    outcome = await fas.submit_decisions("u", "job-1", [_DECISION], key="k-1")
    assert (outcome.status, outcome.code) == ("unknown", "no_snapshot")


@pytest.mark.parametrize(
    "response",
    [
        httpx.Response(202, json={}),
        httpx.Response(202, text="<html>"),
        httpx.Response(202, content=b""),
    ],
    ids=["empty_json", "not_json", "empty_body"],
)
@pytest.mark.parametrize(
    ("journal", "status", "code"),
    [
        ("record", "recorded_pending", None),
        ("empty", "unknown", None),
        ("down", "unknown", None),
        ("no_snapshot", "unknown", "no_snapshot"),
    ],
)
async def test_a_202_that_names_no_operation_is_decided_by_the_journal_not_by_not_loaded(
    response: httpx.Response, journal: str, status: str, code: str | None
) -> None:
    script = _Script().push("POST", _DECISIONS, response)
    if journal == "no_snapshot":
        script.push("GET", _DECISIONS, _problem(500, "snapshot_failed"))
    else:
        after = {
            "record": _journal(_EVENT),
            "empty": _journal(),
            "down": _problem(500, "journal_down"),
        }[journal]
        script.push("GET", _DECISIONS, _journal(), after)
    fas, _ = _client(script)
    outcome = await fas.submit_decisions("u", "job-1", [_DECISION], key="k-1")
    assert outcome.status == status
    assert code is None or outcome.code == code
    assert len(_posts(script)) == 1


async def test_a_second_202_after_the_load_is_not_loaded_and_not_a_loop() -> None:
    script = (
        _Script()
        .push("POST", _DECISIONS, _LOAD_202)
        .push(
            "GET",
            "/v1/operations/op9",
            httpx.Response(200, json={"kind": "book.load", "status": "succeeded", "result": {}}),
        )
    )
    fas, _ = _client(script)
    outcome = await fas.submit_decisions("u", "job-1", [_DECISION], key="k-1")
    assert outcome.status == "not_loaded"
    assert len([call for call in script.calls if call.method == "POST"]) == 2


async def test_429_until_the_deadline_is_busy() -> None:
    script = _Script().push(
        "POST", _DECISIONS, _problem(429, "book_busy", retryable=True, retry_after=1)
    )
    fas, _ = _client(script, wait=0.6)
    outcome = await fas.submit_decisions("u", "job-1", [_DECISION], key="k-1")
    assert (outcome.status, outcome.code) == ("busy", "book_busy")
    # Отказ до записи: после снимка журнал не читаем.
    assert [call.method for call in script.calls][-1] == "POST"
    assert len(_gets(script)) == 1


_UNKNOWN = [
    _problem(504, "deadline_exceeded", retryable=True, retry_after=1),
    _problem(409, "request_in_progress", retryable=True, retry_after=1),
    httpx.ReadTimeout("slow"),
]
_UNKNOWN_IDS = ["504", "409", "timeout"]


@pytest.mark.parametrize("answer", _UNKNOWN, ids=_UNKNOWN_IDS)
async def test_an_unknown_outcome_with_the_decision_in_the_journal_is_accepted(
    answer: Any,
) -> None:
    script = (
        _Script()
        .push("POST", _DECISIONS, answer)
        .push("GET", _DECISIONS, _journal(), _journal(_EVENT))
    )
    fas, _ = _client(script, wait=0.6)
    outcome = await fas.submit_decisions("u", "job-1", [_DECISION], key="k-1")
    assert outcome.status == "accepted"
    journal = _gets(script)
    assert len(journal) == 2
    assert journal[1].url.params["page_size"] == "1000"


@pytest.mark.parametrize("answer", _UNKNOWN, ids=_UNKNOWN_IDS)
async def test_an_unknown_outcome_without_the_decision_in_the_journal_is_unknown(
    answer: Any,
) -> None:
    other = {**_EVENT, "target": "bk1"}
    script = (
        _Script()
        .push("POST", _DECISIONS, answer)
        .push("GET", _DECISIONS, _journal(), _journal(other))
    )
    fas, _ = _client(script, wait=0.6)
    outcome = await fas.submit_decisions("u", "job-1", [_DECISION], key="k-1")
    assert outcome.status == "unknown"


async def test_an_unreadable_journal_is_unknown() -> None:
    script = (
        _Script()
        .push("POST", _DECISIONS, _problem(504, "deadline_exceeded", retryable=True, retry_after=1))
        .push("GET", _DECISIONS, _journal(), _problem(503, "down"))
    )
    fas, _ = _client(script, wait=0.6)
    outcome = await fas.submit_decisions("u", "job-1", [_DECISION], key="k-1")
    assert (outcome.status, outcome.code) == ("unknown", "down")


async def test_the_journal_is_read_page_by_page(caplog: pytest.LogCaptureFixture) -> None:
    script = (
        _Script()
        .push("POST", _DECISIONS, httpx.ReadTimeout("slow"))
        .push(
            "GET",
            _DECISIONS,
            _journal(),
            _journal({"seq": 1, "type": "concept.set", "target": "x", "value": "y"}, token="2"),
            _journal(_EVENT),
        )
    )
    fas, _ = _client(script, wait=0.0)
    with caplog.at_level(logging.INFO, logger="finance_context_agent.clients.fas"):
        outcome = await fas.submit_decisions("u", "job-1", [_DECISION], key="k-1")
    assert outcome.status == "accepted"
    pages = [call.url.params.get("page_token") for call in _gets(script)]
    # Снимок и проверка читают журнал по страницам до конца.
    assert pages == [None, None, "2"]
    lines = [r.getMessage() for r in caplog.records]
    assert "fas decision journal checked job_id=job-1 found=true" in lines


async def test_the_journal_match_needs_the_question_id() -> None:
    script = (
        _Script()
        .push("POST", _DECISIONS, httpx.ReadTimeout("slow"))
        .push("GET", _DECISIONS, _journal(), _journal({**_EVENT, "question_id": "q-other"}))
    )
    fas, _ = _client(script, wait=0.0)
    outcome = await fas.submit_decisions("u", "job-1", [_DECISION], key="k-1")
    assert outcome.status == "unknown"


async def test_retries_of_a_decision_keep_one_key() -> None:
    script = _Script().push(
        "POST",
        _DECISIONS,
        _problem(504, "deadline_exceeded", retryable=True, retry_after=1),
        httpx.ReadTimeout("slow"),
        _problem(409, "request_in_progress", retryable=True, retry_after=1),
        _ok(_accepted()),
    )
    fas, sleeps = _client(script)
    outcome = await fas.submit_decisions("u", "job-1", [_DECISION], key="k-1")
    assert outcome.status == "accepted"
    assert [call.headers["idempotency-key"] for call in _posts(script)] == ["k-1"] * 4
    assert sleeps == [1.0, 1.0]


async def test_sending_stops_early_to_leave_time_for_the_journal() -> None:
    # Срок 1.2 с, запас на журнал четверть: пауза 1 с в срок отправки (0.9 с) не влезает.
    script = (
        _Script()
        .push(
            "POST",
            _DECISIONS,
            _problem(504, "deadline_exceeded", retryable=True, retry_after=1),
            _ok(_accepted()),
        )
        .push("GET", _DECISIONS, _journal(), _journal(_EVENT))
    )
    fas, sleeps = _client(script, wait=1.2)
    outcome = await fas.submit_decisions("u", "job-1", [_DECISION], key="k-1")
    assert (outcome.status, outcome.code) == ("accepted", "deadline_exceeded")
    assert sleeps == []
    assert [call.method for call in script.calls] == ["GET", "POST", "GET"]


async def test_a_binding_conflict_is_raised() -> None:
    script = _Script().push("POST", _DECISIONS, _problem(409, "binding_conflict"))
    fas, _ = _client(script)
    with pytest.raises(FasError) as info:
        await fas.submit_decisions("u", "job-1", [_DECISION], key="k-1")
    assert (info.value.status, info.value.code) == (409, "binding_conflict")


async def test_the_call_log_has_the_first_8_chars_of_the_key(
    caplog: pytest.LogCaptureFixture,
) -> None:
    script = _Script().push("POST", _DECISIONS, _ok(_accepted()))
    fas, _ = _client(script)
    with caplog.at_level(logging.INFO, logger="finance_context_agent.clients.fas"):
        await fas.submit_decisions("u", "job-1", [_DECISION], key="0123456789abcdef")
    lines = [r.getMessage() for r in caplog.records]
    assert any(line.startswith("fas call") and line.endswith("idem=01234567") for line in lines)
    assert not any("0123456789abcdef" in line for line in lines)
    assert any(line == "fas decision outcome job_id=job-1 status=accepted code=-" for line in lines)


async def test_the_after_load_key_differs_in_the_log(caplog: pytest.LogCaptureFixture) -> None:
    script = (
        _Script()
        .push("POST", _DECISIONS, _LOAD_202, _ok(_accepted()))
        .push(
            "GET",
            "/v1/operations/op9",
            httpx.Response(200, json={"kind": "book.load", "status": "succeeded"}),
        )
    )
    fas, _ = _client(script)
    with caplog.at_level(logging.INFO, logger="finance_context_agent.clients.fas"):
        await fas.submit_decisions("u", "job-1", [_DECISION], key="0123456789abcdef")
    posts = [
        r.getMessage() for r in caplog.records if r.getMessage().startswith("fas call method=POST")
    ]
    first_key = "0123456789abcdef"
    assert posts[0].endswith("idem=01234567")
    assert posts[1].endswith(f"idem={_after_load_key(first_key)[:8]}")
    assert posts[0].split("idem=")[1] != posts[1].split("idem=")[1]


# Транспорт: запрос не ушёл (ConnectError) или мог дойти (остальное).


@pytest.mark.parametrize(
    "error",
    [httpx.ConnectError("refused"), httpx.ConnectTimeout("slow connect")],
    ids=["connect_error", "connect_timeout"],
)
async def test_a_connect_failure_means_the_decision_was_not_sent(error: Exception) -> None:
    script = _Script().push("POST", _DECISIONS, error)
    fas, _ = _client(script)
    outcome = await fas.submit_decisions("u", "job-1", [_DECISION], key="k-1")
    assert (outcome.status, outcome.code) == ("not_written", "connect_failed")
    # Запрос не дошёл: журнал не читаем, повтора нет.
    assert [call.method for call in script.calls] == ["GET", "POST"]


@pytest.mark.parametrize(
    "error",
    [httpx.ReadError("reset"), httpx.RemoteProtocolError("cut"), httpx.WriteError("pipe")],
    ids=["read", "protocol", "write"],
)
async def test_another_transport_error_goes_to_the_journal(error: Exception) -> None:
    script = (
        _Script()
        .push("POST", _DECISIONS, error)
        .push("GET", _DECISIONS, _journal(), _journal(_EVENT))
    )
    fas, _ = _client(script)
    outcome = await fas.submit_decisions("u", "job-1", [_DECISION], key="k-1")
    assert outcome.status == "accepted"
    assert [call.method for call in script.calls] == ["GET", "POST", "GET"]


async def test_a_get_connect_error_is_still_unavailable() -> None:
    script = _Script().push("GET", _QUESTIONS, httpx.ReadError("reset"))
    fas, _ = _client(script)
    with pytest.raises(FasError) as info:
        await fas.questions("u", "job-1")
    assert (info.value.status, info.value.code) == (503, "unavailable")


# 503: retryable повторяем, как 504 (§7).


async def test_a_retryable_503_is_repeated_with_the_same_key() -> None:
    script = _Script().push(
        "POST",
        _DECISIONS,
        _problem(503, "overloaded", retryable=True, retry_after=1),
        _ok(_accepted()),
    )
    fas, sleeps = _client(script)
    outcome = await fas.submit_decisions("u", "job-1", [_DECISION], key="k-1")
    assert outcome.status == "accepted"
    assert sleeps == [1.0]
    posts = _posts(script)
    assert posts[0].headers["idempotency-key"] == posts[1].headers["idempotency-key"]


async def test_a_retryable_503_until_the_deadline_goes_to_the_journal() -> None:
    script = (
        _Script()
        .push("POST", _DECISIONS, _problem(503, "overloaded", retryable=True, retry_after=1))
        .push("GET", _DECISIONS, _journal(), _journal())
    )
    fas, _ = _client(script, wait=0.6)
    outcome = await fas.submit_decisions("u", "job-1", [_DECISION], key="k-1")
    assert (outcome.status, outcome.code) == ("unknown", "overloaded")


async def test_a_retryable_503_on_a_get_is_repeated_and_then_an_error() -> None:
    script = _Script().push(
        "GET",
        _QUESTIONS,
        _problem(503, "dependency_unavailable", retryable=True, retry_after=1),
        httpx.Response(200, json={"questions": []}),
    )
    fas, sleeps = _client(script)
    assert await fas.questions("u", "job-1") == []
    assert sleeps == [1.0]
    script = _Script().push(
        "GET", _QUESTIONS, _problem(503, "interrupted", retryable=True, retry_after=1)
    )
    fas, _ = _client(script, wait=0.6)
    with pytest.raises(FasError) as info:
        await fas.questions("u", "job-1")
    assert (info.value.status, info.value.code) == (503, "interrupted")
    assert info.value.unavailable
    assert not isinstance(info.value, FasPending)


async def test_a_500_on_a_decision_goes_to_the_journal() -> None:
    script = (
        _Script()
        .push("POST", _DECISIONS, _problem(500, "boom"))
        .push("GET", _DECISIONS, _journal(), _journal(_EVENT))
    )
    fas, _ = _client(script)
    outcome = await fas.submit_decisions("u", "job-1", [_DECISION], key="k-1")
    assert (outcome.status, outcome.code) == ("accepted", "boom")


@pytest.mark.parametrize("status", [400, 404, 422])
async def test_a_proven_refusal_is_raised_not_checked(status: int) -> None:
    script = _Script().push("POST", _DECISIONS, _problem(status, "refused"))
    fas, _ = _client(script)
    with pytest.raises(FasError) as info:
        await fas.submit_decisions("u", "job-1", [_DECISION], key="k-1")
    assert info.value.status == status
    assert [call.method for call in script.calls] == ["GET", "POST"]


# Журнал: 404 записи не отрицает, как и любой другой сбой чтения.


async def test_a_journal_404_is_unknown() -> None:
    script = (
        _Script()
        .push("POST", _DECISIONS, _problem(504, "deadline_exceeded", retryable=True, retry_after=1))
        .push("GET", _DECISIONS, _journal(), _problem(404, "not_found"))
    )
    fas, _ = _client(script, wait=0.6)
    outcome = await fas.submit_decisions("u", "job-1", [_DECISION], key="k-1")
    assert (outcome.status, outcome.code) == ("unknown", "not_found")


async def test_a_journal_that_is_not_a_list_is_unknown() -> None:
    script = (
        _Script()
        .push("POST", _DECISIONS, httpx.ReadTimeout("slow"))
        .push("GET", _DECISIONS, _journal(), httpx.Response(200, json={"items": "x"}))
    )
    fas, _ = _client(script, wait=0.0)
    outcome = await fas.submit_decisions("u", "job-1", [_DECISION], key="k-1")
    assert (outcome.status, outcome.code) == ("unknown", "bad_journal")


# Журнал: снимок до отправки; «записано» — запись новее снимка.


async def _after_snapshot(
    decision: dict[str, Any], snapshot: list[dict[str, Any]], after: list[dict[str, Any]]
) -> DecisionOutcome:
    script = (
        _Script()
        .push("POST", _DECISIONS, httpx.ReadTimeout("slow"))
        .push("GET", _DECISIONS, _journal(*snapshot), _journal(*snapshot, *after))
    )
    fas, _ = _client(script, wait=0.0)
    return await fas.submit_decisions("u", "job-1", [decision], key="k-1")


async def test_an_old_identical_record_alone_is_unknown_not_not_written() -> None:
    # Повтор того же решения сервис считает дублем и новой записи не пишет:
    # старая такая же запись не доказывает «не записано».
    old = {**_EVENT, "seq": 3}
    outcome = await _after_snapshot(_DECISION, [old], [])
    assert (outcome.status, outcome.code) == ("unknown", "older_record")
    assert outcome.states == ("older_unconfirmed",)


async def test_no_matching_record_at_all_is_unknown() -> None:
    other = {**_EVENT, "seq": 3, "target": "bk-other"}
    outcome = await _after_snapshot(_DECISION, [other], [])
    assert outcome.status == "unknown"


async def test_a_repeating_page_token_in_the_check_is_a_bad_journal(
    caplog: pytest.LogCaptureFixture,
) -> None:
    script = (
        _Script()
        .push("POST", _DECISIONS, httpx.ReadTimeout("slow"))
        .push(
            "GET",
            _DECISIONS,
            _journal(),
            _journal(token="2"),
            _journal(token="2"),
            _journal(_EVENT),
        )
    )
    fas, _ = _client(script, wait=0.0)
    with caplog.at_level(logging.WARNING, logger="finance_context_agent.clients.fas"):
        outcome = await fas.submit_decisions("u", "job-1", [_DECISION], key="k-1")
    assert (outcome.status, outcome.code) == ("unknown", "bad_journal")
    assert "fas journal page loop job_id=job-1" in [r.getMessage() for r in caplog.records]


async def test_a_repeating_page_token_in_the_snapshot_means_no_snapshot() -> None:
    script = (
        _Script()
        .push("POST", _DECISIONS, httpx.ReadTimeout("slow"))
        .push(
            "GET",
            _DECISIONS,
            _journal(token="2"),
            _journal(token="2"),
            _journal(),
        )
    )
    fas, _ = _client(script, wait=0.0)
    outcome = await fas.submit_decisions("u", "job-1", [_DECISION], key="k-1")
    assert (outcome.status, outcome.code) == ("unknown", "no_snapshot")


async def test_a_new_identical_record_is_the_decision() -> None:
    old = {**_EVENT, "seq": 3}
    new = {**_EVENT, "seq": 4}
    outcome = await _after_snapshot(_DECISION, [old], [new])
    assert outcome.status == "accepted"


async def test_a_new_record_of_another_decision_is_not_the_decision() -> None:
    other = {**_EVENT, "seq": 4, "target": "bk1"}
    unrelated = {**_EVENT, "seq": 3, "target": "bk-x"}
    outcome = await _after_snapshot(_DECISION, [unrelated], [other])
    assert outcome.status == "unknown"


async def test_an_empty_journal_snapshot_is_zero() -> None:
    outcome = await _after_snapshot(_DECISION, [], [{**_EVENT, "seq": 1}])
    assert outcome.status == "accepted"


async def test_the_question_id_must_match_in_a_new_record() -> None:
    outcome = await _after_snapshot(_DECISION, [], [{**_EVENT, "seq": 1, "question_id": "q-x"}])
    assert outcome.status == "unknown"


async def test_a_snapshot_that_could_not_be_read_makes_the_unknown_outcome_unknown(
    caplog: pytest.LogCaptureFixture,
) -> None:
    script = (
        _Script()
        .push("POST", _DECISIONS, httpx.ReadTimeout("slow"))
        .push("GET", _DECISIONS, _problem(503, "down"))
    )
    fas, _ = _client(script, wait=0.0)
    with caplog.at_level(logging.WARNING, logger="finance_context_agent.clients.fas"):
        outcome = await fas.submit_decisions("u", "job-1", [_DECISION], key="k-1")
    assert (outcome.status, outcome.code) == ("unknown", "no_snapshot")
    lines = [r.getMessage() for r in caplog.records]
    prefix = "fas decision journal snapshot failed job_id=job-1"
    assert any(line.startswith(prefix) for line in lines)
    # Повторно журнал не читали: без снимка записи не отличить от старых.
    assert len(_gets(script)) == 1


async def test_the_snapshot_reads_every_page() -> None:
    script = (
        _Script()
        .push("POST", _DECISIONS, httpx.ReadTimeout("slow"))
        .push(
            "GET",
            _DECISIONS,
            _journal({**_EVENT, "seq": 1}, token="2"),
            _journal({**_EVENT, "seq": 2}),
            _journal({**_EVENT, "seq": 1}, token="2"),
            _journal({**_EVENT, "seq": 2}),
        )
    )
    fas, _ = _client(script, wait=0.0)
    outcome = await fas.submit_decisions("u", "job-1", [_DECISION], key="k-1")
    # Обе записи старше отправки: снимок = 2 (с последней страницы), новых нет, а старые
    # такие же есть: «не записано» не доказано.
    assert (outcome.status, outcome.code) == ("unknown", "older_record")
    assert [call.url.params.get("page_token") for call in _gets(script)] == [None, "2", None, "2"]


async def test_the_snapshot_is_taken_before_the_first_post() -> None:
    script = (
        _Script().push("POST", _DECISIONS, _ok(_accepted())).push("GET", _DECISIONS, _journal())
    )
    fas, _ = _client(script)
    await fas.submit_decisions("u", "job-1", [_DECISION], key="k-1")
    assert [call.method for call in script.calls] == ["GET", "POST"]


# maybe_sent: запрос мог дойти хотя бы раз — отказы «не ушло» и «занят» больше не доказаны.


async def test_a_timeout_then_a_connect_error_goes_to_the_journal() -> None:
    script = (
        _Script()
        .push("POST", _DECISIONS, httpx.ReadTimeout("slow"), httpx.ConnectError("refused"))
        .push("GET", _DECISIONS, _journal(), _journal(_EVENT))
    )
    fas, _ = _client(script)
    outcome = await fas.submit_decisions("u", "job-1", [_DECISION], key="k-1")
    assert (outcome.status, outcome.code) == ("accepted", "connect_failed")


async def test_a_503_then_429_until_the_deadline_goes_to_the_journal() -> None:
    script = (
        _Script()
        .push(
            "POST",
            _DECISIONS,
            _problem(503, "overloaded", retryable=True, retry_after=0),
            _problem(429, "book_busy", retryable=True, retry_after=5),
        )
        .push("GET", _DECISIONS, _journal(), _journal(_EVENT))
    )
    fas, sleeps = _client(script, wait=2.0)
    outcome = await fas.submit_decisions("u", "job-1", [_DECISION], key="k-1")
    assert (outcome.status, outcome.code) == ("accepted", "book_busy")
    assert sleeps == [0.5]


async def test_a_409_in_progress_then_429_goes_to_the_journal() -> None:
    script = (
        _Script()
        .push(
            "POST",
            _DECISIONS,
            _problem(409, "request_in_progress", retryable=True, retry_after=0),
            _problem(429, "book_busy", retryable=True, retry_after=5),
        )
        .push("GET", _DECISIONS, _journal(), _journal())
    )
    fas, _ = _client(script, wait=2.0)
    outcome = await fas.submit_decisions("u", "job-1", [_DECISION], key="k-1")
    assert outcome.status == "unknown"


async def test_a_connect_error_on_the_first_attempt_is_still_not_written() -> None:
    script = (
        _Script()
        .push("POST", _DECISIONS, httpx.ConnectError("refused"))
        .push("GET", _DECISIONS, _journal())
    )
    fas, _ = _client(script)
    outcome = await fas.submit_decisions("u", "job-1", [_DECISION], key="k-1")
    assert (outcome.status, outcome.code) == ("not_written", "connect_failed")
    assert len(_gets(script)) == 1


async def test_429_alone_is_still_busy() -> None:
    script = (
        _Script()
        .push("POST", _DECISIONS, _problem(429, "book_busy", retryable=True, retry_after=5))
        .push("GET", _DECISIONS, _journal())
    )
    fas, _ = _client(script, wait=2.0)
    outcome = await fas.submit_decisions("u", "job-1", [_DECISION], key="k-1")
    assert (outcome.status, outcome.code) == ("busy", "book_busy")


def _indicator(metric_id: str, definition: str, status: str = "active") -> dict[str, Any]:
    return {"id": metric_id, "definition": definition, "status": status, "inputs": []}


_CATALOG = {
    "version": "1",
    "stamp": "s",
    "indicators": {
        "dscr": _indicator("dscr", "Покрытие долга"),
        "icr": _indicator("icr", "Покрытие процентов"),
        "old": _indicator("old", "Устаревший", status="deprecated"),
        "blank": _indicator("blank", "  "),
    },
    "row_fallbacks": [],
}


async def test_the_metric_catalog_is_one_request_and_is_cached(
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.INFO, logger="finance_context_agent.clients.fas")
    script = _Script().push("GET", "/v1/metrics", httpx.Response(200, json=_CATALOG))
    fas, _ = _client(script)
    expected = {"dscr": "Покрытие долга", "icr": "Покрытие процентов"}
    assert await fas.metric_catalog("u") == expected
    assert await fas.metric_catalog("u") == expected
    assert [c.url.path for c in script.calls] == ["/v1/metrics"]
    lines = [r.getMessage() for r in caplog.records]
    prefix = (
        "fas metric catalog metrics=2 source=catalog complete=true "
        "dropped_inactive=1 dropped_no_definition=1 ms="
    )
    assert any(line.startswith(prefix) for line in lines)


def _slow_cards(delay: float, seen: list[str]):
    async def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        seen.append(path)
        if path == "/v1/metrics":
            return httpx.Response(503, json={"code": "dependency_unavailable"})
        if path == "/v1/capabilities":
            return httpx.Response(200, json={"metrics": ["dscr", "icr", "adscr"]})
        await asyncio.sleep(delay)
        metric_id = path.rsplit("/", 1)[-1]
        return httpx.Response(200, json=_indicator(metric_id, f"Определение {metric_id}"))

    return handler


async def test_a_failed_catalog_falls_back_to_cards_in_parallel(
    caplog: pytest.LogCaptureFixture,
) -> None:
    seen: list[str] = []
    http = httpx.AsyncClient(transport=httpx.MockTransport(_slow_cards(0.2, seen)))
    fas = FasClient("http://fas", client=http, wait=0.6)
    started = time.monotonic()
    with caplog.at_level(logging.INFO, logger="finance_context_agent.clients.fas"):
        catalog = await fas.metric_catalog("u")
    elapsed = time.monotonic() - started
    assert set(catalog) == {"dscr", "icr", "adscr"}
    # Три карточки по 0.2 с идут вместе: последовательно вышло бы 0.6 с.
    assert elapsed < 0.5
    lines = [r.getMessage() for r in caplog.records]
    assert "fas metric catalog fallback code=dependency_unavailable" in lines
    prefix = (
        "fas metric catalog metrics=3 source=cards complete=true "
        "dropped_inactive=0 dropped_no_definition=0 ms="
    )
    assert any(line.startswith(prefix) for line in lines)
    before = len(seen)
    assert await fas.metric_catalog("u") == catalog
    assert len(seen) == before


async def test_cards_that_miss_the_shared_deadline_are_skipped(
    caplog: pytest.LogCaptureFixture,
) -> None:
    async def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path == "/v1/metrics":
            return httpx.Response(503, json={"code": "dependency_unavailable"})
        if path == "/v1/capabilities":
            return httpx.Response(200, json={"metrics": ["dscr", "icr"]})
        if path.endswith("/icr"):
            await asyncio.sleep(5)
        return httpx.Response(200, json=_indicator("dscr", "Покрытие долга"))

    http = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    fas = FasClient("http://fas", client=http, wait=0.3)
    started = time.monotonic()
    with caplog.at_level(logging.INFO, logger="finance_context_agent.clients.fas"):
        catalog = await fas.metric_catalog("u")
    assert time.monotonic() - started < 1.0
    assert catalog == {"dscr": "Покрытие долга"}
    lines = [r.getMessage() for r in caplog.records]
    assert "fas metric card skipped metric=icr status=504 code=timeout" in lines
    assert "fas metric catalog partial missing=1 total=2" in lines
    assert any("complete=false" in line for line in lines)
    # Каталог неполный: его не запоминаем, недошедшая карточка получит новую попытку.
    assert fas._catalog is None


async def test_a_card_with_429_is_skipped_and_the_rest_stay(
    caplog: pytest.LogCaptureFixture,
) -> None:
    script = (
        _Script()
        .push("GET", "/v1/metrics", _problem(503, "dependency_unavailable"))
        .push("GET", "/v1/capabilities", httpx.Response(200, json={"metrics": ["dscr", "icr"]}))
        .push("GET", "/v1/metrics/dscr", httpx.Response(200, json=_indicator("dscr", "Долг")))
        .push("GET", "/v1/metrics/icr", _problem(429, "rate_limited", retry_after=100))
    )
    fas, _ = _client(script, wait=1.0)
    with caplog.at_level(logging.WARNING, logger="finance_context_agent.clients.fas"):
        catalog = await fas.metric_catalog("u")
    assert catalog == {"dscr": "Долг"}
    assert "fas metric card skipped metric=icr status=429 code=rate_limited" in [
        r.getMessage() for r in caplog.records
    ]


async def test_an_empty_catalog_is_warned_about_and_not_cached(
    caplog: pytest.LogCaptureFixture,
) -> None:
    empty = {
        "indicators": {
            "old": _indicator("old", "Устаревший", status="deprecated"),
            "blank": _indicator("blank", ""),
        }
    }
    script = _Script().push("GET", "/v1/metrics", httpx.Response(200, json=empty))
    fas, _ = _client(script)
    with caplog.at_level(logging.WARNING, logger="finance_context_agent.clients.fas"):
        assert await fas.metric_catalog("u") == {}
        assert await fas.metric_catalog("u") == {}
    assert [c.url.path for c in script.calls] == ["/v1/metrics", "/v1/metrics"]
    expected = (
        "fas metric catalog empty source=catalog dropped_inactive=1 dropped_no_definition=1"
    )
    assert [r.getMessage() for r in caplog.records].count(expected) == 2


async def test_the_deadline_is_shared_by_the_catalog_request_and_the_cards() -> None:
    async def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path == "/v1/metrics":
            await asyncio.sleep(0.3)
            return httpx.Response(503, json={"code": "dependency_unavailable"})
        if path == "/v1/capabilities":
            return httpx.Response(200, json={"metrics": ["dscr"]})
        await asyncio.sleep(5)
        return httpx.Response(200, json=_indicator("dscr", "Долг"))

    http = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    fas = FasClient("http://fas", client=http, wait=0.5)
    started = time.monotonic()
    # Карточки не уложились в срок: пустой каталог из-за недошедших запросов — сбой, не «пусто».
    with pytest.raises(FasError, match="catalog_unavailable"):
        await fas.metric_catalog("u")
    # 0,3 с на каталог + остаток 0,2 с на карточки; раздельные сроки дали бы 0,8 с.
    assert time.monotonic() - started < 0.7


async def test_a_slow_capabilities_call_is_bounded_by_the_same_deadline() -> None:
    async def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/metrics":
            return httpx.Response(503, json={"code": "dependency_unavailable"})
        await asyncio.sleep(5)
        return httpx.Response(200, json={"metrics": ["dscr"]})

    http = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    fas = FasClient("http://fas", client=http, wait=0.3)
    started = time.monotonic()
    with pytest.raises(FasPending):
        await fas.metric_catalog("u")
    assert time.monotonic() - started < 1.0


async def test_cards_in_flight_are_limited_to_eight() -> None:
    state = {"now": 0, "max": 0}

    async def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path == "/v1/metrics":
            return httpx.Response(503, json={"code": "dependency_unavailable"})
        if path == "/v1/capabilities":
            return httpx.Response(200, json={"metrics": [f"m{i}" for i in range(20)]})
        state["now"] += 1
        state["max"] = max(state["max"], state["now"])
        await asyncio.sleep(0.03)
        state["now"] -= 1
        metric_id = path.rsplit("/", 1)[-1]
        return httpx.Response(200, json=_indicator(metric_id, f"Определение {metric_id}"))

    http = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    fas = FasClient("http://fas", client=http, wait=5.0)
    catalog = await fas.metric_catalog("u")
    assert len(catalog) == 20
    assert state["max"] == 8


async def test_a_catalog_that_always_answers_503_is_asked_once_and_the_cards_follow() -> None:
    # Сервис без исправления отвечает на GET /v1/metrics 503 retryable на каждый запрос.
    asked: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        asked.append(path)
        if path == "/v1/metrics":
            return _problem(503, "dependency_unavailable", retryable=True, retry_after=1)
        if path == "/v1/capabilities":
            return httpx.Response(200, json={"metrics": ["dscr", "icr"]})
        return httpx.Response(200, json=_indicator(path.rsplit("/", 1)[-1], "Определение"))

    http = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    fas = FasClient("http://fas", client=http, wait=3.0)
    started = time.monotonic()
    catalog = await fas.metric_catalog("u")
    assert asked.count("/v1/metrics") == 1
    assert set(catalog) == {"dscr", "icr"}
    assert time.monotonic() - started < 1.0


async def test_a_catalog_empty_because_every_request_failed_is_an_error(
    caplog: pytest.LogCaptureFixture,
) -> None:
    # Каталог и все карточки отвечают 503: это сбой сервиса, а не «показателей нет».
    script = (
        _Script()
        .push("GET", "/v1/metrics", _problem(503, "dependency_unavailable", retryable=True))
        .push("GET", "/v1/capabilities", httpx.Response(200, json={"metrics": ["dscr", "icr"]}))
        .push("GET", "/v1/metrics/dscr", _problem(503, "dependency_unavailable", retryable=True))
        .push("GET", "/v1/metrics/icr", _problem(503, "dependency_unavailable", retryable=True))
    )
    fas, _ = _client(script, wait=1.0)
    with caplog.at_level(logging.WARNING, logger="finance_context_agent.clients.fas"):
        with pytest.raises(FasError) as raised:
            await fas.metric_catalog("u")
    assert (raised.value.status, raised.value.code) == (503, "catalog_unavailable")
    assert "fas metric catalog failed missing=2 total=2" in [
        r.getMessage() for r in caplog.records
    ]


# --- Трасса, замечания, названия правил (ход «почему» по показателю) -------------------------

_FIXTURES = Path(__file__).parent / "fixtures"
_TRACE = "/v1/books/job-1/metrics/net_debt_ebitda/trace"
_FINDINGS = "/v1/books/job-1/findings"
_CAPABILITIES = "/v1/capabilities"


def _fixture(name: str) -> Any:
    return json.loads((_FIXTURES / name).read_text(encoding="utf-8"))


async def test_a_trace_is_read_with_the_variant_in_the_query() -> None:
    body = _fixture("fas_trace_net_debt_ebitda.json")
    script = _Script().push("GET", _TRACE, httpx.Response(200, json=body))
    fas, _ = _client(script)
    got = await fas.metric_trace("u", "job-1", "net_debt_ebitda", variant="v1")
    assert [step["concept"] for step in got["steps"]] == ["net_debt", "ebitda"]
    assert script.calls[0].url.params["variant"] == "v1"


async def test_a_trace_without_a_variant_has_no_variant_in_the_query() -> None:
    body = _fixture("fas_trace_net_debt_ebitda.json")
    script = _Script().push("GET", _TRACE, httpx.Response(200, json=body))
    fas, _ = _client(script)
    await fas.metric_trace("u", "job-1", "net_debt_ebitda")
    assert "variant" not in script.calls[0].url.params


@pytest.mark.parametrize("body", [[], {"steps": "x"}, {"metric_id": "m"}])
async def test_a_trace_of_the_wrong_shape_is_bad_trace(body: Any) -> None:
    script = _Script().push("GET", _TRACE, httpx.Response(200, json=body))
    fas, _ = _client(script)
    with pytest.raises(FasError) as info:
        await fas.metric_trace("u", "job-1", "net_debt_ebitda")
    assert (info.value.status, info.value.code) == (502, "bad_trace")


async def test_findings_are_read_with_the_page_size() -> None:
    body = _fixture("fas_findings_escrow.json")
    script = _Script().push("GET", _FINDINGS, httpx.Response(200, json=body))
    fas, _ = _client(script)
    got = await fas.findings("u", "job-1")
    assert len(got["items"]) == 6
    assert script.calls[0].url.params["page_size"] == "1000"


@pytest.mark.parametrize("path", [_TRACE, _FINDINGS])
async def test_a_202_on_a_trace_or_findings_is_pending_not_a_bad_body(path: str) -> None:
    # Книгу ещё грузят: тело 202 — операция, а не трасса и не замечания.
    script = _Script().push("GET", path, httpx.Response(202, json={"id": "op-1"}))
    fas, _ = _client(script)
    with pytest.raises(FasPending) as info:
        if path == _TRACE:
            await fas.metric_trace("u", "job-1", "net_debt_ebitda")
        else:
            await fas.findings("u", "job-1")
    assert info.value.status == 202


async def test_capabilities_with_no_titles_are_empty_and_not_cached(
    caplog: pytest.LogCaptureFixture,
) -> None:
    script = _Script().push(
        "GET", _CAPABILITIES, httpx.Response(200, json={"rules": [{"code": "x"}, "junk"]})
    )
    fas, _ = _client(script)
    with caplog.at_level(logging.WARNING, logger="finance_context_agent.clients.fas"):
        assert await fas.rule_titles("u") == {}
        assert await fas.rule_titles("u") == {}
    assert len(script.calls) == 2
    assert "fas rule_titles empty rules=2" in [r.getMessage() for r in caplog.records]


async def test_findings_before_an_audit_are_a_404_no_audit() -> None:
    script = _Script().push("GET", _FINDINGS, _problem(404, "no_audit"))
    fas, _ = _client(script)
    with pytest.raises(FasError) as info:
        await fas.findings("u", "job-1")
    assert (info.value.status, info.value.code) == (404, "no_audit")


@pytest.mark.parametrize("body", [[], {"items": "x"}, {"next_page_token": None}])
async def test_findings_of_the_wrong_shape_are_bad_findings(body: Any) -> None:
    script = _Script().push("GET", _FINDINGS, httpx.Response(200, json=body))
    fas, _ = _client(script)
    with pytest.raises(FasError) as info:
        await fas.findings("u", "job-1")
    assert (info.value.status, info.value.code) == (502, "bad_findings")


async def test_rule_titles_are_taken_from_capabilities_and_cached() -> None:
    rules = _fixture("fas_capabilities_rules.json")
    script = _Script().push(
        "GET", _CAPABILITIES, httpx.Response(200, json={"metrics": ["dscr"], "rules": rules})
    )
    fas, _ = _client(script)
    first = await fas.rule_titles("u")
    assert first["literal_in_formula"] == "Числовой литерал в формуле"
    assert set(first) == {"literal_in_formula", "missing_unit", "missing_cached_value"}
    again = await fas.rule_titles("u")
    assert again == first
    assert len(script.calls) == 1


@pytest.mark.parametrize("body", [{"metrics": []}, {"rules": "x"}])
async def test_capabilities_without_rules_are_bad_capabilities(body: Any) -> None:
    script = _Script().push("GET", _CAPABILITIES, httpx.Response(200, json=body))
    fas, _ = _client(script)
    with pytest.raises(FasError) as info:
        await fas.rule_titles("u")
    assert (info.value.status, info.value.code) == (502, "bad_capabilities")


async def test_metric_registry_shares_one_deadline_with_capabilities(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    called = []

    async def handler(request: httpx.Request) -> httpx.Response:
        called.append(request.url.path)
        if request.url.path == "/v1/capabilities":
            return httpx.Response(200, json={"metrics": ["dscr"]})
        raise AssertionError("unexpected request")

    async def blocked_catalog(user: str) -> dict[str, str]:
        called.append("/v1/metrics")
        await asyncio.Event().wait()
        raise AssertionError("unreachable")

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        fas = FasClient("http://fas", client=client, wait=0.1)
        monkeypatch.setattr(fas, "metric_catalog", blocked_catalog)
        with pytest.raises(FasPending, match="504 timeout"):
            await asyncio.wait_for(fas.metric_registry("u"), 0.5)
    assert called == ["/v1/capabilities", "/v1/metrics"]


async def test_a_record_seen_on_the_event_stream_survives_a_failed_poll() -> None:
    """С ``op_wait`` (как в проде) ожидание идёт по SSE: запись из progress-события не теряется."""
    operation = "/v1/operations/op-decision"
    progress = (
        "id: 1\n"
        'data: {"seq":1,"type":"progress","payload":'
        '{"stage":"decisions.apply","recorded_state_seq":3}}\n\n'
    )
    script = (
        _Script()
        .push("GET", _DECISIONS, _problem(500, "snapshot_failed"))
        .push(
            "POST",
            _DECISIONS,
            httpx.Response(202, json={"id": "op-decision", "kind": "book.decisions"}),
        )
        .push(
            "GET",
            operation + "/events",
            httpx.Response(
                200, content=progress.encode(), headers={"content-type": "text/event-stream"}
            ),
        )
        .push("GET", operation, _problem(500, "poll_failed"))
    )
    http = httpx.AsyncClient(transport=httpx.MockTransport(script.handler))
    fas = FasClient("http://fas", client=http, wait=25.0, op_wait=30.0)
    outcome = await fas.submit_decisions("u", "job-1", [_DECISION], key="k-1")
    assert outcome.status == "recorded_pending"
    assert len(_posts(script)) == 1


_RUNNING_LOAD = httpx.Response(200, json={"id": "op-l", "status": "running"})


def _held_client(script: _Script) -> FasClient:
    http = httpx.AsyncClient(transport=httpx.MockTransport(script.handler))
    return FasClient("http://fas", client=http, wait=25.0, op_wait=0.05)


async def test_a_held_named_load_returns_the_operation_without_a_second_post() -> None:
    """Загрузка не уложилась в ``OP_WAIT``: ход возобновит ту же операцию, второго POST нет."""
    script = (
        _Script()
        .push("GET", _DECISIONS, _journal())
        .push("POST", _DECISIONS, httpx.Response(202, json={"id": "op-l", "kind": "book.load"}))
        .push("GET", "/v1/operations/op-l", _RUNNING_LOAD)
    )
    outcome = await _held_client(script).submit_decisions("u", "job-1", [_DECISION], key="k-1")
    assert (outcome.status, outcome.operation_id) == ("not_loaded", "op-l")
    assert outcome.started_at > 0
    assert len(_posts(script)) == 1


async def test_a_held_unnamed_operation_with_an_empty_journal_is_unknown_not_a_load() -> None:
    """Операция ещё идёт и не названа: пустой журнал «не записано» не доказывает."""
    script = (
        _Script()
        .push("GET", _DECISIONS, _journal(), _journal())
        .push("POST", _DECISIONS, httpx.Response(202, json={"id": "op-l"}))
        .push("GET", "/v1/operations/op-l", _RUNNING_LOAD)
    )
    outcome = await _held_client(script).submit_decisions("u", "job-1", [_DECISION], key="k-1")
    assert outcome.status == "unknown"
    assert len(_posts(script)) == 1


async def test_a_held_unnamed_operation_with_a_record_in_the_journal_is_recorded() -> None:
    script = (
        _Script()
        .push("GET", _DECISIONS, _journal(), _journal(_EVENT))
        .push("POST", _DECISIONS, httpx.Response(202, json={"id": "op-l"}))
        .push("GET", "/v1/operations/op-l", _RUNNING_LOAD)
    )
    outcome = await _held_client(script).submit_decisions("u", "job-1", [_DECISION], key="k-1")
    assert (outcome.status, outcome.operation_id) == ("recorded_pending", "")
    assert len(_posts(script)) == 1


# --- #39: подтверждение записи решения доказывается только явным признаком ---

_OP_DECISION = "/v1/operations/op-d"


_DECISION_202 = httpx.Response(202, json={"id": "op-d", "kind": "book.decisions"})


def _decision_poll(body: dict[str, Any]) -> httpx.Response:
    return httpx.Response(200, json={"id": "op-d", **body})


def _recorded(seq: Any = 1) -> dict[str, Any]:
    return {"stage": "decisions.apply", "recorded_state_seq": seq}


@pytest.mark.parametrize(
    ("polls", "status", "code"),
    [
        (
            [
                {
                    "kind": "book.decisions",
                    "status": "succeeded",
                    "result": {"results": [_accepted()]},
                }
            ],
            "accepted",
            None,
        ),
        (
            [
                {"kind": "book.decisions", "status": "running", "payload": _recorded()},
                {"kind": "book.decisions", "status": "failed", "error": _FAILED_ERR},
            ],
            "apply_failed",
            "decision_apply_failed",
        ),
        (
            [
                {"kind": "book.decisions", "status": "succeeded", "result": {
                    "results": [{"index": 0, "status": "rejected", "errors": [{"code": "x"}]}]
                }},
            ],
            "rejected",
            "x",
        ),
        # В опросе нет kind, но есть явный признак записи: это операция решения.
        (
            [
                {"status": "running", "payload": _recorded()},
                {"status": "failed", "error": _FAILED_ERR},
            ],
            "apply_failed",
            "decision_apply_failed",
        ),
    ],
    ids=["accepted", "recorded_then_failed", "rejected_without_record", "record_without_kind"],
)
async def test_a_202_without_kind_that_polls_as_a_decision_is_not_posted_again(
    polls: list[dict[str, Any]], status: str, code: str | None
) -> None:
    body: dict[str, Any] = {"id": "op-d", "status": "running"}
    script = (
        _Script()
        .push("GET", _DECISIONS, _journal())
        .push("POST", _DECISIONS, httpx.Response(202, json=body))
        .push("GET", _OP_DECISION, *[_decision_poll(poll) for poll in polls])
    )
    fas, _ = _client(script)
    outcome = await fas.submit_decisions("u", "job-1", [_DECISION], key="k-1")
    assert (outcome.status, outcome.code) == (status, code)
    assert [call.headers["idempotency-key"] for call in _posts(script)] == ["k-1"]


async def test_a_202_without_kind_and_a_broken_poll_keeps_the_record_from_an_earlier_poll() -> None:
    script = (
        _Script()
        .push("GET", _DECISIONS, _problem(500, "snapshot_failed"))
        .push("POST", _DECISIONS, httpx.Response(202, json={"id": "op-d"}))
        .push(
            "GET",
            _OP_DECISION,
            _decision_poll({"status": "running", "payload": _recorded()}),
            _problem(500, "poll_failed"),
        )
    )
    fas, _ = _client(script)
    outcome = await fas.submit_decisions("u", "job-1", [_DECISION], key="k-1")
    assert (outcome.status, outcome.code) == ("recorded_pending", "poll_failed")
    assert len(_posts(script)) == 1


@pytest.mark.parametrize("kind_in_202", [True, False])
async def test_a_book_load_operation_still_sends_the_decision_once_more(kind_in_202: bool) -> None:
    first: dict[str, Any] = {"id": "op-d", "status": "running"}
    if kind_in_202:
        first["kind"] = "book.load"
    script = (
        _Script()
        .push("GET", _DECISIONS, _journal())
        .push("POST", _DECISIONS, httpx.Response(202, json=first), _ok(_accepted()))
        .push(
            "GET",
            _OP_DECISION,
            _decision_poll({"kind": "book.load", "status": "running"}),
            _decision_poll({"kind": "book.load", "status": "succeeded", "result": {}}),
        )
    )
    fas, _ = _client(script)
    outcome = await fas.submit_decisions("u", "job-1", [_DECISION], key="k-1")
    assert outcome.status == "accepted"
    assert [call.headers["idempotency-key"] for call in _posts(script)] == [
        "k-1",
        _after_load_key("k-1"),
    ]


async def test_a_second_202_without_kind_after_the_load_is_still_one_decision_operation() -> None:
    script = (
        _Script()
        .push("GET", _DECISIONS, _journal())
        .push(
            "POST",
            _DECISIONS,
            _LOAD_202,
            httpx.Response(202, json={"id": "op-d"}),
        )
        .push("GET", "/v1/operations/op9", httpx.Response(200, json={"status": "succeeded"}))
        .push(
            "GET",
            _OP_DECISION,
            _decision_poll(
                {
                    "kind": "book.decisions",
                    "status": "succeeded",
                    "result": {"results": [_accepted()]},
                }
            ),
        )
    )
    fas, _ = _client(script)
    outcome = await fas.submit_decisions("u", "job-1", [_DECISION], key="k-1")
    assert outcome.status == "accepted"
    assert len(_posts(script)) == 2


@pytest.mark.parametrize("record_in", ["running_poll", "first_202"])
@pytest.mark.parametrize(
    "result",
    [
        {"index": 0, "status": "rejected", "errors": [{"code": "supersede_required"}]},
        {"index": 0, "status": "needs_confirm", "errors": []},
    ],
    ids=["rejected", "needs_confirm"],
)
async def test_a_result_that_contradicts_the_confirmed_record_is_recorded_pending(
    result: dict[str, Any], record_in: str, caplog: pytest.LogCaptureFixture
) -> None:
    first: dict[str, Any] = {"id": "op-d", "kind": "book.decisions"}
    polls = [_decision_poll({"status": "succeeded", "result": {"results": [result]}})]
    if record_in == "first_202":
        first["payload"] = _recorded()
    else:
        polls.insert(0, _decision_poll({"status": "running", "payload": _recorded()}))
    script = (
        _Script()
        .push("GET", _DECISIONS, _problem(500, "snapshot_failed"))
        .push("POST", _DECISIONS, httpx.Response(202, json=first))
        .push("GET", _OP_DECISION, *polls)
    )
    fas, _ = _client(script)
    with caplog.at_level(logging.WARNING, logger="finance_context_agent.clients.fas"):
        outcome = await fas.submit_decisions("u", "job-1", [_DECISION], key="k-1")
    assert outcome.status == "recorded_pending"
    assert outcome.code == "result_contradicts_record"
    assert len(_posts(script)) == 1
    assert any("fas decision result contradicts record" in r.getMessage() for r in caplog.records)


@pytest.mark.parametrize("record", ["none", "zero", "batch"])
async def test_a_rejected_result_without_a_single_confirmed_record_stays_rejected(
    record: str,
) -> None:
    payload = {"none": None, "zero": _recorded(0), "batch": _recorded(1)}[record]
    count = 2 if record == "batch" else 1
    poll: dict[str, Any] = {
        "status": "succeeded",
        "result": {
            "results": [
                {"index": i, "status": "rejected", "errors": [{"code": "x"}]} for i in range(count)
            ]
        },
    }
    if payload is not None:
        poll["payload"] = payload
    script = (
        _Script()
        .push("GET", _DECISIONS, _journal())
        .push("POST", _DECISIONS, _DECISION_202)
        .push("GET", _OP_DECISION, _decision_poll(poll))
    )
    fas, _ = _client(script)
    outcome = await fas.submit_decisions(
        "u", "job-1", [_DECISION, {**_DECISION, "target": "bk3"}][:count], key="k-1"
    )
    assert (outcome.status, outcome.code) == ("rejected", "x")


async def test_an_accepted_result_after_a_confirmed_record_is_accepted() -> None:
    script = (
        _Script()
        .push("GET", _DECISIONS, _journal())
        .push("POST", _DECISIONS, _DECISION_202)
        .push(
            "GET",
            _OP_DECISION,
            _decision_poll(
                {
                    "status": "succeeded",
                    "payload": _recorded(),
                    "result": {"results": [_accepted()]},
                }
            ),
        )
    )
    fas, _ = _client(script)
    outcome = await fas.submit_decisions("u", "job-1", [_DECISION], key="k-1")
    assert (outcome.status, outcome.code) == ("accepted", None)


@pytest.mark.parametrize("publication_status", ["failed", "unconfirmed"])
async def test_a_direct_503_with_a_readable_journal_closes_without_reading_it_again(
    publication_status: str,
) -> None:
    body = {
        "type": "urn:fas:problem:decision_apply_failed",
        "code": "decision_apply_failed",
        "status": 503,
        "retryable": False,
        "recorded_state_seq": 4,
        "publication_status": publication_status,
    }
    script = (
        _Script()
        .push("GET", _DECISIONS, _journal(), _journal(_EVENT))
        .push(
            "POST",
            _DECISIONS,
            httpx.Response(503, json=body, headers={"content-type": "application/problem+json"}),
        )
    )
    fas, _ = _client(script)
    outcome = await fas.submit_decisions("u", "job-1", [_DECISION], key="k-1")
    expected = "apply_failed" if publication_status == "failed" else "recorded_pending"
    assert outcome.status == expected
    assert [call.method for call in script.calls] == ["GET", "POST"]


async def test_an_ordinary_503_without_confirmation_and_an_unreadable_journal_is_unknown() -> None:
    script = (
        _Script()
        .push("GET", _DECISIONS, _journal(), _problem(500, "journal_down"))
        .push("POST", _DECISIONS, _problem(503, "dependency_unavailable"))
    )
    fas, _ = _client(script, wait=0.6)
    outcome = await fas.submit_decisions("u", "job-1", [_DECISION], key="k-1")
    assert outcome.status == "unknown"
    assert {call.headers["idempotency-key"] for call in _posts(script)} == {"k-1"}


# --- #39, ревью: исход решает явный признак, иначе журнал ---


@pytest.mark.parametrize("poll", ["error", "deadline", "failed"])
@pytest.mark.parametrize(
    ("journal", "status"),
    [("record", "recorded_pending"), ("empty", "not_written"), ("down", "unknown")],
)
async def test_an_unnamed_operation_that_does_not_finish_is_decided_by_the_journal(
    poll: str, journal: str, status: str
) -> None:
    polls = {
        "error": _problem(500, "poll_failed"),
        "deadline": _problem(504, "operation_running"),
        "failed": _decision_poll({"status": "failed"}),
    }
    after = {
        "record": _journal(_EVENT),
        "empty": _journal(),
        "down": _problem(500, "journal_down"),
    }[journal]
    script = (
        _Script()
        .push("GET", _DECISIONS, _journal(), after)
        .push("POST", _DECISIONS, httpx.Response(202, json={"id": "op-d"}))
        .push("GET", _OP_DECISION, polls[poll])
    )
    fas, _ = _client(script)
    outcome = await fas.submit_decisions("u", "job-1", [_DECISION], key="k-1")
    # Пустой журнал доказывает «не записано» только у кончившейся операции.
    if journal == "empty":
        # Ни живая, ни неопределённо кончившаяся операция «не записано» не доказывают.
        status = "unknown"
    assert outcome.status == status
    assert len(_posts(script)) == 1


async def test_a_202_with_a_record_and_no_operation_id_keeps_the_record() -> None:
    body = {"payload": _recorded()}
    script = (
        _Script()
        .push("GET", _DECISIONS, _problem(500, "snapshot_failed"))
        .push("POST", _DECISIONS, httpx.Response(202, json=body))
    )
    fas, _ = _client(script)
    outcome = await fas.submit_decisions("u", "job-1", [_DECISION], key="k-1")
    assert outcome.status == "recorded_pending"
    assert len(_posts(script)) == 1


async def test_a_202_with_a_record_for_a_batch_and_no_id_is_not_a_record() -> None:
    script = (
        _Script()
        .push("GET", _DECISIONS, _problem(500, "snapshot_failed"))
        .push("POST", _DECISIONS, httpx.Response(202, json={"payload": _recorded()}))
    )
    fas, _ = _client(script)
    outcome = await fas.submit_decisions(
        "u", "job-1", [_DECISION, {**_DECISION, "target": "bk3"}], key="k-1"
    )
    assert outcome.status == "unknown"


async def test_the_resend_after_a_real_load_uses_the_after_load_key_only() -> None:
    # Прежний ключ запомнил 202 (§7): под ним решение не выполнится. Новый ключ — только после
    # завершённой загрузки, а не после неясного ответа.
    script = (
        _Script()
        .push("GET", _DECISIONS, _journal())
        .push("POST", _DECISIONS, _LOAD_202, _ok(_accepted()))
        .push("GET", "/v1/operations/op9", httpx.Response(200, json={"status": "succeeded"}))
    )
    fas, _ = _client(script)
    await fas.submit_decisions("u", "job-1", [_DECISION], key="k-1")
    assert [c.headers["idempotency-key"] for c in _posts(script)] == [
        "k-1",
        _after_load_key("k-1"),
    ]


async def test_a_succeeded_operation_with_results_is_a_decision_even_without_kind() -> None:
    script = (
        _Script()
        .push("GET", _DECISIONS, _journal())
        .push("POST", _DECISIONS, httpx.Response(202, json={"id": "op-d"}))
        .push(
            "GET",
            _OP_DECISION,
            _decision_poll({"status": "succeeded", "result": {"results": [_accepted()]}}),
        )
    )
    fas, _ = _client(script)
    outcome = await fas.submit_decisions("u", "job-1", [_DECISION], key="k-1")
    assert outcome.status == "accepted"
    assert len(_posts(script)) == 1


@pytest.mark.parametrize(
    "results",
    [
        [_accepted(0), _accepted(0)],
        [_accepted(1), _accepted(2)],
        [_accepted(0), {"status": "accepted", "errors": []}],
        [_accepted(0), _accepted(True)],
    ],
    ids=["duplicate_index", "shifted", "missing_index", "bool_index"],
)
async def test_batch_results_must_cover_every_index_exactly_once(
    results: list[dict[str, Any]],
) -> None:
    script = (
        _Script()
        .push("GET", _DECISIONS, _journal(), _journal())
        .push("POST", _DECISIONS, httpx.Response(200, json={"results": results}))
    )
    fas, _ = _client(script)
    outcome = await fas.submit_decisions(
        "u", "job-1", [_DECISION, {**_DECISION, "target": "bk3"}], key="k-1"
    )
    assert outcome.status != "accepted"


# --- #39, проверка тихих сбоев: безымянная успешная операция решается журналом ---


@pytest.mark.parametrize(
    ("journal", "status", "posts"),
    [
        ("record", "recorded_pending", 1),
        ("empty", "accepted", 2),
        ("down", "unknown", 1),
    ],
)
async def test_an_unnamed_succeeded_operation_is_decided_by_the_journal(
    journal: str, status: str, posts: int
) -> None:
    after = {
        "record": _journal(_EVENT),
        "empty": _journal(),
        "down": _problem(500, "journal_down"),
    }[journal]
    script = (
        _Script()
        .push("GET", _DECISIONS, _journal(), after)
        .push("POST", _DECISIONS, httpx.Response(202, json={"id": "op-d"}), _ok(_accepted()))
        .push("GET", _OP_DECISION, _decision_poll({"status": "succeeded"}))
    )
    fas, _ = _client(script)
    outcome = await fas.submit_decisions("u", "job-1", [_DECISION], key="k-1")
    assert outcome.status == status
    assert len(_posts(script)) == posts


async def test_a_named_book_load_that_succeeded_does_not_read_the_journal() -> None:
    script = (
        _Script()
        .push("GET", _DECISIONS, _journal())
        .push(
            "POST",
            _DECISIONS,
            httpx.Response(202, json={"id": "op-d", "kind": "book.load"}),
            _ok(_accepted()),
        )
        .push("GET", _OP_DECISION, _decision_poll({"kind": "book.load", "status": "succeeded"}))
    )
    fas, _ = _client(script)
    outcome = await fas.submit_decisions("u", "job-1", [_DECISION], key="k-1")
    assert outcome.status == "accepted"
    assert len(_posts(script)) == 2
    assert len(_gets(script)) == 2  # снимок и опрос, журнал не читали


async def test_an_operation_named_both_load_and_decision_is_a_decision(
    caplog: pytest.LogCaptureFixture,
) -> None:
    script = (
        _Script()
        .push("GET", _DECISIONS, _journal())
        .push("POST", _DECISIONS, httpx.Response(202, json={"id": "op-d"}))
        .push(
            "GET",
            _OP_DECISION,
            _decision_poll({"kind": "book.load", "status": "running"}),
            _decision_poll(
                {
                    "kind": "book.decisions",
                    "status": "succeeded",
                    "result": {"results": [_accepted()]},
                }
            ),
        )
    )
    fas, _ = _client(script)
    with caplog.at_level("WARNING"):
        outcome = await fas.submit_decisions("u", "job-1", [_DECISION], key="k-1")
    assert outcome.status == "accepted"
    assert len(_posts(script)) == 1
    assert "fas operation kind conflict job_id=job-1" in caplog.text


async def test_a_failed_decision_operation_logs_and_keeps_the_failure_code(
    caplog: pytest.LogCaptureFixture,
) -> None:
    script = (
        _Script()
        .push("GET", _DECISIONS, _journal(), _journal(_EVENT))
        .push("POST", _DECISIONS, _DECISION_202)
        .push("GET", _OP_DECISION, _problem(500, "poll_failed"))
    )
    fas, _ = _client(script)
    with caplog.at_level("WARNING"):
        outcome = await fas.submit_decisions("u", "job-1", [_DECISION], key="k-1")
    assert outcome.status == "recorded_pending"
    assert outcome.code == "poll_failed"
    assert "fas decision operation failed job_id=job-1 code=poll_failed" in caplog.text


async def test_bad_result_indexes_are_logged_with_expected_and_got(
    caplog: pytest.LogCaptureFixture,
) -> None:
    script = _Script().push("POST", _DECISIONS, _ok(_accepted(1)))
    fas, _ = _client(script)
    with caplog.at_level("WARNING"):
        await fas.submit_decisions("u", "job-1", [_DECISION], key="k-1")
    assert "indexes mismatch job_id=job-1 expected=1 got=[1]" in caplog.text


# --- #39, второй круг: частичный журнал, общие признаки, старый формат, дубли #170 ---

_DECISION_B = {"kind": "concept.set", "target": "bk3", "value": "debt", "question_id": "q2"}
_EVENT_B = {"seq": 4, "type": "concept.set", "target": "bk3", "value": "debt", "question_id": "q2"}
_PROBLEM_JSON = {"content-type": "application/problem+json"}


def _decision_problem(**extra: Any) -> httpx.Response:
    """problem+json ``decision_apply_failed`` в форме сервера анализа (FAS #170)."""
    body = {
        "type": "urn:fas:problem:decision_apply_failed",
        "title": "Публикация записанного решения не подтверждена",
        "status": 503,
        "detail": "состояние публикации неизвестно",
        "code": "decision_apply_failed",
        "retryable": False,
        "publication_status": "unconfirmed",
        **extra,
    }
    return httpx.Response(503, json=body, headers=_PROBLEM_JSON)


def _duplicate(index: int = 0, question_id: str = "q1", record_seq: int = 1) -> dict[str, Any]:
    return {
        "index": index,
        "status": "accepted",
        "record_seq": record_seq,
        "duplicate": True,
        "errors": [],
        "warnings": [],
        "question_id": question_id,
    }


def _failed_operation(**error: Any) -> httpx.Response:
    problem = {
        "type": "urn:fas:problem:decision_apply_failed",
        "status": 503,
        "code": "decision_apply_failed",
        "retryable": False,
        "publication_status": "unconfirmed",
        **error,
    }
    payload = {"stage": "decisions.apply"}
    if "recorded_state_seq" in error:
        payload["recorded_state_seq"] = error["recorded_state_seq"]
    return _decision_poll(
        {"kind": "book.decisions", "status": "failed", "payload": payload, "error": problem}
    )


def _unnamed_script(poll: httpx.Response, *journal: httpx.Response) -> _Script:
    return (
        _Script()
        .push("GET", _DECISIONS, *journal)
        .push("POST", _DECISIONS, httpx.Response(202, json={"id": "op-d"}), _ok(_accepted()))
        .push("GET", _OP_DECISION, poll)
    )


@pytest.mark.parametrize("route", ["succeeded_unnamed", "failed_unnamed", "plain_503"])
async def test_a_partly_recorded_batch_is_decided_per_decision_and_never_posted_again(
    route: str,
) -> None:
    """Журнал подтверждает одно решение из двух: пакет целиком второй раз не шлём."""
    partial = _journal(_EVENT)
    if route == "plain_503":
        script = (
            _Script()
            .push("GET", _DECISIONS, _journal(), partial)
            .push("POST", _DECISIONS, _problem(503, "dependency_unavailable"))
        )
    else:
        status = "succeeded" if route == "succeeded_unnamed" else "failed"
        script = _unnamed_script(_decision_poll({"status": status}), _journal(), partial)
    fas, _ = _client(script)
    outcome = await fas.submit_decisions("u", "job-1", [_DECISION, _DECISION_B], key="k-1")
    assert (outcome.status, outcome.code) == ("unknown", "recorded_partial")
    assert outcome.states == ("recorded", "unknown")
    assert len(_posts(script)) == 1


async def test_a_batch_with_nothing_in_the_journal_is_still_unknown() -> None:
    script = (
        _Script()
        .push("GET", _DECISIONS, _journal(), _journal())
        .push("POST", _DECISIONS, _problem(503, "dependency_unavailable"))
    )
    fas, _ = _client(script)
    outcome = await fas.submit_decisions("u", "job-1", [_DECISION, _DECISION_B], key="k-1")
    assert (outcome.status, outcome.states) == ("unknown", ())


@pytest.mark.parametrize("journal", ["record", "empty"])
async def test_a_result_seen_in_the_202_is_not_lost_when_the_operation_ends_bare(
    journal: str,
) -> None:
    first = {"id": "op-d", "status": "running", "result": {"results": [_accepted()]}}
    after = _journal(_EVENT) if journal == "record" else _journal()
    script = (
        _Script()
        .push("GET", _DECISIONS, _journal(), after)
        .push("POST", _DECISIONS, httpx.Response(202, json=first), _ok(_accepted()))
        .push("GET", _OP_DECISION, _decision_poll({"status": "succeeded"}))
    )
    fas, _ = _client(script)
    outcome = await fas.submit_decisions("u", "job-1", [_DECISION], key="k-1")
    assert outcome.status == ("recorded_pending" if journal == "record" else "unknown")
    assert len(_posts(script)) == 1


async def test_a_result_seen_in_an_early_poll_is_not_lost_when_the_last_poll_is_bare() -> None:
    script = (
        _Script()
        .push("GET", _DECISIONS, _journal(), _journal())
        .push("POST", _DECISIONS, httpx.Response(202, json={"id": "op-d"}), _ok(_accepted()))
        .push(
            "GET",
            _OP_DECISION,
            _decision_poll({"status": "running", "result": {"results": []}}),
            _decision_poll({"status": "succeeded"}),
        )
    )
    fas, _ = _client(script)
    outcome = await fas.submit_decisions("u", "job-1", [_DECISION], key="k-1")
    assert outcome.status == "unknown"
    assert len(_posts(script)) == 1


@pytest.mark.parametrize(
    ("journal", "batch", "status", "posts"),
    [
        # Журнал пуст: это была загрузка, решение шлётся заново.
        ((_journal(), _journal()), 1, "accepted", 2),
        # Журнал недоступен до отправки: проверить нечем, повтора нет.
        ((_problem(500, "snapshot_failed"),), 1, "unknown", 1),
        # Журнал недоступен после: так же.
        ((_journal(), _problem(500, "journal_down")), 1, "unknown", 1),
        # Журнал подтверждает часть пакета: повтора нет.
        ((_journal(), _journal(_EVENT)), 2, "unknown", 1),
    ],
    ids=["journal_empty", "no_snapshot", "journal_down", "journal_partial"],
)
async def test_legacy_load_without_kind_is_decided_by_the_journal(
    journal: tuple[httpx.Response, ...], batch: int, status: str, posts: int
) -> None:
    """Старый формат без ``kind``: ограничение принято, исход решает журнал (§7)."""
    script = _unnamed_script(_decision_poll({"status": "succeeded", "result": {}}), *journal)
    fas, _ = _client(script)
    decisions = [_DECISION, _DECISION_B][:batch]
    outcome = await fas.submit_decisions("u", "job-1", decisions, key="k-1")
    assert outcome.status == status
    assert len(_posts(script)) == posts


@pytest.mark.parametrize(
    ("after", "status"),
    [
        (_journal(), "unknown"),
        (_journal(_EVENT), "recorded_pending"),
        (_problem(500, "journal_down"), "unknown"),
    ],
    ids=["journal_empty", "journal_record", "journal_down"],
)
async def test_a_404_on_an_unnamed_operation_does_not_prove_that_nothing_was_written(
    after: httpx.Response, status: str
) -> None:
    """404 значит только «операции нет в хранилище»: решения она не отменяет, решает журнал."""
    script = _unnamed_script(_problem(404, "not_found"), _journal(), after)
    fas, _ = _client(script)
    outcome = await fas.submit_decisions("u", "job-1", [_DECISION], key="k-1")
    assert outcome.status == status
    assert len(_posts(script)) == 1


def _duplicates_body(*items: dict[str, Any]) -> dict[str, Any]:
    return {"results": list(items)}


# Исходная запись журнала решения A: в дубле сервис отдаёт ЕЁ question_id, а не наш (#170,
# test_decisions_deadline.py:1003-1047 и :1374-1408).
_ORIGINAL_Q = "a" * 40
_OLD_RECORD = {**_EVENT, "seq": 1, "question_id": _ORIGINAL_Q}


def _dup_script(route: str, body: dict[str, Any], *journal: httpx.Response) -> _Script:
    if route == "direct_503":
        return (
            _Script()
            .push("GET", _DECISIONS, *journal)
            .push("POST", _DECISIONS, _decision_problem(**body))
        )
    return _unnamed_script(_failed_operation(**body), *journal)


@pytest.mark.parametrize("route", ["direct_503", "failed_operation"])
@pytest.mark.parametrize(
    ("publication_status", "expected"),
    [("unconfirmed", "recorded_pending"), ("failed", "apply_failed")],
)
async def test_a_duplicate_of_an_earlier_record_with_the_original_question_is_recorded(
    route: str,
    publication_status: str,
    expected: str,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Дубль несёт ИСХОДНЫЙ question_id: решение подтверждается записью журнала по record_seq."""
    body = {
        **_duplicates_body(_duplicate(0, _ORIGINAL_Q, 1)),
        "publication_status": publication_status,
    }
    script = _dup_script(route, body, _journal(_OLD_RECORD))
    fas, _ = _client(script)
    with caplog.at_level(logging.WARNING, logger="finance_context_agent.clients.fas"):
        outcome = await fas.submit_decisions("u", "job-1", [_DECISION], key="k-1")
    assert (outcome.status, outcome.code) == (expected, "duplicate_recorded")
    assert len(_posts(script)) == 1
    assert any("fas decision duplicate of earlier record" in r.getMessage() for r in caplog.records)


@pytest.mark.parametrize("route", ["direct_503", "failed_operation"])
@pytest.mark.parametrize(
    ("items", "journal"),
    [
        # Строка указывает на запись, которой в журнале нет.
        ([_duplicate(0, _ORIGINAL_Q, 9)], [_OLD_RECORD]),
        # Запись по record_seq — другое решение (другая цель).
        ([_duplicate(0, _ORIGINAL_Q, 1)], [{**_OLD_RECORD, "target": "bk9"}]),
        # Запись по record_seq — другое значение.
        ([_duplicate(0, _ORIGINAL_Q, 1)], [{**_OLD_RECORD, "value": "other"}]),
        ([_duplicate(0, _ORIGINAL_Q, 0)], [_OLD_RECORD]),
        ([{**_duplicate(0, _ORIGINAL_Q, 1), "duplicate": False}], [_OLD_RECORD]),
        ([_duplicate(1, _ORIGINAL_Q, 1)], [_OLD_RECORD]),
    ],
    ids=["no_such_record", "other_target", "other_value", "no_record_seq", "not_a_duplicate",
         "index_outside"],
)
async def test_a_duplicate_row_that_the_journal_does_not_confirm_is_unknown(
    route: str, items: list[dict[str, Any]], journal: list[dict[str, Any]]
) -> None:
    script = _dup_script(route, _duplicates_body(*items), _journal(*journal))
    fas, _ = _client(script)
    outcome = await fas.submit_decisions("u", "job-1", [_DECISION], key="k-1")
    # Сервис сам говорит о записи (decision_apply_failed): пустой журнал её не отрицает.
    assert outcome.status in {"unknown"}
    assert outcome.code != "duplicate_recorded"
    assert len(_posts(script)) == 1


@pytest.mark.parametrize("route", ["direct_503", "failed_operation"])
async def test_a_repeated_index_in_the_duplicates_confirms_nothing(route: str) -> None:
    items = [_duplicate(0, _ORIGINAL_Q, 1), _duplicate(0, _ORIGINAL_Q, 1)]
    script = _dup_script(route, _duplicates_body(*items), _journal(_OLD_RECORD))
    fas, _ = _client(script)
    outcome = await fas.submit_decisions("u", "job-1", [_DECISION, _DECISION_B], key="k-1")
    assert outcome.status == "unknown"
    assert len(_posts(script)) == 1


@pytest.mark.parametrize("route", ["direct_503", "failed_operation"])
@pytest.mark.parametrize("fresh_in_journal", [True, False])
async def test_a_duplicate_and_a_new_record_in_one_batch_are_recorded_together(
    route: str, fresh_in_journal: bool
) -> None:
    """Индекс 0 — дубль старой записи, индекс 1 записан заново (seq 2): записано целиком."""
    body = {**_duplicates_body(_duplicate(0, _ORIGINAL_Q, 1)), "recorded_state_seq": 2}
    after = [_OLD_RECORD, {**_EVENT_B, "seq": 2}] if fresh_in_journal else [_OLD_RECORD]
    script = _dup_script(route, body, _journal(_OLD_RECORD), _journal(*after))
    fas, _ = _client(script)
    outcome = await fas.submit_decisions("u", "job-1", [_DECISION, _DECISION_B], key="k-1")
    assert outcome.status == ("recorded_pending" if fresh_in_journal else "unknown")
    if fresh_in_journal:
        assert outcome.states == ("duplicate", "recorded")
    assert len(_posts(script)) == 1


async def test_a_confirmed_duplicate_next_to_an_older_record_keeps_both_states() -> None:
    """Дубль подтверждён строкой сервиса, сосед — только старой записью: оба состояния видны."""
    old_b = {**_EVENT_B, "seq": 2}
    body = _duplicates_body(_duplicate(0, _ORIGINAL_Q, 1))
    script = _dup_script("direct_503", body, _journal(_OLD_RECORD, old_b))
    fas, _ = _client(script)
    outcome = await fas.submit_decisions("u", "job-1", [_DECISION, _DECISION_B], key="k-1")
    assert (outcome.status, outcome.code) == ("unknown", "older_record")
    assert outcome.states == ("duplicate", "older_unconfirmed")
    assert len(_posts(script)) == 1


async def test_a_fresh_neighbor_without_a_snapshot_is_unknown_not_older() -> None:
    """Без снимка свежую запись не с чем сравнить: это ``unknown``, не ``older``."""
    fresh = {**_EVENT_B, "seq": 5}
    body = _duplicates_body(_duplicate(0, _ORIGINAL_Q, 1))
    script = (
        _Script()
        .push("GET", _DECISIONS, _problem(500, "snapshot_failed"), _journal(_OLD_RECORD, fresh))
        .push("POST", _DECISIONS, _decision_problem(**body))
    )
    fas, _ = _client(script)
    outcome = await fas.submit_decisions("u", "job-1", [_DECISION, _DECISION_B], key="k-1")
    assert outcome.status == "unknown"
    assert outcome.states == ("duplicate", "unknown")
    assert len(_posts(script)) == 1


async def test_a_duplicate_in_result_survives_a_bare_failed_poll() -> None:
    """Ранний ``result.results`` с дублем не пропадает, если ``failed`` пришёл без строк."""
    running = _decision_poll(
        {"status": "running", "result": {"results": [_duplicate(0, _ORIGINAL_Q, 1)]}}
    )
    failed = _decision_poll(
        {
            "kind": "book.decisions",
            "status": "failed",
            "error": {"code": "decision_apply_failed", "status": 503},
        }
    )
    script = (
        _Script()
        .push("GET", _DECISIONS, _journal(_OLD_RECORD), _journal(_OLD_RECORD))
        .push("POST", _DECISIONS, httpx.Response(202, json={"id": "op-d"}))
        .push("GET", _OP_DECISION, running, failed)
    )
    fas, _ = _client(script)
    outcome = await fas.submit_decisions("u", "job-1", [_DECISION], key="k-1")
    assert (outcome.status, outcome.code) == ("recorded_pending", "duplicate_recorded")
    assert outcome.states == ("duplicate",)
    assert len(_posts(script)) == 1


async def test_a_later_poll_does_not_erase_a_seen_publication_failure() -> None:
    rows = [_duplicate(0, _ORIGINAL_Q, 1)]
    running = _decision_poll(
        {
            "status": "running",
            "error": {"results": rows, "publication_status": "failed"},
        }
    )
    failed = _decision_poll(
        {
            "kind": "book.decisions",
            "status": "failed",
            "error": {"code": "decision_apply_failed", "status": 503, "results": rows},
        }
    )
    script = (
        _Script()
        .push("GET", _DECISIONS, _journal(_OLD_RECORD), _journal(_OLD_RECORD))
        .push("POST", _DECISIONS, httpx.Response(202, json={"id": "op-d"}))
        .push("GET", _OP_DECISION, running, failed)
    )
    fas, _ = _client(script)
    outcome = await fas.submit_decisions("u", "job-1", [_DECISION], key="k-1")
    assert outcome.status == "apply_failed"
    assert outcome.states == ("duplicate",)
    assert len(_posts(script)) == 1


def _both_new() -> list[dict[str, Any]]:
    return [{**_EVENT, "seq": 4}, {**_EVENT_B, "seq": 5}]


async def test_a_broken_poll_keeps_states_when_the_journal_confirms_the_batch() -> None:
    script = (
        _Script()
        .push("GET", _DECISIONS, _journal(), _journal(*_both_new()))
        .push(
            "POST",
            _DECISIONS,
            httpx.Response(202, json={"id": "op-d", "kind": "book.decisions"}),
        )
        .push("GET", _OP_DECISION, _problem(500, "poll_failed"))
    )
    fas, _ = _client(script)
    outcome = await fas.submit_decisions("u", "job-1", [_DECISION, _DECISION_B], key="k-1")
    assert outcome.status == "recorded_pending"
    assert outcome.states == ("recorded", "recorded")
    assert len(_posts(script)) == 1


async def test_an_unnamed_success_keeps_states_the_journal_confirmed() -> None:
    script = _unnamed_script(
        _decision_poll({"status": "succeeded"}), _journal(), _journal(*_both_new())
    )
    fas, _ = _client(script)
    outcome = await fas.submit_decisions("u", "job-1", [_DECISION, _DECISION_B], key="k-1")
    assert (outcome.status, outcome.states) == ("recorded_pending", ("recorded", "recorded"))
    assert len(_posts(script)) == 1


async def test_a_failed_decision_operation_keeps_states_the_journal_confirmed() -> None:
    script = _unnamed_script(
        _failed_operation(publication_status="failed"), _journal(), _journal(*_both_new())
    )
    fas, _ = _client(script)
    outcome = await fas.submit_decisions("u", "job-1", [_DECISION, _DECISION_B], key="k-1")
    assert outcome.status == "apply_failed"
    assert outcome.states == ("recorded", "recorded")
    assert len(_posts(script)) == 1


@pytest.mark.parametrize("path", ["direct_503", "failed_operation"])
@pytest.mark.parametrize(
    ("publication_status", "expected"),
    [("failed", "apply_failed"), ("unconfirmed", "recorded_pending")],
)
async def test_failed_and_unconfirmed_publication_have_the_same_outcome_on_both_paths(
    path: str, publication_status: str, expected: str
) -> None:
    extra = {"recorded_state_seq": 4, "publication_status": publication_status}
    if path == "direct_503":
        script = (
            _Script()
            .push("GET", _DECISIONS, _journal())
            .push("POST", _DECISIONS, _decision_problem(**extra))
        )
    else:
        script = _unnamed_script(_failed_operation(**extra), _journal())
    fas, _ = _client(script)
    outcome = await fas.submit_decisions("u", "job-1", [_DECISION], key="k-1")
    assert outcome.status == expected
    assert outcome.code == "decision_apply_failed"
    assert len(_posts(script)) == 1


@pytest.mark.parametrize(
    ("publication_status", "expected"),
    [("failed", "apply_failed"), ("unconfirmed", "recorded_pending")],
)
async def test_a_failed_operation_confirmed_only_by_the_journal_maps_the_status_the_same_way(
    publication_status: str, expected: str
) -> None:
    script = _unnamed_script(
        _failed_operation(publication_status=publication_status), _journal(), _journal(_EVENT)
    )
    fas, _ = _client(script)
    outcome = await fas.submit_decisions("u", "job-1", [_DECISION], key="k-1")
    assert outcome.status == expected
    assert len(_posts(script)) == 1


async def test_an_unnamed_202_is_classified_by_the_event_stream_like_by_a_poll() -> None:
    """Те же признаки из SSE: без ``kind`` в 202 и в событии seq делает операцию решением."""
    progress = (
        "id: 1\n"
        'data: {"seq":1,"type":"progress","payload":'
        '{"stage":"decisions.apply","recorded_state_seq":3}}\n\n'
    )
    script = (
        _Script()
        .push("GET", _DECISIONS, _problem(500, "snapshot_failed"))
        .push("POST", _DECISIONS, httpx.Response(202, json={"id": "op-d"}))
        .push(
            "GET",
            _OP_DECISION + "/events",
            httpx.Response(
                200, content=progress.encode(), headers={"content-type": "text/event-stream"}
            ),
        )
        .push("GET", _OP_DECISION, _problem(500, "poll_failed"))
    )
    http = httpx.AsyncClient(transport=httpx.MockTransport(script.handler))
    fas = FasClient("http://fas", client=http, wait=25.0, op_wait=30.0)
    outcome = await fas.submit_decisions("u", "job-1", [_DECISION], key="k-1")
    assert outcome.status == "recorded_pending"
    assert len(_posts(script)) == 1


async def test_a_404_on_the_journal_is_unknown_and_never_a_repeat() -> None:
    script = (
        _Script()
        .push("GET", _DECISIONS, _journal(), _problem(404, "not_found"))
        .push("POST", _DECISIONS, httpx.Response(202, json={"id": "op-d"}), _ok(_accepted()))
        .push("GET", _OP_DECISION, _decision_poll({"status": "succeeded"}))
    )
    fas, _ = _client(script)
    outcome = await fas.submit_decisions("u", "job-1", [_DECISION], key="k-1")
    assert outcome.status == "unknown"
    assert len(_posts(script)) == 1


@pytest.mark.parametrize("terminal", ["failed", "cancelled"])
async def test_a_terminal_operation_with_a_record_and_no_publication_status_is_pending(
    terminal: str,
) -> None:
    """Сервис всегда кладёт ``publication_status``; без него публикация неизвестна."""
    poll = _decision_poll(
        {"kind": "book.decisions", "status": terminal, "payload": _recorded(2)}
    )
    script = _unnamed_script(poll, _journal())
    fas, _ = _client(script)
    outcome = await fas.submit_decisions("u", "job-1", [_DECISION], key="k-1")
    assert outcome.status == "recorded_pending"
    assert len(_posts(script)) == 1


async def test_an_older_record_in_a_partial_batch_is_unconfirmed_not_a_new_record() -> None:
    old = {**_EVENT, "seq": 1}
    script = (
        _Script()
        .push("GET", _DECISIONS, _journal(old), _journal(old))
        .push("POST", _DECISIONS, _problem(503, "dependency_unavailable"))
    )
    fas, _ = _client(script)
    outcome = await fas.submit_decisions("u", "job-1", [_DECISION, _DECISION_B], key="k-1")
    assert outcome.status == "unknown"
    assert outcome.states == ("older_unconfirmed", "unknown")


@pytest.mark.parametrize(
    "failure",
    [
        _problem(504, "deadline_exceeded", retryable=True, retry_after=1),
        _problem(503, "dependency_unavailable"),
        httpx.ReadTimeout("slow"),
    ],
    ids=["504", "503", "read_timeout"],
)
async def test_a_failed_post_with_an_empty_journal_is_unknown_and_never_a_new_key(
    failure: Any,
) -> None:
    """Запрос мог дойти: пустой журнал сразу после сбоя записи не отрицает. Новый ключ — нельзя.

    Повторять можно только тем же ключом (сервис возвращает сохранённый исход по ключу).
    """
    script = (
        _Script()
        .push("GET", _DECISIONS, _journal(), _journal())
        .push("POST", _DECISIONS, failure)
    )
    fas, _ = _client(script, wait=0.6)
    outcome = await fas.submit_decisions("u", "job-1", [_DECISION], key="k-1")
    assert outcome.status == "unknown"
    assert {call.headers["idempotency-key"] for call in _posts(script)} == {"k-1"}


@pytest.mark.parametrize(
    ("error", "status"),
    [
        # Коды, которые сервис выдаёт строго до записи (_BEFORE_WRITE_CODES).
        ({"code": "not_found", "status": 404}, "not_written"),
        ({"code": "invalid_argument", "status": 400}, "not_written"),
        ({"code": "precondition_failed"}, "not_written"),
        # Reaper без heartbeat: реальный формат adapters/queue/tasks.py:549-554. Задача
        # записи может ещё работать, пустой журнал «не записано» не доказывает.
        ({"code": "dependency_unavailable", "title": "Нет heartbeat операции"}, "unknown"),
        ({"code": "dependency_unavailable", "status": 503}, "unknown"),
        ({"code": "interrupted", "status": 503}, "unknown"),
        ({"code": "some_new_code"}, "unknown"),
        (None, "unknown"),
    ],
    ids=["not_found", "invalid_argument", "precondition_failed", "reaper", "dependency",
         "interrupted", "unknown_code", "no_error"],
)
async def test_only_a_code_issued_before_the_write_proves_that_nothing_was_written(
    error: dict[str, Any] | None, status: str, caplog: pytest.LogCaptureFixture
) -> None:
    """Терминальный статус и пустой журнал: «не записано» только при коде строго до записи."""
    body: dict[str, Any] = {"kind": "book.decisions", "status": "failed"}
    if error is not None:
        body["error"] = error
    script = _unnamed_script(_decision_poll(body), _journal(), _journal())
    fas, _ = _client(script)
    with caplog.at_level(logging.WARNING, logger="finance_context_agent.clients.fas"):
        outcome = await fas.submit_decisions("u", "job-1", [_DECISION], key="k-1")
    assert outcome.status == status
    assert len(_posts(script)) == 1
    if status == "not_written":
        assert "fas decision not written job_id=job-1" in caplog.text


@pytest.mark.parametrize("status", ["succeeded", "failed"])
async def test_an_unnamed_terminal_operation_logs_its_operation_id(
    status: str, caplog: pytest.LogCaptureFixture
) -> None:
    script = _unnamed_script(_decision_poll({"status": status}), _journal(), _journal())
    fas, _ = _client(script)
    with caplog.at_level(logging.WARNING, logger="finance_context_agent.clients.fas"):
        await fas.submit_decisions("u", "job-1", [_DECISION], key="k-1")
    unnamed = [r.getMessage() for r in caplog.records if "fas operation unnamed" in r.getMessage()]
    assert unnamed and all("operation_id=op-d" in message for message in unnamed)


async def test_a_missing_snapshot_is_logged_with_the_job(
    caplog: pytest.LogCaptureFixture,
) -> None:
    script = _unnamed_script(_decision_poll({"status": "succeeded"}), _problem(500, "snap"))
    fas, _ = _client(script)
    with caplog.at_level(logging.WARNING, logger="finance_context_agent.clients.fas"):
        await fas.submit_decisions("u", "job-1", [_DECISION], key="k-1")
    assert "fas decision journal no snapshot job_id=job-1" in caplog.text


@pytest.mark.parametrize("route", ["direct_503", "failed_operation"])
async def test_a_duplicate_with_other_evidence_is_confirmed_but_the_new_evidence_is_not_saved(
    route: str, caplog: pytest.LogCaptureFixture
) -> None:
    """Сервис ищет дубль без evidence (service.py:1875, journal.py:108-111): запись подтверждена."""
    old = {**_OLD_RECORD, "evidence": {"source": "old"}}
    decision = {**_DECISION, "evidence": {"source": "new"}}
    body = _duplicates_body(_duplicate(0, _ORIGINAL_Q, 1))
    script = _dup_script(route, body, _journal(old))
    fas, _ = _client(script)
    with caplog.at_level(logging.WARNING, logger="finance_context_agent.clients.fas"):
        outcome = await fas.submit_decisions("u", "job-1", [decision], key="k-1")
    assert (outcome.status, outcome.code) == ("recorded_pending", "duplicate_evidence_differs")
    assert outcome.states == ("duplicate_evidence_differs",)
    assert len(_posts(script)) == 1
    assert "evidence differs" in caplog.text


@pytest.mark.parametrize("route", ["direct", "operation"])
@pytest.mark.parametrize(
    ("journal_after", "status", "states"),
    [
        ([_EVENT], "unknown", ("recorded", "unknown")),
        ([], None, ()),
    ],
    ids=["partly_written", "nothing_written"],
)
async def test_a_409_in_a_batch_keeps_what_the_journal_shows(
    route: str, journal_after: list[dict[str, Any]], status: str | None, states: tuple[str, ...]
) -> None:
    """FAS пишет пакет построчно без отката: после 409 первая запись остаётся (journal.py:239+)."""
    batch = [_DECISION, _DECISION_B]
    if route == "direct":
        script = (
            _Script()
            .push("GET", _DECISIONS, _journal(), _journal(*journal_after))
            .push("POST", _DECISIONS, _problem(409, "binding_conflict"))
        )
    else:
        error = {"code": "binding_conflict", "status": 409}
        poll = _decision_poll({"kind": "book.decisions", "status": "failed", "error": error})
        script = _unnamed_script(poll, _journal(), _journal(*journal_after))
    fas, _ = _client(script)
    if status is None:
        with pytest.raises(FasError) as caught:
            await fas.submit_decisions("u", "job-1", batch, key="k-1")
        assert (caught.value.status, caught.value.code) == (409, "binding_conflict")
    else:
        outcome = await fas.submit_decisions("u", "job-1", batch, key="k-1")
        assert (outcome.status, outcome.code, outcome.states) == (
            status,
            "binding_conflict",
            states,
        )
    assert len(_posts(script)) == 1


async def test_a_409_in_a_batch_with_an_unreadable_journal_is_unknown() -> None:
    script = (
        _Script()
        .push("GET", _DECISIONS, _journal(), _problem(500, "journal_down"))
        .push("POST", _DECISIONS, _problem(409, "binding_conflict"))
    )
    fas, _ = _client(script)
    outcome = await fas.submit_decisions("u", "job-1", [_DECISION, _DECISION_B], key="k-1")
    assert outcome.status == "unknown"
    assert len(_posts(script)) == 1


@pytest.mark.parametrize("route", ["direct", "operation"])
async def test_an_old_matching_record_without_a_server_row_is_not_a_duplicate_in_a_conflict(
    route: str,
) -> None:
    """Первый элемент конфликтует, до второго сервер не дошёл; старая запись — не его исход."""
    old_b = {**_EVENT_B, "seq": 1}
    if route == "direct":
        script = (
            _Script()
            .push("GET", _DECISIONS, _journal(old_b), _journal(old_b))
            .push("POST", _DECISIONS, _problem(409, "binding_conflict"))
        )
    else:
        error = {"code": "binding_conflict", "status": 409}
        poll = _decision_poll({"kind": "book.decisions", "status": "failed", "error": error})
        script = _unnamed_script(poll, _journal(old_b), _journal(old_b))
    fas, _ = _client(script)
    outcome = await fas.submit_decisions("u", "job-1", [_DECISION, _DECISION_B], key="k-1")
    assert (outcome.status, outcome.code) == ("unknown", "binding_conflict")
    assert outcome.states == ("unknown", "older_unconfirmed")
    assert len(_posts(script)) == 1


def _evidence_decision() -> dict[str, Any]:
    return {**_DECISION, "evidence": {"source": "new"}}


@pytest.mark.parametrize("route", ["http_200", "operation_succeeded"])
async def test_a_successful_duplicate_with_other_evidence_is_marked(
    route: str, caplog: pytest.LogCaptureFixture
) -> None:
    old = {**_OLD_RECORD, "evidence": {"source": "old"}}
    if route == "http_200":
        script = (
            _Script()
            .push("GET", _DECISIONS, _journal(old))
            .push("POST", _DECISIONS, _ok(_duplicate(0, _ORIGINAL_Q, 1)))
        )
    else:
        poll = _decision_poll(
            {
                "kind": "book.decisions",
                "status": "succeeded",
                "result": {"results": [_duplicate(0, _ORIGINAL_Q, 1)]},
            }
        )
        script = _unnamed_script(poll, _journal(old))
    fas, _ = _client(script)
    with caplog.at_level(logging.WARNING, logger="finance_context_agent.clients.fas"):
        outcome = await fas.submit_decisions("u", "job-1", [_evidence_decision()], key="k-1")
    assert (outcome.status, outcome.code) == ("accepted", "duplicate_evidence_differs")
    assert outcome.states == ("duplicate_evidence_differs",)
    assert "evidence differs" in caplog.text
    assert len(_posts(script)) == 1


async def test_a_successful_reply_rereads_the_journal_only_for_a_duplicate_with_evidence() -> None:
    plain = _Script().push("GET", _DECISIONS, _journal()).push(
        "POST", _DECISIONS, _ok(_accepted())
    )
    fas, _ = _client(plain)
    assert (await fas.submit_decisions("u", "job-1", [_evidence_decision()], key="k")).code is None
    assert len(_gets(plain)) == 1
    dup_no_evidence = _Script().push("GET", _DECISIONS, _journal(_OLD_RECORD)).push(
        "POST", _DECISIONS, _ok(_duplicate(0, _ORIGINAL_Q, 1))
    )
    fas, _ = _client(dup_no_evidence)
    outcome = await fas.submit_decisions("u", "job-1", [_DECISION], key="k")
    assert (outcome.status, outcome.code, len(_gets(dup_no_evidence))) == ("accepted", None, 1)


async def test_an_unreadable_journal_does_not_change_a_successful_duplicate(
    caplog: pytest.LogCaptureFixture,
) -> None:
    script = (
        _Script()
        .push("GET", _DECISIONS, _journal(_OLD_RECORD), _problem(500, "journal_down"))
        .push("POST", _DECISIONS, _ok(_duplicate(0, _ORIGINAL_Q, 1)))
    )
    fas, _ = _client(script)
    with caplog.at_level(logging.WARNING, logger="finance_context_agent.clients.fas"):
        outcome = await fas.submit_decisions("u", "job-1", [_evidence_decision()], key="k-1")
    assert (outcome.status, outcome.code) == ("accepted", None)
    assert "fas decision evidence unchecked job_id=job-1" in caplog.text


@pytest.mark.parametrize(
    ("changes", "after_seq", "found"),
    [
        ({}, 5, True),
        ({"seq": 5}, 5, False),
        ({"actor": {"user_id": "someone", "client_id": "finance-context-agent"}}, 5, False),
        ({"actor": {"user_id": "owner", "client_id": "other"}}, 5, False),
        ({"question_id": "another"}, 5, False),
        ({}, None, True),
        ({"at_utc": "1970-01-01T00:00:01Z"}, None, False),
    ],
)
async def test_expired_decision_uses_only_read_only_matching_evidence(changes, after_seq, found):
    event = {
        "type": "concept.set", "target": "bk1", "value": "cfads", "question_id": "q",
        "seq": 6, "at_utc": "1970-01-01T00:00:10Z",
        "actor": {"user_id": "owner", "client_id": "finance-context-agent"},
        **changes,
    }
    script = _Script().push("GET", _DECISIONS, _journal(event))
    fas, _ = _client(script)
    decision = {"kind": "concept.set", "target": "bk1", "value": "cfads", "question_id": "q"}
    try:
        assert await fas.review_expired_decision(
            "owner", "job-1", decision, started_at=4.5, after_seq=after_seq,
        ) is found
    finally:
        await fas.aclose()
    assert [request.method for request in script.calls] == ["GET"]
    assert "idempotency-key" not in script.calls[0].headers


async def test_a_failed_snapshot_write_never_starts_the_first_post():
    script = _Script().push("GET", _DECISIONS, _journal({"seq": 4}))
    fas, _ = _client(script)

    async def retain(seq):
        assert seq == 4
        raise FasError(503, "decision_lease_lost")

    try:
        with pytest.raises(FasError, match="decision_lease_lost"):
            await fas.submit_decisions(
                "owner", "job-1", [{"kind": "concept.set"}], key="one", retain_snapshot=retain,
            )
    finally:
        await fas.aclose()
    assert [request.method for request in script.calls] == ["GET"]
