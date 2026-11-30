"""Клиент сервиса анализа: актор, повторы, операции, ошибки, кеш."""

from __future__ import annotations

import logging
from typing import Any

import httpx
import pytest

from finance_context_agent.clients.fas import FasClient, FasError, FasPending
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
    body = await fas.ratios("librechat:alice", "job-1", ["dscr"])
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
    await fas.ratios("u", "job-1", ["dscr"])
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
    await fas.ratios("u", "job-1", ["dscr"])
    assert script.calls[0].headers["idempotency-key"] == script.calls[1].headers["idempotency-key"]
    # retry_after нет: ждём нижнюю границу
    assert sleeps == [0.5]


_DECISIONS = "/v1/books/job-1/decisions"


@pytest.mark.parametrize(
    "answer",
    [
        _problem(504, "deadline_exceeded", retryable=True, retry_after=1),
        _problem(409, "request_in_progress", retryable=True, retry_after=1),
        httpx.ReadTimeout("slow"),
    ],
    ids=["504", "409", "timeout"],
)
async def test_a_decision_is_not_repeated_while_the_service_recounts(answer: Any) -> None:
    # Проверено вживую: 504 на /decisions приходит, когда решение уже записано и сервис
    # пересчитывает книгу; повтор с тем же ключом только получает 409 до конца срока.
    script = _Script().push("POST", _DECISIONS, answer)
    fas, sleeps = _client(script)
    with pytest.raises(FasPending):
        await fas.submit_decisions("u", "job-1", [{"kind": "concept.absent"}])
    assert len(script.calls) == 1
    assert sleeps == []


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


async def test_each_call_gets_its_own_key() -> None:
    script = _Script().push("POST", _ANALYSES, httpx.Response(200, json=_ANALYSIS))
    fas, _ = _client(script)
    await fas.ratios("u", "job-1", ["dscr"])
    await fas.ratios("u", "job-1", ["dscr"])
    assert script.calls[0].headers["idempotency-key"] != script.calls[1].headers["idempotency-key"]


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
    body = await fas.ratios("u", "job-1", ["dscr"])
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
        await fas.ratios("u", "job-1", ["dscr"])
    assert info.value.code == f"operation_{final}"


async def test_operation_that_never_finishes_is_pending() -> None:
    script = (
        _Script()
        .push("POST", _ANALYSES, httpx.Response(202, json={"id": "op1", "status": "running"}))
        .push("GET", "/v1/operations/op1", httpx.Response(200, json={"status": "running"}))
    )
    fas, _ = _client(script, wait=0.0)
    with pytest.raises(FasPending):
        await fas.ratios("u", "job-1", ["dscr"])


async def test_4xx_is_an_error_with_the_code() -> None:
    script = _Script().push("POST", _ANALYSES, _problem(409, "unsupported_builder_shape"))
    fas, _ = _client(script)
    with pytest.raises(FasError) as info:
        await fas.ratios("u", "job-1", ["dscr"])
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
    body = await fas.ratios("u", "job-1", ["dscr"])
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
        "/v1/books/job-1/decisions",
        _problem(429, "book_busy", retryable=True, retry_after=1),
        httpx.Response(200, json={"results": []}),
    )
    fas, sleeps = _client(script)
    await fas.submit_decisions("u", "job-1", [{"kind": "concept.absent"}])
    assert len(script.calls) == 2
    assert script.calls[0].headers["idempotency-key"] == script.calls[1].headers["idempotency-key"]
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
