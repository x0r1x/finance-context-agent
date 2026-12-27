"""Регрессии банковского шлюза без Redis, реальных ключей и сетевых запросов."""

import json
import logging
import ssl
import time
from contextlib import asynccontextmanager
from pathlib import Path
from unittest.mock import AsyncMock

import certifi
import httpx
import pytest
from langgraph.checkpoint.memory import InMemorySaver
from pydantic import ValidationError

import finance_context_agent.app as application
from finance_context_agent.clients.fas import FasClient, FasError
from finance_context_agent.clients.llm import ModelError, OpenAIChat
from finance_context_agent.clients.parser import ParserClient, ParserError
from finance_context_agent.clients.ranker import Margins, RankerClient
from finance_context_agent.request_id import bind_request_id, clear_request_id
from finance_context_agent.settings import Settings
from tests.fakes import ScriptedModel
from tests.test_api import JOB, _app, _payload
from tests.test_graph import _two_rows

_KEYS = {
    "parser.invalid": ("PARSER_API_KEY", "synthetic-parser-123"),
    "fas.invalid": ("FAS_API_KEY", "synthetic-fas-234"),
    "llm.invalid": ("LLM_API_KEY", "synthetic-llm-345"),
    "clm.invalid": ("RANKER_API_KEY", "synthetic-clm-456"),
}
_TIMEOUTS = [4.5, 4.5, 5.5, 6.5, 7.5]


def _config() -> Settings:
    return Settings(
        _env_file=None,
        parser_base_url="https://parser.invalid",
        fas_base_url="https://fas.invalid",
        llm_base_url="https://llm.invalid/v1",
        ranker_base_url="https://clm.invalid/v1/systemone",
        openwebui_base_url="https://webui.invalid",
        openwebui_api_key="synthetic-openwebui",
        parser_timeout_sec=4.5,
        llm_timeout_sec=5.5,
        ranker_timeout_sec=6.5,
        fas_timeout_sec=7.5,
    )


def _stub_redis(monkeypatch):
    @asynccontextmanager
    async def saver(*_, **__):
        checkpoint = InMemorySaver()
        checkpoint.asetup = AsyncMock()
        yield checkpoint

    monkeypatch.setattr(application.aioredis, "from_url", lambda *_, **__: AsyncMock())
    monkeypatch.setattr(application.AsyncRedisSaver, "from_conn_string", saver)


@pytest.mark.parametrize("configured", [True, False])
async def test_lifespan_reads_optional_settings_and_keeps_each_destination_separate(
    monkeypatch, tmp_path, configured,
):
    for name, key in _KEYS.values():
        monkeypatch.setenv(name, key if configured else " ")
    # Один публичный CA из штатного набора. Контекст должен загрузить ровно его.
    cert = Path(certifi.where()).read_bytes().split(b"-----END CERTIFICATE-----", 1)[0]
    bundle = tmp_path / "ca.pem"
    bundle.write_bytes(cert + b"-----END CERTIFICATE-----\n")
    monkeypatch.setenv("TLS_CERT_PATH", str(bundle) if configured else "")
    settings = _config()
    assert all(key not in repr(settings) for _, key in _KEYS.values())
    connections, requests = [], []
    real_client = httpx.AsyncClient

    def endpoint(request):
        requests.append(request)
        return httpx.Response(200, json={
            "answers": {"pick": {"choice": "a", "probabilities": {"a": 1}}},
            "choices": [{"message": {"content": "ok"}}],
        })

    def client_factory(**options):
        connections.append(options)
        return real_client(transport=httpx.MockTransport(endpoint), **options)

    _stub_redis(monkeypatch)
    monkeypatch.setattr(httpx, "AsyncClient", client_factory)
    app = application.create_app(settings)
    async with application.lifespan(app):
        assert app.state.graph is not app.state.v2_graph
        # LangGraph может оборачивать одно хранилище разными сериализаторами.
        assert app.state.graph.checkpointer.storage is app.state.v2_graph.checkpointer.storage
        assert await app.state.parser.ready()
        assert await app.state.openwebui.file_content("f")
        assert (await app.state.model.complete(messages=[]))["content"] == "ok"
        assert (await app.state.ranker.choose("q", {"a": "x"})).key == "a"
        await app.state.fas.get_operation("actor", "op")

    assert [item.url.host for item in requests] == [
        "parser.invalid", "webui.invalid", "llm.invalid", "clm.invalid", "fas.invalid",
    ]
    for request in requests:
        if request.url.host == "webui.invalid":
            assert request.headers["authorization"] == "Bearer synthetic-openwebui"
            assert "x-api-key" not in request.headers
        elif configured:
            key = _KEYS[request.url.host][1]
            assert request.headers["authorization"] == f"Bearer {key}"
            assert request.headers["x-api-key"] == key
        else:
            assert "authorization" not in request.headers
            assert "x-api-key" not in request.headers
    assert [r.extensions["timeout"]["read"] for r in requests] == _TIMEOUTS
    assert [c.get("verify", True) is True for c in connections] == [
        True, True, not configured, not configured, True,
    ]
    if configured:
        context = connections[2]["verify"]
        assert context is connections[3]["verify"]
        assert isinstance(context, ssl.SSLContext)
        assert context.cert_store_stats()["x509_ca"] == 1
        assert context.check_hostname and context.verify_mode == ssl.CERT_REQUIRED


@pytest.mark.parametrize("env_name", [name for name, _ in _KEYS.values()])
@pytest.mark.parametrize("value", ["fake\nkey", "\r", "\t", "synthetic-ключ"])
def test_settings_reject_invalid_header_bytes_without_echoing_input(
    monkeypatch, env_name, value,
):
    monkeypatch.setenv(env_name, value)
    with pytest.raises(ValidationError, match="printable ASCII") as caught:
        _config()
    assert "input_value" not in str(caught.value)


@pytest.mark.parametrize("exists", [True, False], ids=["invalid_pem", "missing_file"])
async def test_bad_ca_prevents_startup_before_client_creation(monkeypatch, tmp_path, exists):
    path = tmp_path / "ca.pem"
    if exists:
        path.write_text("invalid ca")
    monkeypatch.setenv("TLS_CERT_PATH", str(path))

    def fail_if_called(**_):
        pytest.fail("HTTP client constructed before verifying CA")

    monkeypatch.setattr(httpx, "AsyncClient", fail_if_called)
    app = application.create_app(_config())
    with pytest.raises(ValueError, match="TLS_CERT_PATH"):
        async with application.lifespan(app):
            pytest.fail("App started with an invalid CA")


async def test_default_model_trust_still_uses_httpx_environment(monkeypatch, tmp_path):
    missing = tmp_path / "missing-ca.pem"
    monkeypatch.setenv("SSL_CERT_FILE", str(missing))
    with pytest.raises(FileNotFoundError):
        OpenAIChat("https://llm.invalid", "", "model")
    with pytest.raises(FileNotFoundError):
        RankerClient("https://clm.invalid", "", "model", margins=Margins.from_settings(_config()))


async def test_job_cache_events_and_analysis_retries_keep_auth_and_other_headers():
    requests, delays = [], []
    attempts = 0

    async def no_sleep(delay):
        delays.append(delay)

    def handler(request):
        nonlocal attempts
        requests.append(request)
        path = request.url.path
        if path.endswith("/events"):
            return httpx.Response(
                200, text='id: 4\nevent: done\ndata: {"status": "succeeded"}\n\n',
                headers={"content-type": "text/event-stream"},
            )
        if path.endswith("/analyses"):
            attempts += 1
            if attempts == 1:
                return httpx.Response(504, json={"code": "deadline_exceeded", "retryable": True})
            return httpx.Response(200, json={"analysis_id": "a"})
        if "if-none-match" in request.headers:
            return httpx.Response(304)
        return httpx.Response(200, json={"job_id": "job", "rows": []}, headers={"etag": '"e"'})

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        parser = ParserClient(
            "https://parser.invalid", client=client, api_key="synthetic-parser-123",
        )
        fas = FasClient(
            "https://fas.invalid", client=client, api_key="synthetic-fas-234", sleep=no_sleep,
        )
        assert (await parser.create_job("book.xlsx", b"sample"))["job_id"] == "job"
        await parser.get_job("job")
        await parser.get_context("job")
        assert await parser.head_catalog_etag("job") == '"e"'
        assert await parser.get_axes("job") == await parser.get_axes("job")
        deadline = time.monotonic() + 3
        events = parser.iter_job_events("job", deadline=deadline, last_event_id="3")
        assert [x async for x in events] == [("4", '{"status": "succeeded"}')]
        rid = bind_request_id("test-rid")
        try:
            assert (await fas.ratios("actor", "job", ["dscr"], key="op"))["analysis_id"] == "a"
            assert [x async for x in fas._operation_events("actor", "/v1/operations/a", deadline)]
        finally:
            clear_request_id()
        await parser.aclose()
        await fas.aclose()
        assert not client.is_closed
        await client.get("https://other.invalid")

    for request in requests[:-1]:
        key = _KEYS[request.url.host][1]
        assert request.headers["authorization"] == f"Bearer {key}"
        assert request.headers["x-api-key"] == key
    assert "authorization" not in requests[-1].headers
    assert "x-api-key" not in requests[-1].headers
    assert requests[0].headers["content-type"].startswith("multipart/form-data;")
    assert requests[3].method == "HEAD"
    assert requests[5].headers["if-none-match"] == '"e"'
    assert requests[6].headers["last-event-id"] == "3"
    assert requests[7].headers["idempotency-key"] == requests[8].headers["idempotency-key"]
    assert delays == [0.5]
    assert all(request.headers["x-user-id"] == "actor" for request in requests[7:-1])
    assert all(request.headers["x-request-id"] == rid for request in requests[7:-1])


async def _call(host, http, key):
    if host == "parser.invalid":
        await ParserClient(f"https://{host}", client=http, api_key=key).get_job("job")
    elif host == "fas.invalid":
        await FasClient(f"https://{host}", client=http, api_key=key).get_operation("actor", "op")
    elif host == "llm.invalid":
        await OpenAIChat(f"https://{host}", key, "model", client=http).complete(messages=[])
    else:
        ranker = RankerClient(
            f"https://{host}", key, "model", client=http, margins=Margins.from_settings(_config()),
        )
        await ranker.choose_many("q", {"pick": ("choose", {"a": "x"})})


@pytest.mark.parametrize("host", _KEYS)
@pytest.mark.parametrize("failure", ["redirect", "echo", "timeout"])
async def test_gateway_failure_does_not_forward_or_expose_credentials(host, failure, caplog):
    _, key = _KEYS[host]
    requests = []

    def handler(request):
        requests.append(request)
        assert request.url.host == host
        if failure == "redirect":
            return httpx.Response(307, headers={"location": "https://other.invalid"})
        if failure == "timeout":
            raise httpx.ReadTimeout(f"bad response ({key})")
        return httpx.Response(401, json={"code": key, "type": key, "error": f"Bearer {key}"})

    error = {
        "parser.invalid": httpx.ReadTimeout if failure == "timeout" else ParserError,
        "fas.invalid": FasError,
    }.get(host, ModelError)
    with caplog.at_level(logging.INFO):
        async with httpx.AsyncClient(
            transport=httpx.MockTransport(handler), follow_redirects=True,
        ) as client:
            with pytest.raises(error) as caught:
                await _call(host, client, key)
            assert len(requests) == 1
    assert key not in str(caught.value)
    assert key not in getattr(caught.value, "body", "")
    if failure == "timeout" and isinstance(caught.value, ModelError):
        cause = caught.value.__cause__
        assert type(cause) is httpx.ReadTimeout
        assert key not in str(cause)
        assert caught.value.__context__ is None
        assert cause.__context__ is None
    caplog.handler.handle(logging.LogRecord(
        "gateway_test", logging.ERROR, __file__, 0, "upstream failed", (),
        (caught.type, caught.value, caught.tb),
    ))
    assert key not in caplog.text


@pytest.mark.parametrize("host", ["llm.invalid", "clm.invalid"])
@pytest.mark.parametrize("failure", ["decode", "status_hook"])
async def test_model_keeps_a_safe_httpx_cause_without_request_or_response(host, failure):
    _, key = _KEYS[host]

    def handler(request):
        if failure == "status_hook":
            raise httpx.HTTPStatusError(
                f"gateway refused {key}", request=request, response=httpx.Response(401),
            )
        return httpx.Response(
            200, headers={"content-encoding": "gzip"}, stream=httpx.ByteStream(b"bad gzip"),
        )

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
        with pytest.raises(ModelError) as caught:
            await _call(host, client, key)
    cause = caught.value.__cause__
    assert type(cause) is (httpx.DecodingError if failure == "decode" else httpx.HTTPError)
    assert key not in str(caught.value) and key not in str(cause)
    assert caught.value.__context__ is None and cause.__context__ is None
    with pytest.raises(RuntimeError, match="request"):
        _ = cause.request
    assert not hasattr(cause, "response")


@pytest.mark.parametrize("fault", ["connection", "timeout", "certificate"])
async def test_real_ranker_transport_failure_keeps_gap_in_chat_response(fault, caplog):
    """На границе HTTPX ошибки TLS — ConnectError, а не HTTP-код с сервера."""
    _, key = _KEYS["clm.invalid"]
    transport_calls = []

    def handler(request):
        transport_calls.append(request)
        questions = json.loads(request.content)["questions"]
        if set(questions.get("pick", {}).get("criteria", ())) == {"books", "social", "other"}:
            return httpx.Response(200, json={
                "answers": {"pick": {"choice": "books", "probabilities": {"books": 0.1}}},
            })
        detail = f"synthetic echoed key: {key}"
        if fault == "timeout":
            raise httpx.ReadTimeout(detail, request=request)
        if fault == "certificate":
            detail = f"[SSL: CERTIFICATE_VERIFY_FAILED] {detail}"
            raise httpx.ConnectError(detail, request=request) from ssl.SSLCertVerificationError(
                detail
            )
        raise httpx.ConnectError(detail, request=request)

    parser = _two_rows()
    parser.jobs = [{"job_id": JOB, "source_filename": "book.xlsx", "status": "ready"}]
    model = ScriptedModel().push_text("Сведения неизвестны.").push_text("Сведения неизвестны.")
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as upstream:
        ranker = RankerClient(
            "https://clm.invalid/v1/systemone", key, "model", client=upstream,
            margins=Margins.from_settings(_config()),
        )
        app, _ = _app(parser, model, ranker=ranker)
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://agent",
        ) as client:
            response = await client.post("/v1/chat/completions", json=_payload("Какое отношение?"))

    assert transport_calls and all(r.headers["x-api-key"] == key for r in transport_calls)
    assert any("row" in json.loads(r.content)["questions"] for r in transport_calls)
    assert response.status_code == 200
    body = response.json()
    assert body["satisfactory"] is False
    assert "clm_unavailable:row_choice" in body["gaps"]
    assert "Сервис выбора недоступен" in body["choices"][0]["message"]["content"]
    assert "clm unavailable step=row_choice" in caplog.text
    assert f"error={'ReadTimeout' if fault == 'timeout' else 'ConnectError'}" in caplog.text
    assert not body["citations"]
    assert key not in caplog.text and key not in response.text


@pytest.mark.parametrize("host", ["parser.invalid", "fas.invalid"])
async def test_sse_redirect_uses_the_poll_fallback_without_sending_headers_to_other_host(host):
    requests = []

    def handler(request):
        requests.append(request)
        return httpx.Response(307, headers={"location": "https://other.invalid"})

    _, key = _KEYS[host]
    deadline = time.monotonic() + 3
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(handler), follow_redirects=True,
    ) as client:
        if host == "parser.invalid":
            parser = ParserClient(f"https://{host}", client=client, api_key=key)
            events = parser.iter_job_events("job", deadline=deadline)
        else:
            fas = FasClient(f"https://{host}", client=client, api_key=key)
            events = fas._operation_events("actor", "/v1/operations/a", deadline)
        assert [item async for item in events] == []
    assert [r.url.host for r in requests] == [host]
    assert requests[0].headers["x-api-key"] == key


async def test_clm_refusal_never_logs_a_decoded_key(caplog):
    _, key = _KEYS["clm.invalid"]
    body = '{"code":"\\u0073' + key[1:] + '"}'
    assert key not in body and json.loads(body)["code"] == key

    def handler(request):
        return httpx.Response(401, text=body)

    with caplog.at_level(logging.INFO):
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            with pytest.raises(ModelError) as caught:
                await _call("clm.invalid", client, key)
    assert key not in caplog.text
    assert key not in json.loads(caught.value.body)["code"]


async def test_key_equal_to_a_fas_problem_code_does_not_change_retries(caplog):
    key = "request_in_progress"
    attempts = 0

    def handler(request):
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            return httpx.Response(409, json={"code": key, "retryable": True})
        return httpx.Response(200, json={"analysis_id": "a"})

    with caplog.at_level(logging.INFO):
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            fas = FasClient("https://fas.invalid", client=client, api_key=key, sleep=AsyncMock())
            assert (await fas.ratios("actor", "job", ["dscr"], key="op"))["analysis_id"] == "a"
    assert attempts == 2
    assert key not in caplog.text


async def test_injected_model_client_must_have_its_own_tls_configuration():
    async with httpx.AsyncClient(transport=httpx.MockTransport(lambda r: httpx.Response(200))) as c:
        context = ssl.create_default_context(cafile=certifi.where())
        with pytest.raises(ValueError, match="supplied HTTP client"):
            OpenAIChat("https://llm.invalid", "", "model", client=c, tls_context=context)
        with pytest.raises(ValueError, match="supplied HTTP client"):
            RankerClient(
                "https://clm.invalid", "", "model", client=c,
                margins=Margins.from_settings(_config()), tls_context=context,
            )
