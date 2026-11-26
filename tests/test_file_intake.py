"""Приём файлов: вложения чата, Open WebUI, форма загрузки, ссылка в ответе «нет книг»."""

from __future__ import annotations

import base64
import json
import re
import time
from urllib.parse import parse_qs, urlsplit

import httpx
import pytest
from httpx import ASGITransport, AsyncClient

from finance_context_agent.clients.openwebui import OpenWebUIClient
from finance_context_agent.clients.parser import ParserError
from finance_context_agent.clients.registry import MemoryBookRegistry, owner_key
from finance_context_agent.session import dialog_key
from finance_context_agent.settings import Settings
from finance_context_agent.turn import run_config
from finance_context_agent.upload_link import UploadOwner, make_token, upload_url, verify_token
from tests.fakes import FakeParser, ScriptedModel
from tests.test_api import (
    JOB,
    KEY_LC,
    KEY_OWUI,
    MODEL_QUESTION,
    THREAD,
    _app,
    _assert_reached_model,
    _auth_settings,
    _bearer,
    _books_model,
    _books_question,
    _ready,
    _shelf_parser,
)

XLSX_MIME = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
BOOK = b"PK\x03\x04 workbook bytes"
NEW_JOB = "job-new"
PUBLIC = "http://agent.example"
SECRET = "link-secret"


def _settings(**extra) -> Settings:
    """Ожидание без пауз: опрос каждую миллисекунду, не дольше 30 мс."""
    extra.setdefault("intake_wait_sec", 0.03)
    extra.setdefault("intake_poll_sec", 0.001)
    return _auth_settings(**extra)


def _link_settings(**extra) -> Settings:
    return _settings(agent_public_url=PUBLIC, upload_link_secret=SECRET, **extra)


def _part(name: str, data: bytes = BOOK) -> dict:
    encoded = base64.b64encode(data).decode()
    return {
        "type": "file",
        "file": {"filename": name, "file_data": f"data:{XLSX_MIME};base64,{encoded}"},
    }


def _tag(file_id: str, name: str) -> str:
    tag = f'<file type="file" id="{file_id}" content_type="{XLSX_MIME}" name="{name}"/>'
    return f"<attached_files>\n{tag}\n</attached_files>\n\n"


def _send(client: AsyncClient, content, headers: dict[str, str], **extra):
    body = {
        "model": "finance-context-agent",
        "messages": [{"role": "user", "content": content}],
        "thread_id": THREAD,
    }
    body.update(extra)
    return client.post("/v1/chat/completions", json=body, headers=headers)


def _with_file(text: str, *parts: dict) -> list[dict]:
    return [{"type": "text", "text": text}, *parts]


def _reply(response: httpx.Response) -> str:
    return response.json()["choices"][0]["message"]["content"]


def _parser(**names: str) -> FakeParser:
    parser = FakeParser()
    _ready(parser)
    parser.upload_ids.update(names)
    return parser


async def _state(graph, client_name: str, user: str, chat: str = THREAD):
    return (await graph.aget_state(run_config(dialog_key(client_name, user, chat)))).values


# --- Файл из LibreChat ---------------------------------------------------------------------


@pytest.mark.asyncio
async def test_a_librechat_file_is_uploaded_registered_and_opened_in_the_chat() -> None:
    parser = _parser(**{"book.xlsx": NEW_JOB})
    parser.upload_status = "queued"
    parser.status_script = ["running", "succeeded"]
    registry = MemoryBookRegistry()
    model = ScriptedModel().push_text("Здравствуйте.")
    app, graph = _app(parser, model, _settings(), registry)
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://agent") as client:
        response = await _send(
            client, _with_file(MODEL_QUESTION, _part("book.xlsx")), _bearer(KEY_LC)
        )
    assert response.status_code == 200
    assert parser.uploads == [("book.xlsx", BOOK)]
    assert parser.status_calls == [NEW_JOB, NEW_JOB]
    assert await registry.jobs(owner_key("librechat", "alice")) == [NEW_JOB]
    values = await _state(graph, "librechat", "alice")
    assert values["job_id"] == NEW_JOB
    assert values["book_name"] == "book.xlsx"
    assert values["question"] == MODEL_QUESTION
    _assert_reached_model(model)


@pytest.mark.asyncio
async def test_a_file_in_the_chat_switches_the_open_book_instead_of_409() -> None:
    parser = _parser(**{"book.xlsx": NEW_JOB})
    registry = MemoryBookRegistry()
    model = ScriptedModel().push_text("Здравствуйте.").push_text("Здравствуйте.")
    app, graph = _app(parser, model, _settings(), registry)
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://agent") as client:
        first = await _send(client, MODEL_QUESTION, _bearer(KEY_LC), job_id=JOB)
        mismatch = await _send(client, MODEL_QUESTION, _bearer(KEY_LC), job_id="job-2")
        switched = await _send(
            client, _with_file(MODEL_QUESTION, _part("book.xlsx")), _bearer(KEY_LC)
        )
    assert first.status_code == 200
    assert mismatch.status_code == 409
    assert mismatch.json() == {"error": "job_mismatch"}
    assert switched.status_code == 200
    values = await _state(graph, "librechat", "alice")
    assert values["job_id"] == NEW_JOB
    assert values["book_name"] == "book.xlsx"


@pytest.mark.asyncio
async def test_a_book_that_is_not_ready_in_time_is_reported_and_stays_bound() -> None:
    parser = _parser(**{"book.xlsx": NEW_JOB})
    parser.upload_status = "queued"
    parser.status_script = ["running"]
    registry = MemoryBookRegistry()
    model = ScriptedModel()
    app, graph = _app(parser, model, _settings(), registry)
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://agent") as client:
        response = await _send(
            client, _with_file(MODEL_QUESTION, _part("book.xlsx")), _bearer(KEY_LC)
        )
    assert response.status_code == 200
    assert _reply(response) == "Книга book.xlsx собирается. Спросите о ней через минуту."
    assert response.json()["thread_id"] == THREAD
    assert model.seen == []
    assert len(parser.status_calls) >= 2
    assert await registry.jobs(owner_key("librechat", "alice")) == [NEW_JOB]
    assert (await _state(graph, "librechat", "alice"))["job_id"] == NEW_JOB


@pytest.mark.asyncio
@pytest.mark.parametrize("final", ["failed", "degraded"])
async def test_a_book_the_parser_could_not_build_is_reported(final: str) -> None:
    parser = _parser(**{"book.xlsx": NEW_JOB})
    parser.upload_status = "queued"
    parser.status_script = ["running", final]
    registry = MemoryBookRegistry()
    model = ScriptedModel()
    app, graph = _app(parser, model, _settings(), registry)
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://agent") as client:
        response = await _send(
            client, _with_file(MODEL_QUESTION, _part("book.xlsx")), _bearer(KEY_LC)
        )
    assert _reply(response) == "Парсер не смог разобрать book.xlsx."
    assert model.seen == []
    assert await registry.jobs(owner_key("librechat", "alice")) == [NEW_JOB]
    assert not (await _state(graph, "librechat", "alice")).get("job_id")


@pytest.mark.asyncio
async def test_several_files_are_registered_and_the_chat_is_not_switched() -> None:
    parser = _parser(**{"a.xlsx": "job-a", "b.xlsx": "job-b"})
    registry = MemoryBookRegistry()
    model = ScriptedModel()
    app, graph = _app(parser, model, _settings(), registry)
    content = _with_file(MODEL_QUESTION, _part("a.xlsx", b"aaa"), _part("b.xlsx", b"bbb"))
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://agent") as client:
        response = await _send(client, content, _bearer(KEY_LC))
    assert response.status_code == 200
    assert _reply(response) == "Загрузил книги: a.xlsx, b.xlsx. Какую открыть?"
    assert parser.uploads == [("a.xlsx", b"aaa"), ("b.xlsx", b"bbb")]
    assert set(await registry.jobs(owner_key("librechat", "alice"))) == {"job-a", "job-b"}
    assert not (await _state(graph, "librechat", "alice")).get("job_id")
    assert parser.status_calls == []
    assert model.seen == []


@pytest.mark.asyncio
async def test_a_parser_refusal_is_a_message_with_its_code_and_a_parser_failure_is_503() -> None:
    parser = _parser()
    registry = MemoryBookRegistry()
    app, _graph = _app(parser, ScriptedModel(), _settings(), registry)
    content = _with_file(MODEL_QUESTION, _part("book.xlsx"))
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://agent") as client:
        parser.upload_error = ParserError(413, "file_too_large")
        refused = await _send(client, content, _bearer(KEY_LC))
        parser.upload_error = ParserError(503, "queue_down")
        down = await _send(client, content, _bearer(KEY_LC))
    assert refused.status_code == 200
    assert _reply(refused) == "Парсер не принял файл book.xlsx: file_too_large."
    assert down.status_code == 503
    assert down.json() == {"error": "upstream_unavailable"}
    assert await registry.jobs(owner_key("librechat", "alice")) == []


@pytest.mark.asyncio
async def test_broken_inline_data_is_a_message_not_a_500() -> None:
    parser = _parser()
    app, _graph = _app(parser, ScriptedModel(), _settings(), MemoryBookRegistry())
    broken = {"type": "file", "file": {"filename": "a.xlsx", "file_data": "data:x;base64,!!!"}}
    plain = {"type": "file", "file": {"filename": "a.xlsx", "file_data": "UEsDBA=="}}
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://agent") as client:
        bad_base64 = await _send(client, _with_file(MODEL_QUESTION, broken), _bearer(KEY_LC))
        no_data_url = await _send(client, _with_file(MODEL_QUESTION, plain), _bearer(KEY_LC))
    assert _reply(bad_base64) == "Не удалось прочитать файл a.xlsx: неверный base64."
    assert _reply(no_data_url) == "Не удалось прочитать файл a.xlsx: нет данных base64."
    assert parser.uploads == []


@pytest.mark.asyncio
async def test_other_attachments_are_skipped_and_the_question_goes_on() -> None:
    parser = _parser()
    model = ScriptedModel().push_text("Здравствуйте.")
    app, _graph = _app(parser, model, _settings(), MemoryBookRegistry())
    pdf = _part("report.pdf")
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://agent") as client:
        response = await _send(
            client, _with_file(MODEL_QUESTION, pdf), _bearer(KEY_LC), job_id=JOB
        )
    assert response.status_code == 200
    assert parser.uploads == []
    _assert_reached_model(model)


@pytest.mark.asyncio
async def test_a_file_reply_streams_like_any_other() -> None:
    parser = _parser(**{"a.xlsx": "job-a", "b.xlsx": "job-b"})
    app, _graph = _app(parser, ScriptedModel(), _settings(), MemoryBookRegistry())
    content = _with_file(MODEL_QUESTION, _part("a.xlsx"), _part("b.xlsx"))
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://agent") as client:
        response = await _send(client, content, _bearer(KEY_LC), stream=True)
    frames = [
        json.loads(line.removeprefix("data: "))
        for line in response.text.splitlines()
        if line.startswith("data: ") and line != "data: [DONE]"
    ]
    assert frames[0]["choices"][0]["delta"]["content"] == (
        "Загрузил книги: a.xlsx, b.xlsx. Какую открыть?"
    )
    assert response.text.rstrip().endswith("data: [DONE]")


# --- Файл из Open WebUI --------------------------------------------------------------------


class _OpenWebUI:
    """Open WebUI на httpx.MockTransport: владелец файла и его содержимое."""

    def __init__(self, files: dict[str, tuple[str, bytes]]) -> None:
        self.files = files
        self.calls: list[httpx.Request] = []
        self.status: int | None = None

    def handler(self, request: httpx.Request) -> httpx.Response:
        self.calls.append(request)
        if self.status is not None:
            return httpx.Response(self.status, json={"detail": "x"})
        match = re.fullmatch(r"/api/v1/files/([^/]+)(/content)?", request.url.path)
        found = self.files.get(match.group(1)) if match else None
        if match is None or found is None:
            return httpx.Response(404, json={"detail": "Not found"})
        owner, data = found
        if match.group(2):
            return httpx.Response(200, content=data)
        return httpx.Response(200, json={"id": match.group(1), "user_id": owner})

    def client(self) -> OpenWebUIClient:
        http = httpx.AsyncClient(transport=httpx.MockTransport(self.handler))
        return OpenWebUIClient("http://owui", "service-key", client=http)

    def paths(self) -> list[str]:
        return [request.url.path for request in self.calls]


def _owui_settings(**extra) -> Settings:
    return _settings(openwebui_base_url="http://owui", openwebui_api_key="service-key", **extra)


@pytest.mark.asyncio
async def test_an_open_webui_file_of_the_user_is_downloaded_and_opened() -> None:
    owui = _OpenWebUI({"f-1": ("alice", BOOK)})
    parser = _parser(**{"book.xlsx": NEW_JOB})
    registry = MemoryBookRegistry()
    model = ScriptedModel().push_text("Здравствуйте.")
    app, graph = _app(parser, model, _owui_settings(), registry, owui.client())
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://agent") as client:
        response = await _send(client, _tag("f-1", "book.xlsx") + MODEL_QUESTION, _bearer(KEY_OWUI))
    assert response.status_code == 200
    assert owui.paths() == ["/api/v1/files/f-1", "/api/v1/files/f-1/content"]
    assert all(r.headers["authorization"] == "Bearer service-key" for r in owui.calls)
    assert parser.uploads == [("book.xlsx", BOOK)]
    assert await registry.jobs(owner_key("openwebui", "alice")) == [NEW_JOB]
    values = await _state(graph, "openwebui", "alice")
    assert values["job_id"] == NEW_JOB
    # Тега в вопросе нет.
    assert values["question"] == MODEL_QUESTION
    _assert_reached_model(model)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("files", "status"),
    [
        pytest.param({"f-1": ("bob", BOOK)}, None, id="foreign-owner"),
        pytest.param({}, None, id="missing"),
        pytest.param({"f-1": ("alice", BOOK)}, 403, id="forbidden"),
    ],
)
async def test_an_open_webui_file_that_is_not_the_users_is_not_downloaded(
    files: dict[str, tuple[str, bytes]], status: int | None
) -> None:
    owui = _OpenWebUI(files)
    owui.status = status
    parser = _parser()
    registry = MemoryBookRegistry()
    app, _graph = _app(parser, ScriptedModel(), _owui_settings(), registry, owui.client())
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://agent") as client:
        response = await _send(client, _tag("f-1", "book.xlsx") + MODEL_QUESTION, _bearer(KEY_OWUI))
    assert response.status_code == 200
    assert _reply(response) == (
        "Не могу получить файл book.xlsx: он не найден или принадлежит другому пользователю."
    )
    assert "/api/v1/files/f-1/content" not in owui.paths()
    assert parser.uploads == []
    assert await registry.jobs(owner_key("openwebui", "alice")) == []


@pytest.mark.asyncio
async def test_an_open_webui_server_failure_is_503() -> None:
    owui = _OpenWebUI({})
    owui.status = 502
    app, _graph = _app(
        _parser(), ScriptedModel(), _owui_settings(), MemoryBookRegistry(), owui.client()
    )
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://agent") as client:
        response = await _send(client, _tag("f-1", "book.xlsx") + MODEL_QUESTION, _bearer(KEY_OWUI))
    assert response.status_code == 503
    assert response.json() == {"error": "upstream_unavailable"}


@pytest.mark.asyncio
async def test_open_webui_not_configured_is_a_message() -> None:
    parser = _parser()
    # Клиент есть, но адрес и ключ пустые, как в настройках по умолчанию.
    unset = OpenWebUIClient("", "")
    app, _graph = _app(parser, ScriptedModel(), _settings(), MemoryBookRegistry(), unset)
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://agent") as client:
        response = await _send(client, _tag("f-1", "book.xlsx") + MODEL_QUESTION, _bearer(KEY_OWUI))
    assert _reply(response) == (
        "Не могу получить файл book.xlsx из Open WebUI: приём файлов не настроен."
    )
    assert parser.uploads == []


@pytest.mark.asyncio
async def test_the_open_webui_tag_is_not_parsed_for_another_client() -> None:
    owui = _OpenWebUI({"f-1": ("alice", BOOK)})
    parser = _parser()
    model = ScriptedModel().push_text("Здравствуйте.")
    app, graph = _app(parser, model, _owui_settings(), MemoryBookRegistry(), owui.client())
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://agent") as client:
        response = await _send(
            client, _tag("f-1", "book.xlsx") + MODEL_QUESTION, _bearer(KEY_LC), job_id=JOB
        )
    assert response.status_code == 200
    assert owui.calls == []
    assert parser.uploads == []
    assert (await _state(graph, "librechat", "alice"))["question"] == MODEL_QUESTION
    _assert_reached_model(model)


@pytest.mark.asyncio
async def test_the_open_webui_tag_is_parsed_for_the_local_client_without_auth() -> None:
    owui = _OpenWebUI({"f-1": ("alice", BOOK)})
    parser = _parser(**{"book.xlsx": NEW_JOB})
    model = ScriptedModel().push_text("Здравствуйте.")
    settings = _owui_settings(auth_disabled=True)
    app, graph = _app(parser, model, settings, MemoryBookRegistry(), owui.client())
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://agent") as client:
        response = await _send(
            client, _tag("f-1", "book.xlsx") + MODEL_QUESTION, {"X-User-Id": "alice"}
        )
    assert response.status_code == 200
    assert parser.uploads == [("book.xlsx", BOOK)]
    assert (await _state(graph, "local", "alice"))["job_id"] == NEW_JOB


# --- Форма загрузки и ссылка ---------------------------------------------------------------


def _token(settings: Settings, client: str = "openwebui", user: str = "alice", **kw) -> str:
    return make_token(settings, client, user, **kw)


@pytest.mark.asyncio
async def test_the_form_is_not_found_without_settings() -> None:
    for extra in ({}, {"agent_public_url": PUBLIC}, {"upload_link_secret": SECRET}):
        settings = _settings(**extra)
        app, _graph = _app(_parser(), ScriptedModel(), settings, MemoryBookRegistry())
        async with AsyncClient(
            transport=ASGITransport(app=app), base_url="http://agent"
        ) as client:
            shown = await client.get("/upload", params={"token": "x"})
            posted = await client.post(
                "/upload", data={"token": "x"}, files={"file": ("b.xlsx", BOOK)}
            )
        assert shown.status_code == posted.status_code == 404


@pytest.mark.asyncio
async def test_the_form_takes_a_book_for_the_owner_in_the_token_without_a_client_key() -> None:
    settings = _link_settings()
    parser = _parser(**{"book.xlsx": NEW_JOB})
    registry = MemoryBookRegistry()
    app, _graph = _app(parser, ScriptedModel(), settings, registry)
    token = _token(settings)
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://agent") as client:
        shown = await client.get("/upload", params={"token": token})
        posted = await client.post(
            "/upload", data={"token": token}, files={"file": ("book.xlsx", BOOK)}
        )
    assert shown.status_code == 200
    assert shown.headers["content-type"].startswith("text/html")
    assert 'type="file"' in shown.text
    assert "<script" not in shown.text and "<link" not in shown.text
    assert f'value="{token}"' in shown.text
    assert posted.status_code == 200
    assert "Книга book.xlsx принята. Вернитесь в чат и спросите о ней." in posted.text
    assert parser.uploads == [("book.xlsx", BOOK)]
    assert await registry.jobs(owner_key("openwebui", "alice")) == [NEW_JOB]


@pytest.mark.asyncio
async def test_an_expired_or_forged_token_is_403_and_uploads_nothing() -> None:
    settings = _link_settings()
    parser = _parser()
    registry = MemoryBookRegistry()
    app, _graph = _app(parser, ScriptedModel(), settings, registry)
    good = _token(settings)
    payload, _dot, signature = good.partition(".")
    other = Settings(_env_file=None, agent_public_url=PUBLIC, upload_link_secret="other")
    bad_tokens = {
        "expired": _token(settings, now=time.time() - 7200),
        "signed-with-another-secret": _token(other),
        "tampered-signature": f"{payload}.{'0' * len(signature)}",
        "tampered-payload": f"{payload[:-2]}AA.{signature}",
        "garbage": "not-a-token",
        "empty": "",
    }
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://agent") as client:
        for name, token in bad_tokens.items():
            shown = await client.get("/upload", params={"token": token})
            posted = await client.post(
                "/upload", data={"token": token}, files={"file": ("book.xlsx", BOOK)}
            )
            assert shown.status_code == 403, name
            assert posted.status_code == 403, name
    assert parser.uploads == []
    assert await registry.jobs(owner_key("openwebui", "alice")) == []


@pytest.mark.asyncio
async def test_the_form_reports_a_parser_refusal_and_failure() -> None:
    settings = _link_settings()
    parser = _parser()
    registry = MemoryBookRegistry()
    app, _graph = _app(parser, ScriptedModel(), settings, registry)
    token = _token(settings)
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://agent") as client:
        parser.upload_error = ParserError(400, "unsupported_media_type")
        refused = await client.post(
            "/upload", data={"token": token}, files={"file": ("a.txt", b"x")}
        )
        parser.upload_error = ParserError(503, "down")
        down = await client.post(
            "/upload", data={"token": token}, files={"file": ("a.xlsx", BOOK)}
        )
    assert refused.status_code == 400
    assert "unsupported_media_type" in refused.text
    assert down.status_code == 503
    assert await registry.jobs(owner_key("openwebui", "alice")) == []


def test_a_token_roundtrips_and_names_its_owner() -> None:
    settings = Settings(_env_file=None, agent_public_url=PUBLIC, upload_link_secret=SECRET)
    token = make_token(settings, "librechat", "u-1")
    assert verify_token(settings, token) == UploadOwner("librechat", "u-1")
    ttl = settings.upload_link_ttl_minutes * 60
    assert verify_token(settings, token, now=time.time() + ttl - 5) is not None
    assert verify_token(settings, token, now=time.time() + ttl + 5) is None
    assert upload_url(Settings(_env_file=None), "librechat", "u-1") == ""


def _token_of(url: str) -> str:
    return parse_qs(urlsplit(url).query)["token"][0]


@pytest.mark.asyncio
async def test_an_empty_shelf_offers_the_upload_link_when_it_is_configured() -> None:
    settings = _link_settings()
    app, _graph = _app(_shelf_parser(), _books_model(1), settings, MemoryBookRegistry())
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://agent") as client:
        response = await _books_question(client, _bearer(KEY_OWUI, user="carol"))
    text = _reply(response)
    prefix = "У вас пока нет книг. Прикрепите файл Excel к сообщению или загрузите его по ссылке: "
    assert text.startswith(prefix)
    url = text.removeprefix(prefix)
    assert url.startswith(f"{PUBLIC}/upload?token=")
    assert verify_token(settings, _token_of(url)) == UploadOwner("openwebui", "carol")


@pytest.mark.asyncio
async def test_a_file_that_cannot_be_taken_from_the_chat_offers_the_link() -> None:
    settings = _link_settings()
    app, _graph = _app(_parser(), ScriptedModel(), settings, MemoryBookRegistry(), None)
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://agent") as client:
        response = await _send(client, _tag("f-1", "book.xlsx") + MODEL_QUESTION, _bearer(KEY_OWUI))
    text = _reply(response)
    head = "Не могу получить файл book.xlsx из Open WebUI: приём файлов не настроен."
    assert text.startswith(head + " Загрузите файл по ссылке: ")
    url = text.removeprefix(head + " Загрузите файл по ссылке: ")
    assert verify_token(settings, _token_of(url)) == UploadOwner("openwebui", "alice")


# --- Файл без текста -----------------------------------------------------------------------

LOADED = "Книга book.xlsx загружена, но вопроса в сообщении нет. Напишите, что хотите узнать."


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "content",
    [
        pytest.param([_part("book.xlsx")], id="librechat-file-only"),
        pytest.param([{"type": "text", "text": ""}, _part("book.xlsx")], id="empty-text-part"),
    ],
)
async def test_a_librechat_file_without_text_is_accepted_and_the_model_is_not_called(
    content: list[dict],
) -> None:
    parser = _parser(**{"book.xlsx": NEW_JOB})
    registry = MemoryBookRegistry()
    model = ScriptedModel()
    app, graph = _app(parser, model, _settings(), registry)
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://agent") as client:
        response = await _send(client, content, _bearer(KEY_LC))
    assert response.status_code == 200
    assert _reply(response) == LOADED
    assert model.seen == []
    assert await registry.jobs(owner_key("librechat", "alice")) == [NEW_JOB]
    assert (await _state(graph, "librechat", "alice"))["job_id"] == NEW_JOB


@pytest.mark.asyncio
async def test_an_open_webui_file_without_text_is_accepted_and_the_model_is_not_called() -> None:
    owui = _OpenWebUI({"f-1": ("alice", BOOK)})
    parser = _parser(**{"book.xlsx": NEW_JOB})
    model = ScriptedModel()
    app, _graph = _app(parser, model, _owui_settings(), MemoryBookRegistry(), owui.client())
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://agent") as client:
        response = await _send(client, _tag("f-1", "book.xlsx"), _bearer(KEY_OWUI))
    assert response.status_code == 200
    assert _reply(response) == LOADED
    assert model.seen == []
    assert parser.uploads == [("book.xlsx", BOOK)]


@pytest.mark.asyncio
async def test_a_file_without_text_gets_the_usual_texts_for_other_outcomes() -> None:
    parser = _parser(**{"a.xlsx": "job-a", "b.xlsx": "job-b"})
    app, _graph = _app(parser, ScriptedModel(), _settings(), MemoryBookRegistry())
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://agent") as client:
        many = await _send(client, [_part("a.xlsx"), _part("b.xlsx")], _bearer(KEY_LC))
        parser.upload_status = "queued"
        parser.status_script = ["failed"]
        failed = await _send(client, [_part("a.xlsx")], _bearer(KEY_LC), thread_id="t2")
    assert _reply(many) == "Загрузил книги: a.xlsx, b.xlsx. Какую открыть?"
    assert _reply(failed) == "Парсер не смог разобрать a.xlsx."


@pytest.mark.asyncio
async def test_an_empty_message_without_a_usable_file_is_still_400() -> None:
    app, _graph = _app(_parser(), ScriptedModel(), _owui_settings(), MemoryBookRegistry())
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://agent") as client:
        empty = await _send(client, "", _bearer(KEY_LC))
        pdf = await _send(client, [_part("report.pdf")], _bearer(KEY_LC))
        # Тег Open WebUI не разбирается у LibreChat, значит и файла нет.
        foreign_tag = await _send(client, _tag("f-1", "book.xlsx"), _bearer(KEY_LC))
    for response in (empty, pdf, foreign_tag):
        assert response.status_code == 400
        assert response.json() == {"error": "user_message_required"}
