"""Приём файлов: вложения чата, Open WebUI, форма загрузки, ссылка в ответе «нет книг»."""

from __future__ import annotations

import asyncio
import base64
import json
import logging
import re
import time
from types import SimpleNamespace
from typing import Any

import httpx
import pytest
from httpx import ASGITransport, AsyncClient

from finance_context_agent.api.routes import chat as chat_routes
from finance_context_agent.clients.openwebui import OpenWebUIClient
from finance_context_agent.clients.parser import ParserError
from finance_context_agent.clients.registry import MemoryBookRegistry, owner_key
from finance_context_agent.session import dialog_key
from finance_context_agent.settings import Settings
from finance_context_agent.turn import run_config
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
    _ready,
)

XLSX_MIME = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
BOOK = b"PK\x03\x04 workbook bytes"
NEW_JOB = "job-new"


@pytest.fixture(autouse=True)
def _virtual_intake_clock(monkeypatch: pytest.MonkeyPatch) -> None:
    """Ожидание сборки книги идёт по виртуальным часам, а не по реальным.

    Срок ``intake_wait_sec`` (30 мс) в реальном времени на нагруженной машине выходил раньше
    опросов, и книга со сценарием статусов оказывалась «не готова». Теперь ``sleep`` двигает
    часы на свой срок, и число опросов до срока не зависит от скорости машины.
    """
    now = 0.0

    async def sleep(delay: float) -> None:
        nonlocal now
        now += delay
        await asyncio.sleep(0)

    monkeypatch.setattr(chat_routes, "time", SimpleNamespace(monotonic=lambda: now, time=time.time))
    patched = SimpleNamespace(**{**vars(asyncio), "sleep": sleep})
    monkeypatch.setattr(chat_routes, "asyncio", patched)


def _settings(**extra) -> Settings:
    """Короткое окно с запасом на разрешение системного таймера Windows."""
    extra.setdefault("intake_wait_sec", 0.12)
    extra.setdefault("intake_poll_sec", 0.001)
    extra.setdefault("op_wait_sec", extra["intake_wait_sec"])
    return _auth_settings(**extra)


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
async def test_a_book_that_is_not_ready_in_time_is_reported_and_is_not_bound_to_the_chat() -> None:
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
    assert _reply(response) == (
        "ещё считаю: читаю файл, только что. Книга book.xlsx."
    )
    assert response.json()["thread_id"] == THREAD
    assert model.seen == []
    assert len(parser.status_calls) >= 2
    assert await registry.jobs(owner_key("librechat", "alice")) == [NEW_JOB]
    assert not (await _state(graph, "librechat", "alice")).get("job_id")


def _old_book_and_a_slow_new_one() -> tuple[FakeParser, MemoryBookRegistry]:
    """Готовая old.xlsx (JOB) в реестре владельца и new.xlsx, которая не успела собраться."""
    parser = _parser(**{"new.xlsx": NEW_JOB})
    parser.jobs = [
        {"job_id": JOB, "source_filename": "old.xlsx"},
        {"job_id": NEW_JOB, "source_filename": "new.xlsx", "status": "running"},
    ]
    parser.upload_status = "queued"
    parser.status_script = ["running"]
    registry = MemoryBookRegistry({owner_key("librechat", "alice"): [JOB]})
    return parser, registry


@pytest.mark.asyncio
async def test_a_ready_book_can_be_named_after_a_file_that_did_not_finish() -> None:
    parser, registry = _old_book_and_a_slow_new_one()
    model = ScriptedModel().push_text("DSCR в 2030 равен 1.25.")
    app, graph = _app(parser, model, _settings(), registry)
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://agent") as client:
        first = await _send(client, _with_file(MODEL_QUESTION, _part("new.xlsx")), _bearer(KEY_LC))
        second = await _send(client, "Какой DSCR в old.xlsx", _bearer(KEY_LC))
    assert _reply(first) == (
        "ещё считаю: читаю файл, только что. Книга new.xlsx."
    )
    assert _reply(second) != "Книга ещё собирается."
    values = await _state(graph, "librechat", "alice")
    assert values["job_id"] == JOB
    assert values["book_name"] == "old.xlsx"


@pytest.mark.asyncio
async def test_a_book_that_is_still_building_is_reported_when_it_is_named_later() -> None:
    parser, registry = _old_book_and_a_slow_new_one()
    model = ScriptedModel()
    app, graph = _app(parser, model, _settings(), registry)
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://agent") as client:
        await _send(client, _with_file(MODEL_QUESTION, _part("new.xlsx")), _bearer(KEY_LC))
        second = await _send(client, "Какой DSCR в new.xlsx", _bearer(KEY_LC))
    assert "Книга ещё собирается." in _reply(second)
    assert "ещё считаю" in _reply(second)
    assert model.seen == []
    assert not (await _state(graph, "librechat", "alice")).get("job_id")


@pytest.mark.asyncio
async def test_a_book_with_an_xlsm_name_is_opened_by_name_among_several_files() -> None:
    parser = _parser(**{"a.xlsm": "job-a", "b.xlsx": "job-b"})
    parser.jobs = [
        {"job_id": "job-a", "source_filename": "a.xlsm"},
        {"job_id": "job-b", "source_filename": "b.xlsx"},
    ]
    parser.upload_status = "queued"
    parser.status_scripts = {"job-a": ["succeeded"], "job-b": ["succeeded"]}
    parser.summary = {"marker": "passport", "coverage": {"mapped": 1}}
    registry = MemoryBookRegistry()
    model = ScriptedModel().push_text("Саммари книги.")
    app, graph = _app(parser, model, _settings(), registry)
    content = _with_file(MODEL_QUESTION, _part("a.xlsm"), _part("b.xlsx"))
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://agent") as client:
        first = await _send(client, content, _bearer(KEY_LC))
        await _send(client, "саммари a.xlsm", _bearer(KEY_LC))
    assert _reply(first) == "Загрузил книги: a.xlsm, b.xlsx. Какую открыть?"
    values = await _state(graph, "librechat", "alice")
    assert values["job_id"] == "job-a"
    assert values["book_name"] == "a.xlsm"


@pytest.mark.asyncio
async def test_a_file_only_first_message_does_not_change_the_derived_chat_id() -> None:
    parser = _parser(**{"book.xlsx": NEW_JOB})
    model = ScriptedModel().push_text("Здравствуйте.")
    app, graph = _app(parser, model, _settings(), MemoryBookRegistry())
    headers = _bearer(KEY_LC)
    file_only = [_part("book.xlsx")]
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://agent") as client:
        first = await client.post(
            "/v1/chat/completions",
            json={"messages": [{"role": "user", "content": file_only}]},
            headers=headers,
        )
        again = await client.post(
            "/v1/chat/completions",
            json={
                "messages": [
                    {"role": "user", "content": file_only},
                    {"role": "assistant", "content": LOADED},
                    {"role": "user", "content": MODEL_QUESTION},
                ]
            },
            headers=headers,
        )
    assert first.status_code == again.status_code == 200
    chat = first.json()["thread_id"]
    assert again.json()["thread_id"] == chat
    values = await _state(graph, "librechat", "alice", chat)
    assert values["job_id"] == NEW_JOB


@pytest.mark.asyncio
@pytest.mark.parametrize("final", ["failed"])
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
    parser.upload_status = "queued"
    parser.status_scripts = {"job-a": ["running", "succeeded"], "job-b": ["succeeded"]}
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
    assert {"job-a", "job-b"} <= set(parser.status_calls)
    assert model.seen == []


@pytest.mark.asyncio
async def test_several_files_with_a_mixed_outcome_get_a_line_per_file() -> None:
    parser = _parser(**{"a.xlsx": "job-a", "b.xlsx": "job-b", "c.xlsx": "job-c"})
    parser.upload_status = "queued"
    parser.status_scripts = {
        "job-a": ["succeeded"],
        "job-b": ["running"],
        "job-c": ["failed"],
    }
    app, _graph = _app(parser, ScriptedModel(), _settings(), MemoryBookRegistry())
    content = _with_file(
        MODEL_QUESTION, _part("a.xlsx"), _part("b.xlsx"), _part("c.xlsx")
    )
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://agent") as client:
        response = await _send(client, content, _bearer(KEY_LC))
    assert _reply(response).split("\n") == [
        "Загрузил книгу a.xlsx. Чтобы открыть её, напишите её имя.",
        "ещё считаю: читаю файл, только что. Книга b.xlsx.",
        "Парсер не смог разобрать c.xlsx.",
    ]


@pytest.mark.asyncio
async def test_several_files_keep_a_warning_for_each_damaged_book() -> None:
    parser = _parser(**{"a.xlsx": "job-a", "b.xlsx": "job-b", "c.xlsx": "job-c"})
    parser.upload_status = "queued"
    parser.status_scripts = {
        "job-a": ["succeeded"],
        "job-b": ["degraded"],
        "job-c": ["needs_input"],
    }
    app, _graph = _app(parser, ScriptedModel(), _settings(), MemoryBookRegistry())
    content = _with_file("", _part("a.xlsx"), _part("b.xlsx"), _part("c.xlsx"))
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://agent") as client:
        response = await _send(client, content, _bearer(KEY_LC))
    assert response.status_code == 200
    codes = [item.get("code") for item in response.json()["warnings"]]
    assert codes == ["degraded", "needs_input"]
    assert "Парсер не смог разобрать" not in _reply(response)


@pytest.mark.asyncio
async def test_several_files_are_awaited_in_parallel() -> None:
    parser = _parser(**{"a.xlsx": "job-a", "b.xlsx": "job-b"})
    parser.upload_status = "queued"
    parser.status_scripts = {"job-a": ["running"], "job-b": ["running"]}
    settings = _settings(intake_wait_sec=0.2, intake_poll_sec=0.01)
    app, _graph = _app(parser, ScriptedModel(), settings, MemoryBookRegistry())
    content = _with_file(MODEL_QUESTION, _part("a.xlsx"), _part("b.xlsx"))
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://agent") as client:
        started = time.monotonic()
        response = await _send(client, content, _bearer(KEY_LC))
        elapsed = time.monotonic() - started
    assert _reply(response).split("\n") == [
        "ещё считаю: читаю файл, только что. Книга a.xlsx.",
        "ещё считаю: читаю файл, только что. Книга b.xlsx.",
    ]
    assert elapsed < 0.35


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
async def test_an_open_webui_file_is_downloaded_and_opened_whoever_uploaded_it() -> None:
    owui = _OpenWebUI({"f-1": ("bob", BOOK)})
    parser = _parser(**{"book.xlsx": NEW_JOB})
    registry = MemoryBookRegistry()
    model = ScriptedModel().push_text("Здравствуйте.")
    app, graph = _app(parser, model, _owui_settings(), registry, owui.client())
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://agent") as client:
        response = await _send(client, _tag("f-1", "book.xlsx") + MODEL_QUESTION, _bearer(KEY_OWUI))
    assert response.status_code == 200
    assert owui.paths() == ["/api/v1/files/f-1/content"]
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
        pytest.param({}, None, id="missing"),
        pytest.param({"f-1": ("alice", BOOK)}, 403, id="forbidden"),
    ],
)
async def test_an_unavailable_open_webui_file_is_a_message(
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
        "Не могу получить файл book.xlsx: он не найден или недоступен."
    )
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


# --- Файл без текста -----------------------------------------------------------------------

LOADED = "Книга book.xlsx загружена. Что хотите узнать?"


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


# --- Прерванный ход ------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_a_file_discards_an_interrupted_turn_and_opens_the_new_book() -> None:
    parser = _parser(**{"book.xlsx": NEW_JOB})
    model = ScriptedModel().fail().push_text("Здравствуйте.")
    app, graph = _app(parser, model, _settings(), MemoryBookRegistry())
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://agent") as client:
        failed = await _send(client, MODEL_QUESTION, _bearer(KEY_LC), job_id=JOB)
        stuck = await graph.aget_state(run_config(dialog_key("librechat", "alice", THREAD)))
        assert failed.status_code == 503
        assert stuck.next, "ход должен остаться прерванным"
        answered = await _send(
            client, _with_file(MODEL_QUESTION, _part("book.xlsx")), _bearer(KEY_LC)
        )
    assert answered.status_code == 200
    values = await _state(graph, "librechat", "alice")
    assert values["job_id"] == NEW_JOB
    assert values["book_name"] == "book.xlsx"
    assert values["question"] == MODEL_QUESTION
    _assert_reached_model(model, calls=2)


@pytest.mark.asyncio
async def test_an_explicit_job_id_still_gets_409_after_an_interrupted_turn() -> None:
    parser = _parser()
    model = ScriptedModel().fail()
    app, _graph = _app(parser, model, _settings(), MemoryBookRegistry())
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://agent") as client:
        await _send(client, MODEL_QUESTION, _bearer(KEY_LC), job_id=JOB)
        other = await _send(client, MODEL_QUESTION, _bearer(KEY_LC), job_id="job-2")
    assert other.status_code == 409


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("node", "job_id", "kept"),
    [
        ("ask_user", NEW_JOB, True),  # клиент приложил ту же книгу к ответу на меню
        ("ask_user", "other", False),  # новая книга: старый вопрос больше не к месту
        ("agent", NEW_JOB, False),  # ход оборвался, а не ждёт человека
    ],
)
async def test_the_same_book_again_keeps_only_the_question_that_waits_for_an_answer(
    node: str, job_id: str, kept: bool
) -> None:
    updates: list[dict[str, Any]] = []

    class Graph:
        async def aget_state(self, config: dict[str, Any]) -> SimpleNamespace:
            return SimpleNamespace(values={"job_id": NEW_JOB}, next=(node,))

        async def aupdate_state(self, config: Any, values: dict[str, Any], **_: Any) -> None:
            updates.append(values)

    await chat_routes._bind_book(Graph(), {}, job_id, "book.xlsx")
    assert (updates == []) is kept


@pytest.mark.asyncio
async def test_a_file_without_text_after_an_interrupted_turn_leaves_no_pending_node() -> None:
    parser = _parser(**{"book.xlsx": NEW_JOB})
    model = ScriptedModel().fail()
    app, graph = _app(parser, model, _settings(), MemoryBookRegistry())
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://agent") as client:
        await _send(client, MODEL_QUESTION, _bearer(KEY_LC), job_id=JOB)
        response = await _send(client, [_part("book.xlsx")], _bearer(KEY_LC))
    assert _reply(response) == LOADED
    snapshot = await graph.aget_state(run_config(dialog_key("librechat", "alice", THREAD)))
    assert snapshot.next == ()
    assert snapshot.values["job_id"] == NEW_JOB


# --- Логи приёма ---------------------------------------------------------------------------


def _log_lines(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [record.getMessage() for record in caplog.records]


@pytest.mark.asyncio
async def test_the_log_names_an_open_webui_file_that_was_not_found(
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.INFO, logger="finance_context_agent")
    owui = _OpenWebUI({})
    app, _graph = _app(
        _parser(), ScriptedModel(), _owui_settings(), MemoryBookRegistry(), owui.client()
    )
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://agent") as client:
        await _send(client, _tag("f-1", "book.xlsx") + MODEL_QUESTION, _bearer(KEY_OWUI))
    lines = _log_lines(caplog)
    assert "intake attachments found client=openwebui user=alice count=1" in lines
    assert "intake attachment name='book.xlsx' source=openwebui file_id=f-1" in lines
    assert "openwebui file content file_id=f-1 status=404" in lines
    assert "intake reply without graph kind=problem job_id=None gaps=2 gap_kinds=intake" in lines


@pytest.mark.asyncio
async def test_the_log_has_the_job_id_the_final_status_and_the_binding(
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.INFO, logger="finance_context_agent")
    parser = _parser(**{"book.xlsx": NEW_JOB})
    parser.upload_status = "queued"
    parser.status_script = ["running", "succeeded"]
    model = ScriptedModel().push_text("Здравствуйте.")
    app, _graph = _app(parser, model, _settings(), MemoryBookRegistry())
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://agent") as client:
        await _send(client, _with_file(MODEL_QUESTION, _part("book.xlsx")), _bearer(KEY_LC))
    lines = _log_lines(caplog)
    assert f"intake attachment name='book.xlsx' source=inline size={len(BOOK)}" in lines
    waited = [line for line in lines if line.startswith("intake wait ")]
    assert len(waited) == 1
    assert f"job_id={NEW_JOB} polls=2 status=succeeded seconds=" in waited[0]
    assert f"intake bind job_id - -> {NEW_JOB} dropped_pending=[]" in lines


@pytest.mark.asyncio
async def test_skipped_attachments_are_logged_with_the_reason(
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.INFO, logger="finance_context_agent")
    app, _graph = _app(_parser(), ScriptedModel().push_text("Здравствуйте."), _settings(),
                       MemoryBookRegistry())
    broken = {"type": "file", "file": {"filename": "a.xlsx", "file_data": "data:x;base64,!!!"}}
    text = _tag("f-1", "book.xlsx") + _tag("../x", "bad.xlsx") + _tag("f-2", "scan.pdf")
    content = [{"type": "text", "text": text + MODEL_QUESTION}, _part("r.pdf"), broken]
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://agent") as client:
        await _send(client, content, _bearer(KEY_LC), job_id=JOB)
    lines = _log_lines(caplog)
    assert any("reason=openwebui_tag_from_other_client" in line for line in lines)
    assert "intake tag skipped reason=not_excel name='scan.pdf'" in lines
    assert "intake tag skipped reason=bad_file_id name='bad.xlsx'" in lines
    assert "intake inline file skipped reason=not_excel name='r.pdf'" in lines
    assert "intake inline file unreadable reason=bad_base64 name='a.xlsx'" in lines


@pytest.mark.asyncio
async def test_the_log_never_holds_file_bytes_base64_or_keys(
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.DEBUG)
    secret = b"SECRET-CELL-CONTENT-0123456789"
    encoded = base64.b64encode(secret).decode()
    owui = _OpenWebUI({"f-1": ("alice", secret)})
    parser = _parser(**{"a.xlsx": "job-a", "book.xlsx": NEW_JOB})
    model = ScriptedModel().push_text("Здравствуйте.").push_text("Здравствуйте.")
    app, _graph = _app(parser, model, _owui_settings(), MemoryBookRegistry(), owui.client())
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://agent") as client:
        await _send(client, _with_file(MODEL_QUESTION, _part("a.xlsx", secret)), _bearer(KEY_LC))
        await _send(
            client, _tag("f-1", "book.xlsx") + MODEL_QUESTION, _bearer(KEY_OWUI), thread_id="t2"
        )
    text = caplog.text
    assert "intake attachments found" in text
    for forbidden in (
        encoded,
        secret.decode(),
        encoded[:12],
        "service-key",
        KEY_OWUI,
        KEY_LC,
        "Bearer",
    ):
        assert forbidden not in text, forbidden


RAG_BLOCK = (
    "### Task:\nRespond to the user query using the provided context.\n"
    '<context>\n<source id="1" name="book.xlsx" resource-type="file">Лист1 Выручка 100</source>\n'
    "</context>\n"
)


@pytest.mark.asyncio
async def test_the_log_shows_the_question_size_and_a_rag_block_from_the_client(
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.INFO, logger="finance_context_agent")
    model = ScriptedModel().push_text("Здравствуйте.")
    app, _graph = _app(_parser(), model, _settings(), MemoryBookRegistry())
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://agent") as client:
        await _send(client, RAG_BLOCK + MODEL_QUESTION, _bearer(KEY_LC))
    [line] = [item for item in _log_lines(caplog) if item.startswith("chat question ")]
    assert "client=librechat user=alice" in line
    assert f"chars={len(RAG_BLOCK + MODEL_QUESTION)}" in line
    assert "context_block=True sources=1 attached_files=False" in line
    assert "preview='### Task:" in line
    # Превью короткое: весь текст источника в лог не уходит.
    assert "Выручка 100" not in line


@pytest.mark.asyncio
async def test_the_log_of_a_plain_question_has_no_rag_block(
    caplog: pytest.LogCaptureFixture,
) -> None:
    caplog.set_level(logging.INFO, logger="finance_context_agent")
    model = ScriptedModel().push_text("Здравствуйте.")
    app, _graph = _app(_parser(), model, _settings(), MemoryBookRegistry())
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://agent") as client:
        await _send(client, _tag("f-1", "book.xlsx") + MODEL_QUESTION, _bearer(KEY_LC))
    [line] = [item for item in _log_lines(caplog) if item.startswith("chat question ")]
    assert "context_block=False sources=0 attached_files=True" in line
    assert f"chars={len(MODEL_QUESTION)}" in line
    # Без блока контекста начало вопроса в лог не попадает.
    assert "preview=''" in line
    assert MODEL_QUESTION not in line


# --- Вердикт ответа без графа: satisfactory == (gaps пуст) ----------------------------------


async def _intake(parser: FakeParser, content: list[dict]) -> dict:
    app, _graph = _app(parser, ScriptedModel(), _settings(), MemoryBookRegistry())
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://agent") as client:
        response = await _send(client, content, _bearer(KEY_LC))
    assert response.status_code == 200
    return response.json()


@pytest.mark.asyncio
async def test_an_intake_reply_without_the_graph_names_why_it_is_not_satisfactory() -> None:
    failed = _parser(**{"a.xlsx": "job-a"})
    failed.upload_status = "queued"
    failed.status_script = ["failed"]
    refused = _parser()
    refused.upload_error = ParserError(413, "file_too_large")
    building = _parser(**{"a.xlsx": "job-a"})
    building.upload_status = "queued"
    building.status_script = ["running"]
    one = _with_file(MODEL_QUESTION, _part("a.xlsx"))
    got = {
        "failed": await _intake(failed, one),
        "refused": await _intake(refused, one),
        "building": await _intake(building, one),
    }
    assert {name: reply["gaps"] for name, reply in got.items()} == {
        "failed": ["intake:parse_failed", "intake:question_pending"],
        "refused": ["intake:refused", "intake:question_pending"],
        "building": ["intake:building", "intake:question_pending"],
    }
    assert all(reply["satisfactory"] is False for reply in got.values())


@pytest.mark.asyncio
async def test_an_unreadable_inline_file_is_a_refusal_in_the_gaps() -> None:
    broken = {"type": "file", "file": {"filename": "a.xlsx", "file_data": "data:x;base64,!!!"}}
    reply = await _intake(_parser(), _with_file(MODEL_QUESTION, broken))
    assert reply["gaps"] == ["intake:refused", "intake:question_pending"]
    assert reply["satisfactory"] is False


@pytest.mark.asyncio
async def test_several_files_get_a_gap_per_file_that_was_not_loaded() -> None:
    parser = _parser(**{"a.xlsx": "job-a", "b.xlsx": "job-b", "c.xlsx": "job-c"})
    parser.upload_status = "queued"
    parser.status_scripts = {
        "job-a": ["succeeded"],
        "job-b": ["running"],
        "job-c": ["failed"],
    }
    content = _with_file(
        MODEL_QUESTION, _part("a.xlsx"), _part("b.xlsx"), _part("c.xlsx")
    )
    reply = await _intake(parser, content)
    assert reply["gaps"] == [
        "intake:building",
        "intake:parse_failed",
        "intake:question_pending",
    ]
    assert reply["satisfactory"] is False


@pytest.mark.asyncio
async def test_several_files_with_one_refused_get_a_refusal_gap() -> None:
    parser = _parser(**{"a.xlsx": "job-a"})
    broken = {"type": "file", "file": {"filename": "b.xlsx", "file_data": "data:x;base64,!!!"}}
    reply = await _intake(parser, _with_file(MODEL_QUESTION, _part("a.xlsx"), broken))
    assert reply["gaps"] == ["intake:refused", "intake:question_pending"]
    assert reply["satisfactory"] is False


@pytest.mark.asyncio
async def test_several_files_that_are_all_loaded_have_no_gaps() -> None:
    parser = _parser(**{"a.xlsx": "job-a", "b.xlsx": "job-b"})
    reply = await _intake(parser, [_part("a.xlsx"), _part("b.xlsx")])
    assert reply["gaps"] == []
    assert reply["satisfactory"] is True


@pytest.mark.asyncio
async def test_a_loaded_book_without_a_question_is_satisfactory() -> None:
    parser = _parser(**{"book.xlsx": NEW_JOB})
    reply = await _intake(parser, [_part("book.xlsx")])
    assert reply["choices"][0]["message"]["content"] == LOADED
    assert reply["gaps"] == []
    assert reply["satisfactory"] is True


@pytest.mark.asyncio
async def test_several_ready_books_with_a_question_leave_it_unanswered_in_the_gaps() -> None:
    parser = _parser(**{"a.xlsx": "job-a", "b.xlsx": "job-b"})
    reply = await _intake(parser, _with_file(MODEL_QUESTION, _part("a.xlsx"), _part("b.xlsx")))
    assert reply["gaps"] == ["intake:question_pending"]
    assert reply["satisfactory"] is False


@pytest.mark.asyncio
async def test_a_building_book_with_a_question_names_both_reasons() -> None:
    building = _parser(**{"a.xlsx": "job-a"})
    building.upload_status = "queued"
    building.status_script = ["running"]
    reply = await _intake(building, _with_file(MODEL_QUESTION, _part("a.xlsx")))
    assert reply["gaps"] == ["intake:building", "intake:question_pending"]


@pytest.mark.asyncio
async def test_a_refused_file_with_a_question_names_both_reasons() -> None:
    refused = _parser()
    refused.upload_error = ParserError(413, "file_too_large")
    reply = await _intake(refused, _with_file(MODEL_QUESTION, _part("a.xlsx")))
    assert reply["gaps"] == ["intake:refused", "intake:question_pending"]


@pytest.mark.asyncio
async def test_several_ready_books_without_a_question_have_no_pending_reason() -> None:
    parser = _parser(**{"a.xlsx": "job-a", "b.xlsx": "job-b"})
    reply = await _intake(parser, [_part("a.xlsx"), _part("b.xlsx")])
    assert reply["gaps"] == []
    assert reply["satisfactory"] is True


# --- только что принятый файл ещё не виден парсеру; поток без пустых ответов ---------------------


class _Late(FakeParser):
    """Первые чтения статуса отвечают ошибкой: ``errors`` по очереди, последняя повторяется."""

    def __init__(self, *errors: int | None) -> None:
        super().__init__()
        self.errors = list(errors)

    async def get_job(self, job_id: str) -> dict[str, Any]:
        status = self.errors.pop(0) if len(self.errors) > 1 else self.errors[0]
        if status is not None:
            raise ParserError(status, "not_found" if status == 404 else "boom")
        return await super().get_job(job_id)


def _late(*errors: int | None) -> FakeParser:
    parser = _Late(*errors)
    _ready(parser)
    parser.upload_ids.update({"book.xlsx": NEW_JOB, "two.xlsx": "job-two"})
    parser.upload_status = "queued"
    return parser


async def _upload(parser: FakeParser, *names: str, model: ScriptedModel | None = None, **extra):
    model = model or ScriptedModel().push_text("Здравствуйте.")
    app, graph = _app(parser, model, _settings(), MemoryBookRegistry())
    content = _with_file(MODEL_QUESTION, *[_part(n) for n in names or ("book.xlsx",)])
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://agent") as client:
        return await _send(client, content, _bearer(KEY_LC), **extra), graph


@pytest.mark.parametrize("errors", [(404, 404, None), (500, None), (502, 404, None)])
async def test_a_job_not_yet_seen_after_it_was_accepted_is_waited_for(
    errors: tuple, caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level(logging.INFO):
        response, graph = await _upload(_late(*errors))
    assert response.status_code == 200
    assert (await _state(graph, "librechat", "alice"))["job_id"] == NEW_JOB
    assert "intake poll retried" in caplog.text


@pytest.mark.parametrize(("status", "unknown"), [(404, False), (503, True)])
async def test_a_job_unseen_for_the_whole_wait_is_reported_and_remembered(
    status: int, unknown: bool
) -> None:
    response, graph = await _upload(_late(status))
    assert response.status_code == 200
    assert _reply(response).startswith("ещё считаю")
    assert ("узнать не получается" in _reply(response)) is unknown
    assert (await _state(graph, "librechat", "alice"))["pending_op"]["job_id"] == NEW_JOB


async def test_two_files_that_are_not_yet_seen_are_both_waited_for() -> None:
    response, _graph = await _upload(_late(404, 404, None), "book.xlsx", "two.xlsx")
    assert _reply(response) == "Загрузил книги: book.xlsx, two.xlsx. Какую открыть?"


def _stream_text(response: httpx.Response) -> tuple[str, list[str]]:
    frames = [
        json.loads(line.removeprefix("data: "))
        for line in response.text.splitlines()
        if line.startswith("data: ") and line != "data: [DONE]"
    ]
    text = "".join(f["choices"][0]["delta"].get("content") or "" for f in frames if "choices" in f)
    return text, [f["error"] for f in frames if "error" in f]


@pytest.mark.parametrize(
    "failure", [ParserError(401, "unauthorized"), RuntimeError("boom"),
                asyncio.CancelledError()], ids=["upstream", "crash", "cancelled"]
)  # fmt: skip
async def test_a_stream_never_ends_without_a_message(failure: BaseException) -> None:
    class Broken(FakeParser):
        async def get_job(self, job_id: str) -> dict[str, Any]:
            raise failure

    parser = Broken()
    parser.upload_status = "queued"
    response, graph = await _upload(parser, model=ScriptedModel(), stream=True)
    text, errors = _stream_text(response)
    assert errors and text.startswith("Не получилось")
    # Работа записана до ожидания: следующая реплика о книге помнит.
    assert (await _state(graph, "librechat", "alice"))["pending_op"]["kind"] == "book_build"


async def test_an_empty_answer_is_replaced_by_a_phrase() -> None:
    frames = chat_routes._event_stream(
        {"id": "1", "object": "o", "created": 0, "model": "m",
         "choices": [{"message": {"content": ""}}]}
    )  # fmt: skip
    body = "".join([chunk async for chunk in frames.body_iterator])
    assert "Не получилось" in body


@pytest.mark.parametrize("status", ["running", "succeeded"])
async def test_the_next_message_is_about_the_book_of_this_chat(
    status: str, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO)
    parser, registry = _old_book_and_a_slow_new_one()
    registry = MemoryBookRegistry({owner_key("librechat", "alice"): [JOB, "job-other"]})
    parser.jobs.append({"job_id": "job-other", "source_filename": "other.xlsx"})
    model = ScriptedModel().push_text("Здравствуйте.")
    app, graph = _app(parser, model, _settings(), registry)
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://agent") as client:
        await _send(client, _with_file(MODEL_QUESTION, _part("new.xlsx")), _bearer(KEY_LC))
        parser.status_script = [status]
        second = await _send(client, "Какой DSCR?", _bearer(KEY_LC))
    values = await _state(graph, "librechat", "alice")
    if status == "running":
        assert "new.xlsx" in second.text and "other.xlsx" not in _reply(second)
        assert "book menu replaced reason=pending_build" in caplog.text
        assert not values.get("job_id") and values["pending_op"]["job_id"] == NEW_JOB
    else:
        assert values["job_id"] == NEW_JOB and values["book_name"] == "new.xlsx"
        assert not values.get("pending_op")


@pytest.mark.parametrize("error", [404, 503])
async def test_a_repeat_of_the_same_file_reads_the_status_once(error: int) -> None:
    parser = _Late(error)
    reads: list[str] = []
    late = parser.get_job

    async def counted(job_id: str) -> dict[str, Any]:
        reads.append(job_id)
        return await late(job_id)

    parser.get_job = counted
    settings = _settings()
    settings.op_wait_sec, settings.intake_poll_sec = 30, 0
    status, _, _ = await asyncio.wait_for(
        chat_routes._wait_for_job(parser, settings, NEW_JOB, "queued", once=True), 5
    )
    assert len(reads) == 1 and status == ("queued" if error == 404 else None)
