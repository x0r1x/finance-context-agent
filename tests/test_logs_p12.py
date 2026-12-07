"""Логи входа хода, авторизации, реестра и инструментов книг (фазы 1-2)."""

from __future__ import annotations

import logging

import pytest
from httpx import ASGITransport, AsyncClient
from langgraph.types import Command

from finance_context_agent import app as app_module
from finance_context_agent.clients.parser import ParserError
from finance_context_agent.clients.ranker import Margins
from finance_context_agent.clients.registry import MemoryBookRegistry, RedisBookRegistry
from finance_context_agent.session import input_kind
from finance_context_agent.settings import Settings
from finance_context_agent.tools import run_tool
from tests import test_api as api
from tests.fakes import FakeParser, ScriptedModel

SECRET = "СЕКРЕТНЫЙВОПРОС"


def _lines(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [record.getMessage() for record in caplog.records]


@pytest.fixture(autouse=True)
def _capture(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.INFO, logger="finance_context_agent")


async def _post(app, headers: dict[str, str], text: str = "Привет") -> int:
    body = {"model": "m", "messages": [{"role": "user", "content": text}], "thread_id": "t"}
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://agent") as client:
        return (await client.post("/v1/chat/completions", json=body, headers=headers)).status_code


def _app(settings: Settings, model: ScriptedModel | None = None):
    app, _graph = api._app(
        FakeParser(), model or ScriptedModel().push_text("Здравствуйте."), settings
    )
    return app


# ---- auth ----


async def test_a_missing_key_is_logged(caplog: pytest.LogCaptureFixture) -> None:
    status = await _post(_app(api._auth_settings()), {"X-User-Id": "alice"})
    assert status == 401
    assert "auth rejected status=401 reason=no_key path=/v1/chat/completions" in _lines(caplog)


async def test_a_wrong_key_is_logged_without_the_key(caplog: pytest.LogCaptureFixture) -> None:
    headers = {"Authorization": "Bearer wrong-key-value", "X-User-Id": "alice"}
    assert await _post(_app(api._auth_settings()), headers) == 401
    lines = _lines(caplog)
    assert "auth rejected status=401 reason=wrong_key path=/v1/chat/completions" in lines
    assert not any("wrong-key-value" in line or api.KEY_OWUI in line for line in lines)


async def test_a_missing_user_is_logged(caplog: pytest.LogCaptureFixture) -> None:
    status = await _post(_app(api._auth_settings()), api._bearer(api.KEY_OWUI, user=None))
    assert status == 400
    assert (
        "auth rejected status=400 reason=user_required client=openwebui path=/v1/chat/completions"
    ) in _lines(caplog)


async def test_a_bad_user_id_is_logged_by_length_only(caplog: pytest.LogCaptureFixture) -> None:
    status = await _post(_app(api._auth_settings()), api._bearer(api.KEY_OWUI, user="bad id!"))
    assert status == 400
    lines = _lines(caplog)
    assert (
        "auth rejected status=400 reason=bad_user_id client=openwebui "
        "path=/v1/chat/completions len=7"
    ) in lines
    assert not any("bad id!" in line for line in lines)


async def test_an_accepted_request_is_logged(caplog: pytest.LogCaptureFixture) -> None:
    assert await _post(_app(api._auth_settings()), api._bearer(api.KEY_LC, user="alice")) == 200
    lines = _lines(caplog)
    assert "auth ok client=librechat user=alice path=/v1/chat/completions" in lines
    assert not any(api.KEY_LC in line for line in lines)


def test_disabled_auth_is_announced(caplog: pytest.LogCaptureFixture) -> None:
    app_module.log_auth_mode(Settings(_env_file=None, auth_disabled=True))
    app_module.log_auth_mode(Settings(_env_file=None))
    lines = _lines(caplog)
    assert lines == ["auth disabled: every request runs as client=local user=local"]


def test_the_compare_limit_is_announced_and_a_cut_is_a_warning(
    caplog: pytest.LogCaptureFixture,
) -> None:
    app_module.log_compare_limit(Settings(_env_file=None))
    routed = Settings(_env_file=None, router_enabled=True, ranker_timeout_sec=150)
    app_module.log_compare_limit(routed)
    records = [r for r in caplog.records if r.getMessage().startswith("compare books limit")]
    assert [(r.levelname, r.getMessage()) for r in records] == [
        ("INFO", "compare books limit=4"),
        (
            "WARNING",
            "compare books limit reduced configured=4 effective=0 worst=2160 lock_ttl=900",
        ),
    ]


def test_the_ranker_margins_are_announced_at_start(caplog: pytest.LogCaptureFixture) -> None:
    margins = Margins.from_settings(Settings(_env_file=None, ranker_pick_floor=0.7))
    app_module.log_ranker_margins(margins)
    records = [r for r in caplog.records if r.getMessage().startswith("ranker margins")]
    assert [(r.levelname, r.getMessage()) for r in records] == [
        ("INFO", "ranker margins pick=0.7 gap=0.15 menu_floor=0.25 menu_cap=8")
    ]


# ---- реестр ----


async def test_the_memory_registry_logs_add_and_jobs(caplog: pytest.LogCaptureFixture) -> None:
    registry = MemoryBookRegistry()
    await registry.add("openwebui:alice", "job-1")
    await registry.add("openwebui:alice", "job-1")
    await registry.jobs("openwebui:alice")
    lines = _lines(caplog)
    assert "registry add owner=openwebui:alice job_id=job-1 new=true" in lines
    assert "registry add owner=openwebui:alice job_id=job-1 new=false" in lines
    assert "registry jobs owner=openwebui:alice count=1" in lines


class _Pipe:
    def __init__(self, results: list[int]) -> None:
        self._results = results

    async def __aenter__(self) -> _Pipe:
        return self

    async def __aexit__(self, *exc: object) -> None:
        return None

    def zadd(self, *args: object) -> None: ...

    def hsetnx(self, *args: object) -> None: ...

    def hset(self, *args: object) -> None: ...

    def set(self, *args: object, **kwargs: object) -> None: ...

    async def execute(self) -> list[int]:
        return self._results


class _Redis:
    def __init__(self, results: list[int]) -> None:
        self._results = results

    def pipeline(self, transaction: bool = True) -> _Pipe:
        return _Pipe(self._results)

    async def zrevrange(self, *args: object) -> list[str]:
        return ["a", "b"]


@pytest.mark.parametrize(("hsetnx", "new"), [(1, "true"), (0, "false")])
async def test_the_redis_registry_logs_whether_the_entry_is_new(
    hsetnx: int, new: str, caplog: pytest.LogCaptureFixture
) -> None:
    registry = RedisBookRegistry(_Redis([1, hsetnx, 1, 1]))  # type: ignore[arg-type]
    await registry.add("o", "job-9")
    await registry.jobs("o")
    lines = _lines(caplog)
    assert f"registry add owner=o job_id=job-9 new={new}" in lines
    assert "registry jobs owner=o count=2" in lines


# ---- инструменты ----


def _parser() -> FakeParser:
    parser = FakeParser()
    parser.jobs = [{"job_id": "job-1", "source_filename": "model.xlsx"}]
    return parser


async def _tool(name: str, args: dict, parser: FakeParser, registry: MemoryBookRegistry):
    return await run_tool(
        name,
        args,
        parser=parser,
        registry=registry,
        owner="o",
        job_id="job-1",
        evidence=[],
        settings=Settings(_env_file=None),
    )


async def test_list_books_is_logged(caplog: pytest.LogCaptureFixture) -> None:
    await _tool("list_books", {}, _parser(), MemoryBookRegistry({"o": ["job-1", "job-2"]}))
    lines = _lines(caplog)
    assert "books listed owner=o ready=1 own=1" in lines
    assert any(line.startswith("tool run name=list_books outcome=ok ms=") for line in lines)


@pytest.mark.parametrize(
    ("filename", "outcome", "matches"),
    [("model.xlsx", "opened", 1), ("nope.xlsx", "not_found", 0)],
)
async def test_open_book_outcomes_are_logged(
    filename: str, outcome: str, matches: int, caplog: pytest.LogCaptureFixture
) -> None:
    await _tool(
        "open_book", {"filename": filename}, _parser(), MemoryBookRegistry({"o": ["job-1"]})
    )
    lines = _lines(caplog)
    assert any(
        line.startswith(f"book open owner=o outcome={outcome} matches={matches}") for line in lines
    )


async def test_several_matches_are_logged(caplog: pytest.LogCaptureFixture) -> None:
    parser = FakeParser()
    parser.jobs = [
        {"job_id": "j1", "source_filename": "model-a.xlsx"},
        {"job_id": "j2", "source_filename": "model-b.xlsx"},
    ]
    await _tool("open_book", {"filename": "model"}, parser, MemoryBookRegistry({"o": ["j1", "j2"]}))
    assert any(
        line.startswith("book open owner=o outcome=several matches=2") for line in _lines(caplog)
    )


async def test_a_building_book_is_logged(caplog: pytest.LogCaptureFixture) -> None:
    parser = FakeParser()
    parser.jobs = [{"job_id": "j1", "source_filename": "new.xlsx", "status": "running"}]
    await _tool("open_book", {"filename": "new.xlsx"}, parser, MemoryBookRegistry({"o": ["j1"]}))
    lines = _lines(caplog)
    assert "book building match owner=o found=true count=1" in lines
    assert any(line.startswith("book open owner=o outcome=building") for line in lines)


async def test_a_parser_failure_is_logged_without_arguments(
    caplog: pytest.LogCaptureFixture,
) -> None:
    parser = FakeParser()
    parser.error = ParserError(409, "report_not_ready")
    await _tool("search_rows", {"query": SECRET}, parser, MemoryBookRegistry())
    lines = _lines(caplog)
    assert "tool parser failure name=search_rows status=409 code=report_not_ready" in lines
    assert any(
        line.startswith("tool run name=search_rows outcome=parser_failure ms=") for line in lines
    )
    assert not any(SECRET in line for line in lines)


async def test_a_failed_calculation_is_logged(caplog: pytest.LogCaptureFixture) -> None:
    await _tool(
        "calculate", {"expression": SECRET, "bindings": {}}, _parser(), MemoryBookRegistry()
    )
    lines = _lines(caplog)
    assert any(line.startswith("tool calculate failed reason=") for line in lines)
    assert any(line.startswith("tool run name=calculate outcome=error ms=") for line in lines)
    assert not any(SECRET in line for line in lines)


async def test_an_unknown_tool_is_logged(caplog: pytest.LogCaptureFixture) -> None:
    await _tool("nope", {}, _parser(), MemoryBookRegistry())
    assert any(line.startswith("tool run name=nope outcome=error ms=") for line in _lines(caplog))


# ---- вход хода ----


def test_the_input_kind_names_the_decision() -> None:
    assert input_kind(Command(resume="x")) == "resume_pause"
    assert input_kind(None) == "continue_unfinished"
    assert input_kind({"question": "q"}) == "new_turn"
    assert input_kind({"question": "q", "messages": [{"role": "user"}]}) == "new_turn_with_history"


async def test_the_turn_input_is_logged(caplog: pytest.LogCaptureFixture) -> None:
    app = _app(Settings(_env_file=None, auth_disabled=True))
    assert await _post(app, {}, f"{SECRET} привет") == 200
    lines = _lines(caplog)
    assert "turn input kind=new_turn" in lines
    assert not any(SECRET in line for line in lines)


async def test_an_unfinished_turn_is_logged_as_continued(
    caplog: pytest.LogCaptureFixture,
) -> None:
    parser = FakeParser()
    api._ready(parser)
    model = ScriptedModel().fail().push_text("Продолжаю.")
    app, _graph = api._app(parser, model)
    body = {
        "model": "m",
        "messages": [{"role": "user", "content": api.MODEL_QUESTION}],
        "thread_id": api.THREAD,
        "job_id": api.JOB,
    }
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://agent") as client:
        assert (await client.post("/v1/chat/completions", json=body)).status_code == 503
        assert (await client.post("/v1/chat/completions", json=body)).status_code == 200
    assert "turn input kind=continue_unfinished" in _lines(caplog)


# ---- логгеры main() ----


def test_every_new_logger_is_switched_on_in_main() -> None:
    names = [
        "finance_context_agent.api.auth",
        "finance_context_agent.clients.registry",
        "finance_context_agent.tools",
        "finance_context_agent.session",
        "finance_context_agent.app",
        "finance_context_agent.clients.fas",
        "finance_context_agent.graph",
    ]
    touched = {name: logging.getLogger(name) for name in names}
    touched["finance_context_agent.api"] = logging.getLogger("finance_context_agent.api")
    saved = {name: (log.level, list(log.handlers), log.propagate) for name, log in touched.items()}
    # Родитель, у которого уже есть настройка, мог остаться от другого теста.
    for log in touched.values():
        log.setLevel(logging.NOTSET)
        log.handlers.clear()
    try:
        app_module.configure_logging()
        for name in names:
            log = logging.getLogger(name)
            assert log.isEnabledFor(logging.INFO), name
            chain = []
            walk: logging.Logger | None = log
            while walk is not None:
                chain.append(walk)
                if not walk.propagate:
                    break
                walk = walk.parent
            assert any(item.handlers for item in chain), name
    finally:
        for name, (level, handlers, propagate) in saved.items():
            log = logging.getLogger(name)
            log.setLevel(level)
            log.handlers[:] = handlers
            log.propagate = propagate
