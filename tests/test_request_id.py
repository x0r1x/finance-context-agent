"""Сквозной id запроса: проверка входа, привязка к ходу, поле rid во всех логгерах."""

from __future__ import annotations

import io
import logging
import re

import httpx
import pytest

from finance_context_agent import app as app_module
from finance_context_agent.clients.fas import FasClient
from finance_context_agent.request_id import (
    RequestIdFilter,
    bind_request_id,
    clear_request_id,
    current_request_id,
)

_GENERATED = re.compile(r"^[0-9a-f]{32}$")


@pytest.fixture(autouse=True)
def _clean() -> None:
    clear_request_id()
    yield
    clear_request_id()


def test_a_valid_incoming_id_is_kept() -> None:
    assert bind_request_id("abc-1.2:3_x") == "abc-1.2:3_x"
    assert current_request_id() == "abc-1.2:3_x"


def test_a_missing_id_is_generated() -> None:
    rid = bind_request_id(None)
    assert _GENERATED.match(rid)
    assert current_request_id() == rid


@pytest.mark.parametrize("bad", ["", "a b", "x" * 129, "id\nwith-newline", "кириллица", "a/b"])
def test_an_invalid_id_is_replaced_and_only_its_length_is_logged(
    bad: str, caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level(logging.WARNING, logger="finance_context_agent"):
        rid = bind_request_id(bad)
    assert _GENERATED.match(rid)
    assert [r.getMessage() for r in caplog.records] == [f"request id rejected len={len(bad)}"]


def test_the_id_is_cleared_after_the_request() -> None:
    bind_request_id("abc")
    clear_request_id()
    assert current_request_id() is None


def _line(logger_name: str, text: str) -> str:
    stream = io.StringIO()
    handler = logging.StreamHandler(stream)
    handler.setFormatter(logging.Formatter("%(levelname)s rid=%(rid)s %(message)s"))
    handler.addFilter(RequestIdFilter())
    log = logging.getLogger(f"{logger_name}.probe")
    log.addHandler(handler)
    log.setLevel(logging.INFO)
    log.propagate = False
    try:
        log.info(text)
    finally:
        log.removeHandler(handler)
        log.propagate = True
    return stream.getvalue().strip()


def test_a_line_outside_a_request_has_a_dash() -> None:
    assert _line("finance_context_agent.x", "hello") == "INFO rid=- hello"


def test_a_line_inside_a_request_has_its_id() -> None:
    bind_request_id("abc")
    assert _line("finance_context_agent.x", "hello") == "INFO rid=abc hello"


def test_every_logger_of_main_prints_the_id() -> None:
    names = list(app_module._LOGGER_NAMES)
    touched = {name: logging.getLogger(name) for name in names}
    saved = {name: (log.level, list(log.handlers), log.propagate) for name, log in touched.items()}
    for log in touched.values():
        log.setLevel(logging.NOTSET)
        log.handlers.clear()
    try:
        app_module.configure_logging()
        bind_request_id("rid-42")
        for name in names:
            log = logging.getLogger(name)
            stream = io.StringIO()
            for handler in log.handlers:
                handler.setStream(stream)
            log.info("probe")
            assert stream.getvalue() == "INFO rid=rid-42 probe\n", name
        clear_request_id()
        stream = io.StringIO()
        logging.getLogger(names[0]).handlers[0].setStream(stream)
        logging.getLogger(names[0]).info("probe")
        assert stream.getvalue() == "INFO rid=- probe\n"
    finally:
        for name, (level, handlers, propagate) in saved.items():
            log = logging.getLogger(name)
            log.setLevel(level)
            log.handlers[:] = handlers
            log.propagate = propagate


def test_every_module_logger_of_the_package_prints_info_with_the_id() -> None:
    """Любой модуль пакета, и новый тоже, пишет в лог контейнера: список модулей не ведём."""
    import importlib
    import pkgutil

    import finance_context_agent

    names = [
        info.name for info in pkgutil.walk_packages(
            finance_context_agent.__path__, "finance_context_agent."
        )
    ]
    for name in names:
        importlib.import_module(name)
    package = logging.getLogger("finance_context_agent")
    saved = (package.level, list(package.handlers), package.propagate)
    package.handlers.clear()
    try:
        app_module.configure_logging()
        stream = io.StringIO()
        for handler in package.handlers:
            handler.setStream(stream)
        bind_request_id("rid-7")
        unseen = []
        for name in names:
            log = logging.getLogger(name)
            if log.handlers or not log.isEnabledFor(logging.INFO):
                unseen.append(name)
                continue
            log.info("probe")
            if stream.getvalue() != "INFO rid=rid-7 probe\n":  # ровно одна строка
                unseen.append(name)
            stream.seek(0)
            stream.truncate()
        assert unseen == []
        assert len(names) > 20
    finally:
        clear_request_id()
        package.setLevel(saved[0])
        package.handlers[:] = saved[1]
        package.propagate = saved[2]


async def test_the_fas_client_sends_the_current_id_and_nothing_without_one() -> None:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, json={"metrics": ["dscr"]})

    http = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    fas = FasClient("http://fas", client=http)
    await fas._call("GET", "/v1/capabilities", "u")
    bind_request_id("abc-7")
    await fas._call("GET", "/v1/capabilities", "u")
    assert "x-request-id" not in seen[0].headers
    assert seen[1].headers["x-request-id"] == "abc-7"
