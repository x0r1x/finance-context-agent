"""Чтение трассы парсера: каждый исход таблицы §7 — свой текст, свой gap и свой лог.

Книга собирается, книга не найдена, парсер не ответил (сеть, таймаут, битое тело), парсер ответил
ошибкой с кодом: четыре разные причины, ни одна не сводится к другой и не роняет ход.
"""

from __future__ import annotations

import logging

import httpx
import pytest

from finance_context_agent.clients.parser import ParserError
from tests.test_router import _ask
from tests.test_trace_chain import SOURCE, _deep
from tests.test_why_direction import _graph, _parser, _why


@pytest.fixture(autouse=True)
def _capture(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.INFO, logger="finance_context_agent")


def _records(caplog: pytest.LogCaptureFixture, level: int) -> list[str]:
    return [r.getMessage() for r in caplog.records if r.levelno == level]


async def _fail(error: Exception):
    parser = _parser(precedents=_deep())
    parser.trace_error = error  # type: ignore[assignment]
    return await _ask(_graph(_why(), parser), SOURCE)


async def test_a_building_book_is_its_own_text_gap_and_info_line(
    caplog: pytest.LogCaptureFixture,
) -> None:
    snap = await _fail(ParserError(409, "report_not_ready"))
    assert snap.values["draft"] == "Книга ещё собирается."
    assert "trace:not_ready" in snap.values["gaps"]
    assert "trace precedents skipped code=report_not_ready" in _records(caplog, logging.INFO)
    assert not _records(caplog, logging.WARNING)


async def test_a_missing_book_is_its_own_text_gap_and_warning(
    caplog: pytest.LogCaptureFixture,
) -> None:
    snap = await _fail(ParserError(404, "not_found"))
    assert snap.values["draft"] == "Книга не найдена."
    assert "trace:not_found" in snap.values["gaps"]
    assert "trace precedents skipped code=not_found" in _records(caplog, logging.WARNING)


@pytest.mark.parametrize(
    "error",
    [httpx.ConnectError("boom"), httpx.ReadTimeout("slow"), ValueError("bad json")],
    ids=["connect", "timeout", "bad_body"],
)
async def test_a_network_failure_is_unavailable_and_does_not_break_the_turn(
    error: Exception, caplog: pytest.LogCaptureFixture
) -> None:
    snap = await _fail(error)
    assert snap.values["draft"] == "Парсер не ответил: граф зависимостей не прочитан."
    assert "trace:unavailable" in snap.values["gaps"]
    assert snap.values["satisfactory"] is False
    assert any(
        line.startswith("trace precedents unavailable error=")
        for line in _records(caplog, logging.WARNING)
    )


async def test_a_parser_error_keeps_its_code_in_the_gap_and_not_in_the_text() -> None:
    snap = await _fail(ParserError(502, "bad_trace"))
    assert snap.values["draft"] == "Не удалось прочитать граф зависимостей."
    assert "trace:error:bad_trace" in snap.values["gaps"]
    assert "502" not in snap.values["draft"]
    assert "bad_trace" not in snap.values["draft"]


async def test_a_parser_error_without_a_code_uses_the_status() -> None:
    snap = await _fail(ParserError(500, ""))
    assert "trace:error:500" in snap.values["gaps"]


async def test_the_four_outcomes_have_four_different_gaps() -> None:
    outcomes = {
        "not_ready": ParserError(409, "report_not_ready"),
        "not_found": ParserError(404, "not_found"),
        "unavailable": httpx.ConnectError("boom"),
        "error:x": ParserError(500, "x"),
    }
    gaps: dict[str, str] = {}
    for name, error in outcomes.items():
        snap = await _fail(error)
        found = [gap for gap in snap.values["gaps"] if gap.startswith("trace:")]
        assert found == [f"trace:{name}"]
        gaps[name] = found[0]
    assert len(set(gaps.values())) == 4
