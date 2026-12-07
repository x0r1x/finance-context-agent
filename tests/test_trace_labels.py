"""Операторы трассы и гипотез не берутся из подписей строк (класс «оператор из чужого текста»).

Граф собирает подписи предметов вопроса один раз за ход (``operator_labels`` в состоянии), и каждый
вызов оператора получает их. Подписи — как в настоящей книге: у строк с чувствительностью слова
«при» и число с процентом входят в саму подпись.
"""

from __future__ import annotations

import logging
from typing import Any

import pytest
from langgraph.checkpoint.memory import InMemorySaver

from finance_context_agent.clients.registry import MemoryBookRegistry, owner_key
from finance_context_agent.graph import build_graph
from finance_context_agent.settings import Settings
from finance_context_agent.trace_words import WHAT_IF_GAP, WHAT_IF_NOTE
from tests.fakes import FakeParser, ScriptedModel
from tests.test_router import _ask
from tests.test_why_direction import JOB, _fact, _parser

SENSITIVITY = "EBITDA при росте 10%"
ADJUSTMENT = "Корректировка до допущений"


def _rules_graph(parser: FakeParser, model: ScriptedModel | None = None):
    """Путь правил по словам: роутера и CLM нет, значит и вопросов CLM, которые прикроют ошибку."""
    return build_graph(
        parser,
        model or ScriptedModel().push_text("Нет данных."),
        InMemorySaver(),
        Settings(_env_file=None, router_enabled=False),
        registry=MemoryBookRegistry({owner_key("local", "local"): [JOB]}),
        ranker=None,
        fas=None,
    )


def _with_rows(*labels: str) -> FakeParser:
    parser = _parser()
    for number, label in enumerate(labels, start=90):
        key = f"Model|{number}|Model!r1"
        parser.rows[JOB].append(_fact(key, label, "Model", "Sensitivity"))
    return parser


@pytest.fixture(autouse=True)
def _capture(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.INFO, logger="finance_context_agent")


def _lines(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [r.getMessage() for r in caplog.records]


async def test_a_hypothesis_word_inside_a_row_label_is_not_a_hypothesis(
    caplog: pytest.LogCaptureFixture,
) -> None:
    graph = _rules_graph(_with_rows(SENSITIVITY))
    snap = await _ask(graph, f"Покажи {SENSITIVITY}")
    assert snap.values["what_if"] is False
    assert snap.values["question"] == f"Покажи {SENSITIVITY}"
    assert WHAT_IF_NOTE not in snap.values["draft"]
    assert WHAT_IF_GAP not in snap.values["gaps"]
    assert "operator labels count=1" in _lines(caplog)


async def test_a_hypothesis_next_to_a_row_label_is_still_a_hypothesis() -> None:
    graph = _rules_graph(_with_rows(SENSITIVITY))
    snap = await _ask(graph, f"Покажи {SENSITIVITY}, если ставка будет 12%")
    assert snap.values["what_if"] is True
    assert snap.values["question"] == f"Покажи {SENSITIVITY}"
    assert WHAT_IF_GAP in snap.values["gaps"]


async def test_a_period_range_is_not_a_hypothesis_in_the_graph() -> None:
    graph = _rules_graph(_with_rows("Выручка"))
    snap = await _ask(graph, "Покажи Выручка при погашении 2028 - 2030")
    assert snap.values["what_if"] is False
    assert WHAT_IF_GAP not in snap.values["gaps"]


async def test_a_source_word_inside_a_row_label_does_not_choose_the_inputs_aspect(
    caplog: pytest.LogCaptureFixture,
) -> None:
    parser = _with_rows(ADJUSTMENT)
    graph = _rules_graph(parser)
    await _ask(graph, f"Покажи {ADJUSTMENT}")
    assert "row aspect chosen=inputs via=words" not in _lines(caplog)
    assert parser.trace_calls == []


async def test_a_source_word_outside_the_label_still_chooses_the_inputs_aspect(
    caplog: pytest.LogCaptureFixture,
) -> None:
    parser = _with_rows(ADJUSTMENT)
    graph = _rules_graph(parser)
    await _ask(graph, f"Откуда {ADJUSTMENT}?")
    assert "row aspect chosen=inputs via=words" in _lines(caplog)


async def test_a_question_without_operator_words_reads_no_catalog_for_labels(
    caplog: pytest.LogCaptureFixture,
) -> None:
    graph = _rules_graph(_with_rows("Выручка"))
    await _ask(graph, "Покажи Выручка")
    assert "operator labels skipped reason=no_candidates" in _lines(caplog)


def test_the_label_scan_is_one_function_for_metrics_and_rows() -> None:
    from finance_context_agent.trace_words import subject_labels

    catalog: list[dict[str, Any]] = [{"label": SENSITIVITY}, {"label": "Выручка"}]
    found = subject_labels(
        f"Покажи {SENSITIVITY} и DSCR_MIN", {"dscr_min": "DSCR_MIN: min DSCR"}, catalog
    )
    assert "ebitda при росте 10%" in found
    assert "dscr min" in found
    assert not any("выручка" in item for item in found)
