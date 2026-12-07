"""Шаг 9 фазы 6в: «Почему A меньше B» про две строки книги.

Трассы строк — настоящая halyard (``tests/test_why_direction.py``): A — «Cash available for sweep»,
B — «Repayment». Значения обеих строк, разница (``calculate``), общие входы и входы, которых нет у
другой строки, — по данным трассы; причин, которых в данных нет, ответ не выдумывает.
"""

from __future__ import annotations

import logging

import pytest
from langgraph.checkpoint.memory import InMemorySaver

from finance_context_agent.clients.registry import MemoryBookRegistry, owner_key
from finance_context_agent.graph import build_graph
from finance_context_agent.settings import Settings
from tests.fakes import ScriptedModel, observation
from tests.test_router import _ask
from tests.test_why_direction import (
    JOB,
    ORIGIN,
    _cell,
    _graph,
    _parser,
    _small_trace,
    _why,
)

REPAYMENT = "Model|49|Model!r1"
CLOSING = "Model|38|Model!r1"
QUESTION = "Почему Cash available for sweep меньше Repayment?"


@pytest.fixture(autouse=True)
def _capture(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.INFO, logger="finance_context_agent")


def _book(a: str = "29.8", b: str = "45.5"):
    parser = _parser()
    parser.observations[(JOB, ORIGIN)] = [
        observation(ORIGIN, "2027", a, "D27", label="Cash available for sweep")
    ]
    parser.observations[(JOB, REPAYMENT)] = [
        observation(REPAYMENT, "2027", b, "D49", label="Repayment")
    ]
    document = _small_trace(
        [
            _cell("Model!D49", REPAYMENT, 0, "calculated"),
            _cell("Assumptions!C11", "Assumptions|11|Assumptions!r1", 1, "input"),
            _cell("Model!D38", CLOSING, 1, "calculated"),
        ],
        [
            {"source": "Model!D49", "target": "Assumptions!C11", "kind": "cross_sheet"},
            {"source": "Model!D49", "target": "Model!D38", "kind": "cross_sheet"},
        ],
    )
    document["origin"] = REPAYMENT
    parser.direction_traces[(JOB, REPAYMENT, "precedents")] = document
    return parser


async def test_two_rows_are_compared_by_value_difference_and_trace(
    caplog: pytest.LogCaptureFixture,
) -> None:
    snap = await _ask(_graph(_why(), _book()), QUESTION)
    text = snap.values["draft"]
    assert "| 2027 | 29.8 | 45.5 | 15.70 |" in text
    assert "«Cash available for sweep» меньше «Repayment» на 15.70 (2027)." in text
    # Данные трасс обеих строк: общий вход и вход только у одной.
    assert "Общие входы: Excess cash flow sweep." in text
    assert "Только у «Repayment»: Closing balance." in text
    # Настоящая трасса halyard глубины 2 не раскрыла часть узлов: ответ говорит об этом.
    assert "Обход входов «Cash available for sweep» неполный" in text
    assert "compare_rows:trace_partial" in snap.values["gaps"]
    assert not [gap for gap in snap.values["gaps"] if "premise" in gap or "no_" in gap]
    assert "compare rows periods=1 shared_inputs=1" in [r.getMessage() for r in caplog.records]


async def test_the_premise_is_checked_against_the_values() -> None:
    snap = await _ask(_graph(_why(), _book("60", "45.5")), QUESTION)
    text = snap.values["draft"]
    assert "не меньше" in text
    assert "«Cash available for sweep» меньше «Repayment» на" not in text


async def test_a_row_without_values_is_named_not_compared() -> None:
    parser = _book()
    parser.observations[(JOB, REPAYMENT)] = []
    snap = await _ask(_graph(_why(), parser), QUESTION)
    assert "значений нет" in snap.values["draft"]
    assert "compare_rows:no_values" in snap.values["gaps"]
    assert snap.values["satisfactory"] is False


async def test_no_common_period_is_named_not_compared() -> None:
    parser = _book()
    parser.observations[(JOB, REPAYMENT)] = [
        observation(REPAYMENT, "2030", "45.5", "H49", label="Repayment")
    ]
    snap = await _ask(_graph(_why(), parser), QUESTION)
    assert "Общих периодов у этих строк нет" in snap.values["draft"]
    assert "compare_rows:no_common_period" in snap.values["gaps"]


async def test_a_plain_why_about_one_row_is_not_a_comparison() -> None:
    from tests.test_why_direction import _direction

    ranker = _why().push_answers(_direction("precedents", 0.9))
    snap = await _ask(_graph(ranker, _book()), "Почему Cash available for sweep такой маленький?")
    assert "| Период |" not in snap.values["draft"] or "Repayment" not in snap.values["draft"]
    assert "compare_rows" not in " ".join(snap.values["gaps"])


@pytest.mark.parametrize(("ttl", "fits"), [(389, False), (390, False), (391, True)])
async def test_two_row_comparison_reserves_four_parser_calls(ttl: int, fits: bool) -> None:
    parser = _book()
    graph = build_graph(
        parser,
        ScriptedModel(),
        InMemorySaver(),
        Settings(
            _env_file=None,
            router_enabled=True,
            fas_wait_sec=60,
            ranker_timeout_sec=60,
            parser_timeout_sec=15,
            lock_ttl_sec=ttl,
        ),
        registry=MemoryBookRegistry({owner_key("local", "local"): [JOB]}),
        ranker=_why(),
    )

    snap = await _ask(graph, QUESTION)
    if fits:
        assert "| 2027 | 29.8 | 45.5 | 15.70 |" in snap.values["draft"]
        assert len(parser.observation_calls) == len(parser.trace_calls) == 2
    else:
        assert "compare_rows:ceiling" in snap.values["gaps"]
        assert snap.values["satisfactory"] is False
        assert parser.observation_calls == parser.trace_calls == []
