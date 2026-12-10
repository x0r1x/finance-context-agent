"""Шаг 8 фазы 6в: «откуда цифра» — цепочка до вводных, глубина решается словами-операторами.

Трассы — настоящий ответ парсера на книге halyard (``Model!D27``) из ``tests/fixtures``; подписи —
из ``tests/test_why_direction.py``. Глубину обхода задаёт парсер (``depth`` до 32 одним вызовом),
лишних вызовов цепочка не делает.
"""

from __future__ import annotations

import logging
from typing import Any

import pytest

from finance_context_agent.clients.parser import ParserError
from finance_context_agent.settings import Settings
from tests.fakes import FakeFas, FakeParser, FakeRanker
from tests.test_metric_turn import BOOKS as _BOOKS  # noqa: F401
from tests.test_router import BOOKS, _ask
from tests.test_why_direction import (
    AFTER_MANDATORY,
    INPUT_MARK,
    JOB,
    ORIGIN,
    _cell,
    _direction,
    _direction_calls,
    _graph,
    _parser,
    _small_trace,
    _trace,
    _why,
)

SETTINGS = Settings(_env_file=None)
DEEP = SETTINGS.trace_deep_depth
SOURCE = "Откуда взялась строка Cash available for sweep, до вводных?"
REACHED = "Цепочка дошла до введённых значений."


@pytest.fixture(autouse=True)
def _capture(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.INFO, logger="finance_context_agent")


def _lines(caplog: pytest.LogCaptureFixture, level: int = 0) -> list[str]:
    return [r.getMessage() for r in caplog.records if r.levelno >= level]


def _deep(**change: Any) -> dict[str, Any]:
    return _trace("precedents", depth=DEEP, **change)


async def test_the_source_words_walk_the_chain_deeper_than_one_step(
    caplog: pytest.LogCaptureFixture,
) -> None:
    parser = _parser(precedents=_deep())
    ranker = _why()
    snap = await _ask(_graph(ranker, parser), SOURCE)
    text = snap.values["draft"]
    # Один вызов парсера с глубиной цепочки; направление решили слова, CLM о нём не спрашивали.
    assert parser.trace_calls == [
        {"job_id": JOB, "origin": ORIGIN, "direction": "precedents", "depth": DEEP}
    ]
    assert _direction_calls(ranker) == []
    assert "why direction outcome=words chosen=precedents via=words" in _lines(caplog)
    assert f"Входы через {AFTER_MANDATORY}" in text
    assert INPUT_MARK in text
    assert REACHED in text
    assert not [gap for gap in snap.values["gaps"] if gap.startswith("trace:")]
    assert snap.values["satisfactory"] is True
    assert f"trace chain depth={DEEP} reached=input rows=8" in _lines(caplog)


async def test_a_question_without_the_source_words_keeps_one_step() -> None:
    parser = _parser()
    ranker = _why().push_answers(_direction("precedents", 0.9))
    snap = await _ask(_graph(ranker, parser), "Почему Cash available for sweep такой маленький?")
    assert parser.trace_calls[0]["depth"] == SETTINGS.dependent_depth
    assert REACHED not in snap.values["draft"]


async def test_a_cut_chain_names_the_depth_and_does_not_claim_the_inputs() -> None:
    parser = _parser(precedents=_deep(stopped="depth"))
    snap = await _ask(_graph(_why(), parser), SOURCE)
    text = snap.values["draft"]
    assert "trace:depth" in snap.values["gaps"]
    assert f"Цепочка обрезана на глубине {DEEP}" in text
    assert REACHED not in text
    assert snap.values["satisfactory"] is False


async def test_a_cycle_is_not_the_inputs() -> None:
    parser = _parser(precedents=_deep(stopped="cycle"))
    snap = await _ask(_graph(_why(), parser), SOURCE)
    assert "trace:cycle" in snap.values["gaps"]
    assert REACHED not in snap.values["draft"]


async def test_a_parser_failure_is_not_the_inputs() -> None:
    parser = _parser(precedents=_deep())
    parser.trace_error = ParserError(502, "bad_trace")
    snap = await _ask(_graph(_why(), parser), SOURCE)
    assert "trace:error:bad_trace" in snap.values["gaps"]
    assert REACHED not in snap.values["draft"]
    assert "Не удалось прочитать граф зависимостей." in snap.values["draft"]


async def test_an_empty_trace_is_named() -> None:
    document = _deep(nodes=[], edges=[], stopped="empty")
    snap = await _ask(_graph(_why(), _parser(precedents=document)), SOURCE)
    assert "trace:empty" in snap.values["gaps"]
    assert REACHED not in snap.values["draft"]


async def test_an_input_row_has_no_chain_and_says_so() -> None:
    origin_input = _cell("Assumptions!C11", ORIGIN, 0, "input")
    document = _small_trace([origin_input], [], stopped="leaf")
    document["depth"] = DEEP
    snap = await _ask(_graph(_why(), _parser(precedents=document)), SOURCE)
    text = snap.values["draft"]
    assert "введённое значение, формулы у неё нет" in text
    assert "не найдено подтверждённых входов" not in text
    assert snap.values["satisfactory"] is True


async def test_the_chain_names_rows_up_to_its_cap_and_reads_values_for_few() -> None:
    parser = _parser(precedents=_deep())
    graph = _graph(_why(), parser, rows=2)
    snap = await _ask(graph, SOURCE)
    # Значения читаются не больше потолка строк хода; остальные строки названы без чисел.
    assert len(parser.observation_calls) <= 2
    assert "Excess cash flow sweep" in snap.values["draft"]
    assert "trace:values" in snap.values["gaps"]


async def test_the_row_aspect_falls_back_to_the_source_words_when_the_model_does_not_answer(
    caplog: pytest.LogCaptureFixture,
) -> None:
    parser = _parser(precedents=_deep())
    ranker = FakeRanker().push("books", BOOKS).push_route("row")
    snap = await _ask(_graph(ranker, parser), SOURCE)
    assert parser.trace_calls[0]["depth"] == DEEP
    assert "row aspect chosen=inputs via=words" in _lines(caplog)
    assert INPUT_MARK in snap.values["draft"]


async def test_a_wide_chain_stays_inside_the_lock_for_every_default_setting() -> None:
    worst = SETTINGS.chain_worst(SETTINGS.trace_chain_inputs)
    assert worst == SETTINGS.parser_timeout_sec * (1 + SETTINGS.trace_chain_inputs)
    # Секция показателя: след, замечания и названия правил сервиса анализа плюс цепочка парсера,
    # и один раз каталог строк для подписей предметов.
    section = SETTINGS.why_worst() + worst + SETTINGS.parser_timeout_sec
    # Один показатель с цепочкой короче блокировки чата; потолок списка показателей её учитывает.
    assert SETTINGS.metric_list_worst(1, 1, 1, 0, 0, chain=True) < SETTINGS.lock_ttl_sec
    assert SETTINGS.metric_list_worst(3, 1, 1, chain=True) == (
        SETTINGS.metric_list_worst(3, 1, 1) + section
    )
    with_chain = SETTINGS.metric_list_limit(1, 1, chain=True)
    assert with_chain <= SETTINGS.metric_list_limit(1, 1)
    assert SETTINGS.metric_list_worst(with_chain, 1, 1, chain=True) < SETTINGS.lock_ttl_sec
    assert SETTINGS.metric_list_worst(with_chain + 1, 1, 1, chain=True) >= SETTINGS.lock_ttl_sec


# --- показатель сервиса анализа: следы входов, затем трасса парсера к вводным -------------------

METRIC = "net_debt_ebitda"
NET_DEBT = "Model|54|Model!r1"
EBITDA = "Model|6|Model!r1"


def _metric_fas() -> FakeFas:
    from tests.test_why_metric import _fas

    return _fas()


def _metric_graph(parser: FakeParser, fas: FakeFas, ranker: FakeRanker):
    from langgraph.checkpoint.memory import InMemorySaver

    from finance_context_agent.clients.registry import MemoryBookRegistry, owner_key
    from finance_context_agent.graph import build_graph
    from tests.fakes import ScriptedModel

    return build_graph(
        parser,
        ScriptedModel(),
        InMemorySaver(),
        Settings(_env_file=None, router_enabled=True),
        registry=MemoryBookRegistry({owner_key("local", "local"): [JOB]}),
        ranker=ranker,
        fas=fas,
    )


def _metric_parser() -> FakeParser:
    from tests.fakes import catalog_row

    parser = FakeParser()
    parser.rows[JOB] = [
        catalog_row("traffic", "Traffic Evolution"),
        catalog_row(NET_DEBT, "Чистый долг"),
        catalog_row(EBITDA, "EBITDA"),
        catalog_row("Assumptions|11|Assumptions!r1", "Excess cash flow sweep"),
    ]
    for key in (NET_DEBT, EBITDA):
        document = _small_trace(
            [
                _cell("Model!D54", key, 0, "calculated"),
                _cell("Assumptions!C11", "Assumptions|11|Assumptions!r1", 1, "input"),
            ],
            [{"source": "Model!D54", "target": "Assumptions!C11", "kind": "cross_sheet"}],
        )
        document["origin"] = key
        document["depth"] = DEEP
        parser.direction_traces[(JOB, key, "precedents")] = document
    return parser


async def test_a_metric_source_question_walks_every_input_row_to_its_inputs() -> None:
    from tests.test_why_metric import _why_ranker

    parser = _metric_parser()
    fas = _metric_fas()
    ranker = _why_ranker(then="none")
    graph = _metric_graph(parser, fas, ranker)
    snap = await _ask(graph, f"Откуда {METRIC} в 2027, до вводных?")
    text = snap.values["draft"]
    assert [call["metric"] for call in fas.trace_calls] == [METRIC]
    assert {(call["origin"], call["depth"]) for call in parser.trace_calls} == {
        (NET_DEBT, DEEP),
        (EBITDA, DEEP),
    }
    assert "Цепочка входа «Чистый долг»" in text
    assert "Excess cash flow sweep" in text
    assert INPUT_MARK in text
    assert not [gap for gap in snap.values["gaps"] if gap.startswith(("number:", "trace"))]
    assert snap.values["satisfactory"] is True


async def test_a_metric_ranking_question_names_the_missing_ranking_and_shows_inputs() -> None:
    from finance_context_agent.trace_words import RANKING_GAP, RANKING_NOTE
    from tests.test_why_metric import _why_ranker

    fas = _metric_fas()
    graph = _metric_graph(_metric_parser(), fas, _why_ranker(then="none"))
    snap = await _ask(graph, f"Что сильнее всего повлияло на {METRIC} в 2027?")
    text = snap.values["draft"]
    assert RANKING_NOTE in text
    assert RANKING_GAP in snap.values["gaps"]
    assert "Разложение" in text
    assert snap.values["satisfactory"] is False


async def test_the_chain_of_a_metric_cuts_inputs_over_the_cap_and_names_them() -> None:
    from langgraph.checkpoint.memory import InMemorySaver

    from finance_context_agent.clients.registry import MemoryBookRegistry, owner_key
    from finance_context_agent.graph import build_graph
    from tests.fakes import ScriptedModel
    from tests.test_why_metric import _why_ranker

    parser = _metric_parser()
    graph = build_graph(
        parser,
        ScriptedModel(),
        InMemorySaver(),
        Settings(_env_file=None, router_enabled=True, trace_chain_inputs=1),
        registry=MemoryBookRegistry({owner_key("local", "local"): [JOB]}),
        ranker=_why_ranker(then="none"),
        fas=_metric_fas(),
    )
    snap = await _ask(graph, f"Откуда {METRIC} в 2027, до вводных?")
    assert len(parser.trace_calls) == 1
    assert "Цепочка показана для 1 из 2 входов" in snap.values["draft"]
    assert f"trace_chain:{METRIC}:inputs_cut" in snap.values["gaps"]


async def test_a_failed_input_chain_is_its_own_line_and_the_other_input_goes_on() -> None:
    from tests.test_why_metric import _why_ranker

    parser = _metric_parser()
    parser.trace_error = {(JOB, NET_DEBT): ParserError(502, "bad_trace")}
    graph = _metric_graph(parser, _metric_fas(), _why_ranker(then="none"))
    snap = await _ask(graph, f"Откуда {METRIC} в 2027, до вводных?")
    text = snap.values["draft"]
    assert "Цепочка входа «Чистый долг»: Не удалось прочитать граф зависимостей." in text
    assert "Цепочка входа «EBITDA»" in text
    assert "trace:error:bad_trace" in snap.values["gaps"]
    assert f"trace_chain:{METRIC}:{NET_DEBT}" in snap.values["gaps"]
    assert snap.values["satisfactory"] is False


async def test_a_metric_trace_without_input_rows_has_no_chain_and_says_so() -> None:
    from tests.test_why_metric import _fas as why_fas
    from tests.test_why_metric import _trace, _why_ranker

    trace = _trace()
    for step in trace["steps"]:
        step["row_key"] = None
    graph = _metric_graph(_metric_parser(), why_fas(trace=trace), _why_ranker(then="none"))
    snap = await _ask(graph, f"Откуда {METRIC} в 2027, до вводных?")
    assert "Цепочку до вводных построить не из чего" in snap.values["draft"]
    assert f"trace_chain:{METRIC}:no_rows" in snap.values["gaps"]


async def test_a_catalog_failure_keeps_the_chain_by_row_key_and_says_labels_are_unread() -> None:
    from tests.test_why_metric import _why_ranker

    parser = _metric_parser()

    async def broken(job_id: str):
        raise ParserError(500, "catalog_boom")

    parser.list_rows = broken  # type: ignore[method-assign]
    graph = _metric_graph(parser, _metric_fas(), _why_ranker(then="none"))
    snap = await _ask(graph, f"Откуда {METRIC} в 2027, до вводных?")
    text = snap.values["draft"]
    assert f"Цепочка входа «{NET_DEBT}»" in text
    assert "Подписи строк не прочитаны" in text
    assert "Не удалось прочитать каталог книги." not in text
    assert {call["origin"] for call in parser.trace_calls} == {NET_DEBT, EBITDA}
    assert f"trace_chain:{METRIC}:catalog" in snap.values["gaps"]
    assert "catalog:error" in snap.values["gaps"]
    assert snap.values["satisfactory"] is False


def test_only_the_numbers_the_code_wrote_are_taken_from_a_chain_text() -> None:
    from finance_context_agent.graph import _chain_numbers

    text = (
        "Цепочка входа «Q3 2027 cash 77»\n\nПоказаны 5 из 9 найденных. "
        "Цепочка обрезана на глубине 8.\n\nЦепочка показана для 1 из 2 входов."
    )
    assert _chain_numbers(text) == ["5", "9", "8", "1", "2"]


async def test_the_chain_numbers_reach_the_check_without_the_whole_text() -> None:
    from tests.test_why_metric import _why_ranker

    graph = _metric_graph(_metric_parser(), _metric_fas(), _why_ranker(then="none"))
    snap = await _ask(graph, f"Откуда {METRIC} в 2027, до вводных?")
    literals = [x for calc in snap.values["calculations"] for x in calc.get("literals", [])]
    assert not any("Цепочка входа" in str(item) for item in literals)
