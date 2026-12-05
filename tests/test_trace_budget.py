"""Шаг 8 и 9 фазы 6в: цепочка «откуда» у списка показателей идёт в пределах бюджета хода.

Каждая секция трассы показателя (``fas.metric_trace``, замечания, цепочка входов) стоит вызовов
сервиса анализа и парсера. Сверх потолка секция не строится, и ответ говорит об этом
(``trace_chain:<id>:skipped``), а не молчит.
"""

from __future__ import annotations

import copy
import logging

import pytest
from langgraph.checkpoint.memory import InMemorySaver

from finance_context_agent.clients.registry import MemoryBookRegistry, owner_key
from finance_context_agent.graph import build_graph
from finance_context_agent.settings import Settings
from tests.fakes import FakeFas, FakeParser, FakeRanker, ScriptedModel
from tests.test_trace_chain import BOOKS, JOB, METRIC, _ask, _metric_fas, _metric_parser

SECOND = "icr"
QUESTION = f"Откуда {METRIC} и {SECOND} в 2027, до вводных?"


@pytest.fixture(autouse=True)
def _capture(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.INFO, logger="finance_context_agent")


def _two_metric_fas() -> FakeFas:
    fas = _metric_fas()
    fas.add_metric(SECOND, "Коэффициент покрытия процентов")
    analysis = copy.deepcopy(fas.analyses[METRIC])
    for row in analysis["result_data"]["ratios"]:
        row["metric"] = SECOND
    fas.analyses[SECOND] = analysis
    trace = copy.deepcopy(fas.traces[METRIC])
    trace["metric"] = SECOND
    fas.traces[SECOND] = trace
    return fas


def _graph(parser: FakeParser, fas: FakeFas, settings: Settings):
    ranker = (
        FakeRanker()
        .push("books", BOOKS)
        .push_route("metric", metric=METRIC, then="metric", more=[])
    )
    return build_graph(
        parser,
        ScriptedModel(),
        InMemorySaver(),
        settings,
        registry=MemoryBookRegistry({owner_key("local", "local"): [JOB]}),
        ranker=ranker,
        fas=fas,
    )


def test_a_section_costs_the_service_calls_and_the_chain_calls() -> None:
    settings = Settings(_env_file=None)
    section = settings.why_worst() + settings.chain_worst(settings.trace_chain_inputs)
    labels = settings.parser_timeout_sec  # каталог строк для подписей предметов, один раз
    assert settings.why_worst() == 3 * settings.fas_wait_sec
    base = settings.metric_list_worst(2, 1, 1)
    assert settings.metric_list_worst(2, 1, 1, chain=1) == base + section + labels
    assert settings.metric_list_worst(2, 1, 1, chain=2) == base + 2 * section + labels
    # Раньше секции считались как «0 или 1»: True по-прежнему одна секция.
    assert settings.metric_list_worst(2, 1, 1, chain=True) == base + section + labels


def test_the_section_ceiling_is_the_largest_count_under_the_lock() -> None:
    settings = Settings(_env_file=None)
    for lock in (600, 900, 1500, 2400, 5000):
        tuned = Settings(_env_file=None, lock_ttl_sec=lock)
        limit = tuned.sections_limit(4, 1, 1)
        assert 1 <= limit <= 4
        fits = tuned.metric_list_worst(4, 1, 1, chain=limit) < lock
        assert fits or limit == 1
        if limit < 4:
            assert tuned.metric_list_worst(4, 1, 1, chain=limit + 1) >= lock
    # Одна секция есть всегда: первый показатель считается без условий.
    assert settings.sections_limit(1, 1, 1) == 1
    assert settings.sections_limit(0, 1, 1) == 1


async def test_a_second_metric_over_the_section_ceiling_is_named_and_not_built(
    caplog: pytest.LogCaptureFixture,
) -> None:
    fas = _two_metric_fas()
    parser = _metric_parser()
    snap = await _ask(_graph(parser, fas, Settings(_env_file=None, router_enabled=True)), QUESTION)
    text = snap.values["draft"]
    assert [call["metric"] for call in fas.trace_calls] == [METRIC]
    assert f"Цепочку «откуда» для {SECOND} не строил" in text
    assert f"trace_chain:{SECOND}:skipped" in snap.values["gaps"]
    assert snap.values["satisfactory"] is False
    assert f"trace chain skipped metric={SECOND} reason=ceiling limit=1 kind=chain" in [
        r.getMessage() for r in caplog.records
    ]


async def test_every_metric_gets_its_chain_when_the_budget_allows() -> None:
    fas = _two_metric_fas()
    parser = _metric_parser()
    settings = Settings(_env_file=None, router_enabled=True, lock_ttl_sec=5000)
    snap = await _ask(_graph(parser, fas, settings), QUESTION)
    assert sorted(call["metric"] for call in fas.trace_calls) == sorted([METRIC, SECOND])
    assert "не строил" not in snap.values["draft"]
    assert not [gap for gap in snap.values["gaps"] if gap.endswith(":skipped")]


async def test_a_plain_second_metric_has_no_chain_and_no_note() -> None:
    fas = _two_metric_fas()
    snap = await _ask(
        _graph(_metric_parser(), fas, Settings(_env_file=None, router_enabled=True)),
        f"Покажи {METRIC} и {SECOND} в 2027",
    )
    assert fas.trace_calls == []
    assert "не строил" not in snap.values["draft"]


# --- шаг 9: «почему X упал в 2028, а Y в 2027 нет» — две части, разбор по каждой ------------------

TWO_WHY = f"Почему {METRIC} упал в 2028, а {SECOND} в 2027 нет?"


def _why_graph(fas: FakeFas, settings: Settings):
    ranker = (
        FakeRanker()
        .push("books", BOOKS)
        .push_route("metric", metric=METRIC, then="why", more=[])
    )
    return build_graph(
        _metric_parser(),
        ScriptedModel(),
        InMemorySaver(),
        settings,
        registry=MemoryBookRegistry({owner_key("local", "local"): [JOB]}),
        ranker=ranker,
        fas=fas,
    )


async def test_each_part_of_a_why_question_gets_its_own_breakdown_for_its_own_period() -> None:
    fas = _two_metric_fas()
    settings = Settings(_env_file=None, router_enabled=True, lock_ttl_sec=5000)
    snap = await _ask(_why_graph(fas, settings), TWO_WHY)
    text = snap.values["draft"]
    assert sorted(call["metric"] for call in fas.trace_calls) == sorted([METRIC, SECOND])
    assert f"Разложение {METRIC} по входам" in text
    assert f"Разложение {SECOND} по входам" in text
    # Периоды частей свои: у первой 2028 (значение 2.00), у второй 2027 (2.50).
    first, second = text.split(f"Разложение {SECOND} по входам")[0], text.split(
        f"Разложение {SECOND} по входам"
    )[1]
    assert "| 2028 | 2.00 |" in first and "| 2027 |" not in first.split("Разложение")[0]
    assert "| 2027 | 2.50 |" in second
    assert not [gap for gap in snap.values["gaps"] if "not_shown" in gap or "skipped" in gap]


async def test_a_why_part_over_the_budget_is_named_and_not_hidden_silently() -> None:
    fas = _two_metric_fas()
    snap = await _ask(
        _why_graph(fas, Settings(_env_file=None, router_enabled=True)), TWO_WHY
    )
    text = snap.values["draft"]
    assert [call["metric"] for call in fas.trace_calls] == [METRIC]
    assert f"Разбор «почему» для {SECOND} не строил" in text
    assert f"trace_chain:{SECOND}:skipped" in snap.values["gaps"]
    assert snap.values["satisfactory"] is False
