"""Пустой код ошибки соседа в логах новых веток фазы 6 печатается как ``code=-``.

Класс из ревью #31: у сбоя бывает пустой код (``{"error": ""}``), а строка лога
``code=`` без значения не отличить от обрезанной. Тесты повторяют существующие ветки
с ``FasError(status, "")`` и ``ParserError(status, "")``.
"""

from __future__ import annotations

import logging
from typing import Any

import pytest

from finance_context_agent.clients.fas import FasError, FasPending
from finance_context_agent.clients.parser import ParserError
from finance_context_agent.turn import new_turn_input, run_config
from tests import test_ask_user as ask_user
from tests import test_compare_books as books
from tests import test_compare_periods as periods
from tests import test_router as router
from tests import test_row_logs as row_logs
from tests import test_warnings as warnings_
from tests import test_why_metric as why
from tests.fakes import FakeFas, FakeRanker, ScriptedModel

GRAPH_LOGGER = "finance_context_agent.graph"


def _lines(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [record.getMessage() for record in caplog.records if record.levelno >= logging.WARNING]


async def test_compare_other_failed_on_a_book_search_prints_a_dash(
    caplog: pytest.LogCaptureFixture,
) -> None:
    with caplog.at_level(logging.INFO, logger=GRAPH_LOGGER):
        await books._ask(books._fas(), books.ASK, list_error=ParserError(503, ""))
    assert "compare other failed reason=parser status=503 code=-" in _lines(caplog)


async def test_compare_other_failed_on_a_ready_books_list_prints_a_dash(
    caplog: pytest.LogCaptureFixture,
) -> None:
    with caplog.at_level(logging.INFO, logger=GRAPH_LOGGER):
        await books._ask(
            books._fas(),
            "Сравни DSCR с ghost.xlsx, old.xlsx и new.xlsx",
            list_error=ParserError(503, ""),
            settings=books.Settings(_env_file=None, router_enabled=True, lock_ttl_sec=1200),
        )
    assert "compare other failed reason=parser status=503 code=-" in _lines(caplog)


async def test_compare_other_failed_on_the_ratios_of_book_b_prints_a_dash(
    caplog: pytest.LogCaptureFixture,
) -> None:
    fas = books._fas()
    fas.job_errors[books.B] = FasError(503, "")
    with caplog.at_level(logging.INFO, logger=GRAPH_LOGGER):
        await books._ask(fas, books.ASK)
    assert "compare other failed status=503 code=-" in _lines(caplog)


async def test_compare_unit_unknown_prints_a_dash(caplog: pytest.LogCaptureFixture) -> None:
    fas = books._fas()

    async def broken(*args: Any, **kwargs: Any) -> dict[str, Any]:
        raise FasError(503, "", unavailable=True)

    fas.metric = broken  # type: ignore[method-assign]
    with caplog.at_level(logging.INFO, logger=GRAPH_LOGGER):
        await books._ask(fas, books.ASK)
    assert "compare unit unknown status=503 code=-" in _lines(caplog)


async def test_why_trace_failed_prints_a_dash(caplog: pytest.LogCaptureFixture) -> None:
    fas = why._fas()
    fas.trace_error = FasError(500, "", unavailable=True)
    with caplog.at_level(logging.INFO, logger=GRAPH_LOGGER):
        await why._ask(fas, why.NAMED)
    assert f"why trace failed metric={why.METRIC} status=500 code=-" in _lines(caplog)


async def test_why_findings_failed_prints_a_dash(caplog: pytest.LogCaptureFixture) -> None:
    fas = why._fas()
    fas.findings_error = FasError(503, "", unavailable=True)
    with caplog.at_level(logging.INFO, logger=GRAPH_LOGGER):
        await why._ask(fas, why.NAMED)
    assert "why findings failed status=503 code=-" in _lines(caplog)


async def test_why_findings_pending_prints_a_dash(caplog: pytest.LogCaptureFixture) -> None:
    fas = why._fas()
    fas.findings_error = FasPending(202, "")
    with caplog.at_level(logging.INFO, logger=GRAPH_LOGGER):
        await why._ask(fas, why.NAMED)
    assert "why findings pending status=202 code=-" in _lines(caplog)


async def test_why_rule_titles_failed_prints_a_dash(caplog: pytest.LogCaptureFixture) -> None:
    fas = why._fas()
    fas.titles_error = FasError(503, "", unavailable=True)
    with caplog.at_level(logging.INFO, logger=GRAPH_LOGGER):
        await why._ask(fas, why.NAMED)
    assert "why rule_titles failed status=503 code=-" in _lines(caplog)


async def test_a_why_kind_fas_error_fallback_prints_a_dash(
    caplog: pytest.LogCaptureFixture,
) -> None:
    fas = why._fas()

    async def broken(*args: Any, **kwargs: Any) -> dict[str, Any]:
        raise FasError(503, "", unavailable=True)

    fas.ratios = broken  # type: ignore[method-assign]
    # Показатель назван (CLM подтвердил): без этого шаг «назван ли» бросил бы его до вызова сервиса.
    ranker = (
        FakeRanker()
        .push("books", why.BOOKS)
        .push_route("why", metric=why.METRIC)
        .push_answers({"named": ("yes", {"yes": 0.9, "no": 0.1})})
    )
    model = ScriptedModel().push_text("перевод")
    with caplog.at_level(logging.INFO, logger=GRAPH_LOGGER):
        await why._ask(fas, "Почему всё так?", ranker, model)
    assert "router path=why fallback=influence reason=fas_error status=503 code=-" in _lines(caplog)


async def test_a_compare_kind_fas_error_fallback_prints_a_dash(
    caplog: pytest.LogCaptureFixture,
) -> None:
    fas = periods._fas()

    async def broken(*args: Any, **kwargs: Any) -> dict[str, Any]:
        raise FasError(503, "", unavailable=True)

    fas.ratios = broken  # type: ignore[method-assign]
    model = ScriptedModel().push_text("перевод")
    with caplog.at_level(logging.INFO, logger=GRAPH_LOGGER):
        await periods._ask(
            fas,
            "Сравни DSCR 2026 и 2027",
            periods._kind_compare(metric=periods.METRIC),
            model,
        )
    assert "router path=compare fallback=rules reason=fas_error status=503 code=-" in _lines(caplog)


async def test_a_failed_scalar_context_read_prints_a_dash(
    caplog: pytest.LogCaptureFixture,
) -> None:
    parser = row_logs._scalar_parser(context=row_logs._context())

    async def broken(job_id: str) -> dict[str, Any]:
        raise ParserError(503, "")

    parser.get_context = broken  # type: ignore[method-assign]
    await row_logs._read(parser)
    assert "row scalar context failed status=503 code=- fallback=no_scalar" in _lines(caplog)


async def test_a_recount_failure_with_an_empty_code_drops_the_warnings_with_a_dash(
    caplog: pytest.LogCaptureFixture,
) -> None:
    fas = ask_user._fas()
    fas.analyses["dscr"]["warnings"] = [warnings_.REPORTED]
    graph = ask_user._graph(fas, ask_user._ranker())
    await ask_user._ask(graph)
    fas.ratio_error_after_decision = FasError(500, "")
    caplog.clear()
    with caplog.at_level(logging.INFO, logger=GRAPH_LOGGER):
        await ask_user._reply(graph, "1")
    messages = [record.getMessage() for record in caplog.records]
    assert "metric warnings dropped metric=dscr reason=-" in messages


async def test_an_unknown_mode_with_then_none_keeps_the_note_and_the_gap(
    caplog: pytest.LogCaptureFixture,
) -> None:
    # then=none — «второй части нет»: строка о неизвестном режиме не должна теряться.
    graph = periods._menu_graph()
    config = run_config("t")
    turn = new_turn_input("DSCR в 2026 и в 2027", periods.JOB)
    await graph.ainvoke(turn, config, durability="sync")
    paused = await graph.aget_state(config)
    ask = {**paused.values["ask"], "mode": "bogus", "then": "none"}
    await graph.aupdate_state(config, {"ask": ask})
    with caplog.at_level(logging.INFO, logger=GRAPH_LOGGER):
        snap = await periods._reply(graph, "1")
    assert "Вторую часть вопроса спросите отдельно." in snap.values["draft"]
    assert "then_unanswered:bogus" in snap.values["gaps"]
    assert "ask mode unknown mode=bogus" in _lines(caplog)


async def test_a_path_menu_with_then_none_gives_an_answer_without_a_second_part(
    caplog: pytest.LogCaptureFixture,
) -> None:
    ranker = router._ranker("metric", kind_probabilities=router._UNSURE)
    graph = router._graph(ranker, parser=router._traffic_parser())
    await router._ask(graph, "Покажи Traffic Evolution")
    paused = await graph.aget_state(run_config("t"))
    await graph.aupdate_state(run_config("t"), {"ask": {**paused.values["ask"], "then": "none"}})
    with caplog.at_level(logging.INFO, logger=GRAPH_LOGGER):
        snap = await router._reply(graph, "2")
    assert "1000" in snap.values["draft"]
    assert not any(str(gap).startswith("then_unanswered") for gap in snap.values["gaps"])
    assert "Вторую часть вопроса спросите отдельно." not in snap.values["draft"]
    assert not any("then=none" in line or "then unknown" in line for line in _lines(caplog))


async def test_a_failed_metric_card_prints_a_dash(caplog: pytest.LogCaptureFixture) -> None:
    fas = periods._paused_fas()
    fas.analyses[periods.METRIC] = fas.after_decision[periods.METRIC]

    async def broken(*args: Any, **kwargs: Any) -> dict[str, Any]:
        raise FasError(503, "", unavailable=True)

    fas.metric = broken  # type: ignore[method-assign]
    ranker = periods._then_compare(metric_probabilities={"dscr": 0.40, "icr": 0.30})
    graph = periods._graph(ranker, fas, ScriptedModel().push_text("перевод"))
    turn = new_turn_input("DSCR в 2026 и в 2027", periods.JOB)
    await graph.ainvoke(turn, run_config("t"), durability="sync")
    with caplog.at_level(logging.INFO, logger=GRAPH_LOGGER):
        await periods._reply(graph, "1")
    assert any(
        line.startswith("metric card skipped metric=") and line.endswith("code=-")
        for line in _lines(caplog)
    )


async def test_a_failed_second_metric_prints_a_dash(caplog: pytest.LogCaptureFixture) -> None:
    class FailingSecond(FakeFas):
        async def ratios(self, user, job_id, metrics, *, key):
            if metrics == ["icr"]:
                raise FasError(500, "")
            return await super().ratios(user, job_id, metrics, key=key)

    fas = FailingSecond()
    fas.metrics = router._fas().metrics
    fas.analyses = router._fas().analyses
    with caplog.at_level(logging.INFO, logger=GRAPH_LOGGER):
        await router._ask(router._graph(router._both(), fas=fas), "DSCR и ICR за 2016")
    assert "router then_metric failed metric=icr status=500 code=-" in _lines(caplog)


async def test_a_failed_trace_prints_a_dash(caplog: pytest.LogCaptureFixture) -> None:
    from tests import test_graph as graph_tests

    parser = graph_tests._influence_parser(
        [graph_tests._value_row("ebitda", "EBITDA")], graph_tests._trace([], [])
    )
    parser.trace_error = ParserError(500, "")
    with caplog.at_level(logging.WARNING, logger=GRAPH_LOGGER):
        await graph_tests._turn(
            graph_tests._graph(parser, ScriptedModel()), "На что влияет EBITDA?"
        )
    assert any(
        line.startswith("trace ") and " failed job_id=job-1" in line and line.endswith("code=-")
        for line in _lines(caplog)
    )


async def test_a_rows_catalog_failure_with_an_empty_code_prints_a_dash(
    caplog: pytest.LogCaptureFixture,
) -> None:
    from tests import test_metric_or_row as mor

    parser = mor._book(mor.DSCR_ROW)

    async def broken(job_id: str) -> list[dict[str, Any]]:
        raise ParserError(500, "")

    parser.list_rows = broken  # type: ignore[method-assign]
    await mor._ask(mor._graph(mor._router(), fas=mor._fas(), parser=parser), mor.ASK_ROW)
    assert (
        "router metric_or_row skipped reason=rows_unavailable status=500 code=- catalog=0 named=0"
    ) in _lines(caplog)


def test_the_metric_or_row_menu_drops_then_none() -> None:
    from finance_context_agent.routing import metric_or_row_ask

    ask = metric_or_row_ask({"dscr": "DSCR"}, "dscr", ["Строка"], cap=8, then="none")
    assert "then" not in ask
