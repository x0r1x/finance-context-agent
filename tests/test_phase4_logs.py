"""Логи фазы 4: каждая тихая ветка пишет строку с причиной, а текст вопроса в лог не попадает."""

from __future__ import annotations

import logging
from typing import Any

import httpx
import pytest
from langgraph.types import Command

from finance_context_agent.clients.fas import FasClient, FasError, FasPending
from finance_context_agent.clients.llm import ModelError
from finance_context_agent.clients.ranker import Margins, RankerClient
from finance_context_agent.settings import Settings
from finance_context_agent.turn import new_turn_input, run_config
from tests import test_ask_user as ask
from tests import test_metric_turn as metric
from tests.fakes import FakeFas, FakeRanker, ScriptedModel

# Ответ CLM «показатель назван»: вопрос не называет его дословно (docs §8).
NAMED_YES = {"named": ("yes", {"yes": 0.9, "no": 0.1})}

JOB = metric.JOB
SECRET = "СЕКРЕТНЫЙВОПРОС"


def _lines(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [record.getMessage() for record in caplog.records]


@pytest.fixture(autouse=True)
def _capture(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.INFO, logger="finance_context_agent")


async def test_skip_reason_without_the_analysis_service(caplog: pytest.LogCaptureFixture) -> None:
    model = ScriptedModel().push_text("Привет.")
    await metric._turn(
        metric._graph(None, FakeRanker().push("books", metric.BOOKS), model), "Привет"
    )
    assert "metric skip reason=no_fas" in _lines(caplog)


async def test_skip_reason_without_the_ranker(caplog: pytest.LogCaptureFixture) -> None:
    model = ScriptedModel().push_text("Привет.")
    await metric._turn(metric._graph(metric._fas(), None, model), "Привет")
    assert "metric skip reason=no_ranker" in _lines(caplog)


async def test_skip_reason_without_a_book(caplog: pytest.LogCaptureFixture) -> None:
    graph = metric._graph(metric._fas(), metric._ranker(), ScriptedModel().push_text("Привет."))
    await graph.ainvoke(new_turn_input("Привет", None), run_config("t"), durability="sync")
    assert "metric skip reason=no_book" in _lines(caplog)


async def test_skip_reason_after_a_declined_menu(caplog: pytest.LogCaptureFixture) -> None:
    graph = metric._graph(metric._fas(), metric._ranker(), ScriptedModel().push_text("Привет."))
    payload = {**new_turn_input("Привет", JOB), "metric_declined": True}
    await graph.ainvoke(payload, run_config("t"), durability="sync")
    assert "metric skip reason=declined" in _lines(caplog)


async def test_skip_reason_with_an_empty_catalog(caplog: pytest.LogCaptureFixture) -> None:
    graph = metric._graph(
        FakeFas(), FakeRanker().push("books", metric.BOOKS), ScriptedModel().push_text("Привет.")
    )
    await metric._turn(graph, "Привет")
    assert "metric skip reason=empty_catalog" in _lines(caplog)


async def test_a_failing_catalog_is_logged_and_the_row_turn_goes_on(
    caplog: pytest.LogCaptureFixture,
) -> None:
    fas = metric._fas(metric._analysis([metric._ratio("2015", 1.5)]))
    fas.error = FasError(429, "rate_limited")
    model = ScriptedModel().push_text("Привет.")
    ranker = FakeRanker().push("books", metric.BOOKS)
    await metric._turn(metric._graph(fas, ranker, model), "Привет")
    assert "metric catalog unavailable status=429 code=rate_limited" in _lines(caplog)


async def test_a_card_without_a_definition_is_logged(caplog: pytest.LogCaptureFixture) -> None:
    fas = metric._fas(metric._analysis([metric._ratio("2015", 1.5)]))
    fas.metrics["icr"]["definition"] = ""
    await metric._turn(metric._graph(fas, metric._ranker()), "Какой DSCR?")
    assert "metric card skipped metric=icr reason=no_definition" in _lines(caplog)


async def test_a_ranker_failure_is_logged_without_the_question(
    caplog: pytest.LogCaptureFixture,
) -> None:
    fas = metric._fas(metric._analysis([metric._ratio("2015", 1.5)]))
    ranker = FakeRanker().push("books", metric.BOOKS).fail()
    model = ScriptedModel().push_text("перевод")
    await metric._turn(metric._graph(fas, ranker, model, metric._book()), f"{SECRET} DSCR")
    lines = _lines(caplog)
    assert "metric clm failed error=ModelError:boom" in lines


@pytest.mark.parametrize(
    ("kind", "probs", "reason"),
    [
        ("other", {"dscr": 0.9, "icr": 0.05}, "kind_not_metric"),
        ("metric", {"dscr": 0.16, "icr": 0.15}, "no_leader"),
    ],
)
async def test_a_metric_that_was_not_chosen_says_why(
    kind: str, probs: dict[str, float], reason: str, caplog: pytest.LogCaptureFixture
) -> None:
    fas = metric._fas(metric._analysis([metric._ratio("2015", 1.5)]))
    ranker = metric._ranker("dscr", probs, kind=kind)
    await metric._turn(metric._graph(fas, ranker, ScriptedModel().push_text("Привет.")), "Привет")
    assert f"metric not_chosen reason={reason}" in _lines(caplog)


async def test_a_deferred_outcome_dropped_for_a_row_is_logged(
    caplog: pytest.LogCaptureFixture,
) -> None:
    fas = metric._fas(metric._analysis([metric._NOT_COMPUTED]))
    await metric._turn(
        metric._graph(
            fas, metric._ranker().push_answers(NAMED_YES), ScriptedModel(), metric._row_book()
        ),
        "Какой EBITDA?",
    )
    assert "metric reply dropped reason=row_found kind=gap" in _lines(caplog)


async def test_a_deferred_menu_dropped_for_a_row_is_logged(
    caplog: pytest.LogCaptureFixture,
) -> None:
    fas = metric._fas(metric._analysis([metric._ratio("2015", 1.5)]))
    ranker = metric._ranker("dscr", {"dscr": 0.40, "icr": 0.30})
    await metric._turn(
        metric._graph(fas, ranker, ScriptedModel(), metric._row_book()), "Какой EBITDA?"
    )
    assert "metric ask dropped reason=row_found" in _lines(caplog)


async def test_a_menu_dropped_when_the_row_turn_is_not_for_the_question(
    caplog: pytest.LogCaptureFixture,
) -> None:
    fas = metric._fas(metric._analysis([metric._ratio("2015", 1.5)]))
    ranker = metric._ranker("dscr", {"dscr": 0.40, "icr": 0.30})
    model = ScriptedModel().push_text("Привет.")
    await metric._turn(metric._graph(fas, ranker, model, metric._book()), "Привет")
    assert "metric ask dropped reason=row_none" in _lines(caplog)


async def test_a_values_reply_is_logged(caplog: pytest.LogCaptureFixture) -> None:
    second = metric._ratio("2016", 2.0, cell_ids=["Outputs!V14"])
    analysis = metric._analysis([metric._ratio("2015", 1.5), second])
    analysis["citations"].append(metric._citation("Outputs!V14", "130", "2016"))
    await metric._turn(metric._graph(metric._fas(analysis), metric._ranker()), "Какой DSCR?")
    assert "metric reply values metric=dscr periods=2" in _lines(caplog)
    assert not any(line.startswith("metric row unconfirmed") for line in _lines(caplog))


async def test_a_service_failure_that_is_raised_is_logged(caplog: pytest.LogCaptureFixture) -> None:
    fas = _menu_choice_fas()
    graph = metric._graph(
        fas,
        metric._ranker("dscr", {"dscr": 0.40, "icr": 0.30}),
        ScriptedModel().push_text("перевод"),
        metric._book(),
    )
    await metric._turn(graph, "Какой DSCR?")
    ask_graph = graph

    async def ratios(user: str, job_id: str, metrics: list[str], *, key: str) -> dict[str, Any]:
        raise FasError(500, "boom", unavailable=True)

    fas.ratios = ratios  # type: ignore[method-assign]
    with pytest.raises(FasError):
        await ask_graph.ainvoke(Command(resume="1"), run_config("t"), durability="sync")
    assert "metric ratios failed status=500 code=boom" in _lines(caplog)


def _menu_choice_fas() -> FakeFas:
    return metric._fas(metric._analysis([metric._ratio("2015", 1.5)]))


async def test_pending_and_shape_outcomes_are_logged(caplog: pytest.LogCaptureFixture) -> None:
    fas = metric._fas(metric._analysis([metric._ratio("2015", 1.5)]))
    fas.pending = 1
    await metric._turn(metric._graph(fas, metric._ranker()), "Какой DSCR?")
    assert "metric ratios pending code=deadline_exceeded" in _lines(caplog)


async def test_no_service_question_is_logged(caplog: pytest.LogCaptureFixture) -> None:
    analysis = metric._analysis(
        [metric._ABSENT], needs_input=[{"kind": "concept", "subject": "cfads"}]
    )
    fas = metric._fas(analysis)
    fas.question_list = []
    await metric._turn(metric._graph(fas, metric._ranker()), "Какой DSCR?")
    assert "fas ask none metric=dscr subjects=cfads questions=0" in _lines(caplog)


async def test_no_missing_input_skips_the_service_question(
    caplog: pytest.LogCaptureFixture,
) -> None:
    fas = metric._fas(metric._analysis([metric._NOT_COMPUTED]))
    await metric._turn(metric._graph(fas, metric._ranker()), "Какой DSCR?")
    assert "fas ask skipped metric=dscr reason=no_missing_input" in _lines(caplog)


async def test_an_answer_that_is_not_a_choice_closes_the_pause_with_a_log(
    caplog: pytest.LogCaptureFixture,
) -> None:
    fas = ask._fas()
    ranker = ask._ranker().push("books", ask.BOOKS).push_metric("dscr", ask.DSCR, kind="other")
    graph = ask._graph(fas, ranker, ask._row_miss().push_text("Привет."))
    await ask._ask(graph)
    await ask._reply(graph, f"{SECRET} совсем другое")
    lines = _lines(caplog)
    assert "ask closed reason=not_a_choice kind=concept_pick mode=-" in lines
    assert not any(SECRET in line for line in lines)


async def test_a_declined_metric_menu_is_logged(caplog: pytest.LogCaptureFixture) -> None:
    fas = ask._menu_fas()
    ranker = ask._menu_ranker().push("books", ask.BOOKS)
    graph = ask._graph(fas, ranker, ask._row_miss().push_text("перевод"))
    await ask._ask(graph)
    await ask._reply(graph, "0")
    assert "ask closed reason=declined kind=metric_pick mode=-" in _lines(caplog)


async def test_a_picked_option_is_logged(caplog: pytest.LogCaptureFixture) -> None:
    fas = ask._fas()
    graph = ask._graph(fas, ask._ranker())
    await ask._ask(graph)
    await ask._reply(graph, "2")
    assert "ask answered kind=concept_pick choice=set" in _lines(caplog)


async def test_the_question_never_reaches_the_metric_logs(caplog: pytest.LogCaptureFixture) -> None:
    fas = metric._fas(metric._analysis([metric._NOT_COMPUTED]))
    model = ScriptedModel().push_text("перевод")
    ranker = metric._ranker("dscr", {"dscr": 0.40, "icr": 0.30})
    await metric._turn(metric._graph(fas, ranker, model, metric._book()), f"{SECRET} DSCR?")
    assert not any(SECRET in line for line in _lines(caplog))


# ---- клиенты ----


def _fas_client(handler) -> FasClient:  # type: ignore[no-untyped-def]
    async def no_sleep(seconds: float) -> None:
        return None

    http = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    return FasClient("http://fas", client=http, wait=0.6, sleep=no_sleep)


async def test_the_fas_client_logs_a_pending_summary(caplog: pytest.LogCaptureFixture) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        body = {"code": "deadline_exceeded", "retryable": True, "retry_after": 1}
        return httpx.Response(504, json=body)

    fas = _fas_client(handler)
    with pytest.raises(FasPending):
        await fas.questions("u", "job-1")
    line = next(line for line in _lines(caplog) if line.startswith("fas pending "))
    assert "method=GET" in line
    assert "path=/v1/books/job-1/questions" in line
    assert "waited_ms=" in line
    assert "last=504:deadline_exceeded" in line


async def test_the_fas_client_logs_unavailable(caplog: pytest.LogCaptureFixture) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("boom")

    fas = _fas_client(handler)
    with pytest.raises(FasError):
        await fas.questions("u", "job-1")
    assert any(
        line.startswith("fas unavailable method=GET path=/v1/books/job-1/questions")
        and "reason=ConnectError" in line
        for line in _lines(caplog)
    )


async def test_the_fas_client_logs_a_refusal(caplog: pytest.LogCaptureFixture) -> None:
    fas = _fas_client(
        lambda request: httpx.Response(409, json={"code": "unsupported_builder_shape"})
    )
    with pytest.raises(FasError):
        await fas.ratios("u", "job-1", ["dscr"], key="k-1")
    assert any(
        line.startswith("fas refused method=POST")
        and "status=409" in line
        and "code=unsupported_builder_shape" in line
        for line in _lines(caplog)
    )


async def test_a_failed_operation_is_logged(caplog: pytest.LogCaptureFixture) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "POST":
            return httpx.Response(202, json={"id": "op1", "status": "running"})
        return httpx.Response(200, json={"status": "failed"})

    fas = _fas_client(handler)
    with pytest.raises(FasError):
        await fas.ratios("u", "job-1", ["dscr"], key="k-1")
    assert "fas operation ended id=op1 status=failed" in _lines(caplog)


async def test_choose_many_failure_is_logged(caplog: pytest.LogCaptureFixture) -> None:
    http = httpx.AsyncClient(transport=httpx.MockTransport(lambda r: httpx.Response(500)))
    margins = Margins.from_settings(Settings(_env_file=None))
    ranker = RankerClient("http://clm/v1/systemone", "", "clm", http, margins=margins)
    with pytest.raises(ModelError):
        await ranker.choose_many("вопрос", {"kind": ("?", {"a": "a"}), "metric": ("?", {"b": "b"})})
    assert any(
        line.startswith("ranker choose_many failed questions=kind+metric")
        for line in _lines(caplog)
    )
    assert not any("вопрос" in line for line in _lines(caplog))
