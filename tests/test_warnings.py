"""Поля ответа `warnings` (предупреждения сервиса анализа) и `assumptions` (что принял агент)."""

from __future__ import annotations

import logging
from types import SimpleNamespace
from typing import Any

import pytest
from langgraph.checkpoint.memory import InMemorySaver

from finance_context_agent.clients.fas import FasError
from finance_context_agent.clients.registry import MemoryBookRegistry, owner_key
from finance_context_agent.graph import _drop_metric_warnings, _merge_metric_replies, build_graph
from finance_context_agent.scope import SCOPE_REPLY
from finance_context_agent.session import message_completion, render_completion
from finance_context_agent.settings import Settings
from finance_context_agent.turn import new_turn_input, run_config
from tests import test_ask_user as ask_user
from tests import test_metric_turn as metric_turn
from tests import test_router as router
from tests.fakes import FakeParser, ScriptedModel

JOB = "job-1"
# Реальная форма предупреждений сервиса анализа: код и params, у dscr_reported есть params.message.
REPORTED_TEXT = (
    "Вариант pf не посчитан: не хватает cfads. Показан DSCR строки книги с пометкой reported."
)
REPORTED = {
    "code": "dscr_reported",
    "params": {"variant": "pf", "inputs": ["cfads"], "message": REPORTED_TEXT},
}
ABSENT = {"code": "input_absent", "params": {}}


def _item(metric: str, code: str, message: str | None) -> dict[str, Any]:
    return {"source": "fas", "metric": metric, "code": code, "message": message}


def _lines(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [record.getMessage() for record in caplog.records]


def _levels(caplog: pytest.LogCaptureFixture, level: int) -> list[str]:
    return [record.getMessage() for record in caplog.records if record.levelno == level]


# --- warnings из ответа ratios -------------------------------------------------------------


async def test_a_computed_metric_carries_both_warnings(
    caplog: pytest.LogCaptureFixture,
) -> None:
    analysis = metric_turn._analysis(
        [metric_turn._ratio("2015", 1.88)], warnings=[REPORTED, ABSENT]
    )
    graph = metric_turn._graph(metric_turn._fas(analysis), metric_turn._ranker())
    with caplog.at_level(logging.INFO, logger="finance_context_agent.graph"):
        snap = await metric_turn._turn(graph)
    assert snap.values["warnings"] == [
        _item("dscr", "dscr_reported", REPORTED_TEXT),
        _item("dscr", "input_absent", None),
    ]
    assert (
        "metric warnings metric=dscr count=2 codes=dscr_reported,input_absent without_message=1"
        in _lines(caplog)
    )
    # Подписи строк книги в логе не нужны.
    assert not any("не хватает" in line for line in _lines(caplog))


async def test_an_uncomputed_metric_carries_the_warnings() -> None:
    analysis = metric_turn._analysis([metric_turn._NOT_COMPUTED], warnings=[REPORTED])
    graph = metric_turn._graph(metric_turn._fas(analysis), metric_turn._ranker())
    snap = await metric_turn._turn(graph)
    assert snap.values["gaps"] == ["not_computed:dscr"]
    assert snap.values["warnings"] == [_item("dscr", "dscr_reported", REPORTED_TEXT)]


async def test_an_absent_period_carries_the_warnings() -> None:
    analysis = metric_turn._analysis([metric_turn._ratio("2015", 1.88)], warnings=[ABSENT])
    graph = metric_turn._graph(metric_turn._fas(analysis), metric_turn._ranker())
    snap = await metric_turn._turn(graph, "Какой DSCR в 2020?")
    assert any(gap.startswith("period_absent:") for gap in snap.values["gaps"])
    assert snap.values["warnings"] == [_item("dscr", "input_absent", None)]


async def test_a_service_question_pause_carries_the_warnings() -> None:
    analysis = metric_turn._analysis(
        [metric_turn._ABSENT],
        needs_input=[{"kind": "concept", "subject": "cfads"}],
        warnings=[REPORTED],
    )
    fas = metric_turn._fas(analysis)
    fas.question_list = [metric_turn._concept_question()]
    model = ScriptedModel().push_text("перевод")
    graph = metric_turn._graph(fas, metric_turn._ranker(), model, metric_turn._book())
    snap = await metric_turn._turn(graph)
    assert snap.next == ("ask_user",)
    assert snap.values["warnings"] == [_item("dscr", "dscr_reported", REPORTED_TEXT)]


async def test_a_recount_after_a_decision_replaces_the_warnings_of_that_metric() -> None:
    fas = ask_user._fas()
    fas.analyses["dscr"]["warnings"] = [REPORTED]
    fas.after_decision["dscr"]["warnings"] = [ABSENT]
    graph = ask_user._graph(fas, ask_user._ranker())
    paused = await ask_user._ask(graph)
    assert paused.values["warnings"] == [_item("dscr", "dscr_reported", REPORTED_TEXT)]
    done = await ask_user._reply(graph, "1")
    # Решение записано: устаревшее предупреждение того же показателя не остаётся.
    assert done.values["warnings"] == [_item("dscr", "input_absent", None)]


async def test_malformed_warning_items_are_skipped_with_a_log(
    caplog: pytest.LogCaptureFixture,
) -> None:
    analysis = metric_turn._analysis(
        [metric_turn._ratio("2015", 1.88)], warnings=["oops", {"params": {}}, ABSENT]
    )
    graph = metric_turn._graph(metric_turn._fas(analysis), metric_turn._ranker())
    with caplog.at_level(logging.INFO, logger="finance_context_agent.graph"):
        snap = await metric_turn._turn(graph)
    assert snap.values["warnings"] == [_item("dscr", "input_absent", None)]
    warned = _levels(caplog, logging.WARNING)
    assert "metric warnings malformed metric=dscr index=0" in warned
    assert "metric warnings malformed metric=dscr index=1" in warned
    assert (
        "metric warnings metric=dscr count=1 codes=input_absent without_message=1"
        in _lines(caplog)
    )


async def test_a_warnings_field_that_is_not_a_list_is_a_warning_log(
    caplog: pytest.LogCaptureFixture,
) -> None:
    analysis = metric_turn._analysis([metric_turn._ratio("2015", 1.88)], warnings="oops")
    graph = metric_turn._graph(metric_turn._fas(analysis), metric_turn._ranker())
    with caplog.at_level(logging.INFO, logger="finance_context_agent.graph"):
        snap = await metric_turn._turn(graph)
    assert snap.values["warnings"] == []
    assert "metric warnings malformed metric=dscr index=-1" in _levels(caplog, logging.WARNING)


@pytest.mark.parametrize("absent", [None, "missing"])
async def test_no_warnings_is_silent(absent: Any, caplog: pytest.LogCaptureFixture) -> None:
    analysis = metric_turn._analysis([metric_turn._ratio("2015", 1.88)])
    if absent is None:
        analysis["warnings"] = None
    graph = metric_turn._graph(metric_turn._fas(analysis), metric_turn._ranker())
    with caplog.at_level(logging.INFO, logger="finance_context_agent.graph"):
        snap = await metric_turn._turn(graph)
    assert snap.values["warnings"] == []
    assert not any(line.startswith("metric warnings") for line in _lines(caplog))


async def test_two_metrics_keep_the_warnings_of_both() -> None:
    fas = router._fas()
    fas.analyses["dscr"]["warnings"] = [REPORTED]
    fas.analyses["icr"]["warnings"] = [ABSENT]
    snap = await router._ask(router._graph(router._both(), fas=fas), "DSCR и ICR за 2016")
    assert snap.values["warnings"] == [
        _item("dscr", "dscr_reported", REPORTED_TEXT),
        _item("icr", "input_absent", None),
    ]


async def test_two_metrics_with_the_same_warning_text_do_not_double_it() -> None:
    # Повтор — одинаковые source, metric, code, message: у разных показателей это разные элементы,
    # а предупреждение первого, уже лежащее в состоянии второго, не удваивается.
    fas = router._fas()
    fas.analyses["dscr"]["warnings"] = [ABSENT]
    fas.analyses["icr"]["warnings"] = [ABSENT]
    snap = await router._ask(router._graph(router._both(), fas=fas), "DSCR и ICR за 2016")
    assert snap.values["warnings"] == [
        _item("dscr", "input_absent", None),
        _item("icr", "input_absent", None),
    ]


def test_the_merge_keeps_one_copy_of_a_repeated_warning_and_assumption() -> None:
    shared = _item("dscr", "input_absent", None)
    chosen = {"kind": "metric_chosen", "metric": "dscr"}
    first = {"draft": "a", "warnings": [shared], "assumptions": [chosen]}
    second = {
        "draft": "b",
        "warnings": [shared, _item("icr", "input_absent", None)],
        "assumptions": [chosen, {"kind": "metric_chosen", "metric": "icr"}],
    }
    merged = _merge_metric_replies(first, second, [])
    assert merged["warnings"] == [shared, _item("icr", "input_absent", None)]
    assert merged["assumptions"] == [chosen, {"kind": "metric_chosen", "metric": "icr"}]
    # Второй ответ мог не нести состояние первого: тогда предупреждения первого добавляются.
    bare = {"draft": "b", "warnings": [_item("icr", "input_absent", None)], "assumptions": []}
    merged = _merge_metric_replies(first, bare, [])
    assert merged["warnings"] == [shared, _item("icr", "input_absent", None)]
    assert merged["assumptions"] == [chosen]


# --- assumptions ---------------------------------------------------------------------------


async def test_a_metric_taken_by_the_router_is_an_assumption(
    caplog: pytest.LogCaptureFixture,
) -> None:
    ranker = router._ranker("metric", metric="dscr")
    with caplog.at_level(logging.INFO, logger="finance_context_agent.graph"):
        snap = await router._ask(router._graph(ranker, fas=router._fas()), "Какой DSCR за 2016?")
    assert snap.values["assumptions"] == [{"kind": "metric_chosen", "metric": "dscr"}]
    assert "assumption kind=metric_chosen metric=dscr" in _lines(caplog)


async def test_a_metric_taken_by_the_phase4_turn_is_an_assumption() -> None:
    analysis = metric_turn._analysis([metric_turn._ratio("2015", 1.88)])
    graph = metric_turn._graph(metric_turn._fas(analysis), metric_turn._ranker())
    snap = await metric_turn._turn(graph)
    assert {"kind": "metric_chosen", "metric": "dscr"} in snap.values["assumptions"]


async def test_the_second_metric_taken_by_the_router_is_an_assumption_too() -> None:
    snap = await router._ask(
        router._graph(router._both(), fas=router._fas()), "DSCR и ICR за 2016"
    )
    assert snap.values["assumptions"] == [
        {"kind": "metric_chosen", "metric": "dscr"},
        {"kind": "metric_chosen", "metric": "icr"},
    ]


async def test_a_metric_picked_by_a_person_in_the_menu_is_not_an_assumption() -> None:
    ranker = router._ranker(
        "metric", metric="dscr", metric_probabilities={"dscr": 0.40, "icr": 0.30}
    )
    graph = router._graph(ranker, fas=router._fas())
    await router._ask(graph, "Какой показатель?")
    snap = await router._reply(graph, "2")
    assert snap.values["draft"].startswith("icr\n\n| Период | Значение |")
    # Период в вопросе не назван, поэтому period_all есть; а выбор показателя допущением не стал.
    assert all(item["kind"] != "metric_chosen" for item in snap.values["assumptions"])


async def test_a_period_that_is_not_named_gives_period_all(
    caplog: pytest.LogCaptureFixture,
) -> None:
    analysis = metric_turn._analysis(
        [
            metric_turn._ratio("2015", 1.88),
            metric_turn._ratio("2016", 2.0, cell_ids=["Outputs!V14", "Outputs!V22"]),
        ]
    )
    analysis["citations"] += [
        metric_turn._citation("Outputs!V14", "130", "2016"),
        metric_turn._citation("Outputs!V22", "65", "2016"),
    ]
    graph = metric_turn._graph(metric_turn._fas(analysis), metric_turn._ranker())
    with caplog.at_level(logging.INFO, logger="finance_context_agent.graph"):
        snap = await metric_turn._turn(graph, "Какой DSCR?")
    assert {"kind": "period_all", "metric": "dscr", "periods": 2} in snap.values["assumptions"]
    assert "assumption kind=period_all metric=dscr" in _lines(caplog)


async def test_a_named_period_is_not_period_all() -> None:
    analysis = metric_turn._analysis(
        [metric_turn._ratio("2015", 1.88), metric_turn._ratio("2016", 2.0)]
    )
    graph = metric_turn._graph(metric_turn._fas(analysis), metric_turn._ranker())
    snap = await metric_turn._turn(graph)
    assert all(item["kind"] != "period_all" for item in snap.values["assumptions"])


async def test_a_single_option_path_ends_in_the_row_code(
    caplog: pytest.LogCaptureFixture,
) -> None:
    single = {"row": 0.40, "metric": 0.10, "other": 0.05}
    ranker = router._ranker("row", kind_probabilities=single)
    graph = router._graph(ranker, parser=router._traffic_parser())
    with caplog.at_level(logging.INFO, logger="finance_context_agent.graph"):
        snap = await router._ask(graph, "Покажи Traffic Evolution")
    assert "1000" in snap.values["draft"]
    assert snap.values["assumptions"] == [{"kind": "path_single_option", "path": "row"}]
    assert "assumption kind=path_single_option path=row" in _lines(caplog)


async def test_a_single_option_path_survives_the_model_loop() -> None:
    # Путь books отдаёт ход циклу модели: допущение живёт в состоянии, пока идут инструменты.
    single = {"books": 0.40, "metric": 0.10, "other": 0.05}
    ranker = router._ranker("books", kind_probabilities=single)
    model = ScriptedModel().push_tools([{"name": "list_books"}]).push_text("Книг нет.")
    snap = await router._ask(router._graph(ranker, model=model), "Какие есть книги?")
    assert snap.next == ()
    assert any(step.get("name") == "list_books" for step in snap.values["steps"])
    assert snap.values["assumptions"] == [{"kind": "path_single_option", "path": "books"}]


async def test_a_single_option_path_that_fell_back_to_the_rules_is_not_an_assumption(
    caplog: pytest.LogCaptureFixture,
) -> None:
    single = {"compare": 0.40, "metric": 0.10, "other": 0.05}
    ranker = router._ranker("compare", kind_probabilities=single)
    model = ScriptedModel().push_text("перевод")
    with caplog.at_level(logging.INFO, logger="finance_context_agent.graph"):
        snap = await router._ask(router._graph(ranker, model=model), "Сравни книги")
    assert snap.values["draft"].startswith("Не понял, какую строку")
    assert snap.values["assumptions"] == []
    assert "assumption dropped kind=path_single_option path=compare used=rules" in _lines(caplog)
    assert not any(line.startswith("assumption kind=") for line in _lines(caplog))


async def test_a_single_option_metric_that_fell_back_to_the_row_is_not_an_assumption(
    caplog: pytest.LogCaptureFixture,
) -> None:
    # Без сервиса анализа путь «показатель» не отвечает, ход идёт строкой.
    single = {"metric": 0.40, "row": 0.10, "other": 0.05}
    ranker = router._ranker("metric", kind_probabilities=single)
    graph = router._graph(ranker, parser=router._traffic_parser())
    with caplog.at_level(logging.INFO, logger="finance_context_agent.graph"):
        snap = await router._ask(graph, "Покажи Traffic Evolution")
    assert "1000" in snap.values["draft"]
    assert snap.values["assumptions"] == []
    assert "assumption dropped kind=path_single_option path=metric used=row" in _lines(caplog)


async def test_one_period_is_not_period_all() -> None:
    analysis = metric_turn._analysis([metric_turn._ratio("2015", 1.88)])
    graph = metric_turn._graph(metric_turn._fas(analysis), metric_turn._ranker())
    snap = await metric_turn._turn(graph, "Какой DSCR?")
    assert all(item["kind"] != "period_all" for item in snap.values["assumptions"])


_NOT_COMPUTED_AFTER = {
    "analysis_id": "a2",
    "result_data": {
        "ratios": [
            {
                "metric": "dscr",
                "period_id": "2015",
                "status": "not_computed",
                "reason": "grain_unknown",
            }
        ]
    },
    "citations": [],
    "needs_input": [],
}


async def test_a_clean_recount_that_is_not_computed_drops_the_old_warnings() -> None:
    fas = ask_user._fas()
    fas.analyses["dscr"]["warnings"] = [REPORTED]
    fas.after_decision["dscr"] = dict(_NOT_COMPUTED_AFTER)
    graph = ask_user._graph(fas, ask_user._ranker())
    paused = await ask_user._ask(graph)
    assert paused.values["warnings"] == [_item("dscr", "dscr_reported", REPORTED_TEXT)]
    done = await ask_user._reply(graph, "1")
    assert done.values["gaps"] == ["not_computed:dscr"]
    assert done.values["warnings"] == []


async def test_a_recount_without_an_analysis_drops_the_warnings_of_that_metric(
    caplog: pytest.LogCaptureFixture,
) -> None:
    for error in (FasError(409, "unsupported_builder_shape"), FasError(500, "internal")):
        fas = ask_user._fas()
        fas.analyses["dscr"]["warnings"] = [REPORTED]
        graph = ask_user._graph(fas, ask_user._ranker())
        await ask_user._ask(graph)
        fas.ratio_error_after_decision = error
        caplog.clear()
        with caplog.at_level(logging.INFO, logger="finance_context_agent.graph"):
            done = await ask_user._reply(graph, "1")
        assert done.values["warnings"] == []
        assert f"metric warnings dropped metric=dscr reason={error.code}" in _lines(caplog)


async def test_a_bad_body_after_a_decision_drops_the_warnings(
    caplog: pytest.LogCaptureFixture,
) -> None:
    fas = ask_user._fas()
    fas.analyses["dscr"]["warnings"] = [REPORTED]
    fas.after_decision["dscr"] = {"analysis_id": "a2", "result_data": ["x"], "citations": []}
    graph = ask_user._graph(fas, ask_user._ranker())
    await ask_user._ask(graph)
    with caplog.at_level(logging.INFO, logger="finance_context_agent.graph"):
        done = await ask_user._reply(graph, "1")
    assert done.values["warnings"] == []
    assert "metric warnings dropped metric=dscr reason=fas_bad_response" in _lines(caplog)


def test_dropping_keeps_the_warnings_of_other_metrics() -> None:
    other = _item("icr", "input_absent", None)
    kept = _drop_metric_warnings([_item("dscr", "input_absent", None), other], "dscr", "x")
    assert kept == [other]


async def test_a_confident_path_is_not_an_assumption() -> None:
    ranker = router._ranker("row")
    graph = router._graph(ranker, parser=router._traffic_parser())
    snap = await router._ask(graph, "Покажи Traffic Evolution")
    assert snap.values["assumptions"] == []
    assert snap.values["warnings"] == []


# --- новый ход, ответ клиенту, сверка --------------------------------------------------------


def test_a_new_turn_resets_both_fields() -> None:
    payload = new_turn_input("вопрос", JOB)
    assert payload["warnings"] == []
    assert payload["assumptions"] == []


def test_render_completion_gives_both_fields() -> None:
    warnings = [_item("dscr", "input_absent", None)]
    assumptions = [{"kind": "metric_chosen", "metric": "dscr"}]
    values = {"draft": "ответ", "warnings": warnings, "assumptions": assumptions}
    done = render_completion(SimpleNamespace(values=values, interrupts=(), tasks=()), thread_id="t")
    assert done["warnings"] == warnings
    assert done["assumptions"] == assumptions


def test_render_completion_defaults_to_empty_lists() -> None:
    done = render_completion(SimpleNamespace(values={}, interrupts=(), tasks=()), thread_id="t")
    assert done["warnings"] == []
    assert done["assumptions"] == []


def test_render_completion_keeps_the_fields_while_awaiting_the_user() -> None:
    warnings = [_item("dscr", "dscr_reported", REPORTED_TEXT)]
    values = {"user_question": "Какая строка?", "warnings": warnings, "assumptions": []}
    snapshot = SimpleNamespace(values=values, interrupts=["Какая строка?"], tasks=())
    done = render_completion(snapshot, thread_id="t")
    assert done["awaiting_user"] is True
    assert done["warnings"] == warnings
    assert done["assumptions"] == []


def test_a_message_completion_has_empty_fields() -> None:
    done = message_completion("Книга принята.", thread_id="t")
    assert done["warnings"] == []
    assert done["assumptions"] == []


def _bare_graph() -> Any:
    return build_graph(
        FakeParser(),
        ScriptedModel(),
        InMemorySaver(),
        Settings(_env_file=None),
        registry=MemoryBookRegistry({owner_key("local", "local"): [JOB]}),
        ranker=None,
        fas=None,
    )


async def _check_from(graph: Any, values: dict[str, Any]):
    """Запускает только узел check: состояние пишется «от имени» model."""
    config = run_config("t")
    await graph.aupdate_state(config, values, as_node="model")
    await graph.ainvoke(None, config, durability="sync")
    return await graph.aget_state(config)


async def test_check_keeps_the_fields_of_an_ordinary_answer() -> None:
    warnings = [_item("dscr", "input_absent", None)]
    assumptions = [{"kind": "metric_chosen", "metric": "dscr"}]
    values = {
        "question": "Привет",
        "draft": "Здравствуйте.",
        "warnings": warnings,
        "assumptions": assumptions,
    }
    snap = await _check_from(_bare_graph(), values)
    assert snap.values["draft"] == "Здравствуйте."
    assert snap.values["warnings"] == warnings
    assert snap.values["assumptions"] == assumptions


async def test_check_clears_the_fields_when_it_replaces_the_answer(
    caplog: pytest.LogCaptureFixture,
) -> None:
    values = {
        "question": "Какая погода?",
        "draft": "Сегодня 25 градусов и выручка 1000.",
        "outside": True,
        "warnings": [_item("dscr", "input_absent", None)],
        "assumptions": [{"kind": "path_single_option", "path": "row"}],
    }
    with caplog.at_level(logging.INFO, logger="finance_context_agent.graph"):
        snap = await _check_from(_bare_graph(), values)
    assert snap.values["draft"] == SCOPE_REPLY
    assert snap.values["warnings"] == []
    assert snap.values["assumptions"] == []
    assert any(line.startswith("check answer replaced") for line in _lines(caplog))

