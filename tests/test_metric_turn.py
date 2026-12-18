"""Ход метрики: значения из сервиса анализа, таблица, цитаты, отказы."""

from __future__ import annotations

import logging
from typing import Any

import pytest
from httpx import ASGITransport, AsyncClient
from langgraph.checkpoint.memory import InMemorySaver

from finance_context_agent.app import create_app
from finance_context_agent.clients.fas import FasError
from finance_context_agent.clients.llm import ModelError
from finance_context_agent.clients.lock import MemoryThreadLock
from finance_context_agent.clients.registry import MemoryBookRegistry, owner_key
from finance_context_agent.graph import build_graph
from finance_context_agent.settings import Settings
from finance_context_agent.turn import new_turn_input, run_config
from tests.fakes import FakeFas, FakeParser, FakeRanker, ScriptedModel, catalog_row, observation

# Ответ CLM «показатель назван»: вопрос не называет его дословно (docs §8).
NAMED_YES = {"named": ("yes", {"yes": 0.9, "no": 0.1})}

JOB = "job-1"
QUESTION = "Какой DSCR в 2015?"
BOOKS = {"books": 0.95, "other": 0.01}


def _citation(cell: str, value: str, period: str = "2015") -> dict[str, Any]:
    sheet, address = cell.split("!")
    return {
        "cell_id": cell,
        "sheet": sheet,
        "cell": address,
        "row_key": f"row-{address}",
        "axis_id": "forecast",
        "period_id": period,
        "label": f"Вход {address}",
        "value": value,
        "value_status": "cached",
        "scale_factor": None,
        "normalized_value": value,
        "binding_key": f"bk-{address}",
    }


def _ratio(period: str, value: float, **extra: Any) -> dict[str, Any]:
    return {
        "metric": "dscr",
        "axis_id": "forecast",
        "period_id": period,
        "value_f": value,
        "status": "computed",
        "cell_ids": ["Outputs!U14", "Outputs!U22"],
        **extra,
    }


def _analysis(ratios: list[dict[str, Any]], **extra: Any) -> dict[str, Any]:
    return {
        "analysis_id": "a1",
        "result_data": {"ratios": ratios},
        "citations": [_citation("Outputs!U14", "120.5"), _citation("Outputs!U22", "64")],
        "needs_input": [],
        **extra,
    }


def _fas(analysis: dict[str, Any] | None = None) -> FakeFas:
    fas = (
        FakeFas()
        .add_metric("dscr", "Коэффициент покрытия обслуживания долга")
        .add_metric("icr", "Коэффициент покрытия процентов")
    )
    if analysis is not None:
        fas.analyses["dscr"] = analysis
    return fas


def _ranker(
    metric: str = "dscr", probs: dict[str, float] | None = None, kind: str = "metric"
) -> FakeRanker:
    probs = probs or {"dscr": 0.90, "icr": 0.05}
    return FakeRanker().push("books", BOOKS).push_metric(metric, probs, kind=kind)


def _book() -> FakeParser:
    """Книга с одной строкой, которой нет в вопросах про метрику: ход строки её не найдёт."""
    parser = FakeParser()
    parser.rows[JOB] = [catalog_row("traffic", "Traffic Evolution")]
    return parser


def _graph(
    fas: FakeFas | None,
    ranker: FakeRanker | None,
    model: ScriptedModel | None = None,
    parser: FakeParser | None = None,
):
    registry = MemoryBookRegistry({owner_key("local", "local"): [JOB]})
    return build_graph(
        parser or FakeParser(),
        model or ScriptedModel(),
        InMemorySaver(),
        Settings(_env_file=None),
        registry=registry,
        ranker=ranker,
        fas=fas,
    )


async def _turn(graph, question: str = QUESTION):
    await graph.ainvoke(new_turn_input(question, JOB), run_config("t"), durability="sync")
    return await graph.aget_state(run_config("t"))


async def test_an_input_is_shown_by_its_normalized_value() -> None:
    # Сервис анализа отдаёт сырое значение с хвостом float и нормализованное рядом.
    raw = _citation("Outputs!U14", "18659504.899999999")
    raw["normalized_value"] = "18659504.9"
    analysis = _analysis([_ratio("2015", 1.8829626812)])
    analysis["citations"] = [raw, _citation("Outputs!U22", "64")]
    snap = await _turn(_graph(_fas(analysis), _ranker()), "Какой DSCR?")
    text = snap.values["draft"]
    assert "Outputs!U14 = 18659504.9;" in text
    assert "18659504.899999999" not in text
    assert snap.values["satisfactory"] is True


async def test_a_picked_metric_gives_a_table_with_citations() -> None:
    second = _ratio("2016", 2.0, cell_ids=["Outputs!V14", "Outputs!V22"])
    analysis = _analysis([_ratio("2015", 1.8829626812), second])
    analysis["citations"] += [
        _citation("Outputs!V14", "130", "2016"),
        _citation("Outputs!V22", "65", "2016"),
    ]
    fas = _fas(analysis)
    snap = await _turn(_graph(fas, _ranker()), "Какой DSCR?")
    text = snap.values["draft"]
    assert text.startswith("dscr\n\n| Период | Значение | Ячейки входов |")
    assert text.endswith("dscr — Коэффициент покрытия обслуживания долга")
    assert "| 2015 | 1.88 | Outputs!U14 = 120.5; Outputs!U22 = 64 |" in text
    assert "| 2016 | 2.00 | Outputs!V14 = 130; Outputs!V22 = 65 |" in text
    assert snap.values["satisfactory"] is True
    assert {item["cell"] for item in snap.values["citations"]} == {"U14", "U22", "V14", "V22"}
    expected = {"kind": "metric", "metric": "dscr", "periods": ["2015", "2016"]}
    assert any(expected.items() <= step.items() for step in snap.values["steps"])
    assert len(fas.ratio_calls) == 1
    call = fas.ratio_calls[0]
    assert (call["user"], call["job_id"], call["metrics"]) == ("local:local", JOB, ["dscr"])
    assert len(call["key"]) == 64
    results = {item["result"] for item in snap.values["calculations"]}
    assert {"1.88", "1.8829626812", "2.00", "2.0"} <= results


async def test_a_period_named_in_the_question_narrows_the_table() -> None:
    fas = _fas(_analysis([_ratio("2015", 1.8829626812), _ratio("2016", 2.0)]))
    snap = await _turn(_graph(fas, _ranker()), QUESTION)
    text = snap.values["draft"]
    assert "| 2015 |" in text
    assert "2016" not in text
    expected = {"kind": "metric", "metric": "dscr", "periods": ["2015"]}
    assert any(expected.items() <= step.items() for step in snap.values["steps"])


async def test_a_small_value_keeps_four_significant_digits() -> None:
    second = _ratio("2016", 0.0, cell_ids=["Outputs!V14"])
    analysis = _analysis([_ratio("2015", 0.001234567), second])
    analysis["citations"].append(_citation("Outputs!V14", "130", "2016"))
    fas = _fas(analysis)
    snap = await _turn(_graph(fas, _ranker()), "Какой DSCR?")
    text = snap.values["draft"]
    assert "| 2015 | 0.001235 |" in text
    assert "| 2016 | 0.00 |" in text
    assert snap.values["satisfactory"] is True


async def test_kind_other_goes_on_to_the_row_turn() -> None:
    fas = _fas(_analysis([_ratio("2015", 1.5)]))
    ranker = _ranker("dscr", {"dscr": 0.90, "icr": 0.05}, kind="other")
    model = ScriptedModel().push_text("Привет.")
    snap = await _turn(_graph(fas, ranker, model), "Привет")
    assert fas.ratio_calls == []
    assert snap.values["draft"] == "Привет."
    assert len(model.seen) == 1


async def test_a_smeared_metric_goes_on_to_the_row_turn() -> None:
    fas = _fas(_analysis([_ratio("2015", 1.5)]))
    ranker = _ranker("dscr", {"dscr": 0.16, "icr": 0.15})
    model = ScriptedModel().push_text("Привет.")
    snap = await _turn(_graph(fas, ranker, model), "Привет")
    assert fas.ratio_calls == []
    assert len(model.seen) == 1
    assert snap.next == ()


async def test_no_leader_among_metrics_asks_which_one(caplog: pytest.LogCaptureFixture) -> None:
    fas = _fas(_analysis([_ratio("2015", 1.5)])).add_metric(
        "adscr", "Среднегодовой DSCR. Подробности после точки"
    )
    ranker = _ranker("dscr", {"dscr": 0.40, "icr": 0.30, "adscr": 0.26})
    model = ScriptedModel().push_text("перевод")
    with caplog.at_level(logging.INFO, logger="finance_context_agent.graph"):
        snap = await _turn(_graph(fas, ranker, model, _book()), QUESTION)
    assert snap.next == ("ask_user",)
    assert snap.values["user_question"] == (
        "Какой показатель вы имеете в виду?\n\n"
        "1. DSCR: Коэффициент покрытия обслуживания долга\n"
        "2. ICR: Коэффициент покрытия процентов\n"
        "3. ADSCR: Среднегодовой DSCR\n\n"
        "0 — ни один. Напишите номер или название показателя."
    )
    ask = snap.values["ask"]
    assert (ask["kind"], ask["source"], ask["allow_none"]) == ("metric_pick", "clm", True)
    assert [item["metric"] for item in ask["options"]] == ["dscr", "icr", "adscr"]
    assert fas.ratio_calls == []
    lines = [r.getMessage() for r in caplog.records]
    assert "metric ask deferred options=3" in lines
    assert "metric ask options=3 reason=row_not_found" in lines
    assert not any("DSCR в 2015" in line for line in lines)


async def test_a_ranker_failure_goes_on_to_the_row_turn() -> None:
    fas = _fas(_analysis([_ratio("2015", 1.5)]))
    ranker = FakeRanker().push("books", BOOKS).fail()
    model = ScriptedModel().push_text("Привет.")
    await _turn(_graph(fas, ranker, model), "Привет")
    assert fas.ratio_calls == []
    assert len(model.seen) == 1


async def test_the_ranker_gets_kind_and_metric_in_one_call() -> None:
    fas = _fas(_analysis([_ratio("2015", 1.5)]))
    ranker = _ranker()
    await _turn(_graph(fas, ranker), "Какой DSCR?")
    criteria = ranker.calls[1]["criteria"]
    assert list(criteria) == ["dscr", "icr"]
    kinds = ranker.calls[1]["questions"]["kind"]
    assert list(kinds) == ["metric", "other"]
    assert criteria["dscr"] == "DSCR: Коэффициент покрытия обслуживания долга"


async def test_the_pick_is_logged_without_the_question(caplog: pytest.LogCaptureFixture) -> None:
    fas = _fas(_analysis([_ratio("2015", 1.5)]))
    with caplog.at_level(logging.INFO, logger="finance_context_agent.graph"):
        await _turn(_graph(fas, _ranker()), "Какой DSCR?")
    line = next(r.getMessage() for r in caplog.records if r.getMessage().startswith("metric pick"))
    assert line == "metric pick kind=metric kind_top=0.90 choice=dscr act=take top=0.90 second=0.05"
    assert "DSCR?" not in line


async def test_an_absent_input_names_what_is_missing() -> None:
    analysis = _analysis(
        [{"metric": "dscr", "period_id": "2015", "status": "input_absent", "cell_ids": []}],
        needs_input=[{"kind": "concept", "reason": "concept_unknown", "subject": "cfads"}],
    )
    snap = await _turn(_graph(_fas(analysis), _ranker()), QUESTION)
    assert snap.values["draft"] == "Чтобы посчитать dscr, сервису анализа не хватает: cfads."
    assert snap.values["satisfactory"] is False
    assert snap.values["gaps"] == ["missing_input:cfads"]


async def test_not_computed_gives_the_reason() -> None:
    analysis = _analysis(
        [
            {
                "metric": "dscr",
                "period_id": "2015",
                "status": "not_computed",
                "reason": "grain_unknown",
            }
        ]
    )
    snap = await _turn(_graph(_fas(analysis), _ranker()), QUESTION)
    assert snap.values["draft"] == "dscr не посчитан: grain_unknown."
    assert snap.values["satisfactory"] is False
    assert snap.values["gaps"] == ["not_computed:dscr"]


async def test_an_empty_analysis_is_not_an_error() -> None:
    snap = await _turn(_graph(_fas(_analysis([])), _ranker()), QUESTION)
    assert snap.values["draft"] == "Сервис анализа не посчитал dscr по этой книге."
    assert snap.values["satisfactory"] is False
    assert snap.values["gaps"] == ["not_computed:dscr"]


async def test_an_absent_input_without_a_named_concept_is_not_computed() -> None:
    analysis = _analysis([{"metric": "dscr", "period_id": "2015", "status": "input_absent"}])
    snap = await _turn(_graph(_fas(analysis), _ranker()), QUESTION)
    assert snap.values["gaps"] == ["not_computed:dscr"]
    assert snap.values["satisfactory"] is False


async def test_pending_asks_to_come_back() -> None:
    fas = _fas(_analysis([_ratio("2015", 1.5)]))
    fas.pending = 1
    snap = await _turn(_graph(fas, _ranker()), QUESTION)
    assert snap.values["draft"] == (
        "Сервис анализа пока не вернул dscr. Повторите запрос позже."
    )
    assert "через минуту" not in snap.values["draft"]
    assert snap.values["satisfactory"] is False
    assert snap.values["gaps"] == ["fas_pending:dscr"]


async def test_an_unsupported_shape_says_so() -> None:
    fas = _fas(_analysis([_ratio("2015", 1.5)]))

    async def ratios(user: str, job_id: str, metrics: list[str], *, key: str) -> dict[str, Any]:
        raise FasError(409, "unsupported_builder_shape")

    fas.ratios = ratios  # type: ignore[method-assign]
    snap = await _turn(_graph(fas, _ranker()), QUESTION)
    assert snap.values["draft"] == (
        "Метрики для этой книги недоступны: сервис анализа не принял её форму. "
        "По строкам книги отвечаю как обычно."
    )
    assert snap.values["satisfactory"] is False
    assert snap.values["gaps"] == ["fas_shape_rejected:dscr"]


def _failing_ratios(fas: FakeFas) -> None:
    async def ratios(user: str, job_id: str, metrics: list[str], *, key: str) -> dict[str, Any]:
        raise FasError(503, "unavailable", unavailable=True)

    fas.ratios = ratios  # type: ignore[method-assign]


@pytest.mark.parametrize("failure", ["error", "pending"])
async def test_an_unavailable_catalog_does_not_break_the_row_answer(
    failure: str, caplog: pytest.LogCaptureFixture
) -> None:
    fas = _fas(_analysis([_ratio("2015", 1.5)]))
    if failure == "error":
        fas.error = FasError(503, "unavailable", unavailable=True)
    else:
        fas.pending = 1

        async def metric_ids(user: str) -> list[str]:
            fas._check()
            return ["dscr"]

        fas.metric_ids = metric_ids  # type: ignore[method-assign]
    model = ScriptedModel().push_text("Привет.")
    with caplog.at_level(logging.WARNING, logger="finance_context_agent.graph"):
        snap = await _turn(_graph(fas, FakeRanker().push("books", BOOKS), model), "Привет")
    assert snap.values["draft"] == "Привет."
    assert len(model.seen) == 1
    assert any(
        r.getMessage().startswith("metric catalog unavailable status=") for r in caplog.records
    )


async def test_another_fas_error_is_raised() -> None:
    fas = _fas(_analysis([_ratio("2015", 1.5)]))
    _failing_ratios(fas)
    graph = _graph(fas, _ranker())
    with pytest.raises(FasError):
        await graph.ainvoke(new_turn_input(QUESTION, JOB), run_config("t"), durability="sync")


async def test_without_fas_the_ranker_is_not_asked_for_a_metric() -> None:
    ranker = FakeRanker().push("books", BOOKS)
    model = ScriptedModel().push_text("Привет.")
    await _turn(_graph(None, ranker, model), "Привет")
    assert len(ranker.calls) == 1


async def test_a_fas_failure_is_a_503() -> None:
    fas = _fas(_analysis([_ratio("2015", 1.5)]))
    _failing_ratios(fas)
    settings = Settings(_env_file=None, auth_disabled=True)
    registry = MemoryBookRegistry({owner_key("local", "local"): [JOB]})
    graph = build_graph(
        FakeParser(),
        ScriptedModel(),
        InMemorySaver(),
        settings,
        registry=registry,
        ranker=_ranker(),
        fas=fas,
    )
    app = create_app(
        settings, graph=graph, lock=MemoryThreadLock(), registry=registry, parser=FakeParser()
    )
    body = {
        "model": "finance-context-agent",
        "messages": [{"role": "user", "content": QUESTION}],
        "thread_id": "thread-1",
        "job_id": JOB,
    }
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://agent") as client:
        response = await client.post("/v1/chat/completions", json=body)
    assert response.status_code == 503
    assert response.json() == {"error": "upstream_unavailable"}


async def test_one_metric_in_the_menu_asks_for_a_confirmation() -> None:
    fas = _fas(_analysis([_ratio("2015", 1.5)]))
    ranker = _ranker("dscr", {"dscr": 0.38, "icr": 0.10})
    model = ScriptedModel().push_text("перевод")
    snap = await _turn(_graph(fas, ranker, model, _book()), QUESTION)
    assert snap.next == ("ask_user",)
    assert snap.values["user_question"] == (
        "Вы про DSCR: Коэффициент покрытия обслуживания долга? Ответьте «да» или «нет»."
    )
    assert snap.values["ask"]["kind"] == "metric_confirm"
    assert len(snap.values["ask"]["options"]) == 1
    assert fas.ratio_calls == []


async def test_a_definition_that_starts_with_the_name_is_not_prefixed_twice() -> None:
    fas = _fas(_analysis([_ratio("2015", 1.5)])).add_metric(
        "icr", "ICR: EBITDA или EBIT к процентам. Подробности"
    )
    ranker = _ranker("dscr", {"dscr": 0.40, "icr": 0.30})
    model = ScriptedModel().push_text("перевод")
    snap = await _turn(_graph(fas, ranker, model, _book()), QUESTION)
    assert ranker.calls[1]["criteria"]["icr"] == "ICR: EBITDA или EBIT к процентам. Подробности"
    assert ranker.calls[1]["criteria"]["dscr"].startswith("DSCR: Коэффициент")
    assert "2. ICR: EBITDA или EBIT к процентам\n" in snap.values["user_question"]


async def test_a_weak_metric_gives_way_to_a_row_that_exists() -> None:
    fas = _fas(_analysis([_ratio("2015", 1.5)]))
    parser = FakeParser()
    parser.rows[JOB] = [catalog_row("ebitda", "EBITDA")]
    parser.axes = [{"id": "forecast", "periods": [{"period_key": "Y1"}]}]
    parser.observations[(JOB, "ebitda")] = [observation("ebitda", "Y1", "10", "C1", label="EBITDA")]
    ranker = _ranker("dscr", {"dscr": 0.40, "icr": 0.30})
    snap = await _turn(_graph(fas, ranker, ScriptedModel(), parser), "Какой EBITDA?")
    assert snap.next == ()
    assert snap.values["ask"] == {}
    assert any(step.get("name") == "read_cells" for step in snap.values["steps"])
    assert "10" in snap.values["draft"]
    assert fas.ratio_calls == []


async def test_a_weak_metric_without_a_row_asks_instead_of_not_understood() -> None:
    fas = _fas(_analysis([_ratio("2015", 1.5)]))
    ranker = _ranker("dscr", {"dscr": 0.40, "icr": 0.30})
    model = ScriptedModel().push_text("перевод")
    snap = await _turn(_graph(fas, ranker, model, _book()), QUESTION)
    assert snap.next == ("ask_user",)
    assert snap.values["user_question"].startswith("Какой показатель вы имеете в виду?")
    assert "Не понял" not in snap.values["user_question"]


async def test_a_confident_metric_does_not_call_the_row_turn() -> None:
    parser = _book()
    fas = _fas(_analysis([_ratio("2015", 1.5)]))
    snap = await _turn(_graph(fas, _ranker(), ScriptedModel(), parser), "Какой DSCR?")
    assert parser.observation_calls == []
    assert "| 2015 |" in snap.values["draft"]


async def test_no_deferred_menu_when_the_row_turn_is_not_for_the_question() -> None:
    fas = _fas(_analysis([_ratio("2015", 1.5)]))
    ranker = _ranker("dscr", {"dscr": 0.40, "icr": 0.30})
    model = ScriptedModel().push_text("Привет.")
    snap = await _turn(_graph(fas, ranker, model, _book()), "Привет")
    assert snap.next == ()
    assert snap.values["ask"] == {}
    assert snap.values["draft"] == "Привет."


def _row_book() -> FakeParser:
    """Книга со строкой EBITDA: ход строки на вопрос «Какой EBITDA?» отвечает по ней."""
    parser = FakeParser()
    parser.rows[JOB] = [catalog_row("ebitda", "EBITDA")]
    parser.axes = [{"id": "forecast", "periods": [{"period_key": "Y1"}]}]
    parser.observations[(JOB, "ebitda")] = [observation("ebitda", "Y1", "10", "C1", label="EBITDA")]
    return parser


_ABSENT = {"metric": "dscr", "period_id": "2015", "status": "input_absent", "cell_ids": []}
_NOT_COMPUTED = {
    "metric": "dscr",
    "period_id": "2015",
    "status": "not_computed",
    "reason": "grain_unknown",
}


def _concept_question() -> dict[str, Any]:
    return {
        "question_id": "q1",
        "kind": "concept",
        "subject": "cfads",
        "needed_by": ["dscr"],
        "candidates": [{"binding_key": "bk1", "row_ref": "DCF|10|DCF!r3", "label": "CFADS"}],
    }


@pytest.mark.parametrize(
    "analysis",
    [
        _analysis([_NOT_COMPUTED]),
        _analysis([]),
        _analysis([_ABSENT], needs_input=[{"kind": "concept", "subject": "cfads"}]),
    ],
)
async def test_an_uncomputed_metric_gives_way_to_a_row_that_exists(
    analysis: dict[str, Any], caplog: pytest.LogCaptureFixture
) -> None:
    fas = _fas(analysis)
    with caplog.at_level(logging.INFO, logger="finance_context_agent.graph"):
        graph = _graph(fas, _ranker().push_answers(NAMED_YES), ScriptedModel(), _row_book())
        snap = await _turn(graph, "Какой EBITDA?")
    assert snap.next == ()
    assert "10" in snap.values["draft"]
    assert "dscr" not in snap.values["draft"]
    assert any(r.getMessage() == "metric reply deferred kind=gap" for r in caplog.records) or any(
        r.getMessage() == "metric reply deferred kind=concept_ask" for r in caplog.records
    )


async def test_an_uncomputed_metric_without_a_row_says_so(caplog: pytest.LogCaptureFixture) -> None:
    fas = _fas(_analysis([_NOT_COMPUTED]))
    model = ScriptedModel().push_text("перевод")
    with caplog.at_level(logging.INFO, logger="finance_context_agent.graph"):
        snap = await _turn(_graph(fas, _ranker(), model, _book()), QUESTION)
    assert snap.values["draft"] == "dscr не посчитан: grain_unknown."
    lines = [r.getMessage() for r in caplog.records]
    assert "metric reply deferred kind=gap" in lines
    assert "metric reply shown reason=row_not_found" in lines


def _row_fallback_ranker() -> FakeRanker:
    return (
        _ranker().push_answers(NAMED_YES)
        .push("values", {"values": 0.96, "reading": 0.02})
        .push("row_value", {"row_value": 0.97, "calculation": 0.02})
    )


async def test_a_service_question_gives_way_to_a_row_that_exists() -> None:
    fas = _fas(_analysis([_ABSENT], needs_input=[{"kind": "concept", "subject": "cfads"}]))
    fas.question_list = [_concept_question()]
    graph = _graph(fas, _row_fallback_ranker(), ScriptedModel(), _row_book())
    snap = await _turn(graph, "Какой EBITDA?")
    assert snap.next == ()
    assert snap.values["ask"] == {}
    assert "10" in snap.values["draft"]


async def test_a_service_question_without_a_row_pauses(caplog: pytest.LogCaptureFixture) -> None:
    fas = _fas(_analysis([_ABSENT], needs_input=[{"kind": "concept", "subject": "cfads"}]))
    fas.question_list = [_concept_question()]
    model = ScriptedModel().push_text("перевод")
    with caplog.at_level(logging.INFO, logger="finance_context_agent.graph"):
        snap = await _turn(_graph(fas, _ranker(), model, _book()), QUESTION)
    assert snap.next == ("ask_user",)
    assert snap.values["ask"]["kind"] == "concept_pick"
    assert "metric reply deferred kind=concept_ask" in [r.getMessage() for r in caplog.records]


async def test_waiting_without_an_operation_id_does_not_give_way_to_a_row() -> None:
    fas = _fas(_analysis([_ratio("2015", 1.5)]))
    fas.pending = 1
    graph = _graph(fas, _ranker().push_answers(NAMED_YES), ScriptedModel(), _row_book())
    snap = await _turn(graph, "Какой EBITDA?")
    assert not snap.values["citations"]
    assert snap.values["gaps"] == ["fas_pending:dscr"]
    assert snap.values["satisfactory"] is False
    assert not snap.values.get("pending_op")


async def test_a_rejected_shape_gives_way_to_a_row_that_exists() -> None:
    fas = _fas(_analysis([_ratio("2015", 1.5)]))

    async def ratios(user: str, job_id: str, metrics: list[str], *, key: str) -> dict[str, Any]:
        raise FasError(409, "unsupported_builder_shape")

    fas.ratios = ratios  # type: ignore[method-assign]
    graph = _graph(fas, _ranker().push_answers(NAMED_YES), ScriptedModel(), _row_book())
    snap = await _turn(graph, "Какой EBITDA?")
    assert "10" in snap.values["draft"]
    assert "не принял" not in snap.values["draft"]


async def test_an_uncomputed_metric_is_shown_when_the_row_turn_is_not_for_the_question(
    caplog: pytest.LogCaptureFixture,
) -> None:
    fas = _fas(_analysis([_NOT_COMPUTED]))
    with caplog.at_level(logging.INFO, logger="finance_context_agent.graph"):
        snap = await _turn(_graph(fas, _ranker(), ScriptedModel(), FakeParser()), QUESTION)
    assert snap.values["draft"] == "dscr не посчитан: grain_unknown."
    assert "metric reply shown reason=row_none" in [r.getMessage() for r in caplog.records]


async def test_a_failing_service_gives_way_to_a_row_that_exists(
    caplog: pytest.LogCaptureFixture,
) -> None:
    fas = _fas(_analysis([_ratio("2015", 1.5)]))
    _failing_ratios(fas)
    with caplog.at_level(logging.WARNING, logger="finance_context_agent.graph"):
        graph = _graph(fas, _row_fallback_ranker(), ScriptedModel(), _row_book())
        snap = await _turn(graph, "Какой EBITDA?")
    assert snap.next == ()
    assert "10" in snap.values["draft"]
    assert "metric ratios unavailable status=503 code=unavailable" in [
        r.getMessage() for r in caplog.records
    ]


async def test_a_failing_service_without_a_row_is_still_an_error() -> None:
    fas = _fas(_analysis([_ratio("2015", 1.5)]))
    _failing_ratios(fas)
    model = ScriptedModel().push_text("перевод")
    graph = _graph(fas, _ranker(), model, _book())
    with pytest.raises(FasError):
        await graph.ainvoke(new_turn_input(QUESTION, JOB), run_config("t"), durability="sync")


def _many_fas(count: int, *, dscr_at: int) -> FakeFas:
    """``count`` метрик ``m01``…; на месте ``dscr_at`` (с 1) стоит dscr с живым ответом."""
    fas = FakeFas()
    for number in range(1, count + 1):
        if number == dscr_at:
            fas.add_metric("dscr", "Коэффициент покрытия обслуживания долга")
        else:
            fas.add_metric(f"m{number:02d}", f"Показатель {number}")
    fas.analyses["dscr"] = _analysis([_ratio("2015", 1.8829626812)])
    return fas


def _lead(ids: list[str], leader: str) -> tuple[str, dict[str, float]]:
    return leader, {key: (0.90 if key == leader else 0.01) for key in ids}


def _parted_ranker(fas: FakeFas, sizes: list[int], *, winner: bool = True) -> FakeRanker:
    """Ответы по частям: лидер каждой части — её первый id, а победитель — dscr."""
    ids = list(fas.metrics)
    parts: list[tuple[str, dict[str, float]]] = []
    start = 0
    for size in sizes:
        chunk = ids[start : start + size]
        leader = "dscr" if "dscr" in chunk else chunk[0]
        parts.append(_lead(chunk, leader))
        start += size
    winners = [key for key, _ in parts]
    second = _lead(winners, "dscr") if winner else None
    return FakeRanker().push("books", BOOKS).push_metric_parts(parts, second)


async def test_the_catalog_is_one_request_and_no_cards() -> None:
    fas = _fas(_analysis([_ratio("2015", 1.5)]))
    await _turn(_graph(fas, _ranker()), "Какой DSCR?")
    assert fas.catalog_calls == ["local:local"]
    assert fas.metric_calls == []


async def test_a_metric_without_a_definition_in_the_catalog_is_left_out() -> None:
    fas = _fas(_analysis([_ratio("2015", 1.5)]))
    fas.metrics["icr"]["definition"] = ""
    ranker = _ranker()
    snap = await _turn(_graph(fas, ranker), "Какой DSCR?")
    # Остался один показатель без определения «icr» — вопрос ``metric`` с двумя не ушёл бы.
    assert "metric" not in ranker.calls[1]["questions"]
    assert "| 2015 |" in snap.values["draft"]


async def test_27_metrics_are_asked_in_two_parts_and_the_winner_is_taken(
    caplog: pytest.LogCaptureFixture,
) -> None:
    fas = _many_fas(27, dscr_at=26)
    ranker = _parted_ranker(fas, [25, 2])
    with caplog.at_level(logging.INFO, logger="finance_context_agent.graph"):
        snap = await _turn(_graph(fas, ranker, ScriptedModel(), _book()), QUESTION)
    assert fas.ratio_calls[0]["metrics"] == ["dscr"]
    assert "| 2015 | 1.88 |" in snap.values["draft"]
    first, second = ranker.calls[1]["questions"], ranker.calls[2]["questions"]
    assert list(first) == ["kind", "metric_1", "metric_2"]
    assert [len(first[name]) for name in ("metric_1", "metric_2")] == [25, 2]
    assert list(second) == ["metric"]
    assert len(second["metric"]) == 2
    asked = [items for call in ranker.calls[1:] for items in call["questions"].values()]
    assert all(len(items) <= 26 for items in asked)
    assert "metric parts count=2 metrics=27" in [r.getMessage() for r in caplog.records]


async def test_60_metrics_are_asked_in_three_parts() -> None:
    fas = _many_fas(60, dscr_at=60)
    ranker = _parted_ranker(fas, [25, 25, 10])
    await _turn(_graph(fas, ranker, ScriptedModel(), _book()), QUESTION)
    assert list(ranker.calls[1]["questions"]) == ["kind", "metric_1", "metric_2", "metric_3"]
    assert list(ranker.calls[2]["questions"]) == ["metric"]
    assert fas.ratio_calls[0]["metrics"] == ["dscr"]


async def test_26_metrics_are_one_part_and_one_request(caplog: pytest.LogCaptureFixture) -> None:
    fas = _many_fas(26, dscr_at=3)
    ids = list(fas.metrics)
    ranker = FakeRanker().push("books", BOOKS).push_metric(*_lead(ids, "dscr"))
    with caplog.at_level(logging.INFO, logger="finance_context_agent.graph"):
        await _turn(_graph(fas, ranker, ScriptedModel(), _book()), QUESTION)
    assert len(ranker.calls) == 2
    assert list(ranker.calls[1]["questions"]) == ["kind", "metric"]
    assert fas.ratio_calls[0]["metrics"] == ["dscr"]
    assert "metric parts count=1 metrics=26" in [r.getMessage() for r in caplog.records]


async def test_too_many_winners_is_an_agent_error_not_a_clm_failure(
    caplog: pytest.LogCaptureFixture,
) -> None:
    # 651 метрик: 27 частей, победителей больше 26 — второй вопрос не уместится.
    fas = _many_fas(651, dscr_at=1)
    ids = list(fas.metrics)
    sizes = [25] * 26 + [1]
    ranker = _parted_ranker(fas, sizes, winner=False)
    model = ScriptedModel().push_text("Привет.")
    with caplog.at_level(logging.INFO, logger="finance_context_agent.graph"):
        snap = await _turn(_graph(fas, ranker, model), "Привет")
    assert len(ids) == 651
    assert snap.values["draft"] == "Привет."
    assert fas.ratio_calls == []
    errors = [r for r in caplog.records if r.levelno == logging.ERROR]
    assert [r.getMessage() for r in errors] == ["metric skip reason=too_many_options count=651"]
    assert not any("metric clm failed" in r.getMessage() for r in caplog.records)


async def test_a_service_with_a_failing_catalog_still_gives_the_metric() -> None:
    import httpx

    from finance_context_agent.clients.fas import FasClient

    analysis = _analysis([_ratio("2015", 1.5)])

    catalog_asked: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path == "/v1/metrics":
            catalog_asked.append(path)
            body ={"code": "dependency_unavailable", "retryable": True, "retry_after": 1}
            return httpx.Response(503, json=body)
        if path == "/v1/capabilities":
            return httpx.Response(200, json={"metrics": ["dscr", "icr"]})
        if path.startswith("/v1/metrics/"):
            metric_id = path.rsplit("/", 1)[-1]
            card = {"id": metric_id, "definition": f"Показатель {metric_id}", "status": "active"}
            return httpx.Response(200, json=card)
        return httpx.Response(200, json=analysis)

    fas = FasClient(
        "http://fas", client=httpx.AsyncClient(transport=httpx.MockTransport(handler)), wait=3.0
    )
    snap = await _turn(_graph(fas, _ranker(), ScriptedModel(), _book()), QUESTION)  # type: ignore[arg-type]
    assert "| 2015 | 1.50 |" in snap.values["draft"]
    assert len(catalog_asked) == 1


async def test_a_model_error_with_the_same_text_is_still_a_clm_failure(
    caplog: pytest.LogCaptureFixture,
) -> None:
    # Ошибку «больше 26 вариантов» узнаём по типу, а не по тексту.
    fas = _fas(_analysis([_ratio("2015", 1.5)]))
    ranker = FakeRanker().push("books", BOOKS)

    async def choose_many(state: str, questions: dict[str, Any]) -> dict[str, Any]:
        raise ModelError("too_many_options")

    ranker.choose_many = choose_many  # type: ignore[method-assign]
    model = ScriptedModel().push_text("Привет.")
    with caplog.at_level(logging.INFO, logger="finance_context_agent.graph"):
        await _turn(_graph(fas, ranker, model), "Привет")
    lines = [r.getMessage() for r in caplog.records]
    assert "metric clm failed error=ModelError:too_many_options" in lines
    assert not any(r.levelno == logging.ERROR for r in caplog.records)


async def test_a_missing_concept_with_digits_in_its_name_is_not_a_number_without_a_source() -> None:
    analysis = _analysis([{"metric": "dscr", "period_id": "2015", "status": "input_absent"}])
    analysis["needs_input"] = [
        {"kind": "concept", "reason": "concept_unknown", "subject": "CFADS 2024"}
    ]
    snap = await _turn(_graph(_fas(analysis), _ranker()), QUESTION)
    assert "CFADS 2024" in snap.values["draft"]
    assert snap.values["gaps"] == ["missing_input:CFADS 2024"]


@pytest.mark.parametrize("router", [False, True])
@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize(("periods", "delta"), [
    ("2016 к 2015", "+5.00"),
    ("2015 к 2016", "-5.00"),
    ("с 2015 по 2016", "+5.00"),
    ("2017 к 2015", None),
])
async def test_metric_points_follow_period_roles_not_wire_order(router, reverse, periods, delta):
    ratios = [
        _ratio("2015", 0.51),
        _ratio("2016", 0.56, cell_ids=["Outputs!V14", "Outputs!V22"]),
    ]
    if reverse:
        ratios.reverse()
    analysis = _analysis(ratios)
    analysis["citations"] += [
        _citation("Outputs!V14", "56", "2016"), _citation("Outputs!V22", "100", "2016"),
    ]
    fas = _fas(analysis).add_metric("dscr", unit="ratio")
    graph = build_graph(
        _book(), ScriptedModel(), InMemorySaver(), Settings(_env_file=None, router_enabled=router),
        registry=MemoryBookRegistry({owner_key("local", "local"): [JOB]}),
        ranker=(FakeRanker().push("books", BOOKS).push_route("metric", metric="dscr")
                if router else _ranker()), fas=fas,
    )
    snap = await _turn(graph, f"На сколько процентных пунктов изменился DSCR {periods}?")
    if delta is None:
        assert not snap.values["satisfactory"] and snap.values["gaps"]
        assert "изменение" not in snap.values["draft"]
    else:
        assert snap.values["satisfactory"] is True, snap.values["draft"]
        assert f"{delta} п.п." in snap.values["draft"]


@pytest.mark.parametrize(("ids", "periods", "delta"), [
    (("2024Q3", "2025Q3"), "Q3 2025 к Q3 2024", "+5.00"),
    (("2024Q3", "2025Q3"), "Q3 2024 к Q3 2025", "-5.00"),
    (("2025Q3", "2025Q4"), "Q4 2025 к Q3 2025", "+5.00"),
])
async def test_metric_points_find_a_quarter_or_a_half_by_its_key_not_its_wording(
    ids, periods, delta,
):
    first, second = ids
    analysis = _analysis([
        _ratio(first, 0.51), _ratio(second, 0.56, cell_ids=["Outputs!V14", "Outputs!V22"]),
    ])
    analysis["citations"] = [
        _citation("Outputs!U14", "51", first), _citation("Outputs!U22", "100", first),
        _citation("Outputs!V14", "56", second), _citation("Outputs!V22", "100", second),
    ]
    parser = _book()
    parser.axes = [{"id": "forecast", "grain": "quarter",
                    "periods": [{"period_key": key} for key in ids]}]
    graph = _graph(_fas(analysis).add_metric("dscr", unit="ratio"), _ranker(), parser=parser)
    snap = await _turn(graph, f"На сколько процентных пунктов изменился DSCR {periods}?")
    assert f"{delta} п.п." in snap.values["draft"], snap.values["draft"]
    assert snap.values["satisfactory"] is True
