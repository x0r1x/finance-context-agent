"""Ход «почему» по показателю: значения, разложение по входам трассы, замечания сервиса."""

from __future__ import annotations

import copy
import json
import logging
from pathlib import Path
from typing import Any

import pytest
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from finance_context_agent.clients.fas import FasError, FasPending
from finance_context_agent.clients.registry import MemoryBookRegistry, owner_key
from finance_context_agent.graph import build_graph
from finance_context_agent.settings import Settings
from finance_context_agent.turn import new_turn_input, run_config
from tests.fakes import (
    FakeFas,
    FakeParser,
    FakeRanker,
    ScriptedModel,
    catalog_row,
    observation,
)

JOB = "job-1"
METRIC = "net_debt_ebitda"
BOOKS = {"books": 0.95, "other": 0.01}
FIXTURES = Path(__file__).parent / "fixtures"
# Ключ находки фикстуры замечаний, которой подставляем шаг трассы (две находки с этим ключом).
MATCHED_KEY = "d75a7d9a16eebc8c2518e7fb75604bd571567114"
# Периоды книги (столбцы C, D, E листа Model в трассе) и числа входов: долг / EBITDA = значение.
COLUMNS = {"2026": "C", "2027": "D", "2028": "E"}
DEBT = {"2026": "1500", "2027": "1350", "2028": "1200"}
EBITDA = {"2026": "500", "2027": "540", "2028": "600"}
VALUE = {"2026": 3.0, "2027": 2.5, "2028": 2.0}
LABELS = {"net_debt": "Чистый долг", "ebitda": "EBITDA"}
NOT_CONFIRMED = "не подтверждено"


def _fixture(name: str) -> Any:
    return json.loads((FIXTURES / name).read_text(encoding="utf-8"))


def _trace(*, matched: bool = True) -> dict[str, Any]:
    """Живая трасса ``net_debt_ebitda``; ключ первого шага совпадает с находкой фикстуры."""
    trace = _fixture("fas_trace_net_debt_ebitda.json")
    if matched:
        trace["steps"][0]["binding_key"] = MATCHED_KEY
    return trace


def _citation(concept: str, period: str, value: str, row_key: str) -> dict[str, Any]:
    row = {"net_debt": 54, "ebitda": 6}[concept]
    address = f"{COLUMNS[period]}{row}"
    return {
        "cell_id": f"Model!{address}",
        "sheet": "Model",
        "cell": address,
        "row_key": row_key,
        "axis_id": "Model!r1",
        "period_id": period,
        "label": LABELS[concept],
        "value": value,
        "value_status": "cached",
        "scale_factor": None,
        "normalized_value": value,
        "binding_key": f"bk-{concept}",
    }


def _ratio(period: str, **extra: Any) -> dict[str, Any]:
    column = COLUMNS[period]
    return {
        "metric": METRIC,
        "axis_id": "Model!r1",
        "period_id": period,
        "value_f": VALUE[period],
        "status": "computed",
        "cell_ids": [f"Model!{column}54", f"Model!{column}6"],
        **extra,
    }


def _analysis(ratios: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    rows = ratios if ratios is not None else [_ratio(period) for period in COLUMNS]
    citations = []
    for period in COLUMNS:
        citations.append(_citation("net_debt", period, DEBT[period], "Model|54|Model!r1"))
        citations.append(_citation("ebitda", period, EBITDA[period], "Model|6|Model!r1"))
    return {
        "analysis_id": "a1",
        "result_data": {"ratios": rows},
        "citations": citations,
        "needs_input": [],
    }


def _cit(analysis: dict[str, Any], cell_id: str) -> dict[str, Any]:
    return next(item for item in analysis["citations"] if item["cell_id"] == cell_id)


def _fas(
    *, trace: dict[str, Any] | None = None, analysis: dict[str, Any] | None = None
) -> FakeFas:
    fas = FakeFas().add_metric(METRIC, "Чистый долг к EBITDA")
    fas.analyses[METRIC] = analysis or _analysis()
    fas.traces[METRIC] = trace or _trace()
    fas.findings_body = _fixture("fas_findings_escrow.json")
    fas.titles = {rule["code"]: rule["title"] for rule in _fixture("fas_capabilities_rules.json")}
    return fas


def _graph(ranker: FakeRanker, fas: FakeFas, model: ScriptedModel | None = None):
    parser = FakeParser()
    parser.rows[JOB] = [catalog_row("traffic", "Traffic Evolution")]
    return build_graph(
        parser,
        model or ScriptedModel(),
        InMemorySaver(),
        Settings(_env_file=None, router_enabled=True),
        registry=MemoryBookRegistry({owner_key("local", "local"): [JOB]}),
        ranker=ranker,
        fas=fas,
    )


def _why_ranker(**route: Any) -> FakeRanker:
    route.setdefault("then", "why")
    return FakeRanker().push("books", BOOKS).push_route("metric", metric=METRIC, **route)


async def _ask(
    fas: FakeFas,
    question: str,
    ranker: FakeRanker | None = None,
    model: ScriptedModel | None = None,
):
    graph = _graph(ranker or _why_ranker(), fas, model)
    await graph.ainvoke(new_turn_input(question, JOB), run_config("t"), durability="sync")
    return await graph.aget_state(run_config("t"))


def _infos(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [r.getMessage() for r in caplog.records if r.levelno == logging.INFO]


def _warnings(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [r.getMessage() for r in caplog.records if r.levelno >= logging.WARNING]


def _gaps_with_colon(snap: Any) -> list[str]:
    return [gap for gap in snap.values["gaps"] if ":" in gap]


def _no_token(fas: FakeFas) -> None:
    fas.findings_body = {**fas.findings_body, "next_page_token": None}


NAMED = f"Какой {METRIC} в 2027 и почему такой?"
UNNAMED = f"Какой {METRIC} и почему такой?"
PAGE_NOTE = "Просмотрены первые 1000 замечаний сервиса."


async def test_a_named_period_is_decomposed_with_its_inputs(
    caplog: pytest.LogCaptureFixture,
) -> None:
    fas = _fas()
    with caplog.at_level(logging.INFO, logger="finance_context_agent.graph"):
        snap = await _ask(fas, NAMED)
    text = snap.values["draft"]
    # Значения показателя — как у хода метрики.
    assert text.startswith(f"{METRIC}\n\n| Период | Значение | Ячейки входов |")
    # Разложение: только названный период (порядок строк сервиса не доказан), подписи из цитат.
    assert f"| Период | {METRIC} | Чистый долг | EBITDA |" in text
    assert "| 2027 | 2.50 | 1350 | 540 |" in text
    assert "| 2026 |" not in text
    assert "| 2028 |" not in text
    # Замечания сервиса по строке входа: название правила из capabilities, ячейка первого места.
    assert "Числовой литерал в формуле — low, ячейка Проверки!B3" in text
    assert "Нет единицы — low, ячейка —" in text
    assert "и ещё" not in text
    # В фикстуре есть следующая страница: список неполный, и ответ об этом говорит.
    assert PAGE_NOTE in text
    assert snap.values["satisfactory"] is True
    assert not _gaps_with_colon(snap)
    assert "then_unanswered:why" not in snap.values["gaps"]
    assert [call["metric"] for call in fas.trace_calls] == [METRIC]
    assert fas.trace_calls[0]["variant"] is None
    assert len(fas.findings_calls) == 1
    assert {"kind": "metric_chosen", "metric": METRIC} in snap.values["assumptions"]
    cells = {item.get("cell") for item in snap.values["evidence"]}
    assert {"D54", "D6"} <= cells
    assert f"why metric={METRIC} periods=1 inputs=2 findings=2 audit=yes" in _infos(caplog)


async def test_an_unnamed_period_decomposes_every_shown_period(
    caplog: pytest.LogCaptureFixture,
) -> None:
    with caplog.at_level(logging.INFO, logger="finance_context_agent.graph"):
        snap = await _ask(_fas(), UNNAMED)
    text = snap.values["draft"]
    for row in (
        "| 2026 | 3.00 | 1500 | 500 |",
        "| 2027 | 2.50 | 1350 | 540 |",
        "| 2028 | 2.00 | 1200 | 600 |",
    ):
        assert row in text
    assert snap.values["satisfactory"] is True
    assert f"why metric={METRIC} periods=3 inputs=2 findings=2 audit=yes" in _infos(caplog)


async def test_an_input_without_a_cell_in_the_row_is_a_dash() -> None:
    analysis = _analysis([_ratio("2026"), _ratio("2027", cell_ids=["Model!D54"])])
    snap = await _ask(_fas(analysis=analysis), NAMED)
    assert "| 2027 | 2.50 | 1350 | — |" in snap.values["draft"]
    assert not _gaps_with_colon(snap)


@pytest.mark.parametrize("period", ["", "2026"])
async def test_an_input_citation_of_another_period_is_not_confirmed(period: str) -> None:
    # Цитата без периода или чужого периода не доказывает вход строки: как в таблице значений.
    analysis = _analysis()
    _cit(analysis, "Model!D6")["period_id"] = period
    snap = await _ask(_fas(analysis=analysis), NAMED)
    text = snap.values["draft"]
    assert f"| 2027 | {NOT_CONFIRMED} | 1350 | {NOT_CONFIRMED} |" in text
    assert "D6" not in {item.get("cell") for item in snap.values["evidence"]}
    assert f"unconfirmed:{METRIC}:2027" in snap.values["gaps"]


async def test_an_input_citation_of_another_axis_is_accepted() -> None:
    analysis = _analysis()
    _cit(analysis, "Model!D6")["axis_id"] = "Other!r1"
    snap = await _ask(_fas(analysis=analysis), NAMED)
    assert "| 2027 | 2.50 | 1350 | 540 |" in snap.values["draft"]


async def test_a_window_row_shows_every_cell_with_its_period() -> None:
    row = _ratio("2027", cell_ids=["Model!C54", "Model!D54", "Model!D6"], window=["2026", "2027"])
    snap = await _ask(_fas(analysis=_analysis([_ratio("2026"), row])), NAMED)
    text = snap.values["draft"]
    assert "| 2027 | 2.50 | 1500 (2026); 1350 (2027) | 540 |" in text
    assert snap.values["satisfactory"] is True


async def test_the_variant_of_the_row_goes_to_the_trace() -> None:
    analysis = _analysis([_ratio(period, variant="ratio_of_sums") for period in COLUMNS])
    fas = _fas(analysis=analysis)
    await _ask(fas, NAMED)
    assert fas.trace_calls[0]["variant"] == "ratio_of_sums"


async def test_rows_of_another_period_variant_are_dropped_with_a_line(
    caplog: pytest.LogCaptureFixture,
) -> None:
    rows = [_ratio("2026", variant="mean_of_ratios"), _ratio("2027", variant="ratio_of_sums")]
    fas = _fas(analysis=_analysis(rows))
    with caplog.at_level(logging.INFO, logger="finance_context_agent.graph"):
        snap = await _ask(fas, f"Какой {METRIC} в 2026 и 2027 и почему такой?")
    assert "Разложение — для варианта mean_of_ratios; для остальных строк его нет." in (
        snap.values["draft"]
    )
    assert fas.trace_calls[0]["variant"] == "mean_of_ratios"
    assert "why rows dropped variant=mean_of_ratios dropped=1" in _warnings(caplog)


@pytest.mark.parametrize("order", [("alpha", "beta"), ("beta", "alpha")])
async def test_two_variants_of_one_period_are_not_decomposed(
    order: tuple[str, str], caplog: pytest.LogCaptureFixture
) -> None:
    rows = [_ratio("2027", variant=name) for name in order]
    fas = _fas(analysis=_analysis(rows))
    with caplog.at_level(logging.INFO, logger="finance_context_agent.graph"):
        snap = await _ask(fas, NAMED)
    assert "Вариантов несколько (" in snap.values["draft"]
    assert "разложение не строил" in snap.values["draft"]
    assert fas.trace_calls == []
    assert "why_variant_ambiguous" in snap.values["gaps"]
    assert snap.values["satisfactory"] is False
    assert "why variant ambiguous variants=2" in caplog.text


async def test_an_incomplete_step_is_named_and_is_a_gap(
    caplog: pytest.LogCaptureFixture,
) -> None:
    trace = _trace()
    trace["steps"][1]["missing_trace"] = "no_cell"
    with caplog.at_level(logging.INFO, logger="finance_context_agent.graph"):
        snap = await _ask(_fas(trace=trace), NAMED)
    assert "След входа ebitda неполный: no_cell." in snap.values["draft"]
    assert f"trace_incomplete:{METRIC}:ebitda" in snap.values["gaps"]
    assert snap.values["satisfactory"] is False
    assert any(line.startswith("why trace incomplete") for line in _warnings(caplog))


@pytest.mark.parametrize(
    ("field", "value", "code"),
    [
        ("physical_lineage_complete", False, "physical_lineage_incomplete"),
        ("missing_trace", "metric_unknown", "metric_unknown"),
    ],
)
async def test_an_incomplete_trace_is_named_without_a_star(
    field: str, value: Any, code: str
) -> None:
    trace = _trace()
    trace[field] = value
    snap = await _ask(_fas(trace=trace), NAMED)
    text = snap.values["draft"]
    assert f"След показателя неполный: {code}." in text
    assert "*" not in text
    assert f"trace_incomplete:{METRIC}:*" in snap.values["gaps"]


async def test_steps_that_are_not_objects_are_dropped_with_a_warning(
    caplog: pytest.LogCaptureFixture,
) -> None:
    trace = _trace()
    trace["steps"].append("garbage")
    with caplog.at_level(logging.INFO, logger="finance_context_agent.graph"):
        snap = await _ask(_fas(trace=trace), NAMED)
    assert f"| Период | {METRIC} | Чистый долг | EBITDA |" in snap.values["draft"]
    assert "why trace steps malformed dropped=1" in _warnings(caplog)


async def test_a_failed_trace_keeps_the_values_and_skips_the_findings(
    caplog: pytest.LogCaptureFixture,
) -> None:
    fas = _fas()
    fas.trace_error = FasError(500, "internal", unavailable=True)
    with caplog.at_level(logging.INFO, logger="finance_context_agent.graph"):
        snap = await _ask(fas, NAMED)
    text = snap.values["draft"]
    assert text.startswith(f"{METRIC}\n\n| Период | Значение |")
    assert f"Разложить {METRIC} по входам не удалось: сервис анализа ответил ошибкой." in text
    assert f"| Период | {METRIC} |" not in text
    assert f"why_trace_failed:{METRIC}" in snap.values["gaps"]
    assert fas.findings_calls == []
    assert f"why trace failed metric={METRIC} status=500 code=internal" in _warnings(caplog)
    assert "why findings skipped reason=no_trace" in _infos(caplog)


async def test_a_trace_of_a_book_that_is_loading_says_to_ask_later() -> None:
    fas = _fas()
    fas.trace_error = FasPending(504, "deadline_exceeded")
    snap = await _ask(fas, NAMED)
    assert (
        f"Сервис анализа ещё загружает книгу, разложить {METRIC} по входам пока нельзя. "
        "Спросите позже."
    ) in snap.values["draft"]
    assert f"why_trace_pending:{METRIC}" in snap.values["gaps"]
    assert fas.findings_calls == []


async def test_a_trace_of_a_rejected_book_shape_says_so() -> None:
    fas = _fas()
    fas.trace_error = FasError(409, "unsupported_builder_shape")
    snap = await _ask(fas, NAMED)
    assert (
        f"Разложить {METRIC} по входам нельзя: сервис анализа не принял форму книги."
        in snap.values["draft"]
    )
    assert f"why_trace_failed:{METRIC}" in snap.values["gaps"]


async def test_findings_before_an_audit_are_a_line_not_a_gap(
    caplog: pytest.LogCaptureFixture,
) -> None:
    fas = _fas()
    fas.findings_error = FasError(404, "no_audit")
    with caplog.at_level(logging.INFO, logger="finance_context_agent.graph"):
        snap = await _ask(fas, NAMED)
    text = snap.values["draft"]
    assert (
        "Проверку книги (аудит) сервис анализа ещё не делал, поэтому замечаний по строкам "
        "у него нет."
    ) in text
    assert f"| Период | {METRIC} | Чистый долг | EBITDA |" in text
    assert not _gaps_with_colon(snap)
    assert snap.values["satisfactory"] is True
    assert "why findings skipped reason=no_audit" in _infos(caplog)
    assert f"why metric={METRIC} periods=1 inputs=2 findings=0 audit=no" in _infos(caplog)


@pytest.mark.parametrize(
    "error", [FasError(503, "dependency_unavailable", unavailable=True)]
)
async def test_findings_that_failed_are_a_line_and_a_warning(
    error: FasError, caplog: pytest.LogCaptureFixture
) -> None:
    fas = _fas()
    fas.findings_error = error
    with caplog.at_level(logging.INFO, logger="finance_context_agent.graph"):
        snap = await _ask(fas, NAMED)
    assert "Замечания сервиса анализа получить не удалось." in snap.values["draft"]
    assert not _gaps_with_colon(snap)
    assert snap.values["satisfactory"] is True
    assert f"why findings failed status={error.status} code={error.code}" in _warnings(caplog)
    assert f"why metric={METRIC} periods=1 inputs=2 findings=0 audit=failed" in _infos(caplog)


async def test_findings_of_other_rows_are_not_shown_but_a_cut_page_is_not_a_no() -> None:
    # Ключи шагов не совпадают ни с одной находкой; следующая страница есть: «нет» сказать нельзя.
    snap = await _ask(_fas(trace=_trace(matched=False)), NAMED)
    text = snap.values["draft"]
    assert (
        "Среди первых 1000 замечаний сервиса по строкам входа нет; "
        "1 замечаний без привязки к ячейкам не сопоставлялись."
    ) in text
    assert "Числовой литерал" not in text
    assert snap.values["satisfactory"] is True


async def test_findings_of_other_rows_on_the_last_page_are_a_plain_no() -> None:
    fas = _fas(trace=_trace(matched=False))
    _no_token(fas)
    snap = await _ask(fas, NAMED)
    assert (
        "Замечаний сервиса анализа по строкам входа нет; "
        "1 замечаний без привязки к ячейкам не сопоставлялись."
    ) in snap.values["draft"]
    assert snap.values["satisfactory"] is True
    assert snap.values["satisfactory"] is True


async def test_a_finding_in_an_uncited_input_cell_matches() -> None:
    # Ячейка входа есть в шаге трассы и в строке, но цитаты у неё нет.
    analysis = _analysis([_ratio("2027")])
    analysis["citations"] = [c for c in analysis["citations"] if c["cell_id"] != "Model!D6"]
    fas = _fas(trace=_trace(matched=False), analysis=analysis)
    template = copy.deepcopy(fas.findings_body["items"][1])
    template["binding_key"] = None
    template["locations"] = [{"cell_id": "Model!D6"}]
    fas.findings_body = {**fas.findings_body, "items": [template]}
    snap = await _ask(fas, NAMED)
    assert "Числовой литерал в формуле — low, ячейка Model!D6" in snap.values["draft"]


async def test_findings_with_unhashable_keys_do_not_break_the_answer() -> None:
    fas = _fas()
    odd = {"code": "x", "binding_key": ["a"], "locations": [{"cell_id": ["b"]}, "junk"]}
    fas.findings_body = {**fas.findings_body, "items": [odd]}
    snap = await _ask(fas, NAMED)
    assert "по строкам входа нет" in snap.values["draft"]


async def test_a_label_comes_only_from_a_confirmed_citation() -> None:
    analysis = _analysis([_ratio("2027")])
    cell = _cit(analysis, "Model!D54")
    cell["period_id"] = ""
    cell["label"] = "Секрет"
    snap = await _ask(_fas(analysis=analysis), NAMED)
    text = snap.values["draft"]
    assert f"| Период | {METRIC} | net_debt | EBITDA |" in text
    assert "Секрет" not in text.split("Разложение", 1)[1]


async def test_a_label_that_repeats_a_name_is_made_unique_and_no_column_is_lost(
    caplog: pytest.LogCaptureFixture,
) -> None:
    analysis = _analysis([_ratio("2027")])
    _cit(analysis, "Model!D54")["label"] = "Период"
    _cit(analysis, "Model!D6")["label"] = METRIC
    with caplog.at_level(logging.INFO, logger="finance_context_agent.graph"):
        snap = await _ask(_fas(analysis=analysis), NAMED)
    text = snap.values["draft"]
    header = f"| Период | {METRIC} | Период (net_debt) | {METRIC} (ebitda) |"
    assert header in text
    assert "| 2027 | 2.50 | 1350 | 540 |" in text
    assert "why column renamed concept=net_debt" in _infos(caplog)


async def test_two_columns_with_the_same_label_keep_both() -> None:
    analysis = _analysis([_ratio("2027")])
    _cit(analysis, "Model!D54")["label"] = "Вход"
    _cit(analysis, "Model!D6")["label"] = "Вход"
    snap = await _ask(_fas(analysis=analysis), NAMED)
    text = snap.values["draft"]
    assert f"| Период | {METRIC} | Вход | Вход (ebitda) |" in text
    assert "| 2027 | 2.50 | 1350 | 540 |" in text


async def test_a_trace_without_steps_is_incomplete_and_has_no_table(
    caplog: pytest.LogCaptureFixture,
) -> None:
    trace = {**_trace(), "steps": []}
    with caplog.at_level(logging.INFO, logger="finance_context_agent.graph"):
        snap = await _ask(_fas(trace=trace), NAMED)
    text = snap.values["draft"]
    assert "След показателя неполный: нет входов." in text
    assert f"| Период | {METRIC} |" not in text
    assert f"trace_incomplete:{METRIC}:*" in snap.values["gaps"]
    assert f"why trace empty metric={METRIC}" in _warnings(caplog)


async def test_findings_of_a_book_that_is_loading_are_their_own_line(
    caplog: pytest.LogCaptureFixture,
) -> None:
    fas = _fas()
    fas.findings_error = FasPending(202, "load_not_finished")
    with caplog.at_level(logging.INFO, logger="finance_context_agent.graph"):
        snap = await _ask(fas, NAMED)
    assert (
        "Сервис анализа ещё загружает книгу, замечания получить пока нельзя."
        in snap.values["draft"]
    )
    assert "why findings pending status=202 code=load_not_finished" in _warnings(caplog)
    assert not _gaps_with_colon(snap)


async def test_a_finding_in_an_input_cell_matches_without_a_binding_key() -> None:
    fas = _fas(trace=_trace(matched=False))
    template = copy.deepcopy(fas.findings_body["items"][1])
    template["binding_key"] = None
    template["locations"] = [
        {"cell_id": "Model!D54", "row_key": "r", "axis_id": "a", "period_id": "p"}
    ]
    fas.findings_body = {**fas.findings_body, "items": [template]}
    snap = await _ask(fas, NAMED)
    assert "Числовой литерал в формуле — low, ячейка Model!D54" in snap.values["draft"]


async def test_inputs_without_a_binding_are_not_matched_and_nothing_is_asked(
    caplog: pytest.LogCaptureFixture,
) -> None:
    trace = _trace()
    for step in trace["steps"]:
        step["binding_key"] = None
        step["cell_ids"] = []
    analysis = _analysis([_ratio("2027", cell_ids=[])])
    fas = _fas(trace=trace, analysis=analysis)
    with caplog.at_level(logging.INFO, logger="finance_context_agent.graph"):
        await _ask(fas, NAMED)
    assert fas.findings_calls == []
    assert "why findings skipped reason=no_binding" in _infos(caplog)


async def test_the_no_binding_line_is_in_the_answer() -> None:
    trace = _trace()
    for step in trace["steps"]:
        step["binding_key"] = None
        step["cell_ids"] = []
    fas = _fas(trace=trace, analysis=_analysis([_ratio("2027")]))
    snap = await _ask(fas, NAMED)
    assert (
        "Сопоставить замечания сервиса со строками входа нельзя: у входов нет привязки."
        in snap.values["draft"]
    )


@pytest.mark.parametrize(
    "stale", [{"is_latest": False}, {"warnings": [{"code": "build_changed"}]}]
)
async def test_stale_findings_say_so(
    stale: dict[str, Any], caplog: pytest.LogCaptureFixture
) -> None:
    fas = _fas()
    fas.findings_body = {**fas.findings_body, **stale}
    with caplog.at_level(logging.INFO, logger="finance_context_agent.graph"):
        snap = await _ask(fas, NAMED)
    assert (
        "Сервис анализа не подтвердил, что замечания относятся к текущему состоянию книги."
        in snap.values["draft"]
    )
    assert any(line.startswith("why findings stale is_latest=") for line in _warnings(caplog))
    assert {
        "source": "fas",
        "metric": METRIC,
        "code": "findings_stale",
        "message": None,
    } in snap.values["warnings"]


async def test_fresh_findings_have_no_stale_line() -> None:
    snap = await _ask(_fas(), NAMED)
    assert "не подтвердил" not in snap.values["draft"]


async def test_more_than_five_findings_are_cut_with_the_rest_counted(
    caplog: pytest.LogCaptureFixture,
) -> None:
    fas = _fas()
    template = next(
        item for item in fas.findings_body["items"] if item["binding_key"] == MATCHED_KEY
    )
    fas.findings_body = {
        **fas.findings_body,
        "items": [
            {**copy.deepcopy(template), "fingerprint": f"fp{number}"} for number in range(7)
        ],
    }
    with caplog.at_level(logging.INFO, logger="finance_context_agent.graph"):
        snap = await _ask(fas, NAMED)
    text = snap.values["draft"]
    assert text.count("Числовой литерал в формуле — low") == 5
    assert "и ещё 2" in text
    assert snap.values["satisfactory"] is True
    assert "why findings truncated shown=1000" in _warnings(caplog)


async def test_a_rule_without_a_title_is_shown_by_its_code(
    caplog: pytest.LogCaptureFixture,
) -> None:
    fas = _fas()
    fas.titles_error = FasError(503, "dependency_unavailable", unavailable=True)
    with caplog.at_level(logging.INFO, logger="finance_context_agent.graph"):
        snap = await _ask(fas, NAMED)
    text = snap.values["draft"]
    assert "literal_in_formula — low, ячейка Проверки!B3" in text
    assert "missing_unit — low, ячейка —" in text
    assert "why rule_titles failed status=503 code=dependency_unavailable" in _warnings(caplog)
    assert snap.values["satisfactory"] is True


async def test_a_metric_that_is_not_computed_is_not_decomposed(
    caplog: pytest.LogCaptureFixture,
) -> None:
    rows = [
        {
            "metric": METRIC,
            "axis_id": "Model!r1",
            "period_id": "2027",
            "status": "not_computed",
            "reason": "grain_unknown",
            "cell_ids": [],
        }
    ]
    fas = _fas(analysis={**_analysis(rows), "citations": []})
    with caplog.at_level(logging.INFO, logger="finance_context_agent.graph"):
        snap = await _ask(fas, NAMED)
    assert f"{METRIC} не посчитан: grain_unknown." in snap.values["draft"]
    assert fas.trace_calls == []
    assert fas.findings_calls == []
    assert "why skipped reason=not_computed" in _infos(caplog)


async def test_a_why_kind_with_a_taken_metric_goes_the_metric_way(
    caplog: pytest.LogCaptureFixture,
) -> None:
    fas = _fas()
    ranker = FakeRanker().push("books", BOOKS).push_route("why", metric=METRIC)
    with caplog.at_level(logging.INFO, logger="finance_context_agent.graph"):
        snap = await _ask(fas, f"Почему {METRIC} в 2027 такой?", ranker)
    text = snap.values["draft"]
    assert f"| Период | {METRIC} | Чистый долг | EBITDA |" in text
    assert "| 2027 | 2.50 | 1350 | 540 |" in text
    assert {"kind": "metric_chosen", "metric": METRIC} in snap.values["assumptions"]
    assert [call["metric"] for call in fas.trace_calls] == [METRIC]
    assert "router path=why via=code" in _infos(caplog)


@pytest.mark.parametrize("then", ["metric", "compare"])
async def test_a_why_kind_with_a_second_part_says_it_is_not_answered(
    then: str, caplog: pytest.LogCaptureFixture
) -> None:
    ranker = FakeRanker().push("books", BOOKS).push_route("why", then=then, metric=METRIC)
    with caplog.at_level(logging.INFO, logger="finance_context_agent.graph"):
        snap = await _ask(_fas(), f"Почему {METRIC} в 2027 такой?", ranker)
    assert "Вторую часть вопроса спросите отдельно." in snap.values["draft"]
    assert f"then_unanswered:{then}" in snap.values["gaps"]
    assert f"router then skipped then={then} reason=why_first" in _infos(caplog)


async def test_a_why_kind_without_a_metric_keeps_the_dependents_path(
    caplog: pytest.LogCaptureFixture,
) -> None:
    fas = _fas()
    ranker = FakeRanker().push("books", BOOKS).push_route("why")
    model = ScriptedModel().push_text("перевод")
    with caplog.at_level(logging.INFO, logger="finance_context_agent.graph"):
        snap = await _ask(fas, "Почему всё так?", ranker, model)
    assert snap.values["draft"].startswith("Не понял, какую строку")
    assert fas.trace_calls == []
    assert fas.ratio_calls == []
    assert "router path=metric reason=no_leader" in _infos(caplog)
    # Ход строки «почему» не объясняет: ответ говорит об этом.
    assert "Почему — не разобрал: назовите показатель." in snap.values["draft"]
    assert "then_unanswered:why" in snap.values["gaps"]


async def test_a_why_kind_falls_back_to_dependents_when_ratios_fail(
    caplog: pytest.LogCaptureFixture,
) -> None:
    fas = _fas()

    async def broken(*args: Any, **kwargs: Any) -> dict[str, Any]:
        raise FasError(503, "dependency_unavailable", unavailable=True)

    fas.ratios = broken  # type: ignore[method-assign]
    ranker = (
        FakeRanker()
        .push("books", BOOKS)
        .push_route("why", metric=METRIC)
        .push_answers({"named": ("yes", {"yes": 0.9, "no": 0.1})})
    )
    model = ScriptedModel().push_text("перевод")
    with caplog.at_level(logging.INFO, logger="finance_context_agent.graph"):
        snap = await _ask(fas, "Почему всё так?", ranker, model)
    assert snap.values["draft"].startswith("Не понял, какую строку")
    assert (
        "router path=why fallback=influence reason=fas_error status=503 "
        "code=dependency_unavailable"
    ) in _warnings(caplog)
    assert fas.trace_calls == []
    assert "Почему — не разобрал: сервис анализа ответил ошибкой." in snap.values["draft"]
    assert "then_unanswered:why" in snap.values["gaps"]


async def test_the_why_log_has_no_labels_and_no_values(
    caplog: pytest.LogCaptureFixture,
) -> None:
    with caplog.at_level(logging.DEBUG):
        await _ask(_fas(), NAMED)
    lines = [r.getMessage() for r in caplog.records if r.getMessage().startswith("why ")]
    assert lines
    for line in lines:
        for secret in ("Чистый долг", "EBITDA", "1350", "540", "Проверки", "Числовой"):
            assert secret not in line


async def test_cited_labels_are_not_added_to_the_checked_literals() -> None:
    # Подписи цитат разрешает сверка по наблюдениям; своим литералом их делать нельзя.
    analysis = _analysis()
    _cit(analysis, "Model!D54")["label"] = "Кредит 2"
    snap = await _ask(_fas(analysis=analysis), NAMED)
    literals = [lit for calc in snap.values["calculations"] for lit in calc.get("literals", [])]
    assert "Кредит 2" not in literals
    assert "Кредит" in snap.values["draft"]


async def test_the_why_mode_survives_a_concept_question(
    caplog: pytest.LogCaptureFixture,
) -> None:
    fas = _fas()
    fas.after_decision[METRIC] = fas.analyses[METRIC]
    absent = {
        "metric": METRIC,
        "axis_id": "Model!r1",
        "period_id": "2027",
        "status": "input_absent",
    }
    fas.analyses[METRIC] = {
        "analysis_id": "a0",
        "result_data": {"ratios": [absent]},
        "citations": [],
        "needs_input": [{"kind": "concept", "reason": "concept_unknown", "subject": "cfads"}],
    }
    fas.question_list = [
        {
            "question_id": "q1",
            "kind": "concept",
            "subject": "cfads",
            "reason": "ambiguous",
            "needed_by": [METRIC],
            "status": "open",
            "candidates": [{"binding_key": "bk1", "row_ref": "DCF|10|DCF!r3", "label": "CFADS"}],
        }
    ]
    graph = _graph(_why_ranker(), fas)
    await graph.ainvoke(new_turn_input(NAMED, JOB), run_config("t"), durability="sync")
    paused = await graph.aget_state(run_config("t"))
    assert paused.values["ask"]["mode"] == "why"
    with caplog.at_level(logging.INFO, logger="finance_context_agent.graph"):
        await graph.ainvoke(Command(resume="1"), run_config("t"), durability="sync")
    snap = await graph.aget_state(run_config("t"))
    assert f"| Период | {METRIC} | Чистый долг | EBITDA |" in snap.values["draft"]
    assert "ask resumed mode=why then=-" in _infos(caplog)


def _concept_fas() -> FakeFas:
    fas = _fas()
    fas.after_decision[METRIC] = fas.analyses[METRIC]
    absent = {
        "metric": METRIC,
        "axis_id": "Model!r1",
        "period_id": "2027",
        "status": "input_absent",
    }
    fas.analyses[METRIC] = {
        "analysis_id": "a0",
        "result_data": {"ratios": [absent]},
        "citations": [],
        "needs_input": [{"kind": "concept", "reason": "concept_unknown", "subject": "cfads"}],
    }
    fas.question_list = [
        {
            "question_id": "q1",
            "kind": "concept",
            "subject": "cfads",
            "reason": "ambiguous",
            "needed_by": [METRIC],
            "status": "open",
            "candidates": [{"binding_key": "bk1", "row_ref": "DCF|10|DCF!r3", "label": "CFADS"}],
        }
    ]
    return fas


async def test_the_second_part_survives_a_concept_question(
    caplog: pytest.LogCaptureFixture,
) -> None:
    ranker = FakeRanker().push("books", BOOKS).push_route("why", then="compare", metric=METRIC)
    graph = _graph(ranker, _concept_fas())
    await graph.ainvoke(new_turn_input(NAMED, JOB), run_config("t"), durability="sync")
    paused = await graph.aget_state(run_config("t"))
    assert paused.values["ask"]["mode"] == "why"
    assert paused.values["ask"]["then"] == "compare"
    assert "Вторую часть вопроса" not in paused.values["user_question"]
    with caplog.at_level(logging.INFO, logger="finance_context_agent.graph"):
        await graph.ainvoke(Command(resume="1"), run_config("t"), durability="sync")
    snap = await graph.aget_state(run_config("t"))
    assert f"| Период | {METRIC} | Чистый долг | EBITDA |" in snap.values["draft"]
    assert "Вторую часть вопроса спросите отдельно." in snap.values["draft"]
    assert "then_unanswered:compare" in snap.values["gaps"]
    assert "ask resumed mode=why then=compare" in _infos(caplog)


async def _paused_why_compare(fas: FakeFas) -> tuple[Any, Any]:
    ranker = FakeRanker().push("books", BOOKS).push_route("why", then="compare", metric=METRIC)
    graph = _graph(ranker, fas)
    await graph.ainvoke(new_turn_input(NAMED, JOB), run_config("t"), durability="sync")
    return graph, run_config("t")


async def test_the_second_part_is_named_when_the_recompute_is_not_computed() -> None:
    fas = _concept_fas()
    fas.after_decision[METRIC] = fas.analyses[METRIC]  # после решения всё ещё не посчитано
    graph, config = await _paused_why_compare(fas)
    await graph.ainvoke(Command(resume="1"), config, durability="sync")
    snap = await graph.aget_state(config)
    assert snap.values["draft"].startswith("Выбор записан.")
    assert "Вторую часть вопроса спросите отдельно." in snap.values["draft"]
    assert "then_unanswered:compare" in snap.values["gaps"]


async def test_the_second_part_is_named_when_the_recompute_fails() -> None:
    fas = _concept_fas()
    graph, config = await _paused_why_compare(fas)

    async def broken(*args: Any, **kwargs: Any) -> dict[str, Any]:
        raise FasError(503, "dependency_unavailable", unavailable=True)

    fas.ratios = broken  # type: ignore[method-assign]
    await graph.ainvoke(Command(resume="1"), config, durability="sync")
    snap = await graph.aget_state(config)
    assert "Пересчитать" in snap.values["draft"]
    assert "Вторую часть вопроса спросите отдельно." in snap.values["draft"]
    assert "then_unanswered:compare" in snap.values["gaps"]


async def test_an_unknown_then_travels_to_the_next_pause() -> None:
    fas = _concept_fas()
    graph, config = await _paused_why_compare(fas)
    paused = await graph.aget_state(config)
    await graph.aupdate_state(config, {"ask": {**paused.values["ask"], "then": "weird"}})
    # После решения сервис снова спрашивает понятие: продолжение — новая пауза.
    fas.question_list.append({**fas.question_list[0], "question_id": "q2", "subject": "debt"})
    fas.after_decision[METRIC] = {
        **fas.analyses[METRIC],
        "needs_input": [{"kind": "concept", "reason": "concept_unknown", "subject": "debt"}],
    }
    await graph.ainvoke(Command(resume="1"), config, durability="sync")
    snap = await graph.aget_state(config)
    assert snap.next == ("ask_user",)
    assert snap.values["ask"]["then"] == "weird"
    assert snap.values["ask"]["mode"] == "why"


async def test_the_foreign_ask_gets_the_note_and_no_paused_log(
    caplog: pytest.LogCaptureFixture,
) -> None:
    ranker = FakeRanker().push("books", BOOKS).push_route("why", then="compare", metric=METRIC)
    graph = _graph(ranker, _concept_fas())
    # Книги нет среди своих: вопрос сервиса — справка, пауза не возвращается.
    with caplog.at_level(logging.INFO, logger="finance_context_agent.graph"):
        await graph.ainvoke(
            new_turn_input(NAMED, "other-job"), run_config("t"), durability="sync"
        )
    snap = await graph.aget_state(run_config("t"))
    assert snap.next == ()
    assert "Вторую часть вопроса спросите отдельно." in snap.values["draft"]
    assert "then_unanswered:compare" in snap.values["gaps"]
    assert "router then skipped then=compare reason=paused" not in _infos(caplog)


async def test_declining_the_metric_in_a_why_menu_keeps_the_mode_in_the_answer(
    caplog: pytest.LogCaptureFixture,
) -> None:
    ranker = FakeRanker().push("books", BOOKS).push_route(
        "why", metric=METRIC, metric_probabilities=MENU
    )
    graph = _graph(ranker, _two_metrics(), ScriptedModel().push_text("перевод"))
    paused = await _start(graph, NAMED)
    assert paused.values["ask"]["mode"] == "why"
    with caplog.at_level(logging.INFO, logger="finance_context_agent.graph"):
        snap = await _reply(graph, "0")
    assert "Почему — не разобрал: вы не выбрали показатель." in snap.values["draft"]
    assert "then_unanswered:why" in snap.values["gaps"]
    assert "ask closed reason=declined kind=metric_pick mode=why" in _infos(caplog)


async def test_the_path_menu_keeps_the_second_part_with_a_sure_metric(
    caplog: pytest.LogCaptureFixture,
) -> None:
    ranker = (
        FakeRanker()
        .push("books", BOOKS)
        .push_route("why", then="compare", kind_probabilities=UNSURE_KIND)
        .push_metric(METRIC, {METRIC: 0.90})
    )
    graph = _graph(ranker, _fas())
    paused = await _start(graph, NAMED)
    assert paused.values["ask"]["kind"] == "route_pick"
    with caplog.at_level(logging.INFO, logger="finance_context_agent.graph"):
        snap = await _reply(graph, "1")
    assert DECOMPOSED in snap.values["draft"]
    assert "Вторую часть вопроса спросите отдельно." in snap.values["draft"]
    assert "then_unanswered:compare" in snap.values["gaps"]
    assert "router then unknown reason=path_chosen_by_user mode=why" not in _infos(caplog)


async def test_the_path_menu_keeps_the_second_part_with_an_unsure_metric() -> None:
    ranker = (
        FakeRanker()
        .push("books", BOOKS)
        .push_route("why", then="compare", kind_probabilities=UNSURE_KIND)
        .push_metric(METRIC, MENU)
    )
    graph = _graph(ranker, _two_metrics())
    await _start(graph, NAMED)
    paused = await _reply(graph, "1")
    assert paused.values["ask"]["kind"] == "metric_pick"
    assert paused.values["ask"]["mode"] == "why"
    assert paused.values["ask"]["then"] == "compare"
    snap = await _reply(graph, "1")
    assert DECOMPOSED in snap.values["draft"]
    assert "then_unanswered:compare" in snap.values["gaps"]


KIND_PICK = {"metric": 0.40, "row": 0.35, "other": 0.05}


async def test_the_kind_menu_metric_with_a_why_second_part_decomposes() -> None:
    ranker = (
        FakeRanker()
        .push("books", BOOKS)
        .push_route("metric", then="why", kind_probabilities=KIND_PICK)
        .push_metric(METRIC, {METRIC: 0.90})
    )
    graph = _graph(ranker, _fas())
    paused = await _start(graph, NAMED)
    assert paused.values["ask"]["kind"] == "route_pick"
    snap = await _reply(graph, "1")
    assert DECOMPOSED in snap.values["draft"]
    assert "then_unanswered:why" not in snap.values["gaps"]


async def test_the_kind_menu_metric_with_a_metric_second_part_names_it() -> None:
    ranker = (
        FakeRanker()
        .push("books", BOOKS)
        .push_route("metric", then="metric", kind_probabilities=KIND_PICK)
        .push_metric(METRIC, {METRIC: 0.90})
    )
    graph = _graph(ranker, _fas())
    await _start(graph, NAMED)
    snap = await _reply(graph, "1")
    # Второй показатель считает ``_after_first`` (правка #30); имя не названо — говорим об этом.
    assert "Второй показатель определить не удалось" in snap.values["draft"]
    assert "metrics_unclear" in snap.values["gaps"]


async def test_the_kind_menu_metric_menu_with_a_metric_second_part_says_so(
    caplog: pytest.LogCaptureFixture,
) -> None:
    ranker = (
        FakeRanker()
        .push("books", BOOKS)
        .push_route("metric", then="metric", kind_probabilities=KIND_PICK)
        .push_metric(METRIC, MENU)
    )
    graph = _graph(ranker, _two_metrics())
    await _start(graph, NAMED)
    with caplog.at_level(logging.INFO, logger="finance_context_agent.graph"):
        paused = await _reply(graph, "1")
    assert paused.values["ask"]["kind"] == "metric_pick"
    # Вторая часть живёт в паузе и считается после ответа человека (правка #30).
    assert paused.values["ask"]["then"] == "metric"
    infos = [r.getMessage() for r in caplog.records if r.levelno == logging.INFO]
    carried = "router then carried_in_pause then=metric metrics=- kind=metric_pick"
    assert carried in infos
    warnings = [r.getMessage() for r in caplog.records if r.levelno >= logging.WARNING]
    assert not [line for line in warnings if line.startswith("router then lost")]


async def test_the_influence_answer_to_a_why_names_the_second_part() -> None:
    from tests.test_graph import _trace, _trace_edge, _trace_node, _value_row

    document = _trace(
        [_trace_node("EBITDA!C10", "ebitda"), _trace_node("OCF!D20", "ocf", 1)],
        [_trace_edge("OCF!D20", "EBITDA!C10")],
    )
    parser = FakeParser()
    parser.rows[JOB] = [_value_row("ebitda", "EBITDA"), _value_row("ocf", "OCF")]
    parser.traces[(JOB, "ebitda")] = document
    parser.observations[(JOB, "ocf")] = [observation("ocf", "Y1", "11", "D20", label="OCF")]
    ranker = FakeRanker().push("books", BOOKS).push_route("why", then="compare")
    graph = build_graph(
        parser,
        ScriptedModel(),
        InMemorySaver(),
        Settings(_env_file=None, router_enabled=True),
        registry=MemoryBookRegistry({owner_key("local", "local"): [JOB]}),
        ranker=ranker,
        fas=_fas(),
    )
    await graph.ainvoke(
        new_turn_input("На что влияет EBITDA?", JOB), run_config("t"), durability="sync"
    )
    snap = await graph.aget_state(run_config("t"))
    assert "зависимост" in snap.values["draft"]
    assert "Вторую часть вопроса спросите отдельно." in snap.values["draft"]
    assert "then_unanswered:compare" in snap.values["gaps"]


async def test_declining_in_a_menu_with_an_unknown_mode_names_the_value(
    caplog: pytest.LogCaptureFixture,
) -> None:
    ranker = FakeRanker().push("books", BOOKS).push_route(
        "why", metric=METRIC, metric_probabilities=MENU
    )
    graph = _graph(ranker, _two_metrics(), ScriptedModel().push_text("перевод"))
    config = run_config("t")
    paused = await _start(graph, NAMED)
    await graph.aupdate_state(config, {"ask": {**paused.values["ask"], "mode": "weird"}})
    with caplog.at_level(logging.INFO, logger="finance_context_agent.graph"):
        snap = await _reply(graph, "0")
    assert "Вторую часть вопроса спросите отдельно." in snap.values["draft"]
    assert "then_unanswered:weird" in snap.values["gaps"]
    assert "ask mode unknown mode=weird" in [
        r.getMessage() for r in caplog.records if r.levelno >= logging.WARNING
    ]


def test_an_unknown_router_then_is_logged(caplog: pytest.LogCaptureFixture) -> None:
    from finance_context_agent import graph as graph_module

    with caplog.at_level(logging.WARNING, logger="finance_context_agent.graph"):
        assert graph_module._unanswered_then("why", "weird") == ""
    assert "router then unknown then=weird" in [r.getMessage() for r in caplog.records]


async def test_the_unavailable_analysis_service_is_named_in_a_why_answer() -> None:
    ranker = FakeRanker().push("books", BOOKS).push_route("why", metric=METRIC)
    parser = FakeParser()
    parser.rows[JOB] = [catalog_row("traffic", "Traffic Evolution")]
    graph = build_graph(
        parser,
        ScriptedModel().push_text("перевод"),
        InMemorySaver(),
        Settings(_env_file=None, router_enabled=True),
        registry=MemoryBookRegistry({owner_key("local", "local"): [JOB]}),
        ranker=ranker,
        fas=None,
    )
    await graph.ainvoke(new_turn_input(NAMED, JOB), run_config("t"), durability="sync")
    snap = await graph.aget_state(run_config("t"))
    assert "Почему — не разобрал: сервис анализа недоступен." in snap.values["draft"]
    assert "then_unanswered:why" in snap.values["gaps"]


async def test_a_metric_kind_with_a_why_second_part_and_no_leader_says_so() -> None:
    ranker = FakeRanker().push("books", BOOKS).push_route("metric", then="why")
    # Показатель в вопросе по имени не назван (иначе его взял бы код): лидера нет.
    snap = await _ask(
        _fas(), "Почему такой долг в 2027?", ranker, ScriptedModel().push_text("перевод")
    )
    assert "Почему — не разобрал: назовите показатель." in snap.values["draft"]
    assert "then_unanswered:why" in snap.values["gaps"]


async def test_an_old_ask_without_then_resumes_without_the_note(
    caplog: pytest.LogCaptureFixture,
) -> None:
    ranker = FakeRanker().push("books", BOOKS).push_route("why", then="compare", metric=METRIC)
    graph = _graph(ranker, _concept_fas())
    config = run_config("t")
    await graph.ainvoke(new_turn_input(NAMED, JOB), config, durability="sync")
    paused = await graph.aget_state(config)
    old = {key: value for key, value in paused.values["ask"].items() if key != "then"}
    await graph.aupdate_state(config, {"ask": old})
    with caplog.at_level(logging.INFO, logger="finance_context_agent.graph"):
        await graph.ainvoke(Command(resume="1"), config, durability="sync")
    snap = await graph.aget_state(config)
    assert f"| Период | {METRIC} | Чистый долг | EBITDA |" in snap.values["draft"]
    assert "Вторую часть вопроса" not in snap.values["draft"]
    assert not [gap for gap in snap.values["gaps"] if gap.startswith("then_unanswered")]
    assert "ask resumed mode=why then=-" in _infos(caplog)


# --- Режим «почему», известный до уточнения показателя, доживает до ответа ------------------


MENU = {METRIC: 0.40, "icr": 0.30}
UNSURE_KIND = {"why": 0.40, "row": 0.35, "other": 0.05}
DECOMPOSED = f"| Период | {METRIC} | Чистый долг | EBITDA |"


def _two_metrics() -> FakeFas:
    fas = _fas()
    fas.add_metric("icr", "Коэффициент покрытия процентов")
    return fas


async def _start(graph: Any, question: str) -> Any:
    await graph.ainvoke(new_turn_input(question, JOB), run_config("t"), durability="sync")
    return await graph.aget_state(run_config("t"))


async def _reply(graph: Any, text: str) -> Any:
    await graph.ainvoke(Command(resume=text), run_config("t"), durability="sync")
    return await graph.aget_state(run_config("t"))


@pytest.mark.parametrize("then", ["none", "compare"])
async def test_the_why_kind_with_a_metric_menu_keeps_the_mode(
    then: str, caplog: pytest.LogCaptureFixture
) -> None:
    ranker = FakeRanker().push("books", BOOKS).push_route(
        "why", then=then, metric=METRIC, metric_probabilities=MENU
    )
    graph = _graph(ranker, _two_metrics())
    with caplog.at_level(logging.INFO, logger="finance_context_agent.graph"):
        paused = await _start(graph, NAMED)
        assert paused.next == ("ask_user",)
        assert paused.values["ask"]["kind"] == "metric_pick"
        assert paused.values["ask"]["mode"] == "why"
        # Вопрос-меню не получает строку о второй части: её скажет ответ.
        assert "Вторую часть вопроса" not in paused.values["user_question"]
        assert paused.values["ask"].get("then", "none") == then
        snap = await _reply(graph, "1")
    assert DECOMPOSED in snap.values["draft"]
    assert "router path=why metric=none reason=not_take" not in _infos(caplog)
    # Вторая часть, которую ход не ответит, доживает до ответа вместе с режимом.
    if then == "none":
        assert "ask resumed mode=why then=-" in _infos(caplog)
        assert "Вторую часть вопроса" not in snap.values["draft"]
        assert not [gap for gap in snap.values["gaps"] if gap.startswith("then_unanswered")]
    else:
        assert "Вторую часть вопроса спросите отдельно." in snap.values["draft"]
        assert "then_unanswered:compare" in snap.values["gaps"]
        assert f"ask resumed mode=why then={then}" in _infos(caplog)


async def test_the_path_menu_why_with_a_sure_metric_gives_the_decomposition(
    caplog: pytest.LogCaptureFixture,
) -> None:
    ranker = (
        FakeRanker()
        .push("books", BOOKS)
        .push_route("why", kind_probabilities=UNSURE_KIND)
        .push_metric(METRIC, {METRIC: 0.90})
    )
    graph = _graph(ranker, _fas())
    paused = await _start(graph, NAMED)
    assert paused.values["ask"]["kind"] == "route_pick"
    with caplog.at_level(logging.INFO, logger="finance_context_agent.graph"):
        snap = await _reply(graph, "1")
    assert DECOMPOSED in snap.values["draft"]
    assert "then_unanswered:why" not in snap.values["gaps"]
    assert "router path=why via=metric_turn" in _infos(caplog)


async def test_a_person_chosen_why_without_metrics_does_not_log_an_auto_choice(
    caplog: pytest.LogCaptureFixture,
) -> None:
    # Путь «почему» выбрал человек: лог причины не называет это автовыбором роутера.
    ranker = FakeRanker().push("books", BOOKS).push_route("why", kind_probabilities=UNSURE_KIND)
    graph = _graph(ranker, FakeFas(), ScriptedModel().push_text("перевод"))
    await _start(graph, NAMED)
    with caplog.at_level(logging.INFO, logger="finance_context_agent.graph"):
        await _reply(graph, "1")
    assert not [line for line in _warnings(caplog) if "auto_choice" in line]
    assert "router metric unmet reason=empty_catalog mode=why fallback=path" in _warnings(caplog)


async def test_the_path_menu_why_with_an_unsure_metric_keeps_the_mode(
    caplog: pytest.LogCaptureFixture,
) -> None:
    ranker = (
        FakeRanker()
        .push("books", BOOKS)
        .push_route("why", kind_probabilities=UNSURE_KIND)
        .push_metric(METRIC, MENU)
    )
    graph = _graph(ranker, _two_metrics())
    await _start(graph, NAMED)
    with caplog.at_level(logging.INFO, logger="finance_context_agent.graph"):
        paused = await _reply(graph, "1")
        assert paused.values["ask"]["kind"] == "metric_pick"
        assert paused.values["ask"]["mode"] == "why"
        snap = await _reply(graph, "1")
    assert DECOMPOSED in snap.values["draft"]
    assert "ask resumed mode=why then=-" in _infos(caplog)


# --- Равнозначные маршруты (фаза 6б, шаг 6) --------------------------------------------------


@pytest.mark.parametrize("question", [NAMED, UNNAMED])
async def test_the_why_kind_and_the_metric_with_then_why_answer_the_same(question: str) -> None:
    """``kind=why`` с показателем и ``kind=metric, then=why`` идут в один ``_metric_path``.

    На этом держится оценка роутера: ``scripts/router_eval.py`` засчитывает оба маршрута как верные
    друг за друга (``equivalent_route``).
    """
    by_kind = FakeRanker().push("books", BOOKS).push_route("why", metric=METRIC)
    by_then = FakeRanker().push("books", BOOKS).push_route("metric", metric=METRIC, then="why")
    first = await _ask(_fas(), question, by_kind)
    second = await _ask(_fas(), question, by_then)
    assert first.values["draft"] == second.values["draft"]
    assert first.values["steps"] == second.values["steps"]
    assert first.values["gaps"] == second.values["gaps"]
    assert first.values["assumptions"] == second.values["assumptions"]
    assert first.values["satisfactory"] is second.values["satisfactory"] is True
    # Это именно разложение «почему», а не просто таблица значений.
    assert f"| Период | {METRIC} | Чистый долг | EBITDA |" in first.values["draft"]


async def test_a_why_question_about_another_book_is_answered_from_the_open_one() -> None:
    parser = FakeParser()
    parser.rows[JOB] = [catalog_row("traffic", "Traffic Evolution")]
    for job, name in ((JOB, "Base.xlsx"), ("job-2", "Solar Plan.xlsx")):
        parser.jobs.append({"job_id": job, "source_filename": name, "status": "succeeded"})
    graph = build_graph(
        parser,
        ScriptedModel(),
        InMemorySaver(),
        Settings(_env_file=None, router_enabled=True),
        registry=MemoryBookRegistry({owner_key("local", "local"): [JOB, "job-2"]}),
        ranker=_why_ranker(),
        fas=_fas(),
    )
    turn = new_turn_input(f"Почему упал {METRIC} по книге Solar Plan.xlsx в 2027?", JOB)
    turn["book_name"] = "Base.xlsx"
    await graph.ainvoke(turn, run_config("t"), durability="sync")
    snap = await graph.aget_state(run_config("t"))
    text = snap.values["draft"]
    assert "Разбор «почему» делаю по открытой книге «Base.xlsx»" in text
    assert "part_book_unsupported_mode:solar plan.xlsx" in snap.values["gaps"]
    assert f"| Период | {METRIC} | Чистый долг | EBITDA |" in text
