"""Сравнение показателя за два периода одной книги: один ``ratios``, разница через ``calculate``."""

from __future__ import annotations

import logging
from typing import Any

import pytest
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from finance_context_agent import graph as graph_module
from finance_context_agent.clients.fas import FasError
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
    cells_from_citations,
)

JOB = "job-1"
METRIC = "dscr"
BOOKS = {"books": 0.95, "other": 0.01}
# Значения по умолчанию: 2026 -> 1.8, 2027 -> 2.25.
VALUES = {"2026": 1.8, "2027": 2.25}


# Столбец листа Model для каждого периода: ячейки входов — буква и строка, как в книге.
COLUMNS = {"2025": "B", "2026": "C", "2027": "D", "2027Q1": "E", "2027Q2": "F", "2030": "G"}


def _row(period: str, value: float, **extra: Any) -> dict[str, Any]:
    column = COLUMNS[period]
    return {
        "metric": METRIC,
        "axis_id": "Model!r1",
        "period_id": period,
        "value_f": value,
        "status": "computed",
        "cell_ids": [f"Model!{column}1", f"Model!{column}2"],
        **extra,
    }


def _analysis(rows: list[dict[str, Any]], *, cited: bool = True) -> dict[str, Any]:
    citations = []
    for row in rows:
        if not cited:
            continue
        for number, cell_id in enumerate(row["cell_ids"], start=1):
            citations.append(
                {
                    "cell_id": cell_id,
                    "sheet": "Model",
                    "cell": cell_id.split("!")[1],
                    "row_key": f"Model|{number}|Model!r1",
                    "axis_id": "Model!r1",
                    "period_id": row["period_id"],
                    "label": f"Вход {number}",
                    "value": str(100 * number),
                    "value_status": "cached",
                    "scale_factor": None,
                    "normalized_value": str(100 * number),
                    "binding_key": f"bk-{number}",
                }
            )
    return {
        "analysis_id": "a1",
        "result_data": {"ratios": rows},
        "citations": citations,
        "needs_input": [],
    }


def _fas(rows: list[dict[str, Any]] | None = None, *, drop_citations_of: str = "") -> FakeFas:
    rows = rows if rows is not None else [_row(p, v) for p, v in VALUES.items()]
    analysis = _analysis(rows)
    if drop_citations_of:
        analysis["citations"] = [
            c for c in analysis["citations"] if c["period_id"] != drop_citations_of
        ]
    fas = FakeFas().add_metric(METRIC, "Коэффициент покрытия")
    fas.analyses[METRIC] = analysis
    return fas


def _fas2() -> FakeFas:
    """Каталог из двух показателей: вопрос ``metric`` с двумя вариантами уходит в CLM."""
    return _fas().add_metric("icr", "Покрытие процентов")


def _graph(
    ranker: FakeRanker,
    fas: FakeFas,
    model: ScriptedModel | None = None,
    *,
    lock_ttl_sec: int = 900,
    parser: FakeParser | None = None,
):
    parser = parser or FakeParser()
    parser.rows[JOB] = [catalog_row("traffic", "Traffic Evolution")]
    cells_from_citations(parser, fas, [JOB])
    return build_graph(
        parser,
        model or ScriptedModel(),
        InMemorySaver(),
        Settings(_env_file=None, router_enabled=True, lock_ttl_sec=lock_ttl_sec),
        registry=MemoryBookRegistry({owner_key("local", "local"): [JOB]}),
        ranker=ranker,
        fas=fas,
    )


def _then_compare(**route: Any) -> FakeRanker:
    route.setdefault("then", "compare")
    return FakeRanker().push("books", BOOKS).push_route("metric", metric=METRIC, **route)


def _kind_compare(**route: Any) -> FakeRanker:
    return FakeRanker().push("books", BOOKS).push_route("compare", **route)


async def _ask(
    fas: FakeFas,
    question: str,
    ranker: FakeRanker | None = None,
    model: ScriptedModel | None = None,
    *,
    lock_ttl_sec: int = 900,
):
    graph = _graph(ranker or _then_compare(), fas, model, lock_ttl_sec=lock_ttl_sec)
    await graph.ainvoke(new_turn_input(question, JOB), run_config("t"), durability="sync")
    return await graph.aget_state(run_config("t"))


def _infos(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [r.getMessage() for r in caplog.records if r.levelno == logging.INFO]


def _warnings(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [r.getMessage() for r in caplog.records if r.levelno >= logging.WARNING]


def _compare_step(snap: Any) -> dict[str, Any]:
    return next(step for step in snap.values["steps"] if step.get("kind") == "compare")


ASK = "Как изменился DSCR с 2027 к 2026?"


async def test_then_compare_gives_the_difference_and_the_percent(
    caplog: pytest.LogCaptureFixture,
) -> None:
    fas = _fas()
    with caplog.at_level(logging.INFO, logger="finance_context_agent.graph"):
        snap = await _ask(fas, ASK)
    text = snap.values["draft"]
    # Значения обоих периодов, затем разница: задан переход из 2027 к 2026.
    assert text.startswith("dscr\n\n| Период | Значение | Ячейки входов |")
    assert "| 2026 | 1.80 |" in text
    assert "| 2027 | 2.25 |" in text
    assert "dscr: 2026 к 2027 — -0.45 (-20.00%)." in text
    # Сверка приняла числа разницы: ответ не заменён отказом.
    assert snap.values["satisfactory"] is True
    assert not [gap for gap in snap.values["gaps"] if ":" in gap]
    assert _compare_step(snap) == {
        "kind": "compare",
        "metric": METRIC,
        "base": "2027",
        "other": "2026",
        "delta": True,
    }
    assert len(fas.ratio_calls) == 1
    assert {"kind": "metric_chosen", "metric": METRIC} in snap.values["assumptions"]
    assert f"compare metric={METRIC} base=2027 other=2026 delta=yes pct=yes" in _infos(caplog)


async def test_unordered_periods_use_chronology() -> None:
    snap = await _ask(_fas(), "DSCR в 2027 и в 2026")
    text = snap.values["draft"]
    assert "dscr: 2027 к 2026 — +0.45 (+25.00%)." in text
    assert snap.values["satisfactory"] is True
    assert _compare_step(snap)["base"] == "2026"


async def test_the_base_follows_the_text_order_not_the_order_of_matching() -> None:
    # Точный id периода (2027Q1) находится раньше года (2026), но в тексте он второй.
    rows = [_row("2026", 1.8), _row("2027Q1", 2.25)]
    snap = await _ask(_fas(rows), "DSCR в 2026 и в 2027Q1")
    assert _compare_step(snap)["base"] == "2026"
    assert "dscr: 2027Q1 к 2026 — +0.45 (+25.00%)." in snap.values["draft"]


@pytest.mark.parametrize("question", ["DSCR в 2027 и как он изменился", "Сравни DSCR"])
async def test_fewer_than_two_periods_asks_for_two(
    question: str, caplog: pytest.LogCaptureFixture
) -> None:
    named = 1 if "2027" in question else 0
    with caplog.at_level(logging.INFO, logger="finance_context_agent.graph"):
        snap = await _ask(_fas(), question)
    text = snap.values["draft"]
    assert "Для сравнения назовите два периода. Есть значения за: 2026, 2027." in text
    assert f"compare_sides:{METRIC}" in snap.values["gaps"]
    assert snap.values["satisfactory"] is False
    assert not any(step.get("kind") == "compare" for step in snap.values["steps"])
    assert f"compare skipped reason=periods_named_{named}" in _infos(caplog)


@pytest.mark.parametrize("question", ["DSCR в 2025, 2026 и 2027", "DSCR с 2025 по 2027"])
async def test_more_than_two_periods_is_refused(
    question: str, caplog: pytest.LogCaptureFixture
) -> None:
    rows = [_row("2025", 1.5), _row("2026", 1.8), _row("2027", 2.25)]
    with caplog.at_level(logging.INFO, logger="finance_context_agent.graph"):
        snap = await _ask(_fas(rows), question)
    assert "Сравниваю только два периода: назовите два." in snap.values["draft"]
    assert f"compare_sides:{METRIC}" in snap.values["gaps"]
    assert "compare skipped reason=periods_named_3" in _infos(caplog)


async def test_a_year_with_quarters_is_many_rows(caplog: pytest.LogCaptureFixture) -> None:
    rows = [_row("2027Q1", 2.0), _row("2027Q2", 2.5), _row("2026", 1.8)]
    with caplog.at_level(logging.INFO, logger="finance_context_agent.graph"):
        snap = await _ask(_fas(rows), "DSCR в 2027 и в 2026")
    assert "За 2027 несколько значений (2027Q1, 2027Q2): назовите один." in snap.values["draft"]
    assert f"compare_sides:{METRIC}" in snap.values["gaps"]
    assert not any(step.get("kind") == "compare" for step in snap.values["steps"])
    assert "compare skipped reason=many_rows" in _infos(caplog)


async def test_an_absent_period_keeps_the_period_absent_answer(
    caplog: pytest.LogCaptureFixture,
) -> None:
    with caplog.at_level(logging.INFO, logger="finance_context_agent.graph"):
        snap = await _ask(_fas(), "DSCR в 2027 и в 2030")
    assert "period_absent:2030" in snap.values["gaps"]
    assert "За 2030 не рассчитан" in snap.values["draft"]
    assert not any(step.get("kind") == "compare" for step in snap.values["steps"])
    assert "compare skipped reason=period_absent" in _infos(caplog)


async def test_a_different_variant_blocks_the_difference(
    caplog: pytest.LogCaptureFixture,
) -> None:
    rows = [_row("2026", 1.8, variant="annual"), _row("2027", 2.25, variant="ltm")]
    with caplog.at_level(logging.INFO, logger="finance_context_agent.graph"):
        snap = await _ask(_fas(rows), "DSCR в 2026 и в 2027")
    text = snap.values["draft"]
    assert "| 2026 | 1.80 |" in text
    assert "| 2027 | 2.25 |" in text
    assert "В этих периодах dscr считается по-разному: annual и ltm." in text
    assert " к 2026 — " not in text
    assert f"compare_blocked:{METRIC}:variant" in snap.values["gaps"]
    assert "compare blocked reason=variant" in _infos(caplog)
    assert not any(step.get("kind") == "compare" for step in snap.values["steps"])


async def test_a_fact_against_a_forecast_blocks_the_difference(
    caplog: pytest.LogCaptureFixture,
) -> None:
    rows = [_row("2026", 1.8, period_marker="fact"), _row("2027", 2.25, period_marker="forecast")]
    with caplog.at_level(logging.INFO, logger="finance_context_agent.graph"):
        snap = await _ask(_fas(rows), "DSCR в 2026 и в 2027")
    text = snap.values["draft"]
    assert "| 2027 | 2.25 |" in text
    assert "Сравнивается fact с forecast, разницу не считаю." in text
    assert f"compare_blocked:{METRIC}:marker" in snap.values["gaps"]
    assert "compare blocked reason=marker" in _infos(caplog)


async def test_a_marker_on_one_side_only_blocks_the_difference() -> None:
    rows = [_row("2026", 1.8), _row("2027", 2.25, period_marker="forecast")]
    snap = await _ask(_fas(rows), "DSCR в 2026 и в 2027")
    assert f"compare_blocked:{METRIC}:marker" in snap.values["gaps"]


async def test_an_unconfirmed_row_blocks_the_difference(
    caplog: pytest.LogCaptureFixture,
) -> None:
    with caplog.at_level(logging.INFO, logger="finance_context_agent.graph"):
        snap = await _ask(_fas(drop_citations_of="2026"), "DSCR в 2026 и в 2027")
    text = snap.values["draft"]
    assert "Значение за 2026 не подтверждено цитатами, разницу не считаю." in text
    assert f"compare_blocked:{METRIC}:unconfirmed" in snap.values["gaps"]
    assert f"unconfirmed:{METRIC}:2026" in snap.values["gaps"]
    assert "compare blocked reason=unconfirmed" in _infos(caplog)
    assert "| 2027 | 2.25 |" in text


@pytest.mark.parametrize(("base", "delta"), [(0.0, "+2.00"), (-1.0, "+3.00")])
async def test_a_base_that_is_not_positive_has_no_percent(
    base: float, delta: str, caplog: pytest.LogCaptureFixture
) -> None:
    rows = [_row("2026", base), _row("2027", 2.0)]
    with caplog.at_level(logging.INFO, logger="finance_context_agent.graph"):
        snap = await _ask(_fas(rows), "DSCR в 2026 и в 2027")
    text = snap.values["draft"]
    assert f"dscr: 2027 к 2026 — {delta} (процент не считаю: база не положительная)." in text
    assert "%" not in text
    assert snap.values["satisfactory"] is True
    assert f"compare metric={METRIC} base=2026 other=2027 delta=yes pct=no" in _infos(caplog)


async def test_a_failed_calculation_is_said_and_logged(
    caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        graph_module, "calculate", lambda *args, **kwargs: {"ok": False, "reason": "сбой"}
    )
    with caplog.at_level(logging.INFO, logger="finance_context_agent.graph"):
        snap = await _ask(_fas(), "DSCR в 2026 и в 2027")
    assert "Разницу посчитать не удалось: сбой." in snap.values["draft"]
    assert f"compare_failed:{METRIC}" in snap.values["gaps"]
    assert "compare calc failed reason=сбой" in _warnings(caplog)
    assert "| 2027 | 2.25 |" in snap.values["draft"]


async def test_the_compare_kind_with_a_taken_metric_goes_the_compare_way(
    caplog: pytest.LogCaptureFixture,
) -> None:
    ranker = _kind_compare(metric=METRIC)
    with caplog.at_level(logging.INFO, logger="finance_context_agent.graph"):
        snap = await _ask(_fas(), "Сравни DSCR 2026 и 2027", ranker)
    assert "dscr: 2027 к 2026 — +0.45 (+25.00%)." in snap.values["draft"]
    assert {"kind": "metric_chosen", "metric": METRIC} in snap.values["assumptions"]
    assert "router path=compare via=code" in _infos(caplog)
    assert snap.values["satisfactory"] is True


async def test_the_compare_kind_without_a_metric_goes_to_the_rules(
    caplog: pytest.LogCaptureFixture,
) -> None:
    fas = _fas2()
    model = ScriptedModel().push_text("перевод")
    with caplog.at_level(logging.INFO, logger="finance_context_agent.graph"):
        snap = await _ask(fas, "Сравни всё", _kind_compare(), model)
    assert snap.values["draft"].startswith("Не понял, какую строку")
    assert fas.ratio_calls == []
    assert "router path=metric reason=no_leader" in _infos(caplog)


async def test_two_books_in_the_question_go_the_books_way(
    caplog: pytest.LogCaptureFixture,
) -> None:
    fas = _fas()
    with caplog.at_level(logging.INFO, logger="finance_context_agent.graph"):
        snap = await _ask(
            fas, "Сравни DSCR в a.xlsx и b.xlsx", _kind_compare(metric=METRIC), lock_ttl_sec=1000
        )
    text = snap.values["draft"]
    # Значения открытой книги считает один ratios; других книг среди своих нет.
    assert len(fas.ratio_calls) == 1
    assert "Книги a.xlsx нет среди ваших." in text
    assert "Книги b.xlsx нет среди ваших." in text
    assert f"compare_sides:{METRIC}" in snap.values["gaps"]
    assert "compare skipped reason=two_books" not in _infos(caplog)


async def test_a_file_name_after_a_metric_goes_the_books_way(
    caplog: pytest.LogCaptureFixture,
) -> None:
    fas = _fas()
    with caplog.at_level(logging.INFO, logger="finance_context_agent.graph"):
        snap = await _ask(fas, "DSCR за 2026 и сравни с b.xlsx")
    text = snap.values["draft"]
    assert "| 2026 | 1.80 |" in text
    assert "Книги b.xlsx нет среди ваших." in text
    assert "Вторую часть вопроса" not in text
    assert "then_unanswered:compare" not in snap.values["gaps"]
    assert "compare skipped reason=two_books" not in _infos(caplog)
    assert not any(step.get("kind") == "compare" for step in snap.values["steps"])


async def test_a_fas_error_in_the_compare_kind_goes_to_the_rules(
    caplog: pytest.LogCaptureFixture,
) -> None:
    fas = _fas()

    async def broken(*args: Any, **kwargs: Any) -> dict[str, Any]:
        raise FasError(503, "dependency_unavailable", unavailable=True)

    fas.ratios = broken  # type: ignore[method-assign]
    model = ScriptedModel().push_text("перевод")
    with caplog.at_level(logging.INFO, logger="finance_context_agent.graph"):
        snap = await _ask(fas, "Сравни DSCR 2026 и 2027", _kind_compare(metric=METRIC), model)
    assert snap.values["draft"].startswith("Не понял, какую строку")
    assert (
        "router path=compare fallback=rules reason=fas_error status=503 "
        "code=dependency_unavailable"
    ) in _warnings(caplog)


async def test_the_compare_kind_with_a_second_part_says_it_is_not_answered(
    caplog: pytest.LogCaptureFixture,
) -> None:
    ranker = _kind_compare(metric=METRIC, then="why")
    with caplog.at_level(logging.INFO, logger="finance_context_agent.graph"):
        snap = await _ask(_fas(), "Сравни DSCR 2026 и 2027 и скажи почему", ranker)
    text = snap.values["draft"]
    assert "dscr: 2027 к 2026 — +0.45 (+25.00%)." in text
    assert "Вторую часть вопроса спросите отдельно." in text
    assert "then_unanswered:why" in snap.values["gaps"]
    assert "router then skipped then=why reason=compare_first" in _infos(caplog)


async def test_the_compare_log_has_no_labels_and_no_values(
    caplog: pytest.LogCaptureFixture,
) -> None:
    with caplog.at_level(logging.DEBUG):
        await _ask(_fas(), "DSCR в 2026 и в 2027")
    lines = [r.getMessage() for r in caplog.records if r.getMessage().startswith("compare ")]
    assert lines
    for line in lines:
        for secret in ("Вход 1", "1.8", "2.25", "0.45", "25.00", "Коэффициент"):
            assert secret not in line


# --- Схлопывание названий, варианты, отсутствующий период ------------------------------------


async def test_a_year_and_its_only_quarter_are_one_period(
    caplog: pytest.LogCaptureFixture,
) -> None:
    with caplog.at_level(logging.INFO, logger="finance_context_agent.graph"):
        snap = await _ask(_fas([_row("2027Q1", 2.0)]), "DSCR в 2027 и в 2027Q1")
    text = snap.values["draft"]
    assert "Оба названия указывают на один период (2027Q1): назовите два разных." in text
    assert " к 2027Q1 — " not in text
    assert f"compare_sides:{METRIC}" in snap.values["gaps"]
    assert snap.values["satisfactory"] is False
    assert "compare skipped reason=same_period" in _infos(caplog)


async def test_one_period_with_several_variants_is_not_compared(
    caplog: pytest.LogCaptureFixture,
) -> None:
    rows = [
        _row("2027", 2.0, variant="annual"),
        _row("2027", 2.5, variant="ltm"),
        _row("2026", 1.8),
    ]
    with caplog.at_level(logging.INFO, logger="finance_context_agent.graph"):
        snap = await _ask(_fas(rows), "DSCR в 2027 и в 2026")
    assert (
        "За 2027 dscr посчитан несколькими вариантами (annual, ltm): "
        "сравнение по одному варианту пока не поддерживается."
    ) in snap.values["draft"]
    assert f"compare_sides:{METRIC}" in snap.values["gaps"]
    assert "compare skipped reason=many_variants" in _infos(caplog)


async def test_an_absent_period_says_the_difference_is_not_counted() -> None:
    snap = await _ask(_fas(), "DSCR в 2027 и в 2030")
    assert "Разницу не считаю." in snap.values["draft"]
    assert "period_absent:2030" in snap.values["gaps"]


async def test_two_absent_periods_say_the_difference_is_not_counted() -> None:
    snap = await _ask(_fas(), "DSCR в 2030 и в 2031")
    assert "Разницу не считаю." in snap.values["draft"]


def test_a_row_without_a_value_is_a_failed_calculation_not_an_exception(
    caplog: pytest.LogCaptureFixture,
) -> None:
    rows = [_row("2026", 1.8), _row("2027", None)]  # type: ignore[arg-type]
    with caplog.at_level(logging.INFO, logger="finance_context_agent.graph"):
        done = graph_module._compare_section(
            METRIC,
            "DSCR в 2026 и в 2027",
            targets=[("2026", ["2026"]), ("2027", ["2027"])],
            computed=rows,
            shown=rows,
            absent=False,
            unconfirmed=[],
        )
    assert "Разницу посчитать не удалось: нет значения." in done["text"]
    assert done["gaps"] == [f"compare_failed:{METRIC}"]
    assert "compare calc failed reason=no_value" in _warnings(caplog)


# --- Режим хода доживает до продолжения после паузы ------------------------------------------


def _missing_analysis() -> dict[str, Any]:
    rows = [
        {"metric": METRIC, "axis_id": "Model!r1", "period_id": p, "status": "input_absent"}
        for p in VALUES
    ]
    return {
        "analysis_id": "a0",
        "result_data": {"ratios": rows},
        "citations": [],
        "needs_input": [{"kind": "concept", "reason": "concept_unknown", "subject": "cfads"}],
    }


def _paused_fas() -> FakeFas:
    fas = _fas()
    fas.after_decision[METRIC] = fas.analyses[METRIC]
    fas.analyses[METRIC] = _missing_analysis()
    fas.question_list = [
        {
            "question_id": "q1",
            "kind": "concept",
            "subject": "cfads",
            "reason": "ambiguous",
            "needed_by": [METRIC],
            "status": "open",
            "candidates": [
                {"binding_key": "bk1", "row_ref": "DCF|10|DCF!r3", "label": "CFADS итого"},
                {"binding_key": "bk2", "row_ref": "DCF|20|DCF!r4", "label": "Денежный поток"},
            ],
        }
    ]
    return fas


async def _reply(graph: Any, text: str) -> Any:
    await graph.ainvoke(Command(resume=text), run_config("t"), durability="sync")
    return await graph.aget_state(run_config("t"))


async def test_the_compare_mode_survives_a_concept_question(
    caplog: pytest.LogCaptureFixture,
) -> None:
    graph = _graph(_kind_compare(metric=METRIC), _paused_fas())
    await graph.ainvoke(
        new_turn_input("Сравни DSCR 2026 и 2027", JOB), run_config("t"), durability="sync"
    )
    paused = await graph.aget_state(run_config("t"))
    assert paused.next == ("ask_user",)
    assert paused.values["ask"]["mode"] == "compare"
    with caplog.at_level(logging.INFO, logger="finance_context_agent.graph"):
        snap = await _reply(graph, "1")
    assert "dscr: 2027 к 2026 — +0.45 (+25.00%)." in snap.values["draft"]
    assert snap.values["satisfactory"] is True
    assert "ask resumed mode=compare then=-" in _infos(caplog)


def _menu_graph():
    fas = _paused_fas()
    fas.analyses[METRIC] = fas.after_decision[METRIC]
    fas.add_metric("icr", "Коэффициент покрытия процентов")
    ranker = _then_compare(metric_probabilities={"dscr": 0.40, "icr": 0.30})
    return _graph(ranker, fas, ScriptedModel().push_text("перевод"))


async def test_the_compare_mode_survives_the_metric_menu(
    caplog: pytest.LogCaptureFixture,
) -> None:
    graph = _menu_graph()
    await graph.ainvoke(
        new_turn_input("DSCR в 2026 и в 2027", JOB), run_config("t"), durability="sync"
    )
    paused = await graph.aget_state(run_config("t"))
    assert paused.values["ask"]["kind"] == "metric_pick"
    assert paused.values["ask"]["mode"] == "compare"
    with caplog.at_level(logging.INFO, logger="finance_context_agent.graph"):
        snap = await _reply(graph, "1")
    assert "dscr: 2027 к 2026 — +0.45 (+25.00%)." in snap.values["draft"]
    assert "ask resumed mode=compare then=-" in _infos(caplog)


async def test_an_unknown_ask_mode_gives_values_and_a_note(
    caplog: pytest.LogCaptureFixture,
) -> None:
    graph = _menu_graph()
    config = run_config("t")
    await graph.ainvoke(new_turn_input("DSCR в 2026 и в 2027", JOB), config, durability="sync")
    paused = await graph.aget_state(config)
    await graph.aupdate_state(config, {"ask": {**paused.values["ask"], "mode": "weird"}})
    with caplog.at_level(logging.INFO, logger="finance_context_agent.graph"):
        snap = await _reply(graph, "1")
    assert "| 2027 | 2.25 |" in snap.values["draft"]
    assert "Вторую часть вопроса спросите отдельно." in snap.values["draft"]
    assert "then_unanswered:weird" in snap.values["gaps"]
    assert "ask mode unknown mode=weird" in _warnings(caplog)


# --- Режим хода, известный до уточнения показателя, доживает до ответа ----------------------


COMPARED = "dscr: 2027 к 2026 — +0.45 (+25.00%)."
NOT_COMPARED = "Сравнение не сделал: назовите показатель и два периода."
MENU = {"dscr": 0.40, "icr": 0.30}
UNSURE_KIND = {"compare": 0.40, "row": 0.35, "other": 0.05}


def _two_metrics() -> FakeFas:
    fas = _fas()
    fas.add_metric("icr", "Коэффициент покрытия процентов")
    return fas


async def _start(graph: Any, question: str) -> Any:
    await graph.ainvoke(new_turn_input(question, JOB), run_config("t"), durability="sync")
    return await graph.aget_state(run_config("t"))


async def test_the_compare_kind_with_a_metric_menu_keeps_the_mode(
    caplog: pytest.LogCaptureFixture,
) -> None:
    graph = _graph(_kind_compare(metric=METRIC, metric_probabilities=MENU), _two_metrics())
    with caplog.at_level(logging.INFO, logger="finance_context_agent.graph"):
        paused = await _start(graph, "Сравни DSCR 2026 и 2027")
        assert paused.next == ("ask_user",)
        assert paused.values["ask"]["kind"] == "metric_pick"
        assert paused.values["ask"]["mode"] == "compare"
        snap = await _reply(graph, "1")
    assert COMPARED in snap.values["draft"]
    assert snap.values["satisfactory"] is True
    assert "ask resumed mode=compare then=-" in _infos(caplog)
    # Меню решает один раз `_metric_path`, а не дубль проверки в `_follow`.
    assert "router path=compare metric=none reason=not_take" not in _infos(caplog)


async def test_the_second_part_of_a_compare_survives_the_metric_menu(
    caplog: pytest.LogCaptureFixture,
) -> None:
    ranker = _kind_compare(then="why", metric=METRIC, metric_probabilities=MENU)
    graph = _graph(ranker, _two_metrics())
    with caplog.at_level(logging.INFO, logger="finance_context_agent.graph"):
        paused = await _start(graph, "Сравни DSCR 2026 и 2027 и скажи почему")
        assert paused.values["ask"]["mode"] == "compare"
        assert paused.values["ask"]["then"] == "why"
        assert "Вторую часть вопроса" not in paused.values["user_question"]
        snap = await _reply(graph, "1")
    assert COMPARED in snap.values["draft"]
    assert "Вторую часть вопроса спросите отдельно." in snap.values["draft"]
    assert "then_unanswered:why" in snap.values["gaps"]
    assert "ask resumed mode=compare then=why" in _infos(caplog)


async def test_an_unknown_ask_then_gives_a_note(
    caplog: pytest.LogCaptureFixture,
) -> None:
    ranker = _kind_compare(then="why", metric=METRIC, metric_probabilities=MENU)
    graph = _graph(ranker, _two_metrics())
    config = run_config("t")
    paused = await _start(graph, "Сравни DSCR 2026 и 2027 и скажи почему")
    await graph.aupdate_state(config, {"ask": {**paused.values["ask"], "then": "weird"}})
    with caplog.at_level(logging.INFO, logger="finance_context_agent.graph"):
        snap = await _reply(graph, "1")
    assert COMPARED in snap.values["draft"]
    assert "then_unanswered:weird" in snap.values["gaps"]
    assert "ask then unknown" in _warnings(caplog)


async def test_the_path_menu_compare_with_a_sure_metric_gives_the_difference(
    caplog: pytest.LogCaptureFixture,
) -> None:
    ranker = (
        FakeRanker()
        .push("books", BOOKS)
        .push_route("compare", kind_probabilities=UNSURE_KIND)
        .push_metric(METRIC, {METRIC: 0.90})
    )
    graph = _graph(ranker, _fas())
    paused = await _start(graph, "Сравни DSCR 2026 и 2027")
    assert paused.values["ask"]["kind"] == "route_pick"
    with caplog.at_level(logging.INFO, logger="finance_context_agent.graph"):
        snap = await _reply(graph, "1")
    assert COMPARED in snap.values["draft"]
    assert "router path=compare via=metric_turn" in _infos(caplog)


async def test_the_path_menu_compare_with_an_unsure_metric_keeps_the_mode(
    caplog: pytest.LogCaptureFixture,
) -> None:
    ranker = (
        FakeRanker()
        .push("books", BOOKS)
        .push_route("compare", kind_probabilities=UNSURE_KIND)
        .push_metric(METRIC, MENU)
    )
    graph = _graph(ranker, _two_metrics())
    await _start(graph, "Сравни DSCR 2026 и 2027")
    with caplog.at_level(logging.INFO, logger="finance_context_agent.graph"):
        paused = await _reply(graph, "1")
        assert paused.values["ask"]["kind"] == "metric_pick"
        assert paused.values["ask"]["mode"] == "compare"
        snap = await _reply(graph, "1")
    assert COMPARED in snap.values["draft"]
    assert "ask resumed mode=compare then=-" in _infos(caplog)


async def test_a_compare_that_ends_in_the_rules_says_it_did_not_compare(
    caplog: pytest.LogCaptureFixture,
) -> None:
    model = ScriptedModel().push_text("перевод")
    with caplog.at_level(logging.INFO, logger="finance_context_agent.graph"):
        snap = await _ask(_fas2(), "Сравни всё", _kind_compare(), model)
    assert snap.values["draft"].startswith("Не понял, какую строку")
    assert NOT_COMPARED in snap.values["draft"]
    assert "then_unanswered:compare" in snap.values["gaps"]
    assert snap.values["satisfactory"] is False
    assert "router compare unanswered reason=no_leader" in _warnings(caplog)


async def test_a_fas_error_in_the_compare_kind_says_it_did_not_compare(
    caplog: pytest.LogCaptureFixture,
) -> None:
    fas = _fas()

    async def broken(*args: Any, **kwargs: Any) -> dict[str, Any]:
        raise FasError(503, "dependency_unavailable", unavailable=True)

    fas.ratios = broken  # type: ignore[method-assign]
    model = ScriptedModel().push_text("перевод")
    with caplog.at_level(logging.INFO, logger="finance_context_agent.graph"):
        snap = await _ask(fas, "Сравни DSCR 2026 и 2027", _kind_compare(metric=METRIC), model)
    assert "Сравнение не сделал: сервис анализа ответил ошибкой." in snap.values["draft"]
    assert "then_unanswered:compare" in snap.values["gaps"]
    assert "router compare unanswered reason=fas_error" in _warnings(caplog)


async def test_a_compare_without_an_open_book_goes_to_the_model_with_the_gap(
    caplog: pytest.LogCaptureFixture,
) -> None:
    graph = _graph(_kind_compare(), _fas(), ScriptedModel().push_text("Откройте книгу."))
    with caplog.at_level(logging.INFO, logger="finance_context_agent.graph"):
        await graph.ainvoke(new_turn_input("Сравни всё", ""), run_config("t"), durability="sync")
    snap = await graph.aget_state(run_config("t"))
    assert "Откройте книгу." in snap.values["draft"]
    assert "Сравнение не сделал: книга не открыта." in snap.values["draft"]
    assert "then_unanswered:compare" in snap.values["gaps"]
    assert snap.values["satisfactory"] is False
    assert "router compare unanswered reason=no_book via=llm" in _warnings(caplog)


async def test_the_note_survives_a_number_refusal_of_the_model_answer() -> None:
    # Модель называет число без доказательства: сверка отказывает, строка о сравнении остаётся.
    model = ScriptedModel().push_text("DSCR равен 2.25.").push_text("DSCR равен 2.25.")
    graph = _graph(_kind_compare(), _fas(), model)
    await graph.ainvoke(new_turn_input("Сравни всё", ""), run_config("t"), durability="sync")
    snap = await graph.aget_state(run_config("t"))
    assert any(str(gap).startswith("number:") for gap in snap.values["gaps"])
    assert "Сравнение не сделал: книга не открыта." in snap.values["draft"]
    assert "then_unanswered:compare" in snap.values["gaps"]
    assert snap.values["satisfactory"] is False


@pytest.mark.parametrize(
    ("reason", "text"),
    [
        ("no_payload", "назовите показатель и два периода."),
        ("no_leader", "назовите показатель и два периода."),
        ("unavailable", "сервис анализа недоступен."),
        ("clm_failed", "не удалось выбрать показатель."),
        ("declined", "вы не выбрали показатель."),
        ("fas_error", "сервис анализа ответил ошибкой."),
        ("no_book", "книга не открыта."),
    ],
)
def test_every_reason_has_its_own_compare_and_why_text(reason: str, text: str) -> None:
    assert graph_module._not_done_text("compare", reason) == f"Сравнение не сделал: {text}"
    why_text = text.replace(" и два периода", "")
    assert graph_module._not_done_text("why", reason) == f"Почему — не разобрал: {why_text}"


async def test_a_compare_without_the_analysis_service_says_it_is_unavailable() -> None:
    ranker = _kind_compare(metric=METRIC)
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
    await graph.ainvoke(
        new_turn_input("Сравни DSCR 2026 и 2027", JOB), run_config("t"), durability="sync"
    )
    snap = await graph.aget_state(run_config("t"))
    assert "Сравнение не сделал: сервис анализа недоступен." in snap.values["draft"]
    assert "then_unanswered:compare" in snap.values["gaps"]


async def test_a_compare_with_a_second_part_names_both_in_the_rules_answer() -> None:
    model = ScriptedModel().push_text("перевод")
    snap = await _ask(_fas2(), "Сравни всё и скажи почему", _kind_compare(then="why"), model)
    assert NOT_COMPARED in snap.values["draft"]
    assert "Вторую часть вопроса спросите отдельно." in snap.values["draft"]
    assert "then_unanswered:compare" in snap.values["gaps"]
    assert "then_unanswered:why" in snap.values["gaps"]


def test_a_paused_rules_answer_carries_the_mode_and_the_second_part() -> None:
    payload = {"draft": "", "ask": {"kind": "metric_pick", "options": []}}
    done = graph_module._unmet_answer(payload, [], [("compare", "no_payload", "why")])
    assert done["ask"]["mode"] == "compare"
    assert done["ask"]["then"] == "why"


def test_an_unknown_reason_says_the_default_text_and_a_warning(
    caplog: pytest.LogCaptureFixture,
) -> None:
    with caplog.at_level(logging.WARNING, logger="finance_context_agent.graph"):
        text = graph_module._not_done_text("compare", "weird")
    assert text == NOT_COMPARED
    assert "router unanswered reason unknown mode=compare reason=weird" in _warnings(caplog)


async def test_a_compare_answered_by_the_compare_way_has_no_note() -> None:
    snap = await _ask(_fas(), "Сравни DSCR 2026 и 2027", _kind_compare(metric=METRIC))
    assert NOT_COMPARED not in snap.values["draft"]
    assert "then_unanswered:compare" not in snap.values["gaps"]


# --- Равнозначные маршруты (фаза 6б, шаг 6) --------------------------------------------------


@pytest.mark.parametrize("question", ["Сравни DSCR 2026 и 2027", "DSCR в 2027 и как изменился"])
async def test_the_compare_kind_and_the_metric_with_then_compare_answer_the_same(
    question: str,
) -> None:
    """``kind=compare`` с показателем и ``kind=metric, then=compare`` идут в один ``_metric_path``.

    Оценка роутера (``scripts/router_eval.py``, ``equivalent_route``) засчитывает их друг за друга.
    """
    by_kind = _kind_compare(metric=METRIC)
    by_then = _then_compare()
    first = await _ask(_fas(), question, by_kind)
    second = await _ask(_fas(), question, by_then)
    assert first.values["draft"] == second.values["draft"]
    assert first.values["steps"] == second.values["steps"]
    assert first.values["gaps"] == second.values["gaps"]
    assert first.values["assumptions"] == second.values["assumptions"]
    assert first.values["satisfactory"] is second.values["satisfactory"]


@pytest.mark.parametrize(("question", "shown"), [
    ("Как изменился DSCR на 31.12.2027 к 31.12.2026?", "dscr: 2027 к 2026 — +0.45"),
    ("Как изменился DSCR на 31.12.2026 к 31.12.2027?", "dscr: 2026 к 2027 — -0.45"),
])
async def test_the_sides_named_by_a_date_are_found_by_its_year(question, shown) -> None:
    parser = FakeParser()
    parser.axes = [{"id": "Model!r1", "grain": "year",
                    "periods": [{"period_key": key} for key in VALUES]}]
    graph = _graph(_then_compare(), _fas(), parser=parser)
    await graph.ainvoke(new_turn_input(question, JOB), run_config("t"), durability="sync")
    snap = await graph.aget_state(run_config("t"))
    assert shown in snap.values["draft"], snap.values["draft"]
    assert snap.values["satisfactory"] is True
