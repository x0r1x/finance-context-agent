"""Сравнение показателя в открытой и названных книгах: свой ``ratios`` по каждой книге."""

from __future__ import annotations

import logging
from typing import Any

import pytest
from langgraph.checkpoint.memory import InMemorySaver

from finance_context_agent.clients.fas import FasError, FasOperationHeld, FasPending
from finance_context_agent.clients.parser import ParserError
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

A, B, C, D, E, F = "job-1", "job-2", "job-3", "job-4", "job-5", "job-6"
NAMES = {
    A: "base.xlsx",
    B: "old.xlsx",
    C: "alt.xlsx",
    D: "new.xlsx",
    E: "extra.xlsx",
    F: "last.xlsx",
}
METRIC = "dscr"
BOOKS = {"books": 0.95, "other": 0.01}
COLUMNS = {"2026": "C", "2027": "D", "2030": "G"}
OWNER = owner_key("local", "local")
HEADER = "| Период | base.xlsx | old.xlsx | old.xlsx − A | % old.xlsx |"


def _row(metric: str, period: str, value: float, **extra: Any) -> dict[str, Any]:
    column = COLUMNS[period]
    return {
        "metric": metric,
        "axis_id": "Model!r1",
        "period_id": period,
        "value_f": value,
        "status": "computed",
        "cell_ids": [f"Model!{column}1", f"Model!{column}2"],
        **extra,
    }


def _analysis(
    rows: list[dict[str, Any]], *, scale: Any = None, build: str = "bk-a", **extra: Any
) -> dict[str, Any]:
    citations = []
    for row in rows:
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
                    "scale_factor": scale,
                    "normalized_value": str(100 * number),
                    "binding_key": f"bk-{number}",
                }
            )
    return {
        "analysis_id": "a1",
        "build_key": build,
        "result_data": {"ratios": rows},
        "citations": citations,
        "needs_input": [],
        **extra,
    }


def _values(metric: str, values: dict[str, float], **extra: Any) -> list[dict[str, Any]]:
    return [_row(metric, period, value, **extra) for period, value in values.items()]


def _fas(
    *,
    metric: str = METRIC,
    unit: str | None = "ratio",
    base: dict[str, float] | None = None,
    other: dict[str, float] | None = None,
    base_extra: dict[str, Any] | None = None,
    other_extra: dict[str, Any] | None = None,
    base_scale: Any = None,
    other_scale: Any = None,
) -> FakeFas:
    """Открытая книга A и по умолчанию одинаковый ответ для всех остальных книг."""
    base = base or {"2026": 1.8, "2027": 2.25}
    other = other or {"2026": 2.1, "2027": 2.7}
    fas = FakeFas().add_metric(metric, "Коэффициент покрытия", unit=unit)
    fas.job_analyses[(A, metric)] = _analysis(
        _values(metric, base, **(base_extra or {})), scale=base_scale, build="bk-a"
    )
    fas.analyses[metric] = _analysis(
        _values(metric, other, **(other_extra or {})), scale=other_scale, build="bk-other"
    )
    return fas


def _graph(
    ranker: FakeRanker,
    fas: FakeFas,
    *,
    mine: tuple[str, ...] = (A, B, C, D, E, F),
    jobs: dict[str, str] | None = None,
    settings: Settings | None = None,
    status: dict[str, str] | None = None,
    list_error: ParserError | None = None,
    analyst: Any = None,
):
    parser = FakeParser()
    parser.rows[A] = [catalog_row("traffic", "Traffic Evolution")]
    if list_error is not None:

        async def broken(**kwargs: Any) -> list[dict[str, Any]]:
            raise list_error

        parser.list_jobs = broken  # type: ignore[method-assign]
    for job_id, name in (jobs or NAMES).items():
        parser.jobs.append(
            {
                "job_id": job_id,
                "source_filename": name,
                "status": (status or {}).get(job_id, "succeeded"),
            }
        )
    cells_from_citations(parser, fas, [*(jobs or NAMES)])
    registry = MemoryBookRegistry({OWNER: list(mine), "openwebui:u2": ["job-9"]})
    return build_graph(
        parser,
        ScriptedModel().push_text("перевод"),
        InMemorySaver(),
        settings or Settings(_env_file=None, router_enabled=True),
        registry=registry,
        ranker=ranker,
        fas=fas,
        analyst=analyst,
    )


def _kind_compare(**route: Any) -> FakeRanker:
    route.setdefault("metric", METRIC)
    return FakeRanker().push("books", BOOKS).push_route("compare", **route)


async def _ask(
    fas: FakeFas,
    question: str,
    *,
    ranker: FakeRanker | None = None,
    book_name: str = "base.xlsx",
    **graph_args: Any,
):
    graph = _graph(ranker or _kind_compare(), fas, **graph_args)
    turn = new_turn_input(question, A)
    if book_name:
        turn["book_name"] = book_name
    await graph.ainvoke(turn, run_config("t"), durability="sync")
    return await graph.aget_state(run_config("t"))


def _infos(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [r.getMessage() for r in caplog.records if r.levelno == logging.INFO]


def _warnings(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [r.getMessage() for r in caplog.records if r.levelno >= logging.WARNING]


def _step(snap: Any) -> dict[str, Any]:
    return next(step for step in snap.values["steps"] if step.get("kind") == "compare")


ASK = "Сравни DSCR с old.xlsx"
LOGGER = "finance_context_agent.graph"


# --- Две книги ------------------------------------------------------------------------------


async def test_two_books_give_a_table_with_differences(caplog: pytest.LogCaptureFixture) -> None:
    fas = _fas()
    with caplog.at_level(logging.INFO):
        snap = await _ask(fas, ASK)
    text = snap.values["draft"]
    assert HEADER in text
    assert "| 2026 | 1.80 | 2.10 | +0.30 | +16.67% |" in text
    assert "| 2027 | 2.25 | 2.70 | +0.45 | +20.00% |" in text
    assert snap.values["satisfactory"] is True
    assert not [gap for gap in snap.values["gaps"] if ":" in gap]
    assert _step(snap) == {
        "kind": "compare",
        "metric": METRIC,
        "base_job": A,
        "base_build": "bk-a",
        "others": [{"job_id": B, "build": "bk-other", "pairs": 2, "delta": 2, "blocked": None}],
    }
    assert [call["job_id"] for call in fas.ratio_calls] == [A, B]
    assert fas.ratio_calls[0]["key"] != fas.ratio_calls[1]["key"]
    assert snap.values["job_id"] == A
    infos = _infos(caplog)
    summary = f"compare books metric={METRIC} base_job={A} others=1 pairs=2 delta=2 unit=ratio"
    assert summary in infos
    assert f"compare other job_id={B} pairs=2 delta=2 blocked=-" in infos


@pytest.mark.parametrize("outcome", ["found", "empty", "failed"])
async def test_compare_reuses_the_router_ready_list_even_after_a_failure(
    monkeypatch: pytest.MonkeyPatch, outcome: str,
) -> None:
    original = FakeParser.list_jobs
    succeeded_reads = 0

    async def count(parser: FakeParser, *args: Any, **kwargs: Any) -> Any:
        nonlocal succeeded_reads
        if kwargs.get("status") == "succeeded":
            succeeded_reads += 1
            if outcome == "failed":
                raise ParserError(503, "parser_down")
            if outcome == "empty":
                return []
        return await original(parser, *args, **kwargs)

    monkeypatch.setattr(FakeParser, "list_jobs", count)
    fas = _fas()
    snap = await _ask(fas, ASK)
    assert succeeded_reads == 1
    assert [call["job_id"] for call in fas.ratio_calls] == ([A, B] if outcome == "found" else [A])
    if outcome == "failed":
        assert f"compare_failed:{METRIC}" in snap.values["gaps"]
    elif outcome == "empty":
        assert f"compare_sides:{METRIC}" in snap.values["gaps"]
    else:
        assert _step(snap)["others"][0]["job_id"] == B


async def test_the_open_book_does_not_change_and_cells_of_book_b_carry_their_job() -> None:
    snap = await _ask(_fas(), ASK)
    assert snap.values["job_id"] == A
    assert snap.values["book_name"] == "base.xlsx"
    evidence = snap.values["evidence"]
    mine = [item for item in evidence if item.get("cell") == "C1" and "job_id" not in item]
    theirs = [item for item in evidence if item.get("cell") == "C1" and item.get("job_id") == B]
    # Ячейка Model!C1 есть в обеих книгах: наблюдения различаются книгой, а не адресом.
    assert len(mine) == 1
    assert len(theirs) == 1


async def test_three_other_books_each_pass_the_checks_on_their_own(
    caplog: pytest.LogCaptureFixture,
) -> None:
    fas = _fas()
    # old.xlsx считается по-другому (variant), ghost.xlsx своей книгой не является.
    fas.job_analyses[(B, METRIC)] = _analysis(
        _values(METRIC, {"2026": 2.1, "2027": 2.7}, variant="ltm"), build="bk-b"
    )
    with caplog.at_level(logging.INFO):
        snap = await _ask(
            fas,
            "Сравни DSCR с ghost.xlsx, old.xlsx и new.xlsx",
            settings=Settings(_env_file=None, router_enabled=True, lock_ttl_sec=1200),
        )
    text = snap.values["draft"]
    assert "| Период | base.xlsx | ghost.xlsx | ghost.xlsx − A | % ghost.xlsx |" in text
    assert "old.xlsx − A" in text
    assert "new.xlsx − A" in text
    assert "Книги ghost.xlsx нет среди ваших." in text
    assert "считается по-разному: без варианта и ltm." in text
    # Разница есть только у new.xlsx.
    assert "+0.30" in text and "+0.45" in text
    assert text.count("+0.30") == 1
    assert f"compare_sides:{METRIC}" in snap.values["gaps"]
    assert f"compare_blocked:{METRIC}:variant" in snap.values["gaps"]
    assert [call["job_id"] for call in fas.ratio_calls] == [A, B, D]
    others = _step(snap)["others"]
    assert [item["job_id"] for item in others] == [B, D]
    assert others[0]["blocked"] == "variant"
    assert others[1]["delta"] == 2
    assert "compare skipped reason=book_not_found" in _infos(caplog)


async def test_more_books_than_the_limit_are_refused_without_calls(
    caplog: pytest.LogCaptureFixture,
) -> None:
    fas = _fas()
    question = "Сравни DSCR с old.xlsx alt.xlsx new.xlsx extra.xlsx last.xlsx"
    with caplog.at_level(logging.INFO):
        snap = await _ask(fas, question)
    assert "Сравниваю не больше 1 книг с открытой: назовите не больше 1." in snap.values["draft"]
    assert f"compare_sides:{METRIC}" in snap.values["gaps"]
    assert [call["job_id"] for call in fas.ratio_calls] == [A]
    assert "compare skipped reason=too_many_books count=5" in _infos(caplog)


async def test_a_warm_large_catalog_admits_two_other_books_but_a_cold_one_does_not(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    question = "Сравни DSCR с old.xlsx и alt.xlsx"
    fas = _fas()
    cold = await _ask(fas, question)
    assert "Сравниваю не больше 1" in cold.values["draft"]
    assert [call["job_id"] for call in fas.ratio_calls] == [A]

    fas = _fas()
    # Реальный клиент экспонирует размер только если каталог был прогрет до начала хода.
    monkeypatch.setattr(fas, "cached_metric_count", 36, raising=False)
    warm = await _ask(fas, question)
    assert "Сравниваю не больше" not in warm.values["draft"]
    assert [call["job_id"] for call in fas.ratio_calls] == [A, B, C]


async def test_the_limit_is_a_setting(caplog: pytest.LogCaptureFixture) -> None:
    fas = _fas()
    with caplog.at_level(logging.INFO):
        snap = await _ask(
            fas,
            "Сравни DSCR с old.xlsx и alt.xlsx",
            settings=Settings(_env_file=None, router_enabled=True, compare_books_max=1),
        )
    assert "Сравниваю не больше 1 книг с открытой: назовите не больше 1." in snap.values["draft"]
    assert "compare skipped reason=too_many_books count=2" in _infos(caplog)


async def test_the_effective_limit_follows_the_timeouts() -> None:
    fas = _fas()
    snap = await _ask(
        fas,
        "Сравни DSCR с old.xlsx alt.xlsx new.xlsx",
        settings=Settings(_env_file=None, router_enabled=True, ranker_timeout_sec=150),
    )
    assert "Сравнение с другими книгами выключено" in snap.values["draft"]
    assert [call["job_id"] for call in fas.ratio_calls] == [A]


async def test_comparing_books_is_off_when_it_does_not_fit_the_lock(
    caplog: pytest.LogCaptureFixture,
) -> None:
    fas = _fas()
    with caplog.at_level(logging.INFO):
        snap = await _ask(
            fas,
            ASK,
            settings=Settings(_env_file=None, router_enabled=True, lock_ttl_sec=100),
        )
    assert (
        "Сравнение с другими книгами выключено: при текущих таймаутах оно не укладывается "
        "в блокировку чата." in snap.values["draft"]
    )
    assert f"compare_sides:{METRIC}" in snap.values["gaps"]
    assert [call["job_id"] for call in fas.ratio_calls] == [A]
    assert "compare skipped reason=books_off" in _infos(caplog)


async def test_the_name_of_the_open_book_is_not_another_book(
    caplog: pytest.LogCaptureFixture,
) -> None:
    fas = _fas()
    question = "Сравни DSCR base.xlsx с old.xlsx"
    with caplog.at_level(logging.INFO):
        snap = await _ask(fas, question)
    # Одна другая книга при лимите 1: base.xlsx в счёт не идёт.
    assert not [line for line in _infos(caplog) if "too_many_books" in line]
    assert [call["job_id"] for call in fas.ratio_calls] == [A, B]
    assert len(_step(snap)["others"]) == 1


# --- Поиск книги B --------------------------------------------------------------------------


async def test_a_book_of_another_user_is_not_found(caplog: pytest.LogCaptureFixture) -> None:
    fas = _fas()
    jobs = {**NAMES, "job-9": "theirs.xlsx"}
    with caplog.at_level(logging.INFO):
        snap = await _ask(fas, "Сравни DSCR с theirs.xlsx", jobs=jobs)
    assert "Книги theirs.xlsx нет среди ваших." in snap.values["draft"]
    assert f"compare_sides:{METRIC}" in snap.values["gaps"]
    assert [call["job_id"] for call in fas.ratio_calls] == [A]
    assert "compare skipped reason=book_not_found" in _infos(caplog)
    assert "| 2026 | 1.80 |" in snap.values["draft"]


async def test_a_book_still_building_is_said(caplog: pytest.LogCaptureFixture) -> None:
    fas = _fas()
    with caplog.at_level(logging.INFO):
        snap = await _ask(fas, ASK, status={B: "running"})
    assert "Книга old.xlsx ещё собирается." in snap.values["draft"]
    assert f"compare_sides:{METRIC}" in snap.values["gaps"]
    assert [call["job_id"] for call in fas.ratio_calls] == [A]
    assert "compare skipped reason=book_building" in _infos(caplog)


def _several() -> dict[str, str]:
    return {A: "base.xlsx", B: "q1-old.xlsx", C: "q2-old.xlsx"}


async def test_several_books_with_the_name_and_the_ranker_picks_one(
    caplog: pytest.LogCaptureFixture,
) -> None:
    fas = _fas()
    ranker = _kind_compare().push("q2-old.xlsx", {"q1-old.xlsx": 0.05, "q2-old.xlsx": 0.93})
    with caplog.at_level(logging.INFO):
        snap = await _ask(fas, ASK, ranker=ranker, jobs=_several())
    assert [call["job_id"] for call in fas.ratio_calls] == [A, C]
    assert _step(snap)["others"][0]["job_id"] == C
    assert "+0.30" in snap.values["draft"]


async def test_several_books_with_the_name_and_no_pick_lists_them(
    caplog: pytest.LogCaptureFixture,
) -> None:
    fas = _fas()
    with caplog.at_level(logging.INFO):
        snap = await _ask(fas, ASK, jobs=_several())
    assert (
        "Под это имя подходят несколько книг: q1-old.xlsx, q2-old.xlsx. Назовите одну."
        in snap.values["draft"]
    )
    assert f"compare_sides:{METRIC}" in snap.values["gaps"]
    assert [call["job_id"] for call in fas.ratio_calls] == [A]
    assert "compare skipped reason=several_books" in _infos(caplog)
    assert not snap.values.get("ask")


async def test_the_same_book_is_not_compared_with_itself(
    caplog: pytest.LogCaptureFixture,
) -> None:
    fas = _fas()
    with caplog.at_level(logging.INFO):
        snap = await _ask(fas, "Сравни DSCR с base.xlsx", book_name="")
    assert "Это та же книга." in snap.values["draft"]
    assert f"compare_sides:{METRIC}" in snap.values["gaps"]
    assert [call["job_id"] for call in fas.ratio_calls] == [A]
    assert "compare skipped reason=same_book" in _infos(caplog)


# --- Расчёт по B ----------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("error", "said"),
    [
        (
            FasError(503, "dependency_unavailable", unavailable=True),
            f"Посчитать {METRIC} по книге old.xlsx не удалось: сервис ответил ошибкой.",
        ),
        (
            FasPending(504, "deadline_exceeded"),
            f"Сервис анализа пока не вернул {METRIC} по книге old.xlsx. Повторите запрос позже.",
        ),
        (
            FasPending(504, "timeout"),
            f"Сервис анализа пока не вернул {METRIC} по книге old.xlsx. Повторите запрос позже.",
        ),
        (
            FasError(409, "unsupported_builder_shape"),
            "Метрики книги old.xlsx недоступны: сервис анализа не принял её форму.",
        ),
    ],
)
async def test_a_failed_ratios_of_book_b_keeps_the_values_of_a(
    error: FasError, said: str, caplog: pytest.LogCaptureFixture
) -> None:
    fas = _fas()
    fas.job_errors[B] = error
    with caplog.at_level(logging.INFO):
        snap = await _ask(fas, ASK)
    text = snap.values["draft"]
    assert "| 2026 | 1.80 |" in text
    assert said in text
    gap = "fas_pending" if isinstance(error, FasPending) else "compare_failed"
    assert f"{gap}:{METRIC}" in snap.values["gaps"]
    assert snap.values["satisfactory"] is False
    assert (
        f"compare other failed status={error.status} code={error.code}" in _warnings(caplog)
    )
    assert "+0.30" not in text


async def test_book_b_without_computed_rows_names_the_missing_concept() -> None:
    fas = _fas()
    rows = [
        {"metric": METRIC, "axis_id": "Model!r1", "period_id": p, "status": "input_absent"}
        for p in ("2026", "2027")
    ]
    fas.job_analyses[(B, METRIC)] = {
        "analysis_id": "a0",
        "result_data": {"ratios": rows},
        "citations": [],
        "needs_input": [{"kind": "concept", "reason": "concept_unknown", "subject": "cfads"}],
    }
    snap = await _ask(fas, ASK)
    assert "Для книги old.xlsx сервису не хватает cfads." in snap.values["draft"]
    assert f"compare_blocked:{METRIC}:other_not_computed" in snap.values["gaps"]
    assert not snap.values.get("ask")


# --- Периоды и проверки пары -----------------------------------------------------------------


async def test_books_without_common_periods_are_not_compared() -> None:
    fas = _fas(other={"2030": 3.0})
    snap = await _ask(fas, ASK)
    assert "Периоды книг не совпадают:" in snap.values["draft"]
    assert f"compare_blocked:{METRIC}:periods" in snap.values["gaps"]
    assert "+" not in snap.values["draft"].split("Периоды книг не совпадают")[0].split("\n\n")[-1]


async def test_a_named_period_limits_the_pairs() -> None:
    snap = await _ask(_fas(), "Сравни DSCR за 2027 с old.xlsx")
    text = snap.values["draft"]
    assert "| 2027 | 2.25 | 2.70 | +0.45 | +20.00% |" in text
    assert "| 2026 | 1.80 | 2.10 |" not in text
    assert _step(snap)["others"][0]["pairs"] == 1


async def test_a_different_marker_blocks_the_difference() -> None:
    fas = _fas(base_extra={"period_marker": "fact"}, other_extra={"period_marker": "forecast"})
    snap = await _ask(fas, ASK)
    text = snap.values["draft"]
    assert "Сравнивается fact с forecast, разницу не считаю." in text
    assert f"compare_blocked:{METRIC}:marker" in snap.values["gaps"]
    assert "| 2026 | 1.80 | 2.10 | — | — |" in text
    assert f"units_unchecked:{METRIC}" not in snap.values["gaps"]


async def test_repeated_values_in_the_second_book_are_checked_before_comparison() -> None:
    fas = _fas()
    rows = fas.analyses[METRIC]["result_data"]["ratios"]
    rows.extend([{**rows[0], "value_f": 9.5}, dict(rows[1])])
    snap = await _ask(fas, ASK)
    assert "period_conflict:dscr:2026" in snap.values["gaps"]
    assert "| 2026 | 1.80 | — | — | — |" in snap.values["draft"]
    assert "| 2027 | 2.25 | 2.70 | +0.45 | +20.00% |" in snap.values["draft"]


async def test_an_unconfirmed_row_of_book_b_blocks_the_difference() -> None:
    fas = _fas()
    analysis = _analysis(_values(METRIC, {"2026": 2.1, "2027": 2.7}), build="bk-other")
    analysis["citations"] = [c for c in analysis["citations"] if c["period_id"] != "2026"]
    fas.analyses[METRIC] = analysis
    snap = await _ask(fas, ASK)
    text = snap.values["draft"]
    assert "не подтверждено цитатами, разницу не считаю." in text
    assert f"compare_blocked:{METRIC}:unconfirmed" in snap.values["gaps"]
    assert "| 2027 | 2.25 | 2.70 | +0.45 | +20.00% |" in text


# --- Единицы ----------------------------------------------------------------------


UNITS_LINE = (
    "Валюту книг сервис анализа не отдаёт: сопоставимость сумм по валюте не проверена."
)


def _money(**args: Any) -> FakeFas:
    return _fas(
        metric="npv",
        unit="money",
        base={"2026": 1000.5, "2027": 1500.5},
        other={"2026": 1200.5, "2027": 1700.5},
        **args,
    )


async def test_money_is_compared_with_the_units_warning() -> None:
    snap = await _ask(_money(base_scale=1000, other_scale=1000), "Сравни NPV с old.xlsx",
                      ranker=_kind_compare(metric="npv"))
    text = snap.values["draft"]
    assert "+200.00" in text
    assert UNITS_LINE in text
    assert "units_unchecked:npv" in snap.values["gaps"]
    assert {
        "source": "agent",
        "metric": "npv",
        "code": "units_unchecked",
        "message": None,
    } in snap.values["warnings"]


async def test_shown_money_pair_warns_even_when_fact_forecast_blocks_delta() -> None:
    fas = _money(
        base_extra={"period_marker": "fact"}, other_extra={"period_marker": "forecast"}
    )
    snap = await _ask(fas, "Сравни NPV с old.xlsx", ranker=_kind_compare(metric="npv"))
    assert "| 2026 | 1000.50 | 1200.50 | — | — |" in snap.values["draft"]
    assert UNITS_LINE in snap.values["draft"]
    assert "compare_blocked:npv:marker" in snap.values["gaps"]
    assert "units_unchecked:npv" in snap.values["gaps"]
    assert any(w["code"] == "units_unchecked" for w in snap.values["warnings"])


async def test_money_without_a_shown_pair_does_not_warn_about_currency() -> None:
    fas = _money()
    fas.analyses["npv"] = _analysis(_values("npv", {"2030": 1200.5}))
    snap = await _ask(fas, "Сравни NPV с old.xlsx", ranker=_kind_compare(metric="npv"))
    assert "compare_blocked:npv:periods" in snap.values["gaps"]
    assert UNITS_LINE not in snap.values["draft"]
    assert "units_unchecked:npv" not in snap.values["gaps"]


async def test_a_different_scale_of_the_inputs_does_not_block_the_difference() -> None:
    # Сервис приводит суммы к базовым единицам до расчёта: масштаб входов не причина блока.
    snap = await _ask(_money(base_scale=1, other_scale=1000), "Сравни NPV с old.xlsx",
                      ranker=_kind_compare(metric="npv"))
    text = snap.values["draft"]
    assert "+200.00" in text
    assert "Масштаб" not in text
    assert not [gap for gap in snap.values["gaps"] if "scale" in gap]


async def test_a_failed_metric_card_means_units_are_not_checked(
    caplog: pytest.LogCaptureFixture,
) -> None:
    fas = _fas()

    async def broken(*args: Any, **kwargs: Any) -> dict[str, Any]:
        raise FasError(503, "dependency_unavailable", unavailable=True)

    fas.metric = broken  # type: ignore[method-assign]
    with caplog.at_level(logging.INFO):
        snap = await _ask(fas, ASK)
    assert UNITS_LINE in snap.values["draft"]
    assert f"units_unchecked:{METRIC}" in snap.values["gaps"]
    assert "compare unit unknown status=503 code=dependency_unavailable" in _warnings(caplog)


async def test_a_malformed_unit_means_units_are_not_checked(
    caplog: pytest.LogCaptureFixture,
) -> None:
    with caplog.at_level(logging.INFO):
        snap = await _ask(_fas(unit=None), ASK)
    assert UNITS_LINE in snap.values["draft"]
    assert "compare unit malformed" in _warnings(caplog)


# --- Журнал ---------------------------------------------------------------------------------


async def test_the_compare_log_has_no_names_labels_and_values(
    caplog: pytest.LogCaptureFixture,
) -> None:
    with caplog.at_level(logging.DEBUG):
        await _ask(_fas(), "Сравни DSCR с old.xlsx и ghost.xlsx")
    lines = [r.getMessage() for r in caplog.records if r.getMessage().startswith("compare ")]
    assert lines
    for line in lines:
        for secret in ("old.xlsx", "ghost.xlsx", "base.xlsx", "Вход 1", "1.8", "2.25", "2.7"):
            assert secret not in line


# --- Исправления по проверке шага 5 ----------------------------------------------------------


@pytest.mark.parametrize("name", ["plan-2026.xlsx", "Q1-2026.xlsx", "2026-v2.xlsx", "(2026).xlsx"])
async def test_a_year_in_a_book_name_is_not_a_period_of_the_comparison(name: str) -> None:
    snap = await _ask(_fas(), f"Сравни DSCR с {name}", jobs={**NAMES, B: name})
    text = snap.values["draft"]
    assert "| 2026 | 1.80 |" in text and "| 2027 | 2.25 |" in text
    assert _step(snap)["others"][0]["pairs"] == 2
    assert not [gap for gap in snap.values["gaps"] if gap.startswith("period_absent")]


@pytest.mark.parametrize("name", ["plan-2026.xlsx", "Q1-2026.xlsx"])
async def test_a_year_in_a_book_name_is_not_a_period_of_the_metric(name: str) -> None:
    ranker = FakeRanker().push("books", BOOKS).push_route("metric", metric=METRIC)
    snap = await _ask(_fas(), f"Покажи DSCR из {name}", ranker=ranker, jobs={**NAMES, B: name})
    text = snap.values["draft"]
    # Год в имени книги не период: отфильтрованной по 2026 таблицы нет, и книга названа целиком.
    assert "period_absent:2026" not in snap.values["gaps"]
    assert f"Книги {name} нет среди ваших" not in text


async def test_the_period_is_named_in_the_question_not_in_the_book_name() -> None:
    snap = await _ask(
        _fas(), "Сравни DSCR за 2026 с plan-2027.xlsx", jobs={**NAMES, B: "plan-2027.xlsx"}
    )
    text = snap.values["draft"]
    assert "| 2026 | 1.80 | 2.10 | +0.30 | +16.67% |" in text
    assert "| 2027 |" not in text
    assert _step(snap)["others"][0]["pairs"] == 1


async def test_the_open_book_is_not_a_match_for_the_name_of_another_one() -> None:
    # plan.xlsx — подстрока old_plan.xlsx: открытая книга не должна встать в список совпадений.
    jobs = {A: "plan.xlsx", B: "old_plan.xlsx"}
    fas = _fas()
    snap = await _ask(fas, "Сравни DSCR с old_plan.xlsx", jobs=jobs, book_name="plan.xlsx")
    assert [call["job_id"] for call in fas.ratio_calls] == [A, B]
    assert "Это та же книга." not in snap.values["draft"]
    assert "Назовите одну" not in snap.values["draft"]
    assert _step(snap)["others"][0]["job_id"] == B


async def test_an_exact_name_wins_over_substring_matches_without_the_ranker() -> None:
    fas = _fas()
    jobs = {A: "base.xlsx", B: "plan.xlsx", C: "old_plan.xlsx"}
    ranker = _kind_compare()
    snap = await _ask(fas, "Сравни DSCR с plan.xlsx", ranker=ranker, jobs=jobs)
    assert [call["job_id"] for call in fas.ratio_calls] == [A, B]
    assert "Назовите одну" not in snap.values["draft"]
    assert not [call for call in ranker.calls if "old_plan.xlsx" in str(call)]


async def test_warnings_of_book_b_are_kept_and_marked_with_its_job() -> None:
    fas = _fas()
    warning = {"code": "findings_stale", "params": {"message": "устарело"}}
    fas.job_analyses[(A, METRIC)]["warnings"] = [warning]
    fas.analyses[METRIC]["warnings"] = [warning]
    snap = await _ask(fas, ASK)
    warnings = snap.values["warnings"]
    own = {"source": "fas", "metric": METRIC, "code": "findings_stale", "message": "устарело"}
    assert own in warnings
    assert {**own, "job_id": B} in warnings


async def test_a_second_name_of_the_same_book_is_said() -> None:
    fas = _fas()
    snap = await _ask(
        fas,
        "Сравни DSCR с old.xlsx и q1-old.xlsx",
        jobs={**NAMES, B: "q1-old.xlsx"},
        settings=Settings(_env_file=None, router_enabled=True, lock_ttl_sec=1000),
    )
    assert "q1-old.xlsx — та же книга, что old.xlsx." in snap.values["draft"]
    assert f"compare_sides:{METRIC}" in snap.values["gaps"]
    assert [call["job_id"] for call in fas.ratio_calls] == [A, B]


async def test_periods_only_in_book_b_are_named_without_a_gap() -> None:
    fas = _fas(other={"2026": 2.1, "2027": 2.7, "2030": 3.0})
    snap = await _ask(fas, ASK)
    assert "В old.xlsx есть ещё периоды: 2030." in snap.values["draft"]
    assert not [gap for gap in snap.values["gaps"] if ":" in gap]


async def test_a_pipe_in_a_book_name_is_escaped_in_the_header() -> None:
    snap = await _ask(_fas(), "Сравни DSCR с a|b.xlsx", jobs={**NAMES, B: "a|b.xlsx"})
    assert r"a\|b.xlsx" in snap.values["draft"]


async def test_a_parser_failure_while_looking_for_book_b_is_said(
    caplog: pytest.LogCaptureFixture,
) -> None:
    fas = _fas()
    with caplog.at_level(logging.INFO):
        snap = await _ask(fas, ASK, list_error=ParserError(503, "unavailable"))
    assert "Книгу old.xlsx проверить не удалось: парсер ответил ошибкой." in snap.values["draft"]
    assert f"compare_failed:{METRIC}" in snap.values["gaps"]
    assert [call["job_id"] for call in fas.ratio_calls] == [A]
    assert "router part books failed status=503 code=unavailable" in _warnings(caplog)
    assert "compare reuses ready-book lookup failure reason=error" in _infos(caplog)


async def test_a_failed_choice_among_several_books_is_logged(
    caplog: pytest.LogCaptureFixture,
) -> None:
    ranker = _kind_compare().fail()
    with caplog.at_level(logging.INFO):
        snap = await _ask(_fas(), ASK, ranker=ranker, jobs=_several())
    assert "Назовите одну." in snap.values["draft"]
    assert "pick filename failed reason=ModelError" in _warnings(caplog)


async def test_a_book_named_without_xlsx_is_the_other_side_of_the_comparison() -> None:
    snap = await _ask(_fas(), "Сравни DSCR с Solar", jobs={**NAMES, B: "Solar Plan.xlsx"})
    others = _step(snap)["others"]
    assert len(others) == 1 and others[0]["pairs"] == 2


@pytest.mark.parametrize(("error", "said", "gap"), [
    (FasPending(429, "rate_limited"), "сервис анализа занят", f"fas_rate_limited:{METRIC}"),
    (FasPending(429, "book_busy"), "сервис анализа занят", f"fas_book_busy:{METRIC}"),
    (FasOperationHeld("b", 0, "succeeded"), "результат пока недоступен",
     "pending_result_unavailable"),
    (FasOperationHeld("b", 0), "расчёт ещё выполняется", f"fas_pending:{METRIC}"),
    (FasOperationHeld("b", 0, book_load=True), "ещё загружает книгу", f"fas_pending:{METRIC}"),
])
async def test_other_book_describes_the_actual_fas_status(error, said, gap):
    fas = _fas()
    fas.job_errors[B] = error
    snap = await _ask(fas, ASK)
    assert gap in snap.values["gaps"] and not snap.values["satisfactory"]
    assert said in snap.values["draft"].casefold()
    assert "| 2026 | 1.80 |" in snap.values["draft"]
    assert "+0.30" not in snap.values["draft"]
