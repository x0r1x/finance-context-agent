"""Проверки скрипта оценки роутера без сети."""

from __future__ import annotations

import importlib.util
import json
import logging
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest

from finance_context_agent.clients.fas import FasError
from finance_context_agent.clients.ranker import Margins
from finance_context_agent.graph import load_metrics, metrics_limit, route_question
from finance_context_agent.routing import KIND_CRITERIA, THEN_CRITERIA, MetricRest, RouteChoice
from finance_context_agent.settings import Settings
from tests.fakes import FakeFas, FakeRanker
from tests.test_router import _ask, _fas, _graph, _lines, _ranker

ROOT = Path(__file__).resolve().parents[1]
_SPEC = importlib.util.spec_from_file_location("router_eval", ROOT / "scripts" / "router_eval.py")
assert _SPEC is not None and _SPEC.loader is not None
router_eval = importlib.util.module_from_spec(_SPEC)
# Нужно dataclass из скрипта: он ищет свой модуль в sys.modules.
sys.modules["router_eval"] = router_eval
_SPEC.loader.exec_module(router_eval)

SAMPLE = ROOT / "tests" / "fixtures" / "router_eval_sample.jsonl"
_MARGINS = Margins.from_settings(Settings(_env_file=None))
# Ответ CLM «показатель назван» для вопросов, которые его не называют дословно.
_YES = {"named": ("yes", {"yes": 0.9, "no": 0.1})}
_FLOORS = {
    "named_floor": Settings(_env_file=None).metric_named_floor,
    "ask_floor": Settings(_env_file=None).metric_ask_floor,
    "metrics_limit": metrics_limit(Settings(_env_file=None), 36),
}


def _write(tmp_path: Path, *rows: dict[str, Any]) -> Path:
    path = tmp_path / "questions.jsonl"
    path.write_text("\n".join(json.dumps(row, ensure_ascii=False) for row in rows) + "\n", "utf-8")
    return path


def _row(**extra: Any) -> dict[str, Any]:
    base = {"id": "q1", "part": "tune", "question": "Вопрос?", "kind": "other", "group": "kind"}
    return {**base, **extra}


def _route(
    kind: str,
    *,
    act: str = "take",
    metric: str = "",
    metric_act: str = "take",
    then: str = "none",
    metric2: str = "",
) -> RouteChoice:
    decision: dict[str, Any] = {"act": act}
    if act == "take":
        decision["key"] = kind
    return RouteChoice(
        kind=kind,
        kind_decision=decision,
        kind_top=0.9,
        kind_second=0.05,
        then=then,
        metric=metric,
        metric_decision={"act": metric_act, "key": metric},
        metric_top=0.8,
        rest=MetricRest(more=[metric2] if metric2 else []),
    )


def _record(rid: str, kind: str, **extra: Any) -> dict[str, Any]:
    return {
        "id": rid,
        "part": "tune",
        "question": "?",
        "book": "b",
        "kind": kind,
        "then": "none",
        "metric": "",
        "metric2": "",
        "clarify": False,
        "paraphrase_of": "",
        "period": "",
        "prior": "",
        "needs_prior": False,
        "group": "kind",
        **extra,
    }


def test_the_sample_loads() -> None:
    records = router_eval.load_questions(SAMPLE)
    assert len(records) == 10
    assert {item["part"] for item in records} == {"tune", "control"}
    assert {item["kind"] for item in records} <= set(KIND_CRITERIA)
    assert {item["then"] for item in records} <= set(THEN_CRITERIA)
    first = records[0]
    assert first["then"] == "none" and first["clarify"] is False and first["metric2"] == ""


def test_a_row_question_with_its_expected_row_and_prior_turn_loads(tmp_path: Path) -> None:
    # Фаза 6б: ожидаемая строка, «строки нет» и разметка прошлого хода — поля набора.
    path = _write(
        tmp_path,
        _row(id="a", kind="row", group="row_meaning", row="Drawn rate"),
        _row(id="b", kind="row", group="row_absent", absent=True),
        _row(
            id="c",
            kind="why",
            group="followup",
            prior="Какой DSCR?",
            needs_prior=True,
            prior_kind="metric",
            prior_metric="dscr",
            prior_row="",
        ),
        _row(id="d", kind="row", group="metric_vs_row", row="DSCR capacity"),
    )
    first, absent, followup, mixed = router_eval.load_questions(path)
    assert first["row"] == "Drawn rate" and first["absent"] is False
    assert absent["absent"] is True and absent["row"] == ""
    assert followup["prior_kind"] == "metric" and followup["prior_metric"] == "dscr"
    assert mixed["group"] == "metric_vs_row"


@pytest.mark.parametrize("group", ["unrelated_prior", "row_near_miss"])
def test_the_groups_of_the_trap_set_load(tmp_path: Path, group: str) -> None:
    # Набор-ловушка tune4: его группы не должны быть «неизвестным значением» набора.
    records = router_eval.load_questions(_write(tmp_path, _row(id="a", kind="row", group=group)))
    assert records[0]["group"] == group


def test_absent_must_be_true_or_false(tmp_path: Path) -> None:
    path = _write(tmp_path, _row(id="a", absent="yes"))
    with pytest.raises(router_eval.EvalInputError, match="line 1: absent must be true or false"):
        router_eval.load_questions(path)


def test_an_unknown_kind_names_the_line_and_hides_the_question(tmp_path: Path) -> None:
    path = _write(tmp_path, _row(id="a"), _row(id="b", kind="weather", question="СЕКРЕТ"))
    with pytest.raises(router_eval.EvalInputError) as caught:
        router_eval.load_questions(path)
    assert "line 2" in str(caught.value)
    assert "СЕКРЕТ" not in str(caught.value)


def test_a_duplicate_id_names_the_line(tmp_path: Path) -> None:
    path = _write(tmp_path, _row(id="a"), _row(id="a"))
    with pytest.raises(router_eval.EvalInputError, match="line 2"):
        router_eval.load_questions(path)


@pytest.mark.parametrize(
    "bad",
    [
        {"part": "dev"},
        {"then": "later"},
        {"group": "weather"},
        {"surprise": 1},
        {"clarify": "yes"},
    ],
)
def test_other_bad_fields_are_errors_with_the_line(tmp_path: Path, bad: dict[str, Any]) -> None:
    path = _write(tmp_path, _row(**bad))
    with pytest.raises(router_eval.EvalInputError, match="line 1"):
        router_eval.load_questions(path)


def test_broken_json_is_an_error_with_the_line(tmp_path: Path) -> None:
    path = tmp_path / "q.jsonl"
    path.write_text("{oops\n", encoding="utf-8")
    with pytest.raises(router_eval.EvalInputError, match="line 1"):
        router_eval.load_questions(path)


def test_the_exit_code_of_a_bad_file_is_two(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    path = _write(tmp_path, _row(kind="weather", question="СЕКРЕТ"))
    assert router_eval.main([str(path)]) == 2
    assert "СЕКРЕТ" not in capsys.readouterr().err


def test_control_is_never_chosen_without_the_flag() -> None:
    assert router_eval.parse_args([str(SAMPLE)]).part == "tune"
    assert router_eval.parse_args([str(SAMPLE), "--part", "control"]).part == "control"
    records = router_eval.load_questions(SAMPLE)
    chosen = router_eval.select_part(records, router_eval.parse_args([str(SAMPLE)]).part)
    assert chosen and {item["part"] for item in chosen} == {"tune"}


def test_the_control_warning_is_printed_only_for_control(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture, tmp_path: Path
) -> None:
    async def fake_run(records, **_kwargs):
        answers = {item["id"]: router_eval.Answer(_route(item["kind"])) for item in records}
        return router_eval.Run(answers)

    monkeypatch.setattr(router_eval, "run_routes", fake_run)
    monkeypatch.setenv("OUT_DIR", str(tmp_path))
    router_eval.main([str(SAMPLE)])
    assert "контроль" not in capsys.readouterr().err
    router_eval.main([str(SAMPLE), "--part", "control"])
    assert "один раз перед мержем" in capsys.readouterr().err


def test_score_counts_match_the_hand_count() -> None:
    records = [
        _record("r1", "metric", metric="dscr"),
        _record("r2", "row"),
        _record("r3", "metric", metric="icr", clarify=True),
        _record("r4", "other"),
        _record("r5", "other"),
    ]
    routes = {
        "r1": _route("metric", metric="dscr"),
        "r2": _route("metric", metric="dscr"),
        "r3": _route("metric", act="menu", metric="icr", metric_act="menu"),
        "r4": _route("other", act="menu"),
        "r5": None,
    }
    total = router_eval.score(records, routes)["total"]
    assert total["n"] == 5
    assert total["kind_ok"] == 1
    assert total["wrong"] == 1
    assert total["menu_extra"] == 1 and total["clarify_false"] == 3
    assert total["menu_right"] == 1 and total["clarify_true"] == 1
    assert total["metric_n"] == 2 and total["metric_ok"] == 1
    assert total["then_ok"] == 4
    assert total["clm_errors"] == 1 and total["crashes"] == 0 and total["routed"] == 4


def test_a_missed_kind_is_neither_wrong_nor_a_menu() -> None:
    records = [_record("r1", "row")]
    result = router_eval.score(records, {"r1": _route("row", act="miss")})
    total = result["total"]
    assert (total["kind_ok"], total["wrong"], total["menu_extra"], total["miss"]) == (0, 0, 0, 1)


def test_then_is_compared_with_the_expected_value() -> None:
    records = [_record("r1", "metric", then="compare"), _record("r2", "metric")]
    routes = {"r1": _route("metric", then="compare"), "r2": _route("metric", then="why")}
    assert router_eval.score(records, routes)["total"]["then_ok"] == 1


def test_tables_by_kind_and_by_group_cover_every_expected_value() -> None:
    records = [
        _record("r1", "metric", group="kind"),
        _record("r2", "row", group="ambiguous"),
        _record("r3", "row", group="ambiguous"),
    ]
    routes = {"r1": _route("metric"), "r2": _route("row"), "r3": _route("metric")}
    result = router_eval.score(records, routes)
    assert result["by_kind"]["row"]["n"] == 2 and result["by_kind"]["row"]["kind_ok"] == 1
    assert result["by_group"]["ambiguous"]["n"] == 2
    assert result["by_group"]["kind"]["kind_ok"] == 1
    text = router_eval.format_report(result, "tune")
    assert "| row |" in text and "| ambiguous |" in text and "| всего |" in text


def _pairs(paraphrase_hits: int) -> tuple[list[dict[str, Any]], dict[str, RouteChoice]]:
    records = [_record(f"o{i}", "metric") for i in range(10)]
    records += [_record(f"p{i}", "metric", paraphrase_of=f"o{i}") for i in range(10)]
    routes = {f"o{i}": _route("metric") for i in range(10)}
    for i in range(10):
        routes[f"p{i}"] = _route("metric" if i < paraphrase_hits else "row")
    return records, routes


def test_a_gap_over_ten_points_warns() -> None:
    records, routes = _pairs(paraphrase_hits=8)
    robust = router_eval.score(records, routes)["robustness"]
    assert robust["pairs"] == 10
    assert robust["gap_points"] == 20
    assert robust["warning"] is True
    assert "Разница" in router_eval.format_report(router_eval.score(records, routes), "tune")


def test_a_gap_of_exactly_ten_points_does_not_warn() -> None:
    records, routes = _pairs(paraphrase_hits=9)
    robust = router_eval.score(records, routes)["robustness"]
    assert robust["gap_points"] == 10
    assert robust["warning"] is False


def test_a_paraphrase_without_its_original_is_counted_not_hidden() -> None:
    records = [_record("p1", "metric", paraphrase_of="gone")]
    robust = router_eval.score(records, {"p1": _route("metric")})["robustness"]
    assert robust["pairs"] == 0 and robust["unpaired"] == 1


def test_robustness_of_the_control_part_uses_originals_of_the_tune_part() -> None:
    original = _record("o1", "metric")
    paraphrase = _record("p1", "metric", part="control", paraphrase_of="o1")
    other = _record("c2", "row", part="control")
    everything = [original, paraphrase, other]
    chosen = router_eval.select_part(everything, "control")
    extra = router_eval.extra_originals(everything, chosen)
    assert [item["id"] for item in extra] == ["o1"]
    routes = {"o1": _route("metric"), "p1": _route("row"), "c2": _route("row")}
    result = router_eval.score(chosen, routes, extra)
    robust = result["robustness"]
    assert robust["pairs"] == 1 and robust["unpaired"] == 0
    assert robust["original_acc"] == 1.0 and robust["paraphrase_acc"] == 0.0
    assert robust["extra_originals"] == 1
    assert result["total"]["n"] == 2
    assert "o1" not in {key for table in (result["by_kind"], result["by_group"]) for key in table}
    assert "Дополнительно прогнано исходных: 1" in router_eval.format_report(result, "control")


def test_an_original_in_the_same_part_is_not_run_twice() -> None:
    records = [_record("o1", "metric"), _record("p1", "metric", paraphrase_of="o1")]
    assert router_eval.extra_originals(records, records) == []


def test_a_paraphrase_of_an_unknown_id_is_an_input_error_with_the_line(tmp_path: Path) -> None:
    path = _write(tmp_path, _row(id="a"), _row(id="b", paraphrase_of="nowhere"))
    with pytest.raises(router_eval.EvalInputError, match="line 2"):
        router_eval.load_questions(path)


# --- Равнозначные маршруты: why / compare и metric + then (tests/test_why_metric.py,
# tests/test_compare_periods.py доказывают, что ответ у них один) ---------------------------------


@pytest.mark.parametrize("mode", ["why", "compare"])
def test_a_metric_with_then_and_the_mode_kind_are_the_same_route_both_ways(mode: str) -> None:
    records = [
        _record("r1", "metric", then=mode, metric="dscr"),
        _record("r2", mode, metric="dscr"),
    ]
    routes = {
        "r1": _route(mode, metric="dscr"),
        "r2": _route("metric", metric="dscr", then=mode),
    }
    total = router_eval.score(records, routes)["total"]
    # Вид и ``then`` верны в обе стороны: «показатель + then=режим» и вид-режим — один маршрут.
    assert (total["kind_ok"], total["wrong"], total["then_ok"]) == (2, 0, 2)


@pytest.mark.parametrize("mode", ["why", "compare"])
def test_the_mode_in_then_next_to_the_mode_kind_counts_as_none(mode: str) -> None:
    records = [_record("r1", mode, metric="dscr"), _record("r2", mode, metric="dscr", then=mode)]
    routes = {
        "r1": _route(mode, metric="dscr", then=mode),
        "r2": _route(mode, metric="dscr"),
    }
    assert router_eval.score(records, routes)["total"]["then_ok"] == 2


def test_the_mode_kind_for_a_metric_with_then_needs_no_other_second_part() -> None:
    # Ждали «показатель + then=why», получили why: then верен, если остатка нет или он тот же.
    records = [_record("r1", "metric", then="why", metric="dscr")]
    for then, ok in (("none", 1), ("why", 1), ("compare", 0), ("metric", 0)):
        routes = {"r1": _route("why", metric="dscr", then=then)}
        total = router_eval.score(records, routes)["total"]
        assert total["kind_ok"] == 1, then
        assert total["then_ok"] == ok, then


def test_the_expected_mode_kind_matches_the_metric_with_the_same_then() -> None:
    # Ждали why (then=none), получили metric + then=why того же показателя: then верен.
    for then in ("none", "why"):
        records = [_record("r1", "why", metric="dscr", then=then)]
        routes = {"r1": _route("metric", metric="dscr", then="why")}
        assert router_eval.score(records, routes)["total"]["then_ok"] == 1, then


def test_the_expected_mode_kind_with_another_second_part_is_not_then_ok() -> None:
    # Ждали why с остатком compare; metric + then=why остаток теряет.
    records = [_record("r1", "why", metric="dscr", then="compare")]
    routes = {"r1": _route("metric", metric="dscr", then="why")}
    total = router_eval.score(records, routes)["total"]
    assert (total["kind_ok"], total["then_ok"]) == (1, 0)


def test_the_equivalence_needs_the_same_metric() -> None:
    # Ловушка: «почему» про другой показатель — это другой ответ, а не тот же маршрут.
    records = [_record("r1", "metric", then="why", metric="dscr")]
    routes = {"r1": _route("why", metric="icr")}
    total = router_eval.score(records, routes)["total"]
    assert (total["kind_ok"], total["wrong"], total["then_ok"]) == (0, 1, 0)


def test_the_equivalence_needs_a_taken_metric() -> None:
    # Ловушка: «почему» без показателя идёт ходом зависимостей, это не путь показателя.
    records = [_record("r1", "metric", then="why", metric="dscr")]
    routes = {"r1": _route("why", metric="dscr", metric_act="menu")}
    total = router_eval.score(records, routes)["total"]
    assert (total["kind_ok"], total["wrong"]) == (0, 1)
    records = [_record("r2", "why")]
    routes = {"r2": _route("metric", metric="dscr", then="why")}
    total = router_eval.score(records, routes)["total"]
    assert (total["kind_ok"], total["wrong"]) == (0, 1)


def test_the_other_mode_in_then_is_not_hidden() -> None:
    # Ловушка: why с then=compare — вторая просьба осталась, она не сводится к none.
    records = [_record("r1", "why", metric="dscr")]
    routes = {"r1": _route("why", metric="dscr", then="compare")}
    assert router_eval.score(records, routes)["total"]["then_ok"] == 0
    # И не равнозначно compare: режимы не смешиваются.
    records = [_record("r2", "metric", then="compare", metric="dscr")]
    routes = {"r2": _route("why", metric="dscr")}
    total = router_eval.score(records, routes)["total"]
    assert (total["kind_ok"], total["wrong"]) == (0, 1)


def test_other_then_values_are_still_compared_as_they_are() -> None:
    records = [_record("r1", "metric", metric="dscr", then="metric", metric2="icr")]
    routes = {"r1": _route("metric", metric="dscr", then="why")}
    assert router_eval.score(records, routes)["total"]["then_ok"] == 0


def test_the_second_metric_is_scored_for_then_metric() -> None:
    records = [
        _record("r1", "metric", then="metric", metric="dscr", metric2="icr"),
        _record("r2", "metric", then="metric", metric="dscr", metric2="icr"),
        _record("r3", "metric", metric="dscr"),
    ]
    routes = {
        "r1": _route("metric", then="metric", metric="dscr", metric2="icr"),
        "r2": _route("metric", then="metric", metric="dscr", metric2=""),
        "r3": _route("metric", metric="dscr", metric2="icr"),
    }
    total = router_eval.score(records, routes)["total"]
    assert (total["more_n"], total["more_ok"]) == (2, 1)
    report = router_eval.format_report(router_eval.score(records, routes), "tune")
    assert "остальные показатели" in report


def test_the_report_has_ids_but_not_the_questions() -> None:
    records = [_record("r1", "metric", question="СЕКРЕТНЫЙ ВОПРОС")]
    result = router_eval.score(records, {"r1": _route("metric")})
    assert "СЕКРЕТНЫЙ ВОПРОС" not in router_eval.format_report(result, "tune")
    saved = router_eval.answers_by_id(records, {"r1": _route("metric", metric="dscr")})
    assert saved["r1"]["kind"] == "metric" and saved["r1"]["act"] == "take"
    assert saved["r1"]["kind_top"] == 0.9 and saved["r1"]["kind_second"] == 0.05
    assert "СЕКРЕТНЫЙ ВОПРОС" not in json.dumps(saved, ensure_ascii=False)
    assert router_eval.answers_by_id(records, {"r1": None})["r1"] == {
        "status": "clm_error",
        "unscored": {},
    }


async def test_route_question_matches_the_route_of_the_graph(
    caplog: pytest.LogCaptureFixture,
) -> None:
    fas = _fas()
    with caplog.at_level(logging.INFO, logger="finance_context_agent.graph"):
        await _ask(
            _graph(_ranker("metric", then="metric", metric="dscr"), fas=fas),
            "Вопрос про DSCR и ICR",
        )
    logged = [line for line in _lines(caplog) if line.startswith("router choice ")]
    assert len(logged) == 1
    criteria, definitions = await load_metrics(_fas(), "eval") or ({}, {})
    ranker = FakeRanker().push_route("metric", then="metric", metric="dscr")
    route = await route_question(
        ranker, "Вопрос про DSCR и ICR", criteria, definitions, _MARGINS, **_FLOORS
    )
    assert logged[0] == (
        f"router choice kind={route.kind} kind_top={route.kind_top:.2f} "
        f"kind_second={route.kind_second:.2f} then={route.then} metric={route.metric or '-'} "
        f"metric_top={route.metric_top:.2f} more={','.join(route.rest.more) or '-'} "
        f"kind_act={route.kind_decision.get('act')}"
    )
    assert route.kind_decision == {"act": "take", "key": "metric"}
    assert route.metric_decision == {"act": "take", "key": "dscr"}
    assert set(route.definitions) == {"dscr", "icr"}


async def test_route_question_without_metrics_asks_only_kind_and_then() -> None:
    ranker = FakeRanker().push_route("books")
    route = await route_question(ranker, "Какие книги?", {}, {}, _MARGINS, **_FLOORS)
    assert route.kind == "books" and route.metric == "" and not route.rest
    assert set(ranker.calls[0]["questions"]) == {"kind", "then", "operation"}


async def test_run_routes_continues_after_a_clm_error() -> None:
    ranker = FakeRanker().fail().push_route("other")
    records = [_record("r1", "other", book=""), _record("r2", "other", book="")]
    run = await router_eval.run_routes(
        records, ranker=ranker, fas=None, user="eval", margins=_MARGINS
    )
    assert run.answers["r1"].status == "clm_error" and run.answers["r1"].route is None
    assert run.answers["r2"].status == "routed" and run.answers["r2"].route.kind == "other"


async def test_no_book_means_no_metric_questions_even_with_a_catalog() -> None:
    ranker = FakeRanker().push_route("other")
    fas = _fas()
    records = [_record("r1", "other", book="")]
    await router_eval.run_routes(records, ranker=ranker, fas=fas, user="eval", margins=_MARGINS)
    assert set(ranker.calls[0]["questions"]) == {"kind", "then", "operation"}
    ranker = FakeRanker().push_route("metric", metric="dscr")
    records = [_record("r1", "metric", book="b")]
    await router_eval.run_routes(records, ranker=ranker, fas=fas, user="u", margins=_MARGINS)
    assert "metric" in ranker.calls[0]["questions"]
    assert fas.metric_ids_calls == ["u"]


class _BrokenRanker:
    """Падает не ModelError на первом вопросе, дальше отвечает как FakeRanker."""

    def __init__(self) -> None:
        self.inner = FakeRanker().push_route("other")
        self.first = True

    async def choose_many(self, state, questions):
        if self.first:
            self.first = False
            raise RuntimeError("boom")
        return await self.inner.choose_many(state, questions)


async def test_a_crash_is_its_own_outcome_and_the_run_goes_on(
    caplog: pytest.LogCaptureFixture,
) -> None:
    records = [_record("r1", "other", book=""), _record("r2", "other", book="")]
    with caplog.at_level(logging.INFO, logger="router_eval"):
        run = await router_eval.run_routes(
            records, ranker=_BrokenRanker(), fas=None, user="e", margins=_MARGINS
        )
    assert run.answers["r1"].status == "crash" and run.answers["r1"].route is None
    assert run.answers["r2"].status == "routed"
    assert "router_eval crashed id=r1 error=RuntimeError" in _lines(caplog)
    total = router_eval.score(records, run.answers)["total"]
    assert (total["n"], total["routed"], total["crashes"], total["clm_errors"]) == (2, 1, 1, 0)


async def test_an_unmeetable_metric_expectation_is_not_a_router_miss(
    caplog: pytest.LogCaptureFixture,
) -> None:
    records = [
        _record("a", "metric", book="", metric="dscr"),
        _record("b", "metric", book="b", metric="dscr"),
        _record("c", "metric", book="b", metric="ghost"),
        _record("d", "metric", book="b", metric="dscr", then="metric", metric2="ghost"),
    ]
    ranker = (
        FakeRanker()
        .push_route("metric")
        .push_route("metric", metric="dscr")
        .push_answers(_YES)
        .push_route("metric", metric="icr")
        .push_answers(_YES)
        .push_route("metric", then="metric", metric="dscr", metric2="icr")
        .push_answers({**_YES, "named_more_1": _YES["named"]})
    )
    with caplog.at_level(logging.INFO, logger="router_eval"):
        run = await router_eval.run_routes(
            records, ranker=ranker, fas=_fas(), user="u", margins=_MARGINS
        )
    got = {key: item.unscored for key, item in run.answers.items()}
    assert got == {
        "a": {"metric": "no_book"},
        "b": {},
        "c": {"metric": "not_in_catalog"},
        "d": {"metric2": "not_in_catalog"},
    }
    lines = _lines(caplog)
    assert lines.count("router_eval metric unscored reason=no_book questions=1") == 1
    assert lines.count("router_eval metric unscored reason=not_in_catalog questions=2") == 1
    total = router_eval.score(records, run.answers)["total"]
    # Считаются только b и d по metric (обе верны); c, a и metric2 у d не оценены.
    assert (total["metric_n"], total["metric_ok"]) == (2, 2)
    assert (total["more_n"], total["more_ok"]) == (0, 0)
    assert total["metric_unscored"] == 3


@pytest.mark.parametrize(
    ("fas_kind", "reason"),
    [("none", "no_fas"), ("down", "catalog_unavailable"), ("empty", "empty_catalog")],
)
async def test_metrics_that_did_not_load_are_named(fas_kind: str, reason: str) -> None:
    fas: Any = None
    if fas_kind == "down":
        fas = _fas()
        fas.error = FasError(503, "unavailable")
    elif fas_kind == "empty":
        fas = FakeFas()
    records = [_record("r1", "metric", book="b", metric="dscr")]
    run = await router_eval.run_routes(
        records, ranker=FakeRanker().push_route("metric"), fas=fas, user="u", margins=_MARGINS
    )
    assert run.metrics_failed == reason
    assert run.answers["r1"].unscored == {"metric": reason}
    text = router_eval.format_report(
        router_eval.score(records, run.answers), "tune", metrics_failed=run.metrics_failed
    )
    assert f"метрики не загружены: {reason}" in text


async def test_without_any_book_the_metrics_are_not_a_failure() -> None:
    records = [_record("r1", "other", book="")]
    run = await router_eval.run_routes(
        records, ranker=FakeRanker().push_route("other"), fas=None, user="u", margins=_MARGINS
    )
    assert run.metrics_failed == ""


def test_shares_are_counted_only_over_routed_questions() -> None:
    records = [
        _record("r1", "metric"),
        _record("r2", "metric"),
        _record("r3", "metric", clarify=True),
        _record("r4", "metric"),
    ]
    answers = {
        "r1": router_eval.Answer(_route("metric")),
        "r2": router_eval.Answer(None, "clm_error"),
        "r3": router_eval.Answer(_route("metric", act="menu")),
        "r4": router_eval.Answer(None, "crash"),
    }
    result = router_eval.score(records, answers)
    total = result["total"]
    assert (total["n"], total["routed"], total["clm_errors"], total["crashes"]) == (4, 2, 1, 1)
    assert (total["kind_ok"], total["wrong"], total["then_ok"]) == (1, 0, 2)
    assert (total["clarify_false"], total["clarify_true"], total["menu_right"]) == (1, 1, 1)
    text = router_eval.format_report(result, "tune")
    assert "| 1/2 (50%) |" in text and "| 2/2 (100%) |" in text


def test_a_pair_with_a_failed_question_is_not_counted() -> None:
    records = [
        _record("o1", "metric"),
        _record("p1", "metric", paraphrase_of="o1"),
        _record("o2", "metric"),
        _record("p2", "metric", paraphrase_of="o2"),
    ]
    answers = {
        "o1": router_eval.Answer(_route("metric")),
        "p1": router_eval.Answer(None, "clm_error"),
        "o2": router_eval.Answer(_route("metric")),
        "p2": router_eval.Answer(_route("row")),
    }
    result = router_eval.score(records, answers)
    robust = result["robustness"]
    assert (robust["pairs"], robust["failed_pairs"]) == (1, 1)
    assert robust["original_acc"] == 1.0 and robust["paraphrase_acc"] == 0.0
    assert "Пар без ответа CLM (не считаются): 1" in router_eval.format_report(result, "tune")


def test_the_report_counts_failed_extra_originals() -> None:
    original = _record("o1", "metric")
    paraphrase = _record("p1", "metric", part="control", paraphrase_of="o1")
    answers = {
        "o1": router_eval.Answer(None, "clm_error"),
        "p1": router_eval.Answer(_route("metric")),
    }
    result = router_eval.score([paraphrase], answers, [original])
    assert result["robustness"]["extra_failed"] == 1
    assert "Дополнительно прогнано исходных: 1, с ошибками: 1" in router_eval.format_report(
        result, "control"
    )


def test_an_unknown_act_is_a_warned_miss(caplog: pytest.LogCaptureFixture) -> None:
    records = [_record("r1", "metric")]
    weird = _route("metric", act="weird")
    with caplog.at_level(logging.INFO, logger="router_eval"):
        result = router_eval.score(records, {"r1": weird})
    assert _lines(caplog).count("router_eval unknown act=weird id=r1") == 1
    levels = [r.levelno for r in caplog.records if "unknown act" in r.getMessage()]
    assert levels == [logging.WARNING]
    total = result["total"]
    assert (total["miss"], total["kind_ok"], total["wrong"], total["menu"]) == (1, 0, 0, 0)


def _run_with(statuses: dict[str, str] | None = None, **extra: Any):
    statuses = statuses or {}

    async def fake_run(records, **_kwargs):
        answers = {}
        for item in records:
            status = statuses.get(item["id"], "routed")
            route = _route(item["kind"], metric=item["metric"], metric2=item["metric2"])
            route.then = item["then"]
            answers[item["id"]] = router_eval.Answer(route if status == "routed" else None, status)
        return router_eval.Run(answers, **extra)

    return fake_run


@pytest.mark.parametrize(
    ("statuses", "extra", "code"),
    [
        ({}, {}, 0),
        ({"k1": "clm_error"}, {}, 1),
        ({}, {"metrics_failed": "no_fas"}, 1),
        ({"k1": "crash"}, {}, 3),
        ({"k1": "crash", "k2": "clm_error"}, {}, 3),
    ],
)
def test_the_exit_codes(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, statuses, extra, code: int
) -> None:
    monkeypatch.setattr(router_eval, "run_routes", _run_with(statuses, **extra))
    monkeypatch.setenv("OUT_DIR", str(tmp_path))
    assert router_eval.main([str(SAMPLE)]) == code


def test_unscored_metrics_give_exit_one(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    async def fake_run(records, **_kwargs):
        answers = {
            item["id"]: router_eval.Answer(_route(item["kind"]), "routed", {"metric": "no_book"})
            for item in records
        }
        return router_eval.Run(answers)

    monkeypatch.setattr(router_eval, "run_routes", fake_run)
    monkeypatch.setenv("OUT_DIR", str(tmp_path))
    assert router_eval.main([str(SAMPLE)]) == 1


def test_a_failed_json_write_is_exit_three_after_the_report(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture,
    caplog: pytest.LogCaptureFixture,
) -> None:
    def broken(*_args, **_kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(router_eval, "run_routes", _run_with())
    monkeypatch.setattr(router_eval, "write_json", broken)
    monkeypatch.setenv("OUT_DIR", str(tmp_path))
    assert router_eval.main([str(SAMPLE)]) == 3
    assert "| всего |" in capsys.readouterr().out
    errors = [r.getMessage() for r in caplog.records if r.levelno == logging.ERROR]
    assert any("json write failed" in line for line in errors)


def test_the_json_names_status_and_reason_per_id() -> None:
    records = [_record("r1", "metric", metric="dscr")]
    answers = {"r1": router_eval.Answer(_route("metric"), "routed", {"metric": "no_book"})}
    saved = router_eval.answers_by_id(records, answers)["r1"]
    assert saved["status"] == "routed" and saved["unscored"] == {"metric": "no_book"}
    crashed = router_eval.answers_by_id(records, {"r1": router_eval.Answer(None, "crash")})
    assert crashed["r1"] == {"status": "crash", "unscored": {}}


async def test_a_question_with_a_prior_turn_asks_the_follow_question_before_the_router() -> None:
    ranker = FakeRanker().push_answers({"follow": ("yes", {"yes": 0.6, "no": 0.4})})
    ranker.push_route("metric", metric="icr", metric_probabilities={"icr": 0.9})
    fas = _fas()
    records = [
        _record(
            "r1",
            "metric",
            question="А ICR?",
            prior="Какой DSCR?",
            prior_kind="metric",
            prior_metric="dscr",
            prior_row="",
        )
    ]
    run = await router_eval.run_routes(
        records, ranker=ranker, fas=fas, user="u", margins=_MARGINS, follow_floor=0.2
    )
    assert run.answers["r1"].route.metric == "icr"
    follow, route, _more = ranker.calls
    # Вопросу «продолжает ли» прошлый ход идёт с видом ответа, роутеру — без него: код агента.
    assert follow["state"] == (
        "Прошлый вопрос: «Какой DSCR?». Прошлый ответ: ответ был о показателе, показатель DSCR."
        "\nВопрос: А ICR?"
    )
    assert set(follow["questions"]) == {"follow"}
    assert route["state"].endswith(
        "\nПрошлый вопрос: «Какой DSCR?». Речь шла о: показатель DSCR.\nВопрос: А ICR?"
    )
    assert route["state"].startswith("Показатели, которые считает сервис анализа: ")


async def test_a_question_below_the_follow_floor_goes_to_the_router_alone() -> None:
    ranker = FakeRanker().push_answers({"follow": ("no", {"no": 0.9})}).push_route("other")
    records = [_record("r1", "other", question="Привет", book="", prior="Какой DSCR?")]
    await router_eval.run_routes(
        records, ranker=ranker, fas=None, user="u", margins=_MARGINS, follow_floor=0.2
    )
    assert [call["state"] for call in ranker.calls][1] == "Привет"


async def test_a_question_without_a_prior_turn_has_no_follow_request() -> None:
    ranker = FakeRanker().push_route("other")
    records = [_record("r1", "other", question="Привет", book="")]
    await router_eval.run_routes(
        records, ranker=ranker, fas=None, user="u", margins=_MARGINS, follow_floor=0.2
    )
    assert len(ranker.calls) == 1


def test_the_result_file_names_the_follow_floor(tmp_path: Path) -> None:
    path = router_eval.write_json(tmp_path, "tune", {}, {}, margins=_MARGINS, follow_floor=0.3)
    assert json.loads(path.read_text(encoding="utf-8"))["follow_floor"] == 0.3


async def test_the_follow_outcome_is_saved_counted_and_a_failure_is_an_exit_code() -> None:
    records = [
        _record("p", "other", book="", prior="Q"),
        _record("a", "other", book="", prior="Q"),
        _record("f", "other", book="", prior="Q"),
        _record("n", "other", book=""),
    ]
    ranker = FakeRanker()
    ranker.push_answers({"follow": ("yes", {"yes": 0.6, "no": 0.4})}).push_route("other")
    ranker.push_answers({"follow": ("no", {"no": 0.9})}).push_route("other")
    ranker.fail().push_route("other")
    ranker.push_route("other")
    run = await router_eval.run_routes(
        records, ranker=ranker, fas=None, user="u", margins=_MARGINS, follow_floor=0.2
    )
    assert [run.answers[r["id"]].follow for r in records] == ["prior", "alone", "failed", ""]
    saved = router_eval.answers_by_id(records, run.answers)
    assert saved["p"]["follow"] == "prior" and "follow" not in saved["n"]
    report = router_eval.format_report(
        router_eval.score(records, run.answers), "tune", saved, records
    )
    assert "продолжает ли: prior 1, alone 1, failed 1" in report
    assert router_eval._exit_code(run, records, True) == 1


# --- Меню из одного пункта: для оценки это принятие, как у агента ---------------------------


def _single_menu_route(key: str) -> RouteChoice:
    from finance_context_agent.clients.ranker import decide_margin

    route = _route(key, act="menu")
    route.kind_decision = decide_margin(
        {key: 0.50, "other": 0.20},
        set(KIND_CRITERIA),
        menu_open=False,
        margins=Margins.from_settings(Settings(_env_file=None)),
    )
    assert route.kind_decision == {"act": "menu", "keys": [key]}
    return route


def test_a_single_option_menu_is_a_right_take_not_an_extra_menu() -> None:
    records = [_record("r1", "row")]
    total = router_eval.score(records, {"r1": _single_menu_route("row")})["total"]
    assert (total["kind_ok"], total["wrong"], total["menu"], total["menu_extra"]) == (1, 0, 0, 0)


def test_a_single_option_menu_is_a_wrong_route_when_the_kind_differs() -> None:
    records = [_record("r1", "metric", clarify=True)]
    total = router_eval.score(records, {"r1": _single_menu_route("row")})["total"]
    assert (total["kind_ok"], total["wrong"], total["menu_right"]) == (0, 1, 0)


@pytest.mark.parametrize("state", ["routed_without_route", "missing"])
def test_an_incomplete_run_is_never_exit_zero(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, state: str
) -> None:
    async def fake_run(records, **_kwargs):
        answers = {}
        for item in records:
            if item["id"] == "k1" and state == "missing":
                continue
            route = None if item["id"] == "k1" else _route(item["kind"])
            answers[item["id"]] = router_eval.Answer(route, "routed")
        return router_eval.Run(answers)

    monkeypatch.setattr(router_eval, "run_routes", fake_run)
    monkeypatch.setenv("OUT_DIR", str(tmp_path))
    assert router_eval.main([str(SAMPLE)]) == 3


def _prior_record(rid: str, **extra: Any) -> dict[str, Any]:
    return _record(rid, "metric", metric="dscr", prior="Какой DSCR в 2026?", **extra)


def test_continuations_are_outside_every_share_and_reported_apart() -> None:
    records = [_record("r1", "row"), _prior_record("r2", needs_prior=True, clarify=False)]
    routes = {"r1": _route("row"), "r2": _route("metric", act="menu")}
    result = router_eval.score(records, routes)
    total = result["total"]
    assert total["continuations"] == 1
    assert (total["routed"], total["kind_ok"], total["menu_extra"], total["clarify_false"]) == (
        1, 1, 0, 1,
    )
    report = router_eval.format_report(result, "tune")
    assert "продолжения — 1, не оцениваются" in report


def test_needs_prior_without_a_prior_is_an_input_error(tmp_path: Path) -> None:
    path = _write(tmp_path, _row(needs_prior=True))
    with pytest.raises(router_eval.EvalInputError, match="line 1"):
        router_eval.load_questions(path)


def test_every_row_with_a_prior_is_marked_either_way() -> None:
    # Правило, не список id: у строки с prior есть needs_prior или явное prior_needed=false.
    records = router_eval.load_questions(router_eval.DEFAULT_QUESTIONS)
    with_prior = [item for item in records if item["prior"]]
    assert with_prior
    for item in with_prior:
        assert item["needs_prior"] or item["prior_checked"], item["id"]
    assert all(item["prior"] for item in records if item["needs_prior"])
    assert any(item["needs_prior"] for item in with_prior)


def test_a_row_with_a_prior_and_no_mark_is_an_input_error(tmp_path: Path) -> None:
    path = _write(tmp_path, _row(prior="Какой DSCR?"))
    with pytest.raises(router_eval.EvalInputError, match="line 1"):
        router_eval.load_questions(path)


def test_prior_needed_false_is_a_valid_mark_and_true_is_not(tmp_path: Path) -> None:
    ok = router_eval.load_questions(_write(tmp_path, _row(prior="Какой DSCR?", prior_needed=False)))
    assert ok[0]["needs_prior"] is False and ok[0]["prior_checked"] is True
    for bad in ({"prior_needed": True}, {"prior_needed": False, "needs_prior": True}):
        path = _write(tmp_path, _row(prior="Какой DSCR?", **bad))
        with pytest.raises(router_eval.EvalInputError, match="line 1"):
            router_eval.load_questions(path)


def test_pairs_with_a_continuation_are_named_in_the_report() -> None:
    original = _prior_record("o1", needs_prior=True)
    paraphrase = _prior_record("p1", needs_prior=True, paraphrase_of="o1", group="paraphrase")
    plain = _record("o2", "row")
    plain_para = _record("p2", "row", paraphrase_of="o2", group="paraphrase")
    routes = {
        "o1": _route("metric"), "p1": _route("metric"), "o2": _route("row"), "p2": _route("row"),
    }
    result = router_eval.score([original, paraphrase, plain, plain_para], routes)
    robust = result["robustness"]
    assert robust["pairs"] == 1
    assert robust["continuation_pairs"] == ["p1"]
    assert "пар с продолжением: 1 (p1)" in router_eval.format_report(result, "tune")


def test_unscored_metric_of_a_continuation_does_not_change_the_exit_code(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    async def fake_run(records, **_kwargs):
        answers = {}
        for item in records:
            unscored = {"metric": "no_book"} if item["needs_prior"] else {}
            answers[item["id"]] = router_eval.Answer(_route(item["kind"]), "routed", unscored)
        return router_eval.Run(answers)

    monkeypatch.setattr(router_eval, "run_routes", fake_run)
    monkeypatch.setenv("OUT_DIR", str(tmp_path))
    assert router_eval.main([str(SAMPLE)]) == 0


def test_a_clm_error_on_a_continuation_is_still_exit_one(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    async def fake_run(records, **_kwargs):
        return router_eval.Run(
            {
                item["id"]: router_eval.Answer(
                    None if item["needs_prior"] else _route(item["kind"]),
                    "clm_error" if item["needs_prior"] else "routed",
                )
                for item in records
            }
        )

    monkeypatch.setattr(router_eval, "run_routes", fake_run)
    monkeypatch.setenv("OUT_DIR", str(tmp_path))
    assert router_eval.main([str(SAMPLE)]) == 1


def test_the_report_names_the_denominator_of_every_share() -> None:
    result = router_eval.score([_record("r1", "row")], {"r1": _route("row")})
    assert "Знаменатели" in router_eval.format_report(result, "tune")


# --- Продолжение оценивается, только если прошлый ход ушёл роутеру (PR #34) ---------------------


def _continuation_answers(follow: str) -> dict[str, router_eval.Answer]:
    return {"r2": router_eval.Answer(_route("metric"), "routed", follow=follow)}


def test_a_continuation_whose_prior_reached_the_router_is_in_the_shares() -> None:
    records = [_prior_record("r2", needs_prior=True, clarify=False)]
    total = router_eval.score(records, _continuation_answers("prior"))["total"]
    assert (total["continuations"], total["routed"], total["kind_ok"]) == (0, 1, 1)


@pytest.mark.parametrize("follow", ["alone", "failed", ""])
def test_a_continuation_whose_prior_did_not_reach_the_router_stays_outside(follow: str) -> None:
    # Правило, не список исходов: прошлый ход не ушёл (ниже порога, сбой, нет вопроса) — вне долей.
    records = [_prior_record("r2", needs_prior=True, clarify=False)]
    total = router_eval.score(records, _continuation_answers(follow))["total"]
    assert (total["continuations"], total["routed"], total["kind_ok"]) == (1, 0, 0)


def test_a_question_that_needs_no_prior_is_scored_whatever_the_follow_outcome() -> None:
    records = [_prior_record("r2", needs_prior=False, prior_checked=True)]
    total = router_eval.score(records, _continuation_answers("alone"))["total"]
    assert (total["continuations"], total["routed"]) == (0, 1)


def test_a_pair_with_a_continuation_is_counted_when_both_priors_reached_the_router() -> None:
    original = _prior_record("o1", needs_prior=True)
    paraphrase = _prior_record("p1", needs_prior=True, paraphrase_of="o1", group="paraphrase")
    both = {
        key: router_eval.Answer(_route("metric"), "routed", follow="prior") for key in ("o1", "p1")
    }
    robust = router_eval.score([original, paraphrase], both)["robustness"]
    assert (robust["pairs"], robust["continuation_pairs"]) == (1, [])
    one_alone = {**both, "p1": router_eval.Answer(_route("metric"), "routed", follow="alone")}
    robust = router_eval.score([original, paraphrase], one_alone)["robustness"]
    assert (robust["pairs"], robust["continuation_pairs"]) == (0, ["p1"])


@pytest.mark.parametrize(("follow", "code"), [("prior", 1), ("alone", 0)])
def test_unscored_metric_of_a_continuation_changes_the_exit_code_only_if_it_was_scored(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, follow: str, code: int
) -> None:
    async def fake_run(records, **_kwargs):
        answers = {}
        for item in records:
            unscored = {"metric": "no_book"} if item["needs_prior"] else {}
            answers[item["id"]] = router_eval.Answer(
                _route(item["kind"]), "routed", unscored, follow if item["needs_prior"] else ""
            )
        return router_eval.Run(answers)

    monkeypatch.setattr(router_eval, "run_routes", fake_run)
    monkeypatch.setenv("OUT_DIR", str(tmp_path))
    assert router_eval.main([str(SAMPLE)]) == code


def test_an_expected_operation_loads_and_an_unknown_one_names_the_line(tmp_path: Path) -> None:
    loaded = router_eval.load_questions(_write(tmp_path, _row(operation="change_percent")))
    assert loaded[0]["operation"] == "change_percent"
    assert router_eval.load_questions(_write(tmp_path, _row()))[0]["operation"] == ""
    path = _write(tmp_path, _row(id="a"), _row(id="b", operation="divide", question="СЕКРЕТ"))
    with pytest.raises(router_eval.EvalInputError) as caught:
        router_eval.load_questions(path)
    assert "line 2" in str(caught.value) and "СЕКРЕТ" not in str(caught.value)


def test_the_operation_is_scored_only_where_it_is_marked() -> None:
    records = [
        _record("o1", "row", operation="change"),
        _record("o2", "row", operation="share"),
        _record("o3", "row", operation="none"),
        _record("o4", "row"),
    ]
    routes = {
        "o1": replace(_route("row"), operation="change", operation_act="take"),
        "o2": replace(_route("row"), operation="none", operation_act="menu"),
        "o3": replace(_route("row"), operation="none", operation_act="take"),
        "o4": replace(_route("row"), operation="share", operation_act="take"),
    }
    total = router_eval.score(records, routes)["total"]
    assert total["operation_n"] == 3 and total["operation_ok"] == 2
