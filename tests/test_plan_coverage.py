"""Покрытие плана: ``satisfactory`` не true, если требование вопроса не получило результата.

Книги синтетические, подписи свои. Проверяется класс: операция, период, лист и вторая часть,
потерянные путём без gap (docs/architecture.md §5, «Покрытие плана»).
"""

from __future__ import annotations

import logging

import pytest

from finance_context_agent.clients.fas import FasError, FasPending
from finance_context_agent.coverage import TurnPlan, plan_gaps
from finance_context_agent.path_result import metric_step, tool_step
from tests.fakes import FakeParser, ScriptedModel, observation
from tests.test_graph import _graph, _turn
from tests.test_why_metric import METRIC, NAMED
from tests.test_why_metric import _ask as _why_ask
from tests.test_why_metric import _fas as _why_fas

READ = tool_step("read_cells")
NARROWED = tool_step("read_cells", asked_period=True)


def _gaps(question, steps, evidence=(), gaps=(), labels=(), plan=None):
    plan = plan if plan is not None else TurnPlan.build(question, labels)
    return plan_gaps(
        plan,
        question=question,
        steps=list(steps),
        evidence=list(evidence),
        gaps=list(gaps),
        labels=labels,
    )


# --- операция ---


def test_a_share_asked_and_values_read_is_unmet():
    found = _gaps("Какая доля сегмента Альфа от итога", [READ])
    assert found == ["plan_unmet:1:operation"]


def test_a_change_asked_and_computed_is_met():
    steps = [NARROWED, tool_step("calculate", operation="change")]
    assert _gaps("На сколько выросла выручка с 2022 по 2023", steps) == []


@pytest.mark.parametrize("fields", [{}, {"operation": "share", "ok": False}])
def test_a_calculate_tool_without_a_successful_typed_result_leaves_operation_unmet(fields):
    steps = [READ, tool_step("calculate", **fields)]
    assert _gaps("Какая доля сегмента Альфа от итога", steps) == ["plan_unmet:1:operation"]


def test_a_plain_read_gets_no_plan_unmet():
    assert _gaps("Покажи выручку сегмента Альфа", [READ]) == []


def test_an_operation_word_inside_a_row_label_is_not_a_requirement():
    question = "Покажи Темп роста маржи"
    evidence = [{"label": "Темп роста маржи"}]
    assert _gaps(question, [READ], evidence) == []


# --- период ---


def test_a_period_asked_and_the_whole_series_shown_is_unmet():
    assert _gaps("Выручка сегмента Альфа за 2023", [READ]) == ["plan_unmet:1:period"]


def test_a_period_asked_and_narrowed_is_met():
    steps = [tool_step("read_cells", asked_period=True)]
    assert _gaps("Выручка сегмента Альфа за 2023", steps) == []


def test_a_metric_step_of_a_named_period_is_met_and_of_the_whole_series_is_not():
    met = metric_step("dscr", ["2023"], asked_period=True)
    whole = metric_step("dscr", ["2022", "2023", "2024"])
    assert _gaps("DSCR за 2023", [met]) == []
    assert _gaps("DSCR за 2023", [whole]) == ["plan_unmet:1:period"]


def test_a_question_without_a_period_asks_no_narrowing():
    assert _gaps("Покажи DSCR", [metric_step("dscr", ["2022", "2023"])]) == []


# --- лист ---


def test_a_sheet_asked_and_cells_of_another_sheet_is_unmet():
    question = "Покажи выручку на листе «Факт_2023»"
    evidence = [{"label": "Выручка", "sheet": "Прогноз_2024"}]
    assert _gaps(question, [READ], evidence) == ["plan_unmet:1:sheet"]


def test_a_sheet_asked_and_cells_of_that_sheet_is_met():
    question = "Покажи выручку на листе «Факт_2023»"
    evidence = [{"label": "Выручка", "sheet": "Факт 2023"}]
    assert _gaps(question, [READ], evidence) == []


def test_a_sheet_asked_and_cells_without_a_known_sheet_is_not_confirmed():
    question = "Покажи выручку на листе «Факт_2023»"
    assert _gaps(question, [READ], [{"label": "Выручка"}]) == ["plan_unmet:1:sheet"]


@pytest.mark.parametrize("sheets", [["Север"], ["Юг"], ["Север", "Юг"]])
def test_each_named_sheet_requires_evidence(sheets):
    question = "Покажи Альфу на листе «Север» и листе «Юг»"
    evidence = [{"label": "Альфа", "sheet": sheet} for sheet in sheets]
    assert _gaps(question, [READ], evidence) == (
        [] if len(sheets) == 2 else ["plan_unmet:1:sheet"]
    )


# --- вторая часть ---


def _two_parts(question="Покажи DSCR и ICR"):
    return TurnPlan.build(question).add_parts(metrics=["icr"])


def test_a_second_metric_that_silently_vanished_is_unmet():
    steps = [metric_step("dscr", ["2023"])]
    assert _gaps("Покажи DSCR и ICR", steps, plan=_two_parts()) == ["plan_unmet:icr:part"]


def test_a_second_metric_with_numbers_is_met():
    steps = [metric_step("dscr", ["2023"]), metric_step("icr", ["2023"])]
    assert _gaps("Покажи DSCR и ICR", steps, plan=_two_parts()) == []


def test_a_second_metric_without_numbers_is_not_a_result():
    steps = [metric_step("dscr", ["2023"]), metric_step("icr", [])]
    assert _gaps("Покажи DSCR и ICR", steps, plan=_two_parts()) == ["plan_unmet:icr:part"]


def test_a_second_row_is_met_by_its_label_in_the_evidence():
    plan = TurnPlan.build("Покажи Альфа и Бета").add_parts(rows=["Бета"])
    assert _gaps("Покажи Альфа и Бета", [READ], [{"label": "Альфа"}], plan=plan) == [
        "plan_unmet:Бета:part"
    ]
    evidence = [{"label": "Альфа"}, {"label": "Бета"}]
    assert _gaps("Покажи Альфа и Бета", [READ], evidence, plan=plan) == []


# --- доказанное отсутствие и пустой план ---


def test_a_named_reason_is_the_explanation_and_adds_no_plan_unmet(caplog):
    caplog.set_level(logging.INFO, logger="finance_context_agent")
    found = _gaps("Выручка сегмента Альфа за 2023", [READ], gaps=["period_absent:2023"])
    assert found == []
    assert "plan coverage parts=1 unmet=1 explained=1" in caplog.text


def test_a_foreign_gap_does_not_explain_a_lost_operation():
    found = _gaps("Какая доля сегмента Альфа от итога", [READ], gaps=["number:100", "units"])
    assert found == ["plan_unmet:1:operation"]


def test_the_own_gap_of_the_operation_explains_it():
    found = _gaps("Какая доля сегмента Альфа от итога", [READ], gaps=["operation_base_unclear"])
    assert found == []


def test_a_foreign_gap_does_not_explain_a_lost_second_part():
    steps = [metric_step("dscr", ["2023"])]
    found = _gaps("Покажи DSCR и ICR", steps, gaps=["citation:none"], plan=_two_parts())
    assert found == ["plan_unmet:icr:part"]
    named = _gaps("Покажи DSCR и ICR", steps, gaps=["metric_failed:icr"], plan=_two_parts())
    assert named == []


def test_no_plan_is_no_judgement():
    assert plan_gaps(None, question="Какая доля", steps=[READ], evidence=[], gaps=[]) == []


def test_the_coverage_log_has_counts_and_no_question(caplog):
    caplog.set_level(logging.INFO, logger="finance_context_agent")
    _gaps("Секретная доля сегмента Альфа от итога", [READ])
    lines = [r.getMessage() for r in caplog.records]
    assert "plan coverage parts=1 unmet=1 explained=0" in lines
    assert "plan unmet part=1 what=operation" in lines
    assert not any("Секретн" in line for line in lines)


# --- через граф ---


def _book():
    parser = FakeParser()
    parser.observations[("job-1", "a")] = [
        observation("a", "2022", "100", "B5", label="Выручка Альфа"),
        observation("a", "2023", "125", "C5", label="Выручка Альфа"),
    ]
    return parser


async def test_a_values_row_instead_of_a_share_is_not_satisfactory():
    model = (
        ScriptedModel()
        .push_tools([{"name": "read_cells", "arguments": {"row_keys": ["a"], "periods": ["2022"]}}])
        .push_text("Выручка Альфа в 2022 равна 100.")
    )
    snap = await _turn(_graph(_book(), model), "Какая доля выручки Альфа от итога?")
    assert snap.values["satisfactory"] is False
    assert "plan_unmet:1:operation" in snap.values["gaps"]
    assert "названная операция" in snap.values["draft"]


async def test_a_full_answer_with_the_named_period_is_satisfactory():
    model = (
        ScriptedModel()
        .push_tools([{"name": "read_cells", "arguments": {"row_keys": ["a"], "periods": ["2023"]}}])
        .push_text("Выручка Альфа в 2023 равна 125.")
    )
    snap = await _turn(_graph(_book(), model), "Выручка Альфа за 2023?")
    assert snap.values["satisfactory"] is True
    assert not [gap for gap in snap.values["gaps"] if gap.startswith("plan_unmet")]


async def test_a_plain_read_through_the_graph_has_no_plan_unmet():
    model = (
        ScriptedModel()
        .push_tools([{"name": "read_cells", "arguments": {"row_keys": ["a"], "periods": ["2023"]}}])
        .push_text("Выручка Альфа: 125.")
    )
    snap = await _turn(_graph(_book(), model), "Покажи выручку Альфа")
    assert snap.values["satisfactory"] is True
    assert snap.values["plan"]["operations"] == []


async def test_the_plan_lives_in_the_state_and_a_new_turn_drops_it():
    model = ScriptedModel().push_text("Привет.")
    snap = await _turn(_graph(FakeParser(), model), "Привет")
    assert snap.values["plan"] == {"operations": [], "periods": False, "sheets": [], "parts": []}


# --- ожидание сервиса анализа ---


async def test_findings_of_a_book_that_is_loading_are_not_a_complete_answer():
    fas = _why_fas()
    fas.findings_error = FasPending(202, "operation_running")
    snap = await _why_ask(fas, NAMED)
    assert snap.values["satisfactory"] is False
    assert f"why_findings_pending:{METRIC}" in snap.values["gaps"]


_WAITS = [FasPending(202, "load_not_finished"), FasPending(504, "timeout")]


@pytest.mark.parametrize("error", _WAITS)
async def test_every_wait_of_the_analysis_service_is_a_gap_in_the_why_answer(error):
    fas = _why_fas()
    fas.findings_error = error
    snap = await _why_ask(fas, NAMED)
    assert snap.values["satisfactory"] is False


# --- вторые части из роутера и метрика сервиса анализа ---


async def test_the_second_metric_of_the_router_is_in_the_plan_and_met(caplog):
    from tests.test_router import _ask as router_ask
    from tests.test_router import _fas as router_fas
    from tests.test_router import _graph as router_graph
    from tests.test_router import _ranker as router_ranker

    caplog.set_level(logging.INFO, logger="finance_context_agent")
    ranker = router_ranker("metric", then="metric", metric="dscr")
    snap = await router_ask(router_graph(ranker, fas=router_fas()), "DSCR и ICR за 2016")
    assert snap.values["plan"]["parts"] == [{"kind": "metric", "key": "icr"}]
    assert snap.values["satisfactory"] is True
    assert "plan coverage parts=2 unmet=0 explained=0" in caplog.text


async def test_a_metric_of_a_named_period_marks_the_step_as_narrowed():
    from tests.test_router import _ask as router_ask
    from tests.test_router import _fas as router_fas
    from tests.test_router import _graph as router_graph
    from tests.test_router import _ranker as router_ranker

    ranker = router_ranker("metric", then="none", metric="dscr")
    snap = await router_ask(router_graph(ranker, fas=router_fas()), "Покажи DSCR за 2016")
    steps = [step for step in snap.values["steps"] if step.get("kind") == "metric"]
    assert [step.get("asked_period") for step in steps] == [True]
    assert snap.values["satisfactory"] is True


async def test_a_year_inside_a_named_sheet_is_not_a_period_of_the_question():
    from tests.test_operations import _ask as operations_ask
    from tests.test_operations import _book as operations_book
    from tests.test_operations import _obs, _row

    parser = operations_book(
        [_row("m", "Маржа по сегменту B", sheet="Факт_2023")],
        {"m": _obs("m", [("2022", "100"), ("2023", "125"), ("2024", "130")])},
    )
    snap, _ = await operations_ask(parser, "Покажи Маржа по сегменту B на листе «Факт_2023»")
    draft = snap.values["draft"]
    assert "| 2022 |" in draft and "| 2023 |" in draft and "| 2024 |" in draft
    assert snap.values["satisfactory"] is True


async def test_failed_findings_are_a_gap_too():
    fas = _why_fas()
    fas.findings_error = FasError(500, "internal")
    snap = await _why_ask(fas, NAMED)
    assert snap.values["satisfactory"] is False
    assert f"why_findings_failed:{METRIC}" in snap.values["gaps"]


# --- реестр видов gap ---


def test_every_gap_kind_of_the_code_is_classified():
    from pathlib import Path

    from finance_context_agent.coverage import GAP_KINDS
    from tests.gap_literals import gaps_of

    root = Path(__file__).resolve().parents[1] / "src" / "finance_context_agent"
    unknown = sorted(set(gaps_of(str(root))) - set(GAP_KINDS))
    assert unknown == [], f"вид gap без записи в coverage.GAP_KINDS: {unknown}"


def test_the_registry_classes_are_known():
    from finance_context_agent.coverage import GAP_KINDS

    assert set(GAP_KINDS.values()) == {
        "operation", "period", "sheet", "part", "subject", "none"
    }


def test_a_whole_subject_gap_explains_every_requirement_of_its_part():
    for gap in ("row_empty", "missing_input:cfads", "metric_failed:icr", "trace:not_found"):
        assert _gaps("Какая доля сегмента Альфа от итога", [READ], gaps=[gap]) == []
        assert _gaps("Выручка сегмента Альфа за 2023", [READ], gaps=[gap]) == []


def test_a_gap_of_another_requirement_does_not_explain():
    assert _gaps("Выручка сегмента Альфа за 2023", [READ], gaps=["operation_zero_base"]) == [
        "plan_unmet:1:period"
    ]
    assert _gaps("Какая доля сегмента Альфа от итога", [READ], gaps=["period_absent:2023"]) == [
        "plan_unmet:1:operation"
    ]
    assert _gaps("Какая доля сегмента Альфа от итога", [READ], gaps=["gap_nobody_knows"]) == [
        "plan_unmet:1:operation"
    ]


async def test_a_turn_in_progress_without_a_plan_says_so_in_the_log(caplog):
    caplog.set_level(logging.INFO, logger="finance_context_agent")
    model = (
        ScriptedModel()
        .push_tools([{"name": "read_cells", "arguments": {"row_keys": ["a"], "periods": ["2023"]}}])
        .push_text("Выручка Альфа: 125.")
    )
    graph = _graph(_book(), model)

    from finance_context_agent.turn import new_turn_input, run_config

    first = new_turn_input("Покажи выручку Альфа", "job-1")
    first["plan"] = None
    first["turn_messages"] = [{"role": "user", "content": "x"}]
    await graph.ainvoke(first, run_config("t-plan"), durability="sync")
    assert "plan missing reason=turn_in_progress coverage=skipped" in caplog.text


# --- результат ищется в шаге своей части ---


def test_only_the_change_computed_leaves_the_share_unmet():
    question = "На сколько выросла выручка Гамма и какая доля от итога"
    steps = [NARROWED, tool_step("calculate", operation="change", operands=["Гамма"])]
    assert _gaps(question, steps) == ["plan_unmet:1:operation"]


def test_every_asked_operation_computed_is_met():
    question = "На сколько выросла выручка Гамма и какая доля от итога"
    steps = [NARROWED, tool_step("calculate", operation="change,share")]
    assert _gaps(question, steps) == []


def test_the_second_metric_with_the_whole_series_is_a_period_unmet_of_its_part():
    question = "Покажи Омега и Сигма за 2016"
    plan = TurnPlan.build(question).add_parts(metrics=["sigma"])
    steps = [
        metric_step("omega", ["2016"], asked_period=True),
        metric_step("sigma", ["2015", "2016", "2017"]),
    ]
    assert _gaps(question, steps, plan=plan) == ["plan_unmet:sigma:period"]


def test_both_metrics_narrowed_are_met():
    question = "Покажи Омега и Сигма за 2016"
    plan = TurnPlan.build(question).add_parts(metrics=["sigma"])
    steps = [
        metric_step("omega", ["2016"], asked_period=True),
        metric_step("sigma", ["2016"], asked_period=True),
    ]
    assert _gaps(question, steps, plan=plan) == []


def test_a_calculation_of_another_part_does_not_confirm_the_operation():
    question = "Покажи Омега и долю Сигма"
    plan = TurnPlan.build(question).add_parts(
        metrics=["sigma"], slots={"sigma": {"operation": ["share"]}}
    )
    steps = [
        metric_step("omega", ["2016"]),
        metric_step("sigma", ["2016"]),
        tool_step("calculate", operation="share", operands=["omega"]),
    ]
    assert _gaps(question, steps, plan=plan) == ["plan_unmet:sigma:operation"]
    steps[2] = tool_step("calculate", operation="share", operands=["sigma", "omega"])
    assert _gaps(question, steps, plan=plan) == []


@pytest.mark.parametrize("actual", ["2025", "2028", "2029"])
def test_part_period_is_proved_by_its_own_observations(actual):
    question = "Альфа за 2025, Бета за 2028"
    plan = TurnPlan.build(question).add_parts(
        rows=["Бета"], slots={"first": {"period": ["2025"]}, "row:Бета": {"period": ["2028"]}},
    )
    steps = [
        tool_step("read_cells", part="Альфа", asked_period=True),
        tool_step("read_cells", part="Бета", asked_period=True),
    ]
    evidence = [{"label": "Альфа", "period_id": "2025"}, {"label": "Бета", "period_id": actual}]
    assert _gaps(question, steps, evidence, plan=plan) == (
        [] if actual == "2028" else ["plan_unmet:Бета:period"]
    )


@pytest.mark.parametrize("label", ["Синтетическая подпись", "Закрытый сегмент"])
def test_coverage_warning_uses_a_part_number_without_the_label(label, caplog):
    question = f"Покажи Альфа и {label}"
    plan = TurnPlan.build(question).add_parts(rows=[label])
    assert _gaps(question, [READ], plan=plan) == [f"plan_unmet:{label}:part"]
    assert "plan unmet part=2 what=part" in caplog.text
    assert label not in caplog.text


def test_an_operation_word_inside_a_section_title_of_the_read_rows_is_not_a_requirement():
    question = "Что в разделе Темп роста выручки?"
    evidence = [{"label": "Альфа-линия", "section": "Темп роста выручки"}]
    assert _gaps(question, [READ], evidence) == []
    assert _gaps(question, [READ], [{"label": "Альфа-линия", "section": "Итого"}]) == [
        "plan_unmet:1:operation"
    ]


def test_the_plan_of_an_old_checkpoint_is_read_and_kept():
    old = {"operations": ["share"], "periods": False, "sheets": [], "parts": []}
    plan = TurnPlan.from_state(old)
    assert plan is not None and plan.operations == ["share"]
    assert plan_gaps(
        old, question="Доля Альфа от итога", steps=[READ], evidence=[], gaps=[]
    ) == ["plan_unmet:1:operation"]
    assert TurnPlan.from_state("junk") is None


def test_the_state_form_of_the_plan_round_trips():
    plan = TurnPlan.build("Покажи Омега и Сигма за 2016").add_parts(
        metrics=["sigma"], slots={"sigma": {"period": ["2015"]}}
    )
    plan.route_operation = "share"
    again = TurnPlan.from_state(plan.to_state())
    assert again == plan


@pytest.mark.parametrize(
    ("requested", "actual", "gaps"),
    [
        (["2028Q1", "2028Q3"], ["2028Q1"], ["plan_unmet:Техника:period"]),
        (["2028Q1"], ["2028Q2"], ["plan_unmet:Техника:period"]),
        (["2028-04"], ["2028-04", "2028-05"], ["plan_unmet:Техника:period"]),
        (["2028Q1", "2028Q3"], ["2028Q3", "2028Q1"], []),
        (["2028-04"], ["2028-04", "2028-04"], []),
        (["2028Q1", "2029"], ["2028Q2"], ["plan_unmet:Техника:period"]),
        (["2028Q1", "2029"], ["2028Q1", "2029"], []),
        (["2028Q1", "2028"], ["2028Q1"], ["plan_unmet:Техника:period"]),
        (["2028-04-30"], ["2028-04"], []),
        (["2028-04-15"], ["2028-04"], ["plan_unmet:Техника:period"]),
        (["2028Q1", "2029-2030"], ["2028Q2"], ["plan_unmet:Техника:period"]),
        (["2028Q1", "2029-2030"], ["2028Q1", "2029", "2030"], []),
    ],
)
def test_a_resolved_part_must_supply_all_and_only_its_formal_periods(requested, actual, gaps):
    question = "Склад и Техника"
    plan = TurnPlan.build(question).add_parts(
        rows=["Техника"], slots={"row:Техника": {"period": requested}}
    )
    steps = [
        tool_step("read_cells", part="Склад", asked_period=True),
        tool_step("read_cells", part="Техника", asked_period=True),
    ]
    evidence = [
        {"label": "Склад", "period_id": "2027Q4"},
        *({"label": "Техника", "period_id": period} for period in actual),
    ]
    assert _gaps(question, steps, evidence, plan=plan) == gaps


def test_calendar_contract_does_not_accept_an_invalid_date_key():
    from finance_context_agent.coverage import _exact_calendar_slot

    assert _exact_calendar_slot("2028-02-29") == "2028-02-29"
    assert _exact_calendar_slot("2028-02-31") == ""
    assert _exact_calendar_slot("2028-13") == ""


def test_a_read_attempt_without_observations_cannot_prove_its_period():
    question = "Склад и Техника"
    plan = TurnPlan.build(question).add_parts(
        rows=["Техника"], slots={"row:Техника": {"period": ["2028Q1"]}}
    )
    steps = [tool_step("read_cells", part="Техника", asked_period=True, periods=["2028Q1"])]
    assert "plan_unmet:Техника:period" in _gaps(question, steps, plan=plan)


async def test_two_requested_rows_cannot_be_substituted_by_a_cross_product():
    from finance_context_agent.clients.ranker import Choice
    from finance_context_agent.settings import Settings
    from tests.fakes import FakeRanker
    from tests.test_operations import VALUES, _book, _obs, _row

    class Ranker(FakeRanker):
        async def choose(self, question, criteria, *args, **kwargs):
            if set(criteria) == set(VALUES):
                return Choice("values", VALUES)
            return await super().choose(question, criteria, *args, **kwargs)

    ranker = Ranker().push("books", {"books": 0.9, "other": 0.05})
    parser = _book(
        [_row("p", "Расходы склада"), _row("q", "Спецодежда")],
        {
            "p": _obs("p", [("2023", "150"), ("2024", "160")]),
            "q": _obs("q", [("2023", "230"), ("2024", "240")]),
        },
    )
    snap = await _turn(
        _graph(parser, ScriptedModel(), ranker, Settings(_env_file=None)),
        "Расходы склада за 2023, а спецодежда за 2024",
    )
    actual = {(item["row_key"], item["period_id"]) for item in snap.values["citations"]}
    assert actual == {("p", "2023"), ("q", "2024")}
    assert snap.values["satisfactory"]


@pytest.mark.parametrize(
    ("kind", "operands", "expected_gap"),
    [
        ("diff", ["2024Q1", "2024Q2"], False),
        ("diff", ["2024Q2", "2024Q1"], True),
        ("ratio", ["2024Q1", "2024Q2"], True),
    ],
)
def test_typed_model_calc_proves_the_requested_operator_and_operand_order(
    kind, operands, expected_gap,
):
    question = "Разница запасов 2024Q1 и 2024Q2"
    evidence = [
        {"row_key": "stocks", "label": "Запасы", "period_id": period}
        for period in ("2024Q1", "2024Q2")
    ]
    calc = tool_step("calculate", ok=True, operation=kind, operands=["Запасы", "Запасы"])
    calc["operation_inputs"] = [
        {"row_key": "stocks", "label": "Запасы", "period_id": period}
        for period in operands
    ]
    assert ("plan_unmet:1:operation" in _gaps(question, [NARROWED, calc], evidence)) is expected_gap


@pytest.mark.parametrize(
    ("expr", "answer", "satisfactory"),
    [("(a-b)*1000", "-12000", True), ("(b-a)*1000", "12000", False), ("a+b", "46", False)],
)
async def test_chat_calculator_only_credits_the_requested_difference(expr, answer, satisfactory):
    parser = FakeParser()
    parser.axes = [
        {"id": "quarters", "periods": [{"period_key": p} for p in ("2024Q1", "2024Q2")]}
    ]
    parser.observations[("job-1", "stock")] = [
        observation("stock", "2024Q1", "17", "C5", label="Запасы"),
        observation("stock", "2024Q2", "29", "D5", label="Запасы"),
    ]
    model = (
        ScriptedModel()
        .push_tools([{
            "name": "read_cells",
            "arguments": {"row_keys": ["stock"], "periods": ["2024Q1", "2024Q2"]},
        }])
        .push_tools([{
            "name": "calculate",
            "arguments": {
                "expression": expr,
                "bindings": {
                    "a": {"row_key": "stock", "period_id": "2024Q1"},
                    "b": {"row_key": "stock", "period_id": "2024Q2"},
                },
            },
        }])
        .push_text(f"Запасы: 2024Q1 — 17, 2024Q2 — 29. Получилось {answer}.")
    )
    snap = await _turn(_graph(parser, model), "Разница запасов 2024Q1 и 2024Q2")
    assert any(step.get("name") == "calculate" for step in snap.values["steps"])
    assert ("plan_unmet:1:operation" not in snap.values["gaps"]) is satisfactory
    assert snap.values["satisfactory"] is satisfactory, snap.values["gaps"]
