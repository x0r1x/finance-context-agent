"""План хода и покрытие плана (docs/architecture.md §5, «Покрытие плана»).

``check`` сверяет числа и источники, но не знает, что ответ должен был содержать: требование,
которое маршрут потерял без gap, он не видит. Поэтому в начале хода строится план (что спрошено:
операция, период, лист, вторые части), он лежит в состоянии хода, а в ``check`` каждое требование
получает один из двух исходов: подтверждённый результат (шаг пути с признаком) или названную
причину (gap). Нет ни того, ни другого — gap ``plan_unmet:<часть>:<что>``, и ``satisfactory``
становится false сам (``citations.satisfactory_of``).

Что считается результатом (по полям шагов, как ``path_result.numbers_mode``):
- операция — удавшийся шаг ``calculate`` с полем ``operation`` (вид); расчёт модели вида не
  называет и операцию не закрывает; операция, привязанная к части, сверяется по шагам части;
- период — шаг чтения значений с ``asked_period`` (путь отобрал названные периоды) и годы
  значений этой части, среди которых есть названный её слотом (или вопросом целиком);
- лист — наблюдения с известным листом: каждый названный лист покрыт, чужих листов нет;
- вторая часть — шаг показателя с числами или наблюдения с её подписью.

Требования операции, периода и листа проверяются, только когда ответ собран чтением значений
(``read_cells`` или показатель) и без трассы и сравнения: у тех путей свои требования и свои gap.
Доказанное отсутствие («за этот период значения нет», ``period_absent``, ``row_empty``) остаётся
gap со своим текстом: он и есть названная причина, ``plan_unmet`` к нему не добавляется.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Iterable
from dataclasses import dataclass, field
from datetime import date, timedelta
from typing import Any

from finance_context_agent.anchors import period_phrases
from finance_context_agent.operations import (
    OP_CHANGE,
    OP_DIFF,
    OP_RATIO,
    STEPPED_OPERATIONS,
    detect_operations,
)
from finance_context_agent.parts import FIRST_PART, operator_text
from finance_context_agent.path_result import NUMBERS_FACTS
from finance_context_agent.period_ask import period_question
from finance_context_agent.periods import (
    PERIOD_TOKEN,
    calendar_years_in_question,
    period_mentions,
    period_spans,
)
from finance_context_agent.routing import SLOT_OPERATION, SLOT_PERIOD
from finance_context_agent.select import book_key
from finance_context_agent.sheets import quoted_sheets

logger = logging.getLogger(__name__)

PLAN_UNMET = "plan_unmet"
# Что требование плана: имя в gap ``plan_unmet:<часть>:<что>``.
WHAT_OPERATION = "operation"
WHAT_PERIOD = "period"
WHAT_SHEET = "sheet"
WHAT_PART = "part"
# Часть вопроса без собственного предмета: требования всего вопроса.
MAIN_PART = "1"
PART_METRIC = "metric"
PART_ROW = "row"

# Реестр видов gap: каждый вид (имя до «:»), который код выдаёт, отнесён к требованию плана или
# помечен «не про требование». Новый вид без записи роняет ``tests/test_plan_coverage.py``
# (тест собирает литералы gap из ``src``): классификация обязательна.
SUBJECT = "subject"  # предмет целиком: объясняет все требования своей части
NOT_REQUIREMENT = "none"  # цитата, единицы, служебные и не-gap литералы: ничего не объясняет


def _kinds(group: str, names: str) -> dict[str, str]:
    return dict.fromkeys(names.split(), group)


GAP_KINDS: dict[str, str] = {
    "period_axis_unavailable": WHAT_PERIOD,
    **_kinds(WHAT_OPERATION, """
        operation_negative_base operation_no_common_period operation_not_computed
        operation_points_unit compare_points_unit
        operation_operands_missing operation_periods operation_subjects
        row_window_inputs_incompatible row_year_duration_unconfirmed
        row_year_compound_unresolved coefficient_variant_unresolved coefficient_series_unproven
        operation_units_differ row_units_unproven metric_units_unproven
        operation_value_missing operation_zero_base operation_periods_cut operation_steps
        operation_first_condition operation_first_unverified operation_base_unclear
        operation_roles_unverified operation_kind_unconfirmed aggregate_operation_unresolved"""),
    **_kinds(WHAT_PERIOD, """
        period_absent period_conflict period_all period_anchor_none period_axes_none
        period_axes_unavailable
        period_exclusion_not_applied period_form_unrecognized period_month_absent
        period_offset_out_of_axis period_offset_truncated period_quarter_absent
        period_range_invalid period_reference_empty period_reference_unresolved
        period_year_absent period_year_missing row_period_miss row_period_absent
        period_century_unresolved condition_periods_missing period_quarter_count_invalid
        row_window_axes_unavailable row_window_incomplete row_truncated
        aggregate_periods_missing aggregate_window_incomplete no_period"""),
    **_kinds(
        WHAT_SHEET,
        "sheet_absent row_sheet_miss scenario_sheet_absent named_source_without_value "
        "named_source_unchecked",
    ),
    **_kinds(WHAT_PART, """
        then_unanswered metrics_not_shown rows_not_shown metrics_unclear metric_unchosen
        metric_unavailable metric_declined declined part_book_unsupported_mode
        part_slot_ambiguous part_time_budget row_place_unanswered second_not_taken rows_read_failed
        rows_catalog_failed compare_rows"""),
    **_kinds(SUBJECT, """
        row_empty row_value_uncached aggregate_source_unconfirmed
        row_window_candidates row_window_unconfirmed row_window_read_failed
        row_window_value_absent row_window_not_numeric
        input_value_missing input_value_ambiguous input_values_incomplete
        row_not_found row_choice_capacity row_candidates_empty row_candidates_unconfirmed
        row_absent row_needs_input row_places choice
        row_place_missing row_formula_missing row_aspect_unmet row_role_unconfirmed
        row_observation_missing row_fallback metric_failed metric_needs_input missing_input
        not_computed recompute_failed recompute_pending recompute_unchecked
        apply_failed apply_pending
        decision_refused fas_pending fas_rate_limited fas_book_busy fas_unavailable
        fas_error fas_bad_response fas_shape_rejected
        unsupported_builder_shape why_trace_pending why_trace_failed why_findings_pending
        why_findings_failed why_influence why_period_without_trace missing_trace_cells trace
        trace_chain trace_incomplete link_absent link_metric link_unresolved link_unverified
        report_not_ready not_found not_owner not_ready book_building
        not_loaded no_book no_cells no_payload
        brief_failed book_unavailable book_not_in_registry
        compare_failed compare_blocked input_absent
        aggregate_empty aggregate_extremum_missing aggregate_not_computed
        aggregate_not_for_aspect aggregate_rows_missing aspect_empty condition_ambiguous
        condition_direction condition_empty condition_threshold_axes condition_threshold_book
        condition_threshold_book_empty condition_threshold_book_many
        condition_threshold_book_unavailable condition_threshold_invalid
        condition_threshold_missing condition_threshold_unit"""),
    **_kinds(NOT_REQUIREMENT, """
        analysis_start_pending analysis_result_pending book_build fas_load pending_other_parts
        pending_result_missing fallback_failed
        pending_result_other_book pending_result_unavailable period_anchor_failed
        fas_pending_expired fas_retry_after_shared_load
        period_anchor_unavailable period_retry result_reference_missing
        result_requires_other_book result_unavailable retryable_http
        citation number precedent scale cell compare_sides units_unchecked empty_answer
        row_sources_unconfirmed row_formula_unconfirmed why_input_unconfirmed
        no_contribution_ranking what_if_unsupported ranking_rows_unsupported
        why_variant_ambiguous why_variant_skipped metric_definitions_unavailable findings_stale
        bad_response unknown_mode older_record
        decision_in_progress decision_key_expired decision_lease_lost requested_rows
        decision_reservation_changed decision_reconciliation_released decision_reconciled
        decision_reconcile
        answer_generic_refusal scope_unresolved clm_unavailable
        metric_kind metric_or_input period_anchor row_aspect row_choice row_phrase row_verify
        plan_unmet ask catalog error gaps inputs label metric reason subject row_key needs_input
        compare already_done as_change binding_conflict book_list books_off cached_metric_count
        chosen_by_user concept_pick decision duplicate_book many_rows many_variants menu_exhausted
        metric_chosen metric_turn no_audit no_kind not_a_choice not_applicable not_written
        observation open_book other_axis path_single_option period_ask period_reference
        precedents recorded_pending same_book same_metric same_period single_option
        skipped_not_two_periods supersede_required translated_labels translated_section
        user_id_too_long value_and_cells value_and_formula why
        model_unavailable answer_incomplete timeout claim direction truncated not_in_book part
        no_plan unfinished unanswered wrong_question contradiction known_error absence
        reversed_link counter_question review_skipped count swapped variant"""),
}


def _explained(part: str, what: str, gaps: list[str]) -> bool:
    """У требования есть свой gap: по виду (``GAP_KINDS``); «предмет целиком» объясняет любое
    требование основной части, а требование части с ключом — если ключ назван в gap или его нет."""
    for gap in gaps:
        kind, _, payload = str(gap).partition(":")
        group = GAP_KINDS.get(kind)
        if kind == "part_slot_ambiguous" and payload == "prior_context" and what == WHAT_OPERATION:
            return True
        if group == what:
            return True
        if group == SUBJECT and (part == MAIN_PART or not payload or part in payload):
            return True
    return False


_NOTE_WORDS = {
    WHAT_OPERATION: "названная операция",
    WHAT_PERIOD: "названный период",
    WHAT_SHEET: "названный лист",
    WHAT_PART: "часть вопроса",
}


@dataclass
class PartPlan:
    """Часть вопроса: предмет и её собственные требования.

    ``kind`` пуст у основной части (её предмет — всё, что не названо вторыми частями), у остальных
    ``metric`` или ``row`` и ``key`` — ключ показателя или подпись строки. ``operations`` и
    ``period``: ``None`` — требования вопроса целиком (общие, пока слоты частей не развели их,
    ``parts.bind_parts``), иначе свои.
    """

    kind: str = ""
    key: str = ""
    operations: list[str] | None = None
    period: bool | None = None
    # Периоды слота части («за 2028»): по ним сверяются фактические периоды её значений.
    periods: list[str] = field(default_factory=list)

    @property
    def ident(self) -> str:
        return self.key if self.kind else MAIN_PART

    def owns(self, step: dict[str, Any], extras: set[str]) -> bool:
        """Шаг относится к этой части: по ссылке ``part`` шага. Шаг без ссылки — основной части."""
        ref = book_key(str(step.get("part") or ""))
        if not self.kind:
            return not ref or ref not in extras
        return ref == book_key(self.key)


@dataclass
class TurnPlan:
    """План хода: одна структура для частей вопроса, их требований и вида операции роутера.

    Строится один раз за ход (``build``), в начале; роутер дописывает вторые части
    (``add_parts``), вид операции CLM кладётся в ``route_operation``. Читают его ``check``
    (``plan_gaps``) и продолжение диалога. ``to_state``/``from_state`` — вид в состоянии хода;
    старый чекпоинт (``operations``, ``periods``, ``sheets``, ``parts`` из пар ``kind``/``key``)
    читается как есть.
    """

    operations: list[str] = field(default_factory=list)
    period: bool = False
    sheets: list[str] = field(default_factory=list)
    parts: list[PartPlan] = field(default_factory=list)
    # Обязательства роутера уже известны до входа в путь, даже если туда не дойдёт отчёт.
    planned_parts: list[dict[str, Any]] = field(default_factory=list)
    # Собственные слоты основной части (слоты роутера под ключом её показателя); пусто — общие.
    main: PartPlan = field(default_factory=PartPlan)
    route_operation: str = ""
    # Вопрос, который ход исполнял, если он достроен из контекста прошлого хода
    # (``prior_context.continue_question``); пусто — вопрос человека как есть.
    question: str = ""
    # Слоты, взятые из прошлого хода (``prior_context.Continuation.carried``): ответ их называет.
    carried: dict[str, list[str]] = field(default_factory=dict)

    @classmethod
    def build(cls, question: str, labels: Iterable[str] = ()) -> TurnPlan:
        """План по вопросу: операции, период, листы. Слова ищутся вне подписей предметов."""
        labels = list(labels)
        return cls(
            operations=_stepped(question, labels),
            period=_names_period(question, labels),
            sheets=quoted_sheets(question),
        )

    def adopt(self, other: TurnPlan) -> None:
        """Заменить требования вопроса требованиями ``other``; вид операции роутера остаётся."""
        self.operations, self.period = other.operations, other.period
        self.sheets, self.parts, self.main = other.sheets, other.parts, other.main
        self.planned_parts = list(other.planned_parts)

    def add_parts(
        self,
        *,
        metrics: Iterable[str] = (),
        rows: Iterable[str] = (),
        slots: dict[str, dict[str, list[str]]] | None = None,
        first: str = "",
    ) -> TurnPlan:
        """Вторые части: показатели и строки, названные роутером сверх первой.

        ``slots`` — слоты частей (``MetricRest.slots``): операция и период части, развёденные
        ``bind_parts``, становятся её требованиями; нет слота — требования вопроса целиком.
        ``first`` — ключ первого показателя: его слоты (или слоты ``FIRST_PART``, если первый
        показатель ждёт меню) — собственные требования основной части.
        """
        slots = slots or {}
        main_slots = {**(slots.get(FIRST_PART) or {}), **(slots.get(first) or {} if first else {})}
        if main_slots:
            self.main = _part_of(PartPlan(), main_slots)
        fresh = [(PART_METRIC, str(k), str(k)) for k in metrics if k]
        fresh += [(PART_ROW, str(k), f"row:{k}") for k in rows if k]
        seen = {(part.kind, part.key) for part in self.parts}
        for kind, key, slot_id in fresh:
            if (kind, key) in seen:
                continue
            seen.add((kind, key))
            self.parts.append(_part_of(PartPlan(kind, key), slots.get(slot_id) or {}))
            self.planned_parts.append(_routed_part(self.parts[-1]))
        return self

    def main_part(self) -> PartPlan:
        """Основная часть с требованиями: свои слоты, а если операции развели по другим частям и
        у неё своей нет, ей операции не остаётся («Покажи Альфу и долю Беты» — доля у Беты)."""
        main = self.main
        if main.operations is None and any(part.operations is not None for part in self.parts):
            return PartPlan(operations=[], period=main.period, periods=main.periods)
        return main

    @staticmethod
    def resolved_items(
        part: str, subject: str, aspects: Iterable[str], periods: Iterable[str],
        operation: str = "",
    ) -> list[PlanItem]:
        """Ключи периода даёт путь после разрешения оси, не новая интерпретация вопроса."""
        return [
            PlanItem(part, subject, aspect, period, operation)
            for period in dict.fromkeys(periods) for aspect in aspects if period
        ]

    def ops_of(self, part: PartPlan) -> list[str]:
        return self.operations if part.operations is None else part.operations

    def period_of(self, part: PartPlan) -> bool:
        return self.period if part.period is None else part.period

    def to_state(self) -> dict[str, Any]:
        parts = []
        for part in self.parts:
            item: dict[str, Any] = {"kind": part.kind, "key": part.key}
            if part.operations is not None:
                item["operations"] = part.operations
            if part.period is not None:
                item["period"] = part.period
            if part.periods:
                item["periods"] = part.periods
            parts.append(item)
        state: dict[str, Any] = {
            "operations": self.operations,
            "periods": self.period,
            "sheets": self.sheets,
            "parts": parts,
        }
        main = self.main
        if main.operations is not None or main.period is not None or main.periods:
            state["main"] = {"operations": main.operations, "period": main.period,
                             "periods": main.periods}
        if self.route_operation:
            state["route_operation"] = self.route_operation
        if self.question:
            state["question"] = self.question
        if self.carried:
            state["carried"] = self.carried
        return state

    @classmethod
    def from_state(cls, state: Any) -> TurnPlan | None:
        """План из состояния хода; не словарь (``None``, мусор) — плана нет."""
        if isinstance(state, TurnPlan):
            return state
        if not isinstance(state, dict) or not state:
            return None
        parts = [
            PartPlan(
                str(item.get("kind") or ""),
                str(item.get("key") or ""),
                operations=item.get("operations"),
                period=item.get("period"),
                periods=[str(p) for p in item.get("periods") or []],
            )
            for item in state.get("parts") or []
            if isinstance(item, dict)
        ]
        raw_main = state.get("main") if isinstance(state.get("main"), dict) else {}
        main = PartPlan(
            operations=raw_main.get("operations"),
            period=raw_main.get("period"),
            periods=[str(p) for p in raw_main.get("periods") or []],
        )
        return cls(
            operations=[str(item) for item in state.get("operations") or []],
            period=bool(state.get("periods")),
            sheets=[str(item) for item in state.get("sheets") or []],
            parts=parts,
            planned_parts=[_routed_part(part) for part in parts],
            main=main,
            route_operation=str(state.get("route_operation") or ""),
            question=str(state.get("question") or ""),
            carried=carried_of(state.get("carried")),
        )


def carried_of(raw: Any) -> dict[str, list[str]]:
    """Слоты из прошлого хода из состояния; не словарь (старый чекпоинт, мусор) — пусто."""
    if raw in (None, {}):
        return {}
    if not isinstance(raw, dict):
        logger.warning("plan carried dropped reason=not_dict type=%s", type(raw).__name__)
        return {}
    found: dict[str, list[str]] = {}
    for slot, values in raw.items():
        if not isinstance(values, list):
            # Слот из прошлого хода пропал бы из ответа молча: «ложное продолжает» не молчит.
            logger.warning("plan carried dropped reason=not_list slot=%s", slot)
            continue
        found[str(slot)] = [str(item) for item in values]
    return found


def _part_of(part: PartPlan, own: dict[str, list[str]]) -> PartPlan:
    """Требования части из её слотов роутера: нет слота — остаются общими (``None``)."""
    if SLOT_OPERATION in own:
        part.operations = [v for v in own[SLOT_OPERATION] if v in STEPPED_OPERATIONS]
    if SLOT_PERIOD in own:
        part.period = bool(own[SLOT_PERIOD])
        part.periods = [str(v) for v in own[SLOT_PERIOD]]
    return part


def _stepped(question: str, labels: Iterable[str]) -> list[str]:
    """Операции вопроса, которые путь обязан посчитать шагом (``operations.STEPPED_OPERATIONS``)."""
    found = detect_operations(operator_text(question, labels))
    return [kind for kind in found if kind in STEPPED_OPERATIONS]


def _names_period(question: str, labels: Iterable[str]) -> bool:
    text = period_question(question, labels)
    return bool(calendar_years_in_question(text) or period_phrases(text))


def _is_read(step: dict[str, Any]) -> bool:
    """Шаг читал значения: ``read_cells`` или показатель с числами."""
    if step.get("kind") == "tool":
        return step.get("name") == "read_cells"
    return step.get("kind") == "metric" and step.get("numbers") == NUMBERS_FACTS


def _foreign(step: dict[str, Any]) -> bool:
    """Шаг трассы или сравнения: у этих путей свои требования и свои gap."""
    return step.get("kind") == "compare" or bool(step.get("direction"))


def _row_labels(evidence: list[dict[str, Any]]) -> list[str]:
    return [str(item.get("label") or "") for item in evidence if isinstance(item, dict)]


def _row_sections(evidence: list[dict[str, Any]]) -> list[str]:
    return [str(item.get("section") or "") for item in evidence if isinstance(item, dict)]


def _observation_sheet(item: dict[str, Any]) -> str:
    source = item.get("source") if isinstance(item.get("source"), dict) else {}
    return str(item.get("sheet") or source.get("sheet") or "")


def _is_calculation(step: dict[str, Any]) -> bool:
    return step.get("kind") == "tool" and step.get("name") == "calculate"


def _op_met(kind: str, done: set[str]) -> bool:
    """Операция посчитана: вид в списке шага; «разность» одной строки считается изменением."""
    return kind in done or (kind == OP_DIFF and OP_CHANGE in done)


def _calc_touches(step: dict[str, Any], part: PartPlan, extras: set[str]) -> bool:
    """Расчёт относится к части: по операндам шага; шаг модели без операндов — ко всем."""
    operands = [book_key(str(item)) for item in step.get("operands") or []]
    if not operands:
        return True
    if part.kind:
        return book_key(part.key) in operands
    return any(item not in extras for item in operands)


def _model_operands_prove_scope(
    step: dict[str, Any], part: PartPlan, question: str, known: list[str],
    evidence: list[dict[str, Any]],
) -> bool:
    inputs = step.get("operation_inputs")
    if inputs is None:
        return True  # Deterministic paths have their own operation validation.
    if not isinstance(inputs, list) or not all(isinstance(item, dict) for item in inputs):
        return False

    def key(item: dict[str, Any]) -> tuple[str, str]:
        period = str(item.get("period_id") or "")
        return str(item.get("row_key") or ""), _exact_calendar_slot(period) or period

    pairs = [key(item) for item in inputs]
    observed = {key(item) for item in evidence if isinstance(item, dict)}
    if not pairs or any(not row or (row, period) not in observed for row, period in pairs):
        logger.info("plan operation unproved reason=operand_not_observed")
        return False
    asked = part.periods or [
        value for value, _, _ in period_spans(period_question(question, known))
    ]
    expected = list(dict.fromkeys(_exact_calendar_slot(value) for value in asked))
    if expected and all(expected) and not set(expected) <= {period for _, period in pairs}:
        logger.info("plan operation unproved reason=operand_period_mismatch")
        return False
    if (
        step.get("operation") in {OP_DIFF, OP_RATIO} and len(expected) == 2
        and all(expected) and len({row for row, _ in pairs}) == 1
        and [period for _, period in pairs] != expected
    ):
        logger.info("plan operation unproved reason=operand_order_mismatch")
        return False
    return True


def plan_gaps(
    plan: TurnPlan | dict[str, Any] | None,
    *,
    question: str,
    steps: list[dict[str, Any]],
    evidence: list[dict[str, Any]],
    gaps: list[str],
    labels: Iterable[str] = (),
    shown_labels: Iterable[str] = (),
) -> list[str]:
    """Требования плана без результата и без названной причины: ``plan_unmet:<часть>:<что>``.

    Требование со своим gap (``GAP_KINDS``) названо и ``plan_unmet`` не получает; посторонний gap
    (цитата, единицы) его не объясняет. Результат части ищется среди шагов этой части (поле
    ``part`` шага), а не среди всех шагов хода.
    """
    plan = TurnPlan.from_state(plan)
    if plan is None:
        logger.info("plan coverage skipped reason=no_plan")
        return []
    plain = [step for step in steps if isinstance(step, dict)]
    # Подписи, которые ответ прочитал (строки и разделы): слово операции внутри подписи не операция.
    known = [*labels, *shown_labels, *_row_labels(evidence), *_row_sections(evidence)]
    unmet: list[tuple[str, str]] = []
    reads = any(_is_read(step) for step in plain) and not any(_foreign(s) for s in plain)
    extras = {book_key(part.key) for part in plan.parts}
    # Если путь не дал даже шага чтения, известная операция всё равно обязательна.
    missing_work = not plain and not evidence and bool(plan.operations or plan.route_operation)
    if reads or missing_work:
        unmet += _query_unmet(plan, question, known, plain, evidence, extras)
    if missing_work and plan.route_operation:
        unmet = list(dict.fromkeys([*unmet, (MAIN_PART, WHAT_OPERATION)]))
    unmet += _parts_unmet(plan, plain, evidence)
    count = 1 + len(plan.parts)
    open_ = [(part, what) for part, what in unmet if not _explained(part, what, gaps)]
    logger.info(
        "plan coverage parts=%d unmet=%d explained=%d", count, len(unmet), len(unmet) - len(open_)
    )
    found = [f"{PLAN_UNMET}:{part}:{what}" for part, what in open_]
    # В лог — номер части (основная первая), не подпись: подпись из вопроса в лог не идёт.
    numbers = {part.ident: str(index) for index, part in enumerate(plan.parts, start=2)}
    for part, what in open_:
        logger.warning("plan unmet part=%s what=%s", numbers.get(part, MAIN_PART), what)
    return found


_YEAR_TEXT = re.compile(r"(?<!\d)(?:19|20)\d{2}(?!\d)")


def _years_of(texts: Iterable[Any]) -> set[str]:
    return {year for text in texts for year in _YEAR_TEXT.findall(str(text or ""))}


def _belongs(item: dict[str, Any], part: PartPlan, extras: set[str]) -> bool:
    """Наблюдение относится к части: строка части — по подписи; основная — всё, что не подпись
    другой части. Показатель по наблюдениям не узнать: его периоды лежат в шагах."""
    label = book_key(str(item.get("label") or ""))
    if part.kind == PART_ROW:
        return label == book_key(part.key)
    return not part.kind and label not in extras


def _exact_calendar_slot(raw: Any) -> str:
    """Ключ одиночного периода, не списка и не якоря."""
    text = str(raw or "").strip()
    if not PERIOD_TOKEN.fullmatch(text):
        mentions = period_mentions(text)
        if len(mentions) != 1:
            return ""
        item = mentions[0]
        if (item.start, item.end) != (0, len(text)):
            return ""
        if item.kind not in {"year", "quarter", "month"}:
            return ""
        text = item.key
    canonical = text.upper().replace("-Q", "Q")
    if "-" in canonical:
        # PERIOD_TOKEN лексический: диапазон месяца и день проверяет календарь.
        iso_day = f"{canonical}-01" if len(canonical) == 7 else canonical
        try:
            date.fromisoformat(iso_day)
        except ValueError:
            logger.info("plan period key rejected reason=invalid_calendar_date")
            return ""
    return canonical


def _period_missed(
    expected: set[str],
    part: PartPlan,
    owned: list[dict[str, Any]],
    evidence: list[dict[str, Any]],
    extras: set[str],
) -> bool:
    """Сверяем точные слоты отдельно от общей оси, разрешённой только до года."""
    observed = [
        item.get("period_id")
        for item in evidence
        if isinstance(item, dict) and _belongs(item, part, extras)
    ]
    step_periods = [p for step in owned for p in step.get("periods") or []]
    exact = {_exact_calendar_slot(value) for value in part.periods}
    has_unresolved = "" in exact
    exact.discard("")
    if any(len(key) > 4 for key in exact):
        # Шаги могут назвать период, который нельзя подтвердить результатом. Для строк
        # сначала проверяем непосредственно наблюдения; у метрики ключи несёт сам шаг.
        result_steps = [step for step in owned if step.get("kind") == "metric"]
        actual = observed if observed else [
            period for step in result_steps for period in step.get("periods") or []
        ]
        seen_keys = {_exact_calendar_slot(value) for value in actual}
        # На месячной оси к концу месяца отсылает ключ месяца, не отдельного дня.
        # Если подтверждён именно день, оставляем его, а не превращаем всю дневную ось в месяц.
        for key in list(exact - seen_keys):
            if len(key) == 10 and key[:7] in seen_keys:
                day = date.fromisoformat(key)
                if (day + timedelta(days=1)).month != day.month:
                    exact.remove(key)
                    exact.add(key[:7])
        if not has_unresolved:
            return exact != seen_keys
        # Неразрешённый диапазон не должен отменять уже известный точный слот.
        if not exact <= seen_keys:
            return True
    if not expected:
        return False
    seen = _years_of([*step_periods, *observed])
    return bool(seen) and not expected & seen


def _query_unmet(
    plan: TurnPlan,
    question: str,
    known: list[str],
    steps: list[dict[str, Any]],
    evidence: list[dict[str, Any]],
    extras: set[str],
) -> list[tuple[str, str]]:
    unmet: list[tuple[str, str]] = []
    # План строился по подписям, известным в начале хода; прочитанные подписи его сужают.
    narrowed = STEPPED_OPERATIONS.intersection(detect_operations(
        operator_text(question, known, confirmed_labels=_row_labels(evidence)),
    ))
    period_named = _names_period(question, known)
    parts = [plan.main_part(), *plan.parts]
    # Общие годы вопроса сверяются, только если ни у одной части нет своих периодов.
    shared = (
        set()
        if any(part.periods for part in parts)
        else {item["year"] for item in calendar_years_in_question(period_question(question, known))}
    )
    for part in parts:
        # Расчёт закрывает операцию только после проверки вида и операндов.
        calcs = [
            step
            for step in steps
            if _is_calculation(step)
            and step.get("ok") is not False
            and _calc_touches(step, part, extras)
            and _model_operands_prove_scope(step, part, question, known, evidence)
        ]
        done = {
            kind for step in calcs for kind in str(step.get("operation") or "").split(",") if kind
        }
        wanted = plan.ops_of(part)
        if part.operations is None:
            wanted = [kind for kind in wanted if kind in narrowed]
        if wanted and not all(_op_met(kind, done) for kind in wanted):
            unmet.append((part.ident, WHAT_OPERATION))
        if plan.period_of(part) and (part.period is not None or period_named):
            owned = [step for step in steps if _is_read(step) and part.owns(step, extras)]
            # Часть без своих шагов чтения названа в ``_parts_unmet``; основная — требует шаг.
            if (owned or not part.kind) and (
                not any(step.get("asked_period") for step in owned)
                or _period_missed(_years_of(part.periods) or shared, part, owned, evidence, extras)
            ):
                unmet.append((part.ident, WHAT_PERIOD))
    wanted_sheets = {book_key(name) for name in plan.sheets}
    if wanted_sheets:
        sheets = {
            book_key(sheet)
            for item in evidence
            if isinstance(item, dict) and (sheet := _observation_sheet(item))
        }
        # Каждый названный лист покрыт своими значениями, и чужих листов среди них нет.
        if not sheets <= wanted_sheets or not wanted_sheets <= sheets:
            unmet.append((MAIN_PART, WHAT_SHEET))
    return unmet


def _parts_unmet(
    plan: TurnPlan, steps: list[dict[str, Any]], evidence: list[dict[str, Any]]
) -> list[tuple[str, str]]:
    labels = {book_key(label) for label in _row_labels(evidence) if label}
    done = {
        str(step.get("metric"))
        for step in steps
        if step.get("kind") == "metric" and step.get("numbers") == NUMBERS_FACTS
    }
    unmet = []
    for part in plan.parts:
        if part.kind == PART_METRIC:
            confirmed = part.key in done
        else:
            confirmed = book_key(part.key) in labels
        if not confirmed:
            unmet.append((part.key, WHAT_PART))
    return unmet


def plan_note(found: list[str]) -> str:
    """Строка ответа о требованиях без результата: что не подтверждено, без текста вопроса."""
    words = []
    for gap in found:
        part, what = gap.split(":", 1)[1].rsplit(":", 1)
        word = _NOTE_WORDS.get(what, what)
        words.append(word if part == MAIN_PART else f"{word} ({part})")
    return "Не всё из спрошенного подтверждено ответом: " + "; ".join(words) + "."


# --- Пункты, которые путь объявил и отчитался из своего результата --------------------------

@dataclass(frozen=True)
class PlanItem:
    part: str
    subject: str
    aspect: str
    period: str = ""
    operation: str = ""

    def key(self) -> list[str]:
        """Списки и строки можно хранить в чекпоинте графа."""
        return [self.part, self.subject, self.aspect, self.period, self.operation]


def filled(item: PlanItem, value: Any, citation: Any) -> dict[str, Any]:
    return {"item": item.key(), "value": value, "citation": citation}


def explained(item: PlanItem, gap: str) -> dict[str, Any]:
    return {"item": item.key(), "gap": gap}


def item_gaps(items: Iterable[PlanItem], reports: Iterable[dict[str, Any]]) -> list[str]:
    resolved = {
        tuple(report["item"]) for report in reports
        if report.get("gap") or (
            report.get("value") not in (None, "") and report.get("citation")
        )
    }
    gaps = []
    for item in dict.fromkeys(items):
        if tuple(item.key()) in resolved:
            continue
        aspect = item.operation or item.aspect
        logger.warning("plan unmet what=%s period=%s", aspect, item.period or "-")
        gaps.append(f"{PLAN_UNMET}:{item.part}:{aspect}:{item.period or '-'}")
    return list(dict.fromkeys(gaps))


# Эти пути ещё не объявляют точные пункты до чтения; сохраняем старую проверку.
LEGACY_PLAN_PATHS = frozenset({"trace", "why", "compare", "scalar", "early", "unclassified"})


def require(items: Iterable[PlanItem], path: str) -> list[dict[str, Any]]:
    return [{"item": item.key(), "path": path} for item in items]


def refine_periods(
    required: list[dict[str, Any]], path: str, part: str, subject: str, periods: Iterable[str],
) -> None:
    """Уточняем только открытую ось; точные требования уже нельзя отбросить."""
    resolved = list(dict.fromkeys(period for period in periods if period))
    if not resolved:
        return
    for entry in list(required):
        a_part, a_subject, aspect, period, operation = entry["item"]
        if (entry["path"], a_part, a_subject, period) == (path, part, subject, "*"):
            required.remove(entry)
            required.extend(require(
                TurnPlan.resolved_items(part, subject, [aspect], resolved, operation), path,
            ))


def _matches(expected: tuple[str, ...], report: tuple[str, ...]) -> bool:
    return all(key == "*" or key == actual for key, actual in zip(expected, report, strict=True))


def _closes(report: dict[str, Any]) -> bool:
    if gap := report.get("gap"):
        kind = str(gap).partition(":")[0]
        _, _, aspect, _, operation = report["item"]
        if kind == "unconfirmed":
            # Таблица FAS явно называет значение того же периода неподтверждённым.
            return aspect == "value"
        if kind in {"input_value_missing", "input_value_ambiguous", "input_values_incomplete"}:
            return aspect == "input_values"
        if kind == "row_formula_missing":
            return aspect in {"formula", "input_values"}
        group = GAP_KINDS.get(kind)
        if group == WHAT_OPERATION:
            # Расчёт может явно назвать пустую исходную ячейку этого же ряда и периода.
            return bool(operation) or (aspect == "value" and kind == "operation_value_missing")
        return group in {SUBJECT, WHAT_PERIOD, WHAT_PART, WHAT_SHEET}
    return bool(report.get("value") not in (None, "") and report.get("citation"))


def check_items(
    required: Iterable[dict[str, Any]], entries: Iterable[dict[str, Any]],
) -> list[str]:
    """Отчёт не создаёт требований; лишние пункты полезны, но не закрывают соседние."""
    required = list(required)
    requirements = [entry for entry in required if entry["path"] not in LEGACY_PLAN_PATHS]
    by_key: dict[tuple[str, ...], list[dict[str, Any]]] = {}
    for entry in entries:
        key = tuple(entry["item"])
        by_key.setdefault(key, []).append(entry)
    resolved: set[tuple[str, ...]] = set()
    seen: set[tuple[str, ...]] = set()
    expected_exact = {tuple(entry["item"]) for entry in requirements}
    floating = [key for key in expected_exact if "*" in key]
    for key, reports in by_key.items():
        matches = [item for item in floating if _matches(item, key)]
        if key in expected_exact:
            matches.append(key)
        if not matches and any(_closes(report) for report in reports):
            logger.info("plan item extra what=%s period=%s", key[2], key[3])
        if any(_closes(report) for report in reports):
            seen.update(matches)
            resolved.update(matches)
    for path in dict.fromkeys(entry["path"] for entry in requirements):
        own = {tuple(entry["item"]) for entry in requirements if entry["path"] == path}
        if own and own.isdisjoint(seen):
            logger.warning("plan items missing path=%s parts=%d", path,
                           len({(key[0], key[1]) for key in own}))
    for path in dict.fromkeys(entry["path"] for entry in required):
        if path in LEGACY_PLAN_PATHS:
            logger.info("plan item legacy path=%s", path)
    gaps: list[str] = []
    for entry in requirements:
        key = tuple(entry["item"])
        if key in resolved:
            continue
        part, _, aspect, period, operation = key
        what = operation or aspect
        logger.warning("plan unmet what=%s period=%s", what, period)
        gaps.append(f"{PLAN_UNMET}:{part}:{what}:{period}")
    return list(dict.fromkeys(gaps))


def _routed_part(part: PartPlan) -> dict[str, Any]:
    metric = part.kind == PART_METRIC
    item = PlanItem(part.ident, "*", "value" if metric else "*", "*")
    return {"item": item.key(), "path": "metric" if metric else "row"}


def ensure_part_requirements(plan: TurnPlan, reply: dict[str, Any]) -> None:
    """Часть роутера обязательна, даже если исполнитель вообще пропустил её."""
    required = list(reply.get("plan_required") or [])
    active = {entry["item"][0] for entry in required if entry["path"] not in LEGACY_PLAN_PATHS}
    gaps = list(reply.get("gaps") or [])
    reports = list(reply.get("plan_items") or [])
    declared = plan.planned_parts or [_routed_part(part) for part in plan.parts]
    # The whole compound turn intentionally pauses before reading when a slot is unbound.
    pause = next(
        (gap for gap in gaps if gap.startswith("part_slot_ambiguous:")), None
    ) if not reply.get("steps") and not reply.get("evidence") else None
    for entry in declared:
        item = PlanItem(*entry["item"])
        if item.part in active:
            continue
        required.append(entry)
        if pause:
            reports.append(explained(item, pause))
            continue
        # Старые пути ещё возвращают именованные отказы без отдельного отчёта.
        for gap in gaps:
            kind, _, scope = gap.partition(":")
            if GAP_KINDS.get(kind) not in (WHAT_PART, SUBJECT):
                continue
            if item.part not in {slot.strip() for slot in re.split(r"[,|:]", scope)}:
                continue
            reports.append(explained(item, gap))
            break
    reply["plan_required"], reply["plan_items"] = required, reports


def verify_answer_plan(
    plan: dict[str, Any] | None,
    *,
    required: list[dict[str, Any]],
    reports: list[dict[str, Any]],
    question: str,
    steps: list[dict[str, Any]],
    evidence: list[dict[str, Any]],
    gaps: list[str],
    labels: Iterable[str],
    shown_labels: Iterable[str],
) -> tuple[list[str], list[str]]:
    """Одна точка проверки: точные отчёты плюс совместимость неперенесённых требований."""
    if not required:
        logger.info("plan required empty reason=no_recognized_items")
    missing = check_items(required, reports)
    legacy = plan_gaps(
        plan, question=question, steps=steps, evidence=evidence, gaps=[*gaps, *missing],
        labels=labels, shown_labels=shown_labels,
    )
    notes = ["Часть запрошенных данных не удалось подтвердить."] if missing else []
    if legacy:
        notes.append(plan_note(legacy))
    return [*missing, *legacy], notes
