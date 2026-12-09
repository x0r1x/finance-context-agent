"""Классы находок silent-failure-hunter по пачке «Периоды»: слово-оператор из подписи (13),
тихий откат к «показать весь ряд» (14), остальное (2, 6, 7, 9–11, 16–19).

Оси — реальные ответы парсера (``tests/fixtures/axes``), подписи — из каталогов книг
(``.tmp/eval_catalog3.json``: DebtLens, Halyard, Meridian, Solar, escrow_214).
"""

from __future__ import annotations

import logging
from typing import Any

import pytest

from finance_context_agent.anchors import apply_offset, build_anchors, period_phrases
from finance_context_agent.parts import blank_spans, operator_text
from finance_context_agent.period_ask import plan_ask
from tests import test_metric_turn as metric
from tests.axes import axis_of, real_axes
from tests.fakes import FakeFas, FakeParser, FakeRanker

# --- A. Слово-оператор ищется вне подписей предметов ---


def test_blank_spans_keeps_offsets() -> None:
    text = "ab cdef gh"
    assert blank_spans(text, [(3, 7)]) == "ab      gh"
    assert len(blank_spans(text, [(0, 2), (8, 10)])) == len(text)
    assert blank_spans(text, []) == text


REAL_LABELS = [
    "Minimum DSCR", "Maximum LTV", "Minimum cash", "DSCR P50 minimum",
    "Sum of PV of UFCF", "Average capex investment date", "Total Revenue",
]


@pytest.mark.parametrize("label", REAL_LABELS)
def test_an_aggregate_word_inside_a_label_is_not_an_aggregate(label: str) -> None:
    assert plan_ask(f"Покажи {label} за 2027", labels=[label]).aggregates == []


def test_the_same_word_outside_the_label_still_counts() -> None:
    assert plan_ask("Минимальный Minimum cash", labels=["Minimum cash"]).aggregates == ["min"]
    assert plan_ask("Средний DSCR за 2027", labels=["DSCR"]).aggregates == ["avg"]
    assert plan_ask("Сумма кредита в 2027", labels=["Сумма кредита"]).aggregates == []


def test_a_file_name_is_not_a_source_of_operator_words() -> None:
    text = operator_text("Выручка по Max_plan.xlsx в 2027", [])
    assert "max" not in text.casefold() and "выручка" in text
    assert period_phrases("DSCR по first_year.xlsx") == []


def test_period_words_inside_a_label_are_not_a_period_phrase() -> None:
    labels = ["Начало строительства"]
    assert period_phrases(operator_text("Начало строительства сколько дней", labels)) == []
    assert period_phrases(operator_text("DSCR в начале строительства", labels)) != []


def test_a_which_year_question_without_an_extremum_word_is_named() -> None:
    assert plan_ask("В каком году больше всего DSCR?").aggregates == ["argmax"]
    assert plan_ask("В каком году меньше всего DSCR?").aggregates == ["argmin"]
    plan = plan_ask("В каком году DSCR?")
    assert plan.gaps == ["aggregate_extremum_missing"] and "экстремум не посчитан" in plan.reply
    # событие периода и условие — не вопрос об экстремуме
    assert plan_ask("В каком году начало погашения?").gaps == []
    assert plan_ask("В каком году DSCR ниже 1,2?").gaps == []


# --- графовые пути: подпись показателя и строки ---

DEFINITION = "Minimum DSCR"
YEARS = {"2026": 1.5, "2027": 1.05, "2028": 1.31}


def _fas(values: dict[str, Any], definition: str = DEFINITION) -> FakeFas:
    fas = FakeFas().add_metric("dscr", definition).add_metric("icr", "Покрытие процентов")
    ratios, citations = [], []
    for index, (period, value) in enumerate(values.items(), start=1):
        cell = f"Outputs!X{index}"
        ratios.append(metric._ratio(period, value, cell_ids=[cell]))
        citations.append(metric._citation(cell, "10", period))
    fas.analyses["dscr"] = metric._analysis(ratios, citations=citations)
    return fas


def _parser(axes: list[dict[str, Any]] | None = None) -> FakeParser:
    parser = FakeParser()
    parser.axes = axes or []
    return parser


async def _ask(question: str, *, axes=None, anchor=None, values=None, definition=DEFINITION):
    ranker = metric._ranker()
    if anchor is not None:
        ranker.push_answers(anchor)
    graph = metric._graph(_fas(values or YEARS, definition), ranker, parser=_parser(axes))
    return await metric._turn(graph, question), ranker


async def test_a_metric_label_with_minimum_is_not_a_minimum_request() -> None:
    snap, _ = await _ask("Покажи Minimum DSCR за 2027")
    text = snap.values["draft"]
    assert "| 2027 |" in text and "Посчитано" not in text and "минимум —" not in text


async def test_a_real_aggregate_word_next_to_the_label_is_counted() -> None:
    snap, _ = await _ask("Какой минимальный Minimum DSCR?")
    assert "минимум — 1.05" in snap.values["draft"]


# --- B. Названный период не разрешился: свой текст, gap и лог, а не «весь ряд» ---


def _pick(axes: list[dict[str, Any]], anchor_id: str, p: float = 0.9) -> dict[str, Any]:
    ids = [a.id for a in build_anchors(axes)]
    key = f"a{ids.index(anchor_id) + 1}"
    return {"anchor": (key, {key: p, "none": 0.05})}


NONE = {"anchor": ("none", {"none": 0.9, "a1": 0.05})}


@pytest.mark.parametrize("question", ["DSCR в год начала погашения", "DSCR в октябре"])
async def test_a_book_without_axes_says_so_instead_of_showing_everything(question, caplog) -> None:
    caplog.set_level(logging.INFO, logger="finance_context_agent")
    snap, ranker = await _ask(question, axes=real_axes("halyard"))
    text = snap.values["draft"]
    assert "нет разметки периодов" in text and "|" not in text
    assert snap.values["gaps"] == ["period_axes_none"]
    assert all("anchor" not in c.get("questions", {}) for c in ranker.calls)
    assert any("period scope none reason=no_axes" in r.getMessage() for r in caplog.records)


async def test_a_book_without_axes_still_answers_a_year_named_in_words() -> None:
    snap, _ = await _ask("DSCR за 2027", axes=real_axes("halyard"))
    assert "| 2027 |" in snap.values["draft"] and snap.values["gaps"] == []


async def test_a_month_absent_from_the_monthly_axis_is_named() -> None:
    axes = real_axes("monthly")
    values = {"2027-10": 1.2, "2027-11": 1.3}
    snap, _ = await _ask("DSCR в октябре 2031", axes=axes, values=values)
    assert "В ряду нет месяца" in snap.values["draft"] and "|" not in snap.values["draft"]
    assert snap.values["gaps"] == ["period_month_absent:октябрь 2031"]
    snap, _ = await _ask("DSCR в октябре 2027", axes=axes, values=values)
    assert "| 2027-10 |" in snap.values["draft"] and "2027-11" not in snap.values["draft"]


async def test_a_week_is_a_period_word_and_the_clm_may_find_no_point() -> None:
    snap, _ = await _ask("DSCR на третьей неделе", axes=real_axes("monthly"), anchor=NONE)
    assert "В книге не нашёл, какой период назван" in snap.values["draft"]
    assert snap.values["gaps"][0].startswith("period_anchor_none:")


async def test_last_ten_years_on_six_says_how_many_are_in_the_row(caplog) -> None:
    caplog.set_level(logging.INFO, logger="finance_context_agent")
    axes = axis_of("meridian", "DCF!r4")
    values = {str(y): 1.0 + (y - 2025) / 10 for y in range(2025, 2031)}
    snap, _ = await _ask(
        "DSCR за последние 10 лет", axes=axes, values=values, anchor=_pick(axes, "axis_last")
    )
    text = snap.values["draft"]
    assert "в ряду только 6 периодов из названных 10" in text.casefold()
    assert "| 2025 |" in text and "| 2030 |" in text
    assert snap.values["gaps"] == ["period_offset_truncated:последние 10 лет"]
    assert any("period offset truncated" in r.getMessage() for r in caplog.records)


async def test_the_first_ten_years_on_six_say_the_same() -> None:
    axes = axis_of("meridian", "DCF!r4")
    values = {str(y): 1.0 for y in range(2025, 2031)}
    snap, _ = await _ask(
        "DSCR за первые 10 лет", axes=axes, values=values, anchor=_pick(axes, "axis_first")
    )
    assert "в ряду только 6 периодов из названных 10" in snap.values["draft"].casefold()


def test_a_count_from_the_last_point_is_cut_by_the_axis() -> None:
    from finance_context_agent.anchors import parse_offset

    keys = [str(y) for y in range(2025, 2031)]
    last = {a.id: a for a in build_anchors(axis_of("meridian", "DCF!r4"))}["axis_last"]
    assert apply_offset(last, keys, parse_offset("за 5 лет")) == ["2030"]


def test_the_points_of_the_second_axis_are_not_lost() -> None:
    axes = real_axes("meridian")
    anchors = build_anchors(axes, ["DCF!r4", "DCF!r22"])
    labels = [a.label for a in anchors]
    assert "первый период ряда: 2025" in labels and "первый период ряда: Y1" in labels
    assert len({a.id for a in anchors}) == len(anchors)
    assert apply_offset(anchors[0], ["2025"], None) == ["2025"]


def test_flag_all_is_exactly_the_flagged_periods() -> None:
    axes = [{"id": "a", "periods": [
        {"period_key": f"Y{n}", "flags": {"x": n in (2, 3, 6)}} for n in range(1, 8)]}]
    anchor = {a.id: a for a in build_anchors(axes)}["flag_all:x"]
    from finance_context_agent.anchors import anchor_keys

    assert anchor_keys(anchor, axes) == ["Y2", "Y3", "Y6"]


def test_a_real_book_with_many_flags_keeps_the_ends_and_starts_under_the_cap(caplog) -> None:
    caplog.set_level(logging.WARNING, logger="finance_context_agent")
    anchors = build_anchors(real_axes("rvi"))
    ids = {a.id for a in anchors}
    assert len(anchors) == 25 and {"axis_first", "axis_last", "axis_all"} <= ids
    assert "flag_first:construction end flag" in ids
    assert any("options_cut" in r.getMessage() for r in caplog.records)


# --- C. Бюджет: инструмент read_cells и оси за ход ---


async def test_read_cells_clm_choices_are_capped_and_the_rest_is_named(caplog) -> None:
    from finance_context_agent.anchors import choose_anchor
    from finance_context_agent.clients.ranker import Margins
    from finance_context_agent.clients.registry import MemoryBookRegistry, owner_key
    from finance_context_agent.settings import Settings
    from finance_context_agent.tools import READ_PHRASES_LIMIT, run_tool

    caplog.set_level(logging.WARNING, logger="finance_context_agent")
    parser = FakeParser()
    parser.axes = real_axes("packt")
    ranker = FakeRanker()
    for _ in range(READ_PHRASES_LIMIT):
        ranker.push_answers({"anchor": ("none", {"none": 0.9, "a1": 0.05})})
    margins = Margins(pick_floor=0.55, pick_gap=0.15, menu_floor=0.25, menu_cap=8)

    async def chooser(phrase, options):
        return await choose_anchor(ranker, phrase, options, margins)

    phrases = ["первый операционный год", "конец стройки", "последний год кредита"]
    found = await run_tool(
        "read_cells", {"row_keys": ["row"], "periods": phrases}, parser=parser,
        registry=MemoryBookRegistry(), owner=owner_key("local", "local"), job_id="job-1",
        evidence=[],
        settings=Settings(_env_file=None), anchor_chooser=chooser,
    )
    assert found["result"]["unresolved_periods"] == phrases
    assert len(ranker.calls) == READ_PHRASES_LIMIT
    assert any("reason=ceiling" in r.getMessage() for r in caplog.records)
    settings = Settings(_env_file=None)
    assert settings.read_phrases_worst(READ_PHRASES_LIMIT) < settings.lock_ttl_sec


async def test_axes_are_read_once_for_several_rows_of_one_question() -> None:
    from tests.fakes import ScriptedModel, catalog_row, observation
    from tests.test_graph import _graph, _turn

    parser = FakeParser()
    parser.axes = real_axes("meridian")[:1]
    parser.rows["job-1"] = []
    for key, label in (("capex", "Capital expenditure"), ("tax", "Capital taxes")):
        row = catalog_row(key, label, kind="fact")
        row["axis_ids"] = ["DCF!r4"]
        row["disposition"] = None
        parser.rows["job-1"].append(row)
        parser.observations[("job-1", key)] = [
            observation(key, "2027", "5", f"C{key}", label=label)
        ]
    ranker = FakeRanker().push("books", {"books": 0.9, "other": 0.05})
    ranker.push("values", {"values": 0.95, "structure": 0.03, "reading": 0.02})
    graph = _graph(parser, ScriptedModel(), ranker)
    await _turn(graph, "Capital expenditure и Capital taxes за 2027")
    assert parser.axes_calls <= 1


# --- C6. Сбой чтения осей: причина своя (§7), а не одна строка на всё ---

import httpx  # noqa: E402

from finance_context_agent.clients.parser import ParserError  # noqa: E402


@pytest.mark.parametrize(
    ("error", "reason", "words"),
    [
        (ParserError(404, "not_found"), "not_found", "не нашёл эту книгу"),
        (ParserError(503, "unavailable"), "retryable_http", "временно недоступен"),
        (ParserError(422, "invalid"), "error", "ответил ошибкой"),
        (httpx.ReadTimeout("slow"), "timeout", "не ответил вовремя"),
        (httpx.ConnectError("down"), "down", "недоступен"),
        (ValueError("bad json"), "bad_response", "не разобрать"),
    ],
)
async def test_an_axes_failure_names_its_own_reason(error, reason, words, caplog) -> None:
    caplog.set_level(logging.WARNING, logger="finance_context_agent")
    parser = _parser(real_axes("packt"))
    parser.axes_error = error
    graph = metric._graph(_fas(YEARS), metric._ranker(), parser=parser)
    snap = await metric._turn(graph, "DSCR в первый год эксплуатации")
    assert words in snap.values["draft"]
    assert snap.values["gaps"] == [f"period_axes_unavailable:{reason}"]
    assert any(
        f"period scope axes failed reason={reason}" in r.getMessage() for r in caplog.records
    )


async def test_the_clm_error_and_the_missing_clm_have_different_texts() -> None:
    from finance_context_agent.period_ask import _anchor_reply

    failed = _anchor_reply("конец стройки", "failed", ())
    missing = _anchor_reply("конец стройки", "unavailable", ())
    assert failed.reply != missing.reply
    assert failed.gaps == ["period_anchor_failed:конец стройки"]
    assert missing.gaps == ["period_anchor_unavailable:конец стройки"]


async def test_a_broken_clm_contract_is_not_swallowed() -> None:
    from finance_context_agent.anchors import choose_anchor
    from finance_context_agent.clients.ranker import Margins

    class Broken:
        async def choose_many(self, state, questions):
            return {}  # ответа на вопрос «anchor» нет: ошибка контракта, а не сбой модели

    margins = Margins(pick_floor=0.55, pick_gap=0.15, menu_floor=0.25, menu_cap=8)
    with pytest.raises(KeyError):
        await choose_anchor(Broken(), "конец стройки", build_anchors(real_axes("packt")), margins)


# --- C11. Кэш выбора ---


async def test_only_a_chosen_anchor_is_cached_and_the_cache_is_bounded() -> None:
    from collections import OrderedDict

    from finance_context_agent import anchors as module
    from finance_context_agent.anchors import choose_anchor
    from finance_context_agent.clients.ranker import Margins

    margins = Margins(pick_floor=0.55, pick_gap=0.15, menu_floor=0.25, menu_cap=8)
    options = build_anchors(real_axes("packt"))
    cache: OrderedDict = OrderedDict()
    ranker = FakeRanker()
    ranker.push_answers({"anchor": ("none", {"none": 0.9, "a1": 0.05})})
    ranker.push_answers({"anchor": ("none", {"none": 0.9, "a1": 0.05})})
    await choose_anchor(ranker, "конец стройки", options, margins, cache, "clm-1")
    await choose_anchor(ranker, "конец стройки", options, margins, cache, "clm-1")
    assert len(ranker.calls) == 2 and not cache  # «никакой» не закрепляется

    ranker.push_answers({"anchor": ("a1", {"a1": 0.9, "none": 0.05})})
    ranker.push_answers({"anchor": ("a1", {"a1": 0.9, "none": 0.05})})
    await choose_anchor(ranker, "начало", options, margins, cache, "clm-1")
    await choose_anchor(ranker, "начало", options, margins, cache, "clm-1")
    assert len(ranker.calls) == 3  # второй раз из кэша
    await choose_anchor(ranker, "начало", options, margins, cache, "clm-2")
    assert len(ranker.calls) == 4  # другая модель — другой ключ

    module.CACHE_LIMIT, old = 2, module.CACHE_LIMIT
    try:
        for phrase in ("раз", "два", "три"):
            ranker.push_answers({"anchor": ("a1", {"a1": 0.9, "none": 0.05})})
            await choose_anchor(ranker, phrase, options, margins, cache, "clm-1")
        assert len(cache) == 2 and any("три" in key[1] for key in cache)
    finally:
        module.CACHE_LIMIT = old


# --- C7. Зависимые части и порог из книги ---


def _bound_parts(question: str, parts: list[tuple[str, str]]):
    from finance_context_agent.parts import ask_slot_values, bind_parts
    from finance_context_agent.routing import MetricRest, _words

    haystack = _words(question)
    hits = []
    for key, word in parts:
        start = haystack.index(word)
        hits.append((start, start + len(word), key))
    aggs, conds = ask_slot_values(question, [(s, e) for s, e, _ in hits])
    return bind_parts(
        MetricRest(more=[key for key, _ in parts[1:]]), question, parts[0][0],
        [key for key, _ in parts[1:]], [], hits, [], [], [], set(), menu_first=False,
        aggregates=aggs, conditions=conds,
    )


def test_a_condition_is_not_shared_with_a_foreign_part() -> None:
    from finance_context_agent.aggregates import detect_conditions
    from finance_context_agent.parts import part_question

    question = "В какие годы dscr ниже 1,2 и какая выручка в эти годы"
    rest = _bound_parts(question, [("dscr", "dscr"), ("выручка", "выручка")])
    assert rest.slots["dscr"]["condition"] == ["ниже 1.2"]
    assert "condition" not in rest.slots.get("выручка", {})
    assert detect_conditions(part_question(rest, "выручка", question)) == []
    own = part_question(rest, "dscr", question)
    assert [c.threshold for c in detect_conditions(own)] == ["1.2"]


def test_a_reference_to_the_same_years_is_recognised_and_resolved() -> None:
    from finance_context_agent.parts import (
        ConditionResult,
        has_period_reference,
        record_condition,
        reference_periods,
    )

    for phrase in ("выручка в эти годы", "в те же периоды", "и в них", "in the same years"):
        assert has_period_reference(phrase)
    assert not has_period_reference("выручка за 2027") and not has_period_reference("в этом году")
    messages: list = []
    text, reply, gaps = reference_periods("выручка в эти годы", messages, "revenue")
    assert reply and gaps == ["period_reference_unresolved"]
    record_condition(messages, ConditionResult("dscr", ("2027", "2029"), 5))
    text, reply, gaps = reference_periods("выручка в эти годы", messages, "revenue")
    assert not reply and "2027" in text and "2029" in text and "эти годы" not in text
    # другой ход (другой объект messages) итога не видит
    assert reference_periods("выручка в эти годы", [], "revenue")[2] == [
        "period_reference_unresolved"
    ]
    record_condition(messages, ConditionResult("dscr", (), 5))
    assert reference_periods("выручка в те же годы", messages, "revenue")[2] == [
        "period_reference_empty"
    ]


async def test_the_second_part_takes_the_years_of_the_condition(caplog) -> None:
    from tests import test_metric_row as mrow
    from tests.test_router import _ask as ask

    caplog.set_level(logging.INFO, logger="finance_context_agent")
    fas = mrow._fas()
    graph = mrow._graph(mrow._ranker("dscr"), fas)
    snap = await ask(graph, "В какие годы DSCR ниже 1,28 и какая Total Revenue в эти годы")
    text = snap.values["draft"]
    assert "dscr ниже 1.28: 2026 — 1.26" in text
    assert "| Total Revenue | 2026 | 111 |" in text and "333" not in text
    assert "Total Revenue ниже" not in text  # условие DSCR строку не проверяет
    assert any("period reference applied" in r.getMessage() for r in caplog.records)


async def test_a_condition_that_never_holds_is_said_for_the_second_part() -> None:
    from tests import test_metric_row as mrow
    from tests.test_router import _ask as ask

    graph = mrow._graph(mrow._ranker("dscr"), mrow._fas())
    snap = await ask(graph, "В какие годы DSCR ниже 1 и какая Total Revenue в эти годы")
    text = snap.values["draft"]
    assert "таких периодов нет" in text and "набор «тех же периодов» пуст" in text
    assert "period_reference_empty" in snap.values["gaps"]
    assert "111" not in text and "333" not in text


THRESHOLD_LABEL = "Порог полного покрытия"  # реальная подпись книги development_escrow_214


def _threshold_book(*rows: tuple[str, str, str | None]) -> FakeParser:
    """Книга со строками порога: ``(ключ, подпись, значение ячейки)``; значение — скаляр книги."""
    from tests.fakes import catalog_row

    parser = FakeParser()
    parser.rows[metric.JOB] = [catalog_row(key, label, kind="fact") for key, label, _v in rows]
    for row in parser.rows[metric.JOB]:
        row["axis_ids"] = []  # вводная ячейка без оси, как «Вводы» книги escrow_214
    parser.context = {"blocks": [{"rows": [
        {"row_key": key, "label": label,
         "cells": [{"role": "value", "cached_value": value}] if value is not None else []}
        for key, label, value in rows
    ]}]}
    return parser


async def _ask_with(parser: FakeParser, question: str, values=None):
    from tests.fakes import ScriptedModel

    # В каталоге книги есть строки, поэтому исход не по значениям сначала идёт в ход строки
    # (``deferred_kind``): ему нужен перевод вопроса.
    model = ScriptedModel().push_text("перевод")
    graph = metric._graph(_fas(values or {
        "2026": 1.5, "2027": 1.05, "2028": 1.31, "2029": 1.05, "2030": 2.0}, "Покрытие долга"),
        metric._ranker(), model, parser=parser)
    return await metric._turn(graph, question)


async def test_a_threshold_named_by_a_book_row_is_read_from_the_book(caplog) -> None:
    caplog.set_level(logging.INFO, logger="finance_context_agent")
    parser = _threshold_book(("thr", THRESHOLD_LABEL, "1.1"))
    snap = await _ask_with(parser, "В каких годах DSCR ниже порога полного покрытия?")
    text = snap.values["draft"]
    assert f"dscr ниже 1.1 (порог — «{THRESHOLD_LABEL}» из книги): 2027 — 1.05; 2029 — 1.05" in text
    assert snap.values["gaps"] == []
    assert any("condition threshold book scalar" in r.getMessage() for r in caplog.records)


async def test_a_threshold_row_that_is_not_found_is_asked_as_before() -> None:
    parser = _threshold_book(("thr", THRESHOLD_LABEL, "1.1"))
    snap = await _ask_with(parser, "Где DSCR выше нормы?")
    assert snap.values["gaps"] == ["condition_threshold_book"]
    assert "|" not in snap.values["draft"] and "не нашёл" in snap.values["draft"]


async def test_two_rows_for_one_threshold_description_are_asked() -> None:
    parser = _threshold_book(
        ("a", THRESHOLD_LABEL, "1.1"), ("b", THRESHOLD_LABEL, "1.2")
    )
    snap = await _ask_with(parser, "В каких годах DSCR ниже порога полного покрытия?")
    assert snap.values["gaps"] == ["condition_threshold_book_many"]
    assert "какая из них нужна" in snap.values["draft"]


async def test_a_threshold_row_without_a_value_is_named() -> None:
    parser = _threshold_book(("thr", THRESHOLD_LABEL, None))
    snap = await _ask_with(parser, "В каких годах DSCR ниже порога полного покрытия?")
    assert snap.values["gaps"] == ["condition_threshold_book_empty"]


async def test_an_unreadable_threshold_book_is_named_with_its_reason(caplog) -> None:
    caplog.set_level(logging.WARNING, logger="finance_context_agent")

    class Down(FakeParser):
        async def get_context(self, job_id):
            raise httpx.ConnectError("down")

    parser = Down()
    from tests.fakes import catalog_row

    parser.rows[metric.JOB] = [catalog_row("thr", THRESHOLD_LABEL, kind="fact")]
    parser.rows[metric.JOB][0]["axis_ids"] = []
    snap = await _ask_with(parser, "В каких годах DSCR ниже порога полного покрытия?")
    assert snap.values["gaps"] == ["condition_threshold_book_unavailable"]
    assert "недоступен" in snap.values["draft"]
    assert any("condition threshold book failed reason=down" in r.getMessage()
               for r in caplog.records)


def test_a_threshold_series_must_cover_every_checked_period() -> None:
    from finance_context_agent.aggregates import condition_outcome

    series = [("2026", "1.5"), ("2027", "1.05"), ("2028", "1.31")]
    fmt = lambda v: f"{float(v):.2f}"  # noqa: E731
    done = condition_outcome("dscr", "lt", "", series, fmt,
                             limits={"2026": "1.2", "2027": "1.2", "2028": "1.4"},
                             limit_label="Лимит")
    assert "2027 — 1.05 (порог 1.20)" in done.text and "2028 — 1.31 (порог 1.40)" in done.text
    assert done.hits == ["2027", "2028"] and done.checked == 3
    short = condition_outcome("dscr", "lt", "", series, fmt, limits={"2026": "1.2"},
                              limit_label="Лимит")
    assert short.gaps == ["condition_threshold_axes"] and "2027, 2028" in short.text


def test_a_book_threshold_costs_no_more_than_one_clm_choice() -> None:
    from finance_context_agent.parts import phrase_count
    from finance_context_agent.settings import Settings

    settings = Settings(_env_file=None)
    assert 2 * settings.parser_timeout_sec <= settings.ranker_timeout_sec
    assert phrase_count("DSCR ниже порога полного покрытия") == 1
    assert phrase_count("DSCR ниже 1,2") == 0


async def test_a_threshold_row_with_its_own_axis_is_compared_period_by_period() -> None:
    from tests.fakes import catalog_row, observation

    def book(periods: list[str]) -> FakeParser:
        parser = FakeParser()
        row = catalog_row("thr", "Covenant limit by period", kind="fact")
        row["axis_ids"] = ["forecast"]
        parser.rows[metric.JOB] = [row]
        parser.axes = [{"id": "forecast", "periods": [{"period_key": y} for y in YEARS5]}]
        parser.observations[(metric.JOB, "thr")] = [
            observation("thr", year, "1.2", f"T{index}", label="Covenant limit by period")
            for index, year in enumerate(periods, start=1)
        ]
        return parser

    snap = await _ask_with(book(YEARS5), "В каких годах DSCR ниже covenant limit by period?")
    text = snap.values["draft"]
    assert "2027 — 1.05 (порог 1.20)" in text and "2029 — 1.05 (порог 1.20)" in text
    snap = await _ask_with(
        book(["2026", "2027"]), "В каких годах DSCR ниже covenant limit by period?"
    )
    assert snap.values["gaps"] == ["condition_threshold_axes"]
    assert "не по всем периодам" in snap.values["draft"]


YEARS5 = ["2026", "2027", "2028", "2029", "2030"]


async def test_a_row_with_a_scale_names_the_units_of_the_comparison() -> None:
    from tests.fakes import ScriptedModel, catalog_row, observation
    from tests.test_graph import _graph, _turn

    parser = FakeParser()
    parser.axes = real_axes("meridian")[:1]
    row = catalog_row("capex", "Capital expenditure", kind="fact")
    row["axis_ids"] = ["DCF!r4"]
    row["disposition"] = None
    parser.rows["job-1"] = [row]
    parser.observations[("job-1", "capex")] = [
        observation("capex", "2026", "50", "C1", label="Capital expenditure", scale="k")
    ]
    ranker = FakeRanker().push("books", {"books": 0.9, "other": 0.05})
    ranker.push("values", {"values": 0.95, "structure": 0.03, "reading": 0.02})
    snap = await _turn(
        _graph(parser, ScriptedModel(), ranker), "В каких годах Capital expenditure ниже 100"
    )
    assert "Единицы значений ряда: тыс." in snap.values["draft"]


async def test_a_period_not_on_the_row_axis_names_the_row() -> None:
    from tests.fakes import ScriptedModel, catalog_row
    from tests.test_graph import _graph, _turn

    parser = FakeParser()
    parser.axes = real_axes("meridian")[:1]
    row = catalog_row("capex", "Capital expenditure", kind="fact")
    row["axis_ids"] = ["DCF!r4"]
    row["disposition"] = None
    parser.rows["job-1"] = [row]
    ranker = FakeRanker().push("books", {"books": 0.9, "other": 0.05})
    ranker.push("values", {"values": 0.95, "structure": 0.03, "reading": 0.02})
    snap = await _turn(_graph(parser, ScriptedModel(), ranker), "Capital expenditure за 2040")
    assert "row_period_miss:Capital expenditure" in snap.values["gaps"]
