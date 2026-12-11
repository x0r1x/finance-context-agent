"""Операция над подтверждёнными значениями прошлого хода: любые строки, листы, периоды, единицы.

Книги синтетические (тыс. USD, листы «План» и «Факт», два периода одной строки). Продолжение
считает ``operations.operation_outcome`` над ячейками прошлого ответа, а не читает книгу заново.
"""

from __future__ import annotations

from decimal import Decimal
from typing import Any

import pytest

from finance_context_agent.settings import Settings
from finance_context_agent.turn import new_turn_input, run_config
from tests.fakes import FakeParser, FakeRanker, ScriptedModel, catalog_row, observation
from tests.test_graph import _graph, _turn
from tests.test_prior_turn import _follow as _follow_answer
from tests.test_router import BOOKS

_QUESTION = "Выручка региона за 2025?"


def _book(entries: list[tuple[str, str, str, str, str, str]]) -> FakeParser:
    """``(ключ строки, лист, период, значение, ячейка, шкала)``; валюта USD, подпись одна."""
    parser = FakeParser()
    parser.axes = [{"id": "forecast", "periods": [{"period_key": "2024"}, {"period_key": "2025"}]}]
    for key, sheet, period, value, cell, scale in entries:
        if not any(r["row_key"] == key for r in parser.rows.get("job-1", [])):
            parser.rows.setdefault("job-1", []).append(
                catalog_row(key, "Выручка региона", sheet=sheet, kind="fact")
            )
        factor = {"unit": 1, "k": 1_000, "m": 1_000_000}[scale]
        item = observation(
            key, period, value, cell, scale=scale, scale_factor=factor,
            normalized=str(Decimal(value) * factor), label="Выручка региона",
        )
        item["unit"].update({"currency": "USD", "kind": "money"})
        item["source"]["sheet"] = sheet
        item["sheet"] = sheet
        parser.observations.setdefault(("job-1", key), []).append(item)
    return parser


async def _follow(
    parser: FakeParser, first: str, follow: str, plan: dict[str, str] | None = None
) -> Any:
    """Ход и его продолжение; ``plan`` — верный план ролей от CLM по листам операндов."""
    ranker = FakeRanker().push_plan(plan) if plan else None
    graph = _graph(parser, ScriptedModel().push_text("Обычный ответ."), ranker=ranker)
    one = await _turn(graph, first)
    assert one.values["satisfactory"], one.values["gaps"]
    return await _turn(graph, follow)


async def test_two_sheets_in_thousands_of_usd_give_the_difference_in_the_asked_order() -> None:
    parser = _book([
        ("plan", "План", "2025", "120", "B2", "k"),
        ("fact", "Факт", "2025", "150", "C2", "k"),
    ])
    snap = await _follow(
        parser, _QUESTION, "Насколько факт выше плана?",
        {"Выручка региона|Факт": "compared", "Выручка региона|План": "base"},
    )
    assert snap.values["satisfactory"], snap.values["gaps"]
    assert "30" in snap.values["draft"] and "тыс. USD" in snap.values["draft"]
    assert {c["cell"] for c in snap.values["citations"]} == {"B2", "C2"}


async def test_the_share_of_one_sheet_in_the_other_is_the_same_operation_outcome() -> None:
    parser = _book([
        ("plan", "План", "2025", "200", "B2", "k"),
        ("fact", "Факт", "2025", "150", "C2", "k"),
    ])
    snap = await _follow(
        parser, _QUESTION, "А доля факта от плана?",
        {"Выручка региона|Факт": "compared", "Выручка региона|План": "base"},
    )
    assert "75" in snap.values["draft"] and "%" in snap.values["draft"]
    assert snap.values["satisfactory"], snap.values["gaps"]


async def test_two_periods_of_one_row_give_percent_and_ratio() -> None:
    parser = _book([
        ("rev", "Факт", "2024", "100", "B2", "k"),
        ("rev", "Факт", "2025", "150", "C2", "k"),
    ])
    first = "Выручка региона за 2024 и 2025?"
    percent = await _follow(parser, first, "А в процентах?")
    assert "50" in percent.values["draft"] and "%" in percent.values["draft"]
    ratio = await _follow(_book([
        ("rev", "Факт", "2024", "100", "B2", "k"),
        ("rev", "Факт", "2025", "150", "C2", "k"),
    ]), first, "Во сколько раз?")
    assert "1.5" in ratio.values["draft"]


async def test_different_scales_of_the_two_values_name_a_gap_and_no_number() -> None:
    parser = _book([
        ("plan", "План", "2025", "120", "B2", "k"),
        ("fact", "Факт", "2025", "2", "C2", "m"),
    ])
    snap = await _follow(
        parser, _QUESTION, "Насколько факт выше плана?",
        {"Выручка региона|Факт": "compared", "Выручка региона|План": "base"},
    )
    assert "operation_units_differ" in snap.values["gaps"]
    assert snap.values["satisfactory"] is False
    assert "в разных единицах" in snap.values["draft"]


@pytest.mark.parametrize(
    "follow",
    ["Насколько факт выше плана в другой книге?", "Насколько факт выше плана за 2024?"],
)
async def test_a_question_with_more_than_the_operation_is_not_from_the_values(
    follow: str,
) -> None:
    parser = _book([
        ("plan", "План", "2025", "120", "B2", "k"),
        ("fact", "Факт", "2025", "150", "C2", "k"),
    ])
    snap = await _follow(parser, _QUESTION, follow)
    assert "на 30 тыс. USD" not in snap.values["draft"]


@pytest.mark.parametrize(("asked", "operation"), [
    ("Насколько факт выше плана?", "diff"),
    ("А доля факта от плана?", "share"),
])
async def test_after_the_operation_the_context_keeps_the_subjects_and_new_operation(
    asked, operation,
) -> None:
    parser = _book([
        ("plan", "План", "2025", "120", "B2", "k"),
        ("fact", "Факт", "2025", "150", "C2", "k"),
    ])
    snap = await _follow(
        parser, _QUESTION, asked,
        {"Выручка региона|Факт": "compared", "Выручка региона|План": "base"},
    )
    kept = snap.values["prior_context"]["confirmed"]
    assert "Выручка региона" in kept["question"]
    assert {s["key"] for s in kept["subjects"]} == {"Выручка региона"}
    assert kept["periods"] == ["2025"]
    assert kept["operations"] == [operation]


@pytest.mark.parametrize("asked", ["Доля плана от факта?", "Доля факта от бюджета?"])
async def test_an_unconfirmed_scenario_is_not_an_operand(asked) -> None:
    parser = _book([
        ("forecast", "Прогноз", "2025", "150", "B2", "k"),
        ("budget", "Бюджет", "2025", "200", "C2", "k"),
    ])
    snap = await _follow(parser, _QUESTION, asked)
    assert not any(step.get("subjects") for step in snap.values["steps"])


@pytest.mark.parametrize("probability", [0.01, 0.9])
async def test_calculating_confirmed_values_requires_a_positive_follow(probability) -> None:
    parser = _book([
        ("plan", "План", "2025", "200", "B2", "k"),
        ("fact", "Факт", "2025", "150", "C2", "k"),
    ])
    source = _graph(parser, ScriptedModel())
    first = await _turn(source, _QUESTION)
    ranker = FakeRanker().push("books", BOOKS).push_answers(_follow_answer(probability))
    if probability < 0.5:
        ranker.push_route("other")
    else:
        ranker.push_plan({"Выручка региона|Факт": "compared", "Выручка региона|План": "base"})
    graph = _graph(
        parser, ScriptedModel().push_text("Обычный ответ."), ranker=ranker,
        settings=Settings(_env_file=None, router_enabled=True),
    )
    config = run_config("follow-values")
    await graph.ainvoke(
        {
            **new_turn_input("А доля факта от плана?", "job-1"),
            "messages": first.values["messages"],
            "prior_context": first.values["prior_context"],
        },
        config, durability="sync",
    )
    snap = await graph.aget_state(config)
    assert any(step.get("subjects") for step in snap.values["steps"]) == (probability > 0.5)
    assert ("75%" in snap.values["draft"]) == (probability > 0.5)


@pytest.mark.parametrize(("verdict", "expected_gap"), [
    ("yes", ""),
    ("no", "operation_base_unclear"),
    ("unclear", "operation_base_unclear"),
    ("error", "clm_unavailable:reference_roles"),
    ("budget", "operation_base_unclear"),
])
async def test_live_graph_never_calculates_with_unverified_followup_roles(
    verdict: str, expected_gap: str,
) -> None:
    parser = _book([
        ("plan", "План", "2025", "200", "B2", "k"),
        ("fact", "Факт", "2025", "150", "C2", "k"),
    ])
    first = await _turn(_graph(parser, ScriptedModel()), _QUESTION)
    ranker = FakeRanker().push_plan(
        {"Выручка региона|Факт": "compared", "Выручка региона|План": "base"},
    )
    if verdict == "error":
        ranker.fail()
    elif verdict != "budget":
        ranker.push_answers({"0": (verdict, {verdict: 0.99}), "1": ("yes", {"yes": 0.99})})
    settings = Settings(
        _env_file=None, reference_crosscheck_enabled=True,
        lock_ttl_sec=270 if verdict == "budget" else 900,
    )
    graph = _graph(parser, ScriptedModel(), ranker=ranker, settings=settings)
    config = run_config("crosscheck-follow-values")
    await graph.ainvoke(
        {
            **new_turn_input("Посчитай их долю", "job-1"),
            "messages": first.values["messages"],
            "prior_context": first.values["prior_context"],
        },
        config, durability="sync",
    )
    snap = await graph.aget_state(config)
    if verdict == "yes":
        assert "75" in snap.values["draft"] and "%" in snap.values["draft"]
        assert snap.values["satisfactory"]
    else:
        assert expected_gap in snap.values["gaps"]
        assert not snap.values["satisfactory"]
        assert "75" not in snap.values["draft"]
        assert not any(step.get("subjects") for step in snap.values["steps"])
