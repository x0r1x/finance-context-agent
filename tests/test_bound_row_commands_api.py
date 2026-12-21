"""Сквозные проверки подтверждённой команды над календарным рядом."""
from __future__ import annotations

from decimal import Decimal

import pytest
from httpx import ASGITransport, AsyncClient

from finance_context_agent.anchors import expand_calendar_quarter_count
from finance_context_agent.app import create_app
from finance_context_agent.clients.lock import MemoryThreadLock
from finance_context_agent.clients.ranker import Choice
from finance_context_agent.clients.registry import MemoryBookRegistry, owner_key
from finance_context_agent.settings import Settings
from tests.fakes import FakeRanker, ScriptedModel, catalog_row
from tests.test_api import _payload
from tests.test_calendar_period import _book
from tests.test_graph import _graph


class _AspectRanker(FakeRanker):
    def __init__(self, selection: str):
        super().__init__()
        self.selection = selection
        self.aspects: list[set[str]] = []

    async def choose(self, state, criteria, **kwargs):
        if "values" in criteria:
            self.aspects.append(set(criteria))
            key = self.selection if self.selection in criteria else "values"
            return Choice(key, {key: 0.97})
        return await super().choose(state, criteria, **kwargs)


async def _chat(parser, ranker, router: bool, question: str):
    settings = Settings(_env_file=None, auth_disabled=True, router_enabled=router)
    llm = ScriptedModel()
    graph = _graph(parser, llm, ranker, settings)
    app = create_app(
        settings, graph=graph, lock=MemoryThreadLock(),
        registry=MemoryBookRegistry({owner_key("local", "local"): ["job-1"]}),
        parser=parser, redis=None,
    )
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://agent") as client:
        response = await client.post(
            "/v1/chat/completions", json=_payload(question, job_id="job-1"),
        )
    assert response.status_code == 200 and not llm.seen
    body = response.json()
    return body, body["choices"][0]["message"]["content"]


def _series(keys: list[str]):
    parser = _book("Ledger!r4", keys)
    grain = "quarter" if "Q" in keys[0] else "year"
    parser.axes = [{
        "id": "Ledger!r4", "sheet": "Итоги", "grain": grain,
        "periods": [{"period_key": key} for key in keys],
    }]
    return parser


def _ranker(router, answer):
    ranker = _AspectRanker(answer).push("books", {"books": 0.97, "other": 0.01})
    if router:
        ranker.push_route("row")
    return ranker


@pytest.mark.parametrize("router", [False, True])
@pytest.mark.parametrize(("keys", "question", "expected", "winner", "answer"), [
    (
        ["2022", "2023", "2024", "2025"],
        "Где Чистая прибыль была выше всего с 2022-го по 2024-й?",
        ["2022", "2023", "2024"], "2024", "range_max",
    ),
    (
        ["2023Q4", "2024Q1", "2024Q2", "2024Q3", "2024Q4"],
        "Назови квартал с наименьшей Чистая прибыль из первых двух кварталов 2024-го.",
        ["2024Q1", "2024Q2"], "2024Q1", "range_min",
    ),
    (
        ["2023Q4", "2024Q1", "2024Q2", "2024Q3", "2024Q4"],
        "Чистая прибыль: в каком из последних 2 кварталов 2024 она выше всего?",
        ["2024Q3", "2024Q4"], "2024Q4", "range_max",
    ),
])
async def test_extremum_command_is_available_for_the_exact_window(
    router, keys, question, expected, winner, answer,
):
    parser = _series(keys)
    ranker = _ranker(router, answer)
    body, answer_text = await _chat(parser, ranker, router, question)
    assert ranker.aspects and all(answer in menu for menu in ranker.aspects)
    if "Q" in keys[0]:
        expanded, valid = expand_calendar_quarter_count(question)
        assert valid and all(period in expanded for period in expected)
        assert all(period not in expanded for period in set(keys) - set(expected))
        assert not body["satisfactory"] and "не накопительный" in answer_text
        assert not parser.observation_calls and not body["citations"]
        return
    assert body["satisfactory"] is True, body
    assert {key for call in parser.observation_calls for key in call["period_ids"]} == set(expected)
    assert any("мум" in line and winner in line for line in answer_text.splitlines()), answer_text


@pytest.mark.parametrize("router", [False, True])
async def test_point_read_does_not_open_an_operation_menu(router):
    parser = _series(["2022", "2023"])
    ranker = _ranker(router, "values")
    body, answer = await _chat(parser, ranker, router, "Покажи Чистая прибыль за 2023.")
    assert body["satisfactory"] is True and "101" in answer
    assert ranker.aspects == [{"values", "structure", "reading"}]


@pytest.mark.parametrize("router", [False, True])
async def test_extremum_converts_the_output_without_losing_its_source(router):
    parser = _series(["2022", "2023", "2024"])
    for item in parser.observations[("job-1", "np")]:
        item["unit"] = {"kind": "money", "scale": "m", "currency": "RUB"}
        item["scale_factor"] = 1_000_000
        item["normalized_value"] = str(int(item["value"]) * 1_000_000)
        item["source"]["sheet"] = "Итоги"
        item["timeline"] = {"axis_id": "Ledger!r4"}
    ranker = _ranker(router, "range_max")
    body, answer = await _chat(
        parser, ranker, router, "Чистая прибыль с 2022 по 2024: где максимум? Ответ в млрд руб.",
    )
    assert body["satisfactory"] is True, body
    assert any("0.102" in line and "2024" in line and "максимум" in line
               for line in answer.splitlines())
    assert "млрд" in answer and {c["cell"].split("!")[-1] for c in body["citations"]} == {
        "A0", "A1", "A2",
    }


@pytest.mark.parametrize("router", [False, True])
@pytest.mark.parametrize("fault", [
    "absent_period", "observation_missing", "duplicate", "axis", "row", "address",
])
async def test_extremum_does_not_publish_a_result_from_an_unproved_window(router, fault):
    keys = ["2022", "2023", "2024"] if fault != "absent_period" else ["2022", "2024"]
    parser = _series(keys)
    items = parser.observations[("job-1", "np")]
    if fault == "observation_missing":
        items.pop(1)
    if fault == "duplicate":
        items[1]["period_id"] = "2024"
    if fault == "address":
        items[1]["source"]["cell"] = items[0]["source"]["cell"]
    if fault == "axis":
        for item in items:
            item["timeline"] = {"axis_id": "Another!r5"}
    if fault == "row":
        for item in items:
            item["row_key"] = "other"
    body, answer = await _chat(
        parser, _ranker(router, "range_max"), router,
        "Чистая прибыль с 2022 по 2024: назови самый высокий уровень и его период.",
    )
    assert not body["satisfactory"], body
    assert "максимум —" not in answer, answer


@pytest.mark.parametrize("router", [False, True])
async def test_extremum_keeps_both_ties(router):
    parser = _series(["2022", "2023", "2024"])
    points = parser.observations[("job-1", "np")]
    points[0]["value"] = points[0]["normalized_value"] = "102"
    body, answer = await _chat(
        parser, _ranker(router, "range_max"), router,
        "Чистая прибыль с 2022 по 2024: когда она больше всего?",
    )
    assert body["satisfactory"] is True
    assert "период: 2022, 2024" in answer

@pytest.mark.parametrize("router", [False, True])
async def test_named_maximum_is_also_blocked_for_incomplete_window(router):
    parser = _series(["2022", "2023", "2024"])
    parser.observations[("job-1", "np")].pop(1)
    body, answer = await _chat(
        parser, _ranker(router, "values"), router,
        "Чистая прибыль: покажи максимум за 2022–2024 и его год.",
    )
    assert not body["satisfactory"]
    assert "максимум —" not in answer and "пропуски" in answer

@pytest.mark.parametrize("router", [False, True])
async def test_book_threshold_keeps_the_existing_quantity_basis(router):
    parser = _series(["2022", "2023", "2024"])
    threshold = catalog_row("thresh", "Порог покрытия", sheet="Итоги", kind="fact")
    threshold["axis_ids"] = []
    parser.rows["job-1"].append(threshold)
    parser.context = {"blocks": [{"rows": [{
        "row_key": "thresh", "label": "Порог покрытия",
        "unit": {"kind": "money", "scale": "unit", "currency": "RUB"},
        "cells": [{"role": "value", "cached_value": "2000000"}],
    }]}]}
    for item, amount in zip(
        parser.observations[("job-1", "np")], ("1.25", "1.75", "2.75"), strict=True,
    ):
        item.update(value=amount, scale_factor=1_000_000,
                    normalized_value=str(Decimal(amount) * 1_000_000))
        item["unit"] = {"kind": "money", "scale": "m", "currency": "RUB"}
        item["source"]["sheet"] = "Итоги"
        item["timeline"] = {"axis_id": "Ledger!r4"}
    body, answer = await _chat(
        parser, _ranker(router, "values"), router,
        "В какие годы с 2022 по 2024 Чистая прибыль выше порога покрытия?",
    )
    assert body["satisfactory"] is True, body
    assert "2024 — 2750000.00" in answer and "таких периодов нет" not in answer


@pytest.mark.parametrize("router", [False, True])
async def test_unconfirmed_command_does_not_read_values(router):
    parser = _series(["2022", "2023", "2024"])
    body, answer = await _chat(
        parser, _ranker(router, "operation_unresolved"), router,
        "Что интересного с Чистая прибыль с 2022 по 2024?",
    )
    assert not body["satisfactory"]
    assert "Что показать по этому ряду?" in answer and "2. значения и формулы" in answer
    assert not parser.observation_calls and not body["citations"]


@pytest.mark.parametrize("router", [False, True])
async def test_impossible_quarter_count_does_not_spill_into_the_next_year(router):
    parser = _series(["2023Q4", "2024Q1", "2024Q2", "2024Q3", "2024Q4", "2025Q1"])
    body, answer = await _chat(
        parser, _ranker(router, "range_max"), router,
        "Чистая прибыль: покажи максимум из первых пяти кварталов 2024.",
    )
    assert not body["satisfactory"]
    assert not parser.observation_calls and "четыре квартала" in answer

@pytest.mark.parametrize("router", [False, True])
async def test_quarter_axis_is_not_annual_evidence(router):
    parser = _series([f"{y}Q{q}" for y in (2022, 2023, 2024) for q in range(1, 5)])
    body, answer = await _chat(
        parser, _ranker(router, "range_min"), router,
        "Чистая прибыль с 2022 по 2024: для какого года значение наименьшее?",
    )
    assert not body["satisfactory"]
    assert not parser.observation_calls and not body["citations"]
    assert "годовые значения" in answer

@pytest.mark.parametrize("router", [False, True])
@pytest.mark.parametrize("fault", ["axis_grain", "axis_date", "observation_date"])
async def test_year_key_is_not_enough_when_period_metadata_conflicts(router, fault):
    parser = _series(["2022", "2023", "2024"])
    if fault == "axis_grain":
        parser.axes[0]["grain"] = "quarter"
    elif fault == "axis_date":
        parser.axes[0]["periods"][1].update(start_date="2023-01-01", end_date="2023-03-31")
    else:
        for item in parser.observations[("job-1", "np")]:
            item["timeline"] = {"axis_id": "Ledger!r4"}
        parser.observations[("job-1", "np")][1]["timeline"].update(
            start_date="2023-01-01", end_date="2023-03-31",
        )
    body, answer = await _chat(
        parser, _ranker(router, "range_max"), router,
        "Чистая прибыль с 2022 по 2024: назови самый высокий уровень и его период.",
    )
    assert not body["satisfactory"]
    assert "максимум —" not in answer and not body["citations"]

@pytest.mark.parametrize("router", [False, True])
async def test_consistent_fiscal_axis_is_not_mistaken_for_quarter(router):
    parser = _series(["2022", "2023", "2024"])
    for period in parser.axes[0]["periods"]:
        year = int(period["period_key"])
        period.update(start_date=f"{year - 1}-07-01", end_date=f"{year}-06-30")
    body, answer = await _chat(
        parser, _ranker(router, "range_max"), router,
        "Чистая прибыль с 2022 по 2024: назови самый высокий уровень и его период.",
    )
    assert body["satisfactory"] is True and "максимум — 102, период: 2024" in answer
