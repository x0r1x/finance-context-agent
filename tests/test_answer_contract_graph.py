"""Независимые требования проверяются в полном ходе графа."""
from __future__ import annotations

import pytest

from finance_context_agent import graph as graph_module
from finance_context_agent.clients.parser import ParserError
from finance_context_agent.coverage import PlanItem, explained, filled
from tests import test_metric_numbers as metrics
from tests import test_metric_row as mixed
from tests import test_operand_roles as roles
from tests import test_prior_context_carried as prior
from tests.fakes import FakeRanker, ScriptedModel
from tests.test_input_values import JOB, _book
from tests.test_router import BOOKS, _ask, _graph


def _ranker(aspect):
    ranker = FakeRanker().push("books", BOOKS).push_route("row")
    if aspect == "values":
        return ranker.push("values", {"values": 0.95})
    return ranker.push("structure", {"structure": 0.95}).push(aspect, {aspect: 0.95})


def _fixture(periods):
    parser = _book(2)
    root = parser.observations[JOB, "Model|20|forecast"][0]
    parser.observations[JOB, "Model|20|forecast"] = [
        {**root, "period_id": period, "source": {"cell": f"C{index}", "sheet": "Model"}}
        for index, period in enumerate(periods, 20)
    ]
    return parser


@pytest.mark.parametrize("aspect", [
    "values", "formula", "value_and_formula", "value_and_cells",
    "input_values", "value_and_input_values",
])
@pytest.mark.parametrize("periods", [("2025",), ("2024", "2025")])
@pytest.mark.parametrize("outcome", ["ok", "missing_period"])
async def test_contract_uses_periods_from_the_axis_before_reading(aspect, periods, outcome):
    parser = _fixture(periods)
    if outcome == "missing_period":
        parser.observations[JOB, "Model|20|forecast"].pop()
    question = f"Покажи Final total за {' и '.join(periods)}"
    snap = await _ask(_graph(_ranker(aspect), parser=parser, model=ScriptedModel()), question)
    result = snap.values
    assert {item["item"][3] for item in result["plan_required"]} == set(periods)
    assert result["satisfactory"] is (outcome == "ok")
    if outcome == "ok":
        assert not any(gap.startswith("plan_unmet:") for gap in result["gaps"])
    else:
        assert result["gaps"]


async def test_missing_producer_cannot_pass_even_when_the_text_is_correct(monkeypatch, caplog):
    monkeypatch.setattr(graph_module, "_row_plan_items", lambda *_args, **_kw: None)
    snap = await _ask(
        _graph(_ranker("values"), parser=_fixture(("2025",)), model=ScriptedModel()),
        "Покажи Final total за 2025",
    )
    assert snap.values["plan_required"]
    assert snap.values["satisfactory"] is False
    assert any(g.endswith(":value:2025") for g in snap.values["gaps"])
    assert "plan items missing path=row" in caplog.text


@pytest.mark.parametrize("periods", [("2025",), ("2024", "2025")])
async def test_metric_declares_every_requested_period(periods):
    values = {period: i + 2.0 for i, period in enumerate(periods)}
    snap = await metrics._answer(metrics._data(values), f"Покажи DSCR за {' и '.join(periods)}")
    assert {entry["item"][3] for entry in snap.values["plan_required"]} == set(periods)
    assert snap.values["satisfactory"] is True


@pytest.mark.parametrize("view", ["values", "formula", "value_and_formula", "value_and_cells",
                                  "input_values", "value_and_input_values"])
async def test_no_period_uses_the_row_axis(view):
    parser = _fixture(("2024", "2025"))
    state = (await _ask(
        _graph(_ranker(view), parser=parser, model=ScriptedModel()), "Покажи Final total",
    )).values
    assert {entry["item"][3] for entry in state["plan_required"]} == {"2024", "2025"}
    assert state["satisfactory"] is True


@pytest.mark.parametrize("outcome", ["ok", "empty", "no_formula", "read_failed"])
async def test_missing_one_period_does_not_consume_the_neighbour(outcome):
    parser = _fixture(("2024", "2025"))
    rows = parser.observations[JOB, "Model|20|forecast"]
    if outcome == "empty":
        rows[1] = {**rows[1], "value": None, "value_status": "empty"}
    if outcome == "no_formula":
        rows[1] = {key: value for key, value in rows[1].items() if key != "formula"}
    if outcome == "read_failed":
        serial = parser.get_observations

        async def without_second(job_id, **kwargs):
            if kwargs.get("row_key") == "Model|20|forecast":
                if "2025" in (kwargs.get("period_ids") or []):
                    raise ParserError(500, "read_failed")
            return await serial(job_id, **kwargs)

        parser.get_observations = without_second
    snap = await _ask(
        _graph(_ranker("value_and_formula"), parser=parser, model=ScriptedModel()),
        "Покажи значение Final total за 2024 и 2025 и формулу",
    )
    state = snap.values
    assert {entry["item"][3] for entry in state["plan_required"]} == {"2024", "2025"}
    assert state["satisfactory"] is (outcome == "ok")
    if outcome != "read_failed":  # При одном запросе на оба года чтение обоих оборвалось.
        assert any(report.get("value") and report["item"][3] == "2024"
                   for report in state["plan_items"])
    assert "citation:none" not in state["gaps"]


@pytest.mark.parametrize("count", [1, 2, 3])
@pytest.mark.parametrize("periods", [("2026",), ("2026", "2030")])
async def test_named_parts_keep_their_own_slots(count, periods):
    parts = ("DSCR", "ICR", "Total Revenue")[:count]
    question = f"{', '.join(parts)} за {' и '.join(periods)}"
    snap = await _ask(mixed._graph(mixed._ranker("dscr"), mixed._fas()), question)
    exact = {(entry["item"][0].casefold(), entry["item"][3])
             for entry in snap.values["plan_required"] if entry["item"][3] != "*"}
    assert exact == {(part.casefold(), period) for part in parts for period in periods}
    assert snap.values["satisfactory"] is True


async def test_lost_second_part_stays_required(monkeypatch, caplog):
    monkeypatch.setattr(graph_module, "merge_row_reply", lambda first, *_args: first)
    state = (await _ask(
        mixed._graph(mixed._ranker("dscr"), mixed._fas()), "DSCR и Total Revenue за 2030",
    )).values
    assert any(gap.startswith("plan_unmet:Total Revenue:") for gap in state["gaps"])
    assert state["satisfactory"] is False
    assert "plan items missing path=row" in caplog.text


@pytest.mark.parametrize(
    "mode,count", [("share", 1), ("diff", 1), ("separate", 2), ("together", 2)],
)
@pytest.mark.parametrize("periods", [("2022",), ("2022", "2023")])
async def test_operations_register_selected_operands_before_calculation(mode, count, periods):
    parser = roles._rows(count)
    if len(periods) > 1:
        for index, key in enumerate([*(f"p{i}" for i in range(count)), "t"]):
            first = parser.observations[JOB, key][0]
            parser.observations[JOB, key].append(
                {**first, "period_id": "2023", "source": {"cell": f"C{index + 2}"}},
            )
    names = roles._listed(roles.PARTS[:count])
    move = "Разница" if mode == "diff" else "Доля"
    snap, _ = await roles._run(
        parser, f"{move} {names} и {roles.TOTAL} за {' и '.join(periods)}",
        lambda ranker: ranker.push_plan(
            roles._plan(roles.TOTAL, roles.PARTS[:count]),
            together="together" if mode == "together" else "separate",
        ),
    )
    expected = [entry["item"] for entry in snap.values["plan_required"]
                if entry["path"] == "operation"]
    assert {item[3] for item in expected} == set(periods)
    assert len(expected) == len(periods) * (count if mode == "separate" else 1)
    assert snap.values["satisfactory"] is True


async def test_previous_turn_operation_has_requirements_and_confirmed_calculation():
    parser = prior._book([
        ("f", "Факт", "2024", "100", "B2", "k"),
        ("f", "Факт", "2025", "150", "C2", "k"),
    ])
    snap = await prior._follow(
        parser, "Покажи Выручка региона за 2024 и 2025", "На сколько выросла?",
    )
    op = next(entry["item"] for entry in snap.values["plan_required"]
              if entry["path"] == "operation")
    assert op[3] == "2024/2025"
    assert any(report["item"] == op and report.get("calculation", report.get("citation"))
               for report in snap.values["plan_items"])
    assert not any(gap.startswith("plan_unmet:") for gap in snap.values["gaps"])

async def test_an_extra_item_is_logged_but_does_not_change_the_verdict(monkeypatch, caplog):
    original = graph_module._row_plan_items

    def plus_extra(entries, *args, **kwargs):
        original(entries, *args, **kwargs)
        entries.append(filled(PlanItem("2", "different", "value", "2024"), "6", "B4"))

    monkeypatch.setattr(graph_module, "_row_plan_items", plus_extra)
    caplog.set_level("INFO", logger="finance_context_agent.coverage")
    state = (await _ask(
        _graph(_ranker("values"), parser=_fixture(("2025",)), model=ScriptedModel()),
        "Покажи Final total за 2025",
    )).values
    assert state["satisfactory"] is True
    assert "plan item extra what=value period=2024" in caplog.text


async def test_unrelated_explanation_cannot_close_a_planned_value(monkeypatch):
    def wrong_reason(entries, job_id, reads, *_args, **_kwargs):
        for part, key, periods, _observations in reads:
            for period in periods:
                item = PlanItem(part, f"{job_id}/{key}", "value", period)
                entries.append(explained(item, "citation:none"))

    monkeypatch.setattr(graph_module, "_row_plan_items", wrong_reason)
    state = (await _ask(
        _graph(_ranker("values"), parser=_fixture(("2025",)), model=ScriptedModel()),
        "Покажи Final total за 2025",
    )).values
    assert state["satisfactory"] is False
    assert "plan_unmet:1:value:2025" in state["gaps"]


async def test_legacy_aspect_is_logged_without_manufacturing_requirements(caplog):
    caplog.set_level("INFO", logger="finance_context_agent.coverage")
    state = (await _ask(
        _graph(_ranker("adjustments"), parser=_fixture(("2025",)), model=ScriptedModel()),
        "Покажи Final total за 2025",
    )).values
    assert "aspect_empty:adjustments" in state["gaps"]
    assert "plan item legacy path=early" in caplog.text
    assert not any(gap.startswith("plan_unmet:") for gap in state["gaps"])

@pytest.mark.parametrize("metrics", ["DSCR", "DSCR, ICR"])
@pytest.mark.parametrize("periods", [("2030",), ("2026", "2030")])
@pytest.mark.parametrize("outcome", ["no_row", "empty", "read_failed"])
async def test_a_named_row_lost_after_routing_is_explained(metrics, periods, outcome):
    parser = mixed._book()
    original = parser.list_rows
    calls = 0

    async def gone(job_id):
        nonlocal calls
        calls += 1
        rows = await original(job_id)
        return rows if calls == 1 else [row for row in rows if row["row_key"] != "rev"]

    if outcome == "no_row":
        parser.list_rows = gone
    elif outcome == "empty":
        parser.observations[JOB, "rev"] = [
            {**row, "value": "", "value_status": "empty"}
            for row in parser.observations[JOB, "rev"]
        ]
    else:
        parser.observation_errors[JOB, "rev"] = ParserError(500, "read_failed")
    state = (await _ask(
        mixed._graph(mixed._ranker("dscr"), mixed._fas(), parser),
        f"{metrics} и Total Revenue за {' и '.join(periods)}",
    )).values
    assert any(entry["item"][0] == "Total Revenue" for entry in state["plan_required"])
    assert any(entry["item"][0] == "Total Revenue" and entry.get("gap")
               for entry in state["plan_items"])
    assert any(entry["item"][0] == "dscr" and entry.get("value")
               for entry in state["plan_items"])
    assert state["satisfactory"] is False
    assert "Total Revenue" in state["draft"]


async def test_an_absent_metric_period_remains_part_of_the_plan():
    state = (await metrics._answer(metrics._data({"2025": 2.0}), "DSCR за 2024 и 2025")).values
    assert {entry["item"][3] for entry in state["plan_required"]} == {"2024", "2025"}
    assert any(report.get("gap") and report["item"][3] == "2024"
               for report in state["plan_items"])
    assert any(report.get("value") and report["item"][3] == "2025"
               for report in state["plan_items"])
    assert state["satisfactory"] is False
async def test_value_rows_keep_their_own_confirmed_workbook_currency():
    parser = _fixture(("2024", "2025"))
    items = parser.observations[JOB, "Model|20|forecast"]
    items[0]["unit"] = {"kind": "money", "scale": "k", "currency": "USD"}
    items[1]["unit"] = {"kind": "money", "scale": "m", "currency": "EUR"}
    state = (
        await _ask(
            _graph(_ranker("values"), parser=parser, model=ScriptedModel()),
            "Покажи Final total за 2024 и 2025",
        )
    ).values
    lines = state["draft"].splitlines()
    assert any("| 2024 |" in line and "тыс. USD" in line for line in lines)
    assert any("| 2025 |" in line and "млн. EUR" in line for line in lines)
    assert state["satisfactory"] is True


async def test_value_without_currency_metadata_does_not_inherit_the_next_periods_currency():
    parser = _fixture(("2024", "2025"))
    items = parser.observations[JOB, "Model|20|forecast"]
    items[0]["unit"] = {"kind": "money", "scale": "k"}
    items[1]["unit"] = {"kind": "money", "scale": "unit", "currency": "CHF"}
    state = (
        await _ask(
            _graph(_ranker("values"), parser=parser, model=ScriptedModel()),
            "Покажи Final total за 2024 и 2025",
        )
    ).values
    lines = state["draft"].splitlines()
    assert any("| 2024 |" in line and "CHF" not in line for line in lines)
    assert any("| 2025 |" in line and "CHF" in line for line in lines)
    assert state["satisfactory"] is True


async def test_a_known_blank_cell_is_explained_instead_of_reporting_a_missing_row():
    parser = _fixture(("2025",))
    item = parser.observations[JOB, "Model|20|forecast"][0]
    item.update(value=None, value_status="empty")
    item.pop("formula", None)
    state = (
        await _ask(
            _graph(_ranker("values"), parser=parser, model=ScriptedModel()),
            "Покажи Final total за 2025",
        )
    ).values
    assert "ячейки пусты" in state["draft"].casefold()
    assert "это не ноль" in state["draft"]
    assert "row_empty" in state["gaps"]
    assert state["satisfactory"] is False
