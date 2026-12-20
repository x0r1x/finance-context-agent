"""Cycle 7 P1.1–3. Script the proposals and let the real graph validate and cite them."""

import json

import pytest
from langgraph.checkpoint.memory import MemorySaver

from finance_context_agent.app import create_app
from finance_context_agent.clients.registry import MemoryBookRegistry
from finance_context_agent.settings import Settings
from finance_context_agent.v2.graph import build_v2_graph
from tests.test_v2_data import Parser, point
from tests.test_v2_engine import Gateway, Legacy, Lock, chat, fn

QUARTER = "standalone_quarter"
YTD = "year_to_date"
END = "2025-09-30"


class WrongBasis(AssertionError):
    """The explicit negation was interpreted as a requirement to use YTD."""


class DoubleCount(AssertionError):
    """An overlapping quarter and cumulative observation were both included."""


class LostActual(AssertionError):
    """The actual year disappeared before applying the forecast exclusion."""


def known(error, reason):
    return pytest.mark.xfail(strict=True, raises=error, reason=reason)


def observation(label, cell, period, value, start, end, scenario="actual"):
    return point(cell=cell, period=period, value=str(value)) | {
        "label": label,
        "timeline": {"axis_id": "fy", "start_date": start, "end_date": end},
        "scenario": scenario,
    }


def sources(answer):
    return [
        (c["sheet"], c["cell"], c["period_id"], c["value"], c["scenario"])
        for c in answer["citations"]
    ]


async def ask(wire, question, observations, *actions):
    """Only use references returned to the planner. Gateway's verifier always agrees."""
    class ObservedAxes(Parser):
        async def get_axes(self, job):
            data, version = await super().get_axes(job)
            periods = dict.fromkeys(o["period_id"] for o in self.obs)
            data["axes"][0]["periods"] = [{"period_key": key} for key in sorted(periods)]
            return data, version

    parser = ObservedAxes()
    label = observations[0]["label"]
    parser.rows = [
        dict(sheet="Баланс", label=label, row_key="b", label_path=[label], axis_ids=["fy"])
    ]
    parser.obs = observations
    results = []

    def propose(messages):
        if len(messages) > 2:
            results.append(json.loads(messages[-1]["content"]))
        if len(results) == len(actions):
            refs = results[-1]["fact_refs"]
            name = "finish"
            args = {"parts": [{"quote": question, "refs": refs, "missing": not refs}]}
        else:
            action = actions[len(results)]
            name, args = action(results[-1]) if callable(action) else action
        if wire == "native":
            return fn(name, args, f"call-{len(results)}")
        return {"content": json.dumps({"name": name, "arguments": args})}

    settings = Settings(agent_engine="v2", auth_disabled=True, v2_tool_mode=wire)
    registry = MemoryBookRegistry({"local:local": ["b1"]})
    planner = Gateway([propose] * (len(actions) + 1))
    graph = build_v2_graph(parser, planner, MemorySaver(), settings, registry=registry)
    app = create_app(settings, graph=Legacy(), v2_graph=graph, registry=registry, lock=Lock())
    reply = await chat(app, question, job="b1")
    assert reply.status_code == 200
    return reply.json(), results


def read(label, periods, *bases):
    row = {"sheet": "Баланс", "label": label}
    return "read_table", {
        "rows": [dict(row, basis=b) for b in bases] or [row],
        "periods": periods,
    }


def cells(result):
    return [o for row in result["data"]["rows"] for o in row["observations"]]


NEGATED = known(WrongBasis, "P1.1: direct read requires the forbidden YTD basis")


@pytest.mark.parametrize("wire", ["native", "json"])
@pytest.mark.parametrize(
    "label,period,quarter,ytd,negative,positive",
    [
        ("Выручка", END, "F9", "G9", "не нарастающим итогом", "отдельно за квартал"),
        ("Revenue", "2025Q3", "U41", "T41", "not YTD", "standalone quarter"),
    ],
    ids=["ru-iso-F9-G9", "en-quarter-U41-T41"],
)
@pytest.mark.parametrize(
    "negated,basis",
    [
        pytest.param(True, YTD, marks=NEGATED),
        pytest.param(True, QUARTER, marks=NEGATED),
        (False, QUARTER),
    ],
)
async def test_direct_quarter(
    wire, label, period, quarter, ytd, negative, positive, negated, basis
):
    prefix = "Покажи выручку на 30.09.2025" if period == END else "Show Revenue for 2025Q3"
    question = f"{prefix} {negative if negated else positive}."
    obs = [
        observation(label, quarter, period, 110, "2025-07-01", END),
        observation(label, ytd, period, 310, "2025-01-01", END),
    ]
    if period != END:
        obs.reverse()
    answer, (table,) = await ask(wire, question, obs, read(label, [period], basis))
    if basis == YTD and sources(answer) == [("Баланс", ytd, period, "310", "actual")]:
        assert table["status"] == "ok" and answer["satisfactory"]
        raise WrongBasis(f"Forbidden cumulative {ytd} = 310 accepted instead of {quarter} = 110")
    if basis == QUARTER and table["status"] == "missing":
        assert not answer["satisfactory"] and not sources(answer)
        assert table["missing"] == [
            f"Баланс / {label}: {period}: наблюдение противоречит явным условиям вопроса"
        ]
        raise WrongBasis(f"Valid {quarter} = 110 rejected by the scope guard")
    assert answer["satisfactory"] and not answer["awaiting_user"]
    assert sources(answer) == [("Баланс", quarter, period, "110", "actual")]
    assert answer["citations"][0]["timeline"]["start_date"] == "2025-07-01"


@pytest.mark.parametrize("wire", ["native", "json"])
@pytest.mark.parametrize(
    "clarify,negated",
    [pytest.param(False, True, marks=NEGATED), (True, True), (True, False), (False, False)],
)
async def test_only_ytd_available(wire, clarify, negated):
    question = "Покажи «Выручка» за 2025Q3 " + ("не " if negated else "") + "нарастающим итогом."
    obs = [observation("Выручка", "G9", "2025Q3", 310, "2025-01-01", END)]
    actions = []
    if clarify:
        actions.extend(
            [
                ("clarify", {"slot": "sheet", "question": "На каком листе искать?"}),
                ("find_rows", {"query": "Выручка"}),
            ]
        )
    answer, results = await ask(wire, question, obs, *actions, read("Выручка", ["2025Q3"]))
    if clarify:
        assert results[0]["status"] == "check_before_asking"
    cumulative = [("Баланс", "G9", "2025Q3", "310", "actual")]
    if negated:
        if sources(answer) == cumulative and answer["satisfactory"]:
            assert results[-1]["status"] == "ok"
            raise WrongBasis("No quarter available, but YTD G9 = 310 was certified")
        assert not answer["satisfactory"] and not sources(answer)
        assert answer["awaiting_user"] or answer["gaps"]
    else:
        assert answer["satisfactory"] and sources(answer) == cumulative


def sum_inputs(table):
    return "compute", {"operation": "sum", "refs": [o["ref"] for o in cells(table)]}


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize(
    "periods,bases,expected",
    [
        pytest.param(
            [END],
            [QUARTER, YTD],
            "overlap",
            marks=known(DoubleCount, "P1.2: same end key bypasses overlap check"),
        ),
        (["2025-06-30", END], [QUARTER], "adjacent"),
        (["2025-06-30", END], [], "overlap"),
    ],
)
async def test_sum_uses_intervals_in_both_operand_orders(reverse, periods, bases, expected):
    obs = [
        observation("Выручка", "E9", "2025-06-30", 140, "2025-04-01", "2025-06-30"),
        observation("Выручка", "F9", END, 110, "2025-07-01", END),
        observation("Выручка", "G9", END, 310, "2025-01-01", END),
    ]
    if not bases:
        obs.pop(1)  # Q2 and the nine months, with different period keys.
    if reverse:
        periods, bases, obs = periods[::-1], bases[::-1], obs[::-1]
    answer, (table, total) = await ask(
        "native",
        "Сложи выручку без двойного учёта.",
        obs,
        read("Выручка", periods, *bases),
        sum_inputs,
    )
    assert table["status"] == "ok"
    selected = ["F9", "G9"] if len(periods) == 1 else ["E9", "F9" if bases else "G9"]
    assert [o["cell"] for o in cells(table)] == (selected[::-1] if reverse else selected)
    if expected == "overlap" and total["status"] != "ok":
        assert total["status"] == "invalid" and not total["fact_refs"]
        assert "перекрывающиеся" in total["missing"][0]
        assert not answer["satisfactory"] and not sources(answer)
        return
    assert answer["satisfactory"] and total["data"]["unit"] == "RUB"
    assert total["data"]["refs"] == [o["ref"] for o in cells(table)]
    inputs = [o for o in obs if o["source"]["cell"] in selected]
    assert sources(answer) == [
        ("Баланс", o["source"]["cell"], o["period_id"], o["value"], "actual") for o in inputs
    ]
    assert [c["timeline"] for c in answer["citations"]] == [o["timeline"] for o in inputs]
    if total["data"]["value"] == "420000":
        assert "420000 RUB" in answer["choices"][0]["message"]["content"]
        raise DoubleCount("420000 RUB: F9 (Jul-Sep) counted again inside G9 (Jan-Sep)")
    assert expected == "adjacent" and total["data"]["value"] == "250000"
    assert "250000 RUB" in answer["choices"][0]["message"]["content"]


def exclude(table):
    return "compute", {
        "operation": "exclude_periods",
        "refs": [o["ref"] for o in cells(table)],
        "excluded_periods": ["2024", "2025"],
    }


def minimum(filtered):
    return "compute", {
        "operation": "minimum",
        "refs": [o["ref"] for o in filtered["data"]["selected"]],
    }


@pytest.mark.parametrize("first", [100, 75])
@pytest.mark.parametrize(
    "mixed",
    [pytest.param(True, marks=known(LostActual, "P1.3: forecast exclusion drops 2023")), False],
    ids=["actual-and-forecast", "forecast-only"],
)
async def test_minimum_checks_coverage_even_when_the_amount_matches(first, mixed):
    years = ["2023", "2024", "2025", "2026", "2027"]
    values = [first, 120, 65, 90, 110]
    obs = [
        observation(
            "EBITDA",
            f"{col}39",
            y,
            v,
            f"{y}-01-01",
            f"{y}-12-31",
            "actual" if mixed and y == "2023" else "forecast",
        )
        for y, col, v in zip(years, "LMNOP", values, strict=True)
    ]
    condition = "первых двух прогнозных лет" if mixed else "второго и третьего годов ряда"
    answer, (table, filtered, result) = await ask(
        "native",
        f"На листе «Баланс» покажи минимум EBITDA без {condition}.",
        obs,
        read("EBITDA", years),
        exclude,
        minimum,
    )
    assert answer["satisfactory"] and filtered["status"] == result["status"] == "ok"
    read_years = [o["period_id"] for o in cells(table)]
    selected = filtered["data"]["selected"]
    scope = [o["period_id"] for o in selected]
    refs = {o["period_id"]: o["ref"] for o in cells(table)}
    assert [o["ref"] for o in selected] == [refs[y] for y in scope]
    assert result["data"]["scope"] == ", ".join(scope)
    assert sources(answer) == [
        ("Баланс", o["source"]["cell"], o["period_id"], o["value"], o["scenario"])
        for o in obs
        if o["period_id"] in scope
    ]
    (winner,) = result["data"]["selected"]
    assert winner["ref"] == refs[winner["period_id"]]
    actual = (winner["period_id"], winner["value"])
    expected = ("2023", "75000") if first == 75 else ("2026", "90000")
    assert f"{actual[0]}: {actual[1]} RUB" in answer["choices"][0]["message"]["content"]
    if read_years == years[1:]:
        assert table["status"] == "partial" and table["missing"] == [
            "Баланс / EBITDA: 2023: наблюдение противоречит явным условиям вопроса"
        ]
        assert scope == ["2026", "2027"] and actual == ("2026", "90000")
        raise LostActual(f"Minimum {actual} over {scope}, expected {expected} including 2023")
    assert table["status"] == "ok" and not table["missing"] and read_years == years
    assert scope == ["2023", "2026", "2027"] and actual == expected


async def test_forecast_and_budget_cannot_be_spliced_into_one_series():
    obs = [
        observation("EBITDA", "K8", "2026", 90, "2026-01-01", "2026-12-31", "forecast"),
        observation("EBITDA", "L8", "2027", 75, "2027-01-01", "2027-12-31", "budget"),
    ]
    answer, (table, result) = await ask(
        "native",
        "Покажи минимум EBITDA.",
        obs,
        read("EBITDA", ["2026", "2027"]),
        lambda table: (
            "compute",
            {"operation": "minimum", "refs": [o["ref"] for o in cells(table)]},
        ),
    )
    assert table["status"] == "ok" and len(cells(table)) == 2
    assert result["status"] == "invalid" and not result["fact_refs"]
    assert result["missing"] == ["Разные или противоречивые сценарии"]
    assert not answer["satisfactory"] and not sources(answer)
