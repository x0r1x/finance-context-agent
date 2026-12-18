"""Контроль календарного интервала до чтения числа."""
import json

import pytest

from finance_context_agent.clients.ranker import Choice
from finance_context_agent.row_windows import RowWindow, complete_sum, covers_quarters, row_window
from finance_context_agent.settings import Settings
from tests.fakes import FakeParser, FakeRanker, ScriptedModel, catalog_row
from tests.test_graph import _graph, _turn


@pytest.mark.parametrize(("question", "expected"), [
    ("Отгрузки с начала года по конец 2 квартала 2033", RowWindow("ytd", ("2033Q2",))),
    ("Топливо с начала 2029 до конца 3 кв.", RowWindow("ytd", ("2029Q3",))),
    ("Топливо с начала года до конца 2 квартала", None),
    ("Отгрузки за 3 квартал 2028", RowWindow("quarter", ("2028Q3",))),
    ("Топливо с начала 2028 года по конец III квартала", RowWindow("ytd", ("2028Q3",))),
    ("Поступления с начала 2031 к концу 2 квартала", RowWindow("ytd", ("2031Q2",))),
    ("Остаток на конец 4 квартала 2033", RowWindow("point", ("2033Q4",))),
    ("Сальдо к концу II квартала 2038", RowWindow("point", ("2038Q2",))),
    ("Запасы к концу 2041Q4", RowWindow("point", ("2041Q4",))),
    ("Отгрузки за 2041Q4", RowWindow("quarter", ("2041Q4",))),
    ("Поступления за 2-е полугодие 2035", RowWindow("half", ("2035Q3", "2035Q4"))),
    ("Сверь 2020Q3 и 2020Q4", None),
    ("С начала 2024 года по конец 2 квартала 2025", None),
    ("Поступления за 2025", None),
])
def test_window_has_interval_not_just_endpoint(question, expected):
    assert row_window(question) == expected


def item(key, value, *, scale=1000, axis="periods", cell="B3", status="cached"):
    return {
        "period_id": key, "value": value, "value_status": status, "row_key": "item",
        "unit": {"kind": "money", "currency": "RUB", "scale": "k"}, "scale_factor": scale,
        "source": {"sheet": "Груз", "cell": cell}, "timeline": {"axis_id": axis},
    }


def test_half_complete_and_confirmed_input_includes_real_zero():
    a = item("2028Q1", "0", status="zero_explicit")
    b = item("2028Q2", "7", cell="C3")
    result = complete_sum(("2028Q1", "2028Q2"), [b, a], "periods", "item", "Груз")
    assert result and result["result"] == "7"


@pytest.mark.parametrize("change", [
    "missing", "unit", "scale", "axis", "blank", "duplicate", "row", "sheet", "address",
])
def test_half_sum_does_not_replace_missing_or_foreign_input(change):
    a = item("2028Q3", "4")
    b = item("2028Q4", "7", cell="C3")
    items = [a, b]
    if change == "missing":
        items.pop()
    elif change == "unit":
        b["unit"]["kind"] = "percent"
    elif change == "scale":
        b["scale_factor"] = 1
    elif change == "axis":
        b["timeline"]["axis_id"] = "other"
    elif change == "blank":
        b.update(value=None, value_status="empty")
    elif change == "duplicate":
        items.append(b.copy())
    elif change == "row":
        b["row_key"] = "other"
    elif change == "sheet":
        b["source"]["sheet"] = "другой"
    elif change == "address":
        b["source"]["cell"] = "B3"
    assert complete_sum(("2028Q3", "2028Q4"), items, "periods", "item", "Груз") is None

@pytest.mark.parametrize(("grain", "start", "end", "expected"), [
    ("quarter", "2032-01-01", "2032-03-31", True),
    ("quarter", "2031-12-01", "2032-03-31", False),
    ("quarter", "2032-01-01", "2032-04-01", False),
    ("year", None, None, False),
])
def test_axis_rejects_overlaps_and_wrong_duration(grain, start, end, expected):
    a = {"grain": grain, "periods":[
        {"period_key": "2032Q1", "start_date": start, "end_date": end},
        {"period_key": "2032Q2", "start_date": "2032-04-01", "end_date": "2032-06-30"},
    ]}
    assert covers_quarters(a, ("2032Q1", "2032Q2")) is expected


class WindowChoices(FakeRanker):
    def __init__(self, mode):
        super().__init__()
        self.mode = mode
        self.window_calls = 0

    async def choose(self, state, criteria, **kwargs):
        for key in ("books", "values"):
            if key in criteria:
                return Choice(key, {key: .97})
        return await super().choose(state, criteria, **kwargs)

    async def choose_many(self, state, questions):
        if "window_source" not in questions:
            return await super().choose_many(state, questions)
        self.window_calls += 1
        instruction, choices = questions["window_source"]
        assert "аддитивный поток" in instruction
        assert "остатки, доли и накопительные итоги не складываются" in instruction
        assert all("913392" not in value for value in choices.values())
        key = next(k for k, v in choices.items()
                   if k != "none" and json.loads(v)["section"] == ["Обороты"])
        if self.mode == "not_additive":
            return {"window_source": Choice("none", {"none": .97, key: .02})}
        return {"window_source": Choice(key, {key: .97, "none": .02})}


@pytest.mark.parametrize("reverse", [True, False])
@pytest.mark.parametrize("mode", ["additive", "not_additive", "missing", "unit"])
async def test_graph_half_only_publishes_complete_confirmed_flow(reverse, mode):
    parser = FakeParser()
    parser.axes = [
        {"id": axis, "sheet": "Груз", "grain": "quarter",
         "periods": [{"period_key": k} for k in ("2028Q1", "2028Q2")]}
        for axis in ("periods", "cumulative")
    ]
    parser.rows["job-1"] = [
        catalog_row("item", "Отгрузки", sheet="Груз", axis=["periods"],
                    label_path=["Обороты"], kind="fact"),
        catalog_row("competing", "Отгрузки", sheet="Груз", axis=["cumulative"],
                    label_path=["Сальдо"], kind="fact"),
    ]
    if reverse:
        parser.rows["job-1"].reverse()
    q1 = item("2028Q1", "0", status="zero_explicit")
    q2 = item("2028Q2", "913392", cell="C3")
    if mode == "unit":
        q2["unit"]["currency"] = "SEK"
    parser.observations[("job-1", "item")] = [q1] if mode == "missing" else [q1, q2]
    ranker = WindowChoices(mode)
    g = _graph(parser, ScriptedModel(), ranker, Settings(router_enabled=False))
    result = (await _turn(g, "Какие отгрузки за первое полугодие 2028?")).values
    assert ranker.window_calls == 1
    assert result.get("satisfactory") is (mode == "additive")
    if mode == "additive":
        assert "Итого: 913392 тыс. руб." in result["draft"]
        assert {c["cell"].split("!")[-1] for c in result["citations"]} == {"B3", "C3"}
    else:
        assert "913392" not in result["draft"] and not result.get("citations")
    assert {call["row_key"] for call in parser.observation_calls} == (
        set() if mode == "not_additive" else {"item"}
    )


class AccumulationChoices(WindowChoices):
    async def choose_many(self, state, questions):
        if "window_source" in questions:
            self.window_calls += 1
            instruction, choices = questions["window_source"]
            assert "накопительный" in instruction
            key = next(k for k, v in choices.items()
                       if k != "none" and json.loads(v)["section"] == ["Нарастающим итогом"])
            return {"window_source": Choice(key, {key: .98, "none": .01})}
        return await super().choose_many(state, questions)


@pytest.mark.parametrize("router", [True, False])
@pytest.mark.parametrize("reverse", [False, True])
async def test_annual_start_to_quarter_endpoint_is_not_router_sum(router, reverse):
    parser = FakeParser()
    parser.axes = [{"id": a, "sheet": "Груз", "grain": "quarter",
                    "periods": [{"period_key": f"2028Q{i}"} for i in range(1, 5)]}
                   for a in ("periods", "cumulative")]
    parser.rows["job-1"] = [
        catalog_row("item", "Отгрузки", sheet="Груз", axis=["periods"],
                    label_path=["Обороты"], kind="fact"),
        catalog_row("annual", "Отгрузки", sheet="Груз", axis=["cumulative"],
                    label_path=["Нарастающим итогом"], kind="fact"),
    ]
    if reverse:
        parser.rows["job-1"].reverse()
    cumulative = [item("2028Q3", "753951", axis="cumulative", cell="D9")]
    cumulative[0]["row_key"] = "annual"
    parser.observations[("job-1", "annual")] = cumulative
    ranker = AccumulationChoices("additive")
    if router:
        ranker.push_route("row", operation="sum")
    graph = _graph(parser, ScriptedModel(), ranker, Settings(router_enabled=router))
    answer = (await _turn(
        graph, "Отгрузки с начала 2028 года к концу 3 квартала?"
    )).values
    assert ranker.window_calls == 1
    assert answer["satisfactory"], answer.get("gaps")
    assert "753951" in answer["draft"]
    assert {c["cell"].split("!")[-1] for c in answer["citations"]} == {"D9"}


@pytest.mark.parametrize("router", [False, True])
@pytest.mark.parametrize("reject", [False, True])
async def test_whole_label_is_verified_before_calendar_decoys_in_a_large_catalog(router, reject):
    parser = FakeParser()
    parser.axes = [{
        "id": "periods", "sheet": "Груз", "grain": "quarter",
        "periods": [{"period_key": "2028Q3"}],
    }]
    parser.rows["job-1"] = [
        catalog_row(f"n{i}", f"Инвентарная позиция {i}", kind="fact")
        for i in range(651)
    ] + [
        catalog_row("wrong", "Отгрузки на конец периода", sheet="Груз",
                    axis=["periods"], kind="fact"),
        catalog_row("another", "Резервы на конец периода", sheet="Груз",
                    axis=["periods"], kind="fact"),
        catalog_row("item", "Расчётные остатки", sheet="Груз",
                    axis=["periods"], kind="fact"),
    ]
    parser.observations["job-1", "item"] = [item("2028Q3", "7", cell="B3")]

    class ChoiceLog(WindowChoices):
        def __init__(self):
            super().__init__("confirmed")
            self.path = []

        async def choose_many(self, state, questions):
            if "verify" in questions:
                _instruction, options = questions["verify"]
                if "Расчётные остатки" in options["yes"]:
                    self.path.append("verify_target")
                    key = "no" if reject else "yes"
                    return {"verify": Choice(key, {key: .99})}
            if "row" in questions:
                self.path.append("menu")
                _instruction, options = questions["row"]
                never = next(k for k in options if k.startswith("__row_none__"))
                return {"row": Choice(never, {never: .99})}
            return await super().choose_many(state, questions)

    ranker = ChoiceLog()
    if router:
        ranker.push_route("row")
    model = ScriptedModel()
    if reject:
        model.push_text("")
    graph = _graph(parser, model, ranker, Settings(router_enabled=router))
    answer = (await _turn(graph, "Расчётн остатки на конец 3 квартала 2028?")).values
    assert len(model.seen) == int(reject)
    assert ranker.path == (["verify_target", "menu"] if reject else ["verify_target"])
    assert answer["satisfactory"] is not reject
    assert {x["cell"] for x in answer["citations"]} == (set() if reject else {"B3"})
