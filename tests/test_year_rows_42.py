"""Годовой итог с двумя проверяемыми представлениями одного потока."""
from __future__ import annotations

import pytest

from finance_context_agent.catalog import compact_row
from finance_context_agent.clients.ranker import Choice
from tests.fakes import FakeParser, FakeRanker, catalog_row, observation
from tests.test_router import _ask, _graph


class YearBasis(FakeRanker):
    def __init__(self, mode):
        super().__init__()
        self.mode = mode

    async def choose(self, state, criteria, **kwargs):
        for key in ("books", "values"):
            if key in criteria:
                return Choice(key, {key: .97})
        return await super().choose(state, criteria, **kwargs)

    async def choose_many(self, state, questions):
        if set(questions) == {"verify"}:
            return {"verify": Choice("yes", {"yes": .97, "no": .03})}
        if set(questions) == {"year_basis"}:
            assert self.mode in questions["year_basis"][1]
            return {"year_basis": Choice(self.mode, {self.mode: .97})}
        return await super().choose_many(state, questions)


def _parsed(mode, reverse):
    p = FakeParser()
    keys = ("2034Q4","2035Q1","2035Q2","2035Q3","2035Q4")
    p.axes = [{"id":"dock", "sheet":"Склад", "grain":"quarter",
               "periods":[{"period_key":k} for k in keys]}]
    p.rows["job-1"] = [
        catalog_row(name, "Поступления", sheet="Склад", kind="fact", axis=["dock"],
                    concept=None, label_path=[label])
        for name,label in (("quarter","Отдельные кварталы"),("ytd","С начала года"))
    ]
    p.rows["job-1"][0]["has_formula"] = True
    p.rows["job-1"][1]["has_formula"] = False
    if reverse:
        p.rows["job-1"].reverse()
    for name, row, values in (("quarter",23,["57","20","0","18","26"]),
                              ("ytd",8,["100","20","20","38","64"])):
        cells = []
        for key,col,value in zip(keys,"LMNOP",values,strict=True):
            obj = observation(name,key,value,f"{col}{row}",label="Поступления",scale="k")
            if value == "0":
                obj["value_status"] = "zero_explicit"
            obj["unit"].update(kind="money", currency="RUB")
            obj["scale_factor"] = 1000
            obj["source"]["sheet"] = "Склад"
            obj["timeline"] = {"axis_id":"dock"}
            if name == "quarter":
                obj["formula"]["text"] = '=IF(R9C="1",R[-15]C,R[-15]C-R[-15]C[-1])'
            cells.append(obj)
        if mode == "missing" and name == "quarter":
            cells.pop()
        if mode == "units" and name == "quarter":
            cells[-1]["unit"]["currency"] = "USD"
        if mode == "axis" and name == "quarter":
            cells[-1]["timeline"]["axis_id"] = "another"
        if mode == "only_axis" and name == "quarter":
            for cell in cells:
                cell["formula"]["text"] = None
        p.observations[("job-1",name)] = cells
    return p


@pytest.mark.parametrize("router", [False, True])
@pytest.mark.parametrize("mode,reverse", [
    ("cumulative",False), ("flow",True), ("none",False),
    ("missing",True), ("units",False), ("axis",True), ("only_axis",False),
])
async def test_whole_year_from_quarter_axis_is_not_a_sum_by_default(router, mode, reverse):
    p = _parsed(mode, reverse)
    ranker = YearBasis(mode if mode in {"cumulative","flow"} else "none")
    if router:
        ranker.push_route("row")
    snap = await _ask(_graph(ranker, parser=p, router=router),
                      "Какая сумма поступлений за весь 2035 год на листе «Склад»?")
    if mode in {"cumulative","flow"}:
        assert snap.values["satisfactory"] is True
        assert "64 тыс. руб." in snap.values["draft"]
        addresses = {c["cell"].split("!")[-1] for c in snap.values["citations"]}
        assert addresses == ({"P8"} if mode == "cumulative" else {"M23","N23","O23","P23"})
    else:
        assert snap.values["satisfactory"] is False
        assert "row_year_duration_unconfirmed" in snap.values["gaps"]
        assert not snap.values["citations"]


@pytest.mark.parametrize("router", [False, True])
@pytest.mark.parametrize("mode", ["cumulative", "flow"])
@pytest.mark.parametrize("aspect", ["value_and_cells", "value_and_formula"])
async def test_proven_total_keeps_requested_sources_or_formula_gap(router, mode, aspect):
    class SourceBasis(YearBasis):
        async def choose(self, state, criteria, **kwargs):
            if {"values", "structure", "reading"} <= criteria.keys():
                return Choice("structure", {"structure": .98})
            if aspect in criteria:
                return Choice(aspect, {aspect: .98})
            return await super().choose(state, criteria, **kwargs)

    p = _parsed(mode, reverse=True)
    ranker = SourceBasis(mode)
    if router:
        ranker.push_route("row")
    suffix = "и из каких ячеек она получена" if aspect == "value_and_cells" else "и формулу"
    snap = await _ask(
        _graph(ranker, parser=p, router=router),
        f"Покажи значение суммы поступлений за весь 2035 год {suffix} на листе «Склад»?",
    )
    s = snap.values
    assert "64 тыс. руб." in s["draft"]
    addresses = {"P8"} if mode == "cumulative" else {"M23", "N23", "O23", "P23"}
    assert {c["cell"].split("!")[-1] for c in s["citations"]} == addresses
    if aspect == "value_and_cells":
        assert s["satisfactory"] is True
        assert all(f"Склад!{cell}" in s["draft"] for cell in addresses)
    else:
        assert s["satisfactory"] is False
        assert "row_formula_unconfirmed" in s["gaps"]


@pytest.mark.parametrize("router", [False, True])
async def test_annual_sum_does_not_replace_requested_condition(router):
    p = _parsed("flow", reverse=False)
    ranker = YearBasis("flow")
    if router:
        ranker.push_route("row")
    snap = await _ask(
        _graph(ranker, parser=p, router=router),
        "Какая сумма поступлений за весь 2035 год и когда поступления больше 25 тыс. руб. "
        "на листе «Склад»?",
    )
    assert snap.values["satisfactory"] is False
    assert "row_year_compound_unresolved" in snap.values["gaps"]
    assert not p.observation_calls


@pytest.mark.parametrize("router", [False, True])
async def test_explicit_quarter_still_reads_its_cell(router):
    p = _parsed("flow", reverse=False)
    p.rows["job-1"] = p.rows["job-1"][:1]
    ranker = YearBasis("none")
    if router:
        ranker.push_route("row")
    snap = await _ask(
        _graph(ranker, parser=p, router=router),
        "Покажи поступления за 1 квартал 2035 года на листе «Склад».",
    )
    assert snap.values["satisfactory"] is True
    assert {c["cell"].split("!")[-1] for c in snap.values["citations"]} == {"M23"}

@pytest.mark.parametrize("router", [False, True])
@pytest.mark.parametrize(("window", "mode", "expected"), [
    ("за 2035 год (весь 2035)", "none", None),
    ("за 2035 год (весь 2035)", "cumulative", {"P8"}),
    ("с 2035Q1 по 2035Q4", "none", None),
    ("с 2035Q1 по 2035Q4", "flow", {"M23", "N23", "O23", "P23"}),
    ("за 2035 год без 3 квартала", "flow", None),
])
async def test_annual_aliases_and_exclusions_never_sum_unproved_periods(
    router, window, mode, expected,
):
    parser = _parsed(mode, reverse=True)
    parser.rows["job-1"] = [compact_row(row) for row in parser.rows["job-1"]]
    for point in parser.observations["job-1", "quarter"]:
        point["formula"]["text"] = point["formula"]["text"].removeprefix("=")
    ranker = YearBasis(mode)
    if router:
        ranker.push_route("row")
    snap = await _ask(
        _graph(ranker, parser=parser, router=router),
        f"Какая сумма поступлений {window} на листе «Склад»?",
    )
    s = snap.values
    if expected is None:
        assert s["satisfactory"] is False
        assert "row_year_duration_unconfirmed" in s["gaps"]
        assert not s["citations"]
    else:
        assert s["satisfactory"] is True
        assert "64 тыс. руб." in s["draft"]
        assert {c["cell"].split("!")[-1] for c in s["citations"]} == expected

@pytest.mark.parametrize("router", [False, True])
@pytest.mark.parametrize("window", [
    "с 2035Q2 по 2035Q4",
    "с 2034Q4 по 2035Q2",
    "за 2035 год и 2035Q2",
])
async def test_quarter_range_not_supported_cannot_sum_endpoints(router, window):
    parser = _parsed("flow", reverse=True)
    ranker = YearBasis("flow")
    if router:
        ranker.push_route("row")
    snap = await _ask(
        _graph(ranker, parser=parser, router=router),
        f"Какая сумма поступлений {window} на листе «Склад»?",
    )
    s = snap.values
    assert s["satisfactory"] is False
    assert "row_year_duration_unconfirmed" in s["gaps"]
    assert not s["citations"]


async def test_two_separately_named_quarters_are_not_a_continuous_range():
    parser = _parsed("flow", reverse=False)
    parser.rows["job-1"] = parser.rows["job-1"][:1]
    snap = await _ask(
        _graph(YearBasis("none"), parser=parser, router=False),
        "Какая сумма поступлений за 2035Q2 и 2035Q4 на листе «Склад»?",
    )
    assert snap.values["satisfactory"] is True
    assert {c["cell"].split("!")[-1] for c in snap.values["citations"]} == {"N23", "P23"}
