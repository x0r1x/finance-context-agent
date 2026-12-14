"""Годовой итог с двумя проверяемыми представлениями одного потока."""
from __future__ import annotations

import pytest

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
