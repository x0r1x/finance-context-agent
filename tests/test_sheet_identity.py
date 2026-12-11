"""Каждый названный лист — своя личность и свой исход (docs/architecture.md §8, «Операция»).

Книги синтетические. Класс: листы, названные списком, с кавычками и без, листы с похожими именами
(«Q» и «QA», «Резерв 1» и «Резерв_1») различаются; названный и отсутствующий лист называется по
имени и в ответе по готовой строке тоже.
"""

from __future__ import annotations

import pytest

from finance_context_agent.sheets import quoted_sheets, sheet_filter, without_sheet_names
from tests.fakes import catalog_row
from tests.test_metric_or_row import _router
from tests.test_named_sheet_source import _book
from tests.test_router import _ask, _fas, _graph

SHEETS = ["Q", "QA", "Резерв_1", "Резерв 1", "Север", "Юг"]
CATALOG = [catalog_row(str(i), "Аренда", sheet=sheet) for i, sheet in enumerate(SHEETS)]


@pytest.mark.parametrize(
    ("question", "present", "missing"),
    [
        ("Покажи Аренда на листе Q за 2022", {"Q"}, ()),
        ("Покажи Аренда на вкладке QA за 2022", {"QA"}, ()),
        ("Покажи Аренда на листе «QA»", {"QA"}, ()),
        ("Покажи Аренда на листе Север", {"Север"}, ()),
        ("Покажи Аренда на листах «Q», «QA» и «Мост»", {"Q", "QA"}, ("Мост",)),
        ("Покажи Аренда на листах «Север», «Юг»", {"Север", "Юг"}, ()),
        ("Покажи Аренда на листах «Мост», «Склад» и «Юг»", {"Юг"}, ("Мост", "Склад")),
        ("Покажи Аренда на листе «Резерв 1»", {"Резерв 1"}, ()),
        ("Покажи Аренда на листе «Резерв_1»", {"Резерв_1"}, ()),
    ],
)
def test_each_explicit_sheet_has_its_own_identity(question, present, missing):
    scope = sheet_filter(question, CATALOG)
    assert scope.sheets == present and scope.missing == missing, scope


@pytest.mark.parametrize("count", [1, 2, 3, 5])
def test_every_name_of_a_list_is_quoted_and_stripped(count):
    names = [f"Лист{i}" for i in range(count)]
    listed = ", ".join(f"«{name}»" for name in names)
    question = f"Покажи Аренда на листах {listed} за 2022"
    assert quoted_sheets(question) == names
    assert not any(name in without_sheet_names(question) for name in names)


@pytest.mark.parametrize("tail", [
    "на листе «Свод» и на листе «Детали»",
    "на листе «Детали» и на листе «Свод»",
    "на листе «Детали»",
])
async def test_a_ready_row_does_not_hide_an_absent_named_sheet(tail):
    parser = _book(("a", "DSCR", "Свод", "1.25", []))
    snap = await _ask(_graph(_router(), fas=_fas(), parser=parser), f"Покажи DSCR за 2016 {tail}")
    gaps = snap.values["gaps"]
    assert any(g.startswith("sheet_absent:") and "Детали" in g for g in gaps), snap.values
    assert snap.values["satisfactory"] is False
    assert "Детали" in snap.values["draft"]
