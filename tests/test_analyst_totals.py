"""Число только в колонке итога перед периодами: парсер отдаёт его лишь в trace. Синтетика."""

import asyncio

from finance_context_agent.analyst.book import load_book
from finance_context_agent.analyst.tools import Toolbox, _thresholds
from tests.test_analyst_book import BookParser, row, year_axis
from tests.test_analyst_tools import TODAY

S = "Итоги"


class TraceParser(BookParser):
    """Формулы колонки B есть в графе, числа - только в ответе trace (формат парсера)."""

    def __init__(self, rows, links, values, broken=()):
        super().__init__([year_axis(S)], [], blocks=[{"block_id": "b", "label_col": 1,
                                                      "rows": rows}])  # fmt: skip
        keys = {f"{S}!{r['row']}": r["row_key"] for r in rows}
        self.graph = {"links": [
            {"cell": c, "formula": f, "refs": [], "period_id": None,
             "row_key": keys[c.rstrip("0123456789")[:-1] + c[c.index("!") + 2:]]}
            for c, f in links
        ]}  # fmt: skip
        self.values, self.broken, self.traced = values, set(broken), []

    async def trace(self, job_id, cell, direction="precedents", depth=1, keep=True):
        self.traced.append(cell)
        if cell in self.broken:
            raise RuntimeError("down")
        sheet, addr = cell.split("!")
        node = {"sheet": sheet, "addr": addr, "node_type": "calculated", "formula": "A1",
                "cached_value": self.values.get(cell)}  # fmt: skip
        return {"origin": cell, "nodes": [node], "edges": []}


def empty(line, label, **extra):
    unit = {"addr": f"F{line}", "role": "unit", "cached_value": "руб."}
    return row(S, line, label, [None] * 3, cells=[unit], **extra)


def book(broken=()):
    rows = [
        empty(2, "Приведённый эффект"),
        empty(3, "Отдача"),
        row(S, 4, "Поступления", ["1", "2", "3"]),
        empty(5, "Скрытый итог", hidden=True),
        empty(6, "Без формулы"),
    ]
    links = [(f"{S}!B2", "SUM(C4:E4)"), (f"{S}!B3", "1/0"), (f"{S}!B4", "SUM(C4:E4)"),
             (f"{S}!B5", "B2"), (f"{S}!A6", "A2")]  # fmt: skip
    values = {f"{S}!B2": "6", f"{S}!B3": "#DIV/0!", f"{S}!B4": "6", f"{S}!B5": "7"}
    return TraceParser(rows, links, values, broken)


def run(toolbox, name, **args):
    return asyncio.run(toolbox.run(name, args))


def test_row_with_only_a_total_is_read_once_per_book():
    parser = book()

    async def twice():
        return await asyncio.gather(load_book(parser, "j"), load_book(parser, "j"))

    loaded, _ = asyncio.run(twice())
    # Колонка подписи (A6), скрытая строка и строка с периодами при открытии не читаются.
    assert sorted(parser.traced) == [f"{S}!B2", f"{S}!B3"]
    assert loaded.value(f"{S}!B2") == 6 and not loaded.row("r0").points
    got = run(Toolbox(parser, "j", TODAY), "read_rows", rows=["r0", "r1", "r4"])["rows"]
    assert got[0]["values_without_period"] == [["B", 6, "B2"]]
    assert got[1]["values_without_period"] == [["B", None, "B3", "#DIV/0!"]]
    assert "вне периодов" in got[2]["period_notes"][0] and "values_without_period" not in got[2]
    assert len(parser.traced) == 2


def test_total_beside_periods_is_read_on_demand():
    parser = book()
    got = run(Toolbox(parser, "j", TODAY), "read_rows", rows=["r2"])["rows"][0]
    assert got["values_without_period"] == [["B", 6, "B4"]] and got["points"][-1][1] == 3
    assert parser.traced.count(f"{S}!B4") == 1


def test_unread_total_is_never_called_empty():
    toolbox = Toolbox(book(broken=[f"{S}!B2", f"{S}!B3"]), "j", TODAY)
    got = run(toolbox, "read_rows", rows=["r0", "r1"])["rows"]
    for item, formula in zip(got, ("=SUM(C4:E4)", "=1/0"), strict=True):
        said = item["values_without_period"][0][3]
        assert formula in said and "не прочитано" in said and "пусто" not in said
    assert run(toolbox, "calc", expression="x * 2", rows={"x": "r0"})["error"] == "not_read"


def test_missing_threshold_is_not_reported_as_absent_from_the_book():
    rows = [
        row(S, 2, "Покрытие", ["1.1", "1.4", "1.5"], hints={"unit": "ratio"}),
        row(S, 3, "Выполнение", ["да", "да", "да"]),
        row(S, 8, "Минимум покрытия", [None] * 3,
            cells=[{"addr": "B8", "role": "value", "header": "Значение", "cached_value": "1.2"}]),
    ]  # fmt: skip
    links = [(f"{S}!C3", 'IF(C2>=$B$8,"да","нет")')]
    parser = TraceParser(rows, links, {})
    parser.graph["links"][0]["refs"] = [f"{S}!C2", f"{S}!B8"]
    toolbox = Toolbox(parser, "j", TODAY)
    loaded = asyncio.run(load_book(parser, "j"))
    check = {"code": "F07", "title": "t", "status": "РАССЧИТАНО", "detail": "1.1; порог не задан"}
    out = toolbox._report(loaded, [check]).build(0)
    assert "не задан" not in out["checks"][0]["detail"] and "вводных" in out["checks"][0]["detail"]
    assert out["thresholds_in_formulas"] == [f"«Покрытие» >= {S}!B8 = 1.2 («Минимум покрытия»)"]


def test_only_indicators_are_thresholds_and_checked_rows_go_first():
    ratio = {"unit": "ratio"}
    value = {"addr": "B9", "role": "value", "header": "Значение", "cached_value": "1.2"}
    rows = [
        row(S, 2, "Номер года", ["2025", "2026", "2027"], hints=ratio),
        row(S, 3, "Флаг стройки", ["1", "0", "0"], hints=ratio),
        row(S, 4, "Выручка", ["5", "7", "9"]),
        *(row(S, n, f"Прочее {n}", ["2", "3", "5"], hints=ratio) for n in (5, 6, 7, 8)),
        row(S, 9, "Минимум", [None] * 3, cells=[value]),
        row(S, 10, "Покрытие", ["1.1", "1.4", "1.5"], hints=ratio),
    ]
    links = [(f"{S}!F{n}", f"IF(C{n}<=$B$9,1,0)") for n in (2, 3, 4, 5, 6, 7, 8, 10)]
    parser = TraceParser([*rows, empty(11, "x")], [], {})
    parser.graph["links"] = [{"cell": c, "formula": f, "refs": []} for c, f in links]
    loaded = asyncio.run(load_book(parser, "j"))
    check = {"code": "F07", "title": "t", "status": "РАССЧИТАНО", "detail": "порог не задан"}
    toolbox = Toolbox(parser, "j", TODAY)
    for found_by in ({"cells": [f"{S}!D10"]}, {"rows": {"X": {"row_key": rows[-1]["row_key"]}}}):
        said = toolbox._report(loaded, [{**check, **found_by}]).build(0)["thresholds_in_formulas"]
        assert said[0].startswith("«Покрытие»") and len(said) == 4
        assert all("Прочее" in line for line in said[1:])


def test_row_without_unit_is_an_indicator_only_with_fractions():
    none = {"unit": None}
    value = {"addr": "B9", "role": "value", "header": "Значение", "cached_value": "1.2"}
    values = (["1.1", "1.4", "1.5"], ["4", "4", "9"], ["2025", "2026", "2027"], ["1", "0", "0"])
    rows = [row(S, n, f"Ряд {n}", v, hints=none) for n, v in enumerate(values, 2)]
    rows += [row(S, 6, "Деньги", ["1.5", "2.5", "3.5"]),
             row(S, 9, "Минимум", [None] * 3, cells=[value])]  # fmt: skip
    parser = TraceParser(rows, [], {})
    parser.graph["links"] = [
        {"cell": f"{S}!F{n}", "formula": f"IF(C{n}>=$B$9,1,0)", "refs": []} for n in range(2, 7)
    ]
    loaded = asyncio.run(load_book(parser, "j"))
    assert _thresholds(loaded, set()) == [f"«Ряд 2» >= {S}!B9 = 1.2 («Минимум»)"]
