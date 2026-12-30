"""Инструменты аналитика поверх синтетической книги."""

import asyncio
import itertools
import json
import logging
from datetime import date
from decimal import Decimal
from types import SimpleNamespace

import pytest

from finance_context_agent.analyst import book as books
from finance_context_agent.analyst import defects, proof, tools
from finance_context_agent.analyst.formula import parse, shape
from finance_context_agent.analyst.series import Point, Series
from finance_context_agent.analyst.tools import ANALYST_TOOLS, RESULT_LIMIT, Toolbox
from finance_context_agent.clients.parser import ParserError
from tests.test_analyst_book import BookParser, row, year_axis

TODAY = date(2026, 6, 1)
SHEET = "Отчёт о прибылях'25 (ОПиУ)"
YEARS = (2018, 2019, 2020)
RATE = {"unit": "rate"}


def cells(line, sheet=SHEET):
    return [f"{sheet}!{c}{line}" for c in "CDE"]


def book():
    rows = [
        row(SHEET, 2, "Выручка", ["100", "150", "200"]),
        row(SHEET, 3, "Себестоимость", ["-60", "-80", "-120"]),
        row(SHEET, 4, "Валовая прибыль", ["40", "70", "80"], label_path=["Итоги"]),
        row(SHEET, 5, "Коммерческие расходы", ["-5", "-6", "-7"]),
        row(SHEET, 6, "Ставка налога", ["0.2", "0.2", "0.25"], hints=RATE),
        row("Копия", 2, "Выручка", ["100", "150", "200"], axis_id="c"),
        row("План", 2, "Выручка", ["110", "160", "210"], axis_id="p"),
        row(SHEET, 7, "Прочее", ["#DIV/0!", None, None], ["cached", "empty", "empty"]),
    ]
    links = []
    for col, cell in zip("CDE", cells(4), strict=True):
        links.append((cell, f"{col}2+{col}3", [f"{SHEET}!{col}2", f"{SHEET}!{col}3"]))
    axes = [year_axis(SHEET, YEARS), year_axis("Копия", YEARS, axis_id="c")]
    return BookParser([*axes, year_axis("План", YEARS, axis_id="p")], rows, links)


def box(parser=None, today=TODAY):
    return Toolbox(parser or book(), "j", today)


def run(toolbox, name, **args):
    result = asyncio.run(toolbox.run(name, args))
    assert len(json.dumps(result, ensure_ascii=False)) <= RESULT_LIMIT
    return result


def test_schemas_are_closed():
    names = [t["function"]["name"] for t in ANALYST_TOOLS]
    assert names == [
        "find_rows", "read_rows", "rank_rows", "calc", "trace", "book_overview", "check", "audit",
    ]  # fmt: skip
    assert all(t["function"]["parameters"]["additionalProperties"] is False for t in ANALYST_TOOLS)


@pytest.mark.parametrize("query", ["выручка", "Выручки", "выручк", "ВЫРУЧКА за год", "вырчука"])
def test_find_tolerates_case_ending_and_typo(query):
    found = run(box(), "find_rows", queries=[query])
    assert found["rows"][0]["label"] == "Выручка"


def test_find_collapses_equal_rows_and_flags_same_label_with_other_values():
    rows = run(box(), "find_rows", queries=["выручка"])["rows"]
    assert [r["ref"] for r in rows] == ["r0", "r6"]
    assert rows[0]["same_values_in"] == ["r5 Копия"]
    assert all(r["same_label_other_values"] for r in rows)
    assert rows[0]["first"] == ["2018", 100] and rows[0]["last"] == ["2020", 200]
    assert rows[0]["unit"] == "млн RUB"


def test_find_by_sheet_with_apostrophe_and_yo():
    found = run(box(), "find_rows", queries=["себестоимость"], sheet="Отчет о прибылях'25 (ОПиУ)")
    assert [r["ref"] for r in found["rows"]] == ["r1"]
    assert run(box(), "find_rows", queries=["x"], sheet="Нет")["error"] == "unknown_sheet"


def test_find_puts_all_zero_row_after_the_filled_one():
    rows = [row("S", 2, "EBITDA", ["0", "0", "0"]), row("S", 3, "EBITDA", ["1", "2", "3"])]
    found = run(box(BookParser([year_axis("S")], rows)), "find_rows", queries=["ebitda"])
    assert [r["ref"] for r in found["rows"]] == ["r1", "r0"]


def test_find_nothing_advises_other_names_and_shows_sections():
    found = run(box(), "find_rows", queries=["дивиденды акционерам"])
    assert found["rows"] == [] and "по-английски" in found["note"]
    assert found["sections"][SHEET] == ["Итоги"] and "nearest_labels" not in found


def test_read_rows_gives_values_addresses_formula_and_composition():
    toolbox = box()
    got = run(toolbox, "read_rows", rows=["r2"])["rows"][0]
    assert got["ref"] == "r2"
    assert got["points"] == [["2018", 40, "C4"], ["2019", 70, "D4"], ["2020", 80, "E4"]]
    assert got["formula"] == {"at": "2018", "text": "=C2+C3"}
    assert got["made_of"]["text"] == "+ Выручка; + Себестоимость"
    assert got["stats"]["change"] == 40
    assert "formula_changes" not in got


def test_read_rows_with_period_and_series_of_result_is_reusable():
    toolbox = box()
    first = run(toolbox, "read_rows", rows=["r0"], period={"keys": ["2019", "2020"]})
    assert first["id"] == "t1"
    assert [p[0] for p in first["rows"][0]["points"]] == ["2019", "2020"]
    total = run(toolbox, "calc", expression="a + b", rows={"a": "t1.r0", "b": "r1"})
    assert [p[1] for p in total["points"]] == [40, 70, 80]
    share = run(toolbox, "calc", expression="x / y", rows={"x": "t2.result", "y": "r0"})
    assert share["id"] == "t3" and share["points"][-1][1] == 0.4
    assert run(toolbox, "calc", expression="x", rows={"x": "t9.result"})["error"] == "unknown_ref"


def test_formula_change_and_hardcode_are_named():
    rows = [row("S", 2, "a", ["1", "2", "3"]), row("S", 3, "b", ["1", "7", "3"])]
    links = [("S!C3", "C2", ["S!C2"]), ("S!E3", "E2*1", ["S!E2"])]
    got = run(box(BookParser([year_axis("S")], rows, links)), "read_rows", rows=["r1"])["rows"][0]
    assert got["formula_changes"] == [["2019", "число без формулы"], ["2020", "=E2*1"]]


def test_error_and_empty_are_not_zero():
    got = run(box(), "read_rows", rows=["r7"])["rows"][0]
    assert got["points"][0] == ["2018", None, "C7", "ошибка в ячейке"]
    assert got["without_value"] == {"ошибка в ячейке": 1, "пусто": 2}
    assert run(box(), "rank_rows", by="value", rows=["r7"])["skipped"] == {"нет чисел в периоде": 1}


def test_saved_row_series_keeps_statuses():
    toolbox = box()
    run(toolbox, "read_rows", rows=["r7"])
    again = run(toolbox, "read_rows", rows=["t1.r7"])["rows"][0]
    assert again["without_value"] == {"ошибка в ячейке": 1, "пусто": 2}


def test_rank_groups_units_and_keeps_totals_apart():
    ranked = run(box(), "rank_rows", by="value", sheet=SHEET)
    money = next(g for g in ranked["groups"] if g["group"].startswith("деньги"))
    assert [m["label"] for m in money["top"]] == [
        "Выручка",
        "Коммерческие расходы",
        "Себестоимость",
    ]
    assert money["totals_apart"][0]["total_of"] == ["r0", "r1"]
    assert any(g["group"].startswith("ставки") for g in ranked["groups"])
    with_totals = run(box(), "rank_rows", by="value", sheet=SHEET, include_totals=True)
    top = with_totals["groups"][0]["top"]
    assert [m["label"] for m in top][:2] == ["Выручка", "Валовая прибыль"]


def test_rank_by_change_where_order_and_scale():
    ranked = run(
        box(), "rank_rows", by="change", sheet=SHEET, order="asc", where={"op": "<", "value": 0}
    )
    assert [m["label"] for m in ranked["groups"][0]["top"]] == [
        "Себестоимость",
        "Коммерческие расходы",
    ]

    def money(currency, scale):
        return {"unit": "money", "currency": currency, "scale": scale}

    rows = [
        row("S", 2, "в тысячах", ["5000"], hints=money("RUB", "k")),
        row("S", 3, "в миллионах", ["2"], hints=money("RUB", "m")),
        row("S", 4, "в долларах", ["9"], hints=money("USD", "m")),
    ]
    ranked = run(box(BookParser([year_axis("S", (2020,))], rows)), "rank_rows", by="value")
    assert [[m["label"] for m in g["top"]] for g in ranked["groups"]] == [
        ["в тысячах", "в миллионах"],
        ["в долларах"],
    ]


def test_rank_section_and_bad_period():
    ranked = run(box(), "rank_rows", by="max", section="итоги")
    assert ranked["groups"][0]["top"][0]["value"] == 80
    assert run(box(), "rank_rows", by="value", section="нет такого")["error"] == "unknown_section"
    assert run(box(), "rank_rows", by="value", period={"мусор": 1})["error"] == "bad_period"
    assert run(box(), "rank_rows", by="value", period={"keys": ["1999"]})["error"]


def test_trace_inputs_and_used_by():
    toolbox = box()
    traced = run(toolbox, "trace", row="r2", direction="inputs")
    assert traced["start"]["cell"] == f"{SHEET}!E4" and traced["start"]["formula"] == "=E2+E3"
    assert [(n["label"], n["sign"], n["value"]) for n in traced["nodes"]] == [
        ("Выручка", "+", 200),
        ("Себестоимость", "+", -120),
    ]
    quoted = "'" + SHEET.replace("'", "''") + "'!C2"
    used = run(toolbox, "trace", cell=quoted, direction="used_by")
    assert [n["ref"] for n in used["nodes"]] == ["r2"]
    hard = run(toolbox, "trace", row="r0", direction="inputs")
    assert hard["nodes"] == [] and "введено числом" in hard["note"]


def test_used_by_says_when_offset_hides_dependencies():
    rows = [row("S", 2, "a", ["1"]), row("S", 3, "b", ["1"])]
    links = [("S!C3", "OFFSET(C2,0,0)", [])]
    toolbox = box(BookParser([year_axis("S", (2020,))], rows, links))
    assert "OFFSET" in run(toolbox, "trace", row="r0", direction="used_by")["incomplete"]
    assert "incomplete" not in run(box(), "trace", row="r0", direction="used_by")


def test_trace_range_constants_outside_rows_cycle_and_node_limit():
    rows = [row("S", n, f"статья {n}", ["1"]) for n in range(2, 302)]
    rows.append(row("S", 302, "итого", ["300"]))
    links = [
        ("S!C302", "SUM(C2:C301)*1.2-Z9", ["S!C2:C301", "S!Z9"]),
        ("S!C2", "C302", ["S!C302"]),
    ]
    toolbox = box(BookParser([year_axis("S", (2020,))], rows, links))
    traced = run(toolbox, "trace", row="r300", direction="inputs", depth=4)
    assert traced["start"]["constants"] == [1.2]
    assert "ещё не менее" in traced["nodes_not_shown"] and traced["truncated"]
    assert traced["nodes"][0]["cell"] == "S!C2"
    cycle = run(toolbox, "trace", cell="S!C2", direction="inputs", depth=4)
    assert any(n.get("cycle") for n in cycle["nodes"])
    unknown = run(toolbox, "trace", cell="S!Z9", direction="used_by")
    assert unknown["start"]["note"] == "вне строк книги, значение не прочитано"


@pytest.mark.parametrize(
    "args",
    [
        {"row": "r2"},
        {"direction": "inputs"},
        {"row": "r2", "cell": "S!A1", "direction": "inputs"},
        {"row": "r2", "direction": "up"},
        {"row": "r2", "direction": "inputs", "depth": 5},
        {"row": "r2", "direction": "inputs", "depth": True},
        {"row": "r2", "direction": "inputs", "extra": 1},
        {"row": 2, "direction": "inputs"},
    ],
)
def test_bad_arguments_are_errors_with_a_hint(args):
    result = asyncio.run(box().run("trace", args))
    assert result["error"] == "bad_args" and result["message"] and result["hint"]


def test_unknown_tool_ref_and_cell():
    assert run(box(), "drop_book")["error"] == "unknown_tool"
    assert run(box(), "read_rows", rows=["r99999"])["error"] == "unknown_ref"
    assert run(box(), "trace", cell="X!A1", direction="inputs")["error"] == "unknown_cell"
    assert run(box(), "find_rows", queries=[])["error"] == "bad_args"


def test_overview():
    over = run(box(), "book_overview")
    first = over["sheets"][0]
    assert first["sheet"] == SHEET and first["rows"] == 6
    assert first["periods"] == ["year: 2018..2020 (3)"]
    assert over["without_value"] == {"ошибка в ячейке": 1, "пусто": 2}
    assert first["sections"] == ["Итоги"]


def test_2500_rows_and_ten_sheets_fit_the_limit():
    names = [f"Лист {n}" for n in range(10)]
    rows, axes = [], []
    for n, name in enumerate(names):
        axes.append(year_axis(name, range(2000, 2040), axis_id=name))
        for line in range(2, 252):
            label = "Выручка по продукту с очень длинным названием " * 3 + str(line % 50)
            values = [str(n * 1000 + line + i) for i in range(40)]
            rows.append(row(name, line, label, values, axis_id=name, label_path=["Раздел " * 20]))
    toolbox = box(BookParser(axes, rows))
    assert run(toolbox, "find_rows", queries=["выручка продукт"], limit=30)["rows"]
    read = run(toolbox, "read_rows", rows=[f"r{n}" for n in range(10)])
    assert read["truncated"] and read["hint"] and len(read["rows"]) == 10
    for item in read["rows"]:
        shown = [p[0] for p in item["points"]]
        assert shown[0] == "2000" and shown[-1] == "2039"
        assert item["keys"] == "2000..2039 (40)" and item["values_truncated"]
    every = {"keys": [str(y) for y in range(2000, 2040)]}
    some = run(toolbox, "read_rows", rows=["r10", "r11"], period=every)
    assert len(some["rows"]) == 2
    wide = run(box(BookParser(axes, rows)), "read_rows", rows=[f"r{n}" for n in range(4)])
    assert wide["truncated"] and "2001" in wide["rows"][0]["all_keys"]
    assert run(toolbox, "rank_rows", by="value", limit=25)["groups"]
    assert run(toolbox, "book_overview")["sheets"]


def test_evidence_holds_only_what_the_model_saw():
    toolbox = box()
    run(toolbox, "read_rows", rows=["r0"])
    run(toolbox, "calc", expression="a * 2", rows={"a": "r0"})
    records = toolbox.evidence()
    assert {(r["cell"], r["value"]) for r in records if r["cell"]} >= {
        (f"{SHEET}!C2", Decimal(100)),
        (f"{SHEET}!E2", Decimal(200)),
    }
    assert any(r["computed"] and r["value"] == 400 and r["ref"] == "t2" for r in records)
    assert not any(r["value"] == -120 for r in records)


def test_repeat_is_marked_cached_and_logs_carry_no_content(caplog):
    parser = book()
    toolbox = box(parser)
    caplog.set_level(logging.INFO, logger="finance_context_agent.analyst")
    first = run(toolbox, "find_rows", queries=["выручка"])
    again = run(toolbox, "find_rows", queries=["выручка"])
    assert again == {**first, "repeated": True} and parser.calls == 1
    run(toolbox, "read_rows", rows=["r0"])
    assert "analyst repeat tool=find_rows" in caplog.text
    assert "analyst tool=read_rows outcome=ok" in caplog.text
    assert "ыручка" not in caplog.text and "ОПиУ" not in caplog.text


def test_parser_failure_and_code_bug_stay_inside(monkeypatch, caplog):
    parser = book()
    parser.error = ValueError("секрет 123")
    assert run(box(parser), "book_overview")["error"] == "bad_book"

    def broken(*_args):
        raise RuntimeError("секрет 123")

    monkeypatch.setattr(Toolbox, "_book_overview", broken)
    assert run(box(), "book_overview")["error"] == "internal"
    assert "reason=RuntimeError" in caplog.text and "секрет" not in caplog.text


def test_cancel_goes_out():
    parser = book()
    parser.delay = 1

    async def go():
        task = asyncio.create_task(box(parser).run("book_overview", {}))
        await asyncio.sleep(0.01)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(go())


def test_formula_parser_signs_roles_functions_and_shape():
    terms, constants = parse("=A1-(B1-'Л 1'!C1)*D1/E1+IF(F1>0,-G1,SUM(H1:H3))")
    assert [(t.ref, t.sign, t.role, t.func) for t in terms] == [
        ("A1", "+", "", ""),
        ("B1", "-", "", ""),
        ("'Л 1'!C1", "+", "", ""),
        ("D1", "-", "×", ""),
        ("E1", "-", "÷", ""),
        ("F1", "+", "", "IF"),
        ("G1", "-", "", "IF"),
        ("H1:H3", "+", "", "IF"),
    ]
    assert constants == ["0"]
    terms, constants = parse("='[2]Прошлый год'!B1-[1]Data!C3+#DIV/0!+#REF!-A1")
    assert [(t.ref, t.sign) for t in terms] == [("A1", "-")] and constants == []
    assert shape("=C2+$D$1", "S!C4") == shape("=E2+$D$1", "S!E4")
    assert shape("=C2", "S!C4") != shape("=C3", "S!C4")


class Traced(BookParser):
    """Парсер, отдающий ячейки вне строк книги по адресу."""

    def __init__(self, *args, cells=(), **kwargs):
        super().__init__(*args, **kwargs)
        self.cells, self.asked = dict(cells), []

    async def trace(self, job_id, origin, *, direction, depth=2, keep=True):
        assert (direction, depth, keep) == ("precedents", 1, False)
        self.asked.append(origin)
        if origin not in self.cells:
            raise ParserError(501, "not_recorded")
        sheet, addr = origin.split("!")
        node = {"sheet": sheet, "addr": addr, "node_type": "input", "formula": None}
        return {"nodes": [{**node, "cached_value": self.cells[origin]}]}


def outside(cells=(), inputs=1):
    refs = [f"S!Z{i + 1}" for i in range(inputs)]
    text = "+".join(r.partition("!")[2] for r in refs)
    links = [(f"S!{c}2", text, refs) for c in "CDE"]
    rows = [row("S", 2, "a", ["7", "7", "7"])]
    return Traced([year_axis("S")], rows, links, cells=cells)


def test_cells_outside_rows_are_read_by_address():
    parser = outside({"S!Z1": "43124.5"})
    toolbox = box(parser)
    traced = run(toolbox, "trace", row="r0", direction="inputs")
    assert traced["nodes"][0]["value"] == 43124.5 and "по адресу" in traced["nodes"][0]["note"]
    read = run(toolbox, "read_rows", rows=["r0"])["rows"][0]
    assert read["inputs_outside_rows"][0]["value"] == 43124.5
    assert parser.asked == ["S!Z1"]
    assert any(e["cell"] == "S!Z1" for e in toolbox.evidence())


def test_unread_outside_cell_stays_honest_and_reads_are_capped(caplog):
    parser = outside(inputs=30)
    traced = run(box(parser), "trace", row="r0", direction="inputs")
    assert "не прочитано" in traced["nodes"][0]["note"] and traced["nodes"][0]["value"] is None
    assert len(parser.asked) == 20
    assert "analyst outside outcome=failed reason=ParserError status=501" in caplog.text


@pytest.mark.parametrize("through_opening", [False, True])
def test_roll_forward_is_not_a_total(through_opening):
    rows = [
        row("S", 2, "на начало", ["10", "15", "18"]),
        row("S", 3, "выдача", ["8", "6", "4"]),
        row("S", 4, "погашение", ["-3", "-3", "-2"]),
        row("S", 5, "на конец", ["15", "18", "20"]),
        row("S", 6, "всего движения", ["5", "3", "2"]),
    ]
    links = []
    for before, col in (("C", "D"), ("D", "E")):
        opening = f"{col}2" if through_opening else f"{before}5"
        if through_opening:
            links.append((f"S!{col}2", f"{before}5", [f"S!{before}5"]))
        links.append((f"S!{col}5", f"{opening}+{col}3+{col}4",
                      [f"S!{opening}", f"S!{col}3", f"S!{col}4"]))  # fmt: skip
        links.append((f"S!{col}6", f"{col}3+{col}4", [f"S!{col}3", f"S!{col}4"]))
    got = run(box(BookParser([year_axis("S")], rows, links)), "rank_rows", by="value")
    totals = [m["label"] for g in got["groups"] for m in g.get("totals_apart", [])]
    assert totals == ["всего движения"]


@pytest.mark.parametrize(
    "formula", ["IF(1,C4*(1+C2),C2+C3)", "SUM(C4,D2:D3)", "C4*C2+D3"],
)
def test_own_previous_value_that_is_not_an_addend_keeps_total(formula):
    rows = [
        row("S", 2, "a", ["1", "2", "3"]),
        row("S", 3, "b", ["4", "5", "6"]),
        row("S", 4, "итог", ["5", "7", "9"]),
    ]
    refs = ["S!C4", "S!C2", "S!C3", "S!D2", "S!D3"]
    text = formula if "D3" in formula else formula + "+D2+D3"
    links = [("S!D4", text, refs)]
    got = run(box(BookParser([year_axis("S", (2019, 2020))], rows, links)), "rank_rows",
              by="value", period={"keys": ["2020"]})  # fmt: skip
    assert [m["label"] for g in got["groups"] for m in g.get("totals_apart", [])] == ["итог"]


def test_own_equality_gives_series_for_calc():
    toolbox = box()
    terms = [{"row": "r0", "sign": "+"}, {"row": "r1", "sign": "+"}]
    ok = run(toolbox, "check", total="r2", terms=terms)["checks"][0]
    assert ok["status"] == "ПРОВЕРЕНО" and ok["rows"]["t"].startswith("r2 ")
    gap = run(toolbox, "calc", expression="g", rows={"g": ok["gap"]["name"]})
    assert [p[1] for p in gap["points"]] == [0, 0, 0]
    previous = run(toolbox, "check", total="r0",
                   terms=[{"row": "r0", "sign": "+", "previous": True}])["checks"][0]
    assert previous["status"] == "НАРУШЕНО"
    assert run(toolbox, "check", total="r0")["error"] == "bad_args"
    assert run(toolbox, "check", codes=["I01"], terms=terms)["error"] == "bad_args"
    assert run(toolbox, "check", codes=["I99"])["error"] == "bad_args"


def test_recall_needs_same_book_label_and_sheet():
    toolbox = box()
    kept = {"ref": "r0", "label": "Выручка", "sheet": SHEET}
    memory = {"job_id": "j", "rows": [kept, {**kept, "ref": "r1"}, {**kept, "ref": "zz"}]}
    assert asyncio.run(toolbox.recall(memory)) == [kept]
    assert asyncio.run(toolbox.recall({**memory, "job_id": "other"})) == []


@pytest.mark.parametrize(
    ("total", "term", "unchecked"),
    [
        (["10", "", "", ""], ["10", "20", "30", "40"], ["2020", "2021", "2022"]),
        (["10", "20", "", ""], ["10", "20", "30", "40"], ["2021", "2022"]),
        (["10", "20", "30", "40"], ["10", "20", "30", ""], ["2022"]),
    ],
)
def test_own_equality_is_proven_only_over_every_period(total, term, unchecked):
    rows = [row("S", 2, "итог", total), row("S", 3, "слагаемое", term)]
    toolbox = box(BookParser([year_axis("S", (2019, 2020, 2021, 2022))], rows, []))
    got = run(toolbox, "check", total="r0", terms=[{"row": "r1", "sign": "+"}])["checks"][0]
    assert got["status"] == "НЕ ПРОВЕРЕНО - ЧАСТИЧНЫЕ ДАННЫЕ"
    said = got["detail"] + " ".join(got.get("skipped") or [])
    assert all(year in said for year in unchecked), said
    one = run(toolbox, "check", total="r0", terms=[{"row": "r1", "sign": "+"}], period="2019")
    assert one["checks"][0]["status"] == "ПРОВЕРЕНО"


def test_a_range_cell_outside_the_rows_is_not_called_empty():
    rows = [row("S", 2, "a", ["7", "7", "7"])]
    links = [(f"S!{c}2", "SUM(Z1:Z3)", ["S!Z1:Z3"]) for c in "CDE"]
    toolbox = box(Traced([year_axis("S")], rows, links, cells={}))
    got = run(toolbox, "trace", row="r0", direction="inputs")
    assert "blank_cells_in_ranges" not in got
    unread = got["unread_cells_in_ranges"]
    assert unread.startswith("3 ") and "не пуст" in unread
    assert toolbox._parser.asked == []


@pytest.mark.parametrize("values", [["1"], ["1", "2"], []])
def test_a_row_shorter_than_its_axis_is_unread_not_empty(values):
    data = row("S", 2, "a", values)
    toolbox = box(BookParser([year_axis("S")], [data]))
    got = run(toolbox, "read_rows", rows=["r0"])["rows"][0]
    assert any("не прочитаны" in note for note in got["period_notes"])
    assert '"пусто"' not in json.dumps(got, ensure_ascii=False)
    found = run(toolbox, "find_rows", queries=["a"])
    assert "чисел нет" not in json.dumps(found, ensure_ascii=False)


def test_a_full_row_has_no_unread_note():
    toolbox = box(BookParser([year_axis("S")], [row("S", 2, "a", ["1", None, "3"])]))
    got = run(toolbox, "read_rows", rows=["r0"])["rows"][0]
    assert "не прочитаны" not in json.dumps(got, ensure_ascii=False)


def variants_book():
    rows = [
        row("П", 2, "DSCR", ["1.24", "1.69", "2"]),
        row("П", 3, "DSCR (без дофинансирования)", ["1.24", "1.04", "2"]),
        row("Р", 2, "DSCR", ["1.24", "1.69", "2"]),
        row("Р", 3, "Выручка", ["5", "6", "7"]),
        row("Р", 4, "Выручка от аренды", ["1", "1", "1"]),
    ]
    return box(BookParser([year_axis("П"), year_axis("Р")], rows, []))


def test_other_variants_of_the_indicator_come_with_their_values():
    got = run(variants_book(), "read_rows", rows=["r0"])["rows"][0]
    (other,) = got["variants"]  # копия с теми же числами вариантом не считается
    assert other["ref"] == "r1" and other["label"] == "DSCR (без дофинансирования)"
    assert [2019, 1.04] in [[int(k), v] for k, v in other["values"]]


def test_a_longer_label_is_not_a_variant():
    got = run(variants_book(), "read_rows", rows=["r3"])["rows"][0]
    assert "variants" not in got


# --- проверки: что сломано и что пропущено доходит до модели -------------------------------------


def finding(code="I10", status="НАРУШЕНО", detail="", **extra):
    return {"code": code, "title": "Проверка", "status": status, "detail": detail,
            "reason": None, "rows": {}, "cells": [], "series": {}, **extra}  # fmt: skip


def reported(checks):
    toolbox = box()
    output = toolbox._report(asyncio.run(toolbox.load()), checks)
    payload, _cut = tools._fit(output.build, output.hint)
    assert len(json.dumps(payload, ensure_ascii=False)) <= RESULT_LIMIT
    return payload


NORM = "расчётная доля: " + "; ".join(f"{y}: 16.0%" for y in range(2000, 2040))


def test_the_broken_part_comes_before_the_long_normal_listing():
    broken = "2039: расчётная 8.0% против заявленной 16.0%"
    detail = f"{NORM} || ни с одной базой не сходится || {broken}"
    shown = reported([finding(detail=detail)] * 6)["checks"][0]["detail"]
    assert "2039: расчётная 8.0% против заявленной 16.0%" in shown
    assert shown.index("8.0%") < shown.find("2000: 16.0%") or "2000: 16.0%" not in shown


@pytest.mark.parametrize(
    "tail",
    [
        " Не проверено: график «А» не разобран; ряд обрывается у части строк: 2020; ещё 2.",
        " Без сверки на краях ряда: 2015–2017, 3 периода.",
        " Часть ячеек не получена: 4.",
        " Строка «Остаток» (Лист, стр. 9) не принята: блок не о долге.",
    ],
)
def test_what_was_not_checked_is_a_field_and_survives_the_cut(tail):
    entry = reported([finding(detail=NORM * 3 + tail)])["checks"][0]
    assert tail.split()[0] in " ".join(entry["skipped"])
    assert tail.split()[0] not in entry["detail"]


def test_fields_of_the_check_win_over_the_text():
    entry = reported([finding(detail="Сходится.", gaps=["нет строки выручки"],
                              edges="2015–2016")])["checks"][0]  # fmt: skip
    assert entry["skipped"] == ["нет строки выручки", "не сверены периоды: 2015–2016"]


def test_passed_checks_keep_one_reason_for_what_they_skipped():
    checks = [finding(code=f"I{i:02d}", status="ПРОВЕРЕНО", detail="Всё сходится.")
              for i in range(1, 7)]  # fmt: skip
    checks[2]["detail"] += " Без сверки на краях ряда: 2015–2017, 3 периода."
    payload = reported(checks)
    assert "I03" not in payload["passed"] and "I01" in payload["passed"]
    assert payload["passed_partly"]["I03"].startswith("Без сверки")


def test_cells_the_parser_did_not_give_are_counted():
    unknown = [f"Лист!A{i}" for i in range(1, 41)]
    payload = reported([finding(unknown=unknown), finding(code="I01", unknown=unknown[:3])])
    assert payload["unread_cells"]["count"] == 40 and len(payload["unread_cells"]["cells"]) <= 8


def test_many_checks_with_many_gaps_count_what_does_not_fit():
    detail = "Всё. Не проверено: " + "; ".join(f"пропуск номер {i} " * 5 for i in range(6)) + "."
    checks = [finding(code=f"I{i:02d}", detail=detail) for i in range(1, 25)]
    payload = reported(checks)
    assert len(payload["checks"]) == 24
    assert all(any("ещё" in g for g in e["skipped"]) or len(e["skipped"]) == 6
               for e in payload["checks"])  # fmt: skip


# --- известная ошибка книги приходит вместе со строкой --------------------------------------------


def defective(monkeypatch, checks, delay=0.0):
    async def collect(parser, job_id, today, cells):
        await asyncio.sleep(delay)
        return checks

    monkeypatch.setattr(defects, "collect", collect)


def warmed(parser=None):
    """Дефекты считаются после первого ответа инструмента: пометки видны со второго."""
    toolbox = box(parser)

    async def prime():
        await toolbox.run("book_overview", {})
        await defects.known(await toolbox.load())

    asyncio.run(prime())
    return toolbox


def typed(cell, value):
    return defects.Defect(cell, "typed", Decimal(value), None)


def test_a_row_built_on_a_defective_cell_carries_the_mark(monkeypatch):
    defective(monkeypatch, [typed(f"{SHEET}!D2", 150)])
    result = run(warmed(), "read_rows", rows=["r0", "r2", "r3"])  # выручка, валовая, расходы
    marks = {r["ref"]: r.get("known_issues") for r in result["rows"]}
    assert marks["r0"] and marks["r2"] == marks["r0"] and marks["r3"] is None
    assert len(result["known_issues"]) == 1
    text = result["known_issues"][0]["text"]
    assert "Выручка" in text and "2019" in text and "150" in text and "не посчитал" in text


def test_find_calc_and_trace_are_marked_too(monkeypatch):
    defective(monkeypatch, [typed(f"{SHEET}!D2", 150)])
    toolbox = warmed()
    assert run(toolbox, "find_rows", queries=["валовая прибыль"])["rows"][0]["known_issues"]
    calc = run(toolbox, "calc", expression="a*2", rows={"a": "r2"}, title="двойная")
    assert calc["known_issues"]
    found = run(toolbox, "trace", row="r2", direction="inputs", period={"keys": ["2019"]})
    assert found["known_issues"]
    other = run(toolbox, "read_rows", rows=["r3"])
    assert "known_issues" not in other


def test_a_period_before_the_defect_is_not_marked(monkeypatch):
    defective(monkeypatch, [typed(f"{SHEET}!D2", 150)])
    one = run(warmed(), "read_rows", rows=["r2"], period={"keys": ["2018"]})
    assert "known_issues" not in one


def test_marks_not_ready_in_time_are_skipped_with_a_log(monkeypatch, caplog):
    defective(monkeypatch, [typed(f"{SHEET}!D2", 150)], delay=5)
    monkeypatch.setattr(defects, "WAIT", 0.05)
    with caplog.at_level(logging.INFO):
        assert "known_issues" not in run(warmed(), "read_rows", rows=["r2"])
    assert "analyst defects skipped reason=not_ready" in caplog.text


def compared(code, status, gap, left, right, cells):
    point = {"cells": cells}
    series = {"gap": {"k": {**point, "value": gap}}, "left": {"k": {**point, "value": left}},
              "right": {"k": {**point, "value": right}}}  # fmt: skip
    return finding(code, status, series=series)


@pytest.mark.parametrize(
    ("code", "kind", "cell", "stands", "expected"),
    [("I16", "total", "Л!R9", 10, 14), ("I10", "rate", "Л!R9", 10, 14),
     ("I03", "carry", "Л!S9", 14, 10)],
)  # fmt: skip
def test_a_broken_comparison_names_the_wrong_cell(code, kind, cell, stands, expected):
    check = compared(code, "НАРУШЕНО", -4, 10, 14, ["Л!R9", "Л!S9"])
    found = defects.from_checks([check])
    assert found == [defects.Defect(cell, kind, Decimal(stands), Decimal(expected))]
    check["status"] = "ПРОВЕРЕНО"
    assert not defects.from_checks([check])


def test_kinds_of_defects_keep_their_own_words():
    found = defects.from_hits(
        [{"label": "Сбор", "values": {"2018": 2018}, "cells": {"2018": "Л!C5"}}],
        [{"cell": "Л!C6", "value": 455, "expected": 418.758, "gap": 0.1, "label": "Чек"},
         {"cell": "Л!C7", "value": 5, "expected": 5, "gap": 0.0, "label": "Ровно"}],
        [{"cell": "Л!C8", "value": -3, "label": "Поток"}],
    )  # fmt: skip
    book_ = asyncio.run(box().load())
    said = {i.text.split("»")[0][1:]: i.text for i in defects.issues(book_, found)}
    assert set(said) == {"Сбор", "Чек", "Поток"}
    assert "номер периода" in said["Сбор"] and "Верной суммы в книге нет" in said["Сбор"]
    assert "по формуле было бы 418.76" in said["Чек"]
    assert "номер" not in said["Чек"] and "нет" not in said["Чек"]
    assert "знак" in said["Поток"] and "вписано" not in said["Поток"]


def test_variants_survive_when_many_rows_are_read():
    item = {"ref": "r1", "label": "A", "sheet": "S", "points": [], "stats": {}, "variants": [{}]}
    assert tools._short_read(item, [], with_keys=False)["variants"]


def test_the_first_tool_result_does_not_wait_for_the_defects(monkeypatch):
    defective(monkeypatch, [typed(f"{SHEET}!D2", 150)])
    assert "known_issues" not in run(box(), "read_rows", rows=["r0"])


def mixed_book():
    keys = ["2024Q1", "2024Q2", "2024Q3", "2024Q4", "2024"]
    cells = ["П!B2", "П!C2", "П!D2", "П!E2", "П!F2"]
    values = ["10", "20", "30", "40", "100"]
    axis = {"id": "a", "grain": "quarter",
            "periods": [{"col": i + 2, "period_key": k, "text": k} for i, k in enumerate(keys)]}
    row = {"row": 2, "label": "Сбор", "series": [{"axis_id": "a", "values": values}]}
    context = {"axes": [axis], "blocks": [{"sheet": "П", "rows": [row]}]}
    links = [{"cell": cells[4], "formula": "SUM(B2:E2)", "refs": ["П!B2:E2"]}]
    return books._build(context, {"links": links})


def test_quarters_and_year_totals_are_different_series():
    book = mixed_book()
    quarters, year = book.row("r0"), book.row("r1")
    assert [p.key for p in quarters.points] == ["2024Q1", "2024Q2", "2024Q3", "2024Q4"]
    assert [p.key for p in year.points] == ["2024"] and year.label == quarters.label
    assert (quarters.grain, year.grain) == ("quarter", "year")
    assert book.row_of("П!F2") == "r1" and book.siblings["r1"] == ("r0",)
    assert book.finer == {"r0"} and book.apart == {"r1"}


@pytest.mark.parametrize(("period", "found"), [(None, 2), ({"keys": ["2024"]}, 1)])
def test_a_read_gives_every_length_of_the_row(period, found):
    tools_box = box()
    book = mixed_book()
    args = {"rows": ["r0"], **({"period": period} if period else {})}
    result = tools_box._read_rows(book, args).build(0)["rows"]
    assert len(result) == found
    sums = [item["stats"].get("sum") for item in result]
    assert 200 not in sums and "200" not in sums
    assert any("отдельно" in note for note in result[0]["period_notes"])


@pytest.mark.parametrize(("value", "said"), [("100", True), ("40", False)])
def test_a_year_is_not_proven_by_its_quarter(value, said):
    book = mixed_book()
    items = [{"value": p.value, "key": p.key, "cell": p.cell, "ref": s.ref, "result": "t1",
              "scale": None, "kind": None, "percent": False} for s in book.rows for p in s.points]
    facts = proof.Facts(items, "сбор", {"2024"}, set(), {"Сбор"}, list(book.rows),
                        rows=list(book.rows), finer=book.finer)  # fmt: skip
    bad, used = facts.support(f"Сбор в 2024 - {value}.")
    assert (not bad and [u["ref"] for u in used] == ["r1"]) is said


def test_keys_of_two_lengths_go_each_to_its_own_series():
    args = {"rows": ["r0"], "period": {"keys": ["2024Q4", "2024"]}}
    result = box()._read_rows(mixed_book(), args).build(0)["rows"]
    assert [[p[0] for p in item["points"]] for item in result] == [["2024Q4"], ["2024"]]


@pytest.mark.parametrize("many", [1, 9])
def test_no_gap_of_a_check_is_lost(many):
    gaps = [f"причина {i}" for i in range(many)]
    checks = [finding(code=f"I{i:02d}", status="ПРОВЕРЕНО", detail="Всё сходится.")
              for i in range(1, 7)]  # fmt: skip
    checks[0].update(gaps=gaps, edges=["2015", "2016"], explained=False)
    checks[1].update(gaps=[], edges=[], explained=True)
    checks[2].update(status="НЕ ПРОВЕРЕНО - НЕДОСТАТОЧНО ДАННЫХ", reason="check_failed",
                     gaps=gaps, edges=[], unknown=["Л!A1"])  # fmt: skip
    payload = reported(checks)
    listed = {entry["code"]: entry for entry in payload["checks"]}
    assert listed["I02"]["explained"] and "I02" not in payload.get("passed", [])
    assert listed["I03"]["reason"] == "check_failed" and payload["unread_cells"]["count"] == 1
    skipped = listed["I03"]["skipped"]
    counted = sum(int(x.split()[1]) if x.startswith("ещё ") else 1 for x in skipped)
    assert counted == many
    partly = payload["passed_partly"]["I01"]
    assert "I01" not in payload.get("passed", []) and (f"ещё {many}" in partly)


def test_a_crowded_audit_names_every_check_and_counts_its_gaps():
    broken = [finding(code=f"I{i:02d}", status="НАРУШЕНО", detail="Расхождение. " * 80)
              for i in range(1, 6)]  # fmt: skip
    partial = [finding(code=f"F{i:02d}", status="НЕ ПРОВЕРЕНО - ЧАСТИЧНЫЕ ДАННЫЕ",
                       detail="Пояснение. " * 80) for i in range(1, 15)]  # fmt: skip
    for check in partial:
        check.update(gaps=["нет строки выручки", "нет строки долга"], edges=[])
    absent = finding(code="I12", status="НЕ ПРИМЕНИМО", detail="Премии не начисляются.")
    payload = reported([*broken, *partial, absent])
    brief = payload["other_checks"]
    assert "Премии не начисляются" in brief.pop("I12")
    assert set(brief) == {c["code"] for c in partial}
    assert all("ещё 1" in text for text in brief.values())


@pytest.mark.parametrize("expression", ["r0@2020", 'at(r0, "2020")'])
def test_calc_takes_a_ref_with_a_period(expression):
    assert "error" not in run(box(), "calc", expression=expression)


def test_calc_of_bare_numbers_is_shown_with_rows():
    rows = [row(SHEET, 2, "PQR", ["1111", "2222", "3333"])]
    toolbox = box(BookParser([year_axis(SHEET, (2019, 2020, 2021))], rows))
    refused = run(toolbox, "calc", expression="3333 - 7")
    assert refused["error"] == "bad_args" and 'at(r0, "2021") - 7' in refused["message"]


def test_calc_names_the_ready_fix_of_a_known_defect(monkeypatch):
    wrong = defects.Defect(f"{SHEET}!D2", "typed", Decimal(999), Decimal(150))
    defective(monkeypatch, [wrong])
    toolbox = warmed()
    calc = run(toolbox, "calc", expression="sum(a)", rows={"a": "r0"})
    assert any('fix(r0, "2019", 150)' in hint for hint in calc["fix_hint"])
    fixed = run(toolbox, "calc", expression='sum(fix(a, "2019", 150))', rows={"a": "r0"})
    assert "fix_hint" not in fixed


@pytest.mark.parametrize(("formula", "hinted"), [("=SUM(C2:C4)", True), ("=sum(C2:C4)", True),
                                                 ("=SUM(C2:C4)/1000", False),
                                                 ("=SUM(C2:C4)-SUM(D2:D4)", False)])  # fmt: skip
def test_the_corrected_total_needs_the_formula_to_be_one_sum(formula, hinted):
    total = Series("r1", "Итого", "PL", (), "year", "money", None, None, None,
                   (Point("2024", "2024", Decimal(500), "PL!C9", formula),))  # fmt: skip

    class Book:
        def used_by(self, cell):
            return ["PL!C9"]

    toolbox = box()
    toolbox.issues = [defects.Issue("K1", "r0", "t", frozenset({"PL!C2", "PL!C9"}),
                                    ((Decimal(100), Decimal(200)),), ("PL!C2",))]  # fmt: skip
    hints = toolbox._fix_hints(Book(), {"a": "r1"}, {"a": total},
                               {"a": {"cells": ["PL!C9"]}}, "a")  # fmt: skip
    assert any("fix(" in hint for hint in hints) is hinted


def i15(status: str = "НАРУШЕНО", left: float = 0.42, right: float = 0.87, flow: str = "PL!C4"):
    cells = ["PL!C9", flow, "PL!C5"]
    point = {"value": left - right, "cells": cells}
    # Остальные годы сходятся: расхождение в меньшей части периодов - дефект ячейки.
    same = {"2020": {"value": 1.5}, "2021": {"value": 1.6}}
    series = {"gap": {"2019": point}, "left": {"2019": {"value": left}, **same},
              "right": {"2019": {"value": right}, **same}}  # fmt: skip
    return {"code": "I15", "status": status, "series": series}


def test_a_ratio_off_its_own_rows_is_a_known_defect():
    (found,) = defects.from_checks([i15()])
    assert (found.cell, found.kind, found.stands, found.expected) == (
        "PL!C9", "ratio", Decimal("0.42"), Decimal("0.87"),
    )  # fmt: skip
    assert "I15" in defects.CODES and "ratio" in defects._ORDER


@pytest.mark.parametrize(
    "check",
    [i15(left=0.8701, right=0.87), i15(status="РАССЧИТАНО"), i15(flow="CF!C4")],
)  # fmt: skip
def test_rounding_an_unbroken_check_or_another_sheet_is_not_a_defect(check):
    assert defects.from_checks([check]) == []


def ratios(*pairs: tuple[float, float]) -> dict:
    """I15 по годам: что стоит в книге и что даёт простое определение."""
    series: dict = {"gap": {}, "left": {}, "right": {}}
    for at, (left, right) in enumerate(pairs):
        year = str(2019 + at)
        series["gap"][year] = {"value": left - right, "cells": [f"PL!C{at}9", f"PL!C{at}4"]}
        series["left"][year], series["right"][year] = {"value": left}, {"value": right}
    return {"code": "I15", "status": "НАРУШЕНО", "series": series}


@pytest.mark.parametrize(
    ("pairs", "kinds"),
    [(((0.42, 0.87), (1.5, 1.5), (1.6, 1.6)), ["ratio"]),
     (((0.42, 0.87), (1.1, 1.5), (1.2, 1.6)), ["method", "method", "method"]),
     # Часть периодов без общей формулы и меньше трёх сверенных - порча ячеек.
     (((0.42, 0.87), (1.1, 1.5), (1.6, 1.6)), ["ratio", "ratio"]),
     (((0.42, 0.87),), ["ratio"]),
     (((1.3, 1.33), (0.87, 0.8749)), [])],
)  # fmt: skip
def test_a_ratio_counted_otherwise_in_most_periods_is_not_called_a_defect(pairs, kinds):
    found = defects.from_checks([ratios(*pairs)])
    assert [d.kind for d in found] == kinds
    assert all(d.stands is not None and d.expected is not None for d in found)


def test_only_checked_codes_are_listed_as_passed():
    checks = [finding(code=f"I{i:02d}", status="ПРОВЕРЕНО", detail="Всё сходится.")
              for i in range(1, 5)]  # fmt: skip
    checks += [finding(code="I12", status="РАССЧИТАНО", detail="Посчитано.", gaps=[], edges=[]),
               finding(code="I13", status="РАССЧИТАНО", detail="Посчитано.",
                       gaps=["нет строки долга"], edges=[]),
               finding(code="I14", status="НЕ ПРИМЕНИМО", detail="дивиденды не выплачиваются")]
    payload = reported(checks)
    assert payload["passed"] == ["I01", "I02", "I03", "I04"]
    assert "passed_partly" not in payload
    calculated = payload["calculated_not_compared"]
    assert set(calculated) == {"I12", "I13"}
    assert all(t.startswith(tools._NOT_COMPARED) for t in calculated.values())
    assert "нет строки долга" in calculated["I13"]
    (inapplicable,) = payload["checks"]
    assert inapplicable["code"] == "I14" and "не выплачиваются" in inapplicable["detail"]
    record = type("R", (), {"tool": "audit", "payload": payload})
    assert proof._has_code(record, "reconcile", "I12")


CODES = [f"I{i:02d}" for i in range(1, 19)] + [f"F{i:02d}" for i in range(1, 15)]


def crowded(broken, passed, partial):
    long = "Строка выручки не сходится с суммой составляющих. " * 10
    gaps = "Не проверено: нет строки долга; нет периодов."
    out = [finding(code=x, detail=long) for x in CODES[:broken]]
    out += [finding(code=x, status="ПРОВЕРЕНО", detail="Всё сходится.")
            for x in CODES[broken : broken + passed]]  # fmt: skip
    out += [finding(code=x, status="НЕ ПРОВЕРЕНО - ЧАСТИЧНЫЕ ДАННЫЕ", detail=f"{long} {gaps}")
            for x in CODES[broken + passed : broken + passed + partial]]  # fmt: skip
    return out


@pytest.mark.parametrize("defective", [0, 8], ids=["plain", "with_cell_defects"])
def test_no_count_of_checks_loses_a_code_or_a_broken_one(defective):
    toolbox = box()
    loaded = asyncio.run(toolbox.load())
    found = [defects.Issue(f"d{i}", f"r{i}", "Дефект формулы. " * 40, frozenset())
             for i in range(defective)]  # fmt: skip
    steps = (0, 1, 3, 6, 10, 14, 20, 26, 32)
    short = ("passed", "passed_partly", "calculated_not_compared", "other_checks")
    for case in itertools.product(steps, steps, steps):
        if sum(case) > len(CODES):
            continue
        checks = crowded(*case)
        output = toolbox._report(loaded, checks)
        toolbox._cell_defects(output, loaded, found)
        payload, _ = tools._fit(output.build, output.hint)
        assert len(json.dumps(payload, ensure_ascii=False)) <= RESULT_LIMIT, case
        entries = {x["code"]: x["status"] for x in payload["checks"]}
        named = set(entries).union(*(payload.get(key) or () for key in short))
        assert named >= {x["code"] for x in checks}, case
        for code in CODES[: case[0]]:
            assert (entries.get(code) or payload["other_checks"][code]) == "НАРУШЕНО", case
        # Нарушенная уходит строкой только после всех менее важных.
        if set(CODES[: case[0]]) - set(entries):
            assert set(entries) <= set(CODES[: case[0]]), case


@pytest.mark.parametrize(
    ("status", "closed"),
    [("НАРУШЕНО", True), ("НЕ ПРИМЕНИМО нет строки", True),
     ("НЕ ПРОВЕРЕНО", False), ("НЕ ПРОВЕРЕНО - ЧАСТИЧНЫЕ ДАННЫЕ", False)],  # fmt: skip
)
def test_a_one_line_entry_proves_the_check_only_if_it_was_checked(status, closed):
    record = SimpleNamespace(tool="audit", args={}, payload={"other_checks": {"I05": status}})
    assert bool(proof.fitting("reconcile", {"t1": record}, "I05")) is closed
