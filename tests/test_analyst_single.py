"""Значение строки, не привязанное к периоду: по тесту на класс. Только синтетика."""

import asyncio
import json
import logging

import pytest

from finance_context_agent.analyst import defects
from finance_context_agent.analyst.book import load_book
from finance_context_agent.analyst.tools import RESULT_LIMIT, Toolbox
from tests.test_analyst_book import BookParser, row, year_axis
from tests.test_analyst_loop import OK, Model, calls, content, plan, say
from tests.test_analyst_loop import run as turn
from tests.test_analyst_tools import TODAY

IN, FLOW, TITLE = "Условия", "Поток", "Обложка"


def cell(address, value, header="Значение", role="value"):
    return {"addr": address, "role": role, "header": header, "cached_value": value}


def single(line, label, *cells, hints=None, **extra):
    hints = hints or {"unit": None}
    return row(IN, line, label, [None] * 3, hints=hints, cells=list(cells), **extra)


def book(*rows, links=()):
    money = {"unit": "money", "currency": "RUB", "scale": "m"}
    rows = rows or (
        single(2, "Число кроватей", cell("C2", "84"), cell("B2", "шт.", None, "unit")),
        single(3, "Отчисления", cell("C3", "0.3"), hints={"unit": "rate"}),
        single(4, "Порог покрытия", cell("C4", "1.2")),
        single(5, "Вклад пайщика", cell("C5", "300"), hints=money),
        single(6, "Приведённый эффект", cell("C6", "-15", "Всего"),
               cell("D6", "0", "Доля пайщиков"), cell("E6", "#DIV/0!", "Сценарий")),
        single(7, "Способ оплаты", cell("C7", "аванс"), cell("F7", "см. договор", None, "note")),
        single(8, "Дата ввода", cell("C8", "2027-03-01")),
        single(9, "Скрытый лимит", cell("C9", "5"), hidden=True),
        row(FLOW, 2, "Поступления", ["100", "200", "300"], cells=[cell("H2", "600", "Всего")]),
        row(FLOW, 3, "Покрытие", ["1.1", "1.4", "1.5"], hints={"unit": "ratio"}),
    )
    parser = BookParser([year_axis(IN), year_axis(FLOW)], list(rows), links)
    parser.context["workbook"] = {"sheets": [TITLE, IN, FLOW]}
    return parser


def run(toolbox, name, **args):
    result = asyncio.run(toolbox.run(name, args))
    assert len(json.dumps(result, ensure_ascii=False)) <= RESULT_LIMIT
    return result


def box(parser=None):
    return Toolbox(parser or book(), "j", TODAY)


def test_single_values_are_data_for_every_tool(caplog):
    caplog.set_level(logging.INFO)
    loaded = asyncio.run(load_book(book(), "j"))
    assert loaded.row("r0").points == () and loaded.row("r0").unit_text == "шт."
    assert loaded.row_of(f"{IN}!C2") == "r0" and loaded.value(f"{IN}!C2") == 84
    assert "single_values=12 " in caplog.text and "sheets_without_rows=1" in caplog.text

    found = run(box(), "find_rows", queries=["кроватей"])["rows"][0]
    assert found["values_without_period"] == [["Значение", 84, "C2"]] and "first" not in found
    got = run(box(), "read_rows", rows=["r4", "r5", "r1", "r8"], period={"keys": ["2019"]})["rows"]
    assert got[0]["values_without_period"] == [
        ["Всего", -15, "C6"], ["Доля пайщиков", 0, "D6"], ["Сценарий", None, "E6", "#DIV/0!"]]
    assert got[1]["values_without_period"] == [
        ["Значение", None, "C7", "аванс"], ["F", None, "F7", "см. договор", "примечание"]]
    assert got[2]["unit"] == "доля (0.12 = 12%)"
    assert got[3]["points"][-1][1] == 200 and got[3]["values_without_period"][0][1] == 600

    twins = book(single(2, "Лимит", cell("C2", "1")), single(3, "Лимит", cell("C3", "2")))
    assert len(run(box(twins), "find_rows", queries=["лимит"])["rows"]) == 2
    ranked = run(box(), "rank_rows", by="value", sheet=IN, period={"keys": ["2019"]})
    assert ranked["groups"] == [] and ranked["skipped"]
    linked = book(
        single(2, "База", cell("C2", "10")), single(3, "Итог", cell("C3", "20")),
        links=[(f"{IN}!C3", "C2*2", [f"{IN}!C2"])],
    )  # fmt: skip
    traced = run(box(linked), "trace", row="r1", direction="inputs")
    assert traced["start"]["formula"] == "=C2*2" and traced["nodes"][0]["label"] == "База"
    used = run(box(linked), "trace", cell=f"{IN}!C2", direction="used_by")
    assert used["nodes"][0]["value"] == 20
    issue = defects.Issue("K1", "r0", "x", frozenset({f"{IN}!C2"}))
    marked = defects.mark({"rows": [{"ref": "r0"}]}, loaded, [issue])
    assert marked["rows"][0]["known_issues"] == ["K1"]


def test_calc_takes_single_value_as_constant():
    toolbox = box()

    def calc(expression, **rows):
        return run(toolbox, "calc", expression=expression, rows=rows)

    assert [p[1] for p in calc("a / b", a="r3", b="r8")["points"]] == [3, 1.5, 1]
    assert [p[1] for p in calc("x < t", x="r9", t="r2")["points"]] == [1, 0, 0]
    assert calc("x * (1 + s)", x="r8", s="r1")["points"][0][1] == 130
    assert calc("x + y", x=f"{IN}!C6", y=f"{FLOW}!H2")["points"][0][1] == 585
    added = calc("x + v", x="r8", v="r3")
    assert added["points"][0][1] == 400 and any("в каждом периоде" in n for n in added["notes"])
    assert calc("x + 5", x="r8")["error"] == "number_per_period"
    errors = [calc("x * 2", x=ref)["error"] for ref in ("r4", "r5", f"{IN}!E6", f"{IN}!Z99")]
    assert errors == ["several_values", "several_values", "not_a_number", "unknown_ref"]


def answered(text, question, tool=("read_rows", {"rows": ["r0"]}), kind="", need="value"):
    step = calls(say(text, (1, ["t1"])))
    seen = OK
    if kind:  # взгляд выписал фразу ответа дословно
        said = {"claim": text.rstrip("."), "kind": kind, "row": "", "from": "", "to": ""}
        seen = content(json.dumps({"statements": [said]}, ensure_ascii=False))
    model = Model(calls(plan((question[:-1], need)), tool), *[step, seen] * 3)
    return turn(model, question, parser=book())


def test_single_value_proves_a_number_and_refutes_absence():
    for ref, text in (
        ("r0", "Число кроватей - 84."),
        ("r1", "Отчисления - 30%."),
        ("r3", "Вклад пайщика - 300 млн руб."),
        ("r2", "В 2019 году порог покрытия равен 1,2."),
    ):
        reply = answered(text, "Что за значение?", ("read_rows", {"rows": [ref]}))
        assert text in reply.text and not reply.gaps and TITLE not in reply.text
        assert reply.citations[0]["cell"].startswith(IN)
    denied = "Искал по названию. Число кроватей в книге отсутствует."
    reply = answered(denied, "Сколько кроватей?", ("find_rows", {"queries": ["кроватей"]}))
    assert "absence" in reply.gaps


def test_unread_sheet_is_not_absence():
    overview = run(box(), "book_overview")
    assert overview["unread_sheets"] == [TITLE] and "неизвестно" in overview["unread_note"]
    assert overview["sheets"][0]["rows_with_numbers"] == 6
    assert overview["sheets"][0]["rows_without_periods"] == 8 and overview["without_value"] == {}
    assert run(box(), "find_rows", queries=["дивиденды"])["unread_sheets"] == [TITLE]
    assert run(box(), "find_rows", queries=["x"], sheet=TITLE)["error"] == "unread_sheet"


SEARCH = ("find_rows", {"queries": ["дивиденды"]})


@pytest.mark.parametrize(
    ("kind", "need", "text", "said"),
    [("absent", "value", "Дивидендов тут не предусмотрено.", "что на них, неизвестно"),
     ("", "not_in_book", "Дивиденды не нашлись.", "что на них, неизвестно"),
     # Ноль за период - не «нет в книге», и слова сами по себе оговорку не ставят.
     ("zero", "value", "Дивидендов за 2019 год в книге нет.", ""),
     ("", "value", "Поступления соответствуют заявленному в книге.", "")],
)  # fmt: skip
def test_the_unread_caveat_follows_the_extracted_statement(kind, need, text, said):
    reply = answered(text, "Что с дивидендами?", SEARCH, kind, need)
    assert (f"«{TITLE}»" in reply.text) is bool(said) and said in reply.text


def test_our_own_cut_note_does_not_bring_the_caveat():
    text = "Число кроватей - 84. Вклад пайщика равен 987 654."
    reply = answered(text, "Сколько кроватей?")
    assert "[убрано:" in reply.text and TITLE not in reply.text
