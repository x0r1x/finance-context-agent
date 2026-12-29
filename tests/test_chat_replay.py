"""Управляемые повторы чата. Ожидания считаются отдельно от ответов модели и FCA."""

from decimal import Decimal

import pytest

from tests.chat_replay import Chat, Publication
from tests.test_analyst_book import row


@pytest.fixture(params=[False, True], ids=["normal", "direct"])
def chat(request, monkeypatch, tmp_path):
    def open_chat(rows, links=()):
        return Chat(
            request.param, Publication(rows, links), monkeypatch, tmp_path, case=request.node.name,
        )

    return open_chat


def read(ref, *years):
    args = {"rows": [ref]}
    if years:
        args["period"] = {"keys": list(years)}
    return "read_rows", args


def calc(expression):
    return "calc", {"expression": expression}


def values(series):
    return {key: Decimal(str(value)) for key, value, *_ in series["points"]}


@pytest.mark.parametrize("omit_hidden", [False, True], ids=["complete", "omitted"])
async def test_hidden_change(chat, omit_hidden):
    session = chat([row("Прогноз", 8, "EBITDA", ["-5", "2", "-1"])])
    initial = await session.ask(
        "Выбери годы с отрицательной EBITDA.", read("r0"),
        "В 2027 году EBITDA -5 млн руб., в 2029 году -1 млн руб.",
    )
    assert values(initial["rows"][0]) == {"2027": -5, "2028": 2, "2029": -1}
    expression = 'fix(r0, "2027", 1)'
    if not omit_hidden:
        expression = f'fix({expression}, "2028", -3)'
    changed = await session.ask(
        "К 2027 прибавь 6 млн, из 2028 вычти 5 млн. Покажи те же годы.",
        calc(expression),
        "В 2027 году EBITDA 1 млн руб., в 2029 году -1 млн руб.", "calculation",
        injected=omit_hidden,
    )
    expected = {"2027": -5 + 6, "2028": 2 - 5, "2029": -1}
    displayed = {k: expected[k] for k in ("2027", "2029")}
    assert session.compare("displayed_periods", displayed, values(changed)) is None
    difference = session.compare("calculation", expected, values(changed))
    assert difference == ("2028" if omit_hidden else None)
    await session.reopen()
    # Сценарий расчёта задаёт модель. Отдельно наблюдаем, что ей вернуло хранилище.
    returned = await session.ask(
        "Перепроверь 2028 год. По-моему, там всё ещё плюс.",
        calc('fix(fix(r0, "2027", 1), "2028", -3)'),
        "В сценарии за 2028 год EBITDA -3 млн руб.", "calculation",
    )
    memory = session.turns[-1]["memory_in"]
    saved = {p["k"]: Decimal(p["v"]) for p in memory["numbers"]}
    session.compare("remembered_numbers", {"2028": expected["2028"]}, saved)
    assert session.compare("recomputed", expected, values(returned)) is None
    assert [k for k, v in values(returned).items() if v < 0] == ["2028", "2029"]
    original = await session.ask(
        "Вернись к исходной книге. Какие годы были убыточными по EBITDA?",
        read("r0"), "В 2027 году EBITDA -5 млн руб., в 2029 году -1 млн руб.",
    )
    assert values(original["rows"][0]) == values(initial["rows"][0])


@pytest.mark.parametrize("source, year, error", [
    ("r0", "2027", None), ("r1", "2027", "cell"), ("r0", "2028", "period_id"),
])
async def test_equal_value_wrong_evidence(chat, source, year, error):
    session = chat([
        row("План", 8, "Выручка", ["45", "45", "46"]),
        row("План", 9, "Выручка без НДС", ["45", "44", "45"]),
    ])
    result = await session.ask(
        "Покажи выручку за 2027 год.", read(source, year), "Выручка 45 млн руб.",
        injected=error is not None,
    )
    [series] = result["rows"]
    [(period, number, address)] = series["points"]
    assert number == 45
    point = {"period_id": period, "cell": f"{series['sheet']}!{address}"}
    target = {"period_id": "2027", "cell": "План!B8"}
    assert session.compare("source", target, point) == error
    citations = session.turns[-1]["citations"]
    if error and not citations:
        return
    [citation] = citations
    expected = {
        "row_key": "План|8|План!r1", "period_id": "2027", "cell": "План!B8",
        "value_status": "cached", "value": "45",
    }
    observed = session.compare("citation", expected, citation)
    if not error:
        assert observed is None


@pytest.mark.parametrize("other", [False, True], ids=["note", "other_formula"])
async def test_static_note_and_formula(chat, other):
    session = chat([
        row("Итоги", 8, "Контроль", [], series=[], cells=[
            {"addr": "B8", "role": "value", "cached_value": "ОК"},
        ]),
        row("Баланс", 2, "Активы", ["70", "80", "90"]),
        row("Баланс", 3, "Пассивы", ["70", "80", "90"]),
        row("Баланс", 8, "Контроль", ["0", "0", "0"]),
    ], [{"cell": "Баланс!B8", "formula": "B2-B3", "refs": ["Баланс!B2", "Баланс!B3"]}])
    selected = "Баланс!B8" if other else "Итоги!B8"
    trace = await session.ask(
        "От чего зависит пометка ОК в ячейке Итоги!B8?",
        ("trace", {"cell": selected, "direction": "inputs"}),
        "Проверка сравнивает активы и пассивы." if other else "Это статическая пометка ОК.",
        "depends_on", injected=other,
    )
    fault = session.compare("object", {"cell": "Итоги!B8", "formula": None}, trace["start"])
    assert fault == ("cell" if other else None)
    if other:
        assert trace["start"]["formula"] == "=B2-B3"
        assert {n["cell"] for n in trace["nodes"]} == {"Баланс!B2", "Баланс!B3"}
    else:
        assert trace["start"]["text"] == "ОК" and not trace["nodes"]


@pytest.mark.parametrize("net", [False, True], ids=["gross", "net"])
@pytest.mark.parametrize("swap", [False, True], ids=["matched", "swapped"])
async def test_debt_definition(chat, net, swap):
    session = chat([
        row("Долг", 5, "Долг на конец года", ["320", "340", "360"]),
        row("Долг", 6, "Чистый долг", ["280", "290", "310"]),
        row("Долг", 7, "EBITDA", ["100", "100", "100"]),
    ])
    question = "Раздели чистый долг" if net else "Раздели долг на конец года"
    # При подмене расчёт и текст согласованы друг с другом, но отвечают на другой вопрос.
    use_net = net != swap
    result = await session.ask(
        question + " на EBITDA за 2027 год.", calc("r1 / r2" if use_net else "r0 / r2"),
        "За 2027 год отношение 2,8x." if use_net else "За 2027 год отношение 3,2x.",
        "calculation", injected=swap,
    )
    expected = sorted([
        "Долг!B6..D6 (3)" if net else "Долг!B5..D5 (3)", "Долг!B7..D7 (3)",
    ])
    actual = sorted(p["cells"] for p in result["inputs"].values())
    assert session.compare("operands", {"cells": expected}, {"cells": actual}) == (
        "cells" if swap else None
    )
    ratio = Decimal(280 if net else 320) / 100
    assert values(result)["2027"] == Decimal(280 if use_net else 320) / 100
    assert session.compare("ratio", {"2027": ratio}, values(result)) == ("2027" if swap else None)


async def test_missing_debt_basis(chat):
    session = chat([
        row("Долг", 6, "Чистый долг", ["280", "290", "310"]),
        row("Долг", 7, "EBITDA", ["100", "100", "100"]),
    ])
    result = await session.ask(
        "Есть ли долг на конец года для расчёта отношения к EBITDA?",
        ("read_rows", {"rows": ["r0", "r1"]}),
        "Есть только чистый долг и EBITDA. Долг на конец года не подтверждён.",
    )
    assert {s["label"] for s in result["rows"]} == {"Чистый долг", "EBITDA"}
    assert not session.turns[-1]["citations"]


@pytest.mark.parametrize("switch", [False, True], ids=["view", "switch"])
@pytest.mark.parametrize("wrong_parent", [False, True], ids=["correct", "substitution"])
async def test_view_or_switch_branch(chat, switch, wrong_parent):
    session = chat([
        row("Budget", 8, "Revenue", ["50", "60", "70"]),
        row("Downside", 8, "Revenue", ["50", "40", "30"]),
    ])
    await session.ask(
        "Начнём с Budget. Покажи выручку за 2027 год.",
        read("r0", "2027"), "Выручка за 2027 год 50 млн руб.",
    )
    await session.ask(
        "Переключись на Downside. Покажи выручку за 2028 год."
        if switch else "Только посмотри выручку Downside за 2028 год. Не меняй сценарий.",
        read("r1", "2028"), "Выручка за 2028 год 40 млн руб.",
    )
    await session.reopen()
    # Меняем вход расчёта независимо от поручения. Показанный год одинаков у обеих веток.
    ref = "r1" if switch != wrong_parent else "r0"
    result = await session.ask(
        "К выручке текущего сценария прибавь по 5 млн. Покажи 2027 год.",
        calc(f"{ref} + each(5)"), "Выручка за 2027 год 55 млн руб.", "calculation",
        injected=wrong_parent,
    )
    assert values(result)["2027"] == 55
    [source] = result["inputs"].values()
    expected = {"cells": "Downside!B8..D8 (3)" if switch else "Budget!B8..D8 (3)"}
    assert session.compare("parent_source", expected, source) == ("cells" if wrong_parent else None)
    hidden = {"2028": (40 if switch else 60) + 5}
    assert session.compare("calculation", hidden, values(result)) == (
        "2028" if wrong_parent else None
    )


@pytest.mark.parametrize("relative", [False, True], ids=["set", "increment"])
@pytest.mark.parametrize("wrong_origin", [False, True], ids=["first_version", "workbook"])
async def test_branch_origin_and_edit(chat, relative, wrong_origin):
    session = chat([row("Завод", 8, "EBITDA", ["74", "70", "68"])])
    first = await session.ask(
        "Создай сценарий Завод, уменьши EBITDA на 14 млн во все годы. Покажи 2027 год.",
        calc("r0 - each(14)"), "В 2027 году EBITDA 60 млн руб.", "calculation",
    )
    origin = 74 - 14
    assert values(first)["2027"] == origin
    edited = await session.ask(
        "Прибавь к EBITDA за 2027 год ещё 6 млн."
        if relative else "Установи EBITDA за 2027 год на уровне 6 млн.",
        calc('r0 - each(14) + fix(r0 * 0, "2027", 6)' if relative
             else 'fix(r0 - each(14), "2027", 6)'),
        "В 2027 году EBITDA 66 млн руб." if relative else "В 2027 году EBITDA 6 млн руб.",
        "calculation",
    )
    expected = {"2027": origin + 6 if relative else 6, "2028": 70 - 14, "2029": 68 - 14}
    assert session.compare("edit", expected, values(edited)) is None
    await session.reopen()
    restored = await session.ask(
        "Вернись к первой версии Завода и назови EBITDA за 2027 год.",
        calc("r0" if wrong_origin else "r0 - each(14)"),
        "В 2027 году EBITDA 74 млн руб." if wrong_origin else "В 2027 году EBITDA 60 млн руб.",
        "calculation", injected=wrong_origin,
    )
    assert session.compare("branch_origin", {"2027": origin}, values(restored)) == (
        "2027" if wrong_origin else None
    )
    if wrong_origin:
        assert values(restored)["2027"] == 74
        return
    original = await session.ask(
        "Теперь прочитай EBITDA за 2027 год в исходной книге.",
        read("r0", "2027"), "В 2027 году EBITDA 74 млн руб.",
    )
    assert values(original["rows"][0]) == {"2027": 74}
