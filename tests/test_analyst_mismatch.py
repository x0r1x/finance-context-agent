"""Отчёт проверок: период расхождения, «посчитан иначе» и непрочитанные пометки. Синтетика."""

import asyncio

from finance_context_agent.analyst import defects
from finance_context_agent.analyst.book import load_book
from finance_context_agent.analyst.tools import Toolbox
from tests.test_analyst_book import BookParser, row, year_axis
from tests.test_analyst_tools import TODAY

S, YEARS = "Свод", tuple(range(2018, 2026))


def check(code, pairs, cells=None):
    """Проверка пакета: ряды left/right/gap, как их отдаёт finance."""
    series = {"left": {}, "right": {}, "gap": {}, "ratio": {}}
    for key, (left, right) in pairs.items():
        cell = (cells or {}).get(key, f"{S}!C2")
        for side, value in (("left", left), ("right", right), ("gap", left - right)):
            series[side][key] = {"value": value, "cells": [cell], "unit": "", "scale": 1}
    return {"code": code, "title": "t", "status": "НАРУШЕНО", "series": series,
            "detail": "«А» не сходится с «Б»: " + "подробности; " * 200}  # fmt: skip


def report(checks, rows=None, links=(), level=0):
    rows = rows or [row(S, 2, "Итог", ["1"] * len(YEARS))]
    parser = BookParser([year_axis(S, YEARS)], rows, list(links))
    toolbox = Toolbox(parser, "j", TODAY)
    book = asyncio.run(load_book(parser, "j"))
    return toolbox._report(book, checks).build(level), toolbox


def test_mismatch_names_periods_from_the_gap_series():
    bad = {2019, 2020, 2023}
    split = {str(y): (100 + (y in bad) * (y - 2000), 100) for y in YEARS}
    solid = {str(y): (100 + (y >= 2020) * 7, 100) for y in YEARS}
    for level in range(4):
        out, _ = report([check("I01", split), check("I03", solid)], level=level)
        first, second = (c["mismatch"] for c in out["checks"])
        assert "3 из 8" in first and "отрезков 2" in first and "2019..2020; 2023" in first
        assert "максимум 23 (2023)" in first
        assert "6 из 8" in second and "подряд" in second and "2020..2025" in second
    # Ключи-ячейки - не периоды: отрезков не называем.
    out, _ = report([check("I16", {f"{S}!C2": (5, 1), f"{S}!D2": (1, 1)})])
    assert out["checks"][0]["mismatch"] == "расхождений 1 из 2 сверенных; максимум 4 (Свод!C2)"


def test_ratio_off_in_every_period_is_counted_otherwise_not_broken():
    cells = {f"По строкам / {y}": f"{S}!{c}2" for y, c in zip(YEARS, "CDEFGHIJ", strict=True)}
    pairs = {f"По строкам / {y}": (0.5, 0.9) for y in YEARS}
    # Рядом тот же период пересчитан по формуле книги и сошёлся: периоды от этого не удваиваются.
    pairs |= {str(y): (0.5, 0.5) for y in YEARS}
    rows = [row(S, 2, "Покрытие", ["0.5"] * len(YEARS), hints={"unit": "ratio"})]
    links = [(f"{S}!C2", "(C3+2000000)/C4", []), (f"{S}!D2", "D3/D4", [])]
    dscr = check("I15", pairs, cells)
    assert {d.kind for d in defects.from_checks([dscr])} == {"method"}
    out, toolbox = report([dscr, check("I10", {str(y): (5, 1) for y in YEARS})], rows, links)
    rate, other = out["checks"]
    assert rate["code"] == "I10" and rate["status"] == "НАРУШЕНО"
    assert other["status"] == "ПОСЧИТАН ИНАЧЕ" and "8 из 8" in other["mismatch"]
    said = other["detail"]
    assert "по книге не решено" in said and "ошибк" not in said
    assert f"{S}!C2: =(C3+2000000)/C4" in said
    assert f"2000000 ({S}!C2)" in said and "справочно" in said and "не сходится с «Б»" not in said
    assert [e["code"] for e in toolbox.errors_found] in ([], ["I10"])
    assert "I15" not in toolbox.passed_codes


def test_broken_cells_are_not_called_another_method():
    """Порча ячеек: меньше трёх сверенных или расходится часть периодов разными формулами."""
    for pairs in ([(14, 1.4)], [(14, 1.4), (0.1, 1.5)], [(9, 1.4)] * 4 + [(1.4, 1.4)] * 2):
        dscr = check("I15", {str(2018 + i): pair for i, pair in enumerate(pairs)})
        assert report([dscr])[0]["checks"][0]["status"] == "НАРУШЕНО", pairs
    # Та же часть периодов, но это одна формула, сдвинутая по столбцам, - правило строки.
    columns = dict(zip(YEARS[:6], "CDEFGH", strict=True))
    pairs = {str(y): (9, 1.4) if y < 2022 else (1.4, 1.4) for y in columns}
    dscr = check("I15", pairs, {str(y): f"{S}!{c}2" for y, c in columns.items()})
    rows = [row(S, 2, "Покрытие", ["9"] * len(YEARS), hints={"unit": "ratio"})]
    for formula, status in (
        ("{c}3/{c}4", "ПОСЧИТАН ИНАЧЕ"),
        ("{c}3/{c}{n}", "НАРУШЕНО"),
        ("{c}3/$H$4", "НАРУШЕНО"),  # протянули с закреплённым периодом
        ("{c}3/$H4", "НАРУШЕНО"),
        ("{c}3/$Z$4", "ПОСЧИТАН ИНАЧЕ"),  # константа вне периодов
        ("{c}3/SUM($C4:{c}4)", "ПОСЧИТАН ИНАЧЕ"),  # накопленным итогом
        ("{c}3/Ввод!$H$4", "ПОСЧИТАН ИНАЧЕ"),
    ):
        links = [(f"{S}!{c}2", formula.format(c=c, n=n), [])
                 for n, c in enumerate(columns.values(), 4)]  # fmt: skip
        assert report([dscr], rows, links)[0]["checks"][0]["status"] == status, formula


def test_a_period_not_compared_breaks_the_run():
    out, _ = report([check("I01", {str(y): (9, 1) for y in (2018, 2019, 2021, 2022)})])
    said = out["checks"][0]["mismatch"]
    assert "отрезков 2" in said and "2018..2019; 2021..2022" in said and "подряд" not in said


def test_each_time_needs_one_sign():
    same, _ = report([check("I01", {"2018": (101, 1), "2019": (101, 1)})])
    assert "каждый раз 100" in same["checks"][0]["mismatch"]
    pairs = {f"{g} / {y}": v for y in (2018, 2019)
             for g, v in (("А", (101, 1)), ("Б", (1, 101)))}  # fmt: skip
    mixed, _ = report([check("I01", pairs)])
    assert "каждый раз" not in mixed["checks"][0]["mismatch"]


def test_what_the_parser_does_not_give_is_unread_not_absent():
    rows = [row(S, 2, "Выручка", ["1"] * 8, hints={"unit": "money"}),
            row(S, 3, "Прочее", ["1"] * 8, hints={"unit": None})]  # fmt: skip
    parser = BookParser([year_axis(S, YEARS)], rows)
    got = asyncio.run(Toolbox(parser, "j", TODAY).run("read_rows", {"rows": ["r0", "r1"]}))
    money, plain = got["rows"]
    assert money["basis"]["mark"] == "пометка не прочитана, в книге она может быть"
    assert "не указан в прочитанных данных" in money["unit"] and plain["unit"] == "не прочитана"
