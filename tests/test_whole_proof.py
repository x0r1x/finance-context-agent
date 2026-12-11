"""Целое доли доказано по ячейке, листу и периоду (docs/architecture.md §8, «Роли операндов»).

Книги синтетические. Класс: структура называет целым только строку, чья ячейка за каждый
рассчитываемый период аддитивно ссылается на ячейки именно этих частей (``row_key`` и период
входа), а подписи, имена листов и входы других периодов ничего не доказывают.
"""

from __future__ import annotations

import pytest

from finance_context_agent.citations import additive_formula
from tests.fakes import observation
from tests.test_operations import _ask, _book, _row

PARTS = ["Аренда", "Лицензии", "Услуги", "Прочее"]


def _node(key, label, cell, period):
    return {"cell": cell, "row_key": key, "label": label, "depth": 1, "period_id": period}


def _book_with_total(count, years, *, covers):
    """Части p0..; итог ``t`` по каждому году: ``covers(year)`` — ключи частей в его формуле.

    Значение итога — сумма всех частей, формула — по ``covers``; пустой список — число вручную."""
    rows = [_row(f"p{i}", PARTS[i]) for i in range(count)] + [_row("t", "Сальдо")]
    values = {f"p{i}": [] for i in range(count)} | {"t": []}
    for col, year in zip("BC", years, strict=False):
        for i in range(count):
            values[f"p{i}"].append(
                observation(f"p{i}", year, str(10 * (i + 1)), f"{col}{5 + i}", label=PARTS[i])
            )
        total = observation(
            "t", year, str(sum(10 * (i + 1) for i in range(count))), f"{col}20", label="Сальдо"
        )
        keys = covers(year)
        if keys:
            total["formula"] = {
                "text": "=" + "+".join(f"{col}{5 + int(k[1:])}" for k in keys),
                "precedents": [
                    _node(k, PARTS[int(k[1:])], f"{col}{5 + int(k[1:])}", year) for k in keys
                ],
            }
        values["t"].append(total)
    return _book(rows, values)


def _question(count, years):
    names = ", ".join(PARTS[:count]) + " и Сальдо"
    return f"Какая доля по строкам {names} за {' и '.join(years)}?"


@pytest.mark.parametrize("count", [1, 2, 3, 4])
async def test_a_whole_proved_in_every_period_gives_shares(count):
    parser = _book_with_total(
        count, ["2022", "2023"], covers=lambda y: [f"p{i}" for i in range(count)]
    )
    plan = {"Сальдо": "base", **{part: "compared" for part in PARTS[:count]}}
    snap, _ = await _ask(parser, _question(count, ["2022", "2023"]), plan)
    draft = snap.values["draft"]
    total = sum(10 * (i + 1) for i in range(count))
    for year in ("2022", "2023"):
        assert f"| {year} | 10.00 | {total}.00 |" in draft, draft
    assert "operation_base_unclear" not in snap.values["gaps"]


@pytest.mark.parametrize("count", [2, 3, 4])
@pytest.mark.parametrize("second", ["other_parts", "no_formula", "subset"])
async def test_a_whole_not_proved_in_one_period_is_not_a_whole_in_any(count, second):
    everything = [f"p{i}" for i in range(count)]
    other = {"other_parts": ["p0"], "no_formula": [], "subset": everything[:-1]}[second]
    parser = _book_with_total(
        count, ["2022", "2023"], covers=lambda y: everything if y == "2022" else other
    )
    snap, _ = await _ask(parser, _question(count, ["2022", "2023"]))
    assert "operation_base_unclear" in snap.values["gaps"], snap.values["draft"]
    assert "| доля (" not in snap.values["draft"]
    assert snap.values["satisfactory"] is False


async def test_a_formula_input_of_another_period_is_not_proof():
    parser = _book_with_total(2, ["2022"], covers=lambda y: ["p0", "p1"])
    node = parser.observations[("job-1", "t")][0]["formula"]["precedents"][1]
    node["period_id"] = "2021"
    snap, _ = await _ask(parser, _question(2, ["2022"]))
    assert "operation_base_unclear" in snap.values["gaps"]


@pytest.mark.parametrize("foreign", ["p0", "p1"])
async def test_a_same_named_row_of_another_sheet_is_not_the_requested_cell(foreign):
    rows = [_row("p0", "Аренда", "Север"), _row("p1", "Лицензии", "Север"),
            _row("t", "Сальдо", "Север"), _row("f", PARTS[int(foreign[1])], "Юг")]
    labels = {row["row_key"]: row["label"] for row in rows}
    values = {key: [observation(key, "2022", str(val), f"B{idx}", label=labels[key])]
              for idx, (key, val) in enumerate([("p0", 20), ("p1", 30), ("t", 100), ("f", 80)], 5)}
    other = "p1" if foreign == "p0" else "p0"
    values["t"][0]["formula"] = {
        "text": "='Юг'!B8+B6",
        "precedents": [_node("f", labels["f"], "Юг!B8", "2022"),
                       _node(other, labels[other], "B6", "2022")],
    }
    question = "Какая доля по строкам Аренда, Сальдо и Лицензии на листе «Север» за 2022?"
    snap, _ = await _ask(_book(rows, values), question)
    assert "| доля (" not in snap.values["draft"], snap.values["draft"]
    assert snap.values["satisfactory"] is False


@pytest.mark.parametrize("sheet", ["O'Brien", "L'équipe", "Ли'ст"])
def test_a_sum_over_a_sheet_with_an_escaped_apostrophe_is_additive(sheet):
    quoted = sheet.replace("'", "''")
    assert additive_formula(f"=SUM('{quoted}'!B5:B6)")
    assert additive_formula(f"='{quoted}'!B5+'{quoted}'!B6")


@pytest.mark.parametrize(
    "formula", ["=SUM(B5:B7 B6:B8)", "=SUM(B5:B8 B8:B10)", "=B5 B6", "=SUM(B5:B6 B7)"]
)
def test_an_intersection_is_not_a_sum_of_all_references(formula):
    assert not additive_formula(formula)
