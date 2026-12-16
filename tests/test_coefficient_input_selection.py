"""Проверки выбора доказанного определения через фактические пункты CLM."""

from __future__ import annotations

import pytest
from langgraph.types import Command

from finance_context_agent.clients.ranker import Choice
from finance_context_agent.coefficient_rows import families
from finance_context_agent.periods import expand_quarter_series
from finance_context_agent.row_windows import unique_quarter_place
from finance_context_agent.settings import Settings
from finance_context_agent.turn import run_config
from tests.fakes import FakeParser, ScriptedModel, catalog_row, observation
from tests.test_coefficient_rows import Choices
from tests.test_graph import _graph, _turn


def qualified_book(*, reverse=False, missing=False, conflict=False):
    p = FakeParser()
    p.axes = [{"id": "annual", "grain": "year",
               "periods": [{"period_key": y} for y in ("2035", "2036", "2037")]}]
    rows = []
    labels = {
        4: "QTX исключая взносы", 5: "QTX текущий вариант",
        6: "QTX с остатком", 7: "Стрессовый сценарий",
        10: "Поток без взносов", 11: "Поток со взносами без остатка",
        12: "Поток со взносами и остатком", 17: "Платежи", 18: "Погашение",
    }
    if conflict:
        labels[19] = "Новые платежи"
    for n, label in labels.items():
        key = f"План|{n}|annual"
        row = catalog_row(
            key, label, sheet="План", axis=["annual"], kind="fact",
            label_path=["QTX по режимам"] if n == 7 else ["Год"],
        )
        row["has_formula"] = 4 <= n <= 6
        if n >= 10:
            row["hints"] = {"unit": "money", "currency": "RUB"}
        rows.append(row)
        values = {4: (1, 2, 1), 5: (4, 3, 5), 6: (6, 9, 8), 7: (11, 12, 13),
                  10: (10, 20, 10), 11: (40, 30, 50), 12: (60, 90, 80),
                  17: (4, 4, 4), 18: (6, 6, 6), 19: (4, 4, 4)}
        for i, col in enumerate("DEF"):
            year = str(2035+i)
            if missing and n == 12 and year == "2036":
                continue
            o = observation(key, year, str(values[n][i]), f"{col}{n}", label=label)
            o["source"]["sheet"] = "План"
            o["timeline"] = {"axis_id": "annual"}
            o["scale_factor"] = 1
            o["unit"] = {"kind": "money", "currency": "RUB"} if n >= 10 else {"kind": "ratio"}
            if row["has_formula"]:
                payment = 19 if n == 6 and conflict else 17
                o["formula"]["text"] = f"{col}{n+6}/({col}{payment}+{col}18)"
            p.observations.setdefault(("job-1", key), []).append(o)
    p.rows["job-1"] = rows[::-1] if reverse else rows
    return p


async def _answer(graph, text):
    """Ответ человека на меню: продолжает тот же ход."""
    await graph.ainvoke(Command(resume=text), run_config("thread-1"), durability="sync")
    return (await graph.aget_state(run_config("thread-1"))).values


class RoleRanker(Choices):
    def __init__(self, mode):
        super().__init__()
        self.mode = mode
        self.menus = []

    async def choose_many(self, state, questions):
        self.menus.append(questions)
        def pick(k):
            return Choice(k, {k: .99})

        if "series_definition" in questions:
            return {"series_definition": pick("clarify")}
        if "series_input_scope" in questions:
            assert "Поток со взносами без остатка" in state
            assert "Поток со взносами и остатком" in state
            assert "D11" not in state and "40 раз" not in state
            answers = {"series_input_scope": pick(
                "clarify" if self.mode == "none" else "composition",
            )}
            for name, (_, opts) in questions.items():
                if name.startswith("series_role_"):
                    desired = (
                        "Новые платежи" if name.endswith("_1") else "Поток со взносами без остатка"
                    )
                    key = "unconstrained" if self.mode in {"none", "nonselective"} else next(
                        k for k, v in opts.items() if desired in v and k.startswith("input_")
                    )
                    if self.mode == "weak":
                        answers[name] = Choice(key, {key: .51, "unclear": .49})
                    elif self.mode != "missing_slot":
                        answers[name] = pick(key)
            return answers
        if "series_inputs" in questions:
            assert "Поток со взносами без остатка" in state
            return {"series_inputs": pick("conflict" if self.mode == "reject" else "compatible")}
        return await super().choose_many(state, questions)


@pytest.mark.parametrize("router", [False, True])
@pytest.mark.parametrize("mode", [
    "one", "min", "none", "nonselective", "reject", "weak", "missing_slot",
    "missing_proof", "conflict",
])
async def test_proven_alternatives_require_a_confirmed_discriminating_role(router, mode):
    parser = qualified_book(
        reverse=router, missing=mode == "missing_proof", conflict=mode == "conflict",
    )
    ranker = RoleRanker(mode)
    g = _graph(parser, ScriptedModel(), ranker, Settings(router_enabled=router))
    q = (
        "Какой QTX за 2035?" if mode == "none" else
        "Минимум QTX со взносами и без остатка за 2035–2037, в каком году?"
        if mode in {"min", "missing_proof"} else
        "Какой QTX со взносами, без остатка за 2035?"
    )
    out = (await _turn(g, q)).values
    success = mode in {"one", "min"}
    assert out["satisfactory"] is success
    if mode == "missing_proof":
        assert not any("series_input_scope" in menu for menu in ranker.menus)
    else:
        assert sum("series_input_scope" in menu for menu in ranker.menus) == 1
    if success:
        assert ("4 раз" if mode == "one" else "3 раз (год: 2036)") in out["draft"]
        cols = "D" if mode == "one" else "DEF"
        assert {c["cell"].split("!")[-1] for c in out["citations"]} == {
            f"{col}{row}" for col in cols for row in (5, 11, 17, 18)
        }
    else:
        assert not out["citations"]
        if mode == "reject":
            assert out["gaps"] == ["coefficient_variant_unresolved"]
            return
        assert out["gaps"] == ["choice:coefficient_variant"]
        options = out["ask"]["options"]
        assert "QTX исключая взносы" in out["user_question"]
        assert "QTX с остатком" in out["user_question"]
        menus = len(ranker.menus)
        # Вариант с остатком: в книге ``missing_proof`` за один год нет его входа.
        chosen = next(item for item in options if item["value"] == "План|6|annual")
        out = await _answer(g, str(chosen["n"]))
        assert out["ask"] == {}
        # Вариант назвал человек: состав и сценарий модель второй раз не решает.
        assert not any(
            name.startswith(("series_input_scope", "series_role_", "variant_"))
            for menu in ranker.menus[menus:] for name in menu
        )
        assert out["picked"] == {"coefficient_variant": chosen["value"]}
        # Выбор не заменяет проверку чисел: без входа формулы «готово» нет.
        assert out["satisfactory"] is (mode != "missing_proof")


class RawRowRanker(Choices):
    def __init__(self):
        super().__init__()
        self.series_seen = False

    async def choose(self, state, criteria, **kwargs):
        if "values" in criteria:
            return Choice("values", {"values": .99})
        return await super().choose(state, criteria, **kwargs)

    async def choose_many(self, state, questions):
        if any(name.startswith(("series_", "variant_")) for name in questions):
            self.series_seen = True
        if {"kind", "then", "operation"} <= questions.keys():
            opts = {"kind": "row", "then": "none", "operation": "none"}
            return {k: Choice(v, {v: .99}) for k, v in opts.items()}
        return await super().choose_many(state, questions)


@pytest.mark.parametrize("router", [False, True])
@pytest.mark.parametrize(("asked", "expected"), [
    ("за 2037Q1 и 2037Q2 на листе Груз", {"C4", "D4"}),
    ("по кварталам 2037 на листе Груз", {"C4", "D4", "E4", "F4"}),
    ("по кварталам 2037", {"C4", "D4", "E4", "F4"}),
])
async def test_dimensional_acronym_does_not_enter_coefficient_menu(router, asked, expected):
    p = FakeParser()
    p.axes = [{
        "id": "quarterly", "sheet": "Груз", "grain": "quarter",
        "periods": [{"period_key": f"2037Q{k}"} for k in range(1, 5)] + [{"period_key": "2037"}],
    }]
    p.axes.append({"id": "annual", "sheet": "Резерв", "grain": "year",
                   "periods": [{"period_key": "2037"}]})
    for n, sheet, axis in ((4, "Груз", "quarterly"), (5, "Резерв", "annual")):
        title = "WPC"
        key = f"{sheet}|{n}|{axis}"
        row = catalog_row(key, title, sheet=sheet, axis=[axis], kind="fact")
        row["hints"] = {"unit": "money", "currency": "RUB", "scale": "k"}
        p.rows.setdefault("job-1", []).append(row)
        for k, v in enumerate([8, 0, -3, 4, 998], 1):
            period = f"2037Q{k}" if k < 5 else "2037"
            if axis == "annual" and period != "2037":
                continue
            o = observation(key, period, str(v), f"{'CDEFG'[k-1]}{n}", label=title)
            o.update(unit={"kind": "money", "currency": "RUB", "scale": "k"}, scale_factor=1000)
            o["source"]["sheet"] = sheet
            o["timeline"] = {"axis_id": axis}
            if not v:
                o["value_status"] = "zero_explicit"
            p.observations.setdefault(("job-1", key), []).append(o)
    ranker = RawRowRanker()
    g = _graph(p, ScriptedModel(), ranker, Settings(router_enabled=router))
    out = (await _turn(g, f"Покажи WPC {asked}")).values
    assert not ranker.series_seen
    assert out["satisfactory"] and not out["gaps"]
    assert {c["cell"].split("!")[-1] for c in out["citations"]} == expected
    assert "998" not in out["draft"]

@pytest.mark.parametrize("text", [
    "WPC поквартально за 2037 и 2038", "WPC по кварталам 2037, кроме 3 квартала 2037",
    'Покажи «История по кварталам 2037»', "WPC за 2037",
])
def test_quarter_breakdown_does_not_replace_other_period_intents(text):
    assert expand_quarter_series(text) == text


@pytest.mark.parametrize("other", ["year", "partial", "duplicate", "unknown"])
def test_only_structurally_excluded_places_leave_a_unique_quarter_source(other):
    keys = tuple(f"2037Q{k}" for k in range(1, 5))
    a = {"row_key": "a", "sheet": "Груз", "axis_ids": ["one"]}
    b = {"row_key": "b", "sheet": "Отчёт", "axis_ids": ["two"]}
    axes = [{"id": "one", "sheet": "Груз", "grain": "quarter",
             "periods": [{"period_key": p} for p in keys]}]
    if other != "unknown":
        points = {"year": ["2037"], "partial": keys[:2], "duplicate": keys}[other]
        axes.append({"id": "two", "sheet": "Отчёт",
                     "grain": "year" if other == "year" else "quarter",
                     "periods": [{"period_key": p} for p in points]})
    assert unique_quarter_place([a, b], axes, keys) == (a if other == "year" else None)


def test_swapped_payments_are_not_a_distinct_definition():
    from finance_context_agent.coefficient_rows import Variant, input_roles

    a, b = [Variant({"row_key": k}, "", True) for k in ("a", "b")]
    numerator = {"label": "Приток"}
    left, right = {"label": "Проценты"}, {"label": "Погашение"}
    assert input_roles([a, b], {
        "a": ({"2037": {}}, "proved", [numerator, left, right]),
        "b": ({"2037": {}}, "proved", [numerator, right, left]),
    }) == {}


async def test_a_variant_without_the_asked_year_is_not_offered():
    parser = qualified_book()
    parser.axes.append(
        {"id": "quarters", "grain": "quarter", "periods": [{"period_key": "2035Q1"}]}
    )
    row = catalog_row("Кварталы|9|quarters", "QTX квартальный", sheet="Кварталы",
                      axis=["quarters"], kind="fact", label_path=["Год"])
    row["has_formula"] = True
    parser.rows["job-1"].append(row)
    g = _graph(parser, ScriptedModel(), RoleRanker("none"), Settings(router_enabled=False))
    out = (await _turn(g, "Какой QTX за 2035?")).values
    assert out["ask"]["slot"] == "coefficient_variant"
    assert "QTX квартальный" not in out["user_question"]


@pytest.mark.parametrize(("label", "unit", "kept"), [
    ("QTX", "money", False), ("qtx ", "count", False),
    ("QTX", None, True), ("QTX", "ratio", True), ("Резерв под QTX", "money", True),
])
def test_a_name_measured_in_money_is_not_a_coefficient(label, unit, kept):
    rows = qualified_book().rows["job-1"]
    own = catalog_row("Отчёт|3|annual", label, sheet="Отчёт", axis=["annual"], kind="fact")
    own["hints"] = {"unit": unit}
    assert bool(families([*rows, own], {"qtx"})) is kept
