"""Значения входов формулы за период (docs/architecture.md §8, «Входы формулы»).

Книги синтетические. Класс: CLM выбирает намерение «числа входов» (``input_values``), код берёт
входы из формулы ячейки строки за период и читает число каждого за период его ячейки; по каждому
входу либо число, либо gap с его подписью.
"""

from __future__ import annotations

import pytest

from tests.fakes import FakeParser, FakeRanker, ScriptedModel, catalog_row, observation
from tests.test_router import BOOKS, _ask, _graph

JOB = "job-1"
LABELS = ("Alpha", "Beta", "Gamma", "Delta", "Epsilon", "Zeta")
NUMBERS = (11, 17, 3, 4, 43, 59)
PERIOD = "2025"
QUESTION = "Покажи числа входов Final total за 2025"


def _book(n, *, embedded=True, missing=None, formula=None, other_period=None):
    parser = FakeParser()
    parser.axes = [{"id": "forecast", "periods": [{"period_key": "2024"}, {"period_key": PERIOD}]}]
    precedents = []
    total = sum(NUMBERS[:n])
    for i in range(n):
        key = f"Model|{i + 1}|forecast"
        value = None if missing == i else NUMBERS[i]
        parser.rows.setdefault(JOB, []).append(catalog_row(key, LABELS[i], concept=None))
        parser.observations[(JOB, key)] = [
            {**observation(key, PERIOD, "" if value is None else str(value), f"A{i + 1}",
                           status="empty" if value is None else "cached", label=LABELS[i]),
             "sheet": "Model"}
        ]
        node = {"row_key": key, "label": LABELS[i], "cell": f"Model!A{i + 1}", "depth": 1}
        if embedded:
            node.update(period_id=PERIOD, value=None if value is None else str(value),
                        value_status="empty" if value is None else "cached")
        if other_period == i:
            node.update(period_id="2024", value="117", value_status="cached")
        precedents.append(node)
    root = "Model|20|forecast"
    parser.rows[JOB].append(catalog_row(root, "Final total", concept=None))
    item = observation(root, PERIOD, str(total), "A20", label="Final total")
    item["formula"] = {
        "text": formula or "=" + "+".join(f"A{i + 1}" for i in range(n)),
        "precedents": precedents,
    }
    parser.observations[(JOB, root)] = [item]
    return parser


async def _ask_inputs(parser, question=QUESTION):
    ranker = (
        FakeRanker().push("books", BOOKS).push_route("row")
        .push("structure", {"structure": 0.95}).push("input_values", {"input_values": 0.95})
    )
    snap = await _ask(_graph(ranker, parser=parser, model=ScriptedModel()), question)
    return snap.values


def _paired(draft, label, number):
    return any(
        f"| {label} | {PERIOD} | {number} |" in line for line in draft.splitlines()
    )


@pytest.mark.parametrize("n", range(1, 7))
@pytest.mark.parametrize("embedded", [True, False], ids=["with-values", "addresses-only"])
async def test_every_direct_input_has_its_number_for_the_period(n, embedded):
    state = await _ask_inputs(_book(n, embedded=embedded))
    for i in range(n):
        assert _paired(state["draft"], LABELS[i], NUMBERS[i]), state["draft"]
    assert not state["gaps"], state["gaps"]


@pytest.mark.parametrize("n", [2, 4, 6])
@pytest.mark.parametrize("embedded", [True, False], ids=["with-values", "addresses-only"])
async def test_an_empty_input_is_a_gap_with_its_label_and_the_rest_keep_numbers(n, embedded):
    state = await _ask_inputs(_book(n, embedded=embedded, missing=1))
    assert any(g.startswith("input_value_missing:Beta") for g in state["gaps"]), state["gaps"]
    assert "Нет значения у входов: Beta" in state["draft"]
    assert state["satisfactory"] is False
    assert _paired(state["draft"], "Alpha", 11)


async def test_a_precedent_of_another_period_shows_its_own_period():
    state = await _ask_inputs(_book(2, other_period=1))
    assert "| Beta | 2024 | 117 |" in state["draft"]
    assert _paired(state["draft"], "Alpha", 11)


@pytest.mark.parametrize("formula", ["=A1*2+A2+9", "=A1*2+A2-A1^A2"])
async def test_a_constant_and_a_power_keep_the_cell_inputs_and_the_formula_text(formula):
    state = await _ask_inputs(_book(2, formula=formula))
    assert formula in state["draft"]
    assert _paired(state["draft"], "Alpha", 11) and _paired(state["draft"], "Beta", 17)


async def test_an_input_without_a_row_key_is_named_not_invented():
    parser = _book(2)
    node = parser.observations[(JOB, "Model|20|forecast")][0]["formula"]["precedents"][0]
    node.update(label="Range", cell="Model!A1:A4")
    node.pop("row_key")
    node.pop("value"), node.pop("value_status")
    state = await _ask_inputs(parser)
    assert any(g.startswith("input_value_missing:Range") for g in state["gaps"])
    assert state["satisfactory"] is False


def _two_cells_for_one_period(parser, n, decoy_first=True):
    """Парсер вернул за период обе ячейки строки: чужую (B) и точную (A)."""
    key = "Model|1|forecast"
    exact = {**observation(key, PERIOD, str(NUMBERS[0]), "A1", label=LABELS[0]), "sheet": "Model"}
    decoy = {**observation(key, PERIOD, "777", "B1", label=LABELS[0]), "sheet": "Model"}
    parser.observations[(JOB, key)] = [decoy, exact] if decoy_first else [exact, decoy]


@pytest.mark.parametrize("n", [1, 2, 4])
@pytest.mark.parametrize("decoy_first", [True, False])
async def test_a_number_of_another_cell_is_not_taken_for_the_input(n, decoy_first):
    parser = _book(n, embedded=False)
    _two_cells_for_one_period(parser, n, decoy_first)
    state = await _ask_inputs(parser)
    assert _paired(state["draft"], LABELS[0], NUMBERS[0]), state["draft"]
    assert "777" not in state["draft"]


async def test_two_observations_of_the_same_cell_are_ambiguous_not_the_first():
    parser = _book(2, embedded=False)
    key = "Model|1|forecast"
    parser.observations[(JOB, key)] = [
        {**observation(key, PERIOD, "5", "A1", label=LABELS[0]), "sheet": "Model"},
        {**observation(key, PERIOD, "6", "A1", label=LABELS[0]), "sheet": "Model"},
    ]
    state = await _ask_inputs(parser)
    assert any(g.startswith("input_value_ambiguous:Alpha") for g in state["gaps"])
    assert "| Alpha | 2025 | 5 |" not in state["draft"]
    assert state["satisfactory"] is False


async def test_no_matching_cell_is_a_missing_value():
    parser = _book(2, embedded=False)
    key = "Model|1|forecast"
    parser.observations[(JOB, key)] = [observation(key, PERIOD, "777", "C9", label=LABELS[0])]
    state = await _ask_inputs(parser)
    assert any(g.startswith("input_value_missing:Alpha") for g in state["gaps"])
    assert "777" not in state["draft"]


@pytest.mark.parametrize("total,returned", [(2, 1), (5, 3), (6, 2)])
async def test_fewer_inputs_than_the_formula_has_is_an_incomplete_answer(total, returned):
    parser = _book(returned)
    parser.observations[(JOB, "Model|20|forecast")][0]["formula"]["precedents_total"] = total
    state = await _ask_inputs(parser)
    assert any(g.startswith("input_values_incomplete") for g in state["gaps"]), state["gaps"]
    assert "Парсер вернул не все входы формулы: Final total за 2025" in state["draft"]
    assert f"|{returned}/{total}" in str(state["gaps"])
    assert state["satisfactory"] is False


def _only_observation(parser, **changes):
    key = "Model|1|forecast"
    item = {**observation(key, PERIOD, "777", "A1", label=LABELS[0]), **changes}
    parser.observations[(JOB, key)] = [item]


@pytest.mark.parametrize(
    "changes",
    [{"sheet": "Other"}, {}, {"sheet": ""}],
    ids=["foreign-sheet-same-address", "no-sheet-on-observation", "empty-sheet"],
)
async def test_a_number_without_a_proved_sheet_is_not_taken(changes, caplog):
    parser = _book(2, embedded=False)
    _only_observation(parser, **changes)
    with caplog.at_level("WARNING", logger="finance_context_agent"):
        state = await _ask_inputs(parser)
    assert "777" not in state["draft"]
    assert any(g.startswith("input_value_missing:Alpha") for g in state["gaps"])
    assert any("reason=cell_mismatch" in r.getMessage() for r in caplog.records)


async def test_an_input_node_without_a_sheet_and_cell_without_bang_is_not_proved():
    parser = _book(2, embedded=False)
    node = parser.observations[(JOB, "Model|20|forecast")][0]["formula"]["precedents"][0]
    node["cell"] = "A1"
    _only_observation(parser, sheet="Model")
    state = await _ask_inputs(parser)
    assert "777" not in state["draft"]
    assert any(g.startswith("input_value_missing:Alpha") for g in state["gaps"])


async def test_an_input_node_with_its_sheet_field_is_proved_by_it():
    parser = _book(2, embedded=False)
    node = parser.observations[(JOB, "Model|20|forecast")][0]["formula"]["precedents"][0]
    node.update(cell="A1", sheet="Model")
    _only_observation(parser, sheet="Model")
    state = await _ask_inputs(parser)
    assert "| Alpha | 2025 | 777 |" in state["draft"]


@pytest.mark.parametrize(
    "question",
    [
        "Откуда взялся Final total за 2025, до вводных? Покажи числа всех входов.",
        "Покажи значение Final total за 2025 и из каких ячеек оно получилось. "
        "Укажи значение каждой ячейки.",
    ],
)
async def test_the_wording_does_not_override_the_choice_of_the_model(question):
    state = await _ask_inputs(_book(3), question)
    for i in range(3):
        assert _paired(state["draft"], LABELS[i], NUMBERS[i]), state["draft"]


def _with_periods(parser, years, with_formula):
    """Итог за несколько периодов: у части периодов формулы нет (введённое число)."""
    root = "Model|20|forecast"
    template = parser.observations[(JOB, root)][0]
    items = []
    for year, has in zip(years, with_formula, strict=True):
        item = observation(root, year, str(500 + int(year) % 100), "A20", label="Final total")
        if has:
            item["formula"] = template["formula"]
        items.append(item)
    parser.observations[(JOB, root)] = items
    parser.axes = [{"id": "forecast", "periods": [{"period_key": y} for y in years]}]
    return parser


@pytest.mark.parametrize(
    "with_formula",
    [(True, False), (False, True), (True, False, True), (False, False, True), (True, True, False)],
)
async def test_every_asked_period_has_inputs_or_a_named_missing_formula(with_formula):
    years = ["2021", "2022", "2023"][: len(with_formula)]
    parser = _with_periods(_book(2, embedded=True), years, with_formula)
    question = f"Покажи числа входов Final total за {' и '.join(years)}"
    state = await _ask_inputs(parser, question)
    gaps = [g for g in state["gaps"] if g.startswith("row_formula_missing")]
    for year, has in zip(years, with_formula, strict=True):
        named = any(year in g for g in gaps)
        assert named is (not has), (year, state["gaps"], state["draft"])
        assert year in state["draft"], state["draft"]
    assert state["satisfactory"] is (not gaps and all(with_formula))


@pytest.mark.parametrize("count", [1, 2, 3])
async def test_the_total_of_the_row_is_shown_with_its_inputs(count):
    state = await _ask_inputs(_book(count), "Покажи значение Final total за 2025, его формулу "
                              "и значение каждой ячейки")
    total = sum(NUMBERS[:count])
    assert f"Итог Final total за 2025: {total}" in state["draft"], state["draft"]


@pytest.mark.parametrize("with_formula", [(True, False), (False, True), (True, False, True)])
async def test_the_formula_view_names_a_period_without_a_formula_too(with_formula):
    years = ["2021", "2022", "2023"][: len(with_formula)]
    parser = _with_periods(_book(2, embedded=True), years, with_formula)
    ranker = (
        FakeRanker().push("books", BOOKS).push_route("row")
        .push("structure", {"structure": 0.95}).push("formula", {"formula": 0.95})
    )
    snap = await _ask(
        _graph(ranker, parser=parser, model=ScriptedModel()),
        f"Покажи формулу Final total за {' и '.join(years)}",
    )
    gaps = " ".join(snap.values["gaps"])
    for year, has in zip(years, with_formula, strict=True):
        assert (f"за {year}" in gaps) is (not has), (year, gaps)
    assert snap.values["satisfactory"] is all(with_formula)
