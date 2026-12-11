"""Роли операндов: доказанная сумма, шаги расчёта, глубина входа.

Классы, а не примеры ревью: структура книги называет целое доли, только если формула доказанно
складывает входы (в том числе через промежуточные суммы); шаг ``calculate`` пишется на каждую
удавшуюся пару; плохая глубина входа не делает его прямым. Планы ролей от CLM — в
``tests/test_operand_roles.py``.
"""

from __future__ import annotations

import logging
from copy import deepcopy

import pytest

from finance_context_agent.citations import additive_formula, direct_precedents
from finance_context_agent.operations import OP_RATIO, detect_operations
from finance_context_agent.parts import operator_text
from tests.fakes import FakeParser, observation
from tests.test_operations import _ask, _book, _row

LABELS = ["Северный поток", "Южный поток", "Западный поток", "Восточный поток", "Малый поток"]
WHOLE = "Расчётный показатель"


# --- что считается суммой ---


@pytest.mark.parametrize(
    "formula",
    ["=B5+B6", "=B5+B6+B7+B8", "=SUM(B5:B7)", "=sum(B5, B6, B7)", "=B5", "=SUM(B5:B6)+B7",
     "='Лист 1'!B5+Лист2!C6", "=(B5+B6)+B7", "=$B$5+$B$6"],
)
def test_a_sum_of_references_is_additive(formula):
    assert additive_formula(formula)


@pytest.mark.parametrize(
    "formula",
    ["=B5-B6-B7", "=AVERAGE(B5:B7)", "=B5*B6", "=B5/B6", "=B5+B6+100", "=B5+IF(B6>0,B7,0)",
     "=MAX(B5:B7)", "=-B5+B6", "", None, "=100", "=B5,B6", "=SUM(B5:B7"],
)
def test_anything_else_is_not_proved_additive(formula):
    assert not additive_formula(formula)


# --- структура: формула итога должна быть суммой ---


def _structure_book(count: int, formula: str):
    labels = LABELS[:count]
    data = [(f"r{i}", label, str(10 * (i + 1))) for i, label in enumerate(labels)]
    total = sum(10 * (i + 1) for i in range(count))
    data.append(("t", WHOLE, str(total)))
    values = {
        key: [observation(key, "2022", value, f"B{i + 5}", label=label)]
        for i, (key, label, value) in enumerate(data)
    }
    values["t"][0]["formula"] = {
        "text": formula,
        "precedents": [
            {"cell": f"B{i + 5}", "label": label, "row_key": f"r{i}", "depth": 1}
            for i, label in enumerate(labels)
        ],
    }
    return _book([_row(key, label) for key, label, _ in data], values), total


def _listed(names: list[str]) -> str:
    return ", ".join(names[:-1]) + " и " + names[-1] if len(names) > 1 else names[0]


@pytest.mark.parametrize("count", [2, 3, 4, 5])
@pytest.mark.parametrize(
    "formula", ["=B5-B6-B7", "=AVERAGE(B5:B7)", "=B5*B6", "=B5+B6+100", "=MAX(B5:B7)"]
)
async def test_the_same_inputs_without_a_sum_do_not_make_a_whole(count, formula):
    parser, _ = _structure_book(count, formula)
    names = [*LABELS[:count]]
    names.insert(1, WHOLE)
    snap, _ = await _ask(parser, f"Какая доля по строкам {_listed(names)} за 2022?")
    assert "operation_base_unclear" in snap.values["gaps"], snap.values["draft"]
    assert "| доля (" not in snap.values["draft"]
    assert snap.values["satisfactory"] is False


@pytest.mark.parametrize("count", [2, 3, 4, 5])
@pytest.mark.parametrize("formula", ["=SUM(B5:B9)", "=B5+B6+B7+B8+B9", "=sum(B5:B9)"])
@pytest.mark.parametrize("whole_at", [0, 1, -1])
async def test_a_sum_names_the_whole_wherever_it_is_listed(count, formula, whole_at):
    parser, total = _structure_book(count, formula)
    names = [*LABELS[:count]]
    names.insert(whole_at if whole_at >= 0 else len(names), WHOLE)
    plan = {WHOLE: "base", **{label: "compared" for label in LABELS[:count]}}
    snap, _ = await _ask(parser, f"Какая доля по строкам {_listed(names)} за 2022?", plan)
    draft = snap.values["draft"]
    for i in range(count):
        part = 10 * (i + 1)
        assert f"| 2022 | {part}.00 | {total}.00 | {part * 100 / total:.2f}% |" in draft, draft
    assert "operation_base_unclear" not in snap.values["gaps"]


class DepthLimitedParser(FakeParser):
    """Парсер соблюдает ``precedent_depth``: глубже запрошенного узлов нет (контракт FCB)."""

    async def get_observations(self, job_id, *, row_key, period_ids=None, precedent_depth=0,
                               limit=24):
        response = deepcopy(await super().get_observations(
            job_id, row_key=row_key, period_ids=period_ids,
            precedent_depth=precedent_depth, limit=limit,
        ))
        for item in response["observations"]:
            formula = item.get("formula", {})
            formula["precedents"] = [
                node for node in formula.get("precedents", [])
                if node.get("depth", 1) <= precedent_depth
            ]
        return response


def _chain_book(hops: int, last_formula_is_sum: bool):
    """Итог = сумма двух промежуточных; от каждой до своей части ``hops`` ещё промежуточных строк.
    Последняя в цепочке складывает (``=B5``) или вычитает (``=B5-B99``)."""
    parser = DepthLimitedParser()
    base = _book(
        [_row("a", "Сборы"), _row("b", "Взносы"), _row("t", "Поступления")],
        {
            "a": [observation("a", "2022", "30", "B5")],
            "b": [observation("b", "2022", "70", "B6")],
            "t": [observation("t", "2022", "100", "B50")],
        },
    )
    parser.axes, parser.rows, parser.observations = base.axes, base.rows, base.observations
    catalog = parser.rows["job-1"]
    names = {"a": "Сборов", "b": "Взносов"}
    sources = {"a": ("B5", "Сборы"), "b": ("B6", "Взносы")}
    parser.observations[("job-1", "t")][0]["formula"] = {
        "text": "=B8+B9",
        "precedents": [
            {"cell": "B8", "label": f"Сумма {names['a']}", "row_key": "m_a0", "depth": 1},
            {"cell": "B9", "label": f"Сумма {names['b']}", "row_key": "m_b0", "depth": 1},
        ],
    }
    for side in ("a", "b"):
        for level in range(hops + 1):
            key = f"m_{side}{level}"
            suffix = "" if level == 0 else f" {level}"
            catalog.append(_row(key, f"Сумма {names[side]}{suffix}"))
            last = level == hops
            cell, label = sources[side] if last else (f"B{20 + level}", "")
            if not last:
                label = f"Сумма {names[side]} {level + 1}"
            text = f"={cell}" if (not last or last_formula_is_sum) else f"={cell}-B99"
            child = side if last else f"m_{side}{level + 1}"
            node = {"cell": cell, "label": label, "row_key": child}
            item = observation(key, "2022", "30" if side == "a" else "70", f"B{8 + level}")
            item["formula"] = {"text": text, "precedents": [node]}
            parser.observations[("job-1", key)] = [item]
    return parser


@pytest.mark.parametrize("hops", [0, 1, 2])
async def test_subtotals_of_any_depth_prove_the_whole_when_every_level_is_a_sum(hops):
    parser = _chain_book(hops, True)
    plan = {"Поступления": "base", "Сборы": "compared", "Взносы": "compared"}
    question = "Какая доля по строкам Сборы, Поступления и Взносы за 2022?"
    snap, _ = await _ask(parser, question, plan, together="separate")
    draft = snap.values["draft"]
    assert "| 2022 | 30.00 | 100.00 | 30.00% |" in draft, (draft, parser.observation_calls)
    assert "| 2022 | 70.00 | 100.00 | 70.00% |" in draft
    # Читаются только промежуточные строки, каждая один раз, и глубина запроса не растёт.
    keys = [call["row_key"] for call in parser.observation_calls]
    assert all(call["precedent_depth"] <= 1 for call in parser.observation_calls)
    assert len(keys) == len(set(k for k in keys if k.startswith("m_")) | {"a", "b", "t"}), keys


@pytest.mark.parametrize("hops", [0, 1, 2])
async def test_one_level_that_is_not_a_sum_stops_the_proof(hops):
    parser = _chain_book(hops, False)
    snap, _ = await _ask(parser, "Какая доля по строкам Сборы, Поступления и Взносы за 2022?")
    assert "operation_base_unclear" in snap.values["gaps"], snap.values["draft"]


@pytest.mark.parametrize("hops", [1, 2])
async def test_a_precedent_from_another_period_cannot_prove_the_whole(hops):
    parser = _chain_book(hops, True)
    last = parser.observations[("job-1", f"m_a{hops}")][0]
    last["formula"]["precedents"][0]["period_id"] = "2021"
    question = "Какая доля по строкам Сборы, Поступления и Взносы за 2022?"
    plan = {"Сборы": "base", "Поступления": "compared", "Взносы": "compared"}
    snap, _ = await _ask(parser, question, plan, together="separate")
    assert "operation_base_unclear" not in snap.values["gaps"], snap.values["draft"]
    assert "| 2022 | 70.00 | 30.00 | 233.33% |" in snap.values["draft"]


async def test_a_failed_read_of_a_subtotal_is_logged_and_the_structure_stays_silent(caplog):
    parser = _chain_book(0, True)
    parser.observation_errors[("job-1", "m_a0")] = ValueError("boom")
    with caplog.at_level(logging.WARNING, logger="finance_context_agent"):
        snap, _ = await _ask(parser, "Какая доля по строкам Сборы, Поступления и Взносы за 2022?")
    assert "operation_base_unclear" in snap.values["gaps"]
    assert any("additive inputs read failed" in r.getMessage() for r in caplog.records)


@pytest.mark.parametrize(
    "question",
    ["Что сказано в отношении выручки", "Рост по отношению к прошлому году"],
)
def test_the_noun_in_a_preposition_is_not_a_ratio(question):
    assert OP_RATIO not in detect_operations(operator_text(question))


# --- шаг расчёта на каждую удавшуюся пару ---


@pytest.mark.parametrize(("count", "blank"), [(2, None), (3, None), (4, None), (5, None), (5, "p3"),
                                              (4, "p0")])
async def test_each_successful_comparison_has_its_own_calculation_step(count, blank):
    labels = ["Сборы", "Взносы", "Комиссия", "Надбавка", "Пошлина"][:count]
    parts = [(f"p{i}", label, str(i + 10)) for i, label in enumerate(labels)]
    data = [*parts, ("t", "Поступления", "100")]
    parser = _book(
        [_row(key, label) for key, label, _ in data],
        {
            key: [observation(key, "2022", "" if key == blank else value, f"B{i + 5}",
                              status="empty" if key == blank else "cached")]
            for i, (key, _, value) in enumerate(data)
        },
    )
    plan = {label: "compared" for label in labels} | {"Поступления": "base"}
    snap, _ = await _ask(parser, f"Какая доля {_listed(labels)} в Поступления за 2022?", plan)
    compared = [label for key, label, _ in parts if key != blank]
    for label in compared:
        assert f"доля ({label} от Поступления)" in snap.values["draft"]
    steps = [
        step for step in snap.values["steps"]
        if step.get("name") == "calculate" and step.get("operation") == "share"
    ]
    assert len(steps) == len(compared), steps
    assert {frozenset(step["operands"]) for step in steps} == {
        frozenset([label, "Поступления"]) for label in compared
    }


# --- битая глубина входа ---


@pytest.mark.parametrize("bad", ["bad", [], {}, "1.5", 1.5, 0, -1, True, False])
def test_a_bad_input_depth_is_not_a_direct_input_and_is_logged_without_the_label(caplog, bad):
    nodes = [{"depth": bad, "label": "Скрытая подпись"}, {"depth": 1, "label": "Обычный вход"}]
    with caplog.at_level(logging.WARNING, logger="finance_context_agent"):
        found = direct_precedents(nodes)
    assert [node["label"] for node in found] == ["Обычный вход"]
    warnings = [r.getMessage() for r in caplog.records if r.levelno >= logging.WARNING]
    assert any("bad_depth count=1" in msg for msg in warnings), warnings
    assert all("Скрытая подпись" not in msg for msg in warnings)


@pytest.mark.parametrize("depth", [None, "", 1, "1"])
def test_a_missing_or_first_depth_is_a_direct_input(depth):
    assert direct_precedents([{"depth": depth, "label": "Вход"}])


@pytest.mark.parametrize("depth", [2, "3", 8])
def test_a_deeper_input_is_not_direct_and_not_a_warning(caplog, depth):
    with caplog.at_level(logging.WARNING, logger="finance_context_agent"):
        assert direct_precedents([{"depth": depth, "label": "Глубже"}]) == []
    assert not caplog.records


@pytest.mark.parametrize("label,question", [
    ("Отношение долга к капиталу", "Покажи значения отношения долга к капиталу за 2022 и 2023"),
    ("Отношение лимита к резерву", "Что в строке отношения лимита к резерву за 2022?"),
    ("К обязательствам", "Каково значение к обязательствам за 2022?"),
])
def test_a_label_with_the_noun_ratio_stays_a_row_read_in_any_case(label, question):
    assert OP_RATIO not in detect_operations(operator_text(question, [label]))
