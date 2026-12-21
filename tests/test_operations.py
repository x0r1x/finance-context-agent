"""Операция над найденными значениями: изменение, процент, доля, разность, «впервые».

Книги синтетические (подписи, листы и единицы не из какого-либо набора вопросов). Слова операции
ищутся вне подписей предметов; не из закрытого списка форма остаётся чтением значений.
"""

from __future__ import annotations

import logging
from decimal import Decimal

import pytest

from finance_context_agent.operations import (
    OP_CHANGE,
    OP_CHANGE_NOUN,
    OP_CHANGE_PERCENT,
    OP_DIFF,
    OP_FIRST,
    OP_RATIO,
    OP_SHARE,
    change_outcome,
    detect_operations,
    range_ends,
)
from finance_context_agent.parts import operator_text
from finance_context_agent.select import numbers_absent, rows_in_other_case, rows_inside
from finance_context_agent.settings import Settings
from tests.fakes import FakeParser, ScriptedModel, catalog_row, observation
from tests.test_graph import _graph, _ranker, _turn

VALUES = {"values": 0.95, "structure": 0.03, "reading": 0.02}
YEARS = [{"period_key": str(y)} for y in (2022, 2023, 2024)]
QUARTERS = [{"period_key": f"2024Q{q}"} for q in range(1, 5)]


def _book(rows, observations, *, quarters: bool = False) -> FakeParser:
    parser = FakeParser()
    parser.axes = [{"id": "A!r1", "grain": "quarter" if quarters else "year",
                    "periods": QUARTERS if quarters else YEARS}]
    parser.rows["job-1"] = rows
    for key, items in observations.items():
        parser.observations[("job-1", key)] = items
    return parser


def _row(key, label, sheet="Факт_2023"):
    return catalog_row(key, label, sheet=sheet, axis=["A!r1"], concept=None)


def _obs(key, pairs, scale="unit", cells="BCDEFG"):
    return [observation(key, p, v, f"{cells[i]}5", scale=scale) for i, (p, v) in enumerate(pairs)]


async def _ask(parser, question, plan=None, **plan_kwargs):
    """Ход чтения строк; ``plan`` — верный план ролей от CLM (``FakeRanker.push_plan``)."""
    ranker = _ranker(("values", VALUES))
    if plan is not None:
        ranker.push_plan(plan, **plan_kwargs)
    snap = await _turn(_graph(parser, ScriptedModel(), ranker), question)
    return snap, ranker


def _segment_book(a="100", b="125", **kwargs):
    parser = _book(
        [_row("m", "Маржа по сегменту B")],
        {"m": _obs("m", [("2022", a), ("2023", b)], **kwargs)},
    )
    return parser


# --- слова операции: закрытый список, вне подписей ---


@pytest.mark.parametrize(
    ("question", "kinds"),
    [
        ("На сколько выросла выручка с 2022 по 2023", [OP_CHANGE]),
        ("На сколько процентов упала выручка", [OP_CHANGE_PERCENT]),
        ("На сколько миллионов и на сколько процентов выросла выручка",
         [OP_CHANGE, OP_CHANGE_PERCENT]),
        ("Какая доля сегмента A от итога", [OP_SHARE]),
        ("Какой процент составляет сегмент A от итога", [OP_SHARE]),
        ("Разница между планом и фактом по каждому кварталу", [OP_DIFF]),
        ("Когда впервые стало ниже 1", [OP_FIRST]),
        # Существительное «отношение» слово операции не считается: его понимает CLM.
        ("Отношение сегмента A к итогу", []),
        ("Во сколько раз сегмент A больше итога", [OP_RATIO]),
        ("Отношение A к B и C", []),
        ("Темп роста выручки за 2023", [OP_CHANGE_PERCENT]),
        ("Рост выручки с 2022 по 2023", [OP_CHANGE_NOUN]),
    ],
)
def test_the_closed_list_of_operation_forms(question, kinds):
    assert sorted(detect_operations(operator_text(question))) == sorted(kinds)


@pytest.mark.parametrize(
    "question",
    [
        "Покажи выручку за 2022 и 2023",
        "Какая выручка в 2023 году",
        # формы вне списка: не операция, остаются чтением значений (честно: не поддержаны)
        
        "Сколько мы прибавили по выручке за год",
        # «в отношении» и «по отношению» — предлоги, а не кратность
        "Что сказано в отношении выручки за 2023",
        "Выручка по отношению к прошлому году растёт",
    ],
)
def test_a_phrase_outside_the_list_is_not_an_operation(question):
    assert detect_operations(operator_text(question)) == []


@pytest.mark.parametrize(
    "question",
    ["Почему выручка упала в 2029?", "Выручка выросла в 2024?", "Почему вырос долг"],
)
def test_a_why_or_a_bare_verb_is_not_a_strong_operation(question):
    kinds = detect_operations(operator_text(question))
    assert OP_CHANGE not in kinds and (OP_CHANGE_PERCENT not in kinds)


def test_an_operation_word_inside_a_row_label_is_not_an_operation():
    question = "Покажи Темп роста маржи и Изменение запасов за 2022"
    labels = ["Темп роста маржи", "Изменение запасов"]
    assert detect_operations(operator_text(question, labels)) == []
    assert detect_operations(operator_text(question)) != []


# --- через граф ---


async def test_a_change_in_absolute_and_in_percent_is_computed(caplog):
    caplog.set_level(logging.INFO, logger="finance_context_agent")
    snap, _ = await _ask(
        _segment_book(),
        "Маржа по сегменту B выросла с 2022 по 2023. На сколько тысяч и на сколько процентов?",
    )
    text = snap.values["draft"]
    assert "+25.00" in text and "+25.00%" in text
    assert not snap.values["gaps"] and "then_unanswered" not in " ".join(snap.values["gaps"])
    assert any(
        "operation done kind=change+change_percent" in r.getMessage() for r in caplog.records
    )
    assert any(s.get("operation") for s in snap.values["steps"])


async def test_a_zero_base_gives_the_difference_but_not_the_percent(caplog):
    caplog.set_level(logging.INFO, logger="finance_context_agent")
    snap, _ = await _ask(
        _segment_book("0", "40"),
        "Маржа по сегменту B выросла с 2022 по 2023, на сколько и на сколько процентов?",
    )
    text = snap.values["draft"]
    assert "+40.00" in text and "процент роста не определён" in text and "%" not in text
    assert snap.values["gaps"] == ["operation_zero_base"]
    assert snap.values["satisfactory"] is False
    assert any("operation not_computed gap=operation_zero_base" in r.getMessage()
               for r in caplog.records)


async def test_a_fall_in_percent_only_does_not_add_the_absolute():
    snap, _ = await _ask(
        _segment_book("200", "150"),
        "На сколько процентов упала Маржа по сегменту B с 2022 по 2023?",
    )
    text = snap.values["draft"]
    assert "-25.00%" in text and "изменение -50.00" not in text
    assert not snap.values["gaps"]


async def test_an_empty_value_is_named_not_computed():
    parser = _book(
        [_row("m", "Маржа по сегменту B")],
        {"m": [observation("m", "2022", "100", "B5"),
               observation("m", "2023", "", "C5", status="empty")]},
    )
    snap, _ = await _ask(parser, "На сколько выросла Маржа по сегменту B с 2022 по 2023?")
    assert "нет значения за 2023" in snap.values["draft"]
    assert snap.values["gaps"] == ["operation_value_missing:2023"]






async def test_two_yearly_steps_are_not_the_change_between_the_named_years():
    parser = _book(
        [_row("m", "Маржа по сегменту B")],
        {"m": _obs("m", [("2023", "100"), ("2024", "130")])},
    )
    snap, _ = await _ask(
        parser, "На сколько процентов росла Маржа по сегменту B в 2023 и в 2024 год к году?",
    )
    assert "+30.00%" not in snap.values["draft"] and snap.values["gaps"]


async def test_a_named_section_narrows_the_second_row_too():
    rows = [
        catalog_row(key, label, sheet="Факт_2023", axis=["A!r1"], concept=None,
                    label_path=[section, label])
        for key, label, section in (
            ("m", "Маржа по сегменту B", "Восток"),
            ("n", "Складская наценка", "Север"), ("s", "Складская наценка", "Восток"),
        )
    ]
    parser = _book(rows, {"m": _obs("m", [("2022", "100")]), "n": _obs("n", [("2022", "77")]),
                          "s": _obs("s", [("2022", "66")])})
    ranker = _ranker().push_answers({"also_named": ("yes", {"yes": 0.95})})
    ranker.push("values", VALUES)
    snap = await _turn(
        _graph(parser, ScriptedModel(), ranker),
        "Покажи Маржа по сегменту B и складскую наценку Восток в 2022",
    )
    assert "66" in snap.values["draft"] and "77" not in snap.values["draft"]


def test_rows_in_another_case_are_whole_labels_and_the_longest_ones():
    labels = ["Маржа", "Складская наценка", "Наценка", "Выручка", "Складская наценка сети"]
    rows = [_row(str(i), label) for i, label in enumerate(labels)]
    found = rows_in_other_case("Сравни Маржа, складскую наценку и выручку", rows, rows[:1])
    assert [row["label"] for row in found] == ["Складская наценка", "Выручка"]
    assert rows_in_other_case("Покажи Маржа за 2022", rows, rows[:1]) == []


@pytest.mark.parametrize(("verdict", "both"), [("yes", True), ("no", False)])
async def test_a_second_row_named_in_another_case_is_not_lost(verdict, both):
    parser = _book(
        [_row("m", "Маржа по сегменту B"), _row("n", "Складская наценка"), _row("k", "Наценка")],
        {"m": _obs("m", [("2022", "100")]), "n": _obs("n", [("2022", "77")]),
         "k": _obs("k", [("2022", "55")])},
    )
    ranker = _ranker().push_answers({"also_named": (verdict, {verdict: 0.95})})
    ranker.push("values", VALUES)
    snap = await _turn(
        _graph(parser, ScriptedModel(), ranker),
        "Покажи Маржа по сегменту B и складскую наценку в 2022",
    )
    assert ("77" in snap.values["draft"]) is both
    assert "100" in snap.values["draft"] and "55" not in snap.values["draft"]


@pytest.mark.parametrize("asked", ["Транш 2412", "транш 2412"])
def test_a_number_in_a_label_is_a_name_not_an_ending(asked):
    rows = [_row("m", "Маржа"), _row("t", "Транш 2411")]
    assert rows_in_other_case(f"Маржа и {asked} за 2022", rows, rows[:1]) == []


async def test_a_list_marker_does_not_make_the_same_label_a_second_row():
    parser = _book([_row("m", "Складская наценка"), _row("n", "– Складская наценка")],
                   {"m": _obs("m", [("2022", "100")]), "n": _obs("n", [("2022", "77")])})
    snap, _ = await _ask(parser, "Складская наценка за 2022")
    assert "Возможно, спрошено" not in snap.values["draft"]


async def test_an_undecided_row_is_named_in_the_answer_without_its_number():
    parser = _book(
        [_row("m", "Маржа по сегменту B"), _row("n", "Складская наценка")],
        {"m": _obs("m", [("2022", "100")]), "n": _obs("n", [("2022", "77")])},
    )
    ranker = _ranker().push_answers({"also_named": ("no", {"yes": 0.49, "no": 0.51})})
    ranker.push("values", VALUES)
    snap = await _turn(
        _graph(parser, ScriptedModel(), ranker),
        "Покажи Маржа по сегменту B в 2022, складскую наценку не показывай",
    )
    draft = snap.values["draft"]
    assert "100" in draft and "77" not in draft and "«Складская наценка»" in draft
    assert snap.values["gaps"] == ["rows_not_shown:Складская наценка"]


async def test_an_undecided_row_is_named_when_the_turn_ends_before_the_table():
    parser = _book([_row("m", "Маржа по сегменту B"), _row("n", "Складская наценка")],
                   {"n": _obs("n", [("2022", "77")])})
    ranker = _ranker().push_answers({"also_named": ("no", {"yes": 0.49, "no": 0.51})})
    ranker.push("values", VALUES)
    snap = await _turn(
        _graph(parser, ScriptedModel(), ranker),
        "Покажи Маржа по сегменту B в 2022, складскую наценку не показывай",
    )
    assert "«Складская наценка»" in snap.values["draft"] and "77" not in snap.values["draft"]
    assert snap.values["gaps"] == [
        "row_empty", "rows_not_shown:Складская наценка",
    ]


async def test_a_change_cannot_use_the_first_value_of_a_conflicting_period():
    parser = _segment_book()
    parser.observations["job-1", "m"].append(observation("m", "2023", "150", "D5"))
    snap, _ = await _ask(parser, "Рост Маржа по сегменту B с 2022 по 2023")
    assert "period_conflict:m:2023" in snap.values["gaps"]
    assert "| 2022 | 100 |" in snap.values["draft"]
    assert "+25.00" not in snap.values["draft"] and "+50.00" not in snap.values["draft"]
    assert not [step for step in snap.values["steps"] if step.get("name") == "calculate"]


async def test_a_noun_form_over_two_periods_is_a_change_and_over_many_is_a_plain_series():
    snap, _ = await _ask(_segment_book(), "Рост Маржа по сегменту B с 2022 по 2023")
    assert "+25.00" in snap.values["draft"]
    parser = _book(
        [_row("m", "Маржа по сегменту B")],
        {"m": _obs("m", [("2022", "1"), ("2023", "2"), ("2024", "3")])},
    )
    # Трёх периодов для изменения мало: ряд или изменение решает CLM («просто значения»).
    ranker = _ranker(("values", VALUES)).push_answers({"operation": ("none", {"none": 0.95})})
    snap = await _turn(
        _graph(parser, ScriptedModel(), ranker), "Динамика Маржа по сегменту B за 2022-2024",
    )
    assert not snap.values["gaps"] and "| 2024 |" in snap.values["draft"]


SHARE = {"Выручка сегмента A": "compared", "Итого по компании": "base"}


def _share_book(scale_b="unit"):
    return _book(
        [_row("a", "Выручка сегмента A"), _row("t", "Итого по компании")],
        {
            "a": _obs("a", [("2022", "30"), ("2023", "50")]),
            "t": _obs("t", [("2022", "120"), ("2023", "200")], scale=scale_b),
        },
    )


async def test_a_share_of_one_row_in_another_is_computed_per_period():
    snap, _ = await _ask(
        _share_book(), "Какая доля Выручка сегмента A от Итого по компании за 2022 и 2023?",
        SHARE,
    )
    text = snap.values["draft"]
    assert "| 2022 | 30.00 | 120.00 | 25.00% |" in text
    assert "| 2023 | 50.00 | 200.00 | 25.00% |" in text
    assert not snap.values["gaps"]


async def test_the_order_of_a_share_follows_the_question():
    snap, _ = await _ask(
        _share_book(), "Какая доля Итого по компании от Выручка сегмента A за 2022?",
        {"Итого по компании": "compared", "Выручка сегмента A": "base"},
    )
    assert "400.00%" in snap.values["draft"]


async def test_rows_in_different_units_are_not_divided():
    snap, _ = await _ask(
        _share_book(scale_b="k"), "Какая доля Выручка сегмента A от Итого по компании за 2022?",
        SHARE,
    )
    assert "в разных единицах" in snap.values["draft"]
    assert "operation_units_differ" in snap.values["gaps"]
    assert "25.00%" not in snap.values["draft"]


async def test_a_share_of_a_zero_total_is_not_defined():
    parser = _book(
        [_row("a", "Выручка сегмента A"), _row("t", "Итого по компании")],
        {"a": _obs("a", [("2022", "30")]), "t": _obs("t", [("2022", "0")])},
    )
    snap, _ = await _ask(
        parser, "Какая доля Выручка сегмента A от Итого по компании за 2022?", SHARE
    )
    assert "не определена" in snap.values["draft"]
    assert "operation_zero_base" in snap.values["gaps"]


async def test_the_difference_of_two_rows_is_computed_per_period():
    parser = _book(
        [_row("p", "План по марже"), _row("f", "Факт по марже")],
        {
            "p": _obs("p", [("2022", "10"), ("2023", "12")]),
            "f": _obs("f", [("2022", "9"), ("2023", "15")]),
        },
    )
    snap, _ = await _ask(
        parser, "Разница между План по марже и Факт по марже за 2022 и 2023",
        {"План по марже": "compared", "Факт по марже": "base"},
    )
    text = snap.values["draft"]
    assert "| 2022 | 10.00 | 9.00 | +1.00 |" in text
    assert "| 2023 | 12.00 | 15.00 | -3.00 |" in text


async def test_the_same_label_on_two_sheets_is_two_rows_with_a_named_sheet():
    parser = _book(
        [_row("p", "Маржа", sheet="План_2023"), _row("f", "Маржа", sheet="Факт_2023")],
        {"p": _obs("p", [("2022", "10")]), "f": _obs("f", [("2022", "9")])},
    )
    snap, _ = await _ask(
        parser, "Какая разница по Маржа за 2022?",
        {"Маржа|План_2023": "compared", "Маржа|Факт_2023": "base"},
    )
    text = snap.values["draft"]
    assert "Маржа [План_2023]" in text and "Маржа [Факт_2023]" in text
    assert "+1.00" in text


async def test_a_share_of_the_same_label_on_two_sheets_without_roles_asks():
    parser = _book(
        [_row("p", "Маржа", sheet="План_2023"), _row("f", "Маржа", sheet="Факт_2023")],
        {"p": _obs("p", [("2022", "10")]), "f": _obs("f", [("2022", "9")])},
    )
    snap, _ = await _ask(parser, "Какая доля Маржа за 2022?")
    assert "operation_base_unclear" in snap.values["gaps"]
    assert "%" not in snap.values["draft"].replace("100%", "")


async def test_the_first_period_where_the_condition_holds():
    parser = _book(
        [_row("c", "Коэффициент покрытия")],
        {"c": _obs("c", [("2024Q1", "0.9"), ("2024Q2", "0.95"), ("2024Q3", "0.98"),
                         ("2024Q4", "1.03")])},
        quarters=True,
    )
    snap, _ = await _ask(parser, "Когда впервые Коэффициент покрытия стал выше 1 в 2024 году?")
    assert "впервые условие выполнено в периоде 2024Q4" in snap.values["draft"]
    assert not snap.values["gaps"]


async def test_first_without_any_period_above_says_so():
    parser = _book(
        [_row("c", "Коэффициент покрытия")],
        {"c": _obs("c", [("2024Q1", "0.9"), ("2024Q2", "0.95")])},
        quarters=True,
    )
    snap, _ = await _ask(parser, "Когда впервые Коэффициент покрытия стал выше 1 в 2024 году?")
    assert "ни в одном" in snap.values["draft"]


async def test_first_without_a_condition_asks_for_it():
    parser = _book(
        [_row("c", "Коэффициент покрытия")],
        {"c": _obs("c", [("2024Q1", "0.9")])},
        quarters=True,
    )
    snap, _ = await _ask(parser, "Когда впервые Коэффициент покрытия был хорошим в 2024 году?")
    assert "operation_first_condition" in snap.values["gaps"]


async def test_a_question_without_an_operation_stays_a_plain_reading():
    snap, _ = await _ask(_segment_book(), "Какая Маржа по сегменту B за 2022 и 2023?")
    assert "| 2023 | 125" in snap.values["draft"] and not snap.values["gaps"]
    assert not any(s.get("operation") for s in snap.values["steps"])


async def test_an_operation_word_in_the_row_label_is_a_row_not_an_operation():
    parser = _book(
        [_row("g", "Темп роста маржи")],
        {"g": _obs("g", [("2022", "5"), ("2023", "7")])},
    )
    snap, _ = await _ask(parser, "Покажи Темп роста маржи за 2022 и 2023")
    assert not snap.values["gaps"]
    assert not any(s.get("operation") for s in snap.values["steps"])
    assert "| 2023 | 7" in snap.values["draft"]


# --- показатель сервиса анализа с операцией ---


async def test_a_metric_with_a_growth_word_gets_the_change_not_only_the_table():
    from tests.test_compare_periods import _fas, _then_compare
    from tests.test_compare_periods import _graph as metric_graph
    from tests.test_metric_turn import _turn as metric_turn

    # Ячейки входов в книге: единицы периодов проверяются до расчёта.
    parser = FakeParser()
    for number in (1, 2):
        key = f"Model|{number}|Model!r1"
        parser.observations["job-1", key] = [
            observation(key, period, str(100 * number), f"{column}{number}")
            for period, column in (("2026", "C"), ("2027", "D"))
        ]
    snap = await metric_turn(
        metric_graph(_then_compare(then=""), _fas(), parser=parser),
        "На сколько процентов вырос DSCR с 2026 по 2027?",
    )
    text = snap.values["draft"]
    assert "изменение в процентах +25.00%" in text
    assert any(s.get("operation") for s in snap.values["steps"])
    assert not [gap for gap in snap.values["gaps"] if gap.startswith("operation")]


async def test_a_row_the_router_marked_as_compare_is_met_by_the_operation():
    from langgraph.checkpoint.memory import InMemorySaver

    from finance_context_agent.clients.registry import MemoryBookRegistry, owner_key
    from finance_context_agent.graph import build_graph
    from finance_context_agent.settings import Settings
    from finance_context_agent.turn import new_turn_input, run_config
    from tests.fakes import FakeRanker

    ranker = FakeRanker().push("books", {"books": 0.95, "other": 0.01}).push_route(
        "row", then="compare"
    )
    graph = build_graph(
        _segment_book(), ScriptedModel(), InMemorySaver(),
        Settings(_env_file=None, router_enabled=True),
        registry=MemoryBookRegistry({owner_key("local", "local"): ["job-1"]}), ranker=ranker,
    )
    question = "Сравни Маржа по сегменту B: на сколько она выросла с 2022 по 2023?"
    await graph.ainvoke(new_turn_input(question, "job-1"), run_config("t"), durability="sync")
    snap = await graph.aget_state(run_config("t"))
    assert "+25.00" in snap.values["draft"]
    assert "then_unanswered:compare" not in snap.values["gaps"]


def test_an_unmet_compare_is_dropped_only_when_the_answer_ran_an_operation():
    from finance_context_agent import graph as graph_module

    ran = {"draft": "x", "steps": [{"kind": "tool", "name": "calculate", "operation": "change"}]}
    assert graph_module._unmet_answer(ran, [], [("compare", "path_chosen", "")]) is ran
    plain = {"draft": "x", "steps": [{"kind": "tool", "name": "read_cells"}]}
    noted = graph_module._unmet_answer(plain, [], [("compare", "path_chosen", "")])
    assert "then_unanswered:compare" in noted["gaps"]


# --- правки по проверке на тихие сбои ---


def test_a_met_compare_drops_only_the_compare_and_keeps_the_second_part():
    from finance_context_agent import graph as graph_module

    ran = {"draft": "x", "steps": [{"kind": "tool", "name": "calculate", "operation": "change"}]}
    done = graph_module._unmet_answer(ran, [], [("compare", "no_payload", "metric")])
    assert "then_unanswered:metric" in done["gaps"]
    assert "then_unanswered:compare" not in done["gaps"]
    both = graph_module._unmet_answer(
        {**ran, "steps": list(ran["steps"])}, [], [("why", "path_chosen", "compare")]
    )
    assert "then_unanswered:why" in both["gaps"] and "then_unanswered:compare" not in both["gaps"]


async def test_a_failed_operation_is_not_marked_as_done():
    parser = _book(
        [_row("m", "Маржа по сегменту B")],
        {"m": _obs("m", [("2022", "1"), ("2023", "2"), ("2024", "3")])},
    )
    snap, _ = await _ask(parser, "На сколько выросла Маржа по сегменту B в 2022, 2023 и 2024?")
    assert snap.values["gaps"] == ["operation_periods:3"]
    assert not any(s.get("operation") for s in snap.values["steps"])


SHEETS = [("p", "Выручка", "План_2024"), ("f", "Выручка", "Факт_2024")]


def _two_sheets(plan="100", fact="130"):
    parser = _book(
        [_row(key, label, sheet) for key, label, sheet in SHEETS],
        {"p": _obs("p", [("2024", plan)]), "f": _obs("f", [("2024", fact)])},
    )
    return parser


async def test_a_deviation_of_fact_from_plan_is_the_difference_of_two_sheets():
    snap, _ = await _ask(
        _two_sheets(), "Отклонение факта от плана по Выручка за 2024",
        {"Выручка|Факт_2024": "compared", "Выручка|План_2024": "base"},
    )
    text = snap.values["draft"]
    assert "| 2024 | 130.00 | 100.00 | +30.00 |" in text
    assert not snap.values["gaps"]


async def test_the_order_of_the_sheets_follows_the_question():
    snap, _ = await _ask(
        _two_sheets(), "Отклонение плана от факта по Выручка за 2024",
        {"Выручка|План_2024": "compared", "Выручка|Факт_2024": "base"},
    )
    assert "| 2024 | 100.00 | 130.00 | -30.00 |" in snap.values["draft"]


async def test_a_deviation_without_any_operands_says_what_is_missing():
    snap, _ = await _ask(_segment_book(), "Отклонение по Маржа по сегменту B за 2022")
    text = snap.values["draft"]
    assert "Не понял, что с чем сравнить" in text and "ровно два периода" not in text
    assert snap.values["gaps"] == ["operation_operands_missing"]


async def test_a_zero_divisor_of_a_ratio_is_not_called_a_share():
    parser = _book(
        [_row("a", "Выручка сегмента A"), _row("t", "Итого по компании")],
        {"a": _obs("a", [("2022", "30")]), "t": _obs("t", [("2022", "0")])},
    )
    snap, _ = await _ask(
        parser, "Во сколько раз Выручка сегмента A больше Итого по компании за 2022?",
        {"Выручка сегмента A": "compared", "Итого по компании": "base"},
    )
    text = snap.values["draft"]
    assert "Отношение" in text and "Доля" not in text


# --- единица у результата операции ---


def _scaled_obs(key, pairs, scale, factor, cells="BCDEFG"):
    return [
        observation(key, p, v, f"{cells[i]}5", scale=scale, scale_factor=factor,
                    normalized=str(Decimal(v) * factor))
        for i, (p, v) in enumerate(pairs)
    ]


@pytest.mark.parametrize(
    ("scale", "factor", "word"), [("m", 1_000_000, "млн."), ("k", 1_000, "тыс.")]
)
async def test_a_change_is_shown_in_the_scale_of_the_source_cells(scale, factor, word):
    parser = _book(
        [_row("m", "Маржа по сегменту B")],
        {"m": _scaled_obs("m", [("2022", "10"), ("2023", "46")], scale, factor)},
    )
    snap, _ = await _ask(
        parser, "Маржа по сегменту B выросла с 2022 по 2023. На сколько и на сколько процентов?"
    )
    text = snap.values["draft"]
    assert f"изменение +36.00 {word}" in text and "+360.00%" in text
    assert "36000" not in text and "10000" not in text


async def test_a_zero_base_keeps_its_rule_and_the_difference_has_the_unit():
    parser = _book(
        [_row("m", "Маржа по сегменту B")],
        {"m": _scaled_obs("m", [("2022", "0"), ("2023", "40")], "m", 1_000_000)},
    )
    snap, _ = await _ask(
        parser, "Маржа по сегменту B выросла с 2022 по 2023, на сколько и на сколько процентов?"
    )
    assert "+40.00 млн." in snap.values["draft"]
    assert "процент роста не определён" in snap.values["draft"]
    assert snap.values["gaps"] == ["operation_zero_base"]


async def test_a_difference_of_two_rows_in_millions_is_shown_in_millions():
    parser = _book(
        [_row("p", "План по марже"), _row("f", "Факт по марже")],
        {
            "p": _scaled_obs("p", [("2022", "10")], "m", 1_000_000),
            "f": _scaled_obs("f", [("2022", "9")], "m", 1_000_000, cells="CDEFG"),
        },
    )
    snap, _ = await _ask(
        parser, "Разница между План по марже и Факт по марже за 2022",
        {"План по марже": "compared", "Факт по марже": "base"},
    )
    assert "| 2022 | 10.00 млн. | 9.00 млн. | +1.00 млн. |" in snap.values["draft"]


async def test_anaphoric_operation_cannot_accept_an_unverified_formula():
    parser = _book(
        [_row("p", "Отгрузки"), _row("f", "Возвраты")],
        {
            "p": _obs("p", [("2022", "48")]),
            "f": _obs("f", [("2022", "16")], cells="D"),
        },
    )
    graph = _graph(
        parser, ScriptedModel().push_text("Формула: Журнал!F8/G8"), _ranker(("values", VALUES))
    )
    await _turn(graph, "Покажи Отгрузки за 2022")
    snap = await _turn(graph, "Посчитай их отношение и укажи формулу из книги.")
    assert any(item.get("path") == "operation" for item in snap.values["plan_required"])
    assert not snap.values["satisfactory"]
    assert "F8/G8" not in snap.values["draft"]


async def test_same_sheet_and_label_do_not_overwrite_confirmed_operands():
    spread = _row("p", "Резерв")
    baseline = _row("f", "Резерв")
    spread["label_path"] = ["Закрытие", "Резерв"]
    baseline["label_path"] = ["Открытие", "Резерв"]
    parser = _book(
        [spread, baseline],
        {
            "p": _obs("p", [("2022", "47")], cells="C"),
            "f": _obs("f", [("2022", "18")], cells="E"),
        },
    )
    snap, _ = await _ask(
        parser, "Какая разница по Резерв за 2022?",
        {"Резерв [Факт_2023 / Закрытие]": "compared", "Резерв [Факт_2023 / Открытие]": "base"},
    )
    assert "+29.00" in snap.values["draft"]
    assert snap.values["satisfactory"]


@pytest.mark.parametrize(("cache", "has_formula"), [(None, False), (None, True), ("3", True)])
@pytest.mark.parametrize(
    ("operation", "shown", "sign"),
    [("отношение", "в 0.75 раз", "/"), ("разность", "-16", "-"), ("долю", "75%", "/")],
)
async def test_two_prior_confirmed_rows_use_only_formula_for_the_same_period(
    cache, has_formula, operation, shown, sign,
):
    parser = _book(
        [_row("p", "Отгрузки"), _row("f", "Возвраты")],
        {
            "p": _obs("p", [("2022", "48")], cells="C"),
            "f": _obs("f", [("2022", "64")], cells="E"),
        },
    )
    sheet = "Факт_2023"
    parser.traces[("job-1", "p")] = {
        "origin": "p",
        "direction": "dependents",
        "depth": 1,
        "stopped": "complete",
        "nodes": [
            {"node_id": f"{sheet}!C5", "row_key": "p", "depth": 0},
            {"node_id": f"{sheet}!G8", "row_key": "ratio", "depth": 1},
            {"node_id": f"{sheet}!H8", "row_key": "neighbor", "depth": 1},
            {"node_id": f"{sheet}!I8", "row_key": "other_year", "depth": 1},
        ],
        "edges": [
            {"source": f"{sheet}!G8", "target": f"{sheet}!C5", "kind": "ref"},
            {"source": f"{sheet}!H8", "target": f"{sheet}!C5", "kind": "ref"},
            {"source": f"{sheet}!I8", "target": f"{sheet}!C5", "kind": "ref"},
        ],
    }
    wrong = observation("neighbor", "2022", "32", "H8")
    wrong["source"]["sheet"] = sheet
    wrong["formula"]["text"] = f"=E5{sign}C5"
    parser.observations[("job-1", "neighbor")] = [wrong]
    other_year = observation("other_year", "2023", "12", "I8")
    other_year["source"]["sheet"] = sheet
    other_year["formula"]["text"] = f"=C5{sign}E5"
    parser.observations[("job-1", "other_year")] = [other_year]
    if has_formula:
        raw = {"/": "0.75", "-": "-16"}[sign] if cache else None
        result = observation("ratio", "2022", raw, "G8", status="cached" if cache else "empty")
        result["source"]["sheet"] = sheet
        result["formula"]["text"] = f"=C5{sign}E5"
        parser.observations[("job-1", "ratio")] = [result]
    ranker = _ranker(("values", VALUES), ("values", VALUES))
    ranker.push_plan({"Отгрузки": "compared", "Возвраты": "base"})
    settings = Settings(_env_file=None)
    if settings.reference_crosscheck_enabled:
        # Explicit coverage of the real missing operands, not a generic default for FakeRanker.
        ranker.push_answers({"0": ("yes", {"yes": 0.99}), "1": ("yes", {"yes": 0.99})})
    original = ranker.choose_many
    checks = []

    async def record(question, menu):
        if set(menu) == {"0", "1"}:
            checks.append(menu)
            assert all(value in menu["0"][0] for value in ("48", "64", "2022"))
            assert "Отгрузки" in menu["1"][0] and "Возвраты" in menu["1"][0]
        return await original(question, menu)

    ranker.choose_many = record
    graph = _graph(parser, ScriptedModel(), ranker, settings)
    await _turn(graph, "Покажи Отгрузки за 2022")
    await _turn(graph, "Покажи Возвраты за 2022")
    snap = await _turn(graph, f"Посчитай их {operation} и укажи формулу из книги.")
    assert len(checks) == int(settings.reference_crosscheck_enabled)
    assert f"| 2022 | 48 | 64 | {shown} |" in snap.values["draft"]
    assert {"C5", "E5"} <= {item["cell"] for item in snap.values["citations"]}
    assert f"=E5{sign}C5" not in snap.values["draft"]
    assert f"{sheet}!I8" not in snap.values["draft"]
    if has_formula:
        assert f"({sheet}!G8): =C5{sign}E5" in snap.values["draft"]
        assert snap.values["satisfactory"]
    else:
        assert "row_formula_missing" in snap.values["gaps"]
        assert not snap.values["satisfactory"]


async def test_a_meaning_pick_inside_an_unsure_longer_label_is_not_answered(caplog):
    # По смыслу выбрана «Наценка», а вопрос называет «складскую наценку», в которой CLM не уверена:
    # короткую строку не возвращаем, длинную называем.
    caplog.set_level(logging.INFO, logger="finance_context_agent")
    parser = _book([_row("n", "Складская наценка"), _row("k", "Наценка")],
                   {"n": _obs("n", [("2022", "77")]), "k": _obs("k", [("2022", "999")])})
    ranker = _ranker()
    ranker.push_answers({"row": ("Наценка", {"Наценка": 0.9})})
    ranker.push_answers({"verify": ("yes", {"yes": 0.9, "no": 0.1})})
    ranker.push_answers({"also_named": ("yes", {"yes": 0.5, "no": 0.49})})
    model = ScriptedModel().push_text("нет")
    snap = await _turn(_graph(parser, model, ranker), "Покажи складскую наценку за 2022")
    text = f"{snap.values['draft']} {snap.values.get('user_question')}"
    assert any(r.getMessage().startswith("row meaning pick dropped reason=inside_unsure")
               for r in caplog.records)
    assert "999" not in text and not snap.values["satisfactory"], text
    assert "Складская наценка" in text, text


@pytest.mark.parametrize(("asked", "found"), [
    ("долг", []), ("долгосрочного кредита", ["Долгосрочный кредит"]), ("кредиту", []),
])
def test_a_word_stem_counts_both_words(asked, found):
    rows = [_row("m", "Маржа"), _row("d", "Долгосрочный кредит"), _row("c", "Кредиторская")]
    got = rows_in_other_case(f"Маржа и {asked} за 2022", rows, rows[:1])
    assert [row["label"] for row in got] == found


@pytest.mark.parametrize(("question", "absent"), [
    ("Сравни Маржа и Транш 1,5 за 2024", ["Транш 1,5"]),
    ("Сравни Маржа и Транш 2411 при ставке 1.5", []),
    # Два номера через запятую - не дробь: «2411» - строка книги.
    ("Сравни Маржа и Транш 2411,2412", []),
])
def test_a_decimal_number_is_one_word(question, absent):
    rows = [_row("m", "Маржа"), _row("t", "Транш 2411")]
    assert numbers_absent(question, rows) == absent


async def test_a_condition_keeps_the_second_row_search():
    # Условие с числом - не граница строки: вторая строка вопроса по-прежнему ищется.
    parser = _book(
        [_row("m", "Маржа по сегменту B"), _row("n", "Складская наценка")],
        {"m": _obs("m", [("2022", "100"), ("2023", "40")]),
         "n": _obs("n", [("2022", "77"), ("2023", "70")])},
    )
    ranker = _ranker().push_answers({"also_named": ("yes", {"yes": 0.95})})
    ranker.push("values", VALUES)
    await _turn(
        _graph(parser, ScriptedModel(), ranker),
        "Покажи Маржа по сегменту B и складскую наценку за 2022 и 2023, где Маржа по сегменту B "
        "выше 50",
    )
    assert any("also_named" in call.get("questions", {}) for call in ranker.calls)


async def test_a_dropped_meaning_pick_is_not_found_again_by_translation():
    # Отброшенная «Наценка» не возвращается через перевод вопроса.
    parser = _book([_row("n", "Складская наценка"), _row("k", "Наценка")],
                   {"n": _obs("n", [("2022", "77")]), "k": _obs("k", [("2022", "999")])})
    ranker = _ranker()
    ranker.push_answers({"row": ("Наценка", {"Наценка": 0.9})})
    ranker.push_answers({"verify": ("yes", {"yes": 0.9, "no": 0.1})})
    ranker.push_answers({"also_named": ("yes", {"yes": 0.5, "no": 0.49})})
    model = ScriptedModel().push_text("наценка").push_text("наценка")
    snap = await _turn(_graph(parser, model, ranker), "Покажи складскую наценку за 2022")
    text = f"{snap.values['draft']} {snap.values.get('user_question')}"
    assert "999" not in text and "77" not in text and not snap.values["satisfactory"], text
    assert "Складская наценка" in text, text


async def test_a_book_threshold_does_not_hide_a_row_after_it():
    parser = _book(
        [_row("m", "Маржа по сегменту B"), _row("n", "Складская наценка"), _row("p", "Порог")],
        {"m": _obs("m", [("2022", "100")]), "n": _obs("n", [("2022", "77")]),
         "p": _obs("p", [("2022", "50")])},
    )
    ranker = _ranker().push_answers({"also_named": ("yes", {"yes": 0.95})})
    ranker.push("values", VALUES)
    await _turn(
        _graph(parser, ScriptedModel(), ranker),
        "Покажи Маржа по сегменту B за 2022, где она выше порога, и складскую наценку",
    )
    assert any("also_named" in call.get("questions", {}) for call in ranker.calls)


def _three_years(middle="90"):
    return _book(
        [_row("m", "Маржа по сегменту B")],
        {"m": _obs("m", [("2022", "100"), ("2023", middle), ("2024", "130")])},
    )


@pytest.mark.parametrize("words", [
    "выросла Маржа по сегменту B с 2022 по 2024", "выросла Маржа по сегменту B за 2022-2024",
    "росла Маржа по сегменту B год за годом с 2022 по 2024",
    "росла Маржа по сегменту B за каждый год с 2022 по 2024",
])
async def test_a_named_range_gives_the_whole_change_and_every_year(words):
    """Итог и шаги названы рядом: вопрос о каждом годе не получает один общий процент."""
    snap, ranker = await _ask(_three_years(), f"На сколько процентов {words}?")
    draft = snap.values["draft"]
    assert snap.values["satisfactory"] and not snap.values["gaps"], draft
    total, steps = draft.split("По годам:")
    assert "с 2022 по 2024 изменение в процентах +30.00%" in total
    assert "с 2022 по 2023 изменение в процентах -10.00%" in steps
    assert "с 2023 по 2024 изменение в процентах +44.44%" in steps


async def test_listed_years_are_not_a_range():
    snap, _ = await _ask(
        _three_years(), "На сколько выросла Маржа по сегменту B в 2022, 2023 и 2024?",
    )
    assert snap.values["gaps"] == ["operation_periods:3"]


@pytest.mark.parametrize(("words", "whole"), [("", True), ("за каждый год ", False)])
async def test_an_empty_year_inside_the_range_is_a_gap_only_for_the_steps(words, whole):
    snap, _ = await _ask(
        _three_years(""),
        f"На сколько процентов выросла Маржа по сегменту B {words}с 2022 по 2024?",
    )
    draft = snap.values["draft"]
    assert "+30.00%" in draft and "нет значения за 2023" in draft, draft
    assert ("operation_value_missing:2023" not in snap.values["gaps"]) is whole


def test_a_repeated_first_year_is_not_both_ends_of_a_range():
    series = [("2022", Decimal(1)), ("2022", Decimal(1)), ("2023", Decimal(2))]
    assert range_ends("На сколько вырос с 2022 по 2024", ["change"], series) == series


async def test_a_silent_model_is_asked_once_and_unproved_rows_are_named_not_shown(caplog):
    parser = _book(
        [_row("m", "Маржа по сегменту B"), _row("n", "Складская наценка"), _row("k", "Выручка")],
        {"m": _obs("m", [("2022", "100")]), "n": _obs("n", [("2022", "77")]),
         "k": _obs("k", [("2022", "55")])},
    )
    ranker = _ranker().fail()
    ranker.push("values", VALUES)
    with caplog.at_level(logging.WARNING):
        snap = await _turn(
            _graph(parser, ScriptedModel(), ranker),
            "Покажи Маржа по сегменту B, складскую наценку и выручку в 2022",
        )
    draft = snap.values["draft"]
    assert "100" in draft and "77" not in draft and "55" not in draft
    assert "«Складская наценка»" in draft and "«Выручка»" in draft
    assert not snap.values["satisfactory"]
    assert sum("also_named" in (call.get("questions") or {}) for call in ranker.calls) <= 1
    assert "row also named undecided=2 kept=no no_model=True" in caplog.text
    assert ranker.unused() == []


@pytest.mark.parametrize("question", [
    "Сравни Маржа по сегменту B и складскую наценка за 2022",
    "Складскую наценка и Маржа по сегменту B за 2022",
    "Маржа по сегменту B и складскую наценка сети до скидок за 2022",
])
@pytest.mark.parametrize("verdict", ["yes", None, "no"])
async def test_a_short_label_inside_a_longer_one_is_not_the_answer(question, verdict):
    """«Наценка» дословно стоит внутри «складскую наценка»: короткая строка её не подменяет."""
    parser = _book(
        [_row("m", "Маржа по сегменту B"), _row("n", "Складская наценка"), _row("k", "Наценка")],
        {"m": _obs("m", [("2022", "100")]), "n": _obs("n", [("2022", "77")]),
         "k": _obs("k", [("2022", "999")])},
    )
    ranker = _ranker()
    if verdict:
        ranker.push_answers({"also_named": (verdict, {verdict: 0.95})})
    else:
        ranker.fail()
    ranker.push("values", VALUES)
    snap = await _turn(_graph(parser, ScriptedModel(), ranker), question)
    draft = snap.values["draft"]
    assert "100" in draft
    assert ("999" in draft) is (verdict == "no"), draft
    assert ("77" in draft) is (verdict == "yes"), draft
    assert snap.values["satisfactory"] is (verdict is not None)


async def test_a_confirmed_row_survives_next_to_two_exact_ones():
    parser = _book(
        [_row("m", "Маржа по сегменту B"), _row("k", "Выручка"), _row("n", "Складская наценка")],
        {"m": _obs("m", [("2022", "100")]), "k": _obs("k", [("2022", "55")]),
         "n": _obs("n", [("2022", "77")])},
    )
    ranker = _ranker().push_answers({"also_named": ("yes", {"yes": 0.95})})
    ranker.push("values", VALUES)
    snap = await _turn(
        _graph(parser, ScriptedModel(), ranker),
        "Покажи Маржа по сегменту B, Выручка и складскую наценку за 2022",
    )
    assert all(number in snap.values["draft"] for number in ("100", "55", "77"))
    assert snap.values["satisfactory"], snap.values["gaps"]


@pytest.mark.parametrize("verdict", [None, "unsure"])
async def test_the_only_row_is_not_answered_with_a_shorter_label(verdict):
    parser = _book([_row("n", "Складская наценка"), _row("k", "Наценка")],
                   {"n": _obs("n", [("2022", "77")]), "k": _obs("k", [("2022", "999")])})
    ranker = _ranker()
    if verdict:
        ranker.push_answers({"also_named": ("yes", {"yes": 0.5, "no": 0.49})})
    else:
        ranker.fail()
    model = ScriptedModel().push_text("нет")
    snap = await _turn(_graph(parser, model, ranker), "Покажи складскую наценка за 2022")
    text = f"{snap.values['draft']} {snap.values.get('user_question')}"
    assert "999" not in text and not snap.values["satisfactory"], text


async def test_a_short_label_named_on_its_own_stays_next_to_the_longer_one():
    rows = [_row("n", "Складская наценка"), _row("k", "Наценка")]
    assert rows_inside("Наценка и складскую наценка", rows[1:], "Складская наценка") == []
    assert rows_inside("Покажи складскую наценка", rows[1:], "Складская наценка") == rows[1:]


@pytest.mark.parametrize(("question", "absent"), [
    ("Сравни Маржа и Транш 2412 за 2024", ["Транш 2412"]),
    ("Сравни Маржа и по траншу 2412 за 2024", ["Транш 2412"]),
    ("Сравни Маржа и Транш 2411 за 2024", []), ("Маржа и транш за 2024", []),
    ("Маржа за 3 квартал 2024", []), ("Маржа и Транш 2024", []),
])
def test_a_numbered_name_missing_from_the_book_is_noticed(question, absent):
    rows = [_row("m", "Маржа"), _row("t", "Транш 2411"), _row("q", "Итог за 1 квартал")]
    assert numbers_absent(question, rows) == absent


async def test_a_missing_numbered_row_is_a_gap():
    parser = _book([_row("m", "Маржа по сегменту B"), _row("t", "Транш 2411")],
                   {"m": _obs("m", [("2022", "100")]), "t": _obs("t", [("2022", "77")])})
    snap, _ = await _ask(parser, "Сравни Маржа по сегменту B и Транш 2412 за 2022")
    draft = snap.values["draft"]
    assert "100" in draft and "77" not in draft and "«Транш 2412»" in draft, draft
    assert snap.values["gaps"] == ["rows_not_shown:Транш 2412"] and not snap.values["satisfactory"]


def test_two_cells_of_one_year_are_not_the_ends_of_a_range():
    # Две ячейки одного года - не «с 2022 по 2024»: изменение вышло бы ложным нулём.
    series = [("2022", Decimal(10)), ("2022", Decimal(10))]
    assert range_ends("На сколько вырос с 2022 по 2024", ["change"], series) == []


def test_a_year_with_two_values_gives_no_steps_through_it(caplog):
    series = {"m": [("2022", Decimal(10)), ("2023", Decimal(20)), ("2023", Decimal(90)),
                    ("2024", Decimal(100))]}
    out = change_outcome("На сколько вырос m с 2022 по 2024?", ["change"], ["m"], series, {}, str)
    # Какое из двух значений 2023 верное, код не знает: шагов через 2023 нет, причина в логе.
    assert "По годам" not in out.text
    assert "operation range steps skipped reason=duplicate_period" in caplog.text


def test_steps_asked_through_a_year_with_two_values_are_a_gap():
    series = {"m": [("2022", Decimal(10)), ("2023", Decimal(20)), ("2023", Decimal(90)),
                    ("2024", Decimal(100))]}
    out = change_outcome(
        "На сколько вырос m за каждый год с 2022 по 2024?", ["change"], ["m"], series, {}, str,
    )
    # Шаги спрошены прямо: отказ виден в тексте и в gaps, а не только в логе.
    assert "operation_steps:duplicate_period" in out.gaps
    assert "два разных значения" in out.text


@pytest.mark.parametrize(("series", "expected"), [
    ([("2024", Decimal(100)), ("2022", Decimal(10))],
     [("2022", Decimal(10)), ("2024", Decimal(100))]),
    # Пустое и число одного года не сравниваются, оба дубля остаются в исходном ряду.
    ([("2022", None), ("2022", Decimal(10)), ("2024", Decimal(100))],
     [("2022", None), ("2022", Decimal(10)), ("2024", Decimal(100))]),
])
def test_the_ends_of_a_range_come_in_year_order_whatever_the_values(series, expected):
    assert range_ends("На сколько вырос m с 2022 по 2024?", ["change"], series) == expected


@pytest.mark.parametrize("last", ["2023", "2024"])
def test_two_range_ends_give_only_the_total_in_either_order(last, caplog):
    question = f"На сколько вырос m с 2022 по {last}?"
    series = [("2022", Decimal(10)), (last, Decimal(100))]
    with caplog.at_level(logging.INFO, logger="finance_context_agent.operations"):
        ordered = change_outcome(question, [OP_CHANGE], ["m"], {"m": series}, {}, str)
        backward = change_outcome(question, [OP_CHANGE], ["m"], {"m": series[::-1]}, {}, str)

    # Для соседних лет шаг повторил бы итог, для несоседних появился бы пропуск.
    assert backward.text == ordered.text
    assert f"с 2022 по {last} изменение +90" in ordered.text
    assert "По годам" not in ordered.text
    assert backward.gaps == ordered.gaps == []
    assert "operation range steps skipped reason=no_reduction" in caplog.text
