"""Операторы трассы и гипотез ищутся вне предметов вопроса (класс «оператор из чужого текста»).

Подпись показателя, подпись строки, имя файла и период — не слова-операторы: «2028 - 2030» не
«число со знаком», «Откуда» в подписи строки не просит цепочку.
"""

from __future__ import annotations

import pytest

from finance_context_agent.parts import blank_spans
from finance_context_agent.trace_words import (
    split_what_if,
    wants_compare_rows,
    wants_link,
    wants_ranking,
    wants_source_chain,
)


def test_blank_spans_keeps_every_offset() -> None:
    text = "Покажи Revenue 2030"
    blanked = blank_spans(text, [(7, 14)])
    assert blanked == "Покажи         2030"
    assert len(blanked) == len(text)


def test_the_source_word_inside_a_row_label_is_not_an_operator() -> None:
    label = "Откуда деньги"
    assert wants_source_chain(f"Покажи {label} за 2030") is True
    assert wants_source_chain(f"Покажи {label} за 2030", [label]) is False
    assert wants_source_chain(f"Откуда {label}", [label]) is True


def test_a_range_of_years_is_a_period_not_a_signed_number() -> None:
    assert split_what_if("Покажи DSCR при 2028 - 2030") is None
    assert split_what_if("Покажи DSCR при 2028-2030") is None


def test_a_file_name_is_not_an_operator() -> None:
    assert wants_source_chain("Покажи DSCR в откуда_если.xlsx") is False


@pytest.mark.parametrize(
    "question",
    [
        "Покажи Revenue при том что выручка выросла",
        "Покажи DSCR если смотреть +- 2 года",
        "Покажи DSCR если взять 2029 и 2030",
        "Покажи DSCR при 10%",
        "Покажи Revenue, если можно",
    ],
)
def test_concession_range_and_bare_values_are_not_hypotheses(question: str) -> None:
    assert split_what_if(question) is None


@pytest.mark.parametrize(
    ("question", "rest", "clauses"),
    [
        ("Посчитай DSCR, если ставка вырастет на 10%", "Посчитай DSCR", ["ставка вырастет на 10%"]),
        ("Посчитай DSCR при WACC до 9%", "Посчитай DSCR", ["WACC до 9%"]),
        ("Покажи ICR если ставка снизится на 2 пп", "Покажи ICR", ["ставка снизится на 2 пп"]),
        (
            "Покажи DSCR, если ставка 12% и capex +10%",
            "Покажи DSCR",
            ["ставка 12% и capex +10%"],
        ),
        ("Покажи DSCR при WACC 9% а ставка 12%", "Покажи DSCR", ["WACC 9% а ставка 12%"]),
    ],
)
def test_the_whole_turn_and_every_hypothesis_are_cut_and_named(
    question: str, rest: str, clauses: list[str]
) -> None:
    found = split_what_if(question)
    assert found is not None
    assert found.kind == "hypothesis"
    assert found.rest == rest
    assert list(found.clauses) == clauses


def test_a_label_with_the_marker_word_is_not_a_hypothesis() -> None:
    label = "Если рост 5%"
    assert split_what_if(f"Покажи {label}") is not None
    assert split_what_if(f"Покажи {label}", [label]) is None


@pytest.mark.parametrize(
    "question",
    [
        "Почему DSCR больше всего упал в 2029?",
        "Что больше всего повлияло на Revenue?",
        "Какой главный фактор падения IRR?",
        "Из-за чего сильнее всего изменился Net debt?",
    ],
)
def test_ranking_needs_the_ranking_phrase_and_a_cause_word(question: str) -> None:
    assert wants_ranking(question) is True


@pytest.mark.parametrize(
    "question",
    [
        "В каком году DSCR больше всего?",
        "Какой вклад акционеров?",
        "Покажи в первую очередь DSCR",
        "Какой вклад NPL в провизии?",
    ],
)
def test_ranking_phrases_without_a_cause_are_not_a_ranking(question: str) -> None:
    assert wants_ranking(question) is False


def test_a_link_word_in_a_label_is_not_a_link_question() -> None:
    label = "Связь с оператором"
    assert wants_link(f"Покажи {label}") is True
    assert wants_link(f"Покажи {label}", [label]) is False


@pytest.mark.parametrize(
    ("question", "sign"),
    [
        ("Почему Recommended loan меньше Requested loan?", -1),
        ("Почему Net debt выше EBITDA?", 1),
        ("Отчего Revenue больше Costs", 1),
    ],
)
def test_a_why_a_is_less_than_b_question_is_recognised(question: str, sign: int) -> None:
    assert wants_compare_rows(question) == sign


@pytest.mark.parametrize(
    "question", ["Покажи Revenue", "В каком году DSCR больше всего?", "Какой Revenue выше?"]
)
def test_other_comparisons_are_not_a_row_pair_question(question: str) -> None:
    assert wants_compare_rows(question) == 0
