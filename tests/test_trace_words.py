"""Языковые операторы «откуда / до вводных» и «что если»: закрытые списки в одном месте.

Тест ловит класс: положительные формулировки по разным показателям и строкам и обычные фразы,
которые срабатывать не должны (период, вежливость, «откуда-нибудь»).
"""

from __future__ import annotations

import pytest

from finance_context_agent.trace_words import (
    WHAT_IF_GAP,
    WHAT_IF_NOTE,
    split_what_if,
    subjectless,
    wants_link,
    wants_ranking,
    wants_source_chain,
)


@pytest.mark.parametrize(
    "question",
    [
        "Откуда взялся DSCR - P50 за 2030, до вводных",
        "Из каких допущений получается Revenue у Halyard?",
        "Откуда цифра Enterprise value, до исходных допущений",
        "Откуда взялся Recommended loan?",
        "Откуда берётся IRR?",
        "Откуда цифра по налогам?",
        "Откуда Provisions в портфеле",
        "Покажи Net debt и дойди до вводных",
        "Из каких исходных допущений считается Ending cash",
    ],
)
def test_the_source_words_ask_for_the_chain(question: str) -> None:
    assert wants_source_chain(question) is True


@pytest.mark.parametrize(
    "question",
    [
        "Покажи Revenue за 2030",
        "Как DSCR связан с процентами и погашением основного долга?",
        "Что влияет на Cash available for sweep?",
        "Возьми данные откуда-нибудь и покажи выручку",
        "Откуда-то в книге есть выручка",
        "Покажи допущения по Revenue",
        "Почему упал IRR?",
        "",
    ],
)
def test_ordinary_phrases_are_not_the_chain(question: str) -> None:
    assert wants_source_chain(question) is False


@pytest.mark.parametrize(
    ("question", "rest"),
    [
        ("Посчитай DSCR, если ставка будет 12%", "Посчитай DSCR"),
        ("Посчитай DSCR при WACC 9%", "Посчитай DSCR"),
        ("Покажи Equity value, если exit multiple 8x", "Покажи Equity value"),
        ("Что будет с Net debt, если Interest rate 7%", "Что будет с Net debt"),
        ("А если специальная ставка вырастет, какой DSCR?", "какой DSCR?"),
        ("Посчитай DSCR при capex +10%", "Посчитай DSCR"),
        ("Что если ставка 12%, какой DSCR и ICR", "какой DSCR и ICR"),
        ("Покажи DSCR при ставке 12% и ICR", "Покажи DSCR и ICR"),
        ("What if WACC 9%, show DSCR", "show DSCR"),
    ],
)
def test_a_condition_with_a_new_input_value_is_a_hypothesis(question: str, rest: str) -> None:
    found = split_what_if(question)
    assert found is not None
    assert found.kind == "hypothesis"
    assert found.rest == rest


@pytest.mark.parametrize(
    "question",
    [
        "DSCR при погашении",
        "Покажи DSCR при выходе",
        "Покажи DSCR при погашении за 2030",
        "Если можно, покажи DSCR",
        "Покажи Revenue, если есть данные",
        "Какая выручка в 2030?",
        "Покажи долг при 2 вариантах",
        "Почему упал IRR?",
        "Откуда взялся DSCR",
        "",
    ],
)
def test_period_politeness_and_plain_questions_are_not_hypotheses(question: str) -> None:
    assert split_what_if(question) is None


@pytest.mark.parametrize("question", ["Что если?", "А если?", "Что будет, если?", "что если"])
def test_a_bare_what_if_asks_for_the_scenario(question: str) -> None:
    found = split_what_if(question)
    assert found is not None
    assert found.kind == "scenario"
    assert found.rest == ""


@pytest.mark.parametrize(
    "question",
    [
        "Сделай пессимистичный сценарий",
        "Построй оптимистичный сценарий",
        "Посчитай сценарий downside",
    ],
)
def test_building_a_scenario_without_inputs_asks_which_inputs(question: str) -> None:
    found = split_what_if(question)
    assert found is not None
    assert found.kind == "scenario"


def test_reading_a_named_scenario_is_not_a_request_to_build_one() -> None:
    assert split_what_if("Какой пессимистичный сценарий выбран в модели?") is None


def test_the_note_and_the_gap_have_one_text() -> None:
    assert WHAT_IF_NOTE.startswith("Пересчёт модели с другими входами не поддержан")
    assert WHAT_IF_GAP == "what_if_unsupported"


# --- шаг 9: «как связан», «что сильнее всего повлияло», вопрос без предмета ---------------------


@pytest.mark.parametrize(
    "question",
    [
        "Как Net debt / EBITDA связан с EBITDA и Net debt?",
        "Как DSCR связан с процентами и погашением основного долга?",
        "Какая связь между Revenue и EBITDA?",
        "Как связана выручка с маржой?",
    ],
)
def test_the_link_words_ask_how_a_row_is_tied_to_others(question: str) -> None:
    assert wants_link(question) is True


@pytest.mark.parametrize(
    "question",
    ["Покажи связанные расходы", "Откуда взялась выручка?", "Что влияет на DSCR?", ""],
)
def test_ordinary_phrases_are_not_a_link_question(question: str) -> None:
    assert wants_link(question) is False


@pytest.mark.parametrize(
    "question",
    [
        "Что сильнее всего повлияло на изменение Implied share price?",
        "Какой главный фактор роста выручки?",
        "Что больше всего повлияло на DSCR?",
    ],
)
def test_the_ranking_words_ask_for_the_strongest_factor(question: str) -> None:
    assert wants_ranking(question) is True


@pytest.mark.parametrize(
    "question", ["Почему выросли провизии?", "Что повлияло на DSCR?", "Покажи DSCR за 2030", ""]
)
def test_a_plain_why_is_not_a_ranking(question: str) -> None:
    assert wants_ranking(question) is False


@pytest.mark.parametrize(
    ("question", "kind"),
    [
        ("Откуда эта цифра?", "source"),
        ("Откуда она взялась?", "source"),
        ("Почему изменилось?", "change"),
        ("Почему так много?", "source"),
        ("Почему упало?", "change"),
        ("Почему?", "source"),
    ],
)
def test_a_question_without_a_subject_is_clarified(question: str, kind: str) -> None:
    assert subjectless(question) == kind


@pytest.mark.parametrize(
    "question",
    [
        "Откуда взялся DSCR - P50 за 2030, до вводных",
        "Почему упал IRR?",
        "Откуда цифра по налогам?",
        "Откуда Provisions в портфеле",
        "Откуда берётся Revenue?",
        "",
    ],
)
def test_a_question_with_a_subject_word_is_not_clarified(question: str) -> None:
    assert subjectless(question) == ""
