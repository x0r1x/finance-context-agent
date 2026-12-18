"""Меню ``choice``: варианты с номерами на любой показатель; ответ продолжает тот же вопрос."""

from __future__ import annotations

import pytest

from finance_context_agent.graph import _parse_pick
from finance_context_agent.routing import (
    choice_ask,
    choice_text,
    row_place_ask,
    row_place_text,
)
from finance_context_agent.select import dual_options, dual_phrases, explicit_roles
from tests.fakes import FakeRanker, observation
from tests.test_influence_place import _book, _header, _off, _traced
from tests.test_router import JOB, _ask, _reply
from tests.test_why_direction import ORIGIN, _fact, _graph, _words

ROWS = ["Tax", "Выручка от аренды", "ICR (после хеджа)"]


def _dual_book(label: str):
    parser = _book(_header(label, "Memo"), _fact("Memo|90|Memo!r1", label, "Memo", label))
    parser.observations[(JOB, "Memo|90|Memo!r1")] = [
        observation("Memo|90|Memo!r1", "value-90", "77", "D90", label=label)
    ]
    return parser


@pytest.mark.parametrize("label", ROWS)
@pytest.mark.parametrize("shape", ["выведи {}", "выведи «{}»", "покажи {}, пожалуйста"])
def test_the_chosen_role_is_read_back_from_the_question(label: str, shape: str) -> None:
    rows = _dual_book(label).rows[JOB]
    question = shape.format(label)
    assert dual_phrases(question, rows) == [label.casefold()]
    for option in dual_options(question, rows, label.casefold()):
        assert explicit_roles(option["question"], rows) == {label.casefold(): option["value"]}
        assert dual_phrases(option["question"], rows) == []


@pytest.mark.parametrize("label", ROWS)
@pytest.mark.parametrize("answer", ["1", "лейбл {}"])
async def test_the_answer_to_label_or_header_reads_the_row(label: str, answer: str) -> None:
    graph = _off(_dual_book(label))
    snap = await _ask(graph, f"выведи {label}")
    assert f"1. лейбл {label} - строка со значениями" in snap.values["user_question"]
    assert f"2. хедер {label} - раздел целиком" in snap.values["user_question"]
    snap = await _reply(graph, answer.format(label))
    assert "77" in snap.values["draft"]
    assert snap.values["ask"] == {}
    assert snap.values["gaps"] == []


async def test_a_second_row_is_chosen_by_its_name_and_the_choice_lives_one_turn() -> None:
    parser = _book(_fact("Memo|90|Memo!r1", "Net revenue", "Memo", "Notes"))
    graph = _off(parser)
    question = "На что влияет Cash available for sweep и Net revenue?"
    await _ask(graph, question)
    snap = await _reply(graph, "Cash available for sweep")
    assert _traced(parser) == [(ORIGIN, "dependents")]
    assert snap.values["picked"]["value"] == ORIGIN
    snap = await _ask(graph, question)
    assert snap.values["ask"]["kind"] == "choice"
    assert snap.values["picked"] == {}


async def test_words_pick_the_option() -> None:
    parser = _book(_fact("Memo|90|Memo!r1", "Cash available for sweep", "Memo", "Notes"))
    ranker = FakeRanker()
    graph = _graph(ranker, parser, router=False)
    await _ask(graph, "На что влияет Cash available for sweep?")
    ranker.push_answers(_words("2"))
    await _reply(graph, "та, что в основной модели")
    assert _traced(parser) == [(ORIGIN, "dependents")]


def test_a_long_list_is_cut_and_says_how_many_are_left() -> None:
    ask = choice_ask("any", [{"value": str(i), "label": f"Вариант {i}"} for i in range(9)], cap=5)
    text = choice_text("Какой?", ask)
    assert "5. Вариант 4" in text and "6." not in text
    assert "И ещё 4" in text


def test_a_long_section_name_takes_one_short_line() -> None:
    long = "Раздел\n1) " + "слово " * 200
    choice = choice_text("Какой?", choice_ask("any", [{"value": "1", "label": long}], cap=5))
    place = row_place_text(row_place_ask("EBITDA", [("Коэффициенты", long)], cap=5))
    for text in (choice, place):
        line = next(item for item in text.splitlines() if item.startswith("1. "))
        assert line.endswith("…") and len(line) < 220


def test_an_option_beyond_the_menu_can_be_named_but_not_numbered() -> None:
    options = [{"value": row, "label": row} for row in ROWS]
    choice = choice_ask("influence_row", options, cap=2)
    place = row_place_ask("Tax", [("Annex", ""), ("Memo", ""), ("Model", "Notes")], cap=2)
    for ask, hidden in ((choice, ROWS[2]), (place, "лист Model, раздел Notes")):
        assert len(ask["options"]) == 2 and ask["more"] == 1
        assert _parse_pick(hidden, ask)["option"]["label"] == hidden
        assert _parse_pick("3", ask) is None
