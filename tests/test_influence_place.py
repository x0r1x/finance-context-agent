"""«На что влияет X»: названный лист и раздел выбирают строку, иначе меню мест с паузой."""

from __future__ import annotations

import pytest

from tests.fakes import FakeRanker, observation
from tests.test_router import JOB, _ask, _reply
from tests.test_why_direction import ORIGIN, _fact, _graph, _parser

LABEL = "Cash available for sweep"
TWIN = "Memo|90|Memo!r1"
INSIDE = "Model|91|Model!r1"


def _book(*twins: dict):
    parser = _parser()
    parser.rows[JOB].extend(twins)
    parser.observations[(JOB, "Model|37|Model!r1")] = [
        observation("Model|37|Model!r1", "value-d", "5", "D37", label="Optional prepayment")
    ]
    return parser


def _off(parser):
    return _graph(FakeRanker(), parser, router=False)


def _traced(parser) -> list[tuple[str, str]]:
    return [(call["origin"], call["direction"]) for call in parser.trace_calls]


def _header(label: str, sheet: str) -> dict:
    return {**_fact(f"{sheet}|{label}", label, sheet, ""), "kind": "abstract", "label_path": []}


@pytest.mark.parametrize("question", [
    f"На что влияет строка «{LABEL}» на листе Model?",
    f"На что влияет {LABEL} на листе «Model»?",
    f"лист Model: на что влияет {LABEL}?",
])
async def test_the_named_sheet_picks_the_row(question: str) -> None:
    parser = _book(_fact(TWIN, LABEL, "Memo", "Notes"))
    snap = await _ask(_off(parser), question)
    assert _traced(parser) == [(ORIGIN, "dependents")]
    assert "Optional prepayment" in snap.values["draft"]


async def test_the_named_section_picks_the_row_and_is_not_a_second_subject() -> None:
    parser = _book(
        _fact(INSIDE, LABEL, "Model", "Covenants"),
        _header("Cash flow", "Model"), _header("Covenants", "Model"),
    )
    await _ask(_off(parser), f"На что влияет {LABEL} в разделе «Cash flow» на листе Model?")
    assert _traced(parser) == [(ORIGIN, "dependents")]


async def test_a_label_heard_only_inside_the_section_name_is_not_the_subject() -> None:
    # «Sweep» - своя строка раздела «Sweep plan»; спрошен другой ряд того же раздела.
    parser = _book(
        _header("Sweep plan", "Model"),
        _fact("Model|95|Model!r1", "Sweep", "Model", "Sweep plan"),
        _fact(INSIDE, "Fees", "Model", "Sweep plan"),
    )
    await _ask(_off(parser), "На что влияет Fees в разделе «Sweep plan» на листе Model?")
    assert _traced(parser) == [(INSIDE, "dependents")]


async def test_a_row_and_a_header_without_the_section_word_stay_two_subjects() -> None:
    parser = _book(_header("Cash flow", "Model"))
    graph = _off(parser)
    snap = await _ask(graph, f"На что влияет {LABEL} и Cash flow?")
    assert parser.trace_calls == []
    assert "«Cash flow» - заголовок раздела" in snap.values["user_question"]
    assert f"1. {LABEL}" in snap.values["user_question"]
    await _reply(graph, "1")
    assert _traced(parser) == [(ORIGIN, "dependents")]


@pytest.mark.parametrize("answer", ["2", "Optional prepayment"])
async def test_a_header_offers_its_rows_and_the_answer_walks_one(answer: str) -> None:
    parser = _book(
        _header("Sweep", "Memo"),
        _fact("Memo|90|Memo!r1", "Fees", "Memo", "Sweep"),
        _fact("Memo|91|Memo!r1", "Optional prepayment", "Memo", "Sweep"),
    )
    graph = _off(parser)
    snap = await _ask(graph, "На что влияет Sweep?")
    assert "1. Fees" in snap.values["user_question"]
    await _reply(graph, answer)
    assert _traced(parser) == [("Memo|91|Memo!r1", "dependents")]


async def test_a_header_without_rows_is_said() -> None:
    snap = await _ask(_off(_book(_header("Sweep", "Memo"))), "На что влияет Sweep?")
    assert "Sweep - заголовок раздела, строк со значениями в нём нет" in snap.values["draft"]
    assert snap.values["gaps"] == ["row_empty"]


async def test_several_places_ask_a_numbered_menu_and_the_answer_walks_the_row() -> None:
    parser = _book(_fact(TWIN, LABEL, "Memo", "Notes"))
    graph = _off(parser)
    snap = await _ask(graph, f"На что влияет {LABEL}?")
    assert parser.trace_calls == []
    assert "1. лист Memo, раздел Notes" in snap.values["user_question"]
    assert "2. лист Model, раздел Cash flow" in snap.values["user_question"]
    snap = await _reply(graph, "2")
    assert _traced(parser) == [(ORIGIN, "dependents")]
    assert "Optional prepayment" in snap.values["draft"]
    assert snap.values["ask"] == {}
    assert not [gap for gap in snap.values["gaps"] if gap.startswith("choice")]


async def test_chosen_place_keeps_a_conflict_separate_from_the_next_period() -> None:
    parser = _book(_fact(TWIN, LABEL, "Memo", "Notes"))
    key = "Model|37|Model!r1"
    parser.observations[JOB, key].extend([
        observation(key, "value-d", "19", "F37"),
        observation(key, "value-e", "0", "E37"),
    ])
    graph = _off(parser)
    await _ask(graph, f"На что влияет {LABEL}?")
    snap = await _reply(graph, "2")
    assert _traced(parser) == [(ORIGIN, "dependents")]
    assert f"period_conflict:{key}:value-d" in snap.values["gaps"]
    assert "| value-d |" not in snap.values["draft"]
    assert "| value-e | 0 |" in snap.values["draft"]


async def test_a_new_question_closes_the_menu() -> None:
    parser = _book(_fact(TWIN, LABEL, "Memo", "Notes"))
    graph = _off(parser)
    await _ask(graph, f"На что влияет {LABEL}?")
    snap = await _reply(graph, f"На что влияет {LABEL} на листе Model?")
    assert _traced(parser) == [(ORIGIN, "dependents")]
    assert snap.values["ask"] == {}


async def test_two_rows_in_one_place_are_told_apart_by_the_row_number() -> None:
    parser = _book(_fact(INSIDE, LABEL, "Model", "Cash flow"))
    graph = _off(parser)
    snap = await _ask(graph, f"На что влияет {LABEL} на листе Model?")
    assert parser.trace_calls == []
    assert "лист Model, раздел Cash flow, строка 91" in snap.values["user_question"]
    number = ORIGIN.split("|")[1]
    await _reply(graph, f"лист Model, раздел Cash flow, строка {number}")
    assert _traced(parser) == [(ORIGIN, "dependents")]


async def test_an_absent_sheet_is_named_and_another_sheet_is_not_taken() -> None:
    parser = _book()
    snap = await _ask(_off(parser), f"На что влияет {LABEL} на листе «Budget 2030»?")
    assert parser.trace_calls == []
    assert "«Budget 2030» в книге нет" in snap.values["draft"]


async def test_a_sheet_without_the_row_does_not_take_the_row_of_another_sheet() -> None:
    parser = _book()
    snap = await _ask(_off(parser), f"На что влияет {LABEL} на листе Assumptions?")
    assert parser.trace_calls == []
    assert "такой строки нет; она есть на: Model" in snap.values["draft"]


async def test_a_vanished_choice_is_asked_again_not_replaced_by_its_neighbour() -> None:
    parser = _book(_fact(TWIN, LABEL, "Memo", "Notes"))
    graph = _off(parser)
    await _ask(graph, f"На что влияет {LABEL}?")
    parser.rows[JOB] = [row for row in parser.rows[JOB] if row["row_key"] != ORIGIN]
    snap = await _reply(graph, "2")
    assert _traced(parser) == []
    assert "больше нет" in snap.values["draft"] and not snap.values["satisfactory"]


@pytest.mark.parametrize("subject", ["Fees", "комиссии банка"])
async def test_a_subject_missing_from_the_book_is_not_replaced_by_the_section(subject) -> None:
    """Строка названа не как в книге («Fees, total»): строка-тёзка раздела её не подменяет."""
    parser = _book(
        _header("Sweep plan", "Model"),
        _fact("Model|95|Model!r1", "Sweep", "Model", "Sweep plan"),
        _fact(INSIDE, "Fees, total", "Model", "Sweep plan"),
    )
    graph = _off(parser)
    snap = await _ask(graph, f"На что влияет {subject} в разделе «Sweep plan» на листе Model?")
    assert parser.trace_calls == [], snap.values["draft"]
    assert "Fees, total" in snap.values["user_question"]
    await _reply(graph, "Fees, total")
    assert _traced(parser) == [(INSIDE, "dependents")]


@pytest.mark.parametrize("section", ["Sweep", "Sweep plan"])
async def test_a_row_named_like_its_section_is_still_the_subject(section) -> None:
    parser = _book(
        _header(section, "Model"), _fact("Model|95|Model!r1", "Sweep", "Model", section),
        _fact(INSIDE, "Fees", "Model", section),
    )
    await _ask(_off(parser), f"На что влияет Sweep в разделе «{section}» на листе Model?")
    assert _traced(parser) == [("Model|95|Model!r1", "dependents")]


@pytest.mark.parametrize(("label", "section"), [
    ("EBITDA", "EBIT"), ("Taxation", "Tax"), (f"{LABEL} total", "Sweep"),
])
async def test_the_section_name_is_cut_only_as_a_whole_word_outside_the_subject(label, section):
    # Имя раздела вырезается целым словом и не внутри подписи предмета: «EBIT» - не кусок «EBITDA».
    parser = _book(_header(section, "Model"), _fact(INSIDE, label, "Model", section))
    await _ask(_off(parser), f"На что влияет {label} в разделе «{section}» на листе Model?")
    assert _traced(parser) == [(INSIDE, "dependents")]


async def test_a_section_places_its_own_row_and_keeps_the_other_subject() -> None:
    # Раздел выбирает место одной подписи; другая названная строка не выбрасывается.
    parser = _book(_header("Sweep plan", "Model"), _fact(INSIDE, "Fees", "Model", "Sweep plan"))
    snap = await _ask(
        _off(parser), "На что влияет Fees и Optional prepayment в разделе «Sweep plan»?",
    )
    assert parser.trace_calls == [], snap.values["draft"]
    assert "Optional prepayment" in snap.values["user_question"]
    assert "Fees" in snap.values["user_question"]


async def test_dependent_rows_are_read_with_their_inputs_and_whole_series() -> None:
    # Строки «на что влияет» читаются с входами формулы: иначе столбец sources пуст.
    parser = _book()
    await _ask(_off(parser), f"На что влияет {LABEL} на листе Model?")
    reads = [c for c in parser.observation_calls if c.get("row_key") == "Model|37|Model!r1"]
    assert reads and all(call["precedent_depth"] >= 1 for call in reads)
    # Ряд годовой модели на 12 лет не обрезается до 8 периодов.
    assert all(call["limit"] >= 12 for call in reads)
