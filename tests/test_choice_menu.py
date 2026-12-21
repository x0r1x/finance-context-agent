"""Меню ``choice``: варианты с номерами на любой показатель; ответ продолжает тот же вопрос."""

from __future__ import annotations

import pytest

from finance_context_agent.clients.ranker import Choice
from finance_context_agent.graph import _parse_pick, _subject_labels
from finance_context_agent.routing import (
    choice_ask,
    choice_text,
    row_place_ask,
    row_place_text,
)
from finance_context_agent.select import dual_options, dual_phrases, explicit_roles
from finance_context_agent.turn import run_config
from tests.fakes import FakeFas, FakeRanker, ScriptedModel, observation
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
    assert snap.values["picked"] == {"influence_row": ORIGIN}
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


LABEL = "Cash available for sweep"


def _yearly_book():
    """Одна подпись на двух листах, обе строки с годами."""
    parser = _book(_fact("Memo|90|Memo!r1", LABEL, "Memo", "Notes"))
    years = ("2022", "2023", "2024")
    parser.axes = [
        {"id": f"{sheet}!r1", "sheet": sheet, "grain": "year",
         "periods": [{"period_key": year} for year in years]}
        for sheet in dict.fromkeys(str(row["sheet"]) for row in parser.rows[JOB])
    ]
    for row in parser.rows[JOB]:
        if row["label"] == LABEL:
            row["axis_ids"] = [f"{row['sheet']}!r1"]
            value = "77" if row["sheet"] == "Memo" else "55"
            parser.observations[(JOB, row["row_key"])] = [
                observation(row["row_key"], year, value, f"{col}90", label=LABEL)
                for col, year in zip("DEF", years, strict=True)
            ]
    return parser


@pytest.mark.parametrize(("key", "walked"), [("row_1", True), ("own", False), ("unclear", False)])
async def test_a_question_without_its_own_row_takes_the_row_of_the_last_question(
    key: str, walked: bool
) -> None:
    parser = _yearly_book()
    ranker = FakeRanker()
    graph = _graph(ranker, parser, router=False, model=ScriptedModel().push_text("она"))
    await _ask(graph, f"На что влияет {LABEL}?")
    await _reply(graph, "2")
    ranker.push("books", {"books": 0.97}).push_answers({"prior_subject": (key, {key: 0.95})})
    parser.trace_calls.clear()
    await _ask(graph, "А на что влияет она?")
    assert bool(_traced(parser)) is walked


async def test_the_second_menu_remembers_the_first_answer() -> None:
    from tests.test_bound_row_commands_api import _AspectRanker

    ranker = _AspectRanker("operation_unresolved").push("books", {"books": 0.97, "other": 0.01})
    graph = _graph(ranker, _yearly_book(), router=False)
    snap = await _ask(graph, f"Что интересного с {LABEL} с 2022 по 2024?")
    asked = []
    while snap.values["ask"]:
        asked.append(snap.values["ask"].get("slot") or snap.values["ask"]["kind"])
        assert len(asked) < 4, asked
        options = [line for line in snap.values["user_question"].splitlines() if line[:1].isdigit()]
        number = next((line.split(".")[0] for line in options if "Memo" in line), "1")
        snap = await _reply(graph, number)
    assert sorted(asked) == ["row_aspect", "row_place"]
    assert "77" in snap.values["draft"] and "55" not in snap.values["draft"]


async def test_the_chosen_place_is_not_asked_again_about_the_same_row() -> None:
    parser = _yearly_book()
    ranker = FakeRanker()
    graph = _graph(ranker, parser, router=False)
    await _ask(graph, f"На что влияет {LABEL}?")
    await _reply(graph, "2")
    parser.trace_calls.clear()
    same = {"prior_subject": ("row_1", {"row_1": 0.95})}
    ranker.push("books", {"books": 0.97}).push_answers(same)
    snap = await _ask(graph, "А на что влияет она?")
    assert snap.values["ask"] == {}
    assert _traced(parser) == [(ORIGIN, "dependents")]
    # Новый вопрос с той же подписью место спрашивает: выбор относился к прежнему разговору.
    snap = await _ask(graph, f"На что влияет {LABEL}?")
    assert snap.values["ask"]["slot"] == "influence_row"


async def test_both_directions_are_answered_about_one_row() -> None:
    parser = _yearly_book()
    ranker = FakeRanker().push_answers(
        {"book_formula": ("both", {"both": 0.95})}
    )
    graph = _graph(ranker, parser, fas=FakeFas(), router=False)
    snap = await _ask(graph, f"Из чего складывается {LABEL} в 2022 и на что влияет она?")
    assert snap.values["ask"]["slot"] == "influence_row"
    ranker.push_answers(
        {"book_formula": ("both", {"both": 0.95})}
    )
    snap = await _reply(graph, "2")
    draft = snap.values["draft"]
    assert "55" in draft and "77" not in draft
    assert f"На что влияет строка «{LABEL}»" in draft
    assert _traced(parser) == [(ORIGIN, "dependents")]


@pytest.mark.parametrize(
    ("question", "named"),
    [
        ("Из чего складывается Cover в 2022?", ["Cover"]),
        ("Из чего складывается Cover with cash в 2022?", ["Cover with cash"]),
        ("Из чего складываются Cover и Net revenue?", ["Cover", "Net revenue"]),
    ],
)
def test_a_fully_named_label_beats_the_longer_ones(question: str, named: list[str]) -> None:
    rows = [
        {**_fact(f"Memo|{n}|Memo!r1", label, "Memo", "Notes"), "axis_ids": ["y"]}
        for n, label in enumerate(["Cover", "Cover with cash", "Net revenue"], 80)
    ]
    assert sorted(_subject_labels(question, rows)) == sorted(named)


@pytest.mark.parametrize(
    ("question", "whole"),
    [("выведи Cover", True), ("выведи Cover и Cover with cash", False)],
)
async def test_a_longer_label_is_not_demanded_unless_it_is_asked(
    question: str, whole: bool
) -> None:
    """Ответ по спрошенной строке полон; спрошенную соседнюю потерять нельзя."""
    rows = [
        {**_fact(f"Memo|{n}|Memo!r1", label, "Memo", "Notes"), "axis_ids": ["y"]}
        for n, label in enumerate(["Cover", "Cover with cash"], 80)
    ]
    parser = _book(*rows)
    parser.axes = [
        {"id": "y", "sheet": "Memo", "grain": "year", "periods": [{"period_key": "2022"}]}
    ]
    parser.observations[(JOB, "Memo|80|Memo!r1")] = [
        observation("Memo|80|Memo!r1", "2022", "77", "D80", label="Cover")
    ]
    snap = await _ask(_off(parser), question)
    assert "77" in snap.values["draft"]
    assert snap.values["satisfactory"] is whole


async def test_what_a_row_is_used_for_is_not_answered_with_what_it_is_made_of() -> None:
    parser = _yearly_book()
    ranker = FakeRanker()
    graph = _graph(ranker, parser, fas=FakeFas(), router=False)
    for text in (f"Для чего используется {LABEL} в 2022?", "2"):
        ranker.push("books", {"books": 0.97}).push_answers(
            {"book_formula": ("used", {"used": 0.95})}
        )
        snap = await (_reply(graph, text) if text == "2" else _ask(graph, text))
    assert _traced(parser) == [(ORIGIN, "dependents")]
    assert f"На что влияет строка «{LABEL}»" in snap.values["draft"]


async def test_a_row_found_without_its_label_in_the_question_is_the_last_row() -> None:
    # Строка прошлого хода найдена не по подписи в вопросе (по смыслу, через меню): предмет
    # лежит в ``subjects[].key``, и продолжение без своего предмета берёт его.
    from tests.test_bound_row_commands_api import _AspectRanker

    ranker = _AspectRanker("operation_unresolved").push("books", {"books": 0.97, "other": 0.01})
    graph = _graph(ranker, _yearly_book(), router=False)
    snap = await _ask(graph, f"Что интересного с {LABEL} с 2022 по 2024?")
    while snap.values["ask"]:
        options = [line for line in snap.values["user_question"].splitlines() if line[:1].isdigit()]
        number = next((line.split(".")[0] for line in options if "Memo" in line), "1")
        snap = await _reply(graph, number)
    context = snap.values["prior_context"]
    entries = [item for item in context.values() if isinstance(item, dict) and item.get("question")]
    assert entries and all({"kind": "row", "key": LABEL} in item["subjects"] for item in entries)
    for item in entries:
        item["question"] = "Что интересного в той строке, про которую говорили?"
    await graph.aupdate_state(run_config("t"), {"prior_context": context})
    same = {"prior_subject": ("row_1", {"row_1": 0.95})}
    ranker.push("books", {"books": 0.97}).push_answers(same)
    ranker.selection = "range_min"
    snap = await _ask(graph, "а теперь покажи наименьшее значение и его период")
    assert "77" in snap.values["draft"], snap.values["draft"]



@pytest.mark.parametrize("between", [False, True])
async def test_the_last_row_keeps_the_years_of_the_last_question(between: bool) -> None:
    # Вопрос без своего предмета и периода берёт строку прошлого хода вместе с его годами:
    # «наименьшее» после «с 2022 по 2023» ищется в этих годах, а не во всём ряду строки.
    from tests.test_bound_row_commands_api import _AspectRanker

    parser = _yearly_book()
    for row in parser.rows[JOB]:
        if row["label"] == LABEL and row["sheet"] == "Memo":
            parser.observations[(JOB, row["row_key"])] = [
                observation(row["row_key"], year, value, f"{col}90", label=LABEL)
                for col, year, value in zip(
                    "DEF", ("2022", "2023", "2024"), ("5", "3", "1"), strict=True,
                )
            ]
    ranker = _AspectRanker("operation_unresolved").push("books", {"books": 0.97, "other": 0.01})
    graph = _graph(ranker, parser, router=False)
    snap = await _ask(graph, f"Что интересного с {LABEL} с 2022 по 2023?")
    while snap.values["ask"]:
        options = [line for line in snap.values["user_question"].splitlines() if line[:1].isdigit()]
        snap = await _reply(graph, next(
            (line.split(".")[0] for line in options if "Memo" in line), "1",
        ))
    same = {"prior_subject": ("row_1", {"row_1": 0.95})}
    if between:
        # Ход между ними закончился уточнением: окно - из последнего подтверждённого чтения.
        ranker.push("books", {"books": 0.97}).push_answers(same)
        snap = await _ask(graph, "а рост за период?")
        assert not snap.values["satisfactory"], snap.values["draft"]
    ranker.push("books", {"books": 0.97}).push_answers(same)
    ranker.selection = "range_min"
    snap = await _ask(graph, "а теперь покажи наименьшее значение и его период")
    draft = snap.values["draft"]
    assert "2023" in draft and "2024" not in draft, draft


async def test_the_last_row_with_years_still_walks_its_links_without_a_period() -> None:
    # Годы прошлого хода нужны только чтению значений: трасса «на что она влияет» получает
    # строку без периода в тексте, иначе отвечает одними связями строки (trace:period_unverified).
    parser = _yearly_book()
    ranker = FakeRanker()
    graph = _graph(ranker, parser, router=False, model=ScriptedModel().push_text("она"))
    await _ask(graph, f"На что влияет {LABEL} в 2022?")
    await _reply(graph, "2")
    ranker.push("books", {"books": 0.97}).push_answers(
        {"prior_subject": ("row_1", {"row_1": 0.95})},
    )
    parser.trace_calls.clear()
    snap = await _ask(graph, "А на что влияет она?")
    assert _traced(parser), snap.values["draft"]
    assert "trace:period_unverified" not in snap.values["gaps"], snap.values["gaps"]

class _UndecidedAspect(FakeRanker):
    """CLM не уверена в виде показа строки: ни один вариант не проходит порог."""

    async def choose(self, state, criteria, **kwargs):
        if "values" in criteria and "structure" in criteria:
            return Choice("values", {"values": 0.4, "structure": 0.35, "reading": 0.25})
        return await super().choose(state, criteria, **kwargs)


@pytest.mark.parametrize(("answer", "done"), [("change", False), ("none", True), ("", False)])
async def test_growth_without_two_periods_is_decided_by_the_clm(answer: str, done: bool) -> None:
    # «Рост» без пары периодов раньше молча выпадал: таблица без расчёта уходила с «готово».
    # Теперь изменение или ряд решает CLM; изменение без двух периодов просит их назвать.
    parser = _yearly_book()
    parser.rows[JOB] = [
        row for row in parser.rows[JOB] if row["label"] != LABEL or row["sheet"] == "Memo"
    ]
    ranker = _UndecidedAspect().push("books", {"books": 0.97, "other": 0.01})
    if answer:
        ranker.push_answers({"operation": (answer, {answer: 0.95})})
    graph = _graph(ranker, parser, router=False)
    snap = await _ask(graph, f"А рост {LABEL} за период?")
    draft = snap.values["draft"]
    assert bool(snap.values.get("satisfactory")) is done, draft
    assert done or "назовите" in draft or "Уточните" in draft, draft


@pytest.mark.parametrize(("then", "value"), [("за 2023", "77"), ("за 2023 на листе Model", "55")])
async def test_a_chosen_place_holds_for_the_next_question_until_a_sheet_is_named(
    then: str, value: str,
) -> None:
    # Место, выбранное в меню, действует и на следующий вопрос о той же подписи (меню мест
    # не повторяется); названный в вопросе лист сильнее выбранного раньше места.
    ranker = FakeRanker().push("books", {"books": 0.97, "other": 0.01})
    graph = _graph(ranker, _yearly_book(), router=False)
    snap = await _ask(graph, f"{LABEL} за 2022")
    options = [line for line in snap.values["user_question"].splitlines() if line[:1].isdigit()]
    assert snap.values["ask"].get("kind") == "row_place", snap.values["draft"]
    snap = await _reply(graph, next(line.split(".")[0] for line in options if "Memo" in line))
    assert not snap.values["ask"] and "| 2022 | 77 |" in snap.values["draft"]
    ranker.push("books", {"books": 0.97})
    snap = await _ask(graph, f"{LABEL} {then}")
    assert not snap.values["ask"], snap.values["user_question"]
    assert f"| 2023 | {value} |" in snap.values["draft"], snap.values["draft"]


def test_an_option_beyond_the_menu_can_be_named_but_not_numbered() -> None:
    options = [{"value": row, "label": row} for row in ROWS]
    choice = choice_ask("influence_row", options, cap=2)
    place = row_place_ask("Tax", [("Annex", ""), ("Memo", ""), ("Model", "Notes")], cap=2)
    for ask, hidden in ((choice, ROWS[2]), (place, "лист Model, раздел Notes")):
        assert len(ask["options"]) == 2 and ask["more"] == 1
        assert _parse_pick(hidden, ask)["option"]["label"] == hidden
        assert _parse_pick("3", ask) is None
