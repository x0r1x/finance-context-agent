"""Выбор книги: точное имя открывает, остальное спрашивает меню с номерами."""

import pytest
from langgraph.types import Command

from finance_context_agent.clients.ranker import Choice
from finance_context_agent.routing import named_books
from finance_context_agent.turn import new_turn_input, run_config
from tests.fakes import FakeParser, FakeRanker, ScriptedModel, catalog_row, observation
from tests.test_graph import _graph, _turn

OLD, NEW = "Склад_план 1.xls", "Склад_план 1.xlsx"


@pytest.mark.parametrize(("question", "names", "exact", "rest"), [
    (f"книга {OLD} работаем с ней", [OLD], True, "книга работаем с ней"),
    (NEW.upper(), [NEW], True, ""),
    ("Открой склад план 1", [OLD, NEW], True, "открой"),
    ("Что по плану в 2031?", [], True, "что по плану в 2031"),
    ("Покажи план", ["План.xlsx"], False, "покажи"),
])
def test_the_longest_name_wins(question, names, exact, rest):
    assert named_books(question, [OLD, NEW, "План.xlsx"]) == (names, exact, rest)


def _books(*names):
    """У каждой книги одна строка «Запас», её значение - номер книги."""
    parser = FakeParser()
    parser.jobs = [
        {"job_id": f"job-{at}", "source_filename": name} for at, name in enumerate(names, start=1)
    ]
    parser.axes = [{"id": "a", "sheet": "Склад", "grain": "year",
                    "periods": [{"period_key": "2031"}]}]
    for at in range(1, len(names) + 1):
        parser.rows[f"job-{at}"] = [catalog_row("r", "Запас (склад)", sheet="Склад", axis=["a"])]
        parser.observations[f"job-{at}", "r"] = [
            observation("r", "2031", str(at * 100), "B2", label="Запас (склад)")
        ]
    return parser


async def _reply(graph, text):
    await graph.ainvoke(Command(resume=text), run_config("thread-1"), durability="sync")
    return (await graph.aget_state(run_config("thread-1"))).values


async def test_the_exact_file_name_opens_the_book_inside_a_longer_name():
    values = (await _turn(
        _graph(_books(NEW, OLD), ScriptedModel(), None), f"Запас (склад) за 2031? {OLD}", job=None,
    )).values
    assert (values["job_id"], values["book_name"]) == ("job-2", OLD)
    assert "200" in values["draft"]


async def test_a_question_without_a_book_is_answered_after_the_menu():
    graph = _graph(_books(NEW, OLD), ScriptedModel(), None)
    asked = (await _turn(graph, "Запас (склад) за 2031?", job=None)).values["user_question"]
    assert "Какую открыть?" in asked and f"1. {NEW}\n2. {OLD}" in asked
    values = await _reply(graph, "2")
    assert values["job_id"] == "job-2" and "200" in values["draft"]
    again = (await _turn(graph, NEW, job=None)).values
    assert again["job_id"] == "job-1" and again["draft"].startswith(f"Открыта книга «{NEW}»")


async def test_the_book_list_is_a_menu_and_a_pick_only_opens():
    graph = _graph(_books(NEW, OLD), ScriptedModel(), None)
    asked = (await _turn(graph, "Какие книги у тебя есть?", job=None)).values["user_question"]
    assert asked.startswith("Ваши книги. Какую открыть?")
    values = await _reply(graph, OLD)
    assert values["job_id"] == "job-2" and "Что в ней посмотреть?" in values["draft"]


async def test_two_books_with_one_name_are_told_apart():
    graph = _graph(_books(NEW, NEW), ScriptedModel(), None)
    asked = (await _turn(graph, f"Запас (склад) за 2031? {NEW}", job=None)).values["user_question"]
    assert "последней" in asked and "более ранняя" in asked
    values = await _reply(graph, "2")
    assert values["job_id"] == "job-2" and "200" in values["draft"]


def _two_reports():
    """EBITDA и валовая прибыль на двух листах: в отчёте и в сводке числа разные."""
    parser = FakeParser()
    parser.axes = [{"id": s, "sheet": s, "grain": "year", "periods": [{"period_key": "2031"}]}
                   for s in ("Отчёт", "Сводка")]
    parser.rows["job-1"], number = [], 0
    for sheet in ("Отчёт", "Сводка"):
        for label in ("EBITDA", "Валовая прибыль"):
            number += 1
            key = f"{sheet}|{number}|{sheet}"
            parser.rows["job-1"].append(
                catalog_row(key, label, sheet=sheet, axis=[sheet], kind="fact"))
            parser.observations["job-1", key] = [
                observation(key, "2031", str(number * 1111), f"B{number}", label=label)]
    return parser


async def test_the_menu_of_places_shows_the_cell_and_its_number():
    graph = _graph(_two_reports(), ScriptedModel(), None)
    asked = (await _turn(graph, "На что влияет EBITDA за 2031?")).values["user_question"]
    assert "1. лист Отчёт: ячейка B1, 2031 = 1 111" in asked
    assert "2. лист Сводка: ячейка B3, 2031 = 3 333" in asked


async def test_a_row_named_for_context_is_not_shown_and_the_chosen_place_stays():
    ranker = FakeRanker()
    parser = _two_reports()
    graph = _graph(parser, ScriptedModel(), ranker)
    await graph.aupdate_state(run_config("thread-1"), {
        **new_turn_input("", "job-1"),
        "chosen_place": {"job_id": "job-1", "label": "EBITDA", "sheet": "Отчёт", "section": ""},
    }, as_node="check")
    ranker.push("books", {"books": 0.98, "other": 0.01})
    real = ranker.choose_many

    async def choose_many(state, questions):
        slot = next(iter(questions))
        if slot == "also_named":
            return {slot: Choice("yes", {"yes": 0.99})}
        if slot == "row_wanted":
            key = "context" if state.endswith("«EBITDA».") else "show"
            return {slot: Choice(key, {key: 0.99})}
        return await real(state, questions)

    ranker.choose_many = choose_many
    asked = "Покажи валовую прибыль, из которой считают EBITDA"
    draft = (await _turn(graph, asked)).values["draft"]
    assert "2222" in draft and "1111" not in draft and "4444" not in draft, draft


async def test_the_table_shows_fifteen_digits_as_excel_does():
    parser = _books(NEW)
    parser.observations["job-1", "r"][0]["value"] = "10568553.073838573"
    values = (await _turn(_graph(parser, ScriptedModel(), None), "Запас (склад) за 2031?")).values
    assert "10568553.0738386" in values["draft"] and values["satisfactory"], values["gaps"]
    parser.observations["job-1", "r"][0]["value"] = "0.16999999999999998"
    values = (await _turn(_graph(parser, ScriptedModel(), None), "Запас (склад) за 2031?")).values
    assert "| 0.17 |" in values["draft"] and values["satisfactory"], values["gaps"]


async def test_the_limit_asked_for_a_book_row_is_taken_from_the_next_message():
    ranker = FakeRanker()
    ranker.own_limit = "norm"
    parser = _books(NEW)
    graph = _graph(parser, ScriptedModel(), ranker)
    ranker.push("books", {"books": 0.98, "other": 0.01})
    first = (await _turn(graph, "Большой ли запас (склад)?")).values
    assert "Назовите свой" in first["draft"], first["draft"]
    assert first["last_limit"]["subject"] == "Запас (склад)"
    ranker.push("books", {"books": 0.98, "other": 0.01})
    again = (await _turn(graph, "порог 2")).values
    assert "Запас (склад) выше 2" in again["draft"], again["draft"]
