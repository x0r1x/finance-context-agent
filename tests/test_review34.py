"""Ревью PR #34: строка по смыслу в зоне сомнения, контекст хода после меню, одна подпись на листах.

Книги, подписи и числа синтетические; примеры из ревью — отдельными тестами.
"""

from __future__ import annotations

import logging
from typing import Any

import pytest
from langgraph.types import Command
from pydantic import ValidationError

from finance_context_agent.settings import Settings
from finance_context_agent.turn import new_turn_input, run_config
from tests.fakes import FakeParser, FakeRanker, ScriptedModel, catalog_row, observation
from tests.test_graph import _graph as rules_graph
from tests.test_graph import _turn
from tests.test_prior_turn import _follow, _rates_parser
from tests.test_router import _UNSURE, JOB, _fas
from tests.test_router import _ask as router_ask
from tests.test_router import _graph as router_graph
from tests.test_router import _ranker as router_ranker
from tests.test_router import _reply as router_reply
from tests.test_row_aspect_empty import BOOKS, _context, _fact, _gaps
from tests.test_row_meaning import _hotel, _pick, _ranker, _verify

_VALUES = {"values": 0.95, "structure": 0.03, "reading": 0.02}


@pytest.fixture(autouse=True)
def _capture(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.INFO, logger="finance_context_agent")


def _infos(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [r.getMessage() for r in caplog.records if r.levelno == logging.INFO]


def _warns(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [r.getMessage() for r in caplog.records if r.levelno >= logging.WARNING]


async def _resume(graph: Any, text: str, thread: str = "thread-1") -> Any:
    await graph.ainvoke(Command(resume=text), run_config(thread), durability="sync")
    return await graph.aget_state(run_config(thread))


# --- P1-1: три зоны проверки строки по смыслу ---------------------------------------------------


def test_the_sure_floor_is_a_setting_not_below_the_floor(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("ROW_VERIFY_SURE", raising=False)
    assert Settings(_env_file=None).row_verify_sure == 0.6
    assert Settings(_env_file=None, row_verify_sure="").row_verify_sure == 0.6
    assert Settings(_env_file=None, row_verify_sure=0.7).row_verify_sure == 0.7
    for bad in (-0.1, 1.5):
        with pytest.raises(ValidationError):
            Settings(_env_file=None, row_verify_sure=bad)
    # Верхний порог ниже нижнего: зоны сомнения нет, а «нет» и «да» наезжают друг на друга.
    with pytest.raises(ValidationError):
        Settings(_env_file=None, row_verify_floor=0.5, row_verify_sure=0.4)


@pytest.mark.parametrize(
    ("pick", "value", "question"),
    [
        ("Occupancy rate", "71", "загрузка отеля"),
        ("Parking income, annual", "540", "сколько приносит парковка"),
        ("Payment term, дн", "45", "срок оплаты в днях"),
    ],
)
@pytest.mark.parametrize("p_yes", [0.25, 0.26, 0.5, 0.59])
async def test_the_doubt_zone_asks_and_quotes_nothing(
    pick: str, value: str, question: str, p_yes: float, caplog: pytest.LogCaptureFixture
) -> None:
    parser = _hotel()
    parser.context = _context("x", pick, value)
    snap = await _turn(rules_graph(parser, ScriptedModel(), _ranker(pick, p_yes)), question)
    assert snap.next == ("ask_user",)
    assert snap.values["ask"]["kind"] == "row_verify"
    assert snap.values["user_question"].startswith(f"Не нашёл строку дословно. Вы про «{pick}»?")
    assert "1" in snap.values["user_question"] and "назову сам" in snap.values["user_question"]
    # Ни цитат, ни числа строки, ни «satisfactory»: ответа ещё нет.
    assert snap.values["draft"] == ""
    assert snap.values["citations"] == []
    assert snap.values["evidence"] == []
    assert snap.values["satisfactory"] is False
    assert f"row verify outcome=ask p={p_yes:.2f}" in _infos(caplog)


@pytest.mark.parametrize("p_yes", [0.6, 0.8, 1.0])
async def test_a_sure_yes_answers_as_before(p_yes: float, caplog: pytest.LogCaptureFixture) -> None:
    snap = await _turn(
        rules_graph(_hotel(), ScriptedModel(), _ranker("Occupancy rate", p_yes)), "загрузка отеля"
    )
    assert snap.next == ()
    assert "71" in snap.values["draft"]
    assert f"row verify outcome=sure p={p_yes:.2f}" in _infos(caplog)


@pytest.mark.parametrize("p_yes", [0.0, 0.1, 0.24])
async def test_a_sure_no_is_an_absent_row(p_yes: float, caplog: pytest.LogCaptureFixture) -> None:
    ranker = _ranker("Average daily rate")
    ranker.push_answers(_verify(p_yes))
    snap = await _turn(rules_graph(_hotel(), ScriptedModel(), ranker), "чистая прибыль на акцию")
    assert _gaps(snap) == ["row_absent"]
    assert snap.values["citations"] == []
    assert f"row verify outcome=absent p={p_yes:.2f}" in _infos(caplog)


def _rent_book() -> FakeParser:
    """Пример ревью: «цена квадратного метра» выбрала «Арендную ставку» с p(yes)=0,26."""
    parser = FakeParser()
    parser.rows["job-1"] = [
        _fact("rate", "Арендная ставка"),
        _fact("area", "Площадь, м2"),
    ]
    parser.context = _context("rate", "Арендная ставка", "999")
    return parser


async def test_the_review_example_asks_instead_of_quoting_another_object() -> None:
    snap = await _turn(
        rules_graph(_rent_book(), ScriptedModel(), _ranker("Арендная ставка", 0.26)),
        "цена квадратного метра",
    )
    assert snap.next == ("ask_user",)
    assert "999" not in snap.values["draft"]
    assert snap.values["citations"] == []
    assert snap.values["satisfactory"] is False


async def test_the_review_example_below_the_floor_is_still_absent() -> None:
    ranker = _ranker("Арендная ставка")
    ranker.push_answers(_verify(0.24))
    snap = await _turn(rules_graph(_rent_book(), ScriptedModel(), ranker), "цена квадратного метра")
    assert _gaps(snap) == ["row_absent"]


async def test_a_losing_part_of_a_long_catalog_is_asked_too() -> None:
    # Вторая точка ревью: подпись проиграла свою часть каталога, лидер второго запроса — другая.
    parser = FakeParser()
    rows = [_fact(f"k{i}", f"Line item {i} total") for i in range(30)]
    rows.append(_fact("occ", "Occupancy rate"))
    parser.rows["job-1"] = rows
    parser.context = _context("occ", "Occupancy rate", "71")
    ranker = FakeRanker().push("books", BOOKS)
    ranker.push_answers(
        {
            "row_1": ("Line item 0 total", {"Line item 0 total": 0.6}),
            "row_2": ("Occupancy rate", {"Occupancy rate": 0.7}),
        }
    )
    ranker.push_answers(_pick("Line item 0 total"))
    ranker.push_answers(_verify(0.3))
    snap = await _turn(rules_graph(parser, ScriptedModel(), ranker), "загрузка отеля")
    assert snap.next == ("ask_user",)
    assert "Line item 0 total" in snap.values["user_question"]
    assert snap.values["citations"] == []


async def test_yes_to_the_menu_reads_the_row_with_the_original_question(
    caplog: pytest.LogCaptureFixture,
) -> None:
    graph = rules_graph(_hotel(), ScriptedModel(), _ranker("Occupancy rate", 0.5))
    paused = await _turn(graph, "загрузка отеля")
    assert paused.next == ("ask_user",)
    snap = await _resume(graph, "1")
    assert snap.next == ()
    assert "71" in snap.values["draft"]
    assert snap.values["question"] == "загрузка отеля"
    assert snap.values["ask"] == {}
    assert "ask answered kind=row_verify choice=yes via=code" in _infos(caplog)


@pytest.mark.parametrize("word", ["да", "Да.", "1"])
async def test_yes_words_of_the_code_read_the_row(word: str) -> None:
    graph = rules_graph(_hotel(), ScriptedModel(), _ranker("Occupancy rate", 0.5))
    await _turn(graph, "загрузка отеля")
    snap = await _resume(graph, word)
    assert "71" in snap.values["draft"]


@pytest.mark.parametrize("word", ["2", "нет", "Нет."])
async def test_no_to_the_menu_closes_it_without_a_row(
    word: str, caplog: pytest.LogCaptureFixture
) -> None:
    graph = rules_graph(_hotel(), ScriptedModel(), _ranker("Occupancy rate", 0.5))
    await _turn(graph, "загрузка отеля")
    snap = await _resume(graph, word)
    assert snap.next == ()
    assert "71" not in snap.values["draft"]
    assert "назовите" in snap.values["draft"].lower()
    assert _gaps(snap) == ["declined:row_verify"]
    assert snap.values["satisfactory"] is False
    assert snap.values["ask"] == {}
    assert "ask closed reason=declined kind=row_verify" in "\n".join(_infos(caplog))


async def test_another_text_after_the_menu_is_a_new_question() -> None:
    ranker = _ranker("Occupancy rate", 0.5)
    ranker.push("books", BOOKS).push("values", _VALUES)
    graph = rules_graph(_hotel(), ScriptedModel(), ranker)
    await _turn(graph, "загрузка отеля")
    snap = await _resume(graph, "покажи Occupancy rate")
    assert snap.values["question"] == "покажи Occupancy rate"
    assert "71" in snap.values["draft"]


def _traffic() -> FakeParser:
    parser = FakeParser()
    parser.rows[JOB] = [catalog_row("traffic", "Traffic Evolution")]
    parser.axes = [{"id": "forecast", "periods": [{"period_key": "2015"}]}]
    parser.observations[(JOB, "traffic")] = [
        observation("traffic", "2015", "1000", "B5", label="Traffic Evolution")
    ]
    return parser


async def test_the_menu_resumes_with_the_router_on_and_off() -> None:
    # Продолжение не зависит от флага роутера: пауза строки не идёт через ``route``.
    for router in (True, False):
        ranker = router_ranker("row") if router else FakeRanker().push("books", BOOKS)
        ranker.push_answers(_pick("Traffic Evolution")).push_answers(_verify(0.4))
        ranker.push("values", _VALUES)
        graph = router_graph(ranker, parser=_traffic(), router=router)
        paused = await router_ask(graph, "что-то про трафик")
        assert paused.next == ("ask_user",)
        snap = await router_reply(graph, "1")
        assert "1000" in snap.values["draft"]


async def test_an_asked_row_is_a_prior_turn_only_after_the_yes() -> None:
    ranker = router_ranker("row")
    ranker.push_answers(_pick("Traffic Evolution")).push_answers(_verify(0.4))
    ranker.push("values", _VALUES)
    graph = router_graph(ranker, parser=_traffic())
    paused = await router_ask(graph, "что-то про трафик")
    assert paused.next == ("ask_user",)
    assert not paused.values.get("prior_turns")
    snap = await router_reply(graph, "1")
    assert snap.values["prior_turns"][-1]["row"] == "Traffic Evolution"
    assert snap.values["prior_turns"][-1]["question"] == "что-то про трафик"


async def test_the_words_ask_resumes_the_mode_it_did_not_answer() -> None:
    # «Почему» про строку без трассы ушло в ход строки и встало на «Вы про строку?»: после «да»
    # ответ говорит, что «почему» не разобрано, как и без паузы.
    ranker = router_ranker("why")
    ranker.push_answers(_pick("Traffic Evolution")).push_answers(_verify(0.4))
    ranker.push("values", _VALUES)
    graph = router_graph(ranker, parser=_traffic())
    paused = await router_ask(graph, "почему про трафик так")
    assert paused.next == ("ask_user",)
    assert paused.values["ask"]["kind"] == "row_verify"
    snap = await router_reply(graph, "да")
    assert "1000" in snap.values["draft"]
    assert "Почему" in snap.values["draft"]


# --- P2-1: одна подпись на нескольких листах ----------------------------------------------------


def _twins(order: str) -> FakeParser:
    parser = _hotel()
    twin = _fact("occ2", "Occupancy rate")
    twin["sheet"] = "Annex"
    if order == "twin_first":
        parser.rows["job-1"].insert(0, twin)
    else:
        parser.rows["job-1"].append(twin)
    parser.context = {
        "blocks": [
            {
                "rows": [
                    {
                        "row_key": "occ",
                        "label": "Occupancy rate",
                        "sheet": "Model",
                        "cells": [{"role": "value", "cached_value": "100"}],
                    },
                    {
                        "row_key": "occ2",
                        "label": "Occupancy rate",
                        "sheet": "Annex",
                        "cells": [{"role": "value", "cached_value": "999"}],
                    },
                ]
            }
        ]
    }
    return parser


def _assert_places_menu(snap: Any) -> None:
    """Подпись в двух местах: пауза с меню по местам, ни одной ячейки, ответа ещё нет."""
    assert snap.next == ("ask_user",)
    ask = snap.values["ask"]
    assert ask["kind"] == "row_place"
    assert [item["label"] for item in ask["options"]] == [
        "лист Annex",
        "лист Model, раздел Hotel KPIs",
    ]
    text = snap.values["user_question"]
    assert "1. лист Annex" in text and "2. лист Model, раздел Hotel KPIs" in text
    assert snap.values["draft"] == ""
    assert snap.values["satisfactory"] is False
    assert snap.values["gaps"] == ["row_places"]
    assert snap.values["citations"] == []
    assert snap.values["evidence"] == []


@pytest.mark.parametrize("order", ["twin_first", "twin_last"])
async def test_one_label_on_two_sheets_asks_which_place_when_sure(
    order: str, caplog: pytest.LogCaptureFixture
) -> None:
    ranker = _ranker("Occupancy rate", 0.9, values=False)
    snap = await _turn(rules_graph(_twins(order), ScriptedModel(), ranker), "загрузка отеля")
    _assert_places_menu(snap)
    assert "row meaning ambiguous places=2 outcome=sure" in _infos(caplog)


@pytest.mark.parametrize(
    ("reply", "value", "other"),
    [("1", "999", "100"), ("2", "100", "999"), ("лист Model, раздел Hotel KPIs", "100", "999")],
)
async def test_the_place_reply_reads_the_row_of_that_place(
    reply: str, value: str, other: str, caplog: pytest.LogCaptureFixture
) -> None:
    ranker = _ranker("Occupancy rate", 0.9)
    graph = rules_graph(_twins("twin_last"), ScriptedModel(), ranker)
    await _turn(graph, "загрузка отеля")
    snap = await _resume(graph, reply)
    assert snap.next == ()
    assert value in snap.values["draft"] and other not in snap.values["draft"]
    # Исходный вопрос, без пометки о неудаче: пауза не оставляет gap после ответа.
    assert snap.values["question"] == "загрузка отеля"
    # Значение из контекста книги без цитаты ячейки: причина названа (#31), другой gap не остаётся.
    assert snap.values["gaps"] == ["citation:none"]
    assert "ask answered kind=row_place choice=place via=code" in _infos(caplog)


async def test_the_place_reply_in_words_is_read_by_the_clm() -> None:
    ranker = _ranker("Occupancy rate", 0.9)
    graph = rules_graph(_twins("twin_last"), ScriptedModel(), ranker)
    await _turn(graph, "загрузка отеля")
    # Ответ на слова идёт перед оставшимся в очереди выбором аспекта.
    ranker._queue.insert(0, {"words": ("2", {"2": 0.9, "1": 0.05})})
    snap = await _resume(graph, "та, что в основной модели")
    assert "100" in snap.values["draft"] and "999" not in snap.values["draft"]


async def test_another_text_after_the_place_menu_is_a_new_question() -> None:
    ranker = _ranker("Occupancy rate", 0.9)
    graph = rules_graph(_twins("twin_last"), ScriptedModel(), ranker)
    await _turn(graph, "загрузка отеля")
    ranker.push("books", BOOKS).push("values", _VALUES)
    snap = await _resume(graph, "покажи Parking income, annual")
    assert snap.values["question"] == "покажи Parking income, annual"
    assert snap.values["ask"] == {}


@pytest.mark.parametrize("order", ["twin_first", "twin_last"])
async def test_in_the_doubt_zone_the_row_is_asked_first_and_the_places_after_yes(
    order: str, caplog: pytest.LogCaptureFixture
) -> None:
    ranker = _ranker("Occupancy rate", 0.5)
    graph = rules_graph(_twins(order), ScriptedModel(), ranker)
    paused = await _turn(graph, "загрузка отеля")
    assert paused.values["ask"]["kind"] == "row_verify"
    snap = await _resume(graph, "да")
    _assert_places_menu(snap)
    assert "row meaning ambiguous places=2 outcome=ask" in _infos(caplog)
    assert not [line for line in _infos(caplog) if line.startswith("row matched")]
    snap = await _resume(graph, "2")
    assert "100" in snap.values["draft"] and "999" not in snap.values["draft"]


async def test_the_place_menu_keeps_the_prior_of_the_turn() -> None:
    parser = _rates()
    twin = catalog_row("base2", "Base rate", sheet="Annex")
    parser.rows[JOB].append(twin)
    parser.observations[(JOB, "base2")] = [
        observation("base2", "2015", "55", "B9", label="Base rate")
    ]
    ranker = FakeRanker().push("books", BOOKS).push_route("row").push("values", _VALUES)
    graph = router_graph(ranker, parser=parser)
    await router_ask(graph, "Покажи Special rate")
    ranker.push("books", BOOKS).push_answers(_follow(0.6)).push_route("row")
    ranker.push_answers(_BASE).push_answers(_YES)
    paused = await router_ask(graph, "А базовая за 2015?")
    assert paused.values["ask"]["kind"] == "row_place"
    assert "Прошлый вопрос: «Покажи Special rate»" in paused.values["turn_prior"]


async def test_the_option_text_does_not_depend_on_the_catalog_order() -> None:
    texts = []
    for order in ("twin_first", "twin_last"):
        ranker = _ranker("Occupancy rate", 0.9, values=False)
        await _turn(rules_graph(_twins(order), ScriptedModel(), ranker), "загрузка отеля")
        first = [c for c in ranker.calls if "row" in c.get("questions", {})][0]
        texts.append(first["questions"]["row"]["Occupancy rate"])
    assert texts[0] == texts[1]
    # Пары «лист, раздел», а не два списка по отдельности.
    assert texts[0] == "Occupancy rate (лист Annex | лист Model; раздел Hotel KPIs)"


async def test_one_label_in_two_sections_of_one_sheet_asks_too() -> None:
    parser = FakeParser()
    first = _fact("a", "Net rate")
    first["label_path"] = ["Hotel A", "Net rate"]
    second = _fact("b", "Net rate")
    second["label_path"] = ["Hotel B", "Net rate"]
    parser.rows["job-1"] = [first, second, _fact("c", "Other line")]
    parser.context = _context("a", "Net rate", "5")
    ranker = _ranker("Net rate", 0.9, values=False)
    snap = await _turn(rules_graph(parser, ScriptedModel(), ranker), "чистая ставка")
    assert snap.values["ask"]["kind"] == "row_place"
    labels = [item["label"] for item in snap.values["ask"]["options"]]
    assert labels == ["лист Model, раздел Hotel A", "лист Model, раздел Hotel B"]
    assert snap.values["citations"] == []


async def test_a_label_with_one_place_still_answers() -> None:
    snap = await _turn(
        rules_graph(_hotel(), ScriptedModel(), _ranker("Occupancy rate", 0.9)), "загрузка отеля"
    )
    assert "71" in snap.values["draft"]


# --- P1-2: после меню ход идёт с тем же прошлым ходом и вопросом ---------------------------------


def _rates() -> FakeParser:
    parser = _rates_parser()
    parser.rows[JOB].append(catalog_row("spec", "Special rate"))
    parser.observations[(JOB, "spec")] = [
        observation("spec", "2015", "12", "B7", label="Special rate")
    ]
    return parser


_YES = {"verify": ("yes", {"yes": 0.9, "no": 0.1})}
_BASE = {"row": ("Base rate", {"Base rate": 0.9})}


def _meaning_states(ranker: FakeRanker) -> list[str]:
    return [
        call["state"]
        for call in ranker.calls
        if any(name == "verify" or name.startswith("row") for name in call.get("questions", {}))
    ]


async def _first_turn(graph: Any) -> None:
    await router_ask(graph, "Покажи Base rate")


async def _second_turn(*, menu: bool, follow: float) -> tuple[Any, FakeRanker]:
    """Второй ход чата «А за 2015?»; ``menu``: роутер не уверен в пути, человек отвечает «2»."""
    ranker = FakeRanker().push("books", BOOKS).push_route("row").push("values", _VALUES)
    graph = router_graph(ranker, parser=_rates())
    await _first_turn(graph)
    ranker.calls.clear()
    ranker.push("books", BOOKS).push_answers(_follow(follow))
    if menu:
        ranker.push_route("metric", kind_probabilities=_UNSURE)
    else:
        ranker.push_route("row")
    ranker.push_answers(_BASE).push_answers(_YES).push("values", _VALUES)
    snap = await router_ask(graph, "А за 2015?")
    if menu:
        assert snap.next == ("ask_user",)
        snap = await router_reply(graph, "2")
    return snap, ranker


async def test_a_row_chosen_in_the_menu_is_searched_with_the_same_prior_as_without_it(
    caplog: pytest.LogCaptureFixture,
) -> None:
    _snap, with_menu = await _second_turn(menu=True, follow=0.6)
    _snap, without = await _second_turn(menu=False, follow=0.6)
    shown = _meaning_states(without)
    assert len(shown) == 2 and "Прошлый вопрос: «Покажи Base rate»" in shown[0]
    assert _meaning_states(with_menu) == shown
    assert "menu resume prior=kept kind=route_pick" in _infos(caplog)


async def test_the_answer_after_the_menu_is_the_same_row_as_without_it() -> None:
    with_menu, _ranker1 = await _second_turn(menu=True, follow=0.6)
    without, _ranker2 = await _second_turn(menu=False, follow=0.6)
    assert with_menu.values["prior_turns"] == without.values["prior_turns"]
    assert with_menu.values["draft"] == without.values["draft"]
    assert with_menu.values["prior_turns"][-1]["row"] == "Base rate"
    assert with_menu.values["question"] == "А за 2015?"


async def test_a_question_that_does_not_continue_goes_without_prior_after_the_menu(
    caplog: pytest.LogCaptureFixture,
) -> None:
    _snap, with_menu = await _second_turn(menu=True, follow=0.05)
    assert _meaning_states(with_menu) == ["А за 2015?", "А за 2015?"]
    assert "menu resume prior=none kind=route_pick" in _infos(caplog)


async def test_the_prior_of_a_menu_does_not_outlive_the_turn() -> None:
    snap, _ranker = await _second_turn(menu=True, follow=0.6)
    assert snap.values["turn_prior"]
    assert new_turn_input("Следующий вопрос", JOB)["turn_prior"] == ""


async def test_a_declined_metric_menu_keeps_the_prior_for_the_row_turn() -> None:
    ranker = FakeRanker().push("books", BOOKS).push_route("row").push("values", _VALUES)
    graph = router_graph(ranker, parser=_rates(), fas=_fas())
    await _first_turn(graph)
    ranker.calls.clear()
    ranker.push("books", BOOKS).push_answers(_follow(0.6))
    ranker.push_route("metric", metric="dscr", metric_probabilities={"dscr": 0.40, "icr": 0.30})
    paused = await router_ask(graph, "А за 2015?")
    assert paused.next == ("ask_user",)
    assert paused.values["ask"]["kind"] == "metric_pick"
    # После «0» тема проверяется заново, затем идёт ход строки.
    ranker.push("books", BOOKS).push_answers(_BASE).push_answers(_YES).push("values", _VALUES)
    snap = await router_reply(graph, "0")
    states = _meaning_states(ranker)
    assert len(states) == 2
    assert all("Прошлый вопрос: «Покажи Base rate»" in state for state in states)
    assert "Base rate" in snap.values["draft"] or "7" in snap.values["draft"]


async def test_the_metric_menu_keeps_the_original_question_in_the_prior_turn() -> None:
    split = {"dscr": 0.40, "icr": 0.30}
    ranker = router_ranker("metric", metric="dscr", metric_probabilities=split)
    graph = router_graph(ranker, fas=_fas())
    await router_ask(graph, "Какой показатель за 2016?")
    snap = await router_reply(graph, "2")
    assert snap.values["prior_turns"][-1]["question"] == "Какой показатель за 2016?"
    assert snap.values["prior_turns"][-1]["metric"] == "icr"


# --- P2-2: ниже порога «продолжает ли» прошлый ход нигде не появляется ---------------------------


def _calls_with_prior(ranker: FakeRanker) -> list[str]:
    """Вопросы к CLM, в тексте которых есть прошлый ход, кроме самого вопроса «продолжает ли»."""
    return [
        call["state"]
        for call in ranker.calls
        if "Прошлый вопрос" in call["state"] and "follow" not in call.get("questions", {})
    ]


@pytest.mark.parametrize("p_yes", [0.0, 0.1, 0.19, 0.1999])
async def test_below_the_follow_floor_the_prior_is_in_no_request_and_no_state(
    p_yes: float,
) -> None:
    ranker = _ranker_for_metric_after_metric(p_yes)
    graph = router_graph(ranker, fas=_fas())
    await router_ask(graph, "Какой DSCR за 2016?")
    ranker.calls.clear()
    ranker.push("books", BOOKS).push_answers(_follow(p_yes))
    ranker.push_route("metric", metric="icr", metric_probabilities={"icr": 0.9})
    snap = await router_ask(graph, "Какой ICR за 2020?")
    assert _calls_with_prior(ranker) == []
    assert snap.values["turn_prior"] == ""
    # Прошлым ходом стал этот ход, а не DSCR.
    assert [p["metric"] for p in snap.values["prior_turns"]] == ["icr"]


def _ranker_for_metric_after_metric(_p_yes: float) -> FakeRanker:
    return FakeRanker().push("books", BOOKS).push_route("metric", metric="dscr")


async def test_at_the_follow_floor_itself_the_prior_goes_by_the_rule_not_below_it() -> None:
    # p(yes) ровно на пороге — «не ниже»: прошлый ход идёт (docs/architecture.md §8).
    ranker = _ranker_for_metric_after_metric(0.2)
    graph = router_graph(ranker, fas=_fas())
    await router_ask(graph, "Какой DSCR за 2016?")
    ranker.calls.clear()
    ranker.push("books", BOOKS).push_answers(_follow(0.2))
    ranker.push_route("metric", metric="icr", metric_probabilities={"icr": 0.9})
    await router_ask(graph, "Какой ICR за 2020?")
    # Прошлый ход видят роутер и шаг цикла «какой ещё показатель»: у обоих один текст состояния.
    assert len(_calls_with_prior(ranker)) == 2


async def test_below_the_follow_floor_the_row_search_by_meaning_has_no_prior() -> None:
    ranker = FakeRanker().push("books", BOOKS).push_route("row").push("values", _VALUES)
    graph = router_graph(ranker, parser=_rates())
    await _first_turn(graph)
    ranker.calls.clear()
    ranker.push("books", BOOKS).push_answers(_follow(0.19)).push_route("row")
    ranker.push_answers(_BASE).push_answers(_YES).push("values", _VALUES)
    snap = await router_ask(graph, "А за 2015?")
    assert _calls_with_prior(ranker) == []
    assert _meaning_states(ranker) == ["А за 2015?", "А за 2015?"]
    assert snap.values["turn_prior"] == ""


# --- P2-3: что живёт после меню, а что нет (поведение по §2 и §8; тесты фиксируют его) ------------


async def test_a_concept_pick_by_number_and_by_exact_label_writes_the_same_decision() -> None:
    from tests import test_ask_user as ask

    bodies = []
    for reply in ("2", "Денежный поток"):
        fas = ask._fas()
        graph = ask._graph(fas, ask._ranker(), ask._row_miss())
        await ask._ask(graph)
        await ask._reply(graph, reply)
        bodies.append(fas.decisions[0]["decisions"])
    assert bodies[0] == bodies[1]
    assert bodies[0][0]["kind"] == "concept.set"
    assert bodies[0][0]["target"] == "bk2"


async def test_free_words_on_a_concept_pick_write_nothing_and_are_a_new_question() -> None:
    from tests import test_ask_user as ask

    fas = ask._fas()
    graph = ask._graph(fas, ask._ranker(), ask._row_miss().push_text("ещё"))
    await ask._ask(graph)
    snap = await ask._reply(graph, "вторая")
    assert fas.decisions == []
    assert snap.values["question"] == "вторая"
    assert snap.values["ask"] == {}


def _periods_parser() -> FakeParser:
    parser = FakeParser()
    parser.rows[JOB] = [catalog_row("traffic", "Traffic Evolution")]
    parser.axes = [{"id": "forecast", "periods": [{"period_key": "2015"}, {"period_key": "2016"}]}]
    parser.observations[(JOB, "traffic")] = [
        observation("traffic", "2015", "1000", "B5", label="Traffic Evolution"),
        observation("traffic", "2016", "1100", "C5", label="Traffic Evolution"),
    ]
    return parser


async def test_the_period_of_the_question_goes_with_it_through_the_menu_and_stops_there() -> None:
    # Период — часть вопроса, а не меню: выбор пути вопрос не меняет (§8), поэтому «за 2016» живёт
    # до конца этого хода. Следующий вопрос начинается без него: ``new_turn_input``.
    ranker = router_ranker("metric", kind_probabilities=_UNSURE)
    graph = router_graph(ranker, parser=_periods_parser())
    await router_ask(graph, "Покажи Traffic Evolution за 2016")
    snap = await router_reply(graph, "2")
    assert "1100" in snap.values["draft"] and "1000" not in snap.values["draft"]
    ranker.push("books", BOOKS).push_answers(_follow(0.05)).push_route("row")
    snap = await router_ask(graph, "Покажи Traffic Evolution")
    assert "1100" in snap.values["draft"] and "1000" in snap.values["draft"]


async def test_the_declined_path_menu_names_no_second_part_because_it_answers_nothing(
    caplog: pytest.LogCaptureFixture,
) -> None:
    # «0» в меню пути закрывает вопрос целиком, ответа по частям нет: вторая часть (``then``)
    # остаётся только в WARNING, а ответ — «ни один вариант не подходит» (§8, «Ответ на меню»).
    ranker = router_ranker("metric", kind_probabilities=_UNSURE, then="why")
    graph = router_graph(ranker, parser=_periods_parser())
    await router_ask(graph, "Почему Traffic Evolution за 2016")
    snap = await router_reply(graph, "0")
    assert _gaps(snap) == ["declined:route_pick"]
    assert snap.values["draft"].startswith("Понял: ни один вариант не подходит")


# --- тихие сбои: режим при отказе, правдивый лог, отложенный показатель ---------------------


async def test_a_declined_row_menu_names_the_mode_it_did_not_answer(
    caplog: pytest.LogCaptureFixture,
) -> None:
    ranker = router_ranker("why")
    ranker.push_answers(_pick("Traffic Evolution")).push_answers(_verify(0.4))
    graph = router_graph(ranker, parser=_traffic())
    paused = await router_ask(graph, "почему про трафик так")
    assert paused.values["ask"]["kind"] == "row_verify"
    snap = await router_reply(graph, "нет")
    assert "then_unanswered:why" in _gaps(snap)
    assert snap.values["satisfactory"] is False
    assert "declined:row_verify" in _gaps(snap)
    assert "row verify second part lost reason=declined parts=why" in _warns(caplog)


async def test_a_new_question_after_the_row_menu_logs_the_lost_second_part(
    caplog: pytest.LogCaptureFixture,
) -> None:
    ranker = router_ranker("why")
    ranker.push_answers(_pick("Traffic Evolution")).push_answers(_verify(0.4))
    model = ScriptedModel().push_text("Здравствуйте.")
    graph = router_graph(ranker, parser=_traffic(), model=model)
    await router_ask(graph, "почему про трафик так")
    ranker.push("books", BOOKS).push_route("other")
    await router_reply(graph, "Привет")
    assert "row verify second part lost reason=not_a_choice parts=why" in _warns(caplog)


async def test_the_resume_log_says_unused_where_the_prior_is_not_read(
    caplog: pytest.LogCaptureFixture,
) -> None:
    split = {"dscr": 0.40, "icr": 0.30}
    ranker = router_ranker("metric", metric="dscr", metric_probabilities=split)
    graph = router_graph(ranker, fas=_fas())
    await router_ask(graph, "Какой показатель за 2016?")
    await router_reply(graph, "2")
    lines = _infos(caplog)
    assert "menu resume prior=unused kind=metric_pick" in lines
    assert not [line for line in lines if line.startswith("menu resume prior=kept kind=metric")]


async def test_a_row_missing_after_the_yes_is_searched_with_the_kept_prior() -> None:
    ranker = FakeRanker().push("books", BOOKS).push_route("row").push("values", _VALUES)
    parser = _rates()
    graph = router_graph(ranker, parser=parser)
    await _first_turn(graph)
    ranker.calls.clear()
    ranker.push("books", BOOKS).push_answers(_follow(0.6)).push_route("row")
    ranker.push_answers({"row": ("Special rate", {"Special rate": 0.9})})
    ranker.push_answers({"verify": ("yes", {"yes": 0.4, "no": 0.6})})
    paused = await router_ask(graph, "А специальная?")
    assert paused.values["ask"]["kind"] == "row_verify"
    assert paused.values["turn_prior"]
    # Строка пропала из книги между вопросом и ответом: поиск идёт с тем же прошлым ходом.
    parser.rows[JOB] = [row for row in parser.rows[JOB] if row["label"] != "Special rate"]
    ranker.push_answers(_BASE).push_answers(_YES).push("values", _VALUES)
    await router_reply(graph, "да")
    assert "Прошлый вопрос: «Покажи Base rate»" in _meaning_states(ranker)[-1]


def _metric_book_ranker(probs: dict[str, float]) -> FakeRanker:
    from tests.test_metric_turn import _ranker as metric_ranker

    ranker = metric_ranker("dscr", probs)
    ranker.push_answers(_pick("Traffic Evolution"))
    ranker.push_answers(_verify(0.4))
    return ranker


async def _deferred_turn(probs: dict[str, float]) -> tuple[Any, FakeRanker]:
    from tests.test_metric_turn import _analysis, _book, _ratio
    from tests.test_metric_turn import _fas as metric_fas
    from tests.test_metric_turn import _graph as metric_graph
    from tests.test_row_aspect_empty import _turn_metric

    fas = metric_fas(_analysis([_ratio("2015", 1.5)])).add_metric(
        "adscr", "Среднегодовой DSCR. Подробности после точки"
    )
    ranker = _metric_book_ranker(probs)
    return await _turn_metric(metric_graph(fas, ranker, ScriptedModel(), _book())), ranker


async def test_a_deferred_metric_menu_says_the_row_menu_was_dropped(
    caplog: pytest.LogCaptureFixture,
) -> None:
    snap, _ranker_used = await _deferred_turn({"dscr": 0.40, "icr": 0.30, "adscr": 0.26})
    assert snap.values["ask"]["kind"] == "metric_pick"
    assert snap.values["user_question"].startswith("Строку «Traffic Evolution» дословно не нашёл")
    assert "row verify dropped reason=metric_deferred" in _infos(caplog)


async def test_a_deferred_metric_answer_says_the_row_menu_was_dropped(
    caplog: pytest.LogCaptureFixture,
) -> None:
    from tests.test_metric_turn import _NOT_COMPUTED, _analysis, _book
    from tests.test_metric_turn import _fas as metric_fas
    from tests.test_metric_turn import _graph as metric_graph
    from tests.test_row_aspect_empty import _turn_metric

    ranker = _metric_book_ranker({"dscr": 0.90, "icr": 0.05})
    fas = metric_fas(_analysis([_NOT_COMPUTED]))
    snap = await _turn_metric(metric_graph(fas, ranker, ScriptedModel(), _book()))
    assert snap.next == ()
    assert "dscr не посчитан: grain_unknown." in snap.values["draft"]
    assert "Строку «Traffic Evolution» дословно не нашёл — показал показатель" in (
        snap.values["draft"]
    )
    assert "row verify dropped reason=metric_deferred" in _infos(caplog)


async def test_a_row_chosen_in_the_metric_or_row_menu_asks_the_place_by_the_same_rule() -> None:
    from tests.test_metric_or_row import ASK_ROW, DSCR_ROW, _book, _router

    parser = _book(DSCR_ROW)
    parser.rows[JOB].append(catalog_row("dscr_min2", DSCR_ROW[1], sheet="Other", concept=None))
    parser.observations[(JOB, "dscr_min2")] = [
        observation("dscr_min2", "2016", "9.99", "C7", label=DSCR_ROW[1])
    ]
    graph = router_graph(_router(), fas=_fas(), parser=parser)
    await router_ask(graph, ASK_ROW)
    paused = await router_reply(graph, "2")
    assert paused.values["ask"]["kind"] == "row_place"
    assert paused.values["gaps"] == ["row_places"]
    snap = await router_reply(graph, "лист Other")
    assert "9.99" in snap.values["draft"] and "1.25" not in snap.values["draft"]
