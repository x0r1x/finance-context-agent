"""Ответ на меню словами (фаза 6б; docs/architecture.md §8, «Ответ на меню словами»).

Номер и точную подпись разбирает код; «строку», «первое» разбирает CLM одним вопросом ``words``.
Книги и ответы синтетические.
"""

from __future__ import annotations

import logging
from typing import Any

import pytest
from langgraph.types import Command

from finance_context_agent.clients.ranker import Choice
from finance_context_agent.graph import pick_by_words
from finance_context_agent.settings import Settings
from finance_context_agent.turn import run_config
from tests import test_ask_user as ask
from tests import test_metric_turn as metric
from tests.fakes import FakeRanker, ScriptedModel
from tests.test_metric_or_row import ASK_ROW, DSCR_ROW, _book, _router
from tests.test_router import BOOKS, _ask, _fas, _graph, _reply

FLOOR = Settings(_env_file=None).pick_words_floor
ZERO_FLOOR = Settings(_env_file=None).pick_zero_floor


@pytest.fixture(autouse=True)
def _capture(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.INFO, logger="finance_context_agent")


def _lines(caplog: pytest.LogCaptureFixture, level: int = 0) -> list[str]:
    return [r.getMessage() for r in caplog.records if r.levelno >= level]


def _words(ranker: FakeRanker) -> list[dict[str, Any]]:
    return [call for call in ranker.calls if "words" in call.get("questions", {})]


def _says(ranker: FakeRanker, key: str, p: float, *others: str) -> FakeRanker:
    """Ответ CLM на вопрос ``words``: выбран ``key`` с вероятностью ``p``, остаток поровну."""
    rest = (1 - p) / max(len(others), 1)
    probabilities = {key: p, **{other: rest for other in others}}
    return ranker.push_answers({"words": (key, probabilities)})


MENU_KEYS = ("1", "2", "0", "new")


# --- меню «показатель или строка»: слова вместо номера -----------------------------------------


@pytest.mark.parametrize(
    ("reply", "key", "row"),
    [
        ("строку", "2", True),
        ("давай строку", "2", True),
        ("посчитай показатель", "1", False),
        ("первое", "1", False),
        ("вторую", "2", True),
    ],
)
async def test_words_choose_the_item_of_the_metric_or_row_menu(
    reply: str, key: str, row: bool, caplog: pytest.LogCaptureFixture
) -> None:
    ranker = _router()
    graph = _graph(ranker, fas=_fas(), parser=_book(DSCR_ROW))
    await _ask(graph, ASK_ROW)
    _says(ranker, key, 0.9, *(k for k in MENU_KEYS if k != key))
    snap = await _reply(graph, reply)
    if row:
        assert "1.25" in snap.values["draft"]
        assert not snap.values["draft"].startswith("dscr")
    else:
        assert snap.values["draft"].startswith("dscr")
        assert "1.88" in snap.values["draft"]
    (call,) = _words(ranker)
    # CLM видит меню агента и ответ человека; варианты — пункты меню, «0» и «новый вопрос».
    assert "Вопрос можно понять по-разному." in call["state"]
    assert f"Ответ человека: {reply}" in call["state"]
    assert set(call["questions"]["words"]) == set(MENU_KEYS)
    assert f"pick by_words outcome=chosen p=0.90 kind=route_pick key={key}" in _lines(caplog)
    assert snap.values["ask"] == {}


ZERO_TEXT = "Понял: ни один вариант не подходит."


async def test_a_sure_zero_by_words_closes_the_path_menu(caplog: pytest.LogCaptureFixture) -> None:
    ranker = _router()
    fas = _fas()
    model = ScriptedModel()
    graph = _graph(ranker, model=model, fas=fas, parser=_book(DSCR_ROW))
    await _ask(graph, ASK_ROW)
    _says(ranker, "0", 0.97, "1", "2", "new")
    snap = await _reply(graph, "ничего из этого")
    assert snap.values["draft"].startswith(ZERO_TEXT)
    assert "Задайте вопрос иначе" in snap.values["draft"]
    assert snap.values["satisfactory"] is False
    assert "declined:route_pick" in snap.values["gaps"]
    assert model.seen == []
    assert fas.ratio_calls == []
    assert "pick by_words outcome=chosen p=0.97 kind=route_pick key=0" in _lines(caplog)
    assert "ask closed reason=declined kind=route_pick via=words" in _lines(caplog)


async def test_an_unsure_zero_by_words_is_a_new_question(caplog: pytest.LogCaptureFixture) -> None:
    # Ложные «0» у d1 доходят до 0,885 («показатель»): ниже ``PICK_ZERO_FLOOR`` это не выбор.
    ranker = _router()
    graph = _graph(ranker, fas=_fas(), parser=_book(DSCR_ROW))
    await _ask(graph, ASK_ROW)
    _says(ranker, "0", 0.885, "1", "2", "new")
    # Меню пути осталось открытым ходом: новый вопрос сначала проходит «продолжает ли».
    ranker.push("books", BOOKS).push_answers({"follow": ("no", {"no": 0.9})})
    ranker.push_route("metric", metric="icr")
    ranker.push_answers({"named": ("yes", {"yes": 0.7, "no": 0.3})})
    snap = await _reply(graph, "показатель")
    assert snap.values["question"] == "показатель"
    assert ZERO_TEXT not in snap.values["draft"]
    line = "pick by_words outcome=zero_not_taken p=0.89 kind=route_pick key=0 floor=0.90"
    assert line in _lines(caplog)


async def test_the_digit_zero_closes_the_path_menu_with_the_same_text(
    caplog: pytest.LogCaptureFixture,
) -> None:
    ranker = _router()
    graph = _graph(ranker, fas=_fas(), parser=_book(DSCR_ROW))
    await _ask(graph, ASK_ROW)
    snap = await _reply(graph, "0")
    assert snap.values["draft"].startswith(ZERO_TEXT)
    assert "declined:route_pick" in snap.values["gaps"]
    assert _words(ranker) == []
    assert "ask closed reason=declined kind=route_pick via=code" in _lines(caplog)


async def test_the_code_words_for_none_close_the_path_menu_too() -> None:
    graph = _graph(_router(), fas=_fas(), parser=_book(DSCR_ROW))
    await _ask(graph, ASK_ROW)
    snap = await _reply(graph, "ни одна")
    assert snap.values["draft"].startswith(ZERO_TEXT)


async def test_a_sure_zero_by_words_declines_the_metric_menu(
    caplog: pytest.LogCaptureFixture,
) -> None:
    fas = ask._menu_fas()
    ranker = ask._menu_ranker()
    graph = ask._graph(fas, ranker, ask._row_miss().push_text("перевод"))
    await ask._ask(graph)
    _says(ranker, "0", 0.95, "1", "2", "3", "new")
    ranker.push("books", ask.BOOKS)
    await ask._reply(graph, "ничего не подходит")
    assert fas.ratio_calls == []
    assert "ask closed reason=declined kind=metric_pick mode=-" in _lines(caplog)


async def test_pick_by_words_returns_absent_for_a_sure_zero_only() -> None:
    options = [{"n": 1, "label": "a"}]
    menu: dict[str, Any] = {"kind": "route_pick", "options": options, "allow_none": True}
    sure = FakeRanker().push_answers({"words": ("0", {"0": 0.9, "1": 0.05, "new": 0.05})})
    got = await pick_by_words(sure, "меню", "никакой", menu, FLOOR, ZERO_FLOOR)
    assert got is not None and got["kind"] == "absent"
    unsure = FakeRanker().push_answers({"words": ("0", {"0": 0.89, "1": 0.05, "new": 0.06})})
    assert await pick_by_words(unsure, "меню", "никакой", menu, FLOOR, ZERO_FLOOR) is None


@pytest.mark.parametrize("reply", ["а в 2023 и 2024?", "сравнение за 2023", "а за 3 кв. 2024?"])
async def test_a_reply_with_its_own_period_is_a_new_question_without_the_clm(
    reply: str, caplog: pytest.LogCaptureFixture
) -> None:
    # Выбор пункта ведёт исходный вопрос: период из ответа потерялся бы, а ход взял бы прошлый.
    options = [{"n": 1, "label": "значение строки"}, {"n": 2, "label": "сравнение"}]
    menu: dict[str, Any] = {"kind": "route_pick", "options": options}
    ranker = FakeRanker()
    assert await pick_by_words(ranker, "меню", reply, menu, FLOOR, ZERO_FLOOR) is None
    assert ranker.calls == []
    assert any("reason=own_period" in line for line in _lines(caplog))


async def test_a_period_written_in_the_item_is_still_a_choice_by_words() -> None:
    options = [{"n": 1, "label": "план 2024"}, {"n": 2, "label": "факт"}]
    menu: dict[str, Any] = {"kind": "row_place", "options": options}
    ranker = FakeRanker().push_answers({"words": ("1", {"1": 0.9, "2": 0.1, "new": 0.0})})
    got = await pick_by_words(ranker, "меню", "который план 2024", menu, FLOOR, ZERO_FLOOR)
    assert got is not None and got["option"]["n"] == 1


def test_the_zero_floor_is_a_setting_with_a_default(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("PICK_ZERO_FLOOR", raising=False)
    assert Settings(_env_file=None).pick_zero_floor == 0.9
    monkeypatch.setenv("PICK_ZERO_FLOOR", "0.8")
    assert Settings(_env_file=None).pick_zero_floor == 0.8


async def test_a_number_and_a_label_do_not_ask_the_clm() -> None:
    for reply in ("2.", "dscr"):
        ranker = _router()
        graph = _graph(ranker, fas=_fas(), parser=_book(DSCR_ROW))
        await _ask(graph, ASK_ROW)
        await _reply(graph, reply)
        assert _words(ranker) == [], reply


async def test_a_number_that_is_not_in_the_menu_is_a_new_question_without_the_clm() -> None:
    ranker = _router()
    model = ScriptedModel().push_text("Не понял.")
    graph = _graph(ranker, model=model, fas=_fas(), parser=_book(DSCR_ROW))
    await _ask(graph, ASK_ROW)
    await _reply(graph, "7")
    assert _words(ranker) == []


# --- ловушки: это не выбор ---------------------------------------------------------------------


async def test_a_new_question_in_reply_to_the_menu_is_not_a_choice(
    caplog: pytest.LogCaptureFixture,
) -> None:
    ranker = _router()
    graph = _graph(ranker, fas=_fas(), parser=_book(DSCR_ROW))
    await _ask(graph, ASK_ROW)
    # Свой год в ответе: новый вопрос без CLM.
    ranker.push("books", BOOKS).push_answers({"follow": ("no", {"no": 0.9})})
    ranker.push_route("metric", metric="icr")
    snap = await _reply(graph, "а ICR за 2030?")
    assert snap.values["question"] == "а ICR за 2030?"
    assert snap.values["route"] == {}
    assert _words(ranker) == []
    assert "pick by_words outcome=new_question kind=route_pick reason=own_period" in _lines(caplog)
    assert "ask closed reason=not_a_choice kind=route_pick" in _lines(caplog)
    # Показатель из меню не посчитан: ответ про ICR.
    assert snap.values["draft"].startswith("icr")
    assert "1.88" not in snap.values["draft"]


async def test_an_ambiguous_word_with_two_metrics_in_the_menu_is_not_a_choice(
    caplog: pytest.LogCaptureFixture,
) -> None:
    fas = ask._menu_fas()
    fas.analyses["dscr"] = ask._computed()
    ranker = ask._menu_ranker()
    graph = ask._graph(fas, ranker, ask._row_miss().push_text("перевод"))
    await ask._ask(graph)
    # «показатель» подходит к любому из трёх пунктов: CLM называет первый, но с малой вероятностью.
    _says(ranker, "1", 0.40, "2", "3", "0", "new")
    ranker.push("books", ask.BOOKS)
    await ask._reply(graph, "показатель")
    assert fas.ratio_calls == []
    assert "pick by_words outcome=below_floor p=0.40 kind=metric_pick key=1 floor=0.50" in _lines(
        caplog
    )
    assert "ask closed reason=not_a_choice kind=metric_pick mode=-" in _lines(caplog)


async def test_the_floor_is_included() -> None:
    options = [
        {"n": 1, "kind": "metric", "label": "метрика"},
        {"n": 2, "kind": "row", "label": "строка"},
    ]
    menu: dict[str, Any] = {"kind": "route_pick", "options": options, "allow_none": True}
    sure = {"2": FLOOR, "1": 0.3, "0": 0.1, "new": 0.1}
    ranker = FakeRanker().push_answers({"words": ("2", sure)})
    assert await pick_by_words(ranker, "меню", "строку", menu, FLOOR, ZERO_FLOOR) == {
        "kind": "set",
        "option": options[1],
    }
    unsure = {"2": FLOOR - 0.01, "1": 0.4, "0": 0.1}
    ranker = FakeRanker().push_answers({"words": ("2", unsure)})
    assert await pick_by_words(ranker, "меню", "строку", menu, FLOOR, ZERO_FLOOR) is None


async def test_a_failed_clm_is_a_warning_and_a_new_question(
    caplog: pytest.LogCaptureFixture,
) -> None:
    secret = "секретный-текст-ответа"
    ranker = _router()
    model = ScriptedModel().push_text("ok")
    graph = _graph(ranker, model=model, fas=_fas(), parser=_book(DSCR_ROW))
    await _ask(graph, ASK_ROW)
    # В очереди ничего для ``words``: клиент CLM упал.
    snap = await _reply(graph, f"строку {secret}")
    warnings = _lines(caplog, logging.WARNING)
    assert any(
        line.startswith("pick by_words outcome=failed p=0.00 kind=route_pick key=- error=Model")
        for line in warnings
    )
    assert "ask closed reason=not_a_choice kind=route_pick" in _lines(caplog)
    assert snap.values["ask"] == {}
    assert not any(secret in line for line in _lines(caplog))


async def test_an_unknown_key_from_the_clm_is_a_warning(
    caplog: pytest.LogCaptureFixture,
) -> None:
    menu: dict[str, Any] = {"kind": "route_pick", "options": [{"n": 1, "label": "a"}]}

    class Odd:
        async def choose_many(self, state: str, questions: dict[str, Any]) -> Any:
            return {"words": Choice("9", {"9": 0.9})}

    assert await pick_by_words(Odd(), "меню", "а", menu, FLOOR, ZERO_FLOOR) is None
    assert "pick by_words outcome=failed p=0.90 kind=route_pick key=9 reason=unknown_key" in _lines(
        caplog, logging.WARNING
    )


async def test_no_ranker_is_a_warning(caplog: pytest.LogCaptureFixture) -> None:
    menu: dict[str, Any] = {"kind": "route_pick", "options": [{"n": 1, "label": "a"}]}
    assert await pick_by_words(None, "меню", "а", menu, FLOOR, ZERO_FLOOR) is None
    assert "pick by_words outcome=failed p=0.00 kind=route_pick key=- reason=no_ranker" in _lines(
        caplog, logging.WARNING
    )


# --- меню сервиса анализа ----------------------------------------------------------------------


async def test_words_do_not_write_a_decision_to_the_service(
    caplog: pytest.LogCaptureFixture,
) -> None:
    # Ответ словами на вопрос о строке записал бы решение в сервис по угадке модели: не берём.
    fas = ask._fas()
    ranker = ask._ranker()
    graph = ask._graph(fas, ranker, ask._row_miss().push_text("ещё"))
    await ask._ask(graph)
    await ask._reply(graph, "вторая")
    assert _words(ranker) == []
    assert fas.decisions == []
    assert "pick by_words skipped words_not_for=concept_pick" in _lines(caplog)


async def test_a_new_question_with_a_word_of_a_label_is_not_a_choice(
    caplog: pytest.LogCaptureFixture,
) -> None:
    fas = ask._menu_fas()
    fas.analyses["dscr"] = ask._computed()
    ranker = ask._menu_ranker()
    graph = ask._graph(fas, ranker, ask._row_miss().push_text("перевод"))
    await ask._ask(graph)
    # В подписи пункта 2 есть «ICR»; вопрос про ICR — не выбор пункта.
    _says(ranker, "new", 0.8, "1", "2", "3", "0")
    ranker.push("books", ask.BOOKS)
    snap = await ask._reply(graph, "а какой ICR?")
    assert fas.ratio_calls == []
    assert snap.values["question"] == "а какой ICR?"
    assert "pick by_words outcome=new_question p=0.80 kind=metric_pick key=new" in _lines(caplog)


async def test_the_confirmation_of_a_metric_is_not_read_by_words() -> None:
    # У подтверждения один вариант, а «нет» там значит своё: слова не отдаём CLM.
    fas = metric._fas(metric._analysis([metric._ratio("2015", 1.5)]))
    ranker = metric._ranker("dscr", {"dscr": 0.38, "icr": 0.10})
    model = ScriptedModel().push_text("перевод").push_text("ещё")
    graph = metric._graph(fas, ranker, model, metric._book())
    snap = await metric._turn(graph)
    assert snap.values["ask"]["kind"] == "metric_confirm"
    await graph.ainvoke(Command(resume="пожалуй, да"), run_config("t"), durability="sync")
    assert _words(ranker) == []
    assert fas.ratio_calls == []


def test_the_words_question_is_counted_in_the_worst_case_of_a_turn() -> None:
    settings = Settings(_env_file=None, router_enabled=True)
    without = 3 * settings.fas_wait_sec + 3 * settings.parser_timeout_sec
    # Под отдельной блокировкой: один CLM на поиск книги и один на ответ словами.
    assert settings.compare_books_worst(1, menu_reply=True) == (
        without + 2 * settings.ranker_timeout_sec
    )


def test_the_floor_is_a_setting_with_a_default(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("PICK_WORDS_FLOOR", raising=False)
    assert Settings(_env_file=None).pick_words_floor == 0.5
    monkeypatch.setenv("PICK_WORDS_FLOOR", "0.7")
    assert Settings(_env_file=None).pick_words_floor == 0.7
    monkeypatch.setenv("PICK_WORDS_FLOOR", "")
    assert Settings(_env_file=None).pick_words_floor == 0.5
