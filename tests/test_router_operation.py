"""Вид операции — четвёртый вопрос роутера (docs/architecture.md §8, «Операция над значениями»).

Слова вопроса остаются главными; CLM решает, только когда слов операции нет. Книги синтетические.
"""

from __future__ import annotations

import logging
from typing import Any

import pytest

from finance_context_agent.clients.ranker import Choice, Margins
from finance_context_agent.routing import (
    OPERATION_CRITERIA,
    build_route,
    path_menu_ask,
)
from tests.fakes import FakeParser, FakeRanker, ScriptedModel, catalog_row, observation
from tests.test_operations import _book, _obs, _row
from tests.test_router import BOOKS, _graph, _lines

ROUTER_LOG = "finance_context_agent"
VALUES = {"values": 0.95, "structure": 0.03, "reading": 0.02}
JOB = "job-1"
MARGINS = Margins(pick_floor=0.55, pick_gap=0.15, menu_floor=0.25, menu_cap=4)


def _parser() -> FakeParser:
    return _book(
        [_row("m", "Маржа по сегменту B")],
        {"m": _obs("m", [("2022", "100"), ("2023", "125")])},
    )


def _ranker(operation: str, **kwargs: Any) -> FakeRanker:
    """Проверка темы, роутер (вид ``row``) с заданной операцией, выбор вида чтения строки."""
    ranker = FakeRanker().push("books", BOOKS).push_route("row", operation=operation, **kwargs)
    return ranker.push("values", VALUES)


async def _ask(ranker: FakeRanker, question: str, *, router: bool = True):
    from tests.test_router import _ask as ask

    return await ask(_graph(ranker, parser=_parser(), router=router), question)


def _operation_calls(ranker: FakeRanker) -> list[dict[str, Any]]:
    return [call for call in ranker.calls if "operation" in call.get("questions", {})]


# --- сначала красные: слов нет, операцию называет CLM ---


async def test_the_model_names_a_change_in_percent_when_the_words_do_not(caplog) -> None:
    caplog.set_level(logging.INFO, logger=ROUTER_LOG)
    ranker = _ranker("change_percent")
    snap = await _ask(ranker, "Во сколько мы поднялись по Маржа по сегменту B с 2022 по 2023?")
    assert "+25.00%" in snap.values["draft"]
    assert any(
        s.get("operation") for s in snap.values["steps"]
    ), "операция CLM должна быть выполнена"
    assert (
        "router operation choice=change_percent outcome=take source=clm" in _lines(caplog)
    )


async def test_a_phrase_outside_the_word_list_is_read_by_the_model() -> None:
    ranker = _ranker("change")
    snap = await _ask(ranker, "Сколько мы прибавили по Маржа по сегменту B с 2022 по 2023")
    assert "+25.00" in snap.values["draft"]


async def test_none_for_a_plain_read_gives_no_operation(caplog) -> None:
    caplog.set_level(logging.INFO, logger=ROUTER_LOG)
    ranker = _ranker("none")
    snap = await _ask(ranker, "Покажи Маржа по сегменту B за 2022 и 2023")
    assert not any(s.get("operation") for s in snap.values["steps"])
    assert "| 2023 |" in snap.values["draft"]
    assert "router operation choice=none outcome=none source=none" in _lines(caplog)


async def test_an_unsure_model_gives_no_operation_and_a_log_line(caplog) -> None:
    caplog.set_level(logging.INFO, logger=ROUTER_LOG)
    unsure = {"change": 0.40, "share": 0.35, "none": 0.10, "ratio": 0.05, "first": 0.05,
              "sum": 0.03, "change_percent": 0.02}
    ranker = _ranker("change", operation_probabilities=unsure)
    snap = await _ask(ranker, "Сколько мы прибавили по Маржа по сегменту B с 2022 по 2023")
    assert not any(s.get("operation") for s in snap.values["steps"])
    assert any(
        line.startswith("router operation choice=") and "outcome=menu" in line
        for line in _lines(caplog)
    )


async def test_words_win_over_the_model_and_the_conflict_is_logged(caplog) -> None:
    caplog.set_level(logging.INFO, logger=ROUTER_LOG)
    ranker = _ranker("share")
    snap = await _ask(
        ranker, "На сколько процентов выросла Маржа по сегменту B с 2022 по 2023?"
    )
    assert "+25.00%" in snap.values["draft"]
    assert "router operation choice=share outcome=take source=conflict" in _lines(caplog)


async def test_words_and_model_agree(caplog) -> None:
    caplog.set_level(logging.INFO, logger=ROUTER_LOG)
    ranker = _ranker("change_percent")
    snap = await _ask(
        ranker, "На сколько процентов выросла Маржа по сегменту B с 2022 по 2023?"
    )
    assert "+25.00%" in snap.values["draft"]
    assert "router operation choice=change_percent outcome=take source=both" in _lines(caplog)


async def test_an_operation_without_operands_is_a_named_gap() -> None:
    ranker = _ranker("share")
    snap = await _ask(ranker, "Покажи Маржа по сегменту B за 2022 и 2023, какая часть")
    assert snap.values["satisfactory"] is False
    assert any(g.startswith("operation_") for g in snap.values["gaps"])


async def test_a_summed_question_adds_the_sum_when_the_words_have_none() -> None:
    ranker = _ranker("sum")
    snap = await _ask(ranker, "Что в итоге набегает по Маржа по сегменту B за 2022 и 2023")
    assert "225" in snap.values["draft"]


async def test_the_router_off_never_asks_the_model_about_the_operation() -> None:
    ranker = FakeRanker().push("values", VALUES)
    snap = await _ask(
        ranker, "Сколько мы прибавили по Маржа по сегменту B с 2022 по 2023", router=False
    )
    assert _operation_calls(ranker) == []
    assert not any(s.get("operation") for s in snap.values["steps"])


async def test_the_router_off_keeps_the_words() -> None:
    ranker = FakeRanker().push("values", VALUES)
    snap = await _ask(
        ranker, "На сколько выросла Маржа по сегменту B с 2022 по 2023", router=False
    )
    assert "+25.00" in snap.values["draft"]
    assert _operation_calls(ranker) == []


# --- строгая подделка: вопрос уходит в том же запросе ---


async def test_the_operation_question_goes_in_the_same_post_as_kind_and_then() -> None:
    ranker = _ranker("none")
    await _ask(ranker, "Покажи Маржа по сегменту B за 2022 и 2023")
    calls = _operation_calls(ranker)
    assert len(calls) == 1
    assert set(calls[0]["questions"]) == {"kind", "then", "operation"}
    assert set(calls[0]["questions"]["operation"]) == set(OPERATION_CRITERIA)


async def test_the_fake_catches_an_answer_nobody_asked_for() -> None:
    ranker = FakeRanker().push_answers(
        {"kind": ("row", {"row": 0.9}), "operation": ("none", {"none": 0.9})}
    )
    with pytest.raises(AssertionError):
        await ranker.choose_many("s", {"kind": ("q", {"row": "r", "other": "o"})})


async def test_the_fake_defaults_a_missing_operation_answer_to_none() -> None:
    ranker = FakeRanker().push_answers(
        {"kind": ("row", {"row": 0.9}), "then": ("none", {"none": 0.9})}
    )
    got = await ranker.choose_many(
        "s",
        {
            "kind": ("q", {"row": "r"}),
            "then": ("q", {"none": "n"}),
            "operation": ("q", {"none": "n", "change": "c"}),
        },
    )
    assert got["operation"].key == "none"


def _answers(operation: dict[str, float]) -> dict[str, Choice]:
    return {
        "kind": Choice("row", {"row": 0.9, "other": 0.1}),
        "then": Choice("none", {"none": 0.9, "metric": 0.1}),
        "operation": Choice(max(operation, key=lambda k: operation[k]), operation),
    }


def test_build_route_reads_the_operation_by_the_margin() -> None:
    margins = MARGINS
    taken = build_route(_answers({"change": 0.9, "none": 0.1}), {}, margins)
    assert taken.operation == "change" and taken.operation_act == "take"
    plain = build_route(_answers({"none": 0.9, "change": 0.1}), {}, margins)
    assert plain.operation == "none" and plain.operation_act == "take"
    unsure = build_route(_answers({"change": 0.4, "share": 0.35, "none": 0.25}), {}, margins)
    assert unsure.operation == "none" and unsure.operation_act == "menu"


def test_build_route_without_an_operation_answer_says_none() -> None:
    answers = _answers({"none": 0.9})
    del answers["operation"]
    route = build_route(answers, {}, MARGINS)
    assert route.operation == "none" and route.operation_act == "absent"


def test_the_path_menu_keeps_the_operation() -> None:
    assert path_menu_ask(["row", "metric"], operation="change")["operation"] == "change"
    assert "operation" not in path_menu_ask(["row", "metric"])
    assert "operation" not in path_menu_ask(["row", "metric"], operation="none")


async def test_the_operation_survives_the_path_menu() -> None:
    from tests.test_router import _reply

    unsure = {"row": 0.45, "metric": 0.40, "other": 0.05}
    ranker = _ranker("change", kind_probabilities=unsure)
    graph = _graph(ranker, parser=_parser())
    from tests.test_router import _ask as ask

    paused = await ask(graph, "Сколько мы прибавили по Маржа по сегменту B с 2022 по 2023")
    assert paused.values["ask"]["operation"] == "change"
    row_option = next(o for o in paused.values["ask"]["options"] if o["kind"] == "row")
    done = await _reply(graph, str(row_option["n"]))
    assert "+25.00" in done.values["draft"]
    assert catalog_row and observation and ScriptedModel  # импорты для общих хелперов


@pytest.mark.parametrize(
    ("label", "model"), [("Доля", "share"), ("Сумма", "sum"), ("Изменение", "change")]
)
async def test_the_model_operation_never_enters_the_question_text(label: str, model: str) -> None:
    """Строка с подписью-оператором не попадает в ответ, а CLM видит исходный текст вопроса."""
    parser = _book(
        [_row("m", "Маржа по сегменту B"), _row("x", label)],
        {
            "m": _obs("m", [("2022", "100"), ("2023", "125")]),
            "x": _obs("x", [("2022", "7"), ("2023", "9")]),
        },
    )
    question = "Сколько мы прибавили по Маржа по сегменту B с 2022 по 2023"
    ranker = _ranker(model)
    from tests.test_router import _ask as ask

    snap = await ask(_graph(ranker, parser=parser), question)
    assert label not in snap.values["draft"]
    reading = [c for c in ranker.calls if "values" in c.get("criteria", {})]
    assert reading and all(c["state"] == question for c in reading)


def _two_period_dscr() -> dict[str, Any]:
    from tests.test_router import _analysis

    base = _analysis("dscr", 1.88, ("Outputs!U14", "Outputs!U22"), ("120.5", "64"))
    earlier = _analysis("dscr", 1.0, ("Outputs!T14", "Outputs!T22"), ("64", "64"))
    ratio = dict(earlier["result_data"]["ratios"][0], period_id="2015")
    base["result_data"]["ratios"].insert(0, ratio)
    for item in earlier["citations"]:
        item["period_id"] = "2015"
    base["citations"] = [*earlier["citations"], *base["citations"]]
    return base


async def test_the_operation_survives_a_service_question_pause(caplog) -> None:
    """Роутер дал change_percent, пауза сервиса анализа, ответ человека, операция выполнена."""
    from tests.test_router import _concept_question, _fas, _missing
    from tests.test_router import _reply as reply

    caplog.set_level(logging.INFO, logger=ROUTER_LOG)
    fas = _fas()
    fas.analyses["dscr"] = _missing("dscr")
    fas.question_list = [_concept_question("dscr")]
    fas.after_decision["dscr"] = _two_period_dscr()
    ranker = (
        FakeRanker()
        .push("books", BOOKS)
        .push_route("metric", metric="dscr", operation="change_percent")
    )
    graph = _graph(ranker, fas=fas)
    from tests.test_router import _ask as ask

    paused = await ask(graph, "Во сколько мы поднялись по DSCR с 2015 по 2016?")
    assert paused.next == ("ask_user",)
    assert paused.values["route"] == {"operation": "change_percent"}
    done = await reply(graph, "1")
    assert any(s.get("operation") for s in done.values["steps"])
    assert "+88.00%" in done.values["draft"]


async def test_a_several_part_question_ignores_the_single_model_operation(caplog) -> None:
    from tests.test_router import _ask as ask
    from tests.test_router import _both, _fas

    caplog.set_level(logging.INFO, logger=ROUTER_LOG)
    ranker = FakeRanker().push("books", BOOKS)
    ranker.push_route(
        "metric", then="metric", metric="dscr", operation="change_percent"
    )
    snap = await ask(_graph(ranker, fas=_fas()), "Какие DSCR и ICR за 2016?")
    assert not any(s.get("operation") for s in snap.values["steps"])
    assert any(
        line.startswith("router operation scope=multi_part ignored") for line in _lines(caplog)
    )
    assert _both
