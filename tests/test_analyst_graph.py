"""Узел ``analyst``: что ему отдаёт старый путь и что остаётся после него."""

from __future__ import annotations

import asyncio
import logging
import re
import time
from typing import Any

import pytest
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from finance_context_agent import graph as graph_module
from finance_context_agent.analyst.reply import ModelUnavailable, Reply
from finance_context_agent.clients.registry import MemoryBookRegistry, owner_key
from finance_context_agent.graph import build_graph
from finance_context_agent.pending_op import make_op
from finance_context_agent.scope import SCOPE_REPLY
from finance_context_agent.settings import Settings
from finance_context_agent.turn import new_turn_input, run_config
from tests import test_part_books as part_books
from tests.fakes import FakeParser, FakeRanker, ScriptedModel, catalog_row, observation, page
from tests.test_choice_menu import LABEL, _yearly_book
from tests.test_compare_books import ASK, HEADER, A, _fas, _graph, _kind_compare
from tests.test_metric_row import _ranker as _part_ranker
from tests.test_metric_turn import QUESTION, _analysis, _ratio
from tests.test_metric_turn import _fas as metric_fas
from tests.test_metric_turn import _ranker as metric_ranker
from tests.test_router import _UNSURE, _ranker, _traffic_parser

JOB = "job-1"
# Без CLM такой вопрос старый путь отдаёт циклу модели, а не поиску строки.
LLM = "Какие документы есть про долг?"


def reply(text: str = "Вывод аналитика.", **extra: Any) -> Reply:
    fields: dict[str, Any] = {
        "text": text,
        "citations": ({"row_key": "row-dscr", "period_id": "2030", "cell": "C10"},),
        "gaps": (),
        "satisfactory": True,
        "steps": ({"kind": "analyst", "name": "read_rows"},),
        "memory": {"rows": [{"ref": "r1", "label": "DSCR", "sheet": "CF"}]},
    }
    return Reply(**{**fields, **extra})


class Scripted:
    """Подделка ответа: по очереди ``Reply``, ``None``, исключение или пауза в секундах."""

    def __init__(self, *script: Any) -> None:
        self.script = list(script)
        self.calls: list[dict[str, Any]] = []

    async def __call__(self, **kwargs: Any) -> Reply | None:
        self.calls.append(kwargs)
        item = self.script.pop(0)
        if isinstance(item, BaseException):
            raise item
        if isinstance(item, float):
            await asyncio.sleep(item)
            return reply()
        return item


def parser_with_books(*names: str) -> FakeParser:
    parser = FakeParser()
    parser.jobs = [{"job_id": JOB, "source_filename": name} for name in names]
    parser.pages[(JOB, "dscr")] = page([catalog_row("row-dscr", "DSCR")])
    parser.observations[(JOB, "row-dscr")] = [
        observation("row-dscr", "2030", "1.25", "C10", label="DSCR")
    ]
    return parser


def build(
    analyst: Scripted, *, model: ScriptedModel | None = None, parser: FakeParser | None = None,
    ranker: FakeRanker | None = None, router: bool = False,
) -> Any:
    return build_graph(
        parser or parser_with_books("model.xlsx"),
        model or ScriptedModel(),
        InMemorySaver(),
        Settings(_env_file=None, router_enabled=router),
        registry=MemoryBookRegistry({owner_key("local", "local"): [JOB]}),
        ranker=ranker,
        analyst=analyst,
    )


def metric_graph(analyst: Scripted, fas: Any) -> Any:
    return build_graph(
        FakeParser(), ScriptedModel(), InMemorySaver(), Settings(_env_file=None),
        registry=MemoryBookRegistry({owner_key("local", "local"): [JOB]}),
        ranker=metric_ranker(), fas=fas, analyst=analyst,
    )


async def ask(graph: Any, question: str, job_id: str = JOB, thread: str = "t") -> Any:
    await graph.ainvoke(new_turn_input(question, job_id), run_config(thread), durability="sync")
    return await graph.aget_state(run_config(thread))


async def answer_menu(graph: Any, text: str, thread: str = "t") -> Any:
    await graph.ainvoke(Command(resume=text), run_config(thread), durability="sync")
    return await graph.aget_state(run_config(thread))


async def test_a_ready_answer_is_replaced_and_kept_as_history() -> None:
    analyst = Scripted(reply(), reply("Второй вывод."))
    model = ScriptedModel().push_text("Черновик.").push_text("Черновик два.")
    graph = build(analyst, model=model)

    snap = await ask(graph, LLM)

    assert snap.next == ()
    assert snap.values["draft"] == "Вывод аналитика."
    assert snap.values["satisfactory"] is True
    assert snap.values["messages"] == [
        {"role": "user", "content": LLM},
        {"role": "assistant", "content": "Вывод аналитика."},
    ]
    assert snap.values["citations"][0]["cell"] == "C10"
    assert {"kind": "analyst", "name": "read_rows"} in snap.values["steps"]
    previous = analyst.calls[0]["previous"]
    assert (previous.outcome, previous.draft) == ("answer", "Черновик.")
    assert analyst.calls[0]["memory"] == {}

    await ask(graph, "А за 2031?")

    second = analyst.calls[1]
    assert second["exchanges"] == [{"user": LLM, "assistant": "Вывод аналитика."}]
    assert second["memory"]["rows"][0]["label"] == "DSCR"


async def test_memory_is_dropped_with_the_book() -> None:
    analyst = Scripted(reply(), reply(), reply())
    model = ScriptedModel().push_text("а").push_text("б").push_text("в")
    graph = build(analyst, model=model)
    await ask(graph, "какие файлы есть раз")
    await ask(graph, "какие файлы есть два", job_id="job-2")
    await ask(graph, "какие файлы есть три")
    # Вторая книга не видит память первой; третий ход на первой не начинается с памяти второй.
    assert [call["memory"] for call in analyst.calls[1:]] == [{}, {}]


@pytest.mark.parametrize("failure", [None, RuntimeError("boom"), reply("   ")])
async def test_a_failed_analyst_leaves_the_old_answer(
    failure: Any, caplog: pytest.LogCaptureFixture
) -> None:
    analyst = Scripted(failure)
    graph = build(analyst, model=ScriptedModel().push_text("Старый ответ."))
    with caplog.at_level(logging.WARNING, logger="finance_context_agent.graph"):
        snap = await ask(graph, LLM)
    assert snap.values["draft"] == "Старый ответ."
    assert snap.values["messages"][-1] == {"role": "assistant", "content": "Старый ответ."}
    assert "analyst node outcome=fallback previous=answer" in caplog.text


@pytest.mark.parametrize("answered", [True, False])
async def test_the_old_tool_loop_goes_to_the_analyst_once(answered: bool) -> None:
    analyst = Scripted(reply() if answered else None)
    model = ScriptedModel().push_tools(
        [{"name": "find_rows", "arguments": {"query": "DSCR"}}]
    ).push_text("Старый ответ.")
    snap = await ask(build(analyst, model=model), LLM)
    assert len(analyst.calls) == 1
    assert analyst.calls[0]["previous"].outcome == "loop"
    assert snap.values["pending_tools"] == []
    assert snap.values["turn_messages"] == []
    if answered:
        assert snap.values["draft"] == "Вывод аналитика."
        assert len(model.queue) == 1
    else:
        assert snap.values["draft"] == "Старый ответ."
        assert model.queue == []


async def test_a_listing_of_books_is_not_rewritten() -> None:
    analyst = Scripted()
    model = ScriptedModel().push_tools([{"name": "list_books", "arguments": {}}])
    model.push_text("Книги: model.xlsx.")
    await ask(build(analyst, model=model), LLM)
    assert analyst.calls == []


async def test_without_a_book_the_analyst_is_not_called() -> None:
    analyst = Scripted()
    model = ScriptedModel().push_text("Чем помочь?")
    await build(analyst, model=model, parser=FakeParser()).ainvoke(
        new_turn_input(LLM), run_config("t"), durability="sync"
    )
    assert analyst.calls == []


async def test_a_path_menu_goes_to_the_analyst_without_a_trace() -> None:
    analyst = Scripted(reply())
    graph = build(
        analyst, parser=_traffic_parser(),
        ranker=_ranker("metric", kind_probabilities=_UNSURE), router=True,
    )
    snap = await ask(graph, "Traffic Evolution?")
    assert snap.next == ()
    assert snap.values["draft"] == "Вывод аналитика."
    assert (snap.values["ask"], snap.values["user_question"]) == ({}, "")
    assert snap.values["asked_questions"] == []
    previous = analyst.calls[0]["previous"]
    assert previous.outcome == "menu"
    assert previous.options == ("значение показателя", "значение строки")


async def test_the_reply_to_a_shown_menu_goes_to_the_analyst_with_the_question() -> None:
    analyst = Scripted(None, reply())
    graph = build(
        analyst, parser=_traffic_parser(),
        ranker=_ranker("metric", kind_probabilities=_UNSURE), router=True,
    )
    snap = await ask(graph, "Покажи Traffic Evolution")
    assert snap.next == ("ask_user",)
    assert len(analyst.calls) == 1

    snap = await answer_menu(graph, "2")

    assert len(analyst.calls) == 2
    assert analyst.calls[1]["question"] == "Покажи Traffic Evolution"
    assert snap.values["draft"] == "Вывод аналитика."


async def test_a_declined_menu_is_left_to_the_old_path() -> None:
    analyst = Scripted(None)
    graph = build(
        analyst, parser=_traffic_parser(),
        ranker=_ranker("metric", kind_probabilities=_UNSURE), router=True,
    )
    await ask(graph, "Покажи Traffic Evolution")
    snap = await answer_menu(graph, "0")
    assert len(analyst.calls) == 1
    assert "declined:route_pick" in snap.values["gaps"]


def test_every_menu_kind_is_either_human_or_analyst() -> None:
    assert not graph_module.HUMAN_ASKS & graph_module.ANALYST_ASKS
    assert "choice:book" in graph_module.HUMAN_ASKS
    assert {"pending_cancel", "concept_pick"} <= graph_module.HUMAN_ASKS


@pytest.mark.parametrize("answered", [True, False])
async def test_a_slow_old_path_is_cancelled(
    answered: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    class Slow(ScriptedModel):
        async def complete(self, **kwargs: Any) -> Any:
            await asyncio.sleep(30)

    monkeypatch.setattr(graph_module, "OLD_PATH_SECONDS", 0.05)
    analyst = Scripted(reply() if answered else None)
    snap = await ask(build(analyst, model=Slow()), LLM)
    previous = analyst.calls[0]["previous"]
    assert (previous.outcome, previous.draft) == ("timeout", "")
    assert [m["role"] for m in snap.values["messages"]] == ["user", "assistant"]
    if answered:
        assert snap.values["draft"] == "Вывод аналитика."
        assert snap.values["gaps"] == []
    else:
        assert snap.values["draft"].startswith("Не успел")
        assert "timeout:old_path" in snap.values["gaps"]
        assert snap.values["satisfactory"] is False


async def test_the_analyst_is_stopped_at_the_turn_deadline(
    caplog: pytest.LogCaptureFixture,
) -> None:
    from finance_context_agent.turn import TURN_DEADLINE

    analyst = Scripted(30.0)
    graph = build(analyst, model=ScriptedModel().push_text("Старый ответ."))
    token = TURN_DEADLINE.set(asyncio.get_running_loop().time() + 0.2)
    try:
        with caplog.at_level(logging.WARNING, logger="finance_context_agent.graph"):
            snap = await ask(graph, LLM)
    finally:
        TURN_DEADLINE.reset(token)
    assert snap.values["draft"] == "Старый ответ."
    assert "reason=deadline" in caplog.text


async def test_cancelling_the_turn_cancels_the_analyst() -> None:
    analyst = Scripted(30.0)
    graph = build(analyst, model=ScriptedModel().push_text("Старый ответ."))
    task = asyncio.create_task(ask(graph, LLM))
    while not analyst.calls:
        await asyncio.sleep(0.01)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task


async def test_a_finished_operation_note_survives_the_analyst() -> None:
    op = {"kind": "analysis", "job_id": JOB, "op_id": "o", "started_at": 0}
    analyst = Scripted(reply())
    graph = build(analyst, model=ScriptedModel().push_text("Черновик."))
    await graph.ainvoke(
        {**new_turn_input(LLM, JOB), "pending_op": op, "pending_view": {"status": "failed"}},
        run_config("t"), durability="sync",
    )
    snap = await graph.aget_state(run_config("t"))
    assert snap.values["draft"] == "Вывод аналитика.\n\nРасчёт не удался."


async def test_a_running_operation_note_is_not_glued_to_another_answer() -> None:
    analyst = Scripted(reply())
    graph = build(analyst, model=ScriptedModel().push_text("Черновик."))
    op = {"kind": "analysis", "job_id": JOB, "op_id": "o", "started_at": 0}
    await graph.ainvoke(
        {**new_turn_input(LLM, JOB), "pending_op": op,
         "pending_view": {"status": "running"}},
        run_config("t"), durability="sync",
    )
    snap = await graph.aget_state(run_config("t"))
    assert snap.values["draft"] == "Вывод аналитика."
    assert snap.values["pending_op"] == op


def analyst_steps(snap: Any) -> list[dict[str, Any]]:
    """Шаги инструментов старого пути в ответе."""
    return [s for s in snap.values["steps"] if s.get("kind") == "tool"]


# --- Открытие книги - не «вопрос про список книг» ------------------------------------------


async def test_a_book_opened_by_name_with_a_question_reaches_the_analyst() -> None:
    analyst = Scripted(reply())
    model = ScriptedModel().push_text("Такой строки нет.")
    snap = await ask(build(analyst, model=model), "Покажи выручку из model.xlsx", job_id="")
    assert snap.values["job_id"] == JOB
    assert [s.get("name") for s in analyst_steps(snap)] == ["open_book"]
    assert len(analyst.calls) == 1
    assert snap.values["draft"] == "Вывод аналитика."


async def test_a_book_picked_in_the_menu_then_refused_reaches_the_analyst() -> None:
    analyst = Scripted(reply())
    parser = parser_with_books("model.xlsx")
    parser.jobs.append({"job_id": "job-2", "source_filename": "other.xlsx"})
    graph = build_graph(
        parser, ScriptedModel().push_text("Такой строки нет."), InMemorySaver(),
        Settings(_env_file=None),
        registry=MemoryBookRegistry({owner_key("local", "local"): [JOB, "job-2"]}),
        analyst=analyst,
    )
    snap = await ask(graph, "Покажи выручку", job_id="")
    assert snap.next == ("ask_user",)
    assert analyst.calls == []
    snap = await answer_menu(graph, "1")
    assert analyst.calls[0]["question"] == "Покажи выручку"
    assert snap.values["draft"] == "Вывод аналитика."


async def test_a_book_opened_by_the_old_loop_still_reaches_the_analyst() -> None:
    analyst = Scripted(reply())
    model = ScriptedModel().push_tools(
        [{"name": "open_book", "arguments": {"filename": "model.xlsx"}}]
    ).push_tools([{"name": "find_rows", "arguments": {"query": "DSCR"}}])
    snap = await ask(build(analyst, model=model), LLM)
    assert analyst.calls[0]["previous"].outcome == "loop"
    assert snap.values["draft"] == "Вывод аналитика."


async def test_just_opening_a_book_stays_on_the_old_path() -> None:
    analyst = Scripted()
    ranker = FakeRanker().push_answers({"book_open": ("open", {"open": 0.99, "data": 0.01})})
    snap = await ask(build(analyst, ranker=ranker), "Открой model.xlsx", job_id="")
    assert analyst.calls == []
    assert snap.values["draft"].startswith("Открыта книга")


# --- «Вне темы» при открытой книге ---------------------------------------------------------


@pytest.mark.parametrize("answered", [True, False])
async def test_outside_with_a_book_goes_to_the_analyst(answered: bool) -> None:
    analyst = Scripted(reply() if answered else None)
    ranker = FakeRanker().push("other", {"other": 0.95, "books": 0.01})
    graph = build(analyst, parser=FakeParser(), ranker=ranker)
    await graph.aupdate_state(
        run_config("t"),
        {"prior_context": {"confirmed": {"job_id": JOB, "question": "раз"}}},
        as_node="check",
    )
    snap = await ask(graph, "Сделай общий вывод")
    previous = analyst.calls[0]["previous"]
    assert (previous.outcome, previous.draft) == ("outside", SCOPE_REPLY)
    if answered:
        assert snap.values["draft"] == "Вывод аналитика."
        assert snap.values["prior_context"], "контекст диалога не сброшен"
    else:
        assert snap.values["draft"] == SCOPE_REPLY
        assert snap.values["prior_context"] == {}


# --- Две книги: прежняя дорога -------------------------------------------------------------


async def compare_books(analyst: Scripted, question: str, fas: Any, **kwargs: Any) -> Any:
    graph = _graph(_kind_compare(), fas, analyst=analyst, **kwargs)
    turn = {**new_turn_input(question, A), "book_name": "base.xlsx"}
    await graph.ainvoke(turn, run_config("t"), durability="sync")
    return graph, await graph.aget_state(run_config("t"))


async def test_a_comparison_of_two_books_stays_on_the_old_path(
    caplog: pytest.LogCaptureFixture,
) -> None:
    analyst = Scripted()
    with caplog.at_level(logging.INFO, logger="finance_context_agent.graph"):
        _graph_, snap = await compare_books(analyst, ASK, _fas())
    assert analyst.calls == []
    assert HEADER in snap.values["draft"]
    assert "reason=two_books" in caplog.text


async def test_a_slow_comparison_of_two_books_is_not_cut_by_the_old_path_limit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Вторую книгу аналитик не читает: отменённое сравнение некому подхватить."""
    fas = _fas()
    find = graph_module.find_own_book

    async def slow(*args: Any, **kwargs: Any) -> Any:
        await asyncio.sleep(0.6)
        return await find(*args, **kwargs)

    monkeypatch.setattr(graph_module, "find_own_book", slow)
    monkeypatch.setattr(graph_module, "OLD_PATH_SECONDS", 0.5)
    analyst = Scripted()
    _graph_, snap = await compare_books(analyst, ASK, fas)
    assert analyst.calls == []
    assert HEADER in snap.values["draft"]


async def test_a_second_book_that_is_not_found_stays_on_the_old_path() -> None:
    analyst = Scripted()
    _graph_, snap = await compare_books(analyst, "Сравни DSCR с nope.xlsx", _fas())
    assert analyst.calls == []
    assert "nope.xlsx" in snap.values["draft"]


async def test_the_next_question_about_one_book_goes_to_the_analyst_again() -> None:
    analyst = Scripted(reply())
    graph, _snap = await compare_books(analyst, ASK, _fas())
    assert analyst.calls == []
    turn = new_turn_input("Какие документы есть про долг?", A)
    await graph.ainvoke(turn, run_config("t"), durability="sync")
    assert len(analyst.calls) == 1


@pytest.mark.parametrize("question", [
    "DSCR и ICR по Solar за 2030",
    "DSCR по Missing.xlsx и ICR по Halyard за 2030",
])
async def test_a_part_from_another_book_stays_on_the_old_path(question: str) -> None:
    analyst = Scripted()
    graph = part_books._graph(
        _part_ranker("dscr", ["icr"]), part_books._books_fas(), analyst=analyst
    )
    await part_books._ask(graph, question)
    assert analyst.calls == []


@pytest.mark.parametrize("first", ["find_rows", "list_sheets"])
async def test_a_batch_that_reads_one_book_and_opens_another_stays_on_the_old_path(
    first: str,
) -> None:
    analyst = Scripted()
    parser = parser_with_books("model.xlsx")
    parser.jobs.append({"job_id": "job-2", "source_filename": "other.xlsx"})
    model = ScriptedModel().push_tools([
        {"name": first, "arguments": {"query": "DSCR"}},
        {"name": "open_book", "arguments": {"filename": "other.xlsx"}},
    ]).push_text("Сравнил.")
    graph = build_graph(
        parser, model, InMemorySaver(), Settings(_env_file=None),
        registry=MemoryBookRegistry({owner_key("local", "local"): [JOB, "job-2"]}),
        analyst=analyst,
    )
    snap = await ask(graph, LLM)
    assert snap.values["job_id"] == "job-2"
    assert analyst.calls == []


@pytest.mark.parametrize(
    ("result", "shown"), [(None, True), (ModelUnavailable("llm_denied"), False)]
)
async def test_another_operation_status_under_an_old_answer(result, shown) -> None:
    # Старый ответ остался без аналитика - строка на месте; под строкой о сбое она лишняя.
    graph = build(Scripted(result), model=ScriptedModel().push_text("Старый ответ."))
    op = {"kind": "analysis", "job_id": JOB, "op_id": "o", "started_at": 0}
    await graph.ainvoke(
        {**new_turn_input(LLM, JOB), "pending_op": op, "pending_view": {"status": "running"}},
        run_config("t"), durability="sync",
    )
    snap = await graph.aget_state(run_config("t"))
    assert ("ещё считаю" in snap.values["draft"]) is shown and snap.values["pending_op"] == op
    assert snap.values["messages"][-1]["content"] == snap.values["draft"]


async def test_another_operation_status_is_not_said_to_an_off_topic_question() -> None:
    ranker = FakeRanker().push("other", {"other": 0.95, "books": 0.01})
    graph = build(Scripted(None), parser=FakeParser(), ranker=ranker)
    await graph.aupdate_state(
        run_config("t"),
        {"prior_context": {"confirmed": {"job_id": JOB, "question": "раз"}}},
        as_node="check",
    )
    op = {"kind": "analysis", "job_id": JOB, "op_id": "o", "started_at": 0}
    await graph.ainvoke(
        {**new_turn_input("привет", JOB), "pending_op": op, "pending_view": {"status": "running"}},
        run_config("t"), durability="sync",
    )
    snap = await graph.aget_state(run_config("t"))
    assert SCOPE_REPLY in snap.values["draft"] and "ещё считаю" not in snap.values["draft"]


async def _after_an_unfinished_calculation(question: str, scope: str) -> tuple[Any, Any]:
    """Ход 1 через настоящий граф оставляет расчёт незаконченным, ход 2 - ``question``."""
    fas = metric_fas(_analysis([_ratio("2015", 1.5)]))
    fas.hold_op = True
    parser = FakeParser()
    parser.jobs = [{"job_id": JOB, "source_filename": "model.xlsx"},
                   {"job_id": "job-2", "source_filename": "plan.xlsx"}]  # fmt: skip
    ranker = metric_ranker()
    graph = build_graph(
        parser, ScriptedModel(), InMemorySaver(), Settings(_env_file=None),
        registry=MemoryBookRegistry({owner_key("local", "local"): [JOB, "job-2"]}),
        ranker=ranker, fas=fas, analyst=Scripted(reply(), None, None),
    )
    first = await ask(graph, QUESTION)
    assert first.values["pending_op"]["op_id"] == "op-1"
    if scope == "open":  # голое имя книги открывает гейт книги без запроса к CLM
        return await ask(graph, question), fas
    ranker.push(scope, {scope: 0.95, "books": 0.01})
    return await ask(graph, question), fas


@pytest.mark.parametrize(
    ("question", "scope", "kind"),
    [("привет", "social", "social"), ("спасибо", "social", "social"),
     ("какая погода в Москве?", "other", "outside"),
     ("plan.xlsx", "open", "book_opened")],
)  # fmt: skip
async def test_a_service_reply_does_not_carry_the_calculation_status(
    question, scope, kind, caplog
) -> None:
    caplog.set_level(logging.INFO)
    snap, _ = await _after_an_unfinished_calculation(question, scope)
    said = snap.values["draft"]
    assert "ещё считаю" not in said and "ещё считаю" not in str(snap.values.get("unmet_note"))
    assert snap.values["messages"][-1]["content"] == said
    assert snap.values["pending_op"]["op_id"] == "op-1"
    assert f"pending note skipped reason={kind}" in caplog.text


async def test_a_finished_operation_is_said_even_under_a_greeting() -> None:
    fas = metric_fas(_analysis([_ratio("2015", 1.5)]))
    fas.hold_op = True
    ranker = metric_ranker()
    graph = build_graph(
        FakeParser(), ScriptedModel(), InMemorySaver(), Settings(_env_file=None),
        registry=MemoryBookRegistry({owner_key("local", "local"): [JOB]}),
        ranker=ranker, fas=fas, analyst=Scripted(reply()),
    )
    await ask(graph, QUESTION)
    fas.op_status = "failed"
    ranker.push("social", {"social": 0.95, "books": 0.01})
    snap = await ask(graph, "привет")
    assert snap.values["draft"].startswith("Здравствуйте")
    assert not snap.values.get("pending_op")
    assert "не удал" in snap.values["draft"].split("\n\n", 1)[1].lower()


@pytest.mark.parametrize(
    ("question", "said"),
    [("ну что там, посчитал?", "ещё считаю"), ("отмени расчёт", "pending_cancel")],
)
async def test_a_question_about_the_calculation_keeps_its_line(question, said) -> None:
    fas = metric_fas(_analysis([_ratio("2015", 1.5)]))
    fas.hold_op = True
    ranker = FakeRanker().push("books", {"books": 0.95, "other": 0.01}).push_route(
        "pending", kind_probabilities={"pending": 0.9, "other": 0.05, "metric": 0.05},
        metric="dscr", loop=False,
    )  # fmt: skip
    graph = build_graph(
        FakeParser(), ScriptedModel(), InMemorySaver(),
        Settings(_env_file=None, router_enabled=True),
        registry=MemoryBookRegistry({owner_key("local", "local"): [JOB]}),
        ranker=ranker, fas=fas, analyst=Scripted(None),
    )
    stored = make_op(
        "analysis", job_id=JOB, op_id="op-1", started_at=time.time(), for_question=QUESTION
    )
    await graph.aupdate_state(
        run_config("t"), {"pending_op": stored, "job_id": JOB, "book_name": "book"},
        as_node="check",
    )  # fmt: skip
    snap = await ask(graph, question)
    shown = str(snap.values.get("draft")) + str(snap.values.get("ask"))
    assert said in shown and snap.values["pending_op"]["op_id"] == "op-1"


NO_MODEL = "Модель не ответила"


async def test_silent_model_is_said_out_loud_over_the_old_answer() -> None:
    analyst = Scripted(ModelUnavailable("llm_unavailable"))
    graph = build(analyst, model=ScriptedModel().push_text("Старый ответ."))

    snap = await ask(graph, LLM)

    # Строка о сбое первой: таблица или обрывок без неё выглядит как ответ.
    assert snap.values["draft"].startswith(NO_MODEL) and "Старый ответ." in snap.values["draft"]
    assert "без разбора и проверки" in snap.values["draft"]
    assert snap.values["draft"].count(NO_MODEL) == 1
    assert snap.values["messages"][-1]["content"] == snap.values["draft"]
    assert snap.values["satisfactory"] is False
    assert "model_unavailable" in snap.values["gaps"]


async def test_a_silent_model_is_said_over_an_off_topic_refusal() -> None:
    analyst = Scripted(ModelUnavailable("llm_unavailable"))
    ranker = FakeRanker().push("other", {"other": 0.95, "books": 0.01})
    graph = build(analyst, parser=FakeParser(), ranker=ranker)
    await graph.aupdate_state(
        run_config("t"),
        {"prior_context": {"confirmed": {"job_id": JOB, "question": "раз"}}},
        as_node="check",
    )

    snap = await ask(graph, "Какая погода в Москве?")

    assert analyst.calls[0]["previous"].outcome == "outside"
    assert snap.values["draft"].startswith(NO_MODEL) and SCOPE_REPLY in snap.values["draft"]
    assert snap.values["satisfactory"] is False


# --- Выбор из меню доходит до аналитика полем -------------------------------------------------

PLACE = {"label": "DSCR", "sheet": "CF", "section": "Ковенанты"}


def _menu_samples() -> dict[str, tuple[dict[str, Any], int, dict[str, Any]]]:
    """На каждый вид меню - само меню, выбранный пункт и что должно дойти до аналитика."""
    from finance_context_agent.routing import (
        choice_ask,
        row_place_ask,
        row_verify_ask,
        why_direction_ask,
    )

    def choice(slot: str, **option: Any) -> dict[str, Any]:
        return choice_ask(slot, [option], cap=5)

    path = {"kind": "route_pick", "options": [
        {"n": 1, "kind": "row", "row": "DSCR", "label": "значение строки"}]}
    metric = {"options": [{"n": 1, "metric": "dscr_min", "label": "Минимальный DSCR"}]}
    return {
        "route_pick": (path, 0, {"row": "DSCR", "label": "значение строки"}),
        "why_direction": (why_direction_ask("k|1", "DSCR"), 1, {"row_keys": ["k|1"]}),
        "row_verify": (row_verify_ask("DSCR"), 0, {"row": "DSCR"}),
        "row_place": (
            row_place_ask("DSCR", [("CF", "Ковенанты")], cap=5), 0,
            {"row": "DSCR", "sheet": "CF", "section": "Ковенанты"},
        ),
        "metric_pick": ({"kind": "metric_pick", **metric}, 0, {"metric": "dscr_min"}),
        "metric_confirm": ({"kind": "metric_confirm", **metric}, 0, {"metric": "dscr_min"}),
        "choice:influence_row": (
            choice("influence_row", value="CF|7|a", label="лист CF", place=PLACE), 0,
            {"row": "DSCR", "sheet": "CF", "section": "Ковенанты", "row_keys": ["CF|7|a"]},
        ),
        "choice:row_aspect": (
            choice("row_aspect", value="range_max", label="наибольшее значение"), 0,
            {"label": "наибольшее значение"},
        ),
        "choice:phrase_role": (
            choice("phrase_role", value="label", label="лейбл Tax"), 0, {"label": "лейбл Tax"},
        ),
        "choice:reconcile": (
            choice("reconcile", value="balance\nCF|1|a\nCF|2|a", label="Активы", note="лист CF"),
            0, {"row_keys": ["CF|1|a", "CF|2|a"]},
        ),
        "choice:coefficient_family": (
            choice("coefficient_family", value="DSCR", label="DSCR"), 0, {"label": "DSCR"},
        ),
        "choice:coefficient_variant": (
            choice("coefficient_variant", value="CF|7|a", label="банк | DSCR | CF",
                   name="DSCR", place=PLACE), 0,
            {"row": "DSCR", "sheet": "CF", "row_keys": ["CF|7|a"]},
        ),
    }


def test_every_analyst_menu_kind_has_a_choice_sample() -> None:
    assert set(_menu_samples()) == set(graph_module.ANALYST_ASKS)


@pytest.mark.parametrize("kind", sorted(graph_module.ANALYST_ASKS))
def test_the_chosen_option_becomes_fields(kind: str) -> None:
    ask, at, expected = _menu_samples()[kind]
    entry = graph_module.chosen_entry(ask, ask["options"][at], JOB)
    assert entry["kind"] == kind and entry["job_id"] == JOB and entry["label"]
    assert {k: entry.get(k) for k in expected} == expected


def test_a_declined_row_is_not_a_choice() -> None:
    from finance_context_agent.routing import row_verify_ask

    ask = row_verify_ask("DSCR")
    assert graph_module.chosen_entry(ask, ask["options"][1], JOB) is None


def _places_graph(analyst: Scripted) -> Any:
    model = ScriptedModel()
    for _ in range(4):
        model.push_text("Ответ модели.")
    return build(analyst, parser=_yearly_book(), ranker=FakeRanker(), model=model)


async def test_the_number_picked_in_a_menu_reaches_the_analyst_as_fields() -> None:
    analyst = Scripted(None, reply())
    graph = _places_graph(analyst)
    question = f"На что влияет {LABEL}?"
    snap = await ask(graph, question)
    assert snap.next == ("ask_user",)

    await answer_menu(graph, "2")

    call = analyst.calls[1]
    assert call["question"] == question
    (chosen,) = call["previous"].chosen
    assert chosen["kind"] == "choice:influence_row"
    assert chosen["row"] == LABEL and chosen["sheet"] and chosen["row_keys"]


@pytest.mark.parametrize("text", ["2019", "порог 2", "7", "а что с выручкой?"])
async def test_a_reply_that_is_not_an_option_is_not_a_choice(text: str) -> None:
    analyst = Scripted(None, reply(), reply(), reply())
    graph = _places_graph(analyst)
    await ask(graph, f"На что влияет {LABEL}?")
    await answer_menu(graph, text)
    assert all(call["previous"].chosen == () for call in analyst.calls[1:])


async def test_a_number_without_a_menu_and_the_next_question_carry_no_choice() -> None:
    analyst = Scripted(None, reply(), reply(), reply())
    graph = _places_graph(analyst)
    await ask(graph, f"На что влияет {LABEL}?")
    await answer_menu(graph, "2")
    await ask(graph, "а почему?")
    await ask(graph, "2")
    assert [bool(call["previous"].chosen) for call in analyst.calls] == [False, True, False, False]


async def test_both_menus_of_one_question_reach_the_analyst() -> None:
    from tests.test_bound_row_commands_api import _AspectRanker

    ranker = _AspectRanker("operation_unresolved").push("books", {"books": 0.97, "other": 0.01})
    analyst = Scripted(None, None, reply())
    graph = build(analyst, parser=_yearly_book(), ranker=ranker)
    snap = await ask(graph, f"Что интересного с {LABEL} с 2022 по 2024?")
    while snap.next == ("ask_user",):
        lines = [x for x in snap.values["user_question"].splitlines() if x[:1].isdigit()]
        number = next((x.split(".")[0] for x in lines if "Memo" in x), "1")
        snap = await answer_menu(graph, number)
    kinds = sorted(item["kind"] for item in analyst.calls[-1]["previous"].chosen)
    assert kinds == ["choice:row_aspect", "row_place"]


async def test_a_choice_made_in_another_book_is_not_carried(caplog) -> None:
    entry = {"kind": "row_place", "label": "лист CF", "row": "DSCR", "job_id": "job-other"}
    with caplog.at_level(logging.INFO):
        kept = graph_module._of_this_book([entry], JOB)
    assert kept == () and "analyst choice dropped reason=other_book" in caplog.text
    assert graph_module._of_this_book([{**entry, "job_id": JOB}], JOB)[0]["row"] == "DSCR"


# --- срок старого пути не теряет запись в сервис анализа ---------------------------------------

WRITES = ("ratios", "submit_decisions", "cancel_operation", "review_expired_decision")


@pytest.mark.parametrize(("method", "kept"), [*((name, True) for name in WRITES),
                                              ("get_analysis", False)])  # fmt: skip
async def test_a_write_to_the_analysis_service_lifts_the_old_path_limit(
    method: str, kept: bool, caplog: pytest.LogCaptureFixture
) -> None:
    class Slow:
        def __getattr__(self, name: str) -> Any:
            async def call(*args: Any) -> str:
                await asyncio.sleep(0.1)
                return "done"

            return call

    fas = graph_module._KeptFas(Slow())
    done = None
    with caplog.at_level(logging.INFO, logger="finance_context_agent.graph"):
        try:
            async with asyncio.timeout(0.02) as cap:
                held = graph_module._OLD_CAP.set(cap)
                try:
                    done = await getattr(fas, method)()
                finally:
                    graph_module._OLD_CAP.reset(held)
        except TimeoutError:
            pass
    assert (done == "done") is kept
    assert ("old path limit lifted reason=fas_write" in caplog.text) is kept


async def test_a_slow_calculation_is_not_cancelled_by_the_old_path_limit(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    fas = metric_fas(_analysis([_ratio("2015", 1.88)]))
    start = fas.ratios

    async def slow(*args: Any, **kwargs: Any) -> Any:
        await asyncio.sleep(0.6)
        return await start(*args, **kwargs)

    fas.ratios = slow
    monkeypatch.setattr(graph_module, "OLD_PATH_SECONDS", 0.3)
    analyst = Scripted(None)
    with caplog.at_level(logging.INFO, logger="finance_context_agent.graph"):
        snap = await ask(metric_graph(analyst, fas), QUESTION)
    assert "outcome=old_cancelled" not in caplog.text
    assert len(fas.ratio_calls) == 1 and "1.88" in snap.values["draft"]


async def test_a_pending_calculation_survives_the_answer_of_the_analyst(
    caplog: pytest.LogCaptureFixture,
) -> None:
    fas = metric_fas(_analysis([_ratio("2015", 1.5)]))
    fas.hold_op = True
    graph = metric_graph(Scripted(reply(), reply()), fas)
    with caplog.at_level(logging.INFO, logger="finance_context_agent.graph"):
        snap = await ask(graph, QUESTION)
    assert snap.values["draft"] == "Вывод аналитика."
    assert snap.values["pending_op"]["op_id"] == "op-1"
    assert "analyst pending_op kept shown=false" in caplog.text
    snap = await ask(graph, QUESTION)
    assert snap.values["pending_op"]["op_id"] == "op-1" and len(fas.ratio_calls) == 1
    assert fas.operation_gets


async def test_a_failed_analyst_is_logged_with_the_place_and_without_the_text(
    caplog: pytest.LogCaptureFixture,
) -> None:
    analyst = Scripted(ValueError("секрет из книги"))
    graph = build(analyst, model=ScriptedModel().push_text("Старый ответ."))
    with caplog.at_level(logging.WARNING, logger="finance_context_agent.graph"):
        await ask(graph, LLM)
    line = re.search(r"reason=ValueError at=(\w+):(\d+)", caplog.text)
    assert line and line[1] == "__call__" and int(line[2]) > 0
    assert "секрет" not in caplog.text


@pytest.mark.parametrize(
    ("reason", "said"),
    [("llm_unavailable", "вопрос не разобран"), ("llm_denied", "обратитесь к администратору")],
)
async def test_a_dead_model_is_said_instead_of_the_old_menu(reason: str, said: str) -> None:
    analyst = Scripted(ModelUnavailable(reason))
    graph = build(
        analyst, parser=_traffic_parser(),
        ranker=_ranker("metric", kind_probabilities=_UNSURE), router=True,
    )

    snap = await ask(graph, "Traffic Evolution?")

    assert snap.next == () and snap.values["ask"] == {}
    assert said in snap.values["draft"] and "Вы про" not in snap.values["draft"]
    assert snap.values["messages"][-1]["content"] == snap.values["draft"]
    assert snap.values["satisfactory"] is False and "model_unavailable" in snap.values["gaps"]


async def test_a_refused_model_keeps_a_ready_old_answer_and_says_so() -> None:
    analyst = Scripted(ModelUnavailable("llm_denied"))
    graph = build(analyst, model=ScriptedModel().push_text("Старый ответ."))

    snap = await ask(graph, LLM)

    assert snap.values["draft"].startswith("Модель недоступна")
    assert "Старый ответ." in snap.values["draft"]
    assert "обратитесь к администратору" in snap.values["draft"]
