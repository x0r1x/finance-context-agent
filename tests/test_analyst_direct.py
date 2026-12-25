"""Настройка ``ANALYST_DIRECT``: вопрос по открытой книге идёт аналитику без старых маршрутов."""

from __future__ import annotations

import asyncio
import logging
from typing import Any

import httpx
import pytest
from langgraph.checkpoint.memory import InMemorySaver

from finance_context_agent import graph as graph_module
from finance_context_agent.analyst.reply import ModelUnavailable
from finance_context_agent.clients.llm import ModelError
from finance_context_agent.clients.registry import MemoryBookRegistry, owner_key
from finance_context_agent.graph import build_graph
from finance_context_agent.scope import SCOPE_REPLY, SCOPE_SOCIAL_REPLY, ScopeChoice
from finance_context_agent.settings import Settings
from finance_context_agent.turn import TURN_DEADLINE, new_turn_input, run_config
from tests.fakes import FakeFas, FakeParser, FakeRanker, ScriptedModel, catalog_row
from tests.test_analyst_graph import JOB, Scripted, answer_menu, ask, parser_with_books, reply
from tests.test_metric_turn import BOOKS, QUESTION, _analysis, _book, _fas, _ratio
from tests.test_router import _UNSURE, _ranker, _traffic_parser

LOG = "finance_context_agent.graph"


def scope(*choices: dict[str, float]) -> FakeRanker:
    """Только проверка темы: вопрос роутера метрик подделке не задан."""
    ranker = FakeRanker()
    for probabilities in choices or (BOOKS,):
        ranker.push(max(probabilities, key=probabilities.__getitem__), probabilities)
    return ranker


def direct(
    analyst: Scripted, ranker: FakeRanker | None = None, *, parser: FakeParser | None = None,
    model: Any = None, fas: FakeFas | None = None, saver: Any = None, jobs: tuple = (JOB,),
    on: bool = True,
) -> Any:
    return build_graph(
        parser or books("model.xlsx"), model or ScriptedModel(), saver or InMemorySaver(),
        Settings(_env_file=None, router_enabled=True, analyst_direct=on),
        registry=MemoryBookRegistry({owner_key("local", "local"): list(jobs)}),
        ranker=ranker or scope(), fas=fas, analyst=analyst,
    )  # fmt: skip


def books(*names: str) -> FakeParser:
    parser = _book()
    parser.jobs = [
        {"job_id": f"job-{at}", "source_filename": name} for at, name in enumerate(names, 1)
    ]
    return parser


def traffic() -> FakeParser:
    parser = _traffic_parser()
    parser.jobs = [{"job_id": JOB, "source_filename": "model.xlsx"}]
    return parser


def untouched(fas: FakeFas) -> bool:
    return not (
        fas.metric_ids_calls or fas.metric_calls or fas.catalog_calls or fas.ratio_calls
        or fas.question_calls or fas.trace_calls or fas.findings_calls
    )


def outcome(analyst: Scripted, at: int = 0) -> str:
    return analyst.calls[at]["previous"].outcome


def routed() -> FakeRanker:
    return scope().push_route("metric", metric="dscr")


def test_the_setting_is_off_by_default() -> None:
    assert Settings(_env_file=None).analyst_direct is False


async def test_a_question_goes_straight_to_the_analyst(caplog: pytest.LogCaptureFixture) -> None:
    analyst, fas = Scripted(reply()), _fas(_analysis([_ratio("2015", 1.5)]))
    ranker = scope()
    with caplog.at_level(logging.INFO):
        snap = await ask(direct(analyst, ranker, fas=fas), QUESTION)

    assert untouched(fas) and len(ranker.calls) == 1
    previous = analyst.calls[0]["previous"]
    assert (previous.outcome, previous.draft) == ("direct", "")
    assert (previous.evidence, previous.options, previous.chosen) == ((), (), ())
    assert snap.values["draft"] == "Вывод аналитика." and snap.values["satisfactory"] is True
    assert snap.values["messages"] == [
        {"role": "user", "content": QUESTION},
        {"role": "assistant", "content": "Вывод аналитика."},
    ]
    assert snap.values["analyst_memory"]["job_id"] == JOB
    assert snap.values["prior_context"]["confirmed"]["question"] == QUESTION
    assert "analyst direct outcome=taken" in caplog.text
    assert QUESTION not in caplog.text


async def test_switched_off_the_old_path_works_as_before() -> None:
    analyst, fas = Scripted(reply()), _fas(_analysis([_ratio("2015", 1.5)]))
    await ask(direct(analyst, routed(), fas=fas, on=False), QUESTION)
    assert fas.ratio_calls and outcome(analyst) == "answer"


async def test_follow_ups_go_straight_with_memory_and_history() -> None:
    analyst, fas = Scripted(reply(), reply("Второй."), reply("Третий.")), _fas()
    graph = direct(analyst, scope(BOOKS, BOOKS, BOOKS), fas=fas)
    for question in (QUESTION, "а за прошлый год?", "а почему?"):
        await ask(graph, question)

    assert untouched(fas)
    assert [outcome(analyst, at) for at in range(3)] == ["direct"] * 3
    assert analyst.calls[1]["memory"] == analyst.calls[2]["memory"] != {}
    assert [e["user"] for e in analyst.calls[2]["exchanges"]] == [QUESTION, "а за прошлый год?"]


@pytest.mark.parametrize(
    ("choice", "said"),
    [({"social": 0.95}, SCOPE_SOCIAL_REPLY), ({"other": 0.95, "books": 0.01}, SCOPE_REPLY)],
    ids=["social", "outside"],
)
async def test_the_topic_step_keeps_its_answers(choice: dict, said: str) -> None:
    analyst, fas = Scripted(None), _fas()
    ranker = scope(choice)
    snap = await ask(direct(analyst, ranker, parser=FakeParser(), fas=fas), "Привет")
    assert snap.values["draft"] == said and untouched(fas)
    # «Вне темы» при открытой книге перепроверяет аналитик, как и без настройки.
    assert [c["previous"].outcome for c in analyst.calls] == (
        ["outside"] if said == SCOPE_REPLY else []
    )


async def test_an_undecided_topic_is_the_analysts(monkeypatch: pytest.MonkeyPatch) -> None:
    async def undecided(*args: Any, **kwargs: Any) -> ScopeChoice:
        return ScopeChoice.UNDECIDED

    monkeypatch.setattr(graph_module, "review_book_scope", undecided)
    analyst, fas = Scripted(reply()), _fas()
    ranker = scope({"other": 0.95, "books": 0.01})
    await ask(direct(analyst, ranker, parser=traffic(), fas=fas), "Хватает ли прибыли на проценты?")
    assert untouched(fas) and len(ranker.calls) == 1 and outcome(analyst) == "direct"


async def test_a_book_named_with_the_question_is_opened_then_answered() -> None:
    analyst, fas = Scripted(reply()), _fas()
    parser = books("model.xlsx", "other.xlsx")
    graph = direct(analyst, parser=parser, fas=fas, jobs=("job-1", "job-2"))
    snap = await ask(graph, "Покажи выручку из other.xlsx", job_id="")
    assert snap.values["job_id"] == "job-2" and outcome(analyst) == "direct" and untouched(fas)
    assert [s["name"] for s in snap.values["steps"] if s.get("name") == "open_book"]


async def test_after_a_change_of_book_the_question_is_direct_without_old_memory() -> None:
    analyst, fas = Scripted(reply(), reply()), _fas()
    parser = books("model.xlsx", "other.xlsx")
    graph = direct(analyst, scope(BOOKS, BOOKS), parser=parser, fas=fas, jobs=("job-1", "job-2"))
    await ask(graph, QUESTION, job_id="job-1")
    await ask(graph, "а за прошлый год?", job_id="job-2")
    assert outcome(analyst, 1) == "direct" and analyst.calls[1]["job_id"] == "job-2"
    assert analyst.calls[1]["memory"] == {} and untouched(fas)


async def test_a_book_picked_in_the_menu_is_answered_directly() -> None:
    analyst, fas = Scripted(reply()), _fas()
    parser = books("model.xlsx", "other.xlsx")
    graph = direct(analyst, parser=parser, fas=fas, jobs=("job-1", "job-2"))
    snap = await ask(graph, "Покажи выручку", job_id="")
    assert snap.next == ("ask_user",) and analyst.calls == []
    snap = await answer_menu(graph, "1")
    assert analyst.calls[0]["question"] == "Покажи выручку" and outcome(analyst) == "direct"
    assert untouched(fas)


async def test_only_opening_a_book_stays_on_the_old_path() -> None:
    analyst = Scripted()
    ranker = FakeRanker().push_answers({"book_open": ("open", {"open": 0.99, "data": 0.01})})
    snap = await ask(direct(analyst, ranker), "Открой model.xlsx", job_id="")
    assert analyst.calls == [] and snap.values["draft"].startswith("Открыта книга")


@pytest.mark.parametrize(
    ("question", "reason"),
    [
        ("Сравни DSCR с other.xlsx", "two_books"),
        ("Покажи выручку из other.xlsx", "two_books"),
        ("Какой DSCR по other?", "two_books"),
        ("Какой DSCR в книге Stranger?", "two_books"),
        ("Какие у меня книги?", "book_list"),
    ],
)
async def test_questions_about_other_books_stay_on_the_old_path(
    question: str, reason: str, caplog: pytest.LogCaptureFixture
) -> None:
    analyst = Scripted(None, None)
    parser = books("model.xlsx", "other.xlsx")
    model = ScriptedModel().push_text("Старый ответ.")
    ranker = FakeRanker()
    if reason == "book_list":
        ranker.push_answers({"book_list_asked": ("list", {"list": 0.99, "data": 0.01})})
    ranker.push("books", BOOKS).push_route("overview")
    with caplog.at_level(logging.INFO, logger=LOG):
        await ask(
            direct(analyst, ranker, parser=parser, model=model, jobs=("job-1", "job-2")),
            question, job_id="job-1",
        )  # fmt: skip
    assert f"analyst direct outcome=skipped reason={reason}" in caplog.text
    assert all(c["previous"].outcome != "direct" for c in analyst.calls)


async def test_list_words_about_the_data_still_go_direct() -> None:
    analyst, fas = Scripted(reply()), _fas()
    ranker = FakeRanker().push_answers({"book_list_asked": ("data", {"data": 0.99, "list": 0.01})})
    ranker.push("books", BOOKS)
    await ask(direct(analyst, ranker, fas=fas), "Покажи DSCR из этой книги")
    assert outcome(analyst) == "direct" and untouched(fas)


@pytest.mark.parametrize("status", ["running", "failed"])
async def test_a_book_that_is_not_ready_stays_on_the_old_path(
    status: str, caplog: pytest.LogCaptureFixture
) -> None:
    analyst = Scripted(None)
    parser = books("model.xlsx")
    parser.jobs[0]["status"] = status
    parser.status_script = [status]
    with caplog.at_level(logging.INFO, logger=LOG):
        await ask(direct(analyst, scope().push_route("overview"), parser=parser), QUESTION)
    assert "analyst direct outcome=skipped reason=book_not_ready" in caplog.text


async def test_a_reply_to_an_older_menu_is_processed_by_the_old_path() -> None:
    saver, parser = InMemorySaver(), traffic()
    old = direct(
        Scripted(None), _ranker("metric", kind_probabilities=_UNSURE),
        parser=parser, saver=saver, on=False,
    )
    snap = await ask(old, "Покажи Traffic Evolution")
    assert snap.next == ("ask_user",)

    analyst = Scripted(reply())
    snap = await answer_menu(direct(analyst, FakeRanker(), parser=parser, saver=saver), "2")

    assert outcome(analyst) == "answer" and snap.values["draft"] == "Вывод аналитика."


async def test_text_instead_of_an_older_menu_choice_is_a_new_direct_question() -> None:
    saver, parser = InMemorySaver(), traffic()
    old = direct(
        Scripted(None), _ranker("metric", kind_probabilities=_UNSURE),
        parser=parser, saver=saver, on=False,
    )
    await ask(old, "Покажи Traffic Evolution")
    analyst, fas = Scripted(reply()), _fas()
    graph = direct(analyst, scope(), parser=parser, saver=saver, fas=fas)

    await answer_menu(graph, "Почему он вырос в 2015 году и что дальше?")

    assert outcome(analyst) == "direct" and untouched(fas)


# --- запасной путь: аналитик не ответил --------------------------------------------------


@pytest.mark.parametrize("failure", [None, ValueError("x")], ids=["none", "error"])
async def test_a_failed_analyst_falls_back_to_the_old_path(
    failure: Any, caplog: pytest.LogCaptureFixture
) -> None:
    analyst, fas = Scripted(failure), _fas(_analysis([_ratio("2015", 1.5)]))
    ranker = scope(BOOKS, BOOKS).push_route("metric", metric="dscr")
    with caplog.at_level(logging.INFO, logger=LOG):
        snap = await ask(direct(analyst, ranker, fas=fas), QUESTION)

    assert len(analyst.calls) == 1 and fas.ratio_calls
    assert "1.50" in snap.values["draft"] or "1.5" in snap.values["draft"]
    assert "Модель" not in snap.values["draft"]
    assert [m["role"] for m in snap.values["messages"]] == ["user", "assistant"]
    assert "analyst direct outcome=old_path reason=analyst_failed" in caplog.text


@pytest.mark.parametrize(
    ("reason", "said"),
    [("llm_unavailable", "показываю только то"), ("llm_denied", "обратитесь к администратору")],
)
async def test_a_dead_model_marks_the_old_answer(reason: str, said: str) -> None:
    analyst, fas = Scripted(ModelUnavailable(reason)), _fas(_analysis([_ratio("2015", 1.5)]))
    ranker = scope(BOOKS, BOOKS).push_route("metric", metric="dscr")
    snap = await ask(direct(analyst, ranker, fas=fas), QUESTION)

    draft = snap.values["draft"]
    assert said in draft and "1.5" in draft and len(analyst.calls) == 1
    assert snap.values["messages"][-1]["content"] == draft
    assert "model_unavailable" in snap.values["gaps"] and snap.values["satisfactory"] is False


async def test_a_dead_model_is_said_instead_of_an_old_menu() -> None:
    analyst = Scripted(ModelUnavailable("llm_unavailable"))
    ranker = scope(BOOKS, BOOKS).push_route("metric", kind_probabilities=_UNSURE)
    snap = await ask(direct(analyst, ranker, parser=traffic()), "Traffic Evolution?")

    assert snap.next == () and "вопрос не разобран" in snap.values["draft"]
    assert "Вы про" not in snap.values["draft"]
    assert "model_unavailable" in snap.values["gaps"]


@pytest.mark.parametrize(
    ("reason", "said"),
    [("llm_unavailable", "вопрос не разобран"), ("llm_denied", "обратитесь к администратору")],
)
async def test_the_old_loop_with_a_dead_model_ends_with_an_honest_line(
    reason: str, said: str, caplog: pytest.LogCaptureFixture
) -> None:
    class Dead(ScriptedModel):
        status = 401 if reason == "llm_denied" else 500

        async def complete(self, **kwargs: Any) -> Any:
            raise ModelError("down", status=self.status)

    analyst = Scripted(ModelUnavailable(reason))
    with caplog.at_level(logging.INFO, logger=LOG):
        snap = await ask(
            build_graph(
                parser_with_books("model.xlsx"), Dead(), InMemorySaver(),
                Settings(_env_file=None, analyst_direct=True),
                registry=MemoryBookRegistry({owner_key("local", "local"): [JOB]}),
                analyst=analyst,
            ),
            "Что известно про долг?",
        )  # fmt: skip
    assert said in snap.values["draft"] and len(analyst.calls) == 1
    assert "model_unavailable" in snap.values["gaps"] and snap.values["satisfactory"] is False
    assert [m["role"] for m in snap.values["messages"]] == ["user", "assistant"]
    assert "analyst direct outcome=old_failed" in caplog.text


@pytest.mark.parametrize(
    ("script", "said"),
    [
        (30.0, "Не успел"),
        (None, "Не успел"),
        (ModelUnavailable("llm_denied"), "обратитесь к администратору"),
    ],
    ids=["deadline", "no_reply", "denied"],
)
async def test_without_time_for_the_old_path_an_honest_line_is_said(
    script: Any, said: str, caplog: pytest.LogCaptureFixture
) -> None:
    analyst, fas = Scripted(script), _fas()
    graph = direct(analyst, scope(), fas=fas)
    token = TURN_DEADLINE.set(asyncio.get_running_loop().time() + 0.3)
    try:
        with caplog.at_level(logging.INFO, logger=LOG):
            snap = await ask(graph, QUESTION)
    finally:
        TURN_DEADLINE.reset(token)
    assert said in snap.values["draft"] and untouched(fas)
    assert snap.values["satisfactory"] is False
    assert [m["role"] for m in snap.values["messages"]] == ["user", "assistant"]
    assert "analyst direct outcome=no_fallback reason=no_time" in caplog.text


async def test_a_slow_old_fallback_is_cancelled(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    class Slow(ScriptedModel):
        async def complete(self, **kwargs: Any) -> Any:
            await asyncio.sleep(30)

    monkeypatch.setattr(graph_module, "OLD_PATH_SECONDS", 0.1)
    analyst = Scripted(None)
    graph = build_graph(
        parser_with_books("model.xlsx"), Slow(), InMemorySaver(),
        Settings(_env_file=None, analyst_direct=True),
        registry=MemoryBookRegistry({owner_key("local", "local"): [JOB]}), analyst=analyst,
    )  # fmt: skip
    with caplog.at_level(logging.INFO, logger=LOG):
        snap = await asyncio.wait_for(ask(graph, "Что известно про долг?"), 10)
    assert snap.values["draft"].startswith("Не успел") and len(analyst.calls) == 1
    assert "outcome=old_cancelled" in caplog.text


async def test_the_question_after_a_fallback_is_direct_again() -> None:
    analyst, fas = Scripted(None, reply()), _fas(_analysis([_ratio("2015", 1.5)]))
    ranker = scope(BOOKS, BOOKS).push_route("metric", metric="dscr").push("books", BOOKS)
    graph = direct(analyst, ranker, fas=fas)
    await ask(graph, QUESTION)
    calls = len(fas.ratio_calls)

    snap = await ask(graph, "а за прошлый год?")

    assert len(fas.ratio_calls) == calls and outcome(analyst, 1) == "direct"
    assert snap.values["draft"] == "Вывод аналитика."


async def test_a_pending_calculation_keeps_the_old_path(caplog: pytest.LogCaptureFixture) -> None:
    analyst = Scripted(reply())
    graph = direct(analyst, scope().push_route("overview"), model=ScriptedModel().push_text("Ок."))
    op = {"kind": "analysis", "job_id": JOB, "op_id": "o", "started_at": 0}
    with caplog.at_level(logging.INFO, logger=LOG):
        await graph.ainvoke(
            {**new_turn_input("Что в книге?", JOB), "pending_op": op,
             "pending_view": {"status": "running"}},
            run_config("t"), durability="sync",
        )  # fmt: skip
    assert "analyst direct outcome=skipped reason=pending_op" in caplog.text


async def test_the_analyst_prompt_has_no_old_path_in_direct_mode() -> None:
    from finance_context_agent.analyst import loop
    from finance_context_agent.analyst.reply import Previous

    for kind, expected in (("direct", False), ("answer", True)):
        turn = loop._Turn(
            None, None, "q", [], Previous(draft="", outcome=kind), "b.xlsx",
            __import__("datetime").date(2026, 1, 1),
            asyncio.get_running_loop().time() + 60, lambda _: None,
        )  # fmt: skip
        assert ('"old_path"' in turn.opening()[1]["content"]) is expected


async def test_the_book_list_is_not_needed_to_go_direct() -> None:
    """Список книг не прочитался - вопрос всё равно идёт аналитику."""
    analyst = Scripted(reply())
    parser = books("model.xlsx")

    async def broken(**kwargs: Any) -> Any:
        raise ValueError("x")

    parser.list_jobs = broken  # type: ignore[method-assign]
    parser.rows[JOB] = [catalog_row("traffic", "Traffic Evolution")]
    await ask(direct(analyst, scope(), parser=parser), QUESTION)
    assert outcome(analyst) == "direct"


@pytest.mark.parametrize(
    ("error", "gap", "said"),
    [(RuntimeError("x"), "fallback_failed", "запасным путём"),
     (ModelError("down", status=500), "model_unavailable", "Модель не ответила")],
    ids=["not_the_model", "model"],
)  # fmt: skip
async def test_a_failed_old_path_says_what_really_failed(
    error: Exception, gap: str, said: str, caplog: pytest.LogCaptureFixture
) -> None:
    """Аналитик молчит не из-за модели: «модель не ответила» говорим только про неё."""

    class Broken(ScriptedModel):
        async def complete(self, **kwargs: Any) -> Any:
            raise error

    analyst = Scripted(None)
    graph = build_graph(
        parser_with_books("model.xlsx"), Broken(), InMemorySaver(),
        Settings(_env_file=None, analyst_direct=True),
        registry=MemoryBookRegistry({owner_key("local", "local"): [JOB]}), analyst=analyst,
    )  # fmt: skip
    with caplog.at_level(logging.INFO, logger=LOG):
        snap = await ask(graph, "Что известно про долг?")
    assert said in snap.values["draft"] and gap in snap.values["gaps"]
    assert ("model_unavailable" in snap.values["gaps"]) is (gap == "model_unavailable")
    assert snap.values["satisfactory"] is False


@pytest.mark.parametrize("status", ["degraded", "needs_input"])
async def test_a_book_built_with_remarks_is_answered_directly(status: str) -> None:
    analyst, parser = Scripted(reply()), books("model.xlsx")
    parser.jobs[0]["status"] = status
    parser.status_script = [status]
    await ask(direct(analyst, parser=parser), QUESTION)
    assert outcome(analyst) == "direct"


async def test_a_crashed_tool_on_the_fallback_closes_the_turn(
    caplog: pytest.LogCaptureFixture,
) -> None:
    parser = parser_with_books("model.xlsx")

    async def boom(*args: Any, **kwargs: Any) -> Any:
        raise httpx.ConnectError("x")

    parser.list_jobs = boom
    graph = build_graph(
        parser, ScriptedModel(), InMemorySaver(), Settings(_env_file=None, analyst_direct=True),
        registry=MemoryBookRegistry({owner_key("local", "local"): [JOB]}),
        analyst=Scripted(None),
    )  # fmt: skip
    # Ход запасного пути перед инструментами: модель попросила список книг.
    await graph.aupdate_state(
        run_config("t"),
        {**new_turn_input("Какие книги?", JOB), "direct": "fallback", "analyst_tried": True,
         "pending_tools": [{"id": "c1", "name": "list_books", "arguments": {}}]},
        as_node="model",
    )
    with caplog.at_level(logging.INFO, logger=LOG):
        await graph.ainvoke(None, run_config("t"), durability="sync")
    snap = await graph.aget_state(run_config("t"))
    assert snap.next == () and "fallback_failed" in snap.values["gaps"]
    assert snap.values["messages"][-1]["content"] == snap.values["draft"]
    assert "outcome=old_failed" in caplog.text


async def test_a_dead_model_does_not_hide_that_a_calculation_is_running() -> None:
    fas = _fas(_analysis([_ratio("2015", 1.5)]))
    fas.hold_op = True
    analyst = Scripted(ModelUnavailable("llm_unavailable"))
    ranker = scope(BOOKS, BOOKS).push_route("metric", metric="dscr")
    snap = await ask(direct(analyst, ranker, fas=fas), QUESTION)
    draft = snap.values["draft"]
    assert snap.values["pending_op"] and "ещё считаю" in draft and "Модель не ответила" in draft
