"""Вопрос сервиса анализа пользователю: пауза, ответ, решение, пересчёт."""

from __future__ import annotations

import logging
from typing import Any

import pytest
from httpx import ASGITransport, AsyncClient
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from finance_context_agent.app import create_app
from finance_context_agent.clients.fas import FasPending
from finance_context_agent.clients.lock import MemoryThreadLock
from finance_context_agent.clients.registry import MemoryBookRegistry, owner_key
from finance_context_agent.graph import build_graph
from finance_context_agent.settings import Settings
from finance_context_agent.turn import new_turn_input, run_config
from tests.fakes import FakeFas, FakeParser, FakeRanker, ScriptedModel, catalog_row

JOB = "job-1"
QUESTION = "Какой DSCR в 2015?"
BOOKS = {"books": 0.95, "other": 0.01}
DSCR = {"dscr": 0.90, "icr": 0.05}


def _missing() -> dict[str, Any]:
    return {
        "analysis_id": "a0",
        "result_data": {
            "ratios": [{"metric": "dscr", "period_id": "2015", "status": "input_absent"}]
        },
        "citations": [],
        "needs_input": [{"kind": "concept", "reason": "concept_unknown", "subject": "cfads"}],
    }


def _computed() -> dict[str, Any]:
    return {
        "analysis_id": "a1",
        "result_data": {
            "ratios": [
                {
                    "metric": "dscr",
                    "period_id": "2015",
                    "status": "computed",
                    "value_f": 1.8829626812,
                    "cell_ids": ["DCF!U14"],
                }
            ]
        },
        "citations": [
            {
                "cell_id": "DCF!U14",
                "sheet": "DCF",
                "cell": "U14",
                "row_key": "r14",
                "period_id": "2015",
                "label": "CFADS",
                "value": "120.5",
                "value_status": "cached",
                "normalized_value": "120.5",
            }
        ],
        "needs_input": [],
    }


def _question(qid: str = "q1", subject: str = "cfads") -> dict[str, Any]:
    return {
        "question_id": qid,
        "kind": "concept",
        "subject": subject,
        "reason": "ambiguous",
        "needed_by": ["dscr"],
        "status": "open",
        "candidates": [
            {"binding_key": "bk1", "row_ref": "DCF|10|DCF!r3", "label": "CFADS итого"},
            {"binding_key": "bk2", "row_ref": "DCF|20|DCF!r4", "label": "Денежный поток"},
            {"binding_key": "bk3", "row_ref": "Cash|7|Cash!r9", "label": ""},
        ],
    }


def _fas() -> FakeFas:
    fas = FakeFas().add_metric("dscr", "Коэффициент покрытия обслуживания долга")
    fas.analyses["dscr"] = _missing()
    fas.after_decision["dscr"] = _computed()
    fas.question_list = [_question()]
    return fas


def _graph(
    fas: FakeFas,
    ranker: FakeRanker,
    model: ScriptedModel | None = None,
    *,
    saver: Any = None,
    registry: MemoryBookRegistry | None = None,
):
    parser = FakeParser()
    # Строки с таким названием в вопросах нет: ход строки её не найдёт (меню метрик).
    parser.rows[JOB] = [catalog_row("traffic", "Traffic Evolution")]
    return build_graph(
        parser,
        model or _row_miss(),
        saver or InMemorySaver(),
        Settings(_env_file=None),
        registry=registry or MemoryBookRegistry({owner_key("librechat", "alice"): [JOB]}),
        ranker=ranker,
        fas=fas,
    )


def _config(user: str = "alice") -> dict[str, Any]:
    return run_config("t", client="librechat", user_id=user)


async def _ask(graph, config=None, question: str = QUESTION):
    config = config or _config()
    await graph.ainvoke(new_turn_input(question, JOB), config, durability="sync")
    return await graph.aget_state(config)


async def _reply(graph, text: str, config=None):
    config = config or _config()
    await graph.ainvoke(Command(resume=text), config, durability="sync")
    return await graph.aget_state(config)


def _ranker() -> FakeRanker:
    return FakeRanker().push("books", BOOKS).push_metric("dscr", DSCR)


async def test_missing_concept_pauses_with_a_numbered_question() -> None:
    fas = _fas()
    snap = await _ask(_graph(fas, _ranker()))
    assert snap.next == ("ask_user",)
    assert snap.values["user_question"] == (
        "Чтобы посчитать dscr, нужна строка для «cfads». Какая это строка?\n\n"
        "1. CFADS итого (DCF)\n"
        "2. Денежный поток (DCF)\n"
        "3. Cash|7|Cash!r9\n\n"
        "0 — ни одна. Напишите номер или название строки."
    )
    ask = snap.values["ask"]
    assert ask["kind"] == "concept_pick"
    assert ask["source"] == "fas"
    assert ask["question_id"] == "q1"
    assert ask["allow_none"] is True
    assert ask["periods"] == ["2015"]
    assert ask["options"][1] == {
        "n": 2,
        "label": "Денежный поток",
        "row_ref": "DCF|20|DCF!r4",
        "binding_key": "bk2",
    }
    assert fas.decisions == []


async def test_a_number_sends_the_decision_and_recounts() -> None:
    fas = _fas()
    graph = _graph(fas, _ranker())
    await _ask(graph)
    snap = await _reply(graph, "2")
    assert fas.decisions == [
        {
            "user": "librechat:alice",
            "job_id": JOB,
            "decisions": [
                {
                    "kind": "concept.set",
                    "target": "bk2",
                    "value": "cfads",
                    "question_id": "q1",
                }
            ],
        }
    ]
    assert len(fas.ratio_calls) == 2
    assert snap.next == ()
    assert "| 2015 | 1.88 | DCF!U14 = 120.5 |" in snap.values["draft"]
    assert snap.values["satisfactory"] is True
    assert snap.values["ask"] == {}


async def test_zero_says_the_row_is_absent() -> None:
    fas = _fas()
    graph = _graph(fas, _ranker())
    await _ask(graph)
    fas.after_decision = {}
    snap = await _reply(graph, "0")
    assert fas.decisions[0]["decisions"] == [
        {"kind": "concept.absent", "target": "book", "value": "cfads"}
    ]
    # Тот же вопрос второй раз не задаём, даже если сервис его ещё держит.
    assert snap.next == ()
    assert "не хватает: cfads" in snap.values["draft"]


async def test_the_exact_label_picks_the_option() -> None:
    fas = _fas()
    graph = _graph(fas, _ranker())
    await _ask(graph)
    await _reply(graph, "  cfads   ИТОГО ")
    assert fas.decisions[0]["decisions"][0]["target"] == "bk1"


async def test_another_text_becomes_a_new_question() -> None:
    fas = _fas()
    ranker = _ranker().push("books", BOOKS).push_metric("dscr", DSCR, kind="other")
    model = _row_miss().push_text("Привет.")
    graph = _graph(fas, ranker, model)
    await _ask(graph)
    snap = await _reply(graph, "Привет")
    assert fas.decisions == []
    assert snap.values["question"] == "Привет"
    assert snap.values["draft"] == "Привет."
    assert snap.next == ()
    assert snap.values["ask"] == {}


async def test_a_number_out_of_range_is_a_new_question() -> None:
    fas = _fas()
    ranker = _ranker().push("books", BOOKS).push_metric("dscr", DSCR, kind="other")
    model = _row_miss().push_text("Не понял.")
    graph = _graph(fas, ranker, model)
    await _ask(graph)
    await _reply(graph, "9")
    assert fas.decisions == []


async def test_a_book_outside_the_registry_gets_no_decision() -> None:
    fas = _fas()
    graph = _graph(fas, _ranker(), registry=MemoryBookRegistry())
    await _ask(graph)
    snap = await _reply(graph, "1")
    assert fas.decisions == []
    assert snap.values["draft"].startswith("Не могу записать решение в сервис анализа")


async def test_a_long_user_id_gets_no_decision(caplog: pytest.LogCaptureFixture) -> None:
    fas = _fas()
    user = "u" * 130
    registry = MemoryBookRegistry({owner_key("librechat", user): [JOB]})
    graph = _graph(fas, _ranker(), registry=registry)
    config = _config(user)
    await _ask(graph, config)
    with caplog.at_level(logging.WARNING, logger="finance_context_agent.graph"):
        snap = await _reply(graph, "1", config)
    assert fas.decisions == []
    assert snap.values["draft"] == (
        "Не могу записать решение в сервис анализа: слишком длинный id пользователя."
    )
    assert any("fas decision skipped" in r.getMessage() for r in caplog.records)


async def test_a_pending_decision_is_not_reported_as_lost(
    caplog: pytest.LogCaptureFixture,
) -> None:
    fas = _fas()
    graph = _graph(fas, _ranker())
    await _ask(graph)
    fas.decision_error = FasPending(504, "deadline_exceeded")
    with caplog.at_level(logging.WARNING, logger="finance_context_agent.graph"):
        snap = await _reply(graph, "1")
    assert snap.values["draft"] == (
        "Решение отправлено, сервис анализа ещё пересчитывает книгу. Спросите о dscr через минуту."
    )
    assert len(fas.ratio_calls) == 1
    assert any(r.getMessage().startswith("fas decision pending job_id=") for r in caplog.records)


async def test_the_pause_survives_a_new_graph_on_the_same_checkpointer() -> None:
    saver = InMemorySaver()
    fas = _fas()
    await _ask(_graph(fas, _ranker(), saver=saver))
    second = _graph(fas, FakeRanker(), saver=saver)
    snap = await _reply(second, "2")
    assert fas.decisions[0]["decisions"][0]["target"] == "bk2"
    assert "1.88" in snap.values["draft"]


async def test_the_log_has_ids_but_not_the_reply(caplog: pytest.LogCaptureFixture) -> None:
    fas = _fas()
    graph = _graph(fas, _ranker())
    with caplog.at_level(logging.INFO, logger="finance_context_agent.graph"):
        await _ask(graph)
        await _reply(graph, "cfads итого")
    lines = [r.getMessage() for r in caplog.records]
    assert "fas ask job_id=job-1 question_id=q1 subject=cfads options=3" in lines
    assert "fas decision job_id=job-1 question_id=q1 kind=concept.set binding_key=bk1" in lines
    assert not any("итого" in line for line in lines)


async def test_the_same_question_during_a_pause_shows_it_again() -> None:
    fas = _fas()
    ranker = _ranker()
    settings = Settings(_env_file=None, auth_disabled=True)
    registry = MemoryBookRegistry({owner_key("local", "local"): [JOB]})
    graph = build_graph(
        FakeParser(),
        ScriptedModel(),
        InMemorySaver(),
        settings,
        registry=registry,
        ranker=ranker,
        fas=fas,
    )
    app = create_app(
        settings, graph=graph, lock=MemoryThreadLock(), registry=registry, parser=FakeParser()
    )
    body = {
        "model": "finance-context-agent",
        "messages": [{"role": "user", "content": QUESTION}],
        "job_id": JOB,
    }
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://agent") as client:
        first = (await client.post("/v1/chat/completions", json=body)).json()
        again = (await client.post("/v1/chat/completions", json=body)).json()
    assert first["awaiting_user"] is True
    assert again["awaiting_user"] is True
    assert again["choices"][0]["message"]["content"] == first["choices"][0]["message"]["content"]
    assert fas.decisions == []


_UNCLEAR = "Не понял, какую строку, лист или заголовок вы имеете в виду. Напишите ещё раз."


def _row_miss() -> ScriptedModel:
    """Модель для хода строки, который строки не нашёл: один перевод вопроса."""
    return ScriptedModel().push_text("перевод")


def _menu_fas() -> FakeFas:
    fas = _fas()
    fas.add_metric("icr", "Коэффициент покрытия процентов")
    fas.add_metric("adscr", "Среднегодовой DSCR")
    return fas


MENU = {"dscr": 0.40, "icr": 0.30, "adscr": 0.26}


def _menu_ranker() -> FakeRanker:
    return FakeRanker().push("books", BOOKS).push_metric("dscr", MENU)


async def test_a_number_picks_the_metric_from_the_menu() -> None:
    fas = _menu_fas()
    fas.analyses["dscr"] = _computed()
    graph = _graph(fas, _menu_ranker(), _row_miss())
    snap = await _ask(graph)
    assert snap.next == ("ask_user",)
    snap = await _reply(graph, "1")
    assert fas.ratio_calls[0]["metrics"] == ["dscr"]
    assert "| 2015 | 1.88 |" in snap.values["draft"]
    assert snap.values["ask"] == {}
    assert snap.next == ()


async def test_a_metric_name_picks_it_without_case() -> None:
    fas = _menu_fas()
    fas.analyses["icr"] = _computed()
    graph = _graph(fas, _menu_ranker(), _row_miss())
    await _ask(graph)
    await _reply(graph, "Icr")
    assert fas.ratio_calls[0]["metrics"] == ["icr"]


async def test_a_picked_metric_that_misses_a_concept_asks_the_service_question() -> None:
    fas = _menu_fas()
    graph = _graph(fas, _menu_ranker(), _row_miss())
    await _ask(graph)
    snap = await _reply(graph, "1")
    assert snap.next == ("ask_user",)
    assert snap.values["ask"]["kind"] == "concept_pick"
    snap = await _reply(graph, "2")
    assert fas.decisions[0]["decisions"][0]["target"] == "bk2"
    assert "| 2015 | 1.88 |" in snap.values["draft"]


@pytest.mark.parametrize("word", ["0", "ни один", "Ни одна"])
async def test_none_runs_the_row_turn_with_the_original_question(word: str) -> None:
    fas = _menu_fas()
    ranker = _menu_ranker().push("books", BOOKS)
    model = _row_miss().push_text("перевод")
    graph = _graph(fas, ranker, model)
    await _ask(graph)
    snap = await _reply(graph, word)
    assert snap.values["question"] == QUESTION
    # Пользователь отказался от метрики: меню не повторяется, ход строки отвечает как есть.
    assert snap.values["draft"] == _UNCLEAR
    assert snap.next == ()
    assert fas.ratio_calls == []
    # После отказа CLM про метрику второй раз не спрашивают: только проверка темы.
    assert len(ranker.calls) == 3
    assert model.seen[-1]["messages"][-1]["content"] == QUESTION


async def test_another_text_after_the_menu_is_a_new_question() -> None:
    fas = _menu_fas()
    ranker = _menu_ranker().push("books", BOOKS).push_metric("dscr", DSCR, kind="other")
    model = _row_miss().push_text("Привет.")
    graph = _graph(fas, ranker, model)
    await _ask(graph)
    snap = await _reply(graph, "Привет")
    assert snap.values["question"] == "Привет"
    assert fas.ratio_calls == []


def _confirm_ranker() -> FakeRanker:
    return FakeRanker().push("books", BOOKS).push_metric("dscr", {"dscr": 0.38, "icr": 0.10})


@pytest.mark.parametrize("word", ["да", "Да.", "1", "DSCR"])
async def test_yes_confirms_the_single_metric(word: str) -> None:
    fas = _menu_fas()
    fas.analyses["dscr"] = _computed()
    graph = _graph(fas, _confirm_ranker(), _row_miss())
    snap = await _ask(graph)
    assert snap.values["ask"]["kind"] == "metric_confirm"
    snap = await _reply(graph, word)
    assert fas.ratio_calls[0]["metrics"] == ["dscr"]
    assert "| 2015 | 1.88 |" in snap.values["draft"]


@pytest.mark.parametrize("word", ["нет", "0", "ни один"])
async def test_no_runs_the_row_turn_with_the_original_question(word: str) -> None:
    fas = _menu_fas()
    ranker = _confirm_ranker().push("books", BOOKS)
    model = _row_miss().push_text("перевод")
    graph = _graph(fas, ranker, model)
    await _ask(graph)
    snap = await _reply(graph, word)
    assert snap.values["question"] == QUESTION
    # Пользователь отказался от метрики: меню не повторяется, ход строки отвечает как есть.
    assert snap.values["draft"] == _UNCLEAR
    assert snap.next == ()
    assert fas.ratio_calls == []


async def test_another_text_after_a_confirmation_is_a_new_question() -> None:
    fas = _menu_fas()
    ranker = _confirm_ranker().push("books", BOOKS).push_metric("dscr", DSCR, kind="other")
    model = _row_miss().push_text("Привет.")
    graph = _graph(fas, ranker, model)
    await _ask(graph)
    snap = await _reply(graph, "Привет")
    assert snap.values["question"] == "Привет"
    assert fas.ratio_calls == []


async def test_an_explicit_metric_choice_shows_its_outcome_at_once() -> None:
    fas = _menu_fas()
    fas.analyses["dscr"] = {
        "analysis_id": "a2",
        "result_data": {
            "ratios": [
                {
                    "metric": "dscr",
                    "period_id": "2015",
                    "status": "not_computed",
                    "reason": "grain_unknown",
                }
            ]
        },
        "citations": [],
        "needs_input": [],
    }
    graph = _graph(fas, _menu_ranker(), _row_miss())
    await _ask(graph)
    snap = await _reply(graph, "1")
    assert snap.values["draft"] == "dscr не посчитан: grain_unknown."


async def test_an_explicit_metric_choice_with_a_failing_service_raises() -> None:
    from finance_context_agent.clients.fas import FasError

    fas = _menu_fas()

    async def ratios(user: str, job_id: str, metrics: list[str]) -> dict[str, Any]:
        raise FasError(503, "unavailable", unavailable=True)

    fas.ratios = ratios  # type: ignore[method-assign]
    graph = _graph(fas, _menu_ranker(), _row_miss())
    await _ask(graph)
    with pytest.raises(FasError):
        await _reply(graph, "1")
