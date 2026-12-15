"""Вопрос сервиса анализа пользователю: пауза, ответ, решение, пересчёт."""

from __future__ import annotations

import json
import logging
from typing import Any

import httpx
import pytest
from httpx import ASGITransport, AsyncClient
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from finance_context_agent.app import create_app
from finance_context_agent.clients.fas import DecisionOutcome, FasError, FasPending
from finance_context_agent.clients.fas import FasClient as RealFasClient
from finance_context_agent.clients.lock import MemoryThreadLock
from finance_context_agent.clients.registry import (
    DecisionAttempt,
    MemoryBookRegistry,
    decision_scope,
    owner_key,
)
from finance_context_agent.graph import _action_key, _decision_key, build_graph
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
    router: bool = False,
):
    parser = FakeParser()
    # Строки с таким названием в вопросах нет: ход строки её не найдёт (меню метрик).
    parser.rows[JOB] = [catalog_row("traffic", "Traffic Evolution")]
    return build_graph(
        parser,
        model or _row_miss(),
        saver or InMemorySaver(),
        Settings(_env_file=None, router_enabled=router),
        registry=registry or MemoryBookRegistry({owner_key("librechat", "alice"): [JOB]}),
        ranker=ranker,
        fas=fas,
    )


def _config(user: str = "alice", thread: str = "t") -> dict[str, Any]:
    return run_config(thread, client="librechat", user_id=user)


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
    assert snap.values["draft"].startswith("Выбор записан. ")
    assert "не хватает: cfads" in snap.values["draft"]
    assert snap.values["gaps"] == ["missing_input:cfads"]


async def test_the_exact_label_picks_the_option() -> None:
    fas = _fas()
    graph = _graph(fas, _ranker())
    await _ask(graph)
    await _reply(graph, "  cfads   ИТОГО ")
    assert fas.decisions[0]["decisions"][0]["target"] == "bk1"


async def test_another_text_becomes_a_new_question() -> None:
    fas = _fas()
    ranker = _ranker().push("books", BOOKS).push_metric("dscr", DSCR, kind="other")
    model = ScriptedModel().push_text("Привет.")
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


async def test_a_book_outside_the_registry_gets_a_note_and_no_owner(
    caplog: pytest.LogCaptureFixture,
) -> None:
    fas = _fas()
    registry = MemoryBookRegistry()
    graph = _graph(fas, _ranker(), registry=registry)
    with caplog.at_level(logging.INFO, logger="finance_context_agent.graph"):
        snap = await _ask(graph)
    # Пауза не открыта, решения нет, а владельцем книга не стала.
    assert snap.next == ()
    assert snap.values["ask"] == {}
    assert "«cfads»" in snap.values["draft"]
    assert "нет среди ваших" in snap.values["draft"]
    assert snap.values["satisfactory"] is False
    assert snap.values["gaps"] == ["book_not_in_registry:dscr"]
    assert fas.decisions == []
    assert await registry.claim_owner(JOB, "librechat:someone") == "librechat:someone"
    lines = [r.getMessage() for r in caplog.records]
    assert "fas ask skipped job_id=job-1 reason=book_not_in_registry" in lines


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

    async def ratios(user: str, job_id: str, metrics: list[str], *, key: str) -> dict[str, Any]:
        raise FasError(503, "unavailable", unavailable=True)

    fas.ratios = ratios  # type: ignore[method-assign]
    graph = _graph(fas, _menu_ranker(), _row_miss())
    await _ask(graph)
    with pytest.raises(FasError):
        await _reply(graph, "1")


_NOT_RECORDED = [
    (
        DecisionOutcome("rejected", "supersede_required"),
        "Это понятие уже привязано к другой строке, выбор не записан.",
    ),
    (
        DecisionOutcome("rejected", "unexpected_needs_confirm"),
        "Сервис анализа не принял выбор (unexpected_needs_confirm).",
    ),
    (
        DecisionOutcome("not_loaded", "operation_running"),
        "Сервис анализа ещё загружает книгу, выбор не записан. Ответьте ещё раз позже.",
    ),
    (
        DecisionOutcome("busy", "book_busy"),
        "Сервис анализа занят, выбор не записан. Ответьте ещё раз чуть позже.",
    ),
    (DecisionOutcome("not_written", "timeout"), "Выбор не записан. Ответьте ещё раз."),
]


@pytest.mark.parametrize(
    ("outcome", "reason"),
    _NOT_RECORDED,
    ids=[f"{item[0].status}-{item[0].code}" for item in _NOT_RECORDED],
)
async def test_a_decision_that_is_not_recorded_keeps_the_question_open(
    outcome: DecisionOutcome, reason: str
) -> None:
    fas = _fas()
    graph = _graph(fas, _ranker())
    first = await _ask(graph)
    question = first.values["user_question"]
    fas.decision_outcome = outcome
    snap = await _reply(graph, "1")
    assert snap.next == ("ask_user",)
    assert snap.values["user_question"] == f"{reason}\n\n{question}"
    assert "отправлено" not in snap.values["user_question"]
    assert snap.values["ask"]["question_id"] == "q1"
    assert len(fas.decisions) == 1
    # Метрика не пересчитана: считали только один раз, до вопроса.
    assert len(fas.ratio_calls) == 1
    # Тот же вопрос, тот же список: «2» снова шлёт решение, на этот раз принятое.
    fas.decision_outcome = None
    snap = await _reply(graph, "2")
    assert [d["decisions"][0]["target"] for d in fas.decisions] == ["bk1", "bk2"]
    assert fas.decision_keys[0] != fas.decision_keys[1]
    assert len(fas.ratio_calls) == 2
    assert snap.next == ()
    assert "| 2015 | 1.88 |" in snap.values["draft"]


_UNKNOWN_OPEN = "Не удалось проверить, записан ли выбор."


async def test_an_unknown_decision_reuses_the_key_when_the_same_choice_is_repeated() -> None:
    """После ``unknown`` тот же выбор уходит с тем же ключом: новый ключ задвоил бы запись."""
    fas = _fas()
    graph = _graph(fas, _ranker())
    await _ask(graph)
    fas.decision_outcome = DecisionOutcome("unknown", "down")
    snap = await _reply(graph, "1")
    assert snap.next == ("ask_user",)
    assert snap.values["user_question"].startswith(_UNKNOWN_OPEN)
    assert "не задвоит" not in snap.values["user_question"]
    assert snap.values["ask"]["pending_decision"]["target"] == "bk1"
    assert "pending_key" not in snap.values["ask"]
    fas.decision_outcome = None
    snap = await _reply(graph, "1")
    assert fas.decision_keys[0] == fas.decision_keys[1]
    assert [item["decisions"][0]["target"] for item in fas.decisions] == ["bk1", "bk1"]
    assert snap.next == ()


async def test_a_different_choice_is_not_sent_while_the_previous_attempt_is_unknown() -> None:
    """Другое тело под тем же ключом не уходит, пока исход первой попытки неизвестен."""
    fas = _fas()
    graph = _graph(fas, _ranker())
    await _ask(graph)
    fas.decision_outcome = DecisionOutcome("unknown", "down")
    await _reply(graph, "1")
    snap = await _reply(graph, "2")
    assert snap.next == ("ask_user",)
    assert [item["decisions"][0]["target"] for item in fas.decisions] == ["bk1", "bk1"]
    assert fas.decision_keys[0] == fas.decision_keys[1]
    assert "Новый выбор не отправлен" in snap.values["user_question"]
    assert snap.values["ask"]["pending_decision"]["target"] == "bk1"


@pytest.mark.parametrize("retry_choice", ["1", "2"])
@pytest.mark.parametrize("status", ["not_written", "busy", "rejected", "not_loaded"])
async def test_inconclusive_retry_preserves_previous_decision(
    retry_choice: str, status: str
) -> None:
    fas = _fas()
    graph = _graph(fas, _ranker())
    await _ask(graph)
    fas.decision_outcome = DecisionOutcome("unknown", "uncertain")
    await _reply(graph, "1")
    fas.decision_script = [DecisionOutcome(status, "retry_failed")]
    snap = await _reply(graph, retry_choice)
    assert snap.next == ("ask_user",)
    assert snap.values["ask"]["pending_decision"]["target"] == "bk1"
    assert len(fas.decision_keys) == 2
    assert len(set(fas.decision_keys)) == 1
    assert "не записан" not in snap.values["user_question"].casefold()
    assert [entry["decisions"][0]["target"] for entry in fas.decisions] == ["bk1", "bk1"]


async def test_a_first_attempt_proven_absent_allows_a_different_choice() -> None:
    fas = _fas()
    graph = _graph(fas, _ranker())
    await _ask(graph)
    fas.decision_outcome = DecisionOutcome("not_written", "connect_failed")
    await _reply(graph, "1")
    fas.decision_outcome = None
    snap = await _reply(graph, "2")
    assert [item["decisions"][0]["target"] for item in fas.decisions] == ["bk1", "bk2"]
    assert fas.decision_keys[0] != fas.decision_keys[1]
    assert snap.next == ()

async def test_a_different_choice_is_not_sent_when_the_unknown_attempt_was_recorded() -> None:
    fas = _fas()
    graph = _graph(fas, _ranker())
    await _ask(graph)
    fas.decision_outcome = DecisionOutcome("unknown", "down")
    await _reply(graph, "1")
    fas.decision_outcome = None
    snap = await _reply(graph, "2")
    assert [item["decisions"][0]["target"] for item in fas.decisions] == ["bk1", "bk1"]
    assert fas.decision_keys[0] == fas.decision_keys[1]
    assert snap.next == ()
    assert "новый не отправлен" in snap.values["draft"]


_OLDER = DecisionOutcome("unknown", "older_record", states=("older_unconfirmed",))


@pytest.mark.parametrize("reply", ["1", "2"])
async def test_an_older_journal_row_does_not_settle_the_unconfirmed_attempt(reply: str) -> None:
    fas = _fas()
    graph = _graph(fas, _ranker())
    await _ask(graph)
    fas.decision_outcome = DecisionOutcome("unknown", "down")
    await _reply(graph, "1")
    fas.decision_outcome = _OLDER
    snap = await _reply(graph, reply)
    assert fas.decision_keys[0] == fas.decision_keys[1]
    assert [item["decisions"][0]["target"] for item in fas.decisions] == ["bk1", "bk1"]
    assert snap.next == ("ask_user",)
    assert snap.values["ask"]["pending_decision"]["target"] == "bk1"
    assert "Не удалось проверить" in snap.values["user_question"]


async def test_a_conflict_on_the_saved_body_does_not_prove_the_previous_write() -> None:
    fas = _fas()
    graph = _graph(fas, _ranker())
    await _ask(graph)
    fas.decision_outcome = DecisionOutcome("unknown", "down")
    await _reply(graph, "1")
    fas.decision_error = FasError(409, "binding_conflict")
    snap = await _reply(graph, "2")
    assert [item["decisions"][0]["target"] for item in fas.decisions] == ["bk1"]
    assert snap.next == ("ask_user",)
    assert snap.values["ask"]["pending_decision"]["target"] == "bk1"
    assert "Новый выбор не отправлен" in snap.values["user_question"]

async def test_two_failed_answers_do_not_stack_the_reasons() -> None:
    fas = _fas()
    graph = _graph(fas, _ranker())
    first = await _ask(graph)
    fas.decision_outcome = DecisionOutcome("busy", "book_busy")
    await _reply(graph, "1")
    fas.decision_outcome = DecisionOutcome("not_written", "timeout")
    snap = await _reply(graph, "1")
    assert snap.values["user_question"] == (
        f"Выбор не записан. Ответьте ещё раз.\n\n{first.values['user_question']}"
    )
    assert len(set(fas.decision_keys)) == 1  # тот же выбор: ключ от содержания


async def test_a_kept_open_question_is_logged_without_the_text(
    caplog: pytest.LogCaptureFixture,
) -> None:
    fas = _fas()
    graph = _graph(fas, _ranker())
    await _ask(graph)
    fas.decision_outcome = DecisionOutcome("busy", "book_busy")
    with caplog.at_level(logging.INFO, logger="finance_context_agent.graph"):
        await _reply(graph, "cfads итого")
    lines = [r.getMessage() for r in caplog.records]
    assert "fas decision kept open job_id=job-1 question_id=q1 status=busy code=book_busy" in lines
    assert not any("итого" in line for line in lines)


async def test_a_binding_conflict_closes_the_pause_and_is_not_sent_again() -> None:
    fas = _fas()
    graph = _graph(fas, _ranker())
    await _ask(graph)
    fas.decision_error = FasError(409, "binding_conflict")
    snap = await _reply(graph, "1")
    assert snap.next == ()
    assert snap.values["ask"] == {}
    assert snap.values["draft"] == "Выбор для этой строки уже сделан."
    assert fas.decisions == []
    assert len(fas.ratio_calls) == 1


@pytest.mark.parametrize(
    ("error", "level"),
    [
        (FasError(400, "invalid_argument"), logging.ERROR),
        (FasError(400, "invalid_id"), logging.ERROR),
        (FasError(422, "idempotency_key_reused"), logging.ERROR),
        (FasError(404, "not_found"), logging.WARNING),
        (FasError(422, "unprocessable"), logging.WARNING),
    ],
    ids=["invalid_argument", "invalid_id", "key_reused", "not_found", "unprocessable"],
)
async def test_another_service_error_closes_the_pause_with_its_code(
    error: FasError, level: int, caplog: pytest.LogCaptureFixture
) -> None:
    fas = _fas()
    graph = _graph(fas, _ranker())
    await _ask(graph)
    fas.decision_error = error
    with caplog.at_level(logging.INFO, logger="finance_context_agent.graph"):
        snap = await _reply(graph, "1")
    assert snap.next == ()
    assert snap.values["ask"] == {}
    assert snap.values["draft"] == f"Сервис анализа отказал ({error.code})."
    refused = [r for r in caplog.records if r.getMessage().startswith("fas decision refused")]
    assert [r.levelno for r in refused] == [level]
    assert f"code={error.code}" in refused[0].getMessage()


async def test_a_refusal_without_a_code_has_no_empty_brackets() -> None:
    fas = _fas()
    graph = _graph(fas, _ranker())
    await _ask(graph)
    fas.decision_error = FasError(422, "")
    snap = await _reply(graph, "1")
    assert snap.values["draft"] == "Сервис анализа отказал."


@pytest.mark.parametrize(
    "error",
    [FasError(503, "unavailable", unavailable=True), FasPending(504, "deadline_exceeded")],
    ids=["unavailable", "pending"],
)
async def test_a_failed_recount_after_a_recorded_decision_closes_the_pause(
    error: FasError, caplog: pytest.LogCaptureFixture
) -> None:
    fas = _fas()
    ranker = _ranker().push("books", BOOKS).push_metric("dscr", DSCR, kind="other")
    model = _row_miss().push_text("Не понял.")
    graph = _graph(fas, ranker, model)
    await _ask(graph)
    fas.ratio_error_after_decision = error
    with caplog.at_level(logging.WARNING, logger="finance_context_agent.graph"):
        snap = await _reply(graph, "1")
    assert snap.next == ()
    assert snap.values["ask"] == {}
    assert snap.values["draft"] == (
        "Выбор записан. Пересчитать dscr не удалось — спросите о ней ещё раз."
    )
    assert snap.values["gaps"] == ["recompute_failed:dscr"]
    assert len(fas.decisions) == 1
    lines = [r.getMessage() for r in caplog.records]
    expected = f"fas recompute failed after decision job_id=job-1 metric=dscr code={error.code}"
    assert expected in lines
    # Повтор «1» после закрытой паузы — новый вопрос, а не второе решение.
    await _ask(graph, question="1")
    assert len(fas.decisions) == 1


async def test_a_missing_metric_card_after_a_decision_is_logged(
    caplog: pytest.LogCaptureFixture,
) -> None:
    fas = _fas()
    graph = _graph(fas, _ranker())
    await _ask(graph)

    async def metric(user: str, metric_id: str) -> dict[str, Any]:
        raise FasError(404, "not_found")

    fas.metric = metric  # type: ignore[method-assign]
    with caplog.at_level(logging.WARNING, logger="finance_context_agent.graph"):
        snap = await _reply(graph, "1")
    assert "| 2015 | 1.88 |" in snap.values["draft"]
    lines = [r.getMessage() for r in caplog.records]
    assert "metric card skipped metric=dscr status=404 code=not_found" in lines


async def test_the_recount_and_the_decision_get_their_own_keys() -> None:
    fas = _fas()
    graph = _graph(fas, _ranker())
    await _ask(graph)
    await _reply(graph, "1")
    keys = [call["key"] for call in fas.ratio_calls] + fas.decision_keys
    assert len(keys) == 3
    assert len(set(keys)) == 3
    assert all(len(key) == 64 for key in keys)


def test_the_action_key_depends_on_thread_book_message_count_and_action() -> None:
    config = _config()
    two = [{"role": "user", "content": "a"}, {"role": "assistant", "content": "b"}]
    three = [*two, {"role": "user", "content": "c"}]
    base = _action_key(config, two, "ratios:dscr", job_id=JOB)
    assert base == _action_key(config, [dict(m) for m in two], "ratios:dscr", job_id=JOB)
    assert base != _action_key(config, three, "ratios:dscr", job_id=JOB)
    assert base != _action_key(config, two, "ratios:icr", job_id=JOB)
    assert base != _action_key(config, two, "ratios:dscr", job_id="job-2")
    assert base != _action_key(_config(thread="other"), two, "ratios:dscr", job_id=JOB)
    assert len(base) == 64


def test_an_action_key_without_a_thread_is_logged_and_still_made(
    caplog: pytest.LogCaptureFixture,
) -> None:
    with caplog.at_level(logging.WARNING, logger="finance_context_agent.graph"):
        key = _action_key({"configurable": {}}, [], "ratios:dscr", job_id=JOB)
    assert len(key) == 64
    assert "action key without thread_id action=ratios:dscr" in [
        r.getMessage() for r in caplog.records
    ]


async def test_needs_confirm_from_the_service_is_an_error_in_the_log(
    caplog: pytest.LogCaptureFixture,
) -> None:
    fas = _fas()
    graph = _graph(fas, _ranker())
    await _ask(graph)
    fas.decision_outcome = DecisionOutcome("rejected", "unexpected_needs_confirm")
    with caplog.at_level(logging.WARNING, logger="finance_context_agent.graph"):
        await _reply(graph, "1")
    errors = [r for r in caplog.records if r.levelno == logging.ERROR]
    assert any("code=unexpected_needs_confirm" in r.getMessage() for r in errors)


# Владелец решений: первый, кто записал книгу в реестр.


def _two_users() -> MemoryBookRegistry:
    return MemoryBookRegistry(
        {owner_key("librechat", "alice"): [JOB], owner_key("librechat", "bob"): [JOB]}
    )


async def test_the_second_user_gets_the_question_as_text_after_the_owner_decided() -> None:
    fas = _fas()
    registry = _two_users()
    graph = _graph(fas, _ranker(), registry=registry)
    await _ask(graph, _config("alice"))
    await _reply(graph, "2", _config("alice"))
    assert len(fas.decisions) == 1
    # Сервис снова спрашивает про cfads: у него одна привязка на книгу.
    fas.analyses["dscr"] = _missing()
    ranker = FakeRanker().push("books", BOOKS).push_metric("dscr", DSCR)
    other = _graph(fas, ranker, registry=registry)
    snap = await _ask(other, _config("bob", "t-bob"))
    assert snap.next == ()
    assert snap.values["ask"] == {}
    draft = snap.values["draft"]
    assert "cfads" in draft
    assert "dscr" in draft
    assert "другой пользователь" in draft
    assert len(fas.decisions) == 1


async def test_the_second_user_gets_no_pause_and_no_decision(
    caplog: pytest.LogCaptureFixture,
) -> None:
    fas = _fas()
    graph = _graph(fas, _ranker(), registry=_two_users())
    with caplog.at_level(logging.INFO, logger="finance_context_agent.graph"):
        snap = await _ask(graph, _config("bob", "t-bob"))
    assert snap.next == ()
    assert snap.values["ask"] == {}
    assert snap.values["asked_questions"] == []
    assert "Разметку этой книги ведёт другой пользователь" in snap.values["draft"]
    assert snap.values["satisfactory"] is False
    assert snap.values["gaps"] == ["not_owner:dscr"]
    assert fas.decisions == []
    lines = [r.getMessage() for r in caplog.records]
    assert "fas ask skipped job_id=job-1 reason=not_owner" in lines


async def test_the_owner_of_a_book_without_one_becomes_the_first_asked() -> None:
    # Книга попала в реестр до правила о владельце: им становится тот, кто первым дошёл до вопроса.
    fas = _fas()
    registry = MemoryBookRegistry({owner_key("librechat", "alice"): [JOB]})
    registry._owners.clear()
    graph = _graph(fas, _ranker(), registry=registry)
    snap = await _ask(graph, _config("alice"))
    assert snap.next == ("ask_user",)
    assert await registry.claim_owner(JOB, owner_key("librechat", "bob")) == "librechat:alice"


async def test_a_user_who_lost_the_book_before_answering_sends_nothing(
    caplog: pytest.LogCaptureFixture,
) -> None:
    fas = _fas()
    registry = _two_users()
    graph = _graph(fas, _ranker(), registry=registry)
    await _ask(graph, _config("alice"))
    # Владельца сменили после того, как пауза открылась (книга закреплена за другим).
    registry._owners[JOB] = owner_key("librechat", "bob")
    with caplog.at_level(logging.INFO, logger="finance_context_agent.graph"):
        snap = await _reply(graph, "1", _config("alice"))
    assert fas.decisions == []
    assert snap.next == ()
    assert snap.values["ask"] == {}
    assert snap.values["draft"] == (
        "Разметку этой книги ведёт другой пользователь, ваш выбор не записан."
    )
    assert "fas decision skipped job_id=job-1 reason=not_owner" in [
        r.getMessage() for r in caplog.records
    ]


@pytest.mark.parametrize(
    "error",
    [
        FasError(503, "unavailable", unavailable=True),
        FasError(502, "bad_gateway", unavailable=True),
        FasError(409, "something_else"),
    ],
    ids=["503", "502", "409"],
)
async def test_an_error_that_is_not_a_proven_refusal_keeps_the_question_open(
    error: FasError,
) -> None:
    fas = _fas()
    graph = _graph(fas, _ranker())
    first = await _ask(graph)
    fas.decision_error = error
    snap = await _reply(graph, "1")
    assert snap.next == ("ask_user",)
    assert snap.values["user_question"] == (
        "Не удалось проверить, записан ли выбор.\n\n"
        f"{first.values['user_question']}"
    )
    assert snap.values["ask"]["question_id"] == "q1"
    fas.decision_error = None
    snap = await _reply(graph, "1")
    assert snap.next == ()
    assert len(fas.decisions) == 1


async def test_an_unknown_outcome_status_keeps_the_question_open(
    caplog: pytest.LogCaptureFixture,
) -> None:
    fas = _fas()
    graph = _graph(fas, _ranker())
    await _ask(graph)
    fas.decision_outcome = DecisionOutcome("brand_new")
    with caplog.at_level(logging.ERROR, logger="finance_context_agent.graph"):
        snap = await _reply(graph, "1")
    assert snap.next == ("ask_user",)
    assert snap.values["user_question"].startswith(
        "Не удалось записать выбор (brand_new). Ответьте ещё раз."
    )
    assert any("fas decision unknown outcome" in r.getMessage() for r in caplog.records)


@pytest.mark.parametrize("then", [None, "metric"])
@pytest.mark.parametrize(
    ("status", "gap", "text"),
    [
        ("apply_failed", "recompute_failed:dscr", "пересчёт книги завершился ошибкой"),
        ("recorded_pending", "recompute_pending:dscr", "пересчёта пока не подтверждено"),
    ],
)
async def test_a_recorded_decision_with_unconfirmed_application_closes_the_question(
    status: str, gap: str, text: str, then: str | None
) -> None:
    fas = _fas()
    if then:
        fas.add_metric("icr", "Коэффициент покрытия процентов")
        # Only the initial route is ranked. A recorded decision whose application
        # is unresolved must not start a second metric turn.
        ranker = FakeRanker().push("books", BOOKS).push_answers(
            {
                "kind": ("metric", {"metric": 0.90}),
                "then": (then, {then: 0.90}),
                "metric": ("dscr", {"dscr": 0.90}),
                "metric2": ("icr", {"icr": 0.90}),
            }
        )
        phrase = "Какой DSCR и какой ICR за 2015?"
    else:
        ranker = _ranker()
        phrase = QUESTION
    graph = _graph(fas, ranker, router=then is not None)
    paused = await _ask(graph, question=phrase)
    assert paused.next == ("ask_user",)
    expected_gaps = [gap]
    if then:
        assert paused.values["ask"]["then"] == then
        expected_gaps.append("then_unanswered:metric")
    fas.decision_outcome = DecisionOutcome(status)
    rank_calls, ratio_calls = len(ranker.calls), len(fas.ratio_calls)
    snap = await _reply(graph, "1")
    assert len(ranker.calls) == rank_calls
    assert len(fas.ratio_calls) == ratio_calls
    assert snap.next == ()
    assert snap.values["draft"].startswith("Выбор записан")
    assert text in snap.values["draft"]
    assert snap.values["gaps"] == expected_gaps
    assert snap.values["satisfactory"] is False
    assert len(fas.decisions) == 1


async def test_a_shape_the_service_rejects_after_a_recorded_decision_says_it_was_recorded() -> None:
    fas = _fas()
    graph = _graph(fas, _ranker())
    await _ask(graph)
    fas.ratio_error_after_decision = FasError(409, "unsupported_builder_shape")
    snap = await _reply(graph, "1")
    assert snap.next == ()
    assert snap.values["draft"].startswith("Выбор записан. ")
    assert "не принял её форму" in snap.values["draft"]
    assert snap.values["gaps"] == ["recompute_failed:dscr"]
    assert snap.values["satisfactory"] is False
    assert len(fas.decisions) == 1


async def test_a_metric_that_is_not_computed_after_a_decision_says_it_was_recorded() -> None:
    fas = _fas()
    fas.after_decision["dscr"] = {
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
    graph = _graph(fas, _ranker())
    await _ask(graph)
    snap = await _reply(graph, "1")
    assert snap.values["draft"] == "Выбор записан. dscr не посчитан: grain_unknown."
    assert snap.values["gaps"] == ["not_computed:dscr"]
    assert snap.next == ()


async def test_a_body_off_the_contract_after_a_decision_says_it_was_recorded(
    caplog: pytest.LogCaptureFixture,
) -> None:
    fas = _fas()
    fas.after_decision["dscr"] = {"analysis_id": "a2", "result_data": ["x"], "citations": []}
    graph = _graph(fas, _ranker())
    await _ask(graph)
    with caplog.at_level(logging.WARNING, logger="finance_context_agent.graph"):
        snap = await _reply(graph, "1")
    assert snap.values["draft"] == (
        "Выбор записан. Сервис анализа вернул ответ не по формату, посчитать dscr не удалось."
    )
    assert snap.values["gaps"] == ["recompute_failed:dscr"]
    assert snap.values["satisfactory"] is False
    assert snap.next == ()
    assert "metric bad response metric=dscr field=result_data" in [
        r.getMessage() for r in caplog.records
    ]
    assert "fas recompute failed after decision job_id=job-1 metric=dscr code=fas_bad_response" in [
        r.getMessage() for r in caplog.records
    ]


async def test_a_missing_concept_after_a_decision_names_it_in_the_gaps() -> None:
    fas = _fas()
    fas.after_decision["dscr"] = _missing()
    graph = _graph(fas, _ranker())
    await _ask(graph)
    fas.question_list = []
    snap = await _reply(graph, "1")
    assert snap.values["gaps"] == ["missing_input:cfads"]
    assert snap.values["draft"].startswith("Выбор записан. Чтобы посчитать dscr")


# --- Подписи с цифрами в ответах, которые пишет код: числами без источника они не считаются ---


async def test_a_period_label_after_a_decision_is_not_a_number_without_a_source() -> None:
    fas = _fas()
    later = _computed()
    later["result_data"]["ratios"][0]["period_id"] = "2016"
    later["citations"][0]["period_id"] = "2016"
    fas.after_decision["dscr"] = later
    graph = _graph(fas, _ranker())
    await _ask(graph)
    snap = await _reply(graph, "1")
    assert "Есть значения за: 2016." in snap.values["draft"]
    assert snap.values["gaps"] == ["period_absent:2015"]


async def test_a_concept_with_digits_in_a_service_question_is_not_a_number_without_a_source() -> (
    None
):
    fas = _fas()
    fas.question_list = [_question(subject="CFADS 2024")]
    fas.analyses["dscr"]["needs_input"] = [
        {"kind": "concept", "reason": "concept_unknown", "subject": "CFADS 2024"}
    ]
    graph = _graph(fas, _ranker(), registry=MemoryBookRegistry())
    snap = await _ask(graph)
    assert "«CFADS 2024»" in snap.values["draft"]
    assert snap.values["gaps"] == ["book_not_in_registry:dscr"]


async def test_the_second_user_text_with_a_label_with_digits_has_only_its_reason() -> None:
    fas = _fas()
    fas.question_list = [_question(subject="CFADS 2024")]
    fas.analyses["dscr"]["needs_input"] = [
        {"kind": "concept", "reason": "concept_unknown", "subject": "CFADS 2024"}
    ]
    registry = _two_users()
    graph = _graph(fas, _ranker(), registry=registry)
    await _ask(graph, _config("alice"))
    await _reply(graph, "2", _config("alice"))
    fas.analyses["dscr"] = {**_missing(), "needs_input": fas.analyses["dscr"]["needs_input"]}
    ranker = FakeRanker().push("books", BOOKS).push_metric("dscr", DSCR)
    snap = await _ask(_graph(fas, ranker, registry=registry), _config("bob", "t-bob"))
    assert "другой пользователь" in snap.values["draft"]
    assert snap.values["gaps"] == ["not_owner:dscr"]


@pytest.mark.parametrize(
    ("case", "gap"),
    [
        ("binding_conflict", "decision_refused:binding_conflict"),
        ("unprocessable", "decision_refused:unprocessable"),
        ("not_found", "decision_refused:not_found"),
        ("not_owner", "decision_refused:not_owner"),
        ("book_not_in_registry", "decision_refused:book_not_in_registry"),
        ("user_id_too_long", "decision_refused:user_id_too_long"),
    ],
)
async def test_a_refused_decision_is_never_satisfactory(case: str, gap: str) -> None:
    # Решение не записано, метрика не пересчитана: ход не дал спрошенное и называет причину.
    fas = _fas()
    registry = _two_users()
    graph = _graph(fas, _ranker(), registry=registry)
    config = _config("alice")
    await _ask(graph, config)
    if case == "binding_conflict":
        fas.decision_error = FasError(409, "binding_conflict")
    elif case in ("unprocessable", "not_found"):
        status = 422 if case == "unprocessable" else 404
        fas.decision_error = FasError(status, case)
    elif case == "not_owner":
        registry._owners[JOB] = owner_key("librechat", "bob")
    elif case == "book_not_in_registry":
        registry._used.clear()
    else:
        config = _config("x" * 200)
    snap = await _reply(graph, "1", config)
    assert snap.next == ()
    assert fas.decisions == []
    assert snap.values["gaps"] == [gap]
    assert snap.values["satisfactory"] is False


class _WireFas(FakeFas):
    """FakeFas, чей ``submit_decisions`` идёт через настоящий ``FasClient`` и скрипт ответов."""

    def __init__(self, handler: Any) -> None:
        super().__init__()
        self.posts: list[str] = []

        def routed(request: httpx.Request) -> httpx.Response:
            if request.method == "POST":
                self.posts.append(request.headers["idempotency-key"])
            return handler(request)

        http = httpx.AsyncClient(transport=httpx.MockTransport(routed))
        self.wire = RealFasClient("http://fas", client=http, wait=5.0)

    async def submit_decisions(self, user, job_id, decisions, *, key, retain_snapshot=None):
        outcome = await self.wire.submit_decisions(
            user, job_id, decisions, key=key, retain_snapshot=retain_snapshot,
        )
        self.decision_outcome = None if outcome.status == "accepted" else outcome
        return await super().submit_decisions(user, job_id, decisions, key=key)


@pytest.mark.parametrize("choices", [("2",), ("1", "2")])
async def test_chat_retry_preserves_original_decision_on_connection_failure(
    choices: tuple[str, ...],
) -> None:
    sent: list[tuple[str, dict[str, Any]]] = []

    def transport(request: httpx.Request) -> httpx.Response:
        if request.method == "GET":
            assert request.url.path.endswith("/decisions")
            return httpx.Response(200, json={"items": []})
        sent.append((request.headers["idempotency-key"], json.loads(request.content)))
        if len(sent) == 1:
            return httpx.Response(504, json={"code": "gateway_timeout", "retryable": False})
        raise httpx.ConnectError("unavailable", request=request)

    fas = _WireFas(transport)
    fas.add_metric("dscr", "Коэффициент покрытия обслуживания долга")
    fas.analyses["dscr"] = _missing()
    fas.question_list = [_question()]
    settings = Settings(_env_file=None, auth_disabled=True)
    registry = MemoryBookRegistry({owner_key("local", "local"): [JOB]})
    graph = build_graph(
        FakeParser(), ScriptedModel(), InMemorySaver(), settings,
        registry=registry, ranker=_ranker(), fas=fas,
    )
    app = create_app(
        settings, graph=graph, lock=MemoryThreadLock(), registry=registry, parser=FakeParser()
    )
    try:
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://agent") as client:
            for question in (QUESTION, "1", *choices):
                response = await client.post(
                    "/v1/chat/completions",
                    json={
                        "model": "finance-context-agent",
                        "messages": [{"role": "user", "content": question}],
                        "job_id": JOB,
                        "thread_id": "test-decision-retry",
                    },
                )
                assert response.status_code == 200
                assert response.json()["awaiting_user"] is True
    finally:
        await fas.wire.aclose()
    assert len(sent) == 1 + len(choices)
    assert all(request == sent[0] for request in sent)
    assert sent[0][1]["decisions"][0]["target"] == "bk1"


def _wire_fas(*, kind: bool, poll: list[dict[str, Any]]) -> _WireFas:
    polls = list(poll)

    def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if request.method == "POST":
            body: dict[str, Any] = {"id": "op-d", "status": "running"}
            if kind:
                body["kind"] = "book.decisions"
            return httpx.Response(202, json=body)
        if path.endswith("/decisions"):
            return httpx.Response(200, json={"items": [], "next_page_token": None})
        item = polls.pop(0) if len(polls) > 1 else polls[0]
        return httpx.Response(200, json={"id": "op-d", **item})

    fas = _WireFas(handler)
    fas.add_metric("dscr", "Коэффициент покрытия обслуживания долга")
    fas.analyses["dscr"] = _missing()
    fas.after_decision["dscr"] = _computed()
    fas.question_list = [_question()]
    return fas


_REJECTED = {"index": 0, "status": "rejected", "errors": [{"code": "supersede_required"}]}
_RECORD = {"stage": "decisions.apply", "recorded_state_seq": 1}


@pytest.mark.parametrize("kind", [True, False])
async def test_a_confirmed_record_closes_the_pause_without_a_second_post(kind: bool) -> None:
    # Подтверждённая запись и противоречивый результат: вопрос не открывается заново.
    fas = _wire_fas(
        kind=kind,
        poll=[
            {"kind": "book.decisions", "status": "running", "payload": _RECORD},
            {"kind": "book.decisions", "status": "succeeded", "result": {"results": [_REJECTED]}},
        ],
    )
    graph = _graph(fas, _ranker())
    await _ask(graph)
    ratio_calls = len(fas.ratio_calls)
    snap = await _reply(graph, "1")
    assert len(fas.posts) == 1
    assert snap.next == ()
    assert snap.values["draft"].startswith("Выбор записан")
    assert snap.values["gaps"] == ["recompute_pending:dscr"]
    assert snap.values["satisfactory"] is False
    assert len(fas.ratio_calls) == ratio_calls


async def test_a_decision_operation_without_kind_in_202_is_not_posted_again() -> None:
    fas = _wire_fas(
        kind=False,
        poll=[
            {
                "kind": "book.decisions",
                "status": "succeeded",
                "result": {"results": [{"index": 0, "status": "accepted", "errors": []}]},
            }
        ],
    )
    graph = _graph(fas, _ranker())
    await _ask(graph)
    snap = await _reply(graph, "1")
    assert len(fas.posts) == 1
    assert snap.next == ()
    assert snap.values["satisfactory"] is True


async def test_a_rejection_without_a_record_keeps_the_pause_open() -> None:
    fas = _wire_fas(
        kind=True,
        poll=[
            {"kind": "book.decisions", "status": "succeeded", "result": {"results": [_REJECTED]}},
        ],
    )
    graph = _graph(fas, _ranker())
    await _ask(graph)
    snap = await _reply(graph, "1")
    assert len(fas.posts) == 1
    assert snap.next == ("ask_user",)
    assert snap.values["ask"]["question_id"] == "q1"


async def test_the_same_choice_gets_the_same_key_in_a_new_chat_after_a_lost_pause() -> None:
    """Пауза и чекпоинт потеряны (другой чат), вопрос задан заново: тот же выбор, тот же ключ."""
    fas = _fas()
    for thread in ("t1", "t2"):
        graph = _graph(fas, _ranker())
        config = _config(thread=thread)
        await _ask(graph, config)
        fas.decision_outcome = DecisionOutcome("unknown", "down")
        await _reply(graph, "1", config)
    assert len(fas.decision_keys) == 2
    assert fas.decision_keys[0] == fas.decision_keys[1]


async def test_another_choice_after_a_lost_pause_reuses_the_unconfirmed_reservation() -> None:
    fas = _fas()
    registry = MemoryBookRegistry({owner_key("librechat", "alice"): [JOB]})
    graph = _graph(fas, _ranker(), registry=registry)
    await _ask(graph, _config(thread="t1"))
    fas.decision_outcome = DecisionOutcome("unknown", "down")
    await _reply(graph, "1", _config(thread="t1"))
    graph = _graph(fas, _ranker(), registry=registry)
    await _ask(graph, _config(thread="t2"))
    fas.decision_outcome = DecisionOutcome("not_written", "connect_failed")
    held = await _reply(graph, "2", _config(thread="t2"))
    assert [d["decisions"][0]["target"] for d in fas.decisions] == ["bk1", "bk1"]
    assert fas.decision_keys[0] == fas.decision_keys[1]
    assert held.next == ("ask_user",)
    fas.decision_outcome = None
    settled = await _reply(graph, "2", _config(thread="t2"))
    assert [d["decisions"][0]["target"] for d in fas.decisions] == ["bk1", "bk1", "bk1"]
    assert len(set(fas.decision_keys)) == 1
    assert settled.next == ()


async def test_an_expired_idempotency_window_does_not_send_a_new_or_old_write() -> None:
    fas = _fas()
    owner = owner_key("librechat", "alice")
    registry = MemoryBookRegistry({owner: [JOB]})
    graph = _graph(fas, _ranker(), registry=registry)
    await _ask(graph)
    scope = decision_scope(owner, JOB, "cfads")
    token = await registry.lock_decision(scope, ttl=30)
    assert token is not None
    old_body = {"kind": "concept.set", "target": "bk1", "value": "cfads", "question_id": "q1"}
    assert await registry.set_decision_attempt(scope, token, DecisionAttempt("old", old_body, 1))
    await registry.unlock_decision(scope, token)
    snap = await _reply(graph, "2")
    assert snap.next == ("ask_user",)
    assert snap.values["ask"]["pending_decision"] == old_body
    assert fas.decisions == []


@pytest.mark.parametrize("journal", ["recorded", "empty", "unavailable", "recovers"])
async def test_expired_decision_reconciles_without_a_post(journal: str) -> None:
    fas = _fas()
    owner = owner_key("librechat", "alice")
    registry = MemoryBookRegistry({owner: [JOB]})
    graph = _graph(fas, _ranker(), registry=registry)
    calls = []

    async def review(user, job_id, body, *, started_at, after_seq):
        calls.append((user, job_id, body, started_at, after_seq))
        if journal == "unavailable" or (journal == "recovers" and len(calls) == 1):
            raise FasError(503, "journal_unavailable")
        return journal == "recorded"

    fas.review_expired_decision = review
    await _ask(graph)
    scope = decision_scope(owner, JOB, "cfads")
    token = await registry.lock_decision(scope, ttl=30)
    assert token is not None
    body = {"kind": "concept.set", "target": "bk1", "value": "cfads", "question_id": "q1"}
    assert await registry.set_decision_attempt(scope, token, DecisionAttempt("expired", body, 1))
    await registry.unlock_decision(scope, token)
    result = await _reply(graph, "2")
    assert calls == [(owner, JOB, body, 1, None)]
    assert fas.decisions == []

    if journal == "recorded":
        assert result.next == ()
        assert await registry.decision_attempt(scope) is None
        assert "был записан" in result.values["draft"]
        return
    assert result.next == ("ask_user",)
    assert await registry.decision_attempt(scope) is not None
    result = await _reply(graph, "1")
    assert len(calls) == 2
    assert fas.decisions == []
    if journal == "recovers":
        assert result.next == ("ask_user",)
        assert await registry.decision_attempt(scope) is not None
        assert "снять блокировку без отправки" in result.values["user_question"]
        result = await _reply(graph, "1")
        assert len(calls) == 3
        assert fas.decisions == []
    if journal in {"empty", "recovers"}:
        assert result.next == ()
        assert await registry.decision_attempt(scope) is None
        assert "Ничего не отправлено" in result.values["draft"]
    else:
        assert result.next == ("ask_user",)
        assert await registry.decision_attempt(scope) is not None
        assert "Журнал недоступен" in result.values["user_question"]


async def test_another_chat_does_not_send_while_decision_scope_is_locked() -> None:
    fas = _fas()
    owner = owner_key("librechat", "alice")
    registry = MemoryBookRegistry({owner: [JOB]})
    graph = _graph(fas, _ranker(), registry=registry)
    await _ask(graph)
    scope = decision_scope(owner, JOB, "cfads")
    token = await registry.lock_decision(scope, ttl=30)
    assert token is not None
    try:
        snap = await _reply(graph, "2")
        assert snap.next == ("ask_user",)
        assert "Другая запись ещё проверяется" in snap.values["user_question"]
        assert fas.decisions == []
    finally:
        await registry.unlock_decision(scope, token)


def test_the_decision_key_depends_on_user_book_question_and_body_only() -> None:
    body = {"kind": "concept.set", "target": "bk1", "value": "cfads", "question_id": "q1"}
    base = _decision_key("alice", JOB, "q1", body)
    assert len(base) == 64
    assert base == _decision_key("alice", JOB, "q1", dict(reversed(list(body.items()))))
    assert base != _decision_key("bob", JOB, "q1", body)
    assert base != _decision_key("alice", "job-2", "q1", body)
    assert base != _decision_key("alice", JOB, "q2", body)
    assert base != _decision_key("alice", JOB, "q1", {**body, "target": "bk2"})
    assert base != _decision_key("alice", JOB, "q1", {**body, "value": "ebitda"})
    assert base != _decision_key("alice", JOB, "q1", {**body, "kind": "concept.absent"})


async def test_a_pause_in_the_old_format_repeats_the_body_with_its_own_key(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Пауза 06c6233 хранит ``pending_key``: повтор идёт с ним, а не с ключом от содержания."""
    fas = _fas()
    graph = _graph(fas, _ranker())
    config = _config()
    await _ask(graph, config)
    snap = await graph.aget_state(config)
    body = {"kind": "concept.set", "target": "bk1", "value": "cfads", "question_id": "q1"}
    old = {**snap.values["ask"], "pending_key": "legacy-key", "pending_decision": body}
    await graph.aupdate_state(config, {"ask": old})  # через сериализатор чекпоинта
    with caplog.at_level(logging.INFO, logger="finance_context_agent.graph"):
        done = await _reply(graph, "1", config)
    assert fas.decision_keys == ["legacy-key"]
    assert fas.decisions[0]["decisions"][0]["target"] == "bk1"
    assert "decision key legacy" in caplog.text
    assert done.next == ()
