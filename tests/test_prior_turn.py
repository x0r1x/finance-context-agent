"""Прошлый ход и список показателей у роутера (фаза 6б, шаги 3–4).

Книги и вопросы синтетические: не из tune3 и не из control3.
"""

from __future__ import annotations

import logging
from typing import Any

import pytest
from langgraph.checkpoint.memory import InMemorySaver
from pydantic import ValidationError

from finance_context_agent.clients.ranker import Margins
from finance_context_agent.graph import metrics_limit, prior_follows, route_question
from finance_context_agent.routing import prior_text
from finance_context_agent.settings import Settings
from finance_context_agent.turn import new_turn_input, run_config
from tests.fakes import FakeParser, FakeRanker, ScriptedModel, catalog_row, observation
from tests.test_router import (
    _UNSURE,
    BOOKS,
    JOB,
    _ask,
    _fas,
    _graph,
    _ranker,
    _reply,
    _traffic_parser,
)

_MARGINS = Margins.from_settings(Settings(_env_file=None))
_FLOORS = {
    "named_floor": Settings(_env_file=None).metric_named_floor,
    "ask_floor": Settings(_env_file=None).metric_ask_floor,
    "metrics_limit": metrics_limit(Settings(_env_file=None), 36),
}
_LIST = (
    "Показатели, которые считает сервис анализа: "
    "DSCR: Коэффициент покрытия обслуживания долга; ICR: Коэффициент покрытия процентов."
)


@pytest.fixture(autouse=True)
def _capture(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.INFO, logger="finance_context_agent")


def _infos(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [r.getMessage() for r in caplog.records if r.levelno == logging.INFO]


def _warnings(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [r.getMessage() for r in caplog.records if r.levelno >= logging.WARNING]


def _follow(p_yes: float | None) -> dict[str, tuple[str, dict[str, float]]]:
    """Ответ CLM на вопрос «продолжает ли»: клиент присылает вероятность выбранного варианта."""
    if p_yes is None:
        return {"follow": ("no", {"no": 0.9})}
    return {"follow": ("yes", {"yes": p_yes, "no": 1 - p_yes})}


def _follow_calls(ranker: FakeRanker) -> list[dict[str, Any]]:
    return [call for call in ranker.calls if "follow" in call.get("questions", {})]


def _route_calls(ranker: FakeRanker) -> list[dict[str, Any]]:
    return [call for call in ranker.calls if "kind" in call.get("questions", {})]


def _prior(kind: str, metric: str = "", row: str = "", question: str = "Q") -> dict[str, str]:
    return {"job_id": JOB, "question": question, "kind": kind, "metric": metric, "row": row}


DSCR_Q = "Какой DSCR за 2016?"
DSCR_PRIOR = _prior("metric", metric="dscr", question=DSCR_Q)


# --- тексты прошлого хода -----------------------------------------------------------------------


def test_the_prior_text_names_the_kind_when_asked() -> None:
    criteria = {"plcr": "PLCR: Покрытие жизни проекта. Второе предложение."}
    prior = _prior("metric", metric="plcr", row="Base rate", question="Какой PLCR?")
    assert prior_text(prior, criteria, with_kind=True) == (
        "Прошлый вопрос: «Какой PLCR?». "
        "Прошлый ответ: ответ был о показателе, показатель PLCR, строка «Base rate»."
    )


def test_the_prior_text_does_not_name_the_kind_for_the_router() -> None:
    criteria = {"plcr": "PLCR: Покрытие жизни проекта."}
    prior = _prior("metric", metric="plcr", question="Какой PLCR?")
    assert prior_text(prior, criteria, with_kind=False) == (
        "Прошлый вопрос: «Какой PLCR?». Речь шла о: показатель PLCR."
    )


def test_a_prior_text_without_details_is_the_question_only() -> None:
    assert prior_text(_prior("overview", question="Что в книге?"), {}, with_kind=False) == (
        "Прошлый вопрос: «Что в книге?»."
    )


def test_a_metric_missing_from_the_catalog_is_named_by_its_id() -> None:
    text = prior_text(_prior("metric", metric="lcr", question="Q"), {}, with_kind=False)
    assert text == "Прошлый вопрос: «Q». Речь шла о: показатель lcr."


# --- состояние роутера --------------------------------------------------------------------------


async def test_the_router_state_has_the_list_and_the_prior_turn() -> None:
    criteria = {"dscr": "DSCR: Коэффициент. Подробности.", "icr": "ICR: Покрытие процентов"}
    ranker = FakeRanker().push_route("metric", metric="dscr")
    prior = prior_text(DSCR_PRIOR, criteria, with_kind=False)
    definitions = {"dscr": "d", "icr": "i"}
    await route_question(
        ranker, "А ICR?", criteria, definitions, _MARGINS, prior=prior, **_FLOORS
    )
    assert ranker.calls[0]["state"] == (
        "Показатели, которые считает сервис анализа: DSCR: Коэффициент; ICR: Покрытие процентов.\n"
        f"Прошлый вопрос: «{DSCR_Q}». Речь шла о: показатель DSCR.\n"
        "Вопрос: А ICR?"
    )


async def test_a_long_metric_text_is_cut_to_eighty_characters_in_the_list() -> None:
    criteria = {"x": "X: " + "ж" * 200}
    ranker = FakeRanker().push_route("metric", metric="x")
    await route_question(ranker, "Q", criteria, {"x": "d"}, _MARGINS, **_FLOORS)
    line = ranker.calls[0]["state"].splitlines()[0]
    assert line == "Показатели, которые считает сервис анализа: " + ("X: " + "ж" * 200)[:80] + "."


async def test_without_a_catalog_the_state_has_no_list_line() -> None:
    ranker = FakeRanker().push_route("row")
    await route_question(
        ranker, "А повышенная?", {}, {}, _MARGINS, prior="Прошлый вопрос: «Q».", **_FLOORS
    )
    assert ranker.calls[0]["state"] == "Прошлый вопрос: «Q».\nВопрос: А повышенная?"


async def test_without_a_list_and_a_prior_the_state_is_the_question() -> None:
    ranker = FakeRanker().push_route("row")
    await route_question(ranker, "Что в книге?", {}, {}, _MARGINS, **_FLOORS)
    assert ranker.calls[0]["state"] == "Что в книге?"


# --- «продолжает ли» ----------------------------------------------------------------------------


CRITERIA = {"dscr": "DSCR: Коэффициент покрытия обслуживания долга"}


async def test_the_follow_question_names_the_kind_and_the_prior_goes_at_the_floor(
    caplog: pytest.LogCaptureFixture,
) -> None:
    ranker = FakeRanker().push_answers(_follow(0.2))
    got, outcome = await prior_follows(ranker, "А ICR?", [DSCR_PRIOR], CRITERIA, 0.2)
    assert outcome == "prior"
    assert got == f"Прошлый вопрос: «{DSCR_Q}». Речь шла о: показатель DSCR."
    call = ranker.calls[0]
    assert call["state"] == (
        f"Прошлый вопрос: «{DSCR_Q}». Прошлый ответ: ответ был о показателе, показатель DSCR."
        "\nВопрос: А ICR?"
    )
    assert call["questions"] == {
        "follow": {
            "yes": "Да: вопрос продолжает прошлый, без прошлого вопроса непонятно, о чём он.",
            "no": "Нет: вопрос понятен сам по себе, он о другом.",
        }
    }
    assert "router follow p_yes=0.200 floor=0.20 outcome=prior" in _infos(caplog)
    assert "А ICR" not in "\n".join(_infos(caplog))


async def test_below_the_floor_the_prior_does_not_go(caplog: pytest.LogCaptureFixture) -> None:
    ranker = FakeRanker().push_answers(_follow(0.19))
    assert await prior_follows(ranker, "А ICR?", [DSCR_PRIOR], CRITERIA, 0.2) == ("", "alone")
    assert "router follow p_yes=0.190 floor=0.20 outcome=alone" in _infos(caplog)


async def test_an_answer_without_yes_is_zero_and_the_prior_does_not_go(
    caplog: pytest.LogCaptureFixture,
) -> None:
    ranker = FakeRanker().push_answers(_follow(None))
    assert await prior_follows(ranker, "А ICR?", [DSCR_PRIOR], CRITERIA, 0.2) == ("", "alone")
    assert "router follow p_yes=0.000 floor=0.20 outcome=alone" in _infos(caplog)


async def test_a_failed_follow_question_is_a_warning_and_the_turn_goes_alone(
    caplog: pytest.LogCaptureFixture,
) -> None:
    ranker = FakeRanker().fail()
    assert await prior_follows(ranker, "А ICR?", [DSCR_PRIOR], CRITERIA, 0.2) == ("", "failed")
    assert any(
        line.startswith("router follow failed error=") and line.endswith("fallback=alone")
        for line in _warnings(caplog)
    )
    assert "А ICR" not in "\n".join(_warnings(caplog))


def test_the_follow_floor_is_a_setting(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("FOLLOW_FLOOR", raising=False)
    assert Settings(_env_file=None).follow_floor == 0.2
    assert Settings(_env_file=None, follow_floor="").follow_floor == 0.2
    assert Settings(_env_file=None, follow_floor=0.4).follow_floor == 0.4
    for bad in (-0.1, 1.5):
        with pytest.raises(ValidationError):
            Settings(_env_file=None, follow_floor=bad)


# --- запись и чтение прошлого хода в графе ------------------------------------------------------


def test_a_new_turn_does_not_reset_the_prior_turn() -> None:
    assert "prior_turns" not in new_turn_input("Вопрос", JOB)


async def test_the_prior_turn_is_written_after_a_metric_answer() -> None:
    ranker = _ranker("metric", metric="dscr")
    snap = await _ask(_graph(ranker, fas=_fas()), DSCR_Q)
    assert snap.values["prior_turns"] == [DSCR_PRIOR]


async def test_the_prior_turn_is_written_after_a_row_answer() -> None:
    ranker = _ranker("row")
    snap = await _ask(_graph(ranker, parser=_traffic_parser()), "Покажи Traffic Evolution")
    assert snap.values["prior_turns"] == [
        {
            "job_id": JOB,
            "question": "Покажи Traffic Evolution",
            "kind": "row",
            "metric": "",
            "row": "Traffic Evolution",
        }
    ]


async def test_a_path_answered_by_the_model_loop_writes_nothing() -> None:
    # Вид выбрал CLM до ответа, а ответил цикл модели: показателя и строки у ответа нет.
    for kind in ("books", "other"):
        ranker = _ranker(kind)
        graph = _graph(ranker, model=ScriptedModel().push_text("Ответ."))
        snap = await _ask(graph, "Что лежит?")
        assert snap.values["prior_turns"] == []


async def test_the_metric_menu_writes_the_metric_the_answer_was_about_not_the_leader() -> None:
    ranker = _ranker("metric", metric="dscr", metric_probabilities={"dscr": 0.40, "icr": 0.30})
    graph = _graph(ranker, fas=_fas())
    paused = await _ask(graph, "Какой показатель?")
    # Пауза ход не закончила: прошлого хода ещё нет.
    assert not paused.values.get("prior_turns")
    snap = await _reply(graph, "2")
    expected = _prior("metric", metric="icr", question="Какой показатель?")
    assert snap.values["prior_turns"] == [expected]


async def test_the_path_menu_writes_the_chosen_path_not_the_clm_leader() -> None:
    ranker = _ranker("metric", kind_probabilities=_UNSURE)
    graph = _graph(ranker, parser=_traffic_parser())
    await _ask(graph, "Покажи Traffic Evolution")
    snap = await _reply(graph, "2")
    assert snap.values["prior_turns"] == [
        {
            "job_id": JOB,
            "question": "Покажи Traffic Evolution",
            "kind": "row",
            "metric": "",
            "row": "Traffic Evolution",
        }
    ]


async def test_a_pause_keeps_the_prior_turn_of_the_last_answer() -> None:
    ranker = _ranker("metric", metric="dscr")
    ranker.push("books", BOOKS).push_answers(_follow(0.1))
    ranker.push_route("metric", metric="dscr", metric_probabilities={"dscr": 0.40, "icr": 0.30})
    graph = _graph(ranker, fas=_fas())
    await _ask(graph, DSCR_Q)
    paused = await _ask(graph, "Какой показатель?")
    assert paused.next == ("ask_user",)
    assert paused.values["prior_turns"] == [DSCR_PRIOR]


async def test_a_turn_without_a_router_path_keeps_the_prior_turn() -> None:
    saver = InMemorySaver()
    ranker = _ranker("metric", metric="dscr")
    fas = _fas()
    first = await _ask(_graph(ranker, fas=fas, saver=saver), DSCR_Q)
    assert first.values["prior_turns"] == [DSCR_PRIOR]
    # Тот же чат, роутер выключен: ответили правила по словам.
    rules = FakeRanker().push("books", BOOKS)
    model = ScriptedModel().push_text("Здравствуйте.")
    snap = await _ask(_graph(rules, model=model, fas=fas, saver=saver, router=False), "Привет")
    # Ход без пути роутера подтверждённый прошлый ход не стирает (§2, «контекст прошлых ходов»).
    assert snap.values["prior_turns"] == [DSCR_PRIOR]


async def test_a_failed_router_keeps_the_prior_turn() -> None:
    saver = InMemorySaver()
    ranker = _ranker("metric", metric="dscr")
    fas = _fas()
    await _ask(_graph(ranker, fas=fas, saver=saver), DSCR_Q)
    failing = FakeRanker().push("books", BOOKS).push_answers(_follow(0.9)).fail()
    model = ScriptedModel().push_text("Не знаю.")
    snap = await _ask(_graph(failing, model=model, fas=fas, saver=saver), "А ICR?")
    assert snap.values["prior_turns"] == [DSCR_PRIOR]


async def test_the_prior_turn_of_another_book_is_not_read(
    caplog: pytest.LogCaptureFixture,
) -> None:
    ranker = _ranker("metric", metric="icr")
    graph = _graph(ranker, fas=_fas())
    other = {**DSCR_PRIOR, "job_id": "job-other"}
    await graph.ainvoke(
        {**new_turn_input("А ICR?", JOB), "prior_turns": [other]},
        run_config("t"),
        durability="sync",
    )
    assert _follow_calls(ranker) == []
    assert "Прошлый вопрос" not in _route_calls(ranker)[0]["state"]
    assert "router prior skipped reason=other_book" in _infos(caplog)
    snap = await graph.aget_state(run_config("t"))
    # Ход ответил путём роутера: прошлым ходом стал он, а не чужая книга.
    assert snap.values["prior_turns"][-1]["job_id"] == JOB


async def test_without_a_prior_turn_there_is_no_follow_request() -> None:
    ranker = _ranker("metric", metric="dscr")
    await _ask(_graph(ranker, fas=_fas()), DSCR_Q)
    assert _follow_calls(ranker) == []
    assert _route_calls(ranker)[0]["state"] == f"{_LIST}\nВопрос: {DSCR_Q}"


async def test_prior_turns_of_two_chats_with_one_book_do_not_mix() -> None:
    saver = InMemorySaver()
    fas = _fas()
    ranker = FakeRanker().push("books", BOOKS).push_route("metric", metric="dscr")
    ranker.push("books", BOOKS).push_route("metric", metric="icr")
    graph = _graph(ranker, fas=fas, saver=saver)
    await _ask(graph, "Какой DSCR?", thread="alice")
    await _ask(graph, "Какой ICR?", thread="bob")
    alice = await graph.aget_state(run_config("alice"))
    bob = await graph.aget_state(run_config("bob"))
    assert alice.values["prior_turns"][-1]["metric"] == "dscr"
    assert bob.values["prior_turns"][-1]["metric"] == "icr"
    assert _follow_calls(ranker) == []


# --- сквозные сценарии в одном чате -------------------------------------------------------------


async def test_a_clarification_after_a_metric_answer_goes_to_the_new_metric(
    caplog: pytest.LogCaptureFixture,
) -> None:
    ranker = _ranker("metric", metric="dscr")
    ranker.push("books", BOOKS).push_answers(_follow(0.6))
    ranker.push_route("metric", metric="icr", metric_probabilities={"icr": 0.9})
    graph = _graph(ranker, fas=_fas())
    await _ask(graph, DSCR_Q)
    snap = await _ask(graph, "А ICR?")
    assert snap.values["draft"].startswith("icr\n\n| Период | Значение |")
    assert snap.values["prior_turns"] == [_prior("metric", metric="icr", question="А ICR?")]
    assert _follow_calls(ranker)[0]["state"] == (
        f"Прошлый вопрос: «{DSCR_Q}». Прошлый ответ: ответ был о показателе, показатель DSCR."
        "\nВопрос: А ICR?"
    )
    # Роутеру прошлый ход уходит без вида ответа: CLM копирует его в выбор пути.
    assert _route_calls(ranker)[-1]["state"] == (
        f"{_LIST}\nПрошлый вопрос: «{DSCR_Q}». Речь шла о: показатель DSCR."
        "\nВопрос: А ICR?"  # период идёт отдельно, исходный вопрос не изменяется
    )
    assert "| 2016 |" in snap.values["draft"]
    assert "router follow p_yes=0.600 floor=0.20 outcome=prior" in _infos(caplog)


async def test_a_why_after_a_metric_answer_goes_to_the_why_path_of_that_metric() -> None:
    from tests import test_why_metric as why

    fas = why._fas()
    ranker = FakeRanker().push("books", BOOKS).push_route("metric", metric=why.METRIC)
    ranker.push("books", BOOKS).push_answers(_follow(0.7))
    ranker.push_route("why", metric=why.METRIC)
    graph = why._graph(ranker, fas)
    config = run_config("t")
    await graph.ainvoke(
        new_turn_input(f"Какой {why.METRIC} в 2027?", why.JOB), config, durability="sync"
    )
    await graph.ainvoke(new_turn_input("почему он такой?", why.JOB), config, durability="sync")
    snap = await graph.aget_state(config)
    assert f"| Период | {why.METRIC} | Чистый долг | EBITDA |" in snap.values["draft"]
    prior = snap.values["prior_turns"][-1]
    assert (prior["kind"], prior["metric"]) == ("why", why.METRIC)
    assert "показатель NET_DEBT_EBITDA" in _route_calls(ranker)[-1]["state"]


def _rates_parser() -> FakeParser:
    parser = FakeParser()
    parser.rows[JOB] = [
        catalog_row("base", "Base rate"),
        catalog_row("incr", "Increased rate"),
    ]
    parser.axes = [{"id": "forecast", "periods": [{"period_key": "2015"}]}]
    parser.observations[(JOB, "base")] = [observation("base", "2015", "7", "B5", label="Base rate")]
    parser.observations[(JOB, "incr")] = [
        observation("incr", "2015", "9", "B6", label="Increased rate")
    ]
    return parser


async def test_a_row_clarification_is_found_by_meaning_with_the_prior_turn() -> None:
    ranker = _ranker("row")
    graph = _graph(ranker, parser=_rates_parser())
    first = await _ask(graph, "Покажи Base rate")
    assert first.values["prior_turns"][-1]["row"] == "Base rate"
    ranker.push("books", BOOKS).push_answers(_follow(0.5))
    ranker.push_route("row")
    ranker.push_answers({"row": ("Increased rate", {"Increased rate": 0.9})})
    ranker.push_answers({"verify": ("yes", {"yes": 0.9, "no": 0.1})})
    snap = await _ask(graph, "а повышенная?")
    assert len(ranker.subject_checks) == 1  # Новый ли предмет, решает CLM, а не код.
    assert "| 9 |" in snap.values["draft"] or "9" in snap.values["draft"]
    assert snap.values["prior_turns"][-1]["row"] == "Increased rate"
    meaning = [
        call
        for call in ranker.calls
        if any(name == "verify" or name.startswith("row") for name in call.get("questions", {}))
    ]
    shown = (
        "Прошлый вопрос: «Покажи Base rate». Речь шла о: строка «Base rate».\n"
        "Вопрос: а повышенная?"
    )
    # И выбор строки, и проверка видят прошлый ход, а не одну реплику.
    assert [call["state"] for call in meaning] == [shown, shown]


async def test_a_row_clarification_below_the_floor_asks_by_the_question_alone() -> None:
    ranker = _ranker("row")
    graph = _graph(ranker, parser=_rates_parser())
    await _ask(graph, "Покажи Base rate")
    ranker.push("books", BOOKS).push_answers(_follow(0.05)).push_route("row")
    ranker.push_answers({"row": ("Increased rate", {"Increased rate": 0.9})})
    ranker.push_answers({"verify": ("yes", {"yes": 0.9, "no": 0.1})})
    await _ask(graph, "а повышенная?")
    meaning = [call for call in ranker.calls if "row" in call.get("questions", {})]
    assert [call["state"] for call in meaning] == ["а повышенная?"]


# --- время -------------------------------------------------------------------------------------


def test_the_follow_request_is_counted_in_the_worst_case_of_a_turn() -> None:
    settings = Settings(_env_file=None, router_enabled=True, prior_turns=1)
    without = Settings(_env_file=None, router_enabled=True, prior_turns=0)
    assert settings.compare_books_worst(2) - without.compare_books_worst(2) == (
        settings.ranker_timeout_sec
    )
    assert settings.compare_books_worst(2, menu_reply=True) == without.compare_books_worst(
        2, menu_reply=True
    )



# --- глубина памяти: PRIOR_TURNS ---------------------------------------------------------------


def _graph_with(ranker: FakeRanker, turns: int):
    from langgraph.checkpoint.memory import InMemorySaver

    from finance_context_agent.clients.registry import MemoryBookRegistry, owner_key
    from finance_context_agent.graph import build_graph

    return build_graph(
        _traffic_parser(),
        ScriptedModel(),
        InMemorySaver(),
        Settings(_env_file=None, router_enabled=True, prior_turns=turns),
        registry=MemoryBookRegistry({owner_key("local", "local"): [JOB]}),
        ranker=ranker,
        fas=_fas(),
    )


def test_the_prior_turns_depth_is_a_setting(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("PRIOR_TURNS", raising=False)
    assert Settings(_env_file=None).prior_turns == 1
    assert Settings(_env_file=None, prior_turns="").prior_turns == 1
    assert Settings(_env_file=None, prior_turns=0).prior_turns == 0
    with pytest.raises(ValidationError):
        Settings(_env_file=None, prior_turns=-1)


async def test_two_prior_turns_go_in_order_and_the_third_pushes_out_the_first() -> None:
    ranker = _ranker("metric", metric="dscr")
    graph = _graph_with(ranker, 2)
    await _ask(graph, "Какой DSCR?")
    ranker.push("books", BOOKS).push_answers(_follow(0.6))
    ranker.push_route("metric", metric="icr", metric_probabilities={"icr": 0.9})
    await _ask(graph, "А ICR?")
    ranker.push("books", BOOKS).push_answers(_follow(0.6))
    ranker.push_route("metric", metric="dscr")
    snap = await _ask(graph, "А за 2016?")
    third = _follow_calls(ranker)[-1]["state"]
    assert third == (
        "Прошлый вопрос: «Какой DSCR?». Прошлый ответ: ответ был о показателе, показатель DSCR."
        "\nПрошлый вопрос: «А ICR?». Прошлый ответ: ответ был о показателе, показатель ICR."
        "\nВопрос: А за 2016?"
    )
    assert [p["question"] for p in snap.values["prior_turns"]] == ["А ICR?", "А за 2016?"]


async def test_zero_prior_turns_means_no_follow_request(caplog: pytest.LogCaptureFixture) -> None:
    ranker = _ranker("metric", metric="dscr")
    graph = _graph_with(ranker, 0)
    first = await _ask(graph, "Какой DSCR?")
    assert first.values["prior_turns"] == []
    ranker.push("books", BOOKS).push_route("metric", metric="icr")
    await _ask(graph, "А ICR?")
    assert _follow_calls(ranker) == []
    assert "router prior skipped reason=disabled" in _infos(caplog)


# --- правило записи, логи, испорченные записи, исход «продолжает ли» ----------------------------


async def _seeded(graph: Any, question: str, priors: list[Any], job: str | None = JOB) -> Any:
    await graph.ainvoke(
        {**new_turn_input(question, job), "prior_turns": priors},
        run_config("t"),
        durability="sync",
    )
    return await graph.aget_state(run_config("t"))


async def test_a_row_that_is_not_found_keeps_the_prior_turn(
    caplog: pytest.LogCaptureFixture,
) -> None:
    ranker = FakeRanker().push("books", BOOKS).push_answers(_follow(0.6)).push_route("row")
    model = ScriptedModel().push_text("перевод")
    graph = _graph(ranker, model=model, parser=_traffic_parser())
    snap = await _seeded(graph, "что-то странное", [DSCR_PRIOR])
    assert snap.values["draft"].startswith("Не понял, какую строку")
    assert snap.values["prior_turns"] == [DSCR_PRIOR]
    assert "router prior kept reason=no_answer count=1" in _infos(caplog)


async def test_a_dual_row_question_keeps_the_prior_turn() -> None:
    from tests.test_row_logs import _project_irr_parser

    ranker = FakeRanker().push("books", BOOKS).push_answers(_follow(0.6)).push_route("row")
    graph = _graph(ranker, parser=_project_irr_parser())
    snap = await _seeded(graph, "выведи из листа Ratios Project IRR", [DSCR_PRIOR])
    assert "лейбл Project IRR" in snap.values["user_question"]
    assert snap.values["prior_turns"] == [DSCR_PRIOR]


def test_an_answer_without_a_metric_step_or_a_row_is_no_prior_turn() -> None:
    from finance_context_agent.graph import _prior_turn

    assert _prior_turn("metric", {"steps": []}, job_id=JOB, question="Q") == {}
    steps = {"steps": [{"kind": "metric", "metric": "dscr"}]}
    assert _prior_turn("metric", steps, job_id=JOB, question="Q")["metric"] == "dscr"
    assert _prior_turn("row", {}, job_id=JOB, question="Q", row="Base")["row"] == "Base"


async def test_a_saved_prior_turn_is_logged(caplog: pytest.LogCaptureFixture) -> None:
    await _ask(_graph(_ranker("metric", metric="dscr"), fas=_fas()), DSCR_Q)
    lines = _infos(caplog)
    assert "router prior skipped reason=none" in lines
    assert "router prior saved kind=metric metric=dscr row=empty count=1" in lines


async def test_a_zero_depth_clears_with_a_reason(caplog: pytest.LogCaptureFixture) -> None:
    await _ask(_graph_with(_ranker("metric", metric="dscr"), 0), DSCR_Q)
    assert "router prior cleared reason=limit0" in _infos(caplog)


async def test_no_open_book_is_its_own_skip_reason(caplog: pytest.LogCaptureFixture) -> None:
    ranker = FakeRanker().push("books", BOOKS).push_route("other")
    graph = _graph(ranker, model=ScriptedModel().push_text("Здравствуйте."))
    await _seeded(graph, "Привет", [DSCR_PRIOR], job=None)
    assert "router prior skipped reason=no_book" in _infos(caplog)


async def test_another_book_dropped_at_write_is_logged(caplog: pytest.LogCaptureFixture) -> None:
    ranker = _ranker("metric", metric="dscr")
    other = {**DSCR_PRIOR, "job_id": "job-other"}
    snap = await _seeded(_graph(ranker, fas=_fas()), DSCR_Q, [other])
    assert [p["job_id"] for p in snap.values["prior_turns"]] == [JOB]
    assert "router prior cleared reason=other_book" in _infos(caplog)


async def test_malformed_saved_entries_are_dropped_with_a_warning(
    caplog: pytest.LogCaptureFixture,
) -> None:
    bad = [{**DSCR_PRIOR, "metric": ["dscr"]}, "строка", DSCR_PRIOR]
    ranker = FakeRanker().push("books", BOOKS).push_answers(_follow(0.6))
    ranker.push_route("metric", metric="dscr")
    snap = await _seeded(_graph(ranker, fas=_fas()), "А ICR?", bad)
    assert snap.values["draft"]
    assert "router prior skipped reason=malformed count=2" in _warnings(caplog)
    assert len(_follow_calls(ranker)) == 1
