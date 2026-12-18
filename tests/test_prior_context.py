"""Контекст прошлых ходов диалога и продолжение вопроса через него (docs/architecture.md §2).

Книги и подписи синтетические. Проверяется класс: продолжение заменяет ровно названную часть
(период, операцию, лист, предмет), не берёт неподтверждённое число, не переносит чужую книгу
и не стирается ходами без ответа.
"""

from __future__ import annotations

import logging
from typing import Any

import pytest

from finance_context_agent.prior_context import (
    base_context,
    carried_note,
    context_of,
    continue_question,
    next_context,
)
from finance_context_agent.turn import new_turn_input, run_config
from tests.fakes import FakeRanker, ScriptedModel
from tests.test_prior_turn import DSCR_PRIOR, DSCR_Q, _follow, _follow_calls, _route_calls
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


def _ctx(question: str = "Покажи Альфа за 2016", **extra: Any) -> dict[str, Any]:
    return {
        "job_id": JOB,
        "status": "confirmed",
        "question": question,
        "asked": question,
        "subjects": [{"kind": "row", "key": "Альфа"}],
        "periods": ["2016"],
        "operations": [],
        "sheets": [],
        "labels": [],
        "values": [],
        **extra,
    }


@pytest.fixture(autouse=True)
def _capture(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.INFO, logger="finance_context_agent")


def _lines(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [r.getMessage() for r in caplog.records]


# --- что заменяется ----------------------------------------------------------------------------


def test_a_named_period_replaces_the_period_and_keeps_the_subject(caplog) -> None:
    got = continue_question(_ctx(), "а за 2017?", labels=[], subject_named=False)
    assert got.replaced == ["period"]
    assert "Альфа" in got.question and "2017" in got.question and "2016" not in got.question
    assert "prior context replaced slot=period" in _lines(caplog)


def test_a_named_operation_replaces_the_operation_over_the_same_subject() -> None:
    got = continue_question(_ctx(), "а доля?", labels=[], subject_named=False)
    assert got.replaced == ["operation"]
    assert "Альфа" in got.question and "2016" in got.question and "доля" in got.question.casefold()


def test_a_named_sheet_replaces_the_sheet_only(caplog) -> None:
    ctx = _ctx("Покажи Альфа за 2016 на листе «Факт»", sheets=["Факт"])
    got = continue_question(ctx, "а на листе «План»?", labels=[], subject_named=False)
    assert got.replaced == ["sheet"]
    assert "«План»" in got.question and "«Факт»" not in got.question
    assert "Альфа" in got.question and "2016" in got.question
    assert "prior context replaced slot=sheet" in _lines(caplog)


def test_a_named_subject_replaces_the_subject_and_keeps_the_period(caplog) -> None:
    got = continue_question(_ctx(), "А Бета?", labels=["бета"], subject_named=True)
    assert got.replaced == ["subject"]
    assert got.question == "А Бета за 2016"
    assert "prior context replaced slot=subject" in _lines(caplog)


def test_a_word_that_may_be_another_subject_is_not_replaced_by_the_context() -> None:
    # «базовая» — не подпись целым словом, но и не период, операция или лист: вопрос идёт как есть.
    got = continue_question(_ctx(), "А базовая за 2015?", labels=[], subject_named=False)
    # Названы предмет и период: заменяются оба (правило «все названные слоты», §2).
    assert set(got.replaced) == {"subject", "period"}
    assert got.question.startswith("А базовая") and "2015" in got.question
    assert "Альфа" not in got.question


@pytest.mark.parametrize("asked", ["А?", "А ещё?", "А тогда?"])
def test_nothing_named_asks_for_clarification(asked: str) -> None:
    got = continue_question(_ctx(), asked, labels=[], subject_named=False)
    assert got.question == "" and got.clarify


@pytest.mark.parametrize(
    ("asked", "slots", "expected", "removed"),
    [
        ("А Бета?", {"subject"}, ["Бета", "доля", "2016", "Восток"], ["Альфа"]),
        ("А за 2018 на листе «Запад»?", {"period", "sheet"},
         ["Альфа", "доля", "2018", "Запад"], ["2016", "Восток"]),
        ("А Бета за 2018?", {"subject", "period"},
         ["Бета", "доля", "2018", "Восток"], ["Альфа", "2016"]),
    ],
)
def test_named_slots_are_replaced_independently(asked, slots, expected, removed) -> None:
    ctx = _ctx(
        "Доля Альфа от итога за 2016 на листе «Восток»",
        operations=["share"], sheets=["Восток"], labels=["Альфа"],
    )
    got = continue_question(ctx, asked, labels=["Бета"], subject_named="Бета" in asked)
    assert not got.clarify and set(got.replaced) == slots
    assert all(word in got.question.casefold() for word in map(str.casefold, expected))
    assert all(word not in got.question for word in removed)


def test_two_subjects_and_an_operation_without_a_subject_ask_about_exactly_these_two() -> None:
    ctx = _ctx(subjects=[{"kind": "row", "key": "Альфа"}, {"kind": "row", "key": "Бета"}])
    got = continue_question(ctx, "а доля?", labels=[], subject_named=False)
    assert "«Альфа»" in got.clarify and "«Бета»" in got.clarify and got.question == ""


def test_two_subjects_share_a_replaced_period() -> None:
    ctx = _ctx(subjects=[{"kind": "row", "key": "Альфа"}, {"kind": "row", "key": "Бета"}])
    got = continue_question(ctx, "а за 2018?", labels=[], subject_named=False)
    assert got.clarify == "" and "2018" in got.question


# --- что хранится ------------------------------------------------------------------------------


def _built(status: str = "confirmed", job: str = JOB, question: str = "Q") -> dict[str, Any]:
    return context_of(
        job_id=job,
        question=question,
        asked=question,
        plan=None,
        steps=[{"kind": "metric", "metric": "dscr"}] if status == "confirmed" else [],
        evidence=[],
        citations=[],
        satisfactory=status == "confirmed",
        labels=[],
    )


def test_an_open_turn_keeps_the_confirmed_result_next_to_it() -> None:
    first = next_context(None, _built("confirmed", question="Что с DSCR"))
    after = next_context(first, _built("open", question="А ICR за 2017"))
    assert after["confirmed"]["question"] == "Что с DSCR"
    assert after["open"]["question"] == "А ICR за 2017"
    assert after["open"]["values"] == []
    assert base_context(after, JOB)["question"] == "А ICR за 2017"


def test_a_confirmed_turn_closes_the_open_one() -> None:
    first = next_context(None, _built("open", question="Незаконченный"))
    after = next_context(first, _built("confirmed", question="Готовый"))
    assert "open" not in after and base_context(after, JOB)["question"] == "Готовый"


def test_an_empty_turn_does_not_erase_the_context_but_ages_it(caplog) -> None:
    first = next_context(None, _built("confirmed"))
    once = next_context(first, {})
    assert once["confirmed"]["question"] == "Q" and once["confirmed"]["idle"] == 1
    assert "prior context kept reason=empty" in _lines(caplog)
    assert base_context(once, JOB, max_idle=1) is not None
    twice = next_context(once, {})
    assert base_context(twice, JOB, max_idle=1) is None
    assert "prior context dropped reason=stale idle=2" in _lines(caplog)


def test_a_chat_turn_without_a_subject_builds_no_context() -> None:
    built = context_of(
        job_id=JOB, question="Привет", asked="Привет", plan=None, steps=[], evidence=[],
        citations=[], satisfactory=True, labels=[],
    )
    assert built == {}


def test_the_context_of_another_book_is_dropped(caplog) -> None:
    first = next_context(None, _built("confirmed", job="job-other"))
    assert base_context(first, JOB) is None
    assert "prior context dropped reason=other_book" in _lines(caplog)
    after = next_context(first, _built("confirmed"))
    assert after["confirmed"]["job_id"] == JOB


@pytest.mark.parametrize(
    "junk", [None, "", "text", 5, [], {"confirmed": "x"}, {"open": {"job_id": JOB}}]
)
def test_a_checkpoint_without_the_field_or_with_junk_reads_as_no_context(junk: Any) -> None:
    assert base_context(junk, JOB) is None
    assert next_context(junk, _built("confirmed"))["confirmed"]["job_id"] == JOB


def test_the_values_of_an_open_turn_are_never_kept() -> None:
    cell = {"row_key": "k", "period_id": "2016", "source": {"cell": "B2"}, "value": "5"}
    built = context_of(
        job_id=JOB, question="Q", asked="Q", plan=None,
        steps=[{"kind": "metric", "metric": "dscr"}], evidence=[cell],
        citations=[{"row_key": "k", "period_id": "2016", "cell": "B2"}], satisfactory=False,
        labels=[],
    )
    assert built["status"] == "open" and built["values"] == []


@pytest.mark.parametrize(("book", "sheet"), [("job-other", "Север"), (JOB, "Юг")])
def test_values_require_a_citation_from_the_same_book_sheet_and_cell(book, sheet) -> None:
    cell = _value("1", sheet="Север")
    evidence = [{**cell, "job_id": JOB}]
    evidence.append({**cell, "job_id": book, "sheet": sheet, "value": "99"})
    citations = [{"job_id": JOB, "sheet": "Север", "cell": "B1",
                  "row_key": "1", "period_id": "2025", "value": "10"}]
    built = context_of(
        job_id=JOB, question="Покажи Альфа", asked="Покажи Альфа", plan=None,
        steps=[], evidence=evidence, citations=citations, satisfactory=True, labels=[],
    )
    assert [item["value"] for item in built["values"]] == ["10"]


def test_cited_values_from_another_book_do_not_become_current_values() -> None:
    cell = {**_value("1", sheet="Север"), "job_id": "job-other"}
    citation = {**cell, "cell": "B1"}
    built = context_of(
        job_id=JOB, question="Покажи Альфа", asked="Покажи Альфа", plan=None,
        steps=[], evidence=[cell], citations=[citation], satisfactory=True, labels=[],
    )
    assert built == {}


# --- через граф --------------------------------------------------------------------------------


async def _seeded(
    graph: Any, question: str, context: Any, thread: str = "t", priors: Any = None
) -> Any:
    await graph.ainvoke(
        {
            **new_turn_input(question, JOB),
            "prior_turns": [DSCR_PRIOR] if priors is None else priors,
            "prior_context": context,
        },
        run_config(thread),
        durability="sync",
    )
    return await graph.aget_state(run_config(thread))


async def test_a_period_follow_up_goes_to_the_router_with_the_period_replaced() -> None:
    ranker = _ranker("metric", metric="dscr")
    graph = _graph(ranker, fas=_fas())
    await _ask(graph, DSCR_Q)
    ranker.push("books", BOOKS).push_answers(_follow(0.9))
    ranker.push_route("metric", metric="dscr")
    await _ask(graph, "А за 2017?")
    state = _route_calls(ranker)[-1]["state"]
    assert state.endswith("Вопрос: Какой DSCR за 2017") or "2017" in state.splitlines()[-1]
    assert "2016" not in state.splitlines()[-1]


async def test_a_menu_of_a_new_subject_becomes_the_base_of_the_next_continuation() -> None:
    # DSCR подтверждён, затем новый предмет (строка) дал меню пути и открытый ход; «А за 2017?»
    # продолжает последний предмет: и «продолжает ли», и достройка видят строку, не DSCR.
    ranker = _ranker("metric", metric="dscr")
    graph = _graph(ranker, fas=_fas(), parser=_traffic_parser())
    await _ask(graph, DSCR_Q)
    ranker.push("books", BOOKS).push_answers(_follow(0.05))
    ranker.push_route("metric", kind_probabilities=_UNSURE)
    paused = await _ask(graph, "Покажи Traffic Evolution")
    assert paused.next == ("ask_user",)
    ctx = paused.values["prior_context"]
    assert ctx["confirmed"]["question"] == DSCR_Q
    assert ctx["open"]["question"] == "Покажи Traffic Evolution" and ctx["open"]["values"] == []
    # Свой год в ответе на меню — новый вопрос без CLM (``own_period``).
    ranker.push("books", BOOKS).push_answers(_follow(0.9)).push_route("row")
    snap = await _reply(graph, "А за 2017?")
    follow_state = _follow_calls(ranker)[-1]["state"]
    assert "Traffic Evolution" in follow_state and "DSCR" not in follow_state
    assert _route_calls(ranker)[-1]["state"].splitlines()[-1] == (
        "Вопрос: Покажи Traffic Evolution за 2017"
    )
    assert snap.values["prior_context"]["confirmed"]["status"] == "confirmed"


async def test_two_subjects_in_the_last_turn_get_a_clarification_of_those_two() -> None:
    ranker = FakeRanker().push("books", BOOKS).push_answers(_follow(0.9))
    graph = _graph(ranker, fas=_fas())
    ctx = {
        "confirmed": _ctx(
            "Покажи DSCR и ICR за 2016",
            subjects=[{"kind": "metric", "key": "dscr"}, {"kind": "metric", "key": "icr"}],
        )
    }
    snap = await _seeded(graph, "а доля?", ctx)
    assert "«dscr»" in snap.values["draft"] or "DSCR" in snap.values["draft"]
    assert "ICR" in snap.values["draft"].upper()
    assert snap.values["gaps"] == ["part_slot_ambiguous:prior_context"]
    assert _route_calls(ranker) == []


async def test_a_context_of_another_book_is_not_used() -> None:
    ranker = _ranker("metric", metric="icr")
    graph = _graph(ranker, fas=_fas())
    other = {"confirmed": {**_ctx(), "job_id": "job-other"}}
    snap = await _seeded(graph, "А ICR?", other, priors=[{**DSCR_PRIOR, "job_id": "job-other"}])
    assert _follow_calls(ranker) == []
    assert snap.values["prior_context"]["confirmed"]["job_id"] == JOB


@pytest.mark.parametrize("discarded", [
    {"idle": 9}, {"job_id": "job-other"},
])
async def test_a_discarded_context_cannot_reenter_through_router_history(
    discarded, monkeypatch,
) -> None:
    follow_questions = []

    async def accept_follow(_ranker, _question, priors, _criteria, _floor):
        follow_questions.extend(prior["question"] for prior in priors)
        return "Прошлый ход", "prior"

    monkeypatch.setattr("finance_context_agent.graph.prior_follows", accept_follow)
    ranker = _ranker("metric", metric="icr")
    graph = _graph(ranker, fas=_fas())
    await _seeded(graph, "Покажи ICR", {"confirmed": _ctx(**discarded)})
    assert follow_questions == []
    assert DSCR_Q not in _route_calls(ranker)[-1]["state"]


@pytest.mark.parametrize("asked", ["А?", "А ещё?"])
async def test_empty_followup_does_not_call_router(asked) -> None:
    ranker = FakeRanker().push("books", BOOKS).push_answers(_follow(0.9))
    graph = _graph(ranker, model=ScriptedModel().push_text("Обычный ответ."), fas=_fas())
    snap = await _seeded(graph, asked, {"confirmed": _ctx()})
    assert not _route_calls(ranker)
    assert snap.values["gaps"] == ["part_slot_ambiguous:prior_context"]


async def test_a_greeting_between_turns_keeps_the_confirmed_context() -> None:
    ranker = _ranker("metric", metric="dscr")
    saver_graph = _graph(ranker, fas=_fas())
    first = await _ask(saver_graph, DSCR_Q)
    context = first.values["prior_context"]
    assert context["confirmed"]["question"] == DSCR_Q
    quiet = FakeRanker().push("books", BOOKS).push_answers(_follow(None))
    quiet.push_route("other")
    graph = _graph(quiet, model=ScriptedModel().push_text("Здравствуйте."), fas=_fas())
    snap = await _seeded(graph, "Привет", context, thread="u")
    assert snap.values["prior_context"]["confirmed"]["question"] == DSCR_Q


async def test_two_chats_with_one_book_do_not_share_the_context() -> None:
    ranker = _ranker("metric", metric="dscr")
    graph = _graph(ranker, fas=_fas())
    await _ask(graph, DSCR_Q, thread="alice")
    snap = await graph.aget_state(run_config("bob"))
    assert not snap.values.get("prior_context")


async def test_a_new_turn_does_not_reset_the_context() -> None:
    assert "prior_context" not in new_turn_input("Вопрос", JOB)


async def test_an_unconfirmed_context_gives_no_numbers_to_an_operation() -> None:
    from finance_context_agent.prior_context import operation_over_confirmed

    ctx = _ctx("Прогноз?", status="open", values=[{"label": "x"}, {"label": "y"}])
    got = await operation_over_confirmed(
        "насколько он ниже бюджета", ctx, job_id=JOB, prior_user="Прогноз?"
    )
    assert got is None


# --- порядковое числительное без существительного -----------------------------------------------


def test_a_bare_ordinal_replaces_the_quarter_of_the_same_year() -> None:
    ctx = _ctx("Покажи Альфа за Q2 2026", periods=["q2 2026"])
    got = continue_question(ctx, "а в четвёртом?", labels=[], subject_named=False)
    assert got.replaced == ["period"] and got.clarify == ""
    assert "q4 2026" in got.question.casefold() and "q2" not in got.question.casefold()


def test_a_bare_ordinal_replaces_the_half_of_the_same_year() -> None:
    ctx = _ctx("Покажи Альфа за H1 2026", periods=["h1 2026"])
    got = continue_question(ctx, "а во втором?", labels=[], subject_named=False)
    assert "h2 2026" in got.question.casefold()


def test_an_ordinal_that_does_not_fit_the_granularity_asks_instead_of_guessing() -> None:
    ctx = _ctx("Покажи Альфа за H1 2026", periods=["h1 2026"])
    got = continue_question(ctx, "а в четвёртом?", labels=[], subject_named=False)
    assert got.question == "" and "h1 2026" in got.clarify.casefold()


@pytest.mark.parametrize("periods", [["2026"], []])
def test_an_ordinal_after_a_yearly_or_unnamed_period_asks(periods: list[str]) -> None:
    got = continue_question(_ctx(periods=periods), "а в третьем?", labels=[], subject_named=False)
    assert got.question == "" and got.clarify


def test_the_unit_word_decides_the_unit_and_the_year_comes_from_the_last_turn() -> None:
    got = continue_question(_ctx(), "а в третьем квартале?", labels=[], subject_named=False)
    assert "q3 2016" in got.question.casefold()


def test_an_ordinal_inside_a_longer_question_is_not_a_period() -> None:
    ctx = _ctx("Покажи Альфа за Q2 2026", periods=["q2 2026"])
    got = continue_question(ctx, "Покажи третий лист", labels=[], subject_named=False)
    assert "q3" not in got.question.casefold()


async def test_an_ordinal_without_a_continuation_goes_to_the_router_as_it_is() -> None:
    ranker = _ranker("metric", metric="dscr")
    graph = _graph(ranker, model=ScriptedModel().push_text("Не понял."), fas=_fas())
    await _ask(graph, "Какой DSCR за Q2 2016?")
    ranker.push("books", BOOKS).push_answers(_follow(0.05)).push_route("other")
    await _ask(graph, "А в четвёртом?")
    assert _route_calls(ranker)[-1]["state"].splitlines()[-1] == "Вопрос: А в четвёртом?"


async def test_an_ordinal_with_a_continuation_replaces_the_quarter() -> None:
    ranker = _ranker("metric", metric="dscr")
    graph = _graph(ranker, fas=_fas())
    await _ask(graph, "Какой DSCR за Q2 2016?")
    ranker.push("books", BOOKS).push_answers(_follow(0.9)).push_route("metric", metric="dscr")
    await _ask(graph, "А в четвёртом?")
    last = _route_calls(ranker)[-1]["state"].splitlines()[-1].casefold()
    assert "q4 2016" in last and "q2" not in last


# --- достроенный вопрос доходит до меню показателя -----------------------------------------------


async def test_the_metric_menu_after_a_continuation_answers_the_built_question() -> None:
    ranker = _ranker("metric", metric="dscr")
    graph = _graph(ranker, fas=_fas())
    await _ask(graph, DSCR_Q)
    ranker.push("books", BOOKS).push_answers(_follow(0.9))
    ranker.push_route("metric", metric="dscr", metric_probabilities={"dscr": 0.40, "icr": 0.30})
    paused = await _ask(graph, "А за 2017?")
    assert paused.next == ("ask_user",)
    assert "2017" in paused.values["plan"]["question"]
    snap = await _reply(graph, "1")
    assert "2017" in snap.values["draft"]


# --- замена периода: заменить или спросить, но не склеивать -------------------------------------


@pytest.mark.parametrize(
    ("base", "new", "expected"),
    [
        ("Покажи Альфа за 2016", ["2017"], "Покажи Альфа за 2017"),
        ("Покажи Альфа за 2016 и 2017", ["2018"], "Покажи Альфа за 2018"),
        ("Покажи Альфа с 2015 по 2017 год?", ["2020"], "Покажи Альфа за 2020"),
        ("Покажи Альфа в 2016 году", ["q3 2017"], "Покажи Альфа за q3 2017"),
        ("Покажи Альфа", ["2017"], "Покажи Альфа за 2017"),
        ("Покажи Альфа за 2016", ["2017", "2018"], "Покажи Альфа за 2017 и 2018"),
        ("Покажи Альфа за первый год", ["2018"], "Покажи Альфа за 2018"),
        ("Покажи Альфа за второй год на листе «Юг»", ["2018"],
         "Покажи Альфа на листе «Юг» за 2018"),
    ],
)
def test_the_period_is_rebuilt_without_a_dangling_preposition(
    base: str, new: list[str], expected: str
) -> None:
    from finance_context_agent.prior_context import with_period

    assert with_period(base, new) == expected


@pytest.mark.parametrize(
    "asked", ["а за январь?", "а за прошлый год?", "а за квартал?", "а за следующий месяц?"]
)
def test_a_period_word_the_parser_does_not_know_asks_and_never_glues(asked: str) -> None:
    got = continue_question(_ctx(), asked, labels=[], subject_named=False)
    assert got.question == "" and got.clarify
    assert got.gaps == ["period_form_unrecognized"]


@pytest.mark.parametrize(
    "periods", [["q1 2025", "q2 2026"], ["q1 2026", "h1 2026"], ["h1 2025", "h2 2026"]]
)
def test_an_ordinal_after_periods_of_different_years_or_kinds_asks_which(
    periods: list[str],
) -> None:
    ctx = _ctx("Покажи Альфа за " + " и ".join(periods), periods=periods)
    got = continue_question(ctx, "а в третьем?", labels=[], subject_named=False)
    assert got.question == "" and got.clarify and got.gaps == ["period_form_unrecognized"]


def test_an_ordinal_with_the_year_word_is_not_a_quarter() -> None:
    ctx = _ctx("Покажи Альфа за Q2 2026", periods=["q2 2026"])
    got = continue_question(ctx, "а за четвёртый год?", labels=[], subject_named=False)
    assert "q4" not in got.question.casefold()
    assert got.question == "Покажи Альфа за четвёртый год"


@pytest.mark.parametrize(
    ("ctx_periods", "asked", "expected"),
    [
        (["q2 2026"], "а в третьем квартале?", "Покажи Альфа за q3 2026"),
        (["2026"], "а в первом полугодии?", "Покажи Альфа за h1 2026"),
        (["h1 2026"], "а во втором?", "Покажи Альфа за h2 2026"),
    ],
)
def test_the_unit_decides_the_ordinal_and_the_year_comes_from_the_last_turn(
    ctx_periods: list[str], asked: str, expected: str
) -> None:
    ctx = _ctx("Покажи Альфа", periods=ctx_periods)
    got = continue_question(ctx, asked, labels=[], subject_named=False)
    assert got.question == expected


def test_a_month_ordinal_is_never_guessed() -> None:
    ctx = _ctx("Покажи Альфа за Q2 2026", periods=["q2 2026"])
    got = continue_question(ctx, "а в третьем месяце?", labels=[], subject_named=False)
    assert got.question == "" and got.clarify


@pytest.mark.parametrize("period", ["Q2'25", "2Q25", "2025-Q2"])
def test_a_bare_ordinal_uses_canonical_granularity(period) -> None:
    ctx = _ctx(f"Покажи Альфа за {period}", periods=[period])
    got = continue_question(ctx, "А в третьем?", labels=[], subject_named=False)
    assert got.question == "Покажи Альфа за q3 2025"


@pytest.mark.parametrize(("periods", "expected"), [
    (["2016"], "Покажи Альфа за q2 2016"),
    (["2016", "2017"], ""),
    (["q1 2016", "q3 2016"], "Покажи Альфа за q2 2016"),
])
def test_quarter_without_a_year_uses_one_inherited_year_or_asks(periods, expected) -> None:
    ctx = _ctx("Покажи Альфа за " + " и ".join(periods), periods=periods)
    got = continue_question(ctx, "А за Q2?", labels=[], subject_named=False)
    assert got.question == expected
    assert bool(got.clarify) == (not expected)


# --- журнал отказов операции над значениями -----------------------------------------------------


def _value(row: str, period: str = "2025", value: str = "10", sheet: str = "План") -> dict:
    return {
        "row_key": row, "sheet": sheet, "label": "Выручка", "period_id": period, "value": value,
        "value_status": "cached", "unit": {"currency": "USD", "scale": "k", "kind": "money"},
        "source": {"cell": f"B{row}", "sheet": sheet},
    }


@pytest.mark.parametrize(
    ("reason", "ctx", "question", "prior_user"),
    [
        ("no_context", None, "а доля?", "Q"),
        ("not_confirmed", _ctx(status="open"), "а доля?", "Q"),
        ("other_book", {**_ctx(), "job_id": "x"}, "а доля?", "Q"),
        ("not_last_turn", _ctx(), "а доля?", "другой вопрос"),
        ("no_values", _ctx(), "а доля?", "Покажи Альфа за 2016"),
        ("not_only_operation", _ctx(values=[_value("1")]), "а за 2024?", "Покажи Альфа за 2016"),
        (
            "unconfirmed",
            _ctx(values=[{**_value("1"), "value": "5%"}]),
            "а в процентах?",
            "Покажи Альфа за 2016",
        ),
    ],
)
async def test_every_refusal_of_the_values_operation_has_its_own_log_reason(
    reason: str, ctx: Any, question: str, prior_user: str, caplog
) -> None:
    from finance_context_agent.prior_context import operation_over_confirmed

    got = await operation_over_confirmed(
        question, ctx, job_id=JOB, prior_user=prior_user
    )
    assert got is None
    lines = [line for line in _lines(caplog) if line.startswith("prior context values skipped")]
    assert lines == [f"prior context values skipped reason={reason}"]


@pytest.mark.parametrize("count", [3, 4, 5])
async def test_a_share_over_any_number_of_confirmed_values_asks_for_the_roles(count: int) -> None:
    from finance_context_agent.prior_context import operation_over_confirmed

    values = [_value(str(i), sheet=f"Лист {i}") for i in range(1, count + 1)]
    got = await operation_over_confirmed(
        "а доля?", _ctx(values=values), job_id=JOB, prior_user="Покажи Альфа за 2016"
    )
    assert got is not None
    assert "operation_base_unclear" in got.gaps
    assert got.text.count("«") == count + 1


# --- слоты, взятые из прошлого хода, названы в ответе --------------------------------------------

_SLOT_FORMS = {
    "period": (" за 2018", "2018"),
    "operation": (" в процентах доля", "доля"),
    "sheet": (" на листе «План»", "«План»"),
}


def _full_ctx() -> dict[str, Any]:
    question = "Покажи Альфа за 2016 доля на листе «Факт»"
    return _ctx(question, operations=["share"], sheets=["Факт"])


@pytest.mark.parametrize("named", [(), ("period",), ("operation",), ("sheet",),
                                   ("period", "operation"), ("period", "sheet"),
                                   ("operation", "sheet"), ("period", "operation", "sheet")])
def test_a_new_subject_carries_exactly_the_slots_it_did_not_name(named) -> None:
    asked = "А Бета" + "".join(_SLOT_FORMS[slot][0] for slot in named) + "?"
    got = continue_question(_full_ctx(), asked, labels=["бета"], subject_named=True)
    expected = {
        "period": ["2016"], "operation": ["доля"], "sheet": ["Факт"],
    }
    for slot in named:
        expected.pop(slot)
    assert got.carried == expected, got
    note = carried_note(got.carried)
    assert note.count("\n") + 1 == len(expected) if expected else note == ""
    assert "Период взят из прошлого вопроса: 2016." in note or "period" in named
    assert "Операция взята из прошлого вопроса: доля." in note or "operation" in named
    assert "Лист взят из прошлого вопроса: «Факт»." in note or "sheet" in named


@pytest.mark.parametrize("named", [("period",), ("operation",), ("sheet",)])
def test_a_slot_continuation_carries_the_subject_and_the_slots_it_kept(named) -> None:
    asked = "А" + _SLOT_FORMS[named[0]][0] + "?"
    got = continue_question(_full_ctx(), asked, labels=[], subject_named=False)
    assert got.replaced == list(named)
    assert "subject" in got.carried and got.carried["subject"] == ["Альфа"]
    assert named[0] not in got.carried
    assert len(got.carried) == 3


def test_a_context_without_slots_carries_nothing_to_name() -> None:
    ctx = _ctx("Покажи Альфа", periods=[])
    got = continue_question(ctx, "А Бета?", labels=["бета"], subject_named=True)
    assert got.carried == {}
    assert carried_note(got.carried) == ""


def test_a_note_never_speaks_about_an_unknown_slot(caplog) -> None:
    assert carried_note({"book": ["x"], "period": []}) == ""
    assert "prior context carried note skipped slot=book" in _lines(caplog)


async def test_a_denied_continuation_carries_and_names_nothing() -> None:
    ranker = _ranker("metric", metric="dscr")
    graph = _graph(ranker, model=ScriptedModel().push_text("Обычный ответ."), fas=_fas())
    await _ask(graph, DSCR_Q)
    ranker.push("books", BOOKS).push_answers(_follow(0.05)).push_route("other")
    snap = await _ask(graph, "А за 2017?")
    assert "из прошлого вопроса" not in snap.values["draft"]
    assert "carried" not in snap.values["plan"]


async def test_an_accepted_continuation_names_the_carried_subject_in_the_answer() -> None:
    ranker = _ranker("metric", metric="dscr")
    graph = _graph(ranker, fas=_fas())
    await _ask(graph, DSCR_Q)
    ranker.push("books", BOOKS).push_answers(_follow(0.9))
    ranker.push_route("metric", metric="dscr")
    snap = await _ask(graph, "А за 2017?")
    assert "Предмет взят из прошлого вопроса" in snap.values["draft"], snap.values["draft"]
    assert snap.values["plan"]["carried"]["subject"]


@pytest.mark.parametrize(
    ("old", "question", "period"),
    [
        ("q2 2026", "А Маржа в третьем квартале?", "q3 2026"),
        ("q4 2025", "А Маржа в первом квартале?", "q1 2025"),
        ("h2 2026", "А Маржа в первом полугодии?", "h1 2026"),
        ("2026", "А Маржа во втором квартале?", "q2 2026"),
    ],
)
def test_an_ordinal_quarter_without_a_year_takes_the_year_of_the_prior_period(
    old, question, period
):
    from finance_context_agent.prior_context import carried_note, continue_question

    ctx = _ctx("Покажи Сальдо за прошлый период", periods=[old], sheets=[],
               subjects=[{"kind": "row", "key": "Сальдо"}])
    got = continue_question(ctx, question, labels=["Сальдо", "Маржа"], subject_named=True)
    assert not got.gaps and period in got.question.casefold(), got
    assert "Год периода взят из прошлого вопроса" in carried_note(got.carried)


def test_an_ordinal_quarter_with_two_prior_years_asks_for_the_year():
    from finance_context_agent.prior_context import continue_question

    ctx = _ctx("Покажи Сальдо", periods=["2025", "2026"], sheets=[],
               subjects=[{"kind": "row", "key": "Сальдо"}])
    got = continue_question(ctx, "А Маржа в третьем квартале?", labels=["Сальдо", "Маржа"],
                            subject_named=True)
    assert got.clarify and got.gaps


def test_an_ordinal_quarter_logs_the_borrowed_year_and_the_ambiguous_one(caplog):
    from finance_context_agent.prior_context import continue_question

    with caplog.at_level("INFO", logger="finance_context_agent"):
        one = _ctx("Покажи Сальдо", periods=["2026"], sheets=[],
                   subjects=[{"kind": "row", "key": "Сальдо"}])
        continue_question(one, "А Маржа в третьем квартале?", labels=["Сальдо", "Маржа"],
                          subject_named=True)
        two = _ctx("Покажи Сальдо", periods=["2025", "2026"], sheets=[],
                   subjects=[{"kind": "row", "key": "Сальдо"}])
        continue_question(two, "А Маржа в третьем квартале?", labels=["Сальдо", "Маржа"],
                          subject_named=True)
    lines = [r.getMessage() for r in caplog.records]
    assert any("year borrowed via=ordinal_period" in line for line in lines)
    assert any("reason=ambiguous_year" in line for line in lines)


def test_reference_uses_the_cited_period_not_the_written_selector():
    from finance_context_agent.prior_context import _reference_periods

    requested = "Ведомость за предыдущий месяц"
    cited = {"row_key": "k", "period_id": "2028-03", "cell": "D4"}
    observation = {**cited, "source": {"cell": "D4"}, "value": "23"}
    unrelated = {**observation, "period_id": "2028-04"}
    result = context_of(
        job_id=JOB,
        question=requested,
        asked=requested,
        plan=None,
        steps=[{
            "kind": "tool", "name": "read_cells", "part": "k", "asked_period": True,
            "resolved_scope": {"row_key": "k", "periods": ["2028-03"]},
        }],
        evidence=[observation, unrelated],
        citations=[cited],
        satisfactory=True,
        labels=[],
    )
    assert _reference_periods(result) == ("2028-03",)
    result["status"] = "open"
    assert _reference_periods(result) == ()


def test_a_winning_month_cannot_replace_the_scope_of_an_aggregate():
    from finance_context_agent.prior_context import _reference_periods

    requested = "Минимум платежа за 2028"
    cited = {"row_key": "k", "period_id": "2028-03", "cell": "D4"}
    result = context_of(
        job_id=JOB,
        question=requested,
        asked=requested,
        plan=None,
        steps=[
            {"kind": "tool", "name": "read_cells", "part": "k", "asked_period": True},
            {"kind": "tool", "name": "calculate", "operation": "min"},
        ],
        evidence=[{**cited, "source": {"cell": "D4"}, "value": "23"}],
        citations=[cited],
        satisfactory=True,
        labels=[],
    )
    assert _reference_periods(result) == ("2028",)
