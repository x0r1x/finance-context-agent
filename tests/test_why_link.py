"""Шаг 9 фазы 6в: «как X связан с Y и Z», «что сильнее всего повлияло», вопрос без предмета.

Трассы и подписи — настоящая книга halyard (``tests/test_why_direction.py``). Связь называет
трасса входов X: строка среди достигнутых — «входит», иначе «в трассе X нет Y» и gap. Ранжирования
вкладов в данных нет — так и сказано.
"""

from __future__ import annotations

import logging

import pytest

from finance_context_agent.trace_words import (
    CHANGE_ASK,
    RANKING_GAP,
    RANKING_NOTE,
    SUBJECT_ASK,
)
from finance_context_agent.turn import new_turn_input, run_config
from tests.fakes import FakeRanker, ScriptedModel
from tests.test_router import _ask, _reply
from tests.test_trace_chain import DEEP, _deep
from tests.test_why_direction import JOB, ORIGIN, _direction, _graph, _parser, _why

LINK = "Как Cash available for sweep связан с Repayment и Optional prepayments?"


@pytest.fixture(autouse=True)
def _capture(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.INFO, logger="finance_context_agent")


def _lines(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [r.getMessage() for r in caplog.records]


async def test_a_linked_row_in_the_trace_is_named_and_a_missing_one_is_not_invented(
    caplog: pytest.LogCaptureFixture,
) -> None:
    parser = _parser(precedents=_deep())
    ranker = _why()
    snap = await _ask(_graph(ranker, parser), LINK)
    text = snap.values["draft"]
    assert "«Repayment» входит в трассу «Cash available for sweep» напрямую." in text
    assert "В трассе «Cash available for sweep» нет «Optional prepayments»" in text
    assert "Строки, которые читают «Cash available for sweep», не смотрел." in text
    assert "link_absent:Optional prepayments" in snap.values["gaps"]
    assert "link_absent:Repayment" not in snap.values["gaps"]
    assert snap.values["satisfactory"] is False
    # Предмет — первая строка вопроса; направление решили слова, CLM о нём не спрашивали.
    assert parser.trace_calls == [
        {"job_id": JOB, "origin": ORIGIN, "direction": "precedents", "depth": DEEP}
    ]
    assert "link check present=1 absent=1" in _lines(caplog)


async def test_a_cut_walk_does_not_claim_the_link_is_absent_for_good() -> None:
    parser = _parser(precedents=_deep(stopped="depth"))
    snap = await _ask(_graph(_why(), parser), LINK)
    text = snap.values["draft"]
    assert f"Обход оборван на глубине {DEEP}, дальше связь не проверена." in text
    assert "link_unverified:Optional prepayments" in snap.values["gaps"]


async def test_every_named_row_inside_the_trace_leaves_no_link_gap() -> None:
    question = "Как Cash available for sweep связан с Repayment и Excess cash flow sweep?"
    snap = await _ask(_graph(_why(), _parser(precedents=_deep())), question)
    assert not [gap for gap in snap.values["gaps"] if gap.startswith("link_")]
    assert "Строки, которые читают" not in snap.values["draft"]


async def test_the_strongest_factor_is_answered_without_a_ranking_and_says_so() -> None:
    ranker = _why().push_answers(_direction("precedents", 0.9))
    parser = _parser()
    question = "Что сильнее всего повлияло на Cash available for sweep?"
    snap = await _ask(_graph(ranker, parser), question)
    text = snap.values["draft"]
    assert text.rstrip().endswith(RANKING_NOTE)
    assert RANKING_GAP in snap.values["gaps"]
    assert snap.values["satisfactory"] is False
    # Входы показаны как обычно: без ранжирования, но не пустой ответ.
    assert "Прямые входы" in text


async def test_a_plain_why_has_no_ranking_note() -> None:
    ranker = _why().push_answers(_direction("precedents", 0.9))
    snap = await _ask(_graph(ranker, _parser()), "Почему Cash available for sweep такой маленький?")
    assert RANKING_NOTE not in snap.values["draft"]
    assert RANKING_GAP not in snap.values["gaps"]


async def test_a_question_without_a_subject_is_clarified_and_nobody_is_called() -> None:
    ranker = FakeRanker()
    parser = _parser()
    snap = await _ask(_graph(ranker, parser), "Откуда эта цифра?")
    assert snap.values["draft"] == SUBJECT_ASK
    assert ranker.calls == []
    assert parser.trace_calls == []
    assert snap.values["satisfactory"] is True


async def test_a_change_question_without_a_subject_asks_what_and_against_what() -> None:
    ranker = FakeRanker()
    snap = await _ask(_graph(ranker, _parser()), "Почему изменилось?")
    assert snap.values["draft"] == CHANGE_ASK
    assert ranker.calls == []


async def test_a_subjectless_follow_up_goes_on_when_the_book_has_a_prior_turn(
    caplog: pytest.LogCaptureFixture,
) -> None:
    ranker = FakeRanker()
    model = ScriptedModel().push_text("перевод").push_text("Нет данных.").push_text("Нет данных.")
    graph = _graph(ranker, _parser(), model=model)
    prior = {"job_id": JOB, "question": "Какой DSCR?", "kind": "metric", "metric": "dscr"}
    prior["row"] = ""
    await graph.ainvoke(
        {**new_turn_input("Откуда эта цифра?", JOB), "prior_turns": [prior]},
        run_config("t"),
        durability="sync",
    )
    snap = await graph.aget_state(run_config("t"))
    assert SUBJECT_ASK not in snap.values["draft"]
    assert "subject gate skipped reason=prior_turn kind=source" in _lines(caplog)


async def test_a_prior_turn_of_another_book_does_not_open_the_gate() -> None:
    graph = _graph(FakeRanker(), _parser())
    prior = {"job_id": "job-other", "question": "q", "kind": "row", "metric": "", "row": "x"}
    await graph.ainvoke(
        {**new_turn_input("Откуда эта цифра?", JOB), "prior_turns": [prior]},
        run_config("t"),
        durability="sync",
    )
    snap = await graph.aget_state(run_config("t"))
    assert snap.values["draft"] == SUBJECT_ASK


async def test_a_subjectless_question_after_an_answer_in_the_chat_goes_on() -> None:
    model = ScriptedModel().push_text("перевод").push_text("Нет данных.").push_text("Нет данных.")
    graph = _graph(FakeRanker(), _parser(), model=model)
    config = run_config("t")
    first = {**new_turn_input("Покажи Traffic", JOB)}
    first["messages"] = [
        {"role": "user", "content": "Покажи Traffic"},
        {"role": "assistant", "content": "1000"},
    ]
    await graph.ainvoke(
        {**new_turn_input("А почему?", JOB), "messages": first["messages"]},
        config,
        durability="sync",
    )
    snap = await graph.aget_state(config)
    assert SUBJECT_ASK not in snap.values["draft"]
    assert CHANGE_ASK not in snap.values["draft"]


# --- вторая сторона связи не найдена: не молчим ---------------------------------------------------


async def test_a_link_target_that_is_no_row_is_named_and_not_checked() -> None:
    parser = _parser(precedents=_deep())
    question = "Как Cash available for sweep связан с Repayment и Фантомная строка?"
    snap = await _ask(_graph(_why(), parser), question)
    text = snap.values["draft"]
    assert "Строку «Фантомная строка» в книге не нашёл, связь не проверена." in text
    assert "link_unresolved:Фантомная строка" in snap.values["gaps"]
    # Найденная вторая сторона по-прежнему проверена.
    assert "«Repayment» входит в трассу «Cash available for sweep» напрямую." in text
    assert snap.values["satisfactory"] is False


async def test_a_link_with_no_resolved_target_still_names_the_unresolved_one() -> None:
    parser = _parser(precedents=_deep())
    snap = await _ask(
        _graph(_why(), parser), "Как Cash available for sweep связан с Фантомная строка?"
    )
    text = snap.values["draft"]
    assert "Строку «Фантомная строка» в книге не нашёл, связь не проверена." in text
    assert "link_unresolved:Фантомная строка" in snap.values["gaps"]
    assert "Прямые входы" in text or "Входы через" in text


@pytest.mark.parametrize(("reply", "direction"), [("1", "precedents"), ("2", "dependents")])
async def test_unresolved_link_target_stays_visible_through_direction_menu(
    reply: str, direction: str
) -> None:
    ranker = _why().push_answers(_direction("precedents", 0.3))
    parser = _parser(precedents=_deep())
    graph = _graph(ranker, parser)
    question = "На что влияет Cash available for sweep и как он связан с Фантомная строка?"
    note = "Строку «Фантомная строка» в книге не нашёл, связь не проверена."
    gap = "link_unresolved:Фантомная строка"
    paused = await _ask(graph, question)
    assert paused.values["ask"]["kind"] == "why_direction"
    assert parser.trace_calls == []

    resumed = await _reply(graph, reply)
    assert parser.trace_calls[-1]["direction"] == direction
    assert resumed.values["draft"].count(note) == 1
    assert resumed.values["gaps"].count(gap) == 1
    assert paused.values["user_question"].count(note) == 1


async def test_multiple_unresolved_link_targets_survive_direction_menu() -> None:
    ranker = _why().push_answers(_direction("precedents", 0.3))
    graph = _graph(ranker, _parser())
    names = ("Фантомная строка", "Другая строка")
    question = f"На что влияет Cash available for sweep и как он связан с {' и '.join(names)}?"
    paused = await _ask(graph, question)
    assert paused.values["ask"]["kind"] == "why_direction"

    resumed = await _reply(graph, "2")
    for name in names:
        note = f"Строку «{name}» в книге не нашёл, связь не проверена."
        assert paused.values["user_question"].count(note) == 1
        assert resumed.values["draft"].count(note) == 1
        assert resumed.values["gaps"].count(f"link_unresolved:{name}") == 1


async def test_direction_menu_does_not_warn_for_a_known_link_target() -> None:
    ranker = _why().push_answers(_direction("precedents", 0.3))
    graph = _graph(ranker, _parser())
    question = "На что влияет Cash available for sweep и как он связан с Repayment?"
    paused = await _ask(graph, question)
    assert paused.values["ask"]["kind"] == "why_direction"
    assert "в книге не нашёл" not in paused.values["user_question"]

    resumed = await _reply(graph, "1")
    assert "в книге не нашёл" not in resumed.values["draft"]
    assert not any(gap.startswith("link_unresolved:") for gap in resumed.values.get("gaps", []))


@pytest.mark.parametrize("reply", ["Что в книге вообще?", "7"])
async def test_a_new_question_does_not_inherit_the_link_warning_from_direction_menu(
    reply: str,
) -> None:
    ranker = _why().push_answers(_direction("precedents", 0.3))
    parser = _parser()
    graph = _graph(ranker, parser, model=ScriptedModel().push_text("Ответ модели."))
    await _ask(graph, "На что влияет Cash available for sweep и как он связан с Фантомная строка?")

    resumed = await _reply(graph, reply)
    assert "Фантомная строка" not in resumed.values["draft"]
    assert not any(gap.startswith("link_unresolved:") for gap in resumed.values.get("gaps", []))
    assert parser.trace_calls == []


async def test_a_link_target_that_is_a_metric_is_not_checked_against_the_trace() -> None:
    from tests.test_router import BOOKS as BOOKS_FAKE
    from tests.test_trace_chain import METRIC as METRIC_ID
    from tests.test_trace_chain import _metric_fas

    fas = _metric_fas()
    parser = _parser(precedents=_deep())
    ranker = FakeRanker().push("books", BOOKS_FAKE).push_route("row")
    question = f"Как Cash available for sweep связан с Repayment и {METRIC_ID}?"
    snap = await _ask(_graph(ranker, parser, fas=fas), question)
    text = snap.values["draft"]
    note = "показатель сервиса анализа: связь показателя со строкой не проверяется."
    assert f"{METRIC_ID} — {note}" in text
    assert f"link_metric:{METRIC_ID}" in snap.values["gaps"]
    assert not [gap for gap in snap.values["gaps"] if gap.startswith("link_unresolved")]


async def test_a_link_where_every_target_is_a_row_has_no_unresolved_note() -> None:
    question = "Как Cash available for sweep связан с Repayment и Excess cash flow sweep?"
    snap = await _ask(_graph(_why(), _parser(precedents=_deep())), question)
    assert "в книге не нашёл" not in snap.values["draft"]
    assert not [gap for gap in snap.values["gaps"] if gap.startswith("link_unresolved")]


async def test_a_row_label_with_the_word_and_is_one_target() -> None:
    from tests.test_why_direction import _fact

    parser = _parser(precedents=_deep())
    parser.rows[JOB].append(_fact("Model|99|Model!r1", "Прибыль и убытки", "Model", "P&L"))
    snap = await _ask(
        _graph(_why(), parser), "Как Cash available for sweep связан с Прибыль и убытки?"
    )
    assert not [gap for gap in snap.values["gaps"] if gap.startswith("link_unresolved")]
    assert "в книге не нашёл" not in snap.values["draft"]


async def test_a_greeting_in_the_chat_history_does_not_give_the_subject() -> None:
    graph = _graph(FakeRanker(), _parser())
    messages = [
        {"role": "user", "content": "Привет"},
        {"role": "assistant", "content": "Привет! Чем помочь?"},
    ]
    await graph.ainvoke(
        {**new_turn_input("Откуда эта цифра?", JOB), "messages": messages},
        run_config("t"),
        durability="sync",
    )
    snap = await graph.aget_state(run_config("t"))
    assert snap.values["draft"] == SUBJECT_ASK


async def test_only_the_last_answer_in_the_history_counts_as_the_subject(
    caplog: pytest.LogCaptureFixture,
) -> None:
    graph = _graph(FakeRanker(), _parser())
    messages = [
        {"role": "assistant", "content": "DSCR за 2030: 1.8"},
        {"role": "user", "content": "Спасибо"},
        {"role": "assistant", "content": "Пожалуйста, спрашивайте."},
    ]
    await graph.ainvoke(
        {**new_turn_input("Почему изменилось?", JOB), "messages": messages},
        run_config("t"),
        durability="sync",
    )
    snap = await graph.aget_state(run_config("t"))
    assert snap.values["draft"] == CHANGE_ASK
    assert "subject gate outcome=clarify kind=change" in _lines(caplog)


async def test_an_answer_with_a_number_in_the_history_passes_the_gate(
    caplog: pytest.LogCaptureFixture,
) -> None:
    model = ScriptedModel().push_text("перевод").push_text("Нет данных.").push_text("Нет данных.")
    graph = _graph(FakeRanker(), _parser(), model=model)
    messages = [
        {"role": "user", "content": "Покажи DSCR"},
        {"role": "assistant", "content": "DSCR за 2030: 1.8"},
    ]
    await graph.ainvoke(
        {**new_turn_input("Откуда эта цифра?", JOB), "messages": messages},
        run_config("t"),
        durability="sync",
    )
    assert "subject gate skipped reason=history kind=source" in _lines(caplog)


@pytest.mark.parametrize("gap", ["trace:stopped", "trace:edge", "trace:blank", "trace:rows"])
def test_any_incomplete_walk_says_the_link_is_not_checked_further(gap: str) -> None:
    from finance_context_agent.graph import _link_lines

    walked = {"rows": []}
    text, gaps = _link_lines(
        [("k", "Y")], walked, {}, origin_label="X", depth=8, cut=[gap]
    )
    assert f"Обход неполный ({gap}), дальше связь не проверена." in text
    assert "link_unverified:Y" in gaps


def test_a_complete_walk_has_no_further_caveat() -> None:
    from finance_context_agent.graph import _link_lines

    text, gaps = _link_lines([("k", "Y")], {"rows": []}, {}, origin_label="X", depth=8, cut=[])
    assert "дальше связь не проверена" not in text
    assert gaps == ["link_absent:Y"]
