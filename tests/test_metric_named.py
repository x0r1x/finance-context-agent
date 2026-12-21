"""Показатель берётся, только если он назван в вопросе (фаза 6в; docs/architecture.md §8).

Вопросы и книги синтетические: не из tune3, tune4 и tune6v. Ответ CLM на вопрос «назван ли
показатель» задаёт тест (``_named``): клиент CLM присылает вероятность выбранного варианта.
"""

from __future__ import annotations

import logging
from typing import Any

import pytest

from finance_context_agent.clients.ranker import Margins
from finance_context_agent.graph import metrics_limit, route_question
from finance_context_agent.routing import (
    METRIC_NAMED_INSTRUCTIONS,
    metric_named_criteria,
    prior_text,
)
from finance_context_agent.settings import Settings
from tests.fakes import FakeParser, FakeRanker, ScriptedModel, catalog_row, observation
from tests.test_router import BOOKS, JOB, _ask, _fas, _graph, _reply

_SETTINGS = Settings(_env_file=None)
_MARGINS = Margins.from_settings(_SETTINGS)
_FLOORS = {
    "named_floor": _SETTINGS.metric_named_floor,
    "ask_floor": _SETTINGS.metric_ask_floor,
    "metrics_limit": metrics_limit(_SETTINGS, 36),
}
_DEFINITIONS = {
    "dscr": "Коэффициент покрытия обслуживания долга. Второе предложение.",
    "adscr": "Скорректированный коэффициент покрытия обслуживания долга.",
    "llcr": "Коэффициент покрытия срока кредита.",
    "plcr": "Коэффициент покрытия срока проекта.",
    "icr": "Коэффициент покрытия процентов.",
    "npv": "Чистая приведённая стоимость проекта. Дисконтированные потоки.",
}
_CRITERIA = {key: f"{key.upper()}: {text}" for key, text in _DEFINITIONS.items()}


@pytest.fixture(autouse=True)
def _capture(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.INFO, logger="finance_context_agent")


def _warnings(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [r.getMessage() for r in caplog.records if r.levelno >= logging.WARNING]


def _named(p_yes: float, name: str = "named") -> dict[str, tuple[str, dict[str, float]]]:
    """Ответ CLM на «назван ли показатель» с заданной вероятностью ``yes`` (как ``_follow``)."""
    key = "yes" if p_yes >= 0.5 else "no"
    return {name: (key, {"yes": p_yes, "no": 1 - p_yes})}


def _named_calls(ranker: FakeRanker) -> list[dict[str, Any]]:
    return [
        call
        for call in ranker.calls
        if any(name.startswith("named") for name in call.get("questions", {}))
    ]


async def _route(ranker: FakeRanker, question: str, prior: str = ""):
    return await route_question(
        ranker, question, _CRITERIA, _DEFINITIONS, _MARGINS, prior=prior, **_FLOORS
    )


# --- имя целым словом: CLM не зовём ---------------------------------------------------------------


async def test_a_metric_named_by_its_id_is_taken_without_the_clm(
    caplog: pytest.LogCaptureFixture,
) -> None:
    ranker = FakeRanker().push_route("metric", metric="dscr")
    route = await _route(ranker, "Покажи DSCR, ADSCR, LLCR и PLCR")
    assert route.metric_decision == {"act": "take", "key": "dscr"}
    assert _named_calls(ranker) == []
    assert "metric named via=name slot=metric metric=dscr" in _lines_of(caplog)


async def test_a_metric_named_in_the_prior_question_is_taken_without_the_clm(
    caplog: pytest.LogCaptureFixture,
) -> None:
    prior = prior_text(
        {"job_id": JOB, "question": "DSCR за 2028", "kind": "metric", "metric": "", "row": ""},
        _CRITERIA,
        with_kind=False,
    )
    ranker = FakeRanker().push_route("metric", metric="dscr")
    route = await _route(ranker, "а за прошлый год?", prior)
    assert route.metric_decision == {"act": "take", "key": "dscr"}
    assert _named_calls(ranker) == []
    assert "metric named via=name slot=metric metric=dscr" in _lines_of(caplog)


async def test_the_id_must_be_a_whole_word() -> None:
    # «DSCR» внутри «ADSCR» — другое слово: имя dscr не названо, CLM спрашиваем.
    ranker = FakeRanker().push_route("metric", metric="dscr").push_answers(_named(0.1))
    route = await _route(ranker, "Покажи ADSCR за 2028")
    assert len(_named_calls(ranker)) == 1
    # DSCR не назван и отброшен; ADSCR в вопросе стоит целым словом, его берёт код.
    assert route.metric_decision == {"act": "take", "key": "adscr"}
    assert not route.rest


# --- имени нет: один вопрос CLM ---------------------------------------------------------------


async def test_a_metric_not_named_and_not_asked_is_dropped(
    caplog: pytest.LogCaptureFixture,
) -> None:
    # Ловушка базового прогона: «почему выручка упала» → роутер взял DSCR.
    ranker = (
        FakeRanker()
        .push_route("why", metric="dscr")
        .push_answers({**_named(0.1), **_named(0.1, "named_more_1")})
    )
    route = await _route(ranker, "Почему выручка упала в 2029?")
    assert route.metric_decision == {"act": "miss", "reason": "not_named"}
    assert not route.rest
    assert "metric named outcome=dropped slot=metric metric=dscr p=0.10" in _lines_of(caplog)


async def test_a_metric_named_by_meaning_is_taken_via_the_clm(
    caplog: pytest.LogCaptureFixture,
) -> None:
    ranker = FakeRanker().push_route("metric", metric="npv").push_answers(_named(0.7))
    route = await _route(ranker, "Чистая приведённая стоимость проекта?")
    assert route.metric_decision == {"act": "take", "key": "npv"}
    assert "metric named via=clm slot=metric metric=npv p=0.70" in _lines_of(caplog)
    (call,) = _named_calls(ranker)
    assert call["state"] == "Чистая приведённая стоимость проекта?"
    assert set(call["questions"]) == {"named"}
    # Тот же вопрос и те же варианты, что в замере: имя и первое предложение определения.
    assert call["questions"]["named"] == metric_named_criteria(_CRITERIA, _DEFINITIONS, "npv")
    assert call["questions"]["named"]["yes"] == (
        "Да: человек спрашивает про показатель NPV (Чистая приведённая стоимость проекта)."
    )
    assert METRIC_NAMED_INSTRUCTIONS.startswith("Назван ли в вопросе этот показатель")


async def test_the_question_to_the_clm_carries_the_prior_turn() -> None:
    ranker = FakeRanker().push_route("metric", metric="npv").push_answers(_named(0.7))
    prior = "Прошлый вопрос: «Какая выручка за 2028?»."
    await _route(ranker, "а чистая приведённая стоимость?", prior)
    (call,) = _named_calls(ranker)
    assert call["state"] == f"{prior}\nВопрос: а чистая приведённая стоимость?"


async def test_an_unsure_clm_gives_the_metric_menu_with_the_runner_up(
    caplog: pytest.LogCaptureFixture,
) -> None:
    ranker = (
        FakeRanker()
        .push_route("metric", metric="npv", metric_probabilities={"npv": 0.80, "icr": 0.15})
        .push_answers(_named(0.45))
    )
    route = await _route(ranker, "Что с окупаемостью проекта?")
    assert route.metric_decision == {"act": "menu", "keys": ["npv", "icr"]}
    assert "metric named outcome=menu slot=metric metric=npv p=0.45" in _lines_of(caplog)


async def test_a_failed_clm_warns_and_gives_the_menu(caplog: pytest.LogCaptureFixture) -> None:
    ranker = FakeRanker().push_route("metric", metric="npv").fail()
    route = await _route(ranker, "Что с окупаемостью проекта?")
    # Показатель не берём молча: меню, в нём один взятый показатель (второго нет).
    assert route.metric_decision == {"act": "menu", "keys": ["npv"]}
    assert any(
        line.startswith(
            "metric named outcome=menu slot=metric metric=npv p=0.00 reason=error "
            "error=ModelError:boom"
        )
        for line in _warnings(caplog)
    )


async def test_the_second_metric_without_a_name_is_dropped(
    caplog: pytest.LogCaptureFixture,
) -> None:
    ranker = (
        FakeRanker()
        .push_route("metric", then="metric", metric="dscr", metric2="icr")
        .push_answers(_named(0.1, "named_more_1"))
    )
    route = await _route(ranker, "Покажи DSCR и ещё покрытие процентов")
    assert route.metric_decision == {"act": "take", "key": "dscr"}
    assert not route.rest
    (call,) = _named_calls(ranker)
    assert set(call["questions"]) == {"named_more_1"}
    assert "metric named outcome=dropped slot=more_1 metric=icr p=0.10" in _lines_of(caplog)


async def test_both_metrics_are_asked_in_one_clm_request() -> None:
    ranker = (
        FakeRanker()
        .push_route("metric", then="metric", metric="npv", metric2="icr")
        .push_answers({**_named(0.8), **_named(0.7, "named_more_1")})
    )
    route = await _route(ranker, "Приведённая стоимость и покрытие процентов?")
    assert len(_named_calls(ranker)) == 1
    assert route.metric_decision == {"act": "take", "key": "npv"}
    assert route.rest.more == ["icr"]


async def test_an_extra_metric_is_checked_whatever_the_then_says() -> None:
    # Роутер ответил «второй части нет», а цикл нашёл ещё показатель: его проверяют, как любой.
    ranker = (
        FakeRanker()
        .push_route("metric", then="none", metric="dscr", metric2="icr")
        .push_answers(_named(0.1, "named_more_1"))
    )
    route = await _route(ranker, "Покажи DSCR")
    (call,) = _named_calls(ranker)
    assert set(call["questions"]) == {"named_more_1"}
    assert route.metric_decision == {"act": "take", "key": "dscr"}
    assert not route.rest


async def test_a_kind_that_does_not_use_the_metric_is_not_asked(
    caplog: pytest.LogCaptureFixture,
) -> None:
    ranker = FakeRanker().push_route("row", metric="dscr")
    route = await _route(ranker, "Какая выручка в 2028?")
    assert _named_calls(ranker) == []
    assert "metric named skipped reason=kind_not_metric" in _lines_of(caplog)
    assert route.metric_decision == {"act": "take", "key": "dscr"}


# --- граф: что получает человек -----------------------------------------------------------------


def _lines_of(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [r.getMessage() for r in caplog.records]


def _revenue_book() -> FakeParser:
    parser = FakeParser()
    parser.axes = [{"id": "forecast", "periods": [{"period_key": "2029"}]}]
    parser.rows[JOB] = [catalog_row("rev", "Revenue", concept=None)]
    parser.observations[(JOB, "rev")] = [observation("rev", "2029", "100", "B5", label="Revenue")]
    return parser


async def test_the_graph_does_not_answer_about_a_metric_nobody_named(
    caplog: pytest.LogCaptureFixture,
) -> None:
    fas = _fas()
    ranker = (
        FakeRanker().push("books", BOOKS).push_route("why", metric="dscr").push_answers(_named(0.1))
    )
    model = ScriptedModel().push_text("Revenue").push_text("Выручка за 2029: 100.")
    graph = _graph(ranker, model=model, fas=fas, parser=_revenue_book())
    snap = await _ask(graph, "Почему выручка упала в 2029?")
    assert fas.ratio_calls == []
    assert "metric named outcome=dropped slot=metric metric=dscr p=0.10" in _lines_of(caplog)
    assert "router path=metric reason=not_named" in _lines_of(caplog)
    # Человек получает строку «Revenue» и строку о том, чего ответ не сделал, а не DSCR.
    assert "Revenue" in snap.values["draft"]
    assert "dscr" not in snap.values["draft"].lower()
    assert (
        "Почему — не разобрал: показатель в вопросе не назван, назовите его."
        in (snap.values["draft"])
    )


async def test_an_unsure_metric_asks_which_metric_in_the_chat() -> None:
    fas = _fas()
    ranker = (
        FakeRanker()
        .push("books", BOOKS)
        .push_route("metric", metric="dscr", metric_probabilities={"dscr": 0.80, "icr": 0.15})
        .push_answers(_named(0.45))
    )
    graph = _graph(ranker, fas=fas, parser=_revenue_book())
    snap = await _ask(graph, "Как у проекта с обслуживанием долга?")
    assert snap.next == ("ask_user",)
    ask = snap.values["ask"]
    assert ask["kind"] == "metric_pick"
    assert [item["metric"] for item in ask["options"]] == ["dscr", "icr"]
    assert fas.ratio_calls == []


async def test_a_dropped_second_metric_is_a_gap() -> None:
    fas = _fas()
    ranker = (
        FakeRanker()
        .push("books", BOOKS)
        .push_route("metric", then="metric", metric="dscr")
    )
    graph = _graph(ranker, fas=fas, parser=_revenue_book())
    snap = await _ask(graph, "Покажи DSCR за 2016 и ещё покрытие процентов")
    assert "metrics_unclear" in snap.values["gaps"]


async def test_a_metric_named_inside_a_row_label_still_asks_metric_or_row() -> None:
    row = ("debt_sizing", "Debt Sizing Per DSCR", "250")
    parser = FakeParser()
    parser.axes = [{"id": "forecast", "periods": [{"period_key": "2016"}]}]
    parser.rows[JOB] = [catalog_row(row[0], row[1], concept=None)]
    parser.observations[(JOB, row[0])] = [observation(row[0], "2016", row[2], "B5", label=row[1])]
    ranker = FakeRanker().push("books", BOOKS).push_route("metric", metric="dscr")
    graph = _graph(ranker, fas=_fas(), parser=parser)
    snap = await _ask(graph, "Debt Sizing Per DSCR — какая сумма?")
    assert snap.next == ("ask_user",)
    assert snap.values["ask"]["kind"] == "route_pick"
    assert [item["kind"] for item in snap.values["ask"]["options"]] == ["metric", "row"]
    # Имя названо дословно: CLM про имя не спрашивали.
    assert _named_calls(ranker) == []


# --- настройки ----------------------------------------------------------------------------------


def test_the_floors_are_settings(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("METRIC_NAMED_FLOOR", raising=False)
    monkeypatch.delenv("METRIC_ASK_FLOOR", raising=False)
    settings = Settings(_env_file=None)
    assert (settings.metric_named_floor, settings.metric_ask_floor) == (0.6, 0.3)
    blank = Settings(_env_file=None, metric_named_floor="", metric_ask_floor="")
    assert (blank.metric_named_floor, blank.metric_ask_floor) == (0.6, 0.3)


# --- все входы показателя в ход (проверка названности везде) ---------------------------------


_UNSURE_KIND = {"metric": 0.40, "row": 0.35, "overview": 0.10, "other": 0.05}


async def test_a_metric_chosen_by_the_clm_after_the_path_menu_is_checked(
    caplog: pytest.LogCaptureFixture,
) -> None:
    # Человек выбрал путь «показатель», но не показатель: его снова выбирает CLM.
    fas = _fas()
    ranker = (
        FakeRanker()
        .push("books", BOOKS)
        .push_route("metric", kind_probabilities=_UNSURE_KIND, metric="dscr")
    )
    graph = _graph(ranker, fas=fas, parser=_revenue_book())
    first = await _ask(graph, "Как у проекта с окупаемостью?")
    assert first.values["ask"]["kind"] == "route_pick"
    ranker.push_metric("dscr", {"dscr": 0.9}).push_answers(_named(0.1))
    snap = await _reply(graph, "1")
    assert fas.ratio_calls == []
    assert "metric named outcome=dropped slot=metric metric=dscr p=0.10" in _lines_of(caplog)
    assert "Не понял, про какой показатель вопрос: назовите его." in snap.values["draft"]
    assert "metric_unchosen:not_named" in snap.values["gaps"]


async def test_a_metric_chosen_without_the_router_is_checked(
    caplog: pytest.LogCaptureFixture,
) -> None:
    fas = _fas()
    ranker = FakeRanker().push("books", BOOKS).push_metric("dscr", {"dscr": 0.9})
    ranker.push_answers(_named(0.1))
    model = ScriptedModel().push_text("Revenue").push_text("Выручка за 2029: 100.")
    graph = _graph(ranker, model=model, fas=fas, parser=_revenue_book(), router=False)
    await _ask(graph, "Какая выручка в 2029?")
    assert fas.ratio_calls == []
    assert "metric named outcome=dropped slot=metric metric=dscr p=0.10" in _lines_of(caplog)


async def test_the_path_menu_does_not_carry_a_second_metric_nobody_named() -> None:
    ranker = (
        FakeRanker()
        .push("books", BOOKS)
        .push_route(
            "metric",
            kind_probabilities=_UNSURE_KIND,
            then="metric",
            metric="dscr",
        )
        .push_answers(_named(0.1, "named_more_1"))
    )
    graph = _graph(ranker, fas=_fas(), parser=_revenue_book())
    snap = await _ask(graph, "Как у проекта с окупаемостью и ещё что-то?")
    assert snap.values["ask"]["kind"] == "route_pick"
    assert "metrics" not in snap.values["ask"]


# --- отброшенный показатель и названный второй ---------------------------------------------------


async def test_a_second_metric_named_by_its_id_replaces_a_dropped_first(
    caplog: pytest.LogCaptureFixture,
) -> None:
    ranker = (
        FakeRanker()
        .push_route("metric", then="metric", metric="llcr", metric2="npv")
        .push_answers(_named(0.1))
    )
    route = await _route(ranker, "Покажи ICR и NPV")
    # Оба названы целым словом: ICR первый по порядку в вопросе, NPV остаётся в списке.
    assert route.metric_decision == {"act": "take", "key": "icr"}
    assert route.rest.more == ["npv"]
    assert "metric named promoted=more metric=icr" in _lines_of(caplog)


async def test_the_menu_puts_the_metric_named_in_the_question_first() -> None:
    ranker = (
        FakeRanker()
        .push_route(
            "metric",
            then="metric",
            metric="llcr",
            metric2="npv",
            metric_probabilities={"llcr": 0.8, "icr": 0.15},
        )
        .push_answers(_named(0.45))
    )
    route = await _route(ranker, "Покажи NPV и что-то про покрытие")
    assert route.metric_decision == {"act": "menu", "keys": ["npv", "llcr"]}


# --- отказ называет причину ---------------------------------------------------------------------


async def test_a_dropped_metric_reaches_the_answer_as_not_named(
    caplog: pytest.LogCaptureFixture,
) -> None:
    ranker = (
        FakeRanker()
        .push("books", BOOKS)
        .push_route("compare", metric="dscr")
        .push_answers(_named(0.1))
    )
    model = ScriptedModel().push_text("Revenue").push_text("Revenue")
    graph = _graph(ranker, model=model, fas=_fas(), parser=_revenue_book())
    snap = await _ask(graph, "Сравни выручку за 2028 и 2029")
    assert "router path=metric reason=not_named" in _lines_of(caplog)
    # Вид ответа по ряду спрашивает меню; что сравнения не было, говорит ответ после него.
    assert snap.values["ask"]["slot"] == "row_aspect"
    snap = await _reply(graph, "1")
    assert "Сравнение не сделал: назовите показатель и два периода." in snap.values["draft"]
    assert "then_unanswered:compare" in snap.values["gaps"]


async def test_the_answer_after_a_menu_says_the_comparison_was_not_made() -> None:
    """Меню «строка или раздел» не стирает то, что человек просил сравнение."""
    ranker = (
        FakeRanker()
        .push("books", BOOKS)
        .push_route("compare", metric="dscr")
        .push_answers(_named(0.1))
    )
    parser = _revenue_book()
    row = parser.rows["job-1"][0]
    parser.rows["job-1"].append({
        **row, "row_key": "head", "kind": "abstract", "axis_ids": [], "label_path": [],
    })
    model = ScriptedModel().push_text("Revenue").push_text("Revenue")
    graph = _graph(ranker, model=model, fas=_fas(), parser=parser)
    snap = await _ask(graph, "Сравни Revenue за 2028 и 2029")
    assert snap.values["ask"]["slot"] == "phrase_role"
    snap = await _reply(graph, "1")
    assert "Сравнение не сделал" in snap.values["draft"]
    assert "then_unanswered:compare" in snap.values["gaps"]


# --- сбой ответа CLM -------------------------------------------------------------------------


async def test_an_answer_without_the_asked_question_is_a_clm_failure(
    caplog: pytest.LogCaptureFixture,
) -> None:
    ranker = (
        FakeRanker()
        .push_route("metric", metric="npv")
        .push_answers({"other": ("yes", {"yes": 0.9, "no": 0.1})})
    )
    route = await _route(ranker, "Что с окупаемостью проекта?")
    assert route.metric_decision == {"act": "menu", "keys": ["npv"]}
    assert any("reason=answer_missing error=ModelError" in line for line in _warnings(caplog))


async def test_a_second_metric_confirmed_by_the_clm_replaces_a_dropped_first(
    caplog: pytest.LogCaptureFixture,
) -> None:
    ranker = (
        FakeRanker()
        .push_route("metric", then="metric", metric="dscr", metric2="npv")
        .push_answers({**_named(0.1), **_named(0.8, "named_more_1")})
    )
    route = await _route(ranker, "покрытие процентов и чистая приведённая стоимость")
    assert route.metric_decision == {"act": "take", "key": "npv"}
    assert not route.rest
    assert route.metric_promoted
    assert "metric named promoted=more metric=npv" in _lines_of(caplog)


async def test_the_lost_metric_after_a_promotion_is_not_called_the_second() -> None:
    ranker = (
        FakeRanker()
        .push("books", BOOKS)
        .push_route("metric", then="metric", metric="dscr")
        .push_answers(_named(0.1))
    )
    graph = _graph(ranker, fas=_fas(), parser=_revenue_book())
    snap = await _ask(graph, "Покажи ICR и покрытие обслуживания")
    assert (
        "Один из показателей определить не удалось: назовите его по имени."
        in (snap.values["draft"])
    )
    assert "Второй показатель определить не удалось" not in snap.values["draft"]
    assert "metrics_unclear" in snap.values["gaps"]


async def test_a_clm_timeout_names_its_reason(caplog: pytest.LogCaptureFixture) -> None:
    import httpx

    from finance_context_agent.clients.llm import ModelError

    class Slow(FakeRanker):
        async def choose_many(self, state, questions):  # type: ignore[no-untyped-def]
            if "named" in questions:
                raise ModelError("slow") from httpx.ReadTimeout("t")
            return await super().choose_many(state, questions)

    ranker = Slow().push_route("metric", metric="npv")
    await _route(ranker, "Что с окупаемостью проекта?")
    assert any("reason=timeout error=ReadTimeout:slow" in line for line in _warnings(caplog))
