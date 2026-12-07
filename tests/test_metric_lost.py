"""Названный или найденный показатель не теряется молча (фаза 6в, шаг 2, ревью).

Одно правило: всё, что вошло в «спрошенные» (первый показатель, названные дословно, найденные
циклом), к ответу становится значением, паузой или названной причиной с gap. Каждый тест —
один путь, на котором показатель раньше пропадал без слова.
"""

from __future__ import annotations

import logging
from typing import Any

import pytest
from langgraph.checkpoint.memory import InMemorySaver

from finance_context_agent.graph import metrics_limit, route_question
from finance_context_agent.settings import Settings
from tests.fakes import FakeFas, FakeRanker
from tests.test_metric_list import (
    _CATALOG,
    _YES,
    _fas,
    _graph,
    _lines,
    _loop_calls,
    _ranker,
    _ratio_metrics,
    _table,
    _warnings,
)
from tests.test_router import BOOKS, _ask, _reply

_UNSURE_KIND = {"metric": 0.40, "row": 0.35, "overview": 0.10, "other": 0.05}


@pytest.fixture(autouse=True)
def _capture(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.INFO, logger="finance_context_agent")


# --- A. один класс: показатель не теряется молча ------------------------------------------------


async def test_the_kind_menu_does_not_lose_the_router_metric_named_in_the_question() -> None:
    # Меню видов: роутер взял ICR, после выбора человека CLM выбрала DSCR. ICR назван в вопросе —
    # он должен быть посчитан, а не пропасть вместе с первым показателем роутера.
    fas = _fas()
    ranker = (
        FakeRanker()
        .push("books", BOOKS)
        .push_route("metric", kind_probabilities=_UNSURE_KIND, metric="icr")
        .push_metric("dscr", {"dscr": 0.90, "icr": 0.05})
    )
    graph = _graph(ranker, fas)
    snap = await _ask(graph, "Покажи ICR и DSCR за 2016")
    assert snap.values["ask"]["kind"] == "route_pick"
    snap = await _reply(graph, "1")
    text = snap.values["draft"]
    assert _table("dscr") in text and _table("icr") in text
    assert _ratio_metrics(fas) == [["dscr"], ["icr"]]
    assert snap.values["gaps"] == []


async def test_a_failed_name_check_names_the_metrics_found_by_the_loop(
    caplog: pytest.LogCaptureFixture,
) -> None:
    # Пакет проверки «назван ли» упал: найденное циклом нельзя ни взять, ни отбросить молча.
    fas = _fas()
    ranker = _ranker("dscr", ["llcr"]).fail()
    snap = await _ask(_graph(ranker, fas), "Покажи DSCR и покрытие срока кредита за 2016")
    text = snap.values["draft"]
    assert _table("dscr") in text
    assert "llcr" in text and _table("llcr") not in text
    assert "metrics_not_shown:llcr" in snap.values["gaps"]
    assert snap.values["satisfactory"] is False
    assert "router metrics unverified metric=llcr reason=name_check_failed" in _warnings(caplog)


async def test_a_pause_answered_after_the_switch_off_names_the_metrics_it_carried(
    caplog: pytest.LogCaptureFixture,
) -> None:
    saver = InMemorySaver()
    fas = _fas()
    ranker = (
        FakeRanker()
        .push("books", BOOKS)
        .push_route(
            "metric", then="metric", metric="dscr", metric_probabilities={"dscr": 0.4, "adscr": 0.3}
        )
    )
    graph = _graph(ranker, fas, saver=saver)
    snap = await _ask(graph, "Покажи DSCR, ADSCR и LLCR за 2016")
    assert snap.values["ask"]["kind"] == "metric_pick"
    off = _graph(FakeRanker(), fas, saver=saver, router=False)
    snap = await _reply(off, "1")
    text = snap.values["draft"]
    # Роутер выключен: «и ещё» не действует, но названные показатели названы в ответе.
    assert _table("dscr") in text
    assert "adscr" in text and "llcr" in text and _table("adscr") not in text
    assert "metrics_not_shown:adscr, llcr" in snap.values["gaps"]
    assert snap.values["satisfactory"] is False
    assert _ratio_metrics(fas) == [["dscr"]]


async def test_a_menu_of_the_taken_and_the_named_metric_keeps_the_other_one() -> None:
    # Роутер взял PLCR, но в вопросе назван DSCR: меню «DSCR или PLCR». Выбрал PLCR — DSCR,
    # названный в вопросе, считается следом, а не обнуляется вместе с меню.
    fas = _fas()
    ranker = (
        FakeRanker()
        .push("books", BOOKS)
        .push_route("metric", metric="plcr")
        .push_answers({"named": ("yes", {"yes": 0.40, "no": 0.60})})
    )
    graph = _graph(ranker, fas)
    snap = await _ask(graph, "Покажи DSCR и ещё покрытие срока проекта за 2016")
    assert snap.values["ask"]["kind"] == "metric_pick"
    assert [item["metric"] for item in snap.values["ask"]["options"]] == ["dscr", "plcr"]
    snap = await _reply(graph, "2")
    text = snap.values["draft"]
    assert _table("plcr") in text and _table("dscr") in text
    assert _ratio_metrics(fas) == [["plcr"], ["dscr"]]
    assert snap.values["gaps"] == []


async def test_the_loop_metric_becomes_the_first_when_the_router_took_none(
    caplog: pytest.LogCaptureFixture,
) -> None:
    fas = _fas()
    ranker = (
        FakeRanker()
        .push("books", BOOKS)
        .push_route("metric", more=["llcr"])
        .push_answers({"named_more_1": ("yes", _YES)})
    )
    snap = await _ask(_graph(ranker, fas), "Покажи покрытие срока кредита за 2016")
    assert _table("llcr") in snap.values["draft"]
    assert _ratio_metrics(fas) == [["llcr"]]
    assert snap.values["gaps"] == []
    assert "metric named promoted=more metric=llcr" in _lines(caplog)


# --- B. потолок — одна честная формула -----------------------------------------------------------


def test_a_long_catalog_costs_two_router_requests_in_the_ceiling() -> None:
    settings = Settings(_env_file=None)
    # Каталог из 36: роутер и шаг цикла — по два запроса CLM; шесть названных не влезают в 900 с.
    assert settings.metric_list_worst(6, 2, 6) == 945
    assert settings.metric_list_limit(2, 6) == 5
    assert metrics_limit(settings, 36)(6) == 5
    # Один запрос: прежнее число плюс чтение списка книг (15 с).
    assert settings.metric_list_worst(4, 1, 4) == 705


async def test_six_metrics_named_by_id_in_a_long_catalog_show_five_and_name_the_sixth() -> None:
    fas = FakeFas()
    donor = _fas()
    fas.metrics, fas.analyses = dict(donor.metrics), dict(donor.analyses)
    for number in range(30):
        fas.add_metric(f"zz{number:02d}", f"Определение {number}")
    keys = list(_CATALOG)[:6]
    # Каталог из 36: роутер идёт частями по 25 вариантов и вторым запросом выбирает победителя.
    ranker = (
        FakeRanker()
        .push("books", BOOKS)
        .push_answers(
            {
                "kind": ("metric", {"metric": 0.90, "row": 0.05}),
                "then": ("none", {"none": 0.90, "metric": 0.05}),
                "metric_1": (keys[0], {keys[0]: 0.80}),
                "metric_2": ("zz00", {"zz00": 0.80}),
            }
        )
        .push_answers({"metric": (keys[0], {keys[0]: 0.90})})
    )
    question = "Покажи " + ", ".join(key.upper() for key in keys) + " за 2016"
    snap = await _ask(_graph(ranker, fas), question)
    text = snap.values["draft"]
    assert all(_table(key) in text for key in keys[:5])
    assert _table(keys[5]) not in text
    assert f"metrics_not_shown:{keys[5]}" in snap.values["gaps"]
    assert "metrics_ceiling" in snap.values["gaps"]
    assert _loop_calls(ranker) == []


async def test_the_loop_without_a_first_metric_fits_the_budget(
    caplog: pytest.LogCaptureFixture,
) -> None:
    # Нет ни первого показателя, ни названных по имени: шаги цикла считаются от настоящего
    # ``free=0``, а не от единицы, и всё равно умещаются в блокировку.
    settings = Settings(_env_file=None)
    keys = ["dscr", "adscr", "llcr", "plcr", "icr", "npv"]
    limit = settings.metric_list_limit(1, 0)
    # Шагов цикла на один больше потолка: «ещё один» после последнего показателя.
    planned = keys[: limit + 1]
    ranker = FakeRanker().push("books", BOOKS).push_route("metric", more=planned)
    named = {f"named_more_{n}": ("yes", _YES) for n in range(1, len(planned) + 1)}
    ranker.push_answers(named)
    fas = _fas()
    snap = await _ask(_graph(ranker, fas), "Покажи по смыслу много разных коэффициентов")
    shown = len(_ratio_metrics(fas)[0]) + sum(len(call) for call in _ratio_metrics(fas)[1:])
    assert len(_loop_calls(ranker)) <= limit + 1
    assert shown <= limit
    assert settings.metric_list_worst(shown, 1, 0) < settings.lock_ttl_sec
    assert "metrics_ceiling" in snap.values["gaps"]


async def test_a_kind_menu_does_not_exceed_the_ceiling_with_the_first_metric() -> None:
    # Меню видов: первый показатель выберет человек, он тоже занимает место в потолке.
    settings = Settings(_env_file=None, lock_ttl_sec=600)
    criteria = {key: key for key in _CATALOG}
    definitions = dict(_CATALOG)
    ranker = FakeRanker().push_route("metric", kind_probabilities=_UNSURE_KIND, metric="dscr")
    route = await route_question(
        ranker,
        "DSCR, ADSCR, LLCR и PLCR",
        criteria,
        definitions,
        _margins(),
        named_floor=0.6,
        ask_floor=0.3,
        metrics_limit=metrics_limit(settings, len(criteria)),
    )
    ceiling = settings.metric_list_limit(1, 4 + 1)
    assert len(route.rest.more) + 1 <= ceiling
    assert set(route.rest.more) | set(route.rest.unshown) >= {"adscr", "llcr", "plcr"}


def _margins() -> Any:
    from finance_context_agent.clients.ranker import Margins

    return Margins(pick_floor=0.55, pick_gap=0.15, menu_floor=0.25, menu_cap=8)


# --- C. порядок ответа — порядок вопроса ----------------------------------------------------------


async def test_the_answer_goes_in_the_order_of_the_question_not_of_the_router() -> None:
    fas = _fas()
    snap = await _ask(_graph(_ranker("dscr"), fas), "Покажи ICR и DSCR за 2016")
    text = snap.values["draft"]
    assert text.index(_table("icr")) < text.index(_table("dscr"))
    assert _ratio_metrics(fas) == [["icr"], ["dscr"]]


# --- E. неуверенный ответ цикла — не «больше нет» -----------------------------------------------


@pytest.mark.parametrize(
    "probabilities",
    [
        # ни один вариант не дотягивает до меню
        {"adscr": 0.20, "llcr": 0.20, "plcr": 0.20, "icr": 0.20, "none_left": 0.20},
        # меню из двух вариантов
        {"adscr": 0.40, "none_left": 0.35, "llcr": 0.10},
    ],
)
async def test_an_unsure_loop_answer_is_a_named_reason_not_a_silent_none_left(
    caplog: pytest.LogCaptureFixture, probabilities: dict[str, float]
) -> None:
    fas = _fas()
    ranker = (
        FakeRanker()
        .push("books", BOOKS)
        .push_route("metric", then="none", metric="dscr")
        .push_more("adscr", probabilities)
    )
    snap = await _ask(_graph(ranker, fas), "Покажи DSCR за 2016")
    text = snap.values["draft"]
    assert _table("dscr") in text and _table("adscr") not in text
    assert "Не уверен, нет ли в вопросе ещё показателей" in text
    assert "metrics_unsure" in snap.values["gaps"]
    assert snap.values["satisfactory"] is False
    assert any(
        line.startswith("router metrics step=1 stop reason=unsure") for line in _warnings(caplog)
    )
    assert "router metrics count=1 stopped=unsure unshown=0" in _lines(caplog)


# --- F. мелочи ------------------------------------------------------------------------------------


async def test_a_warning_without_a_metric_is_not_lost_when_the_first_of_the_list_goes_alone() -> (
    None
):
    fas = _fas()
    fas.analyses["adscr"] = _missing_adscr()
    fas.analyses["llcr"]["warnings"] = [
        {"code": "model_type_unresolved", "params": {"reason": "x"}}
    ]
    snap = await _ask(_graph(_ranker("dscr"), fas), "Покажи DSCR, ADSCR, LLCR и PLCR за 2016")
    codes = [w["code"] for w in snap.values["warnings"]]
    # Предупреждение книги без показателя: один раз, хотя первый из списка (ADSCR) считался сам.
    assert codes.count("model_type_unresolved") == 1


def _missing_adscr() -> dict[str, Any]:
    from tests.test_router import _missing

    return _missing("adscr")


async def test_an_empty_list_answer_is_not_valid_and_every_metric_goes_alone(
    caplog: pytest.LogCaptureFixture,
) -> None:
    class EmptyList(FakeFas):
        async def ratios(self, user, job_id, metrics, *, key):  # type: ignore[no-untyped-def]
            answer = await super().ratios(user, job_id, metrics, key=key)
            if len(metrics) > 1:
                return {**answer, "result_data": {"ratios": []}}
            return answer

    fas = EmptyList()
    donor = _fas()
    fas.metrics, fas.analyses = donor.metrics, donor.analyses
    snap = await _ask(_graph(_ranker("dscr"), fas), "Покажи DSCR, ADSCR и LLCR за 2016")
    assert _ratio_metrics(fas) == [["dscr"], ["adscr", "llcr"], ["adscr"], ["llcr"]]
    assert all(_table(key) in snap.values["draft"] for key in ("dscr", "adscr", "llcr"))
    assert "router then_metric batch empty metrics=2 fallback=single" in _warnings(caplog)


async def test_the_legacy_pause_line_is_written_once_per_turn(
    caplog: pytest.LogCaptureFixture,
) -> None:
    fas = _fas()
    ranker = (
        FakeRanker()
        .push("books", BOOKS)
        .push_route(
            "metric", then="metric", metric="dscr", metric_probabilities={"dscr": 0.4, "adscr": 0.3}
        )
    )
    graph = _graph(ranker, fas)
    from finance_context_agent.turn import run_config

    snap = await _ask(graph, "Покажи DSCR за 2016, и ещё один показатель")
    ask = {k: v for k, v in snap.values["ask"].items() if k not in ("metrics", "then")}
    await graph.aupdate_state(run_config("t"), {"ask": {**ask, "then": "metric", "metric2": "icr"}})
    await _reply(graph, "1")
    line = "ask legacy metric2 read as metrics count=1"
    assert _lines(caplog).count(line) == 1


async def test_a_closed_service_question_names_the_metrics_over_the_ceiling() -> None:
    from tests.test_router import _NPV_MENU, _closed_service_question  # noqa: F401

    snap = await _closed_with_unshown()
    assert "plcr" in snap.values["draft"]
    assert "metrics_not_shown:plcr" in snap.values["gaps"]
    assert snap.values["satisfactory"] is False


async def _closed_with_unshown() -> Any:
    from langgraph.checkpoint.memory import InMemorySaver as Saver  # noqa: F401

    from finance_context_agent.clients.fas import FasError
    from finance_context_agent.turn import run_config
    from tests.test_router import _NPV_MENU, _two_metrics
    from tests.test_router import _graph as router_graph

    fas = _two_metrics()
    fas.decision_error = FasError(422, "validation_failed")
    ranker = (
        FakeRanker()
        .push("books", BOOKS)
        .push_route("metric", then="metric", metric="npv", metric_probabilities=_NPV_MENU)
    )
    graph = router_graph(ranker, fas=fas)
    await _ask(graph, "Какой NPV и IRR за 2016?")
    snap = await _reply(graph, "1")
    ask = {**snap.values["ask"], "metrics_unshown": ["plcr"]}
    await graph.aupdate_state(run_config("t"), {"ask": ask})
    return await _reply(graph, "1")


# --- определения остальных показателей: каталог, а не карточка на каждый --------------------------


async def _metric_menu_with_three(fas: FakeFas) -> Any:
    # Роутер не уверен в первом показателе: меню показателя; ICR и ADSCR названы в вопросе.
    ranker = FakeRanker().push("books", BOOKS).push_route(
        "metric", then="metric", metric="dscr", metric_probabilities={"dscr": 0.40, "llcr": 0.30}
    )
    graph = _graph(ranker, fas)
    snap = await _ask(graph, "Покажи DSCR, ICR и ADSCR за 2016")
    assert snap.values["ask"]["kind"] == "metric_pick"
    return graph


async def test_a_metric_missing_from_the_catalog_is_a_warning(
    caplog: pytest.LogCaptureFixture,
) -> None:
    fas = _fas()
    graph = await _metric_menu_with_three(fas)
    fas.metrics["icr"]["definition"] = ""  # каталог такие метрики не отдаёт
    snap = await _reply(graph, "1")
    assert _table("icr") in snap.values["draft"]
    assert "metric definition missing metric=icr reason=not_in_catalog" in _warnings(caplog)


async def test_a_failed_catalog_is_asked_once_and_named_once(
    caplog: pytest.LogCaptureFixture,
) -> None:
    from finance_context_agent.clients.fas import FasError

    fas = _fas()
    graph = await _metric_menu_with_three(fas)
    before = len(fas.catalog_calls)
    fas.catalog_error = FasError(503, "catalog_unavailable", unavailable=True)
    fas.catalog_ok_calls = before
    snap = await _reply(graph, "1")
    text = snap.values["draft"]
    assert _table("icr") in text and _table("adscr") in text
    # Один запрос каталога на ход, а не по запросу на показатель.
    assert len(fas.catalog_calls) - before == 1
    unavailable = [m for m in _warnings(caplog) if m.startswith("metric definitions unavailable")]
    assert len(unavailable) == 1
    assert snap.values["gaps"].count("metric_definitions_unavailable") == 1


async def test_a_card_that_is_not_an_object_is_a_warning_not_a_crash(
    caplog: pytest.LogCaptureFixture,
) -> None:
    fas = _fas()
    ranker = FakeRanker().push("books", BOOKS).push_route(
        "metric", then="metric", metric="dscr", metric_probabilities={"dscr": 0.40, "llcr": 0.30}
    )
    graph = _graph(ranker, fas)
    await _ask(graph, "Покажи DSCR и ICR за 2016")

    async def broken_card(user: str, metric_id: str) -> Any:
        return ["не", "объект"]

    fas.metric = broken_card  # type: ignore[method-assign]
    snap = await _reply(graph, "1")
    assert _table("dscr") in snap.values["draft"]
    assert "metric card skipped metric=dscr reason=bad_body" in _warnings(caplog)
