"""Сколько угодно показателей в вопросе (фаза 6в, шаг 2; docs/architecture.md §8).

Вопросы и книги синтетические. Ключи показателей — из каталога сервиса анализа
(``.tmp/fas_metrics_catalog.json``): dscr, adscr, llcr, plcr, icr, npv. Показатели, названные в
вопросе дословно, находит код; цикл CLM «какой ещё» нужен только на названные по смыслу.
Ответы цикла задаёт тест (``FakeRanker.push_route(more=...)``, ``push_more``, ``fail_more``).
"""

from __future__ import annotations

import logging
from typing import Any

import pytest
from langgraph.checkpoint.memory import InMemorySaver

from finance_context_agent.clients.fas import FasError
from finance_context_agent.clients.registry import MemoryBookRegistry, owner_key
from finance_context_agent.graph import build_graph, metrics_limit
from finance_context_agent.routing import verbatim_metrics
from finance_context_agent.settings import Settings
from finance_context_agent.turn import run_config
from tests.fakes import FakeFas, FakeRanker, ScriptedModel
from tests.test_router import (
    BOOKS,
    JOB,
    _analysis,
    _ask,
    _book,
    _concept_question,
    _missing,
    _reply,
)

# Ключи каталога сервиса анализа и подписи (первое предложение определения).
_CATALOG = {
    "dscr": "Коэффициент покрытия обслуживания долга",
    "adscr": "Скорректированный коэффициент покрытия обслуживания долга",
    "llcr": "Коэффициент покрытия срока кредита",
    "plcr": "Коэффициент покрытия срока проекта",
    "icr": "Коэффициент покрытия процентов",
    "npv": "Чистая приведённая стоимость",
    "irr": "Внутренняя норма доходности",
    "ncf": "Чистый денежный поток",
}
_ORDER = list(_CATALOG)
_YES = {"yes": 0.90, "no": 0.10}
_NO = {"yes": 0.05, "no": 0.95}


@pytest.fixture(autouse=True)
def _capture(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.INFO, logger="finance_context_agent")


def _lines(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [r.getMessage() for r in caplog.records]


def _warnings(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [r.getMessage() for r in caplog.records if r.levelno >= logging.WARNING]


def _cells(index: int) -> tuple[str, str]:
    return (f"Outputs!A{10 * index + 1}", f"Outputs!A{10 * index + 2}")


def _fas() -> FakeFas:
    """У каждого показателя свои значения и свои ячейки: смешение было бы видно."""
    fas = FakeFas()
    for index, (key, text) in enumerate(_CATALOG.items()):
        fas.add_metric(key, text)
        fas.analyses[key] = _analysis(key, 1.0 + index, _cells(index), (str(10 + index), "2"))
    return fas


def _graph(
    ranker: FakeRanker,
    fas: FakeFas,
    *,
    lock_ttl_sec: int = 900,
    saver: Any = None,
    router: bool = True,
):
    return build_graph(
        _book(),
        ScriptedModel(),
        saver or InMemorySaver(),
        Settings(_env_file=None, router_enabled=router, lock_ttl_sec=lock_ttl_sec),
        registry=MemoryBookRegistry({owner_key("local", "local"): [JOB]}),
        ranker=ranker,
        fas=fas,
    )


def _ranker(first: str, more: list[str] | None = None, **route: Any) -> FakeRanker:
    """Роутер взял ``first``; цикл «какой ещё» по смыслу найдёт ``more`` (по шагам)."""
    return (
        FakeRanker()
        .push("books", BOOKS)
        .push_route(
            "metric", then="metric" if more else "none", metric=first, more=more or [], **route
        )
    )


def _question(keys: list[str]) -> str:
    return "Покажи " + ", ".join(key.upper() for key in keys) + " за 2016"


def _table(key: str) -> str:
    return f"{key}\n\n| Период | Значение |"


def _loop_calls(ranker: FakeRanker) -> list[dict[str, Any]]:
    """Запросы цикла «какой ещё показатель»."""
    return [
        call
        for call in ranker.calls
        if call.get("questions") and all(n.split("_")[0] == "more" for n in call["questions"])
    ]


def _ratio_metrics(fas: FakeFas) -> list[list[str]]:
    return [call["metrics"] for call in fas.ratio_calls]


# --- 1, 2, 3 и 5 показателей названы дословно ---------------------------------------------------


@pytest.mark.parametrize("count", [1, 2, 3, 5])
async def test_any_number_of_metrics_named_by_id_gets_a_table_and_citations_each(
    count: int, caplog: pytest.LogCaptureFixture
) -> None:
    keys = _ORDER[:count]
    fas = _fas()
    snap = await _ask(_graph(_ranker(keys[0]), fas), _question(keys))
    text = snap.values["draft"]
    # Первый — своим вызовом, остальные — одним вызовом на список (одиночный — по-старому).
    assert _ratio_metrics(fas) == [[keys[0]], *([keys[1:]] if count > 1 else [])]
    for key in keys:
        assert _table(key) in text
        assert f"| 2016 | {1.0 + _ORDER.index(key):.2f} |" in text
    # Значения не смешаны: у каждого показателя свои ячейки в цитатах.
    cited = {item["cell"] for item in snap.values["citations"]}
    for key in keys:
        assert {cell.split("!")[1] for cell in _cells(_ORDER.index(key))} <= cited
    assert [s["metric"] for s in snap.values["steps"] if s.get("kind") == "metric"] == keys
    assert snap.values["gaps"] == []
    assert snap.values["satisfactory"] is True
    assert f"router metrics count={count} stopped=none_left unshown=0" in _lines(caplog)


@pytest.mark.parametrize("count", [4, 6])
async def test_metrics_named_by_id_do_not_wait_for_the_clm_loop(
    count: int, caplog: pytest.LogCaptureFixture
) -> None:
    # Вопрос вида x001: «DSCR, ADSCR, LLCR, PLCR…» — все id стоят целым словом. CLM цикла
    # ничего не находит («больше нет»), но показатели не теряются: их собрал код.
    keys = _ORDER[:count]
    fas = _fas()
    ranker = _ranker(keys[0])
    snap = await _ask(_graph(ranker, fas), _question(keys))
    text = snap.values["draft"]
    for key in keys:
        assert _table(key) in text
    assert snap.values["gaps"] == []
    assert snap.values["satisfactory"] is True
    # Цикл не ищет найденное кодом: единственный его запрос — «нет ли ещё по смыслу», и в
    # вариантах нет ни одного из названных.
    loop = _loop_calls(ranker)
    assert len(loop) == 1
    assert not set(keys) & set(loop[0]["questions"]["more"])
    assert f"router metrics verbatim count={count}" in _lines(caplog)
    assert f"router metrics count={count} stopped=none_left unshown=0" in _lines(caplog)


def test_verbatim_metrics_keep_the_order_of_the_question_and_whole_words_only() -> None:
    criteria = {key: key for key in ("dscr", "dscr_min", "adscr", "icr", "icr_ebit")}
    # Порядок — как в вопросе, а не как в каталоге; ADSCR — не DSCR.
    assert verbatim_metrics(criteria, "ICR, потом DSCR и ADSCR") == ["icr", "dscr", "adscr"]
    assert verbatim_metrics(criteria, "покажи ADSCR") == ["adscr"]
    # Имя внутри более длинного совпадения отдельным показателем не считается.
    assert verbatim_metrics(criteria, "DSCR_MIN за 2016") == ["dscr_min"]
    assert verbatim_metrics(criteria, "DSCR min и DSCR") == ["dscr_min", "dscr"]
    assert verbatim_metrics(criteria, "ICR EBIT") == ["icr_ebit"]
    assert verbatim_metrics(criteria, "что такое покрытие?") == []
    # Каждый показатель один раз.
    assert verbatim_metrics(criteria, "ICR, ICR и ещё раз ICR") == ["icr"]


# --- показатели, названные по смыслу: цикл CLM ---------------------------------------------------


async def test_the_loop_finds_the_metrics_named_by_meaning_and_asks_until_none_left(
    caplog: pytest.LogCaptureFixture,
) -> None:
    fas = _fas()
    ranker = _ranker("dscr", ["plcr", "icr"]).push_answers(
        {"named_more_1": ("yes", _YES), "named_more_2": ("yes", _YES)}
    )
    question = "Покажи DSCR, ещё покрытие срока проекта и покрытие процентов за 2016"
    snap = await _ask(_graph(ranker, fas), question)
    text = snap.values["draft"]
    assert _ratio_metrics(fas) == [["dscr"], ["plcr", "icr"]]
    for key in ("dscr", "plcr", "icr"):
        assert _table(key) in text
    steps = _loop_calls(ranker)
    # Два найденных и «больше нет»: три шага; найденные названы в состоянии, не в вариантах.
    assert len(steps) == 3
    assert "Уже найдены показатели: DSCR." in steps[0]["state"]
    assert "Уже найдены показатели: DSCR; PLCR; ICR." in steps[2]["state"]
    assert "dscr" not in steps[0]["questions"]["more"]
    assert "plcr" in steps[0]["questions"]["more"] and "plcr" not in steps[1]["questions"]["more"]
    assert "none_left" in steps[2]["questions"]["more"]
    assert snap.values["gaps"] == []
    assert "router metrics count=3 stopped=none_left unshown=0" in _lines(caplog)


async def test_an_extra_metric_the_clm_added_is_dropped_by_the_name_check(
    caplog: pytest.LogCaptureFixture,
) -> None:
    fas = _fas()
    ranker = _ranker("dscr", ["llcr", "plcr"]).push_answers(
        {"named_more_1": ("yes", _YES), "named_more_2": ("no", _NO)}
    )
    # PLCR в вопросе нет ни по имени, ни по смыслу: CLM его дописал, ``judge_named`` отбрасывает.
    snap = await _ask(_graph(ranker, fas), "Покажи DSCR и покрытие срока кредита за 2016")
    text = snap.values["draft"]
    assert _table("dscr") in text and _table("llcr") in text
    assert "plcr" not in text
    assert _ratio_metrics(fas) == [["dscr"], ["llcr"]]
    assert snap.values["gaps"] == []
    assert "metric named outcome=dropped slot=more_2 metric=plcr p=0.05" in _lines(caplog)


async def test_a_metric_named_by_meaning_that_the_loop_misses_is_only_a_model_limit(
    caplog: pytest.LogCaptureFixture,
) -> None:
    # По смыслу названный показатель CLM пропустила («больше нет» сразу): код этого не видит,
    # ответ честен по найденным. Дословно названные при этом не теряются (тест выше).
    fas = _fas()
    ranker = _ranker("dscr")
    snap = await _ask(_graph(ranker, fas), "Покажи DSCR, ADSCR и покрытие срока проекта")
    text = snap.values["draft"]
    assert _table("dscr") in text and _table("adscr") in text
    assert "plcr" not in text
    assert snap.values["gaps"] == []
    assert "router metrics count=2 stopped=none_left unshown=0" in _lines(caplog)


# --- потолок ------------------------------------------------------------------------------------


async def test_the_ceiling_names_the_verbatim_metrics_that_are_not_shown(
    caplog: pytest.LogCaptureFixture,
) -> None:
    keys = _ORDER[:4]
    fas = _fas()
    # Блокировка 600 с: при четырёх названных кодом потолок — три показателя, и это без шагов CLM.
    settings = Settings(_env_file=None, lock_ttl_sec=600)
    assert metrics_limit(settings, len(_CATALOG))(4) == 3
    ranker = _ranker(keys[0])
    snap = await _ask(_graph(ranker, fas, lock_ttl_sec=600), _question(keys))
    text = snap.values["draft"]
    assert all(_table(key) in text for key in keys[:3])
    assert _table("plcr") not in text
    assert "Показатели plcr не показаны" in text
    assert "metrics_not_shown:plcr" in snap.values["gaps"]
    assert "metrics_ceiling" in snap.values["gaps"]
    assert snap.values["satisfactory"] is False
    # Потолок упёрся в найденное кодом: CLM «какой ещё» не спрашивали вовсе.
    assert _loop_calls(ranker) == []
    assert _ratio_metrics(fas) == [["dscr"], ["adscr", "llcr"]]
    assert "router metrics count=3 stopped=ceiling unshown=1" in _lines(caplog)
    assert "router metrics unshown metric=plcr reason=ceiling" in _warnings(caplog)


async def test_the_ceiling_stops_the_loop_for_metrics_named_by_meaning(
    caplog: pytest.LogCaptureFixture,
) -> None:
    fas = _fas()
    ranker = _ranker("dscr", ["llcr"]).push_answers({"named_more_1": ("yes", _YES)})
    question = "Покажи DSCR, покрытие срока кредита и покрытие срока проекта"
    snap = await _ask(_graph(ranker, fas, lock_ttl_sec=600), question)
    text = snap.values["draft"]
    assert _table("dscr") in text
    # Из потолка 1 показателя следует: ещё один шаг — и всё, названные дальше только называются.
    assert len(_loop_calls(ranker)) == 1
    assert "metrics_not_shown:llcr" in snap.values["gaps"]
    assert "metrics_ceiling" in snap.values["gaps"]
    assert snap.values["satisfactory"] is False
    assert _table("llcr") not in text


def test_the_ceiling_comes_from_the_budget_against_the_chat_lock() -> None:
    settings = Settings(_env_file=None)
    for steps in (1, 2):
        for free in (1, 2, 4, 6):
            limit = settings.metric_list_limit(steps, free)
            # Худший случай хода с ``limit`` показателями короче блокировки, со следующим — нет.
            assert settings.metric_list_worst(limit, steps, free) < settings.lock_ttl_sec
            assert settings.metric_list_worst(limit + 1, steps, free) >= settings.lock_ttl_sec
    # Найденные кодом шагов CLM не стоят: чем их больше, тем выше потолок при том же бюджете.
    assert settings.metric_list_limit(1, 4) > settings.metric_list_limit(1, 1)
    # Каталог не влезает в один вопрос CLM (с «больше нет» 26 вариантов): шаг стоит два запроса.
    assert settings.metric_list_limit(2) < settings.metric_list_limit(1)
    assert metrics_limit(settings, 25)(1) == settings.metric_list_limit(1, 1)
    assert metrics_limit(settings, 26)(1) == settings.metric_list_limit(2, 1)
    assert metrics_limit(settings, 36)(6) == settings.metric_list_limit(2, 6)
    # Блокировка короче одного показателя: первый всё равно считается.
    assert Settings(_env_file=None, lock_ttl_sec=1, op_wait_sec=0.2).metric_list_limit() == 1
    # Длиннее ожидание — меньше показателей; числа в настройках не задаётся.
    assert Settings(_env_file=None, fas_wait_sec=120).metric_list_limit() < (
        settings.metric_list_limit()
    )


def test_the_default_ceiling_for_the_catalog_of_36_counts_two_requests_per_step() -> None:
    # Каталог из 36 показателей: роутер и шаг цикла — по два запроса CLM. Четыре и пять названных
    # по имени помещаются в 900 с, шесть — нет (930 с): пятый показатель последний.
    settings = Settings(_env_file=None)
    limit = metrics_limit(settings, 36)
    assert limit(4) >= 4 and limit(5) >= 5
    assert limit(6) == 5
    assert (
        settings.metric_list_worst(5, 2, 5)
        < settings.lock_ttl_sec
        <= (settings.metric_list_worst(6, 2, 6))
    )


# --- сбой CLM на середине цикла -----------------------------------------------------------------


async def test_a_clm_failure_in_the_middle_keeps_the_found_metrics(
    caplog: pytest.LogCaptureFixture,
) -> None:
    fas = _fas()
    ranker = _ranker("dscr", ["llcr"]).fail_more().push_answers({"named_more_1": ("yes", _YES)})
    snap = await _ask(_graph(ranker, fas), "Покажи DSCR и покрытие срока кредита, и ещё что-то")
    text = snap.values["draft"]
    assert _table("dscr") in text and _table("llcr") in text
    assert "Не удалось проверить, нет ли в вопросе ещё показателей" in text
    assert "metrics_clm_failed" in snap.values["gaps"]
    assert snap.values["satisfactory"] is False
    failed = "router metrics step=2 failed error=ModelError"
    assert any(line.startswith(failed) for line in _warnings(caplog))
    assert "router metrics count=2 stopped=clm_failed unshown=0" in _lines(caplog)


async def test_a_clm_failure_does_not_lose_the_metrics_named_by_id(
    caplog: pytest.LogCaptureFixture,
) -> None:
    fas = _fas()
    ranker = _ranker("dscr").fail_more()
    snap = await _ask(_graph(ranker, fas), _question(["dscr", "adscr", "llcr"]))
    text = snap.values["draft"]
    assert all(_table(key) in text for key in ("dscr", "adscr", "llcr"))
    assert "metrics_clm_failed" in snap.values["gaps"]


# --- пауза несёт оставшийся список --------------------------------------------------------------


async def test_the_menu_answer_counts_the_second_and_the_third() -> None:
    fas = _fas()
    # Первый показатель роутер не уверенно разделил между DSCR и ADSCR: меню. Все три названы.
    ranker = (
        FakeRanker()
        .push("books", BOOKS)
        .push_route(
            "metric",
            then="metric",
            metric="dscr",
            metric_probabilities={"dscr": 0.40, "adscr": 0.30},
        )
    )
    graph = _graph(ranker, fas)
    snap = await _ask(graph, "Покажи DSCR, LLCR и PLCR за 2016")
    assert snap.values["ask"]["kind"] == "metric_pick"
    # Пауза несёт список, а не ``metric2``; выбранный человеком уйдёт из него при продолжении.
    assert snap.values["ask"]["metrics"] == ["dscr", "llcr", "plcr"]
    assert "metric2" not in snap.values["ask"]
    snap = await _reply(graph, "1")
    text = snap.values["draft"]
    assert _ratio_metrics(fas) == [["dscr"], ["llcr", "plcr"]]
    for key in ("dscr", "llcr", "plcr"):
        assert _table(key) in text
    assert snap.values["gaps"] == []
    assert snap.values["satisfactory"] is True


async def test_the_service_question_on_the_first_metric_keeps_the_rest_in_the_pause() -> None:
    fas = _fas()
    fas.analyses["dscr"] = _missing("dscr")
    fas.question_list = [_concept_question("dscr")]
    fas.after_decision["dscr"] = _analysis("dscr", 9.5, ("Outputs!Z1", "Outputs!Z2"), ("5", "6"))
    ranker = _ranker("dscr")
    graph = _graph(ranker, fas)
    snap = await _ask(graph, _question(["dscr", "adscr", "llcr"]))
    assert snap.next == ("ask_user",)
    assert snap.values["ask"]["metrics"] == ["adscr", "llcr"]
    assert snap.values["ask"]["then"] == "metric" or "then" not in snap.values["ask"]
    snap = await _reply(graph, "1")
    text = snap.values["draft"]
    assert _table("dscr") in text and _table("adscr") in text and _table("llcr") in text
    assert _ratio_metrics(fas)[-1] == ["adscr", "llcr"]
    assert snap.values["gaps"] == []


async def test_a_pause_saved_in_the_old_format_reads_metric2_as_one_item(
    caplog: pytest.LogCaptureFixture,
) -> None:
    fas = _fas()
    ranker = (
        FakeRanker()
        .push("books", BOOKS)
        .push_route(
            "metric",
            then="metric",
            metric="dscr",
            metric_probabilities={"dscr": 0.40, "adscr": 0.30},
        )
    )
    graph = _graph(ranker, fas)
    snap = await _ask(graph, "Покажи DSCR за 2016, и ещё один показатель")
    # Пауза из Redis до перехода на список: ``metric2`` вместо ``metrics``.
    ask = {k: v for k, v in snap.values["ask"].items() if k != "metrics"}
    await graph.aupdate_state(run_config("t"), {"ask": {**ask, "then": "metric", "metric2": "icr"}})
    snap = await _reply(graph, "1")
    assert _table("dscr") in snap.values["draft"] and _table("icr") in snap.values["draft"]
    assert _ratio_metrics(fas) == [["dscr"], ["icr"]]
    assert "ask legacy metric2 read as metrics count=1" in _lines(caplog)


# --- один общий вызов ratios и показатели, которым нужен свой -----------------------------


async def test_the_rest_is_one_ratios_call_and_each_answer_keeps_its_own_warnings() -> None:
    fas = _fas()
    for key in ("adscr", "llcr"):
        fas.analyses[key]["warnings"] = [{"code": f"w_{key}", "params": {"metric": key}}]
    snap = await _ask(_graph(_ranker("dscr"), fas), _question(["dscr", "adscr", "llcr"]))
    assert _ratio_metrics(fas) == [["dscr"], ["adscr", "llcr"]]
    codes = {(w.get("metric"), w.get("code")) for w in snap.values["warnings"]}
    # Предупреждение показателя не достаётся соседу.
    assert ("adscr", "w_adscr") in codes and ("llcr", "w_llcr") in codes
    assert ("llcr", "w_adscr") not in codes and ("adscr", "w_llcr") not in codes


async def test_a_metric_with_a_service_question_gets_its_own_call_after_the_list(
    caplog: pytest.LogCaptureFixture,
) -> None:
    # ``needs_input`` общего ответа не привязан к показателю: показатель без значений при
    # непустом ``needs_input`` считается отдельным вызовом, чтобы вопрос сервиса был про него.
    fas = _fas()
    fas.analyses["adscr"] = _missing("adscr")
    snap = await _ask(_graph(_ranker("dscr"), fas), _question(["dscr", "adscr", "plcr"]))
    text = snap.values["draft"]
    assert _ratio_metrics(fas) == [["dscr"], ["adscr", "plcr"], ["adscr"]]
    assert _table("dscr") in text and _table("plcr") in text
    assert "Чтобы посчитать adscr, сервису анализа не хватает: cfads." in text
    assert "missing_input:cfads" in snap.values["gaps"]
    assert snap.values["satisfactory"] is False
    cited = {item["cell"] for item in snap.values["citations"]}
    assert {"A1", "A2", "A31", "A32"} <= cited
    assert "router then_metric batch single metric=adscr reason=needs_input" in _lines(caplog)


async def test_a_failed_list_call_falls_back_to_one_call_per_metric(
    caplog: pytest.LogCaptureFixture,
) -> None:
    class FailingList(FakeFas):
        async def ratios(self, user, job_id, metrics, *, key):  # type: ignore[no-untyped-def]
            if len(metrics) > 1 or metrics == ["adscr"]:
                await super().ratios(user, job_id, metrics, key=key)
                raise FasError(500, "internal")
            return await super().ratios(user, job_id, metrics, key=key)

    fas = FailingList()
    donor = _fas()
    fas.metrics, fas.analyses = donor.metrics, donor.analyses
    snap = await _ask(_graph(_ranker("dscr"), fas), _question(["dscr", "adscr", "plcr"]))
    text = snap.values["draft"]
    # Список не вышел: каждый считается сам, сбой одного не отменяет остальных.
    assert _ratio_metrics(fas) == [["dscr"], ["adscr", "plcr"], ["adscr"], ["plcr"]]
    assert _table("dscr") in text and _table("plcr") in text
    assert "Посчитать adscr не удалось: сервис анализа ответил ошибкой." in text
    assert "metric_failed:adscr" in snap.values["gaps"]
    assert snap.values["satisfactory"] is False
    warnings = _warnings(caplog)
    assert "router then_metric batch failed metrics=2 status=500 code=internal fallback=single" in (
        warnings
    )
    assert "router then_metric failed metric=adscr status=500 code=internal" in warnings


async def test_a_list_answer_not_by_contract_falls_back_to_one_call_per_metric(
    caplog: pytest.LogCaptureFixture,
) -> None:
    class BadList(FakeFas):
        async def ratios(self, user, job_id, metrics, *, key):  # type: ignore[no-untyped-def]
            answer = await super().ratios(user, job_id, metrics, key=key)
            if len(metrics) > 1:
                return {**answer, "result_data": {"ratios": [{"metric": "zzz"}]}}
            return answer

    fas = BadList()
    donor = _fas()
    fas.metrics, fas.analyses = donor.metrics, donor.analyses
    snap = await _ask(_graph(_ranker("dscr"), fas), _question(["dscr", "adscr", "plcr"]))
    assert _ratio_metrics(fas) == [["dscr"], ["adscr", "plcr"], ["adscr"], ["plcr"]]
    assert all(_table(key) in snap.values["draft"] for key in ("dscr", "adscr", "plcr"))
    assert "router then_metric batch bad_body metrics=2 fallback=single" in _warnings(caplog)


async def test_one_of_three_that_the_service_failed_on_is_named_and_gapped_single() -> None:
    # Два показателя после первого: список не используется, ошибка — у одного показателя.
    class FailingOne(FakeFas):
        async def ratios(self, user, job_id, metrics, *, key):  # type: ignore[no-untyped-def]
            if metrics == ["adscr"]:
                raise FasError(500, "internal")
            return await super().ratios(user, job_id, metrics, key=key)

    fas = FailingOne()
    donor = _fas()
    fas.metrics, fas.analyses = donor.metrics, donor.analyses
    snap = await _ask(_graph(_ranker("dscr"), fas), _question(["dscr", "adscr"]))
    assert _table("dscr") in snap.values["draft"]
    assert "metric_failed:adscr" in snap.values["gaps"]
    assert snap.values["satisfactory"] is False


# --- режим «почему» список не считает, но называет -----------------------------------------------


async def test_the_why_mode_counts_every_metric_and_names_the_breakdown_it_did_not_build() -> None:
    from tests import test_why_metric as why

    fas = why._fas()
    fas.add_metric("icr", "Коэффициент покрытия процентов")
    fas.analyses["icr"] = _analysis("icr", 3.25, ("Outputs!U30", "Outputs!U31"), ("260", "80"))
    ranker = FakeRanker().push("books", BOOKS).push_route("metric", then="why", metric=why.METRIC)
    snap = await why._ask(fas, "Почему net_debt_ebitda такой и какой ICR?", ranker, ScriptedModel())
    text = snap.values["draft"]
    # Шаг 9: у каждой части свой разбор в пределах бюджета. Первому он есть, у ICR — значения и
    # названная причина, почему разбора нет (на второй разбор не хватает времени хода).
    assert "Разбор «почему» для icr не строил" in text
    assert "trace_chain:icr:skipped" in snap.values["gaps"]
    assert _ratio_metrics(fas) == [[why.METRIC], ["icr"]]
    assert "metrics_not_shown:icr" not in snap.values["gaps"]
    assert snap.values["satisfactory"] is False
