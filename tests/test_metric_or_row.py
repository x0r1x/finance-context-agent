"""Меню «показатель или строка?» (фаза 6б, шаг 4; docs/architecture.md §8).

Книги и вопросы синтетические: не из tune3 и не из tune4.
"""

from __future__ import annotations

import logging
from typing import Any

import httpx
import pytest

from finance_context_agent import graph as graph_module
from finance_context_agent.clients.fas import FasError
from finance_context_agent.clients.parser import ParserError
from finance_context_agent.routing import (
    ROUTE_PICK,
    metric_or_row_ask,
    metric_or_row_labels,
    metric_or_row_text,
)
from tests.fakes import FakeFas, FakeParser, FakeRanker, ScriptedModel, catalog_row, observation
from tests.test_router import BOOKS, JOB, _ask, _fas, _graph, _lines, _reply

_MENU = "router metric_or_row menu metric=%s rows=%d"


@pytest.fixture(autouse=True)
def _capture(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.INFO, logger="finance_context_agent")


def _book(*rows: tuple[str, str, str]) -> FakeParser:
    """Книга: ``(ключ, подпись, значение 2015)``; у каждой строки одна ячейка."""
    parser = FakeParser()
    parser.axes = [{"id": "forecast", "periods": [{"period_key": "2016"}]}]
    parser.rows[JOB] = [catalog_row(key, label, concept=None) for key, label, _ in rows]
    for number, (key, label, value) in enumerate(rows, start=5):
        parser.observations[(JOB, key)] = [
            observation(key, "2016", value, f"B{number}", label=label)
        ]
    return parser


def _router(metric: str = "dscr", **route: Any) -> FakeRanker:
    return FakeRanker().push("books", BOOKS).push_route("metric", metric=metric, **route)


def _calls(ranker: FakeRanker) -> int:
    return len(ranker.calls)


def _options(snap: Any) -> list[tuple[str, str]]:
    return [(item["kind"], item["label"]) for item in snap.values["ask"]["options"]]


DSCR_ROW = ("dscr_min", "DSCR covenant minimum", "1.25")
DSCR_TARGET = ("dscr_tgt", "DSCR target", "1.40")
ASK_ROW = "Покажи DSCR covenant minimum за 2016"
ASK_BOTH = "Покажи DSCR covenant minimum и DSCR target за 2016"


# --- Правило: слова вопроса называют строку, в подписи которой есть имя показателя -----------


async def test_a_named_row_with_the_metric_name_asks_which_one(
    caplog: pytest.LogCaptureFixture,
) -> None:
    graph = _graph(_router(), fas=_fas(), parser=_book(DSCR_ROW))
    snap = await _ask(graph, ASK_ROW)
    assert snap.next == ("ask_user",)
    ask = snap.values["ask"]
    assert ask["kind"] == ROUTE_PICK
    assert _options(snap) == [
        ("metric", "посчитать показатель DSCR (сервис анализа)"),
        ("row", "показать строку «DSCR covenant minimum» из книги"),
    ]
    assert ask["options"][0]["metric"] == "dscr"
    assert ask["options"][1]["row"] == "DSCR covenant minimum"
    assert snap.values["user_question"].startswith("Вопрос можно понять по-разному.")
    assert "router metric_or_row menu metric=dscr rows=1" in _lines(caplog)
    # Показатель не посчитан до выбора человека.
    assert snap.values["steps"] == []


async def test_a_single_option_path_menu_asks_metric_or_row_like_a_take() -> None:
    # Меню пути из одного пункта — принятие (``effective_act``): тот же вопрос про строку.
    ranker = FakeRanker().push("books", BOOKS).push_route(
        "metric", metric="dscr", kind_probabilities={"metric": 0.50, "other": 0.20}
    )
    graph = _graph(ranker, fas=_fas(), parser=_book(DSCR_ROW))
    snap = await _ask(graph, ASK_ROW)
    assert snap.next == ("ask_user",)
    assert snap.values["ask"]["kind"] == ROUTE_PICK
    assert [kind for kind, _ in _options(snap)] == ["metric", "row"]


async def test_the_menu_is_asked_without_the_model_and_without_a_second_clm_question() -> None:
    ranker = _router()
    model = ScriptedModel()
    graph = _graph(ranker, model=model, fas=_fas(), parser=_book(DSCR_ROW))
    await _ask(graph, ASK_ROW)
    assert model.seen == []
    # Проверка темы, роутер и шаг цикла «какой ещё показатель» («больше нет»): меню строится без
    # вопросов CLM сверх них.
    assert _calls(ranker) == 3


async def test_two_named_rows_with_the_name_are_two_lines_and_the_metric() -> None:
    graph = _graph(_router(), fas=_fas(), parser=_book(DSCR_ROW, DSCR_TARGET))
    snap = await _ask(graph, ASK_BOTH)
    assert _options(snap) == [
        ("metric", "посчитать показатель DSCR (сервис анализа)"),
        ("row", "показать строку «DSCR covenant minimum» из книги"),
        ("row", "показать строку «DSCR target» из книги"),
    ]


async def test_rows_with_one_label_are_one_line() -> None:
    parser = _book(DSCR_ROW)
    parser.rows[JOB].append(catalog_row("dscr_min2", DSCR_ROW[1], sheet="Other", concept=None))
    snap = await _ask(_graph(_router(), fas=_fas(), parser=parser), ASK_ROW)
    assert [kind for kind, _label in _options(snap)] == ["metric", "row"]


async def test_the_menu_has_no_more_row_lines_than_the_menu_cap(
    caplog: pytest.LogCaptureFixture,
) -> None:
    words = ["alpha", "beta", "gamma", "delta", "epsilon", "zeta", "eta", "theta", "iota", "kappa"]
    rows = [(f"r{n}", f"DSCR {word}", str(n)) for n, word in enumerate(words)]
    question = "Покажи " + ", ".join(f"DSCR {word}" for word in words)
    snap = await _ask(_graph(_router(), fas=_fas(), parser=_book(*rows)), question)
    kinds = [kind for kind, _label in _options(snap)]
    assert kinds == ["metric", *["row"] * 8]
    assert "router metric_or_row menu metric=dscr rows=8" in _lines(caplog)
    assert "router metric_or_row truncated total=10 cap=8" in [
        r.getMessage() for r in caplog.records if r.levelno == logging.WARNING
    ]
    assert "И ещё 2 строк с этим именем: назовите строку точнее." in snap.values["user_question"]


async def test_the_first_part_of_a_name_with_an_underscore_is_a_name_too() -> None:
    # Показатель dscr_min называется ещё и DSCR: строка «DSCR target» — его строка.
    fas = (
        FakeFas()
        .add_metric("dscr", "DSCR: коэффициент покрытия")
        .add_metric("dscr_min", "DSCR_MIN: минимальный коэффициент покрытия")
    )
    ranker = _router(metric="dscr_min")
    snap = await _ask(_graph(ranker, fas=fas, parser=_book(DSCR_TARGET)), "Покажи DSCR target")
    assert _options(snap)[0][0] == "metric"
    assert "DSCR_MIN" in _options(snap)[0][1]
    assert _options(snap)[1] == ("row", "показать строку «DSCR target» из книги")


# --- Ловушки: правило молчит, ответ идёт показателем как раньше -------------------------------


async def test_a_metric_without_a_row_of_that_name_is_answered_at_once(
    caplog: pytest.LogCaptureFixture,
) -> None:
    graph = _graph(_router(), fas=_fas(), parser=_book(("rev", "Revenue 2015", "9")))
    snap = await _ask(graph, "Какой DSCR за 2016?")
    assert snap.next == ()
    assert snap.values["draft"].startswith("dscr\n\n| Период | Значение |")
    assert "router metric_or_row skipped reason=no_named_row catalog=1 named=0" in _lines(caplog)
    assert _MENU % ("dscr", 1) not in _lines(caplog)


async def test_a_row_with_the_name_that_the_question_does_not_name_is_not_asked(
    caplog: pytest.LogCaptureFixture,
) -> None:
    graph = _graph(_router(), fas=_fas(), parser=_book(DSCR_ROW))
    snap = await _ask(graph, "Какой DSCR за 2016?")
    assert snap.next == ()
    assert snap.values["draft"].startswith("dscr\n\n| Период | Значение |")
    assert "router metric_or_row skipped reason=no_named_row catalog=1 named=0" in _lines(caplog)


async def test_a_named_row_without_the_metric_name_is_not_asked(
    caplog: pytest.LogCaptureFixture,
) -> None:
    fas = _fas().add_metric("gross_margin", "Валовая маржа")
    # Показатель «назван по смыслу» (CLM): дальше его отсекает только подпись строки.
    ranker = _router(metric="gross_margin").push_answers(
        {"named": ("yes", {"yes": 0.7, "no": 0.3})}
    )
    graph = _graph(ranker, fas=fas, parser=_book(("rev", "Revenue 2028", "9")))
    snap = await _ask(graph, "Покажи Revenue 2028")
    assert snap.values["ask"] == {}
    # Названа и строка, и показатель: обе части отвечает смешанный путь, меню не нужно (шаг 6).
    assert "router metric_or_row skipped reason=mixed catalog=1 named=1" in _lines(caplog)


async def test_an_unsure_router_keeps_the_ordinary_path_menu(
    caplog: pytest.LogCaptureFixture,
) -> None:
    unsure = {"metric": 0.40, "row": 0.35, "overview": 0.10, "other": 0.05}
    ranker = _router(kind_probabilities=unsure)
    graph = _graph(ranker, fas=_fas(), parser=_book(DSCR_ROW))
    snap = await _ask(graph, ASK_ROW)
    assert _options(snap) == [("metric", "значение показателя"), ("row", "значение строки")]
    assert not any("metric_or_row" in line for line in _lines(caplog))


async def test_a_metric_that_is_not_taken_is_not_asked_about_rows(
    caplog: pytest.LogCaptureFixture,
) -> None:
    ranker = _router(metric_probabilities={"dscr": 0.42, "icr": 0.40})
    graph = _graph(ranker, fas=_fas(), parser=_book(DSCR_ROW))
    snap = await _ask(graph, ASK_ROW)
    # Меню показателей роутера, а не меню «показатель или строка».
    assert snap.values["ask"]["kind"] == "metric_pick"
    assert "router metric_or_row skipped reason=metric_not_taken catalog=0 named=0" in _lines(
        caplog
    )


async def test_other_kinds_do_not_look_for_rows() -> None:
    ranker = FakeRanker().push("books", BOOKS).push_route("row", metric="dscr")
    parser = _book(DSCR_ROW)
    snap = await _ask(_graph(ranker, fas=_fas(), parser=parser), ASK_ROW)
    assert snap.next == ()
    assert "1.25" in snap.values["draft"]


async def test_a_catalog_that_does_not_load_is_a_warning_and_the_metric_answers(
    caplog: pytest.LogCaptureFixture,
) -> None:
    parser = _book(DSCR_ROW)

    async def broken(job_id: str) -> list[dict[str, Any]]:
        raise ParserError(500, "internal")

    parser.list_rows = broken  # type: ignore[method-assign]
    snap = await _ask(_graph(_router(), fas=_fas(), parser=parser), ASK_ROW)
    assert snap.values["draft"].startswith("dscr: минимум — 1.88 (период: 2016).")
    assert "\n\ndscr\n\n| Период | Значение |" in snap.values["draft"]
    warnings = [r.getMessage() for r in caplog.records if r.levelno >= logging.WARNING]
    assert (
        "router metric_or_row skipped reason=rows_unavailable status=500 code=internal "
        "catalog=0 named=0"
    ) in warnings


# --- После выбора -----------------------------------------------------------------------------


async def test_choosing_the_row_answers_with_the_row() -> None:
    graph = _graph(_router(), fas=_fas(), parser=_book(DSCR_ROW))
    await _ask(graph, ASK_ROW)
    snap = await _reply(graph, "2")
    assert "1.25" in snap.values["draft"]
    assert not snap.values["draft"].startswith("dscr")
    assert snap.values["ask"] == {}
    assert snap.values["route"] == {}


async def test_choosing_the_row_by_its_label_reads_that_row_only() -> None:
    graph = _graph(_router(), fas=_fas(), parser=_book(DSCR_ROW, DSCR_TARGET))
    await _ask(graph, ASK_BOTH)
    snap = await _reply(graph, "3")
    # Подпись передана полем route, а не найдена по вопросу заново: вопрос называет обе строки.
    assert "1.40" in snap.values["draft"]
    assert "1.25" not in snap.values["draft"]


async def test_choosing_the_metric_answers_with_that_metric_without_asking_the_clm_again() -> None:
    ranker = _router()
    graph = _graph(ranker, fas=_fas(), parser=_book(DSCR_ROW))
    await _ask(graph, ASK_ROW)
    before = _calls(ranker)
    snap = await _reply(graph, "1")
    assert snap.values["draft"].startswith("dscr: минимум — 1.88 (период: 2016).")
    assert "\n\ndscr\n\n| Период | Значение |" in snap.values["draft"]
    assert "1.88" in snap.values["draft"]
    assert _calls(ranker) == before
    assert snap.values["ask"] == {}


async def test_the_metric_chosen_by_the_router_is_kept_even_if_the_question_names_another() -> None:
    # Роутер взял dscr; человек выбрал «показатель»: считается dscr, а не то, что назвал бы CLM.
    ranker = _router()
    graph = _graph(ranker, fas=_fas(), parser=_book(DSCR_ROW))
    await _ask(graph, ASK_ROW)
    snap = await _reply(graph, "1")
    assert snap.values["steps"][0]["metric"] == "dscr"


async def test_the_metric_by_its_name_is_a_choice() -> None:
    graph = _graph(_router(), fas=_fas(), parser=_book(DSCR_ROW))
    await _ask(graph, ASK_ROW)
    snap = await _reply(graph, "dscr")
    assert snap.values["draft"].startswith("dscr: минимум — 1.88 (период: 2016).")
    assert "\n\ndscr\n\n| Период | Значение |" in snap.values["draft"]


async def test_zero_closes_the_menu_like_the_path_menu() -> None:
    graph = _graph(_router(), fas=_fas(), parser=_book(DSCR_ROW))
    await _ask(graph, ASK_ROW)
    snap = await _reply(graph, "0")
    assert snap.values["draft"].startswith("Понял: ни один вариант не подходит.")


async def test_the_choice_lives_one_turn(caplog: pytest.LogCaptureFixture) -> None:
    ranker = _router()
    graph = _graph(ranker, fas=_fas(), parser=_book(DSCR_ROW))
    await _ask(graph, ASK_ROW)
    snap = await _reply(graph, "2")
    assert snap.values["route"] == {}
    # Следующий вопрос снова идёт через роутер, и выбор прошлого хода не действует.
    # Прошлый ход есть: перед роутером CLM спрашивают, продолжает ли вопрос прошлый.
    ranker.push("books", BOOKS).push_answers({"follow": ("no", {"no": 0.9})})
    ranker.push_route("metric", metric="dscr")
    again = await _ask(graph, ASK_ROW)
    assert again.next == ("ask_user",)
    assert again.values["ask"]["options"][0]["metric"] == "dscr"


async def test_a_second_part_lost_by_choosing_the_row_is_named_and_the_answer_is_not_good(
    caplog: pytest.LogCaptureFixture,
) -> None:
    ranker = _router(then="why")
    graph = _graph(ranker, fas=_fas(), parser=_book(DSCR_ROW))
    snap = await _ask(graph, ASK_ROW + " и почему")
    assert snap.values["ask"]["then"] == "why"
    snap = await _reply(graph, "2")
    # Строка показана, а «почему» не выполнено: об этом сказано словами, и это gap.
    assert "1.25" in snap.values["draft"]
    assert "Почему — не разобрал: вы выбрали путь без показателя." in snap.values["draft"]
    assert "then_unanswered:why" in snap.values["gaps"]
    assert snap.values["satisfactory"] is False
    warnings = [r.getMessage() for r in caplog.records if r.levelno >= logging.WARNING]
    assert "router why unanswered reason=path_chosen" in warnings


async def test_a_second_metric_lost_by_choosing_the_row_is_named() -> None:
    ranker = _router(then="metric")
    graph = _graph(ranker, fas=_fas(), parser=_book(DSCR_ROW))
    await _ask(graph, ASK_ROW + " и ICR")
    snap = await _reply(graph, "2")
    assert "1.25" in snap.values["draft"]
    assert "Вторую часть вопроса спросите отдельно." in snap.values["draft"]
    assert "then_unanswered:metric" in snap.values["gaps"]
    assert snap.values["satisfactory"] is False


async def test_without_a_second_part_choosing_the_row_leaves_no_gap() -> None:
    graph = _graph(_router(), fas=_fas(), parser=_book(DSCR_ROW))
    await _ask(graph, ASK_ROW)
    snap = await _reply(graph, "2")
    assert not any(gap.startswith("then_unanswered") for gap in snap.values["gaps"])
    assert "вы выбрали путь без показателя" not in snap.values["draft"]


async def test_the_ordinary_path_menu_also_names_a_lost_second_part() -> None:
    # Меню пути (роутер не уверен): выбран путь без показателя при then=why и при metric2.
    unsure = {"metric": 0.40, "row": 0.35, "overview": 0.10, "other": 0.05}
    for then, metric2, gap in (("why", None, "why"), ("metric", "icr", "metric")):
        ranker = _router(kind_probabilities=unsure, then=then, metric2=metric2)
        graph = _graph(ranker, fas=_fas(), parser=_book(DSCR_ROW))
        await _ask(graph, ASK_ROW)
        snap = await _reply(graph, "2")
        assert f"then_unanswered:{gap}" in snap.values["gaps"], then
        assert snap.values["satisfactory"] is False, then


async def test_the_ordinary_path_menu_with_no_second_part_leaves_no_gap() -> None:
    unsure = {"metric": 0.40, "row": 0.35, "overview": 0.10, "other": 0.05}
    graph = _graph(_router(kind_probabilities=unsure), fas=_fas(), parser=_book(DSCR_ROW))
    await _ask(graph, ASK_ROW)
    snap = await _reply(graph, "2")
    assert not any(gap.startswith("then_unanswered") for gap in snap.values["gaps"])


# --- why и compare с показателем: то же меню --------------------------------------------------


async def _menu_of(kind: str, then: str) -> tuple[Any, dict[str, Any]]:
    ranker = FakeRanker().push("books", BOOKS).push_route(kind, metric="dscr", then=then)
    graph = _graph(ranker, fas=_fas(), parser=_book(DSCR_ROW))
    snap = await _ask(graph, ASK_ROW)
    return graph, snap.values


@pytest.mark.parametrize("mode", ["why", "compare"])
async def test_the_kind_and_the_metric_with_then_give_one_menu(mode: str) -> None:
    _graph_a, by_kind = await _menu_of(mode, "none")
    _graph_b, by_then = await _menu_of("metric", mode)
    assert by_kind["user_question"] == by_then["user_question"]
    assert by_kind["ask"] == by_then["ask"]
    assert by_kind["ask"]["then"] == mode
    assert by_kind["steps"] == []


@pytest.mark.parametrize("mode", ["why", "compare"])
async def test_the_row_chosen_after_why_or_compare_names_the_mode_not_done(mode: str) -> None:
    graph, _values = await _menu_of(mode, "none")
    snap = await _reply(graph, "2")
    assert "1.25" in snap.values["draft"]
    assert f"then_unanswered:{mode}" in snap.values["gaps"]
    assert snap.values["satisfactory"] is False


async def test_why_with_another_second_part_keeps_the_ordinary_path(
    caplog: pytest.LogCaptureFixture,
) -> None:
    # Меню несёт одну вторую часть, и это сам вид: «и сравни» сверх «почему» меню не унесёт.
    ranker = FakeRanker().push("books", BOOKS).push_route("why", metric="dscr", then="compare")
    fas = _fas()
    fas.trace_error = FasError(409, "unsupported_builder_shape")
    graph = _graph(ranker, fas=fas, parser=_book(DSCR_ROW))
    snap = await _ask(graph, ASK_ROW)
    assert snap.values["ask"] == {} or snap.values["ask"].get("kind") != ROUTE_PICK
    assert (
        "router metric_or_row skipped reason=second_part_not_carried kind=why then=compare "
        "catalog=0 named=0"
    ) in _lines(caplog)


# --- Пропуск меню: причина и счётчики ---------------------------------------------------------


async def test_a_metric_missing_from_the_catalog_is_a_warning(
    caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Роутер выбирает показатель из каталога хода, так что такого быть не должно: проверяем ветку
    # подменой ответа роутера (ключ взят, а каталога под ним нет).
    original = graph_module.route_question

    async def without_definition(*args: Any, **kwargs: Any) -> Any:
        route = await original(*args, **kwargs)
        route.definitions.pop("dscr", None)
        return route

    monkeypatch.setattr(graph_module, "route_question", without_definition)
    graph = _graph(_router(), fas=_fas(), parser=_book(DSCR_ROW))
    await _ask(graph, ASK_ROW)
    warnings = [r.getMessage() for r in caplog.records if r.levelno >= logging.WARNING]
    assert (
        "router metric_or_row skipped reason=metric_not_in_definitions catalog=0 named=0"
        in warnings
    )


# --- Чистое правило ---------------------------------------------------------------------------


def _rows(*labels: str) -> list[dict[str, Any]]:
    return [{"label": label} for label in labels]


def test_the_rule_compares_without_case_and_takes_the_first_part_of_the_name() -> None:
    criteria = {"dscr_min": "DSCR_MIN: минимальный коэффициент"}
    rows = _rows("dscr target", "Revenue")
    labels, reason = metric_or_row_labels(criteria, "dscr_min", rows, known=["dscr", "dscr_min"])
    assert (labels, reason) == (["dscr target"], "")


def test_the_first_part_of_a_name_counts_only_if_it_is_a_metric_of_the_catalog() -> None:
    criteria = {"dscr_min": "DSCR_MIN: минимальный коэффициент"}
    assert metric_or_row_labels(criteria, "dscr_min", _rows("DSCR target"), known=["dscr_min"]) == (
        [],
        "name_not_in_label",
    )


def test_the_rule_names_why_it_is_silent() -> None:
    criteria = {"dscr": "DSCR: коэффициент"}
    assert metric_or_row_labels(criteria, "dscr", []) == ([], "no_named_row")
    assert metric_or_row_labels(criteria, "dscr", _rows("Revenue")) == ([], "name_not_in_label")


def test_the_rule_gives_each_label_once() -> None:
    criteria = {"dscr": "DSCR: коэффициент"}
    rows = _rows("DSCR a", "DSCR a", "DSCR b", "DSCR c")
    assert metric_or_row_labels(criteria, "dscr", rows) == (["DSCR a", "DSCR b", "DSCR c"], "")


@pytest.mark.parametrize(
    ("metric", "definition", "label"),
    [
        ("ev", "EV: стоимость предприятия", "Revenue"),
        ("ev", "EV: стоимость предприятия", "Devices"),
        ("net_debt", "NET_DEBT: чистый долг", "Net income"),
        ("irr", "IRR: внутренняя норма доходности", "Firrmware"),
        ("dscr", "DSCR: коэффициент", "DSCRs total"),
    ],
)
def test_the_name_is_a_whole_word_not_a_piece_of_one(
    metric: str, definition: str, label: str
) -> None:
    labels, reason = metric_or_row_labels(
        {metric: definition}, metric, _rows(label), known=[metric]
    )
    assert (labels, reason) == ([], "name_not_in_label")


@pytest.mark.parametrize(
    ("metric", "definition", "label"),
    [
        ("net_debt", "NET_DEBT: чистый долг", "Net debt / EBITDA"),
        ("dscr", "DSCR: коэффициент", "DSCR-P50"),
        ("dscr", "DSCR: коэффициент", "DSCR_min"),
        ("dscr", "DSCR: коэффициент", "Покрытие (DSCR)"),
        ("ev", "EV: стоимость предприятия", "EV / EBITDA"),
    ],
)
def test_the_name_in_a_label_with_punctuation_is_found(
    metric: str, definition: str, label: str
) -> None:
    labels, _reason = metric_or_row_labels({metric: definition}, metric, _rows(label))
    assert labels == [label]


def test_the_ask_cuts_the_rows_and_says_how_many_are_left() -> None:
    criteria = {"dscr": "DSCR: коэффициент"}
    labels = [f"DSCR {n}" for n in range(11)]
    ask = metric_or_row_ask(criteria, "dscr", labels, cap=8)
    assert [item["kind"] for item in ask["options"]] == ["metric", *["row"] * 8]
    assert ask["more"] == 3
    assert "И ещё 3 строк с этим именем: назовите строку точнее." in metric_or_row_text(ask)
    full = metric_or_row_ask(criteria, "dscr", labels[:8], cap=8)
    assert "more" not in full
    assert "И ещё" not in metric_or_row_text(full)


# --- Выбор, который за время паузы устарел ----------------------------------------------------


async def test_a_metric_that_left_the_catalog_during_the_pause_is_chosen_again(
    caplog: pytest.LogCaptureFixture,
) -> None:
    fas = _fas()
    ranker = _router()
    graph = _graph(ranker, fas=fas, parser=_book(DSCR_ROW))
    await _ask(graph, ASK_ROW)
    del fas.metrics["dscr"]
    ranker.push_metric("icr", {"icr": 0.90})
    ranker.push_answers({"named": ("yes", {"yes": 0.9, "no": 0.1})})
    snap = await _reply(graph, "1")
    assert snap.values["steps"][0]["metric"] == "icr"
    assert "metric preset unknown metric=dscr fallback=clm" in [
        r.getMessage() for r in caplog.records if r.levelno >= logging.WARNING
    ]


async def test_a_row_that_left_the_book_during_the_pause_is_searched_by_words(
    caplog: pytest.LogCaptureFixture,
) -> None:
    parser = _book(DSCR_ROW)
    model = ScriptedModel().push_text("Не нашёл.")
    graph = _graph(_router(), model=model, fas=_fas(), parser=parser)
    await _ask(graph, ASK_ROW)
    parser.rows[JOB] = [catalog_row("rev", "Revenue", concept=None)]
    await _reply(graph, "2")
    assert "row chosen from menu missing fallback=search" in [
        r.getMessage() for r in caplog.records if r.levelno >= logging.WARNING
    ]


def test_rows_labeled_gives_live_rows_of_that_label_only() -> None:
    from finance_context_agent.select import rows_labeled

    live = catalog_row("a", "DSCR target", concept=None)
    other_sheet = catalog_row("b", " DSCR target ", sheet="Other", concept=None)
    hidden = {**catalog_row("c", "DSCR target", concept=None), "hidden": True}
    excluded = {**catalog_row("d", "DSCR target", concept=None), "disposition": "excluded"}
    different = catalog_row("e", "DSCR target 2", concept=None)
    found = rows_labeled([live, other_sheet, hidden, excluded, different], "DSCR target")
    assert [row["row_key"] for row in found] == ["a", "b"]


async def test_the_menu_header_names_no_number_of_ways() -> None:
    graph = _graph(_router(), fas=_fas(), parser=_book(DSCR_ROW, DSCR_TARGET))
    snap = await _ask(graph, ASK_BOTH)
    assert snap.values["user_question"].startswith("Вопрос можно понять по-разному. Выберите:")
    assert "двумя" not in snap.values["user_question"]


_RAW_ERRORS = [httpx.ReadTimeout("t"), httpx.ConnectError("c"), ValueError("j")]


@pytest.mark.parametrize("error", _RAW_ERRORS)
async def test_a_raw_network_error_of_the_catalog_is_a_warning_and_the_metric_answers(
    error: Exception, caplog: pytest.LogCaptureFixture
) -> None:
    # ``ParserClient._get`` не оборачивает ошибки httpx и разбор JSON в ``ParserError``.
    parser = _book(DSCR_ROW)

    async def broken(job_id: str) -> list[dict[str, Any]]:
        raise error

    parser.list_rows = broken  # type: ignore[method-assign]
    snap = await _ask(_graph(_router(), fas=_fas(), parser=parser), ASK_ROW)
    assert snap.values["draft"].startswith("dscr: минимум — 1.88 (период: 2016).")
    assert "\n\ndscr\n\n| Период | Значение |" in snap.values["draft"]
    warnings = [r.getMessage() for r in caplog.records if r.levelno >= logging.WARNING]
    assert (
        f"router metric_or_row skipped reason=rows_unavailable error={type(error).__name__} "
        "catalog=0 named=0"
    ) in warnings


async def test_an_extra_metric_nobody_named_is_not_a_second_part(
    caplog: pytest.LogCaptureFixture,
) -> None:
    # Цикл «какой ещё» дописал ICR, которого в вопросе нет: проверка названности его отбросила,
    # и выбор строки ничего не теряет.
    ranker = _router(then="none")
    graph = _graph(ranker, fas=_fas(), parser=_book(DSCR_ROW))
    snap = await _ask(graph, ASK_ROW)
    assert "metrics" not in snap.values["ask"]
    snap = await _reply(graph, "2")
    assert "1.25" in snap.values["draft"]
    assert "спросите отдельно" not in snap.values["draft"]
    assert not any(gap.startswith("then_unanswered") for gap in snap.values["gaps"])
    assert not any("then unanswered" in line for line in _lines(caplog))


async def test_an_extra_metric_nobody_named_in_the_path_menu_is_not_a_second_part() -> None:
    unsure = {"metric": 0.40, "row": 0.35, "overview": 0.10, "other": 0.05}
    ranker = _router(kind_probabilities=unsure, then="none")
    graph = _graph(ranker, fas=_fas(), parser=_book(DSCR_ROW))
    snap = await _ask(graph, ASK_ROW)
    assert "metrics" not in snap.values["ask"]
    snap = await _reply(graph, "2")
    assert not any(gap.startswith("then_unanswered") for gap in snap.values["gaps"])
    assert "спросите отдельно" not in snap.values["draft"]


def test_the_second_part_is_a_then_of_the_known_kinds_only() -> None:
    from finance_context_agent.graph import _path_unmet

    assert _path_unmet("row", "none") is None
    assert _path_unmet("row", "") is None
    assert _path_unmet("row", "metric") == ("", "path_chosen", "metric")
    assert _path_unmet("row", "why") == ("why", "path_chosen", "")
    assert _path_unmet("row", "compare") == ("compare", "path_chosen", "")


async def test_zero_in_the_menu_closes_it_without_a_path() -> None:
    ranker = _router(then="why")
    fas = _fas()
    parser = _book(DSCR_ROW)
    model = ScriptedModel()
    graph = _graph(ranker, model=model, fas=fas, parser=parser)
    await _ask(graph, ASK_ROW + " и почему")
    calls = len(fas.ratio_calls)
    snap = await _reply(graph, "0")
    assert snap.values["draft"].startswith("Понял: ни один вариант не подходит.")
    assert snap.values["satisfactory"] is False
    assert "declined:route_pick" in snap.values["gaps"]
    assert snap.values["ask"] == {}
    assert model.seen == []
    assert len(fas.ratio_calls) == calls
