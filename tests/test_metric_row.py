"""Показатель и строка в одном вопросе; части и слоты (фаза 6в, шаг 6; docs/architecture.md §8).

Книги и вопросы синтетические. Ключи показателей — из каталога сервиса анализа
(``.tmp/fas_metrics_catalog.json``). Подписи строк повторяют подписи книг набора
(``.tmp/eval_catalog3.json``): «Total Revenue», «Net operating income», «Cash interest expense».
"""

from __future__ import annotations

import logging
from typing import Any

import pytest
from langgraph.checkpoint.memory import InMemorySaver

from finance_context_agent.clients.fas import FasError
from finance_context_agent.clients.parser import ParserError
from finance_context_agent.clients.registry import MemoryBookRegistry, owner_key
from finance_context_agent.graph import build_graph
from finance_context_agent.routing import (
    SLOT_BOOK,
    SLOT_PERIOD,
    MetricRest,
    SlotValue,
    Subject,
    bind_slot,
    book_spans,
    label_spans,
    period_values,
    rows_beside_metrics,
)
from finance_context_agent.settings import Settings
from tests.fakes import FakeFas, FakeParser, FakeRanker, ScriptedModel, catalog_row, observation
from tests.test_router import (
    BOOKS,
    JOB,
    _ask,
    _citation,
    _concept_question,
    _missing,
    _reply,
)

_CATALOG = {
    "dscr": "Коэффициент покрытия обслуживания долга",
    "icr": "Коэффициент покрытия процентов",
    "npv": "Чистая приведённая стоимость",
}
_YES = {"yes": 0.90, "no": 0.10}
_PERIODS = ("2026", "2030")
# Значения показателей по периодам и значения строк: у каждого свои, смешение было бы видно.
_VALUES = {"dscr": (1.26, 1.30), "icr": (2.26, 2.30), "npv": (3.26, 3.30)}
_ROWS = {
    "rev": ("Total Revenue", ("111", "333")),
    "noi": ("Net operating income", ("222", "444")),
    "int": ("Cash interest expense", ("555", "777")),
}


@pytest.fixture(autouse=True)
def _capture(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.INFO, logger="finance_context_agent")


def _lines(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [r.getMessage() for r in caplog.records]


def _warnings(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [r.getMessage() for r in caplog.records if r.levelno >= logging.WARNING]


def _analysis(metric: str, index: int, periods: tuple[str, ...] = _PERIODS) -> dict[str, Any]:
    ratios = []
    citations = []
    for number, period in enumerate(periods):
        cells = (f"Out!A{10 * index + number}", f"Out!B{10 * index + number}")
        ratios.append(
            {
                "metric": metric,
                "axis_id": "forecast",
                "period_id": period,
                "value_f": _VALUES[metric][number],
                "status": "computed",
                "cell_ids": list(cells),
            }
        )
        citations += [_citation(cells[0], "10", period), _citation(cells[1], "2", period)]
    return {
        "analysis_id": f"a-{metric}",
        "result_data": {"ratios": ratios},
        "citations": citations,
        "needs_input": [],
    }


def _fas() -> FakeFas:
    fas = FakeFas()
    for index, (key, text) in enumerate(_CATALOG.items()):
        fas.add_metric(key, text)
        fas.analyses[key] = _analysis(key, index)
    return fas


def _book(rows: tuple[str, ...] = ("rev", "noi", "int"), periods: tuple[str, ...] = _PERIODS):
    parser = FakeParser()
    parser.axes = [{"id": "forecast", "periods": [{"period_key": p} for p in periods]}]
    parser.rows[JOB] = [catalog_row(key, _ROWS[key][0], concept=None) for key in rows]
    for number, key in enumerate(rows, start=5):
        label, values = _ROWS[key]
        parser.observations[(JOB, key)] = [
            observation(
                key, period, values[_PERIODS.index(period)], f"B{number}{index}", label=label
            )
            for index, period in enumerate(periods)
        ]
    return parser


def _graph(ranker: FakeRanker, fas: FakeFas, parser: FakeParser | None = None, saver: Any = None):
    return build_graph(
        parser or _book(),
        ScriptedModel(),
        saver or InMemorySaver(),
        Settings(_env_file=None, router_enabled=True),
        registry=MemoryBookRegistry({owner_key("local", "local"): [JOB]}),
        ranker=ranker,
        fas=fas,
    )


def _ranker(first: str, more: list[str] | None = None, *, kind: str = "metric", **route: Any):
    return (
        FakeRanker()
        .push("books", BOOKS)
        .push_route(kind, then="metric" if more else "none", metric=first, more=more or [], **route)
    )


def _ratio_metrics(fas: FakeFas) -> list[list[str]]:
    return [call["metrics"] for call in fas.ratio_calls]


def _metric_part(text: str, key: str) -> str:
    """Таблица показателя: от его имени до следующего пустого блока после таблицы."""
    start = text.index(f"{key}\n\n| Период")
    return text[start : text.index("\n\n", text.index("| ---", start))]


# --- Часть = предмет + слоты: одно правило привязки (routing.bind_slot) ---


def _subjects(*items: tuple[str, int | None, int | None]) -> list[Subject]:
    return [Subject(key, "metric", start, end) for key, start, end in items]


def _values(*items: tuple[str, int]) -> list[SlotValue]:
    return [SlotValue(text, start, start + len(text)) for text, start in items]


def test_a_slot_value_after_the_part_is_its_own_and_a_group_shares_one_value() -> None:
    # «DSCR, ICR за 2026 и Revenue за 2030»: 2026 закрывает группу DSCR и ICR, 2030 — Revenue.
    subjects = _subjects(("dscr", 0, 4), ("icr", 6, 9), ("row:rev", 24, 31))
    values = _values(("2026", 14), ("2030", 38))
    bound, lacking = bind_slot(SLOT_PERIOD, subjects, values)
    assert lacking == []
    assert {key: (slot.values, slot.via) for key, slot in bound.items()} == {
        "dscr": (("2026",), "own"),
        "icr": (("2026",), "own"),
        "row:rev": (("2030",), "own"),
    }


def test_values_in_the_common_tail_go_to_every_part_as_a_product() -> None:
    # «DSCR и ICR за 2026 и 2030»: у каждой части оба значения; «DSCR за 2026 и 2030» — одна часть.
    bound, lacking = bind_slot(
        SLOT_PERIOD,
        _subjects(("dscr", 0, 4), ("icr", 7, 10)),
        _values(("2026", 15), ("2030", 22)),
    )
    assert lacking == []
    assert {key: slot.values for key, slot in bound.items()} == {
        "dscr": ("2026", "2030"),
        "icr": ("2026", "2030"),
    }
    one, _ = bind_slot(SLOT_PERIOD, _subjects(("dscr", 0, 4)), _values(("2026", 9), ("2030", 16)))
    assert one["dscr"].values == ("2026", "2030")


def test_one_value_in_the_question_is_shared_by_the_parts_without_their_own() -> None:
    # Значение стоит до частей, либо одно на вопрос, а часть без отрезка (названа по смыслу).
    head, lacking = bind_slot(
        SLOT_PERIOD, _subjects(("dscr", 10, 14), ("icr", 17, 20)), _values(("2030", 0))
    )
    assert lacking == [] and {k: (s.values, s.via) for k, s in head.items()} == {
        "dscr": (("2030",), "shared"),
        "icr": (("2030",), "shared"),
    }
    meaning, lacking = bind_slot(
        SLOT_PERIOD, _subjects(("dscr", 0, 4), ("icr", None, None)), _values(("2026", 9))
    )
    assert lacking == []
    assert (meaning["dscr"].via, meaning["icr"].via) == ("own", "shared")


def test_a_part_without_a_value_among_several_is_asked_not_guessed() -> None:
    bound, lacking = bind_slot(
        SLOT_PERIOD,
        _subjects(("dscr", 0, 4), ("icr", None, None)),
        _values(("2026", 9), ("2030", 20)),
    )
    assert lacking == ["icr"] and "dscr" in bound
    # Значение перед своей частью («За 2030 — DSCR, за 2026 — ICR»): форма «вперёд», у каждой своё.
    bound, lacking = bind_slot(
        SLOT_PERIOD,
        _subjects(("dscr", 10, 14), ("icr", 20, 23)),
        _values(("2030", 0), ("2026", 15)),
    )
    assert lacking == [] and (bound["dscr"].values, bound["icr"].values) == (("2030",), ("2026",))
    # Смешанная форма: значения идут за первой частью и перед следующей — чьё какое, неясно.
    _bound, lacking = bind_slot(
        SLOT_PERIOD,
        _subjects(("dscr", 0, 4), ("icr", 24, 27), ("npv", 32, 35)),
        _values(("2026", 8), ("2030", 14)),
    )
    assert lacking == ["icr", "npv"]
    assert bind_slot(SLOT_PERIOD, _subjects(("dscr", 0, 4)), []) == ({}, [])


def test_the_book_slot_binds_by_the_same_rule() -> None:
    # «DSCR по a.xlsx и ICR по b.xlsx»; одна книга — общая; книг в вопросе нет — слота нет.
    question = "DSCR по a.xlsx и ICR по b.xlsx"
    values = book_spans(question, ["a.xlsx", "b.xlsx"])
    bound, lacking = bind_slot(SLOT_BOOK, _subjects(("dscr", 0, 4), ("icr", 18, 21)), values)
    assert lacking == []
    assert (bound["dscr"].values, bound["icr"].values) == (("a.xlsx",), ("b.xlsx",))
    shared, _ = bind_slot(
        SLOT_BOOK,
        _subjects(("dscr", 0, 4), ("icr", 7, 10)),
        book_spans("DSCR и ICR по a.xlsx", ["a.xlsx"]),
    )
    assert {s.via for s in shared.values()} == {"own"}
    assert bind_slot(SLOT_BOOK, _subjects(("dscr", 0, 4)), book_spans("DSCR", [])) == ({}, [])


def test_periods_of_the_question_are_found_by_position_and_file_names_are_not_periods() -> None:
    found = period_values("DSCR за 2026, потом 2028-2030 и 2031Q2 в book2027.xlsx и my-2020.xlsx")
    assert [item.text for item in found] == ["2026", "2028-2030", "2031q2"]


def test_rows_that_overlap_a_metric_name_are_left_to_the_menu_and_the_rest_are_parts() -> None:
    kept, dropped = rows_beside_metrics(
        [(0, 4)], [("DSCR - P99", 0, 10), ("Total Revenue", 15, 28), ("Total Revenue", 40, 53)]
    )
    assert kept == [("Total Revenue", 15, 28)]
    assert dropped == ["DSCR - P99"]
    assert label_spans("DSCR и Total Revenue за 2030", "Total Revenue (USD)") == [(7, 20)]


def test_the_rest_of_the_question_round_trips_through_the_pause_format() -> None:
    rest = MetricRest(
        more=["icr"],
        rows=["Total Revenue"],
        rows_unshown=["Cash interest expense"],
        slots={"dscr": {"period": ["2026"]}, "row:Total Revenue": {"period": ["2030"]}},
    )
    again = MetricRest.from_ask(rest.to_ask())
    assert again.more == ["icr"] and again.rows == ["Total Revenue"]
    assert again.rows_unshown == ["Cash interest expense"]
    assert again.slots == rest.slots
    assert not MetricRest() and rest.without("icr").more == [] and rest.without("icr").rows


# --- Показатель + строка: обе части ---


async def test_a_metric_and_a_row_are_both_answered_each_with_its_own_period(
    caplog: pytest.LogCaptureFixture,
) -> None:
    fas = _fas()
    snap = await _ask(_graph(_ranker("dscr"), fas), "DSCR за 2026 и Total Revenue за 2030")
    text = snap.values["draft"]
    # Показатель — за 2026, строка — за 2030: период каждой части свой.
    assert "| 2026 | 1.26 |" in text and "1.30" not in text
    assert "| Total Revenue | 2030 | 333 |" in text and "111" not in text
    assert _ratio_metrics(fas) == [["dscr"]]
    assert snap.values["gaps"] == []
    assert snap.values["satisfactory"] is True
    lines = _lines(caplog)
    assert "router mixed metrics=1 rows=1" in lines
    assert "router part subject=dscr slot=period value=2026 via=own" in lines
    assert "router part subject=row:Total Revenue slot=period value=2030 via=own" in lines
    assert "router rows answered count=1 period=2030" in lines
    assert not any("metric_or_row menu" in line for line in lines)
    # Цитаты у частей свои: ячейки показателя и ячейка строки.
    assert {step.get("name") for step in snap.values["steps"]} >= {"read_cells"}
    assert any(step.get("metric") == "dscr" for step in snap.values["steps"])


async def test_one_period_in_the_question_acts_on_both_parts() -> None:
    fas = _fas()
    snap = await _ask(_graph(_ranker("dscr"), fas), "DSCR и Total Revenue за 2030")
    text = snap.values["draft"]
    assert "| 2030 | 1.30 |" in text and "1.26" not in text
    assert "| Total Revenue | 2030 | 333 |" in text and "111" not in text
    assert snap.values["gaps"] == []


async def test_a_period_before_the_parts_is_shared(caplog: pytest.LogCaptureFixture) -> None:
    snap = await _ask(_graph(_ranker("dscr"), _fas()), "За 2030: DSCR и Total Revenue")
    text = snap.values["draft"]
    assert "| 2030 | 1.30 |" in text and "| Total Revenue | 2030 | 333 |" in text
    assert "router part subject=dscr slot=period value=2030 via=shared" in _lines(caplog)


async def test_two_metrics_and_a_row_a_group_before_a_period_shares_it(
    caplog: pytest.LogCaptureFixture,
) -> None:
    # «DSCR, ICR за 2026 и Total Revenue за 2030»: DSCR и ICR стоят в одном сегменте до 2026.
    fas = _fas()
    snap = await _ask(_graph(_ranker("dscr"), fas), "DSCR, ICR за 2026 и Total Revenue за 2030")
    text = snap.values["draft"]
    assert "| 2026 | 1.26 |" in text and "| 2026 | 2.26 |" in text
    assert "1.30" not in text and "2.30" not in text
    assert "| Total Revenue | 2030 | 333 |" in text
    assert _ratio_metrics(fas) == [["dscr"], ["icr"]]
    assert snap.values["gaps"] == []
    lines = _lines(caplog)
    assert "router part subject=icr slot=period value=2026 via=own" in lines
    assert "router mixed metrics=2 rows=1" in lines


async def test_a_metric_and_two_rows_each_row_with_its_own_period() -> None:
    snap = await _ask(
        _graph(_ranker("dscr"), _fas()),
        "DSCR за 2026, Total Revenue за 2030 и Net operating income за 2026",
    )
    text = snap.values["draft"]
    assert "| 2026 | 1.26 |" in text
    assert "| Total Revenue | 2030 | 333 |" in text
    assert "| Net operating income | 2026 | 222 |" in text
    assert "111" not in text and "444" not in text
    assert snap.values["gaps"] == []


async def test_any_number_of_parts_two_periods_in_the_common_tail_make_a_product() -> None:
    fas = _fas()
    snap = await _ask(_graph(_ranker("dscr"), fas), "DSCR, ICR и Total Revenue за 2026 и 2030")
    text = snap.values["draft"]
    for value in ("| 2026 | 1.26 |", "| 2030 | 1.30 |", "| 2026 | 2.26 |", "| 2030 | 2.30 |"):
        assert value in text
    assert "| Total Revenue | 2026 | 111 |" in text and "| Total Revenue | 2030 | 333 |" in text
    assert snap.values["gaps"] == []


async def test_a_row_kind_with_a_metric_named_by_meaning_answers_both(
    caplog: pytest.LogCaptureFixture,
) -> None:
    # Вид «строка» (x037): показатель назван по смыслу и подтверждён CLM, строка — по подписи.
    ranker = _ranker("icr", kind="row", loop=True).push_answers({"named": ("yes", _YES)})
    snap = await _ask(_graph(ranker, _fas()), "Покрытие процентов и строка Total Revenue за 2030")
    text = snap.values["draft"]
    assert _metric_part(text, "icr") and "| 2030 | 2.30 |" in text
    assert "| Total Revenue | 2030 | 333 |" in text
    assert snap.values["gaps"] == []
    assert "router mixed metrics=1 rows=1" in _lines(caplog)


async def test_an_unsure_path_menu_does_not_hide_the_second_part() -> None:
    # Меню путей (x033–x035): вопрос называет показатель и строку, выбирать путь не из чего.
    unsure = {"metric": 0.40, "row": 0.35, "overview": 0.10, "other": 0.05}
    ranker = _ranker("dscr", kind_probabilities=unsure)
    snap = await _ask(_graph(ranker, _fas()), "DSCR P50 и Total Revenue за 2030")
    assert snap.next == ()
    text = snap.values["draft"]
    assert "| 2030 | 1.30 |" in text and "| Total Revenue | 2030 | 333 |" in text


async def test_a_row_kind_without_a_named_metric_stays_a_row_answer(
    caplog: pytest.LogCaptureFixture,
) -> None:
    ranker = _ranker("dscr", kind="row", loop=True).push_answers(
        {"named": ("no", {"yes": 0.05, "no": 0.95})}
    )
    snap = await _ask(_graph(ranker, _fas()), "Total Revenue за 2030")
    text = snap.values["draft"]
    assert "| Total Revenue | 2030 | 333 |" in text and "dscr" not in text
    assert "router mixed skipped reason=no_metric_named rows=1 over=0 same=0" in _lines(caplog)


@pytest.mark.parametrize("kind", ["metric", "why", "compare"])
async def test_a_metric_kind_without_a_named_metric_does_not_make_the_row_a_part(
    kind: str, caplog: pytest.LogCaptureFixture
) -> None:
    # Роутер взял вид показателя, но показатель в вопросе не назван: строка — сам вопрос, а не
    # вторая часть рядом с показателем. Иначе часть строки ждёт отчёта, которого путь не даёт.
    ranker = _ranker("dscr", kind=kind, loop=True).push_answers(
        {"named": ("no", {"yes": 0.05, "no": 0.95})}
    )
    snap = await _ask(_graph(ranker, _fas()), "Total Revenue за 2030")
    assert "router mixed skipped reason=no_metric_named rows=1 over=0 same=0" in _lines(caplog)
    assert not [gap for gap in snap.values["gaps"] if gap.startswith("plan_unmet:")]


# --- Пауза одной части несёт другую ---


async def test_the_service_question_of_the_metric_part_carries_the_row_and_its_period() -> None:
    fas = _fas()
    fas.analyses["dscr"] = _missing("dscr")
    fas.question_list = [_concept_question("dscr")]
    fas.after_decision["dscr"] = _analysis("dscr", 0)
    graph = _graph(_ranker("dscr"), fas)
    snap = await _ask(graph, "DSCR за 2026 и Total Revenue за 2030")
    assert snap.next == ("ask_user",)
    ask = snap.values["ask"]
    assert ask["metric_rows"] == ["Total Revenue"]
    assert ask["metric_slots"]["row:Total Revenue"]["period"] == ["2030"]
    snap = await _reply(graph, "1")
    text = snap.values["draft"]
    assert "| 2026 | 1.26 |" in text and "1.30" not in text
    assert "| Total Revenue | 2030 | 333 |" in text
    assert snap.values["gaps"] == []


async def test_the_metric_menu_carries_the_row_too() -> None:
    # Показатель назван по смыслу, но CLM не уверена: «Вы про ICR?». Строка ждёт в паузе.
    ranker = _ranker("icr").push_answers({"named": ("yes", {"yes": 0.40, "no": 0.60})})
    graph = _graph(ranker, _fas())
    snap = await _ask(graph, "Покрытие процентов и Total Revenue за 2030")
    assert snap.values["ask"]["kind"] == "metric_confirm"
    assert snap.values["ask"]["metric_rows"] == ["Total Revenue"]
    snap = await _reply(graph, "да")
    text = snap.values["draft"]
    assert "| 2030 | 2.30 |" in text and "| Total Revenue | 2030 | 333 |" in text
    assert snap.values["gaps"] == []


async def test_a_declined_metric_pause_gives_the_question_to_the_row_path() -> None:
    ranker = _ranker("icr").push_answers({"named": ("yes", {"yes": 0.40, "no": 0.60})})
    graph = _graph(ranker, _fas())
    await _ask(graph, "Покрытие процентов и Total Revenue за 2030")
    snap = await _reply(graph, "нет")
    # Показатель отклонён человеком: ход идёт строкой с исходным вопросом, строка не теряется.
    assert "| Total Revenue | 2030 | 333 |" in snap.values["draft"]


async def test_a_closed_service_question_names_the_row_it_carried(
    caplog: pytest.LogCaptureFixture,
) -> None:
    fas = _fas()
    fas.analyses["dscr"] = _missing("dscr")
    fas.question_list = [_concept_question("dscr")]
    graph = _graph(_ranker("dscr"), fas)
    await _ask(graph, "DSCR и Total Revenue за 2030")
    snap = await _reply(graph, "0")
    # Решение «понятия нет» не дало числа: строка, которую нёс вопрос, названа, а не потеряна.
    assert "Строки Total Revenue не показаны: спросите про них отдельно." in snap.values["draft"]
    assert "rows_not_shown:Total Revenue" in snap.values["gaps"]
    assert "router rows unanswered reason=recompute_failed count=1" in _warnings(caplog)


# --- Ни одна часть не теряется молча ---


async def test_a_row_without_values_for_the_period_is_a_gap_of_that_part(
    caplog: pytest.LogCaptureFixture,
) -> None:
    # Период 2031 есть в книге, но у строки значений за него нет; показатель отвечен.
    parser = _book(periods=("2026", "2030"))
    parser.observations[(JOB, "rev")] = []
    snap = await _ask(
        _graph(_ranker("dscr"), _fas(), parser), "DSCR за 2026 и Total Revenue за 2030"
    )
    text = snap.values["draft"]
    assert "| 2026 | 1.26 |" in text
    assert "Строки Total Revenue: значений в книге не нашёл." in text
    assert "row_empty:Total Revenue" in snap.values["gaps"]
    assert snap.values["satisfactory"] is False
    assert "router rows unanswered reason=row_empty count=1" in _warnings(caplog)


async def test_a_period_that_the_book_lacks_is_a_gap_of_its_part_only() -> None:
    snap = await _ask(_graph(_ranker("dscr"), _fas()), "DSCR за 2031 и Total Revenue за 2030")
    text = snap.values["draft"]
    assert "dscr за 2031 не рассчитан" in text
    assert "period_absent:2031" in snap.values["gaps"]
    assert "| Total Revenue | 2030 | 333 |" in text


async def test_a_failed_row_read_leaves_the_metric_answered_with_its_own_reason(
    caplog: pytest.LogCaptureFixture,
) -> None:
    parser = _book()
    parser.observation_errors[(JOB, "rev")] = ParserError(500, "internal")
    snap = await _ask(_graph(_ranker("dscr"), _fas(), parser), "DSCR и Total Revenue за 2030")
    text = snap.values["draft"]
    assert "| 2030 | 1.30 |" in text
    assert "Строки Total Revenue: парсер ответил ошибкой." in text
    assert "rows_read_failed:Total Revenue" in snap.values["gaps"]
    assert "router rows failed reason=read status=500 code=internal" in _warnings(caplog)


async def test_a_failed_second_metric_leaves_the_row_answered(
    caplog: pytest.LogCaptureFixture,
) -> None:
    class FailingIcr(FakeFas):
        async def ratios(self, user, job_id, metrics, *, key):  # type: ignore[no-untyped-def]
            if metrics == ["icr"]:
                await super().ratios(user, job_id, metrics, key=key)
                raise FasError(500, "internal")
            return await super().ratios(user, job_id, metrics, key=key)

    fas = FailingIcr()
    donor = _fas()
    fas.metrics, fas.analyses = donor.metrics, donor.analyses
    snap = await _ask(_graph(_ranker("dscr"), fas), "DSCR, ICR и Total Revenue за 2030")
    text = snap.values["draft"]
    assert "| 2030 | 1.30 |" in text
    assert "Посчитать icr не удалось" in text
    assert "| Total Revenue | 2030 | 333 |" in text
    assert "metric_failed:icr" in snap.values["gaps"]


async def test_the_catalog_that_does_not_read_for_the_row_part_names_the_row() -> None:
    # Каталог строк прочитался при выборе частей, а при чтении строки — нет.
    parser = _book()
    graph = _graph(_ranker("dscr"), _fas(), parser)
    calls = {"count": 0}
    original = parser.list_rows

    async def flaky(job_id: str) -> Any:
        calls["count"] += 1
        if calls["count"] > 1:
            raise ParserError(503, "unavailable")
        return await original(job_id)

    parser.list_rows = flaky  # type: ignore[method-assign]
    snap = await _ask(graph, "DSCR и Total Revenue за 2030")
    text = snap.values["draft"]
    assert "| 2030 | 1.30 |" in text
    assert "Строки Total Revenue: каталог книги не прочитался." in text
    assert "rows_catalog_failed:Total Revenue" in snap.values["gaps"]


async def test_the_regime_answer_names_the_rows_it_does_not_show() -> None:
    ranker = FakeRanker().push("books", BOOKS).push_route("compare", metric="dscr")
    snap = await _ask(_graph(ranker, _fas()), "Total Revenue и сравни DSCR за 2026 и 2030")
    text = snap.values["draft"]
    assert "Строки Total Revenue в этом ответе не показаны" in text
    assert "rows_not_shown:Total Revenue" in snap.values["gaps"]


async def test_rows_over_the_budget_ceiling_are_named_not_lost(
    caplog: pytest.LogCaptureFixture,
) -> None:
    # Блокировка 420 с: на одну строку времени нет (rows_worst), строка называется в ответе.
    settings = Settings(_env_file=None, router_enabled=True, lock_ttl_sec=420)
    assert settings.metric_rows_limit(1) == 0
    graph = build_graph(
        _book(),
        ScriptedModel(),
        InMemorySaver(),
        settings,
        registry=MemoryBookRegistry({owner_key("local", "local"): [JOB]}),
        ranker=_ranker("dscr"),
        fas=_fas(),
    )
    snap = await _ask(graph, "DSCR и Total Revenue за 2030")
    text = snap.values["draft"]
    assert "| 2030 | 1.30 |" in text and "333" not in text
    assert "Строки Total Revenue не показаны" in text
    assert "rows_not_shown:Total Revenue" in snap.values["gaps"]
    assert "router mixed rows unshown reason=ceiling count=1" in _warnings(caplog)


def test_the_row_part_time_is_in_the_budget_formula() -> None:
    settings = Settings(_env_file=None)
    # Нет строк — формула прежняя (945 и 705 закреплены в test_metric_lost).
    assert settings.metric_list_worst(6, 2, 6) == 945
    assert settings.rows_worst(0) == 0
    # Одна строка: каталог ещё раз и на строку аспект, оси, ячейки, контекст книги.
    assert settings.rows_worst(1) == 15 + 2 * 60 + 3 * 15 + settings.row_agreement_timeout()
    assert settings.metric_list_worst(1, 1, 1, rows=2) == (
        settings.metric_list_worst(1, 1, 1) + settings.rows_worst(2)
    )
    rows = settings.metric_rows_limit(1)
    assert settings.metric_list_worst(1, 1, 1, rows) < settings.lock_ttl_sec
    assert settings.metric_list_worst(1, 1, 1, rows + 1) >= settings.lock_ttl_sec
    # Строки отнимают место у показателей: потолок показателей с ними не больше прежнего.
    assert settings.metric_list_limit(1, 1, rows) <= settings.metric_list_limit(1, 1)


# --- Неоднозначное значение слота: спрашиваем, не угадываем ---


async def test_a_part_without_a_period_among_several_is_asked_in_the_chat(
    caplog: pytest.LogCaptureFixture,
) -> None:
    fas = _fas()
    ranker = _ranker("dscr", ["icr"]).push_answers({"named_more_1": ("yes", _YES)})
    snap = await _ask(
        _graph(ranker, fas), "DSCR за 2026, Total Revenue за 2030 и покрытие процентов"
    )
    text = snap.values["draft"]
    assert "В вопросе несколько значений (периоды: 2026, 2030)" in text
    assert "ICR" in text and "напишите его рядом с каждой частью" in text
    assert fas.ratio_calls == []
    assert snap.values["gaps"] == ["part_slot_ambiguous:period"]
    assert snap.values["satisfactory"] is False
    assert "router part subject=icr slot=period value=- via=asked" in _lines(caplog)


async def test_a_period_in_the_wrong_place_is_asked_too() -> None:
    # Смешанная форма: оба значения идут за первой частью, у остальных своих нет — не угадываем.
    snap = await _ask(
        _graph(_ranker("dscr", ["icr"]), _fas()),
        "DSCR за 2026, за 2030 Total Revenue и ICR",
    )
    assert "В вопросе несколько значений" in snap.values["draft"]


# --- Пересечение отрезков — существующее меню ---


async def test_a_row_that_overlaps_the_metric_name_goes_to_the_existing_menu(
    caplog: pytest.LogCaptureFixture,
) -> None:
    # «DSCR» в «DSCR - P99» — показатель, а не строка «DSCR - P99»: решает меню «показатель или
    # строка», смешанного пути нет.
    parser = _book()
    parser.rows[JOB].append(catalog_row("p99", "DSCR - P99", concept=None))
    parser.observations[(JOB, "p99")] = [
        observation("p99", "2030", "1.05", "B9", label="DSCR - P99")
    ]
    graph = _graph(_ranker("dscr"), _fas(), parser)
    snap = await _ask(graph, "DSCR - P99 за 2030")
    assert snap.next == ("ask_user",)
    kinds = [item["kind"] for item in snap.values["ask"]["options"]]
    assert kinds == ["metric", "row"]
    assert "metric_rows" not in snap.values["ask"]
    lines = _lines(caplog)
    assert "router mixed rows dropped reason=overlaps_metric count=1" in lines
    assert "router metric_or_row menu metric=dscr rows=1" in lines


# --- Слот «книга»: чтение частей из названных книг — tests/test_part_books.py ---


async def test_a_book_that_is_not_among_the_users_is_a_gap_not_a_read_of_the_open_book(
    caplog: pytest.LogCaptureFixture,
) -> None:
    snap = await _ask(_graph(_ranker("dscr"), _fas()), "DSCR по other.xlsx и Total Revenue за 2030")
    text = snap.values["draft"]
    assert "Книги other.xlsx нет среди ваших" in text
    assert "part_book_not_found:other.xlsx" in snap.values["gaps"]
    assert snap.values["satisfactory"] is False
    lines = _lines(caplog)
    assert "router part subject=dscr slot=book value=other.xlsx via=own" in lines
    assert "router part book unread subject=dscr reason=not_found soft=False" in _warnings(caplog)
