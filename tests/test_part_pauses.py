"""Пауза части вопроса несёт готовые ответы; подпись строки, которую CLM считает показателем.

Фаза 6в, шаг 6 (docs/architecture.md §8). Книги и вопросы синтетические; ключ
и подписи «Net debt / EBITDA», «Net debt» — как в книге halyard набора.
"""

from __future__ import annotations

import logging

import pytest
from langgraph.checkpoint.memory import InMemorySaver

from finance_context_agent.clients.registry import MemoryBookRegistry, owner_key
from finance_context_agent.graph import build_graph
from finance_context_agent.routing import MetricRest, without_nested_labels
from finance_context_agent.settings import Settings
from tests.fakes import FakeFas, FakeParser, FakeRanker, ScriptedModel, catalog_row, observation
from tests.test_metric_row import _analysis, _fas, _lines, _ranker, _warnings
from tests.test_router import JOB, _ask, _reply

_YES = {"yes": 0.90, "no": 0.10}
_NO = {"yes": 0.05, "no": 0.95}


@pytest.fixture(autouse=True)
def _capture(caplog: pytest.LogCaptureFixture) -> None:
    caplog.set_level(logging.INFO, logger="finance_context_agent")


def _debt_book() -> FakeParser:
    parser = FakeParser()
    parser.axes = [{"id": "forecast", "periods": [{"period_key": "2030"}]}]
    rows = {"nde": ("Net debt / EBITDA", "5.10"), "nd": ("Net debt", "888")}
    parser.rows[JOB] = [catalog_row(key, label, concept=None) for key, (label, _v) in rows.items()]
    for number, (key, (label, value)) in enumerate(rows.items(), start=5):
        cell = f"B{number}"
        parser.observations[(JOB, key)] = [observation(key, "2030", value, cell, label=label)]
    return parser


def _debt_fas() -> FakeFas:
    fas = _fas()
    fas.add_metric("net_debt_ebitda", "Чистый долг к EBITDA")
    analysis = _analysis("dscr", 5, ("2030",))
    for row in analysis["result_data"]["ratios"]:
        row["metric"] = "net_debt_ebitda"
        row["value_f"] = 4.4
    fas.analyses["net_debt_ebitda"] = analysis
    return fas


def _graph(ranker: FakeRanker, fas: FakeFas, parser: FakeParser, saver=None, model=None):
    return build_graph(
        parser,
        model or ScriptedModel(),
        saver or InMemorySaver(),
        Settings(_env_file=None, router_enabled=True),
        registry=MemoryBookRegistry({owner_key("local", "local"): [JOB]}),
        ranker=ranker,
        fas=fas,
    )


def _debt_ranker() -> FakeRanker:
    # Порядок запросов: роутер, цикл «какой ещё», проверки подписей строк, «назван ли» показатель.
    return (
        _ranker("net_debt_ebitda")
        .push_answers({"named": ("yes", _YES)})
        .push_answers({"named": ("no", _NO)})
        .push_answers({"named": ("yes", _YES)})
    )


QUESTION = "Net debt / EBITDA и Net debt за 2030"


# --- x039: подпись строки, которую CLM считает самим показателем ---


async def test_a_row_label_that_clm_takes_for_the_metric_is_one_menu_not_two_parts(
    caplog: pytest.LogCaptureFixture,
) -> None:
    graph = _graph(_debt_ranker(), _debt_fas(), _debt_book())
    snap = await _ask(graph, QUESTION)
    assert snap.next == ("ask_user",)
    ask = snap.values["ask"]
    assert [item["kind"] for item in ask["options"]] == ["metric", "row"]
    assert ask["options"][1]["row"] == "Net debt / EBITDA"
    # Вторая строка («Net debt») — своя часть, она ждёт в паузе.
    assert ask["metric_rows"] == ["Net debt"]
    lines = _lines(caplog)
    assert "router mixed same_row reason=clm_names_metric count=1" in lines
    assert "router metric_or_row menu metric=net_debt_ebitda rows=1" in lines
    snap = await _reply(graph, "1")
    text = snap.values["draft"]
    assert "4.4" in text and "| Net debt | 2030 | 888 |" in text
    assert snap.values["gaps"] == []


async def test_choosing_the_row_in_that_menu_names_the_other_row_part() -> None:
    graph = _graph(_debt_ranker(), _debt_fas(), _debt_book())
    await _ask(graph, QUESTION)
    snap = await _reply(graph, "2")
    text = snap.values["draft"]
    assert "5.10" in text
    assert "Строки Net debt не показаны" in text
    assert "rows_not_shown:Net debt" in snap.values["gaps"]


async def test_a_label_nested_in_a_longer_label_is_not_a_second_part() -> None:
    # «Net debt» внутри «Net debt / EBITDA» — часть той же подписи; отдельная часть — только
    # отдельное вхождение. Подпись, повторённая в вопросе дважды, — одна часть.
    kept, nested = without_nested_labels(
        [("Net debt", 0, 8), ("Net debt / EBITDA", 0, 17), ("Net debt", 22, 30)]
    )
    found = [(label, start) for label, start, _ in kept]
    assert found == [("Net debt / EBITDA", 0), ("Net debt", 22)]
    assert nested == []
    only_nested, nested = without_nested_labels([("Net debt", 0, 8), ("Net debt / EBITDA", 0, 17)])
    assert [label for label, _s, _e in only_nested] == ["Net debt / EBITDA"]
    assert nested == ["Net debt"]
    twice, _ = without_nested_labels([("Net debt", 0, 8), ("Net debt", 12, 20)])
    assert len(twice) == 2


async def test_a_row_label_that_clm_does_not_take_for_the_metric_stays_a_part() -> None:
    # «Net debt» делит слова с ключом, но CLM говорит «нет»: обычный путь двух частей.
    ranker = _ranker("net_debt_ebitda").push_answers({"named": ("no", _NO)})
    graph = _graph(ranker, _debt_fas(), _debt_book())
    snap = await _ask(graph, "Net debt за 2030 и net debt ebitda")
    assert snap.next == ()


# --- Пауза части-строки несёт готовые ответы по показателям ---


def _two_places_book() -> FakeParser:
    parser = FakeParser()
    parser.axes = [{"id": "forecast", "periods": [{"period_key": "2030"}]}]
    parser.rows[JOB] = [
        catalog_row("r1", "Total Revenue", sheet="Summary", concept=None),
        catalog_row("r2", "Total Revenue", sheet="Detail", concept=None),
    ]
    parser.observations[(JOB, "r1")] = [
        observation("r1", "2030", "111", "B5", label="Total Revenue")
    ]
    parser.observations[(JOB, "r2")] = [
        observation("r2", "2030", "999", "B6", label="Total Revenue")
    ]
    return parser


async def test_a_row_in_several_places_pauses_with_the_metric_answers_and_ends_in_one_reply(
    caplog: pytest.LogCaptureFixture,
) -> None:
    graph = _graph(_ranker("dscr"), _fas(), _two_places_book())
    snap = await _ask(graph, "DSCR и Total Revenue за 2030")
    assert snap.next == ("ask_user",)
    ask = snap.values["ask"]
    assert ask["kind"] == "row_place"
    assert "| 2030 | 1.30 |" in ask["done"]["draft"]
    assert "router rows paused reason=row_places count=1" in _lines(caplog)
    snap = await _reply(graph, "2")  # места по алфавиту: 1 — Detail, 2 — Summary
    text = snap.values["draft"]
    assert snap.next == ()
    assert "| 2030 | 1.30 |" in text and "111" in text and "999" not in text
    assert "row_places" not in snap.values["gaps"]
    assert snap.values["gaps"] == []


async def test_a_new_question_instead_of_the_place_shows_the_carried_answer_with_a_log(
    caplog: pytest.LogCaptureFixture,
) -> None:
    model = ScriptedModel().push_text("Привет.")
    graph = _graph(_ranker("dscr"), _fas(), _two_places_book(), model=model)
    await _ask(graph, "DSCR и Total Revenue за 2030")
    snap = await _reply(graph, "Привет")
    assert "router part carried shown reason=place_not_chosen rows=0" in _warnings(caplog)
    assert "ask" not in snap.values or not snap.values["ask"]


async def test_two_rows_in_several_places_ask_the_first_and_name_the_second() -> None:
    parser = _two_places_book()
    parser.rows[JOB] += [
        catalog_row("r3", "Net operating income", sheet="Summary", concept=None),
        catalog_row("r4", "Net operating income", sheet="Detail", concept=None),
    ]
    graph = _graph(_ranker("dscr"), _fas(), parser)
    snap = await _ask(graph, "DSCR, Total Revenue и Net operating income за 2030")
    assert snap.values["ask"]["kind"] == "row_place"
    done = snap.values["ask"]["done"]
    assert "Строки Net operating income" in done["draft"]
    assert "row_places:Net operating income" in done["gaps"]


def test_an_old_pause_without_parts_reads_as_before() -> None:
    # Пауза, записанная до шага 6 (без metric_rows, metric_slots, done), читается как раньше.
    old = {"kind": "metric_confirm", "metrics": ["icr"], "then": "metric"}
    rest = MetricRest.from_ask(old)
    assert rest.more == ["icr"] and rest.rows == [] and rest.slots == {}
    assert MetricRest.from_ask({"kind": "row_place"}) == MetricRest()
    assert MetricRest.from_ask({"metric_slots": "broken"}).slots == {}


async def test_an_empty_row_catalog_leaves_the_metric_answer_alone() -> None:
    parser = _two_places_book()
    parser.rows[JOB] = []
    snap = await _ask(_graph(_ranker("dscr"), _fas(), parser), "DSCR и Total Revenue за 2030")
    assert "| 2030 | 1.30 |" in snap.values["draft"]
    assert snap.next == ()


# --- Ревью: готовые ответы в паузе не теряются ---


async def test_a_new_question_instead_of_the_place_still_shows_the_ready_answer() -> None:
    model = ScriptedModel().push_text("Привет.")
    graph = _graph(_ranker("dscr"), _fas(), _two_places_book(), model=model)
    await _ask(graph, "DSCR и Total Revenue за 2030")
    snap = await _reply(graph, "Привет")
    text = snap.values["draft"]
    assert "| 2030 | 1.30 |" in text  # ответ по DSCR не пропал
    assert "Место подписи не выбрано" in text


async def test_rows_carried_in_a_pause_are_named_after_the_place_is_chosen() -> None:
    graph = _graph(_ranker("dscr"), _fas(), _two_places_book())
    snap = await _ask(graph, "DSCR и Total Revenue за 2030")
    ask = snap.values["ask"]
    assert set(ask["done"]) <= {
        "draft", "calculations", "plan_items", "plan_required", "gaps", "warnings", "assumptions",
        "brief_values", "question", "appendix",
    }
    assert any(item["item"][0] == "dscr" for item in ask["done"]["plan_items"])
    # Определения показанных показателей едут с готовым ответом (небольшие, с потолком размера).
    assert "dscr — " in ask["done"]["appendix"]


def test_a_carried_reply_that_is_not_a_dict_is_ignored_with_a_warning(caplog) -> None:
    import logging

    from finance_context_agent.parts import read_carried

    caplog.set_level(logging.WARNING, logger="finance_context_agent")
    assert read_carried({"done": "garbage"}) is None
    assert any("carried malformed" in r.getMessage() for r in caplog.records)


async def test_a_paused_row_is_not_reported_as_unread(caplog: pytest.LogCaptureFixture) -> None:
    graph = _graph(_ranker("dscr"), _fas(), _two_places_book())
    snap = await _ask(graph, "DSCR и Total Revenue за 2030")
    assert "Total Revenue" not in snap.values["ask"]["done"]["draft"].split("| 2030 | 1.30 |")[-1]
    assert not any("router rows answered" in m for m in _lines(caplog))


async def test_a_book_note_rides_the_pause_and_is_shown_after_it() -> None:
    graph = _graph(_ranker("dscr"), _fas(), _two_places_book())
    snap = await _ask(graph, "DSCR по книге Stranger и Total Revenue за 2030")
    assert "part_book_not_found:stranger" in snap.values["ask"]["done"]["gaps"]
    final = await _reply(graph, "1")
    assert "Stranger" in final.values["draft"]
    assert "part_book_not_found:stranger" in final.values["gaps"]
