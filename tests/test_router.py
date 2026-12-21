"""Роутер на CLM: путь вопроса выбирает один запрос, а не списки слов."""

from __future__ import annotations

import logging
from typing import Any

import httpx
import pytest
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from finance_context_agent.clients.fas import FasClient, FasError
from finance_context_agent.clients.llm import ModelError
from finance_context_agent.clients.ranker import Choice
from finance_context_agent.clients.registry import MemoryBookRegistry, owner_key
from finance_context_agent.graph import build_graph
from finance_context_agent.routing import (
    KIND_CRITERIA,
    KIND_INSTRUCTIONS,
    THEN_CRITERIA,
    MetricRest,
)
from finance_context_agent.settings import Settings
from finance_context_agent.turn import new_turn_input, run_config
from tests.fakes import FakeFas, FakeParser, FakeRanker, ScriptedModel, catalog_row, observation

JOB = "job-1"
BOOKS = {"books": 0.95, "other": 0.01}


def _citation(cell: str, value: str, period: str = "2016", label: str = "") -> dict[str, Any]:
    sheet, address = cell.split("!")
    return {
        "cell_id": cell,
        "sheet": sheet,
        "cell": address,
        "row_key": f"row-{address}",
        "axis_id": "forecast",
        "period_id": period,
        "label": label or f"Вход {address}",
        "value": value,
        "value_status": "cached",
        "scale_factor": None,
        "normalized_value": value,
        "binding_key": f"bk-{address}",
    }


def _analysis(metric: str, value: float, cells: tuple[str, str], numbers: tuple[str, str]):
    return {
        "analysis_id": f"a-{metric}",
        "result_data": {
            "ratios": [
                {
                    "metric": metric,
                    "axis_id": "forecast",
                    "period_id": "2016",
                    "value_f": value,
                    "status": "computed",
                    "cell_ids": list(cells),
                }
            ]
        },
        "citations": [_citation(cells[0], numbers[0]), _citation(cells[1], numbers[1])],
        "needs_input": [],
    }


def _fas() -> FakeFas:
    fas = (
        FakeFas()
        .add_metric("dscr", "Коэффициент покрытия обслуживания долга")
        .add_metric("icr", "Коэффициент покрытия процентов")
    )
    fas.analyses["dscr"] = _analysis("dscr", 1.88, ("Outputs!U14", "Outputs!U22"), ("120.5", "64"))
    fas.analyses["icr"] = _analysis("icr", 3.25, ("Outputs!U30", "Outputs!U31"), ("260", "80"))
    return fas


def _book() -> FakeParser:
    parser = FakeParser()
    parser.rows[JOB] = [catalog_row("traffic", "Traffic Evolution")]
    return parser


def _graph(
    ranker: FakeRanker,
    *,
    model: ScriptedModel | None = None,
    fas: FakeFas | None = None,
    parser: FakeParser | None = None,
    saver: Any = None,
    router: bool = True,
    registry: MemoryBookRegistry | None = None,
):
    return build_graph(
        parser or _book(),
        model or ScriptedModel(),
        saver or InMemorySaver(),
        Settings(_env_file=None, router_enabled=router),
        registry=registry or MemoryBookRegistry({owner_key("local", "local"): [JOB]}),
        ranker=ranker,
        fas=fas,
    )


async def _ask(graph, question: str, thread: str = "t"):
    await graph.ainvoke(new_turn_input(question, JOB), run_config(thread), durability="sync")
    return await graph.aget_state(run_config(thread))


async def _reply(graph, text: str, thread: str = "t"):
    await graph.ainvoke(Command(resume=text), run_config(thread), durability="sync")
    return await graph.aget_state(run_config(thread))


def _lines(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [record.getMessage() for record in caplog.records]


def test_the_router_is_off_by_default() -> None:
    assert Settings(_env_file=None).router_enabled is False


def test_a_blank_router_value_keeps_the_default() -> None:
    assert Settings(_env_file=None, router_enabled="").router_enabled is False
    assert Settings(_env_file=None, router_enabled="true").router_enabled is True


async def test_a_disabled_router_is_never_asked() -> None:
    ranker = FakeRanker().push("books", BOOKS)
    model = ScriptedModel().push_text("Привет.")
    snap = await _ask(_graph(ranker, model=model, router=False), "Привет")
    assert snap.values["draft"] == "Привет."
    assert all("kind" not in call.get("questions", {}) for call in ranker.calls)


def _ranker(*route_args: Any, **route_kwargs: Any) -> FakeRanker:
    """Первый вопрос хода — проверка темы (outside), второй — роутер."""
    return FakeRanker().push("books", BOOKS).push_route(*route_args, **route_kwargs)


async def test_value_and_explicit_sources_are_not_silently_reported_complete() -> None:
    fas = _fas()
    fas.trace_error = FasError(500, "internal")
    ranker = _ranker("metric", metric="dscr", then="none")
    graph = _graph(ranker, fas=fas)
    snap = await _ask(graph, "Покажи DSCR за 2016 и укажи, из каких ячеек он получился")

    # The value is grounded, but the analysis service did not supply the requested trace.
    assert "1.88" in snap.values["draft"]
    assert [call["metric"] for call in fas.trace_calls] == ["dscr"]
    assert "why_trace_failed:dscr" in snap.values["gaps"]
    assert snap.values["satisfactory"] is False


def _router_calls(ranker: FakeRanker) -> list[dict[str, Any]]:
    return [call for call in ranker.calls if "kind" in call.get("questions", {})]


def _brief_parser() -> FakeParser:
    parser = _book()
    parser.context = {
        "blocks": [
            {
                "rows": [
                    {
                        "label": "Debt",
                        "kind": "fact",
                        "disposition": "mapped",
                        "numeric_summary": {"first": "2", "last": "2", "n": 1},
                    }
                ]
            }
        ]
    }
    return parser


def _traffic_parser() -> FakeParser:
    parser = _book()
    parser.axes = [{"id": "forecast", "periods": [{"period_key": "2015"}]}]
    parser.observations[(JOB, "traffic")] = [
        observation("traffic", "2015", "1000", "B5", label="Traffic Evolution")
    ]
    return parser


async def test_the_overview_kind_gives_the_overview_not_the_unclear_row() -> None:
    ranker = _ranker("overview")
    # Модель только «проговаривает» обзор для истории: ответ строит код.
    model = ScriptedModel().push_text("Кратко о книге.")
    snap = await _ask(_graph(ranker, model=model, parser=_brief_parser()), "Что в этой книге?")
    assert "Не понял" not in snap.values["draft"]
    assert "Debt" in snap.values["draft"] or "2" in snap.values["draft"]
    assert any(step.get("name") == "book_brief" for step in snap.values["steps"])
    assert len(model.seen) == 1


async def test_the_row_kind_reads_the_row() -> None:
    ranker = _ranker("row")
    snap = await _ask(_graph(ranker, parser=_traffic_parser()), "Покажи Traffic Evolution")
    assert "1000" in snap.values["draft"]
    assert len(_router_calls(ranker)) == 1


@pytest.mark.parametrize("with_formula", [True, False])
async def test_row_value_and_formula_are_independently_reported(
    with_formula: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    ranker = _ranker("row")
    choose = ranker.choose

    async def choose_formula(state: str, criteria: dict[str, str], **kwargs: Any) -> Choice:
        for key in ("structure", "value_and_formula"):
            if key in criteria:
                ranker.push(key, {key: 0.95})
                break
        return await choose(state, criteria, **kwargs)

    monkeypatch.setattr(ranker, "choose", choose_formula)
    parser = _traffic_parser()
    expected_formula = "=C17*D17"
    if with_formula:
        parser.observations[(JOB, "traffic")][0]["formula"] = {
            "text": expected_formula,
            "class": "same_period",
            "precedents": [],
        }

    snap = await _ask(
        _graph(ranker, parser=parser), "Покажи значение Traffic Evolution за 2015 и формулу"
    )

    assert "1000" in snap.values["draft"]
    assert (expected_formula in snap.values["draft"]) is with_formula
    missing = "row_formula_missing:Traffic Evolution за 2015" in snap.values["gaps"]
    assert missing is not with_formula
    assert snap.values["satisfactory"] is with_formula


@pytest.mark.parametrize("sources", ["complete", "missing", "partial"])
async def test_row_value_and_cells_use_the_same_period(sources: str) -> None:
    parser = _traffic_parser()
    item = parser.observations[(JOB, "traffic")][0]
    item["formula"] = {"class": None, "precedents": [], "precedents_total": 0}
    if sources != "missing":
        item["formula"] = {
            "text": "=Inputs!C17" if sources == "complete" else "=Inputs!C17+D17",
            "class": "same_period",
            "precedents": [{"label": "Объём", "cell": "Inputs!C17", "depth": 1}],
            "precedents_total": 1 if sources == "complete" else 2,
        }
    ranker = _ranker("row")
    choose = ranker.choose

    async def choose_cells(state: str, criteria: dict[str, str], **kwargs: Any) -> Choice:
        # Вид показа называет CLM, а не слова вопроса: «структура», затем «значение и ячейки».
        for key in ("structure", "value_and_cells"):
            if key in criteria:
                ranker.push(key, {key: 0.95})
                break
        return await choose(state, criteria, **kwargs)

    ranker.choose = choose_cells  # type: ignore[method-assign]
    graph = _graph(ranker, parser=parser)
    snap = await _ask(
        graph, "Покажи значение Traffic Evolution за 2015 и из каких ячеек оно получилось"
    )
    text = snap.values["draft"]
    assert "1000" in text
    assert ("| Inputs!C17 |" in text) is (sources != "missing")
    assert ("row_sources_unconfirmed" in snap.values["gaps"]) is (sources != "complete")
    assert snap.values["satisfactory"] is (sources == "complete")
    assert parser.trace_calls == []


async def test_the_row_kind_without_a_row_says_so() -> None:
    ranker = _ranker("row")
    model = ScriptedModel().push_text("перевод")
    snap = await _ask(_graph(ranker, model=model), "что-то странное")
    assert snap.values["draft"].startswith("Не понял, какую строку")
    assert len(_router_calls(ranker)) == 1


async def test_the_books_kind_goes_to_the_model_with_tools(
    caplog: pytest.LogCaptureFixture,
) -> None:
    ranker = _ranker("books")
    parser = _book()
    parser.jobs = [{"job_id": JOB, "source_filename": "a.xlsx"}]
    model = (
        ScriptedModel()
        .push_tools([{"name": "list_books", "arguments": {}}])
        .push_text("Есть файл a.xlsx.")
    )
    with caplog.at_level(logging.INFO, logger="finance_context_agent.graph"):
        snap = await _ask(_graph(ranker, model=model, parser=parser), "Что у меня лежит?")
    assert any(step.get("name") == "list_books" for step in snap.values["steps"])
    assert "a.xlsx" in snap.values["draft"]
    assert "router path=books via=llm" in _lines(caplog)


async def test_the_compare_kind_without_a_router_metric_takes_the_one_named_by_id(
    caplog: pytest.LogCaptureFixture,
) -> None:
    # Роутер показатель не взял (в ответе нет вопроса ``metric``), а «DSCR» в вопросе стоит
    # целым словом: показатель берёт код, сравнение идёт путём роутера, а не правилами по словам.
    ranker = _ranker("compare")
    model = ScriptedModel()
    with caplog.at_level(logging.INFO, logger="finance_context_agent.graph"):
        snap = await _ask(_graph(ranker, model=model, fas=_fas()), "Сравни DSCR 2015 и 2016")
    assert snap.values["draft"].startswith("dscr\n\n| Период | Значение |")
    assert "then_unanswered:compare" not in snap.values["gaps"]
    assert model.seen == []
    assert "metric named promoted=verbatim metric=dscr" in _lines(caplog)
    assert "router path=compare via=code" in _lines(caplog)


async def test_other_without_a_confirmed_scope_asks_about_the_book() -> None:
    ranker = _ranker("other")
    model = ScriptedModel().push_text("Здравствуйте.")
    snap = await _ask(_graph(ranker, model=model), "Нужна ещё помощь")
    assert snap.values["gaps"] == ["scope_unresolved"]
    assert snap.values["satisfactory"] is False
    assert not model.seen


def _value_row(key: str, label: str) -> dict[str, Any]:
    return {
        "row_key": key,
        "label": label,
        "sheet": "Model",
        "label_path": [],
        "disposition": "mapped",
        "axis_ids": [],
    }


def _influence_parser() -> FakeParser:
    parser = FakeParser()
    parser.rows[JOB] = [_value_row("ebitda", "EBITDA"), _value_row("ocf", "OCF")]
    parser.traces[(JOB, "ebitda")] = {
        "origin": "ebitda",
        "direction": "dependents",
        "depth": 2,
        "nodes": [
            {"node_id": "EBITDA!C10", "depth": 0, "row_key": "ebitda"},
            {"node_id": "OCF!D20", "depth": 1, "row_key": "ocf"},
        ],
        "edges": [{"source": "OCF!D20", "target": "EBITDA!C10", "kind": "ref"}],
        "stopped": "complete",
    }
    parser.observations[(JOB, "ocf")] = [observation("ocf", "Y1", "11", "D20", label="OCF")]
    return parser


def _direction_answer(key: str) -> dict[str, tuple[str, dict[str, float]]]:
    """Ответ CLM на вопрос направления «почему» про строку (tests/test_why_direction.py)."""
    other = "dependents" if key == "precedents" else "precedents"
    return {"direction": (key, {key: 0.9, other: 0.1})}


async def test_the_why_kind_walks_the_dependents_when_the_model_says_so() -> None:
    # Раньше «почему» без показателя всегда шло по зависимым строкам; направление решает CLM.
    ranker = _ranker("why").push_answers(_direction_answer("dependents"))
    model = ScriptedModel()
    snap = await _ask(
        _graph(ranker, model=model, parser=_influence_parser()), "Почему EBITDA такая?"
    )
    assert "Прямые зависимости" in snap.values["draft"]
    assert any(step.get("name") == "trace_dependents" for step in snap.values["steps"])
    assert model.seen == []


async def test_the_why_kind_walks_the_inputs_when_the_model_says_so() -> None:
    parser = _influence_parser()
    parser.direction_traces[(JOB, "ebitda", "precedents")] = {
        "origin": "ebitda",
        "direction": "precedents",
        "depth": 2,
        "nodes": [
            {"node_id": "EBITDA!C10", "depth": 0, "row_key": "ebitda"},
            {"node_id": "OCF!D20", "depth": 1, "row_key": "ocf"},
        ],
        "edges": [{"source": "EBITDA!C10", "target": "OCF!D20", "kind": "ref"}],
        "stopped": "complete",
    }
    ranker = _ranker("why").push_answers(_direction_answer("precedents"))
    model = ScriptedModel()
    snap = await _ask(_graph(ranker, model=model, parser=parser), "Почему EBITDA такая?")
    assert "Прямые входы" in snap.values["draft"]
    assert "Прямые зависимости" not in snap.values["draft"]
    assert any(step.get("name") == "trace_precedents" for step in snap.values["steps"])
    assert model.seen == []


async def test_the_why_kind_without_a_row_goes_on_to_the_row_turn() -> None:
    ranker = _ranker("why")
    model = ScriptedModel().push_text("перевод")
    snap = await _ask(_graph(ranker, model=model, parser=_influence_parser()), "Почему всё так?")
    assert snap.values["draft"].startswith("Не понял, какую строку")
    assert not any(step.get("name") == "trace_dependents" for step in snap.values["steps"])
    assert len(_router_calls(ranker)) == 1


async def test_the_metric_kind_gives_the_table_and_drops_an_extra_metric_nobody_named() -> None:
    fas = _fas()
    ranker = _ranker("metric", metric="dscr", metric2="icr")
    model = ScriptedModel()
    snap = await _ask(_graph(ranker, model=model, fas=fas), "Какой DSCR за 2016?")
    text = snap.values["draft"]
    assert text.startswith("dscr\n\n| Период | Значение |")
    # CLM дописал ICR, которого в вопросе нет: проверка названности его отбросила.
    assert "icr" not in text
    assert len(fas.ratio_calls) == 1
    # outside, роутер, шаг цикла «какой ещё» и проверка «назван ли ICR»: внутри хода метрики
    # CLM больше не спрашивают.
    assert len(ranker.calls) == 4
    assert set(_router_calls(ranker)[0]["questions"]) == {"kind", "then", "operation", "metric"}
    assert set(ranker.calls[2]["questions"]) == {"more"}
    assert set(ranker.calls[3]["questions"]) == {"named_more_1"}
    assert model.seen == []


async def test_two_metrics_are_answered_in_one_reply() -> None:
    fas = _fas()
    ranker = _ranker("metric", then="metric", metric="dscr")
    snap = await _ask(_graph(ranker, fas=fas), "DSCR и ICR за 2016")
    text = snap.values["draft"]
    assert "dscr\n\n| Период | Значение |" in text
    assert "icr\n\n| Период | Значение |" in text
    assert [call["metrics"] for call in fas.ratio_calls] == [["dscr"], ["icr"]]
    cells = {item["cell"] for item in snap.values["citations"]}
    assert {"U14", "U22", "U30", "U31"} <= cells
    steps = [step for step in snap.values["steps"] if step.get("kind") == "metric"]
    assert [step["metric"] for step in steps] == ["dscr", "icr"]
    assert len([s for s in snap.values["steps"] if s.get("kind") == "verdict"]) == 1
    assert text.endswith("icr — Коэффициент покрытия процентов")
    assert "dscr — Коэффициент покрытия обслуживания долга" in text
    assert snap.values["satisfactory"] is True
    assert [item["role"] for item in snap.values["messages"]] == ["user", "assistant"]


async def test_a_second_metric_that_is_not_named_is_said_so() -> None:
    fas = _fas()
    ranker = _ranker(
        "metric",
        then="metric",
        metric="dscr",
        metric2_probabilities={"icr": 0.30, "dscr": 0.28},
    )
    snap = await _ask(_graph(ranker, fas=fas), "DSCR и ещё что-то за 2016")
    text = snap.values["draft"]
    assert "dscr\n\n| Период | Значение |" in text
    assert "Второй показатель определить не удалось" in text
    assert "metrics_unclear" in snap.values["gaps"]
    assert snap.values["satisfactory"] is False
    assert len(fas.ratio_calls) == 1


async def test_a_metric_that_is_not_taken_opens_the_menu_at_once() -> None:
    fas = _fas()
    ranker = _ranker("metric", metric="dscr", metric_probabilities={"dscr": 0.40, "icr": 0.30})
    parser = _book()
    model = ScriptedModel()
    snap = await _ask(_graph(ranker, model=model, fas=fas, parser=parser), "Какой показатель?")
    assert snap.next == ("ask_user",)
    assert snap.values["ask"]["kind"] == "metric_pick"
    assert [item["metric"] for item in snap.values["ask"]["options"]] == ["dscr", "icr"]
    assert parser.list_row_calls == []
    assert model.seen == []
    assert fas.ratio_calls == []


@pytest.mark.parametrize("with_named_sheet", [False, True])
async def test_a_unique_dated_catalog_row_beats_an_unresolved_metric(with_named_sheet) -> None:
    fas = _fas()
    ranker = (
        _ranker("metric", metric="dscr", metric_probabilities={"dscr": 0.40, "icr": 0.30})
        .push("values", {"values": 0.95})
    )
    parser = FakeParser()
    parser.axes = [{"id": "forecast", "periods": [{"period_key": "2016"}]}]
    parser.rows[JOB] = [catalog_row("fees", "Custody fee", sheet="Trust", concept=None)]
    if with_named_sheet:
        parser.rows[JOB].append(
            catalog_row("other", "Custody fee", sheet="Retail", concept=None),
        )
    parser.observations[JOB, "fees"] = [
        observation("fees", "2016", "137", "Trust!C12", label="Custody fee")
    ]
    text = "Покажи Custody fee за 2016"
    if with_named_sheet:
        text += " на листе «Trust»"
    snap = await _ask(_graph(ranker, fas=fas, parser=parser), text)
    assert not snap.next
    assert "137" in snap.values["draft"]
    assert snap.values["satisfactory"] is True
    assert parser.list_row_calls == [JOB]
    assert fas.ratio_calls == []


async def test_duplicate_catalog_rows_do_not_bypass_the_metric_menu() -> None:
    fas = _fas()
    ranker = _ranker("metric", metric="dscr", metric_probabilities={"dscr": 0.40, "icr": 0.30})
    parser = FakeParser()
    parser.rows[JOB] = [
        catalog_row("fees", "Custody fee", sheet="Trust", concept=None),
        catalog_row("other", "Custody fee", sheet="Retail", concept=None),
    ]
    snap = await _ask(_graph(ranker, fas=fas, parser=parser), "Покажи Custody fee за 2016")
    assert snap.next == ("ask_user",)
    assert snap.values["ask"]["kind"] == "metric_pick"
    assert fas.ratio_calls == []


async def test_explicit_metric_id_still_owns_an_unresolved_metric_request() -> None:
    fas = _fas()
    ranker = _ranker("metric", metric="dscr", metric_probabilities={"dscr": 0.40, "icr": 0.30})
    parser = FakeParser()
    parser.rows[JOB] = [catalog_row("fees", "DSCR", sheet="Trust", concept=None)]
    snap = await _ask(_graph(ranker, fas=fas, parser=parser), "Покажи DSCR за 2016")
    assert snap.next == ("ask_user",)
    assert snap.values["ask"]["kind"] == "metric_pick"
    # Каталог уже прочитан смешанным маршрутом, второй раз его не читаем.
    assert parser.list_row_calls == [JOB]
    assert fas.ratio_calls == []


async def test_a_metric_answer_from_the_menu_gives_the_table() -> None:
    fas = _fas()
    ranker = _ranker("metric", metric="dscr", metric_probabilities={"dscr": 0.40, "icr": 0.30})
    graph = _graph(ranker, fas=fas)
    await _ask(graph, "Какой показатель?")
    snap = await _reply(graph, "2")
    assert snap.values["draft"].startswith("icr\n\n| Период | Значение |")


async def test_declining_the_metric_menu_does_not_route_again() -> None:
    fas = _fas()
    ranker = _ranker("metric", metric="dscr", metric_probabilities={"dscr": 0.40, "icr": 0.30})
    model = ScriptedModel().push_text("перевод")
    graph = _graph(ranker, model=model, fas=fas)
    await _ask(graph, "Какой показатель?")
    snap = await _reply(graph, "0")
    assert snap.values["draft"].startswith("Не понял, какую строку")
    assert len(_router_calls(ranker)) == 1


_UNSURE = {"metric": 0.40, "row": 0.35, "overview": 0.10, "other": 0.05}


async def test_an_unsure_kind_asks_which_path() -> None:
    ranker = _ranker("metric", kind_probabilities=_UNSURE)
    model = ScriptedModel()
    snap = await _ask(_graph(ranker, model=model, parser=_traffic_parser()), "Traffic Evolution?")
    assert snap.next == ("ask_user",)
    ask = snap.values["ask"]
    assert ask["kind"] == "route_pick"
    assert [item["kind"] for item in ask["options"]] == ["metric", "row"]
    assert snap.values["user_question"] == (
        "Не уверен, о чём вопрос. Выберите:\n\n"
        "1. значение показателя\n"
        "2. значение строки\n\n"
        "0 — ничего из этого. Напишите номер или название."
    )
    assert model.seen == []


async def test_a_path_menu_with_one_option_is_not_asked(
    caplog: pytest.LogCaptureFixture,
) -> None:
    single = {"row": 0.40, "metric": 0.10, "other": 0.05}
    ranker = _ranker("row", kind_probabilities=single)
    with caplog.at_level(logging.INFO, logger="finance_context_agent.graph"):
        snap = await _ask(_graph(ranker, parser=_traffic_parser()), "Покажи Traffic Evolution")
    assert snap.next == ()
    assert "1000" in snap.values["draft"]
    assert snap.values["ask"] == {}
    assert "router ask skipped reason=single_option kind=row kind_top=0.40" in _lines(caplog)
    assert "router ask options=1" not in _lines(caplog)


async def test_compare_chosen_from_the_path_menu_goes_to_the_word_rules() -> None:
    unsure = {"compare": 0.40, "row": 0.35, "other": 0.05}
    ranker = _ranker("compare", kind_probabilities=unsure).push_metric("dscr", {"dscr": 0.90})
    model = ScriptedModel()
    graph = _graph(ranker, model=model, fas=_fas())
    await _ask(graph, "Сравни DSCR 2015 и 2016")
    snap = await _reply(graph, "1")
    assert snap.values["draft"].startswith("dscr\n\n| Период | Значение |")
    assert model.seen == []


async def test_a_number_from_the_path_menu_runs_that_path() -> None:
    ranker = _ranker("metric", kind_probabilities=_UNSURE)
    graph = _graph(ranker, parser=_traffic_parser())
    await _ask(graph, "Покажи Traffic Evolution")
    snap = await _reply(graph, "2")
    assert "1000" in snap.values["draft"]
    assert snap.values["ask"] == {}
    assert snap.values["question"] == "Покажи Traffic Evolution"
    # Меню и ответ «2» не попадают в историю модели: после вопроса сразу ответ.
    assert [item["role"] for item in snap.values["messages"]] == ["user", "assistant"]


async def test_the_metric_number_from_the_path_menu_runs_the_metric_path() -> None:
    fas = _fas()
    ranker = _ranker("metric", kind_probabilities=_UNSURE)
    # Ход метрики после выбора пользователя спрашивает CLM про показатель сам.
    ranker.push_metric("dscr", {"dscr": 0.90, "icr": 0.05})
    graph = _graph(ranker, fas=fas)
    await _ask(graph, "Какой DSCR за 2016?")
    snap = await _reply(graph, "1")
    assert snap.values["draft"].startswith("dscr\n\n| Период | Значение |")


async def test_zero_from_the_path_menu_closes_it_without_the_model() -> None:
    ranker = _ranker("metric", kind_probabilities=_UNSURE)
    model = ScriptedModel()
    graph = _graph(ranker, model=model)
    await _ask(graph, "Странный вопрос")
    snap = await _reply(graph, "0")
    assert snap.values["draft"].startswith("Понял: ни один вариант не подходит.")
    assert snap.values["satisfactory"] is False
    assert "declined:route_pick" in snap.values["gaps"]
    assert model.seen == []
    assert len(_router_calls(ranker)) == 1


async def test_a_label_from_the_path_menu_is_a_choice() -> None:
    ranker = _ranker("metric", kind_probabilities=_UNSURE)
    graph = _graph(ranker, parser=_traffic_parser())
    await _ask(graph, "Покажи Traffic Evolution")
    snap = await _reply(graph, "значение строки")
    assert "1000" in snap.values["draft"]


async def test_other_text_from_the_path_menu_is_a_new_question() -> None:
    ranker = _ranker("metric", kind_probabilities=_UNSURE)
    ranker.push("social", {"social": 0.95, "books": 0.03, "other": 0.01})
    model = ScriptedModel()
    graph = _graph(ranker, model=model)
    await _ask(graph, "Странный вопрос")
    snap = await _reply(graph, "Здравствуйте, коллеги")
    assert snap.values["question"] == "Здравствуйте, коллеги"
    assert snap.values["draft"].startswith("Здравствуйте!")
    assert not model.seen
    assert snap.values["ask"] == {}


async def test_the_path_menu_survives_a_new_graph_on_the_same_checkpointer() -> None:
    saver = InMemorySaver()
    first = _ranker("metric", kind_probabilities=_UNSURE)
    await _ask(_graph(first, saver=saver, parser=_traffic_parser()), "Покажи Traffic Evolution")
    second = _graph(FakeRanker(), saver=saver, parser=_traffic_parser())
    snap = await _reply(second, "2")
    assert "1000" in snap.values["draft"]


async def test_a_clm_timeout_reports_route_unavailability(
    caplog: pytest.LogCaptureFixture,
) -> None:
    ranker = FakeRanker().push("books", BOOKS).fail()
    model = ScriptedModel()
    with caplog.at_level(logging.INFO, logger="finance_context_agent.graph"):
        snap = await _ask(_graph(ranker, model=model, parser=_brief_parser()), "Дай саммари")
    assert not any(step.get("name") == "book_brief" for step in snap.values["steps"])
    assert snap.values["satisfactory"] is False
    assert snap.values["gaps"] == ["clm_unavailable:route"]
    assert "clm unavailable step=route status=None" in _warnings(caplog)


async def test_no_leader_among_kinds_and_no_menu_falls_back_to_the_rules(
    caplog: pytest.LogCaptureFixture,
) -> None:
    flat = {name: 0.10 for name in ("metric", "why", "compare", "row", "overview", "books")}
    ranker = _ranker("other", kind_probabilities=flat)
    model = ScriptedModel().push_text("Кратко о книге.")
    with caplog.at_level(logging.INFO, logger="finance_context_agent.graph"):
        snap = await _ask(_graph(ranker, model=model, parser=_brief_parser()), "Дай саммари")
    assert any(step.get("name") == "book_brief" for step in snap.values["steps"])
    assert "router fallback reason=no_kind fallback=rules" in _warnings(caplog)


async def test_the_router_log_has_the_choice_but_not_the_question(
    caplog: pytest.LogCaptureFixture,
) -> None:
    fas = _fas()
    ranker = _ranker("metric", then="metric", metric="dscr")
    with caplog.at_level(logging.INFO, logger="finance_context_agent.graph"):
        await _ask(_graph(ranker, fas=fas), "Секретный вопрос про DSCR и ICR")
    lines = _lines(caplog)
    choice = [line for line in lines if line.startswith("router choice ")]
    assert len(choice) == 1
    assert choice[0].startswith(
        "router choice kind=metric kind_top=0.90 kind_second=0.02 then=metric "
        "metric=dscr metric_top=0.90 more=icr"
    )
    assert not any("Секретный" in line for line in lines)


async def test_without_the_analysis_service_the_router_asks_no_metric_question(
    caplog: pytest.LogCaptureFixture,
) -> None:
    ranker = _ranker("metric")
    model = ScriptedModel().push_text("перевод")
    with caplog.at_level(logging.INFO, logger="finance_context_agent.graph"):
        snap = await _ask(_graph(ranker, model=model), "Какой DSCR?")
    assert set(_router_calls(ranker)[0]["questions"]) == {"kind", "then", "operation"}
    assert snap.values["draft"].startswith("Не понял, какую строку")
    assert "router path=metric reason=no_metrics" in _lines(caplog)


async def test_a_broken_metric_catalog_leaves_the_router_without_metric_questions(
    caplog: pytest.LogCaptureFixture,
) -> None:
    fas = _fas()
    fas.error = FasError(429, "rate_limited")
    ranker = _ranker("metric")
    model = ScriptedModel().push_text("перевод")
    with caplog.at_level(logging.INFO, logger="finance_context_agent.graph"):
        await _ask(_graph(ranker, model=model, fas=fas), "Какой DSCR?")
    assert set(_router_calls(ranker)[0]["questions"]) == {"kind", "then", "operation"}
    assert "metric catalog unavailable status=429 code=rate_limited" in _lines(caplog)


async def test_a_long_catalog_is_split_into_parts_for_both_metric_questions() -> None:
    fas = FakeFas()
    for number in range(27):
        fas.add_metric(f"m{number:02d}", f"Определение m{number:02d}")
    fas.analyses["m03"] = _analysis("m03", 1.5, ("Outputs!A1", "Outputs!A2"), ("1", "2"))
    fas.analyses["m25"] = _analysis("m25", 2.5, ("Outputs!B1", "Outputs!B2"), ("3", "4"))
    # Первый запрос роутера: kind, then и по вопросу на часть каждого списка; второй — победители.
    ranker = (
        FakeRanker()
        .push("books", BOOKS)
        .push_answers(
            {
                "kind": ("metric", {"metric": 0.90, "row": 0.05}),
                "then": ("metric", {"metric": 0.90, "none": 0.05}),
                "metric_1": ("m03", {"m03": 0.80}),
                "metric_2": ("m26", {"m26": 0.80}),
            }
        )
        .push_answers({"metric": ("m03", {"m03": 0.90})})
        # Цикл «какой ещё»: у 27 метрик и «больше нет» варианты не влезают в один вопрос.
        .push_more("m25")
        .push_more("m25")
        # Второй шаг: обе части отвечают «больше нет», победителей спрашивать не о чем.
        .push_more()
        # m25 в вопросе по имени не назван: его называет CLM («назван ли»).
        .push_answers({"named_more_1": ("yes", {"yes": 0.90, "no": 0.10})})
    )
    snap = await _ask(_graph(ranker, fas=fas), "m03 и ещё показатель про последнюю метрику")
    first = _router_calls(ranker)[0]
    second = next(c for c in ranker.calls if set(c.get("questions", {})) == {"metric"})
    assert set(first["questions"]) == {"kind", "then", "operation", "metric_1", "metric_2"}
    assert all(len(options) <= 26 for options in first["questions"].values())
    assert set(second["questions"]) == {"metric"}
    more = [
        c
        for c in ranker.calls
        if c.get("questions") and all(n.startswith("more") for n in c["questions"])
    ]
    # Шаг цикла: части списка (каждая с «больше нет»), затем победители частей.
    assert [sorted(c["questions"]) for c in more[:2]] == [["more_1", "more_2"], ["more"]]
    assert all(len(options) <= 26 for c in more for options in c["questions"].values())
    assert all("none_left" in options for options in more[0]["questions"].values())
    assert [call["metrics"] for call in fas.ratio_calls] == [["m03"], ["m25"]]
    assert snap.values["draft"].startswith("m03\n\n")


# --- Второй показатель никогда не портит и не теряет первый ---------------------------------


def _missing(metric: str) -> dict[str, Any]:
    return {
        "analysis_id": f"a0-{metric}",
        "result_data": {
            "ratios": [{"metric": metric, "period_id": "2016", "status": "input_absent"}]
        },
        "citations": [],
        "needs_input": [{"kind": "concept", "reason": "concept_unknown", "subject": "cfads"}],
    }


def _concept_question(metric: str) -> dict[str, Any]:
    return {
        "question_id": f"q-{metric}",
        "kind": "concept",
        "subject": "cfads",
        "reason": "ambiguous",
        "needed_by": [metric],
        "status": "open",
        "candidates": [
            {"binding_key": "bk1", "row_ref": "DCF|10|DCF!r3", "label": "CFADS итого"},
            {"binding_key": "bk2", "row_ref": "DCF|20|DCF!r4", "label": "Денежный поток"},
        ],
    }


def _both(**route_kwargs: Any) -> FakeRanker:
    return _ranker("metric", then="metric", metric="dscr", **route_kwargs)


def _warnings(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [r.getMessage() for r in caplog.records if r.levelno >= logging.WARNING]


async def test_a_second_metric_that_asks_leaves_the_first_answer(
    caplog: pytest.LogCaptureFixture,
) -> None:
    fas = _fas()
    fas.analyses["icr"] = _missing("icr")
    fas.question_list = [_concept_question("icr")]
    with caplog.at_level(logging.INFO, logger="finance_context_agent.graph"):
        snap = await _ask(_graph(_both(), fas=fas), "DSCR и ICR за 2016")
    text = snap.values["draft"]
    assert snap.next == ()
    assert "dscr\n\n| Период | Значение |" in text
    assert (
        "Для icr сервис анализа спрашивает, какая строка соответствует понятию «cfads»: "
        "спросите про icr отдельно."
    ) in text
    assert "metric_needs_input:icr" in snap.values["gaps"]
    # Имя метрики и понятие вписал код: оба названия объявлены, по вхождению на каждое.
    assert snap.values["shown_labels"].count("icr") >= 2
    assert snap.values["shown_labels"].count("cfads") == 1
    assert snap.values["satisfactory"] is False
    assert "router then_metric asks metric=icr" in _warnings(caplog)


async def test_a_second_metric_that_fails_leaves_the_first_answer(
    caplog: pytest.LogCaptureFixture,
) -> None:
    class FailingSecond(FakeFas):
        async def ratios(self, user, job_id, metrics, *, key):
            if metrics == ["icr"]:
                raise FasError(500, "internal")
            return await super().ratios(user, job_id, metrics, key=key)

    fas = FailingSecond()
    fas.metrics = _fas().metrics
    fas.analyses = _fas().analyses
    with caplog.at_level(logging.INFO, logger="finance_context_agent.graph"):
        snap = await _ask(_graph(_both(), fas=fas), "DSCR и ICR за 2016")
    text = snap.values["draft"]
    assert "dscr\n\n| Период | Значение |" in text
    assert "Посчитать icr не удалось: сервис анализа ответил ошибкой." in text
    assert "metric_failed:icr" in snap.values["gaps"]
    assert snap.values["shown_labels"].count("icr") == 1
    assert snap.values["satisfactory"] is False
    failed = "router then_metric failed metric=icr status=500 code=internal"
    assert any(w.startswith(failed) for w in _warnings(caplog))


async def test_the_found_metric_is_not_offered_to_the_loop_again(
    caplog: pytest.LogCaptureFixture,
) -> None:
    fas = _fas()
    # CLM «повторяет» первый показатель: среди вариантов цикла его нет, ответ — «больше нет».
    ranker = _ranker("metric", then="metric", metric="dscr", metric2="dscr")
    with caplog.at_level(logging.INFO, logger="finance_context_agent.graph"):
        snap = await _ask(_graph(ranker, fas=fas), "DSCR и DSCR за 2016")
    more = next(c for c in ranker.calls if set(c.get("questions", {})) == {"more"})
    assert "dscr" not in more["questions"]["more"]
    assert "none_left" in more["questions"]["more"]
    assert "Второй показатель определить не удалось" in snap.values["draft"]
    assert "metrics_unclear" in snap.values["gaps"]
    assert "router then_metric skipped reason=second_not_taken" in _warnings(caplog)
    assert len(fas.ratio_calls) == 1


async def test_a_second_metric_that_is_not_named_is_a_warning(
    caplog: pytest.LogCaptureFixture,
) -> None:
    ranker = _ranker(
        "metric",
        then="metric",
        metric="dscr",
        metric2_probabilities={"icr": 0.30, "dscr": 0.28},
    )
    with caplog.at_level(logging.INFO, logger="finance_context_agent.graph"):
        await _ask(_graph(ranker, fas=_fas()), "DSCR и ещё что-то за 2016")
    assert "router then_metric skipped reason=second_not_taken" in _warnings(caplog)


async def test_a_first_metric_that_asks_keeps_the_second_in_the_pause(
    caplog: pytest.LogCaptureFixture,
) -> None:
    fas = _fas()
    fas.analyses["dscr"] = _missing("dscr")
    fas.question_list = [_concept_question("dscr")]
    with caplog.at_level(logging.INFO, logger="finance_context_agent.graph"):
        snap = await _ask(_graph(_both(), fas=fas), "DSCR и ICR за 2016")
    assert snap.next == ("ask_user",)
    assert "Про icr" not in snap.values["user_question"]
    assert snap.values["ask"]["then"] == "metric"
    assert snap.values["ask"]["metrics"] == ["icr"]
    carried = "router then carried_in_pause then=metric metrics=icr kind=concept_pick"
    assert carried in _lines(caplog)


async def test_a_second_metric_without_the_period_keeps_the_numbers_of_the_first() -> None:
    fas = _fas()
    later = _analysis("icr", 3.25, ("Outputs!U30", "Outputs!U31"), ("260", "80"))
    later["result_data"]["ratios"][0]["period_id"] = "2015"
    fas.analyses["icr"] = later
    snap = await _ask(_graph(_both(), fas=fas), "DSCR и ICR за 2016")
    text = snap.values["draft"]
    assert "| 2016 | 1.88 |" in text
    assert "icr за 2016 не рассчитан" in text
    assert not any(str(gap).startswith("number:") for gap in snap.values["gaps"])
    assert "period_absent:2016" in snap.values["gaps"]
    assert snap.values["satisfactory"] is False
    assert snap.values["calculations"]
    assert {item["cell"] for item in snap.values["citations"]} >= {"U14", "U22"}


async def test_a_first_metric_without_the_period_does_not_cost_the_second_table() -> None:
    fas = _fas()
    earlier = _analysis("dscr", 1.88, ("Outputs!U14", "Outputs!U22"), ("120.5", "64"))
    earlier["result_data"]["ratios"][0]["period_id"] = "2015"
    fas.analyses["dscr"] = earlier
    snap = await _ask(_graph(_both(), fas=fas), "DSCR и ICR за 2016")
    text = snap.values["draft"]
    assert "dscr за 2016 не рассчитан" in text
    assert "icr\n\n| Период | Значение |" in text
    assert "| 2016 | 3.25 |" in text
    assert not any(str(gap).startswith("number:") for gap in snap.values["gaps"])
    assert "period_absent:2016" in snap.values["gaps"]
    assert snap.values["satisfactory"] is False


@pytest.mark.parametrize("then", ["compare"])
async def test_a_later_part_of_the_question_is_not_lost_silently(
    then: str, caplog: pytest.LogCaptureFixture
) -> None:
    ranker = _ranker("metric", then=then, metric="dscr")
    # Сравнение книг (имя файла) отвечает вторую часть: книги b.xlsx среди своих нет, и это названо.
    with caplog.at_level(logging.INFO, logger="finance_context_agent.graph"):
        snap = await _ask(_graph(ranker, fas=_fas()), "DSCR за 2016 и сравни с b.xlsx")
    text = snap.values["draft"]
    assert "dscr\n\n| Период | Значение |" in text
    assert "Книги b.xlsx нет среди ваших." in text
    assert "compare_sides:dscr" in snap.values["gaps"]
    assert snap.values["satisfactory"] is False
    assert "compare skipped reason=book_not_found" in _lines(caplog)


# --- Выбор человека живёт один ход -----------------------------------------------------------


async def test_a_path_chosen_from_the_menu_does_not_outlive_a_failed_turn() -> None:
    class Broken(FakeFas):
        async def ratios(self, user, job_id, metrics, *, key):
            raise FasError(500, "internal")

    fas = Broken()
    fas.metrics = _fas().metrics
    ranker = _ranker("metric", kind_probabilities=_UNSURE)
    ranker.push_metric("dscr", {"dscr": 0.90, "icr": 0.05})
    ranker.push_answers({"named": ("yes", {"yes": 0.9, "no": 0.1})})
    model = ScriptedModel().push_text("Здравствуйте.")
    graph = _graph(ranker, model=model, fas=fas, parser=_traffic_parser())
    await _ask(graph, "Покажи Traffic Evolution")
    with pytest.raises(FasError):
        await _reply(graph, "1")
    ranker.push("books", BOOKS).push_answers({"follow": ("no", {"no": 0.9})}).push_route("other")
    snap = await _ask(graph, "Покажи Traffic Evolution")
    assert "scope_unresolved" in snap.values["gaps"]
    assert not model.seen
    # Запросы роутера (с вопросом «then»): первый ход и новый ход. Принудительный путь
    # спрашивает CLM без «then», поэтому третий запрос сюда не входит.
    assert len([c for c in _router_calls(ranker) if "then" in c["questions"]]) == 2


# --- Запасные пути роутера говорят причину ---------------------------------------------------


async def test_no_kind_is_a_warning(caplog: pytest.LogCaptureFixture) -> None:
    flat = {name: 0.10 for name in ("metric", "why", "compare", "row", "overview", "books")}
    ranker = _ranker("other", kind_probabilities=flat)
    model = ScriptedModel().push_text("перевод")
    with caplog.at_level(logging.INFO, logger="finance_context_agent.graph"):
        await _ask(_graph(ranker, model=model), "что-то")
    assert "router fallback reason=no_kind fallback=rules" in _warnings(caplog)


async def test_an_empty_path_menu_is_a_warning(
    caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    from finance_context_agent import graph as graph_module

    monkeypatch.setattr(graph_module, "PATH_LABELS", {})
    ranker = _ranker("metric", kind_probabilities=_UNSURE)
    model = ScriptedModel().push_text("перевод")
    with caplog.at_level(logging.INFO, logger="finance_context_agent.graph"):
        await _ask(_graph(ranker, model=model), "что-то")
    assert "router fallback reason=empty_menu fallback=rules" in _warnings(caplog)


async def test_an_empty_metric_menu_is_not_no_leader(
    caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    from finance_context_agent import routing

    real = routing.decide_margin

    def ghost(probabilities, keys, *, menu_open, margins):
        if "dscr" in keys:
            return {"act": "menu", "keys": ["ghost"]}
        return real(probabilities, keys, menu_open=menu_open, margins=margins)

    monkeypatch.setattr(routing, "decide_margin", ghost)
    ranker = _ranker("metric", metric="dscr")
    model = ScriptedModel().push_text("перевод")
    with caplog.at_level(logging.INFO, logger="finance_context_agent.graph"):
        await _ask(_graph(ranker, model=model, fas=_fas()), "Какой показатель?")
    assert "router path=metric reason=empty_menu" in _lines(caplog)
    assert "router path=metric reason=no_leader" not in _lines(caplog)


async def test_a_metric_that_falls_back_to_the_row_is_a_warning(
    caplog: pytest.LogCaptureFixture,
) -> None:
    ranker = _ranker("metric")
    model = ScriptedModel().push_text("перевод")
    with caplog.at_level(logging.INFO, logger="finance_context_agent.graph"):
        await _ask(_graph(ranker, model=model), "Какой DSCR?")
    assert "router path=metric fallback=row" in _warnings(caplog)


async def test_a_why_that_falls_back_to_the_row_is_a_warning(
    caplog: pytest.LogCaptureFixture,
) -> None:
    ranker = _ranker("why")
    model = ScriptedModel().push_text("перевод")
    with caplog.at_level(logging.INFO, logger="finance_context_agent.graph"):
        await _ask(_graph(ranker, model=model, parser=_influence_parser()), "Почему всё так?")
    assert "router path=why fallback=row" in _warnings(caplog)


async def test_an_overview_without_a_book_names_the_reason(
    caplog: pytest.LogCaptureFixture,
) -> None:
    ranker = _ranker("overview")
    model = ScriptedModel().push_text("Откройте книгу.")
    graph = _graph(ranker, model=model)
    with caplog.at_level(logging.INFO, logger="finance_context_agent.graph"):
        await graph.ainvoke(new_turn_input("Что в книге?"), run_config("t"), durability="sync")
    assert "router path=overview via=llm reason=no_book" in _lines(caplog)


async def test_the_router_says_why_it_asks_no_metric_question(
    caplog: pytest.LogCaptureFixture,
) -> None:
    broken = _fas()
    broken.error = FasError(429, "rate_limited")
    empty = FakeFas()
    cases = [
        ("no_fas", None, True),
        ("no_book", _fas(), False),
        ("catalog_unavailable", broken, True),
        ("empty_catalog", empty, True),
    ]
    for reason, fas, with_book in cases:
        caplog.clear()
        ranker = _ranker("other")
        model = ScriptedModel().push_text("Здравствуйте.")
        graph = _graph(ranker, model=model, fas=fas)
        job = JOB if with_book else None
        with caplog.at_level(logging.INFO, logger="finance_context_agent.graph"):
            await graph.ainvoke(
                new_turn_input("Привет", job), run_config(reason), durability="sync"
            )
        assert f"router metrics skipped reason={reason}" in _lines(caplog), reason


async def test_compare_chosen_by_a_person_takes_the_same_way_as_compare_from_the_router() -> None:
    question = "На что влияет EBITDA?"
    by_router = await _ask(_graph(_ranker("compare"), parser=_influence_parser()), question)
    unsure = {"compare": 0.40, "row": 0.35, "other": 0.05}
    graph = _graph(_ranker("compare", kind_probabilities=unsure), parser=_influence_parser())
    await _ask(graph, question)
    by_person = await _reply(graph, "1")
    assert "Прямые зависимости" in by_router.values["draft"]
    assert by_person.values["draft"] == by_router.values["draft"]


async def test_a_single_metric_option_asks_the_metric_menu_like_a_person_choice() -> None:
    single = {"metric": 0.40, "row": 0.05, "other": 0.05}
    # Роутер не уверен в показателе (miss): с route вышел бы ход строки, а не меню.
    ranker = (
        FakeRanker()
        .push("books", BOOKS)
        .push_route(
            "metric", kind_probabilities=single, metric="dscr", metric_probabilities={"dscr": 0.10}
        )
        .push_metric("dscr", {"dscr": 0.40, "icr": 0.30})
    )
    snap = await _ask(_graph(ranker, fas=_fas()), "Какой показатель?")
    assert snap.next == ("ask_user",)
    assert snap.values["ask"]["kind"] == "metric_pick"


@pytest.mark.parametrize("router", [False, True])
async def test_empty_rules_are_logged_before_the_model_loop(
    caplog: pytest.LogCaptureFixture, router: bool
) -> None:
    ranker = FakeRanker().push("books", BOOKS)
    if router:
        flat = {name: 0.10 for name in ("metric", "why", "compare", "row", "overview", "books")}
        ranker.push_route("other", kind_probabilities=flat)
    model = ScriptedModel().push_text("Привет.")
    with caplog.at_level(logging.INFO, logger="finance_context_agent.graph"):
        await _ask(_graph(ranker, model=model, router=router), "Привет")
    assert "rules empty fallback=llm" in _lines(caplog)


# --- Каталог сервиса анализа отказал: расчёт не подменяется числом строки -------------------

_COMPONENTS = "Рассчитай Traffic Evolution по компонентам"
_DOWN = "Сервис анализа сейчас не отвечает — посчитать показатель нельзя. Спросите позже."


def _warnings_only(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]


async def test_a_failed_catalog_does_not_turn_a_metric_into_a_row_number(
    caplog: pytest.LogCaptureFixture,
) -> None:
    fas = _fas()
    fas.error = FasError(503, "dependency_unavailable", unavailable=True)
    ranker = _ranker("metric")
    model = ScriptedModel().push_text("перевод")
    with caplog.at_level(logging.INFO, logger="finance_context_agent.graph"):
        graph = _graph(ranker, model=model, fas=fas, parser=_traffic_parser())
        snap = await _ask(graph, _COMPONENTS)
    assert snap.values["draft"] == _DOWN
    assert "1000" not in snap.values["draft"]
    assert snap.values["gaps"] == ["fas_unavailable:catalog"]
    assert snap.values["satisfactory"] is False
    assert model.seen == []
    assert "router path=metric reason=catalog_unavailable" in _warnings_only(caplog)
    assert "router path=metric fallback=row" not in _lines(caplog)


async def test_a_catalog_that_answered_503_to_every_request_is_a_failure_too() -> None:
    # Настоящий клиент: GET /v1/metrics и все карточки отвечают 503, capabilities — 200.
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/v1/capabilities":
            return httpx.Response(200, json={"metrics": ["dscr", "icr"]})
        return httpx.Response(
            503,
            json={
                "type": "about:blank",
                "title": "dependency_unavailable",
                "status": 503,
                "detail": "dependency_unavailable",
                "code": "dependency_unavailable",
                "retryable": True,
                "retry_after": 1,
            },
        )

    async def no_sleep(_seconds: float) -> None:
        return None

    http = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    fas = FasClient("http://fas", client=http, wait=1.0, sleep=no_sleep)
    ranker = _ranker("metric")
    snap = await _ask(_graph(ranker, fas=fas, parser=_traffic_parser()), _COMPONENTS)  # type: ignore[arg-type]
    assert snap.values["draft"] == _DOWN
    assert snap.values["gaps"] == ["fas_unavailable:catalog"]


async def test_a_service_without_metrics_or_not_configured_still_answers_from_the_row(
    caplog: pytest.LogCaptureFixture,
) -> None:
    # Показателей нет по существу (сервис не настроен или каталог пуст без сбоя): строка книги.
    for name, fas in (("no_fas", None), ("empty_catalog", FakeFas())):
        caplog.clear()
        ranker = _ranker("metric")
        graph = _graph(ranker, fas=fas, parser=_traffic_parser())
        with caplog.at_level(logging.INFO, logger="finance_context_agent.graph"):
            snap = await _ask(graph, _COMPONENTS, thread=name)
        assert "1000" in snap.values["draft"], name
        assert f"router metrics skipped reason={name}" in _lines(caplog), name


async def test_a_metric_from_the_path_menu_is_not_a_row_number_when_the_catalog_fails() -> None:
    fas = _fas()
    fas.error = FasError(503, "dependency_unavailable", unavailable=True)
    ranker = _ranker("metric", kind_probabilities=_UNSURE)
    graph = _graph(ranker, fas=fas, parser=_traffic_parser())
    await _ask(graph, _COMPONENTS)
    snap = await _reply(graph, "1")
    assert snap.values["draft"] == _DOWN
    assert snap.values["gaps"] == ["fas_unavailable:catalog"]
    assert snap.values["satisfactory"] is False


# --- Вторая метрика переживает меню ----------------------------------------------------------


def _both_tables(text: str) -> bool:
    return "dscr\n\n| Период | Значение |" in text and "icr\n\n| Период | Значение |" in text


async def test_the_second_metric_survives_the_path_menu() -> None:
    fas = _fas()
    ranker = _ranker("metric", kind_probabilities=_UNSURE, then="metric", metric="dscr")
    # Ход метрики после выбора человека спрашивает CLM про показатель сам.
    ranker.push_metric("dscr", {"dscr": 0.90, "icr": 0.05})
    graph = _graph(ranker, fas=fas)
    snap = await _ask(graph, "Какой DSCR и ICR за 2016?")
    assert snap.values["ask"]["kind"] == "route_pick"
    snap = await _reply(graph, "1")
    assert _both_tables(snap.values["draft"])
    assert [call["metrics"] for call in fas.ratio_calls] == [["dscr"], ["icr"]]
    assert snap.values["gaps"] == []
    assert snap.values["satisfactory"] is True


async def test_merged_metrics_keep_the_labels_of_the_first_one_declared() -> None:
    # Подписи первой метрики (имя, период с цифрами) доходят до сверки вместе с подписями второй.
    fas = _fas()
    fas.analyses["dscr"]["result_data"]["ratios"][0]["period_id"] = "2031 H2"
    for cited in fas.analyses["dscr"]["citations"]:
        cited["period_id"] = "2031 H2"
    ranker = _ranker(
        "metric", kind_probabilities=_UNSURE, then="metric", metric="dscr"
    )
    ranker.push_metric("dscr", {"dscr": 0.90, "icr": 0.05})
    graph = _graph(ranker, fas=fas)
    await _ask(graph, "Какой DSCR и ICR?")
    snap = await _reply(graph, "1")
    assert _both_tables(snap.values["draft"])
    labels = snap.values["shown_labels"]
    assert "dscr" in labels
    assert "icr" in labels
    assert "2031 H2" in labels
    assert "2016" in labels
    assert snap.values["gaps"] == []
    assert snap.values["satisfactory"] is True


async def test_the_second_metric_survives_the_metric_menu() -> None:
    fas = _fas()
    ranker = _ranker(
        "metric",
        then="metric",
        metric="dscr",
        metric_probabilities={"dscr": 0.40, "icr": 0.30},
    )
    graph = _graph(ranker, fas=fas)
    snap = await _ask(graph, "Какой DSCR и ICR за 2016?")
    assert snap.values["ask"]["kind"] == "metric_pick"
    snap = await _reply(graph, "1")
    assert _both_tables(snap.values["draft"])
    assert [call["metrics"] for call in fas.ratio_calls] == [["dscr"], ["icr"]]
    assert snap.values["gaps"] == []


async def test_a_metric_menu_choice_leaves_the_other_named_metric_to_be_counted() -> None:
    fas = _fas()
    ranker = _ranker(
        "metric",
        then="metric",
        metric="dscr",
        metric_probabilities={"dscr": 0.40, "icr": 0.30},
    )
    graph = _graph(ranker, fas=fas)
    await _ask(graph, "Какой DSCR и ICR за 2016?")
    snap = await _reply(graph, "2")
    # Оба названы в вопросе: человек выбрал ICR первым, DSCR считается следом и не теряется.
    assert snap.values["draft"].startswith("icr\n\n| Период | Значение |")
    assert _both_tables(snap.values["draft"])
    assert [call["metrics"] for call in fas.ratio_calls] == [["icr"], ["dscr"]]
    assert snap.values["gaps"] == []


async def test_a_second_metric_that_fails_after_the_menu_leaves_the_first_answer() -> None:
    class FailingSecond(FakeFas):
        async def ratios(self, user, job_id, metrics, *, key):
            if metrics == ["icr"]:
                raise FasError(500, "internal")
            return await super().ratios(user, job_id, metrics, key=key)

    fas = FailingSecond()
    fas.metrics = _fas().metrics
    fas.analyses = _fas().analyses
    ranker = _ranker(
        "metric",
        then="metric",
        metric="dscr",
        metric_probabilities={"dscr": 0.40, "icr": 0.30},
    )
    graph = _graph(ranker, fas=fas)
    await _ask(graph, "Какой DSCR и ICR за 2016?")
    snap = await _reply(graph, "1")
    assert "dscr\n\n| Период | Значение |" in snap.values["draft"]
    assert "Посчитать icr не удалось: сервис анализа ответил ошибкой." in snap.values["draft"]
    assert "metric_failed:icr" in snap.values["gaps"]


async def test_a_first_metric_that_asks_after_the_menu_keeps_the_second_in_the_pause(
    caplog: pytest.LogCaptureFixture,
) -> None:
    fas = _fas()
    fas.analyses["dscr"] = _missing("dscr")
    fas.question_list = [_concept_question("dscr")]
    ranker = _ranker(
        "metric",
        then="metric",
        metric="dscr",
        metric_probabilities={"dscr": 0.40, "icr": 0.30},
    )
    graph = _graph(ranker, fas=fas)
    await _ask(graph, "Какой DSCR и ICR за 2016?")
    with caplog.at_level(logging.INFO, logger="finance_context_agent.graph"):
        snap = await _reply(graph, "1")
    assert snap.next == ("ask_user",)
    assert "Про icr" not in snap.values["user_question"]
    assert snap.values["ask"]["then"] == "metric"
    assert snap.values["ask"]["metrics"] == ["icr"]
    carried = "router then carried_in_pause then=metric metrics=icr kind=concept_pick"
    assert carried in _lines(caplog)


async def test_a_pause_saved_without_the_new_fields_continues_as_before() -> None:
    fas = _fas()
    ranker = _ranker(
        "metric",
        then="metric",
        metric="dscr",
        metric_probabilities={"dscr": 0.40, "icr": 0.30},
    )
    graph = _graph(ranker, fas=fas)
    await _ask(graph, "Какой DSCR и ICR за 2016?")
    ask = {
        key: value
        for key, value in (await graph.aget_state(run_config("t"))).values["ask"].items()
        if key not in ("then", "metrics")
    }
    await graph.aupdate_state(run_config("t"), {"ask": ask})
    snap = await _reply(graph, "1")
    # Вторая часть потеряна молча (пауза не несёт её): это названо, ответ не полный.
    assert snap.values["satisfactory"] is False
    assert snap.values["gaps"] == ["plan_unmet:icr:part"]
    assert snap.values["draft"].startswith("dscr\n\n| Период | Значение |")
    assert "icr\n\n|" not in snap.values["draft"]
    assert len(fas.ratio_calls) == 1


async def test_the_next_question_does_not_inherit_the_second_metric() -> None:
    fas = _fas()
    ranker = _ranker(
        "metric",
        kind_probabilities=_UNSURE,
        then="metric",
        metric="dscr",
    )
    ranker.push_metric("dscr", {"dscr": 0.90, "icr": 0.05})
    graph = _graph(ranker, fas=fas)
    await _ask(graph, "Какой DSCR и ICR за 2016?")
    snap = await _reply(graph, "1")
    assert snap.values["route"] == {}
    assert snap.values["ask"] == {}


# --- Выключенный роутер не исполняет сохранённый маршрут ------------------------------------


class _RulesRanker(FakeRanker):
    """Отвечает без очереди: тема книги, а правила видят вопрос «не про показатель»."""

    async def choose(self, state, criteria, **_kwargs):
        self.calls.append({"state": state, "criteria": dict(criteria)})
        return Choice("books", dict(BOOKS))

    async def choose_many(self, state, questions):
        if "row" in questions or "verify" in questions:
            # Строка по смыслу: единственная подпись идёт сразу в ``verify``, без ``row``.
            raise ModelError("row meaning not scripted")
        shown = {name: dict(item[1]) for name, item in questions.items()}
        self.calls.append({"state": state, "questions": shown})
        return {
            "kind": Choice("other", {"metric": 0.05, "other": 0.90}),
            "metric": Choice("dscr", {"dscr": 0.90}),
        }


async def test_a_path_menu_answered_after_the_router_was_switched_off_runs_the_rules(
    caplog: pytest.LogCaptureFixture,
) -> None:
    saver = InMemorySaver()
    fas = _fas()
    ranker = _ranker("metric", kind_probabilities=_UNSURE)
    await _ask(_graph(ranker, saver=saver, fas=fas), "Какой DSCR за 2016?")
    # Процесс перезапущен с ROUTER_ENABLED=false на том же хранилище; правила видят «не метрика».
    model = ScriptedModel().push_text("Расскажу своими словами.")
    off = _graph(_RulesRanker(), model=model, saver=saver, fas=fas, router=False)
    with caplog.at_level(logging.INFO, logger="finance_context_agent.graph"):
        snap = await _reply(off, "1")
    assert fas.ratio_calls == []
    # Ответили правила по словам (ход строки), а не выбранный путь «показатель».
    assert snap.values["draft"].startswith("Не понял, какую строку")
    assert snap.values["route"] == {}
    assert "router route dropped reason=router_off kind=metric" in _lines(caplog)


async def test_a_zero_from_the_path_menu_after_the_switch_off_runs_the_rules() -> None:
    saver = InMemorySaver()
    ranker = _ranker("metric", kind_probabilities=_UNSURE)
    await _ask(_graph(ranker, saver=saver, parser=_traffic_parser()), "Покажи Traffic Evolution")
    # «0» закрывает меню и при выключенном роутере: путь не запускается, правила не читают строку.
    off = _graph(
        _RulesRanker(),
        saver=saver,
        parser=_traffic_parser(),
        router=False,
    )
    snap = await _reply(off, "0")
    assert snap.values["draft"].startswith("Понял: ни один вариант не подходит.")
    assert "1000" not in snap.values["draft"]


async def test_a_route_kept_in_the_state_is_not_run_when_the_router_is_off(
    caplog: pytest.LogCaptureFixture,
) -> None:
    # Маршрут без паузы: выбранный путь лежит в состоянии, а флаг уже выключен.
    fas = _fas()
    model = ScriptedModel().push_text("Расскажу своими словами.")
    graph = _graph(_RulesRanker(), model=model, fas=fas, router=False)
    question = "Какой DSCR за 2016?"
    state = {**new_turn_input(question, JOB), "route": {"kind": "metric", "question": question}}
    with caplog.at_level(logging.INFO, logger="finance_context_agent.graph"):
        await graph.ainvoke(state, run_config("t"), durability="sync")
    assert fas.ratio_calls == []
    assert "router route dropped reason=router_off kind=metric" in _lines(caplog)


async def test_a_route_is_still_run_when_the_router_is_on() -> None:
    fas = _fas()
    ranker = FakeRanker().push_metric("dscr", {"dscr": 0.9})
    graph = _graph(ranker, fas=fas)
    question = "Какой DSCR за 2016?"
    state = {**new_turn_input(question, JOB), "route": {"kind": "metric", "question": question}}
    await graph.ainvoke(state, run_config("t"), durability="sync")
    assert [call["metrics"] for call in fas.ratio_calls] == [["dscr"]]


async def test_a_metric_menu_of_the_router_answered_after_the_switch_off_gives_one_metric(
    caplog: pytest.LogCaptureFixture,
) -> None:
    # Само меню показателя живёт и без роутера, а «и ICR» из него — понимание роутера.
    saver = InMemorySaver()
    fas = _fas()
    ranker = _ranker(
        "metric",
        then="metric",
        metric="dscr",
        metric_probabilities={"dscr": 0.40, "icr": 0.30},
    )
    await _ask(_graph(ranker, saver=saver, fas=fas), "Какой DSCR и ICR за 2016?")
    off = _graph(FakeRanker(), saver=saver, fas=fas, router=False)
    with caplog.at_level(logging.INFO, logger="finance_context_agent.graph"):
        snap = await _reply(off, "1")
    assert snap.values["draft"].startswith("dscr\n\n| Период | Значение |")
    assert "icr\n\n|" not in snap.values["draft"]
    assert len(fas.ratio_calls) == 1
    assert "router then dropped reason=router_off then=metric" in _lines(caplog)


# --- Человек выбрал «показатель»: нет показателя — сказанная причина, а не число строки ------

_NAME_IT = "Не удалось выбрать показатель — назовите его по имени."


async def _picked_metric(fas, tail, caplog, monkeypatch=None):
    """Меню пути → человек выбрал «показатель»; ``tail`` — ответы CLM для хода метрики."""
    ranker = _ranker("metric", kind_probabilities=_UNSURE)
    tail(ranker)
    graph = _graph(ranker, fas=fas, parser=_traffic_parser())
    await _ask(graph, _COMPONENTS)
    with caplog.at_level(logging.INFO, logger="finance_context_agent.graph"):
        return await _reply(graph, "1")


async def test_a_picked_metric_with_an_empty_catalog_says_so(
    caplog: pytest.LogCaptureFixture,
) -> None:
    snap = await _picked_metric(FakeFas(), lambda ranker: None, caplog)
    assert snap.values["draft"] == "В сервисе анализа нет активных показателей."
    assert snap.values["gaps"] == ["metric_unavailable:empty_catalog"]
    assert snap.values["satisfactory"] is False
    assert "router path=metric reason=empty_catalog" in _warnings_only(caplog)


async def test_a_picked_metric_without_the_analysis_service_says_so(
    caplog: pytest.LogCaptureFixture,
) -> None:
    # Меню пути предлагает «показатель» и без сервиса анализа: выбор человека — не повод
    # молча отвечать числом строки.
    snap = await _picked_metric(None, lambda ranker: None, caplog)
    assert snap.values["draft"] == "Сервис анализа не подключён — посчитать показатель нельзя."
    assert "1000" not in snap.values["draft"]
    assert snap.values["gaps"] == ["metric_unavailable:no_fas"]
    assert snap.values["satisfactory"] is False
    assert "router path=metric reason=no_fas" in _warnings_only(caplog)


async def test_a_picked_metric_without_an_open_book_says_so(
    caplog: pytest.LogCaptureFixture,
) -> None:
    ranker = _ranker("metric", kind_probabilities=_UNSURE)
    graph = _graph(ranker, fas=_fas(), parser=_traffic_parser())
    await graph.ainvoke(new_turn_input(_COMPONENTS, None), run_config("t"), durability="sync")
    with caplog.at_level(logging.INFO, logger="finance_context_agent.graph"):
        snap = await _reply(graph, "1")
    assert snap.values["draft"] == "Книга не открыта — показатель считать не по чему."
    assert snap.values["gaps"] == ["metric_unavailable:no_book"]
    assert snap.values["satisfactory"] is False
    assert "router path=metric reason=no_book" in _warnings_only(caplog)


async def test_a_picked_metric_with_a_failed_clm_says_so(
    caplog: pytest.LogCaptureFixture,
) -> None:
    snap = await _picked_metric(_fas(), lambda ranker: ranker.fail(), caplog)
    assert snap.values["draft"] == _NAME_IT
    assert "1000" not in snap.values["draft"]
    assert snap.values["gaps"] == ["metric_unchosen:clm_failed"]
    assert "router path=metric reason=clm_failed" in _warnings_only(caplog)


async def test_a_picked_metric_without_a_leader_says_so(
    caplog: pytest.LogCaptureFixture,
) -> None:
    snap = await _picked_metric(
        _fas(), lambda ranker: ranker.push_metric("dscr", {"dscr": 0.10, "icr": 0.05}), caplog
    )
    assert snap.values["draft"] == _NAME_IT
    assert snap.values["gaps"] == ["metric_unchosen:no_leader"]
    assert snap.values["satisfactory"] is False
    assert "router path=metric reason=no_leader" in _warnings_only(caplog)


async def test_a_picked_metric_with_an_empty_menu_says_so(
    caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    from finance_context_agent import graph as graph_module

    real = graph_module.decide_margin

    def ghost(probabilities, keys, *, menu_open, margins):
        if "dscr" in keys:
            return {"act": "menu", "keys": ["ghost"]}
        return real(probabilities, keys, menu_open=menu_open, margins=margins)

    monkeypatch.setattr(graph_module, "decide_margin", ghost)
    snap = await _picked_metric(
        _fas(), lambda ranker: ranker.push_metric("dscr", {"dscr": 0.9}), caplog
    )
    assert snap.values["draft"] == _NAME_IT
    assert snap.values["gaps"] == ["metric_unchosen:empty_menu"]
    assert "router path=metric reason=empty_menu" in _warnings_only(caplog)


# --- Кто выбрал путь: человек или код ------------------------------------------------------

_SINGLE_METRIC = {"metric": 0.40, "row": 0.05, "other": 0.05}
_ROW_QUESTION = "Покажи Traffic Evolution"


@pytest.mark.parametrize(
    ("name", "fas"), [("no_fas", None), ("empty_catalog", FakeFas())], ids=lambda x: str(x)[:20]
)
async def test_an_auto_taken_single_metric_option_without_metrics_gives_the_row(
    caplog: pytest.LogCaptureFixture, name: str, fas: FakeFas | None
) -> None:
    # Единственный вариант меню взял код, а не человек: «показателя нет» — повод для строки.
    ranker = _ranker("metric", kind_probabilities=_SINGLE_METRIC)
    graph = _graph(ranker, fas=fas, parser=_traffic_parser())
    with caplog.at_level(logging.INFO, logger="finance_context_agent.graph"):
        snap = await _ask(graph, _ROW_QUESTION)
    assert snap.next == ()
    assert "1000" in snap.values["draft"]
    assert not any(str(gap).startswith("metric_unavailable") for gap in snap.values["gaps"])
    assert "router ask skipped reason=single_option kind=metric kind_top=0.40" in _lines(caplog)
    assert f"router auto_choice metric unmet reason={name} fallback=row" in _warnings(caplog)


async def test_a_person_choosing_the_metric_path_without_the_service_is_refused() -> None:
    ranker = _ranker("metric", kind_probabilities=_UNSURE)
    graph = _graph(ranker, fas=None, parser=_traffic_parser())
    await _ask(graph, _ROW_QUESTION)
    snap = await _reply(graph, "1")
    assert snap.values["draft"] == "Сервис анализа не подключён — посчитать показатель нельзя."
    assert snap.values["gaps"] == ["metric_unavailable:no_fas"]
    assert snap.values["satisfactory"] is False


# --- Вторая часть вопроса доживает до ответа через вопрос сервиса анализа --------------------


def _two_metrics() -> FakeFas:
    fas = (
        FakeFas()
        .add_metric("npv", "Чистая приведённая стоимость")
        .add_metric("irr", "Внутренняя норма доходности")
    )
    fas.analyses["npv"] = _missing("npv")
    fas.analyses["irr"] = _analysis("irr", 0.14, ("Outputs!V1", "Outputs!V2"), ("5", "7"))
    fas.question_list = [_concept_question("npv")]
    fas.after_decision["npv"] = _analysis("npv", 77.5, ("Outputs!W1", "Outputs!W2"), ("90", "12"))
    return fas


_NPV_MENU = {"npv": 0.40, "irr": 0.30}


async def test_the_second_part_survives_the_metric_menu_and_the_service_question() -> None:
    fas = _two_metrics()
    ranker = _ranker(
        "metric",
        then="metric",
        metric="npv",
        metric_probabilities=_NPV_MENU,
    )
    graph = _graph(ranker, fas=fas)
    snap = await _ask(graph, "Какой NPV и ещё один показатель за 2016?")
    assert snap.values["ask"]["kind"] == "metric_pick"
    snap = await _reply(graph, "1")
    assert snap.next == ("ask_user",)
    assert snap.values["ask"]["then"] == "metric"
    snap = await _reply(graph, "1")
    assert snap.next == ()
    assert snap.values["draft"].startswith("npv\n\n| Период | Значение |")
    assert "Второй показатель определить не удалось" in snap.values["draft"]
    assert "metrics_unclear" in snap.values["gaps"]
    assert snap.values["satisfactory"] is False
    assert snap.values["ask"] == {}


async def test_a_second_metric_taken_surely_is_counted_after_the_service_question() -> None:
    fas = _two_metrics()
    ranker = _ranker("metric", then="metric", metric="npv", metric_probabilities=_NPV_MENU)
    graph = _graph(ranker, fas=fas)
    await _ask(graph, "Какой NPV и IRR за 2016?")
    await _reply(graph, "1")
    snap = await _reply(graph, "1")
    text = snap.values["draft"]
    assert "npv\n\n| Период | Значение |" in text
    assert "irr\n\n| Период | Значение |" in text
    assert [call["metrics"] for call in fas.ratio_calls][-1] == ["irr"]
    assert snap.values["gaps"] == []
    assert snap.values["satisfactory"] is True


async def test_a_second_metric_that_asks_after_the_service_question_is_said_so() -> None:
    fas = _two_metrics()
    fas.analyses["irr"] = _missing("irr")
    fas.question_list = [_concept_question("npv"), _concept_question("irr")]
    ranker = _ranker("metric", then="metric", metric="npv", metric_probabilities=_NPV_MENU)
    graph = _graph(ranker, fas=fas)
    await _ask(graph, "Какой NPV и IRR за 2016?")
    await _reply(graph, "1")
    snap = await _reply(graph, "1")
    assert snap.values["draft"].startswith("npv\n\n| Период | Значение |")
    assert "metric_needs_input:irr" in snap.values["gaps"]
    assert snap.values["satisfactory"] is False


async def test_the_second_part_survives_the_path_menu_and_the_service_question() -> None:
    fas = _two_metrics()
    ranker = _ranker("metric", kind_probabilities=_UNSURE, then="metric", metric="npv").push_metric(
        "npv", {"npv": 0.90, "irr": 0.05}
    )
    graph = _graph(ranker, fas=fas)
    await _ask(graph, "Какой NPV и IRR за 2016?")
    snap = await _reply(graph, "1")
    assert snap.values["ask"]["then"] == "metric"
    snap = await _reply(graph, "1")
    assert "npv\n\n| Период | Значение |" in snap.values["draft"]
    assert "irr\n\n| Период | Значение |" in snap.values["draft"]


async def test_an_unnamed_second_metric_after_the_metric_menu_alone_is_said_so() -> None:
    fas = _fas()
    ranker = _ranker(
        "metric",
        then="metric",
        metric="dscr",
        metric_probabilities={"dscr": 0.40, "icr": 0.30},
    )
    graph = _graph(ranker, fas=fas)
    await _ask(graph, "Какой DSCR и ещё один показатель за 2016?")
    snap = await _reply(graph, "1")
    assert "Второй показатель определить не удалось" in snap.values["draft"]
    assert "metrics_unclear" in snap.values["gaps"]
    assert snap.values["satisfactory"] is False


async def test_a_service_question_answered_without_the_fields_continues_as_before() -> None:
    fas = _two_metrics()
    ranker = _ranker("metric", then="metric", metric="npv", metric_probabilities=_NPV_MENU)
    graph = _graph(ranker, fas=fas)
    await _ask(graph, "Какой NPV и IRR за 2016?")
    snap = await _reply(graph, "1")
    ask = {k: v for k, v in snap.values["ask"].items() if k not in ("then", "metrics")}
    # Пауза старого формата: плана хода в чекпоинте нет, вторую часть она не называла.
    await graph.aupdate_state(run_config("t"), {"ask": ask, "plan": None})
    snap = await _reply(graph, "1")
    assert snap.values["draft"].startswith("npv\n\n| Период | Значение |")
    assert "irr\n\n|" not in snap.values["draft"]
    assert snap.values["gaps"] == []


async def _recompute_failed(setup) -> Any:
    fas = _two_metrics()
    setup(fas)
    ranker = _ranker("metric", then="metric", metric="npv", metric_probabilities=_NPV_MENU)
    graph = _graph(ranker, fas=fas)
    await _ask(graph, "Какой NPV и IRR за 2016?")
    await _reply(graph, "1")
    return await _reply(graph, "1")


def _not_computed(fas: FakeFas) -> None:
    fas.after_decision["npv"] = _missing("npv")


def _service_error(fas: FakeFas) -> None:
    fas.ratio_error_after_decision = FasError(500, "internal")


@pytest.mark.parametrize("setup", [_not_computed, _service_error])
async def test_a_failed_recompute_after_the_service_question_names_the_second_part(
    caplog: pytest.LogCaptureFixture, setup: Any
) -> None:
    with caplog.at_level(logging.INFO, logger="finance_context_agent.graph"):
        snap = await _recompute_failed(setup)
    assert snap.next == ()
    assert "Выбор записан." in snap.values["draft"]
    assert "Про irr спросите отдельно." in snap.values["draft"]
    assert "then_unanswered:metric" in snap.values["gaps"]
    assert snap.values["satisfactory"] is False
    assert "router then unanswered reason=recompute_failed then=metric metrics=irr" in _warnings(
        caplog
    )


async def test_a_failed_recompute_without_a_second_part_adds_nothing() -> None:
    fas = _two_metrics()
    fas.ratio_error_after_decision = FasError(500, "internal")
    ranker = _ranker("metric", metric="npv", metric_probabilities=_NPV_MENU)
    graph = _graph(ranker, fas=fas)
    await _ask(graph, "Какой NPV за 2016?")
    await _reply(graph, "1")
    snap = await _reply(graph, "1")
    assert not any(str(gap).startswith("then_unanswered") for gap in snap.values["gaps"])


async def _closed_service_question(reason: str):
    """Пауза вопроса сервиса с `then`; ответ закрывает её по причине `reason`."""
    fas = _two_metrics()
    registry = MemoryBookRegistry({owner_key("local", "local"): [JOB]})
    if reason == "binding_conflict":
        fas.decision_error = FasError(409, "binding_conflict")
    if reason == "refused":
        fas.decision_error = FasError(422, "validation_failed")
    ranker = _ranker("metric", then="metric", metric="npv", metric_probabilities=_NPV_MENU)
    graph = _graph(ranker, fas=fas, registry=registry)
    await _ask(graph, "Какой NPV и IRR за 2016?")
    await _reply(graph, "1")
    if reason == "not_owner":
        # Пока вопрос висит, разметку книги перехватил другой пользователь.
        registry._owners[JOB] = "someone-else"
    return await _reply(graph, "1")


@pytest.mark.parametrize("reason", ["not_owner", "binding_conflict", "refused"])
async def test_any_closing_of_the_service_question_names_the_second_part(
    caplog: pytest.LogCaptureFixture, reason: str
) -> None:
    with caplog.at_level(logging.INFO, logger="finance_context_agent.graph"):
        snap = await _closed_service_question(reason)
    assert snap.next == ()
    assert snap.values["draft"].endswith("Про irr спросите отдельно.")
    assert "irr" in snap.values["shown_labels"]
    assert "then_unanswered:metric" in snap.values["gaps"]
    assert snap.values["satisfactory"] is False
    assert f"router then unanswered reason={reason} then=metric metrics=irr" in _warnings(caplog)


@pytest.mark.parametrize(
    ("reason", "refusal"),
    [
        ("binding_conflict", "decision_refused:binding_conflict"),
        ("refused", "decision_refused:validation_failed"),
        ("not_owner", "decision_refused:not_owner"),
    ],
)
async def test_a_refused_decision_keeps_both_the_refusal_and_the_lost_second_part(
    reason: str, refusal: str
) -> None:
    # Отказ сервиса не должен вытеснить вторую часть вопроса из gaps, и наоборот.
    snap = await _closed_service_question(reason)
    assert snap.values["gaps"] == [refusal, "then_unanswered:metric"]
    assert snap.values["satisfactory"] is False


async def test_a_path_menu_answer_that_is_not_a_choice_logs_the_lost_second_part(
    caplog: pytest.LogCaptureFixture,
) -> None:
    ranker = _ranker("metric", kind_probabilities=_UNSURE, then="metric", metric="dscr")
    graph = _graph(ranker, model=ScriptedModel().push_text("ок"), fas=_fas())
    await _ask(graph, "Какой DSCR и ICR за 2016?")
    with caplog.at_level(logging.INFO, logger="finance_context_agent.graph"):
        await graph.ainvoke(Command(resume="совсем другое"), run_config("t"), durability="sync")
    assert "router then unanswered reason=not_a_choice then=metric metrics=dscr,icr" in _warnings(
        caplog
    )


async def test_declining_the_metric_menu_logs_the_lost_second_part(
    caplog: pytest.LogCaptureFixture,
) -> None:
    ranker = _ranker(
        "metric",
        then="metric",
        metric="dscr",
        metric_probabilities={"dscr": 0.40, "icr": 0.30},
    )
    model = ScriptedModel().push_text("ок")
    graph = _graph(ranker, model=model, fas=_fas(), parser=_traffic_parser())
    await _ask(graph, "Какой DSCR и ICR за 2016?")
    with caplog.at_level(logging.INFO, logger="finance_context_agent.graph"):
        await graph.ainvoke(Command(resume="0"), run_config("t"), durability="sync")
    lost = "router then unanswered reason=declined then=metric metrics=dscr,icr"
    assert lost in _warnings(caplog)


async def test_a_metric_that_falls_back_to_the_row_logs_the_lost_second_part(
    caplog: pytest.LogCaptureFixture,
) -> None:
    ranker = _ranker("metric", then="metric", metric="dscr")
    graph = _graph(ranker, fas=None, parser=_traffic_parser())
    with caplog.at_level(logging.INFO, logger="finance_context_agent.graph"):
        await _ask(graph, _ROW_QUESTION)
    assert "router then dropped reason=metric_fallback_row then=metric" in _warnings(caplog)


async def test_a_metric_that_falls_back_to_the_row_without_a_second_part_logs_no_drop(
    caplog: pytest.LogCaptureFixture,
) -> None:
    # then=none: второй части не было, терять нечего, строки «then dropped» быть не должно.
    ranker = _ranker("metric", metric="dscr")
    graph = _graph(ranker, fas=None, parser=_traffic_parser())
    with caplog.at_level(logging.INFO, logger="finance_context_agent.graph"):
        await _ask(graph, _ROW_QUESTION)
    assert "router path=metric fallback=row" in _warnings(caplog)
    assert not any("then dropped" in line for line in _lines(caplog))


async def test_a_metric_menu_without_a_second_part_keeps_no_then_in_the_pause() -> None:
    # then=none не должен попасть в паузу: иначе закрытие меню назовёт «then_unanswered:none».
    ranker = _ranker("metric", metric="dscr", metric_probabilities={"dscr": 0.40, "icr": 0.30})
    graph = _graph(ranker, model=ScriptedModel().push_text("ок"), fas=_fas())
    snap = await _ask(graph, "Какой показатель?")
    assert "then" not in snap.values["ask"]
    snap = await _reply(graph, "0")
    assert not any(str(gap).startswith("then_unanswered") for gap in snap.values["gaps"])


async def test_a_single_path_option_without_a_second_part_carries_no_then(
    caplog: pytest.LogCaptureFixture,
) -> None:
    # then=none идёт через единственный вариант меню пути: ни в паузе, ни в логе его быть не должно.
    ranker = (
        FakeRanker()
        .push("books", BOOKS)
        .push_route(
            "metric",
            kind_probabilities=_SINGLE_METRIC,
            metric="dscr",
            metric_probabilities={"dscr": 0.10},
        )
        .push_metric("dscr", {"dscr": 0.40, "icr": 0.30})
    )
    graph = _graph(ranker, model=ScriptedModel().push_text("ок"), fas=_fas())
    snap = await _ask(graph, "Какой показатель?")
    assert snap.values["ask"]["kind"] == "metric_pick"
    assert "then" not in snap.values["ask"]
    with caplog.at_level(logging.INFO, logger="finance_context_agent.graph"):
        snap = await _reply(graph, "0")
    assert not any(str(gap).startswith("then_unanswered") for gap in snap.values["gaps"])
    assert not any("then=none" in line for line in _lines(caplog))


async def test_a_single_path_option_row_fallback_logs_no_then_drop(
    caplog: pytest.LogCaptureFixture,
) -> None:
    ranker = _ranker("metric", kind_probabilities=_SINGLE_METRIC)
    graph = _graph(ranker, fas=None, parser=_traffic_parser())
    with caplog.at_level(logging.INFO, logger="finance_context_agent.graph"):
        await _ask(graph, _ROW_QUESTION)
    assert not any("then dropped" in line for line in _lines(caplog))


async def test_an_auto_taken_single_option_does_not_say_chosen_by_user(
    caplog: pytest.LogCaptureFixture,
) -> None:
    ranker = (
        FakeRanker()
        .push("books", BOOKS)
        .push_route(
            "metric",
            kind_probabilities=_SINGLE_METRIC,
            metric="dscr",
            metric_probabilities={"dscr": 0.10},
        )
        .push_metric("dscr", {"dscr": 0.40, "icr": 0.30})
    )
    with caplog.at_level(logging.INFO, logger="finance_context_agent.graph"):
        await _ask(_graph(ranker, fas=_fas()), "Какой показатель?")
    assert "metric ask options=2 reason=single_option" in _lines(caplog)
    assert "metric ask options=2 reason=chosen_by_user" not in _lines(caplog)


def test_router_variant_keys_and_question_text_are_fixed() -> None:
    """Ключи вариантов не меняются, а вопрос kind — текст, выбранный прогоном на CLM."""
    assert set(KIND_CRITERIA) == {"metric", "why", "compare", "row", "overview", "books", "other"}
    assert set(THEN_CRITERIA) == {"none", "metric", "why", "compare"}
    assert KIND_INSTRUCTIONS == "Что именно спрашивает пользователь о финансовой модели?"


async def test_declining_the_metric_menu_names_the_second_part_in_the_answer() -> None:
    # «0» в меню показателя: ход строки ответит вместо паузы и скажет, что вторую часть не считал.
    ranker = _ranker(
        "metric",
        then="metric",
        metric="dscr",
        metric_probabilities={"dscr": 0.40, "icr": 0.30},
    )
    model = ScriptedModel().push_text("ок")
    graph = _graph(ranker, model=model, fas=_fas(), parser=_traffic_parser())
    await _ask(graph, "Какой DSCR и ICR за 2016?")
    snap = await _reply(graph, "0")
    assert snap.next == ()
    assert "Вторую часть вопроса спросите отдельно." in snap.values["draft"]
    assert "then_unanswered:metric" in snap.values["gaps"]
    assert snap.values["satisfactory"] is False


async def test_a_metric_that_falls_back_to_the_row_names_the_second_part_in_the_answer() -> None:
    ranker = _ranker("metric", then="metric", metric="dscr")
    graph = _graph(ranker, fas=None, parser=_traffic_parser())
    snap = await _ask(graph, _ROW_QUESTION)
    assert snap.next == ()
    assert "Вторую часть вопроса спросите отдельно." in snap.values["draft"]
    assert "then_unanswered:metric" in snap.values["gaps"]
    assert snap.values["satisfactory"] is False


# --- then="none" в приёмниках кода фазы 6 (класс ошибок из ревью #30) ---


async def test_a_paused_ask_with_then_none_closes_without_a_then_gap(
    caplog: pytest.LogCaptureFixture,
) -> None:
    # Пауза со старым или чужим значением then=none: второй части нет, закрытие её не называет.
    ranker = _ranker("metric", metric="dscr", metric_probabilities={"dscr": 0.40, "icr": 0.30})
    graph = _graph(ranker, model=ScriptedModel().push_text("ок"), fas=_fas())
    snap = await _ask(graph, "Какой показатель?")
    await graph.aupdate_state(run_config("t"), {"ask": {**snap.values["ask"], "then": "none"}})
    with caplog.at_level(logging.INFO, logger="finance_context_agent.graph"):
        snap = await _reply(graph, "0")
    assert not any(str(gap).startswith("then_unanswered") for gap in snap.values["gaps"])
    assert "Вторую часть вопроса спросите отдельно." not in snap.values["draft"]
    assert not any("then=none" in line for line in _lines(caplog))


def test_ask_with_mode_drops_then_none(caplog: pytest.LogCaptureFixture) -> None:
    from finance_context_agent.graph import _ask_with_mode

    with caplog.at_level(logging.INFO, logger="finance_context_agent.graph"):
        with_mode = _ask_with_mode({"kind": "metric_pick"}, "why", "none")
        without_mode = _ask_with_mode({"kind": "metric_pick"}, "", "none", MetricRest())
    assert "then" not in with_mode and "then" not in without_mode
    assert "metrics" not in without_mode
    assert not any("then=none" in line for line in _lines(caplog))


def test_ask_mode_reads_a_saved_then_none_as_no_second_part(
    caplog: pytest.LogCaptureFixture,
) -> None:
    from finance_context_agent.graph import _ask_mode

    with caplog.at_level(logging.INFO, logger="finance_context_agent.graph"):
        assert _ask_mode({"mode": "why", "then": "none"}) == (True, False, "")
    assert not any("ask then unknown" in line for line in _lines(caplog))


def test_then_note_and_unmet_for_llm_say_nothing_about_then_none(
    caplog: pytest.LogCaptureFixture,
) -> None:
    from finance_context_agent.graph import _then_note, _unmet_for_llm

    payload: dict[str, Any] = {"draft": "ответ"}
    with caplog.at_level(logging.INFO, logger="finance_context_agent.graph"):
        assert _then_note(payload, [], "none", "why_first") is payload
        noted = _unmet_for_llm({}, {}, ("why", "no_book", "none"))
    assert noted["gaps"] == ["then_unanswered:why"]
    assert not any("then=none" in line for line in _lines(caplog))


# --- Меню из одного пункта: одно решение для агента и скрипта оценки ------------------------

_ONE_KEY_PROBABILITIES = {"row": 0.50, "metric": 0.20, "other": 0.10}


def test_a_menu_of_one_key_is_a_take_of_that_key() -> None:
    from finance_context_agent.clients.ranker import Margins, decide_margin
    from finance_context_agent.routing import effective_act

    # Пороги 0.55 / 0.15 / 0.25: лидер row=0.50 ниже порога принятия, остальные ниже порога меню.
    margins = Margins.from_settings(Settings(_env_file=None))
    decision = decide_margin({"row": 0.50, "metric": 0.20, "other": 0.10}, set(KIND_CRITERIA),
                             menu_open=False, margins=margins)
    assert decision == {"act": "menu", "keys": ["row"]}
    assert effective_act(decision) == ("take", "row")


@pytest.mark.parametrize(
    ("decision", "expected"),
    [
        ({"act": "take", "key": "why"}, ("take", "why")),
        ({"act": "menu", "keys": ["row", "metric"]}, ("menu", "")),
        ({"act": "menu", "keys": []}, ("menu", "")),
        ({"act": "menu", "keys": ["weird"]}, ("menu", "")),
        ({"act": "miss"}, ("miss", "")),
        ({}, ("miss", "")),
    ],
)
def test_effective_act_leaves_everything_else_as_it_was(decision, expected) -> None:
    from finance_context_agent.routing import effective_act

    assert effective_act(decision) == expected


async def test_a_single_metric_option_follows_the_metric_the_router_already_took() -> None:
    # Роутер выбрал и путь (единственный пункт меню), и показатель: второй раз его не спрашиваем.
    ranker = (
        FakeRanker()
        .push("books", BOOKS)
        .push_route("metric", kind_probabilities=_SINGLE_METRIC, metric="dscr",
                    metric_probabilities={"dscr": 0.90, "icr": 0.05})
    )
    snap = await _ask(_graph(ranker, fas=_fas()), "Какой DSCR?")
    assert snap.next == ()
    assert "| 2016 | 1.88 |" in snap.values["draft"]
    # Показатель роутер спросил один раз; третий запрос — цикл «какой ещё показатель», не повтор.
    assert len([call for call in ranker.calls if "metric" in call.get("questions", {})]) == 1


def test_a_decision_without_an_act_is_a_warned_miss(caplog: pytest.LogCaptureFixture) -> None:
    from finance_context_agent.routing import effective_act

    with caplog.at_level(logging.WARNING, logger="finance_context_agent.routing"):
        assert effective_act({}) == ("miss", "")
    assert "router decision without act" in _lines(caplog)


@pytest.mark.parametrize("decision", [{"act": "take"}, {"act": "take", "key": ""}])
def test_a_take_without_a_key_is_a_warned_miss(
    caplog: pytest.LogCaptureFixture, decision: dict[str, Any]
) -> None:
    from finance_context_agent.routing import effective_act

    with caplog.at_level(logging.WARNING, logger="finance_context_agent.routing"):
        assert effective_act(decision) == ("miss", "")
    assert "router take without key" in _lines(caplog)


@pytest.mark.parametrize("question", [
    "По этому балансу напиши рекламный слоган для пекарни",
    "Посмотри эту таблицу и придумай биографию космонавта",
])
async def test_other_is_not_permission_to_generate_unrelated_content(question: str) -> None:
    ranker = _ranker("other")
    model = ScriptedModel().push_text("Мои вымышленные подробности.")
    snap = await _ask(_graph(ranker, model=model), question)

    assert not model.seen
    assert snap.values["satisfactory"] is False
    assert not snap.values["citations"]
    assert "scope_unresolved" in snap.values["gaps"]
    assert len(ranker.calls) == 2


async def test_explicit_social_scope_has_a_bounded_reply_without_tools() -> None:
    ranker = FakeRanker().push("social", {"social": 0.96, "books": 0.02, "other": 0.01})
    model = ScriptedModel().push_text("Обширная произвольная болтовня.")
    snap = await _ask(_graph(ranker, model=model), "Доброе утро! Что умеет этот помощник?")

    assert not model.seen
    assert snap.values["satisfactory"] is True
    assert "книг" in snap.values["draft"]
    assert not snap.values["citations"]
    assert len(ranker.calls) == 1
