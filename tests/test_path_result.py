"""Контракт результата пути: ``check`` читает признаки шагов, а не их имена."""

from __future__ import annotations

import logging
from typing import Any

import pytest
from langgraph.checkpoint.memory import InMemorySaver

from finance_context_agent import path_result
from finance_context_agent.clients.registry import MemoryBookRegistry, owner_key
from finance_context_agent.graph import build_graph
from finance_context_agent.scope import SCOPE_REPLY
from finance_context_agent.settings import Settings
from finance_context_agent.tools import tool_schemas
from finance_context_agent.turn import new_turn_input, run_config
from tests import test_graph as graph_tests
from tests.fakes import FakeParser, ScriptedModel, catalog_row, observation

DRAFT = "Итого 42"
REFUSAL = "Подтверждённого числа в срезе нет."


def _graph(parser: FakeParser | None = None, model: ScriptedModel | None = None) -> Any:
    parser = parser or FakeParser()
    return build_graph(
        parser,
        model or ScriptedModel(),
        InMemorySaver(),
        Settings(_env_file=None),
        registry=MemoryBookRegistry({owner_key("local", "local"): ["job-1"]}),
    )


async def _check(steps: list[dict[str, Any]], **state: Any) -> dict[str, Any]:
    """Узел ``check`` отдельно от графа: состояние пути задаём сами."""
    node = _graph().nodes["check"].bound
    base = {"question": "вопрос", "draft": DRAFT, "steps": steps, "evidence": []}
    return await node.ainvoke({**base, **state})


def _tool(name: str, *, numbers: str | None = None, reads_book: bool = False, **extra: Any):
    step: dict[str, Any] = {"kind": "tool", "name": name, **extra}
    if numbers:
        step["numbers"] = numbers
    if reads_book:
        step["reads_book"] = True
    return step


# Шаги в старом и новом виде сразу: старый check читает имена, новый читает поля.
# Таблица закрепляет, что результат сверки одинаков до и после рефакторинга.
_STRICT = [
    ("read_cells", _tool("read_cells", numbers="facts", reads_book=True)),
    ("calculate", _tool("calculate", numbers="facts", reads_book=True)),
    ("book_brief", _tool("book_brief", numbers="facts", reads_book=True)),
    (
        "metric_with_periods",
        {"kind": "metric", "metric": "dscr", "periods": ["2015"], "numbers": "facts"},
    ),
]
_LOOSE = [
    (
        "book_brief_rendered",
        _tool("book_brief", numbers="rendered", reads_book=True, rendered=True),
    ),
    ("list_books", _tool("list_books", numbers="rendered")),
    ("metric_no_periods", {"kind": "metric", "metric": "dscr", "periods": []}),
    ("open_book", _tool("open_book")),
    ("search_rows", _tool("search_rows")),
]


@pytest.mark.asyncio
@pytest.mark.parametrize("step", [item[1] for item in _STRICT], ids=[i[0] for i in _STRICT])
async def test_a_fact_step_checks_the_numbers_strictly(step: dict[str, Any]) -> None:
    verdict = await _check([step])
    assert verdict["draft"] == REFUSAL
    assert verdict["gaps"] == ["number:42"]
    assert verdict["satisfactory"] is False


@pytest.mark.asyncio
@pytest.mark.parametrize("step", [item[1] for item in _LOOSE], ids=[i[0] for i in _LOOSE])
async def test_a_step_without_facts_does_not_check_strictly(step: dict[str, Any]) -> None:
    verdict = await _check([step])
    assert verdict["draft"] == DRAFT
    assert not any(str(gap).startswith("number:") for gap in verdict["gaps"])


@pytest.mark.asyncio
@pytest.mark.parametrize("step", [item[1] for item in _LOOSE], ids=[i[0] for i in _LOOSE])
async def test_a_bare_number_after_a_nudge_is_strict_unless_the_code_rendered_it(
    step: dict[str, Any],
) -> None:
    verdict = await _check([step], nudged=True)
    rendered = step.get("numbers") == "rendered"
    assert (verdict["draft"] == DRAFT) is rendered


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "step",
    [item[1] for item in _STRICT if item[0] != "metric_with_periods"]
    + [_LOOSE[0][1]],
    ids=["read_cells", "calculate", "book_brief", "book_brief_rendered"],
)
async def test_a_step_that_read_the_book_keeps_the_answer_outside_the_scope(
    step: dict[str, Any],
) -> None:
    verdict = await _check([step], outside=True, brief_values=["42"])
    assert verdict["draft"] == DRAFT


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "step",
    [
        {"kind": "metric", "metric": "dscr", "periods": ["2015"], "numbers": "facts"},
        _tool("list_books", numbers="rendered"),
        _tool("open_book"),
    ],
    ids=["metric", "list_books", "open_book"],
)
async def test_a_step_that_did_not_read_the_book_does_not_save_the_number(
    step: dict[str, Any],
) -> None:
    verdict = await _check([step], outside=True, brief_values=["42"])
    assert verdict["draft"] == SCOPE_REPLY


# --- красные: шаг нового вида, которого check не знает по имени ---------------------------


@pytest.mark.asyncio
async def test_a_new_kind_with_facts_is_checked_strictly() -> None:
    verdict = await _check([{"kind": "future_path", "numbers": "facts"}])
    assert verdict["draft"] == REFUSAL
    assert verdict["gaps"] == ["number:42"]


@pytest.mark.asyncio
async def test_a_new_kind_with_rendered_numbers_is_not_a_bare_number() -> None:
    verdict = await _check([{"kind": "future_path", "numbers": "rendered"}], nudged=True)
    assert verdict["draft"] == DRAFT


@pytest.mark.asyncio
async def test_a_new_kind_that_reads_the_book_is_not_replaced_outside() -> None:
    step = {"kind": "future_path", "numbers": "rendered", "reads_book": True}
    verdict = await _check([step], outside=True)
    assert verdict["draft"] == DRAFT


@pytest.mark.asyncio
async def test_check_logs_the_mode_without_the_text(caplog: pytest.LogCaptureFixture) -> None:
    step = {"kind": "future_path", "numbers": "facts", "reads_book": True}
    with caplog.at_level(logging.INFO, logger="finance_context_agent.graph"):
        await _check([step])
    lines = [record.getMessage() for record in caplog.records]
    assert "check numbers enforce=yes reads_book=yes bare=no" in lines
    assert not any(DRAFT in line for line in lines)


# --- шаги старого формата из чекпоинта ---------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "step",
    [
        {"kind": "tool", "name": "read_cells"},
        {"kind": "tool", "name": "calculate"},
        {"kind": "tool", "name": "book_brief"},
        {"kind": "metric", "metric": "dscr", "periods": ["2015"]},
    ],
    ids=["read_cells", "calculate", "book_brief", "metric"],
)
async def test_a_step_from_an_old_checkpoint_is_still_checked_strictly(
    step: dict[str, Any], caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level(logging.WARNING, logger="finance_context_agent"):
        verdict = await _check([step])
    assert verdict["draft"] == REFUSAL
    assert verdict["gaps"] == ["number:42"]
    name = step.get("name", "-")
    assert f"check legacy step kind={step['kind']} name={name}" in caplog.text


@pytest.mark.asyncio
async def test_an_old_rendered_brief_stays_loose_and_reads_the_book() -> None:
    step = {"kind": "tool", "name": "book_brief", "rendered": True}
    verdict = await _check([step], outside=True)
    assert verdict["draft"] == DRAFT


@pytest.mark.asyncio
async def test_current_steps_and_steps_without_numbers_are_not_legacy(
    caplog: pytest.LogCaptureFixture,
) -> None:
    steps = [_tool("open_book"), _tool("read_cells", numbers="facts", reads_book=True)]
    with caplog.at_level(logging.WARNING, logger="finance_context_agent"):
        await _check(steps)
    assert "legacy" not in caplog.text


# --- каждый инструмент отнесён к одному месту ------------------------------------------------


def test_every_tool_is_classified_in_exactly_one_place() -> None:
    names = {item["function"]["name"] for item in tool_schemas()}
    with_numbers = set(path_result.TOOL_NUMBERS)
    without = set(path_result.NO_NUMBERS_TOOLS)
    assert not with_numbers & without
    assert names == with_numbers | without


# --- модельный book_brief рядом с собранным обзором --------------------------------------------


@pytest.mark.asyncio
async def test_a_model_brief_next_to_a_rendered_one_is_checked_strictly() -> None:
    # Ход недостижим: путь обзора не стартует при шаге book_brief и сразу отдаёт ответ в check.
    # Но если такой набор шагов случится, победить должна строгость.
    steps = [
        _tool("book_brief", numbers="facts", reads_book=True),
        _tool("book_brief", numbers="rendered", reads_book=True, rendered=True),
    ]
    verdict = await _check(steps)
    assert verdict["draft"] == REFUSAL


# --- шаги, которые создают пути хода ---------------------------------------------------------


async def _run(graph: Any, question: str, job: str | None = "job-1") -> Any:
    await graph.ainvoke(new_turn_input(question, job), run_config("t"), durability="sync")
    return await graph.aget_state(run_config("t"))


def _tool_steps(snap: Any) -> dict[str, dict[str, Any]]:
    return {step["name"]: step for step in snap.values["steps"] if step.get("kind") == "tool"}


@pytest.mark.asyncio
async def test_the_tools_node_stamps_the_steps() -> None:
    parser = FakeParser()
    parser.jobs = [{"job_id": "job-1", "source_filename": "a.xlsx"}]
    model = (
        ScriptedModel()
        .push_tools([{"name": "list_books", "arguments": {}}])
        .push_text("Есть a.xlsx.")
    )
    steps = _tool_steps(await _run(_graph(parser, model), "Какие книги есть?", job=None))
    assert steps["list_books"]["numbers"] == "rendered"
    assert "reads_book" not in steps["list_books"]


@pytest.mark.asyncio
async def test_a_model_called_brief_is_facts_and_reads_the_book() -> None:
    parser = FakeParser()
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
    model = (
        ScriptedModel()
        .push_text("Сделаю саммари по книге.")
        .push_tools([{"name": "book_brief", "arguments": {}}])
        .push_text("Долг начинается с 2.")
    )
    steps = _tool_steps(await _run(_graph(parser, model), "Расскажи про долг в книге"))
    assert steps["book_brief"]["numbers"] == "facts"
    assert steps["book_brief"]["reads_book"] is True
    assert "rendered" not in steps["book_brief"]


@pytest.mark.asyncio
async def test_the_summary_path_renders_the_brief() -> None:
    parser = graph_tests._brief_parser()
    parser.jobs = [{"job_id": "job-1", "source_filename": "packt-project-finance.xlsx"}]
    model = ScriptedModel().push_text("Готово.")
    snap = await _run(_graph(parser, model), "сделай саммари packt-project-finance.xlsx", None)
    steps = _tool_steps(snap)
    assert steps["book_brief"]["rendered"] is True
    assert steps["book_brief"]["numbers"] == "rendered"
    assert steps["book_brief"]["reads_book"] is True
    assert "numbers" not in steps["open_book"]


@pytest.mark.asyncio
async def test_a_row_read_is_facts_and_reads_the_book() -> None:
    parser = FakeParser()
    parser.rows["job-1"] = [catalog_row("ebitda", "EBITDA")]
    parser.axes = [{"id": "forecast", "periods": [{"period_key": "Y1"}]}]
    parser.observations[("job-1", "ebitda")] = [
        observation("ebitda", "Y1", "10", "C1", label="EBITDA")
    ]
    steps = _tool_steps(await _run(_graph(parser), "Какой EBITDA?"))
    assert steps["read_cells"]["numbers"] == "facts"
    assert steps["read_cells"]["reads_book"] is True


# --- путь влияния: в тексте и значения наблюдений, и числа, написанные кодом ("4 из 6") ------
# Один признак на шаг не различает их, поэтому шаг не объявляет ``numbers`` (поведение прежнее).


@pytest.mark.asyncio
async def test_an_influence_step_declares_no_numbers_mode() -> None:
    document = graph_tests._trace(
        [
            graph_tests._trace_node("EBITDA!C10", "ebitda"),
            graph_tests._trace_node("OCF!D20", "ocf", 1),
        ],
        [graph_tests._trace_edge("OCF!D20", "EBITDA!C10")],
    )
    parser = graph_tests._influence_parser(
        [graph_tests._value_row("ebitda", "EBITDA"), graph_tests._value_row("ocf", "OCF")],
        document,
    )
    parser.observations[("job-1", "ocf")] = [observation("ocf", "Y1", "11", "D20", label="OCF")]
    snap = await _run(_graph(parser), "На что влияет EBITDA?")
    step = _tool_steps(snap)["trace_dependents"]
    assert "numbers" not in step
    assert "reads_book" not in step
    assert snap.values["satisfactory"] is True
